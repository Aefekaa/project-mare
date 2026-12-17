//! A sampling CPU profiler of our own, for finding where a frame's
//! preparation goes on this host (`LARP_CPU_SAMPLER=1`, off by default).
//!
//! A thread of ours wakes every [`TICK`] and looks at every thread of the
//! process: one that ran since the last look (`QueryThreadCycleTime`), or
//! one inside a place of the submit path ([`crate::submitzones`], waits
//! included), is stopped (`SuspendThread`), its registers and the top of its
//! stack taken, and let go again; only then is the copy walked, by the
//! images' unwind data ([`Walker`]). Nothing is allocated and no lock taken
//! while a thread is stopped, and nothing is read but through
//! `ReadProcessMemory` (a read that fails instead of faulting) and the copy:
//! `RtlVirtualUnwind` on a stack the title's code had made faulted (17/12,
//! a read of 0x200000020028 inside it). Each sample carries the thread's name,
//! its place, whether a submission was being prepared on any thread, and
//! the cycles it ran since the last look.
//!
//! Turning it on also times the places ([`crate::submitzones::TRACK`]):
//! wall time per place on the frame line.
//!
//! Every [`WRITE_EVERY`] the counts are written whole (the file replaced) to
//! `cpu-samples.txt` in `LARP_CPU_SAMPLER_DIR` (the working folder without
//! it), with the modules of the process to read the addresses with
//! (`ferramentas/perfil_cpu.py`).

use std::collections::HashMap;
use std::io::Write as _;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering::Relaxed};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE, LocalFree};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, CONTEXT_CONTROL_AMD64, CONTEXT_INTEGER_AMD64, GetThreadContext, ReadProcessMemory,
};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, MODULEENTRY32W, Module32FirstW, Module32NextW, TH32CS_SNAPMODULE, TH32CS_SNAPTHREAD,
    THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentProcessId, GetCurrentThread, GetCurrentThreadId, GetThreadDescription, OpenThread, ResumeThread,
    SetThreadPriority, SuspendThread, THREAD_GET_CONTEXT, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_HIGHEST,
    THREAD_QUERY_LIMITED_INFORMATION, THREAD_SUSPEND_RESUME,
};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn QueryThreadCycleTime(thread: HANDLE, cycles: *mut u64) -> i32;
}

const TICK: Duration = Duration::from_millis(4);
const WRITE_EVERY: Duration = Duration::from_secs(30);
const REFRESH_EVERY: Duration = Duration::from_secs(2);
/// Bytes of stack copied above the stack pointer.
const STACK_COPY: usize = 32 * 1024;
/// How often the list of images is read again.
const IMAGES_EVERY: Duration = Duration::from_secs(10);
const MOST_FRAMES: usize = 40;
/// Distinct stacks kept whole; past it a stack is kept by its first
/// [`SHORT_FRAMES`], and past [`MOST_ENTRIES`] a sample is only counted.
const WHOLE_ENTRIES: usize = 100_000;
const SHORT_FRAMES: usize = 6;
const MOST_ENTRIES: usize = 160_000;
/// Cycles under which a thread in no place is not walked at a tick (about
/// 30 microseconds).
const LEAST_RAN: u64 = 100_000;
/// Entries past [`MOST_ENTRIES`] for samples of a long submission.
const LONG_EXTRA: usize = 20_000;

/// The place of each thread that entered one ([`place_is`]), by thread id.
const SLOTS: usize = 256;
static SLOT_TID: [AtomicU32; SLOTS] = [const { AtomicU32::new(0) }; SLOTS];
static SLOT_PLACE: [AtomicU8; SLOTS] = [const { AtomicU8::new(crate::submitzones::NONE) }; SLOTS];

struct Slot(usize);

impl Slot {
    fn claim() -> Self {
        // SAFETY: plain call.
        let tid = unsafe { GetCurrentThreadId() };
        // A slot of a thread gone with this id (its slot not given back):
        // its place would be read as this thread's.
        forget_slots_of(tid);
        for (i, t) in SLOT_TID.iter().enumerate() {
            if t.compare_exchange(0, tid, Relaxed, Relaxed).is_ok() {
                return Slot(i);
            }
        }
        Slot(SLOTS)
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        if self.0 < SLOTS {
            SLOT_PLACE[self.0].store(crate::submitzones::NONE, Relaxed);
            SLOT_TID[self.0].store(0, Relaxed);
        }
    }
}

thread_local! {
    static MY_SLOT: Slot = Slot::claim();
}

/// The place `tid` published last ([`place_is`]); no allocation or lock.
fn place_of(tid: u32) -> u8 {
    SLOT_TID
        .iter()
        .zip(&SLOT_PLACE)
        .find(|(t, _)| t.load(Relaxed) == tid)
        .map_or(crate::submitzones::NONE, |(_, p)| p.load(Relaxed))
}

/// Slots found still held by a thread that was gone (its slot not given
/// back at its end): counted on the file's first line, `stale_slots=`.
static STALE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The slots held under thread id `tid` given back: its thread is gone
/// (Windows gives the id to a later thread, which would be read in the
/// gone thread's last place).
fn forget_slots_of(tid: u32) {
    for (t, p) in SLOT_TID.iter().zip(&SLOT_PLACE) {
        if t.load(Relaxed) == tid {
            p.store(crate::submitzones::NONE, Relaxed);
            if t.compare_exchange(tid, 0, Relaxed, Relaxed).is_ok() {
                STALE_SLOTS.fetch_add(1, Relaxed);
            }
        }
    }
}

/// This thread is now in `place` ([`crate::submitzones`]).
pub(crate) fn place_is(place: u8) {
    let _ = MY_SLOT.try_with(|s| {
        if s.0 < SLOTS {
            SLOT_PLACE[s.0].store(place, Relaxed);
        }
    });
}

#[repr(C, align(16))]
struct Ctx(CONTEXT);

struct Watched {
    tid: u32,
    handle: HANDLE,
    name: u32,
    cycles: u64,
}

/// What a sample is counted under: the thread's name, its place, whether a
/// submission was under way on some thread, the stack.
type Key = (u32, u8, u8, Box<[u64]>);

/// When the host submission now preparing began, as `crate::host::now_ms() + 1`
/// (0: none preparing): a tick taken while one has gone on for
/// [`LONG_SUBMIT_MS`] or more marks its samples 2 in the preparing column,
/// so the profile of long preparings (the hitches') can be read apart.
static SUBMIT_SINCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
const LONG_SUBMIT_MS: u64 = 8;

/// `Host::submit` began preparing (one at a time, under its lock).
pub(crate) fn submit_began() {
    SUBMIT_SINCE.store(crate::host::now_ms() + 1, Relaxed);
}

/// `Host::submit` is prepared.
pub(crate) fn submit_prepared() {
    SUBMIT_SINCE.store(0, Relaxed);
}

fn long_submit_now() -> bool {
    let since = SUBMIT_SINCE.load(Relaxed);
    since != 0 && (crate::host::now_ms() + 1).saturating_sub(since) >= LONG_SUBMIT_MS
}

#[derive(Default, Clone, Copy)]
struct Count {
    samples: u64,
    cycles: u64,
}

/// Starts the sampler when `LARP_CPU_SAMPLER=1`.
pub fn start() {
    if std::env::var("LARP_CPU_SAMPLER").ok().as_deref().map(str::trim) != Some("1") {
        return;
    }
    let dir = std::env::var_os("LARP_CPU_SAMPLER_DIR").map(std::path::PathBuf::from).unwrap_or_default();
    let out = dir.join("cpu-samples.txt");
    crate::submitzones::TRACK.store(true, Relaxed);
    tracing::info!(
        "cpu sampler: threads looked at every {} ms, stacks walked; places of the submit path timed; counts written \
         to {} every {} s (LARP_CPU_SAMPLER)",
        TICK.as_millis(),
        out.display(),
        WRITE_EVERY.as_secs()
    );
    static NEVER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let _ = std::thread::Builder::new().name("larp-cpu-sampler".into()).spawn(move || run(&out, &NEVER));
}

/// Samples until `stop`, writing `out` every [`WRITE_EVERY`] and at the end.
/// One log line: the cores each thread name kept busy since the last one
/// (its threads' cycles over the time-stamp counter's ticks in the window).
fn window_line(window: &HashMap<u32, u64>, by_thread: &HashMap<u32, (u64, u32)>, names: &[String], ticks: u64, took: Duration) {
    if ticks == 0 || took.is_zero() {
        return;
    }
    let mut by: Vec<(u64, &str)> =
        window.iter().map(|(&n, &c)| (c, names.get(n as usize).map_or("?", String::as_str))).collect();
    by.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let cores = |c: u64| c as f64 / ticks as f64;
    let all: f64 = by.iter().map(|&(c, _)| cores(c)).sum();
    let top = by.iter().take(12).map(|&(c, n)| format!("{n} {:.2}", cores(c))).collect::<Vec<_>>().join(", ");
    tracing::info!("cpu sampler: cores busy over the last {:.0} s: {all:.2} in all; {top}", took.as_secs_f64());
    // Thread by thread: whether a few threads keep a core each (a spin or a
    // yield loop) or many share the time.
    let mut threads: Vec<(u64, u32, u32)> = by_thread.iter().map(|(&tid, &(c, n))| (c, tid, n)).collect();
    threads.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let over = |most: f64| threads.iter().filter(|t| cores(t.0) >= most).count();
    let busiest = threads
        .iter()
        .take(12)
        .map(|&(c, tid, n)| format!("{tid} {} {:.2}", names.get(n as usize).map_or("?", String::as_str), cores(c)))
        .collect::<Vec<_>>()
        .join(", ");
    tracing::info!(
        "cpu sampler: threads that ran {}, of them at 0.5 core or more {}, at 0.9 or more {}; the busiest (id, name, cores): {busiest}",
        threads.len(),
        over(0.5),
        over(0.9),
    );
}

fn run(out: &std::path::Path, stop: &std::sync::atomic::AtomicBool) {
    // SAFETY: plain calls on this thread.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
    // SAFETY: plain call.
    let (pid, me) = unsafe { (GetCurrentProcessId(), GetCurrentThreadId()) };
    let mut names: Vec<String> = Vec::new();
    let mut name_ids: HashMap<String, u32> = HashMap::new();
    let mut threads: Vec<Watched> = Vec::new();
    let mut counts: HashMap<Key, Count> = HashMap::new();
    let mut stack = vec![0u8; STACK_COPY];
    let mut walker = Walker::new();
    let mut imaged = Instant::now();
    let mut frames = [0u64; MOST_FRAMES];
    let mut places: Vec<(u32, u8)> = Vec::with_capacity(SLOTS);
    let mut stats = Stats::default();
    let started = Instant::now();
    let mut refreshed = Instant::now() - REFRESH_EVERY;
    let mut written = Instant::now();
    // Cycles each thread name ran since the last line (`window_line`).
    let mut window: HashMap<u32, u64> = HashMap::new();
    let mut by_thread: HashMap<u32, (u64, u32)> = HashMap::new();
    // SAFETY: a plain instruction.
    let mut window_tsc = unsafe { core::arch::x86_64::_rdtsc() };
    let mut window_at = Instant::now();
    while !stop.load(Relaxed) {
        std::thread::sleep(TICK);
        stats.ticks += 1;
        if refreshed.elapsed() >= REFRESH_EVERY {
            refreshed = Instant::now();
            refresh(pid, me, &mut threads, &mut names, &mut name_ids);
        }
        if imaged.elapsed() >= IMAGES_EVERY {
            imaged = Instant::now();
            walker.refresh();
        }
        places.clear();
        for (t, p) in SLOT_TID.iter().zip(&SLOT_PLACE) {
            let (tid, place) = (t.load(Relaxed), p.load(Relaxed));
            if tid != 0 && place != crate::submitzones::NONE {
                places.push((tid, place));
            }
        }
        // A submission preparing now (`Host::submit` prepares one at a time).
        stats.preparing_ticks += u64::from(SUBMIT_SINCE.load(Relaxed) != 0);
        stats.long_submit_ticks += u64::from(long_submit_now());
        // Threads in a place first: a tick walks a hundred stacks or more,
        // and a place lasts a few milliseconds.
        threads.sort_by_key(|t| !places.iter().any(|&(tid, _)| tid == t.tid));
        for t in &mut threads {
            let mut now = 0u64;
            // SAFETY: a handle of ours.
            if unsafe { QueryThreadCycleTime(t.handle, &mut now) } == 0 {
                continue;
            }
            let ran = now.wrapping_sub(t.cycles);
            t.cycles = now;
            if ran < 1 << 40 {
                *window.entry(t.name).or_default() += ran;
                let e = by_thread.entry(t.tid).or_default();
                e.0 += ran;
                e.1 = t.name;
            }
            let placed = places.iter().any(|&(tid, _)| tid == t.tid);
            // A thread in no place that barely ran is not walked: its time
            // is counted above, and the walks of the many that wake and wait
            // again made a tick of 4 ms last 20.
            if !placed && ran < LEAST_RAN {
                stats.skipped += 1;
                continue;
            }
            let mut place = crate::submitzones::NONE;
            // SAFETY: the handle has the rights and is not this thread's.
            let Some(n) = (unsafe { take(t.handle, t.tid, &mut place, &mut walker, &mut stack, &mut frames) }) else {
                stats.failed += 1;
                continue;
            };
            // Whether a submission was preparing at this sample (2: for
            // [`LONG_SUBMIT_MS`] or more).
            let preparing: u8 = if long_submit_now() { 2 } else { u8::from(SUBMIT_SINCE.load(Relaxed) != 0) };
            stats.samples += 1;
            // A thread inside a submission keeps its whole stack up to the
            // most entries (what its preparing is made of is read by the
            // stack), and one of a long submission past them (the hitches'
            // samples come late in a session).
            let in_submit = crate::submitzones::submitting(place);
            let whole = counts.len() < WHOLE_ENTRIES || (in_submit && counts.len() < MOST_ENTRIES);
            let key: Key = (t.name, place, preparing, frames[..if whole { n } else { n.min(SHORT_FRAMES) }].into());
            let room = counts.len() < MOST_ENTRIES || (in_submit && preparing == 2 && counts.len() < MOST_ENTRIES + LONG_EXTRA);
            let entry = if room {
                Some(counts.entry(key).or_default())
            } else {
                counts.get_mut(&key)
            };
            match entry {
                Some(c) => {
                    c.samples += 1;
                    c.cycles += ran;
                }
                None => stats.lost += 1,
            }
        }
        if written.elapsed() >= WRITE_EVERY {
            // The writing at a lower priority than the title's threads.
            // SAFETY: plain calls on this thread.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
            // SAFETY: a plain instruction.
            let tsc = unsafe { core::arch::x86_64::_rdtsc() };
            window_line(&window, &by_thread, &names, tsc.wrapping_sub(window_tsc), window_at.elapsed());
            window.clear();
            by_thread.clear();
            (window_tsc, window_at) = (tsc, Instant::now());
            if let Err(e) = write(out, &counts, &names, &stats, started.elapsed()) {
                tracing::warn!("cpu sampler: could not write {}: {e}", out.display());
            }
            // SAFETY: as above.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
            written = Instant::now();
        }
    }
    if let Err(e) = write(out, &counts, &names, &stats, started.elapsed()) {
        tracing::warn!("cpu sampler: could not write {}: {e}", out.display());
    }
}

#[derive(Default)]
struct Stats {
    ticks: u64,
    /// Threads not walked (in no place, ran under [`LEAST_RAN`] cycles).
    skipped: u64,
    preparing_ticks: u64,
    long_submit_ticks: u64,
    samples: u64,
    failed: u64,
    lost: u64,
}

/// Opens the threads of the process not opened yet and drops the gone.
fn refresh(pid: u32, me: u32, threads: &mut Vec<Watched>, names: &mut Vec<String>, ids: &mut HashMap<String, u32>) {
    // SAFETY: plain call.
    let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
    if snap == INVALID_HANDLE_VALUE {
        return;
    }
    let mut seen = Vec::new();
    // SAFETY: a plain struct.
    let mut e: THREADENTRY32 = unsafe { std::mem::zeroed() };
    e.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
    // SAFETY: a snapshot of ours and an entry sized as asked.
    let mut ok = unsafe { Thread32First(snap, &mut e) } != 0;
    while ok {
        if e.th32OwnerProcessID == pid && e.th32ThreadID != me {
            seen.push(e.th32ThreadID);
        }
        // SAFETY: as above.
        ok = unsafe { Thread32Next(snap, &mut e) } != 0;
    }
    // SAFETY: ours.
    unsafe { CloseHandle(snap) };
    threads.retain(|t| {
        let keep = seen.contains(&t.tid);
        if !keep {
            // Before its handle goes (its id is kept while one is open).
            forget_slots_of(t.tid);
            // SAFETY: ours.
            unsafe { CloseHandle(t.handle) };
        }
        keep
    });
    for tid in seen {
        if let Some(t) = threads.iter_mut().find(|t| t.tid == tid) {
            // Names are often given after a thread starts.
            t.name = name_of(t.handle, names, ids);
            continue;
        }
        // SAFETY: plain call.
        let h = unsafe {
            OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_LIMITED_INFORMATION, 0, tid)
        };
        if h.is_null() {
            continue;
        }
        let mut cycles = 0;
        // SAFETY: ours.
        unsafe { QueryThreadCycleTime(h, &mut cycles) };
        let name = name_of(h, names, ids);
        threads.push(Watched { tid, handle: h, name, cycles });
    }
}

fn name_of(h: HANDLE, names: &mut Vec<String>, ids: &mut HashMap<String, u32>) -> u32 {
    let mut p: windows_sys::core::PWSTR = std::ptr::null_mut();
    // SAFETY: plain call; the string is freed below.
    let hr = unsafe { GetThreadDescription(h, &mut p) };
    let mut name = String::new();
    if hr >= 0 && !p.is_null() {
        let mut n = 0;
        // SAFETY: a nul-terminated string from the call.
        unsafe {
            while *p.add(n) != 0 {
                n += 1;
            }
            name = String::from_utf16_lossy(std::slice::from_raw_parts(p, n));
            LocalFree(p.cast());
        }
    }
    // Numbered workers count as one name.
    let name = name.trim_end_matches(|c: char| c.is_ascii_digit() || c == '-' || c == ' ' || c == '#').to_owned();
    let name = if name.is_empty() { "(unnamed)".to_owned() } else { name };
    *ids.entry(name.clone()).or_insert_with(|| {
        names.push(name);
        (names.len() - 1) as u32
    })
}

/// A read of this process's memory that fails instead of faulting
/// (`ReadProcessMemory` on the process itself): the sampler reads nothing
/// of others' memory any other way.
fn peek(address: u64, buf: &mut [u8]) -> bool {
    let mut got = 0usize;
    // SAFETY: the call checks the source; the destination is ours.
    unsafe {
        ReadProcessMemory(GetCurrentProcess(), address as *const _, buf.as_mut_ptr().cast(), buf.len(), &mut got) != 0
            && got == buf.len()
    }
}

fn peek_u32(address: u64) -> Option<u32> {
    let mut b = [0u8; 4];
    peek(address, &mut b).then(|| u32::from_le_bytes(b))
}

/// The copy of a thread's stack: `bytes` were at `rsp` and up.
struct Stack<'a> {
    rsp: u64,
    bytes: &'a [u8],
}

impl Stack<'_> {
    fn read(&self, address: u64) -> Option<u64> {
        let at = usize::try_from(address.checked_sub(self.rsp)?).ok()?;
        let b = self.bytes.get(at..at.checked_add(8)?)?;
        Some(u64::from_le_bytes(b.try_into().ok()?))
    }
}

/// An image of the process (an executable or library) and, once looked
/// at, a copy of its function table (`.pdata`: begin, end, unwind data).
struct Image {
    base: u64,
    end: u64,
    table: Option<Vec<[u32; 3]>>,
}

/// Walks stacks with the images' unwind data, read through [`peek`] and
/// kept: every read is checked, a stack that cannot be followed ends the
/// walk. Code outside the images (the title's) ends it too.
struct Walker {
    images: Vec<Image>,
    infos: HashMap<u64, Box<[u8]>>,
}

const MOST_TABLE: u32 = 64 << 20;

impl Walker {
    fn new() -> Self {
        let mut w = Walker { images: Vec::new(), infos: HashMap::new() };
        w.refresh();
        w
    }

    /// The process's images, from a snapshot; tables of those still there kept.
    fn refresh(&mut self) {
        // SAFETY: plain calls; a snapshot of ours.
        let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, 0) };
        if snap == INVALID_HANDLE_VALUE {
            return;
        }
        let mut now = Vec::new();
        // SAFETY: a plain struct, sized as asked; the snapshot is ours.
        unsafe {
            let mut m: MODULEENTRY32W = std::mem::zeroed();
            m.dwSize = std::mem::size_of::<MODULEENTRY32W>() as u32;
            let mut ok = Module32FirstW(snap, &mut m) != 0;
            while ok {
                now.push((m.modBaseAddr as u64, m.modBaseAddr as u64 + u64::from(m.modBaseSize)));
                ok = Module32NextW(snap, &mut m) != 0;
            }
            CloseHandle(snap);
        }
        now.sort_unstable();
        let mut old = std::mem::take(&mut self.images);
        self.images = now
            .into_iter()
            .map(|(base, end)| {
                let table =
                    old.iter_mut().find(|i| i.base == base && i.end == end).and_then(|i| i.table.take());
                Image { base, end, table }
            })
            .collect();
        if self.infos.len() > 200_000 {
            self.infos.clear();
        }
    }

    fn image_of(&self, pc: u64) -> Option<usize> {
        let i = self.images.partition_point(|m| m.base <= pc).checked_sub(1)?;
        (pc < self.images[i].end).then_some(i)
    }

    /// The function entry of `pc` in image `i`: `None` for a leaf (no entry).
    fn function(&mut self, i: usize, pc: u64) -> Option<[u32; 3]> {
        let base = self.images[i].base;
        let table = self.images[i].table.get_or_insert_with(|| table_of(base));
        let rva = u32::try_from(pc - base).ok()?;
        let at = table.partition_point(|f| f[0] <= rva).checked_sub(1)?;
        let f = table[at];
        (rva < f[1]).then_some(f)
    }

    /// The unwind data at `address`: header, codes, the chained entry.
    #[allow(clippy::map_entry)]
    fn info(&mut self, address: u64) -> Option<&[u8]> {
        if !self.infos.contains_key(&address) {
            let mut head = [0u8; 4];
            if !peek(address, &mut head) {
                return None;
            }
            let codes = usize::from(head[2]).div_ceil(2) * 2;
            let len = 4 + 2 * codes + if head[0] >> 3 & 4 != 0 { 12 } else { 0 };
            let mut all = vec![0u8; len];
            if !peek(address, &mut all) {
                return None;
            }
            self.infos.insert(address, all.into_boxed_slice());
        }
        self.infos.get(&address).map(|b| &b[..])
    }

    /// One frame up from `regs` (`regs[4]` the stack pointer) at `rip`:
    /// `false` when the walk cannot go on.
    fn up(&mut self, regs: &mut [u64; 16], rip: &mut u64, stack: &Stack, leaf: bool) -> bool {
        let pc = *rip;
        let Some(i) = self.image_of(pc) else {
            return false;
        };
        let base = self.images[i].base;
        let entry = self.function(i, pc);
        // A leaf, or the return of an epilog: the return address on top.
        let at_ret = leaf && {
            let mut b = [0u8; 1];
            peek(pc, &mut b) && b[0] == 0xC3
        };
        if let Some(f) = entry.filter(|_| !at_ret) {
            let mut unwind = f[2];
            let mut offset = Some((pc - base) as u32 - f[0]);
            for _ in 0..8 {
                let Some(info) = self.info(base + u64::from(unwind)).map(<[u8]>::to_vec) else {
                    return false;
                };
                match apply(&info, offset, regs, stack) {
                    Applied::Done => {}
                    Applied::Machine(r) => {
                        *rip = r;
                        return true;
                    }
                    Applied::Lost => return false,
                }
                if info[0] >> 3 & 4 == 0 {
                    break;
                }
                // The chained entry: its unwind data, all of it applying.
                let n = info.len();
                unwind = u32::from_le_bytes(info[n - 4..].try_into().unwrap_or_default());
                offset = None;
            }
        }
        let Some(ret) = stack.read(regs[4]) else {
            return false;
        };
        *rip = ret;
        regs[4] = regs[4].wrapping_add(8);
        true
    }
}

enum Applied {
    Done,
    /// A machine frame: the return address it held.
    Machine(u64),
    Lost,
}

/// Undoes the prolog an unwind data describes (x64: `UNWIND_INFO` and its
/// codes); `offset`, the place in the function, leaves out what the prolog
/// had not done yet.
fn apply(info: &[u8], offset: Option<u32>, regs: &mut [u64; 16], stack: &Stack) -> Applied {
    let (prolog, count) = (u32::from(info[1]), usize::from(info[2]));
    let (fr, fo) = (usize::from(info[3] & 15), u64::from(info[3] >> 4));
    let code = |k: usize| -> Option<(u8, u8, u8)> {
        let b = info.get(4 + 2 * k..6 + 2 * k)?;
        Some((b[0], b[1] & 15, b[1] >> 4))
    };
    let slot = |k: usize| -> u64 { info.get(4 + 2 * k..6 + 2 * k).map_or(0, |b| u64::from(u16::from_le_bytes([b[0], b[1]]))) };
    let mut k = 0;
    while k < count {
        let Some((at, op, arg)) = code(k) else {
            return Applied::Lost;
        };
        let slots = match op {
            1 => if arg == 0 { 2 } else { 3 },
            4 | 6 | 8 => 2,
            5 | 7 | 9 => 3,
            _ => 1,
        };
        let done = offset.is_none_or(|o| o >= prolog || u32::from(at) <= o);
        if done {
            let r = usize::from(arg);
            match op {
                0 => {
                    let Some(v) = stack.read(regs[4]) else {
                        return Applied::Lost;
                    };
                    regs[r] = v;
                    regs[4] = regs[4].wrapping_add(8);
                }
                1 => regs[4] = regs[4].wrapping_add(if arg == 0 { slot(k + 1) * 8 } else { slot(k + 1) | slot(k + 2) << 16 }),
                2 => regs[4] = regs[4].wrapping_add(u64::from(arg) * 8 + 8),
                3 => regs[4] = regs[fr].wrapping_sub(fo * 16),
                4 | 5 => {
                    let off = if op == 4 { slot(k + 1) * 8 } else { slot(k + 1) | slot(k + 2) << 16 };
                    let Some(v) = stack.read(regs[4].wrapping_add(off)) else {
                        return Applied::Lost;
                    };
                    regs[r] = v;
                }
                10 => {
                    let at = regs[4].wrapping_add(if arg == 1 { 8 } else { 0 });
                    let (Some(ip), Some(sp)) = (stack.read(at), stack.read(at.wrapping_add(24))) else {
                        return Applied::Lost;
                    };
                    regs[4] = sp;
                    return Applied::Machine(ip);
                }
                _ => {}
            }
        }
        k += slots;
    }
    Applied::Done
}

/// A copy of an image's function table, by its headers; empty if unread.
fn table_of(base: u64) -> Vec<[u32; 3]> {
    let read = || -> Option<Vec<[u32; 3]>> {
        let pe = base + u64::from(peek_u32(base + 0x3c)?);
        if peek_u32(pe)? != 0x4550 {
            return None;
        }
        let mut magic = [0u8; 2];
        if !peek(pe + 24, &mut magic) || u16::from_le_bytes(magic) != 0x20b {
            return None;
        }
        // The exception directory: optional header + 112, the fourth entry.
        let (rva, size) = (peek_u32(pe + 24 + 112 + 3 * 8)?, peek_u32(pe + 24 + 112 + 3 * 8 + 4)?);
        if rva == 0 || size == 0 || size > MOST_TABLE {
            return None;
        }
        let mut raw = vec![0u8; size as usize / 12 * 12];
        if !peek(base + u64::from(rva), &mut raw) {
            return None;
        }
        Some(
            raw.chunks_exact(12)
                .map(|c| {
                    let w = |i: usize| u32::from_le_bytes([c[i], c[i + 1], c[i + 2], c[i + 3]]);
                    [w(0), w(4), w(8)]
                })
                .collect(),
        )
    };
    read().unwrap_or_default()
}

/// Stops the thread, takes its registers and a copy of the top of its
/// stack, lets it go, then walks the copy. The frames' count, or `None`.
///
/// # Safety
/// `h` a thread handle with suspend, context and query rights, not this
/// thread.
/// `tid`'s place ([`place_is`]) is read into `place` while the thread is
/// stopped, so the place and the stack are of the same moment (0: none).
unsafe fn take(
    h: HANDLE,
    tid: u32,
    place: &mut u8,
    walker: &mut Walker,
    stack: &mut [u8],
    frames: &mut [u64; MOST_FRAMES],
) -> Option<usize> {
    // SAFETY: a plain struct.
    let mut ctx: Ctx = unsafe { std::mem::zeroed() };
    ctx.0.ContextFlags = CONTEXT_CONTROL_AMD64 | CONTEXT_INTEGER_AMD64;
    // --- stopped: no allocation, no lock from here to the resume.
    // SAFETY: the caller's handle.
    if unsafe { SuspendThread(h) } == u32::MAX {
        return None;
    }
    // SAFETY: as above.
    let got = unsafe { GetThreadContext(h, &mut ctx.0) } != 0;
    *place = if tid == 0 { crate::submitzones::NONE } else { place_of(tid) };
    let mut copied = 0usize;
    if got {
        let rsp = ctx.0.Rsp;
        // SAFETY: a plain struct.
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of this process's memory.
        if unsafe { VirtualQuery(rsp as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } != 0
            && mbi.State == MEM_COMMIT
            // A guard page read would lose its guard (the thread's stack
            // could not grow any more); memory that cannot be read is left.
            && mbi.Protect & (PAGE_GUARD | PAGE_NOACCESS) == 0
        {
            let end = mbi.BaseAddress as u64 + mbi.RegionSize as u64;
            let want = (end.saturating_sub(rsp) as usize).min(stack.len());
            if peek(rsp, &mut stack[..want]) {
                copied = want;
            } else if want > 4096 && peek(rsp, &mut stack[..4096]) {
                copied = 4096;
            }
        }
    }
    // SAFETY: the caller's handle, suspended above.
    unsafe { ResumeThread(h) };
    // --- running again.
    if !got {
        return None;
    }
    let c = &ctx.0;
    let mut regs = [
        c.Rax, c.Rcx, c.Rdx, c.Rbx, c.Rsp, c.Rbp, c.Rsi, c.Rdi, c.R8, c.R9, c.R10, c.R11, c.R12, c.R13, c.R14, c.R15,
    ];
    let mut rip = c.Rip;
    let stack = Stack { rsp: c.Rsp, bytes: &stack[..copied] };
    let mut n = 0;
    frames[n] = rip;
    n += 1;
    while n < MOST_FRAMES {
        let before = regs[4];
        if !walker.up(&mut regs, &mut rip, &stack, n == 1) || rip == 0 || regs[4] <= before {
            break;
        }
        frames[n] = rip;
        n += 1;
    }
    Some(n)
}

fn write(
    out: &std::path::Path,
    counts: &HashMap<Key, Count>,
    names: &[String],
    stats: &Stats,
    elapsed: Duration,
) -> std::io::Result<()> {
    let tmp = out.with_extension("tmp");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
    writeln!(
        f,
        "# larp cpu sampler: tick_ms={} ticks={} preparing_ticks={} samples={} failed={} lost={} distinct={} seconds={:.0} long_submit_ticks={} long_submit_ms={} stale_slots={} skipped={}",
        TICK.as_millis(),
        stats.ticks,
        stats.preparing_ticks,
        stats.samples,
        stats.failed,
        stats.lost,
        counts.len(),
        elapsed.as_secs_f64(),
        stats.long_submit_ticks,
        LONG_SUBMIT_MS,
        STALE_SLOTS.load(Relaxed),
        stats.skipped
    )?;
    // SAFETY: plain calls; a snapshot of ours.
    unsafe {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, 0);
        if snap != INVALID_HANDLE_VALUE {
            let mut m: MODULEENTRY32W = std::mem::zeroed();
            m.dwSize = std::mem::size_of::<MODULEENTRY32W>() as u32;
            let mut ok = Module32FirstW(snap, &mut m) != 0;
            while ok {
                let len = m.szExePath.iter().position(|&c| c == 0).unwrap_or(m.szExePath.len());
                writeln!(
                    f,
                    "module {:x} {:x} {}",
                    m.modBaseAddr as u64,
                    m.modBaseSize,
                    String::from_utf16_lossy(&m.szExePath[..len])
                )?;
                ok = Module32NextW(snap, &mut m) != 0;
            }
            CloseHandle(snap);
        }
    }
    // samples, cycles, thread, place, preparing, stack.
    for ((id, place, preparing, stack), c) in counts {
        write!(
            f,
            "{}\t{}\t{}\t{}\t{}\t",
            c.samples,
            c.cycles,
            names[*id as usize],
            crate::submitzones::published_name(*place),
            *preparing
        )?;
        for (i, a) in stack.iter().enumerate() {
            if i > 0 {
                f.write_all(b" ")?;
            }
            write!(f, "{a:x}")?;
        }
        f.write_all(b"\n")?;
    }
    f.flush()?;
    drop(f);
    std::fs::rename(&tmp, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    #[inline(never)]
    fn spin_inner(stop: &AtomicBool) -> u64 {
        let mut x = 1u64;
        while !stop.load(Ordering::Relaxed) {
            x = std::hint::black_box(x.wrapping_mul(6364136223846793005).wrapping_add(1));
        }
        x
    }

    #[inline(never)]
    fn spin_outer(stop: &AtomicBool) -> u64 {
        std::hint::black_box(spin_inner(stop)) + 1
    }

    #[test]
    fn a_busy_thread_is_sampled_with_its_callers() {
        static STOP: AtomicBool = AtomicBool::new(false);
        static TID: AtomicU32 = AtomicU32::new(0);
        let worker = std::thread::spawn(|| {
            // SAFETY: plain call.
            TID.store(unsafe { GetCurrentThreadId() }, Ordering::SeqCst);
            spin_outer(&STOP)
        });
        while TID.load(Ordering::SeqCst) == 0 {
            std::thread::yield_now();
        }
        // SAFETY: plain call.
        let h = unsafe {
            OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_LIMITED_INFORMATION, 0, TID.load(Ordering::SeqCst))
        };
        assert!(!h.is_null());
        let mut stack = vec![0u8; STACK_COPY];
        let mut walker = Walker::new();
        let mut frames = [0u64; MOST_FRAMES];
        let inner = spin_inner as usize as u64;
        let outer = spin_outer as usize as u64;
        let (mut hits, mut deep) = (0, 0);
        for _ in 0..200 {
            std::thread::sleep(Duration::from_millis(1));
            // SAFETY: a thread of this test, not this one.
            let mut place = 0;
            if let Some(n) = unsafe { take(h, 0, &mut place, &mut walker, &mut stack, &mut frames) } {
                // spin_inner at the leaf or just above it (an unoptimized
                // build calls helpers from the loop), spin_outer above that.
                let within = |a: u64, f: u64| a >= f && a < f + 0x400;
                if let Some(at) = frames[..n.min(4)].iter().position(|&a| within(a, inner)) {
                    hits += 1;
                    if frames[at + 1..n].iter().any(|&a| within(a, outer)) {
                        deep += 1;
                    }
                }
            }
        }
        STOP.store(true, Ordering::SeqCst);
        worker.join().unwrap();
        // SAFETY: ours.
        unsafe { CloseHandle(h) };
        assert!(hits > 100, "the leaf was seen {hits} times of 200");
        assert!(deep > hits * 9 / 10, "the caller was found in {deep} of {hits}");
    }

    #[test]
    fn a_place_is_seen_by_thread_id_and_cleared_when_the_thread_ends() {
        static TID: AtomicU32 = AtomicU32::new(0);
        static GO: AtomicBool = AtomicBool::new(false);
        let t = std::thread::spawn(|| {
            // SAFETY: plain call.
            TID.store(unsafe { GetCurrentThreadId() }, Ordering::SeqCst);
            place_is(6);
            while !GO.load(Ordering::SeqCst) {
                std::thread::yield_now();
            }
        });
        while TID.load(Ordering::SeqCst) == 0 {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(20));
        let tid = TID.load(Ordering::SeqCst);
        let slot = SLOT_TID.iter().position(|t| t.load(Ordering::SeqCst) == tid).expect("a slot for the thread");
        assert_eq!(SLOT_PLACE[slot].load(Ordering::SeqCst), 6);
        GO.store(true, Ordering::SeqCst);
        t.join().unwrap();
        assert!(SLOT_TID.iter().all(|t| t.load(Ordering::SeqCst) != tid), "the slot is given back");
    }

    #[test]
    fn this_process_threads_are_opened_with_their_names() {
        static GO: AtomicBool = AtomicBool::new(false);
        let t = std::thread::Builder::new()
            .name("probe-thread-7".into())
            .spawn(|| {
                while !GO.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(1));
                }
            })
            .unwrap();
        // SAFETY: plain call.
        let (pid, me) = unsafe { (GetCurrentProcessId(), GetCurrentThreadId()) };
        let (mut threads, mut names, mut ids) = (Vec::new(), Vec::new(), HashMap::new());
        refresh(pid, me, &mut threads, &mut names, &mut ids);
        GO.store(true, Ordering::SeqCst);
        t.join().unwrap();
        assert!(threads.len() >= 2, "{} threads", threads.len());
        assert!(names.iter().any(|n| n == "probe-thread"), "{names:?}");
        for t in threads {
            // SAFETY: ours.
            unsafe { CloseHandle(t.handle) };
        }
    }

    #[test]
    fn the_file_is_written_as_the_reader_reads_it() {
        let dir = std::env::temp_dir().join(format!("larp-cpu-sampler-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("cpu-samples.txt");
        let mut counts: HashMap<Key, Count> = HashMap::new();
        counts.insert((0, 6, 1, vec![1, 0xa, 0xff].into()), Count { samples: 3, cycles: 7 });
        counts.insert((1, crate::submitzones::NONE, 0, vec![2].into()), Count { samples: 1, cycles: 0 });
        let names = vec!["worker".to_owned(), "other".to_owned()];
        let stats = Stats { ticks: 10, skipped: 0, preparing_ticks: 4, long_submit_ticks: 0, samples: 4, failed: 0, lost: 0 };
        write(&out, &counts, &names, &stats, Duration::from_secs(5)).unwrap();
        let text = std::fs::read_to_string(&out).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let mut lines = text.lines();
        let head = lines.next().unwrap();
        assert!(head.starts_with("# larp cpu sampler: tick_ms=4 ticks=10 preparing_ticks=4 samples=4"), "{head}");
        assert!(text.lines().any(|l| l.starts_with("module ") && l.split(' ').count() >= 4), "{text}");
        assert!(text.lines().any(|l| l == "3\t7\tworker\tsteps\t1\t1 a ff"), "{text}");
        assert!(text.lines().any(|l| l == "1\t0\tother\t-\t0\t2"), "{text}");
    }

    #[test]
    fn walking_garbage_stops_without_a_fault() {
        let mut walker = Walker::new();
        let me = a_busy_thread_is_sampled_with_its_callers as usize as u64;
        let i = walker.image_of(me).expect("this test's own image");
        let (lo, hi) = (walker.images[i].base, walker.images[i].end);
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut bytes = vec![0u8; 4096];
        let mut walks = 0;
        for round in 0..20_000 {
            for b in bytes.chunks_exact_mut(8) {
                // Some words point into the image, as return addresses would.
                let w = if next() % 3 == 0 { lo + next() % (hi - lo) } else { next() };
                b.copy_from_slice(&w.to_le_bytes());
            }
            let rsp = 0x1000_0000u64 + (round as u64) * 64;
            let stack = Stack { rsp, bytes: &bytes };
            let mut regs = [0u64; 16];
            for r in &mut regs {
                *r = if next() % 2 == 0 { rsp + next() % 4096 } else { next() };
            }
            regs[4] = rsp;
            let mut rip = lo + next() % (hi - lo);
            for depth in 0..MOST_FRAMES {
                let before = regs[4];
                if !walker.up(&mut regs, &mut rip, &stack, depth == 0) || rip == 0 || regs[4] <= before {
                    break;
                }
            }
            walks += 1;
        }
        assert_eq!(walks, 20_000);
    }

    #[test]
    fn reads_outside_memory_fail_instead_of_faulting() {
        let mut b = [0u8; 8];
        assert!(!peek(0x2000_0002_0028, &mut b));
        assert!(!peek(8, &mut b));
        assert!(table_of(0x2000_0000_0000).is_empty());
        let v = 0x1122_3344_5566_7788u64;
        assert!(peek(&v as *const u64 as u64, &mut b));
        assert_eq!(u64::from_le_bytes(b), v);
    }

    #[test]
    fn waits_are_told_with_the_place_they_are_in() {
        use crate::submitzones::{published_name, submitting};
        assert_eq!(published_name(crate::submitzones::NONE), "-");
        assert_eq!(published_name(12), "small_send");
        assert_eq!(published_name(12 | 3 << 5), "small_send+host_call");
        assert_eq!(published_name(31 | 3 << 5), "-+host_call");
        assert_eq!(published_name(22 | 3 << 5), "present+host_call");
        assert!(submitting(12) && submitting(12 | 3 << 5) && submitting(0));
        assert!(!submitting(22 | 3 << 5) && !submitting(31 | 3 << 5) && !submitting(crate::submitzones::NONE));
    }

    /// The whole sampler for a minute over threads doing what the title's
    /// and ours do: born and ended all the time, asleep and waiting, in
    /// the heap and in files, deep in calls, unwinding a panic, loading and
    /// dropping a library. `cargo test -- --ignored sampler_survives`.
    #[test]
    #[ignore = "a minute long"]
    fn sampler_survives_a_busy_process() {
        use std::sync::{Arc, Condvar, Mutex};
        static STOP: AtomicBool = AtomicBool::new(false);
        static SAMPLER: AtomicBool = AtomicBool::new(false);
        let dir = std::env::temp_dir().join(format!("larp-cpu-sampler-stress-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("cpu-samples.txt");
        let sampler = {
            let out = out.clone();
            std::thread::Builder::new().name("larp-cpu-sampler".into()).spawn(move || run(&out, &SAMPLER)).unwrap()
        };
        let mut work = Vec::new();
        // Born and ended all the time.
        work.push(std::thread::spawn(|| {
            while !STOP.load(Ordering::Relaxed) {
                let t: Vec<_> = (0..8)
                    .map(|i| std::thread::Builder::new().name(format!("short-{i}")).spawn(move || (0..2000u64).sum::<u64>()).unwrap())
                    .collect();
                t.into_iter().for_each(|t| drop(t.join()));
            }
        }));
        // Asleep and waiting on a condition.
        let pair = Arc::new((Mutex::new(0u64), Condvar::new()));
        for i in 0..4 {
            let pair = pair.clone();
            work.push(std::thread::spawn(move || {
                while !STOP.load(Ordering::Relaxed) {
                    let (m, c) = &*pair;
                    let g = m.lock().unwrap();
                    let _g = c.wait_timeout(g, Duration::from_millis(1 + i)).unwrap();
                    std::thread::sleep(Duration::from_micros(300));
                }
            }));
        }
        work.push({
            let pair = pair.clone();
            std::thread::spawn(move || {
                while !STOP.load(Ordering::Relaxed) {
                    *pair.0.lock().unwrap() += 1;
                    pair.1.notify_all();
                    std::thread::yield_now();
                }
            })
        });
        // In the heap and in files.
        for i in 0..3 {
            let dir = dir.clone();
            work.push(std::thread::spawn(move || {
                let path = dir.join(format!("f{i}"));
                let mut n = 0u64;
                while !STOP.load(Ordering::Relaxed) {
                    let v: Vec<Vec<u8>> = (0..64).map(|k| vec![k as u8; 1 + (n as usize * 37 + k) % 70_000]).collect();
                    n += v.iter().map(|x| x.len() as u64).sum::<u64>() % 7;
                    std::fs::write(&path, &v[(n % 64) as usize]).unwrap();
                    let _ = std::fs::read(&path).unwrap();
                }
            }));
        }
        // Deep in calls, with big frames.
        #[inline(never)]
        fn deep(n: u32) -> u64 {
            let mut a = [0u64; 64];
            a[(n % 64) as usize] = u64::from(n);
            std::hint::black_box(&mut a);
            if n == 0 { a.iter().sum() } else { deep(n - 1).wrapping_add(a[3]) }
        }
        for _ in 0..2 {
            work.push(std::thread::spawn(|| {
                while !STOP.load(Ordering::Relaxed) {
                    std::hint::black_box(deep(400));
                }
            }));
        }
        // Unwinding panics.
        work.push(std::thread::spawn(|| {
            let hook = std::panic::take_hook();
            std::panic::set_hook(Box::new(|_| {}));
            while !STOP.load(Ordering::Relaxed) {
                let _ = std::panic::catch_unwind(|| {
                    if std::hint::black_box(true) {
                        panic!("on purpose");
                    }
                });
            }
            std::panic::set_hook(hook);
        }));
        // Loading and dropping libraries between the sampler's image lists.
        work.push(std::thread::spawn(|| {
            use windows_sys::Win32::{Foundation::FreeLibrary, System::LibraryLoader::LoadLibraryW};
            let names: Vec<Vec<u16>> =
                ["winmm.dll", "dbghelp.dll", "version.dll"].iter().map(|n| n.encode_utf16().chain([0]).collect()).collect();
            while !STOP.load(Ordering::Relaxed) {
                for n in &names {
                    // SAFETY: system libraries, loaded and freed again.
                    unsafe {
                        let h = LoadLibraryW(n.as_ptr());
                        if !h.is_null() {
                            FreeLibrary(h);
                        }
                    }
                }
                std::thread::sleep(Duration::from_millis(3));
            }
        }));
        std::thread::sleep(Duration::from_secs(65));
        STOP.store(true, Ordering::SeqCst);
        work.into_iter().for_each(|t| t.join().unwrap());
        SAMPLER.store(true, Ordering::SeqCst);
        sampler.join().unwrap();
        let text = std::fs::read_to_string(&out).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let head = text.lines().next().unwrap();
        eprintln!("{head}");
        let field = |k: &str| -> u64 { head.split(&format!("{k}=")).nth(1).unwrap().split(' ').next().unwrap().parse().unwrap() };
        assert!(field("samples") > 10_000, "{head}");
        assert!(field("failed") * 100 < field("samples"), "{head}");
        // The deep calls were walked many frames up.
        assert!(text.lines().any(|l| l.split('\t').nth(5).is_some_and(|s| s.split(' ').count() >= 30)), "no deep stack");
    }

    #[test]
    fn a_gone_threads_slot_is_given_back() {
        // An id no thread has: a slot left behind by a thread gone.
        let gone = 0xFFFF_FFF0u32;
        let i = SLOT_TID
            .iter()
            .position(|t| t.compare_exchange(0, gone, Relaxed, Relaxed).is_ok())
            .expect("a free slot");
        SLOT_PLACE[i].store(12, Relaxed);
        let before = STALE_SLOTS.load(Relaxed);
        forget_slots_of(gone);
        assert_eq!(SLOT_TID[i].load(Relaxed), 0);
        assert_eq!(SLOT_PLACE[i].load(Relaxed), crate::submitzones::NONE);
        assert!(STALE_SLOTS.load(Relaxed) > before);
    }
}
