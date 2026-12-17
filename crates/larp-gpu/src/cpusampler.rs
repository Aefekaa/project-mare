//! A sampling CPU profiler of our own, for finding where a frame's
//! preparation goes on this host (`LARP_CPU_SAMPLER=1`, off by default).
//!
//! A thread of ours wakes every [`TICK`] and looks at every thread of the
//! process: one that ran since the last look (`QueryThreadCycleTime`), or
//! one inside a place of the submit path ([`crate::submitzones`], waits
//! included), is stopped (`SuspendThread`), its registers and the top of its
//! stack taken, and let go again; only then is the copy walked (the unwind
//! data of the images, `RtlVirtualUnwind`). Nothing is allocated and no lock
//! taken while a thread is stopped. Each sample carries the thread's name,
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
    CONTEXT, CONTEXT_CONTROL_AMD64, CONTEXT_INTEGER_AMD64, GetThreadContext, RtlLookupFunctionEntry, RtlVirtualUnwind,
    UNW_FLAG_NHANDLER,
};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, MODULEENTRY32W, Module32FirstW, Module32NextW, TH32CS_SNAPMODULE, TH32CS_SNAPTHREAD,
    THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualAlloc, VirtualQuery,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcessId, GetCurrentThread, GetCurrentThreadId, GetThreadDescription, OpenThread, ResumeThread,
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
/// Behind the copy, never written: an unwind that reads past the copied
/// part reads zeros (pages never touched cost no memory).
const STACK_TAIL: usize = 1024 * 1024;
const MOST_FRAMES: usize = 40;
/// Distinct stacks kept whole; past it a stack is kept by its first
/// [`SHORT_FRAMES`], and past [`MOST_ENTRIES`] a sample is only counted.
const WHOLE_ENTRIES: usize = 100_000;
const SHORT_FRAMES: usize = 6;
const MOST_ENTRIES: usize = 160_000;

/// The place of each thread that entered one ([`place_is`]), by thread id.
const SLOTS: usize = 256;
static SLOT_TID: [AtomicU32; SLOTS] = [const { AtomicU32::new(0) }; SLOTS];
static SLOT_PLACE: [AtomicU8; SLOTS] = [const { AtomicU8::new(crate::submitzones::NONE) }; SLOTS];

struct Slot(usize);

impl Slot {
    fn claim() -> Self {
        // SAFETY: plain call.
        let tid = unsafe { GetCurrentThreadId() };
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

/// This thread is now in `place` ([`crate::submitzones`]).
pub(crate) fn place_is(place: u8) {
    let _ = MY_SLOT.try_with(|s| {
        if s.0 < SLOTS {
            SLOT_PLACE[s.0].store(place, Relaxed);
        }
    });
}

/// The submit path's places (`Place::Lock` to `Place::Sync`) and the waits
/// inside them.
fn submitting(place: u8) -> bool {
    place <= 16 || (26..=28).contains(&place)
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
type Key = (u32, u8, bool, Box<[u64]>);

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
    let _ = std::thread::Builder::new().name("larp-cpu-sampler".into()).spawn(move || run(&out));
}

fn stack_buffer() -> &'static mut [u8] {
    let len = STACK_COPY + STACK_TAIL;
    // SAFETY: a fresh allocation of ours, never freed (one per process).
    unsafe {
        let p = VirtualAlloc(std::ptr::null(), len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        assert!(!p.is_null(), "cpu sampler: no memory for the stack copy");
        std::slice::from_raw_parts_mut(p.cast::<u8>(), len)
    }
}

fn run(out: &std::path::Path) {
    // SAFETY: plain calls on this thread.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
    // SAFETY: plain call.
    let (pid, me) = unsafe { (GetCurrentProcessId(), GetCurrentThreadId()) };
    let mut names: Vec<String> = Vec::new();
    let mut name_ids: HashMap<String, u32> = HashMap::new();
    let mut threads: Vec<Watched> = Vec::new();
    let mut counts: HashMap<Key, Count> = HashMap::new();
    let stack = stack_buffer();
    let mut frames = [0u64; MOST_FRAMES];
    let mut places: Vec<(u32, u8)> = Vec::with_capacity(SLOTS);
    let mut stats = Stats::default();
    let started = Instant::now();
    let mut refreshed = Instant::now() - REFRESH_EVERY;
    let mut written = Instant::now();
    loop {
        std::thread::sleep(TICK);
        stats.ticks += 1;
        if refreshed.elapsed() >= REFRESH_EVERY {
            refreshed = Instant::now();
            refresh(pid, me, &mut threads, &mut names, &mut name_ids);
        }
        places.clear();
        for (t, p) in SLOT_TID.iter().zip(&SLOT_PLACE) {
            let (tid, place) = (t.load(Relaxed), p.load(Relaxed));
            if tid != 0 && place != crate::submitzones::NONE {
                places.push((tid, place));
            }
        }
        let preparing = places.iter().any(|&(_, p)| submitting(p));
        stats.preparing_ticks += u64::from(preparing);
        for t in &mut threads {
            let mut now = 0u64;
            // SAFETY: a handle of ours.
            if unsafe { QueryThreadCycleTime(t.handle, &mut now) } == 0 {
                continue;
            }
            let ran = now.wrapping_sub(t.cycles);
            t.cycles = now;
            let place = places.iter().find(|&&(tid, _)| tid == t.tid).map_or(crate::submitzones::NONE, |&(_, p)| p);
            if ran == 0 && place == crate::submitzones::NONE {
                continue;
            }
            // SAFETY: the handle has the rights; the stack copy reads only
            // the committed region the stack pointer is in.
            let Some(n) = (unsafe { take(t.handle, stack, &mut frames) }) else {
                stats.failed += 1;
                continue;
            };
            stats.samples += 1;
            let whole = counts.len() < WHOLE_ENTRIES;
            let key: Key = (t.name, place, preparing, frames[..if whole { n } else { n.min(SHORT_FRAMES) }].into());
            let entry = if counts.len() < MOST_ENTRIES {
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
            if let Err(e) = write(out, &counts, &names, &stats, started.elapsed()) {
                tracing::warn!("cpu sampler: could not write {}: {e}", out.display());
            }
            // SAFETY: as above.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
            written = Instant::now();
        }
    }
}

#[derive(Default)]
struct Stats {
    ticks: u64,
    preparing_ticks: u64,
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

/// Stops the thread, takes its registers and the top of its stack, lets it
/// go, then walks the copy. The frames' count, or `None`.
///
/// # Safety
/// `h` a thread handle with suspend, context and query rights, not this
/// thread; `stack` at least [`STACK_COPY`] bytes, with a never-written tail.
unsafe fn take(h: HANDLE, stack: &mut [u8], frames: &mut [u64; MOST_FRAMES]) -> Option<usize> {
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
    let mut copied = 0usize;
    if got {
        let rsp = ctx.0.Rsp as usize;
        // SAFETY: a plain struct.
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of this process's memory.
        if unsafe { VirtualQuery(rsp as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } != 0
            && mbi.State == MEM_COMMIT
        {
            let end = mbi.BaseAddress as usize + mbi.RegionSize;
            copied = end.saturating_sub(rsp).min(STACK_COPY);
            // SAFETY: committed memory of the stopped thread's stack.
            unsafe { std::ptr::copy_nonoverlapping(rsp as *const u8, stack.as_mut_ptr(), copied) };
        }
    }
    // SAFETY: the caller's handle, suspended above.
    unsafe { ResumeThread(h) };
    // --- running again.
    if !got {
        return None;
    }
    let orig_rsp = ctx.0.Rsp;
    let base = stack.as_ptr() as u64;
    // The walk runs on the copy: stack registers moved into it.
    ctx.0.Rsp = base;
    if ctx.0.Rbp >= orig_rsp && ctx.0.Rbp < orig_rsp + copied as u64 {
        ctx.0.Rbp = ctx.0.Rbp - orig_rsp + base;
    }
    let top = base + copied as u64;
    let mut n = 0;
    frames[n] = ctx.0.Rip;
    n += 1;
    while n < MOST_FRAMES {
        let pc = ctx.0.Rip;
        let mut image = 0u64;
        // SAFETY: a lookup in the process's unwind tables.
        let entry = unsafe { RtlLookupFunctionEntry(pc, &mut image, std::ptr::null_mut()) };
        if entry.is_null() {
            // A leaf: the return address on top.
            if ctx.0.Rsp + 8 > top {
                break;
            }
            // SAFETY: inside the copy.
            ctx.0.Rip = unsafe { (ctx.0.Rsp as *const u64).read_unaligned() };
            ctx.0.Rsp += 8;
        } else {
            let mut data = std::ptr::null_mut();
            let mut frame = 0u64;
            // SAFETY: the context points into the copy; a read past the
            // copied part lands in the buffer's untouched tail (zeros), and
            // a stack pointer that leaves the copy ends the walk below.
            unsafe {
                RtlVirtualUnwind(
                    UNW_FLAG_NHANDLER,
                    image,
                    pc,
                    entry,
                    &mut ctx.0,
                    &mut data,
                    &mut frame,
                    std::ptr::null_mut(),
                )
            };
        }
        if ctx.0.Rip == 0 || ctx.0.Rsp < base || ctx.0.Rsp >= top {
            break;
        }
        frames[n] = ctx.0.Rip;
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
        "# larp cpu sampler: tick_ms={} ticks={} preparing_ticks={} samples={} failed={} lost={} distinct={} seconds={:.0}",
        TICK.as_millis(),
        stats.ticks,
        stats.preparing_ticks,
        stats.samples,
        stats.failed,
        stats.lost,
        counts.len(),
        elapsed.as_secs_f64()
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
            crate::submitzones::name(*place),
            u8::from(*preparing)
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
        let stack = stack_buffer();
        let mut frames = [0u64; MOST_FRAMES];
        let inner = spin_inner as usize as u64;
        let outer = spin_outer as usize as u64;
        let (mut hits, mut deep) = (0, 0);
        for _ in 0..200 {
            std::thread::sleep(Duration::from_millis(1));
            // SAFETY: a thread of this test, not this one.
            if let Some(n) = unsafe { take(h, stack, &mut frames) } {
                // The leaf in spin_inner, its caller spin_outer one frame up.
                if frames[0] >= inner && frames[0] < inner + 0x400 {
                    hits += 1;
                    if n > 2 && frames[1..n].iter().any(|&a| a >= outer && a < outer + 0x400) {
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
        counts.insert((0, 6, true, vec![1, 0xa, 0xff].into()), Count { samples: 3, cycles: 7 });
        counts.insert((1, crate::submitzones::NONE, false, vec![2].into()), Count { samples: 1, cycles: 0 });
        let names = vec!["worker".to_owned(), "other".to_owned()];
        let stats = Stats { ticks: 10, preparing_ticks: 4, samples: 4, failed: 0, lost: 0 };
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
}
