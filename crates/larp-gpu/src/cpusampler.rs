//! A sampling CPU profiler of our own, for finding where a frame's
//! preparation goes on this host (`LARP_CPU_SAMPLER=1`, off by default).
//!
//! A thread of ours wakes every [`TICK`], looks at every thread of the
//! process that ran since the last look (`QueryThreadCycleTime`), stops it
//! (`SuspendThread`), takes its registers and a copy of the top of its
//! stack, lets it go again, and only then walks the copy (the unwind data of
//! the images, `RtlVirtualUnwind`). Nothing is allocated and no lock is taken
//! while a thread is stopped, so a thread stopped inside the heap or a lock
//! cannot hold the sampler up. Every [`WRITE_EVERY`] the counts are written
//! whole (the file replaced) to `cpu-samples.txt` in `LARP_CPU_SAMPLER_DIR`
//! (the working folder without it): one line per distinct (thread, stack),
//! addresses absolute, plus the modules of the process to read them with.

use std::collections::HashMap;
use std::io::Write as _;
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
use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcessId, GetCurrentThread, GetCurrentThreadId, GetThreadDescription, OpenThread,
    ResumeThread, SetThreadPriority, SuspendThread, THREAD_GET_CONTEXT,
    THREAD_PRIORITY_HIGHEST, THREAD_QUERY_LIMITED_INFORMATION, THREAD_SUSPEND_RESUME,
};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn QueryThreadCycleTime(thread: HANDLE, cycles: *mut u64) -> i32;
}

const TICK: Duration = Duration::from_millis(2);
const WRITE_EVERY: Duration = Duration::from_secs(20);
const REFRESH_EVERY: Duration = Duration::from_secs(2);
/// Bytes of stack copied above the stack pointer.
const STACK_COPY: usize = 32 * 1024;
const MOST_FRAMES: usize = 40;

#[repr(C, align(16))]
struct Ctx(CONTEXT);

struct Watched {
    tid: u32,
    handle: HANDLE,
    name: u32,
    cycles: u64,
    running: u64,
}

/// Starts the sampler when `LARP_CPU_SAMPLER=1`.
pub fn start() {
    if std::env::var("LARP_CPU_SAMPLER").ok().as_deref().map(str::trim) != Some("1") {
        return;
    }
    let dir = std::env::var_os("LARP_CPU_SAMPLER_DIR").map(std::path::PathBuf::from).unwrap_or_default();
    let out = dir.join("cpu-samples.txt");
    tracing::info!(
        "cpu sampler: every thread that ran is looked at every {} ms, its stack walked; counts written to {} every {} s (LARP_CPU_SAMPLER)",
        TICK.as_millis(),
        out.display(),
        WRITE_EVERY.as_secs()
    );
    let _ = std::thread::Builder::new().name("larp-cpu-sampler".into()).spawn(move || run(&out));
}

fn run(out: &std::path::Path) {
    // SAFETY: plain calls on this thread.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
    // SAFETY: plain call.
    let (pid, me) = unsafe { (GetCurrentProcessId(), GetCurrentThreadId()) };
    let mut names: Vec<String> = Vec::new();
    let mut name_ids: HashMap<String, u32> = HashMap::new();
    let mut threads: Vec<Watched> = Vec::new();
    let mut counts: HashMap<(u32, Box<[u64]>), u64> = HashMap::new();
    // Twice the copy: an unwind reading a little past the copied part stays in our buffer.
    let mut stack = vec![0u8; STACK_COPY * 2].into_boxed_slice();
    let mut frames = [0u64; MOST_FRAMES];
    let (mut ticks, mut samples, mut failed) = (0u64, 0u64, 0u64);
    let started = Instant::now();
    let mut refreshed = Instant::now() - REFRESH_EVERY;
    let mut written = Instant::now();
    loop {
        std::thread::sleep(TICK);
        ticks += 1;
        if refreshed.elapsed() >= REFRESH_EVERY {
            refreshed = Instant::now();
            refresh(pid, me, &mut threads, &mut names, &mut name_ids);
        }
        for t in &mut threads {
            let mut now = 0u64;
            // SAFETY: a handle of ours.
            if unsafe { QueryThreadCycleTime(t.handle, &mut now) } == 0 {
                continue;
            }
            let ran = now != t.cycles;
            t.cycles = now;
            if !ran {
                continue;
            }
            t.running += 1;
            // SAFETY: the handle has the rights; the stack copy reads only
            // the committed region the stack pointer is in.
            match unsafe { take(t.handle, &mut stack, &mut frames) } {
                Some(n) => {
                    samples += 1;
                    *counts.entry((t.name, frames[..n].into())).or_insert(0) += 1;
                }
                None => failed += 1,
            }
        }
        if written.elapsed() >= WRITE_EVERY {
            written = Instant::now();
            if let Err(e) = write(out, &counts, &names, &threads, ticks, samples, failed, started.elapsed()) {
                tracing::warn!("cpu sampler: could not write {}: {e}", out.display());
            }
        }
    }
}

/// Opens the threads of the process not opened yet and drops the gone.
fn refresh(pid: u32, me: u32, threads: &mut Vec<Watched>, names: &mut Vec<String>, ids: &mut HashMap<String, u32>) {
    // SAFETY: plain call.
    let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
    if snap == INVALID_HANDLE_VALUE {
        return;
    }
    let mut seen = Vec::new();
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
        threads.push(Watched { tid, handle: h, name, cycles, running: 0 });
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
    let name = name.trim_end_matches(|c: char| c.is_ascii_digit() || c == '-').to_owned();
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
/// `h` a thread handle with suspend, context and query rights, not this thread.
unsafe fn take(h: HANDLE, stack: &mut [u8], frames: &mut [u64; MOST_FRAMES]) -> Option<usize> {
    let mut ctx: Ctx = unsafe { std::mem::zeroed() };
    ctx.0.ContextFlags = CONTEXT_CONTROL_AMD64 | CONTEXT_INTEGER_AMD64;
    // --- stopped: no allocation, no lock from here to the resume.
    if unsafe { SuspendThread(h) } == u32::MAX {
        return None;
    }
    let got = unsafe { GetThreadContext(h, &mut ctx.0) } != 0;
    let mut copied = 0usize;
    if got {
        let rsp = ctx.0.Rsp as usize;
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(rsp as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } != 0
            && mbi.State == windows_sys::Win32::System::Memory::MEM_COMMIT
        {
            let end = mbi.BaseAddress as usize + mbi.RegionSize;
            copied = end.saturating_sub(rsp).min(STACK_COPY);
            // SAFETY: committed memory of the stopped thread's stack.
            unsafe { std::ptr::copy_nonoverlapping(rsp as *const u8, stack.as_mut_ptr(), copied) };
        }
    }
    unsafe { ResumeThread(h) };
    // --- running again.
    if !got {
        return None;
    }
    let orig_rsp = ctx.0.Rsp;
    let base = stack.as_ptr() as u64;
    let inside = |a: u64| a >= orig_rsp && a < orig_rsp + copied as u64;
    let moved = |a: u64| a - orig_rsp + base;
    // The walk runs on the copy: stack registers moved into it.
    ctx.0.Rsp = base;
    if inside(ctx.0.Rbp) {
        ctx.0.Rbp = moved(ctx.0.Rbp);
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
            // SAFETY: the unwind reads the stack through the context, which
            // points into the copy; a read past it is caught below by the
            // check of the stack pointer, not before (the copy's tail is
            // zeros-safe: the buffer is whole).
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

#[allow(clippy::too_many_arguments)]
fn write(
    out: &std::path::Path,
    counts: &HashMap<(u32, Box<[u64]>), u64>,
    names: &[String],
    threads: &[Watched],
    ticks: u64,
    samples: u64,
    failed: u64,
    elapsed: Duration,
) -> std::io::Result<()> {
    let tmp = out.with_extension("tmp");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
    writeln!(
        f,
        "# larp cpu sampler: tick_ms={} ticks={ticks} samples={samples} failed={failed} seconds={:.0}",
        TICK.as_millis(),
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
    let mut by_name: HashMap<u32, u64> = HashMap::new();
    for t in threads {
        *by_name.entry(t.name).or_insert(0) += t.running;
    }
    for (id, ran) in &by_name {
        writeln!(f, "thread {}\t{ran}", names[*id as usize])?;
    }
    let mut lines: Vec<_> = counts.iter().collect();
    lines.sort_unstable_by(|a, b| b.1.cmp(a.1));
    for ((id, stack), n) in lines {
        write!(f, "{n}\t{}\t", names[*id as usize])?;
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
        let mut stack = vec![0u8; STACK_COPY * 2].into_boxed_slice();
        let mut frames = [0u64; MOST_FRAMES];
        let inner = spin_inner as usize as u64;
        let outer = spin_outer as usize as u64;
        let (mut hits, mut deep) = (0, 0);
        for _ in 0..200 {
            std::thread::sleep(Duration::from_millis(1));
            // SAFETY: a thread of this test, not this one.
            if let Some(n) = unsafe { take(h, &mut stack, &mut frames) } {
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
}
