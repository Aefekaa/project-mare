//! `LARP_BG_SHADERS`: the driver's background shader work, once the world
//! is warm (opt-in, default off).
//!
//! A driver may recompile shader programs on idle-priority threads of its
//! own while the title runs, specialising them for how they are used
//! (`ID3D12Device6::SetBackgroundProcessingMode`). Measured in a meter
//! session (NVIDIA, 17/12): the runtime's "D3D Background Thread"s ran the
//! driver's compiler (nvgpucomp64) for 1.4 to 1.5 cores the whole time in the
//! world, every pipeline having come from its cached blob and none being
//! made. Idle priority or not, on a CPU with SMT those threads share
//! physical cores with the title's.
//!
//! What is done, the way PIX primes and then freezes the system before it
//! measures: after [`WARM`] seconds in the world (frames of at least
//! [`WORLD_DRAWS`] draws) the driver is told it has seen what it will see
//! (`D3D12_MEASUREMENTS_ACTION_COMMIT_RESULTS`): it compiles the optimised
//! programs it was waiting to compile, and signals an event when done.
//! With `freeze`, once that event is signalled (or after [`COMMIT_MOST`]
//! seconds), background work is stopped
//! (`D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK`, Windows
//! developer mode only). Programs already recompiled stay; programs first
//! made later keep the driver's ordinary compilation. What is drawn is the
//! same: a recompilation changes how a program runs, never what it computes.
//!
//! Values: unset or `0`: nothing (the system's default). `commit`: the
//! commit alone. `freeze` or `1`: commit, then stop. `LARP_BG_SHADERS_AFTER`
//! overrides [`WARM`] (seconds).

use std::sync::Mutex;

use windows::Win32::Foundation::{HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_BACKGROUND_PROCESSING_MODE_ALLOWED, D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
    D3D12_MEASUREMENTS_ACTION_COMMIT_RESULTS, D3D12_MEASUREMENTS_ACTION_KEEP_ALL, ID3D12Device6,
};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

/// Seconds in the world before the commit.
const WARM: u32 = 240;
/// Draws a frame from which a second counts as in the world.
const WORLD_DRAWS: f64 = 1500.0;
/// Seconds the commit may take before background work is stopped anyway.
const COMMIT_MOST: u32 = 180;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wanted {
    Off,
    Commit,
    Freeze,
}

fn wanted(value: Option<&str>) -> Wanted {
    match value.map(str::trim) {
        Some("commit") => Wanted::Commit,
        Some("freeze" | "1") => Wanted::Freeze,
        _ => Wanted::Off,
    }
}

/// What the next second does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Wait,
    Commit,
    Freeze,
}

#[derive(Debug)]
enum Phase {
    /// Milliseconds in the world so far.
    Warming(u64),
    /// Committed: the event (as a raw handle, 0 for none) and the milliseconds since.
    Committing(isize, u64),
    Done,
}

/// The state machine alone, for the tests: `in_world` over the last `ms`
/// milliseconds (the time since the last call, real, not a count of calls:
/// a slow frame makes a call late); `signalled`: whether the commit's event
/// is set. `warm` in seconds.
fn advance(phase: &mut Phase, wanted: Wanted, warm: u32, in_world: bool, signalled: bool, ms: u64) -> Step {
    match phase {
        Phase::Warming(n) => {
            if in_world {
                *n += ms;
            }
            if *n >= u64::from(warm) * 1000 { Step::Commit } else { Step::Wait }
        }
        Phase::Committing(_, waited) => {
            *waited += ms;
            if wanted == Wanted::Freeze && (signalled || *waited >= u64::from(COMMIT_MOST) * 1000) {
                Step::Freeze
            } else if wanted == Wanted::Commit && signalled {
                *phase = Phase::Done;
                Step::Wait
            } else {
                Step::Wait
            }
        }
        Phase::Done => Step::Wait,
    }
}

struct State {
    wanted: Wanted,
    warm: u32,
    phase: Phase,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// About once a second, from the frame line: `draws` a frame over the last
/// `ms` milliseconds.
pub(crate) fn second(device: &windows::Win32::Graphics::Direct3D12::ID3D12Device, draws: f64, ms: u64) {
    let Ok(mut guard) = STATE.try_lock() else { return };
    let state = guard.get_or_insert_with(|| {
        let wanted = wanted(std::env::var("LARP_BG_SHADERS").ok().as_deref());
        let warm = std::env::var("LARP_BG_SHADERS_AFTER")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(WARM);
        if wanted != Wanted::Off {
            tracing::info!(?wanted, warm, "background shader work: will be committed after {warm} s in the world");
        }
        State { wanted, warm, phase: if wanted == Wanted::Off { Phase::Done } else { Phase::Warming(0) } }
    });
    if matches!(state.phase, Phase::Done) {
        return;
    }
    let signalled = match state.phase {
        // SAFETY: a handle this module made and has not closed.
        Phase::Committing(event, _) if event != 0 => unsafe { WaitForSingleObject(HANDLE(event as *mut _), 0) == WAIT_OBJECT_0 },
        _ => false,
    };
    let step = advance(&mut state.phase, state.wanted, state.warm, draws >= WORLD_DRAWS, signalled, ms);
    if step == Step::Wait {
        return;
    }
    let Ok(device6) = device.cast::<ID3D12Device6>() else {
        tracing::info!("background shader work: the device has no ID3D12Device6; left as it is");
        state.phase = Phase::Done;
        return;
    };
    match step {
        Step::Commit => {
            // SAFETY: plain event creation; closed never (one handle a run).
            let event = unsafe { CreateEventW(None, true, false, None) }.ok();
            let mut further = windows::core::BOOL(0);
            // SAFETY: valid device; the event lives for the run.
            let result = unsafe {
                device6.SetBackgroundProcessingMode(
                    D3D12_BACKGROUND_PROCESSING_MODE_ALLOWED,
                    D3D12_MEASUREMENTS_ACTION_COMMIT_RESULTS,
                    event,
                    Some(&mut further),
                )
            };
            tracing::info!(
                ok = result.is_ok(),
                error = ?result.as_ref().err(),
                further_measurements_desired = further.as_bool(),
                "background shader work: committed (the driver compiles what it waited to measure)"
            );
            state.phase = match (result, event) {
                (Ok(()), Some(e)) => Phase::Committing(e.0 as isize, 0),
                (Ok(()), None) => Phase::Committing(0, 0),
                (Err(_), _) => Phase::Done,
            };
        }
        Step::Freeze => {
            let waited = match state.phase {
                Phase::Committing(_, w) => w,
                _ => 0,
            };
            // SAFETY: valid device.
            let result = unsafe {
                device6.SetBackgroundProcessingMode(
                    D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
                    D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
                    None,
                    None,
                )
            };
            tracing::info!(
                ok = result.is_ok(),
                error = ?result.as_ref().err(),
                signalled,
                waited_s = waited / 1000,
                "background shader work: stopped (programs recompiled so far stay)"
            );
            state.phase = Phase::Done;
        }
        Step::Wait => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On the machine's own card: the two calls go through and return.
    /// `cargo test -p larp-gpu --lib bgwork::tests::the_calls_answer_on_this_card -- --ignored --nocapture`
    #[test]
    #[ignore = "needs a D3D12 card"]
    fn the_calls_answer_on_this_card() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device};
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the default adapter.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.expect("device");
        let device6 = device.unwrap().cast::<ID3D12Device6>().expect("ID3D12Device6");
        // SAFETY: as in `second`.
        let event = unsafe { CreateEventW(None, true, false, None) }.expect("event");
        let mut further = windows::core::BOOL(0);
        let started = std::time::Instant::now();
        let commit = unsafe {
            device6.SetBackgroundProcessingMode(
                D3D12_BACKGROUND_PROCESSING_MODE_ALLOWED,
                D3D12_MEASUREMENTS_ACTION_COMMIT_RESULTS,
                Some(event),
                Some(&mut further),
            )
        };
        println!("commit: {commit:?} further={} in {:?}", further.as_bool(), started.elapsed());
        let waited = unsafe { WaitForSingleObject(event, 10_000) };
        println!("event: {waited:?} after {:?}", started.elapsed());
        let disable = unsafe {
            device6.SetBackgroundProcessingMode(
                D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
                D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
                None,
                None,
            )
        };
        println!("disable: {disable:?} in {:?}", started.elapsed());
        let back = unsafe {
            device6.SetBackgroundProcessingMode(
                D3D12_BACKGROUND_PROCESSING_MODE_ALLOWED,
                D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
                None,
                None,
            )
        };
        println!("back to allowed: {back:?}");
        assert!(commit.is_ok());
    }

    #[test]
    fn the_switch_reads_its_values() {
        assert_eq!(wanted(None), Wanted::Off);
        assert_eq!(wanted(Some("0")), Wanted::Off);
        assert_eq!(wanted(Some("commit")), Wanted::Commit);
        assert_eq!(wanted(Some("freeze ")), Wanted::Freeze);
        assert_eq!(wanted(Some("1")), Wanted::Freeze);
        assert_eq!(wanted(Some("yes")), Wanted::Off);
    }

    #[test]
    fn only_seconds_in_the_world_count_toward_the_commit() {
        let mut p = Phase::Warming(0);
        for _ in 0..5 {
            assert_eq!(advance(&mut p, Wanted::Freeze, 3, false, false, 1000), Step::Wait);
        }
        assert_eq!(advance(&mut p, Wanted::Freeze, 3, true, false, 1000), Step::Wait);
        assert_eq!(advance(&mut p, Wanted::Freeze, 3, true, false, 1000), Step::Wait);
        assert_eq!(advance(&mut p, Wanted::Freeze, 3, true, false, 1000), Step::Commit);
    }

    #[test]
    fn time_counts_not_calls() {
        // Late calls (slow frames) carry more time: 2 calls of 1.6 s pass 3 s.
        let mut p = Phase::Warming(0);
        assert_eq!(advance(&mut p, Wanted::Freeze, 3, true, false, 1600), Step::Wait);
        assert_eq!(advance(&mut p, Wanted::Freeze, 3, true, false, 1600), Step::Commit);
        let mut p = Phase::Committing(1, 0);
        assert_eq!(advance(&mut p, Wanted::Freeze, 3, true, false, u64::from(COMMIT_MOST) * 1000 - 1), Step::Wait);
        assert_eq!(advance(&mut p, Wanted::Freeze, 3, true, false, 1), Step::Freeze);
    }

    #[test]
    fn freeze_waits_for_the_event_or_the_longest_wait() {
        let mut p = Phase::Committing(1, 0);
        assert_eq!(advance(&mut p, Wanted::Freeze, 3, true, false, 1000), Step::Wait);
        assert_eq!(advance(&mut p, Wanted::Freeze, 3, true, true, 1000), Step::Freeze);
        let mut p = Phase::Committing(1, 0);
        let mut steps = 0;
        while advance(&mut p, Wanted::Freeze, 3, true, false, 1000) == Step::Wait {
            steps += 1;
        }
        assert_eq!(steps, COMMIT_MOST - 1);
    }

    #[test]
    fn commit_alone_never_stops_background_work() {
        let mut p = Phase::Committing(1, 0);
        for _ in 0..COMMIT_MOST * 2 {
            assert_eq!(advance(&mut p, Wanted::Commit, 3, true, false, 1000), Step::Wait);
        }
        assert_eq!(advance(&mut p, Wanted::Commit, 3, true, true, 1000), Step::Wait);
        assert!(matches!(p, Phase::Done));
    }
}
