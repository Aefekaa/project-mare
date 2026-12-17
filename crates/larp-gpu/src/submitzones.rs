//! The submit path's zones in the profiler (builds that are its client,
//! `larp_tracy::ON`; nothing otherwise): the title's queue calls and
//! present, the frame event wait, the layer's places around a submission
//! ([`enter`]), the stages of a submission one after another inside it
//! ([`submission`], [`to`]), and the waits and host calls inside those
//! ([`within`], [`host`]).
//!
//! A place entered is a zone until its guard goes; a stage is a zone from
//! its [`to`] until the next one or the end of the place it is in. A place
//! entered inside a stage is a zone inside the stage's, its own stages end
//! with it, and the stage goes on after it: zones end in the order they
//! began.
//! A reader of the trace finds the frames by "the title's present".

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;
use larp_tracy::Zone;

/// Whether the places are timed without the profiler (the CPU sampler,
/// `LARP_CPU_SAMPLER`): wall time per place on the frame line, and the
/// place each thread is in for the sampler ([`crate::cpusampler`]).
pub(crate) static TRACK: AtomicBool = AtomicBool::new(false);
/// The places, then the waits of [`Kind`]: `Place as u8`, 26 + `Kind as u8`.
pub(crate) const PLACES: usize = 29;
/// No place.
pub(crate) const NONE: u8 = 255;
/// The thread's place was not followed when this was entered.
const UNTRACKED: u8 = 254;
/// Nanoseconds spent in each published place ([`published`]: a place, or
/// a wait or host call inside one) since the last [`report`].
static SPENT_NS: [AtomicU64; 128] = [const { AtomicU64::new(0) }; 128];

thread_local! {
    /// The place this thread is in, as entered and as published, since when.
    static NOW: Cell<(u8, u8, Option<Instant>)> = const { Cell::new((NONE, NONE, None)) };
    /// Submissions this thread is inside: a stage ([`to`]) is followed only
    /// inside one (outside, nothing would end it).
    static DEPTH: Cell<u32> = const { Cell::new(0) };
    /// The last place entered that is not a wait or host call.
    static OUTER: Cell<u8> = const { Cell::new(NONE) };
}

/// What the sampler is told of a place: a place as it is; a wait or host
/// call ([`Kind`]) as the place it is inside (5 bits, 31 for none) and its
/// kind (bits 5 and 6, 1 to 3).
fn published(place: u8) -> u8 {
    if place == NONE || (place as usize) < 26 {
        OUTER.with(|o| o.set(place));
        return place;
    }
    let outer = OUTER.with(Cell::get);
    (if outer == NONE { 31 } else { outer & 31 }) | (place - 25) << 5
}

/// Whether a published place ([`published`]) is inside a submission.
pub(crate) fn submitting(code: u8) -> bool {
    code != NONE && code & 31 <= 16
}

/// The name of a published place: "place", "place+wait", "-" for none.
pub(crate) fn published_name(code: u8) -> String {
    if code == NONE {
        return "-".to_owned();
    }
    let (outer, kind) = (code & 31, code >> 5);
    let outer = if outer == 31 { "-" } else { name(outer) };
    if kind == 0 { outer.to_owned() } else { format!("{outer}+{}", name(25 + kind)) }
}

/// A short name of a place number.
pub(crate) fn name(place: u8) -> &'static str {
    const NAMES: [&str; PLACES] = [
        "lock", "plan", "blocked", "sweep", "begin", "ask_once", "steps", "preludes", "flush", "snapshots",
        "pieces_send", "texture_send", "small_send", "card_before", "execute", "after", "sync", "queue", "join",
        "most", "land", "release", "present", "signal", "wait", "frame_wait", "wait_landings", "wait_lock",
        "host_call",
    ];
    NAMES.get(place as usize).copied().unwrap_or("-")
}

/// The time of the place this thread is in is ended and `next` made its
/// place; the one it was in comes back.
fn switch(next: u8) -> u8 {
    NOW.with(|c| {
        let (was, code, since) = c.get();
        let now = Instant::now();
        if let Some(since) = since
            && code != NONE
        {
            SPENT_NS[code as usize & 127].fetch_add(now.duration_since(since).as_nanos() as u64, Relaxed);
        }
        let next_code = published(next);
        c.set((next, next_code, Some(now)));
        crate::cpusampler::place_is(next_code);
        was
    })
}

fn track(next: u8) -> u8 {
    if TRACK.load(Relaxed) { switch(next) } else { UNTRACKED }
}

fn back(to: u8) {
    if to != UNTRACKED {
        switch(to);
    }
}

/// The wall time of each place since the last call, per frame, as a line
/// (places under 0.05 ms per frame left out); `None` when not timed.
pub(crate) fn report(frames: f64) -> Option<String> {
    if !TRACK.load(Relaxed) || frames <= 0.0 {
        return None;
    }
    let mut line = String::new();
    for (i, spent) in SPENT_NS.iter().enumerate() {
        let ms = spent.swap(0, Relaxed) as f64 / 1e6 / frames;
        if ms >= 0.05 {
            use std::fmt::Write as _;
            let _ = write!(line, "{}{} {ms:.2}", if line.is_empty() { "" } else { ", " }, published_name(i as u8));
        }
    }
    Some(line)
}

/// A place or stage that has a zone.
#[derive(Clone, Copy)]
pub(crate) enum Place {
    // `Host::submit`, stage by stage.
    /// Waiting for the submission lock.
    Lock,
    /// `plan_card_order`.
    Plan,
    /// `late_blocked` and the settle or wait it asks for.
    Blocked,
    /// The sweep, with the settle made for it.
    Sweep,
    /// `make_waiting`, `shadow::preparing`.
    Begin,
    /// The one write-watch asking, its rechecks and the settles they ask for.
    AskOnce,
    /// `run_deferred` of each list (with its planned fills' wait).
    Steps,
    /// `prelude` of each list.
    Preludes,
    /// `Batch::flush`.
    Flush,
    /// `ask_once_end`, `take_snapshots`, the settle for card results.
    Snapshots,
    PiecesSend,
    TextureSend,
    SmallSend,
    CardBefore,
    /// The host's `ExecuteCommandLists` of the lists, its `Signal`, the
    /// card clock's signal.
    Execute,
    /// After the send: the ranges the flight declares, until the return.
    After,
    /// A submission that is waited for: from its execute to the return.
    Sync,
    // Outside `Host::submit`.
    /// The title's `ExecuteCommandLists`, outside what is below.
    Queue,
    /// `execute_late` around its submission: joining the line of flights.
    Join,
    /// `execute_late` after the join: the settle or wait it asks for
    /// (fewer than 256 lists in the air; bottom-of-pipe writes).
    Most,
    /// `land`: landed flights' lists reset and kept.
    Land,
    /// `queue::release_held`, outside the submissions it makes.
    Release,
    /// The title's present, outside the above.
    Present,
    /// The title's queue `Signal`.
    Signal,
    /// The title's queue `Wait`.
    Wait,
    /// The frame event wait (`frame::wait`, sleeping to the tick).
    FrameWait,
}

/// A wait or host call inside a place ([`within`]).
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// Waiting for flights to land, or for the card.
    Landings,
    /// Waiting for the submission lock outside a submission.
    Lock,
    /// A host call of the layer's own: list resets and closes,
    /// `ExecuteCommandLists`, `UpdateTileMappings`, signals.
    Host,
}

thread_local! {
    /// The zone of the stage this thread is in.
    static STAGE: RefCell<Option<Zone>> = const { RefCell::new(None) };
}

fn of(place: Place) -> Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match place {
        Place::Lock => at!("submit: the submission lock"),
        Place::Plan => at!("submit: plan_card_order"),
        Place::Blocked => at!("submit: late_blocked"),
        Place::Sweep => at!("submit: sweep"),
        Place::Begin => at!("submit: make_waiting"),
        Place::AskOnce => at!("submit: the write-watch asking"),
        Place::Steps => at!("submit: steps (copies, refreshes, fills)"),
        Place::Preludes => at!("submit: preludes"),
        Place::Flush => at!("submit: flushes"),
        Place::Snapshots => at!("submit: snapshots"),
        Place::PiecesSend => at!("submit: pieces_send"),
        Place::TextureSend => at!("submit: texture_send"),
        Place::SmallSend => at!("submit: small_send"),
        Place::CardBefore => at!("submit: card_before"),
        Place::Execute => at!("submit: execute and signal"),
        Place::After => at!("submit: after the send"),
        Place::Sync => at!("submit: waited-for submission"),
        Place::Queue => at!("the title's ExecuteCommandLists"),
        Place::Join => at!("execute_late: join the line"),
        Place::Most => at!("execute_late: the wait under 256 lists"),
        Place::Land => at!("land: lists reset"),
        Place::Release => at!("release_held"),
        Place::Present => at!("the title's present"),
        Place::Signal => at!("the title's queue Signal"),
        Place::Wait => at!("the title's queue Wait"),
        Place::FrameWait => at!("frame event wait"),
    })
}

/// A place's zone and the stage it interrupts, until the guard goes.
#[must_use]
pub(crate) struct Opened {
    zone: Option<Zone>,
    outer: Option<Zone>,
    back: u8,
    /// A submission's ([`submission`]): [`DEPTH`] goes down at its end.
    submission: bool,
}

/// In `place` until the guard goes.
pub(crate) fn enter(place: Place) -> Opened {
    let back = track(place as u8);
    if !larp_tracy::ON {
        return Opened { zone: None, outer: None, back, submission: false };
    }
    let zone = of(place);
    let outer = STAGE.with(|s| s.take());
    Opened { zone: Some(zone), outer, back, submission: false }
}

/// `Host::submit` until the guard goes: its first stage is the lock.
pub(crate) fn submission() -> Opened {
    let back = track(Place::Lock as u8);
    let submission = back != UNTRACKED;
    if submission {
        DEPTH.with(|d| d.set(d.get() + 1));
    }
    if !larp_tracy::ON {
        return Opened { zone: None, outer: None, back, submission };
    }
    let zone = larp_tracy::zone!("submission");
    let outer = STAGE.with(|s| s.replace(Some(of(Place::Lock))));
    Opened { zone: Some(zone), outer, back, submission }
}

impl Drop for Opened {
    fn drop(&mut self) {
        back(self.back);
        if self.submission {
            DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        }
        if !larp_tracy::ON {
            return;
        }
        // Its last stage, then itself, then the stage it interrupted
        // goes on: zones end in the order they began.
        drop(STAGE.with(|s| s.take()));
        drop(self.zone.take());
        let outer = self.outer.take();
        STAGE.with(|s| *s.borrow_mut() = outer);
    }
}

/// The next stage of a submission (or the next part of a place).
pub(crate) fn to(place: Place) {
    if TRACK.load(Relaxed) && DEPTH.with(Cell::get) > 0 {
        switch(place as u8);
    }
    if !larp_tracy::ON {
        return;
    }
    drop(STAGE.with(|s| s.take()));
    let next = of(place);
    STAGE.with(|s| *s.borrow_mut() = Some(next));
}

/// A wait or host call, a zone until it goes.
pub(crate) fn within(kind: Kind) -> Within {
    let back = track(26 + kind as u8);
    Within { _zone: zone_of(kind), back }
}

fn zone_of(kind: Kind) -> Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match kind {
        Kind::Landings => at!("wait: landings or the card"),
        Kind::Lock => at!("wait: the submission lock"),
        Kind::Host => at!("host call"),
    })
}

/// A wait or host call ([`within`]): its zone, and its time on the place
/// line until it goes.
#[must_use]
pub(crate) struct Within {
    _zone: Zone,
    back: u8,
}

impl Drop for Within {
    fn drop(&mut self) {
        back(self.back);
    }
}

/// `f`, a host call of the layer's own ([`Kind::Host`]).
pub(crate) fn host<R>(f: impl FnOnce() -> R) -> R {
    let _host = within(Kind::Host);
    f()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One test only: [`TRACK`] and [`SPENT_NS`] are the process's.
    #[test]
    fn places_are_timed_inside_submissions_only() {
        TRACK.store(true, Relaxed);
        let _ = report(1.0);
        // A stage outside a submission is not followed: nothing would end it.
        to(Place::SmallSend);
        std::thread::sleep(std::time::Duration::from_millis(20));
        {
            let _s = submission();
            to(Place::Steps);
            std::thread::sleep(std::time::Duration::from_millis(30));
            {
                let _h = within(Kind::Host);
                std::thread::sleep(std::time::Duration::from_millis(30));
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        {
            let _p = enter(Place::Present);
            let _h = within(Kind::Host);
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        let line = report(1.0).unwrap();
        TRACK.store(false, Relaxed);
        let ms = |name: &str| -> f64 {
            line.split(", ")
                .find_map(|p| p.strip_prefix(&format!("{name} ")))
                .map_or(0.0, |v| v.parse().unwrap())
        };
        assert!(ms("small_send") == 0.0, "{line}");
        assert!((38.0..80.0).contains(&ms("steps")), "{line}");
        assert!((28.0..70.0).contains(&ms("steps+host_call")), "{line}");
        assert!((18.0..60.0).contains(&ms("present+host_call")), "{line}");
        assert!(ms("present") < 5.0, "{line}");
        assert!(!line.contains("-+host_call") && !line.contains("small_send"), "{line}");
    }
}
