//! Host RAM policy for PCs with little memory (Project Mare, 15/12).
//! Three opt-in switches; none is set, nothing changes. None has been
//! measured in VODKA yet. The floor's mechanism was measured with Darner on
//! the same 16 GiB PC (page reads fell from 500-3000/s to 0-420/s with a
//! 6 GiB floor, together with other changes).
//!
//!
//! * `LARP_KEEP_RAM_MB=<n>`: a hard minimum of `n` MiB for this process's
//!   working set. Windows then pages other programs out before it trims the
//!   title's memory below that size. Set it near the working set the title
//!   keeps anyway (about the 5th percentile of a session), so it does not
//!   raise normal use and only stops the deep trims whose read-backs show as
//!   hitches. Windows refusing it is logged and the run goes on without it.
//! * `LARP_BACKGROUND_MEMORY=low`: background workers (pipeline creation,
//!   pipeline blobs, the DirectStorage store, the driver cache mapper) run at
//!   `MEMORY_PRIORITY_LOW`. Pages they fault in, file cache included, sit on
//!   low priority standby lists and are reused first, before the title's.
//! * `LARP_RAM_BANDS=narrow`: on PCs with 16 GiB of RAM or less the low-RAM
//!   mode (`heaps::ram_pressure`) starts under 1 GiB of headroom and ends
//!   above 1.5 GiB, instead of 2 and 3 GiB. On such a PC Windows often leaves
//!   under 2 GiB available, and the mode drops the upload reserve and the warm
//!   arena pages. Whether that costs streaming is not known: the mode's
//!   changes are logged so a session can tell.

use std::sync::OnceLock;

const GIB: u64 = 1 << 30;
/// Physical memory up to which a PC counts as small. A 16 GiB PC reports a
/// little less than 16 GiB (reserved by firmware and the integrated devices).
const SMALL_HOST: u64 = 17 * GIB;

/// The PC's installed physical memory in bytes, sampled once.
pub fn total_physical() -> Option<u64> {
    static TOTAL: OnceLock<Option<u64>> = OnceLock::new();
    *TOTAL.get_or_init(|| {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
            let mut m = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
            // SAFETY: a properly sized and tagged MEMORYSTATUSEX.
            let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
            ok.then_some(m.ullTotalPhys)
        }
        #[cfg(not(windows))]
        {
            None
        }
    })
}

/// (enter, leave) headroom bands of the low-RAM mode for a PC with `total`
/// bytes of physical memory; only `narrow` on a small PC changes them.
pub(crate) fn pressure_bands_for(total: Option<u64>, narrow: bool) -> (u64, u64) {
    match total {
        Some(t) if narrow && t <= SMALL_HOST => (GIB, GIB + GIB / 2),
        _ => (2 * GIB, 3 * GIB),
    }
}

/// The low-RAM bands for this PC (see the module comment).
pub(crate) fn pressure_bands() -> (u64, u64) {
    static BANDS: OnceLock<(u64, u64)> = OnceLock::new();
    *BANDS.get_or_init(|| {
        let narrow = std::env::var("LARP_RAM_BANDS").is_ok_and(|v| v.trim().eq_ignore_ascii_case("narrow"));
        let bands = pressure_bands_for(total_physical(), narrow);
        tracing::info!(
            total_mb = total_physical().map(|t| t >> 20),
            enter_mb = bands.0 >> 20,
            leave_mb = bands.1 >> 20,
            "host RAM: low-RAM mode bands (LARP_RAM_BANDS=narrow: 1024 / 1536 MB on 16 GiB PCs)"
        );
        bands
    })
}

/// Parses `LARP_KEEP_RAM_MB`; 0, empty or unreadable means off.
pub(crate) fn keep_ram_mb(value: Option<&str>) -> Option<u64> {
    value.and_then(|v| v.trim().parse::<u64>().ok()).filter(|mb| *mb > 0)
}

/// The working set floor for `mb`, capped so that at least 4 GiB of the
/// PC's memory stays for Windows and other programs.
pub(crate) fn floor_bytes(mb: u64, total: Option<u64>) -> u64 {
    let want = mb << 20;
    match total {
        Some(t) => want.min(t.saturating_sub(4 * GIB)),
        None => want,
    }
}

/// Applies `LARP_KEEP_RAM_MB` to this process (see the module comment).
pub fn keep_ram() {
    let Some(mb) = keep_ram_mb(std::env::var("LARP_KEEP_RAM_MB").ok().as_deref()) else { return };
    let min = floor_bytes(mb, total_physical());
    if min < GIB {
        tracing::warn!(asked_mb = mb, "host RAM: LARP_KEEP_RAM_MB left off, too little RAM on this PC");
        return;
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::GetLastError;
        use windows_sys::Win32::System::Memory::{
            QUOTA_LIMITS_HARDWS_MAX_DISABLE, QUOTA_LIMITS_HARDWS_MIN_ENABLE, SetProcessWorkingSetSizeEx,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let max = min.saturating_mul(2) as usize;
        // SAFETY: our own process's pseudo handle and plain sizes. The
        // minimum is hard (kept under pressure); the maximum only a hint.
        let ok = unsafe {
            SetProcessWorkingSetSizeEx(
                GetCurrentProcess(),
                min as usize,
                max,
                QUOTA_LIMITS_HARDWS_MIN_ENABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE,
            )
        } != 0;
        if ok {
            tracing::info!(floor_mb = min >> 20, "host RAM: the title's working set is kept at or above this size (LARP_KEEP_RAM_MB)");
        } else {
            // SAFETY: reads this thread's last error only.
            let error = unsafe { GetLastError() };
            tracing::warn!(floor_mb = min >> 20, error, "host RAM: Windows refused LARP_KEEP_RAM_MB; running without a floor");
        }
    }
}

/// Whether `LARP_BACKGROUND_MEMORY=low` is set.
fn background_low() -> bool {
    static LOW: OnceLock<bool> = OnceLock::new();
    *LOW.get_or_init(|| {
        let low = std::env::var("LARP_BACKGROUND_MEMORY").is_ok_and(|v| v.trim().eq_ignore_ascii_case("low"));
        if low {
            tracing::info!("host RAM: background workers fault pages at low memory priority (LARP_BACKGROUND_MEMORY=low)");
        }
        low
    })
}

/// Called first on a background worker thread: under
/// `LARP_BACKGROUND_MEMORY=low` the calling thread's memory priority drops
/// to `MEMORY_PRIORITY_LOW`. Never on a thread that records, translates or
/// presents the title's frames.
pub fn background_thread() {
    if !background_low() {
        return;
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, MEMORY_PRIORITY_INFORMATION, MEMORY_PRIORITY_LOW, SetThreadInformation,
            ThreadMemoryPriority,
        };
        let info = MEMORY_PRIORITY_INFORMATION { MemoryPriority: MEMORY_PRIORITY_LOW };
        // SAFETY: this thread's pseudo handle and a correctly sized struct
        // for ThreadMemoryPriority. A failure leaves the normal priority.
        unsafe {
            SetThreadInformation(
                GetCurrentThread(),
                ThreadMemoryPriority,
                std::ptr::from_ref(&info).cast(),
                size_of::<MEMORY_PRIORITY_INFORMATION>() as u32,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_narrow_on_a_small_pc_changes_the_bands() {
        let pc16 = Some(16 * GIB - 300 * (1 << 20));
        assert_eq!(pressure_bands_for(pc16, true), (GIB, GIB + GIB / 2));
        assert_eq!(pressure_bands_for(pc16, false), (2 * GIB, 3 * GIB));
        assert_eq!(pressure_bands_for(Some(32 * GIB), true), (2 * GIB, 3 * GIB));
        assert_eq!(pressure_bands_for(None, true), (2 * GIB, 3 * GIB));
    }

    #[test]
    fn keep_ram_parses_and_caps_the_floor() {
        assert_eq!(keep_ram_mb(None), None);
        assert_eq!(keep_ram_mb(Some("0")), None);
        assert_eq!(keep_ram_mb(Some("x")), None);
        assert_eq!(keep_ram_mb(Some(" 5120 ")), Some(5120));
        let pc16 = Some(16 * GIB);
        assert_eq!(floor_bytes(5120, pc16), 5 * GIB);
        assert_eq!(floor_bytes(20_000, pc16), 12 * GIB);
        assert_eq!(floor_bytes(5120, None), 5 * GIB);
        assert_eq!(floor_bytes(5120, Some(2 * GIB)), 0);
    }
}
