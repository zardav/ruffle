//! Deterministic execution support for reproducible replays, portable save states,
//! and rollback stepping.
//!
//! All deterministic hooks are opt-in via [`PlayerBuilder::with_determinism`] or
//! [`PlayerBuilder::with_seed`]. When disabled, Ruffle runs with zero behavioral
//! changes.

use crate::backend::locale::LocaleBackend;
use chrono::{DateTime, FixedOffset, TimeZone, Utc};
use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicU32, AtomicU64, Ordering};

/// Configuration for deterministic player execution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeterministicConfig {
    /// Explicit PRNG seed used by AVM1/AVM2 `Math.random()`, `random()`, and
    /// `flash.crypto.generateRandomBytes()`.
    pub seed: u64,

    /// Initial wall-clock epoch in milliseconds since Unix epoch (1970-01-01T00:00:00Z).
    /// `Date.now()` / `new Date()` starts at this timestamp and advances strictly by
    /// accumulated frame `dt_ms`.
    pub start_epoch_ms: i64,

    /// Optional fixed logical frame rate (FPS). If `Some`, overrides the SWF's
    /// default frame rate so all clients step identically.
    pub fixed_fps: Option<f64>,

    /// Fixed timezone offset in seconds east of UTC (default: `0` = UTC).
    pub timezone_offset_secs: i32,

    /// Optional deterministic per-frame script timeout-check budget (each check corresponds
    /// to 2,000 AVM1 actions or 10,000 AVM2 jump-backs/ops). `None` disables script timeouts
    /// in deterministic mode; `Some(n)` terminates infinite-loop SWFs deterministically after
    /// `n` checks per frame without consulting any wall clock.
    pub max_timeout_checks: Option<u32>,
}

impl DeterministicConfig {
    pub fn new(seed: u64, start_epoch_ms: i64) -> Self {
        Self {
            seed,
            start_epoch_ms,
            fixed_fps: None,
            timezone_offset_secs: 0,
            max_timeout_checks: None,
        }
    }

    pub fn with_fixed_fps(mut self, fps: Option<f64>) -> Self {
        self.fixed_fps = fps;
        self
    }

    pub fn with_timezone_offset_secs(mut self, offset_secs: i32) -> Self {
        self.timezone_offset_secs = offset_secs;
        self
    }

    pub fn with_max_timeout_checks(mut self, max_checks: Option<u32>) -> Self {
        self.max_timeout_checks = max_checks;
        self
    }
}

/// Deterministic virtual clock and per-`Player` deterministic state driven
/// exclusively by explicit frame steps.
#[derive(Debug, Clone)]
pub struct VirtualClock {
    start_epoch_ms: i64,
    elapsed_ns: u128,
    shared_utc_ms: Arc<AtomicI64>,
    next_object_id: Arc<AtomicU64>,
    next_property_id: Arc<AtomicU32>,
    timezone_offset_secs: i32,
}

impl VirtualClock {
    pub fn new(start_epoch_ms: i64, timezone_offset_secs: i32) -> Self {
        Self {
            start_epoch_ms,
            elapsed_ns: 0,
            shared_utc_ms: Arc::new(AtomicI64::new(start_epoch_ms)),
            next_object_id: Arc::new(AtomicU64::new(1)),
            next_property_id: Arc::new(AtomicU32::new(1)),
            timezone_offset_secs,
        }
    }

    /// Advances the virtual clock by `dt_ms` milliseconds (clamped to >= 0).
    pub fn advance_ms(&mut self, dt_ms: f64) {
        if dt_ms.is_finite() && dt_ms > 0.0 {
            let delta_ns = (dt_ms * 1_000_000.0).round() as u128;
            self.elapsed_ns = self.elapsed_ns.saturating_add(delta_ns);
            self.shared_utc_ms
                .store(self.current_epoch_ms(), Ordering::Relaxed);
        }
    }

    /// Elapsed milliseconds since launch, wrapped to `u32` (Flash `getTimer()` semantics).
    #[inline]
    pub fn elapsed_millis_u32(&self) -> u32 {
        (self.elapsed_ns / 1_000_000) as u32
    }

    /// Elapsed milliseconds since launch as `f64`.
    #[inline]
    pub fn elapsed_millis_f64(&self) -> f64 {
        (self.elapsed_ns as f64) / 1_000_000.0
    }

    /// Current virtual timestamp in milliseconds since Unix epoch.
    #[inline]
    pub fn current_epoch_ms(&self) -> i64 {
        let elapsed_ms = (self.elapsed_ns / 1_000_000) as i64;
        self.start_epoch_ms.saturating_add(elapsed_ms)
    }

    /// Current virtual UTC `DateTime`.
    #[inline]
    pub fn current_utc(&self) -> DateTime<Utc> {
        utc_from_epoch_ms(self.current_epoch_ms())
    }

    /// Creates a [`LocaleBackend`] backed by this virtual clock.
    pub fn locale_backend(&self) -> VirtualClockLocaleBackend {
        VirtualClockLocaleBackend {
            current_utc_ms: Arc::clone(&self.shared_utc_ms),
            timezone_offset_secs: self.timezone_offset_secs,
        }
    }
}

/// A [`LocaleBackend`] that reads its current date/time from a [`VirtualClock`].
pub struct VirtualClockLocaleBackend {
    current_utc_ms: Arc<AtomicI64>,
    timezone_offset_secs: i32,
}

impl LocaleBackend for VirtualClockLocaleBackend {
    fn get_current_date_time(&self) -> DateTime<Utc> {
        utc_from_epoch_ms(self.current_utc_ms.load(Ordering::Relaxed))
    }

    fn get_timezone(&self) -> FixedOffset {
        FixedOffset::east_opt(self.timezone_offset_secs)
            .unwrap_or_else(|| FixedOffset::east_opt(0).expect("UTC offset is always valid"))
    }
}

#[inline]
fn utc_from_epoch_ms(epoch_ms: i64) -> DateTime<Utc> {
    Utc.timestamp_millis_opt(epoch_ms)
        .single()
        .unwrap_or(DateTime::<Utc>::UNIX_EPOCH)
}

thread_local! { // det-allow: per-Player RAII-scoped virtual clock and ID counters
    static ACTIVE_VIRTUAL_UTC_MS: Cell<Option<i64>> = const { Cell::new(None) };
    static ACTIVE_OBJECT_ID_COUNTER: RefCell<Option<Arc<AtomicU64>>> = const { RefCell::new(None) };
    static ACTIVE_PROPERTY_ID_COUNTER: RefCell<Option<Arc<AtomicU32>>> = const { RefCell::new(None) }; // det-allow: per-Player RAII-scoped AVM1 property ID counter
}

/// RAII scope guard that activates a specific `Player`'s deterministic virtual
/// clock and isolated per-player object & property ID counters on the current thread while
/// that `Player` executes. Multiple deterministic `Player` instances can safely
/// interleave on the same OS thread without interfering with each other's IDs.
pub struct DeterministicScopeGuard {
    prev_utc_ms: Option<i64>,
    prev_object_id_counter: Option<Arc<AtomicU64>>,
    prev_property_id_counter: Option<Arc<AtomicU32>>,
}

impl DeterministicScopeGuard {
    pub fn enter(clock: &VirtualClock) -> Self {
        let prev_utc_ms = ACTIVE_VIRTUAL_UTC_MS.with(|c| c.replace(Some(clock.current_epoch_ms())));
        let prev_object_id_counter = ACTIVE_OBJECT_ID_COUNTER
            .with(|c| c.borrow_mut().replace(Arc::clone(&clock.next_object_id)));
        let prev_property_id_counter = ACTIVE_PROPERTY_ID_COUNTER
            .with(|c| c.borrow_mut().replace(Arc::clone(&clock.next_property_id)));
        Self {
            prev_utc_ms,
            prev_object_id_counter,
            prev_property_id_counter,
        }
    }
}

impl Drop for DeterministicScopeGuard {
    fn drop(&mut self) {
        ACTIVE_VIRTUAL_UTC_MS.with(|c| c.set(self.prev_utc_ms));
        ACTIVE_OBJECT_ID_COUNTER.with(|c| {
            *c.borrow_mut() = self.prev_object_id_counter.take();
        });
        ACTIVE_PROPERTY_ID_COUNTER.with(|c| {
            *c.borrow_mut() = self.prev_property_id_counter.take();
        });
    }
}

/// Returns `true` while executing inside an active deterministic `Player` scope.
#[inline]
pub(crate) fn is_deterministic_active() -> bool {
    ACTIVE_VIRTUAL_UTC_MS.with(|c| c.get().is_some())
}

/// Returns the active deterministic virtual clock time if inside a deterministic
/// player call, or real `Utc::now()` otherwise.
#[inline]
pub(crate) fn utc_now() -> DateTime<Utc> {
    if let Some(ms) = ACTIVE_VIRTUAL_UTC_MS.with(Cell::get) {
        utc_from_epoch_ms(ms)
    } else {
        #[cfg(feature = "deterministic_strict")]
        {
            panic!("determinism::utc_now() called outside an active DeterministicScopeGuard");
        }
        #[cfg(not(feature = "deterministic_strict"))]
        {
            Utc::now() // det-allow: non-deterministic host fallback only
        }
    }
}

/// Allocates a deterministic non-zero hash ID for AVM2 objects from the active
/// `Player`'s isolated counter when executing inside a deterministic player, or
/// `0` in normal mode.
#[inline]
pub(crate) fn next_object_id() -> u64 {
    ACTIVE_OBJECT_ID_COUNTER.with(|c| {
        if let Some(counter) = c.borrow().as_ref() {
            let id = counter.fetch_add(1, Ordering::Relaxed);
            if id == 0 {
                // Avoid returning 0 on 64-bit wrap-around since 0 signals normal mode.
                counter.fetch_add(1, Ordering::Relaxed)
            } else {
                id
            }
        } else {
            0
        }
    })
}

/// Allocates a deterministic AVM1 `Property::id` from the active `Player`'s isolated
/// counter when executing inside a deterministic player, or `None` in normal mode.
#[inline]
pub(crate) fn next_avm1_property_id() -> Option<u32> {
    ACTIVE_PROPERTY_ID_COUNTER.with(|c| {
        c.borrow().as_ref().map(|counter| {
            let id = counter.fetch_add(1, Ordering::Relaxed);
            if id == 0 {
                counter.fetch_add(1, Ordering::Relaxed)
            } else {
                id
            }
        })
    })
}

/// Legacy compatibility helper; deterministic object hash IDs are now isolated
/// per-`Player` inside [`VirtualClock`], so no global counter reset is needed.
pub fn reset_deterministic_object_counter() {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_player_object_id_counters_are_isolated_when_interleaved() {
        assert!(!is_deterministic_active());
        assert_eq!(next_object_id(), 0);

        let clock_a = VirtualClock::new(1_700_000_000_000, 0);
        let clock_b = VirtualClock::new(1_800_000_000_000, 0);

        {
            let _ga = DeterministicScopeGuard::enter(&clock_a);
            assert!(is_deterministic_active());
            assert_eq!(utc_now().timestamp_millis(), 1_700_000_000_000);
            assert_eq!(next_object_id(), 1);
            assert_eq!(next_object_id(), 2);

            // Nested / interleaved execution of Player B on the same OS thread
            // must start cleanly from 1 without disturbing Player A's sequence.
            {
                let _gb = DeterministicScopeGuard::enter(&clock_b);
                assert!(is_deterministic_active());
                assert_eq!(utc_now().timestamp_millis(), 1_800_000_000_000);
                assert_eq!(next_object_id(), 1);
                assert_eq!(next_object_id(), 2);
                assert_eq!(next_object_id(), 3);
            }

            // Back in Player A's scope: continues cleanly at 3 with clock_a's timestamp!
            assert!(is_deterministic_active());
            assert_eq!(utc_now().timestamp_millis(), 1_700_000_000_000);
            assert_eq!(next_object_id(), 3);
        }

        // Outside all deterministic scopes: disabled cleanly.
        assert!(!is_deterministic_active());
        assert_eq!(next_object_id(), 0);
    }
}
