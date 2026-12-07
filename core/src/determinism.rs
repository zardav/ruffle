//! Deterministic execution support for reproducible replays, portable save states,
//! and rollback stepping.
//!
//! All deterministic hooks are opt-in via [`PlayerBuilder::with_determinism`] or
//! [`PlayerBuilder::with_seed`]. When disabled, Ruffle runs with zero behavioral
//! changes.

use crate::backend::locale::LocaleBackend;
use chrono::{DateTime, FixedOffset, TimeZone, Utc};
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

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
}

impl DeterministicConfig {
    pub fn new(seed: u64, start_epoch_ms: i64) -> Self {
        Self {
            seed,
            start_epoch_ms,
            fixed_fps: None,
            timezone_offset_secs: 0,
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
}

/// Deterministic virtual clock driven exclusively by explicit frame steps.
#[derive(Debug, Clone)]
pub struct VirtualClock {
    start_epoch_ms: i64,
    elapsed_ns: u128,
    shared_utc_ms: Arc<AtomicI64>,
    timezone_offset_secs: i32,
}

impl VirtualClock {
    pub fn new(start_epoch_ms: i64, timezone_offset_secs: i32) -> Self {
        Self {
            start_epoch_ms,
            elapsed_ns: 0,
            shared_utc_ms: Arc::new(AtomicI64::new(start_epoch_ms)),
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

thread_local! {
    static ACTIVE_VIRTUAL_UTC_MS: Cell<Option<i64>> = const { Cell::new(None) };
    static DETERMINISTIC_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static NEXT_OBJECT_ID: Cell<u64> = const { Cell::new(1) };
}

/// RAII scope guard that activates the deterministic virtual clock and object ID
/// counter on the current thread while a deterministic `Player` executes.
pub(crate) struct DeterministicScopeGuard {
    prev_utc_ms: Option<i64>,
    prev_active: bool,
}

impl DeterministicScopeGuard {
    pub(crate) fn enter(utc_ms: i64) -> Self {
        let prev_utc_ms = ACTIVE_VIRTUAL_UTC_MS.with(|c| c.replace(Some(utc_ms)));
        let prev_active = DETERMINISTIC_ACTIVE.with(|c| c.replace(true));
        Self {
            prev_utc_ms,
            prev_active,
        }
    }
}

impl Drop for DeterministicScopeGuard {
    fn drop(&mut self) {
        ACTIVE_VIRTUAL_UTC_MS.with(|c| c.set(self.prev_utc_ms));
        DETERMINISTIC_ACTIVE.with(|c| c.set(self.prev_active));
    }
}

/// Returns the active deterministic virtual clock time if inside a deterministic
/// player call, or real `Utc::now()` otherwise.
#[inline]
pub(crate) fn utc_now() -> DateTime<Utc> {
    if let Some(ms) = ACTIVE_VIRTUAL_UTC_MS.with(Cell::get) {
        utc_from_epoch_ms(ms)
    } else {
        Utc::now()
    }
}

/// Allocates a deterministic non-zero hash ID for AVM2 objects when executing
/// inside a deterministic player, or `0` in normal mode.
#[inline]
pub(crate) fn next_object_id() -> u64 {
    if DETERMINISTIC_ACTIVE.with(Cell::get) {
        NEXT_OBJECT_ID.with(|c| {
            let id = c.get();
            let next = id.wrapping_add(1);
            c.set(if next == 0 { 1 } else { next });
            id
        })
    } else {
        0
    }
}

/// Resets the deterministic AVM2 object hash ID counter to 1.
/// Call once at deterministic VM startup before building a deterministic `Player`.
pub fn reset_deterministic_object_counter() {
    NEXT_OBJECT_ID.with(|c| c.set(1));
}
