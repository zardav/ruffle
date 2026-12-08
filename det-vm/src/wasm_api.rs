//! Zero-externref `wasm-bindgen` exports for the isolated deterministic VM.
//!
//! IMPORTANT: `WasmDeterministicVm` holds ZERO `JsValue`, `HtmlCanvasElement`,
//! `WebGlRenderingContext`, `AudioContext`, or `Closure` references inside WASM
//! linear memory. The TypeScript host controller (`DeterministicController`)
//! manages the `T0` baseline copy, 4 KB page-delta diff/restore over
//! `WebAssembly.Memory`, rollback ring buffer, Canvas2D rendering, and WebAudio.

use crate::format::{
    ReplayEnvelope, ReplayInputEvent, SaveStateEnvelope, format_hex_bytes, format_hex_u64,
};
use crate::vm::{DEFAULT_WASM_BUILD_ID, DeterministicVm};
use ruffle_core::DeterministicConfig;
use serde::Serialize;
use wasm_bindgen::prelude::*;

#[derive(Serialize)]
struct JsReplayHeader {
    format_version: u16,
    wasm_build_id: String,
    ruffle_commit: String,
    swf_sha256: String,
    seed_lo: u32,
    seed_hi: u32,
    start_epoch_ms: f64,
    fixed_fps: f64,
    total_frames: u32,
    event_count: usize,
    checkpoint_count: usize,
    events_by_frame: Vec<(u32, Vec<ReplayInputEvent>)>,
    initial_sols: Vec<(String, Vec<u8>)>,
}

#[derive(Serialize)]
struct JsSaveStateHeader {
    format_version: u16,
    wasm_build_id: String,
    ruffle_commit: String,
    swf_sha256: String,
    frame_index: u32,
    seed_lo: u32,
    seed_hi: u32,
    start_epoch_ms: f64,
    fixed_fps: f64,
    raw_mem_len: u32,
    state_hash: String,
    has_canonical_recipe: bool,
    has_page_delta: bool,
    sol_count: usize,
}

#[wasm_bindgen]
pub struct WasmDeterministicVm {
    inner: DeterministicVm,
}

#[wasm_bindgen]
impl WasmDeterministicVm {
    #[wasm_bindgen(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        swf_bytes: &[u8],
        swf_url: &str,
        seed_lo: u32,
        seed_hi: u32,
        start_epoch_ms: f64,
        fixed_fps: f64,
        wasm_build_id: &str,
        ruffle_commit: &str,
        initial_sols_json: &str,
    ) -> Result<WasmDeterministicVm, JsValue> {
        console_error_panic_hook::set_once();

        let seed = (u64::from(seed_hi) << 32) | u64::from(seed_lo);
        let mut cfg = DeterministicConfig::new(seed, start_epoch_ms.round() as i64);
        if fixed_fps.is_finite() && fixed_fps > 0.0 {
            cfg = cfg.with_fixed_fps(Some(fixed_fps));
        }

        let initial_sols: Vec<(String, Vec<u8>)> = if initial_sols_json.trim().is_empty() {
            Vec::new()
        } else {
            serde_json::from_str(initial_sols_json)
                .map_err(|e| JsValue::from_str(&format!("Invalid initial_sols_json: {e}")))?
        };

        let build_id = if wasm_build_id.is_empty() {
            DEFAULT_WASM_BUILD_ID.to_string()
        } else {
            wasm_build_id.to_string()
        };

        let inner = DeterministicVm::new(
            swf_bytes,
            swf_url,
            cfg,
            initial_sols,
            build_id,
            ruffle_commit.to_string(),
        )
        .map_err(|e| JsValue::from_str(&e))?;

        Ok(Self { inner })
    }

    pub fn stage_width(&self) -> u32 {
        self.inner.stage_width()
    }

    pub fn stage_height(&self) -> u32 {
        self.inner.stage_height()
    }

    pub fn effective_fps(&self) -> f64 {
        self.inner.effective_fps()
    }

    pub fn frame_index(&self) -> u32 {
        self.inner.frame_index()
    }

    pub fn swf_sha256_hex(&self) -> String {
        self.inner.swf_sha256_hex()
    }

    pub fn logical_state_hash_hex(&self) -> String {
        self.inner.logical_state_hash_hex()
    }

    pub fn wasm_build_id(&self) -> String {
        self.inner.wasm_build_id().to_string()
    }

    /// Advances exactly 1 logical frame. Returns binary `RFDM` frame packet when `render` is true.
    pub fn step_frame(&mut self, inputs_json: &str, render: bool) -> Result<Vec<u8>, JsValue> {
        let inputs: Vec<ReplayInputEvent> = if inputs_json.is_empty() || inputs_json == "[]" {
            Vec::new()
        } else {
            serde_json::from_str(inputs_json)
                .map_err(|e| JsValue::from_str(&format!("Invalid inputs JSON: {e}")))?
        };
        Ok(self.inner.step_frame(&inputs, render))
    }

    /// Flushes SharedObjects and runs full GC compaction before capturing WASM RAM pages.
    pub fn prepare_for_snapshot(&mut self) {
        self.inner.prepare_for_snapshot();
    }

    /// Re-syncs proxy render/audio state immediately after restoring WASM RAM pages.
    pub fn post_restore_sync(&mut self) {
        self.inner.post_restore_sync();
    }

    /// Renders the current frame without advancing simulation time (used after restore/seek).
    pub fn render_current_frame(&mut self) -> Vec<u8> {
        self.inner.render_current_frame_packet()
    }

    /// Exports recorded inputs as a compressed `RFRP` v1 replay blob.
    pub fn export_replay(&self) -> Result<Vec<u8>, JsValue> {
        self.inner
            .export_replay_bytes()
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Wraps a host-computed 4 KB page-delta + Layer 1 canonical recipe + Layer 3 `.sol`s
    /// into a versioned `RFSS` v1 save-state blob.
    pub fn export_save_state(
        &mut self,
        page_delta_gz: &[u8],
        raw_mem_len: u32,
        mem_hash_lo: u32,
        mem_hash_hi: u32,
    ) -> Result<Vec<u8>, JsValue> {
        let mem_hash = (u64::from(mem_hash_hi) << 32) | u64::from(mem_hash_lo);
        let delta_opt = if page_delta_gz.is_empty() {
            None
        } else {
            Some(page_delta_gz.to_vec())
        };
        let env = self
            .inner
            .export_save_state_envelope(delta_opt, raw_mem_len, Some(mem_hash))
            .map_err(|e| JsValue::from_str(&e))?;
        env.encode().map_err(|e| JsValue::from_str(&e))
    }

    pub fn export_sols_json(&mut self) -> Result<String, JsValue> {
        let sols = self.inner.export_sols();
        serde_json::to_string(&sols).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn import_sols_json(&mut self, json: &str) -> Result<(), JsValue> {
        let sols: Vec<(String, Vec<u8>)> =
            serde_json::from_str(json).map_err(|e| JsValue::from_str(&e.to_string()))?;
        self.inner.import_sols(&sols);
        Ok(())
    }
}

/// Decodes a compressed `RFRP` v1 replay blob into a structured JSON object for the JS controller.
#[wasm_bindgen]
pub fn decode_replay_blob(bytes: &[u8]) -> Result<String, JsValue> {
    let env = ReplayEnvelope::decode(bytes).map_err(|e| JsValue::from_str(&e))?;
    let mut grouped: std::collections::BTreeMap<u32, Vec<ReplayInputEvent>> =
        std::collections::BTreeMap::new();
    for stamped in &env.events {
        grouped
            .entry(stamped.frame)
            .or_default()
            .push(stamped.event.clone());
    }
    let header = JsReplayHeader {
        format_version: env.format_version,
        wasm_build_id: env.wasm_build_id,
        ruffle_commit: env.ruffle_commit,
        swf_sha256: format_hex_bytes(&env.swf_sha256),
        seed_lo: env.seed as u32,
        seed_hi: (env.seed >> 32) as u32,
        start_epoch_ms: env.start_epoch_ms as f64,
        fixed_fps: env.fixed_fps,
        total_frames: env.total_frames,
        event_count: env.events.len(),
        checkpoint_count: env.checkpoints.len(),
        events_by_frame: grouped.into_iter().collect(),
        initial_sols: env.initial_sols,
    };
    serde_json::to_string(&header).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Inspects an `RFSS` v1 save-state envelope header as JSON.
#[wasm_bindgen]
pub fn decode_save_state_header(bytes: &[u8]) -> Result<String, JsValue> {
    let env = SaveStateEnvelope::decode(bytes).map_err(|e| JsValue::from_str(&e))?;
    let header = JsSaveStateHeader {
        format_version: env.format_version,
        wasm_build_id: env.wasm_build_id,
        ruffle_commit: env.ruffle_commit,
        swf_sha256: format_hex_bytes(&env.swf_sha256),
        frame_index: env.frame_index,
        seed_lo: env.seed as u32,
        seed_hi: (env.seed >> 32) as u32,
        start_epoch_ms: env.start_epoch_ms as f64,
        fixed_fps: env.fixed_fps,
        raw_mem_len: env.raw_mem_len,
        state_hash: format_hex_u64(env.state_hash),
        has_canonical_recipe: !env.canonical_recipe.is_empty(),
        has_page_delta: env.page_delta_gz.is_some(),
        sol_count: env.sols.len(),
    };
    serde_json::to_string(&header).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Extracts the Layer 2 gzip-compressed 4 KB page-delta bytes from an `RFSS` blob.
#[wasm_bindgen]
pub fn extract_save_state_page_delta(bytes: &[u8]) -> Result<Vec<u8>, JsValue> {
    let env = SaveStateEnvelope::decode(bytes).map_err(|e| JsValue::from_str(&e))?;
    Ok(env.page_delta_gz.unwrap_or_default())
}

/// Extracts the Layer 1 canonical `RFRP` recipe bytes from an `RFSS` blob
/// (used for transparent cross-version recovery when `wasm_build_id` mismatches).
#[wasm_bindgen]
pub fn extract_save_state_recipe(bytes: &[u8]) -> Result<Vec<u8>, JsValue> {
    let env = SaveStateEnvelope::decode(bytes).map_err(|e| JsValue::from_str(&e))?;
    Ok(env.canonical_recipe)
}

#[wasm_bindgen]
pub fn default_wasm_build_id() -> String {
    DEFAULT_WASM_BUILD_ID.to_string()
}

/// Deterministic `getrandom` v0.4 custom backend for `ruffle_det_vm.wasm`.
/// Activated via `RUSTFLAGS='--cfg getrandom_backend="custom"'` in `build_det_vm.ts`.
///
/// Guarantees that `std::collections::HashMap` and `ahash::RandomState` inside
/// `ruffle_core`, `hashbrown`, and `indexmap` receive 100% deterministic seeds across
/// every browser, OS, and WebAssembly instance — eliminating both non-deterministic
/// map iteration AND raw WASM linear-memory divergence!
#[allow(unexpected_cfgs)]
#[cfg(getrandom_backend = "custom")]
#[unsafe(no_mangle)]
unsafe extern "Rust" fn __getrandom_v04_custom(
    dest: *mut u8,
    len: usize,
) -> Result<(), getrandom::Error> {
    use std::sync::atomic::{AtomicU64, Ordering};

    static DET_ENTROPY_STATE: AtomicU64 = AtomicU64::new(0x5246_4445_5448_4153);

    // SAFETY: Caller (`getrandom`) guarantees `dest` is valid for writes of `len` bytes.
    let mut offset = 0usize;
    while offset < len {
        let mut x = DET_ENTROPY_STATE
            .fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed)
            .wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let word = (x ^ (x >> 31)).to_le_bytes();
        let take = (len - offset).min(8);
        for (i, &b) in word[..take].iter().enumerate() {
            unsafe {
                dest.add(offset + i).write(b);
            }
        }
        offset += take;
    }
    Ok(())
}
