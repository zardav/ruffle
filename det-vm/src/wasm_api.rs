//! Zero-externref `wasm-bindgen` exports for the isolated deterministic VM.
//!
//! IMPORTANT: `WasmDeterministicVm` holds ZERO `JsValue`, `HtmlCanvasElement`,
//! `WebGlRenderingContext`, `AudioContext`, or `Closure` references inside WASM
//! linear memory. The TypeScript host controller (`DeterministicController`)
//! manages the `T0` baseline copy, 4 KB page-delta diff/restore over
//! `WebAssembly.Memory`, event log, checkpoints, rollback ring buffer, Canvas2D
//! rendering, and WebAudio.

use crate::format::{
    ReplayEnvelope, ReplayInputEvent, SaveStateEnvelope, StampedEvent,
    format_hex_bytes, format_hex_u64, parse_assets_bin, parse_checkpoints_bin,
};
use crate::vm::{DEFAULT_WASM_BUILD_ID, DeterministicVm};
use ruffle_core::DeterministicConfig;
use serde::Serialize;
use std::collections::BTreeMap;
use wasm_bindgen::prelude::*;

#[wasm_bindgen(inline_js = "
const SLOT_SYM = Symbol.for('ruffle.det.hostCallbacks');
const OOB_SYM = Symbol.for('ruffle.det.oobCallbacks');
globalThis[OOB_SYM] = true;
export function det_has_trace_observer_js() {
    const slot = globalThis[SLOT_SYM];
    return Boolean(slot && typeof slot.onTrace === 'function');
}
export function det_has_fscommand_handler_js() {
    const slot = globalThis[SLOT_SYM];
    return Boolean(slot && typeof slot.onFsCommand === 'function');
}
export function det_emit_trace_js(msg) {
    const slot = globalThis[SLOT_SYM];
    if (slot && typeof slot.onTrace === 'function') {
        try {
            slot.onTrace(msg);
        } catch (_) {}
    }
}
export function det_emit_fscommand_js(cmd, args) {
    const slot = globalThis[SLOT_SYM];
    if (slot && typeof slot.onFsCommand === 'function') {
        try {
            slot.onFsCommand(cmd, args);
        } catch (_) {}
    }
}
")]
extern "C" {
    #[wasm_bindgen(js_name = det_has_trace_observer_js)]
    pub(crate) fn det_has_trace_observer() -> bool;

    #[wasm_bindgen(js_name = det_has_fscommand_handler_js)]
    pub(crate) fn det_has_fscommand_handler() -> bool;

    #[wasm_bindgen(js_name = det_emit_trace_js)]
    pub(crate) fn det_emit_trace(msg: &str);

    #[wasm_bindgen(js_name = det_emit_fscommand_js)]
    pub(crate) fn det_emit_fscommand(cmd: &str, args: &str);
}

#[derive(Serialize)]
struct JsReplayCheckpointMeta {
    frame_index: u32,
    state_hash: String,
    byte_len: usize,
}

#[derive(Serialize)]
struct JsReplayHeader {
    format_version: u16,
    wasm_build_id: String,
    ruffle_commit: String,
    swf_sha256: String,
    asset_manifest_sha256: Option<String>,
    metadata_json: Option<String>,
    seed_lo: u32,
    seed_hi: u32,
    start_epoch_ms: f64,
    fixed_fps: f64,
    timezone_offset_secs: Option<i32>,
    parameters: Vec<(String, String)>,
    swf_url: Option<String>,
    base_url: Option<String>,
    max_timeout_checks: Option<u32>,
    total_frames: u32,
    event_count: usize,
    checkpoint_count: usize,
    checkpoints: Vec<JsReplayCheckpointMeta>,
    events_by_frame: Vec<(u32, Vec<ReplayInputEvent>)>,
    stamped_events: Vec<StampedEvent>,
    initial_sols: Vec<(String, Vec<u8>)>,
}

#[derive(Serialize)]
struct JsSaveStateHeader {
    format_version: u16,
    wasm_build_id: String,
    ruffle_commit: String,
    swf_sha256: String,
    asset_manifest_sha256: Option<String>,
    baseline_t0_hash: Option<String>,
    frame_index: u32,
    seed_lo: u32,
    seed_hi: u32,
    start_epoch_ms: f64,
    fixed_fps: f64,
    timezone_offset_secs: Option<i32>,
    parameters: Vec<(String, String)>,
    swf_url: Option<String>,
    base_url: Option<String>,
    max_timeout_checks: Option<u32>,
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
        Self::new_with_assets(
            swf_bytes,
            swf_url,
            seed_lo,
            seed_hi,
            start_epoch_ms,
            fixed_fps,
            wasm_build_id,
            ruffle_commit,
            initial_sols_json,
            &[],
        )
    }

    /// Boots a deterministic VM with an optional binary-packed virtual asset bundle.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_assets(
        swf_bytes: &[u8],
        swf_url: &str,
        seed_lo: u32,
        seed_hi: u32,
        start_epoch_ms: f64,
        fixed_fps: f64,
        wasm_build_id: &str,
        ruffle_commit: &str,
        initial_sols_json: &str,
        assets_bin: &[u8],
    ) -> Result<WasmDeterministicVm, JsValue> {
        Self::new_with_options(
            swf_bytes,
            swf_url,
            seed_lo,
            seed_hi,
            start_epoch_ms,
            fixed_fps,
            0,
            wasm_build_id,
            ruffle_commit,
            initial_sols_json,
            assets_bin,
            "",
            None,
            None,
            None,
        )
    }

    /// Boots a deterministic VM with virtual assets, explicit `timezone_offset_secs`,
    /// JSON-encoded FlashVars (`parameters_json` as `Array<[string, string]>`),
    /// optional per-frame `max_timeout_checks` op-count cap active from frame-0 preload
    /// onward (pass `None` or `Some(0)` for uncapped), optional custom `base_url` for
    /// relative sub-asset resolution, and optional `lazy_assets` flag for host-driven
    /// on-demand external asset fetching.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_options(
        swf_bytes: &[u8],
        swf_url: &str,
        seed_lo: u32,
        seed_hi: u32,
        start_epoch_ms: f64,
        fixed_fps: f64,
        timezone_offset_secs: i32,
        wasm_build_id: &str,
        ruffle_commit: &str,
        initial_sols_json: &str,
        assets_bin: &[u8],
        parameters_json: &str,
        max_timeout_checks: Option<u32>,
        base_url: Option<String>,
        lazy_assets: Option<bool>,
    ) -> Result<WasmDeterministicVm, JsValue> {
        console_error_panic_hook::set_once();

        let seed = (u64::from(seed_hi) << 32) | u64::from(seed_lo);
        crate::wasm_entropy::seed_det_entropy(seed);
        let mut cfg = DeterministicConfig::new(seed, start_epoch_ms.round() as i64)
            .with_timezone_offset_secs(timezone_offset_secs);
        if fixed_fps.is_finite() && fixed_fps > 0.0 {
            cfg = cfg.with_fixed_fps(Some(fixed_fps));
        }
        if let Some(cap) = max_timeout_checks.filter(|&c| c > 0) {
            cfg = cfg.with_max_timeout_checks(Some(cap));
        }

        let initial_sols: Vec<(String, Vec<u8>)> = if initial_sols_json.trim().is_empty() {
            Vec::new()
        } else {
            serde_json::from_str(initial_sols_json)
                .map_err(|e| JsValue::from_str(&format!("Invalid initial_sols_json: {e}")))?
        };

        let parameters: Vec<(String, String)> = if parameters_json.trim().is_empty() {
            Vec::new()
        } else {
            serde_json::from_str(parameters_json)
                .map_err(|e| JsValue::from_str(&format!("Invalid parameters_json: {e}")))?
        };

        let virtual_assets = parse_assets_bin(assets_bin).map_err(|e| JsValue::from_str(&e))?;

        let build_id = if wasm_build_id.is_empty() {
            DEFAULT_WASM_BUILD_ID.to_string()
        } else {
            wasm_build_id.to_string()
        };

        let mut inner = DeterministicVm::new_with_full_options(
            swf_bytes,
            swf_url,
            base_url.as_deref(),
            cfg,
            initial_sols,
            virtual_assets,
            lazy_assets.unwrap_or(false),
            parameters,
            build_id,
            ruffle_commit.to_string(),
        )
        .map_err(|e| JsValue::from_str(&e))?;

        // Keep input recording in the JS host controller so WASM linear memory
        // stays pure Flash VM state with fewer dirty snapshot pages.
        inner.set_record_events(false);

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

    pub fn asset_manifest_sha256_hex(&self) -> String {
        self.inner.asset_manifest_sha256_hex()
    }

    /// Zero-allocation 64-bit logical state digest (does not allocate in WASM
    /// linear memory, so observing it never perturbs raw `getStateHash()` parity).
    pub fn logical_state_hash_u64(&self) -> u64 {
        self.inner.logical_state_hash()
    }

    pub fn logical_state_hash_hex(&self) -> String {
        self.inner.logical_state_hash_hex()
    }

    pub fn wasm_build_id(&self) -> String {
        self.inner.wasm_build_id().to_string()
    }

    /// Zero-JSON fast-path frame step with no inputs.
    pub fn step_frame_empty(&mut self, render: bool) -> Vec<u8> {
        self.inner.step_frame_empty(render)
    }

    /// Zero-JSON fast-path frame step with no inputs and independent video/audio flags.
    pub fn step_frame_empty_with_flags(
        &mut self,
        render_video: bool,
        render_audio: bool,
    ) -> Vec<u8> {
        self.inner
            .step_frame_with_flags(&[], render_video, render_audio)
    }

    /// Zero-JSON fast-path frame step with a binary-encoded input batch.
    pub fn step_frame_bin(&mut self, batch_bytes: &[u8], render: bool) -> Result<Vec<u8>, JsValue> {
        self.inner
            .step_frame_bin(batch_bytes, render)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Zero-JSON fast-path frame step with a binary-encoded input batch and independent
    /// video/audio output flags (lets high-FPS catch-up ticks skip video rendering while
    /// preserving continuous 44.1 kHz stereo audio).
    pub fn step_frame_bin_with_flags(
        &mut self,
        batch_bytes: &[u8],
        render_video: bool,
        render_audio: bool,
    ) -> Result<Vec<u8>, JsValue> {
        self.inner
            .step_frame_bin_with_flags(batch_bytes, render_video, render_audio)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// High-throughput headless batch step advancing `total_frames` frames in one WASM call.
    pub fn step_frames_batch(
        &mut self,
        total_frames: u32,
        packed_schedule: &[u8],
        render_last: bool,
    ) -> Result<Vec<u8>, JsValue> {
        self.inner
            .step_frames_batch(total_frames, packed_schedule, render_last)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Backwards-compatible JSON frame step. Returns binary `RFD2` frame packet when `render` is true.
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

    /// Flushes SharedObjects without running full GC compaction (instant quick-save path).
    pub fn flush_shared_objects(&mut self) {
        self.inner.flush_shared_objects();
    }

    /// Re-syncs proxy render/audio state immediately after restoring WASM RAM pages.
    pub fn post_restore_sync(&mut self) {
        self.inner.post_restore_sync();
    }

    /// Renders the current frame without advancing simulation time (used after restore/seek).
    pub fn render_current_frame(&mut self) -> Vec<u8> {
        self.inner.render_current_frame_packet()
    }

    /// Exports recorded inputs (supplied by host) + optional checkpoints + optional metadata
    /// as a compressed `RFRP` v1 replay blob.
    pub fn export_replay_with_log(
        &self,
        events_json: &str,
        checkpoints_bin: &[u8],
        metadata_json: &str,
    ) -> Result<Vec<u8>, JsValue> {
        let events: Vec<StampedEvent> = if events_json.trim().is_empty() || events_json == "[]" {
            Vec::new()
        } else {
            serde_json::from_str(events_json)
                .map_err(|e| JsValue::from_str(&format!("Invalid events JSON: {e}")))?
        };
        let checkpoints =
            parse_checkpoints_bin(checkpoints_bin).map_err(|e| JsValue::from_str(&e))?;
        let meta = if metadata_json.trim().is_empty() {
            None
        } else {
            Some(metadata_json)
        };
        self.inner
            .export_replay_envelope_with_overrides(Some(&events), Some(&checkpoints), meta)
            .encode()
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Legacy export (uses internal VM event log if recording was enabled).
    pub fn export_replay(&self) -> Result<Vec<u8>, JsValue> {
        self.inner
            .export_replay_bytes()
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Wraps a host-computed 4 KB page-delta + Layer 1 canonical recipe (built from
    /// host-owned event log) + Layer 3 `.sol`s into a versioned `RFSS` v1 save-state blob.
    #[allow(clippy::too_many_arguments)]
    pub fn export_save_state_with_log(
        &mut self,
        page_delta_gz: &[u8],
        raw_mem_len: u32,
        mem_hash_lo: u32,
        mem_hash_hi: u32,
        events_json: &str,
        metadata_json: &str,
    ) -> Result<Vec<u8>, JsValue> {
        let mem_hash = (u64::from(mem_hash_hi) << 32) | u64::from(mem_hash_lo);
        let delta_opt = if page_delta_gz.is_empty() {
            None
        } else {
            Some(page_delta_gz.to_vec())
        };
        let events: Vec<StampedEvent> = if events_json.trim().is_empty() || events_json == "[]" {
            Vec::new()
        } else {
            serde_json::from_str(events_json)
                .map_err(|e| JsValue::from_str(&format!("Invalid events JSON: {e}")))?
        };
        let meta = if metadata_json.trim().is_empty() {
            None
        } else {
            Some(metadata_json)
        };
        let env = self
            .inner
            .export_save_state_envelope_with_overrides(
                delta_opt,
                raw_mem_len,
                Some(mem_hash),
                Some(&events),
                meta,
            )
            .map_err(|e| JsValue::from_str(&e))?;
        env.encode().map_err(|e| JsValue::from_str(&e))
    }

    /// Legacy save-state export.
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

    pub fn sol_count(&self) -> u32 {
        self.inner.sol_count() as u32
    }

    pub fn is_virtual_keyboard_open(&self) -> bool {
        self.inner.is_virtual_keyboard_open()
    }

    pub fn virtual_keyboard_open_seq(&self) -> u32 {
        self.inner.virtual_keyboard_open_seq()
    }

    pub fn set_max_timeout_checks(&mut self, max_checks: u32) {
        self.inner
            .set_max_timeout_checks(if max_checks == 0 { None } else { Some(max_checks) });
    }

    pub fn did_last_frame_hit_op_limit(&self) -> bool {
        self.inner.did_last_frame_hit_op_limit()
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

    pub fn merge_sols_json(&mut self, json: &str) -> Result<(), JsValue> {
        let sols: Vec<(String, Vec<u8>)> =
            serde_json::from_str(json).map_err(|e| JsValue::from_str(&e.to_string()))?;
        self.inner.merge_sols(&sols);
        Ok(())
    }

    pub fn movie_metadata_json(&self) -> Result<String, JsValue> {
        self.inner
            .movie_metadata_json()
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Deterministically rasterizes the current frame on CPU (`SoftCanvas`) and returns
    /// flat straight-RGBA8 bytes (`stage_width * stage_height * 4`).
    pub fn render_frame_rgba(&mut self) -> Vec<u8> {
        self.inner.render_frame_rgba().2
    }

    pub fn set_capture_traces(&mut self, enabled: bool) {
        self.inner.set_capture_traces(enabled);
    }

    pub fn drain_traces_json(&mut self) -> Result<String, JsValue> {
        let traces = self.inner.drain_traces();
        if traces.is_empty() {
            return Ok(String::new());
        }
        serde_json::to_string(&traces).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn set_capture_fscommands(&mut self, enabled: bool) {
        self.inner.set_capture_fscommands(enabled);
    }

    pub fn drain_fscommands_json(&mut self) -> Result<String, JsValue> {
        let cmds = self.inner.drain_fscommands();
        if cmds.is_empty() {
            return Ok(String::new());
        }
        serde_json::to_string(&cmds).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn shape_count(&self) -> u32 {
        self.inner.resource_counts().0 as u32
    }

    pub fn bitmap_count(&self) -> u32 {
        self.inner.resource_counts().1 as u32
    }

    pub fn virtual_elapsed_ms(&self) -> f64 {
        self.inner.virtual_elapsed_ms()
    }

    pub fn virtual_epoch_ms(&self) -> f64 {
        self.inner.virtual_epoch_ms() as f64
    }

    pub fn swf_url(&self) -> String {
        self.inner.swf_url().to_string()
    }

    pub fn base_url(&self) -> String {
        self.inner.effective_base_url().to_string()
    }

    pub fn explicit_base_url(&self) -> Option<String> {
        self.inner.base_url().map(ToString::to_string)
    }

    pub fn has_pending_asset_requests(&self) -> bool {
        self.inner.has_pending_asset_requests()
    }

    pub fn pending_asset_requests_json(&self) -> Result<String, JsValue> {
        let pending = self.inner.pending_asset_requests();
        if pending.is_empty() {
            return Ok("[]".to_string());
        }
        serde_json::to_string(&pending).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn provide_virtual_asset(
        &mut self,
        url: &str,
        bytes: &[u8],
        final_url: Option<String>,
        request_key: Option<String>,
    ) {
        self.inner.provide_virtual_asset_with_options(
            url,
            final_url.as_deref(),
            request_key.as_deref(),
            bytes,
        );
    }

    pub fn fail_virtual_asset(
        &mut self,
        url: &str,
        error_message: &str,
        request_key: Option<String>,
    ) {
        self.inner
            .fail_virtual_asset_with_key(url, request_key.as_deref(), error_message);
    }
}

/// Decodes a compressed `RFRP` v1 replay blob into a structured JSON object for the JS controller.
#[wasm_bindgen]
pub fn decode_replay_blob(bytes: &[u8]) -> Result<String, JsValue> {
    let env = ReplayEnvelope::decode(bytes).map_err(|e| JsValue::from_str(&e))?;
    let mut grouped: BTreeMap<u32, Vec<ReplayInputEvent>> = BTreeMap::new();
    for stamped in &env.events {
        grouped
            .entry(stamped.frame)
            .or_default()
            .push(stamped.event.clone());
    }
    let checkpoints = env
        .checkpoints
        .iter()
        .map(|cp| JsReplayCheckpointMeta {
            frame_index: cp.frame_index,
            state_hash: format_hex_u64(cp.state_hash),
            byte_len: cp.page_delta_gz.len(),
        })
        .collect();
    let asset_manifest_sha256 = env.asset_manifest_sha256().map(|h| format_hex_bytes(&h));
    let metadata_json = env.replay_metadata_json().map(ToString::to_string);
    let timezone_offset_secs = env.timezone_offset_secs();
    let parameters = env.parameters();
    let swf_url = env.swf_url().map(ToString::to_string);
    let base_url = env.base_url().map(ToString::to_string);
    let max_timeout_checks = env.max_timeout_checks();
    let event_count = env.events.len();
    let checkpoint_count = env.checkpoints.len();
    let header = JsReplayHeader {
        format_version: env.format_version,
        wasm_build_id: env.wasm_build_id,
        ruffle_commit: env.ruffle_commit,
        swf_sha256: format_hex_bytes(&env.swf_sha256),
        asset_manifest_sha256,
        metadata_json,
        seed_lo: env.seed as u32,
        seed_hi: (env.seed >> 32) as u32,
        start_epoch_ms: env.start_epoch_ms as f64,
        fixed_fps: env.fixed_fps,
        timezone_offset_secs,
        parameters,
        swf_url,
        base_url,
        max_timeout_checks,
        total_frames: env.total_frames,
        event_count,
        checkpoint_count,
        checkpoints,
        events_by_frame: grouped.into_iter().collect(),
        stamped_events: env.events,
        initial_sols: env.initial_sols,
    };
    serde_json::to_string(&header).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Extracts the gzip-compressed 4 KB page-delta bytes of checkpoint `index` from an `RFRP` blob.
#[wasm_bindgen]
pub fn extract_replay_checkpoint_delta(bytes: &[u8], index: u32) -> Result<Vec<u8>, JsValue> {
    let env = ReplayEnvelope::decode(bytes).map_err(|e| JsValue::from_str(&e))?;
    env.checkpoints
        .get(index as usize)
        .map(|cp| cp.page_delta_gz.clone())
        .ok_or_else(|| JsValue::from_str(&format!("Replay checkpoint index {index} out of range")))
}

/// Inspects an `RFSS` v1 save-state envelope header as JSON.
#[wasm_bindgen]
pub fn decode_save_state_header(bytes: &[u8]) -> Result<String, JsValue> {
    let env = SaveStateEnvelope::decode(bytes).map_err(|e| JsValue::from_str(&e))?;
    let asset_manifest_sha256 = env.asset_manifest_sha256().map(|h| format_hex_bytes(&h));
    let baseline_t0_hash = env.baseline_t0_hash().map(format_hex_u64);
    let timezone_offset_secs = env.timezone_offset_secs();
    let parameters = env.parameters();
    let swf_url = env.swf_url().map(ToString::to_string);
    let base_url = env.base_url().map(ToString::to_string);
    let max_timeout_checks = env.max_timeout_checks();
    let sol_count = env.sols.len();
    let header = JsSaveStateHeader {
        format_version: env.format_version,
        wasm_build_id: env.wasm_build_id,
        ruffle_commit: env.ruffle_commit,
        swf_sha256: format_hex_bytes(&env.swf_sha256),
        asset_manifest_sha256,
        baseline_t0_hash,
        frame_index: env.frame_index,
        seed_lo: env.seed as u32,
        seed_hi: (env.seed >> 32) as u32,
        start_epoch_ms: env.start_epoch_ms as f64,
        fixed_fps: env.fixed_fps,
        timezone_offset_secs,
        parameters,
        swf_url,
        base_url,
        max_timeout_checks,
        raw_mem_len: env.raw_mem_len,
        state_hash: format_hex_u64(env.state_hash),
        has_canonical_recipe: !env.canonical_recipe.is_empty(),
        has_page_delta: env.page_delta_gz.is_some(),
        sol_count,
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
