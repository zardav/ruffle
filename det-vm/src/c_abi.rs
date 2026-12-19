//! Generic, zero-import C-ABI WebAssembly export surface for `ruffle_det_vm`.
//!
//! Activated via `--no-default-features --features wasm_c_abi` on `wasm32-unknown-unknown`.
//! Produces a self-contained `.wasm` module with ZERO host imports (no JS glue, no WASI)
//! suitable for embedding in any standard WASM runtime (e.g., Wasmtime, Wasmer, Wasmi).
//!
//! Because all VM state lives exclusively inside contiguous WASM linear memory,
//! hosts can implement instant 4 KB dirty-page delta save states, rewind, and
//! deterministic rollback by snapshotting and restoring linear memory directly.

use crate::format::parse_assets_bin;
use crate::vm::{DEFAULT_WASM_BUILD_ID, DeterministicVm};
use ruffle_core::DeterministicConfig;
use serde::Deserialize;
use std::alloc::{Layout, alloc, dealloc};
use std::collections::BTreeMap;
use std::sync::Mutex;

struct HostSlot {
    vm: Option<DeterministicVm>,
    last_out: Vec<u8>,
    last_error: Vec<u8>,
}

impl HostSlot {
    const fn new() -> Self {
        Self {
            vm: None,
            last_out: Vec::new(),
            last_error: Vec::new(),
        }
    }

    fn set_error(&mut self, msg: impl AsRef<str>) {
        self.last_error.clear();
        self.last_error.extend_from_slice(msg.as_ref().as_bytes());
    }

    fn set_out(&mut self, data: Vec<u8>) {
        self.last_out = data;
        self.last_error.clear();
    }
}

// SAFETY: `c_abi` only compiles on single-threaded `wasm32-unknown-unknown`.
unsafe impl Send for HostSlot {}

static SLOT: Mutex<HostSlot> = Mutex::new(HostSlot::new());

#[derive(Deserialize)]
struct CreateConfig {
    #[serde(default)]
    swf_url: String,
    #[serde(default)]
    base_url: Option<String>,
    #[serde(default)]
    seed_lo: u32,
    #[serde(default)]
    seed_hi: u32,
    #[serde(default)]
    start_epoch_ms: i64,
    #[serde(default)]
    fixed_fps: f64,
    #[serde(default)]
    timezone_offset_secs: i32,
    #[serde(default)]
    parameters: Vec<(String, String)>,
    #[serde(default)]
    initial_sols: Vec<(String, Vec<u8>)>,
    #[serde(default)]
    wasm_build_id: String,
    #[serde(default)]
    ruffle_commit: String,
    #[serde(default)]
    max_timeout_checks: Option<u32>,
    #[serde(default)]
    record_events: bool,
}

unsafe fn slice_from_raw<'a>(ptr: *const u8, len: u32) -> &'a [u8] {
    if len == 0 || ptr.is_null() {
        &[]
    } else {
        // SAFETY: Host passes a valid pointer & length inside WASM linear memory.
        unsafe { std::slice::from_raw_parts(ptr, len as usize) }
    }
}

/// Allocates `len` bytes (8-byte aligned) in WASM linear memory for host writes.
#[unsafe(no_mangle)]
pub extern "C" fn det_vm_alloc(len: u32) -> *mut u8 {
    let size = (len as usize).max(1);
    let Ok(layout) = Layout::from_size_align(size, 8) else {
        return std::ptr::null_mut();
    };
    // SAFETY: `layout` has non-zero size and power-of-two alignment.
    unsafe { alloc(layout) }
}

/// Frees a buffer previously allocated by [`det_vm_alloc`].
///
/// # Safety
/// `ptr` and `len` must originate from a prior [`det_vm_alloc`] call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn det_vm_free(ptr: *mut u8, len: u32) {
    if ptr.is_null() {
        return;
    }
    let size = (len as usize).max(1);
    if let Ok(layout) = Layout::from_size_align(size, 8) {
        // SAFETY: Caller guarantees `ptr` and `len` came from `det_vm_alloc`.
        unsafe { dealloc(ptr, layout) };
    }
}

/// Pointer to the output byte buffer produced by the last successful call.
#[unsafe(no_mangle)]
pub extern "C" fn det_vm_last_out_ptr() -> *const u8 {
    let slot = SLOT.lock().unwrap();
    slot.last_out.as_ptr()
}

/// Byte length of the output buffer produced by the last successful call.
#[unsafe(no_mangle)]
pub extern "C" fn det_vm_last_out_len() -> u32 {
    let slot = SLOT.lock().unwrap();
    slot.last_out.len() as u32
}

/// Pointer to the UTF-8 error message produced by the last failed call.
#[unsafe(no_mangle)]
pub extern "C" fn det_vm_last_error_ptr() -> *const u8 {
    let slot = SLOT.lock().unwrap();
    slot.last_error.as_ptr()
}

/// Byte length of the UTF-8 error message produced by the last failed call.
#[unsafe(no_mangle)]
pub extern "C" fn det_vm_last_error_len() -> u32 {
    let slot = SLOT.lock().unwrap();
    slot.last_error.len() as u32
}

/// Initializes a new [`DeterministicVm`] inside WASM linear memory.
///
/// Returns `1` on success, `0` on error (inspect `det_vm_last_error_*`).
///
/// # Safety
/// Pointer/length pairs must reference valid initialized bytes in WASM linear memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn det_vm_create(
    config_json_ptr: *const u8,
    config_json_len: u32,
    swf_ptr: *const u8,
    swf_len: u32,
    assets_bin_ptr: *const u8,
    assets_bin_len: u32,
) -> i32 {
    let config_bytes = unsafe { slice_from_raw(config_json_ptr, config_json_len) };
    let swf_bytes = unsafe { slice_from_raw(swf_ptr, swf_len) };
    let assets_bytes = unsafe { slice_from_raw(assets_bin_ptr, assets_bin_len) };

    let mut slot = SLOT.lock().unwrap();
    slot.vm = None;
    slot.last_out.clear();
    slot.last_error.clear();

    let cfg: CreateConfig = if config_bytes.is_empty() {
        CreateConfig {
            swf_url: String::new(),
            base_url: None,
            seed_lo: 0,
            seed_hi: 0,
            start_epoch_ms: 1_700_000_000_000,
            fixed_fps: 0.0,
            timezone_offset_secs: 0,
            parameters: Vec::new(),
            initial_sols: Vec::new(),
            wasm_build_id: String::new(),
            ruffle_commit: String::new(),
            max_timeout_checks: None,
            record_events: false,
        }
    } else {
        match serde_json::from_slice(config_bytes) {
            Ok(c) => c,
            Err(e) => {
                slot.set_error(format!("Invalid create config JSON: {e}"));
                return 0;
            }
        }
    };

    let virtual_assets: BTreeMap<String, Vec<u8>> = if assets_bytes.is_empty() {
        BTreeMap::new()
    } else {
        match parse_assets_bin(assets_bytes) {
            Ok(map) => map,
            Err(e) => {
                slot.set_error(format!("Invalid virtual assets blob: {e}"));
                return 0;
            }
        }
    };

    let seed = u64::from(cfg.seed_lo) | (u64::from(cfg.seed_hi) << 32);
    crate::wasm_entropy::seed_det_entropy(seed);

    let det_cfg = DeterministicConfig::new(seed, cfg.start_epoch_ms).with_fixed_fps(
        if cfg.fixed_fps.is_finite() && cfg.fixed_fps > 0.0 {
            Some(cfg.fixed_fps)
        } else {
            None
        },
    )
    .with_timezone_offset_secs(cfg.timezone_offset_secs)
    .with_max_timeout_checks(cfg.max_timeout_checks.filter(|&v| v > 0));

    let build_id = if cfg.wasm_build_id.is_empty() {
        DEFAULT_WASM_BUILD_ID.to_string()
    } else {
        cfg.wasm_build_id
    };

    match DeterministicVm::new_with_full_options(
        swf_bytes,
        &cfg.swf_url,
        cfg.base_url.as_deref(),
        det_cfg,
        cfg.initial_sols,
        virtual_assets,
        false,
        cfg.parameters,
        build_id,
        cfg.ruffle_commit,
    ) {
        Ok(mut vm) => {
            vm.set_record_events(cfg.record_events);
            slot.vm = Some(vm);
            1
        }
        Err(e) => {
            slot.set_error(e);
            0
        }
    }
}

/// Drops the active VM and clears scratch buffers.
#[unsafe(no_mangle)]
pub extern "C" fn det_vm_destroy() {
    let mut slot = SLOT.lock().unwrap();
    slot.vm = None;
    slot.last_out.clear();
    slot.last_error.clear();
}

/// Advances the VM by one deterministic frame with no input events.
/// Writes the resulting `RFD2` frame packet to `last_out`.
#[unsafe(no_mangle)]
pub extern "C" fn det_vm_step_frame_empty(render: u32) -> i32 {
    let mut slot = SLOT.lock().unwrap();
    let Some(vm) = slot.vm.as_mut() else {
        slot.set_error("VM not initialized");
        return 0;
    };
    let pkt = vm.step_frame_empty(render != 0);
    slot.set_out(pkt);
    1
}

/// Advances the VM by one deterministic frame using a binary-encoded input batch
/// (`encode_input_batch` wire format). Writes the resulting `RFD2` packet to `last_out`.
///
/// # Safety
/// `batch_ptr`..`batch_ptr + batch_len` must be valid readable WASM memory when `batch_len > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn det_vm_step_frame_bin(
    batch_ptr: *const u8,
    batch_len: u32,
    render: u32,
) -> i32 {
    let batch = unsafe { slice_from_raw(batch_ptr, batch_len) };
    let mut slot = SLOT.lock().unwrap();
    let Some(vm) = slot.vm.as_mut() else {
        slot.set_error("VM not initialized");
        return 0;
    };
    match vm.step_frame_bin(batch, render != 0) {
        Ok(pkt) => {
            slot.set_out(pkt);
            1
        }
        Err(e) => {
            slot.set_error(e);
            0
        }
    }
}

/// Advances the VM by one deterministic frame with independent video and audio output flags.
///
/// # Safety
/// `batch_ptr`..`batch_ptr + batch_len` must be valid readable WASM memory when `batch_len > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn det_vm_step_frame_bin_ex(
    batch_ptr: *const u8,
    batch_len: u32,
    render_video: u32,
    render_audio: u32,
) -> i32 {
    let batch = unsafe { slice_from_raw(batch_ptr, batch_len) };
    let mut slot = SLOT.lock().unwrap();
    let Some(vm) = slot.vm.as_mut() else {
        slot.set_error("VM not initialized");
        return 0;
    };
    match vm.step_frame_bin_with_flags(batch, render_video != 0, render_audio != 0) {
        Ok(pkt) => {
            slot.set_out(pkt);
            1
        }
        Err(e) => {
            slot.set_error(e);
            0
        }
    }
}

/// Re-renders the current frame without advancing simulation time.
/// Writes an `RFD2` frame packet (empty PCM) to `last_out`.
#[unsafe(no_mangle)]
pub extern "C" fn det_vm_render_current_frame() -> i32 {
    let mut slot = SLOT.lock().unwrap();
    let Some(vm) = slot.vm.as_mut() else {
        slot.set_error("VM not initialized");
        return 0;
    };
    let pkt = vm.render_current_frame_packet();
    slot.set_out(pkt);
    1
}

/// Deterministically rasterizes the current frame on CPU (`SoftCanvas`) and writes
/// `[width: u32 LE][height: u32 LE][straight RGBA8 pixels...]` into `last_out`.
#[unsafe(no_mangle)]
pub extern "C" fn det_vm_render_frame_rgba() -> i32 {
    let mut slot = SLOT.lock().unwrap();
    let Some(vm) = slot.vm.as_mut() else {
        slot.set_error("VM not initialized");
        return 0;
    };
    let (w, h, rgba) = vm.render_frame_rgba();
    let mut out = Vec::with_capacity(8 + rgba.len());
    out.extend_from_slice(&w.to_le_bytes());
    out.extend_from_slice(&h.to_le_bytes());
    out.extend_from_slice(&rgba);
    slot.set_out(out);
    1
}

/// Flushes dirty SharedObjects and marks host render resources dirty before a memory snapshot.
#[unsafe(no_mangle)]
pub extern "C" fn det_vm_prepare_for_snapshot() {
    let mut slot = SLOT.lock().unwrap();
    if let Some(vm) = slot.vm.as_mut() {
        vm.prepare_for_snapshot();
    }
}

/// Marks all shapes/bitmaps dirty after restoring linear memory so the host re-uploads GPU assets.
#[unsafe(no_mangle)]
pub extern "C" fn det_vm_post_restore_sync() {
    let mut slot = SLOT.lock().unwrap();
    if let Some(vm) = slot.vm.as_mut() {
        vm.post_restore_sync();
    }
}

/// Flushes all pending Flash `SharedObject` saves into the deterministic storage backend.
#[unsafe(no_mangle)]
pub extern "C" fn det_vm_flush_shared_objects() {
    let mut slot = SLOT.lock().unwrap();
    if let Some(vm) = slot.vm.as_mut() {
        vm.flush_shared_objects();
    }
}

/// Exports all persisted `.sol` files as JSON `Vec<(String, Vec<u8>)>` into `last_out`.
#[unsafe(no_mangle)]
pub extern "C" fn det_vm_export_sols_json() -> i32 {
    let mut slot = SLOT.lock().unwrap();
    let Some(vm) = slot.vm.as_mut() else {
        slot.set_error("VM not initialized");
        return 0;
    };
    let sols = vm.export_sols();
    match serde_json::to_vec(&sols) {
        Ok(bytes) => {
            slot.set_out(bytes);
            1
        }
        Err(e) => {
            slot.set_error(e.to_string());
            0
        }
    }
}

/// Replaces all `.sol` files from a JSON `Vec<(String, Vec<u8>)>` buffer.
///
/// # Safety
/// `ptr`..`ptr + len` must be valid readable WASM memory when `len > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn det_vm_import_sols_json(ptr: *const u8, len: u32) -> i32 {
    let bytes = unsafe { slice_from_raw(ptr, len) };
    let mut slot = SLOT.lock().unwrap();
    let Some(vm) = slot.vm.as_mut() else {
        slot.set_error("VM not initialized");
        return 0;
    };
    let sols: Vec<(String, Vec<u8>)> = if bytes.is_empty() {
        Vec::new()
    } else {
        match serde_json::from_slice(bytes) {
            Ok(v) => v,
            Err(e) => {
                slot.set_error(e.to_string());
                return 0;
            }
        }
    };
    vm.import_sols(&sols);
    slot.last_error.clear();
    1
}

/// Merges `.sol` files from a JSON `Vec<(String, Vec<u8>)>` buffer into existing storage.
///
/// # Safety
/// `ptr`..`ptr + len` must be valid readable WASM memory when `len > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn det_vm_merge_sols_json(ptr: *const u8, len: u32) -> i32 {
    let bytes = unsafe { slice_from_raw(ptr, len) };
    let mut slot = SLOT.lock().unwrap();
    let Some(vm) = slot.vm.as_mut() else {
        slot.set_error("VM not initialized");
        return 0;
    };
    let sols: Vec<(String, Vec<u8>)> = if bytes.is_empty() {
        Vec::new()
    } else {
        match serde_json::from_slice(bytes) {
            Ok(v) => v,
            Err(e) => {
                slot.set_error(e.to_string());
                return 0;
            }
        }
    };
    vm.merge_sols(&sols);
    slot.last_error.clear();
    1
}

/// Exports `MovieMetadata` JSON into `last_out`.
#[unsafe(no_mangle)]
pub extern "C" fn det_vm_movie_metadata_json() -> i32 {
    let mut slot = SLOT.lock().unwrap();
    let Some(vm) = slot.vm.as_ref() else {
        slot.set_error("VM not initialized");
        return 0;
    };
    match vm.movie_metadata_json() {
        Ok(json) => {
            slot.set_out(json.into_bytes());
            1
        }
        Err(e) => {
            slot.set_error(e);
            0
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn det_vm_frame_index() -> u32 {
    SLOT.lock()
        .unwrap()
        .vm
        .as_ref()
        .map_or(0, DeterministicVm::frame_index)
}

#[unsafe(no_mangle)]
pub extern "C" fn det_vm_effective_fps() -> f64 {
    SLOT.lock()
        .unwrap()
        .vm
        .as_ref()
        .map_or(60.0, DeterministicVm::effective_fps)
}

#[unsafe(no_mangle)]
pub extern "C" fn det_vm_stage_width() -> u32 {
    SLOT.lock()
        .unwrap()
        .vm
        .as_ref()
        .map_or(550, DeterministicVm::stage_width)
}

#[unsafe(no_mangle)]
pub extern "C" fn det_vm_stage_height() -> u32 {
    SLOT.lock()
        .unwrap()
        .vm
        .as_ref()
        .map_or(400, DeterministicVm::stage_height)
}

#[unsafe(no_mangle)]
pub extern "C" fn det_vm_logical_state_hash() -> u64 {
    SLOT.lock()
        .unwrap()
        .vm
        .as_ref()
        .map_or(0, DeterministicVm::logical_state_hash)
}

#[unsafe(no_mangle)]
pub extern "C" fn det_vm_sol_count() -> u32 {
    SLOT.lock()
        .unwrap()
        .vm
        .as_ref()
        .map_or(0, |vm| vm.sol_count() as u32)
}

/// Returns a cached deterministic xxHash64 digest over all stored `.sol` files & payloads.
#[unsafe(no_mangle)]
pub extern "C" fn det_vm_sol_digest() -> u64 {
    SLOT.lock()
        .unwrap()
        .vm
        .as_ref()
        .map_or(0, DeterministicVm::sol_digest)
}

#[unsafe(no_mangle)]
pub extern "C" fn det_vm_set_max_timeout_checks(max_checks: u32) {
    if let Some(vm) = SLOT.lock().unwrap().vm.as_mut() {
        vm.set_max_timeout_checks(if max_checks == 0 {
            None
        } else {
            Some(max_checks)
        });
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn det_vm_set_capture_traces(enabled: u32) {
    if let Some(vm) = SLOT.lock().unwrap().vm.as_mut() {
        vm.set_capture_traces(enabled != 0);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn det_vm_drain_traces_json() -> i32 {
    let mut slot = SLOT.lock().unwrap();
    let Some(vm) = slot.vm.as_mut() else {
        slot.set_error("VM not initialized");
        return 0;
    };
    let traces = vm.drain_traces();
    match serde_json::to_vec(&traces) {
        Ok(bytes) => {
            slot.set_out(bytes);
            1
        }
        Err(e) => {
            slot.set_error(e.to_string());
            0
        }
    }
}
