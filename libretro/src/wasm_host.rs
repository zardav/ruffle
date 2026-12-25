//! Embedded `wasmtime` JIT runtime hosting `ruffle_det_vm.wasm` (zero-import C-ABI).
//!
//! All Flash VM state lives inside contiguous WASM linear memory. Immediately after
//! booting the SWF, we capture the immutable `T0` baseline memory image. Save states,
//! RetroArch Rewind, Run-Ahead, and Rollback Netplay serialize/restore only the dirty
//! 4 KB pages relative to `T0`, completing in sub-millisecond to low-single-digit
//! millisecond time with zero cross-CPU floating-point divergence.

use ruffle_det_vm::format::{
    PageDeltaCodec, ReplayInputEvent, encode_input_batch, gzip_compress, gzip_decompress, xxhash64,
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;
use crate::input::InputSnapshot;
use std::sync::{Arc, Mutex};
use wasmtime::{Config, Engine, Extern, ExternType, Func, Instance, Memory, Module, OptLevel, Store, TypedFunc, format_err};

const SAVESTATE_MAGIC: [u8; 4] = *b"RLRS";
const SAVESTATE_VERSION: u8 = 1;
const SAVESTATE_FLAG_GZIP: u8 = 1 << 0;
const SAVESTATE_FLAG_FAST_NO_HASH: u8 = 1 << 1;
const SAVESTATE_HEADER_LEN: usize = 52;
const WASM_PAGE_BYTES: usize = 65_536;

struct CompiledRuntime {
    engine: Engine,
    module: Module,
}

static RUNTIME_CACHE: Mutex<Option<Arc<CompiledRuntime>>> = Mutex::new(None);

#[cfg(has_embedded_det_vm_wasm)]
const EMBEDDED_WASM_BYTES: &[u8] = include_bytes!(env!("EMBEDDED_DET_VM_WASM_PATH"));

fn load_wasm_bytes(system_dir: Option<&Path>) -> Result<Vec<u8>, String> {
    if let Ok(path) = std::env::var("RUFFLE_DET_VM_WASM") {
        let p = Path::new(&path);
        if p.is_file() {
            return std::fs::read(p)
                .map_err(|e| format!("Failed to read RUFFLE_DET_VM_WASM ({path}): {e}"));
        }
    }

    #[cfg(has_embedded_det_vm_wasm)]
    {
        let _ = system_dir;
        Ok(EMBEDDED_WASM_BYTES.to_vec())
    }

    #[cfg(not(has_embedded_det_vm_wasm))]
    {
        if let Some(dir) = system_dir {
            let candidate = dir.join("ruffle_det_vm.wasm");
            if candidate.is_file() {
                return std::fs::read(&candidate)
                    .map_err(|e| format!("Failed to read {}: {e}", candidate.display()));
            }
        }
        Err("ruffle_det_vm.wasm was not embedded at build time and not found in RUFFLE_DET_VM_WASM or RetroArch system directory".to_string())
    }
}

fn get_or_compile_runtime(system_dir: Option<&Path>) -> Result<Arc<CompiledRuntime>, String> {
    let mut guard = RUNTIME_CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(ref rt) = *guard {
        return Ok(Arc::clone(rt));
    }
    // Never cache transient errors (e.g. before system_dir is available); only store Ok.
    let wasm_bytes = load_wasm_bytes(system_dir)?;
    let mut config = Config::new();
    config.cranelift_opt_level(OptLevel::Speed);
    // Canonicalize IEEE-754 NaN bit patterns across x86_64 and ARM64 CPUs
    // so raw WASM linear memory hashes stay bit-identical across architectures.
    config.cranelift_nan_canonicalization(true);
    let engine = Engine::new(&config).map_err(|e| format!("Wasmtime Engine init failed: {e}"))?;
    let module = Module::from_binary(&engine, &wasm_bytes)
        .map_err(|e| format!("Failed to compile ruffle_det_vm.wasm: {e}"))?;
    let rt = Arc::new(CompiledRuntime { engine, module });
    *guard = Some(Arc::clone(&rt));
    Ok(rt)
}

/// Configuration for booting a Flash movie inside the Wasmtime deterministic VM.
#[derive(Debug, Clone)]
pub struct VmBootConfig {
    pub swf_bytes: Vec<u8>,
    pub swf_url: String,
    pub base_url: Option<String>,
    pub virtual_assets: BTreeMap<String, Vec<u8>>,
    pub parameters: Vec<(String, String)>,
    pub initial_sols: Vec<(String, Vec<u8>)>,
    pub seed: u64,
    pub start_epoch_ms: i64,
    pub fixed_fps: f64,
    pub timezone_offset_secs: i32,
    pub max_timeout_checks: Option<u32>,
}

#[derive(Serialize)]
struct WireCreateConfig<'a> {
    swf_url: &'a str,
    base_url: Option<&'a str>,
    seed_lo: u32,
    seed_hi: u32,
    start_epoch_ms: i64,
    fixed_fps: f64,
    timezone_offset_secs: i32,
    parameters: &'a [(String, String)],
    initial_sols: &'a [(String, Vec<u8>)],
    wasm_build_id: &'a str,
    ruffle_commit: &'a str,
    max_timeout_checks: Option<u32>,
    record_events: bool,
}

struct WasmExports {
    memory: Memory,
    alloc: TypedFunc<u32, u32>,
    free: TypedFunc<(u32, u32), ()>,
    last_out_ptr: TypedFunc<(), u32>,
    last_out_len: TypedFunc<(), u32>,
    last_error_ptr: TypedFunc<(), u32>,
    last_error_len: TypedFunc<(), u32>,
    create: TypedFunc<(u32, u32, u32, u32, u32, u32), i32>,
    destroy: TypedFunc<(), ()>,
    step_frame_empty: TypedFunc<u32, i32>,
    step_frame_bin: TypedFunc<(u32, u32, u32), i32>,
    step_frame_bin_ex: TypedFunc<(u32, u32, u32, u32), i32>,
    render_current_frame: TypedFunc<(), i32>,
    render_frame_rgba: TypedFunc<(), i32>,
    prepare_for_snapshot: TypedFunc<(), ()>,
    post_restore_sync: TypedFunc<(), ()>,
    flush_shared_objects: TypedFunc<(), ()>,
    export_sols_json: TypedFunc<(), i32>,
    import_sols_json: TypedFunc<(u32, u32), i32>,
    frame_index: TypedFunc<(), u32>,
    effective_fps: TypedFunc<(), f64>,
    stage_width: TypedFunc<(), u32>,
    stage_height: TypedFunc<(), u32>,
    logical_state_hash: TypedFunc<(), u64>,
    sol_count: TypedFunc<(), u32>,
    sol_digest: TypedFunc<(), u64>,
    set_max_timeout_checks: TypedFunc<u32, ()>,
}

impl WasmExports {
    fn resolve(store: &mut Store<()>, instance: &Instance) -> Result<Self, String> {
        let memory = instance
            .get_memory(&mut *store, "memory")
            .ok_or_else(|| "WASM module missing exported `memory`".to_string())?;
        let get = |name: &str| format!("WASM module missing export `{name}`");
        Ok(Self {
            memory,
            alloc: instance.get_typed_func(&mut *store, "det_vm_alloc").map_err(|_| get("det_vm_alloc"))?,
            free: instance.get_typed_func(&mut *store, "det_vm_free").map_err(|_| get("det_vm_free"))?,
            last_out_ptr: instance.get_typed_func(&mut *store, "det_vm_last_out_ptr").map_err(|_| get("det_vm_last_out_ptr"))?,
            last_out_len: instance.get_typed_func(&mut *store, "det_vm_last_out_len").map_err(|_| get("det_vm_last_out_len"))?,
            last_error_ptr: instance.get_typed_func(&mut *store, "det_vm_last_error_ptr").map_err(|_| get("det_vm_last_error_ptr"))?,
            last_error_len: instance.get_typed_func(&mut *store, "det_vm_last_error_len").map_err(|_| get("det_vm_last_error_len"))?,
            create: instance.get_typed_func(&mut *store, "det_vm_create").map_err(|_| get("det_vm_create"))?,
            destroy: instance.get_typed_func(&mut *store, "det_vm_destroy").map_err(|_| get("det_vm_destroy"))?,
            step_frame_empty: instance.get_typed_func(&mut *store, "det_vm_step_frame_empty").map_err(|_| get("det_vm_step_frame_empty"))?,
            step_frame_bin: instance.get_typed_func(&mut *store, "det_vm_step_frame_bin").map_err(|_| get("det_vm_step_frame_bin"))?,
            step_frame_bin_ex: instance.get_typed_func(&mut *store, "det_vm_step_frame_bin_ex").map_err(|_| get("det_vm_step_frame_bin_ex"))?,
            render_current_frame: instance.get_typed_func(&mut *store, "det_vm_render_current_frame").map_err(|_| get("det_vm_render_current_frame"))?,
            render_frame_rgba: instance.get_typed_func(&mut *store, "det_vm_render_frame_rgba").map_err(|_| get("det_vm_render_frame_rgba"))?,
            prepare_for_snapshot: instance.get_typed_func(&mut *store, "det_vm_prepare_for_snapshot").map_err(|_| get("det_vm_prepare_for_snapshot"))?,
            post_restore_sync: instance.get_typed_func(&mut *store, "det_vm_post_restore_sync").map_err(|_| get("det_vm_post_restore_sync"))?,
            flush_shared_objects: instance.get_typed_func(&mut *store, "det_vm_flush_shared_objects").map_err(|_| get("det_vm_flush_shared_objects"))?,
            export_sols_json: instance.get_typed_func(&mut *store, "det_vm_export_sols_json").map_err(|_| get("det_vm_export_sols_json"))?,
            import_sols_json: instance.get_typed_func(&mut *store, "det_vm_import_sols_json").map_err(|_| get("det_vm_import_sols_json"))?,
            frame_index: instance.get_typed_func(&mut *store, "det_vm_frame_index").map_err(|_| get("det_vm_frame_index"))?,
            effective_fps: instance.get_typed_func(&mut *store, "det_vm_effective_fps").map_err(|_| get("det_vm_effective_fps"))?,
            stage_width: instance.get_typed_func(&mut *store, "det_vm_stage_width").map_err(|_| get("det_vm_stage_width"))?,
            stage_height: instance.get_typed_func(&mut *store, "det_vm_stage_height").map_err(|_| get("det_vm_stage_height"))?,
            logical_state_hash: instance.get_typed_func(&mut *store, "det_vm_logical_state_hash").map_err(|_| get("det_vm_logical_state_hash"))?,
            sol_count: instance.get_typed_func(&mut *store, "det_vm_sol_count").map_err(|_| get("det_vm_sol_count"))?,
            sol_digest: instance.get_typed_func(&mut *store, "det_vm_sol_digest").map_err(|_| get("det_vm_sol_digest"))?,
            set_max_timeout_checks: instance.get_typed_func(&mut *store, "det_vm_set_max_timeout_checks").map_err(|_| get("det_vm_set_max_timeout_checks"))?,
        })
    }
}

/// Packs virtual assets into the binary wire format expected by `parse_assets_bin`.
pub fn pack_assets_bin(assets: &BTreeMap<String, Vec<u8>>) -> Vec<u8> {
    if assets.is_empty() {
        return Vec::new();
    }
    let total_bytes: usize = assets.iter().map(|(k, v)| 8 + k.len() + v.len()).sum();
    let mut out = Vec::with_capacity(4 + total_bytes);
    out.extend_from_slice(&(assets.len() as u32).to_le_bytes());
    for (path, bytes) in assets {
        let pb = path.as_bytes();
        out.extend_from_slice(&(pb.len() as u32).to_le_bytes());
        out.extend_from_slice(pb);
        out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(bytes);
    }
    out
}

pub struct WasmVmHost {
    runtime: Arc<CompiledRuntime>,
    store: Store<()>,
    exports: WasmExports,
    swf_sha256: [u8; 32],
    swf_sha256_prefix: u64,
    baseline_t0: Vec<u8>,
    stage_width: u32,
    stage_height: u32,
    effective_fps: f64,
    max_seen_mem_len: usize,
    max_serialized_len: usize,
}

impl WasmVmHost {
    pub fn boot(boot_cfg: &VmBootConfig, system_dir: Option<&Path>) -> Result<Self, String> {
        let runtime = get_or_compile_runtime(system_dir)?;
        let (mut store, exports) = Self::instantiate(&runtime)?;

        let swf_sha256: [u8; 32] = Sha256::digest(&boot_cfg.swf_bytes).into();
        let swf_sha256_prefix = u64::from_le_bytes(swf_sha256[..8].try_into().unwrap());

        let wire_cfg = WireCreateConfig {
            swf_url: &boot_cfg.swf_url,
            base_url: boot_cfg.base_url.as_deref(),
            seed_lo: boot_cfg.seed as u32,
            seed_hi: (boot_cfg.seed >> 32) as u32,
            start_epoch_ms: boot_cfg.start_epoch_ms,
            fixed_fps: boot_cfg.fixed_fps,
            timezone_offset_secs: boot_cfg.timezone_offset_secs,
            parameters: &boot_cfg.parameters,
            initial_sols: &boot_cfg.initial_sols,
            wasm_build_id: "",
            ruffle_commit: "",
            max_timeout_checks: boot_cfg.max_timeout_checks,
            record_events: false,
        };
        let cfg_json =
            serde_json::to_vec(&wire_cfg).map_err(|e| format!("Config serialize error: {e}"))?;
        let assets_bin = pack_assets_bin(&boot_cfg.virtual_assets);

        let cfg_ptr = Self::write_guest_buf(&mut store, &exports, &cfg_json)?;
        let swf_ptr = Self::write_guest_buf(&mut store, &exports, &boot_cfg.swf_bytes)?;
        let assets_ptr = if assets_bin.is_empty() {
            0
        } else {
            Self::write_guest_buf(&mut store, &exports, &assets_bin)?
        };

        let ok = exports
            .create
            .call(
                &mut store,
                (
                    cfg_ptr,
                    cfg_json.len() as u32,
                    swf_ptr,
                    boot_cfg.swf_bytes.len() as u32,
                    assets_ptr,
                    assets_bin.len() as u32,
                ),
            )
            .map_err(|e| format!("WASM trap in det_vm_create: {e}"))?;

        Self::free_guest_buf(&mut store, &exports, cfg_ptr, cfg_json.len() as u32);
        Self::free_guest_buf(&mut store, &exports, swf_ptr, boot_cfg.swf_bytes.len() as u32);
        if assets_ptr != 0 {
            Self::free_guest_buf(&mut store, &exports, assets_ptr, assets_bin.len() as u32);
        }

        if ok == 0 {
            let err = Self::read_last_error(&mut store, &exports);
            return Err(if err.is_empty() {
                "det_vm_create failed".to_string()
            } else {
                err
            });
        }

        // Prepare canonical T0 baseline snapshot (identical to web DeterministicController).
        exports
            .prepare_for_snapshot
            .call(&mut store, ())
            .map_err(|e| format!("WASM trap in prepare_for_snapshot: {e}"))?;

        let baseline_t0 = exports.memory.data(&store).to_vec();
        let stage_width = exports.stage_width.call(&mut store, ()).unwrap_or(550).max(1);
        let stage_height = exports.stage_height.call(&mut store, ()).unwrap_or(400).max(1);
        let effective_fps = exports.effective_fps.call(&mut store, ()).unwrap_or(60.0);
        let max_seen_mem_len = baseline_t0.len();

        Ok(Self {
            runtime,
            store,
            exports,
            swf_sha256,
            swf_sha256_prefix,
            baseline_t0,
            stage_width,
            stage_height,
            effective_fps,
            max_seen_mem_len,
            max_serialized_len: 0,
        })
    }

    fn instantiate(runtime: &CompiledRuntime) -> Result<(Store<()>, WasmExports), String> {
        let mut store = Store::new(&runtime.engine, ());
        // `ruffle_core` transitively references dead-code `wasm-bindgen` / `web-time`
        // placeholders that are never invoked under `deterministic_strict`. Bind any
        // such unreachable `__wbindgen_*` imports to loud deterministic trap stubs so
        // zero upstream `ruffle_core` edits are required and any accidental call traps.
        let mut imports: Vec<Extern> = Vec::new();
        for imp in runtime.module.imports() {
            let module_name = imp.module().to_string();
            let field_name = imp.name().to_string();
            if !module_name.starts_with("__wbindgen_") {
                return Err(format!(
                    "Unexpected non-wbindgen WASM import `{module_name}::{field_name}` in deterministic guest"
                ));
            }
            match imp.ty() {
                ExternType::Func(func_ty) => {
                    let trap_fn = Func::new(&mut store, func_ty, move |_caller, _params, _results| {
                        Err(format_err!(
                            "Unreachable JS import `{module_name}::{field_name}` invoked inside deterministic WASM sandbox"
                        ))
                    });
                    imports.push(Extern::Func(trap_fn));
                }
                other => {
                    return Err(format!(
                        "Unsupported WASM import kind for `{module_name}::{field_name}`: {other:?}"
                    ));
                }
            }
        }
        let instance = Instance::new(&mut store, &runtime.module, &imports)
            .map_err(|e| format!("Failed to instantiate ruffle_det_vm.wasm: {e}"))?;
        let exports = WasmExports::resolve(&mut store, &instance)?;
        Ok((store, exports))
    }

    fn write_guest_buf(
        store: &mut Store<()>,
        exports: &WasmExports,
        bytes: &[u8],
    ) -> Result<u32, String> {
        if bytes.is_empty() {
            return Ok(0);
        }
        let ptr = exports
            .alloc
            .call(&mut *store, bytes.len() as u32)
            .map_err(|e| format!("WASM trap in det_vm_alloc: {e}"))?;
        if ptr == 0 {
            return Err("WASM det_vm_alloc returned null".to_string());
        }
        let start = ptr as usize;
        let end = start + bytes.len();
        let mem = exports.memory.data_mut(&mut *store);
        if end > mem.len() {
            return Err("WASM guest allocation out of bounds".to_string());
        }
        mem[start..end].copy_from_slice(bytes);
        Ok(ptr)
    }

    fn free_guest_buf(store: &mut Store<()>, exports: &WasmExports, ptr: u32, len: u32) {
        if ptr != 0 && len > 0 {
            let _ = exports.free.call(&mut *store, (ptr, len));
        }
    }

    fn read_last_out(store: &mut Store<()>, exports: &WasmExports) -> Result<Vec<u8>, String> {
        let ptr = exports
            .last_out_ptr
            .call(&mut *store, ())
            .map_err(|e| format!("WASM trap in last_out_ptr: {e}"))? as usize;
        let len = exports
            .last_out_len
            .call(&mut *store, ())
            .map_err(|e| format!("WASM trap in last_out_len: {e}"))? as usize;
        if len == 0 {
            return Ok(Vec::new());
        }
        let mem = exports.memory.data(&*store);
        let end = ptr
            .checked_add(len)
            .ok_or_else(|| "WASM output slice overflow".to_string())?;
        if end > mem.len() {
            return Err("WASM output slice out of bounds".to_string());
        }
        Ok(mem[ptr..end].to_vec())
    }

    fn read_last_error(store: &mut Store<()>, exports: &WasmExports) -> String {
        let ptr = exports.last_error_ptr.call(&mut *store, ()).unwrap_or(0) as usize;
        let len = exports.last_error_len.call(&mut *store, ()).unwrap_or(0) as usize;
        if len == 0 {
            return String::new();
        }
        let mem = exports.memory.data(&*store);
        if ptr.saturating_add(len) <= mem.len() {
            String::from_utf8_lossy(&mem[ptr..ptr + len]).into_owned()
        } else {
            "WASM error buffer out of bounds".to_string()
        }
    }

    pub fn swf_sha256(&self) -> &[u8; 32] {
        &self.swf_sha256
    }

    pub fn stage_width(&self) -> u32 {
        self.stage_width
    }

    pub fn stage_height(&self) -> u32 {
        self.stage_height
    }

    pub fn effective_fps(&self) -> f64 {
        self.effective_fps
    }

    pub fn frame_index(&mut self) -> u32 {
        self.exports.frame_index.call(&mut self.store, ()).unwrap_or(0)
    }

    pub fn logical_state_hash(&mut self) -> u64 {
        self.exports
            .logical_state_hash
            .call(&mut self.store, ())
            .unwrap_or(0)
    }

    pub fn sol_count(&mut self) -> u32 {
        self.exports.sol_count.call(&mut self.store, ()).unwrap_or(0)
    }

    pub fn sol_digest(&mut self) -> u64 {
        self.exports.sol_digest.call(&mut self.store, ()).unwrap_or(0)
    }

    /// Marks all shapes and bitmaps dirty inside the VM so a freshly created/reset
    /// hardware GPU renderer re-uploads every live resource on the next rendered frame.
    pub fn post_restore_sync(&mut self) -> Result<(), String> {
        self.exports
            .post_restore_sync
            .call(&mut self.store, ())
            .map_err(|e| format!("WASM trap in post_restore_sync: {e}"))
    }

    pub fn memory_len(&self) -> usize {
        self.exports.memory.data(&self.store).len()
    }

    pub fn set_max_timeout_checks(&mut self, max_checks: Option<u32>) {
        let _ = self
            .exports
            .set_max_timeout_checks
            .call(&mut self.store, max_checks.unwrap_or(0));
    }

    pub fn flush_shared_objects(&mut self) {
        let _ = self.exports.flush_shared_objects.call(&mut self.store, ());
    }

    pub fn export_sols(&mut self) -> Result<Vec<(String, Vec<u8>)>, String> {
        let ok = self
            .exports
            .export_sols_json
            .call(&mut self.store, ())
            .map_err(|e| format!("WASM trap in export_sols_json: {e}"))?;
        if ok == 0 {
            return Err(Self::read_last_error(&mut self.store, &self.exports));
        }
        let bytes = Self::read_last_out(&mut self.store, &self.exports)?;
        if bytes.is_empty() {
            return Ok(Vec::new());
        }
        serde_json::from_slice(&bytes).map_err(|e| format!("Invalid SOL JSON: {e}"))
    }

    pub fn import_sols(&mut self, sols: &[(String, Vec<u8>)]) -> Result<(), String> {
        let json = serde_json::to_vec(sols).map_err(|e| format!("SOL serialize error: {e}"))?;
        let ptr = Self::write_guest_buf(&mut self.store, &self.exports, &json)?;
        let ok = self
            .exports
            .import_sols_json
            .call(&mut self.store, (ptr, json.len() as u32))
            .map_err(|e| format!("WASM trap in import_sols_json: {e}"))?;
        Self::free_guest_buf(&mut self.store, &self.exports, ptr, json.len() as u32);
        if ok == 0 {
            return Err(Self::read_last_error(&mut self.store, &self.exports));
        }
        Ok(())
    }

    /// Resets the VM back to frame 0 (`T0` baseline) instantaneously without re-parsing the SWF.
    pub fn reset_to_t0(&mut self) -> Result<(), String> {
        self.restore_memory_image(&self.baseline_t0.clone(), true)
    }

    /// Advances one deterministic frame and returns the raw `RFD2` frame packet.
    pub fn step_frame(
        &mut self,
        inputs: &[ReplayInputEvent],
        render: bool,
    ) -> Result<Vec<u8>, String> {
        self.step_frame_ex(inputs, render, render)
    }

    /// Advances one deterministic frame with independent video and audio emission flags.
    ///
    /// When `render_video == false` and `render_audio == true`, skips vector rendering and
    /// `cacheAsBitmap` rasterization while still emitting exact 44.1 kHz stereo PCM audio.
    pub fn step_frame_ex(
        &mut self,
        inputs: &[ReplayInputEvent],
        render_video: bool,
        render_audio: bool,
    ) -> Result<Vec<u8>, String> {
        let rv = u32::from(render_video);
        let ra = u32::from(render_audio);
        let ok = if inputs.is_empty() && render_video == render_audio {
            self.exports
                .step_frame_empty
                .call(&mut self.store, rv)
                .map_err(|e| format!("WASM trap in step_frame_empty: {e}"))?
        } else if inputs.is_empty() {
            self.exports
                .step_frame_bin_ex
                .call(&mut self.store, (0, 0, rv, ra))
                .map_err(|e| format!("WASM trap in step_frame_bin_ex: {e}"))?
        } else {
            let batch = encode_input_batch(inputs);
            let ptr = Self::write_guest_buf(&mut self.store, &self.exports, &batch)?;
            let res = if render_video == render_audio {
                self.exports
                    .step_frame_bin
                    .call(&mut self.store, (ptr, batch.len() as u32, rv))
                    .map_err(|e| format!("WASM trap in step_frame_bin: {e}"))?
            } else {
                self.exports
                    .step_frame_bin_ex
                    .call(&mut self.store, (ptr, batch.len() as u32, rv, ra))
                    .map_err(|e| format!("WASM trap in step_frame_bin_ex: {e}"))?
            };
            Self::free_guest_buf(&mut self.store, &self.exports, ptr, batch.len() as u32);
            res
        };

        if ok == 0 {
            return Err(Self::read_last_error(&mut self.store, &self.exports));
        }

        let mem_len = self.exports.memory.data(&self.store).len();
        if mem_len > self.max_seen_mem_len {
            self.max_seen_mem_len = mem_len;
        }

        Self::read_last_out(&mut self.store, &self.exports)
    }

    /// Re-renders the current frame without stepping simulation time.
    pub fn render_current_frame(&mut self) -> Result<Vec<u8>, String> {
        let ok = self
            .exports
            .render_current_frame
            .call(&mut self.store, ())
            .map_err(|e| format!("WASM trap in render_current_frame: {e}"))?;
        if ok == 0 {
            return Err(Self::read_last_error(&mut self.store, &self.exports));
        }
        Self::read_last_out(&mut self.store, &self.exports)
    }

    /// Deterministically rasterizes the current frame on CPU (`SoftCanvas`) into `(w, h, rgba8)`.
    pub fn render_frame_rgba(&mut self) -> Result<(u32, u32, Vec<u8>), String> {
        let ok = self
            .exports
            .render_frame_rgba
            .call(&mut self.store, ())
            .map_err(|e| format!("WASM trap in render_frame_rgba: {e}"))?;
        if ok == 0 {
            return Err(Self::read_last_error(&mut self.store, &self.exports));
        }
        let out = Self::read_last_out(&mut self.store, &self.exports)?;
        if out.len() < 8 {
            return Err("render_frame_rgba output truncated".to_string());
        }
        let w = u32::from_le_bytes(out[0..4].try_into().unwrap());
        let h = u32::from_le_bytes(out[4..8].try_into().unwrap());
        Ok((w, h, out[8..].to_vec()))
    }

    /// Upper-bound save-state buffer size advertised to RetroArch (`retro_serialize_size`).
    ///
    /// With `RETRO_SERIALIZATION_QUIRK_CORE_VARIABLE_SIZE`, frontends still allocate a
    /// buffer of this size for save states, Rewind, and Rollback Netplay. We return a
    /// generous ceiling above current WASM linear memory so deltas always fit cleanly.
    pub fn serialize_size_bound(&self) -> usize {
        let cur = self.exports.memory.data(&self.store).len();
        let high_water = self.max_seen_mem_len.max(cur);
        // RetroArch's Rewind ring buffer queries `retro_serialize_size()` once at startup
        // and fixes its slot size for the entire session. Since `RLRS` encodes a 4 KB page
        // delta against T0, reserving `high_water + 16 MiB` (floor 32 MiB) accommodates
        // full-memory mutation plus 16 MiB of mid-game heap growth while keeping Rewind
        // XOR buffers ~35-45% smaller and faster than a 2x over-allocation.
        let grown_budget = high_water.saturating_add(16 * 1024 * 1024);
        let page_overhead = (grown_budget / 4096 + 16) * 8 + 4096;
        grown_budget.saturating_add(page_overhead).max(32 * 1024 * 1024)
    }

    /// Serializes the complete deterministic VM state into a compact `RLRS` v1 T0 page-delta
    /// envelope directly into `dst`. Returns the exact number of bytes written.
    ///
    /// When `fast_savestate` is `true` (e.g. RetroArch Rewind, Run-Ahead, or Rollback Netplay),
    /// skips full GC compaction (`prepare_for_snapshot`) to keep snapshotting sub-millisecond.
    /// Extracts `(frame_index, integrity_hash)` from an `RLRS` save-state header in O(1)
    /// for matching against the renderer's Run-Ahead CoW snapshot ring.
    pub fn peek_savestate_key(src: &[u8]) -> Option<(u32, u64)> {
        if src.len() < SAVESTATE_HEADER_LEN || src[0..4] != SAVESTATE_MAGIC || src[4] != SAVESTATE_VERSION {
            return None;
        }
        let frame_index = u32::from_le_bytes(src[16..20].try_into().ok()?);
        let state_hash = u64::from_le_bytes(src[24..32].try_into().ok()?);
        Some((frame_index, state_hash))
    }

    pub fn serialize_into(
        &mut self,
        dst: &mut [u8],
        input_snapshot: InputSnapshot,
        compress: bool,
        fast_savestate: bool,
    ) -> Result<usize, String> {
        let (written, _key) =
            self.serialize_into_with_key(dst, input_snapshot, compress, fast_savestate)?;
        Ok(written)
    }

    /// Serializes the VM state and returns `(bytes_written, (frame_index, state_hash))`.
    /// When `fast_savestate && !compress` (Run-Ahead / Rewind / Netplay), hashes only the
    /// compact dirty-page delta instead of the full WASM linear memory heap.
    pub fn serialize_into_with_key(
        &mut self,
        dst: &mut [u8],
        input_snapshot: InputSnapshot,
        compress: bool,
        fast_savestate: bool,
    ) -> Result<(usize, (u32, u64)), String> {
        if !fast_savestate {
            self.exports
                .prepare_for_snapshot
                .call(&mut self.store, ())
                .map_err(|e| format!("WASM trap in prepare_for_snapshot: {e}"))?;
        }

        let frame_index = self.frame_index();
        let mem = self.exports.memory.data(&self.store);
        let raw_mem_len = mem.len() as u32;

        let (raw_delta, _dirty_pages) = PageDeltaCodec::encode_raw(&self.baseline_t0, mem);
        let (flags, state_hash, payload) = if compress {
            let full_hash = xxhash64(mem, 0);
            (SAVESTATE_FLAG_GZIP, full_hash, gzip_compress(&raw_delta)?)
        } else if fast_savestate {
            let delta_hash = xxhash64(&raw_delta, 0);
            (SAVESTATE_FLAG_FAST_NO_HASH, delta_hash, raw_delta)
        } else {
            let full_hash = xxhash64(mem, 0);
            (0u8, full_hash, raw_delta)
        };

        let total_len = SAVESTATE_HEADER_LEN + payload.len();
        if total_len > dst.len() {
            return Err(format!(
                "Serialize buffer too small: need {total_len} bytes, got {}",
                dst.len()
            ));
        }

        dst[0..4].copy_from_slice(&SAVESTATE_MAGIC);
        dst[4] = SAVESTATE_VERSION;
        dst[5] = flags;
        dst[6] = 0;
        dst[7] = 0;
        dst[8..16].copy_from_slice(&self.swf_sha256_prefix.to_le_bytes());
        dst[16..20].copy_from_slice(&frame_index.to_le_bytes());
        dst[20..24].copy_from_slice(&raw_mem_len.to_le_bytes());
        dst[24..32].copy_from_slice(&state_hash.to_le_bytes());
        dst[32..36].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        dst[36..52].copy_from_slice(&input_snapshot.to_bytes());
        dst[SAVESTATE_HEADER_LEN..total_len].copy_from_slice(&payload);

        // Zero any stale trailing bytes left over from a prior larger state inside a
        // reused RetroArch Rewind buffer so XOR compression stays compact and deterministic.
        let clear_end = self.max_serialized_len.min(dst.len());
        if clear_end > total_len {
            dst[total_len..clear_end].fill(0);
        }
        self.max_serialized_len = self.max_serialized_len.max(total_len);

        Ok((total_len, (frame_index, state_hash)))
    }

    /// Restores the VM state from an `RLRS` v1 T0 page-delta buffer (tolerating trailing
    /// padding that RetroArch's Rewind / Netplay subsystems append up to `serialize_size`).
    pub fn unserialize(&mut self, src: &[u8]) -> Result<InputSnapshot, String> {
        self.unserialize_ex(src, true)
    }

    /// Restores the VM state from an `RLRS` v1 T0 page-delta buffer, optionally skipping
    /// `post_restore_sync()` when the host GPU renderer restored a matching CoW snapshot.
    pub fn unserialize_ex(
        &mut self,
        src: &[u8],
        call_post_restore_sync: bool,
    ) -> Result<InputSnapshot, String> {
        if src.len() < SAVESTATE_HEADER_LEN {
            return Err("Save state buffer truncated".to_string());
        }
        if src[0..4] != SAVESTATE_MAGIC {
            return Err("Invalid save state magic (expected RLRS)".to_string());
        }
        if src[4] != SAVESTATE_VERSION {
            return Err(format!("Unsupported save state version {}", src[4]));
        }
        let flags = src[5];
        let swf_prefix = u64::from_le_bytes(src[8..16].try_into().unwrap());
        if swf_prefix != self.swf_sha256_prefix {
            return Err("Save state belongs to a different SWF content file".to_string());
        }
        let _frame_index = u32::from_le_bytes(src[16..20].try_into().unwrap());
        let expected_mem_len = u32::from_le_bytes(src[20..24].try_into().unwrap()) as usize;
        let expected_hash = u64::from_le_bytes(src[24..32].try_into().unwrap());
        let payload_len = u32::from_le_bytes(src[32..36].try_into().unwrap()) as usize;

        if SAVESTATE_HEADER_LEN + payload_len > src.len() {
            return Err("Save state payload truncated".to_string());
        }
        let payload = &src[SAVESTATE_HEADER_LEN..SAVESTATE_HEADER_LEN + payload_len];
        let input_snap = InputSnapshot::from_bytes(&src[36..52]).unwrap_or_default();

        if (flags & SAVESTATE_FLAG_FAST_NO_HASH) != 0 && (flags & SAVESTATE_FLAG_GZIP) == 0 {
            let actual_delta_hash = xxhash64(payload, 0);
            if actual_delta_hash != expected_hash {
                return Err(format!(
                    "Fast save state integrity hash mismatch: expected {expected_hash:016x}, got {actual_delta_hash:016x}"
                ));
            }
            let target_len = PageDeltaCodec::validate_raw(payload)?;
            if target_len > expected_mem_len {
                return Err(format!(
                    "Restored memory length mismatch: expected <= {expected_mem_len}, got {target_len}"
                ));
            }
            self.resize_memory_to_exact(expected_mem_len)?;
            {
                let mem = self.exports.memory.data_mut(&mut self.store);
                PageDeltaCodec::decode_raw_into(&self.baseline_t0, payload, mem)?;
            }
            if call_post_restore_sync {
                self.exports
                    .post_restore_sync
                    .call(&mut self.store, ())
                    .map_err(|e| format!("WASM trap in post_restore_sync: {e}"))?;
            }
            return Ok(input_snap);
        }

        let mut restored = if (flags & SAVESTATE_FLAG_GZIP) != 0 {
            let raw = gzip_decompress(payload)?;
            PageDeltaCodec::decode_raw(&self.baseline_t0, &raw)?
        } else {
            PageDeltaCodec::decode_raw(&self.baseline_t0, payload)?
        };

        if restored.len() > expected_mem_len {
            return Err(format!(
                "Restored memory length mismatch: expected <= {expected_mem_len}, got {}",
                restored.len()
            ));
        }
        if restored.len() < expected_mem_len {
            restored.resize(expected_mem_len, 0);
        }
        let actual_hash = xxhash64(&restored, 0);
        if actual_hash != expected_hash {
            return Err(format!(
                "Save state integrity hash mismatch: expected {expected_hash:016x}, got {actual_hash:016x}"
            ));
        }

        self.restore_memory_image(&restored, call_post_restore_sync)?;
        Ok(input_snap)
    }

    fn resize_memory_to_exact(&mut self, target_len: usize) -> Result<(), String> {
        if !target_len.is_multiple_of(WASM_PAGE_BYTES) {
            return Err(format!("Target memory length {target_len} is not page-aligned"));
        }

        let current_len = self.exports.memory.data(&self.store).len();
        if target_len < current_len {
            // WASM linear memory cannot shrink in-place; cleanly re-instantiate the
            // already-JIT-compiled module (<0.5 ms) and grow to the exact target size.
            let (new_store, new_exports) = Self::instantiate(&self.runtime)?;
            self.store = new_store;
            self.exports = new_exports;
        }

        let cur_len = self.exports.memory.data(&self.store).len();
        if target_len > cur_len {
            let delta_pages = ((target_len - cur_len) / WASM_PAGE_BYTES) as u64;
            self.exports
                .memory
                .grow(&mut self.store, delta_pages)
                .map_err(|e| format!("Failed to grow WASM linear memory: {e}"))?;
        }

        let mem_len = self.exports.memory.data(&self.store).len();
        if mem_len != target_len {
            return Err(format!(
                "WASM linear memory size mismatch after resize: expected {target_len}, got {mem_len}"
            ));
        }
        Ok(())
    }

    fn restore_memory_image(
        &mut self,
        image: &[u8],
        call_post_restore_sync: bool,
    ) -> Result<(), String> {
        let target_len = image.len();
        self.resize_memory_to_exact(target_len)?;
        let mem = self.exports.memory.data_mut(&mut self.store);
        mem.copy_from_slice(image);

        if call_post_restore_sync {
            // Tell the restored VM to mark all shapes/bitmaps dirty so host GPU re-uploads them.
            self.exports
                .post_restore_sync
                .call(&mut self.store, ())
                .map_err(|e| format!("WASM trap in post_restore_sync: {e}"))?;
        }

        Ok(())
    }

    pub fn destroy(&mut self) {
        let _ = self.exports.destroy.call(&mut self.store, ());
    }
}
