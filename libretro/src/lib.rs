#![allow(clippy::missing_safety_doc)]

//! Deterministic Ruffle Flash Player Libretro Core (`ruffle_det_libretro`).
//!
//! Architecture:
//! - Runs `ruffle_det_vm.wasm` (zero-JS-import C-ABI build) inside an embedded
//!   `wasmtime` Cranelift JIT sandbox (`wasm_host.rs`), ensuring 100% cross-CPU
//!   determinism and instant T0 4 KB dirty-page delta save states for RetroArch
//!   Save States, Rewind, Run-Ahead, and Rollback Netplay.
//! - Decodes compact binary `RFD2` frame packets (`rfd2.rs`) and submits them to
//!   `ruffle_render_wgpu::WgpuRenderBackend` directly over RetroArch's hardware
//!   Vulkan or OpenGL Core / GLES3 context (`renderer.rs`), with automatic
//!   deterministic `SoftCanvas` (`XRGB8888`) CPU fallback for software/headless frontends.
//! - Supports full physical Keyboard, relative Mouse, absolute Pointer/Touchscreen,
//!   and 2-Player RetroPad Gamepad mappings with analog virtual cursor (`input.rs`).
//! - Loads `.swf`, `.zip` multi-asset bundles, and `.ruffle` JSON manifests with
//!   persistent `.sol` Flash saves in RetroArch's save directory (`content.rs`).

pub mod content;
pub mod ffi;
pub mod input;
pub mod options;
pub mod renderer;
pub mod rfd2;
pub mod wasm_host;

use crate::content::{load_content, save_persisted_sols};
use crate::ffi::{
    RETRO_API_VERSION, RETRO_AV_ENABLE_AUDIO, RETRO_AV_ENABLE_FAST_SAVESTATES,
    RETRO_AV_ENABLE_VIDEO,
    RETRO_ENVIRONMENT_GET_AUDIO_VIDEO_ENABLE, RETRO_ENVIRONMENT_GET_HW_RENDER_INTERFACE,
    RETRO_ENVIRONMENT_GET_LOG_INTERFACE, RETRO_ENVIRONMENT_GET_SAVE_DIRECTORY,
    RETRO_ENVIRONMENT_GET_SYSTEM_DIRECTORY, RETRO_ENVIRONMENT_GET_VARIABLE_UPDATE,
    RETRO_ENVIRONMENT_SET_CONTROLLER_INFO, RETRO_ENVIRONMENT_SET_GEOMETRY,
    RETRO_ENVIRONMENT_SET_HW_RENDER,
    RETRO_ENVIRONMENT_SET_HW_RENDER_CONTEXT_NEGOTIATION_INTERFACE,
    RETRO_ENVIRONMENT_SET_INPUT_DESCRIPTORS, RETRO_ENVIRONMENT_SET_KEYBOARD_CALLBACK,
    RETRO_ENVIRONMENT_SET_PIXEL_FORMAT, RETRO_ENVIRONMENT_SET_SERIALIZATION_QUIRKS,
    RETRO_HW_CONTEXT_NONE,
    RETRO_HW_CONTEXT_VULKAN, RETRO_HW_FRAME_BUFFER_VALID, RETRO_LOG_ERROR, RETRO_LOG_INFO,
    RETRO_LOG_WARN, RETRO_MEMORY_SAVE_RAM, RETRO_PIXEL_FORMAT_XRGB8888, RETRO_REGION_NTSC,
    RETRO_SERIALIZATION_QUIRK_CORE_VARIABLE_SIZE, RETRO_SERIALIZATION_QUIRK_FRONT_VARIABLE_SIZE,
    RetroAudioSampleBatchT, RetroAudioSampleT, RetroEnvironmentT, RetroGameGeometry, RetroGameInfo,
    RetroHwRenderCallback, RetroHwRenderInterfaceVulkan, RetroInputPollT, RetroInputStateT,
    RetroKeyboardCallback, RetroLogCallback, RetroSystemAvInfo, RetroSystemInfo, RetroSystemTiming,
    RetroVideoRefreshT,
};
use crate::input::{InputManager, controller_info_ptr, input_descriptors_ptr};
use crate::options::{CoreOptions, RendererPreference, read_core_options, register_core_options};
use crate::renderer::{
    ActiveRenderer, SoftwareFramebuffer, VULKAN_NEGOTIATION_V2, create_vulkan_renderer,
};
use crate::rfd2::decode_rfd2_packet;
use crate::wasm_host::WasmVmHost;
use ruffle_det_vm::backends::AUDIO_SAMPLE_RATE;
use ruffle_det_vm::format::xxhash64;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::ptr;
use std::sync::{Mutex, OnceLock};

const SAVE_RAM_CAPACITY: usize = 1024 * 1024;
const SAVE_RAM_MAGIC: [u8; 4] = *b"RSOL";

#[derive(Default)]
struct Callbacks {
    env: RetroEnvironmentT,
    video: RetroVideoRefreshT,
    audio_sample: RetroAudioSampleT,
    audio_batch: RetroAudioSampleBatchT,
    input_poll: RetroInputPollT,
    input_state: RetroInputStateT,
    log: Option<unsafe extern "C" fn(level: c_uint, fmt: *const c_char, ...)>,
}

struct CoreState {
    callbacks: Callbacks,
    options: CoreOptions,
    vm: Option<WasmVmHost>,
    input: InputManager,
    renderer: ActiveRenderer,
    hw_callback: Option<RetroHwRenderCallback>,
    hw_context_type: c_uint,
    save_file_path: Option<PathBuf>,
    save_ram_buf: Vec<u8>,
    last_sol_digest: u64,
    last_save_ram_hash: u64,
    last_save_ram_len: usize,
    silent_audio_accum: f64,
    last_geometry: (u32, u32),
}

pub(crate) fn compute_silent_frame_count(fps: f64, accum: &mut f64) -> usize {
    let safe_fps = if fps.is_finite() && fps > 0.0 { fps } else { 60.0 };
    let exact = 44_100.0 / safe_fps + *accum;
    let frames = (exact.floor() as usize).clamp(1, 44_100);
    *accum = (exact - frames as f64).clamp(0.0, 1.0);
    frames
}

fn save_ram_active_signature(buf: &[u8]) -> (usize, u64) {
    if buf.len() < 8 || buf[0..4] != SAVE_RAM_MAGIC {
        return (0, 0);
    }
    let len = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
    if len == 0 || 8 + len > buf.len() {
        return (0, 0);
    }
    let total = 8 + len;
    (total, xxhash64(&buf[0..total], 0))
}

// Safety: Libretro core calls are serialized by the global Mutex and run on the frontend thread.
unsafe impl Send for CoreState {}

impl Default for CoreState {
    fn default() -> Self {
        Self {
            callbacks: Callbacks::default(),
            options: CoreOptions::default(),
            vm: None,
            input: InputManager::new(550, 400),
            renderer: ActiveRenderer::Software(SoftwareFramebuffer::default()),
            hw_callback: None,
            hw_context_type: RETRO_HW_CONTEXT_NONE,
            save_file_path: None,
            save_ram_buf: vec![0u8; SAVE_RAM_CAPACITY],
            last_sol_digest: 0,
            last_save_ram_hash: 0,
            last_save_ram_len: 0,
            silent_audio_accum: 0.0,
            last_geometry: (550, 400),
        }
    }
}

static CORE: OnceLock<Mutex<CoreState>> = OnceLock::new();

fn core_mutex() -> &'static Mutex<CoreState> {
    CORE.get_or_init(|| Mutex::new(CoreState::default()))
}

impl CoreState {
    fn log_msg(&self, level: c_uint, msg: &str) {
        if let Some(log_fn) = self.callbacks.log
            && let Ok(cmsg) = CString::new(format!("[Ruffle-Det] {msg}\n"))
        {
            unsafe {
                log_fn(level, c"%s".as_ptr(), cmsg.as_ptr());
            }
        }
    }

    fn get_dir(&self, env_cmd: c_uint) -> Option<PathBuf> {
        let env = self.callbacks.env?;
        let mut dir_ptr: *const c_char = ptr::null();
        let ok = unsafe { env(env_cmd, (&raw mut dir_ptr).cast::<c_void>()) };
        if !ok || dir_ptr.is_null() {
            return None;
        }
        let s = unsafe { CStr::from_ptr(dir_ptr) }.to_str().ok()?;
        if s.is_empty() {
            None
        } else {
            Some(PathBuf::from(s))
        }
    }

    fn audio_video_enable_mask(&self) -> c_int {
        let Some(env) = self.callbacks.env else {
            return RETRO_AV_ENABLE_VIDEO | RETRO_AV_ENABLE_AUDIO;
        };
        let mut mask: c_int = RETRO_AV_ENABLE_VIDEO | RETRO_AV_ENABLE_AUDIO;
        let ok = unsafe {
            env(
                RETRO_ENVIRONMENT_GET_AUDIO_VIDEO_ENABLE,
                (&raw mut mask).cast::<c_void>(),
            )
        };
        if ok {
            mask
        } else {
            RETRO_AV_ENABLE_VIDEO | RETRO_AV_ENABLE_AUDIO
        }
    }

    fn negotiate_hardware_renderer(&mut self) {
        self.hw_callback = None;
        self.hw_context_type = RETRO_HW_CONTEXT_NONE;
        if self.options.renderer == RendererPreference::Software {
            return;
        }
        let Some(env) = self.callbacks.env else {
            return;
        };

        let try_vulkan = matches!(
            self.options.renderer,
            RendererPreference::Auto | RendererPreference::Vulkan
        );
        let try_gl = matches!(
            self.options.renderer,
            RendererPreference::Auto | RendererPreference::OpenGl
        );

        if try_vulkan {
            let mut hw = RetroHwRenderCallback {
                context_type: RETRO_HW_CONTEXT_VULKAN,
                context_reset: Some(hw_context_reset),
                get_current_framebuffer: None,
                get_proc_address: None,
                depth: false,
                stencil: false,
                bottom_left_origin: false,
                version_major: 1,
                version_minor: 1,
                cache_context: false,
                context_destroy: Some(hw_context_destroy),
                debug_context: false,
            };
            if unsafe { env(RETRO_ENVIRONMENT_SET_HW_RENDER, (&raw mut hw).cast::<c_void>()) } {
                let _ = unsafe {
                    env(
                        RETRO_ENVIRONMENT_SET_HW_RENDER_CONTEXT_NEGOTIATION_INTERFACE,
                        (&raw const VULKAN_NEGOTIATION_V2).cast_mut().cast::<c_void>(),
                    )
                };
                self.hw_callback = Some(hw);
                self.hw_context_type = RETRO_HW_CONTEXT_VULKAN;
                self.log_msg(RETRO_LOG_INFO, "Negotiated Hardware Vulkan context with frontend");
                return;
            }
        }

        #[cfg(not(target_os = "macos"))]
        if try_gl {
            for (ctx_type, maj, min, label) in [
                (crate::ffi::RETRO_HW_CONTEXT_OPENGL_CORE, 3, 3, "OpenGL Core 3.3"),
                (crate::ffi::RETRO_HW_CONTEXT_OPENGLES3, 3, 0, "OpenGL ES 3.0"),
            ] {
                let mut hw = RetroHwRenderCallback {
                    context_type: ctx_type,
                    context_reset: Some(hw_context_reset),
                    get_current_framebuffer: None,
                    get_proc_address: None,
                    depth: false,
                    stencil: false,
                    bottom_left_origin: true,
                    version_major: maj,
                    version_minor: min,
                    cache_context: false,
                    context_destroy: Some(hw_context_destroy),
                    debug_context: false,
                };
                if unsafe { env(RETRO_ENVIRONMENT_SET_HW_RENDER, (&raw mut hw).cast::<c_void>()) } {
                    self.hw_callback = Some(hw);
                    self.hw_context_type = ctx_type;
                    self.log_msg(
                        RETRO_LOG_INFO,
                        &format!("Negotiated Hardware {label} context with frontend"),
                    );
                    return;
                }
            }
        }

        #[cfg(target_os = "macos")]
        let _ = try_gl;

        self.log_msg(
            RETRO_LOG_INFO,
            "Hardware context unavailable; using deterministic Software CPU (SoftCanvas) renderer",
        );
    }

    fn init_hw_context_after_reset(&mut self) {
        let (w, h) = self
            .vm
            .as_ref()
            .map_or((550, 400), |vm| (vm.stage_width(), vm.stage_height()));
        let scale = self.options.internal_scale;
        let quality = self.options.quality;

        if self.hw_context_type == RETRO_HW_CONTEXT_VULKAN
            && let Some(env) = self.callbacks.env
        {
            let mut iface_ptr: *const RetroHwRenderInterfaceVulkan = ptr::null();
            let ok = unsafe {
                env(
                    RETRO_ENVIRONMENT_GET_HW_RENDER_INTERFACE,
                    (&raw mut iface_ptr).cast::<c_void>(),
                )
            };
            if ok && !iface_ptr.is_null() {
                match unsafe { create_vulkan_renderer(iface_ptr, w, h, scale, quality) } {
                    Ok(vk_renderer) => {
                        self.last_geometry = vk_renderer.output_size();
                        self.renderer = ActiveRenderer::Vulkan(Box::new(vk_renderer));
                        self.log_msg(
                            RETRO_LOG_INFO,
                            "Initialized wgpu Vulkan hardware renderer successfully",
                        );
                        return;
                    }
                    Err(e) => {
                        self.log_msg(
                            RETRO_LOG_WARN,
                            &format!("Vulkan wgpu init failed ({e}); falling back to SoftCanvas CPU"),
                        );
                    }
                }
            }
        }

        #[cfg(not(target_os = "macos"))]
        if matches!(
            self.hw_context_type,
            crate::ffi::RETRO_HW_CONTEXT_OPENGL_CORE | crate::ffi::RETRO_HW_CONTEXT_OPENGLES3
        ) && let Some(hw) = self.hw_callback
        {
            match unsafe {
                crate::renderer::create_gl_renderer(
                    hw.get_proc_address,
                    hw.get_current_framebuffer,
                    w,
                    h,
                    scale,
                    quality,
                )
            } {
                Ok(gl_renderer) => {
                    self.last_geometry = gl_renderer.output_size();
                    self.renderer = ActiveRenderer::OpenGl(Box::new(gl_renderer));
                    self.log_msg(
                        RETRO_LOG_INFO,
                        "Initialized wgpu OpenGL hardware renderer successfully",
                    );
                    return;
                }
                Err(e) => {
                    self.log_msg(
                        RETRO_LOG_WARN,
                        &format!("OpenGL wgpu init failed ({e}); falling back to SoftCanvas CPU"),
                    );
                }
            }
        }

        self.renderer = ActiveRenderer::Software(SoftwareFramebuffer::default());
    }

    fn sync_sols_to_save_ram_and_disk(&mut self, write_disk: bool) {
        let Some(vm) = self.vm.as_mut() else { return };
        vm.flush_shared_objects();
        let Ok(sols) = vm.export_sols() else { return };
        self.last_sol_digest = vm.sol_digest();

        // Encode into RETRO_MEMORY_SAVE_RAM shadow buffer ([RSOL][len:u32][json...])
        match serde_json::to_vec(&sols) {
            Ok(json) if 8 + json.len() <= self.save_ram_buf.len() => {
                let new_total = 8 + json.len();
                self.save_ram_buf[0..4].copy_from_slice(&SAVE_RAM_MAGIC);
                self.save_ram_buf[4..8].copy_from_slice(&(json.len() as u32).to_le_bytes());
                self.save_ram_buf[8..new_total].copy_from_slice(&json);
                if self.last_save_ram_len > new_total {
                    self.save_ram_buf[new_total..self.last_save_ram_len].fill(0);
                }
                self.last_save_ram_len = new_total;
                self.last_save_ram_hash = xxhash64(&self.save_ram_buf[0..new_total], 0);
            }
            Ok(json) => {
                self.log_msg(
                    RETRO_LOG_WARN,
                    &format!(
                        "SharedObject data ({} bytes) exceeds RETRO_MEMORY_SAVE_RAM capacity ({} bytes); persisted to disk .sols.json only",
                        8 + json.len(),
                        self.save_ram_buf.len()
                    ),
                );
            }
            Err(_) => {}
        }

        if write_disk
            && let Err(e) = save_persisted_sols(self.save_file_path.as_deref(), &sols)
        {
            self.log_msg(RETRO_LOG_WARN, &format!("Failed saving .sol files: {e}"));
        }
    }

    fn maybe_import_save_ram(&mut self) {
        if self.save_ram_buf.len() < 8 || self.save_ram_buf[0..4] != SAVE_RAM_MAGIC {
            return;
        }
        let len = u32::from_le_bytes(self.save_ram_buf[4..8].try_into().unwrap()) as usize;
        if len == 0 || 8 + len > self.save_ram_buf.len() {
            return;
        }
        let total = 8 + len;
        let cur_hash = xxhash64(&self.save_ram_buf[0..total], 0);
        if cur_hash == self.last_save_ram_hash && total == self.last_save_ram_len {
            return;
        }
        self.last_save_ram_hash = cur_hash;
        self.last_save_ram_len = total;
        if let Ok(sols) =
            serde_json::from_slice::<Vec<(String, Vec<u8>)>>(&self.save_ram_buf[8..total])
            && !sols.is_empty()
            && let Some(vm) = self.vm.as_mut()
            && vm.import_sols(&sols).is_ok()
        {
            self.last_sol_digest = vm.sol_digest();
        }
    }

    fn refresh_options_if_updated(&mut self) {
        let Some(env) = self.callbacks.env else { return };
        let mut updated = false;
        let ok = unsafe {
            env(
                RETRO_ENVIRONMENT_GET_VARIABLE_UPDATE,
                (&raw mut updated).cast::<c_void>(),
            )
        };
        if !ok || !updated {
            return;
        }
        self.options = unsafe { read_core_options(self.callbacks.env) };
        self.renderer
            .set_quality_and_scale(self.options.quality, self.options.internal_scale);
        if let Some(vm) = self.vm.as_mut() {
            vm.set_max_timeout_checks(self.options.max_timeout_checks);
        }
    }
}

// ---------------------------------------------------------------------------
// Internal callbacks handed to RetroArch
// ---------------------------------------------------------------------------

unsafe extern "C" fn hw_context_reset() {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Ok(mut state) = core_mutex().lock() {
            state.init_hw_context_after_reset();
            if let Some(vm) = state.vm.as_mut() {
                // Mark every live shape and bitmap dirty so the fresh GPU renderer
                // uploads them all on the very next rendered frame (do NOT drain them!).
                let _ = vm.post_restore_sync();
            }
        }
    }));
}

unsafe extern "C" fn hw_context_destroy() {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Ok(mut state) = core_mutex().lock() {
            state.renderer = ActiveRenderer::Software(SoftwareFramebuffer::default());
        }
    }));
}

unsafe extern "C" fn keyboard_event_cb(
    down: bool,
    keycode: c_uint,
    character: u32,
    key_modifiers: u16,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Ok(mut state) = core_mutex().lock() {
            state
                .input
                .push_keyboard_event(down, keycode, character, key_modifiers);
        }
    }));
}

// ---------------------------------------------------------------------------
// Exported Libretro C-ABI entry points
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn retro_api_version() -> c_uint {
    RETRO_API_VERSION
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn retro_get_system_info(info: *mut RetroSystemInfo) {
    if info.is_null() {
        return;
    }
    unsafe {
        (*info).library_name = c"Ruffle Deterministic".as_ptr();
        (*info).library_version = c"0.8.0".as_ptr();
        (*info).valid_extensions = c"swf|zip|ruffle".as_ptr();
        (*info).need_fullpath = true;
        (*info).block_extract = true;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn retro_get_system_av_info(info: *mut RetroSystemAvInfo) {
    if info.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let state = core_mutex().lock().unwrap();
        let (w, h, fps) = match state.vm.as_ref() {
            Some(vm) => (vm.stage_width(), vm.stage_height(), vm.effective_fps()),
            None => (550, 400, 60.0),
        };
        let scale = if state.renderer.is_hardware()
            || state.hw_context_type != RETRO_HW_CONTEXT_NONE
        {
            state.options.internal_scale.clamp(1, 4)
        } else {
            1
        };
        let out_w = w.saturating_mul(scale).clamp(1, 4096);
        let out_h = h.saturating_mul(scale).clamp(1, 4096);
        let aspect = (w as f32) / (h.max(1) as f32);
        unsafe {
            (*info) = RetroSystemAvInfo {
                geometry: RetroGameGeometry {
                    base_width: out_w,
                    base_height: out_h,
                    max_width: (w.saturating_mul(4)).min(4096).max(out_w),
                    max_height: (h.saturating_mul(4)).min(4096).max(out_h),
                    aspect_ratio: aspect,
                },
                timing: RetroSystemTiming {
                    fps: if fps.is_finite() && fps > 0.0 {
                        fps
                    } else {
                        60.0
                    },
                    sample_rate: f64::from(AUDIO_SAMPLE_RATE),
                },
            };
        }
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn retro_set_environment(cb: RetroEnvironmentT) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let mut state = core_mutex().lock().unwrap();
        state.callbacks.env = cb;

        if let Some(env) = cb {
            let mut log_cb = RetroLogCallback { log: None };
            if unsafe {
                env(
                    RETRO_ENVIRONMENT_GET_LOG_INTERFACE,
                    (&raw mut log_cb).cast::<c_void>(),
                )
            } {
                state.callbacks.log = log_cb.log;
            }

            unsafe { register_core_options(cb) };

            let _ = unsafe { env(RETRO_ENVIRONMENT_SET_CONTROLLER_INFO, controller_info_ptr()) };

            let mut quirks: u64 = RETRO_SERIALIZATION_QUIRK_CORE_VARIABLE_SIZE
                | RETRO_SERIALIZATION_QUIRK_FRONT_VARIABLE_SIZE;
            let _ = unsafe {
                env(
                    RETRO_ENVIRONMENT_SET_SERIALIZATION_QUIRKS,
                    (&raw mut quirks).cast::<c_void>(),
                )
            };
        }
    }));
}

#[unsafe(no_mangle)]
pub extern "C" fn retro_set_video_refresh(cb: RetroVideoRefreshT) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Ok(mut state) = core_mutex().lock() {
            state.callbacks.video = cb;
        }
    }));
}

#[unsafe(no_mangle)]
pub extern "C" fn retro_set_audio_sample(cb: RetroAudioSampleT) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Ok(mut state) = core_mutex().lock() {
            state.callbacks.audio_sample = cb;
        }
    }));
}

#[unsafe(no_mangle)]
pub extern "C" fn retro_set_audio_sample_batch(cb: RetroAudioSampleBatchT) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Ok(mut state) = core_mutex().lock() {
            state.callbacks.audio_batch = cb;
        }
    }));
}

#[unsafe(no_mangle)]
pub extern "C" fn retro_set_input_poll(cb: RetroInputPollT) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Ok(mut state) = core_mutex().lock() {
            state.callbacks.input_poll = cb;
        }
    }));
}

#[unsafe(no_mangle)]
pub extern "C" fn retro_set_input_state(cb: RetroInputStateT) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Ok(mut state) = core_mutex().lock() {
            state.callbacks.input_state = cb;
        }
    }));
}

#[unsafe(no_mangle)]
pub extern "C" fn retro_set_controller_port_device(port: c_uint, device: c_uint) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Ok(mut state) = core_mutex().lock() {
            state.input.set_controller_port_device(port, device);
        }
    }));
}

#[unsafe(no_mangle)]
pub extern "C" fn retro_init() {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let mut state = core_mutex().lock().unwrap();
        state.options = unsafe { read_core_options(state.callbacks.env) };
        state.save_ram_buf.fill(0);
        state.last_save_ram_len = 0;
        state.last_save_ram_hash = 0;
        state.silent_audio_accum = 0.0;
        state.last_sol_digest = 0;
    }));
}

#[unsafe(no_mangle)]
pub extern "C" fn retro_deinit() {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let mut state = core_mutex().lock().unwrap();
        if let Some(mut vm) = state.vm.take() {
            vm.destroy();
        }
        state.renderer = ActiveRenderer::Software(SoftwareFramebuffer::default());
        state.hw_callback = None;
        state.hw_context_type = RETRO_HW_CONTEXT_NONE;
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn retro_load_game(game: *const RetroGameInfo) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if game.is_null() {
            return false;
        }
        let mut state = core_mutex().lock().unwrap();
        state.options = unsafe { read_core_options(state.callbacks.env) };

        if let Some(env) = state.callbacks.env {
            let mut fmt = RETRO_PIXEL_FORMAT_XRGB8888;
            let _ = unsafe {
                env(
                    RETRO_ENVIRONMENT_SET_PIXEL_FORMAT,
                    (&raw mut fmt).cast::<c_void>(),
                )
            };

            let mut kb = RetroKeyboardCallback {
                callback: Some(keyboard_event_cb),
            };
            let _ = unsafe {
                env(
                    RETRO_ENVIRONMENT_SET_KEYBOARD_CALLBACK,
                    (&raw mut kb).cast::<c_void>(),
                )
            };

            let _ = unsafe { env(RETRO_ENVIRONMENT_SET_INPUT_DESCRIPTORS, input_descriptors_ptr()) };
        }

        let game_ref = unsafe { &*game };
        let path_opt = if !game_ref.path.is_null() {
            unsafe { CStr::from_ptr(game_ref.path) }
                .to_str()
                .ok()
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        } else {
            None
        };
        let data_opt = if !game_ref.data.is_null() && game_ref.size > 0 {
            Some(unsafe { std::slice::from_raw_parts(game_ref.data.cast::<u8>(), game_ref.size) })
        } else {
            None
        };

        let save_dir = state.get_dir(RETRO_ENVIRONMENT_GET_SAVE_DIRECTORY);
        let system_dir = state.get_dir(RETRO_ENVIRONMENT_GET_SYSTEM_DIRECTORY);

        let loaded = match load_content(
            data_opt,
            path_opt.as_deref(),
            &state.options,
            save_dir.as_deref(),
        ) {
            Ok(c) => c,
            Err(e) => {
                state.log_msg(RETRO_LOG_ERROR, &format!("Failed to load content: {e}"));
                return false;
            }
        };

        let vm = match WasmVmHost::boot(&loaded.boot_config, system_dir.as_deref()) {
            Ok(v) => v,
            Err(e) => {
                state.log_msg(RETRO_LOG_ERROR, &format!("Failed to boot deterministic VM: {e}"));
                return false;
            }
        };

        let w = vm.stage_width();
        let h = vm.stage_height();
        state.save_file_path = loaded.save_file_path;
        state.last_sol_digest = 0;
        state.last_geometry = (w, h);
        state.save_ram_buf.fill(0);
        state.last_save_ram_len = 0;
        state.last_save_ram_hash = 0;
        state.silent_audio_accum = 0.0;
        state.input = InputManager::new(w, h);
        state.vm = Some(vm);
        state.renderer = ActiveRenderer::Software(SoftwareFramebuffer::default());

        // Negotiate hardware Vulkan / OpenGL context if requested & supported by frontend.
        state.negotiate_hardware_renderer();

        // Populate initial RETRO_MEMORY_SAVE_RAM buffer from loaded .sol saves.
        state.sync_sols_to_save_ram_and_disk(false);

        state.log_msg(
            RETRO_LOG_INFO,
            &format!("Loaded Flash movie ({w}x{h} @ {:.2} FPS)", state.vm.as_ref().unwrap().effective_fps()),
        );
        true
    }))
    .unwrap_or(false)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn retro_load_game_special(
    _game_type: c_uint,
    _info: *const RetroGameInfo,
    _num_info: usize,
) -> bool {
    false
}

#[unsafe(no_mangle)]
pub extern "C" fn retro_unload_game() {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let mut state = core_mutex().lock().unwrap();
        state.sync_sols_to_save_ram_and_disk(true);
        if let Some(mut vm) = state.vm.take() {
            vm.destroy();
        }
        state.renderer = ActiveRenderer::Software(SoftwareFramebuffer::default());
        state.save_file_path = None;
    }));
}

#[unsafe(no_mangle)]
pub extern "C" fn retro_reset() {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let mut state = core_mutex().lock().unwrap();
        if let Some(vm) = state.vm.as_mut() {
            let w = vm.stage_width();
            let h = vm.stage_height();
            if let Err(e) = vm.reset_to_t0() {
                state.log_msg(RETRO_LOG_ERROR, &format!("retro_reset failed: {e}"));
                return;
            }
            state.renderer.clear_resources();
            state.silent_audio_accum = 0.0;
            state.input.reset(w, h);
            state.last_sol_digest = state.vm.as_mut().map_or(0, WasmVmHost::sol_digest);
        }
    }));
}

#[unsafe(no_mangle)]
pub extern "C" fn retro_run() {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let mut state = core_mutex().lock().unwrap();
        let av_mask = state.audio_video_enable_mask();
        let video_enabled = (av_mask & RETRO_AV_ENABLE_VIDEO) != 0;
        let audio_enabled = (av_mask & RETRO_AV_ENABLE_AUDIO) != 0;
        state.refresh_options_if_updated();
        if video_enabled {
            state.maybe_import_save_ram();
        }

        if let Some(poll_cb) = state.callbacks.input_poll {
            unsafe { poll_cb() };
        }

        let Some(vm) = state.vm.as_ref() else {
            return;
        };
        let stage_w = vm.stage_width();
        let stage_h = vm.stage_height();
        let input_state_cb = state.callbacks.input_state;
        let opts = state.options;
        let events = unsafe { state.input.poll_frame(input_state_cb, &opts, stage_w, stage_h) };
        let is_hw = state.renderer.is_hardware();

        // Advance simulation by one deterministic frame.
        // Skip vector rendering & `cacheAsBitmap` rasterization when Run-Ahead disables video,
        // while still emitting exact 44.1 kHz stereo PCM audio whenever `audio_enabled` is true!
        let packet_bytes = match state
            .vm
            .as_mut()
            .unwrap()
            .step_frame_ex(&events, video_enabled, audio_enabled)
        {
            Ok(pkt) => pkt,
            Err(e) => {
                state.log_msg(RETRO_LOG_ERROR, &format!("VM step_frame error: {e}"));
                return;
            }
        };

        let rfd2 = if !packet_bytes.is_empty() {
            let decode_video = video_enabled && is_hw;
            match decode_rfd2_packet(&packet_bytes, decode_video) {
                Ok(f) => Some(f),
                Err(e) => {
                    state.log_msg(RETRO_LOG_ERROR, &format!("RFD2 decode error: {e}"));
                    return;
                }
            }
        } else {
            None
        };

        // 1. Submit deterministic 44.1 kHz stereo PCM audio (synthesizing a zero buffer
        // when det-vm omitted all-zero PCM from the RFD2 packet so RetroArch audio pacing stays locked).
        if audio_enabled && let Some(ref frame) = rfd2 {
            let silent_buf: Vec<i16>;
            let pcm_slice: &[i16] = if !frame.pcm_stereo_i16.is_empty() {
                state.silent_audio_accum = 0.0;
                &frame.pcm_stereo_i16
            } else {
                let fps = state
                    .vm
                    .as_ref()
                    .map(|v| v.effective_fps())
                    .filter(|f| f.is_finite() && *f > 0.0)
                    .unwrap_or(60.0);
                let silent_frames =
                    compute_silent_frame_count(fps, &mut state.silent_audio_accum);
                silent_buf = vec![0i16; silent_frames * 2];
                &silent_buf
            };
            let frames = pcm_slice.len() / 2;
            if let Some(batch_cb) = state.callbacks.audio_batch {
                unsafe {
                    batch_cb(pcm_slice.as_ptr(), frames);
                }
            } else if let Some(sample_cb) = state.callbacks.audio_sample {
                for pair in pcm_slice.as_chunks::<2>().0 {
                    unsafe { sample_cb(pair[0], pair[1]) };
                }
            }
        }

        // 2. Render & present video (skipped cleanly on Run-Ahead/rollback fast frames!)
        let cursor = state.input.virtual_cursor_pos(state.options.virtual_cursor);
        if video_enabled {
            let video_cb = state.callbacks.video;
            let env_cb = state.callbacks.env;
            let CoreState {
                renderer,
                vm,
                last_geometry,
                ..
            } = &mut *state;
            match renderer {
                ActiveRenderer::Vulkan(vk_r) => {
                    let Some(ref frame) = rfd2 else {
                        if let Some(vcb) = video_cb {
                            unsafe { vcb(ptr::null(), 0, 0, 0) };
                        }
                        return;
                    };
                    let (out_w, out_h) = vk_r.render_rfd2(frame, cursor);
                    if *last_geometry != (out_w, out_h) {
                        *last_geometry = (out_w, out_h);
                        if let Some(env) = env_cb {
                            let mut geom = RetroGameGeometry {
                                base_width: out_w,
                                base_height: out_h,
                                max_width: out_w.max(stage_w * 4).min(4096),
                                max_height: out_h.max(stage_h * 4).min(4096),
                                aspect_ratio: (stage_w as f32) / (stage_h.max(1) as f32),
                            };
                            let _ = unsafe {
                                env(RETRO_ENVIRONMENT_SET_GEOMETRY, (&raw mut geom).cast::<c_void>())
                            };
                        }
                    }
                    if let Some(vcb) = video_cb {
                        unsafe { vcb(RETRO_HW_FRAME_BUFFER_VALID, out_w, out_h, 0) };
                    }
                }
                #[cfg(not(target_os = "macos"))]
                ActiveRenderer::OpenGl(gl_r) => {
                    let Some(ref frame) = rfd2 else {
                        if let Some(vcb) = video_cb {
                            unsafe { vcb(ptr::null(), 0, 0, 0) };
                        }
                        return;
                    };
                    let (out_w, out_h) = gl_r.render_rfd2(frame, cursor);
                    if *last_geometry != (out_w, out_h) {
                        *last_geometry = (out_w, out_h);
                        if let Some(env) = env_cb {
                            let mut geom = RetroGameGeometry {
                                base_width: out_w,
                                base_height: out_h,
                                max_width: out_w.max(stage_w * 4).min(4096),
                                max_height: out_h.max(stage_h * 4).min(4096),
                                aspect_ratio: (stage_w as f32) / (stage_h.max(1) as f32),
                            };
                            let _ = unsafe {
                                env(RETRO_ENVIRONMENT_SET_GEOMETRY, (&raw mut geom).cast::<c_void>())
                            };
                        }
                    }
                    if let Some(vcb) = video_cb {
                        unsafe { vcb(RETRO_HW_FRAME_BUFFER_VALID, out_w, out_h, 0) };
                    }
                }
                ActiveRenderer::Software(sw_fb) => {
                    if let Ok((rw, rh, rgba)) = vm.as_mut().unwrap().render_frame_rgba() {
                        let (pixels, w, h, pitch) = sw_fb.update_from_rgba(rw, rh, &rgba, cursor);
                        if *last_geometry != (w, h) {
                            *last_geometry = (w, h);
                            if let Some(env) = env_cb {
                                let mut geom = RetroGameGeometry {
                                    base_width: w,
                                    base_height: h,
                                    max_width: w.max(stage_w * 4).min(4096),
                                    max_height: h.max(stage_h * 4).min(4096),
                                    aspect_ratio: (stage_w as f32) / (stage_h.max(1) as f32),
                                };
                                let _ = unsafe {
                                    env(RETRO_ENVIRONMENT_SET_GEOMETRY, (&raw mut geom).cast::<c_void>())
                                };
                            }
                        }
                        if let Some(vcb) = video_cb {
                            unsafe { vcb(pixels.as_ptr().cast::<c_void>(), w, h, pitch) };
                        }
                    }
                }
            }
        } else if let Some(vcb) = state.callbacks.video {
            // Libretro contract: passing NULL signals a duplicate/skipped frame.
            unsafe { vcb(ptr::null(), 0, 0, 0) };
        }

        // 3. Sync .sol saves to RETRO_MEMORY_SAVE_RAM & disk whenever any SharedObject mutates
        // (tracks content digest, not just count, so in-place value edits persist immediately).
        let cur_sol_digest = state.vm.as_mut().unwrap().sol_digest();
        if cur_sol_digest != state.last_sol_digest {
            state.sync_sols_to_save_ram_and_disk(true);
        }
    }));
}

#[unsafe(no_mangle)]
pub extern "C" fn retro_serialize_size() -> usize {
    catch_unwind(AssertUnwindSafe(|| {
        let state = core_mutex().lock().unwrap();
        state
            .vm
            .as_ref()
            .map_or(0, WasmVmHost::serialize_size_bound)
    }))
    .unwrap_or(0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn retro_serialize(data: *mut c_void, size: usize) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if data.is_null() || size == 0 {
            return false;
        }
        let mut state = core_mutex().lock().unwrap();
        let av_mask = state.audio_video_enable_mask();
        let fast_hint = (av_mask & RETRO_AV_ENABLE_FAST_SAVESTATES) != 0;
        let compress = state.options.compress_savestates && !fast_hint;
        let fast_savestate = fast_hint || !compress;
        let input_snap = state.input.snapshot();
        let Some(vm) = state.vm.as_mut() else {
            return false;
        };
        let dst = unsafe { std::slice::from_raw_parts_mut(data.cast::<u8>(), size) };
        match vm.serialize_into_with_key(dst, input_snap, compress, fast_savestate) {
            Ok((_written, snap_key)) => {
                state.renderer.snapshot_resources(snap_key);
                true
            }
            Err(e) => {
                state.log_msg(RETRO_LOG_ERROR, &format!("retro_serialize failed: {e}"));
                false
            }
        }
    }))
    .unwrap_or(false)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn retro_unserialize(data: *const c_void, size: usize) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        if data.is_null() || size == 0 {
            return false;
        }
        let mut state = core_mutex().lock().unwrap();
        let src = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), size) };
        let snap_key = WasmVmHost::peek_savestate_key(src);
        let has_renderer_snap = snap_key.is_some_and(|k| state.renderer.has_snapshot(k));
        let Some(vm) = state.vm.as_mut() else {
            return false;
        };
        match vm.unserialize_ex(src, !has_renderer_snap) {
            Ok(input_snap) => {
                let restored_renderer =
                    snap_key.is_some_and(|k| state.renderer.restore_snapshot(k));
                if !restored_renderer {
                    state.renderer.clear_resources();
                    if has_renderer_snap
                        && let Some(vm) = state.vm.as_mut()
                    {
                        let _ = vm.post_restore_sync();
                    }
                }
                state.silent_audio_accum = 0.0;
                state.input.restore_snapshot(input_snap);
                state.last_sol_digest = state.vm.as_mut().map_or(0, WasmVmHost::sol_digest);
                true
            }
            Err(e) => {
                state.log_msg(RETRO_LOG_ERROR, &format!("retro_unserialize failed: {e}"));
                false
            }
        }
    }))
    .unwrap_or(false)
}

#[unsafe(no_mangle)]
pub extern "C" fn retro_cheat_reset() {}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn retro_cheat_set(_index: c_uint, _enabled: bool, _code: *const c_char) {}

#[unsafe(no_mangle)]
pub extern "C" fn retro_get_region() -> c_uint {
    RETRO_REGION_NTSC
}

#[unsafe(no_mangle)]
pub extern "C" fn retro_get_memory_data(id: c_uint) -> *mut c_void {
    catch_unwind(AssertUnwindSafe(|| {
        if id != RETRO_MEMORY_SAVE_RAM {
            return ptr::null_mut();
        }
        let mut state = core_mutex().lock().unwrap();
        // Do NOT clobber `save_ram_buf` here: frontends call `retro_get_memory_data()`
        // both to write loaded `.srm` bytes after `retro_load_game()` and to read saves.
        // Only refresh from the VM if the frontend has not overwritten the buffer and
        // SharedObjects mutated since the last sync.
        let (cur_len, cur_buf_hash) = save_ram_active_signature(&state.save_ram_buf);
        if cur_len == state.last_save_ram_len && cur_buf_hash == state.last_save_ram_hash {
            let cur_sol_digest = state.vm.as_mut().map_or(0, WasmVmHost::sol_digest);
            if cur_sol_digest != state.last_sol_digest {
                state.sync_sols_to_save_ram_and_disk(false);
            }
        }
        state.save_ram_buf.as_mut_ptr().cast::<c_void>()
    }))
    .unwrap_or(ptr::null_mut())
}

#[unsafe(no_mangle)]
pub extern "C" fn retro_get_memory_size(id: c_uint) -> usize {
    if id == RETRO_MEMORY_SAVE_RAM {
        SAVE_RAM_CAPACITY
    } else {
        0
    }
}

#[cfg(test)]
mod unit_tests {
    use super::{SAVE_RAM_MAGIC, compute_silent_frame_count, save_ram_active_signature};

    #[test]
    fn silent_audio_fractional_accumulator_has_zero_drift() {
        for fps in [24.0_f64, 30.0, 31.0, 60.0] {
            let mut accum = 0.0;
            let mut total = 0usize;
            let frames_per_sec = fps.round() as usize;
            for _ in 0..frames_per_sec {
                total += compute_silent_frame_count(fps, &mut accum);
            }
            assert!(
                total.abs_diff(44_100) <= 1,
                "1 second at {fps} fps must sum to 44100 samples (±1), got {total}"
            );
        }
        // Verify 24 fps alternates 1837 / 1838 exactly
        let mut accum = 0.0;
        assert_eq!(compute_silent_frame_count(24.0, &mut accum), 1837);
        assert_eq!(compute_silent_frame_count(24.0, &mut accum), 1838);
    }

    #[test]
    fn save_ram_signature_fast_path_skips_empty_buffer() {
        let mut buf = vec![0u8; 4096];
        assert_eq!(save_ram_active_signature(&buf), (0, 0));
        let payload = br#"[["save",[1,2,3]]]"#;
        buf[0..4].copy_from_slice(&SAVE_RAM_MAGIC);
        buf[4..8].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        buf[8..8 + payload.len()].copy_from_slice(payload);
        let (len, hash1) = save_ram_active_signature(&buf);
        assert_eq!(len, 8 + payload.len());
        assert_ne!(hash1, 0);
        // Trailing bytes outside active payload do not affect signature
        buf[2048] = 0xAA;
        assert_eq!(save_ram_active_signature(&buf), (len, hash1));
    }
}
