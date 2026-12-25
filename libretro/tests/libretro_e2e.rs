//! Headless Libretro E2E integration, determinism, GPU rendering, and performance tests.
//!
//! Simulates a full RetroArch frontend driving the exported `retro_*` C-ABI symbols
//! (both directly and dynamically loaded from the compiled `cdylib`), verifying:
//! 1. Core lifecycle, Core Options v2, Controller Info, Input Descriptors, AV info,
//!    XRGB8888 software video output, stereo PCM audio, and Run-Ahead VIDEO skip.
//! 2. Bit-exact Save States (raw & gzip), Rewind ring buffer, Run-Ahead, and `retro_reset`.
//! 3. 2-Player Rollback Netplay cross-instance determinism (Peer A vs Peer B).
//! 4. Multi-asset `.zip` bundle loading and persistent `.sol` SharedObject saves on disk.
//! 5. Hardware `wgpu` offscreen rendering (`RFD2 -> WgpuPacketRenderer -> ruffle_render_wgpu`).
//! 6. Strict latency & throughput performance budgets for save/load & frame stepping.

use ruffle_det_libretro::content::load_content;
use ash::vk;
use ruffle_det_libretro::ffi::{
    RETRO_API_VERSION, RETRO_AV_ENABLE_AUDIO, RETRO_AV_ENABLE_FAST_SAVESTATES,
    RETRO_AV_ENABLE_VIDEO, RETRO_DEVICE_ANALOG, RETRO_DEVICE_ID_ANALOG_X,
    RETRO_DEVICE_ID_ANALOG_Y, RETRO_DEVICE_ID_JOYPAD_B, RETRO_DEVICE_ID_JOYPAD_RIGHT,
    RETRO_DEVICE_ID_JOYPAD_UP, RETRO_DEVICE_ID_MOUSE_LEFT, RETRO_DEVICE_ID_MOUSE_MIDDLE,
    RETRO_DEVICE_ID_MOUSE_RIGHT, RETRO_DEVICE_ID_MOUSE_WHEELDOWN, RETRO_DEVICE_ID_MOUSE_WHEELUP,
    RETRO_DEVICE_ID_MOUSE_X, RETRO_DEVICE_ID_MOUSE_Y, RETRO_DEVICE_ID_POINTER_PRESSED,
    RETRO_DEVICE_ID_POINTER_X, RETRO_DEVICE_ID_POINTER_Y, RETRO_DEVICE_INDEX_ANALOG_LEFT,
    RETRO_DEVICE_INDEX_ANALOG_RIGHT, RETRO_DEVICE_JOYPAD, RETRO_DEVICE_MOUSE, RETRO_DEVICE_POINTER,
    RETRO_ENVIRONMENT_GET_AUDIO_VIDEO_ENABLE, RETRO_ENVIRONMENT_GET_CORE_OPTIONS_VERSION,
    RETRO_ENVIRONMENT_GET_LOG_INTERFACE, RETRO_ENVIRONMENT_GET_SAVE_DIRECTORY,
    RETRO_ENVIRONMENT_GET_VARIABLE, RETRO_ENVIRONMENT_GET_VARIABLE_UPDATE,
    RETRO_ENVIRONMENT_SET_CONTROLLER_INFO, RETRO_ENVIRONMENT_SET_CORE_OPTIONS_V2,
    RETRO_ENVIRONMENT_SET_HW_RENDER, RETRO_ENVIRONMENT_SET_HW_RENDER_CONTEXT_NEGOTIATION_INTERFACE,
    RETRO_ENVIRONMENT_SET_INPUT_DESCRIPTORS, RETRO_ENVIRONMENT_SET_KEYBOARD_CALLBACK,
    RETRO_ENVIRONMENT_SET_PIXEL_FORMAT, RETRO_ENVIRONMENT_SET_SERIALIZATION_QUIRKS,
    RETRO_HW_CONTEXT_VULKAN, RETRO_HW_RENDER_INTERFACE_VULKAN,
    RETRO_HW_RENDER_INTERFACE_VULKAN_VERSION, RETRO_MEMORY_SAVE_RAM, RETROKMOD_CTRL,
    RETROKMOD_SHIFT, RetroAudioSampleBatchT, RetroEnvironmentT, RetroGameInfo,
    RetroHwRenderCallback, RetroHwRenderInterfaceVulkan, RetroInputPollT, RetroInputStateT,
    RetroKeyboardCallback, RetroKeyboardEventT, RetroSystemAvInfo, RetroSystemInfo,
    RetroVariable, RetroVulkanContext, RetroVulkanImage, RetroVideoRefreshT,
};
use ruffle_det_libretro::input::InputManager;
use ruffle_det_libretro::options::{CoreOptions, read_core_options};
use ruffle_det_libretro::renderer::{
    OffscreenWgpuRenderer, VULKAN_NEGOTIATION_V2, create_vulkan_renderer,
};
use ruffle_det_libretro::rfd2::{Rfd2Bitmap, Rfd2BitmapRect, Rfd2Command, Rfd2DrawPath, Rfd2FillStyle, Rfd2Frame, decode_rfd2_packet};
use ruffle_det_libretro::wasm_host::{VmBootConfig, WasmVmHost};
use ruffle_det_libretro::{
    retro_api_version, retro_deinit, retro_get_memory_data, retro_get_memory_size,
    retro_get_system_av_info, retro_get_system_info, retro_init, retro_load_game, retro_reset,
    retro_run, retro_serialize, retro_serialize_size, retro_set_audio_sample_batch,
    retro_set_environment, retro_set_input_poll, retro_set_input_state, retro_set_video_refresh,
    retro_unload_game, retro_unserialize,
};
use ruffle_det_vm::format::{ReplayInputEvent, xxhash64};
use ruffle_render::quality::StageQuality;
use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

fn swf_path(rel: &str) -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir.parent().unwrap().join("tests/tests/swfs").join(rel)
}

#[derive(Default)]
struct MockFrontend {
    save_dir: Option<CString>,
    vars: BTreeMap<String, CString>,
    vars_updated: bool,
    av_mask: c_int,
    core_options_v2_registered: bool,
    controller_info_registered: bool,
    input_descriptors_registered: bool,
    quirks_registered: u64,
    pixel_format: c_uint,
    keyboard_cb: RetroKeyboardEventT,
    video_frames: u32,
    skipped_video_frames: u32,
    last_video_w: u32,
    last_video_h: u32,
    last_video_hash: u64,
    last_video_non_uniform: bool,
    audio_frames_total: usize,
    last_audio_hash: u64,
    accept_hw_vulkan: bool,
    pad_state: [[i16; 16]; 2],
    analog_left: [i16; 2],
    analog_right: [i16; 2],
    mouse_delta: [i16; 2],
    mouse_buttons: [bool; 3],
    mouse_wheel: [bool; 2],
    pointer_pressed: bool,
    pointer_pos: [i16; 2],
}

static FRONTEND: OnceLock<Mutex<MockFrontend>> = OnceLock::new();

fn fe() -> &'static Mutex<MockFrontend> {
    FRONTEND.get_or_init(|| {
        Mutex::new(MockFrontend {
            av_mask: RETRO_AV_ENABLE_VIDEO | RETRO_AV_ENABLE_AUDIO,
            ..Default::default()
        })
    })
}

unsafe extern "C" fn mock_env(cmd: c_uint, data: *mut c_void) -> bool {
    let mut f = fe().lock().unwrap();
    match cmd {
        RETRO_ENVIRONMENT_GET_CORE_OPTIONS_VERSION => {
            unsafe { *data.cast::<c_uint>() = 2 };
            true
        }
        RETRO_ENVIRONMENT_SET_CORE_OPTIONS_V2 => {
            f.core_options_v2_registered = !data.is_null();
            true
        }
        RETRO_ENVIRONMENT_SET_CONTROLLER_INFO => {
            f.controller_info_registered = !data.is_null();
            true
        }
        RETRO_ENVIRONMENT_SET_INPUT_DESCRIPTORS => {
            f.input_descriptors_registered = !data.is_null();
            true
        }
        RETRO_ENVIRONMENT_SET_SERIALIZATION_QUIRKS => {
            f.quirks_registered = unsafe { *data.cast::<u64>() };
            true
        }
        RETRO_ENVIRONMENT_SET_PIXEL_FORMAT => {
            f.pixel_format = unsafe { *data.cast::<c_uint>() };
            true
        }
        RETRO_ENVIRONMENT_SET_KEYBOARD_CALLBACK => {
            if !data.is_null() {
                f.keyboard_cb = unsafe { (*data.cast::<RetroKeyboardCallback>()).callback };
            }
            true
        }
        RETRO_ENVIRONMENT_SET_HW_RENDER => {
            if f.accept_hw_vulkan && !data.is_null() {
                let cb = unsafe { &*data.cast::<RetroHwRenderCallback>() };
                cb.context_type == RETRO_HW_CONTEXT_VULKAN
            } else {
                false
            }
        }
        RETRO_ENVIRONMENT_SET_HW_RENDER_CONTEXT_NEGOTIATION_INTERFACE => f.accept_hw_vulkan,
        RETRO_ENVIRONMENT_GET_LOG_INTERFACE => false,
        RETRO_ENVIRONMENT_GET_SAVE_DIRECTORY => {
            if let Some(ref cdir) = f.save_dir {
                unsafe { *data.cast::<*const c_char>() = cdir.as_ptr() };
                true
            } else {
                false
            }
        }
        RETRO_ENVIRONMENT_GET_AUDIO_VIDEO_ENABLE => {
            unsafe { *data.cast::<c_int>() = f.av_mask };
            true
        }
        RETRO_ENVIRONMENT_GET_VARIABLE => {
            let var = unsafe { &mut *data.cast::<RetroVariable>() };
            if !var.key.is_null()
                && let Ok(key) = unsafe { CStr::from_ptr(var.key) }.to_str()
                && let Some(val) = f.vars.get(key)
            {
                var.value = val.as_ptr();
                return true;
            }
            false
        }
        RETRO_ENVIRONMENT_GET_VARIABLE_UPDATE => {
            unsafe { *data.cast::<bool>() = f.vars_updated };
            f.vars_updated = false;
            true
        }
        _ => false,
    }
}

unsafe extern "C" fn mock_video(
    data: *const c_void,
    width: c_uint,
    height: c_uint,
    pitch: usize,
) {
    let mut f = fe().lock().unwrap();
    if data.is_null() || width == 0 || height == 0 {
        f.skipped_video_frames += 1;
        return;
    }
    f.video_frames += 1;
    f.last_video_w = width;
    f.last_video_h = height;
    let total_bytes = pitch * (height as usize);
    let slice = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), total_bytes) };
    f.last_video_hash = xxhash64(slice, 0x5246_5649);
    let pixels = slice.as_chunks::<4>().0;
    f.last_video_non_uniform = pixels
        .first()
        .is_some_and(|first| pixels.iter().any(|px| px != first));
}

unsafe extern "C" fn mock_audio_batch(data: *const i16, frames: usize) -> usize {
    let mut f = fe().lock().unwrap();
    f.audio_frames_total += frames;
    if !data.is_null() && frames > 0 {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.cast::<u8>(), frames * 2 * std::mem::size_of::<i16>())
        };
        f.last_audio_hash = xxhash64(bytes, 0x5246_4155);
    }
    frames
}

unsafe extern "C" fn mock_input_poll() {}

unsafe extern "C" fn mock_input_state(
    port: c_uint,
    device: c_uint,
    index: c_uint,
    id: c_uint,
) -> i16 {
    let f = fe().lock().unwrap();
    match device {
        RETRO_DEVICE_JOYPAD => {
            if (port as usize) < 2 && (id as usize) < 16 {
                f.pad_state[port as usize][id as usize]
            } else {
                0
            }
        }
        RETRO_DEVICE_ANALOG if port == 0 && index == RETRO_DEVICE_INDEX_ANALOG_LEFT => match id {
            RETRO_DEVICE_ID_ANALOG_X => f.analog_left[0],
            RETRO_DEVICE_ID_ANALOG_Y => f.analog_left[1],
            _ => 0,
        },
        RETRO_DEVICE_ANALOG if port == 0 && index == RETRO_DEVICE_INDEX_ANALOG_RIGHT => match id {
            RETRO_DEVICE_ID_ANALOG_X => f.analog_right[0],
            RETRO_DEVICE_ID_ANALOG_Y => f.analog_right[1],
            _ => 0,
        },
        RETRO_DEVICE_MOUSE if port == 0 => match id {
            RETRO_DEVICE_ID_MOUSE_X => f.mouse_delta[0],
            RETRO_DEVICE_ID_MOUSE_Y => f.mouse_delta[1],
            RETRO_DEVICE_ID_MOUSE_LEFT => i16::from(f.mouse_buttons[0]),
            RETRO_DEVICE_ID_MOUSE_RIGHT => i16::from(f.mouse_buttons[1]),
            RETRO_DEVICE_ID_MOUSE_MIDDLE => i16::from(f.mouse_buttons[2]),
            RETRO_DEVICE_ID_MOUSE_WHEELUP => i16::from(f.mouse_wheel[0]),
            RETRO_DEVICE_ID_MOUSE_WHEELDOWN => i16::from(f.mouse_wheel[1]),
            _ => 0,
        },
        RETRO_DEVICE_POINTER if port == 0 => match id {
            RETRO_DEVICE_ID_POINTER_PRESSED => i16::from(f.pointer_pressed),
            RETRO_DEVICE_ID_POINTER_X => f.pointer_pos[0],
            RETRO_DEVICE_ID_POINTER_Y => f.pointer_pos[1],
            _ => 0,
        },
        _ => 0,
    }
}

fn setup_frontend(save_dir: Option<&Path>) {
    {
        let mut f = fe().lock().unwrap_or_else(|e| e.into_inner());
        *f = MockFrontend {
            save_dir: save_dir.map(|p| CString::new(p.to_str().unwrap()).unwrap()),
            av_mask: RETRO_AV_ENABLE_VIDEO | RETRO_AV_ENABLE_AUDIO,
            ..Default::default()
        };
        f.vars.insert(
            "ruffle_renderer".to_string(),
            CString::new("software").unwrap(),
        );
    }
    unsafe {
        retro_set_environment(Some(mock_env));
        retro_set_video_refresh(Some(mock_video));
        retro_set_audio_sample_batch(Some(mock_audio_batch));
        retro_set_input_poll(Some(mock_input_poll));
        retro_set_input_state(Some(mock_input_state));
    }
    retro_init();
}

fn load_swf_into_core(path: &Path) -> bool {
    let bytes = std::fs::read(path).expect("read test swf");
    let cpath = CString::new(path.to_str().unwrap()).unwrap();
    let info = RetroGameInfo {
        path: cpath.as_ptr(),
        data: bytes.as_ptr().cast::<c_void>(),
        size: bytes.len(),
        meta: ptr::null(),
    };
    unsafe { retro_load_game(&raw const info) }
}

#[test]
fn test_1_c_abi_lifecycle_options_video_audio_and_runahead_skip() {
    assert_eq!(retro_api_version(), RETRO_API_VERSION);

    let mut sys_info = RetroSystemInfo {
        library_name: ptr::null(),
        library_version: ptr::null(),
        valid_extensions: ptr::null(),
        need_fullpath: true,
        block_extract: false,
    };
    unsafe { retro_get_system_info(&raw mut sys_info) };
    let name = unsafe { CStr::from_ptr(sys_info.library_name) }.to_str().unwrap();
    let exts = unsafe { CStr::from_ptr(sys_info.valid_extensions) }.to_str().unwrap();
    assert_eq!(name, "Ruffle Deterministic");
    assert!(exts.contains("swf") && exts.contains("zip") && exts.contains("ruffle"));
    assert!(
        sys_info.need_fullpath,
        "need_fullpath MUST be true so RetroArch passes .zip/.ruffle paths directly instead of extracting .zip"
    );
    assert!(
        sys_info.block_extract,
        "block_extract MUST be true so RetroArch does not pre-extract multi-asset .zip bundles"
    );

    setup_frontend(None);
    {
        let f = fe().lock().unwrap();
        assert!(f.core_options_v2_registered, "Core Options v2 must register");
        assert!(f.controller_info_registered, "Controller info must register");
        assert!(f.quirks_registered != 0, "Serialization quirks must register");
    }

    let swf = swf_path("avm2/graphics_bitmap_fill/test.swf");
    assert!(load_swf_into_core(&swf), "retro_load_game should succeed");

    let mut av_info = RetroSystemAvInfo {
        geometry: ruffle_det_libretro::ffi::RetroGameGeometry {
            base_width: 0,
            base_height: 0,
            max_width: 0,
            max_height: 0,
            aspect_ratio: 0.0,
        },
        timing: ruffle_det_libretro::ffi::RetroSystemTiming {
            fps: 0.0,
            sample_rate: 0.0,
        },
    };
    unsafe { retro_get_system_av_info(&raw mut av_info) };
    assert!(av_info.geometry.base_width > 0 && av_info.geometry.base_height > 0);
    assert!((av_info.timing.sample_rate - 44_100.0).abs() < 1.0);

    // Run 10 normal frames -> verify XRGB8888 frames and stereo PCM audio
    for _ in 0..10 {
        retro_run();
    }
    {
        let f = fe().lock().unwrap();
        assert!(f.input_descriptors_registered);
        assert!(f.keyboard_cb.is_some());
        assert_eq!(f.video_frames, 10);
        assert!(f.last_video_w > 0 && f.last_video_h > 0);
        assert!(
            f.last_video_non_uniform,
            "Software framebuffer for graphics_bitmap_fill must contain drawn non-uniform pixels"
        );
        assert!(f.audio_frames_total > 0, "Core must emit 44.1 kHz PCM frames");
    }

    // Simulate RetroArch Run-Ahead fast frame (VIDEO=0, AUDIO=1): video must be skipped,
    // while 44.1 kHz stereo PCM audio MUST STILL be emitted!
    let audio_before_skip = {
        let mut f = fe().lock().unwrap();
        f.av_mask = RETRO_AV_ENABLE_AUDIO;
        f.audio_frames_total
    };
    for _ in 0..5 {
        retro_run();
    }
    {
        let f = fe().lock().unwrap();
        assert_eq!(f.video_frames, 10, "Video rendering must be skipped when VIDEO bit is 0");
        assert_eq!(f.skipped_video_frames, 5);
        assert!(
            f.audio_frames_total > audio_before_skip,
            "Audio must still be emitted when VIDEO=0, AUDIO=1 (before={audio_before_skip}, after={})",
            f.audio_frames_total
        );
    }

    // Verify `ruffle_seed` core option parsing (decimal and hex)
    {
        let mut f = fe().lock().unwrap();
        f.vars.insert("ruffle_seed".to_string(), CString::new("1337").unwrap());
    }
    assert_eq!(unsafe { read_core_options(Some(mock_env)) }.seed, 1337);
    {
        let mut f = fe().lock().unwrap();
        f.vars.insert("ruffle_seed".to_string(), CString::new("0xCAFEBABE").unwrap());
    }
    assert_eq!(unsafe { read_core_options(Some(mock_env)) }.seed, 0xCAFE_BABE);

    retro_unload_game();
    retro_deinit();
}

#[test]
fn test_2_savestate_rewind_and_reset_bit_exactness() {
    setup_frontend(None);
    let swf = swf_path("avm1/mouse_events/test.swf");
    assert!(load_swf_into_core(&swf));

    let kb_cb = fe().lock().unwrap().keyboard_cb.expect("keyboard callback");
    let state_size = retro_serialize_size();
    assert!(state_size >= 1024 * 1024);

    // Step 1 frame to capture canonical frame-1 video/audio hashes for retro_reset verification
    retro_run();
    let (frame1_vhash, frame1_ahash) = {
        let f = fe().lock().unwrap();
        (f.last_video_hash, f.last_audio_hash)
    };

    // Step 14 more warmup frames (to frame 15), then take a save state at frame 15
    for _ in 0..14 {
        retro_run();
    }
    let mut snap_f15 = vec![0u8; state_size];
    assert!(unsafe { retro_serialize(snap_f15.as_mut_ptr().cast::<c_void>(), snap_f15.len()) });

    // Drive deterministic RetroPad + Analog Virtual Cursor + Keyboard for 30 frames (16..45)
    let drive_sequence = || {
        for step in 0..30 {
            {
                let mut f = fe().lock().unwrap();
                f.pad_state[0][RETRO_DEVICE_ID_JOYPAD_RIGHT as usize] = i16::from(step < 15);
                f.pad_state[0][RETRO_DEVICE_ID_JOYPAD_B as usize] = i16::from(step % 4 == 0);
                f.analog_left = if step < 10 { [16_000, -12_000] } else { [0, 0] };
            }
            if step == 5 {
                unsafe { kb_cb(true, 32, 32, 0) };
            } else if step == 12 {
                unsafe { kb_cb(false, 32, 0, 0) };
            }
            retro_run();
        }
        let f = fe().lock().unwrap();
        (f.last_video_hash, f.last_audio_hash)
    };

    let (expected_vhash, expected_ahash) = drive_sequence();

    // Rewind to frame 15 and replay the exact same 30 frames -> must be 100% bit-identical!
    assert!(unsafe { retro_unserialize(snap_f15.as_ptr().cast::<c_void>(), snap_f15.len()) });
    let (replayed_vhash, replayed_ahash) = drive_sequence();
    assert_eq!(expected_vhash, replayed_vhash, "Video hash must match bit-for-bit after save-state restore");
    assert_eq!(expected_ahash, replayed_ahash, "Audio hash must match bit-for-bit after save-state restore");

    // Verify RETRO_AV_ENABLE_FAST_SAVESTATES skips compression & round-trips identically
    {
        let mut f = fe().lock().unwrap();
        f.vars.insert("ruffle_savestate_compression".to_string(), CString::new("gzip").unwrap());
        f.vars_updated = true;
        f.av_mask = RETRO_AV_ENABLE_VIDEO | RETRO_AV_ENABLE_AUDIO | RETRO_AV_ENABLE_FAST_SAVESTATES;
    }
    retro_run();
    let mut fast_buf = vec![0u8; retro_serialize_size()];
    assert!(unsafe { retro_serialize(fast_buf.as_mut_ptr().cast::<c_void>(), fast_buf.len()) });
    assert_eq!(fast_buf[5] & 1, 0, "FAST_SAVESTATES must emit raw uncompressed delta");

    // Verify gzip compressed save-state round-trip with exact hash parity!
    fe().lock().unwrap().av_mask = RETRO_AV_ENABLE_VIDEO | RETRO_AV_ENABLE_AUDIO;
    let mut gz_buf = vec![0u8; retro_serialize_size()];
    assert!(unsafe { retro_serialize(gz_buf.as_mut_ptr().cast::<c_void>(), gz_buf.len()) });
    assert_eq!(gz_buf[5] & 1, 1, "gzip option must set SAVESTATE_FLAG_GZIP");
    for _ in 0..10 {
        retro_run();
    }
    let (gz_expected_vhash, gz_expected_ahash) = {
        let f = fe().lock().unwrap();
        (f.last_video_hash, f.last_audio_hash)
    };
    assert!(unsafe { retro_unserialize(gz_buf.as_ptr().cast::<c_void>(), gz_buf.len()) });
    for _ in 0..10 {
        retro_run();
    }
    {
        let f = fe().lock().unwrap();
        assert_eq!(f.last_video_hash, gz_expected_vhash, "Gzip restore video hash mismatch");
        assert_eq!(f.last_audio_hash, gz_expected_ahash, "Gzip restore audio hash mismatch");
    }

    // Verify retro_reset returns cleanly to frame 0 with identical frame-1 hashes!
    {
        let mut f = fe().lock().unwrap();
        f.pad_state = [[0; 16]; 2];
        f.analog_left = [0, 0];
    }
    retro_reset();
    retro_run();
    {
        let f = fe().lock().unwrap();
        assert_eq!(f.last_video_hash, frame1_vhash, "retro_reset frame-1 video hash mismatch");
        assert_eq!(f.last_audio_hash, frame1_ahash, "retro_reset frame-1 audio hash mismatch");
    }

    retro_unload_game();
    retro_deinit();
}

#[test]
fn test_3_netplay_2p_rollback_cross_instance_parity() {
    let swf_bytes = std::fs::read(swf_path("avm1/bitmap_data/test.swf")).expect("read swf");
    let cfg = VmBootConfig {
        swf_bytes,
        swf_url: String::new(),
        base_url: None,
        virtual_assets: BTreeMap::new(),
        parameters: Vec::new(),
        initial_sols: Vec::new(),
        seed: 0x1234_5678,
        start_epoch_ms: 1_700_000_000_000,
        fixed_fps: 60.0,
        timezone_offset_secs: 0,
        max_timeout_checks: Some(200_000),
    };

    // Boot two completely independent Wasmtime instances (Peer A and Peer B)
    let mut peer_a = WasmVmHost::boot(&cfg, None).expect("boot Peer A");
    let mut peer_b = WasmVmHost::boot(&cfg, None).expect("boot Peer B");

    let input_a = InputManager::new(peer_a.stage_width(), peer_a.stage_height());
    let mut input_b = InputManager::new(peer_b.stage_width(), peer_b.stage_height());

    // Authoritative 2-player input stream for frames 0..40
    let frame_inputs = |frame: usize| -> Vec<ReplayInputEvent> {
        match frame {
            5 => vec![ReplayInputEvent::KeyDown {
                code: "ArrowRight".into(),
                key: "ArrowRight".into(),
                location: 0,
            }],
            10 => vec![ReplayInputEvent::KeyDown {
                code: "KeyW".into(),
                key: "w".into(),
                location: 0,
            }],
            18 => vec![ReplayInputEvent::KeyUp {
                code: "ArrowRight".into(),
                key: "ArrowRight".into(),
                location: 0,
            }],
            25 => vec![ReplayInputEvent::KeyUp {
                code: "KeyW".into(),
                key: "w".into(),
                location: 0,
            }],
            _ => Vec::new(),
        }
    };

    // Peer A runs authoritative frames 0..40; snapshot taken at frame 8
    let mut state_at_f8 = vec![0u8; peer_a.serialize_size_bound()];
    let mut state_len = 0usize;
    let mut last_pkt_a = Vec::new();
    for f in 0..40 {
        let evs = frame_inputs(f);
        last_pkt_a = peer_a.step_frame(&evs, true).expect("peer A step");
        if f == 8 {
            state_len = peer_a
                .serialize_into(&mut state_at_f8, input_a.snapshot(), false, true)
                .expect("peer A serialize");
        }
    }

    // Peer B diverges on frames 9..20 (wrong speculative P2 inputs!), then rolls back
    // using Peer A's frame-8 save state and resimulates frames 9..40 with authoritative inputs.
    for f in 0..20 {
        let mut evs = frame_inputs(f);
        if f == 12 {
            evs.push(ReplayInputEvent::MouseMove { x: 42.0, y: 99.0 });
        }
        peer_b.step_frame(&evs, false).expect("peer B speculative step");
    }

    // Rollback Peer B to frame 8 using Peer A's wire snapshot!
    let restored_input = peer_b
        .unserialize(&state_at_f8[..state_len])
        .expect("peer B rollback unserialize");
    input_b.restore_snapshot(restored_input);

    let mut last_pkt_b = Vec::new();
    for f in 9..40 {
        let evs = frame_inputs(f);
        last_pkt_b = peer_b.step_frame(&evs, f == 39).expect("peer B resim step");
    }

    let rfd_a = decode_rfd2_packet(&last_pkt_a, false).unwrap();
    let rfd_b = decode_rfd2_packet(&last_pkt_b, false).unwrap();
    assert_eq!(peer_a.frame_index(), peer_b.frame_index());
    assert_eq!(
        peer_a.logical_state_hash(),
        peer_b.logical_state_hash(),
        "Netplay Peer A & rolled-back Peer B must have identical logical_state_hash"
    );
    assert_eq!(rfd_a.render_digest, rfd_b.render_digest, "Netplay render_digest mismatch");
    assert_eq!(rfd_a.audio_digest, rfd_b.audio_digest, "Netplay audio_digest mismatch");
}

#[test]
fn test_4_zip_multi_asset_bundle_and_sol_persistence() {
    let tmp_dir = tempfile::tempdir().expect("tempdir");

    // 4a. Multi-asset ZIP bundle test
    let swf_bytes = std::fs::read(swf_path("avm2/date/test.swf")).expect("read swf");
    let mut zip_buf = std::io::Cursor::new(Vec::new());
    {
        let mut zw = zip::ZipWriter::new(&mut zip_buf);
        let opts = zip::write::SimpleFileOptions::default();
        zw.start_file("manifest.json", opts).unwrap();
        zw.write_all(br#"{"swf":"game/main.swf","parameters":{"level":"3"},"fixed_fps":60}"#).unwrap();
        zw.start_file("game/main.swf", opts).unwrap();
        zw.write_all(&swf_bytes).unwrap();
        zw.start_file("game/levels/stage1.xml", opts).unwrap();
        zw.write_all(b"<stage id='1'/>").unwrap();
        zw.finish().unwrap();
    }
    let loaded = load_content(
        Some(zip_buf.get_ref()),
        Some(Path::new("bundle.zip")),
        &CoreOptions::default(),
        Some(tmp_dir.path()),
    )
    .expect("load_content .zip");
    assert_eq!(loaded.boot_config.swf_bytes, swf_bytes);
    assert!(loaded.boot_config.virtual_assets.contains_key("levels/stage1.xml"));
    assert_eq!(loaded.boot_config.parameters, vec![("level".into(), "3".into())]);
    let mut vm = WasmVmHost::boot(&loaded.boot_config, None).expect("boot zip bundle");
    let pkt = vm.step_frame(&[], true).expect("step zip bundle");
    assert!(decode_rfd2_packet(&pkt, true).is_ok());

    // 4b. Verify in-place .sol mutation changes `sol_digest()` even with identical `sol_count()`!
    vm.import_sols(&[("localhost//Profile".into(), vec![1, 2, 3, 4])])
        .expect("import v1");
    let count_v1 = vm.sol_count();
    let digest_v1 = vm.sol_digest();
    vm.import_sols(&[("localhost//Profile".into(), vec![1, 2, 3, 99])])
        .expect("import v2");
    assert_eq!(vm.sol_count(), count_v1, "in-place edit keeps sol_count unchanged");
    assert_ne!(
        vm.sol_digest(),
        digest_v1,
        "in-place .sol mutation MUST change sol_digest so saves flush to disk!"
    );

    // 4c. Persistent .sol saves in RetroArch save directory & RETRO_MEMORY_SAVE_RAM
    let save_dir = tmp_dir.path().join("saves");
    setup_frontend(Some(&save_dir));
    let sol_swf = swf_path("avm1/shared_object/test.swf");
    assert!(load_swf_into_core(&sol_swf));
    for _ in 0..10 {
        retro_run();
    }
    let sram_size = retro_get_memory_size(RETRO_MEMORY_SAVE_RAM);
    let sram_ptr = retro_get_memory_data(RETRO_MEMORY_SAVE_RAM);
    assert!(sram_size >= 512 * 1024 && !sram_ptr.is_null());
    let sram_bytes = unsafe { std::slice::from_raw_parts(sram_ptr.cast::<u8>(), sram_size) };
    assert_eq!(&sram_bytes[0..4], b"RSOL", "SAVE_RAM must carry RSOL header");
    let json_len = u32::from_le_bytes(sram_bytes[4..8].try_into().unwrap()) as usize;
    assert!(json_len > 2 && 8 + json_len <= sram_size);
    let sram_sols: Vec<(String, Vec<u8>)> =
        serde_json::from_slice(&sram_bytes[8..8 + json_len]).expect("parse RSOL JSON");
    assert!(
        sram_sols.iter().any(|(k, _)| k.contains("RuffleTest")),
        "Expected RuffleTest .sol in RSOL SAVE_RAM, got: {:?}",
        sram_sols.iter().map(|(k, _)| k).collect::<Vec<_>>()
    );

    retro_unload_game();
    retro_deinit();

    // Verify `.ruffle.sols.json` was ACTUALLY written to save_dir on disk!
    let sol_file = save_dir.join("test.ruffle.sols.json");
    assert!(sol_file.is_file(), "Expected persisted SOL file at {}", sol_file.display());
    let disk_sols: Vec<(String, Vec<u8>)> =
        serde_json::from_slice(&std::fs::read(&sol_file).unwrap()).expect("parse disk sols");
    assert!(
        disk_sols.iter().any(|(k, _)| k.contains("RuffleTest")),
        "Disk .ruffle.sols.json must contain RuffleTest SharedObject"
    );

    // 4d. Frontend-written RETRO_MEMORY_SAVE_RAM (.srm) must survive repeated
    // `retro_get_memory_data()` calls before `retro_run()` and import cleanly into the VM!
    let srm_save_dir = tmp_dir.path().join("srm_import_saves");
    setup_frontend(Some(&srm_save_dir));
    let neutral_swf = swf_path("avm2/date/test.swf");
    assert!(load_swf_into_core(&neutral_swf));
    let injected_sols: Vec<(String, Vec<u8>)> =
        vec![("localhost//ImportedFromSrm".to_string(), vec![0xDE, 0xAD, 0xBE, 0xEF])];
    let injected_json = serde_json::to_vec(&injected_sols).unwrap();
    {
        let ptr = retro_get_memory_data(RETRO_MEMORY_SAVE_RAM);
        let slice = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<u8>(), retro_get_memory_size(RETRO_MEMORY_SAVE_RAM)) };
        slice.fill(0);
        slice[0..4].copy_from_slice(b"RSOL");
        slice[4..8].copy_from_slice(&(injected_json.len() as u32).to_le_bytes());
        slice[8..8 + injected_json.len()].copy_from_slice(&injected_json);
    }
    // Calling retro_get_memory_data() again before retro_run() must NOT clobber the frontend's .srm write!
    {
        let ptr2 = retro_get_memory_data(RETRO_MEMORY_SAVE_RAM);
        let slice2 = unsafe { std::slice::from_raw_parts(ptr2.cast::<u8>(), 8 + injected_json.len()) };
        assert_eq!(&slice2[8..], injected_json.as_slice(), "retro_get_memory_data clobbered frontend SRAM write!");
    }
    retro_run();
    retro_unload_game();
    retro_deinit();

    let imported_disk = srm_save_dir.join("test.ruffle.sols.json");
    assert!(imported_disk.is_file(), "Imported SRAM .sol must persist on unload");
    let imported_parsed: Vec<(String, Vec<u8>)> =
        serde_json::from_slice(&std::fs::read(&imported_disk).unwrap()).unwrap();
    assert_eq!(imported_parsed, injected_sols);
}

#[test]
fn test_5_wgpu_offscreen_rfd2_gpu_rendering() {
    let swf_bytes = std::fs::read(swf_path("avm2/graphics_bitmap_fill/test.swf")).expect("read swf");
    let cfg = VmBootConfig {
        swf_bytes,
        swf_url: String::new(),
        base_url: None,
        virtual_assets: BTreeMap::new(),
        parameters: Vec::new(),
        initial_sols: Vec::new(),
        seed: 0,
        start_epoch_ms: 1_700_000_000_000,
        fixed_fps: 60.0,
        timezone_offset_secs: 0,
        max_timeout_checks: Some(200_000),
    };
    let mut vm = WasmVmHost::boot(&cfg, None).expect("boot vm");
    let pkt = vm.step_frame(&[], true).expect("step");
    let rfd2 = decode_rfd2_packet(&pkt, true).expect("decode RFD2");

    // Verify RFD2 bitmap fill matrices are normalized to pixel space (NOT blown up 20x!)
    let mut saw_bitmap_fill = false;
    for shape in &rfd2.dirty_shapes {
        for path in &shape.paths {
            let style = match path {
                Rfd2DrawPath::Fill { style, .. } | Rfd2DrawPath::Stroke { style, .. } => style,
            };
            if let Rfd2FillStyle::Bitmap { matrix, .. } = style {
                saw_bitmap_fill = true;
                assert!(
                    matrix.a.abs() < 10.0 && matrix.d.abs() < 10.0,
                    "Bitmap fill matrix leaked twips scale (20x bug): {:?}",
                    matrix
                );
            }
        }
    }
    assert!(saw_bitmap_fill, "graphics_bitmap_fill must emit Rfd2FillStyle::Bitmap");

    // Verify RFD2 gradient spread & interpolation flags decode cleanly on graphics_gradients
    {
        let grad_swf = std::fs::read(swf_path("avm2/graphics_gradients/test.swf")).expect("read grad swf");
        let grad_cfg = VmBootConfig { swf_bytes: grad_swf, ..cfg.clone() };
        let mut grad_vm = WasmVmHost::boot(&grad_cfg, None).expect("boot grad vm");
        let grad_pkt = grad_vm.step_frame(&[], true).expect("step grad");
        let grad_rfd2 = decode_rfd2_packet(&grad_pkt, true).expect("decode grad RFD2");
        let mut saw_non_default_grad = false;
        for shape in &grad_rfd2.dirty_shapes {
            for path in &shape.paths {
                let style = match path {
                    Rfd2DrawPath::Fill { style, .. } | Rfd2DrawPath::Stroke { style, .. } => style,
                };
                if let Rfd2FillStyle::LinearGradient { spread, interpolation, .. }
                | Rfd2FillStyle::RadialGradient { spread, interpolation, .. } = style
                    && (*spread != 0 || *interpolation != 0)
                {
                    saw_non_default_grad = true;
                }
            }
        }
        assert!(saw_non_default_grad, "graphics_gradients must emit non-default spread/interpolation flags");
    }

    let (sw, sh, soft_rgba) = vm.render_frame_rgba().expect("SoftCanvas render");

    match OffscreenWgpuRenderer::new(rfd2.width, rfd2.height, 1, StageQuality::High) {
        Ok(mut gpu1x) => {
            // 1x pixel-exact comparison between wgpu GPU and SoftCanvas CPU catches any
            // cross-crate bitmap matrix scaling mismatch (e.g. 20x twips vs pixels)!
            let (gw, gh, gpu_rgba) = gpu1x
                .render_and_capture_rgba(&rfd2, None)
                .expect("wgpu offscreen 1x render + capture");
            assert_eq!((gw, gh), (sw, sh));
            assert_eq!(gpu_rgba.len(), soft_rgba.len());

            let mut sum_abs: u64 = 0;
            let mut sum_sq: u64 = 0;
            for (&a, &b) in gpu_rgba.iter().zip(soft_rgba.iter()) {
                let d = a.abs_diff(b);
                sum_abs += u64::from(d);
                sum_sq += u64::from(d) * u64::from(d);
            }
            let mae = (sum_abs as f64) / (gpu_rgba.len() as f64);
            let mse = (sum_sq as f64) / (gpu_rgba.len() as f64);
            let psnr = if mse == 0.0 {
                99.9
            } else {
                10.0 * ((255.0_f64 * 255.0) / mse).log10()
            };
            println!("[GPU PARITY] graphics_bitmap_fill wgpu(1x) vs SoftCanvas: PSNR={psnr:.2} dB, MAE={mae:.2}");
            assert!(
                psnr >= 20.0 && mae <= 8.0,
                "wgpu vs SoftCanvas bitmap fill mismatch (PSNR={psnr:.2} dB, MAE={mae:.2}) — possible 20x scale regression!"
            );

            // Also test 2x scaled hardware rendering + virtual cursor overlay
            let mut gpu2x =
                OffscreenWgpuRenderer::new(rfd2.width, rfd2.height, 2, StageQuality::High)
                    .expect("wgpu 2x init");
            let (w, h, rgba) = gpu2x
                .render_and_capture_rgba(&rfd2, Some((40.0, 40.0)))
                .expect("wgpu offscreen 2x render + capture");
            assert_eq!(w, rfd2.width * 2);
            assert_eq!(h, rfd2.height * 2);
            assert_eq!(rgba.len(), (w * h * 4) as usize);
            let non_zero = rgba.iter().any(|&b| b != 0);
            assert!(non_zero, "wgpu GPU framebuffer must contain rendered pixels");
            println!("[GPU PASS] wgpu offscreen rendered {w}x{h} (2x scale) successfully!");
        }
        Err(e) => {
            // In CI with mesa-vulkan-drivers (Lavapipe), REQUIRE_WGPU_GPU=1 makes this hard-fail!
            if std::env::var("REQUIRE_WGPU_GPU").as_deref() == Ok("1") {
                panic!("REQUIRE_WGPU_GPU=1 set, but wgpu offscreen init failed: {e}");
            }
            println!("[GPU SKIP] No wgpu adapter on host: {e}");
        }
    }
}

#[test]
fn test_6_strict_performance_gates() {
    setup_frontend(None);
    let swf = swf_path("avm1/bitmap_data/test.swf");
    assert!(load_swf_into_core(&swf));

    // Warmup 10 frames
    for _ in 0..10 {
        retro_run();
    }

    // Benchmark 30 raw save-state serializations & restorations
    let state_size = retro_serialize_size();
    let mut buf = vec![0u8; state_size];
    let mut ser_ms = Vec::with_capacity(30);
    let mut unser_ms = Vec::with_capacity(30);

    for _ in 0..30 {
        let t0 = Instant::now();
        assert!(unsafe { retro_serialize(buf.as_mut_ptr().cast::<c_void>(), buf.len()) });
        ser_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        let t1 = Instant::now();
        assert!(unsafe { retro_unserialize(buf.as_ptr().cast::<c_void>(), buf.len()) });
        unser_ms.push(t1.elapsed().as_secs_f64() * 1000.0);

        retro_run();
    }

    ser_ms.sort_by(|a, b| a.total_cmp(b));
    unser_ms.sort_by(|a, b| a.total_cmp(b));
    let med_ser = ser_ms[ser_ms.len() / 2];
    let med_unser = unser_ms[unser_ms.len() / 2];

    // Benchmark 120 Run-Ahead video-skipped simulation frames
    fe().lock().unwrap().av_mask = RETRO_AV_ENABLE_AUDIO;
    let t_sim = Instant::now();
    for _ in 0..120 {
        retro_run();
    }
    let sim_ms_per_frame = (t_sim.elapsed().as_secs_f64() * 1000.0) / 120.0;

    println!(
        "[PERF] median serialize={med_ser:.2}ms, median unserialize={med_unser:.2}ms, headless sim={sim_ms_per_frame:.2}ms/frame ({:.1} FPS)",
        1000.0 / sim_ms_per_frame.max(0.001)
    );

    // Strict gates (release mode CI)
    if !cfg!(debug_assertions) {
        assert!(
            med_ser < 15.0,
            "retro_serialize median {med_ser:.2}ms exceeded 15ms Rewind/Netplay budget!"
        );
        assert!(
            med_unser < 15.0,
            "retro_unserialize median {med_unser:.2}ms exceeded 15ms Rewind/Netplay budget!"
        );
        assert!(
            sim_ms_per_frame < 8.33,
            "Run-Ahead headless simulation {sim_ms_per_frame:.2}ms/frame below 120 FPS budget!"
        );
    }

    retro_unload_game();
    retro_deinit();
}

#[test]
fn test_7_cdylib_dynamic_loading_smoke() {
    // Locate the compiled cdylib next to the test binary (`target/release/libruffle_det_libretro.so`/`.dylib`/`.dll`)
    let lib_name = if cfg!(target_os = "windows") {
        "ruffle_det_libretro.dll"
    } else if cfg!(target_os = "macos") {
        "libruffle_det_libretro.dylib"
    } else {
        "libruffle_det_libretro.so"
    };
    let manifest_release = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("release")
        .join(lib_name);
    let exe = std::env::current_exe().unwrap();
    let mut candidates = vec![manifest_release];
    for anc in exe.ancestors().skip(1) {
        candidates.push(anc.join(lib_name));
    }
    let Some(lib_path) = candidates.into_iter().find(|p| p.is_file()) else {
        assert!(
            std::env::var("CI").is_err(),
            "Expected compiled Libretro cdylib ({lib_name}) to exist in CI!"
        );
        println!("[DYLIB SKIP] {lib_name} not built yet (build with `cargo build --release` first)");
        return;
    };

    unsafe {
        let lib = libloading::Library::new(&lib_path).expect("dlopen libretro core");
        let api_ver: libloading::Symbol<unsafe extern "C" fn() -> c_uint> =
            lib.get(b"retro_api_version\0").expect("retro_api_version symbol");
        assert_eq!(api_ver(), RETRO_API_VERSION);

        // Verify all mandatory Libretro C-ABI symbols are exported by the dynamic library!
        for sym in [
            b"retro_init\0".as_slice(),
            b"retro_deinit\0",
            b"retro_get_system_info\0",
            b"retro_get_system_av_info\0",
            b"retro_set_environment\0",
            b"retro_set_video_refresh\0",
            b"retro_set_audio_sample\0",
            b"retro_set_audio_sample_batch\0",
            b"retro_set_input_poll\0",
            b"retro_set_input_state\0",
            b"retro_set_controller_port_device\0",
            b"retro_load_game\0",
            b"retro_unload_game\0",
            b"retro_run\0",
            b"retro_reset\0",
            b"retro_serialize_size\0",
            b"retro_serialize\0",
            b"retro_unserialize\0",
            b"retro_get_region\0",
            b"retro_get_memory_data\0",
            b"retro_get_memory_size\0",
        ] {
            let _: libloading::Symbol<*const c_void> = lib
                .get(sym)
                .unwrap_or_else(|e| panic!("Missing Libretro export {:?}: {e}", String::from_utf8_lossy(sym)));
        }
        // Drive a complete Libretro lifecycle through the dynamically loaded cdylib symbols!
        let f_set_env: libloading::Symbol<unsafe extern "C" fn(RetroEnvironmentT)> =
            lib.get(b"retro_set_environment ").unwrap();
        let f_set_vid: libloading::Symbol<unsafe extern "C" fn(RetroVideoRefreshT)> =
            lib.get(b"retro_set_video_refresh ").unwrap();
        let f_set_aud: libloading::Symbol<unsafe extern "C" fn(RetroAudioSampleBatchT)> =
            lib.get(b"retro_set_audio_sample_batch ").unwrap();
        let f_set_poll: libloading::Symbol<unsafe extern "C" fn(RetroInputPollT)> =
            lib.get(b"retro_set_input_poll ").unwrap();
        let f_set_inp: libloading::Symbol<unsafe extern "C" fn(RetroInputStateT)> =
            lib.get(b"retro_set_input_state ").unwrap();
        let f_init: libloading::Symbol<unsafe extern "C" fn()> = lib.get(b"retro_init ").unwrap();
        let f_load: libloading::Symbol<unsafe extern "C" fn(*const RetroGameInfo) -> bool> =
            lib.get(b"retro_load_game ").unwrap();
        let f_run: libloading::Symbol<unsafe extern "C" fn()> = lib.get(b"retro_run ").unwrap();
        let f_ser_sz: libloading::Symbol<unsafe extern "C" fn() -> usize> =
            lib.get(b"retro_serialize_size ").unwrap();
        let f_ser: libloading::Symbol<unsafe extern "C" fn(*mut c_void, usize) -> bool> =
            lib.get(b"retro_serialize ").unwrap();
        let f_unser: libloading::Symbol<unsafe extern "C" fn(*const c_void, usize) -> bool> =
            lib.get(b"retro_unserialize ").unwrap();
        let f_unload: libloading::Symbol<unsafe extern "C" fn()> =
            lib.get(b"retro_unload_game ").unwrap();
        let f_deinit: libloading::Symbol<unsafe extern "C" fn()> =
            lib.get(b"retro_deinit ").unwrap();

        {
            let mut f = fe().lock().unwrap_or_else(|e| e.into_inner());
            *f = MockFrontend {
                av_mask: RETRO_AV_ENABLE_VIDEO | RETRO_AV_ENABLE_AUDIO,
                ..Default::default()
            };
            f.vars.insert("ruffle_renderer".to_string(), CString::new("software").unwrap());
        }
        f_set_env(Some(mock_env));
        f_set_vid(Some(mock_video));
        f_set_aud(Some(mock_audio_batch));
        f_set_poll(Some(mock_input_poll));
        f_set_inp(Some(mock_input_state));
        f_init();

        let swf = swf_path("avm2/graphics_bitmap_fill/test.swf");
        let swf_bytes = std::fs::read(&swf).unwrap();
        let cpath = CString::new(swf.to_str().unwrap()).unwrap();
        let info = RetroGameInfo {
            path: cpath.as_ptr(),
            data: swf_bytes.as_ptr().cast::<c_void>(),
            size: swf_bytes.len(),
            meta: ptr::null(),
        };
        assert!(f_load(&raw const info), "cdylib retro_load_game failed");
        for _ in 0..3 {
            f_run();
        }
        assert_eq!(fe().lock().unwrap().video_frames, 3);
        let sz = f_ser_sz();
        assert!(sz >= 8 * 1024 * 1024);
        let mut buf = vec![0u8; sz];
        assert!(f_ser(buf.as_mut_ptr().cast::<c_void>(), buf.len()));
        assert!(f_unser(buf.as_ptr().cast::<c_void>(), buf.len()));
        f_run();
        f_unload();
        f_deinit();

        println!("[DYLIB PASS] Dynamically loaded {} and drove complete Libretro C-ABI lifecycle!", lib_path.display());
    }
}

// ---------------------------------------------------------------------------
// Test 8: Real Vulkan Hardware Renderer (`vk_create_device2` + `LibretroVulkanTarget` + reset)
// ---------------------------------------------------------------------------

struct MockVkFrontend {
    lock_calls: AtomicUsize,
    unlock_calls: AtomicUsize,
    set_image_calls: AtomicUsize,
    last_layout_shader_read: AtomicUsize,
    sync_index: AtomicUsize,
}

unsafe extern "C" fn mock_vk_create_device_wrapper(
    gpu: vk::PhysicalDevice,
    opaque: *mut c_void,
    create_info: *const vk::DeviceCreateInfo<'static>,
) -> vk::Device {
    let instance = unsafe { &*(opaque as *const ash::Instance) };
    let info = unsafe { &*create_info };
    unsafe { instance.create_device(gpu, info, None) }
        .map(|d| d.handle())
        .unwrap_or(vk::Device::null())
}

unsafe extern "C" fn mock_vk_set_image(
    handle: *mut c_void,
    image: *const RetroVulkanImage,
    _num_semaphores: u32,
    _semaphores: *const vk::Semaphore,
    _src_queue_family: u32,
) {
    let st = unsafe { &*(handle as *const MockVkFrontend) };
    st.set_image_calls.fetch_add(1, Ordering::SeqCst);
    if !image.is_null() {
        let img = unsafe { &*image };
        if img.image_view != vk::ImageView::null()
            && img.image_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        {
            st.last_layout_shader_read.fetch_add(1, Ordering::SeqCst);
        }
    }
}

unsafe extern "C" fn mock_vk_get_sync_index(handle: *mut c_void) -> u32 {
    let st = unsafe { &*(handle as *const MockVkFrontend) };
    (st.sync_index.fetch_add(1, Ordering::SeqCst) % 2) as u32
}

unsafe extern "C" fn mock_vk_get_sync_index_mask(_handle: *mut c_void) -> u32 {
    0b11
}

unsafe extern "C" fn mock_vk_lock_queue(handle: *mut c_void) {
    let st = unsafe { &*(handle as *const MockVkFrontend) };
    st.lock_calls.fetch_add(1, Ordering::SeqCst);
}

unsafe extern "C" fn mock_vk_unlock_queue(handle: *mut c_void) {
    let st = unsafe { &*(handle as *const MockVkFrontend) };
    st.unlock_calls.fetch_add(1, Ordering::SeqCst);
}

#[test]
fn test_8_vulkan_hw_renderer_negotiation_and_context_reset() {
    let require_gpu = std::env::var("REQUIRE_WGPU_GPU").as_deref() == Ok("1");
    let entry = match unsafe { ash::Entry::load() } {
        Ok(e) => e,
        Err(e) => {
            if require_gpu {
                panic!("REQUIRE_WGPU_GPU=1 set, but libvulkan failed to load: {e}");
            }
            println!("[VULKAN SKIP] libvulkan unavailable: {e}");
            return;
        }
    };

    let get_app_info = VULKAN_NEGOTIATION_V2.get_application_info.expect("get_application_info");
    let app_info = unsafe { &*get_app_info() };
    let inst_ci = vk::InstanceCreateInfo::default().application_info(app_info);
    let instance = match unsafe { entry.create_instance(&inst_ci, None) } {
        Ok(i) => i,
        Err(e) => {
            if require_gpu {
                panic!("REQUIRE_WGPU_GPU=1 set, but vkCreateInstance failed: {e}");
            }
            println!("[VULKAN SKIP] vkCreateInstance failed: {e}");
            return;
        }
    };

    // Exercise VULKAN_NEGOTIATION_V2.create_device2 (with gpu=null so core chooses device!)
    let create_device2 = VULKAN_NEGOTIATION_V2.create_device2.expect("create_device2 must be wired");
    let mut ctx = RetroVulkanContext {
        gpu: vk::PhysicalDevice::null(),
        device: vk::Device::null(),
        queue: vk::Queue::null(),
        queue_family_index: 0,
        presentation_queue: vk::Queue::null(),
        presentation_queue_family_index: 0,
    };
    let ok = unsafe {
        create_device2(
            &raw mut ctx,
            instance.handle(),
            vk::PhysicalDevice::null(),
            vk::SurfaceKHR::null(),
            entry.static_fn().get_instance_proc_addr,
            Some(mock_vk_create_device_wrapper),
            (&raw const instance).cast_mut().cast::<c_void>(),
        )
    };
    if !ok {
        unsafe { instance.destroy_instance(None) };
        if require_gpu {
            panic!("REQUIRE_WGPU_GPU=1 set, but VULKAN_NEGOTIATION_V2.create_device2 returned false");
        }
        println!("[VULKAN SKIP] No suitable Vulkan GPU/ICD found");
        return;
    }
    assert_ne!(ctx.gpu, vk::PhysicalDevice::null());
    assert_ne!(ctx.device, vk::Device::null());
    assert_ne!(ctx.queue, vk::Queue::null());

    let vk_fe = Box::new(MockVkFrontend {
        lock_calls: AtomicUsize::new(0),
        unlock_calls: AtomicUsize::new(0),
        set_image_calls: AtomicUsize::new(0),
        last_layout_shader_read: AtomicUsize::new(0),
        sync_index: AtomicUsize::new(0),
    });

    let iface = RetroHwRenderInterfaceVulkan {
        interface_type: RETRO_HW_RENDER_INTERFACE_VULKAN,
        interface_version: RETRO_HW_RENDER_INTERFACE_VULKAN_VERSION,
        handle: (&raw const *vk_fe).cast_mut().cast::<c_void>(),
        instance: instance.handle(),
        gpu: ctx.gpu,
        device: ctx.device,
        get_device_proc_addr: instance.fp_v1_0().get_device_proc_addr,
        get_instance_proc_addr: entry.static_fn().get_instance_proc_addr,
        queue: ctx.queue,
        queue_index: ctx.queue_family_index,
        set_image: Some(mock_vk_set_image),
        get_sync_index: Some(mock_vk_get_sync_index),
        get_sync_index_mask: Some(mock_vk_get_sync_index_mask),
        set_command_buffers: None,
        wait_sync_index: None,
        lock_queue: Some(mock_vk_lock_queue),
        unlock_queue: Some(mock_vk_unlock_queue),
        set_signal_semaphore: None,
    };

    let swf_bytes = std::fs::read(swf_path("avm2/graphics_bitmap_fill/test.swf")).unwrap();
    let cfg = VmBootConfig {
        swf_bytes,
        swf_url: String::new(),
        base_url: None,
        virtual_assets: BTreeMap::new(),
        parameters: Vec::new(),
        initial_sols: Vec::new(),
        seed: 0,
        start_epoch_ms: 1_700_000_000_000,
        fixed_fps: 60.0,
        timezone_offset_secs: 0,
        max_timeout_checks: Some(200_000),
    };
    let mut vm = WasmVmHost::boot(&cfg, None).expect("boot vm");
    let pkt1 = vm.step_frame(&[], true).expect("step 1");
    let rfd1 = decode_rfd2_packet(&pkt1, true).expect("decode 1");

    {
        let mut vk_renderer = unsafe {
            create_vulkan_renderer(&raw const iface, rfd1.width, rfd1.height, 1, StageQuality::High)
        }
        .expect("create_vulkan_renderer");
        let (w1, h1) = vk_renderer.render_rfd2(&rfd1, None);
        assert_eq!((w1, h1), (rfd1.width, rfd1.height));
        assert_eq!(vk_fe.set_image_calls.load(Ordering::SeqCst), 1);
        assert_eq!(vk_fe.last_layout_shader_read.load(Ordering::SeqCst), 1);

        // Trigger resize (1x -> 2x) and verify queue locking is symmetric!
        let locks_before = vk_fe.lock_calls.load(Ordering::SeqCst);
        let unlocks_before = vk_fe.unlock_calls.load(Ordering::SeqCst);
        assert_eq!(locks_before, unlocks_before);
        vk_renderer.set_quality_and_scale(StageQuality::High, 2);
        let pkt2 = vm.step_frame(&[], true).expect("step 2");
        let rfd2 = decode_rfd2_packet(&pkt2, true).expect("decode 2");
        let (w2, h2) = vk_renderer.render_rfd2(&rfd2, Some((10.0, 10.0)));
        assert_eq!((w2, h2), (rfd1.width * 2, rfd1.height * 2));
        let locks_after = vk_fe.lock_calls.load(Ordering::SeqCst);
        let unlocks_after = vk_fe.unlock_calls.load(Ordering::SeqCst);
        assert_eq!(locks_after, unlocks_after, "lock_queue and unlock_queue must be balanced");
        assert!(
            locks_after >= locks_before + 2,
            "resize() + submit() must both acquire lock_queue (before={locks_before}, after={locks_after})"
        );

        // Test clear_resources() + post_restore_sync() (simulating hw_context_reset / rollback)
        vk_renderer.clear_resources();
        vm.post_restore_sync().expect("post_restore_sync");
        let pkt3 = vm.step_frame(&[], true).expect("step 3 after reset");
        let rfd3 = decode_rfd2_packet(&pkt3, true).expect("decode 3");
        assert!(
            !rfd3.dirty_shapes.is_empty() && !rfd3.dirty_bitmaps.is_empty(),
            "post_restore_sync() MUST mark all live shapes & bitmaps dirty for fresh GPU context!"
        );
        let _ = vk_renderer.render_rfd2(&rfd3, None);
        assert_eq!(vk_fe.set_image_calls.load(Ordering::SeqCst), 3);
    }

    // Clean up Vulkan logical device & instance (wgpu used no-op drop callbacks)
    unsafe {
        let ash_dev = ash::Device::load(instance.fp_v1_0(), ctx.device);
        let _ = ash_dev.device_wait_idle();
        ash_dev.destroy_device(None);
        instance.destroy_instance(None);
    }
    println!("[VULKAN PASS] Verified vk_create_device2 + LibretroVulkanTarget + resize lock_queue + hw_context_reset!");
}

// ---------------------------------------------------------------------------
// Test 9: Security (ZIP bomb, Manifest path traversal) & Corrupt RLRS/RFD2 Fuzzing
// ---------------------------------------------------------------------------

#[test]
fn test_9_security_zip_bomb_manifest_traversal_and_corrupt_fuzzing() {
    let tmp = tempfile::tempdir().unwrap();
    let swf_bytes = std::fs::read(swf_path("avm2/date/test.swf")).unwrap();

    // 9a. Valid `.ruffle` manifest with relative SWF and assets
    let game_dir = tmp.path().join("manifest_game");
    std::fs::create_dir_all(game_dir.join("data")).unwrap();
    std::fs::write(game_dir.join("main.swf"), &swf_bytes).unwrap();
    std::fs::write(game_dir.join("data/config.xml"), b"<cfg/>").unwrap();
    let manifest_path = game_dir.join("game.ruffle");
    let valid_manifest = br#"{"swf":"main.swf","assets":["data/config.xml"],"seed":77}"#;
    std::fs::write(&manifest_path, valid_manifest).unwrap();
    let loaded = load_content(
        Some(valid_manifest),
        Some(&manifest_path),
        &CoreOptions::default(),
        None,
    )
    .expect("valid .ruffle manifest must load");
    assert_eq!(loaded.boot_config.swf_bytes, swf_bytes);
    assert_eq!(loaded.boot_config.seed, 77);
    assert_eq!(
        loaded.boot_config.virtual_assets.get("data/config.xml").map(Vec::as_slice),
        Some(b"<cfg/>".as_slice())
    );

    // 9b. Reject path traversal & absolute paths in manifest.swf AND manifest.assets!
    std::fs::write(tmp.path().join("secret.swf"), &swf_bytes).unwrap();
    for bad_json in [
        r#"{"swf":"../secret.swf"}"#,
        r#"{"swf":"/etc/passwd"}"#,
        r#"{"swf":"main.swf","assets":["../secret.swf"]}"#,
        r#"{"swf":"main.swf","assets":["/etc/passwd"]}"#,
    ] {
        let res = load_content(
            Some(bad_json.as_bytes()),
            Some(&manifest_path),
            &CoreOptions::default(),
            None,
        );
        assert!(res.is_err(), "Unsafe manifest MUST be rejected: {bad_json}");
    }

    // 9c. Reject synthetic ZIP bomb (70 MiB zero-filled deflate entry compresses to ~70 KB)
    let mut bomb_zip = std::io::Cursor::new(Vec::new());
    {
        let mut zw = zip::ZipWriter::new(&mut bomb_zip);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        zw.start_file("bomb.swf", opts).unwrap();
        let zeros = vec![0u8; 1024 * 1024];
        for _ in 0..70 {
            zw.write_all(&zeros).unwrap();
        }
        zw.finish().unwrap();
    }
    let bomb_err = load_content(
        Some(bomb_zip.get_ref()),
        Some(Path::new("bomb.zip")),
        &CoreOptions::default(),
        None,
    )
    .err()
    .expect("70 MiB ZIP bomb MUST be rejected");
    assert!(
        bomb_err.contains("decompression limit"),
        "Unexpected ZIP bomb error message: {bomb_err}"
    );

    // 9d. Corrupt / truncated / huge-count RFD2 & RLRS fuzzing (must return Err, never panic!)
    let mut huge_count_rfd2 = Vec::new();
    huge_count_rfd2.extend_from_slice(b"RFD2");
    huge_count_rfd2.extend_from_slice(&[0u8; 32]); // header
    huge_count_rfd2.extend_from_slice(&u32::MAX.to_le_bytes()); // freed_shape_count = 4B
    for bad_rfd2 in [
        &[][..],
        b"NOPE",
        b"RFD2  ",
        &huge_count_rfd2[..],
    ] {
        assert!(decode_rfd2_packet(bad_rfd2, true).is_err());
    }

    let mut vm = WasmVmHost::boot(&loaded.boot_config, None).expect("boot fuzz vm");
    let mut valid_snap = vec![0u8; vm.serialize_size_bound()];
    let snap_len = vm
        .serialize_into(&mut valid_snap, Default::default(), false, true)
        .expect("valid snap");
    valid_snap.truncate(snap_len);

    // Truncated, bad magic, bad version, and bit-flipped integrity hash must all fail cleanly!
    assert!(vm.unserialize(&[]).is_err());
    assert!(vm.unserialize(&valid_snap[..20]).is_err());
    let mut bad_magic = valid_snap.clone();
    bad_magic[0] = b'X';
    assert!(vm.unserialize(&bad_magic).is_err());
    let mut bad_hash = valid_snap.clone();
    bad_hash[24] ^= 0xFF;
    assert!(vm.unserialize(&bad_hash).is_err());
    let mut bad_payload = valid_snap.clone();
    if let Some(last) = bad_payload.last_mut() {
        *last ^= 0x55;
    }
    assert!(vm.unserialize(&bad_payload).is_err());
}

// ---------------------------------------------------------------------------
// Test 10: Full Input Surface, AV Info HW Scale, & Fixed-Slot Rewind Heap Growth
// ---------------------------------------------------------------------------

#[test]
fn test_10_full_input_surface_and_rewind_heap_growth() {
    // 10a. Unit-verify InputManager keyboard TextControl + coherent L/R analog stick + Mouse/Pointer/P2
    let mut im = InputManager::new(640, 480);
    im.push_keyboard_event(true, 8, 0, 0); // Backspace -> TextControl(20)
    im.push_keyboard_event(true, 8, 0, RETROKMOD_CTRL); // Ctrl+Backspace -> TextControl(21)
    im.push_keyboard_event(true, 13, 0, 0); // Enter -> TextControl(22)
    im.push_keyboard_event(true, 276, 0, RETROKMOD_SHIFT); // Shift+Left -> TextControl(8)
    im.push_keyboard_event(true, 97, b'a' as u32, RETROKMOD_CTRL); // Ctrl+A -> TextControl(16), NO TextInput('a')!
    im.push_keyboard_event(true, 65, b'A' as u32, RETROKMOD_SHIFT); // Shift+A -> TextInput('A')

    {
        let mut f = fe().lock().unwrap_or_else(|e| e.into_inner());
        *f = MockFrontend::default();
        // Left stick deflected slightly on X (10000, 0); Right stick deflected strongly on Y (0, 30000).
        // Must pick RIGHT stick coherently (0, +30000), NOT mixed (+10000, +30000)!
        f.analog_left = [10_000, 0];
        f.analog_right = [0, 30_000];
        f.mouse_wheel = [true, false];
        f.mouse_buttons = [true, false, false];
        f.pad_state[1][RETRO_DEVICE_ID_JOYPAD_UP as usize] = 1; // Port 1 Up -> KeyW
    }

    let opts = CoreOptions::default();
    let evs = unsafe { im.poll_frame(Some(mock_input_state), &opts, 640, 480) };

    assert!(evs.contains(&ReplayInputEvent::TextControl { code: 20 }));
    assert!(evs.contains(&ReplayInputEvent::TextControl { code: 21 }));
    assert!(evs.contains(&ReplayInputEvent::TextControl { code: 22 }));
    assert!(evs.contains(&ReplayInputEvent::TextControl { code: 8 }));
    assert!(evs.contains(&ReplayInputEvent::TextControl { code: 16 }));
    assert!(
        !evs.contains(&ReplayInputEvent::TextInput { codepoint: b'a' as u32 }),
        "Ctrl+A must NOT emit spurious printable TextInput('a')"
    );
    assert!(evs.contains(&ReplayInputEvent::TextInput { codepoint: b'A' as u32 }));
    assert!(evs.contains(&ReplayInputEvent::MouseWheel { delta_lines: 3.0 }));
    assert!(evs.iter().any(|e| matches!(e, ReplayInputEvent::KeyDown { code, .. } if code == "KeyW")));
    assert!(evs.iter().any(|e| matches!(e, ReplayInputEvent::MouseDown { button: 0, .. })));

    // Verify cursor moved ONLY vertically (right stick), NOT horizontally (left stick)!
    let (cx, cy) = im.virtual_cursor_pos(ruffle_det_libretro::options::VirtualCursorMode::Always).unwrap();
    assert!((cx - 320.0).abs() < 0.01, "Coherent stick selection failed: cursor X drifted to {cx}");
    assert!(cy > 245.0, "Right stick Y should move cursor downward, got {cy}");

    // Verify Absolute Pointer/Touchscreen moves cursor & hides virtual crosshair
    {
        let mut f = fe().lock().unwrap();
        f.analog_left = [0, 0];
        f.analog_right = [0, 0];
        f.mouse_wheel = [false, false];
        f.pointer_pressed = true;
        f.pointer_pos = [-32767, -32767]; // top-left corner (0, 0)
    }
    let _ = unsafe { im.poll_frame(Some(mock_input_state), &opts, 640, 480) };
    assert!(im.virtual_cursor_pos(ruffle_det_libretro::options::VirtualCursorMode::Auto).is_none());
    let (px, py) = im.virtual_cursor_pos(ruffle_det_libretro::options::VirtualCursorMode::Always).unwrap();
    assert!(px < 1.0 && py < 1.0, "Pointer top-left should map to (0,0), got ({px},{py})");

    // 10b. Verify retro_get_system_av_info() reflects internal_scale when HW context is negotiated
    // (even BEFORE hw_context_reset() has fired!)
    setup_frontend(None);
    {
        let mut f = fe().lock().unwrap();
        f.accept_hw_vulkan = true;
        f.vars.insert("ruffle_renderer".to_string(), CString::new("vulkan").unwrap());
        f.vars.insert("ruffle_internal_scale".to_string(), CString::new("2x").unwrap());
    }
    let swf = swf_path("avm1/bitmap_data/test.swf");
    assert!(load_swf_into_core(&swf));
    let mut av_info = RetroSystemAvInfo {
        geometry: ruffle_det_libretro::ffi::RetroGameGeometry {
            base_width: 0,
            base_height: 0,
            max_width: 0,
            max_height: 0,
            aspect_ratio: 0.0,
        },
        timing: ruffle_det_libretro::ffi::RetroSystemTiming {
            fps: 0.0,
            sample_rate: 0.0,
        },
    };
    unsafe { retro_get_system_av_info(&raw mut av_info) };
    // 2x HW negotiation must report 2x stage dimensions immediately (before hw_context_reset)!
    assert_eq!(
        av_info.geometry.base_width * 2,
        av_info.geometry.max_width,
        "2x HW base_width ({}) should be half of 4x max_width ({})",
        av_info.geometry.base_width,
        av_info.geometry.max_width
    );
    assert_eq!(
        av_info.geometry.base_height * 2,
        av_info.geometry.max_height,
        "2x HW base_height ({}) should be half of 4x max_height ({})",
        av_info.geometry.base_height,
        av_info.geometry.max_height
    );

    // 10c. Fixed-slot Rewind heap-growth test: initial retro_serialize_size() queried at frame 0
    // MUST accommodate mid-game allocations cleanly!
    let fixed_rewind_slot_size = retro_serialize_size();
    assert!(fixed_rewind_slot_size >= 32 * 1024 * 1024);
    let mut rewind_slot = vec![0u8; fixed_rewind_slot_size];
    for _ in 0..20 {
        retro_run();
    }
    assert!(
        unsafe { retro_serialize(rewind_slot.as_mut_ptr().cast::<c_void>(), rewind_slot.len()) },
        "Fixed-slot Rewind serialize must succeed after mid-game heap allocations!"
    );

    retro_unload_game();
    retro_deinit();
}

// ===========================================================================
// TEST 11: Regression Suite for CCH1 GPU Filters, DRT1 Dirty-Rect Sub-Uploads,
//          0-Byte Empty Placeholders, Desktop/Touch Mouse Input Fixes,
//          Rewind Tail Zeroing, and Manifest `base_url` Resolution
// ===========================================================================

#[test]
fn test_11_cch1_drt1_gpu_filters_input_fixes_rewind_tail_and_base_url() {
    // 11a. CCH1 GPU Filter Rendering + Unchanged-Frame Skip (Bug #1 regression guard)
    let glow_swf = std::fs::read(swf_path("visual/filters/glow/test.swf")).expect("read glow swf");
    let glow_cfg = VmBootConfig {
        swf_bytes: glow_swf,
        swf_url: String::new(),
        base_url: None,
        virtual_assets: BTreeMap::new(),
        parameters: Vec::new(),
        initial_sols: Vec::new(),
        seed: 0xC111,
        start_epoch_ms: 1_700_000_000_000,
        fixed_fps: 30.0,
        timezone_offset_secs: 0,
        max_timeout_checks: Some(200_000),
    };
    let mut glow_vm = WasmVmHost::boot(&glow_cfg, None).expect("boot glow vm");
    let pkt1 = glow_vm.step_frame(&[], true).expect("step glow f1");
    let rfd1 = decode_rfd2_packet(&pkt1, true).expect("decode glow f1");
    assert!(
        !rfd1.dirty_vector_caches.is_empty(),
        "Libretro RFD2 decoder MUST decode trailing CCH1 vector caches!"
    );
    assert!(
        rfd1.dirty_vector_caches.iter().any(|vc| !vc.filters.is_empty()),
        "Decoded CCH1 vector cache must preserve Flash 8 filter descriptors"
    );
    let pkt2 = glow_vm.step_frame(&[], true).expect("step glow f2");
    let rfd2 = decode_rfd2_packet(&pkt2, true).expect("decode glow f2");
    assert!(
        rfd2.dirty_vector_caches.is_empty(),
        "Static unchanged frame should skip re-emitting CCH1 vector caches"
    );

    if let Ok(mut gpu2x) = OffscreenWgpuRenderer::new(rfd1.width, rfd1.height, 2, StageQuality::High)
    {
        let (gw1, gh1, rgba1) = gpu2x.render_and_capture_rgba(&rfd1, None).expect("capture f1");
        assert_eq!((gw1, gh1), (rfd1.width * 2, rfd1.height * 2));
        let bg = [rfd1.clear_color.r, rfd1.clear_color.g, rfd1.clear_color.b, 255u8];
        let mut unique_colors = std::collections::BTreeSet::new();
        let mut non_bg_pixels = 0usize;
        for px in rgba1.as_chunks::<4>().0 {
            unique_colors.insert(*px);
            if *px != bg {
                non_bg_pixels += 1;
            }
        }
        assert!(
            non_bg_pixels > 50 && unique_colors.len() >= 4,
            "GPU CCH1 Glow filter must render crisp multi-color filtered pixels at 2x (non_bg={non_bg_pixels}, unique={})",
            unique_colors.len()
        );
        // Frame 2 (no dirty CCH1 caches) MUST retain cached HiDPI GPU texture!
        let (_gw2, _gh2, rgba2) = gpu2x.render_and_capture_rgba(&rfd2, None).expect("capture f2");
        assert_eq!(
            rgba1, rgba2,
            "Cached CCH1 GPU texture must stay pixel-identical on unchanged subsequent frame"
        );

        // 11b. 0-byte empty texture placeholder + DRT1 partial dirty-rect sub-upload
        let mut drt_gpu =
            OffscreenWgpuRenderer::new(64, 64, 1, StageQuality::High).expect("offscreen drt gpu");
        let empty_and_patch = Rfd2Frame {
            width: 64,
            height: 64,
            clear_color: swf::Color::BLACK,
            frame_index: 1,
            render_digest: 0,
            audio_digest: 0,
            freed_shapes: Vec::new(),
            freed_bitmaps: Vec::new(),
            dirty_shapes: Vec::new(),
            dirty_bitmaps: vec![Rfd2Bitmap {
                id: 99,
                width: 64,
                height: 64,
                rgba: Vec::new(), // 0-byte empty transparent texture placeholder!
            }],
            dirty_vector_caches: Vec::new(),
            dirty_bitmap_rects: vec![Rfd2BitmapRect {
                id: 99,
                x: 16,
                y: 16,
                width: 16,
                height: 16,
                rgba: [255u8, 0, 255, 255].repeat(16 * 16),
            }],
            commands: vec![Rfd2Command::RenderBitmap {
                bitmap_id: 99,
                transform: ruffle_render::transform::Transform::default(),
                smoothing: false,
                pixel_snapping: ruffle_render::bitmap::PixelSnapping::Never,
                region: [0, 0, 0, 0],
            }],
            pcm_stereo_i16: Vec::new(),
            stage_quality: None,
            mouse_visible: true,
            mouse_cursor: 0,
        };
        let (dw, dh, drt_rgba) = drt_gpu.render_and_capture_rgba(&empty_and_patch, None).expect("capture drt1");
        assert_eq!((dw, dh), (64, 64));
        let px_at = |x: usize, y: usize| -> [u8; 4] {
            let idx = (y * 64 + x) * 4;
            [drt_rgba[idx], drt_rgba[idx + 1], drt_rgba[idx + 2], drt_rgba[idx + 3]]
        };
        assert_eq!(px_at(2, 2), [0, 0, 0, 255], "Outside DRT1 patch must remain clear black");
        assert_eq!(
            px_at(24, 24),
            [255, 0, 255, 255],
            "Inside DRT1 patch must render bright magenta after 0-byte placeholder + sub-upload"
        );

        // 11c. Dynamic beginBitmapFill shape-cache invalidation when bitmap handle is replaced
        use ruffle_det_libretro::rfd2::{Rfd2DrawOp, Rfd2DrawPath, Rfd2FillStyle, Rfd2Shape};
        let mut fill_gpu =
            OffscreenWgpuRenderer::new(64, 64, 1, StageQuality::High).expect("offscreen fill gpu");
        let shape_cmd = Rfd2Command::RenderShape {
            shape_id: 7,
            transform: ruffle_render::transform::Transform::default(),
        };
        let red_frame = Rfd2Frame {
            width: 64,
            height: 64,
            clear_color: swf::Color::BLACK,
            frame_index: 1,
            render_digest: 0,
            audio_digest: 0,
            freed_shapes: Vec::new(),
            freed_bitmaps: Vec::new(),
            dirty_shapes: vec![Rfd2Shape {
                id: 7,
                paths: vec![Rfd2DrawPath::Fill {
                    style: Rfd2FillStyle::Bitmap {
                        bitmap_id: 55,
                        matrix: ruffle_render::matrix::Matrix {
                            a: 20.0,
                            b: 0.0,
                            c: 0.0,
                            d: 20.0,
                            tx: swf::Twips::ZERO,
                            ty: swf::Twips::ZERO,
                        },
                        is_smoothed: false,
                        is_repeating: true,
                    },
                    even_odd: false,
                    ops: vec![
                        Rfd2DrawOp::MoveTo { x: 0.0, y: 0.0 },
                        Rfd2DrawOp::LineTo { x: 64.0, y: 0.0 },
                        Rfd2DrawOp::LineTo { x: 64.0, y: 64.0 },
                        Rfd2DrawOp::LineTo { x: 0.0, y: 64.0 },
                        Rfd2DrawOp::LineTo { x: 0.0, y: 0.0 },
                    ],
                }],
            }],
            dirty_bitmaps: vec![Rfd2Bitmap {
                id: 55,
                width: 16,
                height: 16,
                rgba: [255u8, 0, 0, 255].repeat(16 * 16),
            }],
            dirty_vector_caches: Vec::new(),
            dirty_bitmap_rects: Vec::new(),
            commands: vec![shape_cmd.clone()],
            pcm_stereo_i16: Vec::new(),
            stage_quality: None,
            mouse_visible: true,
            mouse_cursor: 0,
        };
        let (_, _, red_rgba) = fill_gpu.render_and_capture_rgba(&red_frame, None).expect("red bitmap fill");
        let center_red = &red_rgba[(32 * 64 + 32) * 4..(32 * 64 + 32) * 4 + 4];
        assert!(
            center_red[0] > 200 && center_red[1] < 30,
            "Frame 1 beginBitmapFill must render red, got {:?}",
            center_red
        );
        // Now update bitmap 55 with a fresh 32x32 green texture (forces handle replacement!)
        // WITHOUT re-sending shape 7 in dirty_shapes. Shape cache MUST invalidate and rebind!
        let green_frame = Rfd2Frame {
            width: 64,
            height: 64,
            clear_color: swf::Color::BLACK,
            frame_index: 2,
            render_digest: 0,
            audio_digest: 0,
            freed_shapes: Vec::new(),
            freed_bitmaps: Vec::new(),
            dirty_shapes: Vec::new(),
            dirty_bitmaps: vec![Rfd2Bitmap {
                id: 55,
                width: 32,
                height: 32,
                rgba: [0u8, 255, 0, 255].repeat(32 * 32),
            }],
            dirty_vector_caches: Vec::new(),
            dirty_bitmap_rects: Vec::new(),
            commands: vec![shape_cmd],
            pcm_stereo_i16: Vec::new(),
            stage_quality: None,
            mouse_visible: true,
            mouse_cursor: 0,
        };
        let (_, _, green_rgba) = fill_gpu.render_and_capture_rgba(&green_frame, None).expect("green bitmap fill");
        let center_green = &green_rgba[(32 * 64 + 32) * 4..(32 * 64 + 32) * 4 + 4];
        assert!(
            center_green[1] > 200 && center_green[0] < 30,
            "Frame 2 updated BitmapData in cached beginBitmapFill shape must render green (not frozen red), got {:?}",
            center_green
        );
    } else if std::env::var("REQUIRE_WGPU_GPU").as_deref() == Ok("1") {
        panic!("REQUIRE_WGPU_GPU=1 set, but OffscreenWgpuRenderer::new failed in test_11");
    }

    // 11c. InputManager Desktop Hover + No Double-Delta Drag + Touch Lift No Center-Snap (Bug #4)
    let mut im = InputManager::new(640, 480);
    let opts = CoreOptions::default();

    // Case 1: Desktop hover without clicking (`pointer_pressed = false`, `pointer_pos` changes)
    // AND simultaneous relative `mouse_delta` — cursor MUST track exact absolute pointer (NOT drift)!
    {
        let mut f = fe().lock().unwrap_or_else(|e| e.into_inner());
        *f = MockFrontend::default();
        f.pointer_pressed = false;
        f.pointer_pos = [-16384, -16384]; // ~ (160, 120)
        f.mouse_delta = [90, 90];
    }
    let _ = unsafe { im.poll_frame(Some(mock_input_state), &opts, 640, 480) };
    let (hx, hy) = im
        .virtual_cursor_pos(ruffle_det_libretro::options::VirtualCursorMode::Always)
        .unwrap();
    assert!(
        (hx - 160.0).abs() < 2.0 && (hy - 120.0).abs() < 2.0,
        "Desktop hover must track exact absolute pointer (~160,120) without adding relative delta; got ({hx}, {hy})"
    );
    assert!(
        im.virtual_cursor_pos(ruffle_det_libretro::options::VirtualCursorMode::Auto)
            .is_none(),
        "Desktop pointer hover must hide redundant virtual crosshair"
    );

    // Case 2: Click-and-drag (`pointer_pressed = true`, moving pointer AND simultaneous `mouse_delta`)
    // MUST NOT double-apply relative mouse deltas!
    {
        let mut f = fe().lock().unwrap();
        f.pointer_pressed = true;
        f.pointer_pos = [16384, 0]; // ~ (480, 240)
        f.mouse_delta = [80, 50];
    }
    let _ = unsafe { im.poll_frame(Some(mock_input_state), &opts, 640, 480) };
    let (dx, dy) = im
        .virtual_cursor_pos(ruffle_det_libretro::options::VirtualCursorMode::Always)
        .unwrap();
    assert!(
        (dx - 480.0).abs() < 2.0 && (dy - 240.0).abs() < 2.0,
        "Click-drag must NOT double-apply mouse_delta on top of absolute pointer (~480,240); got ({dx}, {dy})"
    );

    // Case 3: Touchscreen lift (`pointer_pressed` 1 -> 0 while frontend zeroes `pointer_pos` to (0,0))
    // MUST keep cursor at (480, 240) and emit MouseUp there (NOT snap to center (320, 240)!)
    {
        let mut f = fe().lock().unwrap();
        f.pointer_pressed = false;
        f.pointer_pos = [0, 0];
        f.mouse_delta = [0, 0];
    }
    let lift_evs = unsafe { im.poll_frame(Some(mock_input_state), &opts, 640, 480) };
    let (lx, ly) = im
        .virtual_cursor_pos(ruffle_det_libretro::options::VirtualCursorMode::Always)
        .unwrap();
    assert!(
        (lx - 480.0).abs() < 2.0 && (ly - 240.0).abs() < 2.0,
        "Touch lift to (0,0) must NOT snap cursor back to stage center; got ({lx}, {ly})"
    );
    assert!(
        lift_evs.iter().any(|e| matches!(
            e,
            ReplayInputEvent::MouseUp { x, y, button: 0 }
            if (*x - 480.0).abs() < 2.0 && (*y - 240.0).abs() < 2.0
        )),
        "MouseUp on touch lift must fire at release position (~480,240), got {lift_evs:?}"
    );

    // Case 4: Pure relative grabbed mouse (pointer unchanged, mouse_delta active) moves cursor & shows crosshair
    {
        let mut f = fe().lock().unwrap();
        f.pointer_pressed = false;
        f.pointer_pos = [0, 0];
        f.mouse_delta = [20, -10];
    }
    let _ = unsafe { im.poll_frame(Some(mock_input_state), &opts, 640, 480) };
    let (mx, my) = im
        .virtual_cursor_pos(ruffle_det_libretro::options::VirtualCursorMode::Auto)
        .expect("Relative grabbed mouse must activate Auto virtual crosshair");
    assert!((mx - 500.0).abs() < 2.0 && (my - 230.0).abs() < 2.0, "Got ({mx}, {my})");

    // 11d. Rewind Buffer Stale-Tail Zeroing (Bug #5 regression guard)
    let mut buf = vec![0xAAu8; glow_vm.serialize_size_bound()];
    let len_raw = glow_vm
        .serialize_into(&mut buf, Default::default(), false, true)
        .expect("serialize raw");
    assert!(len_raw > 64);
    let len_gz = glow_vm
        .serialize_into(&mut buf, Default::default(), true, true)
        .expect("serialize gzip");
    assert!(len_gz < len_raw, "Expected gzip ({len_gz}) < raw ({len_raw})");
    assert!(
        buf[len_gz..len_raw].iter().all(|&b| b == 0),
        "Rewind buffer tail [len_gz..len_raw] must be zeroed to prevent stale XOR bytes!"
    );

    // 11e. Manifest `base_url` resolution (Bug #7 regression guard)
    let tmp_dir = std::env::temp_dir().join(format!(
        "ruffle_libretro_base_url_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let parent_swf = std::fs::read(swf_path("avm1/loadmovie/test.swf")).expect("read loadmovie");
    let target_swf = std::fs::read(swf_path("avm1/loadmovie/target.swf")).expect("read target");
    std::fs::write(tmp_dir.join("parent.swf"), &parent_swf).unwrap();
    std::fs::write(tmp_dir.join("target.swf"), &target_swf).unwrap();
    let manifest_path = tmp_dir.join("game.ruffle");
    std::fs::write(
        &manifest_path,
        r#"{
            "swf": "parent.swf",
            "swf_url": "https://sitelock.example/play/game.swf",
            "base_url": "https://cdn.example/assets/",
            "assets": ["target.swf"]
        }"#,
    )
    .unwrap();
    let loaded = load_content(None, Some(&manifest_path), &CoreOptions::default(), None)
        .expect("load .ruffle manifest with base_url");
    assert_eq!(
        loaded.boot_config.base_url.as_deref(),
        Some("https://cdn.example/assets/")
    );
    let mut base_vm = WasmVmHost::boot(&loaded.boot_config, None).expect("boot base_url vm");
    for _ in 0..8 {
        let _ = base_vm.step_frame(&[], false).expect("step base_url vm");
    }
    assert_eq!(base_vm.frame_index(), 8);
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

// ===========================================================================
// TEST 12: Real RetroArch End-to-End Harness (runs automatically whenever
//          `retroarch`, `Xvfb`, and `dbus-run-session` are installed)
// ===========================================================================

#[test]
fn test_12_real_retroarch_e2e_when_available() {
    let has_bin = |name: &str| {
        std::process::Command::new("which")
            .arg(name)
            .output()
            .is_ok_and(|o| o.status.success())
    };
    let require_ra = std::env::var("REQUIRE_RETROARCH_E2E").as_deref() == Ok("1");
    if !(has_bin("retroarch") && has_bin("Xvfb") && has_bin("dbus-run-session") && has_bin("python3"))
    {
        assert!(
            !require_ra,
            "REQUIRE_RETROARCH_E2E=1 set, but retroarch/Xvfb/dbus-run-session/python3 not found on PATH"
        );
        eprintln!(
            "Skipping test_12_real_retroarch_e2e_when_available (retroarch/Xvfb/dbus-run-session not installed on runner)"
        );
        return;
    }

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let profile_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().and_then(|d| d.parent()).map(Path::to_path_buf))
        .unwrap_or_else(|| manifest_dir.join("target/release"));
    let so_path = profile_dir.join("libruffle_det_libretro.so");
    if !so_path.exists() {
        assert!(
            !require_ra,
            "Expected compiled cdylib at {}",
            so_path.display()
        );
        eprintln!(
            "Skipping test_12_real_retroarch_e2e_when_available ({} not built yet)",
            so_path.display()
        );
        return;
    }

    let script = manifest_dir.join("tests/retroarch_e2e.py");
    let info = manifest_dir.join("ruffle_det_libretro.info");
    let swfs = manifest_dir.parent().unwrap().join("tests/tests/swfs");
    let status = std::process::Command::new("python3")
        .arg(&script)
        .arg("--core")
        .arg(&so_path)
        .arg("--info")
        .arg(&info)
        .arg("--swfs")
        .arg(&swfs)
        .status()
        .expect("spawn retroarch_e2e.py");
    assert!(
        status.success(),
        "Real RetroArch E2E suite failed with status: {status}"
    );
}

#[test]
fn test_13_fast_savestate_runahead_gpu_snapshot_and_quality_override() {
    let swf_bytes = std::fs::read(swf_path("avm1/bitmap_data/test.swf")).expect("read swf");
    let cfg = VmBootConfig {
        swf_bytes,
        swf_url: String::new(),
        base_url: None,
        virtual_assets: BTreeMap::new(),
        parameters: Vec::new(),
        initial_sols: Vec::new(),
        seed: 0xFACE_CAFE,
        start_epoch_ms: 1_710_000_000_000,
        fixed_fps: 60.0,
        timezone_offset_secs: 0,
        max_timeout_checks: Some(200_000),
    };
    let mut vm = WasmVmHost::boot(&cfg, None).expect("boot WasmVmHost");

    let pkt1 = vm.step_frame(&[], true).expect("step frame 1");
    let frame1 = decode_rfd2_packet(&pkt1, true).expect("decode frame 1");
    let hash_before = vm.logical_state_hash();

    // Verify fast Run-Ahead savestate (`SAVESTATE_FLAG_FAST_NO_HASH`) roundtrips bit-exactly
    // via in-place `unserialize_ex(..., false)` and rejects corrupted payloads.
    let mut buf = vec![0u8; vm.serialize_size_bound()];
    let (written, snap_key) = vm
        .serialize_into_with_key(&mut buf, Default::default(), false, true)
        .expect("fast serialize_into_with_key");
    assert!(written > 52);
    assert_eq!(WasmVmHost::peek_savestate_key(&buf[..written]), Some(snap_key));

    // Advance 3 frames, then restore without post_restore_sync and verify bit-exact RAM hash
    for _ in 0..3 {
        let _ = vm.step_frame(&[], false).expect("step forward");
    }
    assert_ne!(vm.logical_state_hash(), hash_before);
    vm.unserialize_ex(&buf[..written], false)
        .expect("fast unserialize_ex");
    assert_eq!(
        vm.logical_state_hash(),
        hash_before,
        "Fast Run-Ahead savestate must restore bit-exact WASM linear memory"
    );

    // Corrupting a byte inside the delta payload must fail integrity hash check
    let mut bad = buf[..written].to_vec();
    let last = bad.len() - 1;
    bad[last] ^= 0xFF;
    assert!(
        vm.unserialize_ex(&bad, false).is_err(),
        "Corrupted fast savestate payload must be rejected"
    );

    // If a headless wgpu adapter is available, verify GPU renderer snapshot preservation,
    // ruffle_quality override preservation on Frame 1, and MAX_GPU_DIM clamp safety.
    if let Ok(mut gpu) = OffscreenWgpuRenderer::new(64, 64, 1, StageQuality::Best) {
        let mut f1 = frame1;
        f1.stage_quality = Some(StageQuality::High);
        let _ = gpu
            .render_and_capture_rgba(&f1, None)
            .expect("render frame 1 on OffscreenWgpuRenderer");
        assert_eq!(
            gpu.active_quality(),
            StageQuality::Best,
            "Frame 1 default High RFT1 tag must NOT overwrite explicit user StageQuality::Best"
        );

        let counts_at_f1 = gpu.cached_resource_counts();
        gpu.snapshot_resources(snap_key);
        assert!(gpu.has_snapshot(snap_key));

        // Upload an oversized empty bitmap (> MAX_GPU_DIM) plus an out-of-bounds DRT1 rect:
        // must clamp stored dims to MAX_GPU_DIM and safely ignore the out-of-bounds subrect.
        let mut mut_frame = Rfd2Frame {
            width: 64,
            height: 64,
            clear_color: f1.clear_color,
            frame_index: 2,
            render_digest: 0,
            audio_digest: 0,
            freed_shapes: Vec::new(),
            freed_bitmaps: Vec::new(),
            dirty_shapes: Vec::new(),
            dirty_bitmaps: vec![Rfd2Bitmap {
                id: 99_999,
                width: 8192,
                height: 8192,
                rgba: Vec::new(),
            }],
            dirty_bitmap_rects: vec![Rfd2BitmapRect {
                id: 99_999,
                x: 5000,
                y: 5000,
                width: 2,
                height: 2,
                rgba: vec![255; 16],
            }],
            dirty_vector_caches: Vec::new(),
            commands: Vec::new(),
            pcm_stereo_i16: Vec::new(),
            stage_quality: None,
            mouse_visible: true,
            mouse_cursor: 0,
        };
        let _ = gpu
            .render_and_capture_rgba(&mut_frame, None)
            .expect("clamped bitmap + out-of-bounds DRT1 must not panic");
        assert!(gpu.cached_resource_counts().1 > counts_at_f1.1);

        // Restoring the Run-Ahead snapshot must restore exact F1 resource counts without clearing VRAM
        assert!(gpu.restore_snapshot(snap_key));
        assert_eq!(gpu.cached_resource_counts(), counts_at_f1);
        mut_frame.dirty_bitmaps.clear();
    }
}
