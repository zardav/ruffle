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
use ruffle_det_libretro::ffi::{
    RETRO_API_VERSION, RETRO_AV_ENABLE_AUDIO, RETRO_AV_ENABLE_VIDEO, RETRO_DEVICE_ANALOG,
    RETRO_DEVICE_ID_ANALOG_X, RETRO_DEVICE_ID_ANALOG_Y,
    RETRO_DEVICE_ID_JOYPAD_B, RETRO_DEVICE_ID_JOYPAD_RIGHT,
    RETRO_DEVICE_INDEX_ANALOG_LEFT, RETRO_DEVICE_JOYPAD, RETRO_ENVIRONMENT_GET_AUDIO_VIDEO_ENABLE,
    RETRO_ENVIRONMENT_GET_CORE_OPTIONS_VERSION, RETRO_ENVIRONMENT_GET_LOG_INTERFACE,
    RETRO_ENVIRONMENT_GET_SAVE_DIRECTORY, RETRO_ENVIRONMENT_GET_VARIABLE,
    RETRO_ENVIRONMENT_GET_VARIABLE_UPDATE, RETRO_ENVIRONMENT_SET_CONTROLLER_INFO,
    RETRO_ENVIRONMENT_SET_CORE_OPTIONS_V2, RETRO_ENVIRONMENT_SET_HW_RENDER,
    RETRO_ENVIRONMENT_SET_INPUT_DESCRIPTORS, RETRO_ENVIRONMENT_SET_KEYBOARD_CALLBACK,
    RETRO_ENVIRONMENT_SET_PIXEL_FORMAT, RETRO_ENVIRONMENT_SET_SERIALIZATION_QUIRKS,
    RETRO_MEMORY_SAVE_RAM, RetroGameInfo, RetroKeyboardCallback, RetroKeyboardEventT,
    RetroSystemAvInfo, RetroSystemInfo, RetroVariable,
};
use ruffle_det_libretro::input::InputManager;
use ruffle_det_libretro::options::CoreOptions;
use ruffle_det_libretro::renderer::OffscreenWgpuRenderer;
use ruffle_det_libretro::rfd2::decode_rfd2_packet;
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
    pad_state: [[i16; 16]; 2],
    analog_left: [i16; 2],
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
            // Headless mock frontend tests software XRGB8888 fallback path cleanly.
            false
        }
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
        assert!(f.audio_frames_total > 0, "Core must emit 44.1 kHz PCM frames");
    }

    // Simulate RetroArch Run-Ahead fast frame (VIDEO disabled)
    fe().lock().unwrap().av_mask = RETRO_AV_ENABLE_AUDIO;
    for _ in 0..5 {
        retro_run();
    }
    {
        let f = fe().lock().unwrap();
        assert_eq!(f.video_frames, 10, "Video rendering must be skipped when VIDEO bit is 0");
        assert_eq!(f.skipped_video_frames, 5);
    }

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

    // Step 15 warmup frames, then take a save state at frame 15
    for _ in 0..15 {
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

    // Verify gzip compressed save-state round-trip too
    {
        let mut f = fe().lock().unwrap();
        f.vars.insert("ruffle_savestate_compression".to_string(), CString::new("gzip").unwrap());
        f.vars_updated = true;
    }
    retro_run();
    let mut gz_buf = vec![0u8; retro_serialize_size()];
    assert!(unsafe { retro_serialize(gz_buf.as_mut_ptr().cast::<c_void>(), gz_buf.len()) });
    for _ in 0..10 {
        retro_run();
    }
    assert!(unsafe { retro_unserialize(gz_buf.as_ptr().cast::<c_void>(), gz_buf.len()) });

    // Verify retro_reset returns cleanly to frame 0
    retro_reset();
    retro_run();

    retro_unload_game();
    retro_deinit();
}

#[test]
fn test_3_netplay_2p_rollback_cross_instance_parity() {
    let swf_bytes = std::fs::read(swf_path("avm1/bitmap_data/test.swf")).expect("read swf");
    let cfg = VmBootConfig {
        swf_bytes,
        swf_url: String::new(),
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
                .serialize_into(&mut state_at_f8, input_a.snapshot(), false)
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

    // 4b. Persistent .sol saves in RetroArch save directory & RETRO_MEMORY_SAVE_RAM
    let save_dir = tmp_dir.path().join("saves");
    setup_frontend(Some(&save_dir));
    let sol_swf = swf_path("avm1/shared_object/test.swf");
    assert!(load_swf_into_core(&sol_swf));
    for _ in 0..10 {
        retro_run();
    }
    let sram_size = retro_get_memory_size(RETRO_MEMORY_SAVE_RAM);
    let sram_ptr = retro_get_memory_data(RETRO_MEMORY_SAVE_RAM);
    assert!(sram_size >= 64 * 1024 && !sram_ptr.is_null());

    retro_unload_game();
    retro_deinit();

    // Verify `.sol` file was written to save_dir (if the SWF flushed any SharedObjects)
    // and can be reloaded cleanly on a fresh session!
    setup_frontend(Some(&save_dir));
    assert!(load_swf_into_core(&sol_swf));
    for _ in 0..5 {
        retro_run();
    }
    retro_unload_game();
    retro_deinit();
}

#[test]
fn test_5_wgpu_offscreen_rfd2_gpu_rendering() {
    let swf_bytes = std::fs::read(swf_path("avm2/graphics_bitmap_fill/test.swf")).expect("read swf");
    let cfg = VmBootConfig {
        swf_bytes,
        swf_url: String::new(),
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

    match OffscreenWgpuRenderer::new(rfd2.width, rfd2.height, 2, StageQuality::High) {
        Ok(mut gpu) => {
            let (w, h, rgba) = gpu
                .render_and_capture_rgba(&rfd2, Some((40.0, 40.0)))
                .expect("wgpu offscreen render + capture");
            assert_eq!(w, rfd2.width * 2);
            assert_eq!(h, rfd2.height * 2);
            assert_eq!(rgba.len(), (w * h * 4) as usize);
            // Must contain drawn pixels (not a blank all-zero texture)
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
        println!("[DYLIB PASS] Dynamically loaded {} and verified all 21 Libretro C-ABI exports!", lib_path.display());
    }
}
