//! Tier 1 curated real-SWF determinism matrix over in-repo Flash SWFs (`tests/tests/swfs/`).
//!
//! Covers every major Ruffle + `det-vm` subsystem with real bytecode and real assets:
//! AVM1/AVM2 core, Date/RNG/Dictionary, SharedObject, EditText (`TextInput` + `TextControl`),
//! Mouse/Buttons/Keyboard, Audio mixing, BitmapData/SoftCanvas/Filters, Blends/Masks/Gradients,
//! Multi-SWF `virtualAssets` & Mixed AVM, XML/NetStream/PixelBender/Stage3D fallback, and
//! multi-MB stress acid SWFs.

use ruffle_core::DeterministicConfig;
use ruffle_det_vm::format::{ReplayEnvelope, ReplayInputEvent, format_hex_u64, xxhash64};
use ruffle_det_vm::vm::{DEFAULT_WASM_BUILD_ID, DeterministicVm};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

struct SwfCase {
    rel_path: &'static str,
    frames: u32,
    expect_nonzero_audio: bool,
    load_siblings: bool,
    expect_nonzero_traces: bool,
}

const TIER1_SWFS: &[SwfCase] = &[
    // AVM1 & AVM2 Core + Time / Date / RNG / Dictionary / Large Vector
    SwfCase { rel_path: "from_gnash/actionscript.all/Date-v8/test.swf", frames: 24, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "from_gnash/misc-ming.all/getTimer_test/test.swf", frames: 24, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "avm1/array_sort_random/test.swf", frames: 24, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "avm2/array_sort_random/test.swf", frames: 24, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "avm2/dictionary_foreach/test.swf", frames: 24, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "from_avmplus/as3/Vector/initializer_large_vector/test.swf", frames: 16, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    // SharedObject (.sol)
    SwfCase { rel_path: "avm2/shared_object/test.swf", frames: 24, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "from_shumway/flash_net_SharedObject/test.swf", frames: 24, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    // EditText & Keyboard / TextControl
    SwfCase { rel_path: "avm2/textfield_input_events/test.swf", frames: 30, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "avm2/edittext_mouse_selection/test.swf", frames: 30, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "from_gnash/actionscript.all/TextField-v8/test.swf", frames: 24, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "from_shumway/acid/acid-textfield/test.swf", frames: 20, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    // Mouse, Buttons & Keyboard
    SwfCase { rel_path: "from_gnash/misc-ming.all/ButtonEventsTest/test.swf", frames: 30, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "from_gnash/misc-ming.all/key_event_test/test.swf", frames: 30, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "from_shumway/bitmapbuttons/test.swf", frames: 24, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    // Audio (Stream, Multi-Sound, Mixing)
    SwfCase { rel_path: "audio/stream_incomplete_loop/test.swf", frames: 30, expect_nonzero_audio: true, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "avm2/audio_computespectrum/test.swf", frames: 60, expect_nonzero_audio: true, load_siblings: false , expect_nonzero_traces: true },
    SwfCase { rel_path: "avm2/sound_load_multiple/test.swf", frames: 30, expect_nonzero_audio: false, load_siblings: true , expect_nonzero_traces: false },
    SwfCase { rel_path: "from_gnash/actionscript.all/Sound-v8/test.swf", frames: 24, expect_nonzero_audio: false, load_siblings: true , expect_nonzero_traces: false },
    // BitmapData, SoftCanvas & Filters
    SwfCase { rel_path: "avm2/bitmapdata_copychannel/test.swf", frames: 20, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "avm2/bitmapdata_accuracy/test.swf", frames: 20, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "avm2/bitmapdata_pixeldissolve/test.swf", frames: 20, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "avm1/bitmap_data_thorough/pixelDissolve/test.swf", frames: 20, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "from_gnash/misc-ming.all/BitmapDataDraw/test.swf", frames: 20, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "visual/cache_as_bitmap/cab_mask_alpha/test.swf", frames: 16, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "visual/cache_as_bitmap/cab_mask_filters/test.swf", frames: 16, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    // Blends, Masks, Gradients & Heavy Vector
    SwfCase { rel_path: "from_shumway/acid/acid-blend/test.swf", frames: 12, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "from_shumway/acid/acid-blend-2/test.swf", frames: 12, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "from_shumway/acid/acid-color/test.swf", frames: 12, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "from_gnash/misc-ming.all/masks_test/test.swf", frames: 20, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "visual/simple_shapes/heavy_tesselation/test.swf", frames: 12, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "from_gnash/misc-ming.all/matrix_test/test.swf", frames: 20, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    // Multi-SWF / Virtual Assets / Mixed AVM
    SwfCase { rel_path: "from_gnash/misc-ming.all/loading/loadMovieTest/test.swf", frames: 24, expect_nonzero_audio: false, load_siblings: true , expect_nonzero_traces: false },
    SwfCase { rel_path: "avm2/large_preload_from_bytes/test.swf", frames: 16, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "mixed_avm/avm2_loads_avm1_events/test.swf", frames: 24, expect_nonzero_audio: false, load_siblings: true , expect_nonzero_traces: false },
    SwfCase { rel_path: "mixed_avm/avm2_loads_avm1/test.swf", frames: 24, expect_nonzero_audio: false, load_siblings: true , expect_nonzero_traces: false },
    // XML / NetStream / PixelBender / Stage3D Fallback
    SwfCase { rel_path: "from_gnash/actionscript.all/XML-v8/test.swf", frames: 20, expect_nonzero_audio: false, load_siblings: true , expect_nonzero_traces: false },
    SwfCase { rel_path: "from_gnash/misc-ming.all/NetStream-SquareTest/test.swf", frames: 20, expect_nonzero_audio: false, load_siblings: true , expect_nonzero_traces: false },
    SwfCase { rel_path: "avm2/pixelbender_effect_glassDisplace/test.swf", frames: 12, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "avm2/away3d_advanced_shallow_water_demo/test.swf", frames: 12, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    SwfCase { rel_path: "stage3d/draw_to_bitmap_data_unconfigured/test.swf", frames: 16, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
    // Platform-Fingerprint & Core Nondeterminism-Prone APIs
    // (Capabilities, Crypto RNG, Font enumeration, describeType, AVM2 Date/Timers, SOLs, Clipboard)
    SwfCase { rel_path: "avm1/capabilities_resolution/test.swf", frames: 12, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: true },
    SwfCase { rel_path: "avm2/capabilities_resolution/test.swf", frames: 12, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: true },
    SwfCase { rel_path: "from_gnash/actionscript.all/System-v8/test.swf", frames: 16, expect_nonzero_audio: false, load_siblings: true , expect_nonzero_traces: true },
    SwfCase { rel_path: "avm2/generate_random_bytes/test.swf", frames: 12, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: true },
    SwfCase { rel_path: "avm2/font_enumeratefonts_order/test.swf", frames: 16, expect_nonzero_audio: false, load_siblings: true , expect_nonzero_traces: true },
    SwfCase { rel_path: "avm2/describe_type_basic/test.swf", frames: 12, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: true },
    SwfCase { rel_path: "avm2/describe_type_json/test.swf", frames: 12, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: true },
    SwfCase { rel_path: "avm2/timer_tie_order/test.swf", frames: 24, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: true },
    SwfCase { rel_path: "avm2/get_timer/test.swf", frames: 20, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: true },
    SwfCase { rel_path: "avm2/date/test.swf", frames: 16, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: true },
    SwfCase { rel_path: "avm1/shared_object_serialize_typed_objects/test.swf", frames: 16, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: true },
    SwfCase { rel_path: "avm2/system_setclipboard_null/test.swf", frames: 12, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: true },
    // Heavy Stress Acid Test (3.3 MB)
    SwfCase { rel_path: "from_shumway/acid/acid-large/test.swf", frames: 10, expect_nonzero_audio: false, load_siblings: false , expect_nonzero_traces: false },
];

fn swf_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("tests/tests/swfs")
}

fn load_sibling_assets(swf_path: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut assets = BTreeMap::new();
    let Some(dir) = swf_path.parent() else {
        return assets;
    };
    let Ok(rd) = std::fs::read_dir(dir) else {
        return assets;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if !p.is_file() || p == swf_path {
            continue;
        }
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name == "test.toml"
            || name.starts_with("output")
            || name.starts_with("expected")
            || name.ends_with(".as")
            || name.ends_with(".fla")
            || name.ends_with(".md")
        {
            continue;
        }
        if let Ok(bytes) = std::fs::read(&p) {
            assets.insert(name.to_string(), bytes);
        }
    }
    assets
}

fn scripted_inputs(frame: u32) -> Vec<ReplayInputEvent> {
    match frame {
        1 => vec![
            ReplayInputEvent::FocusGained,
            ReplayInputEvent::MouseMove { x: 120.5, y: 80.25 },
            ReplayInputEvent::MouseDown { x: 120.5, y: 80.25, button: 0 },
        ],
        2 => vec![ReplayInputEvent::MouseUp { x: 120.5, y: 80.25, button: 0 }],
        3 => vec![
            ReplayInputEvent::KeyDown { code: "KeyA".into(), key: "a".into(), location: 0 },
            ReplayInputEvent::TextInput { codepoint: 'a' as u32 },
            ReplayInputEvent::TextInput { codepoint: 'b' as u32 },
            ReplayInputEvent::TextInput { codepoint: 'c' as u32 },
        ],
        4 => vec![
            ReplayInputEvent::KeyUp { code: "KeyA".into(), key: "a".into(), location: 0 },
            ReplayInputEvent::TextControl { code: 20 }, // Backspace
            ReplayInputEvent::TextControl { code: 0 },  // MoveLeft
            ReplayInputEvent::TextControl { code: 16 }, // SelectAll
            ReplayInputEvent::TextControl { code: 17 }, // Copy
            ReplayInputEvent::TextControl { code: 18 }, // Paste
            ReplayInputEvent::TextControl { code: 22 }, // Enter
        ],
        6 => vec![
            ReplayInputEvent::MouseWheel { delta_lines: -3.0 },
            ReplayInputEvent::KeyDown { code: "ArrowRight".into(), key: "ArrowRight".into(), location: 0 },
        ],
        8 => vec![
            ReplayInputEvent::KeyUp { code: "ArrowRight".into(), key: "ArrowRight".into(), location: 0 },
            ReplayInputEvent::MouseMove { x: 260.0, y: 180.0 },
        ],
        _ => Vec::new(),
    }
}

fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 2166136261;
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(16777619);
    }
    h
}

#[test]
fn tier1_real_swf_matrix_determinism_headless_save_and_replay() {
    let root = swf_root();
    let cfg = DeterministicConfig::new(0x5449_4552_0001, 1_710_000_000_000)
        .with_fixed_fps(Some(60.0))
        .with_timezone_offset_secs(-18_000)
        .with_max_timeout_checks(Some(2_000));

    for case in TIER1_SWFS {
        let path = root.join(case.rel_path);
        let swf_bytes = std::fs::read(&path)
            .unwrap_or_else(|e| panic!("Missing Tier 1 SWF {}: {e}", path.display()));
        let assets = if case.load_siblings {
            load_sibling_assets(&path)
        } else {
            BTreeMap::new()
        };

        let mut vm_a = DeterministicVm::new_with_assets(
            &swf_bytes,
            "",
            cfg,
            Vec::new(),
            assets.clone(),
            DEFAULT_WASM_BUILD_ID.into(),
            "tier1".into(),
        )
        .unwrap_or_else(|e| panic!("Boot VM A failed for {}: {e}", case.rel_path));

        let mut vm_b = DeterministicVm::new_with_assets(
            &swf_bytes,
            "",
            cfg,
            Vec::new(),
            assets.clone(),
            DEFAULT_WASM_BUILD_ID.into(),
            "tier1".into(),
        )
        .unwrap_or_else(|e| panic!("Boot VM B failed for {}: {e}", case.rel_path));

        let mut vm_headless = DeterministicVm::new_with_assets(
            &swf_bytes,
            "",
            cfg,
            Vec::new(),
            assets.clone(),
            DEFAULT_WASM_BUILD_ID.into(),
            "tier1".into(),
        )
        .unwrap_or_else(|e| panic!("Boot VM C (headless) failed for {}: {e}", case.rel_path));

        vm_a.set_capture_traces(true);
        vm_b.set_capture_traces(true);

        let mid = (case.frames / 2).max(1);
        let mut mid_save = None;

        for f in 0..case.frames {
            let evs = scripted_inputs(f);
            let is_last = f + 1 == case.frames;
            vm_a.step_frame(&evs, true);
            vm_b.step_frame(&evs, true);
            vm_headless.step_frame(&evs, is_last);

            assert_eq!(
                vm_a.logical_state_hash(),
                vm_b.logical_state_hash(),
                "[{}] Peer A vs B logical hash diverged at frame {}",
                case.rel_path,
                f + 1
            );
            assert_eq!(
                vm_a.logical_state_hash(),
                vm_headless.logical_state_hash(),
                "[{}] Rendered vs headless logical hash diverged at frame {}",
                case.rel_path,
                f + 1
            );

            if f + 1 == mid {
                mid_save = Some(
                    vm_a.export_save_state_envelope(None, 0, None)
                        .expect("export mid save"),
                );
            }
        }

        let (_, _, rgba_a) = vm_a.render_frame_rgba();
        let (_, _, rgba_b) = vm_b.render_frame_rgba();
        let (_, _, rgba_h) = vm_headless.render_frame_rgba();
        assert_eq!(rgba_a, rgba_b, "[{}] Peer A vs B RGBA diverged", case.rel_path);
        assert_eq!(
            rgba_a, rgba_h,
            "[{}] Rendered vs headless RGBA diverged",
            case.rel_path
        );
        assert_eq!(
            vm_a.last_render_digest(),
            vm_b.last_render_digest(),
            "[{}] Peer A vs B render digest diverged",
            case.rel_path
        );
        assert_eq!(
            vm_a.last_audio_digest(),
            vm_b.last_audio_digest(),
            "[{}] Peer A vs B audio digest diverged",
            case.rel_path
        );
        assert_eq!(
            vm_a.export_sols(),
            vm_b.export_sols(),
            "[{}] Peer A vs B SOLs diverged",
            case.rel_path
        );
        let traces_a = vm_a.drain_traces();
        let traces_b = vm_b.drain_traces();
        assert_eq!(
            traces_a,
            traces_b,
            "[{}] Peer A vs B traces diverged",
            case.rel_path
        );
        if case.expect_nonzero_traces {
            assert!(
                !traces_a.is_empty(),
                "[{}] expected non-zero ActionScript traces for fingerprint/probe oracle",
                case.rel_path
            );
        }

        if case.expect_nonzero_audio {
            assert_ne!(
                vm_a.last_audio_digest(),
                0,
                "[{}] expected non-zero audio digest",
                case.rel_path
            );
        }

        // Layer-1 cross-version save-state recipe rebuild from midpoint
        let save_env = mid_save.expect("mid_save");
        let mut rebuilt = DeterministicVm::rebuild_from_save_state_recipe_with_assets(
            &swf_bytes,
            "",
            &save_env,
            assets.clone(),
            "upgraded-build".into(),
            "tier1-upgraded".into(),
        )
        .unwrap_or_else(|e| panic!("[{}] save rebuild failed: {e}", case.rel_path));
        rebuilt.set_max_timeout_checks(Some(2_000));
        for f in mid..case.frames {
            let evs = scripted_inputs(f);
            rebuilt.step_frame(&evs, f + 1 == case.frames);
        }
        assert_eq!(
            rebuilt.logical_state_hash(),
            vm_a.logical_state_hash(),
            "[{}] Layer-1 save-state rebuild diverged at frame {}",
            case.rel_path,
            case.frames
        );

        // RFRP replay export + full replay verification
        let replay_bytes = vm_a.export_replay_bytes().expect("export replay");
        let replay_env = ReplayEnvelope::decode(&replay_bytes).expect("decode replay");
        let mut replayed = DeterministicVm::rebuild_from_replay_with_assets(
            &swf_bytes,
            "",
            &replay_env,
            case.frames,
            assets,
            DEFAULT_WASM_BUILD_ID.into(),
            "tier1".into(),
        )
        .unwrap_or_else(|e| panic!("[{}] replay failed: {e}", case.rel_path));
        assert_eq!(
            replayed.logical_state_hash(),
            vm_a.logical_state_hash(),
            "[{}] RFRP replay diverged at frame {}",
            case.rel_path,
            case.frames
        );
        let (_, _, rgba_r) = replayed.render_frame_rgba();
        assert_eq!(rgba_r, rgba_a, "[{}] RFRP replay RGBA diverged", case.rel_path);
    }
}

#[test]
fn tier1_seed_epoch_and_timezone_sensitivity() {
    let root = swf_root();

    // RNG sensitivity (AVM2 array_sort_random)
    let rng_swf = std::fs::read(root.join("avm2/array_sort_random/test.swf")).unwrap();
    let cfg_s1 = DeterministicConfig::new(101, 1_700_000_000_000).with_fixed_fps(Some(60.0));
    let cfg_s2 = DeterministicConfig::new(202, 1_700_000_000_000).with_fixed_fps(Some(60.0));
    let mut vm1 = DeterministicVm::new(&rng_swf, "", cfg_s1, Vec::new(), "b".into(), "c".into()).unwrap();
    let mut vm2 = DeterministicVm::new(&rng_swf, "", cfg_s2, Vec::new(), "b".into(), "c".into()).unwrap();
    for _ in 0..10 {
        vm1.step_frame(&[], false);
        vm2.step_frame(&[], false);
    }
    assert_ne!(vm1.logical_state_hash(), vm2.logical_state_hash());

    // Date / Timezone sensitivity (avm1/date prints explicit GMT+HHMM offsets)
    let date_swf = std::fs::read(root.join("avm1/date/test.swf")).unwrap();
    let cfg_tz1 = DeterministicConfig::new(7, 1_700_000_000_000)
        .with_fixed_fps(Some(60.0))
        .with_timezone_offset_secs(0);
    let cfg_tz2 = DeterministicConfig::new(7, 1_700_000_000_000)
        .with_fixed_fps(Some(60.0))
        .with_timezone_offset_secs(32_400); // UTC+9
    let mut d1 = DeterministicVm::new(&date_swf, "", cfg_tz1, Vec::new(), "b".into(), "c".into()).unwrap();
    let mut d2 = DeterministicVm::new(&date_swf, "", cfg_tz2, Vec::new(), "b".into(), "c".into()).unwrap();
    d1.set_capture_traces(true);
    d2.set_capture_traces(true);
    for _ in 0..4 {
        d1.step_frame(&[], false);
        d2.step_frame(&[], false);
    }
    let t1 = d1.drain_traces();
    let t2 = d2.drain_traces();
    assert!(!t1.is_empty(), "avm1/date should emit traces");
    assert!(
        t1.iter().any(|l| l.contains("GMT+0000")),
        "expected GMT+0000 in UTC traces: {:?}",
        &t1[..t1.len().min(5)]
    );
    assert!(
        t2.iter().any(|l| l.contains("GMT+0900")),
        "expected GMT+0900 in UTC+9 traces: {:?}",
        &t2[..t2.len().min(5)]
    );
    assert_ne!(t1, t2, "Different timezoneOffsetSecs must affect Date output");
}

/// Cross-architecture parity emitter (invoked by `.github/workflows/det_web_corpus.yml` on
/// x86_64 and ARM64 runners, writing canonical JSON hashes to `TIER1_HASH_OUT`).
#[test]
#[ignore]
fn tier1_export_arch_hashes() {
    let root = swf_root();
    let cfg = DeterministicConfig::new(0x5449_4552_0001, 1_710_000_000_000)
        .with_fixed_fps(Some(60.0))
        .with_timezone_offset_secs(-18_000)
        .with_max_timeout_checks(Some(2_000));

    let mut rows = Vec::new();
    for case in TIER1_SWFS {
        let path = root.join(case.rel_path);
        let swf_bytes = std::fs::read(&path).expect("read swf");
        let assets = if case.load_siblings {
            load_sibling_assets(&path)
        } else {
            BTreeMap::new()
        };
        let mut vm = DeterministicVm::new_with_assets(
            &swf_bytes,
            "",
            cfg,
            Vec::new(),
            assets,
            DEFAULT_WASM_BUILD_ID.into(),
            "arch-check".into(),
        )
        .expect("boot vm");
        vm.set_capture_traces(true);
        for f in 0..case.frames {
            let evs = scripted_inputs(f);
            vm.step_frame(&evs, f + 1 == case.frames);
        }
        let traces = vm.drain_traces();
        if case.expect_nonzero_traces {
            assert!(
                !traces.is_empty(),
                "[{}] expected non-zero ActionScript traces in arch hash export",
                case.rel_path
            );
        }
        let trace_joined = traces.join("\n");
        let trace_fnv = fnv1a_32(trace_joined.as_bytes());
        let (_, _, rgba) = vm.render_frame_rgba();
        let rgba_xx = xxhash64(&rgba, 0);
        rows.push(serde_json::json!({
            "swf": case.rel_path,
            "frames": case.frames,
            "load_siblings": case.load_siblings,
            "expect_nonzero_traces": case.expect_nonzero_traces,
            "logical_state_hash": format_hex_u64(vm.logical_state_hash()),
            "render_digest": format_hex_u64(vm.last_render_digest()),
            "audio_digest": format_hex_u64(vm.last_audio_digest()),
            "rgba_fnv1a": format!("{:08x}", fnv1a_32(&rgba)),
            "rgba_xx64": format_hex_u64(rgba_xx),
            "trace_count": traces.len(),
            "trace_fnv1a": format!("{trace_fnv:08x}"),
        }));
    }

    let payload = serde_json::to_string_pretty(&serde_json::json!({
        "arch": std::env::consts::ARCH,
        "os": std::env::consts::OS,
        "count": rows.len(),
        "results": rows,
    }))
    .unwrap();

    if let Ok(out_path) = std::env::var("TIER1_HASH_OUT") {
        std::fs::write(&out_path, &payload).expect("write TIER1_HASH_OUT");
        println!("Wrote {} Tier 1 hashes to {}", TIER1_SWFS.len(), out_path);
    } else {
        println!("{payload}");
    }
}
