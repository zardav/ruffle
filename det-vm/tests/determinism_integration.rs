//! Comprehensive integration tests for `ruffle_det_vm`:
//! - Strict cross-instance determinism (AVM1 + AVM2 RNG, Date, Dictionary, mouse/key input)
//! - Tiny shareable replays (`RFRP`) with seek + takeover
//! - Cross-version survivable 3-layer save states (`RFSS`)
//! - Rollback & resimulate equivalence
//! - Headless fast-forward throughput

use ruffle_core::DeterministicConfig;
use ruffle_det_vm::format::{
    PageDeltaCodec, ReplayEnvelope, ReplayInputEvent, SaveStateEnvelope,
};
use ruffle_det_vm::vm::{DEFAULT_WASM_BUILD_ID, DeterministicVm, NativeRollbackSession};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;
use swf::{Color, Compression, Fixed8, Header, Rectangle, Tag, Twips, write_swf};

fn repo_swf(rel_path: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("tests/tests/swfs")
        .join(rel_path);
    std::fs::read(&path).unwrap_or_else(|e| panic!("Failed to read {}: {e}", path.display()))
}

/// Builds a minimal valid SWF with background color & ShowFrame tags for deterministic
/// timing, input, and fast-forward benchmarks.
fn synthetic_minimal_swf() -> Vec<u8> {
    let header = Header {
        compression: Compression::None,
        version: 10,
        stage_size: Rectangle {
            x_min: Twips::ZERO,
            x_max: Twips::from_pixels(550.0),
            y_min: Twips::ZERO,
            y_max: Twips::from_pixels(400.0),
        },
        frame_rate: Fixed8::from_f64(60.0),
        num_frames: 2,
    };
    let tags = vec![
        Tag::SetBackgroundColor(Color {
            r: 24,
            g: 32,
            b: 48,
            a: 255,
        }),
        Tag::ShowFrame,
        Tag::ShowFrame,
    ];
    let mut out = Vec::new();
    write_swf(&header, &tags, &mut out).expect("write_swf must succeed");
    out
}

fn sample_input_schedule(total_frames: u32) -> BTreeMap<u32, Vec<ReplayInputEvent>> {
    let mut map: BTreeMap<u32, Vec<ReplayInputEvent>> = BTreeMap::new();
    for frame in 0..total_frames {
        let mut evs = Vec::new();
        if frame % 15 == 2 {
            evs.push(ReplayInputEvent::MouseMove {
                x: f64::from((frame * 7) % 500),
                y: f64::from((frame * 11) % 350),
            });
        }
        if frame % 45 == 10 {
            evs.push(ReplayInputEvent::MouseDown {
                x: 120.0,
                y: 90.0,
                button: 0,
            });
        }
        if frame % 45 == 14 {
            evs.push(ReplayInputEvent::MouseUp {
                x: 120.0,
                y: 90.0,
                button: 0,
            });
        }
        if frame % 60 == 20 {
            evs.push(ReplayInputEvent::KeyDown {
                code: "Space".into(),
                key: " ".into(),
                location: 0,
            });
        }
        if frame % 60 == 25 {
            evs.push(ReplayInputEvent::KeyUp {
                code: "Space".into(),
                key: " ".into(),
                location: 0,
            });
        }
        if !evs.is_empty() {
            map.insert(frame, evs);
        }
    }
    map
}

#[test]
fn avm1_and_avm2_strict_cross_instance_determinism_over_1200_frames() {
    let swf_cases = [
        ("avm1/array_sort_random/test.swf", 0xDEAD_BEEF_CAFE_1234u64),
        ("avm1/date/test.swf", 0x1122_3344_5566_7788u64),
        ("avm1/mouse_events/test.swf", 0xABCD_EF01_2345_6789u64),
        ("avm2/array_sort_random/test.swf", 0x9988_7766_5544_3322u64),
        ("avm2/dictionary_foreach/test.swf", 0x0102_0304_0506_0708u64),
        ("avm2/date/test.swf", 0x7777_6666_5555_4444u64),
    ];

    let schedule = sample_input_schedule(1200);

    for (rel_path, seed) in swf_cases {
        let bytes = repo_swf(rel_path);
        let cfg = DeterministicConfig::new(seed, 1_700_000_000_000).with_fixed_fps(Some(60.0));

        let mut vm_a = DeterministicVm::new(
            &bytes,
            "file:///test.swf",
            cfg,
            vec![],
            DEFAULT_WASM_BUILD_ID.into(),
            "test-commit".into(),
        )
        .expect("vm_a boot");

        let mut vm_b = DeterministicVm::new(
            &bytes,
            "file:///test.swf",
            cfg,
            vec![],
            DEFAULT_WASM_BUILD_ID.into(),
            "test-commit".into(),
        )
        .expect("vm_b boot");

        assert_eq!(vm_a.logical_state_hash(), vm_b.logical_state_hash());

        for frame in 0..1200u32 {
            let empty = Vec::new();
            let inputs = schedule.get(&frame).unwrap_or(&empty);
            let render = frame % 60 == 59;
            let pkt_a = vm_a.step_frame(inputs, render);
            let pkt_b = vm_b.step_frame(inputs, render);

            if render {
                assert_eq!(
                    pkt_a, pkt_b,
                    "Render/audio frame packet mismatch on {rel_path} at frame {frame}"
                );
            }
            if frame % 200 == 199 {
                assert_eq!(
                    vm_a.logical_state_hash(),
                    vm_b.logical_state_hash(),
                    "State hash diverged on {rel_path} at frame {frame}"
                );
            }
        }

        assert_eq!(
            vm_a.logical_state_hash(),
            vm_b.logical_state_hash(),
            "Final 1200-frame state hash mismatch on {rel_path}"
        );
    }
}

#[test]
fn different_seeds_and_epochs_produce_distinct_deterministic_runs() {
    let bytes = repo_swf("avm2/array_sort_random/test.swf");
    let cfg1 = DeterministicConfig::new(1001, 1_700_000_000_000).with_fixed_fps(Some(60.0));
    let cfg2 = DeterministicConfig::new(2002, 1_700_000_000_000).with_fixed_fps(Some(60.0));

    let mut vm1 = DeterministicVm::new(
        &bytes,
        "file:///test.swf",
        cfg1,
        vec![],
        DEFAULT_WASM_BUILD_ID.into(),
        "test".into(),
    )
    .unwrap();
    let mut vm2 = DeterministicVm::new(
        &bytes,
        "file:///test.swf",
        cfg2,
        vec![],
        DEFAULT_WASM_BUILD_ID.into(),
        "test".into(),
    )
    .unwrap();

    for _ in 0..10 {
        vm1.step_frame(&[], true);
        vm2.step_frame(&[], true);
    }
    assert_ne!(vm1.logical_state_hash(), vm2.logical_state_hash());
}

#[test]
fn replay_export_seek_and_takeover_and_size_budget() {
    let bytes = repo_swf("avm1/mouse_events/test.swf");
    let cfg = DeterministicConfig::new(42_4242, 1_710_000_000_000).with_fixed_fps(Some(60.0));

    // Simulate 1 full minute (3,600 frames @ 60 fps) with realistic player input
    let schedule = sample_input_schedule(3600);
    let mut recorder = DeterministicVm::new(
        &bytes,
        "file:///mouse.swf",
        cfg,
        vec![],
        DEFAULT_WASM_BUILD_ID.into(),
        "abc1234".into(),
    )
    .unwrap();

    let mut hash_at_600 = 0u64;
    for frame in 0..3600u32 {
        let empty = Vec::new();
        let inputs = schedule.get(&frame).unwrap_or(&empty);
        let render = frame == 599 || frame == 3599;
        recorder.step_frame(inputs, render);
        if frame == 599 {
            hash_at_600 = recorder.logical_state_hash();
        }
    }

    let replay_blob = recorder.export_replay_bytes().expect("export replay");
    // 1 minute of replay must be tiny (~1-10 KB/min)
    assert!(
        replay_blob.len() < 10_240,
        "1-minute replay exceeded 10 KB budget: {} bytes",
        replay_blob.len()
    );

    let decoded = ReplayEnvelope::decode(&replay_blob).expect("decode replay");
    assert_eq!(decoded.total_frames, 3600);

    // Seek to frame 600 and verify exact state equivalence
    let mut seeker = DeterministicVm::rebuild_from_replay(
        &bytes,
        "file:///mouse.swf",
        &decoded,
        600,
        DEFAULT_WASM_BUILD_ID.into(),
        "abc1234".into(),
    )
    .expect("seek to 600");
    assert_eq!(seeker.frame_index(), 600);
    assert_eq!(seeker.logical_state_hash(), hash_at_600);

    // Take over from frame 600 with live user input (should step seamlessly)
    seeker.step_frame(
        &[ReplayInputEvent::MouseDown {
            x: 250.0,
            y: 180.0,
            button: 0,
        }],
        true,
    );
    assert_eq!(seeker.frame_index(), 601);
}

#[test]
fn savestate_cross_version_survival_and_page_delta_roundtrip() {
    let bytes = repo_swf("avm2/dictionary_foreach/test.swf");
    let cfg = DeterministicConfig::new(777, 1_720_000_000_000).with_fixed_fps(Some(60.0));
    let schedule = sample_input_schedule(300);

    let mut vm_old = DeterministicVm::new(
        &bytes,
        "file:///dict.swf",
        cfg,
        vec![("slot0".into(), b"initial-sol-bytes".to_vec())],
        "ruffle-det-vm-0.7.0-old".into(),
        "oldcommit".into(),
    )
    .unwrap();

    for frame in 0..300u32 {
        let empty = Vec::new();
        let inputs = schedule.get(&frame).unwrap_or(&empty);
        vm_old.step_frame(inputs, frame == 299);
    }
    vm_old.prepare_for_snapshot();
    let expected_hash = vm_old.logical_state_hash();

    // Simulate a 4 KB page delta for Layer 2 fast-path
    let fake_t0 = vec![0u8; 4096 * 8];
    let mut fake_now = fake_t0.clone();
    fake_now[4096 * 2 + 12] = 0xFE;
    let (delta_gz, dirty_pages) = PageDeltaCodec::encode_gz(&fake_t0, &fake_now).unwrap();
    assert_eq!(dirty_pages, 1);

    let save_env = vm_old
        .export_save_state_envelope(Some(delta_gz), fake_now.len() as u32, None)
        .expect("export save state");
    let save_blob = save_env.encode().expect("encode RFSS");

    // Simulate upgrading to a brand-new Ruffle WASM build ID where Layer 2 RAM layout differs:
    let decoded = SaveStateEnvelope::decode(&save_blob).expect("decode RFSS");
    assert_ne!(decoded.wasm_build_id, "ruffle-det-vm-0.9.0-new");

    // Cross-version Layer 1 recovery replays canonical inputs to frame 300 transparently!
    let vm_new = DeterministicVm::rebuild_from_save_state_recipe(
        &bytes,
        "file:///dict.swf",
        &decoded,
        "ruffle-det-vm-0.9.0-new".into(),
        "newcommit".into(),
    )
    .expect("cross-version recovery");

    assert_eq!(vm_new.frame_index(), 300);
    assert_eq!(vm_new.logical_state_hash(), expected_hash);
}

#[test]
fn rollback_and_resimulate_matches_clean_reference_run() {
    let bytes = repo_swf("avm1/mouse_events/test.swf");
    let cfg = DeterministicConfig::new(987_654, 1_700_000_000_000).with_fixed_fps(Some(60.0));

    // Reference run: clean inputs where mouse clicks at frame 114
    let mut reference = DeterministicVm::new(
        &bytes,
        "file:///mouse.swf",
        cfg,
        vec![],
        DEFAULT_WASM_BUILD_ID.into(),
        "test".into(),
    )
    .unwrap();

    // Live rollback session: mispredicts frame 114 (no click), advances to frame 120,
    // then rolls back 6 frames and resimulates with the corrected click at frame 114!
    let mut session = NativeRollbackSession::new(bytes.clone(), "file:///mouse.swf".into(), cfg, vec![])
        .expect("rollback session");

    let real_click = vec![ReplayInputEvent::MouseDown {
        x: 64.0,
        y: 64.0,
        button: 0,
    }];
    let wrong_move = vec![ReplayInputEvent::MouseMove { x: 400.0, y: 300.0 }];

    for frame in 0..120u32 {
        let render = frame == 119;
        if frame == 114 {
            reference.step_frame(&real_click, render);
            session.step_frame(wrong_move.clone(), render);
        } else {
            reference.step_frame(&[], render);
            session.step_frame(vec![], render);
        }
    }

    let mut corrected = BTreeMap::new();
    corrected.insert(114, real_click);
    session
        .rollback_and_resimulate(114, corrected)
        .expect("rollback_and_resimulate");

    assert_eq!(session.vm().frame_index(), 120);
    assert_eq!(
        session.vm().logical_state_hash(),
        reference.logical_state_hash(),
        "Rollback + resimulation must converge bit-for-bit with the true timeline"
    );

    // Also verify that omitted frames after target_frame preserve previously recorded inputs
    let mut session2 = NativeRollbackSession::new(
        bytes.clone(),
        "file:///rb2.swf".into(),
        cfg,
        vec![],
    )
    .unwrap();
    let mut reference2 = DeterministicVm::new(
        &bytes,
        "file:///rb2.swf",
        cfg,
        vec![],
        DEFAULT_WASM_BUILD_ID.into(),
        "test".into(),
    )
    .unwrap();
    let click_f10 = vec![ReplayInputEvent::MouseDown {
        x: 20.0,
        y: 20.0,
        button: 0,
    }];
    let move_f15 = vec![ReplayInputEvent::MouseMove { x: 80.0, y: 90.0 }];
    for frame in 0..20u32 {
        let render = frame == 19;
        let ref_ev = if frame == 10 {
            &click_f10[..]
        } else if frame == 15 {
            &move_f15[..]
        } else {
            &[]
        };
        let ses_ev = if frame == 10 {
            wrong_move.clone()
        } else if frame == 15 {
            move_f15.clone()
        } else {
            vec![]
        };
        reference2.step_frame(ref_ev, render);
        session2.step_frame(ses_ev, render);
    }
    // Correct ONLY frame 10; frame 15 is omitted and MUST remain intact!
    let mut only_f10 = BTreeMap::new();
    only_f10.insert(10, click_f10);
    session2.rollback_and_resimulate(10, only_f10).unwrap();
    assert_eq!(
        session2.vm().logical_state_hash(),
        reference2.logical_state_hash(),
        "Omitted frames in rollback_and_resimulate must preserve prior inputs"
    );
}

#[test]
fn headless_fast_forward_throughput_benchmark() {
    let bytes = synthetic_minimal_swf();
    let cfg = DeterministicConfig::new(12345, 1_700_000_000_000).with_fixed_fps(Some(60.0));
    let mut vm = DeterministicVm::new(
        &bytes,
        "file:///bench.swf",
        cfg,
        vec![],
        DEFAULT_WASM_BUILD_ID.into(),
        "bench".into(),
    )
    .unwrap();

    let frames = 1200u32;
    let start = Instant::now();
    for _ in 0..frames {
        vm.step_frame(&[], false);
    }
    let elapsed = start.elapsed();
    let fps = f64::from(frames) / elapsed.as_secs_f64().max(1e-9);
    let min_fps = if cfg!(debug_assertions) { 60.0 } else { 300.0 };
    assert!(
        fps >= min_fps,
        "Headless fast-forward too slow: {fps:.1} fps (min {min_fps}, {elapsed:?} for {frames} frames)"
    );
}


#[test]
fn interleaved_two_vms_same_thread_have_isolated_object_ids() {
    let bytes_a = repo_swf("avm2/dictionary_in/test.swf");
    let bytes_b = repo_swf("avm2/dictionary_foreach/test.swf");
    let cfg_a = DeterministicConfig::new(111_222, 1_700_000_000_000).with_fixed_fps(Some(60.0));
    let cfg_b = DeterministicConfig::new(333_444, 1_700_000_000_000).with_fixed_fps(Some(60.0));

    // Solo reference run of VM A
    let mut vm_a_solo = DeterministicVm::new(
        &bytes_a,
        "file:///dict_in.swf",
        cfg_a,
        vec![],
        DEFAULT_WASM_BUILD_ID.into(),
        "test".into(),
    )
    .unwrap();
    for f in 0..60u32 {
        vm_a_solo.step_frame(&[], f == 59);
    }

    // Interleaved run of VM A and VM B on the exact same OS thread
    let mut vm_a = DeterministicVm::new(
        &bytes_a,
        "file:///dict_in.swf",
        cfg_a,
        vec![],
        DEFAULT_WASM_BUILD_ID.into(),
        "test".into(),
    )
    .unwrap();
    let mut vm_b = DeterministicVm::new(
        &bytes_b,
        "file:///dict_foreach.swf",
        cfg_b,
        vec![],
        DEFAULT_WASM_BUILD_ID.into(),
        "test".into(),
    )
    .unwrap();

    for f in 0..60u32 {
        vm_b.step_frame(&[], false);
        vm_a.step_frame(&[], f == 59);
        vm_b.step_frame(&[], false);
    }

    assert_eq!(
        vm_a.logical_state_hash(),
        vm_a_solo.logical_state_hash(),
        "Interleaved second VM on same OS thread must never pollute first VM's object hash IDs"
    );
}

#[test]
fn proxy_render_backend_drop_evicts_resources_and_emits_freed_ids_in_rfd2() {
    use ruffle_det_vm::backends::{FRAME_PACKET_MAGIC, ProxyRenderBackend};
    use ruffle_render::backend::{RenderBackend, ViewportDimensions};
    use ruffle_render::bitmap::{Bitmap, BitmapFormat};
    use std::num::NonZeroU32;

    let (mut backend, handle) = ProxyRenderBackend::new(ViewportDimensions {
        width: 100,
        height: 100,
        scale_factor: 1.0,
    });

    let mut bitmaps = Vec::new();
    for _ in 0..200 {
        let bmp = backend
            .create_empty_texture(NonZeroU32::new(4).unwrap(), NonZeroU32::new(4).unwrap())
            .unwrap();
        bitmaps.push(bmp);
    }
    let reg_bmp = backend
        .register_bitmap(Bitmap::new(2, 2, BitmapFormat::Rgba, vec![255u8; 16]))
        .unwrap();
    assert_eq!(handle.resource_counts(), (0, 201));

    // Drop 151 bitmaps -> Drop impl must evict them immediately and queue freed IDs.
    drop(reg_bmp);
    bitmaps.truncate(50);
    assert_eq!(handle.resource_counts(), (0, 50));
    assert_eq!(handle.pending_freed_counts(), (0, 151));

    let pkt = handle.encode_frame_packet(1, &[], 0);
    assert_eq!(&pkt[0..4], &FRAME_PACKET_MAGIC);
    // Header is 36 bytes: magic(4)+w(4)+h(4)+clear(4)+frame(4)+render_digest(8)+audio_digest(8)
    let freed_shape_count = u32::from_le_bytes(pkt[36..40].try_into().unwrap());
    let freed_bitmap_count = u32::from_le_bytes(pkt[40..44].try_into().unwrap());
    assert_eq!(freed_shape_count, 0);
    assert_eq!(freed_bitmap_count, 151);
    assert_eq!(handle.pending_freed_counts(), (0, 0));

    drop(bitmaps);
    assert_eq!(handle.resource_counts(), (0, 0));
}

#[test]
fn offscreen_bitmapdata_draw_rasterizes_deterministically() {
    for rel in [
        "avm2/bitmapdata_draw/test.swf",
        "avm2/bitmapdata_draw_colortransform/test.swf",
    ] {
        let bytes = repo_swf(rel);
        let cfg = DeterministicConfig::new(424_242, 1_710_000_000_000).with_fixed_fps(Some(60.0));

        let mut vm1 = DeterministicVm::new(
            &bytes,
            "file:///bmd_draw.swf",
            cfg,
            vec![],
            DEFAULT_WASM_BUILD_ID.into(),
            "test".into(),
        )
        .unwrap();
        let mut vm2 = DeterministicVm::new(
            &bytes,
            "file:///bmd_draw.swf",
            cfg,
            vec![],
            DEFAULT_WASM_BUILD_ID.into(),
            "test".into(),
        )
        .unwrap();

        let mut pkt1 = Vec::new();
        let mut pkt2 = Vec::new();
        for f in 0..30u32 {
            pkt1 = vm1.step_frame(&[], f == 29);
            pkt2 = vm2.step_frame(&[], f == 29);
        }
        assert_eq!(&pkt1[0..4], b"RFD2");
        assert_eq!(pkt1, pkt2, "RFD2 packet mismatch on {rel}");
        assert_eq!(
            vm1.logical_state_hash(),
            vm2.logical_state_hash(),
            "Logical state hash mismatch on {rel}"
        );

        let replay = vm1.export_replay_envelope();
        let rebuilt = DeterministicVm::rebuild_from_replay(
            &bytes,
            "file:///bmd_draw.swf",
            &replay,
            30,
            DEFAULT_WASM_BUILD_ID.into(),
            "test".into(),
        )
        .unwrap();
        assert_eq!(rebuilt.logical_state_hash(), vm1.logical_state_hash());
    }
}

#[test]
fn virtual_navigator_manifest_validated_in_replay_and_save_state() {
    let bytes = synthetic_minimal_swf();
    let cfg = DeterministicConfig::new(777, 1_700_000_000_000).with_fixed_fps(Some(60.0));

    let mut assets = BTreeMap::new();
    assets.insert("level1.xml".to_string(), b"<level id=\"1\"/>".to_vec());
    assets.insert("child.swf".to_string(), bytes.clone());

    let mut vm = DeterministicVm::new_with_assets(
        &bytes,
        "https://game.local/main.swf",
        cfg,
        vec![],
        assets.clone(),
        DEFAULT_WASM_BUILD_ID.into(),
        "test".into(),
    )
    .unwrap();
    assert!(!vm.asset_manifest_sha256_hex().is_empty());

    for f in 0..20u32 {
        vm.step_frame(&[], f == 19);
    }

    let replay_bytes = vm.export_replay_bytes().unwrap();
    let decoded_replay = ReplayEnvelope::decode(&replay_bytes).unwrap();
    assert_eq!(
        decoded_replay.asset_manifest_sha256(),
        Some(vm.asset_manifest_sha256())
    );

    // Exact matching virtual asset bundle succeeds
    let rebuilt = DeterministicVm::rebuild_from_replay_with_assets(
        &bytes,
        "https://game.local/main.swf",
        &decoded_replay,
        20,
        assets.clone(),
        DEFAULT_WASM_BUILD_ID.into(),
        "test".into(),
    )
    .unwrap();
    assert_eq!(rebuilt.logical_state_hash(), vm.logical_state_hash());

    // Tampered virtual asset bundle is rejected cleanly
    let mut bad_assets = assets.clone();
    bad_assets.insert("level1.xml".to_string(), b"<level id=\"999\"/>".to_vec());
    let err = DeterministicVm::rebuild_from_replay_with_assets(
        &bytes,
        "https://game.local/main.swf",
        &decoded_replay,
        20,
        bad_assets,
        DEFAULT_WASM_BUILD_ID.into(),
        "test".into(),
    )
    .err()
    .expect("Tampered asset bundle must fail manifest validation");
    assert!(err.contains("manifest"), "Unexpected error: {err}");

    // Reverse direction: replay with NO asset manifest must also be rejected when host supplies virtual assets
    let mut no_manifest_replay = decoded_replay;
    no_manifest_replay
        .extensions
        .retain(|(tag, _)| *tag != ruffle_det_vm::format::TLV_ASSET_MANIFEST_SHA256);
    let rev_err = DeterministicVm::rebuild_from_replay_with_assets(
        &bytes,
        "https://game.local/main.swf",
        &no_manifest_replay,
        20,
        assets.clone(),
        DEFAULT_WASM_BUILD_ID.into(),
        "test".into(),
    )
    .err()
    .expect("Host virtual assets with manifest-less replay must fail validation");
    assert!(rev_err.contains("manifest"), "Unexpected error: {rev_err}");

    // Same validation on RFSS save state
    let save = vm.export_save_state_envelope(None, 0, None).unwrap();
    let save_bytes = save.encode().unwrap();
    let decoded_save = SaveStateEnvelope::decode(&save_bytes).unwrap();
    assert_eq!(
        decoded_save.asset_manifest_sha256(),
        Some(vm.asset_manifest_sha256())
    );
    let err_save = DeterministicVm::rebuild_from_save_state_recipe_with_assets(
        &bytes,
        "https://game.local/main.swf",
        &decoded_save,
        BTreeMap::new(),
        DEFAULT_WASM_BUILD_ID.into(),
        "test".into(),
    )
    .err()
    .expect("Missing asset bundle must fail RFSS manifest validation");
    assert!(err_save.contains("manifest"), "Unexpected error: {err_save}");
}

#[test]
fn binary_step_frame_bin_matches_step_frame_bit_for_bit() {
    use ruffle_det_vm::format::encode_input_batch;

    let bytes = repo_swf("avm1/mouse_events/test.swf");
    let cfg = DeterministicConfig::new(55_66_77, 1_700_000_000_000).with_fixed_fps(Some(60.0));
    let mut vm_slice = DeterministicVm::new(
        &bytes,
        "file:///mouse.swf",
        cfg,
        vec![],
        DEFAULT_WASM_BUILD_ID.into(),
        "test".into(),
    )
    .unwrap();
    let mut vm_bin = DeterministicVm::new(
        &bytes,
        "file:///mouse.swf",
        cfg,
        vec![],
        DEFAULT_WASM_BUILD_ID.into(),
        "test".into(),
    )
    .unwrap();

    for f in 0..90u32 {
        let render = f == 89;
        if f % 15 == 3 {
            let evs = vec![
                ReplayInputEvent::MouseMove {
                    x: f64::from(f * 3),
                    y: f64::from(f * 2),
                },
                ReplayInputEvent::KeyDown {
                    code: "Space".into(),
                    key: " ".into(),
                    location: 0,
                },
            ];
            let p1 = vm_slice.step_frame(&evs, render);
            let p2 = vm_bin
                .step_frame_bin(&encode_input_batch(&evs), render)
                .unwrap();
            assert_eq!(p1, p2);
        } else {
            let p1 = vm_slice.step_frame(&[], render);
            let p2 = vm_bin.step_frame_empty(render);
            assert_eq!(p1, p2);
        }
    }
    assert_eq!(vm_slice.logical_state_hash(), vm_bin.logical_state_hash());
}


#[test]
fn virtual_navigator_real_url_loader_determinism() {
    let swf_bytes = repo_swf("avm2/url_loader/test.swf");
    let data_txt = repo_swf("avm2/url_loader/data.txt");
    let data_bin = repo_swf("avm2/url_loader/data.bin");

    let mut assets_a = BTreeMap::new();
    assets_a.insert("data.txt".to_string(), data_txt);
    assets_a.insert("data.bin".to_string(), data_bin);

    let mut assets_b = assets_a.clone();
    assets_b.insert("data.txt".to_string(), b"Different payload!".to_vec());

    let cfg = DeterministicConfig::new(12_345, 1_710_000_000_000).with_fixed_fps(Some(60.0));
    let mut vm1 = DeterministicVm::new_with_assets(
        &swf_bytes,
        "https://game.local/test.swf",
        cfg,
        vec![],
        assets_a.clone(),
        DEFAULT_WASM_BUILD_ID.into(),
        "test".into(),
    )
    .unwrap();
    let mut vm2 = DeterministicVm::new_with_assets(
        &swf_bytes,
        "https://game.local/test.swf",
        cfg,
        vec![],
        assets_a,
        DEFAULT_WASM_BUILD_ID.into(),
        "test".into(),
    )
    .unwrap();
    let mut vm_alt = DeterministicVm::new_with_assets(
        &swf_bytes,
        "https://game.local/test.swf",
        cfg,
        vec![],
        assets_b,
        DEFAULT_WASM_BUILD_ID.into(),
        "test".into(),
    )
    .unwrap();

    for f in 0..10u32 {
        let p1 = vm1.step_frame(&[], f == 9);
        let p2 = vm2.step_frame(&[], f == 9);
        let _ = vm_alt.step_frame(&[], f == 9);
        assert_eq!(p1, p2);
    }

    assert_eq!(vm1.logical_state_hash(), vm2.logical_state_hash());
    assert_ne!(
        vm1.asset_manifest_sha256_hex(),
        vm_alt.asset_manifest_sha256_hex()
    );
}

#[test]
fn bitmapdata_draw_masks_real_swf_determinism() {
    let bytes = repo_swf("avm2/bitmapdata_draw_masks/test.swf");
    let cfg = DeterministicConfig::new(88_888, 1_710_000_000_000).with_fixed_fps(Some(30.0));
    let mut vm1 = DeterministicVm::new(
        &bytes,
        "file:///bitmapdata_draw_masks.swf",
        cfg,
        vec![],
        DEFAULT_WASM_BUILD_ID.into(),
        "test".into(),
    )
    .unwrap();
    let mut vm2 = DeterministicVm::new(
        &bytes,
        "file:///bitmapdata_draw_masks.swf",
        cfg,
        vec![],
        DEFAULT_WASM_BUILD_ID.into(),
        "test".into(),
    )
    .unwrap();

    let mut last1 = Vec::new();
    let mut last2 = Vec::new();
    for f in 0..15u32 {
        last1 = vm1.step_frame(&[], f == 14);
        last2 = vm2.step_frame(&[], f == 14);
    }
    assert!(!last1.is_empty());
    assert_eq!(last1, last2);
    assert_eq!(vm1.logical_state_hash(), vm2.logical_state_hash());
}


#[test]
fn virtual_asset_manifest_truth_table_for_replay_and_save_state() {
    let bytes = repo_swf("avm1/movieclip_state_values/test.swf");
    let cfg = DeterministicConfig::new(55_555, 1_710_000_000_000).with_fixed_fps(Some(60.0));

    let empty_assets: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut assets_a = BTreeMap::new();
    assets_a.insert("levels/01.json".to_string(), br#"{"level":1}"#.to_vec());
    let mut assets_b = BTreeMap::new();
    assets_b.insert("levels/01.json".to_string(), br#"{"level":2}"#.to_vec());

    // Record (none) and (assets_a) reference sessions
    let mut vm_none = DeterministicVm::new_with_assets(
        &bytes,
        "https://game.local/main.swf",
        cfg,
        vec![],
        empty_assets.clone(),
        DEFAULT_WASM_BUILD_ID.into(),
        "test".into(),
    )
    .unwrap();
    let mut vm_a = DeterministicVm::new_with_assets(
        &bytes,
        "https://game.local/main.swf",
        cfg,
        vec![],
        assets_a.clone(),
        DEFAULT_WASM_BUILD_ID.into(),
        "test".into(),
    )
    .unwrap();

    for f in 0..10u32 {
        vm_none.step_frame(&[], f == 9);
        vm_a.step_frame(&[], f == 9);
    }

    let hash_none = vm_none.logical_state_hash();
    let hash_a = vm_a.logical_state_hash();

    let replay_none =
        ReplayEnvelope::decode(&vm_none.export_replay_envelope().encode().unwrap()).unwrap();
    let replay_a =
        ReplayEnvelope::decode(&vm_a.export_replay_envelope().encode().unwrap()).unwrap();
    let save_none = SaveStateEnvelope::decode(
        &vm_none
            .export_save_state_envelope(None, 0, None)
            .unwrap()
            .encode()
            .unwrap(),
    )
    .unwrap();
    let save_a = SaveStateEnvelope::decode(
        &vm_a
            .export_save_state_envelope(None, 0, None)
            .unwrap()
            .encode()
            .unwrap(),
    )
    .unwrap();

    // Exhaustive 5-case truth table for BOTH replay AND save-state rebuilds:
    // (artifact_has_assets, host_assets, expect_ok, expected_hash)
    let cases = [
        ("none + none -> Ok", &replay_none, &save_none, empty_assets.clone(), Some(hash_none)),
        ("none + some(A) -> Err", &replay_none, &save_none, assets_a.clone(), None),
        ("some(A) + none -> Err", &replay_a, &save_a, empty_assets, None),
        ("some(A) + some(B) -> Err", &replay_a, &save_a, assets_b, None),
        ("some(A) + some(A) -> Ok", &replay_a, &save_a, assets_a, Some(hash_a)),
    ];

    for (label, replay, save, host_assets, expected_hash) in cases {
        let rep_res = DeterministicVm::rebuild_from_replay_with_assets(
            &bytes,
            "https://game.local/main.swf",
            replay,
            10,
            host_assets.clone(),
            DEFAULT_WASM_BUILD_ID.into(),
            "test".into(),
        );
        let save_res = DeterministicVm::rebuild_from_save_state_recipe_with_assets(
            &bytes,
            "https://game.local/main.swf",
            save,
            host_assets,
            DEFAULT_WASM_BUILD_ID.into(),
            "test".into(),
        );

        match expected_hash {
            Some(expected) => {
                let rep_vm = rep_res
                    .unwrap_or_else(|e| panic!("Replay case {label} should succeed: {e}"));
                assert_eq!(rep_vm.logical_state_hash(), expected, "Replay case {label}");
                let save_vm = save_res
                    .unwrap_or_else(|e| panic!("Save case {label} should succeed: {e}"));
                assert_eq!(save_vm.logical_state_hash(), expected, "Save case {label}");
            }
            None => {
                let rep_err = rep_res
                    .err()
                    .unwrap_or_else(|| panic!("Replay case {label} must fail"));
                assert!(
                    rep_err.contains("manifest"),
                    "Replay case {label} unexpected error: {rep_err}"
                );
                let save_err = save_res
                    .err()
                    .unwrap_or_else(|| panic!("Save case {label} must fail"));
                assert!(
                    save_err.contains("manifest"),
                    "Save case {label} unexpected error: {save_err}"
                );
            }
        }
    }
}

#[test]
fn envelope_decoders_reject_corrupt_and_fuzzed_inputs_without_panicking() {
    use ruffle_det_vm::format::{parse_assets_bin, parse_checkpoints_bin};

    let bytes = synthetic_minimal_swf();
    let cfg = DeterministicConfig::new(999, 1_710_000_000_000).with_fixed_fps(Some(60.0));
    let mut vm = DeterministicVm::new(
        &bytes,
        "file:///fuzz.swf",
        cfg,
        vec![("save".to_string(), vec![1, 2, 3, 4])],
        DEFAULT_WASM_BUILD_ID.into(),
        "test".into(),
    )
    .unwrap();
    for f in 0..8u32 {
        vm.step_frame(
            &[ReplayInputEvent::MouseMove {
                x: f as f64 * 5.0,
                y: 12.0,
            }],
            false,
        );
    }

    let valid_replay = vm.export_replay_envelope().encode().unwrap();
    let valid_save = vm
        .export_save_state_envelope(None, 0, None)
        .unwrap()
        .encode()
        .unwrap();
    let baseline = vec![0u8; 65536];
    let mut current = vec![0u8; 65536 + 4096];
    current[65536] = 0xAB;
    let (valid_delta, _) = PageDeltaCodec::encode_raw(&baseline, &current);

    let mut rng_state: u64 = 0xD1B5_4A32_D192_ED03;
    let mut next_u64 = || -> u64 {
        rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    // Crafted oversized count / varuint / length payloads must cleanly return Err (never OOM/panic)
    let hostile_payloads: Vec<Vec<u8>> = vec![
        vec![],
        vec![0xFF; 128],
        // PageDeltaCodec hostile target_len + huge dirty_count
        [0x00u8, 0x00, 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0x7F].to_vec(),
        // PageDeltaCodec valid dirty_count=1 with huge page_len
        [0x00u8, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0x7F].to_vec(),
        // Hostile assets / checkpoints count = u32::MAX
        [0xFFu8, 0xFF, 0xFF, 0xFF, 0x01, 0x02].to_vec(),
    ];
    for payload in &hostile_payloads {
        let _ = ReplayEnvelope::decode(payload);
        let _ = SaveStateEnvelope::decode(payload);
        assert!(PageDeltaCodec::decode_raw(&baseline, payload).is_err());
        let _ = parse_assets_bin(payload);
        let _ = parse_checkpoints_bin(payload);
    }

    // 200 deterministic fuzz iterations across truncation & bit-flip mutations
    for _ in 0..200 {
        for (kind, seed_buf) in [(0u8, &valid_replay), (1u8, &valid_save), (2u8, &valid_delta)] {
            let mut mutated = seed_buf.clone();
            let mode = next_u64() % 3;
            if mode == 0 && !mutated.is_empty() {
                // Random truncation
                let new_len = (next_u64() as usize) % mutated.len();
                mutated.truncate(new_len);
            } else if !mutated.is_empty() {
                // 1..=4 random byte mutations (including 0xFF varuint continuation bursts)
                let flips = 1 + ((next_u64() as usize) % 4);
                for _ in 0..flips {
                    let idx = (next_u64() as usize) % mutated.len();
                    mutated[idx] = if mode == 1 {
                        0xFF
                    } else {
                        mutated[idx] ^ ((next_u64() & 0xFF) as u8 | 1)
                    };
                }
            }
            match kind {
                0 => {
                    if let Ok(env) = ReplayEnvelope::decode(&mutated) {
                        let _ = env.encode();
                    }
                }
                1 => {
                    if let Ok(env) = SaveStateEnvelope::decode(&mutated) {
                        let _ = env.encode();
                    }
                }
                _ => {
                    let _ = PageDeltaCodec::decode_raw(&baseline, &mutated);
                }
            }
            let _ = parse_assets_bin(&mutated);
            let _ = parse_checkpoints_bin(&mutated);
        }
    }
}


#[test]
fn canonical_url_options_tlvs_render_rgba_and_trace_capture() {
    let swf_bytes = repo_swf("avm1/date/test.swf");
    let expected_url = ruffle_det_vm::vm::canonical_swf_url(&swf_bytes);
    let params = vec![
        ("level".to_string(), "4".to_string()),
        ("player".to_string(), "alice".to_string()),
    ];
    let cfg = DeterministicConfig::new(0xCAFE_1234, 1_700_000_000_000)
        .with_fixed_fps(Some(60.0))
        .with_timezone_offset_secs(-18_000);

    // Passing empty swf_url must derive the exact canonical SHA-256 URL
    let mut vm_a = DeterministicVm::new_with_options(
        &swf_bytes,
        "",
        cfg,
        Vec::new(),
        BTreeMap::new(),
        params.clone(),
        "test-build".into(),
        "abc123".into(),
    )
    .expect("boot vm_a");
    let mut vm_b = DeterministicVm::new_with_options(
        &swf_bytes,
        &expected_url,
        cfg,
        Vec::new(),
        BTreeMap::new(),
        params.clone(),
        "test-build".into(),
        "abc123".into(),
    )
    .expect("boot vm_b");

    assert_eq!(vm_a.swf_url(), expected_url);
    assert_eq!(vm_a.swf_url(), vm_b.swf_url());
    assert_eq!(vm_a.timezone_offset_secs(), -18_000);
    assert_eq!(vm_a.parameters(), params.as_slice());

    let meta_json = vm_a.movie_metadata_json().expect("metadata json");
    assert!(meta_json.contains("\"width\""));
    assert!(meta_json.contains("\"swfVersion\""));

    // Opt-in trace capture: disabled by default, captures when enabled
    vm_a.set_capture_traces(true);
    for f in 0..5 {
        vm_a.step_frame(&[], f == 4);
        vm_b.step_frame(&[], f == 4);
    }
    assert_eq!(vm_a.logical_state_hash(), vm_b.logical_state_hash());
    let traces_a = vm_a.drain_traces();
    assert!(
        !traces_a.is_empty(),
        "avm1/date/test.swf should emit trace() output when capture is enabled"
    );
    assert!(
        vm_b.drain_traces().is_empty(),
        "trace capture must remain zero-overhead / empty when disabled"
    );

    // Bit-identical CPU RGBA rasterization
    let (wa, ha, rgba_a) = vm_a.render_frame_rgba();
    let (wb, hb, rgba_b) = vm_b.render_frame_rgba();
    assert_eq!((wa, ha), (wb, hb));
    assert_eq!(rgba_a.len(), (wa as usize) * (ha as usize) * 4);
    assert_eq!(rgba_a, rgba_b);

    // Replay & SaveState TLV round-trip preserves timezoneOffsetSecs & parameters
    let replay_bytes = vm_a.export_replay_bytes().expect("export replay");
    let replay_env = ReplayEnvelope::decode(&replay_bytes).expect("decode replay");
    assert_eq!(replay_env.timezone_offset_secs(), Some(-18_000));
    assert_eq!(replay_env.parameters(), params);

    let rebuilt = DeterministicVm::rebuild_from_replay(
        &swf_bytes,
        "",
        &replay_env,
        5,
        "test-build".into(),
        "abc123".into(),
    )
    .expect("rebuild from replay");
    assert_eq!(rebuilt.timezone_offset_secs(), -18_000);
    assert_eq!(rebuilt.parameters(), params.as_slice());
    assert_eq!(rebuilt.logical_state_hash(), vm_a.logical_state_hash());

    let save_env = vm_a
        .export_save_state_envelope(None, 0, None)
        .expect("export save state");
    let save_bytes = save_env.encode().expect("encode save state");
    let save_decoded = SaveStateEnvelope::decode(&save_bytes).expect("decode save state");
    assert_eq!(save_decoded.timezone_offset_secs(), Some(-18_000));
    assert_eq!(save_decoded.parameters(), params);

    let rebuilt_save = DeterministicVm::rebuild_from_save_state_recipe(
        &swf_bytes,
        "",
        &save_decoded,
        "test-build-v2".into(),
        "def456".into(),
    )
    .expect("rebuild from save recipe");
    assert_eq!(rebuilt_save.timezone_offset_secs(), -18_000);
    assert_eq!(rebuilt_save.parameters(), params.as_slice());
    assert_eq!(rebuilt_save.logical_state_hash(), vm_a.logical_state_hash());
}


#[test]
fn render_frame_rgba_fresh_after_headless_steps_and_zero_alpha_straight_rgb() {
    let swf_bytes = repo_swf("avm1/bitmap_data_copypixels/test.swf");
    let cfg = DeterministicConfig::new(0x1122_3344, 1_700_000_000_000).with_fixed_fps(Some(60.0));

    let mut vm_headless = DeterministicVm::new_with_options(
        &swf_bytes,
        "",
        cfg,
        Vec::new(),
        BTreeMap::new(),
        Vec::new(),
        "test-build".into(),
        "abc123".into(),
    )
    .expect("boot vm_headless");
    let mut vm_rendered = DeterministicVm::new_with_options(
        &swf_bytes,
        "",
        cfg,
        Vec::new(),
        BTreeMap::new(),
        Vec::new(),
        "test-build".into(),
        "abc123".into(),
    )
    .expect("boot vm_rendered");

    // Capture frame-0 pixels first so the renderer has previously rendered.
    let (w0, h0, rgba_f0) = vm_headless.render_frame_rgba();
    assert!(w0 > 0 && h0 > 0);
    assert_eq!(rgba_f0.len(), (w0 as usize) * (h0 as usize) * 4);

    // Advance vm_headless with render = false while vm_rendered renders every frame.
    for _ in 0..2 {
        vm_headless.step_frame(&[], false);
        vm_rendered.step_frame(&[], true);
    }

    let (wh, hh, rgba_headless) = vm_headless.render_frame_rgba();
    let (wr, hr, rgba_rendered) = vm_rendered.render_frame_rgba();
    assert_eq!((wh, hh), (wr, hr));
    assert_eq!(
        rgba_headless, rgba_rendered,
        "render_frame_rgba() after render=false steps must match freshly rendered reference frame"
    );
    assert_ne!(
        rgba_headless, rgba_f0,
        "render_frame_rgba() must not return stale frame-0 pixels after advancing with render=false"
    );

    // Straight-RGBA unpremultiplication must emit exact [0, 0, 0, 0] for any fully transparent pixel.
    for px in rgba_headless.as_chunks::<4>().0 {
        if px[3] == 0 {
            assert_eq!(*px, [0, 0, 0, 0]);
        }
    }
}

#[test]
fn virtual_time_and_resource_counts_match_across_peers() {
    let swf_bytes = repo_swf("avm1/bitmap_data_copypixels/test.swf");
    let start_epoch = 1_700_000_000_000i64;
    let cfg = DeterministicConfig::new(0x5566_7788, start_epoch).with_fixed_fps(Some(50.0));

    let mut vm_a = DeterministicVm::new_with_options(
        &swf_bytes,
        "",
        cfg,
        Vec::new(),
        BTreeMap::new(),
        Vec::new(),
        "test-build".into(),
        "abc123".into(),
    )
    .expect("boot vm_a");
    let mut vm_b = DeterministicVm::new_with_options(
        &swf_bytes,
        "",
        cfg,
        Vec::new(),
        BTreeMap::new(),
        Vec::new(),
        "test-build".into(),
        "abc123".into(),
    )
    .expect("boot vm_b");

    assert!((vm_a.virtual_elapsed_ms() - 0.0).abs() < 1e-6);
    assert_eq!(vm_a.virtual_epoch_ms(), start_epoch);

    for _ in 0..5 {
        vm_a.step_frame(&[], true);
        vm_b.step_frame(&[], true);
    }

    // 5 frames at 50 fps = 100 ms virtual elapsed time.
    assert!(
        (vm_a.virtual_elapsed_ms() - 100.0).abs() < 1e-6,
        "expected 100ms elapsed, got {}",
        vm_a.virtual_elapsed_ms()
    );
    assert_eq!(vm_a.virtual_epoch_ms(), start_epoch + 100);
    assert_eq!(vm_a.virtual_elapsed_ms(), vm_b.virtual_elapsed_ms());
    assert_eq!(vm_a.virtual_epoch_ms(), vm_b.virtual_epoch_ms());

    let (shapes_a, bitmaps_a) = vm_a.resource_counts();
    let (shapes_b, bitmaps_b) = vm_b.resource_counts();
    assert_eq!((shapes_a, bitmaps_a), (shapes_b, bitmaps_b));
    assert!(
        shapes_a + bitmaps_a > 0,
        "bitmap_data_copypixels should register live render resources"
    );
}


#[test]
fn render_frame_rgba_is_observation_pure_on_native() {
    let swf_bytes = repo_swf("avm1/bitmap_data_copypixels/test.swf");
    let cfg = DeterministicConfig::new(0x99AA_BBCC, 1_700_000_000_000).with_fixed_fps(Some(60.0));

    let mut vm_a = DeterministicVm::new_with_options(
        &swf_bytes,
        "",
        cfg,
        Vec::new(),
        BTreeMap::new(),
        Vec::new(),
        "test-build".into(),
        "abc123".into(),
    )
    .expect("boot vm_a");
    let mut vm_b = DeterministicVm::new_with_options(
        &swf_bytes,
        "",
        cfg,
        Vec::new(),
        BTreeMap::new(),
        Vec::new(),
        "test-build".into(),
        "abc123".into(),
    )
    .expect("boot vm_b");

    // Render frame 1, then advance frame 2 headlessly (render = false) so live display list
    // differs from the last rendered frame's cached digest.
    vm_a.step_frame(&[], true);
    vm_b.step_frame(&[], true);
    vm_a.step_frame(&[], false);
    vm_b.step_frame(&[], false);
    assert_eq!(vm_a.logical_state_hash(), vm_b.logical_state_hash());

    // Calling render_frame_rgba() ONLY on vm_a must return fresh pixels without mutating
    // last_clear / last_commands_bin / last_render_digest or subsequent logical_state_hash().
    let (w, h, rgba) = vm_a.render_frame_rgba();
    assert!(w > 0 && h > 0);
    assert_eq!(rgba.len(), (w as usize) * (h as usize) * 4);
    assert_eq!(
        vm_a.logical_state_hash(),
        vm_b.logical_state_hash(),
        "render_frame_rgba() must not perturb logical_state_hash immediately"
    );

    // Stepping another headless frame recomputes logical_state_hash from last_render_digest;
    // vm_a and vm_b must remain identical.
    vm_a.step_frame(&[], false);
    vm_b.step_frame(&[], false);
    assert_eq!(
        vm_a.logical_state_hash(),
        vm_b.logical_state_hash(),
        "render_frame_rgba() must not mutate last_render_digest on native"
    );
}

#[test]
fn custom_swf_url_persists_in_rfrp_and_rfss_while_canonical_omits_tlv() {
    let swf_bytes = repo_swf("avm1/date/test.swf");
    let cfg = DeterministicConfig::new(0x4242_1111, 1_700_000_000_000).with_fixed_fps(Some(60.0));

    // Default canonical URL must omit TLV_SWF_URL so canonical replays stay byte-compact
    let mut vm_default = DeterministicVm::new_with_options(
        &swf_bytes,
        "",
        cfg,
        Vec::new(),
        BTreeMap::new(),
        Vec::new(),
        "test-build".into(),
        "abc123".into(),
    )
    .expect("boot default vm");
    vm_default.step_frame(&[], true);
    let rep_default = ReplayEnvelope::decode(&vm_default.export_replay_bytes().unwrap()).unwrap();
    assert_eq!(rep_default.swf_url(), None);
    let save_default = SaveStateEnvelope::decode(
        &vm_default
            .export_save_state_envelope(None, 0, None)
            .unwrap()
            .encode()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(save_default.swf_url(), None);

    // Custom swfUrl must persist via TLV 0x0008 and restore cleanly when caller passes ""
    let custom_url = "https://custom.example.org/app/custom_game.swf";
    let mut vm_custom = DeterministicVm::new_with_options(
        &swf_bytes,
        custom_url,
        cfg,
        Vec::new(),
        BTreeMap::new(),
        Vec::new(),
        "test-build".into(),
        "abc123".into(),
    )
    .expect("boot custom vm");
    vm_custom.step_frame(&[], true);
    vm_custom.step_frame(&[], true);
    let expected_hash = vm_custom.logical_state_hash();

    let rep_custom = ReplayEnvelope::decode(&vm_custom.export_replay_bytes().unwrap()).unwrap();
    assert_eq!(rep_custom.swf_url(), Some(custom_url));
    let rebuilt_from_rep = DeterministicVm::rebuild_from_replay(
        &swf_bytes,
        "",
        &rep_custom,
        2,
        "test-build".into(),
        "abc123".into(),
    )
    .expect("rebuild from custom replay");
    assert_eq!(rebuilt_from_rep.swf_url(), custom_url);
    assert_eq!(rebuilt_from_rep.logical_state_hash(), expected_hash);

    let save_custom = SaveStateEnvelope::decode(
        &vm_custom
            .export_save_state_envelope(None, 0, None)
            .unwrap()
            .encode()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(save_custom.swf_url(), Some(custom_url));
    let rebuilt_from_save = DeterministicVm::rebuild_from_save_state_recipe(
        &swf_bytes,
        "",
        &save_custom,
        "test-build".into(),
        "abc123".into(),
    )
    .expect("rebuild from custom save");
    assert_eq!(rebuilt_from_save.swf_url(), custom_url);
    assert_eq!(rebuilt_from_save.logical_state_hash(), expected_hash);
}

#[test]
fn merge_sols_vs_import_sols_keeps_cached_sol_count_in_sync() {
    let swf_bytes = repo_swf("avm1/date/test.swf");
    let cfg = DeterministicConfig::new(0x5555_6666, 1_700_000_000_000).with_fixed_fps(Some(60.0));
    let mut vm = DeterministicVm::new_with_options(
        &swf_bytes,
        "",
        cfg,
        vec![("slot_a".into(), vec![1, 2, 3])],
        BTreeMap::new(),
        Vec::new(),
        "test-build".into(),
        "abc123".into(),
    )
    .expect("boot vm");
    assert_eq!(vm.sol_count(), 1);

    vm.merge_sols(&[("slot_b".into(), vec![4, 5])]);
    assert_eq!(vm.sol_count(), 2);
    let exported = vm.export_sols();
    assert!(exported.iter().any(|(k, v)| k == "slot_a" && v == &[1, 2, 3]));
    assert!(exported.iter().any(|(k, v)| k == "slot_b" && v == &[4, 5]));

    vm.import_sols(&[("slot_c".into(), vec![9])]);
    assert_eq!(vm.sol_count(), 1);
    let replaced = vm.export_sols();
    assert_eq!(replaced, vec![("slot_c".to_string(), vec![9])]);
}

#[test]
fn rebuild_from_save_state_rejects_frame_index_beyond_recipe_and_evicts_sol_cache() {
    let swf_bytes = repo_swf("avm1/date/test.swf");
    let cfg = DeterministicConfig::new(0x7777_8888, 1_700_000_000_000).with_fixed_fps(Some(60.0));
    let mut vm = DeterministicVm::new_with_options(
        &swf_bytes,
        "",
        cfg,
        Vec::new(),
        BTreeMap::new(),
        Vec::new(),
        "test-build".into(),
        "abc123".into(),
    )
    .expect("boot vm");
    for _ in 0..3 {
        vm.step_frame(&[], true);
    }
    let replay_bytes = vm.export_replay_bytes().expect("export replay");
    let mut bad_save = vm.export_save_state_envelope(None, 0, None).expect("export save");
    bad_save.canonical_recipe = replay_bytes;
    bad_save.frame_index = 99; // exceeds recipe total_frames (3)
    let err = DeterministicVm::rebuild_from_save_state_recipe(
        &swf_bytes,
        "",
        &bad_save,
        "test-build".into(),
        "abc123".into(),
    )
    .err()
    .expect("must reject save.frame_index > replay.total_frames");
    assert!(
        err.contains("exceeds canonical recipe total_frames"),
        "unexpected error: {err}"
    );

    // Mid-session merge_sols + import_sols must survive flush_shared_objects / export_sols cleanly.
    vm.merge_sols(&[("ruffle.det/movie/save".into(), vec![0, 0xBF, 1, 2, 3])]);
    let after_merge = vm.export_sols();
    assert!(
        after_merge
            .iter()
            .any(|(k, v)| k == "ruffle.det/movie/save" && v == &[0, 0xBF, 1, 2, 3])
    );
    vm.import_sols(&[("ruffle.det/movie/save".into(), vec![0, 0xBF, 9, 8, 7])]);
    let after_replace = vm.export_sols();
    assert_eq!(
        after_replace,
        vec![("ruffle.det/movie/save".to_string(), vec![0, 0xBF, 9, 8, 7])]
    );
}

#[test]
fn deterministic_op_count_limit_terminates_infinite_loop_cleanly() {
    // Minimal AVM1 SWF whose frame 1 executes `Action::Jump(-5)` (infinite loop).
    let header = Header {
        compression: Compression::None,
        version: 8,
        stage_size: Rectangle {
            x_min: Twips::ZERO,
            x_max: Twips::from_pixels(200.0),
            y_min: Twips::ZERO,
            y_max: Twips::from_pixels(200.0),
        },
        frame_rate: Fixed8::from_f32(30.0),
        num_frames: 1,
    };
    let infinite_loop_actions: [u8; 6] = [0x99, 0x02, 0x00, 0xFB, 0xFF, 0x00];
    let tags = vec![
        Tag::SetBackgroundColor(Color::WHITE),
        Tag::DoAction(&infinite_loop_actions),
        Tag::ShowFrame,
    ];
    let mut swf_bytes = Vec::new();
    write_swf(&header, &tags, &mut swf_bytes).expect("write infinite loop SWF");

    let cfg = DeterministicConfig::new(0x100F_100F, 1_700_000_000_000)
        .with_fixed_fps(Some(30.0))
        .with_max_timeout_checks(Some(5));

    let mut vm_a = DeterministicVm::new(&swf_bytes, "", cfg, Vec::new(), "b".into(), "c".into())
        .expect("boot infinite loop vm A");
    let mut vm_b = DeterministicVm::new(&swf_bytes, "", cfg, Vec::new(), "b".into(), "c".into())
        .expect("boot infinite loop vm B");

    vm_a.step_frame(&[], true);
    vm_b.step_frame(&[], true);

    assert!(
        vm_a.did_last_frame_hit_op_limit(),
        "infinite-loop SWF must deterministically hit max_timeout_checks"
    );
    assert!(vm_b.did_last_frame_hit_op_limit());
    assert_eq!(vm_a.logical_state_hash(), vm_b.logical_state_hash());

    // Replay and save-state rebuild MUST preserve TLV_MAX_TIMEOUT_CHECKS so capped SWFs
    // terminate identically instead of hanging forever.
    let replay_bytes = vm_a.export_replay_bytes().expect("export capped replay");
    let replay_env = ReplayEnvelope::decode(&replay_bytes).expect("decode capped replay");
    assert_eq!(replay_env.max_timeout_checks(), Some(5));
    let replayed = DeterministicVm::rebuild_from_replay_with_assets(
        &swf_bytes,
        "",
        &replay_env,
        1,
        BTreeMap::new(),
        "b".into(),
        "c".into(),
    )
    .expect("rebuild capped replay");
    assert_eq!(replayed.max_timeout_checks(), Some(5));
    assert!(replayed.did_last_frame_hit_op_limit());
    assert_eq!(replayed.logical_state_hash(), vm_a.logical_state_hash());

    let save_bytes = vm_a
        .export_save_state_envelope(None, 0, None)
        .expect("export capped save state")
        .encode()
        .expect("encode capped save state");
    let save_env = SaveStateEnvelope::decode(&save_bytes).expect("decode capped save state");
    assert_eq!(save_env.max_timeout_checks(), Some(5));
    let rebuilt_save = DeterministicVm::rebuild_from_save_state_recipe_with_assets(
        &swf_bytes,
        "",
        &save_env,
        BTreeMap::new(),
        "b".into(),
        "c".into(),
    )
    .expect("rebuild capped save state");
    assert_eq!(rebuilt_save.max_timeout_checks(), Some(5));
    assert!(rebuilt_save.did_last_frame_hit_op_limit());
    assert_eq!(rebuilt_save.logical_state_hash(), vm_a.logical_state_hash());
}

#[test]
fn full_config_parity_invariant_across_replay_and_save_state() {
    let swf_bytes = repo_swf("avm1/date/test.swf");
    let cfg = DeterministicConfig::new(0xC0FF_EE42_9988_7766, 1_712_345_678_000)
        .with_fixed_fps(Some(45.0))
        .with_timezone_offset_secs(-18_000)
        .with_max_timeout_checks(Some(750));
    let params = vec![("level".to_string(), "7".to_string()), ("mode".to_string(), "hard".to_string())];
    let init_sols = vec![("save_slot".to_string(), vec![0, 0xBF, 1, 2, 3])];
    let mut assets = BTreeMap::new();
    assets.insert("extra.txt".to_string(), b"hello-det".to_vec());

    let mut vm = DeterministicVm::new_with_options(
        &swf_bytes,
        "https://game.example.test/v3/arena.swf",
        cfg,
        init_sols,
        assets.clone(),
        params.clone(),
        "build-x".into(),
        "commit-x".into(),
    )
    .expect("boot full-config vm");

    for f in 0..6 {
        let evs = if f == 2 {
            vec![ReplayInputEvent::MouseMove { x: 42.0, y: 84.0 }]
        } else {
            Vec::new()
        };
        vm.step_frame(&evs, f == 5);
    }

    let replay_env = ReplayEnvelope::decode(&vm.export_replay_bytes().unwrap()).unwrap();
    assert_eq!(replay_env.timezone_offset_secs(), Some(-18_000));
    assert_eq!(replay_env.parameters(), params);
    assert_eq!(replay_env.swf_url(), Some("https://game.example.test/v3/arena.swf"));
    assert_eq!(replay_env.max_timeout_checks(), Some(750));

    let replayed = DeterministicVm::rebuild_from_replay_with_assets(
        &swf_bytes,
        "",
        &replay_env,
        6,
        assets.clone(),
        "build-y".into(),
        "commit-y".into(),
    )
    .expect("rebuild full-config replay");
    assert_eq!(replayed.timezone_offset_secs(), -18_000);
    assert_eq!(replayed.parameters(), params.as_slice());
    assert_eq!(replayed.max_timeout_checks(), Some(750));
    assert_eq!(replayed.logical_state_hash(), vm.logical_state_hash());

    let save_bytes = vm.export_save_state_envelope(None, 0, None).unwrap().encode().unwrap();
    let save_env = SaveStateEnvelope::decode(&save_bytes).unwrap();
    assert_eq!(save_env.timezone_offset_secs(), Some(-18_000));
    assert_eq!(save_env.parameters(), params);
    assert_eq!(save_env.swf_url(), Some("https://game.example.test/v3/arena.swf"));
    assert_eq!(save_env.max_timeout_checks(), Some(750));

    let rebuilt = DeterministicVm::rebuild_from_save_state_recipe_with_assets(
        &swf_bytes,
        "",
        &save_env,
        assets,
        "build-z".into(),
        "commit-z".into(),
    )
    .expect("rebuild full-config save state");
    assert_eq!(rebuilt.timezone_offset_secs(), -18_000);
    assert_eq!(rebuilt.parameters(), params.as_slice());
    assert_eq!(rebuilt.max_timeout_checks(), Some(750));
    assert_eq!(rebuilt.logical_state_hash(), vm.logical_state_hash());
}

#[test]
fn logical_state_hash_is_invariant_between_render_true_and_false() {
    let swf_bytes = repo_swf("avm2/bitmapdata_draw/test.swf");
    let cfg = DeterministicConfig::new(0x9988_7766, 1_700_000_000_000).with_fixed_fps(Some(60.0));
    let mut vm_rendered =
        DeterministicVm::new(&swf_bytes, "", cfg, Vec::new(), "b".into(), "c".into()).unwrap();
    let mut vm_headless =
        DeterministicVm::new(&swf_bytes, "", cfg, Vec::new(), "b".into(), "c".into()).unwrap();

    for f in 0..10 {
        vm_rendered.step_frame(&[], true);
        vm_headless.step_frame(&[], false);
        assert_eq!(
            vm_rendered.logical_state_hash(),
            vm_headless.logical_state_hash(),
            "logical_state_hash must match between render:true and render:false at frame {}",
            f + 1
        );
    }
}

#[test]
fn input_event_op_limit_persists_across_step_frame() {
    // Build a 1-frame AVM1 SWF defining `_root.onMouseDown = function() { while(true) {} }`.
    let header = Header {
        compression: Compression::None,
        version: 8,
        stage_size: Rectangle {
            x_min: Twips::ZERO,
            x_max: Twips::from_pixels(200.0),
            y_min: Twips::ZERO,
            y_max: Twips::from_pixels(200.0),
        },
        frame_rate: Fixed8::from_f32(30.0),
        num_frames: 1,
    };
    let infinite_loop_body: [u8; 5] = [0x99, 0x02, 0x00, 0xFB, 0xFF];
    let mut actions = Vec::new();
    {
        let mut writer = swf::avm1::write::Writer::new(&mut actions);
        writer
            .write_action(&swf::avm1::types::Action::DefineFunction(
                swf::avm1::types::DefineFunction {
                    name: "onMouseDown".into(),
                    params: vec![],
                    actions: &infinite_loop_body,
                },
            ))
            .expect("write DefineFunction");
    }
    actions.push(0x00); // ActionEnd
    let tags = vec![
        Tag::SetBackgroundColor(Color::WHITE),
        Tag::DoAction(&actions),
        Tag::ShowFrame,
    ];
    let mut swf_bytes = Vec::new();
    write_swf(&header, &tags, &mut swf_bytes).expect("write mouse-loop SWF");

    let cfg = DeterministicConfig::new(0xBEEF_1234, 1_700_000_000_000)
        .with_fixed_fps(Some(30.0))
        .with_max_timeout_checks(Some(4));
    let mut vm = DeterministicVm::new(&swf_bytes, "", cfg, Vec::new(), "b".into(), "c".into())
        .expect("boot mouse-loop vm");

    // Frame 1 (no click): registers onMouseDown cleanly without hitting op limit.
    vm.step_frame(&[], false);
    assert!(!vm.did_last_frame_hit_op_limit());

    // Frame 2 (click): onMouseDown spins infinitely during handle_event(); step_frame() MUST
    // preserve the timed-out flag instead of clearing it in run_frame().
    vm.step_frame(
        &[ReplayInputEvent::MouseDown {
            x: 50.0,
            y: 50.0,
            button: 0,
        }],
        false,
    );
    assert!(
        vm.did_last_frame_hit_op_limit(),
        "timeout hit during handle_event() must persist through step_frame()"
    );

    // Frame 3 (no click): fresh budget, no timeout.
    vm.step_frame(&[], false);
    assert!(!vm.did_last_frame_hit_op_limit());
}

#[test]
fn interleaved_avm1_vms_have_isolated_property_ids() {
    let swf_bytes = repo_swf("avm1/date/test.swf");
    let cfg = DeterministicConfig::new(0xA1A1_B2B2, 1_700_000_000_000).with_fixed_fps(Some(30.0));

    let mut vm_solo =
        DeterministicVm::new(&swf_bytes, "", cfg, Vec::new(), "b".into(), "c".into()).unwrap();
    for _ in 0..8 {
        vm_solo.step_frame(&[], true);
    }

    let mut vm_a =
        DeterministicVm::new(&swf_bytes, "", cfg, Vec::new(), "b".into(), "c".into()).unwrap();
    let mut vm_b =
        DeterministicVm::new(&swf_bytes, "", cfg, Vec::new(), "b".into(), "c".into()).unwrap();
    for _ in 0..8 {
        vm_a.step_frame(&[], true);
        vm_b.step_frame(&[], true);
    }

    assert_eq!(vm_a.logical_state_hash(), vm_solo.logical_state_hash());
    assert_eq!(vm_b.logical_state_hash(), vm_solo.logical_state_hash());
    assert_eq!(vm_a.last_render_digest(), vm_solo.last_render_digest());
    assert_eq!(vm_b.last_render_digest(), vm_solo.last_render_digest());
}

#[test]
fn custom_base_url_and_lazy_asset_resolver_load_child_swf_and_persist_tlv() {
    let parent_swf = repo_swf("avm1/loadmovie/test.swf");
    let child_swf = repo_swf("avm1/loadmovie/target.swf");
    let swf_url = "https://sitelock.example.test/games/hw/preloader.swf";
    let base_url = "https://cdn.example.test/hw/assets";
    let cfg = DeterministicConfig::new(0x4C41_5A59, 1_700_000_000_000).with_fixed_fps(Some(30.0));

    let mut vm = DeterministicVm::new_with_full_options(
        &parent_swf,
        swf_url,
        Some(base_url),
        cfg,
        Vec::new(),
        BTreeMap::new(),
        true,
        Vec::new(),
        "build-lazy".into(),
        "commit-lazy".into(),
    )
    .expect("boot lazy vm");
    vm.set_capture_traces(true);
    assert_eq!(vm.swf_url(), swf_url);
    assert_eq!(vm.base_url(), Some(base_url));
    assert_eq!(vm.effective_base_url(), "https://cdn.example.test/hw/assets/");

    let mut resolved_urls = Vec::new();
    let mut traces = Vec::new();
    for _ in 0..8 {
        vm.step_frame(&[], true);
        while vm.has_pending_asset_requests() {
            for req in vm.pending_asset_requests() {
                resolved_urls.push(req.resolved_url.clone());
                assert_eq!(
                    req.resolved_url,
                    "https://cdn.example.test/hw/assets/target.swf"
                );
                vm.provide_virtual_asset(&req.resolved_url, &child_swf);
            }
        }
        traces.extend(vm.drain_traces());
    }
    assert_eq!(
        resolved_urls,
        vec!["https://cdn.example.test/hw/assets/target.swf".to_string()],
        "child SWF must be resolved lazily against custom base_url"
    );
    assert!(
        traces.iter().any(|t| t.contains("Child movie loaded!")),
        "expected child SWF trace after lazy provide_virtual_asset, got: {traces:?}"
    );

    // Export RFRP and RFSS and verify TLV_BASE_URL (0x000A) persists and restores.
    let rep_env = vm.export_replay_envelope();
    assert_eq!(rep_env.swf_url(), Some(swf_url));
    assert_eq!(rep_env.base_url(), Some(base_url));
    let rep_bytes = rep_env.encode().expect("encode replay");
    let rep_dec = ReplayEnvelope::decode(&rep_bytes).expect("decode replay");
    assert_eq!(rep_dec.base_url(), Some(base_url));

    let save_env = vm
        .export_save_state_envelope(None, 0, None)
        .expect("export save");
    assert_eq!(save_env.swf_url(), Some(swf_url));
    assert_eq!(save_env.base_url(), Some(base_url));
    let save_bytes = save_env.encode().expect("encode save");
    let save_dec = SaveStateEnvelope::decode(&save_bytes).expect("decode save");
    assert_eq!(save_dec.base_url(), Some(base_url));

    // Rebuilding the lazy-mode envelopes via `rebuild_from_*_with_resolver` restores
    // swf_url, TLV_BASE_URL, resolves target.swf on demand, and matches logical_state_hash()!
    let rebuilt_lazy_rep = DeterministicVm::rebuild_from_replay_with_resolver(
        &parent_swf,
        "",
        &rep_dec,
        8,
        BTreeMap::new(),
        "build-lazy".into(),
        "commit-lazy".into(),
        |req| {
            assert_eq!(
                req.resolved_url,
                "https://cdn.example.test/hw/assets/target.swf"
            );
            Ok(Some((child_swf.clone(), None)))
        },
    )
    .expect("rebuild from lazy replay with resolver");
    assert_eq!(rebuilt_lazy_rep.swf_url(), swf_url);
    assert_eq!(rebuilt_lazy_rep.base_url(), Some(base_url));
    assert_eq!(rebuilt_lazy_rep.logical_state_hash(), vm.logical_state_hash());

    let rebuilt_lazy_save = DeterministicVm::rebuild_from_save_state_recipe_with_resolver(
        &parent_swf,
        "",
        &save_dec,
        BTreeMap::new(),
        "build-lazy".into(),
        "commit-lazy".into(),
        |req| {
            assert_eq!(
                req.resolved_url,
                "https://cdn.example.test/hw/assets/target.swf"
            );
            Ok(Some((child_swf.clone(), None)))
        },
    )
    .expect("rebuild from lazy save recipe with resolver");
    assert_eq!(rebuilt_lazy_save.swf_url(), swf_url);
    assert_eq!(rebuilt_lazy_save.base_url(), Some(base_url));
    assert_eq!(rebuilt_lazy_save.logical_state_hash(), vm.logical_state_hash());

    // Pre-packed VM with the same custom base_url + asset bundle emits TLV_BASE_URL and
    // TLV_ASSET_MANIFEST_SHA256, and full rebuild reproduces identical child-SWF state.
    let mut assets = BTreeMap::new();
    assets.insert(
        "https://cdn.example.test/hw/assets/target.swf".to_string(),
        child_swf,
    );
    let mut packed_vm = DeterministicVm::new_with_full_options(
        &parent_swf,
        swf_url,
        Some(base_url),
        DeterministicConfig::new(0x0BEE_F187, 1_710_000_000_000).with_fixed_fps(Some(30.0)),
        Vec::new(),
        assets.clone(),
        false,
        Vec::new(),
        "build-lazy".into(),
        "commit-lazy".into(),
    )
    .expect("boot packed VM with custom base_url");
    packed_vm.set_capture_traces(true);
    let mut packed_traces = Vec::new();
    for _ in 0..8 {
        packed_vm.step_frame(&[], true);
        packed_traces.extend(packed_vm.drain_traces());
    }
    assert!(
        packed_traces.iter().any(|t| t.contains("Child movie loaded!")),
        "packed VM with custom base_url must resolve child SWF"
    );
    let packed_rep_bytes = packed_vm.export_replay_envelope().encode().expect("encode packed replay");
    let packed_rep_dec = ReplayEnvelope::decode(&packed_rep_bytes).expect("decode packed replay");
    let rebuilt_packed_rep = DeterministicVm::rebuild_from_replay_with_assets(
        &parent_swf,
        "",
        &packed_rep_dec,
        8,
        assets.clone(),
        "build-lazy".into(),
        "commit-lazy".into(),
    )
    .expect("rebuild from packed replay with base_url");
    assert_eq!(rebuilt_packed_rep.swf_url(), swf_url);
    assert_eq!(rebuilt_packed_rep.base_url(), Some(base_url));
    assert_eq!(rebuilt_packed_rep.logical_state_hash(), packed_vm.logical_state_hash());

    let packed_save_bytes = packed_vm
        .export_save_state_envelope(None, 0, None)
        .expect("export packed save")
        .encode()
        .expect("encode packed save");
    let packed_save_dec = SaveStateEnvelope::decode(&packed_save_bytes).expect("decode packed save");
    let rebuilt_packed_save = DeterministicVm::rebuild_from_save_state_recipe_with_assets(
        &parent_swf,
        "",
        &packed_save_dec,
        assets,
        "build-lazy".into(),
        "commit-lazy".into(),
    )
    .expect("rebuild from packed save recipe with base_url");
    assert_eq!(rebuilt_packed_save.swf_url(), swf_url);
    assert_eq!(rebuilt_packed_save.base_url(), Some(base_url));
    assert_eq!(rebuilt_packed_save.logical_state_hash(), packed_vm.logical_state_hash());
}

#[test]
fn sitelock_url_vs_custom_base_redirect_and_chained_avm2_lazy_loads() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root");

    // 1. AVM1 MovieClipLoader (`mcl_events_swf_version`): ActionScript observes sitelock `_url`
    //    while relative child SWFs resolve against custom `base_url` (with query string!) and
    //    redirected `final_url` is observed via `mc._url`!
    let mcl_dir = root.join("tests/tests/swfs/avm1/mcl_events_swf_version");
    let mcl_parent = std::fs::read(mcl_dir.join("test.swf")).expect("read mcl test.swf");
    let sitelock_url = "https://sitelock.example.test/games/hw/preloader.swf";
    let custom_base = "https://cdn.example.test/hw/children?ver=9";
    let mut mcl_vm = DeterministicVm::new_with_full_options(
        &mcl_parent,
        sitelock_url,
        Some(custom_base),
        DeterministicConfig::new(0x517E_10C0, 1_710_000_000_000).with_fixed_fps(Some(30.0)),
        Vec::new(),
        BTreeMap::new(),
        true,
        Vec::new(),
        "build-sitelock".into(),
        "commit-sitelock".into(),
    )
    .expect("boot mcl_events_swf_version");
    mcl_vm.set_capture_traces(true);
    let mut mcl_traces = Vec::new();
    for _ in 0..24 {
        mcl_vm.step_frame(&[], false);
        while mcl_vm.has_pending_asset_requests() {
            for req in mcl_vm.pending_asset_requests() {
                assert!(
                    req.resolved_url.starts_with("https://cdn.example.test/hw/children/"),
                    "child must resolve under custom base path even with ?ver=9, got {}",
                    req.resolved_url
                );
                let file_name = req.resolved_url.rsplit('/').next().unwrap();
                if let Ok(bytes) = std::fs::read(mcl_dir.join(file_name)) {
                    let redirect = if file_name == "child5.swf" {
                        Some("https://mirror.example.test/redir/child5_v2.swf")
                    } else {
                        None
                    };
                    mcl_vm.provide_virtual_asset_with_options(
                        &req.resolved_url,
                        redirect,
                        Some(&req.request_key),
                        &bytes,
                    );
                } else {
                    mcl_vm.fail_virtual_asset_with_key(
                        &req.resolved_url,
                        Some(&req.request_key),
                        "404 Not Found",
                    );
                }
            }
        }
        mcl_traces.extend(mcl_vm.drain_traces());
    }
    assert!(
        mcl_traces
            .iter()
            .any(|t| t.contains(&format!("_url={sitelock_url}"))),
        "ActionScript must observe custom sitelock _url, got: {mcl_traces:?}"
    );
    assert!(
        mcl_traces
            .iter()
            .any(|t| t.contains("mc._url=https://mirror.example.test/redir/child5_v2.swf")),
        "ActionScript mc._url must observe redirected final_url, got: {mcl_traces:?}"
    );

    // 2. Chained AVM2 nested Loader (`avm2/loader_loaderurl`: test.swf -> load1.swf -> load2.swf)
    let chain_dir = root.join("tests/tests/swfs/avm2/loader_loaderurl");
    let chain_parent = std::fs::read(chain_dir.join("test.swf")).expect("read chain test.swf");
    let mut chain_vm = DeterministicVm::new_with_full_options(
        &chain_parent,
        "https://sitelock.example.test/chain/test.swf",
        Some("https://cdn.example.test/chain_assets"),
        DeterministicConfig::new(0x0C4A_1401, 1_710_000_000_000).with_fixed_fps(Some(30.0)),
        Vec::new(),
        BTreeMap::new(),
        true,
        Vec::new(),
        "build-chain".into(),
        "commit-chain".into(),
    )
    .expect("boot avm2/loader_loaderurl");
    chain_vm.set_capture_traces(true);
    let mut chain_urls = Vec::new();
    let mut chain_traces = Vec::new();
    for _ in 0..12 {
        chain_vm.step_frame(&[], false);
        while chain_vm.has_pending_asset_requests() {
            for req in chain_vm.pending_asset_requests() {
                chain_urls.push(req.resolved_url.clone());
                let file_name = req.resolved_url.rsplit('/').next().unwrap();
                let bytes = std::fs::read(chain_dir.join(file_name)).expect("read chained child");
                chain_vm.provide_virtual_asset_with_options(
                    &req.resolved_url,
                    None,
                    Some(&req.request_key),
                    &bytes,
                );
            }
        }
        chain_traces.extend(chain_vm.drain_traces());
    }
    assert!(
        chain_urls.iter().any(|u| u.ends_with("/load1.swf"))
            && chain_urls.iter().any(|u| u.ends_with("/load2.swf")),
        "Chained AVM2 Loader must lazily fetch both load1.swf and load2.swf, got: {chain_urls:?}"
    );
    assert!(
        chain_traces.iter().any(|t| t.contains("Loaded #1"))
            && chain_traces.iter().any(|t| t.contains("Loaded #2")),
        "Expected both chained SWF traces, got: {chain_traces:?}"
    );

    // 3. AVM2 URLLoader multi-asset + missing-file IOError + cached constructor reload
    let ul_dir = root.join("tests/tests/swfs/avm2/url_loader");
    let ul_swf = std::fs::read(ul_dir.join("test.swf")).expect("read url_loader test.swf");
    let ul_txt = std::fs::read(ul_dir.join("data.txt")).expect("read data.txt");
    let ul_bin = std::fs::read(ul_dir.join("data.bin")).expect("read data.bin");
    let mut ul_vm = DeterministicVm::new_with_full_options(
        &ul_swf,
        "https://sitelock.example.test/ul/test.swf",
        Some("https://cdn.example.test/ul_data"),
        DeterministicConfig::new(0x0001_0AD0, 1_710_000_000_000).with_fixed_fps(Some(30.0)),
        Vec::new(),
        BTreeMap::new(),
        true,
        Vec::new(),
        "build-ul".into(),
        "commit-ul".into(),
    )
    .expect("boot avm2/url_loader");
    ul_vm.set_capture_traces(true);
    let mut ul_traces = Vec::new();
    for _ in 0..20 {
        ul_vm.step_frame(&[], false);
        while ul_vm.has_pending_asset_requests() {
            for req in ul_vm.pending_asset_requests() {
                if req.resolved_url == "https://cdn.example.test/ul_data/data.txt" {
                    ul_vm.provide_virtual_asset_with_options(
                        &req.resolved_url,
                        None,
                        Some(&req.request_key),
                        &ul_txt,
                    );
                } else if req.resolved_url == "https://cdn.example.test/ul_data/data.bin" {
                    ul_vm.provide_virtual_asset_with_options(
                        &req.resolved_url,
                        None,
                        Some(&req.request_key),
                        &ul_bin,
                    );
                } else {
                    ul_vm.fail_virtual_asset_with_key(
                        &req.resolved_url,
                        Some(&req.request_key),
                        "404 Not Found",
                    );
                }
            }
        }
        ul_traces.extend(ul_vm.drain_traces());
    }
    assert!(ul_traces.iter().any(|t| t.contains("Loaded text:")), "missing text trace: {ul_traces:?}");
    assert!(ul_traces.iter().any(|t| t.contains("Loaded binary with length:")), "missing binary trace: {ul_traces:?}");
    assert!(ul_traces.iter().any(|t| t.contains("IOErrorEvent.IO_ERROR")), "missing IOError trace: {ul_traces:?}");
    assert!(ul_traces.iter().any(|t| t.contains("Loaded using constructor:")), "missing constructor trace: {ul_traces:?}");
}

/// Helper to parse top-level `RFD2` dirty bitmaps + trailing `CCH1` / `DRT1` chunks for
/// regression assertions without pulling in any GPU dependencies.
struct Rfd2ChunkSummary {
    dirty_bitmap_bytes: BTreeMap<u32, usize>,
    cch1_ids: Vec<u32>,
    cch1_filter_count: usize,
    drt1_rects: Vec<(u32, u32, u32, u32, u32)>,
}

fn inspect_rfd2_chunks(pkt: &[u8]) -> Rfd2ChunkSummary {
    assert!(pkt.len() >= 36 && &pkt[0..4] == b"RFD2", "invalid RFD2 header");
    let mut pos = 36usize;
    let read_u32 = |p: &mut usize| -> u32 {
        let v = u32::from_le_bytes(pkt[*p..*p + 4].try_into().unwrap());
        *p += 4;
        v
    };
    let read_u8 = |p: &mut usize| -> u8 {
        let v = pkt[*p];
        *p += 1;
        v
    };
    let skip_fill = |p: &mut usize| {
        let tag = read_u8(p);
        match tag {
            0 => *p += 4,
            1 => {
                *p += 24 + 2;
                let stops = read_u32(p) as usize;
                *p += stops * 8;
            }
            2 => {
                *p += 24 + 4 + 2;
                let stops = read_u32(p) as usize;
                *p += stops * 8;
            }
            3 => *p += 4 + 24 + 2,
            other => panic!("unexpected fill style tag {other}"),
        }
    };
    let skip_ops = |p: &mut usize| {
        let n = read_u32(p) as usize;
        for _ in 0..n {
            match read_u8(p) {
                0 | 1 => *p += 8,
                2 => *p += 16,
                3 => *p += 24,
                other => panic!("unexpected op tag {other}"),
            }
        }
    };

    let freed_shapes = read_u32(&mut pos) as usize;
    pos += freed_shapes * 4;
    let freed_bitmaps = read_u32(&mut pos) as usize;
    pos += freed_bitmaps * 4;

    let dirty_shapes = read_u32(&mut pos) as usize;
    for _ in 0..dirty_shapes {
        let _id = read_u32(&mut pos);
        let path_count = read_u32(&mut pos) as usize;
        for _ in 0..path_count {
            match read_u8(&mut pos) {
                0 => {
                    let _even_odd = read_u8(&mut pos);
                    skip_fill(&mut pos);
                    skip_ops(&mut pos);
                }
                1 => {
                    pos += 4 + 1 + 1 + 4 + 1;
                    skip_fill(&mut pos);
                    skip_ops(&mut pos);
                }
                other => panic!("unexpected path tag {other}"),
            }
        }
    }

    let dirty_bitmaps = read_u32(&mut pos) as usize;
    let mut dirty_bitmap_bytes = BTreeMap::new();
    for _ in 0..dirty_bitmaps {
        let id = read_u32(&mut pos);
        let _w = read_u32(&mut pos);
        let _h = read_u32(&mut pos);
        let byte_len = read_u32(&mut pos) as usize;
        pos += byte_len;
        dirty_bitmap_bytes.insert(id, byte_len);
    }

    let cmd_len = read_u32(&mut pos) as usize;
    pos += cmd_len;
    let pcm_count = read_u32(&mut pos) as usize;
    pos += pcm_count * 4;

    let mut cch1_ids = Vec::new();
    let mut cch1_filter_count = 0usize;
    let mut drt1_rects = Vec::new();
    while pos + 8 <= pkt.len() {
        let magic = &pkt[pos..pos + 4];
        pos += 4;
        if magic == b"CCH1" {
            let count = read_u32(&mut pos) as usize;
            for _ in 0..count {
                let id = read_u32(&mut pos);
                let _w = read_u32(&mut pos);
                let _h = read_u32(&mut pos);
                pos += 4; // clear color
                let vc_cmd_len = read_u32(&mut pos) as usize;
                pos += vc_cmd_len;
                let vc_filt_len = read_u32(&mut pos) as usize;
                if vc_filt_len >= 4 {
                    let fc = u32::from_le_bytes(pkt[pos..pos + 4].try_into().unwrap()) as usize;
                    cch1_filter_count += fc;
                }
                pos += vc_filt_len;
                cch1_ids.push(id);
            }
        } else if magic == b"DRT1" {
            let count = read_u32(&mut pos) as usize;
            for _ in 0..count {
                let id = read_u32(&mut pos);
                let rx = read_u32(&mut pos);
                let ry = read_u32(&mut pos);
                let rw = read_u32(&mut pos);
                let rh = read_u32(&mut pos);
                let byte_len = read_u32(&mut pos) as usize;
                assert_eq!(byte_len, (rw as usize) * (rh as usize) * 4);
                pos += byte_len;
                drt1_rects.push((id, rx, ry, rw, rh));
            }
        } else {
            break;
        }
    }

    Rfd2ChunkSummary {
        dirty_bitmap_bytes,
        cch1_ids,
        cch1_filter_count,
        drt1_rects,
    }
}

#[test]
fn rfd2_cch1_deferred_filter_cache_unchanged_skip_and_post_restore_sync_regression() {
    let swf = repo_swf("visual/filters/glow/test.swf");
    let cfg = DeterministicConfig::new(0xC001_CAFE, 1_700_000_000_000).with_fixed_fps(Some(30.0));
    let mut vm = DeterministicVm::new(
        &swf,
        "",
        cfg,
        Vec::new(),
        DEFAULT_WASM_BUILD_ID.to_string(),
        String::new(),
    )
    .expect("boot glow filter SWF");

    // Frame 1: Glow filter must emit a CCH1 vector cache entry with 0-byte dirty_bitmaps
    // placeholder (avoiding multi-MB per-frame CPU rasterization on RFD2 packets).
    let pkt1 = vm.step_frame(&[], true);
    let s1 = inspect_rfd2_chunks(&pkt1);
    assert!(
        !s1.cch1_ids.is_empty(),
        "visual/filters/glow/test.swf must emit at least one CCH1 vector cache"
    );
    assert!(
        s1.cch1_filter_count >= 1,
        "CCH1 chunk must serialize the Glow filter descriptor"
    );
    for id in &s1.cch1_ids {
        if let Some(&bytes) = s1.dirty_bitmap_bytes.get(id) {
            assert_eq!(
                bytes, 0,
                "CCH1-backed bitmap {id} must emit 0 RGBA bytes in dirty_bitmaps, got {bytes}"
            );
        }
    }

    // Frame 2: Unchanged static filtered display list must skip redundant CCH1/bitmap re-uploads.
    let pkt2 = vm.step_frame(&[], true);
    let s2 = inspect_rfd2_chunks(&pkt2);
    assert!(
        s2.cch1_ids.is_empty(),
        "Unchanged static filter frame must not re-emit CCH1 caches (got {:?})",
        s2.cch1_ids
    );
    let f2_bitmap_bytes: usize = s2.dirty_bitmap_bytes.values().sum();
    assert_eq!(
        f2_bitmap_bytes, 0,
        "Unchanged static filter frame must emit 0 dirty bitmap bytes, got {f2_bitmap_bytes}"
    );

    // Lazy SoftCanvas CPU materialization (`render_frame_rgba`) must still render non-blank
    // filtered pixels even though RFD2 deferred CPU rasterization!
    let (w, h, rgba) = vm.render_frame_rgba();
    assert!(w > 0 && h > 0 && rgba.len() == (w as usize) * (h as usize) * 4);
    let mut unique_colors = std::collections::BTreeSet::new();
    for px in rgba.as_chunks::<4>().0 {
        unique_colors.insert(*px);
    }
    assert!(
        unique_colors.len() >= 4,
        "Lazy SoftCanvas materialization of CCH1 glow filter must produce multi-color anti-aliased glow, got {} unique colors",
        unique_colors.len()
    );

    // post_restore_sync() (used on save-state restore & Libretro hw_context_reset) MUST
    // re-emit every active CCH1 vector cache so a freshly cleared GPU presenter restores filters!
    vm.post_restore_sync();
    let restore_pkt = vm.render_current_frame_packet();
    let s_restore = inspect_rfd2_chunks(&restore_pkt);
    assert_eq!(
        s_restore.cch1_ids.len(),
        s1.cch1_ids.len(),
        "post_restore_sync must re-emit all active CCH1 caches"
    );
}

#[test]
fn rfd2_drt1_and_bitmap_data_deterministic_render_regression() {
    let swf = repo_swf("avm2/bitmapdata_sync/test.swf");
    let cfg = DeterministicConfig::new(0xD871_1234, 1_700_000_000_000).with_fixed_fps(Some(30.0));
    let mut vm_a = DeterministicVm::new(
        &swf,
        "",
        cfg,
        Vec::new(),
        DEFAULT_WASM_BUILD_ID.to_string(),
        String::new(),
    )
    .expect("boot bitmapdata_sync A");
    let mut vm_b = DeterministicVm::new(
        &swf,
        "",
        cfg,
        Vec::new(),
        DEFAULT_WASM_BUILD_ID.to_string(),
        String::new(),
    )
    .expect("boot bitmapdata_sync B");

    let mut total_drt1_rects = 0usize;
    let mut save_blob_frame2 = None;
    for frame in 0..6 {
        let pkt_a = vm_a.step_frame(&[], true);
        let pkt_b = vm_b.step_frame(&[], true);
        assert_eq!(pkt_a, pkt_b, "RFD2 + DRT1 packets must be bit-identical across instances");
        let summary = inspect_rfd2_chunks(&pkt_a);
        total_drt1_rects += summary.drt1_rects.len();
        if frame == 1 {
            let env = vm_a
                .export_save_state_envelope(None, 0, None)
                .expect("export RFSS at frame 2");
            save_blob_frame2 = Some(env.encode().expect("encode RFSS at frame 2"));
        }
    }
    assert!(
        total_drt1_rects > 0,
        "Expected avm2/bitmapdata_sync to emit DRT1 dirty-rect sub-upload chunks across frames"
    );
    let (wa, ha, rgba_a) = vm_a.render_frame_rgba();
    let (wb, hb, rgba_b) = vm_b.render_frame_rgba();
    assert_eq!((wa, ha), (wb, hb));
    assert_eq!(rgba_a, rgba_b, "Lazy CPU render_frame_rgba must match across instances");

    // Verify RFSS save-state rebuild at frame 2 + resimulation to frame 6 reproduces bit-identical
    // BitmapData pixels and DRT1 packets.
    let decoded = SaveStateEnvelope::decode(&save_blob_frame2.expect("save blob at frame 2"))
        .expect("decode RFSS at frame 2");
    let mut vm_rebuilt = DeterministicVm::rebuild_from_save_state_recipe(
        &swf,
        "",
        &decoded,
        DEFAULT_WASM_BUILD_ID.to_string(),
        String::new(),
    )
    .expect("rebuild from frame 2 RFSS");
    for _ in 2..6 {
        let _ = vm_rebuilt.step_frame(&[], true);
    }
    let (_, _, rgba_rebuilt) = vm_rebuilt.render_frame_rgba();
    assert_eq!(
        rgba_rebuilt, rgba_b,
        "BitmapData pixels after RFSS rebuild + resimulation must remain bit-identical"
    );
}
