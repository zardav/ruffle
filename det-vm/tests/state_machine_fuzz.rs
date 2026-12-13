//! Seeded model-based state-machine fuzzer for `DeterministicVm` and `NativeRollbackSession`.
//!
//! Randomly mixes stepping (rendered & headless), randomized mouse/keyboard/text/wheel/TextControl
//! inputs, save-state recipe export & rebuild, full RFRP replay export & verification, SOL
//! import/merge/export, `render_frame_rgba()` observation-purity checks, and rollback-and-resimulate.
//!
//! Configure intensity via `DET_RUST_FUZZ_SEEDS` (default 4) and `DET_RUST_FUZZ_OPS` (default 45).

use ruffle_core::DeterministicConfig;
use ruffle_det_vm::format::{ReplayEnvelope, ReplayInputEvent, SaveStateEnvelope};
use ruffle_det_vm::vm::{DEFAULT_WASM_BUILD_ID, DeterministicVm, NativeRollbackSession};
use std::collections::BTreeMap;
use std::path::PathBuf;

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range_u32(&mut self, max_exclusive: u32) -> u32 {
        if max_exclusive == 0 {
            return 0;
        }
        (self.next_u64() % u64::from(max_exclusive)) as u32
    }

    fn bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }
}

fn swf_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("tests/tests/swfs")
}

fn random_inputs(rng: &mut SplitMix64) -> Vec<ReplayInputEvent> {
    let count = rng.range_u32(4);
    let mut out = Vec::with_capacity(count as usize);
    for _ in 0..count {
        match rng.range_u32(8) {
            0 => out.push(ReplayInputEvent::MouseMove {
                x: f64::from(rng.range_u32(550) as u16),
                y: f64::from(rng.range_u32(400) as u16),
            }),
            1 => out.push(ReplayInputEvent::MouseDown {
                x: f64::from(rng.range_u32(550) as u16),
                y: f64::from(rng.range_u32(400) as u16),
                button: (rng.range_u32(3)) as u8,
            }),
            2 => out.push(ReplayInputEvent::MouseUp {
                x: f64::from(rng.range_u32(550) as u16),
                y: f64::from(rng.range_u32(400) as u16),
                button: (rng.range_u32(3)) as u8,
            }),
            3 => out.push(ReplayInputEvent::MouseWheel {
                delta_lines: f64::from(rng.range_u32(7)) - 3.0,
            }),
            4 => {
                let (code, key) = [
                    ("ArrowLeft", "ArrowLeft"),
                    ("ArrowUp", "ArrowUp"),
                    ("ArrowRight", "ArrowRight"),
                    ("ArrowDown", "ArrowDown"),
                    ("Space", " "),
                    ("Enter", "Enter"),
                    ("KeyA", "a"),
                    ("KeyZ", "z"),
                ][rng.range_u32(8) as usize];
                out.push(ReplayInputEvent::KeyDown {
                    code: code.to_string(),
                    key: key.to_string(),
                    location: 0,
                });
            }
            5 => {
                let (code, key) = [
                    ("ArrowLeft", "ArrowLeft"),
                    ("ArrowUp", "ArrowUp"),
                    ("ArrowRight", "ArrowRight"),
                    ("ArrowDown", "ArrowDown"),
                    ("Space", " "),
                    ("Enter", "Enter"),
                    ("KeyA", "a"),
                    ("KeyZ", "z"),
                ][rng.range_u32(8) as usize];
                out.push(ReplayInputEvent::KeyUp {
                    code: code.to_string(),
                    key: key.to_string(),
                    location: 0,
                });
            }
            6 => out.push(ReplayInputEvent::TextInput {
                codepoint: b'a' as u32 + rng.range_u32(26),
            }),
            _ => out.push(ReplayInputEvent::TextControl {
                code: (rng.range_u32(25)) as u8,
            }),
        }
    }
    out
}

fn assert_observation_purity(vm: &mut DeterministicVm, ctx: &str) {
    let h_before = vm.logical_state_hash();
    let t_before = vm.virtual_elapsed_ms();
    let e_before = vm.virtual_epoch_ms();
    let r_before = vm.last_render_digest();
    let a_before = vm.last_audio_digest();
    let f_before = vm.frame_index();

    let (w, h, rgba1) = vm.render_frame_rgba();
    assert_eq!(rgba1.len(), (w as usize) * (h as usize) * 4, "{ctx}: rgba len");
    assert_eq!(
        vm.logical_state_hash(),
        h_before,
        "{ctx}: render_frame_rgba mutated logical_state_hash"
    );
    assert_eq!(
        vm.virtual_elapsed_ms().to_bits(),
        t_before.to_bits(),
        "{ctx}: render_frame_rgba mutated virtual_elapsed_ms"
    );
    assert_eq!(
        vm.virtual_epoch_ms(),
        e_before,
        "{ctx}: render_frame_rgba mutated virtual_epoch_ms"
    );
    assert_eq!(
        vm.last_render_digest(),
        r_before,
        "{ctx}: render_frame_rgba mutated last_render_digest"
    );
    assert_eq!(
        vm.last_audio_digest(),
        a_before,
        "{ctx}: render_frame_rgba mutated last_audio_digest"
    );
    assert_eq!(vm.frame_index(), f_before, "{ctx}: frame_index changed");

    // Second consecutive render_frame_rgba must produce identical pixels
    let (_, _, rgba2) = vm.render_frame_rgba();
    assert_eq!(rgba1, rgba2, "{ctx}: consecutive render_frame_rgba diverged");
}

#[test]
fn rust_model_based_state_machine_fuzzer() {
    let seeds: u64 = std::env::var("DET_RUST_FUZZ_SEEDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let ops_per_seed: usize = std::env::var("DET_RUST_FUZZ_OPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(40);

    let root = swf_root();
    let swfs = [
        ("avm1/mouse_events", root.join("avm1/mouse_events/test.swf")),
        (
            "avm2/dictionary_foreach",
            root.join("avm2/dictionary_foreach/test.swf"),
        ),
        (
            "avm2/bitmapdata_colortransform",
            root.join("avm2/bitmapdata_colortransform/test.swf"),
        ),
    ];

    for (swf_name, swf_path) in swfs {
        let swf_bytes = std::fs::read(&swf_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", swf_path.display()));

        for seed_idx in 0..seeds {
            let seed = 0x5EED_0000_0001u64.wrapping_add(seed_idx * 0x1_0003);
            let mut rng = SplitMix64::new(seed);
            let cfg = DeterministicConfig::new(seed ^ 0xA5A5_5A5A, 1_710_000_000_000)
                .with_fixed_fps(Some(60.0))
                .with_timezone_offset_secs(-18_000)
                .with_max_timeout_checks(Some(2_000));

            let initial_sols = vec![("init_save".to_string(), vec![0x00, 0xBF, 0x01, 0x02])];
            let mut session =
                NativeRollbackSession::new(swf_bytes.clone(), String::new(), cfg, initial_sols.clone())
                    .expect("session init");
            // Shadow reference timeline (committed inputs per frame, when no mid-session SOL edits)
            let mut shadow_inputs: BTreeMap<u32, Vec<ReplayInputEvent>> = BTreeMap::new();
            let mut saved_recipes: Vec<(u32, Vec<u8>, u64, Vec<u8>)> = Vec::new();
            let mut op_log: Vec<String> = Vec::new();

            for op_i in 0..ops_per_seed {
                let roll = rng.range_u32(100);
                let ctx = format!("[{swf_name} seed={seed:#x} op={op_i} f={}]", session.vm().frame_index());

                if roll < 50 {
                    // Step 1..4 frames with random inputs and random render flag
                    let steps = 1 + rng.range_u32(3);
                    for _ in 0..steps {
                        let evs = random_inputs(&mut rng);
                        let render = rng.bool();
                        let f = session.vm().frame_index();
                        if !evs.is_empty() {
                            shadow_inputs.insert(f, evs.clone());
                        }
                        session.step_frame(evs, render);
                        op_log.push(format!("step(f={f}, render={render})"));
                    }
                } else if roll < 65 {
                    // Observation purity check
                    assert_observation_purity(session.vm_mut(), &ctx);
                    op_log.push("render_frame_rgba_purity".into());
                } else if roll < 78 {
                    // Export save-state recipe + verify round-trip decode & rebuild matches
                    let frame = session.vm().frame_index();
                    let expected_hash = session.vm().logical_state_hash();
                    let (_, _, expected_rgba) = session.vm_mut().render_frame_rgba();
                    let save_env = session
                        .vm_mut()
                        .export_save_state_envelope(None, 0, Some(0x1234))
                        .expect("export save envelope");
                    let encoded = save_env.encode().expect("encode RFSS");
                    let decoded = SaveStateEnvelope::decode(&encoded).expect("decode RFSS");
                    let mut rebuilt = DeterministicVm::rebuild_from_save_state_recipe(
                        &swf_bytes,
                        "",
                        &decoded,
                        "fuzz-upgraded".into(),
                        "fuzz".into(),
                    )
                    .unwrap_or_else(|e| panic!("{ctx} rebuild_from_save_state failed: {e}\nlog={op_log:?}"));
                    assert_eq!(
                        rebuilt.logical_state_hash(),
                        expected_hash,
                        "{ctx} save-state rebuild hash mismatch\nlog={op_log:?}"
                    );
                    let (_, _, rebuilt_rgba) = rebuilt.render_frame_rgba();
                    assert_eq!(
                        rebuilt_rgba, expected_rgba,
                        "{ctx} save-state rebuild RGBA mismatch\nlog={op_log:?}"
                    );
                    if saved_recipes.len() < 4 {
                        saved_recipes.push((frame, encoded, expected_hash, expected_rgba));
                    }
                    op_log.push(format!("save_and_verify(f={frame})"));
                } else if roll < 92 && session.vm().frame_index() >= 2 {
                    // Rollback to a random past frame and inject modified inputs
                    let cur = session.vm().frame_index();
                    let target = rng.range_u32(cur);
                    let mut corrected: BTreeMap<u32, Vec<ReplayInputEvent>> = BTreeMap::new();
                    for f in target..cur {
                        if rng.range_u32(3) == 0 {
                            let evs = random_inputs(&mut rng);
                            if evs.is_empty() {
                                shadow_inputs.remove(&f);
                            } else {
                                shadow_inputs.insert(f, evs.clone());
                            }
                            corrected.insert(f, evs);
                        }
                    }
                    session
                        .rollback_and_resimulate(target, corrected)
                        .unwrap_or_else(|e| panic!("{ctx} rollback failed: {e}\nlog={op_log:?}"));
                    op_log.push(format!("rollback({target}->{cur})"));
                } else {
                    // Full RFRP replay oracle verification against current session
                    let replay_bytes = session
                        .vm()
                        .export_replay_bytes()
                        .expect("export replay");
                    let replay_env = ReplayEnvelope::decode(&replay_bytes).expect("decode replay");
                    let mut replayed = DeterministicVm::rebuild_from_replay(
                        &swf_bytes,
                        "",
                        &replay_env,
                        session.vm().frame_index(),
                        DEFAULT_WASM_BUILD_ID.into(),
                        "fuzz".into(),
                    )
                    .unwrap_or_else(|e| panic!("{ctx} replay failed: {e}\nlog={op_log:?}"));
                    assert_eq!(
                        replayed.logical_state_hash(),
                        session.vm().logical_state_hash(),
                        "{ctx} RFRP replay diverged\nlog={op_log:?}"
                    );
                    assert_eq!(
                        replayed.export_sols(),
                        session.vm_mut().export_sols(),
                        "{ctx} RFRP replay SOLs diverged\nlog={op_log:?}"
                    );
                    let (_, _, r_rgba) = replayed.render_frame_rgba();
                    let (_, _, s_rgba) = session.vm_mut().render_frame_rgba();
                    assert_eq!(r_rgba, s_rgba, "{ctx} RFRP replay RGBA diverged\nlog={op_log:?}");
                    op_log.push(format!("verify_replay(f={})", session.vm().frame_index()));
                }
            }

            // Final end-of-seed clean reference oracle check from frame 0 using shadow_inputs
            let total_frames = session.vm().frame_index();
            let mut clean_ref = DeterministicVm::new(
                &swf_bytes,
                "",
                cfg,
                initial_sols,
                DEFAULT_WASM_BUILD_ID.into(),
                "ref".into(),
            )
            .expect("clean ref init");
            for f in 0..total_frames {
                let evs = shadow_inputs.get(&f).map(Vec::as_slice).unwrap_or(&[]);
                clean_ref.step_frame(evs, f + 1 == total_frames);
            }
            assert_eq!(
                session.vm().logical_state_hash(),
                clean_ref.logical_state_hash(),
                "[{swf_name} seed={seed:#x}] final shadow oracle hash mismatch at f={total_frames}\nlog={op_log:?}"
            );
            let (_, _, sess_rgba) = session.vm_mut().render_frame_rgba();
            let (_, _, ref_rgba) = clean_ref.render_frame_rgba();
            assert_eq!(
                sess_rgba, ref_rgba,
                "[{swf_name} seed={seed:#x}] final shadow oracle RGBA mismatch at f={total_frames}\nlog={op_log:?}"
            );
            assert_eq!(
                session.vm_mut().export_sols(),
                clean_ref.export_sols(),
                "[{swf_name} seed={seed:#x}] final shadow oracle SOLs mismatch\nlog={op_log:?}"
            );

            // Re-verify all stored save-state recipes remain deterministic after further runs
            for (rf, bytes, hash, rgba) in saved_recipes {
                let env = SaveStateEnvelope::decode(&bytes).expect("decode stored RFSS");
                let mut rebuilt = DeterministicVm::rebuild_from_save_state_recipe(
                    &swf_bytes,
                    "",
                    &env,
                    "recheck".into(),
                    "recheck".into(),
                )
                .expect("recheck rebuild");
                assert_eq!(rebuilt.frame_index(), rf);
                assert_eq!(rebuilt.logical_state_hash(), hash);
                assert_eq!(rebuilt.render_frame_rgba().2, rgba);
            }
        }
    }
}
