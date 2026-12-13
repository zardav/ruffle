//! Tier 2 / Tier 3 automated mass-SWF corpus determinism sweep.
//!
//! Walks all `.swf` files under `SWF_CORPUS_DIR` (default: `tests/tests/swfs`, ~5,068 SWFs),
//! optionally sharded via `CORPUS_SHARD=i/N` (e.g. `0/4`, `1/4`, `2/4`, `3/4`).
//!
//! For each SWF, auto-discovers sibling virtual assets in the same directory and checks:
//! 1. No panic / abort on boot + `CORPUS_FRAMES` (default 30) frames with synthetic input
//! 2. Peer A vs Peer B exact equality (`logical_state_hash`, `render_digest`, `audio_digest`, RGBA)
//! 3. Mid-run Layer-1 save-state recipe rebuild equivalence
//! 4. Full `RFRP` replay equivalence from frame 0
//! 5. Deterministic op-count cap (`CORPUS_MAX_TIMEOUT_CHECKS`, default 500) prevents infinite-loop hangs
//!
//! Run locally:
//!   cargo test -p ruffle_det_vm --release --test corpus_sweep -- --ignored --nocapture
//! Run on external real Flash games:
//!   SWF_CORPUS_DIR=/path/to/games CORPUS_FRAMES=300 cargo test -p ruffle_det_vm --release --test corpus_sweep -- --ignored --nocapture

use ruffle_core::DeterministicConfig;
use ruffle_det_vm::format::{ReplayEnvelope, ReplayInputEvent, xxhash64};
use ruffle_det_vm::vm::{DEFAULT_WASM_BUILD_ID, DeterministicVm};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Returns `true` if a sibling `test.toml` marks this upstream test with top-level `ignore = true`
/// (e.g. intentionally OOMing ByteArray tests or infinite-recursion stack-overflow tests).
fn is_ignored_in_test_toml(swf_path: &Path) -> bool {
    let Some(dir) = swf_path.parent() else {
        return false;
    };
    let toml_path = dir.join("test.toml");
    let Ok(text) = std::fs::read_to_string(&toml_path) else {
        return false;
    };
    for raw in text.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') {
            // Stop at the first TOML table header; `ignore = true` is a top-level key.
            break;
        }
        if let Some((k, v)) = line.split_once('=')
            && k.trim() == "ignore"
            && v.trim() == "true"
        {
            return true;
        }
    }
    false
}

fn collect_swfs(dir: &Path, out: &mut Vec<PathBuf>, ignored_toml: &mut usize) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            collect_swfs(&p, out, ignored_toml);
        } else if p
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("swf"))
        {
            if is_ignored_in_test_toml(&p) {
                *ignored_toml += 1;
            } else {
                out.push(p);
            }
        }
    }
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
            || name.ends_with(".rs")
        {
            continue;
        }
        if let Ok(meta) = std::fs::metadata(&p)
            && meta.len() <= 16 * 1024 * 1024
            && let Ok(bytes) = std::fs::read(&p)
        {
            assets.insert(name.to_string(), bytes);
        }
    }
    assets
}

fn synthetic_stimulus(frame: u32) -> Vec<ReplayInputEvent> {
    match frame {
        2 => vec![
            ReplayInputEvent::FocusGained,
            ReplayInputEvent::MouseMove { x: 100.0, y: 100.0 },
            ReplayInputEvent::MouseDown { x: 100.0, y: 100.0, button: 0 },
        ],
        3 => vec![ReplayInputEvent::MouseUp { x: 100.0, y: 100.0, button: 0 }],
        5 => vec![
            ReplayInputEvent::KeyDown { code: "Space".into(), key: " ".into(), location: 0 },
            ReplayInputEvent::TextInput { codepoint: 'x' as u32 },
            ReplayInputEvent::TextControl { code: 20 }, // Backspace
        ],
        6 => vec![ReplayInputEvent::KeyUp { code: "Space".into(), key: " ".into(), location: 0 }],
        10 => vec![ReplayInputEvent::MouseWheel { delta_lines: -1.0 }],
        _ => Vec::new(),
    }
}

enum SwfOutcome {
    Passed {
        ms: u128,
        timeout_capped: bool,
    },
    BootError,
    Diverged {
        reason: String,
    },
    Panicked {
        msg: String,
    },
}

fn run_single_swf(
    path: &Path,
    frames: u32,
    max_timeout_checks: u32,
) -> SwfOutcome {
    let result = catch_unwind(AssertUnwindSafe(|| {
        let start = Instant::now();
        let swf_bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(_) => return SwfOutcome::BootError,
        };
        let assets = load_sibling_assets(path);
        let cfg = DeterministicConfig::new(0xC02B_0001, 1_710_000_000_000)
            .with_fixed_fps(Some(60.0))
            .with_timezone_offset_secs(0)
            .with_max_timeout_checks(Some(max_timeout_checks));

        let mut vm_a = match DeterministicVm::new_with_assets(
            &swf_bytes,
            "",
            cfg,
            Vec::new(),
            assets.clone(),
            DEFAULT_WASM_BUILD_ID.into(),
            "corpus".into(),
        ) {
            Ok(vm) => vm,
            Err(_) => return SwfOutcome::BootError,
        };
        let mut vm_b = match DeterministicVm::new_with_assets(
            &swf_bytes,
            "",
            cfg,
            Vec::new(),
            assets.clone(),
            DEFAULT_WASM_BUILD_ID.into(),
            "corpus".into(),
        ) {
            Ok(vm) => vm,
            Err(_) => return SwfOutcome::BootError,
        };
        vm_a.set_capture_traces(true);
        vm_b.set_capture_traces(true);

        let mid = (frames / 2).max(1);
        let mut mid_save = None;
        let mut hit_cap = false;

        for f in 0..frames {
            let evs = synthetic_stimulus(f);
            let is_last = f + 1 == frames;
            vm_a.step_frame(&evs, is_last);
            vm_b.step_frame(&evs, is_last);
            if vm_a.did_last_frame_hit_op_limit() || vm_b.did_last_frame_hit_op_limit() {
                hit_cap = true;
            }
            if vm_a.logical_state_hash() != vm_b.logical_state_hash() {
                return SwfOutcome::Diverged {
                    reason: format!(
                        "Peer A vs B logical_state_hash diverged at frame {} ({:016x} != {:016x})",
                        f + 1,
                        vm_a.logical_state_hash(),
                        vm_b.logical_state_hash()
                    ),
                };
            }
            if f + 1 == mid {
                match vm_a.export_save_state_envelope(None, 0, None) {
                    Ok(s) => mid_save = Some(s),
                    Err(e) => {
                        return SwfOutcome::Diverged {
                            reason: format!("export_save_state_envelope failed: {e}"),
                        };
                    }
                }
            }
        }

        let (_, _, rgba_a) = vm_a.render_frame_rgba();
        let (_, _, rgba_b) = vm_b.render_frame_rgba();
        let rgba_a_xx = xxhash64(&rgba_a, 0);
        if rgba_a_xx != xxhash64(&rgba_b, 0) {
            return SwfOutcome::Diverged {
                reason: "Peer A vs B render_frame_rgba diverged".into(),
            };
        }
        if vm_a.last_render_digest() != vm_b.last_render_digest() {
            return SwfOutcome::Diverged {
                reason: "Peer A vs B render_digest diverged".into(),
            };
        }
        if vm_a.last_audio_digest() != vm_b.last_audio_digest() {
            return SwfOutcome::Diverged {
                reason: "Peer A vs B audio_digest diverged".into(),
            };
        }
        let traces_a = vm_a.drain_traces();
        let traces_b = vm_b.drain_traces();
        if traces_a != traces_b {
            return SwfOutcome::Diverged {
                reason: format!(
                    "Peer A vs B traces diverged ({} vs {} lines)",
                    traces_a.len(),
                    traces_b.len()
                ),
            };
        }

        // Mid-run save-state rebuild check (TLV_MAX_TIMEOUT_CHECKS preserves op caps too!)
        if let Some(save_env) = mid_save {
            match DeterministicVm::rebuild_from_save_state_recipe_with_assets(
                &swf_bytes,
                "",
                &save_env,
                assets.clone(),
                "corpus-rebuild".into(),
                "corpus".into(),
            ) {
                Ok(mut rebuilt) => {
                    for f in mid..frames {
                        let evs = synthetic_stimulus(f);
                        rebuilt.step_frame(&evs, f + 1 == frames);
                    }
                    if rebuilt.logical_state_hash() != vm_a.logical_state_hash() {
                        return SwfOutcome::Diverged {
                            reason: format!(
                                "Save-state rebuild logical_state_hash diverged at frame {frames} ({:016x} != {:016x})",
                                rebuilt.logical_state_hash(),
                                vm_a.logical_state_hash()
                            ),
                        };
                    }
                    if rebuilt.last_render_digest() != vm_a.last_render_digest() {
                        return SwfOutcome::Diverged {
                            reason: format!(
                                "Save-state rebuild render_digest diverged at frame {frames} ({:016x} != {:016x})",
                                rebuilt.last_render_digest(),
                                vm_a.last_render_digest()
                            ),
                        };
                    }
                    if rebuilt.last_audio_digest() != vm_a.last_audio_digest() {
                        return SwfOutcome::Diverged {
                            reason: format!(
                                "Save-state rebuild audio_digest diverged at frame {frames} ({:016x} != {:016x})",
                                rebuilt.last_audio_digest(),
                                vm_a.last_audio_digest()
                            ),
                        };
                    }
                    let (_, _, rebuilt_rgba) = rebuilt.render_frame_rgba();
                    if xxhash64(&rebuilt_rgba, 0) != rgba_a_xx {
                        return SwfOutcome::Diverged {
                            reason: format!("Save-state rebuild render_frame_rgba diverged at frame {frames}"),
                        };
                    }
                }
                Err(e) => {
                    return SwfOutcome::Diverged {
                        reason: format!("Save-state rebuild failed: {e}"),
                    };
                }
            }
        }

        // Full replay check
        let replay_bytes = match vm_a.export_replay_bytes() {
            Ok(b) => b,
            Err(e) => {
                return SwfOutcome::Diverged {
                    reason: format!("export_replay_bytes failed: {e}"),
                };
            }
        };
        let replay_env = match ReplayEnvelope::decode(&replay_bytes) {
            Ok(r) => r,
            Err(e) => {
                return SwfOutcome::Diverged {
                    reason: format!("ReplayEnvelope::decode failed: {e}"),
                };
            }
        };
        match DeterministicVm::rebuild_from_replay_with_assets(
            &swf_bytes,
            "",
            &replay_env,
            frames,
            assets,
            DEFAULT_WASM_BUILD_ID.into(),
            "corpus".into(),
        ) {
            Ok(mut replayed) => {
                if replayed.logical_state_hash() != vm_a.logical_state_hash() {
                    return SwfOutcome::Diverged {
                        reason: format!(
                            "RFRP replay logical_state_hash diverged at frame {frames} ({:016x} != {:016x})",
                            replayed.logical_state_hash(),
                            vm_a.logical_state_hash()
                        ),
                    };
                }
                if replayed.last_render_digest() != vm_a.last_render_digest() {
                    return SwfOutcome::Diverged {
                        reason: format!(
                            "RFRP replay render_digest diverged at frame {frames} ({:016x} != {:016x})",
                            replayed.last_render_digest(),
                            vm_a.last_render_digest()
                        ),
                    };
                }
                if replayed.last_audio_digest() != vm_a.last_audio_digest() {
                    return SwfOutcome::Diverged {
                        reason: format!(
                            "RFRP replay audio_digest diverged at frame {frames} ({:016x} != {:016x})",
                            replayed.last_audio_digest(),
                            vm_a.last_audio_digest()
                        ),
                    };
                }
                let (_, _, replayed_rgba) = replayed.render_frame_rgba();
                if xxhash64(&replayed_rgba, 0) != rgba_a_xx {
                    return SwfOutcome::Diverged {
                        reason: format!("RFRP replay render_frame_rgba diverged at frame {frames}"),
                    };
                }
            }
            Err(e) => {
                return SwfOutcome::Diverged {
                    reason: format!("replay_from_envelope failed: {e}"),
                };
            }
        }

        SwfOutcome::Passed {
            ms: start.elapsed().as_millis(),
            timeout_capped: hit_cap,
        }
    }));

    match result {
        Ok(outcome) => outcome,
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "non-string panic payload".to_string()
            };
            SwfOutcome::Panicked { msg }
        }
    }
}

#[test]
#[ignore]
fn corpus_determinism_sweep() {
    let root = std::env::var("SWF_CORPUS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("tests/tests/swfs")
        });

    let frames: u32 = std::env::var("CORPUS_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(30);
    let max_timeout_checks: u32 = std::env::var("CORPUS_MAX_TIMEOUT_CHECKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(500);
    let max_swfs: Option<usize> = std::env::var("CORPUS_MAX_SWFS")
        .ok()
        .and_then(|v| v.parse().ok());
    let allow_failures = std::env::var("CORPUS_ALLOW_FAILURES").is_ok_and(|v| v == "1");

    let (shard_idx, shard_total): (usize, usize) = std::env::var("CORPUS_SHARD")
        .ok()
        .and_then(|s| {
            let (a, b) = s.split_once('/')?;
            let i: usize = a.parse().ok()?;
            let n: usize = b.parse().ok()?;
            (n > 0 && i < n).then_some((i, n))
        })
        .unwrap_or((0, 1));

    let mut all_swfs = Vec::new();
    let mut ignored_toml = 0usize;
    collect_swfs(&root, &mut all_swfs, &mut ignored_toml);
    let mut selected: Vec<PathBuf> = all_swfs
        .into_iter()
        .enumerate()
        .filter(|(idx, _)| idx % shard_total == shard_idx)
        .map(|(_, p)| p)
        .collect();
    if let Some(cap) = max_swfs {
        selected.truncate(cap);
    }

    println!(
        "Corpus sweep shard {shard_idx}/{shard_total}: {} SWFs from {} (skipped_ignored_toml={ignored_toml}, frames={frames}, max_timeout_checks={max_timeout_checks})",
        selected.len(),
        root.display()
    );
    let _ = std::io::stdout().flush();

    let sweep_start = Instant::now();
    let mut passed = 0usize;
    let mut boot_errors = 0usize;
    let mut timeout_capped = 0usize;
    let mut diverged: Vec<(String, String)> = Vec::new();
    let mut panicked: Vec<(String, String)> = Vec::new();
    let mut slowest: Vec<(u128, String)> = Vec::new();

    for (i, swf_path) in selected.iter().enumerate() {
        let rel = swf_path
            .strip_prefix(&root)
            .unwrap_or(swf_path)
            .display()
            .to_string();
        match run_single_swf(swf_path, frames, max_timeout_checks) {
            SwfOutcome::Passed {
                ms,
                timeout_capped: capped,
            } => {
                passed += 1;
                if capped {
                    timeout_capped += 1;
                }
                slowest.push((ms, rel.clone()));
            }
            SwfOutcome::BootError => {
                boot_errors += 1;
            }
            SwfOutcome::Diverged { reason } => {
                eprintln!("DIVERGED [{rel}]: {reason}");
                diverged.push((rel.clone(), reason));
            }
            SwfOutcome::Panicked { msg } => {
                eprintln!("PANICKED [{rel}]: {msg}");
                panicked.push((rel.clone(), msg));
            }
        }
        if (i + 1) % 25 == 0 || i + 1 == selected.len() {
            println!(
                "  progress {}/{}: last={rel} passed={passed}, boot_errors={boot_errors}, timeout_capped={timeout_capped}, diverged={}, panicked={}",
                i + 1,
                selected.len(),
                diverged.len(),
                panicked.len()
            );
            let _ = std::io::stdout().flush();
        }
    }

    slowest.sort_by_key(|a| std::cmp::Reverse(a.0));
    slowest.truncate(15);

    let elapsed_secs = sweep_start.elapsed().as_secs_f64();
    let json_report = serde_json::json!({
        "shard": format!("{shard_idx}/{shard_total}"),
        "corpus_dir": root.display().to_string(),
        "total_swfs": selected.len(),
        "frames": frames,
        "elapsed_secs": elapsed_secs,
        "passed": passed,
        "boot_errors": boot_errors,
        "timeout_capped": timeout_capped,
        "diverged_count": diverged.len(),
        "panicked_count": panicked.len(),
        "diverged": diverged,
        "panicked": panicked,
        "slowest_ms": slowest,
    });

    if let Ok(json_out) = std::env::var("CORPUS_REPORT_JSON") {
        let _ = std::fs::write(&json_out, serde_json::to_string_pretty(&json_report).unwrap());
    }

    let mut md = String::new();
    let _ = writeln!(md, "### Deterministic SWF Corpus Sweep (Shard `{shard_idx}/{shard_total}`)");
    let _ = writeln!(
        md,
        "- **Total SWFs**: {} | **Passed**: {} | **Boot errors (malformed/unsupported test SWFs)**: {} | **Timeout-capped**: {} | **Diverged**: {} | **Panicked**: {} | **Elapsed**: {:.1}s",
        selected.len(),
        passed,
        boot_errors,
        timeout_capped,
        diverged.len(),
        panicked.len(),
        elapsed_secs
    );
    if !diverged.is_empty() {
        let _ = writeln!(md, "\n#### Diverged SWFs");
        for (rel, reason) in &diverged {
            let _ = writeln!(md, "- `{rel}`: {reason}");
        }
    }
    if !panicked.is_empty() {
        let _ = writeln!(md, "\n#### Panicked SWFs");
        for (rel, msg) in &panicked {
            let _ = writeln!(md, "- `{rel}`: {msg}");
        }
    }
    if let Ok(md_out) = std::env::var("CORPUS_REPORT_MD") {
        let _ = std::fs::write(&md_out, &md);
    }
    println!("\n{md}");

    if !allow_failures {
        assert!(
            diverged.is_empty() && panicked.is_empty(),
            "Corpus sweep found {} diverged and {} panicked SWFs",
            diverged.len(),
            panicked.len()
        );
    }
}
