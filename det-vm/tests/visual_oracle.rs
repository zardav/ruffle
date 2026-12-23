//! Automated visual diff oracle: compares `DeterministicVm::render_frame_rgba()` (pure-Rust
//! `SoftCanvas`) against upstream Ruffle's golden `output.expected.png` frames across shapes,
//! strokes, linear/radial/focal gradients, masks, color transforms, BitmapData, and blend modes.

use ruffle_core::DeterministicConfig;
use ruffle_det_vm::vm::{DEFAULT_WASM_BUILD_ID, DeterministicVm};
use std::io::Cursor;
use std::path::PathBuf;

struct VisualCase {
    rel_dir: &'static str,
    ticks: u32,
    /// Minimum acceptable PSNR (dB) between SoftCanvas and upstream Ruffle golden PNG.
    /// High-similarity vector/bitmap cases expect >= 22..35+ dB; complex anti-aliased strokes/
    /// blends use a conservative floor to catch real rendering regressions without flapping on
    /// subpixel coverage differences.
    min_psnr_db: f64,
    /// Maximum acceptable mean absolute error across RGBA channels (0..255).
    max_mae: f64,
}

const VISUAL_CASES: &[VisualCase] = &[
    VisualCase {
        rel_dir: "avm1/color",
        ticks: 1,
        min_psnr_db: 55.0,
        max_mae: 1.0,
    },
    VisualCase {
        rel_dir: "avm1/mask_with_drawing",
        ticks: 1,
        min_psnr_db: 80.0,
        max_mae: 0.5,
    },
    VisualCase {
        rel_dir: "avm1/movieclip_begin_gradient_fill",
        ticks: 1,
        min_psnr_db: 30.0,
        max_mae: 3.0,
    },
    VisualCase {
        rel_dir: "avm1/movieclip_line_gradient_style",
        ticks: 1,
        min_psnr_db: 15.5,
        max_mae: 10.0,
    },
    VisualCase {
        rel_dir: "avm2/bitmapdata_colortransform",
        ticks: 1,
        min_psnr_db: 50.0,
        max_mae: 1.0,
    },
    VisualCase {
        rel_dir: "avm2/bitmapdata_draw_masks",
        ticks: 1,
        min_psnr_db: 80.0,
        max_mae: 0.5,
    },
    VisualCase {
        rel_dir: "avm2/graphics_gradients",
        ticks: 1,
        min_psnr_db: 28.0,
        max_mae: 2.0,
    },
    VisualCase {
        rel_dir: "avm2/displayobject_blendmode",
        ticks: 1,
        min_psnr_db: 80.0,
        max_mae: 0.5,
    },
    VisualCase {
        rel_dir: "from_shumway/acid/acid-stroke-0",
        ticks: 1,
        min_psnr_db: 14.0,
        max_mae: 10.0,
    },
    VisualCase {
        rel_dir: "avm2/graphics_bitmap_fill",
        ticks: 1,
        min_psnr_db: 20.0,
        max_mae: 6.0,
    },
    VisualCase {
        rel_dir: "visual/filters/blur_quality",
        ticks: 1,
        min_psnr_db: 20.0,
        max_mae: 6.0,
    },
    VisualCase {
        rel_dir: "visual/filters/color_matrix",
        ticks: 1,
        min_psnr_db: 28.0,
        max_mae: 3.0,
    },
    VisualCase {
        rel_dir: "visual/filters/glow",
        ticks: 1,
        min_psnr_db: 14.0,
        max_mae: 12.0,
    },
    VisualCase {
        rel_dir: "visual/filters/glow_without_composite_source",
        ticks: 1,
        min_psnr_db: 14.0,
        max_mae: 12.0,
    },
    VisualCase {
        rel_dir: "visual/filters/drop_shadow",
        ticks: 1,
        min_psnr_db: 14.0,
        max_mae: 12.0,
    },
    VisualCase {
        rel_dir: "visual/cache_as_bitmap/cab_mask_filters",
        ticks: 1,
        min_psnr_db: 18.0,
        max_mae: 8.0,
    },
];

fn swf_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("tests/tests/swfs")
}

fn decode_golden_png(bytes: &[u8]) -> (u32, u32, Vec<u8>) {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().expect("read PNG header");
    let mut buf = vec![0u8; reader.output_buffer_size().expect("PNG buffer size")];
    let info = reader.next_frame(&mut buf).expect("decode PNG frame");
    let raw = &buf[..info.buffer_size()];
    let rgba = match info.color_type {
        png::ColorType::Rgba => raw.to_vec(),
        png::ColorType::Rgb => {
            let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
            for px in raw.as_chunks::<3>().0 {
                out.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
            for &g in raw {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
            for px in raw.as_chunks::<2>().0 {
                out.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
            out
        }
        other => panic!("unexpected PNG color type: {other:?}"),
    };
    (info.width, info.height, rgba)
}

fn compute_metrics(actual: &[u8], expected: &[u8]) -> (f64, f64, f64) {
    assert_eq!(actual.len(), expected.len());
    let mut sum_abs: u64 = 0;
    let mut sum_sq: u64 = 0;
    let mut mismatch_pixels: u64 = 0;
    let pixels = (actual.len() / 4) as u64;
    for (a, e) in actual.as_chunks::<4>().0.iter().zip(expected.as_chunks::<4>().0.iter()) {
        let mut max_ch = 0u8;
        for c in 0..4 {
            let d = a[c].abs_diff(e[c]);
            sum_abs += u64::from(d);
            sum_sq += u64::from(d) * u64::from(d);
            if d > max_ch {
                max_ch = d;
            }
        }
        if max_ch > 16 {
            mismatch_pixels += 1;
        }
    }
    let channels = actual.len() as f64;
    let mae = (sum_abs as f64) / channels;
    let mse = (sum_sq as f64) / channels;
    let psnr = if mse == 0.0 {
        99.9
    } else {
        10.0 * ((255.0_f64 * 255.0) / mse).log10()
    };
    let outlier_pct = (mismatch_pixels as f64 * 100.0) / (pixels.max(1) as f64);
    (psnr, mae, outlier_pct)
}

#[test]
fn softcanvas_visual_oracle_against_upstream_goldens() {
    let root = swf_root();
    let cfg = DeterministicConfig::new(0x5649_5355_0001, 1_700_000_000_000).with_fixed_fps(Some(60.0));

    let mut failures = Vec::new();
    for case in VISUAL_CASES {
        let dir = root.join(case.rel_dir);
        let swf_bytes = std::fs::read(dir.join("test.swf"))
            .unwrap_or_else(|e| panic!("missing {}/test.swf: {e}", case.rel_dir));
        let golden_bytes = std::fs::read(dir.join("output.expected.png"))
            .unwrap_or_else(|e| panic!("missing {}/output.expected.png: {e}", case.rel_dir));
        let (gw, gh, golden_rgba) = decode_golden_png(&golden_bytes);

        let mut vm = DeterministicVm::new(
            &swf_bytes,
            "",
            cfg,
            Vec::new(),
            DEFAULT_WASM_BUILD_ID.into(),
            "visual-oracle".into(),
        )
        .unwrap_or_else(|e| panic!("[{}] init failed: {e}", case.rel_dir));

        for _ in 0..case.ticks {
            vm.step_frame(&[], true);
        }
        let (aw, ah, actual_rgba) = vm.render_frame_rgba();
        assert_eq!(
            (aw, ah),
            (gw, gh),
            "[{}] rendered dimensions ({aw}x{ah}) != golden ({gw}x{gh})",
            case.rel_dir
        );

        let (psnr, mae, outlier_pct) = compute_metrics(&actual_rgba, &golden_rgba);
        eprintln!(
            "  [visual_oracle] {:40} {aw}x{ah} | PSNR={psnr:5.2} dB (min {:.1}) | MAE={mae:5.2} (max {:.1}) | >16px={outlier_pct:5.2}%",
            case.rel_dir, case.min_psnr_db, case.max_mae
        );
        if psnr < case.min_psnr_db || mae > case.max_mae {
            failures.push(format!(
                "[{}] PSNR={psnr:.2} dB (min {:.1}), MAE={mae:.2} (max {:.1}), outliers={outlier_pct:.2}%",
                case.rel_dir, case.min_psnr_db, case.max_mae
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "SoftCanvas visual oracle regressions:\n{}",
        failures.join("\n")
    );
}


#[test]
fn deferred_cache_as_bitmap_render_false_matches_render_true() {
    let root = swf_root();
    let cfg = DeterministicConfig::new(0x5649_5355_0002, 1_700_000_000_000).with_fixed_fps(Some(60.0));

    for rel_dir in [
        "visual/cache_as_bitmap/cab_mask_filters",
        "visual/filters/drop_shadow",
        "visual/filters/glow_without_composite_source",
    ] {
        let swf_bytes = std::fs::read(root.join(rel_dir).join("test.swf")).expect("read swf");

        let mut vm_rendered = DeterministicVm::new(
            &swf_bytes,
            "",
            cfg,
            Vec::new(),
            DEFAULT_WASM_BUILD_ID.into(),
            "cab-parity".into(),
        )
        .expect("init vm_rendered");
        for _ in 0..4 {
            vm_rendered.step_frame(&[], true);
        }
        let (w1, h1, rgba1) = vm_rendered.render_frame_rgba();

        let mut vm_deferred = DeterministicVm::new(
            &swf_bytes,
            "",
            cfg,
            Vec::new(),
            DEFAULT_WASM_BUILD_ID.into(),
            "cab-parity".into(),
        )
        .expect("init vm_deferred");
        // Headless/Run-Ahead frames must defer cacheAsBitmap CPU rasterization & filters
        // yet produce 100% bit-exact output once rendered on frame 4!
        for _ in 0..3 {
            let pkt = vm_deferred.step_frame(&[], false);
            assert!(pkt.is_empty(), "render=false must emit empty packet");
        }
        vm_deferred.step_frame(&[], true);
        let (w2, h2, rgba2) = vm_deferred.render_frame_rgba();

        assert_eq!((w1, h1), (w2, h2), "[{rel_dir}] dimensions mismatch");
        assert_eq!(
            rgba1, rgba2,
            "[{rel_dir}] deferred cacheAsBitmap RGBA diverged from render=true"
        );
        assert_eq!(
            vm_rendered.logical_state_hash(),
            vm_deferred.logical_state_hash(),
            "[{rel_dir}] logical_state_hash diverged"
        );
    }
}

#[test]
fn step_frame_video_disabled_audio_enabled_preserves_pcm_and_dirty_resources() {
    let root = swf_root();
    let swf_bytes = std::fs::read(root.join("avm2/graphics_bitmap_fill/test.swf")).expect("read swf");
    let cfg = DeterministicConfig::new(0x5649_5355_0003, 1_700_000_000_000).with_fixed_fps(Some(60.0));

    let mut vm = DeterministicVm::new(
        &swf_bytes,
        "",
        cfg,
        Vec::new(),
        DEFAULT_WASM_BUILD_ID.into(),
        "audio-only".into(),
    )
    .expect("init vm");

    // Step 1 with render_video=false, render_audio=true: must emit valid RFD2 with stereo PCM
    // and ZERO drained dirty shapes/bitmaps/commands!
    let pkt = vm.step_frame_with_flags(&[], false, true);
    assert!(pkt.len() >= 68, "audio-only RFD2 packet too short: {}", pkt.len());
    assert_eq!(&pkt[0..4], b"RFD2");
    let freed_shapes = u32::from_le_bytes(pkt[36..40].try_into().unwrap());
    let freed_bitmaps = u32::from_le_bytes(pkt[40..44].try_into().unwrap());
    let dirty_shapes = u32::from_le_bytes(pkt[44..48].try_into().unwrap());
    let dirty_bitmaps = u32::from_le_bytes(pkt[48..52].try_into().unwrap());
    let cmd_len = u32::from_le_bytes(pkt[52..56].try_into().unwrap());
    let pcm_count = u32::from_le_bytes(pkt[56..60].try_into().unwrap());
    assert_eq!(freed_shapes, 0);
    assert_eq!(freed_bitmaps, 0);
    assert_eq!(dirty_shapes, 0, "audio-only step must not drain dirty shapes");
    assert_eq!(dirty_bitmaps, 0, "audio-only step must not drain dirty bitmaps");
    assert_eq!(cmd_len, 0, "audio-only step must not emit draw commands");
    // Silent audio-only frames omit zero PCM float bytes (`pcm_count == 0`) while
    // appending the 20-byte `RFT1`...`1TFR` trailer with flags bit 0 (`is_audio_only`) set.
    assert_eq!(
        pkt.len(),
        60 + (pcm_count as usize) * 4 + 20,
        "audio-only RFD2 packet must include 20-byte RFT1 trailer"
    );
    let trailer = &pkt[pkt.len() - 20..];
    assert_eq!(&trailer[0..4], b"RFT1");
    assert_eq!(&trailer[16..20], b"1TFR");
    assert_eq!(
        u32::from_le_bytes(trailer[4..8].try_into().unwrap()),
        60,
        "RFT1 trailer pcm_offset must point to byte 60 on audio-only packets"
    );
    assert_eq!(
        u32::from_le_bytes(trailer[8..12].try_into().unwrap()),
        pcm_count
    );
    assert_eq!(
        trailer[15] & 1,
        1,
        "RFT1 flags bit 0 must be set on audio-only packets"
    );

    // Next step with render_video=true MUST still deliver the pending dirty shapes & bitmaps!
    let full_pkt = vm.step_frame_with_flags(&[], true, true);
    assert_eq!(&full_pkt[0..4], b"RFD2");
    let (_, _, rgba) = vm.render_frame_rgba();
    let first = &rgba[0..4];
    assert!(
        rgba.as_chunks::<4>().0.iter().any(|px| px != first),
        "Rendered frame after audio-only step must contain drawn graphics"
    );
}
