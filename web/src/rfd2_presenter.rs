//! GPU-accelerated `RFD2` + `CCH1` frame packet presenter powered by Ruffle's
//! upstream `WgpuRenderBackend<SwapChainTarget>` (`wgpu-webgl`).
//!
//! Feeds deterministic VM frame packets directly into the exact same GPU
//! tessellator, 4x MSAA rasterizer, WGSL gradient/blend shaders, and Flash 8
//! filter shaders (`BlurFilter`, `GlowFilter`, `DropShadowFilter`,
//! `ColorMatrixFilter`, `BevelFilter`, `DisplacementMapFilter`) used by
//! Standard Ruffle so Deterministic Web achieves pixel-identical rendering at
//! native HiDPI resolution without altering deterministic VM state.

use ruffle_render::backend::{BitmapCacheEntry, RenderBackend, ShapeHandle, ViewportDimensions};
use ruffle_render::bitmap::{
    Bitmap, BitmapFormat, BitmapHandle, BitmapSize, BitmapSource, PixelRegion, PixelSnapping,
};
use ruffle_render::commands::{Command, CommandList, RenderBlendMode};
use ruffle_render::filters::{DisplacementMapFilter, DisplacementMapFilterMode, Filter};
use ruffle_render::matrix::Matrix;
use ruffle_render::quality::StageQuality;
use ruffle_render::shape_utils::{DistilledShape, DrawCommand, DrawPath, FillRule};
use ruffle_render::transform::Transform;
use ruffle_render_wgpu::backend::WgpuRenderBackend;
use ruffle_render_wgpu::target::SwapChainTarget;
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;
use std::sync::Arc;
use swf::{
    BevelFilter, BevelFilterFlags, BlendMode, BlurFilter, BlurFilterFlags, Color,
    ColorMatrixFilter, ColorTransform, DropShadowFilter, DropShadowFilterFlags, FillStyle, Fixed8,
    Fixed16, GlowFilter, GlowFilterFlags, Gradient, GradientInterpolation, GradientRecord,
    GradientSpread, LineCapStyle, LineJoinStyle, LineStyle, Point, Rectangle, Twips,
};
use wasm_bindgen::prelude::*;
use web_sys::HtmlCanvasElement;

const RFD2_MAGIC: [u8; 4] = *b"RFD2";

#[inline]
fn f32_px_to_twips(px: f32) -> Twips {
    if px.is_finite() {
        Twips::new(
            (f64::from(px) * f64::from(Twips::TWIPS_PER_PIXEL))
                .round()
                .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32,
        )
    } else {
        Twips::ZERO
    }
}

#[inline]
fn f32_to_fixed8(v: f32) -> Fixed8 {
    if v.is_finite() {
        Fixed8::from_bits(
            (f64::from(v) * 256.0)
                .round()
                .clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16,
        )
    } else {
        Fixed8::ZERO
    }
}

#[inline]
fn f32_to_fixed16(v: f32) -> Fixed16 {
    if v.is_finite() {
        Fixed16::from_bits(
            (f64::from(v) * 65536.0)
                .round()
                .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32,
        )
    } else {
        Fixed16::ZERO
    }
}

const CCH1_MAGIC: [u8; 4] = *b"CCH1";
const DRT1_MAGIC: [u8; 4] = *b"DRT1";
const RFT1_MAGIC: [u8; 4] = *b"RFT1";
const RFT1_END_MAGIC: [u8; 4] = *b"1TFR";

#[inline]
fn stage_quality_from_u8(v: u8) -> StageQuality {
    match v {
        0 => StageQuality::Low,
        1 => StageQuality::Medium,
        2 => StageQuality::High,
        3 => StageQuality::Best,
        4 => StageQuality::High8x8,
        5 => StageQuality::High8x8Linear,
        6 => StageQuality::High16x16,
        7 => StageQuality::High16x16Linear,
        _ => StageQuality::High,
    }
}
const MAX_SNAPSHOTS: usize = 512;
const MAX_GPU_DIM: u32 = 4096;
const RETESSELLATION_SCALE_THRESHOLD: f32 = 2.0;
const RETESSELLATION_SCALE_THRESHOLD_INVERSE: f32 = 1.0 / RETESSELLATION_SCALE_THRESHOLD;
const RETESSELLATION_CACHE_SIZE: usize = 4;

#[derive(Clone)]
struct Rfd2GradientStop {
    ratio: f32,
    color: Color,
}

#[derive(Clone)]
enum Rfd2FillStyle {
    Color(Color),
    LinearGradient {
        matrix: Matrix,
        spread: u8,
        interpolation: u8,
        stops: Vec<Rfd2GradientStop>,
    },
    RadialGradient {
        matrix: Matrix,
        focal_point: f32,
        spread: u8,
        interpolation: u8,
        stops: Vec<Rfd2GradientStop>,
    },
    Bitmap {
        bitmap_id: u32,
        matrix: Matrix,
        is_smoothed: bool,
        is_repeating: bool,
    },
}

#[derive(Clone, Copy)]
enum Rfd2DrawOp {
    MoveTo { x: f32, y: f32 },
    LineTo { x: f32, y: f32 },
    QuadTo { cx: f32, cy: f32, x: f32, y: f32 },
    CubicTo {
        c1x: f32,
        c1y: f32,
        c2x: f32,
        c2y: f32,
        x: f32,
        y: f32,
    },
}

#[derive(Clone)]
enum Rfd2DrawPath {
    Fill {
        style: Rfd2FillStyle,
        even_odd: bool,
        ops: Vec<Rfd2DrawOp>,
    },
    Stroke {
        width: f32,
        cap: u8,
        end_cap: u8,
        join: u8,
        miter_limit: f32,
        is_closed: bool,
        allow_scale_x: bool,
        allow_scale_y: bool,
        is_pixel_hinted: bool,
        allow_close: bool,
        style: Rfd2FillStyle,
        ops: Vec<Rfd2DrawOp>,
    },
}

struct Rfd2Shape {
    id: u32,
    paths: Vec<Rfd2DrawPath>,
}

struct Rfd2Bitmap {
    id: u32,
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

#[derive(Clone)]
enum Rfd2Command {
    RenderShape {
        shape_id: u32,
        transform: Transform,
    },
    RenderBitmap {
        bitmap_id: u32,
        transform: Transform,
        smoothing: bool,
        pixel_snapping: PixelSnapping,
        region: [u32; 4],
    },
    DrawRect {
        color: Color,
        matrix: Matrix,
    },
    DrawLine {
        color: Color,
        matrix: Matrix,
    },
    DrawLineRect {
        color: Color,
        matrix: Matrix,
    },
    PushMask,
    ActivateMask,
    DeactivateMask,
    PopMask,
    Blend {
        mode: BlendMode,
        commands: Vec<Rfd2Command>,
    },
    RenderAlphaMask {
        maskee: Vec<Rfd2Command>,
        mask: Vec<Rfd2Command>,
    },
}

#[derive(Clone)]
enum Rfd2Filter {
    Blur {
        blur_x: f32,
        blur_y: f32,
        passes: u8,
    },
    Glow {
        color: Color,
        blur_x: f32,
        blur_y: f32,
        strength: f32,
        passes: u8,
        flags: u8,
        offset_x: f32,
        offset_y: f32,
    },
    ColorMatrix {
        matrix: [f32; 20],
    },
    Bevel {
        shadow_color: Color,
        highlight_color: Color,
        blur_x: f32,
        blur_y: f32,
        angle: f32,
        distance: f32,
        strength: f32,
        flags: u8,
    },
    DisplacementMap {
        map_bitmap_id: u32,
        map_point: (i32, i32),
        component_x: u32,
        component_y: u32,
        scale_x: f32,
        scale_y: f32,
        viewscale_x: f32,
        viewscale_y: f32,
        mode: u8,
        color: Color,
    },
}

#[derive(Clone)]
struct StoredVectorCache {
    id: u32,
    seq: u64,
    width: u32,
    height: u32,
    clear: Color,
    commands: Vec<Rfd2Command>,
    filters: Vec<Rfd2Filter>,
}

struct Rfd2BitmapRect {
    id: u32,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

struct DecodedPacket {
    width: u32,
    height: u32,
    clear_color: Color,
    freed_shapes: Vec<u32>,
    freed_bitmaps: Vec<u32>,
    dirty_shapes: Vec<Rfd2Shape>,
    dirty_bitmaps: Vec<Rfd2Bitmap>,
    commands: Vec<Rfd2Command>,
    dirty_vector_caches: Vec<StoredVectorCache>,
    dirty_bitmap_rects: Vec<Rfd2BitmapRect>,
    stage_quality: Option<StageQuality>,
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "RFD2 offset overflow".to_string())?;
        if end > self.data.len() {
            return Err(format!(
                "RFD2 unexpected EOF at offset {} (needed {n}, len {})",
                self.pos,
                self.data.len()
            ));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self) -> Result<i16, String> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_color(&mut self) -> Result<Color, String> {
        let b = self.read_bytes(4)?;
        Ok(Color {
            r: b[0],
            g: b[1],
            b: b[2],
            a: b[3],
        })
    }

    fn read_matrix(&mut self) -> Result<Matrix, String> {
        let a = self.read_f32()?;
        let b = self.read_f32()?;
        let c = self.read_f32()?;
        let d = self.read_f32()?;
        let tx = self.read_f32()?;
        let ty = self.read_f32()?;
        Ok(Matrix {
            a,
            b,
            c,
            d,
            tx: f32_px_to_twips(tx),
            ty: f32_px_to_twips(ty),
        })
    }

    fn read_color_transform(&mut self) -> Result<ColorTransform, String> {
        let r_mul = self.read_f32()?;
        let g_mul = self.read_f32()?;
        let b_mul = self.read_f32()?;
        let a_mul = self.read_f32()?;
        let r_add = self.read_i16()?;
        let g_add = self.read_i16()?;
        let b_add = self.read_i16()?;
        let a_add = self.read_i16()?;
        Ok(ColorTransform {
            r_multiply: f32_to_fixed8(r_mul),
            g_multiply: f32_to_fixed8(g_mul),
            b_multiply: f32_to_fixed8(b_mul),
            a_multiply: f32_to_fixed8(a_mul),
            r_add,
            g_add,
            b_add,
            a_add,
        })
    }

    fn read_fill_style(&mut self) -> Result<Rfd2FillStyle, String> {
        let tag = self.read_u8()?;
        match tag {
            0 => Ok(Rfd2FillStyle::Color(self.read_color()?)),
            1 => {
                let matrix = self.read_matrix()?;
                let flags = self.read_u8()?;
                let spread = flags & 3;
                let interpolation = (flags >> 2) & 3;
                let count = self.read_u16()? as usize;
                let mut stops = Vec::with_capacity(count.min(256));
                for _ in 0..count {
                    let ratio = self.read_f32()?;
                    let color = self.read_color()?;
                    stops.push(Rfd2GradientStop { ratio, color });
                }
                Ok(Rfd2FillStyle::LinearGradient {
                    matrix,
                    spread,
                    interpolation,
                    stops,
                })
            }
            2 => {
                let matrix = self.read_matrix()?;
                let focal_point = self.read_f32()?;
                let flags = self.read_u8()?;
                let spread = flags & 3;
                let interpolation = (flags >> 2) & 3;
                let count = self.read_u16()? as usize;
                let mut stops = Vec::with_capacity(count.min(256));
                for _ in 0..count {
                    let ratio = self.read_f32()?;
                    let color = self.read_color()?;
                    stops.push(Rfd2GradientStop { ratio, color });
                }
                Ok(Rfd2FillStyle::RadialGradient {
                    matrix,
                    focal_point,
                    spread,
                    interpolation,
                    stops,
                })
            }
            3 => {
                let bitmap_id = self.read_u32()?;
                let matrix = self.read_matrix()?;
                let flags = self.read_u8()?;
                Ok(Rfd2FillStyle::Bitmap {
                    bitmap_id,
                    matrix,
                    is_smoothed: (flags & 1) != 0,
                    is_repeating: (flags & 2) != 0,
                })
            }
            other => Err(format!("Unknown RFD2 fill style tag {other}")),
        }
    }

    fn read_ops(&mut self) -> Result<Vec<Rfd2DrawOp>, String> {
        let count = self.read_u32()? as usize;
        let mut ops = Vec::with_capacity(count.min(4096));
        for _ in 0..count {
            let tag = self.read_u8()?;
            let op = match tag {
                0 => Rfd2DrawOp::MoveTo {
                    x: self.read_f32()?,
                    y: self.read_f32()?,
                },
                1 => Rfd2DrawOp::LineTo {
                    x: self.read_f32()?,
                    y: self.read_f32()?,
                },
                2 => Rfd2DrawOp::QuadTo {
                    cx: self.read_f32()?,
                    cy: self.read_f32()?,
                    x: self.read_f32()?,
                    y: self.read_f32()?,
                },
                3 => Rfd2DrawOp::CubicTo {
                    c1x: self.read_f32()?,
                    c1y: self.read_f32()?,
                    c2x: self.read_f32()?,
                    c2y: self.read_f32()?,
                    x: self.read_f32()?,
                    y: self.read_f32()?,
                },
                other => return Err(format!("Unknown RFD2 draw op tag {other}")),
            };
            ops.push(op);
        }
        Ok(ops)
    }

    fn read_command_list(&mut self, depth: u32) -> Result<Vec<Rfd2Command>, String> {
        if depth > 64 {
            return Err("RFD2 command nesting limit exceeded".to_string());
        }
        let count = self.read_u32()? as usize;
        let mut cmds = Vec::with_capacity(count.min(4096));
        for _ in 0..count {
            let tag = self.read_u8()?;
            let cmd = match tag {
                0 => {
                    let shape_id = self.read_u32()?;
                    let matrix = self.read_matrix()?;
                    let color_transform = self.read_color_transform()?;
                    Rfd2Command::RenderShape {
                        shape_id,
                        transform: Transform {
                            matrix,
                            color_transform,
                            ..Default::default()
                        },
                    }
                }
                1 => {
                    let bitmap_id = self.read_u32()?;
                    let matrix = self.read_matrix()?;
                    let color_transform = self.read_color_transform()?;
                    let bmp_flags = self.read_u8()?;
                    let smoothing = (bmp_flags & 1) != 0;
                    let pixel_snapping = match (bmp_flags >> 1) & 0x03 {
                        1 => PixelSnapping::Auto,
                        2 => PixelSnapping::Always,
                        _ => PixelSnapping::Never,
                    };
                    let region = [
                        self.read_u32()?,
                        self.read_u32()?,
                        self.read_u32()?,
                        self.read_u32()?,
                    ];
                    Rfd2Command::RenderBitmap {
                        bitmap_id,
                        transform: Transform {
                            matrix,
                            color_transform,
                            ..Default::default()
                        },
                        smoothing,
                        pixel_snapping,
                        region,
                    }
                }
                2 => Rfd2Command::DrawRect {
                    color: self.read_color()?,
                    matrix: self.read_matrix()?,
                },
                3 => Rfd2Command::DrawLine {
                    color: self.read_color()?,
                    matrix: self.read_matrix()?,
                },
                4 => Rfd2Command::DrawLineRect {
                    color: self.read_color()?,
                    matrix: self.read_matrix()?,
                },
                5 => Rfd2Command::PushMask,
                6 => Rfd2Command::ActivateMask,
                7 => Rfd2Command::DeactivateMask,
                8 => Rfd2Command::PopMask,
                9 => {
                    let mode_u8 = self.read_u8()?;
                    let mode = BlendMode::from_u8(mode_u8).unwrap_or(BlendMode::Normal);
                    let commands = self.read_command_list(depth + 1)?;
                    Rfd2Command::Blend { mode, commands }
                }
                10 => {
                    let maskee = self.read_command_list(depth + 1)?;
                    let mask = self.read_command_list(depth + 1)?;
                    Rfd2Command::RenderAlphaMask { maskee, mask }
                }
                other => return Err(format!("Unknown RFD2 command tag {other}")),
            };
            cmds.push(cmd);
        }
        Ok(cmds)
    }

    fn read_filters(&mut self) -> Result<Vec<Rfd2Filter>, String> {
        let count = self.read_u32()? as usize;
        if count > 256 {
            return Err(format!("CCH1 filter count {count} out of bounds"));
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let tag = self.read_u8()?;
            match tag {
                1 => {
                    let blur_x = self.read_f32()?;
                    let blur_y = self.read_f32()?;
                    let passes = self.read_u8()?;
                    out.push(Rfd2Filter::Blur {
                        blur_x,
                        blur_y,
                        passes,
                    });
                }
                2 => {
                    let color = self.read_color()?;
                    let blur_x = self.read_f32()?;
                    let blur_y = self.read_f32()?;
                    let strength = self.read_f32()?;
                    let passes = self.read_u8()?;
                    let flags = self.read_u8()?;
                    let offset_x = self.read_f32()?;
                    let offset_y = self.read_f32()?;
                    out.push(Rfd2Filter::Glow {
                        color,
                        blur_x,
                        blur_y,
                        strength,
                        passes,
                        flags,
                        offset_x,
                        offset_y,
                    });
                }
                3 => {
                    let mut matrix = [0.0f32; 20];
                    for m in &mut matrix {
                        *m = self.read_f32()?;
                    }
                    out.push(Rfd2Filter::ColorMatrix { matrix });
                }
                4 => {
                    let shadow_color = self.read_color()?;
                    let highlight_color = self.read_color()?;
                    let blur_x = self.read_f32()?;
                    let blur_y = self.read_f32()?;
                    let angle = self.read_f32()?;
                    let distance = self.read_f32()?;
                    let strength = self.read_f32()?;
                    let flags = self.read_u8()?;
                    out.push(Rfd2Filter::Bevel {
                        shadow_color,
                        highlight_color,
                        blur_x,
                        blur_y,
                        angle,
                        distance,
                        strength,
                        flags,
                    });
                }
                5 => {
                    let map_bitmap_id = self.read_u32()?;
                    let map_x = self.read_i32()?;
                    let map_y = self.read_i32()?;
                    let component_x = self.read_u32()?;
                    let component_y = self.read_u32()?;
                    let scale_x = self.read_f32()?;
                    let scale_y = self.read_f32()?;
                    let viewscale_x = self.read_f32()?;
                    let viewscale_y = self.read_f32()?;
                    let mode = self.read_u8()?;
                    let color = self.read_color()?;
                    out.push(Rfd2Filter::DisplacementMap {
                        map_bitmap_id,
                        map_point: (map_x, map_y),
                        component_x,
                        component_y,
                        scale_x,
                        scale_y,
                        viewscale_x,
                        viewscale_y,
                        mode,
                        color,
                    });
                }
                other => return Err(format!("Unknown CCH1 filter tag {other}")),
            }
        }
        Ok(out)
    }
}

fn decode_rfd2_packet(
    bytes: &[u8],
    skip_stage_commands: bool,
    next_vc_seq: &mut u64,
) -> Result<DecodedPacket, String> {
    let mut r = Reader::new(bytes);
    if r.read_bytes(4)? != RFD2_MAGIC {
        return Err("Invalid RFD2 magic".to_string());
    }
    let width = r.read_u32()?;
    let height = r.read_u32()?;
    let clear_color = r.read_color()?;
    let _frame_index = r.read_u32()?;
    let _render_digest = r.read_bytes(8)?;
    let _audio_digest = r.read_bytes(8)?;

    let freed_shapes_len = r.read_u32()? as usize;
    let mut freed_shapes = Vec::with_capacity(freed_shapes_len.min(4096));
    for _ in 0..freed_shapes_len {
        freed_shapes.push(r.read_u32()?);
    }

    let freed_bitmaps_len = r.read_u32()? as usize;
    let mut freed_bitmaps = Vec::with_capacity(freed_bitmaps_len.min(4096));
    for _ in 0..freed_bitmaps_len {
        freed_bitmaps.push(r.read_u32()?);
    }

    let dirty_shapes_len = r.read_u32()? as usize;
    let mut dirty_shapes = Vec::with_capacity(dirty_shapes_len.min(4096));
    for _ in 0..dirty_shapes_len {
        let id = r.read_u32()?;
        let path_count = r.read_u32()? as usize;
        let mut paths = Vec::with_capacity(path_count.min(4096));
        for _ in 0..path_count {
            let ptype = r.read_u8()?;
            match ptype {
                0 => {
                    let even_odd = r.read_u8()? != 0;
                    let style = r.read_fill_style()?;
                    let ops = r.read_ops()?;
                    paths.push(Rfd2DrawPath::Fill {
                        style,
                        even_odd,
                        ops,
                    });
                }
                1 => {
                    let stroke_width = r.read_f32()?;
                    let cap_raw = r.read_u8()?;
                    let start_cap = cap_raw & 0x03;
                    let end_cap = if (cap_raw & 0x10) != 0 {
                        (cap_raw >> 2) & 0x03
                    } else {
                        start_cap
                    };
                    let join = r.read_u8()?;
                    let miter_limit = r.read_f32()?;
                    let closed_raw = r.read_u8()?;
                    let is_closed = (closed_raw & 0x01) != 0;
                    let (allow_scale_x, allow_scale_y, is_pixel_hinted, allow_close) =
                        if (closed_raw & 0x02) != 0 {
                            (
                                (closed_raw & 0x04) != 0,
                                (closed_raw & 0x08) != 0,
                                (closed_raw & 0x10) != 0,
                                (closed_raw & 0x20) != 0,
                            )
                        } else {
                            (true, true, false, true)
                        };
                    let style = r.read_fill_style()?;
                    let ops = r.read_ops()?;
                    paths.push(Rfd2DrawPath::Stroke {
                        width: stroke_width,
                        cap: start_cap,
                        end_cap,
                        join,
                        miter_limit,
                        is_closed,
                        allow_scale_x,
                        allow_scale_y,
                        is_pixel_hinted,
                        allow_close,
                        style,
                        ops,
                    });
                }
                other => return Err(format!("Unknown RFD2 path tag {other}")),
            }
        }
        dirty_shapes.push(Rfd2Shape { id, paths });
    }

    let dirty_bitmaps_len = r.read_u32()? as usize;
    let mut dirty_bitmaps = Vec::with_capacity(dirty_bitmaps_len.min(1024));
    for _ in 0..dirty_bitmaps_len {
        let id = r.read_u32()?;
        let bw = r.read_u32()?;
        let bh = r.read_u32()?;
        let byte_len = r.read_u32()? as usize;
        let rgba = r.read_bytes(byte_len)?.to_vec();
        dirty_bitmaps.push(Rfd2Bitmap {
            id,
            width: bw,
            height: bh,
            rgba,
        });
    }

    let cmd_bytes_len = r.read_u32()? as usize;
    let cmd_bytes = r.read_bytes(cmd_bytes_len)?;
    let commands = if !skip_stage_commands && cmd_bytes_len > 0 {
        let mut cr = Reader::new(cmd_bytes);
        cr.read_command_list(0)?
    } else {
        Vec::new()
    };

    let pcm_count = r.read_u32()? as usize;
    let pcm_bytes = pcm_count
        .checked_mul(4)
        .ok_or_else(|| "RFD2 PCM byte length overflow".to_string())?;
    let _ = r.read_bytes(pcm_bytes)?;

    let mut dirty_vector_caches = Vec::new();
    let mut dirty_bitmap_rects = Vec::new();
    let mut stage_quality = None;
    while r.remaining() >= 8 {
        let magic = r.read_bytes(4)?;
        if magic == CCH1_MAGIC {
            let vc_count = r.read_u32()? as usize;
            dirty_vector_caches.reserve(vc_count.min(256));
            for _ in 0..vc_count {
                let id = r.read_u32()?;
                let vw = r.read_u32()?;
                let vh = r.read_u32()?;
                let clear = r.read_color()?;
                let vc_cmd_len = r.read_u32()? as usize;
                let vc_cmd_bytes = r.read_bytes(vc_cmd_len)?;
                let vc_commands = if vc_cmd_len > 0 {
                    let mut vr = Reader::new(vc_cmd_bytes);
                    vr.read_command_list(0)?
                } else {
                    Vec::new()
                };
                let vc_filt_len = r.read_u32()? as usize;
                let vc_filt_bytes = r.read_bytes(vc_filt_len)?;
                let vc_filters = if vc_filt_len > 0 {
                    let mut fr = Reader::new(vc_filt_bytes);
                    fr.read_filters()?
                } else {
                    Vec::new()
                };
                let seq = *next_vc_seq;
                *next_vc_seq = next_vc_seq.wrapping_add(1);
                dirty_vector_caches.push(StoredVectorCache {
                    id,
                    seq,
                    width: vw,
                    height: vh,
                    clear,
                    commands: vc_commands,
                    filters: vc_filters,
                });
            }
        } else if magic == DRT1_MAGIC {
            let rect_count = r.read_u32()? as usize;
            dirty_bitmap_rects.reserve(rect_count.min(256));
            for _ in 0..rect_count {
                let id = r.read_u32()?;
                let rx = r.read_u32()?;
                let ry = r.read_u32()?;
                let rw = r.read_u32()?;
                let rh = r.read_u32()?;
                let byte_len = r.read_u32()? as usize;
                let rgba = r.read_bytes(byte_len)?.to_vec();
                dirty_bitmap_rects.push(Rfd2BitmapRect {
                    id,
                    x: rx,
                    y: ry,
                    width: rw,
                    height: rh,
                    rgba,
                });
            }
        } else if magic == RFT1_MAGIC && r.remaining() >= 16 {
            let _pcm_offset = r.read_u32()?;
            let _pcm_count = r.read_u32()?;
            let quality_u8 = r.read_u8()?;
            let _mouse_visible = r.read_u8()?;
            let _mouse_cursor = r.read_u8()?;
            let _flags = r.read_u8()?;
            let end_magic = r.read_bytes(4)?;
            if end_magic == RFT1_END_MAGIC {
                stage_quality = Some(stage_quality_from_u8(quality_u8));
            }
        } else {
            break;
        }
    }

    Ok(DecodedPacket {
        width,
        height,
        clear_color,
        freed_shapes,
        freed_bitmaps,
        dirty_shapes,
        dirty_bitmaps,
        commands,
        dirty_vector_caches,
        dirty_bitmap_rects,
        stage_quality,
    })
}

struct LocalBitmapSource<'a> {
    local_to_global: &'a [u32],
    bitmaps: &'a BTreeMap<u32, (BitmapHandle, u32, u32)>,
}

impl BitmapSource for LocalBitmapSource<'_> {
    fn bitmap_size(&self, id: u16) -> Option<BitmapSize> {
        let global_id = *self.local_to_global.get(id as usize)?;
        let &(_, width, height) = self.bitmaps.get(&global_id)?;
        Some(BitmapSize { width, height })
    }

    fn bitmap_handle(&self, id: u16, _renderer: &mut dyn RenderBackend) -> Option<BitmapHandle> {
        let global_id = *self.local_to_global.get(id as usize)?;
        self.bitmaps.get(&global_id).map(|(h, _, _)| h.clone())
    }
}

fn to_swf_matrix(m: Matrix) -> swf::Matrix {
    swf::Matrix {
        a: f32_to_fixed16(m.a),
        b: f32_to_fixed16(m.b),
        c: f32_to_fixed16(m.c),
        d: f32_to_fixed16(m.d),
        tx: m.tx,
        ty: m.ty,
    }
}

fn to_swf_bitmap_matrix(m: Matrix) -> swf::Matrix {
    swf::Matrix {
        a: f32_to_fixed16(m.a * 20.0),
        b: f32_to_fixed16(m.b * 20.0),
        c: f32_to_fixed16(m.c * 20.0),
        d: f32_to_fixed16(m.d * 20.0),
        tx: m.tx,
        ty: m.ty,
    }
}

fn decode_gradient_spread(spread: u8) -> GradientSpread {
    match spread {
        1 => GradientSpread::Reflect,
        2 => GradientSpread::Repeat,
        _ => GradientSpread::Pad,
    }
}

fn decode_gradient_interpolation(interpolation: u8) -> GradientInterpolation {
    match interpolation {
        1 => GradientInterpolation::LinearRgb,
        _ => GradientInterpolation::Rgb,
    }
}

fn convert_fill_style(style: &Rfd2FillStyle, local_bitmaps: &mut Vec<u32>) -> FillStyle {
    match style {
        Rfd2FillStyle::Color(c) => FillStyle::Color(*c),
        Rfd2FillStyle::LinearGradient {
            matrix,
            spread,
            interpolation,
            stops,
        } => {
            let records = stops
                .iter()
                .map(|s| GradientRecord {
                    ratio: (s.ratio.clamp(0.0, 1.0) * 255.0).round() as u8,
                    color: s.color,
                })
                .collect();
            FillStyle::LinearGradient(Gradient {
                matrix: to_swf_matrix(*matrix),
                spread: decode_gradient_spread(*spread),
                interpolation: decode_gradient_interpolation(*interpolation),
                records,
            })
        }
        Rfd2FillStyle::RadialGradient {
            matrix,
            focal_point,
            spread,
            interpolation,
            stops,
        } => {
            let records = stops
                .iter()
                .map(|s| GradientRecord {
                    ratio: (s.ratio.clamp(0.0, 1.0) * 255.0).round() as u8,
                    color: s.color,
                })
                .collect();
            let grad = Gradient {
                matrix: to_swf_matrix(*matrix),
                spread: decode_gradient_spread(*spread),
                interpolation: decode_gradient_interpolation(*interpolation),
                records,
            };
            if focal_point.abs() > 1e-4 {
                FillStyle::FocalGradient {
                    gradient: grad,
                    focal_point: f32_to_fixed8(focal_point.clamp(-0.99, 0.99)),
                }
            } else {
                FillStyle::RadialGradient(grad)
            }
        }
        Rfd2FillStyle::Bitmap {
            bitmap_id,
            matrix,
            is_smoothed,
            is_repeating,
        } => {
            let local_id = if let Some(pos) = local_bitmaps.iter().position(|&id| id == *bitmap_id)
            {
                pos as u16
            } else {
                let idx = local_bitmaps.len().min(u16::MAX as usize) as u16;
                local_bitmaps.push(*bitmap_id);
                idx
            };
            FillStyle::Bitmap {
                id: local_id,
                matrix: to_swf_bitmap_matrix(*matrix),
                is_smoothed: *is_smoothed,
                is_repeating: *is_repeating,
            }
        }
    }
}

fn pt(x: f32, y: f32) -> Point<Twips> {
    Point::new(f32_px_to_twips(x), f32_px_to_twips(y))
}

fn convert_ops(ops: &[Rfd2DrawOp], bounds: &mut Rectangle<Twips>) -> Vec<DrawCommand> {
    let mut cmds = Vec::with_capacity(ops.len());
    let mut extend = |p: Point<Twips>| {
        bounds.x_min = bounds.x_min.min(p.x);
        bounds.x_max = bounds.x_max.max(p.x);
        bounds.y_min = bounds.y_min.min(p.y);
        bounds.y_max = bounds.y_max.max(p.y);
    };
    for &op in ops {
        match op {
            Rfd2DrawOp::MoveTo { x, y } => {
                let p = pt(x, y);
                extend(p);
                cmds.push(DrawCommand::MoveTo(p));
            }
            Rfd2DrawOp::LineTo { x, y } => {
                let p = pt(x, y);
                extend(p);
                cmds.push(DrawCommand::LineTo(p));
            }
            Rfd2DrawOp::QuadTo { cx, cy, x, y } => {
                let c = pt(cx, cy);
                let a = pt(x, y);
                extend(c);
                extend(a);
                cmds.push(DrawCommand::QuadraticCurveTo {
                    control: c,
                    anchor: a,
                });
            }
            Rfd2DrawOp::CubicTo {
                c1x,
                c1y,
                c2x,
                c2y,
                x,
                y,
            } => {
                let ca = pt(c1x, c1y);
                let cb = pt(c2x, c2y);
                let a = pt(x, y);
                extend(ca);
                extend(cb);
                extend(a);
                cmds.push(DrawCommand::CubicCurveTo {
                    control_a: ca,
                    control_b: cb,
                    anchor: a,
                });
            }
        }
    }
    cmds
}

fn register_rfd2_shape(
    backend: &mut WgpuRenderBackend<SwapChainTarget>,
    shape: &Rfd2Shape,
    bitmaps: &BTreeMap<u32, (BitmapHandle, u32, u32)>,
    scale: f32,
) -> ShapeHandle {
    let mut local_bitmaps = Vec::new();
    let mut owned_fills: Vec<FillStyle> = Vec::new();
    let mut owned_lines: Vec<LineStyle> = Vec::new();
    let mut bounds = Rectangle {
        x_min: Twips::new(i32::MAX),
        y_min: Twips::new(i32::MAX),
        x_max: Twips::new(i32::MIN),
        y_max: Twips::new(i32::MIN),
    };

    enum PathMeta {
        Fill {
            style_idx: usize,
            winding_rule: FillRule,
            commands: Vec<DrawCommand>,
        },
        Stroke {
            style_idx: usize,
            is_closed: bool,
            commands: Vec<DrawCommand>,
        },
    }

    let mut metas = Vec::with_capacity(shape.paths.len());
    for path in &shape.paths {
        match path {
            Rfd2DrawPath::Fill {
                style,
                even_odd,
                ops,
            } => {
                let swf_style = convert_fill_style(style, &mut local_bitmaps);
                let style_idx = owned_fills.len();
                owned_fills.push(swf_style);
                let commands = convert_ops(ops, &mut bounds);
                metas.push(PathMeta::Fill {
                    style_idx,
                    winding_rule: if *even_odd {
                        FillRule::EvenOdd
                    } else {
                        FillRule::NonZero
                    },
                    commands,
                });
            }
            Rfd2DrawPath::Stroke {
                width,
                cap,
                end_cap,
                join,
                miter_limit,
                is_closed,
                allow_scale_x,
                allow_scale_y,
                is_pixel_hinted,
                allow_close,
                style,
                ops,
            } => {
                let swf_fill = convert_fill_style(style, &mut local_bitmaps);
                let start_cap_style = match *cap {
                    1 => LineCapStyle::Round,
                    2 => LineCapStyle::Square,
                    _ => LineCapStyle::None,
                };
                let end_cap_style = match *end_cap {
                    1 => LineCapStyle::Round,
                    2 => LineCapStyle::Square,
                    _ => LineCapStyle::None,
                };
                let join_style = match *join {
                    1 => LineJoinStyle::Round,
                    2 => LineJoinStyle::Bevel,
                    _ => LineJoinStyle::Miter(f32_to_fixed8(miter_limit.clamp(0.0, 255.0))),
                };
                let line = LineStyle::new()
                    .with_width(f32_px_to_twips(width.max(0.0)))
                    .with_start_cap(start_cap_style)
                    .with_end_cap(end_cap_style)
                    .with_join_style(join_style)
                    .with_allow_scale_x(*allow_scale_x)
                    .with_allow_scale_y(*allow_scale_y)
                    .with_is_pixel_hinted(*is_pixel_hinted)
                    .with_allow_close(*allow_close)
                    .with_fill_style(swf_fill);
                let style_idx = owned_lines.len();
                owned_lines.push(line);
                let commands = convert_ops(ops, &mut bounds);
                metas.push(PathMeta::Stroke {
                    style_idx,
                    is_closed: *is_closed,
                    commands,
                });
            }
        }
    }

    if bounds.x_max < bounds.x_min || bounds.y_max < bounds.y_min {
        bounds = Rectangle::default();
    }

    let draw_paths: Vec<DrawPath<'_>> = metas
        .into_iter()
        .map(|meta| match meta {
            PathMeta::Fill {
                style_idx,
                winding_rule,
                commands,
            } => DrawPath::Fill {
                style: std::borrow::Cow::Borrowed(&owned_fills[style_idx]),
                commands,
                winding_rule,
            },
            PathMeta::Stroke {
                style_idx,
                is_closed,
                commands,
            } => DrawPath::Stroke {
                style: std::borrow::Cow::Borrowed(&owned_lines[style_idx]),
                is_closed,
                commands,
            },
        })
        .collect();

    let distilled = DistilledShape {
        paths: draw_paths,
        shape_bounds: bounds,
        edge_bounds: bounds,
        id: (shape.id & 0xffff) as u16,
    };
    let source = LocalBitmapSource {
        local_to_global: &local_bitmaps,
        bitmaps,
    };
    backend.register_shape_with_scale(distilled, &source, scale)
}

#[derive(Clone)]
struct ShapeTessCache {
    entries: [Option<(f32, ShapeHandle)>; RETESSELLATION_CACHE_SIZE],
    len: usize,
}

impl ShapeTessCache {
    fn new() -> Self {
        Self {
            entries: std::array::from_fn(|_| None),
            len: 0,
        }
    }

    fn find_near_and_touch(&mut self, target_scale: f32) -> Option<ShapeHandle> {
        // Fast path: most shapes render at the exact same scale every frame and sit at MRU slot.
        if self.len > 0
            && let Some((cached_scale, handle)) = &self.entries[self.len - 1]
            && *cached_scale == target_scale
        {
            return Some(handle.clone());
        }
        let mut best_index = None;
        let mut best_deviation = f32::INFINITY;
        for (index, entry) in self.entries[..self.len].iter().enumerate() {
            if let Some((cached_scale, _)) = entry {
                let ratio = f32::abs(target_scale / cached_scale);
                if (RETESSELLATION_SCALE_THRESHOLD_INVERSE..=RETESSELLATION_SCALE_THRESHOLD)
                    .contains(&ratio)
                {
                    let deviation = f32::abs(ratio - 1.0);
                    if deviation < best_deviation {
                        best_deviation = deviation;
                        best_index = Some(index);
                    }
                }
            }
        }
        best_index.and_then(|index| self.touch_entry(index))
    }

    fn insert(&mut self, scale: f32, handle: ShapeHandle) {
        if self.len < RETESSELLATION_CACHE_SIZE {
            self.entries[self.len] = Some((scale, handle));
            self.len += 1;
            return;
        }
        for i in 1..self.len {
            self.entries[i - 1] = self.entries[i].take();
        }
        self.entries[self.len - 1] = Some((scale, handle));
    }

    fn touch_entry(&mut self, index: usize) -> Option<ShapeHandle> {
        if index + 1 == self.len {
            return self.entries[index].as_ref().map(|(_, h)| h.clone());
        }
        let entry = self.entries[index].take()?;
        for i in (index + 1)..self.len {
            self.entries[i - 1] = self.entries[i].take();
        }
        let handle = entry.1.clone();
        self.entries[self.len - 1] = Some(entry);
        Some(handle)
    }
}

struct BuildCmdCtx<'a> {
    backend: &'a mut WgpuRenderBackend<SwapChainTarget>,
    shape_defs: &'a BTreeMap<u32, Arc<Rfd2Shape>>,
    shape_caches: &'a mut BTreeMap<u32, ShapeTessCache>,
    bitmaps: &'a BTreeMap<u32, (BitmapHandle, u32, u32)>,
    hi_dpi_caches: &'a BTreeMap<u32, HiDpiCacheEntry>,
}

impl BuildCmdCtx<'_> {
    fn get_or_register_shape(&mut self, shape_id: u32, current_scale: f32) -> Option<ShapeHandle> {
        let scale = if current_scale.is_finite() && current_scale > 1e-4 {
            current_scale
        } else {
            1.0
        };
        if let Some(cache) = self.shape_caches.get_mut(&shape_id)
            && let Some(handle) = cache.find_near_and_touch(scale)
        {
            return Some(handle);
        }
        let shape = self.shape_defs.get(&shape_id)?;
        let handle = register_rfd2_shape(self.backend, shape, self.bitmaps, scale);
        self.shape_caches
            .entry(shape_id)
            .or_insert_with(ShapeTessCache::new)
            .insert(scale, handle.clone());
        Some(handle)
    }
}

#[derive(Clone)]
struct HiDpiCacheEntry {
    handle: BitmapHandle,
    phys_w: u32,
    phys_h: u32,
    scale_x: f32,
    scale_y: f32,
}

fn convert_filters(
    filters: &[Rfd2Filter],
    bitmaps: &BTreeMap<u32, (BitmapHandle, u32, u32)>,
    hi_dpi_caches: &BTreeMap<u32, HiDpiCacheEntry>,
    scale_x: f32,
    scale_y: f32,
) -> Vec<Filter> {
    let mut out = Vec::with_capacity(filters.len());
    for f in filters {
        let mut rf = match f {
            Rfd2Filter::Blur {
                blur_x,
                blur_y,
                passes,
            } => Filter::BlurFilter(BlurFilter {
                blur_x: f32_to_fixed16(*blur_x),
                blur_y: f32_to_fixed16(*blur_y),
                flags: BlurFilterFlags::from_passes((*passes).min(15)),
            }),
            Rfd2Filter::Glow {
                color,
                blur_x,
                blur_y,
                strength,
                passes,
                flags,
                offset_x,
                offset_y,
            } => {
                let inner = (*flags & 1) != 0;
                let knockout = (*flags & 2) != 0;
                let composite_source = (*flags & 4) != 0;
                if offset_x.abs() > 1e-4 || offset_y.abs() > 1e-4 {
                    let distance = offset_x.hypot(*offset_y);
                    let angle = (-*offset_y).atan2(-*offset_x);
                    let mut ds_flags = DropShadowFilterFlags::from_passes((*passes).min(15));
                    if inner {
                        ds_flags |= DropShadowFilterFlags::INNER_SHADOW;
                    }
                    if knockout {
                        ds_flags |= DropShadowFilterFlags::KNOCKOUT;
                    }
                    if composite_source {
                        ds_flags |= DropShadowFilterFlags::COMPOSITE_SOURCE;
                    }
                    Filter::DropShadowFilter(DropShadowFilter {
                        color: *color,
                        blur_x: f32_to_fixed16(*blur_x),
                        blur_y: f32_to_fixed16(*blur_y),
                        angle: f32_to_fixed16(angle),
                        distance: f32_to_fixed16(distance),
                        strength: f32_to_fixed8(*strength),
                        flags: ds_flags,
                    })
                } else {
                    let mut g_flags = GlowFilterFlags::from_passes((*passes).min(15));
                    if inner {
                        g_flags |= GlowFilterFlags::INNER_GLOW;
                    }
                    if knockout {
                        g_flags |= GlowFilterFlags::KNOCKOUT;
                    }
                    if composite_source {
                        g_flags |= GlowFilterFlags::COMPOSITE_SOURCE;
                    }
                    Filter::GlowFilter(GlowFilter {
                        color: *color,
                        blur_x: f32_to_fixed16(*blur_x),
                        blur_y: f32_to_fixed16(*blur_y),
                        strength: f32_to_fixed8(*strength),
                        flags: g_flags,
                    })
                }
            }
            Rfd2Filter::ColorMatrix { matrix } => {
                Filter::ColorMatrixFilter(ColorMatrixFilter { matrix: *matrix })
            }
            Rfd2Filter::Bevel {
                shadow_color,
                highlight_color,
                blur_x,
                blur_y,
                angle,
                distance,
                strength,
                flags,
            } => Filter::BevelFilter(BevelFilter {
                shadow_color: *shadow_color,
                highlight_color: *highlight_color,
                blur_x: f32_to_fixed16(*blur_x),
                blur_y: f32_to_fixed16(*blur_y),
                angle: f32_to_fixed16(*angle),
                distance: f32_to_fixed16(*distance),
                strength: f32_to_fixed8(*strength),
                flags: BevelFilterFlags::from_bits_truncate(*flags),
            }),
            Rfd2Filter::DisplacementMap {
                map_bitmap_id,
                map_point,
                component_x,
                component_y,
                scale_x: dm_sx,
                scale_y: dm_sy,
                viewscale_x,
                viewscale_y,
                mode,
                color,
            } => {
                let (map_bitmap, map_hc_scale) = if *map_bitmap_id == 0 {
                    (None, None)
                } else if let Some(hc) = hi_dpi_caches.get(map_bitmap_id) {
                    (Some(hc.handle.clone()), Some((hc.scale_x, hc.scale_y)))
                } else {
                    (
                        bitmaps.get(map_bitmap_id).map(|(h, _, _)| h.clone()),
                        None,
                    )
                };
                let dm_mode = match *mode {
                    0 => DisplacementMapFilterMode::Clamp,
                    1 => DisplacementMapFilterMode::Color,
                    2 => DisplacementMapFilterMode::Ignore,
                    _ => DisplacementMapFilterMode::Wrap,
                };
                // Compensate HiDPI CCH1 map_bitmap dimensions before rf.scale(scale_x, scale_y)
                // so map_uv isn't double-scaled while displacement magnitude stays exact.
                let (adj_dm_sx, adj_dm_sy, adj_vs_x, adj_vs_y) =
                    if let Some((hc_sx, hc_sy)) = map_hc_scale {
                        let sx_safe = hc_sx.max(1e-4);
                        let sy_safe = hc_sy.max(1e-4);
                        (
                            *dm_sx * sx_safe,
                            *dm_sy * sy_safe,
                            *viewscale_x / sx_safe,
                            *viewscale_y / sy_safe,
                        )
                    } else {
                        (*dm_sx, *dm_sy, *viewscale_x, *viewscale_y)
                    };
                Filter::DisplacementMapFilter(DisplacementMapFilter {
                    color: *color,
                    component_x: *component_x,
                    component_y: *component_y,
                    map_bitmap,
                    map_point: *map_point,
                    mode: dm_mode,
                    scale_x: adj_dm_sx,
                    scale_y: adj_dm_sy,
                    viewscale_x: adj_vs_x,
                    viewscale_y: adj_vs_y,
                })
            }
        };
        rf.scale(scale_x, scale_y);
        if !rf.impotent() {
            out.push(rf);
        }
    }
    out
}

fn build_command_list(
    cmds: &[Rfd2Command],
    ctx: &mut BuildCmdCtx<'_>,
    scale_x: f32,
    scale_y: f32,
) -> CommandList {
    let mut out = CommandList::new();
    out.commands.reserve(cmds.len());
    let scale_mat = Matrix::scale(scale_x, scale_y);
    for cmd in cmds {
        match cmd {
            Rfd2Command::RenderShape {
                shape_id,
                transform,
            } => {
                let mut t = transform.clone();
                t.matrix = scale_mat * t.matrix;
                // Rotation- and reflection-invariant RMS column norm (avoids collapse on 45 deg mirrors).
                let current_scale = ((t.matrix.a * t.matrix.a
                    + t.matrix.b * t.matrix.b
                    + t.matrix.c * t.matrix.c
                    + t.matrix.d * t.matrix.d)
                    * 0.5)
                    .sqrt()
                    .max(1.0);
                if let Some(handle) = ctx.get_or_register_shape(*shape_id, current_scale) {
                    out.commands.push(Command::RenderShape {
                        shape: handle,
                        transform: t,
                    });
                }
            }
            Rfd2Command::RenderBitmap {
                bitmap_id,
                transform,
                smoothing,
                pixel_snapping,
                region,
            } => {
                if let Some(hc) = ctx.hi_dpi_caches.get(bitmap_id) {
                    let mut t = transform.clone();
                    let inv_scale = Matrix::scale(1.0 / hc.scale_x, 1.0 / hc.scale_y);
                    t.matrix = scale_mat * t.matrix * inv_scale;
                    let pixel_region = if *region == [0, 0, 0, 0] {
                        PixelRegion::for_whole_size(hc.phys_w, hc.phys_h)
                    } else {
                        let x0 = ((region[0] as f32) * hc.scale_x).floor().max(0.0) as u32;
                        let y0 = ((region[1] as f32) * hc.scale_y).floor().max(0.0) as u32;
                        let x1 = ((region[2] as f32) * hc.scale_x).ceil().max(0.0) as u32;
                        let y1 = ((region[3] as f32) * hc.scale_y).ceil().max(0.0) as u32;
                        PixelRegion {
                            x_min: x0.min(hc.phys_w),
                            y_min: y0.min(hc.phys_h),
                            x_max: x1.min(hc.phys_w),
                            y_max: y1.min(hc.phys_h),
                        }
                    };
                    out.commands.push(Command::RenderBitmap {
                        bitmap: hc.handle.clone(),
                        transform: t,
                        smoothing: *smoothing,
                        pixel_snapping: PixelSnapping::Always,
                        region: pixel_region,
                    });
                } else if let Some((handle, bw, bh)) = ctx.bitmaps.get(bitmap_id) {
                    let mut t = transform.clone();
                    t.matrix = scale_mat * t.matrix;
                    let pixel_region = if *region == [0, 0, 0, 0] {
                        PixelRegion::for_whole_size(*bw, *bh)
                    } else {
                        PixelRegion {
                            x_min: region[0].min(*bw),
                            y_min: region[1].min(*bh),
                            x_max: region[2].min(*bw),
                            y_max: region[3].min(*bh),
                        }
                    };
                    out.commands.push(Command::RenderBitmap {
                        bitmap: handle.clone(),
                        transform: t,
                        smoothing: *smoothing,
                        pixel_snapping: *pixel_snapping,
                        region: pixel_region,
                    });
                }
            }
            Rfd2Command::DrawRect { color, matrix } => {
                out.commands.push(Command::DrawRect {
                    color: *color,
                    matrix: scale_mat * *matrix,
                });
            }
            Rfd2Command::DrawLine { color, matrix } => {
                out.commands.push(Command::DrawLine {
                    color: *color,
                    matrix: scale_mat * *matrix,
                });
            }
            Rfd2Command::DrawLineRect { color, matrix } => {
                out.commands.push(Command::DrawLineRect {
                    color: *color,
                    matrix: scale_mat * *matrix,
                });
            }
            Rfd2Command::PushMask => out.commands.push(Command::PushMask),
            Rfd2Command::ActivateMask => out.commands.push(Command::ActivateMask),
            Rfd2Command::DeactivateMask => out.commands.push(Command::DeactivateMask),
            Rfd2Command::PopMask => out.commands.push(Command::PopMask),
            Rfd2Command::Blend { mode, commands } => {
                let inner = build_command_list(commands, ctx, scale_x, scale_y);
                out.commands
                    .push(Command::Blend(inner, RenderBlendMode::Builtin(*mode)));
            }
            Rfd2Command::RenderAlphaMask { maskee, mask } => {
                let maskee_commands = build_command_list(maskee, ctx, scale_x, scale_y);
                let mask_commands = build_command_list(mask, ctx, scale_x, scale_y);
                out.commands.push(Command::RenderAlphaMask {
                    maskee_commands,
                    mask_commands,
                });
            }
        }
    }
    out
}

fn shape_referenced_bitmaps(shape: &Rfd2Shape) -> Vec<u32> {
    let mut ids = Vec::new();
    for path in &shape.paths {
        let style = match path {
            Rfd2DrawPath::Fill { style, .. } => style,
            Rfd2DrawPath::Stroke { style, .. } => style,
        };
        if let Rfd2FillStyle::Bitmap { bitmap_id, .. } = style
            && *bitmap_id != 0
            && !ids.contains(bitmap_id)
        {
            ids.push(*bitmap_id);
        }
    }
    ids
}

#[derive(Clone)]
struct PresenterSnapshot {
    shape_defs: BTreeMap<u32, Arc<Rfd2Shape>>,
    bitmap_to_shapes: BTreeMap<u32, BTreeSet<u32>>,
    bitmaps: BTreeMap<u32, (BitmapHandle, u32, u32)>,
    vector_caches: BTreeMap<u32, StoredVectorCache>,
    hi_dpi_caches: BTreeMap<u32, HiDpiCacheEntry>,
    dirty_vector_cache_ids: BTreeSet<u32>,
}

/// WebGL2 / wgpu presenter that renders deterministic `RFD2` + `CCH1` packets
/// through Ruffle's upstream `WgpuRenderBackend<SwapChainTarget>`.
#[wasm_bindgen]
pub struct Rfd2WgpuPresenter {
    canvas: HtmlCanvasElement,
    backend: WgpuRenderBackend<SwapChainTarget>,
    shape_defs: BTreeMap<u32, Arc<Rfd2Shape>>,
    bitmap_to_shapes: BTreeMap<u32, BTreeSet<u32>>,
    shape_caches: BTreeMap<u32, ShapeTessCache>,
    bitmaps: BTreeMap<u32, (BitmapHandle, u32, u32)>,
    vector_caches: BTreeMap<u32, StoredVectorCache>,
    hi_dpi_caches: BTreeMap<u32, HiDpiCacheEntry>,
    dirty_vector_cache_ids: BTreeSet<u32>,
    next_vc_seq: u64,
    output_size: (u32, u32),
    scale_x: f32,
    scale_y: f32,
    current_quality: StageQuality,
    last_stage_size: (u32, u32),
    last_clear_color: Color,
    last_commands: Vec<Rfd2Command>,
    has_last_frame: bool,
    resource_gen: u64,
    last_snapshot: Option<(u64, Arc<PresenterSnapshot>)>,
    snapshots: BTreeMap<u32, Arc<PresenterSnapshot>>,
    pinned_snapshots: BTreeSet<u32>,
    next_snapshot_id: u32,
    is_transparent: bool,
}

impl Rfd2WgpuPresenter {
    #[inline]
    fn mark_resources_dirty(&mut self) {
        self.resource_gen = self.resource_gen.wrapping_add(1);
        self.last_snapshot = None;
    }

    fn register_shape_bitmap_refs(&mut self, shape_id: u32, shape: &Rfd2Shape) {
        for bmp_id in shape_referenced_bitmaps(shape) {
            self.bitmap_to_shapes
                .entry(bmp_id)
                .or_default()
                .insert(shape_id);
        }
    }

    fn unregister_shape_bitmap_refs(&mut self, shape_id: u32, old_shape: &Rfd2Shape) {
        for bmp_id in shape_referenced_bitmaps(old_shape) {
            if let Some(set) = self.bitmap_to_shapes.get_mut(&bmp_id) {
                set.remove(&shape_id);
                if set.is_empty() {
                    self.bitmap_to_shapes.remove(&bmp_id);
                }
            }
        }
    }

    fn invalidate_shapes_for_bitmap(&mut self, bitmap_id: u32) {
        if let Some(shape_ids) = self.bitmap_to_shapes.get(&bitmap_id) {
            for shape_id in shape_ids {
                self.shape_caches.remove(shape_id);
            }
        }
    }

    fn draw_commands_to_surface(
        &mut self,
        stage_w_u32: u32,
        stage_h_u32: u32,
        clear_color: Color,
        commands: &[Rfd2Command],
        out_width: u32,
        out_height: u32,
    ) {
        let target_w = out_width.max(1).min(MAX_GPU_DIM);
        let target_h = out_height.max(1).min(MAX_GPU_DIM);
        let stage_w = stage_w_u32.max(1) as f32;
        let stage_h = stage_h_u32.max(1) as f32;
        let scale_x = target_w as f32 / stage_w;
        let scale_y = target_h as f32 / stage_h;

        if self.output_size != (target_w, target_h) {
            self.canvas.set_width(target_w);
            self.canvas.set_height(target_h);
            self.output_size = (target_w, target_h);
            self.backend.set_viewport_dimensions(ViewportDimensions {
                width: target_w,
                height: target_h,
                scale_factor: f64::from(scale_x.max(scale_y)),
            });
        }

        let scale_changed =
            (self.scale_x - scale_x).abs() > 1e-3 || (self.scale_y - scale_y).abs() > 1e-3;
        if scale_changed {
            self.scale_x = scale_x;
            self.scale_y = scale_y;
            if !self.vector_caches.is_empty() {
                self.mark_resources_dirty();
                for &id in self.vector_caches.keys() {
                    self.dirty_vector_cache_ids.insert(id);
                }
            }
        }

        // Rasterize dirty CCH1 vector caches in strict child-before-parent (`seq`) order.
        let mut dirty_vcs: Vec<(u64, u32)> = self
            .dirty_vector_cache_ids
            .iter()
            .filter_map(|id| self.vector_caches.get(id).map(|vc| (vc.seq, *id)))
            .collect();
        if !dirty_vcs.is_empty() {
            self.mark_resources_dirty();
        }
        dirty_vcs.sort_by_key(|&(seq, _)| seq);
        self.dirty_vector_cache_ids.clear();

        // Phase 1: ensure GPU backing textures exist for every dirty cache so parent
        // caches can reference child cache handles when building their command lists.
        for &(_, id) in &dirty_vcs {
            let Some(vc) = self.vector_caches.get(&id) else {
                continue;
            };
            if vc.width == 0 || vc.height == 0 {
                continue;
            }
            let phys_w = ((vc.width as f32) * scale_x)
                .round()
                .clamp(1.0, MAX_GPU_DIM as f32) as u32;
            let phys_h = ((vc.height as f32) * scale_y)
                .round()
                .clamp(1.0, MAX_GPU_DIM as f32) as u32;
            let eff_sx = phys_w as f32 / vc.width as f32;
            let eff_sy = phys_h as f32 / vc.height as f32;
            let reuse = self
                .hi_dpi_caches
                .get(&id)
                .filter(|hc| {
                    hc.phys_w == phys_w
                        && hc.phys_h == phys_h
                        && Arc::strong_count(&hc.handle.0) == 1
                })
                .map(|hc| hc.handle.clone());
            let handle = if let Some(h) = reuse {
                h
            } else if let (Some(nw), Some(nh)) = (NonZeroU32::new(phys_w), NonZeroU32::new(phys_h))
            {
                match self.backend.create_empty_texture(nw, nh) {
                    Ok(h) => h,
                    Err(_) => continue,
                }
            } else {
                continue;
            };
            self.hi_dpi_caches.insert(
                id,
                HiDpiCacheEntry {
                    handle,
                    phys_w,
                    phys_h,
                    scale_x: eff_sx,
                    scale_y: eff_sy,
                },
            );
        }

        // Phase 2: build GPU BitmapCacheEntry list in child-before-parent order.
        let mut cache_entries = Vec::with_capacity(dirty_vcs.len());
        let mut cmd_ctx = BuildCmdCtx {
            backend: &mut self.backend,
            shape_defs: &self.shape_defs,
            shape_caches: &mut self.shape_caches,
            bitmaps: &self.bitmaps,
            hi_dpi_caches: &self.hi_dpi_caches,
        };
        for &(_, id) in &dirty_vcs {
            let Some(vc) = self.vector_caches.get(&id) else {
                continue;
            };
            let Some(hc) = cmd_ctx.hi_dpi_caches.get(&id) else {
                continue;
            };
            let (hc_handle, hc_sx, hc_sy) = (hc.handle.clone(), hc.scale_x, hc.scale_y);
            let cmds = build_command_list(&vc.commands, &mut cmd_ctx, hc_sx, hc_sy);
            let filters = convert_filters(
                &vc.filters,
                cmd_ctx.bitmaps,
                cmd_ctx.hi_dpi_caches,
                hc_sx,
                hc_sy,
            );
            cache_entries.push(BitmapCacheEntry {
                handle: hc_handle,
                commands: cmds,
                clear: vc.clear,
                filters,
            });
        }

        let stage_cmds = build_command_list(commands, &mut cmd_ctx, scale_x, scale_y);
        let effective_clear = if self.is_transparent {
            Color::from_rgba(0)
        } else {
            clear_color
        };
        self.backend
            .submit_frame(effective_clear, stage_cmds, cache_entries);
    }
}

#[wasm_bindgen]
impl Rfd2WgpuPresenter {
    /// Initializes a `WgpuRenderBackend<SwapChainTarget>` (`wgpu-webgl`) on the
    /// supplied canvas without logging console errors on fallback.
    pub async fn create(canvas: HtmlCanvasElement) -> Result<Rfd2WgpuPresenter, JsValue> {
        Self::create_with_options(canvas, false).await
    }

    /// Initializes `Rfd2WgpuPresenter` with optional transparent stage clearing (`wmode="transparent"`).
    pub async fn create_with_options(
        canvas: HtmlCanvasElement,
        is_transparent: bool,
    ) -> Result<Rfd2WgpuPresenter, JsValue> {
        let mut backend = WgpuRenderBackend::for_canvas(canvas.clone(), false)
            .await
            .map_err(|e| JsValue::from_str(&format!("wgpu-webgl init unavailable: {e}")))?;
        backend.set_quality(StageQuality::High);
        Ok(Self {
            canvas,
            backend,
            shape_defs: BTreeMap::new(),
            bitmap_to_shapes: BTreeMap::new(),
            shape_caches: BTreeMap::new(),
            bitmaps: BTreeMap::new(),
            vector_caches: BTreeMap::new(),
            hi_dpi_caches: BTreeMap::new(),
            dirty_vector_cache_ids: BTreeSet::new(),
            next_vc_seq: 1,
            output_size: (0, 0),
            scale_x: 1.0,
            scale_y: 1.0,
            current_quality: StageQuality::High,
            last_stage_size: (0, 0),
            last_clear_color: Color::WHITE,
            last_commands: Vec::new(),
            has_last_frame: false,
            resource_gen: 1,
            last_snapshot: None,
            snapshots: BTreeMap::new(),
            pinned_snapshots: BTreeSet::new(),
            next_snapshot_id: 1,
            is_transparent,
        })
    }

    pub fn set_transparent(&mut self, transparent: bool) {
        self.is_transparent = transparent;
    }

    pub fn renderer_name(&self) -> String {
        "wgpu-webgl".to_string()
    }

    pub fn clear_resources(&mut self) {
        self.shape_defs.clear();
        self.bitmap_to_shapes.clear();
        self.shape_caches.clear();
        self.bitmaps.clear();
        self.vector_caches.clear();
        self.hi_dpi_caches.clear();
        self.dirty_vector_cache_ids.clear();
        self.last_commands.clear();
        self.has_last_frame = false;
        self.snapshots.clear();
        self.pinned_snapshots.clear();
        self.mark_resources_dirty();
    }

    /// Pins a snapshot ID (e.g. T0 baseline) so automatic ring eviction never drops it.
    pub fn pin_snapshot(&mut self, snap_id: u32) -> bool {
        if self.snapshots.contains_key(&snap_id) {
            self.pinned_snapshots.insert(snap_id);
            true
        } else {
            false
        }
    }

    pub fn unpin_snapshot(&mut self, snap_id: u32) {
        self.pinned_snapshots.remove(&snap_id);
    }

    pub fn snapshot_resources(&mut self) -> u32 {
        let id = self.next_snapshot_id;
        self.next_snapshot_id = self.next_snapshot_id.wrapping_add(1).max(1);
        let unpinned_count = self
            .snapshots
            .len()
            .saturating_sub(self.pinned_snapshots.len());
        if unpinned_count >= MAX_SNAPSHOTS
            && let Some(oldest) = self
                .snapshots
                .keys()
                .find(|k| !self.pinned_snapshots.contains(k))
                .copied()
        {
            self.snapshots.remove(&oldest);
        }
        // Copy-on-write O(1) reuse when no GPU shapes/bitmaps/caches mutated since the
        // previous rollback snapshot (99%+ of steady gameplay frames).
        let snap = if let Some((snap_gen, ref cached)) = self.last_snapshot
            && snap_gen == self.resource_gen
        {
            Arc::clone(cached)
        } else {
            let fresh = Arc::new(PresenterSnapshot {
                shape_defs: self.shape_defs.clone(),
                bitmap_to_shapes: self.bitmap_to_shapes.clone(),
                bitmaps: self.bitmaps.clone(),
                vector_caches: self.vector_caches.clone(),
                hi_dpi_caches: self.hi_dpi_caches.clone(),
                dirty_vector_cache_ids: self.dirty_vector_cache_ids.clone(),
            });
            self.last_snapshot = Some((self.resource_gen, Arc::clone(&fresh)));
            fresh
        };
        self.snapshots.insert(id, snap);
        id
    }

    pub fn restore_resources(&mut self, snap_id: u32) -> bool {
        let Some(snap) = self.snapshots.get(&snap_id).cloned() else {
            return false;
        };
        let prev_shape_defs = std::mem::replace(&mut self.shape_defs, snap.shape_defs.clone());
        let prev_bitmaps = std::mem::replace(&mut self.bitmaps, snap.bitmaps.clone());
        self.bitmap_to_shapes = snap.bitmap_to_shapes.clone();
        // Preserve already-tessellated GPU shapes only when BOTH their vector definition
        // AND every referenced bitmap handle's GPU texture identity are unchanged.
        self.shape_caches.retain(|id, _| {
            let Some(old_def) = prev_shape_defs.get(id) else {
                return false;
            };
            let Some(new_def) = self.shape_defs.get(id) else {
                return false;
            };
            if !Arc::ptr_eq(old_def, new_def) {
                return false;
            }
            for bmp_id in shape_referenced_bitmaps(new_def) {
                let same_bmp = matches!(
                    (prev_bitmaps.get(&bmp_id), self.bitmaps.get(&bmp_id)),
                    (Some((old_h, _, _)), Some((new_h, _, _))) if Arc::ptr_eq(&old_h.0, &new_h.0)
                );
                if !same_bmp {
                    return false;
                }
            }
            true
        });
        self.vector_caches = snap.vector_caches.clone();
        self.hi_dpi_caches = snap.hi_dpi_caches.clone();
        self.dirty_vector_cache_ids = snap.dirty_vector_cache_ids.clone();
        self.resource_gen = self.resource_gen.wrapping_add(1);
        self.last_snapshot = Some((self.resource_gen, snap));
        true
    }

    /// Re-presents the most recently drawn frame's cached command list at a new canvas
    /// backing size without re-applying `dirty_bitmaps` / `DRT1` subrects or triggering CoW.
    pub fn re_present_last_frame(&mut self, out_width: u32, out_height: u32) -> Result<bool, JsValue> {
        if !self.has_last_frame {
            return Ok(false);
        }
        let (stage_w, stage_h) = self.last_stage_size;
        let clear_color = self.last_clear_color;
        let commands = std::mem::take(&mut self.last_commands);
        self.draw_commands_to_surface(
            stage_w,
            stage_h,
            clear_color,
            &commands,
            out_width,
            out_height,
        );
        self.last_commands = commands;
        Ok(true)
    }

    pub fn release_snapshot(&mut self, snap_id: u32) {
        self.pinned_snapshots.remove(&snap_id);
        self.snapshots.remove(&snap_id);
    }

    pub fn present_packet(
        &mut self,
        packet_bytes: &[u8],
        out_width: u32,
        out_height: u32,
        draw_canvas: bool,
    ) -> Result<(), JsValue> {
        let frame = decode_rfd2_packet(packet_bytes, !draw_canvas, &mut self.next_vc_seq)
            .map_err(|e| JsValue::from_str(&e))?;

        let has_resource_mutation = !frame.freed_shapes.is_empty()
            || !frame.freed_bitmaps.is_empty()
            || !frame.dirty_bitmaps.is_empty()
            || !frame.dirty_bitmap_rects.is_empty()
            || !frame.dirty_shapes.is_empty()
            || !frame.dirty_vector_caches.is_empty();
        if has_resource_mutation {
            self.mark_resources_dirty();
        }

        if let Some(q) = frame.stage_quality
            && self.current_quality != q
        {
            self.current_quality = q;
            self.backend.set_quality(q);
        }

        for id in &frame.freed_shapes {
            if let Some(old_shape) = self.shape_defs.remove(id) {
                self.unregister_shape_bitmap_refs(*id, &old_shape);
            }
            self.shape_caches.remove(id);
        }
        for id in &frame.freed_bitmaps {
            self.bitmaps.remove(id);
            self.invalidate_shapes_for_bitmap(*id);
            self.vector_caches.remove(id);
            self.hi_dpi_caches.remove(id);
            self.dirty_vector_cache_ids.remove(id);
        }

        let incoming_vc_ids: BTreeSet<u32> =
            frame.dirty_vector_caches.iter().map(|vc| vc.id).collect();

        for bmp in &frame.dirty_bitmaps {
            if bmp.width == 0 || bmp.height == 0 {
                continue;
            }
            if incoming_vc_ids.contains(&bmp.id) {
                // This bitmap is backed by a lossless CCH1 vector cache that will be
                // rasterized natively on the GPU; skip uploading the 1x SoftCanvas fallback.
                continue;
            }
            // Non-CCH1 bitmap update supersedes any prior vector cache with the same ID.
            self.vector_caches.remove(&bmp.id);
            self.hi_dpi_caches.remove(&bmp.id);
            self.dirty_vector_cache_ids.remove(&bmp.id);

            if bmp.rgba.is_empty() {
                // 0-byte empty transparent texture placeholder emitted by create_empty_texture.
                if let (Some(nw), Some(nh)) = (
                    NonZeroU32::new(bmp.width.min(MAX_GPU_DIM)),
                    NonZeroU32::new(bmp.height.min(MAX_GPU_DIM)),
                ) && let Ok(handle) = self.backend.create_empty_texture(nw, nh)
                {
                    self.bitmaps.insert(bmp.id, (handle, nw.get(), nh.get()));
                    self.invalidate_shapes_for_bitmap(bmp.id);
                }
                continue;
            }
            let expected_len = (bmp.width as usize)
                .checked_mul(bmp.height as usize)
                .and_then(|px| px.checked_mul(4));
            if expected_len != Some(bmp.rgba.len()) {
                continue;
            }

            if let Some((existing, ew, eh)) = self.bitmaps.get(&bmp.id)
                && *ew == bmp.width
                && *eh == bmp.height
                && Arc::strong_count(&existing.0) == 1
            {
                let handle = existing.clone();
                let r_bmp = Bitmap::new(bmp.width, bmp.height, BitmapFormat::Rgba, &bmp.rgba);
                if self
                    .backend
                    .update_texture(
                        &handle,
                        r_bmp,
                        PixelRegion::for_whole_size(bmp.width, bmp.height),
                    )
                    .is_ok()
                {
                    continue;
                }
            }
            let r_bmp = Bitmap::new(bmp.width, bmp.height, BitmapFormat::Rgba, &bmp.rgba);
            if let Ok(handle) = self.backend.register_bitmap(r_bmp) {
                self.bitmaps.insert(bmp.id, (handle, bmp.width, bmp.height));
                // Copy-on-write replacement allocated a new GPU texture view; invalidate
                // any cached shapes bound to the previous texture (e.g. beginBitmapFill).
                self.invalidate_shapes_for_bitmap(bmp.id);
            }
        }

        // Pass 1: batch all CoW texture clones onto the active command encoder (zero mid-loop flushes).
        let mut has_valid_subrects = false;
        for rect in &frame.dirty_bitmap_rects {
            if rect.width == 0 || rect.height == 0 {
                continue;
            }
            let expected_len = (rect.width as usize)
                .checked_mul(rect.height as usize)
                .and_then(|px| px.checked_mul(4));
            if expected_len != Some(rect.rgba.len()) {
                continue;
            }
            let (is_shared, existing, ew, eh) = match self.bitmaps.get(&rect.id) {
                Some((h, ew, eh)) => (Arc::strong_count(&h.0) > 1, h.clone(), *ew, *eh),
                None => continue,
            };
            if rect.x >= ew || rect.y >= eh {
                continue;
            }
            has_valid_subrects = true;
            self.vector_caches.remove(&rect.id);
            self.hi_dpi_caches.remove(&rect.id);
            self.dirty_vector_cache_ids.remove(&rect.id);
            if is_shared
                && let Ok(cloned) = self.backend.clone_texture_with_flush(&existing, false)
            {
                self.bitmaps.insert(rect.id, (cloned, ew, eh));
                self.invalidate_shapes_for_bitmap(rect.id);
            }
        }
        // Single flush commits all pending draw commands and CoW texture copies before write_texture.
        if has_valid_subrects {
            self.backend.flush_active_frame();
            for rect in &frame.dirty_bitmap_rects {
                if rect.width == 0 || rect.height == 0 {
                    continue;
                }
                let expected_len = (rect.width as usize)
                    .checked_mul(rect.height as usize)
                    .and_then(|px| px.checked_mul(4));
                if expected_len != Some(rect.rgba.len()) {
                    continue;
                }
                let Some((target_handle, ew, eh)) = self.bitmaps.get(&rect.id) else {
                    continue;
                };
                if rect.x.saturating_add(rect.width) > *ew
                    || rect.y.saturating_add(rect.height) > *eh
                {
                    continue;
                }
                let _ = self.backend.update_texture_subrect_with_flush(
                    target_handle,
                    rect.x,
                    rect.y,
                    rect.width,
                    rect.height,
                    &rect.rgba,
                    false,
                );
            }
        }
        for shape in frame.dirty_shapes {
            let id = shape.id;
            let arc_shape = Arc::new(shape);
            if let Some(old_shape) = self.shape_defs.insert(id, Arc::clone(&arc_shape)) {
                self.unregister_shape_bitmap_refs(id, &old_shape);
            }
            self.register_shape_bitmap_refs(id, &arc_shape);
            self.shape_caches.remove(&id);
        }

        for vc in frame.dirty_vector_caches {
            let id = vc.id;
            self.bitmaps.remove(&id);
            self.invalidate_shapes_for_bitmap(id);
            self.vector_caches.insert(id, vc);
            self.dirty_vector_cache_ids.insert(id);
        }

        if !draw_canvas {
            return Ok(());
        }

        self.draw_commands_to_surface(
            frame.width,
            frame.height,
            frame.clear_color,
            &frame.commands,
            out_width,
            out_height,
        );
        self.last_stage_size = (frame.width, frame.height);
        self.last_clear_color = frame.clear_color;
        self.last_commands = frame.commands;
        self.has_last_frame = true;
        Ok(())
    }
}
