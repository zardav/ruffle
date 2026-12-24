//! Binary `RFD2` frame packet decoder produced by `ruffle_det_vm`.
//!
//! Decodes freed resource IDs, dirty vector shapes, dirty RGBA bitmaps,
//! binary draw command lists, clear color, frame digests, and stereo PCM audio
//! directly into host structures ready for `ruffle_render_wgpu::WgpuRenderBackend`
//! and Libretro's `retro_audio_sample_batch_t`.

use ruffle_render::bitmap::PixelSnapping;
use ruffle_render::matrix::Matrix;
use ruffle_render::quality::StageQuality;
use ruffle_render::transform::Transform;
use swf::{BlendMode, Color, ColorTransform, Fixed8, Twips};

const RFD2_MAGIC: [u8; 4] = *b"RFD2";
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

#[derive(Debug, Clone)]
pub struct Rfd2GradientStop {
    pub ratio: f32,
    pub color: Color,
}

#[derive(Debug, Clone)]
pub enum Rfd2FillStyle {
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

#[derive(Debug, Clone, Copy)]
pub enum Rfd2DrawOp {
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

#[derive(Debug, Clone)]
pub enum Rfd2DrawPath {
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

#[derive(Debug, Clone)]
pub struct Rfd2Shape {
    pub id: u32,
    pub paths: Vec<Rfd2DrawPath>,
}

#[derive(Debug, Clone)]
pub struct Rfd2Bitmap {
    pub id: u32,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[derive(Debug, Clone)]
pub enum Rfd2Command {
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

#[derive(Debug, Clone)]
pub enum Rfd2Filter {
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

#[derive(Debug, Clone)]
pub struct Rfd2VectorCache {
    pub id: u32,
    pub width: u32,
    pub height: u32,
    pub clear: Color,
    pub commands: Vec<Rfd2Command>,
    pub filters: Vec<Rfd2Filter>,
}

#[derive(Debug, Clone)]
pub struct Rfd2BitmapRect {
    pub id: u32,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct Rfd2Frame {
    pub width: u32,
    pub height: u32,
    pub clear_color: Color,
    pub frame_index: u32,
    pub render_digest: u64,
    pub audio_digest: u64,
    pub freed_shapes: Vec<u32>,
    pub freed_bitmaps: Vec<u32>,
    pub dirty_shapes: Vec<Rfd2Shape>,
    pub dirty_bitmaps: Vec<Rfd2Bitmap>,
    pub dirty_vector_caches: Vec<Rfd2VectorCache>,
    pub dirty_bitmap_rects: Vec<Rfd2BitmapRect>,
    pub commands: Vec<Rfd2Command>,
    /// Interleaved stereo `i16` PCM at 44,100 Hz ready for `retro_audio_sample_batch_t`.
    pub pcm_stereo_i16: Vec<i16>,
    /// Optional `StageQuality` reported by the SWF via the `RFT1` trailer.
    pub stage_quality: Option<StageQuality>,
    /// Mouse visibility & cursor reported via the `RFT1` trailer.
    pub mouse_visible: bool,
    pub mouse_cursor: u8,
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
                "RFD2 unexpected EOF at offset {} (needed {n} bytes, len {})",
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

    fn read_u64(&mut self) -> Result<u64, String> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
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
            tx: Twips::from_pixels(f64::from(tx)),
            ty: Twips::from_pixels(f64::from(ty)),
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
            r_multiply: Fixed8::from_f32(r_mul),
            g_multiply: Fixed8::from_f32(g_mul),
            b_multiply: Fixed8::from_f32(b_mul),
            a_multiply: Fixed8::from_f32(a_mul),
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

/// Decodes a complete `RFD2` binary frame packet.
///
/// When `decode_video` is `false` (e.g. Run-Ahead skipped frames or software fallback
/// where only PCM audio is needed from the packet), skips parsing shapes/bitmaps/commands
/// and only extracts metadata and stereo PCM samples!
pub fn decode_rfd2_packet(bytes: &[u8], decode_video: bool) -> Result<Rfd2Frame, String> {
    let mut r = Reader::new(bytes);
    let magic = r.read_bytes(4)?;
    if magic != RFD2_MAGIC {
        return Err("Invalid RFD2 frame packet magic".to_string());
    }

    let width = r.read_u32()?;
    let height = r.read_u32()?;
    let clear_color = r.read_color()?;
    let frame_index = r.read_u32()?;
    let render_digest = r.read_u64()?;
    let audio_digest = r.read_u64()?;

    let freed_shape_count = r.read_u32()? as usize;
    let mut freed_shapes = Vec::with_capacity(if decode_video { freed_shape_count.min(4096) } else { 0 });
    for _ in 0..freed_shape_count {
        let id = r.read_u32()?;
        if decode_video {
            freed_shapes.push(id);
        }
    }

    let freed_bitmap_count = r.read_u32()? as usize;
    let mut freed_bitmaps = Vec::with_capacity(if decode_video { freed_bitmap_count.min(4096) } else { 0 });
    for _ in 0..freed_bitmap_count {
        let id = r.read_u32()?;
        if decode_video {
            freed_bitmaps.push(id);
        }
    }

    let dirty_shape_count = r.read_u32()? as usize;
    let mut dirty_shapes = Vec::with_capacity(if decode_video { dirty_shape_count.min(4096) } else { 0 });
    for _ in 0..dirty_shape_count {
        let id = r.read_u32()?;
        let path_count = r.read_u32()? as usize;
        let mut paths = Vec::with_capacity(if decode_video { path_count.min(4096) } else { 0 });
        for _ in 0..path_count {
            let tag = r.read_u8()?;
            match tag {
                0 => {
                    let even_odd = r.read_u8()? != 0;
                    let style = r.read_fill_style()?;
                    let ops = r.read_ops()?;
                    if decode_video {
                        paths.push(Rfd2DrawPath::Fill {
                            style,
                            even_odd,
                            ops,
                        });
                    }
                }
                1 => {
                    let width = r.read_f32()?;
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
                    if decode_video {
                        paths.push(Rfd2DrawPath::Stroke {
                            width,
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
                }
                other => return Err(format!("Unknown RFD2 path tag {other}")),
            }
        }
        if decode_video {
            dirty_shapes.push(Rfd2Shape { id, paths });
        }
    }

    let dirty_bitmap_count = r.read_u32()? as usize;
    let mut dirty_bitmaps = Vec::with_capacity(if decode_video { dirty_bitmap_count.min(4096) } else { 0 });
    for _ in 0..dirty_bitmap_count {
        let id = r.read_u32()?;
        let bw = r.read_u32()?;
        let bh = r.read_u32()?;
        let byte_len = r.read_u32()? as usize;
        let rgba = r.read_bytes(byte_len)?;
        if decode_video {
            dirty_bitmaps.push(Rfd2Bitmap {
                id,
                width: bw,
                height: bh,
                rgba: rgba.to_vec(),
            });
        }
    }

    let cmd_byte_len = r.read_u32()? as usize;
    let cmd_bytes = r.read_bytes(cmd_byte_len)?;
    let commands = if decode_video && !cmd_bytes.is_empty() {
        let mut cr = Reader::new(cmd_bytes);
        cr.read_command_list(0)?
    } else {
        Vec::new()
    };

    let pcm_count = r.read_u32()? as usize;
    let pcm_byte_len = pcm_count.checked_mul(4).ok_or_else(|| "RFD2 PCM sample count overflow".to_string())?;
    let pcm_bytes = r.read_bytes(pcm_byte_len)?;
    let mut pcm_stereo_i16 = Vec::with_capacity(pcm_count);
    for chunk in pcm_bytes.as_chunks::<4>().0 {
        let sample = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let clamped = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        pcm_stereo_i16.push((clamped * 32767.0).round() as i16);
    }

    let mut dirty_vector_caches = Vec::new();
    let mut dirty_bitmap_rects = Vec::new();
    let mut stage_quality = None;
    let mut mouse_visible = true;
    let mut mouse_cursor = 0u8;
    if decode_video {
        while r.remaining() >= 8 {
            let chunk_magic = r.read_bytes(4)?;
            if chunk_magic == CCH1_MAGIC {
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
                    dirty_vector_caches.push(Rfd2VectorCache {
                        id,
                        width: vw,
                        height: vh,
                        clear,
                        commands: vc_commands,
                        filters: vc_filters,
                    });
                }
            } else if chunk_magic == DRT1_MAGIC {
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
            } else if chunk_magic == RFT1_MAGIC && r.remaining() >= 16 {
                let _pcm_offset = r.read_u32()?;
                let _pcm_count = r.read_u32()?;
                let quality_u8 = r.read_u8()?;
                let mv = r.read_u8()?;
                let mc = r.read_u8()?;
                let _flags = r.read_u8()?;
                let end_magic = r.read_bytes(4)?;
                if end_magic == RFT1_END_MAGIC {
                    stage_quality = Some(stage_quality_from_u8(quality_u8));
                    mouse_visible = mv != 0;
                    mouse_cursor = mc;
                }
            } else {
                break;
            }
        }
    }

    Ok(Rfd2Frame {
        width,
        height,
        clear_color,
        frame_index,
        render_digest,
        audio_digest,
        freed_shapes,
        freed_bitmaps,
        dirty_shapes,
        dirty_bitmaps,
        dirty_vector_caches,
        dirty_bitmap_rects,
        commands,
        pcm_stereo_i16,
        stage_quality,
        mouse_visible,
        mouse_cursor,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_rfd2_preserves_rft1_trailer_pixel_snapping_and_extended_line_style() {
        let mut pkt = Vec::new();
        pkt.extend_from_slice(b"RFD2");
        pkt.extend_from_slice(&320u32.to_le_bytes()); // width
        pkt.extend_from_slice(&240u32.to_le_bytes()); // height
        pkt.extend_from_slice(&[10, 20, 30, 255]); // clear
        pkt.extend_from_slice(&7u32.to_le_bytes()); // frame_index
        pkt.extend_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes()); // render_digest
        pkt.extend_from_slice(&0x8877_6655_4433_2211u64.to_le_bytes()); // audio_digest
        pkt.extend_from_slice(&0u32.to_le_bytes()); // freed_shapes
        pkt.extend_from_slice(&0u32.to_le_bytes()); // freed_bitmaps

        // 1 dirty shape with 1 extended stroke path
        pkt.extend_from_slice(&1u32.to_le_bytes());
        pkt.extend_from_slice(&99u32.to_le_bytes()); // shape_id
        pkt.extend_from_slice(&1u32.to_le_bytes()); // path_count
        pkt.push(1); // kind = stroke
        pkt.extend_from_slice(&4.0f32.to_le_bytes()); // width
        // cap_wire: start=Butt(0), end=Square(2), ext bit 0x10 => 0 | (2<<2) | 0x10 = 0x18
        pkt.push(0x18);
        pkt.push(0); // join = Miter
        pkt.extend_from_slice(&3.0f32.to_le_bytes()); // miter_limit
        // closed_wire: is_closed=1, ext=1, allow_scale_x=0, allow_scale_y=1, hinted=1, allow_close=0
        // => 1 | 2 | 8 | 16 = 27
        pkt.push(27);
        pkt.push(0); // FillStyle::Color
        pkt.extend_from_slice(&[255, 0, 0, 255]);
        pkt.extend_from_slice(&2u32.to_le_bytes()); // 2 ops
        pkt.push(0);
        pkt.extend_from_slice(&0.0f32.to_le_bytes());
        pkt.extend_from_slice(&0.0f32.to_le_bytes());
        pkt.push(1);
        pkt.extend_from_slice(&10.0f32.to_le_bytes());
        pkt.extend_from_slice(&10.0f32.to_le_bytes());

        pkt.extend_from_slice(&0u32.to_le_bytes()); // dirty_bitmaps

        // Commands: 1 RenderBitmap with smoothing=true + PixelSnapping::Always(2) => flags = 1 | (2<<1) = 5
        let mut cmds = Vec::new();
        cmds.extend_from_slice(&1u32.to_le_bytes());
        cmds.push(1); // RenderBitmap
        cmds.extend_from_slice(&77u32.to_le_bytes()); // bitmap_id
        for f in [1.0f32, 0.0, 0.0, 1.0, 5.0, 6.0] {
            cmds.extend_from_slice(&f.to_le_bytes());
        }
        for f in [1.0f32, 1.0, 1.0, 1.0] {
            cmds.extend_from_slice(&f.to_le_bytes());
        }
        for a in [0i16, 0, 0, 0] {
            cmds.extend_from_slice(&a.to_le_bytes());
        }
        cmds.push(5); // smoothing=true | Always<<1
        for u in [0u32, 0, 16, 16] {
            cmds.extend_from_slice(&u.to_le_bytes());
        }
        pkt.extend_from_slice(&(cmds.len() as u32).to_le_bytes());
        pkt.extend_from_slice(&cmds);

        // PCM: 0 samples (silent omission)
        let pcm_offset = (pkt.len() + 4) as u32;
        pkt.extend_from_slice(&0u32.to_le_bytes());

        // RFT1 trailer: High quality (2), mouse_visible=false (0), mouse_cursor=Grab (3)
        pkt.extend_from_slice(b"RFT1");
        pkt.extend_from_slice(&pcm_offset.to_le_bytes());
        pkt.extend_from_slice(&0u32.to_le_bytes());
        pkt.push(2); // StageQuality::High
        pkt.push(0); // mouse_visible = false
        pkt.push(3); // mouse_cursor = Grab
        pkt.push(0); // flags
        pkt.extend_from_slice(b"1TFR");

        let frame = decode_rfd2_packet(&pkt, true).expect("decode_rfd2_packet must succeed");
        assert_eq!(frame.stage_quality, Some(StageQuality::High));
        assert!(!frame.mouse_visible);
        assert_eq!(frame.mouse_cursor, 3);
        assert_eq!(frame.dirty_shapes.len(), 1);
        match &frame.dirty_shapes[0].paths[0] {
            Rfd2DrawPath::Stroke {
                cap,
                end_cap,
                allow_scale_x,
                allow_scale_y,
                is_pixel_hinted,
                allow_close,
                ..
            } => {
                assert_eq!(*cap, 0);
                assert_eq!(*end_cap, 2);
                assert!(!*allow_scale_x);
                assert!(*allow_scale_y);
                assert!(*is_pixel_hinted);
                assert!(!*allow_close);
            }
            _ => panic!("expected Stroke path"),
        }
        match &frame.commands[0] {
            Rfd2Command::RenderBitmap {
                smoothing,
                pixel_snapping,
                ..
            } => {
                assert!(*smoothing);
                assert_eq!(*pixel_snapping, PixelSnapping::Always);
            }
            _ => panic!("expected RenderBitmap command"),
        }
    }
}
