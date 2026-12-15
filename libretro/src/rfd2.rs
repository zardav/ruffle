//! Binary `RFD2` frame packet decoder produced by `ruffle_det_vm`.
//!
//! Decodes freed resource IDs, dirty vector shapes, dirty RGBA bitmaps,
//! binary draw command lists, clear color, frame digests, and stereo PCM audio
//! directly into host structures ready for `ruffle_render_wgpu::WgpuRenderBackend`
//! and Libretro's `retro_audio_sample_batch_t`.

use ruffle_render::matrix::Matrix;
use ruffle_render::transform::Transform;
use swf::{BlendMode, Color, ColorTransform, Fixed8, Twips};

const RFD2_MAGIC: [u8; 4] = *b"RFD2";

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
        join: u8,
        miter_limit: f32,
        is_closed: bool,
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
    pub commands: Vec<Rfd2Command>,
    /// Interleaved stereo `i16` PCM at 44,100 Hz ready for `retro_audio_sample_batch_t`.
    pub pcm_stereo_i16: Vec<i16>,
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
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
                    let smoothing = self.read_u8()? != 0;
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
                    let cap = r.read_u8()?;
                    let join = r.read_u8()?;
                    let miter_limit = r.read_f32()?;
                    let is_closed = r.read_u8()? != 0;
                    let style = r.read_fill_style()?;
                    let ops = r.read_ops()?;
                    if decode_video {
                        paths.push(Rfd2DrawPath::Stroke {
                            width,
                            cap,
                            join,
                            miter_limit,
                            is_closed,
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
        commands,
        pcm_stereo_i16,
    })
}
