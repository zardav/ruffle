//! Pure-Rust, zero-externref proxy backends for the isolated deterministic VM.
//!
//! No `web-sys` objects, DOM canvases, WebGL textures, or AudioContext closures
//! ever live inside WASM linear memory. Instead, all graphics/audio/storage
//! resources use deterministic numeric handles (`u32`) stored in ordered
//! `BTreeMap`s. After restoring a WASM linear-memory snapshot in another browser
//! or machine, calling [`ProxyRenderHandle::mark_all_resources_dirty`] causes
//! the very next rendered frame to seamlessly re-upload all live vector shapes
//! and RGBA bitmaps to the host canvas.

use crate::format::xxhash64;
use ruffle_core::backend::audio::{
    AudioBackend, AudioMixer, AudioMixerProxy, DecodeError, RegisterError, SoundHandle,
    SoundInstanceHandle, SoundStreamInfo, SoundTransform,
};
use ruffle_core::backend::storage::StorageBackend;
use ruffle_core::impl_audio_mixer_backend;
use ruffle_render::backend::{
    BitmapCacheEntry, Context3D, Context3DProfile, PixelBenderOutput, PixelBenderTarget,
    RenderBackend, ShapeHandle, ShapeHandleImpl, ViewportDimensions,
};
use ruffle_render::bitmap::{
    Bitmap, BitmapHandle, BitmapHandleImpl, BitmapSource, PixelRegion, RgbaBufRead, SyncHandle,
};
use ruffle_render::commands::{Command, CommandList, RenderBlendMode};
use ruffle_render::error::Error;
use ruffle_render::matrix::Matrix;
use ruffle_render::pixel_bender::{PixelBenderShader, PixelBenderShaderHandle};
use ruffle_render::pixel_bender_support::PixelBenderShaderArgument;
use ruffle_render::quality::StageQuality;
use ruffle_render::shape_utils::{DistilledShape, DrawCommand, DrawPath, FillRule};
use serde::{Deserialize, Serialize};
use std::any::Any;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex};
use swf::{Color, ColorTransform, FillStyle, LineCapStyle, LineJoinStyle};

pub const FRAME_PACKET_MAGIC: [u8; 4] = *b"RFDM";
pub const AUDIO_SAMPLE_RATE: u32 = 44_100;
pub const AUDIO_CHANNELS: u8 = 2;

#[derive(Clone, Debug)]
struct ProxyShapeHandle(u32);
impl ShapeHandleImpl for ProxyShapeHandle {}

#[derive(Clone, Debug)]
struct ProxyBitmapHandle(u32);
impl BitmapHandleImpl for ProxyBitmapHandle {}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProxyMatrix {
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub d: f32,
    pub tx: f32,
    pub ty: f32,
}

impl From<Matrix> for ProxyMatrix {
    fn from(m: Matrix) -> Self {
        Self {
            a: m.a,
            b: m.b,
            c: m.c,
            d: m.d,
            tx: m.tx.to_pixels() as f32,
            ty: m.ty.to_pixels() as f32,
        }
    }
}

impl From<swf::Matrix> for ProxyMatrix {
    fn from(m: swf::Matrix) -> Self {
        Self {
            a: m.a.to_f32(),
            b: m.b.to_f32(),
            c: m.c.to_f32(),
            d: m.d.to_f32(),
            tx: m.tx.to_pixels() as f32,
            ty: m.ty.to_pixels() as f32,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProxyColor {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl From<Color> for ProxyColor {
    fn from(c: Color) -> Self {
        Self {
            r: c.r,
            g: c.g,
            b: c.b,
            a: c.a,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProxyColorTransform {
    pub r_mul: f32,
    pub g_mul: f32,
    pub b_mul: f32,
    pub a_mul: f32,
    pub r_add: i16,
    pub g_add: i16,
    pub b_add: i16,
    pub a_add: i16,
}

impl From<ColorTransform> for ProxyColorTransform {
    fn from(ct: ColorTransform) -> Self {
        Self {
            r_mul: ct.r_multiply.to_f32(),
            g_mul: ct.g_multiply.to_f32(),
            b_mul: ct.b_multiply.to_f32(),
            a_mul: ct.a_multiply.to_f32(),
            r_add: ct.r_add,
            g_add: ct.g_add,
            b_add: ct.b_add,
            a_add: ct.a_add,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProxyGradientStop {
    pub ratio: f32,
    pub color: ProxyColor,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ProxyFillStyle {
    Color {
        color: ProxyColor,
    },
    LinearGradient {
        matrix: ProxyMatrix,
        stops: Vec<ProxyGradientStop>,
    },
    RadialGradient {
        matrix: ProxyMatrix,
        stops: Vec<ProxyGradientStop>,
        focal_point: f32,
    },
    Bitmap {
        bitmap_id: u32,
        matrix: ProxyMatrix,
        is_smoothed: bool,
        is_repeating: bool,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ProxyDrawOp {
    M { x: f32, y: f32 },
    L { x: f32, y: f32 },
    Q { cx: f32, cy: f32, x: f32, y: f32 },
    C { c1x: f32, c1y: f32, c2x: f32, c2y: f32, x: f32, y: f32 },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ProxyDrawPath {
    Fill {
        style: ProxyFillStyle,
        even_odd: bool,
        ops: Vec<ProxyDrawOp>,
    },
    Stroke {
        width: f32,
        cap: String,
        join: String,
        miter_limit: f32,
        style: ProxyFillStyle,
        is_closed: bool,
        ops: Vec<ProxyDrawOp>,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StoredShape {
    pub id: u32,
    pub paths: Vec<ProxyDrawPath>,
}

#[derive(Clone, Debug)]
pub struct StoredBitmap {
    pub id: u32,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum ProxyCommand {
    RenderShape {
        shape_id: u32,
        matrix: ProxyMatrix,
        color_transform: ProxyColorTransform,
    },
    RenderBitmap {
        bitmap_id: u32,
        matrix: ProxyMatrix,
        color_transform: ProxyColorTransform,
        smoothing: bool,
        region: [u32; 4],
    },
    DrawRect {
        color: ProxyColor,
        matrix: ProxyMatrix,
    },
    DrawLine {
        color: ProxyColor,
        matrix: ProxyMatrix,
    },
    DrawLineRect {
        color: ProxyColor,
        matrix: ProxyMatrix,
    },
    PushMask,
    ActivateMask,
    DeactivateMask,
    PopMask,
    Blend {
        mode: String,
        commands: Vec<ProxyCommand>,
    },
    RenderAlphaMask {
        maskee: Vec<ProxyCommand>,
        mask: Vec<ProxyCommand>,
    },
}

pub struct ProxyRenderState {
    dimensions: ViewportDimensions,
    next_shape_id: u32,
    next_bitmap_id: u32,
    shapes: BTreeMap<u32, StoredShape>,
    bitmaps: BTreeMap<u32, StoredBitmap>,
    dirty_shapes: BTreeSet<u32>,
    dirty_bitmaps: BTreeSet<u32>,
    last_clear: ProxyColor,
    last_commands: Vec<ProxyCommand>,
    last_render_digest: u64,
}

impl ProxyRenderState {
    fn new(dimensions: ViewportDimensions) -> Self {
        Self {
            dimensions,
            next_shape_id: 1,
            next_bitmap_id: 1,
            shapes: BTreeMap::new(),
            bitmaps: BTreeMap::new(),
            dirty_shapes: BTreeSet::new(),
            dirty_bitmaps: BTreeSet::new(),
            last_clear: ProxyColor {
                r: 255,
                g: 255,
                b: 255,
                a: 255,
            },
            last_commands: Vec::new(),
            last_render_digest: 0,
        }
    }
}

#[derive(Clone)]
pub struct ProxyRenderHandle {
    state: Arc<Mutex<ProxyRenderState>>,
}

impl ProxyRenderHandle {
    pub fn mark_all_resources_dirty(&self) {
        let mut st = self.state.lock().unwrap();
        let shape_ids: Vec<u32> = st.shapes.keys().copied().collect();
        let bitmap_ids: Vec<u32> = st.bitmaps.keys().copied().collect();
        for id in shape_ids {
            st.dirty_shapes.insert(id);
        }
        for id in bitmap_ids {
            st.dirty_bitmaps.insert(id);
        }
    }

    pub fn last_render_digest(&self) -> u64 {
        self.state.lock().unwrap().last_render_digest
    }

    pub fn resource_counts(&self) -> (usize, usize) {
        let st = self.state.lock().unwrap();
        (st.shapes.len(), st.bitmaps.len())
    }

    /// Packs the latest frame's dirty resources, command list, and optional PCM audio
    /// into a compact binary `RFDM` packet for the host canvas/audio bridge.
    pub fn encode_frame_packet(
        &self,
        frame_index: u32,
        pcm_interleaved: &[f32],
        audio_digest: u64,
    ) -> Vec<u8> {
        let mut st = self.state.lock().unwrap();

        let dirty_shape_ids: Vec<u32> = st.dirty_shapes.iter().copied().collect();
        st.dirty_shapes.clear();
        let dirty_shapes: Vec<&StoredShape> = dirty_shape_ids
            .iter()
            .filter_map(|id| st.shapes.get(id))
            .collect();
        let shapes_json = serde_json::to_vec(&dirty_shapes).unwrap_or_else(|_| b"[]".to_vec());

        let dirty_bitmap_ids: Vec<u32> = st.dirty_bitmaps.iter().copied().collect();
        st.dirty_bitmaps.clear();

        let commands_json =
            serde_json::to_vec(&st.last_commands).unwrap_or_else(|_| b"[]".to_vec());

        let mut out = Vec::with_capacity(
            64 + shapes_json.len() + commands_json.len() + pcm_interleaved.len() * 4,
        );
        out.extend_from_slice(&FRAME_PACKET_MAGIC);
        out.extend_from_slice(&st.dimensions.width.to_le_bytes());
        out.extend_from_slice(&st.dimensions.height.to_le_bytes());
        out.push(st.last_clear.r);
        out.push(st.last_clear.g);
        out.push(st.last_clear.b);
        out.push(st.last_clear.a);
        out.extend_from_slice(&frame_index.to_le_bytes());
        out.extend_from_slice(&st.last_render_digest.to_le_bytes());
        out.extend_from_slice(&audio_digest.to_le_bytes());

        // Dirty shapes (JSON bytes)
        out.extend_from_slice(&(shapes_json.len() as u32).to_le_bytes());
        out.extend_from_slice(&shapes_json);

        // Dirty bitmaps (raw RGBA)
        let dirty_bitmaps: Vec<&StoredBitmap> = dirty_bitmap_ids
            .iter()
            .filter_map(|id| st.bitmaps.get(id))
            .collect();
        out.extend_from_slice(&(dirty_bitmaps.len() as u32).to_le_bytes());
        for bmp in dirty_bitmaps {
            out.extend_from_slice(&bmp.id.to_le_bytes());
            out.extend_from_slice(&bmp.width.to_le_bytes());
            out.extend_from_slice(&bmp.height.to_le_bytes());
            out.extend_from_slice(&(bmp.rgba.len() as u32).to_le_bytes());
            out.extend_from_slice(&bmp.rgba);
        }

        // Commands (JSON bytes)
        out.extend_from_slice(&(commands_json.len() as u32).to_le_bytes());
        out.extend_from_slice(&commands_json);

        // PCM interleaved stereo f32 samples
        out.extend_from_slice(&(pcm_interleaved.len() as u32).to_le_bytes());
        for &sample in pcm_interleaved {
            out.extend_from_slice(&sample.to_le_bytes());
        }

        out
    }
}

pub struct ProxyRenderBackend {
    state: Arc<Mutex<ProxyRenderState>>,
}

impl ProxyRenderBackend {
    pub fn new(dimensions: ViewportDimensions) -> (Self, ProxyRenderHandle) {
        let state = Arc::new(Mutex::new(ProxyRenderState::new(dimensions)));
        let handle = ProxyRenderHandle {
            state: Arc::clone(&state),
        };
        (Self { state }, handle)
    }

    fn convert_fill_style(
        &mut self,
        style: &FillStyle,
        bitmap_source: &dyn BitmapSource,
    ) -> ProxyFillStyle {
        match style {
            FillStyle::Color(c) => ProxyFillStyle::Color {
                color: (*c).into(),
            },
            FillStyle::LinearGradient(g) => ProxyFillStyle::LinearGradient {
                matrix: g.matrix.into(),
                stops: g
                    .records
                    .iter()
                    .map(|r| ProxyGradientStop {
                        ratio: f32::from(r.ratio) / 255.0,
                        color: r.color.into(),
                    })
                    .collect(),
            },
            FillStyle::RadialGradient(g) => ProxyFillStyle::RadialGradient {
                matrix: g.matrix.into(),
                stops: g
                    .records
                    .iter()
                    .map(|r| ProxyGradientStop {
                        ratio: f32::from(r.ratio) / 255.0,
                        color: r.color.into(),
                    })
                    .collect(),
                focal_point: 0.0,
            },
            FillStyle::FocalGradient {
                gradient,
                focal_point,
            } => ProxyFillStyle::RadialGradient {
                matrix: gradient.matrix.into(),
                stops: gradient
                    .records
                    .iter()
                    .map(|r| ProxyGradientStop {
                        ratio: f32::from(r.ratio) / 255.0,
                        color: r.color.into(),
                    })
                    .collect(),
                focal_point: focal_point.to_f32(),
            },
            FillStyle::Bitmap {
                id,
                matrix,
                is_smoothed,
                is_repeating,
            } => {
                let bmp_id = bitmap_source
                    .bitmap_handle(*id, self)
                    .and_then(|h| extract_bitmap_id(&h))
                    .unwrap_or(0);
                ProxyFillStyle::Bitmap {
                    bitmap_id: bmp_id,
                    matrix: (*matrix).into(),
                    is_smoothed: *is_smoothed,
                    is_repeating: *is_repeating,
                }
            }
        }
    }
}

fn convert_draw_commands(cmds: &[DrawCommand]) -> Vec<ProxyDrawOp> {
    cmds.iter()
        .map(|cmd| match cmd {
            DrawCommand::MoveTo(pt) => ProxyDrawOp::M {
                x: pt.x.to_pixels() as f32,
                y: pt.y.to_pixels() as f32,
            },
            DrawCommand::LineTo(pt) => ProxyDrawOp::L {
                x: pt.x.to_pixels() as f32,
                y: pt.y.to_pixels() as f32,
            },
            DrawCommand::QuadraticCurveTo { control, anchor } => ProxyDrawOp::Q {
                cx: control.x.to_pixels() as f32,
                cy: control.y.to_pixels() as f32,
                x: anchor.x.to_pixels() as f32,
                y: anchor.y.to_pixels() as f32,
            },
            DrawCommand::CubicCurveTo {
                control_a,
                control_b,
                anchor,
            } => ProxyDrawOp::C {
                c1x: control_a.x.to_pixels() as f32,
                c1y: control_a.y.to_pixels() as f32,
                c2x: control_b.x.to_pixels() as f32,
                c2y: control_b.y.to_pixels() as f32,
                x: anchor.x.to_pixels() as f32,
                y: anchor.y.to_pixels() as f32,
            },
        })
        .collect()
}

fn extract_shape_id(handle: &ShapeHandle) -> Option<u32> {
    let any: &dyn Any = &*handle.0;
    any.downcast_ref::<ProxyShapeHandle>().map(|h| h.0)
}

fn extract_bitmap_id(handle: &BitmapHandle) -> Option<u32> {
    let any: &dyn Any = &*handle.0;
    any.downcast_ref::<ProxyBitmapHandle>().map(|h| h.0)
}

fn convert_command_list(list: &CommandList) -> Vec<ProxyCommand> {
    let mut out = Vec::with_capacity(list.commands.len());
    for cmd in &list.commands {
        match cmd {
            Command::RenderShape { shape, transform } => {
                if let Some(shape_id) = extract_shape_id(shape) {
                    out.push(ProxyCommand::RenderShape {
                        shape_id,
                        matrix: transform.matrix.into(),
                        color_transform: transform.color_transform.into(),
                    });
                }
            }
            Command::RenderBitmap {
                bitmap,
                transform,
                smoothing,
                region,
                ..
            } => {
                if let Some(bitmap_id) = extract_bitmap_id(bitmap) {
                    out.push(ProxyCommand::RenderBitmap {
                        bitmap_id,
                        matrix: transform.matrix.into(),
                        color_transform: transform.color_transform.into(),
                        smoothing: *smoothing,
                        region: [region.x_min, region.y_min, region.x_max, region.y_max],
                    });
                }
            }
            Command::RenderStage3D { bitmap, transform } => {
                if let Some(bitmap_id) = extract_bitmap_id(bitmap) {
                    out.push(ProxyCommand::RenderBitmap {
                        bitmap_id,
                        matrix: transform.matrix.into(),
                        color_transform: transform.color_transform.into(),
                        smoothing: false,
                        region: [0, 0, 0, 0],
                    });
                }
            }
            Command::DrawRect { color, matrix } => out.push(ProxyCommand::DrawRect {
                color: (*color).into(),
                matrix: (*matrix).into(),
            }),
            Command::DrawLine { color, matrix } => out.push(ProxyCommand::DrawLine {
                color: (*color).into(),
                matrix: (*matrix).into(),
            }),
            Command::DrawLineRect { color, matrix } => out.push(ProxyCommand::DrawLineRect {
                color: (*color).into(),
                matrix: (*matrix).into(),
            }),
            Command::PushMask => out.push(ProxyCommand::PushMask),
            Command::ActivateMask => out.push(ProxyCommand::ActivateMask),
            Command::DeactivateMask => out.push(ProxyCommand::DeactivateMask),
            Command::PopMask => out.push(ProxyCommand::PopMask),
            Command::Blend(inner, mode) => {
                let mode_str = match mode {
                    RenderBlendMode::Builtin(b) => format!("{b:?}"),
                    RenderBlendMode::Shader(_) => "Normal".to_string(),
                };
                out.push(ProxyCommand::Blend {
                    mode: mode_str,
                    commands: convert_command_list(inner),
                });
            }
            Command::RenderAlphaMask {
                maskee_commands,
                mask_commands,
            } => out.push(ProxyCommand::RenderAlphaMask {
                maskee: convert_command_list(maskee_commands),
                mask: convert_command_list(mask_commands),
            }),
        }
    }
    out
}

impl RenderBackend for ProxyRenderBackend {
    fn viewport_dimensions(&self) -> ViewportDimensions {
        self.state.lock().unwrap().dimensions
    }

    fn set_viewport_dimensions(&mut self, dimensions: ViewportDimensions) {
        self.state.lock().unwrap().dimensions = dimensions;
    }

    fn register_shape(
        &mut self,
        shape: DistilledShape,
        bitmap_source: &dyn BitmapSource,
    ) -> ShapeHandle {
        let mut paths = Vec::with_capacity(shape.paths.len());
        for path in &shape.paths {
            match path {
                DrawPath::Fill {
                    style,
                    commands,
                    winding_rule,
                } => {
                    let proxy_style = self.convert_fill_style(style, bitmap_source);
                    paths.push(ProxyDrawPath::Fill {
                        style: proxy_style,
                        even_odd: matches!(winding_rule, FillRule::EvenOdd),
                        ops: convert_draw_commands(commands),
                    });
                }
                DrawPath::Stroke {
                    style,
                    is_closed,
                    commands,
                } => {
                    let proxy_style = self.convert_fill_style(style.fill_style(), bitmap_source);
                    let cap = match style.start_cap() {
                        LineCapStyle::Round => "round",
                        LineCapStyle::None => "butt",
                        LineCapStyle::Square => "square",
                    }
                    .to_string();
                    let (join, miter_limit) = match style.join_style() {
                        LineJoinStyle::Round => ("round".to_string(), 3.0),
                        LineJoinStyle::Bevel => ("bevel".to_string(), 3.0),
                        LineJoinStyle::Miter(limit) => ("miter".to_string(), limit.to_f32()),
                    };
                    paths.push(ProxyDrawPath::Stroke {
                        width: style.width().to_pixels() as f32,
                        cap,
                        join,
                        miter_limit,
                        style: proxy_style,
                        is_closed: *is_closed,
                        ops: convert_draw_commands(commands),
                    });
                }
            }
        }

        let mut st = self.state.lock().unwrap();
        let id = st.next_shape_id;
        st.next_shape_id = st.next_shape_id.wrapping_add(1);
        st.shapes.insert(id, StoredShape { id, paths });
        st.dirty_shapes.insert(id);
        ShapeHandle(Arc::new(ProxyShapeHandle(id)))
    }

    fn render_offscreen(
        &mut self,
        _handle: BitmapHandle,
        _commands: CommandList,
        _quality: StageQuality,
        _bounds: PixelRegion,
    ) -> Option<Box<dyn SyncHandle>> {
        None
    }

    fn submit_frame(
        &mut self,
        clear: Color,
        commands: CommandList,
        _cache_entries: Vec<BitmapCacheEntry>,
    ) {
        let converted = convert_command_list(&commands);
        let clear_proxy: ProxyColor = clear.into();
        let mut digest_buf = Vec::with_capacity(64);
        digest_buf.extend_from_slice(&[clear_proxy.r, clear_proxy.g, clear_proxy.b, clear_proxy.a]);
        if let Ok(cmd_bytes) = serde_json::to_vec(&converted) {
            digest_buf.extend_from_slice(&cmd_bytes);
        }
        let digest = xxhash64(&digest_buf, 0x5246_5244);

        let mut st = self.state.lock().unwrap();
        st.last_clear = clear_proxy;
        st.last_commands = converted;
        st.last_render_digest = digest;
    }

    fn create_empty_texture(
        &mut self,
        width: NonZeroU32,
        height: NonZeroU32,
    ) -> Result<BitmapHandle, Error> {
        let w = width.get();
        let h = height.get();
        let rgba = vec![0u8; (w as usize) * (h as usize) * 4];
        let mut st = self.state.lock().unwrap();
        let id = st.next_bitmap_id;
        st.next_bitmap_id = st.next_bitmap_id.wrapping_add(1);
        st.bitmaps.insert(
            id,
            StoredBitmap {
                id,
                width: w,
                height: h,
                rgba,
            },
        );
        st.dirty_bitmaps.insert(id);
        Ok(BitmapHandle(Arc::new(ProxyBitmapHandle(id))))
    }

    fn register_bitmap(&mut self, bitmap: Bitmap<'_>) -> Result<BitmapHandle, Error> {
        let rgba_bmp = bitmap.to_rgba();
        let w = rgba_bmp.width();
        let h = rgba_bmp.height();
        let rgba = rgba_bmp.data().to_vec();
        let mut st = self.state.lock().unwrap();
        let id = st.next_bitmap_id;
        st.next_bitmap_id = st.next_bitmap_id.wrapping_add(1);
        st.bitmaps.insert(
            id,
            StoredBitmap {
                id,
                width: w,
                height: h,
                rgba,
            },
        );
        st.dirty_bitmaps.insert(id);
        Ok(BitmapHandle(Arc::new(ProxyBitmapHandle(id))))
    }

    fn update_texture(
        &mut self,
        handle: &BitmapHandle,
        bitmap: Bitmap<'_>,
        region: PixelRegion,
    ) -> Result<(), Error> {
        let Some(id) = extract_bitmap_id(handle) else {
            return Ok(());
        };
        let rgba_bmp = bitmap.to_rgba();
        let src_w = rgba_bmp.width() as usize;
        let src = rgba_bmp.data();

        let mut st = self.state.lock().unwrap();
        if let Some(dst) = st.bitmaps.get_mut(&id) {
            let dst_w = dst.width as usize;
            let dst_h = dst.height as usize;
            let y_min = (region.y_min as usize).min(dst_h);
            let y_max = (region.y_max as usize).min(dst_h);
            let x_min = (region.x_min as usize).min(dst_w);
            let x_max = (region.x_max as usize).min(dst_w);
            for y in y_min..y_max {
                if y >= rgba_bmp.height() as usize {
                    break;
                }
                let copy_px = (x_max - x_min).min(src_w.saturating_sub(x_min));
                let dst_off = (y * dst_w + x_min) * 4;
                let src_off = (y * src_w + x_min) * 4;
                let byte_len = copy_px * 4;
                if dst_off + byte_len <= dst.rgba.len() && src_off + byte_len <= src.len() {
                    dst.rgba[dst_off..dst_off + byte_len]
                        .copy_from_slice(&src[src_off..src_off + byte_len]);
                }
            }
            st.dirty_bitmaps.insert(id);
        }
        Ok(())
    }

    fn create_context3d(&mut self, _profile: Context3DProfile) -> Result<Box<dyn Context3D>, Error> {
        Err(Error::Unimplemented("createContext3D".into()))
    }

    fn debug_info(&self) -> Cow<'static, str> {
        Cow::Borrowed("Renderer: Deterministic Proxy")
    }

    fn name(&self) -> &'static str {
        "det-proxy"
    }

    fn set_quality(&mut self, _quality: StageQuality) {}

    fn compile_pixelbender_shader(
        &mut self,
        _shader: PixelBenderShader,
    ) -> Result<PixelBenderShaderHandle, Error> {
        Err(Error::Unimplemented("Pixel bender shader compilation".into()))
    }

    fn run_pixelbender_shader(
        &mut self,
        _handle: PixelBenderShaderHandle,
        _arguments: &[PixelBenderShaderArgument],
        _target: &PixelBenderTarget,
    ) -> Result<PixelBenderOutput, Error> {
        Err(Error::Unimplemented("Pixel bender shader".into()))
    }

    fn resolve_sync_handle(
        &mut self,
        _handle: Box<dyn SyncHandle>,
        _with_rgba: RgbaBufRead,
    ) -> Result<(), Error> {
        Err(Error::Unimplemented("Sync handle resolution".into()))
    }
}

/// Pure-Rust synchronous audio backend driven strictly by `step_frame(dt_ms)`.
/// Holds ZERO `AudioContext` or WebAudio handles inside WASM linear memory.
pub struct SyncAudioBackend {
    mixer: AudioMixer,
}

pub struct SyncAudioHandle {
    proxy: AudioMixerProxy,
    sample_frac: f64,
    scratch: Vec<f32>,
    last_audio_digest: u64,
}

impl SyncAudioBackend {
    pub fn new() -> (Self, SyncAudioHandle) {
        let mixer = AudioMixer::new(AUDIO_CHANNELS, AUDIO_SAMPLE_RATE);
        let proxy = mixer.proxy();
        let handle = SyncAudioHandle {
            proxy,
            sample_frac: 0.0,
            scratch: Vec::new(),
            last_audio_digest: 0,
        };
        (Self { mixer }, handle)
    }
}

impl AudioBackend for SyncAudioBackend {
    impl_audio_mixer_backend!(mixer);

    fn play(&mut self) {}
    fn pause(&mut self) {}
}

impl SyncAudioHandle {
    /// Advances the software audio mixer synchronously for exactly `dt_ms`.
    /// Always mixes so SoundChannel positions and completion events remain
    /// 100% deterministic even during headless fast-forward (`emit_pcm == false`).
    pub fn mix_frame(&mut self, dt_ms: f64, emit_pcm: bool) -> (&[f32], u64) {
        let exact_frames = (dt_ms / 1000.0) * f64::from(AUDIO_SAMPLE_RATE) + self.sample_frac;
        let frames = exact_frames.floor().max(0.0) as usize;
        self.sample_frac = exact_frames - (frames as f64);

        let sample_count = frames * usize::from(AUDIO_CHANNELS);
        self.scratch.clear();
        self.scratch.resize(sample_count, 0.0f32);
        if sample_count > 0 {
            self.proxy.mix(&mut self.scratch);
        }

        // Hash PCM output deterministically (quantized to i16 to avoid subnormal float noise)
        let mut qbuf = Vec::with_capacity(self.scratch.len() * 2);
        for &s in &self.scratch {
            let clamped = s.clamp(-1.0, 1.0);
            let q = (clamped * 32767.0).round() as i16;
            qbuf.extend_from_slice(&q.to_le_bytes());
        }
        self.last_audio_digest = xxhash64(&qbuf, self.last_audio_digest ^ 0x5246_4155);

        if emit_pcm {
            (&self.scratch, self.last_audio_digest)
        } else {
            (&[], self.last_audio_digest)
        }
    }

    pub fn last_audio_digest(&self) -> u64 {
        self.last_audio_digest
    }

    pub fn clear_output_buffer(&mut self) {
        self.scratch.clear();
    }
}

/// Ordered, deterministic in-memory storage backend for `.sol` SharedObjects.
#[derive(Clone)]
pub struct TrackedStorageHandle {
    map: Arc<Mutex<BTreeMap<String, Vec<u8>>>>,
}

impl TrackedStorageHandle {
    pub fn export_sols(&self) -> Vec<(String, Vec<u8>)> {
        self.map
            .lock()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    pub fn import_sols(&self, entries: &[(String, Vec<u8>)]) {
        let mut map = self.map.lock().unwrap();
        map.clear();
        for (k, v) in entries {
            map.insert(k.clone(), v.clone());
        }
    }
}

pub struct TrackedStorageBackend {
    map: Arc<Mutex<BTreeMap<String, Vec<u8>>>>,
}

impl TrackedStorageBackend {
    pub fn new(initial: &[(String, Vec<u8>)]) -> (Self, TrackedStorageHandle) {
        let mut map = BTreeMap::new();
        for (k, v) in initial {
            map.insert(k.clone(), v.clone());
        }
        let shared = Arc::new(Mutex::new(map));
        let handle = TrackedStorageHandle {
            map: Arc::clone(&shared),
        };
        (Self { map: shared }, handle)
    }
}

impl StorageBackend for TrackedStorageBackend {
    fn get(&self, name: &str) -> Option<Vec<u8>> {
        self.map.lock().unwrap().get(name).cloned()
    }

    fn put(&mut self, name: &str, value: &[u8]) -> bool {
        self.map
            .lock()
            .unwrap()
            .insert(name.to_string(), value.to_vec());
        true
    }

    fn remove_key(&mut self, name: &str) {
        self.map.lock().unwrap().remove(name);
    }
}
