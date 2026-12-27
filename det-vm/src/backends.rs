//! Zero-externref proxy backends for isolated deterministic WASM execution:
//! - [`ProxyRenderBackend`]: leak-free shape/bitmap registries with `Drop` eviction,
//!   deterministic pure-Rust CPU `render_offscreen` + `resolve_sync_handle`, and compact
//!   binary `RFD2` frame packets (zero per-frame `serde_json`).
//! - [`SyncAudioBackend`]: pure-Rust software `AudioMixer` stepped strictly by `dt_ms`.
//! - [`TrackedStorageBackend`]: ordered `BTreeMap` `.sol` SharedObject store.
//! - [`VirtualNavigatorBackend`]: deterministic in-memory virtual asset bundle + pure-Rust
//!   synchronous task queue (zero `wasm_bindgen_futures` / JS Promise externrefs).

use crate::format::xxhash64;
use async_channel::{Receiver, Sender};
use encoding_rs::Encoding;
use indexmap::IndexMap;
use ruffle_core::backend::audio::{
    AudioBackend, AudioMixer, AudioMixerProxy, DecodeError, RegisterError, SoundHandle,
    SoundInstanceHandle, SoundStreamInfo, SoundTransform,
};
use ruffle_core::backend::navigator::{
    ErrorResponse, NavigationMethod, NavigatorBackend, OwnedFuture, Request, SuccessResponse,
    async_return, create_specific_fetch_error,
};
use ruffle_core::backend::log::LogBackend;
use ruffle_core::backend::storage::StorageBackend;
use ruffle_core::backend::ui::{
    DialogResultFuture, FileFilter, FontDefinition, FullscreenError, LanguageIdentifier,
    MouseCursor, MultiDialogResultFuture, NullUiBackend, UiBackend,
};
use ruffle_core::font::FontQuery;
use ruffle_core::external::FsCommandProvider;
use ruffle_core::impl_audio_mixer_backend;
use ruffle_core::loader::Error as LoaderError;
use ruffle_core::socket::{ConnectionState, SocketAction, SocketHandle};
use ruffle_render::backend::{
    BitmapCacheEntry, Context3D, Context3DProfile, PixelBenderOutput, PixelBenderTarget,
    RenderBackend, ShapeHandle, ShapeHandleImpl, ViewportDimensions,
};
use ruffle_render::bitmap::{
    Bitmap, BitmapHandle, BitmapHandleImpl, BitmapSource, PixelRegion, PixelSnapping, RgbaBufRead,
    SyncHandle,
};
use ruffle_render::commands::{Command, CommandList, RenderBlendMode};
use ruffle_render::error::Error;
use ruffle_render::filters::Filter;
use ruffle_render::matrix::Matrix;
use ruffle_render::pixel_bender::{PixelBenderShader, PixelBenderShaderHandle, PixelBenderShaderImpl};
use ruffle_render::pixel_bender_support::PixelBenderShaderArgument;
use ruffle_render::quality::StageQuality;
use ruffle_render::shape_utils::{DistilledShape, DrawCommand, DrawPath, FillRule};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::any::Any;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::future::Future;
use std::num::NonZeroU32;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};
use std::time::Duration;
use swf::{BlendMode, Color, ColorTransform, FillStyle, GradientInterpolation, GradientSpread, LineCapStyle, LineJoinStyle};
use url::{ParseError, Url};

/// Binary frame packet v2 magic (`RFD2`): zero-JSON shapes, bitmaps, freed IDs, commands, PCM.
pub const FRAME_PACKET_MAGIC: [u8; 4] = *b"RFD2";
pub const AUDIO_SAMPLE_RATE: u32 = 44_100;
pub const AUDIO_CHANNELS: u8 = 2;

#[derive(Debug)]
struct ProxyShapeHandle {
    id: u32,
    state: Weak<Mutex<ProxyRenderState>>,
}
impl ShapeHandleImpl for ProxyShapeHandle {}

impl Drop for ProxyShapeHandle {
    fn drop(&mut self) {
        let removed_shape = if let Some(state) = self.state.upgrade()
            && let Ok(mut st) = state.lock()
        {
            st.dirty_shapes.remove(&self.id);
            st.freed_shapes.insert(self.id);
            let removed = st.shapes.remove(&self.id);
            if let Some(ref s) = removed
                && let Some(entries) = st.shape_intern.get_mut(&s.content_hash)
            {
                entries.retain(|w| w.strong_count() > 0);
                if entries.is_empty() {
                    st.shape_intern.remove(&s.content_hash);
                }
            }
            removed
        } else {
            None
        };
        // Drop any retained BitmapHandles AFTER unlocking ProxyRenderState so
        // ProxyBitmapHandle::drop never re-entrantly deadlocks on the state mutex.
        drop(removed_shape);
    }
}

#[derive(Debug)]
struct ProxyBitmapHandle {
    id: u32,
    state: Weak<Mutex<ProxyRenderState>>,
}
impl BitmapHandleImpl for ProxyBitmapHandle {}

impl Drop for ProxyBitmapHandle {
    fn drop(&mut self) {
        if let Some(state) = self.state.upgrade()
            && let Ok(mut st) = state.lock()
        {
            st.live_bitmap_handles.remove(&self.id);
            st.bitmaps.remove(&self.id);
            st.dirty_bitmaps.remove(&self.id);
            st.dirty_bitmap_rects.remove(&self.id);
            st.uploaded_bitmaps.remove(&self.id);
            st.vector_caches.remove(&self.id);
            st.dirty_vector_caches.remove(&self.id);
            st.deferred_cache_sources.remove(&self.id);
            st.freed_bitmaps.insert(self.id);
        }
    }
}

#[derive(Debug)]
struct ProxySyncHandle {
    rgba: Vec<u8>,
    stride_bytes: u32,
}
impl SyncHandle for ProxySyncHandle {}

#[derive(Debug)]
struct ProxyPixelBenderShader(PixelBenderShader);
impl PixelBenderShaderImpl for ProxyPixelBenderShader {
    fn parsed_shader(&self) -> &PixelBenderShader {
        &self.0
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ProxyMatrix {
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub d: f32,
    pub tx: f32,
    pub ty: f32,
}

impl ProxyMatrix {
    #[inline]
    fn identity() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            tx: 0.0,
            ty: 0.0,
        }
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            a: self.a * rhs.a + self.c * rhs.b,
            b: self.b * rhs.a + self.d * rhs.b,
            c: self.a * rhs.c + self.c * rhs.d,
            d: self.b * rhs.c + self.d * rhs.d,
            tx: self.a * rhs.tx + self.c * rhs.ty + self.tx,
            ty: self.b * rhs.tx + self.d * rhs.ty + self.ty,
        }
    }

    #[inline]
    fn apply(self, x: f32, y: f32) -> (f32, f32) {
        (self.a * x + self.c * y + self.tx, self.b * x + self.d * y + self.ty)
    }

    #[inline]
    fn invert(self) -> Option<Self> {
        let det = self.a * self.d - self.b * self.c;
        if !det.is_finite() || det.abs() < 1e-12 {
            return None;
        }
        let inv = 1.0 / det;
        Some(Self {
            a: self.d * inv,
            b: -self.b * inv,
            c: -self.c * inv,
            d: self.a * inv,
            tx: (self.c * self.ty - self.d * self.tx) * inv,
            ty: (self.b * self.tx - self.a * self.ty) * inv,
        })
    }

    fn write_binary(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.a.to_le_bytes());
        out.extend_from_slice(&self.b.to_le_bytes());
        out.extend_from_slice(&self.c.to_le_bytes());
        out.extend_from_slice(&self.d.to_le_bytes());
        out.extend_from_slice(&self.tx.to_le_bytes());
        out.extend_from_slice(&self.ty.to_le_bytes());
    }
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

impl ProxyMatrix {
    /// Converts an SWF `FillStyle::Bitmap` matrix (which maps bitmap pixels to twips,
    /// so 1:1 scale has `a = 20.0, d = 20.0`) into pixel-to-pixel space (`a / 20.0 .. d / 20.0`,
    /// `tx / 20.0, ty / 20.0`), matching upstream `render/canvas/src/lib.rs`.
    #[inline]
    fn from_swf_bitmap_matrix(m: swf::Matrix) -> Self {
        Self {
            a: m.a.to_f32() / 20.0,
            b: m.b.to_f32() / 20.0,
            c: m.c.to_f32() / 20.0,
            d: m.d.to_f32() / 20.0,
            tx: m.tx.to_pixels() as f32,
            ty: m.ty.to_pixels() as f32,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProxyColor {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl ProxyColor {
    #[inline]
    fn write_binary(self, out: &mut Vec<u8>) {
        out.push(self.r);
        out.push(self.g);
        out.push(self.b);
        out.push(self.a);
    }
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

#[derive(Clone, Copy, Debug)]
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

impl ProxyColorTransform {
    #[inline]
    fn identity() -> Self {
        Self {
            r_mul: 1.0,
            g_mul: 1.0,
            b_mul: 1.0,
            a_mul: 1.0,
            r_add: 0,
            g_add: 0,
            b_add: 0,
            a_add: 0,
        }
    }

    #[inline]
    fn apply_rgba(self, c: ProxyColor) -> ProxyColor {
        let r = (f32::from(c.r) * self.r_mul + f32::from(self.r_add))
            .clamp(0.0, 255.0)
            .round() as u8;
        let g = (f32::from(c.g) * self.g_mul + f32::from(self.g_add))
            .clamp(0.0, 255.0)
            .round() as u8;
        let b = (f32::from(c.b) * self.b_mul + f32::from(self.b_add))
            .clamp(0.0, 255.0)
            .round() as u8;
        let a = (f32::from(c.a) * self.a_mul + f32::from(self.a_add))
            .clamp(0.0, 255.0)
            .round() as u8;
        ProxyColor { r, g, b, a }
    }

    /// Applies this ColorTransform to a **premultiplied** RGBA pixel (`ruffle_render::bitmap::BitmapFormat::Rgba`),
    /// returning a valid premultiplied RGBA pixel (`rgb <= a`).
    #[inline]
    fn apply_premul_rgba(self, c: ProxyColor) -> ProxyColor {
        if (self.r_mul - 1.0).abs() < 1e-6
            && (self.g_mul - 1.0).abs() < 1e-6
            && (self.b_mul - 1.0).abs() < 1e-6
            && (self.a_mul - 1.0).abs() < 1e-6
            && self.r_add == 0
            && self.g_add == 0
            && self.b_add == 0
            && self.a_add == 0
        {
            return c;
        }
        if c.a == 0 {
            let a = f32::from(self.a_add).clamp(0.0, 255.0);
            if a <= 0.0 {
                return ProxyColor {
                    r: 0,
                    g: 0,
                    b: 0,
                    a: 0,
                };
            }
            let a_f = a / 255.0;
            return ProxyColor {
                r: (f32::from(self.r_add).clamp(0.0, 255.0) * a_f).round() as u8,
                g: (f32::from(self.g_add).clamp(0.0, 255.0) * a_f).round() as u8,
                b: (f32::from(self.b_add).clamp(0.0, 255.0) * a_f).round() as u8,
                a: a.round() as u8,
            };
        }
        let inv_a = if c.a == 255 {
            1.0
        } else {
            255.0 / f32::from(c.a)
        };
        let sr = (f32::from(c.r) * inv_a).min(255.0);
        let sg = (f32::from(c.g) * inv_a).min(255.0);
        let sb = (f32::from(c.b) * inv_a).min(255.0);

        let nr = (sr * self.r_mul + f32::from(self.r_add)).clamp(0.0, 255.0);
        let ng = (sg * self.g_mul + f32::from(self.g_add)).clamp(0.0, 255.0);
        let nb = (sb * self.b_mul + f32::from(self.b_add)).clamp(0.0, 255.0);
        let na = (f32::from(c.a) * self.a_mul + f32::from(self.a_add)).clamp(0.0, 255.0);
        let na_f = na / 255.0;

        ProxyColor {
            r: (nr * na_f).round() as u8,
            g: (ng * na_f).round() as u8,
            b: (nb * na_f).round() as u8,
            a: na.round() as u8,
        }
    }

    fn write_binary(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.r_mul.to_le_bytes());
        out.extend_from_slice(&self.g_mul.to_le_bytes());
        out.extend_from_slice(&self.b_mul.to_le_bytes());
        out.extend_from_slice(&self.a_mul.to_le_bytes());
        out.extend_from_slice(&self.r_add.to_le_bytes());
        out.extend_from_slice(&self.g_add.to_le_bytes());
        out.extend_from_slice(&self.b_add.to_le_bytes());
        out.extend_from_slice(&self.a_add.to_le_bytes());
    }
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

#[derive(Clone, Copy, Debug)]
pub struct ProxyGradientStop {
    pub ratio: f32,
    pub color: ProxyColor,
}

#[derive(Clone, Debug)]
pub enum ProxyFillStyle {
    Color {
        color: ProxyColor,
    },
    LinearGradient {
        matrix: ProxyMatrix,
        stops: Vec<ProxyGradientStop>,
        spread: u8,
        interpolation: u8,
    },
    RadialGradient {
        matrix: ProxyMatrix,
        stops: Vec<ProxyGradientStop>,
        focal_point: f32,
        spread: u8,
        interpolation: u8,
    },
    Bitmap {
        bitmap_id: u32,
        matrix: ProxyMatrix,
        is_smoothed: bool,
        is_repeating: bool,
    },
}

impl ProxyFillStyle {
    fn write_binary(&self, out: &mut Vec<u8>) {
        match self {
            Self::Color { color } => {
                out.push(0);
                color.write_binary(out);
            }
            Self::LinearGradient {
                matrix,
                stops,
                spread,
                interpolation,
            } => {
                out.push(1);
                matrix.write_binary(out);
                let flags = (*spread & 0x03) | ((*interpolation & 0x03) << 2);
                out.push(flags);
                let count = stops.len().min(u16::MAX as usize) as u16;
                out.extend_from_slice(&count.to_le_bytes());
                for stop in &stops[..count as usize] {
                    out.extend_from_slice(&stop.ratio.to_le_bytes());
                    stop.color.write_binary(out);
                }
            }
            Self::RadialGradient {
                matrix,
                stops,
                focal_point,
                spread,
                interpolation,
            } => {
                out.push(2);
                matrix.write_binary(out);
                out.extend_from_slice(&focal_point.to_le_bytes());
                let flags = (*spread & 0x03) | ((*interpolation & 0x03) << 2);
                out.push(flags);
                let count = stops.len().min(u16::MAX as usize) as u16;
                out.extend_from_slice(&count.to_le_bytes());
                for stop in &stops[..count as usize] {
                    out.extend_from_slice(&stop.ratio.to_le_bytes());
                    stop.color.write_binary(out);
                }
            }
            Self::Bitmap {
                bitmap_id,
                matrix,
                is_smoothed,
                is_repeating,
            } => {
                out.push(3);
                out.extend_from_slice(&bitmap_id.to_le_bytes());
                matrix.write_binary(out);
                let flags = u8::from(*is_smoothed) | (u8::from(*is_repeating) << 1);
                out.push(flags);
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum ProxyDrawOp {
    M { x: f32, y: f32 },
    L { x: f32, y: f32 },
    Q { cx: f32, cy: f32, x: f32, y: f32 },
    C {
        c1x: f32,
        c1y: f32,
        c2x: f32,
        c2y: f32,
        x: f32,
        y: f32,
    },
}

impl ProxyDrawOp {
    fn write_binary(self, out: &mut Vec<u8>) {
        match self {
            Self::M { x, y } => {
                out.push(0);
                out.extend_from_slice(&x.to_le_bytes());
                out.extend_from_slice(&y.to_le_bytes());
            }
            Self::L { x, y } => {
                out.push(1);
                out.extend_from_slice(&x.to_le_bytes());
                out.extend_from_slice(&y.to_le_bytes());
            }
            Self::Q { cx, cy, x, y } => {
                out.push(2);
                out.extend_from_slice(&cx.to_le_bytes());
                out.extend_from_slice(&cy.to_le_bytes());
                out.extend_from_slice(&x.to_le_bytes());
                out.extend_from_slice(&y.to_le_bytes());
            }
            Self::C {
                c1x,
                c1y,
                c2x,
                c2y,
                x,
                y,
            } => {
                out.push(3);
                out.extend_from_slice(&c1x.to_le_bytes());
                out.extend_from_slice(&c1y.to_le_bytes());
                out.extend_from_slice(&c2x.to_le_bytes());
                out.extend_from_slice(&c2y.to_le_bytes());
                out.extend_from_slice(&x.to_le_bytes());
                out.extend_from_slice(&y.to_le_bytes());
            }
        }
    }
}

#[derive(Clone, Debug)]
pub enum ProxyDrawPath {
    Fill {
        style: ProxyFillStyle,
        even_odd: bool,
        ops: Vec<ProxyDrawOp>,
    },
    Stroke {
        width: f32,
        cap: u8,      // start cap: 0 = butt, 1 = round, 2 = square
        end_cap: u8,  // end cap: 0 = butt, 1 = round, 2 = square
        join: u8,     // 0 = miter, 1 = round, 2 = bevel
        miter_limit: f32,
        style: ProxyFillStyle,
        is_closed: bool,
        allow_scale_x: bool,
        allow_scale_y: bool,
        is_pixel_hinted: bool,
        allow_close: bool,
        ops: Vec<ProxyDrawOp>,
    },
}

impl ProxyDrawPath {
    fn write_binary(&self, out: &mut Vec<u8>) {
        match self {
            Self::Fill {
                style,
                even_odd,
                ops,
            } => {
                out.push(0);
                out.push(u8::from(*even_odd));
                style.write_binary(out);
                out.extend_from_slice(&(ops.len() as u32).to_le_bytes());
                for &op in ops {
                    op.write_binary(out);
                }
            }
            Self::Stroke {
                width,
                cap,
                end_cap,
                join,
                miter_limit,
                style,
                is_closed,
                allow_scale_x,
                allow_scale_y,
                is_pixel_hinted,
                allow_close,
                ops,
            } => {
                out.push(1);
                out.extend_from_slice(&width.to_le_bytes());
                // Pack start_cap (bits 0..2), end_cap (bits 2..4), explicit flag (bit 4 = 0x10).
                let cap_wire = (*cap & 0x03) | ((*end_cap & 0x03) << 2) | 0x10;
                out.push(cap_wire);
                out.push(*join);
                out.extend_from_slice(&miter_limit.to_le_bytes());
                // Pack is_closed (bit 0), extended flags marker (bit 1), allow_scale_x (bit 2),
                // allow_scale_y (bit 3), is_pixel_hinted (bit 4), allow_close (bit 5).
                let closed_wire = u8::from(*is_closed)
                    | 0x02
                    | (u8::from(*allow_scale_x) << 2)
                    | (u8::from(*allow_scale_y) << 3)
                    | (u8::from(*is_pixel_hinted) << 4)
                    | (u8::from(*allow_close) << 5);
                out.push(closed_wire);
                style.write_binary(out);
                out.extend_from_slice(&(ops.len() as u32).to_le_bytes());
                for &op in ops {
                    op.write_binary(out);
                }
            }
        }
    }
}

fn encode_shape_paths(paths: &[ProxyDrawPath]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(4 + paths.len() * 32);
    buf.extend_from_slice(&(paths.len() as u32).to_le_bytes());
    for path in paths {
        path.write_binary(&mut buf);
    }
    buf
}

#[derive(Clone, Debug)]
pub struct StoredShape {
    pub id: u32,
    pub paths: Vec<ProxyDrawPath>,
    /// Retained `Arc<ProxyBitmapHandle>`s referenced by FillStyle::Bitmap paths so bitmaps
    /// used solely inside vector shapes (e.g. `Graphics.beginBitmapFill`) are never freed
    /// while the shape is still alive, while keeping `ProxyRenderState: Send`.
    #[allow(dead_code)]
    retained_bitmaps: Vec<Arc<ProxyBitmapHandle>>,
    pub content_hash: u64,
    pub encoded_paths: Vec<u8>,
}

impl StoredShape {
    fn write_binary(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.id.to_le_bytes());
        if !self.encoded_paths.is_empty() {
            out.extend_from_slice(&self.encoded_paths);
        } else {
            out.extend_from_slice(&(self.paths.len() as u32).to_le_bytes());
            for path in &self.paths {
                path.write_binary(out);
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct StoredBitmap {
    pub id: u32,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[derive(Clone, Debug)]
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
        pixel_snapping: u8, // 0 = Never, 1 = Auto, 2 = Always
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
        mode: u8,
        commands: Vec<ProxyCommand>,
    },
    RenderAlphaMask {
        maskee: Vec<ProxyCommand>,
        mask: Vec<ProxyCommand>,
    },
}

/// Encodes a `CommandList` directly into the `RFD2` binary command stream without
/// allocating intermediate `Vec<ProxyCommand>` buffers on every live rendered frame.
fn encode_command_list_binary(list: &CommandList, out: &mut Vec<u8>) {
    let count_pos = out.len();
    out.extend_from_slice(&0u32.to_le_bytes());
    let mut emitted = 0u32;
    for cmd in &list.commands {
        match cmd {
            Command::RenderShape { shape, transform } => {
                if let Some(shape_id) = extract_shape_id(shape) {
                    emitted += 1;
                    out.push(0);
                    out.extend_from_slice(&shape_id.to_le_bytes());
                    ProxyMatrix::from(transform.matrix).write_binary(out);
                    ProxyColorTransform::from(transform.color_transform).write_binary(out);
                }
            }
            Command::RenderBitmap {
                bitmap,
                transform,
                smoothing,
                pixel_snapping,
                region,
            } => {
                if let Some(bitmap_id) = extract_bitmap_id(bitmap) {
                    emitted += 1;
                    out.push(1);
                    out.extend_from_slice(&bitmap_id.to_le_bytes());
                    ProxyMatrix::from(transform.matrix).write_binary(out);
                    ProxyColorTransform::from(transform.color_transform).write_binary(out);
                    let snap_u8 = match pixel_snapping {
                        PixelSnapping::Never => 0u8,
                        PixelSnapping::Auto => 1u8,
                        PixelSnapping::Always => 2u8,
                    };
                    out.push(u8::from(*smoothing) | (snap_u8 << 1));
                    out.extend_from_slice(&region.x_min.to_le_bytes());
                    out.extend_from_slice(&region.y_min.to_le_bytes());
                    out.extend_from_slice(&region.x_max.to_le_bytes());
                    out.extend_from_slice(&region.y_max.to_le_bytes());
                }
            }
            Command::RenderStage3D { bitmap, transform } => {
                if let Some(bitmap_id) = extract_bitmap_id(bitmap) {
                    emitted += 1;
                    out.push(1);
                    out.extend_from_slice(&bitmap_id.to_le_bytes());
                    ProxyMatrix::from(transform.matrix).write_binary(out);
                    ProxyColorTransform::from(transform.color_transform).write_binary(out);
                    out.push(0u8);
                    out.extend_from_slice(&[0u8; 16]);
                }
            }
            Command::DrawRect { color, matrix } => {
                emitted += 1;
                out.push(2);
                ProxyColor::from(*color).write_binary(out);
                ProxyMatrix::from(*matrix).write_binary(out);
            }
            Command::DrawLine { color, matrix } => {
                emitted += 1;
                out.push(3);
                ProxyColor::from(*color).write_binary(out);
                ProxyMatrix::from(*matrix).write_binary(out);
            }
            Command::DrawLineRect { color, matrix } => {
                emitted += 1;
                out.push(4);
                ProxyColor::from(*color).write_binary(out);
                ProxyMatrix::from(*matrix).write_binary(out);
            }
            Command::PushMask => {
                emitted += 1;
                out.push(5);
            }
            Command::ActivateMask => {
                emitted += 1;
                out.push(6);
            }
            Command::DeactivateMask => {
                emitted += 1;
                out.push(7);
            }
            Command::PopMask => {
                emitted += 1;
                out.push(8);
            }
            Command::Blend(inner, mode) => {
                emitted += 1;
                let mode_u8 = match mode {
                    RenderBlendMode::Builtin(b) => *b as u8,
                    RenderBlendMode::Shader(_) => BlendMode::Normal as u8,
                };
                out.push(9);
                out.push(mode_u8);
                encode_command_list_binary(inner, out);
            }
            Command::RenderAlphaMask {
                maskee_commands,
                mask_commands,
            } => {
                emitted += 1;
                out.push(10);
                encode_command_list_binary(maskee_commands, out);
                encode_command_list_binary(mask_commands, out);
            }
        }
    }
    out[count_pos..count_pos + 4].copy_from_slice(&emitted.to_le_bytes());
}

/// Optional trailing extension chunk magic (`CCH1`) appended after PCM in `RFD2` packets
/// carrying lossless vector commands and Flash 8 filter parameters for `cacheAsBitmap` entries
/// so HiDPI hosts can rasterize cached/filtered MovieClips at native display resolution while
/// remaining 100% backwards-compatible with decoders that stop after PCM.
pub const VECTOR_CACHE_CHUNK_MAGIC: [u8; 4] = *b"CCH1";

/// Optional trailing extension chunk magic (`DRT1`) appended after `CCH1` (or PCM) in `RFD2`
/// packets carrying partial dirty-rectangle RGBA sub-updates for already-uploaded `BitmapData`
/// textures (`[count: u32][id, x, y, w, h, rgba_len: u32, rgba_bytes]...`).
pub const DIRTY_RECT_CHUNK_MAGIC: [u8; 4] = *b"DRT1";

/// Optional fixed-size 20-byte trailing footer (`RFT1`...`1TFR`) appended at the very end
/// of every `RFD2` packet carrying O(1) PCM slice coordinates, `StageQuality`, and UI
/// cursor/visibility state (`[b"RFT1", pcm_offset: u32, pcm_count: u32, stage_quality: u8,
/// mouse_visible: u8, mouse_cursor: u8, flags: u8, b"1TFR"]`).
pub const FRAME_TRAILER_MAGIC: [u8; 4] = *b"RFT1";
pub const FRAME_TRAILER_END_MAGIC: [u8; 4] = *b"1TFR";

#[inline]
fn stage_quality_to_u8(quality: StageQuality) -> u8 {
    match quality {
        StageQuality::Low => 0,
        StageQuality::Medium => 1,
        StageQuality::High => 2,
        StageQuality::Best => 3,
        StageQuality::High8x8 => 4,
        StageQuality::High8x8Linear => 5,
        StageQuality::High16x16 => 6,
        StageQuality::High16x16Linear => 7,
    }
}

struct StoredVectorCache {
    id: u32,
    seq: u64,
    width: u32,
    height: u32,
    clear: ProxyColor,
    commands_bin: Vec<u8>,
    filters_bin: Vec<u8>,
}

#[derive(Clone)]
struct DeferredDisplacementMap {
    map_bitmap_id: u32,
    map_point: (i32, i32),
    component_x: u32,
    component_y: u32,
    scale_x: f32,
    scale_y: f32,
    viewscale_x: f32,
    viewscale_y: f32,
    mode: ruffle_render::filters::DisplacementMapFilterMode,
    color: Color,
}

/// Lightweight handle-free cache recipe retained for lazy on-demand CPU rasterization
/// (only materialized when `render_offscreen`, `apply_filter`, `run_pixelbender_shader`,
/// or `render_frame_rgba` actually reads CPU RGBA pixels).
enum DeferredFilter {
    Blur(swf::BlurFilter),
    Glow(swf::GlowFilter),
    DropShadow(swf::DropShadowFilter),
    ColorMatrix(swf::ColorMatrixFilter),
    Bevel(swf::BevelFilter),
    DisplacementMap(DeferredDisplacementMap),
}

struct DeferredCacheSource {
    clear: ProxyColor,
    commands: Vec<ProxyCommand>,
    filters: Vec<DeferredFilter>,
}

fn clone_filters_without_handles(filters: &[Filter]) -> Vec<DeferredFilter> {
    filters
        .iter()
        .filter_map(|f| match f {
            Filter::BlurFilter(b) => Some(DeferredFilter::Blur(b.clone())),
            Filter::GlowFilter(g) => Some(DeferredFilter::Glow(g.clone())),
            Filter::DropShadowFilter(d) => Some(DeferredFilter::DropShadow(d.clone())),
            Filter::ColorMatrixFilter(cm) => Some(DeferredFilter::ColorMatrix(cm.clone())),
            Filter::BevelFilter(bv) => Some(DeferredFilter::Bevel(bv.clone())),
            Filter::DisplacementMapFilter(dm) => {
                let map_bitmap_id = dm
                    .map_bitmap
                    .as_ref()
                    .and_then(extract_bitmap_id)
                    .unwrap_or(0);
                Some(DeferredFilter::DisplacementMap(DeferredDisplacementMap {
                    map_bitmap_id,
                    map_point: dm.map_point,
                    component_x: dm.component_x,
                    component_y: dm.component_y,
                    scale_x: dm.scale_x,
                    scale_y: dm.scale_y,
                    viewscale_x: dm.viewscale_x,
                    viewscale_y: dm.viewscale_y,
                    mode: dm.mode,
                    color: dm.color,
                }))
            }
            _ => None,
        })
        .collect()
}

fn collect_command_bitmap_ids(
    commands: &[ProxyCommand],
    shapes: &BTreeMap<u32, StoredShape>,
    out: &mut BTreeSet<u32>,
) {
    for cmd in commands {
        match cmd {
            ProxyCommand::RenderBitmap { bitmap_id, .. } => {
                out.insert(*bitmap_id);
            }
            ProxyCommand::RenderShape { shape_id, .. } => {
                if let Some(shape) = shapes.get(shape_id) {
                    for path in &shape.paths {
                        let style = match path {
                            ProxyDrawPath::Fill { style, .. } => style,
                            ProxyDrawPath::Stroke { style, .. } => style,
                        };
                        if let ProxyFillStyle::Bitmap { bitmap_id, .. } = style {
                            out.insert(*bitmap_id);
                        }
                    }
                }
            }
            ProxyCommand::Blend { commands: sub, .. } => {
                collect_command_bitmap_ids(sub, shapes, out);
            }
            ProxyCommand::RenderAlphaMask { maskee, mask } => {
                collect_command_bitmap_ids(maskee, shapes, out);
                collect_command_bitmap_ids(mask, shapes, out);
            }
            _ => {}
        }
    }
}

fn union_pixel_region(a: PixelRegion, b: PixelRegion) -> PixelRegion {
    PixelRegion {
        x_min: a.x_min.min(b.x_min),
        y_min: a.y_min.min(b.y_min),
        x_max: a.x_max.max(b.x_max),
        y_max: a.y_max.max(b.y_max),
    }
}

fn mark_bitmap_dirty_rect(st: &mut ProxyRenderState, id: u32, rect: PixelRegion) {
    if rect.x_max <= rect.x_min || rect.y_max <= rect.y_min {
        return;
    }
    if !st.uploaded_bitmaps.contains(&id) || st.dirty_bitmaps.contains(&id) {
        st.dirty_bitmap_rects.remove(&id);
        st.dirty_bitmaps.insert(id);
        return;
    }
    st.dirty_bitmap_rects
        .entry(id)
        .and_modify(|existing| *existing = union_pixel_region(*existing, rect))
        .or_insert(rect);
}

/// Lazily materializes a bitmap's CPU RGBA buffer (either from a deferred `CCH1`
/// vector cache or an unallocated transparent `create_empty_texture` placeholder).
fn materialize_bitmap_rgba_locked(st: &mut ProxyRenderState, id: u32, depth: u8) {
    if depth >= 8 {
        return;
    }
    if let Some(src) = st.deferred_cache_sources.remove(&id) {
        let mut deps = BTreeSet::new();
        collect_command_bitmap_ids(&src.commands, &st.shapes, &mut deps);
        for df in &src.filters {
            if let DeferredFilter::DisplacementMap(dm) = df
                && dm.map_bitmap_id != 0
            {
                deps.insert(dm.map_bitmap_id);
            }
        }
        for dep_id in deps {
            if dep_id != id {
                materialize_bitmap_rgba_locked(st, dep_id, depth + 1);
            }
        }
        let (width, height) = match st.bitmaps.get(&id) {
            Some(bmp) if bmp.width > 0 && bmp.height > 0 => (bmp.width, bmp.height),
            _ => return,
        };
        let pixel_count = (width as usize).saturating_mul(height as usize);
        let mut dst_rgba = vec![0u8; pixel_count.saturating_mul(4)];
        if src.clear.a > 0 {
            let a = u16::from(src.clear.a);
            let pr = ((u16::from(src.clear.r) * a + 127) / 255) as u8;
            let pg = ((u16::from(src.clear.g) * a + 127) / 255) as u8;
            let pb = ((u16::from(src.clear.b) * a + 127) / 255) as u8;
            let px = [pr, pg, pb, src.clear.a];
            for chunk in dst_rgba.as_chunks_mut::<4>().0 {
                chunk.copy_from_slice(&px);
            }
        }
        let bounds = PixelRegion::for_whole_size(width, height);
        {
            let mut canvas = SoftCanvas::new(width, height, bounds, &mut dst_rgba);
            rasterize_commands(
                &mut canvas,
                &src.commands,
                &st.shapes,
                &st.bitmaps,
                ProxyMatrix::identity(),
                BlendMode::Normal as u8,
            );
        }
        if !src.filters.is_empty() {
            apply_deferred_filters_to_premul_rgba(
                width,
                height,
                &mut dst_rgba,
                &src.filters,
                &st.bitmaps,
            );
        }
        if let Some(bmp) = st.bitmaps.get_mut(&id) {
            bmp.rgba = dst_rgba;
        }
        return;
    }
    if let Some(bmp) = st.bitmaps.get_mut(&id)
        && bmp.rgba.is_empty()
        && bmp.width > 0
        && bmp.height > 0
    {
        let byte_len = (bmp.width as usize)
            .saturating_mul(bmp.height as usize)
            .saturating_mul(4);
        bmp.rgba = vec![0u8; byte_len];
    }
}

fn encode_filters_binary(filters: &[Filter], out: &mut Vec<u8>) {
    let count_pos = out.len();
    out.extend_from_slice(&0u32.to_le_bytes());
    let mut emitted: u32 = 0;
    for filter in filters {
        match filter {
            Filter::BlurFilter(blur) => {
                emitted += 1;
                out.push(1);
                out.extend_from_slice(&blur.blur_x.to_f32().to_le_bytes());
                out.extend_from_slice(&blur.blur_y.to_f32().to_le_bytes());
                out.push(blur.num_passes().min(15));
            }
            Filter::GlowFilter(glow) => {
                emitted += 1;
                out.push(2);
                ProxyColor::from(glow.color).write_binary(out);
                out.extend_from_slice(&glow.blur_x.to_f32().to_le_bytes());
                out.extend_from_slice(&glow.blur_y.to_f32().to_le_bytes());
                out.extend_from_slice(&glow.strength.to_f32().to_le_bytes());
                out.push(glow.num_passes().min(15));
                let mut flags = 0u8;
                if glow.is_inner() {
                    flags |= 1;
                }
                if glow.is_knockout() {
                    flags |= 2;
                }
                if glow.composite_source() {
                    flags |= 4;
                }
                out.push(flags);
                out.extend_from_slice(&0.0f32.to_le_bytes());
                out.extend_from_slice(&0.0f32.to_le_bytes());
            }
            Filter::DropShadowFilter(ds) => {
                emitted += 1;
                let glow = ds.inner_glow_filter();
                let distance = ds.distance.to_f32();
                let angle = ds.angle.to_f32();
                let ox = -libm::cosf(angle) * distance;
                let oy = -libm::sinf(angle) * distance;
                out.push(2);
                ProxyColor::from(glow.color).write_binary(out);
                out.extend_from_slice(&glow.blur_x.to_f32().to_le_bytes());
                out.extend_from_slice(&glow.blur_y.to_f32().to_le_bytes());
                out.extend_from_slice(&glow.strength.to_f32().to_le_bytes());
                out.push(glow.num_passes().min(15));
                let mut flags = 0u8;
                if glow.is_inner() {
                    flags |= 1;
                }
                if glow.is_knockout() {
                    flags |= 2;
                }
                if glow.composite_source() {
                    flags |= 4;
                }
                out.push(flags);
                out.extend_from_slice(&ox.to_le_bytes());
                out.extend_from_slice(&oy.to_le_bytes());
            }
            Filter::ColorMatrixFilter(cm) if !cm.impotent() => {
                emitted += 1;
                out.push(3);
                for &v in &cm.matrix {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Filter::BevelFilter(bevel) => {
                emitted += 1;
                out.push(4);
                ProxyColor::from(bevel.shadow_color).write_binary(out);
                ProxyColor::from(bevel.highlight_color).write_binary(out);
                out.extend_from_slice(&bevel.blur_x.to_f32().to_le_bytes());
                out.extend_from_slice(&bevel.blur_y.to_f32().to_le_bytes());
                out.extend_from_slice(&bevel.angle.to_f32().to_le_bytes());
                out.extend_from_slice(&bevel.distance.to_f32().to_le_bytes());
                out.extend_from_slice(&bevel.strength.to_f32().to_le_bytes());
                out.push(bevel.flags.bits());
            }
            Filter::DisplacementMapFilter(dm) => {
                emitted += 1;
                out.push(5);
                let map_id = dm
                    .map_bitmap
                    .as_ref()
                    .and_then(extract_bitmap_id)
                    .unwrap_or(0);
                out.extend_from_slice(&map_id.to_le_bytes());
                out.extend_from_slice(&dm.map_point.0.to_le_bytes());
                out.extend_from_slice(&dm.map_point.1.to_le_bytes());
                out.extend_from_slice(&dm.component_x.to_le_bytes());
                out.extend_from_slice(&dm.component_y.to_le_bytes());
                out.extend_from_slice(&dm.scale_x.to_le_bytes());
                out.extend_from_slice(&dm.scale_y.to_le_bytes());
                out.extend_from_slice(&dm.viewscale_x.to_le_bytes());
                out.extend_from_slice(&dm.viewscale_y.to_le_bytes());
                let mode_u8 = match dm.mode {
                    ruffle_render::filters::DisplacementMapFilterMode::Clamp => 0,
                    ruffle_render::filters::DisplacementMapFilterMode::Color => 1,
                    ruffle_render::filters::DisplacementMapFilterMode::Ignore => 2,
                    ruffle_render::filters::DisplacementMapFilterMode::Wrap => 3,
                };
                out.push(mode_u8);
                ProxyColor::from(dm.color).write_binary(out);
            }
            _ => {}
        }
    }
    out[count_pos..count_pos + 4].copy_from_slice(&emitted.to_le_bytes());
}

pub struct ProxyRenderState {
    dimensions: ViewportDimensions,
    stage_quality: StageQuality,
    next_shape_id: u32,
    next_bitmap_id: u32,
    next_vector_cache_seq: u64,
    shapes: BTreeMap<u32, StoredShape>,
    shape_intern: BTreeMap<u64, Vec<Weak<ProxyShapeHandle>>>,
    bitmaps: BTreeMap<u32, StoredBitmap>,
    live_bitmap_handles: BTreeMap<u32, Weak<ProxyBitmapHandle>>,
    vector_caches: BTreeMap<u32, StoredVectorCache>,
    deferred_cache_sources: BTreeMap<u32, DeferredCacheSource>,
    uploaded_bitmaps: BTreeSet<u32>,
    dirty_shapes: BTreeSet<u32>,
    dirty_bitmaps: BTreeSet<u32>,
    dirty_bitmap_rects: BTreeMap<u32, PixelRegion>,
    dirty_vector_caches: BTreeSet<u32>,
    freed_shapes: BTreeSet<u32>,
    freed_bitmaps: BTreeSet<u32>,
    suppress_frame_submit: bool,
    capture_rgba_commands: bool,
    captured_rgba_clear: Option<ProxyColor>,
    captured_rgba_commands: Vec<ProxyCommand>,
    last_clear: ProxyColor,
    last_commands_bin: Vec<u8>,
    last_render_digest: u64,
}

impl ProxyRenderState {
    fn new(dimensions: ViewportDimensions) -> Self {
        Self {
            dimensions,
            stage_quality: StageQuality::High,
            next_shape_id: 1,
            next_bitmap_id: 1,
            next_vector_cache_seq: 1,
            shapes: BTreeMap::new(),
            shape_intern: BTreeMap::new(),
            bitmaps: BTreeMap::new(),
            live_bitmap_handles: BTreeMap::new(),
            vector_caches: BTreeMap::new(),
            deferred_cache_sources: BTreeMap::new(),
            uploaded_bitmaps: BTreeSet::new(),
            dirty_shapes: BTreeSet::new(),
            dirty_bitmaps: BTreeSet::new(),
            dirty_bitmap_rects: BTreeMap::new(),
            dirty_vector_caches: BTreeSet::new(),
            freed_shapes: BTreeSet::new(),
            freed_bitmaps: BTreeSet::new(),
            suppress_frame_submit: false,
            capture_rgba_commands: false,
            captured_rgba_clear: None,
            captured_rgba_commands: Vec::new(),
            last_clear: ProxyColor {
                r: 255,
                g: 255,
                b: 255,
                a: 255,
            },
            // Stores `[clear_rgba(4B), encoded_commands...]` so `submit_frame()` can
            // hash in-place with zero per-frame `digest_buf` allocation/copy.
            last_commands_bin: vec![255, 255, 255, 255, 0, 0, 0, 0],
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
        st.uploaded_bitmaps.clear();
        st.dirty_bitmap_rects.clear();
        let shape_ids: Vec<u32> = st.shapes.keys().copied().collect();
        let bitmap_ids: Vec<u32> = st.bitmaps.keys().copied().collect();
        let vc_ids: Vec<u32> = st.vector_caches.keys().copied().collect();
        for id in shape_ids {
            st.dirty_shapes.insert(id);
        }
        for id in bitmap_ids {
            if !st.vector_caches.contains_key(&id) {
                st.dirty_bitmaps.insert(id);
            }
        }
        for id in vc_ids {
            st.dirty_vector_caches.insert(id);
        }
    }

    pub fn last_render_digest(&self) -> u64 {
        self.state.lock().unwrap().last_render_digest
    }

    pub fn last_clear_hex(&self) -> String {
        let c = self.state.lock().unwrap().last_clear;
        format!("#{:02X}{:02X}{:02X}", c.r, c.g, c.b)
    }

    /// Suppresses updating `last_clear` / `last_commands_bin` / `last_render_digest`
    /// during `Player::render_no_draw()` without misclassifying legitimate empty-stage
    /// `render: true` frames that also carry `cacheAsBitmap` updates.
    pub fn set_suppress_frame_submit(&self, suppress: bool) {
        self.state.lock().unwrap().suppress_frame_submit = suppress;
    }

    /// Enables one-shot command-list capture for the upcoming `Player::render()` call so
    /// steady-state rendering never retains a duplicate AST in WASM linear memory.
    pub fn begin_rgba_capture(&self) {
        let mut st = self.state.lock().unwrap();
        st.capture_rgba_commands = true;
        st.captured_rgba_clear = None;
        st.captured_rgba_commands.clear();
    }

    /// Consumes the one-shot captured command list and deterministically rasterizes it
    /// on CPU via `SoftCanvas` into `(width, height, straight_rgba_bytes)`.
    pub fn finish_rgba_capture_and_rasterize(&self) -> (u32, u32, Vec<u8>) {
        let mut st = self.state.lock().unwrap();
        st.capture_rgba_commands = false;
        let clear = st.captured_rgba_clear.take().unwrap_or(st.last_clear);
        let commands = std::mem::take(&mut st.captured_rgba_commands);
        let width = st.dimensions.width.clamp(1, MAX_TEXTURE_DIM);
        let height = st.dimensions.height.clamp(1, MAX_TEXTURE_DIM);
        let Ok(byte_len) = validate_texture_rgba_len(width, height) else {
            return (0, 0, Vec::new());
        };
        let mut rgba = vec![0u8; byte_len];
        if clear.a > 0 {
            let a = u16::from(clear.a);
            let pr = ((u16::from(clear.r) * a + 127) / 255) as u8;
            let pg = ((u16::from(clear.g) * a + 127) / 255) as u8;
            let pb = ((u16::from(clear.b) * a + 127) / 255) as u8;
            let px = [pr, pg, pb, clear.a];
            for chunk in rgba.as_chunks_mut::<4>().0 {
                chunk.copy_from_slice(&px);
            }
        }
        let mut deps = BTreeSet::new();
        collect_command_bitmap_ids(&commands, &st.shapes, &mut deps);
        for dep_id in deps {
            materialize_bitmap_rgba_locked(&mut st, dep_id, 0);
        }
        let bounds = PixelRegion::for_whole_size(width, height);
        {
            let mut canvas = SoftCanvas::new(width, height, bounds, &mut rgba);
            rasterize_commands(
                &mut canvas,
                &commands,
                &st.shapes,
                &st.bitmaps,
                ProxyMatrix::identity(),
                BlendMode::Normal as u8,
            );
        }
        // Convert premultiplied RGBA from SoftCanvas back to straight RGBA for ImageData/PNG callers.
        for chunk in rgba.as_chunks_mut::<4>().0 {
            let a = chunk[3];
            if a == 0 {
                chunk[0] = 0;
                chunk[1] = 0;
                chunk[2] = 0;
            } else if a < 255 {
                let af = f32::from(a);
                chunk[0] = ((f32::from(chunk[0]) * 255.0) / af).round().clamp(0.0, 255.0) as u8;
                chunk[1] = ((f32::from(chunk[1]) * 255.0) / af).round().clamp(0.0, 255.0) as u8;
                chunk[2] = ((f32::from(chunk[2]) * 255.0) / af).round().clamp(0.0, 255.0) as u8;
            }
        }
        (width, height, rgba)
    }

    pub fn resource_counts(&self) -> (usize, usize) {
        let st = self.state.lock().unwrap();
        (st.shapes.len(), st.bitmaps.len())
    }

    pub fn pending_freed_counts(&self) -> (usize, usize) {
        let st = self.state.lock().unwrap();
        (st.freed_shapes.len(), st.freed_bitmaps.len())
    }

    /// Packs the latest frame's freed IDs, dirty resources, binary command stream,
    /// and optional PCM audio into a compact zero-JSON `RFD2` binary frame packet.
    pub fn encode_frame_packet(
        &self,
        frame_index: u32,
        pcm_interleaved: &[f32],
        audio_digest: u64,
    ) -> Vec<u8> {
        self.encode_frame_packet_with_ui(frame_index, pcm_interleaved, audio_digest, true, 0)
    }

    pub fn encode_frame_packet_with_ui(
        &self,
        frame_index: u32,
        pcm_interleaved: &[f32],
        audio_digest: u64,
        mouse_visible: bool,
        mouse_cursor: u8,
    ) -> Vec<u8> {
        let mut st = self.state.lock().unwrap();
        let freed_shapes: Vec<u32> = st.freed_shapes.iter().copied().collect();
        st.freed_shapes.clear();
        let freed_bitmaps: Vec<u32> = st.freed_bitmaps.iter().copied().collect();
        st.freed_bitmaps.clear();

        let dirty_shape_ids: Vec<u32> = st.dirty_shapes.iter().copied().collect();
        st.dirty_shapes.clear();
        let mut dirty_bitmap_ids: BTreeSet<u32> = std::mem::take(&mut st.dirty_bitmaps);
        let raw_dirty_rects = std::mem::take(&mut st.dirty_bitmap_rects);
        let mut dirty_rects: Vec<(u32, PixelRegion)> = Vec::new();
        for (id, rect) in raw_dirty_rects {
            if st.vector_caches.contains_key(&id) || dirty_bitmap_ids.contains(&id) {
                continue;
            }
            if let Some(bmp) = st.bitmaps.get(&id) {
                let x0 = rect.x_min.min(bmp.width);
                let y0 = rect.y_min.min(bmp.height);
                let x1 = rect.x_max.clamp(x0, bmp.width);
                let y1 = rect.y_max.clamp(y0, bmp.height);
                let rw = x1 - x0;
                let rh = y1 - y0;
                if rw == 0 || rh == 0 {
                    continue;
                }
                let full_area = (bmp.width as u64).saturating_mul(bmp.height as u64);
                let sub_area = (rw as u64).saturating_mul(rh as u64);
                if !st.uploaded_bitmaps.contains(&id)
                    || bmp.rgba.is_empty()
                    || sub_area.saturating_mul(2) >= full_area
                {
                    dirty_bitmap_ids.insert(id);
                } else {
                    dirty_rects.push((
                        id,
                        PixelRegion {
                            x_min: x0,
                            y_min: y0,
                            x_max: x1,
                            y_max: y1,
                        },
                    ));
                }
            }
        }
        // Never upload raw RGBA for bitmaps currently backed by CCH1 vector caches.
        dirty_bitmap_ids.retain(|id| !st.vector_caches.contains_key(id));
        let dirty_bitmap_ids: Vec<u32> = dirty_bitmap_ids.into_iter().collect();
        let dirty_vc_ids: Vec<u32> = st.dirty_vector_caches.iter().copied().collect();
        st.dirty_vector_caches.clear();

        let cmd_slice = &st.last_commands_bin[4..];
        let mut out = Vec::with_capacity(
            64 + cmd_slice.len() + pcm_interleaved.len() * 4,
        );
        out.extend_from_slice(&FRAME_PACKET_MAGIC);
        out.extend_from_slice(&st.dimensions.width.to_le_bytes());
        out.extend_from_slice(&st.dimensions.height.to_le_bytes());
        st.last_clear.write_binary(&mut out);
        out.extend_from_slice(&frame_index.to_le_bytes());
        out.extend_from_slice(&st.last_render_digest.to_le_bytes());
        out.extend_from_slice(&audio_digest.to_le_bytes());

        // Freed shape & bitmap IDs for host eviction
        out.extend_from_slice(&(freed_shapes.len() as u32).to_le_bytes());
        for id in freed_shapes {
            out.extend_from_slice(&id.to_le_bytes());
        }
        out.extend_from_slice(&(freed_bitmaps.len() as u32).to_le_bytes());
        for id in freed_bitmaps {
            out.extend_from_slice(&id.to_le_bytes());
        }

        // Dirty shapes (compact binary)
        let dirty_shapes: Vec<&StoredShape> = dirty_shape_ids
            .iter()
            .filter_map(|id| st.shapes.get(id))
            .collect();
        out.extend_from_slice(&(dirty_shapes.len() as u32).to_le_bytes());
        for shape in dirty_shapes {
            shape.write_binary(&mut out);
        }

        // Dirty bitmaps (raw RGBA; 0 bytes for untouched transparent placeholders)
        let mut uploaded_now: Vec<u32> = Vec::with_capacity(dirty_bitmap_ids.len());
        let dirty_bitmaps: Vec<&StoredBitmap> = dirty_bitmap_ids
            .iter()
            .filter_map(|id| st.bitmaps.get(id))
            .collect();
        out.extend_from_slice(&(dirty_bitmaps.len() as u32).to_le_bytes());
        for bmp in dirty_bitmaps {
            uploaded_now.push(bmp.id);
            out.extend_from_slice(&bmp.id.to_le_bytes());
            out.extend_from_slice(&bmp.width.to_le_bytes());
            out.extend_from_slice(&bmp.height.to_le_bytes());
            out.extend_from_slice(&(bmp.rgba.len() as u32).to_le_bytes());
            out.extend_from_slice(&bmp.rgba);
        }

        // Binary commands (already encoded during submit_frame, after 4-byte clear prefix!)
        out.extend_from_slice(&(cmd_slice.len() as u32).to_le_bytes());
        out.extend_from_slice(cmd_slice);

        // PCM interleaved stereo f32 samples (omit all-zero silent frames while keeping audio_digest)
        let has_audible_pcm = pcm_interleaved.iter().any(|&s| s != 0.0);
        let pcm_to_emit: &[f32] = if has_audible_pcm { pcm_interleaved } else { &[] };
        out.extend_from_slice(&(pcm_to_emit.len() as u32).to_le_bytes());
        let pcm_start = out.len();
        if !pcm_to_emit.is_empty() {
            out.resize(pcm_start + pcm_to_emit.len() * 4, 0);
            for (&sample, dst) in pcm_to_emit
                .iter()
                .zip(out[pcm_start..].as_chunks_mut::<4>().0)
            {
                *dst = sample.to_le_bytes();
            }
        }

        let mut dirty_vcs: Vec<&StoredVectorCache> = dirty_vc_ids
            .iter()
            .filter_map(|id| st.vector_caches.get(id))
            .collect();
        dirty_vcs.sort_by_key(|vc| vc.seq);
        if !dirty_vcs.is_empty() {
            out.extend_from_slice(&VECTOR_CACHE_CHUNK_MAGIC);
            out.extend_from_slice(&(dirty_vcs.len() as u32).to_le_bytes());
            for vc in dirty_vcs {
                out.extend_from_slice(&vc.id.to_le_bytes());
                out.extend_from_slice(&vc.width.to_le_bytes());
                out.extend_from_slice(&vc.height.to_le_bytes());
                vc.clear.write_binary(&mut out);
                out.extend_from_slice(&(vc.commands_bin.len() as u32).to_le_bytes());
                out.extend_from_slice(&vc.commands_bin);
                out.extend_from_slice(&(vc.filters_bin.len() as u32).to_le_bytes());
                out.extend_from_slice(&vc.filters_bin);
            }
        }

        if !dirty_rects.is_empty() {
            out.extend_from_slice(&DIRTY_RECT_CHUNK_MAGIC);
            out.extend_from_slice(&(dirty_rects.len() as u32).to_le_bytes());
            for (id, rect) in dirty_rects {
                if let Some(bmp) = st.bitmaps.get(&id) {
                    let rw = rect.x_max - rect.x_min;
                    let rh = rect.y_max - rect.y_min;
                    let row_bytes = (rw as usize) * 4;
                    let total_bytes = row_bytes * (rh as usize);
                    out.extend_from_slice(&id.to_le_bytes());
                    out.extend_from_slice(&rect.x_min.to_le_bytes());
                    out.extend_from_slice(&rect.y_min.to_le_bytes());
                    out.extend_from_slice(&rw.to_le_bytes());
                    out.extend_from_slice(&rh.to_le_bytes());
                    out.extend_from_slice(&(total_bytes as u32).to_le_bytes());
                    let stride = (bmp.width as usize) * 4;
                    let x_off = (rect.x_min as usize) * 4;
                    for y in rect.y_min..rect.y_max {
                        let start = (y as usize) * stride + x_off;
                        let end = start + row_bytes;
                        if end <= bmp.rgba.len() {
                            out.extend_from_slice(&bmp.rgba[start..end]);
                        }
                    }
                }
            }
        }

        // Append fixed 20-byte RFT1...1TFR trailer for O(1) PCM slicing, StageQuality & UI cursor.
        out.extend_from_slice(&FRAME_TRAILER_MAGIC);
        out.extend_from_slice(&(pcm_start as u32).to_le_bytes());
        out.extend_from_slice(&(pcm_to_emit.len() as u32).to_le_bytes());
        out.push(stage_quality_to_u8(st.stage_quality));
        out.push(u8::from(mouse_visible));
        out.push(mouse_cursor);
        out.push(0u8); // flags: 0 = full rendered frame
        out.extend_from_slice(&FRAME_TRAILER_END_MAGIC);

        for id in uploaded_now {
            st.uploaded_bitmaps.insert(id);
        }

        out
    }

    /// Encodes a lightweight audio-only `RFD2` packet (header + 0 shapes/bitmaps/commands + PCM)
    /// without draining dirty GPU resources when video rendering is disabled but audio is enabled.
    pub fn encode_audio_only_packet(
        &self,
        frame_index: u32,
        pcm_interleaved: &[f32],
        audio_digest: u64,
    ) -> Vec<u8> {
        self.encode_audio_only_packet_with_ui(frame_index, pcm_interleaved, audio_digest, true, 0)
    }

    pub fn encode_audio_only_packet_with_ui(
        &self,
        frame_index: u32,
        pcm_interleaved: &[f32],
        audio_digest: u64,
        mouse_visible: bool,
        mouse_cursor: u8,
    ) -> Vec<u8> {
        let st = self.state.lock().unwrap();
        let has_audible_pcm = pcm_interleaved.iter().any(|&s| s != 0.0);
        let pcm_to_emit: &[f32] = if has_audible_pcm { pcm_interleaved } else { &[] };
        let mut out = Vec::with_capacity(84 + pcm_to_emit.len() * 4);
        out.extend_from_slice(&FRAME_PACKET_MAGIC);
        out.extend_from_slice(&st.dimensions.width.to_le_bytes());
        out.extend_from_slice(&st.dimensions.height.to_le_bytes());
        st.last_clear.write_binary(&mut out);
        out.extend_from_slice(&frame_index.to_le_bytes());
        out.extend_from_slice(&st.last_render_digest.to_le_bytes());
        out.extend_from_slice(&audio_digest.to_le_bytes());
        // 0 freed shapes, 0 freed bitmaps, 0 dirty shapes, 0 dirty bitmaps, 0 command bytes
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(pcm_to_emit.len() as u32).to_le_bytes());
        let pcm_start = out.len();
        if !pcm_to_emit.is_empty() {
            out.resize(pcm_start + pcm_to_emit.len() * 4, 0);
            for (&sample, dst) in pcm_to_emit
                .iter()
                .zip(out[pcm_start..].as_chunks_mut::<4>().0)
            {
                *dst = sample.to_le_bytes();
            }
        }
        out.extend_from_slice(&FRAME_TRAILER_MAGIC);
        out.extend_from_slice(&(pcm_start as u32).to_le_bytes());
        out.extend_from_slice(&(pcm_to_emit.len() as u32).to_le_bytes());
        out.push(stage_quality_to_u8(st.stage_quality));
        out.push(u8::from(mouse_visible));
        out.push(mouse_cursor);
        out.push(1u8); // flags: bit 0 = audio-only frame
        out.extend_from_slice(&FRAME_TRAILER_END_MAGIC);
        out
    }
}

/// Maximum texture width/height (pixels) accepted by `ProxyRenderBackend` (matches Flash Player 11+).
pub const MAX_TEXTURE_DIM: u32 = 8192;
/// Maximum texture RGBA byte size (64 MiB = 16,777,216 pixels, matching Flash `BitmapData` limits).
pub const MAX_TEXTURE_BYTES: usize = 64 * 1024 * 1024;
/// Maximum PixelBender byte output buffer (16 MiB = 4,194,304 f32 values) to prevent script-controlled OOM.
pub const MAX_PIXELBENDER_OUTPUT_BYTES: usize = 16 * 1024 * 1024;

fn validate_texture_rgba_len(width: u32, height: u32) -> Result<usize, Error> {
    if width > MAX_TEXTURE_DIM || height > MAX_TEXTURE_DIM {
        return Err(Error::TooLarge);
    }
    let bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or(Error::TooLarge)?;
    if bytes > MAX_TEXTURE_BYTES {
        return Err(Error::TooLarge);
    }
    Ok(bytes)
}

pub struct ProxyRenderBackend {
    state: Arc<Mutex<ProxyRenderState>>,
    pending_cache_entries: Vec<(u32, BitmapCacheEntry)>,
}

impl ProxyRenderBackend {
    pub fn new(dimensions: ViewportDimensions) -> (Self, ProxyRenderHandle) {
        let state = Arc::new(Mutex::new(ProxyRenderState::new(dimensions)));
        let handle = ProxyRenderHandle {
            state: Arc::clone(&state),
        };
        (
            Self {
                state,
                pending_cache_entries: Vec::new(),
            },
            handle,
        )
    }

    /// Records `cacheAsBitmap` / filtered textures as compact `CCH1` vector caches
    /// without eagerly CPU-rasterizing multi-megabyte RGBA buffers on every frame.
    /// CPU RGBA pixels are materialized lazily on demand only when a CPU pixel consumer
    /// (`render_offscreen`, `apply_filter`, `run_pixelbender_shader`, or `render_frame_rgba`)
    /// actually reads this texture.
    fn rasterize_cache_entries_locked(
        st: &mut ProxyRenderState,
        entries: &[BitmapCacheEntry],
    ) {
        for entry in entries {
            // Skip dead cache bitmaps whose only remaining owner was the deferred queue.
            if Arc::strong_count(&entry.handle.0) == 1 {
                continue;
            }
            let Some(id) = extract_bitmap_id(&entry.handle) else {
                continue;
            };
            let (width, height) = match st.bitmaps.get(&id) {
                Some(bmp) if bmp.width > 0 && bmp.height > 0 => (bmp.width, bmp.height),
                _ => continue,
            };
            let clear_proxy: ProxyColor = entry.clear.into();
            let mut commands_bin = Vec::new();
            encode_command_list_binary(&entry.commands, &mut commands_bin);
            let mut filters_bin = Vec::new();
            encode_filters_binary(&entry.filters, &mut filters_bin);

            // Unchanged-cache skip: if the exact vector commands, clear color, and filters
            // match the previously recorded cache entry, skip re-dirtying CCH1 and host GPU work.
            if let Some(prev) = st.vector_caches.get(&id)
                && prev.width == width
                && prev.height == height
                && prev.clear == clear_proxy
                && prev.commands_bin == commands_bin
                && prev.filters_bin == filters_bin
            {
                st.dirty_bitmaps.remove(&id);
                st.dirty_bitmap_rects.remove(&id);
                continue;
            }

            let converted_cache = convert_command_list(&entry.commands);
            let cloned_filters = clone_filters_without_handles(&entry.filters);
            if let Some(bmp) = st.bitmaps.get_mut(&id) {
                // Release any stale CPU RGBA buffer so multi-MB cacheAsBitmap targets don't bloat
                // WASM linear memory or get serialized into RFD2 `dirtyBitmaps`.
                bmp.rgba = Vec::new();
                let seq = st.next_vector_cache_seq;
                st.next_vector_cache_seq = st.next_vector_cache_seq.wrapping_add(1);
                st.dirty_bitmaps.remove(&id);
                st.dirty_bitmap_rects.remove(&id);
                st.uploaded_bitmaps.remove(&id);
                st.deferred_cache_sources.insert(
                    id,
                    DeferredCacheSource {
                        clear: clear_proxy,
                        commands: converted_cache,
                        filters: cloned_filters,
                    },
                );
                st.vector_caches.insert(
                    id,
                    StoredVectorCache {
                        id,
                        seq,
                        width,
                        height,
                        clear: clear_proxy,
                        commands_bin,
                        filters_bin,
                    },
                );
                st.dirty_vector_caches.insert(id);
            }
        }
    }

    fn flush_pending_cache_entries(&mut self) {
        if self.pending_cache_entries.is_empty() {
            return;
        }
        // Take ownership before locking `self.state` so dropping the `BitmapCacheEntry`
        // handles happens AFTER unlocking `self.state` (avoiding re-entrant deadlock).
        let pending = std::mem::take(&mut self.pending_cache_entries);
        let live: Vec<BitmapCacheEntry> = pending
            .into_iter()
            .filter_map(|(_, entry)| (Arc::strong_count(&entry.handle.0) > 1).then_some(entry))
            .collect();
        if !live.is_empty() {
            let mut st = self.state.lock().unwrap();
            Self::rasterize_cache_entries_locked(&mut st, &live);
        }
        drop(live);
    }

    fn convert_fill_style(
        &mut self,
        style: &FillStyle,
        bitmap_source: &dyn BitmapSource,
        retained_bitmaps: &mut Vec<BitmapHandle>,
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
                spread: match g.spread {
                    GradientSpread::Pad => 0,
                    GradientSpread::Reflect => 1,
                    GradientSpread::Repeat => 2,
                },
                interpolation: match g.interpolation {
                    GradientInterpolation::Rgb => 0,
                    GradientInterpolation::LinearRgb => 1,
                },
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
                spread: match g.spread {
                    GradientSpread::Pad => 0,
                    GradientSpread::Reflect => 1,
                    GradientSpread::Repeat => 2,
                },
                interpolation: match g.interpolation {
                    GradientInterpolation::Rgb => 0,
                    GradientInterpolation::LinearRgb => 1,
                },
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
                spread: match gradient.spread {
                    GradientSpread::Pad => 0,
                    GradientSpread::Reflect => 1,
                    GradientSpread::Repeat => 2,
                },
                interpolation: match gradient.interpolation {
                    GradientInterpolation::Rgb => 0,
                    GradientInterpolation::LinearRgb => 1,
                },
            },
            FillStyle::Bitmap {
                id,
                matrix,
                is_smoothed,
                is_repeating,
            } => {
                let bmp_id = if let Some(h) = bitmap_source.bitmap_handle(*id, self) {
                    let extracted = extract_bitmap_id(&h).unwrap_or(0);
                    retained_bitmaps.push(h);
                    extracted
                } else {
                    0
                };
                ProxyFillStyle::Bitmap {
                    bitmap_id: bmp_id,
                    matrix: ProxyMatrix::from_swf_bitmap_matrix(*matrix),
                    is_smoothed: *is_smoothed,
                    is_repeating: *is_repeating,
                }
            }
        }
    }
}

fn extract_shape_id(handle: &ShapeHandle) -> Option<u32> {
    let any_ref: &dyn Any = handle.0.as_ref();
    any_ref.downcast_ref::<ProxyShapeHandle>().map(|h| h.id)
}

fn extract_bitmap_id(handle: &BitmapHandle) -> Option<u32> {
    let any_ref: &dyn Any = handle.0.as_ref();
    any_ref.downcast_ref::<ProxyBitmapHandle>().map(|h| h.id)
}

fn convert_draw_commands(commands: &[DrawCommand]) -> Vec<ProxyDrawOp> {
    let mut ops = Vec::with_capacity(commands.len());
    for cmd in commands {
        match *cmd {
            DrawCommand::MoveTo(pt) => ops.push(ProxyDrawOp::M {
                x: pt.x.to_pixels() as f32,
                y: pt.y.to_pixels() as f32,
            }),
            DrawCommand::LineTo(pt) => ops.push(ProxyDrawOp::L {
                x: pt.x.to_pixels() as f32,
                y: pt.y.to_pixels() as f32,
            }),
            DrawCommand::QuadraticCurveTo { control, anchor } => ops.push(ProxyDrawOp::Q {
                cx: control.x.to_pixels() as f32,
                cy: control.y.to_pixels() as f32,
                x: anchor.x.to_pixels() as f32,
                y: anchor.y.to_pixels() as f32,
            }),
            DrawCommand::CubicCurveTo {
                control_a,
                control_b,
                anchor,
            } => ops.push(ProxyDrawOp::C {
                c1x: control_a.x.to_pixels() as f32,
                c1y: control_a.y.to_pixels() as f32,
                c2x: control_b.x.to_pixels() as f32,
                c2y: control_b.y.to_pixels() as f32,
                x: anchor.x.to_pixels() as f32,
                y: anchor.y.to_pixels() as f32,
            }),
        }
    }
    ops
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
                pixel_snapping,
                region,
            } => {
                if let Some(bitmap_id) = extract_bitmap_id(bitmap) {
                    let snap_u8 = match pixel_snapping {
                        PixelSnapping::Never => 0u8,
                        PixelSnapping::Auto => 1u8,
                        PixelSnapping::Always => 2u8,
                    };
                    out.push(ProxyCommand::RenderBitmap {
                        bitmap_id,
                        matrix: transform.matrix.into(),
                        color_transform: transform.color_transform.into(),
                        smoothing: *smoothing,
                        pixel_snapping: snap_u8,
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
                        pixel_snapping: 0,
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
                let mode_u8 = match mode {
                    RenderBlendMode::Builtin(b) => *b as u8,
                    RenderBlendMode::Shader(_) => BlendMode::Normal as u8,
                };
                out.push(ProxyCommand::Blend {
                    mode: mode_u8,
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

// ============================================================================
// Deterministic pure-Rust CPU offscreen rasterizer (for BitmapData.draw / cacheAsBitmap)
// ============================================================================

struct SoftCanvas<'a> {
    width: i32,
    height: i32,
    clip_x0: i32,
    clip_y0: i32,
    clip_x1: i32,
    clip_y1: i32,
    rgba: &'a mut [u8],
    mask: Option<Vec<u8>>,
}

impl<'a> SoftCanvas<'a> {
    fn new(width: u32, height: u32, bounds: PixelRegion, rgba: &'a mut [u8]) -> Self {
        let w = width as i32;
        let h = height as i32;
        let clip_x0 = (bounds.x_min as i32).clamp(0, w);
        let clip_y0 = (bounds.y_min as i32).clamp(0, h);
        let clip_x1 = (bounds.x_max as i32).clamp(clip_x0, w);
        let clip_y1 = (bounds.y_max as i32).clamp(clip_y0, h);
        Self {
            width: w,
            height: h,
            clip_x0,
            clip_y0,
            clip_x1,
            clip_y1,
            rgba,
            mask: None,
        }
    }

    /// Blends a straight-alpha source pixel `(sr, sg, sb, sa)` onto the premultiplied
    /// destination RGBA buffer at `(x, y)` using deterministic arithmetic.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn blend_straight(&mut self, x: i32, y: i32, sr: u8, sg: u8, sb: u8, sa: u8, mode: u8) {
        if x < self.clip_x0 || x >= self.clip_x1 || y < self.clip_y0 || y >= self.clip_y1 {
            return;
        }
        let pix_idx = (y * self.width + x) as usize;
        if let Some(mask) = &self.mask
            && mask[pix_idx] == 0
        {
            return;
        }
        if sa == 0 && mode != (BlendMode::Alpha as u8) {
            return;
        }
        let off = pix_idx * 4;
        let sa_f = f32::from(sa) / 255.0;
        let pr = f32::from(sr) * sa_f;
        let pg = f32::from(sg) * sa_f;
        let pb = f32::from(sb) * sa_f;
        self.blend_premul_at(off, pr, pg, pb, sa_f, mode);
    }

    /// Blends an already-premultiplied RGBA pixel `(pr, pg, pb, pa)` onto `(x, y)`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn blend_premul(&mut self, x: i32, y: i32, pr: u8, pg: u8, pb: u8, pa: u8, mode: u8) {
        if x < self.clip_x0 || x >= self.clip_x1 || y < self.clip_y0 || y >= self.clip_y1 {
            return;
        }
        let pix_idx = (y * self.width + x) as usize;
        if let Some(mask) = &self.mask
            && mask[pix_idx] == 0
        {
            return;
        }
        if pa == 0 && mode != (BlendMode::Alpha as u8) {
            return;
        }
        let off = pix_idx * 4;
        self.blend_premul_at(
            off,
            f32::from(pr),
            f32::from(pg),
            f32::from(pb),
            f32::from(pa) / 255.0,
            mode,
        );
    }

    #[inline]
    fn blend_premul_at(&mut self, off: usize, sr: f32, sg: f32, sb: f32, sa: f32, mode: u8) {
        let dr = f32::from(self.rgba[off]);
        let dg = f32::from(self.rgba[off + 1]);
        let db = f32::from(self.rgba[off + 2]);
        let da = f32::from(self.rgba[off + 3]) / 255.0;
        let inv_sa = 1.0 - sa;

        let (or, og, ob, oa) = if mode == BlendMode::Add as u8 {
            ((sr + dr).min(255.0), (sg + dg).min(255.0), (sb + db).min(255.0), (sa + da).min(1.0))
        } else if mode == BlendMode::Subtract as u8 {
            ((dr - sr).max(0.0), (dg - sg).max(0.0), (db - sb).max(0.0), da)
        } else if mode == BlendMode::Multiply as u8 {
            (
                (sr * dr) / 255.0 + sr * (1.0 - da) + dr * inv_sa,
                (sg * dg) / 255.0 + sg * (1.0 - da) + dg * inv_sa,
                (sb * db) / 255.0 + sb * (1.0 - da) + db * inv_sa,
                sa + da * inv_sa,
            )
        } else if mode == BlendMode::Screen as u8 {
            (
                sr + dr - (sr * dr) / 255.0,
                sg + dg - (sg * dg) / 255.0,
                sb + db - (sb * db) / 255.0,
                sa + da * inv_sa,
            )
        } else if mode == BlendMode::Lighten as u8 {
            (
                (sr + dr * inv_sa).max(dr + sr * (1.0 - da)),
                (sg + dg * inv_sa).max(dg + sg * (1.0 - da)),
                (sb + db * inv_sa).max(db + sb * (1.0 - da)),
                sa + da * inv_sa,
            )
        } else if mode == BlendMode::Darken as u8 {
            (
                (sr + dr * inv_sa).min(dr + sr * (1.0 - da)),
                (sg + dg * inv_sa).min(dg + sg * (1.0 - da)),
                (sb + db * inv_sa).min(db + sb * (1.0 - da)),
                sa + da * inv_sa,
            )
        } else if mode == BlendMode::Difference as u8 {
            // W3C/Flash premultiplied Difference: sr + dr - 2 * min(sr * da, dr * sa)
            (
                (sr + dr - 2.0 * (sr * da).min(dr * sa)).clamp(0.0, 255.0),
                (sg + dg - 2.0 * (sg * da).min(dg * sa)).clamp(0.0, 255.0),
                (sb + db - 2.0 * (sb * da).min(db * sa)).clamp(0.0, 255.0),
                sa + da * inv_sa,
            )
        } else if mode == BlendMode::Invert as u8 {
            (
                (255.0 * da - dr) * sa + dr * inv_sa,
                (255.0 * da - dg) * sa + dg * inv_sa,
                (255.0 * da - db) * sa + db * inv_sa,
                da,
            )
        } else if mode == BlendMode::Overlay as u8 {
            let ch = |sc: f32, dc: f32| -> f32 {
                let s = if sa > 1e-6 { (sc / (255.0 * sa)).clamp(0.0, 1.0) } else { 0.0 };
                let d = if da > 1e-6 { (dc / (255.0 * da)).clamp(0.0, 1.0) } else { 0.0 };
                let blended = if d <= 0.5 {
                    2.0 * d * s
                } else {
                    1.0 - 2.0 * (1.0 - d) * (1.0 - s)
                };
                255.0 * (sa * da * blended) + sc * (1.0 - da) + dc * inv_sa
            };
            (ch(sr, dr), ch(sg, dg), ch(sb, db), sa + da * inv_sa)
        } else if mode == BlendMode::HardLight as u8 {
            let ch = |sc: f32, dc: f32| -> f32 {
                let s = if sa > 1e-6 { (sc / (255.0 * sa)).clamp(0.0, 1.0) } else { 0.0 };
                let d = if da > 1e-6 { (dc / (255.0 * da)).clamp(0.0, 1.0) } else { 0.0 };
                let blended = if s <= 0.5 {
                    2.0 * d * s
                } else {
                    1.0 - 2.0 * (1.0 - d) * (1.0 - s)
                };
                255.0 * (sa * da * blended) + sc * (1.0 - da) + dc * inv_sa
            };
            (ch(sr, dr), ch(sg, dg), ch(sb, db), sa + da * inv_sa)
        } else if mode == BlendMode::Erase as u8 {
            (dr * inv_sa, dg * inv_sa, db * inv_sa, da * inv_sa)
        } else if mode == BlendMode::Alpha as u8 {
            (dr * sa, dg * sa, db * sa, da * sa)
        } else {
            // Normal / Layer / default Porter-Duff source-over
            (
                sr + dr * inv_sa,
                sg + dg * inv_sa,
                sb + db * inv_sa,
                sa + da * inv_sa,
            )
        };

        self.rgba[off] = or.clamp(0.0, 255.0).round() as u8;
        self.rgba[off + 1] = og.clamp(0.0, 255.0).round() as u8;
        self.rgba[off + 2] = ob.clamp(0.0, 255.0).round() as u8;
        self.rgba[off + 3] = (oa * 255.0).clamp(0.0, 255.0).round() as u8;
    }

    fn fill_quad_solid(&mut self, matrix: ProxyMatrix, color: ProxyColor, mode: u8) {
        let Some(inv) = matrix.invert() else {
            return;
        };
        let corners = [
            matrix.apply(0.0, 0.0),
            matrix.apply(1.0, 0.0),
            matrix.apply(0.0, 1.0),
            matrix.apply(1.0, 1.0),
        ];
        let min_x = corners
            .iter()
            .map(|c| c.0)
            .fold(f32::INFINITY, f32::min)
            .floor() as i32;
        let max_x = corners
            .iter()
            .map(|c| c.0)
            .fold(f32::NEG_INFINITY, f32::max)
            .ceil() as i32;
        let min_y = corners
            .iter()
            .map(|c| c.1)
            .fold(f32::INFINITY, f32::min)
            .floor() as i32;
        let max_y = corners
            .iter()
            .map(|c| c.1)
            .fold(f32::NEG_INFINITY, f32::max)
            .ceil() as i32;

        let x0 = min_x.max(self.clip_x0);
        let x1 = max_x.min(self.clip_x1);
        let y0 = min_y.max(self.clip_y0);
        let y1 = max_y.min(self.clip_y1);

        for y in y0..y1 {
            let py = y as f32 + 0.5;
            for x in x0..x1 {
                let px = x as f32 + 0.5;
                let (u, v) = inv.apply(px, py);
                if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
                    self.blend_straight(x, y, color.r, color.g, color.b, color.a, mode);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_segment(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        half_w: f32,
        color: ProxyColor,
        is_premul: bool,
        mode: u8,
    ) {
        let hw = half_w.max(0.5);
        let min_x = (x0.min(x1) - hw).floor() as i32;
        let max_x = (x0.max(x1) + hw).ceil() as i32;
        let min_y = (y0.min(y1) - hw).floor() as i32;
        let max_y = (y0.max(y1) + hw).ceil() as i32;
        let dx = x1 - x0;
        let dy = y1 - y0;
        let len_sq = dx * dx + dy * dy;
        let hw_sq = hw * hw;

        for y in min_y.max(self.clip_y0)..max_y.min(self.clip_y1) {
            let py = y as f32 + 0.5;
            for x in min_x.max(self.clip_x0)..max_x.min(self.clip_x1) {
                let px = x as f32 + 0.5;
                let t = if len_sq > 1e-8 {
                    (((px - x0) * dx + (py - y0) * dy) / len_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let cx = x0 + t * dx;
                let cy = y0 + t * dy;
                let dsq = (px - cx) * (px - cx) + (py - cy) * (py - cy);
                if dsq <= hw_sq {
                    if is_premul {
                        self.blend_premul(x, y, color.r, color.g, color.b, color.a, mode);
                    } else {
                        self.blend_straight(x, y, color.r, color.g, color.b, color.a, mode);
                    }
                }
            }
        }
    }
}

#[allow(clippy::excessive_precision)]
const SRGB_U8_TO_LINEAR_LUT: [f32; 256] = [
    0.000000000e+00_f32, 3.035269835e-04_f32, 6.070539671e-04_f32, 9.105809506e-04_f32,
    1.214107934e-03_f32, 1.517634918e-03_f32, 1.821161901e-03_f32, 2.124688885e-03_f32,
    2.428215868e-03_f32, 2.731742852e-03_f32, 3.035269835e-03_f32, 3.346535764e-03_f32,
    3.676507324e-03_f32, 4.024717018e-03_f32, 4.391442037e-03_f32, 4.776953481e-03_f32,
    5.181516702e-03_f32, 5.605391624e-03_f32, 6.048833023e-03_f32, 6.512090793e-03_f32,
    6.995410187e-03_f32, 7.499032043e-03_f32, 8.023192985e-03_f32, 8.568125618e-03_f32,
    9.134058702e-03_f32, 9.721217320e-03_f32, 1.032982303e-02_f32, 1.096009401e-02_f32,
    1.161224518e-02_f32, 1.228648836e-02_f32, 1.298303234e-02_f32, 1.370208305e-02_f32,
    1.444384360e-02_f32, 1.520851442e-02_f32, 1.599629337e-02_f32, 1.680737575e-02_f32,
    1.764195449e-02_f32, 1.850022013e-02_f32, 1.938236096e-02_f32, 2.028856306e-02_f32,
    2.121901038e-02_f32, 2.217388479e-02_f32, 2.315336618e-02_f32, 2.415763245e-02_f32,
    2.518685963e-02_f32, 2.624122189e-02_f32, 2.732089164e-02_f32, 2.842603950e-02_f32,
    2.955683444e-02_f32, 3.071344373e-02_f32, 3.189603307e-02_f32, 3.310476657e-02_f32,
    3.433980681e-02_f32, 3.560131488e-02_f32, 3.688945040e-02_f32, 3.820437160e-02_f32,
    3.954623528e-02_f32, 4.091519691e-02_f32, 4.231141062e-02_f32, 4.373502926e-02_f32,
    4.518620439e-02_f32, 4.666508634e-02_f32, 4.817182423e-02_f32, 4.970656598e-02_f32,
    5.126945837e-02_f32, 5.286064702e-02_f32, 5.448027644e-02_f32, 5.612849005e-02_f32,
    5.780543019e-02_f32, 5.951123816e-02_f32, 6.124605423e-02_f32, 6.301001765e-02_f32,
    6.480326669e-02_f32, 6.662593864e-02_f32, 6.847816984e-02_f32, 7.036009570e-02_f32,
    7.227185068e-02_f32, 7.421356838e-02_f32, 7.618538148e-02_f32, 7.818742181e-02_f32,
    8.021982031e-02_f32, 8.228270713e-02_f32, 8.437621154e-02_f32, 8.650046204e-02_f32,
    8.865558629e-02_f32, 9.084171118e-02_f32, 9.305896285e-02_f32, 9.530746663e-02_f32,
    9.758734714e-02_f32, 9.989872825e-02_f32, 1.022417331e-01_f32, 1.046164841e-01_f32,
    1.070231030e-01_f32, 1.094617108e-01_f32, 1.119324278e-01_f32, 1.144353738e-01_f32,
    1.169706678e-01_f32, 1.195384280e-01_f32, 1.221387722e-01_f32, 1.247718176e-01_f32,
    1.274376804e-01_f32, 1.301364767e-01_f32, 1.328683216e-01_f32, 1.356333297e-01_f32,
    1.384316150e-01_f32, 1.412632911e-01_f32, 1.441284709e-01_f32, 1.470272665e-01_f32,
    1.499597898e-01_f32, 1.529261520e-01_f32, 1.559264637e-01_f32, 1.589608351e-01_f32,
    1.620293756e-01_f32, 1.651321945e-01_f32, 1.682694002e-01_f32, 1.714411007e-01_f32,
    1.746474037e-01_f32, 1.778884160e-01_f32, 1.811642442e-01_f32, 1.844749945e-01_f32,
    1.878207723e-01_f32, 1.912016827e-01_f32, 1.946178304e-01_f32, 1.980693196e-01_f32,
    2.015562538e-01_f32, 2.050787364e-01_f32, 2.086368701e-01_f32, 2.122307574e-01_f32,
    2.158605001e-01_f32, 2.195261997e-01_f32, 2.232279573e-01_f32, 2.269658735e-01_f32,
    2.307400485e-01_f32, 2.345505822e-01_f32, 2.383975738e-01_f32, 2.422811225e-01_f32,
    2.462013267e-01_f32, 2.501582847e-01_f32, 2.541520943e-01_f32, 2.581828529e-01_f32,
    2.622506575e-01_f32, 2.663556048e-01_f32, 2.704977910e-01_f32, 2.746773121e-01_f32,
    2.788942635e-01_f32, 2.831487404e-01_f32, 2.874408377e-01_f32, 2.917706498e-01_f32,
    2.961382708e-01_f32, 3.005437944e-01_f32, 3.049873141e-01_f32, 3.094689228e-01_f32,
    3.139887134e-01_f32, 3.185467781e-01_f32, 3.231432091e-01_f32, 3.277780981e-01_f32,
    3.324515363e-01_f32, 3.371636150e-01_f32, 3.419144249e-01_f32, 3.467040564e-01_f32,
    3.515325995e-01_f32, 3.564001441e-01_f32, 3.613067798e-01_f32, 3.662525956e-01_f32,
    3.712376805e-01_f32, 3.762621230e-01_f32, 3.813260114e-01_f32, 3.864294338e-01_f32,
    3.915724777e-01_f32, 3.967552307e-01_f32, 4.019777798e-01_f32, 4.072402119e-01_f32,
    4.125426135e-01_f32, 4.178850708e-01_f32, 4.232676700e-01_f32, 4.286904966e-01_f32,
    4.341536362e-01_f32, 4.396571738e-01_f32, 4.452011945e-01_f32, 4.507857828e-01_f32,
    4.564110232e-01_f32, 4.620769997e-01_f32, 4.677837961e-01_f32, 4.735314961e-01_f32,
    4.793201831e-01_f32, 4.851499401e-01_f32, 4.910208498e-01_f32, 4.969329951e-01_f32,
    5.028864580e-01_f32, 5.088813209e-01_f32, 5.149176654e-01_f32, 5.209955732e-01_f32,
    5.271151257e-01_f32, 5.332764040e-01_f32, 5.394794890e-01_f32, 5.457244614e-01_f32,
    5.520114015e-01_f32, 5.583403896e-01_f32, 5.647115057e-01_f32, 5.711248295e-01_f32,
    5.775804404e-01_f32, 5.840784179e-01_f32, 5.906188409e-01_f32, 5.972017884e-01_f32,
    6.038273389e-01_f32, 6.104955708e-01_f32, 6.172065624e-01_f32, 6.239603917e-01_f32,
    6.307571363e-01_f32, 6.375968740e-01_f32, 6.444796820e-01_f32, 6.514056374e-01_f32,
    6.583748173e-01_f32, 6.653872983e-01_f32, 6.724431570e-01_f32, 6.795424696e-01_f32,
    6.866853124e-01_f32, 6.938717613e-01_f32, 7.011018919e-01_f32, 7.083757799e-01_f32,
    7.156935005e-01_f32, 7.230551289e-01_f32, 7.304607401e-01_f32, 7.379104088e-01_f32,
    7.454042095e-01_f32, 7.529422168e-01_f32, 7.605245047e-01_f32, 7.681511472e-01_f32,
    7.758222183e-01_f32, 7.835377915e-01_f32, 7.912979403e-01_f32, 7.991027380e-01_f32,
    8.069522577e-01_f32, 8.148465722e-01_f32, 8.227857544e-01_f32, 8.307698768e-01_f32,
    8.387990117e-01_f32, 8.468732315e-01_f32, 8.549926081e-01_f32, 8.631572135e-01_f32,
    8.713671192e-01_f32, 8.796223969e-01_f32, 8.879231179e-01_f32, 8.962693534e-01_f32,
    9.046611744e-01_f32, 9.130986518e-01_f32, 9.215818563e-01_f32, 9.301108584e-01_f32,
    9.386857285e-01_f32, 9.473065367e-01_f32, 9.559733532e-01_f32, 9.646862479e-01_f32,
    9.734452904e-01_f32, 9.822505503e-01_f32, 9.911020971e-01_f32, 1.000000000e+00_f32,
];

#[inline]
fn srgb_u8_to_linear(v: u8) -> f32 {
    SRGB_U8_TO_LINEAR_LUT[v as usize]
}

#[inline]
fn linear_to_srgb_u8(c: f32) -> u8 {
    let clamped = c.clamp(0.0, 1.0);
    let s = if clamped <= 0.003_130_8 {
        clamped * 12.92
    } else {
        1.055 * libm::powf(clamped, 1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

fn sample_gradient(
    stops: &[ProxyGradientStop],
    t: f32,
    spread: u8,
    interpolation: u8,
) -> ProxyColor {
    if stops.is_empty() {
        return ProxyColor {
            r: 0,
            g: 0,
            b: 0,
            a: 0,
        };
    }
    let mapped = if !t.is_finite() {
        0.0
    } else {
        match spread {
            1 => {
                // Reflect
                let m = t.rem_euclid(2.0);
                if m > 1.0 { 2.0 - m } else { m }
            }
            2 => {
                // Repeat
                t.rem_euclid(1.0)
            }
            _ => t.clamp(0.0, 1.0),
        }
    };
    if mapped <= stops[0].ratio {
        return stops[0].color;
    }
    for win in stops.windows(2) {
        let a = win[0];
        let b = win[1];
        if mapped <= b.ratio {
            let span = (b.ratio - a.ratio).max(1e-6);
            let f = ((mapped - a.ratio) / span).clamp(0.0, 1.0);
            let alpha = (f32::from(a.color.a) + (f32::from(b.color.a) - f32::from(a.color.a)) * f)
                .round() as u8;
            if interpolation == 1 {
                let lr = srgb_u8_to_linear(a.color.r)
                    + (srgb_u8_to_linear(b.color.r) - srgb_u8_to_linear(a.color.r)) * f;
                let lg = srgb_u8_to_linear(a.color.g)
                    + (srgb_u8_to_linear(b.color.g) - srgb_u8_to_linear(a.color.g)) * f;
                let lb = srgb_u8_to_linear(a.color.b)
                    + (srgb_u8_to_linear(b.color.b) - srgb_u8_to_linear(a.color.b)) * f;
                return ProxyColor {
                    r: linear_to_srgb_u8(lr),
                    g: linear_to_srgb_u8(lg),
                    b: linear_to_srgb_u8(lb),
                    a: alpha,
                };
            }
            return ProxyColor {
                r: (f32::from(a.color.r) + (f32::from(b.color.r) - f32::from(a.color.r)) * f)
                    .round() as u8,
                g: (f32::from(a.color.g) + (f32::from(b.color.g) - f32::from(a.color.g)) * f)
                    .round() as u8,
                b: (f32::from(a.color.b) + (f32::from(b.color.b) - f32::from(a.color.b)) * f)
                    .round() as u8,
                a: alpha,
            };
        }
    }
    stops[stops.len() - 1].color
}

fn sample_fill_style(
    style: &ProxyFillStyle,
    local_x: f32,
    local_y: f32,
    ct: ProxyColorTransform,
    bitmaps: &BTreeMap<u32, StoredBitmap>,
) -> (ProxyColor, bool) {
    // Returns (color, is_premultiplied)
    match style {
        ProxyFillStyle::Color { color } => (ct.apply_rgba(*color), false),
        ProxyFillStyle::LinearGradient {
            matrix,
            stops,
            spread,
            interpolation,
        } => {
            let t = if let Some(inv) = matrix.invert() {
                let (gx, _) = inv.apply(local_x, local_y);
                (gx + 819.2) / 1638.4
            } else {
                0.0
            };
            (
                ct.apply_rgba(sample_gradient(stops, t, *spread, *interpolation)),
                false,
            )
        }
        ProxyFillStyle::RadialGradient {
            matrix,
            stops,
            focal_point,
            spread,
            interpolation,
        } => {
            let t = if let Some(inv) = matrix.invert() {
                let (gx, gy) = inv.apply(local_x, local_y);
                let x = gx / 819.2;
                let y = gy / 819.2;
                let f = focal_point.clamp(-0.999, 0.999);
                let dx = x - f;
                let dy = y;
                let a = dx * dx + dy * dy;
                if a <= 1e-12 {
                    0.0
                } else {
                    // Exact unit-circle ray intersection from focal point (f, 0) through (x, y):
                    // solve |(f, 0) + s*(dx, dy)|^2 = 1 => t = 1/s = a / (-f*dx + sqrt((f*dx)^2 - a*(f^2 - 1)))
                    let b_half = f * dx;
                    let c = f * f - 1.0;
                    let disc = (b_half * b_half - a * c).max(0.0).sqrt();
                    let denom = -b_half + disc;
                    if denom > 1e-12 { a / denom } else { 1.0 }
                }
            } else {
                0.0
            };
            (
                ct.apply_rgba(sample_gradient(stops, t, *spread, *interpolation)),
                false,
            )
        }
        ProxyFillStyle::Bitmap {
            bitmap_id,
            matrix,
            is_smoothed,
            is_repeating,
        } => {
            if let Some(bmp) = bitmaps.get(bitmap_id)
                && bmp.width > 0
                && bmp.height > 0
                && let Some(inv) = matrix.invert()
            {
                let (bx, by) = inv.apply(local_x, local_y);
                let w = bmp.width as i32;
                let h = bmp.height as i32;
                let expected_len = (bmp.width as usize)
                    .saturating_mul(bmp.height as usize)
                    .saturating_mul(4);
                if bmp.rgba.len() >= expected_len {
                    let fetch = |x: i32, y: i32| -> [f32; 4] {
                        let (cx, cy) = if *is_repeating {
                            (x.rem_euclid(w), y.rem_euclid(h))
                        } else {
                            (x.clamp(0, w - 1), y.clamp(0, h - 1))
                        };
                        let off = ((cy * w + cx) as usize) * 4;
                        [
                            f32::from(bmp.rgba[off]),
                            f32::from(bmp.rgba[off + 1]),
                            f32::from(bmp.rgba[off + 2]),
                            f32::from(bmp.rgba[off + 3]),
                        ]
                    };
                    let c = if *is_smoothed {
                        let fx = bx - 0.5;
                        let fy = by - 0.5;
                        let x0 = fx.floor() as i32;
                        let y0 = fy.floor() as i32;
                        let tx = (fx - x0 as f32).clamp(0.0, 1.0);
                        let ty = (fy - y0 as f32).clamp(0.0, 1.0);
                        let c00 = fetch(x0, y0);
                        let c10 = fetch(x0 + 1, y0);
                        let c01 = fetch(x0, y0 + 1);
                        let c11 = fetch(x0 + 1, y0 + 1);
                        let w00 = (1.0 - tx) * (1.0 - ty);
                        let w10 = tx * (1.0 - ty);
                        let w01 = (1.0 - tx) * ty;
                        let w11 = tx * ty;
                        ProxyColor {
                            r: (c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11)
                                .clamp(0.0, 255.0)
                                .round() as u8,
                            g: (c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11)
                                .clamp(0.0, 255.0)
                                .round() as u8,
                            b: (c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11)
                                .clamp(0.0, 255.0)
                                .round() as u8,
                            a: (c00[3] * w00 + c10[3] * w10 + c01[3] * w01 + c11[3] * w11)
                                .clamp(0.0, 255.0)
                                .round() as u8,
                        }
                    } else {
                        let p = fetch(bx.floor() as i32, by.floor() as i32);
                        ProxyColor {
                            r: p[0] as u8,
                            g: p[1] as u8,
                            b: p[2] as u8,
                            a: p[3] as u8,
                        }
                    };
                    return (ct.apply_premul_rgba(c), true);
                }
            }
            (
                ProxyColor {
                    r: 0,
                    g: 0,
                    b: 0,
                    a: 0,
                },
                true,
            )
        }
    }
}

fn flatten_ops(ops: &[ProxyDrawOp], matrix: ProxyMatrix, close_subpaths: bool) -> Vec<Vec<(f32, f32)>> {
    let mut subpaths: Vec<Vec<(f32, f32)>> = Vec::new();
    let mut cur: Vec<(f32, f32)> = Vec::new();
    let mut pen = (0.0f32, 0.0f32);

    for &op in ops {
        match op {
            ProxyDrawOp::M { x, y } => {
                if cur.len() >= 2 {
                    if close_subpaths && cur.first() != cur.last() {
                        cur.push(cur[0]);
                    }
                    subpaths.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
                pen = (x, y);
                cur.push(matrix.apply(x, y));
            }
            ProxyDrawOp::L { x, y } => {
                if cur.is_empty() {
                    cur.push(matrix.apply(pen.0, pen.1));
                }
                pen = (x, y);
                cur.push(matrix.apply(x, y));
            }
            ProxyDrawOp::Q { cx, cy, x, y } => {
                if cur.is_empty() {
                    cur.push(matrix.apply(pen.0, pen.1));
                }
                let (x0, y0) = pen;
                const STEPS: usize = 8;
                for i in 1..=STEPS {
                    let t = (i as f32) / (STEPS as f32);
                    let u = 1.0 - t;
                    let px = u * u * x0 + 2.0 * u * t * cx + t * t * x;
                    let py = u * u * y0 + 2.0 * u * t * cy + t * t * y;
                    cur.push(matrix.apply(px, py));
                }
                pen = (x, y);
            }
            ProxyDrawOp::C {
                c1x,
                c1y,
                c2x,
                c2y,
                x,
                y,
            } => {
                if cur.is_empty() {
                    cur.push(matrix.apply(pen.0, pen.1));
                }
                let (x0, y0) = pen;
                const STEPS: usize = 10;
                for i in 1..=STEPS {
                    let t = (i as f32) / (STEPS as f32);
                    let u = 1.0 - t;
                    let px = u * u * u * x0
                        + 3.0 * u * u * t * c1x
                        + 3.0 * u * t * t * c2x
                        + t * t * t * x;
                    let py = u * u * u * y0
                        + 3.0 * u * u * t * c1y
                        + 3.0 * u * t * t * c2y
                        + t * t * t * y;
                    cur.push(matrix.apply(px, py));
                }
                pen = (x, y);
            }
        }
    }
    if cur.len() >= 2 {
        if close_subpaths && cur.first() != cur.last() {
            cur.push(cur[0]);
        }
        subpaths.push(cur);
    }
    subpaths
}

fn push_ccw_poly(out: &mut Vec<Vec<(f32, f32)>>, mut pts: Vec<(f32, f32)>) {
    if pts.len() < 3 {
        return;
    }
    let mut area2 = 0.0f32;
    for i in 0..pts.len() {
        let (x0, y0) = pts[i];
        let (x1, y1) = pts[(i + 1) % pts.len()];
        area2 += x0 * y1 - x1 * y0;
    }
    if area2.abs() < 1e-6 {
        return;
    }
    if area2 < 0.0 {
        pts.reverse();
    }
    pts.push(pts[0]);
    out.push(pts);
}

fn push_round_disk(out: &mut Vec<Vec<(f32, f32)>>, cx: f32, cy: f32, r: f32) {
    let steps = (r * 2.5).ceil().clamp(8.0, 24.0) as usize;
    let mut pts = Vec::with_capacity(steps);
    for i in 0..steps {
        let ang = (i as f32) * std::f32::consts::TAU / (steps as f32);
        pts.push((cx + r * ang.cos(), cy + r * ang.sin()));
    }
    push_ccw_poly(out, pts);
}

#[allow(clippy::too_many_arguments)]
fn expand_stroke_polygons(
    subpaths: &[Vec<(f32, f32)>],
    width: f32,
    cap: u8,
    end_cap: u8,
    join: u8,
    miter_limit: f32,
    is_closed: bool,
    allow_scale_x: bool,
    allow_scale_y: bool,
    matrix: ProxyMatrix,
) -> Vec<Vec<(f32, f32)>> {
    let mut out: Vec<Vec<(f32, f32)>> = Vec::new();
    let sx = matrix.a.hypot(matrix.b);
    let sy = matrix.c.hypot(matrix.d);
    let uniform_scale = (sx + sy) * 0.5;
    let eff_sx = if allow_scale_x { sx } else { 1.0 };
    let eff_sy = if allow_scale_y { sy } else { 1.0 };
    let is_hairline = width <= 0.0;
    let base_half_w = if is_hairline { 0.5 } else { (width * 0.5).max(0.5) };
    let seg_half_w = |nx: f32, ny: f32| -> f32 {
        if is_hairline {
            0.5
        } else if allow_scale_x && allow_scale_y {
            (width * uniform_scale * 0.5).max(0.5)
        } else if !allow_scale_x && !allow_scale_y {
            base_half_w
        } else {
            (width * 0.5 * (nx * eff_sx).hypot(ny * eff_sy)).max(0.5)
        }
    };
    let miter_lim = if miter_limit.is_finite() && miter_limit >= 1.0 {
        miter_limit
    } else {
        1.0
    };

    for sp in subpaths {
        // Deduplicate consecutive identical points
        let mut pts: Vec<(f32, f32)> = Vec::with_capacity(sp.len());
        for &p in sp {
            if let Some(&last) = pts.last()
                && (p.0 - last.0).hypot(p.1 - last.1) <= 1e-4
            {
                continue;
            }
            pts.push(p);
        }
        if pts.is_empty() {
            continue;
        }
        let closed = is_closed
            || (pts.len() >= 3
                && (pts[0].0 - pts[pts.len() - 1].0).hypot(pts[0].1 - pts[pts.len() - 1].1)
                    <= 1e-3);
        if closed && pts.len() >= 2 {
            let first = pts[0];
            let last = pts[pts.len() - 1];
            if (first.0 - last.0).hypot(first.1 - last.1) <= 1e-3 {
                pts.pop();
            }
        }
        if pts.len() < 2 {
            let (px, py) = pts[0];
            let hw = seg_half_w(1.0, 0.0);
            if cap == 1 || end_cap == 1 {
                push_round_disk(&mut out, px, py, hw);
            } else if cap == 2 || end_cap == 2 {
                push_ccw_poly(
                    &mut out,
                    vec![
                        (px - hw, py - hw),
                        (px + hw, py - hw),
                        (px + hw, py + hw),
                        (px - hw, py + hw),
                    ],
                );
            }
            continue;
        }

        let seg_count = if closed { pts.len() } else { pts.len() - 1 };
        struct SegInfo {
            p0: (f32, f32),
            p1: (f32, f32),
            tx: f32,
            ty: f32,
            nx: f32,
            ny: f32,
            hw: f32,
        }
        let mut segs: Vec<SegInfo> = Vec::with_capacity(seg_count);
        for i in 0..seg_count {
            let p0 = pts[i];
            let p1 = pts[(i + 1) % pts.len()];
            let dx = p1.0 - p0.0;
            let dy = p1.1 - p0.1;
            let len = dx.hypot(dy);
            if len <= 1e-5 {
                continue;
            }
            let tx = dx / len;
            let ty = dy / len;
            let nx = -ty;
            let ny = tx;
            let hw = seg_half_w(nx, ny);
            segs.push(SegInfo {
                p0,
                p1,
                tx,
                ty,
                nx,
                ny,
                hw,
            });
        }
        if segs.is_empty() {
            continue;
        }

        // 1. Emit segment quads (with square cap extensions on open endpoints)
        let last_seg = segs.len() - 1;
        for (i, s) in segs.iter().enumerate() {
            let ext0 = if !closed && i == 0 && cap == 2 { s.hw } else { 0.0 };
            let ext1 = if !closed && i == last_seg && end_cap == 2 {
                s.hw
            } else {
                0.0
            };
            let ax = s.p0.0 - s.tx * ext0;
            let ay = s.p0.1 - s.ty * ext0;
            let bx = s.p1.0 + s.tx * ext1;
            let by = s.p1.1 + s.ty * ext1;
            let ox = s.nx * s.hw;
            let oy = s.ny * s.hw;
            push_ccw_poly(
                &mut out,
                vec![
                    (ax + ox, ay + oy),
                    (bx + ox, by + oy),
                    (bx - ox, by - oy),
                    (ax - ox, ay - oy),
                ],
            );
        }

        // 2. Emit round caps at open endpoints
        if !closed {
            if cap == 1 {
                let s = &segs[0];
                push_round_disk(&mut out, s.p0.0, s.p0.1, s.hw);
            }
            if end_cap == 1 {
                let s = &segs[last_seg];
                push_round_disk(&mut out, s.p1.0, s.p1.1, s.hw);
            }
        }

        // 3. Emit joins between consecutive segments
        let join_count = if closed { segs.len() } else { segs.len() - 1 };
        for i in 0..join_count {
            let s0 = &segs[i];
            let s1 = &segs[(i + 1) % segs.len()];
            let v = s0.p1;
            let hw = s0.hw.max(s1.hw);
            let cross = s0.tx * s1.ty - s0.ty * s1.tx;
            let dot = s0.tx * s1.tx + s0.ty * s1.ty;
            if cross.abs() < 1e-4 {
                if dot < -0.999 && join == 1 {
                    push_round_disk(&mut out, v.0, v.1, hw);
                }
                continue;
            }
            // Outer normals point toward the outside of the bend
            let side = if cross > 0.0 { -1.0 } else { 1.0 };
            let n0 = (s0.nx * side, s0.ny * side);
            let n1 = (s1.nx * side, s1.ny * side);
            let o0 = (v.0 + n0.0 * s0.hw, v.1 + n0.1 * s0.hw);
            let o1 = (v.0 + n1.0 * s1.hw, v.1 + n1.1 * s1.hw);

            match join {
                1 => {
                    // Round join: circular fan from n0 to n1
                    let a0 = n0.1.atan2(n0.0);
                    let mut delta = n1.1.atan2(n1.0) - a0;
                    while delta > std::f32::consts::PI {
                        delta -= std::f32::consts::TAU;
                    }
                    while delta < -std::f32::consts::PI {
                        delta += std::f32::consts::TAU;
                    }
                    let arc_steps = ((delta.abs() * hw).ceil() as usize).clamp(3, 16);
                    let mut fan = Vec::with_capacity(arc_steps + 2);
                    fan.push(v);
                    for k in 0..=arc_steps {
                        let a = a0 + delta * (k as f32 / arc_steps as f32);
                        fan.push((v.0 + hw * a.cos(), v.1 + hw * a.sin()));
                    }
                    push_ccw_poly(&mut out, fan);
                }
                0 => {
                    // Miter join (falls back to bevel if miter ratio exceeds miter_limit)
                    let denom = 1.0 + n0.0 * n1.0 + n0.1 * n1.1;
                    let miter_ok = denom > 1e-6 && (2.0 / denom).sqrt() <= miter_lim;
                    if miter_ok {
                        let mx = v.0 + (n0.0 + n1.0) * (hw / denom);
                        let my = v.1 + (n0.1 + n1.1) * (hw / denom);
                        push_ccw_poly(&mut out, vec![v, o0, (mx, my), o1]);
                    } else {
                        push_ccw_poly(&mut out, vec![v, o0, o1]);
                    }
                }
                _ => {
                    // Bevel join
                    push_ccw_poly(&mut out, vec![v, o0, o1]);
                }
            }
        }
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn rasterize_polygon_scanline(
    canvas: &mut SoftCanvas<'_>,
    subpaths: &[Vec<(f32, f32)>],
    even_odd: bool,
    style: &ProxyFillStyle,
    inv_matrix: Option<ProxyMatrix>,
    ct: ProxyColorTransform,
    bitmaps: &BTreeMap<u32, StoredBitmap>,
    mode: u8,
    write_mask: Option<&mut [u8]>,
) {
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for sp in subpaths {
        for &(_, y) in sp {
            if y < min_y {
                min_y = y;
            }
            if y > max_y {
                max_y = y;
            }
        }
    }
    if !min_y.is_finite() || !max_y.is_finite() {
        return;
    }
    let y0 = (min_y.floor() as i32).max(canvas.clip_y0);
    let y1 = (max_y.ceil() as i32).min(canvas.clip_y1);
    if y0 >= y1 || canvas.clip_x0 >= canvas.clip_x1 {
        return;
    }
    let mut crossings: Vec<(f32, i32)> = Vec::new();

    if let Some(mask_buf) = write_mask {
        for y in y0..y1 {
            let py = y as f32 + 0.5;
            crossings.clear();
            for sp in subpaths {
                for edge in sp.windows(2) {
                    let (x0, ey0) = edge[0];
                    let (x1, ey1) = edge[1];
                    if (ey0 <= py && ey1 > py) || (ey1 <= py && ey0 > py) {
                        let t = (py - ey0) / (ey1 - ey0);
                        let ix = x0 + t * (x1 - x0);
                        let dir = if ey1 > ey0 { 1 } else { -1 };
                        crossings.push((ix, dir));
                    }
                }
            }
            if crossings.is_empty() {
                continue;
            }
            crossings.sort_by(|a, b| a.0.total_cmp(&b.0));

            if even_odd {
                let mut i = 0;
                while i + 1 < crossings.len() {
                    let sx0 = (crossings[i].0.ceil() as i32).max(canvas.clip_x0);
                    let sx1 = (crossings[i + 1].0.ceil() as i32).min(canvas.clip_x1);
                    for x in sx0..sx1 {
                        mask_buf[(y * canvas.width + x) as usize] = 1;
                    }
                    i += 2;
                }
            } else {
                let mut winding = 0i32;
                for win in crossings.windows(2) {
                    winding += win[0].1;
                    if winding != 0 {
                        let sx0 = (win[0].0.ceil() as i32).max(canvas.clip_x0);
                        let sx1 = (win[1].0.ceil() as i32).min(canvas.clip_x1);
                        for x in sx0..sx1 {
                            mask_buf[(y * canvas.width + x) as usize] = 1;
                        }
                    }
                }
            }
        }
        return;
    }

    // 4-subscanline analytical horizontal coverage antialiasing: keeps exact 1.0/0.0 coverage
    // on integer axis-aligned rects while rendering smooth edges on curved glyphs and shapes
    // (especially Flash 8 cacheAsBitmap / filtered buttons and text) with 1 shade/blend per pixel.
    const SUBSAMPLES: usize = 4;
    const SUB_WEIGHT: f32 = 1.0 / (SUBSAMPLES as f32);
    let clip_x0 = canvas.clip_x0;
    let clip_x1 = canvas.clip_x1;
    let clip_x0_f = clip_x0 as f32;
    let clip_x1_f = clip_x1 as f32;
    let row_len = (clip_x1 - clip_x0) as usize;
    let mut row_cov = vec![0.0f32; row_len];

    let accumulate_span = |xl: f32,
                           xr: f32,
                           row_cov: &mut [f32],
                           dirty_min: &mut usize,
                           dirty_max: &mut usize| {
        let a = xl.max(clip_x0_f);
        let b = xr.min(clip_x1_f);
        if b <= a {
            return;
        }
        let ix0 = (a.floor() as i32 - clip_x0).clamp(0, row_len as i32 - 1) as usize;
        let last_f = b.floor();
        let ix1 = (last_f as i32 - clip_x0).clamp(0, row_len as i32) as usize;
        if ix0 < *dirty_min {
            *dirty_min = ix0;
        }
        if ix0 == ix1 {
            row_cov[ix0] += (b - a) * SUB_WEIGHT;
            if ix0 + 1 > *dirty_max {
                *dirty_max = ix0 + 1;
            }
        } else {
            let left_cov = ((clip_x0 + ix0 as i32 + 1) as f32 - a).clamp(0.0, 1.0);
            row_cov[ix0] += left_cov * SUB_WEIGHT;
            let mid_end = ix1.min(row_len);
            for c in &mut row_cov[(ix0 + 1)..mid_end] {
                *c += SUB_WEIGHT;
            }
            if ix1 < row_len {
                let right_cov = (b - last_f).clamp(0.0, 1.0);
                if right_cov > 0.0 {
                    row_cov[ix1] += right_cov * SUB_WEIGHT;
                    if ix1 + 1 > *dirty_max {
                        *dirty_max = ix1 + 1;
                    }
                    return;
                }
            }
            if mid_end > *dirty_max {
                *dirty_max = mid_end;
            }
        }
    };

    for y in y0..y1 {
        let mut dirty_min = row_len;
        let mut dirty_max = 0usize;
        for sub in 0..SUBSAMPLES {
            let py = y as f32 + (sub as f32 + 0.5) * SUB_WEIGHT;
            crossings.clear();
            for sp in subpaths {
                for edge in sp.windows(2) {
                    let (x0, ey0) = edge[0];
                    let (x1, ey1) = edge[1];
                    if (ey0 <= py && ey1 > py) || (ey1 <= py && ey0 > py) {
                        let t = (py - ey0) / (ey1 - ey0);
                        let ix = x0 + t * (x1 - x0);
                        let dir = if ey1 > ey0 { 1 } else { -1 };
                        crossings.push((ix, dir));
                    }
                }
            }
            if crossings.is_empty() {
                continue;
            }
            crossings.sort_by(|a, b| a.0.total_cmp(&b.0));

            if even_odd {
                let mut i = 0;
                while i + 1 < crossings.len() {
                    accumulate_span(
                        crossings[i].0,
                        crossings[i + 1].0,
                        &mut row_cov,
                        &mut dirty_min,
                        &mut dirty_max,
                    );
                    i += 2;
                }
            } else {
                let mut winding = 0i32;
                for win in crossings.windows(2) {
                    winding += win[0].1;
                    if winding != 0 {
                        accumulate_span(
                            win[0].0,
                            win[1].0,
                            &mut row_cov,
                            &mut dirty_min,
                            &mut dirty_max,
                        );
                    }
                }
            }
        }
        if dirty_min >= dirty_max {
            continue;
        }
        let py_center = y as f32 + 0.5;
        for (offset, slot) in row_cov[dirty_min..dirty_max].iter_mut().enumerate() {
            let cov = *slot;
            *slot = 0.0;
            if cov <= 0.0 {
                continue;
            }
            let x = clip_x0 + (dirty_min + offset) as i32;
            let (lx, ly) = inv_matrix
                .map(|inv| inv.apply(x as f32 + 0.5, py_center))
                .unwrap_or((x as f32 + 0.5, py_center));
            let (col, is_premul) = sample_fill_style(style, lx, ly, ct, bitmaps);
            let cov = cov.min(1.0);
            if cov >= 0.9999 {
                if is_premul {
                    canvas.blend_premul(x, y, col.r, col.g, col.b, col.a, mode);
                } else {
                    canvas.blend_straight(x, y, col.r, col.g, col.b, col.a, mode);
                }
            } else if is_premul {
                let r = (f32::from(col.r) * cov).round() as u8;
                let g = (f32::from(col.g) * cov).round() as u8;
                let b = (f32::from(col.b) * cov).round() as u8;
                let a = (f32::from(col.a) * cov).round() as u8;
                if a > 0 || r > 0 || g > 0 || b > 0 {
                    canvas.blend_premul(x, y, r, g, b, a, mode);
                }
            } else {
                let a = (f32::from(col.a) * cov).round() as u8;
                if a > 0 {
                    canvas.blend_straight(x, y, col.r, col.g, col.b, a, mode);
                }
            }
        }
    }
}

enum SoftMaskFrame {
    Capturing {
        prev_mask: Option<Vec<u8>>,
        buf: Vec<u8>,
    },
    Active {
        prev_mask: Option<Vec<u8>>,
    },
    Clearing {
        prev_mask: Option<Vec<u8>>,
    },
    NestedSuppressed,
}

const MAX_OFFSCREEN_DEPTH: usize = 8;
const MAX_OFFSCREEN_SCRATCH_BYTES: usize = 64 * 1024 * 1024;

fn rasterize_commands(
    canvas: &mut SoftCanvas<'_>,
    commands: &[ProxyCommand],
    shapes: &BTreeMap<u32, StoredShape>,
    bitmaps: &BTreeMap<u32, StoredBitmap>,
    parent_matrix: ProxyMatrix,
    blend_mode: u8,
) {
    let mut scratch_used = 0usize;
    rasterize_commands_inner(
        canvas,
        commands,
        shapes,
        bitmaps,
        parent_matrix,
        blend_mode,
        0,
        &mut scratch_used,
    );
}

#[allow(clippy::too_many_arguments)]
fn rasterize_commands_inner(
    canvas: &mut SoftCanvas<'_>,
    commands: &[ProxyCommand],
    shapes: &BTreeMap<u32, StoredShape>,
    bitmaps: &BTreeMap<u32, StoredBitmap>,
    parent_matrix: ProxyMatrix,
    blend_mode: u8,
    depth: usize,
    scratch_used: &mut usize,
) {
    let mut mask_stack: Vec<SoftMaskFrame> = Vec::new();

    for cmd in commands {
        let is_suppressed = matches!(
            mask_stack.last(),
            Some(SoftMaskFrame::Clearing { .. } | SoftMaskFrame::NestedSuppressed)
        );
        match cmd {
            ProxyCommand::PushMask => {
                if is_suppressed
                    || matches!(mask_stack.last(), Some(SoftMaskFrame::Capturing { .. }))
                {
                    mask_stack.push(SoftMaskFrame::NestedSuppressed);
                } else {
                    let prev_mask = canvas.mask.clone();
                    let buf = vec![0u8; (canvas.width * canvas.height) as usize];
                    mask_stack.push(SoftMaskFrame::Capturing { prev_mask, buf });
                }
            }
            ProxyCommand::ActivateMask => {
                if matches!(mask_stack.last(), Some(SoftMaskFrame::Capturing { .. }))
                    && let Some(SoftMaskFrame::Capturing { prev_mask, mut buf }) = mask_stack.pop()
                {
                    if let Some(existing) = &prev_mask {
                        for (m, &e) in buf.iter_mut().zip(existing.iter()) {
                            *m &= e;
                        }
                    }
                    canvas.mask = Some(buf);
                    mask_stack.push(SoftMaskFrame::Active { prev_mask });
                }
            }
            ProxyCommand::DeactivateMask => {
                if matches!(mask_stack.last(), Some(SoftMaskFrame::Active { .. }))
                    && let Some(SoftMaskFrame::Active { prev_mask }) = mask_stack.pop()
                {
                    mask_stack.push(SoftMaskFrame::Clearing { prev_mask });
                }
            }
            ProxyCommand::PopMask => {
                if let Some(frame) = mask_stack.pop() {
                    match frame {
                        SoftMaskFrame::Capturing { prev_mask, .. }
                        | SoftMaskFrame::Active { prev_mask }
                        | SoftMaskFrame::Clearing { prev_mask } => {
                            canvas.mask = prev_mask;
                        }
                        SoftMaskFrame::NestedSuppressed => {}
                    }
                }
            }
            _ if is_suppressed => {
                // Skip stencil-decrement mask teardown geometry between DeactivateMask and PopMask.
            }
            ProxyCommand::DrawRect { color, matrix } => {
                let m = parent_matrix.mul(*matrix);
                if let Some(SoftMaskFrame::Capturing { buf: mask_buf, .. }) = mask_stack.last_mut() {
                    let quad = vec![vec![
                        m.apply(0.0, 0.0),
                        m.apply(1.0, 0.0),
                        m.apply(1.0, 1.0),
                        m.apply(0.0, 1.0),
                        m.apply(0.0, 0.0),
                    ]];
                    rasterize_polygon_scanline(
                        canvas,
                        &quad,
                        false,
                        &ProxyFillStyle::Color { color: *color },
                        None,
                        ProxyColorTransform::identity(),
                        bitmaps,
                        blend_mode,
                        Some(mask_buf),
                    );
                } else {
                    canvas.fill_quad_solid(m, *color, blend_mode);
                }
            }
            ProxyCommand::DrawLine { color, matrix } => {
                if !matches!(mask_stack.last(), Some(SoftMaskFrame::Capturing { .. })) {
                    let m = parent_matrix.mul(*matrix);
                    let (x0, y0) = m.apply(0.0, 0.0);
                    let (x1, y1) = m.apply(1.0, 0.0);
                    canvas.draw_segment(x0, y0, x1, y1, 0.5, *color, false, blend_mode);
                }
            }
            ProxyCommand::DrawLineRect { color, matrix } => {
                if !matches!(mask_stack.last(), Some(SoftMaskFrame::Capturing { .. })) {
                    let m = parent_matrix.mul(*matrix);
                    let p0 = m.apply(0.0, 0.0);
                    let p1 = m.apply(1.0, 0.0);
                    let p2 = m.apply(1.0, 1.0);
                    let p3 = m.apply(0.0, 1.0);
                    canvas.draw_segment(p0.0, p0.1, p1.0, p1.1, 0.5, *color, false, blend_mode);
                    canvas.draw_segment(p1.0, p1.1, p2.0, p2.1, 0.5, *color, false, blend_mode);
                    canvas.draw_segment(p2.0, p2.1, p3.0, p3.1, 0.5, *color, false, blend_mode);
                    canvas.draw_segment(p3.0, p3.1, p0.0, p0.1, 0.5, *color, false, blend_mode);
                }
            }
            ProxyCommand::RenderBitmap {
                bitmap_id,
                matrix,
                color_transform,
                smoothing,
                pixel_snapping: _,
                region,
            } => {
                let Some(src) = bitmaps.get(bitmap_id) else {
                    continue;
                };
                if src.width == 0 || src.height == 0 {
                    continue;
                }
                let [rx0, ry0, rx1, ry1] = *region;
                let rw = if rx1 > rx0 { rx1 - rx0 } else { src.width };
                let rh = if ry1 > ry0 { ry1 - ry0 } else { src.height };
                let m = parent_matrix.mul(*matrix);
                let Some(inv) = m.invert() else {
                    continue;
                };
                let corners = [
                    m.apply(0.0, 0.0),
                    m.apply(rw as f32, 0.0),
                    m.apply(0.0, rh as f32),
                    m.apply(rw as f32, rh as f32),
                ];
                let min_x = (corners
                    .iter()
                    .map(|c| c.0)
                    .fold(f32::INFINITY, f32::min)
                    .floor() as i32)
                    .max(canvas.clip_x0);
                let max_x = (corners
                    .iter()
                    .map(|c| c.0)
                    .fold(f32::NEG_INFINITY, f32::max)
                    .ceil() as i32)
                    .min(canvas.clip_x1);
                let min_y = (corners
                    .iter()
                    .map(|c| c.1)
                    .fold(f32::INFINITY, f32::min)
                    .floor() as i32)
                    .max(canvas.clip_y0);
                let max_y = (corners
                    .iter()
                    .map(|c| c.1)
                    .fold(f32::NEG_INFINITY, f32::max)
                    .ceil() as i32)
                    .min(canvas.clip_y1);

                let sw = src.width as i32;
                let sh = src.height as i32;
                let reg_x0 = (rx0 as i32).clamp(0, sw - 1);
                let reg_y0 = (ry0 as i32).clamp(0, sh - 1);
                let reg_x1 = ((rx0 + rw) as i32 - 1).clamp(reg_x0, sw - 1);
                let reg_y1 = ((ry0 + rh) as i32 - 1).clamp(reg_y0, sh - 1);
                let ct = *color_transform;

                for y in min_y..max_y {
                    let py = y as f32 + 0.5;
                    for x in min_x..max_x {
                        let px = x as f32 + 0.5;
                        let (u, v) = inv.apply(px, py);
                        if u < 0.0 || v < 0.0 || u >= rw as f32 || v >= rh as f32 {
                            continue;
                        }
                        if let Some(SoftMaskFrame::Capturing { buf: mask_buf, .. }) =
                            mask_stack.last_mut()
                        {
                            mask_buf[(y * canvas.width + x) as usize] = 1;
                            continue;
                        }
                        let sx_f = u + rx0 as f32;
                        let sy_f = v + ry0 as f32;
                        let (r, g, b, a) = if *smoothing {
                            let x0 = (sx_f - 0.5).floor() as i32;
                            let y0 = (sy_f - 0.5).floor() as i32;
                            let fx = ((sx_f - 0.5) - x0 as f32).clamp(0.0, 1.0);
                            let fy = ((sy_f - 0.5) - y0 as f32).clamp(0.0, 1.0);
                            let sample = |ix: i32, iy: i32| -> [f32; 4] {
                                let cx = ix.clamp(reg_x0, reg_x1);
                                let cy = iy.clamp(reg_y0, reg_y1);
                                let o = ((cy * sw + cx) as usize) * 4;
                                [
                                    f32::from(src.rgba[o]),
                                    f32::from(src.rgba[o + 1]),
                                    f32::from(src.rgba[o + 2]),
                                    f32::from(src.rgba[o + 3]),
                                ]
                            };
                            let c00 = sample(x0, y0);
                            let c10 = sample(x0 + 1, y0);
                            let c01 = sample(x0, y0 + 1);
                            let c11 = sample(x0 + 1, y0 + 1);
                            let mut ch = [0u8; 4];
                            for (i, dst_c) in ch.iter_mut().enumerate() {
                                let top = c00[i] + (c10[i] - c00[i]) * fx;
                                let bot = c01[i] + (c11[i] - c01[i]) * fx;
                                *dst_c = (top + (bot - top) * fy).clamp(0.0, 255.0).round() as u8;
                            }
                            (ch[0], ch[1], ch[2], ch[3])
                        } else {
                            let sx = (sx_f.floor() as i32).clamp(reg_x0, reg_x1);
                            let sy = (sy_f.floor() as i32).clamp(reg_y0, reg_y1);
                            let off = ((sy * sw + sx) as usize) * 4;
                            (
                                src.rgba[off],
                                src.rgba[off + 1],
                                src.rgba[off + 2],
                                src.rgba[off + 3],
                            )
                        };
                        let c = ct.apply_premul_rgba(ProxyColor { r, g, b, a });
                        canvas.blend_premul(x, y, c.r, c.g, c.b, c.a, blend_mode);
                    }
                }
            }
            ProxyCommand::RenderShape {
                shape_id,
                matrix,
                color_transform,
            } => {
                let Some(shape) = shapes.get(shape_id) else {
                    continue;
                };
                let m = parent_matrix.mul(*matrix);
                let inv = m.invert();

                for path in &shape.paths {
                    match path {
                        ProxyDrawPath::Fill {
                            style,
                            even_odd,
                            ops,
                        } => {
                            let subpaths = flatten_ops(ops, m, true);
                            let mask_buf = match mask_stack.last_mut() {
                                Some(SoftMaskFrame::Capturing { buf, .. }) => Some(buf.as_mut_slice()),
                                _ => None,
                            };
                            rasterize_polygon_scanline(
                                canvas,
                                &subpaths,
                                *even_odd,
                                style,
                                inv,
                                *color_transform,
                                bitmaps,
                                blend_mode,
                                mask_buf,
                            );
                        }
                        ProxyDrawPath::Stroke {
                            width,
                            cap,
                            end_cap,
                            join,
                            miter_limit,
                            style,
                            is_closed,
                            allow_scale_x,
                            allow_scale_y,
                            ops,
                            ..
                        } => {
                            if matches!(mask_stack.last(), Some(SoftMaskFrame::Capturing { .. })) {
                                continue;
                            }
                            let subpaths = flatten_ops(ops, m, *is_closed);
                            let stroke_polys = expand_stroke_polygons(
                                &subpaths,
                                *width,
                                *cap,
                                *end_cap,
                                *join,
                                *miter_limit,
                                *is_closed,
                                *allow_scale_x,
                                *allow_scale_y,
                                m,
                            );
                            if !stroke_polys.is_empty() {
                                rasterize_polygon_scanline(
                                    canvas,
                                    &stroke_polys,
                                    false,
                                    style,
                                    inv,
                                    *color_transform,
                                    bitmaps,
                                    blend_mode,
                                    None,
                                );
                            }
                        }
                    }
                }
            }
            ProxyCommand::Blend { mode, commands } => {
                if *mode == BlendMode::Normal as u8 {
                    if depth < MAX_OFFSCREEN_DEPTH {
                        rasterize_commands_inner(
                            canvas,
                            commands,
                            shapes,
                            bitmaps,
                            parent_matrix,
                            blend_mode,
                            depth + 1,
                            scratch_used,
                        );
                    }
                } else {
                    // Flash/wgpu isolates every non-Normal blend group into an offscreen surface
                    // rendered with Normal, then composites the group once onto the parent canvas.
                    let len = (canvas.width as usize)
                        .saturating_mul(canvas.height as usize)
                        .saturating_mul(4);
                    if depth >= MAX_OFFSCREEN_DEPTH
                        || scratch_used.saturating_add(len) > MAX_OFFSCREEN_SCRATCH_BYTES
                    {
                        continue;
                    }
                    *scratch_used += len;
                    let bounds =
                        PixelRegion::for_whole_size(canvas.width as u32, canvas.height as u32);
                    let mut layer_buf = vec![0u8; len];
                    {
                        let mut layer_canvas = SoftCanvas::new(
                            canvas.width as u32,
                            canvas.height as u32,
                            bounds,
                            &mut layer_buf,
                        );
                        rasterize_commands_inner(
                            &mut layer_canvas,
                            commands,
                            shapes,
                            bitmaps,
                            parent_matrix,
                            BlendMode::Normal as u8,
                            depth + 1,
                            scratch_used,
                        );
                    }
                    let composite_mode = if *mode == BlendMode::Layer as u8 {
                        blend_mode
                    } else {
                        *mode
                    };
                    for y in canvas.clip_y0..canvas.clip_y1 {
                        for x in canvas.clip_x0..canvas.clip_x1 {
                            let off = ((y * canvas.width + x) as usize) * 4;
                            let a = layer_buf[off + 3];
                            if a > 0 || composite_mode == BlendMode::Alpha as u8 {
                                canvas.blend_premul(
                                    x,
                                    y,
                                    layer_buf[off],
                                    layer_buf[off + 1],
                                    layer_buf[off + 2],
                                    a,
                                    composite_mode,
                                );
                            }
                        }
                    }
                    *scratch_used = scratch_used.saturating_sub(len);
                }
            }
            ProxyCommand::RenderAlphaMask { maskee, mask } => {
                let len = (canvas.width as usize)
                    .saturating_mul(canvas.height as usize)
                    .saturating_mul(4);
                let needed = len.saturating_mul(2);
                if depth >= MAX_OFFSCREEN_DEPTH
                    || scratch_used.saturating_add(needed) > MAX_OFFSCREEN_SCRATCH_BYTES
                {
                    continue;
                }
                *scratch_used += needed;
                let bounds = PixelRegion::for_whole_size(canvas.width as u32, canvas.height as u32);
                let mut maskee_buf = vec![0u8; len];
                let mut mask_buf = vec![0u8; len];
                {
                    let mut c1 =
                        SoftCanvas::new(canvas.width as u32, canvas.height as u32, bounds, &mut maskee_buf);
                    rasterize_commands_inner(
                        &mut c1,
                        maskee,
                        shapes,
                        bitmaps,
                        parent_matrix,
                        BlendMode::Normal as u8,
                        depth + 1,
                        scratch_used,
                    );
                }
                {
                    let mut c2 =
                        SoftCanvas::new(canvas.width as u32, canvas.height as u32, bounds, &mut mask_buf);
                    rasterize_commands_inner(
                        &mut c2,
                        mask,
                        shapes,
                        bitmaps,
                        parent_matrix,
                        BlendMode::Normal as u8,
                        depth + 1,
                        scratch_used,
                    );
                }
                for y in canvas.clip_y0..canvas.clip_y1 {
                    for x in canvas.clip_x0..canvas.clip_x1 {
                        let off = ((y * canvas.width + x) as usize) * 4;
                        let ma = f32::from(mask_buf[off + 3]) / 255.0;
                        if ma > 0.0 {
                            let r = (f32::from(maskee_buf[off]) * ma).round() as u8;
                            let g = (f32::from(maskee_buf[off + 1]) * ma).round() as u8;
                            let b = (f32::from(maskee_buf[off + 2]) * ma).round() as u8;
                            let a = (f32::from(maskee_buf[off + 3]) * ma).round() as u8;
                            canvas.blend_premul(x, y, r, g, b, a, blend_mode);
                        }
                    }
                }
                *scratch_used = scratch_used.saturating_sub(needed);
            }
        }
    }
}


// ============================================================================
// Deterministic CPU Flash 8 Filters (Blur, Glow, DropShadow, ColorMatrix)
// ============================================================================

/// Fast O(W*H) separable 1D box blur pass on an RGBA f32 buffer (values in 0..=255),
/// supporting fractional Flash blur widths with zero out-of-bounds padding.
fn box_blur_rgba_1d(
    src: &[f32],
    dst: &mut [f32],
    width: usize,
    height: usize,
    blur_size: f32,
    horizontal: bool,
) {
    if blur_size <= 1.0 || width == 0 || height == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let half = (blur_size - 1.0) * 0.5;
    let r = half.floor().max(0.0) as isize;
    let frac = (half - (r as f32)).clamp(0.0, 1.0);
    let inv_w = 1.0 / blur_size;

    let (outer, inner) = if horizontal {
        (height, width)
    } else {
        (width, height)
    };
    let mut p0 = vec![0.0f32; inner + 1];
    let mut p1 = vec![0.0f32; inner + 1];
    let mut p2 = vec![0.0f32; inner + 1];
    let mut p3 = vec![0.0f32; inner + 1];

    for o in 0..outer {
        p0[0] = 0.0;
        p1[0] = 0.0;
        p2[0] = 0.0;
        p3[0] = 0.0;
        for i in 0..inner {
            let idx = if horizontal {
                (o * width + i) * 4
            } else {
                (i * width + o) * 4
            };
            p0[i + 1] = p0[i] + src[idx];
            p1[i + 1] = p1[i] + src[idx + 1];
            p2[i + 1] = p2[i] + src[idx + 2];
            p3[i + 1] = p3[i] + src[idx + 3];
        }
        let max_i = (inner as isize) - 1;
        let first_idx = if horizontal {
            (o * width) * 4
        } else {
            o * 4
        };
        let last_idx = if horizontal {
            (o * width + (inner - 1)) * 4
        } else {
            ((inner - 1) * width + o) * 4
        };
        for i in 0..inner {
            let ii = i as isize;
            let lo_raw = ii - r;
            let hi_raw = ii + r;
            let lo = lo_raw.max(0) as usize;
            let hi = hi_raw.min(max_i) as usize;
            let mut s0 = p0[hi + 1] - p0[lo];
            let mut s1 = p1[hi + 1] - p1[lo];
            let mut s2 = p2[hi + 1] - p2[lo];
            let mut s3 = p3[hi + 1] - p3[lo];
            // Match wgpu's clamp_linear (AddressMode::ClampToEdge) at texture borders.
            if lo_raw < 0 {
                let n = (-lo_raw) as f32;
                s0 += src[first_idx] * n;
                s1 += src[first_idx + 1] * n;
                s2 += src[first_idx + 2] * n;
                s3 += src[first_idx + 3] * n;
            }
            if hi_raw > max_i {
                let n = (hi_raw - max_i) as f32;
                s0 += src[last_idx] * n;
                s1 += src[last_idx + 1] * n;
                s2 += src[last_idx + 2] * n;
                s3 += src[last_idx + 3] * n;
            }
            if frac > 0.0 {
                let li = (ii - r - 1).clamp(0, max_i) as usize;
                let lidx = if horizontal {
                    (o * width + li) * 4
                } else {
                    (li * width + o) * 4
                };
                s0 += src[lidx] * frac;
                s1 += src[lidx + 1] * frac;
                s2 += src[lidx + 2] * frac;
                s3 += src[lidx + 3] * frac;
                let ri = (ii + r + 1).clamp(0, max_i) as usize;
                let ridx = if horizontal {
                    (o * width + ri) * 4
                } else {
                    (ri * width + o) * 4
                };
                s0 += src[ridx] * frac;
                s1 += src[ridx + 1] * frac;
                s2 += src[ridx + 2] * frac;
                s3 += src[ridx + 3] * frac;
            }
            let didx = if horizontal {
                (o * width + i) * 4
            } else {
                (i * width + o) * 4
            };
            dst[didx] = s0 * inv_w;
            dst[didx + 1] = s1 * inv_w;
            dst[didx + 2] = s2 * inv_w;
            dst[didx + 3] = s3 * inv_w;
        }
    }
}

/// Fast O(W*H) separable 1D box blur pass on a single-channel alpha f32 buffer (values in 0..=1).
fn box_blur_alpha_1d(
    src: &[f32],
    dst: &mut [f32],
    width: usize,
    height: usize,
    blur_size: f32,
    horizontal: bool,
) {
    if blur_size <= 1.0 || width == 0 || height == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let half = (blur_size - 1.0) * 0.5;
    let r = half.floor().max(0.0) as isize;
    let frac = (half - (r as f32)).clamp(0.0, 1.0);
    let inv_w = 1.0 / blur_size;

    let (outer, inner) = if horizontal {
        (height, width)
    } else {
        (width, height)
    };
    let mut prefix = vec![0.0f32; inner + 1];

    for o in 0..outer {
        prefix[0] = 0.0;
        for i in 0..inner {
            let idx = if horizontal {
                o * width + i
            } else {
                i * width + o
            };
            prefix[i + 1] = prefix[i] + src[idx];
        }
        let max_i = (inner as isize) - 1;
        let first_idx = if horizontal { o * width } else { o };
        let last_idx = if horizontal {
            o * width + (inner - 1)
        } else {
            (inner - 1) * width + o
        };
        for i in 0..inner {
            let ii = i as isize;
            let lo_raw = ii - r;
            let hi_raw = ii + r;
            let lo = lo_raw.max(0) as usize;
            let hi = hi_raw.min(max_i) as usize;
            let mut sum = prefix[hi + 1] - prefix[lo];
            // Match wgpu's clamp_linear (AddressMode::ClampToEdge) at texture borders.
            if lo_raw < 0 {
                sum += src[first_idx] * ((-lo_raw) as f32);
            }
            if hi_raw > max_i {
                sum += src[last_idx] * ((hi_raw - max_i) as f32);
            }
            if frac > 0.0 {
                let li = (ii - r - 1).clamp(0, max_i) as usize;
                let lidx = if horizontal {
                    o * width + li
                } else {
                    li * width + o
                };
                sum += src[lidx] * frac;
                let ri = (ii + r + 1).clamp(0, max_i) as usize;
                let ridx = if horizontal {
                    o * width + ri
                } else {
                    ri * width + o
                };
                sum += src[ridx] * frac;
            }
            let didx = if horizontal {
                o * width + i
            } else {
                i * width + o
            };
            dst[didx] = sum * inv_w;
        }
    }
}

#[inline]
fn sample_alpha_bilinear(alpha: &[f32], width: usize, height: usize, x: f32, y: f32) -> f32 {
    if x < 0.0 || y < 0.0 || x > (width.saturating_sub(1) as f32) || y > (height.saturating_sub(1) as f32) {
        return 0.0;
    }
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let fx = x - (x0 as f32);
    let fy = y - (y0 as f32);
    let a00 = alpha[y0 * width + x0];
    let a10 = alpha[y0 * width + x1];
    let a01 = alpha[y1 * width + x0];
    let a11 = alpha[y1 * width + x1];
    let top = a00 + (a10 - a00) * fx;
    let bot = a01 + (a11 - a01) * fx;
    top + (bot - top) * fy
}

fn apply_blur_filter_cpu(width: usize, height: usize, rgba: &mut [u8], blur: &swf::BlurFilter) {
    let passes = blur.num_passes().min(15) as usize;
    let bx = blur.blur_x.to_f32().clamp(0.0, 255.0);
    let by = blur.blur_y.to_f32().clamp(0.0, 255.0);
    if passes == 0 || (bx <= 1.0 && by <= 1.0) {
        return;
    }
    let mut a: Vec<f32> = rgba.iter().map(|&b| f32::from(b)).collect();
    let mut b = vec![0.0f32; a.len()];
    for _ in 0..passes {
        if bx > 1.0 {
            box_blur_rgba_1d(&a, &mut b, width, height, bx, true);
            std::mem::swap(&mut a, &mut b);
        }
        if by > 1.0 {
            box_blur_rgba_1d(&a, &mut b, width, height, by, false);
            std::mem::swap(&mut a, &mut b);
        }
    }
    for (dst, &val) in rgba.iter_mut().zip(a.iter()) {
        *dst = val.clamp(0.0, 255.0).round() as u8;
    }
}

fn apply_glow_like_filter_cpu(
    width: usize,
    height: usize,
    rgba: &mut [u8],
    glow: &swf::GlowFilter,
    offset_x: f32,
    offset_y: f32,
) {
    let passes = glow.num_passes().min(15) as usize;
    let bx = glow.blur_x.to_f32().clamp(0.0, 255.0);
    let by = glow.blur_y.to_f32().clamp(0.0, 255.0);
    let px_count = width * height;
    let mut alpha_a = vec![0.0f32; px_count];
    for (i, px) in rgba.as_chunks::<4>().0.iter().enumerate() {
        alpha_a[i] = f32::from(px[3]) / 255.0;
    }
    if passes > 0 && (bx > 1.0 || by > 1.0) {
        let mut alpha_b = vec![0.0f32; px_count];
        for _ in 0..passes {
            if bx > 1.0 {
                box_blur_alpha_1d(&alpha_a, &mut alpha_b, width, height, bx, true);
                std::mem::swap(&mut alpha_a, &mut alpha_b);
            }
            if by > 1.0 {
                box_blur_alpha_1d(&alpha_a, &mut alpha_b, width, height, by, false);
                std::mem::swap(&mut alpha_a, &mut alpha_b);
            }
        }
    }

    let c_r = f32::from(glow.color.r) / 255.0;
    let c_g = f32::from(glow.color.g) / 255.0;
    let c_b = f32::from(glow.color.b) / 255.0;
    let c_a = f32::from(glow.color.a) / 255.0;
    let strength = glow.strength.to_f32().max(0.0);
    let inner = glow.is_inner();
    let knockout = glow.is_knockout();
    let composite_source = glow.composite_source();
    let has_offset = offset_x.abs() > 1e-4 || offset_y.abs() > 1e-4;

    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            let blur_val = if has_offset {
                sample_alpha_bilinear(&alpha_a, width, height, (x as f32) + offset_x, (y as f32) + offset_y)
            } else {
                alpha_a[idx]
            };
            let off = idx * 4;
            let dest_r = f32::from(rgba[off]) / 255.0;
            let dest_g = f32::from(rgba[off + 1]) / 255.0;
            let dest_b = f32::from(rgba[off + 2]) / 255.0;
            let dest_a = f32::from(rgba[off + 3]) / 255.0;

            let (out_r, out_g, out_b, out_a) = if inner {
                let alpha = c_a * ((1.0 - blur_val) * strength).clamp(0.0, 1.0);
                let f = alpha * dest_a;
                if knockout || !composite_source {
                    (c_r * f, c_g * f, c_b * f, f)
                } else {
                    let inv = 1.0 - alpha;
                    (
                        c_r * f + dest_r * inv,
                        c_g * f + dest_g * inv,
                        c_b * f + dest_b * inv,
                        f + dest_a * inv,
                    )
                }
            } else {
                let alpha = c_a * (blur_val * strength).clamp(0.0, 1.0);
                if knockout {
                    let f = alpha * (1.0 - dest_a);
                    (c_r * f, c_g * f, c_b * f, f)
                } else if composite_source {
                    let f = alpha * (1.0 - dest_a);
                    (
                        c_r * f + dest_r,
                        c_g * f + dest_g,
                        c_b * f + dest_b,
                        f + dest_a,
                    )
                } else {
                    (c_r * alpha, c_g * alpha, c_b * alpha, alpha)
                }
            };

            rgba[off] = (out_r.clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba[off + 1] = (out_g.clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba[off + 2] = (out_b.clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba[off + 3] = (out_a.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
}

fn apply_color_matrix_filter_cpu(rgba: &mut [u8], cm: &swf::ColorMatrixFilter) {
    if cm.impotent() {
        return;
    }
    let m = &cm.matrix;
    for px in rgba.as_chunks_mut::<4>().0 {
        let sa = f32::from(px[3]) / 255.0;
        let (sr, sg, sb) = if sa > 0.0 {
            (
                (f32::from(px[0]) / 255.0) / sa,
                (f32::from(px[1]) / 255.0) / sa,
                (f32::from(px[2]) / 255.0) / sa,
            )
        } else {
            (0.0, 0.0, 0.0)
        };
        let nr = (m[0] * sr + m[1] * sg + m[2] * sb + m[3] * sa + m[4] / 255.0).clamp(0.0, 1.0);
        let ng = (m[5] * sr + m[6] * sg + m[7] * sb + m[8] * sa + m[9] / 255.0).clamp(0.0, 1.0);
        let nb = (m[10] * sr + m[11] * sg + m[12] * sb + m[13] * sa + m[14] / 255.0).clamp(0.0, 1.0);
        let na = (m[15] * sr + m[16] * sg + m[17] * sb + m[18] * sa + m[19] / 255.0).clamp(0.0, 1.0);
        px[0] = (nr * na * 255.0).round() as u8;
        px[1] = (ng * na * 255.0).round() as u8;
        px[2] = (nb * na * 255.0).round() as u8;
        px[3] = (na * 255.0).round() as u8;
    }
}

fn apply_bevel_filter_cpu(width: usize, height: usize, rgba: &mut [u8], bevel: &swf::BevelFilter) {
    let passes = bevel.num_passes().min(15) as usize;
    let bx = bevel.blur_x.to_f32().clamp(0.0, 255.0);
    let by = bevel.blur_y.to_f32().clamp(0.0, 255.0);
    let px_count = width * height;
    let mut alpha_a = vec![0.0f32; px_count];
    for (i, px) in rgba.as_chunks::<4>().0.iter().enumerate() {
        alpha_a[i] = f32::from(px[3]) / 255.0;
    }
    if passes > 0 && (bx > 1.0 || by > 1.0) {
        let mut alpha_b = vec![0.0f32; px_count];
        for _ in 0..passes {
            if bx > 1.0 {
                box_blur_alpha_1d(&alpha_a, &mut alpha_b, width, height, bx, true);
                std::mem::swap(&mut alpha_a, &mut alpha_b);
            }
            if by > 1.0 {
                box_blur_alpha_1d(&alpha_a, &mut alpha_b, width, height, by, false);
                std::mem::swap(&mut alpha_a, &mut alpha_b);
            }
        }
    }

    let distance = bevel.distance.to_f32();
    let angle = bevel.angle.to_f32();
    let ox = libm::cosf(angle) * distance;
    let oy = libm::sinf(angle) * distance;
    let strength = bevel.strength.to_f32().max(0.0);
    let ha = f32::from(bevel.highlight_color.a) / 255.0;
    let hr = (f32::from(bevel.highlight_color.r) / 255.0) * ha;
    let hg = (f32::from(bevel.highlight_color.g) / 255.0) * ha;
    let hb = (f32::from(bevel.highlight_color.b) / 255.0) * ha;
    let sa = f32::from(bevel.shadow_color.a) / 255.0;
    let sr = (f32::from(bevel.shadow_color.r) / 255.0) * sa;
    let sg = (f32::from(bevel.shadow_color.g) / 255.0) * sa;
    let sb = (f32::from(bevel.shadow_color.b) / 255.0) * sa;

    let is_full = bevel.is_on_top();
    let is_inner = bevel.is_inner();
    let knockout = bevel.is_knockout();

    for y in 0..height {
        for x in 0..width {
            let fx = x as f32;
            let fy = y as f32;
            let blur_left = sample_alpha_bilinear(&alpha_a, width, height, fx - ox, fy - oy);
            let blur_right = sample_alpha_bilinear(&alpha_a, width, height, fx + ox, fy + oy);
            let highlight_alpha = ((blur_left - blur_right) * strength).clamp(0.0, 1.0);
            let shadow_alpha = ((blur_right - blur_left) * strength).clamp(0.0, 1.0);
            let gr = hr * highlight_alpha + sr * shadow_alpha;
            let gg = hg * highlight_alpha + sg * shadow_alpha;
            let gb = hb * highlight_alpha + sb * shadow_alpha;
            let ga = (ha * highlight_alpha + sa * shadow_alpha).clamp(0.0, 1.0);

            let off = (y * width + x) * 4;
            let dr = f32::from(rgba[off]) / 255.0;
            let dg = f32::from(rgba[off + 1]) / 255.0;
            let db = f32::from(rgba[off + 2]) / 255.0;
            let da = f32::from(rgba[off + 3]) / 255.0;

            let (or, og, ob, oa) = if is_full {
                if knockout {
                    (gr, gg, gb, ga)
                } else {
                    (
                        dr - dr * ga + gr,
                        dg - dg * ga + gg,
                        db - db * ga + gb,
                        da - da * ga + ga,
                    )
                }
            } else if is_inner {
                if knockout {
                    (gr * da, gg * da, gb * da, ga * da)
                } else {
                    let inv = 1.0 - ga;
                    (
                        gr * da + dr * inv,
                        gg * da + dg * inv,
                        gb * da + db * inv,
                        ga * da + da * inv,
                    )
                }
            } else if knockout {
                let inv = 1.0 - da;
                (gr * inv, gg * inv, gb * inv, ga * inv)
            } else {
                let inv = 1.0 - da;
                (dr + gr * inv, dg + gg * inv, db + gb * inv, da + ga * inv)
            };

            rgba[off] = (or.clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba[off + 1] = (og.clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba[off + 2] = (ob.clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba[off + 3] = (oa.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
}

fn displacement_channel(px: [u8; 4], component: u32) -> f32 {
    match component {
        1 => f32::from(px[0]),
        2 => f32::from(px[1]),
        4 => f32::from(px[2]),
        8 => f32::from(px[3]),
        _ => 128.0,
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_displacement_map_filter_cpu(
    width: usize,
    height: usize,
    rgba: &mut [u8],
    map_bitmap_id: u32,
    map_point: (i32, i32),
    component_x: u32,
    component_y: u32,
    scale_x: f32,
    scale_y: f32,
    viewscale_x: f32,
    viewscale_y: f32,
    mode: ruffle_render::filters::DisplacementMapFilterMode,
    color: Color,
    bitmaps: &BTreeMap<u32, StoredBitmap>,
) {
    let Some(map_bmp) = bitmaps.get(&map_bitmap_id) else {
        return;
    };
    if map_bmp.width == 0
        || map_bmp.height == 0
        || map_bmp.rgba.len() < (map_bmp.width as usize) * (map_bmp.height as usize) * 4
    {
        return;
    }
    let src_copy = rgba.to_vec();
    let mw = map_bmp.width as i32;
    let mh = map_bmp.height as i32;
    let w_i = width as i32;
    let h_i = height as i32;
    let vsx = if viewscale_x.is_finite() && viewscale_x.abs() > 1e-6 {
        viewscale_x
    } else {
        1.0
    };
    let vsy = if viewscale_y.is_finite() && viewscale_y.abs() > 1e-6 {
        viewscale_y
    } else {
        1.0
    };
    let fill_a = u16::from(color.a);
    let fill_px = [
        ((u16::from(color.r) * fill_a + 127) / 255) as u8,
        ((u16::from(color.g) * fill_a + 127) / 255) as u8,
        ((u16::from(color.b) * fill_a + 127) / 255) as u8,
        color.a,
    ];

    for y in 0..h_i {
        for x in 0..w_i {
            let mx = libm::floorf(((x - map_point.0) as f32) / vsx) as i32;
            let my = libm::floorf(((y - map_point.1) as f32) / vsy) as i32;
            let map_px = if mx >= 0 && mx < mw && my >= 0 && my < mh {
                let moff = ((my as usize) * (mw as usize) + (mx as usize)) * 4;
                [
                    map_bmp.rgba[moff],
                    map_bmp.rgba[moff + 1],
                    map_bmp.rgba[moff + 2],
                    map_bmp.rgba[moff + 3],
                ]
            } else {
                [128, 128, 128, 128]
            };
            let dx = (displacement_channel(map_px, component_x) - 128.0) * (scale_x * vsx) / 256.0;
            let dy = (displacement_channel(map_px, component_y) - 128.0) * (scale_y * vsy) / 256.0;
            let sx = libm::floorf((x as f32) + dx) as i32;
            let sy = libm::floorf((y as f32) + dy) as i32;
            let oob = sx < 0 || sx >= w_i || sy < 0 || sy >= h_i;
            let out_off = ((y as usize) * width + (x as usize)) * 4;
            if oob {
                match mode {
                    ruffle_render::filters::DisplacementMapFilterMode::Color => {
                        rgba[out_off..out_off + 4].copy_from_slice(&fill_px);
                    }
                    ruffle_render::filters::DisplacementMapFilterMode::Ignore => {
                        rgba[out_off..out_off + 4]
                            .copy_from_slice(&src_copy[out_off..out_off + 4]);
                    }
                    ruffle_render::filters::DisplacementMapFilterMode::Clamp => {
                        let cx = sx.clamp(0, w_i - 1) as usize;
                        let cy = sy.clamp(0, h_i - 1) as usize;
                        let soff = (cy * width + cx) * 4;
                        rgba[out_off..out_off + 4].copy_from_slice(&src_copy[soff..soff + 4]);
                    }
                    ruffle_render::filters::DisplacementMapFilterMode::Wrap => {
                        let wx = sx.rem_euclid(w_i) as usize;
                        let wy = sy.rem_euclid(h_i) as usize;
                        let soff = (wy * width + wx) * 4;
                        rgba[out_off..out_off + 4].copy_from_slice(&src_copy[soff..soff + 4]);
                    }
                }
            } else {
                let soff = ((sy as usize) * width + (sx as usize)) * 4;
                rgba[out_off..out_off + 4].copy_from_slice(&src_copy[soff..soff + 4]);
            }
        }
    }
}

fn apply_filters_to_premul_rgba(
    width: u32,
    height: u32,
    rgba: &mut [u8],
    filters: &[Filter],
    bitmaps: &BTreeMap<u32, StoredBitmap>,
) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba.len() < w * h * 4 {
        return;
    }
    for filter in filters {
        match filter {
            Filter::BlurFilter(blur) => apply_blur_filter_cpu(w, h, rgba, blur),
            Filter::GlowFilter(glow) => apply_glow_like_filter_cpu(w, h, rgba, glow, 0.0, 0.0),
            Filter::DropShadowFilter(ds) => {
                let distance = ds.distance.to_f32();
                let angle = ds.angle.to_f32();
                let ox = -libm::cosf(angle) * distance;
                let oy = -libm::sinf(angle) * distance;
                apply_glow_like_filter_cpu(w, h, rgba, &ds.inner_glow_filter(), ox, oy);
            }
            Filter::ColorMatrixFilter(cm) => apply_color_matrix_filter_cpu(rgba, cm),
            Filter::BevelFilter(bevel) => apply_bevel_filter_cpu(w, h, rgba, bevel),
            Filter::DisplacementMapFilter(dm) => {
                if let Some(map_id) = dm.map_bitmap.as_ref().and_then(extract_bitmap_id) {
                    apply_displacement_map_filter_cpu(
                        w,
                        h,
                        rgba,
                        map_id,
                        dm.map_point,
                        dm.component_x,
                        dm.component_y,
                        dm.scale_x,
                        dm.scale_y,
                        dm.viewscale_x,
                        dm.viewscale_y,
                        dm.mode,
                        dm.color,
                        bitmaps,
                    );
                }
            }
            _ => {}
        }
    }
}

fn apply_deferred_filters_to_premul_rgba(
    width: u32,
    height: u32,
    rgba: &mut [u8],
    filters: &[DeferredFilter],
    bitmaps: &BTreeMap<u32, StoredBitmap>,
) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba.len() < w * h * 4 {
        return;
    }
    for filter in filters {
        match filter {
            DeferredFilter::Blur(blur) => apply_blur_filter_cpu(w, h, rgba, blur),
            DeferredFilter::Glow(glow) => apply_glow_like_filter_cpu(w, h, rgba, glow, 0.0, 0.0),
            DeferredFilter::DropShadow(ds) => {
                let distance = ds.distance.to_f32();
                let angle = ds.angle.to_f32();
                let ox = -libm::cosf(angle) * distance;
                let oy = -libm::sinf(angle) * distance;
                apply_glow_like_filter_cpu(w, h, rgba, &ds.inner_glow_filter(), ox, oy);
            }
            DeferredFilter::ColorMatrix(cm) => apply_color_matrix_filter_cpu(rgba, cm),
            DeferredFilter::Bevel(bevel) => apply_bevel_filter_cpu(w, h, rgba, bevel),
            DeferredFilter::DisplacementMap(dm) => {
                if dm.map_bitmap_id != 0 {
                    apply_displacement_map_filter_cpu(
                        w,
                        h,
                        rgba,
                        dm.map_bitmap_id,
                        dm.map_point,
                        dm.component_x,
                        dm.component_y,
                        dm.scale_x,
                        dm.scale_y,
                        dm.viewscale_x,
                        dm.viewscale_y,
                        dm.mode,
                        dm.color,
                        bitmaps,
                    );
                }
            }
        }
    }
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
        let mut retained_bitmaps = Vec::new();
        for path in &shape.paths {
            match path {
                DrawPath::Fill {
                    style,
                    commands,
                    winding_rule,
                } => {
                    let proxy_style =
                        self.convert_fill_style(style, bitmap_source, &mut retained_bitmaps);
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
                    let proxy_style = self.convert_fill_style(
                        style.fill_style(),
                        bitmap_source,
                        &mut retained_bitmaps,
                    );
                    let cap = match style.start_cap() {
                        LineCapStyle::None => 0,
                        LineCapStyle::Round => 1,
                        LineCapStyle::Square => 2,
                    };
                    let end_cap = match style.end_cap() {
                        LineCapStyle::None => 0,
                        LineCapStyle::Round => 1,
                        LineCapStyle::Square => 2,
                    };
                    let (join, miter_limit) = match style.join_style() {
                        LineJoinStyle::Miter(limit) => (0, limit.to_f32()),
                        LineJoinStyle::Round => (1, 3.0),
                        LineJoinStyle::Bevel => (2, 3.0),
                    };
                    paths.push(ProxyDrawPath::Stroke {
                        width: style.width().to_pixels() as f32,
                        cap,
                        end_cap,
                        join,
                        miter_limit,
                        style: proxy_style,
                        is_closed: *is_closed,
                        allow_scale_x: style.allow_scale_x(),
                        allow_scale_y: style.allow_scale_y(),
                        is_pixel_hinted: style.is_pixel_hinted(),
                        allow_close: style.allow_close(),
                        ops: convert_draw_commands(commands),
                    });
                }
            }
        }

        let encoded_paths = encode_shape_paths(&paths);
        let content_hash = xxhash64(&encoded_paths, 0x5348_5045);

        let weak_state = Arc::downgrade(&self.state);
        let shape_arc = {
            let mut st = self.state.lock().unwrap();
            let mut found = None;
            if let Some(candidates) = st.shape_intern.get(&content_hash) {
                for weak in candidates {
                    if let Some(arc) = weak.upgrade()
                        && let Some(stored) = st.shapes.get(&arc.id)
                        && stored.encoded_paths == encoded_paths
                    {
                        found = Some(arc);
                        break;
                    }
                }
            }
            if let Some(arc) = found {
                arc
            } else {
                let id = st.next_shape_id;
                st.next_shape_id = st.next_shape_id.wrapping_add(1);
                let retained_arcs: Vec<Arc<ProxyBitmapHandle>> = retained_bitmaps
                    .iter()
                    .filter_map(extract_bitmap_id)
                    .filter_map(|bid| st.live_bitmap_handles.get(&bid).and_then(Weak::upgrade))
                    .collect();
                st.shapes.insert(
                    id,
                    StoredShape {
                        id,
                        paths,
                        retained_bitmaps: retained_arcs,
                        content_hash,
                        encoded_paths,
                    },
                );
                st.dirty_shapes.insert(id);
                let arc = Arc::new(ProxyShapeHandle {
                    id,
                    state: weak_state,
                });
                st.shape_intern
                    .entry(content_hash)
                    .or_default()
                    .push(Arc::downgrade(&arc));
                arc
            }
        };
        // Drop any unused retained_bitmaps AFTER releasing self.state lock.
        drop(retained_bitmaps);
        ShapeHandle(shape_arc)
    }

    fn register_shape_with_scale(
        &mut self,
        shape: DistilledShape,
        bitmap_source: &dyn BitmapSource,
        _scale: f32,
    ) -> ShapeHandle {
        // ProxyRenderBackend stores scale-independent vector paths and defers tessellation
        // to the host GPU presenter; interning inside `register_shape` ensures zooming
        // Graphics reuse their existing `shape_id` with zero RFD2 churn.
        self.register_shape(shape, bitmap_source)
    }

    fn is_offscreen_supported(&self) -> bool {
        true
    }

    fn is_filter_supported(&self, filter: &Filter) -> bool {
        matches!(
            filter,
            Filter::BlurFilter(_)
                | Filter::GlowFilter(_)
                | Filter::DropShadowFilter(_)
                | Filter::ColorMatrixFilter(_)
                | Filter::BevelFilter(_)
                | Filter::DisplacementMapFilter(_)
        )
    }

    fn apply_filter(
        &mut self,
        source: BitmapHandle,
        source_point: (u32, u32),
        source_size: (u32, u32),
        destination: BitmapHandle,
        dest_point: (i32, i32),
        filter: Filter,
    ) -> Option<Box<dyn SyncHandle>> {
        self.flush_pending_cache_entries();
        let src_id = extract_bitmap_id(&source)?;
        let dst_id = extract_bitmap_id(&destination)?;
        let (sw, sh) = source_size;
        if sw == 0 || sh == 0 {
            return None;
        }

        let mut st = self.state.lock().unwrap();
        materialize_bitmap_rgba_locked(&mut st, src_id, 0);
        materialize_bitmap_rgba_locked(&mut st, dst_id, 0);
        if let Filter::DisplacementMapFilter(ref dm) = filter
            && let Some(map_id) = dm.map_bitmap.as_ref().and_then(extract_bitmap_id)
        {
            materialize_bitmap_rgba_locked(&mut st, map_id, 0);
        }
        let mut filtered = vec![0u8; (sw as usize).saturating_mul(sh as usize).saturating_mul(4)];
        {
            let src_bmp = st.bitmaps.get(&src_id)?;
            let (sx, sy) = source_point;
            let copy_w = sw.min(src_bmp.width.saturating_sub(sx));
            let copy_h = sh.min(src_bmp.height.saturating_sub(sy));
            for y in 0..copy_h {
                let s_off = (((sy + y) * src_bmp.width + sx) as usize) * 4;
                let d_off = ((y * sw) as usize) * 4;
                let len = (copy_w as usize) * 4;
                filtered[d_off..d_off + len].copy_from_slice(&src_bmp.rgba[s_off..s_off + len]);
            }
        }

        apply_filters_to_premul_rgba(
            sw,
            sh,
            &mut filtered,
            std::slice::from_ref(&filter),
            &st.bitmaps,
        );

        let (dest_x, dest_y) = dest_point;
        let src_offset_x = dest_x.min(0).unsigned_abs();
        let src_offset_y = dest_y.min(0).unsigned_abs();
        let final_dest_x = dest_x.max(0) as u32;
        let final_dest_y = dest_y.max(0) as u32;

        let dst_bmp = st.bitmaps.get_mut(&dst_id)?;
        let copy_w = sw
            .saturating_sub(src_offset_x)
            .min(dst_bmp.width.saturating_sub(final_dest_x));
        let copy_h = sh
            .saturating_sub(src_offset_y)
            .min(dst_bmp.height.saturating_sub(final_dest_y));
        if copy_w == 0 || copy_h == 0 {
            return None;
        }

        for y in 0..copy_h {
            let s_off = (((src_offset_y + y) * sw + src_offset_x) as usize) * 4;
            let d_off = (((final_dest_y + y) * dst_bmp.width + final_dest_x) as usize) * 4;
            let len = (copy_w as usize) * 4;
            dst_bmp.rgba[d_off..d_off + len].copy_from_slice(&filtered[s_off..s_off + len]);
        }

        let sync = ProxySyncHandle {
            rgba: dst_bmp.rgba.clone(),
            stride_bytes: dst_bmp.width * 4,
        };
        st.vector_caches.remove(&dst_id);
        st.dirty_vector_caches.remove(&dst_id);
        st.deferred_cache_sources.remove(&dst_id);
        mark_bitmap_dirty_rect(
            &mut st,
            dst_id,
            PixelRegion {
                x_min: final_dest_x,
                y_min: final_dest_y,
                x_max: final_dest_x.saturating_add(copy_w),
                y_max: final_dest_y.saturating_add(copy_h),
            },
        );
        Some(Box::new(sync))
    }

    fn render_offscreen(
        &mut self,
        handle: BitmapHandle,
        commands: CommandList,
        _quality: StageQuality,
        bounds: PixelRegion,
    ) -> Option<Box<dyn SyncHandle>> {
        self.flush_pending_cache_entries();
        let id = extract_bitmap_id(&handle)?;
        let converted = convert_command_list(&commands);

        let mut st = self.state.lock().unwrap();
        materialize_bitmap_rgba_locked(&mut st, id, 0);
        let mut deps = BTreeSet::new();
        collect_command_bitmap_ids(&converted, &st.shapes, &mut deps);
        for dep_id in &deps {
            if *dep_id != id {
                materialize_bitmap_rgba_locked(&mut st, *dep_id, 0);
            }
        }
        let self_referenced = deps.contains(&id);
        let (width, height, mut dst_rgba) = {
            let bmp = st.bitmaps.get_mut(&id)?;
            let rgba = if self_referenced {
                bmp.rgba.clone()
            } else {
                std::mem::take(&mut bmp.rgba)
            };
            (bmp.width, bmp.height, rgba)
        };
        if width == 0 || height == 0 {
            if !self_referenced && let Some(bmp) = st.bitmaps.get_mut(&id) {
                bmp.rgba = dst_rgba;
            }
            return None;
        }

        {
            let mut canvas = SoftCanvas::new(width, height, bounds, &mut dst_rgba);
            rasterize_commands(
                &mut canvas,
                &converted,
                &st.shapes,
                &st.bitmaps,
                ProxyMatrix::identity(),
                BlendMode::Normal as u8,
            );
        }

        let x0 = bounds.x_min.min(width);
        let y0 = bounds.y_min.min(height);
        let x1 = bounds.x_max.clamp(x0, width);
        let y1 = bounds.y_max.clamp(y0, height);
        let rw = x1 - x0;
        let rh = y1 - y0;
        let stride_bytes = rw * 4;
        let mut region_rgba = Vec::with_capacity((stride_bytes * rh) as usize);
        for y in y0..y1 {
            let row_start = ((y * width + x0) as usize) * 4;
            let row_end = row_start + (stride_bytes as usize);
            region_rgba.extend_from_slice(&dst_rgba[row_start..row_end]);
        }

        if let Some(bmp) = st.bitmaps.get_mut(&id) {
            bmp.rgba = dst_rgba;
            st.vector_caches.remove(&id);
            st.dirty_vector_caches.remove(&id);
            st.deferred_cache_sources.remove(&id);
            mark_bitmap_dirty_rect(
                &mut st,
                id,
                PixelRegion {
                    x_min: x0,
                    y_min: y0,
                    x_max: x1,
                    y_max: y1,
                },
            );
        }

        Some(Box::new(ProxySyncHandle {
            rgba: region_rgba,
            stride_bytes,
        }))
    }

    fn submit_frame(
        &mut self,
        clear: Color,
        commands: CommandList,
        cache_entries: Vec<BitmapCacheEntry>,
    ) {
        // On-demand `render_frame_rgba()` capture runs before the `render_no_draw` short-circuit
        // so even an empty stage with `cacheAsBitmap` updates still captures its clear color.
        let (capturing_rgba, suppress_submit) = {
            let st = self.state.lock().unwrap();
            (st.capture_rgba_commands, st.suppress_frame_submit)
        };

        // On headless fast-forward / Run-Ahead / rollback frames (`render == false`), defer
        // `cacheAsBitmap` CPU rasterization and Flash 8 filter passes until a frame is actually
        // rendered or read via `render_offscreen` (`BitmapData.draw`). Preserves 100% bit-exact
        // pixels while eliminating CPU rasterization overhead on skipped frames.
        if !capturing_rgba && suppress_submit {
            for entry in cache_entries {
                if let Some(id) = extract_bitmap_id(&entry.handle) {
                    self.pending_cache_entries.retain(|(eid, _)| *eid != id);
                    self.pending_cache_entries.push((id, entry));
                }
            }
            if self.pending_cache_entries.len() > 64 {
                self.pending_cache_entries
                    .retain(|(_, entry)| Arc::strong_count(&entry.handle.0) > 1);
            }
            return;
        }

        self.flush_pending_cache_entries();
        if !cache_entries.is_empty() {
            // Borrow `&cache_entries` while holding `st` so dropping `BitmapHandle` / `ShapeHandle`
            // inside `cache_entries` happens AFTER releasing `self.state` (avoiding re-entrant deadlock).
            let mut st = self.state.lock().unwrap();
            Self::rasterize_cache_entries_locked(&mut st, &cache_entries);
        }

        let clear_proxy: ProxyColor = clear.into();
        if capturing_rgba {
            let converted = convert_command_list(&commands);
            let mut st = self.state.lock().unwrap();
            st.captured_rgba_clear = Some(clear_proxy);
            st.captured_rgba_commands = converted;
            return;
        }
        let mut st = self.state.lock().unwrap();
        st.last_clear = clear_proxy;
        st.last_commands_bin.clear();
        let min_cap = 4 + commands.commands.len() * 48 + 4;
        if st.last_commands_bin.capacity() < min_cap {
            st.last_commands_bin.reserve(min_cap);
        }
        clear_proxy.write_binary(&mut st.last_commands_bin);
        encode_command_list_binary(&commands, &mut st.last_commands_bin);
        let digest = xxhash64(&st.last_commands_bin, 0x5246_5244);
        st.last_render_digest = digest;
    }

    fn create_empty_texture(
        &mut self,
        width: NonZeroU32,
        height: NonZeroU32,
    ) -> Result<BitmapHandle, Error> {
        let w = width.get();
        let h = height.get();
        let _ = validate_texture_rgba_len(w, h)?;
        let weak_state = Arc::downgrade(&self.state);
        let mut st = self.state.lock().unwrap();
        let id = st.next_bitmap_id;
        st.next_bitmap_id = st.next_bitmap_id.wrapping_add(1);
        st.bitmaps.insert(
            id,
            StoredBitmap {
                id,
                width: w,
                height: h,
                // Lazily allocated: stays empty (0 bytes in WASM RAM & RFD2) if claimed by CCH1
                // or untouched transparent placeholder; allocated on first CPU pixel write/read.
                rgba: Vec::new(),
            },
        );
        st.dirty_bitmaps.insert(id);
        let arc = Arc::new(ProxyBitmapHandle {
            id,
            state: weak_state,
        });
        st.live_bitmap_handles.insert(id, Arc::downgrade(&arc));
        Ok(BitmapHandle(arc))
    }

    fn register_bitmap(&mut self, bitmap: Bitmap<'_>) -> Result<BitmapHandle, Error> {
        let _ = validate_texture_rgba_len(bitmap.width(), bitmap.height())?;
        let rgba_bmp = bitmap.to_rgba();
        let w = rgba_bmp.width();
        let h = rgba_bmp.height();
        let rgba = rgba_bmp.data().to_vec();
        let weak_state = Arc::downgrade(&self.state);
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
        let arc = Arc::new(ProxyBitmapHandle {
            id,
            state: weak_state,
        });
        st.live_bitmap_handles.insert(id, Arc::downgrade(&arc));
        Ok(BitmapHandle(arc))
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
        self.pending_cache_entries.retain(|(eid, _)| *eid != id);
        let rgba_bmp = bitmap.to_rgba();
        let src_w = rgba_bmp.width() as usize;
        let src = rgba_bmp.data();
        let mut st = self.state.lock().unwrap();
        let had_vc = st.vector_caches.contains_key(&id);
        let was_empty = st.bitmaps.get(&id).is_some_and(|b| b.rgba.is_empty());
        materialize_bitmap_rgba_locked(&mut st, id, 0);
        let mut changed = had_vc || was_empty;
        let mut dirty_x0 = u32::MAX;
        let mut dirty_y0 = u32::MAX;
        let mut dirty_x1 = 0u32;
        let mut dirty_y1 = 0u32;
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
                let copy_px = x_max.saturating_sub(x_min).min(src_w.saturating_sub(x_min));
                if copy_px == 0 {
                    continue;
                }
                let dst_off = (y * dst_w + x_min) * 4;
                let src_off = (y * src_w + x_min) * 4;
                let byte_len = copy_px * 4;
                if dst_off + byte_len <= dst.rgba.len() && src_off + byte_len <= src.len() {
                    let dst_slice = &mut dst.rgba[dst_off..dst_off + byte_len];
                    let src_slice = &src[src_off..src_off + byte_len];
                    if dst_slice != src_slice {
                        dst_slice.copy_from_slice(src_slice);
                        changed = true;
                        dirty_x0 = dirty_x0.min(x_min as u32);
                        dirty_y0 = dirty_y0.min(y as u32);
                        dirty_x1 = dirty_x1.max((x_min + copy_px) as u32);
                        dirty_y1 = dirty_y1.max((y + 1) as u32);
                    }
                }
            }
        }
        if had_vc {
            st.vector_caches.remove(&id);
            st.dirty_vector_caches.remove(&id);
            st.deferred_cache_sources.remove(&id);
            st.uploaded_bitmaps.remove(&id);
        }
        if changed {
            if dirty_x1 > dirty_x0 && dirty_y1 > dirty_y0 {
                mark_bitmap_dirty_rect(
                    &mut st,
                    id,
                    PixelRegion {
                        x_min: dirty_x0,
                        y_min: dirty_y0,
                        x_max: dirty_x1,
                        y_max: dirty_y1,
                    },
                );
            } else {
                st.dirty_bitmap_rects.remove(&id);
                st.dirty_bitmaps.insert(id);
            }
        }
        Ok(())
    }

    fn create_context3d(&mut self, _profile: Context3DProfile) -> Result<Box<dyn Context3D>, Error> {
        Err(Error::Unimplemented("createContext3D".into()))
    }

    fn debug_info(&self) -> Cow<'static, str> {
        Cow::Borrowed("Renderer: Deterministic Proxy (CPU Offscreen + RFD2)")
    }

    fn name(&self) -> &'static str {
        "det-proxy"
    }

    fn set_quality(&mut self, quality: StageQuality) {
        self.state.lock().unwrap().stage_quality = quality;
    }

    fn compile_pixelbender_shader(
        &mut self,
        shader: PixelBenderShader,
    ) -> Result<PixelBenderShaderHandle, Error> {
        Ok(PixelBenderShaderHandle(Arc::new(ProxyPixelBenderShader(
            shader,
        ))))
    }

    fn run_pixelbender_shader(
        &mut self,
        handle: PixelBenderShaderHandle,
        _arguments: &[PixelBenderShaderArgument],
        target: &PixelBenderTarget,
    ) -> Result<PixelBenderOutput, Error> {
        match target {
            PixelBenderTarget::Bitmap(bmp_handle) => {
                let (width, rgba) = if let Some(id) = extract_bitmap_id(bmp_handle) {
                    let mut st = self.state.lock().unwrap();
                    materialize_bitmap_rgba_locked(&mut st, id, 0);
                    if let Some(bmp) = st.bitmaps.get(&id) {
                        (bmp.width, bmp.rgba.clone())
                    } else {
                        (0, Vec::new())
                    }
                } else {
                    (0, Vec::new())
                };
                Ok(PixelBenderOutput::Bitmap(Box::new(ProxySyncHandle {
                    rgba,
                    stride_bytes: width.saturating_mul(4),
                })))
            }
            PixelBenderTarget::Bytes { width, height } => {
                let channels = handle.0.parsed_shader().output_channels().unwrap_or(4);
                let byte_len = (*width as usize)
                    .checked_mul(*height as usize)
                    .and_then(|px| px.checked_mul(channels))
                    .and_then(|c| c.checked_mul(4))
                    .filter(|&len| len <= MAX_PIXELBENDER_OUTPUT_BYTES)
                    .ok_or(Error::TooLarge)?;
                Ok(PixelBenderOutput::Bytes(vec![0u8; byte_len]))
            }
        }
    }

    fn resolve_sync_handle(
        &mut self,
        handle: Box<dyn SyncHandle>,
        with_rgba: RgbaBufRead,
    ) -> Result<(), Error> {
        let sync = Box::<dyn Any>::downcast::<ProxySyncHandle>(handle)
            .map_err(|_| Error::Unimplemented("Unknown SyncHandle implementation".into()))?;
        with_rgba(&sync.rgba, sync.stride_bytes);
        Ok(())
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
    qbuf: Vec<u8>,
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
            qbuf: Vec::new(),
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

        // Hash PCM output deterministically (quantized to i16 to avoid subnormal float noise).
        // Reuses `self.qbuf` to avoid per-frame allocator churn during headless fast-forward,
        // and fast-paths silent frames without running 2,940 float clamp/round conversions.
        let needed = self.scratch.len() * 2;
        self.qbuf.clear();
        self.qbuf.resize(needed, 0);
        if !self.scratch.iter().all(|&s| s == 0.0) {
            for (&s, dst) in self.scratch.iter().zip(self.qbuf.as_chunks_mut::<2>().0) {
                let clamped = s.clamp(-1.0, 1.0);
                let q = (clamped * 32767.0).round() as i16;
                *dst = q.to_le_bytes();
            }
        }
        self.last_audio_digest = xxhash64(&self.qbuf, self.last_audio_digest ^ 0x5246_4155);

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

struct TrackedStorageState {
    map: BTreeMap<String, Vec<u8>>,
    /// Cached `(seed, sol_count, digest)` invalidated on every mutation so
    /// per-frame `refresh_logical_state_hash()` performs zero `.sol` hashing on steady frames.
    cached_hash: Option<(u64, u32, u64)>,
}

/// Ordered, deterministic in-memory storage backend for `.sol` SharedObjects.
#[derive(Clone)]
pub struct TrackedStorageHandle {
    state: Arc<Mutex<TrackedStorageState>>,
}

impl TrackedStorageHandle {
    pub fn sol_count(&self) -> usize {
        self.state.lock().unwrap().map.len()
    }

    /// Zero-allocation deterministic digest over all stored `.sol` entries in sorted key order.
    pub fn hash_sols(&self, seed: u64) -> (u32, u64) {
        let mut st = self.state.lock().unwrap();
        if let Some((cached_seed, count, digest)) = st.cached_hash
            && cached_seed == seed
        {
            return (count, digest);
        }
        let count = st.map.len() as u32;
        let mut h = seed ^ 0x5246_534F;
        for (k, v) in st.map.iter() {
            let mut lens = [0u8; 8];
            lens[0..4].copy_from_slice(&(k.len() as u32).to_le_bytes());
            lens[4..8].copy_from_slice(&(v.len() as u32).to_le_bytes());
            h = xxhash64(&lens, h);
            h = xxhash64(k.as_bytes(), h);
            h = xxhash64(v, h);
        }
        st.cached_hash = Some((seed, count, h));
        (count, h)
    }

    pub fn export_sols(&self) -> Vec<(String, Vec<u8>)> {
        self.state
            .lock()
            .unwrap()
            .map
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    pub fn import_sols(&self, entries: &[(String, Vec<u8>)]) {
        let mut st = self.state.lock().unwrap();
        st.map.clear();
        for (k, v) in entries {
            st.map.insert(k.clone(), v.clone());
        }
        st.cached_hash = None;
    }

    pub fn merge_sols(&self, entries: &[(String, Vec<u8>)]) {
        let mut st = self.state.lock().unwrap();
        for (k, v) in entries {
            st.map.insert(k.clone(), v.clone());
        }
        st.cached_hash = None;
    }
}

pub struct TrackedStorageBackend {
    state: Arc<Mutex<TrackedStorageState>>,
}

impl TrackedStorageBackend {
    pub fn new(initial: &[(String, Vec<u8>)]) -> (Self, TrackedStorageHandle) {
        let mut map = BTreeMap::new();
        for (k, v) in initial {
            map.insert(k.clone(), v.clone());
        }
        let shared = Arc::new(Mutex::new(TrackedStorageState {
            map,
            cached_hash: None,
        }));
        let handle = TrackedStorageHandle {
            state: Arc::clone(&shared),
        };
        (Self { state: shared }, handle)
    }
}

impl StorageBackend for TrackedStorageBackend {
    fn get(&self, name: &str) -> Option<Vec<u8>> {
        self.state.lock().unwrap().map.get(name).cloned()
    }

    fn put(&mut self, name: &str, value: &[u8]) -> bool {
        let mut st = self.state.lock().unwrap();
        st.map.insert(name.to_string(), value.to_vec());
        st.cached_hash = None;
        true
    }

    fn remove_key(&mut self, name: &str) {
        let mut st = self.state.lock().unwrap();
        st.map.remove(name);
        st.cached_hash = None;
    }
}

// ============================================================================
// Deterministic VirtualNavigatorBackend (multi-SWF Loader / URLLoader bundle)
// ============================================================================

/// Computes a deterministic SHA-256 manifest digest over a sorted virtual asset bundle.
/// Returns `[0u8; 32]` when the asset map is empty.
pub fn compute_asset_manifest_sha256(assets: &BTreeMap<String, Vec<u8>>) -> [u8; 32] {
    if assets.is_empty() {
        return [0u8; 32];
    }
    let mut hasher = Sha256::new();
    hasher.update(b"RFAM1");
    hasher.update((assets.len() as u32).to_le_bytes());
    for (url, bytes) in assets {
        hasher.update((url.len() as u32).to_le_bytes());
        hasher.update(url.as_bytes());
        let content_hash: [u8; 32] = Sha256::digest(bytes).into();
        hasher.update(content_hash);
    }
    hasher.finalize().into()
}

fn noop_raw_waker() -> RawWaker {
    fn clone(_: *const ()) -> RawWaker {
        noop_raw_waker()
    }
    fn noop(_: *const ()) {}
    static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
    RawWaker::new(std::ptr::null(), &VTABLE)
}

fn noop_waker() -> Waker {
    // SAFETY: `noop_raw_waker` uses a static no-op vtable with null data pointer.
    unsafe { Waker::from_raw(noop_raw_waker()) }
}

struct VirtualSuccessResponse {
    url: String,
    data: Vec<u8>,
    offset: usize,
}

impl SuccessResponse for VirtualSuccessResponse {
    fn url(&self) -> Cow<'_, str> {
        Cow::Borrowed(&self.url)
    }

    fn set_url(&mut self, url: String) {
        self.url = url;
    }

    fn body(self: Box<Self>) -> OwnedFuture<Vec<u8>, LoaderError> {
        let data = self.data;
        Box::pin(async move { Ok(data) })
    }

    fn text_encoding(&self) -> Option<&'static Encoding> {
        None
    }

    fn status(&self) -> u16 {
        200
    }

    fn redirected(&self) -> bool {
        false
    }

    fn next_chunk(&mut self) -> OwnedFuture<Option<Vec<u8>>, LoaderError> {
        if self.offset >= self.data.len() {
            return Box::pin(async { Ok(None) });
        }
        let chunk = self.data[self.offset..].to_vec();
        self.offset = self.data.len();
        Box::pin(async move { Ok(Some(chunk)) })
    }

    fn expected_length(&self) -> Result<Option<u64>, LoaderError> {
        Ok(Some(self.data.len() as u64))
    }
}

/// Metadata for an on-demand external asset request queued by `VirtualNavigatorBackend`
/// when `lazy_assets_enabled` is true.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PendingAssetRequest {
    pub raw_url: String,
    pub resolved_url: String,
    pub request_key: String,
    pub method: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub body: Option<Vec<u8>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_type: Option<String>,
}

struct VirtualAssetStore {
    /// T0 upfront pre-packed `virtualAssets` bundle (supports legacy relative/basename fallback).
    prepacked_assets: BTreeMap<String, Vec<u8>>,
    /// Dynamically provided lazy assets keyed strictly by canonical `request_key` (or exact
    /// `resolved_url`), storing `(final_url, bytes)` with zero fuzzy basename/query collisions.
    lazy_assets: BTreeMap<String, (String, Vec<u8>)>,
    /// Strictly-keyed failed lazy asset requests (`request_key` or exact `resolved_url`).
    failed_assets: BTreeMap<String, String>,
    pending_requests: Vec<PendingAssetRequest>,
}

pub(crate) fn make_lazy_asset_key(
    resolved_url: &str,
    method: &str,
    body: Option<&[u8]>,
) -> String {
    if method.eq_ignore_ascii_case("GET") && body.is_none() {
        resolved_url.to_string()
    } else {
        let body_hex = body
            .map(|bytes| {
                let digest: [u8; 32] = Sha256::digest(bytes).into();
                crate::format::format_hex_bytes(&digest)
            })
            .unwrap_or_default();
        format!("{}|{}|{}", method.to_ascii_uppercase(), resolved_url, body_hex)
    }
}

fn resolve_virtual_base_url(swf_url: &str, base_url: Option<&str>) -> Url {
    let swf_base = Url::parse(swf_url)
        .unwrap_or_else(|_| Url::parse("https://ruffle.local/movie.swf").unwrap());
    if let Some(raw_base) = base_url.map(str::trim).filter(|s| !s.is_empty()) {
        // Parse before appending a trailing slash to the path so bases with query strings
        // or fragments (e.g. `https://cdn.example/assets?v=1`) keep `/assets/` intact.
        let parsed = Url::parse(raw_base)
            .ok()
            .or_else(|| swf_base.join(raw_base).ok());
        if let Some(mut url) = parsed {
            if !url.path().ends_with('/') {
                let new_path = format!("{}/", url.path());
                url.set_path(&new_path);
            }
            url
        } else {
            swf_base
        }
    } else {
        swf_base
    }
}

fn resolve_url_against(base_url: &Url, url: &str) -> Result<Url, ParseError> {
    match Url::parse(url) {
        Ok(parsed) => Ok(parsed),
        Err(ParseError::RelativeUrlWithoutBase) => base_url.join(url),
        Err(e) => Err(e),
    }
}

fn lookup_asset_in_map(
    assets: &BTreeMap<String, Vec<u8>>,
    base_url: &Url,
    raw_url: &str,
) -> Option<(String, Vec<u8>)> {
    if let Some(bytes) = assets.get(raw_url) {
        return Some((raw_url.to_string(), bytes.clone()));
    }
    if let Ok(resolved) = resolve_url_against(base_url, raw_url) {
        let full = resolved.as_str();
        if let Some(bytes) = assets.get(full) {
            return Some((full.to_string(), bytes.clone()));
        }
        let mut stripped = resolved.clone();
        stripped.set_query(None);
        stripped.set_fragment(None);
        if let Some(bytes) = assets.get(stripped.as_str()) {
            return Some((full.to_string(), bytes.clone()));
        }
        let rel_path = stripped.path().trim_start_matches('/');
        if let Some(bytes) = assets.get(rel_path) {
            return Some((full.to_string(), bytes.clone()));
        }
        if let Some((base_dir, _)) = base_url.path().rsplit_once('/') {
            let trimmed_dir = base_dir.trim_start_matches('/');
            if !trimmed_dir.is_empty()
                && let Some(dir_rel) = rel_path.strip_prefix(&format!("{trimmed_dir}/"))
                && let Some(bytes) = assets.get(dir_rel)
            {
                return Some((full.to_string(), bytes.clone()));
            }
        }
        if let Some(file_name) = rel_path.rsplit('/').next()
            && !file_name.is_empty()
        {
            let suffix = format!("/{file_name}");
            let mut matched: Option<&Vec<u8>> = None;
            let mut match_count = 0usize;
            for (k, v) in assets.iter() {
                if k == file_name || k.ends_with(&suffix) {
                    matched = Some(v);
                    match_count += 1;
                    if match_count > 1 {
                        break;
                    }
                }
            }
            if match_count == 1
                && let Some(bytes) = matched
            {
                return Some((full.to_string(), bytes.clone()));
            }
        }
    }
    None
}

fn lookup_lazy_asset(
    lazy_assets: &BTreeMap<String, (String, Vec<u8>)>,
    request_key: &str,
    resolved_url: &str,
    raw_url: &str,
) -> Option<(String, Vec<u8>)> {
    if let Some((final_url, bytes)) = lazy_assets.get(request_key) {
        return Some((final_url.clone(), bytes.clone()));
    }
    if request_key != resolved_url
        && let Some((final_url, bytes)) = lazy_assets.get(resolved_url)
    {
        return Some((final_url.clone(), bytes.clone()));
    }
    if raw_url != resolved_url
        && raw_url != request_key
        && let Some((final_url, bytes)) = lazy_assets.get(raw_url)
    {
        return Some((final_url.clone(), bytes.clone()));
    }
    None
}

fn lookup_failure_strict(
    failed: &BTreeMap<String, String>,
    request_key: &str,
    resolved_url: &str,
    raw_url: &str,
) -> Option<String> {
    if let Some(msg) = failed.get(request_key) {
        return Some(msg.clone());
    }
    if request_key != resolved_url
        && let Some(msg) = failed.get(resolved_url)
    {
        return Some(msg.clone());
    }
    if raw_url != resolved_url
        && raw_url != request_key
        && let Some(msg) = failed.get(raw_url)
    {
        return Some(msg.clone());
    }
    None
}

/// Pure-Rust future that stays `Poll::Pending` inside `VirtualNavigatorHandle::tasks`
/// until the host supplies bytes via `provide_asset()` or marks the URL failed via `fail_asset()`.
/// Holds zero JS handles or `externref`s so WASM linear-memory snapshots remain 100% pure Rust.
struct PendingAssetFuture {
    store: Arc<Mutex<VirtualAssetStore>>,
    base_url: Url,
    raw_url: String,
    resolved_url: String,
    request_key: String,
}

impl Future for PendingAssetFuture {
    type Output = Result<Box<dyn SuccessResponse>, ErrorResponse>;

    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        let guard = self.store.lock().unwrap();
        if let Some((url, data)) = lookup_lazy_asset(
            &guard.lazy_assets,
            &self.request_key,
            &self.resolved_url,
            &self.raw_url,
        )
        .or_else(|| {
            lookup_asset_in_map(&guard.prepacked_assets, &self.base_url, &self.raw_url)
                .or_else(|| {
                    lookup_asset_in_map(&guard.prepacked_assets, &self.base_url, &self.resolved_url)
                })
        }) {
            let resp: Box<dyn SuccessResponse> = Box::new(VirtualSuccessResponse {
                url,
                data,
                offset: 0,
            });
            return Poll::Ready(Ok(resp));
        }
        if let Some(err_msg) = lookup_failure_strict(
            &guard.failed_assets,
            &self.request_key,
            &self.resolved_url,
            &self.raw_url,
        ) {
            return Poll::Ready(Err(create_specific_fetch_error(
                &err_msg,
                &self.raw_url,
                "",
            )));
        }
        Poll::Pending
    }
}

/// Handle used by [`crate::vm::DeterministicVm`] to poll queued navigator futures
/// synchronously on every frame, fulfill lazy asset requests, and query the
/// initial `T0` deterministic asset manifest digest.
#[derive(Clone)]
pub struct VirtualNavigatorHandle {
    tasks: Arc<Mutex<VecDeque<OwnedFuture<(), LoaderError>>>>,
    store: Arc<Mutex<VirtualAssetStore>>,
    base_url: Url,
    manifest_sha256: [u8; 32],
    has_assets: bool,
    lazy_assets_enabled: bool,
}

impl VirtualNavigatorHandle {
    pub fn asset_manifest_sha256(&self) -> [u8; 32] {
        self.manifest_sha256
    }

    pub fn has_assets(&self) -> bool {
        self.has_assets
    }

    pub fn base_url_str(&self) -> &str {
        self.base_url.as_str()
    }

    pub fn lazy_assets_enabled(&self) -> bool {
        self.lazy_assets_enabled
    }

    pub fn has_pending_asset_requests(&self) -> bool {
        if !self.lazy_assets_enabled {
            return false;
        }
        !self.store.lock().unwrap().pending_requests.is_empty()
    }

    pub fn pending_asset_requests(&self) -> Vec<PendingAssetRequest> {
        self.store.lock().unwrap().pending_requests.clone()
    }

    /// Inserts an on-demand fetched asset into the virtual store and clears any
    /// matching queued pending requests so the next `poll_tasks()` resolves them.
    pub fn provide_asset(&self, url: &str, bytes: Vec<u8>) {
        self.provide_asset_with_options(url, None, None, bytes);
    }

    /// Inserts an on-demand fetched asset with optional redirected `final_url` and
    /// explicit `request_key` (for POST requests with distinct bodies).
    pub fn provide_asset_with_options(
        &self,
        url: &str,
        final_url: Option<&str>,
        request_key: Option<&str>,
        bytes: Vec<u8>,
    ) {
        let resolved = resolve_url_against(&self.base_url, url)
            .map(|u| u.to_string())
            .unwrap_or_else(|_| url.to_string());
        let store_key = request_key
            .map(str::trim)
            .filter(|k| !k.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| resolved.clone());
        let effective_final_url = final_url
            .map(str::trim)
            .filter(|u| !u.is_empty())
            .map(|u| {
                resolve_url_against(&self.base_url, u)
                    .map(|parsed| parsed.to_string())
                    .unwrap_or_else(|_| u.to_string())
            })
            .unwrap_or_else(|| resolved.clone());
        let mut guard = self.store.lock().unwrap();
        let store = &mut *guard;
        store.failed_assets.remove(&store_key);
        if request_key.is_none() {
            store.failed_assets.remove(url);
            store.failed_assets.remove(&resolved);
        }
        store
            .lazy_assets
            .insert(store_key, (effective_final_url, bytes));
        let lazy_assets = &store.lazy_assets;
        store.pending_requests.retain(|req| {
            lookup_lazy_asset(lazy_assets, &req.request_key, &req.resolved_url, &req.raw_url)
                .is_none()
        });
    }

    /// Marks an on-demand asset URL as failed so waiting `PendingAssetFuture`s
    /// resolve to a deterministic `ErrorResponse` on the next `poll_tasks()`.
    pub fn fail_asset(&self, url: &str, error_message: &str) {
        self.fail_asset_with_key(url, None, error_message);
    }

    /// Marks an on-demand asset request as failed with an optional explicit `request_key`.
    pub fn fail_asset_with_key(
        &self,
        url: &str,
        request_key: Option<&str>,
        error_message: &str,
    ) {
        let resolved = resolve_url_against(&self.base_url, url)
            .map(|u| u.to_string())
            .unwrap_or_else(|_| url.to_string());
        let store_key = request_key
            .map(str::trim)
            .filter(|k| !k.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| resolved.clone());
        let msg = if error_message.trim().is_empty() {
            "Virtual asset fetch failed".to_string()
        } else {
            error_message.to_string()
        };
        let mut guard = self.store.lock().unwrap();
        let store = &mut *guard;
        store.failed_assets.insert(store_key, msg);
        let failed = &store.failed_assets;
        store.pending_requests.retain(|req| {
            lookup_failure_strict(failed, &req.request_key, &req.resolved_url, &req.raw_url)
                .is_none()
        });
    }

    /// Synchronously polls all queued navigator tasks in deterministic FIFO order.
    /// Zero `wasm_bindgen_futures`, zero JS Promises, zero `externref`s.
    pub fn poll_tasks(&self) {
        let waker = noop_waker();
        let mut cx = Context::from_waker(&waker);
        for _round in 0..64 {
            let mut batch = {
                let mut q = self.tasks.lock().unwrap();
                if q.is_empty() {
                    break;
                }
                std::mem::take(&mut *q)
            };
            let mut made_progress = false;
            let mut pending = VecDeque::new();
            while let Some(mut fut) = batch.pop_front() {
                match fut.as_mut().poll(&mut cx) {
                    Poll::Ready(_) => {
                        made_progress = true;
                    }
                    Poll::Pending => {
                        pending.push_back(fut);
                    }
                }
            }
            if !pending.is_empty() {
                let mut q = self.tasks.lock().unwrap();
                while let Some(fut) = pending.pop_front() {
                    q.push_back(fut);
                }
            }
            if !made_progress {
                break;
            }
        }
    }
}

/// Pure-Rust deterministic `NavigatorBackend` backed by a virtual asset map
/// (`BTreeMap<String, Vec<u8>>`) with optional host-driven lazy asset fulfillment.
/// Never performs live network/filesystem I/O inside WASM.
pub struct VirtualNavigatorBackend {
    base_url: Url,
    store: Arc<Mutex<VirtualAssetStore>>,
    tasks: Arc<Mutex<VecDeque<OwnedFuture<(), LoaderError>>>>,
    lazy_assets_enabled: bool,
}

impl VirtualNavigatorBackend {
    #[allow(clippy::arc_with_non_send_sync)]
    pub fn new(
        swf_url: &str,
        assets: BTreeMap<String, Vec<u8>>,
    ) -> (Self, VirtualNavigatorHandle) {
        Self::new_with_options(swf_url, None, assets, false)
    }

    #[allow(clippy::arc_with_non_send_sync)]
    pub fn new_with_options(
        swf_url: &str,
        base_url: Option<&str>,
        assets: BTreeMap<String, Vec<u8>>,
        lazy_assets_enabled: bool,
    ) -> (Self, VirtualNavigatorHandle) {
        let resolved_base = resolve_virtual_base_url(swf_url, base_url);
        let manifest_sha256 = compute_asset_manifest_sha256(&assets);
        let has_assets = !assets.is_empty();
        let store = Arc::new(Mutex::new(VirtualAssetStore {
            prepacked_assets: assets,
            lazy_assets: BTreeMap::new(),
            failed_assets: BTreeMap::new(),
            pending_requests: Vec::new(),
        }));
        let tasks = Arc::new(Mutex::new(VecDeque::new()));
        let handle = VirtualNavigatorHandle {
            tasks: Arc::clone(&tasks),
            store: Arc::clone(&store),
            base_url: resolved_base.clone(),
            manifest_sha256,
            has_assets,
            lazy_assets_enabled,
        };
        (
            Self {
                base_url: resolved_base,
                store,
                tasks,
                lazy_assets_enabled,
            },
            handle,
        )
    }

    #[cfg(test)]
    pub(crate) fn lookup_asset(&self, url: &str) -> Option<(String, Vec<u8>)> {
        let guard = self.store.lock().unwrap();
        lookup_asset_in_map(&guard.prepacked_assets, &self.base_url, url)
    }
}

impl NavigatorBackend for VirtualNavigatorBackend {
    fn navigate_to_url(
        &self,
        _url: &str,
        _target: &str,
        _vars_method: Option<(NavigationMethod, IndexMap<String, String>)>,
    ) {
    }

    fn fetch(&self, request: Request) -> OwnedFuture<Box<dyn SuccessResponse>, ErrorResponse> {
        let raw_url = request.url().to_string();
        let resolved_url = resolve_url_against(&self.base_url, &raw_url)
            .map(|u| u.to_string())
            .unwrap_or_else(|_| raw_url.clone());
        let method = match request.method() {
            NavigationMethod::Get => "GET".to_string(),
            NavigationMethod::Post => "POST".to_string(),
        };
        let (body, content_type) = match request.body() {
            Some((bytes, mime)) => (Some(bytes.clone()), Some(mime.clone())),
            None => (None, None),
        };
        let request_key = make_lazy_asset_key(&resolved_url, &method, body.as_deref());

        let mut guard = self.store.lock().unwrap();
        if let Some((url, data)) =
            lookup_lazy_asset(&guard.lazy_assets, &request_key, &resolved_url, &raw_url).or_else(
                || {
                    lookup_asset_in_map(&guard.prepacked_assets, &self.base_url, &raw_url)
                        .or_else(|| {
                            lookup_asset_in_map(
                                &guard.prepacked_assets,
                                &self.base_url,
                                &resolved_url,
                            )
                        })
                },
            )
        {
            let resp: Box<dyn SuccessResponse> = Box::new(VirtualSuccessResponse {
                url,
                data,
                offset: 0,
            });
            return async_return(Ok(resp));
        }

        if !self.lazy_assets_enabled {
            return async_return(Err(create_specific_fetch_error(
                "Virtual asset not found in deterministic bundle",
                &raw_url,
                "",
            )));
        }

        if let Some(err_msg) =
            lookup_failure_strict(&guard.failed_assets, &request_key, &resolved_url, &raw_url)
        {
            return async_return(Err(create_specific_fetch_error(&err_msg, &raw_url, "")));
        }

        if !guard
            .pending_requests
            .iter()
            .any(|req| req.request_key == request_key)
        {
            guard.pending_requests.push(PendingAssetRequest {
                raw_url: raw_url.clone(),
                resolved_url: resolved_url.clone(),
                request_key: request_key.clone(),
                method,
                body,
                content_type,
            });
        }

        Box::pin(PendingAssetFuture {
            store: Arc::clone(&self.store),
            base_url: self.base_url.clone(),
            raw_url,
            resolved_url,
            request_key,
        })
    }

    fn resolve_url(&self, url: &str) -> Result<Url, ParseError> {
        resolve_url_against(&self.base_url, url)
    }

    fn spawn_future(&mut self, future: OwnedFuture<(), LoaderError>) {
        self.tasks.lock().unwrap().push_back(future);
    }

    fn pre_process_url(&self, url: Url) -> Url {
        url
    }

    fn connect_socket(
        &mut self,
        _host: String,
        _port: u16,
        _timeout: Duration,
        handle: SocketHandle,
        _receiver: Receiver<Vec<u8>>,
        sender: Sender<SocketAction>,
    ) {
        let _ = sender.try_send(SocketAction::Connect(handle, ConnectionState::Failed));
    }
}



/// Opt-in AVM `trace()` capture backend.
///
/// On `wasm32`, traces are emitted out-of-band directly to a JS host callback hook
/// with **zero** WASM linear memory writes or heap allocations so attaching a
/// `traceObserver` never perturbs raw `getStateHash()` parity across peers.
/// On native targets, traces are buffered in memory only when explicitly enabled.
#[derive(Clone)]
pub struct CaptureLogHandle {
    #[cfg(not(all(target_family = "wasm", feature = "wasm_bindgen_api")))]
    enabled: Arc<AtomicBool>,
    #[cfg(not(all(target_family = "wasm", feature = "wasm_bindgen_api")))]
    entries: Arc<Mutex<Vec<String>>>,
}

impl CaptureLogHandle {
    pub fn set_enabled(&self, #[allow(unused_variables)] enabled: bool) {
        #[cfg(not(all(target_family = "wasm", feature = "wasm_bindgen_api")))]
        {
            self.enabled.store(enabled, Ordering::Relaxed);
            if !enabled {
                self.entries.lock().unwrap().clear();
            }
        }
    }

    pub fn drain(&self) -> Vec<String> {
        #[cfg(not(all(target_family = "wasm", feature = "wasm_bindgen_api")))]
        {
            let mut lock = self.entries.lock().unwrap();
            std::mem::take(&mut *lock)
        }
        #[cfg(all(target_family = "wasm", feature = "wasm_bindgen_api"))]
        {
            Vec::new()
        }
    }
}

pub struct CaptureLogBackend {
    #[cfg(not(all(target_family = "wasm", feature = "wasm_bindgen_api")))]
    enabled: Arc<AtomicBool>,
    #[cfg(not(all(target_family = "wasm", feature = "wasm_bindgen_api")))]
    entries: Arc<Mutex<Vec<String>>>,
}

impl CaptureLogBackend {
    pub fn new() -> (Self, CaptureLogHandle) {
        #[cfg(not(all(target_family = "wasm", feature = "wasm_bindgen_api")))]
        {
            let enabled = Arc::new(AtomicBool::new(false));
            let entries = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    enabled: Arc::clone(&enabled),
                    entries: Arc::clone(&entries),
                },
                CaptureLogHandle { enabled, entries },
            )
        }
        #[cfg(all(target_family = "wasm", feature = "wasm_bindgen_api"))]
        {
            (Self {}, CaptureLogHandle {})
        }
    }
}

impl LogBackend for CaptureLogBackend {
    fn avm_trace(&self, message: &str) {
        #[cfg(all(target_family = "wasm", feature = "wasm_bindgen_api"))]
        {
            if crate::wasm_api::det_has_trace_observer() {
                crate::wasm_api::det_emit_trace(message);
            }
        }
        #[cfg(not(all(target_family = "wasm", feature = "wasm_bindgen_api")))]
        {
            if self.enabled.load(Ordering::Relaxed) {
                let mut lock = self.entries.lock().unwrap();
                if lock.len() < 4096 {
                    lock.push(message.to_string());
                }
            }
        }
    }

    fn avm_warning(&self, _message: &str) {}
}

/// Opt-in `fscommand()` capture provider.
///
/// Always returns `false` (matching `NullFsCommandProvider`) so enabling a host
/// handler can never alter AVM/Player control flow. On `wasm32`, events are
/// forwarded out-of-band directly to JS with zero WASM linear-memory mutations.
#[derive(Clone)]
pub struct CaptureFsCommandHandle {
    #[cfg(not(all(target_family = "wasm", feature = "wasm_bindgen_api")))]
    enabled: Arc<AtomicBool>,
    #[cfg(not(all(target_family = "wasm", feature = "wasm_bindgen_api")))]
    entries: Arc<Mutex<Vec<(String, String)>>>,
}

impl CaptureFsCommandHandle {
    pub fn set_enabled(&self, #[allow(unused_variables)] enabled: bool) {
        #[cfg(not(all(target_family = "wasm", feature = "wasm_bindgen_api")))]
        {
            self.enabled.store(enabled, Ordering::Relaxed);
            if !enabled {
                self.entries.lock().unwrap().clear();
            }
        }
    }

    pub fn drain(&self) -> Vec<(String, String)> {
        #[cfg(not(all(target_family = "wasm", feature = "wasm_bindgen_api")))]
        {
            let mut lock = self.entries.lock().unwrap();
            std::mem::take(&mut *lock)
        }
        #[cfg(all(target_family = "wasm", feature = "wasm_bindgen_api"))]
        {
            Vec::new()
        }
    }
}

pub struct CaptureFsCommandProvider {
    #[cfg(not(all(target_family = "wasm", feature = "wasm_bindgen_api")))]
    enabled: Arc<AtomicBool>,
    #[cfg(not(all(target_family = "wasm", feature = "wasm_bindgen_api")))]
    entries: Arc<Mutex<Vec<(String, String)>>>,
}

impl CaptureFsCommandProvider {
    pub fn new() -> (Self, CaptureFsCommandHandle) {
        #[cfg(not(all(target_family = "wasm", feature = "wasm_bindgen_api")))]
        {
            let enabled = Arc::new(AtomicBool::new(false));
            let entries = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    enabled: Arc::clone(&enabled),
                    entries: Arc::clone(&entries),
                },
                CaptureFsCommandHandle { enabled, entries },
            )
        }
        #[cfg(all(target_family = "wasm", feature = "wasm_bindgen_api"))]
        {
            (Self {}, CaptureFsCommandHandle {})
        }
    }
}

impl FsCommandProvider for CaptureFsCommandProvider {
    fn on_fs_command(&self, command: &str, args: &str) -> bool {
        #[cfg(all(target_family = "wasm", feature = "wasm_bindgen_api"))]
        {
            if crate::wasm_api::det_has_fscommand_handler() {
                crate::wasm_api::det_emit_fscommand(command, args);
            }
        }
        #[cfg(not(all(target_family = "wasm", feature = "wasm_bindgen_api")))]
        {
            if self.enabled.load(Ordering::Relaxed) {
                let mut lock = self.entries.lock().unwrap();
                if lock.len() < 1024 {
                    lock.push((command.to_string(), args.to_string()));
                }
            }
        }
        false
    }
}

/// Deterministic UI backend backed by an in-VM clipboard string stored strictly
/// inside Rust/WASM linear memory (never reading host OS clipboard), so `EditText`
/// `Copy`/`Cut`/`Paste` works deterministically and snapshots cleanly with page deltas.
struct DeterministicUiState {
    virtual_keyboard_open: AtomicBool,
    virtual_keyboard_open_seq: AtomicU32,
    mouse_visible: AtomicBool,
    mouse_cursor: AtomicU8,
}

impl Default for DeterministicUiState {
    fn default() -> Self {
        Self {
            virtual_keyboard_open: AtomicBool::new(false),
            virtual_keyboard_open_seq: AtomicU32::new(0),
            mouse_visible: AtomicBool::new(true),
            mouse_cursor: AtomicU8::new(0),
        }
    }
}

/// Host handle for inspecting non-simulation UI state requested by Flash
/// (such as mobile virtual keyboard visibility and mouse cursor/visibility).
#[derive(Clone, Default)]
pub struct DeterministicUiHandle {
    state: Arc<DeterministicUiState>,
}

impl DeterministicUiHandle {
    pub fn is_virtual_keyboard_open(&self) -> bool {
        self.state.virtual_keyboard_open.load(Ordering::Relaxed)
    }

    pub fn virtual_keyboard_open_seq(&self) -> u32 {
        self.state.virtual_keyboard_open_seq.load(Ordering::Relaxed)
    }

    pub fn mouse_visible(&self) -> bool {
        self.state.mouse_visible.load(Ordering::Relaxed)
    }

    pub fn mouse_cursor_code(&self) -> u8 {
        self.state.mouse_cursor.load(Ordering::Relaxed)
    }
}

pub struct DeterministicUiBackend {
    inner: NullUiBackend,
    clipboard: String,
    state: Arc<DeterministicUiState>,
}

impl DeterministicUiBackend {
    pub fn new() -> Self {
        Self::with_handle().0
    }

    pub fn with_handle() -> (Self, DeterministicUiHandle) {
        let state = Arc::new(DeterministicUiState::default());
        let handle = DeterministicUiHandle {
            state: Arc::clone(&state),
        };
        (
            Self {
                inner: NullUiBackend::new(),
                clipboard: String::new(),
                state,
            },
            handle,
        )
    }
}

impl Default for DeterministicUiBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl UiBackend for DeterministicUiBackend {
    fn mouse_visible(&self) -> bool {
        self.state.mouse_visible.load(Ordering::Relaxed)
    }

    fn set_mouse_visible(&mut self, visible: bool) {
        self.state.mouse_visible.store(visible, Ordering::Relaxed);
        self.inner.set_mouse_visible(visible);
    }

    fn set_mouse_cursor(&mut self, cursor: MouseCursor) {
        let code = match cursor {
            MouseCursor::Arrow => 0,
            MouseCursor::Hand => 1,
            MouseCursor::IBeam => 2,
            MouseCursor::Grab => 3,
        };
        self.state.mouse_cursor.store(code, Ordering::Relaxed);
        self.inner.set_mouse_cursor(cursor);
    }

    fn clipboard_content(&mut self) -> String {
        self.clipboard.clone()
    }

    fn set_clipboard_content(&mut self, content: String) {
        self.clipboard = content;
    }

    fn set_fullscreen(&mut self, is_full: bool) -> Result<(), FullscreenError> {
        self.inner.set_fullscreen(is_full)
    }

    fn display_root_movie_download_failed_message(&self, invalid_swf: bool, fetch_error: String) {
        self.inner
            .display_root_movie_download_failed_message(invalid_swf, fetch_error);
    }

    fn message(&self, message: &str) {
        self.inner.message(message);
    }

    fn display_unsupported_video(&self, url: url::Url) {
        self.inner.display_unsupported_video(url);
    }

    fn load_device_font(&self, query: &FontQuery, register: &mut dyn FnMut(FontDefinition)) {
        self.inner.load_device_font(query, register);
    }

    fn sort_device_fonts(
        &self,
        query: &FontQuery,
        register: &mut dyn FnMut(FontDefinition),
    ) -> Vec<FontQuery> {
        self.inner.sort_device_fonts(query, register)
    }

    fn open_virtual_keyboard(&self) {
        self.state
            .virtual_keyboard_open
            .store(true, Ordering::Relaxed);
        self.state
            .virtual_keyboard_open_seq
            .fetch_add(1, Ordering::Relaxed);
        self.inner.open_virtual_keyboard();
    }

    fn close_virtual_keyboard(&self) {
        self.state
            .virtual_keyboard_open
            .store(false, Ordering::Relaxed);
        self.inner.close_virtual_keyboard();
    }

    fn language(&self) -> LanguageIdentifier {
        self.inner.language()
    }

    fn display_file_open_dialog(&mut self, filters: Vec<FileFilter>) -> Option<DialogResultFuture> {
        self.inner.display_file_open_dialog(filters)
    }

    fn display_file_open_dialog_multiple(
        &mut self,
        filters: Vec<FileFilter>,
    ) -> Option<MultiDialogResultFuture> {
        self.inner.display_file_open_dialog_multiple(filters)
    }

    fn close_file_dialog(&mut self) {
        self.inner.close_file_dialog();
    }

    fn display_file_save_dialog(
        &mut self,
        file_name: String,
        domain: String,
    ) -> Option<DialogResultFuture> {
        self.inner.display_file_save_dialog(file_name, domain)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soft_canvas_mask_teardown_does_not_paint_mask_geometry() {
        let mut rgba = vec![0u8; 8 * 8 * 4];
        let bounds = PixelRegion::for_whole_size(8, 8);
        let shapes = BTreeMap::new();
        let bitmaps = BTreeMap::new();

        let mask_rect = ProxyMatrix {
            a: 4.0,
            b: 0.0,
            c: 0.0,
            d: 8.0,
            tx: 0.0,
            ty: 0.0,
        };
        let full_rect = ProxyMatrix {
            a: 8.0,
            b: 0.0,
            c: 0.0,
            d: 8.0,
            tx: 0.0,
            ty: 0.0,
        };
        let blue = ProxyColor {
            r: 0,
            g: 0,
            b: 255,
            a: 255,
        };
        let red = ProxyColor {
            r: 255,
            g: 0,
            b: 0,
            a: 255,
        };

        let commands = vec![
            ProxyCommand::PushMask,
            ProxyCommand::DrawRect {
                color: blue,
                matrix: mask_rect,
            },
            ProxyCommand::ActivateMask,
            ProxyCommand::DrawRect {
                color: red,
                matrix: full_rect,
            },
            ProxyCommand::DeactivateMask,
            ProxyCommand::DrawRect {
                color: blue,
                matrix: mask_rect,
            },
            ProxyCommand::PopMask,
        ];

        {
            let mut canvas = SoftCanvas::new(8, 8, bounds, &mut rgba);
            rasterize_commands(
                &mut canvas,
                &commands,
                &shapes,
                &bitmaps,
                ProxyMatrix::identity(),
                BlendMode::Normal as u8,
            );
        }

        let inside = (4 * 8 + 1) * 4;
        assert_eq!(&rgba[inside..inside + 4], &[255, 0, 0, 255]);

        let outside = (4 * 8 + 6) * 4;
        assert_eq!(&rgba[outside..outside + 4], &[0, 0, 0, 0]);
    }

    #[test]
    fn premul_color_transform_preserves_valid_premultiplied_invariants() {
        let ct = ProxyColorTransform {
            r_mul: 0.5,
            g_mul: 1.0,
            b_mul: 1.0,
            a_mul: 0.5,
            r_add: 40,
            g_add: 0,
            b_add: 0,
            a_add: 0,
        };

        let zero = ct.apply_premul_rgba(ProxyColor {
            r: 0,
            g: 0,
            b: 0,
            a: 0,
        });
        assert_eq!((zero.r, zero.g, zero.b, zero.a), (0, 0, 0, 0));

        let semi = ct.apply_premul_rgba(ProxyColor {
            r: 100,
            g: 50,
            b: 0,
            a: 128,
        });
        assert!(semi.r <= semi.a && semi.g <= semi.a && semi.b <= semi.a);
        assert_eq!(semi.a, 64);
        assert!((i32::from(semi.r) - 35).abs() <= 1, "got {semi:?}");
    }

    #[test]
    fn virtual_navigator_rejects_ambiguous_basename_fallback() {
        let mut assets = BTreeMap::new();
        assets.insert("level1/data.xml".to_string(), b"L1".to_vec());
        assets.insert("level2/data.xml".to_string(), b"L2".to_vec());
        assets.insert("shared/unique.xml".to_string(), b"UNIQ".to_vec());

        let (nav, _handle) =
            VirtualNavigatorBackend::new("https://game.local/main.swf", assets);

        assert_eq!(
            nav.lookup_asset("level1/data.xml").map(|(_, d)| d),
            Some(b"L1".to_vec())
        );
        assert_eq!(
            nav.lookup_asset("level2/data.xml").map(|(_, d)| d),
            Some(b"L2".to_vec())
        );
        assert_eq!(nav.lookup_asset("level3/data.xml"), None);
        let (url, data) = nav.lookup_asset("other/unique.xml").unwrap();
        assert_eq!(url, "https://game.local/other/unique.xml");
        assert_eq!(data, b"UNIQ".to_vec());
    }

    #[test]
    fn submit_frame_rasterizes_cache_entries_and_guards_no_draw_digest() {
        let (mut backend, handle) = ProxyRenderBackend::new(ViewportDimensions {
            width: 64,
            height: 64,
            scale_factor: 1.0,
        });

        // Submit a normal non-empty frame first
        let mut real_cmds = CommandList::new();
        real_cmds.commands.push(Command::DrawRect {
            color: Color { r: 255, g: 0, b: 0, a: 255 },
            matrix: Matrix::scale(10.0, 10.0),
        });
        backend.submit_frame(Color::WHITE, real_cmds, Vec::new());
        let real_digest = handle.last_render_digest();
        assert_ne!(real_digest, 0);

        // Create an empty cache texture and submit a cache-only `render_no_draw` pass
        let cache_bmp = backend
            .create_empty_texture(NonZeroU32::new(8).unwrap(), NonZeroU32::new(8).unwrap())
            .unwrap();
        let cache_id = extract_bitmap_id(&cache_bmp).unwrap();
        // Drain initial dirty bitmaps so we verify submit_frame marks it dirty again
        let _ = handle.encode_frame_packet(0, &[], 0);

        let mut cache_cmds = CommandList::new();
        cache_cmds.commands.push(Command::DrawRect {
            color: Color { r: 0, g: 255, b: 0, a: 255 },
            matrix: Matrix::scale(8.0, 8.0),
        });
        handle.set_suppress_frame_submit(true);
        backend.submit_frame(
            Color::WHITE,
            CommandList::new(),
            vec![BitmapCacheEntry {
                handle: cache_bmp.clone(),
                commands: cache_cmds.clone(),
                clear: Color::from_rgba(0),
                filters: Vec::new(),
            }],
        );
        handle.set_suppress_frame_submit(false);

        // Digest must NOT have been clobbered by the suppressed render_no_draw pass
        assert_eq!(
            handle.last_render_digest(),
            real_digest,
            "cache-only render_no_draw pass must preserve last_render_digest"
        );

        // During suppressed (render=false) frames, cacheAsBitmap rasterization is lazily deferred
        // to avoid burning CPU time on Run-Ahead / headless fast-forward frames.
        assert_eq!(backend.pending_cache_entries.len(), 1);
        assert_eq!(extract_bitmap_id(&cache_bmp), Some(cache_id));

        // Also ensure moving the sole remaining handle into `cache_entries` does not deadlock on Drop
        let transient_bmp = backend
            .create_empty_texture(NonZeroU32::new(4).unwrap(), NonZeroU32::new(4).unwrap())
            .unwrap();
        handle.set_suppress_frame_submit(true);
        backend.submit_frame(
            Color::WHITE,
            CommandList::new(),
            vec![BitmapCacheEntry {
                handle: transient_bmp,
                commands: CommandList::new(),
                clear: Color::from_rgba(0),
                filters: Vec::new(),
            }],
        );
        handle.set_suppress_frame_submit(false);
        assert_eq!(handle.last_render_digest(), real_digest);

        // Next rendered submit_frame MUST flush the deferred cache_bmp into CCH1 without
        // wasting CPU SoftCanvas rasterization or raw RGBA dirty_bitmaps upload, while
        // lazily materializing opaque green pixels on demand when a CPU reader inspects it!
        backend.submit_frame(Color::WHITE, CommandList::new(), Vec::new());
        {
            let mut st = backend.state.lock().unwrap();
            assert!(
                st.dirty_vector_caches.contains(&cache_id),
                "deferred cache bitmap must be emitted via CCH1 after rendered submit_frame"
            );
            assert!(
                !st.dirty_bitmaps.contains(&cache_id),
                "CCH1-backed cache bitmap must NOT be redundantly uploaded in dirty_bitmaps"
            );
            assert!(
                st.bitmaps.get(&cache_id).unwrap().rgba.is_empty(),
                "CCH1-backed cache bitmap must defer CPU RGBA allocation until needed"
            );
            materialize_bitmap_rgba_locked(&mut st, cache_id, 0);
            let stored = st.bitmaps.get(&cache_id).unwrap();
            // Pixel (2, 2) should be opaque green (r=0, g=255, b=0, a=255)
            let off = (2 * 8 + 2) * 4;
            assert_eq!(&stored.rgba[off..off + 4], &[0, 255, 0, 255]);
        }
        assert_ne!(
            handle.last_render_digest(),
            real_digest,
            "real render: true empty-stage frame must update last_render_digest"
        );
        drop(cache_bmp);
        drop(cache_cmds);
    }

    #[test]
    fn update_texture_inverted_region_does_not_panic() {
        let (mut backend, _handle) = ProxyRenderBackend::new(ViewportDimensions {
            width: 32,
            height: 32,
            scale_factor: 1.0,
        });
        let bmp = backend
            .create_empty_texture(NonZeroU32::new(8).unwrap(), NonZeroU32::new(8).unwrap())
            .unwrap();
        let src = Bitmap::new(8, 8, ruffle_render::bitmap::BitmapFormat::Rgba, vec![255u8; 8 * 8 * 4]);
        let inverted = PixelRegion {
            x_min: 6,
            x_max: 2,
            y_min: 0,
            y_max: 4,
        };
        backend
            .update_texture(&bmp, src, inverted)
            .expect("inverted PixelRegion must not panic");
    }

    #[test]
    fn stroke_with_premultiplied_bitmap_fill_preserves_premul_invariant() {
        let mut bitmaps = BTreeMap::new();
        // Premultiplied 50% alpha red pixel: r=128, g=0, b=0, a=128
        bitmaps.insert(
            1,
            StoredBitmap {
                id: 1,
                width: 2,
                height: 2,
                rgba: [128, 0, 0, 128].repeat(4),
            },
        );
        let mut shapes = BTreeMap::new();
        shapes.insert(
            1,
            StoredShape {
                id: 1,
                paths: vec![ProxyDrawPath::Stroke {
                    width: 4.0,
                    cap: 0,
                    end_cap: 0,
                    join: 0,
                    miter_limit: 3.0,
                    style: ProxyFillStyle::Bitmap {
                        bitmap_id: 1,
                        matrix: ProxyMatrix::identity(),
                        is_repeating: true,
                        is_smoothed: false,
                    },
                    is_closed: false,
                    allow_scale_x: true,
                    allow_scale_y: true,
                    is_pixel_hinted: false,
                    allow_close: true,
                    ops: vec![
                        ProxyDrawOp::M { x: 2.0, y: 8.0 },
                        ProxyDrawOp::L { x: 14.0, y: 8.0 },
                    ],
                }],
                retained_bitmaps: Vec::new(),
                content_hash: 0,
                encoded_paths: Vec::new(),
            },
        );
        let mut dst = vec![0u8; 16 * 16 * 4];
        let bounds = PixelRegion::for_whole_size(16, 16);
        {
            let mut canvas = SoftCanvas::new(16, 16, bounds, &mut dst);
            rasterize_commands(
                &mut canvas,
                &[ProxyCommand::RenderShape {
                    shape_id: 1,
                    matrix: ProxyMatrix::identity(),
                    color_transform: ProxyColorTransform::identity(),
                }],
                &shapes,
                &bitmaps,
                ProxyMatrix::identity(),
                BlendMode::Normal as u8,
            );
        }
        // Center of the horizontal stroke at (8, 8): premul r should be ~128 (NOT ~64 from double-premul!)
        let off = (8 * 16 + 8) * 4;
        assert_eq!(dst[off + 3], 128, "alpha should be 128");
        assert!(
            (i32::from(dst[off]) - 128).abs() <= 1,
            "premultiplied stroke bitmap must not be double-premultiplied, got {:?}",
            &dst[off..off + 4]
        );
    }

    #[test]
    fn soft_canvas_alpha_and_erase_zero_source_alpha_semantics() {
        let mut dst = vec![0u8; 4 * 4 * 4];
        for px in dst.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[200, 100, 50, 255]);
        }
        let bounds = PixelRegion::for_whole_size(4, 4);
        {
            let mut canvas = SoftCanvas::new(4, 4, bounds, &mut dst);
            // BlendMode::Alpha with sa=0 must clear destination alpha & RGB to 0
            canvas.blend_straight(0, 0, 255, 255, 255, 0, BlendMode::Alpha as u8);
            canvas.blend_premul(1, 0, 0, 0, 0, 0, BlendMode::Alpha as u8);
            // BlendMode::Erase with sa=0 must leave destination intact
            canvas.blend_straight(2, 0, 255, 255, 255, 0, BlendMode::Erase as u8);
            canvas.blend_premul(3, 0, 0, 0, 0, 0, BlendMode::Erase as u8);
        }
        assert_eq!(&dst[0..4], &[0, 0, 0, 0], "Alpha sa=0 straight must clear dst");
        assert_eq!(&dst[4..8], &[0, 0, 0, 0], "Alpha pa=0 premul must clear dst");
        assert_eq!(&dst[8..12], &[200, 100, 50, 255], "Erase sa=0 straight must preserve dst");
        assert_eq!(&dst[12..16], &[200, 100, 50, 255], "Erase pa=0 premul must preserve dst");
    }

    #[test]
    fn soft_canvas_layer_blend_isolates_inner_erase_from_background() {
        let mut dst = vec![0u8; 8 * 8 * 4];
        let bounds = PixelRegion::for_whole_size(8, 8);
        let shapes = BTreeMap::new();
        let bitmaps = BTreeMap::new();
        let full = ProxyMatrix { a: 8.0, b: 0.0, c: 0.0, d: 8.0, tx: 0.0, ty: 0.0 };
        let hole = ProxyMatrix { a: 4.0, b: 0.0, c: 0.0, d: 4.0, tx: 2.0, ty: 2.0 };
        let cmds = vec![
            // Opaque green background
            ProxyCommand::DrawRect {
                color: ProxyColor { r: 0, g: 200, b: 0, a: 255 },
                matrix: full,
            },
            // Isolated BlendMode::Layer: red fill with an Erase hole in the center
            ProxyCommand::Blend {
                mode: BlendMode::Layer as u8,
                commands: vec![
                    ProxyCommand::DrawRect {
                        color: ProxyColor { r: 220, g: 0, b: 0, a: 255 },
                        matrix: full,
                    },
                    ProxyCommand::Blend {
                        mode: BlendMode::Erase as u8,
                        commands: vec![ProxyCommand::DrawRect {
                            color: ProxyColor { r: 255, g: 255, b: 255, a: 255 },
                            matrix: hole,
                        }],
                    },
                ],
            },
        ];
        {
            let mut canvas = SoftCanvas::new(8, 8, bounds, &mut dst);
            rasterize_commands(
                &mut canvas,
                &cmds,
                &shapes,
                &bitmaps,
                ProxyMatrix::identity(),
                BlendMode::Normal as u8,
            );
        }
        // Corner (0,0): red layer sits on top of green
        assert_eq!(&dst[0..4], &[220, 0, 0, 255]);
        // Center (4,4): inner Erase punched through red layer only, revealing green background!
        let center = (4 * 8 + 4) * 4;
        assert_eq!(
            &dst[center..center + 4],
            &[0, 200, 0, 255],
            "BlendMode::Layer must isolate inner Erase from background"
        );
    }

    #[test]
    fn virtual_navigator_resolves_relative_paths_under_canonical_sha_url() {
        let mut assets = BTreeMap::new();
        assets.insert("sub/data.txt".to_string(), b"hello-det".to_vec());
        let (nav, _handle) = VirtualNavigatorBackend::new(
            "https://ruffle.det/0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef/movie.swf",
            assets,
        );
        let found = nav.lookup_asset("./sub/data.txt?v=1");
        assert!(found.is_some(), "relative path under canonical SHA URL must resolve");
        assert_eq!(found.unwrap().1, b"hello-det");
    }

    #[test]
    fn soft_canvas_difference_blend_premultiplied_formula() {
        // Semi-transparent white (50% alpha -> premul sr=128, sa=0.5) over opaque red (dr=255, da=1.0)
        // W3C premultiplied Difference: sr + dr - 2*min(sr*da, dr*sa) = 128 + 255 - 2*min(128, 127.5) = 128
        let mut rgba = vec![255, 0, 0, 255];
        let bounds = PixelRegion::for_whole_size(1, 1);
        let mut canvas = SoftCanvas::new(1, 1, bounds, &mut rgba);
        canvas.blend_premul(0, 0, 128, 128, 128, 128, BlendMode::Difference as u8);
        assert!((i16::from(rgba[0]) - 128).abs() <= 2, "got r={}", rgba[0]);
        assert!((i16::from(rgba[1]) - 128).abs() <= 2, "got g={}", rgba[1]);
        assert!((i16::from(rgba[2]) - 128).abs() <= 2, "got b={}", rgba[2]);
        assert_eq!(rgba[3], 255);
    }

    #[test]
    fn sample_gradient_supports_reflect_repeat_and_linear_rgb() {
        let stops = [
            ProxyGradientStop {
                ratio: 0.0,
                color: ProxyColor { r: 0, g: 0, b: 0, a: 255 },
            },
            ProxyGradientStop {
                ratio: 1.0,
                color: ProxyColor { r: 255, g: 255, b: 255, a: 255 },
            },
        ];
        // Reflect at t=1.25 maps to 0.75 (~191 in sRGB)
        let reflected = sample_gradient(&stops, 1.25, 1, 0);
        assert!((i16::from(reflected.r) - 191).abs() <= 1, "reflect r={}", reflected.r);
        // Repeat at t=1.25 maps to 0.25 (~64 in sRGB)
        let repeated = sample_gradient(&stops, 1.25, 2, 0);
        assert!((i16::from(repeated.r) - 64).abs() <= 1, "repeat r={}", repeated.r);
        // LinearRGB midpoint at t=0.5 is perceptual ~188 (brighter than sRGB midpoint 128)
        let linear_mid = sample_gradient(&stops, 0.5, 0, 1);
        assert!(linear_mid.r > 180 && linear_mid.r < 195, "linear midpoint r={}", linear_mid.r);
    }

    #[test]
    fn soft_canvas_focal_radial_gradient_keeps_fixed_unit_outer_circle() {
        let style = ProxyFillStyle::RadialGradient {
            matrix: ProxyMatrix {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 1.0,
                tx: 0.0,
                ty: 0.0,
            },
            stops: vec![
                ProxyGradientStop {
                    ratio: 0.0,
                    color: ProxyColor { r: 0, g: 0, b: 0, a: 255 },
                },
                ProxyGradientStop {
                    ratio: 1.0,
                    color: ProxyColor { r: 255, g: 255, b: 255, a: 255 },
                },
            ],
            focal_point: 0.5,
            spread: 0,
            interpolation: 0,
        };
        let ct = ProxyColorTransform::identity();
        let bitmaps = BTreeMap::new();
        // At focal point (0.5 * 819.2, 0), t == 0 -> black
        let (at_focal, _) = sample_fill_style(&style, 409.6, 0.0, ct, &bitmaps);
        assert_eq!(at_focal.r, 0, "focal point must sample t=0");
        // Both outer circle edges (-819.2, 0) and (+819.2, 0) must sample t=1 -> white
        let (at_right_edge, _) = sample_fill_style(&style, 819.2, 0.0, ct, &bitmaps);
        let (at_left_edge, _) = sample_fill_style(&style, -819.2, 0.0, ct, &bitmaps);
        assert_eq!(at_right_edge.r, 255, "right unit-circle edge must sample t=1");
        assert_eq!(at_left_edge.r, 255, "left unit-circle edge must sample t=1");
        // Midpoint between focal (0.5) and right edge (1.0) is 0.75 -> t == 0.5 (~128)
        let (at_mid_right, _) = sample_fill_style(&style, 0.75 * 819.2, 0.0, ct, &bitmaps);
        assert!((i16::from(at_mid_right.r) - 128).abs() <= 2, "got r={}", at_mid_right.r);
    }

    #[test]
    fn deterministic_ui_backend_clipboard_stays_in_vm() {
        let mut ui = DeterministicUiBackend::new();
        assert_eq!(ui.clipboard_content(), "");
        ui.set_clipboard_content("det-clipboard".to_string());
        assert_eq!(ui.clipboard_content(), "det-clipboard");
    }

    #[test]
    fn proxy_render_backend_caps_oversized_textures_and_pixelbender_bytes() {
        let (mut backend, _handle) = ProxyRenderBackend::new(ViewportDimensions {
            width: 100,
            height: 100,
            scale_factor: 1.0,
        });

        // Oversized dimension (> MAX_TEXTURE_DIM) and oversized total bytes (> MAX_TEXTURE_BYTES)
        assert!(matches!(
            backend.create_empty_texture(
                NonZeroU32::new(MAX_TEXTURE_DIM + 1).unwrap(),
                NonZeroU32::new(1).unwrap(),
            ),
            Err(Error::TooLarge)
        ));
        assert!(matches!(
            backend.create_empty_texture(
                NonZeroU32::new(MAX_TEXTURE_DIM).unwrap(),
                NonZeroU32::new(MAX_TEXTURE_DIM).unwrap(),
            ),
            Err(Error::TooLarge)
        ));
        // Valid texture succeeds
        assert!(
            backend
                .create_empty_texture(
                    NonZeroU32::new(64).unwrap(),
                    NonZeroU32::new(64).unwrap(),
                )
                .is_ok()
        );

        let shader = backend
            .compile_pixelbender_shader(PixelBenderShader {
                name: "dummy".into(),
                version: 1,
                params: Vec::new(),
                metadata: Vec::new(),
                operations: Vec::new(),
            })
            .expect("compile dummy shader");

        // Script-controlled 65535x65535 PixelBender Bytes target must return Err(Error::TooLarge), never OOM
        let huge = backend.run_pixelbender_shader(
            shader.clone(),
            &[],
            &PixelBenderTarget::Bytes {
                width: 65535,
                height: 65535,
            },
        );
        assert!(matches!(huge, Err(Error::TooLarge)));

        // Valid small PixelBender Bytes target succeeds deterministically
        let ok = backend
            .run_pixelbender_shader(
                shader,
                &[],
                &PixelBenderTarget::Bytes {
                    width: 8,
                    height: 8,
                },
            )
            .expect("small pixelbender bytes should succeed");
        match ok {
            PixelBenderOutput::Bytes(b) => assert_eq!(b.len(), 8 * 8 * 4 * 4),
            _ => panic!("expected PixelBenderOutput::Bytes"),
        }
    }

    #[test]
    fn softcanvas_srgb_lut_and_offscreen_depth_cap() {
        // Every 8-bit sRGB channel value must round-trip cleanly through LUT -> libm::powf.
        for v in 0u8..=255u8 {
            let lin = srgb_u8_to_linear(v);
            assert!(lin.is_finite() && (0.0..=1.0).contains(&lin));
            assert_eq!(
                linear_to_srgb_u8(lin),
                v,
                "sRGB LUT round-trip mismatch at channel value {v}"
            );
        }

        // Deeply nested offscreen Blend::Layer commands (> MAX_OFFSCREEN_DEPTH) must terminate
        // cleanly without panicking or blowing the scratch-byte cap.
        let mut nested = vec![ProxyCommand::DrawRect {
            color: ProxyColor {
                r: 200,
                g: 100,
                b: 50,
                a: 255,
            },
            matrix: ProxyMatrix::identity(),
        }];
        for _ in 0..(MAX_OFFSCREEN_DEPTH + 4) {
            nested = vec![ProxyCommand::Blend {
                mode: 2, // BlendMode::Layer
                commands: nested,
            }];
        }
        let mut rgba = vec![0u8; 32 * 32 * 4];
        let mut canvas = SoftCanvas::new(
            32,
            32,
            PixelRegion {
                x_min: 0,
                y_min: 0,
                x_max: 32,
                y_max: 32,
            },
            &mut rgba,
        );
        rasterize_commands(
            &mut canvas,
            &nested,
            &BTreeMap::new(),
            &BTreeMap::new(),
            ProxyMatrix::identity(),
            0,
        );
    }

    #[test]
    fn deterministic_ui_backend_tracks_virtual_keyboard_state_and_sequence() {
        let (ui, handle) = DeterministicUiBackend::with_handle();
        assert!(!handle.is_virtual_keyboard_open());
        assert_eq!(handle.virtual_keyboard_open_seq(), 0);

        ui.open_virtual_keyboard();
        assert!(handle.is_virtual_keyboard_open());
        assert_eq!(handle.virtual_keyboard_open_seq(), 1);

        // Re-opening while already open must still bump sequence so hosts can
        // re-raise a dismissed mobile keyboard when the user re-taps the field.
        ui.open_virtual_keyboard();
        assert!(handle.is_virtual_keyboard_open());
        assert_eq!(handle.virtual_keyboard_open_seq(), 2);

        ui.close_virtual_keyboard();
        assert!(!handle.is_virtual_keyboard_open());
        assert_eq!(handle.virtual_keyboard_open_seq(), 2);
    }

    #[test]
    fn soft_canvas_diagonal_polygon_is_antialiased() {
        // Right triangle covering lower-left half of 16x16 canvas:
        // (0, 0) -> (16, 16) -> (0, 16) -> (0, 0).
        // Interior pixels must be exact 255, exterior exact 0, and diagonal edge pixels
        // must have smooth partial alpha (~128) instead of binary 0/255 aliasing.
        let mut rgba = vec![0u8; 16 * 16 * 4];
        let bounds = PixelRegion::for_whole_size(16, 16);
        let subpaths = vec![vec![
            (0.0, 0.0),
            (16.0, 16.0),
            (0.0, 16.0),
            (0.0, 0.0),
        ]];
        let style = ProxyFillStyle::Color {
            color: ProxyColor {
                r: 255,
                g: 255,
                b: 255,
                a: 255,
            },
        };
        {
            let mut canvas = SoftCanvas::new(16, 16, bounds, &mut rgba);
            rasterize_polygon_scanline(
                &mut canvas,
                &subpaths,
                false,
                &style,
                None,
                ProxyColorTransform::identity(),
                &BTreeMap::new(),
                BlendMode::Normal as u8,
                None,
            );
        }
        // Strictly inside (x=2, y=12): exact 255
        assert_eq!(rgba[(12 * 16 + 2) * 4 + 3], 255);
        // Strictly outside (x=12, y=2): exact 0
        assert_eq!(rgba[(2 * 16 + 12) * 4 + 3], 0);
        // On diagonal (x=8, y=8): analytical coverage is 0.5 -> alpha ~128
        let diag_a = rgba[(8 * 16 + 8) * 4 + 3];
        assert!(
            (110..=145).contains(&diag_a),
            "expected smooth partial alpha (~128) on diagonal pixel, got {diag_a}"
        );
    }

    #[test]
    fn rfd2_appends_cch1_vector_cache_chunk_and_evicts_on_mutation_or_drop() {
        let (mut backend, handle) = ProxyRenderBackend::new(ViewportDimensions {
            width: 32,
            height: 32,
            scale_factor: 1.0,
        });
        let cache_bmp = backend
            .create_empty_texture(NonZeroU32::new(16).unwrap(), NonZeroU32::new(16).unwrap())
            .unwrap();
        let cache_id = extract_bitmap_id(&cache_bmp).unwrap();
        // Drain initial dirty texture before submitting cacheAsBitmap entry
        let initial_pkt = handle.encode_frame_packet(0, &[], 0);
        assert!(
            !initial_pkt.windows(4).any(|w| w == VECTOR_CACHE_CHUNK_MAGIC),
            "packets without dirty vector caches must omit CCH1"
        );

        let mut cache_cmds = CommandList::new();
        cache_cmds.commands.push(Command::DrawRect {
            color: Color {
                r: 255,
                g: 220,
                b: 0,
                a: 255,
            },
            matrix: Matrix::translate(swf::Twips::from_pixels(4.0), swf::Twips::from_pixels(4.0))
                * Matrix::scale(8.0, 8.0),
        });
        let glow = Filter::GlowFilter(swf::GlowFilter {
            color: Color {
                r: 0,
                g: 0,
                b: 0,
                a: 255,
            },
            blur_x: swf::Fixed16::from_f32(3.0),
            blur_y: swf::Fixed16::from_f32(3.0),
            strength: swf::Fixed8::from_f32(2.0),
            flags: swf::GlowFilterFlags::COMPOSITE_SOURCE | swf::GlowFilterFlags::from_passes(1),
        });
        let blur = Filter::BlurFilter(swf::BlurFilter {
            blur_x: swf::Fixed16::from_f32(2.0),
            blur_y: swf::Fixed16::from_f32(2.0),
            flags: swf::BlurFilterFlags::from_passes(1),
        });
        backend.submit_frame(
            Color::WHITE,
            CommandList::new(),
            vec![BitmapCacheEntry {
                handle: cache_bmp.clone(),
                commands: cache_cmds,
                clear: Color::from_rgba(0),
                filters: vec![glow, blur],
            }],
        );

        let pkt1 = handle.encode_frame_packet(1, &[], 0);
        let cch1_pos = pkt1
            .windows(4)
            .position(|w| w == VECTOR_CACHE_CHUNK_MAGIC)
            .expect("dirty cacheAsBitmap entry must append CCH1 chunk");
        let vc_count = u32::from_le_bytes(pkt1[cch1_pos + 4..cch1_pos + 8].try_into().unwrap());
        let vc_id = u32::from_le_bytes(pkt1[cch1_pos + 8..cch1_pos + 12].try_into().unwrap());
        let vc_w = u32::from_le_bytes(pkt1[cch1_pos + 12..cch1_pos + 16].try_into().unwrap());
        let vc_h = u32::from_le_bytes(pkt1[cch1_pos + 16..cch1_pos + 20].try_into().unwrap());
        assert_eq!(vc_count, 1);
        assert_eq!(vc_id, cache_id);
        assert_eq!((vc_w, vc_h), (16, 16));

        // Subsequent frame with no dirty cacheAsBitmap entries must omit CCH1
        let pkt2 = handle.encode_frame_packet(2, &[], 0);
        assert!(
            !pkt2.windows(4).any(|w| w == VECTOR_CACHE_CHUNK_MAGIC),
            "clean frame must not re-emit CCH1"
        );

        // mark_all_resources_dirty() (rollback/restore sync) must re-emit CCH1
        handle.mark_all_resources_dirty();
        let pkt3 = handle.encode_frame_packet(3, &[], 0);
        assert!(
            pkt3.windows(4).any(|w| w == VECTOR_CACHE_CHUNK_MAGIC),
            "mark_all_resources_dirty must re-emit CCH1"
        );

        // Direct BitmapData pixel mutation via update_texture() must evict vector cache
        let src = Bitmap::new(
            16,
            16,
            ruffle_render::bitmap::BitmapFormat::Rgba,
            vec![128u8; 16 * 16 * 4],
        );
        backend
            .update_texture(&cache_bmp, src, PixelRegion::for_whole_size(16, 16))
            .unwrap();
        assert!(
            !backend.state.lock().unwrap().vector_caches.contains_key(&cache_id),
            "update_texture must evict stale vector cache"
        );

        // Dropping handle clears vector_caches cleanly as well
        drop(cache_bmp);
        assert!(backend.state.lock().unwrap().vector_caches.is_empty());
    }

    #[test]
    fn virtual_navigator_respects_custom_base_url_and_lazy_asset_resolution() {
        let (nav, handle) = VirtualNavigatorBackend::new_with_options(
            "https://sitelock.example/games/preloader.swf",
            Some("https://cdn.example/hw/v1_87"),
            BTreeMap::new(),
            true,
        );
        // Trailing slash is normalized like upstream Ruffle (`web/src/navigator.rs`).
        assert_eq!(handle.base_url_str(), "https://cdn.example/hw/v1_87/");
        assert_eq!(
            nav.resolve_url("game_e_v1_87_g.swf").unwrap().as_str(),
            "https://cdn.example/hw/v1_87/game_e_v1_87_g.swf"
        );
        assert!(!handle.has_pending_asset_requests());

        // Fetch queues a PendingAssetRequest and stays Pending until provided.
        let mut fut = nav.fetch(Request::get("game_e_v1_87_g.swf".to_string()));
        let waker = noop_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
        assert!(handle.has_pending_asset_requests());
        let pending = handle.pending_asset_requests();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].raw_url, "game_e_v1_87_g.swf");
        assert_eq!(
            pending[0].resolved_url,
            "https://cdn.example/hw/v1_87/game_e_v1_87_g.swf"
        );

        handle.provide_asset(
            "https://cdn.example/hw/v1_87/game_e_v1_87_g.swf",
            b"CWS_DUMMY".to_vec(),
        );
        assert!(!handle.has_pending_asset_requests());
        let resp = match fut.as_mut().poll(&mut cx) {
            Poll::Ready(Ok(r)) => r,
            _ => panic!("expected PendingAssetFuture to resolve Ok after provide_asset"),
        };
        assert_eq!(
            resp.url(),
            "https://cdn.example/hw/v1_87/game_e_v1_87_g.swf"
        );

        // Failing a lazy request resolves deterministically to Err.
        let mut fail_fut = nav.fetch(Request::get("missing.xml".to_string()));
        assert!(matches!(fail_fut.as_mut().poll(&mut cx), Poll::Pending));
        handle.fail_asset("https://cdn.example/hw/v1_87/missing.xml", "404 Not Found");
        assert!(!handle.has_pending_asset_requests());
        assert!(matches!(fail_fut.as_mut().poll(&mut cx), Poll::Ready(Err(_))));
    }

    #[test]
    fn lazy_mode_prevents_basename_and_query_string_collisions_and_handles_base_query() {
        let (nav, handle) = VirtualNavigatorBackend::new_with_options(
            "https://sitelock.example/games/preloader.swf",
            Some("https://cdn.example/assets?v=1"),
            BTreeMap::new(),
            true,
        );
        // Query string on base_url must NOT prevent path trailing-slash normalization.
        assert_eq!(
            nav.resolve_url("target.swf").unwrap().as_str(),
            "https://cdn.example/assets/target.swf"
        );
        let (nav_frag, _) = VirtualNavigatorBackend::new_with_options(
            "https://sitelock.example/games/preloader.swf",
            Some("https://cdn.example/assets#top"),
            BTreeMap::new(),
            true,
        );
        assert_eq!(
            nav_frag.resolve_url("target.swf").unwrap().as_str(),
            "https://cdn.example/assets/target.swf"
        );

        let waker = noop_waker();
        let mut cx = Context::from_waker(&waker);

        // 1. Lazily load level1/data.xml; requesting level2/data.xml MUST NOT collide on basename!
        let mut f1 = nav.fetch(Request::get("level1/data.xml".to_string()));
        assert!(matches!(f1.as_mut().poll(&mut cx), Poll::Pending));
        handle.provide_asset("https://cdn.example/assets/level1/data.xml", b"L1".to_vec());
        let r1 = match f1.as_mut().poll(&mut cx) {
            Poll::Ready(Ok(r)) => r,
            _ => panic!("level1/data.xml must resolve"),
        };
        assert_eq!(r1.url(), "https://cdn.example/assets/level1/data.xml");

        let mut f2 = nav.fetch(Request::get("level2/data.xml".to_string()));
        assert!(
            matches!(f2.as_mut().poll(&mut cx), Poll::Pending),
            "level2/data.xml must NOT silently match level1/data.xml via unique basename"
        );
        let pending = handle.pending_asset_requests();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].resolved_url, "https://cdn.example/assets/level2/data.xml");
        handle.provide_asset("https://cdn.example/assets/level2/data.xml", b"L2".to_vec());
        assert!(matches!(f2.as_mut().poll(&mut cx), Poll::Ready(Ok(_))));

        // 2. Query-string distinctness: api.php vs api.php?id=2 and failed api.php?id=1 vs api.php?id=2
        let mut q0 = nav.fetch(Request::get("api.php".to_string()));
        assert!(matches!(q0.as_mut().poll(&mut cx), Poll::Pending));
        handle.provide_asset("https://cdn.example/assets/api.php", b"base".to_vec());
        assert!(matches!(q0.as_mut().poll(&mut cx), Poll::Ready(Ok(_))));

        let mut q1 = nav.fetch(Request::get("api.php?id=1".to_string()));
        assert!(
            matches!(q1.as_mut().poll(&mut cx), Poll::Pending),
            "api.php?id=1 must NOT silently match api.php via query stripping"
        );
        handle.fail_asset("https://cdn.example/assets/api.php?id=1", "404");
        assert!(matches!(q1.as_mut().poll(&mut cx), Poll::Ready(Err(_))));

        let mut q2 = nav.fetch(Request::get("api.php?id=2".to_string()));
        assert!(
            matches!(q2.as_mut().poll(&mut cx), Poll::Pending),
            "failing api.php?id=1 must NOT fail api.php?id=2"
        );
        handle.provide_asset("https://cdn.example/assets/api.php?id=2", b"id2".to_vec());
        assert!(matches!(q2.as_mut().poll(&mut cx), Poll::Ready(Ok(_))));
    }

    #[test]
    fn lazy_mode_supports_redirect_final_url_and_post_body_isolation() {
        let (nav, handle) = VirtualNavigatorBackend::new_with_options(
            "https://sitelock.example/app.swf",
            Some("https://cdn.example/api"),
            BTreeMap::new(),
            true,
        );
        let waker = noop_waker();
        let mut cx = Context::from_waker(&waker);

        // 1. Redirected final_url must be reflected in SuccessResponse::url()
        let mut redir_fut = nav.fetch(Request::get("orig.swf".to_string()));
        assert!(matches!(redir_fut.as_mut().poll(&mut cx), Poll::Pending));
        let req = handle.pending_asset_requests().remove(0);
        handle.provide_asset_with_options(
            &req.resolved_url,
            Some("https://mirror.example/final/redir.swf"),
            Some(&req.request_key),
            b"REDIR_BYTES".to_vec(),
        );
        let resp = match redir_fut.as_mut().poll(&mut cx) {
            Poll::Ready(Ok(r)) => r,
            _ => panic!("redirected request must resolve Ok"),
        };
        assert_eq!(resp.url(), "https://mirror.example/final/redir.swf");

        // 2. Two POST requests to the exact same URL with different bodies must NOT collide
        let mut post_a = nav.fetch(Request::post(
            "submit.php".to_string(),
            Some((b"score=100".to_vec(), "application/x-www-form-urlencoded".to_string())),
        ));
        let mut post_b = nav.fetch(Request::post(
            "submit.php".to_string(),
            Some((b"score=999".to_vec(), "application/x-www-form-urlencoded".to_string())),
        ));
        assert!(matches!(post_a.as_mut().poll(&mut cx), Poll::Pending));
        assert!(matches!(post_b.as_mut().poll(&mut cx), Poll::Pending));
        let pending = handle.pending_asset_requests();
        assert_eq!(pending.len(), 2, "POSTs with distinct bodies must queue separately");
        assert_ne!(pending[0].request_key, pending[1].request_key);
        handle.provide_asset_with_options(
            &pending[0].resolved_url,
            None,
            Some(&pending[0].request_key),
            b"OK_100".to_vec(),
        );
        assert!(matches!(post_a.as_mut().poll(&mut cx), Poll::Ready(Ok(_))));
        assert!(
            matches!(post_b.as_mut().poll(&mut cx), Poll::Pending),
            "providing POST body A must NOT resolve POST body B"
        );
        handle.provide_asset_with_options(
            &pending[1].resolved_url,
            None,
            Some(&pending[1].request_key),
            b"OK_999".to_vec(),
        );
        assert!(matches!(post_b.as_mut().poll(&mut cx), Poll::Ready(Ok(_))));
    }

    #[test]
    fn cache_as_bitmap_defers_cpu_rasterization_skips_unchanged_and_materializes_lazily() {
        let (mut backend, handle) = ProxyRenderBackend::new(ViewportDimensions {
            width: 64,
            height: 64,
            scale_factor: 1.0,
        });

        // 1. create_empty_texture must NOT eagerly allocate RGBA bytes in WASM RAM
        let cache_bmp = backend
            .create_empty_texture(NonZeroU32::new(32).unwrap(), NonZeroU32::new(16).unwrap())
            .unwrap();
        let cache_id = extract_bitmap_id(&cache_bmp).unwrap();
        {
            let st = handle.state.lock().unwrap();
            let stored = st.bitmaps.get(&cache_id).unwrap();
            assert!(
                stored.rgba.is_empty(),
                "create_empty_texture must keep 0-byte placeholder until drawn/uploaded"
            );
        }

        // 2. Submit frame 1 with a BitmapCacheEntry: emits CCH1 only, 0 bytes in dirty_bitmaps,
        //    and leaves stored.rgba empty (deferred CPU rasterization)
        let mut cache_cmds = CommandList::new();
        cache_cmds.commands.push(Command::DrawRect {
            color: Color {
                r: 20,
                g: 180,
                b: 90,
                a: 255,
            },
            matrix: Matrix::scale(32.0, 16.0),
        });
        let mut stage_cmds = CommandList::new();
        stage_cmds.commands.push(Command::RenderBitmap {
            bitmap: cache_bmp.clone(),
            transform: ruffle_render::transform::Transform::default(),
            smoothing: false,
            pixel_snapping: ruffle_render::bitmap::PixelSnapping::Never,
            region: PixelRegion::for_whole_size(32, 16),
        });
        backend.submit_frame(
            Color::WHITE,
            stage_cmds.clone(),
            vec![BitmapCacheEntry {
                handle: cache_bmp.clone(),
                commands: cache_cmds.clone(),
                clear: Color::from_rgba(0),
                filters: Vec::new(),
            }],
        );
        let pkt1 = handle.encode_frame_packet(1, &[], 0);
        assert!(
            pkt1.windows(4).any(|w| w == VECTOR_CACHE_CHUNK_MAGIC),
            "frame 1 must emit CCH1 vector cache chunk"
        );
        {
            let st = handle.state.lock().unwrap();
            let stored = st.bitmaps.get(&cache_id).unwrap();
            assert!(
                stored.rgba.is_empty(),
                "cacheAsBitmap must defer CPU SoftCanvas rasterization on submit_frame"
            );
            assert!(st.deferred_cache_sources.contains_key(&cache_id));
            assert!(st.vector_caches.contains_key(&cache_id));
        }

        // 3. Submit frame 2 with identical cache commands: unchanged-cache skip emits 0 CCH1!
        backend.submit_frame(
            Color::WHITE,
            stage_cmds.clone(),
            vec![BitmapCacheEntry {
                handle: cache_bmp.clone(),
                commands: cache_cmds.clone(),
                clear: Color::from_rgba(0),
                filters: Vec::new(),
            }],
        );
        let pkt2 = handle.encode_frame_packet(2, &[], 0);
        assert!(
            !pkt2.windows(4).any(|w| w == VECTOR_CACHE_CHUNK_MAGIC),
            "identical cacheAsBitmap entry must be skipped without re-emitting CCH1"
        );

        // 4. Submit frame 3 with modified cache commands: CCH1 re-emits!
        let mut cache_cmds_v2 = CommandList::new();
        cache_cmds_v2.commands.push(Command::DrawRect {
            color: Color {
                r: 12,
                g: 34,
                b: 220,
                a: 255,
            },
            matrix: Matrix::scale(32.0, 16.0),
        });
        backend.submit_frame(
            Color::WHITE,
            stage_cmds,
            vec![BitmapCacheEntry {
                handle: cache_bmp.clone(),
                commands: cache_cmds_v2,
                clear: Color::from_rgba(0),
                filters: Vec::new(),
            }],
        );
        let pkt3 = handle.encode_frame_packet(3, &[], 0);
        assert!(
            pkt3.windows(4).any(|w| w == VECTOR_CACHE_CHUNK_MAGIC),
            "modified cacheAsBitmap entry must re-emit CCH1"
        );

        // 5. Lazy CPU materialization on render_offscreen reading the cached bitmap produces exact pixels
        let dest_bmp = backend
            .create_empty_texture(NonZeroU32::new(32).unwrap(), NonZeroU32::new(16).unwrap())
            .unwrap();
        let dest_id = extract_bitmap_id(&dest_bmp).unwrap();
        let mut draw_cached = CommandList::new();
        draw_cached.commands.push(Command::RenderBitmap {
            bitmap: cache_bmp,
            transform: ruffle_render::transform::Transform::default(),
            smoothing: false,
            pixel_snapping: ruffle_render::bitmap::PixelSnapping::Never,
            region: PixelRegion::for_whole_size(32, 16),
        });
        let _ = backend.render_offscreen(
            dest_bmp.clone(),
            draw_cached,
            StageQuality::High,
            PixelRegion::for_whole_size(32, 16),
        );
        {
            let st = handle.state.lock().unwrap();
            let dest_rgba = &st.bitmaps.get(&dest_id).unwrap().rgba;
            assert_eq!(dest_rgba.len(), 32 * 16 * 4);
            assert_eq!(&dest_rgba[0..4], &[12, 34, 220, 255]);
        }
        drop(dest_bmp);
    }

    #[test]
    fn dirty_bitmap_rects_skip_unchanged_emit_drt1_and_promote_large_updates() {
        let (mut backend, handle) = ProxyRenderBackend::new(ViewportDimensions {
            width: 64,
            height: 64,
            scale_factor: 1.0,
        });
        let mut pixels = vec![0u8; 64 * 64 * 4];
        for px in pixels.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[10, 20, 30, 255]);
        }
        let bmp = backend
            .register_bitmap(Bitmap::new(64, 64, ruffle_render::bitmap::BitmapFormat::Rgba, pixels.clone()))
            .unwrap();
        let bmp_id = extract_bitmap_id(&bmp).unwrap();

        // Frame 1: initial full bitmap upload (marks bmp_id in uploaded_bitmaps)
        let pkt1 = handle.encode_frame_packet(1, &[], 0);
        assert!(pkt1.len() >= 64 * 64 * 4);
        assert!(!pkt1.windows(4).any(|w| w == DIRTY_RECT_CHUNK_MAGIC));

        // Frame 2: identical update_texture -> 0 dirty_bitmaps AND 0 DRT1!
        backend
            .update_texture(
                &bmp,
                Bitmap::new(64, 64, ruffle_render::bitmap::BitmapFormat::Rgba, pixels.clone()),
                PixelRegion::for_whole_size(64, 64),
            )
            .unwrap();
        let pkt2 = handle.encode_frame_packet(2, &[], 0);
        assert!(
            pkt2.len() < 128,
            "unchanged update_texture must emit 0 bitmap bytes (got {} bytes)",
            pkt2.len()
        );
        assert!(!pkt2.windows(4).any(|w| w == DIRTY_RECT_CHUNK_MAGIC));

        // Frame 3: small 8x8 sub-rect update (<50% area) -> emits DRT1 instead of full 16 KB bitmap!
        for y in 4..12 {
            for x in 6..14 {
                let off = (y * 64 + x) * 4;
                pixels[off..off + 4].copy_from_slice(&[250, 128, 64, 255]);
            }
        }
        backend
            .update_texture(
                &bmp,
                Bitmap::new(64, 64, ruffle_render::bitmap::BitmapFormat::Rgba, pixels.clone()),
                PixelRegion { x_min: 6, y_min: 4, x_max: 14, y_max: 12 },
            )
            .unwrap();
        let pkt3 = handle.encode_frame_packet(3, &[], 0);
        assert!(
            pkt3.windows(4).any(|w| w == DIRTY_RECT_CHUNK_MAGIC),
            "small sub-rect update on uploaded bitmap must emit DRT1 chunk"
        );
        assert!(
            pkt3.len() < 1024,
            "DRT1 packet for 8x8 patch should be tiny (got {} bytes)",
            pkt3.len()
        );
        // Verify DRT1 payload encodes exact (bmp_id, x=6, y=4, w=8, h=8, len=256)
        let drt_pos = pkt3
            .windows(4)
            .position(|w| w == DIRTY_RECT_CHUNK_MAGIC)
            .unwrap();
        let u32_at = |off: usize| -> u32 {
            u32::from_le_bytes(pkt3[off..off + 4].try_into().unwrap())
        };
        assert_eq!(u32_at(drt_pos + 4), 1); // rect count
        assert_eq!(u32_at(drt_pos + 8), bmp_id);
        assert_eq!(u32_at(drt_pos + 12), 6);
        assert_eq!(u32_at(drt_pos + 16), 4);
        assert_eq!(u32_at(drt_pos + 20), 8);
        assert_eq!(u32_at(drt_pos + 24), 8);
        assert_eq!(u32_at(drt_pos + 28), 8 * 8 * 4);

        // Frame 4: large 50x50 update (>=50% area) -> promotes to full dirty_bitmaps, 0 DRT1!
        for y in 0..50 {
            for x in 0..50 {
                let off = (y * 64 + x) * 4;
                pixels[off..off + 4].copy_from_slice(&[99, 88, 77, 255]);
            }
        }
        backend
            .update_texture(
                &bmp,
                Bitmap::new(64, 64, ruffle_render::bitmap::BitmapFormat::Rgba, pixels),
                PixelRegion { x_min: 0, y_min: 0, x_max: 50, y_max: 50 },
            )
            .unwrap();
        let pkt4 = handle.encode_frame_packet(4, &[], 0);
        assert!(
            !pkt4.windows(4).any(|w| w == DIRTY_RECT_CHUNK_MAGIC),
            "large >=50% update must promote to full dirty_bitmap without DRT1"
        );
        assert!(pkt4.len() >= 64 * 64 * 4);
    }

    #[test]
    fn stored_shape_retains_bitmap_handle_and_drops_deadlock_free() {
        use ruffle_render::backend::RenderBackend;
        use ruffle_render::bitmap::{Bitmap, BitmapFormat, BitmapSize, BitmapSource};
        use ruffle_render::shape_utils::{DistilledShape, DrawCommand, DrawPath, FillRule};
        use swf::{FillStyle, Matrix, Point, Rectangle, Twips};

        struct SingleBitmapSource(BitmapHandle);
        impl BitmapSource for SingleBitmapSource {
            fn bitmap_size(&self, _id: u16) -> Option<BitmapSize> {
                Some(BitmapSize { width: 4, height: 4 })
            }
            fn bitmap_handle(
                &self,
                _id: u16,
                _backend: &mut dyn RenderBackend,
            ) -> Option<BitmapHandle> {
                Some(self.0.clone())
            }
        }

        let (mut backend, handle) = ProxyRenderBackend::new(ViewportDimensions { width: 64, height: 64, scale_factor: 1.0 });
        let bmp = backend
            .register_bitmap(Bitmap::new(4, 4, BitmapFormat::Rgba, vec![255; 4 * 4 * 4]))
            .unwrap();
        let bmp_id = extract_bitmap_id(&bmp).unwrap();
        let src = SingleBitmapSource(bmp.clone());

        let fill_style = FillStyle::Bitmap {
            id: 1,
            matrix: Matrix::IDENTITY,
            is_smoothed: true,
            is_repeating: true,
        };
        let bounds = Rectangle {
            x_min: Twips::ZERO,
            x_max: Twips::from_pixels(16.0),
            y_min: Twips::ZERO,
            y_max: Twips::from_pixels(16.0),
        };
        let distilled = DistilledShape {
            paths: vec![DrawPath::Fill {
                style: std::borrow::Cow::Borrowed(&fill_style),
                commands: vec![
                    DrawCommand::MoveTo(Point::new(Twips::ZERO, Twips::ZERO)),
                    DrawCommand::LineTo(Point::new(Twips::from_pixels(16.0), Twips::ZERO)),
                    DrawCommand::LineTo(Point::new(
                        Twips::from_pixels(16.0),
                        Twips::from_pixels(16.0),
                    )),
                    DrawCommand::LineTo(Point::new(Twips::ZERO, Twips::from_pixels(16.0))),
                    DrawCommand::LineTo(Point::new(Twips::ZERO, Twips::ZERO)),
                ],
                winding_rule: FillRule::NonZero,
            }],
            shape_bounds: bounds,
            edge_bounds: bounds,
            id: 1,
        };

        let shape = backend.register_shape(distilled, &src);
        let _ = handle.encode_frame_packet(1, &[], 0);

        // Drop all external references to the bitmap while the shape is still alive.
        drop(src);
        drop(bmp);
        let pkt_alive = handle.encode_frame_packet(2, &[], 0);
        let freed_bmps_while_alive = u32::from_le_bytes(pkt_alive[40..44].try_into().unwrap());
        assert_eq!(
            freed_bmps_while_alive, 0,
            "bitmap referenced by live StoredShape must NOT be freed prematurely"
        );
        assert!(handle.state.lock().unwrap().bitmaps.contains_key(&bmp_id));

        // Dropping the shape must release self.state lock before dropping retained bitmaps
        // (no deadlock!) and queue both shape and bitmap for freeing.
        drop(shape);
        let pkt_freed = handle.encode_frame_packet(3, &[], 0);
        let freed_shapes = u32::from_le_bytes(pkt_freed[36..40].try_into().unwrap());
        let freed_bmps = u32::from_le_bytes(pkt_freed[40..44].try_into().unwrap());
        assert_eq!(freed_shapes, 1);
        assert_eq!(freed_bmps, 1);
    }

    #[test]
    fn register_shape_with_scale_interns_identical_shapes_without_id_churn() {
        use ruffle_render::backend::RenderBackend;
        use ruffle_render::backend::null::NullBitmapSource;
        use ruffle_render::shape_utils::{DistilledShape, DrawCommand, DrawPath, FillRule};
        use swf::{Color, FillStyle, Point, Rectangle, Twips};

        let (mut backend, handle) = ProxyRenderBackend::new(ViewportDimensions { width: 64, height: 64, scale_factor: 1.0 });
        let fill_style = FillStyle::Color(Color::RED);
        let bounds = Rectangle {
            x_min: Twips::ZERO,
            x_max: Twips::from_pixels(20.0),
            y_min: Twips::ZERO,
            y_max: Twips::from_pixels(20.0),
        };
        let make_shape = || DistilledShape {
            paths: vec![DrawPath::Fill {
                style: std::borrow::Cow::Borrowed(&fill_style),
                commands: vec![
                    DrawCommand::MoveTo(Point::new(Twips::ZERO, Twips::ZERO)),
                    DrawCommand::LineTo(Point::new(Twips::from_pixels(20.0), Twips::ZERO)),
                    DrawCommand::LineTo(Point::new(
                        Twips::from_pixels(20.0),
                        Twips::from_pixels(20.0),
                    )),
                    DrawCommand::LineTo(Point::new(Twips::ZERO, Twips::from_pixels(20.0))),
                    DrawCommand::LineTo(Point::new(Twips::ZERO, Twips::ZERO)),
                ],
                winding_rule: FillRule::NonZero,
            }],
            shape_bounds: bounds,
            edge_bounds: bounds,
            id: 42,
        };

        let first = backend.register_shape_with_scale(make_shape(), &NullBitmapSource, 1.0);
        let first_id = extract_shape_id(&first).unwrap();
        let mut handles = vec![first];
        for i in 1..10 {
            let h = backend.register_shape_with_scale(
                make_shape(),
                &NullBitmapSource,
                1.0 + (i as f32) * 0.25,
            );
            let hid = extract_shape_id(&h).unwrap();
            assert_eq!(hid, first_id, "identical shape geometry must be interned");
            handles.push(h);
        }
        assert_eq!(handle.state.lock().unwrap().shapes.len(), 1);
        drop(handles);
        assert_eq!(handle.state.lock().unwrap().shapes.len(), 0);
    }

    #[test]
    fn rfd2_trailer_and_silent_pcm_omission_and_audible_pcm_offset() {
        use ruffle_render::backend::RenderBackend;
        use ruffle_render::quality::StageQuality;

        let (mut backend, handle) = ProxyRenderBackend::new(ViewportDimensions { width: 120, height: 80, scale_factor: 1.0 });
        backend.set_quality(StageQuality::Low);

        // Silent PCM -> omitted from wire (`pcm_count == 0`), trailer preserves quality & UI cursor.
        let silent_pkt =
            handle.encode_frame_packet_with_ui(1, &[0.0f32; 128], 0xABCD_1234, false, 2);
        let trailer = &silent_pkt[silent_pkt.len() - 20..];
        assert_eq!(&trailer[0..4], b"RFT1");
        assert_eq!(&trailer[16..20], b"1TFR");
        let pcm_count = u32::from_le_bytes(trailer[8..12].try_into().unwrap());
        assert_eq!(pcm_count, 0, "all-zero PCM must be omitted on the wire");
        assert_eq!(trailer[12], 0, "StageQuality::Low must encode as 0");
        assert_eq!(trailer[13], 0, "mouse_visible=false must encode as 0");
        assert_eq!(trailer[14], 2, "mouse_cursor=IBeam must encode as 2");
        assert_eq!(trailer[15], 0, "full frame packet must clear audio-only flag");

        // Audible PCM -> preserved on wire & RFT1 pcm_offset points directly to the float slice.
        let samples = [0.25f32, -0.5, 0.75, -0.125];
        let audible_pkt =
            handle.encode_audio_only_packet_with_ui(2, &samples, 0x5678_9ABC, true, 1);
        let t2 = &audible_pkt[audible_pkt.len() - 20..];
        assert_eq!(&t2[0..4], b"RFT1");
        assert_eq!(&t2[16..20], b"1TFR");
        let off = u32::from_le_bytes(t2[4..8].try_into().unwrap()) as usize;
        let cnt = u32::from_le_bytes(t2[8..12].try_into().unwrap()) as usize;
        assert_eq!(cnt, 4);
        assert_eq!(t2[13], 1);
        assert_eq!(t2[14], 1);
        assert_eq!(t2[15] & 1, 1, "audio-only packet must set flags bit 0");
        let decoded_first = f32::from_le_bytes(audible_pkt[off..off + 4].try_into().unwrap());
        assert!((decoded_first - 0.25).abs() < 1e-6);
    }

    #[test]
    fn cpu_bevel_and_displacement_map_filters_transform_pixels_deterministically() {
        use ruffle_render::backend::RenderBackend;
        use ruffle_render::bitmap::{Bitmap, BitmapFormat};
        use ruffle_render::filters::{
            DisplacementMapFilter, DisplacementMapFilterMode, Filter,
        };
        use swf::{BevelFilter, BevelFilterFlags, Color, Fixed8, Fixed16};

        let (mut backend, _handle) = ProxyRenderBackend::new(ViewportDimensions { width: 64, height: 64, scale_factor: 1.0 });
        // Create 16x16 bitmap with an opaque 8x8 square in the center
        let mut src_rgba = vec![0u8; 16 * 16 * 4];
        for y in 4..12 {
            for x in 4..12 {
                let off = (y * 16 + x) * 4;
                src_rgba[off..off + 4].copy_from_slice(&[200, 120, 60, 255]);
            }
        }
        let src_bmp = backend
            .register_bitmap(Bitmap::new(16, 16, BitmapFormat::Rgba, src_rgba.clone()))
            .unwrap();
        let dst_bevel = backend
            .register_bitmap(Bitmap::new(16, 16, BitmapFormat::Rgba, vec![0; 16 * 16 * 4]))
            .unwrap();
        let bevel = Filter::BevelFilter(BevelFilter {
            shadow_color: Color { r: 0, g: 0, b: 255, a: 255 },
            highlight_color: Color { r: 255, g: 255, b: 255, a: 255 },
            blur_x: Fixed16::from_f64(3.0),
            blur_y: Fixed16::from_f64(3.0),
            angle: Fixed16::from_f64(std::f64::consts::FRAC_PI_4),
            distance: Fixed16::from_f64(2.0),
            strength: Fixed8::from_f64(1.0),
            flags: BevelFilterFlags::INNER_SHADOW | BevelFilterFlags::from_passes(1),
        });
        let sync1 = backend
            .apply_filter(
                src_bmp.clone(),
                (0, 0),
                (16, 16),
                dst_bevel,
                (0, 0),
                bevel,
            )
            .expect("BevelFilter must return a SyncHandle");
        let mut bevel_out = Vec::new();
        backend
            .resolve_sync_handle(
                sync1,
                Box::new(|rgba, _stride| {
                    bevel_out = rgba.to_vec();
                }),
            )
            .unwrap();
        assert_ne!(
            bevel_out.as_slice(),
            src_rgba.as_slice(),
            "BevelFilter must modify edge pixels rather than acting as a no-op"
        );

        // DisplacementMapFilter with non-neutral red channel (255 -> +shift)
        let mut map_rgba = vec![0u8; 16 * 16 * 4];
        for px in map_rgba.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[255, 128, 128, 255]);
        }
        let map_bmp = backend
            .register_bitmap(Bitmap::new(16, 16, BitmapFormat::Rgba, map_rgba))
            .unwrap();
        let dst_disp = backend
            .register_bitmap(Bitmap::new(16, 16, BitmapFormat::Rgba, vec![0; 16 * 16 * 4]))
            .unwrap();
        let disp = Filter::DisplacementMapFilter(DisplacementMapFilter {
            color: Color { r: 0, g: 0, b: 0, a: 0 },
            component_x: 1,
            component_y: 2,
            map_bitmap: Some(map_bmp),
            map_point: (0, 0),
            mode: DisplacementMapFilterMode::Clamp,
            scale_x: 8.0,
            scale_y: 0.0,
            viewscale_x: 1.0,
            viewscale_y: 1.0,
        });
        let sync2 = backend
            .apply_filter(src_bmp, (0, 0), (16, 16), dst_disp, (0, 0), disp)
            .expect("DisplacementMapFilter must return a SyncHandle");
        let mut disp_out = Vec::new();
        backend
            .resolve_sync_handle(
                sync2,
                Box::new(|rgba, _stride| {
                    disp_out = rgba.to_vec();
                }),
            )
            .unwrap();
        assert_ne!(
            disp_out.as_slice(),
            src_rgba.as_slice(),
            "DisplacementMapFilter must shift pixels along component_x"
        );
    }

    #[test]
    fn soft_canvas_gradient_and_bitmap_strokes_caps_joins_and_smoothing() {
        let mut shapes: BTreeMap<u32, StoredShape> = BTreeMap::new();
        let mut bitmaps: BTreeMap<u32, StoredBitmap> = BTreeMap::new();

        // 2x1 checkerboard bitmap: left pixel red, right pixel blue (premultiplied)
        bitmaps.insert(
            1,
            StoredBitmap {
                id: 1,
                width: 2,
                height: 1,
                rgba: vec![255, 0, 0, 255, 0, 0, 255, 255],
            },
        );

        // Shape 1: horizontal linear gradient stroke from red (x=0) to blue (x=32)
        shapes.insert(
            1,
            StoredShape {
                id: 1,
                paths: vec![ProxyDrawPath::Stroke {
                    width: 6.0,
                    cap: 0,     // butt
                    end_cap: 2, // square
                    join: 0,    // miter
                    miter_limit: 4.0,
                    style: ProxyFillStyle::LinearGradient {
                        matrix: ProxyMatrix {
                            a: 32.0 / 1638.4,
                            b: 0.0,
                            c: 0.0,
                            d: 16.0 / 1638.4,
                            tx: 16.0,
                            ty: 8.0,
                        },
                        spread: 0,
                        interpolation: 0,
                        stops: vec![
                            ProxyGradientStop {
                                ratio: 0.0,
                                color: ProxyColor { r: 255, g: 0, b: 0, a: 255 },
                            },
                            ProxyGradientStop {
                                ratio: 1.0,
                                color: ProxyColor { r: 0, g: 0, b: 255, a: 255 },
                            },
                        ],
                    },
                    is_closed: false,
                    allow_scale_x: true,
                    allow_scale_y: true,
                    is_pixel_hinted: false,
                    allow_close: false,
                    ops: vec![
                        ProxyDrawOp::M { x: 4.0, y: 8.0 },
                        ProxyDrawOp::L { x: 24.0, y: 8.0 },
                    ],
                }],
                retained_bitmaps: Vec::new(),
                content_hash: 0,
                encoded_paths: Vec::new(),
            },
        );

        let mut buf = vec![0u8; 32 * 16 * 4];
        {
            let mut canvas = SoftCanvas::new(32, 16, PixelRegion::for_whole_size(32, 16), &mut buf);
            let mut scratch = 0usize;
            rasterize_commands_inner(
                &mut canvas,
                &[ProxyCommand::RenderShape {
                    shape_id: 1,
                    matrix: ProxyMatrix::identity(),
                    color_transform: ProxyColorTransform::identity(),
                }],
                &shapes,
                &bitmaps,
                ProxyMatrix::identity(),
                BlendMode::Normal as u8,
                0,
                &mut scratch,
            );
        }
        let px = |x: usize, y: usize| -> [u8; 4] {
            let off = (y * 32 + x) * 4;
            [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
        };
        // Butt start cap at x=4 must NOT paint x=2
        assert_eq!(px(2, 8)[3], 0, "butt cap must stop at x=4");
        // Square end cap at x=24 with hw=3 must extend into x=26
        assert_eq!(px(26, 8)[3], 255, "square end cap must extend to x=24+3");
        // Gradient stroke must transition from red-dominant near left to blue-dominant near right
        assert!(
            px(6, 8)[0] > px(6, 8)[2],
            "left side of gradient stroke must be red-dominant, got {:?}",
            px(6, 8)
        );
        assert!(
            px(22, 8)[2] > px(22, 8)[0],
            "right side of gradient stroke must be blue-dominant, got {:?}",
            px(22, 8)
        );

        // Verify bilinear smoothing on ProxyFillStyle::Bitmap: scaling 2x1 -> 16x4
        let make_bmp_shape = |smoothed: bool| StoredShape {
            id: 2,
            paths: vec![ProxyDrawPath::Fill {
                style: ProxyFillStyle::Bitmap {
                    bitmap_id: 1,
                    matrix: ProxyMatrix {
                        a: 8.0,
                        b: 0.0,
                        c: 0.0,
                        d: 4.0,
                        tx: 0.0,
                        ty: 0.0,
                    },
                    is_smoothed: smoothed,
                    is_repeating: false,
                },
                even_odd: false,
                ops: vec![
                    ProxyDrawOp::M { x: 0.0, y: 0.0 },
                    ProxyDrawOp::L { x: 16.0, y: 0.0 },
                    ProxyDrawOp::L { x: 16.0, y: 4.0 },
                    ProxyDrawOp::L { x: 0.0, y: 4.0 },
                    ProxyDrawOp::L { x: 0.0, y: 0.0 },
                ],
            }],
            retained_bitmaps: Vec::new(),
            content_hash: 0,
            encoded_paths: Vec::new(),
        };
        let render_fill = |smoothed: bool| -> Vec<u8> {
            let mut s = BTreeMap::new();
            s.insert(2, make_bmp_shape(smoothed));
            let mut out = vec![0u8; 16 * 4 * 4];
            let mut canvas = SoftCanvas::new(16, 4, PixelRegion::for_whole_size(16, 4), &mut out);
            let mut scratch = 0usize;
            rasterize_commands_inner(
                &mut canvas,
                &[ProxyCommand::RenderShape {
                    shape_id: 2,
                    matrix: ProxyMatrix::identity(),
                    color_transform: ProxyColorTransform::identity(),
                }],
                &s,
                &bitmaps,
                ProxyMatrix::identity(),
                BlendMode::Normal as u8,
                0,
                &mut scratch,
            );
            out
        };
        let nearest = render_fill(false);
        let smooth = render_fill(true);
        // Center pixel x=8 in smooth mode must blend red and blue (both R>50 and B>50)
        let mid_smooth = &smooth[(2 * 16 + 8) * 4..(2 * 16 + 8) * 4 + 4];
        let mid_nearest = &nearest[(2 * 16 + 8) * 4..(2 * 16 + 8) * 4 + 4];
        assert!(
            mid_smooth[0] > 50 && mid_smooth[2] > 50,
            "smoothed bitmap fill must bilinearly interpolate at seam, got {mid_smooth:?}"
        );
        assert!(
            mid_nearest[0] == 0 || mid_nearest[2] == 0,
            "unsmoothed bitmap fill must stay nearest-neighbor, got {mid_nearest:?}"
        );
    }

    #[test]
    fn soft_canvas_non_layer_blend_group_isolation() {
        // Background: white (255, 255, 255, 255)
        // Inside Blend::Multiply group:
        //   1. Red opaque rect (255, 0, 0, 255)
        //   2. Green opaque rect (0, 255, 0, 255) completely covering red
        // With proper Flash/wgpu group isolation, the group renders to pure GREEN, then
        // Multiply(white, green) = GREEN (0, 255, 0).
        // Without isolation, Multiply(white, red) = RED, then Multiply(red, green) = BLACK (0, 0, 0)!
        let mut shapes: BTreeMap<u32, StoredShape> = BTreeMap::new();
        let make_rect = |id: u32, r: u8, g: u8, b: u8| StoredShape {
            id,
            paths: vec![ProxyDrawPath::Fill {
                style: ProxyFillStyle::Color {
                    color: ProxyColor { r, g, b, a: 255 },
                },
                even_odd: false,
                ops: vec![
                    ProxyDrawOp::M { x: 0.0, y: 0.0 },
                    ProxyDrawOp::L { x: 8.0, y: 0.0 },
                    ProxyDrawOp::L { x: 8.0, y: 8.0 },
                    ProxyDrawOp::L { x: 0.0, y: 8.0 },
                    ProxyDrawOp::L { x: 0.0, y: 0.0 },
                ],
            }],
            retained_bitmaps: Vec::new(),
            content_hash: 0,
            encoded_paths: Vec::new(),
        };
        shapes.insert(1, make_rect(1, 255, 255, 255));
        shapes.insert(2, make_rect(2, 255, 0, 0));
        shapes.insert(3, make_rect(3, 0, 255, 0));

        let mut buf = vec![0u8; 8 * 8 * 4];
        {
            let mut canvas = SoftCanvas::new(8, 8, PixelRegion::for_whole_size(8, 8), &mut buf);
            let mut scratch = 0usize;
            rasterize_commands_inner(
                &mut canvas,
                &[
                    ProxyCommand::RenderShape {
                        shape_id: 1,
                        matrix: ProxyMatrix::identity(),
                        color_transform: ProxyColorTransform::identity(),
                    },
                    ProxyCommand::Blend {
                        mode: BlendMode::Multiply as u8,
                        commands: vec![
                            ProxyCommand::RenderShape {
                                shape_id: 2,
                                matrix: ProxyMatrix::identity(),
                                color_transform: ProxyColorTransform::identity(),
                            },
                            ProxyCommand::RenderShape {
                                shape_id: 3,
                                matrix: ProxyMatrix::identity(),
                                color_transform: ProxyColorTransform::identity(),
                            },
                        ],
                    },
                ],
                &shapes,
                &BTreeMap::new(),
                ProxyMatrix::identity(),
                BlendMode::Normal as u8,
                0,
                &mut scratch,
            );
        }
        let off = (4 * 8 + 4) * 4;
        assert_eq!(
            &buf[off..off + 4],
            &[0, 255, 0, 255],
            "Multiply blend group must isolate children before multiplying against background"
        );
    }
}
