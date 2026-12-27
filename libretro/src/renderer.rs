//! Host rendering backends for the Libretro core:
//!
//! 1. **Hardware Vulkan (`LibretroVulkanTarget`)**: wraps RetroArch's external
//!    `VkInstance` / `VkPhysicalDevice` / `VkDevice` / `VkQueue` via `wgpu-hal::vulkan`
//!    and drives `ruffle_render_wgpu::backend::WgpuRenderBackend` directly on the GPU
//!    with zero CPU pixel readback!
//! 2. **Hardware OpenGL Core / GLES3 (`LibretroGlTarget`)**: wraps RetroArch's active
//!    OpenGL context via `wgpu-hal::gles::Adapter::new_external` and blits the rendered
//!    texture directly into RetroArch's current FBO via `glBlitFramebuffer`!
//! 3. **Standalone Offscreen wgpu (`OffscreenWgpuRenderer`)**: renders `RFD2` packets
//!    on a headless `wgpu` `TextureTarget` for automated GPU verification in CI.
//! 4. **Deterministic CPU Software Fallback (`SoftwareRenderer`)**: swizzles `SoftCanvas`
//!    RGBA8 output into `RETRO_PIXEL_FORMAT_XRGB8888` when hardware contexts are disabled
//!    or unavailable.

#[cfg(not(target_os = "macos"))]
use crate::ffi::{RetroHwGetCurrentFramebufferT, RetroHwGetProcAddressT};
use crate::ffi::{
    RETRO_HW_RENDER_CONTEXT_NEGOTIATION_INTERFACE_VULKAN,
    RETRO_HW_RENDER_CONTEXT_NEGOTIATION_INTERFACE_VULKAN_VERSION,
    RetroHwRenderContextNegotiationInterfaceVulkan, RetroHwRenderInterfaceVulkan,
    RetroVulkanContext, RetroVulkanCreateDeviceWrapperT, RetroVulkanImage,
};
use crate::rfd2::{
    Rfd2Command, Rfd2DrawOp, Rfd2DrawPath, Rfd2FillStyle, Rfd2Filter, Rfd2Frame, Rfd2Shape,
    Rfd2VectorCache,
};
use ash::vk;
use ruffle_render::backend::{BitmapCacheEntry, RenderBackend, ShapeHandle, ViewportDimensions};
use ruffle_render::bitmap::{
    Bitmap, BitmapFormat, BitmapHandle, BitmapSize, BitmapSource, PixelRegion, PixelSnapping,
};
use ruffle_render::commands::{Command, CommandList, RenderBlendMode};
use ruffle_render::filters::{DisplacementMapFilter, DisplacementMapFilterMode, Filter};
use ruffle_render::matrix::Matrix;
use ruffle_render::quality::StageQuality;
use ruffle_render::shape_utils::{DistilledShape, DrawCommand, DrawPath, FillRule};
use ruffle_render_wgpu::backend::{WgpuRenderBackend, create_wgpu_instance};
use ruffle_render_wgpu::descriptors::Descriptors;
use ruffle_render_wgpu::target::{RenderTarget, RenderTargetFrame, TextureTarget};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
#[cfg(not(target_os = "macos"))]
use std::ffi::CString;
use std::ffi::{CStr, c_char, c_void};
use std::num::NonZeroU32;
use std::ptr;
#[cfg(not(target_os = "macos"))]
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use swf::{
    BevelFilter, BevelFilterFlags, BlurFilter, BlurFilterFlags, Color, ColorMatrixFilter,
    DropShadowFilter, DropShadowFilterFlags, FillStyle, Fixed8, Fixed16, GlowFilter,
    GlowFilterFlags, Gradient, GradientInterpolation, GradientRecord, GradientSpread,
    LineCapStyle, LineJoinStyle, LineStyle, Point, Rectangle, Twips,
};

const MAX_GPU_DIM: u32 = 4096;
const RETESSELLATION_SCALE_THRESHOLD: f32 = 2.0;
const RETESSELLATION_SCALE_THRESHOLD_INVERSE: f32 = 1.0 / RETESSELLATION_SCALE_THRESHOLD;
const RETESSELLATION_CACHE_SIZE: usize = 4;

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

// ---------------------------------------------------------------------------
// RFD2 -> ruffle_render conversion & shared WgpuPacketRenderer<T>
// ---------------------------------------------------------------------------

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
        a: Fixed16::from_f32(m.a),
        b: Fixed16::from_f32(m.b),
        c: Fixed16::from_f32(m.c),
        d: Fixed16::from_f32(m.d),
        tx: m.tx,
        ty: m.ty,
    }
}

/// Converts a pixel-space bitmap fill matrix from RFD2 (`a = 1.0` for 1:1 pixel scale)
/// back into SWF twips-per-pixel space (`a = 20.0` for 1:1) expected by `ruffle_render_wgpu`.
fn to_swf_bitmap_matrix(m: Matrix) -> swf::Matrix {
    swf::Matrix {
        a: Fixed16::from_f32(m.a * 20.0),
        b: Fixed16::from_f32(m.b * 20.0),
        c: Fixed16::from_f32(m.c * 20.0),
        d: Fixed16::from_f32(m.d * 20.0),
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
                    focal_point: Fixed8::from_f32(focal_point.clamp(-0.99, 0.99)),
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
            let local_id = if let Some(pos) = local_bitmaps.iter().position(|&id| id == *bitmap_id) {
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
    Point::new(
        Twips::from_pixels(if x.is_finite() { f64::from(x) } else { 0.0 }),
        Twips::from_pixels(if y.is_finite() { f64::from(y) } else { 0.0 }),
    )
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

fn register_rfd2_shape<T: RenderTarget>(
    backend: &mut WgpuRenderBackend<T>,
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
                    _ => LineJoinStyle::Miter(Fixed8::from_f32(miter_limit.clamp(0.0, 255.0))),
                };
                let line = LineStyle::new()
                    .with_width(Twips::from_pixels(f64::from(width.max(0.0))))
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

#[derive(Clone)]
struct StoredVectorCache {
    seq: u64,
    cache: Rfd2VectorCache,
}

#[derive(Clone)]
struct HiDpiCacheEntry {
    handle: BitmapHandle,
    phys_w: u32,
    phys_h: u32,
    scale_x: f32,
    scale_y: f32,
}

struct BuildCmdCtx<'a, T: RenderTarget> {
    backend: &'a mut WgpuRenderBackend<T>,
    shape_defs: &'a BTreeMap<u32, Arc<Rfd2Shape>>,
    shape_caches: &'a mut BTreeMap<u32, ShapeTessCache>,
    bitmaps: &'a BTreeMap<u32, (BitmapHandle, u32, u32)>,
    hi_dpi_caches: &'a BTreeMap<u32, HiDpiCacheEntry>,
}

impl<T: RenderTarget> BuildCmdCtx<'_, T> {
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
                let (map_bitmap, map_hc_scale_x, map_hc_scale_y) = if *map_bitmap_id == 0 {
                    (None, 1.0f32, 1.0f32)
                } else if let Some(hc) = hi_dpi_caches.get(map_bitmap_id) {
                    (Some(hc.handle.clone()), hc.scale_x.max(1e-4), hc.scale_y.max(1e-4))
                } else {
                    (
                        bitmaps.get(map_bitmap_id).map(|(h, _, _)| h.clone()),
                        1.0f32,
                        1.0f32,
                    )
                };
                let dm_mode = match *mode {
                    0 => DisplacementMapFilterMode::Clamp,
                    1 => DisplacementMapFilterMode::Color,
                    2 => DisplacementMapFilterMode::Ignore,
                    _ => DisplacementMapFilterMode::Wrap,
                };
                // Compensate HiDPI map textures so UV lookup divides by `viewscale / hc_s`
                // while displacement amplitude (`viewscale * scale`) stays unchanged.
                Filter::DisplacementMapFilter(DisplacementMapFilter {
                    color: *color,
                    component_x: *component_x,
                    component_y: *component_y,
                    map_bitmap,
                    map_point: *map_point,
                    mode: dm_mode,
                    scale_x: *dm_sx * map_hc_scale_x,
                    scale_y: *dm_sy * map_hc_scale_y,
                    viewscale_x: *viewscale_x / map_hc_scale_x,
                    viewscale_y: *viewscale_y / map_hc_scale_y,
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

fn build_command_list<T: RenderTarget>(
    cmds: &[Rfd2Command],
    ctx: &mut BuildCmdCtx<'_, T>,
    scale_x: f32,
    scale_y: f32,
) -> CommandList {
    let mut out = CommandList::new();
    let scale_mat = Matrix::scale(scale_x, scale_y);

    for cmd in cmds {
        match cmd {
            Rfd2Command::RenderShape {
                shape_id,
                transform,
            } => {
                let mut t = transform.clone();
                t.matrix = scale_mat * t.matrix;
                let sx = t.matrix.a.hypot(t.matrix.b);
                let sy = t.matrix.c.hypot(t.matrix.d);
                let current_scale = sx.max(sy);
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

fn append_virtual_cursor_commands(list: &mut CommandList, cx: f32, cy: f32, scale: f32) {
    let sx = cx * scale;
    let sy = cy * scale;
    let arm = 7.0 * scale;
    let thick = (2.0 * scale).max(2.0);
    let outline = thick + 2.0;

    let rect_mat = |x: f32, y: f32, w: f32, h: f32| Matrix {
        a: w,
        b: 0.0,
        c: 0.0,
        d: h,
        tx: Twips::from_pixels(f64::from(x)),
        ty: Twips::from_pixels(f64::from(y)),
    };

    // Black outline crosshair
    list.commands.push(Command::DrawRect {
        color: Color::BLACK,
        matrix: rect_mat(sx - arm - 1.0, sy - outline * 0.5, arm * 2.0 + 2.0, outline),
    });
    list.commands.push(Command::DrawRect {
        color: Color::BLACK,
        matrix: rect_mat(sx - outline * 0.5, sy - arm - 1.0, outline, arm * 2.0 + 2.0),
    });
    // Crisp white inner crosshair
    list.commands.push(Command::DrawRect {
        color: Color::WHITE,
        matrix: rect_mat(sx - arm, sy - thick * 0.5, arm * 2.0, thick),
    });
    list.commands.push(Command::DrawRect {
        color: Color::WHITE,
        matrix: rect_mat(sx - thick * 0.5, sy - arm, thick, arm * 2.0),
    });
}

/// Shared packet-driven GPU renderer wrapping Ruffle's `WgpuRenderBackend<T>`.
/// Supports lossless `CCH1` GPU offscreen vector caches + all Flash 8 filters,
/// `DRT1` partial dirty-rect texture uploads, 0-byte empty transparent texture
/// placeholders, and scale-aware vector tessellation caching.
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

const MAX_RENDERER_SNAPSHOTS: usize = 16;

#[derive(Clone)]
struct RendererSnapshot {
    shape_defs: BTreeMap<u32, Arc<Rfd2Shape>>,
    bitmap_to_shapes: BTreeMap<u32, BTreeSet<u32>>,
    shape_caches: BTreeMap<u32, ShapeTessCache>,
    bitmaps: BTreeMap<u32, (BitmapHandle, u32, u32)>,
    vector_caches: BTreeMap<u32, StoredVectorCache>,
    hi_dpi_caches: BTreeMap<u32, HiDpiCacheEntry>,
    dirty_vector_cache_ids: BTreeSet<u32>,
    next_vc_seq: u64,
    last_swf_quality: Option<StageQuality>,
}

pub struct WgpuPacketRenderer<T: RenderTarget> {
    backend: WgpuRenderBackend<T>,
    shape_defs: BTreeMap<u32, Arc<Rfd2Shape>>,
    bitmap_to_shapes: BTreeMap<u32, BTreeSet<u32>>,
    shape_caches: BTreeMap<u32, ShapeTessCache>,
    bitmaps: BTreeMap<u32, (BitmapHandle, u32, u32)>,
    vector_caches: BTreeMap<u32, StoredVectorCache>,
    hi_dpi_caches: BTreeMap<u32, HiDpiCacheEntry>,
    dirty_vector_cache_ids: BTreeSet<u32>,
    next_vc_seq: u64,
    output_size: (u32, u32),
    scale: u32,
    last_scale_x: f32,
    last_scale_y: f32,
    quality: StageQuality,
    last_swf_quality: Option<StageQuality>,
    snapshots: BTreeMap<(u32, u64), RendererSnapshot>,
    snapshot_order: VecDeque<(u32, u64)>,
}

impl<T: RenderTarget> WgpuPacketRenderer<T> {
    pub fn new(
        descriptors: Arc<Descriptors>,
        target: T,
        scale: u32,
        quality: StageQuality,
    ) -> Result<Self, String> {
        let output_size = (target.width(), target.height());
        let mut backend = WgpuRenderBackend::new(descriptors, target)
            .map_err(|e| format!("WgpuRenderBackend init failed: {e}"))?;
        backend.set_quality(quality);
        let scale = scale.clamp(1, 4);
        Ok(Self {
            backend,
            shape_defs: BTreeMap::new(),
            bitmap_to_shapes: BTreeMap::new(),
            shape_caches: BTreeMap::new(),
            bitmaps: BTreeMap::new(),
            vector_caches: BTreeMap::new(),
            hi_dpi_caches: BTreeMap::new(),
            dirty_vector_cache_ids: BTreeSet::new(),
            next_vc_seq: 0,
            output_size,
            scale,
            last_scale_x: scale as f32,
            last_scale_y: scale as f32,
            quality,
            last_swf_quality: None,
            snapshots: BTreeMap::new(),
            snapshot_order: VecDeque::new(),
        })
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

    pub fn set_quality_and_scale(&mut self, quality: StageQuality, scale: u32) {
        let scale = scale.clamp(1, 4);
        if self.quality != quality {
            self.quality = quality;
            self.backend.set_quality(quality);
        }
        if self.scale != scale {
            self.scale = scale;
            for &id in self.vector_caches.keys() {
                self.dirty_vector_cache_ids.insert(id);
            }
        }
    }

    pub fn output_size(&self) -> (u32, u32) {
        self.output_size
    }

    pub fn backend(&self) -> &WgpuRenderBackend<T> {
        &self.backend
    }

    /// Drops all cached GPU shapes, bitmaps, and `CCH1` vector caches (invoked on
    /// `retro_unserialize` / `retro_reset` so resources from a discarded timeline
    /// are never leaked in VRAM).
    pub fn clear_resources(&mut self) {
        self.shape_defs.clear();
        self.bitmap_to_shapes.clear();
        self.shape_caches.clear();
        self.bitmaps.clear();
        self.vector_caches.clear();
        self.hi_dpi_caches.clear();
        self.dirty_vector_cache_ids.clear();
        self.last_swf_quality = None;
        self.snapshots.clear();
        self.snapshot_order.clear();
    }

    /// Captures a lightweight CoW snapshot of GPU resource maps keyed by `(frame_index, hash)`
    /// so RetroArch Run-Ahead / Rewind restores avoid clearing & re-uploading VRAM every frame.
    pub fn snapshot_resources(&mut self, key: (u32, u64)) {
        if !self.snapshots.contains_key(&key) {
            while self.snapshots.len() >= MAX_RENDERER_SNAPSHOTS {
                if let Some(oldest) = self.snapshot_order.pop_front() {
                    self.snapshots.remove(&oldest);
                } else {
                    break;
                }
            }
            self.snapshot_order.push_back(key);
        }
        self.snapshots.insert(
            key,
            RendererSnapshot {
                shape_defs: self.shape_defs.clone(),
                bitmap_to_shapes: self.bitmap_to_shapes.clone(),
                shape_caches: self.shape_caches.clone(),
                bitmaps: self.bitmaps.clone(),
                vector_caches: self.vector_caches.clone(),
                hi_dpi_caches: self.hi_dpi_caches.clone(),
                dirty_vector_cache_ids: self.dirty_vector_cache_ids.clone(),
                next_vc_seq: self.next_vc_seq,
                last_swf_quality: self.last_swf_quality,
            },
        );
    }

    pub fn has_snapshot(&self, key: (u32, u64)) -> bool {
        self.snapshots.contains_key(&key)
    }

    pub fn restore_snapshot(&mut self, key: (u32, u64)) -> bool {
        let Some(snap) = self.snapshots.get(&key).cloned() else {
            return false;
        };
        self.shape_defs = snap.shape_defs;
        self.bitmap_to_shapes = snap.bitmap_to_shapes;
        self.shape_caches = snap.shape_caches;
        self.bitmaps = snap.bitmaps;
        self.vector_caches = snap.vector_caches;
        self.hi_dpi_caches = snap.hi_dpi_caches;
        self.dirty_vector_cache_ids = snap.dirty_vector_cache_ids;
        self.next_vc_seq = snap.next_vc_seq;
        if self.last_swf_quality != snap.last_swf_quality {
            self.last_swf_quality = snap.last_swf_quality;
            let effective_q = snap.last_swf_quality.unwrap_or(self.quality);
            if self.quality == StageQuality::High || snap.last_swf_quality.is_some() {
                self.backend.set_quality(effective_q);
            }
        }
        true
    }

    pub fn cached_resource_counts(&self) -> (usize, usize) {
        (self.shape_defs.len(), self.bitmaps.len())
    }

    pub fn active_quality(&self) -> StageQuality {
        self.quality
    }

    /// Evicts freed resources, uploads dirty bitmaps / `DRT1` subrects / shapes,
    /// rasterizes dirty `CCH1` offscreen GPU filter caches in child-before-parent order,
    /// and submits the full vector+bitmap frame to the GPU via `WgpuRenderBackend`.
    pub fn render_rfd2(
        &mut self,
        frame: &Rfd2Frame,
        virtual_cursor: Option<(f32, f32)>,
    ) -> (u32, u32) {
        if let Some(q) = frame.stage_quality
            && self.last_swf_quality != Some(q)
        {
            let prev = self.last_swf_quality;
            self.last_swf_quality = Some(q);
            // Respect explicit user RetroArch `ruffle_quality` override on initial frame;
            // apply SWF `stage.quality` only when user left default (`High`) or when the
            // SWF dynamically mutates `stage.quality` mid-movie.
            if prev.is_some() || self.quality == StageQuality::High {
                self.backend.set_quality(q);
            }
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
                // Backed by a lossless CCH1 GPU vector cache; skip the 0-byte/1x placeholder.
                continue;
            }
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

            // Reuse existing GPU texture allocation via `update_texture` when dimensions match
            // to eliminate VRAM churn on animated `BitmapData` updates.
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
                self.invalidate_shapes_for_bitmap(bmp.id);
            }
        }

        // Apply DRT1 partial dirty-rect sub-uploads into existing GPU textures.
        // Batch all CoW clones first and flush active GPU work at most once so
        // multi-rect frames avoid per-texture pipeline stalls.
        if !frame.dirty_bitmap_rects.is_empty() {
            let mut valid_rects: Vec<(usize, u32, u32)> = Vec::new();
            let mut cow_ids: BTreeSet<u32> = BTreeSet::new();
            for (idx, rect) in frame.dirty_bitmap_rects.iter().enumerate() {
                if rect.width == 0 || rect.height == 0 {
                    continue;
                }
                let expected_len = (rect.width as usize)
                    .checked_mul(rect.height as usize)
                    .and_then(|px| px.checked_mul(4));
                if expected_len != Some(rect.rgba.len()) {
                    continue;
                }
                let Some((existing, ew, eh)) = self.bitmaps.get(&rect.id) else {
                    continue;
                };
                if rect.x.saturating_add(rect.width) > *ew
                    || rect.y.saturating_add(rect.height) > *eh
                {
                    continue;
                }
                if Arc::strong_count(&existing.0) > 1 {
                    cow_ids.insert(rect.id);
                }
                valid_rects.push((idx, *ew, *eh));
            }
            for id in cow_ids {
                if let Some((existing, ew, eh)) = self
                    .bitmaps
                    .get(&id)
                    .map(|(h, ew, eh)| (h.clone(), *ew, *eh))
                    && let Ok(cloned) = self.backend.clone_texture_with_flush(&existing, false)
                {
                    self.bitmaps.insert(id, (cloned, ew, eh));
                    self.invalidate_shapes_for_bitmap(id);
                }
            }
            if !valid_rects.is_empty() {
                self.backend.flush_active_frame();
            }
            for (idx, _ew, _eh) in valid_rects {
                let rect = &frame.dirty_bitmap_rects[idx];
                self.vector_caches.remove(&rect.id);
                self.hi_dpi_caches.remove(&rect.id);
                self.dirty_vector_cache_ids.remove(&rect.id);
                if let Some((target_handle, _, _)) = self.bitmaps.get(&rect.id) {
                    let target_handle = target_handle.clone();
                    let _ = self.backend.update_texture_subrect_with_flush(
                        &target_handle,
                        rect.x,
                        rect.y,
                        rect.width,
                        rect.height,
                        &rect.rgba,
                        false,
                    );
                }
            }
        }

        for shape in &frame.dirty_shapes {
            let id = shape.id;
            let arc_shape = Arc::new(shape.clone());
            if let Some(old_shape) = self.shape_defs.insert(id, Arc::clone(&arc_shape)) {
                self.unregister_shape_bitmap_refs(id, &old_shape);
            }
            self.register_shape_bitmap_refs(id, &arc_shape);
            self.shape_caches.remove(&id);
        }

        for vc in &frame.dirty_vector_caches {
            let id = vc.id;
            let seq = self.next_vc_seq;
            self.next_vc_seq = self.next_vc_seq.wrapping_add(1);
            self.bitmaps.remove(&id);
            self.invalidate_shapes_for_bitmap(id);
            self.vector_caches.insert(
                id,
                StoredVectorCache {
                    seq,
                    cache: vc.clone(),
                },
            );
            self.dirty_vector_cache_ids.insert(id);
        }

        let stage_w = frame.width.max(1);
        let stage_h = frame.height.max(1);
        let out_w = stage_w.saturating_mul(self.scale).min(MAX_GPU_DIM);
        let out_h = stage_h.saturating_mul(self.scale).min(MAX_GPU_DIM);
        let scale_x = out_w as f32 / stage_w as f32;
        let scale_y = out_h as f32 / stage_h as f32;

        if self.output_size != (out_w, out_h) {
            self.output_size = (out_w, out_h);
            self.backend.set_viewport_dimensions(ViewportDimensions {
                width: out_w,
                height: out_h,
                scale_factor: f64::from(scale_x.max(scale_y)),
            });
        }

        if (self.last_scale_x - scale_x).abs() > 1e-3 || (self.last_scale_y - scale_y).abs() > 1e-3
        {
            self.last_scale_x = scale_x;
            self.last_scale_y = scale_y;
            for &id in self.vector_caches.keys() {
                self.dirty_vector_cache_ids.insert(id);
            }
        }

        // Rasterize dirty CCH1 vector caches in strict child-before-parent (`seq`) order.
        let mut dirty_vcs: Vec<(u64, u32)> = self
            .dirty_vector_cache_ids
            .iter()
            .filter_map(|id| self.vector_caches.get(id).map(|vc| (vc.seq, *id)))
            .collect();
        dirty_vcs.sort_by_key(|&(seq, _)| seq);
        self.dirty_vector_cache_ids.clear();

        // Phase 1: allocate/reuse GPU backing textures for every dirty cache.
        for &(_, id) in &dirty_vcs {
            let Some(svc) = self.vector_caches.get(&id) else {
                continue;
            };
            let vc = &svc.cache;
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
            let Some(svc) = self.vector_caches.get(&id) else {
                continue;
            };
            let Some(hc) = cmd_ctx.hi_dpi_caches.get(&id) else {
                continue;
            };
            let (hc_handle, hc_sx, hc_sy) = (hc.handle.clone(), hc.scale_x, hc.scale_y);
            let cmds = build_command_list(&svc.cache.commands, &mut cmd_ctx, hc_sx, hc_sy);
            let filters = convert_filters(
                &svc.cache.filters,
                cmd_ctx.bitmaps,
                cmd_ctx.hi_dpi_caches,
                hc_sx,
                hc_sy,
            );
            cache_entries.push(BitmapCacheEntry {
                handle: hc_handle,
                commands: cmds,
                clear: svc.cache.clear,
                filters,
            });
        }

        let mut cmd_list = build_command_list(&frame.commands, &mut cmd_ctx, scale_x, scale_y);
        if let Some((cx, cy)) = virtual_cursor {
            append_virtual_cursor_commands(&mut cmd_list, cx, cy, scale_x.max(scale_y));
        }

        self.backend
            .submit_frame(frame.clear_color, cmd_list, cache_entries);

        self.output_size
    }
}

// ---------------------------------------------------------------------------
// Hardware Vulkan Target (`RETRO_HW_RENDER_CONTEXT_VULKAN` via `wgpu-hal`)
// ---------------------------------------------------------------------------

const TRANSITION_WGSL: &str = r#"
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@compute @workgroup_size(1)
fn main() {
    let _dim = textureDimensions(src_tex);
}
"#;

static VK_APP_INFO: vk::ApplicationInfo<'static> = vk::ApplicationInfo {
    s_type: vk::StructureType::APPLICATION_INFO,
    p_next: ptr::null(),
    p_application_name: c"Ruffle Deterministic Libretro".as_ptr(),
    application_version: vk::make_api_version(0, 0, 8, 0),
    p_engine_name: c"Ruffle wgpu".as_ptr(),
    engine_version: vk::make_api_version(0, 0, 8, 0),
    api_version: vk::API_VERSION_1_2,
    _marker: std::marker::PhantomData,
};

unsafe extern "C" fn vk_get_application_info() -> *const vk::ApplicationInfo<'static> {
    &raw const VK_APP_INFO
}

static NEGOTIATED_VK_EXTENSIONS: Mutex<Vec<&'static CStr>> = Mutex::new(Vec::new());

unsafe extern "C" fn vk_create_device2(
    context: *mut RetroVulkanContext,
    instance: vk::Instance,
    gpu: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
    create_device_wrapper: RetroVulkanCreateDeviceWrapperT,
    opaque: *mut c_void,
) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        if context.is_null() {
            return false;
        }
        let Some(wrapper) = create_device_wrapper else {
            return false;
        };

        let entry = ash::Entry::from_static_fn(ash::StaticFn {
            get_instance_proc_addr,
        });
        let raw_instance = ash::Instance::load(entry.static_fn(), instance);

        let chosen_gpu = if gpu != vk::PhysicalDevice::null() {
            gpu
        } else {
            let Ok(devices) = raw_instance.enumerate_physical_devices() else {
                return false;
            };
            let mut best: Option<(u8, vk::PhysicalDevice)> = None;
            for dev in devices {
                let qprops = raw_instance.get_physical_device_queue_family_properties(dev);
                let has_gfx_compute = qprops.iter().any(|q| {
                    q.queue_count > 0
                        && q.queue_flags
                            .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                });
                if !has_gfx_compute {
                    continue;
                }
                let p = raw_instance.get_physical_device_properties(dev);
                let score = match p.device_type {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 3,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
                    vk::PhysicalDeviceType::VIRTUAL_GPU => 1,
                    _ => 0,
                };
                if best.is_none_or(|(s, _)| score > s) {
                    best = Some((score, dev));
                }
            }
            match best {
                Some((_, dev)) => dev,
                None => return false,
            }
        };

        let qprops = raw_instance.get_physical_device_queue_family_properties(chosen_gpu);
        let Some(queue_family_index) = qprops.iter().enumerate().find_map(|(idx, q)| {
            (q.queue_count > 0
                && q.queue_flags
                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE))
            .then_some(idx as u32)
        }) else {
            return false;
        };

        let presentation_queue_family_index = if surface != vk::SurfaceKHR::null() {
            let surf_loader = ash::khr::surface::Instance::new(&entry, &raw_instance);
            if surf_loader
                .get_physical_device_surface_support(chosen_gpu, queue_family_index, surface)
                .unwrap_or(false)
            {
                queue_family_index
            } else {
                qprops
                    .iter()
                    .enumerate()
                    .find_map(|(idx, q)| {
                        (q.queue_count > 0
                            && surf_loader
                                .get_physical_device_surface_support(
                                    chosen_gpu,
                                    idx as u32,
                                    surface,
                                )
                                .unwrap_or(false))
                        .then_some(idx as u32)
                    })
                    .unwrap_or(queue_family_index)
            }
        } else {
            queue_family_index
        };

        let props = raw_instance.get_physical_device_properties(chosen_gpu);
        let api_version = props.api_version.min(vk::API_VERSION_1_3);

        let instance_for_device = raw_instance.clone();
        let Ok(hal_instance) = wgpu_hal::vulkan::Instance::from_raw(
            entry,
            raw_instance,
            api_version,
            0,
            None,
            Vec::new(),
            wgpu::InstanceFlags::empty(),
            wgpu::MemoryBudgetThresholds::default(),
            false,
            Some(Box::new(|| {})),
        ) else {
            return false;
        };

        let Some(exposed) = hal_instance.expose_adapter(chosen_gpu) else {
            return false;
        };

        let features = wgpu::Features::empty();
        let enabled_exts = exposed.adapter.required_device_extensions(features);
        let mut enabled_phd_features = exposed
            .adapter
            .physical_device_features(&enabled_exts, features);

        let queue_priorities = [1.0f32];
        let mut queue_create_infos = vec![
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family_index)
                .queue_priorities(&queue_priorities),
        ];
        if presentation_queue_family_index != queue_family_index {
            queue_create_infos.push(
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(presentation_queue_family_index)
                    .queue_priorities(&queue_priorities),
            );
        }

        let ext_ptrs: Vec<*const c_char> = enabled_exts.iter().map(|s| s.as_ptr()).collect();
        let mut device_create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_create_infos)
            .enabled_extension_names(&ext_ptrs);
        device_create_info = enabled_phd_features.add_to_device_create(device_create_info);

        let vk_device = wrapper(
            chosen_gpu,
            opaque,
            (&raw const device_create_info).cast::<vk::DeviceCreateInfo<'static>>(),
        );
        if vk_device == vk::Device::null() {
            return false;
        }

        let ash_dev = ash::Device::load(instance_for_device.fp_v1_0(), vk_device);
        let queue = ash_dev.get_device_queue(queue_family_index, 0);
        let presentation_queue = ash_dev.get_device_queue(presentation_queue_family_index, 0);

        *context = RetroVulkanContext {
            gpu: chosen_gpu,
            device: vk_device,
            queue,
            queue_family_index,
            presentation_queue,
            presentation_queue_family_index,
        };

        if let Ok(mut guard) = NEGOTIATED_VK_EXTENSIONS.lock() {
            *guard = enabled_exts;
        }

        true
    }))
    .unwrap_or(false)
}

pub static VULKAN_NEGOTIATION_V2: RetroHwRenderContextNegotiationInterfaceVulkan =
    RetroHwRenderContextNegotiationInterfaceVulkan {
        interface_type: RETRO_HW_RENDER_CONTEXT_NEGOTIATION_INTERFACE_VULKAN,
        interface_version: RETRO_HW_RENDER_CONTEXT_NEGOTIATION_INTERFACE_VULKAN_VERSION,
        get_application_info: Some(vk_get_application_info),
        create_device: None,
        destroy_device: None,
        create_instance: None,
        create_device2: Some(vk_create_device2),
    };

struct VulkanSlot {
    texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    vk_image_view: vk::ImageView,
    create_info: vk::ImageViewCreateInfo<'static>,
}

pub struct LibretroVulkanTarget {
    vk_iface: *const RetroHwRenderInterfaceVulkan,
    ash_device: ash::Device,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    slots: Vec<VulkanSlot>,
    transition_bgl: wgpu::BindGroupLayout,
    transition_pipeline: wgpu::ComputePipeline,
}

// Safety: Libretro invokes video callbacks exclusively on the frontend render thread.
unsafe impl Send for LibretroVulkanTarget {}
unsafe impl Sync for LibretroVulkanTarget {}

impl std::fmt::Debug for LibretroVulkanTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LibretroVulkanTarget")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("slots", &self.slots.len())
            .finish()
    }
}

#[derive(Debug)]
pub struct LibretroVulkanFrame {
    slot_index: usize,
    view: wgpu::TextureView,
}

impl RenderTargetFrame for LibretroVulkanFrame {
    fn into_view(self) -> wgpu::TextureView {
        self.view
    }

    fn view(&self) -> &wgpu::TextureView {
        &self.view
    }
}

impl LibretroVulkanTarget {
    fn build_slots(
        device: &wgpu::Device,
        ash_device: &ash::Device,
        bgl: &wgpu::BindGroupLayout,
        count: usize,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> Result<Vec<VulkanSlot>, String> {
        let mut slots = Vec::with_capacity(count);
        for i in 0..count {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&format!("libretro_vk_slot_{i}")),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                view_formats: &[format],
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
            });
            let sampled_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("libretro_vk_transition_bg"),
                layout: bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&sampled_view),
                }],
            });

            let raw_image = unsafe {
                texture
                    .as_hal::<wgpu_hal::api::Vulkan>()
                    .map(|hal_tex| hal_tex.raw_handle())
            }
            .ok_or_else(|| "Failed to extract raw VkImage from wgpu Vulkan texture".to_string())?;

            let create_info = vk::ImageViewCreateInfo::default()
                .image(raw_image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });

            let vk_image_view = unsafe { ash_device.create_image_view(&create_info, None) }
                .map_err(|e| format!("vkCreateImageView failed: {e}"))?;

            slots.push(VulkanSlot {
                texture,
                bind_group,
                vk_image_view,
                create_info,
            });
        }
        Ok(slots)
    }

    fn destroy_slot_views(&mut self) {
        for slot in &self.slots {
            unsafe {
                self.ash_device.destroy_image_view(slot.vk_image_view, None);
            }
        }
        self.slots.clear();
    }

    fn current_slot_index(&self) -> usize {
        let iface = unsafe { &*self.vk_iface };
        let idx = iface
            .get_sync_index
            .map_or(0, |f| unsafe { f(iface.handle) }) as usize;
        idx % self.slots.len().max(1)
    }
}

impl Drop for LibretroVulkanTarget {
    fn drop(&mut self) {
        let iface = unsafe { &*self.vk_iface };
        if let Some(lock) = iface.lock_queue {
            unsafe { lock(iface.handle) };
        }
        let _ = unsafe { self.ash_device.device_wait_idle() };
        self.destroy_slot_views();
        if let Some(unlock) = iface.unlock_queue {
            unsafe { unlock(iface.handle) };
        }
    }
}

impl RenderTarget for LibretroVulkanTarget {
    type Frame = LibretroVulkanFrame;

    fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self.width == w && self.height == h {
            return;
        }
        let iface = unsafe { &*self.vk_iface };
        if let Some(lock) = iface.lock_queue {
            unsafe { lock(iface.handle) };
        }
        let _ = unsafe { self.ash_device.device_wait_idle() };
        let count = self.slots.len().max(2);
        self.destroy_slot_views();
        if let Some(unlock) = iface.unlock_queue {
            unsafe { unlock(iface.handle) };
        }
        if let Ok(slots) = Self::build_slots(
            device,
            &self.ash_device,
            &self.transition_bgl,
            count,
            w,
            h,
            self.format,
        ) {
            self.slots = slots;
            self.width = w;
            self.height = h;
        }
    }

    fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    fn width(&self) -> u32 {
        self.width
    }

    fn height(&self) -> u32 {
        self.height
    }

    fn get_next_texture(&mut self) -> Option<Self::Frame> {
        let idx = self.current_slot_index();
        let slot = self.slots.get(idx)?;
        let view = slot.texture.create_view(&wgpu::TextureViewDescriptor::default());
        Some(LibretroVulkanFrame {
            slot_index: idx,
            view,
        })
    }

    fn submit<I: IntoIterator<Item = wgpu::CommandBuffer>>(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        command_buffers: I,
        frame: Self::Frame,
    ) -> wgpu::SubmissionIndex {
        let mut cmds: Vec<wgpu::CommandBuffer> = command_buffers.into_iter().collect();

        // Append a 1-thread compute pass reading `slot.texture` so wgpu-core cleanly
        // transitions the image to VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL while
        // keeping its internal layout tracker 100% synchronized!
        if let Some(slot) = self.slots.get(frame.slot_index) {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("libretro_vk_layout_transition"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("libretro_vk_transition_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.transition_pipeline);
                pass.set_bind_group(0, &slot.bind_group, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            cmds.push(encoder.finish());
        }

        let iface = unsafe { &*self.vk_iface };
        if let Some(lock) = iface.lock_queue {
            unsafe { lock(iface.handle) };
        }
        let sub_idx = queue.submit(cmds);
        if let Some(unlock) = iface.unlock_queue {
            unsafe { unlock(iface.handle) };
        }

        if let Some(slot) = self.slots.get(frame.slot_index)
            && let Some(set_image) = iface.set_image
        {
            let retro_img = RetroVulkanImage {
                image_view: slot.vk_image_view,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                create_info: slot.create_info,
            };
            unsafe {
                set_image(
                    iface.handle,
                    &raw const retro_img,
                    0,
                    ptr::null(),
                    vk::QUEUE_FAMILY_IGNORED,
                );
            }
        }

        sub_idx
    }
}

/// Initializes `WgpuPacketRenderer<LibretroVulkanTarget>` wrapping RetroArch's external Vulkan context.
pub unsafe fn create_vulkan_renderer(
    vk_iface: *const RetroHwRenderInterfaceVulkan,
    width: u32,
    height: u32,
    scale: u32,
    quality: StageQuality,
) -> Result<WgpuPacketRenderer<LibretroVulkanTarget>, String> {
    if vk_iface.is_null() {
        return Err("RetroArch Vulkan interface pointer is null".to_string());
    }
    let iface = unsafe { &*vk_iface };
    let entry = unsafe {
        ash::Entry::from_static_fn(ash::StaticFn {
            get_instance_proc_addr: iface.get_instance_proc_addr,
        })
    };
    let raw_instance = unsafe { ash::Instance::load(entry.static_fn(), iface.instance) };
    let raw_device = unsafe {
        ash::Device::load_with(
            |name| {
                std::mem::transmute((iface.get_device_proc_addr)(
                    iface.device,
                    name.as_ptr(),
                ))
            },
            iface.device,
        )
    };
    let ash_device_for_target = raw_device.clone();

    let props = unsafe { raw_instance.get_physical_device_properties(iface.gpu) };
    let api_version = props.api_version.min(vk::API_VERSION_1_3);

    // No-op drop callbacks guarantee wgpu NEVER destroys RetroArch's VkInstance / VkDevice.
    let hal_instance = unsafe {
        wgpu_hal::vulkan::Instance::from_raw(
            entry,
            raw_instance,
            api_version,
            0,
            None,
            Vec::new(),
            wgpu::InstanceFlags::empty(),
            wgpu::MemoryBudgetThresholds::default(),
            false,
            Some(Box::new(|| {})),
        )
    }
    .map_err(|e| format!("wgpu_hal::vulkan::Instance::from_raw failed: {e}"))?;

    let exposed = hal_instance
        .expose_adapter(iface.gpu)
        .ok_or_else(|| "wgpu_hal::vulkan::Instance::expose_adapter returned None".to_string())?;

    let features = wgpu::Features::empty();
    let limits = wgpu::Limits::downlevel_defaults().using_resolution(exposed.capabilities.limits.clone());

    let negotiated_exts: Vec<&'static CStr> = NEGOTIATED_VK_EXTENSIONS
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();

    let open_device = unsafe {
        exposed.adapter.device_from_raw(
            raw_device,
            Some(Box::new(|| {})),
            &negotiated_exts,
            features,
            &limits,
            &wgpu::MemoryHints::default(),
            iface.queue_index,
            0,
        )
    }
    .map_err(|e| format!("wgpu_hal::vulkan::Adapter::device_from_raw failed: {e}"))?;

    let wgpu_instance = unsafe { wgpu::Instance::from_hal::<wgpu_hal::api::Vulkan>(hal_instance) };
    let wgpu_adapter = unsafe { wgpu_instance.create_adapter_from_hal(exposed) };
    let (device, queue) = unsafe {
        wgpu_adapter.create_device_from_hal(
            open_device,
            &wgpu::DeviceDescriptor {
                label: Some("ruffle_libretro_vulkan_device"),
                required_features: features,
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
            },
        )
    }
    .map_err(|e| format!("wgpu create_device_from_hal (Vulkan) failed: {e}"))?;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("libretro_vk_transition_shader"),
        source: wgpu::ShaderSource::Wgsl(TRANSITION_WGSL.into()),
    });
    let transition_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("libretro_vk_transition_bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("libretro_vk_transition_layout"),
        bind_group_layouts: &[Some(&transition_bgl)],
        immediate_size: 0,
    });
    let transition_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("libretro_vk_transition_pipeline"),
        layout: Some(&layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let mask = iface
        .get_sync_index_mask
        .map_or(0b11, |f| unsafe { f(iface.handle) });
    let slot_count = (mask.count_ones() as usize).clamp(2, 8);
    let out_w = width.max(1).saturating_mul(scale.clamp(1, 4)).min(4096);
    let out_h = height.max(1).saturating_mul(scale.clamp(1, 4)).min(4096);
    let format = wgpu::TextureFormat::Rgba8Unorm;

    let slots = LibretroVulkanTarget::build_slots(
        &device,
        &ash_device_for_target,
        &transition_bgl,
        slot_count,
        out_w,
        out_h,
        format,
    )?;

    let target = LibretroVulkanTarget {
        vk_iface,
        ash_device: ash_device_for_target,
        width: out_w,
        height: out_h,
        format,
        slots,
        transition_bgl,
        transition_pipeline,
    };

    let descriptors = Arc::new(Descriptors::new(wgpu_instance, wgpu_adapter, device, queue));
    WgpuPacketRenderer::new(descriptors, target, scale, quality)
}

// ---------------------------------------------------------------------------
// Hardware OpenGL Core / GLES3 Target (`RETRO_HW_RENDER_CONTEXT_OPENGL_CORE`)
// ---------------------------------------------------------------------------

#[cfg(not(target_os = "macos"))]
struct SendSyncGl(glow::Context);

// SAFETY: Libretro guarantees all OpenGL callbacks execute on the single frontend GL thread
// while `CORE` mutex is held.
#[cfg(not(target_os = "macos"))]
unsafe impl Send for SendSyncGl {}
#[cfg(not(target_os = "macos"))]
unsafe impl Sync for SendSyncGl {}

/// Bridges OpenGL state between RetroArch's frontend video driver and `wgpu-hal`'s GLES backend.
///
/// `wgpu-hal` assumes exclusive ownership of the GL context and binds its internal VAO once at
/// initialization, whereas RetroArch's OpenGL driver expects clean default GL state (VAO 0,
/// samplers unbound, scissor/blend/sRGB disabled) after `retro_run` and rebinds VAO 0 on its own
/// draw pass. Restoring `wgpu`'s VAO before each render and resetting GL defaults after blit
/// eliminates both Frame-1 black screens (stale sampler/scissor state) and Frame-2+ `0x502`
/// `GL_INVALID_OPERATION` draw failures (missing VAO on OpenGL 3.3 Core).
#[cfg(not(target_os = "macos"))]
#[derive(Clone)]
pub struct GlStateBridge {
    gl: Arc<SendSyncGl>,
    wgpu_vao: Arc<AtomicU32>,
}

#[cfg(not(target_os = "macos"))]
impl GlStateBridge {
    fn capture_wgpu_vao(&self) {
        use glow::HasContext;
        unsafe {
            let vao = self.gl.0.get_parameter_i32(glow::VERTEX_ARRAY_BINDING) as u32;
            if vao != 0 {
                self.wgpu_vao.store(vao, Ordering::Relaxed);
            }
        }
    }

    fn drain_gl_errors(&self) {
        use glow::HasContext;
        unsafe {
            for _ in 0..8 {
                if self.gl.0.get_error() == glow::NO_ERROR {
                    break;
                }
            }
        }
    }

    /// Restores `wgpu-hal`'s expected OpenGL context state before calling `render_rfd2`.
    pub fn prepare_for_wgpu(&self) {
        use glow::HasContext;
        let gl = &self.gl.0;
        unsafe {
            let vao = self.wgpu_vao.load(Ordering::Relaxed);
            if let Some(nz) = NonZeroU32::new(vao) {
                gl.bind_vertex_array(Some(glow::NativeVertexArray(nz)));
            }
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
            gl.bind_buffer(glow::PIXEL_PACK_BUFFER, None);
            gl.bind_buffer(glow::PIXEL_UNPACK_BUFFER, None);
            gl.disable(glow::SCISSOR_TEST);
            gl.disable(glow::FRAMEBUFFER_SRGB);
            gl.color_mask(true, true, true, true);
            gl.pixel_store_i32(glow::UNPACK_ROW_LENGTH, 0);
            gl.pixel_store_i32(glow::UNPACK_SKIP_ROWS, 0);
            gl.pixel_store_i32(glow::UNPACK_SKIP_PIXELS, 0);
            self.drain_gl_errors();
        }
    }

    /// Resets OpenGL state to clean defaults expected by RetroArch's frontend `gl`/`glcore` driver.
    pub fn reset_for_retroarch(&self) {
        use glow::HasContext;
        let gl = &self.gl.0;
        unsafe {
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
            gl.bind_vertex_array(None);
            gl.use_program(None);
            gl.bind_buffer(glow::ARRAY_BUFFER, None);
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, None);
            gl.bind_buffer(glow::PIXEL_PACK_BUFFER, None);
            gl.bind_buffer(glow::PIXEL_UNPACK_BUFFER, None);
            gl.bind_buffer(glow::UNIFORM_BUFFER, None);
            for unit in 0..8u32 {
                gl.active_texture(glow::TEXTURE0 + unit);
                gl.bind_texture(glow::TEXTURE_2D, None);
                gl.bind_sampler(unit, None);
            }
            gl.active_texture(glow::TEXTURE0);
            gl.disable(glow::SCISSOR_TEST);
            gl.disable(glow::BLEND);
            gl.disable(glow::DEPTH_TEST);
            gl.disable(glow::STENCIL_TEST);
            gl.disable(glow::CULL_FACE);
            gl.disable(glow::FRAMEBUFFER_SRGB);
            gl.color_mask(true, true, true, true);
            gl.depth_mask(true);
            gl.blend_equation(glow::FUNC_ADD);
            gl.blend_func(glow::ONE, glow::ZERO);
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
            gl.pixel_store_i32(glow::PACK_ALIGNMENT, 4);
            gl.pixel_store_i32(glow::UNPACK_ROW_LENGTH, 0);
            gl.pixel_store_i32(glow::UNPACK_SKIP_ROWS, 0);
            gl.pixel_store_i32(glow::UNPACK_SKIP_PIXELS, 0);
            self.drain_gl_errors();
        }
    }
}

/// Hardware OpenGL renderer pairing `WgpuPacketRenderer<LibretroGlTarget>` with `GlStateBridge`.
#[cfg(not(target_os = "macos"))]
pub struct GlWgpuRenderer {
    renderer: WgpuPacketRenderer<LibretroGlTarget>,
    gl_state: GlStateBridge,
}

#[cfg(not(target_os = "macos"))]
impl GlWgpuRenderer {
    pub fn set_quality_and_scale(&mut self, quality: StageQuality, scale: u32) {
        self.renderer.set_quality_and_scale(quality, scale);
    }

    pub fn clear_resources(&mut self) {
        self.renderer.clear_resources();
    }

    pub fn snapshot_resources(&mut self, key: (u32, u64)) {
        self.renderer.snapshot_resources(key);
    }

    pub fn has_snapshot(&self, key: (u32, u64)) -> bool {
        self.renderer.has_snapshot(key)
    }

    pub fn restore_snapshot(&mut self, key: (u32, u64)) -> bool {
        self.renderer.restore_snapshot(key)
    }

    pub fn output_size(&self) -> (u32, u32) {
        self.renderer.output_size()
    }

    pub fn render_rfd2(
        &mut self,
        frame: &Rfd2Frame,
        virtual_cursor: Option<(f32, f32)>,
    ) -> (u32, u32) {
        self.gl_state.prepare_for_wgpu();
        self.renderer.render_rfd2(frame, virtual_cursor)
    }
}

#[cfg(not(target_os = "macos"))]
pub struct LibretroGlTarget {
    gl_state: GlStateBridge,
    read_fbo: glow::Framebuffer,
    get_current_framebuffer: RetroHwGetCurrentFramebufferT,
    texture: wgpu::Texture,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
}

#[cfg(not(target_os = "macos"))]
impl std::fmt::Debug for LibretroGlTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LibretroGlTarget")
            .field("width", &self.width)
            .field("height", &self.height)
            .finish()
    }
}

#[cfg(not(target_os = "macos"))]
#[derive(Debug)]
pub struct LibretroGlFrame(wgpu::TextureView);

#[cfg(not(target_os = "macos"))]
impl RenderTargetFrame for LibretroGlFrame {
    fn into_view(self) -> wgpu::TextureView {
        self.0
    }

    fn view(&self) -> &wgpu::TextureView {
        &self.0
    }
}

#[cfg(not(target_os = "macos"))]
impl LibretroGlTarget {
    fn make_texture(device: &wgpu::Device, width: u32, height: u32, format: wgpu::TextureFormat) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("libretro_gl_target"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            view_formats: &[format],
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        })
    }
}

#[cfg(not(target_os = "macos"))]
impl Drop for LibretroGlTarget {
    fn drop(&mut self) {
        use glow::HasContext;
        unsafe {
            self.gl_state.gl.0.delete_framebuffer(self.read_fbo);
        }
    }
}

#[cfg(not(target_os = "macos"))]
impl RenderTarget for LibretroGlTarget {
    type Frame = LibretroGlFrame;

    fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self.width == w && self.height == h {
            return;
        }
        self.texture = Self::make_texture(device, w, h, self.format);
        self.width = w;
        self.height = h;
    }

    fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    fn width(&self) -> u32 {
        self.width
    }

    fn height(&self) -> u32 {
        self.height
    }

    fn get_next_texture(&mut self) -> Option<Self::Frame> {
        Some(LibretroGlFrame(
            self.texture.create_view(&wgpu::TextureViewDescriptor::default()),
        ))
    }

    fn submit<I: IntoIterator<Item = wgpu::CommandBuffer>>(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        command_buffers: I,
        _frame: Self::Frame,
    ) -> wgpu::SubmissionIndex {
        use glow::HasContext;
        let idx = queue.submit(command_buffers);
        // Capture wgpu-hal's internal VAO (may be bound lazily during first queue submit).
        self.gl_state.capture_wgpu_vao();

        // Zero-readback GPU blit from wgpu's GL texture directly into RetroArch's current FBO.
        let raw_tex = unsafe {
            self.texture
                .as_hal::<wgpu_hal::api::Gles>()
                .and_then(|t| match t.inner {
                    wgpu_hal::gles::TextureInner::Texture { raw, .. } => Some(raw),
                    _ => None,
                })
        };

        if let Some(gl_tex) = raw_tex {
            let dst_fbo_id = self
                .get_current_framebuffer
                .map_or(0, |f| unsafe { f() }) as u32;
            let dst_fbo = NonZeroU32::new(dst_fbo_id).map(glow::NativeFramebuffer);
            let w = self.width as i32;
            let h = self.height as i32;
            let gl = &self.gl_state.gl.0;
            unsafe {
                gl.disable(glow::SCISSOR_TEST);
                gl.disable(glow::FRAMEBUFFER_SRGB);
                gl.color_mask(true, true, true, true);
                gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(self.read_fbo));
                gl.framebuffer_texture_2d(
                    glow::READ_FRAMEBUFFER,
                    glow::COLOR_ATTACHMENT0,
                    glow::TEXTURE_2D,
                    Some(gl_tex),
                    0,
                );
                gl.read_buffer(glow::COLOR_ATTACHMENT0);
                gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, dst_fbo);
                if dst_fbo.is_some() {
                    gl.draw_buffers(&[glow::COLOR_ATTACHMENT0]);
                }
                // Flip Y during blit because RetroArch's OpenGL framebuffer is bottom-left origin.
                gl.blit_framebuffer(
                    0,
                    0,
                    w,
                    h,
                    0,
                    h,
                    w,
                    0,
                    glow::COLOR_BUFFER_BIT,
                    glow::NEAREST,
                );
                gl.framebuffer_texture_2d(
                    glow::READ_FRAMEBUFFER,
                    glow::COLOR_ATTACHMENT0,
                    glow::TEXTURE_2D,
                    None,
                    0,
                );
            }
        }

        // Always restore clean GL defaults before returning control to RetroArch's video driver.
        self.gl_state.reset_for_retroarch();

        idx
    }
}

#[cfg(not(target_os = "macos"))]
fn resolve_gl_proc(get_proc: RetroHwGetProcAddressT, name: &str) -> *const c_void {
    let Some(loader) = get_proc else {
        return ptr::null();
    };
    let Ok(cstr) = CString::new(name) else {
        return ptr::null();
    };
    match unsafe { loader(cstr.as_ptr()) } {
        Some(fn_ptr) => fn_ptr as *const c_void,
        None => ptr::null(),
    }
}

#[cfg(not(target_os = "macos"))]
pub unsafe fn create_gl_renderer(
    get_proc_address: RetroHwGetProcAddressT,
    get_current_framebuffer: RetroHwGetCurrentFramebufferT,
    width: u32,
    height: u32,
    scale: u32,
    quality: StageQuality,
) -> Result<GlWgpuRenderer, String> {
    use glow::HasContext;
    let exposed = unsafe {
        wgpu_hal::gles::Adapter::new_external(
            |name| resolve_gl_proc(get_proc_address, name),
            wgpu::GlBackendOptions::default(),
        )
    }
    .ok_or_else(|| "wgpu_hal::gles::Adapter::new_external returned None".to_string())?;

    let wgpu_instance = create_wgpu_instance(
        wgpu::Backends::GL,
        wgpu::BackendOptions::default(),
        None,
    );
    let adapter = unsafe { wgpu_instance.create_adapter_from_hal(exposed) };
    let limits = wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits());
    let (device, queue) = futures::executor::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("ruffle_libretro_gl_device"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        },
    ))
    .map_err(|e| format!("wgpu request_device (GL) failed: {e}"))?;

    let gl = Arc::new(SendSyncGl(unsafe {
        glow::Context::from_loader_function(|name| resolve_gl_proc(get_proc_address, name))
    }));
    let read_fbo = unsafe { gl.0.create_framebuffer() }
        .map_err(|e| format!("glGenFramebuffers failed: {e}"))?;

    let gl_state = GlStateBridge {
        gl,
        wgpu_vao: Arc::new(AtomicU32::new(0)),
    };
    gl_state.capture_wgpu_vao();

    let out_w = width.max(1).saturating_mul(scale.clamp(1, 4)).min(MAX_GPU_DIM);
    let out_h = height.max(1).saturating_mul(scale.clamp(1, 4)).min(MAX_GPU_DIM);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let texture = LibretroGlTarget::make_texture(&device, out_w, out_h, format);

    let target = LibretroGlTarget {
        gl_state: gl_state.clone(),
        read_fbo,
        get_current_framebuffer,
        texture,
        width: out_w,
        height: out_h,
        format,
    };
    let descriptors = Arc::new(Descriptors::new(wgpu_instance, adapter, device, queue));
    let renderer = WgpuPacketRenderer::new(descriptors, target, scale, quality)?;
    gl_state.capture_wgpu_vao();
    gl_state.reset_for_retroarch();
    Ok(GlWgpuRenderer { renderer, gl_state })
}

// ---------------------------------------------------------------------------
// Standalone Offscreen wgpu Renderer (for headless GPU CI & readback tests)
// ---------------------------------------------------------------------------

pub struct OffscreenWgpuRenderer {
    inner: WgpuPacketRenderer<TextureTarget>,
}

impl OffscreenWgpuRenderer {
    pub fn new(width: u32, height: u32, scale: u32, quality: StageQuality) -> Result<Self, String> {
        let instance = create_wgpu_instance(
            wgpu::Backends::all(),
            wgpu::BackendOptions::default(),
            None,
        );
        let adapter = futures::executor::block_on(instance.request_adapter(
            &wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            },
        ))
        .map_err(|e| format!("No wgpu adapter available: {e}"))?;

        let limits = wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits());
        let (device, queue) = futures::executor::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("ruffle_libretro_offscreen_device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
            },
        ))
        .map_err(|e| format!("wgpu request_device failed: {e}"))?;

        let out_w = width.max(1).saturating_mul(scale.clamp(1, 4)).min(4096);
        let out_h = height.max(1).saturating_mul(scale.clamp(1, 4)).min(4096);
        let target = TextureTarget::new(&device, (out_w, out_h))
            .map_err(|e| format!("TextureTarget init failed: {e}"))?;
        let descriptors = Arc::new(Descriptors::new(instance, adapter, device, queue));
        let inner = WgpuPacketRenderer::new(descriptors, target, scale, quality)?;
        Ok(Self { inner })
    }

    pub fn render_and_capture_rgba(
        &mut self,
        frame: &Rfd2Frame,
        virtual_cursor: Option<(f32, f32)>,
    ) -> Result<(u32, u32, Vec<u8>), String> {
        let (w, h) = self.inner.render_rfd2(frame, virtual_cursor);
        let img = self
            .inner
            .backend()
            .capture_frame()
            .ok_or_else(|| "Offscreen TextureTarget capture_frame returned None".to_string())?;
        Ok((w, h, img.into_raw()))
    }

    pub fn snapshot_resources(&mut self, key: (u32, u64)) {
        self.inner.snapshot_resources(key);
    }

    pub fn has_snapshot(&self, key: (u32, u64)) -> bool {
        self.inner.has_snapshot(key)
    }

    pub fn restore_snapshot(&mut self, key: (u32, u64)) -> bool {
        self.inner.restore_snapshot(key)
    }

    pub fn cached_resource_counts(&self) -> (usize, usize) {
        self.inner.cached_resource_counts()
    }

    pub fn active_quality(&self) -> StageQuality {
        self.inner.active_quality()
    }
}

// ---------------------------------------------------------------------------
// Software CPU Fallback (`SoftCanvas` RGBA8 -> `RETRO_PIXEL_FORMAT_XRGB8888`)
// ---------------------------------------------------------------------------

#[derive(Default)]
pub struct SoftwareFramebuffer {
    pixels: Vec<u32>,
    width: u32,
    height: u32,
}

impl SoftwareFramebuffer {
    /// Swizzles straight-RGBA8 bytes into Libretro `XRGB8888` (`0x00RRGGBB`) and optionally
    /// stamps the virtual mouse cursor crosshair.
    pub fn update_from_rgba(
        &mut self,
        width: u32,
        height: u32,
        rgba: &[u8],
        virtual_cursor: Option<(f32, f32)>,
    ) -> (&[u32], u32, u32, usize) {
        let count = (width as usize).saturating_mul(height as usize);
        self.pixels.resize(count, 0);
        self.width = width;
        self.height = height;

        for (dst, src) in self.pixels.iter_mut().zip(rgba.as_chunks::<4>().0) {
            *dst = (u32::from(src[0]) << 16) | (u32::from(src[1]) << 8) | u32::from(src[2]);
        }

        if let Some((cx, cy)) = virtual_cursor {
            let ix = cx.round() as i32;
            let iy = cy.round() as i32;
            let w = width as i32;
            let h = height as i32;
            let mut plot = |x: i32, y: i32, color: u32| {
                if x >= 0 && x < w && y >= 0 && y < h {
                    self.pixels[(y as usize) * (width as usize) + (x as usize)] = color;
                }
            };
            for d in -7..=7 {
                for t in -1..=1 {
                    plot(ix + d, iy + t, 0x0000_0000);
                    plot(ix + t, iy + d, 0x0000_0000);
                }
            }
            for d in -6..=6 {
                plot(ix + d, iy, 0x00FF_FFFF);
                plot(ix, iy + d, 0x00FF_FFFF);
            }
        }

        let pitch = (width as usize) * std::mem::size_of::<u32>();
        (&self.pixels, self.width, self.height, pitch)
    }
}

/// Unified active video renderer (Hardware Vulkan, Hardware OpenGL, or Software CPU).
pub enum ActiveRenderer {
    Vulkan(Box<WgpuPacketRenderer<LibretroVulkanTarget>>),
    #[cfg(not(target_os = "macos"))]
    OpenGl(Box<GlWgpuRenderer>),
    Software(SoftwareFramebuffer),
}

impl ActiveRenderer {
    pub fn is_hardware(&self) -> bool {
        !matches!(self, Self::Software(_))
    }

    pub fn set_quality_and_scale(&mut self, quality: StageQuality, scale: u32) {
        match self {
            Self::Vulkan(r) => r.set_quality_and_scale(quality, scale),
            #[cfg(not(target_os = "macos"))]
            Self::OpenGl(r) => r.set_quality_and_scale(quality, scale),
            Self::Software(_) => {}
        }
    }

    pub fn clear_resources(&mut self) {
        match self {
            Self::Vulkan(r) => r.clear_resources(),
            #[cfg(not(target_os = "macos"))]
            Self::OpenGl(r) => r.clear_resources(),
            Self::Software(_) => {}
        }
    }

    pub fn snapshot_resources(&mut self, key: (u32, u64)) {
        match self {
            Self::Vulkan(r) => r.snapshot_resources(key),
            #[cfg(not(target_os = "macos"))]
            Self::OpenGl(r) => r.snapshot_resources(key),
            Self::Software(_) => {}
        }
    }

    pub fn has_snapshot(&self, key: (u32, u64)) -> bool {
        match self {
            Self::Vulkan(r) => r.has_snapshot(key),
            #[cfg(not(target_os = "macos"))]
            Self::OpenGl(r) => r.has_snapshot(key),
            Self::Software(_) => false,
        }
    }

    pub fn restore_snapshot(&mut self, key: (u32, u64)) -> bool {
        match self {
            Self::Vulkan(r) => r.restore_snapshot(key),
            #[cfg(not(target_os = "macos"))]
            Self::OpenGl(r) => r.restore_snapshot(key),
            Self::Software(_) => false,
        }
    }
}
