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
    Rfd2Command, Rfd2DrawOp, Rfd2DrawPath, Rfd2FillStyle, Rfd2Frame, Rfd2Shape,
};
use ash::vk;
use ruffle_render::backend::{RenderBackend, ShapeHandle, ViewportDimensions};
use ruffle_render::bitmap::{Bitmap, BitmapFormat, BitmapHandle, BitmapSize, BitmapSource, PixelRegion, PixelSnapping};
use ruffle_render::commands::{Command, CommandList, RenderBlendMode};
use ruffle_render::matrix::Matrix;
use ruffle_render::quality::StageQuality;
use ruffle_render::shape_utils::{DistilledShape, DrawCommand, DrawPath, FillRule};
use ruffle_render_wgpu::backend::{WgpuRenderBackend, create_wgpu_instance};
use ruffle_render_wgpu::descriptors::Descriptors;
use ruffle_render_wgpu::target::{RenderTarget, RenderTargetFrame, TextureTarget};
use std::collections::HashMap;
#[cfg(not(target_os = "macos"))]
use std::ffi::CString;
use std::ffi::{CStr, c_char, c_void};
use std::ptr;
use std::sync::{Arc, Mutex};
use swf::{
    Color, FillStyle, Fixed8, Fixed16, Gradient, GradientInterpolation, GradientRecord,
    GradientSpread, LineCapStyle, LineJoinStyle, LineStyle, Point, Rectangle, Twips,
};

// ---------------------------------------------------------------------------
// RFD2 -> ruffle_render conversion & shared WgpuPacketRenderer<T>
// ---------------------------------------------------------------------------

struct LocalBitmapSource<'a> {
    local_to_global: &'a [u32],
    bitmaps: &'a HashMap<u32, (BitmapHandle, u32, u32)>,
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
    bitmaps: &HashMap<u32, (BitmapHandle, u32, u32)>,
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
                join,
                miter_limit,
                is_closed,
                style,
                ops,
            } => {
                let swf_fill = convert_fill_style(style, &mut local_bitmaps);
                let cap_style = match *cap {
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
                    .with_start_cap(cap_style)
                    .with_end_cap(cap_style)
                    .with_join_style(join_style)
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
                style: &owned_fills[style_idx],
                commands,
                winding_rule,
            },
            PathMeta::Stroke {
                style_idx,
                is_closed,
                commands,
            } => DrawPath::Stroke {
                style: &owned_lines[style_idx],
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
    backend.register_shape(distilled, &source)
}

fn build_command_list(
    cmds: &[Rfd2Command],
    shapes: &HashMap<u32, ShapeHandle>,
    bitmaps: &HashMap<u32, (BitmapHandle, u32, u32)>,
    scale: f32,
) -> CommandList {
    let mut out = CommandList::new();
    let scale_mat = Matrix::scale(scale, scale);

    for cmd in cmds {
        match cmd {
            Rfd2Command::RenderShape {
                shape_id,
                transform,
            } => {
                if let Some(handle) = shapes.get(shape_id) {
                    let mut t = transform.clone();
                    t.matrix = scale_mat * t.matrix;
                    out.commands.push(Command::RenderShape {
                        shape: handle.clone(),
                        transform: t,
                    });
                }
            }
            Rfd2Command::RenderBitmap {
                bitmap_id,
                transform,
                smoothing,
                region,
            } => {
                if let Some((handle, bw, bh)) = bitmaps.get(bitmap_id) {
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
                        pixel_snapping: PixelSnapping::Never,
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
                let inner = build_command_list(commands, shapes, bitmaps, scale);
                out.commands
                    .push(Command::Blend(inner, RenderBlendMode::Builtin(*mode)));
            }
            Rfd2Command::RenderAlphaMask { maskee, mask } => {
                let maskee_commands = build_command_list(maskee, shapes, bitmaps, scale);
                let mask_commands = build_command_list(mask, shapes, bitmaps, scale);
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
pub struct WgpuPacketRenderer<T: RenderTarget> {
    backend: WgpuRenderBackend<T>,
    shapes: HashMap<u32, ShapeHandle>,
    bitmaps: HashMap<u32, (BitmapHandle, u32, u32)>,
    output_size: (u32, u32),
    scale: u32,
    quality: StageQuality,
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
        Ok(Self {
            backend,
            shapes: HashMap::new(),
            bitmaps: HashMap::new(),
            output_size,
            scale: scale.clamp(1, 4),
            quality,
        })
    }

    pub fn set_quality_and_scale(&mut self, quality: StageQuality, scale: u32) {
        let scale = scale.clamp(1, 4);
        if self.quality != quality {
            self.quality = quality;
            self.backend.set_quality(quality);
        }
        self.scale = scale;
    }

    pub fn output_size(&self) -> (u32, u32) {
        self.output_size
    }

    pub fn backend(&self) -> &WgpuRenderBackend<T> {
        &self.backend
    }

    /// Drops all cached GPU shapes and bitmaps (invoked on `retro_unserialize` / `retro_reset`
    /// so resources from a discarded timeline are never leaked in VRAM).
    pub fn clear_resources(&mut self) {
        self.shapes.clear();
        self.bitmaps.clear();
    }

    /// Evicts freed resources, uploads dirty bitmaps/shapes, resizes target if needed,
    /// and submits the full vector+bitmap frame to the GPU via `WgpuRenderBackend`.
    pub fn render_rfd2(
        &mut self,
        frame: &Rfd2Frame,
        virtual_cursor: Option<(f32, f32)>,
    ) -> (u32, u32) {
        for id in &frame.freed_shapes {
            self.shapes.remove(id);
        }
        for id in &frame.freed_bitmaps {
            self.bitmaps.remove(id);
        }

        for bmp in &frame.dirty_bitmaps {
            if bmp.width == 0 || bmp.height == 0 {
                continue;
            }
            // Reuse existing GPU texture allocation via `update_texture` when dimensions match
            // to eliminate VRAM churn on animated `cacheAsBitmap` / `BitmapData` updates.
            if let Some((existing, ew, eh)) = self.bitmaps.get(&bmp.id)
                && *ew == bmp.width
                && *eh == bmp.height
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
            }
        }

        for shape in &frame.dirty_shapes {
            let handle = register_rfd2_shape(&mut self.backend, shape, &self.bitmaps);
            self.shapes.insert(shape.id, handle);
        }

        let out_w = frame.width.max(1).saturating_mul(self.scale).min(4096);
        let out_h = frame.height.max(1).saturating_mul(self.scale).min(4096);
        if self.output_size != (out_w, out_h) {
            self.output_size = (out_w, out_h);
            self.backend.set_viewport_dimensions(ViewportDimensions {
                width: out_w,
                height: out_h,
                scale_factor: f64::from(self.scale),
            });
        }

        let mut cmd_list = build_command_list(
            &frame.commands,
            &self.shapes,
            &self.bitmaps,
            self.scale as f32,
        );
        if let Some((cx, cy)) = virtual_cursor {
            append_virtual_cursor_commands(&mut cmd_list, cx, cy, self.scale as f32);
        }

        self.backend
            .submit_frame(frame.clear_color, cmd_list, Vec::new());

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
pub struct LibretroGlTarget {
    gl: glow::Context,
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
            self.gl.delete_framebuffer(self.read_fbo);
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
            let dst_fbo = std::num::NonZeroU32::new(dst_fbo_id).map(glow::NativeFramebuffer);
            let w = self.width as i32;
            let h = self.height as i32;
            unsafe {
                // Save prior GL bindings & scissor state so wgpu-hal's GLES state cache stays valid.
                let prev_scissor = self.gl.is_enabled(glow::SCISSOR_TEST);
                let prev_read_fbo = std::num::NonZeroU32::new(
                    self.gl.get_parameter_i32(glow::READ_FRAMEBUFFER_BINDING) as u32,
                )
                .map(glow::NativeFramebuffer);
                let prev_draw_fbo = std::num::NonZeroU32::new(
                    self.gl.get_parameter_i32(glow::DRAW_FRAMEBUFFER_BINDING) as u32,
                )
                .map(glow::NativeFramebuffer);

                self.gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(self.read_fbo));
                self.gl.framebuffer_texture_2d(
                    glow::READ_FRAMEBUFFER,
                    glow::COLOR_ATTACHMENT0,
                    glow::TEXTURE_2D,
                    Some(gl_tex),
                    0,
                );
                self.gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, dst_fbo);
                self.gl.disable(glow::SCISSOR_TEST);
                // Flip Y during blit because RetroArch's OpenGL framebuffer is bottom-left origin.
                self.gl.blit_framebuffer(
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

                self.gl.bind_framebuffer(glow::READ_FRAMEBUFFER, prev_read_fbo);
                self.gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, prev_draw_fbo);
                if prev_scissor {
                    self.gl.enable(glow::SCISSOR_TEST);
                }
            }
        }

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
) -> Result<WgpuPacketRenderer<LibretroGlTarget>, String> {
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

    let gl = unsafe { glow::Context::from_loader_function(|name| resolve_gl_proc(get_proc_address, name)) };
    let read_fbo = unsafe { gl.create_framebuffer() }
        .map_err(|e| format!("glGenFramebuffers failed: {e}"))?;

    let out_w = width.max(1).saturating_mul(scale.clamp(1, 4)).min(4096);
    let out_h = height.max(1).saturating_mul(scale.clamp(1, 4)).min(4096);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let texture = LibretroGlTarget::make_texture(&device, out_w, out_h, format);

    let target = LibretroGlTarget {
        gl,
        read_fbo,
        get_current_framebuffer,
        texture,
        width: out_w,
        height: out_h,
        format,
    };
    let descriptors = Arc::new(Descriptors::new(wgpu_instance, adapter, device, queue));
    WgpuPacketRenderer::new(descriptors, target, scale, quality)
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
    OpenGl(Box<WgpuPacketRenderer<LibretroGlTarget>>),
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
}
