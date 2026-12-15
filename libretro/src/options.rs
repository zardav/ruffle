//! RetroArch Core Options v2 definitions and live runtime configuration.

use crate::ffi::{
    RETRO_ENVIRONMENT_GET_CORE_OPTIONS_VERSION, RETRO_ENVIRONMENT_GET_VARIABLE,
    RETRO_ENVIRONMENT_SET_CORE_OPTIONS_V2, RETRO_ENVIRONMENT_SET_VARIABLES,
    RETRO_NUM_CORE_OPTION_VALUES_MAX, RetroCoreOptionV2Category, RetroCoreOptionV2Definition,
    RetroCoreOptionValue, RetroCoreOptionsV2, RetroEnvironmentT, RetroVariable,
};
use ruffle_render::quality::StageQuality;
use std::ffi::{CStr, c_char, c_uint, c_void};
use std::ptr;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RendererPreference {
    Auto,
    Vulkan,
    OpenGl,
    Software,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VirtualCursorMode {
    Auto,
    Always,
    Off,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PadPreset {
    ArrowsSpaceZxc,
    WasdSpaceJk,
    ArrowsEnterShift,
    MouseCursorOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum P2PadPreset {
    WasdSpaceJk,
    IjklUop,
    NumpadEnter,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FpsMode {
    SwfNative,
    Fixed(u32),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoreOptions {
    pub renderer: RendererPreference,
    pub internal_scale: u32,
    pub quality: StageQuality,
    pub virtual_cursor: VirtualCursorMode,
    pub pad_preset: PadPreset,
    pub p2_pad_preset: P2PadPreset,
    pub analog_mouse_speed: f32,
    pub analog_deadzone: f32,
    pub fps_mode: FpsMode,
    pub max_timeout_checks: Option<u32>,
    pub compress_savestates: bool,
    pub seed: u64,
}

impl Default for CoreOptions {
    fn default() -> Self {
        Self {
            renderer: RendererPreference::Auto,
            internal_scale: 1,
            quality: StageQuality::High,
            virtual_cursor: VirtualCursorMode::Auto,
            pad_preset: PadPreset::ArrowsSpaceZxc,
            p2_pad_preset: P2PadPreset::WasdSpaceJk,
            analog_mouse_speed: 10.0,
            analog_deadzone: 0.20,
            fps_mode: FpsMode::SwfNative,
            max_timeout_checks: Some(200_000),
            compress_savestates: false,
            seed: 0,
        }
    }
}

const EMPTY_VAL: RetroCoreOptionValue = RetroCoreOptionValue {
    value: ptr::null(),
    label: ptr::null(),
};

const fn make_values<const N: usize>(
    pairs: [(&'static CStr, &'static CStr); N],
) -> [RetroCoreOptionValue; RETRO_NUM_CORE_OPTION_VALUES_MAX] {
    let mut arr = [EMPTY_VAL; RETRO_NUM_CORE_OPTION_VALUES_MAX];
    let mut i = 0;
    while i < N {
        arr[i] = RetroCoreOptionValue {
            value: pairs[i].0.as_ptr(),
            label: pairs[i].1.as_ptr(),
        };
        i += 1;
    }
    arr
}

static CATEGORIES: &[RetroCoreOptionV2Category] = &[
    RetroCoreOptionV2Category {
        key: c"video".as_ptr(),
        desc: c"Video & Rendering".as_ptr(),
        info: c"Hardware GPU backend, internal resolution scaling, vector quality, and cursor overlay.".as_ptr(),
    },
    RetroCoreOptionV2Category {
        key: c"input".as_ptr(),
        desc: c"Input & Gamepad Mapping".as_ptr(),
        info: c"RetroPad-to-Flash keyboard presets, analog virtual mouse cursor, and 2-player netplay bindings.".as_ptr(),
    },
    RetroCoreOptionV2Category {
        key: c"system".as_ptr(),
        desc: c"System & Determinism".as_ptr(),
        info: c"Frame pacing, deterministic PRNG seed, script watchdog budget, and save-state compression.".as_ptr(),
    },
    RetroCoreOptionV2Category {
        key: ptr::null(),
        desc: ptr::null(),
        info: ptr::null(),
    },
];

static DEFINITIONS: &[RetroCoreOptionV2Definition] = &[
    RetroCoreOptionV2Definition {
        key: c"ruffle_renderer".as_ptr(),
        desc: c"Video Renderer (Restart)".as_ptr(),
        desc_categorized: c"Renderer Backend (Restart)".as_ptr(),
        info: c"Selects hardware GPU rendering via wgpu (Vulkan / OpenGL Core) or deterministic CPU SoftCanvas fallback.".as_ptr(),
        info_categorized: c"Selects hardware GPU rendering via wgpu (Vulkan / OpenGL Core) or deterministic CPU SoftCanvas fallback.".as_ptr(),
        category_key: c"video".as_ptr(),
        values: make_values([
            (c"auto", c"Auto (Hardware Vulkan/OpenGL with CPU Fallback)"),
            (c"vulkan", c"Hardware Vulkan (wgpu)"),
            (c"opengl", c"Hardware OpenGL Core / GLES3 (wgpu)"),
            (c"software", c"Software CPU (SoftCanvas)"),
        ]),
        default_value: c"auto".as_ptr(),
    },
    RetroCoreOptionV2Definition {
        key: c"ruffle_internal_scale".as_ptr(),
        desc: c"Internal Resolution Scale".as_ptr(),
        desc_categorized: c"Internal Resolution Scale".as_ptr(),
        info: c"Scales Flash vector rasterization resolution in hardware GPU mode (1x to 4x).".as_ptr(),
        info_categorized: c"Scales Flash vector rasterization resolution in hardware GPU mode (1x to 4x).".as_ptr(),
        category_key: c"video".as_ptr(),
        values: make_values([
            (c"1x", c"1x (Native Stage)"),
            (c"2x", c"2x (Crisp Vector)"),
            (c"3x", c"3x (High-DPI Vector)"),
            (c"4x", c"4x (Ultra 4K Vector)"),
        ]),
        default_value: c"1x".as_ptr(),
    },
    RetroCoreOptionV2Definition {
        key: c"ruffle_quality".as_ptr(),
        desc: c"Vector Anti-Aliasing Quality".as_ptr(),
        desc_categorized: c"Vector Quality".as_ptr(),
        info: c"Stage quality preset passed to the hardware vector renderer (MSAA / smoothing).".as_ptr(),
        info_categorized: c"Stage quality preset passed to the hardware vector renderer (MSAA / smoothing).".as_ptr(),
        category_key: c"video".as_ptr(),
        values: make_values([
            (c"high", c"High (4x MSAA)"),
            (c"medium", c"Medium (2x MSAA)"),
            (c"low", c"Low (No MSAA)"),
            (c"best", c"Best (High Quality)"),
        ]),
        default_value: c"high".as_ptr(),
    },
    RetroCoreOptionV2Definition {
        key: c"ruffle_virtual_cursor".as_ptr(),
        desc: c"Virtual Mouse Cursor Overlay".as_ptr(),
        desc_categorized: c"Virtual Mouse Cursor".as_ptr(),
        info: c"Draws an on-screen pointer cursor when controlling mouse-driven Flash games with a gamepad.".as_ptr(),
        info_categorized: c"Draws an on-screen pointer cursor when controlling mouse-driven Flash games with a gamepad.".as_ptr(),
        category_key: c"video".as_ptr(),
        values: make_values([
            (c"auto", c"Auto (Show on Gamepad Analog Input)"),
            (c"always", c"Always Visible"),
            (c"off", c"Off"),
        ]),
        default_value: c"auto".as_ptr(),
    },
    RetroCoreOptionV2Definition {
        key: c"ruffle_pad_preset".as_ptr(),
        desc: c"Port 1 RetroPad Preset".as_ptr(),
        desc_categorized: c"Port 1 RetroPad Preset".as_ptr(),
        info: c"Maps Port 1 RetroPad buttons to standard Flash keyboard controls.".as_ptr(),
        info_categorized: c"Maps Port 1 RetroPad buttons to standard Flash keyboard controls.".as_ptr(),
        category_key: c"input".as_ptr(),
        values: make_values([
            (c"arrows_space_zxc", c"Arrows + Space / Z / X / C (Classic Flash)"),
            (c"wasd_space_jk", c"WASD + Space / J / K / E"),
            (c"arrows_enter_shift", c"Arrows + Enter / Shift / Ctrl"),
            (c"mouse_cursor_only", c"Analog Virtual Mouse Only"),
        ]),
        default_value: c"arrows_space_zxc".as_ptr(),
    },
    RetroCoreOptionV2Definition {
        key: c"ruffle_p2_pad_preset".as_ptr(),
        desc: c"Port 2 RetroPad Preset (2P / Netplay)".as_ptr(),
        desc_categorized: c"Port 2 RetroPad Preset".as_ptr(),
        info: c"Maps Port 2 RetroPad buttons to second-player Flash keyboard keys for local 2P & RetroArch Netplay.".as_ptr(),
        info_categorized: c"Maps Port 2 RetroPad buttons to second-player Flash keyboard keys for local 2P & RetroArch Netplay.".as_ptr(),
        category_key: c"input".as_ptr(),
        values: make_values([
            (c"wasd_space_jk", c"WASD + F / G / H / E (Standard 2P Flash)"),
            (c"ijkl_uop", c"IJKL + U / O / P"),
            (c"numpad_enter", c"Numpad 8456 + Numpad0 / Enter"),
        ]),
        default_value: c"wasd_space_jk".as_ptr(),
    },
    RetroCoreOptionV2Definition {
        key: c"ruffle_analog_mouse_speed".as_ptr(),
        desc: c"Analog Virtual Mouse Speed".as_ptr(),
        desc_categorized: c"Analog Cursor Speed".as_ptr(),
        info: c"Maximum cursor speed in logical stage pixels per frame when moving the analog stick.".as_ptr(),
        info_categorized: c"Maximum cursor speed in logical stage pixels per frame when moving the analog stick.".as_ptr(),
        category_key: c"input".as_ptr(),
        values: make_values([
            (c"4", c"4 px/frame (Precision)"),
            (c"8", c"8 px/frame (Slow)"),
            (c"10", c"10 px/frame (Balanced)"),
            (c"14", c"14 px/frame (Fast)"),
            (c"20", c"20 px/frame (Very Fast)"),
        ]),
        default_value: c"10".as_ptr(),
    },
    RetroCoreOptionV2Definition {
        key: c"ruffle_analog_deadzone".as_ptr(),
        desc: c"Analog Stick Deadzone".as_ptr(),
        desc_categorized: c"Analog Deadzone".as_ptr(),
        info: c"Percentage of analog stick deflection ignored to prevent drift.".as_ptr(),
        info_categorized: c"Percentage of analog stick deflection ignored to prevent drift.".as_ptr(),
        category_key: c"input".as_ptr(),
        values: make_values([
            (c"15", c"15%"),
            (c"20", c"20%"),
            (c"25", c"25%"),
            (c"30", c"30%"),
        ]),
        default_value: c"20".as_ptr(),
    },
    RetroCoreOptionV2Definition {
        key: c"ruffle_fps_mode".as_ptr(),
        desc: c"Frame Rate Mode (Restart)".as_ptr(),
        desc_categorized: c"Frame Rate Mode (Restart)".as_ptr(),
        info: c"Run at the SWF's native deterministic framerate or force a fixed framerate.".as_ptr(),
        info_categorized: c"Run at the SWF's native deterministic framerate or force a fixed framerate.".as_ptr(),
        category_key: c"system".as_ptr(),
        values: make_values([
            (c"swf", c"SWF Native FPS"),
            (c"60", c"Fixed 60 FPS"),
            (c"30", c"Fixed 30 FPS"),
            (c"24", c"Fixed 24 FPS"),
        ]),
        default_value: c"swf".as_ptr(),
    },
    RetroCoreOptionV2Definition {
        key: c"ruffle_max_timeout_checks".as_ptr(),
        desc: c"Script Watchdog Budget".as_ptr(),
        desc_categorized: c"Script Watchdog Budget".as_ptr(),
        info: c"Deterministic per-frame ActionScript op-check budget to guard against infinite loops.".as_ptr(),
        info_categorized: c"Deterministic per-frame ActionScript op-check budget to guard against infinite loops.".as_ptr(),
        category_key: c"system".as_ptr(),
        values: make_values([
            (c"200000", c"200,000 checks (Default)"),
            (c"500000", c"500,000 checks (Heavy Games)"),
            (c"1000000", c"1,000,000 checks (Extreme)"),
            (c"0", c"Unlimited"),
        ]),
        default_value: c"200000".as_ptr(),
    },
    RetroCoreOptionV2Definition {
        key: c"ruffle_savestate_compression".as_ptr(),
        desc: c"Save State Delta Encoding".as_ptr(),
        desc_categorized: c"Save State Encoding".as_ptr(),
        info: c"Raw 4 KB dirty-page deltas are sub-millisecond for Rewind & Netplay; gzip shrinks disk size.".as_ptr(),
        info_categorized: c"Raw 4 KB dirty-page deltas are sub-millisecond for Rewind & Netplay; gzip shrinks disk size.".as_ptr(),
        category_key: c"system".as_ptr(),
        values: make_values([
            (c"raw", c"Raw 4 KB Page Delta (Fastest Rewind / Netplay)"),
            (c"gzip", c"Gzip Compressed Page Delta (Smaller Files)"),
        ]),
        default_value: c"raw".as_ptr(),
    },
    RetroCoreOptionV2Definition {
        key: c"ruffle_seed".as_ptr(),
        desc: c"Deterministic PRNG Seed".as_ptr(),
        desc_categorized: c"PRNG Seed".as_ptr(),
        info: c"Initial deterministic PRNG seed used when launching SWF content (requires reload).".as_ptr(),
        info_categorized: c"Initial deterministic PRNG seed used when launching SWF content (requires reload).".as_ptr(),
        category_key: c"system".as_ptr(),
        values: make_values([
            (c"0", c"0 (Default Deterministic Seed)"),
            (c"1", c"1"),
            (c"42", c"42"),
            (c"1337", c"1337"),
            (c"2026", c"2026"),
        ]),
        default_value: c"0".as_ptr(),
    },
    RetroCoreOptionV2Definition {
        key: ptr::null(),
        desc: ptr::null(),
        desc_categorized: ptr::null(),
        info: ptr::null(),
        info_categorized: ptr::null(),
        category_key: ptr::null(),
        values: [EMPTY_VAL; RETRO_NUM_CORE_OPTION_VALUES_MAX],
        default_value: ptr::null(),
    },
];

static OPTIONS_V2: RetroCoreOptionsV2 = RetroCoreOptionsV2 {
    categories: CATEGORIES.as_ptr(),
    definitions: DEFINITIONS.as_ptr(),
};

// Fallback v1 variables for legacy frontends that do not support Core Options v2
static LEGACY_VARIABLES: &[RetroVariable] = &[
    RetroVariable {
        key: c"ruffle_renderer".as_ptr(),
        value: c"Video Renderer; auto|vulkan|opengl|software".as_ptr(),
    },
    RetroVariable {
        key: c"ruffle_internal_scale".as_ptr(),
        value: c"Internal Resolution Scale; 1x|2x|3x|4x".as_ptr(),
    },
    RetroVariable {
        key: c"ruffle_quality".as_ptr(),
        value: c"Vector Quality; high|medium|low|best".as_ptr(),
    },
    RetroVariable {
        key: c"ruffle_virtual_cursor".as_ptr(),
        value: c"Virtual Mouse Cursor; auto|always|off".as_ptr(),
    },
    RetroVariable {
        key: c"ruffle_pad_preset".as_ptr(),
        value: c"Port 1 RetroPad Preset; arrows_space_zxc|wasd_space_jk|arrows_enter_shift|mouse_cursor_only".as_ptr(),
    },
    RetroVariable {
        key: c"ruffle_p2_pad_preset".as_ptr(),
        value: c"Port 2 RetroPad Preset; wasd_space_jk|ijkl_uop|numpad_enter".as_ptr(),
    },
    RetroVariable {
        key: c"ruffle_analog_mouse_speed".as_ptr(),
        value: c"Analog Mouse Speed; 10|4|8|14|20".as_ptr(),
    },
    RetroVariable {
        key: c"ruffle_analog_deadzone".as_ptr(),
        value: c"Analog Deadzone; 20|15|25|30".as_ptr(),
    },
    RetroVariable {
        key: c"ruffle_fps_mode".as_ptr(),
        value: c"Frame Rate Mode; swf|60|30|24".as_ptr(),
    },
    RetroVariable {
        key: c"ruffle_max_timeout_checks".as_ptr(),
        value: c"Script Watchdog Budget; 200000|500000|1000000|0".as_ptr(),
    },
    RetroVariable {
        key: c"ruffle_savestate_compression".as_ptr(),
        value: c"Save State Encoding; raw|gzip".as_ptr(),
    },
    RetroVariable {
        key: c"ruffle_seed".as_ptr(),
        value: c"Deterministic PRNG Seed; 0|1|42|1337|2026".as_ptr(),
    },
    RetroVariable {
        key: ptr::null(),
        value: ptr::null(),
    },
];

unsafe impl Sync for RetroVariable {}

/// Registers Core Options v2 (or v1 fallback) with the Libretro frontend.
pub unsafe fn register_core_options(env: RetroEnvironmentT) {
    let Some(cb) = env else { return };
    let mut version: c_uint = 0;
    let has_v2 = unsafe {
        cb(
            RETRO_ENVIRONMENT_GET_CORE_OPTIONS_VERSION,
            (&raw mut version).cast::<c_void>(),
        )
    } && version >= 2;

    if has_v2 {
        let _ = unsafe {
            cb(
                RETRO_ENVIRONMENT_SET_CORE_OPTIONS_V2,
                (&raw const OPTIONS_V2).cast_mut().cast::<c_void>(),
            )
        };
    } else {
        let _ = unsafe {
            cb(
                RETRO_ENVIRONMENT_SET_VARIABLES,
                LEGACY_VARIABLES.as_ptr().cast_mut().cast::<c_void>(),
            )
        };
    }
}

unsafe fn get_var<'a>(env: RetroEnvironmentT, key: &'static CStr) -> Option<&'a str> {
    let cb = env?;
    let mut var = RetroVariable {
        key: key.as_ptr(),
        value: ptr::null(),
    };
    let ok = unsafe { cb(RETRO_ENVIRONMENT_GET_VARIABLE, (&raw mut var).cast::<c_void>()) };
    if !ok || var.value.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(var.value as *const c_char) }.to_str().ok()
}

/// Reads current option values from the Libretro frontend.
pub unsafe fn read_core_options(env: RetroEnvironmentT) -> CoreOptions {
    let mut opts = CoreOptions::default();

    if let Some(v) = unsafe { get_var(env, c"ruffle_renderer") } {
        opts.renderer = match v {
            "vulkan" => RendererPreference::Vulkan,
            "opengl" => RendererPreference::OpenGl,
            "software" => RendererPreference::Software,
            _ => RendererPreference::Auto,
        };
    }

    if let Some(v) = unsafe { get_var(env, c"ruffle_internal_scale") } {
        opts.internal_scale = match v {
            "2x" => 2,
            "3x" => 3,
            "4x" => 4,
            _ => 1,
        };
    }

    if let Some(v) = unsafe { get_var(env, c"ruffle_quality") } {
        opts.quality = match v {
            "low" => StageQuality::Low,
            "medium" => StageQuality::Medium,
            "best" => StageQuality::Best,
            _ => StageQuality::High,
        };
    }

    if let Some(v) = unsafe { get_var(env, c"ruffle_virtual_cursor") } {
        opts.virtual_cursor = match v {
            "always" => VirtualCursorMode::Always,
            "off" => VirtualCursorMode::Off,
            _ => VirtualCursorMode::Auto,
        };
    }

    if let Some(v) = unsafe { get_var(env, c"ruffle_pad_preset") } {
        opts.pad_preset = match v {
            "wasd_space_jk" => PadPreset::WasdSpaceJk,
            "arrows_enter_shift" => PadPreset::ArrowsEnterShift,
            "mouse_cursor_only" => PadPreset::MouseCursorOnly,
            _ => PadPreset::ArrowsSpaceZxc,
        };
    }

    if let Some(v) = unsafe { get_var(env, c"ruffle_p2_pad_preset") } {
        opts.p2_pad_preset = match v {
            "ijkl_uop" => P2PadPreset::IjklUop,
            "numpad_enter" => P2PadPreset::NumpadEnter,
            _ => P2PadPreset::WasdSpaceJk,
        };
    }

    if let Some(v) = unsafe { get_var(env, c"ruffle_analog_mouse_speed") }
        && let Ok(parsed) = v.parse::<f32>()
        && parsed.is_finite()
        && parsed > 0.0
    {
        opts.analog_mouse_speed = parsed.clamp(1.0, 64.0);
    }

    if let Some(v) = unsafe { get_var(env, c"ruffle_analog_deadzone") }
        && let Ok(parsed) = v.parse::<f32>()
        && parsed.is_finite()
    {
        opts.analog_deadzone = (parsed / 100.0).clamp(0.0, 0.9);
    }

    if let Some(v) = unsafe { get_var(env, c"ruffle_fps_mode") } {
        opts.fps_mode = match v {
            "60" => FpsMode::Fixed(60),
            "30" => FpsMode::Fixed(30),
            "24" => FpsMode::Fixed(24),
            _ => FpsMode::SwfNative,
        };
    }

    if let Some(v) = unsafe { get_var(env, c"ruffle_max_timeout_checks") }
        && let Ok(parsed) = v.parse::<u32>()
    {
        opts.max_timeout_checks = if parsed == 0 { None } else { Some(parsed) };
    }

    if let Some(v) = unsafe { get_var(env, c"ruffle_savestate_compression") } {
        opts.compress_savestates = v == "gzip";
    }

    if let Some(v) = unsafe { get_var(env, c"ruffle_seed") } {
        let trimmed = v.trim();
        let parsed = if let Some(hex) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
            u64::from_str_radix(hex, 16).ok()
        } else {
            trimmed.parse::<u64>().ok()
        };
        if let Some(seed) = parsed {
            opts.seed = seed;
        }
    }

    opts
}
