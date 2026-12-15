//! Complete Libretro C-ABI definitions (`libretro.h` + `libretro_vulkan.h`).
//!
//! Kept self-contained inside `libretro/` with zero external bindgen/clang
//! build dependencies so cross-compilation to Linux, Windows, macOS, and
//! Android works reliably out of the box.

#![allow(dead_code, non_camel_case_types)]

use std::ffi::{c_char, c_int, c_uint, c_void};

pub const RETRO_API_VERSION: c_uint = 1;

// Pixel formats
pub const RETRO_PIXEL_FORMAT_0RGB1555: c_uint = 0;
pub const RETRO_PIXEL_FORMAT_XRGB8888: c_uint = 1;
pub const RETRO_PIXEL_FORMAT_RGB565: c_uint = 2;

// Regions
pub const RETRO_REGION_NTSC: c_uint = 0;

// Memory types
pub const RETRO_MEMORY_SAVE_RAM: c_uint = 0;
pub const RETRO_MEMORY_RTC: c_uint = 1;
pub const RETRO_MEMORY_SYSTEM_RAM: c_uint = 2;
pub const RETRO_MEMORY_VIDEO_RAM: c_uint = 3;

// Devices
pub const RETRO_DEVICE_MASK: c_uint = 0xff;
pub const RETRO_DEVICE_NONE: c_uint = 0;
pub const RETRO_DEVICE_JOYPAD: c_uint = 1;
pub const RETRO_DEVICE_MOUSE: c_uint = 2;
pub const RETRO_DEVICE_KEYBOARD: c_uint = 3;
pub const RETRO_DEVICE_LIGHTGUN: c_uint = 4;
pub const RETRO_DEVICE_ANALOG: c_uint = 5;
pub const RETRO_DEVICE_POINTER: c_uint = 6;

pub const fn retro_device_subclass(base: c_uint, id: c_uint) -> c_uint {
    ((id + 1) << 8) | base
}

// Custom controller subclass IDs advertised via SET_CONTROLLER_INFO
pub const RETRO_DEVICE_JOYPAD_ARROWS: c_uint = retro_device_subclass(RETRO_DEVICE_JOYPAD, 0);
pub const RETRO_DEVICE_JOYPAD_WASD: c_uint = retro_device_subclass(RETRO_DEVICE_JOYPAD, 1);
pub const RETRO_DEVICE_JOYPAD_MOUSE_CURSOR: c_uint = retro_device_subclass(RETRO_DEVICE_JOYPAD, 2);

// Joypad button IDs
pub const RETRO_DEVICE_ID_JOYPAD_B: c_uint = 0;
pub const RETRO_DEVICE_ID_JOYPAD_Y: c_uint = 1;
pub const RETRO_DEVICE_ID_JOYPAD_SELECT: c_uint = 2;
pub const RETRO_DEVICE_ID_JOYPAD_START: c_uint = 3;
pub const RETRO_DEVICE_ID_JOYPAD_UP: c_uint = 4;
pub const RETRO_DEVICE_ID_JOYPAD_DOWN: c_uint = 5;
pub const RETRO_DEVICE_ID_JOYPAD_LEFT: c_uint = 6;
pub const RETRO_DEVICE_ID_JOYPAD_RIGHT: c_uint = 7;
pub const RETRO_DEVICE_ID_JOYPAD_A: c_uint = 8;
pub const RETRO_DEVICE_ID_JOYPAD_X: c_uint = 9;
pub const RETRO_DEVICE_ID_JOYPAD_L: c_uint = 10;
pub const RETRO_DEVICE_ID_JOYPAD_R: c_uint = 11;
pub const RETRO_DEVICE_ID_JOYPAD_L2: c_uint = 12;
pub const RETRO_DEVICE_ID_JOYPAD_R2: c_uint = 13;
pub const RETRO_DEVICE_ID_JOYPAD_L3: c_uint = 14;
pub const RETRO_DEVICE_ID_JOYPAD_R3: c_uint = 15;

// Analog indices & axis IDs
pub const RETRO_DEVICE_INDEX_ANALOG_LEFT: c_uint = 0;
pub const RETRO_DEVICE_INDEX_ANALOG_RIGHT: c_uint = 1;
pub const RETRO_DEVICE_ID_ANALOG_X: c_uint = 0;
pub const RETRO_DEVICE_ID_ANALOG_Y: c_uint = 1;

// Mouse IDs
pub const RETRO_DEVICE_ID_MOUSE_X: c_uint = 0;
pub const RETRO_DEVICE_ID_MOUSE_Y: c_uint = 1;
pub const RETRO_DEVICE_ID_MOUSE_LEFT: c_uint = 2;
pub const RETRO_DEVICE_ID_MOUSE_RIGHT: c_uint = 3;
pub const RETRO_DEVICE_ID_MOUSE_WHEELUP: c_uint = 4;
pub const RETRO_DEVICE_ID_MOUSE_WHEELDOWN: c_uint = 5;
pub const RETRO_DEVICE_ID_MOUSE_MIDDLE: c_uint = 6;

// Pointer (absolute mouse / touchscreen) IDs
pub const RETRO_DEVICE_ID_POINTER_X: c_uint = 0;
pub const RETRO_DEVICE_ID_POINTER_Y: c_uint = 1;
pub const RETRO_DEVICE_ID_POINTER_PRESSED: c_uint = 2;
pub const RETRO_DEVICE_ID_POINTER_COUNT: c_uint = 3;

// Keyboard modifier bitmask
pub const RETROKMOD_SHIFT: u16 = 0x01;
pub const RETROKMOD_CTRL: u16 = 0x02;
pub const RETROKMOD_ALT: u16 = 0x04;
pub const RETROKMOD_META: u16 = 0x08;
pub const RETROKMOD_NUMLOCK: u16 = 0x10;
pub const RETROKMOD_CAPSLOCK: u16 = 0x20;
pub const RETROKMOD_SCROLLOCK: u16 = 0x40;

// Environment commands
pub const RETRO_ENVIRONMENT_EXPERIMENTAL: c_uint = 0x10000;
pub const RETRO_ENVIRONMENT_GET_SYSTEM_DIRECTORY: c_uint = 9;
pub const RETRO_ENVIRONMENT_SET_PIXEL_FORMAT: c_uint = 10;
pub const RETRO_ENVIRONMENT_SET_INPUT_DESCRIPTORS: c_uint = 11;
pub const RETRO_ENVIRONMENT_SET_KEYBOARD_CALLBACK: c_uint = 12;
pub const RETRO_ENVIRONMENT_SET_HW_RENDER: c_uint = 14;
pub const RETRO_ENVIRONMENT_GET_VARIABLE: c_uint = 15;
pub const RETRO_ENVIRONMENT_SET_VARIABLES: c_uint = 16;
pub const RETRO_ENVIRONMENT_GET_VARIABLE_UPDATE: c_uint = 17;
pub const RETRO_ENVIRONMENT_GET_LOG_INTERFACE: c_uint = 27;
pub const RETRO_ENVIRONMENT_GET_SAVE_DIRECTORY: c_uint = 31;
pub const RETRO_ENVIRONMENT_SET_SYSTEM_AV_INFO: c_uint = 32;
pub const RETRO_ENVIRONMENT_SET_CONTROLLER_INFO: c_uint = 35;
pub const RETRO_ENVIRONMENT_SET_GEOMETRY: c_uint = 37;
pub const RETRO_ENVIRONMENT_GET_HW_RENDER_INTERFACE: c_uint = 41;
pub const RETRO_ENVIRONMENT_SET_HW_RENDER_CONTEXT_NEGOTIATION_INTERFACE: c_uint = 43;
pub const RETRO_ENVIRONMENT_SET_SERIALIZATION_QUIRKS: c_uint = 44;
pub const RETRO_ENVIRONMENT_GET_AUDIO_VIDEO_ENABLE: c_uint = 47 | RETRO_ENVIRONMENT_EXPERIMENTAL;
pub const RETRO_ENVIRONMENT_GET_CORE_OPTIONS_VERSION: c_uint = 52;
pub const RETRO_ENVIRONMENT_SET_CORE_OPTIONS_V2: c_uint = 67;

// Audio/video enable flags (used by Run-Ahead & fast-forward)
pub const RETRO_AV_ENABLE_VIDEO: c_int = 1 << 0;
pub const RETRO_AV_ENABLE_AUDIO: c_int = 1 << 1;
pub const RETRO_AV_ENABLE_FAST_SAVESTATES: c_int = 1 << 2;
pub const RETRO_AV_ENABLE_HARD_DISABLE_AUDIO: c_int = 1 << 3;

// Serialization quirks
pub const RETRO_SERIALIZATION_QUIRK_INCOMPLETE: u64 = 1 << 0;
pub const RETRO_SERIALIZATION_QUIRK_MUST_INITIALIZE: u64 = 1 << 1;
pub const RETRO_SERIALIZATION_QUIRK_CORE_VARIABLE_SIZE: u64 = 1 << 2;
pub const RETRO_SERIALIZATION_QUIRK_FRONT_VARIABLE_SIZE: u64 = 1 << 3;
pub const RETRO_SERIALIZATION_QUIRK_SINGLE_SESSION: u64 = 1 << 4;
pub const RETRO_SERIALIZATION_QUIRK_ENDIAN_DEPENDENT: u64 = 1 << 5;
pub const RETRO_SERIALIZATION_QUIRK_PLATFORM_DEPENDENT: u64 = 1 << 6;

// Hardware rendering context types
pub const RETRO_HW_CONTEXT_NONE: c_uint = 0;
pub const RETRO_HW_CONTEXT_OPENGL: c_uint = 1;
pub const RETRO_HW_CONTEXT_OPENGLES2: c_uint = 2;
pub const RETRO_HW_CONTEXT_OPENGL_CORE: c_uint = 3;
pub const RETRO_HW_CONTEXT_OPENGLES3: c_uint = 4;
pub const RETRO_HW_CONTEXT_OPENGLES_VERSION: c_uint = 5;
pub const RETRO_HW_CONTEXT_VULKAN: c_uint = 6;

pub const RETRO_HW_FRAME_BUFFER_VALID: *const c_void = (-1isize) as *const c_void;

// Hardware render interface types
pub const RETRO_HW_RENDER_INTERFACE_VULKAN: c_uint = 0;
pub const RETRO_HW_RENDER_INTERFACE_VULKAN_VERSION: c_uint = 5;

pub const RETRO_HW_RENDER_CONTEXT_NEGOTIATION_INTERFACE_VULKAN: c_uint = 0;
pub const RETRO_HW_RENDER_CONTEXT_NEGOTIATION_INTERFACE_VULKAN_VERSION: c_uint = 2;

// Log levels
pub const RETRO_LOG_DEBUG: c_uint = 0;
pub const RETRO_LOG_INFO: c_uint = 1;
pub const RETRO_LOG_WARN: c_uint = 2;
pub const RETRO_LOG_ERROR: c_uint = 3;

// Callback typedefs
pub type RetroEnvironmentT = Option<unsafe extern "C" fn(cmd: c_uint, data: *mut c_void) -> bool>;
pub type RetroVideoRefreshT =
    Option<unsafe extern "C" fn(data: *const c_void, width: c_uint, height: c_uint, pitch: usize)>;
pub type RetroAudioSampleT = Option<unsafe extern "C" fn(left: i16, right: i16)>;
pub type RetroAudioSampleBatchT =
    Option<unsafe extern "C" fn(data: *const i16, frames: usize) -> usize>;
pub type RetroInputPollT = Option<unsafe extern "C" fn()>;
pub type RetroInputStateT =
    Option<unsafe extern "C" fn(port: c_uint, device: c_uint, index: c_uint, id: c_uint) -> i16>;
pub type RetroKeyboardEventT = Option<
    unsafe extern "C" fn(down: bool, keycode: c_uint, character: u32, key_modifiers: u16),
>;
pub type RetroProcAddressT = Option<unsafe extern "C" fn()>;
pub type RetroHwGetProcAddressT =
    Option<unsafe extern "C" fn(sym: *const c_char) -> RetroProcAddressT>;
pub type RetroHwContextResetT = Option<unsafe extern "C" fn()>;
pub type RetroHwGetCurrentFramebufferT = Option<unsafe extern "C" fn() -> usize>;

#[repr(C)]
pub struct RetroSystemInfo {
    pub library_name: *const c_char,
    pub library_version: *const c_char,
    pub valid_extensions: *const c_char,
    pub need_fullpath: bool,
    pub block_extract: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RetroGameGeometry {
    pub base_width: c_uint,
    pub base_height: c_uint,
    pub max_width: c_uint,
    pub max_height: c_uint,
    pub aspect_ratio: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RetroSystemTiming {
    pub fps: f64,
    pub sample_rate: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RetroSystemAvInfo {
    pub geometry: RetroGameGeometry,
    pub timing: RetroSystemTiming,
}

#[repr(C)]
pub struct RetroGameInfo {
    pub path: *const c_char,
    pub data: *const c_void,
    pub size: usize,
    pub meta: *const c_char,
}

#[repr(C)]
pub struct RetroVariable {
    pub key: *const c_char,
    pub value: *const c_char,
}

#[repr(C)]
pub struct RetroKeyboardCallback {
    pub callback: RetroKeyboardEventT,
}

#[repr(C)]
pub struct RetroInputDescriptor {
    pub port: c_uint,
    pub device: c_uint,
    pub index: c_uint,
    pub id: c_uint,
    pub description: *const c_char,
}

unsafe impl Sync for RetroInputDescriptor {}

#[repr(C)]
pub struct RetroControllerDescription {
    pub desc: *const c_char,
    pub id: c_uint,
}

unsafe impl Sync for RetroControllerDescription {}

#[repr(C)]
pub struct RetroControllerInfo {
    pub types: *const RetroControllerDescription,
    pub num_types: c_uint,
}

unsafe impl Sync for RetroControllerInfo {}

pub const RETRO_NUM_CORE_OPTION_VALUES_MAX: usize = 128;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RetroCoreOptionValue {
    pub value: *const c_char,
    pub label: *const c_char,
}

unsafe impl Sync for RetroCoreOptionValue {}

#[repr(C)]
pub struct RetroCoreOptionV2Category {
    pub key: *const c_char,
    pub desc: *const c_char,
    pub info: *const c_char,
}

unsafe impl Sync for RetroCoreOptionV2Category {}

#[repr(C)]
pub struct RetroCoreOptionV2Definition {
    pub key: *const c_char,
    pub desc: *const c_char,
    pub desc_categorized: *const c_char,
    pub info: *const c_char,
    pub info_categorized: *const c_char,
    pub category_key: *const c_char,
    pub values: [RetroCoreOptionValue; RETRO_NUM_CORE_OPTION_VALUES_MAX],
    pub default_value: *const c_char,
}

unsafe impl Sync for RetroCoreOptionV2Definition {}

#[repr(C)]
pub struct RetroCoreOptionsV2 {
    pub categories: *const RetroCoreOptionV2Category,
    pub definitions: *const RetroCoreOptionV2Definition,
}

unsafe impl Sync for RetroCoreOptionsV2 {}

#[repr(C)]
pub struct RetroLogCallback {
    pub log: Option<unsafe extern "C" fn(level: c_uint, fmt: *const c_char, ...)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RetroHwRenderCallback {
    pub context_type: c_uint,
    pub context_reset: RetroHwContextResetT,
    pub get_current_framebuffer: RetroHwGetCurrentFramebufferT,
    pub get_proc_address: RetroHwGetProcAddressT,
    pub depth: bool,
    pub stencil: bool,
    pub bottom_left_origin: bool,
    pub version_major: c_uint,
    pub version_minor: c_uint,
    pub cache_context: bool,
    pub context_destroy: RetroHwContextResetT,
    pub debug_context: bool,
}

#[repr(C)]
pub struct RetroVulkanImage {
    pub image_view: ash::vk::ImageView,
    pub image_layout: ash::vk::ImageLayout,
    pub create_info: ash::vk::ImageViewCreateInfo<'static>,
}

#[repr(C)]
pub struct RetroHwRenderInterfaceVulkan {
    pub interface_type: c_uint,
    pub interface_version: c_uint,
    pub handle: *mut c_void,
    pub instance: ash::vk::Instance,
    pub gpu: ash::vk::PhysicalDevice,
    pub device: ash::vk::Device,
    pub get_device_proc_addr: ash::vk::PFN_vkGetDeviceProcAddr,
    pub get_instance_proc_addr: ash::vk::PFN_vkGetInstanceProcAddr,
    pub queue: ash::vk::Queue,
    pub queue_index: c_uint,
    pub set_image: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            image: *const RetroVulkanImage,
            num_semaphores: u32,
            semaphores: *const ash::vk::Semaphore,
            src_queue_family: u32,
        ),
    >,
    pub get_sync_index: Option<unsafe extern "C" fn(handle: *mut c_void) -> u32>,
    pub get_sync_index_mask: Option<unsafe extern "C" fn(handle: *mut c_void) -> u32>,
    pub set_command_buffers: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            num_cmd: u32,
            cmd: *const ash::vk::CommandBuffer,
        ),
    >,
    pub wait_sync_index: Option<unsafe extern "C" fn(handle: *mut c_void)>,
    pub lock_queue: Option<unsafe extern "C" fn(handle: *mut c_void)>,
    pub unlock_queue: Option<unsafe extern "C" fn(handle: *mut c_void)>,
    pub set_signal_semaphore:
        Option<unsafe extern "C" fn(handle: *mut c_void, semaphore: ash::vk::Semaphore)>,
}

pub type RetroVulkanGetApplicationInfoT =
    Option<unsafe extern "C" fn() -> *const ash::vk::ApplicationInfo<'static>>;
pub type RetroVulkanCreateInstanceWrapperT = Option<
    unsafe extern "C" fn(
        opaque: *mut c_void,
        create_info: *const ash::vk::InstanceCreateInfo<'static>,
    ) -> ash::vk::Instance,
>;
pub type RetroVulkanCreateInstanceT = Option<
    unsafe extern "C" fn(
        get_instance_proc_addr: ash::vk::PFN_vkGetInstanceProcAddr,
        app: *const ash::vk::ApplicationInfo<'static>,
        create_instance_wrapper: RetroVulkanCreateInstanceWrapperT,
        opaque: *mut c_void,
    ) -> ash::vk::Instance,
>;

#[repr(C)]
pub struct RetroVulkanContext {
    pub gpu: ash::vk::PhysicalDevice,
    pub device: ash::vk::Device,
    pub queue: ash::vk::Queue,
    pub queue_family_index: u32,
    pub presentation_queue: ash::vk::Queue,
    pub presentation_queue_family_index: u32,
}

pub type RetroVulkanCreateDeviceWrapperT = Option<
    unsafe extern "C" fn(
        gpu: ash::vk::PhysicalDevice,
        opaque: *mut c_void,
        create_info: *const ash::vk::DeviceCreateInfo<'static>,
    ) -> ash::vk::Device,
>;

pub type RetroVulkanCreateDeviceT = Option<
    unsafe extern "C" fn(
        context: *mut RetroVulkanContext,
        instance: ash::vk::Instance,
        gpu: ash::vk::PhysicalDevice,
        surface: ash::vk::SurfaceKHR,
        get_instance_proc_addr: ash::vk::PFN_vkGetInstanceProcAddr,
        required_device_extensions: *const *const c_char,
        num_required_device_extensions: c_uint,
        required_device_layers: *const *const c_char,
        num_required_device_layers: c_uint,
        required_features: *const ash::vk::PhysicalDeviceFeatures,
    ) -> bool,
>;

pub type RetroVulkanCreateDevice2T = Option<
    unsafe extern "C" fn(
        context: *mut RetroVulkanContext,
        instance: ash::vk::Instance,
        gpu: ash::vk::PhysicalDevice,
        surface: ash::vk::SurfaceKHR,
        get_instance_proc_addr: ash::vk::PFN_vkGetInstanceProcAddr,
        create_device_wrapper: RetroVulkanCreateDeviceWrapperT,
        opaque: *mut c_void,
    ) -> bool,
>;

pub type RetroVulkanDestroyDeviceT = Option<unsafe extern "C" fn()>;

#[repr(C)]
pub struct RetroHwRenderContextNegotiationInterfaceVulkan {
    pub interface_type: c_uint,
    pub interface_version: c_uint,
    pub get_application_info: RetroVulkanGetApplicationInfoT,
    pub create_device: RetroVulkanCreateDeviceT,
    pub destroy_device: RetroVulkanDestroyDeviceT,
    pub create_instance: RetroVulkanCreateInstanceT,
    pub create_device2: RetroVulkanCreateDevice2T,
}

unsafe impl Sync for RetroHwRenderContextNegotiationInterfaceVulkan {}
