//! Unified deterministic Libretro input mapper:
//!
//! - Full physical Keyboard callback queue (`RETRO_ENVIRONMENT_SET_KEYBOARD_CALLBACK`)
//! - Relative Mouse (`RETRO_DEVICE_MOUSE`)
//! - Absolute Pointer / Touchscreen (`RETRO_DEVICE_POINTER`)
//! - 2-Player RetroPad Gamepad (`RETRO_DEVICE_JOYPAD` + `RETRO_DEVICE_ANALOG`)
//!   with customizable Flash keyboard presets, analog virtual mouse cursor, and
//!   split-keyboard Port 1 / Port 2 Netplay bindings.
//!
//! All transient edge-detection state (`InputSnapshot`) is serialized inside every
//! save state so RetroArch Rewind, Run-Ahead, and Rollback Netplay never emit
//! phantom key/button transitions across rollbacks.

use crate::ffi::{
    RETRO_DEVICE_ANALOG, RETRO_DEVICE_ID_ANALOG_X, RETRO_DEVICE_ID_ANALOG_Y,
    RETRO_DEVICE_ID_JOYPAD_A, RETRO_DEVICE_ID_JOYPAD_B, RETRO_DEVICE_ID_JOYPAD_DOWN,
    RETRO_DEVICE_ID_JOYPAD_L, RETRO_DEVICE_ID_JOYPAD_L2, RETRO_DEVICE_ID_JOYPAD_L3,
    RETRO_DEVICE_ID_JOYPAD_LEFT, RETRO_DEVICE_ID_JOYPAD_R, RETRO_DEVICE_ID_JOYPAD_R2,
    RETRO_DEVICE_ID_JOYPAD_R3, RETRO_DEVICE_ID_JOYPAD_RIGHT, RETRO_DEVICE_ID_JOYPAD_SELECT,
    RETRO_DEVICE_ID_JOYPAD_START, RETRO_DEVICE_ID_JOYPAD_UP, RETRO_DEVICE_ID_JOYPAD_X,
    RETRO_DEVICE_ID_JOYPAD_Y, RETRO_DEVICE_ID_MOUSE_LEFT, RETRO_DEVICE_ID_MOUSE_MIDDLE,
    RETRO_DEVICE_ID_MOUSE_RIGHT, RETRO_DEVICE_ID_MOUSE_WHEELDOWN, RETRO_DEVICE_ID_MOUSE_WHEELUP,
    RETRO_DEVICE_ID_MOUSE_X, RETRO_DEVICE_ID_MOUSE_Y, RETRO_DEVICE_ID_POINTER_PRESSED,
    RETRO_DEVICE_ID_POINTER_X, RETRO_DEVICE_ID_POINTER_Y, RETRO_DEVICE_INDEX_ANALOG_LEFT,
    RETRO_DEVICE_INDEX_ANALOG_RIGHT, RETRO_DEVICE_JOYPAD, RETRO_DEVICE_JOYPAD_ARROWS,
    RETRO_DEVICE_JOYPAD_MOUSE_CURSOR, RETRO_DEVICE_JOYPAD_WASD, RETRO_DEVICE_MOUSE,
    RETRO_DEVICE_NONE, RETRO_DEVICE_POINTER, RETROKMOD_ALT, RETROKMOD_CTRL, RETROKMOD_META,
    RETROKMOD_SHIFT, RetroControllerDescription, RetroControllerInfo,
    RetroInputDescriptor, RetroInputStateT,
};
use crate::options::{CoreOptions, P2PadPreset, PadPreset, VirtualCursorMode};
use ruffle_det_vm::format::ReplayInputEvent;
use std::ffi::{c_uint, c_void};
use std::ptr;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct InputSnapshot {
    pub prev_pad: [u16; 2],
    pub prev_mouse_buttons: u8,
    pub prev_pointer_pressed: bool,
    pub virtual_cursor_active: bool,
    pub cursor_x: f32,
    pub cursor_y: f32,
}

impl InputSnapshot {
    pub const BYTE_LEN: usize = 16;

    pub fn to_bytes(self) -> [u8; Self::BYTE_LEN] {
        let mut out = [0u8; Self::BYTE_LEN];
        out[0..2].copy_from_slice(&self.prev_pad[0].to_le_bytes());
        out[2..4].copy_from_slice(&self.prev_pad[1].to_le_bytes());
        out[4] = self.prev_mouse_buttons;
        out[5] = u8::from(self.prev_pointer_pressed);
        out[6] = u8::from(self.virtual_cursor_active);
        out[7] = 0;
        out[8..12].copy_from_slice(&self.cursor_x.to_le_bytes());
        out[12..16].copy_from_slice(&self.cursor_y.to_le_bytes());
        out
    }

    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        if b.len() < Self::BYTE_LEN {
            return None;
        }
        Some(Self {
            prev_pad: [
                u16::from_le_bytes([b[0], b[1]]),
                u16::from_le_bytes([b[2], b[3]]),
            ],
            prev_mouse_buttons: b[4],
            prev_pointer_pressed: b[5] != 0,
            virtual_cursor_active: b[6] != 0,
            cursor_x: f32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            cursor_y: f32::from_le_bytes([b[12], b[13], b[14], b[15]]),
        })
    }
}

/// Controller choices advertised to RetroArch Quick Menu -> Controls.
static PORT_0_CONTROLLERS: &[RetroControllerDescription] = &[
    RetroControllerDescription {
        desc: c"RetroPad + Virtual Mouse (Preset)".as_ptr(),
        id: RETRO_DEVICE_JOYPAD,
    },
    RetroControllerDescription {
        desc: c"RetroPad (Arrows + Space/Z/X/C)".as_ptr(),
        id: RETRO_DEVICE_JOYPAD_ARROWS,
    },
    RetroControllerDescription {
        desc: c"RetroPad (WASD + Space/J/K/E)".as_ptr(),
        id: RETRO_DEVICE_JOYPAD_WASD,
    },
    RetroControllerDescription {
        desc: c"RetroPad (Analog Mouse Only)".as_ptr(),
        id: RETRO_DEVICE_JOYPAD_MOUSE_CURSOR,
    },
    RetroControllerDescription {
        desc: c"None".as_ptr(),
        id: RETRO_DEVICE_NONE,
    },
];

static PORT_1_CONTROLLERS: &[RetroControllerDescription] = &[
    RetroControllerDescription {
        desc: c"RetroPad Player 2 (2P / Netplay)".as_ptr(),
        id: RETRO_DEVICE_JOYPAD,
    },
    RetroControllerDescription {
        desc: c"None".as_ptr(),
        id: RETRO_DEVICE_NONE,
    },
];

pub static CONTROLLER_INFO: &[RetroControllerInfo] = &[
    RetroControllerInfo {
        types: PORT_0_CONTROLLERS.as_ptr(),
        num_types: PORT_0_CONTROLLERS.len() as c_uint,
    },
    RetroControllerInfo {
        types: PORT_1_CONTROLLERS.as_ptr(),
        num_types: PORT_1_CONTROLLERS.len() as c_uint,
    },
    RetroControllerInfo {
        types: ptr::null(),
        num_types: 0,
    },
];

/// Human-readable RetroPad button labels advertised via `SET_INPUT_DESCRIPTORS`.
pub static INPUT_DESCRIPTORS: &[RetroInputDescriptor] = &[
    // Port 0 (Player 1)
    RetroInputDescriptor { port: 0, device: RETRO_DEVICE_JOYPAD, index: 0, id: RETRO_DEVICE_ID_JOYPAD_UP, description: c"Up / W".as_ptr() },
    RetroInputDescriptor { port: 0, device: RETRO_DEVICE_JOYPAD, index: 0, id: RETRO_DEVICE_ID_JOYPAD_DOWN, description: c"Down / S".as_ptr() },
    RetroInputDescriptor { port: 0, device: RETRO_DEVICE_JOYPAD, index: 0, id: RETRO_DEVICE_ID_JOYPAD_LEFT, description: c"Left / A".as_ptr() },
    RetroInputDescriptor { port: 0, device: RETRO_DEVICE_JOYPAD, index: 0, id: RETRO_DEVICE_ID_JOYPAD_RIGHT, description: c"Right / D".as_ptr() },
    RetroInputDescriptor { port: 0, device: RETRO_DEVICE_JOYPAD, index: 0, id: RETRO_DEVICE_ID_JOYPAD_B, description: c"Action 1 (Space / Jump)".as_ptr() },
    RetroInputDescriptor { port: 0, device: RETRO_DEVICE_JOYPAD, index: 0, id: RETRO_DEVICE_ID_JOYPAD_A, description: c"Action 2 (Z / J / Enter)".as_ptr() },
    RetroInputDescriptor { port: 0, device: RETRO_DEVICE_JOYPAD, index: 0, id: RETRO_DEVICE_ID_JOYPAD_Y, description: c"Action 3 (X / K / Shift)".as_ptr() },
    RetroInputDescriptor { port: 0, device: RETRO_DEVICE_JOYPAD, index: 0, id: RETRO_DEVICE_ID_JOYPAD_X, description: c"Action 4 (C / E / Ctrl)".as_ptr() },
    RetroInputDescriptor { port: 0, device: RETRO_DEVICE_JOYPAD, index: 0, id: RETRO_DEVICE_ID_JOYPAD_START, description: c"Enter / Pause (P)".as_ptr() },
    RetroInputDescriptor { port: 0, device: RETRO_DEVICE_JOYPAD, index: 0, id: RETRO_DEVICE_ID_JOYPAD_SELECT, description: c"Escape / Menu".as_ptr() },
    RetroInputDescriptor { port: 0, device: RETRO_DEVICE_JOYPAD, index: 0, id: RETRO_DEVICE_ID_JOYPAD_L, description: c"Shift / Secondary Left".as_ptr() },
    RetroInputDescriptor { port: 0, device: RETRO_DEVICE_JOYPAD, index: 0, id: RETRO_DEVICE_ID_JOYPAD_R, description: c"Ctrl / Secondary Right".as_ptr() },
    RetroInputDescriptor { port: 0, device: RETRO_DEVICE_JOYPAD, index: 0, id: RETRO_DEVICE_ID_JOYPAD_L2, description: c"Virtual Mouse Right-Click".as_ptr() },
    RetroInputDescriptor { port: 0, device: RETRO_DEVICE_JOYPAD, index: 0, id: RETRO_DEVICE_ID_JOYPAD_R2, description: c"Virtual Mouse Left-Click".as_ptr() },
    RetroInputDescriptor { port: 0, device: RETRO_DEVICE_ANALOG, index: RETRO_DEVICE_INDEX_ANALOG_LEFT, id: RETRO_DEVICE_ID_ANALOG_X, description: c"Virtual Mouse X".as_ptr() },
    RetroInputDescriptor { port: 0, device: RETRO_DEVICE_ANALOG, index: RETRO_DEVICE_INDEX_ANALOG_LEFT, id: RETRO_DEVICE_ID_ANALOG_Y, description: c"Virtual Mouse Y".as_ptr() },
    // Port 1 (Player 2 — Local 2P & Rollback Netplay)
    RetroInputDescriptor { port: 1, device: RETRO_DEVICE_JOYPAD, index: 0, id: RETRO_DEVICE_ID_JOYPAD_UP, description: c"P2 Up (W / I / Num8)".as_ptr() },
    RetroInputDescriptor { port: 1, device: RETRO_DEVICE_JOYPAD, index: 0, id: RETRO_DEVICE_ID_JOYPAD_DOWN, description: c"P2 Down (S / K / Num5)".as_ptr() },
    RetroInputDescriptor { port: 1, device: RETRO_DEVICE_JOYPAD, index: 0, id: RETRO_DEVICE_ID_JOYPAD_LEFT, description: c"P2 Left (A / J / Num4)".as_ptr() },
    RetroInputDescriptor { port: 1, device: RETRO_DEVICE_JOYPAD, index: 0, id: RETRO_DEVICE_ID_JOYPAD_RIGHT, description: c"P2 Right (D / L / Num6)".as_ptr() },
    RetroInputDescriptor { port: 1, device: RETRO_DEVICE_JOYPAD, index: 0, id: RETRO_DEVICE_ID_JOYPAD_B, description: c"P2 Action 1 (F / U / Num0)".as_ptr() },
    RetroInputDescriptor { port: 1, device: RETRO_DEVICE_JOYPAD, index: 0, id: RETRO_DEVICE_ID_JOYPAD_A, description: c"P2 Action 2 (G / O / Enter)".as_ptr() },
    RetroInputDescriptor { port: 1, device: RETRO_DEVICE_JOYPAD, index: 0, id: RETRO_DEVICE_ID_JOYPAD_Y, description: c"P2 Action 3 (H / P)".as_ptr() },
    RetroInputDescriptor { port: 1, device: RETRO_DEVICE_JOYPAD, index: 0, id: RETRO_DEVICE_ID_JOYPAD_X, description: c"P2 Action 4 (E)".as_ptr() },
    RetroInputDescriptor { port: 0, device: 0, index: 0, id: 0, description: ptr::null() },
];

pub fn controller_info_ptr() -> *mut c_void {
    CONTROLLER_INFO.as_ptr().cast_mut().cast::<c_void>()
}

pub fn input_descriptors_ptr() -> *mut c_void {
    INPUT_DESCRIPTORS.as_ptr().cast_mut().cast::<c_void>()
}

/// Maps a Libretro `retro_key` code to Web DOM `(code, key, location)` understood by `det-vm`.
pub fn map_retro_key(keycode: u32) -> Option<(&'static str, &'static str, u8)> {
    Some(match keycode {
        8 => ("Backspace", "Backspace", 0),
        9 => ("Tab", "Tab", 0),
        13 => ("Enter", "Enter", 0),
        19 => ("Pause", "Pause", 0),
        27 => ("Escape", "Escape", 0),
        32 => ("Space", " ", 0),
        39 => ("Quote", "'", 0),
        44 => ("Comma", ",", 0),
        45 => ("Minus", "-", 0),
        46 => ("Period", ".", 0),
        47 => ("Slash", "/", 0),
        48 => ("Digit0", "0", 0),
        49 => ("Digit1", "1", 0),
        50 => ("Digit2", "2", 0),
        51 => ("Digit3", "3", 0),
        52 => ("Digit4", "4", 0),
        53 => ("Digit5", "5", 0),
        54 => ("Digit6", "6", 0),
        55 => ("Digit7", "7", 0),
        56 => ("Digit8", "8", 0),
        57 => ("Digit9", "9", 0),
        59 => ("Semicolon", ";", 0),
        61 => ("Equal", "=", 0),
        91 => ("BracketLeft", "[", 0),
        92 => ("Backslash", "\\", 0),
        93 => ("BracketRight", "]", 0),
        96 => ("Backquote", "`", 0),
        97 => ("KeyA", "a", 0),
        98 => ("KeyB", "b", 0),
        99 => ("KeyC", "c", 0),
        100 => ("KeyD", "d", 0),
        101 => ("KeyE", "e", 0),
        102 => ("KeyF", "f", 0),
        103 => ("KeyG", "g", 0),
        104 => ("KeyH", "h", 0),
        105 => ("KeyI", "i", 0),
        106 => ("KeyJ", "j", 0),
        107 => ("KeyK", "k", 0),
        108 => ("KeyL", "l", 0),
        109 => ("KeyM", "m", 0),
        110 => ("KeyN", "n", 0),
        111 => ("KeyO", "o", 0),
        112 => ("KeyP", "p", 0),
        113 => ("KeyQ", "q", 0),
        114 => ("KeyR", "r", 0),
        115 => ("KeyS", "s", 0),
        116 => ("KeyT", "t", 0),
        117 => ("KeyU", "u", 0),
        118 => ("KeyV", "v", 0),
        119 => ("KeyW", "w", 0),
        120 => ("KeyX", "x", 0),
        121 => ("KeyY", "y", 0),
        122 => ("KeyZ", "z", 0),
        127 => ("Delete", "Delete", 0),
        // Numpad
        256 => ("Numpad0", "0", 3),
        257 => ("Numpad1", "1", 3),
        258 => ("Numpad2", "2", 3),
        259 => ("Numpad3", "3", 3),
        260 => ("Numpad4", "4", 3),
        261 => ("Numpad5", "5", 3),
        262 => ("Numpad6", "6", 3),
        263 => ("Numpad7", "7", 3),
        264 => ("Numpad8", "8", 3),
        265 => ("Numpad9", "9", 3),
        266 => ("NumpadDecimal", ".", 3),
        267 => ("NumpadDivide", "/", 3),
        268 => ("NumpadMultiply", "*", 3),
        269 => ("NumpadSubtract", "-", 3),
        270 => ("NumpadAdd", "+", 3),
        271 => ("NumpadEnter", "Enter", 3),
        // Navigation
        273 => ("ArrowUp", "ArrowUp", 0),
        274 => ("ArrowDown", "ArrowDown", 0),
        275 => ("ArrowRight", "ArrowRight", 0),
        276 => ("ArrowLeft", "ArrowLeft", 0),
        277 => ("Insert", "Insert", 0),
        278 => ("Home", "Home", 0),
        279 => ("End", "End", 0),
        280 => ("PageUp", "PageUp", 0),
        281 => ("PageDown", "PageDown", 0),
        // Function keys
        282 => ("F1", "F1", 0),
        283 => ("F2", "F2", 0),
        284 => ("F3", "F3", 0),
        285 => ("F4", "F4", 0),
        286 => ("F5", "F5", 0),
        287 => ("F6", "F6", 0),
        288 => ("F7", "F7", 0),
        289 => ("F8", "F8", 0),
        290 => ("F9", "F9", 0),
        291 => ("F10", "F10", 0),
        292 => ("F11", "F11", 0),
        293 => ("F12", "F12", 0),
        // Modifiers
        300 => ("NumLock", "NumLock", 0),
        301 => ("CapsLock", "CapsLock", 0),
        302 => ("ScrollLock", "ScrollLock", 0),
        303 => ("ShiftRight", "Shift", 2),
        304 => ("ShiftLeft", "Shift", 1),
        305 => ("ControlRight", "Control", 2),
        306 => ("ControlLeft", "Control", 1),
        307 => ("AltRight", "Alt", 2),
        308 => ("AltLeft", "Alt", 1),
        309 => ("MetaRight", "Meta", 2),
        310 => ("MetaLeft", "Meta", 1),
        _ => return None,
    })
}

fn pad1_binding(preset: PadPreset, btn: u32) -> Option<(&'static str, &'static str, u8)> {
    match preset {
        PadPreset::ArrowsSpaceZxc => Some(match btn {
            RETRO_DEVICE_ID_JOYPAD_UP => ("ArrowUp", "ArrowUp", 0),
            RETRO_DEVICE_ID_JOYPAD_DOWN => ("ArrowDown", "ArrowDown", 0),
            RETRO_DEVICE_ID_JOYPAD_LEFT => ("ArrowLeft", "ArrowLeft", 0),
            RETRO_DEVICE_ID_JOYPAD_RIGHT => ("ArrowRight", "ArrowRight", 0),
            RETRO_DEVICE_ID_JOYPAD_B => ("Space", " ", 0),
            RETRO_DEVICE_ID_JOYPAD_A => ("KeyZ", "z", 0),
            RETRO_DEVICE_ID_JOYPAD_Y => ("KeyX", "x", 0),
            RETRO_DEVICE_ID_JOYPAD_X => ("KeyC", "c", 0),
            RETRO_DEVICE_ID_JOYPAD_START => ("Enter", "Enter", 0),
            RETRO_DEVICE_ID_JOYPAD_SELECT => ("Escape", "Escape", 0),
            RETRO_DEVICE_ID_JOYPAD_L => ("ShiftLeft", "Shift", 1),
            RETRO_DEVICE_ID_JOYPAD_R => ("ControlLeft", "Control", 1),
            _ => return None,
        }),
        PadPreset::WasdSpaceJk => Some(match btn {
            RETRO_DEVICE_ID_JOYPAD_UP => ("KeyW", "w", 0),
            RETRO_DEVICE_ID_JOYPAD_DOWN => ("KeyS", "s", 0),
            RETRO_DEVICE_ID_JOYPAD_LEFT => ("KeyA", "a", 0),
            RETRO_DEVICE_ID_JOYPAD_RIGHT => ("KeyD", "d", 0),
            RETRO_DEVICE_ID_JOYPAD_B => ("Space", " ", 0),
            RETRO_DEVICE_ID_JOYPAD_A => ("KeyJ", "j", 0),
            RETRO_DEVICE_ID_JOYPAD_Y => ("KeyK", "k", 0),
            RETRO_DEVICE_ID_JOYPAD_X => ("KeyE", "e", 0),
            RETRO_DEVICE_ID_JOYPAD_START => ("Enter", "Enter", 0),
            RETRO_DEVICE_ID_JOYPAD_SELECT => ("Escape", "Escape", 0),
            RETRO_DEVICE_ID_JOYPAD_L => ("KeyQ", "q", 0),
            RETRO_DEVICE_ID_JOYPAD_R => ("KeyR", "r", 0),
            _ => return None,
        }),
        PadPreset::ArrowsEnterShift => Some(match btn {
            RETRO_DEVICE_ID_JOYPAD_UP => ("ArrowUp", "ArrowUp", 0),
            RETRO_DEVICE_ID_JOYPAD_DOWN => ("ArrowDown", "ArrowDown", 0),
            RETRO_DEVICE_ID_JOYPAD_LEFT => ("ArrowLeft", "ArrowLeft", 0),
            RETRO_DEVICE_ID_JOYPAD_RIGHT => ("ArrowRight", "ArrowRight", 0),
            RETRO_DEVICE_ID_JOYPAD_B => ("Enter", "Enter", 0),
            RETRO_DEVICE_ID_JOYPAD_A => ("ShiftLeft", "Shift", 1),
            RETRO_DEVICE_ID_JOYPAD_Y => ("ControlLeft", "Control", 1),
            RETRO_DEVICE_ID_JOYPAD_X => ("Space", " ", 0),
            RETRO_DEVICE_ID_JOYPAD_START => ("KeyP", "p", 0),
            RETRO_DEVICE_ID_JOYPAD_SELECT => ("Escape", "Escape", 0),
            _ => return None,
        }),
        PadPreset::MouseCursorOnly => None,
    }
}

fn pad2_binding(preset: P2PadPreset, btn: u32) -> Option<(&'static str, &'static str, u8)> {
    match preset {
        P2PadPreset::WasdSpaceJk => Some(match btn {
            RETRO_DEVICE_ID_JOYPAD_UP => ("KeyW", "w", 0),
            RETRO_DEVICE_ID_JOYPAD_DOWN => ("KeyS", "s", 0),
            RETRO_DEVICE_ID_JOYPAD_LEFT => ("KeyA", "a", 0),
            RETRO_DEVICE_ID_JOYPAD_RIGHT => ("KeyD", "d", 0),
            RETRO_DEVICE_ID_JOYPAD_B => ("KeyF", "f", 0),
            RETRO_DEVICE_ID_JOYPAD_A => ("KeyG", "g", 0),
            RETRO_DEVICE_ID_JOYPAD_Y => ("KeyH", "h", 0),
            RETRO_DEVICE_ID_JOYPAD_X => ("KeyE", "e", 0),
            RETRO_DEVICE_ID_JOYPAD_START => ("KeyT", "t", 0),
            _ => return None,
        }),
        P2PadPreset::IjklUop => Some(match btn {
            RETRO_DEVICE_ID_JOYPAD_UP => ("KeyI", "i", 0),
            RETRO_DEVICE_ID_JOYPAD_DOWN => ("KeyK", "k", 0),
            RETRO_DEVICE_ID_JOYPAD_LEFT => ("KeyJ", "j", 0),
            RETRO_DEVICE_ID_JOYPAD_RIGHT => ("KeyL", "l", 0),
            RETRO_DEVICE_ID_JOYPAD_B => ("KeyU", "u", 0),
            RETRO_DEVICE_ID_JOYPAD_A => ("KeyO", "o", 0),
            RETRO_DEVICE_ID_JOYPAD_Y => ("KeyP", "p", 0),
            RETRO_DEVICE_ID_JOYPAD_X => ("KeyM", "m", 0),
            _ => return None,
        }),
        P2PadPreset::NumpadEnter => Some(match btn {
            RETRO_DEVICE_ID_JOYPAD_UP => ("Numpad8", "8", 3),
            RETRO_DEVICE_ID_JOYPAD_DOWN => ("Numpad5", "5", 3),
            RETRO_DEVICE_ID_JOYPAD_LEFT => ("Numpad4", "4", 3),
            RETRO_DEVICE_ID_JOYPAD_RIGHT => ("Numpad6", "6", 3),
            RETRO_DEVICE_ID_JOYPAD_B => ("Numpad0", "0", 3),
            RETRO_DEVICE_ID_JOYPAD_A => ("NumpadEnter", "Enter", 3),
            RETRO_DEVICE_ID_JOYPAD_Y => ("NumpadAdd", "+", 3),
            RETRO_DEVICE_ID_JOYPAD_X => ("NumpadDecimal", ".", 3),
            _ => return None,
        }),
    }
}

pub struct InputManager {
    state: InputSnapshot,
    port_devices: [c_uint; 2],
    queued_keyboard: Vec<ReplayInputEvent>,
    prev_ptr_raw: (i16, i16),
}

impl InputManager {
    pub fn new(stage_width: u32, stage_height: u32) -> Self {
        Self {
            state: InputSnapshot {
                cursor_x: (stage_width as f32) * 0.5,
                cursor_y: (stage_height as f32) * 0.5,
                ..Default::default()
            },
            port_devices: [RETRO_DEVICE_JOYPAD, RETRO_DEVICE_JOYPAD],
            queued_keyboard: Vec::new(),
            prev_ptr_raw: (0, 0),
        }
    }

    pub fn snapshot(&self) -> InputSnapshot {
        self.state
    }

    pub fn restore_snapshot(&mut self, snap: InputSnapshot) {
        self.state = snap;
        self.queued_keyboard.clear();
    }

    pub fn reset(&mut self, stage_width: u32, stage_height: u32) {
        self.state = InputSnapshot {
            cursor_x: (stage_width as f32) * 0.5,
            cursor_y: (stage_height as f32) * 0.5,
            ..Default::default()
        };
        self.queued_keyboard.clear();
        self.prev_ptr_raw = (0, 0);
    }

    pub fn set_controller_port_device(&mut self, port: c_uint, device: c_uint) {
        if let Some(slot) = self.port_devices.get_mut(port as usize) {
            *slot = device;
        }
    }

    /// Enqueues a physical keyboard event from `RETRO_ENVIRONMENT_SET_KEYBOARD_CALLBACK`.
    pub fn push_keyboard_event(
        &mut self,
        down: bool,
        keycode: c_uint,
        character: u32,
        key_modifiers: u16,
    ) {
        if let Some((code, key, location)) = map_retro_key(keycode) {
            if down {
                self.queued_keyboard.push(ReplayInputEvent::KeyDown {
                    code: code.to_string(),
                    key: key.to_string(),
                    location,
                });
            } else {
                self.queued_keyboard.push(ReplayInputEvent::KeyUp {
                    code: code.to_string(),
                    key: key.to_string(),
                    location,
                });
            }
        }
        if !down {
            return;
        }
        let ctrl = (key_modifiers & (RETROKMOD_CTRL | RETROKMOD_META)) != 0;
        let shift = (key_modifiers & RETROKMOD_SHIFT) != 0;
        let alt = (key_modifiers & RETROKMOD_ALT) != 0;

        let text_control: Option<u8> = match keycode {
            8 => Some(if ctrl { 21 } else { 20 }), // Backspace / BackspaceWord
            13 | 271 => Some(22),                  // Enter / NumpadEnter
            127 => Some(if ctrl { 24 } else { 23 }), // Delete / DeleteWord
            276 => Some(match (shift, ctrl) {
                (false, false) => 0,  // MoveLeft
                (false, true) => 1,   // MoveLeftWord
                (true, false) => 8,   // SelectLeft
                (true, true) => 9,    // SelectLeftWord
            }),
            275 => Some(match (shift, ctrl) {
                (false, false) => 4,  // MoveRight
                (false, true) => 5,   // MoveRightWord
                (true, false) => 12,  // SelectRight
                (true, true) => 13,   // SelectRightWord
            }),
            278 => Some(match (shift, ctrl) {
                (false, false) => 2,  // MoveLeftLine (Home)
                (false, true) => 3,   // MoveLeftDocument (Ctrl+Home)
                (true, false) => 10,  // SelectLeftLine (Shift+Home)
                (true, true) => 11,   // SelectLeftDocument (Ctrl+Shift+Home)
            }),
            279 => Some(match (shift, ctrl) {
                (false, false) => 6,  // MoveRightLine (End)
                (false, true) => 7,   // MoveRightDocument (Ctrl+End)
                (true, false) => 14,  // SelectRightLine (Shift+End)
                (true, true) => 15,   // SelectRightDocument (Ctrl+Shift+End)
            }),
            97 if ctrl && !alt => Some(16),  // Ctrl+A -> SelectAll
            99 if ctrl && !alt => Some(17),  // Ctrl+C -> Copy
            118 if ctrl && !alt => Some(18), // Ctrl+V -> Paste
            120 if ctrl && !alt => Some(19), // Ctrl+X -> Cut
            _ => None,
        };

        if let Some(code) = text_control {
            self.queued_keyboard.push(ReplayInputEvent::TextControl { code });
            return;
        }

        if !ctrl
            && !alt
            && character >= 0x20
            && character != 0x7f
            && char::from_u32(character).is_some()
        {
            self.queued_keyboard.push(ReplayInputEvent::TextInput {
                codepoint: character,
            });
        }
    }

    /// Returns `(x, y)` in logical stage coordinates if the virtual mouse cursor should be drawn.
    pub fn virtual_cursor_pos(&self, mode: VirtualCursorMode) -> Option<(f32, f32)> {
        match mode {
            VirtualCursorMode::Off => None,
            VirtualCursorMode::Always => Some((self.state.cursor_x, self.state.cursor_y)),
            VirtualCursorMode::Auto => self
                .state
                .virtual_cursor_active
                .then_some((self.state.cursor_x, self.state.cursor_y)),
        }
    }

    /// Polls all Libretro input devices for the current frame and emits a deterministic
    /// batch of [`ReplayInputEvent`]s ready for `WasmVmHost::step_frame`.
    pub unsafe fn poll_frame(
        &mut self,
        input_state: RetroInputStateT,
        options: &CoreOptions,
        stage_width: u32,
        stage_height: u32,
    ) -> Vec<ReplayInputEvent> {
        let mut events = std::mem::take(&mut self.queued_keyboard);
        let Some(poll) = input_state else {
            return events;
        };

        let w_max = (stage_width.saturating_sub(1)) as f32;
        let h_max = (stage_height.saturating_sub(1)) as f32;
        let mut cursor_moved = false;

        // 1. Absolute Pointer / Touchscreen / Desktop Hover (Port 0)
        // RetroArch's `RETRO_DEVICE_POINTER` reports live absolute viewport coordinates on
        // desktop even while hovering (`PRESSED == 0`), and simultaneously emits relative
        // `RETRO_DEVICE_MOUSE` deltas. Track absolute pointer whenever pressed OR when its
        // coordinates change to a non-zero viewport position (ignoring `(0, 0)` on unpressed
        // frames / touchscreen lift so releasing a finger never snaps the cursor to center).
        let ptr_pressed = unsafe { poll(0, RETRO_DEVICE_POINTER, 0, RETRO_DEVICE_ID_POINTER_PRESSED) } != 0;
        let ptr_x_raw = unsafe { poll(0, RETRO_DEVICE_POINTER, 0, RETRO_DEVICE_ID_POINTER_X) };
        let ptr_y_raw = unsafe { poll(0, RETRO_DEVICE_POINTER, 0, RETRO_DEVICE_ID_POINTER_Y) };
        let ptr_nonzero = ptr_x_raw != 0 || ptr_y_raw != 0;
        let ptr_changed = (ptr_x_raw, ptr_y_raw) != self.prev_ptr_raw;
        let use_pointer = ptr_pressed || (ptr_nonzero && ptr_changed);
        if ptr_pressed || ptr_nonzero {
            self.prev_ptr_raw = (ptr_x_raw, ptr_y_raw);
        }
        if use_pointer {
            let nx = ((f32::from(ptr_x_raw) + 32767.0) / 65534.0).clamp(0.0, 1.0);
            let ny = ((f32::from(ptr_y_raw) + 32767.0) / 65534.0).clamp(0.0, 1.0);
            let new_x = (nx * w_max).clamp(0.0, w_max);
            let new_y = (ny * h_max).clamp(0.0, h_max);
            if (new_x - self.state.cursor_x).abs() > 0.01 || (new_y - self.state.cursor_y).abs() > 0.01 {
                self.state.cursor_x = new_x;
                self.state.cursor_y = new_y;
                cursor_moved = true;
            }
            self.state.virtual_cursor_active = false;
        }

        // 2. Relative Mouse (Port 0)
        // Skip relative mouse deltas on frames already positioned by `RETRO_DEVICE_POINTER`
        // so desktop hover & click-dragging never double-apply movement.
        let mdx = unsafe { poll(0, RETRO_DEVICE_MOUSE, 0, RETRO_DEVICE_ID_MOUSE_X) };
        let mdy = unsafe { poll(0, RETRO_DEVICE_MOUSE, 0, RETRO_DEVICE_ID_MOUSE_Y) };
        if !use_pointer && (mdx != 0 || mdy != 0) {
            self.state.cursor_x = (self.state.cursor_x + f32::from(mdx)).clamp(0.0, w_max);
            self.state.cursor_y = (self.state.cursor_y + f32::from(mdy)).clamp(0.0, h_max);
            cursor_moved = true;
            self.state.virtual_cursor_active = true;
        }
        let wheel_up = unsafe { poll(0, RETRO_DEVICE_MOUSE, 0, RETRO_DEVICE_ID_MOUSE_WHEELUP) } != 0;
        let wheel_down = unsafe { poll(0, RETRO_DEVICE_MOUSE, 0, RETRO_DEVICE_ID_MOUSE_WHEELDOWN) } != 0;
        if wheel_up {
            events.push(ReplayInputEvent::MouseWheel { delta_lines: 3.0 });
        }
        if wheel_down {
            events.push(ReplayInputEvent::MouseWheel { delta_lines: -3.0 });
        }

        // 3. Port 0 RetroPad Analog Virtual Mouse
        let p0_dev = self.port_devices[0];
        if p0_dev != RETRO_DEVICE_NONE {
            let ax_l = unsafe { poll(0, RETRO_DEVICE_ANALOG, RETRO_DEVICE_INDEX_ANALOG_LEFT, RETRO_DEVICE_ID_ANALOG_X) };
            let ay_l = unsafe { poll(0, RETRO_DEVICE_ANALOG, RETRO_DEVICE_INDEX_ANALOG_LEFT, RETRO_DEVICE_ID_ANALOG_Y) };
            let ax_r = unsafe { poll(0, RETRO_DEVICE_ANALOG, RETRO_DEVICE_INDEX_ANALOG_RIGHT, RETRO_DEVICE_ID_ANALOG_X) };
            let ay_r = unsafe { poll(0, RETRO_DEVICE_ANALOG, RETRO_DEVICE_INDEX_ANALOG_RIGHT, RETRO_DEVICE_ID_ANALOG_Y) };
            // Pick the more deflected stick as a coherent (X, Y) pair so left-stick X
            // never combines with right-stick Y.
            let l_mag2 = i64::from(ax_l) * i64::from(ax_l) + i64::from(ay_l) * i64::from(ay_l);
            let r_mag2 = i64::from(ax_r) * i64::from(ax_r) + i64::from(ay_r) * i64::from(ay_r);
            let (raw_x, raw_y) = if l_mag2 >= r_mag2 {
                (ax_l, ay_l)
            } else {
                (ax_r, ay_r)
            };
            let fx = (f32::from(raw_x) / 32767.0).clamp(-1.0, 1.0);
            let fy = (f32::from(raw_y) / 32767.0).clamp(-1.0, 1.0);
            let dz = options.analog_deadzone;
            let apply_dz = |v: f32| -> f32 {
                let a = v.abs();
                if a <= dz {
                    0.0
                } else {
                    v.signum() * ((a - dz) / (1.0 - dz).max(0.05))
                }
            };
            let dx = apply_dz(fx) * options.analog_mouse_speed;
            let dy = apply_dz(fy) * options.analog_mouse_speed;
            if dx.abs() > 0.01 || dy.abs() > 0.01 {
                self.state.cursor_x = (self.state.cursor_x + dx).clamp(0.0, w_max);
                self.state.cursor_y = (self.state.cursor_y + dy).clamp(0.0, h_max);
                cursor_moved = true;
                self.state.virtual_cursor_active = true;
            }
        }

        if cursor_moved {
            events.push(ReplayInputEvent::MouseMove {
                x: f64::from(self.state.cursor_x),
                y: f64::from(self.state.cursor_y),
            });
        }

        // 4. Unified Mouse + Pointer + Gamepad Trigger Click Buttons
        let mut pad0_mask: u16 = 0;
        if p0_dev != RETRO_DEVICE_NONE {
            for btn in 0..16u32 {
                if unsafe { poll(0, RETRO_DEVICE_JOYPAD, 0, btn) } != 0 {
                    pad0_mask |= 1u16 << btn;
                }
            }
        }

        let mouse_l = unsafe { poll(0, RETRO_DEVICE_MOUSE, 0, RETRO_DEVICE_ID_MOUSE_LEFT) } != 0
            || ptr_pressed
            || (pad0_mask & (1 << RETRO_DEVICE_ID_JOYPAD_R2)) != 0
            || (pad0_mask & (1 << RETRO_DEVICE_ID_JOYPAD_R3)) != 0;
        let mouse_r = unsafe { poll(0, RETRO_DEVICE_MOUSE, 0, RETRO_DEVICE_ID_MOUSE_RIGHT) } != 0
            || (pad0_mask & (1 << RETRO_DEVICE_ID_JOYPAD_L2)) != 0;
        let mouse_m = unsafe { poll(0, RETRO_DEVICE_MOUSE, 0, RETRO_DEVICE_ID_MOUSE_MIDDLE) } != 0
            || (pad0_mask & (1 << RETRO_DEVICE_ID_JOYPAD_L3)) != 0;

        let cur_mouse_buttons =
            u8::from(mouse_l) | (u8::from(mouse_r) << 1) | (u8::from(mouse_m) << 2);
        let prev_mouse = self.state.prev_mouse_buttons;
        for (bit, btn_id) in [(0u8, 0u8), (1u8, 2u8), (2u8, 1u8)] {
            let was = (prev_mouse & (1 << bit)) != 0;
            let now = (cur_mouse_buttons & (1 << bit)) != 0;
            if now && !was {
                events.push(ReplayInputEvent::MouseDown {
                    x: f64::from(self.state.cursor_x),
                    y: f64::from(self.state.cursor_y),
                    button: btn_id,
                });
            } else if !now && was {
                events.push(ReplayInputEvent::MouseUp {
                    x: f64::from(self.state.cursor_x),
                    y: f64::from(self.state.cursor_y),
                    button: btn_id,
                });
            }
        }
        self.state.prev_mouse_buttons = cur_mouse_buttons;
        self.state.prev_pointer_pressed = ptr_pressed;

        // 5. Port 0 RetroPad Digital Buttons -> Flash KeyDown/KeyUp
        let effective_p1_preset = match p0_dev {
            RETRO_DEVICE_JOYPAD_ARROWS => PadPreset::ArrowsSpaceZxc,
            RETRO_DEVICE_JOYPAD_WASD => PadPreset::WasdSpaceJk,
            RETRO_DEVICE_JOYPAD_MOUSE_CURSOR => PadPreset::MouseCursorOnly,
            _ => options.pad_preset,
        };
        let prev0 = self.state.prev_pad[0];
        let diff0 = prev0 ^ pad0_mask;
        if diff0 != 0 {
            for btn in 0..16u32 {
                if (diff0 & (1 << btn)) != 0
                    && let Some((code, key, location)) = pad1_binding(effective_p1_preset, btn)
                {
                    let pressed = (pad0_mask & (1 << btn)) != 0;
                    events.push(if pressed {
                        ReplayInputEvent::KeyDown {
                            code: code.to_string(),
                            key: key.to_string(),
                            location,
                        }
                    } else {
                        ReplayInputEvent::KeyUp {
                            code: code.to_string(),
                            key: key.to_string(),
                            location,
                        }
                    });
                }
            }
        }
        self.state.prev_pad[0] = pad0_mask;

        // 6. Port 1 RetroPad Digital Buttons -> 2P / Netplay Flash KeyDown/KeyUp
        let mut pad1_mask: u16 = 0;
        if self.port_devices[1] != RETRO_DEVICE_NONE {
            for btn in 0..16u32 {
                if unsafe { poll(1, RETRO_DEVICE_JOYPAD, 0, btn) } != 0 {
                    pad1_mask |= 1u16 << btn;
                }
            }
        }
        let prev1 = self.state.prev_pad[1];
        let diff1 = prev1 ^ pad1_mask;
        if diff1 != 0 {
            for btn in 0..16u32 {
                if (diff1 & (1 << btn)) != 0
                    && let Some((code, key, location)) = pad2_binding(options.p2_pad_preset, btn)
                {
                    let pressed = (pad1_mask & (1 << btn)) != 0;
                    events.push(if pressed {
                        ReplayInputEvent::KeyDown {
                            code: code.to_string(),
                            key: key.to_string(),
                            location,
                        }
                    } else {
                        ReplayInputEvent::KeyUp {
                            code: code.to_string(),
                            key: key.to_string(),
                            location,
                        }
                    });
                }
            }
        }
        self.state.prev_pad[1] = pad1_mask;

        events
    }
}
