//! Versioned binary formats for deterministic replays (`RFRP`), cross-version
//! portable save states (`RFSS`), 4 KB page-delta compression, and xxHash64.

use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use ruffle_core::events::{
    KeyDescriptor, KeyLocation, LogicalKey, MouseButton, MouseWheelDelta, NamedKey, PhysicalKey,
    PlayerEvent, TextControlCode,
};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};

pub const REPLAY_MAGIC: [u8; 4] = *b"RFRP";
pub const REPLAY_FORMAT_VERSION: u16 = 1;

pub const SAVESTATE_MAGIC: [u8; 4] = *b"RFSS";
pub const SAVESTATE_FORMAT_VERSION: u16 = 1;

pub const PAGE_SIZE: usize = 4096;

/// Well-known TLV extension tags for backward- and forward-compatible `RFRP`/`RFSS` trailers.
/// Readers MUST ignore unknown tags and preserve them verbatim on re-encode.
pub const TLV_ASSET_MANIFEST_SHA256: u16 = 0x0001;
pub const TLV_REPLAY_METADATA_JSON: u16 = 0x0002;
pub const TLV_PLAYER_IDS: u16 = 0x0003;
pub const TLV_BASELINE_T0_HASH: u16 = 0x0004;
pub const TLV_SOL_COUNT: u16 = 0x0005;
pub const TLV_TIMEZONE_OFFSET_SECS: u16 = 0x0006;
pub const TLV_PARAMETERS_JSON: u16 = 0x0007;
pub const TLV_SWF_URL: u16 = 0x0008;
pub const TLV_MAX_TIMEOUT_CHECKS: u16 = 0x0009;
pub const TLV_BASE_URL: u16 = 0x000A;

/// Safety bounds against crafted/corrupt payloads (gzip bombs or huge memory allocations).
pub const MAX_DECOMPRESSED_BYTES: u64 = 256 * 1024 * 1024;
pub const MAX_TARGET_MEM_BYTES: usize = 256 * 1024 * 1024;

/// Canonical xxHash64 implementation matching the JS `xxHash64` implementation bit-for-bit.
pub fn xxhash64(data: &[u8], seed: u64) -> u64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const P3: u64 = 0x1656_67B1_9E37_79F9;
    const P4: u64 = 0x85EB_CA77_C2B2_AE63;
    const P5: u64 = 0x27D4_EB2F_1656_67C5;

    #[inline]
    fn round(acc: u64, input: u64) -> u64 {
        acc.wrapping_add(input.wrapping_mul(P2))
            .rotate_left(31)
            .wrapping_mul(P1)
    }

    #[inline]
    fn merge_round(acc: u64, val: u64) -> u64 {
        let v = round(0, val);
        (acc ^ v).wrapping_mul(P1).wrapping_add(P4)
    }

    #[inline]
    fn read_u64_le(slice: &[u8], offset: usize) -> u64 {
        u64::from_le_bytes([
            slice[offset],
            slice[offset + 1],
            slice[offset + 2],
            slice[offset + 3],
            slice[offset + 4],
            slice[offset + 5],
            slice[offset + 6],
            slice[offset + 7],
        ])
    }

    #[inline]
    fn read_u32_le(slice: &[u8], offset: usize) -> u32 {
        u32::from_le_bytes([
            slice[offset],
            slice[offset + 1],
            slice[offset + 2],
            slice[offset + 3],
        ])
    }

    let len = data.len();
    let mut idx = 0usize;
    let mut h: u64 = if len >= 32 {
        let mut v1 = seed.wrapping_add(P1).wrapping_add(P2);
        let mut v2 = seed.wrapping_add(P2);
        let mut v3 = seed;
        let mut v4 = seed.wrapping_sub(P1);

        while idx + 32 <= len {
            v1 = round(v1, read_u64_le(data, idx));
            v2 = round(v2, read_u64_le(data, idx + 8));
            v3 = round(v3, read_u64_le(data, idx + 16));
            v4 = round(v4, read_u64_le(data, idx + 24));
            idx += 32;
        }

        let mut h = v1
            .rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        h = merge_round(h, v1);
        h = merge_round(h, v2);
        h = merge_round(h, v3);
        h = merge_round(h, v4);
        h
    } else {
        seed.wrapping_add(P5)
    };

    h = h.wrapping_add(len as u64);

    while idx + 8 <= len {
        let k1 = round(0, read_u64_le(data, idx));
        h ^= k1;
        h = h.rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
        idx += 8;
    }

    if idx + 4 <= len {
        let v = u64::from(read_u32_le(data, idx));
        h ^= v.wrapping_mul(P1);
        h = h.rotate_left(23).wrapping_mul(P2).wrapping_add(P3);
        idx += 4;
    }

    while idx < len {
        let v = u64::from(data[idx]);
        h ^= v.wrapping_mul(P5);
        h = h.rotate_left(11).wrapping_mul(P1);
        idx += 1;
    }

    h ^= h >> 33;
    h = h.wrapping_mul(P2);
    h ^= h >> 29;
    h = h.wrapping_mul(P3);
    h ^= h >> 32;
    h
}

pub fn format_hex_u64(v: u64) -> String {
    format!("{v:016x}")
}

pub fn format_hex_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Canonical deterministic user input event in logical stage coordinates.
/// Independent of CSS scaling, devicePixelRatio, and OS layout quirks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ReplayInputEvent {
    MouseMove { x: f64, y: f64 },
    MouseDown { x: f64, y: f64, button: u8 },
    MouseUp { x: f64, y: f64, button: u8 },
    MouseLeave,
    MouseWheel { delta_lines: f64 },
    KeyDown { code: String, key: String, location: u8 },
    KeyUp { code: String, key: String, location: u8 },
    TextInput { codepoint: u32 },
    FocusGained,
    FocusLost,
    TextControl { code: u8 },
}

#[inline]
fn canonicalize_f32_coord(v: f64) -> f64 {
    let f = v as f32;
    if f.is_finite() { f64::from(f) } else { 0.0 }
}

impl ReplayInputEvent {
    pub fn to_player_event(&self) -> Option<PlayerEvent> {
        match self {
            Self::MouseMove { x, y } => Some(PlayerEvent::MouseMove {
                x: canonicalize_f32_coord(*x),
                y: canonicalize_f32_coord(*y),
            }),
            Self::MouseDown { x, y, button } => Some(PlayerEvent::MouseDown {
                x: canonicalize_f32_coord(*x),
                y: canonicalize_f32_coord(*y),
                button: map_mouse_button(*button),
                index: None,
            }),
            Self::MouseUp { x, y, button } => Some(PlayerEvent::MouseUp {
                x: canonicalize_f32_coord(*x),
                y: canonicalize_f32_coord(*y),
                button: map_mouse_button(*button),
            }),
            Self::MouseLeave => Some(PlayerEvent::MouseLeave),
            Self::MouseWheel { delta_lines } => Some(PlayerEvent::MouseWheel {
                delta: MouseWheelDelta::Lines(canonicalize_f32_coord(*delta_lines)),
            }),
            Self::KeyDown {
                code,
                key,
                location,
            } => Some(PlayerEvent::KeyDown {
                key: KeyDescriptor {
                    physical_key: map_physical_key(code),
                    logical_key: map_logical_key(key),
                    key_location: map_key_location(*location),
                },
            }),
            Self::KeyUp {
                code,
                key,
                location,
            } => Some(PlayerEvent::KeyUp {
                key: KeyDescriptor {
                    physical_key: map_physical_key(code),
                    logical_key: map_logical_key(key),
                    key_location: map_key_location(*location),
                },
            }),
            Self::TextInput { codepoint } => {
                char::from_u32(*codepoint).map(|c| PlayerEvent::TextInput { codepoint: c })
            }
            Self::FocusGained => Some(PlayerEvent::FocusGained),
            Self::FocusLost => Some(PlayerEvent::FocusLost),
            Self::TextControl { code } => {
                map_text_control_code(*code).map(|c| PlayerEvent::TextControl { code: c })
            }
        }
    }

    fn write_binary(&self, out: &mut Vec<u8>) {
        match self {
            Self::MouseMove { x, y } => {
                out.push(0);
                write_f32_quantized(out, *x);
                write_f32_quantized(out, *y);
            }
            Self::MouseDown { x, y, button } => {
                out.push(1);
                write_f32_quantized(out, *x);
                write_f32_quantized(out, *y);
                out.push(*button);
            }
            Self::MouseUp { x, y, button } => {
                out.push(2);
                write_f32_quantized(out, *x);
                write_f32_quantized(out, *y);
                out.push(*button);
            }
            Self::MouseLeave => out.push(3),
            Self::MouseWheel { delta_lines } => {
                out.push(4);
                write_f32_quantized(out, *delta_lines);
            }
            Self::KeyDown {
                code,
                key,
                location,
            } => {
                out.push(5);
                write_str(out, code);
                write_str(out, key);
                out.push(*location);
            }
            Self::KeyUp {
                code,
                key,
                location,
            } => {
                out.push(6);
                write_str(out, code);
                write_str(out, key);
                out.push(*location);
            }
            Self::TextInput { codepoint } => {
                out.push(7);
                write_varuint(out, u64::from(*codepoint));
            }
            Self::FocusGained => out.push(8),
            Self::FocusLost => out.push(9),
            Self::TextControl { code } => {
                out.push(10);
                out.push(*code);
            }
        }
    }

    fn read_binary(cur: &mut Cursor<'_>) -> Result<Self, String> {
        let kind = cur.read_u8()?;
        match kind {
            0 => Ok(Self::MouseMove {
                x: read_f32_quantized(cur)?,
                y: read_f32_quantized(cur)?,
            }),
            1 => Ok(Self::MouseDown {
                x: read_f32_quantized(cur)?,
                y: read_f32_quantized(cur)?,
                button: cur.read_u8()?,
            }),
            2 => Ok(Self::MouseUp {
                x: read_f32_quantized(cur)?,
                y: read_f32_quantized(cur)?,
                button: cur.read_u8()?,
            }),
            3 => Ok(Self::MouseLeave),
            4 => Ok(Self::MouseWheel {
                delta_lines: read_f32_quantized(cur)?,
            }),
            5 => Ok(Self::KeyDown {
                code: cur.read_str()?,
                key: cur.read_str()?,
                location: cur.read_u8()?,
            }),
            6 => Ok(Self::KeyUp {
                code: cur.read_str()?,
                key: cur.read_str()?,
                location: cur.read_u8()?,
            }),
            7 => Ok(Self::TextInput {
                codepoint: cur.read_varuint_u32()?,
            }),
            8 => Ok(Self::FocusGained),
            9 => Ok(Self::FocusLost),
            10 => Ok(Self::TextControl {
                code: cur.read_u8()?,
            }),
            other => Err(format!("Unknown replay input event kind: {other}")),
        }
    }
}

/// Encodes a single frame's input batch into compact binary bytes (zero JSON).
pub fn encode_input_batch(events: &[ReplayInputEvent]) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + events.len() * 12);
    write_varuint(&mut out, events.len() as u64);
    for ev in events {
        ev.write_binary(&mut out);
    }
    out
}

/// Decodes a compact binary input batch produced by [`encode_input_batch`] or JS `encodeInputBatch`.
pub fn decode_input_batch(bytes: &[u8]) -> Result<Vec<ReplayInputEvent>, String> {
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    let mut cur = Cursor::new(bytes);
    let count = cur.read_varuint_usize()?;
    let mut out = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        out.push(ReplayInputEvent::read_binary(&mut cur)?);
    }
    if cur.remaining() > 0 {
        return Err(format!(
            "Trailing {} byte(s) after input batch payload",
            cur.remaining()
        ));
    }
    Ok(out)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StampedEvent {
    pub frame: u32,
    /// Optional netplay player slot (`0` for single-player / default).
    #[serde(default)]
    pub player_id: u8,
    pub event: ReplayInputEvent,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayCheckpoint {
    pub frame_index: u32,
    pub state_hash: u64,
    pub page_delta_gz: Vec<u8>,
}

/// Versioned, compressed shareable replay envelope (`RFRP` v1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayEnvelope {
    pub format_version: u16,
    pub wasm_build_id: String,
    pub ruffle_commit: String,
    pub swf_sha256: [u8; 32],
    pub seed: u64,
    pub start_epoch_ms: i64,
    pub fixed_fps: f64,
    pub total_frames: u32,
    pub initial_sols: Vec<(String, Vec<u8>)>,
    pub checkpoints: Vec<ReplayCheckpoint>,
    pub events: Vec<StampedEvent>,
    /// Forward-compatible TLV extensions `(tag, value)`. Unknown tags are skipped cleanly
    /// during decode and preserved verbatim across encode/decode round-trips.
    #[serde(default)]
    pub extensions: Vec<(u16, Vec<u8>)>,
}

impl ReplayEnvelope {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        let mut payload = Vec::new();
        write_str(&mut payload, &self.wasm_build_id);
        write_str(&mut payload, &self.ruffle_commit);
        payload.extend_from_slice(&self.swf_sha256);
        payload.extend_from_slice(&self.seed.to_le_bytes());
        payload.extend_from_slice(&self.start_epoch_ms.to_le_bytes());
        payload.extend_from_slice(&self.fixed_fps.to_le_bytes());
        payload.extend_from_slice(&self.total_frames.to_le_bytes());

        write_varuint(&mut payload, self.initial_sols.len() as u64);
        for (name, data) in &self.initial_sols {
            write_str(&mut payload, name);
            write_bytes(&mut payload, data);
        }

        write_varuint(&mut payload, self.checkpoints.len() as u64);
        for cp in &self.checkpoints {
            write_varuint(&mut payload, u64::from(cp.frame_index));
            payload.extend_from_slice(&cp.state_hash.to_le_bytes());
            write_bytes(&mut payload, &cp.page_delta_gz);
        }

        // Stably sort events by frame so delta encoding never corrupts out-of-order timestamps,
        // keeping `TLV_PLAYER_IDS` aligned with the encoded order.
        let mut event_order: Vec<usize> = (0..self.events.len()).collect();
        event_order.sort_by_key(|&i| self.events[i].frame);

        write_varuint(&mut payload, event_order.len() as u64);
        let mut last_frame = 0u32;
        for &idx in &event_order {
            let stamped = &self.events[idx];
            let delta = stamped.frame - last_frame;
            last_frame = stamped.frame;
            write_varuint(&mut payload, u64::from(delta));
            stamped.event.write_binary(&mut payload);
        }

        // Write optional TLV extension trailer only if needed (100% v1 byte-compatible when empty).
        let has_nonzero_player = self.events.iter().any(|e| e.player_id != 0);
        let mut tlvs: Vec<(u16, Vec<u8>)> = self
            .extensions
            .iter()
            .filter(|(tag, _)| *tag != TLV_PLAYER_IDS)
            .cloned()
            .collect();
        if has_nonzero_player {
            let pids: Vec<u8> = event_order.iter().map(|&i| self.events[i].player_id).collect();
            tlvs.push((TLV_PLAYER_IDS, pids));
        }
        if !tlvs.is_empty() {
            write_tlv_trailer(&mut payload, &tlvs);
        }

        let compressed = gzip_compress(&payload)?;
        let mut out = Vec::with_capacity(6 + compressed.len());
        out.extend_from_slice(&REPLAY_MAGIC);
        out.extend_from_slice(&REPLAY_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&compressed);
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 6 {
            return Err("Replay blob too short".into());
        }
        if bytes[0..4] != REPLAY_MAGIC {
            return Err("Invalid replay magic (expected RFRP)".into());
        }
        let format_version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if format_version != REPLAY_FORMAT_VERSION {
            return Err(format!("Unsupported replay format version: {format_version}"));
        }
        let payload = gzip_decompress(&bytes[6..])?;
        let mut cur = Cursor::new(&payload);

        let wasm_build_id = cur.read_str()?;
        let ruffle_commit = cur.read_str()?;
        let swf_sha256 = cur.read_array::<32>()?;
        let seed = cur.read_u64()?;
        let start_epoch_ms = cur.read_i64()?;
        let fixed_fps = cur.read_f64()?;
        if !fixed_fps.is_finite() || fixed_fps < 0.0 {
            return Err(format!("Invalid replay fixed_fps: {fixed_fps}"));
        }
        let total_frames = cur.read_u32()?;

        let sol_count = cur.read_varuint_usize()?;
        let mut initial_sols = Vec::with_capacity(sol_count.min(4096));
        for _ in 0..sol_count {
            let name = cur.read_str()?;
            let data = cur.read_bytes()?;
            initial_sols.push((name, data));
        }

        let cp_count = cur.read_varuint_usize()?;
        let mut checkpoints = Vec::with_capacity(cp_count.min(1024));
        for _ in 0..cp_count {
            let frame_index = cur.read_varuint_u32()?;
            let state_hash = cur.read_u64()?;
            let page_delta_gz = cur.read_bytes()?;
            checkpoints.push(ReplayCheckpoint {
                frame_index,
                state_hash,
                page_delta_gz,
            });
        }

        let ev_count = cur.read_varuint_usize()?;
        let mut events = Vec::with_capacity(ev_count.min(100_000));
        let mut current_frame = 0u32;
        for _ in 0..ev_count {
            let delta = cur.read_varuint_u32()?;
            current_frame = current_frame.saturating_add(delta);
            let event = ReplayInputEvent::read_binary(&mut cur)?;
            events.push(StampedEvent {
                frame: current_frame,
                player_id: 0,
                event,
            });
        }

        let mut extensions = Vec::new();
        if cur.remaining() > 0 {
            let raw_tlvs = read_tlv_trailer(&mut cur)?;
            for (tag, val) in raw_tlvs {
                if tag == TLV_PLAYER_IDS && val.len() == events.len() {
                    for (ev, pid) in events.iter_mut().zip(val) {
                        ev.player_id = pid;
                    }
                } else {
                    validate_utf8_tlv(tag, &val)?;
                    extensions.push((tag, val));
                }
            }
        }

        Ok(Self {
            format_version,
            wasm_build_id,
            ruffle_commit,
            swf_sha256,
            seed,
            start_epoch_ms,
            fixed_fps,
            total_frames,
            initial_sols,
            checkpoints,
            events,
            extensions,
        })
    }

    pub fn get_extension(&self, tag: u16) -> Option<&[u8]> {
        self.extensions
            .iter()
            .find(|(t, _)| *t == tag)
            .map(|(_, v)| v.as_slice())
    }

    pub fn set_extension(&mut self, tag: u16, value: Vec<u8>) {
        if let Some(existing) = self.extensions.iter_mut().find(|(t, _)| *t == tag) {
            existing.1 = value;
        } else {
            self.extensions.push((tag, value));
        }
    }

    pub fn asset_manifest_sha256(&self) -> Option<[u8; 32]> {
        let bytes = self.get_extension(TLV_ASSET_MANIFEST_SHA256)?;
        bytes.try_into().ok()
    }

    pub fn replay_metadata_json(&self) -> Option<&str> {
        let bytes = self.get_extension(TLV_REPLAY_METADATA_JSON)?;
        std::str::from_utf8(bytes).ok()
    }

    pub fn timezone_offset_secs(&self) -> Option<i32> {
        let bytes = self.get_extension(TLV_TIMEZONE_OFFSET_SECS)?;
        let arr: [u8; 4] = bytes.try_into().ok()?;
        Some(i32::from_le_bytes(arr))
    }

    pub fn set_timezone_offset_secs(&mut self, offset_secs: i32) {
        self.set_extension(TLV_TIMEZONE_OFFSET_SECS, offset_secs.to_le_bytes().to_vec());
    }

    pub fn parameters(&self) -> Vec<(String, String)> {
        let Some(bytes) = self.get_extension(TLV_PARAMETERS_JSON) else {
            return Vec::new();
        };
        serde_json::from_slice(bytes).unwrap_or_default()
    }

    pub fn set_parameters(&mut self, params: &[(String, String)]) {
        if let Ok(json) = serde_json::to_vec(params) {
            self.set_extension(TLV_PARAMETERS_JSON, json);
        }
    }

    pub fn swf_url(&self) -> Option<&str> {
        let bytes = self.get_extension(TLV_SWF_URL)?;
        std::str::from_utf8(bytes).ok()
    }

    pub fn set_swf_url(&mut self, url: &str) {
        self.set_extension(TLV_SWF_URL, url.as_bytes().to_vec());
    }

    pub fn base_url(&self) -> Option<&str> {
        let bytes = self.get_extension(TLV_BASE_URL)?;
        std::str::from_utf8(bytes).ok()
    }

    pub fn set_base_url(&mut self, url: &str) {
        self.extensions.retain(|(t, _)| *t != TLV_BASE_URL);
        let trimmed = url.trim();
        if !trimmed.is_empty() {
            self.set_extension(TLV_BASE_URL, trimmed.as_bytes().to_vec());
        }
    }

    pub fn max_timeout_checks(&self) -> Option<u32> {
        let bytes = self.get_extension(TLV_MAX_TIMEOUT_CHECKS)?;
        let arr: [u8; 4] = bytes.try_into().ok()?;
        let val = u32::from_le_bytes(arr);
        if val == 0 { None } else { Some(val) }
    }

    pub fn set_max_timeout_checks(&mut self, max_checks: Option<u32>) {
        self.extensions.retain(|(t, _)| *t != TLV_MAX_TIMEOUT_CHECKS);
        if let Some(v) = max_checks.filter(|&v| v > 0) {
            self.set_extension(TLV_MAX_TIMEOUT_CHECKS, v.to_le_bytes().to_vec());
        }
    }
}

/// Hybrid 3-layer cross-version portable save-state envelope (`RFSS` v1):
/// - Layer 1: Canonical input recipe from frame 0 (`RFRP` bytes) — survives Ruffle upgrades!
/// - Layer 2: Optional `wasm_build_id`-tagged 4 KB page-delta cache — instant <10ms restore!
/// - Layer 3: Captured `.sol` SharedObjects at `frame_index`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SaveStateEnvelope {
    pub format_version: u16,
    pub wasm_build_id: String,
    pub ruffle_commit: String,
    pub swf_sha256: [u8; 32],
    pub frame_index: u32,
    pub seed: u64,
    pub start_epoch_ms: i64,
    pub fixed_fps: f64,
    pub raw_mem_len: u32,
    pub state_hash: u64,
    /// Layer 1: Encoded `ReplayEnvelope` from frame 0..=frame_index.
    pub canonical_recipe: Vec<u8>,
    /// Layer 2: Optional gzip-compressed 4 KB page-delta payload relative to `T0`.
    pub page_delta_gz: Option<Vec<u8>>,
    /// Layer 3: Durable SharedObjects captured at `frame_index`.
    pub sols: Vec<(String, Vec<u8>)>,
    /// Forward-compatible TLV extensions `(tag, value)`.
    #[serde(default)]
    pub extensions: Vec<(u16, Vec<u8>)>,
}

impl SaveStateEnvelope {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        out.extend_from_slice(&SAVESTATE_MAGIC);
        out.extend_from_slice(&SAVESTATE_FORMAT_VERSION.to_le_bytes());

        // Plaintext header so tools/hosts can inspect metadata without decompressing body.
        write_str(&mut out, &self.wasm_build_id);
        write_str(&mut out, &self.ruffle_commit);
        out.extend_from_slice(&self.swf_sha256);
        out.extend_from_slice(&self.frame_index.to_le_bytes());
        out.extend_from_slice(&self.seed.to_le_bytes());
        out.extend_from_slice(&self.start_epoch_ms.to_le_bytes());
        out.extend_from_slice(&self.fixed_fps.to_le_bytes());
        out.extend_from_slice(&self.raw_mem_len.to_le_bytes());
        out.extend_from_slice(&self.state_hash.to_le_bytes());

        // Section flags: bit 0 = has canonical recipe, bit 1 = has page delta, bit 2 = has sols
        let mut flags = 0u8;
        if !self.canonical_recipe.is_empty() {
            flags |= 1 << 0;
        }
        if self.page_delta_gz.is_some() {
            flags |= 1 << 1;
        }
        if !self.sols.is_empty() {
            flags |= 1 << 2;
        }
        out.push(flags);

        if (flags & 1) != 0 {
            write_bytes(&mut out, &self.canonical_recipe);
        }
        if let Some(delta) = &self.page_delta_gz {
            write_bytes(&mut out, delta);
        }
        if (flags & 4) != 0 {
            let mut sol_buf = Vec::new();
            write_varuint(&mut sol_buf, self.sols.len() as u64);
            for (name, data) in &self.sols {
                write_str(&mut sol_buf, name);
                write_bytes(&mut sol_buf, data);
            }
            let sol_gz = gzip_compress(&sol_buf)?;
            write_bytes(&mut out, &sol_gz);
        }
        let mut tlvs = self.extensions.clone();
        if !self.sols.is_empty() && !tlvs.iter().any(|(t, _)| *t == TLV_SOL_COUNT) {
            let count = u32::try_from(self.sols.len())
                .map_err(|_| "SharedObject count exceeds u32 range".to_string())?;
            tlvs.push((TLV_SOL_COUNT, count.to_le_bytes().to_vec()));
        }
        if !tlvs.is_empty() {
            write_tlv_trailer(&mut out, &tlvs);
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 6 {
            return Err("Save state blob too short".into());
        }
        if bytes[0..4] != SAVESTATE_MAGIC {
            return Err("Invalid save state magic (expected RFSS)".into());
        }
        let format_version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if format_version != SAVESTATE_FORMAT_VERSION {
            return Err(format!(
                "Unsupported save state format version: {format_version}"
            ));
        }

        let mut cur = Cursor::new(&bytes[6..]);
        let wasm_build_id = cur.read_str()?;
        let ruffle_commit = cur.read_str()?;
        let swf_sha256 = cur.read_array::<32>()?;
        let frame_index = cur.read_u32()?;
        let seed = cur.read_u64()?;
        let start_epoch_ms = cur.read_i64()?;
        let fixed_fps = cur.read_f64()?;
        if !fixed_fps.is_finite() || fixed_fps < 0.0 {
            return Err(format!("Invalid save state fixed_fps: {fixed_fps}"));
        }
        let raw_mem_len = cur.read_u32()?;
        let state_hash = cur.read_u64()?;
        let flags = cur.read_u8()?;

        let canonical_recipe = if (flags & 1) != 0 {
            cur.read_bytes()?
        } else {
            Vec::new()
        };
        let page_delta_gz = if (flags & 2) != 0 {
            Some(cur.read_bytes()?)
        } else {
            None
        };
        let sols = if (flags & 4) != 0 {
            let sol_gz = cur.read_bytes()?;
            let sol_raw = gzip_decompress(&sol_gz)?;
            let mut scur = Cursor::new(&sol_raw);
            let count = scur.read_varuint_usize()?;
            let mut entries = Vec::with_capacity(count.min(4096));
            for _ in 0..count {
                let name = scur.read_str()?;
                let data = scur.read_bytes()?;
                entries.push((name, data));
            }
            if scur.remaining() != 0 {
                return Err(format!(
                    "Trailing {} garbage byte(s) in SaveStateEnvelope sols_gz payload",
                    scur.remaining()
                ));
            }
            entries
        } else {
            Vec::new()
        };

        let mut extensions = if cur.remaining() > 0 {
            read_tlv_trailer(&mut cur)?
        } else {
            Vec::new()
        };
        for (tag, val) in &extensions {
            validate_utf8_tlv(*tag, val)?;
        }
        // `TLV_SOL_COUNT` is synthesized during `encode()` so pure-JS header inspection can
        // report `sol_count` without decompressing `sols_gz`; strip it here (mirroring
        // `TLV_PLAYER_IDS` in `ReplayEnvelope::decode`) so decode(encode(env)) == env.
        extensions.retain(|(tag, _)| *tag != TLV_SOL_COUNT);

        Ok(Self {
            format_version,
            wasm_build_id,
            ruffle_commit,
            swf_sha256,
            frame_index,
            seed,
            start_epoch_ms,
            fixed_fps,
            raw_mem_len,
            state_hash,
            canonical_recipe,
            page_delta_gz,
            sols,
            extensions,
        })
    }

    pub fn get_extension(&self, tag: u16) -> Option<&[u8]> {
        self.extensions
            .iter()
            .find(|(t, _)| *t == tag)
            .map(|(_, v)| v.as_slice())
    }

    pub fn set_extension(&mut self, tag: u16, value: Vec<u8>) {
        if let Some(existing) = self.extensions.iter_mut().find(|(t, _)| *t == tag) {
            existing.1 = value;
        } else {
            self.extensions.push((tag, value));
        }
    }

    pub fn asset_manifest_sha256(&self) -> Option<[u8; 32]> {
        let bytes = self.get_extension(TLV_ASSET_MANIFEST_SHA256)?;
        bytes.try_into().ok()
    }

    pub fn baseline_t0_hash(&self) -> Option<u64> {
        let bytes = self.get_extension(TLV_BASELINE_T0_HASH)?;
        let arr: [u8; 8] = bytes.try_into().ok()?;
        Some(u64::from_le_bytes(arr))
    }

    pub fn set_baseline_t0_hash(&mut self, hash: u64) {
        self.set_extension(TLV_BASELINE_T0_HASH, hash.to_le_bytes().to_vec());
    }

    pub fn timezone_offset_secs(&self) -> Option<i32> {
        let bytes = self.get_extension(TLV_TIMEZONE_OFFSET_SECS)?;
        let arr: [u8; 4] = bytes.try_into().ok()?;
        Some(i32::from_le_bytes(arr))
    }

    pub fn set_timezone_offset_secs(&mut self, offset_secs: i32) {
        self.set_extension(TLV_TIMEZONE_OFFSET_SECS, offset_secs.to_le_bytes().to_vec());
    }

    pub fn parameters(&self) -> Vec<(String, String)> {
        let Some(bytes) = self.get_extension(TLV_PARAMETERS_JSON) else {
            return Vec::new();
        };
        serde_json::from_slice(bytes).unwrap_or_default()
    }

    pub fn set_parameters(&mut self, params: &[(String, String)]) {
        if let Ok(json) = serde_json::to_vec(params) {
            self.set_extension(TLV_PARAMETERS_JSON, json);
        }
    }

    pub fn swf_url(&self) -> Option<&str> {
        let bytes = self.get_extension(TLV_SWF_URL)?;
        std::str::from_utf8(bytes).ok()
    }

    pub fn set_swf_url(&mut self, url: &str) {
        self.set_extension(TLV_SWF_URL, url.as_bytes().to_vec());
    }

    pub fn base_url(&self) -> Option<&str> {
        let bytes = self.get_extension(TLV_BASE_URL)?;
        std::str::from_utf8(bytes).ok()
    }

    pub fn set_base_url(&mut self, url: &str) {
        self.extensions.retain(|(t, _)| *t != TLV_BASE_URL);
        let trimmed = url.trim();
        if !trimmed.is_empty() {
            self.set_extension(TLV_BASE_URL, trimmed.as_bytes().to_vec());
        }
    }

    pub fn max_timeout_checks(&self) -> Option<u32> {
        let bytes = self.get_extension(TLV_MAX_TIMEOUT_CHECKS)?;
        let arr: [u8; 4] = bytes.try_into().ok()?;
        let val = u32::from_le_bytes(arr);
        if val == 0 { None } else { Some(val) }
    }

    pub fn set_max_timeout_checks(&mut self, max_checks: Option<u32>) {
        self.extensions.retain(|(t, _)| *t != TLV_MAX_TIMEOUT_CHECKS);
        if let Some(v) = max_checks.filter(|&v| v > 0) {
            self.set_extension(TLV_MAX_TIMEOUT_CHECKS, v.to_le_bytes().to_vec());
        }
    }
}

/// 4 KB page-delta codec for linear memory snapshots.
/// Binary wire layout (before gzip):
/// `[raw_mem_len: u32 LE][dirty_page_count: u32 LE]` followed by
/// `dirty_page_count` entries of `[page_index: u32 LE][page_len: u16 LE][page_bytes]`.
pub struct PageDeltaCodec;

impl PageDeltaCodec {
    /// Computes an uncompressed 4 KB page delta between `baseline` and `current`,
    /// then gzip-compresses it. Also returns the number of dirty pages.
    pub fn encode_gz(baseline: &[u8], current: &[u8]) -> Result<(Vec<u8>, u32), String> {
        let (raw, dirty_pages) = Self::encode_raw(baseline, current);
        let gz = gzip_compress(&raw)?;
        Ok((gz, dirty_pages))
    }

    /// Strips trailing all-zero 4 KB pages beyond `baseline.len()` so Rust and JS
    /// `PageDeltaCodec` produce bit-identical `target_len` and `hash_dirty_pages()`
    /// digests even if a WASM instance grew linear memory further in the past.
    pub fn effective_memory_length(baseline: &[u8], current: &[u8]) -> usize {
        if current.len() <= baseline.len() {
            return current.len();
        }
        let mut eff = current.len();
        while eff > baseline.len() {
            let page_start = baseline.len().max(((eff - 1) / PAGE_SIZE) * PAGE_SIZE);
            if current[page_start..eff].iter().any(|&b| b != 0) {
                break;
            }
            eff = page_start;
        }
        eff
    }

    pub fn encode_raw(baseline: &[u8], current: &[u8]) -> (Vec<u8>, u32) {
        let effective_len = Self::effective_memory_length(baseline, current);
        let cur = &current[..effective_len];
        let total_pages = effective_len.div_ceil(PAGE_SIZE);
        let mut dirty_indices = Vec::new();
        for page_idx in 0..total_pages {
            let start = page_idx * PAGE_SIZE;
            let end = (start + PAGE_SIZE).min(effective_len);
            let cur_page = &cur[start..end];
            let base_page = if start < baseline.len() {
                &baseline[start..end.min(baseline.len())]
            } else {
                &[]
            };
            if cur_page != base_page {
                dirty_indices.push(page_idx as u32);
            }
        }

        let mut out = Vec::with_capacity(8 + dirty_indices.len() * (6 + PAGE_SIZE));
        out.extend_from_slice(&(effective_len as u32).to_le_bytes());
        out.extend_from_slice(&(dirty_indices.len() as u32).to_le_bytes());
        for &page_idx in &dirty_indices {
            let start = (page_idx as usize) * PAGE_SIZE;
            let end = (start + PAGE_SIZE).min(effective_len);
            let slice = &cur[start..end];
            out.extend_from_slice(&page_idx.to_le_bytes());
            out.extend_from_slice(&(slice.len() as u16).to_le_bytes());
            out.extend_from_slice(slice);
        }
        (out, dirty_indices.len() as u32)
    }

    /// Reconstructs a full memory buffer by applying a gzip-compressed 4 KB page delta
    /// onto `baseline`.
    pub fn decode_gz(baseline: &[u8], delta_gz: &[u8]) -> Result<Vec<u8>, String> {
        let raw = gzip_decompress(delta_gz)?;
        Self::decode_raw(baseline, &raw)
    }

    pub fn decode_raw(baseline: &[u8], delta_raw: &[u8]) -> Result<Vec<u8>, String> {
        let mut cur = Cursor::new(delta_raw);
        let target_len = cur.read_u32()? as usize;
        if target_len > MAX_TARGET_MEM_BYTES {
            return Err(format!(
                "Page delta target memory length {target_len} exceeds maximum {MAX_TARGET_MEM_BYTES}"
            ));
        }
        let dirty_count = cur.read_u32()? as usize;
        let min_entry_bytes = dirty_count
            .checked_mul(6)
            .ok_or_else(|| "Dirty page count overflow".to_string())?;
        if min_entry_bytes > cur.remaining() {
            return Err(format!(
                "Truncated page delta: {dirty_count} dirty entries require at least {min_entry_bytes} bytes, only {} remain",
                cur.remaining()
            ));
        }

        let mut out = vec![0u8; target_len];
        let copy_len = baseline.len().min(target_len);
        out[..copy_len].copy_from_slice(&baseline[..copy_len]);

        for _ in 0..dirty_count {
            let page_idx = cur.read_u32()? as usize;
            let page_len = cur.read_u16()? as usize;
            if page_len > PAGE_SIZE {
                return Err(format!(
                    "Page delta entry length {page_len} exceeds PAGE_SIZE ({PAGE_SIZE})"
                ));
            }
            let start = page_idx
                .checked_mul(PAGE_SIZE)
                .ok_or_else(|| "Page index overflow".to_string())?;
            let end = start
                .checked_add(page_len)
                .ok_or_else(|| "Page end overflow".to_string())?;
            if end > out.len() {
                return Err(format!(
                    "Page delta out of bounds: {end} > {}",
                    out.len()
                ));
            }
            let page_bytes = cur.read_slice(page_len)?;
            out[start..end].copy_from_slice(page_bytes);
        }
        if cur.remaining() != 0 {
            return Err(format!(
                "Trailing {} garbage byte(s) in PageDelta payload",
                cur.remaining()
            ));
        }
        Ok(out)
    }

    /// Validates a raw page-delta payload without allocating a target memory buffer.
    /// Returns the declared `target_len`.
    pub fn validate_raw(delta_raw: &[u8]) -> Result<usize, String> {
        let mut cur = Cursor::new(delta_raw);
        let target_len = cur.read_u32()? as usize;
        if target_len > MAX_TARGET_MEM_BYTES {
            return Err(format!(
                "Page delta target memory length {target_len} exceeds maximum {MAX_TARGET_MEM_BYTES}"
            ));
        }
        let dirty_count = cur.read_u32()? as usize;
        let min_entry_bytes = dirty_count
            .checked_mul(6)
            .ok_or_else(|| "Dirty page count overflow".to_string())?;
        if min_entry_bytes > cur.remaining() {
            return Err(format!(
                "Truncated page delta: {dirty_count} dirty entries require at least {min_entry_bytes} bytes, only {} remain",
                cur.remaining()
            ));
        }
        for _ in 0..dirty_count {
            let page_idx = cur.read_u32()? as usize;
            let page_len = cur.read_u16()? as usize;
            if page_len > PAGE_SIZE {
                return Err(format!(
                    "Page delta entry length {page_len} exceeds PAGE_SIZE ({PAGE_SIZE})"
                ));
            }
            let start = page_idx
                .checked_mul(PAGE_SIZE)
                .ok_or_else(|| "Page index overflow".to_string())?;
            let end = start
                .checked_add(page_len)
                .ok_or_else(|| "Page end overflow".to_string())?;
            if end > target_len {
                return Err(format!("Page delta out of bounds: {end} > {target_len}"));
            }
            let _ = cur.read_slice(page_len)?;
        }
        if cur.remaining() != 0 {
            return Err(format!(
                "Trailing {} garbage byte(s) in PageDelta payload",
                cur.remaining()
            ));
        }
        Ok(target_len)
    }

    /// Decodes a validated raw page-delta payload directly into `dst` (which must have
    /// length equal to the payload's `target_len`), avoiding a full-heap temporary `Vec<u8>`.
    pub fn decode_raw_into(
        baseline: &[u8],
        delta_raw: &[u8],
        dst: &mut [u8],
    ) -> Result<(), String> {
        let mut cur = Cursor::new(delta_raw);
        let target_len = cur.read_u32()? as usize;
        if target_len > dst.len() {
            return Err(format!(
                "Page delta target length {target_len} exceeds destination length {}",
                dst.len()
            ));
        }
        let dirty_count = cur.read_u32()? as usize;
        let copy_len = baseline.len().min(target_len);
        dst[..copy_len].copy_from_slice(&baseline[..copy_len]);
        if dst.len() > copy_len {
            dst[copy_len..].fill(0);
        }
        for _ in 0..dirty_count {
            let page_idx = cur.read_u32()? as usize;
            let page_len = cur.read_u16()? as usize;
            if page_len > PAGE_SIZE {
                return Err(format!(
                    "Page delta entry length {page_len} exceeds PAGE_SIZE ({PAGE_SIZE})"
                ));
            }
            let start = page_idx
                .checked_mul(PAGE_SIZE)
                .ok_or_else(|| "Page index overflow".to_string())?;
            let end = start
                .checked_add(page_len)
                .ok_or_else(|| "Page end overflow".to_string())?;
            if end > dst.len() {
                return Err(format!("Page delta out of bounds: {end} > {}", dst.len()));
            }
            let page_bytes = cur.read_slice(page_len)?;
            dst[start..end].copy_from_slice(page_bytes);
        }
        if cur.remaining() != 0 {
            return Err(format!(
                "Trailing {} garbage byte(s) in PageDelta payload",
                cur.remaining()
            ));
        }
        Ok(())
    }

    /// Computes a fast xxHash64 digest over only the modified 4 KB pages vs `baseline`
    /// (plus `current.len()`).
    pub fn hash_dirty_pages(baseline: &[u8], current: &[u8]) -> u64 {
        let effective_len = Self::effective_memory_length(baseline, current);
        let cur = &current[..effective_len];
        let total_pages = effective_len.div_ceil(PAGE_SIZE);
        let mut h = xxhash64(&(effective_len as u64).to_le_bytes(), 0x5246_4454);
        for page_idx in 0..total_pages {
            let start = page_idx * PAGE_SIZE;
            let end = (start + PAGE_SIZE).min(effective_len);
            let cur_page = &cur[start..end];
            let base_page = if start < baseline.len() {
                &baseline[start..end.min(baseline.len())]
            } else {
                &[]
            };
            if cur_page != base_page {
                let page_hash = xxhash64(cur_page, page_idx as u64);
                let mut mix = [0u8; 16];
                mix[0..8].copy_from_slice(&h.to_le_bytes());
                mix[8..16].copy_from_slice(&page_hash.to_le_bytes());
                h = xxhash64(&mix, page_idx as u64);
            }
        }
        h
    }
}

pub fn gzip_compress(input: &[u8]) -> Result<Vec<u8>, String> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::fast());
    encoder
        .write_all(input)
        .map_err(|e| format!("gzip write failed: {e}"))?;
    encoder
        .finish()
        .map_err(|e| format!("gzip finish failed: {e}"))
}

pub fn gzip_decompress(input: &[u8]) -> Result<Vec<u8>, String> {
    let decoder = GzDecoder::new(input);
    let mut limited = decoder.take(MAX_DECOMPRESSED_BYTES + 1);
    let mut out = Vec::new();
    limited
        .read_to_end(&mut out)
        .map_err(|e| format!("gzip decompress failed: {e}"))?;
    if (out.len() as u64) > MAX_DECOMPRESSED_BYTES {
        return Err(format!(
            "Decompressed payload exceeds maximum size ({MAX_DECOMPRESSED_BYTES} bytes)"
        ));
    }
    Ok(out)
}

/// Decodes the binary virtual-asset bundle passed across the WASM FFI boundary,
/// using checked arithmetic so crafted `u32::MAX` lengths cannot wrap on 32-bit targets.
pub fn parse_assets_bin(bytes: &[u8]) -> Result<std::collections::BTreeMap<String, Vec<u8>>, String> {
    let mut map = std::collections::BTreeMap::new();
    if bytes.is_empty() {
        return Ok(map);
    }
    let mut pos = 0usize;
    let read_u32 = |p: &mut usize| -> Result<u32, String> {
        let end = p
            .checked_add(4)
            .ok_or_else(|| "Length overflow reading assets bundle u32".to_string())?;
        if end > bytes.len() {
            return Err("Unexpected EOF reading assets bundle u32".into());
        }
        let v = u32::from_le_bytes([bytes[*p], bytes[*p + 1], bytes[*p + 2], bytes[*p + 3]]);
        *p = end;
        Ok(v)
    };
    let count = read_u32(&mut pos)? as usize;
    for _ in 0..count {
        let url_len = read_u32(&mut pos)? as usize;
        let url_end = pos
            .checked_add(url_len)
            .ok_or_else(|| "Length overflow reading asset URL".to_string())?;
        if url_end > bytes.len() {
            return Err("Unexpected EOF reading asset URL".into());
        }
        let url = std::str::from_utf8(&bytes[pos..url_end])
            .map_err(|e| format!("Invalid UTF-8 asset URL: {e}"))?
            .to_string();
        pos = url_end;
        let data_len = read_u32(&mut pos)? as usize;
        let data_end = pos
            .checked_add(data_len)
            .ok_or_else(|| "Length overflow reading asset payload".to_string())?;
        if data_end > bytes.len() {
            return Err("Unexpected EOF reading asset payload".into());
        }
        let data = bytes[pos..data_end].to_vec();
        pos = data_end;
        map.insert(url, data);
    }
    Ok(map)
}

/// Decodes the binary checkpoint list passed across the WASM FFI boundary,
/// using checked arithmetic so crafted `u32::MAX` lengths cannot wrap on 32-bit targets.
pub fn parse_checkpoints_bin(bytes: &[u8]) -> Result<Vec<ReplayCheckpoint>, String> {
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    let mut pos = 0usize;
    let read_u32 = |p: &mut usize| -> Result<u32, String> {
        let end = p
            .checked_add(4)
            .ok_or_else(|| "Length overflow reading checkpoints u32".to_string())?;
        if end > bytes.len() {
            return Err("Unexpected EOF reading checkpoints u32".into());
        }
        let v = u32::from_le_bytes([bytes[*p], bytes[*p + 1], bytes[*p + 2], bytes[*p + 3]]);
        *p = end;
        Ok(v)
    };
    let count = read_u32(&mut pos)? as usize;
    let mut out = Vec::with_capacity(count.min(1024));
    for _ in 0..count {
        let frame_index = read_u32(&mut pos)?;
        let hash_lo = read_u32(&mut pos)?;
        let hash_hi = read_u32(&mut pos)?;
        let state_hash = (u64::from(hash_hi) << 32) | u64::from(hash_lo);
        let delta_len = read_u32(&mut pos)? as usize;
        let delta_end = pos
            .checked_add(delta_len)
            .ok_or_else(|| "Length overflow reading checkpoint page delta".to_string())?;
        if delta_end > bytes.len() {
            return Err("Unexpected EOF reading checkpoint page delta".into());
        }
        let page_delta_gz = bytes[pos..delta_end].to_vec();
        pos = delta_end;
        out.push(ReplayCheckpoint {
            frame_index,
            state_hash,
            page_delta_gz,
        });
    }
    Ok(out)
}

fn write_f32_quantized(out: &mut Vec<u8>, v: f64) {
    let q = v as f32;
    let canonical = if q.is_finite() {
        if q == 0.0 { 0.0 } else { q }
    } else {
        0.0
    };
    out.extend_from_slice(&canonical.to_le_bytes());
}

fn read_f32_quantized(cur: &mut Cursor<'_>) -> Result<f64, String> {
    let bytes = cur.read_array::<4>()?;
    Ok(f64::from(f32::from_le_bytes(bytes)))
}

fn write_varuint(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    write_varuint(out, b.len() as u64);
    out.extend_from_slice(b);
}

fn write_bytes(out: &mut Vec<u8>, b: &[u8]) {
    write_varuint(out, b.len() as u64);
    out.extend_from_slice(b);
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

fn write_tlv_trailer(out: &mut Vec<u8>, tlvs: &[(u16, Vec<u8>)]) {
    write_varuint(out, tlvs.len() as u64);
    for (tag, val) in tlvs {
        out.extend_from_slice(&tag.to_le_bytes());
        write_bytes(out, val);
    }
}

fn read_tlv_trailer(cur: &mut Cursor<'_>) -> Result<Vec<(u16, Vec<u8>)>, String> {
    let count = cur.read_varuint_usize()?;
    let mut out = Vec::with_capacity(count.min(256));
    for _ in 0..count {
        let tag = cur.read_u16()?;
        let val = cur.read_bytes()?;
        out.push((tag, val));
    }
    if cur.remaining() != 0 {
        return Err(format!(
            "Trailing {} garbage byte(s) after TLV trailer",
            cur.remaining()
        ));
    }
    Ok(out)
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        if self.pos >= self.data.len() {
            return Err("Unexpected EOF reading u8".into());
        }
        let b = self.data[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn read_slice(&mut self, len: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| "Length overflow".to_string())?;
        if end > self.data.len() {
            return Err("Unexpected EOF reading slice".into());
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let s = self.read_slice(N)?;
        let mut arr = [0u8; N];
        arr.copy_from_slice(s);
        Ok(arr)
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    fn read_i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.read_array::<8>()?))
    }

    fn read_f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.read_array::<8>()?))
    }

    fn read_varuint(&mut self) -> Result<u64, String> {
        let mut result = 0u64;
        let mut shift = 0u32;
        loop {
            let b = self.read_u8()?;
            if shift == 63 && (b & 0x7F) > 1 {
                return Err("Varuint overflow".into());
            }
            result |= u64::from(b & 0x7F) << shift;
            if (b & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
            if shift >= 64 {
                return Err("Varuint overflow".into());
            }
        }
    }

    fn read_varuint_usize(&mut self) -> Result<usize, String> {
        let v = self.read_varuint()?;
        usize::try_from(v).map_err(|_| format!("Varuint exceeds usize range: {v}"))
    }

    fn read_varuint_u32(&mut self) -> Result<u32, String> {
        let v = self.read_varuint()?;
        u32::try_from(v).map_err(|_| format!("Varuint exceeds u32 range: {v}"))
    }

    fn read_bytes(&mut self) -> Result<Vec<u8>, String> {
        let len = self.read_varuint_usize()?;
        Ok(self.read_slice(len)?.to_vec())
    }

    fn read_str(&mut self) -> Result<String, String> {
        let bytes = self.read_bytes()?;
        String::from_utf8(bytes).map_err(|e| format!("Invalid UTF-8 string: {e}"))
    }
}

fn validate_utf8_tlv(tag: u16, value: &[u8]) -> Result<(), String> {
    match tag {
        TLV_REPLAY_METADATA_JSON | TLV_PARAMETERS_JSON | TLV_SWF_URL | TLV_BASE_URL => {
            std::str::from_utf8(value)
                .map(|_| ())
                .map_err(|_| format!("Invalid UTF-8 in TLV 0x{tag:04x}"))
        }
        _ => Ok(()),
    }
}

pub fn map_text_control_code(code: u8) -> Option<TextControlCode> {
    match code {
        0 => Some(TextControlCode::MoveLeft),
        1 => Some(TextControlCode::MoveLeftWord),
        2 => Some(TextControlCode::MoveLeftLine),
        3 => Some(TextControlCode::MoveLeftDocument),
        4 => Some(TextControlCode::MoveRight),
        5 => Some(TextControlCode::MoveRightWord),
        6 => Some(TextControlCode::MoveRightLine),
        7 => Some(TextControlCode::MoveRightDocument),
        8 => Some(TextControlCode::SelectLeft),
        9 => Some(TextControlCode::SelectLeftWord),
        10 => Some(TextControlCode::SelectLeftLine),
        11 => Some(TextControlCode::SelectLeftDocument),
        12 => Some(TextControlCode::SelectRight),
        13 => Some(TextControlCode::SelectRightWord),
        14 => Some(TextControlCode::SelectRightLine),
        15 => Some(TextControlCode::SelectRightDocument),
        16 => Some(TextControlCode::SelectAll),
        17 => Some(TextControlCode::Copy),
        18 => Some(TextControlCode::Paste),
        19 => Some(TextControlCode::Cut),
        20 => Some(TextControlCode::Backspace),
        21 => Some(TextControlCode::BackspaceWord),
        22 => Some(TextControlCode::Enter),
        23 => Some(TextControlCode::Delete),
        24 => Some(TextControlCode::DeleteWord),
        _ => None,
    }
}

fn map_mouse_button(button: u8) -> MouseButton {
    match button {
        0 => MouseButton::Left,
        1 => MouseButton::Middle,
        2 => MouseButton::Right,
        _ => MouseButton::Unknown,
    }
}

fn map_key_location(location: u8) -> KeyLocation {
    match location {
        1 => KeyLocation::Left,
        2 => KeyLocation::Right,
        3 => KeyLocation::Numpad,
        _ => KeyLocation::Standard,
    }
}

fn map_physical_key(code: &str) -> PhysicalKey {
    match code {
        "Backquote" => PhysicalKey::Backquote,
        "Digit0" => PhysicalKey::Digit0,
        "Digit1" => PhysicalKey::Digit1,
        "Digit2" => PhysicalKey::Digit2,
        "Digit3" => PhysicalKey::Digit3,
        "Digit4" => PhysicalKey::Digit4,
        "Digit5" => PhysicalKey::Digit5,
        "Digit6" => PhysicalKey::Digit6,
        "Digit7" => PhysicalKey::Digit7,
        "Digit8" => PhysicalKey::Digit8,
        "Digit9" => PhysicalKey::Digit9,
        "Minus" => PhysicalKey::Minus,
        "Equal" => PhysicalKey::Equal,
        "KeyA" => PhysicalKey::KeyA,
        "KeyB" => PhysicalKey::KeyB,
        "KeyC" => PhysicalKey::KeyC,
        "KeyD" => PhysicalKey::KeyD,
        "KeyE" => PhysicalKey::KeyE,
        "KeyF" => PhysicalKey::KeyF,
        "KeyG" => PhysicalKey::KeyG,
        "KeyH" => PhysicalKey::KeyH,
        "KeyI" => PhysicalKey::KeyI,
        "KeyJ" => PhysicalKey::KeyJ,
        "KeyK" => PhysicalKey::KeyK,
        "KeyL" => PhysicalKey::KeyL,
        "KeyM" => PhysicalKey::KeyM,
        "KeyN" => PhysicalKey::KeyN,
        "KeyO" => PhysicalKey::KeyO,
        "KeyP" => PhysicalKey::KeyP,
        "KeyQ" => PhysicalKey::KeyQ,
        "KeyR" => PhysicalKey::KeyR,
        "KeyS" => PhysicalKey::KeyS,
        "KeyT" => PhysicalKey::KeyT,
        "KeyU" => PhysicalKey::KeyU,
        "KeyV" => PhysicalKey::KeyV,
        "KeyW" => PhysicalKey::KeyW,
        "KeyX" => PhysicalKey::KeyX,
        "KeyY" => PhysicalKey::KeyY,
        "KeyZ" => PhysicalKey::KeyZ,
        "BracketLeft" => PhysicalKey::BracketLeft,
        "BracketRight" => PhysicalKey::BracketRight,
        "Backslash" => PhysicalKey::Backslash,
        "Semicolon" => PhysicalKey::Semicolon,
        "Quote" => PhysicalKey::Quote,
        "Comma" => PhysicalKey::Comma,
        "Period" => PhysicalKey::Period,
        "Slash" => PhysicalKey::Slash,
        "Backspace" => PhysicalKey::Backspace,
        "Tab" => PhysicalKey::Tab,
        "CapsLock" => PhysicalKey::CapsLock,
        "Enter" => PhysicalKey::Enter,
        "ShiftLeft" => PhysicalKey::ShiftLeft,
        "ShiftRight" => PhysicalKey::ShiftRight,
        "ControlLeft" => PhysicalKey::ControlLeft,
        "ControlRight" => PhysicalKey::ControlRight,
        "AltLeft" => PhysicalKey::AltLeft,
        "AltRight" => PhysicalKey::AltRight,
        "Space" => PhysicalKey::Space,
        "Insert" => PhysicalKey::Insert,
        "Delete" => PhysicalKey::Delete,
        "Home" => PhysicalKey::Home,
        "End" => PhysicalKey::End,
        "PageUp" => PhysicalKey::PageUp,
        "PageDown" => PhysicalKey::PageDown,
        "ArrowUp" => PhysicalKey::ArrowUp,
        "ArrowDown" => PhysicalKey::ArrowDown,
        "ArrowLeft" => PhysicalKey::ArrowLeft,
        "ArrowRight" => PhysicalKey::ArrowRight,
        "Escape" => PhysicalKey::Escape,
        "Numpad0" => PhysicalKey::Numpad0,
        "Numpad1" => PhysicalKey::Numpad1,
        "Numpad2" => PhysicalKey::Numpad2,
        "Numpad3" => PhysicalKey::Numpad3,
        "Numpad4" => PhysicalKey::Numpad4,
        "Numpad5" => PhysicalKey::Numpad5,
        "Numpad6" => PhysicalKey::Numpad6,
        "Numpad7" => PhysicalKey::Numpad7,
        "Numpad8" => PhysicalKey::Numpad8,
        "Numpad9" => PhysicalKey::Numpad9,
        "NumpadEnter" => PhysicalKey::NumpadEnter,
        "NumpadAdd" => PhysicalKey::NumpadAdd,
        "NumpadSubtract" => PhysicalKey::NumpadSubtract,
        "NumpadMultiply" => PhysicalKey::NumpadMultiply,
        "NumpadDivide" => PhysicalKey::NumpadDivide,
        "NumpadDecimal" => PhysicalKey::NumpadDecimal,
        "F1" => PhysicalKey::F1,
        "F2" => PhysicalKey::F2,
        "F3" => PhysicalKey::F3,
        "F4" => PhysicalKey::F4,
        "F5" => PhysicalKey::F5,
        "F6" => PhysicalKey::F6,
        "F7" => PhysicalKey::F7,
        "F8" => PhysicalKey::F8,
        "F9" => PhysicalKey::F9,
        "F10" => PhysicalKey::F10,
        "F11" => PhysicalKey::F11,
        "F12" => PhysicalKey::F12,
        "Pause" => PhysicalKey::Pause,
        "MetaLeft" | "OSLeft" => PhysicalKey::SuperLeft,
        "MetaRight" | "OSRight" => PhysicalKey::SuperRight,
        "NumLock" => PhysicalKey::NumLock,
        "ScrollLock" => PhysicalKey::ScrollLock,
        "PrintScreen" => PhysicalKey::PrintScreen,
        "ContextMenu" => PhysicalKey::ContextMenu,
        "NumpadComma" => PhysicalKey::NumpadComma,
        "NumpadEqual" => PhysicalKey::Equal,
        "IntlBackslash" => PhysicalKey::IntlBackslash,
        "IntlRo" => PhysicalKey::IntlRo,
        "IntlYen" => PhysicalKey::IntlYen,
        _ => PhysicalKey::Unknown,
    }
}

fn map_logical_key(key: &str) -> LogicalKey {
    let mut chars = key.chars();
    match (chars.next(), chars.next()) {
        (None, _) => LogicalKey::Unknown,
        (Some(ch), None) => LogicalKey::Character(ch),
        _ => match key {
            "Alt" => LogicalKey::Named(NamedKey::Alt),
            "Control" => LogicalKey::Named(NamedKey::Control),
            "Shift" => LogicalKey::Named(NamedKey::Shift),
            "Enter" => LogicalKey::Named(NamedKey::Enter),
            "Tab" => LogicalKey::Named(NamedKey::Tab),
            "ArrowDown" => LogicalKey::Named(NamedKey::ArrowDown),
            "ArrowLeft" => LogicalKey::Named(NamedKey::ArrowLeft),
            "ArrowRight" => LogicalKey::Named(NamedKey::ArrowRight),
            "ArrowUp" => LogicalKey::Named(NamedKey::ArrowUp),
            "End" => LogicalKey::Named(NamedKey::End),
            "Home" => LogicalKey::Named(NamedKey::Home),
            "PageDown" => LogicalKey::Named(NamedKey::PageDown),
            "PageUp" => LogicalKey::Named(NamedKey::PageUp),
            "Backspace" => LogicalKey::Named(NamedKey::Backspace),
            "Delete" => LogicalKey::Named(NamedKey::Delete),
            "Insert" => LogicalKey::Named(NamedKey::Insert),
            "Escape" => LogicalKey::Named(NamedKey::Escape),
            "Pause" => LogicalKey::Named(NamedKey::Pause),
            "CapsLock" => LogicalKey::Named(NamedKey::CapsLock),
            "NumLock" => LogicalKey::Named(NamedKey::NumLock),
            "ScrollLock" => LogicalKey::Named(NamedKey::ScrollLock),
            "F1" => LogicalKey::Named(NamedKey::F1),
            "F2" => LogicalKey::Named(NamedKey::F2),
            "F3" => LogicalKey::Named(NamedKey::F3),
            "F4" => LogicalKey::Named(NamedKey::F4),
            "F5" => LogicalKey::Named(NamedKey::F5),
            "F6" => LogicalKey::Named(NamedKey::F6),
            "F7" => LogicalKey::Named(NamedKey::F7),
            "F8" => LogicalKey::Named(NamedKey::F8),
            "F9" => LogicalKey::Named(NamedKey::F9),
            "F10" => LogicalKey::Named(NamedKey::F10),
            "F11" => LogicalKey::Named(NamedKey::F11),
            "F12" => LogicalKey::Named(NamedKey::F12),
            _ => LogicalKey::Unknown,
        },
    }
}

/// Compile-time exhaustiveness guards: if upstream `ruffle_core::events` adds any new
/// `TextControlCode`, `MouseButton`, `KeyLocation`, `PhysicalKey`, or `NamedKey` variant,
/// compilation of `ruffle_det_vm` will fail loudly until `det-vm/src/format.rs` wires it.
#[allow(dead_code)]
const fn _assert_exhaustive_text_control_code(c: TextControlCode) -> u8 {
    match c {
        TextControlCode::MoveLeft => 0,
        TextControlCode::MoveLeftWord => 1,
        TextControlCode::MoveLeftLine => 2,
        TextControlCode::MoveLeftDocument => 3,
        TextControlCode::MoveRight => 4,
        TextControlCode::MoveRightWord => 5,
        TextControlCode::MoveRightLine => 6,
        TextControlCode::MoveRightDocument => 7,
        TextControlCode::SelectLeft => 8,
        TextControlCode::SelectLeftWord => 9,
        TextControlCode::SelectLeftLine => 10,
        TextControlCode::SelectLeftDocument => 11,
        TextControlCode::SelectRight => 12,
        TextControlCode::SelectRightWord => 13,
        TextControlCode::SelectRightLine => 14,
        TextControlCode::SelectRightDocument => 15,
        TextControlCode::SelectAll => 16,
        TextControlCode::Copy => 17,
        TextControlCode::Paste => 18,
        TextControlCode::Cut => 19,
        TextControlCode::Backspace => 20,
        TextControlCode::BackspaceWord => 21,
        TextControlCode::Enter => 22,
        TextControlCode::Delete => 23,
        TextControlCode::DeleteWord => 24,
    }
}

#[allow(dead_code)]
const fn _assert_exhaustive_mouse_button(b: MouseButton) -> u8 {
    match b {
        MouseButton::Left => 0,
        MouseButton::Middle => 1,
        MouseButton::Right => 2,
        MouseButton::Unknown => 255,
    }
}

#[allow(dead_code)]
const fn _assert_exhaustive_key_location(l: KeyLocation) -> u8 {
    match l {
        KeyLocation::Standard => 0,
        KeyLocation::Left => 1,
        KeyLocation::Right => 2,
        KeyLocation::Numpad => 3,
    }
}

#[allow(dead_code)]
const fn _assert_exhaustive_physical_key(k: PhysicalKey) -> &'static str {
    match k {
        PhysicalKey::Unknown => "",
        PhysicalKey::Backquote => "Backquote",
        PhysicalKey::Digit0 => "Digit0",
        PhysicalKey::Digit1 => "Digit1",
        PhysicalKey::Digit2 => "Digit2",
        PhysicalKey::Digit3 => "Digit3",
        PhysicalKey::Digit4 => "Digit4",
        PhysicalKey::Digit5 => "Digit5",
        PhysicalKey::Digit6 => "Digit6",
        PhysicalKey::Digit7 => "Digit7",
        PhysicalKey::Digit8 => "Digit8",
        PhysicalKey::Digit9 => "Digit9",
        PhysicalKey::Minus => "Minus",
        PhysicalKey::Equal => "Equal",
        PhysicalKey::IntlYen => "IntlYen",
        PhysicalKey::KeyA => "KeyA",
        PhysicalKey::KeyB => "KeyB",
        PhysicalKey::KeyC => "KeyC",
        PhysicalKey::KeyD => "KeyD",
        PhysicalKey::KeyE => "KeyE",
        PhysicalKey::KeyF => "KeyF",
        PhysicalKey::KeyG => "KeyG",
        PhysicalKey::KeyH => "KeyH",
        PhysicalKey::KeyI => "KeyI",
        PhysicalKey::KeyJ => "KeyJ",
        PhysicalKey::KeyK => "KeyK",
        PhysicalKey::KeyL => "KeyL",
        PhysicalKey::KeyM => "KeyM",
        PhysicalKey::KeyN => "KeyN",
        PhysicalKey::KeyO => "KeyO",
        PhysicalKey::KeyP => "KeyP",
        PhysicalKey::KeyQ => "KeyQ",
        PhysicalKey::KeyR => "KeyR",
        PhysicalKey::KeyS => "KeyS",
        PhysicalKey::KeyT => "KeyT",
        PhysicalKey::KeyU => "KeyU",
        PhysicalKey::KeyV => "KeyV",
        PhysicalKey::KeyW => "KeyW",
        PhysicalKey::KeyX => "KeyX",
        PhysicalKey::KeyY => "KeyY",
        PhysicalKey::KeyZ => "KeyZ",
        PhysicalKey::BracketLeft => "BracketLeft",
        PhysicalKey::BracketRight => "BracketRight",
        PhysicalKey::Backslash => "Backslash",
        PhysicalKey::Semicolon => "Semicolon",
        PhysicalKey::Quote => "Quote",
        PhysicalKey::IntlBackslash => "IntlBackslash",
        PhysicalKey::Comma => "Comma",
        PhysicalKey::Period => "Period",
        PhysicalKey::Slash => "Slash",
        PhysicalKey::IntlRo => "IntlRo",
        PhysicalKey::Backspace => "Backspace",
        PhysicalKey::Tab => "Tab",
        PhysicalKey::CapsLock => "CapsLock",
        PhysicalKey::Enter => "Enter",
        PhysicalKey::ShiftLeft => "ShiftLeft",
        PhysicalKey::ShiftRight => "ShiftRight",
        PhysicalKey::ControlLeft => "ControlLeft",
        PhysicalKey::SuperLeft => "SuperLeft",
        PhysicalKey::AltLeft => "AltLeft",
        PhysicalKey::Space => "Space",
        PhysicalKey::AltRight => "AltRight",
        PhysicalKey::SuperRight => "SuperRight",
        PhysicalKey::ContextMenu => "ContextMenu",
        PhysicalKey::ControlRight => "ControlRight",
        PhysicalKey::Insert => "Insert",
        PhysicalKey::Delete => "Delete",
        PhysicalKey::Home => "Home",
        PhysicalKey::End => "End",
        PhysicalKey::PageUp => "PageUp",
        PhysicalKey::PageDown => "PageDown",
        PhysicalKey::ArrowUp => "ArrowUp",
        PhysicalKey::ArrowLeft => "ArrowLeft",
        PhysicalKey::ArrowDown => "ArrowDown",
        PhysicalKey::ArrowRight => "ArrowRight",
        PhysicalKey::NumLock => "NumLock",
        PhysicalKey::NumpadDivide => "NumpadDivide",
        PhysicalKey::NumpadMultiply => "NumpadMultiply",
        PhysicalKey::NumpadSubtract => "NumpadSubtract",
        PhysicalKey::Numpad7 => "Numpad7",
        PhysicalKey::Numpad8 => "Numpad8",
        PhysicalKey::Numpad9 => "Numpad9",
        PhysicalKey::Numpad4 => "Numpad4",
        PhysicalKey::Numpad5 => "Numpad5",
        PhysicalKey::Numpad6 => "Numpad6",
        PhysicalKey::Numpad1 => "Numpad1",
        PhysicalKey::Numpad2 => "Numpad2",
        PhysicalKey::Numpad3 => "Numpad3",
        PhysicalKey::Numpad0 => "Numpad0",
        PhysicalKey::NumpadAdd => "NumpadAdd",
        PhysicalKey::NumpadComma => "NumpadComma",
        PhysicalKey::NumpadEnter => "NumpadEnter",
        PhysicalKey::NumpadDecimal => "NumpadDecimal",
        PhysicalKey::Escape => "Escape",
        PhysicalKey::F1 => "F1",
        PhysicalKey::F2 => "F2",
        PhysicalKey::F3 => "F3",
        PhysicalKey::F4 => "F4",
        PhysicalKey::F5 => "F5",
        PhysicalKey::F6 => "F6",
        PhysicalKey::F7 => "F7",
        PhysicalKey::F8 => "F8",
        PhysicalKey::F9 => "F9",
        PhysicalKey::F10 => "F10",
        PhysicalKey::F11 => "F11",
        PhysicalKey::F12 => "F12",
        PhysicalKey::F13 => "F13",
        PhysicalKey::F14 => "F14",
        PhysicalKey::F15 => "F15",
        PhysicalKey::F16 => "F16",
        PhysicalKey::F17 => "F17",
        PhysicalKey::F18 => "F18",
        PhysicalKey::F19 => "F19",
        PhysicalKey::F20 => "F20",
        PhysicalKey::F21 => "F21",
        PhysicalKey::F22 => "F22",
        PhysicalKey::F23 => "F23",
        PhysicalKey::F24 => "F24",
        PhysicalKey::F25 => "F25",
        PhysicalKey::F26 => "F26",
        PhysicalKey::F27 => "F27",
        PhysicalKey::F28 => "F28",
        PhysicalKey::F29 => "F29",
        PhysicalKey::F30 => "F30",
        PhysicalKey::F31 => "F31",
        PhysicalKey::F32 => "F32",
        PhysicalKey::F33 => "F33",
        PhysicalKey::F34 => "F34",
        PhysicalKey::F35 => "F35",
        PhysicalKey::Fn => "Fn",
        PhysicalKey::FnLock => "FnLock",
        PhysicalKey::PrintScreen => "PrintScreen",
        PhysicalKey::ScrollLock => "ScrollLock",
        PhysicalKey::Pause => "Pause",
    }
}

#[allow(dead_code)]
const fn _assert_exhaustive_named_key(k: NamedKey) -> &'static str {
    match k {
        NamedKey::Alt => "Alt",
        NamedKey::AltGraph => "AltGraph",
        NamedKey::CapsLock => "CapsLock",
        NamedKey::Control => "Control",
        NamedKey::Fn => "Fn",
        NamedKey::FnLock => "FnLock",
        NamedKey::Super => "Meta",
        NamedKey::NumLock => "NumLock",
        NamedKey::ScrollLock => "ScrollLock",
        NamedKey::Shift => "Shift",
        NamedKey::Symbol => "Symbol",
        NamedKey::SymbolLock => "SymbolLock",
        NamedKey::Enter => "Enter",
        NamedKey::Tab => "Tab",
        NamedKey::ArrowDown => "ArrowDown",
        NamedKey::ArrowLeft => "ArrowLeft",
        NamedKey::ArrowRight => "ArrowRight",
        NamedKey::ArrowUp => "ArrowUp",
        NamedKey::End => "End",
        NamedKey::Home => "Home",
        NamedKey::PageDown => "PageDown",
        NamedKey::PageUp => "PageUp",
        NamedKey::Backspace => "Backspace",
        NamedKey::Clear => "Clear",
        NamedKey::Copy => "Copy",
        NamedKey::CrSel => "CrSel",
        NamedKey::Cut => "Cut",
        NamedKey::Delete => "Delete",
        NamedKey::EraseEof => "EraseEof",
        NamedKey::ExSel => "ExSel",
        NamedKey::Insert => "Insert",
        NamedKey::Paste => "Paste",
        NamedKey::Redo => "Redo",
        NamedKey::Undo => "Undo",
        NamedKey::ContextMenu => "ContextMenu",
        NamedKey::Escape => "Escape",
        NamedKey::Pause => "Pause",
        NamedKey::Play => "Play",
        NamedKey::Select => "Select",
        NamedKey::ZoomIn => "ZoomIn",
        NamedKey::ZoomOut => "ZoomOut",
        NamedKey::PrintScreen => "PrintScreen",
        NamedKey::F1 => "F1",
        NamedKey::F2 => "F2",
        NamedKey::F3 => "F3",
        NamedKey::F4 => "F4",
        NamedKey::F5 => "F5",
        NamedKey::F6 => "F6",
        NamedKey::F7 => "F7",
        NamedKey::F8 => "F8",
        NamedKey::F9 => "F9",
        NamedKey::F10 => "F10",
        NamedKey::F11 => "F11",
        NamedKey::F12 => "F12",
        NamedKey::F13 => "F13",
        NamedKey::F14 => "F14",
        NamedKey::F15 => "F15",
        NamedKey::F16 => "F16",
        NamedKey::F17 => "F17",
        NamedKey::F18 => "F18",
        NamedKey::F19 => "F19",
        NamedKey::F20 => "F20",
        NamedKey::F21 => "F21",
        NamedKey::F22 => "F22",
        NamedKey::F23 => "F23",
        NamedKey::F24 => "F24",
        NamedKey::F25 => "F25",
        NamedKey::F26 => "F26",
        NamedKey::F27 => "F27",
        NamedKey::F28 => "F28",
        NamedKey::F29 => "F29",
        NamedKey::F30 => "F30",
        NamedKey::F31 => "F31",
        NamedKey::F32 => "F32",
        NamedKey::F33 => "F33",
        NamedKey::F34 => "F34",
        NamedKey::F35 => "F35",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xxhash64_known_vectors() {
        // Standard xxHash64 test vectors (seed 0)
        assert_eq!(xxhash64(b"", 0), 0xEF46_DB37_51D8_E999);
        assert_eq!(xxhash64(b"hello", 0), 0x26C7_827D_889F_6DA3);
        let long = b"The quick brown fox jumps over the lazy dog!";
        assert_eq!(xxhash64(long, 0), 0xD128_1305_0B60_D186);
    }

    #[test]
    fn page_delta_round_trip() {
        let mut baseline = vec![0u8; 4096 * 16];
        for (i, b) in baseline.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let mut current = baseline.clone();
        current[4096 * 3 + 17] = 0xAA;
        current[4096 * 11 + 99] = 0x55;
        current.extend_from_slice(&vec![0x77; 4096]); // memory grew by 1 page

        let (gz, dirty) = PageDeltaCodec::encode_gz(&baseline, &current).unwrap();
        assert_eq!(dirty, 3);
        assert!(gz.len() < 1500, "delta should compress well: {}", gz.len());

        let restored = PageDeltaCodec::decode_gz(&baseline, &gz).unwrap();
        assert_eq!(restored, current);
    }

    #[test]
    fn replay_and_savestate_envelope_round_trip() {
        let replay = ReplayEnvelope {
            format_version: REPLAY_FORMAT_VERSION,
            wasm_build_id: "det-vm-test-1".into(),
            ruffle_commit: "deadbeef".into(),
            swf_sha256: [0x12; 32],
            seed: 42,
            start_epoch_ms: 1_700_000_000_000,
            fixed_fps: 60.0,
            total_frames: 120,
            initial_sols: vec![("save1".into(), vec![1, 2, 3])],
            checkpoints: vec![],
            events: vec![
                StampedEvent {
                    frame: 5,
                    player_id: 0,
                    event: ReplayInputEvent::MouseMove { x: 100.5, y: 200.25 },
                },
                StampedEvent {
                    frame: 12,
                    player_id: 2,
                    event: ReplayInputEvent::KeyDown {
                        code: "Space".into(),
                        key: " ".into(),
                        location: 0,
                    },
                },
            ],
            extensions: vec![
                (TLV_ASSET_MANIFEST_SHA256, vec![0x33; 32]),
                (TLV_REPLAY_METADATA_JSON, br#"{"title":"speedrun"}"#.to_vec()),
                (0xBEEF, vec![1, 2, 3, 4, 5]),
            ],
        };
        let encoded_replay = replay.encode().unwrap();
        let decoded_replay = ReplayEnvelope::decode(&encoded_replay).unwrap();
        assert_eq!(decoded_replay, replay);
        assert_eq!(decoded_replay.asset_manifest_sha256(), Some([0x33; 32]));
        assert_eq!(
            decoded_replay.replay_metadata_json(),
            Some(r#"{"title":"speedrun"}"#)
        );
        assert_eq!(
            decoded_replay.get_extension(0xBEEF),
            Some(&[1, 2, 3, 4, 5][..])
        );
        assert_eq!(decoded_replay.events[1].player_id, 2);

        let save = SaveStateEnvelope {
            format_version: SAVESTATE_FORMAT_VERSION,
            wasm_build_id: "det-vm-test-1".into(),
            ruffle_commit: "deadbeef".into(),
            swf_sha256: [0x12; 32],
            frame_index: 120,
            seed: 42,
            start_epoch_ms: 1_700_000_000_000,
            fixed_fps: 60.0,
            raw_mem_len: 65536,
            state_hash: 0xABCD_EF01_2345_6789,
            canonical_recipe: encoded_replay,
            page_delta_gz: Some(vec![1, 2, 3, 4]),
            sols: vec![("save1".into(), vec![9, 8, 7])],
            extensions: vec![
                (TLV_ASSET_MANIFEST_SHA256, vec![0x33; 32]),
                (0xCAFE, vec![9, 8, 7, 6]),
            ],
        };
        let encoded_save = save.encode().unwrap();
        let decoded_save = SaveStateEnvelope::decode(&encoded_save).unwrap();
        assert_eq!(decoded_save, save);
        assert_eq!(decoded_save.asset_manifest_sha256(), Some([0x33; 32]));
        assert_eq!(decoded_save.get_extension(0xCAFE), Some(&[9, 8, 7, 6][..]));
    }

    #[test]
    fn binary_input_batch_round_trip() {
        let batch = vec![
            ReplayInputEvent::MouseMove { x: 12.5, y: 99.25 },
            ReplayInputEvent::KeyDown {
                code: "ArrowRight".into(),
                key: "ArrowRight".into(),
                location: 0,
            },
            ReplayInputEvent::TextInput { codepoint: 65 },
            ReplayInputEvent::FocusGained,
        ];
        let encoded = encode_input_batch(&batch);
        let decoded = decode_input_batch(&encoded).unwrap();
        assert_eq!(decoded, batch);
        assert_eq!(
            decode_input_batch(&[]).unwrap(),
            Vec::<ReplayInputEvent>::new()
        );
    }

    #[test]
    fn replay_envelope_unsorted_events_preserve_frames_and_player_ids() {
        let replay = ReplayEnvelope {
            format_version: REPLAY_FORMAT_VERSION,
            wasm_build_id: "det-vm-sort-test".into(),
            ruffle_commit: "deadbeef".into(),
            swf_sha256: [0x55; 32],
            seed: 7,
            start_epoch_ms: 1_700_000_000_000,
            fixed_fps: 60.0,
            total_frames: 20,
            initial_sols: vec![],
            checkpoints: vec![],
            events: vec![
                StampedEvent {
                    frame: 10,
                    player_id: 2,
                    event: ReplayInputEvent::MouseMove { x: 10.0, y: 10.0 },
                },
                StampedEvent {
                    frame: 5,
                    player_id: 1,
                    event: ReplayInputEvent::MouseMove { x: 5.0, y: 5.0 },
                },
                StampedEvent {
                    frame: 8,
                    player_id: 3,
                    event: ReplayInputEvent::MouseMove { x: 8.0, y: 8.0 },
                },
            ],
            extensions: vec![],
        };
        let encoded = replay.encode().unwrap();
        let decoded = ReplayEnvelope::decode(&encoded).unwrap();
        let summary: Vec<(u32, u8)> = decoded
            .events
            .iter()
            .map(|e| (e.frame, e.player_id))
            .collect();
        assert_eq!(summary, vec![(5, 1), (8, 3), (10, 2)]);
    }

    #[test]
    fn gzip_decompress_rejects_oversized_payload() {
        let oversized = vec![0u8; (MAX_DECOMPRESSED_BYTES as usize) + 64 * 1024];
        let gz = gzip_compress(&oversized).unwrap();
        let err = gzip_decompress(&gz).unwrap_err();
        assert!(err.contains("exceeds maximum size"), "unexpected err: {err}");
    }

    #[test]
    fn page_delta_decode_rejects_oversized_target_len() {
        let mut bad = Vec::new();
        bad.extend_from_slice(&((MAX_TARGET_MEM_BYTES as u32) + 4096).to_le_bytes());
        bad.extend_from_slice(&0u32.to_le_bytes());
        let err = PageDeltaCodec::decode_raw(&[], &bad).unwrap_err();
        assert!(err.contains("exceeds maximum"), "unexpected err: {err}");
    }

    #[test]
    fn parse_assets_and_checkpoints_reject_wrapping_lengths() {
        let mut bad_assets = Vec::new();
        bad_assets.extend_from_slice(&1u32.to_le_bytes()); // count = 1
        bad_assets.extend_from_slice(&u32::MAX.to_le_bytes()); // url_len = u32::MAX
        assert!(parse_assets_bin(&bad_assets).is_err());

        let mut bad_cps = Vec::new();
        bad_cps.extend_from_slice(&1u32.to_le_bytes()); // count = 1
        bad_cps.extend_from_slice(&10u32.to_le_bytes()); // frame_index
        bad_cps.extend_from_slice(&0u32.to_le_bytes()); // hash_lo
        bad_cps.extend_from_slice(&0u32.to_le_bytes()); // hash_hi
        bad_cps.extend_from_slice(&u32::MAX.to_le_bytes()); // delta_len = u32::MAX
        assert!(parse_checkpoints_bin(&bad_cps).is_err());
    }

    #[test]
    fn page_delta_decode_validates_dirty_count_before_alloc_and_page_len() {
        // 8-byte crafted header claiming 256 MiB target + 100 dirty pages with 0 trailing bytes
        let mut truncated = Vec::new();
        truncated.extend_from_slice(&(MAX_TARGET_MEM_BYTES as u32).to_le_bytes());
        truncated.extend_from_slice(&100u32.to_le_bytes());
        let err = PageDeltaCodec::decode_raw(&[], &truncated).unwrap_err();
        assert!(err.contains("Truncated page delta"), "unexpected err: {err}");

        // Valid target_len but page_len > PAGE_SIZE
        let mut bad_page_len = Vec::new();
        bad_page_len.extend_from_slice(&((PAGE_SIZE * 2) as u32).to_le_bytes());
        bad_page_len.extend_from_slice(&1u32.to_le_bytes());
        bad_page_len.extend_from_slice(&0u32.to_le_bytes()); // page_idx = 0
        bad_page_len.extend_from_slice(&((PAGE_SIZE + 1) as u16).to_le_bytes());
        bad_page_len.extend(std::iter::repeat_n(0u8, PAGE_SIZE + 1));
        let err2 = PageDeltaCodec::decode_raw(&[], &bad_page_len).unwrap_err();
        assert!(err2.contains("exceeds PAGE_SIZE"), "unexpected err: {err2}");
    }

    #[test]
    fn decode_input_batch_rejects_varuint_codepoint_overflow() {
        let mut raw = Vec::new();
        write_varuint(&mut raw, 1); // count = 1
        raw.push(7); // TextInput
        write_varuint(&mut raw, (u32::MAX as u64) + 1);
        let err = decode_input_batch(&raw).unwrap_err();
        assert!(err.contains("exceeds u32"), "unexpected err: {err}");
    }

    #[test]
    fn save_state_envelope_round_trips_baseline_t0_hash_and_sol_count_tlvs() {
        let mut env = SaveStateEnvelope {
            format_version: SAVESTATE_FORMAT_VERSION,
            wasm_build_id: "ruffle-det-vm-0123456789abcdef".into(),
            ruffle_commit: "abc".into(),
            swf_sha256: [0x11; 32],
            frame_index: 42,
            seed: 99,
            start_epoch_ms: 1_700_000_000_000,
            fixed_fps: 60.0,
            raw_mem_len: 65536,
            state_hash: 0xDEAD_BEEF_CAFE_BABE,
            canonical_recipe: Vec::new(),
            page_delta_gz: None,
            sols: vec![
                ("slot1".into(), vec![1, 2, 3]),
                ("slot2".into(), vec![4, 5]),
            ],
            extensions: Vec::new(),
        };
        env.set_baseline_t0_hash(0x1122_3344_5566_7788);
        let bytes = env.encode().unwrap();
        // Verify wire bytes contain TLV_SOL_COUNT (tag=0x0005 LE, len=4, val=2u32 LE)
        let expected_sol_tlv = [0x05u8, 0x00, 0x04, 0x02, 0x00, 0x00, 0x00];
        assert!(
            bytes.windows(expected_sol_tlv.len()).any(|w| w == expected_sol_tlv),
            "Encoded RFSS bytes must include TLV_SOL_COUNT (0x0005) for zero-decompress JS header reads"
        );
        let decoded = SaveStateEnvelope::decode(&bytes).unwrap();
        assert_eq!(decoded.baseline_t0_hash(), Some(0x1122_3344_5566_7788));
        assert_eq!(decoded.sols.len(), 2);
        assert_eq!(decoded, env);
    }

    #[test]
    fn read_varuint_rejects_10th_byte_overflow() {
        // u64::MAX = 9 bytes of 0xFF followed by 0x01
        let max_bytes = [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01];
        let mut c = Cursor::new(&max_bytes);
        assert_eq!(c.read_varuint().unwrap(), u64::MAX);

        // 10th byte with payload > 1 overflows u64
        let overflow_bytes = [0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02];
        let mut c2 = Cursor::new(&overflow_bytes);
        assert!(c2.read_varuint().is_err());
    }

    #[test]
    fn map_physical_key_covers_extended_keys() {
        for code in [
            "MetaLeft",
            "OSLeft",
            "MetaRight",
            "OSRight",
            "NumLock",
            "ScrollLock",
            "PrintScreen",
            "ContextMenu",
            "NumpadComma",
            "NumpadEqual",
            "IntlBackslash",
            "IntlRo",
            "IntlYen",
        ] {
            assert_ne!(
                map_physical_key(code),
                PhysicalKey::Unknown,
                "Expected non-Unknown PhysicalKey for {code}"
            );
        }
    }

    #[test]
    fn replay_and_save_state_round_trip_timezone_and_parameters_tlvs() {
        let params = vec![
            ("level".to_string(), "3".to_string()),
            ("mode".to_string(), "hard".to_string()),
        ];
        let mut rep = ReplayEnvelope {
            format_version: REPLAY_FORMAT_VERSION,
            wasm_build_id: "build-1".into(),
            ruffle_commit: "abc".into(),
            swf_sha256: [0x22; 32],
            seed: 77,
            start_epoch_ms: 1_700_000_000_000,
            fixed_fps: 60.0,
            total_frames: 10,
            initial_sols: Vec::new(),
            checkpoints: Vec::new(),
            events: Vec::new(),
            extensions: Vec::new(),
        };
        rep.set_timezone_offset_secs(-18_000);
        rep.set_parameters(&params);
        let rep_decoded = ReplayEnvelope::decode(&rep.encode().unwrap()).unwrap();
        assert_eq!(rep_decoded.timezone_offset_secs(), Some(-18_000));
        assert_eq!(rep_decoded.parameters(), params);

        let mut save = SaveStateEnvelope {
            format_version: SAVESTATE_FORMAT_VERSION,
            wasm_build_id: "build-1".into(),
            ruffle_commit: "abc".into(),
            swf_sha256: [0x22; 32],
            frame_index: 10,
            seed: 77,
            start_epoch_ms: 1_700_000_000_000,
            fixed_fps: 60.0,
            raw_mem_len: 65536,
            state_hash: 0x1234,
            canonical_recipe: Vec::new(),
            page_delta_gz: None,
            sols: Vec::new(),
            extensions: Vec::new(),
        };
        save.set_timezone_offset_secs(32_400);
        save.set_parameters(&params);
        let save_decoded = SaveStateEnvelope::decode(&save.encode().unwrap()).unwrap();
        assert_eq!(save_decoded.timezone_offset_secs(), Some(32_400));
        assert_eq!(save_decoded.parameters(), params);
    }

    #[test]
    fn swf_url_tlv_round_trips_and_codecs_reject_invalid_inputs() {
        let mut rep = ReplayEnvelope {
            format_version: REPLAY_FORMAT_VERSION,
            wasm_build_id: "build-1".into(),
            ruffle_commit: "abc".into(),
            swf_sha256: [0x33; 32],
            seed: 99,
            start_epoch_ms: 1_700_000_000_000,
            fixed_fps: 60.0,
            total_frames: 5,
            initial_sols: Vec::new(),
            checkpoints: Vec::new(),
            events: Vec::new(),
            extensions: Vec::new(),
        };
        assert_eq!(rep.swf_url(), None);
        rep.set_swf_url("https://game.example.com/v2/arena.swf");
        let rep_dec = ReplayEnvelope::decode(&rep.encode().unwrap()).unwrap();
        assert_eq!(rep_dec.swf_url(), Some("https://game.example.com/v2/arena.swf"));

        let mut save = SaveStateEnvelope {
            format_version: SAVESTATE_FORMAT_VERSION,
            wasm_build_id: "build-1".into(),
            ruffle_commit: "abc".into(),
            swf_sha256: [0x33; 32],
            frame_index: 5,
            seed: 99,
            start_epoch_ms: 1_700_000_000_000,
            fixed_fps: 60.0,
            raw_mem_len: 65536,
            state_hash: 0x5678,
            canonical_recipe: Vec::new(),
            page_delta_gz: None,
            sols: Vec::new(),
            extensions: Vec::new(),
        };
        save.set_swf_url("https://game.example.com/v2/arena.swf");
        save.set_max_timeout_checks(Some(2_000));
        let save_dec = SaveStateEnvelope::decode(&save.encode().unwrap()).unwrap();
        assert_eq!(save_dec.swf_url(), Some("https://game.example.com/v2/arena.swf"));
        assert_eq!(save_dec.max_timeout_checks(), Some(2_000));

        rep.set_max_timeout_checks(Some(1_234));
        let rep_cap_dec = ReplayEnvelope::decode(&rep.encode().unwrap()).unwrap();
        assert_eq!(rep_cap_dec.max_timeout_checks(), Some(1_234));
        rep.set_max_timeout_checks(Some(0));
        let rep_uncap_dec = ReplayEnvelope::decode(&rep.encode().unwrap()).unwrap();
        assert_eq!(rep_uncap_dec.max_timeout_checks(), None);

        // Trailing garbage in decode_input_batch must be rejected
        let mut batch = encode_input_batch(&[ReplayInputEvent::FocusGained]);
        batch.push(0xFF);
        let err = decode_input_batch(&batch).unwrap_err();
        assert!(err.contains("Trailing"), "unexpected error: {err}");

        // Non-finite / negative fixed_fps must be rejected on both RFRP and RFSS
        for bad_fps in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
            let mut bad_rep = rep.clone();
            bad_rep.fixed_fps = bad_fps;
            let enc = bad_rep.encode().unwrap();
            assert!(
                ReplayEnvelope::decode(&enc).is_err(),
                "ReplayEnvelope::decode must reject fixed_fps={bad_fps}"
            );

            let mut bad_save = save.clone();
            bad_save.fixed_fps = bad_fps;
            let enc_s = bad_save.encode().unwrap();
            assert!(
                SaveStateEnvelope::decode(&enc_s).is_err(),
                "SaveStateEnvelope::decode must reject fixed_fps={bad_fps}"
            );
        }
    }

    #[test]
    fn page_delta_strips_trailing_zeros_and_canonicalizes_f32_inputs() {
        let baseline = vec![0x11u8; PAGE_SIZE * 2];
        let mut cur_compact = baseline.clone();
        cur_compact[0] = 0x22;
        let mut cur_with_zero_pages = cur_compact.clone();
        cur_with_zero_pages.resize(PAGE_SIZE * 4, 0);

        assert_eq!(
            PageDeltaCodec::effective_memory_length(&baseline, &cur_with_zero_pages),
            baseline.len()
        );
        let (raw_a, dirty_a) = PageDeltaCodec::encode_raw(&baseline, &cur_compact);
        let (raw_b, dirty_b) = PageDeltaCodec::encode_raw(&baseline, &cur_with_zero_pages);
        assert_eq!(raw_a, raw_b);
        assert_eq!(dirty_a, dirty_b);
        assert_eq!(
            PageDeltaCodec::hash_dirty_pages(&baseline, &cur_compact),
            PageDeltaCodec::hash_dirty_pages(&baseline, &cur_with_zero_pages)
        );

        let ev = ReplayInputEvent::MouseMove { x: 100.3, y: f64::NAN };
        match ev.to_player_event() {
            Some(PlayerEvent::MouseMove { x, y }) => {
                assert_eq!(x, f64::from(100.3_f32));
                assert_eq!(y, 0.0);
            }
            other => panic!("unexpected player event: {other:?}"),
        }
    }

    #[test]
    fn text_control_event_round_trip_and_strict_utf8_tlvs() {
        let mut events = Vec::new();
        for code in 0u8..=24u8 {
            let ev = ReplayInputEvent::TextControl { code };
            assert!(
                matches!(ev.to_player_event(), Some(PlayerEvent::TextControl { .. })),
                "code {code} must map to TextControl"
            );
            events.push(ev);
        }
        assert!(ReplayInputEvent::TextControl { code: 25 }.to_player_event().is_none());

        let batch = encode_input_batch(&events);
        let decoded = decode_input_batch(&batch).expect("decode TextControl batch");
        assert_eq!(decoded, events);

        // Strict UTF-8 validation on TLV 0x0002 / 0x0007 / 0x0008
        for bad_tag in [TLV_REPLAY_METADATA_JSON, TLV_PARAMETERS_JSON, TLV_SWF_URL] {
            let mut env = ReplayEnvelope {
                format_version: REPLAY_FORMAT_VERSION,
                wasm_build_id: "b".into(),
                ruffle_commit: "c".into(),
                swf_sha256: [1u8; 32],
                seed: 1,
                start_epoch_ms: 0,
                fixed_fps: 60.0,
                total_frames: 1,
                initial_sols: Vec::new(),
                checkpoints: Vec::new(),
                events: Vec::new(),
                extensions: vec![(bad_tag, vec![0xFF, 0xFE, 0x80])],
            };
            let encoded = env.encode().expect("encode");
            assert!(
                ReplayEnvelope::decode(&encoded).is_err(),
                "ReplayEnvelope::decode must reject invalid UTF-8 in TLV 0x{bad_tag:04x}"
            );
            env.extensions.clear();

            let save = SaveStateEnvelope {
                format_version: SAVESTATE_FORMAT_VERSION,
                wasm_build_id: "b".into(),
                ruffle_commit: "c".into(),
                swf_sha256: [1u8; 32],
                frame_index: 0,
                seed: 1,
                start_epoch_ms: 0,
                fixed_fps: 60.0,
                raw_mem_len: 0,
                state_hash: 0,
                canonical_recipe: Vec::new(),
                page_delta_gz: None,
                sols: Vec::new(),
                extensions: vec![(bad_tag, vec![0xFF, 0xFE])],
            };
            let enc_s = save.encode().expect("encode save");
            assert!(
                SaveStateEnvelope::decode(&enc_s).is_err(),
                "SaveStateEnvelope::decode must reject invalid UTF-8 in TLV 0x{bad_tag:04x}"
            );
        }
    }

    #[test]
    fn codec_fuzz_crafted_and_mutated_inputs_never_panic() {
        // Deterministic xorshift64 pseudo-random fuzzer over all binary decoders
        let mut state: u64 = 0xD1B5_4A32_D192_ED03;
        let mut next_u64 = || -> u64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        // Valid seed blobs to mutate
        let base_replay = ReplayEnvelope {
            format_version: REPLAY_FORMAT_VERSION,
            wasm_build_id: "fuzz-build".into(),
            ruffle_commit: "fuzz-commit".into(),
            swf_sha256: [0xAB; 32],
            seed: 42,
            start_epoch_ms: 1_700_000_000_000,
            fixed_fps: 60.0,
            total_frames: 5,
            initial_sols: vec![("slot".into(), vec![1, 2, 3])],
            checkpoints: Vec::new(),
            events: vec![
                StampedEvent {
                    frame: 1,
                    player_id: 0,
                    event: ReplayInputEvent::TextControl { code: 20 },
                },
                StampedEvent {
                    frame: 2,
                    player_id: 1,
                    event: ReplayInputEvent::MouseDown {
                        x: 12.5,
                        y: 34.5,
                        button: 0,
                    },
                },
            ],
            extensions: vec![(TLV_SWF_URL, b"https://example.test/a.swf".to_vec())],
        }
        .encode()
        .unwrap();

        let baseline = vec![0u8; PAGE_SIZE * 2];
        let mut modified = baseline.clone();
        modified[0] = 9;
        let (base_delta, _) = PageDeltaCodec::encode_raw(&baseline, &modified);
        let base_save = SaveStateEnvelope {
            format_version: SAVESTATE_FORMAT_VERSION,
            wasm_build_id: "fuzz-build".into(),
            ruffle_commit: "fuzz-commit".into(),
            swf_sha256: [0xAB; 32],
            frame_index: 2,
            seed: 42,
            start_epoch_ms: 1_700_000_000_000,
            fixed_fps: 60.0,
            raw_mem_len: modified.len() as u32,
            state_hash: 0x1234,
            canonical_recipe: base_replay.clone(),
            page_delta_gz: Some(gzip_compress(&base_delta).unwrap()),
            sols: vec![("s".into(), vec![7, 8])],
            extensions: Vec::new(),
        }
        .encode()
        .unwrap();

        // 1. Random & crafted varint/length-prefix payloads
        let crafted: Vec<Vec<u8>> = vec![
            vec![],
            vec![0xFF; 32],
            vec![b'R', b'F', b'R', b'P', 1, 0],
            vec![
                b'R', b'F', b'S', b'S', 1, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                0xFF, 0xFF,
            ],
            vec![0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF],
            {
                // Overflowing 10th-byte varuint
                let mut v = vec![0x80; 9];
                v.push(0x02);
                v
            },
        ];
        for buf in &crafted {
            let _ = ReplayEnvelope::decode(buf);
            let _ = SaveStateEnvelope::decode(buf);
            let _ = decode_input_batch(buf);
            let _ = parse_assets_bin(buf);
            let _ = parse_checkpoints_bin(buf);
            let _ = PageDeltaCodec::decode_raw(&baseline, buf);
        }

        // 2. Bit-flipped & truncated mutations of valid envelopes + raw random buffers
        for i in 0..400 {
            let mut buf = match i % 4 {
                0 => base_replay.clone(),
                1 => base_save.clone(),
                2 => base_delta.clone(),
                _ => {
                    let len = (next_u64() % 96) as usize;
                    (0..len).map(|_| (next_u64() & 0xFF) as u8).collect()
                }
            };
            if !buf.is_empty() {
                let flips = 1 + (next_u64() % 4) as usize;
                for _ in 0..flips {
                    let pos = (next_u64() as usize) % buf.len();
                    buf[pos] ^= 1u8 << (next_u64() % 8);
                }
                if (next_u64() & 3) == 0 {
                    let new_len = (next_u64() as usize) % buf.len();
                    buf.truncate(new_len);
                }
            }
            let _ = ReplayEnvelope::decode(&buf);
            let _ = SaveStateEnvelope::decode(&buf);
            let _ = decode_input_batch(&buf);
            let _ = parse_assets_bin(&buf);
            let _ = parse_checkpoints_bin(&buf);
            let _ = PageDeltaCodec::decode_raw(&baseline, &buf);
        }
    }

    #[test]
    fn f32_quantization_canonicalizes_non_finite_and_neg_zero() {
        let mut pos_zero = Vec::new();
        let mut neg_zero = Vec::new();
        let mut nan_val = Vec::new();
        let mut pos_inf = Vec::new();
        let mut neg_inf = Vec::new();
        write_f32_quantized(&mut pos_zero, 0.0);
        write_f32_quantized(&mut neg_zero, -0.0);
        write_f32_quantized(&mut nan_val, f64::NAN);
        write_f32_quantized(&mut pos_inf, f64::INFINITY);
        write_f32_quantized(&mut neg_inf, f64::NEG_INFINITY);
        assert_eq!(pos_zero, 0.0f32.to_le_bytes());
        assert_eq!(neg_zero, pos_zero);
        assert_eq!(nan_val, pos_zero);
        assert_eq!(pos_inf, pos_zero);
        assert_eq!(neg_inf, pos_zero);
    }

    #[test]
    fn decoders_reject_trailing_garbage_bytes() {
        // 1. PageDeltaCodec::decode_raw rejects trailing byte.
        let baseline = vec![0u8; 8192];
        let mut mutated = baseline.clone();
        mutated[4096] = 0xAB;
        let (mut delta_raw, _) = PageDeltaCodec::encode_raw(&baseline, &mutated);
        assert!(PageDeltaCodec::decode_raw(&baseline, &delta_raw).is_ok());
        delta_raw.push(0xDE);
        assert!(
            PageDeltaCodec::decode_raw(&baseline, &delta_raw).is_err(),
            "PageDeltaCodec::decode_raw must reject trailing bytes"
        );

        // 2. ReplayEnvelope::decode rejects trailing byte after TLV trailer (inside gzip).
        let replay = ReplayEnvelope {
            format_version: REPLAY_FORMAT_VERSION,
            wasm_build_id: "b".into(),
            ruffle_commit: "c".into(),
            swf_sha256: [1u8; 32],
            seed: 42,
            start_epoch_ms: 1_700_000_000_000,
            fixed_fps: 60.0,
            total_frames: 1,
            initial_sols: Vec::new(),
            checkpoints: Vec::new(),
            events: Vec::new(),
            extensions: vec![(TLV_TIMEZONE_OFFSET_SECS, (-18_000i32).to_le_bytes().to_vec())],
        };
        let encoded_replay = replay.encode().expect("encode replay");
        assert!(ReplayEnvelope::decode(&encoded_replay).is_ok());
        // Decompress replay gzip body (after 6-byte header), append 1 trailing byte, recompress.
        let mut raw_replay_body = gzip_decompress(&encoded_replay[6..]).expect("gunzip replay");
        raw_replay_body.push(0x99);
        let mut tampered_replay = encoded_replay[..6].to_vec();
        tampered_replay.extend_from_slice(&gzip_compress(&raw_replay_body).expect("gzip replay"));
        assert!(
            ReplayEnvelope::decode(&tampered_replay).is_err(),
            "ReplayEnvelope::decode must reject trailing bytes after TLV trailer"
        );

        // 3. SaveStateEnvelope::decode rejects trailing byte after TLV trailer and inside sols_gz.
        let save = SaveStateEnvelope {
            format_version: SAVESTATE_FORMAT_VERSION,
            wasm_build_id: "b".into(),
            ruffle_commit: "c".into(),
            swf_sha256: [2u8; 32],
            frame_index: 1,
            seed: 42,
            start_epoch_ms: 1_700_000_000_000,
            fixed_fps: 60.0,
            raw_mem_len: 0,
            state_hash: 0x1234,
            canonical_recipe: Vec::new(),
            page_delta_gz: None,
            sols: vec![("slot".into(), vec![1, 2, 3])],
            extensions: vec![(TLV_TIMEZONE_OFFSET_SECS, 0i32.to_le_bytes().to_vec())],
        };
        let mut encoded_save = save.encode().expect("encode save");
        assert!(SaveStateEnvelope::decode(&encoded_save).is_ok());
        encoded_save.push(0xFE);
        assert!(
            SaveStateEnvelope::decode(&encoded_save).is_err(),
            "SaveStateEnvelope::decode must reject trailing bytes after TLV trailer"
        );
    }

    #[test]
    fn tlv_base_url_round_trips_and_rejects_invalid_utf8() {
        let mut replay = ReplayEnvelope {
            format_version: REPLAY_FORMAT_VERSION,
            wasm_build_id: "b".into(),
            ruffle_commit: "c".into(),
            swf_sha256: [7u8; 32],
            seed: 99,
            start_epoch_ms: 1_700_000_000_000,
            fixed_fps: 60.0,
            total_frames: 2,
            initial_sols: Vec::new(),
            checkpoints: Vec::new(),
            events: Vec::new(),
            extensions: Vec::new(),
        };
        assert_eq!(replay.base_url(), None);
        replay.set_base_url("https://cdn.example.test/hw/assets");
        let rep_bytes = replay.encode().expect("encode replay with TLV_BASE_URL");
        let rep_dec = ReplayEnvelope::decode(&rep_bytes).expect("decode replay with TLV_BASE_URL");
        assert_eq!(rep_dec.base_url(), Some("https://cdn.example.test/hw/assets"));

        // Invalid UTF-8 in TLV_BASE_URL must be rejected.
        let bad_replay = ReplayEnvelope {
            extensions: vec![(TLV_BASE_URL, vec![0xFF, 0xFE])],
            ..replay
        };
        let bad_rep_bytes = bad_replay.encode().expect("encode bad replay");
        assert!(ReplayEnvelope::decode(&bad_rep_bytes).is_err());

        let mut save = SaveStateEnvelope {
            format_version: SAVESTATE_FORMAT_VERSION,
            wasm_build_id: "b".into(),
            ruffle_commit: "c".into(),
            swf_sha256: [8u8; 32],
            frame_index: 2,
            seed: 99,
            start_epoch_ms: 1_700_000_000_000,
            fixed_fps: 60.0,
            raw_mem_len: 0,
            state_hash: 0x5678,
            canonical_recipe: Vec::new(),
            page_delta_gz: None,
            sols: Vec::new(),
            extensions: Vec::new(),
        };
        save.set_base_url("https://cdn.example.test/hw/assets");
        let save_bytes = save.encode().expect("encode save with TLV_BASE_URL");
        let save_dec = SaveStateEnvelope::decode(&save_bytes).expect("decode save with TLV_BASE_URL");
        assert_eq!(save_dec.base_url(), Some("https://cdn.example.test/hw/assets"));

        let bad_save = SaveStateEnvelope {
            extensions: vec![(TLV_BASE_URL, vec![0x80, 0xFF])],
            ..save
        };
        let bad_save_bytes = bad_save.encode().expect("encode bad save");
        assert!(SaveStateEnvelope::decode(&bad_save_bytes).is_err());
    }

    #[test]
    fn page_delta_validate_and_decode_raw_into_parity() {
        let mut baseline = vec![0x11u8; 65_536];
        for (i, byte) in baseline.iter_mut().enumerate() {
            *byte = ((i * 31) & 0xFF) as u8;
        }
        let mut current = vec![0u8; 131_072];
        current[..baseline.len()].copy_from_slice(&baseline);
        current[4096..4112].fill(0xAA);
        current[70_000..70_050].fill(0x55);

        let (raw, dirty) = PageDeltaCodec::encode_raw(&baseline, &current);
        assert!(dirty >= 2);
        let decoded = PageDeltaCodec::decode_raw(&baseline, &raw).expect("decode_raw");
        let target_len = PageDeltaCodec::validate_raw(&raw).expect("validate_raw");
        assert_eq!(target_len, decoded.len());
        assert!(target_len <= current.len());

        let mut dst_exact = vec![0xEEu8; target_len];
        PageDeltaCodec::decode_raw_into(&baseline, &raw, &mut dst_exact)
            .expect("decode_raw_into exact");
        assert_eq!(dst_exact, decoded);

        let mut dst_full = vec![0xEEu8; current.len()];
        PageDeltaCodec::decode_raw_into(&baseline, &raw, &mut dst_full)
            .expect("decode_raw_into padded");
        assert_eq!(dst_full, current);

        // Truncated raw delta must fail validate_raw cleanly
        assert!(PageDeltaCodec::validate_raw(&raw[..raw.len() - 4]).is_err());
    }
}
