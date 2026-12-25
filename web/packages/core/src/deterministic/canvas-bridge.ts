/**
 * Host-side Canvas2D renderer, WebAudio PCM scheduler, and deterministic
 * DOM input normalizer for the isolated deterministic WASM VM.
 *
 * Lives 100% outside WASM linear memory so snapshots/rollbacks never touch
 * Canvas, WebGL, AudioContext, or DOM event listener externrefs.
 */

import { TEXT_CONTROL_CODE, formatHex64, mapWebKeyToTextControl } from "./codec.js";
import type { FrameDigests, HeldInputsSnapshot, ReplayInputEvent } from "./types.js";

export interface ProxyMatrix {
    a: number;
    b: number;
    c: number;
    d: number;
    tx: number;
    ty: number;
}

export interface ProxyColor {
    r: number;
    g: number;
    b: number;
    a: number;
}

export interface ProxyColorTransform {
    r_mul: number;
    g_mul: number;
    b_mul: number;
    a_mul: number;
    r_add: number;
    g_add: number;
    b_add: number;
    a_add: number;
}

export interface ProxyGradientStop {
    ratio: number;
    color: ProxyColor;
}

export type ProxyFillStyle =
    | { type: "color"; color: ProxyColor }
    | {
          type: "linear_gradient";
          matrix: ProxyMatrix;
          stops: ProxyGradientStop[];
          spread: number;
          interpolation: number;
      }
    | {
          type: "radial_gradient";
          matrix: ProxyMatrix;
          stops: ProxyGradientStop[];
          focal_point: number;
          spread: number;
          interpolation: number;
      }
    | {
          type: "bitmap";
          bitmap_id: number;
          matrix: ProxyMatrix;
          is_smoothed: boolean;
          is_repeating: boolean;
      };

export type ProxyDrawOp =
    | { op: "m"; x: number; y: number }
    | { op: "l"; x: number; y: number }
    | { op: "q"; cx: number; cy: number; x: number; y: number }
    | {
          op: "c";
          c1x: number;
          c1y: number;
          c2x: number;
          c2y: number;
          x: number;
          y: number;
      };

export type ProxyDrawPath =
    | {
          kind: "fill";
          style: ProxyFillStyle;
          even_odd: boolean;
          ops: ProxyDrawOp[];
      }
    | {
          kind: "stroke";
          width: number;
          cap: string;
          end_cap?: string | undefined;
          join: string;
          miter_limit: number;
          style: ProxyFillStyle;
          is_closed: boolean;
          allow_scale_x?: boolean | undefined;
          allow_scale_y?: boolean | undefined;
          is_pixel_hinted?: boolean | undefined;
          allow_close?: boolean | undefined;
          ops: ProxyDrawOp[];
      };

export interface StoredShape {
    id: number;
    paths: ProxyDrawPath[];
}

export type ProxyCommand =
    | {
          cmd: "render_shape";
          shape_id: number;
          matrix: ProxyMatrix;
          color_transform: ProxyColorTransform;
      }
    | {
          cmd: "render_bitmap";
          bitmap_id: number;
          matrix: ProxyMatrix;
          color_transform: ProxyColorTransform;
          smoothing: boolean;
          pixel_snapping?: number | undefined;
          region: [number, number, number, number];
      }
    | { cmd: "draw_rect"; color: ProxyColor; matrix: ProxyMatrix }
    | { cmd: "draw_line"; color: ProxyColor; matrix: ProxyMatrix }
    | { cmd: "draw_line_rect"; color: ProxyColor; matrix: ProxyMatrix }
    | { cmd: "push_mask" }
    | { cmd: "activate_mask" }
    | { cmd: "deactivate_mask" }
    | { cmd: "pop_mask" }
    | { cmd: "blend"; mode: number; commands: ProxyCommand[] }
    | {
          cmd: "render_alpha_mask";
          maskee: ProxyCommand[];
          mask: ProxyCommand[];
      };

export interface DecodedFramePacket {
    width: number;
    height: number;
    clear: ProxyColor;
    frameIndex: number;
    renderDigest: bigint;
    audioDigest: bigint;
    freedShapeIds: number[];
    freedBitmapIds: number[];
    dirtyShapes: StoredShape[];
    dirtyBitmaps: Array<{
        id: number;
        width: number;
        height: number;
        rgba: Uint8Array;
    }>;
    dirtyBitmapRects: Array<{
        id: number;
        x: number;
        y: number;
        width: number;
        height: number;
        rgba: Uint8Array;
    }>;
    commands: ProxyCommand[];
    pcmInterleaved: Float32Array;
    dirtyVectorCaches: StoredVectorCache[];
    stageQuality?: number | undefined;
    mouseVisible?: boolean | undefined;
    mouseCursor?: number | undefined;
    isAudioOnly?: boolean | undefined;
}

export type ProxyFilter =
    | {
          kind: "blur";
          blur_x: number;
          blur_y: number;
          passes: number;
      }
    | {
          kind: "glow";
          color: ProxyColor;
          blur_x: number;
          blur_y: number;
          strength: number;
          passes: number;
          inner: boolean;
          knockout: boolean;
          composite_source: boolean;
          offset_x: number;
          offset_y: number;
      }
    | {
          kind: "color_matrix";
          matrix: Float32Array;
      }
    | {
          kind: "bevel";
          shadow_color: ProxyColor;
          highlight_color: ProxyColor;
          blur_x: number;
          blur_y: number;
          angle: number;
          distance: number;
          strength: number;
          flags: number;
      }
    | {
          kind: "displacement_map";
          map_bitmap_id: number;
          map_point: [number, number];
          component_x: number;
          component_y: number;
          scale_x: number;
          scale_y: number;
          viewscale_x: number;
          viewscale_y: number;
          mode: number;
          color: ProxyColor;
      };

export interface WgpuPresenterLike {
    renderer_name(): string;
    clear_resources(): void;
    snapshot_resources(): number;
    pin_snapshot?(snap_id: number): boolean;
    unpin_snapshot?(snap_id: number): void;
    restore_resources(snap_id: number): boolean;
    release_snapshot?(snap_id: number): void;
    set_transparent?(transparent: boolean): void;
    present_packet(
        packet_bytes: Uint8Array,
        out_width: number,
        out_height: number,
        draw_canvas: boolean,
    ): void;
    re_present_last_frame?(out_width: number, out_height: number): boolean;
    free?(): void;
}

export interface StoredVectorCache {
    id: number;
    width: number;
    height: number;
    clear: ProxyColor;
    commands: ProxyCommand[];
    filters: ProxyFilter[];
}

const CAP_NAMES: readonly string[] = ["butt", "round", "square"];
const JOIN_NAMES: readonly string[] = ["miter", "round", "bevel"];

/**
 * Decodes a compact binary `RFD2` frame packet emitted by `ProxyRenderHandle::encode_frame_packet`
 * with zero JSON parsing.
 */
export interface DecodeFramePacketOptions {
    /** Skip decoding draw command objects when only resources/PCM are needed (e.g. catch-up ticks). */
    skipCommands?: boolean | undefined;
    /** Skip decoding trailing CCH1 vector caches (e.g. when a GPU presenter decodes RFD2 directly). */
    skipCch1?: boolean | undefined;
}

export interface DecodedFramePacketMeta {
    width: number;
    height: number;
    clear: ProxyColor;
    frameIndex: number;
    renderDigest: bigint;
    audioDigest: bigint;
    pcmInterleaved: Float32Array;
    stageQuality?: number | undefined;
    mouseVisible?: boolean | undefined;
    mouseCursor?: number | undefined;
    isAudioOnly?: boolean | undefined;
}

interface ParsedRft1Trailer {
    pcmOffset: number;
    pcmCount: number;
    stageQuality: number;
    mouseVisible: boolean;
    mouseCursor: number;
    isAudioOnly: boolean;
    payloadEnd: number;
}

function parseRft1Trailer(
    packet: Uint8Array,
    view: DataView,
): ParsedRft1Trailer | null {
    const len = packet.byteLength;
    if (len < 56) {
        return null;
    }
    const base = len - 20;
    if (
        packet[base] !== 0x52 || // 'R'
        packet[base + 1] !== 0x46 || // 'F'
        packet[base + 2] !== 0x54 || // 'T'
        packet[base + 3] !== 0x31 || // '1'
        packet[len - 4] !== 0x31 || // '1'
        packet[len - 3] !== 0x54 || // 'T'
        packet[len - 2] !== 0x46 || // 'F'
        packet[len - 1] !== 0x52 // 'R'
    ) {
        return null;
    }
    const pcmOffset = view.getUint32(base + 4, true);
    const pcmCount = view.getUint32(base + 8, true);
    const pcmByteLen = pcmCount * 4;
    if (pcmOffset < 36 || pcmOffset + pcmByteLen > base) {
        return null;
    }
    const stageQuality = packet[base + 12]!;
    const mouseVisible = packet[base + 13]! !== 0;
    const mouseCursor = packet[base + 14]!;
    const flags = packet[base + 15]!;
    return {
        pcmOffset,
        pcmCount,
        stageQuality,
        mouseVisible,
        mouseCursor,
        isAudioOnly: (flags & 1) !== 0,
        payloadEnd: base,
    };
}

function extractPcmSlice(
    packet: Uint8Array,
    view: DataView,
    offset: number,
    pcmCount: number,
): Float32Array {
    if (pcmCount === 0) {
        return EMPTY_PCM;
    }
    if (((packet.byteOffset + offset) & 3) === 0) {
        return new Float32Array(
            packet.buffer,
            packet.byteOffset + offset,
            pcmCount,
        ).slice();
    }
    const copy = new Float32Array(pcmCount);
    for (let i = 0; i < pcmCount; i++) {
        copy[i] = view.getFloat32(offset + (i << 2), true);
    }
    return copy;
}

/**
 * Zero-allocation fast path for GPU-presented frames (`Rfd2WgpuPresenter`):
 * extracts header metadata, digests, and optional PCM audio without parsing
 * freed/dirty shape or bitmap JS objects (which Rust decodes directly).
 */
export function decodeFramePacketMetaAndPcm(
    packet: Uint8Array,
    wantPcm: boolean,
): DecodedFramePacketMeta {
    const len = packet.byteLength;
    if (len < 36) {
        throw new Error("Frame packet too short");
    }
    if (
        packet[0] !== 0x52 ||
        packet[1] !== 0x46 ||
        packet[2] !== 0x44 ||
        packet[3] !== 0x32
    ) {
        throw new Error("Invalid frame packet magic (expected RFD2)");
    }
    const view = new DataView(packet.buffer, packet.byteOffset, len);
    const width = view.getUint32(4, true);
    const height = view.getUint32(8, true);
    const clear: ProxyColor = {
        r: packet[12]!,
        g: packet[13]!,
        b: packet[14]!,
        a: packet[15]!,
    };
    const frameIndex = view.getUint32(16, true);
    const renderDigest = view.getBigUint64(20, true);
    const audioDigest = view.getBigUint64(28, true);

    const trailer = parseRft1Trailer(packet, view);
    if (trailer !== null) {
        const pcmInterleaved =
            wantPcm && trailer.pcmCount > 0
                ? extractPcmSlice(packet, view, trailer.pcmOffset, trailer.pcmCount)
                : EMPTY_PCM;
        return {
            width,
            height,
            clear,
            frameIndex,
            renderDigest,
            audioDigest,
            pcmInterleaved,
            stageQuality: trailer.stageQuality,
            mouseVisible: trailer.mouseVisible,
            mouseCursor: trailer.mouseCursor,
            isAudioOnly: trailer.isAudioOnly,
        };
    }

    if (!wantPcm) {
        return {
            width,
            height,
            clear,
            frameIndex,
            renderDigest,
            audioDigest,
            pcmInterleaved: EMPTY_PCM,
        };
    }

    let pos = 36;
    const ensure = (n: number): void => {
        if (n < 0 || pos + n > len) {
            throw new Error(
                `Truncated RFD2 frame packet (need ${n} bytes at offset ${pos}/${len})`,
            );
        }
    };
    const readU8 = (): number => {
        ensure(1);
        return packet[pos++]!;
    };
    const readU16 = (): number => {
        ensure(2);
        const v = view.getUint16(pos, true);
        pos += 2;
        return v;
    };
    const readU32 = (): number => {
        ensure(4);
        const v = view.getUint32(pos, true);
        pos += 4;
        return v;
    };
    const skipFillStyle = (): void => {
        const kind = readU8();
        if (kind === 0) {
            ensure(4);
            pos += 4;
        } else if (kind === 1) {
            ensure(25);
            pos += 25;
            const stopCount = readU16();
            const stopBytes = stopCount * 8;
            ensure(stopBytes);
            pos += stopBytes;
        } else if (kind === 2) {
            ensure(29);
            pos += 29;
            const stopCount = readU16();
            const stopBytes = stopCount * 8;
            ensure(stopBytes);
            pos += stopBytes;
        } else if (kind === 3) {
            ensure(29);
            pos += 29;
        }
    };
    const skipOps = (): void => {
        const count = readU32();
        if (count > len - pos) {
            throw new Error(`RFD2 op count ${count} exceeds remaining bytes`);
        }
        for (let i = 0; i < count; i++) {
            const opKind = readU8();
            const skipBytes =
                opKind === 0 || opKind === 1 ? 8 : opKind === 2 ? 16 : 24;
            ensure(skipBytes);
            pos += skipBytes;
        }
    };

    const freedShapeCount = readU32();
    const freedShapeBytes = freedShapeCount * 4;
    ensure(freedShapeBytes);
    pos += freedShapeBytes;

    const freedBitmapCount = readU32();
    const freedBitmapBytes = freedBitmapCount * 4;
    ensure(freedBitmapBytes);
    pos += freedBitmapBytes;

    const dirtyShapeCount = readU32();
    if (dirtyShapeCount * 8 > len - pos) {
        throw new Error(`RFD2 dirtyShapeCount ${dirtyShapeCount} out of bounds`);
    }
    for (let i = 0; i < dirtyShapeCount; i++) {
        ensure(8);
        pos += 4; // id
        const pathCount = readU32();
        if (pathCount > len - pos) {
            throw new Error(`RFD2 pathCount ${pathCount} out of bounds`);
        }
        for (let p = 0; p < pathCount; p++) {
            const kind = readU8();
            if (kind === 0) {
                ensure(1);
                pos += 1; // even_odd
            } else {
                ensure(11);
                pos += 11; // stroke_width(4) + cap(1) + join(1) + miter(4) + closed(1)
            }
            skipFillStyle();
            skipOps();
        }
    }

    const dirtyBitmapCount = readU32();
    if (dirtyBitmapCount * 16 > len - pos) {
        throw new Error(`RFD2 dirtyBitmapCount ${dirtyBitmapCount} out of bounds`);
    }
    for (let i = 0; i < dirtyBitmapCount; i++) {
        ensure(16);
        pos += 12; // id, bw, bh
        const rgbaLen = readU32();
        ensure(rgbaLen);
        pos += rgbaLen;
    }

    const cmdBytesLen = readU32();
    ensure(cmdBytesLen);
    pos += cmdBytesLen;

    const pcmCount = readU32();
    const pcmByteLen = pcmCount * 4;
    ensure(pcmByteLen);
    let pcmInterleaved: Float32Array = EMPTY_PCM;
    if (pcmCount > 0) {
        if (((packet.byteOffset + pos) & 3) === 0) {
            const pcmView = new Float32Array(
                packet.buffer,
                packet.byteOffset + pos,
                pcmCount,
            );
            let nonZero = false;
            for (let i = 0; i < pcmCount; i++) {
                if (pcmView[i] !== 0) {
                    nonZero = true;
                    break;
                }
            }
            if (nonZero) {
                pcmInterleaved = pcmView;
            }
        } else {
            let nonZero = false;
            for (let i = 0; i < pcmCount; i++) {
                if (view.getFloat32(pos + (i << 2), true) !== 0) {
                    nonZero = true;
                    break;
                }
            }
            if (nonZero) {
                const copy = new Float32Array(pcmCount);
                for (let i = 0; i < pcmCount; i++) {
                    copy[i] = view.getFloat32(pos + (i << 2), true);
                }
                pcmInterleaved = copy;
            }
        }
    }

    return {
        width,
        height,
        clear,
        frameIndex,
        renderDigest,
        audioDigest,
        pcmInterleaved,
    };
}

export function decodeFramePacket(
    packet: Uint8Array,
    options?: DecodeFramePacketOptions,
): DecodedFramePacket {
    if (packet.byteLength < 36) {
        throw new Error("Frame packet too short");
    }
    if (
        packet[0] !== 0x52 ||
        packet[1] !== 0x46 ||
        packet[2] !== 0x44 ||
        packet[3] !== 0x32
    ) {
        throw new Error("Invalid frame packet magic (expected RFD2)");
    }

    const view = new DataView(
        packet.buffer,
        packet.byteOffset,
        packet.byteLength,
    );
    const len = packet.byteLength;
    let pos = 4;

    const ensure = (n: number): void => {
        if (n < 0 || pos + n > len) {
            throw new Error(
                `Truncated RFD2 frame packet (need ${n} bytes at offset ${pos}/${len})`,
            );
        }
    };
    const readU8 = (): number => {
        ensure(1);
        return packet[pos++]!;
    };
    const readU16 = (): number => {
        ensure(2);
        const v = view.getUint16(pos, true);
        pos += 2;
        return v;
    };
    const readI16 = (): number => {
        ensure(2);
        const v = view.getInt16(pos, true);
        pos += 2;
        return v;
    };
    const readU32 = (): number => {
        ensure(4);
        const v = view.getUint32(pos, true);
        pos += 4;
        return v;
    };
    const readI32 = (): number => {
        ensure(4);
        const v = view.getInt32(pos, true);
        pos += 4;
        return v;
    };
    const readU64 = (): bigint => {
        ensure(8);
        const v = view.getBigUint64(pos, true);
        pos += 8;
        return v;
    };
    const readF32 = (): number => {
        ensure(4);
        const v = view.getFloat32(pos, true);
        pos += 4;
        return v;
    };
    const readColor = (): ProxyColor => ({
        r: readU8(),
        g: readU8(),
        b: readU8(),
        a: readU8(),
    });
    const readMatrix = (): ProxyMatrix => ({
        a: readF32(),
        b: readF32(),
        c: readF32(),
        d: readF32(),
        tx: readF32(),
        ty: readF32(),
    });
    const readColorTransform = (): ProxyColorTransform => ({
        r_mul: readF32(),
        g_mul: readF32(),
        b_mul: readF32(),
        a_mul: readF32(),
        r_add: readI16(),
        g_add: readI16(),
        b_add: readI16(),
        a_add: readI16(),
    });
    const readFillStyle = (): ProxyFillStyle => {
        const kind = readU8();
        switch (kind) {
            case 0:
                return { type: "color", color: readColor() };
            case 1: {
                const matrix = readMatrix();
                const flags = readU8();
                const spread = flags & 0x03;
                const interpolation = (flags >> 2) & 0x03;
                const stopCount = readU16();
                const stops: ProxyGradientStop[] = [];
                for (let i = 0; i < stopCount; i++) {
                    stops.push({ ratio: readF32(), color: readColor() });
                }
                return {
                    type: "linear_gradient",
                    matrix,
                    stops,
                    spread,
                    interpolation,
                };
            }
            case 2: {
                const matrix = readMatrix();
                const focal_point = readF32();
                const flags = readU8();
                const spread = flags & 0x03;
                const interpolation = (flags >> 2) & 0x03;
                const stopCount = readU16();
                const stops: ProxyGradientStop[] = [];
                for (let i = 0; i < stopCount; i++) {
                    stops.push({ ratio: readF32(), color: readColor() });
                }
                return {
                    type: "radial_gradient",
                    matrix,
                    stops,
                    focal_point,
                    spread,
                    interpolation,
                };
            }
            case 3: {
                const bitmap_id = readU32();
                const matrix = readMatrix();
                const flags = readU8();
                return {
                    type: "bitmap",
                    bitmap_id,
                    matrix,
                    is_smoothed: (flags & 1) !== 0,
                    is_repeating: (flags & 2) !== 0,
                };
            }
            default:
                return {
                    type: "color",
                    color: { r: 0, g: 0, b: 0, a: 0 },
                };
        }
    };
    const readOps = (): ProxyDrawOp[] => {
        const count = readU32();
        if (count > len - pos) {
            throw new Error(`RFD2 op count ${count} exceeds remaining bytes`);
        }
        const ops: ProxyDrawOp[] = new Array(count);
        for (let i = 0; i < count; i++) {
            const opKind = readU8();
            if (opKind === 0) {
                ops[i] = { op: "m", x: readF32(), y: readF32() };
            } else if (opKind === 1) {
                ops[i] = { op: "l", x: readF32(), y: readF32() };
            } else if (opKind === 2) {
                ops[i] = {
                    op: "q",
                    cx: readF32(),
                    cy: readF32(),
                    x: readF32(),
                    y: readF32(),
                };
            } else {
                ops[i] = {
                    op: "c",
                    c1x: readF32(),
                    c1y: readF32(),
                    c2x: readF32(),
                    c2y: readF32(),
                    x: readF32(),
                    y: readF32(),
                };
            }
        }
        return ops;
    };
    const MAX_CMD_DEPTH = 64;
    const readCommands = (depth: number = 0): ProxyCommand[] => {
        if (depth > MAX_CMD_DEPTH) {
            throw new Error(`RFD2 command nesting exceeds max depth (${MAX_CMD_DEPTH})`);
        }
        const count = readU32();
        if (count > len - pos) {
            throw new Error(`RFD2 command count ${count} exceeds remaining bytes`);
        }
        const cmds: ProxyCommand[] = new Array(count);
        for (let i = 0; i < count; i++) {
            const opcode = readU8();
            switch (opcode) {
                case 0:
                    cmds[i] = {
                        cmd: "render_shape",
                        shape_id: readU32(),
                        matrix: readMatrix(),
                        color_transform: readColorTransform(),
                    };
                    break;
                case 1: {
                    const bitmap_id = readU32();
                    const matrix = readMatrix();
                    const color_transform = readColorTransform();
                    const bmpFlags = readU8();
                    cmds[i] = {
                        cmd: "render_bitmap",
                        bitmap_id,
                        matrix,
                        color_transform,
                        smoothing: (bmpFlags & 1) !== 0,
                        pixel_snapping: (bmpFlags >> 1) & 0x03,
                        region: [readU32(), readU32(), readU32(), readU32()],
                    };
                    break;
                }
                case 2:
                    cmds[i] = {
                        cmd: "draw_rect",
                        color: readColor(),
                        matrix: readMatrix(),
                    };
                    break;
                case 3:
                    cmds[i] = {
                        cmd: "draw_line",
                        color: readColor(),
                        matrix: readMatrix(),
                    };
                    break;
                case 4:
                    cmds[i] = {
                        cmd: "draw_line_rect",
                        color: readColor(),
                        matrix: readMatrix(),
                    };
                    break;
                case 5:
                    cmds[i] = { cmd: "push_mask" };
                    break;
                case 6:
                    cmds[i] = { cmd: "activate_mask" };
                    break;
                case 7:
                    cmds[i] = { cmd: "deactivate_mask" };
                    break;
                case 8:
                    cmds[i] = { cmd: "pop_mask" };
                    break;
                case 9:
                    cmds[i] = {
                        cmd: "blend",
                        mode: readU8(),
                        commands: readCommands(depth + 1),
                    };
                    break;
                case 10:
                    cmds[i] = {
                        cmd: "render_alpha_mask",
                        maskee: readCommands(depth + 1),
                        mask: readCommands(depth + 1),
                    };
                    break;
                default:
                    throw new Error(`Unknown RFD2 command opcode: ${opcode}`);
            }
        }
        return cmds;
    };

    const width = readU32();
    const height = readU32();
    const clear = readColor();
    const frameIndex = readU32();
    const renderDigest = readU64();
    const audioDigest = readU64();

    const freedShapeCount = readU32();
    if (freedShapeCount * 4 > len - pos) {
        throw new Error(`RFD2 freedShapeCount ${freedShapeCount} out of bounds`);
    }
    const freedShapeIds: number[] = new Array(freedShapeCount);
    for (let i = 0; i < freedShapeCount; i++) {
        freedShapeIds[i] = readU32();
    }
    const freedBitmapCount = readU32();
    if (freedBitmapCount * 4 > len - pos) {
        throw new Error(`RFD2 freedBitmapCount ${freedBitmapCount} out of bounds`);
    }
    const freedBitmapIds: number[] = new Array(freedBitmapCount);
    for (let i = 0; i < freedBitmapCount; i++) {
        freedBitmapIds[i] = readU32();
    }

    const dirtyShapeCount = readU32();
    if (dirtyShapeCount * 8 > len - pos) {
        throw new Error(`RFD2 dirtyShapeCount ${dirtyShapeCount} out of bounds`);
    }
    const dirtyShapes: StoredShape[] = new Array(dirtyShapeCount);
    for (let i = 0; i < dirtyShapeCount; i++) {
        const id = readU32();
        const pathCount = readU32();
        if (pathCount > len - pos) {
            throw new Error(`RFD2 pathCount ${pathCount} out of bounds`);
        }
        const paths: ProxyDrawPath[] = new Array(pathCount);
        for (let p = 0; p < pathCount; p++) {
            const kind = readU8();
            if (kind === 0) {
                const even_odd = readU8() !== 0;
                const style = readFillStyle();
                const ops = readOps();
                paths[p] = { kind: "fill", style, even_odd, ops };
            } else {
                const sw = readF32();
                const capWire = readU8();
                const cap = CAP_NAMES[capWire & 0x03] ?? "round";
                const end_cap =
                    (capWire & 0x10) !== 0
                        ? (CAP_NAMES[(capWire >> 2) & 0x03] ?? cap)
                        : cap;
                const join = JOIN_NAMES[readU8()] ?? "round";
                const miter_limit = readF32();
                const closedWire = readU8();
                const is_closed = (closedWire & 0x01) !== 0;
                const hasExtFlags = (closedWire & 0x02) !== 0;
                const allow_scale_x = hasExtFlags ? (closedWire & 0x04) !== 0 : true;
                const allow_scale_y = hasExtFlags ? (closedWire & 0x08) !== 0 : true;
                const is_pixel_hinted = hasExtFlags ? (closedWire & 0x10) !== 0 : false;
                const allow_close = hasExtFlags ? (closedWire & 0x20) !== 0 : true;
                const style = readFillStyle();
                const ops = readOps();
                paths[p] = {
                    kind: "stroke",
                    width: sw,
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
                };
            }
        }
        dirtyShapes[i] = { id, paths };
    }

    const dirtyBitmapCount = readU32();
    if (dirtyBitmapCount * 16 > len - pos) {
        throw new Error(`RFD2 dirtyBitmapCount ${dirtyBitmapCount} out of bounds`);
    }
    const dirtyBitmaps: DecodedFramePacket["dirtyBitmaps"] = new Array(
        dirtyBitmapCount,
    );
    for (let i = 0; i < dirtyBitmapCount; i++) {
        const id = readU32();
        const bw = readU32();
        const bh = readU32();
        const rgbaLen = readU32();
        ensure(rgbaLen);
        const rgba = packet.subarray(pos, pos + rgbaLen);
        pos += rgbaLen;
        dirtyBitmaps[i] = { id, width: bw, height: bh, rgba };
    }

    const cmdBytesLen = readU32();
    ensure(cmdBytesLen);
    const cmdEnd = pos + cmdBytesLen;
    const commands =
        !options?.skipCommands && cmdBytesLen >= 4 ? readCommands(0) : [];
    pos = cmdEnd;

    const pcmCount = readU32();
    const pcmByteLen = pcmCount * 4;
    ensure(pcmByteLen);
    const pcmEnd = pos + pcmByteLen;
    let pcmInterleaved: Float32Array;
    if (pcmCount === 0) {
        pcmInterleaved = EMPTY_PCM;
    } else if (((packet.byteOffset + pos) & 3) === 0) {
        pcmInterleaved = new Float32Array(
            packet.buffer,
            packet.byteOffset + pos,
            pcmCount,
        ).slice();
    } else {
        pcmInterleaved = new Float32Array(pcmCount);
        for (let i = 0; i < pcmCount; i++) {
            pcmInterleaved[i] = readF32();
        }
    }
    pos = pcmEnd;

    const readFilters = (): ProxyFilter[] => {
        const count = readU32();
        if (count > 256) {
            throw new Error(`RFD2 CCH1 filter count ${count} out of bounds`);
        }
        const out: ProxyFilter[] = new Array(count);
        for (let i = 0; i < count; i++) {
            const tag = readU8();
            if (tag === 1) {
                const blur_x = readF32();
                const blur_y = readF32();
                const passes = readU8();
                out[i] = { kind: "blur", blur_x, blur_y, passes };
            } else if (tag === 2) {
                const color = readColor();
                const blur_x = readF32();
                const blur_y = readF32();
                const strength = readF32();
                const passes = readU8();
                const flags = readU8();
                const offset_x = readF32();
                const offset_y = readF32();
                out[i] = {
                    kind: "glow",
                    color,
                    blur_x,
                    blur_y,
                    strength,
                    passes,
                    inner: (flags & 1) !== 0,
                    knockout: (flags & 2) !== 0,
                    composite_source: (flags & 4) !== 0,
                    offset_x,
                    offset_y,
                };
            } else if (tag === 3) {
                const matrix = new Float32Array(20);
                for (let j = 0; j < 20; j++) {
                    matrix[j] = readF32();
                }
                out[i] = { kind: "color_matrix", matrix };
            } else if (tag === 4) {
                const shadow_color = readColor();
                const highlight_color = readColor();
                const blur_x = readF32();
                const blur_y = readF32();
                const angle = readF32();
                const distance = readF32();
                const strength = readF32();
                const flags = readU8();
                out[i] = {
                    kind: "bevel",
                    shadow_color,
                    highlight_color,
                    blur_x,
                    blur_y,
                    angle,
                    distance,
                    strength,
                    flags,
                };
            } else if (tag === 5) {
                const map_bitmap_id = readU32();
                const map_x = readI32();
                const map_y = readI32();
                const component_x = readU32();
                const component_y = readU32();
                const scale_x = readF32();
                const scale_y = readF32();
                const viewscale_x = readF32();
                const viewscale_y = readF32();
                const mode = readU8();
                const color = readColor();
                out[i] = {
                    kind: "displacement_map",
                    map_bitmap_id,
                    map_point: [map_x, map_y],
                    component_x,
                    component_y,
                    scale_x,
                    scale_y,
                    viewscale_x,
                    viewscale_y,
                    mode,
                    color,
                };
            } else {
                throw new Error(`Unknown RFD2 CCH1 filter tag ${tag}`);
            }
        }
        return out;
    };

    const trailer = parseRft1Trailer(packet, view);
    const payloadEnd = trailer ? trailer.payloadEnd : len;
    const dirtyVectorCaches: StoredVectorCache[] = [];
    const dirtyBitmapRects: DecodedFramePacket["dirtyBitmapRects"] = [];
    if (!options?.skipCch1) {
        while (pos + 8 <= payloadEnd) {
            const b0 = packet[pos];
            const b1 = packet[pos + 1];
            const b2 = packet[pos + 2];
            const b3 = packet[pos + 3];
            if (b0 === 0x43 && b1 === 0x43 && b2 === 0x48 && b3 === 0x31) {
                // 'CCH1' vector cache chunk
                pos += 4;
                const vcCount = readU32();
                if (vcCount * 24 > len - pos) {
                    throw new Error(`RFD2 CCH1 count ${vcCount} out of bounds`);
                }
                for (let i = 0; i < vcCount; i++) {
                    const id = readU32();
                    const vw = readU32();
                    const vh = readU32();
                    const vcClear = readColor();
                    const vcCmdLen = readU32();
                    ensure(vcCmdLen);
                    const vcCmdEnd = pos + vcCmdLen;
                    const vcCommands = vcCmdLen >= 4 ? readCommands(0) : [];
                    pos = vcCmdEnd;
                    const vcFilterLen = readU32();
                    ensure(vcFilterLen);
                    const vcFilterEnd = pos + vcFilterLen;
                    const vcFilters = vcFilterLen >= 4 ? readFilters() : [];
                    pos = vcFilterEnd;
                    dirtyVectorCaches.push({
                        id,
                        width: vw,
                        height: vh,
                        clear: vcClear,
                        commands: vcCommands,
                        filters: vcFilters,
                    });
                }
            } else if (b0 === 0x44 && b1 === 0x52 && b2 === 0x54 && b3 === 0x31) {
                // 'DRT1' dirty bitmap sub-rectangle chunk
                pos += 4;
                const rectCount = readU32();
                if (rectCount * 24 > len - pos) {
                    throw new Error(`RFD2 DRT1 count ${rectCount} out of bounds`);
                }
                for (let i = 0; i < rectCount; i++) {
                    const id = readU32();
                    const rx = readU32();
                    const ry = readU32();
                    const rw = readU32();
                    const rh = readU32();
                    const byteLen = readU32();
                    ensure(byteLen);
                    const rgba = packet.subarray(pos, pos + byteLen);
                    pos += byteLen;
                    dirtyBitmapRects.push({
                        id,
                        x: rx,
                        y: ry,
                        width: rw,
                        height: rh,
                        rgba,
                    });
                }
            } else {
                break;
            }
        }
    }

    return {
        width,
        height,
        clear,
        frameIndex,
        renderDigest,
        audioDigest,
        freedShapeIds,
        freedBitmapIds,
        dirtyShapes,
        dirtyBitmaps,
        dirtyBitmapRects,
        commands,
        pcmInterleaved,
        dirtyVectorCaches,
        ...(trailer
            ? {
                  stageQuality: trailer.stageQuality,
                  mouseVisible: trailer.mouseVisible,
                  mouseCursor: trailer.mouseCursor,
                  isAudioOnly: trailer.isAudioOnly,
              }
            : {}),
    };
}

function clampByte(n: number): number {
    return Math.max(0, Math.min(255, Math.round(n)));
}

/**
 * Converts Ruffle's premultiplied `BitmapFormat::Rgba` pixels into straight
 * (unpremultiplied) RGBA required by HTML Canvas2D `ImageData` / `putImageData`.
 */
function boxBlurRgba1d(
    src: Float32Array,
    dst: Float32Array,
    width: number,
    height: number,
    blurSize: number,
    horizontal: boolean,
): void {
    if (blurSize <= 1 || width === 0 || height === 0) {
        dst.set(src);
        return;
    }
    const half = (blurSize - 1) * 0.5;
    const r = Math.max(0, Math.floor(half));
    const frac = Math.max(0, Math.min(1, half - r));
    const invW = 1 / blurSize;
    const outer = horizontal ? height : width;
    const inner = horizontal ? width : height;
    const p0 = new Float32Array(inner + 1);
    const p1 = new Float32Array(inner + 1);
    const p2 = new Float32Array(inner + 1);
    const p3 = new Float32Array(inner + 1);
    const maxI = inner - 1;

    for (let o = 0; o < outer; o++) {
        p0[0] = 0;
        p1[0] = 0;
        p2[0] = 0;
        p3[0] = 0;
        for (let i = 0; i < inner; i++) {
            const idx = (horizontal ? o * width + i : i * width + o) * 4;
            p0[i + 1] = p0[i]! + src[idx]!;
            p1[i + 1] = p1[i]! + src[idx + 1]!;
            p2[i + 1] = p2[i]! + src[idx + 2]!;
            p3[i + 1] = p3[i]! + src[idx + 3]!;
        }
        const firstIdx = (horizontal ? o * width : o) * 4;
        const lastIdx = (horizontal ? o * width + maxI : maxI * width + o) * 4;
        const f0 = src[firstIdx]!;
        const f1 = src[firstIdx + 1]!;
        const f2 = src[firstIdx + 2]!;
        const f3 = src[firstIdx + 3]!;
        const l0 = src[lastIdx]!;
        const l1 = src[lastIdx + 1]!;
        const l2 = src[lastIdx + 2]!;
        const l3 = src[lastIdx + 3]!;

        for (let i = 0; i < inner; i++) {
            const loRaw = i - r;
            const hiRaw = i + r;
            const lo = loRaw < 0 ? 0 : loRaw;
            const hi = hiRaw > maxI ? maxI : hiRaw;
            let s0 = p0[hi + 1]! - p0[lo]!;
            let s1 = p1[hi + 1]! - p1[lo]!;
            let s2 = p2[hi + 1]! - p2[lo]!;
            let s3 = p3[hi + 1]! - p3[lo]!;
            if (loRaw < 0) {
                const n = -loRaw;
                s0 += f0 * n;
                s1 += f1 * n;
                s2 += f2 * n;
                s3 += f3 * n;
            }
            if (hiRaw > maxI) {
                const n = hiRaw - maxI;
                s0 += l0 * n;
                s1 += l1 * n;
                s2 += l2 * n;
                s3 += l3 * n;
            }
            if (frac > 0) {
                const li = Math.max(0, Math.min(maxI, i - r - 1));
                const lidx = (horizontal ? o * width + li : li * width + o) * 4;
                s0 += src[lidx]! * frac;
                s1 += src[lidx + 1]! * frac;
                s2 += src[lidx + 2]! * frac;
                s3 += src[lidx + 3]! * frac;
                const ri = Math.max(0, Math.min(maxI, i + r + 1));
                const ridx = (horizontal ? o * width + ri : ri * width + o) * 4;
                s0 += src[ridx]! * frac;
                s1 += src[ridx + 1]! * frac;
                s2 += src[ridx + 2]! * frac;
                s3 += src[ridx + 3]! * frac;
            }
            const didx = (horizontal ? o * width + i : i * width + o) * 4;
            dst[didx] = Math.floor(s0 * invW);
            dst[didx + 1] = Math.floor(s1 * invW);
            dst[didx + 2] = Math.floor(s2 * invW);
            dst[didx + 3] = Math.floor(s3 * invW);
        }
    }
}

function boxBlurAlpha1d(
    src: Float32Array,
    dst: Float32Array,
    width: number,
    height: number,
    blurSize: number,
    horizontal: boolean,
): void {
    if (blurSize <= 1 || width === 0 || height === 0) {
        dst.set(src);
        return;
    }
    const half = (blurSize - 1) * 0.5;
    const r = Math.max(0, Math.floor(half));
    const frac = Math.max(0, Math.min(1, half - r));
    const invW = 1 / blurSize;
    const outer = horizontal ? height : width;
    const inner = horizontal ? width : height;
    const prefix = new Float32Array(inner + 1);
    const maxI = inner - 1;

    for (let o = 0; o < outer; o++) {
        prefix[0] = 0;
        for (let i = 0; i < inner; i++) {
            const idx = horizontal ? o * width + i : i * width + o;
            prefix[i + 1] = prefix[i]! + src[idx]!;
        }
        const firstVal = src[horizontal ? o * width : o]!;
        const lastVal = src[horizontal ? o * width + maxI : maxI * width + o]!;
        for (let i = 0; i < inner; i++) {
            const loRaw = i - r;
            const hiRaw = i + r;
            const lo = loRaw < 0 ? 0 : loRaw;
            const hi = hiRaw > maxI ? maxI : hiRaw;
            let sum = prefix[hi + 1]! - prefix[lo]!;
            if (loRaw < 0) {
                sum += firstVal * -loRaw;
            }
            if (hiRaw > maxI) {
                sum += lastVal * (hiRaw - maxI);
            }
            if (frac > 0) {
                const li = Math.max(0, Math.min(maxI, i - r - 1));
                const lidx = horizontal ? o * width + li : li * width + o;
                sum += src[lidx]! * frac;
                const ri = Math.max(0, Math.min(maxI, i + r + 1));
                const ridx = horizontal ? o * width + ri : ri * width + o;
                sum += src[ridx]! * frac;
            }
            const didx = horizontal ? o * width + i : i * width + o;
            dst[didx] = Math.floor(sum * invW * 255) / 255;
        }
    }
}

function sampleAlphaBilinear(
    alpha: Float32Array,
    width: number,
    height: number,
    x: number,
    y: number,
): number {
    if (x < 0 || y < 0 || x > width - 1 || y > height - 1) {
        return 0;
    }
    const x0 = Math.floor(x);
    const y0 = Math.floor(y);
    const x1 = Math.min(x0 + 1, width - 1);
    const y1 = Math.min(y0 + 1, height - 1);
    const fx = x - x0;
    const fy = y - y0;
    const a00 = alpha[y0 * width + x0]!;
    const a10 = alpha[y0 * width + x1]!;
    const a01 = alpha[y1 * width + x0]!;
    const a11 = alpha[y1 * width + x1]!;
    const top = a00 + (a10 - a00) * fx;
    const bot = a01 + (a11 - a01) * fx;
    return top + (bot - top) * fy;
}

/**
 * Applies Flash 8 filters (Blur, Glow, DropShadow, ColorMatrix) to straight Canvas2D
 * `ImageData` in premultiplied space, scaling blur radii and shadow offsets by `(sx, sy)`
 * to match Ruffle's native HiDPI filter scaling (`Filter::scale`).
 */
interface ResolvedMapBitmap {
    width: number;
    height: number;
    data: Uint8ClampedArray;
    scaleX: number;
    scaleY: number;
}

function getDisplacementChannel(
    r: number,
    g: number,
    b: number,
    a: number,
    comp: number,
): number {
    if (comp === 1) return r;
    if (comp === 2) return g;
    if (comp === 4) return b;
    if (comp === 8) return a;
    return 128;
}

export function applyFiltersToStraightRgba(
    width: number,
    height: number,
    data: Uint8ClampedArray,
    filters: readonly ProxyFilter[],
    sx: number,
    sy: number,
    resolveMapBitmap?: (id: number) => ResolvedMapBitmap | null,
): void {
    const pxCount = width * height;
    if (pxCount === 0 || filters.length === 0) {
        return;
    }
    let premul = new Float32Array(pxCount * 4);
    for (let i = 0; i < pxCount * 4; i += 4) {
        const a = data[i + 3]!;
        if (a === 255) {
            premul[i] = data[i]!;
            premul[i + 1] = data[i + 1]!;
            premul[i + 2] = data[i + 2]!;
            premul[i + 3] = 255;
        } else if (a > 0) {
            const f = a / 255;
            premul[i] = data[i]! * f;
            premul[i + 1] = data[i + 1]! * f;
            premul[i + 2] = data[i + 2]! * f;
            premul[i + 3] = a;
        }
    }

    for (const filter of filters) {
        if (filter.kind === "blur") {
            const passes = Math.min(15, Math.max(0, filter.passes));
            const bx =
                filter.blur_x <= 1
                    ? filter.blur_x
                    : Math.max(0, Math.min(255, (filter.blur_x - 1) * sx + 1));
            const by =
                filter.blur_y <= 1
                    ? filter.blur_y
                    : Math.max(0, Math.min(255, (filter.blur_y - 1) * sy + 1));
            if (passes === 0 || (bx <= 1 && by <= 1)) {
                continue;
            }
            let tmp = new Float32Array(premul.length);
            for (let p = 0; p < passes; p++) {
                if (bx > 1) {
                    boxBlurRgba1d(premul, tmp, width, height, bx, true);
                    const swap = premul;
                    premul = tmp;
                    tmp = swap;
                }
                if (by > 1) {
                    boxBlurRgba1d(premul, tmp, width, height, by, false);
                    const swap = premul;
                    premul = tmp;
                    tmp = swap;
                }
            }
        } else if (filter.kind === "glow") {
            const passes = Math.min(15, Math.max(0, filter.passes));
            const bx =
                filter.blur_x <= 1
                    ? filter.blur_x
                    : Math.max(0, Math.min(255, (filter.blur_x - 1) * sx + 1));
            const by =
                filter.blur_y <= 1
                    ? filter.blur_y
                    : Math.max(0, Math.min(255, (filter.blur_y - 1) * sy + 1));
            let alphaA = new Float32Array(pxCount);
            for (let i = 0; i < pxCount; i++) {
                alphaA[i] = premul[i * 4 + 3]! / 255;
            }
            if (passes > 0 && (bx > 1 || by > 1)) {
                let alphaB = new Float32Array(pxCount);
                for (let p = 0; p < passes; p++) {
                    if (bx > 1) {
                        boxBlurAlpha1d(alphaA, alphaB, width, height, bx, true);
                        const swap = alphaA;
                        alphaA = alphaB;
                        alphaB = swap;
                    }
                    if (by > 1) {
                        boxBlurAlpha1d(alphaA, alphaB, width, height, by, false);
                        const swap = alphaA;
                        alphaA = alphaB;
                        alphaB = swap;
                    }
                }
            }
            const cR = filter.color.r / 255;
            const cG = filter.color.g / 255;
            const cB = filter.color.b / 255;
            const cA = filter.color.a / 255;
            const strength = Math.max(0, filter.strength);
            const ox = filter.offset_x * sx;
            const oy = filter.offset_y * sy;
            const hasOffset = Math.abs(ox) > 1e-4 || Math.abs(oy) > 1e-4;

            for (let y = 0; y < height; y++) {
                for (let x = 0; x < width; x++) {
                    const idx = y * width + x;
                    const blurVal = hasOffset
                        ? sampleAlphaBilinear(alphaA, width, height, x + ox, y + oy)
                        : alphaA[idx]!;
                    const off = idx * 4;
                    const destR = premul[off]! / 255;
                    const destG = premul[off + 1]! / 255;
                    const destB = premul[off + 2]! / 255;
                    const destA = premul[off + 3]! / 255;
                    let outR: number;
                    let outG: number;
                    let outB: number;
                    let outA: number;
                    if (filter.inner) {
                        const alpha =
                            cA * Math.max(0, Math.min(1, (1 - blurVal) * strength));
                        const f = alpha * destA;
                        if (filter.knockout || !filter.composite_source) {
                            outR = cR * f;
                            outG = cG * f;
                            outB = cB * f;
                            outA = f;
                        } else {
                            const inv = 1 - alpha;
                            outR = cR * f + destR * inv;
                            outG = cG * f + destG * inv;
                            outB = cB * f + destB * inv;
                            outA = f + destA * inv;
                        }
                    } else {
                        const alpha =
                            cA * Math.max(0, Math.min(1, blurVal * strength));
                        if (filter.knockout) {
                            const f = alpha * (1 - destA);
                            outR = cR * f;
                            outG = cG * f;
                            outB = cB * f;
                            outA = f;
                        } else if (filter.composite_source) {
                            const f = alpha * (1 - destA);
                            outR = cR * f + destR;
                            outG = cG * f + destG;
                            outB = cB * f + destB;
                            outA = f + destA;
                        } else {
                            outR = cR * alpha;
                            outG = cG * alpha;
                            outB = cB * alpha;
                            outA = alpha;
                        }
                    }
                    premul[off] = Math.max(0, Math.min(1, outR)) * 255;
                    premul[off + 1] = Math.max(0, Math.min(1, outG)) * 255;
                    premul[off + 2] = Math.max(0, Math.min(1, outB)) * 255;
                    premul[off + 3] = Math.max(0, Math.min(1, outA)) * 255;
                }
            }
        } else if (filter.kind === "color_matrix") {
            const m = filter.matrix;
            for (let i = 0; i < pxCount * 4; i += 4) {
                const sa = premul[i + 3]! / 255;
                let sr = 0;
                let sg = 0;
                let sb = 0;
                if (sa > 0) {
                    sr = premul[i]! / 255 / sa;
                    sg = premul[i + 1]! / 255 / sa;
                    sb = premul[i + 2]! / 255 / sa;
                }
                const nr = Math.max(
                    0,
                    Math.min(1, m[0]! * sr + m[1]! * sg + m[2]! * sb + m[3]! * sa + m[4]! / 255),
                );
                const ng = Math.max(
                    0,
                    Math.min(1, m[5]! * sr + m[6]! * sg + m[7]! * sb + m[8]! * sa + m[9]! / 255),
                );
                const nb = Math.max(
                    0,
                    Math.min(1, m[10]! * sr + m[11]! * sg + m[12]! * sb + m[13]! * sa + m[14]! / 255),
                );
                const na = Math.max(
                    0,
                    Math.min(1, m[15]! * sr + m[16]! * sg + m[17]! * sb + m[18]! * sa + m[19]! / 255),
                );
                premul[i] = nr * na * 255;
                premul[i + 1] = ng * na * 255;
                premul[i + 2] = nb * na * 255;
                premul[i + 3] = na * 255;
            }
        } else if (filter.kind === "bevel") {
            const flags = filter.flags;
            const passes = Math.min(15, Math.max(0, flags & 0x0f));
            const bx =
                filter.blur_x <= 1
                    ? filter.blur_x
                    : Math.max(0, Math.min(255, (filter.blur_x - 1) * sx + 1));
            const by =
                filter.blur_y <= 1
                    ? filter.blur_y
                    : Math.max(0, Math.min(255, (filter.blur_y - 1) * sy + 1));
            let alphaA = new Float32Array(pxCount);
            for (let i = 0; i < pxCount; i++) {
                alphaA[i] = premul[i * 4 + 3]! / 255;
            }
            if (passes > 0 && (bx > 1 || by > 1)) {
                let alphaB = new Float32Array(pxCount);
                for (let p = 0; p < passes; p++) {
                    if (bx > 1) {
                        boxBlurAlpha1d(alphaA, alphaB, width, height, bx, true);
                        const swap = alphaA;
                        alphaA = alphaB;
                        alphaB = swap;
                    }
                    if (by > 1) {
                        boxBlurAlpha1d(alphaA, alphaB, width, height, by, false);
                        const swap = alphaA;
                        alphaA = alphaB;
                        alphaB = swap;
                    }
                }
            }
            const ox = Math.cos(filter.angle) * filter.distance * sx;
            const oy = Math.sin(filter.angle) * filter.distance * sy;
            const strength = Math.max(0, filter.strength);
            const ha = filter.highlight_color.a / 255;
            const hr = (filter.highlight_color.r / 255) * ha;
            const hg = (filter.highlight_color.g / 255) * ha;
            const hb = (filter.highlight_color.b / 255) * ha;
            const sa = filter.shadow_color.a / 255;
            const sr = (filter.shadow_color.r / 255) * sa;
            const sg = (filter.shadow_color.g / 255) * sa;
            const sb = (filter.shadow_color.b / 255) * sa;
            const isFull = (flags & 0x10) !== 0;
            const isInner = (flags & 0x80) !== 0;
            const knockout = (flags & 0x40) !== 0;
            for (let y = 0; y < height; y++) {
                for (let x = 0; x < width; x++) {
                    const blurLeft = sampleAlphaBilinear(alphaA, width, height, x - ox, y - oy);
                    const blurRight = sampleAlphaBilinear(alphaA, width, height, x + ox, y + oy);
                    const highlightAlpha = Math.max(0, Math.min(1, (blurLeft - blurRight) * strength));
                    const shadowAlpha = Math.max(0, Math.min(1, (blurRight - blurLeft) * strength));
                    const gr = hr * highlightAlpha + sr * shadowAlpha;
                    const gg = hg * highlightAlpha + sg * shadowAlpha;
                    const gb = hb * highlightAlpha + sb * shadowAlpha;
                    const ga = Math.max(0, Math.min(1, ha * highlightAlpha + sa * shadowAlpha));
                    const off = (y * width + x) * 4;
                    const dr = premul[off]! / 255;
                    const dg = premul[off + 1]! / 255;
                    const db = premul[off + 2]! / 255;
                    const da = premul[off + 3]! / 255;
                    let or = 0;
                    let og = 0;
                    let ob = 0;
                    let oa = 0;
                    if (isFull) {
                        if (knockout) {
                            or = gr;
                            og = gg;
                            ob = gb;
                            oa = ga;
                        } else {
                            or = dr - dr * ga + gr;
                            og = dg - dg * ga + gg;
                            ob = db - db * ga + gb;
                            oa = da - da * ga + ga;
                        }
                    } else if (isInner) {
                        if (knockout) {
                            or = gr * da;
                            og = gg * da;
                            ob = gb * da;
                            oa = ga * da;
                        } else {
                            const inv = 1 - ga;
                            or = gr * da + dr * inv;
                            og = gg * da + dg * inv;
                            ob = gb * da + db * inv;
                            oa = ga * da + da * inv;
                        }
                    } else if (knockout) {
                        const inv = 1 - da;
                        or = gr * inv;
                        og = gg * inv;
                        ob = gb * inv;
                        oa = ga * inv;
                    } else {
                        const inv = 1 - da;
                        or = dr + gr * inv;
                        og = dg + gg * inv;
                        ob = db + gb * inv;
                        oa = da + ga * inv;
                    }
                    premul[off] = Math.max(0, Math.min(1, or)) * 255;
                    premul[off + 1] = Math.max(0, Math.min(1, og)) * 255;
                    premul[off + 2] = Math.max(0, Math.min(1, ob)) * 255;
                    premul[off + 3] = Math.max(0, Math.min(1, oa)) * 255;
                }
            }
        } else if (filter.kind === "displacement_map" && resolveMapBitmap) {
            const mapBmp =
                filter.map_bitmap_id > 0
                    ? resolveMapBitmap(filter.map_bitmap_id)
                    : null;
            if (mapBmp && mapBmp.width > 0 && mapBmp.height > 0) {
                const srcCopy = premul.slice();
                const mw = mapBmp.width;
                const mh = mapBmp.height;
                const mdata = mapBmp.data;
                const vsx =
                    (Number.isFinite(filter.viewscale_x) && Math.abs(filter.viewscale_x) > 1e-6
                        ? filter.viewscale_x
                        : 1) * sx;
                const vsy =
                    (Number.isFinite(filter.viewscale_y) && Math.abs(filter.viewscale_y) > 1e-6
                        ? filter.viewscale_y
                        : 1) * sy;
                const mapStepX = mapBmp.scaleX / vsx;
                const mapStepY = mapBmp.scaleY / vsy;
                const offX = filter.map_point[0] * sx;
                const offY = filter.map_point[1] * sy;
                const fillA = filter.color.a;
                const fillR = (filter.color.r * fillA) / 255;
                const fillG = (filter.color.g * fillA) / 255;
                const fillB = (filter.color.b * fillA) / 255;
                for (let y = 0; y < height; y++) {
                    for (let x = 0; x < width; x++) {
                        const mx = Math.floor((x - offX) * mapStepX);
                        const my = Math.floor((y - offY) * mapStepY);
                        let mr = 128;
                        let mg = 128;
                        let mb = 128;
                        let ma = 128;
                        if (mx >= 0 && mx < mw && my >= 0 && my < mh) {
                            const moff = (my * mw + mx) * 4;
                            mr = mdata[moff]!;
                            mg = mdata[moff + 1]!;
                            mb = mdata[moff + 2]!;
                            ma = mdata[moff + 3]!;
                        }
                        const dx =
                            ((getDisplacementChannel(mr, mg, mb, ma, filter.component_x) - 128) *
                                (filter.scale_x * vsx)) /
                            256;
                        const dy =
                            ((getDisplacementChannel(mr, mg, mb, ma, filter.component_y) - 128) *
                                (filter.scale_y * vsy)) /
                            256;
                        const sxPx = Math.floor(x + dx);
                        const syPx = Math.floor(y + dy);
                        const oob = sxPx < 0 || sxPx >= width || syPx < 0 || syPx >= height;
                        const outOff = (y * width + x) * 4;
                        if (oob) {
                            if (filter.mode === 1) {
                                premul[outOff] = fillR;
                                premul[outOff + 1] = fillG;
                                premul[outOff + 2] = fillB;
                                premul[outOff + 3] = fillA;
                            } else if (filter.mode === 2) {
                                premul[outOff] = srcCopy[outOff]!;
                                premul[outOff + 1] = srcCopy[outOff + 1]!;
                                premul[outOff + 2] = srcCopy[outOff + 2]!;
                                premul[outOff + 3] = srcCopy[outOff + 3]!;
                            } else if (filter.mode === 0) {
                                const cx = Math.max(0, Math.min(width - 1, sxPx));
                                const cy = Math.max(0, Math.min(height - 1, syPx));
                                const soff = (cy * width + cx) * 4;
                                premul[outOff] = srcCopy[soff]!;
                                premul[outOff + 1] = srcCopy[soff + 1]!;
                                premul[outOff + 2] = srcCopy[soff + 2]!;
                                premul[outOff + 3] = srcCopy[soff + 3]!;
                            } else {
                                const wx = ((sxPx % width) + width) % width;
                                const wy = ((syPx % height) + height) % height;
                                const soff = (wy * width + wx) * 4;
                                premul[outOff] = srcCopy[soff]!;
                                premul[outOff + 1] = srcCopy[soff + 1]!;
                                premul[outOff + 2] = srcCopy[soff + 2]!;
                                premul[outOff + 3] = srcCopy[soff + 3]!;
                            }
                        } else {
                            const soff = (syPx * width + sxPx) * 4;
                            premul[outOff] = srcCopy[soff]!;
                            premul[outOff + 1] = srcCopy[soff + 1]!;
                            premul[outOff + 2] = srcCopy[soff + 2]!;
                            premul[outOff + 3] = srcCopy[soff + 3]!;
                        }
                    }
                }
            }
        }
    }

    for (let i = 0; i < pxCount * 4; i += 4) {
        const a = Math.round(Math.max(0, Math.min(255, premul[i + 3]!)));
        if (a === 0) {
            data[i] = 0;
            data[i + 1] = 0;
            data[i + 2] = 0;
            data[i + 3] = 0;
        } else if (a === 255) {
            data[i] = Math.round(Math.max(0, Math.min(255, premul[i]!)));
            data[i + 1] = Math.round(Math.max(0, Math.min(255, premul[i + 1]!)));
            data[i + 2] = Math.round(Math.max(0, Math.min(255, premul[i + 2]!)));
            data[i + 3] = 255;
        } else {
            const inv = 255 / premul[i + 3]!;
            data[i] = Math.round(Math.max(0, Math.min(255, premul[i]! * inv)));
            data[i + 1] = Math.round(Math.max(0, Math.min(255, premul[i + 1]! * inv)));
            data[i + 2] = Math.round(Math.max(0, Math.min(255, premul[i + 2]! * inv)));
            data[i + 3] = a;
        }
    }
}

export function unpremultiplyRgba(src: Uint8Array): Uint8ClampedArray<ArrayBuffer> {
    const out = new Uint8ClampedArray(new ArrayBuffer(src.length));
    for (let i = 0; i + 3 < src.length; i += 4) {
        const a = src[i + 3]!;
        if (a === 255) {
            out[i] = src[i]!;
            out[i + 1] = src[i + 1]!;
            out[i + 2] = src[i + 2]!;
            out[i + 3] = 255;
        } else if (a === 0) {
            out[i] = 0;
            out[i + 1] = 0;
            out[i + 2] = 0;
            out[i + 3] = 0;
        } else {
            const inv = 255 / a;
            out[i] = Math.min(255, Math.round(src[i]! * inv));
            out[i + 1] = Math.min(255, Math.round(src[i + 1]! * inv));
            out[i + 2] = Math.min(255, Math.round(src[i + 2]! * inv));
            out[i + 3] = a;
        }
    }
    return out;
}

function rgbaCss(c: ProxyColor, ct?: ProxyColorTransform): string {
    if (!ct) {
        return `rgba(${c.r},${c.g},${c.b},${c.a / 255})`;
    }
    const r = clampByte(c.r * ct.r_mul + ct.r_add);
    const g = clampByte(c.g * ct.g_mul + ct.g_add);
    const b = clampByte(c.b * ct.b_mul + ct.b_add);
    const a = clampByte(c.a * ct.a_mul + ct.a_add) / 255;
    return `rgba(${r},${g},${b},${a})`;
}

const EMPTY_PCM = new Float32Array(0);
const PATH2D_CACHE = new WeakMap<ProxyDrawPath, Path2D>();
const IDENTITY_COLOR_CSS_CACHE = new WeakMap<ProxyFillStyle, string>();
const IDENTITY_GRAD_CACHE = new WeakMap<
    CanvasRenderingContext2D,
    WeakMap<ProxyFillStyle, CanvasGradient>
>();
const MAX_TINT_CACHE_ENTRIES = 64;

function isIdentityColorTransform(ct: ProxyColorTransform): boolean {
    return (
        ct.r_mul === 1 &&
        ct.g_mul === 1 &&
        ct.b_mul === 1 &&
        ct.a_mul === 1 &&
        ct.r_add === 0 &&
        ct.g_add === 0 &&
        ct.b_add === 0 &&
        ct.a_add === 0
    );
}

function getOrBuildPath2D(path: ProxyDrawPath): Path2D | null {
    if (typeof Path2D === "undefined") {
        return null;
    }
    let cached = PATH2D_CACHE.get(path);
    if (cached) {
        return cached;
    }
    cached = new Path2D();
    for (const op of path.ops) {
        switch (op.op) {
            case "m":
                cached.moveTo(op.x, op.y);
                break;
            case "l":
                cached.lineTo(op.x, op.y);
                break;
            case "q":
                cached.quadraticCurveTo(op.cx, op.cy, op.x, op.y);
                break;
            case "c":
                cached.bezierCurveTo(
                    op.c1x,
                    op.c1y,
                    op.c2x,
                    op.c2y,
                    op.x,
                    op.y,
                );
                break;
        }
    }
    if (path.kind === "stroke" && path.is_closed) {
        cached.closePath();
    }
    PATH2D_CACHE.set(path, cached);
    return cached;
}

function srgbChannelToLinear(u: number): number {
    const c = u / 255;
    return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function linearChannelToSrgb(l: number): number {
    const c = Math.max(0, Math.min(1, l));
    const s = c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
    return Math.round(Math.max(0, Math.min(1, s)) * 255);
}

function expandGradientStops(
    stops: ProxyGradientStop[],
    interpolation: number,
    ct?: ProxyColorTransform,
): Array<[number, string]> {
    if (stops.length === 0) {
        return [];
    }
    if (interpolation !== 1 || stops.length === 1) {
        return stops.map((s) => [
            Math.max(0, Math.min(1, s.ratio)),
            rgbaCss(s.color, ct),
        ]);
    }
    const out: Array<[number, string]> = [];
    const SUBSTEPS = 4;
    for (let i = 0; i < stops.length; i++) {
        const a = stops[i]!;
        const rA = Math.max(0, Math.min(1, a.ratio));
        out.push([rA, rgbaCss(a.color, ct)]);
        if (i + 1 < stops.length) {
            const b = stops[i + 1]!;
            const rB = Math.max(0, Math.min(1, b.ratio));
            if (rB > rA + 1e-4) {
                const ar = srgbChannelToLinear(a.color.r);
                const ag = srgbChannelToLinear(a.color.g);
                const ab = srgbChannelToLinear(a.color.b);
                const br = srgbChannelToLinear(b.color.r);
                const bg = srgbChannelToLinear(b.color.g);
                const bb = srgbChannelToLinear(b.color.b);
                for (let k = 1; k < SUBSTEPS; k++) {
                    const t = k / SUBSTEPS;
                    const mid: ProxyColor = {
                        r: linearChannelToSrgb(ar + (br - ar) * t),
                        g: linearChannelToSrgb(ag + (bg - ag) * t),
                        b: linearChannelToSrgb(ab + (bb - ab) * t),
                        a: Math.round(a.color.a + (b.color.a - a.color.a) * t),
                    };
                    out.push([rA + (rB - rA) * t, rgbaCss(mid, ct)]);
                }
            }
        }
    }
    return out;
}

function populateGradientStops(
    grad: CanvasGradient,
    stops: Array<[number, string]>,
    spread: number,
    isLinear: boolean,
    cycles: number,
): void {
    if (stops.length === 0) {
        return;
    }
    if (spread === 0 || cycles <= 1) {
        for (const [ratio, css] of stops) {
            grad.addColorStop(ratio, css);
        }
        return;
    }
    const totalCycles = isLinear ? cycles * 2 - 1 : cycles;
    const step = 1 / totalCycles;
    const firstCss = stops[0]![1];
    const lastCss = stops[stops.length - 1]![1];
    const startCycle = isLinear ? -(cycles - 1) : 0;

    for (let idx = 0; idx < totalCycles; idx++) {
        const cycleNum = startCycle + idx;
        const base = idx * step;
        if (spread === 1) {
            const reversed = (cycleNum & 1) !== 0;
            if (!reversed) {
                for (const [ratio, css] of stops) {
                    grad.addColorStop(Math.max(0, Math.min(1, base + ratio * step)), css);
                }
            } else {
                for (let j = stops.length - 1; j >= 0; j--) {
                    const [ratio, css] = stops[j]!;
                    grad.addColorStop(
                        Math.max(0, Math.min(1, base + (1 - ratio) * step)),
                        css,
                    );
                }
            }
        } else {
            grad.addColorStop(Math.max(0, Math.min(1, base)), firstCss);
            for (const [ratio, css] of stops) {
                grad.addColorStop(Math.max(0, Math.min(1, base + ratio * step)), css);
            }
            grad.addColorStop(Math.max(0, Math.min(1, base + step)), lastCss);
        }
    }
}

function buildCanvasGradient(
    ctx: CanvasRenderingContext2D,
    style: Extract<ProxyFillStyle, { type: "linear_gradient" | "radial_gradient" }>,
    localSpace: boolean,
    ct?: ProxyColorTransform,
): CanvasGradient {
    const spread = style.spread ?? 0;
    const interpolation = style.interpolation ?? 0;
    const isLinear = style.type === "linear_gradient";
    const cycles = spread === 0 ? 1 : 12;
    const scale = isLinear ? 2 * cycles - 1 : cycles;

    let grad: CanvasGradient;
    if (localSpace) {
        if (!isLinear) {
            const f = Math.max(-0.999, Math.min(0.999, style.focal_point));
            grad = ctx.createRadialGradient(
                f * 819.2,
                0,
                0,
                0,
                0,
                819.2 * scale,
            );
        } else {
            const extent = 819.2 * scale;
            grad = ctx.createLinearGradient(-extent, 0, extent, 0);
        }
    } else if (isLinear) {
        const m = style.matrix;
        const extent = 819.2 * scale;
        grad = ctx.createLinearGradient(
            -extent * m.a + m.tx,
            -extent * m.b + m.ty,
            extent * m.a + m.tx,
            extent * m.b + m.ty,
        );
    } else {
        const m = style.matrix;
        const r = Math.max(1, Math.hypot(819.2 * m.a, 819.2 * m.b)) * scale;
        grad = ctx.createRadialGradient(
            m.tx + style.focal_point * 819.2 * m.a,
            m.ty + style.focal_point * 819.2 * m.b,
            0,
            m.tx,
            m.ty,
            r,
        );
    }

    const expanded = expandGradientStops(style.stops, interpolation, ct);
    populateGradientStops(grad, expanded, spread, isLinear, cycles);
    return grad;
}

function getCachedIdentityGradient(
    ctx: CanvasRenderingContext2D,
    style: Extract<ProxyFillStyle, { type: "linear_gradient" | "radial_gradient" }>,
    localSpace: boolean,
): CanvasGradient {
    let ctxMap = IDENTITY_GRAD_CACHE.get(ctx);
    if (!ctxMap) {
        ctxMap = new WeakMap();
        IDENTITY_GRAD_CACHE.set(ctx, ctxMap);
    }
    if (localSpace) {
        const existing = ctxMap.get(style);
        if (existing) {
            return existing;
        }
    }
    const grad = buildCanvasGradient(ctx, style, localSpace);
    if (localSpace) {
        ctxMap.set(style, grad);
    }
    return grad;
}

function buildEdgeClampedCanvas(
    source: HTMLCanvasElement,
): { canvas: HTMLCanvasElement; pad: number } | null {
    if (typeof document === "undefined" || source.width <= 0 || source.height <= 0) {
        return null;
    }
    const w = source.width;
    const h = source.height;
    const pad = 16;
    const out = document.createElement("canvas");
    out.width = w + pad * 2;
    out.height = h + pad * 2;
    const octx = out.getContext("2d");
    if (!octx) {
        return null;
    }
    octx.imageSmoothingEnabled = false;
    octx.drawImage(source, pad, pad);
    octx.drawImage(source, 0, 0, w, 1, pad, 0, w, pad);
    octx.drawImage(source, 0, h - 1, w, 1, pad, pad + h, w, pad);
    octx.drawImage(source, 0, 0, 1, h, 0, pad, pad, h);
    octx.drawImage(source, w - 1, 0, 1, h, pad + w, pad, pad, h);
    octx.drawImage(source, 0, 0, 1, 1, 0, 0, pad, pad);
    octx.drawImage(source, w - 1, 0, 1, 1, pad + w, 0, pad, pad);
    octx.drawImage(source, 0, h - 1, 1, 1, 0, pad + h, pad, pad);
    octx.drawImage(source, w - 1, h - 1, 1, 1, pad + w, pad + h, pad, pad);
    return { canvas: out, pad };
}

function hasRgbOrAdditiveTransform(ct: ProxyColorTransform): boolean {
    return (
        Math.abs(ct.r_mul - 1) > 1e-4 ||
        Math.abs(ct.g_mul - 1) > 1e-4 ||
        Math.abs(ct.b_mul - 1) > 1e-4 ||
        ct.r_add !== 0 ||
        ct.g_add !== 0 ||
        ct.b_add !== 0 ||
        ct.a_add !== 0
    );
}

function mapSwfBlendModeToCanvas(mode: number): GlobalCompositeOperation {
    switch (mode) {
        case 3:
            return "multiply";
        case 4:
            return "screen";
        case 5:
            return "lighten";
        case 6:
            return "darken";
        case 7:
            return "difference";
        case 8:
            return "lighter";
        case 11:
            return "destination-in";
        case 12:
            return "destination-out";
        case 13:
            return "overlay";
        case 14:
            return "hard-light";
        default:
            return "source-over";
    }
}

export type BridgeRemoteOp =
    | { op: "clear" }
    | { op: "snapshot"; id: number }
    | { op: "pinSnapshot"; id: number }
    | { op: "restore"; id: number }
    | { op: "releaseSnapshot"; id: number }
    | {
          op: "present";
          packet: Uint8Array;
          drawCanvas: boolean;
          playAudio: boolean;
      }
    | { op: "rePresentLast" }
    | { op: "resetAudio" }
    | { op: "syncVirtualKeyboard"; open: boolean; seq: number };

export type CanvasBridgeRemoteObserver = (op: BridgeRemoteOp) => void;

export interface BridgeResourceSnapshot {
    shapes: Map<number, StoredShape>;
    bitmaps: Map<number, HTMLCanvasElement>;
    vectorCaches?: Map<number, StoredVectorCache>;
    gpuSnapshotId?: number | undefined;
    remoteSnapshotId?: number | undefined;
    lastPacket: Uint8Array | null;
    lastFrameDigests: FrameDigests | null;
}

/**
 * Upper bounds on Canvas2D backing-buffer scaling so HiDPI desktop (2x) and
 * mobile (3x) displays render vectors, fonts, and strokes at native pixel
 * crispness while avoiding excessive Canvas2D memory or fill-rate stalls on
 * 4K / ultra-wide displays.
 */
const MAX_DEVICE_PIXEL_RATIO = 3;
const MAX_RENDER_SCALE = 4;
const MAX_BACKING_DIMENSION = 2560;
const MAX_GPU_BACKING_DIMENSION = 4096;

export class CanvasAudioBridge {
    #canvas: HTMLCanvasElement | null = null;
    #ctx: CanvasRenderingContext2D | null = null;
    #gpuPresenter: WgpuPresenterLike | null = null;

    get rendererName(): string {
        return this.#gpuPresenter ? this.#gpuPresenter.renderer_name() : "canvas2d";
    }
    #shapes: Map<number, StoredShape> = new Map();
    #bitmaps: Map<number, HTMLCanvasElement> = new Map();
    #vectorCaches: Map<number, StoredVectorCache> = new Map();
    #hiDpiCacheBitmaps: Map<
        number,
        { canvas: HTMLCanvasElement; scale: number; vcRef: StoredVectorCache }
    > = new Map();
    #vectorCacheDepth = 0;
    #clampedBitmaps: Map<number, { canvas: HTMLCanvasElement; pad: number }> = new Map();
    #shapesSnapshotCache: Map<number, StoredShape> | null = null;
    #bitmapsSnapshotCache: Map<number, HTMLCanvasElement> | null = null;
    #vectorCachesSnapshotCache: Map<number, StoredVectorCache> | null = null;
    #snapshottedBitmaps: WeakSet<HTMLCanvasElement> = new WeakSet();
    #remoteObserver: CanvasBridgeRemoteObserver | null = null;
    #nextRemoteSnapshotId = 1;
    #tintCache: Map<string, HTMLCanvasElement> = new Map();
    #tintCacheIds: Map<string, number> = new Map();
    #lastPacket: Uint8Array | null = null;
    #lastDecodedCanvasFrame: {
        width: number;
        height: number;
        clear: ProxyColor;
        commands: ProxyCommand[];
    } | null = null;
    #lastAppliedCursor: string | null = null;
    #lastFrameDigests: FrameDigests | null = null;
    #audioCtx: AudioContext | null = null;
    #audioGain: GainNode | null = null;
    #audioWorkletNode: AudioWorkletNode | null = null;
    #audioWorkletReady = false;
    #audioWorkletLoading = false;
    #audioWorkletFailed = false;
    #audioWorkletUrl: string | null = null;
    #workletHasAudio = false;
    #silentAudioFps = 60;
    #isTransparent = false;
    #silentAudioSampleAccum = 0;
    #nextAudioTime = 0;
    #volume = 1.0;
    #stageWidth = 550;
    #stageHeight = 400;
    #backingWidth = 550;
    #backingHeight = 400;
    #renderScale = 1;
    #cssWidth = 0;
    #cssHeight = 0;
    #cssObjectFit = "contain";
    #metricsMeasured = false;
    #cleanupListeners: Array<() => void> = [];

    #alphaMaskScratchPairs: Array<{
        maskee: HTMLCanvasElement;
        mask: HTMLCanvasElement;
        mctx: CanvasRenderingContext2D | null;
        kctx: CanvasRenderingContext2D | null;
    }> = [];
    #layerScratchStack: Array<{
        canvas: HTMLCanvasElement;
        ctx: CanvasRenderingContext2D | null;
    }> = [];
    #onInput: ((ev: ReplayInputEvent) => void) | null = null;
    #virtualKeyboard: HTMLInputElement | null = null;
    #virtualKeyboardOpen = false;
    #lastVirtualKeyboardSeq = 0;
    #lastVkKeydownWasIme = false;
    #heldKeys: Map<string, { code: string; key: string; location: number }> =
        new Map();
    #heldMouseButtons: Set<number> = new Set();
    #lastMousePos: [number, number] = [0, 0];

    #focusElement(el: { focus?: (options?: FocusOptions) => void } | null): void {
        if (!el || typeof el.focus !== "function") {
            return;
        }
        try {
            el.focus({ preventScroll: true });
        } catch {
            try {
                el.focus();
            } catch {
                // Ignore focus errors in non-interactive test environments
            }
        }
    }

    #isVirtualKeyboardFocused(): boolean {
        const vk = this.#virtualKeyboard;
        if (!vk) {
            return false;
        }
        const root =
            typeof vk.getRootNode === "function" ? vk.getRootNode() : null;
        if (root && "activeElement" in root) {
            return (root as Document | ShadowRoot).activeElement === vk;
        }
        return typeof document !== "undefined" && document.activeElement === vk;
    }

    setRemoteObserver(observer: CanvasBridgeRemoteObserver | null): void {
        this.#remoteObserver = observer;
    }

    syncVirtualKeyboard(open: boolean, openSeq: number): void {
        if (this.#remoteObserver) {
            this.#remoteObserver({
                op: "syncVirtualKeyboard",
                open,
                seq: openSeq,
            });
            return;
        }
        const wasOpen = this.#virtualKeyboardOpen;
        const seqChanged = openSeq !== this.#lastVirtualKeyboardSeq;
        this.#virtualKeyboardOpen = open;
        this.#lastVirtualKeyboardSeq = openSeq;
        const vk = this.#virtualKeyboard;
        if (!vk) {
            return;
        }
        if (open) {
            if (!wasOpen || seqChanged) {
                vk.value = "";
                this.#focusElement(vk);
            }
        } else if (wasOpen && this.#isVirtualKeyboardFocused()) {
            this.#focusElement(this.#canvas);
        }
    }

    attachCanvas(
        canvas: HTMLCanvasElement,
        onInput: (ev: ReplayInputEvent) => void,
        virtualKeyboard?: HTMLInputElement | null,
        gpuPresenter?: WgpuPresenterLike | null,
    ): void {
        this.detachCanvas();
        this.#canvas = canvas;
        this.#gpuPresenter = gpuPresenter ?? null;
        this.#ctx = this.#gpuPresenter ? null : canvas.getContext("2d");
        this.#onInput = onInput;
        this.#virtualKeyboard = virtualKeyboard ?? null;

        const parsePx = (v: string | undefined): number => {
            const n = v ? Number.parseFloat(v) : 0;
            return Number.isFinite(n) ? n : 0;
        };
        const parseObjectPos = (
            token: string | undefined,
            freeSpace: number,
        ): number => {
            if (!token) {
                return freeSpace * 0.5;
            }
            if (token === "left" || token === "top") {
                return 0;
            }
            if (token === "right" || token === "bottom") {
                return freeSpace;
            }
            if (token === "center") {
                return freeSpace * 0.5;
            }
            if (token.endsWith("%")) {
                const pct = Number.parseFloat(token);
                return Number.isFinite(pct) ? freeSpace * (pct / 100) : freeSpace * 0.5;
            }
            if (token.endsWith("px")) {
                const px = Number.parseFloat(token);
                return Number.isFinite(px) ? px : freeSpace * 0.5;
            }
            const zero = Number.parseFloat(token);
            return zero === 0 ? 0 : freeSpace * 0.5;
        };
        const resolveObjectPosition = (
            rawPos: string,
            freeX: number,
            freeY: number,
        ): [number, number] => {
            const parts = rawPos.trim().toLowerCase().split(/\s+/).filter(Boolean);
            const isHoriz = (t: string | undefined): boolean =>
                t === "left" || t === "right";
            const isVert = (t: string | undefined): boolean =>
                t === "top" || t === "bottom";
            const isEdge = (t: string | undefined): boolean =>
                isHoriz(t) || isVert(t) || t === "center";
            if (parts.length === 0) {
                return [freeX * 0.5, freeY * 0.5];
            }
            if (parts.length === 1) {
                const tok = parts[0];
                return isVert(tok)
                    ? [freeX * 0.5, parseObjectPos(tok, freeY)]
                    : [parseObjectPos(tok, freeX), freeY * 0.5];
            }
            if (parts.length === 2) {
                const [p0, p1] = parts;
                if (isVert(p0) || isHoriz(p1)) {
                    return [parseObjectPos(p1, freeX), parseObjectPos(p0, freeY)];
                }
                return [parseObjectPos(p0, freeX), parseObjectPos(p1, freeY)];
            }
            // 3- or 4-token CSS <position> (e.g. "right 10px bottom 20px" or "center bottom 10px")
            let x = freeX * 0.5;
            let y = freeY * 0.5;
            let i = 0;
            while (i < parts.length) {
                const edge = parts[i]!;
                const next = parts[i + 1];
                const hasOffset = next !== undefined && !isEdge(next);
                if (edge === "left") {
                    x = hasOffset ? parseObjectPos(next, freeX) : 0;
                    i += hasOffset ? 2 : 1;
                } else if (edge === "right") {
                    x = hasOffset ? freeX - parseObjectPos(next, freeX) : freeX;
                    i += hasOffset ? 2 : 1;
                } else if (edge === "top") {
                    y = hasOffset ? parseObjectPos(next, freeY) : 0;
                    i += hasOffset ? 2 : 1;
                } else if (edge === "bottom") {
                    y = hasOffset ? freeY - parseObjectPos(next, freeY) : freeY;
                    i += hasOffset ? 2 : 1;
                } else {
                    i += 1;
                }
            }
            return [x, y];
        };
        const toLogical = (clientX: number, clientY: number): [number, number] => {
            const rect = canvas.getBoundingClientRect();
            const sw = this.#stageWidth || 1;
            const sh = this.#stageHeight || 1;

            let objectFit = "";
            let objectPosition = "";
            let padLeft = 0;
            let padRight = 0;
            let padTop = 0;
            let padBottom = 0;
            if (
                typeof getComputedStyle === "function" &&
                typeof Element !== "undefined" &&
                canvas instanceof Element
            ) {
                const cs = getComputedStyle(canvas);
                objectFit = cs.objectFit || "";
                objectPosition = cs.objectPosition || "";
                padLeft = parsePx(cs.borderLeftWidth) + parsePx(cs.paddingLeft);
                padRight = parsePx(cs.borderRightWidth) + parsePx(cs.paddingRight);
                padTop = parsePx(cs.borderTopWidth) + parsePx(cs.paddingTop);
                padBottom = parsePx(cs.borderBottomWidth) + parsePx(cs.paddingBottom);
            } else if (canvas.style) {
                if (typeof canvas.style.objectFit === "string") {
                    objectFit = canvas.style.objectFit;
                }
                if (typeof canvas.style.objectPosition === "string") {
                    objectPosition = canvas.style.objectPosition;
                }
            }

            const boxLeft = rect.left + padLeft;
            const boxTop = rect.top + padTop;
            const boxW = Math.max(1, (rect.width || sw) - padLeft - padRight);
            const boxH = Math.max(1, (rect.height || sh) - padTop - padBottom);
            let contentLeft = boxLeft;
            let contentTop = boxTop;
            let contentW = boxW;
            let contentH = boxH;

            if (objectFit === "contain" || objectFit === "scale-down") {
                let scale = Math.min(boxW / sw, boxH / sh);
                if (objectFit === "scale-down") {
                    scale = Math.min(scale, 1);
                }
                if (scale > 0 && Number.isFinite(scale)) {
                    contentW = sw * scale;
                    contentH = sh * scale;
                    const [ox, oy] = resolveObjectPosition(
                        objectPosition,
                        boxW - contentW,
                        boxH - contentH,
                    );
                    contentLeft = boxLeft + ox;
                    contentTop = boxTop + oy;
                }
            } else if (objectFit === "cover") {
                const scale = Math.max(boxW / sw, boxH / sh);
                if (scale > 0 && Number.isFinite(scale)) {
                    contentW = sw * scale;
                    contentH = sh * scale;
                    const [ox, oy] = resolveObjectPosition(
                        objectPosition,
                        boxW - contentW,
                        boxH - contentH,
                    );
                    contentLeft = boxLeft + ox;
                    contentTop = boxTop + oy;
                }
            } else if (objectFit === "none") {
                contentW = sw;
                contentH = sh;
                const [ox, oy] = resolveObjectPosition(
                    objectPosition,
                    boxW - contentW,
                    boxH - contentH,
                );
                contentLeft = boxLeft + ox;
                contentTop = boxTop + oy;
            }

            return [
                ((clientX - contentLeft) / (contentW || 1)) * sw,
                ((clientY - contentTop) / (contentH || 1)) * sh,
            ];
        };

        const add = <K extends keyof HTMLElementEventMap>(
            target: EventTarget,
            type: K | string,
            handler: EventListener,
            opts?: AddEventListenerOptions,
        ): void => {
            if (typeof target.addEventListener !== "function") {
                return;
            }
            target.addEventListener(type, handler, opts);
            this.#cleanupListeners.push(() => {
                if (typeof target.removeEventListener === "function") {
                    target.removeEventListener(type, handler, opts);
                }
            });
        };

        add(canvas, "pointermove", (e) => {
            const pe = e as PointerEvent;
            const [x, y] = toLogical(pe.clientX, pe.clientY);
            this.#lastMousePos = [x, y];
            onInput({ kind: "mouse_move", x, y });
        });
        add(canvas, "pointerdown", (e) => {
            const pe = e as PointerEvent;
            this.#unlockAudio();
            try {
                canvas.focus({ preventScroll: true });
            } catch {
                try {
                    canvas.focus();
                } catch {
                    // Ignore focus errors in non-interactive test environments
                }
            }
            if (typeof canvas.setPointerCapture === "function") {
                try {
                    canvas.setPointerCapture(pe.pointerId);
                } catch {
                    // Ignore synthetic PointerEvents without active pointerId
                }
            }
            const [x, y] = toLogical(pe.clientX, pe.clientY);
            this.#lastMousePos = [x, y];
            const button =
                pe.button === 0 || pe.button === 1 || pe.button === 2
                    ? pe.button
                    : 255;
            this.#heldMouseButtons.add(button);
            onInput({ kind: "mouse_down", x, y, button });
        });
        const handlePointerRelease = (e: Event): void => {
            const pe = e as PointerEvent;
            if (
                typeof canvas.hasPointerCapture === "function" &&
                typeof canvas.releasePointerCapture === "function"
            ) {
                try {
                    if (canvas.hasPointerCapture(pe.pointerId)) {
                        canvas.releasePointerCapture(pe.pointerId);
                    }
                } catch {
                    // Ignore release errors
                }
            }
            const [x, y] = toLogical(pe.clientX, pe.clientY);
            this.#lastMousePos = [x, y];
            const button =
                pe.button === 0 || pe.button === 1 || pe.button === 2
                    ? pe.button
                    : 255;
            this.#heldMouseButtons.delete(button);
            onInput({ kind: "mouse_up", x, y, button });
        };
        add(canvas, "pointerup", (e) => {
            handlePointerRelease(e);
            // Synchronously focus the hidden text input inside the trusted pointerup
            // gesture so mobile browsers (Firefox Android, Chrome Android, iOS Safari)
            // raise the soft keyboard when tapping an editable Flash TextField.
            if (this.#virtualKeyboard && this.#virtualKeyboardOpen) {
                this.#focusElement(this.#virtualKeyboard);
            }
        });
        add(canvas, "click", () => {
            if (this.#virtualKeyboard && this.#virtualKeyboardOpen) {
                this.#focusElement(this.#virtualKeyboard);
            }
        });
        add(canvas, "pointercancel", handlePointerRelease);
        add(canvas, "pointerleave", () => {
            onInput({ kind: "mouse_leave" });
        });
        add(
            canvas,
            "wheel",
            (e) => {
                const we = e as WheelEvent;
                const lines =
                    we.deltaMode === 1 ? -we.deltaY : -(we.deltaY / 40);
                onInput({ kind: "mouse_wheel", delta_lines: lines });
            },
            { passive: true },
        );
        const preventScrollKeys = new Set([
            "ArrowUp",
            "ArrowDown",
            "ArrowLeft",
            "ArrowRight",
            "Space",
            "PageUp",
            "PageDown",
            "Home",
            "End",
        ]);
        const handleKeyDown = (ke: KeyboardEvent, fromVirtualKeyboard: boolean): void => {
            const isImePlaceholder =
                ke.key === "Unidentified" ||
                ke.key === "Process" ||
                ke.keyCode === 229;
            if (fromVirtualKeyboard) {
                if (isImePlaceholder) {
                    // Android/IME soft keyboards emit key="Unidentified"/keyCode=229 on
                    // keydown and deliver actual text via `beforeinput` / `input`.
                    this.#lastVkKeydownWasIme = true;
                    return;
                }
                this.#lastVkKeydownWasIme = false;
            }
            if (preventScrollKeys.has(ke.code)) {
                ke.preventDefault();
            }
            this.#unlockAudio();
            const code = ke.code || "Unknown";
            const key = ke.key || "Unknown";
            const location = ke.location || 0;
            this.#heldKeys.set(`${code}:${location}`, { code, key, location });
            onInput({
                kind: "key_down",
                code,
                key,
                location,
            });
            // Exclude Ctrl+Alt (AltGr on European Windows/Linux keyboards) from shortcut modifiers
            // so AltGr characters (@, €, {, [, ], }, \, ~, ą, ć) emit text_input instead of shortcuts.
            const ctrlOrMeta = Boolean((ke.ctrlKey && !ke.altKey) || ke.metaKey);
            const controlCode = mapWebKeyToTextControl(
                key,
                code,
                ctrlOrMeta,
                Boolean(ke.shiftKey),
            );
            if (controlCode !== null) {
                onInput({ kind: "text_control", code: controlCode });
            } else if (
                ke.key &&
                Array.from(ke.key).length === 1 &&
                !ctrlOrMeta
            ) {
                // Use `Array.from(ke.key).length === 1` so surrogate-pair astral Unicode
                // characters (length 2 in UTF-16) emit their full codepoint cleanly.
                const cp = ke.key.codePointAt(0);
                if (cp !== undefined) {
                    onInput({ kind: "text_input", codepoint: cp });
                }
            }
            // Mirror stock Ruffle (`web/src/lib.rs`): when handling a real keydown on the
            // hidden `#virtual-keyboard` input (desktop/hardware keyboards), preventDefault
            // so the browser does not also insert the character into `input.value` and fire
            // a duplicate `input` event.
            if (fromVirtualKeyboard && controlCode !== TEXT_CONTROL_CODE.Paste) {
                ke.preventDefault();
            }
        };
        const handleKeyUp = (ke: KeyboardEvent, fromVirtualKeyboard: boolean): void => {
            if (
                fromVirtualKeyboard &&
                (ke.key === "Unidentified" ||
                    ke.key === "Process" ||
                    ke.keyCode === 229)
            ) {
                return;
            }
            const code = ke.code || "Unknown";
            const key = ke.key || "Unknown";
            const location = ke.location || 0;
            this.#heldKeys.delete(`${code}:${location}`);
            onInput({
                kind: "key_up",
                code,
                key,
                location,
            });
        };
        add(canvas, "keydown", (e) => handleKeyDown(e as KeyboardEvent, false));
        add(canvas, "keyup", (e) => handleKeyUp(e as KeyboardEvent, false));
        add(canvas, "focus", (e) => {
            const fe = e as FocusEvent;
            if (this.#virtualKeyboard && fe.relatedTarget === this.#virtualKeyboard) {
                return;
            }
            onInput({ kind: "focus_gained" });
        });
        add(canvas, "blur", (e) => {
            const fe = e as FocusEvent;
            if (this.#virtualKeyboard && fe.relatedTarget === this.#virtualKeyboard) {
                return;
            }
            this.releaseAllInputs();
            onInput({ kind: "focus_lost" });
        });
        const vk = this.#virtualKeyboard;
        if (vk) {
            add(vk, "keydown", (e) => handleKeyDown(e as KeyboardEvent, true));
            add(vk, "keyup", (e) => handleKeyUp(e as KeyboardEvent, true));
            add(vk, "beforeinput", (e) => {
                const ie = e as InputEvent;
                if (!this.#lastVkKeydownWasIme) {
                    return;
                }
                if (ie.inputType === "deleteContentBackward") {
                    this.#lastVkKeydownWasIme = false;
                    onInput({
                        kind: "key_down",
                        code: "Backspace",
                        key: "Backspace",
                        location: 0,
                    });
                    onInput({ kind: "text_control", code: TEXT_CONTROL_CODE.Backspace });
                    onInput({
                        kind: "key_up",
                        code: "Backspace",
                        key: "Backspace",
                        location: 0,
                    });
                } else if (ie.inputType === "deleteContentForward") {
                    this.#lastVkKeydownWasIme = false;
                    onInput({
                        kind: "key_down",
                        code: "Delete",
                        key: "Delete",
                        location: 0,
                    });
                    onInput({ kind: "text_control", code: TEXT_CONTROL_CODE.Delete });
                    onInput({
                        kind: "key_up",
                        code: "Delete",
                        key: "Delete",
                        location: 0,
                    });
                } else if (
                    ie.inputType === "insertLineBreak" ||
                    ie.inputType === "insertParagraph"
                ) {
                    this.#lastVkKeydownWasIme = false;
                    onInput({
                        kind: "key_down",
                        code: "Enter",
                        key: "Enter",
                        location: 0,
                    });
                    onInput({ kind: "text_control", code: TEXT_CONTROL_CODE.Enter });
                    onInput({
                        kind: "key_up",
                        code: "Enter",
                        key: "Enter",
                        location: 0,
                    });
                }
            });
            // Capture-phase `input` listener takes precedence over stock Ruffle's
            // `virtualKeyboardInput` (which dispatches to the host element instead of
            // deterministic input queueing) so Android/iOS soft keyboards emit clean
            // deterministic `key_down` + `text_input` + `key_up` events with no duplicates.
            add(
                vk,
                "input",
                (e) => {
                    e.stopImmediatePropagation();
                    this.#lastVkKeydownWasIme = false;
                    const value = vk.value;
                    if (value.length === 0) {
                        return;
                    }
                    this.#unlockAudio();
                    for (const ch of Array.from(value)) {
                        const cp = ch.codePointAt(0);
                        if (cp === undefined) {
                            continue;
                        }
                        if (ch === "\n" || ch === "\r") {
                            onInput({
                                kind: "key_down",
                                code: "Enter",
                                key: "Enter",
                                location: 0,
                            });
                            onInput({ kind: "text_control", code: TEXT_CONTROL_CODE.Enter });
                            onInput({
                                kind: "key_up",
                                code: "Enter",
                                key: "Enter",
                                location: 0,
                            });
                        } else {
                            onInput({
                                kind: "key_down",
                                code: "Unknown",
                                key: ch,
                                location: 0,
                            });
                            onInput({ kind: "text_input", codepoint: cp });
                            onInput({
                                kind: "key_up",
                                code: "Unknown",
                                key: ch,
                                location: 0,
                            });
                        }
                    }
                    vk.value = "";
                },
                { capture: true },
            );
            add(vk, "focus", (e) => {
                const fe = e as FocusEvent;
                if (fe.relatedTarget === canvas) {
                    return;
                }
                onInput({ kind: "focus_gained" });
            });
            add(vk, "blur", (e) => {
                const fe = e as FocusEvent;
                if (fe.relatedTarget === canvas) {
                    return;
                }
                this.releaseAllInputs();
                onInput({ kind: "focus_lost" });
            });
        }
        this.#metricsMeasured = false;
        this.#measureCanvasMetrics();
        if (typeof ResizeObserver === "function") {
            try {
                const ro = new ResizeObserver(() => {
                    this.#refreshCanvasMetricsAndRePresent();
                });
                ro.observe(canvas);
                this.#cleanupListeners.push(() => ro.disconnect());
            } catch {
                // Ignore in non-DOM test mocks where canvas is not an Element
            }
        }
        if (typeof window !== "undefined") {
            add(window, "resize", () => {
                this.#refreshCanvasMetricsAndRePresent();
            });
            add(window, "blur", () => {
                this.releaseAllInputs();
            });
        }
        if (typeof document !== "undefined") {
            add(document, "visibilitychange", () => {
                if (document.hidden) {
                    this.releaseAllInputs();
                }
            });
        }
    }

    getHeldInputs(): HeldInputsSnapshot {
        return {
            keys: Array.from(this.#heldKeys.values()).map((k) => ({ ...k })),
            mouseButtons: Array.from(this.#heldMouseButtons.values()).sort(
                (a, b) => a - b,
            ),
        };
    }

    /**
     * Silently clears tracked held keys and mouse buttons without emitting synthetic
     * `key_up` / `mouse_up` events (used during rewind / replay takeover transitions
     * so stale browser key releases are not injected onto the first resumed frame).
     */
    clearHeldInputs(): void {
        this.#heldKeys.clear();
        this.#heldMouseButtons.clear();
    }

    releaseAllInputs(): void {
        const emit = this.#onInput;
        if (this.#heldKeys.size > 0) {
            const held = Array.from(this.#heldKeys.values());
            this.#heldKeys.clear();
            if (emit) {
                for (const k of held) {
                    emit({
                        kind: "key_up",
                        code: k.code,
                        key: k.key,
                        location: k.location,
                    });
                }
            }
        }
        if (this.#heldMouseButtons.size > 0) {
            const buttons = Array.from(this.#heldMouseButtons.values()).sort(
                (a, b) => a - b,
            );
            this.#heldMouseButtons.clear();
            if (emit) {
                const [x, y] = this.#lastMousePos;
                for (const button of buttons) {
                    emit({ kind: "mouse_up", x, y, button });
                }
            }
        }
    }

    detachCanvas(): void {
        this.releaseAllInputs();
        for (const fn of this.#cleanupListeners) {
            fn();
        }
        this.#cleanupListeners = [];
        this.#onInput = null;
        this.#canvas = null;
        this.#lastAppliedCursor = null;
        this.#ctx = null;
        this.#gpuPresenter = null;
        this.#virtualKeyboard = null;
        this.#virtualKeyboardOpen = false;
        this.#lastVirtualKeyboardSeq = 0;
        this.#lastVkKeydownWasIme = false;
        this.#backingWidth = this.#stageWidth;
        this.#backingHeight = this.#stageHeight;
        this.#renderScale = 1;
        this.#cssWidth = 0;
        this.#cssHeight = 0;
        this.#cssObjectFit = "contain";
        this.#metricsMeasured = false;
    }

    getVolume(): number {
        return this.#volume;
    }

    setVolume(volume: number): void {
        this.#volume = Math.max(0, Math.min(1, volume));
        if (this.#audioGain) {
            this.#audioGain.gain.value = this.#volume;
        }
    }

    #applyCursorFromMeta(
        mouseVisible?: boolean | undefined,
        mouseCursor?: number | undefined,
    ): void {
        const canvas = this.#canvas;
        if (!canvas || !canvas.style) {
            return;
        }
        if (mouseVisible === undefined && mouseCursor === undefined) {
            return;
        }
        let nextCursor = "default";
        if (mouseVisible === false) {
            nextCursor = "none";
        } else {
            switch (mouseCursor ?? 0) {
                case 1:
                    nextCursor = "pointer";
                    break;
                case 2:
                    nextCursor = "text";
                    break;
                case 3:
                    nextCursor = "grab";
                    break;
                default:
                    nextCursor = "default";
                    break;
            }
        }
        if (nextCursor !== this.#lastAppliedCursor) {
            canvas.style.cursor = nextCursor;
            this.#lastAppliedCursor = nextCursor;
        }
    }

    #invalidateTintCacheForBitmap(bitmapId: number): void {
        this.#clampedBitmaps.delete(bitmapId);
        if (this.#tintCache.size === 0) {
            return;
        }
        for (const [key, id] of this.#tintCacheIds.entries()) {
            if (id === bitmapId) {
                this.#tintCache.delete(key);
                this.#tintCacheIds.delete(key);
            }
        }
    }

    clearResources(): void {
        if (this.#remoteObserver) {
            this.#remoteObserver({ op: "clear" });
        }
        this.#gpuPresenter?.clear_resources();
        this.#shapes.clear();
        this.#bitmaps.clear();
        this.#vectorCaches.clear();
        this.#hiDpiCacheBitmaps.clear();
        this.#clampedBitmaps.clear();
        this.#shapesSnapshotCache = null;
        this.#bitmapsSnapshotCache = null;
        this.#vectorCachesSnapshotCache = null;
        this.#tintCache.clear();
        this.#tintCacheIds.clear();
        this.#lastPacket = null;
        this.#lastDecodedCanvasFrame = null;
        this.#lastAppliedCursor = null;
        this.#lastFrameDigests = null;
        this.#nextAudioTime = 0;
        if (this.#audioWorkletNode && this.#audioWorkletReady) {
            try {
                this.#audioWorkletNode.port.postMessage({ type: "reset" });
            } catch {
                // Ignore if port closed
            }
        }
    }

    getLastFrameDigests(): FrameDigests | null {
        return this.#lastFrameDigests ? { ...this.#lastFrameDigests } : null;
    }

    snapshotResources(): BridgeResourceSnapshot {
        if (this.#remoteObserver) {
            const remoteSnapshotId = this.#nextRemoteSnapshotId++;
            this.#remoteObserver({ op: "snapshot", id: remoteSnapshotId });
            return {
                shapes: new Map(),
                bitmaps: new Map(),
                vectorCaches: new Map(),
                remoteSnapshotId,
                lastPacket: null,
                lastFrameDigests: null,
            };
        }
        if (!this.#shapesSnapshotCache) {
            this.#shapesSnapshotCache = new Map(this.#shapes);
        }
        if (!this.#bitmapsSnapshotCache) {
            this.#bitmapsSnapshotCache = new Map(this.#bitmaps);
            for (const canvas of this.#bitmaps.values()) {
                this.#snapshottedBitmaps.add(canvas);
            }
        }
        if (!this.#vectorCachesSnapshotCache) {
            this.#vectorCachesSnapshotCache = new Map(this.#vectorCaches);
        }
        const gpuSnapshotId = this.#gpuPresenter
            ? this.#gpuPresenter.snapshot_resources()
            : undefined;
        return {
            shapes: this.#shapesSnapshotCache,
            bitmaps: this.#bitmapsSnapshotCache,
            vectorCaches: this.#vectorCachesSnapshotCache,
            ...(gpuSnapshotId !== undefined ? { gpuSnapshotId } : {}),
            lastPacket: this.#lastPacket,
            lastFrameDigests: this.#lastFrameDigests
                ? { ...this.#lastFrameDigests }
                : null,
        };
    }

    pinResourceSnapshot(
        snapshot: BridgeResourceSnapshot | null | undefined,
    ): void {
        if (!snapshot) {
            return;
        }
        if (this.#remoteObserver && snapshot.remoteSnapshotId !== undefined) {
            this.#remoteObserver({
                op: "pinSnapshot",
                id: snapshot.remoteSnapshotId,
            });
            return;
        }
        if (
            this.#gpuPresenter &&
            snapshot.gpuSnapshotId !== undefined &&
            typeof this.#gpuPresenter.pin_snapshot === "function"
        ) {
            this.#gpuPresenter.pin_snapshot(snapshot.gpuSnapshotId);
        }
    }

    /**
     * Restores host renderer resources from a snapshot.
     * Returns `false` if the GPU presenter evicted `snapshot.gpuSnapshotId`, after clearing
     * stale GPU resources so the caller can rehydrate via `vm.post_restore_sync()`.
     */
    restoreResources(snapshot: BridgeResourceSnapshot): boolean {
        if (this.#remoteObserver && snapshot.remoteSnapshotId !== undefined) {
            this.#remoteObserver({
                op: "restore",
                id: snapshot.remoteSnapshotId,
            });
            return true;
        }
        let gpuRestored = true;
        if (this.#gpuPresenter && snapshot.gpuSnapshotId !== undefined) {
            gpuRestored = Boolean(
                this.#gpuPresenter.restore_resources(snapshot.gpuSnapshotId),
            );
            if (!gpuRestored) {
                this.#gpuPresenter.clear_resources();
            }
        }
        this.#shapes = new Map(snapshot.shapes);
        this.#bitmaps = new Map(snapshot.bitmaps);
        this.#vectorCaches = snapshot.vectorCaches
            ? new Map(snapshot.vectorCaches)
            : new Map();
        for (const [id, entry] of this.#hiDpiCacheBitmaps) {
            if (this.#vectorCaches.get(id) !== entry.vcRef) {
                this.#hiDpiCacheBitmaps.delete(id);
            }
        }
        this.#clampedBitmaps.clear();
        this.#shapesSnapshotCache = snapshot.shapes;
        this.#bitmapsSnapshotCache = snapshot.bitmaps;
        this.#vectorCachesSnapshotCache = snapshot.vectorCaches ?? null;
        this.#tintCache.clear();
        this.#tintCacheIds.clear();
        this.#lastPacket = snapshot.lastPacket;
        this.#lastFrameDigests = snapshot.lastFrameDigests
            ? { ...snapshot.lastFrameDigests }
            : null;
        return gpuRestored;
    }

    setTransparent(transparent: boolean): void {
        this.#isTransparent = Boolean(transparent);
        this.#gpuPresenter?.set_transparent?.(this.#isTransparent);
    }

    setAudioFps(fps: number): void {
        if (Number.isFinite(fps) && fps > 0) {
            this.#silentAudioFps = fps;
        }
    }

    /** Flushes queued WebAudio / AudioWorklet samples on pause, seek, rewind, or rollback. */
    resetAudio(): void {
        if (this.#remoteObserver) {
            this.#remoteObserver({ op: "resetAudio" });
            return;
        }
        this.#nextAudioTime = 0;
        this.#workletHasAudio = false;
        this.#silentAudioSampleAccum = 0;
        if (this.#audioWorkletNode) {
            try {
                this.#audioWorkletNode.port.postMessage({ type: "reset" });
            } catch {
                // Ignore if AudioWorklet port is already closed
            }
        }
    }

    releaseResourceSnapshot(
        snapshot: BridgeResourceSnapshot | null | undefined,
    ): void {
        if (!snapshot) {
            return;
        }
        if (this.#remoteObserver && snapshot.remoteSnapshotId !== undefined) {
            this.#remoteObserver({
                op: "releaseSnapshot",
                id: snapshot.remoteSnapshotId,
            });
            return;
        }
        if (
            this.#gpuPresenter &&
            snapshot.gpuSnapshotId !== undefined &&
            typeof this.#gpuPresenter.release_snapshot === "function"
        ) {
            this.#gpuPresenter.release_snapshot(snapshot.gpuSnapshotId);
        }
    }

    #drawCanvas2dFrame(frame: {
        width: number;
        height: number;
        clear: ProxyColor;
        commands: ProxyCommand[];
    }): void {
        if (!this.#canvas || !this.#ctx) {
            return;
        }
        const backing = this.#computeBackingSize(frame.width, frame.height);
        this.#backingWidth = backing.width;
        this.#backingHeight = backing.height;
        this.#renderScale = backing.scale;
        if (
            this.#canvas.width !== backing.width ||
            this.#canvas.height !== backing.height
        ) {
            this.#canvas.width = backing.width;
            this.#canvas.height = backing.height;
        }
        const ctx = this.#ctx;
        const sx = frame.width > 0 ? backing.width / frame.width : 1;
        const sy = frame.height > 0 ? backing.height / frame.height : 1;
        ctx.save();
        ctx.setTransform(sx, 0, 0, sy, 0, 0);
        if ("imageSmoothingQuality" in ctx) {
            ctx.imageSmoothingQuality = "high";
        }
        if (this.#isTransparent) {
            ctx.clearRect(0, 0, frame.width, frame.height);
        } else {
            ctx.fillStyle = rgbaCss(frame.clear);
            ctx.fillRect(0, 0, frame.width, frame.height);
        }
        this.#execCommands(ctx, frame.commands);
        ctx.restore();
    }

    rePresentLastPacket(): void {
        if (this.#remoteObserver) {
            this.#remoteObserver({ op: "rePresentLast" });
            return;
        }
        const gpuPresenter = this.#gpuPresenter;
        if (
            gpuPresenter !== null &&
            this.#canvas !== null &&
            this.#stageWidth > 0 &&
            this.#stageHeight > 0 &&
            typeof gpuPresenter.re_present_last_frame === "function"
        ) {
            const backing = this.#computeBackingSize(
                this.#stageWidth,
                this.#stageHeight,
            );
            this.#backingWidth = backing.width;
            this.#backingHeight = backing.height;
            this.#renderScale = backing.scale;
            if (
                gpuPresenter.re_present_last_frame(backing.width, backing.height)
            ) {
                return;
            }
        }
        if (gpuPresenter === null && this.#lastDecodedCanvasFrame) {
            this.#drawCanvas2dFrame(this.#lastDecodedCanvasFrame);
            return;
        }
        if (this.#lastPacket && this.#lastPacket.byteLength > 0) {
            this.presentPacket(this.#lastPacket, { playAudio: false });
        }
    }

    get resourceCounts(): { shapes: number; bitmaps: number } {
        return { shapes: this.#shapes.size, bitmaps: this.#bitmaps.size };
    }

    #measureCanvasMetrics(): void {
        const canvas = this.#canvas;
        if (!canvas || typeof canvas.getBoundingClientRect !== "function") {
            this.#cssWidth = 0;
            this.#cssHeight = 0;
            this.#cssObjectFit = "contain";
            this.#metricsMeasured = true;
            return;
        }
        const rect = canvas.getBoundingClientRect();
        let padX = 0;
        let padY = 0;
        let objectFit = "contain";
        if (
            typeof getComputedStyle === "function" &&
            typeof Element !== "undefined" &&
            canvas instanceof Element
        ) {
            const cs = getComputedStyle(canvas);
            objectFit = cs.objectFit || "contain";
            const parsePx = (v: string | undefined): number => {
                const n = v ? Number.parseFloat(v) : 0;
                return Number.isFinite(n) ? n : 0;
            };
            padX =
                parsePx(cs.borderLeftWidth) +
                parsePx(cs.borderRightWidth) +
                parsePx(cs.paddingLeft) +
                parsePx(cs.paddingRight);
            padY =
                parsePx(cs.borderTopWidth) +
                parsePx(cs.borderBottomWidth) +
                parsePx(cs.paddingTop) +
                parsePx(cs.paddingBottom);
        } else if (
            canvas.style &&
            typeof canvas.style.objectFit === "string" &&
            canvas.style.objectFit
        ) {
            objectFit = canvas.style.objectFit;
        }
        this.#cssWidth = Math.max(0, (rect.width || 0) - padX);
        this.#cssHeight = Math.max(0, (rect.height || 0) - padY);
        this.#cssObjectFit = objectFit;
        this.#metricsMeasured = true;
    }

    #computeBackingSize(
        stageWidth: number,
        stageHeight: number,
    ): { width: number; height: number; scale: number } {
        if (stageWidth <= 0 || stageHeight <= 0 || !this.#canvas) {
            return {
                width: Math.max(0, stageWidth),
                height: Math.max(0, stageHeight),
                scale: 1,
            };
        }
        if (!this.#metricsMeasured || this.#cssWidth <= 0 || this.#cssHeight <= 0) {
            this.#measureCanvasMetrics();
        }
        if (this.#cssWidth <= 0 || this.#cssHeight <= 0) {
            return { width: stageWidth, height: stageHeight, scale: 1 };
        }
        const sxCss = this.#cssWidth / stageWidth;
        const syCss = this.#cssHeight / stageHeight;
        let cssScale: number;
        switch (this.#cssObjectFit) {
            case "cover":
            case "fill":
                cssScale = Math.max(sxCss, syCss);
                break;
            case "none":
                cssScale = 1;
                break;
            case "scale-down":
                cssScale = Math.min(1, sxCss, syCss);
                break;
            default:
                cssScale = Math.min(sxCss, syCss);
                break;
        }
        const rawDpr =
            typeof window !== "undefined" &&
            typeof window.devicePixelRatio === "number" &&
            Number.isFinite(window.devicePixelRatio) &&
            window.devicePixelRatio > 0
                ? window.devicePixelRatio
                : 1;
        const dpr = Math.min(rawDpr, MAX_DEVICE_PIXEL_RATIO);
        let scale = cssScale * dpr;
        if (!Number.isFinite(scale) || scale <= 0) {
            return { width: stageWidth, height: stageHeight, scale: 1 };
        }
        const maxDim = Math.max(stageWidth, stageHeight);
        const maxBackingDim =
            this.#gpuPresenter !== null
                ? MAX_GPU_BACKING_DIMENSION
                : MAX_BACKING_DIMENSION;
        const dimCap = maxBackingDim / maxDim;
        scale = Math.max(
            0.25,
            Math.min(scale, MAX_RENDER_SCALE, Math.max(0.25, dimCap)),
        );
        const width = Math.max(1, Math.round(stageWidth * scale));
        const height = Math.max(1, Math.round(stageHeight * scale));
        return { width, height, scale: width / stageWidth };
    }

    #refreshCanvasMetricsAndRePresent(): void {
        this.#metricsMeasured = false;
        if (
            !this.#canvas ||
            !this.#lastPacket ||
            this.#stageWidth <= 0 ||
            this.#stageHeight <= 0
        ) {
            return;
        }
        const next = this.#computeBackingSize(this.#stageWidth, this.#stageHeight);
        if (next.width !== this.#backingWidth || next.height !== this.#backingHeight) {
            this.rePresentLastPacket();
        }
    }

    presentPacket(
        packetBytes: Uint8Array,
        options?: { drawCanvas?: boolean | undefined; playAudio?: boolean | undefined },
    ): DecodedFramePacket {
        const drawCanvas = options?.drawCanvas ?? true;
        const playAudio = options?.playAudio ?? true;
        if (this.#remoteObserver) {
            this.#remoteObserver({
                op: "present",
                packet: packetBytes,
                drawCanvas,
                playAudio,
            });
            return {
                width: this.#stageWidth,
                height: this.#stageHeight,
                clear: { r: 0, g: 0, b: 0, a: 0 },
                frameIndex: 0,
                renderDigest: 0n,
                audioDigest: 0n,
                freedShapeIds: [],
                freedBitmapIds: [],
                dirtyShapes: [],
                dirtyBitmaps: [],
                dirtyBitmapRects: [],
                commands: [],
                pcmInterleaved: new Float32Array(0),
                dirtyVectorCaches: [],
            };
        }
        const gpuPresenter = this.#gpuPresenter;
        if (gpuPresenter !== null) {
            const wantPcm =
                playAudio &&
                this.#volume > 0 &&
                this.#audioCtx !== null &&
                this.#audioCtx.state === "running";
            const meta = decodeFramePacketMetaAndPcm(packetBytes, wantPcm);
            if (meta.isAudioOnly) {
                if (wantPcm) {
                    if (meta.pcmInterleaved.length > 0) {
                        this.#playPcm(meta.pcmInterleaved);
                    } else {
                        this.#postWorkletSilence(this.#expectedSilentFrameCount());
                    }
                }
                return {
                    width: meta.width,
                    height: meta.height,
                    clear: meta.clear,
                    frameIndex: meta.frameIndex,
                    renderDigest: meta.renderDigest,
                    audioDigest: meta.audioDigest,
                    freedShapeIds: [],
                    freedBitmapIds: [],
                    dirtyShapes: [],
                    dirtyBitmaps: [],
                    dirtyBitmapRects: [],
                    commands: [],
                    pcmInterleaved: meta.pcmInterleaved,
                    dirtyVectorCaches: [],
                    stageQuality: meta.stageQuality,
                    mouseVisible: meta.mouseVisible,
                    mouseCursor: meta.mouseCursor,
                    isAudioOnly: true,
                };
            }
            if (drawCanvas) {
                this.#lastPacket = packetBytes;
            }
            this.#stageWidth = meta.width;
            this.#stageHeight = meta.height;
            this.#lastFrameDigests = {
                frameIndex: meta.frameIndex,
                renderDigest: formatHex64(meta.renderDigest),
                audioDigest: formatHex64(meta.audioDigest),
            };
            const shouldDrawGpu = drawCanvas && this.#canvas !== null;
            const backing = shouldDrawGpu
                ? this.#computeBackingSize(meta.width, meta.height)
                : {
                      width: Math.max(1, meta.width),
                      height: Math.max(1, meta.height),
                      scale: this.#renderScale,
                  };
            if (shouldDrawGpu) {
                this.#backingWidth = backing.width;
                this.#backingHeight = backing.height;
                this.#renderScale = backing.scale;
                this.#applyCursorFromMeta(meta.mouseVisible, meta.mouseCursor);
            }
            gpuPresenter.present_packet(
                packetBytes,
                backing.width,
                backing.height,
                shouldDrawGpu,
            );
            if (wantPcm) {
                if (meta.pcmInterleaved.length > 0) {
                    this.#playPcm(meta.pcmInterleaved);
                } else {
                    this.#postWorkletSilence(this.#expectedSilentFrameCount());
                }
            }
            return {
                width: meta.width,
                height: meta.height,
                clear: meta.clear,
                frameIndex: meta.frameIndex,
                renderDigest: meta.renderDigest,
                audioDigest: meta.audioDigest,
                freedShapeIds: [],
                freedBitmapIds: [],
                dirtyShapes: [],
                dirtyBitmaps: [],
                dirtyBitmapRects: [],
                commands: [],
                pcmInterleaved: meta.pcmInterleaved,
                dirtyVectorCaches: [],
                stageQuality: meta.stageQuality,
                mouseVisible: meta.mouseVisible,
                mouseCursor: meta.mouseCursor,
                isAudioOnly: false,
            };
        }

        const quickMeta = decodeFramePacketMetaAndPcm(
            packetBytes,
            playAudio &&
                this.#volume > 0 &&
                this.#audioCtx !== null &&
                this.#audioCtx.state === "running",
        );
        if (quickMeta.isAudioOnly) {
            if (
                playAudio &&
                quickMeta.pcmInterleaved.length > 0 &&
                this.#volume > 0
            ) {
                this.#playPcm(quickMeta.pcmInterleaved);
            }
            return {
                width: quickMeta.width,
                height: quickMeta.height,
                clear: quickMeta.clear,
                frameIndex: quickMeta.frameIndex,
                renderDigest: quickMeta.renderDigest,
                audioDigest: quickMeta.audioDigest,
                freedShapeIds: [],
                freedBitmapIds: [],
                dirtyShapes: [],
                dirtyBitmaps: [],
                dirtyBitmapRects: [],
                commands: [],
                pcmInterleaved: quickMeta.pcmInterleaved,
                dirtyVectorCaches: [],
                stageQuality: quickMeta.stageQuality,
                mouseVisible: quickMeta.mouseVisible,
                mouseCursor: quickMeta.mouseCursor,
                isAudioOnly: true,
            };
        }
        if (drawCanvas) {
            this.#lastPacket = packetBytes;
        }
        const shouldRenderCanvas2d =
            drawCanvas && this.#canvas !== null && this.#ctx !== null;
        const packet = decodeFramePacket(packetBytes, {
            skipCommands: !shouldRenderCanvas2d,
            skipCch1: false,
        });
        this.#stageWidth = packet.width;
        this.#stageHeight = packet.height;
        this.#lastFrameDigests = {
            frameIndex: packet.frameIndex,
            renderDigest: formatHex64(packet.renderDigest),
            audioDigest: formatHex64(packet.audioDigest),
        };

        {
            if (packet.freedShapeIds.length > 0 || packet.dirtyShapes.length > 0) {
                this.#shapesSnapshotCache = null;
                for (const id of packet.freedShapeIds) {
                    this.#shapes.delete(id);
                }
                for (const shape of packet.dirtyShapes) {
                    this.#shapes.set(shape.id, shape);
                }
            }
            if (
                packet.freedBitmapIds.length > 0 ||
                packet.dirtyBitmaps.length > 0 ||
                packet.dirtyBitmapRects.length > 0 ||
                packet.dirtyVectorCaches.length > 0
            ) {
                this.#bitmapsSnapshotCache = null;
                this.#vectorCachesSnapshotCache = null;
                const uploadedRasterBitmapIds = new Set<number>();
                for (const id of packet.freedBitmapIds) {
                    this.#bitmaps.delete(id);
                    this.#vectorCaches.delete(id);
                    this.#hiDpiCacheBitmaps.delete(id);
                    this.#clampedBitmaps.delete(id);
                    this.#invalidateTintCacheForBitmap(id);
                }
                for (const bmp of packet.dirtyBitmaps) {
                    this.#vectorCaches.delete(bmp.id);
                    this.#hiDpiCacheBitmaps.delete(bmp.id);
                    this.#clampedBitmaps.delete(bmp.id);
                    this.#invalidateTintCacheForBitmap(bmp.id);
                    if (
                        typeof document !== "undefined" &&
                        bmp.width > 0 &&
                        bmp.height > 0
                    ) {
                        const off = document.createElement("canvas");
                        off.width = bmp.width;
                        off.height = bmp.height;
                        const expectedBytes = bmp.width * bmp.height * 4;
                        if (bmp.rgba.byteLength === expectedBytes) {
                            const octx = off.getContext("2d");
                            if (octx && typeof ImageData !== "undefined") {
                                const straight = unpremultiplyRgba(bmp.rgba);
                                octx.putImageData(
                                    new ImageData(straight, bmp.width, bmp.height),
                                    0,
                                    0,
                                );
                            }
                            uploadedRasterBitmapIds.add(bmp.id);
                        }
                        this.#bitmaps.set(bmp.id, off);
                    }
                }
                for (const rect of packet.dirtyBitmapRects) {
                    const expectedBytes = rect.width * rect.height * 4;
                    if (
                        rect.width <= 0 ||
                        rect.height <= 0 ||
                        rect.rgba.byteLength !== expectedBytes ||
                        typeof document === "undefined"
                    ) {
                        continue;
                    }
                    let off = this.#bitmaps.get(rect.id);
                    if (!off) {
                        continue;
                    }
                    this.#vectorCaches.delete(rect.id);
                    this.#hiDpiCacheBitmaps.delete(rect.id);
                    this.#clampedBitmaps.delete(rect.id);
                    this.#invalidateTintCacheForBitmap(rect.id);
                    if (this.#snapshottedBitmaps.has(off)) {
                        const copy = document.createElement("canvas");
                        copy.width = off.width;
                        copy.height = off.height;
                        const cctx = copy.getContext("2d");
                        if (cctx) {
                            cctx.drawImage(off, 0, 0);
                        }
                        this.#bitmaps.set(rect.id, copy);
                        off = copy;
                    }
                    const octx = off.getContext("2d");
                    if (octx && typeof ImageData !== "undefined") {
                        const straight = unpremultiplyRgba(rect.rgba);
                        octx.putImageData(
                            new ImageData(straight, rect.width, rect.height),
                            rect.x,
                            rect.y,
                        );
                    }
                }
                for (const vc of packet.dirtyVectorCaches) {
                    // When CCH1 arrives without a pre-rasterized 1x SoftCanvas bitmap in the
                    // same packet, drop any stale raster entry so Canvas2D renders CCH1 cleanly
                    // at both 1x and HiDPI scales.
                    if (!uploadedRasterBitmapIds.has(vc.id)) {
                        this.#bitmaps.delete(vc.id);
                    }
                    this.#vectorCaches.set(vc.id, vc);
                    this.#hiDpiCacheBitmaps.delete(vc.id);
                    this.#clampedBitmaps.delete(vc.id);
                    this.#invalidateTintCacheForBitmap(vc.id);
                }
            }

            if (drawCanvas && this.#canvas && this.#ctx) {
                this.#applyCursorFromMeta(
                    packet.mouseVisible,
                    packet.mouseCursor,
                );
                const frameCache = {
                    width: packet.width,
                    height: packet.height,
                    clear: packet.clear,
                    commands: packet.commands,
                };
                this.#lastDecodedCanvasFrame = frameCache;
                this.#drawCanvas2dFrame(frameCache);
            }
        }

        if (playAudio && this.#volume > 0) {
            if (packet.pcmInterleaved.length > 0) {
                this.#playPcm(packet.pcmInterleaved);
            } else if (this.#audioCtx && this.#audioCtx.state === "running") {
                this.#postWorkletSilence(this.#expectedSilentFrameCount());
            }
        }

        return packet;
    }

    #getOrCreateTintedCanvas(
        bitmapId: number,
        bmp: HTMLCanvasElement,
        sx: number,
        sy: number,
        rw: number,
        rh: number,
        ct: ProxyColorTransform,
    ): HTMLCanvasElement | null {
        const key = `${bitmapId}:${sx},${sy},${rw},${rh}:${Math.round(ct.r_mul * 256)},${Math.round(ct.g_mul * 256)},${Math.round(ct.b_mul * 256)},${Math.round(ct.a_mul * 256)},${ct.r_add},${ct.g_add},${ct.b_add},${ct.a_add}`;
        const cached = this.#tintCache.get(key);
        if (cached) {
            // Refresh LRU recency
            this.#tintCache.delete(key);
            this.#tintCache.set(key, cached);
            return cached;
        }
        const off = document.createElement("canvas");
        off.width = rw;
        off.height = rh;
        const sctx = off.getContext("2d", { willReadFrequently: true });
        if (!sctx) {
            return null;
        }
        sctx.drawImage(bmp, sx, sy, rw, rh, 0, 0, rw, rh);
        const img = sctx.getImageData(0, 0, rw, rh);
        const d = img.data;
        const { r_mul, g_mul, b_mul, a_mul, r_add, g_add, b_add, a_add } = ct;
        for (let i = 0; i < d.length; i += 4) {
            d[i] = clampByte(d[i]! * r_mul + r_add);
            d[i + 1] = clampByte(d[i + 1]! * g_mul + g_add);
            d[i + 2] = clampByte(d[i + 2]! * b_mul + b_add);
            d[i + 3] = clampByte(d[i + 3]! * a_mul + a_add);
        }
        sctx.putImageData(img, 0, 0);
        if (this.#tintCache.size >= MAX_TINT_CACHE_ENTRIES) {
            const oldest = this.#tintCache.keys().next().value;
            if (oldest !== undefined) {
                this.#tintCache.delete(oldest);
                this.#tintCacheIds.delete(oldest);
            }
        }
        this.#tintCache.set(key, off);
        this.#tintCacheIds.set(key, bitmapId);
        return off;
    }

    #getOrRasterizeVectorCache(
        bitmapId: number,
        scale: number,
        alphaMaskDepth = 0,
    ): { canvas: HTMLCanvasElement; logicalWidth: number; logicalHeight: number } | null {
        const vc = this.#vectorCaches.get(bitmapId);
        if (
            !vc ||
            vc.width <= 0 ||
            vc.height <= 0 ||
            typeof document === "undefined" ||
            this.#vectorCacheDepth >= 4
        ) {
            return null;
        }
        const quantized = Math.max(
            1,
            Math.min(MAX_RENDER_SCALE, Math.round(scale * 4) / 4),
        );
        const maxDim = Math.max(vc.width, vc.height);
        const effScale = Math.min(quantized, Math.max(1, MAX_BACKING_DIMENSION / maxDim));
        // At 1x logical scale, SoftCanvas has already pre-rasterized and filtered this bitmap
        // in compiled WASM, so skip redundant Canvas2D + JS filter work when the 1x bitmap exists.
        if (effScale <= 1.001 && this.#bitmaps.has(bitmapId)) {
            return null;
        }
        const cached = this.#hiDpiCacheBitmaps.get(bitmapId);
        if (cached && cached.vcRef === vc && Math.abs(cached.scale - effScale) < 1e-3) {
            return {
                canvas: cached.canvas,
                logicalWidth: vc.width,
                logicalHeight: vc.height,
            };
        }
        const hiW = Math.max(1, Math.round(vc.width * effScale));
        const hiH = Math.max(1, Math.round(vc.height * effScale));
        const sx = hiW / vc.width;
        const sy = hiH / vc.height;
        const off = document.createElement("canvas");
        off.width = hiW;
        off.height = hiH;
        const octx = off.getContext("2d", {
            willReadFrequently: vc.filters.length > 0,
        });
        if (!octx) {
            return null;
        }

        const prevBackingW = this.#backingWidth;
        const prevBackingH = this.#backingHeight;
        const prevRenderScale = this.#renderScale;
        const prevStageW = this.#stageWidth;
        const prevStageH = this.#stageHeight;
        this.#vectorCacheDepth++;
        this.#stageWidth = vc.width;
        this.#stageHeight = vc.height;
        this.#backingWidth = hiW;
        this.#backingHeight = hiH;
        this.#renderScale = sx;
        try {
            octx.save();
            octx.setTransform(sx, 0, 0, sy, 0, 0);
            if ("imageSmoothingQuality" in octx) {
                octx.imageSmoothingQuality = "high";
            }
            if (vc.clear.a > 0) {
                octx.fillStyle = rgbaCss(vc.clear);
                octx.fillRect(0, 0, vc.width, vc.height);
            }
            this.#execCommands(octx, vc.commands, alphaMaskDepth);
            octx.restore();
        } finally {
            this.#vectorCacheDepth--;
            this.#stageWidth = prevStageW;
            this.#stageHeight = prevStageH;
            this.#backingWidth = prevBackingW;
            this.#backingHeight = prevBackingH;
            this.#renderScale = prevRenderScale;
        }

        if (
            vc.filters.length > 0 &&
            typeof octx.getImageData === "function" &&
            typeof octx.putImageData === "function"
        ) {
            const img = octx.getImageData(0, 0, hiW, hiH);
            applyFiltersToStraightRgba(
                hiW,
                hiH,
                img.data,
                vc.filters,
                sx,
                sy,
                (mapId) => {
                    const vcResolved = this.#getOrRasterizeVectorCache(
                        mapId,
                        sx,
                        alphaMaskDepth + 1,
                    );
                    const bmpCanvas = vcResolved
                        ? vcResolved.canvas
                        : this.#bitmaps.get(mapId);
                    if (!bmpCanvas) {
                        return null;
                    }
                    const logicalWidth = vcResolved
                        ? vcResolved.logicalWidth
                        : bmpCanvas.width;
                    const logicalHeight = vcResolved
                        ? vcResolved.logicalHeight
                        : bmpCanvas.height;
                    const mctx = bmpCanvas.getContext("2d", {
                        willReadFrequently: true,
                    });
                    if (!mctx || typeof mctx.getImageData !== "function") {
                        return null;
                    }
                    const mw = bmpCanvas.width;
                    const mh = bmpCanvas.height;
                    if (mw <= 0 || mh <= 0) {
                        return null;
                    }
                    const mImg = mctx.getImageData(0, 0, mw, mh);
                    return {
                        width: mw,
                        height: mh,
                        data: mImg.data,
                        scaleX: logicalWidth > 0 ? mw / logicalWidth : 1,
                        scaleY: logicalHeight > 0 ? mh / logicalHeight : 1,
                    };
                },
            );
            octx.putImageData(img, 0, 0);
        }

        this.#hiDpiCacheBitmaps.set(bitmapId, { canvas: off, scale: effScale, vcRef: vc });
        this.#invalidateTintCacheForBitmap(bitmapId);
        return {
            canvas: off,
            logicalWidth: vc.width,
            logicalHeight: vc.height,
        };
    }

    #drawTintedBitmap(
        ctx: CanvasRenderingContext2D,
        bitmapId: number,
        bmp: HTMLCanvasElement,
        sx: number,
        sy: number,
        rw: number,
        rh: number,
        ct: ProxyColorTransform,
        dstW: number = rw,
        dstH: number = rh,
    ): void {
        if (
            typeof document === "undefined" ||
            rw <= 0 ||
            rh <= 0 ||
            dstW <= 0 ||
            dstH <= 0 ||
            !hasRgbOrAdditiveTransform(ct)
        ) {
            if (ct.a_mul !== 1) {
                ctx.globalAlpha *= Math.max(0, Math.min(1, ct.a_mul));
            }
            ctx.drawImage(bmp, sx, sy, rw, rh, 0, 0, dstW, dstH);
            return;
        }
        const intSx = Math.round(sx);
        const intSy = Math.round(sy);
        const intRw = Math.max(1, Math.round(rw));
        const intRh = Math.max(1, Math.round(rh));
        const tinted = this.#getOrCreateTintedCanvas(
            bitmapId,
            bmp,
            intSx,
            intSy,
            intRw,
            intRh,
            ct,
        );
        if (!tinted) {
            ctx.globalAlpha *= Math.max(0, Math.min(1, ct.a_mul));
            ctx.drawImage(bmp, sx, sy, rw, rh, 0, 0, dstW, dstH);
            return;
        }
        ctx.drawImage(tinted, 0, 0, dstW, dstH);
    }

    #execCommands(ctx: CanvasRenderingContext2D, commands: ProxyCommand[], alphaMaskDepth = 0): void {
        const maskStack: Array<"capturing" | "active" | "clearing" | "suppressed"> = [];
        for (const cmd of commands) {
            const topMask = maskStack[maskStack.length - 1];
            const isSuppressed =
                topMask === "clearing" || topMask === "suppressed";
            const capturingMask = topMask === "capturing";
            switch (cmd.cmd) {
                case "push_mask":
                    if (isSuppressed || capturingMask) {
                        maskStack.push("suppressed");
                    } else {
                        ctx.save();
                        ctx.beginPath();
                        maskStack.push("capturing");
                    }
                    break;
                case "activate_mask":
                    if (topMask === "capturing") {
                        ctx.clip("nonzero");
                        maskStack[maskStack.length - 1] = "active";
                    }
                    break;
                case "deactivate_mask":
                    if (topMask === "active") {
                        maskStack[maskStack.length - 1] = "clearing";
                    }
                    break;
                case "pop_mask": {
                    const popped = maskStack.pop();
                    if (popped && popped !== "suppressed") {
                        ctx.restore();
                    }
                    break;
                }
                case "draw_rect": {
                    if (isSuppressed) {
                        break;
                    }
                    ctx.save();
                    const m = cmd.matrix;
                    ctx.transform(m.a, m.b, m.c, m.d, m.tx, m.ty);
                    if (capturingMask) {
                        ctx.rect(0, 0, 1, 1);
                    } else {
                        ctx.fillStyle = rgbaCss(cmd.color);
                        ctx.fillRect(0, 0, 1, 1);
                    }
                    ctx.restore();
                    break;
                }
                case "draw_line": {
                    if (isSuppressed || capturingMask) {
                        break;
                    }
                    ctx.save();
                    const m = cmd.matrix;
                    ctx.transform(m.a, m.b, m.c, m.d, m.tx, m.ty);
                    ctx.strokeStyle = rgbaCss(cmd.color);
                    ctx.beginPath();
                    ctx.moveTo(0, 0);
                    ctx.lineTo(1, 0);
                    ctx.stroke();
                    ctx.restore();
                    break;
                }
                case "draw_line_rect": {
                    if (isSuppressed || capturingMask) {
                        break;
                    }
                    ctx.save();
                    const m = cmd.matrix;
                    ctx.transform(m.a, m.b, m.c, m.d, m.tx, m.ty);
                    ctx.strokeStyle = rgbaCss(cmd.color);
                    ctx.strokeRect(0, 0, 1, 1);
                    ctx.restore();
                    break;
                }
                case "render_bitmap": {
                    if (isSuppressed) {
                        break;
                    }
                    const vcMeta = this.#vectorCaches.get(cmd.bitmap_id);
                    const baseBmp = this.#bitmaps.get(cmd.bitmap_id);
                    if (!vcMeta && !baseBmp) {
                        break;
                    }
                    const preLogicalW = vcMeta ? vcMeta.width : (baseBmp?.width ?? 0);
                    const preLogicalH = vcMeta ? vcMeta.height : (baseBmp?.height ?? 0);
                    const [xMin, yMin, xMax, yMax] = cmd.region;
                    const rw = xMax > xMin ? xMax - xMin : preLogicalW;
                    const rh = yMax > yMin ? yMax - yMin : preLogicalH;
                    ctx.save();
                    const m = cmd.matrix;
                    let tx = m.tx;
                    let ty = m.ty;
                    const snap = cmd.pixel_snapping ?? 0;
                    if (
                        snap === 2 ||
                        (snap === 1 &&
                            Math.abs(m.b) < 1e-4 &&
                            Math.abs(m.c) < 1e-4 &&
                            Math.abs(m.a - 1) < 1e-4 &&
                            Math.abs(m.d - 1) < 1e-4)
                    ) {
                        tx = Math.round(tx);
                        ty = Math.round(ty);
                    }
                    ctx.transform(m.a, m.b, m.c, m.d, tx, ty);
                    // Cull bitmaps/vector caches that project completely outside the active
                    // backing buffer so off-screen filtered UI panels never burn CPU rasterizing.
                    if (
                        !capturingMask &&
                        this.#backingWidth > 0 &&
                        this.#backingHeight > 0 &&
                        typeof ctx.getTransform === "function"
                    ) {
                        const ctm = ctx.getTransform();
                        const x0 = ctm.e;
                        const y0 = ctm.f;
                        const x1 = ctm.a * rw + ctm.e;
                        const y1 = ctm.b * rw + ctm.f;
                        const x2 = ctm.c * rh + ctm.e;
                        const y2 = ctm.d * rh + ctm.f;
                        const x3 = ctm.a * rw + ctm.c * rh + ctm.e;
                        const y3 = ctm.b * rw + ctm.d * rh + ctm.f;
                        const minX = Math.min(x0, x1, x2, x3);
                        const maxX = Math.max(x0, x1, x2, x3);
                        const minY = Math.min(y0, y1, y2, y3);
                        const maxY = Math.max(y0, y1, y2, y3);
                        if (
                            maxX < -2 ||
                            minX > this.#backingWidth + 2 ||
                            maxY < -2 ||
                            minY > this.#backingHeight + 2
                        ) {
                            ctx.restore();
                            break;
                        }
                    }
                    const hiCache = this.#getOrRasterizeVectorCache(
                        cmd.bitmap_id,
                        this.#renderScale,
                        alphaMaskDepth,
                    );
                    const bmp = hiCache ? hiCache.canvas : baseBmp;
                    if (!bmp) {
                        ctx.restore();
                        break;
                    }
                    const logicalW = hiCache ? hiCache.logicalWidth : bmp.width;
                    const logicalH = hiCache ? hiCache.logicalHeight : bmp.height;
                    const scaleX = logicalW > 0 ? bmp.width / logicalW : 1;
                    const scaleY = logicalH > 0 ? bmp.height / logicalH : 1;
                    if (capturingMask) {
                        ctx.rect(0, 0, rw, rh);
                    } else {
                        ctx.imageSmoothingEnabled = cmd.smoothing;
                        if (cmd.smoothing && "imageSmoothingQuality" in ctx) {
                            ctx.imageSmoothingQuality = "high";
                        }
                        this.#drawTintedBitmap(
                            ctx,
                            cmd.bitmap_id,
                            bmp,
                            xMin * scaleX,
                            yMin * scaleY,
                            rw * scaleX,
                            rh * scaleY,
                            cmd.color_transform,
                            rw,
                            rh,
                        );
                    }
                    ctx.restore();
                    break;
                }
                case "render_shape": {
                    if (isSuppressed) {
                        break;
                    }
                    const shape = this.#shapes.get(cmd.shape_id);
                    if (!shape) {
                        break;
                    }
                    ctx.save();
                    const m = cmd.matrix;
                    ctx.transform(m.a, m.b, m.c, m.d, m.tx, m.ty);
                    const identityCt = isIdentityColorTransform(cmd.color_transform);
                    let cachedStrokeScale = -1;
                    for (const path of shape.paths) {
                        if (capturingMask && path.kind !== "fill") {
                            continue;
                        }
                        if (capturingMask) {
                            for (const op of path.ops) {
                                switch (op.op) {
                                    case "m":
                                        ctx.moveTo(op.x, op.y);
                                        break;
                                    case "l":
                                        ctx.lineTo(op.x, op.y);
                                        break;
                                    case "q":
                                        ctx.quadraticCurveTo(
                                            op.cx,
                                            op.cy,
                                            op.x,
                                            op.y,
                                        );
                                        break;
                                    case "c":
                                        ctx.bezierCurveTo(
                                            op.c1x,
                                            op.c1y,
                                            op.c2x,
                                            op.c2y,
                                            op.x,
                                            op.y,
                                        );
                                        break;
                                }
                            }
                            continue;
                        }
                        const p2d = getOrBuildPath2D(path);
                        const traceDirect = (): void => {
                            ctx.beginPath();
                            for (const op of path.ops) {
                                switch (op.op) {
                                    case "m":
                                        ctx.moveTo(op.x, op.y);
                                        break;
                                    case "l":
                                        ctx.lineTo(op.x, op.y);
                                        break;
                                    case "q":
                                        ctx.quadraticCurveTo(
                                            op.cx,
                                            op.cy,
                                            op.x,
                                            op.y,
                                        );
                                        break;
                                    case "c":
                                        ctx.bezierCurveTo(
                                            op.c1x,
                                            op.c1y,
                                            op.c2x,
                                            op.c2y,
                                            op.x,
                                            op.y,
                                        );
                                        break;
                                }
                            }
                        };
                        if (path.kind === "fill") {
                            const rule = path.even_odd ? "evenodd" : "nonzero";
                            if (
                                (path.style.type === "radial_gradient" ||
                                    path.style.type === "linear_gradient") &&
                                Math.abs(
                                    path.style.matrix.a * path.style.matrix.d -
                                        path.style.matrix.b * path.style.matrix.c,
                                ) > 1e-12
                            ) {
                                // Canvas2D stores the current path in device coordinates when built,
                                // while transforming gradient fillStyle coordinates by the CTM at fill()
                                // time — applying the gradient matrix here faithfully renders elliptical,
                                // skewed, rotated, and focal-point Flash gradients.
                                // Note: Path2D transforms at fill(p2d) time using the active CTM, so
                                // for non-uniform gradient matrices we trace directly before applying gm.
                                traceDirect();
                                const gm = path.style.matrix;
                                ctx.save();
                                ctx.transform(gm.a, gm.b, gm.c, gm.d, gm.tx, gm.ty);
                                let grad: CanvasGradient;
                                if (identityCt) {
                                    grad = getCachedIdentityGradient(
                                        ctx,
                                        path.style,
                                        true,
                                    );
                                } else {
                                    grad = buildCanvasGradient(
                                        ctx,
                                        path.style,
                                        true,
                                        cmd.color_transform,
                                    );
                                }
                                ctx.fillStyle = grad;
                                ctx.fill(rule);
                                ctx.restore();
                            } else {
                                const style = this.#resolveStyle(
                                    ctx,
                                    path.style,
                                    cmd.color_transform,
                                    identityCt,
                                );
                                if (style !== null) {
                                    if (path.style.type === "bitmap") {
                                        ctx.imageSmoothingEnabled =
                                            path.style.is_smoothed;
                                        if (
                                            path.style.is_smoothed &&
                                            "imageSmoothingQuality" in ctx
                                        ) {
                                            ctx.imageSmoothingQuality = "high";
                                        }
                                    }
                                    ctx.fillStyle = style;
                                    if (p2d) {
                                        ctx.fill(p2d, rule);
                                    } else {
                                        traceDirect();
                                        ctx.fill(rule);
                                    }
                                }
                            }
                        } else {
                            // Note: unlike fill(), ctx.stroke() scales lineWidth by the active CTM,
                            // so gradient strokes intentionally use #resolveStyle() (uniform-scale
                            // radial radius approximation; pad-only spread). SoftCanvas via
                            // renderFrameRgba() is the bit-exact cross-browser pixel oracle.
                            const style = this.#resolveStyle(
                                ctx,
                                path.style,
                                cmd.color_transform,
                                identityCt,
                            );
                            if (style !== null) {
                                if (cachedStrokeScale < 0) {
                                    if (
                                        alphaMaskDepth > 0 &&
                                        typeof ctx.getTransform === "function"
                                    ) {
                                        const ctm = ctx.getTransform();
                                        const detScale =
                                            Math.sqrt(
                                                Math.abs(
                                                    ctm.a * ctm.d -
                                                        ctm.b * ctm.c,
                                                ),
                                            ) ||
                                            Math.hypot(ctm.a, ctm.b) ||
                                            1;
                                        cachedStrokeScale =
                                            detScale / (this.#renderScale || 1);
                                    } else {
                                        cachedStrokeScale =
                                            Math.sqrt(
                                                Math.abs(m.a * m.d - m.b * m.c),
                                            ) ||
                                            Math.hypot(m.a, m.b) ||
                                            1;
                                    }
                                }
                                ctx.strokeStyle = style;
                                // SWF width == 0 is a scale-invariant 1px hairline; positive widths
                                // preserve fractional local thickness under parent transforms.
                                ctx.lineWidth =
                                    path.width <= 0
                                        ? 1 / cachedStrokeScale
                                        : Math.max(
                                              0.5 / cachedStrokeScale,
                                              path.width,
                                          );
                                ctx.lineCap = path.cap as CanvasLineCap;
                                ctx.lineJoin = path.join as CanvasLineJoin;
                                ctx.miterLimit = path.miter_limit;
                                if (p2d) {
                                    ctx.stroke(p2d);
                                } else {
                                    traceDirect();
                                    if (path.is_closed) {
                                        ctx.closePath();
                                    }
                                    ctx.stroke();
                                }
                            }
                        }
                    }
                    ctx.restore();
                    break;
                }
                case "blend": {
                    if (isSuppressed) {
                        break;
                    }
                    // Isolate ALL non-Normal/non-Alpha/non-Erase blend modes into an offscreen
                    // scratch layer before compositing onto the parent canvas, matching Flash/wgpu
                    // group-isolation semantics so overlapping children don't self-blend.
                    const needsLayerIsolation =
                        cmd.mode !== 0 && cmd.mode !== 11 && cmd.mode !== 12;
                    if (
                        needsLayerIsolation &&
                        typeof document !== "undefined" &&
                        this.#stageWidth > 0 &&
                        this.#stageHeight > 0
                    ) {
                        let layerSlot = this.#layerScratchStack[alphaMaskDepth];
                        if (!layerSlot) {
                            const c = document.createElement("canvas");
                            layerSlot = {
                                canvas: c,
                                ctx: c.getContext("2d", {
                                    willReadFrequently: true,
                                }),
                            };
                            this.#layerScratchStack[alphaMaskDepth] = layerSlot;
                        }
                        const bw =
                            this.#backingWidth > 0
                                ? this.#backingWidth
                                : this.#stageWidth;
                        const bh =
                            this.#backingHeight > 0
                                ? this.#backingHeight
                                : this.#stageHeight;
                        const layerCanvas = layerSlot.canvas;
                        if (
                            layerCanvas.width !== bw ||
                            layerCanvas.height !== bh
                        ) {
                            layerCanvas.width = bw;
                            layerCanvas.height = bh;
                        }
                        const lctx = layerSlot.ctx;
                        if (lctx) {
                            const outerMatrix =
                                typeof ctx.getTransform === "function"
                                    ? ctx.getTransform()
                                    : null;
                            lctx.save();
                            lctx.setTransform(1, 0, 0, 1, 0, 0);
                            lctx.globalCompositeOperation = "source-over";
                            lctx.clearRect(0, 0, bw, bh);
                            if (outerMatrix) {
                                lctx.setTransform(outerMatrix);
                            } else {
                                const sx =
                                    this.#stageWidth > 0
                                        ? bw / this.#stageWidth
                                        : 1;
                                const sy =
                                    this.#stageHeight > 0
                                        ? bh / this.#stageHeight
                                        : 1;
                                lctx.setTransform(sx, 0, 0, sy, 0, 0);
                            }
                            if ("imageSmoothingQuality" in lctx) {
                                lctx.imageSmoothingQuality = "high";
                            }
                            this.#execCommands(
                                lctx,
                                cmd.commands,
                                alphaMaskDepth + 1,
                            );
                            lctx.restore();
                            if (
                                (cmd.mode === 9 || cmd.mode === 10) &&
                                typeof ctx.getImageData === "function" &&
                                typeof ctx.putImageData === "function" &&
                                typeof lctx.getImageData === "function"
                            ) {
                                // Exact SWF Subtract (9) and Invert (10) compositing (not natively
                                // exposed by HTML5 Canvas2D globalCompositeOperation).
                                const srcImg = lctx.getImageData(0, 0, bw, bh).data;
                                const dstImg = ctx.getImageData(0, 0, bw, bh);
                                const dst = dstImg.data;
                                const isSubtract = cmd.mode === 9;
                                for (let p = 0; p < dst.length; p += 4) {
                                    const saByte = srcImg[p + 3]!;
                                    if (saByte === 0) {
                                        continue;
                                    }
                                    const sa = saByte / 255;
                                    const daByte = dst[p + 3]!;
                                    const da = daByte / 255;
                                    if (daByte === 0) {
                                        continue;
                                    }
                                    const dpr = dst[p]! * da;
                                    const dpg = dst[p + 1]! * da;
                                    const dpb = dst[p + 2]! * da;
                                    let opr: number;
                                    let opg: number;
                                    let opb: number;
                                    if (isSubtract) {
                                        const spr = srcImg[p]! * sa;
                                        const spg = srcImg[p + 1]! * sa;
                                        const spb = srcImg[p + 2]! * sa;
                                        opr = Math.max(0, dpr - spr);
                                        opg = Math.max(0, dpg - spg);
                                        opb = Math.max(0, dpb - spb);
                                    } else {
                                        const invSa = 1 - sa;
                                        opr = (255 * da - dpr) * sa + dpr * invSa;
                                        opg = (255 * da - dpg) * sa + dpg * invSa;
                                        opb = (255 * da - dpb) * sa + dpb * invSa;
                                    }
                                    const invDa = 1 / da;
                                    dst[p] = clampByte(opr * invDa);
                                    dst[p + 1] = clampByte(opg * invDa);
                                    dst[p + 2] = clampByte(opb * invDa);
                                }
                                ctx.putImageData(dstImg, 0, 0);
                            } else {
                                ctx.save();
                                ctx.setTransform(1, 0, 0, 1, 0, 0);
                                ctx.globalCompositeOperation =
                                    mapSwfBlendModeToCanvas(cmd.mode);
                                ctx.drawImage(layerCanvas, 0, 0);
                                ctx.restore();
                            }
                            break;
                        }
                    }
                    ctx.save();
                    ctx.globalCompositeOperation = mapSwfBlendModeToCanvas(
                        cmd.mode,
                    );
                    this.#execCommands(ctx, cmd.commands, alphaMaskDepth);
                    ctx.restore();
                    break;
                }
                case "render_alpha_mask": {
                    if (isSuppressed) {
                        break;
                    }
                    if (
                        typeof document !== "undefined" &&
                        this.#stageWidth > 0 &&
                        this.#stageHeight > 0
                    ) {
                        let pair = this.#alphaMaskScratchPairs[alphaMaskDepth];
                        if (!pair) {
                            const maskee = document.createElement("canvas");
                            const mask = document.createElement("canvas");
                            pair = {
                                maskee,
                                mask,
                                mctx: maskee.getContext("2d"),
                                kctx: mask.getContext("2d"),
                            };
                            this.#alphaMaskScratchPairs[alphaMaskDepth] = pair;
                        }
                        const bw =
                            this.#backingWidth > 0
                                ? this.#backingWidth
                                : this.#stageWidth;
                        const bh =
                            this.#backingHeight > 0
                                ? this.#backingHeight
                                : this.#stageHeight;
                        const cMaskee = pair.maskee;
                        const cMask = pair.mask;
                        if (cMaskee.width !== bw || cMaskee.height !== bh) {
                            cMaskee.width = bw;
                            cMaskee.height = bh;
                        }
                        if (cMask.width !== bw || cMask.height !== bh) {
                            cMask.width = bw;
                            cMask.height = bh;
                        }
                        const mctx = pair.mctx;
                        const kctx = pair.kctx;
                        if (mctx && kctx) {
                            const outerMatrix =
                                typeof ctx.getTransform === "function"
                                    ? ctx.getTransform()
                                    : null;
                            const sx =
                                this.#stageWidth > 0
                                    ? bw / this.#stageWidth
                                    : 1;
                            const sy =
                                this.#stageHeight > 0
                                    ? bh / this.#stageHeight
                                    : 1;
                            mctx.save();
                            mctx.setTransform(1, 0, 0, 1, 0, 0);
                            mctx.clearRect(0, 0, bw, bh);
                            if (outerMatrix) {
                                mctx.setTransform(outerMatrix);
                            } else {
                                mctx.setTransform(sx, 0, 0, sy, 0, 0);
                            }
                            if ("imageSmoothingQuality" in mctx) {
                                mctx.imageSmoothingQuality = "high";
                            }
                            this.#execCommands(
                                mctx,
                                cmd.maskee,
                                alphaMaskDepth + 1,
                            );
                            kctx.save();
                            kctx.setTransform(1, 0, 0, 1, 0, 0);
                            kctx.clearRect(0, 0, bw, bh);
                            if (outerMatrix) {
                                kctx.setTransform(outerMatrix);
                            } else {
                                kctx.setTransform(sx, 0, 0, sy, 0, 0);
                            }
                            if ("imageSmoothingQuality" in kctx) {
                                kctx.imageSmoothingQuality = "high";
                            }
                            this.#execCommands(
                                kctx,
                                cmd.mask,
                                alphaMaskDepth + 1,
                            );
                            kctx.restore();
                            mctx.setTransform(1, 0, 0, 1, 0, 0);
                            mctx.globalCompositeOperation = "destination-in";
                            mctx.drawImage(cMask, 0, 0);
                            mctx.restore();
                            ctx.save();
                            ctx.setTransform(1, 0, 0, 1, 0, 0);
                            ctx.drawImage(cMaskee, 0, 0);
                            ctx.restore();
                            break;
                        }
                    }
                    ctx.save();
                    this.#execCommands(ctx, cmd.maskee, alphaMaskDepth);
                    ctx.restore();
                    break;
                }
            }
        }
    }

    #getOrCreateClampedCanvas(
        bitmapId: number,
        source: HTMLCanvasElement,
    ): { canvas: HTMLCanvasElement; pad: number } | null {
        const cached = this.#clampedBitmaps.get(bitmapId);
        if (cached) {
            return cached;
        }
        const built = buildEdgeClampedCanvas(source);
        if (built) {
            this.#clampedBitmaps.set(bitmapId, built);
        }
        return built;
    }

    #resolveStyle(
        ctx: CanvasRenderingContext2D,
        style: ProxyFillStyle,
        ct: ProxyColorTransform,
        identityCt: boolean = isIdentityColorTransform(ct),
    ): string | CanvasGradient | CanvasPattern | null {
        switch (style.type) {
            case "color": {
                if (identityCt) {
                    let cached = IDENTITY_COLOR_CSS_CACHE.get(style);
                    if (cached === undefined) {
                        cached = rgbaCss(style.color);
                        IDENTITY_COLOR_CSS_CACHE.set(style, cached);
                    }
                    return cached;
                }
                return rgbaCss(style.color, ct);
            }
            case "linear_gradient":
            case "radial_gradient": {
                if (identityCt) {
                    return getCachedIdentityGradient(ctx, style, false);
                }
                return buildCanvasGradient(ctx, style, false, ct);
            }
            case "bitmap": {
                const bmp = this.#bitmaps.get(style.bitmap_id);
                if (!bmp) {
                    return null;
                }
                let patSource: HTMLCanvasElement = bmp;
                const needsTint =
                    !identityCt &&
                    (hasRgbOrAdditiveTransform(ct) ||
                        Math.abs(ct.a_mul - 1) > 1e-4);
                if (
                    needsTint &&
                    typeof document !== "undefined" &&
                    bmp.width > 0 &&
                    bmp.height > 0
                ) {
                    const tinted = this.#getOrCreateTintedCanvas(
                        style.bitmap_id,
                        bmp,
                        0,
                        0,
                        bmp.width,
                        bmp.height,
                        ct,
                    );
                    if (tinted) {
                        patSource = tinted;
                    }
                }
                let pad = 0;
                if (
                    !style.is_repeating &&
                    typeof document !== "undefined" &&
                    patSource.width > 0 &&
                    patSource.height > 0
                ) {
                    if (patSource === bmp) {
                        const clamped = this.#getOrCreateClampedCanvas(
                            style.bitmap_id,
                            bmp,
                        );
                        if (clamped) {
                            patSource = clamped.canvas;
                            pad = clamped.pad;
                        }
                    } else {
                        const clamped = buildEdgeClampedCanvas(patSource);
                        if (clamped) {
                            patSource = clamped.canvas;
                            pad = clamped.pad;
                        }
                    }
                }
                const pat = ctx.createPattern(
                    patSource,
                    style.is_repeating ? "repeat" : "no-repeat",
                );
                if (pat && typeof DOMMatrix !== "undefined") {
                    const m = style.matrix;
                    const dm = new DOMMatrix([m.a, m.b, m.c, m.d, m.tx, m.ty]);
                    pat.setTransform(pad > 0 ? dm.translate(-pad, -pad) : dm);
                }
                return pat;
            }
        }
    }

    #initAudioWorklet(ctx: AudioContext): void {
        if (
            this.#audioWorkletReady ||
            this.#audioWorkletLoading ||
            this.#audioWorkletFailed ||
            !ctx.audioWorklet ||
            typeof ctx.audioWorklet.addModule !== "function" ||
            typeof AudioWorkletNode === "undefined" ||
            typeof Blob === "undefined" ||
            typeof URL === "undefined" ||
            typeof URL.createObjectURL !== "function"
        ) {
            return;
        }
        this.#audioWorkletLoading = true;
        const processorSrc = `
class DetVmRingProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.cap = 16384;
    this.mask = this.cap - 1;
    this.ringL = new Float32Array(this.cap);
    this.ringR = new Float32Array(this.cap);
    this.readIdx = 0;
    this.writeIdx = 0;
    this.buffered = 0;
    this.started = false;
    this.lastL = 0;
    this.lastR = 0;
    this.phase = 0;
    const outRate = (typeof sampleRate === "number" && sampleRate > 0) ? sampleRate : 44100;
    this.step = 44100 / outRate;
    this.needsResample = Math.abs(this.step - 1) > 1e-4;
    this.port.onmessage = (ev) => {
      const msg = ev.data;
      if (!msg) return;
      if (msg.type === "reset") {
        this.readIdx = 0;
        this.writeIdx = 0;
        this.buffered = 0;
        this.started = false;
        this.lastL = 0;
        this.lastR = 0;
        this.phase = 0;
        return;
      }
      if (msg.type === "silence" && typeof msg.frames === "number") {
        const frames = Math.min(4096, Math.max(0, msg.frames | 0));
        if (frames === 0 || !this.started) return;
        const maxKeep = 6144;
        if (this.buffered + frames > this.cap) {
          const drop = Math.min(this.buffered, this.buffered + frames - maxKeep);
          this.readIdx = (this.readIdx + drop) & this.mask;
          this.buffered -= drop;
        }
        let w = this.writeIdx;
        for (let i = 0; i < frames; i++) {
          this.ringL[w] = 0;
          this.ringR[w] = 0;
          w = (w + 1) & this.mask;
        }
        this.writeIdx = w;
        this.buffered = Math.min(this.cap, this.buffered + frames);
        return;
      }
      if (msg.type === "pcm" && msg.pcm instanceof Float32Array) {
        const pcm = msg.pcm;
        const frames = pcm.length >>> 1;
        if (frames === 0) return;
        const maxKeep = 6144;
        if (this.buffered + frames > this.cap) {
          const drop = Math.min(this.buffered, this.buffered + frames - maxKeep);
          this.readIdx = (this.readIdx + drop) & this.mask;
          this.buffered -= drop;
        }
        let w = this.writeIdx;
        for (let i = 0; i < frames; i++) {
          this.ringL[w] = pcm[i << 1];
          this.ringR[w] = pcm[(i << 1) + 1];
          w = (w + 1) & this.mask;
        }
        this.writeIdx = w;
        this.buffered = Math.min(this.cap, this.buffered + frames);
        if (!this.started && this.buffered >= 882) {
          this.started = true;
        }
      }
    };
  }
  process(_inputs, outputs) {
    const out = outputs[0];
    if (!out || out.length === 0) return true;
    const outL = out[0];
    const outR = out.length > 1 ? out[1] : out[0];
    const n = outL.length;
    if (!this.started) {
      outL.fill(0);
      if (outR !== outL) outR.fill(0);
      return true;
    }
    let r = this.readIdx;
    let avail = this.buffered;
    let i = 0;
    if (!this.needsResample) {
      for (; i < n && avail > 0; i++) {
        const l = this.ringL[r];
        const rr = this.ringR[r];
        outL[i] = l;
        if (outR !== outL) outR[i] = rr;
        this.lastL = l;
        this.lastR = rr;
        r = (r + 1) & this.mask;
        avail--;
      }
    } else {
      let phase = this.phase;
      const step = this.step;
      for (; i < n && avail > 1; i++) {
        const nextR = (r + 1) & this.mask;
        const l = this.ringL[r] + (this.ringL[nextR] - this.ringL[r]) * phase;
        const rr = this.ringR[r] + (this.ringR[nextR] - this.ringR[r]) * phase;
        outL[i] = l;
        if (outR !== outL) outR[i] = rr;
        this.lastL = l;
        this.lastR = rr;
        phase += step;
        const adv = phase | 0;
        if (adv > 0) {
          const take = Math.min(adv, avail);
          r = (r + take) & this.mask;
          avail -= take;
          phase -= take;
        }
      }
      this.phase = phase;
    }
    this.readIdx = r;
    this.buffered = avail;
    if (i < n) {
      const rem = n - i;
      for (let k = 0; k < rem; k++) {
        const t = Math.max(0, 1 - (k + 1) / Math.min(rem, 64));
        outL[i + k] = this.lastL * t;
        if (outR !== outL) outR[i + k] = this.lastR * t;
      }
      this.lastL = 0;
      this.lastR = 0;
      this.phase = 0;
      this.started = false;
    }
    return true;
  }
}
registerProcessor("det-vm-ring-processor", DetVmRingProcessor);
`;
        let blobUrl: string | null = null;
        try {
            blobUrl = URL.createObjectURL(
                new Blob([processorSrc], { type: "application/javascript" }),
            );
            this.#audioWorkletUrl = blobUrl;
        } catch {
            this.#audioWorkletLoading = false;
            this.#audioWorkletFailed = true;
            return;
        }
        void ctx.audioWorklet
            .addModule(blobUrl)
            .then(() => {
                this.#audioWorkletLoading = false;
                if (this.#audioCtx !== ctx || ctx.state === "closed") {
                    return;
                }
                const node = new AudioWorkletNode(
                    ctx,
                    "det-vm-ring-processor",
                    {
                        numberOfInputs: 0,
                        numberOfOutputs: 1,
                        outputChannelCount: [2],
                    },
                );
                node.connect(this.#audioGain ?? ctx.destination);
                this.#audioWorkletNode = node;
                this.#audioWorkletReady = true;
            })
            .catch(() => {
                this.#audioWorkletLoading = false;
                this.#audioWorkletFailed = true;
            });
    }

    #unlockAudio(): void {
        if (typeof AudioContext === "undefined") {
            return;
        }
        if (!this.#audioCtx) {
            try {
                this.#audioCtx = new AudioContext({ sampleRate: 44100 });
            } catch {
                this.#audioCtx = new AudioContext();
            }
            if (typeof this.#audioCtx.createGain === "function") {
                this.#audioGain = this.#audioCtx.createGain();
                this.#audioGain.gain.value = this.#volume;
                this.#audioGain.connect(this.#audioCtx.destination);
            }
            this.#nextAudioTime = 0;
            this.#initAudioWorklet(this.#audioCtx);
        }
        if (this.#audioCtx.state === "suspended") {
            // Firefox rejects pending resume() promises if destroy() calls close() before
            // resume settles (e.g. without an autoplay gesture), so swallow rejections cleanly.
            void this.#audioCtx.resume().catch(() => {});
        }
    }

    #expectedSilentFrameCount(): number {
        const exact = 44100 / Math.max(1, this.#silentAudioFps) + this.#silentAudioSampleAccum;
        const count = Math.max(1, Math.min(4096, Math.floor(exact)));
        this.#silentAudioSampleAccum = exact - count;
        return count;
    }

    #postWorkletSilence(frames: number): void {
        if (
            this.#audioWorkletReady &&
            this.#audioWorkletNode &&
            this.#workletHasAudio &&
            frames > 0
        ) {
            this.#audioWorkletNode.port.postMessage({
                type: "silence",
                frames,
            });
        }
    }

    #playPcm(interleaved: Float32Array): void {
        const ctx = this.#audioCtx;
        if (!ctx || ctx.state !== "running") {
            return;
        }
        const frames = interleaved.length >>> 1;
        if (frames === 0) {
            return;
        }
        // Avoid allocating WebAudio AudioBuffer + AudioBufferSourceNode 30-60x/sec
        // when a frame's mixed PCM is completely silent.
        let nonZero = false;
        for (let i = 0; i < interleaved.length; i++) {
            if (interleaved[i] !== 0) {
                nonZero = true;
                break;
            }
        }
        if (!nonZero) {
            this.#postWorkletSilence(frames);
            const now = ctx.currentTime;
            if (this.#nextAudioTime > now) {
                this.#nextAudioTime = Math.min(
                    now + 0.25,
                    this.#nextAudioTime + frames / 44100,
                );
            }
            return;
        }
        if (this.#audioWorkletReady && this.#audioWorkletNode) {
            this.#workletHasAudio = true;
            const copy = new Float32Array(interleaved.length);
            copy.set(interleaved);
            this.#audioWorkletNode.port.postMessage(
                { type: "pcm", pcm: copy },
                [copy.buffer],
            );
            return;
        }
        const buffer = ctx.createBuffer(2, frames, 44100);
        const left = buffer.getChannelData(0);
        const right = buffer.getChannelData(1);
        const useGainNode = this.#audioGain !== null;
        const gain = useGainNode ? 1 : this.#volume;
        for (let i = 0; i < frames; i++) {
            left[i] = (interleaved[i * 2] ?? 0) * gain;
            right[i] = (interleaved[i * 2 + 1] ?? 0) * gain;
        }
        const src = ctx.createBufferSource();
        src.buffer = buffer;
        src.connect(this.#audioGain ?? ctx.destination);
        const now = ctx.currentTime;
        if (this.#nextAudioTime > now + 0.25) {
            this.#nextAudioTime = now + 0.005;
        }
        const startAt = Math.max(now + 0.005, this.#nextAudioTime);
        src.start(startAt);
        this.#nextAudioTime = startAt + frames / 44100;
    }

    destroy(): void {
        this.detachCanvas();
        this.clearResources();
        this.#alphaMaskScratchPairs = [];
        this.#layerScratchStack = [];
        if (this.#audioWorkletNode) {
            try {
                this.#audioWorkletNode.disconnect();
            } catch {
                // Ignore disconnect errors during teardown
            }
            this.#audioWorkletNode = null;
        }
        this.#audioWorkletReady = false;
        this.#audioWorkletLoading = false;
        this.#audioWorkletFailed = false;
        if (
            this.#audioWorkletUrl &&
            typeof URL !== "undefined" &&
            typeof URL.revokeObjectURL === "function"
        ) {
            URL.revokeObjectURL(this.#audioWorkletUrl);
            this.#audioWorkletUrl = null;
        }
        if (this.#audioGain) {
            try {
                this.#audioGain.disconnect();
            } catch {
                // Ignore disconnect errors during teardown
            }
            this.#audioGain = null;
        }
        if (this.#audioCtx) {
            const ctx = this.#audioCtx;
            this.#audioCtx = null;
            if (ctx.state !== "closed") {
                void ctx.close().catch(() => {});
            }
        }
    }
}
