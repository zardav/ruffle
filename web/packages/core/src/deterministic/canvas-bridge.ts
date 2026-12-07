/**
 * Host-side Canvas2D + WebAudio bridge for `ProxyRenderBackend` & `SyncAudioBackend`.
 *
 * All DOM canvases, offscreen bitmap canvases, Path2D caches, and AudioContext
 * nodes live strictly here in the JS host — ZERO `externref` handles ever live
 * inside the deterministic VM's WASM linear memory.
 */

import type { ReplayInputEvent } from "./types.js";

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
    | { type: "linear_gradient"; matrix: ProxyMatrix; stops: ProxyGradientStop[] }
    | {
          type: "radial_gradient";
          matrix: ProxyMatrix;
          stops: ProxyGradientStop[];
          focal_point: number;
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
    | { kind: "fill"; style: ProxyFillStyle; even_odd: boolean; ops: ProxyDrawOp[] }
    | {
          kind: "stroke";
          width: number;
          cap: string;
          join: string;
          miter_limit: number;
          style: ProxyFillStyle;
          is_closed: boolean;
          ops: ProxyDrawOp[];
      };

export interface StoredShape {
    id: number;
    paths: ProxyDrawPath[];
}

export interface DirtyBitmap {
    id: number;
    width: number;
    height: number;
    rgba: Uint8ClampedArray;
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
          region: [number, number, number, number];
      }
    | { cmd: "draw_rect"; color: ProxyColor; matrix: ProxyMatrix }
    | { cmd: "draw_line"; color: ProxyColor; matrix: ProxyMatrix }
    | { cmd: "draw_line_rect"; color: ProxyColor; matrix: ProxyMatrix }
    | { cmd: "push_mask" }
    | { cmd: "activate_mask" }
    | { cmd: "deactivate_mask" }
    | { cmd: "pop_mask" }
    | { cmd: "blend"; mode: string; commands: ProxyCommand[] }
    | { cmd: "render_alpha_mask"; maskee: ProxyCommand[]; mask: ProxyCommand[] };

export interface DecodedFramePacket {
    width: number;
    height: number;
    clear: ProxyColor;
    frameIndex: number;
    renderDigest: bigint;
    audioDigest: bigint;
    dirtyShapes: StoredShape[];
    dirtyBitmaps: DirtyBitmap[];
    commands: ProxyCommand[];
    pcmInterleaved: Float32Array;
}

const textDecoder = new TextDecoder();

export function parseFramePacket(packet: Uint8Array): DecodedFramePacket {
    if (packet.byteLength < 36) {
        throw new Error("RFDM frame packet too short");
    }
    if (
        packet[0] !== 0x52 ||
        packet[1] !== 0x46 ||
        packet[2] !== 0x44 ||
        packet[3] !== 0x4d
    ) {
        throw new Error("Invalid frame packet magic (expected RFDM)");
    }

    const view = new DataView(packet.buffer, packet.byteOffset, packet.byteLength);
    let offset = 4;
    const width = view.getUint32(offset, true);
    offset += 4;
    const height = view.getUint32(offset, true);
    offset += 4;
    const clear: ProxyColor = {
        r: packet[offset] ?? 255,
        g: packet[offset + 1] ?? 255,
        b: packet[offset + 2] ?? 255,
        a: packet[offset + 3] ?? 255,
    };
    offset += 4;
    const frameIndex = view.getUint32(offset, true);
    offset += 4;
    const renderDigest = view.getBigUint64(offset, true);
    offset += 8;
    const audioDigest = view.getBigUint64(offset, true);
    offset += 8;

    const shapesLen = view.getUint32(offset, true);
    offset += 4;
    const shapesJson = textDecoder.decode(
        packet.subarray(offset, offset + shapesLen),
    );
    offset += shapesLen;
    const dirtyShapes = JSON.parse(shapesJson) as StoredShape[];

    const bitmapCount = view.getUint32(offset, true);
    offset += 4;
    const dirtyBitmaps: DirtyBitmap[] = [];
    for (let i = 0; i < bitmapCount; i++) {
        const id = view.getUint32(offset, true);
        offset += 4;
        const bw = view.getUint32(offset, true);
        offset += 4;
        const bh = view.getUint32(offset, true);
        offset += 4;
        const byteLen = view.getUint32(offset, true);
        offset += 4;
        const rgba = new Uint8ClampedArray(byteLen);
        rgba.set(packet.subarray(offset, offset + byteLen));
        offset += byteLen;
        dirtyBitmaps.push({ id, width: bw, height: bh, rgba });
    }

    const cmdsLen = view.getUint32(offset, true);
    offset += 4;
    const cmdsJson = textDecoder.decode(packet.subarray(offset, offset + cmdsLen));
    offset += cmdsLen;
    const commands = JSON.parse(cmdsJson) as ProxyCommand[];

    const pcmCount = view.getUint32(offset, true);
    offset += 4;
    const pcmInterleaved = new Float32Array(pcmCount);
    for (let i = 0; i < pcmCount; i++) {
        pcmInterleaved[i] = view.getFloat32(offset, true);
        offset += 4;
    }

    return {
        width,
        height,
        clear,
        frameIndex,
        renderDigest,
        audioDigest,
        dirtyShapes,
        dirtyBitmaps,
        commands,
        pcmInterleaved,
    };
}

function rgbaCss(c: ProxyColor, ct?: ProxyColorTransform): string {
    if (!ct) {
        return `rgba(${c.r},${c.g},${c.b},${c.a / 255})`;
    }
    const r = Math.max(0, Math.min(255, Math.round(c.r * ct.r_mul + ct.r_add)));
    const g = Math.max(0, Math.min(255, Math.round(c.g * ct.g_mul + ct.g_add)));
    const b = Math.max(0, Math.min(255, Math.round(c.b * ct.b_mul + ct.b_add)));
    const a = Math.max(0, Math.min(255, Math.round(c.a * ct.a_mul + ct.a_add)));
    return `rgba(${r},${g},${b},${a / 255})`;
}

export class CanvasAudioBridge {
    #canvas: HTMLCanvasElement | null = null;
    #ctx: CanvasRenderingContext2D | null = null;
    #shapes = new Map<number, StoredShape>();
    #bitmaps = new Map<number, HTMLCanvasElement>();
    #audioCtx: AudioContext | null = null;
    #nextAudioTime = 0;
    #volume = 1.0;
    #stageWidth = 550;
    #stageHeight = 400;
    #cleanupListeners: Array<() => void> = [];

    attachCanvas(
        canvas: HTMLCanvasElement,
        onInput: (ev: ReplayInputEvent) => void,
    ): void {
        this.detachCanvas();
        this.#canvas = canvas;
        this.#ctx = canvas.getContext("2d");

        const toStageCoords = (clientX: number, clientY: number): [number, number] => {
            const rect = canvas.getBoundingClientRect();
            const scaleX = rect.width > 0 ? this.#stageWidth / rect.width : 1;
            const scaleY = rect.height > 0 ? this.#stageHeight / rect.height : 1;
            return [
                (clientX - rect.left) * scaleX,
                (clientY - rect.top) * scaleY,
            ];
        };

        const addListener = <K extends keyof HTMLElementEventMap>(
            target: EventTarget,
            type: K,
            fn: (ev: HTMLElementEventMap[K]) => void,
        ): void => {
            const wrapped = fn as EventListener;
            target.addEventListener(type, wrapped);
            this.#cleanupListeners.push(() =>
                target.removeEventListener(type, wrapped),
            );
        };

        addListener(canvas, "pointermove", (ev) => {
            const [x, y] = toStageCoords(ev.clientX, ev.clientY);
            onInput({ kind: "mouse_move", x, y });
        });
        addListener(canvas, "pointerdown", (ev) => {
            canvas.focus();
            this.#unlockAudio();
            const [x, y] = toStageCoords(ev.clientX, ev.clientY);
            onInput({ kind: "mouse_down", x, y, button: ev.button });
        });
        addListener(canvas, "pointerup", (ev) => {
            const [x, y] = toStageCoords(ev.clientX, ev.clientY);
            onInput({ kind: "mouse_up", x, y, button: ev.button });
        });
        addListener(canvas, "pointerleave", () => {
            onInput({ kind: "mouse_leave" });
        });
        addListener(canvas, "wheel", (ev) => {
            const lines =
                ev.deltaMode === 1 ? -ev.deltaY : -ev.deltaY / 100.0;
            onInput({ kind: "mouse_wheel", delta_lines: lines });
        });
        addListener(canvas, "keydown", (ev) => {
            this.#unlockAudio();
            onInput({
                kind: "key_down",
                code: ev.code,
                key: ev.key,
                location: ev.location,
            });
            if (ev.key.length === 1 && !ev.ctrlKey && !ev.metaKey && !ev.altKey) {
                const cp = ev.key.codePointAt(0);
                if (cp !== undefined) {
                    onInput({ kind: "text_input", codepoint: cp });
                }
            }
        });
        addListener(canvas, "keyup", (ev) => {
            onInput({
                kind: "key_up",
                code: ev.code,
                key: ev.key,
                location: ev.location,
            });
        });
        addListener(canvas, "focus", () => onInput({ kind: "focus_gained" }));
        addListener(canvas, "blur", () => onInput({ kind: "focus_lost" }));
    }

    detachCanvas(): void {
        for (const fn of this.#cleanupListeners) {
            fn();
        }
        this.#cleanupListeners = [];
        this.#canvas = null;
        this.#ctx = null;
    }

    setVolume(v: number): void {
        this.#volume = Math.max(0, Math.min(1, v));
    }

    clearResources(): void {
        this.#shapes.clear();
        this.#bitmaps.clear();
        this.#nextAudioTime = 0;
    }

    presentPacket(packetBytes: Uint8Array): DecodedFramePacket {
        const packet = parseFramePacket(packetBytes);
        this.#stageWidth = packet.width;
        this.#stageHeight = packet.height;

        for (const shape of packet.dirtyShapes) {
            this.#shapes.set(shape.id, shape);
        }

        if (typeof document !== "undefined") {
            for (const bmp of packet.dirtyBitmaps) {
                if (bmp.width > 0 && bmp.height > 0) {
                    const off = document.createElement("canvas");
                    off.width = bmp.width;
                    off.height = bmp.height;
                    const octx = off.getContext("2d");
                    if (octx && typeof ImageData !== "undefined") {
                        const copy = new Uint8ClampedArray(bmp.rgba.length);
                        copy.set(bmp.rgba);
                        octx.putImageData(
                            new ImageData(copy, bmp.width, bmp.height),
                            0,
                            0,
                        );
                    }
                    this.#bitmaps.set(bmp.id, off);
                }
            }
        }

        if (this.#canvas && this.#ctx) {
            if (
                this.#canvas.width !== packet.width ||
                this.#canvas.height !== packet.height
            ) {
                this.#canvas.width = packet.width;
                this.#canvas.height = packet.height;
            }
            const ctx = this.#ctx;
            ctx.save();
            ctx.setTransform(1, 0, 0, 1, 0, 0);
            ctx.fillStyle = rgbaCss(packet.clear);
            ctx.fillRect(0, 0, packet.width, packet.height);
            this.#execCommands(ctx, packet.commands);
            ctx.restore();
        }

        if (packet.pcmInterleaved.length > 0 && this.#volume > 0) {
            this.#playPcm(packet.pcmInterleaved);
        }

        return packet;
    }

    #execCommands(ctx: CanvasRenderingContext2D, commands: ProxyCommand[]): void {
        let capturingMask = false;
        for (const cmd of commands) {
            switch (cmd.cmd) {
                case "push_mask":
                    ctx.save();
                    ctx.beginPath();
                    capturingMask = true;
                    break;
                case "activate_mask":
                    capturingMask = false;
                    ctx.clip();
                    break;
                case "deactivate_mask":
                    break;
                case "pop_mask":
                    ctx.restore();
                    break;
                case "draw_rect": {
                    ctx.save();
                    const m = cmd.matrix;
                    ctx.transform(m.a, m.b, m.c, m.d, m.tx, m.ty);
                    ctx.fillStyle = rgbaCss(cmd.color);
                    ctx.fillRect(0, 0, 1, 1);
                    ctx.restore();
                    break;
                }
                case "draw_line": {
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
                    ctx.save();
                    const m = cmd.matrix;
                    ctx.transform(m.a, m.b, m.c, m.d, m.tx, m.ty);
                    ctx.strokeStyle = rgbaCss(cmd.color);
                    ctx.strokeRect(0, 0, 1, 1);
                    ctx.restore();
                    break;
                }
                case "render_bitmap": {
                    const bmp = this.#bitmaps.get(cmd.bitmap_id);
                    if (!bmp) {
                        break;
                    }
                    ctx.save();
                    const m = cmd.matrix;
                    ctx.transform(m.a, m.b, m.c, m.d, m.tx, m.ty);
                    ctx.globalAlpha *= Math.max(
                        0,
                        Math.min(1, cmd.color_transform.a_mul),
                    );
                    ctx.imageSmoothingEnabled = cmd.smoothing;
                    const [xMin, yMin, xMax, yMax] = cmd.region;
                    const rw = xMax > xMin ? xMax - xMin : bmp.width;
                    const rh = yMax > yMin ? yMax - yMin : bmp.height;
                    ctx.drawImage(bmp, xMin, yMin, rw, rh, 0, 0, rw, rh);
                    ctx.restore();
                    break;
                }
                case "render_shape": {
                    const shape = this.#shapes.get(cmd.shape_id);
                    if (!shape) {
                        break;
                    }
                    ctx.save();
                    const m = cmd.matrix;
                    ctx.transform(m.a, m.b, m.c, m.d, m.tx, m.ty);
                    for (const path of shape.paths) {
                        if (!capturingMask) {
                            ctx.beginPath();
                        }
                        for (const op of path.ops) {
                            switch (op.op) {
                                case "m":
                                    ctx.moveTo(op.x, op.y);
                                    break;
                                case "l":
                                    ctx.lineTo(op.x, op.y);
                                    break;
                                case "q":
                                    ctx.quadraticCurveTo(op.cx, op.cy, op.x, op.y);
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
                        if (capturingMask) {
                            continue;
                        }
                        if (path.kind === "fill") {
                            const style = this.#resolveStyle(
                                ctx,
                                path.style,
                                cmd.color_transform,
                            );
                            if (style !== null) {
                                ctx.fillStyle = style;
                                ctx.fill(path.even_odd ? "evenodd" : "nonzero");
                            }
                        } else {
                            if (path.is_closed) {
                                ctx.closePath();
                            }
                            const style = this.#resolveStyle(
                                ctx,
                                path.style,
                                cmd.color_transform,
                            );
                            if (style !== null) {
                                ctx.strokeStyle = style;
                                ctx.lineWidth = Math.max(1, path.width);
                                ctx.lineCap = path.cap as CanvasLineCap;
                                ctx.lineJoin = path.join as CanvasLineJoin;
                                ctx.miterLimit = path.miter_limit;
                                ctx.stroke();
                            }
                        }
                    }
                    ctx.restore();
                    break;
                }
                case "blend": {
                    ctx.save();
                    this.#execCommands(ctx, cmd.commands);
                    ctx.restore();
                    break;
                }
                case "render_alpha_mask": {
                    ctx.save();
                    this.#execCommands(ctx, cmd.maskee);
                    ctx.restore();
                    break;
                }
            }
        }
    }

    #resolveStyle(
        ctx: CanvasRenderingContext2D,
        style: ProxyFillStyle,
        ct: ProxyColorTransform,
    ): string | CanvasGradient | CanvasPattern | null {
        switch (style.type) {
            case "color":
                return rgbaCss(style.color, ct);
            case "linear_gradient": {
                const m = style.matrix;
                // Flash gradient space is [-16384..16384] twips = [-819.2..819.2] px
                const x0 = -819.2 * m.a + m.tx;
                const y0 = -819.2 * m.b + m.ty;
                const x1 = 819.2 * m.a + m.tx;
                const y1 = 819.2 * m.b + m.ty;
                const grad = ctx.createLinearGradient(x0, y0, x1, y1);
                for (const s of style.stops) {
                    grad.addColorStop(
                        Math.max(0, Math.min(1, s.ratio)),
                        rgbaCss(s.color, ct),
                    );
                }
                return grad;
            }
            case "radial_gradient": {
                const m = style.matrix;
                const r = Math.max(1, Math.hypot(819.2 * m.a, 819.2 * m.b));
                const fx = m.tx + style.focal_point * 819.2 * m.a;
                const fy = m.ty + style.focal_point * 819.2 * m.b;
                const grad = ctx.createRadialGradient(fx, fy, 0, m.tx, m.ty, r);
                for (const s of style.stops) {
                    grad.addColorStop(
                        Math.max(0, Math.min(1, s.ratio)),
                        rgbaCss(s.color, ct),
                    );
                }
                return grad;
            }
            case "bitmap": {
                const bmp = this.#bitmaps.get(style.bitmap_id);
                if (!bmp) {
                    return null;
                }
                const pat = ctx.createPattern(
                    bmp,
                    style.is_repeating ? "repeat" : "no-repeat",
                );
                if (pat && typeof DOMMatrix !== "undefined") {
                    const m = style.matrix;
                    pat.setTransform(
                        new DOMMatrix([m.a, m.b, m.c, m.d, m.tx, m.ty]),
                    );
                }
                return pat;
            }
        }
    }

    #unlockAudio(): void {
        if (typeof AudioContext === "undefined") {
            return;
        }
        if (!this.#audioCtx) {
            this.#audioCtx = new AudioContext({ sampleRate: 44100 });
            this.#nextAudioTime = 0;
        }
        if (this.#audioCtx.state === "suspended") {
            void this.#audioCtx.resume();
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
        const buffer = ctx.createBuffer(2, frames, 44100);
        const left = buffer.getChannelData(0);
        const right = buffer.getChannelData(1);
        const gain = this.#volume;
        for (let i = 0; i < frames; i++) {
            left[i] = (interleaved[i * 2] ?? 0) * gain;
            right[i] = (interleaved[i * 2 + 1] ?? 0) * gain;
        }
        const src = ctx.createBufferSource();
        src.buffer = buffer;
        src.connect(ctx.destination);
        const now = ctx.currentTime;
        const startAt = Math.max(now + 0.005, this.#nextAudioTime);
        src.start(startAt);
        this.#nextAudioTime = startAt + frames / 44100;
    }

    destroy(): void {
        this.detachCanvas();
        this.clearResources();
        if (this.#audioCtx) {
            void this.#audioCtx.close();
            this.#audioCtx = null;
        }
    }
}
