/**
 * Canonical xxHash64, 4 KB linear-memory page-delta diff/patch, and Web Streams gzip helpers.
 * Matches `det-vm/src/format.rs` bit-for-bit.
 */

import type { ReplayInputEvent, SaveStateHeader } from "./types.js";

export const PAGE_SIZE = 4096;

const MASK64 = 0xffff_ffff_ffff_ffffn;
const P1 = 0x9e37_79b1_85eb_ca87n;
const P2 = 0xc2b2_ae3d_27d4_eb4fn;
const P3 = 0x1656_67b1_9e37_79f9n;
const P4 = 0x85eb_ca77_c2b2_ae63n;
const P5 = 0x27d4_eb2f_1656_67c5n;

function rotl64(x: bigint, r: bigint): bigint {
    return ((x << r) | (x >> (64n - r))) & MASK64;
}

function mul64(a: bigint, b: bigint): bigint {
    return (a * b) & MASK64;
}

function add64(a: bigint, b: bigint): bigint {
    return (a + b) & MASK64;
}

function xxhRound(acc: bigint, input: bigint): bigint {
    return mul64(rotl64(add64(acc, mul64(input, P2)), 31n), P1);
}

function xxhMergeRound(acc: bigint, val: bigint): bigint {
    const v = xxhRound(0n, val);
    return add64(mul64(acc ^ v, P1), P4);
}

function readU64LE(data: Uint8Array, offset: number): bigint {
    const lo =
        BigInt(data[offset] ?? 0) |
        (BigInt(data[offset + 1] ?? 0) << 8n) |
        (BigInt(data[offset + 2] ?? 0) << 16n) |
        (BigInt(data[offset + 3] ?? 0) << 24n);
    const hi =
        BigInt(data[offset + 4] ?? 0) |
        (BigInt(data[offset + 5] ?? 0) << 8n) |
        (BigInt(data[offset + 6] ?? 0) << 16n) |
        (BigInt(data[offset + 7] ?? 0) << 24n);
    return lo | (hi << 32n);
}

function readU32LE(data: Uint8Array, offset: number): bigint {
    return (
        BigInt(data[offset] ?? 0) |
        (BigInt(data[offset + 1] ?? 0) << 8n) |
        (BigInt(data[offset + 2] ?? 0) << 16n) |
        (BigInt(data[offset + 3] ?? 0) << 24n)
    );
}

/**
 * Canonical 64-bit xxHash64 matching Rust `det_vm::format::xxhash64`.
 */
export function xxHash64(data: Uint8Array, seed: bigint = 0n): bigint {
    const len = data.length;
    let idx = 0;
    let h: bigint;

    if (len >= 32) {
        let v1 = add64(add64(seed, P1), P2);
        let v2 = add64(seed, P2);
        let v3 = seed & MASK64;
        let v4 = (seed - P1) & MASK64;

        while (idx + 32 <= len) {
            v1 = xxhRound(v1, readU64LE(data, idx));
            v2 = xxhRound(v2, readU64LE(data, idx + 8));
            v3 = xxhRound(v3, readU64LE(data, idx + 16));
            v4 = xxhRound(v4, readU64LE(data, idx + 24));
            idx += 32;
        }

        h = add64(
            add64(rotl64(v1, 1n), rotl64(v2, 7n)),
            add64(rotl64(v3, 12n), rotl64(v4, 18n)),
        );
        h = xxhMergeRound(h, v1);
        h = xxhMergeRound(h, v2);
        h = xxhMergeRound(h, v3);
        h = xxhMergeRound(h, v4);
    } else {
        h = add64(seed, P5);
    }

    h = add64(h, BigInt(len));

    while (idx + 8 <= len) {
        const k1 = xxhRound(0n, readU64LE(data, idx));
        h ^= k1;
        h = add64(mul64(rotl64(h, 27n), P1), P4);
        idx += 8;
    }

    if (idx + 4 <= len) {
        const v = readU32LE(data, idx);
        h ^= mul64(v, P1);
        h = add64(mul64(rotl64(h, 23n), P2), P3);
        idx += 4;
    }

    while (idx < len) {
        const v = BigInt(data[idx] ?? 0);
        h ^= mul64(v, P5);
        h = mul64(rotl64(h, 11n), P1);
        idx += 1;
    }

    h ^= h >> 33n;
    h = mul64(h, P2);
    h ^= h >> 29n;
    h = mul64(h, P3);
    h ^= h >> 32n;
    return h & MASK64;
}

export function formatHex64(val: bigint): string {
    return (val & MASK64).toString(16).padStart(16, "0");
}

function pagesEqual(
    baseline: Uint8Array,
    current: Uint8Array,
    start: number,
    end: number,
): boolean {
    if (end > baseline.length) {
        return false;
    }
    // Fast 32-bit word comparison when aligned
    const len = end - start;
    if ((start & 3) === 0 && (len & 3) === 0) {
        const b32 = new Uint32Array(
            baseline.buffer,
            baseline.byteOffset + start,
            len >>> 2,
        );
        const c32 = new Uint32Array(
            current.buffer,
            current.byteOffset + start,
            len >>> 2,
        );
        for (let i = 0; i < b32.length; i++) {
            if (b32[i] !== c32[i]) {
                return false;
            }
        }
        return true;
    }
    for (let i = start; i < end; i++) {
        if (baseline[i] !== current[i]) {
            return false;
        }
    }
    return true;
}

function isPageAllZero(buf: Uint8Array, start: number, end: number): boolean {
    const len = end - start;
    if ((start & 3) === 0 && (len & 3) === 0) {
        const u32 = new Uint32Array(
            buf.buffer,
            buf.byteOffset + start,
            len >>> 2,
        );
        for (let i = 0; i < u32.length; i++) {
            if (u32[i] !== 0) {
                return false;
            }
        }
        return true;
    }
    for (let i = start; i < end; i++) {
        if (buf[i] !== 0) {
            return false;
        }
    }
    return true;
}

/**
 * Strips trailing all-zero 4 KB pages beyond `baseline.length` so WebAssembly
 * instances that grew linear memory further in the past produce identical
 * page deltas and `getStateHash()` digests after restoring an earlier snapshot.
 */
function effectiveMemoryLength(baseline: Uint8Array, current: Uint8Array): number {
    if (current.length <= baseline.length) {
        return current.length;
    }
    let eff = current.length;
    while (eff > baseline.length) {
        const pageStart = Math.max(
            baseline.length,
            Math.floor((eff - 1) / PAGE_SIZE) * PAGE_SIZE,
        );
        if (!isPageAllZero(current, pageStart, eff)) {
            break;
        }
        eff = pageStart;
    }
    return eff;
}

export interface PageDeltaRawResult {
    raw: Uint8Array;
    dirtyPages: number;
    stateHash: bigint;
}

/**
 * Diffs `current` WASM linear memory against `baseline` (T0) in 4 KB pages.
 * Produces the exact wire format of `det_vm::format::PageDeltaCodec::encode_raw`
 * and simultaneously computes the dirty-page xxHash64 digest.
 */
export function encodePageDeltaRaw(
    baseline: Uint8Array,
    current: Uint8Array,
): PageDeltaRawResult {
    const effLen = effectiveMemoryLength(baseline, current);
    const totalPages = Math.ceil(effLen / PAGE_SIZE);
    const dirtyIndices: number[] = [];

    const lenBuf = new Uint8Array(8);
    new DataView(lenBuf.buffer).setBigUint64(0, BigInt(effLen), true);
    let stateHash = xxHash64(lenBuf, 0x5246_4454n);
    const mixBuf = new Uint8Array(16);
    const mixView = new DataView(mixBuf.buffer);

    for (let pageIdx = 0; pageIdx < totalPages; pageIdx++) {
        const start = pageIdx * PAGE_SIZE;
        const end = Math.min(start + PAGE_SIZE, effLen);
        if (!pagesEqual(baseline, current, start, end)) {
            dirtyIndices.push(pageIdx);
            const slice = current.subarray(start, end);
            const pageHash = xxHash64(slice, BigInt(pageIdx));
            mixView.setBigUint64(0, stateHash, true);
            mixView.setBigUint64(8, pageHash, true);
            stateHash = xxHash64(mixBuf, BigInt(pageIdx));
        }
    }

    let totalBytes = 8;
    for (const pageIdx of dirtyIndices) {
        const start = pageIdx * PAGE_SIZE;
        const end = Math.min(start + PAGE_SIZE, effLen);
        totalBytes += 6 + (end - start);
    }

    const raw = new Uint8Array(totalBytes);
    const view = new DataView(raw.buffer);
    view.setUint32(0, effLen, true);
    view.setUint32(4, dirtyIndices.length, true);

    let offset = 8;
    for (const pageIdx of dirtyIndices) {
        const start = pageIdx * PAGE_SIZE;
        const end = Math.min(start + PAGE_SIZE, effLen);
        const pageLen = end - start;
        view.setUint32(offset, pageIdx, true);
        view.setUint16(offset + 4, pageLen, true);
        offset += 6;
        raw.set(current.subarray(start, end), offset);
        offset += pageLen;
    }

    return {
        raw,
        dirtyPages: dirtyIndices.length,
        stateHash,
    };
}

/**
 * Fast xxHash64 over only dirty 4 KB pages vs `baseline` without allocating a delta buffer.
 */
export function hashDirtyPages(
    baseline: Uint8Array,
    current: Uint8Array,
): bigint {
    const effLen = effectiveMemoryLength(baseline, current);
    const totalPages = Math.ceil(effLen / PAGE_SIZE);
    const lenBuf = new Uint8Array(8);
    new DataView(lenBuf.buffer).setBigUint64(0, BigInt(effLen), true);
    let stateHash = xxHash64(lenBuf, 0x5246_4454n);
    const mixBuf = new Uint8Array(16);
    const mixView = new DataView(mixBuf.buffer);

    for (let pageIdx = 0; pageIdx < totalPages; pageIdx++) {
        const start = pageIdx * PAGE_SIZE;
        const end = Math.min(start + PAGE_SIZE, effLen);
        if (!pagesEqual(baseline, current, start, end)) {
            const pageHash = xxHash64(
                current.subarray(start, end),
                BigInt(pageIdx),
            );
            mixView.setBigUint64(0, stateHash, true);
            mixView.setBigUint64(8, pageHash, true);
            stateHash = xxHash64(mixBuf, BigInt(pageIdx));
        }
    }
    return stateHash;
}

/**
 * Applies a raw 4 KB page delta onto `baseline` and writes the restored linear
 * memory directly into `targetMemory` (growing `targetMemory` if required).
 * Returns `{ targetLen, dirtyPages }`.
 */
export function applyPageDeltaToWasmMemory(
    baseline: Uint8Array,
    deltaRaw: Uint8Array,
    targetMemory: WebAssembly.Memory,
): { targetLen: number; dirtyPages: number } {
    if (deltaRaw.length < 8) {
        throw new Error("Corrupt page delta: shorter than 8-byte header");
    }
    const view = new DataView(
        deltaRaw.buffer,
        deltaRaw.byteOffset,
        deltaRaw.byteLength,
    );
    const targetLen = view.getUint32(0, true);
    const dirtyPages = view.getUint32(4, true);

    const currentByteLen = targetMemory.buffer.byteLength;
    if (targetLen > currentByteLen) {
        const wasmPageSize = 65536;
        const neededPages = Math.ceil(
            (targetLen - currentByteLen) / wasmPageSize,
        );
        targetMemory.grow(neededPages);
    }

    const mem = new Uint8Array(targetMemory.buffer);
    const copyLen = Math.min(baseline.length, targetLen);
    mem.set(baseline.subarray(0, copyLen), 0);
    if (mem.length > copyLen) {
        mem.fill(0, copyLen, mem.length);
    }

    let offset = 8;
    for (let i = 0; i < dirtyPages; i++) {
        if (offset + 6 > deltaRaw.length) {
            throw new Error("Truncated page delta entry header");
        }
        const pageIdx = view.getUint32(offset, true);
        const pageLen = view.getUint16(offset + 4, true);
        offset += 6;
        const dstStart = pageIdx * PAGE_SIZE;
        if (offset + pageLen > deltaRaw.length || dstStart + pageLen > mem.length) {
            throw new Error(
                `Page delta out of bounds at page ${pageIdx} (len=${pageLen})`,
            );
        }
        mem.set(deltaRaw.subarray(offset, offset + pageLen), dstStart);
        offset += pageLen;
    }

    return { targetLen, dirtyPages };
}

/**
 * Compresses bytes with gzip using Web Streams (`CompressionStream`), zero external deps.
 */
export async function gzipCompress(data: Uint8Array): Promise<Uint8Array> {
    const cs = new CompressionStream("gzip");
    const writer = cs.writable.getWriter();
    const copy = new Uint8Array(data.byteLength);
    copy.set(data);
    const writePromise = writer.write(copy).then(() => writer.close());
    const reader = cs.readable.getReader();
    const chunks: Uint8Array[] = [];
    let total = 0;
    for (;;) {
        const { done, value } = await reader.read();
        if (done) {
            break;
        }
        if (value) {
            chunks.push(value);
            total += value.byteLength;
        }
    }
    await writePromise;
    const out = new Uint8Array(total);
    let pos = 0;
    for (const chunk of chunks) {
        out.set(chunk, pos);
        pos += chunk.byteLength;
    }
    return out;
}

/**
 * Decompresses gzip bytes using Web Streams (`DecompressionStream`), zero external deps.
 */
export async function gzipDecompress(data: Uint8Array): Promise<Uint8Array> {
    const ds = new DecompressionStream("gzip");
    const writer = ds.writable.getWriter();
    const copy = new Uint8Array(data.byteLength);
    copy.set(data);
    const writePromise = writer.write(copy).then(() => writer.close());
    const reader = ds.readable.getReader();
    const chunks: Uint8Array[] = [];
    let total = 0;
    for (;;) {
        const { done, value } = await reader.read();
        if (done) {
            break;
        }
        if (value) {
            chunks.push(value);
            total += value.byteLength;
        }
    }
    await writePromise;
    const out = new Uint8Array(total);
    let pos = 0;
    for (const chunk of chunks) {
        out.set(chunk, pos);
        pos += chunk.byteLength;
    }
    return out;
}


export interface ParsedSaveStateEnvelope {
    header: SaveStateHeader;
    canonicalRecipe: Uint8Array | null;
    pageDeltaGz: Uint8Array | null;
}

/**
 * Pure-JS parser for the `RFSS` v1 save-state envelope.
 * Avoids touching WASM linear memory before `applyPageDeltaToWasmMemory()` so
 * restoring a snapshot never grows or mutates the target WASM heap beforehand.
 */
export function parseSaveStateEnvelope(
    bytes: Uint8Array,
): ParsedSaveStateEnvelope {
    if (bytes.length < 6) {
        throw new Error("Save state blob too short");
    }
    if (
        bytes[0] !== 0x52 || // 'R'
        bytes[1] !== 0x46 || // 'F'
        bytes[2] !== 0x53 || // 'S'
        bytes[3] !== 0x53 // 'S'
    ) {
        throw new Error("Invalid save state magic (expected RFSS)");
    }

    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const formatVersion = view.getUint16(4, true);
    if (formatVersion !== 1) {
        throw new Error(`Unsupported save state format version: ${formatVersion}`);
    }

    let pos = 6;
    const decoder = new TextDecoder();

    const readVarUint = (): number => {
        let result = 0;
        let shift = 0;
        for (;;) {
            if (pos >= bytes.length) {
                throw new Error("Unexpected EOF reading varuint");
            }
            const b = bytes[pos++]!;
            result += (b & 0x7f) * 2 ** shift;
            if ((b & 0x80) === 0) {
                return result;
            }
            shift += 7;
            if (shift > 49) {
                throw new Error("Varuint overflow");
            }
        }
    };

    const readBytes = (): Uint8Array => {
        const len = readVarUint();
        if (pos + len > bytes.length) {
            throw new Error("Unexpected EOF reading byte slice");
        }
        const slice = bytes.subarray(pos, pos + len);
        pos += len;
        return slice;
    };

    const readStr = (): string => decoder.decode(readBytes());

    const wasmBuildId = readStr();
    const ruffleCommit = readStr();

    if (pos + 32 + 4 + 8 + 8 + 8 + 4 + 8 + 1 > bytes.length) {
        throw new Error("Truncated RFSS header");
    }

    let swfSha256 = "";
    for (let i = 0; i < 32; i++) {
        swfSha256 += bytes[pos + i]!.toString(16).padStart(2, "0");
    }
    pos += 32;

    const frameIndex = view.getUint32(pos, true);
    pos += 4;
    const seedLo = view.getUint32(pos, true);
    const seedHi = view.getUint32(pos + 4, true);
    pos += 8;
    const startEpochMs = Number(view.getBigInt64(pos, true));
    pos += 8;
    const fixedFps = view.getFloat64(pos, true);
    pos += 8;
    const rawMemLen = view.getUint32(pos, true);
    pos += 4;
    const stateHash = formatHex64(view.getBigUint64(pos, true));
    pos += 8;

    const flags = bytes[pos++]!;
    const hasCanonicalRecipe = (flags & 1) !== 0;
    const hasPageDelta = (flags & 2) !== 0;
    const hasSols = (flags & 4) !== 0;

    const canonicalRecipe = hasCanonicalRecipe ? readBytes() : null;
    const pageDeltaGz = hasPageDelta ? readBytes() : null;
    if (hasSols) {
        readBytes();
    }

    let assetManifestSha256: string | null = null;
    if (pos < bytes.length) {
        const tlvCount = readVarUint();
        for (let i = 0; i < tlvCount; i++) {
            if (pos + 2 > bytes.length) {
                throw new Error("Unexpected EOF reading RFSS TLV tag");
            }
            const tag = view.getUint16(pos, true);
            pos += 2;
            const val = readBytes();
            if (tag === 0x0001 && val.length === 32) {
                let hex = "";
                for (let j = 0; j < 32; j++) {
                    hex += val[j]!.toString(16).padStart(2, "0");
                }
                assetManifestSha256 = hex;
            }
        }
    }

    return {
        header: {
            format_version: formatVersion,
            wasm_build_id: wasmBuildId,
            ruffle_commit: ruffleCommit,
            swf_sha256: swfSha256,
            asset_manifest_sha256: assetManifestSha256,
            frame_index: frameIndex,
            seed_lo: seedLo,
            seed_hi: seedHi,
            start_epoch_ms: startEpochMs,
            fixed_fps: fixedFps,
            raw_mem_len: rawMemLen,
            state_hash: stateHash,
            has_canonical_recipe: hasCanonicalRecipe,
            has_page_delta: hasPageDelta,
            sol_count: hasSols ? 1 : 0,
        },
        canonicalRecipe,
        pageDeltaGz,
    };
}

const textEncoder = new TextEncoder();

function pushVarUint(out: number[], val: number): void {
    let v = Math.max(0, Math.floor(val));
    for (;;) {
        let byte = v & 0x7f;
        v = Math.floor(v / 128);
        if (v !== 0) {
            byte |= 0x80;
        }
        out.push(byte);
        if (v === 0) {
            break;
        }
    }
}

const f32Scratch = new ArrayBuffer(4);
const f32View = new DataView(f32Scratch);
const f32Bytes = new Uint8Array(f32Scratch);

function pushF32Quantized(out: number[], v: number): void {
    f32View.setFloat32(0, v, true);
    out.push(f32Bytes[0]!, f32Bytes[1]!, f32Bytes[2]!, f32Bytes[3]!);
}

function pushStr(out: number[], s: string): void {
    const encoded = textEncoder.encode(s);
    pushVarUint(out, encoded.length);
    for (let i = 0; i < encoded.length; i++) {
        out.push(encoded[i]!);
    }
}

/**
 * Encodes a single frame's input events into compact binary matching Rust `decode_input_batch`.
 * Eliminates JSON stringify/parse overhead on the 60 fps `stepFrame()` hot path.
 */
export function encodeInputBatch(events: ReplayInputEvent[]): Uint8Array {
    if (events.length === 0) {
        return new Uint8Array(0);
    }
    const out: number[] = [];
    pushVarUint(out, events.length);
    for (const ev of events) {
        switch (ev.kind) {
            case "mouse_move":
                out.push(0);
                pushF32Quantized(out, ev.x);
                pushF32Quantized(out, ev.y);
                break;
            case "mouse_down":
                out.push(1);
                pushF32Quantized(out, ev.x);
                pushF32Quantized(out, ev.y);
                out.push(ev.button & 0xff);
                break;
            case "mouse_up":
                out.push(2);
                pushF32Quantized(out, ev.x);
                pushF32Quantized(out, ev.y);
                out.push(ev.button & 0xff);
                break;
            case "mouse_leave":
                out.push(3);
                break;
            case "mouse_wheel":
                out.push(4);
                pushF32Quantized(out, ev.delta_lines);
                break;
            case "key_down":
                out.push(5);
                pushStr(out, ev.code);
                pushStr(out, ev.key);
                out.push(ev.location & 0xff);
                break;
            case "key_up":
                out.push(6);
                pushStr(out, ev.code);
                pushStr(out, ev.key);
                out.push(ev.location & 0xff);
                break;
            case "text_input":
                out.push(7);
                pushVarUint(out, ev.codepoint >>> 0);
                break;
            case "focus_gained":
                out.push(8);
                break;
            case "focus_lost":
                out.push(9);
                break;
        }
    }
    return new Uint8Array(out);
}

/**
 * Packs a virtual asset bundle (`Record<string, Uint8Array>`) into binary format
 * for `WasmDeterministicVm.new_with_assets`.
 */
export function packAssetsBundle(
    assets?: Record<string, Uint8Array>,
): Uint8Array {
    if (!assets) {
        return new Uint8Array(0);
    }
    const keys = Object.keys(assets).sort();
    if (keys.length === 0) {
        return new Uint8Array(0);
    }
    const entries: Array<{ urlBytes: Uint8Array; data: Uint8Array }> = [];
    let total = 4;
    for (const k of keys) {
        const data = assets[k]!;
        const urlBytes = textEncoder.encode(k);
        total += 4 + urlBytes.byteLength + 4 + data.byteLength;
        entries.push({ urlBytes, data });
    }
    const out = new Uint8Array(total);
    const view = new DataView(out.buffer);
    let pos = 0;
    view.setUint32(pos, entries.length, true);
    pos += 4;
    for (const { urlBytes, data } of entries) {
        view.setUint32(pos, urlBytes.byteLength, true);
        pos += 4;
        out.set(urlBytes, pos);
        pos += urlBytes.byteLength;
        view.setUint32(pos, data.byteLength, true);
        pos += 4;
        out.set(data, pos);
        pos += data.byteLength;
    }
    return out;
}

export interface PackedCheckpointInput {
    frameIndex: number;
    stateHash: bigint;
    pageDeltaGz: Uint8Array;
}

/**
 * Packs compressed replay checkpoints into compact binary for `export_replay_with_log`.
 */
export function packCheckpointsBin(
    checkpoints: PackedCheckpointInput[],
): Uint8Array {
    if (checkpoints.length === 0) {
        return new Uint8Array(0);
    }
    let total = 4;
    for (const cp of checkpoints) {
        total += 16 + cp.pageDeltaGz.byteLength;
    }
    const out = new Uint8Array(total);
    const view = new DataView(out.buffer);
    let pos = 0;
    view.setUint32(pos, checkpoints.length, true);
    pos += 4;
    for (const cp of checkpoints) {
        view.setUint32(pos, cp.frameIndex >>> 0, true);
        pos += 4;
        view.setUint32(pos, Number(cp.stateHash & 0xffff_ffffn), true);
        pos += 4;
        view.setUint32(pos, Number((cp.stateHash >> 32n) & 0xffff_ffffn), true);
        pos += 4;
        view.setUint32(pos, cp.pageDeltaGz.byteLength, true);
        pos += 4;
        out.set(cp.pageDeltaGz, pos);
        pos += cp.pageDeltaGz.byteLength;
    }
    return out;
}
