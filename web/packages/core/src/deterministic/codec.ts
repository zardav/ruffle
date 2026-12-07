/**
 * Canonical xxHash64, 4 KB linear-memory page-delta diff/patch, and Web Streams gzip helpers.
 * Matches `det-vm/src/format.rs` bit-for-bit.
 */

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
    const totalPages = Math.ceil(current.length / PAGE_SIZE);
    const dirtyIndices: number[] = [];

    const lenBuf = new Uint8Array(8);
    new DataView(lenBuf.buffer).setBigUint64(0, BigInt(current.length), true);
    let stateHash = xxHash64(lenBuf, 0x5246_4454n);
    const mixBuf = new Uint8Array(16);
    const mixView = new DataView(mixBuf.buffer);

    for (let pageIdx = 0; pageIdx < totalPages; pageIdx++) {
        const start = pageIdx * PAGE_SIZE;
        const end = Math.min(start + PAGE_SIZE, current.length);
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
        const end = Math.min(start + PAGE_SIZE, current.length);
        totalBytes += 6 + (end - start);
    }

    const raw = new Uint8Array(totalBytes);
    const view = new DataView(raw.buffer);
    view.setUint32(0, current.length, true);
    view.setUint32(4, dirtyIndices.length, true);

    let offset = 8;
    for (const pageIdx of dirtyIndices) {
        const start = pageIdx * PAGE_SIZE;
        const end = Math.min(start + PAGE_SIZE, current.length);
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
    const totalPages = Math.ceil(current.length / PAGE_SIZE);
    const lenBuf = new Uint8Array(8);
    new DataView(lenBuf.buffer).setBigUint64(0, BigInt(current.length), true);
    let stateHash = xxHash64(lenBuf, 0x5246_4454n);
    const mixBuf = new Uint8Array(16);
    const mixView = new DataView(mixBuf.buffer);

    for (let pageIdx = 0; pageIdx < totalPages; pageIdx++) {
        const start = pageIdx * PAGE_SIZE;
        const end = Math.min(start + PAGE_SIZE, current.length);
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
    if (targetLen > copyLen) {
        mem.fill(0, copyLen, targetLen);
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
