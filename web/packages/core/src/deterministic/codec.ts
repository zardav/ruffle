/**
 * Canonical xxHash64, 4 KB linear-memory page-delta diff/patch, and Web Streams gzip helpers.
 * Matches `det-vm/src/format.rs` bit-for-bit.
 */

import type {
    ReplayCheckpointMeta,
    ReplayHeader,
    ReplayInputEvent,
    ReplayInputEventBase,
    ReplayInspection,
    RgbaDiffOptions,
    RgbaDiffResult,
    SaveStateHeader,
    SaveStateInspection,
    StampedReplayEvent,
} from "./types.js";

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
 * Pure-JS fallback xxHash64 matching Rust `det_vm::format::xxhash64` bit-for-bit.
 * Used only when inline WASM compilation is unavailable (e.g. strict CSP without wasm-unsafe-eval).
 */
function xxHash64Js(data: Uint8Array, seed: bigint = 0n): bigint {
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

// --- Inline 2.1 KB standalone WASM xxHash64 + 64-bit page-diff accelerator ---
// Fixed 1 MiB private scratch memory (never touches or imports VM linear memory).
// Accelerates hashBaselineT0 (~300x), hashDirtyPages (~100x), 4 KB page diffing (~2.2x),
// and slicing-by-4 IEEE CRC-32 with 7.5x fewer JS<->WASM boundary crossings.
const WASM_ACCEL_CHUNK_PAGES = 120; // 480 KB = 120 pages
const WASM_ACCEL_CHUNK = WASM_ACCEL_CHUNK_PAGES * 4096; // 480 KB
const WASM_ACCEL_CRC_CHUNK = WASM_ACCEL_CHUNK * 2; // 960 KB (reuses A+B scratch buffers)
const WASM_ACCEL_A_PTR = 16384;
const WASM_ACCEL_B_PTR = WASM_ACCEL_A_PTR + WASM_ACCEL_CHUNK;
const WASM_ACCEL_IDX_PTR = 256;
const WASM_ACCEL_SEQ_IDX_PTR = 1024; // 120 x 4 = 480 B sequential [0..119] indices for grown pages
const WASM_ACCEL_STATE_PTR = 64;
const WASM_ACCEL_CRC_TBL_PTR = 4096; // 8 x 256 x 4 = 8192 B slicing-by-8 IEEE CRC32 LUT (4096..12288)

interface WasmHashDiffAccel {
    u8: Uint8Array;
    dv: DataView;
    hashBlock: (ptr: number, len: number, seedLo: number, seedHi: number) => void;
    xxhInit: (seedLo: number, seedHi: number) => void;
    xxhUpdate32: (ptr: number, len32: number) => void;
    xxhFinal: (
        ptr: number,
        remLen: number,
        totalLo: number,
        totalHi: number,
        seedLo: number,
        seedHi: number,
    ) => void;
    scanDiff: (
        aPtr: number,
        bPtr: number,
        pageCount: number,
        outPtr: number,
    ) => number;
    hashDirtyChunk: (
        bPtr: number,
        idxPtr: number,
        count: number,
        basePage: number,
        statePtr: number,
    ) => void;
    crc32Slice4: (
        ptr: number,
        len: number,
        crc: number,
        tblPtr: number,
    ) => number;
}

let cachedWasmAccel: WasmHashDiffAccel | null | undefined;

function buildWasmHashDiffAccel(): WasmHashDiffAccel | null {
    if (
        typeof WebAssembly === "undefined" ||
        typeof WebAssembly.Module !== "function" ||
        typeof WebAssembly.Instance !== "function"
    ) {
        return null;
    }
    try {
        const uleb = (v: number): number[] => {
            const out: number[] = [];
            let x = v >>> 0;
            do {
                let b = x & 0x7f;
                x >>>= 7;
                if (x !== 0) {
                    b |= 0x80;
                }
                out.push(b);
            } while (x !== 0);
            return out;
        };
        const sleb64 = (v: bigint): number[] => {
            let x = BigInt.asIntN(64, v);
            const out: number[] = [];
            for (;;) {
                const b = Number(x & 0x7fn);
                x >>= 7n;
                if (
                    (x === 0n && (b & 0x40) === 0) ||
                    (x === -1n && (b & 0x40) !== 0)
                ) {
                    out.push(b);
                    break;
                }
                out.push(b | 0x80);
            }
            return out;
        };
        const sec = (id: number, body: number[]): number[] => [
            id,
            ...uleb(body.length),
            ...body,
        ];
        const vec = (items: ReadonlyArray<number | readonly number[]>): number[] => [
            ...uleb(items.length),
            ...items.flat(),
        ];
        const encStr = (s: string): number[] => {
            const b: number[] = [];
            for (let i = 0; i < s.length; i++) {
                b.push(s.charCodeAt(i));
            }
            return [...uleb(b.length), ...b];
        };

        const I32 = 0x7f;
        const I64 = 0x7e;
        const i64c = (v: bigint): number[] => [0x42, ...sleb64(v)];
        const i32c = (v: number): number[] => [0x41, ...uleb(v)];
        const lget = (i: number): number[] => [0x20, ...uleb(i)];
        const lset = (i: number): number[] => [0x21, ...uleb(i)];
        const ltee = (i: number): number[] => [0x22, ...uleb(i)];
        const roundOps = (accIdx: number, inOps: number[]): number[] => [
            ...lget(accIdx),
            ...inOps,
            ...i64c(P2),
            0x7e,
            0x7c,
            ...i64c(31n),
            0x89,
            ...i64c(P1),
            0x7e,
        ];
        const mergeRoundOps = (hIdx: number, vIdx: number): number[] => [
            ...lget(hIdx),
            ...lget(vIdx),
            ...i64c(P2),
            0x7e,
            ...i64c(31n),
            0x89,
            ...i64c(P1),
            0x7e,
            0x85,
            ...i64c(P1),
            0x7e,
            ...i64c(P4),
            0x7c,
        ];

        // Fn 0: hashBlock(ptr:0, len:1, seedLo:2, seedHi:3) -> stores u64 at mem[0]
        const fnHashBlock = [
            ...vec([
                [6, I64],
                [2, I32],
            ]),
            ...lget(2), 0xad, ...lget(3), 0xad, ...i64c(32n), 0x86, 0x84, ...lset(4),
            ...lget(0), ...lget(1), 0x6a, ...lset(10),
            ...lget(1), ...i32c(32), 0x4f,
            0x04, 0x40,
                ...lget(4), ...i64c(P1), 0x7c, ...i64c(P2), 0x7c, ...lset(5),
                ...lget(4), ...i64c(P2), 0x7c, ...lset(6),
                ...lget(4), ...lset(7),
                ...lget(4), ...i64c(P1), 0x7d, ...lset(8),
                ...lget(10), ...i32c(32), 0x6b, ...lset(11),
                0x03, 0x40,
                    ...roundOps(5, [...lget(0), 0x29, 0x00, 0x00]), ...lset(5),
                    ...roundOps(6, [...lget(0), 0x29, 0x00, 0x08]), ...lset(6),
                    ...roundOps(7, [...lget(0), 0x29, 0x00, 0x10]), ...lset(7),
                    ...roundOps(8, [...lget(0), 0x29, 0x00, 0x18]), ...lset(8),
                    ...lget(0), ...i32c(32), 0x6a, ...ltee(0), ...lget(11), 0x4d, 0x0d, 0x00,
                0x0b,
                ...lget(5), ...i64c(1n), 0x89, ...lget(6), ...i64c(7n), 0x89, 0x7c,
                ...lget(7), ...i64c(12n), 0x89, 0x7c, ...lget(8), ...i64c(18n), 0x89, 0x7c, ...lset(9),
                ...mergeRoundOps(9, 5), ...lset(9),
                ...mergeRoundOps(9, 6), ...lset(9),
                ...mergeRoundOps(9, 7), ...lset(9),
                ...mergeRoundOps(9, 8), ...lset(9),
            0x05,
                ...lget(4), ...i64c(P5), 0x7c, ...lset(9),
            0x0b,
            ...lget(9), ...lget(1), 0xad, 0x7c, ...lset(9),
            0x02, 0x40, 0x03, 0x40,
                ...lget(0), ...i32c(8), 0x6a, ...lget(10), 0x4b, 0x0d, 0x01,
                ...lget(9), ...lget(0), 0x29, 0x00, 0x00, ...i64c(P2), 0x7e, ...i64c(31n), 0x89, ...i64c(P1), 0x7e,
                0x85, ...i64c(27n), 0x89, ...i64c(P1), 0x7e, ...i64c(P4), 0x7c, ...lset(9),
                ...lget(0), ...i32c(8), 0x6a, ...lset(0), 0x0c, 0x00,
            0x0b, 0x0b,
            ...lget(0), ...i32c(4), 0x6a, ...lget(10), 0x4d,
            0x04, 0x40,
                ...lget(9), ...lget(0), 0x35, 0x00, 0x00, ...i64c(P1), 0x7e,
                0x85, ...i64c(23n), 0x89, ...i64c(P2), 0x7e, ...i64c(P3), 0x7c, ...lset(9),
                ...lget(0), ...i32c(4), 0x6a, ...lset(0),
            0x0b,
            0x02, 0x40, 0x03, 0x40,
                ...lget(0), ...lget(10), 0x4f, 0x0d, 0x01,
                ...lget(9), ...lget(0), 0x31, 0x00, 0x00, ...i64c(P5), 0x7e,
                0x85, ...i64c(11n), 0x89, ...i64c(P1), 0x7e, ...lset(9),
                ...lget(0), ...i32c(1), 0x6a, ...lset(0), 0x0c, 0x00,
            0x0b, 0x0b,
            ...lget(9), ...lget(9), ...i64c(33n), 0x88, 0x85, ...i64c(P2), 0x7e, ...ltee(9),
            ...lget(9), ...i64c(29n), 0x88, 0x85, ...i64c(P3), 0x7e, ...ltee(9),
            ...lget(9), ...i64c(32n), 0x88, 0x85, ...lset(9),
            ...i32c(0), ...lget(9), 0x37, 0x00, 0x00,
            0x0b,
        ];

        // Fn 1: xxhInit(seedLo:0, seedHi:1) -> stores v1..v4 at mem[0..32]
        const fnXxhInit = [
            ...vec([[1, I64]]),
            ...lget(0), 0xad, ...lget(1), 0xad, ...i64c(32n), 0x86, 0x84, ...lset(2),
            ...i32c(0), ...lget(2), ...i64c(P1), 0x7c, ...i64c(P2), 0x7c, 0x37, 0x03, 0x00,
            ...i32c(8), ...lget(2), ...i64c(P2), 0x7c, 0x37, 0x03, 0x00,
            ...i32c(16), ...lget(2), 0x37, 0x03, 0x00,
            ...i32c(24), ...lget(2), ...i64c(P1), 0x7d, 0x37, 0x03, 0x00,
            0x0b,
        ];

        // Fn 2: xxhUpdate32(ptr:0, len32:1) -> processes multiple-of-32 stripe block
        const fnXxhUpdate32 = [
            ...vec([
                [4, I64],
                [1, I32],
            ]),
            ...lget(0), ...lget(1), 0x6a, ...lset(6),
            ...i32c(0), 0x29, 0x03, 0x00, ...lset(2),
            ...i32c(8), 0x29, 0x03, 0x00, ...lset(3),
            ...i32c(16), 0x29, 0x03, 0x00, ...lset(4),
            ...i32c(24), 0x29, 0x03, 0x00, ...lset(5),
            0x03, 0x40,
                ...roundOps(2, [...lget(0), 0x29, 0x00, 0x00]), ...lset(2),
                ...roundOps(3, [...lget(0), 0x29, 0x00, 0x08]), ...lset(3),
                ...roundOps(4, [...lget(0), 0x29, 0x00, 0x10]), ...lset(4),
                ...roundOps(5, [...lget(0), 0x29, 0x00, 0x18]), ...lset(5),
                ...lget(0), ...i32c(32), 0x6a, ...ltee(0), ...lget(6), 0x49, 0x0d, 0x00,
            0x0b,
            ...i32c(0), ...lget(2), 0x37, 0x03, 0x00,
            ...i32c(8), ...lget(3), 0x37, 0x03, 0x00,
            ...i32c(16), ...lget(4), 0x37, 0x03, 0x00,
            ...i32c(24), ...lget(5), 0x37, 0x03, 0x00,
            0x0b,
        ];

        // Fn 3: xxhFinal(ptr:0, remLen:1, totalLo:2, totalHi:3, seedLo:4, seedHi:5)
        const fnXxhFinal = [
            ...vec([
                [6, I64],
                [1, I32],
            ]),
            ...lget(2), 0xad, ...lget(3), 0xad, ...i64c(32n), 0x86, 0x84, ...lset(6),
            ...lget(0), ...lget(1), 0x6a, ...lset(12),
            ...lget(6), ...i64c(32n), 0x5a,
            0x04, 0x40,
                ...i32c(0), 0x29, 0x03, 0x00, ...lset(7),
                ...i32c(8), 0x29, 0x03, 0x00, ...lset(8),
                ...i32c(16), 0x29, 0x03, 0x00, ...lset(9),
                ...i32c(24), 0x29, 0x03, 0x00, ...lset(10),
                ...lget(7), ...i64c(1n), 0x89, ...lget(8), ...i64c(7n), 0x89, 0x7c,
                ...lget(9), ...i64c(12n), 0x89, 0x7c, ...lget(10), ...i64c(18n), 0x89, 0x7c, ...lset(11),
                ...mergeRoundOps(11, 7), ...lset(11),
                ...mergeRoundOps(11, 8), ...lset(11),
                ...mergeRoundOps(11, 9), ...lset(11),
                ...mergeRoundOps(11, 10), ...lset(11),
            0x05,
                ...lget(4), 0xad, ...lget(5), 0xad, ...i64c(32n), 0x86, 0x84, ...i64c(P5), 0x7c, ...lset(11),
            0x0b,
            ...lget(11), ...lget(6), 0x7c, ...lset(11),
            0x02, 0x40, 0x03, 0x40,
                ...lget(0), ...i32c(8), 0x6a, ...lget(12), 0x4b, 0x0d, 0x01,
                ...lget(11), ...lget(0), 0x29, 0x00, 0x00, ...i64c(P2), 0x7e, ...i64c(31n), 0x89, ...i64c(P1), 0x7e,
                0x85, ...i64c(27n), 0x89, ...i64c(P1), 0x7e, ...i64c(P4), 0x7c, ...lset(11),
                ...lget(0), ...i32c(8), 0x6a, ...lset(0), 0x0c, 0x00,
            0x0b, 0x0b,
            ...lget(0), ...i32c(4), 0x6a, ...lget(12), 0x4d,
            0x04, 0x40,
                ...lget(11), ...lget(0), 0x35, 0x00, 0x00, ...i64c(P1), 0x7e,
                0x85, ...i64c(23n), 0x89, ...i64c(P2), 0x7e, ...i64c(P3), 0x7c, ...lset(11),
                ...lget(0), ...i32c(4), 0x6a, ...lset(0),
            0x0b,
            0x02, 0x40, 0x03, 0x40,
                ...lget(0), ...lget(12), 0x4f, 0x0d, 0x01,
                ...lget(11), ...lget(0), 0x31, 0x00, 0x00, ...i64c(P5), 0x7e,
                0x85, ...i64c(11n), 0x89, ...i64c(P1), 0x7e, ...lset(11),
                ...lget(0), ...i32c(1), 0x6a, ...lset(0), 0x0c, 0x00,
            0x0b, 0x0b,
            ...lget(11), ...lget(11), ...i64c(33n), 0x88, 0x85, ...i64c(P2), 0x7e, ...ltee(11),
            ...lget(11), ...i64c(29n), 0x88, 0x85, ...i64c(P3), 0x7e, ...ltee(11),
            ...lget(11), ...i64c(32n), 0x88, 0x85, ...lset(11),
            ...i32c(0), ...lget(11), 0x37, 0x03, 0x00,
            0x0b,
        ];

        // Fn 4: scanDiff(aPtr:0, bPtr:1, pageCount:2, outPtr:3) -> dirtyCount:i32
        const fnScanDiff = [
            ...vec([[6, I32]]),
            0x02, 0x40, 0x03, 0x40,
                ...lget(4), ...lget(2), 0x4f, 0x0d, 0x01,
                ...lget(4), 0x41, 0x0c, 0x74, ...ltee(5),
                0x41, 0x80, 0x20, 0x6a, ...lset(6),
                ...lget(0), ...lget(5), 0x6a, ...lset(8),
                ...lget(1), ...lget(5), 0x6a, ...lset(9),
                0x02, 0x40, 0x03, 0x40,
                    ...lget(8), 0x29, 0x03, 0x00, ...lget(9), 0x29, 0x03, 0x00, 0x52,
                    ...lget(8), 0x29, 0x03, 0x08, ...lget(9), 0x29, 0x03, 0x08, 0x52, 0x72,
                    ...lget(8), 0x29, 0x03, 0x10, ...lget(9), 0x29, 0x03, 0x10, 0x52, 0x72,
                    ...lget(8), 0x29, 0x03, 0x18, ...lget(9), 0x29, 0x03, 0x18, 0x52, 0x72,
                    0x04, 0x40,
                        ...lget(3), ...lget(7), 0x41, 0x02, 0x74, 0x6a, ...lget(4), 0x36, 0x02, 0x00,
                        ...lget(7), 0x41, 0x01, 0x6a, ...lset(7),
                        0x0c, 0x02,
                    0x0b,
                    ...lget(8), 0x41, 0x20, 0x6a, ...lset(8),
                    ...lget(9), 0x41, 0x20, 0x6a, ...lset(9),
                    ...lget(5), 0x41, 0x20, 0x6a, ...ltee(5), ...lget(6), 0x49, 0x0d, 0x00,
                0x0b, 0x0b,
                ...lget(4), 0x41, 0x01, 0x6a, ...lset(4), 0x0c, 0x00,
            0x0b, 0x0b,
            ...lget(7),
            0x0b,
        ];

        // Fn 5: hashDirtyChunk(bPtr:0, idxPtr:1, count:2, basePage:3, statePtr:4)
        const fnHashDirtyChunk = [
            ...vec([[3, I32]]),
            0x02, 0x40, 0x03, 0x40,
                ...lget(5), ...lget(2), 0x4f, 0x0d, 0x01,
                ...lget(1), ...lget(5), 0x41, 0x02, 0x74, 0x6a, 0x28, 0x02, 0x00, ...ltee(6),
                ...lget(3), 0x6a, ...lset(7),
                ...lget(0), ...lget(6), 0x41, 0x0c, 0x74, 0x6a,
                0x41, 0x80, 0x20,
                ...lget(7),
                0x41, 0x00,
                0x10, 0x00,
                ...i32c(32), ...lget(4), 0x29, 0x03, 0x00, 0x37, 0x03, 0x00,
                ...i32c(40), ...i32c(0), 0x29, 0x03, 0x00, 0x37, 0x03, 0x00,
                ...i32c(32), ...i32c(16), ...lget(7), 0x41, 0x00, 0x10, 0x00,
                ...lget(4), ...i32c(0), 0x29, 0x03, 0x00, 0x37, 0x03, 0x00,
                ...lget(5), 0x41, 0x01, 0x6a, ...lset(5),
                0x0c, 0x00,
            0x0b, 0x0b,
            0x0b,
        ];

        // fn 6: crc32Slice4(ptr: i32, len: i32, crc: i32, tblPtr: i32) -> i32
        // Slicing-by-8 IEEE CRC32 (~2x faster than slicing-by-4; d1 loads overlap with crc chain).
        // Tables T0..T7 live at tblPtr + k * 1024.
        // Locals: 0=ptr, 1=len, 2=crc, 3=tblPtr, 4=end8, 5=end, 6=d1
        const fnCrc32Slice4: number[] = [
            ...vec([[3, I32]]),
            // end = ptr + len; end8 = ptr + (len & ~7)
            ...lget(0), ...lget(1), 0x6a, ...lset(5),
            ...lget(0), ...lget(1), 0x41, 0x03, 0x76, 0x41, 0x03, 0x74, 0x6a, ...lset(4),
            // 8-byte main loop
            0x02, 0x40, 0x03, 0x40,
                ...lget(0), ...lget(4), 0x4f, 0x0d, 0x01, // if ptr >= end8 break
                // d1 = i32.load(ptr + 4); crc ^= i32.load(ptr)
                ...lget(0), 0x28, 0x00, 0x04, ...lset(6),
                ...lget(2), ...lget(0), 0x28, 0x00, 0x00, 0x73, ...lset(2),
                // T7[crc & 0xff] ^ T6[(crc >> 8) & 0xff] ^ T5[(crc >> 16) & 0xff] ^ T4[crc >>> 24]
                // ^ T3[d1 & 0xff] ^ T2[(d1 >> 8) & 0xff] ^ T1[(d1 >> 16) & 0xff] ^ T0[d1 >>> 24]
                ...lget(3), ...lget(2), ...i32c(255), 0x71, 0x41, 0x02, 0x74, 0x6a, 0x28, 0x02, ...uleb(7168),
                ...lget(3), ...lget(2), 0x41, 0x08, 0x76, ...i32c(255), 0x71, 0x41, 0x02, 0x74, 0x6a, 0x28, 0x02, ...uleb(6144),
                0x73,
                ...lget(3), ...lget(2), 0x41, 0x10, 0x76, ...i32c(255), 0x71, 0x41, 0x02, 0x74, 0x6a, 0x28, 0x02, ...uleb(5120),
                0x73,
                ...lget(3), ...lget(2), 0x41, 0x18, 0x76, 0x41, 0x02, 0x74, 0x6a, 0x28, 0x02, ...uleb(4096),
                0x73,
                ...lget(3), ...lget(6), ...i32c(255), 0x71, 0x41, 0x02, 0x74, 0x6a, 0x28, 0x02, ...uleb(3072),
                0x73,
                ...lget(3), ...lget(6), 0x41, 0x08, 0x76, ...i32c(255), 0x71, 0x41, 0x02, 0x74, 0x6a, 0x28, 0x02, ...uleb(2048),
                0x73,
                ...lget(3), ...lget(6), 0x41, 0x10, 0x76, ...i32c(255), 0x71, 0x41, 0x02, 0x74, 0x6a, 0x28, 0x02, ...uleb(1024),
                0x73,
                ...lget(3), ...lget(6), 0x41, 0x18, 0x76, 0x41, 0x02, 0x74, 0x6a, 0x28, 0x02, 0x00,
                0x73,
                ...lset(2),
                ...lget(0), 0x41, 0x08, 0x6a, ...lset(0),
                0x0c, 0x00,
            0x0b, 0x0b,
            // Tail byte loop (0..7 bytes)
            0x02, 0x40, 0x03, 0x40,
                ...lget(0), ...lget(5), 0x4f, 0x0d, 0x01,
                // crc = (crc >>> 8) ^ T0[(crc ^ u8[ptr]) & 0xff]
                ...lget(2), 0x41, 0x08, 0x76,
                ...lget(3), ...lget(2), ...lget(0), 0x2d, 0x00, 0x00, 0x73, ...i32c(255), 0x71, 0x41, 0x02, 0x74, 0x6a, 0x28, 0x02, 0x00,
                0x73,
                ...lset(2),
                ...lget(0), 0x41, 0x01, 0x6a, ...lset(0),
                0x0c, 0x00,
            0x0b, 0x0b,
            ...lget(2),
            0x0b,
        ];

        const wasmBytes = new Uint8Array([
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
            ...sec(1, vec([
                [0x60, ...vec([I32, I32, I32, I32]), ...vec([])],
                [0x60, ...vec([I32, I32]), ...vec([])],
                [0x60, ...vec([I32, I32, I32, I32, I32, I32]), ...vec([])],
                [0x60, ...vec([I32, I32, I32, I32]), ...vec([I32])],
                [0x60, ...vec([I32, I32, I32, I32, I32]), ...vec([])],
            ])),
            ...sec(3, vec([[0], [1], [1], [2], [3], [4], [3]])),
            ...sec(5, vec([[0x00, ...uleb(16)]])),
            ...sec(7, vec([
                [...encStr("mem"), 0x02, 0],
                [...encStr("hashBlock"), 0x00, 0],
                [...encStr("xxhInit"), 0x00, 1],
                [...encStr("xxhUpdate32"), 0x00, 2],
                [...encStr("xxhFinal"), 0x00, 3],
                [...encStr("scanDiff"), 0x00, 4],
                [...encStr("hashDirtyChunk"), 0x00, 5],
                [...encStr("crc32Slice4"), 0x00, 6],
            ])),
            ...sec(10, vec([
                [...uleb(fnHashBlock.length), ...fnHashBlock],
                [...uleb(fnXxhInit.length), ...fnXxhInit],
                [...uleb(fnXxhUpdate32.length), ...fnXxhUpdate32],
                [...uleb(fnXxhFinal.length), ...fnXxhFinal],
                [...uleb(fnScanDiff.length), ...fnScanDiff],
                [...uleb(fnHashDirtyChunk.length), ...fnHashDirtyChunk],
                [...uleb(fnCrc32Slice4.length), ...fnCrc32Slice4],
            ])),
        ]);

        const inst = new WebAssembly.Instance(
            new WebAssembly.Module(wasmBytes),
        );
        const exports = inst.exports as unknown as {
            mem: WebAssembly.Memory;
            hashBlock: WasmHashDiffAccel["hashBlock"];
            xxhInit: WasmHashDiffAccel["xxhInit"];
            xxhUpdate32: WasmHashDiffAccel["xxhUpdate32"];
            xxhFinal: WasmHashDiffAccel["xxhFinal"];
            scanDiff: WasmHashDiffAccel["scanDiff"];
            hashDirtyChunk: WasmHashDiffAccel["hashDirtyChunk"];
            crc32Slice4: WasmHashDiffAccel["crc32Slice4"];
        };
        const u8 = new Uint8Array(exports.mem.buffer);
        const dv = new DataView(exports.mem.buffer);
        // Populate sequential page indices [0..WASM_ACCEL_CHUNK_PAGES-1] for grown-memory hashing
        for (let i = 0; i < WASM_ACCEL_CHUNK_PAGES; i++) {
            dv.setUint32(WASM_ACCEL_SEQ_IDX_PTR + (i << 2), i, true);
        }
        // Populate 8-slice IEEE CRC32 lookup tables (T0..T7) at WASM_ACCEL_CRC_TBL_PTR
        const t0 = getCrc32Table0();
        for (let i = 0; i < 256; i++) {
            let c = t0[i]!;
            dv.setUint32(WASM_ACCEL_CRC_TBL_PTR + (i << 2), c, true);
            for (let s = 1; s < 8; s++) {
                c = (c >>> 8) ^ t0[c & 0xff]!;
                dv.setUint32(
                    WASM_ACCEL_CRC_TBL_PTR + s * 1024 + (i << 2),
                    c,
                    true,
                );
            }
        }
        return {
            u8,
            dv,
            hashBlock: exports.hashBlock,
            xxhInit: exports.xxhInit,
            xxhUpdate32: exports.xxhUpdate32,
            xxhFinal: exports.xxhFinal,
            scanDiff: exports.scanDiff,
            hashDirtyChunk: exports.hashDirtyChunk,
            crc32Slice4: exports.crc32Slice4,
        };
    } catch {
        return null;
    }
}

function getWasmAccel(): WasmHashDiffAccel | null {
    if (cachedWasmAccel === undefined) {
        cachedWasmAccel = buildWasmHashDiffAccel();
    }
    return cachedWasmAccel;
}

/**
 * Canonical 64-bit xxHash64 matching Rust `det_vm::format::xxhash64`.
 * Uses a private 256 KB standalone WASM accelerator when available (~100-350x faster)
 * with a bit-identical pure-JS fallback.
 */
export function xxHash64(data: Uint8Array, seed: bigint = 0n): bigint {
    const accel = getWasmAccel();
    if (!accel) {
        return xxHash64Js(data, seed);
    }
    const sLo = Number(seed & 0xffff_ffffn) | 0;
    const sHi = Number((seed >> 32n) & 0xffff_ffffn) | 0;
    if (data.length <= WASM_ACCEL_CRC_CHUNK) {
        accel.u8.set(data, WASM_ACCEL_A_PTR);
        accel.hashBlock(WASM_ACCEL_A_PTR, data.length, sLo, sHi);
        return (
            BigInt(accel.dv.getUint32(0, true)) |
            (BigInt(accel.dv.getUint32(4, true)) << 32n)
        );
    }
    accel.xxhInit(sLo, sHi);
    let off = 0;
    const full32 = data.length & ~31;
    while (off < full32) {
        const n = Math.min(WASM_ACCEL_CRC_CHUNK, full32 - off);
        accel.u8.set(data.subarray(off, off + n), WASM_ACCEL_A_PTR);
        accel.xxhUpdate32(WASM_ACCEL_A_PTR, n);
        off += n;
    }
    const rem = data.length - off;
    if (rem > 0) {
        accel.u8.set(data.subarray(off), WASM_ACCEL_A_PTR);
    }
    const tLo = data.length >>> 0;
    const tHi = Math.floor(data.length / 4294967296) >>> 0;
    accel.xxhFinal(WASM_ACCEL_A_PTR, rem, tLo | 0, tHi | 0, sLo, sHi);
    return (
        BigInt(accel.dv.getUint32(0, true)) |
        (BigInt(accel.dv.getUint32(4, true)) << 32n)
    );
}

export function formatHex64(val: bigint): string {
    return (val & MASK64).toString(16).padStart(16, "0");
}

/**
 * Computes a deterministic xxHash64 digest over the entire T0 baseline linear memory image.
 * Stored in RFSS TLV tag `0x0004` to detect any T0 layout shift on unmodified pages.
 */
export function hashBaselineT0(baseline: Uint8Array): bigint {
    return xxHash64(baseline, 0x5246_4254n);
}

function pagesEqualFallback(
    baseline: Uint8Array,
    current: Uint8Array,
    start: number,
    end: number,
    b32: Uint32Array | null,
    c32: Uint32Array | null,
): boolean {
    if (end > baseline.length) {
        return false;
    }
    const len = end - start;
    if (b32 && c32 && (start & 3) === 0 && (len & 3) === 0) {
        const wStart = start >>> 2;
        const wEnd = end >>> 2;
        for (let i = wStart; i < wEnd; i++) {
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
    if (((buf.byteOffset + start) & 3) === 0 && (len & 3) === 0) {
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

/**
 * Returns the sorted 4 KB page indices where `current[0..effLen]` differs from `baseline`.
 * Uses the 64-bit WASM scanner for aligned full-page chunks and single-view `Uint32Array` fallback.
 */
export function findDirtyPageIndices(
    baseline: Uint8Array,
    current: Uint8Array,
    effLen: number = current.length,
): number[] {
    const totalPages = Math.ceil(effLen / PAGE_SIZE);
    const dirtyIndices: number[] = [];
    const accel = getWasmAccel();
    const commonFullPages = Math.min(baseline.length, effLen) >>> 12;

    if (accel && commonFullPages > 0) {
        for (let p = 0; p < commonFullPages; p += WASM_ACCEL_CHUNK_PAGES) {
            const cnt = Math.min(WASM_ACCEL_CHUNK_PAGES, commonFullPages - p);
            const bytes = cnt << 12;
            const off = p << 12;
            accel.u8.set(baseline.subarray(off, off + bytes), WASM_ACCEL_A_PTR);
            accel.u8.set(current.subarray(off, off + bytes), WASM_ACCEL_B_PTR);
            const dirtyCnt = accel.scanDiff(
                WASM_ACCEL_A_PTR,
                WASM_ACCEL_B_PTR,
                cnt,
                WASM_ACCEL_IDX_PTR,
            );
            for (let i = 0; i < dirtyCnt; i++) {
                dirtyIndices.push(
                    p + accel.dv.getUint32(WASM_ACCEL_IDX_PTR + (i << 2), true),
                );
            }
        }
        const fullCurrentPages = effLen >>> 12;
        for (let pageIdx = commonFullPages; pageIdx < fullCurrentPages; pageIdx++) {
            dirtyIndices.push(pageIdx);
        }
        for (let pageIdx = fullCurrentPages; pageIdx < totalPages; pageIdx++) {
            const start = pageIdx * PAGE_SIZE;
            const end = Math.min(start + PAGE_SIZE, effLen);
            if (!pagesEqualFallback(baseline, current, start, end, null, null)) {
                dirtyIndices.push(pageIdx);
            }
        }
        return dirtyIndices;
    }

    if (
        commonFullPages > 0 &&
        (baseline.byteOffset & 3) === 0 &&
        (current.byteOffset & 3) === 0
    ) {
        const words = commonFullPages << 10;
        const b32 = new Int32Array(baseline.buffer, baseline.byteOffset, words);
        const c32 = new Int32Array(current.buffer, current.byteOffset, words);
        for (let p = 0; p < commonFullPages; p++) {
            let i = p << 10;
            const end = i + 1024;
            for (; i < end; i += 8) {
                if (
                    b32[i] !== c32[i] ||
                    b32[i + 1] !== c32[i + 1] ||
                    b32[i + 2] !== c32[i + 2] ||
                    b32[i + 3] !== c32[i + 3] ||
                    b32[i + 4] !== c32[i + 4] ||
                    b32[i + 5] !== c32[i + 5] ||
                    b32[i + 6] !== c32[i + 6] ||
                    b32[i + 7] !== c32[i + 7]
                ) {
                    dirtyIndices.push(p);
                    break;
                }
            }
        }
        for (let pageIdx = commonFullPages; pageIdx < totalPages; pageIdx++) {
            const start = pageIdx * PAGE_SIZE;
            const end = Math.min(start + PAGE_SIZE, effLen);
            if (!pagesEqualFallback(baseline, current, start, end, null, null)) {
                dirtyIndices.push(pageIdx);
            }
        }
        return dirtyIndices;
    }
    for (let pageIdx = 0; pageIdx < totalPages; pageIdx++) {
        const start = pageIdx * PAGE_SIZE;
        const end = Math.min(start + PAGE_SIZE, effLen);
        if (!pagesEqualFallback(baseline, current, start, end, null, null)) {
            dirtyIndices.push(pageIdx);
        }
    }
    return dirtyIndices;
}

export interface PageDeltaRawResult {
    raw: Uint8Array;
    dirtyPages: number;
    stateHash: bigint;
    targetLen: number;
}

export interface EncodePageDeltaOptions {
    /** Skip computing the xxHash64 `stateHash` digest (returns `0n`). */
    skipHash?: boolean | undefined;
    /** Optional allocator for reusing a warm scratch buffer for the output `raw` bytes. */
    alloc?: ((byteLength: number) => Uint8Array) | undefined;
}

/**
 * Diffs `current` WASM linear memory against `baseline` (T0) in 4 KB pages.
 * Produces the exact wire format of `det_vm::format::PageDeltaCodec::encode_raw`
 * and optionally computes the dirty-page xxHash64 digest in the same L1-hot pass.
 */
export function encodePageDeltaRaw(
    baseline: Uint8Array,
    current: Uint8Array,
    options?: EncodePageDeltaOptions,
): PageDeltaRawResult {
    const effLen = effectiveMemoryLength(baseline, current);
    const totalPages = Math.ceil(effLen / PAGE_SIZE);
    const skipHash = options?.skipHash ?? false;
    const accel = getWasmAccel();

    let dirtyIndices: number[];
    let stateHash = 0n;

    if (skipHash) {
        dirtyIndices = findDirtyPageIndices(baseline, current, effLen);
    } else if (accel) {
        dirtyIndices = [];
        accel.dv.setUint32(WASM_ACCEL_A_PTR, effLen >>> 0, true);
        accel.dv.setUint32(
            WASM_ACCEL_A_PTR + 4,
            Math.floor(effLen / 4294967296) >>> 0,
            true,
        );
        accel.hashBlock(WASM_ACCEL_A_PTR, 8, 0x52464454, 0);
        accel.dv.setUint32(WASM_ACCEL_STATE_PTR, accel.dv.getUint32(0, true), true);
        accel.dv.setUint32(
            WASM_ACCEL_STATE_PTR + 4,
            accel.dv.getUint32(4, true),
            true,
        );

        const commonFullPages = Math.min(baseline.length, effLen) >>> 12;
        for (let p = 0; p < commonFullPages; p += WASM_ACCEL_CHUNK_PAGES) {
            const cnt = Math.min(WASM_ACCEL_CHUNK_PAGES, commonFullPages - p);
            const bytes = cnt << 12;
            const off = p << 12;
            accel.u8.set(baseline.subarray(off, off + bytes), WASM_ACCEL_A_PTR);
            accel.u8.set(current.subarray(off, off + bytes), WASM_ACCEL_B_PTR);
            const dirtyCnt = accel.scanDiff(
                WASM_ACCEL_A_PTR,
                WASM_ACCEL_B_PTR,
                cnt,
                WASM_ACCEL_IDX_PTR,
            );
            if (dirtyCnt > 0) {
                accel.hashDirtyChunk(
                    WASM_ACCEL_B_PTR,
                    WASM_ACCEL_IDX_PTR,
                    dirtyCnt,
                    p,
                    WASM_ACCEL_STATE_PTR,
                );
                for (let i = 0; i < dirtyCnt; i++) {
                    dirtyIndices.push(
                        p +
                            accel.dv.getUint32(
                                WASM_ACCEL_IDX_PTR + (i << 2),
                                true,
                            ),
                    );
                }
            }
        }
        const fullCurrentPages = effLen >>> 12;
        for (let p = commonFullPages; p < fullCurrentPages; p += WASM_ACCEL_CHUNK_PAGES) {
            const cnt = Math.min(WASM_ACCEL_CHUNK_PAGES, fullCurrentPages - p);
            const bytes = cnt << 12;
            const off = p << 12;
            accel.u8.set(current.subarray(off, off + bytes), WASM_ACCEL_B_PTR);
            accel.hashDirtyChunk(
                WASM_ACCEL_B_PTR,
                WASM_ACCEL_SEQ_IDX_PTR,
                cnt,
                p,
                WASM_ACCEL_STATE_PTR,
            );
            for (let i = 0; i < cnt; i++) {
                dirtyIndices.push(p + i);
            }
        }
        stateHash =
            BigInt(accel.dv.getUint32(WASM_ACCEL_STATE_PTR, true)) |
            (BigInt(accel.dv.getUint32(WASM_ACCEL_STATE_PTR + 4, true)) << 32n);

        if (fullCurrentPages < totalPages) {
            const mixBuf = new Uint8Array(16);
            const mixView = new DataView(mixBuf.buffer);
            for (let pageIdx = fullCurrentPages; pageIdx < totalPages; pageIdx++) {
                const start = pageIdx * PAGE_SIZE;
                const end = Math.min(start + PAGE_SIZE, effLen);
                if (!pagesEqualFallback(baseline, current, start, end, null, null)) {
                    dirtyIndices.push(pageIdx);
                    const pageHash = xxHash64(
                        current.subarray(start, end),
                        BigInt(pageIdx),
                    );
                    mixView.setBigUint64(0, stateHash, true);
                    mixView.setBigUint64(8, pageHash, true);
                    stateHash = xxHash64(mixBuf, BigInt(pageIdx));
                }
            }
        }
    } else {
        dirtyIndices = findDirtyPageIndices(baseline, current, effLen);
        const lenBuf = new Uint8Array(8);
        new DataView(lenBuf.buffer).setBigUint64(0, BigInt(effLen), true);
        stateHash = xxHash64Js(lenBuf, 0x5246_4454n);
        const mixBuf = new Uint8Array(16);
        const mixView = new DataView(mixBuf.buffer);
        for (const pageIdx of dirtyIndices) {
            const start = pageIdx * PAGE_SIZE;
            const end = Math.min(start + PAGE_SIZE, effLen);
            const pageHash = xxHash64Js(
                current.subarray(start, end),
                BigInt(pageIdx),
            );
            mixView.setBigUint64(0, stateHash, true);
            mixView.setBigUint64(8, pageHash, true);
            stateHash = xxHash64Js(mixBuf, BigInt(pageIdx));
        }
    }

    let totalBytes = 8;
    for (const pageIdx of dirtyIndices) {
        const start = pageIdx * PAGE_SIZE;
        const end = Math.min(start + PAGE_SIZE, effLen);
        totalBytes += 6 + (end - start);
    }

    const raw = options?.alloc ? options.alloc(totalBytes) : new Uint8Array(totalBytes);
    const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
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
        targetLen: effLen,
    };
}

/**
 * Counts how many 4 KB pages in `current` differ from `baseline`.
 */
export function countDirtyPages(
    baseline: Uint8Array,
    current: Uint8Array,
): number {
    const effLen = effectiveMemoryLength(baseline, current);
    const totalPages = Math.ceil(effLen / PAGE_SIZE);
    const accel = getWasmAccel();
    const commonFullPages = Math.min(baseline.length, effLen) >>> 12;
    let dirty = 0;

    if (accel && commonFullPages > 0) {
        for (let p = 0; p < commonFullPages; p += WASM_ACCEL_CHUNK_PAGES) {
            const cnt = Math.min(WASM_ACCEL_CHUNK_PAGES, commonFullPages - p);
            const bytes = cnt << 12;
            const off = p << 12;
            accel.u8.set(baseline.subarray(off, off + bytes), WASM_ACCEL_A_PTR);
            accel.u8.set(current.subarray(off, off + bytes), WASM_ACCEL_B_PTR);
            dirty += accel.scanDiff(
                WASM_ACCEL_A_PTR,
                WASM_ACCEL_B_PTR,
                cnt,
                WASM_ACCEL_IDX_PTR,
            );
        }
        const fullCurrentPages = effLen >>> 12;
        if (fullCurrentPages > commonFullPages) {
            dirty += fullCurrentPages - commonFullPages;
        }
        for (let pageIdx = fullCurrentPages; pageIdx < totalPages; pageIdx++) {
            const start = pageIdx * PAGE_SIZE;
            const end = Math.min(start + PAGE_SIZE, effLen);
            if (!pagesEqualFallback(baseline, current, start, end, null, null)) {
                dirty++;
            }
        }
        return dirty;
    }

    return findDirtyPageIndices(baseline, current, effLen).length;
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
    const accel = getWasmAccel();

    if (accel) {
        accel.dv.setUint32(WASM_ACCEL_A_PTR, effLen >>> 0, true);
        accel.dv.setUint32(
            WASM_ACCEL_A_PTR + 4,
            Math.floor(effLen / 4294967296) >>> 0,
            true,
        );
        accel.hashBlock(WASM_ACCEL_A_PTR, 8, 0x52464454, 0);
        accel.dv.setUint32(WASM_ACCEL_STATE_PTR, accel.dv.getUint32(0, true), true);
        accel.dv.setUint32(
            WASM_ACCEL_STATE_PTR + 4,
            accel.dv.getUint32(4, true),
            true,
        );

        const commonFullPages = Math.min(baseline.length, effLen) >>> 12;
        for (let p = 0; p < commonFullPages; p += WASM_ACCEL_CHUNK_PAGES) {
            const cnt = Math.min(WASM_ACCEL_CHUNK_PAGES, commonFullPages - p);
            const bytes = cnt << 12;
            const off = p << 12;
            accel.u8.set(baseline.subarray(off, off + bytes), WASM_ACCEL_A_PTR);
            accel.u8.set(current.subarray(off, off + bytes), WASM_ACCEL_B_PTR);
            const dirtyCnt = accel.scanDiff(
                WASM_ACCEL_A_PTR,
                WASM_ACCEL_B_PTR,
                cnt,
                WASM_ACCEL_IDX_PTR,
            );
            if (dirtyCnt > 0) {
                accel.hashDirtyChunk(
                    WASM_ACCEL_B_PTR,
                    WASM_ACCEL_IDX_PTR,
                    dirtyCnt,
                    p,
                    WASM_ACCEL_STATE_PTR,
                );
            }
        }

        const fullCurrentPages = effLen >>> 12;
        for (let p = commonFullPages; p < fullCurrentPages; p += WASM_ACCEL_CHUNK_PAGES) {
            const cnt = Math.min(WASM_ACCEL_CHUNK_PAGES, fullCurrentPages - p);
            const bytes = cnt << 12;
            const off = p << 12;
            accel.u8.set(current.subarray(off, off + bytes), WASM_ACCEL_B_PTR);
            accel.hashDirtyChunk(
                WASM_ACCEL_B_PTR,
                WASM_ACCEL_SEQ_IDX_PTR,
                cnt,
                p,
                WASM_ACCEL_STATE_PTR,
            );
        }

        let stateHash =
            BigInt(accel.dv.getUint32(WASM_ACCEL_STATE_PTR, true)) |
            (BigInt(accel.dv.getUint32(WASM_ACCEL_STATE_PTR + 4, true)) << 32n);

        if (fullCurrentPages < totalPages) {
            const mixBuf = new Uint8Array(16);
            const mixView = new DataView(mixBuf.buffer);
            for (let pageIdx = fullCurrentPages; pageIdx < totalPages; pageIdx++) {
                const start = pageIdx * PAGE_SIZE;
                const end = Math.min(start + PAGE_SIZE, effLen);
                if (!pagesEqualFallback(baseline, current, start, end, null, null)) {
                    const pageHash = xxHash64(
                        current.subarray(start, end),
                        BigInt(pageIdx),
                    );
                    mixView.setBigUint64(0, stateHash, true);
                    mixView.setBigUint64(8, pageHash, true);
                    stateHash = xxHash64(mixBuf, BigInt(pageIdx));
                }
            }
        }
        return stateHash;
    }

    const lenBuf = new Uint8Array(8);
    new DataView(lenBuf.buffer).setBigUint64(0, BigInt(effLen), true);
    let stateHash = xxHash64Js(lenBuf, 0x5246_4454n);
    const mixBuf = new Uint8Array(16);
    const mixView = new DataView(mixBuf.buffer);
    const dirtyIndices = findDirtyPageIndices(baseline, current, effLen);
    for (const pageIdx of dirtyIndices) {
        const start = pageIdx * PAGE_SIZE;
        const end = Math.min(start + PAGE_SIZE, effLen);
        const pageHash = xxHash64Js(
            current.subarray(start, end),
            BigInt(pageIdx),
        );
        mixView.setBigUint64(0, stateHash, true);
        mixView.setBigUint64(8, pageHash, true);
        stateHash = xxHash64Js(mixBuf, BigInt(pageIdx));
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
    const MAX_TARGET_MEM_BYTES = 256 * 1024 * 1024;
    if (targetLen > MAX_TARGET_MEM_BYTES) {
        throw new Error(
            `Page delta target memory length ${targetLen} exceeds limit (${MAX_TARGET_MEM_BYTES})`,
        );
    }
    if (dirtyPages * 6 > deltaRaw.length - 8) {
        throw new Error(
            `Corrupt page delta: dirtyPages=${dirtyPages} exceeds buffer length ${deltaRaw.length}`,
        );
    }

    // Validate every dirty-page header and range BEFORE growing or mutating WASM linear memory
    // so truncated/corrupt payloads fail cleanly without corrupting live VM RAM.
    let validateOffset = 8;
    for (let i = 0; i < dirtyPages; i++) {
        if (validateOffset + 6 > deltaRaw.length) {
            throw new Error("Truncated page delta entry header");
        }
        const pageIdx = view.getUint32(validateOffset, true);
        const pageLen = view.getUint16(validateOffset + 4, true);
        validateOffset += 6;
        const dstStart = pageIdx * PAGE_SIZE;
        if (
            pageLen > PAGE_SIZE ||
            validateOffset + pageLen > deltaRaw.length ||
            dstStart + pageLen > targetLen
        ) {
            throw new Error(
                `Page delta out of bounds at page ${pageIdx} (len=${pageLen})`,
            );
        }
        validateOffset += pageLen;
    }
    if (validateOffset !== deltaRaw.length) {
        throw new Error(
            `Trailing bytes in page delta (${deltaRaw.length - validateOffset} extra bytes)`,
        );
    }

    const currentByteLen = targetMemory.buffer.byteLength;
    if (targetLen > currentByteLen) {
        const wasmPageSize = 65536;
        const neededPages = Math.ceil(
            (targetLen - currentByteLen) / wasmPageSize,
        );
        targetMemory.grow(neededPages);
    }

    const mem = new Uint8Array(targetMemory.buffer);
    if (targetLen > mem.length) {
        throw new Error(
            `Page delta targetLen (${targetLen}) exceeds WASM memory length (${mem.length})`,
        );
    }
    const copyLen = Math.min(baseline.length, targetLen);
    mem.set(baseline.subarray(0, copyLen), 0);
    if (mem.length > copyLen) {
        mem.fill(0, copyLen, mem.length);
    }

    let offset = 8;
    for (let i = 0; i < dirtyPages; i++) {
        const pageIdx = view.getUint32(offset, true);
        const pageLen = view.getUint16(offset + 4, true);
        offset += 6;
        const dstStart = pageIdx * PAGE_SIZE;
        mem.set(deltaRaw.subarray(offset, offset + pageLen), dstStart);
        offset += pageLen;
    }

    return { targetLen, dirtyPages };
}

let cachedCrc32Table0: Uint32Array | null = null;

function getCrc32Table0(): Uint32Array {
    if (cachedCrc32Table0) {
        return cachedCrc32Table0;
    }
    const tbl = new Uint32Array(256);
    for (let i = 0; i < 256; i++) {
        let c = i;
        for (let k = 0; k < 8; k++) {
            c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
        }
        tbl[i] = c >>> 0;
    }
    cachedCrc32Table0 = tbl;
    return tbl;
}

/**
 * Standard IEEE 802.3 CRC-32 (RFC 1952 gzip trailer checksum).
 * Accelerated via the private 256 KB WASM slicing-by-4 kernel (>2 GB/s),
 * with an identical pure-JS table fallback.
 */
export function crc32(data: Uint8Array): number {
    const accel = getWasmAccel();
    let crc = -1;
    if (accel) {
        let off = 0;
        const len = data.length;
        while (off < len) {
            const n = Math.min(WASM_ACCEL_CRC_CHUNK, len - off);
            accel.u8.set(data.subarray(off, off + n), WASM_ACCEL_A_PTR);
            crc = accel.crc32Slice4(
                WASM_ACCEL_A_PTR,
                n,
                crc,
                WASM_ACCEL_CRC_TBL_PTR,
            );
            off += n;
        }
        return (crc ^ -1) >>> 0;
    }
    const tbl = getCrc32Table0();
    let c = 0xffff_ffff;
    for (let i = 0; i < data.length; i++) {
        c = (c >>> 8) ^ tbl[(c ^ data[i]!) & 0xff]!;
    }
    return (c ^ 0xffff_ffff) >>> 0;
}

/**
 * Wraps raw bytes in a 100% standard RFC 1952 gzip stream using stored (uncompressed,
 * `BTYPE=00`) DEFLATE blocks and WASM-accelerated IEEE CRC-32.
 * ~60-90x faster than `CompressionStream("gzip")` on binary WASM linear memory snapshots
 * (~4-7 ms for 10 MB) while remaining 100% readable by `flate2`, `zlib`, and `DecompressionStream`.
 */
export function gzipStoreSize(len: number): number {
    const blockCount = len === 0 ? 1 : Math.ceil(len / 65535);
    return 10 + len + blockCount * 5 + 8;
}

export function gzipStoreInto(
    data: Uint8Array,
    out: Uint8Array,
    outOffset: number,
): number {
    const MAX_BLOCK = 65535;
    const len = data.length;
    // RFC 1952 deterministic 10-byte header (MTIME=0, XFL=0, OS=255)
    out[outOffset] = 0x1f;
    out[outOffset + 1] = 0x8b;
    out[outOffset + 2] = 0x08;
    out[outOffset + 3] = 0x00;
    out[outOffset + 4] = 0x00;
    out[outOffset + 5] = 0x00;
    out[outOffset + 6] = 0x00;
    out[outOffset + 7] = 0x00;
    out[outOffset + 8] = 0x00;
    out[outOffset + 9] = 0xff;

    let inOff = 0;
    let outOff = outOffset + 10;
    if (len === 0) {
        out[outOff++] = 0x01; // BFINAL=1, BTYPE=00
        out[outOff++] = 0x00;
        out[outOff++] = 0x00;
        out[outOff++] = 0xff;
        out[outOff++] = 0xff;
    } else {
        while (inOff < len) {
            const chunk = Math.min(MAX_BLOCK, len - inOff);
            const isLast = inOff + chunk >= len;
            out[outOff++] = isLast ? 0x01 : 0x00;
            out[outOff++] = chunk & 0xff;
            out[outOff++] = (chunk >>> 8) & 0xff;
            const nlen = (~chunk) & 0xffff;
            out[outOff++] = nlen & 0xff;
            out[outOff++] = (nlen >>> 8) & 0xff;
            out.set(data.subarray(inOff, inOff + chunk), outOff);
            inOff += chunk;
            outOff += chunk;
        }
    }

    const checksum = crc32(data);
    const dv = new DataView(out.buffer, out.byteOffset, out.byteLength);
    dv.setUint32(outOff, checksum, true);
    dv.setUint32(outOff + 4, len >>> 0, true);
    return outOff + 8 - outOffset;
}

export function gzipStore(data: Uint8Array): Uint8Array {
    const out = new Uint8Array(gzipStoreSize(data.length));
    gzipStoreInto(data, out, 0);
    return out;
}

/**
 * Fast-path RFC 1952 decoder for single-member stored-block (`BTYPE=00`) gzip streams.
 * Returns `null` if the stream uses compressed DEFLATE blocks (`BTYPE=01`/`10`),
 * concatenated members, or any non-standard layout (caller falls back to `DecompressionStream`).
 * Throws immediately if the stored payload exceeds `maxBytes`.
 */
function tryGzipDecompressStored(
    data: Uint8Array,
    maxBytes: number,
    alloc?: (byteLength: number) => Uint8Array,
): Uint8Array | null {
    const len = data.length;
    if (len < 18 || data[0] !== 0x1f || data[1] !== 0x8b || data[2] !== 0x08) {
        return null;
    }
    const flg = data[3]!;
    if ((flg & 0xe0) !== 0) {
        return null;
    }
    let pos = 10;
    if ((flg & 0x04) !== 0) {
        if (pos + 2 > len - 8) return null;
        const xlen = data[pos]! | (data[pos + 1]! << 8);
        pos += 2 + xlen;
    }
    if ((flg & 0x08) !== 0) {
        while (pos < len - 8 && data[pos] !== 0) pos++;
        pos++;
    }
    if ((flg & 0x10) !== 0) {
        while (pos < len - 8 && data[pos] !== 0) pos++;
        pos++;
    }
    if ((flg & 0x02) !== 0) {
        pos += 2;
    }
    if (pos >= len - 8) {
        return null;
    }
    // Quick bail-out for compressed DEFLATE blocks (BTYPE != 00)
    if ((data[pos]! & 0x06) !== 0) {
        return null;
    }

    // Pass 1: validate every block is BTYPE=00 and compute exact decompressed length
    const dataEnd = len - 8;
    let scan = pos;
    let totalOut = 0;
    let sawFinal = false;
    while (scan < dataEnd) {
        const hdr = data[scan++]!;
        // Must be BTYPE=00 with zero upper padding bits (valid byte-aligned stored block)
        if ((hdr & 0xfe) !== 0) {
            return null;
        }
        if (scan + 4 > dataEnd) {
            return null;
        }
        const blkLen = data[scan]! | (data[scan + 1]! << 8);
        const blkNlen = data[scan + 2]! | (data[scan + 3]! << 8);
        if (((blkLen ^ blkNlen) & 0xffff) !== 0xffff) {
            return null;
        }
        scan += 4;
        if (scan + blkLen > dataEnd) {
            return null;
        }
        totalOut += blkLen;
        if (totalOut > maxBytes) {
            throw new Error(
                `Gzip decompressed payload exceeds limit (${maxBytes} bytes)`,
            );
        }
        scan += blkLen;
        if ((hdr & 0x01) !== 0) {
            sawFinal = true;
            break;
        }
    }
    if (!sawFinal || scan !== dataEnd) {
        return null;
    }

    // Verify ISIZE before allocating/copying
    const dv = new DataView(data.buffer, data.byteOffset, data.byteLength);
    const expectedCrc = dv.getUint32(dataEnd, true);
    const expectedIsize = dv.getUint32(dataEnd + 4, true);
    if ((totalOut >>> 0) !== expectedIsize) {
        return null;
    }

    // Pass 2: single bulk copy of all stored blocks + WASM CRC32 verification
    const out = alloc ? alloc(totalOut) : new Uint8Array(totalOut);
    let r = pos;
    let w = 0;
    while (r < dataEnd) {
        const hdr = data[r++]!;
        const blkLen = data[r]! | (data[r + 1]! << 8);
        r += 4;
        if (blkLen > 0) {
            out.set(data.subarray(r, r + blkLen), w);
            r += blkLen;
            w += blkLen;
        }
        if ((hdr & 0x01) !== 0) {
            break;
        }
    }
    if (crc32(out) !== expectedCrc) {
        // Fall through to DecompressionStream to produce standard CRC error
        return null;
    }
    return out;
}

/**
 * Compresses bytes with gzip using Web Streams (`CompressionStream`), zero external deps.
 */
export async function gzipCompress(data: Uint8Array): Promise<Uint8Array> {
    const cs = new CompressionStream("gzip");
    const writer = cs.writable.getWriter();
    let input: Uint8Array<ArrayBuffer>;
    if (
        data.buffer instanceof ArrayBuffer &&
        data.byteOffset === 0 &&
        data.byteLength === data.buffer.byteLength
    ) {
        input = data as Uint8Array<ArrayBuffer>;
    } else {
        input = new Uint8Array(data.byteLength);
        input.set(data);
    }
    const writePromise = writer.write(input).then(() => writer.close());
    const reader = cs.readable.getReader();
    const chunks: Uint8Array[] = [];
    let total = 0;
    try {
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
    } catch (err) {
        void writePromise.catch(() => {});
        throw err;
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

export const DEFAULT_MAX_DECOMPRESSED_BYTES = 256 * 1024 * 1024;

/**
 * Decompresses gzip bytes using Web Streams (`DecompressionStream`), zero external deps.
 * Enforces `maxBytes` (default 256 MB) to defend against malformed/gzip-bomb payloads.
 */
export async function gzipDecompress(
    data: Uint8Array,
    maxBytes: number = DEFAULT_MAX_DECOMPRESSED_BYTES,
    alloc?: (byteLength: number) => Uint8Array,
): Promise<Uint8Array> {
    const fast = tryGzipDecompressStored(data, maxBytes, alloc);
    if (fast !== null) {
        return fast;
    }
    const ds = new DecompressionStream("gzip");
    const writer = ds.writable.getWriter();
    const copy = new Uint8Array(data.byteLength);
    copy.set(data);
    const writePromise = writer.write(copy).then(() => writer.close());
    const reader = ds.readable.getReader();
    const chunks: Uint8Array[] = [];
    let total = 0;
    try {
        for (;;) {
            const { done, value } = await reader.read();
            if (done) {
                break;
            }
            if (value) {
                total += value.byteLength;
                if (total > maxBytes) {
                    await reader.cancel().catch(() => {});
                    void writePromise.catch(() => {});
                    throw new Error(
                        `Gzip decompressed payload exceeds limit (${maxBytes} bytes)`,
                    );
                }
                chunks.push(value);
            }
        }
    } catch (err) {
        void writePromise.catch(() => {});
        throw err;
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
    solsGz: Uint8Array | null;
}

/**
 * Pure-JS parser for the `RFSS` v1 save-state envelope.
 * Avoids touching WASM linear memory before `applyPageDeltaToWasmMemory()` so
 * restoring a snapshot never grows or mutates the target WASM heap beforehand.
 */
/**
 * Normalizes FlashVars (`parameters`) from query string, object map, or tuple array
 * into a deterministic `Array<[string, string]>` matching `SwfMovieData::append_parameters`.
 */
/**
 * Normalizes a `maxTimeoutChecks` op-count cap to a positive `u32` in
 * `[1, 0xffff_ffff]` (clamping values `>= 2^32` instead of wrapping modulo
 * `2^32`), or returns `undefined` when unset / non-finite / `<= 0`.
 */
export function normalizeMaxTimeoutChecks(
    value: number | null | undefined,
): number | undefined {
    if (value === undefined || value === null || !Number.isFinite(value)) {
        return undefined;
    }
    const truncated = Math.trunc(value);
    if (truncated <= 0) {
        return undefined;
    }
    return Math.min(0xffff_ffff, truncated) >>> 0;
}

export function normalizeFlashParameters(
    params?:
        | Array<[string, string]>
        | Record<string, string>
        | URLSearchParams
        | string
        | null,
): Array<[string, string]> {
    if (!params) {
        return [];
    }
    if (typeof URLSearchParams !== "undefined" && params instanceof URLSearchParams) {
        return Array.from(params.entries());
    }
    if (typeof params === "string") {
        const trimmed = params.startsWith("?") ? params.slice(1) : params;
        if (!trimmed) {
            return [];
        }
        const out: Array<[string, string]> = [];
        for (const [k, v] of new URLSearchParams(trimmed).entries()) {
            out.push([k, v]);
        }
        return out;
    }
    if (Array.isArray(params)) {
        return params.map(([k, v]): [string, string] => [String(k), String(v)]);
    }
    return Object.entries(params).map(([k, v]): [string, string] => [
        String(k),
        String(v),
    ]);
}

export function parametersEqual(
    a: Array<[string, string]>,
    b: Array<[string, string]>,
): boolean {
    if (a.length !== b.length) {
        return false;
    }
    for (let i = 0; i < a.length; i++) {
        if (a[i]![0] !== b[i]![0] || a[i]![1] !== b[i]![1]) {
            return false;
        }
    }
    return true;
}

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
    const decoder = new TextDecoder("utf-8", { fatal: true });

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
    if (!Number.isFinite(fixedFps) || fixedFps < 0) {
        throw new Error(`Invalid save state fixed_fps: ${fixedFps}`);
    }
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
    const solsGz = hasSols ? readBytes() : null;

    let assetManifestSha256: string | null = null;
    let baselineT0Hash: string | null = null;
    let solCountTlv: number | null = null;
    let timezoneOffsetSecs: number | null = null;
    let parameters: Array<[string, string]> = [];
    let swfUrl: string | null = null;
    let baseUrl: string | null = null;
    let maxTimeoutChecks: number | null = null;
    if (pos < bytes.length) {
        const tlvCount = readVarUint();
        if (tlvCount > 1024) {
            throw new Error(`RFSS TLV count exceeds limit (${tlvCount})`);
        }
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
            } else if (tag === 0x0004 && val.length === 8) {
                const dv = new DataView(val.buffer, val.byteOffset, 8);
                baselineT0Hash = formatHex64(dv.getBigUint64(0, true));
            } else if (tag === 0x0005 && val.length === 4) {
                const dv = new DataView(val.buffer, val.byteOffset, 4);
                solCountTlv = dv.getUint32(0, true);
            } else if (tag === 0x0006 && val.length === 4) {
                const dv = new DataView(val.buffer, val.byteOffset, 4);
                timezoneOffsetSecs = dv.getInt32(0, true);
            } else if (tag === 0x0007) {
                // Validate UTF-8 outside JSON.parse catch so invalid UTF-8 rejects just like Rust `validate_utf8_tlv`.
                const text = decoder.decode(val);
                try {
                    const parsed = JSON.parse(text) as unknown;
                    if (Array.isArray(parsed)) {
                        parameters = parsed
                            .filter(
                                (item): item is [string, string] =>
                                    Array.isArray(item) && item.length >= 2,
                            )
                            .map(([k, v]) => [String(k), String(v)]);
                    }
                } catch {
                    // Ignore non-JSON optional TLV content (UTF-8 already validated above)
                }
            } else if (tag === 0x0008) {
                swfUrl = decoder.decode(val);
            } else if (tag === 0x0009 && val.length === 4) {
                const dv = new DataView(val.buffer, val.byteOffset, 4);
                const v = dv.getUint32(0, true);
                maxTimeoutChecks = v > 0 ? v : null;
            } else if (tag === 0x000A) {
                baseUrl = decoder.decode(val);
            }
        }
        if (pos !== bytes.length) {
            throw new Error(
                `Trailing bytes after RFSS TLV trailer (${bytes.length - pos} extra bytes)`,
            );
        }
    }

    return {
        header: {
            format_version: formatVersion,
            wasm_build_id: wasmBuildId,
            ruffle_commit: ruffleCommit,
            swf_sha256: swfSha256,
            asset_manifest_sha256: assetManifestSha256,
            baseline_t0_hash: baselineT0Hash,
            frame_index: frameIndex,
            seed_lo: seedLo,
            seed_hi: seedHi,
            start_epoch_ms: startEpochMs,
            fixed_fps: fixedFps,
            timezone_offset_secs: timezoneOffsetSecs,
            parameters,
            swf_url: swfUrl,
            base_url: baseUrl,
            max_timeout_checks: maxTimeoutChecks,
            raw_mem_len: rawMemLen,
            state_hash: stateHash,
            has_canonical_recipe: hasCanonicalRecipe,
            has_page_delta: hasPageDelta,
            sol_count: solCountTlv ?? (hasSols ? 1 : 0),
        },
        canonicalRecipe,
        pageDeltaGz,
        solsGz,
    };
}

/**
 * Decodes the gzip-compressed Layer 3 SharedObjects payload (`solsGz`) from an `RFSS` v1
 * save state in pure JS (allocates 0 bytes in WASM linear memory).
 */
export async function decodeSaveStateSols(
    solsGz: Uint8Array,
    maxBytes: number = DEFAULT_MAX_DECOMPRESSED_BYTES,
): Promise<Array<[string, number[]]>> {
    const raw = await gzipDecompress(solsGz, maxBytes);
    const decoder = new TextDecoder("utf-8", { fatal: true });
    let pos = 0;
    const readVarUint = (): number => {
        let result = 0;
        let shift = 0;
        for (;;) {
            if (pos >= raw.byteLength) {
                throw new Error("Unexpected EOF reading RFSS sols varuint");
            }
            const b = raw[pos++]!;
            result += (b & 0x7f) * 2 ** shift;
            if ((b & 0x80) === 0) {
                return result;
            }
            shift += 7;
            if (shift > 49) {
                throw new Error("Varuint overflow in RFSS sols");
            }
        }
    };
    const readBytes = (): Uint8Array => {
        const len = readVarUint();
        if (pos + len > raw.byteLength) {
            throw new Error("Unexpected EOF reading RFSS sols slice");
        }
        const slice = raw.subarray(pos, pos + len);
        pos += len;
        return slice;
    };
    const count = readVarUint();
    if (count > 10_000) {
        throw new Error(`RFSS sol_count exceeds limit (${count})`);
    }
    const sols: Array<[string, number[]]> = [];
    for (let i = 0; i < count; i++) {
        const name = decoder.decode(readBytes());
        const data = readBytes();
        sols.push([name, Array.from(data)]);
    }
    if (pos !== raw.byteLength) {
        throw new Error(
            `Trailing bytes in RFSS sols payload (${raw.byteLength - pos} extra bytes)`,
        );
    }
    return sols;
}

export const TEXT_CONTROL_CODE = {
    MoveLeft: 0,
    MoveLeftWord: 1,
    MoveLeftLine: 2,
    MoveLeftDocument: 3,
    MoveRight: 4,
    MoveRightWord: 5,
    MoveRightLine: 6,
    MoveRightDocument: 7,
    SelectLeft: 8,
    SelectLeftWord: 9,
    SelectLeftLine: 10,
    SelectLeftDocument: 11,
    SelectRight: 12,
    SelectRightWord: 13,
    SelectRightLine: 14,
    SelectRightDocument: 15,
    SelectAll: 16,
    Copy: 17,
    Paste: 18,
    Cut: 19,
    Backspace: 20,
    BackspaceWord: 21,
    Enter: 22,
    Delete: 23,
    DeleteWord: 24,
} as const;

/**
 * Mirrors Ruffle's `web_to_ruffle_text_control` (`web/src/input.rs`) so deterministic
 * `EditText` editing (Backspace, Delete, Enter, Arrows, Home/End, Ctrl+A/C/V/X) matches
 * standard web Ruffle across keyboard layouts.
 */
export function mapWebKeyToTextControl(
    key: string,
    code: string,
    ctrlOrMeta: boolean,
    shiftKey: boolean,
): number | null {
    if (ctrlOrMeta) {
        switch (code) {
            case "KeyA":
                return TEXT_CONTROL_CODE.SelectAll;
            case "KeyC":
                return TEXT_CONTROL_CODE.Copy;
            case "KeyV":
                return TEXT_CONTROL_CODE.Paste;
            case "KeyX":
                return TEXT_CONTROL_CODE.Cut;
        }
    }
    const chars = Array.from(key);
    if (chars.length === 1) {
        if (ctrlOrMeta) {
            switch (chars[0]) {
                case "a":
                    return TEXT_CONTROL_CODE.SelectAll;
                case "c":
                    return TEXT_CONTROL_CODE.Copy;
                case "v":
                    return TEXT_CONTROL_CODE.Paste;
                case "x":
                    return TEXT_CONTROL_CODE.Cut;
            }
        }
        return null;
    }
    switch (key) {
        case "Enter":
            return TEXT_CONTROL_CODE.Enter;
        case "Delete":
            return ctrlOrMeta
                ? TEXT_CONTROL_CODE.DeleteWord
                : TEXT_CONTROL_CODE.Delete;
        case "Backspace":
            return ctrlOrMeta
                ? TEXT_CONTROL_CODE.BackspaceWord
                : TEXT_CONTROL_CODE.Backspace;
        case "ArrowLeft":
            if (ctrlOrMeta && shiftKey) {
                return TEXT_CONTROL_CODE.SelectLeftWord;
            }
            if (ctrlOrMeta) {
                return TEXT_CONTROL_CODE.MoveLeftWord;
            }
            return shiftKey
                ? TEXT_CONTROL_CODE.SelectLeft
                : TEXT_CONTROL_CODE.MoveLeft;
        case "ArrowRight":
            if (ctrlOrMeta && shiftKey) {
                return TEXT_CONTROL_CODE.SelectRightWord;
            }
            if (ctrlOrMeta) {
                return TEXT_CONTROL_CODE.MoveRightWord;
            }
            return shiftKey
                ? TEXT_CONTROL_CODE.SelectRight
                : TEXT_CONTROL_CODE.MoveRight;
        case "Home":
            if (ctrlOrMeta && shiftKey) {
                return TEXT_CONTROL_CODE.SelectLeftDocument;
            }
            if (ctrlOrMeta) {
                return TEXT_CONTROL_CODE.MoveLeftDocument;
            }
            return shiftKey
                ? TEXT_CONTROL_CODE.SelectLeftLine
                : TEXT_CONTROL_CODE.MoveLeftLine;
        case "End":
            if (ctrlOrMeta && shiftKey) {
                return TEXT_CONTROL_CODE.SelectRightDocument;
            }
            if (ctrlOrMeta) {
                return TEXT_CONTROL_CODE.MoveRightDocument;
            }
            return shiftKey
                ? TEXT_CONTROL_CODE.SelectRightLine
                : TEXT_CONTROL_CODE.MoveRightLine;
        default:
            return null;
    }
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

function canonicalizeF32(v: number): number {
    const q = Math.fround(v);
    return !Number.isFinite(q) || q === 0 ? 0 : q;
}

function pushF32Quantized(out: number[], v: number): void {
    f32View.setFloat32(0, canonicalizeF32(v), true);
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
            case "text_control":
                out.push(10);
                out.push(ev.code & 0xff);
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

class ByteWriter {
    #buf: Uint8Array;
    #view: DataView;
    #pos: number = 0;

    constructor(initialCapacity: number = 256) {
        this.#buf = new Uint8Array(Math.max(64, initialCapacity));
        this.#view = new DataView(this.#buf.buffer);
    }

    #ensure(extra: number): void {
        const needed = this.#pos + extra;
        if (needed <= this.#buf.byteLength) {
            return;
        }
        let nextCap = this.#buf.byteLength * 2;
        while (nextCap < needed) {
            nextCap *= 2;
        }
        const next = new Uint8Array(nextCap);
        next.set(this.#buf.subarray(0, this.#pos), 0);
        this.#buf = next;
        this.#view = new DataView(this.#buf.buffer);
    }

    writeU8(v: number): void {
        this.#ensure(1);
        this.#buf[this.#pos++] = v & 0xff;
    }

    writeU16LE(v: number): void {
        this.#ensure(2);
        this.#view.setUint16(this.#pos, v & 0xffff, true);
        this.#pos += 2;
    }

    writeU32LE(v: number): void {
        this.#ensure(4);
        this.#view.setUint32(this.#pos, v >>> 0, true);
        this.#pos += 4;
    }

    writeU64LE(v: bigint): void {
        this.#ensure(8);
        this.#view.setBigUint64(this.#pos, v & MASK64, true);
        this.#pos += 8;
    }

    writeI64LE(v: bigint): void {
        this.#ensure(8);
        this.#view.setBigInt64(this.#pos, v, true);
        this.#pos += 8;
    }

    writeF32LE(v: number): void {
        this.#ensure(4);
        this.#view.setFloat32(this.#pos, canonicalizeF32(v), true);
        this.#pos += 4;
    }

    writeF64LE(v: number): void {
        this.#ensure(8);
        this.#view.setFloat64(this.#pos, v, true);
        this.#pos += 8;
    }

    writeRaw(bytes: Uint8Array): void {
        this.#ensure(bytes.byteLength);
        this.#buf.set(bytes, this.#pos);
        this.#pos += bytes.byteLength;
    }

    writeVarUint(val: number): void {
        let v = Math.max(0, Math.floor(val));
        for (;;) {
            let byte = v & 0x7f;
            v = Math.floor(v / 128);
            if (v !== 0) {
                byte |= 0x80;
            }
            this.writeU8(byte);
            if (v === 0) {
                break;
            }
        }
    }

    writeBytes(bytes: Uint8Array): void {
        this.writeVarUint(bytes.byteLength);
        this.writeRaw(bytes);
    }

    writeGzipStoredBytes(raw: Uint8Array): void {
        const gzLen = gzipStoreSize(raw.byteLength);
        this.writeVarUint(gzLen);
        this.#ensure(gzLen);
        gzipStoreInto(raw, this.#buf, this.#pos);
        this.#pos += gzLen;
    }

    writeStr(s: string): void {
        this.writeBytes(textEncoder.encode(s));
    }

    writeInputEvent(ev: ReplayInputEventBase): void {
        switch (ev.kind) {
            case "mouse_move":
                this.writeU8(0);
                this.writeF32LE(ev.x);
                this.writeF32LE(ev.y);
                break;
            case "mouse_down":
                this.writeU8(1);
                this.writeF32LE(ev.x);
                this.writeF32LE(ev.y);
                this.writeU8(ev.button);
                break;
            case "mouse_up":
                this.writeU8(2);
                this.writeF32LE(ev.x);
                this.writeF32LE(ev.y);
                this.writeU8(ev.button);
                break;
            case "mouse_leave":
                this.writeU8(3);
                break;
            case "mouse_wheel":
                this.writeU8(4);
                this.writeF32LE(ev.delta_lines);
                break;
            case "key_down":
                this.writeU8(5);
                this.writeStr(ev.code);
                this.writeStr(ev.key);
                this.writeU8(ev.location);
                break;
            case "key_up":
                this.writeU8(6);
                this.writeStr(ev.code);
                this.writeStr(ev.key);
                this.writeU8(ev.location);
                break;
            case "text_input":
                this.writeU8(7);
                this.writeVarUint(ev.codepoint >>> 0);
                break;
            case "focus_gained":
                this.writeU8(8);
                break;
            case "focus_lost":
                this.writeU8(9);
                break;
            case "text_control":
                this.writeU8(10);
                this.writeU8(ev.code & 0xff);
                break;
        }
    }

    finish(): Uint8Array {
        return this.#buf.subarray(0, this.#pos);
    }
}

function hexToBytes32(hex: string): Uint8Array {
    if (hex.length !== 64) {
        throw new Error(`Expected 64-char hex SHA-256, got length ${hex.length}`);
    }
    const out = new Uint8Array(32);
    for (let i = 0; i < 32; i++) {
        out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
    }
    return out;
}

function bytesToHex(bytes: Uint8Array): string {
    let hex = "";
    for (let i = 0; i < bytes.byteLength; i++) {
        hex += bytes[i]!.toString(16).padStart(2, "0");
    }
    return hex;
}

export interface EncodeReplayEnvelopeOptions {
    wasmBuildId: string;
    ruffleCommit: string;
    swfSha256Hex: string;
    seed: bigint;
    startEpochMs: number;
    fixedFps: number;
    totalFrames: number;
    initialSols: Array<[string, number[]]>;
    checkpoints: Array<
        | PackedCheckpointInput
        | {
              frameIndex: number;
              stateHash: bigint;
              pageDeltaRawUncompressed: Uint8Array;
          }
    >;
    events: StampedReplayEvent[];
    assetManifestSha256Hex?: string;
    metadataJson?: string;
    timezoneOffsetSecs?: number | undefined;
    parameters?: Array<[string, string]> | undefined;
    swfUrl?: string | undefined;
    baseUrl?: string | undefined;
    maxTimeoutChecks?: number | undefined;
    compression?: "gzip" | "none" | undefined;
}

/**
 * Pure-JS `RFRP` v1 replay encoder matching Rust `ReplayEnvelope::encode` bit-for-bit.
 * Allocates ZERO bytes inside WASM linear memory so exporting a replay (even with
 * checkpoints) never dirties WASM heap pages or alters `getStateHash()`.
 */
export async function encodeReplayEnvelope(
    opts: EncodeReplayEnvelopeOptions,
): Promise<Uint8Array> {
    let estBytes = 512 + opts.events.length * 16;
    for (const cp of opts.checkpoints) {
        estBytes +=
            24 +
            ("pageDeltaRawUncompressed" in cp
                ? gzipStoreSize(cp.pageDeltaRawUncompressed.byteLength)
                : cp.pageDeltaGz.byteLength);
    }
    const w = new ByteWriter(estBytes);
    w.writeStr(opts.wasmBuildId);
    w.writeStr(opts.ruffleCommit);
    w.writeRaw(hexToBytes32(opts.swfSha256Hex));
    w.writeU64LE(opts.seed);
    w.writeI64LE(BigInt(Math.round(opts.startEpochMs)));
    w.writeF64LE(opts.fixedFps);
    w.writeU32LE(opts.totalFrames);

    w.writeVarUint(opts.initialSols.length);
    for (const [name, data] of opts.initialSols) {
        w.writeStr(name);
        w.writeBytes(Uint8Array.from(data));
    }

    w.writeVarUint(opts.checkpoints.length);
    for (const cp of opts.checkpoints) {
        w.writeVarUint(cp.frameIndex);
        w.writeU64LE(cp.stateHash);
        if ("pageDeltaRawUncompressed" in cp) {
            w.writeGzipStoredBytes(cp.pageDeltaRawUncompressed);
        } else {
            w.writeBytes(cp.pageDeltaGz);
        }
    }

    // Stably sort events by frame so delta encoding never corrupts non-monotonic timestamps
    // and `TLV_PLAYER_IDS` stays aligned with the encoded event stream.
    const sortedEvents = opts.events
        .map((ev, idx) => ({ ev, idx }))
        .sort((a, b) => a.ev.frame - b.ev.frame || a.idx - b.idx)
        .map((x) => x.ev);

    w.writeVarUint(sortedEvents.length);
    let lastFrame = 0;
    let hasNonZeroPlayer = false;
    for (const stamped of sortedEvents) {
        const delta = Math.max(0, stamped.frame - lastFrame);
        lastFrame = stamped.frame;
        w.writeVarUint(delta);
        w.writeInputEvent(stamped.event);
        if ((stamped.player_id & 0xff) !== 0) {
            hasNonZeroPlayer = true;
        }
    }

    const tlvs: Array<[number, Uint8Array]> = [];
    if (opts.assetManifestSha256Hex && opts.assetManifestSha256Hex.length === 64) {
        tlvs.push([0x0001, hexToBytes32(opts.assetManifestSha256Hex)]);
    }
    if (opts.metadataJson && opts.metadataJson.length > 0) {
        tlvs.push([0x0002, textEncoder.encode(opts.metadataJson)]);
    }
    if (hasNonZeroPlayer) {
        const pids = new Uint8Array(sortedEvents.length);
        for (let i = 0; i < sortedEvents.length; i++) {
            pids[i] = sortedEvents[i]!.player_id & 0xff;
        }
        tlvs.push([0x0003, pids]);
    }
    if (
        opts.timezoneOffsetSecs !== undefined &&
        (opts.timezoneOffsetSecs | 0) !== 0
    ) {
        const tzBuf = new Uint8Array(4);
        new DataView(tzBuf.buffer).setInt32(0, opts.timezoneOffsetSecs | 0, true);
        tlvs.push([0x0006, tzBuf]);
    }
    if (opts.parameters && opts.parameters.length > 0) {
        tlvs.push([0x0007, textEncoder.encode(JSON.stringify(opts.parameters))]);
    }
    if (opts.swfUrl && opts.swfUrl.length > 0) {
        tlvs.push([0x0008, textEncoder.encode(opts.swfUrl)]);
    }
    const normalizedCap = normalizeMaxTimeoutChecks(opts.maxTimeoutChecks);
    if (normalizedCap !== undefined) {
        const capBuf = new Uint8Array(4);
        new DataView(capBuf.buffer).setUint32(0, normalizedCap, true);
        tlvs.push([0x0009, capBuf]);
    }
    if (opts.baseUrl && opts.baseUrl.trim().length > 0) {
        tlvs.push([0x000A, textEncoder.encode(opts.baseUrl.trim())]);
    }
    if (tlvs.length > 0) {
        w.writeVarUint(tlvs.length);
        for (const [tag, val] of tlvs) {
            w.writeU16LE(tag);
            w.writeBytes(val);
        }
    }

    const body = w.finish();
    if (opts.compression === "none") {
        const out = new Uint8Array(6 + gzipStoreSize(body.byteLength));
        out[0] = 0x52; // R
        out[1] = 0x46; // F
        out[2] = 0x52; // R
        out[3] = 0x50; // P
        out[4] = 1; // version 1 LE
        out[5] = 0;
        gzipStoreInto(body, out, 6);
        return out;
    }
    const compressed = await gzipCompress(body);
    const out = new Uint8Array(6 + compressed.byteLength);
    out[0] = 0x52; // R
    out[1] = 0x46; // F
    out[2] = 0x52; // R
    out[3] = 0x50; // P
    out[4] = 1; // version 1 LE
    out[5] = 0;
    out.set(compressed, 6);
    return out;
}

export interface ParsedReplayEnvelope {
    header: ReplayHeader;
    checkpointDeltasGz: Uint8Array[];
}

/**
 * Pure-JS `RFRP` v1 replay parser matching Rust `ReplayEnvelope::decode` bit-for-bit.
 * Allocates ZERO bytes inside WASM linear memory during replay/checkpoint/save-state loading.
 */
export async function parseReplayEnvelope(
    bytes: Uint8Array,
): Promise<ParsedReplayEnvelope> {
    if (bytes.byteLength < 6) {
        throw new Error("Replay blob too short");
    }
    if (
        bytes[0] !== 0x52 ||
        bytes[1] !== 0x46 ||
        bytes[2] !== 0x52 ||
        bytes[3] !== 0x50
    ) {
        throw new Error("Invalid replay magic (expected RFRP)");
    }
    const headerView = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const formatVersion = headerView.getUint16(4, true);
    if (formatVersion !== 1) {
        throw new Error(`Unsupported replay format version: ${formatVersion}`);
    }
    const payload = await gzipDecompress(bytes.subarray(6));
    const view = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
    const decoder = new TextDecoder("utf-8", { fatal: true });
    let pos = 0;

    const readU8 = (): number => {
        if (pos >= payload.byteLength) {
            throw new Error("Unexpected EOF reading u8");
        }
        return payload[pos++]!;
    };
    const readU16 = (): number => {
        if (pos + 2 > payload.byteLength) {
            throw new Error("Unexpected EOF reading u16");
        }
        const v = view.getUint16(pos, true);
        pos += 2;
        return v;
    };
    const readU32 = (): number => {
        if (pos + 4 > payload.byteLength) {
            throw new Error("Unexpected EOF reading u32");
        }
        const v = view.getUint32(pos, true);
        pos += 4;
        return v;
    };
    const readU64 = (): bigint => {
        if (pos + 8 > payload.byteLength) {
            throw new Error("Unexpected EOF reading u64");
        }
        const v = view.getBigUint64(pos, true);
        pos += 8;
        return v;
    };
    const readI64 = (): bigint => {
        if (pos + 8 > payload.byteLength) {
            throw new Error("Unexpected EOF reading i64");
        }
        const v = view.getBigInt64(pos, true);
        pos += 8;
        return v;
    };
    const readF32 = (): number => {
        if (pos + 4 > payload.byteLength) {
            throw new Error("Unexpected EOF reading f32");
        }
        const v = view.getFloat32(pos, true);
        pos += 4;
        return v;
    };
    const readF64 = (): number => {
        if (pos + 8 > payload.byteLength) {
            throw new Error("Unexpected EOF reading f64");
        }
        const v = view.getFloat64(pos, true);
        pos += 8;
        return v;
    };
    const readVarUint = (): number => {
        let result = 0;
        let shift = 0;
        for (;;) {
            const b = readU8();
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
        if (pos + len > payload.byteLength) {
            throw new Error("Unexpected EOF reading byte slice");
        }
        const slice = payload.subarray(pos, pos + len);
        pos += len;
        return slice;
    };
    const readStr = (): string => decoder.decode(readBytes());

    const wasmBuildId = readStr();
    const ruffleCommit = readStr();
    if (pos + 32 > payload.byteLength) {
        throw new Error("Unexpected EOF reading swf_sha256");
    }
    const swfSha256 = bytesToHex(payload.subarray(pos, pos + 32));
    pos += 32;
    const seed = readU64();
    const startEpochMs = Number(readI64());
    const fixedFps = readF64();
    if (!Number.isFinite(fixedFps) || fixedFps < 0) {
        throw new Error(`Invalid replay fixed_fps: ${fixedFps}`);
    }
    const totalFrames = readU32();

    const solCount = readVarUint();
    if (solCount > 10_000) {
        throw new Error(`Replay solCount exceeds limit (${solCount})`);
    }
    const initialSols: Array<[string, number[]]> = [];
    for (let i = 0; i < solCount; i++) {
        const name = readStr();
        const data = readBytes();
        initialSols.push([name, Array.from(data)]);
    }

    const cpCount = readVarUint();
    if (cpCount > 100_000) {
        throw new Error(`Replay checkpoint count exceeds limit (${cpCount})`);
    }
    const checkpoints: ReplayCheckpointMeta[] = [];
    const checkpointDeltasGz: Uint8Array[] = [];
    for (let i = 0; i < cpCount; i++) {
        const frameIndex = readVarUint();
        if (frameIndex > 0xffff_ffff) {
            throw new Error(`Replay checkpoint frame_index exceeds u32 range (${frameIndex})`);
        }
        const stateHash = readU64();
        const deltaGz = readBytes();
        checkpoints.push({
            frame_index: frameIndex,
            state_hash: formatHex64(stateHash),
            byte_len: deltaGz.byteLength,
        });
        checkpointDeltasGz.push(deltaGz);
    }

    const evCount = readVarUint();
    if (evCount > 5_000_000) {
        throw new Error(`Replay event count exceeds limit (${evCount})`);
    }
    const stampedEvents: StampedReplayEvent[] = [];
    let curFrame = 0;
    for (let i = 0; i < evCount; i++) {
        curFrame += readVarUint();
        if (curFrame > 0xffff_ffff) {
            throw new Error(`Replay event frame exceeds u32 range (${curFrame})`);
        }
        const kind = readU8();
        let ev: ReplayInputEventBase;
        switch (kind) {
            case 0:
                ev = { kind: "mouse_move", x: readF32(), y: readF32() };
                break;
            case 1:
                ev = { kind: "mouse_down", x: readF32(), y: readF32(), button: readU8() };
                break;
            case 2:
                ev = { kind: "mouse_up", x: readF32(), y: readF32(), button: readU8() };
                break;
            case 3:
                ev = { kind: "mouse_leave" };
                break;
            case 4:
                ev = { kind: "mouse_wheel", delta_lines: readF32() };
                break;
            case 5:
                ev = { kind: "key_down", code: readStr(), key: readStr(), location: readU8() };
                break;
            case 6:
                ev = { kind: "key_up", code: readStr(), key: readStr(), location: readU8() };
                break;
            case 7: {
                const cp = readVarUint();
                if (cp > 0xffff_ffff) {
                    throw new Error(`text_input codepoint exceeds u32 range: ${cp}`);
                }
                ev = { kind: "text_input", codepoint: cp };
                break;
            }
            case 8:
                ev = { kind: "focus_gained" };
                break;
            case 9:
                ev = { kind: "focus_lost" };
                break;
            case 10:
                ev = { kind: "text_control", code: readU8() };
                break;
            default:
                throw new Error(`Unknown replay input event kind: ${kind}`);
        }
        stampedEvents.push({ frame: curFrame, player_id: 0, event: ev });
    }

    let assetManifestSha256: string | null = null;
    let metadataJson: string | null = null;
    let timezoneOffsetSecs: number | null = null;
    let parameters: Array<[string, string]> = [];
    let swfUrl: string | null = null;
    let baseUrl: string | null = null;
    let maxTimeoutChecks: number | null = null;
    if (pos < payload.byteLength) {
        const tlvCount = readVarUint();
        if (tlvCount > 1024) {
            throw new Error(`Replay TLV count exceeds limit (${tlvCount})`);
        }
        for (let i = 0; i < tlvCount; i++) {
            const tag = readU16();
            const val = readBytes();
            if (tag === 0x0001 && val.byteLength === 32) {
                assetManifestSha256 = bytesToHex(val);
            } else if (tag === 0x0002) {
                metadataJson = decoder.decode(val);
            } else if (tag === 0x0003 && val.byteLength === stampedEvents.length) {
                for (let j = 0; j < stampedEvents.length; j++) {
                    stampedEvents[j]!.player_id = val[j]!;
                }
            } else if (tag === 0x0006 && val.byteLength === 4) {
                const dv = new DataView(val.buffer, val.byteOffset, 4);
                timezoneOffsetSecs = dv.getInt32(0, true);
            } else if (tag === 0x0007) {
                // Validate UTF-8 outside JSON.parse catch so invalid UTF-8 rejects just like Rust `validate_utf8_tlv`.
                const text = decoder.decode(val);
                try {
                    const parsed = JSON.parse(text) as unknown;
                    if (Array.isArray(parsed)) {
                        parameters = parsed
                            .filter(
                                (item): item is [string, string] =>
                                    Array.isArray(item) && item.length >= 2,
                            )
                            .map(([k, v]) => [String(k), String(v)]);
                    }
                } catch {
                    // Ignore non-JSON optional TLV content (UTF-8 already validated above)
                }
            } else if (tag === 0x0008) {
                swfUrl = decoder.decode(val);
            } else if (tag === 0x0009 && val.byteLength === 4) {
                const dv = new DataView(val.buffer, val.byteOffset, 4);
                const v = dv.getUint32(0, true);
                maxTimeoutChecks = v > 0 ? v : null;
            } else if (tag === 0x000A) {
                baseUrl = decoder.decode(val);
            }
        }
        if (pos !== payload.byteLength) {
            throw new Error(
                `Trailing bytes after RFRP TLV trailer (${payload.byteLength - pos} extra bytes)`,
            );
        }
    }

    const byFrame = new Map<number, ReplayInputEvent[]>();
    for (const se of stampedEvents) {
        const list = byFrame.get(se.frame) ?? [];
        list.push(
            se.player_id !== 0
                ? { ...se.event, playerId: se.player_id }
                : { ...se.event },
        );
        byFrame.set(se.frame, list);
    }
    const eventsByFrame = Array.from(byFrame.entries()).sort((a, b) => a[0] - b[0]);

    return {
        header: {
            format_version: formatVersion,
            wasm_build_id: wasmBuildId,
            ruffle_commit: ruffleCommit,
            swf_sha256: swfSha256,
            asset_manifest_sha256: assetManifestSha256,
            metadata_json: metadataJson,
            seed_lo: Number(seed & 0xffff_ffffn),
            seed_hi: Number((seed >> 32n) & 0xffff_ffffn),
            start_epoch_ms: startEpochMs,
            fixed_fps: fixedFps,
            timezone_offset_secs: timezoneOffsetSecs,
            parameters,
            swf_url: swfUrl,
            base_url: baseUrl,
            max_timeout_checks: maxTimeoutChecks,
            total_frames: totalFrames,
            event_count: stampedEvents.length,
            checkpoint_count: checkpoints.length,
            checkpoints,
            events_by_frame: eventsByFrame,
            stamped_events: stampedEvents,
            initial_sols: initialSols,
        },
        checkpointDeltasGz,
    };
}

export interface EncodeSaveStateEnvelopeOptions {
    wasmBuildId: string;
    ruffleCommit: string;
    swfSha256Hex: string;
    frameIndex: number;
    seed: bigint;
    startEpochMs: number;
    fixedFps: number;
    rawMemLen: number;
    stateHash: bigint;
    canonicalRecipe: Uint8Array;
    pageDeltaGz: Uint8Array | null;
    /** Raw uncompressed page delta to embed directly as stored-block gzip (zero intermediate copy). */
    pageDeltaRawUncompressed?: Uint8Array | null | undefined;
    sols: Array<[string, number[]]>;
    assetManifestSha256Hex?: string;
    baselineT0Hash?: bigint | undefined;
    timezoneOffsetSecs?: number | undefined;
    parameters?: Array<[string, string]> | undefined;
    swfUrl?: string | undefined;
    baseUrl?: string | undefined;
    maxTimeoutChecks?: number | undefined;
}

/**
 * Pure-JS `RFSS` v1 save-state encoder matching Rust `SaveStateEnvelope::encode` bit-for-bit.
 * Allocates ZERO bytes inside WASM linear memory so repeated `saveStateDelta()` calls
 * never pollute WASM heap pages or alter `getStateHash()`.
 */
export async function encodeSaveStateEnvelope(
    opts: EncodeSaveStateEnvelopeOptions,
): Promise<Uint8Array> {
    const rawUncomp = opts.pageDeltaRawUncompressed ?? null;
    const deltaEstLen = rawUncomp
        ? gzipStoreSize(rawUncomp.byteLength)
        : (opts.pageDeltaGz?.byteLength ?? 0);
    const w = new ByteWriter(
        256 + opts.canonicalRecipe.byteLength + deltaEstLen,
    );
    w.writeU8(0x52); // R
    w.writeU8(0x46); // F
    w.writeU8(0x53); // S
    w.writeU8(0x53); // S
    w.writeU16LE(1); // version 1
    w.writeStr(opts.wasmBuildId);
    w.writeStr(opts.ruffleCommit);
    w.writeRaw(hexToBytes32(opts.swfSha256Hex));
    w.writeU32LE(opts.frameIndex);
    w.writeU64LE(opts.seed);
    w.writeI64LE(BigInt(Math.round(opts.startEpochMs)));
    w.writeF64LE(opts.fixedFps);
    w.writeU32LE(opts.rawMemLen);
    w.writeU64LE(opts.stateHash);

    let flags = 0;
    if (opts.canonicalRecipe.byteLength > 0) {
        flags |= 1 << 0;
    }
    if (rawUncomp !== null || opts.pageDeltaGz !== null) {
        flags |= 1 << 1;
    }
    if (opts.sols.length > 0) {
        flags |= 1 << 2;
    }
    w.writeU8(flags);

    if ((flags & 1) !== 0) {
        w.writeBytes(opts.canonicalRecipe);
    }
    if (rawUncomp !== null) {
        w.writeGzipStoredBytes(rawUncomp);
    } else if (opts.pageDeltaGz !== null) {
        w.writeBytes(opts.pageDeltaGz);
    }
    if ((flags & 4) !== 0) {
        const sw = new ByteWriter(128);
        sw.writeVarUint(opts.sols.length);
        for (const [name, data] of opts.sols) {
            sw.writeStr(name);
            sw.writeBytes(Uint8Array.from(data));
        }
        const solGz = await gzipCompress(sw.finish());
        w.writeBytes(solGz);
    }
    const tlvs: Array<[number, Uint8Array]> = [];
    if (opts.assetManifestSha256Hex && opts.assetManifestSha256Hex.length === 64) {
        tlvs.push([0x0001, hexToBytes32(opts.assetManifestSha256Hex)]);
    }
    if (opts.baselineT0Hash !== undefined) {
        const buf = new Uint8Array(8);
        new DataView(buf.buffer).setBigUint64(0, opts.baselineT0Hash & MASK64, true);
        tlvs.push([0x0004, buf]);
    }
    if (opts.sols.length > 0) {
        const buf = new Uint8Array(4);
        new DataView(buf.buffer).setUint32(0, opts.sols.length >>> 0, true);
        tlvs.push([0x0005, buf]);
    }
    if (
        opts.timezoneOffsetSecs !== undefined &&
        (opts.timezoneOffsetSecs | 0) !== 0
    ) {
        const tzBuf = new Uint8Array(4);
        new DataView(tzBuf.buffer).setInt32(0, opts.timezoneOffsetSecs | 0, true);
        tlvs.push([0x0006, tzBuf]);
    }
    if (opts.parameters && opts.parameters.length > 0) {
        tlvs.push([0x0007, textEncoder.encode(JSON.stringify(opts.parameters))]);
    }
    if (opts.swfUrl && opts.swfUrl.length > 0) {
        tlvs.push([0x0008, textEncoder.encode(opts.swfUrl)]);
    }
    const normalizedCap = normalizeMaxTimeoutChecks(opts.maxTimeoutChecks);
    if (normalizedCap !== undefined) {
        const capBuf = new Uint8Array(4);
        new DataView(capBuf.buffer).setUint32(0, normalizedCap, true);
        tlvs.push([0x0009, capBuf]);
    }
    if (opts.baseUrl && opts.baseUrl.trim().length > 0) {
        tlvs.push([0x000A, textEncoder.encode(opts.baseUrl.trim())]);
    }
    if (tlvs.length > 0) {
        w.writeVarUint(tlvs.length);
        for (const [tag, val] of tlvs) {
            w.writeU16LE(tag);
            w.writeBytes(val);
        }
    }

    return new Uint8Array(w.finish());
}


/**
 * Pure-JS zero-WASM inspector for compressed `RFRP` v1 replay blobs.
 * Parses header, metadata, duration, checkpoints, and event statistics without
 * instantiating `ruffle_det_vm.wasm`.
 */
export async function inspectReplay(
    blob: Uint8Array,
): Promise<ReplayInspection> {
    const { header } = await parseReplayEnvelope(blob);
    let metadata: Record<string, unknown> | null = null;
    if (header.metadata_json) {
        try {
            const parsed = JSON.parse(header.metadata_json) as unknown;
            if (
                parsed !== null &&
                typeof parsed === "object" &&
                !Array.isArray(parsed)
            ) {
                metadata = parsed as Record<string, unknown>;
            }
        } catch {
            metadata = null;
        }
    }
    const fps =
        Number.isFinite(header.fixed_fps) && header.fixed_fps > 0
            ? header.fixed_fps
            : 60;
    return {
        header,
        byteSize: blob.byteLength,
        durationSeconds: header.total_frames / fps,
        metadata,
        checkpointFrames: (header.checkpoints ?? []).map((cp) => cp.frame_index),
        eventFrameCount: Object.keys(header.events_by_frame).length,
    };
}

/**
 * Pure-JS zero-WASM inspector for `RFSS` v1 save-state blobs.
 * Inspects header, Layer-1 recipe (if embedded), and payload flags without
 * instantiating `ruffle_det_vm.wasm`.
 */
export async function inspectSaveState(
    blob: Uint8Array,
): Promise<SaveStateInspection> {
    const { header, canonicalRecipe, pageDeltaGz, solsGz } =
        parseSaveStateEnvelope(blob);
    const recipeInspection = canonicalRecipe
        ? await inspectReplay(canonicalRecipe)
        : null;
    return {
        header,
        byteSize: blob.byteLength,
        hasCanonicalRecipe: canonicalRecipe !== null,
        hasPageDelta: pageDeltaGz !== null,
        hasSols: solsGz !== null,
        recipeInspection,
    };
}

/**
 * Pure-JS pixel diff between two straight-RGBA buffers (e.g. from `renderFrameRgba()`).
 */
export function diffRgbaFrames(
    a: Uint8Array,
    b: Uint8Array,
    options?: RgbaDiffOptions,
): RgbaDiffResult {
    if (a.byteLength !== b.byteLength || a.byteLength % 4 !== 0) {
        throw new Error(
            `RGBA frame length mismatch or non-RGBA stride (${a.byteLength} vs ${b.byteLength})`,
        );
    }
    const tol = Math.max(0, Math.floor(options?.tolerance ?? 0));
    const totalPixels = a.byteLength >>> 2;
    let mismatchPixels = 0;
    let maxChannelDiff = 0;
    for (let i = 0; i < a.byteLength; i += 4) {
        const dr = Math.abs(a[i]! - b[i]!);
        const dg = Math.abs(a[i + 1]! - b[i + 1]!);
        const db = Math.abs(a[i + 2]! - b[i + 2]!);
        const da = Math.abs(a[i + 3]! - b[i + 3]!);
        const d = Math.max(dr, dg, db, da);
        if (d > maxChannelDiff) {
            maxChannelDiff = d;
        }
        if (d > tol) {
            mismatchPixels++;
        }
    }
    return {
        equal: mismatchPixels === 0,
        totalPixels,
        mismatchPixels,
        maxChannelDiff,
    };
}
