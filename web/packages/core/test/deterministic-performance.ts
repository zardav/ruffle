import { strict as assert } from "node:assert";
import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath, pathToFileURL } from "node:url";
import zlib from "node:zlib";
import {
    CanvasAudioBridge,
    DeterministicController,
    applyFiltersToStraightRgba,
    countDirtyPages,
    DeterministicWorkerClient,
    attachDeterministicWorkerHost,
    computeWasmBuildIdFromBytes,
    crc32,
    decodeFramePacket,
    decodeFramePacketMetaAndPcm,
    encodeInputBatch,
    encodePageDeltaRaw,
    findDirtyPageIndices,
    gzipDecompress,
    gzipStore,
    hashBaselineT0,
    hashDirtyPages,
    inspectReplay,
    inspectSaveState,
    xxHash64,
} from "../src/deterministic/index.js";
import type {
    DetVmWasmBinding,
    DeterminismConfig,
    ReplayInputEvent,
    WgpuPresenterLike,
    WorkerPortLike,
} from "../src/deterministic/index.js";

const __dirname = fileURLToPath(new URL(".", import.meta.url));
const coreDir = path.resolve(__dirname, "..");
const repoRoot = path.resolve(coreDir, "../../..");
const detVmJsPath = path.join(coreDir, "dist", "det-vm", "ruffle_det_vm.js");
const detVmWasmPath = path.join(
    coreDir,
    "dist",
    "det-vm",
    "ruffle_det_vm_bg.wasm",
);

// Independent canonical XXH64 reference (pure BigInt) to prove the inline WASM
// accelerator matches the spec bit-for-bit across all lengths and chunk edges.
const U64_MASK = 0xffff_ffff_ffff_ffffn;
const P1 = 11400714785074694791n;
const P2 = 14029467366897019727n;
const P3 = 1609587929392839161n;
const P4 = 9650029242287828579n;
const P5 = 2870177450012600261n;

function rotl64(x: bigint, r: bigint): bigint {
    return ((x << r) | (x >> (64n - r))) & U64_MASK;
}

function readU64Ref(data: Uint8Array, off: number): bigint {
    const lo = BigInt(
        (data[off]! |
            (data[off + 1]! << 8) |
            (data[off + 2]! << 16) |
            (data[off + 3]! << 24)) >>>
            0,
    );
    const hi = BigInt(
        (data[off + 4]! |
            (data[off + 5]! << 8) |
            (data[off + 6]! << 16) |
            (data[off + 7]! << 24)) >>>
            0,
    );
    return lo | (hi << 32n);
}

function readU32Ref(data: Uint8Array, off: number): bigint {
    return BigInt(
        (data[off]! |
            (data[off + 1]! << 8) |
            (data[off + 2]! << 16) |
            (data[off + 3]! << 24)) >>>
            0,
    );
}

function refXxHash64(data: Uint8Array, seed: bigint): bigint {
    const len = data.length;
    let i = 0;
    let h64: bigint;
    if (len >= 32) {
        let v1 = (seed + P1 + P2) & U64_MASK;
        let v2 = (seed + P2) & U64_MASK;
        let v3 = seed & U64_MASK;
        let v4 = (seed - P1) & U64_MASK;
        const limit = len - 32;
        while (i <= limit) {
            v1 =
                (rotl64(
                    (v1 + ((readU64Ref(data, i) * P2) & U64_MASK)) & U64_MASK,
                    31n,
                ) *
                    P1) &
                U64_MASK;
            v2 =
                (rotl64(
                    (v2 + ((readU64Ref(data, i + 8) * P2) & U64_MASK)) &
                        U64_MASK,
                    31n,
                ) *
                    P1) &
                U64_MASK;
            v3 =
                (rotl64(
                    (v3 + ((readU64Ref(data, i + 16) * P2) & U64_MASK)) &
                        U64_MASK,
                    31n,
                ) *
                    P1) &
                U64_MASK;
            v4 =
                (rotl64(
                    (v4 + ((readU64Ref(data, i + 24) * P2) & U64_MASK)) &
                        U64_MASK,
                    31n,
                ) *
                    P1) &
                U64_MASK;
            i += 32;
        }
        h64 =
            (rotl64(v1, 1n) +
                rotl64(v2, 7n) +
                rotl64(v3, 12n) +
                rotl64(v4, 18n)) &
            U64_MASK;
        for (const v of [v1, v2, v3, v4]) {
            const k = (rotl64((v * P2) & U64_MASK, 31n) * P1) & U64_MASK;
            h64 = ((h64 ^ k) * P1 + P4) & U64_MASK;
        }
    } else {
        h64 = (seed + P5) & U64_MASK;
    }
    h64 = (h64 + BigInt(len)) & U64_MASK;
    while (i + 8 <= len) {
        const k1 =
            (rotl64((readU64Ref(data, i) * P2) & U64_MASK, 31n) * P1) &
            U64_MASK;
        h64 = (rotl64(h64 ^ k1, 27n) * P1 + P4) & U64_MASK;
        i += 8;
    }
    if (i + 4 <= len) {
        h64 =
            (rotl64(h64 ^ ((readU32Ref(data, i) * P1) & U64_MASK), 23n) * P2 +
                P3) &
            U64_MASK;
        i += 4;
    }
    while (i < len) {
        h64 =
            (rotl64(h64 ^ ((BigInt(data[i]!) * P5) & U64_MASK), 11n) * P1) &
            U64_MASK;
        i += 1;
    }
    h64 ^= h64 >> 33n;
    h64 = (h64 * P2) & U64_MASK;
    h64 ^= h64 >> 29n;
    h64 = (h64 * P3) & U64_MASK;
    h64 ^= h64 >> 32n;
    return h64;
}

function makePatternBuffer(len: number, salt: number): Uint8Array {
    const out = new Uint8Array(len);
    let x = (0x9e3779b9 ^ salt) >>> 0;
    for (let i = 0; i < len; i += 4) {
        x ^= x << 13;
        x ^= x >>> 17;
        x ^= x << 5;
        out[i] = x & 0xff;
        if (i + 1 < len) out[i + 1] = (x >>> 8) & 0xff;
        if (i + 2 < len) out[i + 2] = (x >>> 16) & 0xff;
        if (i + 3 < len) out[i + 3] = (x >>> 24) & 0xff;
    }
    return out;
}

let instCounter = 0;

function makeWasmLoader(): () => Promise<DetVmWasmBinding> {
    const rawBuf = fs.readFileSync(detVmWasmPath);
    const wasmBytes = new Uint8Array(new ArrayBuffer(rawBuf.byteLength));
    wasmBytes.set(rawBuf);

    let compiledPromise: Promise<WebAssembly.Module> | null = null;
    let buildIdPromise: Promise<string> | null = null;

    return async () => {
        if (!compiledPromise) {
            compiledPromise = WebAssembly.compile(wasmBytes);
        }
        if (!buildIdPromise) {
            buildIdPromise = computeWasmBuildIdFromBytes(wasmBytes);
        }
        const [compiled, wasmBuildId] = await Promise.all([
            compiledPromise,
            buildIdPromise,
        ]);
        const modUrl = `${pathToFileURL(detVmJsPath).href}?perfTest=${++instCounter}`;
        const mod = (await import(modUrl)) as {
            default: (
                moduleOrPath: { module_or_path: WebAssembly.Module },
            ) => Promise<{ memory: WebAssembly.Memory }>;
            WasmDeterministicVm: DetVmWasmBinding["WasmDeterministicVm"];
            decode_replay_blob: DetVmWasmBinding["decode_replay_blob"];
            extract_replay_checkpoint_delta: DetVmWasmBinding["extract_replay_checkpoint_delta"];
            decode_save_state_header: DetVmWasmBinding["decode_save_state_header"];
            extract_save_state_page_delta: DetVmWasmBinding["extract_save_state_page_delta"];
            extract_save_state_recipe: DetVmWasmBinding["extract_save_state_recipe"];
            default_wasm_build_id: DetVmWasmBinding["default_wasm_build_id"];
        };
        const out = await mod.default({ module_or_path: compiled });
        return {
            memory: out.memory,
            WasmDeterministicVm: mod.WasmDeterministicVm,
            decode_replay_blob: mod.decode_replay_blob,
            extract_replay_checkpoint_delta:
                mod.extract_replay_checkpoint_delta,
            decode_save_state_header: mod.decode_save_state_header,
            extract_save_state_page_delta: mod.extract_save_state_page_delta,
            extract_save_state_recipe: mod.extract_save_state_recipe,
            default_wasm_build_id: mod.default_wasm_build_id,
            wasmBuildId,
        };
    };
}

describe("Deterministic performance, WASM codec acceleration & incremental rollback parity", function () {
    this.timeout(60_000);

    it("xxHash64 matches canonical XXH64 reference across edge lengths and multi-chunk boundaries", () => {
        const lengths = [
            0, 1, 3, 4, 7, 8, 15, 16, 31, 32, 33, 63, 64, 127, 255, 4096,
            65_535, 65_536, 65_537, 131_071, 131_072, 131_073, 196_608, 262_144,
            300_003,
        ];
        const seeds = [0n, 1n, 0x5246_4445n, 0xffff_ffff_ffff_ffffn];
        for (const seed of seeds) {
            for (const len of lengths) {
                const buf = makePatternBuffer(
                    len,
                    len * 31 + Number(seed & 0xffffn),
                );
                const got = xxHash64(buf, seed);
                const expected = refXxHash64(buf, seed);
                assert.strictEqual(
                    got,
                    expected,
                    `xxHash64 mismatch for len=${len}, seed=${seed.toString(16)}`,
                );
            }
        }
    });

    it("hashDirtyPages, encodePageDeltaRaw(skipHash), and findDirtyPageIndices are bit-exact across growth & sparse/dense deltas", () => {
        const PAGE = 4096;
        const base = makePatternBuffer(64 * PAGE, 101);
        const cur = new Uint8Array(80 * PAGE);
        cur.set(base, 0);
        // Dirty pages at start, mid-page, last byte, and in the grown region
        const expectedDirty = new Set<number>([0, 1, 7, 15, 31, 32, 63]);
        cur[0] = (cur[0]! ^ 0x01) & 0xff;
        cur[1 * PAGE + 2048] = (cur[1 * PAGE + 2048]! ^ 0x80) & 0xff;
        cur[7 * PAGE + 4095] = (cur[7 * PAGE + 4095]! ^ 0xff) & 0xff;
        cur[15 * PAGE + 3] = (cur[15 * PAGE + 3]! ^ 0x55) & 0xff;
        cur[31 * PAGE + 1000] = (cur[31 * PAGE + 1000]! ^ 0x11) & 0xff;
        cur[32 * PAGE + 4092] = (cur[32 * PAGE + 4092]! ^ 0x22) & 0xff;
        cur[63 * PAGE + 4095] = (cur[63 * PAGE + 4095]! ^ 0x33) & 0xff;
        // Grown pages 64..79: touch page 79 so effLen covers all 80 pages
        // (every page beyond baseline.length up to effLen is marked dirty).
        cur[64 * PAGE + 17] = 0x99;
        cur[70 * PAGE + 4095] = 0xaa;
        cur[79 * PAGE] = 0xbb;
        for (let pg = 64; pg < 80; pg++) {
            expectedDirty.add(pg);
        }

        const found = findDirtyPageIndices(base, cur);
        assert.deepStrictEqual(
            found,
            Array.from(expectedDirty).sort((a, b) => a - b),
            "findDirtyPageIndices mismatch on sparse + grown buffer",
        );

        const withHash = encodePageDeltaRaw(base, cur);
        const withoutHash = encodePageDeltaRaw(base, cur, { skipHash: true });
        assert.deepStrictEqual(
            withoutHash.raw,
            withHash.raw,
            "encodePageDeltaRaw skipHash changed delta payload bytes",
        );
        assert.strictEqual(withoutHash.dirtyPages, expectedDirty.size);
        assert.strictEqual(withoutHash.stateHash, 0n);

        const fastDirtyHash = hashDirtyPages(base, cur);
        assert.strictEqual(
            fastDirtyHash,
            withHash.stateHash,
            "hashDirtyPages diverged from encodePageDeltaRaw.stateHash",
        );

        // Verify baseline hash matches refXxHash64
        assert.strictEqual(
            hashBaselineT0(base),
            refXxHash64(base, 0x5246_4254n),
            "hashBaselineT0 mismatch",
        );
    });

    it("16 MiB hashing, page-delta scan, and rollback diff stay within strict latency budgets", () => {
        const PAGE = 4096;
        const SIZE = 16 * 1024 * 1024; // 16 MiB (typical Flash game linear memory)
        const base = makePatternBuffer(SIZE, 42);
        const cur = new Uint8Array(base);
        // Dirty 2,000 pages (~8 MiB, typical steady-state dirty set vs T0)
        for (let p = 0; p < 2000; p++) {
            const idx = (p * 2) % (SIZE / PAGE);
            const off = idx * PAGE + (p & 4095);
            cur[off] = (cur[off]! ^ 0x5a) & 0xff;
        }
        // Incremental next-frame buffer: only 48 pages changed vs `cur`
        const next = new Uint8Array(cur);
        for (let p = 0; p < 48; p++) {
            const off = p * 73 * PAGE + 123;
            next[off] = (next[off]! ^ 0xa5) & 0xff;
        }

        // Warmup JIT + WASM accelerator once
        hashBaselineT0(base.subarray(0, 65536));
        hashDirtyPages(base.subarray(0, 65536), cur.subarray(0, 65536));
        findDirtyPageIndices(cur.subarray(0, 65536), next.subarray(0, 65536));

        const t0 = performance.now();
        const baseHash = hashBaselineT0(base);
        const baselineMs = performance.now() - t0;

        const t1 = performance.now();
        const dirtyHash = hashDirtyPages(base, cur);
        const hashDirtyMs = performance.now() - t1;

        const t2 = performance.now();
        const deltaSkip = encodePageDeltaRaw(base, cur, { skipHash: true });
        const deltaSkipMs = performance.now() - t2;

        const t3 = performance.now();
        const incrDirty = findDirtyPageIndices(cur, next);
        const incrScanMs = performance.now() - t3;

        assert.notStrictEqual(baseHash, 0n);
        assert.notStrictEqual(dirtyHash, 0n);
        assert.strictEqual(deltaSkip.dirtyPages, 2000);
        assert.strictEqual(incrDirty.length, 48);

        // Generous budgets for shared CI runners while hard-blocking any return
        // to the old ~700-1700ms BigInt/full-copy bottleneck.
        assert.ok(
            baselineMs < 120,
            `hashBaselineT0(16MiB) too slow: ${baselineMs.toFixed(2)}ms (budget < 120ms)`,
        );
        assert.ok(
            hashDirtyMs < 120,
            `hashDirtyPages(16MiB, 2000 dirty) too slow: ${hashDirtyMs.toFixed(2)}ms (budget < 120ms)`,
        );
        assert.ok(
            deltaSkipMs < 100,
            `encodePageDeltaRaw(16MiB, skipHash) too slow: ${deltaSkipMs.toFixed(2)}ms (budget < 100ms)`,
        );
        assert.ok(
            incrScanMs < 40,
            `findDirtyPageIndices(16MiB, 48 dirty) too slow: ${incrScanMs.toFixed(2)}ms (budget < 40ms)`,
        );
    });

    it("incremental rollback ring (interval=1) stays fast, memory-bounded, and 100% bit-exact across seek, eviction, and rollbackAndResimulate", async function () {
        if (!fs.existsSync(detVmWasmPath)) {
            this.skip();
            return;
        }
        const swfPath = path.join(
            repoRoot,
            "tests",
            "tests",
            "swfs",
            "avm1",
            "mouse_events",
            "test.swf",
        );
        if (!fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));
        const wasmLoader = makeWasmLoader();
        const cfg: DeterminismConfig = {
            seed: 0x0102_0304_0506_0708n,
            startEpochMs: 1_715_000_000_000,
            fixedFps: 60,
            timezoneOffsetSecs: 0,
            wasmLoader,
        };

        const scriptInputs = (f: number): ReplayInputEvent[] => {
            if (f === 12) return [{ kind: "mouse_move", x: 50, y: 50 }];
            if (f === 14) {
                return [{ kind: "mouse_down", x: 50, y: 50, button: 0 }];
            }
            if (f === 16) {
                return [{ kind: "mouse_up", x: 50, y: 50, button: 0 }];
            }
            if (f === 75) return [{ kind: "mouse_move", x: 180, y: 120 }];
            if (f === 90) {
                return [{ kind: "mouse_down", x: 180, y: 120, button: 0 }];
            }
            if (f === 95) {
                return [{ kind: "mouse_up", x: 180, y: 120, button: 0 }];
            }
            return [];
        };

        // 1. Live controller with aggressive interval=1 rollback buffer (60 slots -> exercises eviction over 120 frames)
        const ctrl = new DeterministicController();
        const truth = new DeterministicController();
        try {
            ctrl.configureDeterminism(cfg);
            ctrl.enableRollbackBuffer(60, 1);
            await ctrl.loadSwf(swfBytes);

            const hashesByFrame = new Map<
                number,
                { logical: string; state: string }
            >();
            const tStart = performance.now();
            for (let f = 0; f < 120; f++) {
                ctrl.stepFrame(scriptInputs(f), {
                    render: true,
                    playAudio: false,
                });
                if (f + 1 === 70 || f + 1 === 95 || f + 1 === 120) {
                    hashesByFrame.set(f + 1, {
                        logical: ctrl.getLogicalStateHash(),
                        state: ctrl.getStateHash(),
                    });
                }
            }
            const elapsedMs = performance.now() - tStart;
            const avgMsPerFrame = elapsedMs / 120;
            const stats = ctrl.getMemoryStats();

            assert.ok(
                avgMsPerFrame < 15,
                `120 frames with interval=1 rollback too slow: ${avgMsPerFrame.toFixed(2)}ms/frame (budget < 15ms/frame)`,
            );
            // Incremental reverse-diff ring must stay dramatically smaller than 60 full dirty copies
            assert.ok(
                stats.rollbackRingBytes < 32 * 1024 * 1024,
                `rollbackRingBytes grew unexpectedly large: ${(stats.rollbackRingBytes / (1024 * 1024)).toFixed(2)} MiB`,
            );

            // 2. Verify seekLiveFrame across retained slots (earliest, middle, end) reproduces exact state
            for (const target of [95, 70]) {
                await ctrl.seekLiveFrame(target);
                const expected = hashesByFrame.get(target)!;
                assert.strictEqual(
                    ctrl.getFrameIndex(),
                    target,
                    `seekLiveFrame(${target}) frame mismatch`,
                );
                assert.strictEqual(
                    ctrl.getLogicalStateHash(),
                    expected.logical,
                    `seekLiveFrame(${target}) logical hash mismatch`,
                );
                assert.strictEqual(
                    ctrl.getStateHash(),
                    expected.state,
                    `seekLiveFrame(${target}) raw WASM memory hash mismatch`,
                );
            }

            // Advance back to 120 with identical inputs and verify bit-exactness
            for (let f = 70; f < 120; f++) {
                ctrl.stepFrame(scriptInputs(f), {
                    render: true,
                    playAudio: false,
                });
            }
            assert.strictEqual(
                ctrl.getLogicalStateHash(),
                hashesByFrame.get(120)!.logical,
                "Re-advancing after seekLiveFrame diverged",
            );

            // 3. Verify rollbackAndResimulate with corrected late input matches a clean ground-truth run
            const correctedFrame = 88;
            const lateInput: ReplayInputEvent[] = [
                { kind: "mouse_move", x: 240, y: 160 },
                { kind: "mouse_down", x: 240, y: 160, button: 0 },
            ];
            await ctrl.rollbackAndResimulate(correctedFrame, {
                [correctedFrame]: lateInput,
            });

            truth.configureDeterminism(cfg);
            await truth.loadSwf(swfBytes);
            for (let f = 0; f < 120; f++) {
                const evs = f === correctedFrame ? lateInput : scriptInputs(f);
                truth.stepFrame(evs, { render: f === 119, playAudio: false });
            }

            assert.strictEqual(ctrl.getFrameIndex(), 120);
            assert.strictEqual(
                ctrl.getLogicalStateHash(),
                truth.getLogicalStateHash(),
                "Incremental rollbackAndResimulate diverged from clean ground-truth run",
            );

            // 4. Verify decodeFramePacket({ skipCommands: true }) preserves metadata & PCM while skipping draw commands
            const rawBinding = await wasmLoader();
            const vm = new rawBinding.WasmDeterministicVm(
                swfBytes,
                "https://ruffle.rs/perf-test.swf",
                0x05060708,
                0x01020304,
                cfg.startEpochMs ?? 1_715_000_000_000,
                cfg.fixedFps ?? 60,
                rawBinding.wasmBuildId ?? rawBinding.default_wasm_build_id(),
                "perf-test",
                "[]",
            );
            try {
                const pkt = vm.step_frame_empty
                    ? vm.step_frame_empty(true)
                    : vm.step_frame("[]", true);
                const fullDec = decodeFramePacket(pkt);
                const skipDec = decodeFramePacket(pkt, { skipCommands: true });
                assert.strictEqual(skipDec.frameIndex, fullDec.frameIndex);
                assert.deepStrictEqual(skipDec.clear, fullDec.clear);
                assert.deepStrictEqual(
                    skipDec.pcmInterleaved,
                    fullDec.pcmInterleaved,
                );
                assert.strictEqual(skipDec.commands.length, 0);
            } finally {
                vm.free();
            }
        } finally {
            ctrl.destroy();
            truth.destroy();
        }
    });
    it("WASM CRC32 + RFC 1952 gzipStore + fast stored-gzip gzipDecompress match node:zlib bit-for-bit and meet throughput budgets", async function () {
        const crc32Ref = (bytes: Uint8Array): number => {
            let c = 0xffff_ffff;
            for (let i = 0; i < bytes.length; i++) {
                c ^= bytes[i]!;
                for (let b = 0; b < 8; b++) {
                    c = (c & 1) !== 0 ? (c >>> 1) ^ 0xedb8_8320 : c >>> 1;
                }
            }
            return (c ^ 0xffff_ffff) >>> 0;
        };
        const edgeLengths = [
            0, 1, 2, 3, 4, 7, 15, 31, 64, 4096, 65534, 65535, 65536, 131070,
            131071, 131072, 200000,
        ];
        for (const len of edgeLengths) {
            const data = new Uint8Array(len);
            let s = (0x9e3779b9 ^ len) >>> 0;
            for (let i = 0; i < len; i++) {
                s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
                data[i] = (s >>> 24) & 0xff;
            }
            // Bit-exact IEEE CRC-32 vs independent canonical reference
            assert.strictEqual(
                crc32(data),
                crc32Ref(data),
                `crc32 mismatch at length ${len}`,
            );
            // Bit-exact RFC 1952 stored-gzip interoperability with node:zlib.gunzipSync
            const stored = gzipStore(data);
            const nodeUnzipped = new Uint8Array(zlib.gunzipSync(stored));
            assert.deepStrictEqual(
                nodeUnzipped,
                data,
                `node:zlib.gunzipSync(gzipStore) mismatch at length ${len}`,
            );
            // Bit-exact fast stored-gzip decoder round-trip
            const fastUnzipped = await gzipDecompress(stored);
            assert.deepStrictEqual(
                fastUnzipped,
                data,
                `gzipDecompress(gzipStore) mismatch at length ${len}`,
            );
            // Fallback compressed DEFLATE stream (from node:zlib.gzipSync) still decodes bit-for-bit
            const compressed = new Uint8Array(zlib.gzipSync(data));
            const fallbackUnzipped = await gzipDecompress(compressed);
            assert.deepStrictEqual(
                fallbackUnzipped,
                data,
                `gzipDecompress(zlib.gzipSync) mismatch at length ${len}`,
            );
        }

        // Strict throughput budgets on 10 MiB buffer (catches any regression to pure-JS CRC32 or CompressionStream)
        const tenMib = new Uint8Array(10 * 1024 * 1024);
        for (let i = 0; i < tenMib.length; i += 4) {
            tenMib[i] = (i * 13) & 0xff;
            tenMib[i + 1] = ((i >>> 8) * 37) & 0xff;
            tenMib[i + 2] = ((i >>> 16) * 71) & 0xff;
            tenMib[i + 3] = 0xa5;
        }
        // Warm up once
        crc32(tenMib.subarray(0, 65536));
        const tCrc = performance.now();
        const c = crc32(tenMib);
        const crcMs = performance.now() - tCrc;
        assert.strictEqual(
            c,
            typeof zlib.crc32 === "function" ? zlib.crc32(tenMib) : crc32Ref(tenMib),
        );

        const tStore = performance.now();
        const stored10 = gzipStore(tenMib);
        const storeMs = performance.now() - tStore;

        const tDecomp = performance.now();
        const back10 = await gzipDecompress(stored10);
        const decompMs = performance.now() - tDecomp;
        assert.strictEqual(back10.byteLength, tenMib.byteLength);
        assert.strictEqual(xxHash64(back10, 0n), xxHash64(tenMib, 0n));

        assert.ok(
            crcMs < 45,
            `crc32(10MiB) too slow: ${crcMs.toFixed(2)}ms (budget < 45ms)`,
        );
        assert.ok(
            storeMs < 75,
            `gzipStore(10MiB) too slow: ${storeMs.toFixed(2)}ms (budget < 75ms)`,
        );
        assert.ok(
            decompMs < 75,
            `gzipDecompress(stored 10MiB) too slow: ${decompMs.toFixed(2)}ms (budget < 75ms)`,
        );
    });

    it("strict all-features performance & bit-exact parity gate (quick save, fast load, batch headless replay, replay seek, rewind, rollback, hashing)", async function () {
        if (!fs.existsSync(detVmWasmPath)) {
            this.skip();
            return;
        }
        const swfPath = path.join(
            repoRoot,
            "tests",
            "tests",
            "swfs",
            "avm1",
            "mouse_events",
            "test.swf",
        );
        if (!fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));
        const wasmLoader = makeWasmLoader();
        const median = (vals: number[]): number => {
            const s = [...vals].sort((a, b) => a - b);
            return s[Math.floor(s.length / 2)] ?? 0;
        };

        const cfg: DeterminismConfig = {
            seed: 0x0a1b_2c3d_4e5f_6789n,
            startEpochMs: 1_715_000_000_000,
            fixedFps: 60,
            timezoneOffsetSecs: 0,
            checkpointIntervalFrames: 60,
            wasmLoader,
        };

        const scheduledInputs = new Map<number, ReplayInputEvent[]>([
            [0, [{ kind: "mouse_move", x: 40, y: 40 }]],
            [15, [{ kind: "mouse_down", x: 40, y: 40, button: 0 }]],
            [18, [{ kind: "mouse_up", x: 40, y: 40, button: 0 }]],
            [65, [{ kind: "mouse_move", x: 160, y: 110 }]],
            [90, [{ kind: "mouse_down", x: 160, y: 110, button: 0 }]],
            [95, [{ kind: "mouse_up", x: 160, y: 110, button: 0 }]],
            [140, [{ kind: "mouse_move", x: 220, y: 150 }]],
            [150, [{ kind: "mouse_down", x: 220, y: 150, button: 0 }]],
            [155, [{ kind: "mouse_up", x: 220, y: 150, button: 0 }]],
        ]);

        // 1. Direct `step_frames_batch` vs single-frame `step_frame_bin` bit-exactness & validation
        const rawBinding = await wasmLoader();
        const makeRawVm = () =>
            new rawBinding.WasmDeterministicVm(
                swfBytes,
                "https://ruffle.rs/batch-parity.swf",
                0x4e5f6789,
                0x0a1b2c3d,
                1_715_000_000_000,
                60,
                rawBinding.wasmBuildId ?? rawBinding.default_wasm_build_id(),
                "perf-test",
                "[]",
            );
        const vmBatch = makeRawVm();
        const vmSingle = makeRawVm();
        try {
            assert.strictEqual(
                typeof vmBatch.step_frames_batch,
                "function",
                "WasmDeterministicVm must export step_frames_batch",
            );
            assert.strictEqual(
                typeof vmBatch.flush_shared_objects,
                "function",
                "WasmDeterministicVm must export flush_shared_objects",
            );

            // Pack schedule for 120 frames with 6 non-empty frames
            const entries: Array<{ rel: number; bytes: Uint8Array }> = [];
            let totalBytes = 4;
            for (const [f, evs] of scheduledInputs.entries()) {
                if (f < 120) {
                    const b = encodeInputBatch(evs);
                    entries.push({ rel: f, bytes: b });
                    totalBytes += 8 + b.byteLength;
                }
            }
            const sched = new Uint8Array(totalBytes);
            const dv = new DataView(sched.buffer);
            dv.setUint32(0, entries.length, true);
            let off = 4;
            for (const e of entries) {
                dv.setUint32(off, e.rel, true);
                dv.setUint32(off + 4, e.bytes.byteLength, true);
                sched.set(e.bytes, off + 8);
                off += 8 + e.bytes.byteLength;
            }

            // Invalid schedule must throw without advancing frame_index
            const badSched = new Uint8Array(12);
            const badDv = new DataView(badSched.buffer);
            badDv.setUint32(0, 1, true);
            badDv.setUint32(4, 120, true); // rel_frame >= total_frames
            badDv.setUint32(8, 0, true);
            assert.throws(
                () => vmBatch.step_frames_batch!(120, badSched, true),
                /out of range/,
            );
            assert.strictEqual(vmBatch.frame_index(), 0);

            const pktBatch = vmBatch.step_frames_batch!(120, sched, true);
            let pktSingle: Uint8Array = new Uint8Array(0);
            for (let f = 0; f < 120; f++) {
                const evs = scheduledInputs.get(f);
                const render = f === 119;
                if (evs && evs.length > 0) {
                    pktSingle = vmSingle.step_frame_bin!(
                        encodeInputBatch(evs),
                        render,
                    );
                } else {
                    pktSingle = vmSingle.step_frame_empty!(render);
                }
            }
            assert.strictEqual(vmBatch.frame_index(), 120);
            assert.strictEqual(
                vmBatch.logical_state_hash_u64!(),
                vmSingle.logical_state_hash_u64!(),
                "step_frames_batch logical hash diverged from frame-by-frame stepping",
            );
            assert.deepStrictEqual(
                pktBatch,
                pktSingle,
                "step_frames_batch final frame packet diverged from frame-by-frame stepping",
            );
        } finally {
            vmBatch.free();
            vmSingle.free();
        }

        // 2. Full controller all-feature latency & parity checks
        const ctrl = new DeterministicController();
        const truth = new DeterministicController();
        try {
            ctrl.configureDeterminism(cfg);
            ctrl.enableRollbackBuffer(90, 1);
            await ctrl.loadSwf(swfBytes);

            // Advance 180 frames with scheduled inputs & checkpoints at 60, 120, 180
            const frameLogHashes = new Map<number, string>();
            for (let f = 0; f < 180; f++) {
                ctrl.stepFrame(scheduledInputs.get(f) ?? [], {
                    render: f === 179,
                    playAudio: false,
                });
                const cur = ctrl.getFrameIndex();
                if (cur === 45 || cur === 135 || cur === 175 || cur === 180) {
                    frameLogHashes.set(cur, ctrl.getLogicalStateHash());
                }
            }
            assert.strictEqual(ctrl.getFrameIndex(), 180);

            // 2a. Fast Replay Export (compression: "none") while auto-checkpoints [60, 120, 180] are active
            const tExp = performance.now();
            const fastReplay = await ctrl.exportReplay({ compression: "none" });
            const exportReplayMs = performance.now() - tExp;
            const repInfo = await inspectReplay(fastReplay);
            assert.strictEqual(repInfo.header.total_frames, 180);
            assert.ok(
                repInfo.header.checkpoint_count >= 2,
                `Expected >= 2 checkpoints, got ${repInfo.header.checkpoint_count}`,
            );
            assert.ok(
                exportReplayMs < 45,
                `exportReplay({ compression: "none" }) too slow: ${exportReplayMs.toFixed(2)}ms (budget < 45ms)`,
            );

            // 2b. Instant Quick Save (compression: "none", skipGc: true, preserveLiveState: true)
            // Warm up 1 save + load before measuring
            const warmBlob = await ctrl.saveStateDelta({
                compression: "none",
                skipGc: true,
                preserveLiveState: true,
            });
            await ctrl.loadStateDelta(warmBlob);

            const preSaveRawHash = ctrl.getStateHash();
            const preSaveLogicalHash = ctrl.getLogicalStateHash();
            const quickSaveTimes: number[] = [];
            let quickBlob!: Uint8Array;
            for (let i = 0; i < 3; i++) {
                const t0 = performance.now();
                quickBlob = await ctrl.saveStateDelta({
                    compression: "none",
                    skipGc: true,
                    preserveLiveState: true,
                });
                quickSaveTimes.push(performance.now() - t0);
                assert.strictEqual(
                    ctrl.getStateHash(),
                    preSaveRawHash,
                    "Quick save with preserveLiveState:true must remain 100% observation-pure",
                );
            }
            const quickSaveMedMs = median(quickSaveTimes);
            assert.ok(
                quickSaveMedMs < 40,
                `Quick save too slow: median ${quickSaveMedMs.toFixed(2)}ms (budget < 40ms)`,
            );

            // Verify Rust interoperability on stored-gzip RFSS envelope
            const inspectedQuick = await inspectSaveState(quickBlob);
            assert.strictEqual(inspectedQuick.header.frame_index, 180);
            if (typeof rawBinding.decode_save_state_header === "function") {
                const rustHeaderJson =
                    rawBinding.decode_save_state_header(quickBlob);
                const rustHeader = JSON.parse(rustHeaderJson) as {
                    frame_index: number;
                };
                assert.strictEqual(rustHeader.frame_index, 180);
            }
            if (
                typeof rawBinding.extract_save_state_page_delta === "function"
            ) {
                const rustDelta =
                    rawBinding.extract_save_state_page_delta(quickBlob);
                assert.ok(rustDelta.byteLength >= 8);
            }

            // 2b. Fast Load (stored-gzip RFSS)
            const fastLoadTimes: number[] = [];
            for (let i = 0; i < 3; i++) {
                ctrl.stepFrame([], { render: false, playAudio: false });
                const t0 = performance.now();
                const res = await ctrl.loadStateDelta(quickBlob);
                fastLoadTimes.push(performance.now() - t0);
                assert.strictEqual(res.mode, "fast-delta");
                assert.strictEqual(ctrl.getFrameIndex(), 180);
                assert.strictEqual(
                    ctrl.getLogicalStateHash(),
                    preSaveLogicalHash,
                );
                assert.strictEqual(
                    ctrl.getStateHash(),
                    inspectedQuick.header.state_hash,
                );
            }
            const fastLoadMedMs = median(fastLoadTimes);
            assert.ok(
                fastLoadMedMs < 40,
                `Fast loadStateDelta too slow: median ${fastLoadMedMs.toFixed(2)}ms (budget < 40ms)`,
            );

            // 2c. Portable compressed save ("gzip") is smaller and round-trips cleanly
            const gzipBlob = await ctrl.saveStateDelta({
                compression: "gzip",
                preserveLiveState: true,
            });
            assert.ok(
                gzipBlob.byteLength < quickBlob.byteLength,
                `Expected gzip save (${gzipBlob.byteLength}B) to be smaller than stored quick save (${quickBlob.byteLength}B)`,
            );
            const gzRes = await ctrl.loadStateDelta(gzipBlob);
            assert.strictEqual(gzRes.mode, "fast-delta");
            assert.strictEqual(ctrl.getLogicalStateHash(), preSaveLogicalHash);

            // 2d. Instant LoadReplay (T0 reuse) + Checkpoint Seek + Forward Scrub + Backward Seek
            const tLoadRep = performance.now();
            await ctrl.loadReplay(fastReplay);
            const loadReplayMs = performance.now() - tLoadRep;
            assert.strictEqual(ctrl.getFrameIndex(), 0);
            assert.ok(
                loadReplayMs < 40,
                `loadReplay (T0 reuse) too slow: ${loadReplayMs.toFixed(2)}ms (budget < 40ms)`,
            );

            // Checkpoint seek (120 -> 135)
            const tSeekCp = performance.now();
            await ctrl.seekReplay(135);
            const seekCpMs = performance.now() - tSeekCp;
            assert.strictEqual(ctrl.getFrameIndex(), 135);
            assert.strictEqual(
                ctrl.getReplayState().lastSeekUsedCheckpoint,
                true,
            );
            assert.strictEqual(
                ctrl.getLogicalStateHash(),
                frameLogHashes.get(135),
            );
            assert.ok(
                seekCpMs < 60,
                `Checkpoint seekReplay(135) too slow: ${seekCpMs.toFixed(2)}ms (budget < 60ms)`,
            );

            // Forward in-place scrub (135 -> 175, zero reboot!)
            const tSeekFwd = performance.now();
            await ctrl.seekReplay(175);
            const seekFwdMs = performance.now() - tSeekFwd;
            assert.strictEqual(ctrl.getFrameIndex(), 175);
            assert.strictEqual(
                ctrl.getLogicalStateHash(),
                frameLogHashes.get(175),
            );
            assert.ok(
                seekFwdMs < 55,
                `Forward seekReplay(175) too slow: ${seekFwdMs.toFixed(2)}ms (budget < 55ms)`,
            );

            // Same-frame seek no-op
            const tSeekSame = performance.now();
            await ctrl.seekReplay(175);
            const seekSameMs = performance.now() - tSeekSame;
            assert.ok(
                seekSameMs < 10,
                `Same-frame seekReplay(175) too slow: ${seekSameMs.toFixed(2)}ms (budget < 10ms)`,
            );

            // Backward seek below first checkpoint (T0 reuse + batch step 0..45)
            const tSeekBack = performance.now();
            await ctrl.seekReplay(45);
            const seekBackMs = performance.now() - tSeekBack;
            assert.strictEqual(ctrl.getFrameIndex(), 45);
            assert.strictEqual(
                ctrl.getLogicalStateHash(),
                frameLogHashes.get(45),
            );
            assert.ok(
                seekBackMs < 75,
                `Backward seekReplay(45) too slow: ${seekBackMs.toFixed(2)}ms (budget < 75ms)`,
            );

            // 2e. Take over replay, verify rewindFrames, rollbackAndResimulate, hashing, exportSols
            ctrl.takeOverReplay();
            for (let f = 45; f < 95; f++) {
                ctrl.stepFrame(scheduledInputs.get(f) ?? [], {
                    render: false,
                    playAudio: false,
                });
            }
            const tRewind = performance.now();
            const rewound = await ctrl.rewindFrames(15);
            const rewindMs = performance.now() - tRewind;
            assert.strictEqual(rewound, 80);
            assert.ok(
                rewindMs < 40,
                `rewindFrames(15) too slow: ${rewindMs.toFixed(2)}ms (budget < 40ms)`,
            );

            for (let f = 80; f < 95; f++) {
                ctrl.stepFrame(scheduledInputs.get(f) ?? [], {
                    render: false,
                    playAudio: false,
                });
            }
            const lateEvs: ReplayInputEvent[] = [
                { kind: "mouse_move", x: 300, y: 180 },
                { kind: "mouse_down", x: 300, y: 180, button: 0 },
            ];
            const tRb = performance.now();
            await ctrl.rollbackAndResimulate(80, { 80: lateEvs });
            const rbMs = performance.now() - tRb;
            assert.strictEqual(ctrl.getFrameIndex(), 95);
            assert.ok(
                rbMs < 65,
                `rollbackAndResimulate(15f) too slow: ${rbMs.toFixed(2)}ms (budget < 65ms)`,
            );

            // Verify rollback ground-truth parity
            truth.configureDeterminism({ ...cfg, checkpointIntervalFrames: 0 });
            await truth.loadSwf(swfBytes);
            for (let f = 0; f < 95; f++) {
                const evs = f === 80 ? lateEvs : (scheduledInputs.get(f) ?? []);
                truth.stepFrame(evs, { render: f === 94, playAudio: false });
            }
            assert.strictEqual(
                ctrl.getLogicalStateHash(),
                truth.getLogicalStateHash(),
                "Batch rollbackAndResimulate diverged from clean ground-truth run",
            );

            // 2f. High-throughput 300-frame headless stepping (batch path)
            const headless = new DeterministicController();
            try {
                headless.configureDeterminism({
                    ...cfg,
                    checkpointIntervalFrames: 0,
                });
                await headless.loadSwf(swfBytes);
                const t300 = performance.now();
                const endFrame = headless.stepFrames(300, {
                    renderLastOnly: true,
                });
                const step300Ms = performance.now() - t300;
                assert.strictEqual(endFrame, 300);
                assert.ok(
                    step300Ms < 280,
                    `300-frame headless stepFrames too slow: ${step300Ms.toFixed(2)}ms (budget < 280ms)`,
                );

                // Hashing & SOL export latency gates
                const hashTimes: number[] = [];
                for (let i = 0; i < 5; i++) {
                    const th = performance.now();
                    headless.getStateHash();
                    hashTimes.push(performance.now() - th);
                }
                const hashMedMs = median(hashTimes);
                assert.ok(
                    hashMedMs < 20,
                    `getStateHash() too slow: median ${hashMedMs.toFixed(2)}ms (budget < 20ms)`,
                );

                const tLog = performance.now();
                for (let i = 0; i < 20; i++) {
                    headless.getLogicalStateHash();
                }
                const logAvgMs = (performance.now() - tLog) / 20;
                assert.ok(
                    logAvgMs < 1,
                    `getLogicalStateHash() too slow: avg ${logAvgMs.toFixed(3)}ms (budget < 1ms)`,
                );

                const tSol = performance.now();
                headless.exportSols();
                const solMs = performance.now() - tSol;
                assert.ok(
                    solMs < 10,
                    `exportSols() too slow: ${solMs.toFixed(2)}ms (budget < 10ms)`,
                );
            } finally {
                headless.destroy();
            }
        } finally {
            ctrl.destroy();
            truth.destroy();
        }
    });

    it("startLiveLoop early_frame_tolerance eliminates 0/2 judder at 60 FPS and 3-rAF stalls at 31 FPS under VSync jitter", async function () {
        if (!fs.existsSync(detVmJsPath) || !fs.existsSync(detVmWasmPath)) {
            this.skip();
        }
        const swfPath = path.join(
            repoRoot,
            "tests/tests/swfs/avm1/array_sort_random/test.swf",
        );
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));

        const g = globalThis as unknown as {
            requestAnimationFrame?: (cb: (t: number) => void) => number;
            cancelAnimationFrame?: (id: number) => void;
        };
        const origRaf = g.requestAnimationFrame;
        const origCancel = g.cancelAnimationFrame;

        const runPacingTrial = async (
            fixedFps: number,
            dts: number[],
        ): Promise<number[]> => {
            let nextRafId = 1;
            const pending = new Map<number, (t: number) => void>();
            g.requestAnimationFrame = (cb) => {
                const id = nextRafId++;
                pending.set(id, cb);
                return id;
            };
            g.cancelAnimationFrame = (id) => {
                pending.delete(id);
            };
            const ctrl = new DeterministicController();
            try {
                ctrl.configureDeterminism({
                    seed: 0x123456n,
                    startEpochMs: 1_715_000_000_000,
                    fixedFps,
                    wasmLoader: makeWasmLoader(),
                });
                await ctrl.loadSwf(swfBytes);
                ctrl.startLiveLoop();
                let now = performance.now();
                const stepsPerTick: number[] = [];
                for (const dt of dts) {
                    now += dt;
                    const before = ctrl.frameIndex;
                    const entries = Array.from(pending.entries());
                    pending.clear();
                    for (const [, cb] of entries) {
                        cb(now);
                    }
                    stepsPerTick.push(ctrl.frameIndex - before);
                }
                ctrl.stopLiveLoop();
                return stepsPerTick;
            } finally {
                ctrl.destroy();
            }
        };

        try {
            // 1. 60 FPS on jittery 60 Hz display (16.2ms..17.1ms): MUST achieve 100%
            //    1-step-per-rAF cadence (zero 0-step / 2-step alternating judder!).
            const jitter60: number[] = [];
            for (let i = 0; i < 120; i++) {
                // Consecutive slightly-short 16.25ms ticks followed by slightly-long 17.08ms ticks
                const delta = i % 4 < 2 ? 16.25 : 17.083;
                jitter60.push(delta);
            }
            const steps60 = await runPacingTrial(60, jitter60);
            const steady60 = steps60.slice(2);
            const doubleSteps60 = steady60.filter((s) => s >= 2).length;
            const zeroSteps60 = steady60.filter((s) => s === 0).length;
            assert.strictEqual(
                doubleSteps60,
                0,
                `60 FPS jitter test produced ${doubleSteps60} double-step judder ticks: ${steady60.slice(0, 30).join(",")}`,
            );
            assert.strictEqual(
                zeroSteps60,
                0,
                `60 FPS jitter test produced ${zeroSteps60} dropped-step ticks: ${steady60.slice(0, 30).join(",")}`,
            );

            // 2. 31 FPS (Orbox 2 native rate) on jittery 60 Hz display:
            //    Must never stall for 3 consecutive rAFs (zero 3-zero runs -> zero 50ms stalls!)
            //    and must advance ~31 game frames per 60 rAFs.
            const jitter31: number[] = [];
            for (let i = 0; i < 120; i++) {
                jitter31.push(i % 3 === 0 ? 16.1 : i % 3 === 1 ? 16.3 : 17.6);
            }
            const steps31 = await runPacingTrial(31, jitter31);
            let zeroRun = 0;
            let maxZeroRun = 0;
            let total31 = 0;
            for (const s of steps31.slice(2)) {
                total31 += s;
                if (s === 0) {
                    zeroRun++;
                    if (zeroRun > maxZeroRun) maxZeroRun = zeroRun;
                } else {
                    zeroRun = 0;
                }
            }
            assert.ok(
                maxZeroRun <= 1,
                `31 FPS jitter test stalled for ${maxZeroRun + 1} rAFs (expected <= 2 rAFs between game frames): ${steps31.slice(0, 40).join(",")}`,
            );
            assert.ok(
                total31 >= 59 && total31 <= 63,
                `31 FPS over ~2.0s advanced ${total31} frames (expected 59..63)`,
            );

            // Sustained 66.7ms rAFs (15 Hz GPU-bound / SwiftShader) at 60 FPS must clamp
            // adaptive maxSteps to 1 frame/rAF instead of spiraling into 4-5 catch-up steps/rAF.
            const slowDeltas = Array.from({ length: 30 }, () => 66.7);
            const stepsSlow60 = await runPacingTrial(60, slowDeltas);
            const steadySlow = stepsSlow60.slice(5);
            assert.ok(
                steadySlow.every((s) => s === 1),
                `60 FPS under sustained 66.7ms rAFs must clamp to 1 step/rAF (no catch-up spiral), got: ${steadySlow.join(",")}`,
            );
        } finally {
            if (origRaf) g.requestAnimationFrame = origRaf;
            else delete g.requestAnimationFrame;
            if (origCancel) g.cancelAnimationFrame = origCancel;
            else delete g.cancelAnimationFrame;
        }
    });

    it("decodeFramePacketMetaAndPcm matches decodeFramePacket bit-for-bit and skips allocations on GPU/silent frames", async function () {
        if (!fs.existsSync(detVmJsPath) || !fs.existsSync(detVmWasmPath)) {
            this.skip();
        }
        const swfPath = path.join(
            repoRoot,
            "tests/tests/swfs/avm1/array_sort_random/test.swf",
        );
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));
        const ctrl = new DeterministicController();
        try {
            ctrl.configureDeterminism({
                seed: 0x778899n,
                startEpochMs: 1_715_000_000_000,
                fixedFps: 30,
                wasmLoader: makeWasmLoader(),
            });
            await ctrl.loadSwf(swfBytes);
            // Frame 1 contains initial dirty shapes/bitmaps; Frame 2 is steady-state
            const pkt1 = ctrl.stepFrame([], { render: true, playAudio: false });
            const pkt2 = ctrl.stepFrame([], { render: true, playAudio: false });
            assert.ok(pkt1 && pkt1.byteLength > 36);
            assert.ok(pkt2 && pkt2.byteLength > 36);

            for (const pkt of [pkt1, pkt2]) {
                const full = decodeFramePacket(pkt);
                const metaNoPcm = decodeFramePacketMetaAndPcm(pkt, false);
                const metaPcm = decodeFramePacketMetaAndPcm(pkt, true);
                assert.strictEqual(metaNoPcm.width, full.width);
                assert.strictEqual(metaNoPcm.height, full.height);
                assert.deepStrictEqual(metaNoPcm.clear, full.clear);
                assert.strictEqual(metaNoPcm.frameIndex, full.frameIndex);
                assert.strictEqual(metaNoPcm.renderDigest, full.renderDigest);
                assert.strictEqual(metaNoPcm.audioDigest, full.audioDigest);
                assert.strictEqual(metaNoPcm.pcmInterleaved.length, 0);

                assert.strictEqual(metaPcm.frameIndex, full.frameIndex);
                assert.strictEqual(metaPcm.renderDigest, full.renderDigest);
                assert.strictEqual(metaPcm.audioDigest, full.audioDigest);
                const hasNonZero = full.pcmInterleaved.some((v) => v !== 0);
                if (!hasNonZero) {
                    assert.strictEqual(
                        metaPcm.pcmInterleaved.length,
                        0,
                        "Silent frame should return empty zero-alloc PCM slice",
                    );
                } else {
                    assert.strictEqual(
                        metaPcm.pcmInterleaved.length,
                        full.pcmInterleaved.length,
                    );
                    for (let i = 0; i < full.pcmInterleaved.length; i++) {
                        assert.strictEqual(
                            metaPcm.pcmInterleaved[i],
                            full.pcmInterleaved[i],
                        );
                    }
                }
            }

            // Benchmark GPU fast path: 2000 meta parses must take < 25ms
            const t0 = performance.now();
            for (let i = 0; i < 2000; i++) {
                decodeFramePacketMetaAndPcm(pkt2, true);
            }
            const elapsedMs = performance.now() - t0;
            assert.ok(
                elapsedMs < 25,
                `decodeFramePacketMetaAndPcm x2000 took ${elapsedMs.toFixed(2)}ms (budget < 25ms)`,
            );

            // Verify GPU presenter fast path delegates cleanly via CanvasAudioBridge
            let gpuPresentCalls = 0;
            const activeSnaps = new Set<number>();
            let nextSnapId = 1;
            const mockGpu: WgpuPresenterLike = {
                renderer_name: () => "wgpu-webgl",
                clear_resources: () => activeSnaps.clear(),
                snapshot_resources: () => {
                    const id = nextSnapId++;
                    activeSnaps.add(id);
                    return id;
                },
                restore_resources: (id) => activeSnaps.has(id),
                release_snapshot: (id) => {
                    activeSnaps.delete(id);
                },
                present_packet: () => {
                    gpuPresentCalls++;
                },
            };
            const bridge = new CanvasAudioBridge();
            const makeStubCanvas = (): HTMLCanvasElement =>
    ({
        width: 550,
        height: 400,
        style: {},
        addEventListener: () => {},
        removeEventListener: () => {},
        getBoundingClientRect: () => ({ left: 0, top: 0, width: 550, height: 400 }),
        focus: () => {},
    }) as unknown as HTMLCanvasElement;
            bridge.attachCanvas(makeStubCanvas(), () => {}, null, mockGpu);
            bridge.presentPacket(pkt1, { drawCanvas: true, playAudio: false });
            bridge.presentPacket(pkt2, { drawCanvas: true, playAudio: false });
            assert.strictEqual(gpuPresentCalls, 2);
            const snap = bridge.snapshotResources();
            assert.strictEqual(activeSnaps.size, 1);
            bridge.releaseResourceSnapshot(snap);
            assert.strictEqual(activeSnaps.size, 0);
            bridge.destroy();
        } finally {
            ctrl.destroy();
        }
    });

    it("rollback ring releases evicted, pruned, and cleared GPU resource snapshots (zero snapshot leak)", async function () {
        if (!fs.existsSync(detVmJsPath) || !fs.existsSync(detVmWasmPath)) {
            this.skip();
        }
        const swfPath = path.join(
            repoRoot,
            "tests/tests/swfs/avm1/array_sort_random/test.swf",
        );
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));
        const activeSnaps = new Set<number>();
        let nextSnapId = 1;
        let releaseCalls = 0;
        const mockGpu: WgpuPresenterLike = {
            renderer_name: () => "wgpu-webgl",
            clear_resources: () => activeSnaps.clear(),
            snapshot_resources: () => {
                const id = nextSnapId++;
                activeSnaps.add(id);
                return id;
            },
            restore_resources: (id) => activeSnaps.has(id),
            release_snapshot: (id) => {
                releaseCalls++;
                activeSnaps.delete(id);
            },
            present_packet: () => {},
        };

        const ctrl = new DeterministicController();
        try {
            const makeStubCanvas = (): HTMLCanvasElement =>
    ({
        width: 550,
        height: 400,
        style: {},
        addEventListener: () => {},
        removeEventListener: () => {},
        getBoundingClientRect: () => ({ left: 0, top: 0, width: 550, height: 400 }),
        focus: () => {},
    }) as unknown as HTMLCanvasElement;
            ctrl.attachCanvas(makeStubCanvas(), null, mockGpu);
            ctrl.configureDeterminism({
                seed: 0x334455n,
                startEpochMs: 1_715_000_000_000,
                fixedFps: 30,
                wasmLoader: makeWasmLoader(),
            });
            await ctrl.loadSwf(swfBytes);
            ctrl.enableRollbackBuffer(5, 1);
            for (let f = 0; f < 25; f++) {
                ctrl.stepFrame([], { render: true, playAudio: false });
            }
            // Ring holds 5 slots + T0 baseline snapshot = at most 6 live GPU snapshots
            assert.ok(
                activeSnaps.size <= 6,
                `GPU snapshot leak: ${activeSnaps.size} snapshots live for ring capacity 5`,
            );
            assert.ok(
                releaseCalls >= 19,
                `Expected >= 19 release_snapshot calls during eviction, got ${releaseCalls}`,
            );
            // Rollback & prune must also release pruned slots
            await ctrl.rewindFrames(3);
            assert.ok(
                activeSnaps.size <= 6,
                `GPU snapshot leak after rewind: ${activeSnaps.size} live`,
            );
            // Disabling rollback buffer must release all ring snapshots (leaving only T0)
            ctrl.enableRollbackBuffer(0, 1);
            assert.ok(
                activeSnaps.size <= 1,
                `Expected <= 1 live GPU snapshot after disabling rollback ring, got ${activeSnaps.size}`,
            );
        } finally {
            ctrl.destroy();
        }
    });

    it("worker mode skips full-heap hashing on stepLiveTick and preserves accumulator across in-flight ticks", async function () {
        if (!fs.existsSync(detVmJsPath) || !fs.existsSync(detVmWasmPath)) {
            this.skip();
        }
        const swfPath = path.join(
            repoRoot,
            "tests/tests/swfs/avm1/array_sort_random/test.swf",
        );
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));

        const createPair = (): {
            mainPort: WorkerPortLike;
            workerPort: WorkerPortLike;
        } => {
            const mainListeners = new Set<
                (ev: MessageEvent | ErrorEvent) => void
            >();
            const workerListeners = new Set<
                (ev: MessageEvent | ErrorEvent) => void
            >();
            const mainPort: WorkerPortLike = {
                postMessage(msg: unknown) {
                    queueMicrotask(() => {
                        for (const fn of workerListeners) {
                            fn({ data: msg } as MessageEvent);
                        }
                    });
                },
                addEventListener(type, fn) {
                    if (type === "message") mainListeners.add(fn);
                },
                removeEventListener(type, fn) {
                    if (type === "message") mainListeners.delete(fn);
                },
                terminate() {
                    mainListeners.clear();
                    workerListeners.clear();
                },
            };
            const workerPort: WorkerPortLike = {
                postMessage(msg: unknown) {
                    queueMicrotask(() => {
                        for (const fn of mainListeners) {
                            fn({ data: msg } as MessageEvent);
                        }
                    });
                },
                addEventListener(type, fn) {
                    if (type === "message") workerListeners.add(fn);
                },
                removeEventListener(type, fn) {
                    if (type === "message") workerListeners.delete(fn);
                },
            };
            return { mainPort, workerPort };
        };

        const g = globalThis as unknown as {
            requestAnimationFrame?: (cb: (t: number) => void) => number;
            cancelAnimationFrame?: (id: number) => void;
        };
        const origRaf = g.requestAnimationFrame;
        const origCancel = g.cancelAnimationFrame;

        const { mainPort, workerPort } = createPair();
        const detachHost = attachDeterministicWorkerHost(workerPort, {
            wasmLoader: makeWasmLoader(),
        });
        const client = new DeterministicWorkerClient({
            workerFactory: () => mainPort,
        });
        try {
            let nextRafId = 1;
            const pending = new Map<number, (t: number) => void>();
            g.requestAnimationFrame = (cb) => {
                const id = nextRafId++;
                pending.set(id, cb);
                return id;
            };
            g.cancelAnimationFrame = (id) => {
                pending.delete(id);
            };

            client.configureDeterminism({
                seed: 0x998877n,
                startEpochMs: 1_715_000_000_000,
                fixedFps: 31,
            });
            await client.loadSwf(swfBytes);
            const t0Hash = client.getStateHash();
            const t0Logical = client.getLogicalStateHash();
            client.startLiveLoop();

            // Drive 30 rAF ticks at ~16.67ms each (~500ms -> ~15 game frames at 31 FPS),
            // including back-to-back ticks while the previous worker tick is still in flight.
            let now = performance.now();
            for (let i = 0; i < 30; i++) {
                now += i % 2 === 0 ? 16.2 : 17.1;
                const entries = Array.from(pending.entries());
                pending.clear();
                for (const [, cb] of entries) {
                    cb(now);
                }
                if (i % 3 !== 1) {
                    await new Promise((r) => setTimeout(r, 2));
                }
            }
            await new Promise((r) => setTimeout(r, 15));
            // During live ticks, logical hash & frameIndex advance while expensive
            // RAM stateHash stays untouched (no full-heap scan per live frame!)
            assert.ok(
                client.frameIndex >= 13 && client.frameIndex <= 17,
                `Worker 31 FPS live loop advanced ${client.frameIndex} frames over ~500ms (expected 13..17; accumulator preserved across in-flight overlap)`,
            );
            assert.notStrictEqual(client.getLogicalStateHash(), t0Logical);
            assert.strictEqual(
                client.getStateHash(),
                t0Hash,
                "stepLiveTick must skip full-heap hashDirtyPages during live playback",
            );

            // Pausing triggers syncSnapshot -> refreshes exact RAM stateHash
            client.stopLiveLoop();
            await new Promise((r) => setTimeout(r, 20));
            assert.notStrictEqual(
                client.getStateHash(),
                t0Hash,
                "stopLiveLoop() must refresh exact RAM stateHash via syncSnapshot",
            );
        } finally {
            client.destroy();
            detachHost();
            if (origRaf) g.requestAnimationFrame = origRaf;
            else delete g.requestAnimationFrame;
            if (origCancel) g.cancelAnimationFrame = origCancel;
            else delete g.cancelAnimationFrame;
        }
    });

    it("worker stepLiveTick sends O(1) recordedEventsDelta (not full history) and checkpoint avoids duplicate RAM scan", async function () {
        if (!fs.existsSync(detVmJsPath) || !fs.existsSync(detVmWasmPath)) {
            this.skip();
        }
        const swfPath = path.join(
            repoRoot,
            "tests/tests/swfs/avm1/array_sort_random/test.swf",
        );
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));

        const mainListeners = new Set<(ev: MessageEvent | ErrorEvent) => void>();
        const workerListeners = new Set<(ev: MessageEvent | ErrorEvent) => void>();
        const workerToMainMsgs: Array<{ type?: string; name?: string; snapshot?: Record<string, unknown> }> = [];
        const mainPort: WorkerPortLike = {
            postMessage(msg: unknown) {
                queueMicrotask(() => {
                    for (const fn of workerListeners) {
                        fn({ data: msg } as MessageEvent);
                    }
                });
            },
            addEventListener(type, fn) {
                if (type === "message") mainListeners.add(fn);
            },
            removeEventListener(type, fn) {
                if (type === "message") mainListeners.delete(fn);
            },
            terminate() {
                mainListeners.clear();
                workerListeners.clear();
            },
        };
        const workerPort: WorkerPortLike = {
            postMessage(msg: unknown) {
                workerToMainMsgs.push(msg as { type?: string; name?: string; snapshot?: Record<string, unknown> });
                queueMicrotask(() => {
                    for (const fn of mainListeners) {
                        fn({ data: msg } as MessageEvent);
                    }
                });
            },
            addEventListener(type, fn) {
                if (type === "message") workerListeners.add(fn);
            },
            removeEventListener(type, fn) {
                if (type === "message") workerListeners.delete(fn);
            },
        };

        const detachHost = attachDeterministicWorkerHost(workerPort, {
            wasmLoader: makeWasmLoader(),
        });
        const client = new DeterministicWorkerClient({
            workerFactory: () => mainPort,
        });
        const g = globalThis as unknown as {
            requestAnimationFrame?: (cb: (t: number) => void) => number;
            cancelAnimationFrame?: (id: number) => void;
        };
        const origRaf = g.requestAnimationFrame;
        const origCancel = g.cancelAnimationFrame;
        let nextRafId = 1;
        const pending = new Map<number, (t: number) => void>();
        g.requestAnimationFrame = (cb) => {
            const id = nextRafId++;
            pending.set(id, cb);
            return id;
        };
        g.cancelAnimationFrame = (id) => {
            pending.delete(id);
        };
        try {
            client.configureDeterminism({
                seed: 0xD317n,
                startEpochMs: 1700000000000,
                fixedFps: 30,
                checkpointIntervalFrames: 10,
                maxRecordedCheckpoints: 4,
            });
            await client.loadSwf(swfBytes);
            workerToMainMsgs.length = 0;

            let checkpointEvents = 0;
            let lastCheckpointHash = "";
            client.on("checkpoint", (p) => {
                checkpointEvents++;
                lastCheckpointHash = p.stateHash;
            });

            const canvasListeners = new Map<string, (ev: unknown) => void>();
            const stubCanvas = {
                width: 550,
                height: 400,
                style: { objectFit: "contain", cursor: "" },
                getBoundingClientRect: () => ({ width: 550, height: 400, left: 0, top: 0 }),
                addEventListener: (ev: string, fn: (e: unknown) => void) => {
                    canvasListeners.set(ev, fn);
                },
                removeEventListener: () => {},
                getContext: () => null,
            } as unknown as HTMLCanvasElement;
            let liveDrawTrueCount = 0;
            let liveDrawFalseCount = 0;
            let nextGpuSnap = 1;
            const liveGpuSnaps = new Set<number>();
            const spyGpu: WgpuPresenterLike = {
                renderer_name: () => "spy-wgpu",
                clear_resources() {
                    liveGpuSnaps.clear();
                },
                snapshot_resources() {
                    const id = nextGpuSnap++;
                    liveGpuSnaps.add(id);
                    return id;
                },
                pin_snapshot(id: number) {
                    return liveGpuSnaps.has(id);
                },
                restore_resources(id: number) {
                    return liveGpuSnaps.has(id);
                },
                release_snapshot(id: number) {
                    liveGpuSnaps.delete(id);
                },
                present_packet(
                    _pkt: Uint8Array,
                    _w: number,
                    _h: number,
                    drawCanvas: boolean,
                ) {
                    if (drawCanvas) liveDrawTrueCount++;
                    else liveDrawFalseCount++;
                },
                re_present_last_frame: () => true,
                free() {},
            };
            client.attachCanvas(stubCanvas, null, spyGpu);
            client.enableRollbackBuffer(60, 5);
            client.startLiveLoop();
            let now = 1000;
            for (let i = 0; i < 60; i++) {
                canvasListeners.get("pointermove")?.({
                    clientX: 10 + i,
                    clientY: 20 + i,
                    pointerType: "mouse",
                    buttons: 0,
                });
                now += 34;
                const entries = Array.from(pending.entries());
                pending.clear();
                for (const [, cb] of entries) {
                    cb(now);
                }
                await new Promise((r) => setTimeout(r, 2));
            }
            const drawnBeforePause = liveDrawTrueCount;
            const skippedBeforePause = liveDrawFalseCount;
            client.stopLiveLoop();
            await new Promise((r) => setTimeout(r, 15));

            // Verify every live-tick reply used O(1) recordedEventsDelta rather than cloning the full array
            const replyWithDelta = workerToMainMsgs.filter(
                (m) =>
                    m.type === "reply" &&
                    m.snapshot &&
                    Array.isArray(m.snapshot["recordedEventsDelta"]),
            );
            const replyWithFullArrayDuringLive = workerToMainMsgs.filter(
                (m) =>
                    m.type === "reply" &&
                    m.snapshot &&
                    Array.isArray(m.snapshot["recordedEvents"]) &&
                    (m.snapshot["recordedEvents"] as unknown[]).length > 10 &&
                    (m.snapshot["frameIndex"] as number) < client.frameIndex,
            );
            assert.ok(
                replyWithDelta.length >= 20,
                `Expected >=20 live replies with O(1) recordedEventsDelta, got ${replyWithDelta.length}`,
            );
            assert.strictEqual(
                replyWithFullArrayDuringLive.length,
                0,
                "Live stepLiveTick replies must NOT structured-clone the full recordedEvents array",
            );
            for (const m of replyWithDelta) {
                const delta = m.snapshot!["recordedEventsDelta"] as unknown[];
                assert.ok(
                    delta.length <= 4,
                    `recordedEventsDelta should stay O(1) per tick, got ${delta.length}`,
                );
            }
            assert.ok(
                client.getRecordedEvents().length >= 20,
                `Main-thread mirrored recordedEvents must accumulate all deltas, got ${client.getRecordedEvents().length}`,
            );
            assert.ok(
                checkpointEvents >= 2,
                `Expected >=2 auto-checkpoints, got ${checkpointEvents}`,
            );
            assert.ok(lastCheckpointHash.length === 16);
            assert.ok(
                client.getMemoryStats().checkpointCount <= 4,
                `maxRecordedCheckpoints=4 must bound retained checkpoints, got ${client.getMemoryStats().checkpointCount}`,
            );
            assert.ok(
                drawnBeforePause >= 20,
                `Live worker rAF loop must present drawCanvas=true on rAF ticks (regression guard against syncVirtualKeyboard flushing drawCanvas=false), got drawnBeforePause=${drawnBeforePause}, skippedBeforePause=${skippedBeforePause}`,
            );
            assert.strictEqual(
                skippedBeforePause,
                0,
                `Single-step live worker ticks must never downgrade drawCanvas=true to drawCanvas=false, got ${skippedBeforePause}`,
            );
        } finally {
            client.destroy();
            detachHost();
            if (origRaf) g.requestAnimationFrame = origRaf;
            else delete g.requestAnimationFrame;
            if (origCancel) g.cancelAnimationFrame = origCancel;
            else delete g.cancelAnimationFrame;
        }
    });

    it("bounded checkpoint thinning preserves earliest & newest frames and audio-only catch-up uses step_frame_empty_with_flags", async function () {
        if (!fs.existsSync(detVmJsPath) || !fs.existsSync(detVmWasmPath)) {
            this.skip();
        }
        const swfPath = path.join(
            repoRoot,
            "tests/tests/swfs/avm1/array_sort_random/test.swf",
        );
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));
        const ctrl = new DeterministicController();
        try {
            ctrl.configureDeterminism({
                seed: 0xC43Cn,
                startEpochMs: 1700000000000,
                fixedFps: 30,
                checkpointIntervalFrames: 2,
                maxRecordedCheckpoints: 5,
                wasmLoader: makeWasmLoader(),
            });
            await ctrl.loadSwf(swfBytes);
            for (let i = 0; i < 20; i++) {
                ctrl.stepFrame([], { render: false, playAudio: false });
            }
            const stats = ctrl.getMemoryStats();
            assert.ok(
                stats.checkpointCount <= 5 && stats.checkpointCount >= 2,
                `Expected 2..5 thinned checkpoints, got ${stats.checkpointCount}`,
            );
            const replay = await ctrl.exportReplay({ compression: "none" });
            const info = await inspectReplay(replay);
            assert.ok(
                info.checkpointFrames.length <= 5 &&
                    info.checkpointFrames.length >= 2,
                `Exported replay must contain thinned checkpoints, got ${info.checkpointFrames.length}`,
            );
            assert.strictEqual(
                info.checkpointFrames[info.checkpointFrames.length - 1],
                20,
                "Newest checkpoint must be preserved during thinning",
            );

            // Audio-only catch-up step (`render: false, renderAudio: true`) emits an RFT1 isAudioOnly packet
            const audioOnlyPkt = ctrl.stepFrame([], {
                render: false,
                renderAudio: true,
                playAudio: true,
            });
            assert.ok(audioOnlyPkt && audioOnlyPkt.byteLength >= 80);
            const meta = decodeFramePacketMetaAndPcm(audioOnlyPkt, true);
            assert.strictEqual(meta.isAudioOnly, true);
            assert.strictEqual(typeof meta.stageQuality, "number");
            assert.strictEqual(typeof meta.mouseVisible, "boolean");
            assert.strictEqual(typeof meta.mouseCursor, "number");
        } finally {
            ctrl.destroy();
        }
    });

    it("CanvasAudioBridge supports RFT1 O(1) meta, cursor reflection, downscaling, GainNode mute, and re_present_last_frame", function () {
        // Build a synthetic RFD2 packet with an RFT1 trailer (stageQuality=0, mouseVisible=false, mouseCursor=2, audible PCM)
        const buildRft1Packet = (opts: {
            width: number;
            height: number;
            mouseVisible: boolean;
            mouseCursor: number;
            isAudioOnly: boolean;
            pcm: number[];
        }): Uint8Array => {
            const pcmByteLen = opts.pcm.length * 4;
            const total = 60 + pcmByteLen + 20;
            const buf = new Uint8Array(total);
            const dv = new DataView(buf.buffer);
            buf.set([0x52, 0x46, 0x44, 0x32], 0); // RFD2
            dv.setUint32(4, opts.width, true);
            dv.setUint32(8, opts.height, true);
            buf.set([0, 0, 0, 255], 12);
            dv.setUint32(16, 1, true);
            dv.setUint32(56, opts.pcm.length, true);
            for (let i = 0; i < opts.pcm.length; i++) {
                dv.setFloat32(60 + i * 4, opts.pcm[i]!, true);
            }
            const t = 60 + pcmByteLen;
            buf.set([0x52, 0x46, 0x54, 0x31], t); // RFT1
            dv.setUint32(t + 4, 60, true); // pcm_offset
            dv.setUint32(t + 8, opts.pcm.length, true);
            buf[t + 12] = 2; // High
            buf[t + 13] = opts.mouseVisible ? 1 : 0;
            buf[t + 14] = opts.mouseCursor;
            buf[t + 15] = opts.isAudioOnly ? 1 : 0;
            buf.set([0x31, 0x54, 0x46, 0x52], t + 16); // 1TFR
            return buf;
        };

        const pkt = buildRft1Packet({
            width: 800,
            height: 600,
            mouseVisible: false,
            mouseCursor: 2,
            isAudioOnly: false,
            pcm: [0.5, -0.5, 0.25, -0.25],
        });
        const meta = decodeFramePacketMetaAndPcm(pkt, true);
        assert.strictEqual(meta.stageQuality, 2);
        assert.strictEqual(meta.mouseVisible, false);
        assert.strictEqual(meta.mouseCursor, 2);
        assert.strictEqual(meta.isAudioOnly, false);
        assert.strictEqual(meta.pcmInterleaved.length, 4);
        assert.ok(Math.abs(meta.pcmInterleaved[0]! - 0.5) < 1e-6);

        let presentCalls = 0;
        let lastOutW = 0;
        let lastOutH = 0;
        let rePresentCalls = 0;
        const fakeGpu: WgpuPresenterLike = {
            renderer_name: () => "fake-wgpu",
            clear_resources: () => {},
            snapshot_resources: () => 1,
            restore_resources: () => true,
            present_packet: (_bytes, outW, outH) => {
                presentCalls++;
                lastOutW = outW;
                lastOutH = outH;
            },
            re_present_last_frame: (outW, outH) => {
                rePresentCalls++;
                lastOutW = outW;
                lastOutH = outH;
                return true;
            },
        };

        const styleObj: Record<string, string> = { objectFit: "contain", cursor: "" };
        const fakeCanvas = {
            width: 800,
            height: 600,
            style: styleObj,
            getBoundingClientRect: () => ({ width: 400, height: 300, left: 0, top: 0 }),
            addEventListener: () => {},
            removeEventListener: () => {},
            getContext: () => null,
        } as unknown as HTMLCanvasElement;

        // Mock GainNode + AudioContext to verify instant GainNode volume updates
        let gainValue = 1;
        let createdSourceNodes = 0;
        const g = globalThis as unknown as { AudioContext?: unknown };
        const origAudioCtx = g.AudioContext;
        class FakeAudioContext {
            state = "running";
            currentTime = 0;
            destination = {};
            createGain() {
                return {
                    gain: {
                        get value() {
                            return gainValue;
                        },
                        set value(v: number) {
                            gainValue = v;
                        },
                    },
                    connect() {},
                    disconnect() {},
                };
            }
            createBuffer(_ch: number, frames: number) {
                const c0 = new Float32Array(frames);
                const c1 = new Float32Array(frames);
                return { getChannelData: (idx: number) => (idx === 0 ? c0 : c1) };
            }
            createBufferSource() {
                createdSourceNodes++;
                return { buffer: null, connect() {}, start() {} };
            }
            resume() {
                return Promise.resolve();
            }
            close() {
                this.state = "closed";
                return Promise.resolve();
            }
        }
        g.AudioContext = FakeAudioContext;

        const bridge = new CanvasAudioBridge();
        try {
            bridge.attachCanvas(fakeCanvas, () => {}, null, fakeGpu);
            // Present frame -> downscales 800x600 stage into 400x300 CSS box (no scale<=1 clamp!)
            // and applies cursor="none" from mouseVisible=false
            bridge.presentPacket(pkt, { drawCanvas: true, playAudio: true });
            assert.strictEqual(presentCalls, 1);
            assert.strictEqual(lastOutW, 400);
            assert.strictEqual(lastOutH, 300);
            assert.strictEqual(styleObj["cursor"], "none");

            // Show cursor as Hand (1) -> "pointer"
            const pktHand = buildRft1Packet({
                width: 800,
                height: 600,
                mouseVisible: true,
                mouseCursor: 1,
                isAudioOnly: false,
                pcm: [],
            });
            bridge.presentPacket(pktHand, { drawCanvas: true, playAudio: false });
            assert.strictEqual(styleObj["cursor"], "pointer");

            // Audio-only packet must NOT call GPU present_packet!
            const pktAudioOnly = buildRft1Packet({
                width: 800,
                height: 600,
                mouseVisible: true,
                mouseCursor: 0,
                isAudioOnly: true,
                pcm: [0.3, -0.3, 0.3, -0.3],
            });
            bridge.presentPacket(pktAudioOnly, { drawCanvas: false, playAudio: true });
            assert.strictEqual(
                presentCalls,
                2,
                "Audio-only RFD2 packet must skip gpuPresenter.present_packet",
            );

            // rePresentLastPacket() must call re_present_last_frame without re-calling present_packet
            bridge.rePresentLastPacket();
            assert.strictEqual(rePresentCalls, 1);
            assert.strictEqual(presentCalls, 2);

            // Unlock audio via pointerdown or explicit volume change after unlock
            // Trigger unlock via private-free path: attach a minimal listener-capable canvas
            const listeners = new Map<string, (e: unknown) => void>();
            const unlockCanvas = {
                ...fakeCanvas,
                addEventListener: (ev: string, fn: (e: unknown) => void) => {
                    listeners.set(ev, fn);
                },
            } as unknown as HTMLCanvasElement;
            bridge.attachCanvas(unlockCanvas, () => {}, null, fakeGpu);
            listeners.get("pointerdown")?.({
                clientX: 10,
                clientY: 10,
                button: 0,
                pointerType: "mouse",
                preventDefault: () => {},
            });
            bridge.presentPacket(pktAudioOnly, { drawCanvas: false, playAudio: true });
            assert.ok(createdSourceNodes >= 1);
            bridge.setVolume(0);
            assert.strictEqual(
                gainValue,
                0,
                "setVolume(0) must update persistent GainNode immediately",
            );
            bridge.setVolume(0.5);
            assert.strictEqual(gainValue, 0.5);
        } finally {
            bridge.destroy();
            if (origAudioCtx !== undefined) g.AudioContext = origAudioCtx;
            else delete g.AudioContext;
        }
    });

    it("zero-copy dirty-page scanner matches byte-for-byte reference across aligned, unaligned, and grown buffers", () => {
        const PAGE = 4096;
        for (const offset of [0, 3]) {
            const rawBase = new Uint8Array(PAGE * 64 + 17);
            const rawCur = new Uint8Array(PAGE * 80 + 17);
            for (let i = 0; i < rawBase.length; i++) {
                rawBase[i] = (i * 37 + 11) & 0xff;
            }
            rawCur.set(rawBase, 0);
            const base = rawBase.subarray(offset, offset + PAGE * 64);
            const cur = rawCur.subarray(offset, offset + PAGE * 80);
            // Dirty specific pages: page 0 (last byte), page 7 (middle), page 63 (first byte), page 70 (grown region)
            cur[PAGE - 1] ^= 0x01;
            cur[7 * PAGE + 123] ^= 0x80;
            cur[63 * PAGE] ^= 0x55;
            cur[70 * PAGE + 4095] = 0x42;

            // Byte-for-byte reference matching Rust PageDeltaCodec::encode_raw semantics:
            // any page extending past base.length within 0..effLen is dirty.
            const refDirty = (effLen: number): number[] => {
                const total = Math.ceil(effLen / PAGE);
                const out: number[] = [];
                for (let p = 0; p < total; p++) {
                    const start = p * PAGE;
                    const end = Math.min(start + PAGE, effLen);
                    if (end > base.length) {
                        out.push(p);
                        continue;
                    }
                    for (let j = start; j < end; j++) {
                        if (cur[j] !== base[j]) {
                            out.push(p);
                            break;
                        }
                    }
                }
                return out;
            };

            const actualAll = findDirtyPageIndices(base, cur);
            assert.deepStrictEqual(actualAll, refDirty(cur.length));

            const delta = encodePageDeltaRaw(base, cur);
            // Trailing zero pages 71..79 are trimmed by effectiveMemoryLength
            assert.strictEqual(delta.targetLen, 71 * PAGE);
            const expectedTrimmed = refDirty(delta.targetLen);
            assert.strictEqual(delta.dirtyPages, expectedTrimmed.length);
            assert.strictEqual(countDirtyPages(base, cur), expectedTrimmed.length);
            assert.strictEqual(
                hashDirtyPages(base, cur),
                delta.stateHash,
            );
        }
    });

    it("Canvas2D fallback applyFiltersToStraightRgba executes BevelFilter and DisplacementMapFilter (never silently drops them)", () => {
        const w = 16;
        const h = 16;
        const src = new Uint8ClampedArray(w * h * 4);
        // Solid gray 8x8 square in the center (x=4..12, y=4..12)
        for (let y = 4; y < 12; y++) {
            for (let x = 4; x < 12; x++) {
                const off = (y * w + x) * 4;
                src[off] = 200;
                src[off + 1] = 200;
                src[off + 2] = 200;
                src[off + 3] = 255;
            }
        }

        // 1. BevelFilter (inner bevel with bright red highlight and blue shadow)
        const bevelOut = new Uint8ClampedArray(src);
        applyFiltersToStraightRgba(
            w,
            h,
            bevelOut,
            [
                {
                    kind: "bevel",
                    shadow_color: { r: 0, g: 0, b: 255, a: 255 },
                    highlight_color: { r: 255, g: 0, b: 0, a: 255 },
                    blur_x: 3,
                    blur_y: 3,
                    angle: 0.785398,
                    distance: 2,
                    strength: 2.0,
                    flags: 0x80 | 1, // INNER | 1 pass
                },
            ],
            1,
            1,
        );
        let bevelDiffPixels = 0;
        for (let i = 0; i < src.length; i += 4) {
            if (
                bevelOut[i] !== src[i] ||
                bevelOut[i + 1] !== src[i + 1] ||
                bevelOut[i + 2] !== src[i + 2]
            ) {
                bevelDiffPixels++;
            }
        }
        assert.ok(
            bevelDiffPixels >= 8,
            `BevelFilter must tint edge pixels on Canvas2D fallback, only changed ${bevelDiffPixels} pixels`,
        );

        // 2. DisplacementMapFilter with constant red=255 map shifting pixels horizontally
        const mapData = new Uint8ClampedArray(w * h * 4);
        for (let i = 0; i < mapData.length; i += 4) {
            mapData[i] = 255;
            mapData[i + 1] = 128;
            mapData[i + 2] = 128;
            mapData[i + 3] = 255;
        }
        const dispOut = new Uint8ClampedArray(src);
        applyFiltersToStraightRgba(
            w,
            h,
            dispOut,
            [
                {
                    kind: "displacement_map",
                    map_bitmap_id: 42,
                    map_point: [0, 0],
                    component_x: 1,
                    component_y: 2,
                    scale_x: 8,
                    scale_y: 0,
                    viewscale_x: 1,
                    viewscale_y: 1,
                    mode: 0,
                    color: { r: 0, g: 0, b: 0, a: 0 },
                },
            ],
            1,
            1,
            (id) =>
                id === 42
                    ? { data: mapData, width: w, height: h, scaleX: 1, scaleY: 1 }
                    : null,
        );
        let dispDiffPixels = 0;
        for (let i = 0; i < src.length; i += 4) {
            if (dispOut[i + 3] !== src[i + 3]) {
                dispDiffPixels++;
            }
        }
        assert.ok(
            dispDiffPixels >= 16,
            `DisplacementMapFilter must shift source pixels on Canvas2D fallback, only changed ${dispDiffPixels} pixels`,
        );
    });

    it("CanvasAudioBridge pins T0 GPU snapshot, detects evicted restoreResources(), forwards setTransparent, and flushes audio on resetAudio()", () => {
        const bridge = new CanvasAudioBridge();
        const pinnedIds = new Set<number>();
        const liveIds = new Set<number>();
        let nextSnap = 1;
        let transparentFlag = false;
        let clearCalls = 0;

        const fakeGpu: WgpuPresenterLike = {
            present_packet() {},
            re_present_last_frame() {},
            clear_resources() {
                clearCalls++;
                liveIds.clear();
                pinnedIds.clear();
            },
            snapshot_resources() {
                const id = nextSnap++;
                liveIds.add(id);
                return id;
            },
            pin_snapshot(id: number) {
                if (liveIds.has(id)) {
                    pinnedIds.add(id);
                    return true;
                }
                return false;
            },
            restore_resources(id: number) {
                return liveIds.has(id);
            },
            release_snapshot(id: number) {
                liveIds.delete(id);
                pinnedIds.delete(id);
            },
            set_transparent(t: boolean) {
                transparentFlag = t;
            },
            free() {},
        };

        const fakeCanvas = {
            width: 320,
            height: 240,
            style: {},
            addEventListener() {},
            removeEventListener() {},
            getBoundingClientRect() {
                return { left: 0, top: 0, width: 320, height: 240 };
            },
        } as unknown as HTMLCanvasElement;

        bridge.attachCanvas(fakeCanvas, () => {}, null, fakeGpu);
        bridge.setTransparent(true);
        assert.strictEqual(transparentFlag, true);

        const t0 = bridge.snapshotResources();
        bridge.pinResourceSnapshot(t0);
        assert.strictEqual(pinnedIds.size, 1);
        assert.strictEqual(bridge.restoreResources(t0), true);

        // Simulate GPU ring eviction of an unpinned snapshot -> restoreResources must return false and clear GPU resources
        const s2 = bridge.snapshotResources();
        liveIds.delete(s2.gpuSnapshotId!);
        assert.strictEqual(bridge.restoreResources(s2), false);
        assert.strictEqual(clearCalls, 1);

        // Remote observer must receive pinSnapshot and resetAudio ops cleanly
        const ops: Array<{ op: string }> = [];
        const remoteBridge = new CanvasAudioBridge();
        remoteBridge.setRemoteObserver((op) => ops.push(op));
        const rSnap = remoteBridge.snapshotResources();
        remoteBridge.pinResourceSnapshot(rSnap);
        remoteBridge.resetAudio();
        assert.ok(ops.some((o) => o.op === "pinSnapshot"));
        assert.ok(ops.some((o) => o.op === "resetAudio"));
        bridge.destroy();
        remoteBridge.destroy();
    });

    it("DeterministicWorkerClient defers live present until rAF without syncVirtualKeyboard downgrading drawCanvas to false", async function () {
        if (!fs.existsSync(detVmJsPath) || !fs.existsSync(detVmWasmPath)) {
            this.skip();
        }
        const swfPath = path.join(
            repoRoot,
            "tests/tests/swfs/avm1/array_sort_random/test.swf",
        );
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));

        const mainListeners = new Set<(ev: MessageEvent | ErrorEvent) => void>();
        const workerListeners = new Set<(ev: MessageEvent | ErrorEvent) => void>();
        const mainPort: WorkerPortLike = {
            postMessage(msg: unknown) {
                queueMicrotask(() => {
                    for (const fn of workerListeners) {
                        fn({ data: msg } as MessageEvent);
                    }
                });
            },
            addEventListener(type, fn) {
                if (type === "message") mainListeners.add(fn);
            },
            removeEventListener(type, fn) {
                if (type === "message") mainListeners.delete(fn);
            },
            terminate() {
                mainListeners.clear();
                workerListeners.clear();
            },
        };
        const workerPort: WorkerPortLike = {
            postMessage(msg: unknown) {
                queueMicrotask(() => {
                    for (const fn of mainListeners) {
                        fn({ data: msg } as MessageEvent);
                    }
                });
            },
            addEventListener(type, fn) {
                if (type === "message") workerListeners.add(fn);
            },
            removeEventListener(type, fn) {
                if (type === "message") workerListeners.delete(fn);
            },
        };

        const detachHost = attachDeterministicWorkerHost(workerPort, {
            wasmLoader: makeWasmLoader(),
        });
        const client = new DeterministicWorkerClient({
            workerFactory: () => mainPort,
        });
        const g = globalThis as unknown as {
            requestAnimationFrame?: (cb: (t: number) => void) => number;
            cancelAnimationFrame?: (id: number) => void;
        };
        const origRaf = g.requestAnimationFrame;
        const origCancel = g.cancelAnimationFrame;
        let nextRafId = 1;
        const pendingRaf = new Map<number, (t: number) => void>();
        g.requestAnimationFrame = (cb) => {
            const id = nextRafId++;
            pendingRaf.set(id, cb);
            return id;
        };
        g.cancelAnimationFrame = (id) => {
            pendingRaf.delete(id);
        };
        const pumpRaf = (ts: number) => {
            const entries = Array.from(pendingRaf.entries());
            pendingRaf.clear();
            for (const [, cb] of entries) cb(ts);
        };

        const presentLog: Array<{ drawCanvas: boolean; outWidth: number; outHeight: number }> = [];
        const spyGpu: WgpuPresenterLike = {
            renderer_name: () => "spy-wgpu",
            clear_resources() {},
            snapshot_resources: () => 1,
            pin_snapshot: () => true,
            restore_resources: () => true,
            release_snapshot() {},
            present_packet(_pkt, outWidth, outHeight, drawCanvas) {
                presentLog.push({ drawCanvas, outWidth, outHeight });
            },
            re_present_last_frame: () => true,
            free() {},
        };
        const stubCanvas = {
            width: 550,
            height: 400,
            style: { objectFit: "contain", cursor: "" },
            getBoundingClientRect: () => ({ width: 550, height: 400, left: 0, top: 0 }),
            addEventListener() {},
            removeEventListener() {},
            getContext: () => null,
        } as unknown as HTMLCanvasElement;

        try {
            client.configureDeterminism({
                seed: 0xBEEFn,
                startEpochMs: 1700000000000,
                fixedFps: 30,
            });
            await client.loadSwf(swfBytes);
            client.attachCanvas(stubCanvas, null, spyGpu);
            client.enableRollbackBuffer(60, 2);
            client.startLiveLoop();

            // Anchor mock rAF timestamps to current performance.now() so dt is always exact
            const baseNow = performance.now();
            pumpRaf(baseNow);
            pumpRaf(baseNow + 34);
            await new Promise((r) => setTimeout(r, 15));
            // Worker replied with [present(drawCanvas:true), syncVirtualKeyboard] — must be DEFERRED until next rAF,
            // NOT prematurely flushed with drawCanvas=false!
            assert.strictEqual(
                presentLog.length,
                0,
                `Worker live present must defer until next rAF instead of flushing early: ${JSON.stringify(presentLog)}`,
            );

            // Next rAF flushes frame 1 with drawCanvas=true and dispatches frame 2
            pumpRaf(baseNow + 68);
            assert.strictEqual(presentLog.length, 1);
            assert.strictEqual(
                presentLog[0]!.drawCanvas,
                true,
                "Deferred live present MUST flush with drawCanvas=true on rAF",
            );

            await new Promise((r) => setTimeout(r, 15));
            // Calling stopLiveLoop() while frame 2 is pending must flush it with drawCanvas=true
            client.stopLiveLoop();
            assert.strictEqual(presentLog.length, 2);
            assert.strictEqual(
                presentLog[1]!.drawCanvas,
                true,
                "stopLiveLoop() must flush any pending deferred live frame with drawCanvas=true",
            );
        } finally {
            client.destroy();
            detachHost();
            if (origRaf) g.requestAnimationFrame = origRaf;
            else delete g.requestAnimationFrame;
            if (origCancel) g.cancelAnimationFrame = origCancel;
            else delete g.cancelAnimationFrame;
        }
    });
});
