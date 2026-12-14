import { strict as assert } from "node:assert";
import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath, pathToFileURL } from "node:url";
import {
    DeterministicController,
    computeWasmBuildIdFromBytes,
    decodeFramePacket,
    encodePageDeltaRaw,
    findDirtyPageIndices,
    hashBaselineT0,
    hashDirtyPages,
    xxHash64,
} from "../src/deterministic/index.js";
import type {
    DetVmWasmBinding,
    DeterminismConfig,
    ReplayInputEvent,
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
});
