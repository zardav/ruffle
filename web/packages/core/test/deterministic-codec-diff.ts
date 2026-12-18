import { strict as assert } from "node:assert";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import {
    applyPageDeltaToWasmMemory,
    computeWasmBuildIdFromBytes,
    encodePageDeltaRaw,
    encodeReplayEnvelope,
    encodeSaveStateEnvelope,
    gzipCompress,
    parseReplayEnvelope,
    parseSaveStateEnvelope,
} from "../src/deterministic/index.js";
import type {
    DetVmWasmBinding,
    ReplayHeader,
    ReplayInputEvent,
    SaveStateHeader,
    StampedReplayEvent,
} from "../src/deterministic/index.js";

const __dirname = fileURLToPath(new URL(".", import.meta.url));
const coreDir = path.resolve(__dirname, "..");
const detVmJsPath = path.join(coreDir, "dist", "det-vm", "ruffle_det_vm.js");
const detVmWasmPath = path.join(
    coreDir,
    "dist",
    "det-vm",
    "ruffle_det_vm_bg.wasm",
);

let diffInstCounter = 0;

async function loadRealWasmBinding(): Promise<DetVmWasmBinding> {
    const rawBuf = fs.readFileSync(detVmWasmPath);
    const wasmBytes = new Uint8Array(new ArrayBuffer(rawBuf.byteLength));
    wasmBytes.set(rawBuf);
    const [compiled, wasmBuildId] = await Promise.all([
        WebAssembly.compile(wasmBytes),
        computeWasmBuildIdFromBytes(wasmBytes),
    ]);
    const modUrl = `${pathToFileURL(detVmJsPath).href}?codecDiff=${++diffInstCounter}`;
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
        extract_replay_checkpoint_delta: mod.extract_replay_checkpoint_delta,
        decode_save_state_header: mod.decode_save_state_header,
        extract_save_state_page_delta: mod.extract_save_state_page_delta,
        extract_save_state_recipe: mod.extract_save_state_recipe,
        default_wasm_build_id: mod.default_wasm_build_id,
        wasmBuildId,
    };
}

class DiffRng {
    #s: number;
    constructor(seed: number) {
        this.#s = (seed >>> 0) || 0x12345678;
    }
    u32(): number {
        let x = this.#s;
        x ^= x << 13;
        x ^= x >>> 17;
        x ^= x << 5;
        this.#s = x >>> 0;
        return this.#s;
    }
    int(n: number): number {
        return n <= 0 ? 0 : this.u32() % n;
    }
    bool(): boolean {
        return (this.u32() & 1) === 1;
    }
    bytes(len: number): Uint8Array {
        const b = new Uint8Array(len);
        for (let i = 0; i < len; i++) b[i] = this.u32() & 0xff;
        return b;
    }
    hex32(): string {
        return Array.from(this.bytes(32), (v) => v.toString(16).padStart(2, "0")).join("");
    }
}

function randomEvent(rng: DiffRng): ReplayInputEvent {
    switch (rng.int(11)) {
        case 0:
            return { kind: "mouse_move", x: rng.int(1000) / 2, y: rng.int(800) / 2 };
        case 1:
            return { kind: "mouse_down", x: rng.int(500), y: rng.int(400), button: rng.int(3) as 0 | 1 | 2 };
        case 2:
            return { kind: "mouse_up", x: rng.int(500), y: rng.int(400), button: rng.int(3) as 0 | 1 | 2 };
        case 3:
            return { kind: "mouse_leave" };
        case 4:
            return { kind: "mouse_wheel", delta_lines: rng.int(9) - 4 };
        case 5:
            return { kind: "key_down", code: "ArrowRight", key: "ArrowRight", location: 0 };
        case 6:
            return { kind: "key_up", code: "Space", key: " ", location: 0 };
        case 7:
            return { kind: "text_input", codepoint: 65 + rng.int(50) };
        case 8:
            return { kind: "focus_gained" };
        case 9:
            return { kind: "focus_lost" };
        default:
            return { kind: "text_control", code: rng.int(25) };
    }
}

function mutateBlob(base: Uint8Array, rng: DiffRng): Uint8Array {
    const kind = rng.int(6);
    if (kind === 0) {
        // Truncate at random offset
        return base.slice(0, rng.int(Math.max(1, base.length)));
    }
    if (kind === 1) {
        // Flip 1..4 random bytes
        const out = new Uint8Array(base);
        const flips = 1 + rng.int(4);
        for (let i = 0; i < flips && out.length > 0; i++) {
            const idx = rng.int(out.length);
            out[idx] = (out[idx]! ^ (1 << rng.int(8))) & 0xff;
        }
        return out;
    }
    if (kind === 2) {
        // Append trailing garbage
        const extra = rng.bytes(1 + rng.int(32));
        const out = new Uint8Array(base.length + extra.length);
        out.set(base, 0);
        out.set(extra, base.length);
        return out;
    }
    if (kind === 3) {
        // Corrupt header/magic/version bytes
        const out = new Uint8Array(base);
        if (out.length >= 6) {
            out[rng.int(6)] = rng.int(256);
        }
        return out;
    }
    if (kind === 4) {
        // Inject 0xFF burst (varuint / UTF-8 / length overflow)
        const out = new Uint8Array(base);
        const start = rng.int(Math.max(1, out.length));
        for (let i = start; i < Math.min(out.length, start + 12); i++) {
            out[i] = 0xff;
        }
        return out;
    }
    return rng.bytes(rng.int(64));
}

function assertNotWasmTrap(err: unknown, context: string): void {
    if (err instanceof WebAssembly.RuntimeError) {
        throw new Error(`${context}: Rust WASM trapped/panicked: ${err.message}`);
    }
}

describe("Cross-Language Differential Codec Fuzzer (Rust WASM <-> JS)", function () {
    this.timeout(60_000);

    it("RFRP valid + boundary envelopes decode identically in Rust WASM and JS across 40 seeded cases", async function () {
        const binding = await loadRealWasmBinding();
        const rng = new DiffRng(0x52465250);

        for (let i = 0; i < 40; i++) {
            const totalFrames = rng.int(300);
            const evCount = rng.int(16);
            const events: StampedReplayEvent[] = [];
            for (let e = 0; e < evCount; e++) {
                events.push({
                    frame: rng.int(Math.max(1, totalFrames + 1)),
                    player_id: rng.int(4),
                    event: randomEvent(rng),
                });
            }
            const cpCount = rng.int(3);
            const checkpoints = [];
            for (let c = 0; c < cpCount; c++) {
                checkpoints.push({
                    frameIndex: c * 10,
                    stateHash: BigInt(rng.u32()) | (BigInt(rng.u32()) << 32n),
                    pageDeltaGz: await gzipCompress(rng.bytes(16 + rng.int(48))),
                });
            }
            const solCount = rng.int(3);
            const initialSols: Array<[string, number[]]> = [];
            for (let s = 0; s < solCount; s++) {
                initialSols.push([`sol_${s}`, Array.from(rng.bytes(rng.int(24)))]);
            }

            const opts = {
                wasmBuildId: `build-${i}`,
                ruffleCommit: `commit-${i}`,
                swfSha256Hex: rng.hex32(),
                seed: BigInt(rng.u32()) | (BigInt(rng.u32()) << 32n),
                startEpochMs: 1_700_000_000_000 + rng.int(1_000_000),
                fixedFps: [24, 30, 60][rng.int(3)]!,
                totalFrames,
                initialSols,
                checkpoints,
                events,
                ...(rng.bool() ? { assetManifestSha256Hex: rng.hex32() } : {}),
                ...(rng.bool() ? { metadataJson: JSON.stringify({ case: i, tag: "diff" }) } : {}),
                ...(rng.bool() ? { timezoneOffsetSecs: (rng.int(25) - 12) * 3600 } : {}),
                ...(rng.bool() ? { parameters: [["lvl", String(i)], ["mode", "det"]] as Array<[string, string]> } : {}),
                ...(rng.bool() ? { swfUrl: `https://example.test/game_${i}.swf` } : {}),
                ...(rng.bool() ? { baseUrl: `https://cdn.example.test/base_${i}` } : {}),
                ...(rng.bool() ? { maxTimeoutChecks: 1 + rng.int(50_000) } : {}),
            };

            const blob = await encodeReplayEnvelope(opts);
            const jsParsed = await parseReplayEnvelope(blob);
            const jsHeader = jsParsed.header;
            const rustHeader = JSON.parse(binding.decode_replay_blob(blob)) as ReplayHeader;

            assert.strictEqual(rustHeader.wasm_build_id, jsHeader.wasm_build_id, `case ${i} wasm_build_id`);
            assert.strictEqual(rustHeader.ruffle_commit, jsHeader.ruffle_commit, `case ${i} ruffle_commit`);
            assert.strictEqual(rustHeader.swf_sha256, jsHeader.swf_sha256, `case ${i} swf_sha256`);
            assert.strictEqual(rustHeader.seed_lo, jsHeader.seed_lo, `case ${i} seed_lo`);
            assert.strictEqual(rustHeader.seed_hi, jsHeader.seed_hi, `case ${i} seed_hi`);
            assert.strictEqual(rustHeader.start_epoch_ms, jsHeader.start_epoch_ms, `case ${i} start_epoch_ms`);
            assert.strictEqual(rustHeader.fixed_fps, jsHeader.fixed_fps, `case ${i} fixed_fps`);
            assert.strictEqual(rustHeader.total_frames, jsHeader.total_frames, `case ${i} total_frames`);
            assert.strictEqual(rustHeader.event_count, jsHeader.event_count, `case ${i} event_count`);
            assert.deepStrictEqual(rustHeader.stamped_events, jsHeader.stamped_events, `case ${i} stamped_events`);
            assert.strictEqual(rustHeader.events_by_frame.length, jsHeader.events_by_frame.length, `case ${i} events_by_frame.length`);
            assert.strictEqual(rustHeader.checkpoint_count, jsHeader.checkpoint_count, `case ${i} checkpoint_count`);
            assert.deepStrictEqual(rustHeader.initial_sols, jsHeader.initial_sols, `case ${i} initial_sols`);
            assert.strictEqual(rustHeader.asset_manifest_sha256 ?? null, jsHeader.asset_manifest_sha256 ?? null, `case ${i} manifest`);
            assert.strictEqual(rustHeader.timezone_offset_secs ?? null, jsHeader.timezone_offset_secs ?? null, `case ${i} tz`);
            assert.deepStrictEqual(rustHeader.parameters ?? [], jsHeader.parameters ?? [], `case ${i} params`);
            assert.strictEqual(rustHeader.swf_url ?? null, jsHeader.swf_url ?? null, `case ${i} swf_url`);
            assert.strictEqual(rustHeader.base_url ?? null, jsHeader.base_url ?? null, `case ${i} base_url`);
            assert.strictEqual(
                rustHeader.max_timeout_checks ?? null,
                jsHeader.max_timeout_checks ?? null,
                `case ${i} max_timeout_checks`,
            );
            assert.strictEqual(rustHeader.metadata_json ?? null, jsHeader.metadata_json ?? null, `case ${i} meta`);
        }
    });

    it("RFSS valid + boundary envelopes decode identically in Rust WASM and JS across 40 seeded cases", async function () {
        const binding = await loadRealWasmBinding();
        const rng = new DiffRng(0x52465353);

        for (let i = 0; i < 40; i++) {
            const hasRecipe = rng.bool();
            const hasDelta = rng.bool();
            const recipe = hasRecipe
                ? await encodeReplayEnvelope({
                      wasmBuildId: `b-${i}`,
                      ruffleCommit: `c-${i}`,
                      swfSha256Hex: rng.hex32(),
                      seed: BigInt(i + 1),
                      startEpochMs: 1_700_000_000_000,
                      fixedFps: 60,
                      totalFrames: i,
                      initialSols: [],
                      checkpoints: [],
                      events: [],
                  })
                : new Uint8Array(0);
            const deltaGz = hasDelta ? await gzipCompress(rng.bytes(16 + rng.int(64))) : null;
            const sols: Array<[string, number[]]> = rng.bool()
                ? [["save_a", Array.from(rng.bytes(1 + rng.int(20)))]]
                : [];

            const blob = await encodeSaveStateEnvelope({
                wasmBuildId: `b-${i}`,
                ruffleCommit: `c-${i}`,
                swfSha256Hex: rng.hex32(),
                frameIndex: i * 3,
                seed: BigInt(rng.u32()) | (BigInt(rng.u32()) << 32n),
                startEpochMs: 1_710_000_000_000 + i * 1000,
                fixedFps: 60,
                rawMemLen: (1 + rng.int(8)) * 65_536,
                stateHash: BigInt(rng.u32()) | (BigInt(rng.u32()) << 32n),
                canonicalRecipe: recipe,
                pageDeltaGz: deltaGz,
                sols,
                ...(rng.bool() ? { assetManifestSha256Hex: rng.hex32() } : {}),
                ...(rng.bool() ? { baselineT0Hash: BigInt(rng.u32()) | (BigInt(rng.u32()) << 32n) } : {}),
                ...(rng.bool() ? { timezoneOffsetSecs: -18_000 } : {}),
                ...(rng.bool() ? { parameters: [["k", `v${i}`]] as Array<[string, string]> } : {}),
                ...(rng.bool() ? { swfUrl: `https://example.test/s_${i}.swf` } : {}),
                ...(rng.bool() ? { baseUrl: `https://cdn.example.test/sbase_${i}` } : {}),
                ...(rng.bool() ? { maxTimeoutChecks: 1 + rng.int(50_000) } : {}),
            });

            const jsParsed = await parseSaveStateEnvelope(blob);
            const rustHeader = JSON.parse(binding.decode_save_state_header(blob)) as SaveStateHeader;
            const rustDelta = binding.extract_save_state_page_delta(blob);
            const rustRecipe = binding.extract_save_state_recipe(blob);

            assert.strictEqual(rustHeader.wasm_build_id, jsParsed.header.wasm_build_id, `rfss ${i} build_id`);
            assert.strictEqual(rustHeader.frame_index, jsParsed.header.frame_index, `rfss ${i} frame`);
            assert.strictEqual(rustHeader.seed_lo, jsParsed.header.seed_lo, `rfss ${i} seed_lo`);
            assert.strictEqual(rustHeader.seed_hi, jsParsed.header.seed_hi, `rfss ${i} seed_hi`);
            assert.strictEqual(rustHeader.raw_mem_len, jsParsed.header.raw_mem_len, `rfss ${i} raw_mem_len`);
            assert.strictEqual(rustHeader.state_hash, jsParsed.header.state_hash, `rfss ${i} state_hash`);
            assert.strictEqual(rustHeader.has_page_delta, jsParsed.header.has_page_delta, `rfss ${i} has_delta`);
            assert.strictEqual(rustHeader.has_canonical_recipe, jsParsed.header.has_canonical_recipe, `rfss ${i} has_canonical_recipe`);
            assert.strictEqual(rustHeader.sol_count, jsParsed.header.sol_count, `rfss ${i} sol_count`);
            assert.strictEqual(rustHeader.baseline_t0_hash, jsParsed.header.baseline_t0_hash, `rfss ${i} t0_hash`);
            assert.strictEqual(rustHeader.timezone_offset_secs, jsParsed.header.timezone_offset_secs, `rfss ${i} tz`);
            assert.deepStrictEqual(rustHeader.parameters, jsParsed.header.parameters, `rfss ${i} params`);
            assert.strictEqual(rustHeader.swf_url, jsParsed.header.swf_url, `rfss ${i} swf_url`);
            assert.strictEqual(rustHeader.base_url ?? null, jsParsed.header.base_url ?? null, `rfss ${i} base_url`);
            assert.strictEqual(
                rustHeader.max_timeout_checks ?? null,
                jsParsed.header.max_timeout_checks ?? null,
                `rfss ${i} max_timeout_checks`,
            );
            assert.deepStrictEqual(rustDelta, jsParsed.pageDeltaGz ?? new Uint8Array(0), `rfss ${i} delta bytes`);
            assert.deepStrictEqual(rustRecipe, jsParsed.canonicalRecipe ?? new Uint8Array(0), `rfss ${i} recipe bytes`);
        }
    });

    it("hostile & mutated 400-blob differential corpus never traps Rust WASM and keeps Rust/JS headers in parity", async function () {
        const binding = await loadRealWasmBinding();
        const rng = new DiffRng(0xbadc0de5);

        const seedReplay = await encodeReplayEnvelope({
            wasmBuildId: "w1",
            ruffleCommit: "c1",
            swfSha256Hex: "aa".repeat(32),
            seed: 42n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            totalFrames: 12,
            initialSols: [["s", [1, 2, 3]]],
            checkpoints: [],
            events: [
                { frame: 1, player_id: 0, event: { kind: "mouse_move", x: 10, y: 20 } },
                { frame: 2, player_id: 0, event: { kind: "text_control", code: 5 } },
            ],
            swfUrl: "https://example.test/a.swf",
            baseUrl: "https://cdn.example.test/assets",
        });

        const seedSave = await encodeSaveStateEnvelope({
            wasmBuildId: "w1",
            ruffleCommit: "c1",
            swfSha256Hex: "aa".repeat(32),
            frameIndex: 12,
            seed: 42n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            rawMemLen: 65_536,
            stateHash: 0x123456789abcdef0n,
            canonicalRecipe: seedReplay,
            pageDeltaGz: await gzipCompress(new Uint8Array([0, 0, 1, 0, 0, 0, 0, 0])),
            sols: [["s", [1, 2, 3]]],
            swfUrl: "https://example.test/a.swf",
            baseUrl: "https://cdn.example.test/assets",
        });

        // 200 mutated RFRP blobs
        for (let i = 0; i < 200; i++) {
            const mutated = mutateBlob(seedReplay, rng);
            let rustRes: ReplayHeader | null = null;
            let jsRes: ReplayHeader | null = null;
            try {
                rustRes = JSON.parse(binding.decode_replay_blob(mutated)) as ReplayHeader;
            } catch (e) {
                assertNotWasmTrap(e, `mutated RFRP #${i}`);
            }
            try {
                jsRes = (await parseReplayEnvelope(mutated)).header;
            } catch {
                // rejected cleanly
            }
            if (rustRes && jsRes) {
                assert.strictEqual(rustRes.total_frames, jsRes.total_frames, `mutated RFRP #${i} total_frames`);
                assert.strictEqual(rustRes.seed_lo, jsRes.seed_lo, `mutated RFRP #${i} seed_lo`);
                assert.strictEqual(rustRes.seed_hi, jsRes.seed_hi, `mutated RFRP #${i} seed_hi`);
                assert.strictEqual(rustRes.event_count, jsRes.event_count, `mutated RFRP #${i} event_count`);
            }
        }

        // 200 mutated RFSS blobs
        for (let i = 0; i < 200; i++) {
            const mutated = mutateBlob(seedSave, rng);
            let rustRes: SaveStateHeader | null = null;
            let jsRes: SaveStateHeader | null = null;
            try {
                rustRes = JSON.parse(binding.decode_save_state_header(mutated)) as SaveStateHeader;
            } catch (e) {
                assertNotWasmTrap(e, `mutated RFSS #${i}`);
            }
            try {
                jsRes = (await parseSaveStateEnvelope(mutated)).header;
            } catch {
                // rejected cleanly
            }
            if (rustRes && jsRes) {
                assert.strictEqual(rustRes.frame_index, jsRes.frame_index, `mutated RFSS #${i} frame`);
                assert.strictEqual(rustRes.raw_mem_len, jsRes.raw_mem_len, `mutated RFSS #${i} raw_mem_len`);
                assert.strictEqual(rustRes.state_hash, jsRes.state_hash, `mutated RFSS #${i} state_hash`);
            }
        }
    });

    it("PageDelta boundary & hostile fuzz round-trips grow/shrink/zero-pages and rejects corrupt payloads cleanly", function () {
        const rng = new DiffRng(0x50414745);
        for (let i = 0; i < 60; i++) {
            const basePages = 1 + rng.int(4);
            const curPages = 1 + rng.int(6);
            const base = rng.bytes(basePages * 4096);
            const cur = new Uint8Array(curPages * 4096);
            cur.set(base.subarray(0, Math.min(base.length, cur.length)), 0);
            // Mutate random spans
            const mutations = rng.int(8);
            for (let m = 0; m < mutations; m++) {
                const pos = rng.int(cur.length);
                cur[pos] = rng.int(256);
            }
            const encoded = encodePageDeltaRaw(base, cur);
            const wasmMem = new WebAssembly.Memory({ initial: Math.max(1, Math.ceil(base.length / 65_536)) });
            const applied = applyPageDeltaToWasmMemory(base, encoded.raw, wasmMem);
            assert.strictEqual(applied.targetLen, encoded.targetLen);
            const actual = new Uint8Array(wasmMem.buffer, 0, cur.length);
            // Trailing zero pages beyond effective targetLen remain zero in WASM memory
            assert.deepStrictEqual(actual, cur, `PageDelta case ${i} mismatch`);
        }

        // 80 mutated/corrupt PageDelta payloads must reject cleanly without mutating live WASM memory
        const base = new Uint8Array(65_536);
        base.fill(0x5a);
        const goodDelta = encodePageDeltaRaw(base, base).raw;
        for (let i = 0; i < 80; i++) {
            const bad = mutateBlob(goodDelta, rng);
            const wasmMem = new WebAssembly.Memory({ initial: 1 });
            new Uint8Array(wasmMem.buffer).fill(0x33);
            try {
                applyPageDeltaToWasmMemory(base, bad, wasmMem);
            } catch {
                // On rejection, live WASM memory MUST remain untouched (atomic pre-validation!)
                assert.strictEqual(new Uint8Array(wasmMem.buffer)[0], 0x33, `corrupt PageDelta #${i} mutated memory`);
            }
        }
    });
});
