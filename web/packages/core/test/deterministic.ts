import { strict as assert } from "node:assert";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import {
    DeterministicController,
    encodePageDeltaRaw,
    formatHex64,
    gzipCompress,
    gzipDecompress,
    hashDirtyPages,
    xxHash64,
} from "../src/deterministic/index.js";
import type {
    DetVmWasmBinding,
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

let instanceCounter = 0;

function makeNodeWasmLoader(): () => Promise<DetVmWasmBinding> {
    const wasmBytes = fs.readFileSync(detVmWasmPath);
    return async () => {
        const modUrl = `${pathToFileURL(detVmJsPath).href}?testInst=${++instanceCounter}`;
        const mod = (await import(modUrl)) as {
            default: (
                moduleOrPath: Uint8Array,
            ) => Promise<{ memory: WebAssembly.Memory }>;
            WasmDeterministicVm: DetVmWasmBinding["WasmDeterministicVm"];
            decode_replay_blob: DetVmWasmBinding["decode_replay_blob"];
            decode_save_state_header: DetVmWasmBinding["decode_save_state_header"];
            extract_save_state_page_delta: DetVmWasmBinding["extract_save_state_page_delta"];
            extract_save_state_recipe: DetVmWasmBinding["extract_save_state_recipe"];
            default_wasm_build_id: DetVmWasmBinding["default_wasm_build_id"];
        };
        const out = await mod.default(wasmBytes);
        return {
            memory: out.memory,
            WasmDeterministicVm: mod.WasmDeterministicVm,
            decode_replay_blob: mod.decode_replay_blob,
            decode_save_state_header: mod.decode_save_state_header,
            extract_save_state_page_delta: mod.extract_save_state_page_delta,
            extract_save_state_recipe: mod.extract_save_state_recipe,
            default_wasm_build_id: mod.default_wasm_build_id,
        };
    };
}

function sampleInputs(frame: number): ReplayInputEvent[] {
    const evs: ReplayInputEvent[] = [];
    if (frame % 20 === 2) {
        evs.push({
            kind: "mouse_move",
            x: (frame * 9) % 500,
            y: (frame * 13) % 350,
        });
    }
    if (frame % 50 === 10) {
        evs.push({ kind: "mouse_down", x: 100, y: 80, button: 0 });
    }
    if (frame % 50 === 14) {
        evs.push({ kind: "mouse_up", x: 100, y: 80, button: 0 });
    }
    if (frame % 60 === 20) {
        evs.push({ kind: "key_down", code: "Space", key: " ", location: 0 });
    }
    if (frame % 60 === 25) {
        evs.push({ kind: "key_up", code: "Space", key: " ", location: 0 });
    }
    return evs;
}

describe("Deterministic Codec & Page-Delta Engine", () => {
    it("matches canonical xxHash64 test vectors bit-for-bit with Rust", () => {
        const enc = new TextEncoder();
        assert.strictEqual(
            formatHex64(xxHash64(new Uint8Array(0), 0n)),
            "ef46db3751d8e999",
        );
        assert.strictEqual(
            formatHex64(xxHash64(enc.encode("hello"), 0n)),
            "26c7827d889f6da3",
        );
        assert.strictEqual(
            formatHex64(
                xxHash64(
                    enc.encode("The quick brown fox jumps over the lazy dog!"),
                    0n,
                ),
            ),
            "d12813050b60d186",
        );
    });

    it("diffs, compresses, hashes, and restores 4 KB linear-memory pages accurately", async () => {
        const baseline = new Uint8Array(4096 * 16);
        for (let i = 0; i < baseline.length; i++) {
            baseline[i] = i % 251;
        }
        const current = new Uint8Array(4096 * 17);
        current.set(baseline, 0);
        current[4096 * 2 + 17] = 0xab;
        current[4096 * 12 + 33] = 0xcd;
        current.fill(0x5a, 4096 * 16);

        const { raw, dirtyPages, stateHash } = encodePageDeltaRaw(
            baseline,
            current,
        );
        assert.strictEqual(dirtyPages, 3);
        assert.strictEqual(stateHash, hashDirtyPages(baseline, current));

        const gz = await gzipCompress(raw);
        assert.ok(gz.byteLength < 2048);

        const roundTripped = await gzipDecompress(gz);
        assert.deepStrictEqual(roundTripped, raw);
    });
});

describe("Deterministic WASM VM End-to-End (Cross-Instance)", function () {
    this.timeout(60_000);

    before(function () {
        if (!fs.existsSync(detVmJsPath) || !fs.existsSync(detVmWasmPath)) {
            this.skip();
        }
    });

    it("achieves 100% cross-instance determinism over 1,200 frames and portable cross-instance saveStateDelta/loadStateDelta", async () => {
        const swfPath = path.join(
            repoRoot,
            "tests/tests/swfs/avm2/dictionary_foreach/test.swf",
        );
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));
        const loader = makeNodeWasmLoader();

        const ctrlA = new DeterministicController();
        const ctrlB = new DeterministicController();

        const cfg = {
            seed: 0x1234_5678_9abc_def0n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            ruffleCommit: "test-commit",
            wasmLoader: loader,
        };

        ctrlA.configureDeterminism(cfg);
        ctrlB.configureDeterminism(cfg);

        await ctrlA.loadSwf(swfBytes, "file:///dict.swf");
        await ctrlB.loadSwf(swfBytes, "file:///dict.swf");

        // 1. Step both independent WebAssembly instances 1,200 frames identically
        for (let f = 0; f < 1200; f++) {
            const inputs = sampleInputs(f);
            const render = f % 120 === 119;
            ctrlA.stepFrame(inputs, { render });
            ctrlB.stepFrame(inputs, { render });
        }

        // Verify 100% bit-for-bit cross-instance determinism (logical state AND raw WASM RAM!)
        const logicalA1200 = ctrlA.getLogicalStateHash();
        assert.strictEqual(logicalA1200, ctrlB.getLogicalStateHash());
        assert.strictEqual(ctrlA.getStateHash(), ctrlB.getStateHash());

        // 2. Capture compressed 4 KB page-delta save state on Instance A (< 1 MB)
        const saveAt1200 = await ctrlA.saveStateDelta();
        assert.ok(
            saveAt1200.byteLength < 1024 * 1024,
            `Save state too large: ${saveAt1200.byteLength} bytes`,
        );

        // 3. Cross-instance restore on Instance B and brand-new Instance C (zero page reload, zero stale externrefs)
        const ctrlC = new DeterministicController();
        ctrlC.configureDeterminism(cfg);
        await ctrlC.loadSwf(swfBytes, "file:///dict.swf");

        const loadB = await ctrlB.loadStateDelta(saveAt1200);
        const loadC = await ctrlC.loadStateDelta(saveAt1200);
        assert.strictEqual(loadB.mode, "fast-delta");
        assert.strictEqual(loadC.mode, "fast-delta");
        assert.strictEqual(loadB.frameIndex, 1200);
        assert.strictEqual(loadC.frameIndex, 1200);
        assert.strictEqual(ctrlB.getLogicalStateHash(), logicalA1200);
        assert.strictEqual(ctrlC.getLogicalStateHash(), logicalA1200);
        assert.strictEqual(ctrlB.getStateHash(), ctrlC.getStateHash());

        // Step restored instances B & C 120 more frames and verify continued bit-for-bit determinism
        for (let f = 1200; f < 1320; f++) {
            const inputs = sampleInputs(f);
            ctrlB.stepFrame(inputs, { render: f === 1319 });
            ctrlC.stepFrame(inputs, { render: f === 1319 });
        }
        assert.strictEqual(
            ctrlB.getLogicalStateHash(),
            ctrlC.getLogicalStateHash(),
        );
        assert.strictEqual(ctrlB.getStateHash(), ctrlC.getStateHash());

        // 4. Cross-version survival: tamper wasm_build_id inside RFSS header -> Layer 1 recipe recovers exact state!
        const tampered = new Uint8Array(saveAt1200);
        const needle = new TextEncoder().encode("ruffle-det-vm-");
        let foundAt = -1;
        for (let i = 6; i < Math.min(tampered.length - needle.length, 64); i++) {
            let match = true;
            for (let j = 0; j < needle.length; j++) {
                if (tampered[i + j] !== needle[j]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                foundAt = i;
                break;
            }
        }
        assert.ok(foundAt > 0, "Expected wasm_build_id in RFSS header");
        tampered[foundAt] = "X".charCodeAt(0);

        const crossVerRes = await ctrlC.loadStateDelta(tampered);
        assert.strictEqual(crossVerRes.mode, "cross-version-recipe");
        assert.strictEqual(crossVerRes.frameIndex, 1200);
        assert.strictEqual(ctrlC.getLogicalStateHash(), logicalA1200);

        ctrlA.destroy();
        ctrlB.destroy();
        ctrlC.destroy();
    });

    it("supports tiny shareable replays (<10 KB/min), seek, takeOver, and rollbackAndResimulate", async () => {
        const swfPath = path.join(
            repoRoot,
            "tests/tests/swfs/avm1/mouse_events/test.swf",
        );
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));
        const loader = makeNodeWasmLoader();

        const cfg = {
            seed: 999_888n,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 60,
            ruffleCommit: "test-commit",
            wasmLoader: loader,
        };

        // 1. Record 1 minute (3,600 frames) replay
        const rec = new DeterministicController();
        rec.configureDeterminism(cfg);
        await rec.loadSwf(swfBytes, "file:///mouse.swf");

        let hashAt600 = "";
        for (let f = 0; f < 3600; f++) {
            rec.stepFrame(sampleInputs(f), { render: f === 599 });
            if (f === 599) {
                hashAt600 = rec.getLogicalStateHash();
            }
        }

        const replayBlob = await rec.exportReplay();
        assert.ok(
            replayBlob.byteLength < 10 * 1024,
            `1-minute replay exceeded 10 KB budget: ${replayBlob.byteLength} bytes`,
        );

        // 2. Load replay, seek to frame 600, verify hash, then takeOver!
        const player = new DeterministicController();
        player.configureDeterminism(cfg);
        await player.loadSwf(swfBytes, "file:///mouse.swf");
        const header = await player.loadReplay(replayBlob);
        assert.strictEqual(header.total_frames, 3600);

        await player.seekReplay(600);
        assert.strictEqual(player.frameIndex, 600);
        assert.strictEqual(player.getLogicalStateHash(), hashAt600);

        player.takeOverReplay();
        assert.strictEqual(player.getReplayState().takenOver, true);
        player.stepFrame(
            [{ kind: "mouse_down", x: 180, y: 120, button: 0 }],
            { render: true },
        );
        assert.strictEqual(player.frameIndex, 601);

        // 3. Rollback ring buffer + rollbackAndResimulate equivalence!
        const truth = new DeterministicController();
        const live = new DeterministicController();
        truth.configureDeterminism(cfg);
        live.configureDeterminism(cfg);
        await truth.loadSwf(swfBytes, "file:///mouse.swf");
        await live.loadSwf(swfBytes, "file:///mouse.swf");
        live.enableRollbackBuffer(20);

        const realClick: ReplayInputEvent[] = [
            { kind: "mouse_down", x: 64, y: 64, button: 0 },
        ];
        const wrongInput: ReplayInputEvent[] = [
            { kind: "mouse_move", x: 410, y: 310 },
        ];

        for (let f = 0; f < 120; f++) {
            const render = f === 119;
            if (f === 114) {
                truth.stepFrame(realClick, { render });
                live.stepFrame(wrongInput, { render });
            } else {
                truth.stepFrame([], { render });
                live.stepFrame([], { render });
            }
        }

        await live.rollbackAndResimulate(114, { 114: realClick });
        assert.strictEqual(live.frameIndex, 120);
        assert.strictEqual(
            live.getLogicalStateHash(),
            truth.getLogicalStateHash(),
        );

        rec.destroy();
        player.destroy();
        truth.destroy();
        live.destroy();
    });
});
