import { strict as assert } from "node:assert";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import {
    CanvasAudioBridge,
    DeterministicController,
    DeterministicWorkerClient,
    attachDeterministicWorkerHost,
    type WgpuPresenterLike,
    type WorkerPortLike,
    applyPageDeltaToWasmMemory,
    clearDetVmModuleCache,
    compileDetVmModule,
    computeWasmBuildIdFromBytes,
    countDirtyPages,
    decodeFramePacket,
    decodeSaveStateSols,
    TEXT_CONTROL_CODE,
    diffRgbaFrames,
    mapWebKeyToTextControl,
    encodeInputBatch,
    encodePageDeltaRaw,
    encodeReplayEnvelope,
    encodeSaveStateEnvelope,
    formatHex64,
    getDetVmModuleCompileCount,
    gzipCompress,
    gzipDecompress,
    hashBaselineT0,
    hashDirtyPages,
    inspectReplay,
    inspectSaveState,
    normalizeFlashParameters,
    parseReplayEnvelope,
    parseSaveStateEnvelope,
    unpremultiplyRgba,
    xxHash64,
} from "../src/deterministic/index.js";
import type {
    DetVmWasmBinding,
    ReplayInputEvent,
    VirtualAssetRequest,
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

function makeNodeWasmLoader(
    onBinding?: (b: DetVmWasmBinding) => void,
): () => Promise<DetVmWasmBinding> {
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
        const modUrl = `${pathToFileURL(detVmJsPath).href}?testInst=${++instanceCounter}`;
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
        const binding: DetVmWasmBinding = {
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
        onBinding?.(binding);
        return binding;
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

    it("reuses a single compiled WebAssembly.Module across reboots and seeks", async () => {
        const swfPath = path.join(
            repoRoot,
            "tests/tests/swfs/avm1/mouse_events/test.swf",
        );
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));
        const rawWasm = fs.readFileSync(detVmWasmPath);
        const wasmBytes = new Uint8Array(new ArrayBuffer(rawWasm.byteLength));
        wasmBytes.set(rawWasm);
        clearDetVmModuleCache();

        const cfg = {
            seed: 4242n,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 60,
            detVmModuleUrl: pathToFileURL(detVmJsPath).href,
            detVmWasmSource: wasmBytes,
        };

        const a = new DeterministicController();
        a.configureDeterminism(cfg);
        await a.loadSwf(swfBytes, "file:///mouse.swf");
        for (let f = 0; f < 30; f++) {
            a.stepFrame(sampleInputs(f), { render: f === 29 });
        }
        const replay = await a.exportReplay();

        const b = new DeterministicController();
        b.configureDeterminism(cfg);
        await b.loadSwf(swfBytes, "file:///mouse.swf");
        await b.loadReplay(replay);
        await b.seekReplay(15);
        await b.seekReplay(30);

        assert.strictEqual(
            getDetVmModuleCompileCount(),
            1,
            "WebAssembly.Module must be compiled exactly once across all reboots and seeks",
        );
        assert.strictEqual(b.getLogicalStateHash(), a.getLogicalStateHash());

        a.destroy();
        b.destroy();
    });

    it("guards against shrinking WASM linear memory in loadStateDelta and preserves parity", async () => {
        const swfPath = path.join(
            repoRoot,
            "tests/tests/swfs/avm2/dictionary_foreach/test.swf",
        );
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));
        let activeBinding: DetVmWasmBinding | null = null;
        const loader = makeNodeWasmLoader((b) => {
            activeBinding = b;
        });

        const cfg = {
            seed: 314_159n,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 60,
            wasmLoader: loader,
        };

        // Reference clean run to frame 60
        const ref = new DeterministicController();
        ref.configureDeterminism(cfg);
        await ref.loadSwf(swfBytes, "file:///dict.swf");
        for (let f = 0; f < 60; f++) {
            ref.stepFrame(sampleInputs(f), { render: f === 59 });
        }
        const refHash60 = ref.getLogicalStateHash();

        // Live run: save at frame 30, grow WASM memory beyond raw_mem_len, then restore!
        const live = new DeterministicController();
        live.configureDeterminism(cfg);
        await live.loadSwf(swfBytes, "file:///dict.swf");
        for (let f = 0; f < 30; f++) {
            live.stepFrame(sampleInputs(f), { render: f === 29 });
        }
        const snap30 = await live.saveStateDelta();
        const parsed = parseSaveStateEnvelope(snap30);
        assert.ok(activeBinding !== null);

        // Force WASM memory to grow 4 pages (256 KB) past snap30.raw_mem_len
        (activeBinding as DetVmWasmBinding).memory.grow(4);
        const grownLen = (activeBinding as DetVmWasmBinding).memory.buffer.byteLength;
        assert.ok(grownLen > parsed.header.raw_mem_len);

        const res = await live.loadStateDelta(snap30);
        assert.strictEqual(res.mode, "fast-delta");
        assert.strictEqual(res.frameIndex, 30);
        // After shrinking-memory guard reboots & restores, memory byteLength equals raw_mem_len!
        assert.strictEqual(
            (activeBinding as DetVmWasmBinding).memory.buffer.byteLength,
            parsed.header.raw_mem_len,
        );

        for (let f = 30; f < 60; f++) {
            live.stepFrame(sampleInputs(f), { render: f === 59 });
        }
        assert.strictEqual(live.getLogicalStateHash(), refHash60);

        ref.destroy();
        live.destroy();
    });

    it("supports checkpoint-accelerated seekReplay, playerId, replayMetadata, rollbackSnapshotInterval > 1, and RFD2", async () => {
        const swfPath = path.join(
            repoRoot,
            "tests/tests/swfs/avm2/bitmapdata_draw/test.swf",
        );
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));
        const loader = makeNodeWasmLoader();

        // Verify compact binary input batch encoding
        const batch = encodeInputBatch([
            { kind: "mouse_move", x: 10, y: 20, playerId: 2 },
            { kind: "key_down", code: "Space", key: " ", location: 0, playerId: 1 },
        ]);
        assert.ok(batch.byteLength > 0);

        const cfg = {
            seed: 888_777n,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 60,
            checkpointIntervalFrames: 60,
            rollbackSnapshotInterval: 4,
            replayMetadata: { mode: "ranked", players: ["p1", "p2"] },
            wasmLoader: loader,
        };

        const rec = new DeterministicController();
        rec.configureDeterminism(cfg);
        await rec.loadSwf(swfBytes, "file:///bmd_draw.swf");

        let hash150 = "";
        let lastPacket: Uint8Array | null = null;
        for (let f = 0; f < 240; f++) {
            const evs: ReplayInputEvent[] =
                f === 10
                    ? [{ kind: "mouse_move", x: 50, y: 60, playerId: 2 }]
                    : [];
            const pkt = rec.stepFrame(evs, { render: f === 149 || f === 239 });
            if (pkt) {
                lastPacket = pkt;
            }
            if (f === 149) {
                hash150 = rec.getLogicalStateHash();
            }
        }
        assert.ok(lastPacket !== null);
        const decodedPkt = decodeFramePacket(lastPacket);
        assert.strictEqual(decodedPkt.frameIndex, 240);

        const replayBlob = await rec.exportReplay();
        const player = new DeterministicController();
        player.configureDeterminism(cfg);
        await player.loadSwf(swfBytes, "file:///bmd_draw.swf");
        const header = await player.loadReplay(replayBlob);

        assert.strictEqual(header.checkpoint_count, 4);
        assert.strictEqual(
            header.metadata_json,
            JSON.stringify({ mode: "ranked", players: ["p1", "p2"] }),
        );
        assert.strictEqual(header.stamped_events?.[0]?.player_id, 2);

        // Seek to frame 150 -> must jump to frame 120 checkpoint and step only 30 frames!
        await player.seekReplay(150);
        assert.strictEqual(player.frameIndex, 150);
        assert.strictEqual(player.getReplayState().lastSeekUsedCheckpoint, true);
        assert.strictEqual(player.getLogicalStateHash(), hash150);

        // Seek to frame 30 (before first checkpoint at 60) -> transparent frame-0 path
        await player.seekReplay(30);
        assert.strictEqual(player.frameIndex, 30);
        assert.strictEqual(player.getReplayState().lastSeekUsedCheckpoint, false);

        // Rollback with rollbackSnapshotInterval = 4 on non-multiple targetFrame (114)
        const truth = new DeterministicController();
        const live = new DeterministicController();
        truth.configureDeterminism(cfg);
        live.configureDeterminism(cfg);
        await truth.loadSwf(swfBytes, "file:///bmd_draw.swf");
        await live.loadSwf(swfBytes, "file:///bmd_draw.swf");
        live.enableRollbackBuffer(20, 4);

        const realClick: ReplayInputEvent[] = [
            { kind: "mouse_down", x: 40, y: 40, button: 0, playerId: 1 },
        ];
        for (let f = 0; f < 120; f++) {
            const render = f === 119;
            if (f === 114) {
                truth.stepFrame(realClick, { render });
                live.stepFrame([], { render });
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
        assert.strictEqual(live.getStateHash(), truth.getStateHash());

        rec.destroy();
        player.destroy();
        truth.destroy();
        live.destroy();
    });

    it("pure-JS RFRP/RFSS export allocates zero WASM heap pages and matches Rust decoders", async function () {
        this.timeout(30_000);
        const loader = makeNodeWasmLoader();
        if (!loader) {
            this.skip();
            return;
        }
        const swfPath = path.resolve(
            __dirname,
            "../../../../tests/tests/swfs/avm1/mouse_events/test.swf",
        );
        if (!fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));
        const ctrl = new DeterministicController();
        ctrl.configureDeterminism({
            seed: 424_242n,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 60,
            replayMetadata: { tag: "zero-wasm-alloc" },
            wasmLoader: loader,
        });
        await ctrl.loadSwf(swfBytes, "file:///mouse_events.swf");
        for (let f = 0; f < 120; f++) {
            const evs: ReplayInputEvent[] =
                f === 15
                    ? [{ kind: "mouse_move", x: 75, y: 80, playerId: 2 }]
                    : [];
            ctrl.stepFrame(evs, { render: f === 119 });
        }

        const save1 = await ctrl.saveStateDelta();
        const hashAfterSave1 = ctrl.getStateHash();

        const logicalHex = ctrl.getLogicalStateHash();
        assert.strictEqual(logicalHex.length, 16);
        assert.strictEqual(
            ctrl.getStateHash(),
            hashAfterSave1,
            "getLogicalStateHash() must not allocate in or dirty WASM linear memory",
        );

        ctrl.captureReplayCheckpoint();
        const rpWithCp = await ctrl.exportReplay();
        assert.strictEqual(
            ctrl.getStateHash(),
            hashAfterSave1,
            "exportReplay() with checkpoints must not dirty WASM linear memory",
        );

        const save2 = await ctrl.saveStateDelta();
        assert.strictEqual(
            ctrl.getStateHash(),
            hashAfterSave1,
            "Repeated saveStateDelta() must not dirty WASM linear memory",
        );
        assert.strictEqual(
            save2.byteLength,
            save1.byteLength,
            "Save state size must not bloat after exportReplay() with checkpoints",
        );
        assert.ok(
            save2.byteLength < 512 * 1024,
            `Expected compact save state (<512 KB), got ${save2.byteLength} bytes`,
        );

        // Verify Rust RFRP/RFSS decoders accept pure-JS encoded blobs bit-for-bit
        const verifierBinding = await loader();
        const rustReplay = JSON.parse(
            verifierBinding.decode_replay_blob(rpWithCp),
        ) as {
            checkpoint_count: number;
            metadata_json?: string | null;
            stamped_events?: Array<{ player_id: number }>;
            total_frames: number;
        };
        assert.strictEqual(rustReplay.total_frames, 120);
        assert.strictEqual(rustReplay.checkpoint_count, 1);
        assert.strictEqual(
            rustReplay.metadata_json,
            JSON.stringify({ tag: "zero-wasm-alloc" }),
        );
        assert.strictEqual(rustReplay.stamped_events?.[0]?.player_id, 2);

        const rustSaveHeader = JSON.parse(
            verifierBinding.decode_save_state_header(save2),
        ) as {
            frame_index: number;
            has_canonical_recipe: boolean;
            has_page_delta: boolean;
            state_hash: string;
        };
        assert.strictEqual(rustSaveHeader.frame_index, 120);
        assert.strictEqual(rustSaveHeader.has_canonical_recipe, true);
        assert.strictEqual(rustSaveHeader.has_page_delta, true);
        assert.strictEqual(rustSaveHeader.state_hash, hashAfterSave1);

        ctrl.destroy();
    });

    it("unpremultiplyRgba converts premultiplied Ruffle pixels cleanly to straight RGBA", () => {
        const premul = new Uint8Array([
            255, 128, 64, 255,
            0, 0, 0, 0,
            64, 32, 0, 128,
        ]);
        const straight = unpremultiplyRgba(premul);
        assert.deepStrictEqual(Array.from(straight.slice(0, 4)), [255, 128, 64, 255]);
        assert.deepStrictEqual(Array.from(straight.slice(4, 8)), [0, 0, 0, 0]);
        assert.ok(Math.abs(straight[8]! - 128) <= 1);
        assert.ok(Math.abs(straight[9]! - 64) <= 1);
        assert.strictEqual(straight[10], 0);
        assert.strictEqual(straight[11], 128);
    });

    it("CanvasAudioBridge suppresses stencil mask teardown commands between deactivate_mask and pop_mask", () => {
        const writeU32 = (arr: number[], v: number) => {
            const b = new ArrayBuffer(4);
            new DataView(b).setUint32(0, v, true);
            arr.push(...new Uint8Array(b));
        };
        const writeF32 = (arr: number[], v: number) => {
            const b = new ArrayBuffer(4);
            new DataView(b).setFloat32(0, v, true);
            arr.push(...new Uint8Array(b));
        };
        const writeDrawRect = (
            arr: number[],
            r: number,
            g: number,
            b: number,
            a: number,
        ) => {
            arr.push(2);
            arr.push(r, g, b, a);
            writeF32(arr, 10);
            writeF32(arr, 0);
            writeF32(arr, 0);
            writeF32(arr, 10);
            writeF32(arr, 0);
            writeF32(arr, 0);
        };

        const cmdBytes: number[] = [];
        writeU32(cmdBytes, 7);
        cmdBytes.push(5); // push_mask
        writeDrawRect(cmdBytes, 0, 0, 255, 255); // mask geometry
        cmdBytes.push(6); // activate_mask
        writeDrawRect(cmdBytes, 255, 0, 0, 255); // masked content
        cmdBytes.push(7); // deactivate_mask
        writeDrawRect(cmdBytes, 0, 0, 255, 255); // stencil clear (must be suppressed!)
        cmdBytes.push(8); // pop_mask

        const pkt: number[] = [0x52, 0x46, 0x44, 0x32];
        writeU32(pkt, 100);
        writeU32(pkt, 100);
        pkt.push(255, 255, 255, 255);
        writeU32(pkt, 1);
        writeU32(pkt, 0);
        writeU32(pkt, 0);
        writeU32(pkt, 0);
        writeU32(pkt, 0);
        writeU32(pkt, 0);
        writeU32(pkt, 0);
        writeU32(pkt, 0);
        writeU32(pkt, 0);
        writeU32(pkt, cmdBytes.length);
        pkt.push(...cmdBytes);
        writeU32(pkt, 0);

        const calls: string[] = [];
        const fillColors: string[] = [];
        const fakeCtx = {
            fillStyle: "",
            strokeStyle: "",
            globalAlpha: 1,
            globalCompositeOperation: "source-over",
            save: () => calls.push("save"),
            restore: () => calls.push("restore"),
            setTransform: () => {},
            transform: () => {},
            beginPath: () => calls.push("beginPath"),
            rect: () => calls.push("rect"),
            clip: (rule?: string) => calls.push(`clip:${rule ?? ""}`),
            fillRect: () => {
                calls.push("fillRect");
                fillColors.push(fakeCtx.fillStyle);
            },
        };
        const fakeCanvas = {
            width: 100,
            height: 100,
            getContext: () => fakeCtx,
            addEventListener: () => {},
            removeEventListener: () => {},
            getBoundingClientRect: () => ({ left: 0, top: 0, width: 100, height: 100 }),
        } as unknown as HTMLCanvasElement;

        const bridge = new CanvasAudioBridge();
        bridge.attachCanvas(fakeCanvas, () => {});
        bridge.presentPacket(new Uint8Array(pkt));

        assert.deepStrictEqual(fillColors, [
            "rgba(255,255,255,1)",
            "rgba(255,0,0,1)",
        ]);
        assert.ok(calls.includes("rect"));
        assert.ok(calls.includes("clip:nonzero"));
        bridge.destroy();
    });

    it("hardens gzipDecompress, decodeFramePacket, parseReplayEnvelope, and applyPageDeltaToWasmMemory against malformed inputs", async () => {
        const zeros = new Uint8Array(32 * 1024);
        const gz = await gzipCompress(zeros);
        await assert.rejects(
            () => gzipDecompress(gz, 1024),
            /exceeds limit/i,
        );

        const badCount = new Uint8Array(44);
        badCount.set([0x52, 0x46, 0x44, 0x32], 0);
        new DataView(badCount.buffer).setUint32(36, 0x7fff_ffff, true);
        assert.throws(() => decodeFramePacket(badCount), /out of bounds/i);

        const mem = new WebAssembly.Memory({ initial: 1 });
        const badDelta = new Uint8Array(16);
        const dv = new DataView(badDelta.buffer);
        dv.setUint32(0, 512 * 1024 * 1024, true);
        dv.setUint32(4, 0, true);
        assert.throws(
            () => applyPageDeltaToWasmMemory(new Uint8Array(65536), badDelta, mem),
            /exceeds limit/i,
        );

        assert.throws(
            () => parseSaveStateEnvelope(new Uint8Array([0x52, 0x46, 0x53, 0x53, 1, 0, 5])),
            /EOF|Truncated/i,
        );
        await assert.rejects(
            () => parseReplayEnvelope(new Uint8Array([0x52, 0x46, 0x52, 0x50, 1, 0, 0x00])),
            /.+/,
        );
    });

    it("loadStateDelta reconciles differing T0 seed/epoch/fps and rejects asymmetric asset manifests", async function () {
        this.timeout(60_000);
        const loader = makeNodeWasmLoader();
        const swfPath = path.join(
            repoRoot,
            "tests/tests/swfs/avm1/mouse_events/test.swf",
        );
        if (!loader || !fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));

        const ctrlA = new DeterministicController();
        ctrlA.configureDeterminism({
            seed: 111n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: loader,
        });
        await ctrlA.loadSwf(swfBytes, "file:///mouse.swf");
        for (let f = 0; f < 40; f++) {
            const evs: ReplayInputEvent[] =
                f === 10 ? [{ kind: "mouse_move", x: 55, y: 66 }] : [];
            ctrlA.stepFrame(evs, { render: f === 39 });
        }
        const saveA = await ctrlA.saveStateDelta();
        const hashA40 = ctrlA.getStateHash();
        const logA40 = ctrlA.getLogicalStateHash();
        for (let f = 40; f < 70; f++) {
            ctrlA.stepFrame([], { render: f === 69 });
        }
        const hashA70 = ctrlA.getStateHash();
        const logA70 = ctrlA.getLogicalStateHash();

        const ctrlB = new DeterministicController();
        ctrlB.configureDeterminism({
            seed: 999_999n,
            startEpochMs: 1_850_000_000_000,
            fixedFps: 30,
            wasmLoader: loader,
        });
        await ctrlB.loadSwf(swfBytes, "file:///mouse.swf");
        const res = await ctrlB.loadStateDelta(saveA);
        assert.strictEqual(res.mode, "fast-delta");
        assert.strictEqual(res.frameIndex, 40);
        assert.strictEqual(ctrlB.getStateHash(), hashA40);
        assert.strictEqual(ctrlB.getLogicalStateHash(), logA40);

        const reSaveB = await ctrlB.saveStateDelta();
        const reParsed = parseSaveStateEnvelope(reSaveB).header;
        assert.strictEqual(reParsed.seed_lo, 111);
        assert.strictEqual(reParsed.start_epoch_ms, 1_700_000_000_000);
        assert.strictEqual(reParsed.fixed_fps, 60);

        for (let f = 40; f < 70; f++) {
            ctrlB.stepFrame([], { render: f === 69 });
        }
        assert.strictEqual(ctrlB.getStateHash(), hashA70);
        assert.strictEqual(ctrlB.getLogicalStateHash(), logA70);

        const ctrlAssets = new DeterministicController();
        ctrlAssets.configureDeterminism({
            seed: 111n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            virtualAssets: { "level1.bin": new Uint8Array([1, 2, 3]) },
            wasmLoader: loader,
        });
        await ctrlAssets.loadSwf(swfBytes, "file:///mouse.swf");
        await assert.rejects(
            () => ctrlAssets.loadStateDelta(saveA),
            /asset manifest mismatch/i,
        );

        ctrlA.destroy();
        ctrlB.destroy();
        ctrlAssets.destroy();
    });

    it("rollbackAndResimulate re-syncs host resources cleanly (including targetFrame === currentFrame)", async function () {
        this.timeout(60_000);
        const loader = makeNodeWasmLoader();
        const swfPath = path.join(
            repoRoot,
            "tests/tests/swfs/avm2/bitmapdata_draw/test.swf",
        );
        if (!loader || !fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));

        const ctrl = new DeterministicController();
        ctrl.configureDeterminism({
            seed: 31_337n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 30,
            wasmLoader: loader,
        });
        await ctrl.loadSwf(swfBytes, "file:///bmp.swf");
        ctrl.enableRollbackBuffer(20, 1);

        for (let f = 0; f < 25; f++) {
            ctrl.stepFrame([], { render: f === 24 });
        }
        const hashBefore = ctrl.getStateHash();
        const logBefore = ctrl.getLogicalStateHash();

        await ctrl.rollbackAndResimulate(25, {});
        assert.strictEqual(ctrl.getStateHash(), hashBefore);
        assert.strictEqual(ctrl.getLogicalStateHash(), logBefore);

        await ctrl.rollbackAndResimulate(15, {});
        assert.strictEqual(ctrl.getStateHash(), hashBefore);
        assert.strictEqual(ctrl.getLogicalStateHash(), logBefore);
        const counts = ctrl.canvasBridge.resourceCounts;
        assert.ok(
            counts.shapes > 0 || counts.bitmaps > 0,
            `Expected re-synced canvas resources after rollback, got ${JSON.stringify(counts)}`,
        );

        ctrl.destroy();
    });

    it("persists non-empty .sol SharedObjects across fast-delta restore and decodeSaveStateSols", async function () {
        this.timeout(60_000);
        const loader = makeNodeWasmLoader();
        const swfPath = path.join(
            repoRoot,
            "tests/tests/swfs/avm1/shared_object/test.swf",
        );
        if (!loader || !fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));
        const initialSols: Array<[string, number[]]> = [
            ["game/slot1", [0x00, 0xbf, 0x01, 0x02, 0x03, 0x04]],
        ];

        const ctrlA = new DeterministicController();
        ctrlA.configureDeterminism({
            seed: 7_777n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 30,
            wasmLoader: loader,
        });
        await ctrlA.loadSwf(swfBytes, "file:///sol.swf", initialSols);
        for (let f = 0; f < 20; f++) {
            ctrlA.stepFrame([], { render: f === 19 });
        }
        const save = await ctrlA.saveStateDelta();
        const hashA = ctrlA.getStateHash();
        const logA = ctrlA.getLogicalStateHash();

        const parsed = parseSaveStateEnvelope(save);
        assert.ok(parsed.solsGz !== null, "Expected Layer 3 solsGz in RFSS");
        const sols = await decodeSaveStateSols(parsed.solsGz!);
        assert.ok(sols.length >= 1, `Expected >= 1 SOL entry, got ${sols.length}`);

        const ctrlB = new DeterministicController();
        ctrlB.configureDeterminism({
            seed: 7_777n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 30,
            wasmLoader: loader,
        });
        await ctrlB.loadSwf(swfBytes, "file:///sol.swf", []);
        const fastRes = await ctrlB.loadStateDelta(save);
        assert.strictEqual(fastRes.mode, "fast-delta");
        assert.strictEqual(ctrlB.getStateHash(), hashA);
        assert.strictEqual(ctrlB.getLogicalStateHash(), logA);

        ctrlA.destroy();
        ctrlB.destroy();
    });

    it("derives content-hashed wasmBuildId and detects baseline_t0_hash mismatch via Layer 1 fallback", async function () {
        this.timeout(60_000);
        const id1 = await computeWasmBuildIdFromBytes(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0]));
        const id2 = await computeWasmBuildIdFromBytes(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 1]));
        assert.match(id1, /^ruffle-det-vm-[0-9a-f]{16}$/);
        assert.match(id2, /^ruffle-det-vm-[0-9a-f]{16}$/);
        assert.notStrictEqual(id1, id2);

        const loader = makeNodeWasmLoader();
        const swfPath = path.join(repoRoot, "tests/tests/swfs/avm1/movieclip_state_values/test.swf");
        if (!loader || !fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));
        const ctrl = new DeterministicController();
        ctrl.configureDeterminism({
            seed: 4242n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: loader,
        });
        await ctrl.loadSwf(swfBytes, "file:///t0guard.swf");
        assert.match(ctrl.wasmBuildId, /^ruffle-det-vm-[0-9a-f]{16}$/);

        for (let f = 0; f < 25; f++) {
            ctrl.stepFrame(sampleInputs(f), { render: f === 24 });
        }
        const save = await ctrl.saveStateDelta();
        const expectedLog = ctrl.getLogicalStateHash();
        const parsed = parseSaveStateEnvelope(save);
        assert.ok(parsed.header.baseline_t0_hash, "Expected baseline_t0_hash TLV in RFSS");
        assert.strictEqual(parsed.header.wasm_build_id, ctrl.wasmBuildId);

        // Re-encode with the SAME wasm_build_id and state_hash, but a tampered baseline_t0_hash
        // (simulates an unmodified-page T0 layout shift across builds).
        const tampered = await encodeSaveStateEnvelope({
            wasmBuildId: parsed.header.wasm_build_id,
            ruffleCommit: parsed.header.ruffle_commit,
            swfSha256Hex: parsed.header.swf_sha256,
            frameIndex: parsed.header.frame_index,
            seed: 4242n,
            startEpochMs: parsed.header.start_epoch_ms,
            fixedFps: parsed.header.fixed_fps,
            rawMemLen: parsed.header.raw_mem_len,
            stateHash: BigInt("0x" + parsed.header.state_hash),
            canonicalRecipe: parsed.canonicalRecipe!,
            pageDeltaGz: parsed.pageDeltaGz,
            sols: [],
            baselineT0Hash: hashBaselineT0(new Uint8Array([1, 2, 3, 4])),
        });

        const res = await ctrl.loadStateDelta(tampered);
        assert.strictEqual(
            res.mode,
            "cross-version-recipe",
            "baseline_t0_hash mismatch must trigger Layer 1 cross-version fallback",
        );
        assert.strictEqual(ctrl.getLogicalStateHash(), expectedLog);
        ctrl.destroy();
    });

    it("maps browser PointerEvent mouse buttons 0=Left, 1=Middle, 2=Right without swapping", () => {
        const listeners = new Map<string, EventListener>();
        const fakeCanvas = {
            width: 550,
            height: 400,
            getContext: () => null,
            getBoundingClientRect: () => ({ left: 0, top: 0, width: 550, height: 400 }),
            addEventListener: (type: string, fn: EventListener) => {
                listeners.set(type, fn);
            },
            removeEventListener: (type: string) => {
                listeners.delete(type);
            },
        } as unknown as HTMLCanvasElement;

        const captured: ReplayInputEvent[] = [];
        const bridge = new CanvasAudioBridge();
        bridge.attachCanvas(fakeCanvas, (ev) => captured.push(ev));

        const down = listeners.get("pointerdown");
        const up = listeners.get("pointerup");
        assert.ok(down && up, "Expected pointerdown and pointerup listeners");

        for (const btn of [0, 1, 2, 4]) {
            down!({ clientX: 50, clientY: 60, button: btn } as unknown as Event);
            up!({ clientX: 50, clientY: 60, button: btn } as unknown as Event);
        }

        const buttons = captured.map((e) =>
            e.kind === "mouse_down" || e.kind === "mouse_up" ? e.button : -1,
        );
        assert.deepStrictEqual(buttons, [0, 0, 1, 1, 2, 2, 255, 255]);
        bridge.destroy();
    });

    it("wires play(), pause(), playReplay(), volume, and clears replay state on loadStateDelta()", async function () {
        this.timeout(60_000);
        const loader = makeNodeWasmLoader();
        const swfPath = path.join(repoRoot, "tests/tests/swfs/avm1/movieclip_state_values/test.swf");
        if (!loader || !fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));

        // Mock rAF + performance.now to deterministically drive startLiveLoop() in Node
        const origRaf = globalThis.requestAnimationFrame;
        const origCancel = globalThis.cancelAnimationFrame;
        const origPerfNow = performance.now.bind(performance);
        let fakeNow = 1000;
        let nextRafId = 1;
        const rafQueue = new Map<number, FrameRequestCallback>();
        globalThis.requestAnimationFrame = ((cb: FrameRequestCallback) => {
            const id = nextRafId++;
            rafQueue.set(id, cb);
            return id;
        }) as typeof requestAnimationFrame;
        globalThis.cancelAnimationFrame = ((id: number) => {
            rafQueue.delete(id);
        }) as typeof cancelAnimationFrame;
        performance.now = () => fakeNow;

        const pumpRaf = (deltaMs: number) => {
            fakeNow += deltaMs;
            const entries = Array.from(rafQueue.entries());
            rafQueue.clear();
            for (const [, cb] of entries) {
                cb(fakeNow);
            }
        };

        const ctrl = new DeterministicController();
        try {
            ctrl.configureDeterminism({
                seed: 8888n,
                startEpochMs: 1_700_000_000_000,
                fixedFps: 60,
                wasmLoader: loader,
            });
            await ctrl.loadSwf(swfBytes, "file:///live_loop.swf");

            // Volume getter/setter
            ctrl.volume = 0.35;
            assert.strictEqual(ctrl.volume, 0.35);

            // Live play() / pause()
            assert.strictEqual(ctrl.isPlaying, false);
            ctrl.play();
            assert.strictEqual(ctrl.isPlaying, true);
            pumpRaf(50); // ~3 frames at 60 fps
            const afterLive = ctrl.getFrameIndex();
            assert.ok(afterLive >= 2, `Expected live loop to advance frames, got ${afterLive}`);
            ctrl.pause();
            assert.strictEqual(ctrl.isPlaying, false);
            pumpRaf(50);
            assert.strictEqual(ctrl.getFrameIndex(), afterLive, "pause() must stop advancing frames");

            // Save state at current frame, export replay, load replay, and playReplay()
            const save = await ctrl.saveStateDelta();
            const replay = await ctrl.exportReplay();
            await ctrl.loadReplay(replay);
            assert.strictEqual(ctrl.getReplayState().loaded, true);
            assert.strictEqual(ctrl.getFrameIndex(), 0);

            ctrl.playReplay();
            assert.strictEqual(ctrl.getReplayState().playing, true);
            assert.strictEqual(ctrl.isPlaying, true);
            pumpRaf(40);
            assert.ok(ctrl.getFrameIndex() >= 2, "playReplay() must auto-start the rAF loop");

            // Loading a save state MUST clear stale replay state
            await ctrl.loadStateDelta(save);
            const rs = ctrl.getReplayState();
            assert.strictEqual(rs.loaded, false);
            assert.strictEqual(rs.playing, false);
            await assert.rejects(() => ctrl.seekReplay(1), /No replay loaded/);
            ctrl.pause();
        } finally {
            ctrl.destroy();
            globalThis.requestAnimationFrame = origRaf;
            globalThis.cancelAnimationFrame = origCancel;
            performance.now = origPerfNow;
        }
    });

    it("keeps saveStateDelta() WASM RAM hash zero-dirty with multiple non-empty .sol files and encodes exact sol_count", async function () {
        this.timeout(60_000);
        const loader = makeNodeWasmLoader();
        const swfPath = path.join(repoRoot, "tests/tests/swfs/avm1/shared_object/test.swf");
        if (!loader || !fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));
        const initialSols: Array<[string, number[]]> = [
            ["game/slot1", [0x00, 0xbf, 0x01, 0x02]],
            ["game/slot2", [0x00, 0xbf, 0x03, 0x04, 0x05]],
        ];

        const ctrl = new DeterministicController();
        ctrl.configureDeterminism({
            seed: 5150n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 30,
            wasmLoader: loader,
        });
        await ctrl.loadSwf(swfBytes, "file:///multi_sol.swf", initialSols);
        for (let f = 0; f < 10; f++) {
            ctrl.stepFrame([], { render: f === 9 });
        }

        const save1 = await ctrl.saveStateDelta();
        const hashAfterSave1 = ctrl.getStateHash();
        const parsed1 = parseSaveStateEnvelope(save1);
        assert.strictEqual(
            hashAfterSave1,
            parsed1.header.state_hash,
            "export_sols_json() must not leave dirty WASM pages after saveStateDelta()",
        );
        assert.ok(
            parsed1.header.sol_count >= 2,
            `Expected exact sol_count >= 2 via TLV 0x0005, got ${parsed1.header.sol_count}`,
        );

        const save2 = await ctrl.saveStateDelta();
        assert.strictEqual(
            ctrl.getStateHash(),
            hashAfterSave1,
            "Repeated saveStateDelta() with non-empty .sol must remain idempotent",
        );
        assert.strictEqual(parseSaveStateEnvelope(save2).header.state_hash, hashAfterSave1);
        ctrl.destroy();
    });

    it("validates checkpoint integrity in seekReplay(), preserves RAM parity, and falls back on corrupt checkpoint", async function () {
        this.timeout(60_000);
        const loader = makeNodeWasmLoader();
        const swfPath = path.join(repoRoot, "tests/tests/swfs/avm1/movieclip_state_values/test.swf");
        if (!loader || !fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));
        const ctrl = new DeterministicController();
        ctrl.configureDeterminism({
            seed: 6060n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: loader,
        });
        await ctrl.loadSwf(swfBytes, "file:///cp_integrity.swf");
        for (let f = 0; f < 40; f++) {
            ctrl.stepFrame(sampleInputs(f), { render: f === 39 });
            if (f === 19) {
                ctrl.captureReplayCheckpoint();
            }
        }
        const cpSaveAt20 = await (async () => {
            const rp = await ctrl.exportReplay();
            return rp;
        })();
        const expectedLog40 = ctrl.getLogicalStateHash();
        const expectedState40 = ctrl.getStateHash();

        // 1. Valid checkpoint seek to exact checkpoint frame (20) and past it (40) preserves RAM hash!
        await ctrl.loadReplay(cpSaveAt20);
        await ctrl.seekReplay(40);
        assert.strictEqual(ctrl.getReplayState().lastSeekUsedCheckpoint, true);
        assert.strictEqual(ctrl.getLogicalStateHash(), expectedLog40);
        assert.strictEqual(
            ctrl.getStateHash(),
            expectedState40,
            "Checkpoint-accelerated seekReplay() must preserve exact getStateHash() RAM parity",
        );

        // 2. Corrupt/truncated checkpoint delta (< 8 bytes) falls back cleanly to Layer 1 rebuild!
        const parsedRp = await parseReplayEnvelope(cpSaveAt20);
        const badTruncatedRp = await encodeReplayEnvelope({
            wasmBuildId: parsedRp.header.wasm_build_id,
            ruffleCommit: parsedRp.header.ruffle_commit,
            swfSha256Hex: parsedRp.header.swf_sha256,
            seed: 6060n,
            startEpochMs: parsedRp.header.start_epoch_ms,
            fixedFps: parsedRp.header.fixed_fps,
            totalFrames: parsedRp.header.total_frames,
            initialSols: parsedRp.header.initial_sols,
            checkpoints: [
                {
                    frameIndex: 20,
                    stateHash: BigInt("0x" + parsedRp.header.checkpoints![0]!.state_hash),
                    pageDeltaGz: await gzipCompress(new Uint8Array([1, 2, 3])),
                },
            ],
            events: parsedRp.header.stamped_events ?? [],
        });
        await ctrl.loadReplay(badTruncatedRp);
        await ctrl.seekReplay(40);
        assert.strictEqual(ctrl.getReplayState().lastSeekUsedCheckpoint, false);
        assert.strictEqual(ctrl.getLogicalStateHash(), expectedLog40);

        // 3. Tampered checkpoint state_hash falls back cleanly to Layer 1 rebuild!
        const badHashRp = await encodeReplayEnvelope({
            wasmBuildId: parsedRp.header.wasm_build_id,
            ruffleCommit: parsedRp.header.ruffle_commit,
            swfSha256Hex: parsedRp.header.swf_sha256,
            seed: 6060n,
            startEpochMs: parsedRp.header.start_epoch_ms,
            fixedFps: parsedRp.header.fixed_fps,
            totalFrames: parsedRp.header.total_frames,
            initialSols: parsedRp.header.initial_sols,
            checkpoints: [
                {
                    frameIndex: 20,
                    stateHash: 0xdead_beef_cafe_baben,
                    pageDeltaGz: parsedRp.checkpointDeltasGz[0]!,
                },
            ],
            events: parsedRp.header.stamped_events ?? [],
        });
        await ctrl.loadReplay(badHashRp);
        await ctrl.seekReplay(40);
        assert.strictEqual(ctrl.getReplayState().lastSeekUsedCheckpoint, false);
        assert.strictEqual(ctrl.getLogicalStateHash(), expectedLog40);
        ctrl.destroy();
    });

    it("leaves live VM uncorrupted if recipe-less loadStateDelta() fails integrity check", async function () {
        this.timeout(60_000);
        const loader = makeNodeWasmLoader();
        const swfPath = path.join(repoRoot, "tests/tests/swfs/avm1/movieclip_state_values/test.swf");
        if (!loader || !fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));
        const ctrl = new DeterministicController();
        ctrl.configureDeterminism({
            seed: 9191n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: loader,
        });
        await ctrl.loadSwf(swfBytes, "file:///atomic_fail.swf");
        for (let f = 0; f < 15; f++) {
            ctrl.stepFrame(sampleInputs(f), { render: f === 14 });
        }
        const validSave = await ctrl.saveStateDelta();
        const parsed = parseSaveStateEnvelope(validSave);

        // Advance further to frame 25 before attempting a corrupt recipe-less restore
        for (let f = 15; f < 25; f++) {
            ctrl.stepFrame(sampleInputs(f), { render: f === 24 });
        }
        const frameBefore = ctrl.getFrameIndex();
        const stateBefore = ctrl.getStateHash();
        const logBefore = ctrl.getLogicalStateHash();

        const corruptNoRecipe = await encodeSaveStateEnvelope({
            wasmBuildId: parsed.header.wasm_build_id,
            ruffleCommit: parsed.header.ruffle_commit,
            swfSha256Hex: parsed.header.swf_sha256,
            frameIndex: parsed.header.frame_index,
            seed: 9191n,
            startEpochMs: parsed.header.start_epoch_ms,
            fixedFps: parsed.header.fixed_fps,
            rawMemLen: parsed.header.raw_mem_len,
            stateHash: 0x1111_2222_3333_4444n, // deliberately wrong hash!
            canonicalRecipe: new Uint8Array(0),
            pageDeltaGz: parsed.pageDeltaGz,
            sols: [],
        });

        await assert.rejects(
            () => ctrl.loadStateDelta(corruptNoRecipe),
            /integrity mismatch/,
        );
        assert.strictEqual(ctrl.getFrameIndex(), frameBefore);
        assert.strictEqual(ctrl.getStateHash(), stateBefore);
        assert.strictEqual(ctrl.getLogicalStateHash(), logBefore);
        // Stepping forward still works cleanly without traps
        ctrl.stepFrame([], { render: true });
        assert.strictEqual(ctrl.getFrameIndex(), frameBefore + 1);
        ctrl.destroy();
    });

    it("handles repeated current-frame rollback, fractional targetFrame, and renderIntermediate parity", async function () {
        this.timeout(60_000);
        const loader = makeNodeWasmLoader();
        const swfPath = path.join(repoRoot, "tests/tests/swfs/avm1/movieclip_state_values/test.swf");
        if (!loader || !fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));

        const ref = new DeterministicController();
        const peer = new DeterministicController();
        for (const c of [ref, peer]) {
            c.configureDeterminism({
                seed: 31337n,
                startEpochMs: 1_700_000_000_000,
                fixedFps: 60,
                wasmLoader: loader,
            });
            await c.loadSwf(swfBytes, "file:///rb_edge.swf");
        }
        peer.enableRollbackBuffer(20, 1);

        // Step live with render: true on every frame
        const realInput: ReplayInputEvent[] = [
            { kind: "mouse_down", x: 64, y: 64, button: 0 },
        ];
        for (let f = 0; f < 20; f++) {
            ref.stepFrame(f === 12 ? realInput : [], { render: true });
            peer.stepFrame(
                f === 12 ? [{ kind: "mouse_move", x: 200, y: 200 }] : [],
                { render: true },
            );
        }

        // Fractional targetFrame (12.7 -> 12) + renderIntermediate: true matches live render: true RAM hash!
        await peer.rollbackAndResimulate(
            12.7,
            { 12: realInput },
            { renderIntermediate: true },
        );
        assert.strictEqual(peer.getLogicalStateHash(), ref.getLogicalStateHash());
        assert.strictEqual(peer.getStateHash(), ref.getStateHash());

        // Repeated rollback to currentFrame keeps the slot and preserves state hash
        const h = peer.getStateHash();
        await peer.rollbackAndResimulate(20, {});
        await peer.rollbackAndResimulate(20, {});
        assert.strictEqual(peer.getStateHash(), h);

        ref.destroy();
        peer.destroy();
    });

    it("sorts non-monotonic replay events in encodeReplayEnvelope() while preserving player_ids", async () => {
        const blob = await encodeReplayEnvelope({
            wasmBuildId: "ruffle-det-vm-0123456789abcdef",
            ruffleCommit: "test",
            swfSha256Hex: "ab".repeat(32),
            seed: 1n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            totalFrames: 20,
            initialSols: [],
            checkpoints: [],
            events: [
                { frame: 10, player_id: 2, event: { kind: "mouse_move", x: 10, y: 10 } },
                { frame: 5, player_id: 1, event: { kind: "mouse_move", x: 5, y: 5 } },
                { frame: 8, player_id: 3, event: { kind: "mouse_move", x: 8, y: 8 } },
            ],
        });
        const parsed = await parseReplayEnvelope(blob);
        assert.deepStrictEqual(
            parsed.header.stamped_events?.map((e) => [e.frame, e.player_id]),
            [
                [5, 1],
                [8, 3],
                [10, 2],
            ],
        );
    });

    it("evicts rejected WebAssembly.compile promises from compiledBytesCache", async function () {
        if (!fs.existsSync(detVmJsPath)) {
            this.skip();
            return;
        }
        clearDetVmModuleCache();
        const corruptWasm = new Uint8Array([0, 0, 0, 0]);
        const swf = new Uint8Array([0x46, 0x57, 0x53, 8, 0, 0, 0, 0]);
        const ctrl = new DeterministicController();
        ctrl.configureDeterminism({
            seed: 1n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            detVmModuleUrl: pathToFileURL(detVmJsPath).href,
            detVmWasmSource: corruptWasm,
        });
        await assert.rejects(() => ctrl.loadSwf(swf, "file:///bad.swf"));
        await Promise.resolve();
        const firstCount = getDetVmModuleCompileCount();
        // Second call with the same corrupt Uint8Array must NOT stick on the cached rejected promise
        await assert.rejects(() => ctrl.loadSwf(swf, "file:///bad.swf"));
        assert.strictEqual(
            getDetVmModuleCompileCount(),
            firstCount + 1,
            "Rejected compiledBytesCache entry must be evicted so retries re-attempt compilation",
        );
        ctrl.destroy();
    });

    it("serializes overlapping loadSwf() calls and gates startLiveLoop() rAF ticks during async ops", async function () {
        this.timeout(60_000);
        const baseLoader = makeNodeWasmLoader();
        const swfA = path.join(repoRoot, "tests/tests/swfs/avm1/movieclip_state_values/test.swf");
        const swfB = path.join(repoRoot, "tests/tests/swfs/avm1/mouse_events/test.swf");
        if (!baseLoader || !fs.existsSync(swfA) || !fs.existsSync(swfB)) {
            this.skip();
            return;
        }
        const bytesA = new Uint8Array(fs.readFileSync(swfA));
        const bytesB = new Uint8Array(fs.readFileSync(swfB));

        let loadSeq = 0;
        const delayedLoader = async () => {
            const seq = ++loadSeq;
            // Delay the first load longer than the second to prove #opQueue serialization
            await new Promise((r) => setTimeout(r, seq === 1 ? 40 : 5));
            return baseLoader();
        };

        const ctrl = new DeterministicController();
        ctrl.configureDeterminism({
            seed: 4242n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: delayedLoader,
        });

        // Fire two overlapping loadSwf() calls concurrently; neither may corrupt or destroy ctrl
        await Promise.all([
            ctrl.loadSwf(bytesA, "file:///a.swf"),
            ctrl.loadSwf(bytesB, "file:///b.swf"),
        ]);

        // Controller must remain alive and hold SWF B (second call)
        const refB = new DeterministicController();
        refB.configureDeterminism({
            seed: 4242n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: baseLoader,
        });
        await refB.loadSwf(bytesB, "file:///b.swf");
        assert.strictEqual(ctrl.swfSha256, refB.swfSha256);

        // Verify startLiveLoop() rAF ticks do NOT step VM while an async op is in flight
        const origRaf = globalThis.requestAnimationFrame;
        const origCancel = globalThis.cancelAnimationFrame;
        const rafCallbacks: Array<(now: number) => void> = [];
        let nextRafId = 1;
        globalThis.requestAnimationFrame = ((cb: (now: number) => void) => {
            rafCallbacks.push(cb);
            return nextRafId++;
        }) as typeof globalThis.requestAnimationFrame;
        globalThis.cancelAnimationFrame = (() => {
            rafCallbacks.length = 0;
        }) as typeof globalThis.cancelAnimationFrame;

        try {
            ctrl.stepFrame([], { render: true });
            // Prime snapshot compaction once so subsequent saveStateDelta() preserves exact stateHash too
            await ctrl.saveStateDelta();
            const frameBefore = ctrl.frameIndex;
            const hashBefore = ctrl.getStateHash();
            const logicalBefore = ctrl.getLogicalStateHash();
            ctrl.startLiveLoop();

            // Kick off an async saveStateDelta() and pump rAF both synchronously and mid-flight
            const savePromise = ctrl.saveStateDelta();
            const tick1 = rafCallbacks.shift();
            if (!tick1) {
                throw new Error("Expected scheduled rAF callback");
            }
            tick1(performance.now() + 50);
            assert.strictEqual(
                ctrl.frameIndex,
                frameBefore,
                "rAF tick must not step VM while saveStateDelta() is queued",
            );
            await Promise.resolve();
            const tick2 = rafCallbacks.shift();
            if (tick2) {
                tick2(performance.now() + 100);
            }
            assert.strictEqual(
                ctrl.frameIndex,
                frameBefore,
                "rAF tick must not step VM while saveStateDelta() is in flight",
            );
            const saveBlob = await savePromise;
            assert.ok(saveBlob.byteLength > 0);
            assert.strictEqual(ctrl.frameIndex, frameBefore);
            assert.strictEqual(ctrl.getStateHash(), hashBefore);
            assert.strictEqual(ctrl.getLogicalStateHash(), logicalBefore);
            ctrl.stopLiveLoop();
        } finally {
            globalThis.requestAnimationFrame = origRaf;
            globalThis.cancelAnimationFrame = origCancel;
        }

        refB.destroy();
        ctrl.destroy();
    });

    it("restorePriorLiveVm() recovers VM, host logs, and replay state when #bootFreshVm() throws mid-loadStateDelta()", async function () {
        this.timeout(60_000);
        const baseLoader = makeNodeWasmLoader();
        const swfPath = path.join(repoRoot, "tests/tests/swfs/avm1/movieclip_state_values/test.swf");
        if (!baseLoader || !fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));

        // Create a valid save state with a DIFFERENT seed (forces #bootFreshVm() during loadStateDelta)
        const other = new DeterministicController();
        other.configureDeterminism({
            seed: 9999n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: baseLoader,
        });
        await other.loadSwf(swfBytes, "file:///recover.swf");
        for (let f = 0; f < 8; f++) {
            other.stepFrame([], { render: f === 7 });
        }
        const diffSeedSave = await other.saveStateDelta();
        other.destroy();

        // Boot live controller with a loader that fails ONCE on the next call (mid-restore reboot)
        let failNextLoad = false;
        const flakyLoader = async () => {
            if (failNextLoad) {
                failNextLoad = false;
                throw new Error("Simulated transient WASM boot outage");
            }
            return baseLoader();
        };

        const live = new DeterministicController();
        live.configureDeterminism({
            seed: 1234n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: flakyLoader,
        });
        await live.loadSwf(swfBytes, "file:///recover.swf");
        for (let f = 0; f < 12; f++) {
            live.stepFrame(
                f === 5 ? [{ kind: "mouse_move", x: 40, y: 50 }] : [],
                { render: f === 11 },
            );
        }
        live.captureReplayCheckpoint();
        const replayBlob = await live.exportReplay();
        await live.loadReplay(replayBlob);
        await live.seekReplay(12);

        const hashBefore = live.getStateHash();
        const logicalBefore = live.getLogicalStateHash();
        const frameBefore = live.frameIndex;
        assert.strictEqual(live.getReplayState().loaded, true);

        // Trigger transient failure during loadStateDelta()'s #bootFreshVm() reboot
        failNextLoad = true;
        await assert.rejects(
            () => live.loadStateDelta(diffSeedSave),
            /Simulated transient WASM boot outage/,
            "Original restore error must not be masked by Deterministic VM not initialized",
        );

        // Prior live VM, RAM parity, and replay state must all be cleanly restored!
        assert.strictEqual(live.frameIndex, frameBefore);
        assert.strictEqual(live.getStateHash(), hashBefore);
        assert.strictEqual(live.getLogicalStateHash(), logicalBefore);
        assert.strictEqual(live.getReplayState().loaded, true);

        // Live controller must remain operable after failed restore
        live.takeOverReplay();
        live.stepFrame([], { render: true });
        assert.strictEqual(live.frameIndex, frameBefore + 1);
        live.destroy();
    });

    it("prunes stale future checkpoints on backward seekReplay() and avoids flashing intermediate checkpoint frame", async function () {
        this.timeout(60_000);
        const loader = makeNodeWasmLoader();
        const swfPath = path.join(repoRoot, "tests/tests/swfs/avm1/movieclip_state_values/test.swf");
        if (!loader || !fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));

        const ctrl = new DeterministicController();
        ctrl.configureDeterminism({
            seed: 5555n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            checkpointIntervalFrames: 10,
            wasmLoader: loader,
        });
        await ctrl.loadSwf(swfBytes, "file:///seek_prune.swf");
        for (let f = 0; f < 30; f++) {
            ctrl.stepFrame([], { render: f === 29 });
        }
        const replayBlob = await ctrl.exportReplay();
        const parsedOrig = await parseReplayEnvelope(replayBlob);
        assert.deepStrictEqual(
            (parsedOrig.header.checkpoints ?? []).map((c) => c.frame_index),
            [10, 20, 30],
        );

        // Load replay, seek to 25 (triggers checkpoint recording at 20), then seek BACK to 15
        await ctrl.loadReplay(replayBlob);
        await ctrl.seekReplay(25);
        ctrl.captureReplayCheckpoint(); // manual checkpoint at frame 25 on old branch

        const presentCalls: Array<{
            drawCanvas?: boolean | undefined;
            playAudio?: boolean | undefined;
        }> = [];
        const origPresent = ctrl.canvasBridge.presentPacket.bind(ctrl.canvasBridge);
        ctrl.canvasBridge.presentPacket = (pkt, opts) => {
            presentCalls.push(opts ?? {});
            return origPresent(pkt, opts);
        };

        await ctrl.seekReplay(15);
        assert.strictEqual(ctrl.frameIndex, 15);
        assert.strictEqual(ctrl.getReplayState().lastSeekUsedCheckpoint, true);
        // First presentPacket call is hydration at bestFrame=10 (< clamped=15): must NOT draw canvas or play audio
        assert.ok(presentCalls.length >= 2);
        assert.strictEqual(presentCalls[0]!.drawCanvas, false);
        assert.strictEqual(presentCalls[0]!.playAudio, false);

        // Diverge from frame 15 to frame 26 and exportReplay(): stale frame-25 checkpoint MUST be pruned
        ctrl.takeOverReplay();
        for (let f = 15; f < 26; f++) {
            ctrl.stepFrame(
                f === 16 ? [{ kind: "mouse_down", x: 20, y: 20, button: 0 }] : [],
                { render: f === 25 },
            );
        }
        const divergedBlob = await ctrl.exportReplay();
        const parsedDiverged = await parseReplayEnvelope(divergedBlob);
        assert.ok(
            !(parsedDiverged.header.checkpoints ?? []).some((c) => c.frame_index === 25),
            "Stale future checkpoint from abandoned timeline must be pruned after backward seekReplay()",
        );

        // Verify rePresentLastPacket() does NOT replay PCM audio (avoids audio stutter/echo)
        ctrl.stepFrame([], { render: true });
        presentCalls.length = 0;
        ctrl.canvasBridge.rePresentLastPacket();
        assert.strictEqual(presentCalls.length, 1);
        assert.strictEqual(presentCalls[0]!.playAudio, false);

        ctrl.destroy();
    });

    it("syncs and clears replayMetadata inside #rebuildToFrame() across replay loads", async function () {
        this.timeout(60_000);
        const loader = makeNodeWasmLoader();
        const swfPath = path.join(repoRoot, "tests/tests/swfs/avm1/movieclip_state_values/test.swf");
        if (!loader || !fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));

        const mkReplay = async (meta?: Record<string, unknown>) => {
            const c = new DeterministicController();
            c.configureDeterminism({
                seed: 777n,
                startEpochMs: 1_700_000_000_000,
                fixedFps: 60,
                ...(meta ? { replayMetadata: meta } : {}),
                wasmLoader: loader,
            });
            await c.loadSwf(swfBytes, "file:///meta.swf");
            c.stepFrame([], { render: true });
            const blob = await c.exportReplay();
            c.destroy();
            return blob;
        };

        const replayWithMeta = await mkReplay({ stage: "A", mode: "ranked" });
        const replayWithoutMeta = await mkReplay();

        const host = new DeterministicController();
        host.configureDeterminism({
            seed: 777n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: loader,
        });
        await host.loadSwf(swfBytes, "file:///meta.swf");

        await host.loadReplay(replayWithMeta);
        await host.seekReplay(1);
        const reExportA = await parseReplayEnvelope(await host.exportReplay());
        assert.deepStrictEqual(
            JSON.parse(reExportA.header.metadata_json ?? "{}"),
            { stage: "A", mode: "ranked" },
        );

        await host.loadReplay(replayWithoutMeta);
        await host.seekReplay(1);
        const reExportB = await parseReplayEnvelope(await host.exportReplay());
        assert.strictEqual(
            reExportB.header.metadata_json ?? null,
            null,
            "Loading a replay without metadata must clear prior replayMetadata",
        );
        host.destroy();
    });

    it("destroy() mid-loadSwf() does not corrupt detVmJsModulePool for another controller and blocks startLiveLoop()", async function () {
        this.timeout(60_000);
        const swfPath = path.join(repoRoot, "tests/tests/swfs/avm1/movieclip_state_values/test.swf");
        if (!fs.existsSync(detVmJsPath) || !fs.existsSync(detVmWasmPath) || !fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        clearDetVmModuleCache();
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));
        const wasmBytes = new Uint8Array(fs.readFileSync(detVmWasmPath));
        const moduleUrl = pathToFileURL(detVmJsPath).href;

        // Warm the pool with one controller that loads and destroys cleanly
        const seedCtrl = new DeterministicController();
        seedCtrl.configureDeterminism({
            seed: 100n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            detVmModuleUrl: moduleUrl,
            detVmWasmSource: wasmBytes,
        });
        await seedCtrl.loadSwf(swfBytes, "file:///pool_seed.swf");
        seedCtrl.destroy();

        // Start Controller A (pops the pooled module), then destroy A synchronously before loadSwf resolves
        const ctrlA = new DeterministicController();
        ctrlA.configureDeterminism({
            seed: 101n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            detVmModuleUrl: moduleUrl,
            detVmWasmSource: wasmBytes,
        });
        const loadA = ctrlA.loadSwf(swfBytes, "file:///pool_a.swf");
        ctrlA.destroy();

        // Immediately start Controller B while A's async teardown is still settling
        const ctrlB = new DeterministicController();
        ctrlB.configureDeterminism({
            seed: 102n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            detVmModuleUrl: moduleUrl,
            detVmWasmSource: wasmBytes,
        });
        const loadB = ctrlB.loadSwf(swfBytes, "file:///pool_b.swf");

        await assert.rejects(() => loadA, /destroyed/i);
        await loadB;

        // Controller B must be completely healthy and step deterministically
        ctrlB.stepFrame([], { render: true });
        assert.strictEqual(ctrlB.frameIndex, 1);
        assert.ok(ctrlB.getStateHash().length === 16);

        // P3: startLiveLoop() on a destroyed controller must NOT schedule rAF
        const origRaf = globalThis.requestAnimationFrame;
        let rafScheduled = 0;
        globalThis.requestAnimationFrame = ((_cb: (now: number) => void) => {
            rafScheduled++;
            return rafScheduled;
        }) as typeof globalThis.requestAnimationFrame;
        try {
            ctrlA.startLiveLoop();
            assert.strictEqual(rafScheduled, 0, "Destroyed controller must not schedule rAF");
        } finally {
            globalThis.requestAnimationFrame = origRaf;
        }

        ctrlB.destroy();
    });

    it("does not trigger false-positive reboots on 4 KB targetLen vs 64 KB WASM memory in loadStateDelta() and seekReplay()", async function () {
        this.timeout(60_000);
        const baseLoader = makeNodeWasmLoader();
        const swfPath = path.join(repoRoot, "tests/tests/swfs/avm1/movieclip_state_values/test.swf");
        if (!baseLoader || !fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));

        let bootCount = 0;
        let lastMemory: WebAssembly.Memory | null = null;
        const countingLoader = async () => {
            bootCount++;
            const b = await baseLoader();
            lastMemory = b.memory;
            return b;
        };

        const ctrl = new DeterministicController();
        ctrl.configureDeterminism({
            seed: 2025n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: countingLoader,
        });
        await ctrl.loadSwf(swfBytes, "file:///align.swf");
        assert.strictEqual(bootCount, 1);
        for (let f = 0; f < 5; f++) {
            ctrl.stepFrame([], { render: f === 4 });
        }

        // Grow WASM linear memory by 1 page (64 KB) and dirty only the first byte of the new
        // 64 KB page so `encodePageDeltaRaw()` produces `targetLen = oldLen + 4096` (not 64 KB-aligned).
        const mem = lastMemory!;
        const oldLen = mem.buffer.byteLength;
        mem.grow(1);
        new Uint8Array(mem.buffer)[oldLen] = 0x42;

        ctrl.captureReplayCheckpoint();
        const replayWithCp = await ctrl.exportReplay();
        const saveBlob = await ctrl.saveStateDelta();
        const expectedHash = ctrl.getStateHash();
        assert.strictEqual(bootCount, 1, "saveStateDelta() must not reboot");

        // Fast-path loadStateDelta() must NOT trigger a shrinking-memory or post-hydrate reboot
        const bootsBeforeLoad = bootCount;
        const loadRes = await ctrl.loadStateDelta(saveBlob);
        assert.strictEqual(loadRes.mode, "fast-delta");
        assert.strictEqual(ctrl.getStateHash(), expectedHash);
        assert.strictEqual(
            bootCount,
            bootsBeforeLoad,
            "4 KB-aligned targetLen inside same 64 KB WASM page must not trigger false-positive reboots",
        );

        // Same check on checkpoint-accelerated seekReplay()
        await ctrl.loadReplay(replayWithCp);
        await ctrl.seekReplay(5);
        const bootsBeforeSeek = bootCount;
        await ctrl.seekReplay(5);
        assert.strictEqual(ctrl.getReplayState().lastSeekUsedCheckpoint, true);
        assert.strictEqual(
            bootCount,
            bootsBeforeSeek,
            "Checkpoint seekReplay() with 4 KB-aligned targetLen must not trigger spurious reboots",
        );

        ctrl.destroy();
    });

    it("preserves #bridgeResourcesT0 across mid-session shrinking-memory reboots", async function () {
        this.timeout(60_000);
        const baseLoader = makeNodeWasmLoader();
        const swfPath = path.join(repoRoot, "tests/tests/swfs/avm1/movieclip_state_values/test.swf");
        if (!baseLoader || !fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));

        let lastMemory: WebAssembly.Memory | null = null;
        const trackingLoader = async () => {
            const b = await baseLoader();
            lastMemory = b.memory;
            return b;
        };

        const ctrl = new DeterministicController();
        ctrl.configureDeterminism({
            seed: 3030n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: trackingLoader,
        });
        await ctrl.loadSwf(swfBytes, "file:///t0_bridge.swf");
        assert.deepStrictEqual(ctrl.canvasBridge.resourceCounts, { shapes: 0, bitmaps: 0 });

        ctrl.enableRollbackBuffer(5, 10);
        for (let f = 0; f < 6; f++) {
            ctrl.stepFrame([], { render: true });
        }
        // Populate bridge resources at frame 6, then grow WASM memory to force a shrinking-memory reboot
        // when rolling back to frame 0 (T0 fallback)
        const grownBefore = lastMemory!.buffer.byteLength;
        lastMemory!.grow(2);
        assert.ok(lastMemory!.buffer.byteLength > grownBefore);

        // First rollback to frame 0 reboots via #captureMemoryBaseline() (must NOT save frame-6 bridge into #bridgeResourcesT0)
        await ctrl.rollbackAndResimulate(0, {});
        // Second rollback to frame 0 with no ring slots uses #bridgeResourcesT0 directly:
        // spy on restoreResources() to prove #bridgeResourcesT0 stayed clean ({ shapes: 0, bitmaps: 0 }).
        ctrl.stepFrame([], { render: true });
        lastMemory!.grow(2);
        const restoredSnapshots: Array<{ shapes: number; bitmaps: number }> = [];
        const origRestore = ctrl.canvasBridge.restoreResources.bind(ctrl.canvasBridge);
        ctrl.canvasBridge.restoreResources = (snap) => {
            restoredSnapshots.push({
                shapes: snap.shapes.size,
                bitmaps: snap.bitmaps.size,
            });
            origRestore(snap);
        };
        await ctrl.rollbackAndResimulate(0, {});
        assert.strictEqual(ctrl.frameIndex, 7);
        assert.ok(
            restoredSnapshots.length >= 1,
            "Rollback to frame 0 must restore #bridgeResourcesT0",
        );
        assert.deepStrictEqual(
            restoredSnapshots[0],
            { shapes: 0, bitmaps: 0 },
            "#bridgeResourcesT0 must not be polluted by mid-session shrinking-memory reboots",
        );
        ctrl.destroy();
    });

    it("loadReplay() preserves WASM RAM on SWF mismatch, enforces two-way asset manifests, and avoids premature state mutation", async function () {
        this.timeout(60_000);
        const baseLoader = makeNodeWasmLoader();
        const swfA = path.join(repoRoot, "tests/tests/swfs/avm1/movieclip_state_values/test.swf");
        const swfB = path.join(repoRoot, "tests/tests/swfs/avm1/mouse_events/test.swf");
        if (!baseLoader || !fs.existsSync(swfA) || !fs.existsSync(swfB)) {
            this.skip();
            return;
        }
        const bytesA = new Uint8Array(fs.readFileSync(swfA));
        const bytesB = new Uint8Array(fs.readFileSync(swfB));

        // Record replay for SWF B (wrong SWF) and replay for SWF A with NO virtualAssets
        const recB = new DeterministicController();
        recB.configureDeterminism({
            seed: 11n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: baseLoader,
        });
        await recB.loadSwf(bytesB, "file:///b.swf");
        recB.stepFrame([], { render: true });
        const replayB = await recB.exportReplay();
        recB.destroy();

        const recANoAssets = new DeterministicController();
        recANoAssets.configureDeterminism({
            seed: 11n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: baseLoader,
        });
        await recANoAssets.loadSwf(bytesA, "file:///a.swf");
        recANoAssets.stepFrame([], { render: true });
        const replayANoAssets = await recANoAssets.exportReplay();
        recANoAssets.destroy();

        // Host loaded with SWF A + virtualAssets
        let failBoot = false;
        const host = new DeterministicController();
        host.configureDeterminism({
            seed: 11n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            virtualAssets: { "level.xml": new Uint8Array([1, 2, 3]) },
            wasmLoader: async () => {
                if (failBoot) {
                    failBoot = false;
                    throw new Error("Simulated rebuild failure");
                }
                return baseLoader();
            },
        });
        await host.loadSwf(bytesA, "file:///a.swf");
        for (let f = 0; f < 5; f++) {
            host.stepFrame([], { render: f === 4 });
        }
        const hashBefore = host.getStateHash();

        // 1. Rejected SWF mismatch must NOT allocate in WASM RAM or change getStateHash()
        await assert.rejects(() => host.loadReplay(replayB), /SWF SHA-256 mismatch/);
        assert.strictEqual(
            host.getStateHash(),
            hashBefore,
            "Rejected loadReplay() must not mutate WASM linear memory",
        );

        // 2. Reverse virtual asset manifest mismatch (host has assets, replay has none) must reject
        await assert.rejects(
            () => host.loadReplay(replayANoAssets),
            /virtual asset manifest mismatch/i,
        );
        assert.strictEqual(host.getStateHash(), hashBefore);

        // 3. Valid replay whose #rebuildToFrame() throws must NOT leave #loadedReplay set
        const validReplayA = await host.exportReplay();
        failBoot = true;
        await assert.rejects(
            () => host.loadReplay(validReplayA),
            /Simulated rebuild failure/,
        );
        assert.strictEqual(
            host.getReplayState().loaded,
            false,
            "#loadedReplay must not be committed when #rebuildToFrame() throws",
        );
        host.destroy();
    });
    it("general invariant: multi-controller detVmJsModulePool burst with staggered mid-load destroy() never corrupts survivors", async function () {
        this.timeout(90_000);
        const swfPath = path.join(repoRoot, "tests/tests/swfs/avm1/movieclip_state_values/test.swf");
        if (!fs.existsSync(detVmJsPath) || !fs.existsSync(detVmWasmPath) || !fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        clearDetVmModuleCache();
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));
        const wasmBytes = new Uint8Array(fs.readFileSync(detVmWasmPath));
        const moduleUrl = pathToFileURL(detVmJsPath).href;

        // Reference hash from a single uncontested controller
        const ref = new DeterministicController();
        ref.configureDeterminism({
            seed: 4242n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            detVmModuleUrl: moduleUrl,
            detVmWasmSource: wasmBytes,
        });
        await ref.loadSwf(swfBytes, "file:///pool_ref.swf");
        for (let f = 0; f < 8; f++) {
            ref.stepFrame([], { render: f === 7 });
        }
        const refHash = ref.getStateHash();
        ref.destroy(); // returns 1 warmed module to detVmJsModulePool

        // Launch 3 waves of concurrent controllers; odd ones are destroyed at different
        // suspension delays (sync, microtask, 1ms) while even ones must survive bit-identical.
        for (let wave = 0; wave < 3; wave++) {
            const controllers: DeterministicController[] = [];
            const loads: Array<Promise<unknown>> = [];
            for (let i = 0; i < 6; i++) {
                const c = new DeterministicController();
                c.configureDeterminism({
                    seed: 4242n,
                    startEpochMs: 1_700_000_000_000,
                    fixedFps: 60,
                    detVmModuleUrl: moduleUrl,
                    detVmWasmSource: wasmBytes,
                });
                controllers.push(c);
                loads.push(c.loadSwf(swfBytes, "file:///pool_ref.swf"));
                if (i % 2 === 1) {
                    if (wave === 0) {
                        c.destroy();
                    } else if (wave === 1) {
                        queueMicrotask(() => c.destroy());
                    } else {
                        setTimeout(() => c.destroy(), 1);
                    }
                }
            }

            const settled = await Promise.allSettled(loads);
            for (let i = 0; i < controllers.length; i++) {
                const c = controllers[i]!;
                if (i % 2 === 0) {
                    assert.strictEqual(
                        settled[i]!.status,
                        "fulfilled",
                        `Survivor wave=${wave} i=${i} failed: ${
                            settled[i]!.status === "rejected"
                                ? String((settled[i] as PromiseRejectedResult).reason)
                                : ""
                        }`,
                    );
                    for (let f = 0; f < 8; f++) {
                        c.stepFrame([], { render: f === 7 });
                    }
                    assert.strictEqual(
                        c.getStateHash(),
                        refHash,
                        `Survivor wave=${wave} i=${i} diverged after pool contention`,
                    );
                    c.destroy();
                } else {
                    c.destroy();
                }
            }
        }
    });

    it("general invariant: non-64KB targetLen sweep across loadStateDelta, seekReplay, and rollbackAndResimulate", async function () {
        this.timeout(90_000);
        const baseLoader = makeNodeWasmLoader();
        const swfPath = path.join(repoRoot, "tests/tests/swfs/avm1/movieclip_state_values/test.swf");
        if (!baseLoader || !fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));

        let bootCount = 0;
        let lastMemory: WebAssembly.Memory | null = null;
        const countingLoader = async () => {
            bootCount++;
            const b = await baseLoader();
            lastMemory = b.memory;
            return b;
        };

        const ctrl = new DeterministicController();
        ctrl.configureDeterminism({
            seed: 9001n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: countingLoader,
        });
        await ctrl.loadSwf(swfBytes, "file:///sweep.swf");
        ctrl.enableRollbackBuffer(20, 1);
        for (let f = 0; f < 4; f++) {
            ctrl.stepFrame([], { render: f === 3 });
        }

        const baseLen = lastMemory!.buffer.byteLength;
        // Sweep dirty offsets inside 1-page (+64 KB) and 2-page (+128 KB) grown memory
        const cases: Array<{ pages: number; dirtyOffset: number }> = [
            { pages: 1, dirtyOffset: 0 },
            { pages: 1, dirtyOffset: 12_288 },
            { pages: 1, dirtyOffset: 61_440 },
            { pages: 2, dirtyOffset: 65_536 },
            { pages: 2, dirtyOffset: 126_976 },
        ];

        for (const tc of cases) {
            const neededBytes = baseLen + tc.pages * 65536;
            const curBytes = lastMemory!.buffer.byteLength;
            if (curBytes < neededBytes) {
                lastMemory!.grow((neededBytes - curBytes) / 65536);
            }
            new Uint8Array(lastMemory!.buffer)[baseLen + tc.dirtyOffset] = 0x5a;

            ctrl.stepFrame([], { render: true });
            const frame = ctrl.frameIndex;
            const expectedLiveHash = ctrl.getStateHash();

            // 1. Same aligned WASM memory size -> rollbackAndResimulate() using ring slot (recorded
            //    at frame - 1 with grown memory + dirtyOffset) must restore exact live hash with 0 reboots
            const bootsBeforeRb = bootCount;
            await ctrl.rollbackAndResimulate(frame - 1, {});
            assert.strictEqual(ctrl.getStateHash(), expectedLiveHash);
            assert.strictEqual(
                bootCount,
                bootsBeforeRb,
                `rollbackAndResimulate() false reboot for pages=${tc.pages} dirtyOffset=${tc.dirtyOffset}`,
            );

            // Capture save-state (runs prepare_for_snapshot GC compaction) and checkpoint at the compacted state
            const saveBlob = await ctrl.saveStateDelta();
            const expectedSavedHash = ctrl.getStateHash();
            ctrl.captureReplayCheckpoint();
            const replayBlob = await ctrl.exportReplay();

            // 2. Same aligned WASM memory size -> loadStateDelta() must do 0 reboots
            const bootsBeforeLoad = bootCount;
            const loadRes = await ctrl.loadStateDelta(saveBlob);
            assert.strictEqual(loadRes.mode, "fast-delta");
            assert.strictEqual(ctrl.getStateHash(), expectedSavedHash);
            assert.strictEqual(
                bootCount,
                bootsBeforeLoad,
                `loadStateDelta() false reboot for pages=${tc.pages} dirtyOffset=${tc.dirtyOffset}`,
            );

            // 3. Strictly larger memory (+1 extra WASM page) -> loadStateDelta() MUST reboot once and recover exact hash
            lastMemory!.grow(1);
            const bootsBeforeShrink = bootCount;
            const shrinkRes = await ctrl.loadStateDelta(saveBlob);
            assert.strictEqual(shrinkRes.mode, "fast-delta");
            assert.strictEqual(ctrl.getStateHash(), expectedSavedHash);
            assert.strictEqual(
                bootCount,
                bootsBeforeShrink + 1,
                `Shrinking-memory loadStateDelta() must reboot exactly once for pages=${tc.pages}`,
            );

            // 4. Checkpoint seekReplay() at matching aligned memory size -> 0 reboots
            await ctrl.loadReplay(replayBlob);
            await ctrl.seekReplay(frame);
            const bootsBeforeSeek = bootCount;
            await ctrl.seekReplay(frame);
            assert.strictEqual(ctrl.getReplayState().lastSeekUsedCheckpoint, true);
            assert.strictEqual(ctrl.getStateHash(), expectedSavedHash);
            assert.strictEqual(
                bootCount,
                bootsBeforeSeek,
                `seekReplay() false reboot for pages=${tc.pages} dirtyOffset=${tc.dirtyOffset}`,
            );
            ctrl.takeOverReplay();
        }
        ctrl.destroy();
    });

    it("general invariant: failure atomicity — every rejected loadReplay() and loadStateDelta() preserves WASM RAM and controller state", async function () {
        this.timeout(90_000);
        const baseLoader = makeNodeWasmLoader();
        const swfA = path.join(repoRoot, "tests/tests/swfs/avm1/movieclip_state_values/test.swf");
        const swfB = path.join(repoRoot, "tests/tests/swfs/avm1/mouse_events/test.swf");
        if (!baseLoader || !fs.existsSync(swfA) || !fs.existsSync(swfB)) {
            this.skip();
            return;
        }
        const bytesA = new Uint8Array(fs.readFileSync(swfA));
        const bytesB = new Uint8Array(fs.readFileSync(swfB));

        const recordArtifacts = async (
            swf: Uint8Array,
            url: string,
            virtualAssets?: Record<string, Uint8Array>,
        ) => {
            const c = new DeterministicController();
            c.configureDeterminism({
                seed: 707n,
                startEpochMs: 1_700_000_000_000,
                fixedFps: 60,
                ...(virtualAssets ? { virtualAssets } : {}),
                wasmLoader: baseLoader,
            });
            await c.loadSwf(swf, url);
            for (let f = 0; f < 4; f++) {
                c.stepFrame([], { render: f === 3 });
            }
            const replay = await c.exportReplay();
            const save = await c.saveStateDelta();
            c.destroy();
            return { replay, save };
        };

        const artB = await recordArtifacts(bytesB, "file:///b.swf");
        const artANoAssets = await recordArtifacts(bytesA, "file:///a.swf");
        const artAAssetsOther = await recordArtifacts(bytesA, "file:///a.swf", {
            "cfg.json": new Uint8Array([9, 9, 9]),
        });

        let failBoot = false;
        let hostMem: WebAssembly.Memory | null = null;
        const host = new DeterministicController();
        host.configureDeterminism({
            seed: 707n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            virtualAssets: { "cfg.json": new Uint8Array([1, 2, 3]) },
            wasmLoader: async () => {
                if (failBoot) {
                    failBoot = false;
                    throw new Error("Injected boot error");
                }
                const b = await baseLoader();
                hostMem = b.memory;
                return b;
            },
        });
        await host.loadSwf(bytesA, "file:///a.swf");
        for (let f = 0; f < 5; f++) {
            host.stepFrame([], { render: f === 4 });
        }
        const validSelfReplay = await host.exportReplay();
        const validSelfSave = await host.saveStateDelta();

        // Corrupt bytes and tampered fast-path-only RFSS (no Layer 1 recipe rescue, wrong stateHash)
        const garbage = new Uint8Array([0x00, 0x01, 0x02, 0x03, 0xff]);
        const parsedSelfSave = parseSaveStateEnvelope(validSelfSave);
        const tamperedSave = await encodeSaveStateEnvelope({
            wasmBuildId: parsedSelfSave.header.wasm_build_id,
            ruffleCommit: parsedSelfSave.header.ruffle_commit,
            swfSha256Hex: parsedSelfSave.header.swf_sha256,
            seed:
                (BigInt(parsedSelfSave.header.seed_hi >>> 0) << 32n) |
                BigInt(parsedSelfSave.header.seed_lo >>> 0),
            startEpochMs: parsedSelfSave.header.start_epoch_ms,
            fixedFps: parsedSelfSave.header.fixed_fps,
            frameIndex: parsedSelfSave.header.frame_index,
            rawMemLen: parsedSelfSave.header.raw_mem_len,
            stateHash: 0xdeadbeefcafebaben,
            baselineT0Hash: parsedSelfSave.header.baseline_t0_hash
                ? BigInt(`0x${parsedSelfSave.header.baseline_t0_hash}`)
                : undefined,
            assetManifestSha256Hex: parsedSelfSave.header.asset_manifest_sha256 ?? "",
            canonicalRecipe: new Uint8Array(0),
            pageDeltaGz: parsedSelfSave.pageDeltaGz,
            sols: [],
        });

        const assertAtomicReject = async (label: string, fn: () => Promise<unknown>) => {
            const hashBefore = host.getStateHash();
            const frameBefore = host.frameIndex;
            const memLenBefore = hostMem!.buffer.byteLength;
            const replayStateBefore = { ...host.getReplayState() };

            await assert.rejects(fn, `${label} should reject`);

            assert.strictEqual(
                host.getStateHash(),
                hashBefore,
                `${label}: WASM state hash mutated on rejection`,
            );
            assert.strictEqual(
                hostMem!.buffer.byteLength,
                memLenBefore,
                `${label}: WASM memory size changed on rejection`,
            );
            assert.strictEqual(
                host.frameIndex,
                frameBefore,
                `${label}: frameIndex mutated on rejection`,
            );
            assert.deepStrictEqual(
                host.getReplayState(),
                replayStateBefore,
                `${label}: replayState mutated on rejection`,
            );
        };

        await assertAtomicReject("loadReplay wrong SWF", () => host.loadReplay(artB.replay));
        await assertAtomicReject("loadReplay missing manifest", () =>
            host.loadReplay(artANoAssets.replay),
        );
        await assertAtomicReject("loadReplay wrong manifest", () =>
            host.loadReplay(artAAssetsOther.replay),
        );
        await assertAtomicReject("loadReplay garbage bytes", () => host.loadReplay(garbage));
        await assertAtomicReject("loadReplay mid-reboot failure", () => {
            failBoot = true;
            return host.loadReplay(validSelfReplay);
        });

        await assertAtomicReject("loadStateDelta wrong SWF", () => host.loadStateDelta(artB.save));
        await assertAtomicReject("loadStateDelta missing manifest", () =>
            host.loadStateDelta(artANoAssets.save),
        );
        await assertAtomicReject("loadStateDelta wrong manifest", () =>
            host.loadStateDelta(artAAssetsOther.save),
        );
        await assertAtomicReject("loadStateDelta garbage bytes", () =>
            host.loadStateDelta(garbage),
        );
        await assertAtomicReject("loadStateDelta tampered bytes", () =>
            host.loadStateDelta(tamperedSave),
        );

        // Live controller must remain completely healthy after all rejections
        host.stepFrame([], { render: true });
        assert.strictEqual(host.frameIndex, 6);
        const postSave = await host.saveStateDelta();
        assert.ok(postSave.byteLength > 0);
        host.destroy();
    });

    it("general invariant: CanvasAudioBridge audio drift clamp at 1x/2x/4x, clearResources() reset, rePresentLastPacket(), and pointer button mapping", () => {
        // Helper to build a minimal valid RFD2 frame packet with stereo PCM frames
        const buildPcmPacket = (stereoFrames: number): Uint8Array => {
            const pcmCount = stereoFrames * 2;
            const buf = new ArrayBuffer(60 + pcmCount * 4);
            const u8 = new Uint8Array(buf);
            const dv = new DataView(buf);
            u8[0] = 0x52; // R
            u8[1] = 0x46; // F
            u8[2] = 0x44; // D
            u8[3] = 0x32; // 2
            dv.setUint32(4, 100, true); // width
            dv.setUint32(8, 100, true); // height
            dv.setUint32(12, 0xffffffff, true); // clear RGBA
            dv.setUint32(16, 1, true); // frameIndex
            dv.setBigUint64(20, 0n, true); // renderDigest
            dv.setBigUint64(28, 0n, true); // audioDigest
            // freedShapeCount, freedBitmapCount, dirtyShapeCount, dirtyBitmapCount, cmdBytesLen = 0 (bytes 36..56)
            dv.setUint32(56, pcmCount, true);
            for (let i = 0; i < pcmCount; i++) {
                dv.setFloat32(60 + i * 4, 0.25, true);
            }
            return u8;
        };

        let mockNow = 1.0;
        const scheduledStarts: number[] = [];
        const origAudioContext = (globalThis as Record<string, unknown>)["AudioContext"];

        class MockAudioContext {
            state = "running";
            destination = {};
            get currentTime(): number {
                return mockNow;
            }
            createBuffer(_channels: number, length: number, _sampleRate: number) {
                const channels = [new Float32Array(length), new Float32Array(length)];
                return {
                    getChannelData: (idx: number) => channels[idx]!,
                };
            }
            createBufferSource() {
                return {
                    buffer: null as unknown,
                    connect: () => {},
                    start: (when: number) => {
                        scheduledStarts.push(when);
                    },
                };
            }
            resume(): Promise<void> {
                return Promise.resolve();
            }
            close(): Promise<void> {
                return Promise.resolve();
            }
        }

        const listeners = new Map<string, Array<(e: unknown) => void>>();
        const fakeCanvas = {
            width: 100,
            height: 100,
            getContext: () => null,
            getBoundingClientRect: () => ({ left: 0, top: 0, width: 100, height: 100 }),
            addEventListener: (type: string, fn: (e: unknown) => void) => {
                const list = listeners.get(type) ?? [];
                list.push(fn);
                listeners.set(type, list);
            },
            removeEventListener: (type: string, fn: (e: unknown) => void) => {
                const list = listeners.get(type);
                if (!list) return;
                const idx = list.indexOf(fn);
                if (idx >= 0) list.splice(idx, 1);
            },
        };

        (globalThis as Record<string, unknown>)["AudioContext"] = MockAudioContext;
        try {
            const bridge = new CanvasAudioBridge();
            const capturedInputs: ReplayInputEvent[] = [];
            bridge.attachCanvas(
                fakeCanvas as unknown as HTMLCanvasElement,
                (ev) => capturedInputs.push(ev),
            );

            // 1. Verify pointer button mapping (0=Left, 1=Middle, 2=Right, others=255) and unlock audio
            const pointerDown = listeners.get("pointerdown")?.[0];
            const pointerUp = listeners.get("pointerup")?.[0];
            assert.ok(pointerDown && pointerUp, "Pointer listeners must be registered");
            for (const [domBtn, expectedBtn] of [
                [0, 0],
                [1, 1],
                [2, 2],
                [3, 255],
                [4, 255],
            ] as const) {
                capturedInputs.length = 0;
                pointerDown!({ clientX: 50, clientY: 50, button: domBtn });
                pointerUp!({ clientX: 50, clientY: 50, button: domBtn });
                assert.strictEqual(capturedInputs.length, 2);
                assert.strictEqual(
                    (capturedInputs[0] as { button: number }).button,
                    expectedBtn,
                    `pointerdown DOM button ${domBtn} mapped incorrectly`,
                );
                assert.strictEqual(
                    (capturedInputs[1] as { button: number }).button,
                    expectedBtn,
                    `pointerup DOM button ${domBtn} mapped incorrectly`,
                );
            }

            // 2. Feed 60 frames of 1/60s stereo PCM (735 samples) at 1x, 2x, and 4x speeds:
            // EVERY scheduled timestamp must remain bounded within [now + 0.005, now + 0.25].
            const pkt = buildPcmPacket(735);
            for (const speed of [1, 2, 4]) {
                const dt = 1 / (60 * speed);
                for (let f = 0; f < 60; f++) {
                    const beforeLen = scheduledStarts.length;
                    bridge.presentPacket(pkt, { drawCanvas: true, playAudio: true });
                    assert.strictEqual(scheduledStarts.length, beforeLen + 1);
                    const scheduled = scheduledStarts[scheduledStarts.length - 1]!;
                    assert.ok(
                        scheduled >= mockNow + 0.005 - 1e-6,
                        `speed=${speed}x frame=${f}: scheduled ${scheduled} in the past (now=${mockNow})`,
                    );
                    assert.ok(
                        scheduled <= mockNow + 0.25 + 1e-6,
                        `speed=${speed}x frame=${f}: unbounded audio drift scheduled=${scheduled} vs now=${mockNow}`,
                    );
                    mockNow += dt;
                }
            }

            // 3. clearResources() must reset #nextAudioTime so next audio starts immediately at now + 0.005
            bridge.clearResources();
            const countBeforeReset = scheduledStarts.length;
            bridge.presentPacket(pkt, { drawCanvas: true, playAudio: true });
            assert.strictEqual(scheduledStarts.length, countBeforeReset + 1);
            assert.ok(
                Math.abs(scheduledStarts[scheduledStarts.length - 1]! - (mockNow + 0.005)) < 1e-6,
                "clearResources() must reset #nextAudioTime to avoid stale future scheduling",
            );

            // 4. rePresentLastPacket() must NOT schedule any audio
            const countBeforeRePresent = scheduledStarts.length;
            bridge.rePresentLastPacket();
            assert.strictEqual(
                scheduledStarts.length,
                countBeforeRePresent,
                "rePresentLastPacket() must suppress audio playback",
            );

            bridge.destroy();
        } finally {
            if (origAudioContext === undefined) {
                delete (globalThis as Record<string, unknown>)["AudioContext"];
            } else {
                (globalThis as Record<string, unknown>)["AudioContext"] = origAudioContext;
            }
        }
    });

    it("destroy() while async ops are suspended on pure-JS awaits rejects cleanly without wasm-bindgen use-after-free", async function () {
        this.timeout(90_000);
        const baseLoader = makeNodeWasmLoader();
        const swfPath = path.join(repoRoot, "tests/tests/swfs/avm1/movieclip_state_values/test.swf");
        if (!baseLoader || !fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));

        // Produce a valid save state and replay with a checkpoint to exercise every async await boundary
        const seedCtrl = new DeterministicController();
        seedCtrl.configureDeterminism({
            seed: 5050n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: baseLoader,
        });
        await seedCtrl.loadSwf(swfBytes, "file:///mid_destroy.swf");
        for (let f = 0; f < 6; f++) {
            seedCtrl.stepFrame([], { render: f === 5 });
        }
        seedCtrl.captureReplayCheckpoint();
        const saveBlob = await seedCtrl.saveStateDelta();
        const replayBlob = await seedCtrl.exportReplay();
        seedCtrl.destroy();

        const makeLoadedController = async (onBoot?: () => void) => {
            const c = new DeterministicController();
            c.configureDeterminism({
                seed: 5050n,
                startEpochMs: 1_700_000_000_000,
                fixedFps: 60,
                wasmLoader: async () => {
                    onBoot?.();
                    return baseLoader();
                },
            });
            await c.loadSwf(swfBytes, "file:///mid_destroy.swf");
            for (let f = 0; f < 6; f++) {
                c.stepFrame([], { render: f === 5 });
            }
            c.captureReplayCheckpoint();
            return c;
        };

        // 1. destroy() mid-exportReplay() (suspended on gzipCompress) -> must reject with /destroyed/, NOT wasm-bindgen null pointer
        {
            const c = await makeLoadedController();
            const p = c.exportReplay();
            c.destroy();
            await assert.rejects(() => p, /destroyed/i);
        }

        // 2. destroy() mid-saveStateDelta() (suspended on gzipCompress / encodeReplayEnvelope)
        {
            const c = await makeLoadedController();
            const p = c.saveStateDelta();
            c.destroy();
            await assert.rejects(() => p, /destroyed/i);
        }

        // 3. destroy() mid-loadStateDelta() (suspended on parseReplayEnvelope / gzipDecompress)
        {
            let boots = 0;
            const c = await makeLoadedController(() => boots++);
            const bootsBefore = boots;
            const p = c.loadStateDelta(saveBlob);
            c.destroy();
            await assert.rejects(() => p, /destroyed/i);
            assert.strictEqual(
                boots,
                bootsBefore,
                "Mid-loadStateDelta destroy() must not trigger a recovery reboot",
            );
        }

        // 4. destroy() mid-loadReplay() (suspended on parseReplayEnvelope)
        {
            let boots = 0;
            const c = await makeLoadedController(() => boots++);
            const bootsBefore = boots;
            const p = c.loadReplay(replayBlob);
            c.destroy();
            await assert.rejects(() => p, /destroyed/i);
            assert.strictEqual(
                boots,
                bootsBefore,
                "Mid-loadReplay destroy() must not reboot after destroy()",
            );
        }

        // 5. destroy() mid-seekReplay() (suspended on checkpoint gzipDecompress)
        {
            let boots = 0;
            const c = await makeLoadedController(() => boots++);
            await c.loadReplay(replayBlob);
            const bootsBeforeSeek = boots;
            const p = c.seekReplay(6);
            c.destroy();
            await assert.rejects(() => p, /destroyed/i);
            assert.strictEqual(
                boots,
                bootsBeforeSeek,
                "Mid-seekReplay destroy() must not fall through into #rebuildToFrame()",
            );
        }
    });

    it("CanvasAudioBridge nested render_alpha_mask uses depth-indexed scratch canvases without clobbering outer masks", () => {
        // Build a synthetic RFD2 packet with a 2-level nested render_alpha_mask:
        // outer render_alpha_mask { maskee: [inner render_alpha_mask { maskee: [draw_rect], mask: [draw_rect] }], mask: [draw_rect] }
        const pushU32 = (arr: number[], v: number) => {
            arr.push(v & 0xff, (v >>> 8) & 0xff, (v >>> 16) & 0xff, (v >>> 24) & 0xff);
        };
        const pushF32 = (arr: number[], v: number) => {
            const b = new ArrayBuffer(4);
            new DataView(b).setFloat32(0, v, true);
            const u = new Uint8Array(b);
            arr.push(u[0]!, u[1]!, u[2]!, u[3]!);
        };
        const pushDrawRect = (arr: number[], r: number, g: number, b: number, a: number) => {
            arr.push(2, r, g, b, a); // opcode 2 = draw_rect + RGBA
            // identity-ish 2x3 matrix: a, b, c, d, tx, ty
            pushF32(arr, 10);
            pushF32(arr, 0);
            pushF32(arr, 0);
            pushF32(arr, 10);
            pushF32(arr, 0);
            pushF32(arr, 0);
        };

        const cmdBytes: number[] = [];
        pushU32(cmdBytes, 1); // 1 top-level command
        cmdBytes.push(10); // outer render_alpha_mask
        // outer.maskee: 1 command -> inner render_alpha_mask
        pushU32(cmdBytes, 1);
        cmdBytes.push(10); // inner render_alpha_mask
        // inner.maskee: 1 draw_rect
        pushU32(cmdBytes, 1);
        pushDrawRect(cmdBytes, 255, 0, 0, 255);
        // inner.mask: 1 draw_rect
        pushU32(cmdBytes, 1);
        pushDrawRect(cmdBytes, 255, 255, 255, 255);
        // outer.mask: 1 draw_rect
        pushU32(cmdBytes, 1);
        pushDrawRect(cmdBytes, 0, 255, 0, 255);

        const totalLen = 60 + cmdBytes.length;
        const pkt = new Uint8Array(totalLen);
        const dv = new DataView(pkt.buffer);
        pkt[0] = 0x52;
        pkt[1] = 0x46;
        pkt[2] = 0x44;
        pkt[3] = 0x32;
        dv.setUint32(4, 64, true); // width
        dv.setUint32(8, 64, true); // height
        dv.setUint32(12, 0xffffffff, true); // clear
        dv.setUint32(16, 1, true); // frameIndex
        dv.setUint32(52, cmdBytes.length, true); // cmdBytesLen
        pkt.set(cmdBytes, 56);
        dv.setUint32(56 + cmdBytes.length, 0, true); // pcmCount = 0

        type FakeCanvas = {
            id: number;
            width: number;
            height: number;
            getContext: () => FakeCtx;
            getBoundingClientRect: () => { left: number; top: number; width: number; height: number };
            addEventListener: () => void;
            removeEventListener: () => void;
        };
        type FakeCtx = {
            canvasId: number;
            globalCompositeOperation: string;
            fillStyle: string;
            save: () => void;
            restore: () => void;
            setTransform: () => void;
            transform: () => void;
            clearRect: () => void;
            fillRect: () => void;
            drawImage: (src: FakeCanvas) => void;
            getTransform: () => { a: number; b: number; c: number; d: number; e: number; f: number };
        };

        const drawEdges: Array<{ dst: number; src: number; op: string }> = [];
        const createdCanvases: FakeCanvas[] = [];
        let nextCanvasId = 1;

        const makeCanvas = (): FakeCanvas => {
            const id = nextCanvasId++;
            const ctx: FakeCtx = {
                canvasId: id,
                globalCompositeOperation: "source-over",
                fillStyle: "",
                save: () => {},
                restore: () => {
                    ctx.globalCompositeOperation = "source-over";
                },
                setTransform: () => {},
                transform: () => {},
                clearRect: () => {},
                fillRect: () => {},
                drawImage: (src: FakeCanvas) => {
                    drawEdges.push({
                        dst: id,
                        src: src.id,
                        op: ctx.globalCompositeOperation,
                    });
                },
                getTransform: () => ({ a: 1, b: 0, c: 0, d: 1, e: 0, f: 0 }),
            };
            const canvas: FakeCanvas = {
                id,
                width: 64,
                height: 64,
                getContext: () => ctx,
                getBoundingClientRect: () => ({ left: 0, top: 0, width: 64, height: 64 }),
                addEventListener: () => {},
                removeEventListener: () => {},
            };
            return canvas;
        };

        const origDocument = (globalThis as Record<string, unknown>)["document"];
        (globalThis as Record<string, unknown>)["document"] = {
            createElement: (tag: string) => {
                assert.strictEqual(tag, "canvas");
                const c = makeCanvas();
                createdCanvases.push(c);
                return c;
            },
        };
        try {
            const mainCanvas = makeCanvas(); // id = 1
            const bridge = new CanvasAudioBridge();
            bridge.attachCanvas(
                mainCanvas as unknown as HTMLCanvasElement,
                () => {},
            );

            bridge.presentPacket(pkt, { drawCanvas: true, playAudio: false });

            // Depth 0 pair (ids 2, 3) + Depth 1 pair (ids 4, 5) = 4 distinct scratch canvases
            assert.strictEqual(
                createdCanvases.length,
                4,
                "Nested render_alpha_mask must allocate 2 distinct scratch pairs (depth 0 and depth 1)",
            );
            // No canvas may ever draw onto itself (which happened when outer and inner shared #alphaMaskeeScratch!)
            for (const edge of drawEdges) {
                assert.notStrictEqual(
                    edge.dst,
                    edge.src,
                    `Self-draw detected on canvas ${edge.dst} (shared scratch clobber!)`,
                );
            }
            // Verify exact nesting composition chain:
            // innerMask(5) -> innerMaskee(4) [destination-in],
            // innerMaskee(4) -> outerMaskee(2) [source-over],
            // outerMask(3) -> outerMaskee(2) [destination-in],
            // outerMaskee(2) -> mainCanvas(1) [source-over]
            assert.deepStrictEqual(drawEdges, [
                { dst: 4, src: 5, op: "destination-in" },
                { dst: 2, src: 4, op: "source-over" },
                { dst: 2, src: 3, op: "destination-in" },
                { dst: 1, src: 2, op: "source-over" },
            ]);

            // Second presentPacket() must reuse the depth-indexed pool with 0 new canvas allocations
            bridge.presentPacket(pkt, { drawCanvas: true, playAudio: false });
            assert.strictEqual(
                createdCanvases.length,
                4,
                "Scratch canvas pairs must be reused across frames without per-frame allocation",
            );

            bridge.destroy();
        } finally {
            if (origDocument === undefined) {
                delete (globalThis as Record<string, unknown>)["document"];
            } else {
                (globalThis as Record<string, unknown>)["document"] = origDocument;
            }
        }
    });

    it("normalizes fractional startEpochMs consistently with Rust rounding across save/load and replay", async function () {
        this.timeout(60_000);
        const baseLoader = makeNodeWasmLoader();
        const swfPath = path.join(repoRoot, "tests/tests/swfs/avm1/movieclip_state_values/test.swf");
        if (!baseLoader || !fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));

        let boots = 0;
        const ctrl = new DeterministicController();
        ctrl.configureDeterminism({
            seed: 8080n,
            startEpochMs: 1_700_000_000_000.6,
            fixedFps: 60,
            wasmLoader: async () => {
                boots++;
                return baseLoader();
            },
        });
        await ctrl.loadSwf(swfBytes, "file:///frac_epoch.swf");
        for (let f = 0; f < 4; f++) {
            ctrl.stepFrame([], { render: f === 3 });
        }

        const saveBlob = await ctrl.saveStateDelta();
        const replayBlob = await ctrl.exportReplay();
        const parsedSave = parseSaveStateEnvelope(saveBlob);
        const parsedReplay = await parseReplayEnvelope(replayBlob);
        assert.strictEqual(parsedSave.header.start_epoch_ms, 1_700_000_000_001);
        assert.strictEqual(parsedReplay.header.start_epoch_ms, 1_700_000_000_001);

        // Reloading the save state must NOT trigger a t0ConfigMismatch reboot
        const bootsBeforeLoad = boots;
        const loadRes = await ctrl.loadStateDelta(saveBlob);
        assert.strictEqual(loadRes.mode, "fast-delta");
        assert.strictEqual(boots, bootsBeforeLoad);

        // Layer 1 replay rebuild must match logical state hash bit-for-bit
        const expectedLogical = ctrl.getLogicalStateHash();
        await ctrl.loadReplay(replayBlob);
        await ctrl.seekReplay(4);
        assert.strictEqual(ctrl.getLogicalStateHash(), expectedLogical);
        ctrl.destroy();
    });

    it("handles unaligned subarray byteOffsets in encodePageDeltaRaw and hashDirtyPages", () => {
        const backingA = new Uint8Array(4096 * 2 + 5);
        const backingB = new Uint8Array(4096 * 2 + 7);
        const baseline = backingA.subarray(1, 1 + 4096 * 2);
        const current = backingB.subarray(3, 3 + 4096 * 2);
        baseline.fill(0x11);
        current.fill(0x11);
        current[4096 + 42] = 0x99;

        const { raw, dirtyPages, stateHash } = encodePageDeltaRaw(baseline, current);
        assert.strictEqual(dirtyPages, 1);
        assert.strictEqual(hashDirtyPages(baseline, current), stateHash);
        assert.ok(raw.byteLength > 8);
    });

    it("round-trips timezoneOffsetSecs and FlashVars parameters TLVs in JS codec", async () => {
        const params = normalizeFlashParameters("level=3&mode=hard&tag=a+b");
        assert.deepStrictEqual(params, [
            ["level", "3"],
            ["mode", "hard"],
            ["tag", "a b"],
        ]);
        const fromUsp = normalizeFlashParameters(new URLSearchParams("k=v&x=1"));
        assert.deepStrictEqual(fromUsp, [
            ["k", "v"],
            ["x", "1"],
        ]);

        const repBytes = await encodeReplayEnvelope({
            wasmBuildId: "build-tlv",
            ruffleCommit: "abc",
            swfSha256Hex: "aa".repeat(32),
            seed: 42n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            totalFrames: 5,
            initialSols: [],
            checkpoints: [],
            events: [],
            timezoneOffsetSecs: -18000,
            parameters: params,
        });
        const parsedRep = await parseReplayEnvelope(repBytes);
        assert.strictEqual(parsedRep.header.timezone_offset_secs, -18000);
        assert.deepStrictEqual(parsedRep.header.parameters, params);

        const saveBytes = await encodeSaveStateEnvelope({
            wasmBuildId: "build-tlv",
            ruffleCommit: "abc",
            swfSha256Hex: "aa".repeat(32),
            frameIndex: 5,
            seed: 42n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            rawMemLen: 65536,
            stateHash: 0x1234n,
            canonicalRecipe: repBytes,
            pageDeltaGz: null,
            sols: [],
            timezoneOffsetSecs: 32400,
            parameters: params,
        });
        const parsedSave = parseSaveStateEnvelope(saveBytes);
        assert.strictEqual(parsedSave.header.timezone_offset_secs, 32400);
        assert.deepStrictEqual(parsedSave.header.parameters, params);
    });

    it("P0 #1 & #2: canonical URL gives identical T0 across loads and loadReplay() leaves clean frame-0 baseline", async function () {
        this.timeout(60_000);
        const baseLoader = makeNodeWasmLoader();
        const swfPath = path.join(repoRoot, "tests/tests/swfs/avm1/date/test.swf");
        if (!baseLoader || !fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));
        const ctrlA = new DeterministicController();
        const ctrlB = new DeterministicController();
        const cfg = {
            seed: 2026n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            timezoneOffsetSecs: -18000,
            parameters: { level: "2", diff: "hard" },
            wasmLoader: baseLoader,
        };
        ctrlA.configureDeterminism(cfg);
        ctrlB.configureDeterminism(cfg);
        await ctrlA.loadSwf(swfBytes);
        await ctrlB.loadSwf(swfBytes, "");

        assert.ok(ctrlA.metadata !== null);
        assert.ok((ctrlA.metadata?.width ?? 0) > 0);
        assert.strictEqual(ctrlA.getStateHash(), ctrlB.getStateHash());

        const freshFrame0Hash = ctrlA.getStateHash();
        for (let f = 0; f < 6; f++) {
            ctrlA.stepFrame([], { render: true });
        }
        const freshFrame6Hash = ctrlA.getStateHash();
        const replayBlob = await ctrlA.exportReplay();
        const saveBlob = await ctrlA.saveStateDelta();
        const savedFrame6Hash = ctrlA.getStateHash();

        const loadRes = await ctrlB.loadStateDelta(saveBlob);
        assert.strictEqual(loadRes.mode, "fast-delta");
        assert.strictEqual(ctrlB.getStateHash(), savedFrame6Hash);

        await ctrlB.loadReplay(replayBlob);
        assert.strictEqual(ctrlB.getFrameIndex(), 0);
        assert.strictEqual(
            ctrlB.getStateHash(),
            freshFrame0Hash,
            "loadReplay() frame 0 must have zero dirty pages vs fresh loadSwf()",
        );
        for (let f = 0; f < 6; f++) {
            ctrlB.stepFrame([], { render: true });
        }
        assert.strictEqual(
            ctrlB.getStateHash(),
            freshFrame6Hash,
            "Stepping after loadReplay() must match fresh live run bit-for-bit",
        );

        ctrlA.destroy();
        ctrlB.destroy();
    });

    it("P1 #4 & P2: rollbackAndResimulate atomicity/short-circuit/checkpoint-hygiene and multi-checkpoint seekReplay fallback", async function () {
        this.timeout(60_000);
        const baseLoader = makeNodeWasmLoader();
        const swfPath = path.join(repoRoot, "tests/tests/swfs/avm1/movieclip_state_values/test.swf");
        if (!baseLoader || !fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));
        const ctrl = new DeterministicController();
        ctrl.configureDeterminism({
            seed: 4444n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            checkpointIntervalFrames: 4,
            rollbackSnapshotInterval: 4,
            wasmLoader: baseLoader,
        });
        await ctrl.loadSwf(swfBytes);
        ctrl.enableRollbackBuffer(20, 4);

        const cpFrames: number[] = [];
        const unsubCp = ctrl.on("checkpoint", ({ frameIndex }) => {
            cpFrames.push(frameIndex);
        });
        for (let f = 0; f < 10; f++) {
            ctrl.stepFrame([], { render: true });
        }
        unsubCp();
        assert.deepStrictEqual(cpFrames, [4, 8]);

        const hashAt10 = ctrl.getStateHash();
        await ctrl.rollbackAndResimulate(10, {});
        assert.strictEqual(ctrl.getFrameIndex(), 10);
        assert.strictEqual(ctrl.getStateHash(), hashAt10);

        const cpDuringRollback: number[] = [];
        ctrl.on("checkpoint", ({ frameIndex }) => cpDuringRollback.push(frameIndex));
        await ctrl.rollbackAndResimulate(6, {
            6: [{ kind: "mouse_move", x: 40, y: 50 }],
        });
        assert.ok(
            !cpDuringRollback.includes(4),
            "Rollback resimulation must not re-capture checkpoints <= targetFrame",
        );
        assert.ok(
            cpDuringRollback.includes(8),
            "Rollback resimulation should still capture new checkpoints > targetFrame",
        );

        const replayBlob = await ctrl.exportReplay();
        const parsed = await parseReplayEnvelope(replayBlob);
        assert.ok(
            (parsed.header.checkpoints?.length ?? 0) >= 2,
            "Expected at least 2 checkpoints at frames 4 and 8",
        );
        const rebuiltWithBadLatestCp = await encodeReplayEnvelope({
            wasmBuildId: parsed.header.wasm_build_id,
            ruffleCommit: parsed.header.ruffle_commit,
            swfSha256Hex: parsed.header.swf_sha256,
            seed: 4444n,
            startEpochMs: parsed.header.start_epoch_ms,
            fixedFps: parsed.header.fixed_fps,
            totalFrames: parsed.header.total_frames,
            initialSols: parsed.header.initial_sols,
            checkpoints: [
                {
                    frameIndex: parsed.header.checkpoints![0]!.frame_index,
                    stateHash: BigInt("0x" + parsed.header.checkpoints![0]!.state_hash),
                    pageDeltaGz: parsed.checkpointDeltasGz[0]!,
                },
                {
                    frameIndex: parsed.header.checkpoints![1]!.frame_index,
                    stateHash: BigInt("0x" + parsed.header.checkpoints![1]!.state_hash),
                    pageDeltaGz: new Uint8Array([0xde, 0xad, 0xbe, 0xef]),
                },
            ],
            events: parsed.header.stamped_events ?? [],
        });
        await ctrl.loadReplay(rebuiltWithBadLatestCp);
        await ctrl.seekReplay(10);
        assert.strictEqual(ctrl.getFrameIndex(), 10);
        assert.strictEqual(
            ctrl.getReplayState().lastSeekUsedCheckpoint,
            true,
            "seekReplay must fall back to earlier valid checkpoint (frame 4) when frame 8 is corrupt",
        );

        ctrl.destroy();
    });

    it("Part 4 quick wins: exportSols, renderFrameRgba, rewindFrames/seekLiveFrame, traceObserver, speeds, and held-input release", async function () {
        this.timeout(60_000);
        const baseLoader = makeNodeWasmLoader();
        const swfPath = path.join(repoRoot, "tests/tests/swfs/avm1/date/test.swf");
        if (!baseLoader || !fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));
        const ctrl = new DeterministicController();
        ctrl.configureDeterminism({
            seed: 7777n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: baseLoader,
        });
        const traces: string[] = [];
        ctrl.setTraceObserver((m) => traces.push(m));
        await ctrl.loadSwf(swfBytes);
        ctrl.enableRollbackBuffer(20, 1);

        ctrl.setReplaySpeed(0.25);
        assert.strictEqual(ctrl.getReplayState().speed, 0.25);
        ctrl.setReplaySpeed(8);
        assert.strictEqual(ctrl.getReplayState().speed, 8);
        assert.throws(() => ctrl.setReplaySpeed(0));
        assert.throws(() => ctrl.setReplaySpeed(-2));

        const seenFrames: number[] = [];
        const offFrame = ctrl.on("frame", ({ frameIndex }) => {
            seenFrames.push(frameIndex);
        });
        for (let f = 0; f < 8; f++) {
            ctrl.stepFrame([], { render: true });
        }
        offFrame();
        assert.deepStrictEqual(seenFrames, [1, 2, 3, 4, 5, 6, 7, 8]);
        assert.ok(traces.length > 0, "traceObserver should capture AVM trace() messages");

        const hashBeforeHelpers = ctrl.getStateHash();
        const frameRgba = await ctrl.renderFrameRgba();
        assert.strictEqual(
            frameRgba.rgba.byteLength,
            frameRgba.width * frameRgba.height * 4,
        );
        assert.strictEqual(
            ctrl.getStateHash(),
            hashBeforeHelpers,
            "renderFrameRgba() must not perturb getStateHash()",
        );

        const sols0 = await ctrl.exportSols();
        assert.strictEqual(ctrl.getStateHash(), hashBeforeHelpers);
        assert.ok(Array.isArray(sols0));

        const rewound = await ctrl.rewindFrames(3);
        assert.strictEqual(rewound, 5);
        assert.strictEqual(ctrl.getFrameIndex(), 5);
        const rewound0 = await ctrl.seekLiveFrame(0);
        assert.strictEqual(rewound0, 0);
        assert.strictEqual(ctrl.getFrameIndex(), 0);

        // Now test importSols + exportSols round-trip cleanly after live seeking.
        await ctrl.importSols([["custom/slot", new Uint8Array([1, 2, 3, 4])]]);
        const sols1 = await ctrl.exportSols();
        const found = sols1.find(([k]) => k === "custom/slot");
        assert.ok(found !== undefined);
        assert.deepStrictEqual(Array.from(found?.[1] ?? []), [1, 2, 3, 4]);

        ctrl.destroy();
    });

    it("P1 #6 & #9: CanvasAudioBridge focuses/captures pointer, handles surrogate-pair key, auto-releases held inputs on blur", () => {
        const listeners = new Map<string, EventListener[]>();
        let focused = false;
        let capturedPointerId: number | null = null;
        let releasedPointerId: number | null = null;
        const fakeCanvas = {
            width: 64,
            height: 64,
            getBoundingClientRect: () => ({ left: 0, top: 0, width: 64, height: 64 }),
            getContext: () => null,
            focus: () => {
                focused = true;
            },
            setPointerCapture: (id: number) => {
                capturedPointerId = id;
            },
            hasPointerCapture: (id: number) => capturedPointerId === id,
            releasePointerCapture: (id: number) => {
                releasedPointerId = id;
            },
            addEventListener: (type: string, fn: EventListener) => {
                const list = listeners.get(type) ?? [];
                list.push(fn);
                listeners.set(type, list);
            },
            removeEventListener: (type: string, fn: EventListener) => {
                const list = listeners.get(type) ?? [];
                const idx = list.indexOf(fn);
                if (idx >= 0) list.splice(idx, 1);
            },
        } as unknown as HTMLCanvasElement;

        const emitted: ReplayInputEvent[] = [];
        const bridge = new CanvasAudioBridge();
        bridge.attachCanvas(fakeCanvas, (ev) => emitted.push(ev));

        for (const fn of listeners.get("pointerdown") ?? []) {
            fn({ clientX: 10, clientY: 20, button: 0, pointerId: 7 } as unknown as Event);
        }
        assert.strictEqual(focused, true);
        assert.strictEqual(capturedPointerId, 7);
        assert.deepStrictEqual(bridge.getHeldInputs().mouseButtons, [0]);

        for (const fn of listeners.get("keydown") ?? []) {
            fn({
                code: "KeyE",
                key: "\u{1F600}",
                location: 0,
                ctrlKey: false,
                metaKey: false,
                preventDefault: () => {},
            } as unknown as Event);
        }
        assert.ok(
            emitted.some((e) => e.kind === "text_input" && e.codepoint === 0x1f600),
            "Surrogate-pair emoji must emit text_input with full Unicode codepoint",
        );
        assert.strictEqual(bridge.getHeldInputs().keys.length, 1);

        for (const fn of listeners.get("blur") ?? []) {
            fn({} as Event);
        }
        assert.strictEqual(bridge.getHeldInputs().keys.length, 0);
        assert.strictEqual(bridge.getHeldInputs().mouseButtons.length, 0);
        assert.ok(emitted.some((e) => e.kind === "key_up" && e.code === "KeyE"));
        assert.ok(emitted.some((e) => e.kind === "mouse_up" && e.button === 0));

        for (const fn of listeners.get("pointerup") ?? []) {
            fn({ clientX: 10, clientY: 20, button: 0, pointerId: 7 } as unknown as Event);
        }
        assert.strictEqual(releasedPointerId, 7);

        bridge.destroy();
    });

    it("P0 #1-#4 & P1 #5-#7: fresh renderFrameRgba after render=false, non-duplicating reload params, zero-perturbation traceObserver, frame-0 initialSols, queued rewindFrames, and try/finally scrub", async function () {
        this.timeout(90_000);
        const baseLoader = makeNodeWasmLoader();
        const dateSwfPath = path.join(repoRoot, "tests/tests/swfs/avm1/date/test.swf");
        const gfxSwfPath = path.join(
            repoRoot,
            "tests/tests/swfs/avm1/bitmap_data_copypixels/test.swf",
        );
        if (!baseLoader || !fs.existsSync(dateSwfPath) || !fs.existsSync(gfxSwfPath)) {
            this.skip();
            return;
        }
        const dateSwf = new Uint8Array(fs.readFileSync(dateSwfPath));
        const gfxSwf = new Uint8Array(fs.readFileSync(gfxSwfPath));

        // 1. P0 #1: renderFrameRgba() after { render: false } steps must match fresh render and differ from frame 0
        const ctrlHeadless = new DeterministicController();
        const ctrlRendered = new DeterministicController();
        const gfxCfg = {
            seed: 10101n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: baseLoader,
        };
        ctrlHeadless.configureDeterminism(gfxCfg);
        ctrlRendered.configureDeterminism(gfxCfg);
        await ctrlHeadless.loadSwf(gfxSwf);
        await ctrlRendered.loadSwf(gfxSwf);
        const rgbaF0 = await ctrlHeadless.renderFrameRgba();
        ctrlHeadless.stepFrame([], { render: false });
        ctrlHeadless.stepFrame([], { render: false });
        ctrlRendered.stepFrame([], { render: true });
        ctrlRendered.stepFrame([], { render: true });
        const hashHeadlessBefore = ctrlHeadless.getStateHash();
        const rgbaHeadless = await ctrlHeadless.renderFrameRgba();
        const rgbaRendered = await ctrlRendered.renderFrameRgba();
        assert.strictEqual(ctrlHeadless.getStateHash(), hashHeadlessBefore);
        assert.deepStrictEqual(rgbaHeadless.rgba, rgbaRendered.rgba);
        assert.notDeepStrictEqual(
            rgbaHeadless.rgba,
            rgbaF0.rgba,
            "renderFrameRgba() must not return stale frame-0 pixels after render:false steps",
        );
        ctrlHeadless.destroy();
        ctrlRendered.destroy();

        // 2. P0 #2: repeated loadSwf() with per-load parameters must not mutate/duplicate config.parameters
        const ctrlReload = new DeterministicController();
        ctrlReload.configureDeterminism({
            seed: 20202n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            parameters: { a: "1" },
            wasmLoader: baseLoader,
        });
        await ctrlReload.loadSwf(dateSwf, "", [], { b: "2" });
        const t0Hash1 = ctrlReload.getStateHash();
        await ctrlReload.loadSwf(dateSwf, "", [], { b: "2" });
        const t0Hash2 = ctrlReload.getStateHash();
        assert.strictEqual(t0Hash1, t0Hash2, "Repeated loadSwf() with same params must keep identical T0 hash");
        const replayAfterReload = await ctrlReload.exportReplay();
        const inspectedReload = await inspectReplay(replayAfterReload);
        assert.deepStrictEqual(inspectedReload.header.parameters, [
            ["a", "1"],
            ["b", "2"],
        ]);
        ctrlReload.destroy();

        // 3. P0 #3: Peer A with traceObserver + fsCommandHandler attached vs Peer B with neither -> identical getStateHash() + fast-delta!
        const ctrlObs = new DeterministicController();
        const ctrlClean = new DeterministicController();
        const parityCfg = {
            seed: 30303n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: baseLoader,
        };
        ctrlObs.configureDeterminism(parityCfg);
        ctrlClean.configureDeterminism(parityCfg);
        const obsTraces: string[] = [];
        ctrlObs.setTraceObserver((m) => obsTraces.push(m));
        ctrlObs.addFSCommandHandler(() => {});
        await ctrlObs.loadSwf(dateSwf);
        await ctrlClean.loadSwf(dateSwf);
        assert.strictEqual(
            ctrlObs.getStateHash(),
            ctrlClean.getStateHash(),
            "Attaching trace/fscommand observers must not perturb T0 getStateHash()",
        );
        for (let f = 0; f < 6; f++) {
            ctrlObs.stepFrame([], { render: true });
            ctrlClean.stepFrame([], { render: true });
        }
        assert.ok(obsTraces.length > 0, "Peer A must receive out-of-band trace() messages");
        assert.strictEqual(
            ctrlObs.getStateHash(),
            ctrlClean.getStateHash(),
            "Peer A (observers attached) and Peer B (no observers) must have bit-identical raw WASM getStateHash()",
        );
        const deltaFromObs = await ctrlObs.saveStateDelta();
        const loadIntoClean = await ctrlClean.loadStateDelta(deltaFromObs);
        assert.strictEqual(loadIntoClean.mode, "fast-delta");
        ctrlObs.destroy();
        ctrlClean.destroy();

        // 4. P0 #4: DeterminismConfig.initialSols + frame-0 importSols() persist into T0 and Layer-1 RFRP
        const ctrlSols = new DeterministicController();
        ctrlSols.configureDeterminism({
            seed: 40404n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            initialSols: [["cfg/slot", [1, 2, 3]]],
            wasmLoader: baseLoader,
        });
        await ctrlSols.loadSwf(dateSwf);
        await ctrlSols.importSols([["frame0/slot", new Uint8Array([7, 8, 9])]]);
        assert.strictEqual(ctrlSols.getFrameIndex(), 0);
        ctrlSols.stepFrame([], { render: true });
        const solReplay = await ctrlSols.exportReplay();
        const solReplayInfo = await DeterministicController.inspectReplay(solReplay);
        assert.deepStrictEqual(solReplayInfo.header.initial_sols.map(([k]) => k).sort(), [
            "cfg/slot",
            "frame0/slot",
        ]);
        const ctrlSolsRebuild = new DeterministicController();
        ctrlSolsRebuild.configureDeterminism({
            seed: 99999n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: baseLoader,
        });
        await ctrlSolsRebuild.loadSwf(dateSwf);
        await ctrlSolsRebuild.loadReplay(solReplay);
        await ctrlSolsRebuild.seekReplay(1);
        const rebuiltSols = await ctrlSolsRebuild.exportSols();
        const rebuiltMap = new Map(rebuiltSols.map(([k, v]) => [k, Array.from(v)]));
        assert.deepStrictEqual(rebuiltMap.get("cfg/slot"), [1, 2, 3]);
        assert.deepStrictEqual(rebuiltMap.get("frame0/slot"), [7, 8, 9]);
        ctrlSols.destroy();
        ctrlSolsRebuild.destroy();

        // 5. P1 #5 & #6: queued rewindFrames() compose safely, render:false rollback slot rewinds cleanly, and seekLiveFrame() takes over replay
        const ctrlRewind = new DeterministicController();
        ctrlRewind.configureDeterminism({
            seed: 50505n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: baseLoader,
        });
        await ctrlRewind.loadSwf(gfxSwf);
        ctrlRewind.enableRollbackBuffer(20, 1);
        let hashAtFrame4 = "";
        for (let f = 0; f < 8; f++) {
            ctrlRewind.stepFrame([], { render: f !== 3 });
            if (ctrlRewind.getFrameIndex() === 4) {
                hashAtFrame4 = ctrlRewind.getStateHash();
            }
        }
        assert.strictEqual(ctrlRewind.getFrameIndex(), 8);
        const [rw1, rw2] = await Promise.all([
            ctrlRewind.rewindFrames(2),
            ctrlRewind.rewindFrames(2),
        ]);
        assert.strictEqual(rw1, 6);
        assert.strictEqual(rw2, 4);
        assert.strictEqual(ctrlRewind.getFrameIndex(), 4);
        assert.strictEqual(
            ctrlRewind.getStateHash(),
            hashAtFrame4,
            "Rewinding to a render:false rollback slot must preserve exact WASM state hash",
        );

        const rwReplay = await ctrlRewind.exportReplay();
        await ctrlRewind.loadReplay(rwReplay);
        await ctrlRewind.seekReplay(4);
        assert.strictEqual(ctrlRewind.getReplayState().takenOver, false);
        const takenFrame = await ctrlRewind.seekLiveFrame(2);
        assert.strictEqual(takenFrame, 2);
        assert.strictEqual(ctrlRewind.getReplayState().takenOver, true);
        ctrlRewind.destroy();

        // 6. P1 #7: WASM RAM is scrubbed back via try/finally even if render_frame_rgba() throws
        let injectedThrow = false;
        let capturedMem: WebAssembly.Memory | null = null;
        const throwingLoader: () => Promise<DetVmWasmBinding> = async () => {
            const b = await baseLoader();
            capturedMem = b.memory;
            const origNewWithOptions = b.WasmDeterministicVm.new_with_options;
            if (origNewWithOptions) {
                const origCtor = b.WasmDeterministicVm;
                const wrappedCtor = Object.assign(
                    Object.create(Object.getPrototypeOf(origCtor)),
                    origCtor,
                    {
                        new_with_options: (...args: Parameters<NonNullable<typeof origNewWithOptions>>) => {
                            const inst = origNewWithOptions.apply(origCtor, args);
                            const origRgba = inst.render_frame_rgba?.bind(inst);
                            inst.render_frame_rgba = () => {
                                if (injectedThrow && capturedMem) {
                                    // Perturb a byte in WASM RAM before throwing
                                    const view = new Uint8Array(capturedMem.buffer);
                                    view[view.length - 1] ^= 0xff;
                                    throw new Error("simulated render_frame_rgba failure");
                                }
                                return origRgba ? origRgba() : new Uint8Array(0);
                            };
                            return inst;
                        },
                    },
                );
                return { ...b, WasmDeterministicVm: wrappedCtor };
            }
            return b;
        };
        const ctrlThrow = new DeterministicController();
        ctrlThrow.configureDeterminism({
            seed: 60606n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: throwingLoader,
        });
        await ctrlThrow.loadSwf(dateSwf);
        ctrlThrow.stepFrame([], { render: true });
        const hashBeforeThrow = ctrlThrow.getStateHash();
        injectedThrow = true;
        await assert.rejects(() => ctrlThrow.renderFrameRgba(), /simulated render_frame_rgba failure/);
        assert.strictEqual(
            ctrlThrow.getStateHash(),
            hashBeforeThrow,
            "WASM RAM must be restored in finally even when render_frame_rgba() throws",
        );
        ctrlThrow.destroy();
    });

    it("Part 2B quick wins: inspectReplay/inspectSaveState, delta-only saveStateDelta, stepFrames/stepUntil, getRecordedEvents, getMemoryStats, getVirtualTimeMs", async function () {
        this.timeout(60_000);
        const baseLoader = makeNodeWasmLoader();
        const swfPath = path.join(repoRoot, "tests/tests/swfs/avm1/bitmap_data_copypixels/test.swf");
        if (!baseLoader || !fs.existsSync(swfPath)) {
            this.skip();
            return;
        }
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));
        const ctrl = new DeterministicController();
        ctrl.configureDeterminism({
            seed: 70707n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 50,
            checkpointIntervalFrames: 4,
            wasmLoader: baseLoader,
        });
        await ctrl.loadSwf(swfBytes);
        ctrl.enableRollbackBuffer(16, 1);

        // Record an input on frame 2, then advance with stepFrames & stepUntil
        ctrl.stepFrames(2, { renderLastOnly: true });
        ctrl.stepFrame([{ kind: "mouse_move", x: 42, y: 24, playerId: 1 }], {
            render: false,
        });
        const frameAfter5 = ctrl.stepFrames(2, { renderLastOnly: true });
        assert.strictEqual(frameAfter5, 5);
        assert.strictEqual(ctrl.getFrameIndex(), 5);

        // stepUntil advances to frame 9 (and is a safe no-op if already at/past target)
        const frameAfter9 = ctrl.stepUntil(9, { renderLastOnly: true });
        assert.strictEqual(frameAfter9, 9);
        assert.strictEqual(ctrl.stepUntil(5), 9);

        // getRecordedEvents slicing preserves player_id
        const allEvs = ctrl.getRecordedEvents();
        assert.strictEqual(allEvs.length, 1);
        assert.strictEqual(allEvs[0]?.frame, 2);
        assert.strictEqual(allEvs[0]?.player_id, 1);
        assert.deepStrictEqual(ctrl.getRecordedEvents(3, 9), []);

        // getVirtualTimeMs (9 frames @ 50 fps = 180 ms)
        const vtime = ctrl.getVirtualTimeMs();
        assert.ok(Math.abs(vtime.elapsedMs - 180) < 1e-3);
        assert.strictEqual(vtime.epochMs, 1_700_000_000_180);
        assert.strictEqual(vtime.frameIndex, 9);
        assert.strictEqual(vtime.effectiveFps, 50);

        // getMemoryStats
        const memStats = ctrl.getMemoryStats();
        assert.ok(memStats.wasmBytes > 0);
        assert.ok(memStats.baselineT0Bytes > 0);
        assert.ok(memStats.rollbackRingCount > 0);
        assert.ok(memStats.checkpointCount >= 2);
        assert.ok(memStats.shapeCount + memStats.bitmapCount > 0);

        // saveStateDelta({ includeRecipe: false }) vs full saveStateDelta()
        const fullSave = await ctrl.saveStateDelta();
        const deltaOnlySave = await ctrl.saveStateDelta({ includeRecipe: false });
        assert.ok(
            deltaOnlySave.byteLength < fullSave.byteLength,
            "Delta-only RFSS should be smaller than recipe-bearing RFSS",
        );
        const fullInfo = await inspectSaveState(fullSave);
        const deltaOnlyInfo = await DeterministicController.inspectSaveState(deltaOnlySave);
        assert.strictEqual(fullInfo.hasCanonicalRecipe, true);
        assert.strictEqual(deltaOnlyInfo.hasCanonicalRecipe, false);
        assert.strictEqual(deltaOnlyInfo.hasPageDelta, true);
        assert.strictEqual(deltaOnlyInfo.header.frame_index, 9);
        assert.strictEqual(deltaOnlyInfo.header.seed_lo, 70707);

        // Delta-only save restores cleanly in fast-delta mode on a same-build peer
        const peer = new DeterministicController();
        peer.configureDeterminism({
            seed: 70707n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 50,
            wasmLoader: baseLoader,
        });
        await peer.loadSwf(swfBytes);
        const loadDeltaOnly = await peer.loadStateDelta(deltaOnlySave);
        assert.strictEqual(loadDeltaOnly.mode, "fast-delta");
        assert.strictEqual(peer.getFrameIndex(), 9);
        assert.strictEqual(peer.getStateHash(), ctrl.getStateHash());

        ctrl.destroy();
        peer.destroy();
    });


    it("Review round P0-P2: delta-only save clears phantom inputs, internal resim suppresses observers/frame events, try/finally saveStateDelta scrub, atomic frame-0 importSols, inFlightOps guard, countDirtyPages, and predicate stepUntil", async function () {
        this.timeout(90_000);
        const baseLoader = makeNodeWasmLoader();
        const dateSwfPath = path.join(repoRoot, "tests/tests/swfs/avm1/date/test.swf");
        if (!baseLoader || !fs.existsSync(dateSwfPath)) {
            this.skip();
            return;
        }
        const dateSwf = new Uint8Array(fs.readFileSync(dateSwfPath));

        // 1. P0 #1: loading delta-only save (includeRecipe: false) clears stale #recordedInputsByFrame
        //    and stepping with empty inputs deletes any pre-existing entry at frameBefore.
        const ctrl = new DeterministicController();
        ctrl.configureDeterminism({
            seed: 81818n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 50,
            wasmLoader: baseLoader,
        });
        await ctrl.loadSwf(dateSwf);
        ctrl.enableRollbackBuffer(20, 1);

        for (let f = 0; f < 3; f++) {
            ctrl.stepFrame(
                f === 1 ? [{ kind: "mouse_move", x: 10, y: 10 }] : [],
                { render: true },
            );
        }
        const deltaOnlyAt3 = await ctrl.saveStateDelta({ includeRecipe: false });
        for (let f = 3; f < 10; f++) {
            ctrl.stepFrame([{ kind: "mouse_move", x: f * 10, y: f * 5 }], {
                render: true,
            });
        }
        assert.ok(ctrl.getRecordedEvents().length >= 8);

        const loaded = await ctrl.loadStateDelta(deltaOnlyAt3);
        assert.strictEqual(loaded.mode, "fast-delta");
        assert.strictEqual(ctrl.getFrameIndex(), 3);
        assert.deepStrictEqual(
            ctrl.getRecordedEvents(),
            [],
            "Loading delta-only save must clear stale host input history",
        );

        // Step frames 3..10 with empty inputs -> zero phantom inputs in getRecordedEvents()
        ctrl.stepFrames(7, { renderLastOnly: true });
        assert.deepStrictEqual(ctrl.getRecordedEvents(), []);

        // 2. P1 #2: internal resimulation / seek / rebuild suppresses traceObserver & on("frame")
        const traces: string[] = [];
        const frameEvents: number[] = [];
        ctrl.setTraceObserver((m) => traces.push(m));
        const offFrame = ctrl.on("frame", ({ frameIndex }) =>
            frameEvents.push(frameIndex),
        );

        // Fresh load with rollback & live stepping (must emit traces + frame events)
        await ctrl.loadSwf(dateSwf);
        ctrl.enableRollbackBuffer(20, 1);
        for (let f = 0; f < 6; f++) {
            ctrl.stepFrame([], { render: true });
        }
        assert.ok(traces.length > 0, "Live stepping should emit traceObserver callbacks");
        assert.deepStrictEqual(frameEvents, [1, 2, 3, 4, 5, 6]);

        traces.length = 0;
        frameEvents.length = 0;
        await ctrl.rollbackAndResimulate(2, {
            2: [{ kind: "mouse_move", x: 5, y: 5 }],
        });
        assert.strictEqual(
            traces.length,
            0,
            "rollbackAndResimulate() must not re-fire traceObserver during internal resimulation",
        );
        assert.strictEqual(
            frameEvents.length,
            0,
            "rollbackAndResimulate() must not emit live on('frame') events during internal resimulation",
        );

        await ctrl.seekLiveFrame(3);
        assert.strictEqual(traces.length, 0);
        assert.strictEqual(frameEvents.length, 0);

        const replayForSeek = await ctrl.exportReplay();
        await ctrl.loadReplay(replayForSeek);
        await ctrl.seekReplay(5);
        assert.strictEqual(
            traces.length,
            0,
            "loadReplay()/seekReplay() internal rebuild must not fire traceObserver",
        );
        assert.strictEqual(
            frameEvents.length,
            0,
            "loadReplay()/seekReplay() internal rebuild must not emit on('frame')",
        );
        offFrame();

        // 3. P1 #5: frame-0 importSols() clears loaded replay & stays atomic if boot fails
        await ctrl.loadReplay(replayForSeek); // loads at frame 0
        assert.strictEqual(ctrl.getFrameIndex(), 0);
        assert.strictEqual(ctrl.getReplayState().loaded, true);
        await ctrl.importSols([["fresh/f0", new Uint8Array([4, 5, 6])]]);
        assert.strictEqual(
            ctrl.getReplayState().loaded,
            false,
            "Frame-0 importSols() must clear any previously loaded replay state",
        );
        const solsAfterImport = await ctrl.exportSols();
        assert.ok(solsAfterImport.some(([k]) => k === "fresh/f0"));

        // 4. P2: predicate-based stepUntil(ctx => ...) + maxFrames + countDirtyPages + inFlightOps guard
        await ctrl.loadSwf(dateSwf);
        const stopFrame = ctrl.stepUntil((ctx) => ctx.frameIndex >= 7, {
            maxFrames: 20,
            renderLastOnly: true,
        });
        assert.strictEqual(stopFrame, 7);
        assert.strictEqual(
            ctrl.stepUntil((ctx) => ctx.frameIndex >= 7),
            7,
            "Already-satisfied predicate must be a no-op",
        );
        const cappedFrame = ctrl.stepUntil(() => false, { maxFrames: 3 });
        assert.strictEqual(cappedFrame, 10, "stepUntil predicate must honor maxFrames");

        // Observation purity: getVirtualTimeMs() and getMemoryStats() must never perturb getStateHash()
        const hashBeforeObs = ctrl.getStateHash();
        const vtObs = ctrl.getVirtualTimeMs();
        const stats = ctrl.getMemoryStats();
        assert.ok(vtObs.elapsedMs > 0);
        assert.ok(stats.dirtyPageCount >= 0);
        assert.strictEqual(
            ctrl.getStateHash(),
            hashBeforeObs,
            "getVirtualTimeMs() / getMemoryStats() must touch zero WASM linear memory / shadow stack",
        );

        // Synchronous stepFrame() / stepFrames() / stepUntil() during in-flight async op must throw
        const inFlightSave = ctrl.saveStateDelta();
        assert.throws(
            () => ctrl.stepFrame(),
            /async deterministic VM operation is in progress/,
        );
        assert.throws(
            () => ctrl.stepFrames(1),
            /async deterministic VM operation is in progress/,
        );
        assert.throws(
            () => ctrl.stepUntil(12),
            /async deterministic VM operation is in progress/,
        );
        await inFlightSave;
        ctrl.destroy();

        // 5. P1 #4 & P1 #5 atomic failure recovery: saveStateDelta() scrubs WASM RAM on export_sols_json throw,
        //    and frame-0 importSols() rolls back cleanly if reboot fails.
        let failExportSols = false;
        let failBootCount = 0;
        let capturedMem: WebAssembly.Memory | null = null;
        const faultLoader: () => Promise<DetVmWasmBinding> = async () => {
            if (failBootCount > 0) {
                failBootCount--;
                throw new Error("simulated boot failure");
            }
            const b = await baseLoader();
            capturedMem = b.memory;
            const origCtor = b.WasmDeterministicVm;
            const origNewOpts = origCtor.new_with_options;
            if (origNewOpts) {
                const wrappedCtor = Object.assign(
                    Object.create(Object.getPrototypeOf(origCtor)),
                    origCtor,
                    {
                        new_with_options: (
                            ...args: Parameters<NonNullable<typeof origNewOpts>>
                        ) => {
                            const inst = origNewOpts.apply(origCtor, args);
                            const origExport = inst.export_sols_json.bind(inst);
                            const origSolCount = inst.sol_count?.bind(inst);
                            inst.sol_count = () =>
                                failExportSols ? 1 : (origSolCount ? origSolCount() : 0);
                            inst.export_sols_json = () => {
                                if (failExportSols && capturedMem) {
                                    const view = new Uint8Array(capturedMem.buffer);
                                    view[view.length - 1] ^= 0xff;
                                    throw new Error("simulated export_sols_json failure");
                                }
                                return origExport();
                            };
                            return inst;
                        },
                    },
                );
                return { ...b, WasmDeterministicVm: wrappedCtor };
            }
            return b;
        };

        const ctrlFault = new DeterministicController();
        ctrlFault.configureDeterminism({
            seed: 91919n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: faultLoader,
        });
        await ctrlFault.loadSwf(dateSwf);
        const hashAt0 = ctrlFault.getStateHash();
        failBootCount = 1;
        await assert.rejects(
            () => ctrlFault.importSols([["bad/slot", new Uint8Array([1])]]),
            /simulated boot failure/,
        );
        assert.strictEqual(
            ctrlFault.getStateHash(),
            hashAt0,
            "Failed frame-0 importSols() must restore prior live VM cleanly",
        );
        const solsAfterFailedImport = await ctrlFault.exportSols();
        assert.ok(!solsAfterFailedImport.some(([k]) => k === "bad/slot"));

        ctrlFault.stepFrame([], { render: true });
        // Run one clean saveStateDelta() first so `prepare_for_snapshot()` GC settles;
        // then verify a throwing `export_sols_json()` restores exact post-GC WASM RAM in finally.
        await ctrlFault.saveStateDelta();
        const hashBeforeSaveThrow = ctrlFault.getStateHash();
        failExportSols = true;
        await assert.rejects(
            () => ctrlFault.saveStateDelta(),
            /simulated export_sols_json failure/,
        );
        failExportSols = false;
        assert.strictEqual(
            ctrlFault.getStateHash(),
            hashBeforeSaveThrow,
            "saveStateDelta() must scrub WASM RAM in finally if export_sols_json() throws",
        );

        // Sanity-check exported countDirtyPages() directly
        assert.strictEqual(
            countDirtyPages(new Uint8Array(8192), new Uint8Array(8192)),
            0,
        );
        const changed = new Uint8Array(8192);
        changed[4096] = 1;
        assert.strictEqual(countDirtyPages(new Uint8Array(8192), changed), 1);

        ctrlFault.destroy();
    });

    it("Round 4 hardening: predicate stepUntil RAM purity, TLV 0x0008 swfUrl, #historyStartFrame guards, importSols modes, observer suppression, checkpoint frame_index check, compileDetVmModule, and fixed_fps validation", async function () {
        this.timeout(45_000);
        const dateSwfPath = path.join(repoRoot, "tests/tests/swfs/avm1/date/test.swf");
        if (!fs.existsSync(detVmWasmPath) || !fs.existsSync(dateSwfPath)) {
            this.skip();
        }
        const dateSwf = new Uint8Array(fs.readFileSync(dateSwfPath));
        const cfgBase = {
            seed: 44444n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: makeNodeWasmLoader(),
        };

        // 1. Predicate stepUntil(..., { renderLastOnly: true }) scrubs render_current_frame()
        //    so hash matches what the predicate observed AND matches an identical headless peer!
        const ctrlPred = new DeterministicController();
        const ctrlHeadless = new DeterministicController();
        ctrlPred.configureDeterminism(cfgBase);
        ctrlHeadless.configureDeterminism(cfgBase);
        await ctrlPred.loadSwf(dateSwf);
        await ctrlHeadless.loadSwf(dateSwf);
        let hashObservedInPred = "";
        let logicalObservedInPred = "";
        const reached = ctrlPred.stepUntil(
            (ctx) => {
                if (ctx.frameIndex === 6) {
                    hashObservedInPred = ctrlPred.getStateHash();
                    logicalObservedInPred = ctrlPred.getLogicalStateHash();
                    return true;
                }
                return false;
            },
            { renderLastOnly: true },
        );
        assert.strictEqual(reached, 6);
        for (let i = 0; i < 6; i++) {
            ctrlHeadless.stepFrame([], { render: false });
        }
        assert.strictEqual(
            ctrlPred.getStateHash(),
            hashObservedInPred,
            "stepUntil(predicate, { renderLastOnly: true }) must scrub render_current_frame() RAM mutations",
        );
        assert.strictEqual(
            ctrlPred.getLogicalStateHash(),
            logicalObservedInPred,
            "stepUntil(predicate, { renderLastOnly: true }) must preserve logical hash observed in predicate",
        );
        assert.strictEqual(
            ctrlPred.getStateHash(),
            ctrlHeadless.getStateHash(),
            "stepUntil(predicate, { renderLastOnly: true }) must match headless stepFrame(..., { render: false })",
        );
        ctrlPred.destroy();
        ctrlHeadless.destroy();

        // 2. TLV 0x0008 custom swfUrl persists across RFRP/RFSS and triggers T0 sync on loadStateDelta;
        //    canonical default URL omits TLV 0x0008.
        const customUrl = "https://custom.example.org/games/custom_arena.swf";
        const ctrlCustom = new DeterministicController();
        ctrlCustom.configureDeterminism({ ...cfgBase, swfUrl: customUrl });
        await ctrlCustom.loadSwf(dateSwf);
        ctrlCustom.stepFrames(4, { renderLastOnly: false });
        const customReplay = await ctrlCustom.exportReplay();
        const customSave = await ctrlCustom.saveStateDelta();
        // Capture post-saveStateDelta hash (saveStateDelta compacts GC via prepare_for_snapshot()).
        const customHash = ctrlCustom.getStateHash();
        const repInfo = await inspectReplay(customReplay);
        const saveInfo = await inspectSaveState(customSave);
        assert.strictEqual(repInfo.header.swf_url, customUrl);
        assert.strictEqual(saveInfo.header.swf_url, customUrl);
        assert.strictEqual(saveInfo.header.state_hash, customHash);

        // Receiver booted with default canonical URL must auto-sync T0 to customUrl on loadStateDelta & loadReplay!
        const ctrlReceiver = new DeterministicController();
        ctrlReceiver.configureDeterminism(cfgBase);
        await ctrlReceiver.loadSwf(dateSwf);
        const defaultRepInfo = await inspectReplay(await ctrlReceiver.exportReplay());
        assert.strictEqual(
            defaultRepInfo.header.swf_url ?? null,
            null,
            "Canonical default swfUrl should omit TLV 0x0008",
        );
        const loadRes = await ctrlReceiver.loadStateDelta(customSave);
        assert.strictEqual(loadRes.mode, "fast-delta");
        assert.strictEqual(ctrlReceiver.getStateHash(), customHash);
        const reExportedSaveInfo = await inspectSaveState(
            await ctrlReceiver.saveStateDelta(),
        );
        assert.strictEqual(reExportedSaveInfo.header.swf_url, customUrl);

        await ctrlReceiver.loadReplay(customReplay);
        await ctrlReceiver.seekReplay(4);
        assert.strictEqual(
            ctrlReceiver.getLogicalStateHash(),
            ctrlCustom.getLogicalStateHash(),
        );
        ctrlCustom.destroy();
        ctrlReceiver.destroy();

        // 3. Delta-only loadStateDelta() sets #historyStartFrame and blocks incomplete exports / pre-origin seeks
        const ctrlSrc = new DeterministicController();
        const ctrlDst = new DeterministicController();
        ctrlSrc.configureDeterminism(cfgBase);
        ctrlDst.configureDeterminism(cfgBase);
        await ctrlSrc.loadSwf(dateSwf);
        await ctrlDst.loadSwf(dateSwf);
        ctrlSrc.stepFrames(5, { renderLastOnly: false });
        const deltaOnly = await ctrlSrc.saveStateDelta({ includeRecipe: false });
        await ctrlDst.loadStateDelta(deltaOnly);
        await assert.rejects(
            () => ctrlDst.exportReplay(),
            /delta-only save state at frame 5/,
        );
        await assert.rejects(
            () => ctrlDst.saveStateDelta({ includeRecipe: true }),
            /includeRecipe: false/,
        );
        // Saving another delta-only snapshot MUST still succeed!
        const chainedDeltaOnly = await ctrlDst.saveStateDelta({
            includeRecipe: false,
        });
        assert.ok(chainedDeltaOnly.byteLength > 0);
        ctrlDst.enableRollbackBuffer(10, 1);
        ctrlDst.stepFrames(3, { renderLastOnly: false }); // frames 5 -> 8
        await assert.rejects(
            () => ctrlDst.seekLiveFrame(2),
            /before delta-only save state origin frame 5/,
        );
        await assert.rejects(
            () => ctrlDst.rollbackAndResimulate(3, {}),
            /before delta-only save state origin frame 5/,
        );
        // Seeking within post-snapshot rollback history (frame 6 >= 5) MUST succeed!
        assert.strictEqual(await ctrlDst.seekLiveFrame(6), 6);
        ctrlSrc.destroy();
        ctrlDst.destroy();

        // 4. importSols() consistent merge (default) vs replace at frame 0 and mid-session
        const ctrlSol = new DeterministicController();
        ctrlSol.configureDeterminism({
            ...cfgBase,
            initialSols: [["slot_a", [1, 2]]],
        });
        await ctrlSol.loadSwf(dateSwf);
        await ctrlSol.importSols([["slot_b", [3, 4]]]); // default merge at frame 0
        let sols = await ctrlSol.exportSols();
        assert.strictEqual(sols.length, 2);
        await ctrlSol.importSols([["slot_c", [5]]], { mode: "replace" }); // replace at frame 0
        sols = await ctrlSol.exportSols();
        assert.strictEqual(sols.length, 1);
        assert.strictEqual(sols[0]![0], "slot_c");

        ctrlSol.stepFrame([], { render: true }); // frame 1 (mid-session)
        await ctrlSol.importSols([["slot_d", [6, 7]]]); // default merge mid-session
        sols = await ctrlSol.exportSols();
        assert.strictEqual(sols.length, 2);
        assert.ok(sols.some(([k]) => k === "slot_c"));
        assert.ok(sols.some(([k]) => k === "slot_d"));
        await ctrlSol.importSols([["slot_e", [8]]], { mode: "replace" }); // replace mid-session
        sols = await ctrlSol.exportSols();
        assert.strictEqual(sols.length, 1);
        assert.strictEqual(sols[0]![0], "slot_e");
        ctrlSol.destroy();

        // 5. Internal reboots suppress preload traceObserver emissions
        const ctrlObs = new DeterministicController();
        const traces: string[] = [];
        ctrlObs.setTraceObserver((m) => traces.push(m));
        ctrlObs.configureDeterminism(cfgBase);
        await ctrlObs.loadSwf(dateSwf);
        ctrlObs.stepFrames(2, { renderLastOnly: false });
        const repObs = await ctrlObs.exportReplay();
        const countBeforeInternalLoad = traces.length;
        await ctrlObs.loadReplay(repObs);
        await ctrlObs.seekReplay(2);
        assert.strictEqual(
            traces.length,
            countBeforeInternalLoad,
            "Internal #bootFreshVm / #rebuildToFrame reboots must suppress preload trace observers",
        );
        ctrlObs.destroy();

        // 6. seekReplay() detects corrupt checkpoint whose embedded frame_index != header.frame_index
        const ctrlCp = new DeterministicController();
        ctrlCp.configureDeterminism({
            ...cfgBase,
            checkpointIntervalFrames: 2,
        });
        await ctrlCp.loadSwf(dateSwf);
        ctrlCp.stepFrames(4, { renderLastOnly: false });
        const goodRep = await ctrlCp.exportReplay();
        const parsedGood = await parseReplayEnvelope(goodRep);
        assert.ok(parsedGood.checkpointDeltasGz.length >= 2);
        // Craft a replay where the frame-4 checkpoint claims frame_index=4 with matching hash,
        // but actually embeds the frame-2 page delta (so vm.frame_index() === 2 !== 4)!
        const cp2Meta = parsedGood.header.checkpoints![0]!;
        const cp2DeltaGz = parsedGood.checkpointDeltasGz[0]!;
        const forgedReplay = await encodeReplayEnvelope({
            wasmBuildId: parsedGood.header.wasm_build_id,
            ruffleCommit: parsedGood.header.ruffle_commit,
            swfSha256Hex: parsedGood.header.swf_sha256,
            seed: cfgBase.seed,
            startEpochMs: cfgBase.startEpochMs,
            fixedFps: parsedGood.header.fixed_fps,
            totalFrames: parsedGood.header.total_frames,
            initialSols: parsedGood.header.initial_sols,
            checkpoints: [
                {
                    frameIndex: 4,
                    stateHash: BigInt("0x" + cp2Meta.state_hash),
                    pageDeltaGz: cp2DeltaGz,
                },
            ],
            events: parsedGood.header.stamped_events ?? [],
        });
        await ctrlCp.loadReplay(forgedReplay);
        await ctrlCp.seekReplay(4);
        assert.strictEqual(
            ctrlCp.frameIndex,
            4,
            "seekReplay() must reject frame_index-mismatched checkpoint and fall back to T0 rebuild",
        );
        assert.strictEqual(ctrlCp.getReplayState().lastSeekUsedCheckpoint, false);
        ctrlCp.destroy();

        // 7. compileDetVmModule() pairs precompiled WebAssembly.Module with content-hashed wasmBuildId
        const rawWasm = fs.readFileSync(detVmWasmPath);
        const compiled = await compileDetVmModule(rawWasm);
        assert.ok(compiled.module instanceof WebAssembly.Module);
        const expectedBuildId = await computeWasmBuildIdFromBytes(rawWasm);
        assert.strictEqual(compiled.wasmBuildId, expectedBuildId);

        // 8. JS codec rejects non-finite / negative fixed_fps on RFRP and RFSS
        for (const badFps of [Number.NaN, Number.POSITIVE_INFINITY, -60]) {
            const badRep = await encodeReplayEnvelope({
                wasmBuildId: "build-1",
                ruffleCommit: "abc",
                swfSha256Hex: "0".repeat(64),
                seed: 1n,
                startEpochMs: 1_700_000_000_000,
                fixedFps: badFps,
                totalFrames: 0,
                initialSols: [],
                checkpoints: [],
                events: [],
            });
            await assert.rejects(
                () => parseReplayEnvelope(badRep),
                /Invalid replay fixed_fps/,
            );

            const badSave = await encodeSaveStateEnvelope({
                wasmBuildId: "build-1",
                ruffleCommit: "abc",
                swfSha256Hex: "0".repeat(64),
                frameIndex: 0,
                seed: 1n,
                startEpochMs: 1_700_000_000_000,
                fixedFps: badFps,
                rawMemLen: 65536,
                stateHash: 0n,
                canonicalRecipe: new Uint8Array(0),
                pageDeltaGz: null,
                sols: [],
            });
            assert.throws(
                () => parseSaveStateEnvelope(badSave),
                /Invalid save state fixed_fps/,
            );
        }
    });


    it("Round 5 fixes: object-fit pointer mapping, atomic bounds check, preserveLiveState, checkpoint rewind, speed, coalescing, digests, stepUntilAsync", async function () {
        this.timeout(90_000);
        const loader = makeNodeWasmLoader();
        const dateSwfPath = path.join(repoRoot, "tests/tests/swfs/avm1/date/test.swf");
        if (!loader || !fs.existsSync(dateSwfPath)) {
            this.skip();
            return;
        }
        const dateSwf = new Uint8Array(fs.readFileSync(dateSwfPath));

        // 1. CanvasAudioBridge object-fit: contain maps pointer events relative to fitted stage rect
        const bridge = new CanvasAudioBridge();
        const listeners = new Map<string, Array<(e: unknown) => void>>();
        const fakeCanvas = {
            width: 550,
            height: 400,
            tabIndex: 0,
            style: { objectFit: "contain" },
            getContext: () => null,
            // 1100x400 CSS box hosting 550x400 stage => scale=1, contentLeft=275, contentW=550
            getBoundingClientRect: () => ({
                left: 0,
                top: 0,
                width: 1100,
                height: 400,
            }),
            addEventListener: (type: string, fn: (e: unknown) => void) => {
                const list = listeners.get(type) ?? [];
                list.push(fn);
                listeners.set(type, list);
            },
            removeEventListener: () => {},
            setPointerCapture: () => {},
            focus: () => {},
        } as unknown as HTMLCanvasElement;
        const capturedEvents: ReplayInputEvent[] = [];
        bridge.attachCanvas(fakeCanvas, (ev) => capturedEvents.push(ev));
        // Click at exact center of CSS box (clientX=550, clientY=200) -> logical (275, 200)
        // Click at left edge of fitted stage (clientX=275, clientY=0) -> logical (0, 0)
        for (const fn of listeners.get("pointerdown") ?? []) {
            fn({ clientX: 275, clientY: 0, button: 0, pointerId: 1 });
            fn({ clientX: 550, clientY: 200, button: 0, pointerId: 1 });
        }
        assert.strictEqual(capturedEvents.length, 2);
        assert.deepStrictEqual(capturedEvents[0], {
            kind: "mouse_down",
            x: 0,
            y: 0,
            button: 0,
        });
        assert.deepStrictEqual(capturedEvents[1], {
            kind: "mouse_down",
            x: 275,
            y: 200,
            button: 0,
        });
        bridge.detachCanvas();

        // 2. applyPageDeltaToWasmMemory() validates bounds BEFORE mutating or growing WASM memory
        const mem = new WebAssembly.Memory({ initial: 1 });
        const view = new Uint8Array(mem.buffer);
        view.fill(0x5a);
        const baseline = new Uint8Array(65536).fill(0x11);
        // Header claims targetLen = 131072 (would grow memory!) and 1 dirty page whose payload (100 B) is truncated
        const truncatedDelta = new Uint8Array(16);
        const dv = new DataView(truncatedDelta.buffer);
        dv.setUint32(0, 131072, true);
        dv.setUint32(4, 1, true);
        dv.setUint32(8, 0, true); // pageIdx = 0
        dv.setUint16(12, 100, true); // pageLen = 100 > remaining 2 bytes
        assert.throws(
            () => applyPageDeltaToWasmMemory(baseline, truncatedDelta, mem),
            /Page delta out of bounds/,
        );
        assert.strictEqual(
            mem.buffer.byteLength,
            65536,
            "Invalid delta must not grow WebAssembly.Memory",
        );
        assert.strictEqual(
            new Uint8Array(mem.buffer)[0],
            0x5a,
            "Invalid delta must not overwrite WebAssembly.Memory",
        );

        // 3. saveStateDelta({ preserveLiveState: true }) is observation-pure on live getStateHash()
        const cfgBase = {
            seed: 0x55aa_1234n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: loader,
        };
        const ctrlA = new DeterministicController();
        const ctrlB = new DeterministicController();
        ctrlA.configureDeterminism(cfgBase);
        ctrlB.configureDeterminism(cfgBase);
        await ctrlA.loadSwf(dateSwf);
        await ctrlB.loadSwf(dateSwf);
        ctrlA.stepFrames(5, { renderLastOnly: false });
        ctrlB.stepFrames(5, { renderLastOnly: false });
        assert.strictEqual(ctrlA.getStateHash(), ctrlB.getStateHash());

        const hashBeforeSave = ctrlA.getStateHash();
        const pureSave = await ctrlA.saveStateDelta({ preserveLiveState: true });
        assert.strictEqual(
            ctrlA.getStateHash(),
            hashBeforeSave,
            "saveStateDelta({ preserveLiveState: true }) must not perturb live getStateHash()",
        );
        ctrlA.stepFrames(3, { renderLastOnly: false });
        ctrlB.stepFrames(3, { renderLastOnly: false });
        assert.strictEqual(
            ctrlA.getStateHash(),
            ctrlB.getStateHash(),
            "Peer taking preserveLiveState save must stay in lockstep with peer that did not",
        );
        const loadPureRes = await ctrlB.loadStateDelta(pureSave);
        assert.strictEqual(loadPureRes.mode, "fast-delta");
        assert.strictEqual(loadPureRes.frameIndex, 5);

        // 4. getLastFrameDigests(), diffRgbaFrames(), setPlaybackSpeed(), and stepUntilAsync()
        const digests = ctrlA.getLastFrameDigests();
        assert.ok(digests !== null);
        assert.strictEqual(digests.frameIndex, 8);
        assert.strictEqual(digests.renderDigest.length, 16);
        assert.strictEqual(digests.audioDigest.length, 16);

        const rgbaA = await ctrlA.renderFrameRgba();
        const rgbaSame = diffRgbaFrames(rgbaA.rgba, new Uint8Array(rgbaA.rgba));
        assert.strictEqual(rgbaSame.equal, true);
        assert.strictEqual(rgbaSame.mismatchPixels, 0);
        const rgbaMod = new Uint8Array(rgbaA.rgba);
        rgbaMod[0] = (rgbaMod[0]! + 10) & 0xff;
        const rgbaDiff = diffRgbaFrames(rgbaA.rgba, rgbaMod);
        assert.strictEqual(rgbaDiff.equal, false);
        assert.strictEqual(rgbaDiff.mismatchPixels, 1);

        assert.strictEqual(ctrlA.getPlaybackSpeed(), 1);
        ctrlA.setPlaybackSpeed(0.5);
        assert.strictEqual(ctrlA.getPlaybackSpeed(), 0.5);
        assert.throws(() => ctrlA.setPlaybackSpeed(-2), RangeError);
        assert.strictEqual(ctrlA.getPlaybackSpeed(), 0.5);

        const targetAfterAsync = await ctrlA.stepUntilAsync((ctx) => ctx.frameIndex >= 11);
        assert.strictEqual(targetAfterAsync, 11);

        // 5. #recordedCheckpoints reused in seekLiveFrame() and rollbackAndResimulate() past rollbackRing
        const ctrlCp = new DeterministicController();
        ctrlCp.configureDeterminism({
            ...cfgBase,
            checkpointIntervalFrames: 5,
            rollbackBufferFrames: 2,
        });
        await ctrlCp.loadSwf(dateSwf);
        for (let f = 0; f < 12; f++) {
            ctrlCp.stepFrame([], { render: true });
        }
        const hashAt12 = ctrlCp.getStateHash();
        // Frame 5 is older than rollbackRing (holds frames 10..11), so checkpoint at 5 is reused!
        await ctrlCp.rollbackAndResimulate(6, {}, { renderIntermediate: true });
        assert.strictEqual(ctrlCp.getFrameIndex(), 12);
        assert.strictEqual(ctrlCp.getStateHash(), hashAt12);
        const rewound = await ctrlCp.seekLiveFrame(5);
        assert.strictEqual(rewound, 5);
        ctrlCp.destroy();

        // 6. takeOverReplay() and seekLiveFrame() do NOT inject spurious key_up into #pendingLiveInputs
        const ctrlHold = new DeterministicController();
        ctrlHold.configureDeterminism({ ...cfgBase, rollbackBufferFrames: 10 });
        await ctrlHold.loadSwf(dateSwf);
        const holdListeners = new Map<string, Array<(e: unknown) => void>>();
        const holdCanvas = {
            width: 550,
            height: 400,
            tabIndex: 0,
            style: {},
            getContext: () => null,
            getBoundingClientRect: () => ({ left: 0, top: 0, width: 550, height: 400 }),
            addEventListener: (type: string, fn: (e: unknown) => void) => {
                const list = holdListeners.get(type) ?? [];
                list.push(fn);
                holdListeners.set(type, list);
            },
            removeEventListener: () => {},
            setPointerCapture: () => {},
            focus: () => {},
        } as unknown as HTMLCanvasElement;
        ctrlHold.attachCanvas(holdCanvas);
        ctrlHold.stepFrames(4, { renderLastOnly: false });
        for (const fn of holdListeners.get("keydown") ?? []) {
            fn({ code: "KeyZ", key: "z", location: 0, preventDefault: () => {} });
        }
        await ctrlHold.seekLiveFrame(2);
        // Stepping frame 2 with undefined inputs must NOT record a spurious key_up!
        ctrlHold.stepFrame(undefined, { render: true });
        assert.strictEqual(
            ctrlHold.getRecordedEvents(2, 2).length,
            0,
            "seekLiveFrame() must not inject synthetic key_up into #pendingLiveInputs",
        );

        // 7. Paused mouse_move coalescing + captureInputsWhilePaused: false
        for (let i = 0; i < 50; i++) {
            for (const fn of holdListeners.get("pointermove") ?? []) {
                fn({ clientX: i, clientY: i });
            }
        }
        ctrlHold.stepFrame(undefined, { render: false });
        const coalescedEvs = ctrlHold.getRecordedEvents(3, 3);
        assert.strictEqual(
            coalescedEvs.length,
            1,
            "Consecutive paused mouse_move events must coalesce to 1 event",
        );
        ctrlHold.destroy();

        const ctrlNoPaused = new DeterministicController();
        ctrlNoPaused.configureDeterminism({
            ...cfgBase,
            captureInputsWhilePaused: false,
        });
        await ctrlNoPaused.loadSwf(dateSwf);
        const npListeners = new Map<string, Array<(e: unknown) => void>>();
        const npCanvas = {
            ...holdCanvas,
            addEventListener: (type: string, fn: (e: unknown) => void) => {
                const list = npListeners.get(type) ?? [];
                list.push(fn);
                npListeners.set(type, list);
            },
        } as unknown as HTMLCanvasElement;
        ctrlNoPaused.attachCanvas(npCanvas);
        for (const fn of npListeners.get("keydown") ?? []) {
            fn({ code: "Space", key: " ", location: 0, preventDefault: () => {} });
        }
        ctrlNoPaused.stepFrame(undefined, { render: false });
        assert.strictEqual(ctrlNoPaused.getRecordedEvents(0, 0).length, 0);
        ctrlNoPaused.destroy();

        ctrlA.destroy();
        ctrlB.destroy();
    });

    it("Round 6: TextControl codec/mapping, seekReplay after takeOverReplay, setPlaybackSpeed bounds, render-invariant logical hash, and effective rawMemLen", async function () {
        // 1. mapWebKeyToTextControl + binary round-trip for TextControl (tag 10)
        assert.strictEqual(
            mapWebKeyToTextControl("Backspace", "Backspace", false, false),
            TEXT_CONTROL_CODE.Backspace,
        );
        assert.strictEqual(
            mapWebKeyToTextControl("Delete", "Delete", true, false),
            TEXT_CONTROL_CODE.DeleteWord,
        );
        assert.strictEqual(
            mapWebKeyToTextControl("ArrowLeft", "ArrowLeft", true, true),
            TEXT_CONTROL_CODE.SelectLeftWord,
        );
        assert.strictEqual(
            mapWebKeyToTextControl("ر", "KeyV", true, false),
            TEXT_CONTROL_CODE.Paste,
            "Ctrl+KeyV must map to Paste regardless of keyboard layout",
        );
        assert.strictEqual(
            mapWebKeyToTextControl("a", "KeyA", false, false),
            null,
        );

        const tcEvents: ReplayInputEvent[] = [
            { kind: "text_input", codepoint: 0x41 },
            { kind: "text_control", code: TEXT_CONTROL_CODE.Backspace },
            { kind: "text_control", code: TEXT_CONTROL_CODE.SelectAll },
            { kind: "text_control", code: TEXT_CONTROL_CODE.Enter },
        ];
        const batch = encodeInputBatch(tcEvents);
        assert.ok(batch.byteLength > 0);
        const encReplay = await encodeReplayEnvelope({
            wasmBuildId: "r6-test",
            ruffleCommit: "r6",
            swfSha256Hex: "11".repeat(32),
            seed: 42n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            totalFrames: 4,
            initialSols: [],
            checkpoints: [],
            events: tcEvents.map((ev, i) => ({
                frame: i,
                player_id: 0,
                event: ev,
            })),
        });
        const parsedReplay = await parseReplayEnvelope(encReplay);
        assert.deepStrictEqual(
            (parsedReplay.header.stamped_events ?? []).map((s) => s.event),
            tcEvents,
        );

        // 2. setPlaybackSpeed validation (RangeError + [0.1, 16] clamp)
        const swfPath = path.join(repoRoot, "tests/tests/swfs/avm2/bitmapdata_draw/test.swf");
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));
        const cfgBase = {
            seed: 9001n,
            startEpochMs: 1_700_000_000_000,
            fixedFps: 60,
            wasmLoader: makeNodeWasmLoader(),
        };
        const ctrl = new DeterministicController();
        ctrl.configureDeterminism(cfgBase);
        await ctrl.loadSwf(swfBytes);

        assert.throws(() => ctrl.setPlaybackSpeed(0), RangeError);
        assert.throws(() => ctrl.setPlaybackSpeed(-2), RangeError);
        assert.throws(() => ctrl.setPlaybackSpeed(Number.NaN), RangeError);
        assert.throws(() => ctrl.setPlaybackSpeed(Number.POSITIVE_INFINITY), RangeError);
        ctrl.setPlaybackSpeed(0.01);
        assert.strictEqual(ctrl.getPlaybackSpeed(), 0.1);
        ctrl.setPlaybackSpeed(9999);
        assert.strictEqual(ctrl.getPlaybackSpeed(), 16);
        ctrl.setPlaybackSpeed(1);

        // 3. Headless (render:false) vs rendered (render:true) logical_state_hash invariance
        const ctrlHeadless = new DeterministicController();
        ctrlHeadless.configureDeterminism(cfgBase);
        await ctrlHeadless.loadSwf(swfBytes);
        for (let f = 0; f < 8; f++) {
            ctrl.stepFrame([], { render: true });
            ctrlHeadless.stepFrame([], { render: false });
            assert.strictEqual(
                ctrl.getLogicalStateHash(),
                ctrlHeadless.getLogicalStateHash(),
                `Logical hash must match on frame ${f + 1} between render:true and render:false`,
            );
        }

        // 4. seekReplay() after takeOverReplay() resets takenOver:false cleanly
        const rpBytes = await ctrl.exportReplay();
        await ctrl.loadReplay(rpBytes);
        await ctrl.seekReplay(4);
        ctrl.takeOverReplay();
        assert.strictEqual(ctrl.getReplayState().takenOver, true);
        await ctrl.seekReplay(2);
        assert.strictEqual(
            ctrl.getReplayState().takenOver,
            false,
            "seekReplay() after takeOverReplay() must restore replay mode",
        );
        ctrl.playReplay();
        assert.strictEqual(ctrl.getReplayState().playing, true);
        ctrl.pauseReplay();

        // 5. saveStateDelta writes effective targetLen to RFSS.rawMemLen
        const saveBytes = await ctrl.saveStateDelta({ preserveLiveState: true });
        const parsedSave = parseSaveStateEnvelope(saveBytes);
        assert.ok(parsedSave.header.raw_mem_len > 0);
        assert.ok(parsedSave.pageDeltaGz !== null);
        const rawDelta = await gzipDecompress(parsedSave.pageDeltaGz!);
        const deltaTargetLen = new DataView(
            rawDelta.buffer,
            rawDelta.byteOffset,
            4,
        ).getUint32(0, true);
        assert.strictEqual(
            parsedSave.header.raw_mem_len,
            deltaTargetLen,
            "RFSS.raw_mem_len must match pageDelta effective targetLen",
        );

        ctrl.destroy();
        ctrlHeadless.destroy();
    });

    it("Closure invariants: AltGr input, CSS object-position (1/2/4-token), and full DeterminismConfig parity including maxTimeoutChecks", async function () {
        // 1. AltGr (ctrlKey && altKey) must emit text_input and NEVER fire SelectAll/Copy/Paste
        const keyListeners = new Map<string, EventListener>();
        const keyCanvas = {
            width: 400,
            height: 200,
            style: { objectFit: "contain", objectPosition: "top" },
            getContext: () => null,
            getBoundingClientRect: () => ({ left: 0, top: 0, width: 400, height: 400 }),
            addEventListener: (type: string, fn: EventListener) => {
                keyListeners.set(type, fn);
            },
            removeEventListener: (type: string) => {
                keyListeners.delete(type);
            },
        } as unknown as HTMLCanvasElement;

        const keyCaptured: ReplayInputEvent[] = [];
        const keyBridge = new CanvasAudioBridge();
        keyBridge.attachCanvas(keyCanvas, (ev) => keyCaptured.push(ev));
        const keydown = keyListeners.get("keydown")!;
        assert.ok(keydown, "Expected keydown listener");

        // AltGr+Q -> "@" and Polish AltGr+A -> "ą" (must NOT emit SelectAll=16)
        keydown({
            code: "KeyQ",
            key: "@",
            location: 0,
            ctrlKey: true,
            altKey: true,
            metaKey: false,
            shiftKey: false,
        } as unknown as Event);
        keydown({
            code: "KeyA",
            key: "ą",
            location: 0,
            ctrlKey: true,
            altKey: true,
            metaKey: false,
            shiftKey: false,
        } as unknown as Event);
        // Real Ctrl+A (altKey: false) MUST still emit SelectAll=16
        keydown({
            code: "KeyA",
            key: "a",
            location: 0,
            ctrlKey: true,
            altKey: false,
            metaKey: false,
            shiftKey: false,
        } as unknown as Event);

        const textInputs = keyCaptured
            .filter((e): e is Extract<ReplayInputEvent, { kind: "text_input" }> => e.kind === "text_input")
            .map((e) => String.fromCodePoint(e.codepoint));
        const textControls = keyCaptured
            .filter((e): e is Extract<ReplayInputEvent, { kind: "text_control" }> => e.kind === "text_control")
            .map((e) => e.code);
        assert.deepStrictEqual(textInputs, ["@", "ą"]);
        assert.deepStrictEqual(textControls, [TEXT_CONTROL_CODE.SelectAll]);

        // 2. CSS object-position 1-token ("top", "right", "20%"), swapped 2-token ("top left"), and 4-token
        const ptrDown = keyListeners.get("pointerdown")!;
        assert.ok(ptrDown, "Expected pointerdown listener");
        const styleObj = keyCanvas.style as unknown as {
            objectFit: string;
            objectPosition: string;
        };
        // Set stage size via a tiny RFD2 header packet (200x100)
        const stagePkt = new Uint8Array(64);
        const dv = new DataView(stagePkt.buffer);
        stagePkt.set([0x52, 0x46, 0x44, 0x32], 0); // "RFD2"
        dv.setUint32(4, 200, true); // stageWidth
        dv.setUint32(8, 100, true); // stageHeight
        stagePkt[15] = 255; // clear alpha
        keyBridge.presentPacket(stagePkt);

        const probeClick = (
            objectFit: string,
            objectPosition: string,
            clientX: number,
            clientY: number,
        ): [number, number] => {
            styleObj.objectFit = objectFit;
            styleObj.objectPosition = objectPosition;
            keyCaptured.length = 0;
            ptrDown({ clientX, clientY, button: 0 } as unknown as Event);
            const ev = keyCaptured.find(
                (e): e is Extract<ReplayInputEvent, { kind: "mouse_down" }> =>
                    e.kind === "mouse_down",
            );
            assert.ok(ev, `Expected mouse_down for ${objectFit} ${objectPosition}`);
            return [ev.x, ev.y];
        };

        // object-fit: none -> contentW=200, contentH=100 inside 400x400 (freeX=200, freeY=300)
        assert.deepStrictEqual(probeClick("none", "top", 100, 0), [0, 0]);
        assert.deepStrictEqual(probeClick("none", "right", 200, 150), [0, 0]);
        assert.deepStrictEqual(probeClick("none", "20%", 40, 150), [0, 0]);
        assert.deepStrictEqual(probeClick("none", "top left", 0, 0), [0, 0]);
        assert.deepStrictEqual(
            probeClick("none", "right 10px bottom 20px", 190, 280),
            [0, 0],
        );
        keyBridge.destroy();

        if (!fs.existsSync(detVmJsPath) || !fs.existsSync(detVmWasmPath)) {
            this.skip();
        }

        // 3. Full DeterminismConfig round-trip parity invariant (including maxTimeoutChecks TLV 0x0009)
        const swfPath = path.join(repoRoot, "tests/tests/swfs/avm1/date/test.swf");
        const swfBytes = new Uint8Array(fs.readFileSync(swfPath));
        const wasmLoader = makeNodeWasmLoader();
        const fullCfg = {
            seed: 0x0001_0203_0405_0607n,
            startEpochMs: 1_712_345_678_000,
            fixedFps: 60,
            timezoneOffsetSecs: -18_000,
            maxTimeoutChecks: 1500,
            parameters: [
                ["stage", "final"],
                ["diff", "2"],
            ] as Array<[string, string]>,
            swfUrl: "https://example.test/config-parity/game.swf",
            initialSols: [["slot0", [0, 0xbf, 7, 8]]] as Array<[string, number[]]>,
            wasmLoader,
        };
        const ctrlSrc = new DeterministicController();
        const ctrlDst = new DeterministicController();
        try {
            ctrlSrc.configureDeterminism(fullCfg);
            await ctrlSrc.loadSwf(swfBytes);
            ctrlSrc.stepFrames(5, { renderLastOnly: true });
            assert.strictEqual(ctrlSrc.didLastFrameHitOpLimit(), false);

            const saveBlob = await ctrlSrc.saveStateDelta({ includeRecipe: true });
            const replayBlob = await ctrlSrc.exportReplay();
            const saveInfo = await inspectSaveState(saveBlob);
            const replayInfo = await inspectReplay(replayBlob);
            assert.strictEqual(saveInfo.header.max_timeout_checks, 1500);
            assert.strictEqual(replayInfo.header.max_timeout_checks, 1500);
            assert.strictEqual(saveInfo.header.timezone_offset_secs, -18_000);
            assert.strictEqual(replayInfo.header.timezone_offset_secs, -18_000);
            assert.strictEqual(
                saveInfo.header.swf_url,
                "https://example.test/config-parity/game.swf",
            );

            // Load onto a peer configured with COMPLETELY different seed/tz/url/cap -> must sync all knobs!
            ctrlDst.configureDeterminism({
                seed: 99n,
                startEpochMs: 1_600_000_000_000,
                fixedFps: 30,
                timezoneOffsetSecs: 3600,
                wasmLoader,
            });
            await ctrlDst.loadSwf(swfBytes);
            await ctrlDst.loadStateDelta(saveBlob);
            assert.strictEqual(ctrlDst.getLogicalStateHash(), ctrlSrc.getLogicalStateHash());

            // Re-exporting from ctrlDst MUST still carry maxTimeoutChecks === 1500
            const reExported = await inspectSaveState(
                await ctrlDst.saveStateDelta({ includeRecipe: true }),
            );
            assert.strictEqual(reExported.header.max_timeout_checks, 1500);
            assert.strictEqual(reExported.header.timezone_offset_secs, -18_000);
            assert.strictEqual(
                reExported.header.swf_url,
                "https://example.test/config-parity/game.swf",
            );

            // Replay path must also preserve maxTimeoutChecks === 1500
            await ctrlDst.loadReplay(replayBlob);
            await ctrlDst.seekReplay(5);
            assert.strictEqual(ctrlDst.getLogicalStateHash(), ctrlSrc.getLogicalStateHash());
            const reReplay = await inspectReplay(await ctrlDst.exportReplay());
            assert.strictEqual(reReplay.header.max_timeout_checks, 1500);

            // Clamping invariant: values >= 2^32 (like 4_294_967_296) must clamp
            // to 0xffff_ffff instead of wrapping modulo 2^32 to 0, and must be
            // forwarded directly into WasmDeterministicVm.new_with_options (so
            // frame-0 preload scripts are capped in WASM identically to native).
            let observedBootCap: number | undefined;
            const spyLoader = async () => {
                const b = await wasmLoader();
                const origNewOpts = b.WasmDeterministicVm.new_with_options;
                if (!origNewOpts) {
                    return b;
                }
                const SpyCtor = Object.assign(
                    function (
                        ...args: ConstructorParameters<typeof b.WasmDeterministicVm>
                    ) {
                        return new b.WasmDeterministicVm(...args);
                    } as unknown as typeof b.WasmDeterministicVm,
                    b.WasmDeterministicVm,
                    {
                        new_with_options: (
                            ...args: Parameters<NonNullable<typeof origNewOpts>>
                        ) => {
                            observedBootCap = args[12];
                            return origNewOpts(...args);
                        },
                    },
                );
                return { ...b, WasmDeterministicVm: SpyCtor };
            };
            const ctrlClamp = new DeterministicController();
            try {
                ctrlClamp.configureDeterminism({
                    seed: 77n,
                    startEpochMs: 1_700_000_000_000,
                    fixedFps: 30,
                    maxTimeoutChecks: 4_294_967_296, // 2^32 -> must clamp to 0xffff_ffff
                    wasmLoader: spyLoader,
                });
                await ctrlClamp.loadSwf(swfBytes);
                assert.strictEqual(observedBootCap, 0xffff_ffff);
                ctrlClamp.stepFrames(2, { renderLastOnly: true });
                const clampSave = await ctrlClamp.saveStateDelta({
                    includeRecipe: true,
                });
                const clampSaveInfo = await inspectSaveState(clampSave);
                assert.strictEqual(
                    clampSaveInfo.header.max_timeout_checks,
                    0xffff_ffff,
                );
                const clampReplayInfo = await inspectReplay(
                    await ctrlClamp.exportReplay(),
                );
                assert.strictEqual(
                    clampReplayInfo.header.max_timeout_checks,
                    0xffff_ffff,
                );
                // Re-loading the save onto the same controller must NOT see a
                // spurious 0 !== undefined t0ConfigMismatch.
                const loadRes = await ctrlClamp.loadStateDelta(clampSave);
                assert.strictEqual(loadRes.mode, "fast-delta");
            } finally {
                ctrlClamp.destroy();
            }
        } finally {
            ctrlSrc.destroy();
            ctrlDst.destroy();
        }
    });

    it("Multi-peer rollback netplay, wire input batching, and Layer-2/Layer-1 mid-match drop-in sync across interactive SWFs", async function () {
        this.timeout(90_000);
        const wasmLoader = makeNodeWasmLoader();
        const cases = [
            {
                name: "avm2_textfield_input",
                rel: "tests/tests/swfs/avm2/textfield_input_events/test.swf",
                frames: 36,
                midFrame: 18,
            },
            {
                name: "avm1_mouse_events",
                rel: "tests/tests/swfs/avm1/mouse_events/test.swf",
                frames: 36,
                midFrame: 18,
            },
            {
                name: "avm2_shared_object",
                rel: "tests/tests/swfs/avm2/shared_object/test.swf",
                frames: 32,
                midFrame: 16,
            },
        ];

        // Ground-truth per-frame combined inputs for P1 (local) + P2 (remote)
        const p1Inputs = (f: number): ReplayInputEvent[] => {
            switch (f) {
                case 2:
                    return [
                        { kind: "focus_gained" },
                        { kind: "mouse_move", x: 110.25, y: 75.5 },
                        { kind: "mouse_down", x: 110.25, y: 75.5, button: 0 },
                    ];
                case 4:
                    return [{ kind: "mouse_up", x: 110.25, y: 75.5, button: 0 }];
                case 8:
                    return [
                        { kind: "key_down", code: "KeyA", key: "a", location: 0 },
                        { kind: "text_input", codepoint: 97 },
                    ];
                case 12:
                    return [{ kind: "key_up", code: "KeyA", key: "a", location: 0 }];
                case 22:
                    return [
                        { kind: "mouse_move", x: 195.5, y: 120.75 },
                        { kind: "mouse_wheel", delta_lines: -2.0 },
                    ];
                case 26:
                    return [
                        { kind: "key_down", code: "KeyB", key: "b", location: 0 },
                        { kind: "text_input", codepoint: 98 },
                    ];
                case 29:
                    return [{ kind: "key_up", code: "KeyB", key: "b", location: 0 }];
                default:
                    return [];
            }
        };
        const p2Inputs = (f: number): ReplayInputEvent[] => {
            switch (f) {
                case 6:
                    return [
                        { kind: "mouse_move", x: 150.0, y: 95.0 },
                        { kind: "mouse_down", x: 150.0, y: 95.0, button: 0 },
                    ];
                case 9:
                    return [{ kind: "mouse_up", x: 150.0, y: 95.0, button: 0 }];
                case 14:
                    return [
                        { kind: "key_down", code: "ArrowRight", key: "ArrowRight", location: 0 },
                        { kind: "text_input", codepoint: 122 },
                    ];
                case 16:
                    return [
                        { kind: "key_up", code: "ArrowRight", key: "ArrowRight", location: 0 },
                        { kind: "text_control", code: 20 },
                    ];
                case 23:
                    return [
                        { kind: "key_down", code: "KeyC", key: "c", location: 0 },
                        { kind: "text_input", codepoint: 99 },
                    ];
                case 27:
                    return [{ kind: "key_up", code: "KeyC", key: "c", location: 0 }];
                default:
                    return [];
            }
        };

        for (const tc of cases) {
            const swfBytes = new Uint8Array(
                fs.readFileSync(path.join(repoRoot, tc.rel)),
            );
            const baseCfg = {
                seed: 0x0e7c0de1234n,
                startEpochMs: 1_715_000_000_000,
                fixedFps: 60,
                timezoneOffsetSecs: -18_000,
                maxTimeoutChecks: 2_000,
                wasmLoader,
            };

            const peerRef = new DeterministicController();
            const peerA = new DeterministicController();
            const peerB = new DeterministicController();
            const peerDropL2 = new DeterministicController();
            const peerDropL1 = new DeterministicController();
            try {
                for (const c of [peerRef, peerA, peerB, peerDropL2, peerDropL1]) {
                    c.configureDeterminism(baseCfg);
                    await c.loadSwf(swfBytes);
                }
                peerA.enableRollbackBuffer(64, 4);
                peerB.enableRollbackBuffer(64, 4);
                peerDropL2.enableRollbackBuffer(64, 4);

                let midSaveBlob: Uint8Array | null = null;
                const truthByFrame = new Map<number, ReplayInputEvent[]>();
                for (let f = 0; f < tc.frames; f++) {
                    const combined = [...p1Inputs(f), ...p2Inputs(f)];
                    // Wire-format sanity check: identical combined batch encodes identically
                    assert.deepStrictEqual(
                        encodeInputBatch(combined),
                        encodeInputBatch(JSON.parse(JSON.stringify(combined))),
                    );
                    truthByFrame.set(f, combined);
                }

                // 1. Reference peer plays linearly with zero rollbacks
                for (let f = 0; f < tc.frames; f++) {
                    peerRef.stepFrame(truthByFrame.get(f) ?? [], {
                        render: f + 1 === tc.frames,
                        playAudio: false,
                    });
                }

                // 2. Peer A (predicts P2=empty, receives P2 inputs 4 frames late -> overlapping rollbacks)
                for (let f = 0; f < tc.frames; f++) {
                    // Mispredict P2 as empty (or bogus mouse move on frame 23!)
                    const pred =
                        f === 23
                            ? [
                                  ...p1Inputs(f),
                                  { kind: "mouse_move" as const, x: 5.0, y: 5.0 },
                              ]
                            : p1Inputs(f);
                    peerA.stepFrame(pred, {
                        render: f + 1 === tc.frames,
                        playAudio: false,
                    });

                    // Deliver delayed remote P2 packets 4 frames late
                    const arriveFrame = f - 4;
                    if (arriveFrame >= 0 && (p2Inputs(arriveFrame).length > 0 || arriveFrame === 23)) {
                        const corr = new Map<number, ReplayInputEvent[]>();
                        corr.set(arriveFrame, truthByFrame.get(arriveFrame) ?? []);
                        await peerA.rollbackAndResimulate(arriveFrame, corr, {
                            renderFinal: f + 1 === tc.frames,
                        });
                    }

                    // At midFrame + 4, flush any remaining late packets <= midFrame so midFrame is settled,
                    // then export an observation-pure drop-in save for Peers C & D!
                    if (f + 1 === tc.midFrame) {
                        // First settle all frames 0..midFrame-1 on Peer A so midSaveBlob has ground truth
                        const settle = new Map<number, ReplayInputEvent[]>();
                        let earliest = tc.midFrame;
                        for (let k = Math.max(0, tc.midFrame - 4); k < tc.midFrame; k++) {
                            if (p2Inputs(k).length > 0) {
                                settle.set(k, truthByFrame.get(k) ?? []);
                                earliest = Math.min(earliest, k);
                            }
                        }
                        if (settle.size > 0) {
                            await peerA.rollbackAndResimulate(earliest, settle, {
                                renderFinal: false,
                            });
                        }
                        midSaveBlob = await peerA.saveStateDelta({
                            includeRecipe: true,
                            preserveLiveState: true,
                        });
                    }
                }
                // Flush any late remote packets from the last 4 frames on Peer A
                {
                    const tail = new Map<number, ReplayInputEvent[]>();
                    let earliest = tc.frames;
                    for (let k = Math.max(0, tc.frames - 4); k < tc.frames; k++) {
                        if (p2Inputs(k).length > 0 || k === 23) {
                            tail.set(k, truthByFrame.get(k) ?? []);
                            earliest = Math.min(earliest, k);
                        }
                    }
                    if (tail.size > 0) {
                        await peerA.rollbackAndResimulate(earliest, tail, {
                            renderFinal: true,
                        });
                    }
                }

                // 3. Peer B (different latency: predicts P1=empty, receives P1 inputs 5 frames late in bursts)
                for (let f = 0; f < tc.frames; f++) {
                    peerB.stepFrame(p2Inputs(f), {
                        render: f + 1 === tc.frames,
                        playAudio: false,
                    });
                    if ((f + 1) % 7 === 0 || f + 1 === tc.frames) {
                        const batch = new Map<number, ReplayInputEvent[]>();
                        let earliest = tc.frames;
                        const startK = Math.max(0, f - 6);
                        for (let k = startK; k <= f; k++) {
                            if (p1Inputs(k).length > 0) {
                                batch.set(k, truthByFrame.get(k) ?? []);
                                earliest = Math.min(earliest, k);
                            }
                        }
                        if (batch.size > 0) {
                            await peerB.rollbackAndResimulate(earliest, batch, {
                                renderFinal: f + 1 === tc.frames,
                            });
                        }
                    }
                }

                // 4. Drop-in Peer C joins mid-match via Layer-2 fast-delta AND rolls back once later!
                assert.ok(midSaveBlob !== null, `${tc.name}: expected midSaveBlob`);
                const l2Res = await peerDropL2.loadStateDelta(midSaveBlob);
                assert.strictEqual(l2Res.mode, "fast-delta", `${tc.name}: expected fast-delta drop-in`);
                assert.strictEqual(peerDropL2.getFrameIndex(), tc.midFrame);

                // 5. Drop-in Peer D joins mid-match via forced Layer-1 recipe-replay (different wasm_build_id)
                const parsedMid = parseSaveStateEnvelope(midSaveBlob);
                const midSeed =
                    (BigInt(parsedMid.header.seed_hi >>> 0) << 32n) |
                    BigInt(parsedMid.header.seed_lo >>> 0);
                const l1Blob = await encodeSaveStateEnvelope({
                    frameIndex: parsedMid.header.frame_index,
                    seed: midSeed,
                    startEpochMs: parsedMid.header.start_epoch_ms,
                    fixedFps: parsedMid.header.fixed_fps,
                    timezoneOffsetSecs: parsedMid.header.timezone_offset_secs ?? 0,
                    maxTimeoutChecks: parsedMid.header.max_timeout_checks ?? undefined,
                    swfSha256Hex: parsedMid.header.swf_sha256,
                    swfUrl: parsedMid.header.swf_url,
                    wasmBuildId: "forced-cross-version-build",
                    ruffleCommit: parsedMid.header.ruffle_commit,
                    rawMemLen: parsedMid.header.raw_mem_len,
                    stateHash: BigInt("0x" + parsedMid.header.state_hash),
                    pageDeltaGz: null,
                    canonicalRecipe: parsedMid.canonicalRecipe,
                    sols: [],
                });
                const l1Res = await peerDropL1.loadStateDelta(l1Blob);
                assert.strictEqual(l1Res.mode, "cross-version-recipe", `${tc.name}: expected cross-version-recipe drop-in`);
                assert.strictEqual(peerDropL1.getFrameIndex(), tc.midFrame);

                // Advance Drop-In Peers C & D from midFrame..frames (with Peer C doing a rollback at frame 23!)
                for (let f = tc.midFrame; f < tc.frames; f++) {
                    const isLast = f + 1 === tc.frames;
                    peerDropL1.stepFrame(truthByFrame.get(f) ?? [], {
                        render: isLast,
                        playAudio: false,
                    });
                    if (f === 23) {
                        // Intentionally mispredict on Peer C, then roll back at frame 27
                        peerDropL2.stepFrame(p1Inputs(f), { render: false, playAudio: false });
                    } else {
                        peerDropL2.stepFrame(truthByFrame.get(f) ?? [], {
                            render: isLast,
                            playAudio: false,
                        });
                    }
                    if (f === 27 && tc.midFrame <= 23) {
                        const corr = new Map<number, ReplayInputEvent[]>();
                        corr.set(23, truthByFrame.get(23) ?? []);
                        await peerDropL2.rollbackAndResimulate(23, corr, {
                            renderFinal: isLast,
                        });
                    }
                }

                // HARD ORACLE ASSERTIONS: ALL 5 PEERS MUST MATCH BIT-FOR-BIT!
                const refLogical = peerRef.getLogicalStateHash();
                const refDigests = peerRef.getLastFrameDigests();
                const refRgba = (await peerRef.renderFrameRgba()).rgba;
                const refSols = await peerRef.exportSols();

                for (const [label, peer] of [
                    ["peerA (4f rollback)", peerA],
                    ["peerB (burst rollback)", peerB],
                    ["peerDropL2 (fast-delta + rollback)", peerDropL2],
                    ["peerDropL1 (recipe-replay)", peerDropL1],
                ] as const) {
                    assert.strictEqual(
                        peer.getFrameIndex(),
                        tc.frames,
                        `${tc.name} ${label}: frame index mismatch`,
                    );
                    assert.strictEqual(
                        peer.getLogicalStateHash(),
                        refLogical,
                        `${tc.name} ${label}: logicalStateHash diverged from reference`,
                    );
                    const d = peer.getLastFrameDigests();
                    assert.strictEqual(
                        d?.renderDigest,
                        refDigests?.renderDigest,
                        `${tc.name} ${label}: renderDigest diverged`,
                    );
                    assert.strictEqual(
                        d?.audioDigest,
                        refDigests?.audioDigest,
                        `${tc.name} ${label}: audioDigest diverged`,
                    );
                    const rgba = (await peer.renderFrameRgba()).rgba;
                    assert.deepStrictEqual(
                        rgba,
                        refRgba,
                        `${tc.name} ${label}: renderFrameRgba pixels diverged`,
                    );
                    assert.deepStrictEqual(
                        await peer.exportSols(),
                        refSols,
                        `${tc.name} ${label}: SOLs diverged`,
                    );
                }
            } finally {
                peerRef.destroy();
                peerA.destroy();
                peerB.destroy();
                peerDropL2.destroy();
                peerDropL1.destroy();
            }
        }
    });

    it("Adversarial save-state/replay corruption resilience and SOL/held-input save-load isolation", async function () {
        this.timeout(60_000);
        const wasmLoader = makeNodeWasmLoader();
        const swfBytes = new Uint8Array(
            fs.readFileSync(
                path.join(repoRoot, "tests/tests/swfs/avm2/shared_object/test.swf"),
            ),
        );
        const cfg = {
            seed: 0x5a7e57a7en,
            startEpochMs: 1_716_000_000_000,
            fixedFps: 60,
            rollbackMaxFrames: 16,
            wasmLoader,
        };

        const live = new DeterministicController();
        const control = new DeterministicController();
        try {
            live.configureDeterminism(cfg);
            control.configureDeterminism(cfg);
            await live.loadSwf(swfBytes);
            await control.loadSwf(swfBytes);

            // Step to frame 10 with a held key + SOL write at frame 6
            for (let f = 0; f < 10; f++) {
                const evs: ReplayInputEvent[] =
                    f === 6
                        ? [
                              { kind: "focus_gained" },
                              { kind: "key_down", code: "KeyW", key: "w", location: 0 },
                          ]
                        : [];
                live.stepFrame(evs, { render: f === 9, playAudio: false });
                control.stepFrame(evs, { render: f === 9, playAudio: false });
            }
            const saveFrame10 = await live.saveStateDelta({
                includeRecipe: true,
                preserveLiveState: true,
            });
            const replayFrame10 = await live.exportReplay();
            const solsAtFrame10 = await live.exportSols();
            const preCorruptHash = live.getStateHash();
            const preCorruptLogical = live.getLogicalStateHash();
            assert.strictEqual(preCorruptLogical, control.getLogicalStateHash());

            // 1. Feed 8 distinct corrupted/truncated save & replay blobs into `live` —
            //    every single one MUST reject cleanly and NEVER perturb the live VM!
            const flipByte = (buf: Uint8Array, idx: number): Uint8Array => {
                const c = new Uint8Array(buf);
                c[Math.min(idx, c.length - 1)] ^= 0xff;
                return c;
            };
            const badSaves: Uint8Array[] = [
                new Uint8Array(0),
                new Uint8Array([0x52, 0x46, 0x53]), // truncated magic
                flipByte(saveFrame10, 0), // bad magic
                flipByte(saveFrame10, 5), // bad version/header
                saveFrame10.slice(0, Math.floor(saveFrame10.length / 2)), // truncated body
                flipByte(saveFrame10, saveFrame10.length - 5), // corrupted tail/payload
                new Uint8Array(64).fill(0xaa), // garbage
            ];
            for (const bad of badSaves) {
                await assert.rejects(async () => {
                    await live.loadStateDelta(bad);
                });
            }
            const badReplays: Uint8Array[] = [
                new Uint8Array(0),
                flipByte(replayFrame10, 0),
                replayFrame10.slice(0, Math.floor(replayFrame10.length / 2)),
                flipByte(replayFrame10, replayFrame10.length - 3),
                new Uint8Array(32).fill(0x55),
            ];
            for (const bad of badReplays) {
                await assert.rejects(async () => {
                    await live.loadReplay(bad);
                });
            }
            assert.strictEqual(live.getFrameIndex(), 10);
            assert.strictEqual(live.getStateHash(), preCorruptHash);
            assert.strictEqual(live.getLogicalStateHash(), preCorruptLogical);

            // Continue stepping 5 frames (releasing KeyW on frame 12) and assert ZERO contamination vs control!
            for (let f = 10; f < 15; f++) {
                const evs: ReplayInputEvent[] =
                    f === 12
                        ? [{ kind: "key_up", code: "KeyW", key: "w", location: 0 }]
                        : [];
                live.stepFrame(evs, { render: f === 14, playAudio: false });
                control.stepFrame(evs, { render: f === 14, playAudio: false });
            }
            assert.strictEqual(live.getLogicalStateHash(), control.getLogicalStateHash());
            assert.strictEqual(live.getStateHash(), control.getStateHash());

            // 2. Mid-session importSols() invalidates pre-mutation recipe/replay/rollback history
            //    (cannot fabricate an unrecorded SOL mutation from t=0), while delta-only saves and
            //    reloading an earlier save-state still work cleanly!
            await live.importSols([["ephemeral_future_slot", new Uint8Array([0, 0xbf, 9, 9, 9])]]);
            const mutatedSols = await live.exportSols();
            assert.ok(
                mutatedSols.some(([k]) => k === "ephemeral_future_slot"),
                "expected temporary future SOL to be present before reload",
            );
            await assert.rejects(
                async () => {
                    await live.exportReplay();
                },
                /importSols|delta-only|full history|canonical/i,
                "exportReplay must reject after mid-session importSols()",
            );
            await assert.rejects(
                async () => {
                    await live.saveStateDelta({ includeRecipe: true });
                },
                /importSols|delta-only|full history|canonical/i,
                "saveStateDelta({ includeRecipe: true }) must reject after mid-session importSols()",
            );
            const deltaOnlyAfterSol = await live.saveStateDelta({ includeRecipe: false });
            assert.ok(deltaOnlyAfterSol.byteLength > 0);
            await assert.rejects(
                async () => {
                    await live.seekLiveFrame(10);
                },
                /history|rollback|buffer|importSols|delta-only/i,
                "seekLiveFrame before mid-session importSols() must reject",
            );
            await assert.rejects(
                async () => {
                    await live.rollbackAndResimulate(10, {});
                },
                /history|rollback|buffer|importSols|delta-only/i,
                "rollbackAndResimulate before mid-session importSols() must reject",
            );
            // Reloading frame-10 save MUST still succeed, discard the frame-15 SOL mutation,
            // and match control bit-for-bit!
            const reloadRes = await live.loadStateDelta(saveFrame10);
            assert.strictEqual(reloadRes.mode, "fast-delta");
            assert.strictEqual(live.getFrameIndex(), 10);
            assert.deepStrictEqual(await live.exportSols(), solsAtFrame10);

            // Re-step frames 10..15 after reload and verify bit-exact match with control!
            for (let f = 10; f < 15; f++) {
                const evs: ReplayInputEvent[] =
                    f === 12
                        ? [{ kind: "key_up", code: "KeyW", key: "w", location: 0 }]
                        : [];
                live.stepFrame(evs, { render: f === 14, playAudio: false });
            }
            assert.strictEqual(live.getLogicalStateHash(), control.getLogicalStateHash());
            assert.deepStrictEqual(
                (await live.renderFrameRgba()).rgba,
                (await control.renderFrameRgba()).rgba,
            );
            assert.deepStrictEqual(await live.exportSols(), await control.exportSols());
        } finally {
            live.destroy();
            control.destroy();
        }
    });

    it("Codec rejects malformed UTF-8 in TLV 0x0007, oversized text_input codepoint, and trailing bytes", async function () {

        // Helper: build a minimal valid RFSS v1 envelope with optional raw TLV trailer bytes
        const buildMinimalRfss = (trailer: number[]): Uint8Array => {
            const out: number[] = [
                0x52, 0x46, 0x53, 0x53, // "RFSS"
                1, 0, // format_version = 1 (u16 LE)
                1, 0x62, // wasm_build_id = "b"
                1, 0x63, // ruffle_commit = "c"
                ...new Array(32).fill(1), // swf_sha256
                0, 0, 0, 0, // frame_index = 0
                1, 0, 0, 0, 0, 0, 0, 0, // seed = 1
                0, 0, 0, 0, 0, 0, 0, 0, // start_epoch_ms = 0
                0, 0, 0, 0, 0, 0, 0x4e, 0x40, // fixed_fps = 60.0 (f64 LE)
                0, 0, 0, 0, // raw_mem_len = 0
                0, 0, 0, 0, 0, 0, 0, 0, // state_hash = 0
                0, // flags = 0 (no recipe, no delta, no sols)
                ...trailer,
            ];
            return new Uint8Array(out);
        };

        // Sanity: valid empty RFSS parses cleanly
        assert.strictEqual(parseSaveStateEnvelope(buildMinimalRfss([])).header.frame_index, 0);

        // 1. Invalid UTF-8 inside RFSS TLV 0x0007 must throw (not be swallowed by JSON.parse catch)
        assert.throws(
            () =>
                parseSaveStateEnvelope(
                    buildMinimalRfss([
                        1, // tlvCount = 1
                        0x07, 0x00, // tag = 0x0007
                        2, // len = 2
                        0xff, 0xfe, // invalid UTF-8
                    ]),
                ),
            "parseSaveStateEnvelope must reject invalid UTF-8 in TLV 0x0007",
        );

        // 2. Trailing garbage after RFSS TLV trailer must throw
        assert.throws(
            () =>
                parseSaveStateEnvelope(
                    buildMinimalRfss([
                        0, // tlvCount = 0
                        0xde, // trailing garbage byte
                    ]),
                ),
            /Trailing bytes/i,
        );

        // Helper: build a minimal RFRP v1 envelope from raw uncompressed payload bytes
        const buildMinimalRfrp = async (eventsSection: number[], trailer: number[]): Promise<Uint8Array> => {
            const payload = new Uint8Array([
                1, 0x62, // wasm_build_id = "b"
                1, 0x63, // ruffle_commit = "c"
                ...new Array(32).fill(2), // swf_sha256
                1, 0, 0, 0, 0, 0, 0, 0, // seed = 1
                0, 0, 0, 0, 0, 0, 0, 0, // start_epoch_ms = 0
                0, 0, 0, 0, 0, 0, 0x4e, 0x40, // fixed_fps = 60.0
                1, 0, 0, 0, // total_frames = 1
                0, // solCount = 0
                0, // cpCount = 0
                ...eventsSection,
                ...trailer,
            ]);
            const gz = await gzipCompress(payload);
            const out = new Uint8Array(6 + gz.byteLength);
            out.set([0x52, 0x46, 0x52, 0x50, 1, 0], 0);
            out.set(gz, 6);
            return out;
        };

        // Sanity: valid empty RFRP parses cleanly
        const okRfrp = await buildMinimalRfrp([0], []);
        assert.strictEqual((await parseReplayEnvelope(okRfrp)).header.total_frames, 1);

        // 3. Invalid UTF-8 inside RFRP TLV 0x0007 must reject
        const badUtf8Rfrp = await buildMinimalRfrp([0], [1, 0x07, 0x00, 2, 0xff, 0xfe]);
        await assert.rejects(async () => {
            await parseReplayEnvelope(badUtf8Rfrp);
        }, "parseReplayEnvelope must reject invalid UTF-8 in TLV 0x0007");

        // 4. text_input codepoint > u32::MAX (0x1_0000_0000) must reject
        const hugeCodepointRfrp = await buildMinimalRfrp(
            [
                1, // evCount = 1
                0, // frameDelta = 0
                7, // kind = text_input
                0x80, 0x80, 0x80, 0x80, 0x10, // varuint 2^32 = 4294967296
            ],
            [],
        );
        await assert.rejects(
            async () => {
                await parseReplayEnvelope(hugeCodepointRfrp);
            },
            /codepoint exceeds u32/i,
        );

        // 5. Trailing garbage after RFRP TLV trailer must reject
        const trailingRfrp = await buildMinimalRfrp([0], [0, 0xab]);
        await assert.rejects(
            async () => {
                await parseReplayEnvelope(trailingRfrp);
            },
            /Trailing bytes/i,
        );
    });

    it("CanvasAudioBridge forwards Android virtual keyboard focus, IME text, Backspace, and prevents desktop double-typing", function () {
        const makeMockTarget = (name: string) => {
            const listeners = new Map<string, Array<{ fn: EventListener; capture: boolean }>>();
            const target = {
                name,
                value: "",
                focusCount: 0,
                style: {},
                getBoundingClientRect: () => ({ left: 0, top: 0, width: 640, height: 480 }),
                getContext: () => null,
                getRootNode: () => root,
                focus: () => {
                    target.focusCount++;
                    root.activeElement = target;
                },
                addEventListener: (
                    type: string,
                    fn: EventListener,
                    opts?: AddEventListenerOptions | boolean,
                ) => {
                    const capture = typeof opts === "boolean" ? opts : Boolean(opts?.capture);
                    const list = listeners.get(type) ?? [];
                    list.push({ fn, capture });
                    listeners.set(type, list);
                },
                removeEventListener: (
                    type: string,
                    fn: EventListener,
                    opts?: AddEventListenerOptions | boolean,
                ) => {
                    const capture = typeof opts === "boolean" ? opts : Boolean(opts?.capture);
                    const list = listeners.get(type);
                    if (!list) return;
                    listeners.set(
                        type,
                        list.filter((e) => e.fn !== fn || e.capture !== capture),
                    );
                },
                dispatch: (type: string, ev: Record<string, unknown> = {}) => {
                    let stopped = false;
                    let defaultPrevented = false;
                    const eventObj = {
                        ...ev,
                        preventDefault: () => {
                            defaultPrevented = true;
                        },
                        stopImmediatePropagation: () => {
                            stopped = true;
                        },
                    };
                    const list = listeners.get(type) ?? [];
                    // Capture listeners run before bubble listeners on target per DOM spec
                    const ordered = [
                        ...list.filter((e) => e.capture),
                        ...list.filter((e) => !e.capture),
                    ];
                    for (const item of ordered) {
                        if (stopped) break;
                        item.fn(eventObj as unknown as Event);
                    }
                    return { stopped, defaultPrevented };
                },
            };
            return target;
        };

        const root: { activeElement: unknown } = { activeElement: null };
        const canvas = makeMockTarget("canvas");
        const vk = makeMockTarget("virtual-keyboard");
        let stockBubbleListenerRan = false;
        vk.addEventListener("input", () => {
            stockBubbleListenerRan = true;
        });

        const events: ReplayInputEvent[] = [];
        const bridge = new CanvasAudioBridge();
        bridge.attachCanvas(
            canvas as unknown as HTMLCanvasElement,
            (ev) => events.push(ev),
            vk as unknown as HTMLInputElement,
        );

        // Opening virtual keyboard focuses hidden input; canvas->vk blur must NOT emit focus_lost
        bridge.syncVirtualKeyboard(true, 1);
        assert.strictEqual(vk.focusCount, 1);
        assert.strictEqual(root.activeElement, vk);
        canvas.dispatch("blur", { relatedTarget: vk });
        vk.dispatch("focus", { relatedTarget: canvas });
        assert.strictEqual(
            events.some((e) => e.kind === "focus_lost"),
            false,
            "transitioning focus from canvas to virtual-keyboard must not emit focus_lost",
        );

        // Android IME typing: Unidentified/229 keydown (skipped, NOT preventDefault) + input("Alex")
        const imeKd = vk.dispatch("keydown", { key: "Unidentified", code: "", keyCode: 229 });
        assert.strictEqual(imeKd.defaultPrevented, false);
        assert.strictEqual(events.length, 0);

        vk.value = "Alex";
        const imeInput = vk.dispatch("input", {});
        assert.strictEqual(imeInput.stopped, true, "capture input listener must stop stock listener");
        assert.strictEqual(stockBubbleListenerRan, false);
        assert.strictEqual(vk.value, "", "virtual keyboard value must be cleared after emitting");
        const typedText = events
            .filter((e): e is { kind: "text_input"; codepoint: number } => e.kind === "text_input")
            .map((e) => String.fromCodePoint(e.codepoint))
            .join("");
        assert.strictEqual(typedText, "Alex");

        // Android IME Backspace via beforeinput(deleteContentBackward)
        events.length = 0;
        vk.dispatch("keydown", { key: "Unidentified", code: "", keyCode: 229 });
        vk.dispatch("beforeinput", { inputType: "deleteContentBackward" });
        assert.strictEqual(
            events.some((e) => e.kind === "text_control" && e.code === TEXT_CONTROL_CODE.Backspace),
            true,
            "IME deleteContentBackward must emit Backspace text_control",
        );

        // Desktop hardware keydown on focused virtualKeyboard calls preventDefault (no duplicate input)
        events.length = 0;
        const desktopKd = vk.dispatch("keydown", { key: "z", code: "KeyZ", keyCode: 90 });
        assert.strictEqual(desktopKd.defaultPrevented, true);
        assert.strictEqual(
            events.filter((e) => e.kind === "text_input").length,
            1,
        );

        // Pointerup / click on canvas while virtualKeyboardOpen synchronously focuses vk
        const beforeTapFocus = vk.focusCount;
        canvas.dispatch("pointerup", { clientX: 100, clientY: 100, button: 0, pointerId: 1 });
        assert.strictEqual(vk.focusCount, beforeTapFocus + 1);

        // Closing virtual keyboard transfers focus back to canvas
        bridge.syncVirtualKeyboard(false, 1);
        assert.strictEqual(root.activeElement, canvas);

        bridge.detachCanvas();
    });

    it("scales Canvas2D backing buffer and offscreen scratches to HiDPI and re-presents on ResizeObserver", function () {
        // Minimal RFD2 packet: 640x480 stage with a BlendMode::Layer command wrapping a DrawRect
        const cmdBytes: number[] = [];
        const pushU32 = (arr: number[], v: number): void => {
            arr.push(v & 0xff, (v >>> 8) & 0xff, (v >>> 16) & 0xff, (v >>> 24) & 0xff);
        };
        const pushF32 = (arr: number[], v: number): void => {
            const buf = new ArrayBuffer(4);
            new DataView(buf).setFloat32(0, v, true);
            arr.push(...new Uint8Array(buf));
        };
        pushU32(cmdBytes, 1); // 1 top-level command
        cmdBytes.push(9); // CMD_BLEND
        cmdBytes.push(2); // BlendMode::Layer
        pushU32(cmdBytes, 1); // 1 inner command
        cmdBytes.push(2); // CMD_DRAW_RECT
        cmdBytes.push(255, 0, 0, 255);
        pushF32(cmdBytes, 10); pushF32(cmdBytes, 0); pushF32(cmdBytes, 0);
        pushF32(cmdBytes, 10); pushF32(cmdBytes, 5); pushF32(cmdBytes, 5);

        const pkt = new Uint8Array(60 + cmdBytes.length);
        const dv = new DataView(pkt.buffer);
        pkt[0] = 0x52; pkt[1] = 0x46; pkt[2] = 0x44; pkt[3] = 0x32; // "RFD2"
        dv.setUint32(4, 640, true); // width
        dv.setUint32(8, 480, true); // height
        dv.setUint32(12, 0xff000000, true); // clear
        dv.setUint32(16, 1, true); // frame_index
        dv.setUint32(52, cmdBytes.length, true); // cmdBytesLen
        pkt.set(cmdBytes, 56);
        dv.setUint32(56 + cmdBytes.length, 0, true); // pcmCount = 0

        let rectW = 640;
        let rectH = 480;
        const createdScratches: Array<{ width: number; height: number }> = [];
        const transforms: Array<[number, number, number, number, number, number]> = [];
        let lastSetTransform: [number, number, number, number, number, number] = [1, 0, 0, 1, 0, 0];

        const makeMockCanvas = (recordTransforms: boolean) => {
            const ctx = {
                fillStyle: "",
                globalCompositeOperation: "source-over",
                imageSmoothingEnabled: true,
                imageSmoothingQuality: "low",
                save: () => {},
                restore: () => {},
                setTransform: (
                    a: number | { a: number; b: number; c: number; d: number; e: number; f: number },
                    b = 0,
                    c = 0,
                    d = 1,
                    e = 0,
                    f = 0,
                ) => {
                    if (typeof a === "number") {
                        lastSetTransform = [a, b, c, d, e, f];
                        if (recordTransforms) {
                            transforms.push([a, b, c, d, e, f]);
                        }
                    }
                },
                transform: () => {},
                clearRect: () => {},
                fillRect: () => {},
                drawImage: () => {},
                getTransform: () => ({
                    a: lastSetTransform[0],
                    b: lastSetTransform[1],
                    c: lastSetTransform[2],
                    d: lastSetTransform[3],
                    e: lastSetTransform[4],
                    f: lastSetTransform[5],
                }),
            };
            const c = {
                width: 0,
                height: 0,
                style: { objectFit: "contain" },
                getContext: () => ctx,
                getBoundingClientRect: () => ({ left: 0, top: 0, width: rectW, height: rectH }),
                addEventListener: () => {},
                removeEventListener: () => {},
            };
            return c;
        };

        const roCallbacks: Array<() => void> = [];
        let roDisconnected = false;
        class FakeResizeObserver {
            constructor(cb: () => void) {
                roCallbacks.push(cb);
            }
            observe(): void {}
            disconnect(): void {
                roDisconnected = true;
            }
        }

        const origDocument = (globalThis as Record<string, unknown>)["document"];
        const origWindow = (globalThis as Record<string, unknown>)["window"];
        const origRO = (globalThis as Record<string, unknown>)["ResizeObserver"];
        const fakeWindow = {
            devicePixelRatio: 2,
            addEventListener: () => {},
            removeEventListener: () => {},
        };
        (globalThis as Record<string, unknown>)["window"] = fakeWindow;
        (globalThis as Record<string, unknown>)["ResizeObserver"] = FakeResizeObserver;
        (globalThis as Record<string, unknown>)["document"] = {
            createElement: () => {
                const sc = makeMockCanvas(false);
                createdScratches.push(sc);
                return sc;
            },
            addEventListener: () => {},
            removeEventListener: () => {},
        };
        try {
            const mainCanvas = makeMockCanvas(true);
            const bridge = new CanvasAudioBridge();
            bridge.attachCanvas(mainCanvas as unknown as HTMLCanvasElement, () => {});

            // 640x480 CSS * 2x DPR => 1280x960 backing buffer and 2x CTM + 1280x960 Layer scratch
            bridge.presentPacket(pkt, { drawCanvas: true, playAudio: false });
            assert.strictEqual(mainCanvas.width, 1280);
            assert.strictEqual(mainCanvas.height, 960);
            assert.deepStrictEqual(transforms[0], [2, 0, 0, 2, 0, 0]);
            assert.strictEqual(createdScratches.length, 1);
            assert.strictEqual(createdScratches[0]?.width, 1280);
            assert.strictEqual(createdScratches[0]?.height, 960);

            // ResizeObserver update to huge 1920x1440 at 3x DPR => capped cleanly at 2560x1920
            rectW = 1920;
            rectH = 1440;
            fakeWindow.devicePixelRatio = 3;
            assert.strictEqual(roCallbacks.length, 1, "ResizeObserver must be registered");
            roCallbacks[0]?.();
            assert.strictEqual(mainCanvas.width, 2560);
            assert.strictEqual(mainCanvas.height, 1920);
            assert.strictEqual(createdScratches[0]?.width, 2560);
            assert.strictEqual(createdScratches[0]?.height, 1920);

            // Detached/zero-sized canvas falls back to 1x logical stage dimensions
            rectW = 0;
            rectH = 0;
            roCallbacks[0]?.();
            assert.strictEqual(mainCanvas.width, 640);
            assert.strictEqual(mainCanvas.height, 480);

            bridge.detachCanvas();
            assert.strictEqual(roDisconnected, true, "detachCanvas must disconnect ResizeObserver");
        } finally {
            if (origDocument === undefined) {
                delete (globalThis as Record<string, unknown>)["document"];
            } else {
                (globalThis as Record<string, unknown>)["document"] = origDocument;
            }
            if (origWindow === undefined) {
                delete (globalThis as Record<string, unknown>)["window"];
            } else {
                (globalThis as Record<string, unknown>)["window"] = origWindow;
            }
            if (origRO === undefined) {
                delete (globalThis as Record<string, unknown>)["ResizeObserver"];
            } else {
                (globalThis as Record<string, unknown>)["ResizeObserver"] = origRO;
            }
        }
    });

    it("CanvasAudioBridge decodes CCH1 vector caches and rasterizes filtered cacheAsBitmap at native HiDPI", () => {
        const pushU8 = (arr: number[], v: number) => arr.push(v & 0xff);
        const pushI16 = (arr: number[], v: number) => {
            arr.push(v & 0xff, (v >>> 8) & 0xff);
        };
        const pushU32 = (arr: number[], v: number) => {
            arr.push(v & 0xff, (v >>> 8) & 0xff, (v >>> 16) & 0xff, (v >>> 24) & 0xff);
        };
        const pushF32 = (arr: number[], v: number) => {
            const b = new ArrayBuffer(4);
            new DataView(b).setFloat32(0, v, true);
            const u = new Uint8Array(b);
            arr.push(u[0]!, u[1]!, u[2]!, u[3]!);
        };
        const pushMatrix = (
            arr: number[],
            a: number,
            b: number,
            c: number,
            d: number,
            tx: number,
            ty: number,
        ) => {
            pushF32(arr, a);
            pushF32(arr, b);
            pushF32(arr, c);
            pushF32(arr, d);
            pushF32(arr, tx);
            pushF32(arr, ty);
        };

        // Main stage command: RenderBitmap(id=7, matrix=translate(10, 20), region=0..20 x 0..10)
        const stageCmds: number[] = [];
        pushU32(stageCmds, 1); // 1 command
        pushU8(stageCmds, 1); // opcode 1 = render_bitmap
        pushU32(stageCmds, 7); // bitmap_id = 7
        pushMatrix(stageCmds, 1, 0, 0, 1, 10, 20);
        // color_transform identity: 4xf32 mul=1, 4xi16 add=0
        pushF32(stageCmds, 1);
        pushF32(stageCmds, 1);
        pushF32(stageCmds, 1);
        pushF32(stageCmds, 1);
        pushI16(stageCmds, 0);
        pushI16(stageCmds, 0);
        pushI16(stageCmds, 0);
        pushI16(stageCmds, 0);
        pushU8(stageCmds, 1); // smoothing = true
        pushU32(stageCmds, 0);
        pushU32(stageCmds, 0);
        pushU32(stageCmds, 20);
        pushU32(stageCmds, 10);

        // Vector cache commands for id=7 (20x10 logical): DrawRect(red, 8x4 at (6, 3))
        const vcCmds: number[] = [];
        pushU32(vcCmds, 1); // 1 command
        pushU8(vcCmds, 2); // opcode 2 = draw_rect
        pushU8(vcCmds, 255);
        pushU8(vcCmds, 0);
        pushU8(vcCmds, 0);
        pushU8(vcCmds, 255);
        pushMatrix(vcCmds, 8, 0, 0, 4, 6, 3);

        // Vector cache filters: GlowFilter (black outer glow, blur=2, strength=2, composite_source=true)
        const vcFilters: number[] = [];
        pushU32(vcFilters, 1); // 1 filter
        pushU8(vcFilters, 2); // tag 2 = glow / drop_shadow
        pushU8(vcFilters, 0);
        pushU8(vcFilters, 0);
        pushU8(vcFilters, 0);
        pushU8(vcFilters, 255);
        pushF32(vcFilters, 2.0); // blur_x
        pushF32(vcFilters, 2.0); // blur_y
        pushF32(vcFilters, 2.0); // strength
        pushU8(vcFilters, 1); // passes
        pushU8(vcFilters, 4); // flags: composite_source
        pushF32(vcFilters, 0.0); // offset_x
        pushF32(vcFilters, 0.0); // offset_y

        // Build RFD2 packet + trailing CCH1 chunk
        const bytes: number[] = [];
        bytes.push(0x52, 0x46, 0x44, 0x32); // "RFD2"
        pushU32(bytes, 320); // width
        pushU32(bytes, 240); // height
        bytes.push(0, 0, 0, 255); // clear
        pushU32(bytes, 1); // frameIndex
        pushU32(bytes, 0); // renderDigest lo
        pushU32(bytes, 0); // renderDigest hi
        pushU32(bytes, 0); // audioDigest lo
        pushU32(bytes, 0); // audioDigest hi
        pushU32(bytes, 0); // freedShapes
        pushU32(bytes, 0); // freedBitmaps
        pushU32(bytes, 0); // dirtyShapes
        pushU32(bytes, 1); // dirtyBitmaps = 1 (1x fallback for id=7)
        pushU32(bytes, 7); // bmp id
        pushU32(bytes, 20); // bmp width
        pushU32(bytes, 10); // bmp height
        pushU32(bytes, 20 * 10 * 4); // rgba byte len
        for (let i = 0; i < 20 * 10 * 4; i++) {
            bytes.push(0);
        }
        pushU32(bytes, stageCmds.length); // cmdBytesLen
        bytes.push(...stageCmds);
        pushU32(bytes, 0); // pcmCount = 0

        // Trailing "CCH1" chunk
        bytes.push(0x43, 0x43, 0x48, 0x31);
        pushU32(bytes, 1); // vcCount = 1
        pushU32(bytes, 7); // id = 7
        pushU32(bytes, 20); // logical width
        pushU32(bytes, 10); // logical height
        bytes.push(0, 0, 0, 0); // clear transparent
        pushU32(bytes, vcCmds.length);
        bytes.push(...vcCmds);
        pushU32(bytes, vcFilters.length);
        bytes.push(...vcFilters);

        const pkt = new Uint8Array(bytes);

        // 1. Decode with skipCommands: false and skipCommands: true — CCH1 must always decode
        const fullDecoded = decodeFramePacket(pkt, { skipCommands: false });
        assert.strictEqual(fullDecoded.dirtyVectorCaches.length, 1);
        assert.strictEqual(fullDecoded.dirtyVectorCaches[0]?.id, 7);
        assert.strictEqual(fullDecoded.dirtyVectorCaches[0]?.width, 20);
        assert.strictEqual(fullDecoded.dirtyVectorCaches[0]?.height, 10);
        assert.strictEqual(fullDecoded.dirtyVectorCaches[0]?.commands.length, 1);
        assert.strictEqual(fullDecoded.dirtyVectorCaches[0]?.filters.length, 1);
        assert.strictEqual(fullDecoded.dirtyVectorCaches[0]?.filters[0]?.kind, "glow");

        const skipDecoded = decodeFramePacket(pkt, { skipCommands: true });
        assert.strictEqual(skipDecoded.commands.length, 0);
        assert.strictEqual(skipDecoded.dirtyVectorCaches.length, 1);

        // 2. Render through CanvasAudioBridge at 2x DPR with pixel-backed mock canvas
        let rectW = 320;
        let rectH = 240;
        const drawCalls: Array<{
            srcW: number;
            srcH: number;
            sx: number;
            sy: number;
            sw: number;
            sh: number;
            dw: number;
            dh: number;
        }> = [];
        const createdCanvases: Array<{ width: number; height: number; pixels: Uint8ClampedArray }> = [];

        const makePixelMockCanvas = (recordDraws: boolean) => {
            const state = {
                width: 0,
                height: 0,
                pixels: new Uint8ClampedArray(0),
            };
            let curTransform = [1, 0, 0, 1, 0, 0];
            const stack: Array<number[]> = [];
            const ensurePixels = () => {
                const need = state.width * state.height * 4;
                if (state.pixels.length !== need) {
                    state.pixels = new Uint8ClampedArray(need);
                }
            };
            const ctx = {
                fillStyle: "",
                globalCompositeOperation: "source-over",
                globalAlpha: 1,
                imageSmoothingEnabled: true,
                imageSmoothingQuality: "low",
                save: () => {
                    stack.push([...curTransform]);
                },
                restore: () => {
                    curTransform = stack.pop() ?? [1, 0, 0, 1, 0, 0];
                },
                setTransform: (a: number, b = 0, c = 0, d = 1, e = 0, f = 0) => {
                    curTransform = [a, b, c, d, e, f];
                },
                transform: (a: number, b: number, c: number, d: number, e: number, f: number) => {
                    const [a0, b0, c0, d0, e0, f0] = curTransform as [
                        number,
                        number,
                        number,
                        number,
                        number,
                        number,
                    ];
                    curTransform = [
                        a0 * a + c0 * b,
                        b0 * a + d0 * b,
                        a0 * c + c0 * d,
                        b0 * c + d0 * d,
                        a0 * e + c0 * f + e0,
                        b0 * e + d0 * f + f0,
                    ];
                },
                clearRect: () => {},
                fillRect: (x: number, y: number, w: number, h: number) => {
                    ensurePixels();
                    const [a, , , d, tx, ty] = curTransform as [
                        number,
                        number,
                        number,
                        number,
                        number,
                        number,
                    ];
                    const x0 = Math.max(0, Math.floor(x * a + tx));
                    const y0 = Math.max(0, Math.floor(y * d + ty));
                    const x1 = Math.min(state.width, Math.ceil((x + w) * a + tx));
                    const y1 = Math.min(state.height, Math.ceil((y + h) * d + ty));
                    const isRed = ctx.fillStyle.includes("255,0,0");
                    for (let py = y0; py < y1; py++) {
                        for (let px = x0; px < x1; px++) {
                            const off = (py * state.width + px) * 4;
                            state.pixels[off] = isRed ? 255 : 0;
                            state.pixels[off + 1] = 0;
                            state.pixels[off + 2] = 0;
                            state.pixels[off + 3] = 255;
                        }
                    }
                },
                getImageData: (_x: number, _y: number, w: number, h: number) => {
                    ensurePixels();
                    return { width: w, height: h, data: new Uint8ClampedArray(state.pixels) };
                },
                putImageData: (img: { data: Uint8ClampedArray }) => {
                    ensurePixels();
                    state.pixels.set(img.data.subarray(0, state.pixels.length));
                },
                drawImage: (
                    img: { width: number; height: number },
                    sx: number,
                    sy: number,
                    sw: number,
                    sh: number,
                    _dx: number,
                    _dy: number,
                    dw: number,
                    dh: number,
                ) => {
                    if (recordDraws) {
                        drawCalls.push({
                            srcW: img.width,
                            srcH: img.height,
                            sx,
                            sy,
                            sw,
                            sh,
                            dw,
                            dh,
                        });
                    }
                },
                getTransform: () => ({
                    a: curTransform[0]!,
                    b: curTransform[1]!,
                    c: curTransform[2]!,
                    d: curTransform[3]!,
                    e: curTransform[4]!,
                    f: curTransform[5]!,
                }),
            };
            return {
                get width() {
                    return state.width;
                },
                set width(v: number) {
                    state.width = v;
                },
                get height() {
                    return state.height;
                },
                set height(v: number) {
                    state.height = v;
                },
                get pixels() {
                    return state.pixels;
                },
                style: { objectFit: "contain" },
                getContext: () => ctx,
                getBoundingClientRect: () => ({ left: 0, top: 0, width: rectW, height: rectH }),
                addEventListener: () => {},
                removeEventListener: () => {},
            };
        };

        const roCallbacks: Array<() => void> = [];
        class FakeResizeObserver {
            constructor(cb: () => void) {
                roCallbacks.push(cb);
            }
            observe(): void {}
            disconnect(): void {}
        }

        const origDocument = (globalThis as Record<string, unknown>)["document"];
        const origWindow = (globalThis as Record<string, unknown>)["window"];
        const origRO = (globalThis as Record<string, unknown>)["ResizeObserver"];
        const fakeWindow = {
            devicePixelRatio: 2,
            addEventListener: () => {},
            removeEventListener: () => {},
        };
        (globalThis as Record<string, unknown>)["window"] = fakeWindow;
        (globalThis as Record<string, unknown>)["ResizeObserver"] = FakeResizeObserver;
        (globalThis as Record<string, unknown>)["document"] = {
            createElement: () => {
                const c = makePixelMockCanvas(false);
                createdCanvases.push(c);
                return c;
            },
            addEventListener: () => {},
            removeEventListener: () => {},
        };

        try {
            const mainCanvas = makePixelMockCanvas(true);
            const bridge = new CanvasAudioBridge();
            bridge.attachCanvas(mainCanvas as unknown as HTMLCanvasElement, () => {});
            bridge.presentPacket(pkt, { drawCanvas: true, playAudio: false });

            // Main canvas is 2x DPR (640x480), so cached 20x10 sprite must rasterize at 40x20!
            assert.strictEqual(mainCanvas.width, 640);
            assert.strictEqual(mainCanvas.height, 480);
            assert.strictEqual(drawCalls.length, 1);
            assert.deepStrictEqual(drawCalls[0], {
                srcW: 40,
                srcH: 20,
                sx: 0,
                sy: 0,
                sw: 40,
                sh: 20,
                dw: 20,
                dh: 10,
            });

            // Verify GlowFilter ran at 2x HiDPI: pixel just outside the red rect (x=11, y=10)
            // has non-zero black glow alpha, while interior (x=20, y=10) stays opaque red!
            const hiCanvas = createdCanvases.find((c) => c.width === 40 && c.height === 20);
            assert.ok(hiCanvas, "expected 40x20 HiDPI offscreen vector cache canvas");
            const innerOff = (10 * 40 + 20) * 4;
            assert.strictEqual(hiCanvas.pixels[innerOff], 255);
            assert.strictEqual(hiCanvas.pixels[innerOff + 3], 255);
            const haloOff = (10 * 40 + 11) * 4;
            assert.ok(
                hiCanvas.pixels[haloOff + 3]! > 0,
                `expected non-zero HiDPI glow halo alpha at (11, 10), got ${hiCanvas.pixels[haloOff + 3]}`,
            );

            // Build a draw-only follow-up packet (0 dirty bitmaps / 0 CCH1) to exercise cached draws
            const drawOnlyBytes: number[] = [];
            drawOnlyBytes.push(0x52, 0x46, 0x44, 0x32);
            pushU32(drawOnlyBytes, 320);
            pushU32(drawOnlyBytes, 240);
            drawOnlyBytes.push(0, 0, 0, 255);
            pushU32(drawOnlyBytes, 2);
            pushU32(drawOnlyBytes, 0);
            pushU32(drawOnlyBytes, 0);
            pushU32(drawOnlyBytes, 0);
            pushU32(drawOnlyBytes, 0);
            pushU32(drawOnlyBytes, 0);
            pushU32(drawOnlyBytes, 0);
            pushU32(drawOnlyBytes, 0);
            pushU32(drawOnlyBytes, 0);
            pushU32(drawOnlyBytes, stageCmds.length);
            drawOnlyBytes.push(...stageCmds);
            pushU32(drawOnlyBytes, 0);
            const drawOnlyPkt = new Uint8Array(drawOnlyBytes);

            // Snapshot & restore preserves unchanged HiDPI vector cache canvases (0 re-rasterization on rollback!)
            const snap = bridge.snapshotResources();
            assert.strictEqual(snap.vectorCaches?.size, 1);
            const canvasCountBeforeRollback = createdCanvases.length;
            bridge.restoreResources(snap);
            bridge.presentPacket(drawOnlyPkt, { drawCanvas: true, playAudio: false });
            assert.strictEqual(
                createdCanvases.length,
                canvasCountBeforeRollback,
                "restoreResources with unchanged vectorCaches must reuse existing HiDPI cache canvas",
            );
            assert.strictEqual(drawCalls.length, 2);
            assert.strictEqual(drawCalls[1]?.srcW, 40);
            assert.strictEqual(drawCalls[1]?.srcH, 20);

            // At 1x DPR, the 1x fast-path reuses the pre-rasterized 20x10 SoftCanvas bitmap directly
            // with zero new canvas allocations or CCH1 vector+filter re-rasterization
            fakeWindow.devicePixelRatio = 1;
            roCallbacks[0]?.();
            assert.strictEqual(
                createdCanvases.length,
                canvasCountBeforeRollback,
                "1x DPR must reuse SoftCanvas bitmap without re-rasterizing CCH1",
            );
            assert.strictEqual(drawCalls.length, 3);
            assert.strictEqual(drawCalls[2]?.srcW, 20);
            assert.strictEqual(drawCalls[2]?.srcH, 10);
            // A subsequent 1x present also allocates zero canvases
            bridge.presentPacket(drawOnlyPkt, { drawCanvas: true, playAudio: false });
            assert.strictEqual(
                createdCanvases.length,
                canvasCountBeforeRollback,
                "1x DPR present must reuse cached SoftCanvas bitmap canvas",
            );
            assert.strictEqual(drawCalls.length, 4);

            // ResizeObserver to 3x DPR re-rasterizes vector cache at 60x30!
            fakeWindow.devicePixelRatio = 3;
            roCallbacks[0]?.();
            assert.strictEqual(drawCalls.length, 5);
            assert.deepStrictEqual(drawCalls[4], {
                srcW: 60,
                srcH: 30,
                sx: 0,
                sy: 0,
                sw: 60,
                sh: 30,
                dw: 20,
                dh: 10,
            });
            bridge.detachCanvas();
        } finally {
            if (origDocument === undefined) {
                delete (globalThis as Record<string, unknown>)["document"];
            } else {
                (globalThis as Record<string, unknown>)["document"] = origDocument;
            }
            if (origWindow === undefined) {
                delete (globalThis as Record<string, unknown>)["window"];
            } else {
                (globalThis as Record<string, unknown>)["window"] = origWindow;
            }
            if (origRO === undefined) {
                delete (globalThis as Record<string, unknown>)["ResizeObserver"];
            } else {
                (globalThis as Record<string, unknown>)["ResizeObserver"] = origRO;
            }
        }
    });

    it("decodes CCH1 bevel & displacement_map filters and delegates to WgpuPresenterLike without touching 2D context", function () {
        const pushU32 = (arr: number[], v: number): void => {
            arr.push(v & 0xff, (v >>> 8) & 0xff, (v >>> 16) & 0xff, (v >>> 24) & 0xff);
        };
        const pushI32 = (arr: number[], v: number): void => {
            const buf = new ArrayBuffer(4);
            new DataView(buf).setInt32(0, v, true);
            for (const b of new Uint8Array(buf)) arr.push(b);
        };
        const pushF32 = (arr: number[], v: number): void => {
            const buf = new ArrayBuffer(4);
            new DataView(buf).setFloat32(0, v, true);
            for (const b of new Uint8Array(buf)) arr.push(b);
        };

        // Build minimal RFD2 packet (200x100) with trailing CCH1 containing bevel (tag 4) + displacement_map (tag 5)
        const bytes: number[] = [0x52, 0x46, 0x44, 0x32];
        pushU32(bytes, 200); // width
        pushU32(bytes, 100); // height
        bytes.push(10, 20, 30, 255); // clear
        pushU32(bytes, 7); // frameIndex
        pushU32(bytes, 1); pushU32(bytes, 0); // renderDigest
        pushU32(bytes, 2); pushU32(bytes, 0); // audioDigest
        pushU32(bytes, 0); // freedShapes
        pushU32(bytes, 0); // freedBitmaps
        pushU32(bytes, 0); // dirtyShapes
        pushU32(bytes, 0); // dirtyBitmaps
        pushU32(bytes, 4); pushU32(bytes, 0); // cmdBytesLen=4, cmdCount=0
        pushU32(bytes, 0); // pcmCount=0
        // Trailing CCH1 chunk
        bytes.push(0x43, 0x43, 0x48, 0x31);
        pushU32(bytes, 1); // 1 vector cache
        pushU32(bytes, 42); // id
        pushU32(bytes, 64); // vw
        pushU32(bytes, 32); // vh
        bytes.push(0, 0, 0, 0); // clear
        pushU32(bytes, 4); pushU32(bytes, 0); // vcCmdLen=4, count=0
        const filterBuf: number[] = [];
        pushU32(filterBuf, 2); // 2 filters
        // Tag 4: BevelFilter
        filterBuf.push(4);
        filterBuf.push(1, 2, 3, 255); // shadow
        filterBuf.push(250, 251, 252, 255); // highlight
        pushF32(filterBuf, 4.5); // blur_x
        pushF32(filterBuf, 5.5); // blur_y
        pushF32(filterBuf, 0.785); // angle
        pushF32(filterBuf, 3.0); // distance
        pushF32(filterBuf, 1.25); // strength
        filterBuf.push(0x91); // flags
        // Tag 5: DisplacementMapFilter
        filterBuf.push(5);
        pushU32(filterBuf, 99); // map_bitmap_id
        pushI32(filterBuf, -12); // map_x
        pushI32(filterBuf, 34); // map_y
        pushU32(filterBuf, 1); // component_x
        pushU32(filterBuf, 2); // component_y
        pushF32(filterBuf, 16.0); // scale_x
        pushF32(filterBuf, -8.0); // scale_y
        pushF32(filterBuf, 2.0); // viewscale_x
        pushF32(filterBuf, 2.0); // viewscale_y
        filterBuf.push(1); // mode=Color
        filterBuf.push(100, 150, 200, 128); // color
        pushU32(bytes, filterBuf.length);
        bytes.push(...filterBuf);

        const pkt = new Uint8Array(bytes);
        const decoded = decodeFramePacket(pkt);
        assert.strictEqual(decoded.dirtyVectorCaches.length, 1);
        const vc = decoded.dirtyVectorCaches[0]!;
        assert.strictEqual(vc.id, 42);
        assert.strictEqual(vc.filters.length, 2);
        assert.strictEqual(vc.filters[0]?.kind, "bevel");
        if (vc.filters[0]?.kind === "bevel") {
            assert.deepStrictEqual(vc.filters[0].shadow_color, { r: 1, g: 2, b: 3, a: 255 });
            assert.deepStrictEqual(vc.filters[0].highlight_color, { r: 250, g: 251, b: 252, a: 255 });
            assert.strictEqual(vc.filters[0].blur_x, 4.5);
            assert.strictEqual(vc.filters[0].flags, 0x91);
        }
        assert.strictEqual(vc.filters[1]?.kind, "displacement_map");
        if (vc.filters[1]?.kind === "displacement_map") {
            assert.strictEqual(vc.filters[1].map_bitmap_id, 99);
            assert.deepStrictEqual(vc.filters[1].map_point, [-12, 34]);
            assert.strictEqual(vc.filters[1].scale_x, 16.0);
            assert.strictEqual(vc.filters[1].scale_y, -8.0);
            assert.strictEqual(vc.filters[1].mode, 1);
        }

        // skipCch1 skips trailing vector cache decoding
        const skipped = decodeFramePacket(pkt, { skipCommands: true, skipCch1: true });
        assert.strictEqual(skipped.dirtyVectorCaches.length, 0);

        // Now verify CanvasAudioBridge delegates to WgpuPresenterLike without calling getContext("2d")
        const origWindow = (globalThis as Record<string, unknown>)["window"];
        try {
            (globalThis as Record<string, unknown>)["window"] = {
                devicePixelRatio: 2,
                addEventListener() {},
                removeEventListener() {},
                getComputedStyle: () => ({
                    objectFit: "contain",
                    objectPosition: "50% 50%",
                    borderLeftWidth: "0px",
                    borderRightWidth: "0px",
                    borderTopWidth: "0px",
                    borderBottomWidth: "0px",
                    paddingLeft: "0px",
                    paddingRight: "0px",
                    paddingTop: "0px",
                    paddingBottom: "0px",
                }),
            };
            let getContextCalled = false;
            const fakeCanvas = {
                width: 200,
                height: 100,
                getContext() {
                    getContextCalled = true;
                    return null;
                },
                getBoundingClientRect: () => ({ left: 0, top: 0, width: 200, height: 100 }),
                addEventListener() {},
                removeEventListener() {},
            } as unknown as HTMLCanvasElement;

            const presentCalls: Array<{ len: number; w: number; h: number; draw: boolean }> = [];
            const restoredIds: number[] = [];
            let clearCount = 0;
            let nextSnapId = 10;
            const mockGpu: WgpuPresenterLike = {
                renderer_name: () => "wgpu-webgl",
                clear_resources() {
                    clearCount++;
                },
                snapshot_resources() {
                    return nextSnapId++;
                },
                restore_resources(id: number) {
                    restoredIds.push(id);
                    return true;
                },
                present_packet(packetBytes: Uint8Array, outW: number, outH: number, draw: boolean) {
                    presentCalls.push({ len: packetBytes.byteLength, w: outW, h: outH, draw });
                },
            };

            const bridge = new CanvasAudioBridge();
            assert.strictEqual(bridge.rendererName, "canvas2d");
            bridge.attachCanvas(fakeCanvas, () => {}, null, mockGpu);
            assert.strictEqual(getContextCalled, false, "must never call getContext('2d') when GPU presenter is attached");
            assert.strictEqual(bridge.rendererName, "wgpu-webgl");

            bridge.presentPacket(pkt, { drawCanvas: true, playAudio: false });
            assert.deepStrictEqual(presentCalls, [
                { len: pkt.byteLength, w: 400, h: 200, draw: true },
            ]);

            bridge.presentPacket(pkt, { drawCanvas: false, playAudio: false });
            assert.strictEqual(presentCalls.length, 2);
            assert.strictEqual(presentCalls[1]?.draw, false);

            const snap = bridge.snapshotResources();
            assert.strictEqual(snap.gpuSnapshotId, 10);
            bridge.restoreResources(snap);
            assert.deepStrictEqual(restoredIds, [10]);

            bridge.clearResources();
            assert.strictEqual(clearCount, 1);

            bridge.detachCanvas();
            assert.strictEqual(bridge.rendererName, "canvas2d");
        } finally {
            if (origWindow === undefined) {
                delete (globalThis as Record<string, unknown>)["window"];
            } else {
                (globalThis as Record<string, unknown>)["window"] = origWindow;
            }
        }
    });

    it("supports lazy assetResolver / assetFetcher and respects custom swfUrl + baseUrl", async function () {
        this.timeout(30_000);
        const parentSwf = new Uint8Array(
            fs.readFileSync(
                path.join(repoRoot, "tests/tests/swfs/avm1/loadmovie/test.swf"),
            ),
        );
        const childSwf = new Uint8Array(
            fs.readFileSync(
                path.join(repoRoot, "tests/tests/swfs/avm1/loadmovie/target.swf"),
            ),
        );
        const swfUrl = "https://sitelock.example.test/games/hw/preloader.swf";
        const baseUrl = "https://cdn.example.test/hw/v1_87";
        const expectedTargetUrl = "https://cdn.example.test/hw/v1_87/target.swf";

        // Peer A: DeterministicController with custom swfUrl + baseUrl and async assetResolver (5ms delay)
        const ctrlA = new DeterministicController();
        const seenA: VirtualAssetRequest[] = [];
        const tracesA: string[] = [];
        ctrlA.setTraceObserver((m) => tracesA.push(m));
        ctrlA.configureDeterminism({
            seed: 0x4C415A59n,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 30,
            wasmLoader: makeNodeWasmLoader(),
            assetResolver: async (url, req) => {
                seenA.push(req);
                await new Promise((r) => setTimeout(r, 5));
                if (url === expectedTargetUrl) {
                    return childSwf;
                }
                return null;
            },
        });
        await ctrlA.loadSwf(parentSwf, swfUrl, [], [], baseUrl);
        ctrlA.enableRollbackBuffer(20, 1);
        for (let f = 0; f < 8; f++) {
            await ctrlA.stepFrameAsync([], { render: true, playAudio: false });
        }

        // Peer B: assetFetcher alias with slower async delay (30ms) — must hit exact same logical & RAM hashes!
        const ctrlB = new DeterministicController();
        const seenB: VirtualAssetRequest[] = [];
        const tracesB: string[] = [];
        ctrlB.setTraceObserver((m) => tracesB.push(m));
        ctrlB.configureDeterminism({
            seed: 0x4C415A59n,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 30,
            wasmLoader: makeNodeWasmLoader(),
            assetFetcher: async (url, req) => {
                seenB.push(req);
                await new Promise((r) => setTimeout(r, 30));
                return url === expectedTargetUrl ? { data: childSwf } : null;
            },
        });
        await ctrlB.loadSwf(parentSwf, swfUrl, [], [], baseUrl);
        for (let f = 0; f < 8; f++) {
            await ctrlB.stepFrameAsync([], { render: true, playAudio: false });
        }

        assert.strictEqual(seenA.length, 1, "resolver must be called once for target.swf");
        assert.strictEqual(seenA[0]?.resolvedUrl, expectedTargetUrl);
        assert.strictEqual(seenA[0]?.rawUrl, "target.swf");
        assert.strictEqual(seenA[0]?.swfUrl, swfUrl);
        assert.strictEqual(seenA[0]?.baseUrl, "https://cdn.example.test/hw/v1_87/");
        assert.strictEqual(seenB.length, 1);
        assert.strictEqual(seenB[0]?.resolvedUrl, expectedTargetUrl);

        assert.ok(
            tracesA.some((t) => t.includes("Child movie loaded!")),
            `Peer A missing child trace: ${JSON.stringify(tracesA)}`,
        );
        assert.deepStrictEqual(tracesA, tracesB);
        assert.strictEqual(
            ctrlA.getLogicalStateHash(),
            ctrlB.getLogicalStateHash(),
            "Different async network latencies must produce identical logical state hashes",
        );
        assert.strictEqual(
            ctrlA.getStateHash(),
            ctrlB.getStateHash(),
            "Different async network latencies must produce identical raw WASM RAM hashes",
        );

        // Rollback across the lazy load must reuse cached asset without re-invoking resolver!
        const hashBeforeRollback = ctrlA.getLogicalStateHash();
        await ctrlA.rollbackAndResimulate(0, {});
        assert.strictEqual(
            seenA.length,
            1,
            "Rollback resimulation must reuse cached lazy asset without re-fetching",
        );
        assert.strictEqual(
            ctrlA.getLogicalStateHash(),
            hashBeforeRollback,
            "Rollback resimulation across lazy load must stay bit-identical",
        );

        // Export replay + save state and verify TLV_BASE_URL (0x000A) and TLV_SWF_URL (0x0008) round-trip
        const replayBlob = await ctrlA.exportReplay();
        const replayInfo = await inspectReplay(replayBlob);
        assert.strictEqual(replayInfo.header.swf_url, swfUrl);
        assert.strictEqual(replayInfo.header.base_url, baseUrl);

        const saveBlob = await ctrlA.saveStateDelta();
        const saveInfo = await inspectSaveState(saveBlob);
        assert.strictEqual(saveInfo.header.swf_url, swfUrl);
        assert.strictEqual(saveInfo.header.base_url, baseUrl);

        // Replay seek on fresh peer with resolver reproduces exact frame-8 hash
        const ctrlReplay = new DeterministicController();
        ctrlReplay.configureDeterminism({
            seed: 1n,
            startEpochMs: 0,
            fixedFps: 60,
            wasmLoader: makeNodeWasmLoader(),
            assetResolver: (url) => (url === expectedTargetUrl ? childSwf : null),
        });
        await ctrlReplay.loadSwf(parentSwf);
        await ctrlReplay.loadReplay(replayBlob);
        await ctrlReplay.seekReplay(8);
        assert.strictEqual(
            ctrlReplay.getLogicalStateHash(),
            ctrlA.getLogicalStateHash(),
            "loadReplay + seekReplay must restore TLV_BASE_URL and match original hash",
        );

        // Missing asset (resolver returns null) must fail deterministically without hanging
        const ctrlMissing = new DeterministicController();
        const tracesMissing: string[] = [];
        ctrlMissing.setTraceObserver((m) => tracesMissing.push(m));
        ctrlMissing.configureDeterminism({
            seed: 0x4C415A59n,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 30,
            wasmLoader: makeNodeWasmLoader(),
            assetResolver: async () => null,
        });
        await ctrlMissing.loadSwf(parentSwf, swfUrl, [], [], baseUrl);
        for (let f = 0; f < 6; f++) {
            await ctrlMissing.stepFrameAsync([], { render: false });
        }
        assert.strictEqual(ctrlMissing.hasPendingAssetRequests(), false);
        assert.ok(
            !tracesMissing.some((t) => t.includes("Child movie loaded!")),
            "Missing asset must not load child SWF",
        );

        ctrlA.destroy();
        ctrlB.destroy();
        ctrlReplay.destroy();
        ctrlMissing.destroy();
    });

    it("pauses live play() rAF loop across staggered async assetResolver latencies AND manual lazyAssets: true mode", async function () {
        this.timeout(30_000);
        const parentSwf = new Uint8Array(
            fs.readFileSync(
                path.join(repoRoot, "tests/tests/swfs/avm1/loadmovie/test.swf"),
            ),
        );
        const childSwf = new Uint8Array(
            fs.readFileSync(
                path.join(repoRoot, "tests/tests/swfs/avm1/loadmovie/target.swf"),
            ),
        );
        const swfUrl = "https://sitelock.example.test/live/preloader.swf";
        const baseUrl = "https://cdn.example.test/live/v1";
        const expectedTarget = "https://cdn.example.test/live/v1/target.swf";

        const origRaf = globalThis.requestAnimationFrame;
        const origCancel = globalThis.cancelAnimationFrame;
        const origPerfNow = performance.now.bind(performance);
        let fakeNow = 1000;
        let nextRafId = 1;
        const rafQueue = new Map<number, FrameRequestCallback>();
        globalThis.requestAnimationFrame = ((cb: FrameRequestCallback) => {
            const id = nextRafId++;
            rafQueue.set(id, cb);
            return id;
        }) as typeof requestAnimationFrame;
        globalThis.cancelAnimationFrame = ((id: number) => {
            rafQueue.delete(id);
        }) as typeof cancelAnimationFrame;
        performance.now = () => fakeNow;

        const pumpRaf = (deltaMs: number) => {
            fakeNow += deltaMs;
            const entries = Array.from(rafQueue.entries());
            rafQueue.clear();
            for (const [, cb] of entries) {
                cb(fakeNow);
            }
        };

        const runLivePeer = async (delayMs: number, useAlias: boolean) => {
            const ctrl = new DeterministicController();
            const traces: string[] = [];
            ctrl.setTraceObserver((m) => traces.push(m));
            const resolver = async (url: string) => {
                await new Promise((r) => setTimeout(r, delayMs));
                return url === expectedTarget ? childSwf : null;
            };
            ctrl.configureDeterminism({
                seed: 0x11FE_1A29n,
                startEpochMs: 1_710_000_000_000,
                fixedFps: 30,
                wasmLoader: makeNodeWasmLoader(),
                ...(useAlias
                    ? { assetFetcher: resolver }
                    : { assetResolver: resolver }),
            });
            await ctrl.loadSwf(parentSwf, swfUrl, [], [], baseUrl);
            ctrl.play();
            // Pump 1 frame (34ms @ 30fps) -> triggers lazy loadMovie & pauses live loop
            pumpRaf(34);
            const pausedFrame = ctrl.getFrameIndex();
            // Pumping extra rAF ticks while fetch is still pending must NOT advance frameIndex
            pumpRaf(34);
            pumpRaf(34);
            assert.strictEqual(
                ctrl.getFrameIndex(),
                pausedFrame,
                "live play() rAF must stay paused while async assetResolver is in flight",
            );
            // Wait for fetch to settle, then advance to frame 8
            await new Promise((r) => setTimeout(r, delayMs + 25));
            let guard = 0;
            while (ctrl.getFrameIndex() < 8 && guard++ < 40) {
                pumpRaf(34);
                await new Promise((r) => setTimeout(r, 2));
            }
            ctrl.pause();
            const out = {
                frame: ctrl.getFrameIndex(),
                ram: ctrl.getStateHash(),
                logical: ctrl.getLogicalStateHash(),
                traces,
            };
            ctrl.destroy();
            return out;
        };

        const manualCtrl = new DeterministicController();
        try {
            const peerA = await runLivePeer(15, false);
            const peerB = await runLivePeer(45, true);
            assert.strictEqual(peerA.frame, 8);
            assert.strictEqual(peerB.frame, 8);
            assert.ok(
                peerA.traces.some((t) => t.includes("Child movie loaded!")),
                `Live peer A missing child trace: ${JSON.stringify(peerA.traces)}`,
            );
            assert.deepStrictEqual(peerA.traces, peerB.traces);
            assert.strictEqual(
                peerA.logical,
                peerB.logical,
                "Live play() peers with different fetch delays must hit identical logical hash",
            );
            assert.strictEqual(
                peerA.ram,
                peerB.ram,
                "Live play() peers with different fetch delays must hit identical raw WASM RAM hash",
            );

            // Manual lazyAssets: true (NO assetResolver) must ALSO pause live play() rAF!
            const manualTraces: string[] = [];
            manualCtrl.setTraceObserver((m) => manualTraces.push(m));
            manualCtrl.configureDeterminism({
                seed: 0x11FE_1A29n,
                startEpochMs: 1_710_000_000_000,
                fixedFps: 30,
                wasmLoader: makeNodeWasmLoader(),
                lazyAssets: true,
            });
            await manualCtrl.loadSwf(parentSwf, swfUrl, [], [], baseUrl);
            manualCtrl.play();
            pumpRaf(34);
            assert.strictEqual(manualCtrl.hasPendingAssetRequests(), true);
            const frozenFrame = manualCtrl.getFrameIndex();
            for (let i = 0; i < 8; i++) {
                pumpRaf(34);
            }
            assert.strictEqual(
                manualCtrl.getFrameIndex(),
                frozenFrame,
                "Manual lazyAssets: true must pause live play() rAF until host provides asset",
            );
            const pending = manualCtrl.getPendingAssetRequests();
            assert.strictEqual(pending.length, 1);
            assert.strictEqual(pending[0]?.resolvedUrl, expectedTarget);
            manualCtrl.provideVirtualAsset(pending[0]!.resolvedUrl, childSwf);
            assert.strictEqual(manualCtrl.hasPendingAssetRequests(), false);
            for (let i = 0; i < 12 && manualCtrl.getFrameIndex() < 8; i++) {
                pumpRaf(34);
            }
            manualCtrl.pause();
            assert.strictEqual(manualCtrl.getFrameIndex(), 8);
            assert.ok(
                manualTraces.some((t) => t.includes("Child movie loaded!")),
                `Manual lazyAssets play() missing child trace: ${JSON.stringify(manualTraces)}`,
            );
            assert.strictEqual(manualCtrl.getLogicalStateHash(), peerA.logical);
        } finally {
            manualCtrl.destroy();
            globalThis.requestAnimationFrame = origRaf;
            globalThis.cancelAnimationFrame = origCancel;
            performance.now = origPerfNow;
        }
    });

    it("preserves raw getStateHash() across redirect rollback, fast-delta/recipe loadStateDelta, baseUrl-only mismatch, and sync vs async vs packed parity", async function () {
        this.timeout(45_000);
        const mclDir = path.join(repoRoot, "tests/tests/swfs/avm1/mcl_events_swf_version");
        const mclParent = new Uint8Array(fs.readFileSync(path.join(mclDir, "test.swf")));
        const sitelockUrl = "https://sitelock.example.test/games/mcl/preloader.swf";
        const customBase = "https://cdn.example.test/mcl/assets?v=5";
        const redirectUrl = "https://mirror.example.test/redir/child5_v2.swf";

        const loadChild = (url: string): { data: Uint8Array; url?: string } | null => {
            if (!url.startsWith("https://cdn.example.test/mcl/assets/")) {
                return null;
            }
            const name = url.slice(url.lastIndexOf("/") + 1);
            const filePath = path.join(mclDir, name);
            if (!fs.existsSync(filePath)) {
                return null;
            }
            const data = new Uint8Array(fs.readFileSync(filePath));
            return name === "child5.swf" ? { data, url: redirectUrl } : { data };
        };

        // 1. Async assetResolver with { data, url } redirect + query-string base
        const asyncCtrl = new DeterministicController();
        const asyncTraces: string[] = [];
        asyncCtrl.setTraceObserver((m) => asyncTraces.push(m));
        let fetchCount = 0;
        asyncCtrl.configureDeterminism({
            seed: 0x517E_2026n,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 30,
            wasmLoader: makeNodeWasmLoader(),
            assetResolver: async (url) => {
                fetchCount++;
                await new Promise((r) => setTimeout(r, 3));
                return loadChild(url);
            },
        });
        await asyncCtrl.loadSwf(mclParent, sitelockUrl, [], [], customBase);
        asyncCtrl.enableRollbackBuffer(30, 1);
        for (let f = 0; f < 12; f++) {
            await asyncCtrl.stepFrameAsync([], { render: true, playAudio: false });
        }
        assert.ok(
            asyncTraces.some((t) => t.includes(`_url=${sitelockUrl}`)),
            `ActionScript must observe sitelock _url=${sitelockUrl}, got: ${JSON.stringify(asyncTraces.slice(0, 15))}`,
        );
        assert.ok(
            asyncTraces.some((t) => t.includes(`mc._url=${redirectUrl}`)),
            `ActionScript mc._url must observe redirect ${redirectUrl}, got: ${JSON.stringify(asyncTraces.slice(0, 20))}`,
        );

        // Raw WASM RAM hash parity across rollback with { data, url } redirect!
        const ramBeforeRb = asyncCtrl.getStateHash();
        const logBeforeRb = asyncCtrl.getLogicalStateHash();
        const fetchesBeforeRb = fetchCount;
        await asyncCtrl.rollbackAndResimulate(0, {}, { renderIntermediate: true });
        assert.strictEqual(
            fetchCount,
            fetchesBeforeRb,
            "Rollback across redirected lazy asset must reuse cache without re-fetching",
        );
        // Always read pure-JS getStateHash() BEFORE WASM-invoking getLogicalStateHash()
        assert.strictEqual(
            asyncCtrl.getStateHash(),
            ramBeforeRb,
            "Rollback across { data, url } redirect must preserve exact raw WASM RAM hash",
        );
        assert.strictEqual(asyncCtrl.getLogicalStateHash(), logBeforeRb);

        const saveBlob = await asyncCtrl.saveStateDelta();
        const replayBlob = await asyncCtrl.exportReplay();
        const saveRamAfter = asyncCtrl.getStateHash();
        const saveLogAfter = asyncCtrl.getLogicalStateHash();

        // 2. Fast-delta loadStateDelta on peer where ONLY baseUrl differs (t0ConfigMismatch triggered solely by baseUrl)
        const baseMismatchPeer = new DeterministicController();
        baseMismatchPeer.configureDeterminism({
            seed: 0x517E_2026n,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 30,
            wasmLoader: makeNodeWasmLoader(),
            assetResolver: (url) => loadChild(url),
        });
        await baseMismatchPeer.loadSwf(
            mclParent,
            sitelockUrl,
            [],
            [],
            "https://other-cdn.example.test/wrong-base",
        );
        const fastRes = await baseMismatchPeer.loadStateDelta(saveBlob);
        assert.strictEqual(fastRes.mode, "fast-delta");
        assert.strictEqual(
            baseMismatchPeer.getStateHash(),
            saveRamAfter,
            "Fast-delta loadStateDelta with baseUrl-only mismatch must preserve raw WASM RAM hash",
        );
        assert.strictEqual(baseMismatchPeer.getLogicalStateHash(), saveLogAfter);

        // 3. Cross-version Layer-1 recipe recovery (tampered wasm_build_id) through assetResolver + TLV_BASE_URL
        const parsedSave = parseSaveStateEnvelope(saveBlob);
        const tamperedSave = await encodeSaveStateEnvelope({
            wasmBuildId: "forced-different-build-id",
            ruffleCommit: parsedSave.header.ruffle_commit,
            swfSha256Hex: parsedSave.header.swf_sha256,
            frameIndex: parsedSave.header.frame_index,
            seed: 0x517E_2026n,
            startEpochMs: parsedSave.header.start_epoch_ms,
            fixedFps: parsedSave.header.fixed_fps,
            rawMemLen: parsedSave.header.raw_mem_len,
            stateHash: BigInt("0x" + parsedSave.header.state_hash),
            sols: [],
            canonicalRecipe: parsedSave.canonicalRecipe!,
            pageDeltaGz: parsedSave.pageDeltaGz,
            swfUrl: parsedSave.header.swf_url ?? undefined,
            baseUrl: parsedSave.header.base_url ?? undefined,
        });
        const recipePeer = new DeterministicController();
        recipePeer.configureDeterminism({
            seed: 0x517E_2026n,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 30,
            wasmLoader: makeNodeWasmLoader(),
            assetResolver: async (url) => {
                await new Promise((r) => setTimeout(r, 2));
                return loadChild(url);
            },
        });
        await recipePeer.loadSwf(mclParent, sitelockUrl, [], [], "https://stale-base.example.test/old");
        const recipeRes = await recipePeer.loadStateDelta(tamperedSave);
        assert.strictEqual(recipeRes.mode, "cross-version-recipe");
        assert.strictEqual(
            recipePeer.getLogicalStateHash(),
            saveLogAfter,
            "Cross-version recipe recovery must restore TLV_BASE_URL and match logical hash",
        );

        // 4. loadReplay() canReuseBaselineT0 invalidation when ONLY baseUrl differs + raw RAM hash check
        const replayPeer = new DeterministicController();
        replayPeer.configureDeterminism({
            seed: 0x517E_2026n,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 30,
            wasmLoader: makeNodeWasmLoader(),
            assetResolver: (url) => loadChild(url),
        });
        await replayPeer.loadSwf(
            mclParent,
            sitelockUrl,
            [],
            [],
            "https://other-cdn.example.test/only-base-differs",
        );
        await replayPeer.loadReplay(replayBlob);
        await replayPeer.seekReplay(12);
        assert.strictEqual(replayPeer.getLogicalStateHash(), saveLogAfter);

        // 5. Sync resolver vs async resolver vs pre-packed virtualAssets parity (using avm1/loadmovie)
        const lmParent = new Uint8Array(
            fs.readFileSync(path.join(repoRoot, "tests/tests/swfs/avm1/loadmovie/test.swf")),
        );
        const lmChild = new Uint8Array(
            fs.readFileSync(path.join(repoRoot, "tests/tests/swfs/avm1/loadmovie/target.swf")),
        );
        const lmBase = "https://cdn.example.test/lm";
        const lmTarget = "https://cdn.example.test/lm/target.swf";
        const syncLm = new DeterministicController();
        syncLm.configureDeterminism({
            seed: 0xAA11n,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 30,
            wasmLoader: makeNodeWasmLoader(),
            assetResolver: (url) => (url === lmTarget ? lmChild : null),
        });
        await syncLm.loadSwf(lmParent, sitelockUrl, [], [], lmBase);
        for (let f = 0; f < 8; f++) {
            syncLm.stepFrame([], { render: true, playAudio: false });
        }

        const asyncLm = new DeterministicController();
        asyncLm.configureDeterminism({
            seed: 0xAA11n,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 30,
            wasmLoader: makeNodeWasmLoader(),
            assetResolver: async (url) => {
                await new Promise((r) => setTimeout(r, 5));
                return url === lmTarget ? lmChild : null;
            },
        });
        await asyncLm.loadSwf(lmParent, sitelockUrl, [], [], lmBase);
        for (let f = 0; f < 8; f++) {
            await asyncLm.stepFrameAsync([], { render: true, playAudio: false });
        }

        const packedLm = new DeterministicController();
        packedLm.configureDeterminism({
            seed: 0xAA11n,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 30,
            wasmLoader: makeNodeWasmLoader(),
            virtualAssets: { [lmTarget]: lmChild },
        });
        await packedLm.loadSwf(lmParent, sitelockUrl, [], [], lmBase);
        for (let f = 0; f < 8; f++) {
            packedLm.stepFrame([], { render: true, playAudio: false });
        }
        assert.strictEqual(syncLm.getStateHash(), asyncLm.getStateHash());
        assert.strictEqual(syncLm.getLogicalStateHash(), asyncLm.getLogicalStateHash());
        assert.strictEqual(packedLm.getLogicalStateHash(), asyncLm.getLogicalStateHash());

        asyncCtrl.destroy();
        baseMismatchPeer.destroy();
        recipePeer.destroy();
        replayPeer.destroy();
        syncLm.destroy();
        asyncLm.destroy();
        packedLm.destroy();
    });

    it("supports chained AVM2 loads, hybrid virtualAssets + assetResolver, deferred auto-checkpoints, rewindFrames, and stepUntilAsync", async function () {
        this.timeout(45_000);
        // 1. Chained AVM2 nested Loader (`test.swf -> load1.swf -> load2.swf`) via stepUntilAsync
        const chainDir = path.join(repoRoot, "tests/tests/swfs/avm2/loader_loaderurl");
        const chainSwf = new Uint8Array(fs.readFileSync(path.join(chainDir, "test.swf")));
        const chainCtrl = new DeterministicController();
        const chainTraces: string[] = [];
        chainCtrl.setTraceObserver((m) => chainTraces.push(m));
        chainCtrl.configureDeterminism({
            seed: 0xC4A1n,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 30,
            wasmLoader: makeNodeWasmLoader(),
            assetResolver: async (url) => {
                await new Promise((r) => setTimeout(r, 2));
                const name = url.slice(url.lastIndexOf("/") + 1);
                const fp = path.join(chainDir, name);
                return fs.existsSync(fp) ? new Uint8Array(fs.readFileSync(fp)) : null;
            },
        });
        await chainCtrl.loadSwf(
            chainSwf,
            "https://sitelock.example.test/chain/test.swf",
            [],
            [],
            "https://cdn.example.test/chain",
        );
        await chainCtrl.stepUntilAsync(
            () => chainTraces.some((t) => t.includes("Loaded #2")),
            { maxFrames: 20, renderLastOnly: true },
        );
        assert.ok(chainTraces.some((t) => t.includes("Loaded #1")));
        assert.ok(chainTraces.some((t) => t.includes("Loaded #2")));
        await chainCtrl.stepUntilAsync(chainCtrl.getFrameIndex() + 3, {
            renderLastOnly: true,
        });

        // 2. Hybrid pre-packed virtualAssets (`data.txt`) + lazy assetResolver (`data.bin`) + IOError (`missingFile.bin`)
        const ulDir = path.join(repoRoot, "tests/tests/swfs/avm2/url_loader");
        const ulSwf = new Uint8Array(fs.readFileSync(path.join(ulDir, "test.swf")));
        const ulTxt = new Uint8Array(fs.readFileSync(path.join(ulDir, "data.txt")));
        const ulBin = new Uint8Array(fs.readFileSync(path.join(ulDir, "data.bin")));
        const hybridCtrl = new DeterministicController();
        const hybridTraces: string[] = [];
        const lazySeen: string[] = [];
        hybridCtrl.setTraceObserver((m) => hybridTraces.push(m));
        hybridCtrl.configureDeterminism({
            seed: 0x47B2n,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 30,
            wasmLoader: makeNodeWasmLoader(),
            checkpointIntervalFrames: 1,
            virtualAssets: { "https://cdn.example.test/ul/data.txt": ulTxt },
            assetResolver: async (url) => {
                lazySeen.push(url);
                await new Promise((r) => setTimeout(r, 2));
                return url === "https://cdn.example.test/ul/data.bin"
                    ? ulBin.buffer.slice(ulBin.byteOffset, ulBin.byteOffset + ulBin.byteLength)
                    : undefined;
            },
        });
        await hybridCtrl.loadSwf(
            ulSwf,
            "https://sitelock.example.test/ul/test.swf",
            [],
            [],
            "https://cdn.example.test/ul",
        );
        // Enable rollback ring buffer on top of deferred auto-checkpointing
        hybridCtrl.enableRollbackBuffer(25, 1);
        for (let f = 0; f < 18; f++) {
            await hybridCtrl.stepFrameAsync([], { render: false, playAudio: false });
        }
        assert.ok(!lazySeen.includes("https://cdn.example.test/ul/data.txt"), "Pre-packed data.txt must not invoke lazy resolver");
        assert.ok(lazySeen.includes("https://cdn.example.test/ul/data.bin"));
        assert.ok(hybridTraces.some((t) => t.includes("Loaded text:")));
        assert.ok(hybridTraces.some((t) => t.includes("Loaded binary with length:")));
        assert.ok(hybridTraces.some((t) => t.includes("IOErrorEvent.IO_ERROR")));
        assert.ok(hybridTraces.some((t) => t.includes("Loaded using constructor:")));

        const hybridReplay = await hybridCtrl.exportReplay();
        const hybridInfo = await inspectReplay(hybridReplay);
        assert.ok(
            Boolean(hybridInfo.header.asset_manifest_sha256),
            "Hybrid run with pre-packed T0 virtualAssets must emit TLV_ASSET_MANIFEST_SHA256",
        );
        assert.ok(
            hybridInfo.header.checkpoint_count >= 10,
            `Deferred auto-checkpoints must capture checkpoints across lazy frames, got ${hybridInfo.header.checkpoint_count}`,
        );

        // Rewind across lazy load frames
        const rewoundFrame = await hybridCtrl.rewindFrames(10);
        assert.strictEqual(rewoundFrame, 8);

        chainCtrl.destroy();
        hybridCtrl.destroy();
    });

    it("handles resolver failure matrix, stale in-flight loadSwf cancellation, destroy mid-fetch, manual failVirtualAsset, and invalid UTF-8 TLV 0x000A", async function () {
        this.timeout(30_000);
        const parentSwf = new Uint8Array(
            fs.readFileSync(path.join(repoRoot, "tests/tests/swfs/avm1/loadmovie/test.swf")),
        );
        const childSwf = new Uint8Array(
            fs.readFileSync(path.join(repoRoot, "tests/tests/swfs/avm1/loadmovie/target.swf")),
        );
        const swfUrl = "https://sitelock.example.test/err/test.swf";
        const baseUrl = "https://cdn.example.test/err";
        const targetUrl = "https://cdn.example.test/err/target.swf";

        // 1. Sync throw vs async rejection -> deterministic failure parity + cached failure reuse on rollback
        let throwCalls = 0;
        const throwCtrl = new DeterministicController();
        throwCtrl.configureDeterminism({
            seed: 0xE220n,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 30,
            wasmLoader: makeNodeWasmLoader(),
            assetResolver: () => {
                throwCalls++;
                throw new Error("sync boom");
            },
        });
        await throwCtrl.loadSwf(parentSwf, swfUrl, [], [], baseUrl);
        throwCtrl.enableRollbackBuffer(15, 1);
        for (let f = 0; f < 6; f++) {
            await throwCtrl.stepFrameAsync([], { render: false });
        }
        const failHash = throwCtrl.getLogicalStateHash();
        assert.strictEqual(throwCalls, 1);
        await throwCtrl.rollbackAndResimulate(0, {});
        assert.strictEqual(throwCalls, 1, "Rollback must reuse cached failure without re-calling resolver");
        assert.strictEqual(throwCtrl.getLogicalStateHash(), failHash);

        const rejectCtrl = new DeterministicController();
        rejectCtrl.configureDeterminism({
            seed: 0xE220n,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 30,
            wasmLoader: makeNodeWasmLoader(),
            assetResolver: async () => {
                await new Promise((r) => setTimeout(r, 5));
                throw new Error("async reject");
            },
        });
        await rejectCtrl.loadSwf(parentSwf, swfUrl, [], [], baseUrl);
        for (let f = 0; f < 6; f++) {
            await rejectCtrl.stepFrameAsync([], { render: false });
        }
        assert.strictEqual(rejectCtrl.getLogicalStateHash(), failHash);

        // 2. Manual lazyAssets: true + failVirtualAsset() + resolvePendingAssets() + number[] return type
        const manualFailCtrl = new DeterministicController();
        manualFailCtrl.configureDeterminism({
            seed: 0xE220n,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 30,
            wasmLoader: makeNodeWasmLoader(),
            lazyAssets: true,
        });
        await manualFailCtrl.loadSwf(parentSwf, swfUrl, [], [], baseUrl);
        manualFailCtrl.stepFrame([], { render: false });
        assert.strictEqual(manualFailCtrl.hasPendingAssetRequests(), true);
        assert.strictEqual(await manualFailCtrl.resolvePendingAssets(), 0);
        manualFailCtrl.failVirtualAsset(targetUrl, "manual 404");
        assert.strictEqual(manualFailCtrl.hasPendingAssetRequests(), false);
        for (let f = 1; f < 6; f++) {
            manualFailCtrl.stepFrame([], { render: false });
        }
        assert.strictEqual(manualFailCtrl.getLogicalStateHash(), failHash);

        const arrCtrl = new DeterministicController();
        const arrTraces: string[] = [];
        arrCtrl.setTraceObserver((m) => arrTraces.push(m));
        arrCtrl.configureDeterminism({
            seed: 0xE221n,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 30,
            wasmLoader: makeNodeWasmLoader(),
            assetResolver: () => Array.from(childSwf),
        });
        await arrCtrl.loadSwf(parentSwf, swfUrl, [], [], baseUrl);
        for (let f = 0; f < 6; f++) {
            arrCtrl.stepFrame([], { render: false });
        }
        assert.ok(arrTraces.some((t) => t.includes("Child movie loaded!")));

        // 3. Stale in-flight fetch from SWF #1 must NOT poison SWF #2 after loadSwf()
        let releaseFirst!: () => void;
        let staleCalls = 0;
        const staleCtrl = new DeterministicController();
        const staleTraces: string[] = [];
        staleCtrl.setTraceObserver((m) => staleTraces.push(m));
        staleCtrl.configureDeterminism({
            seed: 0x57A1n,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 30,
            wasmLoader: makeNodeWasmLoader(),
            assetResolver: async () => {
                staleCalls++;
                if (staleCalls === 1) {
                    await new Promise<void>((r) => {
                        releaseFirst = r;
                    });
                    // Return null for SWF #1 AFTER SWF #2 has loaded — must NOT poison SWF #2!
                    return null;
                }
                return childSwf;
            },
        });
        await staleCtrl.loadSwf(parentSwf, swfUrl, [], [], baseUrl);
        // Trigger SWF #1 fetch synchronously without awaiting resolution
        staleCtrl.stepFrame([], { render: false });
        assert.strictEqual(staleCalls, 1);
        // Immediately switch to SWF #2 before SWF #1 resolves
        await staleCtrl.loadSwf(parentSwf, swfUrl, [], [], baseUrl);
        // Now settle SWF #1's stale promise (returning null)
        releaseFirst();
        await new Promise((r) => setTimeout(r, 15));
        for (let f = 0; f < 8; f++) {
            await staleCtrl.stepFrameAsync([], { render: false });
        }
        assert.strictEqual(staleCalls, 2, "Stale SWF #1 failure must not poison SWF #2 cache");
        assert.ok(staleTraces.some((t) => t.includes("Child movie loaded!")));

        // 4. destroy() while an async fetch Promise is suspended must not emit post-destroy errors
        let releaseDestroyFetch!: () => void;
        const destroyCtrl = new DeterministicController();
        const postDestroyErrors: unknown[] = [];
        destroyCtrl.on("error", (ev) => postDestroyErrors.push(ev));
        destroyCtrl.configureDeterminism({
            seed: 0xDE57n,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 30,
            wasmLoader: makeNodeWasmLoader(),
            assetResolver: async () => {
                await new Promise<void>((r) => {
                    releaseDestroyFetch = r;
                });
                return childSwf;
            },
        });
        await destroyCtrl.loadSwf(parentSwf, swfUrl, [], [], baseUrl);
        const pendingStep = destroyCtrl.stepFrameAsync([], { render: false }).catch(() => null);
        await new Promise((r) => setTimeout(r, 5));
        destroyCtrl.destroy();
        releaseDestroyFetch();
        await pendingStep;
        await new Promise((r) => setTimeout(r, 10));
        assert.strictEqual(
            postDestroyErrors.length,
            0,
            `destroy() mid-fetch must not emit error events, got: ${JSON.stringify(postDestroyErrors)}`,
        );

        // 5. JS codec rejects invalid UTF-8 in TLV_BASE_URL (0x000A) for both RFRP and RFSS
        const validReplay = await encodeReplayEnvelope({
            wasmBuildId: "b",
            ruffleCommit: "c",
            swfSha256Hex: "00".repeat(32),
            seed: 1n,
            startEpochMs: 0,
            fixedFps: 60,
            totalFrames: 0,
            initialSols: [],
            checkpoints: [],
            events: [],
            baseUrl: "https://ok.example/a",
            compression: "none",
        });
        const badReplay = new Uint8Array(validReplay);
        const baseNeedle = new TextEncoder().encode("https://ok.example/a");
        const repPos = badReplay.findIndex(
            (_, idx) =>
                idx + baseNeedle.length <= badReplay.length &&
                baseNeedle.every((b, j) => badReplay[idx + j] === b),
        );
        assert.ok(repPos > 0);
        badReplay[repPos] = 0xff;
        badReplay[repPos + 1] = 0xfe;
        await assert.rejects(() => parseReplayEnvelope(badReplay));

        const validSave = await encodeSaveStateEnvelope({
            wasmBuildId: "b",
            ruffleCommit: "c",
            swfSha256Hex: "00".repeat(32),
            frameIndex: 0,
            seed: 1n,
            startEpochMs: 0,
            fixedFps: 60,
            rawMemLen: 0,
            stateHash: 0n,
            canonicalRecipe: new Uint8Array(0),
            pageDeltaGz: null,
            sols: [],
            baseUrl: "https://ok.example/a",
        });
        const badSave = new Uint8Array(validSave);
        const savePos = badSave.findIndex(
            (_, idx) =>
                idx + baseNeedle.length <= badSave.length &&
                baseNeedle.every((b, j) => badSave[idx + j] === b),
        );
        assert.ok(savePos > 0);
        badSave[savePos] = 0xff;
        badSave[savePos + 1] = 0xfe;
        assert.throws(() => parseSaveStateEnvelope(badSave));

        throwCtrl.destroy();
        rejectCtrl.destroy();
        manualFailCtrl.destroy();
        arrCtrl.destroy();
        staleCtrl.destroy();
    });

    it("decodes and presents 0-byte empty placeholders, CCH1-only caches at 1x/2x DPR, and DRT1 dirty rects with rollback COW", function () {
        const pushU32 = (arr: number[], v: number): void => {
            arr.push(v & 0xff, (v >>> 8) & 0xff, (v >>> 16) & 0xff, (v >>> 24) & 0xff);
        };
        const pushF32 = (arr: number[], v: number): void => {
            const b = new ArrayBuffer(4);
            new DataView(b).setFloat32(0, v, true);
            arr.push(...new Uint8Array(b));
        };
        const pushIdentityMatrix = (arr: number[]): void => {
            pushF32(arr, 1);
            pushF32(arr, 0);
            pushF32(arr, 0);
            pushF32(arr, 1);
            pushF32(arr, 0);
            pushF32(arr, 0);
        };
        const pushIdentityCt = (arr: number[]): void => {
            pushF32(arr, 1);
            pushF32(arr, 1);
            pushF32(arr, 1);
            pushF32(arr, 1);
            pushF32(arr, 0);
            pushF32(arr, 0);
            pushF32(arr, 0);
            pushF32(arr, 0);
        };

        const buildRfd2 = (opts: {
            frameIndex: number;
            dirtyBitmaps?: Array<{ id: number; w: number; h: number; rgba: Uint8Array }>;
            cch1?: Array<{ id: number; w: number; h: number; fillRgba: [number, number, number, number] }>;
            drt1?: Array<{ id: number; x: number; y: number; w: number; h: number; rgba: Uint8Array }>;
            drawBitmapId?: number;
        }): Uint8Array => {
            const bytes: number[] = [0x52, 0x46, 0x44, 0x32]; // RFD2
            pushU32(bytes, 32); // stage w
            pushU32(bytes, 32); // stage h
            bytes.push(0, 0, 0, 255); // clear
            pushU32(bytes, opts.frameIndex);
            pushU32(bytes, 0);
            pushU32(bytes, 0); // render digest
            pushU32(bytes, 0);
            pushU32(bytes, 0); // audio digest
            pushU32(bytes, 0); // freed shapes
            pushU32(bytes, 0); // freed bitmaps
            pushU32(bytes, 0); // dirty shapes

            const bmps = opts.dirtyBitmaps ?? [];
            pushU32(bytes, bmps.length);
            for (const b of bmps) {
                pushU32(bytes, b.id);
                pushU32(bytes, b.w);
                pushU32(bytes, b.h);
                pushU32(bytes, b.rgba.byteLength);
                bytes.push(...b.rgba);
            }

            const stageCmds: number[] = [];
            if (opts.drawBitmapId !== undefined) {
                pushU32(stageCmds, 1); // 1 command
                stageCmds.push(1); // RenderBitmap
                pushU32(stageCmds, opts.drawBitmapId);
                pushIdentityMatrix(stageCmds);
                pushIdentityCt(stageCmds);
                stageCmds.push(0); // smoothing
                pushU32(stageCmds, 0);
                pushU32(stageCmds, 0);
                pushU32(stageCmds, 0);
                pushU32(stageCmds, 0);
            }
            pushU32(bytes, stageCmds.length);
            bytes.push(...stageCmds);
            pushU32(bytes, 0); // pcm count

            if (opts.cch1 && opts.cch1.length > 0) {
                bytes.push(0x43, 0x43, 0x48, 0x31); // CCH1
                pushU32(bytes, opts.cch1.length);
                for (const vc of opts.cch1) {
                    pushU32(bytes, vc.id);
                    pushU32(bytes, vc.w);
                    pushU32(bytes, vc.h);
                    bytes.push(0, 0, 0, 0); // clear
                    const vcCmds: number[] = [];
                    pushU32(vcCmds, 1); // 1 DrawRect
                    vcCmds.push(2); // DrawRect
                    vcCmds.push(...vc.fillRgba);
                    pushF32(vcCmds, vc.w);
                    pushF32(vcCmds, 0);
                    pushF32(vcCmds, 0);
                    pushF32(vcCmds, vc.h);
                    pushF32(vcCmds, 0);
                    pushF32(vcCmds, 0);
                    pushU32(bytes, vcCmds.length);
                    bytes.push(...vcCmds);
                    pushU32(bytes, 0); // 0 filter bytes
                }
            }

            if (opts.drt1 && opts.drt1.length > 0) {
                bytes.push(0x44, 0x52, 0x54, 0x31); // DRT1
                pushU32(bytes, opts.drt1.length);
                for (const r of opts.drt1) {
                    pushU32(bytes, r.id);
                    pushU32(bytes, r.x);
                    pushU32(bytes, r.y);
                    pushU32(bytes, r.w);
                    pushU32(bytes, r.h);
                    pushU32(bytes, r.rgba.byteLength);
                    bytes.push(...r.rgba);
                }
            }

            return new Uint8Array(bytes);
        };

        // 1. Decode 0-byte placeholder + CCH1 + DRT1 together in one packet
        const patchRgba = new Uint8Array(4 * 4 * 4);
        for (let i = 0; i < patchRgba.length; i += 4) {
            patchRgba[i] = 200;
            patchRgba[i + 1] = 100;
            patchRgba[i + 2] = 50;
            patchRgba[i + 3] = 255;
        }
        const comboPkt = buildRfd2({
            frameIndex: 1,
            dirtyBitmaps: [{ id: 10, w: 8, h: 8, rgba: new Uint8Array(0) }],
            cch1: [{ id: 20, w: 12, h: 10, fillRgba: [0, 255, 0, 255] }],
            drt1: [{ id: 10, x: 2, y: 3, w: 4, h: 4, rgba: patchRgba }],
        });
        const decoded = decodeFramePacket(comboPkt);
        assert.strictEqual(decoded.dirtyBitmaps.length, 1);
        assert.strictEqual(decoded.dirtyBitmaps[0]!.rgba.byteLength, 0);
        assert.strictEqual(decoded.dirtyVectorCaches.length, 1);
        assert.strictEqual(decoded.dirtyVectorCaches[0]!.id, 20);
        assert.strictEqual(decoded.dirtyBitmapRects.length, 1);
        assert.deepStrictEqual(
            {
                id: decoded.dirtyBitmapRects[0]!.id,
                x: decoded.dirtyBitmapRects[0]!.x,
                y: decoded.dirtyBitmapRects[0]!.y,
                width: decoded.dirtyBitmapRects[0]!.width,
                height: decoded.dirtyBitmapRects[0]!.height,
                len: decoded.dirtyBitmapRects[0]!.rgba.byteLength,
            },
            { id: 10, x: 2, y: 3, width: 4, height: 4, len: 64 },
        );

        // 2. CanvasAudioBridge: verify CCH1-only renders at 1x DPR and DRT1 patches COW-safely
        const origDocument = (globalThis as Record<string, unknown>)["document"];
        const origWindow = (globalThis as Record<string, unknown>)["window"];
        const origImageData = (globalThis as Record<string, unknown>)["ImageData"];
        type FakeCanvas = {
            width: number;
            height: number;
            pixels: Uint8ClampedArray;
            putCalls: Array<{ x: number; y: number; w: number; h: number }>;
            getContext: () => unknown;
            addEventListener: () => void;
            removeEventListener: () => void;
            getBoundingClientRect: () => { left: number; top: number; width: number; height: number };
            style: Record<string, string>;
        };
        const makeFakeCanvas = (): FakeCanvas => {
            const c: FakeCanvas = {
                width: 32,
                height: 32,
                pixels: new Uint8ClampedArray(32 * 32 * 4),
                putCalls: [],
                style: {},
                addEventListener: () => {},
                removeEventListener: () => {},
                getBoundingClientRect: () => ({ left: 0, top: 0, width: 32, height: 32 }),
                getContext: () => ({
                    fillStyle: "",
                    imageSmoothingEnabled: true,
                    imageSmoothingQuality: "high",
                    save: () => {},
                    restore: () => {},
                    setTransform: () => {},
                    transform: () => {},
                    fillRect: (x: number, y: number, w: number, h: number) => {
                        if (c.pixels.length !== c.width * c.height * 4) {
                            c.pixels = new Uint8ClampedArray(c.width * c.height * 4);
                        }
                        for (let py = Math.max(0, y); py < Math.min(c.height, y + h); py++) {
                            for (let px = Math.max(0, x); px < Math.min(c.width, x + w); px++) {
                                const off = (py * c.width + px) * 4;
                                c.pixels[off] = 1;
                                c.pixels[off + 3] = 255;
                            }
                        }
                    },
                    drawImage: (src: FakeCanvas) => {
                        if (c.pixels.length !== c.width * c.height * 4) {
                            c.pixels = new Uint8ClampedArray(c.width * c.height * 4);
                        }
                        if (src && src.pixels && src.pixels.length === c.pixels.length) {
                            c.pixels.set(src.pixels);
                        }
                    },
                    putImageData: (img: { data: Uint8ClampedArray; width: number; height: number }, dx: number, dy: number) => {
                        if (c.pixels.length !== c.width * c.height * 4) {
                            c.pixels = new Uint8ClampedArray(c.width * c.height * 4);
                        }
                        c.putCalls.push({ x: dx, y: dy, w: img.width, h: img.height });
                        for (let ry = 0; ry < img.height; ry++) {
                            for (let rx = 0; rx < img.width; rx++) {
                                const srcOff = (ry * img.width + rx) * 4;
                                const dstOff = ((dy + ry) * c.width + (dx + rx)) * 4;
                                c.pixels[dstOff] = img.data[srcOff]!;
                                c.pixels[dstOff + 1] = img.data[srcOff + 1]!;
                                c.pixels[dstOff + 2] = img.data[srcOff + 2]!;
                                c.pixels[dstOff + 3] = img.data[srcOff + 3]!;
                            }
                        }
                    },
                }),
            };
            return c;
        };
        const createdCanvases: FakeCanvas[] = [];
        try {
            (globalThis as Record<string, unknown>)["ImageData"] = class FakeImageData {
                data: Uint8ClampedArray;
                width: number;
                height: number;
                constructor(data: Uint8ClampedArray, w: number, h: number) {
                    this.data = data;
                    this.width = w;
                    this.height = h;
                }
            };
            (globalThis as Record<string, unknown>)["window"] = {
                devicePixelRatio: 1,
                addEventListener: () => {},
                removeEventListener: () => {},
            };
            (globalThis as Record<string, unknown>)["document"] = {
                createElement: () => {
                    const c = makeFakeCanvas();
                    createdCanvases.push(c);
                    return c;
                },
            };

            const mainCanvas = makeFakeCanvas();
            const bridge = new CanvasAudioBridge();
            bridge.attachCanvas(mainCanvas as unknown as HTMLCanvasElement, () => {});

            // Present 0-byte empty placeholder for bitmap 10, snapshot, then patch via DRT1
            const emptyPkt = buildRfd2({
                frameIndex: 1,
                dirtyBitmaps: [{ id: 10, w: 8, h: 8, rgba: new Uint8Array(0) }],
            });
            bridge.presentPacket(emptyPkt, { drawCanvas: true, playAudio: false });
            const origCanvas10 = createdCanvases[createdCanvases.length - 1]!;
            assert.strictEqual(origCanvas10.putCalls.length, 0, "0-byte placeholder must not call putImageData");

            const snapBeforePatch = bridge.snapshotResources();
            const patchPkt = buildRfd2({
                frameIndex: 2,
                drt1: [{ id: 10, x: 2, y: 3, w: 4, h: 4, rgba: patchRgba }],
            });
            bridge.presentPacket(patchPkt, { drawCanvas: true, playAudio: false });
            // Because snapBeforePatch captured origCanvas10, COW must preserve origCanvas10 untouched!
            assert.strictEqual(
                origCanvas10.putCalls.length,
                0,
                "DRT1 COW must not mutate snapshotted bitmap canvas",
            );
            const cowCanvas10 = createdCanvases[createdCanvases.length - 1]!;
            assert.notStrictEqual(cowCanvas10, origCanvas10);
            assert.deepStrictEqual(cowCanvas10.putCalls, [{ x: 2, y: 3, w: 4, h: 4 }]);
            assert.strictEqual(cowCanvas10.pixels[(3 * 8 + 2) * 4], 200);

            // Rollback restores untouched origCanvas10
            bridge.restoreResources(snapBeforePatch);
            assert.strictEqual(origCanvas10.pixels[(3 * 8 + 2) * 4], 0);

            // CCH1-only (no dirtyBitmap in packet) must render cleanly even at 1x DPR
            const cchOnlyPkt = buildRfd2({
                frameIndex: 3,
                cch1: [{ id: 20, w: 12, h: 10, fillRgba: [0, 255, 0, 255] }],
                drawBitmapId: 20,
            });
            const countBeforeCch = createdCanvases.length;
            bridge.presentPacket(cchOnlyPkt, { drawCanvas: true, playAudio: false });
            assert.ok(
                createdCanvases.length > countBeforeCch,
                "CCH1-only packet must rasterize vector cache canvas even at 1x DPR",
            );
            bridge.detachCanvas();
        } finally {
            if (origDocument === undefined) {
                delete (globalThis as Record<string, unknown>)["document"];
            } else {
                (globalThis as Record<string, unknown>)["document"] = origDocument;
            }
            if (origWindow === undefined) {
                delete (globalThis as Record<string, unknown>)["window"];
            } else {
                (globalThis as Record<string, unknown>)["window"] = origWindow;
            }
            if (origImageData === undefined) {
                delete (globalThis as Record<string, unknown>)["ImageData"];
            } else {
                (globalThis as Record<string, unknown>)["ImageData"] = origImageData;
            }
        }
    });

    it("runs off-main-thread Worker host/client protocol with bit-identical stateHash, save/replay/rollback, and bridged async assetResolver", async function () {
        this.timeout(30_000);
        const parentSwf = new Uint8Array(
            fs.readFileSync(
                path.join(repoRoot, "tests/tests/swfs/avm1/loadmovie/test.swf"),
            ),
        );
        const childSwf = new Uint8Array(
            fs.readFileSync(
                path.join(repoRoot, "tests/tests/swfs/avm1/loadmovie/target.swf"),
            ),
        );
        const swfUrl = "https://sitelock.example.test/games/worker/preloader.swf";
        const baseUrl = "https://cdn.example.test/worker/v1";
        const expectedTargetUrl = "https://cdn.example.test/worker/v1/target.swf";

        // Build an in-process asynchronous paired WorkerPortLike mimicking postMessage delivery
        const createPortPair = (): { mainPort: WorkerPortLike; workerPort: WorkerPortLike } => {
            const mainListeners = new Set<(ev: MessageEvent | ErrorEvent) => void>();
            const workerListeners = new Set<(ev: MessageEvent | ErrorEvent) => void>();
            let terminated = false;
            const deliver = (
                targets: Set<(ev: MessageEvent | ErrorEvent) => void>,
                data: unknown,
            ): void => {
                queueMicrotask(() => {
                    if (terminated) return;
                    const ev = { data } as MessageEvent;
                    for (const l of [...targets]) {
                        l(ev);
                    }
                });
            };
            const mainPort: WorkerPortLike = {
                postMessage: (msg) => deliver(workerListeners, msg),
                addEventListener: (type, l) => {
                    if (type === "message") mainListeners.add(l);
                },
                removeEventListener: (type, l) => {
                    if (type === "message") mainListeners.delete(l);
                },
                terminate: () => {
                    terminated = true;
                    mainListeners.clear();
                    workerListeners.clear();
                },
            };
            const workerPort: WorkerPortLike = {
                postMessage: (msg) => deliver(mainListeners, msg),
                addEventListener: (type, l) => {
                    if (type === "message") workerListeners.add(l);
                },
                removeEventListener: (type, l) => {
                    if (type === "message") workerListeners.delete(l);
                },
            };
            return { mainPort, workerPort };
        };

        // Direct main-thread reference controller
        const direct = new DeterministicController();
        const directTraces: string[] = [];
        direct.setTraceObserver((m) => directTraces.push(m));
        direct.configureDeterminism({
            seed: 0x574F524Bn,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 30,
            wasmLoader: makeNodeWasmLoader(),
            assetResolver: async (url) => {
                await new Promise((r) => setTimeout(r, 4));
                return url === expectedTargetUrl ? childSwf : null;
            },
        });
        await direct.loadSwf(parentSwf, swfUrl, [], [], baseUrl);
        direct.enableRollbackBuffer(20, 1);

        // Worker-backed client <-> host pair
        const { mainPort, workerPort } = createPortPair();
        const detachHost = attachDeterministicWorkerHost(workerPort, {
            wasmLoader: makeNodeWasmLoader(),
        });
        const workerClient = new DeterministicWorkerClient({
            workerFactory: () => mainPort,
        });
        const workerTraces: string[] = [];
        const resolverCalls: string[] = [];
        workerClient.setTraceObserver((m) => workerTraces.push(m));
        workerClient.configureDeterminism({
            seed: 0x574F524Bn,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 30,
            assetResolver: async (url) => {
                resolverCalls.push(url);
                await new Promise((r) => setTimeout(r, 12));
                return url === expectedTargetUrl ? childSwf : null;
            },
        });
        await workerClient.loadSwf(parentSwf, swfUrl, [], [], baseUrl);
        workerClient.enableRollbackBuffer(20, 1);

        // Step 8 frames and verify 100% bit-identical RAM hash, logical hash, traces, and return packets
        for (let f = 0; f < 8; f++) {
            const pDirect = await direct.stepFrameAsync([], { render: true, playAudio: false });
            const pWorker = await workerClient.stepFrameAsync([], { render: true, playAudio: false });
            assert.ok(pDirect && pDirect.byteLength >= 36);
            assert.ok(pWorker && pWorker.byteLength >= 36);
            assert.strictEqual(workerClient.getFrameIndex(), direct.getFrameIndex());
        }

        const directHash = direct.getStateHash();
        const directLogical = direct.getLogicalStateHash();
        const workerHash = workerClient.getStateHash();
        const workerLogical = workerClient.getLogicalStateHash();
        assert.strictEqual(workerHash, directHash, "Worker RAM stateHash must match direct controller bit-for-bit");
        assert.strictEqual(workerLogical, directLogical, "Worker logicalStateHash must match direct controller");
        assert.deepStrictEqual(workerTraces, directTraces, "Worker trace messages must match direct controller");
        assert.deepStrictEqual(resolverCalls, [expectedTargetUrl]);

        // Verify saveStateDelta -> loadStateDelta + exportReplay -> loadReplay -> seekReplay + rollback
        await direct.saveStateDelta();
        const directPostSaveHash = direct.getStateHash();
        const saveBlob = await workerClient.saveStateDelta();
        const workerPostSaveHash = workerClient.getStateHash();
        assert.strictEqual(workerPostSaveHash, directPostSaveHash, "Post-GC saveStateDelta RAM hash must match direct controller");
        const replayBlob = await workerClient.exportReplay();
        await workerClient.stepFrameAsync([], { render: true, playAudio: false });
        assert.strictEqual(workerClient.getFrameIndex(), 9);
        const loadRes = await workerClient.loadStateDelta(saveBlob);
        assert.strictEqual(loadRes.mode, "fast-delta");
        assert.strictEqual(workerClient.getFrameIndex(), 8);
        assert.strictEqual(workerClient.getStateHash(), directPostSaveHash);

        await workerClient.rollbackAndResimulate(3, {}, { renderIntermediate: true });
        assert.strictEqual(workerClient.getLogicalStateHash(), directLogical);

        await workerClient.loadReplay(replayBlob);
        await workerClient.seekReplay(8);
        assert.strictEqual(workerClient.getLogicalStateHash(), directLogical);

        // Synchronous stepFrame() must reject clearly in worker mode
        assert.throws(() => workerClient.stepFrame(), /stepFrameAsync/);

        workerClient.destroy();
        detachHost();
        direct.destroy();
    });
});
