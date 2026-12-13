import { strict as assert } from "node:assert";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import {
    DeterministicController,
    computeWasmBuildIdFromBytes,
    diffRgbaFrames,
    inspectReplay,
    inspectSaveState,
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

let instCounter = 0;

function makeWasmLoader(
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
        const modUrl = `${pathToFileURL(detVmJsPath).href}?smFuzz=${++instCounter}`;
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

class SeededRng {
    #state: number;
    constructor(seed: number) {
        this.#state = (seed >>> 0) || 0x9e3779b9;
    }
    nextU32(): number {
        let x = this.#state;
        x ^= x << 13;
        x ^= x >>> 17;
        x ^= x << 5;
        this.#state = x >>> 0;
        return this.#state;
    }
    int(maxExclusive: number): number {
        if (maxExclusive <= 0) return 0;
        return this.nextU32() % maxExclusive;
    }
    bool(): boolean {
        return (this.nextU32() & 1) === 1;
    }
}

const SAMPLE_KEYS: Array<[string, string]> = [
    ["ArrowLeft", "ArrowLeft"],
    ["ArrowRight", "ArrowRight"],
    ["ArrowUp", "ArrowUp"],
    ["ArrowDown", "ArrowDown"],
    ["Space", " "],
    ["Enter", "Enter"],
    ["KeyA", "a"],
    ["KeyZ", "z"],
];

function randomInputs(rng: SeededRng): ReplayInputEvent[] {
    const n = rng.int(3);
    const out: ReplayInputEvent[] = [];
    for (let i = 0; i < n; i++) {
        switch (rng.int(8)) {
            case 0:
                out.push({ kind: "mouse_move", x: rng.int(550), y: rng.int(400) });
                break;
            case 1:
                out.push({
                    kind: "mouse_down",
                    x: rng.int(550),
                    y: rng.int(400),
                    button: rng.int(3) as 0 | 1 | 2,
                });
                break;
            case 2:
                out.push({
                    kind: "mouse_up",
                    x: rng.int(550),
                    y: rng.int(400),
                    button: rng.int(3) as 0 | 1 | 2,
                });
                break;
            case 3:
                out.push({ kind: "mouse_wheel", delta_lines: rng.int(7) - 3 });
                break;
            case 4: {
                const [code, key] = SAMPLE_KEYS[rng.int(SAMPLE_KEYS.length)]!;
                out.push({ kind: "key_down", code, key, location: 0 });
                break;
            }
            case 5: {
                const [code, key] = SAMPLE_KEYS[rng.int(SAMPLE_KEYS.length)]!;
                out.push({ kind: "key_up", code, key, location: 0 });
                break;
            }
            case 6:
                out.push({ kind: "text_input", codepoint: 97 + rng.int(26) });
                break;
            default:
                out.push({ kind: "text_control", code: rng.int(25) });
                break;
        }
    }
    return out;
}

interface SavedSlot {
    blob: Uint8Array;
    frameIndex: number;
    stateHash: string;
    logicalHash: string;
    rgba: Uint8Array;
    includeRecipe: boolean;
    timelinePure: boolean;
    hasRecipeHistory: boolean;
}

async function assertObservationPurity(
    ctrl: DeterministicController,
    ctx: string,
): Promise<Uint8Array> {
    const hBefore = ctrl.getStateHash();
    const lBefore = ctrl.getLogicalStateHash();
    const fBefore = ctrl.getFrameIndex();
    const tBefore = ctrl.getVirtualTimeMs();
    const memBefore = ctrl.getMemoryStats();

    // Repeated read-only getters must never perturb WASM RAM
    assert.strictEqual(ctrl.getStateHash(), hBefore, `${ctx}: getStateHash perturbed RAM`);
    assert.strictEqual(ctrl.getLogicalStateHash(), lBefore, `${ctx}: getLogicalStateHash perturbed RAM`);
    assert.deepStrictEqual(ctrl.getVirtualTimeMs(), tBefore, `${ctx}: getVirtualTimeMs changed`);
    assert.strictEqual(ctrl.getFrameIndex(), fBefore, `${ctx}: getFrameIndex changed`);

    const sols = await ctrl.exportSols();
    assert.strictEqual(ctrl.getStateHash(), hBefore, `${ctx}: exportSols perturbed getStateHash`);
    assert.strictEqual(ctrl.getLogicalStateHash(), lBefore, `${ctx}: exportSols perturbed logicalStateHash`);
    assert.ok(Array.isArray(sols));

    const { width, height, rgba } = await ctrl.renderFrameRgba();
    assert.strictEqual(rgba.byteLength, width * height * 4, `${ctx}: rgba length`);
    const memAfter = ctrl.getMemoryStats();
    // Unless WASM linear memory grew during synchronous preview rasterization, raw state hash
    // must be scrubbed bit-for-bit back to pre-render state.
    if (memAfter.wasmBytes === memBefore.wasmBytes) {
        assert.strictEqual(
            ctrl.getStateHash(),
            hBefore,
            `${ctx}: renderFrameRgba perturbed getStateHash without memory growth`,
        );
    }
    assert.strictEqual(
        ctrl.getLogicalStateHash(),
        lBefore,
        `${ctx}: renderFrameRgba perturbed getLogicalStateHash`,
    );
    return rgba;
}

async function runFuzzSequence(
    swfBytes: Uint8Array,
    baseCfg: DeterminismConfig,
    seed: number,
    maxOps: number,
    wasmLoader: () => Promise<DetVmWasmBinding>,
): Promise<string[]> {
    const rng = new SeededRng(seed);
    const cfg: DeterminismConfig = { ...baseCfg, wasmLoader };
    const ctrl = new DeterministicController();
    ctrl.configureDeterminism(cfg);
    ctrl.enableRollbackBuffer(6, 1);
    await ctrl.loadSwf(swfBytes);

    const slots: SavedSlot[] = [];
    const opLog: string[] = [];
    let timelinePure = true;
    let hasRecipeHistory = true;

    try {
        for (let op = 0; op < maxOps; op++) {
            const roll = rng.int(100);
            const ctx = `seed=${seed} op=${op} f=${ctrl.getFrameIndex()}`;

            if (roll < 36) {
                const evs = randomInputs(rng);
                const render = rng.bool();
                opLog.push(`stepFrame(n=${evs.length},render=${render})`);
                ctrl.stepFrame(evs, { render, playAudio: false });
            } else if (roll < 48) {
                const n = 1 + rng.int(4);
                const renderLastOnly = rng.bool();
                opLog.push(`stepFrames(${n},renderLastOnly=${renderLastOnly})`);
                ctrl.stepFrames(n, { renderLastOnly, playAudio: false });
            } else if (roll < 56) {
                const target = ctrl.getFrameIndex() + 1 + rng.int(3);
                const renderLastOnly = rng.bool();
                opLog.push(`stepUntil(f>=${target},renderLastOnly=${renderLastOnly})`);
                const stopped = ctrl.stepUntil(
                    (s) => s.frameIndex >= target,
                    { maxFrames: 8, renderLastOnly, playAudio: false },
                );
                assert.strictEqual(stopped, target, `${ctx}: stepUntil stopped at ${stopped}`);
            } else if (roll < 66) {
                opLog.push("assertObservationPurity");
                await assertObservationPurity(ctrl, ctx);
            } else if (roll < 76) {
                let includeRecipe = rng.bool();
                if (!hasRecipeHistory && includeRecipe) {
                    // Verify controller enforces the delta-only history safety guard
                    opLog.push("saveStateDelta(recipe=true->expectReject)");
                    await assert.rejects(
                        () => ctrl.saveStateDelta({ includeRecipe: true }),
                        /delta-only|Layer-1/i,
                    );
                    includeRecipe = false;
                }
                opLog.push(`saveStateDelta(recipe=${includeRecipe})`);
                const blob = await ctrl.saveStateDelta({ includeRecipe });
                const info = await inspectSaveState(blob);
                assert.strictEqual(info.header.frame_index, ctrl.getFrameIndex(), `${ctx}: save frame mismatch`);
                assert.strictEqual(info.hasCanonicalRecipe, includeRecipe, `${ctx}: save hasRecipe mismatch`);
                const stateHash = ctrl.getStateHash();
                const logicalHash = ctrl.getLogicalStateHash();
                const { rgba } = await ctrl.renderFrameRgba();
                if (slots.length >= 4) slots.shift();
                slots.push({
                    blob,
                    frameIndex: ctrl.getFrameIndex(),
                    stateHash,
                    logicalHash,
                    rgba,
                    includeRecipe,
                    timelinePure,
                    hasRecipeHistory,
                });
            } else if (roll < 84 && slots.length > 0) {
                const idx = rng.int(slots.length);
                const slot = slots[idx]!;
                opLog.push(`loadStateDelta(slot=${idx},f=${slot.frameIndex},recipe=${slot.includeRecipe})`);
                const res = await ctrl.loadStateDelta(slot.blob);
                assert.strictEqual(res.frameIndex, slot.frameIndex, `${ctx}: load frame mismatch`);
                assert.strictEqual(
                    ctrl.getLogicalStateHash(),
                    slot.logicalHash,
                    `${ctx}: loadStateDelta logicalHash mismatch`,
                );
                const { rgba } = await ctrl.renderFrameRgba();
                assert.strictEqual(
                    diffRgbaFrames(rgba, slot.rgba).equal,
                    true,
                    `${ctx}: loadStateDelta RGBA mismatch`,
                );
                if (!slot.includeRecipe) {
                    // Delta-only load MUST clear phantom recorded inputs
                    assert.strictEqual(
                        ctrl.getRecordedEvents().length,
                        0,
                        `${ctx}: delta-only load left stale phantom inputs`,
                    );
                    timelinePure = slot.frameIndex === 0 ? slot.timelinePure : false;
                    hasRecipeHistory = slot.frameIndex === 0;
                } else {
                    timelinePure = slot.timelinePure;
                    hasRecipeHistory = slot.hasRecipeHistory;
                }
            } else if (roll < 90 && ctrl.getFrameIndex() >= 2 && timelinePure) {
                const cur = ctrl.getFrameIndex();
                const choice = rng.int(3);
                if (choice === 0) {
                    const target = Math.max(0, cur - 1 - rng.int(Math.min(cur, 4)));
                    const injected: Record<number, ReplayInputEvent[]> = {};
                    if (target < cur) {
                        injected[target] = randomInputs(rng);
                    }
                    opLog.push(`rollbackAndResimulate(${target}<-${cur})`);
                    await ctrl.rollbackAndResimulate(target, injected, {
                        renderIntermediate: rng.bool(),
                    });
                    assert.strictEqual(ctrl.getFrameIndex(), cur, `${ctx}: rollback frame mismatch`);
                } else if (choice === 1) {
                    const back = 1 + rng.int(Math.min(cur, 3));
                    opLog.push(`rewindFrames(${back})`);
                    await ctrl.rewindFrames(back);
                    assert.strictEqual(ctrl.getFrameIndex(), cur - back, `${ctx}: rewind frame mismatch`);
                } else {
                    const target = rng.int(cur);
                    opLog.push(`seekLiveFrame(${target})`);
                    await ctrl.seekLiveFrame(target);
                    assert.strictEqual(ctrl.getFrameIndex(), target, `${ctx}: seekLiveFrame mismatch`);
                }
            } else if (roll < 95 && ctrl.getFrameIndex() >= 1 && timelinePure) {
                const curFrame = ctrl.getFrameIndex();
                const expectedLogical = ctrl.getLogicalStateHash();
                const expectedSols = await ctrl.exportSols();
                const { rgba: expectedRgba } = await ctrl.renderFrameRgba();
                opLog.push(`exportReplayVerify(f=${curFrame})`);

                const replayBlob = await ctrl.exportReplay();
                const meta = await inspectReplay(replayBlob);
                assert.strictEqual(meta.header.total_frames, curFrame, `${ctx}: replay totalFrames mismatch`);

                const peer = new DeterministicController();
                try {
                    peer.configureDeterminism(cfg);
                    await peer.loadSwf(swfBytes);
                    await peer.loadReplay(replayBlob);
                    await peer.seekReplay(curFrame);
                    assert.strictEqual(
                        peer.getLogicalStateHash(),
                        expectedLogical,
                        `${ctx}: peer replay logicalHash mismatch`,
                    );
                    assert.deepStrictEqual(
                        await peer.exportSols(),
                        expectedSols,
                        `${ctx}: peer replay SOLs mismatch`,
                    );
                    const { rgba: peerRgba } = await peer.renderFrameRgba();
                    assert.strictEqual(
                        diffRgbaFrames(peerRgba, expectedRgba).equal,
                        true,
                        `${ctx}: peer replay RGBA mismatch`,
                    );
                    // Exercise takeOverReplay -> step -> seekReplay recovery
                    peer.takeOverReplay();
                    peer.stepFrame([], { render: false, playAudio: false });
                    const mid = Math.floor(curFrame / 2);
                    await peer.seekReplay(mid);
                    assert.strictEqual(peer.getFrameIndex(), mid, `${ctx}: peer seekReplay after takeover`);
                } finally {
                    peer.destroy();
                }
            } else if (roll < 98) {
                const key = `fuzz_sol_${rng.int(3)}`;
                const data = new Uint8Array([0x00, 0xbf, op & 0xff, rng.int(256)]);
                const mode = rng.bool() ? "merge" : "replace";
                opLog.push(`importSols(${key},mode=${mode})`);
                await ctrl.importSols([[key, data]], { mode });
                const allSols = await ctrl.exportSols();
                const found = allSols.find(([name]) => name === key);
                if (!found) {
                    throw new Error(`${ctx}: SOL ${key} missing after importSols`);
                }
                assert.deepStrictEqual(found[1], data, `${ctx}: SOL ${key} bytes mismatch`);
                if (ctrl.getFrameIndex() > 0) {
                    timelinePure = false;
                }
            } else {
                opLog.push("reload(loadSwf)");
                await ctrl.loadSwf(swfBytes);
                assert.strictEqual(ctrl.getFrameIndex(), 0, `${ctx}: reload did not reset frame 0`);
                assert.strictEqual(ctrl.getRecordedEvents().length, 0, `${ctx}: reload kept events`);
                timelinePure = true;
                hasRecipeHistory = true;
            }
        }
        return opLog;
    } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        throw new Error(
            `State-machine fuzzer failed (seed=${seed}, ops=${opLog.length}): ${msg}\nTrace: ${opLog.join(" -> ")}`,
        );
    } finally {
        ctrl.destroy();
    }
}

describe("Autonomous Model-Based State-Machine Fuzzer & Memory-Growth Stress", function () {
    this.timeout(120_000);

    it("seeded model-based API state-machine fuzzer maintains purity, save/load, rollback, and replay invariants", async function () {
        const numSeeds = Math.max(1, Number(process.env["DET_FUZZ_SEEDS"] ?? 3));
        const opsPerSeed = Math.max(10, Number(process.env["DET_FUZZ_OPS"] ?? 30));

        const swfPaths = [
            path.join(repoRoot, "tests/tests/swfs/avm1/mouse_events/test.swf"),
            path.join(repoRoot, "tests/tests/swfs/avm2/dictionary_foreach/test.swf"),
            path.join(repoRoot, "tests/tests/swfs/avm2/bitmapdata_colortransform/test.swf"),
        ];
        const loader = makeWasmLoader();

        for (const swfPath of swfPaths) {
            const raw = fs.readFileSync(swfPath);
            const swfBytes = new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);

            for (let s = 0; s < numSeeds; s++) {
                const seed = 0x51a7e000 + s * 7919 + swfPaths.indexOf(swfPath) * 131;
                const cfg: DeterminismConfig = {
                    seed: BigInt(seed),
                    startEpochMs: 1_710_000_000_000,
                    fixedFps: 60,
                    timezoneOffsetSecs: -18_000,
                    checkpointIntervalFrames: 8,
                    };
                await runFuzzSequence(swfBytes, cfg, seed, opsPerSeed, loader);
            }
        }
    });

    it("runtime WASM memory-growth & allocator-perturbation stress preserves save/load, rollback, and RGBA parity", async function () {
        const swfPath = path.join(
            repoRoot,
            "tests/tests/swfs/avm2/bitmapdata_draw/test.swf",
        );
        const raw = fs.readFileSync(swfPath);
        const swfBytes = new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);

        const baseCfg: DeterminismConfig = {
            seed: 0x600dcafen,
            startEpochMs: 1_710_000_000_000,
            fixedFps: 60,
            checkpointIntervalFrames: 4,
            };

        let bindingA: DetVmWasmBinding | null = null;
        let bindingB: DetVmWasmBinding | null = null;
        const ctrlA = new DeterministicController();
        const ctrlB = new DeterministicController();

        try {
            ctrlA.configureDeterminism({
                ...baseCfg,
                wasmLoader: makeWasmLoader((b) => {
                    bindingA = b;
                }),
            });
            ctrlB.configureDeterminism({
                ...baseCfg,
                wasmLoader: makeWasmLoader((b) => {
                    bindingB = b;
                }),
            });
            ctrlA.enableRollbackBuffer(4, 1);
            ctrlB.enableRollbackBuffer(4, 1);
            await Promise.all([ctrlA.loadSwf(swfBytes), ctrlB.loadSwf(swfBytes)]);
            const liveA = (): DetVmWasmBinding => {
                if (!bindingA) {
                    throw new Error("Expected WASM binding A to be initialized");
                }
                return bindingA;
            };
            const liveB = (): DetVmWasmBinding => {
                if (!bindingB) {
                    throw new Error("Expected WASM binding B to be initialized");
                }
                return bindingB;
            };
            // Confirm both bindings are initialized
            liveA();
            liveB();

            // Step both to frame 5 and save a smaller-memory snapshot on A
            ctrlA.stepFrames(5, { renderLastOnly: true });
            ctrlB.stepFrames(5, { renderLastOnly: true });
            const smallMemLen = liveA().memory.buffer.byteLength;
            const saveSmall = await ctrlA.saveStateDelta({ includeRecipe: true });
            const smallInfo = await inspectSaveState(saveSmall);
            assert.ok(
                smallInfo.header.raw_mem_len > 0 &&
                    smallInfo.header.raw_mem_len <= smallMemLen,
                `Expected effective raw_mem_len in (0, ${smallMemLen}], got ${smallInfo.header.raw_mem_len}`,
            );
            const hashAt5 = ctrlA.getLogicalStateHash();
            // Note: renderFrameRgba() may shrink-reboot the WASM instance into a fresh binding
            // if SoftCanvas grew linear memory, so always read `liveA()` dynamically afterward!
            const rgbaAt5 = (await ctrlA.renderFrameRgba()).rgba;

            // Force WASM linear memory growth (+8 pages = +512 KB) mid-session on A's live memory
            // and touch the top newly grown page so trailing-zero stripping cannot elide it!
            const activeA = liveA();
            const preGrowMemLen = activeA.memory.buffer.byteLength;
            activeA.memory.grow(8);
            const grownMemLen = activeA.memory.buffer.byteLength;
            assert.strictEqual(grownMemLen, preGrowMemLen + 8 * 65_536);
            new Uint8Array(activeA.memory.buffer)[grownMemLen - 1] = 0xab;

            // Step A forward after growth, save grown snapshot, verify rawMemLen reflects grown size
            ctrlA.stepFrames(6, { renderLastOnly: true });
            const saveGrown = await ctrlA.saveStateDelta({ includeRecipe: true });
            const grownInfo = await inspectSaveState(saveGrown);
            assert.strictEqual(grownInfo.header.raw_mem_len, grownMemLen);
            const hashAt11 = ctrlA.getLogicalStateHash();
            const rgbaAt11 = (await ctrlA.renderFrameRgba()).rgba;

            // 1. Load GROWN snapshot onto SMALLER-memory peer B -> B must auto-grow and match bit-for-bit!
            assert.ok(
                liveB().memory.buffer.byteLength < grownMemLen,
                `Expected Peer B memory (${liveB().memory.buffer.byteLength}) < grown snapshot (${grownMemLen})`,
            );
            await ctrlB.loadStateDelta(saveGrown);
            assert.ok(
                liveB().memory.buffer.byteLength >= grownMemLen,
                "Peer B must grow WASM memory to apply larger snapshot",
            );
            assert.strictEqual(ctrlB.getFrameIndex(), 11);
            assert.strictEqual(ctrlB.getLogicalStateHash(), hashAt11);
            assert.strictEqual(
                diffRgbaFrames((await ctrlB.renderFrameRgba()).rgba, rgbaAt11).equal,
                true,
            );

            // 2. Load SMALLER snapshot (frame 5) back onto GROWN peer A (rawMemLen < curMemLen)!
            await ctrlA.loadStateDelta(saveSmall);
            assert.strictEqual(ctrlA.getFrameIndex(), 5);
            assert.strictEqual(ctrlA.getLogicalStateHash(), hashAt5);
            assert.strictEqual(
                diffRgbaFrames((await ctrlA.renderFrameRgba()).rgba, rgbaAt5).equal,
                true,
            );

            // 3. Re-step A from 5 -> 11 after restoring smaller snapshot onto larger linear memory
            ctrlA.stepFrames(6, { renderLastOnly: true });
            assert.strictEqual(ctrlA.getLogicalStateHash(), hashAt11);
            assert.strictEqual(
                diffRgbaFrames((await ctrlA.renderFrameRgba()).rgba, rgbaAt11).equal,
                true,
            );

            // 4. Force rollbackAndResimulate across grown memory and verify parity with B
            const injected: Record<number, ReplayInputEvent[]> = {
                9: [{ kind: "mouse_move", x: 120, y: 90 }],
            };
            await ctrlA.rollbackAndResimulate(8, injected, { renderIntermediate: true });
            await ctrlB.rollbackAndResimulate(8, injected, { renderIntermediate: false });
            assert.strictEqual(ctrlA.getLogicalStateHash(), ctrlB.getLogicalStateHash());
            assert.strictEqual(
                diffRgbaFrames(
                    (await ctrlA.renderFrameRgba()).rgba,
                    (await ctrlB.renderFrameRgba()).rgba,
                ).equal,
                true,
            );
        } finally {
            ctrlA.destroy();
            ctrlB.destroy();
        }
    });
});
