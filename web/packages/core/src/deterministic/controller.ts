/**
 * Host controller (`DeterministicController`) managing the isolated zero-externref
 * `ruffle_det_vm.wasm` instance, compiled `WebAssembly.Module` reuse cache,
 * `T0` baseline copy, 4 KB page-delta save states with shrinking-memory protection,
 * host-owned event logs, checkpoint-accelerated replays, rollback ring buffer,
 * and Canvas2D/WebAudio output bridge.
 */

import { currentScriptURL } from "../current-script.js";
import {
    CanvasAudioBridge,
    type BridgeResourceSnapshot,
    type CanvasBridgeRemoteObserver,
    type WgpuPresenterLike,
} from "./canvas-bridge.js";
import type { MovieMetadata } from "../public/player/movie-metadata.js";
import {
    applyPageDeltaToWasmMemory,
    countDirtyPages,
    encodeInputBatch,
    encodePageDeltaRaw,
    encodeReplayEnvelope,
    encodeSaveStateEnvelope,
    findDirtyPageIndices,
    formatHex64,
    PAGE_SIZE,
    gzipCompress,
    gzipDecompress,
    hashBaselineT0,
    hashDirtyPages,
    inspectReplay,
    inspectSaveState,
    normalizeFlashParameters,
    normalizeMaxTimeoutChecks,
    packAssetsBundle,
    parametersEqual,
    parseReplayEnvelope,
    parseSaveStateEnvelope,
    xxHash64,
} from "./codec.js";
import type {
    CompiledDetVmModule,
    DetVmWasmBinding,
    DeterminismConfig,
    DeterministicEventListener,
    DeterministicEventMap,
    DeterministicEventName,
    DeterministicMemoryStats,
    DeterministicPlayerAPI,
    ExportReplayOptions,
    FrameDigests,
    FrameRgbaResult,
    HeldInputsSnapshot,
    ImportSolsOptions,
    LoadStateResult,
    ReplayHeader,
    ReplayInputEvent,
    ReplayInputEventBase,
    ReplayInspection,
    ReplayPlaybackState,
    RollbackOptions,
    SaveStateInspection,
    SaveStateOptions,
    StampedReplayEvent,
    StepFrameOptions,
    StepFramesOptions,
    StepUntilOptions,
    StepUntilPredicate,
    VirtualAssetRequest,
    VirtualAssetResolver,
    VirtualAssetResolverResult,
    VirtualTimeSnapshot,
    WasmDetVmInstance,
} from "./types.js";

let nextDetVmImportNonce = 0;
let detVmJsModuleImportCount = 0;

interface DetVmJsModule {
    default: (
        source?:
            | WebAssembly.Module
            | { module_or_path: WebAssembly.Module },
    ) => Promise<{ memory: WebAssembly.Memory }>;
    __ruffle_det_reset_instance?: () => void;
    __ruffle_det_wasm_build_id?: string | undefined;
    WasmDeterministicVm: DetVmWasmBinding["WasmDeterministicVm"];
    decode_replay_blob: DetVmWasmBinding["decode_replay_blob"];
    extract_replay_checkpoint_delta?: DetVmWasmBinding["extract_replay_checkpoint_delta"];
    decode_save_state_header: DetVmWasmBinding["decode_save_state_header"];
    extract_save_state_page_delta: DetVmWasmBinding["extract_save_state_page_delta"];
    extract_save_state_recipe: DetVmWasmBinding["extract_save_state_recipe"];
    default_wasm_build_id: DetVmWasmBinding["default_wasm_build_id"];
}

/**
 * Free-list pool of imported `ruffle_det_vm.js` ES module slots keyed by resolved module URL.
 * Each active `DeterministicController` borrows at most one slot and reuses it across
 * reboots/seeks via `__ruffle_det_reset_instance()`, returning it to the pool on `destroy()`.
 * This prevents unbounded browser ES module-registry growth while keeping concurrent
 * player instances 100% isolated.
 */
const detVmJsModulePool = new Map<string, DetVmJsModule[]>();

const DET_HOST_CALLBACKS_SYM = Symbol.for("ruffle.det.hostCallbacks");
const DET_OOB_CALLBACKS_SYM = Symbol.for("ruffle.det.oobCallbacks");

function hasOobHostCallbacks(): boolean {
    return Boolean((globalThis as Record<symbol, unknown>)[DET_OOB_CALLBACKS_SYM]);
}

/**
 * Module-level cache of compiled `WebAssembly.Module`s keyed by resolved `.wasm` URL.
 * Reusing a compiled `WebAssembly.Module` avoids re-fetching and re-compiling the
 * multi-megabyte deterministic WASM binary on every reboot, replay load, or seek,
 * while still instantiating a 100% clean `WebAssembly.Instance` + linear memory.
 */
interface CompiledWasmEntry {
    module: WebAssembly.Module;
    wasmBuildId?: string | undefined;
}

const compiledWasmModuleCache = new Map<string, Promise<CompiledWasmEntry>>();
const compiledBytesCache = new WeakMap<
    ArrayBuffer | Uint8Array,
    Promise<CompiledWasmEntry>
>();
let detVmModuleCompileCount = 0;

/**
 * Derives a content-addressed `wasm_build_id` (`ruffle-det-vm-<16 hex chars>`)
 * directly from the loaded `.wasm` binary bytes via SHA-256 (matching `build_det_vm.ts`).
 */
export async function computeWasmBuildIdFromBytes(
    bytes: Uint8Array | ArrayBuffer,
): Promise<string> {
    const view =
        bytes instanceof Uint8Array
            ? new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength)
            : new Uint8Array(bytes);
    if (
        typeof crypto !== "undefined" &&
        crypto.subtle &&
        typeof crypto.subtle.digest === "function"
    ) {
        const ab = new ArrayBuffer(view.byteLength);
        new Uint8Array(ab).set(view);
        const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", ab));
        let hex = "";
        for (let i = 0; i < 8; i++) {
            hex += digest[i]!.toString(16).padStart(2, "0");
        }
        return `ruffle-det-vm-${hex}`;
    }
    return `ruffle-det-vm-${formatHex64(xxHash64(view, 0x5246_5742n))}`;
}

export function getDetVmModuleCompileCount(): number {
    return detVmModuleCompileCount;
}

export function getDetVmJsModuleImportCount(): number {
    return detVmJsModuleImportCount;
}

export function clearDetVmModuleCache(): void {
    compiledWasmModuleCache.clear();
    detVmJsModulePool.clear();
    detVmModuleCompileCount = 0;
    detVmJsModuleImportCount = 0;
}

function solsEqual(
    a: Array<[string, number[]]>,
    b: Array<[string, number[]]>,
): boolean {
    if (a.length !== b.length) {
        return false;
    }
    for (let i = 0; i < a.length; i++) {
        const [ak, av] = a[i]!;
        const [bk, bv] = b[i]!;
        if (ak !== bk || av.length !== bv.length) {
            return false;
        }
        for (let j = 0; j < av.length; j++) {
            if (av[j] !== bv[j]) {
                return false;
            }
        }
    }
    return true;
}

/**
 * Precompiles `ruffle_det_vm_bg.wasm` bytes into a reusable `WebAssembly.Module` paired
 * with its content-hashed `wasmBuildId`. Pass both `{ detVmWasmSource: module,
 * detVmWasmBuildId: wasmBuildId }` into `configureDeterminism()` to share one compiled
 * module across instances/workers while preserving exact Layer-2 save-state & checkpoint parity.
 */
export async function compileDetVmModule(
    bytes: Uint8Array | ArrayBuffer,
): Promise<CompiledDetVmModule> {
    const ab = new ArrayBuffer(bytes.byteLength);
    const copy = new Uint8Array(ab);
    copy.set(bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes));
    const [module, wasmBuildId] = await Promise.all([
        WebAssembly.compile(copy),
        computeWasmBuildIdFromBytes(copy),
    ]);
    return { module, wasmBuildId };
}

export async function resolveCompiledWasmModule(
    baseModuleUrl: string,
    source?: DeterminismConfig["detVmWasmSource"],
): Promise<CompiledWasmEntry> {
    if (
        typeof WebAssembly !== "undefined" &&
        source instanceof WebAssembly.Module
    ) {
        return { module: source };
    }
    if (source instanceof ArrayBuffer || source instanceof Uint8Array) {
        const cached = compiledBytesCache.get(source);
        if (cached) {
            return cached;
        }
        detVmModuleCompileCount++;
        const ab = new ArrayBuffer(source.byteLength);
        const copy = new Uint8Array(ab);
        copy.set(
            source instanceof Uint8Array ? source : new Uint8Array(source),
        );
        const promise = (async (): Promise<CompiledWasmEntry> => {
            const [module, wasmBuildId] = await Promise.all([
                WebAssembly.compile(copy),
                computeWasmBuildIdFromBytes(copy),
            ]);
            return { module, wasmBuildId };
        })();
        compiledBytesCache.set(source, promise);
        promise.catch(() => {
            compiledBytesCache.delete(source);
        });
        return promise;
    }

    const wasmUrl =
        source !== undefined
            ? String(source)
            : new URL("ruffle_det_vm_bg.wasm", baseModuleUrl).href;

    const cached = compiledWasmModuleCache.get(wasmUrl);
    if (cached) {
        return cached;
    }

    detVmModuleCompileCount++;
    const promise = (async (): Promise<CompiledWasmEntry> => {
        const response = await fetch(wasmUrl);
        if (!response.ok) {
            throw new Error(
                `Failed to fetch deterministic WASM (${response.status}): ${wasmUrl}`,
            );
        }
        const bytes = await response.arrayBuffer();
        const [module, wasmBuildId] = await Promise.all([
            WebAssembly.compile(bytes),
            computeWasmBuildIdFromBytes(bytes),
        ]);
        return { module, wasmBuildId };
    })();
    compiledWasmModuleCache.set(wasmUrl, promise);
    promise.catch(() => {
        compiledWasmModuleCache.delete(wasmUrl);
    });
    return promise;
}

interface RollbackPagePatch {
    /** Byte length of the previous slot before transitioning to this slot. */
    prevLen: number;
    /** Sorted 4 KB page indices (< prevLen) that differed from the previous slot. */
    pageIndices: Uint32Array;
    /** Packed pre-change bytes of those pages from the previous slot. */
    prevPageBytes: Uint8Array;
}

interface RollbackSlot {
    frameIndex: number;
    targetLen: number;
    /**
     * Reverse page patch transforming this slot back into the immediately preceding slot.
     * `null` on the oldest retained slot in `#rollbackRing`.
     */
    reversePatch: RollbackPagePatch | null;
    bridgeResources: BridgeResourceSnapshot;
    rendered: boolean;
}

function normalizeSolsList(
    sols?: Array<[string, Uint8Array | number[]]>,
): Array<[string, number[]]> {
    if (!sols || sols.length === 0) {
        return [];
    }
    return sols.map(([name, data]): [string, number[]] => [
        name,
        data instanceof Uint8Array ? Array.from(data) : [...data],
    ]);
}

function mergeSolsLists(
    base: Array<[string, number[]]>,
    overrides: Array<[string, number[]]>,
): Array<[string, number[]]> {
    if (overrides.length === 0) {
        return base.map(([k, v]) => [k, [...v]]);
    }
    const merged = new Map<string, number[]>();
    for (const [k, v] of base) {
        merged.set(k, [...v]);
    }
    for (const [k, v] of overrides) {
        merged.set(k, [...v]);
    }
    return Array.from(merged.entries());
}

interface RecordedCheckpoint {
    frameIndex: number;
    stateHash: bigint;
    deltaRaw: Uint8Array;
}

function stripPlayerId(ev: ReplayInputEvent): ReplayInputEventBase {
    const copy = { ...ev };
    delete copy.playerId;
    return copy;
}

const WASM_PAGE_BYTES = 65536;

function alignWasmMemoryBytes(byteLen: number): number {
    return Math.ceil(byteLen / WASM_PAGE_BYTES) * WASM_PAGE_BYTES;
}

interface RawPendingAssetRequest {
    rawUrl: string;
    resolvedUrl: string;
    requestKey?: string;
    method: string;
    body?: number[];
    contentType?: string;
}

type LazyAssetFetchOutcome =
    | { ok: true; data: Uint8Array; url: string }
    | { ok: false; error: string };

function isPromiseLike<T>(val: unknown): val is PromiseLike<T> {
    return (
        val !== null &&
        (typeof val === "object" || typeof val === "function") &&
        typeof (val as { then?: unknown }).then === "function"
    );
}

function normalizeAssetBytes(
    raw: Uint8Array | ArrayBuffer | ArrayLike<number>,
): Uint8Array {
    if (raw instanceof Uint8Array) {
        return raw;
    }
    if (raw instanceof ArrayBuffer) {
        return new Uint8Array(raw);
    }
    if (ArrayBuffer.isView(raw)) {
        return new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
    }
    return Uint8Array.from(raw);
}

function normalizeAssetResolverResult(
    result: VirtualAssetResolverResult,
): { data: Uint8Array; url?: string } | null {
    if (result === null || result === undefined) {
        return null;
    }
    if (
        result instanceof Uint8Array ||
        result instanceof ArrayBuffer ||
        ArrayBuffer.isView(result)
    ) {
        return { data: normalizeAssetBytes(result as Uint8Array | ArrayBuffer) };
    }
    if (
        typeof result === "object" &&
        "data" in result &&
        result.data !== undefined &&
        result.data !== null
    ) {
        const data = normalizeAssetBytes(result.data);
        return typeof result.url === "string" && result.url.length > 0
            ? { data, url: result.url }
            : { data };
    }
    if (
        typeof result === "object" &&
        "length" in result &&
        typeof (result as ArrayLike<number>).length === "number"
    ) {
        return { data: Uint8Array.from(result as ArrayLike<number>) };
    }
    return null;
}

export class DeterministicController implements DeterministicPlayerAPI {
    #config: DeterminismConfig | null = null;
    #binding: DetVmWasmBinding | null = null;
    #jsModuleSlot: { url: string; mod: DetVmJsModule } | null = null;
    #vm: WasmDetVmInstance | null = null;
    #swfBytes: Uint8Array | null = null;
    #swfUrl = "";
    #baseUrl = "";
    #lazyAssetCache = new Map<string, { data: Uint8Array; url: string }>();
    #lazyAssetFailures = new Map<string, string>();
    #inFlightAssetFetches = new Map<string, Promise<LazyAssetFetchOutcome>>();
    #resolvingAssetsPromise: Promise<number> | null = null;
    #backgroundAssetResolutionObserver: (() => void) | null = null;
    #pendingRequestsSnapshot: VirtualAssetRequest[] | null = null;
    #vmSwfUrlCache = "";
    #vmBaseUrlCache = "";
    #loadGen = 0;
    #configParameters: Array<[string, string]> = [];
    #configInitialSols: Array<[string, number[]]> = [];
    #parameters: Array<[string, string]> = [];
    #lastPresentedFrame = -1;
    #movieMetadata: MovieMetadata | null = null;
    #wasmBuildId = "";
    #swfSha256Hex = "";
    #assetManifestSha256Hex = "";
    #initialSols: Array<[string, number[]]> = [];
    #baselineT0: Uint8Array | null = null;
    #baselineT0Hash: bigint | null = null;
    #baselineT0HashHex = "";
    #bridgeResourcesT0: BridgeResourceSnapshot | null = null;
    #bridge = new CanvasAudioBridge();

    // Host-owned live input queue & canonical recorded event log (kept outside WASM RAM!)
    #pendingLiveInputs: ReplayInputEvent[] = [];
    #recordedInputsByFrame: Map<number, ReplayInputEvent[]> = new Map();
    #recordedCheckpoints: RecordedCheckpoint[] = [];
    #checkpointIntervalFrames = 0;
    #maxRecordedCheckpoints = 24;
    #suppressAutoCheckpointUntilFrame = -1;
    // Frame index from which `#recordedInputsByFrame` is complete (`0` normally;
    // `> 0` after loading a delta-only `RFSS` save state with `includeRecipe: false`).
    #historyStartFrame = 0;

    // Replay playback state
    #loadedReplay: ReplayHeader | null = null;
    #loadedReplayCheckpointDeltas: Uint8Array[] = [];
    #replayEventsMap: Map<number, ReplayInputEvent[]> = new Map();
    #replayPlaying = false;
    #replayTakenOver = false;
    #replaySpeed = 1;
    #lastSeekUsedCheckpoint = false;

    // Incremental reverse-diff rollback ring buffer (in JS heap, outside WASM RAM)
    #rollbackCapacity = 0;
    #rollbackSnapshotInterval = 1;
    #rollbackRing: RollbackSlot[] = [];
    /** Exact WASM linear memory snapshot at `#rollbackRing[last]`, or null when empty. */
    #rollbackHeadMem: Uint8Array | null = null;
    /** Copy-on-write guard: set when `#captureLiveRollbackSnapshot` shares `#rollbackHeadMem`. */
    #rollbackHeadMemShared = false;
    /** Warm reusable double-buffer for `#rollbackHeadMem` (avoids fresh OS page faults on large SWFs). */
    #rollbackHeadAltMem: Uint8Array | null = null;
    /** Warm reusable scratch buffer for atomic rollback / live-state preservation snapshots. */
    #atomicSnapScratch: Uint8Array | null = null;
    #atomicSnapBusy = false;
    /** Warm reusable scratch buffer for `#materializeRollbackSlotMemory(..., true)`. */
    #materializeScratch: Uint8Array | null = null;
    /** Warm reusable scratch buffer for transient raw page-delta encode/decompress. */
    #deltaRawScratch: Uint8Array | null = null;

    // Fixed-timestep rAF loop state
    #rafId: number | null = null;
    #lastRafMs = 0;
    #accumulatorMs = 0;
    /** Rolling host per-step execution durations (ms) for upstream-parity adaptive maxSteps. */
    #recentStepMs: number[] = [];
    /** Rolling host rAF intervals (ms) to detect async GPU/compositor saturation. */
    #recentRafDtMs: number[] = [];
    #playbackSpeed = 1;
    // Set if synchronous `stepUntil(predicate, { renderLastOnly: true })` triggered `memory.grow()`.
    #memoryGrewDuringSyncPreview = false;

    // Opt-in trace/fscommand hooks & typed lifecycle events
    #traceObserver: ((message: string) => void) | null = null;
    #fsCommandHandlers: Array<(command: string, args: string) => void> = [];
    #listeners: Map<DeterministicEventName, Set<(payload: never) => void>> =
        new Map();

    // Async lifecycle serialization & rAF gating
    #opQueue: Promise<void> = Promise.resolve();
    #inFlightOps = 0;
    #destroyed = false;

    #runExclusive<T>(fn: () => Promise<T>): Promise<T> {
        if (this.#destroyed) {
            return Promise.reject(
                new Error("DeterministicController has been destroyed."),
            );
        }
        this.#inFlightOps++;
        const run = async (): Promise<T> => {
            if (this.#destroyed) {
                throw new Error("DeterministicController has been destroyed.");
            }
            return await fn();
        };
        const result = this.#opQueue.then(run, run).finally(() => {
            this.#inFlightOps--;
            if (this.#destroyed && this.#inFlightOps === 0) {
                this.#cleanupDestroyedResources();
            }
        });
        this.#opQueue = result.then(
            () => undefined,
            () => undefined,
        );
        return result;
    }

    /**
     * Pure-JS zero-WASM replay inspector (`RFRP` v1).
     * Reads header, metadata, duration, checkpoints, and event counts without booting WASM.
     */
    static inspectReplay(blob: Uint8Array): Promise<ReplayInspection> {
        return inspectReplay(blob);
    }

    /**
     * Pure-JS zero-WASM save-state inspector (`RFSS` v1).
     * Reads header, payload flags, and embedded Layer-1 recipe without booting WASM.
     */
    static inspectSaveState(blob: Uint8Array): Promise<SaveStateInspection> {
        return inspectSaveState(blob);
    }

    static compileDetVmModule(
        bytes: Uint8Array | ArrayBuffer,
    ): Promise<CompiledDetVmModule> {
        return compileDetVmModule(bytes);
    }

    configureDeterminism(config: DeterminismConfig): void {
        const normalizedTz =
            config.timezoneOffsetSecs !== undefined &&
            Number.isFinite(config.timezoneOffsetSecs)
                ? Math.trunc(config.timezoneOffsetSecs)
                : 0;
        const normalizedMaxTimeoutChecks = normalizeMaxTimeoutChecks(
            config.maxTimeoutChecks,
        );
        const normalizedParams = normalizeFlashParameters(config.parameters);
        const normalizedInitialSols = normalizeSolsList(config.initialSols);
        this.#configParameters = normalizedParams;
        this.#configInitialSols = normalizedInitialSols;
        const nextConfig: DeterminismConfig = {
            ...config,
            startEpochMs: Number.isFinite(config.startEpochMs)
                ? Math.round(config.startEpochMs)
                : 0,
            timezoneOffsetSecs: normalizedTz,
            parameters: normalizedParams,
        };
        if (normalizedMaxTimeoutChecks !== undefined) {
            nextConfig.maxTimeoutChecks = normalizedMaxTimeoutChecks;
        } else {
            delete nextConfig.maxTimeoutChecks;
        }
        this.#config = nextConfig;
        this.#parameters = normalizedParams;
        this.#checkpointIntervalFrames = Math.max(
            0,
            Math.floor(config.checkpointIntervalFrames ?? 0),
        );
        this.#maxRecordedCheckpoints =
            config.maxRecordedCheckpoints !== undefined
                ? Math.max(0, Math.floor(config.maxRecordedCheckpoints))
                : 24;
        this.#rollbackSnapshotInterval = Math.max(
            1,
            Math.floor(config.rollbackSnapshotInterval ?? 1),
        );
    }

    get metadata(): MovieMetadata | null {
        return this.#movieMetadata;
    }

    readonly isWorkerMode = false;

    setRemoteBridgeObserver(observer: CanvasBridgeRemoteObserver | null): void {
        this.#bridge.setRemoteObserver(observer);
    }

    setBackgroundAssetResolutionObserver(
        observer: (() => void) | null,
    ): void {
        this.#backgroundAssetResolutionObserver = observer;
    }

    getInternalWasmHeapBytes(): number {
        return this.#binding?.memory.buffer.byteLength ?? 0;
    }

    /**
     * Executes up to `stepCount` live or replay frames in one deterministic tick
     * (used by the off-main-thread Worker host so catch-up steps execute in a single
     * Worker RPC round-trip with identical audio, replay, and lazy-asset pause semantics).
     */
    stepLiveTick(
        liveInputs: ReplayInputEvent[],
        stepCount: number,
        playAudio: boolean,
    ): { stepped: number; replayEnded: boolean; triggeredAssetResolution: boolean } {
        if (this.#destroyed || !this.#vm) {
            return {
                stepped: 0,
                replayEnded: false,
                triggeredAssetResolution: false,
            };
        }
        if (
            this.#inFlightOps > 0 ||
            this.#resolvingAssetsPromise !== null ||
            (this.#isLazyAssetsEnabled() &&
                Boolean(this.#vm.has_pending_asset_requests?.()))
        ) {
            return {
                stepped: 0,
                replayEnded: false,
                triggeredAssetResolution: false,
            };
        }
        const total = Math.max(0, Math.min(64, Math.floor(stepCount)));
        let stepped = 0;
        let replayEnded = false;
        let triggeredAssetResolution = false;
        for (let i = 0; i < total; i++) {
            const isReplayMode = Boolean(
                this.#loadedReplay && !this.#replayTakenOver,
            );
            if (isReplayMode) {
                if (!this.#replayPlaying) {
                    break;
                }
                if (this.frameIndex >= this.#loadedReplay!.total_frames) {
                    this.#replayPlaying = false;
                    replayEnded = true;
                    this.#emit("replayEnd", {
                        totalFrames: this.#loadedReplay!.total_frames,
                    });
                    break;
                }
            }
            const isFinalReplayFrame =
                isReplayMode &&
                this.frameIndex + 1 >= this.#loadedReplay!.total_frames;
            const isLastStep = i + 1 === total || isFinalReplayFrame;
            const inputs = isReplayMode
                ? (this.#replayEventsMap.get(this.frameIndex) ?? [])
                : i === 0
                  ? liveInputs
                  : [];
            this.#assertNoInFlightOp("stepFrame");
            this.#stepFrameInternal(
                inputs,
                { render: isLastStep, renderAudio: playAudio, playAudio },
                false,
                isLastStep,
            );
            stepped++;
            if (
                isReplayMode &&
                this.frameIndex >= this.#loadedReplay!.total_frames
            ) {
                this.#replayPlaying = false;
                replayEnded = true;
                this.#emit("replayEnd", {
                    totalFrames: this.#loadedReplay!.total_frames,
                });
                break;
            }
            if (
                this.#isLazyAssetsEnabled() &&
                this.#vm?.has_pending_asset_requests?.()
            ) {
                triggeredAssetResolution = true;
                this.#triggerBackgroundAssetResolution();
                break;
            }
        }
        return { stepped, replayEnded, triggeredAssetResolution };
    }

    setTraceObserver(observer: ((message: string) => void) | null): void {
        this.#traceObserver = observer;
        if (!hasOobHostCallbacks()) {
            this.#vm?.set_capture_traces?.(observer !== null);
        }
    }

    addFSCommandHandler(handler: (command: string, args: string) => void): void {
        this.#fsCommandHandlers.push(handler);
        if (!hasOobHostCallbacks()) {
            this.#vm?.set_capture_fscommands?.(
                this.#fsCommandHandlers.length > 0,
            );
        }
    }

    removeFSCommandHandler(
        handler: (command: string, args: string) => void,
    ): void {
        const idx = this.#fsCommandHandlers.indexOf(handler);
        if (idx >= 0) {
            this.#fsCommandHandlers.splice(idx, 1);
        }
        if (!hasOobHostCallbacks()) {
            this.#vm?.set_capture_fscommands?.(
                this.#fsCommandHandlers.length > 0,
            );
        }
    }

    #withHostObserverCallbacksSuppressed<T>(fn: () => T): T {
        const g = globalThis as Record<symbol, unknown>;
        const prev = g[DET_HOST_CALLBACKS_SYM];
        g[DET_HOST_CALLBACKS_SYM] = null;
        try {
            return fn();
        } finally {
            g[DET_HOST_CALLBACKS_SYM] = prev;
        }
    }

    #assertNoInFlightOp(method: string): void {
        if (this.#inFlightOps > 0) {
            throw new Error(
                `Cannot call ${method}() while an async deterministic VM operation is in progress.`,
            );
        }
    }

    #withHostObserverCallbacks<T>(fn: () => T): T {
        const g = globalThis as Record<symbol, unknown>;
        const prev = g[DET_HOST_CALLBACKS_SYM];
        const traceCb = this.#traceObserver;
        const fsHandlers = this.#fsCommandHandlers;
        const hasFs = fsHandlers.length > 0;
        if (traceCb === null && !hasFs) {
            g[DET_HOST_CALLBACKS_SYM] = null;
        } else {
            g[DET_HOST_CALLBACKS_SYM] = {
                onTrace: traceCb,
                onFsCommand: hasFs
                    ? (command: string, args: string): void => {
                          for (const handler of [...fsHandlers]) {
                              try {
                                  handler(command, args);
                              } catch {
                                  // Isolate user handler errors
                              }
                          }
                      }
                    : null,
            };
        }
        try {
            return fn();
        } finally {
            g[DET_HOST_CALLBACKS_SYM] = prev;
        }
    }

    on<K extends DeterministicEventName>(
        event: K,
        listener: DeterministicEventListener<K>,
    ): () => void {
        let set = this.#listeners.get(event);
        if (!set) {
            set = new Set();
            this.#listeners.set(event, set);
        }
        set.add(listener as (payload: never) => void);
        return () => this.off(event, listener);
    }

    off<K extends DeterministicEventName>(
        event: K,
        listener: DeterministicEventListener<K>,
    ): void {
        this.#listeners.get(event)?.delete(listener as (payload: never) => void);
    }

    #emit<K extends DeterministicEventName>(
        event: K,
        payload: DeterministicEventMap[K],
    ): void {
        const set = this.#listeners.get(event);
        if (!set || set.size === 0) {
            return;
        }
        for (const fn of Array.from(set)) {
            try {
                (fn as DeterministicEventListener<K>)(payload);
            } catch {
                // Isolate user listener exceptions from deterministic VM execution
            }
        }
    }

    get isConfigured(): boolean {
        return this.#config !== null;
    }

    get wasmBuildId(): string {
        return this.#wasmBuildId;
    }

    get swfSha256(): string {
        return this.#swfSha256Hex;
    }

    get assetManifestSha256(): string {
        return this.#assetManifestSha256Hex;
    }

    get canvasBridge(): CanvasAudioBridge {
        return this.#bridge;
    }

    #syncVirtualKeyboard(): void {
        const vm = this.#vm;
        if (!vm || typeof vm.is_virtual_keyboard_open !== "function") {
            return;
        }
        const open = Boolean(vm.is_virtual_keyboard_open());
        const seq =
            typeof vm.virtual_keyboard_open_seq === "function"
                ? Number(vm.virtual_keyboard_open_seq())
                : open
                  ? 1
                  : 0;
        this.#bridge.syncVirtualKeyboard(open, seq);
    }

    setTransparent(transparent: boolean): void {
        this.#bridge.setTransparent(transparent);
    }

    /**
     * Pre-fetches and compiles `ruffle_det_vm_bg.wasm` in the background so it overlaps
     * with SWF network fetches and `Rfd2WgpuPresenter` initialization.
     */
    async prewarm(): Promise<void> {
        const cfg = this.#config;
        if (!cfg || this.#destroyed || cfg.wasmLoader) {
            return;
        }
        const defaultUrl = currentScriptURL
            ? new URL("det-vm/ruffle_det_vm.js", currentScriptURL).href
            : "./det-vm/ruffle_det_vm.js";
        const baseUrl = cfg.detVmModuleUrl ?? defaultUrl;
        const resolvedBaseUrl =
            typeof location !== "undefined"
                ? new URL(baseUrl, location.href).href
                : baseUrl;
        await resolveCompiledWasmModule(resolvedBaseUrl, cfg.detVmWasmSource);
    }

    /**
     * Re-uploads all shapes/bitmaps/caches into the canvas/GPU presenter without
     * mutating WASM linear memory (used if a GPU resource snapshot was evicted).
     */
    rehydrateResources(drawCanvas: boolean = true): void {
        if (!this.#vm || !this.#binding || this.#destroyed) {
            return;
        }
        const mem = new Uint8Array(this.#binding.memory.buffer);
        const preLen = mem.byteLength;
        const saved = new Uint8Array(preLen);
        saved.set(mem);
        this.#vm.post_restore_sync();
        this.#bridge.clearResources();
        const pkt = this.#vm.render_current_frame();
        if (pkt.byteLength > 0) {
            this.#bridge.presentPacket(pkt, {
                drawCanvas,
                playAudio: false,
            });
        }
        if (this.#binding.memory.buffer.byteLength === preLen) {
            new Uint8Array(this.#binding.memory.buffer).set(saved, 0);
        }
    }

    attachCanvas(
        canvas: HTMLCanvasElement,
        virtualKeyboard?: HTMLInputElement | null,
        gpuPresenter?: WgpuPresenterLike | null,
    ): void {
        this.#bridge.attachCanvas(canvas, (ev) => {
            if (this.#loadedReplay && !this.#replayTakenOver) {
                return;
            }
            const isPaused = this.#rafId === null;
            if (isPaused && this.#config?.captureInputsWhilePaused === false) {
                return;
            }
            const shouldCoalesceMove =
                isPaused || this.#config?.inputCoalescing === "mouse_move";
            if (
                shouldCoalesceMove &&
                ev.kind === "mouse_move" &&
                this.#pendingLiveInputs.length > 0 &&
                this.#pendingLiveInputs[this.#pendingLiveInputs.length - 1]
                    ?.kind === "mouse_move"
            ) {
                this.#pendingLiveInputs[this.#pendingLiveInputs.length - 1] =
                    ev;
                return;
            }
            if (isPaused && this.#pendingLiveInputs.length >= 4096) {
                this.#pendingLiveInputs.shift();
            }
            this.#pendingLiveInputs.push(ev);
        }, virtualKeyboard, gpuPresenter);
    }

    setVolume(volume: number): void {
        this.#bridge.setVolume(volume);
    }

    /**
     * Loads a SWF into a freshly instantiated, isolated deterministic WASM VM,
     * preloads to frame 0, and automatically captures the post-preload `T0` baseline.
     */
    hasAssetResolver(): boolean {
        return this.#getAssetResolver() !== null;
    }

    #getAssetResolver(): VirtualAssetResolver | null {
        return (
            this.#config?.assetResolver ??
            this.#config?.assetFetcher ??
            null
        );
    }

    #isLazyAssetsEnabled(cfg: DeterminismConfig | null = this.#config): boolean {
        if (!cfg) {
            return false;
        }
        return Boolean(cfg.assetResolver || cfg.assetFetcher || cfg.lazyAssets);
    }

    async loadSwf(
        swfBytes: Uint8Array,
        swfUrl: string = "",
        initialSols: Array<[string, number[]]> = [],
        parameters?:
            | Array<[string, string]>
            | Record<string, string>
            | URLSearchParams
            | string
            | null,
        baseUrl: string = "",
    ): Promise<void> {
        const bytesCopy = new Uint8Array(swfBytes);
        const solsCopy = initialSols.map(([k, v]): [string, number[]] => [
            k,
            [...v],
        ]);
        const loadParams = normalizeFlashParameters(parameters);
        const normalizedSwfUrl = swfUrl.trim();
        const normalizedBaseUrl = baseUrl.trim();
        return this.#runExclusive(async () => {
            if (!this.#config) {
                throw new Error(
                    "Deterministic mode not configured. Call configureDeterminism() before load().",
                );
            }
            const mergedParams =
                loadParams.length > 0
                    ? [...this.#configParameters, ...loadParams]
                    : [...this.#configParameters];
            const mergedSols = mergeSolsLists(
                this.#configInitialSols,
                solsCopy,
            );
            this.#parameters = mergedParams;
            this.#swfBytes = bytesCopy;
            this.#swfUrl = normalizedSwfUrl;
            this.#baseUrl = normalizedBaseUrl;
            this.#loadGen++;
            this.#lazyAssetCache.clear();
            this.#lazyAssetFailures.clear();
            this.#inFlightAssetFetches.clear();
            this.#resolvingAssetsPromise = null;
            this.#initialSols = mergedSols;
            this.#recordedInputsByFrame.clear();
            this.#recordedCheckpoints = [];
            this.#clearRollbackRing();
            this.#pendingLiveInputs = [];
            this.#historyStartFrame = 0;
            this.#clearReplayState();
            this.#bridge.resetAudio();
            this.#bridge.clearResources();

            await this.#bootFreshVm(this.#config, this.#initialSols);
            this.captureBaseline();
        });
    }

    async #bootFreshVm(
        cfg: DeterminismConfig,
        initialSols: Array<[string, number[]]>,
        suppressObservers: boolean = false,
    ): Promise<void> {
        if (!this.#swfBytes) {
            throw new Error("No SWF loaded");
        }
        if (this.#vm) {
            const prevVm = this.#vm;
            this.#vm = null;
            try {
                prevVm.free();
            } catch {
                // Ignore traps if prior WASM linear memory was corrupted before recovery reboot;
                // the entire WebAssembly.Instance is being discarded immediately below.
            }
        }

        // Always instantiate a fresh WebAssembly.Instance (reusing the compiled
        // WebAssembly.Module!) so linear memory starts from an identical clean heap.
        this.#binding = await this.#loadBinding(cfg);
        if (this.#destroyed) {
            this.#binding = null;
            this.#releaseJsModuleSlot();
            throw new Error("DeterministicController has been destroyed.");
        }
        const seedMask = 0xffff_ffffn;
        const seedLo = Number(cfg.seed & seedMask);
        const seedHi = Number((cfg.seed >> 32n) & seedMask);
        const fixedFps = cfg.fixedFps ?? 0;
        const wasmBuildId =
            this.#binding.wasmBuildId ?? this.#binding.default_wasm_build_id();
        const ruffleCommit = cfg.ruffleCommit ?? "unknown";
        const solsJson =
            initialSols.length > 0 ? JSON.stringify(initialSols) : "";
        const assetsBin = packAssetsBundle(cfg.virtualAssets);
        const effectiveSwfUrl = (this.#swfUrl || cfg.swfUrl || "").trim();
        const effectiveBaseUrl = (this.#baseUrl || cfg.baseUrl || "").trim();
        const lazyAssetsEnabled = this.#isLazyAssetsEnabled(cfg);
        const timezoneOffsetSecs =
            cfg.timezoneOffsetSecs !== undefined &&
            Number.isFinite(cfg.timezoneOffsetSecs)
                ? Math.trunc(cfg.timezoneOffsetSecs)
                : 0;
        const params = this.#parameters;
        const paramsJson = params.length > 0 ? JSON.stringify(params) : "";
        const bootBinding = this.#binding;
        const swfBytes = this.#swfBytes;
        const normalizedBootCap = normalizeMaxTimeoutChecks(
            cfg.maxTimeoutChecks,
        );
        const createVm = () => {
            if (
                typeof bootBinding.WasmDeterministicVm.new_with_options ===
                "function"
            ) {
                return bootBinding.WasmDeterministicVm.new_with_options(
                    swfBytes,
                    effectiveSwfUrl,
                    seedLo,
                    seedHi,
                    cfg.startEpochMs,
                    fixedFps,
                    timezoneOffsetSecs,
                    wasmBuildId,
                    ruffleCommit,
                    solsJson,
                    assetsBin,
                    paramsJson,
                    normalizedBootCap,
                    effectiveBaseUrl.length > 0 ? effectiveBaseUrl : undefined,
                    lazyAssetsEnabled ? true : undefined,
                );
            } else if (
                assetsBin.byteLength > 0 &&
                typeof bootBinding.WasmDeterministicVm.new_with_assets ===
                    "function"
            ) {
                return bootBinding.WasmDeterministicVm.new_with_assets(
                    swfBytes,
                    effectiveSwfUrl,
                    seedLo,
                    seedHi,
                    cfg.startEpochMs,
                    fixedFps,
                    wasmBuildId,
                    ruffleCommit,
                    solsJson,
                    assetsBin,
                );
            } else {
                return new bootBinding.WasmDeterministicVm(
                    swfBytes,
                    effectiveSwfUrl,
                    seedLo,
                    seedHi,
                    cfg.startEpochMs,
                    fixedFps,
                    wasmBuildId,
                    ruffleCommit,
                    solsJson,
                );
            }
        };
        this.#vm = suppressObservers
            ? this.#withHostObserverCallbacksSuppressed(createVm)
            : this.#withHostObserverCallbacks(createVm);
        // Keep setter call for older WASM bindings that did not accept the
        // trailing `maxTimeoutChecks` argument in `new_with_options`.
        if (typeof this.#vm.set_max_timeout_checks === "function") {
            this.#vm.set_max_timeout_checks(normalizedBootCap ?? 0);
        }
        this.#pendingRequestsSnapshot = null;
        if (lazyAssetsEnabled) {
            this.#vmSwfUrlCache =
                typeof this.#vm.swf_url === "function"
                    ? this.#vm.swf_url()
                    : (this.#swfUrl || this.#config?.swfUrl || "");
            this.#vmBaseUrlCache =
                typeof this.#vm.base_url === "function"
                    ? this.#vm.base_url()
                    : (this.#baseUrl || this.#config?.baseUrl || this.#vmSwfUrlCache);
        } else {
            this.#vmSwfUrlCache = "";
            this.#vmBaseUrlCache = "";
        }
        if (
            lazyAssetsEnabled &&
            typeof this.#vm.has_pending_asset_requests === "function" &&
            this.#vm.has_pending_asset_requests()
        ) {
            this.#drainSyncPendingAssets(this.#vm, suppressObservers);
            if (
                this.#vm.has_pending_asset_requests() &&
                this.#getAssetResolver()
            ) {
                await this.#resolvePendingAssetsInternal(suppressObservers);
            }
            if (!this.#vm.has_pending_asset_requests()) {
                this.#vm.prepare_for_snapshot();
            }
        }
        this.#bridge.setAudioFps(this.#vm.effective_fps());
        this.#lastPresentedFrame = -1;
        this.#memoryGrewDuringSyncPreview = false;
        this.#wasmBuildId = wasmBuildId;
        this.#swfSha256Hex = this.#vm.swf_sha256_hex();
        this.#assetManifestSha256Hex =
            typeof this.#vm.asset_manifest_sha256_hex === "function"
                ? this.#vm.asset_manifest_sha256_hex()
                : "";
        if (typeof this.#vm.movie_metadata_json === "function") {
            try {
                this.#movieMetadata = JSON.parse(
                    this.#vm.movie_metadata_json(),
                ) as MovieMetadata;
            } catch {
                this.#movieMetadata = null;
            }
        } else {
            this.#movieMetadata = {
                width: this.#vm.stage_width(),
                height: this.#vm.stage_height(),
                frameRate: this.#vm.effective_fps(),
                numFrames: 1,
                swfVersion: 10,
                backgroundColor: null,
                isActionScript3: false,
                uncompressedLength: this.#swfBytes.byteLength,
            };
        }
        if (!hasOobHostCallbacks()) {
            if (this.#traceObserver !== null) {
                this.#vm.set_capture_traces?.(true);
            }
            if (this.#fsCommandHandlers.length > 0) {
                this.#vm.set_capture_fscommands?.(true);
            }
        }
    }

    #releaseJsModuleSlot(): void {
        if (!this.#jsModuleSlot) {
            return;
        }
        const { url, mod } = this.#jsModuleSlot;
        this.#jsModuleSlot = null;
        if (typeof mod.__ruffle_det_reset_instance === "function") {
            mod.__ruffle_det_reset_instance();
            const pool = detVmJsModulePool.get(url) ?? [];
            pool.push(mod);
            detVmJsModulePool.set(url, pool);
        }
    }

    async #loadBinding(cfg: DeterminismConfig): Promise<DetVmWasmBinding> {
        if (cfg.wasmLoader) {
            return await cfg.wasmLoader();
        }
        const defaultUrl = currentScriptURL
            ? new URL("det-vm/ruffle_det_vm.js", currentScriptURL).href
            : "./det-vm/ruffle_det_vm.js";
        const baseUrl = cfg.detVmModuleUrl ?? defaultUrl;
        const resolvedBaseUrl =
            typeof location !== "undefined"
                ? new URL(baseUrl, location.href).href
                : baseUrl;

        const compiledPromise = resolveCompiledWasmModule(
            resolvedBaseUrl,
            cfg.detVmWasmSource,
        );

        let mod: DetVmJsModule | null = null;
        if (
            this.#jsModuleSlot &&
            this.#jsModuleSlot.url === resolvedBaseUrl &&
            typeof this.#jsModuleSlot.mod.__ruffle_det_reset_instance ===
                "function"
        ) {
            mod = this.#jsModuleSlot.mod;
            mod.__ruffle_det_reset_instance!();
        } else {
            this.#releaseJsModuleSlot();
            const pool = detVmJsModulePool.get(resolvedBaseUrl);
            if (pool && pool.length > 0) {
                mod = pool.pop()!;
                mod.__ruffle_det_reset_instance?.();
                this.#jsModuleSlot = { url: resolvedBaseUrl, mod };
            }
        }

        if (!mod) {
            const sep = resolvedBaseUrl.includes("?") ? "&" : "?";
            const moduleUrl = `${resolvedBaseUrl}${sep}detInstance=${++nextDetVmImportNonce}`;
            detVmJsModuleImportCount++;
            mod = (await import(
                /* webpackIgnore: true */ moduleUrl
            )) as DetVmJsModule;
            if (typeof mod.__ruffle_det_reset_instance === "function") {
                this.#jsModuleSlot = { url: resolvedBaseUrl, mod };
            }
            if (this.#destroyed) {
                throw new Error("DeterministicController has been destroyed.");
            }
        }

        const compiled = await compiledPromise;
        if (this.#destroyed) {
            throw new Error("DeterministicController has been destroyed.");
        }
        const initOut = await mod.default({ module_or_path: compiled.module });
        if (this.#destroyed) {
            throw new Error("DeterministicController has been destroyed.");
        }
        // Prefer the build-embedded SHA-256 `wasm_build_id` for the default bundled
        // WASM so plain HTTP (no `crypto.subtle`) and HTTPS contexts agree on identical IDs.
        const wasmBuildId =
            cfg.detVmWasmBuildId ??
            (cfg.detVmWasmSource === undefined && mod.__ruffle_det_wasm_build_id
                ? mod.__ruffle_det_wasm_build_id
                : (compiled.wasmBuildId ??
                  mod.__ruffle_det_wasm_build_id ??
                  mod.default_wasm_build_id()));
        return {
            memory: initOut.memory,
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

    /**
     * Captures the post-preload T0 linear-memory image into JS heap (outside WASM RAM)
     * so subsequent 4 KB page-delta snapshots exclude write-once static assets automatically.
     */
    captureBaseline(): void {
        this.#captureMemoryBaseline();
        if (this.#bridgeResourcesT0 && !this.#rollbackHeadMemShared) {
            this.#bridge.releaseResourceSnapshot(this.#bridgeResourcesT0);
        }
        this.#bridgeResourcesT0 = this.#bridge.snapshotResources();
        this.#bridge.pinResourceSnapshot(this.#bridgeResourcesT0);
    }

    /**
     * Refreshes only the linear-memory T0 baseline without overwriting `#bridgeResourcesT0`,
     * used when rebooting a fresh WASM instance mid-session while `#bridge` holds frame-N state.
     */
    #captureMemoryBaseline(): void {
        const { vm, binding } = this.#requireReady();
        vm.prepare_for_snapshot();
        const mem = new Uint8Array(binding.memory.buffer);
        this.#baselineT0 = new Uint8Array(mem.byteLength);
        this.#baselineT0.set(mem);
        this.#baselineT0Hash = hashBaselineT0(this.#baselineT0);
        this.#baselineT0HashHex = formatHex64(this.#baselineT0Hash);
    }

    /**
     * Manually captures a replay keyframe checkpoint at the current frame in JS heap.
     * Included automatically on `exportReplay()` for fast `seekReplay()`.
     */
    captureReplayCheckpoint(): void {
        const { vm, binding } = this.#requireReady();
        if (!this.#baselineT0) {
            return;
        }
        const frameIndex = vm.frame_index();
        const memView = new Uint8Array(binding.memory.buffer);
        const { raw, stateHash } = encodePageDeltaRaw(this.#baselineT0, memView);
        const existingIdx = this.#recordedCheckpoints.findIndex(
            (c) => c.frameIndex === frameIndex,
        );
        const entry: RecordedCheckpoint = {
            frameIndex,
            stateHash,
            deltaRaw: raw,
        };
        if (existingIdx >= 0) {
            this.#recordedCheckpoints[existingIdx] = entry;
        } else {
            this.#recordedCheckpoints.push(entry);
            this.#recordedCheckpoints.sort((a, b) => a.frameIndex - b.frameIndex);
        }
        this.#pruneRecordedCheckpoints();
        this.#emit("checkpoint", {
            frameIndex,
            stateHash: formatHex64(stateHash),
        });
    }

    #pruneRecordedCheckpoints(): void {
        const maxCount = this.#maxRecordedCheckpoints;
        if (maxCount === 0) {
            return;
        }
        const MAX_CHECKPOINT_BYTES = 64 * 1024 * 1024;
        const arr = this.#recordedCheckpoints;
        let totalBytes = 0;
        for (const cp of arr) {
            totalBytes += cp.deltaRaw.byteLength;
        }
        while (
            arr.length > 2 &&
            (arr.length > maxCount ||
                (arr.length > 4 && totalBytes > MAX_CHECKPOINT_BYTES))
        ) {
            // Evict the interior checkpoint whose removal creates the smallest gap
            // (preserving earliest frame and newest frame for fast seeks).
            let bestIdx = 1;
            let bestGap = Number.POSITIVE_INFINITY;
            for (let i = 1; i < arr.length - 1; i++) {
                const gap = arr[i + 1]!.frameIndex - arr[i - 1]!.frameIndex;
                if (gap < bestGap) {
                    bestGap = gap;
                    bestIdx = i;
                }
            }
            const [removed] = arr.splice(bestIdx, 1);
            if (removed) {
                totalBytes -= removed.deltaRaw.byteLength;
            }
        }
    }

    /**
     * Advances the VM by exactly 1 deterministic logical frame.
     * Uses zero-JSON `step_frame_empty` / `step_frame_bin` when available.
     */
    stepFrame(
        inputs?: ReplayInputEvent[],
        options?: StepFrameOptions,
    ): Uint8Array | null {
        this.#assertNoInFlightOp("stepFrame");
        return this.#stepFrameInternal(inputs, options, false);
    }

    /**
     * Advances 1 deterministic logical frame and awaits any on-demand external
     * assets queued by `assetResolver` / `assetFetcher` before returning.
     */
    async stepFrameAsync(
        inputs?: ReplayInputEvent[],
        options?: StepFrameOptions,
    ): Promise<Uint8Array | null> {
        return this.#runExclusive(async () => {
            const packet = this.#stepFrameInternal(inputs, options, false);
            if (
                this.#isLazyAssetsEnabled() &&
                this.#vm &&
                typeof this.#vm.has_pending_asset_requests === "function" &&
                this.#vm.has_pending_asset_requests() &&
                this.#getAssetResolver()
            ) {
                await this.#resolvePendingAssetsInternal(false);
            }
            return packet;
        });
    }

    hasPendingAssetRequests(): boolean {
        if (!this.#isLazyAssetsEnabled()) {
            return false;
        }
        return Boolean(this.#vm?.has_pending_asset_requests?.());
    }

    getPendingAssetRequests(): VirtualAssetRequest[] {
        if (!this.#vm || typeof this.#vm.pending_asset_requests_json !== "function") {
            return [];
        }
        return this.#parsePendingAssetRequests(this.#vm);
    }

    provideVirtualAsset(
        url: string,
        data: Uint8Array | ArrayBuffer | ArrayLike<number>,
        finalUrl?: string,
    ): void {
        const { vm } = this.#requireReady();
        const bytes = new Uint8Array(normalizeAssetBytes(data));
        const resolvedFinal =
            typeof finalUrl === "string" && finalUrl.length > 0 ? finalUrl : url;
        this.#lazyAssetFailures.delete(url);
        this.#lazyAssetCache.set(url, { data: bytes, url: resolvedFinal });
        if (typeof vm.provide_virtual_asset === "function") {
            this.#pendingRequestsSnapshot = null;
            const finalArg = resolvedFinal !== url ? resolvedFinal : undefined;
            this.#withHostObserverCallbacks(() => {
                vm.provide_virtual_asset!(url, bytes, finalArg, undefined);
            });
        }
    }

    failVirtualAsset(
        url: string,
        errorMessage: string = "Virtual asset fetch failed",
    ): void {
        const { vm } = this.#requireReady();
        const msg = errorMessage || "Virtual asset fetch failed";
        this.#lazyAssetCache.delete(url);
        this.#lazyAssetFailures.set(url, msg);
        if (typeof vm.fail_virtual_asset === "function") {
            this.#pendingRequestsSnapshot = null;
            this.#withHostObserverCallbacks(() => {
                vm.fail_virtual_asset!(url, msg, undefined);
            });
        }
    }

    async resolvePendingAssets(): Promise<number> {
        return this.#runExclusive(async () => {
            return this.#resolvePendingAssetsInternal(false);
        });
    }

    #parsePendingAssetRequests(vm: WasmDetVmInstance): VirtualAssetRequest[] {
        if (this.#pendingRequestsSnapshot !== null) {
            return this.#pendingRequestsSnapshot;
        }
        if (typeof vm.pending_asset_requests_json !== "function") {
            return [];
        }
        const rawJson = vm.pending_asset_requests_json();
        if (!rawJson || rawJson === "[]") {
            return [];
        }
        let parsed: RawPendingAssetRequest[];
        try {
            parsed = JSON.parse(rawJson) as RawPendingAssetRequest[];
        } catch {
            return [];
        }
        const swfUrl =
            this.#vmSwfUrlCache ||
            this.#swfUrl ||
            this.#config?.swfUrl ||
            "";
        const baseUrl =
            this.#vmBaseUrlCache ||
            this.#baseUrl ||
            this.#config?.baseUrl ||
            swfUrl;
        const result = parsed.map((item) => {
            const req: VirtualAssetRequest = {
                rawUrl: item.rawUrl,
                resolvedUrl: item.resolvedUrl,
                method: item.method,
                baseUrl,
                swfUrl,
            };
            if (Array.isArray(item.body)) {
                req.body = Uint8Array.from(item.body);
            }
            if (
                typeof item.requestKey === "string" &&
                item.requestKey.length > 0
            ) {
                req.requestKey = item.requestKey;
            }
            if (typeof item.contentType === "string") {
                req.contentType = item.contentType;
            }
            return req;
        });
        this.#pendingRequestsSnapshot = result;
        return result;
    }

    #applyAssetOutcome(
        vm: WasmDetVmInstance,
        resolvedUrl: string,
        cacheKey: string,
        outcome: LazyAssetFetchOutcome,
        suppressObservers: boolean,
    ): void {
        this.#pendingRequestsSnapshot = null;
        const keyArg = cacheKey !== resolvedUrl ? cacheKey : undefined;
        const deliver = (): void => {
            if (outcome.ok) {
                const finalArg =
                    outcome.url !== resolvedUrl ? outcome.url : undefined;
                vm.provide_virtual_asset?.(
                    resolvedUrl,
                    outcome.data,
                    finalArg,
                    keyArg,
                );
            } else {
                vm.fail_virtual_asset?.(resolvedUrl, outcome.error, keyArg);
            }
        };
        if (suppressObservers) {
            this.#withHostObserverCallbacksSuppressed(deliver);
        } else {
            this.#withHostObserverCallbacks(deliver);
        }
    }

    /**
     * Synchronously fulfills any pending lazy asset requests that are already
     * in `#lazyAssetCache` / `#lazyAssetFailures` (zero-latency rollback & seek)
     * or answered synchronously by a non-Promise `assetResolver`. If the resolver
     * returns a Promise, deduplicates and tracks it in `#inFlightAssetFetches`
     * without invoking the resolver a second time.
     */
    #drainSyncPendingAssets(
        vm: WasmDetVmInstance,
        suppressObservers: boolean,
    ): number {
        if (
            typeof vm.has_pending_asset_requests !== "function" ||
            !vm.has_pending_asset_requests()
        ) {
            return 0;
        }
        const loadGen = this.#loadGen;
        const resolver = this.#getAssetResolver();
        let resolvedTotal = 0;
        for (let round = 0; round < 16; round++) {
            if (!vm.has_pending_asset_requests()) {
                break;
            }
            const pending = this.#parsePendingAssetRequests(vm);
            if (pending.length === 0) {
                break;
            }
            let madeProgress = false;
            for (const req of pending) {
                const reqUrl = req.resolvedUrl;
                const cacheKey = req.requestKey ?? reqUrl;
                const cached = this.#lazyAssetCache.get(cacheKey);
                if (cached) {
                    this.#applyAssetOutcome(
                        vm,
                        reqUrl,
                        cacheKey,
                        { ok: true, data: cached.data, url: cached.url },
                        suppressObservers,
                    );
                    resolvedTotal++;
                    madeProgress = true;
                    continue;
                }
                const failedMsg = this.#lazyAssetFailures.get(cacheKey);
                if (failedMsg !== undefined) {
                    this.#applyAssetOutcome(
                        vm,
                        reqUrl,
                        cacheKey,
                        { ok: false, error: failedMsg },
                        suppressObservers,
                    );
                    resolvedTotal++;
                    madeProgress = true;
                    continue;
                }
                if (!resolver || this.#inFlightAssetFetches.has(cacheKey)) {
                    continue;
                }
                try {
                    const maybe = resolver(reqUrl, req);
                    if (isPromiseLike<VirtualAssetResolverResult>(maybe)) {
                        const wrapped = Promise.resolve(maybe)
                            .then((res): LazyAssetFetchOutcome => {
                                const normalized =
                                    normalizeAssetResolverResult(res);
                                if (!normalized) {
                                    const err = `Asset resolver returned no data for ${reqUrl}`;
                                    if (
                                        !this.#destroyed &&
                                        this.#loadGen === loadGen
                                    ) {
                                        this.#lazyAssetFailures.set(
                                            cacheKey,
                                            err,
                                        );
                                    }
                                    return { ok: false, error: err };
                                }
                                const copy = new Uint8Array(normalized.data);
                                const finalUrl = normalized.url ?? reqUrl;
                                if (
                                    !this.#destroyed &&
                                    this.#loadGen === loadGen
                                ) {
                                    this.#lazyAssetFailures.delete(cacheKey);
                                    this.#lazyAssetCache.set(cacheKey, {
                                        data: copy,
                                        url: finalUrl,
                                    });
                                }
                                return { ok: true, data: copy, url: finalUrl };
                            })
                            .catch((err): LazyAssetFetchOutcome => {
                                const msg =
                                    err instanceof Error
                                        ? err.message
                                        : String(err);
                                if (
                                    !this.#destroyed &&
                                    this.#loadGen === loadGen
                                ) {
                                    this.#lazyAssetFailures.set(cacheKey, msg);
                                }
                                return { ok: false, error: msg };
                            })
                            .finally(() => {
                                if (
                                    this.#loadGen === loadGen &&
                                    this.#inFlightAssetFetches.get(cacheKey) ===
                                        wrapped
                                ) {
                                    this.#inFlightAssetFetches.delete(cacheKey);
                                }
                            });
                        this.#inFlightAssetFetches.set(cacheKey, wrapped);
                    } else {
                        const normalized = normalizeAssetResolverResult(maybe);
                        if (!normalized) {
                            const err = `Asset resolver returned no data for ${reqUrl}`;
                            this.#lazyAssetFailures.set(cacheKey, err);
                            this.#applyAssetOutcome(
                                vm,
                                reqUrl,
                                cacheKey,
                                { ok: false, error: err },
                                suppressObservers,
                            );
                        } else {
                            const copy = new Uint8Array(normalized.data);
                            const finalUrl = normalized.url ?? reqUrl;
                            this.#lazyAssetFailures.delete(cacheKey);
                            this.#lazyAssetCache.set(cacheKey, {
                                data: copy,
                                url: finalUrl,
                            });
                            this.#applyAssetOutcome(
                                vm,
                                reqUrl,
                                cacheKey,
                                { ok: true, data: copy, url: finalUrl },
                                suppressObservers,
                            );
                        }
                        resolvedTotal++;
                        madeProgress = true;
                    }
                } catch (err) {
                    const msg =
                        err instanceof Error ? err.message : String(err);
                    this.#lazyAssetFailures.set(cacheKey, msg);
                    this.#applyAssetOutcome(
                        vm,
                        reqUrl,
                        cacheKey,
                        { ok: false, error: msg },
                        suppressObservers,
                    );
                    resolvedTotal++;
                    madeProgress = true;
                }
            }
            if (!madeProgress) {
                break;
            }
        }
        return resolvedTotal;
    }

    async #resolvePendingAssetsInternal(
        suppressObservers: boolean = false,
    ): Promise<number> {
        const vm = this.#vm;
        if (
            !vm ||
            typeof vm.has_pending_asset_requests !== "function" ||
            !vm.has_pending_asset_requests()
        ) {
            return 0;
        }
        const loadGen = this.#loadGen;
        const resolver = this.#getAssetResolver();
        let resolvedTotal = this.#drainSyncPendingAssets(vm, suppressObservers);

        for (let round = 0; round < 32; round++) {
            this.#assertNotDestroyed();
            if (this.#loadGen !== loadGen) {
                break;
            }
            const curVm = this.#vm;
            if (
                !curVm ||
                typeof curVm.has_pending_asset_requests !== "function" ||
                !curVm.has_pending_asset_requests()
            ) {
                break;
            }
            const pending = this.#parsePendingAssetRequests(curVm);
            if (pending.length === 0) {
                break;
            }
            const tasks: Array<
                Promise<{
                    reqUrl: string;
                    cacheKey: string;
                    outcome: LazyAssetFetchOutcome;
                }>
            > = [];
            for (const req of pending) {
                const reqUrl = req.resolvedUrl;
                const cacheKey = req.requestKey ?? reqUrl;
                const cached = this.#lazyAssetCache.get(cacheKey);
                if (cached) {
                    tasks.push(
                        Promise.resolve({
                            reqUrl,
                            cacheKey,
                            outcome: {
                                ok: true,
                                data: cached.data,
                                url: cached.url,
                            },
                        }),
                    );
                    continue;
                }
                const failedMsg = this.#lazyAssetFailures.get(cacheKey);
                if (failedMsg !== undefined) {
                    tasks.push(
                        Promise.resolve({
                            reqUrl,
                            cacheKey,
                            outcome: { ok: false, error: failedMsg },
                        }),
                    );
                    continue;
                }
                let inFlight = this.#inFlightAssetFetches.get(cacheKey);
                if (!inFlight) {
                    if (!resolver) {
                        continue;
                    }
                    const created = Promise.resolve()
                        .then(() => resolver(reqUrl, req))
                        .then((res): LazyAssetFetchOutcome => {
                            const normalized =
                                normalizeAssetResolverResult(res);
                            if (!normalized) {
                                const err = `Asset resolver returned no data for ${reqUrl}`;
                                if (
                                    !this.#destroyed &&
                                    this.#loadGen === loadGen
                                ) {
                                    this.#lazyAssetFailures.set(cacheKey, err);
                                }
                                return { ok: false, error: err };
                            }
                            const copy = new Uint8Array(normalized.data);
                            const finalUrl = normalized.url ?? reqUrl;
                            if (
                                !this.#destroyed &&
                                this.#loadGen === loadGen
                            ) {
                                this.#lazyAssetFailures.delete(cacheKey);
                                this.#lazyAssetCache.set(cacheKey, {
                                    data: copy,
                                    url: finalUrl,
                                });
                            }
                            return { ok: true, data: copy, url: finalUrl };
                        })
                        .catch((err): LazyAssetFetchOutcome => {
                            const msg =
                                err instanceof Error
                                    ? err.message
                                    : String(err);
                            if (
                                !this.#destroyed &&
                                this.#loadGen === loadGen
                            ) {
                                this.#lazyAssetFailures.set(cacheKey, msg);
                            }
                            return { ok: false, error: msg };
                        })
                        .finally(() => {
                            if (
                                this.#loadGen === loadGen &&
                                this.#inFlightAssetFetches.get(cacheKey) ===
                                    created
                            ) {
                                this.#inFlightAssetFetches.delete(cacheKey);
                            }
                        });
                    inFlight = created;
                    this.#inFlightAssetFetches.set(cacheKey, created);
                }
                tasks.push(
                    inFlight.then((outcome) => ({ reqUrl, cacheKey, outcome })),
                );
            }
            if (tasks.length === 0) {
                break;
            }
            const outcomes = await Promise.all(tasks);
            this.#assertNotDestroyed();
            if (this.#loadGen !== loadGen) {
                break;
            }
            const targetVm = this.#vm;
            if (!targetVm) {
                break;
            }
            for (const { reqUrl, cacheKey, outcome } of outcomes) {
                this.#applyAssetOutcome(
                    targetVm,
                    reqUrl,
                    cacheKey,
                    outcome,
                    suppressObservers,
                );
                resolvedTotal++;
            }
            resolvedTotal += this.#drainSyncPendingAssets(
                targetVm,
                suppressObservers,
            );
        }

        // Capture a deferred auto-checkpoint if the frame that triggered this lazy load
        // landed on a checkpoint interval boundary.
        const finalVm = this.#vm;
        if (
            resolvedTotal > 0 &&
            this.#loadGen === loadGen &&
            finalVm &&
            !finalVm.has_pending_asset_requests?.() &&
            this.#checkpointIntervalFrames > 0 &&
            this.#baselineT0
        ) {
            const frameNow = finalVm.frame_index();
            if (
                frameNow > 0 &&
                frameNow > this.#suppressAutoCheckpointUntilFrame &&
                frameNow % this.#checkpointIntervalFrames === 0 &&
                !this.#recordedCheckpoints.some(
                    (cp) => cp.frameIndex === frameNow,
                )
            ) {
                this.captureReplayCheckpoint();
            }
        }
        return resolvedTotal;
    }

    #triggerBackgroundAssetResolution(): void {
        if (
            this.#resolvingAssetsPromise !== null ||
            this.#destroyed ||
            !this.#getAssetResolver()
        ) {
            return;
        }
        const loadGen = this.#loadGen;
        const promise = this.#runExclusive(async () => {
            return this.#resolvePendingAssetsInternal(false);
        })
            .catch((error) => {
                if (!this.#destroyed && this.#loadGen === loadGen) {
                    this.#emit("error", { error, context: "assetResolver" });
                }
                return 0;
            })
            .finally(() => {
                if (this.#resolvingAssetsPromise === promise) {
                    this.#resolvingAssetsPromise = null;
                }
                if (!this.#destroyed) {
                    this.#backgroundAssetResolutionObserver?.();
                }
            });
        this.#resolvingAssetsPromise = promise;
    }

    #stepFrameInternal(
        inputs?: ReplayInputEvent[],
        options?: StepFrameOptions,
        internalResim: boolean = false,
        drawCanvas: boolean = true,
    ): Uint8Array | null {
        const { vm, binding } = this.#requireReady();
        const render = options?.render ?? true;
        const renderAudio = options?.renderAudio ?? render;
        const frameBefore = vm.frame_index();

        let effectiveInputs: ReplayInputEvent[];
        if (inputs !== undefined) {
            effectiveInputs = inputs;
        } else if (
            this.#pendingLiveInputs.length > 0 &&
            (!this.#loadedReplay || this.#replayTakenOver)
        ) {
            effectiveInputs = this.#pendingLiveInputs;
            this.#pendingLiveInputs = [];
        } else {
            effectiveInputs = [];
        }

        // Save pre-frame state into rollback ring buffer if enabled & on interval boundary
        if (
            this.#rollbackCapacity > 0 &&
            this.#baselineT0 &&
            frameBefore % this.#rollbackSnapshotInterval === 0
        ) {
            this.#recordRollbackSlot(frameBefore, binding.memory);
        }

        if (effectiveInputs.length > 0) {
            this.#recordedInputsByFrame.set(frameBefore, [...effectiveInputs]);
        } else {
            this.#recordedInputsByFrame.delete(frameBefore);
        }

        const execStep = (): Uint8Array => {
            if (
                render !== renderAudio &&
                effectiveInputs.length === 0 &&
                typeof vm.step_frame_empty_with_flags === "function"
            ) {
                return vm.step_frame_empty_with_flags(render, renderAudio);
            } else if (
                render !== renderAudio &&
                effectiveInputs.length > 0 &&
                typeof vm.step_frame_bin_with_flags === "function"
            ) {
                return vm.step_frame_bin_with_flags(
                    encodeInputBatch(effectiveInputs),
                    render,
                    renderAudio,
                );
            } else if (
                effectiveInputs.length === 0 &&
                typeof vm.step_frame_empty === "function"
            ) {
                return vm.step_frame_empty(render || renderAudio);
            } else if (
                effectiveInputs.length > 0 &&
                typeof vm.step_frame_bin === "function"
            ) {
                return vm.step_frame_bin(
                    encodeInputBatch(effectiveInputs),
                    render || renderAudio,
                );
            } else {
                const inputsJson =
                    effectiveInputs.length > 0
                        ? JSON.stringify(effectiveInputs.map(stripPlayerId))
                        : "[]";
                return vm.step_frame(inputsJson, render || renderAudio);
            }
        };
        this.#pendingRequestsSnapshot = null;
        const packet = internalResim
            ? this.#withHostObserverCallbacksSuppressed(execStep)
            : this.#withHostObserverCallbacks(execStep);

        // Legacy fallback only for older WASM bindings lacking out-of-band symbol callbacks.
        if (!internalResim && !hasOobHostCallbacks()) {
            if (
                this.#traceObserver !== null &&
                typeof vm.drain_traces_json === "function"
            ) {
                const rawTraces = vm.drain_traces_json();
                if (rawTraces.length > 0) {
                    try {
                        const messages = JSON.parse(rawTraces) as string[];
                        for (const msg of messages) {
                            this.#traceObserver(msg);
                        }
                    } catch {
                        // Ignore malformed trace JSON
                    }
                }
            }
            if (
                this.#fsCommandHandlers.length > 0 &&
                typeof vm.drain_fscommands_json === "function"
            ) {
                const rawCmds = vm.drain_fscommands_json();
                if (rawCmds.length > 0) {
                    try {
                        const cmds = JSON.parse(rawCmds) as Array<
                            [string, string]
                        >;
                        for (const [command, args] of cmds) {
                            for (const handler of this.#fsCommandHandlers) {
                                handler(command, args);
                            }
                        }
                    } catch {
                        // Ignore malformed fscommand JSON
                    }
                }
            }
        }

        if (
            this.#isLazyAssetsEnabled() &&
            typeof vm.has_pending_asset_requests === "function" &&
            vm.has_pending_asset_requests()
        ) {
            this.#drainSyncPendingAssets(vm, internalResim);
        }

        const frameAfter = vm.frame_index();
        const hasPendingAssetsAfterStep =
            this.#isLazyAssetsEnabled() &&
            typeof vm.has_pending_asset_requests === "function" &&
            vm.has_pending_asset_requests();
        if (
            !hasPendingAssetsAfterStep &&
            this.#checkpointIntervalFrames > 0 &&
            this.#baselineT0 &&
            frameAfter > 0 &&
            frameAfter > this.#suppressAutoCheckpointUntilFrame &&
            frameAfter % this.#checkpointIntervalFrames === 0
        ) {
            this.captureReplayCheckpoint();
        }

        const wantsAudio = renderAudio && (options?.playAudio ?? true);
        const presented = (render || wantsAudio) && packet.byteLength > 0;
        if (presented) {
            const shouldDraw = render && drawCanvas;
            this.#bridge.presentPacket(packet, {
                drawCanvas: shouldDraw,
                playAudio: wantsAudio,
            });
            if (!internalResim && shouldDraw) {
                this.#syncVirtualKeyboard();
            }
            if (shouldDraw) {
                this.#lastPresentedFrame = frameAfter;
            }
        }
        if (!internalResim) {
            this.#emit("frame", {
                frameIndex: frameAfter,
                rendered: presented && drawCanvas,
            });
        }
        return presented ? packet : null;
    }

    #collectHostEvents(upToFrame?: number): StampedReplayEvent[] {
        const frames = Array.from(this.#recordedInputsByFrame.keys()).sort(
            (a, b) => a - b,
        );
        const stamped: StampedReplayEvent[] = [];
        for (const frame of frames) {
            if (upToFrame !== undefined && frame >= upToFrame) {
                break;
            }
            const evs = this.#recordedInputsByFrame.get(frame);
            if (!evs) {
                continue;
            }
            for (const ev of evs) {
                stamped.push({
                    frame,
                    player_id: (ev.playerId ?? 0) & 0xff,
                    event: stripPlayerId(ev),
                });
            }
        }
        return stamped;
    }

    #serializeMetadataJson(): string {
        if (!this.#config?.replayMetadata) {
            return "";
        }
        return JSON.stringify(this.#config.replayMetadata);
    }

    /**
     * Captures a portable compressed 4 KB page-delta save state (`RFSS` v1)
     * bundled with Layer 1 canonical replay recipe (built from host-owned event log)
     * and Layer 3 `.sol` SharedObjects. Encoded in pure JS so saving never allocates
     * compression scratch buffers inside WASM linear memory.
     */
    async saveStateDelta(options?: SaveStateOptions): Promise<Uint8Array> {
        const includeRecipe = options?.includeRecipe ?? true;
        const preserveLiveState = options?.preserveLiveState ?? false;
        const compression = options?.compression ?? "gzip";
        const skipGc = options?.skipGc ?? false;
        return this.#runExclusive(async () => {
        let { vm, binding } = this.#requireReady();
        if (!this.#baselineT0 || !this.#config) {
            throw new Error(
                "Baseline T0 not captured. Call captureBaseline() first.",
            );
        }
        if (includeRecipe && this.#historyStartFrame > 0) {
            throw new Error(
                `Cannot embed a Layer-1 canonical recipe after loading a delta-only save state at frame ${this.#historyStartFrame}. Pass { includeRecipe: false } to save another delta-only snapshot.`,
            );
        }

        const preLiveMemLen = binding.memory.buffer.byteLength;
        // Reuse warm scratch buffer (~6 ms on 80 MiB vs ~93 ms fresh OS page-fault slice)
        const preLiveSnap = preserveLiveState
            ? this.#acquireAtomicSnap(binding.memory.buffer)
            : null;
        const preLiveMem = preLiveSnap?.data ?? null;
        const mustForceShrink = this.#memoryGrewDuringSyncPreview;

        let frameIndex = 0;
        let effectiveFps = 0;
        let rawMemLen = 0;
        let raw!: Uint8Array;
        let stateHash = 0n;
        let sols: Array<[string, number[]]> = [];
        let captureFailed = false;
        try {
            if (skipGc && typeof vm.flush_shared_objects === "function") {
                vm.flush_shared_objects();
            } else {
                vm.prepare_for_snapshot();
            }
            frameIndex = vm.frame_index();
            effectiveFps = vm.effective_fps();
            // Read cached `sol_count()` BEFORE snapshotting memory so even older WASM bindings
            // that touched shadow stack during `sol_count()` never diverge live RAM from `raw`.
            const solCount =
                typeof vm.sol_count === "function" ? vm.sol_count() : -1;

            // Capture the page delta BEFORE reading `.sol` JSON so `export_sols_json()`
            // allocations inside WASM linear memory never pollute the saved snapshot or live RAM.
            const memView = new Uint8Array(binding.memory.buffer);
            const preExportMemLen = memView.byteLength;
            const encoded = encodePageDeltaRaw(this.#baselineT0, memView, {
                alloc: this.#allocDeltaRawScratch,
            });
            rawMemLen = encoded.targetLen;
            raw = encoded.raw;
            stateHash = encoded.stateHash;

            if (solCount !== 0) {
                sols = JSON.parse(vm.export_sols_json()) as Array<
                    [string, number[]]
                >;
            }

            if (!preserveLiveState && (solCount !== 0 || mustForceShrink)) {
                // Scrub any WASM heap/shadow-stack allocations caused by `export_sols_json()`
                // and force a clean shrink-reboot if an earlier sync preview grew WASM memory.
                if (
                    !mustForceShrink &&
                    binding.memory.buffer.byteLength === preExportMemLen
                ) {
                    applyPageDeltaToWasmMemory(
                        this.#baselineT0,
                        raw,
                        binding.memory,
                    );
                } else if (this.#config) {
                    await this.#bootFreshVm(
                        this.#config,
                        this.#initialSols,
                        true,
                    );
                    this.#captureMemoryBaseline();
                    ({ vm, binding } = this.#requireReady());
                    applyPageDeltaToWasmMemory(
                        this.#baselineT0!,
                        raw,
                        binding.memory,
                    );
                }
            }
        } catch (err) {
            captureFailed = true;
            throw err;
        } finally {
            if (!this.#destroyed && this.#baselineT0) {
                if (preserveLiveState && preLiveMem) {
                    try {
                        if (
                            !mustForceShrink &&
                            binding.memory.buffer.byteLength === preLiveMemLen
                        ) {
                            this.#writeSnapshotToWasmMemory(
                                preLiveMem,
                                binding.memory,
                            );
                        } else if (this.#config) {
                            await this.#bootFreshVm(
                                this.#config,
                                this.#initialSols,
                                true,
                            );
                            this.#captureMemoryBaseline();
                            const refreshed = this.#requireReady();
                            this.#writeSnapshotToWasmMemory(
                                preLiveMem,
                                refreshed.binding.memory,
                            );
                        }
                    } catch (scrubErr) {
                        if (!captureFailed) {
                            throw scrubErr;
                        }
                    }
                } else if (!preserveLiveState && captureFailed && raw) {
                    try {
                        applyPageDeltaToWasmMemory(
                            this.#baselineT0,
                            raw,
                            binding.memory,
                        );
                    } catch {
                        // Preserve original failure
                    }
                }
            }
            preLiveSnap?.release();
        }

        const pageDeltaGz =
            compression === "none" ? null : await gzipCompress(raw);
        this.#assertNotDestroyed();

        const ruffleCommit = this.#config.ruffleCommit ?? "unknown";
        const customSwfUrl = this.#customSwfUrlForEnvelope();
        const canonicalRecipe = includeRecipe
            ? await encodeReplayEnvelope({
                  wasmBuildId: this.#wasmBuildId,
                  ruffleCommit,
                  swfSha256Hex: this.#swfSha256Hex,
                  seed: this.#config.seed,
                  startEpochMs: this.#config.startEpochMs,
                  fixedFps: effectiveFps,
                  totalFrames: frameIndex,
                  initialSols: this.#initialSols,
                  checkpoints: [],
                  events: this.#collectHostEvents(frameIndex),
                  assetManifestSha256Hex: this.#assetManifestSha256Hex,
                  metadataJson: this.#serializeMetadataJson(),
                  timezoneOffsetSecs: this.#config.timezoneOffsetSecs,
                  parameters: this.#parameters,
                  swfUrl: customSwfUrl,
                  baseUrl: this.#customBaseUrlForEnvelope(),
                  maxTimeoutChecks: this.#config.maxTimeoutChecks,
                  compression,
              })
            : new Uint8Array(0);
        this.#assertNotDestroyed();
        return encodeSaveStateEnvelope({
            wasmBuildId: this.#wasmBuildId,
            ruffleCommit,
            swfSha256Hex: this.#swfSha256Hex,
            frameIndex,
            seed: this.#config.seed,
            startEpochMs: this.#config.startEpochMs,
            fixedFps: effectiveFps,
            rawMemLen,
            stateHash,
            canonicalRecipe,
            pageDeltaGz,
            pageDeltaRawUncompressed: compression === "none" ? raw : null,
            sols,
            assetManifestSha256Hex: this.#assetManifestSha256Hex,
            baselineT0Hash: this.#baselineT0Hash ?? undefined,
            timezoneOffsetSecs: this.#config.timezoneOffsetSecs,
            parameters: this.#parameters,
            swfUrl: customSwfUrl,
            baseUrl: this.#customBaseUrlForEnvelope(),
            maxTimeoutChecks: this.#config.maxTimeoutChecks,
        });
        });
    }

    /**
     * Restores a portable `RFSS` v1 save state:
     * - Same `wasm_build_id` + valid page delta -> instant O(dirty pages) WASM RAM restore
     *   with shrinking-memory guard (re-instantiates from cached `WebAssembly.Module` if
     *   current memory grew larger than `raw_mem_len` so future `memory.grow()` pointers stay exact).
     * - Different `wasm_build_id` (Ruffle upgraded!) -> automatic transparent fallback
     *   to Layer 1 canonical input recipe replay!
     */
    async loadStateDelta(blob: Uint8Array): Promise<LoadStateResult> {
        return this.#runExclusive(async () => {
            this.#bridge.resetAudio();
            const ready = this.#requireReady();
            let { vm, binding } = ready;

            // Parse the RFSS envelope in pure JS so we allocate 0 bytes in
            // WASM linear memory prior to patching.
            const { header, canonicalRecipe, pageDeltaGz } =
                parseSaveStateEnvelope(blob);
            const currentSha = this.#swfSha256Hex;
            if (header.swf_sha256 !== currentSha) {
                throw new Error(
                    `Save state SWF SHA-256 mismatch: expected ${currentSha}, got ${header.swf_sha256}`,
                );
            }
            const saveManifest = header.asset_manifest_sha256 ?? "";
            if (saveManifest !== this.#assetManifestSha256Hex) {
                throw new Error(
                    `Save state virtual asset manifest mismatch: expected ${this.#assetManifestSha256Hex || "<none>"}, got ${saveManifest || "<none>"}`,
                );
            }

            // Parse Layer 1 recipe in pure JS (zero WASM heap allocations) so we know
            // the save state's exact `initial_sols` and metadata before patching RAM.
            const recipeHeader = canonicalRecipe
                ? (await parseReplayEnvelope(canonicalRecipe)).header
                : null;
            this.#assertNotDestroyed();

            const saveSeed =
                (BigInt(header.seed_hi >>> 0) << 32n) |
                BigInt(header.seed_lo >>> 0);
            const currentEffectiveFps = vm.effective_fps();
            const desiredInitialSols = recipeHeader
                ? recipeHeader.initial_sols.map(
                      ([k, v]): [string, number[]] => [k, [...v]],
                  )
                : this.#initialSols;
            const desiredTz =
                header.timezone_offset_secs ??
                recipeHeader?.timezone_offset_secs ??
                0;
            const desiredParams = normalizeFlashParameters(
                header.parameters && header.parameters.length > 0
                    ? header.parameters
                    : recipeHeader?.parameters,
            );
            const desiredSwfUrl =
                header.swf_url ?? recipeHeader?.swf_url ?? undefined;
            const desiredBaseUrl =
                header.base_url ?? recipeHeader?.base_url ?? undefined;
            const canonicalSwfUrl = `https://ruffle.det/${currentSha}/movie.swf`;
            const currentEffectiveSwfUrl =
                (this.#swfUrl || this.#config?.swfUrl || "").trim() ||
                canonicalSwfUrl;
            const desiredEffectiveSwfUrl =
                (desiredSwfUrl ?? "").trim() || canonicalSwfUrl;
            const currentEffectiveBaseUrl = (
                this.#baseUrl ||
                this.#config?.baseUrl ||
                ""
            ).trim();
            const desiredEffectiveBaseUrl = (desiredBaseUrl ?? "").trim();
            const rawDesiredCap =
                header.max_timeout_checks ??
                recipeHeader?.max_timeout_checks ??
                null;
            const desiredMaxTimeoutChecks =
                normalizeMaxTimeoutChecks(rawDesiredCap);
            const t0ConfigMismatch =
                !this.#config ||
                this.#config.seed !== saveSeed ||
                this.#config.startEpochMs !== header.start_epoch_ms ||
                Math.abs(currentEffectiveFps - header.fixed_fps) > 1e-9 ||
                (this.#config.timezoneOffsetSecs ?? 0) !== desiredTz ||
                (this.#config.maxTimeoutChecks ?? undefined) !==
                    desiredMaxTimeoutChecks ||
                !parametersEqual(this.#parameters, desiredParams) ||
                currentEffectiveSwfUrl !== desiredEffectiveSwfUrl ||
                currentEffectiveBaseUrl !== desiredEffectiveBaseUrl ||
                !solsEqual(this.#initialSols, desiredInitialSols);

            const currentBuildId = this.#wasmBuildId;
            const canFastRestore =
                header.wasm_build_id === currentBuildId &&
                header.has_page_delta &&
                pageDeltaGz !== null &&
                this.#baselineT0 !== null;

            // Capture an atomic rollback snapshot of the current live VM, host logs, and replay
            // state BEFORE any mutation so any reboot/integrity/rebuild failure restores cleanly.
            const liveRollback = this.#captureLiveRollbackSnapshot(binding);
            try {
            let rebootedDuringRestore = false;
            const restorePriorLiveVm = (): Promise<void> =>
                liveRollback.restore(rebootedDuringRestore);

            if (canFastRestore && this.#baselineT0 && pageDeltaGz) {
                const deltaRaw = await gzipDecompress(
                    pageDeltaGz,
                    undefined,
                    this.#allocDeltaRawScratch,
                );
                this.#assertNotDestroyed();
                if (deltaRaw.byteLength < 8) {
                    throw new Error("Corrupt save state page delta payload");
                }
                const targetLen = new DataView(
                    deltaRaw.buffer,
                    deltaRaw.byteOffset,
                    4,
                ).getUint32(0, true);

                const alignedTargetLen = Math.max(
                    this.#baselineT0.byteLength,
                    alignWasmMemoryBytes(targetLen),
                );
                try {
                    // Rebuild baseline T0 if either:
                    // (a) the save state was captured with a different seed / epoch / fps / initial_sols
                    //     than the currently booted T0, or
                    // (b) shrinking-memory guard: current WASM memory grew past the minimum
                    //     64 KB-aligned WASM memory size required for `targetLen`.
                    if (
                        (t0ConfigMismatch ||
                            this.#memoryGrewDuringSyncPreview ||
                            binding.memory.buffer.byteLength >
                                alignedTargetLen) &&
                        this.#config
                    ) {
                        const syncedConfig: DeterminismConfig = {
                            ...this.#config,
                            seed: saveSeed,
                            startEpochMs: header.start_epoch_ms,
                            fixedFps: header.fixed_fps,
                            timezoneOffsetSecs: desiredTz,
                            parameters: desiredParams,
                        };
                        if (recipeHeader?.metadata_json) {
                            try {
                                syncedConfig.replayMetadata = JSON.parse(
                                    recipeHeader.metadata_json,
                                ) as Record<string, unknown>;
                            } catch {
                                // Preserve existing metadata if non-JSON
                            }
                        } else if (recipeHeader) {
                            delete syncedConfig.replayMetadata;
                        }
                        if (desiredSwfUrl && desiredSwfUrl.trim().length > 0) {
                            syncedConfig.swfUrl = desiredSwfUrl;
                        } else {
                            delete syncedConfig.swfUrl;
                        }
                        if (desiredBaseUrl && desiredBaseUrl.trim().length > 0) {
                            syncedConfig.baseUrl = desiredBaseUrl;
                        } else {
                            delete syncedConfig.baseUrl;
                        }
                        if (desiredMaxTimeoutChecks !== undefined) {
                            syncedConfig.maxTimeoutChecks =
                                desiredMaxTimeoutChecks;
                        } else {
                            delete syncedConfig.maxTimeoutChecks;
                        }
                        this.#swfUrl = "";
                        this.#baseUrl = "";
                        this.#config = syncedConfig;
                        this.#parameters = desiredParams;
                        this.#initialSols = desiredInitialSols;
                        rebootedDuringRestore = true;
                        await this.#bootFreshVm(
                            this.#config,
                            this.#initialSols,
                            true,
                        );
                        this.#captureMemoryBaseline();
                        if (t0ConfigMismatch) {
                            this.#bridgeResourcesT0 = null;
                        }
                        ({ vm, binding } = this.#requireReady());
                    }

                    // Detect T0 layout shifts on unmodified pages (blind spot of dirty-page hashing).
                    if (
                        header.baseline_t0_hash &&
                        this.#baselineT0HashHex &&
                        header.baseline_t0_hash !== this.#baselineT0HashHex
                    ) {
                        if (recipeHeader) {
                            rebootedDuringRestore = true;
                            await this.#rebuildToFrame(
                                recipeHeader,
                                header.frame_index,
                            );
                            this.#clearReplayState();
                            return {
                                mode: "cross-version-recipe",
                                frameIndex:
                                    this.#vm?.frame_index() ??
                                    header.frame_index,
                                dirtyPagesRestored: 0,
                            };
                        }
                        throw new Error(
                            `Save state baseline T0 hash mismatch: expected ${header.baseline_t0_hash}, got ${this.#baselineT0HashHex}`,
                        );
                    }

                    const { dirtyPages } = applyPageDeltaToWasmMemory(
                        this.#baselineT0!,
                        deltaRaw,
                        binding.memory,
                    );

                    // Integrity check: verify restored WASM memory hash matches the save-state header.
                    // If T0 still diverged, fall back transparently to Layer 1 recipe.
                    const restoredHash = this.getStateHash();
                    if (
                        header.state_hash &&
                        header.state_hash !== "0000000000000000" &&
                        restoredHash !== header.state_hash
                    ) {
                        if (recipeHeader) {
                            rebootedDuringRestore = true;
                            await this.#rebuildToFrame(
                                recipeHeader,
                                header.frame_index,
                            );
                            this.#clearReplayState();
                            return {
                                mode: "cross-version-recipe",
                                frameIndex:
                                    this.#vm?.frame_index() ??
                                    header.frame_index,
                                dirtyPagesRestored: 0,
                            };
                        }
                        throw new Error(
                            `Save state integrity mismatch after fast-delta restore: expected ${header.state_hash}, got ${restoredHash}`,
                        );
                    }

                    // Hydrate host Canvas2D resource caches and present the restored frame,
                    // then re-apply the exact page delta (recovering even if `render_current_frame()`
                    // triggered `memory.grow()`) so WASM linear memory remains bit-for-bit identical
                    // to the saved snapshot.
                    await this.#hydrateAndReapplyDelta(deltaRaw, {
                        drawCanvas: true,
                        playAudio: false,
                    });
                    ({ vm, binding } = this.#requireReady());
                    this.#lastPresentedFrame = vm.frame_index();

                    if (recipeHeader) {
                        this.#restoreHostEventLog(
                            recipeHeader,
                            vm.frame_index(),
                        );
                        this.#historyStartFrame = 0;
                    } else {
                        this.#recordedInputsByFrame.clear();
                        this.#historyStartFrame = vm.frame_index();
                    }
                    this.#clearReplayState();
                    this.#recordedCheckpoints = [];
                    this.#clearRollbackRing();
                    return {
                        mode: "fast-delta",
                        frameIndex: vm.frame_index(),
                        dirtyPagesRestored: dirtyPages,
                    };
                } catch (err) {
                    try {
                        await restorePriorLiveVm();
                    } catch {
                        // Preserve the original restore failure if rollback itself cannot reboot
                    }
                    throw err;
                }
            }

            // Cross-version survival path: rebuild from Layer 1 canonical recipe!
            if (!header.has_canonical_recipe || !canonicalRecipe) {
                throw new Error(
                    `Save state wasm_build_id (${header.wasm_build_id}) differs from current (${currentBuildId}) and contains no Layer 1 canonical recipe`,
                );
            }
            const { header: replayHeader } =
                await parseReplayEnvelope(canonicalRecipe);
            this.#assertNotDestroyed();
            try {
                rebootedDuringRestore = true;
                await this.#rebuildToFrame(replayHeader, header.frame_index);
                this.#clearReplayState();
                return {
                    mode: "cross-version-recipe",
                    frameIndex: this.#vm?.frame_index() ?? header.frame_index,
                    dirtyPagesRestored: 0,
                };
            } catch (err) {
                try {
                    await restorePriorLiveVm();
                } catch {
                    // Preserve original error
                }
                throw err;
            }
            } finally {
                liveRollback.release();
            }
        });
    }

    /**
     * Fast xxHash64 hex digest over dirty 4 KB WASM linear-memory pages vs T0.
     * Ideal for lockstep/rollback desync checks.
     */
    getStateHash(): string {
        const { binding } = this.#requireReady();
        if (!this.#baselineT0) {
            return this.#vm ? this.getLogicalStateHash() : "0000000000000000";
        }
        const memView = new Uint8Array(binding.memory.buffer);
        return formatHex64(hashDirtyPages(this.#baselineT0, memView));
    }

    /**
     * Deterministic cross-build logical state hash (RNG + virtual clock + render/audio/sols).
     * Uses zero-allocation `logical_state_hash_u64()` when available so observing it never
     * mutates WASM linear memory or perturbs `getStateHash()`.
     */
    getLogicalStateHash(): string {
        const { vm } = this.#requireReady();
        if (typeof vm.logical_state_hash_u64 === "function") {
            return formatHex64(vm.logical_state_hash_u64());
        }
        return vm.logical_state_hash_hex();
    }

    get frameIndex(): number {
        return this.#vm?.frame_index() ?? 0;
    }

    getFrameIndex(): number {
        return this.frameIndex;
    }

    get effectiveFps(): number {
        return this.#vm?.effective_fps() ?? 60;
    }

    get stageWidth(): number {
        return this.#vm?.stage_width() ?? 550;
    }

    get stageHeight(): number {
        return this.#vm?.stage_height() ?? 400;
    }

    /**
     * Exports the host-recorded canonical input log, optional checkpoints, and metadata
     * as a compressed `RFRP` v1 blob in pure JS (allocates 0 bytes in WASM linear memory).
     */
    #customSwfUrlForEnvelope(): string | undefined {
        const effective = (this.#swfUrl || this.#config?.swfUrl || "").trim();
        if (!effective || !this.#swfSha256Hex) {
            return undefined;
        }
        const canonical = `https://ruffle.det/${this.#swfSha256Hex}/movie.swf`;
        return effective !== canonical ? effective : undefined;
    }

    #customBaseUrlForEnvelope(): string | undefined {
        const effective = (this.#baseUrl || this.#config?.baseUrl || "").trim();
        return effective.length > 0 ? effective : undefined;
    }

    async exportReplay(options?: ExportReplayOptions): Promise<Uint8Array> {
        const compression = options?.compression ?? "gzip";
        return this.#runExclusive(async () => {
        const { vm } = this.#requireReady();
        if (!this.#config) {
            throw new Error("Deterministic mode not configured.");
        }
        if (this.#historyStartFrame > 0) {
            throw new Error(
                `Cannot export a canonical replay after loading a delta-only save state at frame ${this.#historyStartFrame}; input history for frames 0..${this.#historyStartFrame - 1} is unavailable.`,
            );
        }
        const frameIndex = vm.frame_index();
        const effectiveFps = vm.effective_fps();
        const validCps = this.#recordedCheckpoints.filter(
            (cp) => cp.frameIndex <= frameIndex,
        );
        const packedInputs =
            compression === "none"
                ? validCps.map((cp) => ({
                      frameIndex: cp.frameIndex,
                      stateHash: cp.stateHash,
                      pageDeltaRawUncompressed: cp.deltaRaw,
                  }))
                : await Promise.all(
                      validCps.map(async (cp) => ({
                          frameIndex: cp.frameIndex,
                          stateHash: cp.stateHash,
                          pageDeltaGz: await gzipCompress(cp.deltaRaw),
                      })),
                  );
        this.#assertNotDestroyed();
        return encodeReplayEnvelope({
            wasmBuildId: this.#wasmBuildId,
            ruffleCommit: this.#config.ruffleCommit ?? "unknown",
            swfSha256Hex: this.#swfSha256Hex,
            seed: this.#config.seed,
            startEpochMs: this.#config.startEpochMs,
            fixedFps: effectiveFps,
            totalFrames: frameIndex,
            initialSols: this.#initialSols,
            checkpoints: packedInputs,
            events: this.#collectHostEvents(frameIndex),
            assetManifestSha256Hex: this.#assetManifestSha256Hex,
            metadataJson: this.#serializeMetadataJson(),
            timezoneOffsetSecs: this.#config.timezoneOffsetSecs,
            parameters: this.#parameters,
            swfUrl: this.#customSwfUrlForEnvelope(),
            baseUrl: this.#customBaseUrlForEnvelope(),
            maxTimeoutChecks: this.#config.maxTimeoutChecks,
            compression,
        });
        });
    }

    /**
     * Loads a compressed `RFRP` v1 replay blob and reboots the VM to frame 0
     * with the replay's exact seed, startEpochMs, fixedFps, and initial `.sol`s.
     */
    async loadReplay(blob: Uint8Array): Promise<ReplayHeader> {
        return this.#runExclusive(async () => {
            const { binding } = this.#requireReady();
            const { header, checkpointDeltasGz } =
                await parseReplayEnvelope(blob);
            this.#assertNotDestroyed();
            // Read cached `#swfSha256Hex` (zero WASM allocation) so rejected replays
            // never mutate WASM linear memory or perturb `getStateHash()`.
            const currentSha = this.#swfSha256Hex;
            if (header.swf_sha256 !== currentSha) {
                throw new Error(
                    `Replay SWF SHA-256 mismatch: expected ${currentSha}, got ${header.swf_sha256}`,
                );
            }
            const replayManifest = header.asset_manifest_sha256 ?? "";
            if (replayManifest !== this.#assetManifestSha256Hex) {
                throw new Error(
                    `Replay virtual asset manifest mismatch: expected ${this.#assetManifestSha256Hex || "<none>"}, got ${replayManifest || "<none>"}`,
                );
            }
            const eventsMap = this.#buildEventMapFromHeader(header);
            const liveRollback = this.#captureLiveRollbackSnapshot(binding);
            try {
                await this.#rebuildToFrame(header, 0);
            } catch (err) {
                try {
                    await liveRollback.restore(true);
                } catch {
                    // Preserve the original rebuild failure if rollback also fails
                }
                throw err;
            } finally {
                liveRollback.release();
            }
            this.#loadedReplay = header;
            this.#loadedReplayCheckpointDeltas = checkpointDeltasGz;
            this.#replayEventsMap = eventsMap;
            this.#replayPlaying = false;
            this.#replayTakenOver = false;
            this.#replaySpeed = 1;
            this.#lastSeekUsedCheckpoint = false;
            return header;
        });
    }

    /**
     * Captures a complete rollback snapshot of the live VM, host logs, Canvas2D caches,
     * and replay metadata so multi-step async transitions (`loadStateDelta`, `loadReplay`)
     * remain atomic if a reboot or integrity check throws mid-flight.
     */
    #allocDeltaRawScratch = (byteLength: number): Uint8Array => {
        if (
            !this.#deltaRawScratch ||
            this.#deltaRawScratch.byteLength < byteLength
        ) {
            this.#deltaRawScratch = new Uint8Array(byteLength);
        }
        return this.#deltaRawScratch.subarray(0, byteLength);
    };

    #acquireAtomicSnap(memBuf: ArrayBuffer): {
        data: Uint8Array;
        release: () => void;
    } {
        const len = memBuf.byteLength;
        const src = new Uint8Array(memBuf);
        if (!this.#atomicSnapBusy) {
            this.#atomicSnapBusy = true;
            if (
                !this.#atomicSnapScratch ||
                this.#atomicSnapScratch.byteLength < len
            ) {
                this.#atomicSnapScratch = new Uint8Array(len);
            }
            const view = this.#atomicSnapScratch.subarray(0, len);
            view.set(src, 0);
            let released = false;
            return {
                data: view,
                release: () => {
                    if (!released) {
                        released = true;
                        this.#atomicSnapBusy = false;
                    }
                },
            };
        }
        const copy = new Uint8Array(len);
        copy.set(src, 0);
        return { data: copy, release: () => {} };
    }

    #captureLiveRollbackSnapshot(binding: DetVmWasmBinding): {
        restore: (forceReboot: boolean) => Promise<void>;
        release: () => void;
    } {
        const prevConfig = this.#config ? { ...this.#config } : null;
        const prevSwfUrl = this.#swfUrl;
        const prevBaseUrl = this.#baseUrl;
        const prevHistoryStartFrame = this.#historyStartFrame;
        const prevParameters = this.#parameters.map(
            ([k, v]): [string, string] => [k, v],
        );
        const prevMetadata = this.#movieMetadata;
        const prevInitialSols = this.#initialSols.map(
            ([k, v]): [string, number[]] => [k, [...v]],
        );
        const prevBaselineT0 = this.#baselineT0;
        const prevBaselineT0Hash = this.#baselineT0Hash;
        const prevBaselineT0HashHex = this.#baselineT0HashHex;
        const prevBridgeResourcesT0 = this.#bridgeResourcesT0;
        const prevLastPresentedFrame = this.#lastPresentedFrame;
        const prevMemLen = binding.memory.buffer.byteLength;
        const prevMemSnap = prevBaselineT0
            ? this.#acquireAtomicSnap(binding.memory.buffer)
            : null;
        const prevMemSnapshot = prevMemSnap?.data ?? null;
        const prevBridgeResources = this.#bridge.snapshotResources();
        const prevRecordedInputs = new Map<number, ReplayInputEvent[]>();
        for (const [f, evs] of this.#recordedInputsByFrame.entries()) {
            prevRecordedInputs.set(f, [...evs]);
        }
        const prevRecordedCheckpoints = [...this.#recordedCheckpoints];
        const prevRollbackRing = this.#rollbackRing.map((s) => ({ ...s }));
        const prevRollbackHeadMem = this.#rollbackHeadMem;
        if (prevRollbackHeadMem) {
            this.#rollbackHeadMemShared = true;
        }
        let restored = false;
        const prevReplayState = {
            loadedReplay: this.#loadedReplay,
            checkpointDeltas: [...this.#loadedReplayCheckpointDeltas],
            replayEventsMap: new Map(this.#replayEventsMap),
            replayPlaying: this.#replayPlaying,
            replayTakenOver: this.#replayTakenOver,
            replaySpeed: this.#replaySpeed,
            lastSeekUsedCheckpoint: this.#lastSeekUsedCheckpoint,
        };

        return {
            release: (): void => {
                prevMemSnap?.release();
                if (!this.#destroyed) {
                    this.#bridge.releaseResourceSnapshot(prevBridgeResources);
                    if (!restored) {
                        const retained = new Set<unknown>();
                        if (this.#bridgeResourcesT0) {
                            retained.add(this.#bridgeResourcesT0);
                        }
                        for (const slot of this.#rollbackRing) {
                            if (slot.bridgeResources) {
                                retained.add(slot.bridgeResources);
                            }
                        }
                        for (const slot of prevRollbackRing) {
                            if (
                                slot.bridgeResources &&
                                !retained.has(slot.bridgeResources)
                            ) {
                                this.#bridge.releaseResourceSnapshot(
                                    slot.bridgeResources,
                                );
                            }
                        }
                        if (
                            prevBridgeResourcesT0 &&
                            !retained.has(prevBridgeResourcesT0)
                        ) {
                            this.#bridge.releaseResourceSnapshot(
                                prevBridgeResourcesT0,
                            );
                        }
                    }
                }
                if (
                    !restored &&
                    !this.#destroyed &&
                    prevRollbackHeadMem &&
                    prevRollbackHeadMem !== this.#rollbackHeadMem
                ) {
                    this.#rollbackHeadAltMem = prevRollbackHeadMem;
                }
                if (this.#rollbackHeadMem === prevRollbackHeadMem) {
                    this.#rollbackHeadMemShared = false;
                }
            },
            restore: async (forceReboot: boolean): Promise<void> => {
                if (this.#destroyed || !prevBaselineT0 || !prevMemSnapshot) {
                    return;
                }
                restored = true;
                const prevRetained = new Set<unknown>();
                if (prevBridgeResourcesT0) {
                    prevRetained.add(prevBridgeResourcesT0);
                }
                for (const slot of prevRollbackRing) {
                    if (slot.bridgeResources) {
                        prevRetained.add(slot.bridgeResources);
                    }
                }
                for (const slot of this.#rollbackRing) {
                    if (
                        slot.bridgeResources &&
                        !prevRetained.has(slot.bridgeResources)
                    ) {
                        this.#bridge.releaseResourceSnapshot(
                            slot.bridgeResources,
                        );
                    }
                }
                if (
                    this.#bridgeResourcesT0 &&
                    !prevRetained.has(this.#bridgeResourcesT0)
                ) {
                    this.#bridge.releaseResourceSnapshot(
                        this.#bridgeResourcesT0,
                    );
                }
                this.#config = prevConfig;
                this.#swfUrl = prevSwfUrl;
                this.#baseUrl = prevBaseUrl;
                this.#historyStartFrame = prevHistoryStartFrame;
                this.#parameters = prevParameters;
                this.#movieMetadata = prevMetadata;
                this.#initialSols = prevInitialSols;
                this.#recordedInputsByFrame = prevRecordedInputs;
                this.#recordedCheckpoints = prevRecordedCheckpoints;
                this.#rollbackRing = prevRollbackRing;
                this.#rollbackHeadMem = prevRollbackHeadMem;
                if (this.#rollbackHeadAltMem === prevRollbackHeadMem) {
                    this.#rollbackHeadAltMem = null;
                }
                this.#rollbackHeadMemShared = false;
                this.#loadedReplay = prevReplayState.loadedReplay;
                this.#loadedReplayCheckpointDeltas =
                    prevReplayState.checkpointDeltas;
                this.#replayEventsMap = prevReplayState.replayEventsMap;
                this.#replayPlaying = prevReplayState.replayPlaying;
                this.#replayTakenOver = prevReplayState.replayTakenOver;
                this.#replaySpeed = prevReplayState.replaySpeed;
                this.#lastSeekUsedCheckpoint =
                    prevReplayState.lastSeekUsedCheckpoint;
                this.#bridgeResourcesT0 = prevBridgeResourcesT0;

                const needsReboot =
                    !this.#vm ||
                    !this.#binding ||
                    forceReboot ||
                    this.#binding.memory.buffer.byteLength > prevMemLen;
                if (needsReboot) {
                    if (!this.#config) {
                        return;
                    }
                    await this.#bootFreshVm(
                        this.#config,
                        this.#initialSols,
                        true,
                    );
                }
                const active = this.#requireReady();
                this.#baselineT0 = prevBaselineT0;
                this.#baselineT0Hash = prevBaselineT0Hash;
                this.#baselineT0HashHex = prevBaselineT0HashHex;
                this.#writeSnapshotToWasmMemory(
                    prevMemSnapshot,
                    active.binding.memory,
                );
                if (this.#bridge.restoreResources(prevBridgeResources)) {
                    this.#bridge.rePresentLastPacket();
                } else {
                    this.rehydrateResources(true);
                }
                this.#lastPresentedFrame = prevLastPresentedFrame;
            },
        };
    }

    #clearReplayState(): void {
        this.#loadedReplay = null;
        this.#loadedReplayCheckpointDeltas = [];
        this.#replayEventsMap.clear();
        this.#replayPlaying = false;
        this.#replayTakenOver = false;
        this.#replaySpeed = 1;
        this.#lastSeekUsedCheckpoint = false;
    }

    /**
     * Hydrates the host Canvas2D resource caches from the restored VM and then re-applies
     * `deltaRaw` so WASM linear memory remains bit-for-bit identical to the snapshot
     * (even if `render_current_frame()` triggered `memory.grow()`).
     */
    async #hydrateAndReapplyDelta(
        deltaRaw: Uint8Array,
        options?: {
            drawCanvas?: boolean | undefined;
            playAudio?: boolean | undefined;
        },
    ): Promise<void> {
        const active = this.#requireReady();
        const preHydrateLen = active.binding.memory.buffer.byteLength;
        active.vm.post_restore_sync();
        this.#bridge.clearResources();
        const pkt = active.vm.render_current_frame();
        if (pkt.byteLength > 0) {
            this.#bridge.presentPacket(pkt, options);
        }
        if (active.binding.memory.buffer.byteLength === preHydrateLen) {
            applyPageDeltaToWasmMemory(
                this.#baselineT0!,
                deltaRaw,
                active.binding.memory,
            );
        } else if (this.#config) {
            // `render_current_frame()` triggered `memory.grow()`; reboot a fresh instance
            // at T0 and re-patch `deltaRaw` WITHOUT clearing the already-hydrated bridge
            // or overwriting `#bridgeResourcesT0`.
            await this.#bootFreshVm(this.#config, this.#initialSols, true);
            this.#captureMemoryBaseline();
            const refreshed = this.#requireReady();
            applyPageDeltaToWasmMemory(
                this.#baselineT0!,
                deltaRaw,
                refreshed.binding.memory,
            );
        }
    }

    play(): void {
        if (this.#loadedReplay && !this.#replayTakenOver) {
            this.playReplay();
            return;
        }
        this.startLiveLoop();
    }

    pause(): void {
        this.stopLiveLoop();
        this.pauseReplay();
    }

    get isPlaying(): boolean {
        if (this.#rafId === null) {
            return false;
        }
        if (this.#loadedReplay && !this.#replayTakenOver) {
            return this.#replayPlaying;
        }
        return true;
    }

    get volume(): number {
        return this.#bridge.getVolume();
    }

    set volume(value: number) {
        this.#bridge.setVolume(value);
    }

    playReplay(): void {
        if (!this.#loadedReplay || this.#replayTakenOver) {
            return;
        }
        this.#replayPlaying = true;
        this.startLiveLoop();
    }

    pauseReplay(): void {
        this.#replayPlaying = false;
        this.#bridge.resetAudio();
    }

    setReplaySpeed(speed: number): void {
        if (!Number.isFinite(speed) || speed <= 0) {
            throw new Error(`Invalid replay speed: ${speed}`);
        }
        this.#replaySpeed = Math.max(0.1, Math.min(16, speed));
    }

    /**
     * Seeks the loaded replay to an arbitrary `targetFrame`:
     * - If the replay has a compatible (`wasm_build_id` match) checkpoint `<= targetFrame`,
     *   restores that 4 KB page-delta checkpoint in <5 ms, validates `cp.state_hash`,
     *   hydrates Canvas2D while preserving exact RAM parity, and headless fast-forwards only
     *   the remaining frames!
     * - Otherwise (or if a checkpoint is corrupt / hash-mismatched / cross-version),
     *   transparently rebuilds from frame 0.
     */
    async seekReplay(targetFrame: number): Promise<void> {
        return this.#runExclusive(async () => {
            if (!this.#loadedReplay) {
                throw new Error("No replay loaded");
            }
            const clamped = Math.max(
                0,
                Math.min(
                    Math.floor(targetFrame),
                    this.#loadedReplay.total_frames,
                ),
            );

            const curActiveFrame =
                !this.#replayTakenOver && this.#vm ? this.#vm.frame_index() : -1;
            if (
                curActiveFrame === clamped &&
                this.#lastPresentedFrame === clamped
            ) {
                this.#pendingLiveInputs = [];
                this.#bridge.clearHeldInputs();
                return;
            }
            this.#bridge.resetAudio();

            const checkpoints = this.#loadedReplay.checkpoints ?? [];
            const canUseCheckpoints =
                this.#loadedReplay.wasm_build_id === this.#wasmBuildId &&
                checkpoints.length > 0 &&
                this.#loadedReplayCheckpointDeltas.length ===
                    checkpoints.length &&
                this.#baselineT0 !== null;
            const candidates: Array<{ idx: number; frame: number }> = [];
            if (canUseCheckpoints) {
                for (let i = 0; i < checkpoints.length; i++) {
                    const cp = checkpoints[i]!;
                    if (cp.frame_index <= clamped) {
                        candidates.push({ idx: i, frame: cp.frame_index });
                    }
                }
                candidates.sort((a, b) => b.frame - a.frame);
            }

            // Fast forward scrubbing: if we're already in active replay mode at an earlier frame
            // and no verified checkpoint sits strictly closer to `clamped`, advance in-place!
            const hasBetterForwardCp =
                candidates.length > 0 && candidates[0]!.frame > curActiveFrame;
            if (
                curActiveFrame > 0 &&
                curActiveFrame < clamped &&
                !hasBetterForwardCp
            ) {
                this.#clearRollbackRing();
                await this.#stepReplayRangeAsync(
                    curActiveFrame,
                    clamped,
                    this.#replayEventsMap,
                    true,
                    false,
                    true,
                    false,
                    false,
                );
                this.#replayTakenOver = false;
                this.#pendingLiveInputs = [];
                this.#bridge.clearHeldInputs();
                this.#lastSeekUsedCheckpoint = false;
                return;
            }

            if (canUseCheckpoints && candidates.length > 0) {

                let vmMaybePoisoned = false;
                for (const cand of candidates) {
                    const cp = checkpoints[cand.idx]!;
                    const bestFrame = cand.frame;
                    try {
                        const deltaGz =
                            this.#loadedReplayCheckpointDeltas[cand.idx]!;
                        const deltaRaw = await gzipDecompress(
                            deltaGz,
                            undefined,
                            this.#allocDeltaRawScratch,
                        );
                        this.#assertNotDestroyed();
                        if (deltaRaw.byteLength < 8) {
                            throw new Error(
                                "Corrupt replay checkpoint page delta payload",
                            );
                        }
                        const targetLen = new DataView(
                            deltaRaw.buffer,
                            deltaRaw.byteOffset,
                            4,
                        ).getUint32(0, true);

                        const alignedTargetLen = Math.max(
                            this.#baselineT0!.byteLength,
                            alignWasmMemoryBytes(targetLen),
                        );
                        let active = this.#requireReady();
                        if (
                            (vmMaybePoisoned ||
                                this.#memoryGrewDuringSyncPreview ||
                                active.binding.memory.buffer.byteLength >
                                    alignedTargetLen) &&
                            this.#config
                        ) {
                            await this.#bootFreshVm(
                                this.#config,
                                this.#initialSols,
                                true,
                            );
                            this.#captureMemoryBaseline();
                            vmMaybePoisoned = false;
                            active = this.#requireReady();
                        }

                        applyPageDeltaToWasmMemory(
                            this.#baselineT0!,
                            deltaRaw,
                            active.binding.memory,
                        );

                        // Verify pure-JS dirty-page hash BEFORE entering WASM so corrupt RAM
                        // never traps Rust or poisons wasm-bindgen RefCell borrow flags.
                        const restoredHash = this.getStateHash();
                        if (
                            cp.state_hash &&
                            cp.state_hash !== "0000000000000000" &&
                            restoredHash !== cp.state_hash
                        ) {
                            throw new Error(
                                `Replay checkpoint hash mismatch at frame ${bestFrame}: expected ${cp.state_hash}, got ${restoredHash}`,
                            );
                        }

                        vmMaybePoisoned = true;
                        const restoredFrame = active.vm.frame_index();
                        if (restoredFrame !== bestFrame) {
                            throw new Error(
                                `Replay checkpoint frame index mismatch: expected ${bestFrame}, got ${restoredFrame}`,
                            );
                        }

                        // Hydrate host Canvas2D resource caches and re-apply `deltaRaw` so WASM RAM
                        // stays bit-for-bit identical to the checkpoint snapshot. Only draw to the
                        // visible canvas when `bestFrame === clamped` to avoid flashing the checkpoint
                        // frame before fast-forwarding `bestFrame..clamped`.
                        await this.#hydrateAndReapplyDelta(deltaRaw, {
                            drawCanvas: bestFrame === clamped,
                            playAudio: false,
                        });
                        if (bestFrame === clamped) {
                            this.#lastPresentedFrame = clamped;
                        }
                        this.#clearRollbackRing();
                        this.#recordedCheckpoints =
                            this.#recordedCheckpoints.filter(
                                (c) => c.frameIndex <= bestFrame,
                            );
                        this.#restoreHostEventLog(
                            this.#loadedReplay,
                            bestFrame,
                        );

                        await this.#stepReplayRangeAsync(
                            bestFrame,
                            clamped,
                            this.#replayEventsMap,
                            true,
                            false,
                            true,
                            false,
                            false,
                        );
                        this.#replayTakenOver = false;
                        this.#pendingLiveInputs = [];
                        this.#bridge.clearHeldInputs();
                        this.#lastSeekUsedCheckpoint = true;
                        return;
                    } catch (err) {
                        if (this.#destroyed) {
                            throw err;
                        }
                        // Corrupt/truncated or hash-mismatched checkpoint -> try next earlier checkpoint!
                    }
                }
            }

            this.#lastSeekUsedCheckpoint = false;
            await this.#rebuildToFrame(this.#loadedReplay, clamped);
            this.#replayTakenOver = false;
            this.#pendingLiveInputs = [];
            this.#bridge.clearHeldInputs();
        });
    }

    /**
     * Stops replay input injection at the current frame and hands live control
     * seamlessly to the user ("Play from here").
     */
    takeOverReplay(): void {
        this.#replayPlaying = false;
        this.#replayTakenOver = true;
        this.#bridge.clearHeldInputs();
        this.#pendingLiveInputs = [];
    }

    /**
     * Sets the live playback speed multiplier for `startLiveLoop()` (clamped to `[0.1, 16]`).
     * Throws `RangeError` for non-finite or `<= 0` values.
     * Audio output is automatically muted when `speed !== 1` to avoid pitch/buffer artifacts.
     */
    setPlaybackSpeed(speed: number): void {
        if (!Number.isFinite(speed) || speed <= 0) {
            throw new RangeError(`Invalid playback speed: ${speed}`);
        }
        this.#playbackSpeed = Math.max(0.1, Math.min(16, speed));
    }

    getPlaybackSpeed(): number {
        return this.#playbackSpeed;
    }

    /**
     * Returns the last presented `RFD2` frame render and audio digests with zero WASM calls
     * or allocations (or `null` if no frame has been presented yet).
     */
    getLastFrameDigests(): FrameDigests | null {
        return this.#bridge.getLastFrameDigests();
    }

    getReplayState(): ReplayPlaybackState {
        return {
            loaded: this.#loadedReplay !== null,
            playing: this.#replayPlaying,
            speed: this.#replaySpeed,
            currentFrame: this.frameIndex,
            totalFrames: this.#loadedReplay?.total_frames ?? 0,
            takenOver: this.#replayTakenOver,
            lastSeekUsedCheckpoint: this.#lastSeekUsedCheckpoint,
        };
    }

    /**
     * Enables the in-memory rollback ring buffer storing up to `capacityFrames`
     * recent 4 KB page-delta snapshots in JS heap (outside WASM RAM), captured every
     * `snapshotInterval` frames (default `1`).
     */
    enableRollbackBuffer(
        capacityFrames: number = 20,
        snapshotInterval?: number,
    ): void {
        this.#rollbackCapacity = Math.max(0, Math.floor(capacityFrames));
        if (snapshotInterval !== undefined) {
            this.#rollbackSnapshotInterval = Math.max(
                1,
                Math.floor(snapshotInterval),
            );
        }
        if (this.#rollbackCapacity === 0) {
            this.#clearRollbackRing();
            this.#rollbackHeadAltMem = null;
        } else if (this.#rollbackRing.length > this.#rollbackCapacity) {
            const dropCount =
                this.#rollbackRing.length - this.#rollbackCapacity;
            if (!this.#rollbackHeadMemShared) {
                for (let i = 0; i < dropCount; i++) {
                    this.#bridge.releaseResourceSnapshot(
                        this.#rollbackRing[i]?.bridgeResources,
                    );
                }
            }
            this.#rollbackRing = this.#rollbackRing.slice(dropCount);
            if (this.#rollbackRing.length > 0) {
                this.#rollbackRing[0]!.reversePatch = null;
            } else {
                this.#rollbackHeadMem = null;
                this.#rollbackHeadMemShared = false;
            }
        }
    }

    /**
     * Rolls back to `targetFrame`, applies `correctedInputs` for `[targetFrame..currentFrame)`,
     * and re-simulates with `render: false` (rendering only the final corrected frame).
     */
    async rollbackAndResimulate(
        targetFrame: number,
        correctedInputs:
            | Map<number, ReplayInputEvent[]>
            | Record<number, ReplayInputEvent[]>,
        options?: RollbackOptions,
    ): Promise<void> {
        return this.#runExclusive(async () => {
            let { vm, binding } = this.#requireReady();
            const currentFrame = vm.frame_index();
            const normalizedTarget = Math.floor(targetFrame);
            if (
                !Number.isFinite(normalizedTarget) ||
                normalizedTarget < 0 ||
                normalizedTarget > currentFrame
            ) {
                throw new Error(
                    `Invalid rollback targetFrame=${targetFrame} (currentFrame=${currentFrame})`,
                );
            }
            if (!this.#baselineT0) {
                throw new Error("Baseline T0 required for rollbackAndResimulate");
            }
            // Nothing in `[targetFrame..currentFrame)` can change when target === currentFrame.
            if (normalizedTarget === currentFrame) {
                return;
            }

            const correctedMap = new Map<number, ReplayInputEvent[]>();
            if (correctedInputs instanceof Map) {
                for (const [f, evs] of correctedInputs.entries()) {
                    correctedMap.set(f, evs);
                }
            } else {
                for (const [k, evs] of Object.entries(correctedInputs)) {
                    correctedMap.set(Number(k), evs);
                }
            }

            if (normalizedTarget < this.#historyStartFrame) {
                throw new Error(
                    `Cannot roll back to frame ${normalizedTarget} before delta-only save state origin frame ${this.#historyStartFrame}.`,
                );
            }
            // Capture atomic live rollback snapshot before any mutation so a reboot
            // or restore error never leaves `#recordedInputsByFrame`, checkpoints,
            // rollback ring, or WASM RAM partially mutated.
            const liveRollback = this.#captureLiveRollbackSnapshot(binding);
            let rebootedDuringRollback = false;

            try {
                // Update recorded inputs for frames >= normalizedTarget
                for (let f = normalizedTarget; f < currentFrame; f++) {
                    const replacement = correctedMap.get(f);
                    if (replacement && replacement.length > 0) {
                        this.#recordedInputsByFrame.set(f, [...replacement]);
                    } else if (correctedMap.has(f)) {
                        this.#recordedInputsByFrame.delete(f);
                    }
                }

                // Prune checkpoints after normalizedTarget since timeline changed
                this.#recordedCheckpoints = this.#recordedCheckpoints.filter(
                    (cp) => cp.frameIndex <= normalizedTarget,
                );

                // Find exact or nearest earlier snapshot across both `#rollbackRing` and `#recordedCheckpoints`
                // (preferring `#rollbackRing` on tie since it already carries host Canvas2D resources).
                let slot: RollbackSlot | undefined;
                let slotIdx = -1;
                for (let i = this.#rollbackRing.length - 1; i >= 0; i--) {
                    const candidate = this.#rollbackRing[i];
                    if (candidate && candidate.frameIndex <= normalizedTarget) {
                        slot = candidate;
                        slotIdx = i;
                        break;
                    }
                }
                let bestCp: RecordedCheckpoint | undefined;
                for (let i = this.#recordedCheckpoints.length - 1; i >= 0; i--) {
                    const cp = this.#recordedCheckpoints[i];
                    if (
                        cp &&
                        cp.frameIndex <= normalizedTarget &&
                        (!bestCp || cp.frameIndex > bestCp.frameIndex)
                    ) {
                        bestCp = cp;
                    }
                }
                const useCheckpoint =
                    bestCp !== undefined &&
                    (slot === undefined || bestCp.frameIndex > slot.frameIndex);

                if (useCheckpoint && bestCp) {
                    const cpTargetLen = new DataView(
                        bestCp.deltaRaw.buffer,
                        bestCp.deltaRaw.byteOffset,
                        4,
                    ).getUint32(0, true);
                    const alignedCpTargetLen = Math.max(
                        this.#baselineT0.byteLength,
                        alignWasmMemoryBytes(cpTargetLen),
                    );
                    if (
                        (this.#memoryGrewDuringSyncPreview ||
                            binding.memory.buffer.byteLength >
                                alignedCpTargetLen) &&
                        this.#config
                    ) {
                        rebootedDuringRollback = true;
                        await this.#bootFreshVm(
                            this.#config,
                            this.#initialSols,
                            true,
                        );
                        this.#captureMemoryBaseline();
                        ({ vm, binding } = this.#requireReady());
                    }
                    applyPageDeltaToWasmMemory(
                        this.#baselineT0,
                        bestCp.deltaRaw,
                        binding.memory,
                    );
                    await this.#hydrateAndReapplyDelta(bestCp.deltaRaw, {
                        drawCanvas: false,
                        playAudio: false,
                    });
                    ({ vm, binding } = this.#requireReady());
                    this.#pruneRollbackRingBefore(bestCp.frameIndex);
                } else if (slot && slotIdx >= 0) {
                    const slotMem = this.#materializeRollbackSlotMemory(slotIdx, true);
                    const alignedSlotTargetLen = Math.max(
                        this.#baselineT0.byteLength,
                        alignWasmMemoryBytes(slot.targetLen),
                    );
                    if (
                        (this.#memoryGrewDuringSyncPreview ||
                            binding.memory.buffer.byteLength >
                                alignedSlotTargetLen) &&
                        this.#config
                    ) {
                        rebootedDuringRollback = true;
                        await this.#bootFreshVm(
                            this.#config,
                            this.#initialSols,
                            true,
                        );
                        this.#captureMemoryBaseline();
                        ({ vm, binding } = this.#requireReady());
                    }
                    this.#writeSnapshotToWasmMemory(slotMem, binding.memory);
                    // Restore the exact host Canvas2D resource map from this rollback slot
                    // without mutating WASM linear memory (preserving bit-for-bit `getStateHash()`
                    // lockstep parity while evicting any mispredicted shapes/BitmapData).
                    this.#bridge.resetAudio();
                    if (!this.#bridge.restoreResources(slot.bridgeResources)) {
                        this.rehydrateResources(false);
                    }
                    this.#pruneRollbackRingBefore(slot.frameIndex, slotIdx, slotMem);
                } else {
                    if (this.#historyStartFrame > 0) {
                        throw new Error(
                            `No rollback snapshot available at or before frame ${normalizedTarget} after delta-only save state at frame ${this.#historyStartFrame}.`,
                        );
                    }
                    if (
                        binding.memory.buffer.byteLength >
                            this.#baselineT0.byteLength &&
                        this.#config
                    ) {
                        rebootedDuringRollback = true;
                        await this.#bootFreshVm(
                            this.#config,
                            this.#initialSols,
                            true,
                        );
                        this.#captureMemoryBaseline();
                        ({ vm, binding } = this.#requireReady());
                    } else {
                        const mem = new Uint8Array(binding.memory.buffer);
                        const copyLen = Math.min(
                            this.#baselineT0.length,
                            mem.length,
                        );
                        mem.set(this.#baselineT0.subarray(0, copyLen), 0);
                        if (mem.length > copyLen) {
                            mem.fill(0, copyLen, mem.length);
                        }
                    }
                    this.#bridge.resetAudio();
                    if (
                        !this.#bridgeResourcesT0 ||
                        !this.#bridge.restoreResources(this.#bridgeResourcesT0)
                    ) {
                        this.rehydrateResources(false);
                    }
                    this.#clearRollbackRing();
                }

                // Headless resimulation back to currentFrame; render only the final frame unless
                // `options.renderIntermediate` is set for exact live `render: true` RAM cadence.
                // Suppress auto-checkpoint overwrites for frames `<= normalizedTarget` whose
                // existing checkpoints were already preserved above.
                const startFrame = vm.frame_index();
                const renderIntermediate = options?.renderIntermediate ?? false;
                this.#suppressAutoCheckpointUntilFrame = normalizedTarget;
                try {
                    if (!renderIntermediate) {
                        await this.#stepReplayRangeAsync(
                            startFrame,
                            currentFrame,
                            this.#recordedInputsByFrame,
                            true,
                            false,
                            true,
                        );
                    } else {
                        for (let f = startFrame; f < currentFrame; f++) {
                            const frameInputs =
                                this.#recordedInputsByFrame.get(f) ?? [];
                            this.#stepFrameInternal(
                                frameInputs,
                                {
                                    render: true,
                                    playAudio: false,
                                },
                                true,
                            );
                            if (
                                this.#isLazyAssetsEnabled() &&
                                this.#vm?.has_pending_asset_requests?.() &&
                                this.#getAssetResolver()
                            ) {
                                await this.#resolvePendingAssetsInternal(true);
                            }
                        }
                    }
                } finally {
                    this.#suppressAutoCheckpointUntilFrame = -1;
                }
            } catch (err) {
                try {
                    await liveRollback.restore(rebootedDuringRollback);
                } catch {
                    // Preserve the original rollback failure
                }
                throw err;
            } finally {
                liveRollback.release();
            }
        });
    }

    /**
     * Rewinds live gameplay backwards by `frames` frames using the rollback ring buffer
     * (or T0 baseline) and truncates future recorded inputs/checkpoints from the new frame.
     * Returns the new current frame index.
     */
    async rewindFrames(frames: number): Promise<number> {
        const delta = Math.max(0, Math.floor(frames));
        return this.#runExclusive(async () => {
            const { vm } = this.#requireReady();
            const target = Math.max(0, vm.frame_index() - delta);
            return await this.#seekLiveFrameUnlocked(target);
        });
    }

    /**
     * Seeks an active live session backwards to `targetFrame` (`0 <= targetFrame <= currentFrame`),
     * truncating future recorded inputs/checkpoints so gameplay resumes cleanly from `targetFrame`.
     * If a replay is currently loaded and not yet taken over, cleanly transitions to live takeover first.
     */
    async seekLiveFrame(targetFrame: number): Promise<number> {
        return this.#runExclusive(async () => {
            return await this.#seekLiveFrameUnlocked(targetFrame);
        });
    }

    async #seekLiveFrameUnlocked(targetFrame: number): Promise<number> {
            let { vm, binding } = this.#requireReady();
            const currentFrame = vm.frame_index();
            const clamped = Math.max(
                0,
                Math.min(Math.floor(targetFrame), currentFrame),
            );
            if (clamped === currentFrame) {
                return currentFrame;
            }
            if (!this.#baselineT0) {
                throw new Error("Baseline T0 required for seekLiveFrame");
            }
            if (clamped < this.#historyStartFrame) {
                throw new Error(
                    `Cannot seek live frame ${clamped} before delta-only save state origin frame ${this.#historyStartFrame}.`,
                );
            }

            const liveRollback = this.#captureLiveRollbackSnapshot(binding);
            let rebooted = false;

            try {
                // If rewinding during an active non-taken-over replay, transition to live
                // takeover first so `#loadedReplay` is never left desynchronized.
                if (this.#loadedReplay !== null && !this.#replayTakenOver) {
                    this.takeOverReplay();
                }
                // Truncate future inputs & checkpoints beyond `clamped`
                for (const frame of Array.from(
                    this.#recordedInputsByFrame.keys(),
                )) {
                    if (frame >= clamped) {
                        this.#recordedInputsByFrame.delete(frame);
                    }
                }
                this.#recordedCheckpoints = this.#recordedCheckpoints.filter(
                    (cp) => cp.frameIndex <= clamped,
                );
                this.#bridge.clearHeldInputs();
                this.#pendingLiveInputs = [];

                // Find exact or nearest earlier snapshot <= clamped across `#rollbackRing` and
                // `#recordedCheckpoints` (preferring `#rollbackRing` on tie).
                let slot: RollbackSlot | undefined;
                let slotIdx = -1;
                for (let i = this.#rollbackRing.length - 1; i >= 0; i--) {
                    const candidate = this.#rollbackRing[i];
                    if (candidate && candidate.frameIndex <= clamped) {
                        slot = candidate;
                        slotIdx = i;
                        break;
                    }
                }
                let bestCp: RecordedCheckpoint | undefined;
                for (let i = this.#recordedCheckpoints.length - 1; i >= 0; i--) {
                    const cp = this.#recordedCheckpoints[i];
                    if (
                        cp &&
                        cp.frameIndex <= clamped &&
                        (!bestCp || cp.frameIndex > bestCp.frameIndex)
                    ) {
                        bestCp = cp;
                    }
                }
                const useCheckpoint =
                    bestCp !== undefined &&
                    (slot === undefined || bestCp.frameIndex > slot.frameIndex);

                let materializedSlotMem: Uint8Array | null = null;
                if (useCheckpoint && bestCp) {
                    const cpTargetLen = new DataView(
                        bestCp.deltaRaw.buffer,
                        bestCp.deltaRaw.byteOffset,
                        4,
                    ).getUint32(0, true);
                    const alignedCpTargetLen = Math.max(
                        this.#baselineT0.byteLength,
                        alignWasmMemoryBytes(cpTargetLen),
                    );
                    if (
                        (this.#memoryGrewDuringSyncPreview ||
                            binding.memory.buffer.byteLength >
                                alignedCpTargetLen) &&
                        this.#config
                    ) {
                        rebooted = true;
                        await this.#bootFreshVm(
                            this.#config,
                            this.#initialSols,
                            true,
                        );
                        this.#captureMemoryBaseline();
                        ({ vm, binding } = this.#requireReady());
                    }
                    applyPageDeltaToWasmMemory(
                        this.#baselineT0,
                        bestCp.deltaRaw,
                        binding.memory,
                    );
                    await this.#hydrateAndReapplyDelta(bestCp.deltaRaw, {
                        drawCanvas: bestCp.frameIndex === clamped,
                        playAudio: false,
                    });
                    ({ vm, binding } = this.#requireReady());
                    if (bestCp.frameIndex === clamped) {
                        this.#lastPresentedFrame = clamped;
                    }
                    this.#pruneRollbackRingBefore(bestCp.frameIndex);
                } else if (slot && slotIdx >= 0) {
                    const slotMem = this.#materializeRollbackSlotMemory(slotIdx, true);
                    materializedSlotMem = slotMem;
                    const alignedSlotTargetLen = Math.max(
                        this.#baselineT0.byteLength,
                        alignWasmMemoryBytes(slot.targetLen),
                    );
                    if (
                        (this.#memoryGrewDuringSyncPreview ||
                            binding.memory.buffer.byteLength >
                                alignedSlotTargetLen) &&
                        this.#config
                    ) {
                        rebooted = true;
                        await this.#bootFreshVm(
                            this.#config,
                            this.#initialSols,
                            true,
                        );
                        this.#captureMemoryBaseline();
                        ({ vm, binding } = this.#requireReady());
                    }
                    this.#writeSnapshotToWasmMemory(slotMem, binding.memory);
                    this.#bridge.resetAudio();
                    if (!this.#bridge.restoreResources(slot.bridgeResources)) {
                        this.rehydrateResources(false);
                    }
                    // Always strictly prune `< slot.frameIndex`: if `slot.frameIndex === clamped`,
                    // the next `stepFrame()` will re-record a fresh slot at `clamped`, preventing
                    // duplicate slots in `#rollbackRing`.
                    this.#pruneRollbackRingBefore(slot.frameIndex, slotIdx, slotMem);
                } else {
                    if (this.#historyStartFrame > 0) {
                        throw new Error(
                            `No rollback snapshot available at or before frame ${clamped} after delta-only save state at frame ${this.#historyStartFrame}.`,
                        );
                    }
                    if (
                        binding.memory.buffer.byteLength >
                            this.#baselineT0.byteLength &&
                        this.#config
                    ) {
                        rebooted = true;
                        await this.#bootFreshVm(
                            this.#config,
                            this.#initialSols,
                            true,
                        );
                        this.#captureMemoryBaseline();
                        ({ vm, binding } = this.#requireReady());
                    } else {
                        const mem = new Uint8Array(binding.memory.buffer);
                        const copyLen = Math.min(
                            this.#baselineT0.length,
                            mem.length,
                        );
                        mem.set(this.#baselineT0.subarray(0, copyLen), 0);
                        if (mem.length > copyLen) {
                            mem.fill(0, copyLen, mem.length);
                        }
                    }
                    this.#bridge.resetAudio();
                    if (
                        !this.#bridgeResourcesT0 ||
                        !this.#bridge.restoreResources(this.#bridgeResourcesT0)
                    ) {
                        this.rehydrateResources(false);
                    }
                    this.#clearRollbackRing();
                }

                const startFrame = vm.frame_index();
                if (startFrame === clamped) {
                    if (clamped === 0) {
                        const preLen = binding.memory.buffer.byteLength;
                        const pkt = vm.render_current_frame();
                        if (pkt.byteLength > 0) {
                            this.#bridge.presentPacket(pkt, {
                                playAudio: false,
                            });
                        }
                        if (binding.memory.buffer.byteLength === preLen) {
                            const mem = new Uint8Array(binding.memory.buffer);
                            mem.set(this.#baselineT0, 0);
                        } else if (this.#config) {
                            await this.#bootFreshVm(
                                this.#config,
                                this.#initialSols,
                                true,
                            );
                            this.#captureMemoryBaseline();
                        }
                        if (pkt.byteLength > 0) {
                            this.#lastPresentedFrame = 0;
                        }
                    } else if (useCheckpoint && bestCp) {
                        // Already presented via `#hydrateAndReapplyDelta` above.
                        this.#lastPresentedFrame = clamped;
                    } else if (slot && slot.rendered) {
                        this.#bridge.rePresentLastPacket();
                        this.#lastPresentedFrame = clamped;
                    } else if (slot && materializedSlotMem) {
                        // Rollback slot was captured after a `render: false` tick; render
                        // the live frame and restore exact slot memory so WASM RAM stays clean.
                        const preLen = binding.memory.buffer.byteLength;
                        const pkt = vm.render_current_frame();
                        if (pkt.byteLength > 0) {
                            this.#bridge.presentPacket(pkt, {
                                drawCanvas: true,
                                playAudio: false,
                            });
                        }
                        if (binding.memory.buffer.byteLength === preLen) {
                            this.#writeSnapshotToWasmMemory(
                                materializedSlotMem,
                                binding.memory,
                            );
                        } else if (this.#config) {
                            await this.#bootFreshVm(
                                this.#config,
                                this.#initialSols,
                                true,
                            );
                            this.#captureMemoryBaseline();
                            ({ vm, binding } = this.#requireReady());
                            this.#writeSnapshotToWasmMemory(
                                materializedSlotMem,
                                binding.memory,
                            );
                        }
                        this.#lastPresentedFrame = clamped;
                    } else {
                        this.#bridge.rePresentLastPacket();
                    }
                } else {
                    this.#suppressAutoCheckpointUntilFrame = clamped;
                    try {
                        for (let f = startFrame; f < clamped; f++) {
                            const frameInputs =
                                this.#recordedInputsByFrame.get(f) ?? [];
                            const isFinal = f + 1 === clamped;
                            this.#stepFrameInternal(
                                frameInputs,
                                {
                                    render: isFinal,
                                    playAudio: false,
                                },
                                true,
                            );
                            if (
                                this.#isLazyAssetsEnabled() &&
                                this.#vm?.has_pending_asset_requests?.() &&
                                this.#getAssetResolver()
                            ) {
                                await this.#resolvePendingAssetsInternal(true);
                            }
                        }
                    } finally {
                        this.#suppressAutoCheckpointUntilFrame = -1;
                    }
                }
                return this.frameIndex;
            } catch (err) {
                try {
                    await liveRollback.restore(rebooted);
                } catch {
                    // Preserve original error
                }
                throw err;
            } finally {
                liveRollback.release();
            }
    }

    /**
     * Exports all flushed Flash SharedObjects (`.sol` files) without perturbing
     * WASM linear memory or `getStateHash()`.
     */
    async exportSols(): Promise<Array<[string, Uint8Array]>> {
        return this.#runExclusive(async () => {
            const { vm, binding } = this.#requireReady();
            const preMemLen = binding.memory.buffer.byteLength;
            const preDelta = this.#baselineT0
                ? encodePageDeltaRaw(
                      this.#baselineT0,
                      new Uint8Array(binding.memory.buffer),
                  ).raw
                : null;
            let raw: Array<[string, number[]]>;
            let exportFailed = false;
            try {
                raw = JSON.parse(vm.export_sols_json()) as Array<
                    [string, number[]]
                >;
            } catch (err) {
                exportFailed = true;
                throw err;
            } finally {
                if (preDelta && this.#baselineT0 && !this.#destroyed) {
                    try {
                        if (binding.memory.buffer.byteLength === preMemLen) {
                            applyPageDeltaToWasmMemory(
                                this.#baselineT0,
                                preDelta,
                                binding.memory,
                            );
                        } else if (this.#config) {
                            await this.#bootFreshVm(
                                this.#config,
                                this.#initialSols,
                                true,
                            );
                            this.#captureMemoryBaseline();
                            const refreshed = this.#requireReady();
                            applyPageDeltaToWasmMemory(
                                this.#baselineT0!,
                                preDelta,
                                refreshed.binding.memory,
                            );
                        }
                    } catch (scrubErr) {
                        if (!exportFailed) {
                            throw scrubErr;
                        }
                    }
                }
            }
            return raw.map(([name, bytes]): [string, Uint8Array] => [
                name,
                Uint8Array.from(bytes),
            ]);
        });
    }

    /**
     * Imports Flash SharedObjects (`.sol` files) into the deterministic VM.
     *
     * - At **frame 0**: merges into `#initialSols` and reboots a clean `T0` baseline so
     *   imported saves are persisted in Layer-1 `RFRP` replays, cross-version `RFSS` save
     *   states, and live `SharedObject.getLocal()` handles.
     * - **Mid-session (`frame > 0`)**: writes directly into the in-memory storage backend
     *   and evicts live AVM1/AVM2 `SharedObject` caches (`Player::evict_shared_objects`) so
     *   subsequent `SharedObject.getLocal()` reads observe the imported data immediately
     *   (does not retroactively mutate Layer-1 `RFRP` recipes).
     */
    async importSols(
        sols: Array<[string, Uint8Array | number[]]>,
        options?: ImportSolsOptions,
    ): Promise<void> {
        const mode = options?.mode ?? "merge";
        return this.#runExclusive(async () => {
            const { vm, binding } = this.#requireReady();
            const normalized = normalizeSolsList(sols);
            if (vm.frame_index() === 0 && this.#config) {
                const liveRollback = this.#captureLiveRollbackSnapshot(binding);
                try {
                    this.#initialSols =
                        mode === "replace"
                            ? normalized
                            : mergeSolsLists(this.#initialSols, normalized);
                    this.#clearReplayState();
                    this.#recordedCheckpoints = [];
                    this.#clearRollbackRing();
                    this.#bridge.clearResources();
                    await this.#bootFreshVm(this.#config, this.#initialSols);
                    this.captureBaseline();
                    if (this.#vm && this.#binding && this.#baselineT0) {
                        const preLen = this.#binding.memory.buffer.byteLength;
                        const pkt = this.#vm.render_current_frame();
                        if (pkt.byteLength > 0) {
                            this.#bridge.presentPacket(pkt, {
                                playAudio: false,
                            });
                        }
                        if (this.#binding.memory.buffer.byteLength === preLen) {
                            new Uint8Array(this.#binding.memory.buffer).set(
                                this.#baselineT0,
                                0,
                            );
                        } else {
                            await this.#bootFreshVm(
                                this.#config,
                                this.#initialSols,
                                true,
                            );
                            this.#captureMemoryBaseline();
                        }
                        if (pkt.byteLength > 0) {
                            this.#lastPresentedFrame = 0;
                        }
                    }
                    return;
                } catch (err) {
                    try {
                        await liveRollback.restore(true);
                    } catch {
                        // Preserve original importSols failure
                    }
                    throw err;
                } finally {
                    liveRollback.release();
                }
            }
            if (mode === "replace") {
                vm.import_sols_json(JSON.stringify(normalized));
            } else if (typeof vm.merge_sols_json === "function") {
                vm.merge_sols_json(JSON.stringify(normalized));
            } else {
                const existing = JSON.parse(vm.export_sols_json()) as Array<
                    [string, number[]]
                >;
                vm.import_sols_json(
                    JSON.stringify(mergeSolsLists(existing, normalized)),
                );
            }
            // Mid-session SOL mutation breaks frame-0 canonical recipe reproducibility,
            // so advance #historyStartFrame and clear pre-mutation rollback/seek history
            // consistently with delta-only loadStateDelta().
            this.#recordedInputsByFrame.clear();
            this.#historyStartFrame = vm.frame_index();
            this.#recordedCheckpoints = [];
            this.#clearRollbackRing();
            this.#clearReplayState();
        });
    }

    /**
     * Deterministically rasterizes the current live frame on CPU (`SoftCanvas`) into a
     * browser/GPU-independent straight RGBA8 buffer without perturbing `getStateHash()`.
     */
    async renderFrameRgba(): Promise<FrameRgbaResult> {
        return this.#runExclusive(async () => {
            const { vm, binding } = this.#requireReady();
            if (typeof vm.render_frame_rgba !== "function") {
                throw new Error(
                    "renderFrameRgba() is not supported by this WASM binding.",
                );
            }
            const preMemLen = binding.memory.buffer.byteLength;
            const preMemSnap = this.#baselineT0
                ? this.#acquireAtomicSnap(binding.memory.buffer)
                : null;
            const preMemSnapshot = preMemSnap?.data ?? null;
            const width = vm.stage_width();
            const height = vm.stage_height();
            let rgba: Uint8Array;
            let renderFailed = false;
            try {
                rgba = new Uint8Array(vm.render_frame_rgba());
            } catch (err) {
                renderFailed = true;
                throw err;
            } finally {
                if (preMemSnapshot && this.#baselineT0 && !this.#destroyed) {
                    try {
                        if (binding.memory.buffer.byteLength === preMemLen) {
                            this.#writeSnapshotToWasmMemory(
                                preMemSnapshot,
                                binding.memory,
                            );
                        } else if (this.#config) {
                            await this.#bootFreshVm(
                                this.#config,
                                this.#initialSols,
                                true,
                            );
                            this.#captureMemoryBaseline();
                            const refreshed = this.#requireReady();
                            this.#writeSnapshotToWasmMemory(
                                preMemSnapshot,
                                refreshed.binding.memory,
                            );
                        }
                    } catch (scrubErr) {
                        if (!renderFailed) {
                            throw scrubErr;
                        }
                    }
                }
                preMemSnap?.release();
            }
            return { width, height, rgba };
        });
    }

    /**
     * Advances the VM by `count` frames synchronously. By default (`renderLastOnly: true`),
     * skips intermediate rendering and only presents the final frame for high-throughput
     * headless stepping, QA sweeps, or RL rollouts. Returns the new `frameIndex`.
     */
    stepFrames(count: number, options?: StepFramesOptions): number {
        this.#assertNoInFlightOp("stepFrames");
        const steps = Math.max(0, Math.floor(count));
        if (steps === 0) {
            return this.frameIndex;
        }
        const renderLastOnly = options?.renderLastOnly ?? true;
        const playAudio = options?.playAudio ?? false;
        const hasFrameListeners = (this.#listeners.get("frame")?.size ?? 0) > 0;
        const needsLegacyOobDrain =
            !hasOobHostCallbacks() &&
            (this.#traceObserver !== null || this.#fsCommandHandlers.length > 0);
        if (
            renderLastOnly &&
            !hasFrameListeners &&
            !needsLegacyOobDrain &&
            !this.#isLazyAssetsEnabled() &&
            steps >= 2 &&
            this.#vm &&
            typeof this.#vm.step_frames_batch === "function"
        ) {
            const start = this.#vm.frame_index();
            this.#stepReplayRangeFast(
                start,
                start + steps,
                null,
                true,
                playAudio,
                false,
                true,
            );
            return this.frameIndex;
        }
        for (let i = 0; i < steps; i++) {
            const render = renderLastOnly ? i === steps - 1 : true;
            this.#stepFrameInternal([], { render, playAudio }, false);
        }
        return this.frameIndex;
    }

    /**
     * Advances the VM forward until `frameIndex >= targetFrame` (when given a number)
     * or until `predicate(ctx)` returns `true` (bounded by `options.maxFrames`, default `60_000`).
     * No-op if the target/predicate is already satisfied. Returns the resulting `frameIndex`.
     */
    stepUntil(
        targetOrPredicate: number | StepUntilPredicate,
        options?: StepUntilOptions,
    ): number {
        this.#assertNoInFlightOp("stepUntil");
        if (typeof targetOrPredicate === "number") {
            const target = Math.max(0, Math.floor(targetOrPredicate));
            const current = this.frameIndex;
            if (target <= current) {
                return current;
            }
            return this.stepFrames(target - current, options);
        }
        const renderLastOnly = options?.renderLastOnly ?? true;
        const playAudio = options?.playAudio ?? false;
        const maxFrames = Math.max(
            0,
            Math.floor(options?.maxFrames ?? 60_000),
        );
        const makeCtx = () => {
            const vt = this.getVirtualTimeMs();
            return {
                frameIndex: vt.frameIndex,
                elapsedMs: vt.elapsedMs,
                epochMs: vt.epochMs,
            };
        };
        if (targetOrPredicate(makeCtx())) {
            return this.frameIndex;
        }
        let stepped = 0;
        while (stepped < maxFrames) {
            this.#stepFrameInternal(
                [],
                { render: !renderLastOnly, playAudio },
                false,
            );
            stepped++;
            if (targetOrPredicate(makeCtx())) {
                break;
            }
        }
        if (renderLastOnly && stepped > 0 && this.#vm) {
            // Present the stopping frame via an observation-pure preview pass and scrub any
            // WASM RAM / render-digest mutations afterward so `getStateHash()` and
            // `getLogicalStateHash()` stay identical to what the predicate observed.
            const preMemLen = this.#binding?.memory.buffer.byteLength ?? 0;
            const preDelta =
                this.#binding && this.#baselineT0
                    ? encodePageDeltaRaw(
                          this.#baselineT0,
                          new Uint8Array(this.#binding.memory.buffer),
                          { skipHash: true },
                      ).raw
                    : null;
            try {
                const pkt = this.#vm.render_current_frame();
                if (pkt.byteLength > 0) {
                    this.#bridge.presentPacket(pkt, { playAudio: false });
                    this.#lastPresentedFrame = this.frameIndex;
                }
                this.#syncVirtualKeyboard();
            } finally {
                if (
                    !this.#destroyed &&
                    preDelta &&
                    this.#baselineT0 &&
                    this.#binding
                ) {
                    applyPageDeltaToWasmMemory(
                        this.#baselineT0,
                        preDelta,
                        this.#binding.memory,
                    );
                    if (this.#binding.memory.buffer.byteLength > preMemLen) {
                        this.#memoryGrewDuringSyncPreview = true;
                    }
                }
            }
        }
        return this.frameIndex;
    }

    /**
     * Async shrinking-memory-safe variant of `stepUntil()`. Uses `#hydrateAndReapplyDelta()`
     * after predicate stopping frames so even if `render_current_frame()` triggers `memory.grow()`,
     * WASM linear memory is cleanly rebooted and restored with zero `dlmalloc` drift.
     */
    async stepUntilAsync(
        targetOrPredicate: number | StepUntilPredicate,
        options?: StepUntilOptions,
    ): Promise<number> {
        return this.#runExclusive(async () => {
            if (typeof targetOrPredicate === "number") {
                const target = Math.max(0, Math.floor(targetOrPredicate));
                const current = this.frameIndex;
                if (target <= current) {
                    return current;
                }
                const renderLastOnly = options?.renderLastOnly ?? true;
                const playAudio = options?.playAudio ?? false;
                const count = target - current;
                for (let i = 0; i < count; i++) {
                    const isLast = i + 1 === count;
                    this.#stepFrameInternal(
                        [],
                        { render: renderLastOnly ? isLast : true, playAudio },
                        false,
                    );
                    if (
                        this.#isLazyAssetsEnabled() &&
                        this.#vm?.has_pending_asset_requests?.() &&
                        this.#getAssetResolver()
                    ) {
                        await this.#resolvePendingAssetsInternal(false);
                    }
                }
                return this.frameIndex;
            }
            const renderLastOnly = options?.renderLastOnly ?? true;
            const playAudio = options?.playAudio ?? false;
            const maxFrames = Math.max(
                0,
                Math.floor(options?.maxFrames ?? 60_000),
            );
            const makeCtx = () => {
                const vt = this.getVirtualTimeMs();
                return {
                    frameIndex: vt.frameIndex,
                    elapsedMs: vt.elapsedMs,
                    epochMs: vt.epochMs,
                };
            };
            if (targetOrPredicate(makeCtx())) {
                return this.frameIndex;
            }
            let stepped = 0;
            while (stepped < maxFrames) {
                this.#stepFrameInternal(
                    [],
                    { render: !renderLastOnly, playAudio },
                    false,
                );
                if (
                    this.#isLazyAssetsEnabled() &&
                    this.#vm?.has_pending_asset_requests?.() &&
                    this.#getAssetResolver()
                ) {
                    await this.#resolvePendingAssetsInternal(false);
                }
                stepped++;
                if (targetOrPredicate(makeCtx())) {
                    break;
                }
            }
            if (
                renderLastOnly &&
                stepped > 0 &&
                this.#vm &&
                this.#binding &&
                this.#baselineT0
            ) {
                const preDelta = encodePageDeltaRaw(
                    this.#baselineT0,
                    new Uint8Array(this.#binding.memory.buffer),
                    { skipHash: true },
                ).raw;
                await this.#hydrateAndReapplyDelta(preDelta, {
                    drawCanvas: true,
                    playAudio: false,
                });
                this.#lastPresentedFrame = this.frameIndex;
            }
            return this.frameIndex;
        });
    }

    /**
     * Exports a slice of host-recorded `StampedReplayEvent`s for `[fromFrame, toFrame]`
     * (inclusive) without re-encoding an `RFRP` envelope — ideal for incremental netplay
     * streaming or live spectator relays.
     */
    getRecordedEvents(
        fromFrame: number = 0,
        toFrame: number = Number.MAX_SAFE_INTEGER,
    ): StampedReplayEvent[] {
        const minF = Math.max(0, Math.floor(fromFrame));
        const maxF = Math.floor(toFrame);
        if (maxF < minF) {
            return [];
        }
        const out: StampedReplayEvent[] = [];
        if (maxF - minF <= 64) {
            for (let frame = minF; frame <= maxF; frame++) {
                const evs = this.#recordedInputsByFrame.get(frame);
                if (!evs) {
                    continue;
                }
                for (const event of evs) {
                    out.push({
                        frame,
                        player_id: (event.playerId ?? 0) & 0xff,
                        event: stripPlayerId(event),
                    });
                }
            }
            return out;
        }
        const frames = Array.from(this.#recordedInputsByFrame.keys())
            .filter((f) => f >= minF && f <= maxF)
            .sort((a, b) => a - b);
        for (const frame of frames) {
            const evs = this.#recordedInputsByFrame.get(frame);
            if (!evs) {
                continue;
            }
            for (const event of evs) {
                out.push({
                    frame,
                    player_id: (event.playerId ?? 0) & 0xff,
                    event: stripPlayerId(event),
                });
            }
        }
        return out;
    }

    /**
     * Returns zero-WASM-allocation memory & cache diagnostics for budgeting and telemetry.
     */
    getMemoryStats(): DeterministicMemoryStats {
        const wasmBytes = this.#binding?.memory.buffer.byteLength ?? 0;
        const baselineT0Bytes = this.#baselineT0?.byteLength ?? 0;
        let dirtyPageCount = 0;
        if (this.#baselineT0 && this.#binding) {
            const mem = new Uint8Array(this.#binding.memory.buffer);
            dirtyPageCount = countDirtyPages(this.#baselineT0, mem);
        }
        let rollbackRingBytes = this.#rollbackHeadMem?.byteLength ?? 0;
        for (const slot of this.#rollbackRing) {
            if (slot.reversePatch) {
                rollbackRingBytes +=
                    slot.reversePatch.prevPageBytes.byteLength +
                    slot.reversePatch.pageIndices.byteLength;
            }
        }
        let checkpointBytes = 0;
        for (const cp of this.#recordedCheckpoints) {
            checkpointBytes += cp.deltaRaw.byteLength;
        }
        const shapeCount =
            typeof this.#vm?.shape_count === "function"
                ? this.#vm.shape_count()
                : 0;
        const bitmapCount =
            typeof this.#vm?.bitmap_count === "function"
                ? this.#vm.bitmap_count()
                : 0;
        return {
            wasmBytes,
            baselineT0Bytes,
            dirtyPageCount,
            rollbackRingCount: this.#rollbackRing.length,
            rollbackRingBytes,
            checkpointCount: this.#recordedCheckpoints.length,
            checkpointBytes,
            shapeCount,
            bitmapCount,
        };
    }

    /**
     * Returns `true` if the most recently executed frame hit the deterministic
     * per-frame script op-count budget (`maxTimeoutChecks`).
     */
    didLastFrameHitOpLimit(): boolean {
        return typeof this.#vm?.did_last_frame_hit_op_limit === "function"
            ? this.#vm.did_last_frame_hit_op_limit()
            : false;
    }

    /**
     * Returns exact zero-allocation virtual clock timing (IGT / TAS HUD timer).
     */
    getVirtualTimeMs(): VirtualTimeSnapshot {
        const frameIndex = this.#vm?.frame_index() ?? 0;
        const effectiveFps =
            this.#vm?.effective_fps() ?? this.#config?.fixedFps ?? 60;
        const elapsedMs =
            typeof this.#vm?.virtual_elapsed_ms === "function"
                ? this.#vm.virtual_elapsed_ms()
                : effectiveFps > 0
                  ? (frameIndex * 1000) / effectiveFps
                  : 0;
        const epochMs =
            typeof this.#vm?.virtual_epoch_ms === "function"
                ? this.#vm.virtual_epoch_ms()
                : (this.#config?.startEpochMs ?? 0) + Math.floor(elapsedMs);
        return {
            elapsedMs,
            epochMs,
            frameIndex,
            effectiveFps,
        };
    }

    releaseAllInputs(): void {
        this.#bridge.releaseAllInputs();
    }

    getHeldInputs(): HeldInputsSnapshot {
        return this.#bridge.getHeldInputs();
    }

    /**
     * Starts a browser fixed-timestep animation loop that advances live playback
     * or loaded replay frames (1x/2x/4x) cleanly without rAF drift.
     */
    startLiveLoop(): void {
        if (
            this.#destroyed ||
            this.#rafId !== null ||
            typeof requestAnimationFrame === "undefined"
        ) {
            return;
        }
        // det-allow: host rAF frame pacing only (never enters deterministic VM state)
        this.#lastRafMs = performance.now();
        this.#accumulatorMs = 0;
        this.#recentStepMs = [];
        this.#recentRafDtMs = [];

        const tick = (nowMs: number): void => {
            const dt = Math.min(100, Math.max(0, nowMs - this.#lastRafMs));
            this.#lastRafMs = nowMs;

            if (this.#destroyed) {
                this.#rafId = null;
                return;
            }
            if (
                this.#inFlightOps > 0 ||
                this.#resolvingAssetsPromise !== null ||
                (this.#isLazyAssetsEnabled() &&
                    Boolean(this.#vm?.has_pending_asset_requests?.()))
            ) {
                // Pause stepping while an async VM transition or lazy asset fetch
                // (resolver-driven or manual `lazyAssets: true`) is active so rAF
                // never mutates WASM RAM or advances past an unresolved asset.
                this.#accumulatorMs = 0;
                this.#rafId = requestAnimationFrame(tick);
                return;
            }

            if (this.#vm) {
                const frameMs = 1000 / this.effectiveFps;
                const isReplayActive = Boolean(
                    this.#loadedReplay &&
                        this.#replayPlaying &&
                        !this.#replayTakenOver,
                );
                const speed = isReplayActive
                    ? this.#replaySpeed
                    : this.#playbackSpeed;
                const scaledDt = dt * speed;
                this.#accumulatorMs += scaledDt;
                // Match upstream Ruffle core/src/player.rs `early_frame_tolerance`:
                // display refresh timestamps jitter by fractions of a millisecond, which
                // otherwise causes 0/2 alternating stutter at 60 FPS and 3-rAF stalls on
                // non-divisor rates (e.g. 31 FPS on 60 Hz / 120 Hz displays).
                const earlyFrameTolerance = Math.max(
                    0,
                    Math.min(scaledDt, frameMs) * 0.5,
                );

                if (dt > 0) {
                    this.#recentRafDtMs.push(dt);
                    if (this.#recentRafDtMs.length > 10) {
                        this.#recentRafDtMs.shift();
                    }
                }
                // Match upstream Ruffle core/src/player.rs `max_frames_per_tick()`:
                // adapt catch-up step limit to recent frame cost so slow/GPU-bound frames
                // run 1 step per rAF instead of entering a multi-step spiral of death.
                const maxCap = Math.min(64, Math.max(1, Math.ceil(speed * 5)));
                let avgStepMs = 0;
                if (this.#recentStepMs.length > 0) {
                    for (let i = 0; i < this.#recentStepMs.length; i++) {
                        avgStepMs += this.#recentStepMs[i]!;
                    }
                    avgStepMs /= this.#recentStepMs.length;
                }
                let avgRafDtMs = 0;
                if (this.#recentRafDtMs.length > 0) {
                    for (let i = 0; i < this.#recentRafDtMs.length; i++) {
                        avgRafDtMs += this.#recentRafDtMs[i]!;
                    }
                    avgRafDtMs /= this.#recentRafDtMs.length;
                }
                const effectiveCostMs = Math.max(
                    avgStepMs,
                    this.#recentRafDtMs.length >= 4 && avgRafDtMs > 40 ? avgRafDtMs * 0.75 : 0,
                );
                const maxSteps =
                    effectiveCostMs > 0
                        ? Math.max(
                              1,
                              Math.min(
                                  maxCap,
                                  Math.floor(
                                      Math.max(frameMs, 16.67) / effectiveCostMs,
                                  ),
                              ),
                          )
                        : maxCap;
                let steps = 0;
                const playAudio = Math.abs(speed - 1) < 1e-6;
                // det-allow: host rAF pacing measurement only (never enters VM state)
                const stepStartMs = performance.now();
                try {
                    while (
                        this.#accumulatorMs + earlyFrameTolerance >= frameMs &&
                        steps < maxSteps
                    ) {
                        this.#accumulatorMs -= frameMs;
                        steps++;
                        const isFinalReplayFrame =
                            Boolean(
                                this.#loadedReplay && !this.#replayTakenOver,
                            ) &&
                            this.frameIndex + 1 >=
                                this.#loadedReplay!.total_frames;
                        const isLastStep =
                            this.#accumulatorMs + earlyFrameTolerance <
                                frameMs ||
                            steps === maxSteps ||
                            isFinalReplayFrame;
                        // On non-final catch-up sub-steps (`!isLastStep`), skip VM display-list
                        // rendering while still mixing audio (`renderAudio: playAudio`) so 65-100 FPS
                        // SWFs and VSync catch-up ticks never double GPU/RFD2 work or drop audio chunks.
                        if (this.#loadedReplay && !this.#replayTakenOver) {
                            if (!this.#replayPlaying) {
                                this.#accumulatorMs = 0;
                                break;
                            }
                            if (
                                this.frameIndex >=
                                this.#loadedReplay.total_frames
                            ) {
                                this.#replayPlaying = false;
                                this.#accumulatorMs = 0;
                                this.#rafId = null;
                                this.#emit("replayEnd", {
                                    totalFrames:
                                        this.#loadedReplay.total_frames,
                                });
                                return;
                            }
                            const replayInputs =
                                this.#replayEventsMap.get(this.frameIndex) ??
                                [];
                            this.#assertNoInFlightOp("stepFrame");
                            this.#stepFrameInternal(
                                replayInputs,
                                {
                                    render: isLastStep,
                                    renderAudio: playAudio,
                                    playAudio,
                                },
                                false,
                                isLastStep,
                            );
                            if (
                                this.frameIndex >=
                                this.#loadedReplay.total_frames
                            ) {
                                this.#replayPlaying = false;
                                this.#accumulatorMs = 0;
                                this.#emit("replayEnd", {
                                    totalFrames:
                                        this.#loadedReplay.total_frames,
                                });
                                break;
                            }
                        } else {
                            const liveInputs = this.#pendingLiveInputs;
                            this.#pendingLiveInputs = [];
                            this.#assertNoInFlightOp("stepFrame");
                            this.#stepFrameInternal(
                                liveInputs,
                                {
                                    render: isLastStep,
                                    renderAudio: playAudio,
                                    playAudio,
                                },
                                false,
                                isLastStep,
                            );
                        }
                        if (
                            this.#isLazyAssetsEnabled() &&
                            this.#vm?.has_pending_asset_requests?.()
                        ) {
                            this.#accumulatorMs = 0;
                            this.#triggerBackgroundAssetResolution();
                            break;
                        }
                    }
                    if (steps > 0) {
                        // det-allow: host rAF pacing measurement only (never enters VM state)
                        const stepEndMs = performance.now();
                        const perStepMs = Math.max(0, stepEndMs - stepStartMs) / steps;
                        this.#recentStepMs.push(perStepMs);
                        if (this.#recentStepMs.length > 10) {
                            this.#recentStepMs.shift();
                        }
                    }
                    // Match upstream core/src/player.rs: drop excess backlog when capped at
                    // maxSteps to avoid permanent catch-up spirals on slow/GPU-bound frames.
                    if (steps >= maxSteps && this.#accumulatorMs >= frameMs) {
                        this.#accumulatorMs = 0;
                    }
                } catch (error) {
                    this.#emit("error", { error, context: "liveLoop" });
                }
            }

            this.#rafId = requestAnimationFrame(tick);
        };

        this.#rafId = requestAnimationFrame(tick);
    }

    stopLiveLoop(): void {
        if (this.#rafId !== null && typeof cancelAnimationFrame !== "undefined") {
            cancelAnimationFrame(this.#rafId);
            this.#rafId = null;
        }
        this.#bridge.releaseAllInputs();
        this.#bridge.resetAudio();
    }

    #buildEventMapFromHeader(
        header: ReplayHeader,
    ): Map<number, ReplayInputEvent[]> {
        const map = new Map<number, ReplayInputEvent[]>();
        if (header.stamped_events && header.stamped_events.length > 0) {
            for (const s of header.stamped_events) {
                const list = map.get(s.frame) ?? [];
                list.push(
                    s.player_id !== 0
                        ? { ...s.event, playerId: s.player_id }
                        : { ...s.event },
                );
                map.set(s.frame, list);
            }
            return map;
        }
        for (const [frame, evs] of header.events_by_frame) {
            map.set(frame, evs);
        }
        return map;
    }

    #restoreHostEventLog(header: ReplayHeader, upToFrame: number): void {
        this.#recordedInputsByFrame.clear();
        const evMap = this.#buildEventMapFromHeader(header);
        for (const [frame, evs] of evMap.entries()) {
            if (frame < upToFrame) {
                this.#recordedInputsByFrame.set(frame, [...evs]);
            }
        }
    }

    async #rebuildToFrame(
        replay: ReplayHeader,
        targetFrame: number,
    ): Promise<void> {
        const seed =
            (BigInt(replay.seed_hi >>> 0) << 32n) | BigInt(replay.seed_lo >>> 0);
        const cfg: DeterminismConfig = {
            ...(this.#config ?? {
                seed,
                startEpochMs: replay.start_epoch_ms,
            }),
            seed,
            startEpochMs: replay.start_epoch_ms,
            fixedFps: replay.fixed_fps,
            timezoneOffsetSecs: replay.timezone_offset_secs ?? 0,
            parameters: normalizeFlashParameters(replay.parameters),
        };
        if (replay.metadata_json) {
            try {
                cfg.replayMetadata = JSON.parse(replay.metadata_json) as Record<
                    string,
                    unknown
                >;
            } catch {
                delete cfg.replayMetadata;
            }
        } else {
            delete cfg.replayMetadata;
        }
        if (replay.swf_url && replay.swf_url.trim().length > 0) {
            cfg.swfUrl = replay.swf_url;
        } else {
            delete cfg.swfUrl;
        }
        if (replay.base_url && replay.base_url.trim().length > 0) {
            cfg.baseUrl = replay.base_url;
        } else {
            delete cfg.baseUrl;
        }
        const normalizedReplayCap = normalizeMaxTimeoutChecks(
            replay.max_timeout_checks,
        );
        if (normalizedReplayCap !== undefined) {
            cfg.maxTimeoutChecks = normalizedReplayCap;
        } else {
            delete cfg.maxTimeoutChecks;
        }
        const nextParams = normalizeFlashParameters(replay.parameters);
        const nextInitialSols: Array<[string, number[]]> =
            replay.initial_sols.map(([k, v]) => [k, [...v]]);
        const prevCfg = this.#config;
        const prevEffectiveFps = this.#vm ? this.#vm.effective_fps() : NaN;
        const canonicalSwfUrl = `https://ruffle.det/${this.#swfSha256Hex}/movie.swf`;
        const prevEffectiveSwfUrl =
            (this.#swfUrl || prevCfg?.swfUrl || "").trim() || canonicalSwfUrl;
        const nextEffectiveSwfUrl =
            (cfg.swfUrl ?? "").trim() || canonicalSwfUrl;
        const prevEffectiveBaseUrl = (
            this.#baseUrl ||
            prevCfg?.baseUrl ||
            ""
        ).trim();
        const nextEffectiveBaseUrl = (cfg.baseUrl ?? "").trim();
        const canReuseBaselineT0 =
            this.#vm !== null &&
            this.#binding !== null &&
            this.#baselineT0 !== null &&
            prevCfg !== null &&
            !this.#memoryGrewDuringSyncPreview &&
            this.#binding.memory.buffer.byteLength ===
                this.#baselineT0.byteLength &&
            prevCfg.seed === cfg.seed &&
            prevCfg.startEpochMs === cfg.startEpochMs &&
            Math.abs(prevEffectiveFps - replay.fixed_fps) <= 1e-9 &&
            (prevCfg.timezoneOffsetSecs ?? 0) ===
                (cfg.timezoneOffsetSecs ?? 0) &&
            (prevCfg.maxTimeoutChecks ?? undefined) ===
                (cfg.maxTimeoutChecks ?? undefined) &&
            parametersEqual(this.#parameters, nextParams) &&
            prevEffectiveSwfUrl === nextEffectiveSwfUrl &&
            prevEffectiveBaseUrl === nextEffectiveBaseUrl &&
            solsEqual(this.#initialSols, nextInitialSols);

        this.#swfUrl = "";
        this.#baseUrl = "";
        this.#config = cfg;
        this.#parameters = nextParams;
        this.#initialSols = nextInitialSols;
        this.#recordedInputsByFrame.clear();
        this.#recordedCheckpoints = [];
        this.#clearRollbackRing();
        this.#historyStartFrame = 0;

        if (canReuseBaselineT0 && this.#binding && this.#baselineT0) {
            // Instant ~2 ms T0 linear memory reset instead of 100-250 ms full VM reboot!
            new Uint8Array(this.#binding.memory.buffer).set(this.#baselineT0, 0);
            this.#bridge.resetAudio();
            if (
                !this.#bridgeResourcesT0 ||
                !this.#bridge.restoreResources(this.#bridgeResourcesT0)
            ) {
                this.rehydrateResources(false);
            }
        } else {
            this.#bridge.clearResources();
            await this.#bootFreshVm(cfg, this.#initialSols, true);
            this.captureBaseline();
        }

        const evMap = this.#buildEventMapFromHeader(replay);
        const clampedTarget = Math.max(
            0,
            Math.min(targetFrame, replay.total_frames),
        );
        await this.#stepReplayRangeAsync(
            0,
            clampedTarget,
            evMap,
            true,
            false,
            true,
            false,
            false,
        );
        if (clampedTarget === 0 && this.#vm && this.#binding && this.#baselineT0) {
            const preLen = this.#binding.memory.buffer.byteLength;
            const pkt = this.#vm.render_current_frame();
            if (pkt.byteLength > 0) {
                this.#bridge.presentPacket(pkt, { playAudio: false });
            }
            // Restore clean T0 linear memory after presenting the frame-0 preview so
            // `getStateHash()` at frame 0 (and subsequent frame-by-frame stepping) stays
            // bit-for-bit identical to a freshly `loadSwf()`'d VM with zero dirty pages.
            if (this.#binding.memory.buffer.byteLength === preLen) {
                const mem = new Uint8Array(this.#binding.memory.buffer);
                mem.set(this.#baselineT0, 0);
            } else {
                await this.#bootFreshVm(cfg, this.#initialSols, true);
                this.#captureMemoryBaseline();
            }
            if (pkt.byteLength > 0) {
                this.#lastPresentedFrame = 0;
            }
        }
    }

    #packBatchSchedule(
        startFrame: number,
        endFrame: number,
        eventsMap: Map<number, ReplayInputEvent[]> | null,
    ): Uint8Array {
        if (!eventsMap || eventsMap.size === 0) {
            return new Uint8Array(4);
        }
        const entries: Array<{ relFrame: number; bytes: Uint8Array }> = [];
        let totalBytes = 4;
        for (let f = startFrame; f < endFrame; f++) {
            const evs = eventsMap.get(f);
            if (evs && evs.length > 0) {
                const bytes = encodeInputBatch(evs);
                entries.push({ relFrame: f - startFrame, bytes });
                totalBytes += 8 + bytes.byteLength;
            }
        }
        const out = new Uint8Array(totalBytes);
        const dv = new DataView(out.buffer);
        dv.setUint32(0, entries.length, true);
        let off = 4;
        for (const entry of entries) {
            dv.setUint32(off, entry.relFrame, true);
            dv.setUint32(off + 4, entry.bytes.byteLength, true);
            out.set(entry.bytes, off + 8);
            off += 8 + entry.bytes.byteLength;
        }
        return out;
    }

    /**
     * Advances `[startFrame, endFrame)` using `vm.step_frames_batch()` in chunks
     * split only at rollback-slot and auto-checkpoint boundaries, eliminating JS↔WASM
     * FFI overhead and intermediate per-frame hash recomputations while preserving
     * bit-exact memory, host event logs, rollback slots, and checkpoints.
     */
    async #stepReplayRangeAsync(
        startFrame: number,
        endFrame: number,
        eventsMap: Map<number, ReplayInputEvent[]> | null,
        renderLast: boolean,
        playAudio: boolean,
        internalResim: boolean,
        useWasmBatch: boolean = false,
        recordRollback: boolean = true,
    ): Promise<void> {
        if (endFrame <= startFrame) {
            return;
        }
        if (!this.#isLazyAssetsEnabled()) {
            this.#stepReplayRangeFast(
                startFrame,
                endFrame,
                eventsMap,
                renderLast,
                playAudio,
                internalResim,
                useWasmBatch,
                recordRollback,
            );
            return;
        }
        const sameInputsMap = eventsMap === this.#recordedInputsByFrame;
        for (let f = startFrame; f < endFrame; f++) {
            const evs = eventsMap?.get(f) ?? [];
            if (!sameInputsMap) {
                if (evs.length > 0) {
                    this.#recordedInputsByFrame.set(f, [...evs]);
                } else if (this.#recordedInputsByFrame.size > 0) {
                    this.#recordedInputsByFrame.delete(f);
                }
            }
            const isLast = f + 1 === endFrame;
            const prevCap = this.#rollbackCapacity;
            if (!recordRollback) {
                this.#rollbackCapacity = 0;
            }
            try {
                this.#stepFrameInternal(
                    evs,
                    { render: isLast && renderLast, playAudio },
                    internalResim,
                );
            } finally {
                this.#rollbackCapacity = prevCap;
            }
            if (
                this.#vm?.has_pending_asset_requests?.() &&
                this.#getAssetResolver()
            ) {
                await this.#resolvePendingAssetsInternal(internalResim);
            }
        }
    }

    #stepReplayRangeFast(
        startFrame: number,
        endFrame: number,
        eventsMap: Map<number, ReplayInputEvent[]> | null,
        renderLast: boolean,
        playAudio: boolean,
        internalResim: boolean,
        useWasmBatch: boolean = false,
        recordRollback: boolean = true,
    ): void {
        if (endFrame <= startFrame) {
            return;
        }
        const { vm, binding } = this.#requireReady();
        const hasBatch =
            useWasmBatch && typeof vm.step_frames_batch === "function";
        const sameInputsMap = eventsMap === this.#recordedInputsByFrame;

        // Fast tight loop for internal resimulation (`seekReplay`, `#rebuildToFrame`,
        // `rollbackAndResimulate`) that calls the exact same `step_frame_empty`/`step_frame_bin`
        // exports inside ONE suppressed-observer guard, preserving 100% bit-exact raw WASM
        // stack/heap `getStateHash()` parity with live frame-by-frame stepping.
        if (!hasBatch && internalResim) {
            const hasEmpty = typeof vm.step_frame_empty === "function";
            const hasBin = typeof vm.step_frame_bin === "function";
            const rbCap = recordRollback ? this.#rollbackCapacity : 0;
            const rbInt = this.#rollbackSnapshotInterval;
            const cpInt = this.#checkpointIntervalFrames;
            const suppressCpUntil = this.#suppressAutoCheckpointUntilFrame;
            let finalPacket: Uint8Array | null = null;
            let finalFrame = startFrame;

            this.#withHostObserverCallbacksSuppressed(() => {
                for (let f = startFrame; f < endFrame; f++) {
                    if (rbCap > 0 && this.#baselineT0 && f % rbInt === 0) {
                        this.#recordRollbackSlot(f, binding.memory);
                    }
                    const evs = eventsMap?.get(f);
                    const hasInputs = Boolean(evs && evs.length > 0);
                    if (!sameInputsMap) {
                        if (hasInputs) {
                            this.#recordedInputsByFrame.set(f, [...evs!]);
                        } else if (this.#recordedInputsByFrame.size > 0) {
                            this.#recordedInputsByFrame.delete(f);
                        }
                    }
                    const doRender = renderLast && f + 1 === endFrame;
                    let packet: Uint8Array;
                    if (!hasInputs && hasEmpty) {
                        packet = vm.step_frame_empty!(doRender);
                    } else if (hasInputs && hasBin) {
                        packet = vm.step_frame_bin!(
                            encodeInputBatch(evs!),
                            doRender,
                        );
                    } else {
                        const inputsJson = hasInputs
                            ? JSON.stringify(evs!.map(stripPlayerId))
                            : "[]";
                        packet = vm.step_frame(inputsJson, doRender);
                    }

                    const frameAfter = vm.frame_index();
                    if (
                        cpInt > 0 &&
                        this.#baselineT0 &&
                        frameAfter > 0 &&
                        frameAfter > suppressCpUntil &&
                        frameAfter % cpInt === 0
                    ) {
                        this.captureReplayCheckpoint();
                    }
                    if (doRender && packet.byteLength > 0) {
                        finalPacket = packet;
                        finalFrame = frameAfter;
                    }
                }
            });

            if (finalPacket !== null) {
                this.#bridge.presentPacket(finalPacket, {
                    drawCanvas: true,
                    playAudio,
                });
                this.#lastPresentedFrame = finalFrame;
            }
            return;
        }

        let f = startFrame;
        while (f < endFrame) {
            let chunkEnd = endFrame;
            if (this.#rollbackCapacity > 0 && this.#baselineT0) {
                const nextRb =
                    (Math.floor(f / this.#rollbackSnapshotInterval) + 1) *
                    this.#rollbackSnapshotInterval;
                if (nextRb < chunkEnd) {
                    chunkEnd = nextRb;
                }
            }
            if (this.#checkpointIntervalFrames > 0 && this.#baselineT0) {
                const nextCp =
                    (Math.floor(f / this.#checkpointIntervalFrames) + 1) *
                    this.#checkpointIntervalFrames;
                if (
                    nextCp > this.#suppressAutoCheckpointUntilFrame &&
                    nextCp < chunkEnd
                ) {
                    chunkEnd = nextCp;
                }
            }

            const count = chunkEnd - f;
            if (count >= 2 && hasBatch) {
                // Record pre-chunk rollback slot if `f` sits on an interval boundary
                if (
                    this.#rollbackCapacity > 0 &&
                    this.#baselineT0 &&
                    f % this.#rollbackSnapshotInterval === 0
                ) {
                    this.#recordRollbackSlot(f, binding.memory);
                }

                // Sync host-owned input log for every frame in `[f, chunkEnd)`
                if (!sameInputsMap) {
                    if (eventsMap && eventsMap.size > 0) {
                        for (let k = f; k < chunkEnd; k++) {
                            const evs = eventsMap.get(k);
                            if (evs && evs.length > 0) {
                                this.#recordedInputsByFrame.set(k, [...evs]);
                            } else {
                                this.#recordedInputsByFrame.delete(k);
                            }
                        }
                    } else if (this.#recordedInputsByFrame.size > 0) {
                        for (let k = f; k < chunkEnd; k++) {
                            this.#recordedInputsByFrame.delete(k);
                        }
                    }
                }

                const schedule = this.#packBatchSchedule(
                    f,
                    chunkEnd,
                    eventsMap,
                );
                const isFinalChunk = chunkEnd === endFrame;
                const doRender = isFinalChunk && renderLast;
                const execBatch = (): Uint8Array =>
                    vm.step_frames_batch!(count, schedule, doRender);
                const packet = internalResim
                    ? this.#withHostObserverCallbacksSuppressed(execBatch)
                    : this.#withHostObserverCallbacks(execBatch);

                const frameAfter = vm.frame_index();
                if (
                    this.#checkpointIntervalFrames > 0 &&
                    this.#baselineT0 &&
                    frameAfter > 0 &&
                    frameAfter > this.#suppressAutoCheckpointUntilFrame &&
                    frameAfter % this.#checkpointIntervalFrames === 0
                ) {
                    this.captureReplayCheckpoint();
                }

                if (doRender && packet.byteLength > 0) {
                    this.#bridge.presentPacket(packet, {
                        drawCanvas: true,
                        playAudio,
                    });
                    this.#lastPresentedFrame = frameAfter;
                }
                f = chunkEnd;
            } else {
                const inputs = eventsMap?.get(f) ?? [];
                const isLast = f + 1 === endFrame;
                this.#stepFrameInternal(
                    inputs,
                    { render: isLast && renderLast, playAudio },
                    internalResim,
                );
                f++;
            }
        }
    }

    #clearRollbackRing(): void {
        if (!this.#rollbackHeadMemShared) {
            for (const slot of this.#rollbackRing) {
                this.#bridge.releaseResourceSnapshot(slot.bridgeResources);
            }
        }
        this.#rollbackRing = [];
        this.#rollbackHeadMem = null;
        this.#rollbackHeadMemShared = false;
    }

    #applyReverseRollbackPatches(
        startBuf: Uint8Array,
        startIdx: number,
        targetIdx: number,
        targetLen: number,
    ): Uint8Array {
        let buf = startBuf;
        for (let i = startIdx; i > targetIdx; i--) {
            const patch = this.#rollbackRing[i]?.reversePatch;
            if (!patch) {
                throw new Error(
                    `Missing reverse rollback patch at ring index ${i}`,
                );
            }
            if (patch.prevLen < buf.byteLength) {
                buf = buf.subarray(0, patch.prevLen);
            } else if (patch.prevLen > buf.byteLength) {
                const grown = new Uint8Array(patch.prevLen);
                grown.set(buf, 0);
                buf = grown;
            }
            let off = 0;
            const indices = patch.pageIndices;
            const bytes = patch.prevPageBytes;
            for (let j = 0; j < indices.length; j++) {
                const start = indices[j]! * PAGE_SIZE;
                const len = Math.min(PAGE_SIZE, patch.prevLen - start);
                buf.set(bytes.subarray(off, off + len), start);
                off += len;
            }
        }
        if (buf.byteLength !== targetLen) {
            const sized = new Uint8Array(targetLen);
            sized.set(buf.subarray(0, Math.min(buf.byteLength, targetLen)), 0);
            return sized;
        }
        return buf;
    }

    #materializeRollbackSlotMemory(
        slotIdx: number,
        useScratch: boolean = false,
    ): Uint8Array {
        const targetSlot = this.#rollbackRing[slotIdx];
        if (!targetSlot || !this.#rollbackHeadMem) {
            throw new Error(
                `Rollback slot index ${slotIdx} out of range (len=${this.#rollbackRing.length})`,
            );
        }
        let initialBuf: Uint8Array;
        if (useScratch) {
            const headLen = this.#rollbackHeadMem.byteLength;
            if (
                !this.#materializeScratch ||
                this.#materializeScratch.byteLength < headLen
            ) {
                this.#materializeScratch = new Uint8Array(headLen);
            }
            initialBuf = this.#materializeScratch.subarray(0, headLen);
            initialBuf.set(this.#rollbackHeadMem, 0);
        } else {
            initialBuf = this.#rollbackHeadMem.slice();
        }
        const buf = this.#applyReverseRollbackPatches(
            initialBuf,
            this.#rollbackRing.length - 1,
            slotIdx,
            targetSlot.targetLen,
        );
        if (useScratch) {
            return buf;
        }
        return buf.byteOffset === 0 && buf.byteLength === buf.buffer.byteLength
            ? buf
            : buf.slice();
    }

    #pruneRollbackRingBefore(
        cutoffFrame: number,
        preMatIdx?: number,
        preMatBuf?: Uint8Array,
    ): void {
        let keepIdx = -1;
        for (let i = this.#rollbackRing.length - 1; i >= 0; i--) {
            if (this.#rollbackRing[i]!.frameIndex < cutoffFrame) {
                keepIdx = i;
                break;
            }
        }
        if (keepIdx < 0) {
            this.#clearRollbackRing();
            return;
        }
        if (keepIdx === this.#rollbackRing.length - 1) {
            return;
        }
        const targetSlot = this.#rollbackRing[keepIdx]!;
        const usePreMat =
            preMatIdx !== undefined &&
            preMatBuf !== undefined &&
            preMatIdx > keepIdx &&
            preMatIdx < this.#rollbackRing.length;
        const srcBuf = usePreMat ? preMatBuf : this.#rollbackHeadMem!;
        const startIdx = usePreMat ? preMatIdx : this.#rollbackRing.length - 1;

        let workBuf: Uint8Array;
        const alt = this.#rollbackHeadAltMem;
        if (
            alt &&
            alt !== this.#rollbackHeadMem &&
            alt.byteLength >= srcBuf.byteLength
        ) {
            workBuf = alt.subarray(0, srcBuf.byteLength);
            workBuf.set(srcBuf, 0);
        } else {
            workBuf = srcBuf.slice();
        }
        let nextHead = this.#applyReverseRollbackPatches(
            workBuf,
            startIdx,
            keepIdx,
            targetSlot.targetLen,
        );
        if (
            nextHead.byteOffset !== 0 ||
            nextHead.byteLength !== nextHead.buffer.byteLength
        ) {
            nextHead = nextHead.slice();
        }
        const oldHead = this.#rollbackHeadMem;
        this.#rollbackHeadMem = nextHead;
        if (!this.#rollbackHeadMemShared && oldHead && oldHead !== nextHead) {
            this.#rollbackHeadAltMem = oldHead;
        } else if (this.#rollbackHeadAltMem === nextHead) {
            this.#rollbackHeadAltMem = null;
        }
        if (!this.#rollbackHeadMemShared) {
            for (let i = keepIdx + 1; i < this.#rollbackRing.length; i++) {
                this.#bridge.releaseResourceSnapshot(
                    this.#rollbackRing[i]?.bridgeResources,
                );
            }
        }
        this.#rollbackHeadMemShared = false;
        this.#rollbackRing.length = keepIdx + 1;
    }

    #writeSnapshotToWasmMemory(
        snapshot: Uint8Array,
        targetMemory: WebAssembly.Memory,
    ): void {
        const targetLen = snapshot.byteLength;
        const currentByteLen = targetMemory.buffer.byteLength;
        if (targetLen > currentByteLen) {
            const wasmPageSize = 65536;
            const neededPages = Math.ceil(
                (targetLen - currentByteLen) / wasmPageSize,
            );
            targetMemory.grow(neededPages);
        }
        const mem = new Uint8Array(targetMemory.buffer);
        mem.set(snapshot, 0);
        if (mem.byteLength > targetLen) {
            mem.fill(0, targetLen, mem.byteLength);
        }
    }

    #recordRollbackSlot(frameIndex: number, memory: WebAssembly.Memory): void {
        if (!this.#baselineT0) {
            return;
        }
        const memView = new Uint8Array(memory.buffer);
        const curLen = memView.byteLength;
        let reversePatch: RollbackPagePatch | null = null;

        if (this.#rollbackRing.length === 0 || !this.#rollbackHeadMem) {
            const alt = this.#rollbackHeadAltMem;
            if (alt && alt.byteLength === curLen) {
                alt.set(memView, 0);
                this.#rollbackHeadMem = alt;
                this.#rollbackHeadAltMem = null;
            } else {
                this.#rollbackHeadMem = memView.slice();
            }
            this.#rollbackHeadMemShared = false;
        } else {
            const prevMem = this.#rollbackHeadMem;
            const prevLen = prevMem.byteLength;
            const commonLen = Math.min(prevLen, curLen);
            const dirtyCommon = findDirtyPageIndices(prevMem, memView, commonLen);
            const tailPagesStart = Math.ceil(commonLen / PAGE_SIZE);
            const prevTotalPages = Math.ceil(prevLen / PAGE_SIZE);

            const allDirty: number[] = dirtyCommon;
            for (let p = tailPagesStart; p < prevTotalPages; p++) {
                allDirty.push(p);
            }

            let totalBytes = 0;
            for (let i = 0; i < allDirty.length; i++) {
                const start = allDirty[i]! * PAGE_SIZE;
                totalBytes += Math.min(PAGE_SIZE, prevLen - start);
            }
            const pageIndices = new Uint32Array(allDirty.length);
            const prevPageBytes = new Uint8Array(totalBytes);
            let off = 0;
            for (let i = 0; i < allDirty.length; i++) {
                const p = allDirty[i]!;
                pageIndices[i] = p;
                const start = p * PAGE_SIZE;
                const len = Math.min(PAGE_SIZE, prevLen - start);
                prevPageBytes.set(prevMem.subarray(start, start + len), off);
                off += len;
            }
            reversePatch = { prevLen, pageIndices, prevPageBytes };

            // Advance head mirror in-place (zero full copy when WASM memory size is steady
            // and not copy-on-write shared with an active `#captureLiveRollbackSnapshot`).
            if (curLen === prevLen && !this.#rollbackHeadMemShared) {
                for (let i = 0; i < dirtyCommon.length; i++) {
                    const start = dirtyCommon[i]! * PAGE_SIZE;
                    const len = Math.min(PAGE_SIZE, curLen - start);
                    prevMem.set(memView.subarray(start, start + len), start);
                }
            } else {
                const alt = this.#rollbackHeadAltMem;
                if (
                    alt &&
                    alt !== prevMem &&
                    alt.byteLength === curLen
                ) {
                    alt.set(memView, 0);
                    this.#rollbackHeadMem = alt;
                    this.#rollbackHeadAltMem = !this.#rollbackHeadMemShared
                        ? prevMem
                        : null;
                } else {
                    this.#rollbackHeadMem = memView.slice();
                }
                this.#rollbackHeadMemShared = false;
            }
        }

        this.#rollbackRing.push({
            frameIndex,
            targetLen: curLen,
            reversePatch,
            bridgeResources: this.#bridge.snapshotResources(),
            rendered: this.#lastPresentedFrame === frameIndex,
        });
        if (this.#rollbackRing.length > this.#rollbackCapacity) {
            const evicted = this.#rollbackRing.shift();
            if (evicted && !this.#rollbackHeadMemShared) {
                this.#bridge.releaseResourceSnapshot(evicted.bridgeResources);
            }
            if (this.#rollbackRing.length > 0) {
                this.#rollbackRing[0]!.reversePatch = null;
            } else {
                this.#rollbackHeadMem = null;
                this.#rollbackHeadMemShared = false;
            }
        }
    }

    #requireReady(): { vm: WasmDetVmInstance; binding: DetVmWasmBinding } {
        if (!this.#vm || !this.#binding) {
            throw new Error(
                "Deterministic VM not initialized. Call configureDeterminism() and loadSwf() first.",
            );
        }
        return { vm: this.#vm, binding: this.#binding };
    }

    #assertNotDestroyed(): void {
        if (this.#destroyed) {
            throw new Error("DeterministicController has been destroyed.");
        }
    }

    #cleanupDestroyedResources(): void {
        if (this.#vm) {
            const prevVm = this.#vm;
            this.#vm = null;
            try {
                prevVm.free();
            } catch {
                // Ignore traps if prior WASM linear memory was corrupted before recovery reboot;
                // the entire WebAssembly.Instance is being discarded immediately below.
            }
        }
        this.#binding = null;
        this.#releaseJsModuleSlot();
        this.#baselineT0 = null;
        this.#bridgeResourcesT0 = null;
        this.#clearRollbackRing();
        this.#rollbackHeadAltMem = null;
        this.#atomicSnapScratch = null;
        this.#atomicSnapBusy = false;
        this.#materializeScratch = null;
        this.#deltaRawScratch = null;
        this.#recordedCheckpoints = [];
        this.#listeners.clear();
        this.#traceObserver = null;
        this.#fsCommandHandlers = [];
        this.#pendingLiveInputs = [];
        this.#recordedInputsByFrame.clear();
        this.#swfBytes = null;
        this.#movieMetadata = null;
        this.#loadedReplay = null;
        this.#loadedReplayCheckpointDeltas = [];
        this.#replayEventsMap.clear();
        this.#lazyAssetCache.clear();
        this.#lazyAssetFailures.clear();
        this.#inFlightAssetFetches.clear();
        this.#resolvingAssetsPromise = null;
        this.#backgroundAssetResolutionObserver = null;
        this.#pendingRequestsSnapshot = null;
    }

    destroy(): void {
        this.#loadGen++;
        this.#destroyed = true;
        this.stopLiveLoop();
        this.#bridge.destroy();
        // Defer freeing `#vm`, `#baselineT0`, and returning `#jsModuleSlot` to
        // `detVmJsModulePool` until `#inFlightOps === 0` so suspended async ops
        // never hit a wasm-bindgen use-after-free or race on a pooled module.
        if (this.#inFlightOps === 0) {
            this.#cleanupDestroyedResources();
        }
    }
}
