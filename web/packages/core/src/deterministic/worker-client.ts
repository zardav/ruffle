/**
 * Main-thread proxy (`DeterministicWorkerClient`) driving an off-main-thread
 * Dedicated Web Worker running `DeterministicController`.
 *
 * Keeps GPU/Canvas2D presentation (`Rfd2WgpuPresenter` / `CanvasAudioBridge`),
 * WebAudio output, DOM pointer/keyboard input capture, and user-provided
 * `assetResolver` callbacks on the main thread while all WASM VM execution
 * (including multi-second AS3 F0 preloads) runs inside the Worker.
 */

import { currentScriptURL } from "../current-script.js";
import type { MovieMetadata } from "../public/player/movie-metadata.js";
import {
    CanvasAudioBridge,
    type BridgeRemoteOp,
    type BridgeResourceSnapshot,
    type WgpuPresenterLike,
} from "./canvas-bridge.js";
import { resolveCompiledWasmModule } from "./controller.js";
import type {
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
    ReplayPlaybackState,
    RollbackOptions,
    SaveStateOptions,
    StampedReplayEvent,
    StepFrameOptions,
    StepFramesOptions,
    StepUntilContext,
    StepUntilOptions,
    StepUntilPredicate,
    VirtualAssetRequest,
    VirtualAssetResolver,
    VirtualTimeSnapshot,
} from "./types.js";
import {
    createDefaultWorkerSnapshot,
    deserializeWorkerError,
    isReturnBridgePacketRef,
    prepareTransferableUint8Array,
    type MainToWorkerMessage,
    type SerializableDeterminismConfig,
    type WorkerControllerSnapshot,
    type WorkerPortLike,
    type WorkerToMainMessage,
} from "./worker-protocol.js";

const MAX_PENDING_PAUSED_INPUTS = 512;
const MAX_REMOTE_BRIDGE_SNAPSHOTS = 512;

export interface DeterministicWorkerClientOptions {
    /**
     * Optional factory returning a `WorkerPortLike` (primarily for Node.js tests
     * or custom bundler worker loaders).
     */
    workerFactory?: ((workerUrl: string) => WorkerPortLike) | undefined;
}

function toOwnedUint8Array(
    data: Uint8Array | ArrayBuffer | ArrayLike<number>,
): Uint8Array {
    if (data instanceof Uint8Array) {
        const copy = new Uint8Array(data.byteLength);
        copy.set(data);
        return copy;
    }
    if (data instanceof ArrayBuffer) {
        const copy = new Uint8Array(data.byteLength);
        copy.set(new Uint8Array(data));
        return copy;
    }
    return Uint8Array.from(data);
}

function resolveAbsoluteUrl(
    explicitUrl: string | undefined,
    defaultRelative: string,
): string {
    const raw =
        explicitUrl ??
        (currentScriptURL
            ? new URL(defaultRelative, currentScriptURL).href
            : `./${defaultRelative}`);
    if (typeof location !== "undefined") {
        try {
            return new URL(raw, location.href).href;
        } catch {
            return raw;
        }
    }
    return raw;
}

export class DeterministicWorkerClient implements DeterministicPlayerAPI {
    readonly isWorkerMode = true;

    #bridge: CanvasAudioBridge = new CanvasAudioBridge();
    #remoteSnapshots: Map<number, BridgeResourceSnapshot> = new Map();
    #pinnedRemoteSnapshots: Set<number> = new Set();
    #pendingLivePresent: { packet: Uint8Array; playAudio: boolean } | null =
        null;
    #worker: WorkerPortLike | null = null;
    #workerUrlResolved: string | null = null;
    #blobWorkerUrl: string | null = null;
    #workerFactory: ((workerUrl: string) => WorkerPortLike) | undefined;
    #onWorkerMessageBound: ((ev: MessageEvent | ErrorEvent) => void) | null =
        null;
    #onWorkerErrorBound: ((ev: MessageEvent | ErrorEvent) => void) | null =
        null;

    #config: DeterminismConfig | null = null;
    #lastSerializableConfig: SerializableDeterminismConfig | null = null;
    #lastHasResolver = false;
    #precompiledWasmPromise: Promise<{
        module: WebAssembly.Module;
        wasmBuildId?: string | undefined;
    } | null> | null = null;
    #precompiledWasmGen = 0;
    #snapshot: WorkerControllerSnapshot = createDefaultWorkerSnapshot();
    #recordedEvents: StampedReplayEvent[] = [];

    #nextRpcId = 1;
    #pendingRpcs: Map<
        number,
        {
            resolve: (val: unknown) => void;
            reject: (err: Error) => void;
            deferLiveDraw?: boolean | undefined;
        }
    > = new Map();
    #activeRpcCount = 0;

    #pendingLiveInputs: ReplayInputEvent[] = [];
    #rafId: number | null = null;
    #lastRafMs = 0;
    #accumulatorMs = 0;
    #liveStepInFlight = false;
    #recentStepMs: number[] = [];
    #recentRafDtMs: number[] = [];

    #listeners: Map<
        DeterministicEventName,
        Set<DeterministicEventListener<DeterministicEventName>>
    > = new Map();
    #traceObserver: ((message: string) => void) | null = null;
    #fsCommandHandlers: Set<(command: string, args: string) => void> =
        new Set();
    #destroyed = false;

    constructor(options?: DeterministicWorkerClientOptions) {
        this.#workerFactory = options?.workerFactory;
    }

    get metadata(): MovieMetadata | null {
        return this.#snapshot.metadata;
    }

    get isPlaying(): boolean {
        return this.#rafId !== null;
    }

    get volume(): number {
        return this.#bridge.getVolume();
    }

    set volume(value: number) {
        this.#bridge.setVolume(value);
    }

    get frameIndex(): number {
        return this.#snapshot.frameIndex;
    }

    get effectiveFps(): number {
        return this.#snapshot.effectiveFps;
    }

    get stageWidth(): number {
        return this.#snapshot.stageWidth;
    }

    get stageHeight(): number {
        return this.#snapshot.stageHeight;
    }

    get rendererName(): string {
        return this.#bridge.rendererName;
    }

    #assertNotDestroyed(): void {
        if (this.#destroyed) {
            throw new Error("DeterministicWorkerClient has been destroyed.");
        }
    }

    #getAssetResolver(): VirtualAssetResolver | null {
        return (
            this.#config?.assetResolver ?? this.#config?.assetFetcher ?? null
        );
    }

    #isLazyAssetsEnabled(): boolean {
        return Boolean(
            this.#config?.lazyAssets || this.#getAssetResolver() !== null,
        );
    }

    #ensureWorker(): WorkerPortLike {
        this.#assertNotDestroyed();
        if (this.#worker) {
            return this.#worker;
        }
        const resolvedUrl = resolveAbsoluteUrl(
            this.#config?.workerUrl,
            "det-vm/det-vm-worker.js",
        );
        this.#workerUrlResolved = resolvedUrl;

        let worker: WorkerPortLike;
        if (this.#workerFactory) {
            worker = this.#workerFactory(resolvedUrl);
        } else {
            if (typeof Worker === "undefined") {
                throw new Error(
                    "Dedicated Web Workers are not available in this environment.",
                );
            }
            try {
                worker = new Worker(resolvedUrl, { type: "module" });
            } catch {
                // Cross-origin CDN fallback: bootstrap module worker via same-origin Blob URL.
                const blob = new Blob(
                    [`import ${JSON.stringify(resolvedUrl)};`],
                    { type: "text/javascript" },
                );
                const blobUrl = URL.createObjectURL(blob);
                this.#blobWorkerUrl = blobUrl;
                worker = new Worker(blobUrl, { type: "module" });
            }
        }

        const onMessage = (ev: MessageEvent | ErrorEvent): void => {
            if (!("data" in ev) || this.#destroyed) {
                return;
            }
            this.#handleWorkerMessage(ev.data as WorkerToMainMessage);
        };
        const onError = (ev: MessageEvent | ErrorEvent): void => {
            if (this.#destroyed) {
                return;
            }
            const errMsg =
                "message" in ev && typeof ev.message === "string" && ev.message
                    ? ev.message
                    : `Deterministic VM worker error (${this.#workerUrlResolved ?? "worker"})`;
            const err = new Error(errMsg);
            for (const pending of this.#pendingRpcs.values()) {
                pending.reject(err);
            }
            this.#pendingRpcs.clear();
            this.#activeRpcCount = 0;
            this.#liveStepInFlight = false;
            this.#emit("error", { error: err, context: "worker" });
        };

        this.#onWorkerMessageBound = onMessage;
        this.#onWorkerErrorBound = onError;
        worker.addEventListener("message", onMessage);
        worker.addEventListener("error", onError);
        this.#worker = worker;

        if (this.#traceObserver !== null) {
            this.#postNotify("setTraceObserverEnabled", [true]);
        }
        if (this.#fsCommandHandlers.size > 0) {
            this.#postNotify("setFsCommandEnabled", [true]);
        }
        if ((this.#listeners.get("frame")?.size ?? 0) > 0) {
            this.#postNotify("setFrameEventSubscribed", [true]);
        }
        return worker;
    }

    #postNotify(
        method: string,
        args: unknown[] = [],
        transfer?: Transferable[],
    ): void {
        if (this.#destroyed) {
            return;
        }
        const worker = this.#ensureWorker();
        const msg: MainToWorkerMessage = { type: "notify", method, args };
        if (transfer && transfer.length > 0) {
            worker.postMessage(msg, transfer);
        } else {
            worker.postMessage(msg);
        }
    }

    #callRpc<T>(
        method: string,
        args: unknown[] = [],
        transfer?: Transferable[],
        deferLiveDraw: boolean = false,
    ): Promise<T> {
        this.#assertNotDestroyed();
        const worker = this.#ensureWorker();
        const id = this.#nextRpcId++;
        this.#activeRpcCount++;
        return new Promise<T>((resolve, reject) => {
            this.#pendingRpcs.set(id, {
                resolve: resolve as (val: unknown) => void,
                reject,
                deferLiveDraw,
            });
            const msg: MainToWorkerMessage = { type: "rpc", id, method, args };
            try {
                if (transfer && transfer.length > 0) {
                    worker.postMessage(msg, transfer);
                } else {
                    worker.postMessage(msg);
                }
            } catch (err) {
                this.#pendingRpcs.delete(id);
                this.#activeRpcCount = Math.max(0, this.#activeRpcCount - 1);
                reject(err instanceof Error ? err : new Error(String(err)));
            }
        });
    }

    #applySnapshot(snapshot: WorkerControllerSnapshot): void {
        this.#snapshot = snapshot;
        if (snapshot.effectiveFps > 0) {
            this.#bridge.setAudioFps(snapshot.effectiveFps);
        }
        if (snapshot.recordedEvents !== undefined) {
            this.#recordedEvents = snapshot.recordedEvents;
        } else if (
            snapshot.recordedEventsDelta !== undefined &&
            snapshot.recordedEventsDelta.length > 0
        ) {
            const firstDeltaFrame = snapshot.recordedEventsDelta[0]!.frame;
            while (
                this.#recordedEvents.length > 0 &&
                this.#recordedEvents[this.#recordedEvents.length - 1]!.frame >=
                    firstDeltaFrame
            ) {
                this.#recordedEvents.pop();
            }
            for (const ev of snapshot.recordedEventsDelta) {
                this.#recordedEvents.push(ev);
            }
        }
    }

    #flushPendingLivePresent(drawCanvas: boolean): void {
        const pending = this.#pendingLivePresent;
        if (!pending) {
            return;
        }
        this.#pendingLivePresent = null;
        this.#bridge.presentPacket(pending.packet, {
            drawCanvas,
            playAudio: pending.playAudio,
        });
    }

    #replayBridgeOps(ops: BridgeRemoteOp[], deferLiveDraw: boolean = false): void {
        for (const op of ops) {
            switch (op.op) {
                case "clear":
                    // Discards all GPU/Canvas2D resources; any deferred live frame is obsolete.
                    this.#pendingLivePresent = null;
                    this.#remoteSnapshots.clear();
                    this.#pinnedRemoteSnapshots.clear();
                    this.#bridge.clearResources();
                    break;
                case "snapshot": {
                    // Ensure any deferred live packet is both uploaded and presented before
                    // snapshotting resources so we never lose a rendered frame.
                    if (this.#pendingLivePresent !== null) {
                        this.#flushPendingLivePresent(true);
                    }
                    if (
                        this.#remoteSnapshots.size >=
                        MAX_REMOTE_BRIDGE_SNAPSHOTS
                    ) {
                        for (const key of this.#remoteSnapshots.keys()) {
                            if (this.#pinnedRemoteSnapshots.has(key)) {
                                continue;
                            }
                            const evictedSnap = this.#remoteSnapshots.get(key);
                            this.#remoteSnapshots.delete(key);
                            this.#bridge.releaseResourceSnapshot(evictedSnap);
                            break;
                        }
                    }
                    this.#remoteSnapshots.set(
                        op.id,
                        this.#bridge.snapshotResources(),
                    );
                    break;
                }
                case "pinSnapshot": {
                    if (this.#pendingLivePresent !== null) {
                        this.#flushPendingLivePresent(true);
                    }
                    this.#pinnedRemoteSnapshots.add(op.id);
                    const snap = this.#remoteSnapshots.get(op.id);
                    if (snap) {
                        this.#bridge.pinResourceSnapshot(snap);
                    }
                    break;
                }
                case "restore": {
                    // Restoring an earlier resource snapshot supersedes any deferred live frame.
                    this.#pendingLivePresent = null;
                    const snap = this.#remoteSnapshots.get(op.id);
                    if (!snap || !this.#bridge.restoreResources(snap)) {
                        this.#bridge.clearResources();
                        if (!this.#destroyed) {
                            void this.#callRpc<null>("rehydrateResources", [
                                false,
                            ]).catch(() => {});
                        }
                    }
                    break;
                }
                case "releaseSnapshot": {
                    if (this.#pendingLivePresent !== null) {
                        this.#flushPendingLivePresent(true);
                    }
                    this.#pinnedRemoteSnapshots.delete(op.id);
                    const snap = this.#remoteSnapshots.get(op.id);
                    if (snap) {
                        this.#remoteSnapshots.delete(op.id);
                        this.#bridge.releaseResourceSnapshot(snap);
                    }
                    break;
                }
                case "present":
                    if (
                        deferLiveDraw &&
                        op.drawCanvas &&
                        this.#rafId !== null
                    ) {
                        // A newer draw-enabled live frame supersedes any prior deferred frame:
                        // upload the older packet's dirty resources/audio without a redundant draw.
                        if (this.#pendingLivePresent !== null) {
                            this.#flushPendingLivePresent(false);
                        }
                        this.#pendingLivePresent = {
                            packet: op.packet,
                            playAudio: op.playAudio,
                        };
                    } else {
                        if (this.#pendingLivePresent !== null) {
                            // If this non-deferred packet will draw, skip redundant draw on the
                            // superseded deferred packet; otherwise preserve the visual draw.
                            this.#flushPendingLivePresent(!op.drawCanvas);
                        }
                        this.#bridge.presentPacket(op.packet, {
                            drawCanvas: op.drawCanvas,
                            playAudio: op.playAudio,
                        });
                    }
                    break;
                case "rePresentLast":
                    if (this.#pendingLivePresent !== null) {
                        this.#flushPendingLivePresent(true);
                    }
                    this.#bridge.rePresentLastPacket();
                    break;
                case "resetAudio":
                    // Audio reset must not drop a deferred visual frame, but mute stale pre-reset PCM.
                    if (this.#pendingLivePresent !== null) {
                        this.#pendingLivePresent.playAudio = false;
                    }
                    this.#bridge.resetAudio();
                    break;
                case "syncVirtualKeyboard":
                    // Virtual keyboard DOM sync is emitted right after every drawn live frame;
                    // it does not touch canvas/GPU state and must NOT flush `#pendingLivePresent`.
                    this.#bridge.syncVirtualKeyboard(op.open, op.seq);
                    break;
            }
        }
    }

    #handleWorkerMessage(msg: WorkerToMainMessage): void {
        if (!msg || typeof msg !== "object") {
            return;
        }
        switch (msg.type) {
            case "reply": {
                const pending = this.#pendingRpcs.get(msg.id);
                this.#replayBridgeOps(
                    msg.bridgeOps,
                    pending?.deferLiveDraw === true,
                );
                if (msg.snapshot) {
                    this.#applySnapshot(msg.snapshot);
                }
                if (!pending) {
                    return;
                }
                this.#pendingRpcs.delete(msg.id);
                this.#activeRpcCount = Math.max(0, this.#activeRpcCount - 1);
                if (msg.ok) {
                    let unwrapped = msg.result;
                    if (isReturnBridgePacketRef(unwrapped)) {
                        const op =
                            msg.bridgeOps[
                                unwrapped.__ruffleReturnBridgePacketIndex
                            ];
                        unwrapped =
                            op && op.op === "present" ? op.packet : null;
                    }
                    pending.resolve(unwrapped);
                } else {
                    pending.reject(deserializeWorkerError(msg.error));
                }
                break;
            }
            case "bridgeOps": {
                this.#replayBridgeOps(msg.bridgeOps);
                if (msg.snapshot) {
                    this.#applySnapshot(msg.snapshot);
                }
                break;
            }
            case "event": {
                if (msg.snapshot) {
                    this.#applySnapshot(msg.snapshot);
                }
                if (msg.name === "replayEnd") {
                    this.stopLiveLoop();
                }
                if (msg.name === "error") {
                    const raw = msg.payload as {
                        error: unknown;
                        context: string;
                    };
                    const errObj =
                        raw &&
                        typeof raw.error === "object" &&
                        raw.error !== null &&
                        "message" in raw.error
                            ? deserializeWorkerError(
                                  raw.error as {
                                      name: string;
                                      message: string;
                                      stack?: string;
                                  },
                              )
                            : raw?.error;
                    this.#emit("error", {
                        error: errObj,
                        context: raw?.context ?? "worker",
                    });
                } else {
                    this.#emit(
                        msg.name,
                        msg.payload as DeterministicEventMap[typeof msg.name],
                    );
                }
                break;
            }
            case "trace": {
                if (this.#traceObserver) {
                    try {
                        this.#traceObserver(msg.message);
                    } catch {
                        // Isolate user observer failures
                    }
                }
                break;
            }
            case "fsCommand": {
                for (const handler of this.#fsCommandHandlers) {
                    try {
                        handler(msg.command, msg.args);
                    } catch {
                        // Isolate user handler failures
                    }
                }
                break;
            }
            case "resolveAsset": {
                void this.#handleResolveAssetRequest(
                    msg.callId,
                    msg.url,
                    msg.request,
                );
                break;
            }
        }
    }

    async #handleResolveAssetRequest(
        callId: number,
        url: string,
        request: VirtualAssetRequest,
    ): Promise<void> {
        const resolver = this.#getAssetResolver();
        const sendResult = (
            reply: Extract<MainToWorkerMessage, { type: "resolveAssetResult" }>,
            transfer?: Transferable[],
        ): void => {
            if (this.#destroyed || !this.#worker) {
                return;
            }
            if (transfer && transfer.length > 0) {
                this.#worker.postMessage(reply, transfer);
            } else {
                this.#worker.postMessage(reply);
            }
        };

        if (!resolver) {
            sendResult({
                type: "resolveAssetResult",
                callId,
                ok: true,
                result: null,
            });
            return;
        }
        try {
            const resolved = await resolver(url, request);
            if (this.#destroyed) {
                return;
            }
            if (resolved === null || resolved === undefined) {
                sendResult({
                    type: "resolveAssetResult",
                    callId,
                    ok: true,
                    result: null,
                });
                return;
            }
            let bytes: Uint8Array;
            let finalUrl: string | undefined;
            if (
                resolved instanceof Uint8Array ||
                resolved instanceof ArrayBuffer
            ) {
                bytes = toOwnedUint8Array(resolved);
            } else if (
                typeof resolved === "object" &&
                "data" in resolved &&
                resolved.data !== undefined
            ) {
                bytes = toOwnedUint8Array(resolved.data);
                if (typeof resolved.url === "string" && resolved.url !== "") {
                    finalUrl = resolved.url;
                }
            } else {
                bytes = toOwnedUint8Array(resolved as ArrayLike<number>);
            }
            const seen = new Set<ArrayBuffer>();
            const transfer: Transferable[] = [];
            const wireBytes = prepareTransferableUint8Array(
                bytes,
                seen,
                transfer,
            );
            sendResult(
                {
                    type: "resolveAssetResult",
                    callId,
                    ok: true,
                    result: {
                        data: wireBytes,
                        ...(finalUrl !== undefined ? { url: finalUrl } : {}),
                    },
                },
                transfer,
            );
        } catch (err) {
            sendResult({
                type: "resolveAssetResult",
                callId,
                ok: false,
                error: err instanceof Error ? err.message : String(err),
            });
        }
    }

    #emit<K extends DeterministicEventName>(
        event: K,
        payload: DeterministicEventMap[K],
    ): void {
        const set = this.#listeners.get(event);
        if (!set || set.size === 0) {
            return;
        }
        for (const listener of [...set]) {
            try {
                (listener as DeterministicEventListener<K>)(payload);
            } catch {
                // Isolate listener exceptions
            }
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
        const wasEmpty = set.size === 0;
        set.add(
            listener as DeterministicEventListener<DeterministicEventName>,
        );
        if (event === "frame" && wasEmpty && this.#worker) {
            this.#postNotify("setFrameEventSubscribed", [true]);
        }
        return () => this.off(event, listener);
    }

    off<K extends DeterministicEventName>(
        event: K,
        listener: DeterministicEventListener<K>,
    ): void {
        const set = this.#listeners.get(event);
        if (!set) {
            return;
        }
        set.delete(
            listener as DeterministicEventListener<DeterministicEventName>,
        );
        if (event === "frame" && set.size === 0 && this.#worker) {
            this.#postNotify("setFrameEventSubscribed", [false]);
        }
    }

    setTraceObserver(observer: ((message: string) => void) | null): void {
        this.#traceObserver = observer;
        if (this.#worker) {
            this.#postNotify("setTraceObserverEnabled", [observer !== null]);
        }
    }

    addFSCommandHandler(
        handler: (command: string, args: string) => void,
    ): void {
        const wasEmpty = this.#fsCommandHandlers.size === 0;
        this.#fsCommandHandlers.add(handler);
        if (wasEmpty && this.#worker) {
            this.#postNotify("setFsCommandEnabled", [true]);
        }
    }

    removeFSCommandHandler(
        handler: (command: string, args: string) => void,
    ): void {
        this.#fsCommandHandlers.delete(handler);
    }

    setTransparent(transparent: boolean): void {
        this.#bridge.setTransparent(transparent);
    }

    async prewarm(): Promise<void> {
        if (this.#destroyed) {
            return;
        }
        if (this.#precompiledWasmPromise) {
            await this.#precompiledWasmPromise;
        } else {
            await this.#callRpc<null>("prewarm").catch(() => null);
        }
    }

    attachCanvas(
        canvas: HTMLCanvasElement,
        virtualKeyboard?: HTMLInputElement | null,
        gpuPresenter?: WgpuPresenterLike | null,
    ): void {
        this.#bridge.attachCanvas(
            canvas,
            (ev) => {
                if (
                    this.#snapshot.replayState.loaded &&
                    !this.#snapshot.replayState.takenOver
                ) {
                    return;
                }
                const isPaused = this.#rafId === null;
                if (
                    isPaused &&
                    this.#config?.captureInputsWhilePaused === false
                ) {
                    return;
                }
                const coalesceMove =
                    isPaused || this.#config?.inputCoalescing === "mouse_move";
                if (coalesceMove && ev.kind === "mouse_move") {
                    const last =
                        this.#pendingLiveInputs[
                            this.#pendingLiveInputs.length - 1
                        ];
                    if (last && last.kind === "mouse_move") {
                        this.#pendingLiveInputs[
                            this.#pendingLiveInputs.length - 1
                        ] = ev;
                        return;
                    }
                }
                if (
                    isPaused &&
                    this.#pendingLiveInputs.length >= MAX_PENDING_PAUSED_INPUTS
                ) {
                    this.#pendingLiveInputs.shift();
                }
                this.#pendingLiveInputs.push(ev);
            },
            virtualKeyboard,
            gpuPresenter,
        );
    }

    configureDeterminism(config: DeterminismConfig): void {
        this.#assertNotDestroyed();
        this.#config = { ...config };
        const hasResolver = this.#getAssetResolver() !== null;
        const resolvedDetVmModuleUrl = resolveAbsoluteUrl(
            config.detVmModuleUrl,
            "det-vm/ruffle_det_vm.js",
        );

        const serializable: SerializableDeterminismConfig = {
            seed: config.seed,
            startEpochMs: config.startEpochMs,
            detVmModuleUrl: resolvedDetVmModuleUrl,
            ...(config.fixedFps !== undefined
                ? { fixedFps: config.fixedFps }
                : {}),
            ...(config.detVmWasmSource !== undefined
                ? {
                      detVmWasmSource:
                          config.detVmWasmSource instanceof ArrayBuffer
                              ? config.detVmWasmSource.slice(0)
                              : config.detVmWasmSource,
                  }
                : {}),
            ...(config.detVmWasmBuildId !== undefined
                ? { detVmWasmBuildId: config.detVmWasmBuildId }
                : {}),
            ...(config.ruffleCommit !== undefined
                ? { ruffleCommit: config.ruffleCommit }
                : {}),
            ...(config.checkpointIntervalFrames !== undefined
                ? { checkpointIntervalFrames: config.checkpointIntervalFrames }
                : {}),
            ...(config.maxRecordedCheckpoints !== undefined
                ? { maxRecordedCheckpoints: config.maxRecordedCheckpoints }
                : {}),
            ...(config.rollbackSnapshotInterval !== undefined
                ? { rollbackSnapshotInterval: config.rollbackSnapshotInterval }
                : {}),
            ...(config.virtualAssets !== undefined
                ? { virtualAssets: config.virtualAssets }
                : {}),
            ...(config.lazyAssets !== undefined
                ? { lazyAssets: config.lazyAssets }
                : {}),
            ...(config.replayMetadata !== undefined
                ? { replayMetadata: config.replayMetadata }
                : {}),
            ...(config.swfUrl !== undefined ? { swfUrl: config.swfUrl } : {}),
            ...(config.baseUrl !== undefined
                ? { baseUrl: config.baseUrl }
                : {}),
            ...(config.timezoneOffsetSecs !== undefined
                ? { timezoneOffsetSecs: config.timezoneOffsetSecs }
                : {}),
            ...(config.maxTimeoutChecks !== undefined
                ? { maxTimeoutChecks: config.maxTimeoutChecks }
                : {}),
            ...(config.parameters !== undefined
                ? { parameters: config.parameters }
                : {}),
            ...(config.initialSols !== undefined
                ? { initialSols: config.initialSols }
                : {}),
            ...(config.inputCoalescing !== undefined
                ? { inputCoalescing: config.inputCoalescing }
                : {}),
            ...(config.captureInputsWhilePaused !== undefined
                ? { captureInputsWhilePaused: config.captureInputsWhilePaused }
                : {}),
        };
        this.#lastSerializableConfig = serializable;
        this.#lastHasResolver = hasResolver;
        this.#precompiledWasmGen++;
        this.#precompiledWasmPromise = null;

        const alreadyCompiledModule =
            typeof WebAssembly !== "undefined" &&
            config.detVmWasmSource instanceof WebAssembly.Module;
        const canPrecompileOnMain =
            !alreadyCompiledModule &&
            !config.wasmLoader &&
            typeof WebAssembly !== "undefined" &&
            typeof WebAssembly.compile === "function" &&
            (config.detVmWasmSource instanceof ArrayBuffer ||
                config.detVmWasmSource instanceof Uint8Array ||
                (typeof window !== "undefined" && typeof fetch === "function"));
        if (canPrecompileOnMain) {
            this.#precompiledWasmPromise = resolveCompiledWasmModule(
                resolvedDetVmModuleUrl,
                config.detVmWasmSource,
            ).catch(() => null);
        }

        this.#postNotify("configureDeterminism", [serializable, hasResolver]);
    }

    async loadSwf(
        swfBytes: Uint8Array,
        swfUrl: string = "",
        initialSols: Array<[string, number[]]> = [],
        parameters?: DeterminismConfig["parameters"] | null,
        baseUrl: string = "",
    ): Promise<void> {
        this.#assertNotDestroyed();
        this.stopLiveLoop();
        this.#pendingLiveInputs = [];
        this.#bridge.clearHeldInputs();
        this.#pendingLivePresent = null;
        this.#remoteSnapshots.clear();
        this.#pinnedRemoteSnapshots.clear();
        this.#bridge.resetAudio();

        if (this.#precompiledWasmPromise && this.#lastSerializableConfig) {
            const gen = this.#precompiledWasmGen;
            const compiled = await this.#precompiledWasmPromise;
            if (
                !this.#destroyed &&
                compiled &&
                gen === this.#precompiledWasmGen &&
                this.#lastSerializableConfig
            ) {
                const updated: SerializableDeterminismConfig = {
                    ...this.#lastSerializableConfig,
                    detVmWasmSource: compiled.module,
                    ...(compiled.wasmBuildId !== undefined &&
                    this.#lastSerializableConfig.detVmWasmBuildId === undefined
                        ? { detVmWasmBuildId: compiled.wasmBuildId }
                        : {}),
                };
                try {
                    this.#postNotify("configureDeterminism", [
                        updated,
                        this.#lastHasResolver,
                    ]);
                    this.#lastSerializableConfig = updated;
                } catch {
                    // Fallback: worker will fetch/compile detVmWasmSource directly
                }
            }
            this.#precompiledWasmPromise = null;
        }

        const seen = new Set<ArrayBuffer>();
        const transfer: Transferable[] = [];
        const ownedSwf = prepareTransferableUint8Array(
            toOwnedUint8Array(swfBytes),
            seen,
            transfer,
        );
        const serializedParams =
            parameters instanceof URLSearchParams
                ? parameters.toString()
                : (parameters ?? undefined);
        await this.#callRpc<null>(
            "loadSwf",
            [ownedSwf, swfUrl, initialSols, serializedParams, baseUrl],
            transfer,
        );
    }

    captureBaseline(): void {
        this.#assertNotDestroyed();
        this.#postNotify("captureBaseline");
    }

    stepFrame(
        _inputs?: ReplayInputEvent[],
        _options?: StepFrameOptions,
    ): Uint8Array | null {
        throw new Error(
            "Synchronous stepFrame() is not supported when worker: true; use stepFrameAsync() instead.",
        );
    }

    async stepFrameAsync(
        inputs?: ReplayInputEvent[],
        options?: StepFrameOptions,
    ): Promise<Uint8Array | null> {
        this.#assertNotDestroyed();
        let frameInputs: ReplayInputEvent[];
        if (inputs !== undefined) {
            frameInputs = inputs;
        } else {
            frameInputs = this.#pendingLiveInputs;
            this.#pendingLiveInputs = [];
        }
        return await this.#callRpc<Uint8Array | null>("stepFrameAsync", [
            frameInputs,
            options,
        ]);
    }

    stepFrames(_count: number, _options?: StepFramesOptions): number {
        throw new Error(
            "Synchronous stepFrames() is not supported when worker: true; use stepUntilAsync() or stepFrameAsync() instead.",
        );
    }

    stepUntil(
        _targetOrPredicate: number | StepUntilPredicate,
        _options?: StepUntilOptions,
    ): number {
        throw new Error(
            "Synchronous stepUntil() is not supported when worker: true; use stepUntilAsync() instead.",
        );
    }

    async stepUntilAsync(
        targetOrPredicate: number | StepUntilPredicate,
        options?: StepUntilOptions,
    ): Promise<number> {
        this.#assertNotDestroyed();
        if (typeof targetOrPredicate === "number") {
            return await this.#callRpc<number>("stepUntilAsync", [
                targetOrPredicate,
                options,
            ]);
        }
        const maxFrames = options?.maxFrames ?? 100_000;
        const renderLastOnly = options?.renderLastOnly ?? true;
        const playAudio = options?.playAudio ?? false;
        const makeCtx = (): StepUntilContext => {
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
        while (stepped < maxFrames && !this.#destroyed) {
            await this.stepFrameAsync([], {
                render: !renderLastOnly,
                playAudio,
            });
            stepped++;
            if (targetOrPredicate(makeCtx())) {
                break;
            }
        }
        if (renderLastOnly && stepped > 0 && !this.#destroyed) {
            // Re-present current frame via zero-side-effect sync if needed
            await this.#callRpc<null>("syncSnapshot");
        }
        return this.frameIndex;
    }

    hasAssetResolver(): boolean {
        return this.#getAssetResolver() !== null;
    }

    hasPendingAssetRequests(): boolean {
        return this.#snapshot.hasPendingAssetRequests;
    }

    getPendingAssetRequests(): VirtualAssetRequest[] {
        return this.#snapshot.pendingAssetRequests.map((r) => ({ ...r }));
    }

    async resolvePendingAssets(): Promise<number> {
        this.#assertNotDestroyed();
        return await this.#callRpc<number>("resolvePendingAssets");
    }

    provideVirtualAsset(
        url: string,
        data: Uint8Array | ArrayBuffer | ArrayLike<number>,
        finalUrl?: string,
    ): void {
        this.#assertNotDestroyed();
        const seen = new Set<ArrayBuffer>();
        const transfer: Transferable[] = [];
        const owned = prepareTransferableUint8Array(
            toOwnedUint8Array(data),
            seen,
            transfer,
        );
        this.#postNotify("provideVirtualAsset", [url, owned, finalUrl], transfer);
        // Refresh mirrored pending-asset flags so live play() resumes promptly.
        void this.#callRpc<null>("syncSnapshot").catch(() => {});
    }

    failVirtualAsset(url: string, errorMessage?: string): void {
        this.#assertNotDestroyed();
        this.#postNotify("failVirtualAsset", [url, errorMessage]);
        void this.#callRpc<null>("syncSnapshot").catch(() => {});
    }

    async saveStateDelta(options?: SaveStateOptions): Promise<Uint8Array> {
        this.#assertNotDestroyed();
        return await this.#callRpc<Uint8Array>("saveStateDelta", [options]);
    }

    async loadStateDelta(blob: Uint8Array): Promise<LoadStateResult> {
        this.#assertNotDestroyed();
        this.stopLiveLoop();
        this.#pendingLiveInputs = [];
        this.#bridge.clearHeldInputs();
        const seen = new Set<ArrayBuffer>();
        const transfer: Transferable[] = [];
        const owned = prepareTransferableUint8Array(
            toOwnedUint8Array(blob),
            seen,
            transfer,
        );
        return await this.#callRpc<LoadStateResult>(
            "loadStateDelta",
            [owned],
            transfer,
        );
    }

    getStateHash(): string {
        return this.#snapshot.stateHash;
    }

    getLogicalStateHash(): string {
        return this.#snapshot.logicalStateHash;
    }

    getFrameIndex(): number {
        return this.#snapshot.frameIndex;
    }

    captureReplayCheckpoint(): void {
        this.#assertNotDestroyed();
        this.#postNotify("captureReplayCheckpoint");
    }

    async exportReplay(options?: ExportReplayOptions): Promise<Uint8Array> {
        this.#assertNotDestroyed();
        return await this.#callRpc<Uint8Array>("exportReplay", [options]);
    }

    async loadReplay(blob: Uint8Array): Promise<ReplayHeader> {
        this.#assertNotDestroyed();
        this.stopLiveLoop();
        this.#pendingLiveInputs = [];
        this.#bridge.clearHeldInputs();
        const seen = new Set<ArrayBuffer>();
        const transfer: Transferable[] = [];
        const owned = prepareTransferableUint8Array(
            toOwnedUint8Array(blob),
            seen,
            transfer,
        );
        return await this.#callRpc<ReplayHeader>(
            "loadReplay",
            [owned],
            transfer,
        );
    }

    playReplay(): void {
        this.#assertNotDestroyed();
        this.#snapshot = {
            ...this.#snapshot,
            replayState: { ...this.#snapshot.replayState, playing: true },
        };
        this.#postNotify("playReplay");
        this.startLiveLoop();
    }

    pauseReplay(): void {
        this.#assertNotDestroyed();
        this.#snapshot = {
            ...this.#snapshot,
            replayState: { ...this.#snapshot.replayState, playing: false },
        };
        this.#postNotify("pauseReplay");
        this.stopLiveLoop();
    }

    setReplaySpeed(speed: number): void {
        this.#assertNotDestroyed();
        if (!Number.isFinite(speed) || speed <= 0) {
            return;
        }
        const clamped = Math.min(32, Math.max(0.125, speed));
        this.#snapshot = {
            ...this.#snapshot,
            replayState: { ...this.#snapshot.replayState, speed: clamped },
        };
        this.#postNotify("setReplaySpeed", [clamped]);
    }

    setPlaybackSpeed(speed: number): void {
        this.#assertNotDestroyed();
        if (!Number.isFinite(speed) || speed <= 0) {
            return;
        }
        const clamped = Math.min(32, Math.max(0.125, speed));
        this.#snapshot = {
            ...this.#snapshot,
            playbackSpeed: clamped,
        };
        this.#postNotify("setPlaybackSpeed", [clamped]);
    }

    getPlaybackSpeed(): number {
        return this.#snapshot.playbackSpeed;
    }

    async seekReplay(targetFrame: number): Promise<void> {
        this.#assertNotDestroyed();
        this.#bridge.clearHeldInputs();
        await this.#callRpc<null>("seekReplay", [targetFrame]);
    }

    takeOverReplay(): void {
        this.#assertNotDestroyed();
        this.#snapshot = {
            ...this.#snapshot,
            replayState: {
                ...this.#snapshot.replayState,
                playing: false,
                takenOver: true,
            },
        };
        this.#postNotify("takeOverReplay");
    }

    getReplayState(): ReplayPlaybackState {
        return { ...this.#snapshot.replayState };
    }

    play(): void {
        if (
            this.#snapshot.replayState.loaded &&
            !this.#snapshot.replayState.takenOver
        ) {
            this.playReplay();
        } else {
            this.startLiveLoop();
        }
    }

    pause(): void {
        if (
            this.#snapshot.replayState.loaded &&
            !this.#snapshot.replayState.takenOver
        ) {
            this.pauseReplay();
        } else {
            this.stopLiveLoop();
        }
    }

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
                this.#pendingLivePresent = null;
                this.#rafId = null;
                return;
            }

            // Flush any worker-rendered live frame packet right on the vsync rAF boundary.
            if (this.#pendingLivePresent !== null) {
                this.#flushPendingLivePresent(true);
            }

            const nonLiveRpcCount = Math.max(
                0,
                this.#activeRpcCount - (this.#liveStepInFlight ? 1 : 0),
            );
            if (
                nonLiveRpcCount > 0 ||
                (this.#isLazyAssetsEnabled() &&
                    this.#snapshot.hasPendingAssetRequests)
            ) {
                this.#accumulatorMs = 0;
                this.#rafId = requestAnimationFrame(tick);
                return;
            }

            if (this.#snapshot.ready) {
                const frameMs = 1000 / Math.max(1, this.#snapshot.effectiveFps);
                const isReplayActive = Boolean(
                    this.#snapshot.replayState.loaded &&
                        this.#snapshot.replayState.playing &&
                        !this.#snapshot.replayState.takenOver,
                );
                const speed = isReplayActive
                    ? this.#snapshot.replayState.speed
                    : this.#snapshot.playbackSpeed;
                if (dt > 0) {
                    this.#recentRafDtMs.push(dt);
                    if (this.#recentRafDtMs.length > 10) {
                        this.#recentRafDtMs.shift();
                    }
                }
                const scaledDt = dt * speed;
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
                // Preserve elapsed wall-clock debt while a live worker tick is in flight
                // instead of wiping `#accumulatorMs = 0` (which caused slow-motion stutter
                // whenever a worker step overlapped an rAF boundary).
                if (this.#liveStepInFlight) {
                    this.#accumulatorMs = Math.min(
                        frameMs * maxSteps,
                        this.#accumulatorMs + scaledDt,
                    );
                    this.#rafId = requestAnimationFrame(tick);
                    return;
                }
                this.#accumulatorMs += scaledDt;
                const earlyFrameTolerance = Math.max(
                    0,
                    Math.min(scaledDt, frameMs) * 0.5,
                );

                let steps = 0;
                while (
                    this.#accumulatorMs + earlyFrameTolerance >= frameMs &&
                    steps < maxSteps
                ) {
                    this.#accumulatorMs -= frameMs;
                    steps++;
                }
                if (steps >= maxSteps && this.#accumulatorMs >= frameMs) {
                    this.#accumulatorMs = 0;
                }

                if (steps > 0) {
                    const playAudio = Math.abs(speed - 1) < 1e-6;
                    const liveInputs =
                        this.#snapshot.replayState.loaded &&
                        !this.#snapshot.replayState.takenOver
                            ? []
                            : this.#pendingLiveInputs;
                    if (
                        !this.#snapshot.replayState.loaded ||
                        this.#snapshot.replayState.takenOver
                    ) {
                        this.#pendingLiveInputs = [];
                    }
                    this.#liveStepInFlight = true;
                    // det-allow: host rAF pacing measurement only (never enters VM state)
                    const rpcStartMs = performance.now();
                    const dispatchedSteps = steps;
                    void this.#callRpc<{
                        stepped: number;
                        replayEnded: boolean;
                        triggeredAssetResolution: boolean;
                    }>("stepLiveTick", [liveInputs, steps, playAudio], undefined, true)
                        .then((res) => {
                            // det-allow: host rAF pacing measurement only (never enters VM state)
                            const rpcEndMs = performance.now();
                            const perStepMs =
                                Math.max(0, rpcEndMs - rpcStartMs) /
                                Math.max(1, dispatchedSteps);
                            this.#recentStepMs.push(perStepMs);
                            if (this.#recentStepMs.length > 10) {
                                this.#recentStepMs.shift();
                            }
                            if (res.triggeredAssetResolution) {
                                this.#accumulatorMs = 0;
                            }
                            if (res.replayEnded) {
                                this.stopLiveLoop();
                            }
                        })
                        .catch((err) => {
                            if (!this.#destroyed) {
                                this.#emit("error", {
                                    error: err,
                                    context: "liveLoop",
                                });
                            }
                        })
                        .finally(() => {
                            this.#liveStepInFlight = false;
                        });
                }
            }

            if (this.#rafId !== null) {
                this.#rafId = requestAnimationFrame(tick);
            }
        };

        this.#rafId = requestAnimationFrame(tick);
    }

    stopLiveLoop(): void {
        if (this.#rafId !== null) {
            if (typeof cancelAnimationFrame !== "undefined") {
                cancelAnimationFrame(this.#rafId);
            }
            this.#rafId = null;
        }
        if (this.#pendingLivePresent !== null) {
            this.#flushPendingLivePresent(true);
        }
        this.#bridge.releaseAllInputs();
        this.#bridge.resetAudio();
        if (!this.#destroyed && this.#snapshot.ready) {
            // Refresh heavy stats (stateHash / dirtyPageCount) after pausing large-heap games.
            void this.#callRpc<null>("syncSnapshot").catch(() => {});
        }
    }

    enableRollbackBuffer(
        capacityFrames?: number,
        snapshotInterval?: number,
    ): void {
        this.#assertNotDestroyed();
        this.#postNotify("enableRollbackBuffer", [
            capacityFrames,
            snapshotInterval,
        ]);
    }

    async rollbackAndResimulate(
        targetFrame: number,
        correctedInputs:
            | Map<number, ReplayInputEvent[]>
            | Record<number, ReplayInputEvent[]>,
        options?: RollbackOptions,
    ): Promise<void> {
        this.#assertNotDestroyed();
        await this.#callRpc<null>("rollbackAndResimulate", [
            targetFrame,
            correctedInputs,
            options,
        ]);
    }

    async exportSols(): Promise<Array<[string, Uint8Array]>> {
        this.#assertNotDestroyed();
        return await this.#callRpc<Array<[string, Uint8Array]>>("exportSols");
    }

    async importSols(
        sols: Array<[string, Uint8Array | number[]]>,
        options?: ImportSolsOptions,
    ): Promise<void> {
        this.#assertNotDestroyed();
        const seen = new Set<ArrayBuffer>();
        const transfer: Transferable[] = [];
        const owned = sols.map(([name, data]): [string, Uint8Array] => [
            name,
            prepareTransferableUint8Array(
                toOwnedUint8Array(data),
                seen,
                transfer,
            ),
        ]);
        await this.#callRpc<null>("importSols", [owned, options], transfer);
    }

    async renderFrameRgba(): Promise<FrameRgbaResult> {
        this.#assertNotDestroyed();
        return await this.#callRpc<FrameRgbaResult>("renderFrameRgba");
    }

    releaseAllInputs(): void {
        this.#bridge.releaseAllInputs();
    }

    getHeldInputs(): HeldInputsSnapshot {
        return this.#bridge.getHeldInputs();
    }

    async rewindFrames(frames: number): Promise<number> {
        this.#assertNotDestroyed();
        return await this.#callRpc<number>("rewindFrames", [frames]);
    }

    async seekLiveFrame(targetFrame: number): Promise<number> {
        this.#assertNotDestroyed();
        return await this.#callRpc<number>("seekLiveFrame", [targetFrame]);
    }

    getLastFrameDigests(): FrameDigests | null {
        return this.#bridge.getLastFrameDigests();
    }

    getRecordedEvents(
        fromFrame?: number,
        toFrame?: number,
    ): StampedReplayEvent[] {
        const minF = fromFrame ?? 0;
        const maxF = toFrame ?? Number.MAX_SAFE_INTEGER;
        return this.#recordedEvents.filter(
            (ev) => ev.frame >= minF && ev.frame <= maxF,
        );
    }

    getMemoryStats(): DeterministicMemoryStats {
        return { ...this.#snapshot.memoryStats };
    }

    getVirtualTimeMs(): VirtualTimeSnapshot {
        return { ...this.#snapshot.virtualTime };
    }

    didLastFrameHitOpLimit(): boolean {
        return this.#snapshot.didLastFrameHitOpLimit;
    }

    destroy(): void {
        if (this.#destroyed) {
            return;
        }
        this.#destroyed = true;
        if (this.#rafId !== null) {
            if (typeof cancelAnimationFrame !== "undefined") {
                cancelAnimationFrame(this.#rafId);
            }
            this.#rafId = null;
        }
        const destroyErr = new Error(
            "DeterministicWorkerClient has been destroyed.",
        );
        for (const pending of this.#pendingRpcs.values()) {
            pending.reject(destroyErr);
        }
        this.#pendingRpcs.clear();
        this.#activeRpcCount = 0;
        this.#liveStepInFlight = false;
        this.#pendingLivePresent = null;
        this.#pendingLiveInputs = [];
        this.#remoteSnapshots.clear();
        this.#pinnedRemoteSnapshots.clear();

        if (this.#worker) {
            try {
                this.#worker.postMessage({
                    type: "notify",
                    method: "destroy",
                    args: [],
                } satisfies MainToWorkerMessage);
            } catch {
                // Ignore if worker already terminated
            }
            if (this.#onWorkerMessageBound) {
                this.#worker.removeEventListener(
                    "message",
                    this.#onWorkerMessageBound,
                );
            }
            if (this.#onWorkerErrorBound) {
                this.#worker.removeEventListener(
                    "error",
                    this.#onWorkerErrorBound,
                );
            }
            this.#worker.terminate?.();
            this.#worker = null;
        }
        if (this.#blobWorkerUrl) {
            try {
                URL.revokeObjectURL(this.#blobWorkerUrl);
            } catch {
                // Ignore
            }
            this.#blobWorkerUrl = null;
        }
        this.#listeners.clear();
        this.#fsCommandHandlers.clear();
        this.#traceObserver = null;
        this.#bridge.destroy();
    }
}
