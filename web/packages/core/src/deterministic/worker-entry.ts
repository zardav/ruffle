/**
 * Dedicated Web Worker entry point hosting a real headless `DeterministicController`.
 *
 * All deterministic WASM simulation, AS3/AVM1 execution, 4 KB page-delta save states,
 * replay codecs, rollback ring buffers, and lazy-asset queuing run off the main UI
 * thread inside the Worker. Frame packets (`RFD2` + `CCH1` + `DRT1`) are transferred
 * back to the main thread zero-copy via `Transferable` buffers.
 */

import type { BridgeRemoteOp } from "./canvas-bridge.js";
import { DeterministicController } from "./controller.js";
import type {
    DetVmWasmBinding,
    DeterminismConfig,
    DeterministicEventName,
    ExportReplayOptions,
    ImportSolsOptions,
    ReplayInputEvent,
    RollbackOptions,
    SaveStateOptions,
    StampedReplayEvent,
    StepFrameOptions,
    StepUntilOptions,
    VirtualAssetRequest,
    VirtualAssetResolverResult,
} from "./types.js";
import {
    createDefaultWorkerSnapshot,
    prepareTransferableUint8Array,
    serializeWorkerError,
    type MainToWorkerMessage,
    type ReturnBridgePacketRef,
    type SerializableDeterminismConfig,
    type WorkerControllerSnapshot,
    type WorkerPortLike,
    type WorkerToMainMessage,
} from "./worker-protocol.js";

/**
 * On heaps larger than 64 MiB (e.g. heavy AS3 games like BTD5 at ~418 MiB),
 * live `stepLiveTick` frames skip full linear-memory dirty-page scans to keep
 * steady 60 FPS playback; explicit RPCs (`loadSwf`, `stepFrameAsync`,
 * `saveStateDelta`, `loadStateDelta`, `rollbackAndResimulate`, `syncSnapshot`,
 * etc.) still compute exact `stateHash` and `dirtyPageCount`.
 */
const LIVE_TICK_HEAVY_STATS_HEAP_LIMIT = 64 * 1024 * 1024;

const ALWAYS_FORWARDED_EVENTS: readonly DeterministicEventName[] = [
    "replayEnd",
    "checkpoint",
    "error",
];

export interface DeterministicWorkerHostOptions {
    /** Optional WASM binding loader override (used by Node.js unit tests). */
    wasmLoader?: (() => Promise<DetVmWasmBinding>) | undefined;
}

export function attachDeterministicWorkerHost(
    port: WorkerPortLike,
    options?: DeterministicWorkerHostOptions,
): () => void {
    const controller = new DeterministicController();
    let destroyed = false;
    let pendingBridgeOps: BridgeRemoteOp[] = [];
    let lastSnapshot: WorkerControllerSnapshot = createDefaultWorkerSnapshot();
    let frameEventUnsub: (() => void) | null = null;
    let traceEnabled = false;
    let fsCommandEnabled = false;
    let nextAssetCallId = 1;
    const pendingAssetCalls = new Map<
        number,
        {
            resolve: (val: VirtualAssetResolverResult) => void;
            reject: (err: Error) => void;
        }
    >();

    controller.setRemoteBridgeObserver((op) => {
        pendingBridgeOps.push(op);
    });

    const postToMain = (
        msg: WorkerToMainMessage,
        transfer?: Transferable[],
    ): void => {
        if (destroyed) {
            return;
        }
        if (transfer && transfer.length > 0) {
            port.postMessage(msg, transfer);
        } else {
            port.postMessage(msg);
        }
    };

    const buildSnapshot = (
        opts: {
            includeHeavyStats?: boolean | undefined;
            includeRecordedEvents?: boolean | undefined;
            recordedEventsDelta?: StampedReplayEvent[] | undefined;
            stateHashOverride?: string | undefined;
        } = {},
    ): WorkerControllerSnapshot => {
        const heapBytes = controller.getInternalWasmHeapBytes();
        const ready = heapBytes > 0 || controller.metadata !== null;
        if (!ready) {
            lastSnapshot = {
                ...createDefaultWorkerSnapshot(),
                playbackSpeed: controller.getPlaybackSpeed(),
                replayState: controller.getReplayState(),
            };
            return lastSnapshot;
        }

        const includeHeavyStats = opts.includeHeavyStats ?? true;
        // CRITICAL: Always compute `getStateHash()` FIRST (pure JS xxHash64 over
        // WASM linear memory) before invoking any WASM getter so dead stack bytes
        // stay bit-for-bit identical to non-worker execution.
        let stateHash =
            opts.stateHashOverride !== undefined
                ? opts.stateHashOverride
                : lastSnapshot.stateHash;
        if (includeHeavyStats && opts.stateHashOverride === undefined) {
            try {
                stateHash = controller.getStateHash();
            } catch {
                // Keep last valid hash if VM is mid-transition
            }
        }

        let logicalStateHash = lastSnapshot.logicalStateHash;
        try {
            logicalStateHash = controller.getLogicalStateHash();
        } catch {
            // Keep last valid hash
        }

        const hasPending = controller.hasPendingAssetRequests();
        const pendingAssetRequests = hasPending
            ? controller.getPendingAssetRequests()
            : [];

        const memoryStats = includeHeavyStats
            ? controller.getMemoryStats()
            : {
                  ...lastSnapshot.memoryStats,
                  wasmBytes: heapBytes,
              };

        const snapshot: WorkerControllerSnapshot = {
            ready: true,
            frameIndex: controller.getFrameIndex(),
            effectiveFps: controller.effectiveFps,
            stageWidth: controller.stageWidth,
            stageHeight: controller.stageHeight,
            metadata: controller.metadata,
            stateHash,
            logicalStateHash,
            replayState: controller.getReplayState(),
            playbackSpeed: controller.getPlaybackSpeed(),
            didLastFrameHitOpLimit: controller.didLastFrameHitOpLimit(),
            hasPendingAssetRequests: hasPending,
            pendingAssetRequests,
            virtualTime: controller.getVirtualTimeMs(),
            memoryStats,
            ...(opts.includeRecordedEvents
                ? { recordedEvents: controller.getRecordedEvents() }
                : opts.recordedEventsDelta && opts.recordedEventsDelta.length > 0
                  ? { recordedEventsDelta: opts.recordedEventsDelta }
                  : {}),
        };
        lastSnapshot = snapshot;
        return snapshot;
    };

    const prepareBridgeOpsForTransfer = (
        ops: BridgeRemoteOp[],
        seen: Set<ArrayBuffer>,
        transfer: Transferable[],
    ): BridgeRemoteOp[] => {
        const out: BridgeRemoteOp[] = new Array(ops.length);
        for (let i = 0; i < ops.length; i++) {
            const op = ops[i]!;
            if (op.op === "present") {
                const pkt = prepareTransferableUint8Array(
                    op.packet,
                    seen,
                    transfer,
                );
                out[i] = {
                    op: "present",
                    packet: pkt,
                    drawCanvas: op.drawCanvas,
                    playAudio: op.playAudio,
                };
            } else {
                out[i] = op;
            }
        }
        return out;
    };

    const flushDetachedBridgeOps = (
        includeSnapshot: boolean,
        forcePushSnapshot: boolean = false,
    ): void => {
        if (pendingBridgeOps.length === 0 && !forcePushSnapshot) {
            return;
        }
        const rawOps = pendingBridgeOps;
        pendingBridgeOps = [];
        const seen = new Set<ArrayBuffer>();
        const transfer: Transferable[] = [];
        const bridgeOps = prepareBridgeOpsForTransfer(rawOps, seen, transfer);
        const snapshot =
            includeSnapshot || forcePushSnapshot
                ? buildSnapshot({
                      includeHeavyStats:
                          controller.getInternalWasmHeapBytes() <=
                          LIVE_TICK_HEAVY_STATS_HEAP_LIMIT,
                  })
                : undefined;
        postToMain(
            {
                type: "bridgeOps",
                bridgeOps,
                ...(snapshot !== undefined ? { snapshot } : {}),
            },
            transfer,
        );
    };

    controller.setBackgroundAssetResolutionObserver(() => {
        if (!destroyed) {
            flushDetachedBridgeOps(true, true);
        }
    });

    const unsubs: Array<() => void> = [];
    for (const eventName of ALWAYS_FORWARDED_EVENTS) {
        const unsub = controller.on(eventName, (payload) => {
            if (destroyed) {
                return;
            }
            const checkpointStateHash =
                eventName === "checkpoint" &&
                typeof payload === "object" &&
                payload !== null &&
                "stateHash" in payload &&
                typeof (payload as { stateHash?: unknown }).stateHash === "string"
                    ? (payload as { stateHash: string }).stateHash
                    : undefined;
            const snapshot =
                eventName === "checkpoint"
                    ? buildSnapshot({
                          includeHeavyStats: false,
                          stateHashOverride: checkpointStateHash,
                      })
                    : eventName === "replayEnd"
                      ? buildSnapshot({
                            includeHeavyStats:
                                controller.getInternalWasmHeapBytes() <=
                                LIVE_TICK_HEAVY_STATS_HEAP_LIMIT,
                        })
                      : undefined;
            postToMain({
                type: "event",
                name: eventName,
                payload,
                ...(snapshot !== undefined ? { snapshot } : {}),
            });
        });
        unsubs.push(unsub);
    }

    const requestAssetFromMain = (
        url: string,
        request: VirtualAssetRequest,
    ): Promise<VirtualAssetResolverResult> => {
        if (destroyed) {
            return Promise.reject(
                new Error("Deterministic worker host has been destroyed."),
            );
        }
        const callId = nextAssetCallId++;
        return new Promise<VirtualAssetResolverResult>((resolve, reject) => {
            pendingAssetCalls.set(callId, { resolve, reject });
            postToMain({
                type: "resolveAsset",
                callId,
                url,
                request,
            });
        });
    };

    const applyConfigureDeterminism = (
        cfg: SerializableDeterminismConfig,
        hasMainThreadAssetResolver: boolean,
    ): void => {
        const fullCfg: DeterminismConfig = {
            ...cfg,
            ...(options?.wasmLoader !== undefined
                ? { wasmLoader: options.wasmLoader }
                : {}),
            ...(hasMainThreadAssetResolver
                ? { assetResolver: requestAssetFromMain }
                : {}),
        };
        controller.configureDeterminism(fullCfg);
    };

    const handleNotify = (method: string, args: unknown[]): void => {
        switch (method) {
            case "configureDeterminism": {
                applyConfigureDeterminism(
                    args[0] as SerializableDeterminismConfig,
                    Boolean(args[1]),
                );
                break;
            }
            case "captureBaseline":
                controller.captureBaseline();
                break;
            case "captureReplayCheckpoint":
                controller.captureReplayCheckpoint();
                break;
            case "enableRollbackBuffer":
                controller.enableRollbackBuffer(
                    args[0] as number | undefined,
                    args[1] as number | undefined,
                );
                break;
            case "setPlaybackSpeed":
                controller.setPlaybackSpeed(args[0] as number);
                break;
            case "setReplaySpeed":
                controller.setReplaySpeed(args[0] as number);
                break;
            case "playReplay":
                controller.playReplay();
                break;
            case "pauseReplay":
                controller.pauseReplay();
                break;
            case "takeOverReplay":
                controller.takeOverReplay();
                break;
            case "provideVirtualAsset":
                controller.provideVirtualAsset(
                    args[0] as string,
                    args[1] as Uint8Array,
                    args[2] as string | undefined,
                );
                break;
            case "failVirtualAsset":
                controller.failVirtualAsset(
                    args[0] as string,
                    args[1] as string | undefined,
                );
                break;
            case "setFrameEventSubscribed": {
                const subscribed = Boolean(args[0]);
                if (subscribed && !frameEventUnsub) {
                    frameEventUnsub = controller.on("frame", (payload) => {
                        if (!destroyed) {
                            postToMain({
                                type: "event",
                                name: "frame",
                                payload,
                            });
                        }
                    });
                } else if (!subscribed && frameEventUnsub) {
                    frameEventUnsub();
                    frameEventUnsub = null;
                }
                break;
            }
            case "setTraceObserverEnabled": {
                const enabled = Boolean(args[0]);
                if (enabled !== traceEnabled) {
                    traceEnabled = enabled;
                    controller.setTraceObserver(
                        enabled
                            ? (message) => {
                                  postToMain({ type: "trace", message });
                              }
                            : null,
                    );
                }
                break;
            }
            case "setFsCommandEnabled": {
                const enabled = Boolean(args[0]);
                if (enabled !== fsCommandEnabled) {
                    fsCommandEnabled = enabled;
                    if (enabled) {
                        controller.addFSCommandHandler((command, fsArgs) => {
                            postToMain({
                                type: "fsCommand",
                                command,
                                args: fsArgs,
                            });
                        });
                    }
                }
                break;
            }
            case "destroy": {
                cleanup();
                break;
            }
            default:
                break;
        }
        flushDetachedBridgeOps(false);
    };

    const handleRpc = async (
        id: number,
        method: string,
        args: unknown[],
    ): Promise<void> => {
        if (destroyed) {
            return;
        }
        let includeHeavyStats = true;
        let includeRecordedEvents = false;
        let recordedEventsDelta: StampedReplayEvent[] | undefined;
        try {
            let result: unknown;
            switch (method) {
                case "prewarm": {
                    await controller.prewarm();
                    result = null;
                    includeHeavyStats = false;
                    break;
                }
                case "rehydrateResources": {
                    controller.rehydrateResources(
                        args[0] !== undefined ? Boolean(args[0]) : true,
                    );
                    result = null;
                    includeHeavyStats = false;
                    break;
                }
                case "loadSwf": {
                    await controller.loadSwf(
                        args[0] as Uint8Array,
                        args[1] as string | undefined,
                        args[2] as Array<[string, number[]]> | undefined,
                        args[3] as DeterminismConfig["parameters"] | undefined,
                        args[4] as string | undefined,
                    );
                    result = null;
                    includeRecordedEvents = true;
                    break;
                }
                case "stepFrameAsync": {
                    const frameBefore = controller.getFrameIndex();
                    result = await controller.stepFrameAsync(
                        args[0] as ReplayInputEvent[] | undefined,
                        args[1] as StepFrameOptions | undefined,
                    );
                    const frameAfter = controller.getFrameIndex();
                    if (frameAfter > frameBefore) {
                        recordedEventsDelta = controller.getRecordedEvents(
                            frameBefore,
                            frameAfter - 1,
                        );
                    }
                    break;
                }
                case "stepLiveTick": {
                    const liveInputs = (args[0] as ReplayInputEvent[]) ?? [];
                    const stepCount = (args[1] as number) ?? 1;
                    const playAudio = Boolean(args[2]);
                    const frameBefore = controller.getFrameIndex();
                    result = controller.stepLiveTick(
                        liveInputs,
                        stepCount,
                        playAudio,
                    );
                    const frameAfter = controller.getFrameIndex();
                    // Never run full linear-memory dirty-page scans / xxHash64 on live
                    // rAF playback ticks (saves 5-15 ms/frame on real games like Orbox 2).
                    // Send only O(1) incremental recorded events appended during this tick
                    // instead of structured-cloning the entire session history.
                    includeHeavyStats = false;
                    includeRecordedEvents = false;
                    if (liveInputs.length > 0 && frameAfter > frameBefore) {
                        recordedEventsDelta = controller.getRecordedEvents(
                            frameBefore,
                            frameAfter - 1,
                        );
                    }
                    break;
                }
                case "stepUntilAsync": {
                    result = await controller.stepUntilAsync(
                        args[0] as number,
                        args[1] as StepUntilOptions | undefined,
                    );
                    includeRecordedEvents = true;
                    break;
                }
                case "resolvePendingAssets": {
                    result = await controller.resolvePendingAssets();
                    break;
                }
                case "saveStateDelta": {
                    result = await controller.saveStateDelta(
                        args[0] as SaveStateOptions | undefined,
                    );
                    break;
                }
                case "loadStateDelta": {
                    result = await controller.loadStateDelta(
                        args[0] as Uint8Array,
                    );
                    includeRecordedEvents = true;
                    break;
                }
                case "exportReplay": {
                    result = await controller.exportReplay(
                        args[0] as ExportReplayOptions | undefined,
                    );
                    break;
                }
                case "loadReplay": {
                    result = await controller.loadReplay(args[0] as Uint8Array);
                    includeRecordedEvents = true;
                    break;
                }
                case "seekReplay": {
                    await controller.seekReplay(args[0] as number);
                    result = null;
                    includeRecordedEvents = true;
                    break;
                }
                case "rollbackAndResimulate": {
                    await controller.rollbackAndResimulate(
                        args[0] as number,
                        args[1] as
                            | Map<number, ReplayInputEvent[]>
                            | Record<number, ReplayInputEvent[]>,
                        args[2] as RollbackOptions | undefined,
                    );
                    result = null;
                    includeRecordedEvents = true;
                    break;
                }
                case "rewindFrames": {
                    result = await controller.rewindFrames(args[0] as number);
                    includeRecordedEvents = true;
                    break;
                }
                case "seekLiveFrame": {
                    result = await controller.seekLiveFrame(args[0] as number);
                    includeRecordedEvents = true;
                    break;
                }
                case "exportSols": {
                    result = await controller.exportSols();
                    break;
                }
                case "importSols": {
                    await controller.importSols(
                        args[0] as Array<[string, Uint8Array | number[]]>,
                        args[1] as ImportSolsOptions | undefined,
                    );
                    result = null;
                    break;
                }
                case "renderFrameRgba": {
                    result = await controller.renderFrameRgba();
                    break;
                }
                case "syncSnapshot": {
                    result = null;
                    includeHeavyStats = true;
                    includeRecordedEvents = true;
                    break;
                }
                default:
                    throw new Error(
                        `Unknown deterministic worker RPC method: ${method}`,
                    );
            }

            if (destroyed) {
                return;
            }

            const rawOps = pendingBridgeOps;
            pendingBridgeOps = [];
            const seen = new Set<ArrayBuffer>();
            const transfer: Transferable[] = [];

            let wireResult: unknown = result;
            if (result instanceof Uint8Array) {
                let matchedIndex = -1;
                for (let i = rawOps.length - 1; i >= 0; i--) {
                    const op = rawOps[i]!;
                    if (op.op === "present" && op.packet === result) {
                        matchedIndex = i;
                        break;
                    }
                }
                if (matchedIndex >= 0) {
                    const ref: ReturnBridgePacketRef = {
                        __ruffleReturnBridgePacketIndex: matchedIndex,
                    };
                    wireResult = ref;
                }
            }

            const bridgeOps = prepareBridgeOpsForTransfer(
                rawOps,
                seen,
                transfer,
            );

            if (wireResult instanceof Uint8Array) {
                wireResult = prepareTransferableUint8Array(
                    wireResult,
                    seen,
                    transfer,
                );
            } else if (
                method === "renderFrameRgba" &&
                typeof wireResult === "object" &&
                wireResult !== null &&
                "rgba" in wireResult &&
                (wireResult as { rgba: unknown }).rgba instanceof Uint8Array
            ) {
                const rgbaRes = wireResult as {
                    width: number;
                    height: number;
                    rgba: Uint8Array;
                };
                wireResult = {
                    width: rgbaRes.width,
                    height: rgbaRes.height,
                    rgba: prepareTransferableUint8Array(
                        rgbaRes.rgba,
                        seen,
                        transfer,
                    ),
                };
            } else if (method === "exportSols" && Array.isArray(wireResult)) {
                wireResult = (wireResult as Array<[string, Uint8Array]>).map(
                    ([name, bytes]) => [
                        name,
                        prepareTransferableUint8Array(bytes, seen, transfer),
                    ],
                );
            }

            const snapshot = buildSnapshot({
                includeHeavyStats,
                includeRecordedEvents,
                recordedEventsDelta,
            });
            postToMain(
                {
                    type: "reply",
                    id,
                    ok: true,
                    result: wireResult,
                    bridgeOps,
                    snapshot,
                },
                transfer,
            );
        } catch (err) {
            if (destroyed) {
                return;
            }
            const rawOps = pendingBridgeOps;
            pendingBridgeOps = [];
            const seen = new Set<ArrayBuffer>();
            const transfer: Transferable[] = [];
            const bridgeOps = prepareBridgeOpsForTransfer(
                rawOps,
                seen,
                transfer,
            );
            const snapshot = buildSnapshot({
                includeHeavyStats:
                    controller.getInternalWasmHeapBytes() <=
                    LIVE_TICK_HEAVY_STATS_HEAP_LIMIT,
            });
            postToMain(
                {
                    type: "reply",
                    id,
                    ok: false,
                    error: serializeWorkerError(err),
                    bridgeOps,
                    snapshot,
                },
                transfer,
            );
        }
    };

    // Strict FIFO async queue for `rpc` and `notify` messages.
    // `resolveAssetResult` bypasses this queue so in-flight RPCs awaiting main-thread
    // asset resolution never deadlock.
    let queue: Promise<void> = Promise.resolve();

    const onMessage = (event: MessageEvent | ErrorEvent): void => {
        if (destroyed || !("data" in event)) {
            return;
        }
        const msg = event.data as MainToWorkerMessage | undefined;
        if (!msg || typeof msg !== "object") {
            return;
        }
        if (msg.type === "resolveAssetResult") {
            const pending = pendingAssetCalls.get(msg.callId);
            if (!pending) {
                return;
            }
            pendingAssetCalls.delete(msg.callId);
            if (msg.ok) {
                if (msg.result === null || msg.result === undefined) {
                    pending.resolve(null);
                } else {
                    pending.resolve({
                        data: msg.result.data,
                        ...(msg.result.url !== undefined
                            ? { url: msg.result.url }
                            : {}),
                    });
                }
            } else {
                pending.reject(
                    new Error(msg.error ?? "Main-thread assetResolver failed"),
                );
            }

            return;
        }

        if (msg.type === "notify") {
            queue = queue
                .then(() => {
                    if (!destroyed) {
                        handleNotify(msg.method, msg.args);
                    }
                })
                .catch((err) => {
                    if (!destroyed) {
                        postToMain({
                            type: "event",
                            name: "error",
                            payload: {
                                error: serializeWorkerError(err),
                                context: `workerNotify:${msg.method}`,
                            },
                        });
                    }
                });
            return;
        }

        if (msg.type === "rpc") {
            queue = queue.then(() => handleRpc(msg.id, msg.method, msg.args));
        }
    };

    const cleanup = (): void => {
        if (destroyed) {
            return;
        }
        destroyed = true;
        port.removeEventListener("message", onMessage);
        if (frameEventUnsub) {
            frameEventUnsub();
            frameEventUnsub = null;
        }
        for (const unsub of unsubs) {
            unsub();
        }
        unsubs.length = 0;
        for (const pending of pendingAssetCalls.values()) {
            pending.reject(
                new Error("Deterministic worker host has been destroyed."),
            );
        }
        pendingAssetCalls.clear();
        controller.setRemoteBridgeObserver(null);
        controller.setBackgroundAssetResolutionObserver(null);
        controller.destroy();
    };

    port.addEventListener("message", onMessage);
    return cleanup;
}

// Auto-bootstrap when executing inside a real browser Dedicated Web Worker.
if (
    typeof window === "undefined" &&
    typeof document === "undefined" &&
    typeof globalThis !== "undefined" &&
    typeof (globalThis as { postMessage?: unknown }).postMessage ===
        "function" &&
    typeof (globalThis as { addEventListener?: unknown }).addEventListener ===
        "function"
) {
    attachDeterministicWorkerHost(globalThis as unknown as WorkerPortLike);
}
