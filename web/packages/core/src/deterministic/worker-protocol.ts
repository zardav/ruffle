/**
 * Wire protocol and shared types for off-main-thread Dedicated Web Worker
 * execution of `DeterministicController`.
 */

import type { MovieMetadata } from "../public/player/movie-metadata.js";
import type { BridgeRemoteOp } from "./canvas-bridge.js";
import type {
    DeterminismConfig,
    DeterministicEventName,
    DeterministicMemoryStats,
    ReplayPlaybackState,
    StampedReplayEvent,
    VirtualAssetRequest,
    VirtualTimeSnapshot,
} from "./types.js";

/**
 * Minimal Worker/MessagePort interface supported by both browser `Worker` /
 * `DedicatedWorkerGlobalScope` and in-process test ports in Node.js.
 */
export interface WorkerPortLike {
    postMessage(message: unknown, transfer?: Transferable[]): void;
    addEventListener(
        type: "message" | "error",
        listener: (event: MessageEvent | ErrorEvent) => void,
    ): void;
    removeEventListener(
        type: "message" | "error",
        listener: (event: MessageEvent | ErrorEvent) => void,
    ): void;
    terminate?(): void;
}

/**
 * Cloneable subset of `DeterminismConfig` sent from main thread to the Worker.
 * Non-cloneable callbacks (`assetResolver`, `assetFetcher`, `wasmLoader`) remain
 * on the main thread and are bridged over RPC.
 */
export type SerializableDeterminismConfig = Omit<
    DeterminismConfig,
    "assetResolver" | "assetFetcher" | "wasmLoader" | "worker" | "workerUrl"
>;

/**
 * Synchronously mirrored snapshot of Worker controller state pushed on every
 * RPC completion and lifecycle event so synchronous getters (`getFrameIndex`,
 * `getStateHash`, `getLogicalStateHash`, `getReplayState`, etc.) remain instant
 * on the main thread.
 */
export interface WorkerControllerSnapshot {
    ready: boolean;
    frameIndex: number;
    effectiveFps: number;
    stageWidth: number;
    stageHeight: number;
    metadata: MovieMetadata | null;
    stateHash: string;
    logicalStateHash: string;
    replayState: ReplayPlaybackState;
    playbackSpeed: number;
    didLastFrameHitOpLimit: boolean;
    hasPendingAssetRequests: boolean;
    pendingAssetRequests: VirtualAssetRequest[];
    virtualTime: VirtualTimeSnapshot;
    memoryStats: DeterministicMemoryStats;
    recordedEvents?: StampedReplayEvent[] | undefined;
    recordedEventsDelta?: StampedReplayEvent[] | undefined;
}

export interface SerializedWorkerError {
    name: string;
    message: string;
    stack?: string | undefined;
}

export interface ReturnBridgePacketRef {
    __ruffleReturnBridgePacketIndex: number;
}

export function isReturnBridgePacketRef(
    value: unknown,
): value is ReturnBridgePacketRef {
    return (
        typeof value === "object" &&
        value !== null &&
        "__ruffleReturnBridgePacketIndex" in value &&
        typeof (value as ReturnBridgePacketRef)
            .__ruffleReturnBridgePacketIndex === "number"
    );
}

export type MainToWorkerMessage =
    | {
          type: "rpc";
          id: number;
          method: string;
          args: unknown[];
      }
    | {
          type: "notify";
          method: string;
          args: unknown[];
      }
    | {
          type: "resolveAssetResult";
          callId: number;
          ok: boolean;
          result?:
              | {
                    data: Uint8Array;
                    url?: string | undefined;
                }
              | null
              | undefined;
          error?: string | undefined;
      };

export type WorkerToMainMessage =
    | {
          type: "reply";
          id: number;
          ok: true;
          result: unknown;
          bridgeOps: BridgeRemoteOp[];
          snapshot: WorkerControllerSnapshot;
      }
    | {
          type: "reply";
          id: number;
          ok: false;
          error: SerializedWorkerError;
          bridgeOps: BridgeRemoteOp[];
          snapshot?: WorkerControllerSnapshot | undefined;
      }
    | {
          type: "bridgeOps";
          bridgeOps: BridgeRemoteOp[];
          snapshot?: WorkerControllerSnapshot | undefined;
      }
    | {
          type: "event";
          name: DeterministicEventName;
          payload: unknown;
          snapshot?: WorkerControllerSnapshot | undefined;
      }
    | {
          type: "trace";
          message: string;
      }
    | {
          type: "fsCommand";
          command: string;
          args: string;
      }
    | {
          type: "resolveAsset";
          callId: number;
          url: string;
          request: VirtualAssetRequest;
      };

export function createDefaultWorkerSnapshot(): WorkerControllerSnapshot {
    return {
        ready: false,
        frameIndex: 0,
        effectiveFps: 60,
        stageWidth: 550,
        stageHeight: 400,
        metadata: null,
        stateHash: "0000000000000000",
        logicalStateHash: "0000000000000000",
        replayState: {
            loaded: false,
            playing: false,
            takenOver: false,
            currentFrame: 0,
            totalFrames: 0,
            speed: 1,
            lastSeekUsedCheckpoint: false,
        },
        playbackSpeed: 1,
        didLastFrameHitOpLimit: false,
        hasPendingAssetRequests: false,
        pendingAssetRequests: [],
        virtualTime: {
            elapsedMs: 0,
            epochMs: 0,
            frameIndex: 0,
            effectiveFps: 60,
        },
        memoryStats: {
            wasmBytes: 0,
            baselineT0Bytes: 0,
            dirtyPageCount: 0,
            rollbackRingCount: 0,
            rollbackRingBytes: 0,
            checkpointCount: 0,
            checkpointBytes: 0,
            shapeCount: 0,
            bitmapCount: 0,
        },
    };
}

/**
 * Prepares a `Uint8Array` for zero-copy `postMessage` transfer.
 * If the array owns its entire `ArrayBuffer` and has not already been queued
 * for transfer, transfers its buffer directly; otherwise clones into a fresh
 * dedicated buffer so `postMessage` never throws `DataCloneError` or detaches
 * a shared backing store.
 */
export function prepareTransferableUint8Array(
    bytes: Uint8Array,
    seen: Set<ArrayBuffer>,
    transfer: Transferable[],
): Uint8Array {
    if (bytes.byteLength === 0) {
        return bytes;
    }
    const buf = bytes.buffer;
    if (
        buf instanceof ArrayBuffer &&
        bytes.byteOffset === 0 &&
        bytes.byteLength === buf.byteLength &&
        !seen.has(buf)
    ) {
        seen.add(buf);
        transfer.push(buf);
        return bytes;
    }
    const copy = new Uint8Array(bytes.byteLength);
    copy.set(bytes);
    seen.add(copy.buffer);
    transfer.push(copy.buffer);
    return copy;
}

export function serializeWorkerError(err: unknown): SerializedWorkerError {
    if (err instanceof Error) {
        return {
            name: err.name || "Error",
            message: err.message,
            ...(err.stack !== undefined ? { stack: err.stack } : {}),
        };
    }
    return {
        name: "Error",
        message: String(err),
    };
}

export function deserializeWorkerError(err: SerializedWorkerError): Error {
    const out = new Error(err.message);
    out.name = err.name || "Error";
    if (err.stack) {
        out.stack = err.stack;
    }
    return out;
}
