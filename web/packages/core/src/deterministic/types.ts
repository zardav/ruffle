/**
 * Public TypeScript types for deterministic Ruffle execution, shareable replays,
 * cross-machine portable save states, virtual asset bundles, and rollback frame stepping.
 */

export interface VirtualAssetRequest {
    /** Original URL string requested by the SWF (may be relative). */
    rawUrl: string;
    /** Resolved URL computed against the active `baseUrl` / `swfUrl`. */
    resolvedUrl: string;
    /** Canonical request deduplication key (includes method + body SHA-256 for POST). */
    requestKey?: string;
    /** HTTP method (`"GET"` or `"POST"`). */
    method: string;
    /** Optional POST body bytes, if present. */
    body?: Uint8Array;
    /** Optional MIME content-type for the POST body, if present. */
    contentType?: string;
    /** Active base URL used to resolve relative sub-asset paths. */
    baseUrl: string;
    /** Active canonical or custom SWF URL. */
    swfUrl: string;
}

export type VirtualAssetResolverResult =
    | Uint8Array
    | ArrayBuffer
    | ArrayLike<number>
    | {
          data: Uint8Array | ArrayBuffer | ArrayLike<number>;
          url?: string;
      }
    | null
    | undefined;

export type VirtualAssetResolver = (
    url: string,
    request: VirtualAssetRequest,
) => VirtualAssetResolverResult | Promise<VirtualAssetResolverResult>;

export interface DeterminismConfig {
    /** Explicit 64-bit PRNG seed for AVM1/AVM2 Math.random() & crypto.generateRandomBytes(). */
    seed: bigint;
    /** Initial virtual wall-clock timestamp in ms since Unix epoch (replaces Date.now()). */
    startEpochMs: number;
    /** Optional fixed logical frame rate (FPS). Defaults to SWF frame rate when omitted. */
    fixedFps?: number;
    /** Optional custom URL or path to `ruffle_det_vm.js` / `ruffle_det_vm_bg.wasm`. */
    detVmModuleUrl?: string;
    /** Optional explicit URL, binary bytes, or pre-compiled WebAssembly.Module for `ruffle_det_vm_bg.wasm`. */
    detVmWasmSource?:
        | string
        | URL
        | ArrayBuffer
        | Uint8Array
        | WebAssembly.Module;
    /**
     * Optional explicit `wasm_build_id` when `detVmWasmSource` is a precompiled
     * `WebAssembly.Module` (e.g. returned by `compileDetVmModule()`). Ensures
     * fast-delta save states and replay checkpoints match across precompiled instances.
     */
    detVmWasmBuildId?: string;
    /** Optional git commit hash stamped into exported save states and replays. */
    ruffleCommit?: string;
    /** Optional pre-loaded WASM module loader factory (primarily for tests/bundlers). */
    wasmLoader?: () => Promise<DetVmWasmBinding>;
    /**
     * Optional periodic replay checkpoint interval in frames (0 or omitted = disabled).
     * When set (e.g. `120`), captures compressed 4 KB page-delta keyframes in JS heap
     * so `seekReplay()` can jump directly to the nearest compatible checkpoint.
     */
    checkpointIntervalFrames?: number;
    /**
     * Maximum number of replay keyframe checkpoints retained in JS heap before
     * interior temporal thinning kicks in (default: `24`; set to `0` for unlimited).
     */
    maxRecordedCheckpoints?: number;
    /**
     * Optional rollback ring-buffer snapshot interval in frames (default: `1`).
     * Higher values (e.g. `4` or `5`) save memory/CPU during live play by snapping every
     * N frames and fast-forwarding the tiny delta during `rollbackAndResimulate()`.
     */
    rollbackSnapshotInterval?: number;
    /**
     * Optional immutable virtual asset bundle (`url -> bytes`) for deterministic
     * multi-SWF `Loader`/`loadMovie` and `URLLoader` requests.
     */
    virtualAssets?: Record<string, Uint8Array>;
    /**
     * Optional on-demand external asset resolver for multi-file SWFs (`Loader`/`loadMovie`
     * and `URLLoader`) that fetch secondary `.swf`/`.xml`/`.dat` files lazily instead of
     * pre-packing them upfront into `virtualAssets`.
     *
     * Live playback pauses frame progression while async fetches are in flight and caches
     * resolved bytes on the host so every peer and rollback resimulation delivers the
     * asset at the exact same deterministic logical frame boundary.
     */
    assetResolver?: VirtualAssetResolver;
    /** Alias for `assetResolver`. */
    assetFetcher?: VirtualAssetResolver;
    /**
     * Enables host-driven lazy external asset queuing even when no `assetResolver`
     * callback is provided (useful when manually polling `getPendingAssetRequests()`
     * and calling `provideVirtualAsset()` / `failVirtualAsset()`). Automatically
     * enabled whenever `assetResolver` or `assetFetcher` is configured.
     */
    lazyAssets?: boolean;
    /** Optional JSON-serializable replay metadata stored in TLV tag `0x0002`. */
    replayMetadata?: Record<string, unknown>;
    /**
     * Optional canonical SWF URL override passed into the deterministic VM.
     * Defaults to `https://ruffle.det/<swf_sha256>/movie.swf` so identical SWF bytes
     * loaded from different origins/mirrors or raw `data:` buffers produce identical
     * `T0` baselines and `.sol` SharedObject storage keys.
     */
    swfUrl?: string;
    /**
     * Optional base URL used to resolve relative sub-asset paths in `Loader`/`URLLoader`
     * (mirrors stock Ruffle's `base` option). Persisted in `RFRP`/`RFSS` TLV tag `0x000A`.
     */
    baseUrl?: string;
    /**
     * Fixed virtual UTC timezone offset in seconds for `Date.getTimezoneOffset()`
     * (default `0` = UTC). Persisted in `RFRP`/`RFSS` TLV tag `0x0006`.
     */
    timezoneOffsetSecs?: number;
    /**
     * Optional deterministic per-frame script timeout-check budget (`0` or omitted = unlimited;
     * positive integer `N` aborts infinite loops after `N` op-budget checks per frame).
     * Persisted in `RFRP`/`RFSS` TLV tag `0x0009`.
     */
    maxTimeoutChecks?: number;
    /**
     * Optional FlashVars (`parameters`) injected deterministically into the SWF
     * movie (`string`, `Record<string, string>`, or `Array<[string, string]>`).
     * Persisted in `RFRP`/`RFSS` TLV tag `0x0007`.
     */
    parameters?:
        | Array<[string, string]>
        | Record<string, string>
        | URLSearchParams
        | string;
    /**
     * Optional initial Flash SharedObjects (`.sol` files) baked into T0 and Layer-1 `RFRP` replays.
     * Useful when booting via `<ruffle-player>.load({ url })` with cloud saves.
     */
    initialSols?: Array<[string, Uint8Array | number[]]>;
    /**
     * Optional live input coalescing policy for canvas pointer events.
     * - `"none"` (default): preserve every live DOM input event during active playback
     *   (consecutive `mouse_move` events are still coalesced while paused to prevent unbounded queues).
     * - `"mouse_move"`: coalesce consecutive `mouse_move` events within the same frame when no
     *   button/wheel/key event lies between them, shrinking high-polling-rate replays 5–10x.
     */
    inputCoalescing?: "none" | "mouse_move";
    /**
     * Whether DOM pointer/keyboard events on the attached canvas are queued into `#pendingLiveInputs`
     * while the live rAF loop is paused (`#rafId === null`).
     * Defaults to `true` (with automatic `mouse_move` coalescing and queue bounding) so manual
     * frame-advance TAS stepping (`stepFrame(undefined)`) captures DOM events; set `false` to drop
     * canvas inputs whenever playback is paused.
     */
    captureInputsWhilePaused?: boolean;
    /**
     * When `true` (and Dedicated Web Workers are available), executes the deterministic
     * WASM VM off the main UI thread inside a Dedicated Web Worker so multi-second AS3
     * Frame-0 preloads and heavy simulation frames never freeze browser UI or trigger
     * slow-script dialogs. Rendering (`Rfd2WgpuPresenter` / Canvas2D), WebAudio, DOM input
     * capture, and `assetResolver` callbacks remain on the main thread with zero-copy
     * `Transferable` `RFD2` packet transfer.
     */
    worker?: boolean;
    /**
     * Optional explicit URL for the deterministic VM worker entry script
     * (`det-vm-worker.js`). Defaults to `det-vm/det-vm-worker.js` next to the Ruffle bundle.
     */
    workerUrl?: string;
}

export type ReplayInputEventBase =
    | { kind: "mouse_move"; x: number; y: number }
    | { kind: "mouse_down"; x: number; y: number; button: number }
    | { kind: "mouse_up"; x: number; y: number; button: number }
    | { kind: "mouse_leave" }
    | { kind: "mouse_wheel"; delta_lines: number }
    | { kind: "key_down"; code: string; key: string; location: number }
    | { kind: "key_up"; code: string; key: string; location: number }
    | { kind: "text_input"; codepoint: number }
    | { kind: "focus_gained" }
    | { kind: "focus_lost" }
    | { kind: "text_control"; code: number };

export type ReplayInputEvent = ReplayInputEventBase & {
    /** Optional netplay player slot (`0..255`, default `0`). Preserved in `RFRP` TLV `0x0003`. */
    playerId?: number;
};

export interface StepFrameOptions {
    /** When false, skips GPU/Canvas2D draw calls and WebAudio output for fast-forward/rollback. */
    render?: boolean;
    /**
     * When true while `render` is false, mixes PCM audio in the VM without running
     * display-list rendering (emits a tiny audio-only RFD2 packet for smooth catch-up).
     * Defaults to `render`.
     */
    renderAudio?: boolean;
    /** When false, suppresses WebAudio PCM output even if `render` is true (e.g. non-1x speed). */
    playAudio?: boolean;
}

export interface RollbackOptions {
    /**
     * When true, renders intermediate resimulated frames (`render: true`) to match
     * live frame-by-frame allocator cadence bit-for-bit on raw `getStateHash()`.
     * Defaults to false for fastest headless rollback (which still preserves
     * 100% bit-for-bit `getLogicalStateHash()` parity).
     */
    renderIntermediate?: boolean | undefined;
}

export interface SaveStateHeader {
    format_version: number;
    wasm_build_id: string;
    ruffle_commit: string;
    swf_sha256: string;
    asset_manifest_sha256?: string | null;
    baseline_t0_hash?: string | null;
    frame_index: number;
    seed_lo: number;
    seed_hi: number;
    start_epoch_ms: number;
    fixed_fps: number;
    timezone_offset_secs?: number | null;
    parameters?: Array<[string, string]>;
    swf_url?: string | null;
    base_url?: string | null;
    max_timeout_checks?: number | null;
    raw_mem_len: number;
    state_hash: string;
    has_canonical_recipe: boolean;
    has_page_delta: boolean;
    sol_count: number;
}

export interface ReplayCheckpointMeta {
    frame_index: number;
    state_hash: string;
    byte_len: number;
}

export interface StampedReplayEvent {
    frame: number;
    player_id: number;
    event: ReplayInputEventBase;
}

export interface ReplayHeader {
    format_version: number;
    wasm_build_id: string;
    ruffle_commit: string;
    swf_sha256: string;
    asset_manifest_sha256?: string | null;
    metadata_json?: string | null;
    seed_lo: number;
    seed_hi: number;
    start_epoch_ms: number;
    fixed_fps: number;
    timezone_offset_secs?: number | null;
    parameters?: Array<[string, string]>;
    swf_url?: string | null;
    base_url?: string | null;
    max_timeout_checks?: number | null;
    total_frames: number;
    event_count: number;
    checkpoint_count: number;
    checkpoints?: ReplayCheckpointMeta[];
    events_by_frame: Array<[number, ReplayInputEvent[]]>;
    stamped_events?: StampedReplayEvent[];
    initial_sols: Array<[string, number[]]>;
}

export interface LoadStateResult {
    mode: "fast-delta" | "cross-version-recipe";
    frameIndex: number;
    dirtyPagesRestored: number;
}

export interface ReplayPlaybackState {
    loaded: boolean;
    playing: boolean;
    speed: number;
    currentFrame: number;
    totalFrames: number;
    takenOver: boolean;
    lastSeekUsedCheckpoint: boolean;
}

export interface HeldInputsSnapshot {
    keys: Array<{ code: string; key: string; location: number }>;
    mouseButtons: number[];
}

export interface FrameRgbaResult {
    width: number;
    height: number;
    rgba: Uint8Array;
}

export interface FrameDigests {
    frameIndex: number;
    renderDigest: string;
    audioDigest: string;
}

export interface RgbaDiffOptions {
    /** Per-channel absolute difference tolerance (`0..255`, default `0`). */
    tolerance?: number;
}

export interface RgbaDiffResult {
    equal: boolean;
    totalPixels: number;
    mismatchPixels: number;
    maxChannelDiff: number;
}

export interface CompiledDetVmModule {
    module: WebAssembly.Module;
    wasmBuildId: string;
}

export interface ImportSolsOptions {
    /**
     * Whether to merge keys into existing SharedObjects (`"merge"`, default) or
     * replace all existing SharedObjects (`"replace"`). Consistent at both frame 0
     * and mid-session (`frame > 0`).
     */
    mode?: "merge" | "replace";
}

export interface SaveStateOptions {
    /**
     * Whether to embed the Layer-1 canonical input recipe (`RFRP`) inside the save state.
     * Set to `false` for smaller, faster ephemeral quicksaves / local undo slots where
     * cross-version replay survival is not required. Defaults to `true`.
     */
    includeRecipe?: boolean;
    /**
     * When `true`, restores the pre-`prepare_for_snapshot()` WASM linear memory after
     * capturing the compact GC-swept snapshot so calling `saveStateDelta()` is 100%
     * observation-pure and never shifts live `getStateHash()` vs lockstep peers.
     * Defaults to `false` (live VM settles on the compacted snapshot state).
     */
    preserveLiveState?: boolean;
    /**
     * Gzip compression strategy for the 4 KB page-delta payload:
     * - `"gzip"` (default): compact DEFLATE via `CompressionStream("gzip")` for disk/network sharing.
     * - `"none"`: instant RFC 1952 stored-block gzip (`BTYPE=00` + WASM CRC32), ~60-90x faster
     *   (~5 ms save, ~4 ms load) for unnoticeable in-game quicksaves while remaining 100% valid `.rfss`.
     */
    compression?: "gzip" | "none" | undefined;
    /**
     * When `true`, skips the 2-cycle `collect_all_gc()` compaction pass in `prepare_for_snapshot()`
     * (still flushing any dirty `.sol` SharedObjects). Eliminates GC pause and double memory
     * diffing during live quicksaves so `saveStateDelta()` completes in ~10-25 ms with zero jank.
     * Defaults to `false`.
     */
    skipGc?: boolean | undefined;
}

export interface ExportReplayOptions {
    /**
     * Gzip compression strategy for embedded replay checkpoint page deltas:
     * - `"gzip"` (default): compact DEFLATE via `CompressionStream("gzip")`.
     * - `"none"`: instant RFC 1952 stored-block gzip for immediate in-session replay export.
     */
    compression?: "gzip" | "none" | undefined;
}

export interface StepFramesOptions {
    /**
     * When `true` (default), skips intermediate rendering and only renders the final frame.
     * Note: for predicate `stepUntil(predicate, { renderLastOnly: true })`, all frames
     * execute headlessly (`render: false`) and the stopping frame is then presented via an
     * observation-pure `render_current_frame()` pass whose WASM RAM mutations are scrubbed
     * afterward (pass `renderLastOnly: false` for final-frame audio or live `render: true`
     * allocator cadence).
     */
    renderLastOnly?: boolean;
    /** Whether to play WebAudio on rendered frames. Defaults to `false`. */
    playAudio?: boolean;
}

export interface StepUntilContext {
    frameIndex: number;
    elapsedMs: number;
    epochMs: number;
}

export type StepUntilPredicate = (ctx: StepUntilContext) => boolean;

export interface StepUntilOptions extends StepFramesOptions {
    /** Safety ceiling on frames executed when stepping with a predicate (defaults to `60_000`). */
    maxFrames?: number;
}

export interface DeterministicMemoryStats {
    wasmBytes: number;
    baselineT0Bytes: number;
    dirtyPageCount: number;
    rollbackRingCount: number;
    rollbackRingBytes: number;
    checkpointCount: number;
    checkpointBytes: number;
    shapeCount: number;
    bitmapCount: number;
}

export interface VirtualTimeSnapshot {
    elapsedMs: number;
    epochMs: number;
    frameIndex: number;
    effectiveFps: number;
}

export interface ReplayInspection {
    header: ReplayHeader;
    byteSize: number;
    durationSeconds: number;
    metadata: Record<string, unknown> | null;
    checkpointFrames: number[];
    eventFrameCount: number;
}

export interface SaveStateInspection {
    header: SaveStateHeader;
    byteSize: number;
    hasCanonicalRecipe: boolean;
    hasPageDelta: boolean;
    hasSols: boolean;
    recipeInspection: ReplayInspection | null;
}

export interface DeterministicEventMap {
    frame: { frameIndex: number; rendered: boolean };
    replayEnd: { totalFrames: number };
    checkpoint: { frameIndex: number; stateHash: string };
    error: { error: unknown; context: string };
}

export type DeterministicEventName = keyof DeterministicEventMap;

export type DeterministicEventListener<K extends DeterministicEventName> = (
    payload: DeterministicEventMap[K],
) => void;

export interface WasmDetVmInstance {
    stage_width(): number;
    stage_height(): number;
    effective_fps(): number;
    frame_index(): number;
    swf_sha256_hex(): string;
    asset_manifest_sha256_hex?(): string;
    logical_state_hash_u64?(): bigint;
    logical_state_hash_hex(): string;
    wasm_build_id(): string;
    step_frame_empty?(render: boolean): Uint8Array;
    step_frame_bin?(batchBytes: Uint8Array, render: boolean): Uint8Array;
    step_frame_empty_with_flags?(
        renderVideo: boolean,
        renderAudio: boolean,
    ): Uint8Array;
    step_frame_bin_with_flags?(
        batchBytes: Uint8Array,
        renderVideo: boolean,
        renderAudio: boolean,
    ): Uint8Array;
    step_frames_batch?(
        totalFrames: number,
        packedSchedule: Uint8Array,
        renderLast: boolean,
    ): Uint8Array;
    flush_shared_objects?(): void;
    step_frame(inputsJson: string, render: boolean): Uint8Array;
    prepare_for_snapshot(): void;
    post_restore_sync(): void;
    render_current_frame(): Uint8Array;
    export_replay_with_log?(
        eventsJson: string,
        checkpointsBin: Uint8Array,
        metadataJson: string,
    ): Uint8Array;
    export_replay(): Uint8Array;
    export_save_state_with_log?(
        pageDeltaGz: Uint8Array,
        rawMemLen: number,
        memHashLo: number,
        memHashHi: number,
        eventsJson: string,
        metadataJson: string,
    ): Uint8Array;
    export_save_state(
        pageDeltaGz: Uint8Array,
        rawMemLen: number,
        memHashLo: number,
        memHashHi: number,
    ): Uint8Array;
    sol_count?(): number;
    is_virtual_keyboard_open?(): boolean;
    virtual_keyboard_open_seq?(): number;
    set_max_timeout_checks?(maxChecks: number): void;
    did_last_frame_hit_op_limit?(): boolean;
    export_sols_json(): string;
    import_sols_json(json: string): void;
    merge_sols_json?(json: string): void;
    movie_metadata_json?(): string;
    render_frame_rgba?(): Uint8Array;
    set_capture_traces?(enabled: boolean): void;
    drain_traces_json?(): string;
    set_capture_fscommands?(enabled: boolean): void;
    drain_fscommands_json?(): string;
    shape_count?(): number;
    bitmap_count?(): number;
    virtual_elapsed_ms?(): number;
    virtual_epoch_ms?(): number;
    swf_url?(): string;
    base_url?(): string;
    explicit_base_url?(): string | undefined;
    has_pending_asset_requests?(): boolean;
    pending_asset_requests_json?(): string;
    provide_virtual_asset?(
        url: string,
        bytes: Uint8Array,
        finalUrl?: string | null,
        requestKey?: string | null,
    ): void;
    fail_virtual_asset?(
        url: string,
        errorMessage: string,
        requestKey?: string | null,
    ): void;
    free(): void;
}

export interface WasmDetVmConstructor {
    new (
        swfBytes: Uint8Array,
        swfUrl: string,
        seedLo: number,
        seedHi: number,
        startEpochMs: number,
        fixedFps: number,
        wasmBuildId: string,
        ruffleCommit: string,
        initialSolsJson: string,
    ): WasmDetVmInstance;
    new_with_assets?(
        swfBytes: Uint8Array,
        swfUrl: string,
        seedLo: number,
        seedHi: number,
        startEpochMs: number,
        fixedFps: number,
        wasmBuildId: string,
        ruffleCommit: string,
        initialSolsJson: string,
        assetsBin: Uint8Array,
    ): WasmDetVmInstance;
    new_with_options?(
        swfBytes: Uint8Array,
        swfUrl: string,
        seedLo: number,
        seedHi: number,
        startEpochMs: number,
        fixedFps: number,
        timezoneOffsetSecs: number,
        wasmBuildId: string,
        ruffleCommit: string,
        initialSolsJson: string,
        assetsBin: Uint8Array,
        parametersJson: string,
        maxTimeoutChecks?: number | undefined,
        baseUrl?: string | undefined,
        lazyAssets?: boolean | undefined,
    ): WasmDetVmInstance;
}

export interface DetVmWasmBinding {
    memory: WebAssembly.Memory;
    WasmDeterministicVm: WasmDetVmConstructor;
    decode_replay_blob(bytes: Uint8Array): string;
    extract_replay_checkpoint_delta?:
        | ((bytes: Uint8Array, index: number) => Uint8Array)
        | undefined;
    decode_save_state_header(bytes: Uint8Array): string;
    extract_save_state_page_delta(bytes: Uint8Array): Uint8Array;
    extract_save_state_recipe(bytes: Uint8Array): Uint8Array;
    default_wasm_build_id(): string;
    /** Content-hashed build ID derived from the loaded `.wasm` binary bytes. */
    wasmBuildId?: string | undefined;
}

/**
 * Deterministic playback, portable save-state, shareable replay, and rollback hooks
 * exposed on `RufflePlayer` and `PlayerV1`.
 */
export interface DeterministicPlayerAPI {
    configureDeterminism(config: DeterminismConfig): void;
    captureBaseline(): void;
    stepFrame(
        inputs?: ReplayInputEvent[],
        options?: StepFrameOptions,
    ): Uint8Array | null;
    stepFrameAsync(
        inputs?: ReplayInputEvent[],
        options?: StepFrameOptions,
    ): Promise<Uint8Array | null>;
    hasPendingAssetRequests(): boolean;
    getPendingAssetRequests(): VirtualAssetRequest[];
    resolvePendingAssets(): Promise<number>;
    provideVirtualAsset(
        url: string,
        data: Uint8Array | ArrayBuffer | ArrayLike<number>,
        finalUrl?: string,
    ): void;
    failVirtualAsset(url: string, errorMessage?: string): void;
    saveStateDelta(options?: SaveStateOptions): Promise<Uint8Array>;
    loadStateDelta(blob: Uint8Array): Promise<LoadStateResult>;
    getStateHash(): string;
    getLogicalStateHash(): string;
    getFrameIndex(): number;
    captureReplayCheckpoint(): void;
    exportReplay(options?: ExportReplayOptions): Promise<Uint8Array>;
    loadReplay(blob: Uint8Array): Promise<ReplayHeader>;
    playReplay(): void;
    pauseReplay(): void;
    setReplaySpeed(speed: number): void;
    setPlaybackSpeed(speed: number): void;
    getPlaybackSpeed(): number;
    seekReplay(targetFrame: number): Promise<void>;
    takeOverReplay(): void;
    getReplayState(): ReplayPlaybackState;
    startLiveLoop(): void;
    stopLiveLoop(): void;
    enableRollbackBuffer(capacityFrames?: number, snapshotInterval?: number): void;
    rollbackAndResimulate(
        targetFrame: number,
        correctedInputs:
            | Map<number, ReplayInputEvent[]>
            | Record<number, ReplayInputEvent[]>,
        options?: RollbackOptions,
    ): Promise<void>;
    exportSols(): Promise<Array<[string, Uint8Array]>>;
    importSols(
        sols: Array<[string, Uint8Array | number[]]>,
        options?: ImportSolsOptions,
    ): Promise<void>;
    renderFrameRgba(): Promise<FrameRgbaResult>;
    releaseAllInputs(): void;
    getHeldInputs(): HeldInputsSnapshot;
    rewindFrames(frames: number): Promise<number>;
    seekLiveFrame(targetFrame: number): Promise<number>;
    on<K extends DeterministicEventName>(
        event: K,
        listener: DeterministicEventListener<K>,
    ): () => void;
    off<K extends DeterministicEventName>(
        event: K,
        listener: DeterministicEventListener<K>,
    ): void;
    stepFrames(count: number, options?: StepFramesOptions): number;
    stepUntil(
        targetOrPredicate: number | StepUntilPredicate,
        options?: StepUntilOptions,
    ): number;
    stepUntilAsync(
        targetOrPredicate: number | StepUntilPredicate,
        options?: StepUntilOptions,
    ): Promise<number>;
    getLastFrameDigests(): FrameDigests | null;
    getRecordedEvents(fromFrame?: number, toFrame?: number): StampedReplayEvent[];
    getMemoryStats(): DeterministicMemoryStats;
    getVirtualTimeMs(): VirtualTimeSnapshot;
    didLastFrameHitOpLimit(): boolean;
}
