/**
 * Public TypeScript types for deterministic Ruffle execution, shareable replays,
 * cross-machine portable save states, and rollback frame stepping.
 */

export interface DeterminismConfig {
    /** Explicit 64-bit PRNG seed for AVM1/AVM2 Math.random() & crypto.generateRandomBytes(). */
    seed: bigint;
    /** Initial virtual wall-clock timestamp in ms since Unix epoch (replaces Date.now()). */
    startEpochMs: number;
    /** Optional fixed logical frame rate (FPS). Defaults to SWF frame rate when omitted. */
    fixedFps?: number;
    /** Optional custom URL or path to `ruffle_det_vm.js` / `ruffle_det_vm_bg.wasm`. */
    detVmModuleUrl?: string;
    /** Optional explicit URL or binary bytes for `ruffle_det_vm_bg.wasm`. */
    detVmWasmSource?: string | URL | ArrayBuffer | Uint8Array;
    /** Optional git commit hash stamped into exported save states and replays. */
    ruffleCommit?: string;
    /** Optional pre-loaded WASM module loader factory (primarily for tests/bundlers). */
    wasmLoader?: () => Promise<DetVmWasmBinding>;
}

export type ReplayInputEvent =
    | { kind: "mouse_move"; x: number; y: number }
    | { kind: "mouse_down"; x: number; y: number; button: number }
    | { kind: "mouse_up"; x: number; y: number; button: number }
    | { kind: "mouse_leave" }
    | { kind: "mouse_wheel"; delta_lines: number }
    | { kind: "key_down"; code: string; key: string; location: number }
    | { kind: "key_up"; code: string; key: string; location: number }
    | { kind: "text_input"; codepoint: number }
    | { kind: "focus_gained" }
    | { kind: "focus_lost" };

export interface StepFrameOptions {
    /** When false, skips GPU/Canvas2D draw calls and WebAudio output for fast-forward/rollback. */
    render?: boolean;
}

export interface SaveStateHeader {
    format_version: number;
    wasm_build_id: string;
    ruffle_commit: string;
    swf_sha256: string;
    frame_index: number;
    seed_lo: number;
    seed_hi: number;
    start_epoch_ms: number;
    fixed_fps: number;
    raw_mem_len: number;
    state_hash: string;
    has_canonical_recipe: boolean;
    has_page_delta: boolean;
    sol_count: number;
}

export interface ReplayHeader {
    format_version: number;
    wasm_build_id: string;
    ruffle_commit: string;
    swf_sha256: string;
    seed_lo: number;
    seed_hi: number;
    start_epoch_ms: number;
    fixed_fps: number;
    total_frames: number;
    event_count: number;
    checkpoint_count: number;
    events_by_frame: Array<[number, ReplayInputEvent[]]>;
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
    speed: 1 | 2 | 4;
    currentFrame: number;
    totalFrames: number;
    takenOver: boolean;
}

export interface WasmDetVmInstance {
    stage_width(): number;
    stage_height(): number;
    effective_fps(): number;
    frame_index(): number;
    swf_sha256_hex(): string;
    logical_state_hash_hex(): string;
    wasm_build_id(): string;
    step_frame(inputsJson: string, render: boolean): Uint8Array;
    prepare_for_snapshot(): void;
    post_restore_sync(): void;
    render_current_frame(): Uint8Array;
    export_replay(): Uint8Array;
    export_save_state(
        pageDeltaGz: Uint8Array,
        rawMemLen: number,
        memHashLo: number,
        memHashHi: number,
    ): Uint8Array;
    export_sols_json(): string;
    import_sols_json(json: string): void;
    free(): void;
}

export interface DetVmWasmBinding {
    memory: WebAssembly.Memory;
    WasmDeterministicVm: new (
        swfBytes: Uint8Array,
        swfUrl: string,
        seedLo: number,
        seedHi: number,
        startEpochMs: number,
        fixedFps: number,
        wasmBuildId: string,
        ruffleCommit: string,
        initialSolsJson: string,
    ) => WasmDetVmInstance;
    decode_replay_blob(bytes: Uint8Array): string;
    decode_save_state_header(bytes: Uint8Array): string;
    extract_save_state_page_delta(bytes: Uint8Array): Uint8Array;
    extract_save_state_recipe(bytes: Uint8Array): Uint8Array;
    default_wasm_build_id(): string;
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
    saveStateDelta(): Promise<Uint8Array>;
    loadStateDelta(blob: Uint8Array): Promise<LoadStateResult>;
    getStateHash(): string;
    getLogicalStateHash(): string;
    getFrameIndex(): number;
    exportReplay(): Promise<Uint8Array>;
    loadReplay(blob: Uint8Array): Promise<ReplayHeader>;
    playReplay(): void;
    pauseReplay(): void;
    setReplaySpeed(speed: 1 | 2 | 4): void;
    seekReplay(targetFrame: number): Promise<void>;
    takeOverReplay(): void;
    getReplayState(): ReplayPlaybackState;
    enableRollbackBuffer(capacityFrames?: number): void;
    rollbackAndResimulate(
        targetFrame: number,
        correctedInputs:
            | Map<number, ReplayInputEvent[]>
            | Record<number, ReplayInputEvent[]>,
    ): Promise<void>;
}
