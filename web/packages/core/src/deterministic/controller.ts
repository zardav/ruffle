/**
 * Deterministic Ruffle Controller (`DeterministicController`).
 *
 * Orchestrates an isolated zero-externref `ruffle_det_vm.wasm` instance alongside:
 * - Post-preload `T0` linear-memory baseline capture (stored outside WASM RAM!)
 * - Pre-snapshot GC compaction + 4 KB page-delta save/load (`RFSS` v1)
 * - Automatic cross-version Layer-1 recipe fallback when `wasmBuildId` changes
 * - Shareable compressed replays (`RFRP` v1) with play/pause/1x/2x/4x/seek/takeOver
 * - Optional in-memory rollback ring buffer + `rollbackAndResimulate`
 * - Host-side Canvas2D + WebAudio bridge (`CanvasAudioBridge`)
 */

import { currentScriptURL } from "../current-script.js";
import { CanvasAudioBridge } from "./canvas-bridge.js";
import {
    applyPageDeltaToWasmMemory,
    encodePageDeltaRaw,
    formatHex64,
    gzipCompress,
    gzipDecompress,
    hashDirtyPages,
    parseSaveStateEnvelope,
} from "./codec.js";
import type {
    DeterminismConfig,
    DetVmWasmBinding,
    LoadStateResult,
    ReplayHeader,
    ReplayInputEvent,
    ReplayPlaybackState,
    StepFrameOptions,
    WasmDetVmInstance,
} from "./types.js";

let nextDetVmImportNonce = 0;

interface RollbackSlot {
    frameIndex: number;
    deltaRaw: Uint8Array;
}

export class DeterministicController {
    #config: DeterminismConfig | null = null;
    #binding: DetVmWasmBinding | null = null;
    #vm: WasmDetVmInstance | null = null;
    #baselineT0: Uint8Array | null = null;
    #swfBytes: Uint8Array | null = null;
    #swfUrl = "file:///movie.swf";
    #initialSols: Array<[string, number[]]> = [];
    #wasmBuildId = "";
    #swfSha256Hex = "";

    #bridge = new CanvasAudioBridge();
    #pendingLiveInputs: ReplayInputEvent[] = [];

    // Replay playback state
    #loadedReplay: ReplayHeader | null = null;
    #replayEventsMap = new Map<number, ReplayInputEvent[]>();
    #replayPlaying = false;
    #replaySpeed: 1 | 2 | 4 = 1;
    #replayTakenOver = false;

    // Rollback ring buffer state (stored in JS heap, completely outside WASM RAM!)
    #rollbackCapacity = 0;
    #rollbackRing: RollbackSlot[] = [];
    #recordedInputsByFrame = new Map<number, ReplayInputEvent[]>();

    // Optional browser fixed-timestep loop
    #rafId: number | null = null;
    #lastRafMs = 0;
    #accumulatorMs = 0;

    configureDeterminism(config: DeterminismConfig): void {
        this.#config = { ...config };
    }

    get config(): DeterminismConfig | null {
        return this.#config;
    }

    attachCanvas(canvas: HTMLCanvasElement): void {
        this.#bridge.attachCanvas(canvas, (ev) => {
            if (!this.#loadedReplay || this.#replayTakenOver) {
                this.#pendingLiveInputs.push(ev);
            }
        });
    }

    setVolume(volume: number): void {
        this.#bridge.setVolume(volume);
    }

    async loadSwf(
        swfBytes: Uint8Array,
        swfUrl: string = "file:///movie.swf",
        initialSols: Array<[string, number[]]> = [],
    ): Promise<void> {
        if (!this.#config) {
            throw new Error(
                "Call configureDeterminism({ seed, startEpochMs, fixedFps? }) before loadSwf()",
            );
        }

        this.#swfBytes = new Uint8Array(swfBytes);
        this.#swfUrl = swfUrl;
        this.#initialSols = initialSols.map(([k, v]) => [k, [...v]]);
        this.#recordedInputsByFrame.clear();
        this.#rollbackRing = [];
        this.#pendingLiveInputs = [];
        this.#bridge.clearResources();

        await this.#bootFreshVm(this.#config, this.#initialSols);
        this.captureBaseline();
    }

    async #bootFreshVm(
        cfg: DeterminismConfig,
        initialSols: Array<[string, number[]]>,
    ): Promise<void> {
        if (!this.#swfBytes) {
            throw new Error("No SWF loaded");
        }
        if (this.#vm) {
            this.#vm.free();
            this.#vm = null;
        }
        // Always instantiate a fresh WebAssembly.Instance so linear memory starts
        // from an identical clean heap across sessions and cross-instance tests.
        this.#binding = await this.#loadBinding(cfg);

        const seedMask = 0xffff_ffffn;
        const seedLo = Number(cfg.seed & seedMask);
        const seedHi = Number((cfg.seed >> 32n) & seedMask);
        const fixedFps = cfg.fixedFps ?? 0;
        const wasmBuildId = this.#binding.default_wasm_build_id();
        const ruffleCommit = cfg.ruffleCommit ?? "unknown";
        const solsJson =
            initialSols.length > 0 ? JSON.stringify(initialSols) : "";

        this.#vm = new this.#binding.WasmDeterministicVm(
            this.#swfBytes,
            this.#swfUrl,
            seedLo,
            seedHi,
            cfg.startEpochMs,
            fixedFps,
            wasmBuildId,
            ruffleCommit,
            solsJson,
        );
        this.#wasmBuildId = wasmBuildId;
        this.#swfSha256Hex = this.#vm.swf_sha256_hex();
    }

    async #loadBinding(cfg: DeterminismConfig): Promise<DetVmWasmBinding> {
        if (cfg.wasmLoader) {
            return await cfg.wasmLoader();
        }
        const defaultUrl = currentScriptURL
            ? new URL("det-vm/ruffle_det_vm.js", currentScriptURL).href
            : "./det-vm/ruffle_det_vm.js";
        const baseUrl = cfg.detVmModuleUrl ?? defaultUrl;
        const sep = baseUrl.includes("?") ? "&" : "?";
        const moduleUrl = `${baseUrl}${sep}detInstance=${++nextDetVmImportNonce}`;
        const mod = (await import(
            /* webpackIgnore: true */ moduleUrl
        )) as {
            default: (
                source?: string | URL | ArrayBuffer | Uint8Array,
            ) => Promise<{ memory: WebAssembly.Memory }>;
            WasmDeterministicVm: DetVmWasmBinding["WasmDeterministicVm"];
            decode_replay_blob: DetVmWasmBinding["decode_replay_blob"];
            decode_save_state_header: DetVmWasmBinding["decode_save_state_header"];
            extract_save_state_page_delta: DetVmWasmBinding["extract_save_state_page_delta"];
            extract_save_state_recipe: DetVmWasmBinding["extract_save_state_recipe"];
            default_wasm_build_id: DetVmWasmBinding["default_wasm_build_id"];
        };
        const initOut = await mod.default(cfg.detVmWasmSource);
        return {
            memory: initOut.memory,
            WasmDeterministicVm: mod.WasmDeterministicVm,
            decode_replay_blob: mod.decode_replay_blob,
            decode_save_state_header: mod.decode_save_state_header,
            extract_save_state_page_delta: mod.extract_save_state_page_delta,
            extract_save_state_recipe: mod.extract_save_state_recipe,
            default_wasm_build_id: mod.default_wasm_build_id,
        };
    }

    /**
     * Captures the post-preload T0 linear-memory image into JS heap (outside WASM RAM)
     * so subsequent 4 KB page-delta snapshots exclude write-once static assets automatically.
     */
    captureBaseline(): void {
        const { vm, binding } = this.#requireReady();
        vm.prepare_for_snapshot();
        const mem = new Uint8Array(binding.memory.buffer);
        this.#baselineT0 = new Uint8Array(mem.byteLength);
        this.#baselineT0.set(mem);
    }

    /**
     * Advances the VM by exactly 1 deterministic logical frame.
     * When `options.render === false`, skips draw calls, packet serialization, and audio output.
     */
    stepFrame(
        inputs?: ReplayInputEvent[],
        options?: StepFrameOptions,
    ): Uint8Array | null {
        const { vm, binding } = this.#requireReady();
        const render = options?.render ?? true;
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

        // Save pre-frame state into rollback ring buffer if enabled
        if (this.#rollbackCapacity > 0 && this.#baselineT0) {
            this.#recordRollbackSlot(frameBefore, binding.memory);
        }

        if (effectiveInputs.length > 0) {
            this.#recordedInputsByFrame.set(frameBefore, [...effectiveInputs]);
        }

        const inputsJson =
            effectiveInputs.length > 0 ? JSON.stringify(effectiveInputs) : "[]";
        const packet = vm.step_frame(inputsJson, render);

        if (render && packet.byteLength > 0) {
            this.#bridge.presentPacket(packet);
            return packet;
        }
        return null;
    }

    /**
     * Captures a portable compressed 4 KB page-delta save state (`RFSS` v1)
     * bundled with Layer 1 canonical replay recipe (for cross-version survival)
     * and Layer 3 `.sol` SharedObjects.
     */
    async saveStateDelta(): Promise<Uint8Array> {
        const { vm, binding } = this.#requireReady();
        if (!this.#baselineT0) {
            throw new Error("Baseline T0 not captured. Call captureBaseline() first.");
        }

        vm.prepare_for_snapshot();
        const memView = new Uint8Array(binding.memory.buffer);
        const { raw, stateHash } = encodePageDeltaRaw(this.#baselineT0, memView);
        const pageDeltaGz = await gzipCompress(raw);

        const hashLo = Number(stateHash & 0xffff_ffffn);
        const hashHi = Number((stateHash >> 32n) & 0xffff_ffffn);
        return vm.export_save_state(
            pageDeltaGz,
            memView.byteLength,
            hashLo,
            hashHi,
        );
    }

    /**
     * Restores a save state (`RFSS` v1) with zero page reload.
     * - If `wasmBuildId` & `swfSha256` match and Layer 2 page-delta exists:
     *   patches WASM linear memory directly (<10ms) and re-hydrates host resources cleanly.
     * - If `wasmBuildId` differs (Ruffle upgrade!):
     *   transparently falls back to Layer 1 canonical recipe headless fast-forward!
     */
    async loadStateDelta(blob: Uint8Array): Promise<LoadStateResult> {
        const { vm, binding } = this.#requireReady();
        // Parse RFSS header & sections in pure JS so we allocate 0 bytes in
        // WASM linear memory prior to patching (avoids growing WASM memory).
        const { header, canonicalRecipe, pageDeltaGz } =
            parseSaveStateEnvelope(blob);

        const currentSha = this.#swfSha256Hex;
        if (header.swf_sha256 !== currentSha) {
            throw new Error(
                `Save state SWF SHA-256 mismatch: expected ${currentSha}, got ${header.swf_sha256}`,
            );
        }

        const currentBuildId = this.#wasmBuildId;
        const canFastRestore =
            header.wasm_build_id === currentBuildId &&
            header.has_page_delta &&
            pageDeltaGz !== null &&
            this.#baselineT0 !== null;

        if (canFastRestore && this.#baselineT0 && pageDeltaGz) {
            const deltaRaw = await gzipDecompress(pageDeltaGz);
            const { dirtyPages } = applyPageDeltaToWasmMemory(
                this.#baselineT0,
                deltaRaw,
                binding.memory,
            );
            vm.post_restore_sync();
            this.#bridge.clearResources();
            const pkt = vm.render_current_frame();
            if (pkt.byteLength > 0) {
                this.#bridge.presentPacket(pkt);
            }
            this.#rollbackRing = [];
            return {
                mode: "fast-delta",
                frameIndex: vm.frame_index(),
                dirtyPagesRestored: dirtyPages,
            };
        }

        // Cross-version survival path: rebuild from Layer 1 canonical recipe!
        if (!header.has_canonical_recipe || !canonicalRecipe) {
            throw new Error(
                `Save state wasm_build_id (${header.wasm_build_id}) differs from current (${currentBuildId}) and contains no Layer 1 canonical recipe`,
            );
        }
        const replayHeader = JSON.parse(
            binding.decode_replay_blob(canonicalRecipe),
        ) as ReplayHeader;

        await this.#rebuildToFrame(replayHeader, header.frame_index);
        return {
            mode: "cross-version-recipe",
            frameIndex: this.#vm?.frame_index() ?? header.frame_index,
            dirtyPagesRestored: 0,
        };
    }

    /**
     * Fast xxHash64 hex digest over dirty 4 KB WASM linear-memory pages vs T0.
     * Ideal for lockstep/rollback desync checks.
     */
    getStateHash(): string {
        const { binding } = this.#requireReady();
        if (!this.#baselineT0) {
            return this.#vm?.logical_state_hash_hex() ?? "0000000000000000";
        }
        const memView = new Uint8Array(binding.memory.buffer);
        return formatHex64(hashDirtyPages(this.#baselineT0, memView));
    }

    /**
     * Deterministic cross-build logical state hash (RNG + virtual clock + render/audio/sols).
     */
    getLogicalStateHash(): string {
        return this.#requireReady().vm.logical_state_hash_hex();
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
     * Exports the recorded canonical input log as a compressed `RFRP` v1 blob.
     */
    async exportReplay(): Promise<Uint8Array> {
        return this.#requireReady().vm.export_replay();
    }

    /**
     * Loads a compressed `RFRP` v1 replay blob and reboots the VM to frame 0
     * with the replay's exact seed, startEpochMs, fixedFps, and initial `.sol`s.
     */
    async loadReplay(blob: Uint8Array): Promise<ReplayHeader> {
        const { vm, binding } = this.#requireReady();
        const header = JSON.parse(
            binding.decode_replay_blob(blob),
        ) as ReplayHeader;

        const currentSha = vm.swf_sha256_hex();
        if (header.swf_sha256 !== currentSha) {
            throw new Error(
                `Replay SWF SHA-256 mismatch: expected ${currentSha}, got ${header.swf_sha256}`,
            );
        }

        this.#loadedReplay = header;
        this.#replayEventsMap.clear();
        for (const [frame, evs] of header.events_by_frame) {
            this.#replayEventsMap.set(frame, evs);
        }
        this.#replayPlaying = false;
        this.#replayTakenOver = false;
        this.#replaySpeed = 1;

        await this.#rebuildToFrame(header, 0);
        return header;
    }

    playReplay(): void {
        if (!this.#loadedReplay || this.#replayTakenOver) {
            return;
        }
        this.#replayPlaying = true;
    }

    pauseReplay(): void {
        this.#replayPlaying = false;
    }

    setReplaySpeed(speed: 1 | 2 | 4): void {
        this.#replaySpeed = speed;
    }

    /**
     * Seeks the loaded replay to an arbitrary `targetFrame` by resetting to T0
     * (or nearest rollback slot) and headless fast-forwarding (`render: false`).
     */
    async seekReplay(targetFrame: number): Promise<void> {
        if (!this.#loadedReplay) {
            throw new Error("No replay loaded");
        }
        const clamped = Math.max(
            0,
            Math.min(Math.floor(targetFrame), this.#loadedReplay.total_frames),
        );
        await this.#rebuildToFrame(this.#loadedReplay, clamped);
    }

    /**
     * Stops replay input injection at the current frame and hands live control
     * seamlessly to the user ("Play from here").
     */
    takeOverReplay(): void {
        this.#replayPlaying = false;
        this.#replayTakenOver = true;
        this.#pendingLiveInputs = [];
    }

    getReplayState(): ReplayPlaybackState {
        return {
            loaded: this.#loadedReplay !== null,
            playing: this.#replayPlaying,
            speed: this.#replaySpeed,
            currentFrame: this.frameIndex,
            totalFrames: this.#loadedReplay?.total_frames ?? 0,
            takenOver: this.#replayTakenOver,
        };
    }

    /**
     * Enables the in-memory rollback ring buffer storing up to `capacityFrames`
     * recent 4 KB page-delta snapshots in JS heap (outside WASM RAM).
     */
    enableRollbackBuffer(capacityFrames: number = 20): void {
        this.#rollbackCapacity = Math.max(0, Math.floor(capacityFrames));
        if (this.#rollbackCapacity === 0) {
            this.#rollbackRing = [];
        } else if (this.#rollbackRing.length > this.#rollbackCapacity) {
            this.#rollbackRing = this.#rollbackRing.slice(
                this.#rollbackRing.length - this.#rollbackCapacity,
            );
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
    ): Promise<void> {
        const { vm, binding } = this.#requireReady();
        const currentFrame = vm.frame_index();
        if (targetFrame < 0 || targetFrame > currentFrame) {
            throw new Error(
                `Invalid rollback targetFrame=${targetFrame} (currentFrame=${currentFrame})`,
            );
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

        // Update recorded inputs for frames >= targetFrame
        for (let f = targetFrame; f < currentFrame; f++) {
            const replacement = correctedMap.get(f);
            if (replacement && replacement.length > 0) {
                this.#recordedInputsByFrame.set(f, [...replacement]);
            } else if (correctedMap.has(f)) {
                this.#recordedInputsByFrame.delete(f);
            }
        }

        // Find exact or nearest earlier ring-buffer snapshot
        let slot: RollbackSlot | undefined;
        for (let i = this.#rollbackRing.length - 1; i >= 0; i--) {
            const candidate = this.#rollbackRing[i];
            if (candidate && candidate.frameIndex <= targetFrame) {
                slot = candidate;
                break;
            }
        }

        if (slot && this.#baselineT0) {
            // Instant O(1) WASM linear-memory restore from ring buffer!
            // Unlike cross-machine loadStateDelta(), the local CanvasAudioBridge
            // already holds all pre-rollback resources; leaving WASM memory
            // untouched ensures rollback + resimulation matches a clean run
            // 100% bit-for-bit in both logical state AND raw WASM RAM.
            applyPageDeltaToWasmMemory(
                this.#baselineT0,
                slot.deltaRaw,
                binding.memory,
            );
            this.#rollbackRing = this.#rollbackRing.filter(
                (s) => s.frameIndex < slot.frameIndex,
            );
        } else if (this.#baselineT0) {
            // Restore clean T0 baseline directly in memory
            const mem = new Uint8Array(binding.memory.buffer);
            const copyLen = Math.min(this.#baselineT0.length, mem.length);
            mem.set(this.#baselineT0.subarray(0, copyLen), 0);
            if (mem.length > copyLen) {
                mem.fill(0, copyLen, mem.length);
            }
            this.#rollbackRing = [];
        } else {
            throw new Error("Baseline T0 required for rollbackAndResimulate");
        }

        // Headless resimulation back to currentFrame; render only the final frame
        const startFrame = vm.frame_index();
        for (let f = startFrame; f < currentFrame; f++) {
            const frameInputs = this.#recordedInputsByFrame.get(f) ?? [];
            const isFinal = f + 1 === currentFrame;
            this.stepFrame(frameInputs, { render: isFinal });
        }
    }

    /**
     * Starts a browser fixed-timestep animation loop that advances live playback
     * or loaded replay frames (1x/2x/4x) cleanly without rAF drift.
     */
    startLiveLoop(): void {
        if (this.#rafId !== null || typeof requestAnimationFrame === "undefined") {
            return;
        }
        this.#lastRafMs = performance.now();
        this.#accumulatorMs = 0;

        const tick = (nowMs: number): void => {
            const dt = Math.min(100, Math.max(0, nowMs - this.#lastRafMs));
            this.#lastRafMs = nowMs;

            if (this.#vm) {
                const frameMs = 1000 / this.effectiveFps;
                const speed =
                    this.#loadedReplay && this.#replayPlaying && !this.#replayTakenOver
                        ? this.#replaySpeed
                        : 1;
                this.#accumulatorMs += dt * speed;

                let steps = 0;
                const maxSteps = speed * 4;
                while (this.#accumulatorMs >= frameMs && steps < maxSteps) {
                    this.#accumulatorMs -= frameMs;
                    steps++;
                    const isLastStep = this.#accumulatorMs < frameMs || steps === maxSteps;

                    if (
                        this.#loadedReplay &&
                        !this.#replayTakenOver
                    ) {
                        if (!this.#replayPlaying) {
                            this.#accumulatorMs = 0;
                            break;
                        }
                        if (this.frameIndex >= this.#loadedReplay.total_frames) {
                            this.#replayPlaying = false;
                            this.#accumulatorMs = 0;
                            break;
                        }
                        const replayInputs =
                            this.#replayEventsMap.get(this.frameIndex) ?? [];
                        this.stepFrame(replayInputs, { render: isLastStep });
                    } else {
                        const liveInputs = this.#pendingLiveInputs;
                        this.#pendingLiveInputs = [];
                        this.stepFrame(liveInputs, { render: isLastStep });
                    }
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
        };
        this.#config = cfg;
        this.#initialSols = replay.initial_sols.map(([k, v]) => [k, [...v]]);
        this.#recordedInputsByFrame.clear();
        this.#rollbackRing = [];
        this.#bridge.clearResources();

        await this.#bootFreshVm(cfg, this.#initialSols);
        this.captureBaseline();

        const evMap = new Map<number, ReplayInputEvent[]>();
        for (const [frame, evs] of replay.events_by_frame) {
            evMap.set(frame, evs);
        }

        const clampedTarget = Math.max(0, Math.min(targetFrame, replay.total_frames));
        for (let f = 0; f < clampedTarget; f++) {
            const inputs = evMap.get(f) ?? [];
            const isLast = f + 1 === clampedTarget;
            this.stepFrame(inputs, { render: isLast });
        }
        if (clampedTarget === 0 && this.#vm) {
            const pkt = this.#vm.render_current_frame();
            if (pkt.byteLength > 0) {
                this.#bridge.presentPacket(pkt);
            }
        }
    }

    #recordRollbackSlot(frameIndex: number, memory: WebAssembly.Memory): void {
        if (!this.#baselineT0) {
            return;
        }
        const memView = new Uint8Array(memory.buffer);
        const { raw } = encodePageDeltaRaw(this.#baselineT0, memView);
        this.#rollbackRing.push({ frameIndex, deltaRaw: raw });
        if (this.#rollbackRing.length > this.#rollbackCapacity) {
            this.#rollbackRing.shift();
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

    destroy(): void {
        this.stopLiveLoop();
        this.#bridge.destroy();
        if (this.#vm) {
            this.#vm.free();
            this.#vm = null;
        }
        this.#baselineT0 = null;
        this.#rollbackRing = [];
    }
}
