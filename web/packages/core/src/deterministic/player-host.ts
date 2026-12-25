/**
 * Host adapter encapsulating `<ruffle-player>` deterministic DOM/canvas
 * lifecycle, SWF fetching, observer wiring, and `DeterministicPlayerAPI`
 * forwarding so upstream `ruffle-player-element.tsx` and `impl_v1.ts` remain
 * minimal and low-conflict.
 */

import type {
    DataLoadOptions,
    URLLoadOptions,
} from "../public/config/index.js";
import { MovieMetadata, ReadyState } from "../public/player/index.js";
import { createRfd2WgpuPresenter } from "../load-ruffle.js";
import { swfFileName } from "../swf-utils.js";
import type { WgpuPresenterLike } from "./canvas-bridge.js";
import { DeterministicController } from "./controller.js";
import { DeterministicWorkerClient } from "./worker-client.js";

type DeterministicControllerImpl =
    | DeterministicController
    | DeterministicWorkerClient;
import type {
    DeterminismConfig,
    ExportReplayOptions,
    DeterministicEventListener,
    DeterministicEventName,
    DeterministicMemoryStats,
    DeterministicPlayerAPI,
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
    StepUntilOptions,
    StepUntilPredicate,
    VirtualAssetRequest,
    VirtualTimeSnapshot,
} from "./types.js";

export type DeterministicLoadOptions =
    | string
    | URLLoadOptions
    | DataLoadOptions
    | (DataLoadOptions & { url?: string });

function resolveLoadBaseUrl(
    rawBase: string | null | undefined,
    swfUrlHint: string | undefined,
): string {
    const trimmed = typeof rawBase === "string" ? rawBase.trim() : "";
    if (!trimmed) {
        return "";
    }
    const docBase =
        typeof document !== "undefined" &&
        typeof document.baseURI === "string" &&
        document.baseURI.length > 0 &&
        document.baseURI !== "about:blank"
            ? document.baseURI
            : undefined;
    if (trimmed === ".") {
        if (swfUrlHint) {
            try {
                const resolvedSwf = docBase
                    ? new URL(swfUrlHint, docBase)
                    : new URL(swfUrlHint);
                return new URL(".", resolvedSwf).href;
            } catch {
                return ".";
            }
        }
        if (docBase) {
            try {
                return new URL(".", docBase).href;
            } catch {
                return ".";
            }
        }
        return ".";
    }
    if (/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(trimmed)) {
        return trimmed;
    }
    if (docBase) {
        try {
            return new URL(trimmed, docBase).href;
        } catch {
            return trimmed;
        }
    }
    return trimmed;
}

export type DeterministicHostElement = DeterministicPlayerAPI & {
    load(
        options: DeterministicLoadOptions,
        isPolyfillElement?: boolean,
    ): Promise<void>;
    reload(): Promise<void>;
    play(): void;
    pause(): void;
    readonly isPlaying: boolean;
    volume: number;
    readonly readyState: ReadyState;
    readonly metadata: MovieMetadata | null;
    readonly loadedConfig: URLLoadOptions | DataLoadOptions | null;
    traceObserver: ((message: string) => void) | null;
    addFSCommandHandler(handler: (command: string, args: string) => void): void;
    downloadSwf(): Promise<void>;
};

export class DeterministicPlayerHost implements DeterministicPlayerAPI {
    #hostElement: HTMLElement;
    #controller: DeterministicControllerImpl | null = null;
    #canvas: HTMLCanvasElement | null = null;
    #gpuPresenter: WgpuPresenterLike | null = null;
    #gpuPresenterPromise: Promise<WgpuPresenterLike | null> | null = null;
    #loadGeneration = 0;
    #readyState: ReadyState = ReadyState.HaveNothing;
    #loadedConfig: URLLoadOptions | DataLoadOptions | null = null;
    #traceObserver: ((message: string) => void) | null = null;
    #fsCommandHandlers: Array<(command: string, args: string) => void> = [];
    #legacyFSCommandHandler: ((command: string, args: string) => void) | null =
        null;
    #lastLoadOptions: DeterministicLoadOptions | null = null;
    #swfBytes: Uint8Array | null = null;
    #swfFilename = "movie.swf";
    #pendingVolume: number | null = null;

    constructor(hostElement: HTMLElement) {
        this.#hostElement = hostElement;
    }

    get active(): boolean {
        return this.#controller !== null;
    }

    get readyState(): ReadyState {
        return this.#readyState;
    }

    get metadata(): MovieMetadata | null {
        return this.#controller ? this.#controller.metadata : null;
    }

    get loadedConfig(): URLLoadOptions | DataLoadOptions | null {
        return this.#loadedConfig;
    }

    get isPlaying(): boolean {
        return this.#controller ? this.#controller.isPlaying : false;
    }

    get volume(): number {
        return this.#controller ? this.#controller.volume : 1;
    }

    set volume(value: number) {
        if (Number.isFinite(value)) {
            this.#pendingVolume = Math.max(0, Math.min(1, value));
        }
        if (this.#controller) {
            this.#controller.volume = value;
        }
    }

    get percentLoaded(): number {
        return this.#readyState === ReadyState.Loaded ? 100 : 0;
    }

    get legacyFSCommandHandler():
        | ((command: string, args: string) => void)
        | null {
        return this.#legacyFSCommandHandler;
    }

    setLegacyFSCommandHandler(
        value: ((command: string, args: string) => void) | null,
    ): void {
        if (this.#legacyFSCommandHandler) {
            this.#controller?.removeFSCommandHandler(
                this.#legacyFSCommandHandler,
            );
        }
        this.#legacyFSCommandHandler = value;
        if (value) {
            this.#controller?.addFSCommandHandler(value);
        }
    }

    addFSCommandHandler(
        handler: (command: string, args: string) => void,
    ): void {
        this.#fsCommandHandlers.push(handler);
        this.#controller?.addFSCommandHandler(handler);
    }

    setTraceObserver(observer: ((message: string) => void) | null): void {
        this.#traceObserver = observer;
        this.#controller?.setTraceObserver(observer);
    }

    play(): void {
        this.#controller?.play();
    }

    pause(): void {
        this.#controller?.pause();
    }

    destroy(): void {
        this.#loadGeneration++;
        this.#readyState = ReadyState.HaveNothing;
        this.#loadedConfig = null;
        this.#lastLoadOptions = null;
        this.#swfBytes = null;
        this.#swfFilename = "movie.swf";
        this.#controller?.destroy();
        this.#controller = null;
        const presenter = this.#gpuPresenter;
        this.#gpuPresenter = null;
        this.#gpuPresenterPromise = null;
        try {
            presenter?.free?.();
        } catch {
            // Ignore double-free / already-dropped WASM handle
        }
        if (presenter && this.#canvas) {
            try {
                const gl = this.#canvas.getContext("webgl2");
                gl?.getExtension("WEBGL_lose_context")?.loseContext();
            } catch {
                // Ignore WebGL context release errors
            }
        }
        this.#canvas?.remove();
        this.#canvas = null;
    }

    async reload(): Promise<void> {
        if (this.#lastLoadOptions !== null) {
            await this.load(this.#lastLoadOptions);
        }
    }

    async load(
        options: DeterministicLoadOptions,
    ): Promise<void> {
        const controller = this.#requireController();
        this.#lastLoadOptions = options;
        this.#readyState = ReadyState.Loading;
        const normalizedLoadedConfig: URLLoadOptions | DataLoadOptions =
            typeof options === "string" ? { url: options } : options;
        const loadParams =
            typeof options !== "string" && "parameters" in options
                ? options.parameters
                : undefined;
        const loadGen = ++this.#loadGeneration;
        const isStale = (): boolean =>
            loadGen !== this.#loadGeneration || this.#controller !== controller;

        try {
            const hostCfg = (
                this.#hostElement as unknown as {
                    config?: {
                        base?: unknown;
                        wmode?: unknown;
                        backgroundColor?: unknown;
                        letterbox?: unknown;
                    };
                }
            ).config;
            const globalCfg = (
                globalThis as unknown as {
                    RufflePlayer?: {
                        config?: {
                            base?: unknown;
                            wmode?: unknown;
                            backgroundColor?: unknown;
                            letterbox?: unknown;
                        };
                    };
                }
            ).RufflePlayer?.config;
            const optObj =
                typeof options !== "string"
                    ? (options as {
                          wmode?: unknown;
                          backgroundColor?: unknown;
                          letterbox?: unknown;
                      })
                    : undefined;
            const rawWmode =
                typeof optObj?.wmode === "string"
                    ? optObj.wmode
                    : typeof hostCfg?.wmode === "string"
                      ? hostCfg.wmode
                      : typeof globalCfg?.wmode === "string"
                        ? globalCfg.wmode
                        : "";
            const isTransparent = rawWmode.trim().toLowerCase() === "transparent";
            const rawLetterbox =
                typeof optObj?.letterbox === "string"
                    ? optObj.letterbox
                    : typeof hostCfg?.letterbox === "string"
                      ? hostCfg.letterbox
                      : typeof globalCfg?.letterbox === "string"
                        ? globalCfg.letterbox
                        : "";
            const letterboxMode = rawLetterbox.trim().toLowerCase();
            const rawBgColor =
                typeof optObj?.backgroundColor === "string"
                    ? optObj.backgroundColor
                    : typeof hostCfg?.backgroundColor === "string"
                      ? hostCfg.backgroundColor
                      : typeof globalCfg?.backgroundColor === "string"
                        ? globalCfg.backgroundColor
                        : "";

            // Start det-vm WASM prewarm and GPU presenter creation BEFORE awaiting
            // SWF network fetches so SWF download, ruffle_web_bg.wasm, and
            // ruffle_det_vm_bg.wasm overlap in parallel instead of serializing.
            const prewarmPromise = controller.prewarm().catch(() => {});
            let attemptedGpuInit = false;
            if (typeof document !== "undefined") {
                const shadowContainer =
                    this.#hostElement.shadowRoot?.querySelector(
                        "#container",
                    ) ?? null;
                if (!this.#canvas) {
                    const canvas = document.createElement("canvas");
                    canvas.tabIndex = 0;
                    canvas.style.width = "100%";
                    canvas.style.height = "100%";
                    canvas.style.objectFit = "contain";
                    canvas.style.display = "block";
                    canvas.style.position = "relative";
                    canvas.style.zIndex = "1";
                    if (shadowContainer) {
                        const playBtn =
                            shadowContainer.querySelector("#play-button");
                        if (playBtn instanceof HTMLElement) {
                            playBtn.style.display = "none";
                        }
                        const unmute =
                            shadowContainer.querySelector("#unmute-overlay");
                        if (unmute instanceof HTMLElement) {
                            unmute.style.display = "none";
                        }
                        shadowContainer.appendChild(canvas);
                    } else {
                        this.#hostElement.appendChild(canvas);
                    }
                    this.#canvas = canvas;
                    this.#gpuPresenterPromise = createRfd2WgpuPresenter(
                        canvas,
                        isTransparent,
                    ).catch(() => null);
                }
                if (this.#canvas) {
                    this.#canvas.style.backgroundColor = isTransparent
                        ? "transparent"
                        : "";
                }
                if (shadowContainer instanceof HTMLElement) {
                    if (isTransparent) {
                        shadowContainer.style.backgroundColor = "transparent";
                    } else if (letterboxMode === "on") {
                        shadowContainer.style.backgroundColor = "#000000";
                    } else if (rawBgColor.trim().length > 0) {
                        shadowContainer.style.backgroundColor = rawBgColor.trim();
                    }
                }
                attemptedGpuInit = this.#gpuPresenterPromise !== null;
            }
            controller.setTransparent(isTransparent);

            let swfBytes: Uint8Array;
            let swfFilename = "movie.swf";
            let explicitSwfUrl = "";
            let fetchUrl = "";
            if (typeof options === "string") {
                fetchUrl = options;
                try {
                    const base =
                        typeof document !== "undefined"
                            ? document.baseURI
                            : "https://ruffle.det/";
                    swfFilename = swfFileName(new URL(options, base));
                } catch {
                    swfFilename = "movie.swf";
                }
                const resp = await fetch(options);
                if (isStale()) {
                    return;
                }
                if (!resp.ok) {
                    throw new Error(
                        `Failed to fetch SWF (${resp.status}): ${options}`,
                    );
                }
                swfBytes = new Uint8Array(await resp.arrayBuffer());
            } else if ("data" in options && options.data !== undefined) {
                const optUrl =
                    "url" in options &&
                    typeof (options as { url?: unknown }).url === "string"
                        ? (options as { url: string }).url.trim()
                        : "";
                if (optUrl.length > 0) {
                    explicitSwfUrl = optUrl;
                } else if (
                    typeof options.swfFileName === "string" &&
                    /^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(
                        options.swfFileName.trim(),
                    )
                ) {
                    explicitSwfUrl = options.swfFileName.trim();
                }
                if (options.swfFileName) {
                    swfFilename = options.swfFileName;
                } else if (explicitSwfUrl) {
                    try {
                        const base =
                            typeof document !== "undefined"
                                ? document.baseURI
                                : "https://ruffle.det/";
                        swfFilename = swfFileName(
                            new URL(explicitSwfUrl, base),
                        );
                    } catch {
                        swfFilename = "movie.swf";
                    }
                }
                const raw = options.data;
                if (raw instanceof Uint8Array) {
                    swfBytes = raw;
                } else if (raw instanceof ArrayBuffer) {
                    swfBytes = new Uint8Array(raw);
                } else if (ArrayBuffer.isView(raw)) {
                    swfBytes = new Uint8Array(
                        raw.buffer,
                        raw.byteOffset,
                        raw.byteLength,
                    );
                } else {
                    swfBytes = new Uint8Array(raw);
                }
            } else if ("url" in options && options.url) {
                fetchUrl = options.url;
                try {
                    const base =
                        typeof document !== "undefined"
                            ? document.baseURI
                            : "https://ruffle.det/";
                    swfFilename = swfFileName(new URL(options.url, base));
                } catch {
                    swfFilename = "movie.swf";
                }
                const resp = await fetch(options.url);
                if (isStale()) {
                    return;
                }
                if (!resp.ok) {
                    throw new Error(
                        `Failed to fetch SWF (${resp.status}): ${options.url}`,
                    );
                }
                swfBytes = new Uint8Array(await resp.arrayBuffer());
            } else {
                throw new Error(
                    "Deterministic load requires a SWF URL or data bytes",
                );
            }

            const hostConfigBase = hostCfg?.base;
            const globalConfigBase = globalCfg?.base;
            const rawBase =
                typeof options !== "string" &&
                "base" in options &&
                typeof options.base === "string" &&
                options.base.trim().length > 0
                    ? options.base
                    : typeof hostConfigBase === "string" &&
                        hostConfigBase.trim().length > 0
                      ? hostConfigBase
                      : typeof globalConfigBase === "string" &&
                          globalConfigBase.trim().length > 0
                        ? globalConfigBase
                        : undefined;
            let effectiveBaseUrl = "";
            if (typeof rawBase === "string" && rawBase.trim().length > 0) {
                effectiveBaseUrl = resolveLoadBaseUrl(
                    rawBase,
                    explicitSwfUrl || fetchUrl || undefined,
                );
            } else if (fetchUrl.length > 0 && controller.hasAssetResolver()) {
                effectiveBaseUrl = resolveLoadBaseUrl(".", fetchUrl);
            }

            await prewarmPromise;
            if (isStale()) {
                return;
            }

            if (typeof document !== "undefined") {
                const gpuPresenter = this.#gpuPresenterPromise
                    ? await this.#gpuPresenterPromise
                    : null;
                gpuPresenter?.set_transparent?.(isTransparent);
                if (!this.#canvas) {
                    try {
                        gpuPresenter?.free?.();
                    } catch {
                        // Ignore cleanup error if destroyed while initializing
                    }
                    return;
                }
                if (attemptedGpuInit && gpuPresenter === null) {
                    // If wgpu acquired a WebGL2 context on `this.#canvas` before failing,
                    // the HTML5 Canvas spec locks that element to WebGL2 so subsequent
                    // `getContext("2d")` calls return `null` (permanent black screen).
                    // Swap in a fresh untouched `<canvas>` for the Canvas2D fallback.
                    const oldCanvas = this.#canvas;
                    const doc =
                        oldCanvas.ownerDocument ??
                        (typeof document !== "undefined" ? document : null);
                    if (doc && typeof doc.createElement === "function") {
                        const freshCanvas = doc.createElement("canvas");
                        if (oldCanvas.id) {
                            freshCanvas.id = oldCanvas.id;
                        }
                        if (oldCanvas.className) {
                            freshCanvas.className = oldCanvas.className;
                        }
                        if (oldCanvas.style?.cssText) {
                            freshCanvas.style.cssText = oldCanvas.style.cssText;
                        }
                        freshCanvas.tabIndex = oldCanvas.tabIndex;
                        freshCanvas.width = oldCanvas.width;
                        freshCanvas.height = oldCanvas.height;
                        const ariaLabel = oldCanvas.getAttribute?.("aria-label");
                        if (ariaLabel !== null && ariaLabel !== undefined) {
                            freshCanvas.setAttribute("aria-label", ariaLabel);
                        }
                        if (typeof oldCanvas.replaceWith === "function") {
                            oldCanvas.replaceWith(freshCanvas);
                        } else if (oldCanvas.parentNode) {
                            oldCanvas.parentNode.replaceChild(
                                freshCanvas,
                                oldCanvas,
                            );
                        }
                        this.#canvas = freshCanvas;
                    }
                    this.#gpuPresenterPromise = null;
                }
                this.#gpuPresenter = gpuPresenter;
                if (isStale()) {
                    return;
                }
                const vkEl =
                    this.#hostElement.shadowRoot?.querySelector(
                        "#virtual-keyboard",
                    ) ?? null;
                controller.attachCanvas(
                    this.#canvas,
                    vkEl instanceof HTMLInputElement ? vkEl : null,
                    this.#gpuPresenter,
                );
            }

            if (isStale()) {
                return;
            }
            // Pass `explicitSwfUrl` when provided alongside `data` (sitelocks / custom URL),
            // or empty `swfUrl` for URL-fetched loads so cross-origin & `data:` parity is preserved
            // unless `config.swfUrl` is explicitly set. Always forward resolved `base` URL.
            await controller.loadSwf(
                swfBytes,
                explicitSwfUrl,
                [],
                loadParams,
                effectiveBaseUrl,
            );
            if (!isStale()) {
                this.#swfBytes = new Uint8Array(swfBytes);
                this.#swfFilename = swfFilename;
                this.#loadedConfig = normalizedLoadedConfig;
                this.#readyState = ReadyState.Loaded;
                this.#hostElement.dispatchEvent(new Event("loadedmetadata"));
                this.#hostElement.dispatchEvent(new Event("loadeddata"));
            }
            // Only destroy if the element disconnected or replaced `#controller`;
            // an overlapping newer `load()` shares the same active controller instance.
            if (this.#controller !== controller) {
                controller.destroy();
            }
        } catch (err) {
            if (!isStale()) {
                this.#readyState = ReadyState.HaveNothing;
            }
            throw err;
        }
    }

    async downloadSwf(): Promise<void> {
        if (!this.#swfBytes || typeof document === "undefined") {
            return;
        }
        const copy = new Uint8Array(this.#swfBytes.byteLength);
        copy.set(this.#swfBytes);
        const blob = new Blob([copy], {
            type: "application/x-shockwave-flash",
        });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.style.display = "none";
        a.href = url;
        a.download = this.#swfFilename;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
    }

    #requireController(): DeterministicControllerImpl {
        if (!this.#controller) {
            throw new Error(
                "Deterministic mode is not configured. Call configureDeterminism({ seed, startEpochMs, fixedFps? }) first.",
            );
        }
        return this.#controller;
    }

    configureDeterminism(
        config: DeterminismConfig,
        fallbackVolume: number = 1,
    ): void {
        const wantWorker =
            config.worker === true && typeof Worker !== "undefined";
        if (
            this.#controller &&
            this.#controller.isWorkerMode !== wantWorker
        ) {
            this.#controller.destroy();
            this.#controller = null;
        }
        if (!this.#controller) {
            this.#controller = wantWorker
                ? new DeterministicWorkerClient()
                : new DeterministicController();
            this.#controller.volume =
                this.#pendingVolume !== null
                    ? this.#pendingVolume
                    : fallbackVolume;
            if (this.#traceObserver !== null) {
                this.#controller.setTraceObserver(this.#traceObserver);
            }
            if (this.#legacyFSCommandHandler !== null) {
                this.#controller.addFSCommandHandler(
                    this.#legacyFSCommandHandler,
                );
            }
            for (const handler of this.#fsCommandHandlers) {
                this.#controller.addFSCommandHandler(handler);
            }
        }
        this.#controller.configureDeterminism(config);
    }

    captureBaseline(): void {
        this.#requireController().captureBaseline();
    }

    stepFrame(
        inputs?: ReplayInputEvent[],
        options?: StepFrameOptions,
    ): Uint8Array | null {
        return this.#requireController().stepFrame(inputs, options);
    }

    async stepFrameAsync(
        inputs?: ReplayInputEvent[],
        options?: StepFrameOptions,
    ): Promise<Uint8Array | null> {
        return this.#requireController().stepFrameAsync(inputs, options);
    }

    hasPendingAssetRequests(): boolean {
        return this.#requireController().hasPendingAssetRequests();
    }

    getPendingAssetRequests(): VirtualAssetRequest[] {
        return this.#requireController().getPendingAssetRequests();
    }

    async resolvePendingAssets(): Promise<number> {
        return this.#requireController().resolvePendingAssets();
    }

    provideVirtualAsset(
        url: string,
        data: Uint8Array | ArrayBuffer | ArrayLike<number>,
        finalUrl?: string,
    ): void {
        this.#requireController().provideVirtualAsset(url, data, finalUrl);
    }

    failVirtualAsset(url: string, errorMessage?: string): void {
        this.#requireController().failVirtualAsset(url, errorMessage);
    }

    async saveStateDelta(options?: SaveStateOptions): Promise<Uint8Array> {
        return this.#requireController().saveStateDelta(options);
    }

    async loadStateDelta(blob: Uint8Array): Promise<LoadStateResult> {
        return this.#requireController().loadStateDelta(blob);
    }

    getStateHash(): string {
        return this.#requireController().getStateHash();
    }

    getLogicalStateHash(): string {
        return this.#requireController().getLogicalStateHash();
    }

    getFrameIndex(): number {
        return this.#requireController().getFrameIndex();
    }

    async exportReplay(options?: ExportReplayOptions): Promise<Uint8Array> {
        return this.#requireController().exportReplay(options);
    }

    async loadReplay(blob: Uint8Array): Promise<ReplayHeader> {
        return this.#requireController().loadReplay(blob);
    }

    playReplay(): void {
        this.#requireController().playReplay();
    }

    pauseReplay(): void {
        this.#requireController().pauseReplay();
    }

    setReplaySpeed(speed: number): void {
        this.#requireController().setReplaySpeed(speed);
    }

    setPlaybackSpeed(speed: number): void {
        this.#requireController().setPlaybackSpeed(speed);
    }

    getPlaybackSpeed(): number {
        return this.#requireController().getPlaybackSpeed();
    }

    async seekReplay(targetFrame: number): Promise<void> {
        return this.#requireController().seekReplay(targetFrame);
    }

    takeOverReplay(): void {
        this.#requireController().takeOverReplay();
    }

    getReplayState(): ReplayPlaybackState {
        return this.#requireController().getReplayState();
    }

    captureReplayCheckpoint(): void {
        this.#requireController().captureReplayCheckpoint();
    }

    startLiveLoop(): void {
        this.#requireController().startLiveLoop();
    }

    stopLiveLoop(): void {
        this.#requireController().stopLiveLoop();
    }

    enableRollbackBuffer(
        capacityFrames?: number,
        snapshotInterval?: number,
    ): void {
        this.#requireController().enableRollbackBuffer(
            capacityFrames,
            snapshotInterval,
        );
    }

    async rollbackAndResimulate(
        targetFrame: number,
        correctedInputs:
            | Map<number, ReplayInputEvent[]>
            | Record<number, ReplayInputEvent[]>,
        options?: RollbackOptions,
    ): Promise<void> {
        return this.#requireController().rollbackAndResimulate(
            targetFrame,
            correctedInputs,
            options,
        );
    }

    async exportSols(): Promise<Array<[string, Uint8Array]>> {
        return this.#requireController().exportSols();
    }

    async importSols(
        sols: Array<[string, Uint8Array | number[]]>,
        options?: ImportSolsOptions,
    ): Promise<void> {
        return this.#requireController().importSols(sols, options);
    }

    async renderFrameRgba(): Promise<FrameRgbaResult> {
        return this.#requireController().renderFrameRgba();
    }

    releaseAllInputs(): void {
        this.#requireController().releaseAllInputs();
    }

    getHeldInputs(): HeldInputsSnapshot {
        return this.#requireController().getHeldInputs();
    }

    async rewindFrames(frames: number): Promise<number> {
        return this.#requireController().rewindFrames(frames);
    }

    async seekLiveFrame(targetFrame: number): Promise<number> {
        return this.#requireController().seekLiveFrame(targetFrame);
    }

    on<K extends DeterministicEventName>(
        event: K,
        listener: DeterministicEventListener<K>,
    ): () => void {
        return this.#requireController().on(event, listener);
    }

    off<K extends DeterministicEventName>(
        event: K,
        listener: DeterministicEventListener<K>,
    ): void {
        this.#requireController().off(event, listener);
    }

    stepFrames(count: number, options?: StepFramesOptions): number {
        return this.#requireController().stepFrames(count, options);
    }

    stepUntil(
        targetOrPredicate: number | StepUntilPredicate,
        options?: StepUntilOptions,
    ): number {
        return this.#requireController().stepUntil(targetOrPredicate, options);
    }

    stepUntilAsync(
        targetOrPredicate: number | StepUntilPredicate,
        options?: StepUntilOptions,
    ): Promise<number> {
        return this.#requireController().stepUntilAsync(
            targetOrPredicate,
            options,
        );
    }

    getLastFrameDigests(): FrameDigests | null {
        return this.#requireController().getLastFrameDigests();
    }

    getRecordedEvents(
        fromFrame?: number,
        toFrame?: number,
    ): StampedReplayEvent[] {
        return this.#requireController().getRecordedEvents(fromFrame, toFrame);
    }

    getMemoryStats(): DeterministicMemoryStats {
        return this.#requireController().getMemoryStats();
    }

    getVirtualTimeMs(): VirtualTimeSnapshot {
        return this.#requireController().getVirtualTimeMs();
    }

    didLastFrameHitOpLimit(): boolean {
        return this.#requireController().didLastFrameHitOpLimit();
    }
}

/**
 * Base custom-element class providing all `DeterministicPlayerAPI` methods
 * backed by a `DeterministicPlayerHost` instance.
 */
export abstract class DeterministicElementBase
    extends HTMLElement
    implements DeterministicPlayerAPI
{
    protected readonly _detHost: DeterministicPlayerHost;

    constructor() {
        super();
        this._detHost = new DeterministicPlayerHost(this);
    }

    protected _getDetFallbackVolume(): number {
        return 1;
    }

    configureDeterminism(config: DeterminismConfig): void {
        this._detHost.configureDeterminism(config, this._getDetFallbackVolume());
    }

    captureBaseline(): void {
        this._detHost.captureBaseline();
    }

    stepFrame(
        inputs?: ReplayInputEvent[],
        options?: StepFrameOptions,
    ): Uint8Array | null {
        return this._detHost.stepFrame(inputs, options);
    }

    stepFrameAsync(
        inputs?: ReplayInputEvent[],
        options?: StepFrameOptions,
    ): Promise<Uint8Array | null> {
        return this._detHost.stepFrameAsync(inputs, options);
    }

    hasPendingAssetRequests(): boolean {
        return this._detHost.hasPendingAssetRequests();
    }

    getPendingAssetRequests(): VirtualAssetRequest[] {
        return this._detHost.getPendingAssetRequests();
    }

    resolvePendingAssets(): Promise<number> {
        return this._detHost.resolvePendingAssets();
    }

    provideVirtualAsset(
        url: string,
        data: Uint8Array | ArrayBuffer | ArrayLike<number>,
        finalUrl?: string,
    ): void {
        this._detHost.provideVirtualAsset(url, data, finalUrl);
    }

    failVirtualAsset(url: string, errorMessage?: string): void {
        this._detHost.failVirtualAsset(url, errorMessage);
    }

    saveStateDelta(options?: SaveStateOptions): Promise<Uint8Array> {
        return this._detHost.saveStateDelta(options);
    }

    loadStateDelta(blob: Uint8Array): Promise<LoadStateResult> {
        return this._detHost.loadStateDelta(blob);
    }

    getStateHash(): string {
        return this._detHost.getStateHash();
    }

    getLogicalStateHash(): string {
        return this._detHost.getLogicalStateHash();
    }

    getFrameIndex(): number {
        return this._detHost.getFrameIndex();
    }

    exportReplay(options?: ExportReplayOptions): Promise<Uint8Array> {
        return this._detHost.exportReplay(options);
    }

    loadReplay(blob: Uint8Array): Promise<ReplayHeader> {
        return this._detHost.loadReplay(blob);
    }

    playReplay(): void {
        this._detHost.playReplay();
    }

    pauseReplay(): void {
        this._detHost.pauseReplay();
    }

    setReplaySpeed(speed: number): void {
        this._detHost.setReplaySpeed(speed);
    }

    setPlaybackSpeed(speed: number): void {
        this._detHost.setPlaybackSpeed(speed);
    }

    getPlaybackSpeed(): number {
        return this._detHost.getPlaybackSpeed();
    }

    seekReplay(targetFrame: number): Promise<void> {
        return this._detHost.seekReplay(targetFrame);
    }

    takeOverReplay(): void {
        this._detHost.takeOverReplay();
    }

    getReplayState(): ReplayPlaybackState {
        return this._detHost.getReplayState();
    }

    captureReplayCheckpoint(): void {
        this._detHost.captureReplayCheckpoint();
    }

    startLiveLoop(): void {
        this._detHost.startLiveLoop();
    }

    stopLiveLoop(): void {
        this._detHost.stopLiveLoop();
    }

    enableRollbackBuffer(
        capacityFrames?: number,
        snapshotInterval?: number,
    ): void {
        this._detHost.enableRollbackBuffer(capacityFrames, snapshotInterval);
    }

    rollbackAndResimulate(
        targetFrame: number,
        correctedInputs:
            | Map<number, ReplayInputEvent[]>
            | Record<number, ReplayInputEvent[]>,
        options?: RollbackOptions,
    ): Promise<void> {
        return this._detHost.rollbackAndResimulate(
            targetFrame,
            correctedInputs,
            options,
        );
    }

    exportSols(): Promise<Array<[string, Uint8Array]>> {
        return this._detHost.exportSols();
    }

    importSols(
        sols: Array<[string, Uint8Array | number[]]>,
        options?: ImportSolsOptions,
    ): Promise<void> {
        return this._detHost.importSols(sols, options);
    }

    renderFrameRgba(): Promise<FrameRgbaResult> {
        return this._detHost.renderFrameRgba();
    }

    releaseAllInputs(): void {
        this._detHost.releaseAllInputs();
    }

    getHeldInputs(): HeldInputsSnapshot {
        return this._detHost.getHeldInputs();
    }

    rewindFrames(frames: number): Promise<number> {
        return this._detHost.rewindFrames(frames);
    }

    seekLiveFrame(targetFrame: number): Promise<number> {
        return this._detHost.seekLiveFrame(targetFrame);
    }

    on<K extends DeterministicEventName>(
        event: K,
        listener: DeterministicEventListener<K>,
    ): () => void {
        return this._detHost.on(event, listener);
    }

    off<K extends DeterministicEventName>(
        event: K,
        listener: DeterministicEventListener<K>,
    ): void {
        this._detHost.off(event, listener);
    }

    stepFrames(count: number, options?: StepFramesOptions): number {
        return this._detHost.stepFrames(count, options);
    }

    stepUntil(
        targetOrPredicate: number | StepUntilPredicate,
        options?: StepUntilOptions,
    ): number {
        return this._detHost.stepUntil(targetOrPredicate, options);
    }

    stepUntilAsync(
        targetOrPredicate: number | StepUntilPredicate,
        options?: StepUntilOptions,
    ): Promise<number> {
        return this._detHost.stepUntilAsync(targetOrPredicate, options);
    }

    getLastFrameDigests(): FrameDigests | null {
        return this._detHost.getLastFrameDigests();
    }

    getRecordedEvents(
        fromFrame?: number,
        toFrame?: number,
    ): StampedReplayEvent[] {
        return this._detHost.getRecordedEvents(fromFrame, toFrame);
    }

    getMemoryStats(): DeterministicMemoryStats {
        return this._detHost.getMemoryStats();
    }

    getVirtualTimeMs(): VirtualTimeSnapshot {
        return this._detHost.getVirtualTimeMs();
    }

    didLastFrameHitOpLimit(): boolean {
        return this._detHost.didLastFrameHitOpLimit();
    }
}

/**
 * Base class forwarding `DeterministicPlayerAPI` methods to a target host,
 * keeping `PlayerV1Impl` minimal.
 */
export class DeterministicApiForwarder implements DeterministicPlayerAPI {
    readonly #apiTarget: DeterministicPlayerAPI;

    constructor(apiTarget: DeterministicPlayerAPI) {
        this.#apiTarget = apiTarget;
    }

    configureDeterminism(config: DeterminismConfig): void {
        this.#apiTarget.configureDeterminism(config);
    }

    captureBaseline(): void {
        this.#apiTarget.captureBaseline();
    }

    stepFrame(
        inputs?: ReplayInputEvent[],
        options?: StepFrameOptions,
    ): Uint8Array | null {
        return this.#apiTarget.stepFrame(inputs, options);
    }

    stepFrameAsync(
        inputs?: ReplayInputEvent[],
        options?: StepFrameOptions,
    ): Promise<Uint8Array | null> {
        return this.#apiTarget.stepFrameAsync(inputs, options);
    }

    hasPendingAssetRequests(): boolean {
        return this.#apiTarget.hasPendingAssetRequests();
    }

    getPendingAssetRequests(): VirtualAssetRequest[] {
        return this.#apiTarget.getPendingAssetRequests();
    }

    resolvePendingAssets(): Promise<number> {
        return this.#apiTarget.resolvePendingAssets();
    }

    provideVirtualAsset(
        url: string,
        data: Uint8Array | ArrayBuffer | ArrayLike<number>,
        finalUrl?: string,
    ): void {
        this.#apiTarget.provideVirtualAsset(url, data, finalUrl);
    }

    failVirtualAsset(url: string, errorMessage?: string): void {
        this.#apiTarget.failVirtualAsset(url, errorMessage);
    }

    saveStateDelta(options?: SaveStateOptions): Promise<Uint8Array> {
        return this.#apiTarget.saveStateDelta(options);
    }

    loadStateDelta(blob: Uint8Array): Promise<LoadStateResult> {
        return this.#apiTarget.loadStateDelta(blob);
    }

    getStateHash(): string {
        return this.#apiTarget.getStateHash();
    }

    getLogicalStateHash(): string {
        return this.#apiTarget.getLogicalStateHash();
    }

    getFrameIndex(): number {
        return this.#apiTarget.getFrameIndex();
    }

    exportReplay(options?: ExportReplayOptions): Promise<Uint8Array> {
        return this.#apiTarget.exportReplay(options);
    }

    loadReplay(blob: Uint8Array): Promise<ReplayHeader> {
        return this.#apiTarget.loadReplay(blob);
    }

    playReplay(): void {
        this.#apiTarget.playReplay();
    }

    pauseReplay(): void {
        this.#apiTarget.pauseReplay();
    }

    setReplaySpeed(speed: number): void {
        this.#apiTarget.setReplaySpeed(speed);
    }

    setPlaybackSpeed(speed: number): void {
        this.#apiTarget.setPlaybackSpeed(speed);
    }

    getPlaybackSpeed(): number {
        return this.#apiTarget.getPlaybackSpeed();
    }

    seekReplay(targetFrame: number): Promise<void> {
        return this.#apiTarget.seekReplay(targetFrame);
    }

    takeOverReplay(): void {
        this.#apiTarget.takeOverReplay();
    }

    getReplayState(): ReplayPlaybackState {
        return this.#apiTarget.getReplayState();
    }

    captureReplayCheckpoint(): void {
        this.#apiTarget.captureReplayCheckpoint();
    }

    startLiveLoop(): void {
        this.#apiTarget.startLiveLoop();
    }

    stopLiveLoop(): void {
        this.#apiTarget.stopLiveLoop();
    }

    enableRollbackBuffer(
        capacityFrames?: number,
        snapshotInterval?: number,
    ): void {
        this.#apiTarget.enableRollbackBuffer(capacityFrames, snapshotInterval);
    }

    rollbackAndResimulate(
        targetFrame: number,
        correctedInputs:
            | Map<number, ReplayInputEvent[]>
            | Record<number, ReplayInputEvent[]>,
        options?: RollbackOptions,
    ): Promise<void> {
        return this.#apiTarget.rollbackAndResimulate(
            targetFrame,
            correctedInputs,
            options,
        );
    }

    exportSols(): Promise<Array<[string, Uint8Array]>> {
        return this.#apiTarget.exportSols();
    }

    importSols(
        sols: Array<[string, Uint8Array | number[]]>,
        options?: ImportSolsOptions,
    ): Promise<void> {
        return this.#apiTarget.importSols(sols, options);
    }

    renderFrameRgba(): Promise<FrameRgbaResult> {
        return this.#apiTarget.renderFrameRgba();
    }

    releaseAllInputs(): void {
        this.#apiTarget.releaseAllInputs();
    }

    getHeldInputs(): HeldInputsSnapshot {
        return this.#apiTarget.getHeldInputs();
    }

    rewindFrames(frames: number): Promise<number> {
        return this.#apiTarget.rewindFrames(frames);
    }

    seekLiveFrame(targetFrame: number): Promise<number> {
        return this.#apiTarget.seekLiveFrame(targetFrame);
    }

    on<K extends DeterministicEventName>(
        event: K,
        listener: DeterministicEventListener<K>,
    ): () => void {
        return this.#apiTarget.on(event, listener);
    }

    off<K extends DeterministicEventName>(
        event: K,
        listener: DeterministicEventListener<K>,
    ): void {
        this.#apiTarget.off(event, listener);
    }

    stepFrames(count: number, options?: StepFramesOptions): number {
        return this.#apiTarget.stepFrames(count, options);
    }

    stepUntil(
        targetOrPredicate: number | StepUntilPredicate,
        options?: StepUntilOptions,
    ): number {
        return this.#apiTarget.stepUntil(targetOrPredicate, options);
    }

    stepUntilAsync(
        targetOrPredicate: number | StepUntilPredicate,
        options?: StepUntilOptions,
    ): Promise<number> {
        return this.#apiTarget.stepUntilAsync(targetOrPredicate, options);
    }

    getLastFrameDigests(): FrameDigests | null {
        return this.#apiTarget.getLastFrameDigests();
    }

    getRecordedEvents(
        fromFrame?: number,
        toFrame?: number,
    ): StampedReplayEvent[] {
        return this.#apiTarget.getRecordedEvents(fromFrame, toFrame);
    }

    getMemoryStats(): DeterministicMemoryStats {
        return this.#apiTarget.getMemoryStats();
    }

    getVirtualTimeMs(): VirtualTimeSnapshot {
        return this.#apiTarget.getVirtualTimeMs();
    }

    didLastFrameHitOpLimit(): boolean {
        return this.#apiTarget.didLastFrameHitOpLimit();
    }
}
