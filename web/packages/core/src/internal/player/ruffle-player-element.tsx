import type {
    DataLoadOptions,
    URLLoadOptions,
} from "../../public/config/index.js";
import {
    MovieMetadata,
    PlayerElement,
    ReadyState,
} from "../../public/player/index.js";
import { InnerPlayer } from "./inner.js";
import { APIVersions } from "../../public/player/index.js";
import { PlayerV1Impl } from "./impl_v1.js";
import { DeterministicController } from "../../deterministic/controller.js";
import { swfFileName } from "../../swf-utils.js";
import type {
    DeterminismConfig,
    DeterministicEventListener,
    DeterministicEventName,
    DeterministicMemoryStats,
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
    VirtualTimeSnapshot,
} from "../../deterministic/types.js";

/**
 * The ruffle player element that should be inserted onto the page.
 *
 * This element will represent the rendered and intractable flash movie.
 */
export class RufflePlayerElement extends HTMLElement implements PlayerElement {
    #inner: InnerPlayer;
    #legacyFSCommandHandler: ((command: string, args: string) => void) | null =
        null;
    #detController: DeterministicController | null = null;
    #detCanvas: HTMLCanvasElement | null = null;
    #detLoadGeneration = 0;
    #detReadyState: ReadyState = ReadyState.HaveNothing;
    #detLoadedConfig: URLLoadOptions | DataLoadOptions | null = null;
    #detTraceObserver: ((message: string) => void) | null = null;
    #detFsCommandHandlers: Array<(command: string, args: string) => void> = [];
    #lastDetLoadOptions: string | URLLoadOptions | DataLoadOptions | null =
        null;
    #detSwfBytes: Uint8Array | null = null;
    #detSwfFilename = "movie.swf";
    #detPendingVolume: number | null = null;

    get onFSCommand(): ((command: string, args: string) => void) | null {
        return this.#legacyFSCommandHandler;
    }

    set onFSCommand(value: ((command: string, args: string) => void) | null) {
        if (this.#legacyFSCommandHandler) {
            this.#detController?.removeFSCommandHandler(
                this.#legacyFSCommandHandler,
            );
        }
        this.#legacyFSCommandHandler = value;
        if (value) {
            this.#detController?.addFSCommandHandler(value);
        }
    }

    addFSCommandHandler(
        handler: (command: string, args: string) => void,
    ): void {
        this.#detFsCommandHandlers.push(handler);
        this.#detController?.addFSCommandHandler(handler);
        this.#inner.addFSCommandHandler(handler);
    }

    get readyState(): ReadyState {
        if (this.#detController) {
            return this.#detReadyState;
        }
        return this.#inner._readyState;
    }

    get metadata(): MovieMetadata | null {
        if (this.#detController) {
            return this.#detController.metadata;
        }
        return this.#inner.metadata;
    }

    constructor() {
        super();
        this.#inner = new InnerPlayer(
            this,
            () => this.debugPlayerInfo(),
            (name) => {
                try {
                    Object.defineProperty(this, name, {
                        value: (...args: unknown[]) => {
                            return this.#inner.callExternalInterface(
                                name,
                                args,
                            );
                        },
                        configurable: true,
                    });
                } catch (error) {
                    console.warn(
                        `Error setting ExternalInterface legacy callback for ${name}`,
                        error,
                    );
                }
            },
        );
        this.#inner.addFSCommandHandler((command, args) => {
            this.#legacyFSCommandHandler?.(command, args);
        });
    }

    ruffle<V extends keyof APIVersions = 1>(version?: V): APIVersions[V] {
        const v = version ?? 1;
        if (v === 1) {
            return new PlayerV1Impl(this.#inner, this) as APIVersions[V];
        }
        throw new Error(`Version ${version} not supported.`);
    }

    get loadedConfig(): URLLoadOptions | DataLoadOptions | null {
        if (this.#detController) {
            return this.#detLoadedConfig;
        }
        return this.#inner.loadedConfig ?? null;
    }

    connectedCallback(): void {
        this.#inner.updateStyles();
    }

    static get observedAttributes(): string[] {
        return ["width", "height", "align"];
    }

    attributeChangedCallback(
        name: string,
        _oldValue: string | undefined,
        _newValue: string | undefined,
    ): void {
        if (RufflePlayerElement.observedAttributes.includes(name)) {
            this.#inner.updateStyles();
        }
    }

    disconnectedCallback(): void {
        this.#detLoadGeneration++;
        this.#detReadyState = ReadyState.HaveNothing;
        this.#detLoadedConfig = null;
        this.#lastDetLoadOptions = null;
        this.#detSwfBytes = null;
        this.#detSwfFilename = "movie.swf";
        this.#detController?.destroy();
        this.#detController = null;
        this.#detCanvas?.remove();
        this.#detCanvas = null;
        this.#inner.destroy();
    }

    async reload(): Promise<void> {
        if (this.#detController) {
            if (this.#lastDetLoadOptions !== null) {
                await this.#loadDeterministic(this.#lastDetLoadOptions);
            }
            return;
        }
        await this.#inner.reload();
    }

    async load(
        options: string | URLLoadOptions | DataLoadOptions,
        isPolyfillElement: boolean = false,
    ): Promise<void> {
        if (this.#detController) {
            await this.#loadDeterministic(options);
            return;
        }
        await this.#inner.load(options, isPolyfillElement);
    }

    async #loadDeterministic(
        options: string | URLLoadOptions | DataLoadOptions,
    ): Promise<void> {
        const controller = this.#requireDetController();
        this.#lastDetLoadOptions = options;
        this.#detReadyState = ReadyState.Loading;
        const normalizedLoadedConfig: URLLoadOptions | DataLoadOptions =
            typeof options === "string" ? { url: options } : options;
        const loadParams =
            typeof options !== "string" && "parameters" in options
                ? options.parameters
                : undefined;
        const loadGen = ++this.#detLoadGeneration;
        const isStale = (): boolean =>
            loadGen !== this.#detLoadGeneration ||
            this.#detController !== controller;

        try {
            let swfBytes: Uint8Array;
            let swfFilename = "movie.swf";
            if (typeof options === "string") {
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
                swfFilename = options.swfFileName || "movie.swf";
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

            if (isStale()) {
                return;
            }

            if (typeof document !== "undefined") {
                if (!this.#detCanvas) {
                    const canvas = document.createElement("canvas");
                    canvas.tabIndex = 0;
                    canvas.style.width = "100%";
                    canvas.style.height = "100%";
                    canvas.style.objectFit = "contain";
                    canvas.style.display = "block";
                    canvas.style.position = "relative";
                    canvas.style.zIndex = "1";
                    const shadowContainer =
                        this.shadowRoot?.querySelector("#container") ?? null;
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
                        this.appendChild(canvas);
                    }
                    this.#detCanvas = canvas;
                }
                controller.attachCanvas(this.#detCanvas);
            }

            if (isStale()) {
                return;
            }
            // Pass empty `swfUrl` so the deterministic VM uses `config.swfUrl` if explicitly
            // configured or derives the canonical content-addressed URL
            // `https://ruffle.det/<swf_sha256>/movie.swf` for cross-origin / `data:` parity.
            await controller.loadSwf(swfBytes, "", [], loadParams);
            if (!isStale()) {
                this.#detSwfBytes = new Uint8Array(swfBytes);
                this.#detSwfFilename = swfFilename;
                this.#detLoadedConfig = normalizedLoadedConfig;
                this.#detReadyState = ReadyState.Loaded;
                this.dispatchEvent(new Event("loadedmetadata"));
                this.dispatchEvent(new Event("loadeddata"));
            }
            // Only destroy if the element disconnected or replaced `#detController`;
            // an overlapping newer `load()` shares the same active controller instance.
            if (this.#detController !== controller) {
                controller.destroy();
            }
        } catch (err) {
            if (!isStale()) {
                this.#detReadyState = ReadyState.HaveNothing;
            }
            throw err;
        }
    }

    #requireDetController(): DeterministicController {
        if (!this.#detController) {
            throw new Error(
                "Deterministic mode is not configured. Call configureDeterminism({ seed, startEpochMs, fixedFps? }) first.",
            );
        }
        return this.#detController;
    }

    configureDeterminism(config: DeterminismConfig): void {
        if (!this.#detController) {
            this.#detController = new DeterministicController();
            this.#detController.volume =
                this.#detPendingVolume !== null
                    ? this.#detPendingVolume
                    : this.#inner.volume;
            if (this.#detTraceObserver !== null) {
                this.#detController.setTraceObserver(this.#detTraceObserver);
            }
            if (this.#legacyFSCommandHandler !== null) {
                this.#detController.addFSCommandHandler(
                    this.#legacyFSCommandHandler,
                );
            }
            for (const handler of this.#detFsCommandHandlers) {
                this.#detController.addFSCommandHandler(handler);
            }
        }
        this.#detController.configureDeterminism(config);
    }

    captureBaseline(): void {
        this.#requireDetController().captureBaseline();
    }

    stepFrame(
        inputs?: ReplayInputEvent[],
        options?: StepFrameOptions,
    ): Uint8Array | null {
        return this.#requireDetController().stepFrame(inputs, options);
    }

    async saveStateDelta(options?: SaveStateOptions): Promise<Uint8Array> {
        return await this.#requireDetController().saveStateDelta(options);
    }

    async loadStateDelta(blob: Uint8Array): Promise<LoadStateResult> {
        return await this.#requireDetController().loadStateDelta(blob);
    }

    getStateHash(): string {
        return this.#requireDetController().getStateHash();
    }

    getLogicalStateHash(): string {
        return this.#requireDetController().getLogicalStateHash();
    }

    getFrameIndex(): number {
        return this.#requireDetController().getFrameIndex();
    }

    async exportReplay(): Promise<Uint8Array> {
        return await this.#requireDetController().exportReplay();
    }

    async loadReplay(blob: Uint8Array): Promise<ReplayHeader> {
        return await this.#requireDetController().loadReplay(blob);
    }

    playReplay(): void {
        this.#requireDetController().playReplay();
    }

    pauseReplay(): void {
        this.#requireDetController().pauseReplay();
    }

    setReplaySpeed(speed: number): void {
        this.#requireDetController().setReplaySpeed(speed);
    }

    setPlaybackSpeed(speed: number): void {
        this.#requireDetController().setPlaybackSpeed(speed);
    }

    getPlaybackSpeed(): number {
        return this.#requireDetController().getPlaybackSpeed();
    }

    async seekReplay(targetFrame: number): Promise<void> {
        await this.#requireDetController().seekReplay(targetFrame);
    }

    takeOverReplay(): void {
        this.#requireDetController().takeOverReplay();
    }

    getReplayState(): ReplayPlaybackState {
        return this.#requireDetController().getReplayState();
    }

    captureReplayCheckpoint(): void {
        this.#requireDetController().captureReplayCheckpoint();
    }

    startLiveLoop(): void {
        this.#requireDetController().startLiveLoop();
    }

    stopLiveLoop(): void {
        this.#requireDetController().stopLiveLoop();
    }

    enableRollbackBuffer(
        capacityFrames?: number,
        snapshotInterval?: number,
    ): void {
        this.#requireDetController().enableRollbackBuffer(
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
        await this.#requireDetController().rollbackAndResimulate(
            targetFrame,
            correctedInputs,
            options,
        );
    }

    async exportSols(): Promise<Array<[string, Uint8Array]>> {
        return await this.#requireDetController().exportSols();
    }

    async importSols(
        sols: Array<[string, Uint8Array | number[]]>,
        options?: ImportSolsOptions,
    ): Promise<void> {
        await this.#requireDetController().importSols(sols, options);
    }

    async renderFrameRgba(): Promise<FrameRgbaResult> {
        return await this.#requireDetController().renderFrameRgba();
    }

    releaseAllInputs(): void {
        this.#requireDetController().releaseAllInputs();
    }

    getHeldInputs(): HeldInputsSnapshot {
        return this.#requireDetController().getHeldInputs();
    }

    async rewindFrames(frames: number): Promise<number> {
        return await this.#requireDetController().rewindFrames(frames);
    }

    async seekLiveFrame(targetFrame: number): Promise<number> {
        return await this.#requireDetController().seekLiveFrame(targetFrame);
    }

    on<K extends DeterministicEventName>(
        event: K,
        listener: DeterministicEventListener<K>,
    ): () => void {
        return this.#requireDetController().on(event, listener);
    }

    off<K extends DeterministicEventName>(
        event: K,
        listener: DeterministicEventListener<K>,
    ): void {
        this.#requireDetController().off(event, listener);
    }

    stepFrames(count: number, options?: StepFramesOptions): number {
        return this.#requireDetController().stepFrames(count, options);
    }

    stepUntil(
        targetOrPredicate: number | StepUntilPredicate,
        options?: StepUntilOptions,
    ): number {
        return this.#requireDetController().stepUntil(targetOrPredicate, options);
    }

    stepUntilAsync(
        targetOrPredicate: number | StepUntilPredicate,
        options?: StepUntilOptions,
    ): Promise<number> {
        return this.#requireDetController().stepUntilAsync(
            targetOrPredicate,
            options,
        );
    }

    getLastFrameDigests(): FrameDigests | null {
        return this.#requireDetController().getLastFrameDigests();
    }

    getRecordedEvents(
        fromFrame?: number,
        toFrame?: number,
    ): StampedReplayEvent[] {
        return this.#requireDetController().getRecordedEvents(
            fromFrame,
            toFrame,
        );
    }

    getMemoryStats(): DeterministicMemoryStats {
        return this.#requireDetController().getMemoryStats();
    }

    getVirtualTimeMs(): VirtualTimeSnapshot {
        return this.#requireDetController().getVirtualTimeMs();
    }

    didLastFrameHitOpLimit(): boolean {
        return this.#requireDetController().didLastFrameHitOpLimit();
    }

    play(): void {
        if (this.#detController) {
            this.#detController.play();
            return;
        }
        this.#inner.play();
    }

    get isPlaying(): boolean {
        if (this.#detController) {
            return this.#detController.isPlaying;
        }
        return this.#inner.isPlaying;
    }

    get volume(): number {
        if (this.#detController) {
            return this.#detController.volume;
        }
        return this.#inner.volume;
    }

    set volume(value: number) {
        if (Number.isFinite(value)) {
            this.#detPendingVolume = Math.max(0, Math.min(1, value));
        }
        if (this.#detController) {
            this.#detController.volume = value;
            return;
        }
        this.#inner.volume = value;
    }

    get fullscreenEnabled(): boolean {
        return this.#inner.fullscreenEnabled;
    }

    get isFullscreen(): boolean {
        return this.#inner.isFullscreen;
    }

    setFullscreen(isFull: boolean): void {
        this.#inner.setFullscreen(isFull);
    }

    enterFullscreen(): void {
        this.#inner.enterFullscreen();
    }

    exitFullscreen(): void {
        this.#inner.exitFullscreen();
    }

    async downloadSwf(): Promise<void> {
        if (this.#detController) {
            if (!this.#detSwfBytes || typeof document === "undefined") {
                return;
            }
            const copy = new Uint8Array(this.#detSwfBytes.byteLength);
            copy.set(this.#detSwfBytes);
            const blob = new Blob([copy], {
                type: "application/x-shockwave-flash",
            });
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.style.display = "none";
            a.href = url;
            a.download = this.#detSwfFilename;
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
            URL.revokeObjectURL(url);
            return;
        }
        await this.#inner.downloadSwf();
    }

    pause(): void {
        if (this.#detController) {
            this.#detController.pause();
            return;
        }
        this.#inner.pause();
    }

    set traceObserver(observer: ((message: string) => void) | null) {
        this.#detTraceObserver = observer;
        this.#detController?.setTraceObserver(observer);
        this.#inner.traceObserver = observer;
    }

    protected debugPlayerInfo(): string {
        return "";
    }

    public PercentLoaded(): number {
        if (this.#detController) {
            return this.#detReadyState === ReadyState.Loaded ? 100 : 0;
        }
        // [NA] This is a stub - we need to research how this is actually implemented (is it just base swf loadedBytes?)
        if (this.#inner._readyState === ReadyState.Loaded) {
            return 100;
        } else {
            return 0;
        }
    }

    get config(): URLLoadOptions | DataLoadOptions | object {
        return this.#inner.config;
    }

    set config(value: URLLoadOptions | DataLoadOptions | object) {
        this.#inner.config = value;
    }

    displayMessage(message: string): void {
        this.#inner.displayMessage(message);
    }
}

/**
 * Copies attributes and children from another element to a target element.
 * Used by the polyfill elements, RuffleObject and RuffleEmbed.
 *
 * @param element The element to copy all attributes from.
 * @param destination The element to copy all attributes to.
 */
export function copyElement(element: Element, destination: Element): void {
    if (element) {
        for (const attribute of element.attributes) {
            if (attribute.specified) {
                // Issue 468: Chrome "Click to Active Flash" box stomps on title attribute
                if (
                    attribute.name === "title" &&
                    attribute.value === "Adobe Flash Player"
                ) {
                    continue;
                }

                try {
                    destination.setAttribute(attribute.name, attribute.value);
                } catch (_err) {
                    // The embed may have invalid attributes, so handle these gracefully.
                    console.warn(
                        `Unable to set attribute ${attribute.name} on Ruffle instance`,
                    );
                }
            }
        }

        for (const node of Array.from(element.children)) {
            destination.appendChild(node);
        }
    }
}
