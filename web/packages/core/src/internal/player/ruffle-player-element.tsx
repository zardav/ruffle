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
import type {
    DeterminismConfig,
    LoadStateResult,
    ReplayHeader,
    ReplayInputEvent,
    ReplayPlaybackState,
    RollbackOptions,
    StepFrameOptions,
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
    #lastDetLoadOptions: string | URLLoadOptions | DataLoadOptions | null =
        null;

    get onFSCommand(): ((command: string, args: string) => void) | null {
        return this.#legacyFSCommandHandler;
    }

    set onFSCommand(value: ((command: string, args: string) => void) | null) {
        this.#legacyFSCommandHandler = value;
    }

    get readyState(): ReadyState {
        return this.#inner._readyState;
    }

    get metadata(): MovieMetadata | null {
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
        this.#lastDetLoadOptions = null;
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
        const loadGen = ++this.#detLoadGeneration;
        const isStale = (): boolean =>
            loadGen !== this.#detLoadGeneration ||
            this.#detController !== controller;

        let swfBytes: Uint8Array;
        let swfUrl = "file:///movie.swf";
        if (typeof options === "string") {
            swfUrl = options;
            const resp = await fetch(options);
            if (isStale()) {
                return;
            }
            if (!resp.ok) {
                throw new Error(`Failed to fetch SWF (${resp.status}): ${options}`);
            }
            swfBytes = new Uint8Array(await resp.arrayBuffer());
        } else if ("data" in options && options.data !== undefined) {
            const raw = options.data;
            if (raw instanceof Uint8Array) {
                swfBytes = raw;
            } else if (raw instanceof ArrayBuffer) {
                swfBytes = new Uint8Array(raw);
            } else if (ArrayBuffer.isView(raw)) {
                swfBytes = new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
            } else {
                swfBytes = new Uint8Array(raw);
            }
            if (options.swfFileName) {
                swfUrl = options.swfFileName;
            }
        } else if ("url" in options && options.url) {
            swfUrl = options.url;
            const resp = await fetch(options.url);
            if (isStale()) {
                return;
            }
            if (!resp.ok) {
                throw new Error(`Failed to fetch SWF (${resp.status}): ${options.url}`);
            }
            swfBytes = new Uint8Array(await resp.arrayBuffer());
        } else {
            throw new Error("Deterministic load requires a SWF URL or data bytes");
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
                canvas.style.display = "block";
                canvas.style.position = "relative";
                canvas.style.zIndex = "1";
                const shadowContainer =
                    this.shadowRoot?.querySelector("#container") ?? null;
                if (shadowContainer) {
                    const playBtn = shadowContainer.querySelector("#play-button");
                    if (playBtn instanceof HTMLElement) {
                        playBtn.style.display = "none";
                    }
                    const unmute = shadowContainer.querySelector("#unmute-overlay");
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
        await controller.loadSwf(swfBytes, swfUrl);
        // Only destroy if the element disconnected or replaced `#detController`;
        // an overlapping newer `load()` shares the same active controller instance.
        if (this.#detController !== controller) {
            controller.destroy();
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

    async saveStateDelta(): Promise<Uint8Array> {
        return await this.#requireDetController().saveStateDelta();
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

    setReplaySpeed(speed: 1 | 2 | 4): void {
        this.#requireDetController().setReplaySpeed(speed);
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
        this.#inner.traceObserver = observer;
    }

    protected debugPlayerInfo(): string {
        return "";
    }

    public PercentLoaded(): number {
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
