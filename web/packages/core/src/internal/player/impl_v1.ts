import { PlayerV1, ReadyState } from "../../public/player/index.js";
import { InnerPlayer } from "./inner.js";
import type {
    DataLoadOptions,
    URLLoadOptions,
} from "../../public/config/index.js";
import type { MovieMetadata } from "../../public/player/index.js";
import {
    DeterministicApiForwarder,
    type DeterministicHostElement,
} from "../../deterministic/player-host.js";

export class PlayerV1Impl
    extends DeterministicApiForwarder
    implements PlayerV1
{
    #inner: InnerPlayer;
    #detHost: DeterministicHostElement;

    constructor(inner: InnerPlayer, detHost: DeterministicHostElement) {
        super(detHost);
        this.#inner = inner;
        this.#detHost = detHost;
    }

    addFSCommandHandler(handler: (command: string, args: string) => void) {
        this.#detHost.addFSCommandHandler(handler);
    }

    get readyState(): ReadyState {
        return this.#detHost.readyState;
    }

    get metadata(): MovieMetadata | null {
        return this.#detHost.metadata;
    }

    get loadedConfig(): URLLoadOptions | DataLoadOptions | null {
        return this.#detHost.loadedConfig;
    }

    async reload(): Promise<void> {
        await this.#detHost.reload();
    }

    async load(
        options:
            | string
            | URLLoadOptions
            | DataLoadOptions
            | (DataLoadOptions & { url?: string }),
        isPolyfillElement: boolean = false,
    ): Promise<void> {
        await this.#detHost.load(options, isPolyfillElement);
    }

    resume(): void {
        this.#detHost.play();
    }

    get isPlaying(): boolean {
        return this.#detHost.isPlaying;
    }

    get volume(): number {
        return this.#detHost.volume;
    }

    set volume(value: number) {
        this.#detHost.volume = value;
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

    requestFullscreen(): void {
        this.#inner.enterFullscreen();
    }

    exitFullscreen(): void {
        this.#inner.exitFullscreen();
    }

    async downloadSwf(): Promise<void> {
        await this.#detHost.downloadSwf();
    }

    displayMessage(message: string): void {
        this.#inner.displayMessage(message);
    }

    suspend(): void {
        this.#detHost.pause();
    }

    get suspended(): boolean {
        return !this.#detHost.isPlaying;
    }

    set traceObserver(observer: ((message: string) => void) | null) {
        this.#detHost.traceObserver = observer;
    }

    get config(): URLLoadOptions | DataLoadOptions | object {
        return this.#inner.config;
    }

    set config(value: URLLoadOptions | DataLoadOptions | object) {
        this.#inner.config = value;
    }

    callExternalInterface(name: string, ...args: unknown[]): unknown {
        return this.#inner.callExternalInterface(name, args);
    }
}
