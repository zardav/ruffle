import { PlayerV1, ReadyState } from "../../public/player/index.js";
import { InnerPlayer } from "./inner.js";
import type {
    DataLoadOptions,
    URLLoadOptions,
} from "../../public/config/index.js";
import type { MovieMetadata } from "../../public/player/index.js";
import type {
    DeterminismConfig,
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
    VirtualTimeSnapshot,
} from "../../deterministic/types.js";

type DetHostElement = DeterministicPlayerAPI & {
    load(
        options: string | URLLoadOptions | DataLoadOptions,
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

export class PlayerV1Impl implements PlayerV1 {
    #inner: InnerPlayer;
    #detHost: DetHostElement;

    constructor(inner: InnerPlayer, detHost: DetHostElement) {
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
        options: string | URLLoadOptions | DataLoadOptions,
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

    configureDeterminism(config: DeterminismConfig): void {
        this.#detHost.configureDeterminism(config);
    }

    captureBaseline(): void {
        this.#detHost.captureBaseline();
    }

    stepFrame(
        inputs?: ReplayInputEvent[],
        options?: StepFrameOptions,
    ): Uint8Array | null {
        return this.#detHost.stepFrame(inputs, options);
    }

    async saveStateDelta(options?: SaveStateOptions): Promise<Uint8Array> {
        return await this.#detHost.saveStateDelta(options);
    }

    async loadStateDelta(blob: Uint8Array): Promise<LoadStateResult> {
        return await this.#detHost.loadStateDelta(blob);
    }

    getStateHash(): string {
        return this.#detHost.getStateHash();
    }

    getLogicalStateHash(): string {
        return this.#detHost.getLogicalStateHash();
    }

    getFrameIndex(): number {
        return this.#detHost.getFrameIndex();
    }

    async exportReplay(): Promise<Uint8Array> {
        return await this.#detHost.exportReplay();
    }

    async loadReplay(blob: Uint8Array): Promise<ReplayHeader> {
        return await this.#detHost.loadReplay(blob);
    }

    playReplay(): void {
        this.#detHost.playReplay();
    }

    pauseReplay(): void {
        this.#detHost.pauseReplay();
    }

    setReplaySpeed(speed: number): void {
        this.#detHost.setReplaySpeed(speed);
    }

    setPlaybackSpeed(speed: number): void {
        this.#detHost.setPlaybackSpeed(speed);
    }

    getPlaybackSpeed(): number {
        return this.#detHost.getPlaybackSpeed();
    }

    async seekReplay(targetFrame: number): Promise<void> {
        await this.#detHost.seekReplay(targetFrame);
    }

    takeOverReplay(): void {
        this.#detHost.takeOverReplay();
    }

    getReplayState(): ReplayPlaybackState {
        return this.#detHost.getReplayState();
    }

    captureReplayCheckpoint(): void {
        this.#detHost.captureReplayCheckpoint();
    }

    startLiveLoop(): void {
        this.#detHost.startLiveLoop();
    }

    stopLiveLoop(): void {
        this.#detHost.stopLiveLoop();
    }

    enableRollbackBuffer(
        capacityFrames?: number,
        snapshotInterval?: number,
    ): void {
        this.#detHost.enableRollbackBuffer(capacityFrames, snapshotInterval);
    }

    async rollbackAndResimulate(
        targetFrame: number,
        correctedInputs:
            | Map<number, ReplayInputEvent[]>
            | Record<number, ReplayInputEvent[]>,
        options?: RollbackOptions,
    ): Promise<void> {
        await this.#detHost.rollbackAndResimulate(
            targetFrame,
            correctedInputs,
            options,
        );
    }

    async exportSols(): Promise<Array<[string, Uint8Array]>> {
        return await this.#detHost.exportSols();
    }

    async importSols(
        sols: Array<[string, Uint8Array | number[]]>,
        options?: ImportSolsOptions,
    ): Promise<void> {
        await this.#detHost.importSols(sols, options);
    }

    async renderFrameRgba(): Promise<FrameRgbaResult> {
        return await this.#detHost.renderFrameRgba();
    }

    releaseAllInputs(): void {
        this.#detHost.releaseAllInputs();
    }

    getHeldInputs(): HeldInputsSnapshot {
        return this.#detHost.getHeldInputs();
    }

    async rewindFrames(frames: number): Promise<number> {
        return await this.#detHost.rewindFrames(frames);
    }

    async seekLiveFrame(targetFrame: number): Promise<number> {
        return await this.#detHost.seekLiveFrame(targetFrame);
    }

    on<K extends DeterministicEventName>(
        event: K,
        listener: DeterministicEventListener<K>,
    ): () => void {
        return this.#detHost.on(event, listener);
    }

    off<K extends DeterministicEventName>(
        event: K,
        listener: DeterministicEventListener<K>,
    ): void {
        this.#detHost.off(event, listener);
    }

    stepFrames(count: number, options?: StepFramesOptions): number {
        return this.#detHost.stepFrames(count, options);
    }

    stepUntil(
        targetOrPredicate: number | StepUntilPredicate,
        options?: StepUntilOptions,
    ): number {
        return this.#detHost.stepUntil(targetOrPredicate, options);
    }

    stepUntilAsync(
        targetOrPredicate: number | StepUntilPredicate,
        options?: StepUntilOptions,
    ): Promise<number> {
        return this.#detHost.stepUntilAsync(targetOrPredicate, options);
    }

    getLastFrameDigests(): FrameDigests | null {
        return this.#detHost.getLastFrameDigests();
    }

    getRecordedEvents(
        fromFrame?: number,
        toFrame?: number,
    ): StampedReplayEvent[] {
        return this.#detHost.getRecordedEvents(fromFrame, toFrame);
    }

    getMemoryStats(): DeterministicMemoryStats {
        return this.#detHost.getMemoryStats();
    }

    getVirtualTimeMs(): VirtualTimeSnapshot {
        return this.#detHost.getVirtualTimeMs();
    }
}
