# Deterministic Ruffle Web Architecture

This fork adds **strict deterministic Flash execution**, **portable cross-machine save states**, **tiny shareable replays**, and **rollback frame stepping** while keeping normal Ruffle playback 100% untouched and upstream merges low-friction.

## 1. Architecture: Isolated Dual-WASM Split

Instead of serializing Ruffle's ~440 `gc_arena::Collect` types by hand or storing browser `externref` handles inside snapshotted WASM RAM, deterministic mode runs an isolated, pure-Rust WASM module (`det-vm/` → `ruffle_det_vm.wasm`):

- **Zero `externref` in WASM RAM**: `det-vm` has **no** `web-sys`, DOM canvas, WebGL texture, `AudioContext`, or JS `Closure` references inside its linear memory.
  - `ProxyRenderBackend` assigns deterministic monotonic `u32` IDs to vector shapes and RGBA bitmaps stored in `BTreeMap`s and emits binary `RFD2` frame packets (and rasterizes `BitmapCacheEntry` caches via its deterministic CPU `SoftCanvas`).
  - `SyncAudioBackend` wraps `AudioMixer` synchronously (`mix_frame(dt_ms, emit_pcm)`) so sound positions stay deterministic even when `render: false`.
  - `TrackedStorageBackend` stores `.sol` SharedObjects in an ordered `BTreeMap`.
- **Host-Side Snapshot Management (`web/packages/core/src/deterministic/`)**:
  - The post-preload `T0` RAM baseline and rollback ring buffer live in **JS heap** (outside WASM RAM), avoiding self-referential snapshot corruption.
  - `saveStateDelta()` runs `flush_shared_objects()` + full `gc_arena` compaction (`finish_cycle()` × 2), diffs `WebAssembly.Memory` against `T0` in 4 KB pages before reading `.sol` exports (scrubbing any `.sol` JSON allocation afterward), gzip-compresses dirty pages, hashes them with canonical `xxHash64`, and embeds content-hashed `wasm_build_id` + `baseline_t0_hash` TLV (`0x0004`).
  - `loadStateDelta()` writes restored pages into `WebAssembly.Memory` (atomically rolling back the live VM on integrity failure), calls `post_restore_sync()` + `render_current_frame()` to hydrate Canvas2D/WebAudio resources, and then re-applies the exact page delta so WASM linear memory stays bit-for-bit identical to the snapshot.

## 2. Upstream Merge Maintenance Strategy

Changes are strictly layered by upstream git churn:

| Layer | Location | Merge Surface |
|---|---|---|
| Core determinism primitives | `core/src/determinism.rs` (new file) | Zero upstream conflicts |
| Core call-site hooks | 13 surgical patches in `core/src/` (~240 lines) | Opt-in via `PlayerBuilder::with_determinism(...)` |
| Isolated deterministic VM | `det-vm/` (new workspace crate) | Zero upstream conflicts |
| Web deterministic controller | `web/packages/core/src/deterministic/` (new dir) + thin `RufflePlayer` delegates | Zero edits to `render/wgpu`, `render/webgl`, `render/canvas`, or normal `web/src/` |

## 3. Cross-Version Survival (3-Layer `RFSS` v1 Format)

Raw linear-memory deltas depend on compiler/struct layout (`wasm_build_id`). To make save states and replays survive upstream Ruffle upgrades:

- **Replays (`RFRP` v1)**: Gzip-compressed canonical input logs in logical stage coordinates (`seed`, `startEpochMs`, `fixedFps`, initial `.sol`s, varint `frameDelta` events). Completely independent of WASM memory layout.
- **Save States (`RFSS` v1)** bundle three layers in one envelope:
  1. **Layer 1 (Cross-Version Durable)**: Canonical `RFRP` input recipe from frame `0..=frameIndex`.
  2. **Layer 2 (Fast-Path Cache)**: Optional `wasm_build_id`-tagged compressed 4 KB page delta relative to `T0`.
  3. **Layer 3 (Durable User Saves)**: Flushed `.sol` SharedObjects at `frameIndex`.

On `loadStateDelta(blob)`:
- If `wasm_build_id` & `swf_sha256` match → **instant (<10 ms) Layer 2 page-delta restore**.
- If `wasm_build_id` differs (upgraded Ruffle build) → **transparent Layer 1 headless fast-forward recovery** (`render: false`) to `frameIndex`.

## 4. Public JavaScript API (`RufflePlayer`)

```ts
const player = window.RufflePlayer.newest().createPlayer();
player.configureDeterminism({
    seed: 0x1234_5678_9abc_def0n,
    startEpochMs: 1_700_000_000_000,
    fixedFps: 60,
});
await player.load({ url: "/game.swf" }); // auto-captures post-preload T0 baseline

player.stepFrame([{ kind: "key_down", code: "Space", key: " ", location: 0 }], { render: true });
const hash = player.getStateHash();          // xxHash64 over dirty 4 KB VM pages
const saveBlob = await player.saveStateDelta();
await player.loadStateDelta(saveBlob);       // zero page reload, cross-machine portable

const replayBlob = await player.exportReplay();
await player.loadReplay(replayBlob);
await player.seekReplay(600);
player.takeOverReplay();                     // "Play from here"

player.enableRollbackBuffer(20);
await player.rollbackAndResimulate(114, { 114: [{ kind: "mouse_down", x: 64, y: 64, button: 0 }] });
```


## Recent Hardening & Future-Proofing (v2)

1. **Per-`Player` Object ID Isolation & Pointer-Free `ValueKey` Hashing**:
   - `VirtualClock` owns each player's isolated `Arc<AtomicU64>` object hash counter, swapped via `DeterministicScopeGuard` so multiple deterministic `Player` instances can safely interleave on the same OS thread without ID interference.
   - `ValueKey::hash` uses `o.hash(state)` (deterministic `det_hash_id()`) for `Value::Object` and hashes `s.as_wstr()` for `Value::String` while deterministic mode is active.
2. **Leak-Free `ProxyRenderBackend` & Pure-Rust CPU Offscreen Rasterizer**:
   - `ProxyShapeHandle` and `ProxyBitmapHandle` implement `Drop` with `Weak<Mutex<ProxyRenderState>>`, immediately evicting dropped entries and emitting `freed_shape_ids` / `freed_bitmap_ids` in `RFD2` packets so `CanvasAudioBridge` stays bounded over long sessions.
   - `ProxyRenderBackend` implements `is_offscreen_supported() -> true`, deterministic pure-Rust CPU `render_offscreen()`, and `resolve_sync_handle()` so `BitmapData.draw()` and `cacheAsBitmap` run deterministically without GPU/Canvas2D readbacks.
3. **Zero-JSON Binary Hot Path (`RFD2` + `step_frame_bin`)**:
   - Frame packets use compact binary `RFD2` (shapes, bitmaps, freed IDs, commands, PCM) and `submit_frame` hashes the binary command buffer directly.
   - `step_frame_empty(render)` and `step_frame_bin(batch_bytes, render)` eliminate per-frame JSON serialization.
4. **Compiled `WebAssembly.Module` Reuse & Shrinking-Memory Guard**:
   - `DeterministicController` fetches and compiles `ruffle_det_vm_bg.wasm` once per URL and reuses the compiled `WebAssembly.Module` across reboots, replay loads, and seeks.
   - `loadStateDelta()`, `seekReplay()`, and `rollbackAndResimulate()` detect if current linear memory grew past `targetLen` and spin up a fresh instance from the cached `WebAssembly.Module` before patching `T0 + delta`, guaranteeing identical future `memory.grow()` addresses.
5. **Forward-Compatible TLV Trailers, Checkpoints, Host-Side `event_log`, & Virtual Assets**:
   - Both `RFRP` v1 and `RFSS` v1 support optional trailing TLV extensions (`0x0001` `asset_manifest_sha256`, `0x0002` `replay_metadata_json`, `0x0003` `player_id` tags, `0x0004` `baseline_t0_hash`, `0x0005` `sol_count`, `0x0006` `timezone_offset_secs`, `0x0007` `parameters_json`, `0x0008` custom `swf_url`); unknown tags are skipped and preserved verbatim. `MAX_DECOMPRESSED_BYTES` is aligned at 256 MB across Rust and JS to match `MAX_TARGET_MEM_BYTES`.
   - `logical_state_hash_u64()` reads a cached `u64` updated on every VM mutation (zero WASM heap or shadow-stack writes), and `wasm_build_id` is content-hashed from the loaded `.wasm` bytes (`ruffle-det-vm-<16 hex>`).
   - `WasmDeterministicVm` disables internal event recording (`set_record_events(false)`) so JS owns the event log & periodic checkpoints (`checkpointIntervalFrames`), keeping WASM linear memory pure Flash VM state.
   - `VirtualNavigatorBackend` serves immutable multi-SWF / data asset bundles via a pure-Rust synchronous FIFO task queue (zero `wasm_bindgen_futures` / JS Promise externrefs) validated by `asset_manifest_sha256`.
   - Note: `det-vm/src/wasm_api.rs` implements `__getrandom_v03_custom` for `getrandom` v0.4; if `getrandom` is upgraded in `Cargo.toml`, verify its custom backend ABI symbol name.
6. **Serialized Async Transitions, Atomic Failure Recovery, & Known Visual Scope**:
   - `DeterministicController` serializes all async VM lifecycle transitions (`loadSwf`, `saveStateDelta`, `loadStateDelta`, `exportReplay`, `loadReplay`, `seekReplay`, `rollbackAndResimulate`) through an internal promise mutex while gating `startLiveLoop()` (`requestAnimationFrame`) so rAF never mutates WASM RAM or host logs across `await` boundaries.
   - `loadStateDelta()` snapshots the prior live VM, host input log, checkpoints, rollback ring, and replay state up front and restores them cleanly (including rebooting if `#bootFreshVm()` failed mid-restore) without replaying audio.
   - **Deferred visual scope (`BitmapCacheEntry.filters`)**: `ProxyRenderBackend::submit_frame` rasterizes `cacheAsBitmap` shapes deterministically on CPU `SoftCanvas` (and preserves `last_render_digest` on cache-only `render_no_draw` passes), while Flash bitmap filters (`BlurFilter`, `GlowFilter`, `DropShadowFilter`, `ColorMatrixFilter`, `BevelFilter`) on cached DisplayObjects are intentionally deferred—they render unfiltered deterministically across all browsers.

## Recent Hardening & Host Ergonomics (v3)

1. **Canonical Content-Addressed `swfUrl`, Timezone, FlashVars, & Initial `.sol`s**:
   - `DeterminismConfig` supports `swfUrl?` (defaulting to `https://ruffle.det/<swf_sha256>/movie.swf` so URL loads across mirrors and `{ data: Uint8Array }` loads produce bit-identical `T0` baselines and SharedObject storage keys; custom non-canonical `swfUrl` values persist via TLV `0x0008`), `timezoneOffsetSecs?` (TLV `0x0006`), `parameters?` (TLV `0x0007`), `initialSols?`, and `detVmWasmBuildId?` (paired with `compileDetVmModule(bytes)` for precompiled `WebAssembly.Module` sharing). Note that `<ruffle-player>` intentionally does not harvest query parameters from the transport fetch URL `options.url` so CDN cache-busters (`?v=123`) never break mirror parity; pass FlashVars via `options.parameters` or `config.parameters` (or an explicit `config.swfUrl`).
   - `DeterministicController.configureDeterminism()` snapshots `parameters` and `initialSols` immutably so repeated `loadSwf()` / `reload()` calls never duplicate FlashVars.
   - `importSols(sols, { mode?: "merge" | "replace" })` defaults consistently to `"merge"` at both frame `0` and mid-session (`frame > 0`): at frame `0` it updates `#initialSols` and reboots a clean `T0` baseline (persisting into Layer-1 `RFRP`/`RFSS` exports); mid-session it merges (`merge_sols_json`) or replaces (`import_sols_json`) directly in VM storage.
2. **Zero-Perturbation Out-of-Band `trace()` & `fscommand()` Observers**:
   - On `wasm32`, `CaptureLogBackend` and `CaptureFsCommandProvider` are zero-sized and check `det_has_trace_observer()` / `det_has_fscommand_handler()` before decoding UTF-8 into a pure-JS `Symbol.for("ruffle.det.hostCallbacks")` slot scoped around synchronous VM execution (and suppressed during internal rollback/seek/rebuild fast-forwards) — writing **0 bytes** into WASM linear memory or shadow stack so attaching `setTraceObserver()` or `addFSCommandHandler()` never perturbs `getStateHash()` or `T0` parity.
   - `CaptureFsCommandProvider::on_fs_command()` always returns `false` on both native and `wasm32`, matching `NullFsCommandProvider` behavior identically across platforms.
3. **On-Demand CPU RGBA Capture, Live Rewind, & Pure-JS Inspection**:
   - `renderFrameRgba()` always performs a fresh observation-pure on-demand CPU rasterization (even after `{ render: false }` headless steps, returning early in `submit_frame` without touching `last_clear`/`last_commands_bin`/`last_render_digest` or retaining a permanent `last_commands` AST copy), zeroes RGB on fully transparent pixels, and scrubs WASM RAM back to its pre-call hash in `try / finally`.
   - `exportSols()`, `saveStateDelta()`, and predicate `stepUntil(predicate, { renderLastOnly: true })` scrub WASM RAM in `try / finally` (`sol_count()` is cached on `DeterministicVm` alongside `logical_state_hash` so read-only getters never touch WASM shadow stack). Loading a delta-only save (`includeRecipe: false`) clears `#recordedInputsByFrame` and records `#historyStartFrame = frameIndex`, rejecting incomplete `exportReplay()` / `saveStateDelta({ includeRecipe: true })` and pre-origin `rollbackAndResimulate()` / `seekLiveFrame()` calls rather than silently falling back to `T0`. Internal VM reboots during seeks/restores suppress preload `trace()` / `fscommand()` observers, and direct `stepFrame`/`stepFrames`/`stepUntil` calls reject while an async VM operation is in flight.
   - `rewindFrames(delta)` computes the target frame inside the serialized `#runExclusive()` queue so concurrent calls compose safely, and `seekLiveFrame()` triggers replay takeover and refreshes visuals cleanly when landing on a `{ render: false }` rollback slot.
   - `DeterministicController.inspectReplay(blob)` / `inspectSaveState(blob)` (and top-level `inspectReplay` / `inspectSaveState`) parse `RFRP`/`RFSS` headers and metadata in pure JS without loading WASM.
   - Additional host APIs: `saveStateDelta({ includeRecipe?: boolean, preserveLiveState?: boolean })` (compact delta-only and lockstep-pure snapshots), `stepFrames(count, options?)`, `stepUntil(targetFrame | predicate, options?)`, `stepUntilAsync(targetFrame | predicate, options?)` (shrinking-memory-safe predicate stepping), `getLastFrameDigests()`, `diffRgbaFrames(a, b, options?)`, `getRecordedEvents(fromFrame?, toFrame?)`, `getMemoryStats()`, `getVirtualTimeMs()`, `releaseAllInputs()`, `getHeldInputs()`, `on()` / `off()`, arbitrary positive `setReplaySpeed(multiplier)` and live `setPlaybackSpeed(multiplier)` / `getPlaybackSpeed()`, and `DeterminismConfig` options `inputCoalescing?: "none" | "mouse_move"` and `captureInputsWhilePaused?: boolean`.
   - `CanvasAudioBridge` maps pointer coordinates strictly against the fitted stage content rect under CSS `object-fit: contain` / `cover` / `scale-down` / `none`, falls back gracefully if `AudioContext({ sampleRate: 44100 })` is unsupported, and `startLiveLoop()` executes 1x rAF catch-up frames with VM `render: true` + `drawCanvas: isLastStep` so frame jitter never drops 16.6 ms audio chunks or perturbs raw `getStateHash()` parity. Both `rollbackAndResimulate()` and `seekLiveFrame()` reuse `#recordedCheckpoints` as a second-tier snapshot cache behind `#rollbackRing`. Mid-session `importSols()` / `merge_sols()` evicts `Player`'s live AVM1/AVM2 `SharedObject` caches so reopened objects observe imported `.sol` bytes and subsequent flushes never clobber them. Rust and JS `PageDeltaCodec` share identical `effective_memory_length` trailing-zero stripping, strict UTF-8 / `u32` bounds validation, and `f32`-canonicalized input coordinates.
4. **Native-vs-WASM Core Parity & Packaging Scope**:
   - `System.exit()`, `file://` loader error URL handling, synchronous AVM1 `Sound.loadSound("file://...")`, `Capabilities.playerType` / `os` / `version`, `Font.enumerateFonts()` tie-breaking, `BTreeMap`-backed SharedObject flushing (`avm1_shared_objects` / `avm2_shared_objects`), and deterministic `describeTypeJSON` trait sorting behave deterministically across native and `wasm32` builds. Known cross-ISA caveat: AVM2 `DynamicMap` (`hashbrown`) iteration order on `for..in` over dynamic AS3 properties still depends on architecture SIMD `Group::WIDTH` (16 on x86_64/wasm32 vs 8 on aarch64); browser-to-browser WASM parity is 100% unaffected.
   - Deterministic mode targets `@ruffle-rs/ruffle` (`web/packages/core` and `web/packages/selfhosted`); the browser extension package is intentionally out of scope.

5. **EditText `TextControl`, Rendering Parity, Op-Budget Safety & 4-Tier Verification**:
   - `ReplayInputEvent::TextControl { code: u8 }` (binary tag `10`, covering all 25 Ruffle `TextControlCode` variants) + `DeterministicUiBackend` (in-VM linear-memory clipboard) give full deterministic `EditText` editing (`Backspace`, `Delete`, `Enter`, `Arrow*`, `Home`/`End`, `Ctrl+A/C/V/X`) across keyboard layouts with zero host clipboard leaks.
   - `logical_state_hash()` excludes `last_render_digest` (exposed separately via `getLastFrameDigests()` / `last_render_digest()`), making `getLogicalStateHash()` strictly invariant between `render: true` and `render: false` runs on every frame.
   - `SoftCanvas` and `CanvasAudioBridge` share exact scale-invariant hairline (`width == 0`) & proportional thin-stroke widths, exact unit-circle ray-intersection focal radial gradients, elliptical/skewed gradient matrix transforms, CSS border/padding/`object-position` pointer mapping, and strict UTF-8 TLV validation.
   - `DeterministicConfig::with_max_timeout_checks(Some(n))` (`Player::set_deterministic_max_timeout_checks`) enforces an opt-in, 100% wall-clock-free deterministic script op-check budget across AVM1, AVM2, and `ExecutionLimit` so infinite-loop SWFs terminate deterministically without hanging CI or mass corpus sweeps.
   - Multi-tier test harness: `det-vm/tests/real_swf_matrix.rs` (41 curated real in-repo SWFs across all Flash subsystems on every PR), `det-vm/tests/corpus_sweep.rs` + `.github/workflows/det_web_corpus.yml` (4-shard 5,068-SWF mass sweep + x86_64 vs ARM64 bit-exact parity), codec mutation fuzzer, and expanded Chromium/Firefox/WebKit Playwright E2E (DOM `object-fit`/border/padding, `EditText` `TextControl`, live rAF loop, audio PCM parity, concurrency, and `--corpus`/`--soak-frames` real-game soak mode).

## Future Roadmap

See [`docs/determinism-roadmap.md`](./determinism-roadmap.md) for deferred architectural enhancements and next-phase ideas.
