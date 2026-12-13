# Deterministic Ruffle Web — Deferred Suggestions & Next Ideas

This document tracks architectural enhancements, visual fidelity upgrades, tooling ideas, and edge-case improvements intentionally deferred from the initial `det-web` hardening rounds so they can be prioritized cleanly in follow-up milestones.

For the current architecture, binary formats (`RFRP` / `RFSS` / `RFD2`), and implemented APIs, see [`docs/determinism-architecture.md`](./determinism-architecture.md).

---

## 1. Execution Offloading & Main-Thread Responsiveness

### `WorkerDeterministicController` + `OffscreenCanvas` / `AudioWorklet`
- **Motivation**: Heavy headless fast-forwards, multi-frame rollback resimulations, `renderFrameRgba()`, and `gzip` compression/decompression during `saveStateDelta()` / `exportReplay()` currently execute on the browser main thread.
- **Proposed Design**:
  - Run `WasmDeterministicVm`, `T0` linear-memory diff/patch, rollback ring storage, and compression inside a dedicated Web Worker.
  - Expose an async RPC facade implementing `DeterministicPlayerAPI` on the main thread.
  - Present frames either by transferring `OffscreenCanvas` into the worker or transferring `RFD2` / `ImageBitmap` frames back to the UI thread, paired with an `AudioWorklet` PCM ring buffer for jitter-free audio.

---

## 2. Deterministic Media & Video Export

### Offline `WebCodecs` Replay-to-Video Pipeline
- **Motivation**: Creators, TAS runners, and QA suites need frame-perfect MP4/WebM recordings without real-time frame drops or GPU driver differences.
- **Proposed Design**:
  - Combine `renderFrameRgba()` (100% deterministic CPU rasterization) with the deterministic 44.1 kHz stereo PCM audio from `RFD2` packets.
  - Feed frames and PCM chunks into browser `WebCodecs` (`VideoEncoder` / `AudioEncoder`) and a lightweight container muxer (MP4/WebM) running as fast as CPU allows (faster or slower than real time).

---

## 3. Native CLI & Server-Side Tooling

### Standalone `det-vm-cli` Binary
- **Motivation**: Server-side leaderboard/anti-cheat verification, CI regression suites, and TAS workflows benefit from a native Rust CLI over `ruffle_det_vm` without launching a browser.
- **Proposed Subcommands**:
  - `verify <swf> <replay.rfrp>` — headless replay verification against expected checkpoints / final state hash.
  - `inspect <blob.rfrp|blob.rfss>` — print headers, TLV extensions, duration, FlashVars, `.sol` keys, and checkpoint table.
  - `render <swf> <replay.rfrp> --frames ...` — export deterministic CPU PNG frames and/or WAV audio.
  - `bisect <swf> <log-a> <log-b>` — binary-search desync frame between two state-hash logs.
  - `upgrade-save <swf> <old.rfss> -o <new.rfss>` — rebuild a Layer-1 recipe on a newer Ruffle build and re-emit a fresh Layer-2 fast-delta save state.

---

## 4. Visual Fidelity & Presentation Parity

### Deterministic CPU Flash Bitmap Filters (`BitmapCacheEntry.filters`)
- **Current State**: `ProxyRenderBackend::submit_frame` rasterizes `cacheAsBitmap` shapes deterministically on CPU `SoftCanvas`, while Flash display filters (`BlurFilter`, `GlowFilter`, `DropShadowFilter`, `ColorMatrixFilter`, `BevelFilter`, `ConvolutionFilter`) on cached DisplayObjects are intentionally deferred and rendered unfiltered deterministically across all browsers.
- **Next Step**: Implement deterministic fixed-point / IEEE-754 CPU filter kernels on `SoftCanvas` so filtered DisplayObjects render both visually faithfully and bit-identically across native and all browsers.

### Canvas2D Advanced Blend Modes & Edge-Clamped Bitmap Sampling
- **Current State**: `CanvasAudioBridge` avoids costly GPU readbacks, so `BlendMode::Subtract`, `BlendMode::Invert`, and non-repeating edge-clamped bitmap fills are approximate on the live Canvas2D presentation layer (while CPU `SoftCanvas` / `renderFrameRgba()` remains exact).
- **Next Step**: Add an optional presentation-only WebGL2/WebGPU renderer for `RFD2` packets (or opt-in CPU composite fallback for `Subtract`/`Invert` regions) with zero readbacks into WASM VM state.

---

## 5. Expanded Deterministic Inputs, Host Interop & Netplay

### Gamepad / Controller Input Events
- Add canonical `gamepad_button` and quantized `gamepad_axis` variants to `ReplayInputEvent` (with `player_id` tagging) for multi-player arcade/console Flash games.

### Recorded Deterministic `ExternalInterface` Bridge
- Capture host-to-SWF and SWF-to-host `ExternalInterface` calls and return values as frame-stamped entries in `RFRP` so SWFs relying on JS host RPC stay deterministically replayable and rollback-safe.

### Higher-Level Netplay / Rollback Transport & Desync Diagnostics
- Build an optional lockstep / GGPO-style session coordinator on top of `getRecordedEvents(fromFrame, toFrame)`, `rollbackAndResimulate()`, and `getStateHash()`.
- Add a desync-inspection helper that compares dirty 4 KB WASM memory pages and logical subsystem digests (AVM globals, display list, RNG, SharedObjects) between two diverging peers.

---

## 6. Snapshots, Storage, Virtual Assets & Packaging

### Mid-Session `importSols()` Layer-1 Replay Persistence
- **Current State**: `DeterminismConfig.initialSols` and frame-0 `importSols()` bake `.sol` data into the canonical `T0` baseline (persisting across Layer-1 `RFRP`/`RFSS` rebuilds), while mid-session `importSols()` mutates live VM storage directly (captured by Layer-2 page deltas only).
- **Next Step**: Add an optional frame-stamped `sol_import` event variant (or TLV extension) so mid-session `.sol` injections also survive cross-version Layer-1 rebuilds.

### Incremental / Keyframe-Delta Compression for Long Sessions
- Store XOR/page-diff chains or faster compression (e.g., LZ4/zstd when available) for large rollback rings and multi-hour TAS checkpoint sets to reduce JS heap overhead.

### Content-Addressed Lazy Virtual Asset Loading
- **Current State**: `virtualAssets` is registered as an immutable upfront bundle validated by `asset_manifest_sha256`.
- **Next Step**: Support manifest-declared, content-addressed (SHA-256) lazy chunk fetching for very large multi-SWF or episodic Flash titles so assets load on demand while preserving full replay verifiability.

### Browser Extension Bundle Support
- **Current State**: Deterministic mode targets `@ruffle-rs/ruffle` (`web/packages/core` and `web/packages/selfhosted`); `web/packages/extension` is intentionally out of scope.
- **Next Step**: Wire `det-vm` WASM/JS assets and CSP-compatible module instantiation into the browser extension packaging pipeline if extension-hosted deterministic playback is needed.

---

## 7. Additional Ergonomics, Debugging & Creator Tooling

### Embedded Save-State Thumbnails (`TLV_THUMBNAIL`)
- Reuse `renderFrameRgba()` to embed an optional downscaled PNG/WebP preview inside an `RFSS` TLV trailer so save-slot pickers can display thumbnails straight from pure-JS `inspectSaveState(blob)` without booting WASM.

### Desync History Ring & Rollback Netcode Floor
- `getStateHashHistory()` ring buffer capturing `{ frame, stateHash, logicalHash, renderDigest, audioDigest }`.
- `diffPageDeltas(a, b)` + logical-state diff helper to pinpoint the exact diverging frame and Flash subsystem.
- `confirmFrame(frame)` to advance the verified rollback floor and prune unneeded ring slots in long netplay matches.

### Replay Editing, Splicing & `rerecordCount` Metadata
- `trimReplay(blob, startFrame, endFrame)` for highlight clips anchored at an earlier checkpoint.
- `setInputsForFrame(frame, inputs)` for TAS editors, plus automatic `rerecordCount` tracking on `seekLiveFrame()` / `rewindFrames()`.

### Deterministic Audio PCM Tap & Headless WAV Export
- Expose an opt-in `onAudioFrame` PCM callback or `exportReplayWav()` helper on top of the exact 44.1 kHz stereo `Float32Array` PCM already carried in `RFD2` packets for audio regression tests, soundtrack ripping, and WebCodecs muxing.

### Ghost Replay Overlay & Scrubbable `RFD2` Visual Timeline
- Lightweight "Ghost Overlay" mode rendering a saved `RFRP` replay's input overlay or semi-transparent second `CanvasAudioBridge` / `SoftCanvas` layer alongside live play for speedrunning platforms.
- Rolling `RFD2` packet ring buffer allowing dev/TAS debuggers to scrub recent frames and inspect per-frame draw commands and display-list diffs without re-running WASM.

---

## 8. RL / ML Environments, Inspection, Verification & Rendering Polish

### Gymnasium / RL Environment Adapter (`FlashEnv`) & Fast Downscaled Pixels
- Build a thin ergonomic `FlashEnv` adapter over `DeterministicController` (`reset(seed)`, `step(action, frameSkip)`, `observeRgba()`, `snapshot()` / `restore()`).
- Add `render_frame_rgba_scaled(width, height)` in `det-vm` for direct 84x84 / 128x128 CPU downscaling without allocating full-stage RGBA buffers in JS.
- Add an uncompressed `RawSnapshot` API (`captureRawSnapshot()` / `restoreRawSnapshot()`) skipping gzip for sub-millisecond MCTS / beam-search tree rollouts.

### Read-Only AVM Variable Inspector (`inspectVariable`) & Multi-Slot `SavestateManager`
- Expose an observation-pure `inspectVariable(path: string)` (e.g. `_root.score`, `stage.player.hp`) scrubbed via page-delta restore for RL reward extraction, QA assertions, and speedrun auto-splitters.
- Ship an optional `SavestateManager` utility managing named save slots in IndexedDB with thumbnails, metadata, and `RFSS` Layer-1/Layer-2 migration.

### Offline Video/Audio Rendering & Shareable URL Replays
- Add `getLastAudioPcm()` / `renderReplayOffline(blob, { onFrame })` feeding exact CPU RGBA frames + 44.1 kHz stereo PCM directly into WebCodecs / FFmpeg for deterministic MP4/WebM replay rendering.
- Add `encodeReplayToBase64Url(blob)` / `decodeReplayFromBase64Url(str)` for compact shareable URL hash replays.

### Automated Replay Verification, Asset Discovery & Desync Bisection
- `validateReplayPolicy(blob, policy)` enforcing SWF SHA-256, `asset_manifest_sha256`, `fixed_fps`, `timezoneOffsetSecs`, `parameters`, `swfUrl`, and frame-count bounds for leaderboard anti-cheat servers.
- `getRequestedAssets()` (hooked into `VirtualNavigatorBackend` misses) returning every missing external asset URL requested during a run to simplify authoring `virtualAssets` bundles.
- `bisectDesync(replayA, replayB)` binary-searching the exact first frame where two runs diverge in `getStateHash()` / `getLogicalStateHash()`.

### Remaining Visual Fidelity & Cross-ISA Hardening
- Support nested `BlendMode::Layer` / `RenderAlphaMask` inside an active `PushMask` and stroked gradient/bitmap fills in `SoftCanvas` + `CanvasAudioBridge`.
- Unify AVM2 `DynamicMap` (`hashbrown`) iteration order across SIMD `Group::WIDTH` architectures (x86_64 / wasm32 vs aarch64) if cross-ISA native-vs-WASM lockstep on dynamic `for..in` SWFs is required.
- Optional opt-in Cargo features in `det-vm` for `jpegxr` and `ruffle_video_software` (kept disabled by default to preserve a lean WASM binary).
---

## 9. Creator Ergonomics, Inspection & Catalog Tooling

### Canonical Effective Input-State Query (`getCanonicalInputState()`)
- Track canonical held keys, mouse buttons, and `(x, y)` directly from the effective `ReplayInputEvent` stream (rebuilt on seek from recorded events) so speedrunning sites, streamers, and TAS tools can render accurate live + replay input-viewer HUDs even when browser DOM listeners are idle.

### Declarative Frame-Scheduled Input Scripting (`InputScriptBuilder`)
- Lightweight pure-TS macro/script compiler (`holdKey`, `tapKey`, `clickAt`, `autofire`) emitting a `Map<number, ReplayInputEvent[]>` or standalone `RFRP` replay for effortless QA test authoring, speedrun routing, and automated game demos.

### Non-Destructive Timeline Branching & Undo/Redo (`TimelineTree`)
- Pure-JS timeline tree preserving truncated `#recordedInputsByFrame` branches on `seekLiveFrame()` / `rewindFrames()` so TAS editors, puzzle solvers, and QA engineers can switch routes, undo accidental rewinds, or export any branch as an independent `RFRP` with zero WASM overhead.
- Optional `startRewind(speed)` / `stopRewind()` hold-to-rewind loop helper layered over `rewindFrames()` and `#recordedCheckpoints`.

### Pure-Function `.sol` AMF Inspector & Editor (`decodeSolToJson` / `encodeSolFromJson`)
- Expose stateless `flash-lso` helpers in `det-vm` (touching zero VM state) to convert opaque AMF0/AMF3 `.sol` bytes to/from JSON for practice-mode save editors, unlock tools, and QA fixture generation.

### Read-Only Visible Stage & Text-Field Inspector (`inspectStageText()` / `dumpDisplayTree()`)
- Observation-pure (page-delta-scrubbed) walk of the live Stage display tree returning visible `EditText` strings, instance names, `MovieClip` frame/label state, and bounding boxes — working out of the box on closed-source / obfuscated SWFs for RL reward extraction, speedrun auto-splitters, accessibility, and Playwright text assertions.

### One-Call SWF Determinism & Compatibility Auditor (`auditSwfDeterminism()`)
- Forward non-fatal compatibility diagnostics out-of-band (missing virtual asset URLs, Stage3D/PixelBender/bitmap-filter usage, `ExternalInterface` calls, `LocalConnection`/socket attempts) using the same zero-perturbation `Symbol.for("ruffle.det.hostCallbacks")` pattern as `traceObserver` for automated catalog-wide SWF triage.


---

## 10. Autonomous Bug-Finding & Next-Gen Testing Suite (Implemented)

All six autonomous bug-finding systems are implemented and wired into PR CI (`.github/workflows/det_web.yml`) and nightly CI (`.github/workflows/det_web_corpus.yml`):

1. **Model-Based Randomized API State-Machine Fuzzers (Rust + JS)**:
   - Rust: `det-vm/tests/state_machine_fuzz.rs` (`DET_RUST_FUZZ_SEEDS`, `DET_RUST_FUZZ_OPS`) fuzzing `DeterministicVm` and `NativeRollbackSession` across random stepping, inputs, save/rebuild, rollback, and RFRP replay vs a clean reference shadow timeline.
   - Web/WASM: `web/packages/core/test/deterministic-state-machine.ts` (`DET_FUZZ_SEEDS`, `DET_FUZZ_OPS`) fuzzing `DeterministicController` across `stepFrame`, `stepFrames`, `stepUntil`, `saveStateDelta` (with/without recipe), `loadStateDelta`, `rollbackAndResimulate`, `rewindFrames`, `seekLiveFrame`, `exportReplay` -> `loadReplay` -> `seekReplay` -> `takeOverReplay`, `importSols`, `renderFrameRgba`, and reload — asserting observation purity, zero phantom inputs, and bit-exact peer replay parity.
2. **Automated Three-Way Visual Diff Oracle (`SoftCanvas` vs `Canvas2D` vs Upstream Ruffle)**:
   - Rust (`det-vm/tests/visual_oracle.rs`): compares `SoftCanvas` (`render_frame_rgba()`) against upstream Ruffle's `output.expected.png` goldens across 9 visual SWFs (color transforms, masks, linear/radial/focal gradients, gradient strokes, BitmapData, blend modes, strokes) using PSNR and MAE thresholds.
   - Browser (`web/packages/selfhosted/test/cross-browser-determinism.mjs` Section 5): compares `SoftCanvas` against live browser `<canvas>` (`Canvas2D`) across Chromium, Firefox, and WebKit and asserts bit-identical `SoftCanvas` RGBA across all 3 engines.
3. **3-Way Cross-Target Bit-Exact Hash Parity (`x86_64` vs `ARM64` vs `wasm32`)**:
   - Every PR exports `tier1-hashes-x86_64.json` from `det-vm/tests/real_swf_matrix.rs` and verifies **100% bit-exact parity** (`logical_state_hash`, `render_digest`, `audio_digest`, `rgba_fnv1a`) against browser `wasm32` in Playwright across all 41 Tier 1 SWFs (`--compare-native-hashes`).
   - Nightly `.github/workflows/det_web_corpus.yml` performs full **3-way `x86_64` vs `ARM64` vs `wasm32`** verification across all 41 Tier 1 SWFs.
4. **Cross-Language Differential Codec Fuzzer (Rust WASM ↔ JS) + `cargo-fuzz` Targets**:
   - `web/packages/core/test/deterministic-codec-diff.ts`: runs 40 valid/boundary `RFRP` + 40 `RFSS` + 400 hostile/mutated blobs through BOTH compiled Rust WASM (`decode_replay_blob`, `decode_save_state_header`, `extract_save_state_*`) and pure-JS `codec.ts`, plus 140 `PageDelta` grow/shrink/corrupt tests.
   - `fuzz/fuzz_targets/det_{replay,savestate,page_delta,input_batch}_decode.rs`: standalone `libFuzzer` targets for `cargo-fuzz`.
5. **Static Determinism Guardrails & Runtime WASM Memory-Growth Stress**:
   - `tools/check_determinism_guardrails.py`: runs on every PR in CI, rejecting unannotated non-deterministic APIs (`HashMap`, `HashSet`, `Instant::now`, `SystemTime::now`, OS RNG, `Math.random`, `Date.now`, `performance.now`) across `det-vm/src/`, `core/src/determinism.rs`, and `web/packages/core/src/deterministic/` unless explicitly justified with `// det-allow:`.
   - `web/packages/core/test/deterministic-state-machine.ts`: forces mid-session `WebAssembly.Memory.grow(8)` and verifies save/load in both directions (small→grown and grown→small), `raw_mem_len` fidelity, rollback, and RGBA bit-identity.
6. **Long-Horizon Chaos & Memory-Leak Soaks**:
   - `web/packages/selfhosted/test/cross-browser-determinism.mjs` Section 7 (`--chaos-frames=300` per PR, `--chaos-frames=5000` nightly): mixes periodic save/load, rollbacks, `renderFrameRgba()`, and input bursts, asserting bounded WASM linear memory growth, bounded shape/bitmap counts, and bit-exact frame-0→end replay parity.

---

## 11. Explicit Non-Goals, Canvas2D Display Tradeoffs & Resource Ceilings

To keep the deterministic core minimal, predictable, and safe against untrusted SWFs:

- **Canonical Pixel Oracle vs. Live Canvas2D Presentation**:
  - `renderFrameRgba()` (pure-Rust `SoftCanvas`) is the **bit-exact cross-browser & cross-architecture pixel oracle** (implementing Flash `pad`/`reflect`/`repeat` gradient spread, `RGB`/`linearRGB` interpolation, elliptical/focal gradients, alpha masks, and blend modes).
  - Live `<canvas>` presentation (`CanvasAudioBridge`) intentionally uses standard HTML5 `Canvas2D` primitives for zero-copy interactive speed, which carries two documented visual approximations (neither affects WASM state, `logical_state_hash`, `render_digest`, or `renderFrameRgba()`):
    1. HTML5 `CanvasGradient` natively supports `pad` spread and sRGB interpolation only (no `reflect`/`repeat` spread or `linearRGB`).
    2. Gradient strokes use `#resolveStyle()` (uniform-scale radial radius) because `ctx.stroke()` distorts `lineWidth` under non-uniform `ctx.transform()`.
- **Deterministic Untrusted-SWF Allocation Caps (`det-vm/src/backends.rs`)**:
  - `MAX_TEXTURE_DIM = 8192`, `MAX_TEXTURE_BYTES = 64 MiB` (matching Flash Player 11+ `BitmapData` limits).
  - `MAX_PIXELBENDER_OUTPUT_BYTES = 16 MiB` (`ShaderJob.start()` converts `Error::TooLarge` into ActionScript `ArgumentError #2004` rather than trapping/panicking).
- **Per-Frame Op-Count Budget (`maxTimeoutChecks`, TLV `0x0009`)**:
  - Reset once per logical frame via `Player::begin_deterministic_frame()` before input event dispatch (`handle_event`) and `step_frame()`, persisted in `RFRP` and `RFSS` TLV `0x0009`, and preserved across `saveStateDelta`, `loadStateDelta`, `exportReplay`, `loadReplay`, and `reload()`.
