# Deterministic Ruffle Web Architecture

This fork adds **strict deterministic Flash execution**, **portable cross-machine save states**, **tiny shareable replays**, and **rollback frame stepping** while keeping normal Ruffle playback 100% untouched and upstream merges low-friction.

## 1. Architecture: Isolated Dual-WASM Split

Instead of serializing Ruffle's ~440 `gc_arena::Collect` types by hand or storing browser `externref` handles inside snapshotted WASM RAM, deterministic mode runs an isolated, pure-Rust WASM module (`det-vm/` → `ruffle_det_vm.wasm`):

- **Zero `externref` in WASM RAM**: `det-vm` has **no** `web-sys`, DOM canvas, WebGL texture, `AudioContext`, or JS `Closure` references inside its linear memory.
  - `ProxyRenderBackend` assigns deterministic monotonic `u32` IDs to vector shapes and RGBA bitmaps stored in `BTreeMap`s and emits binary `RFDM` frame packets.
  - `SyncAudioBackend` wraps `AudioMixer` synchronously (`mix_frame(dt_ms, emit_pcm)`) so sound positions stay deterministic even when `render: false`.
  - `TrackedStorageBackend` stores `.sol` SharedObjects in an ordered `BTreeMap`.
- **Host-Side Snapshot Management (`web/packages/core/src/deterministic/`)**:
  - The post-preload `T0` RAM baseline and rollback ring buffer live in **JS heap** (outside WASM RAM), avoiding self-referential snapshot corruption.
  - `saveStateDelta()` runs `flush_shared_objects()` + full `gc_arena` compaction (`finish_cycle()` × 2), diffs `WebAssembly.Memory` against `T0` in 4 KB pages, gzip-compresses dirty pages, and hashes them with canonical `xxHash64`.
  - `loadStateDelta()` writes restored pages into `WebAssembly.Memory` and calls `post_restore_sync()`, marking all proxy shapes/bitmaps dirty so Browser B's fresh Canvas2D/WebAudio bridge immediately re-hydrates with zero stale handles.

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
