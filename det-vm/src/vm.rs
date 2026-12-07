//! Core isolated deterministic VM (`DeterministicVm`) and rollback harness.

use crate::backends::{
    ProxyRenderBackend, ProxyRenderHandle, SyncAudioBackend, SyncAudioHandle,
    TrackedStorageBackend, TrackedStorageHandle,
};
use crate::format::{
    REPLAY_FORMAT_VERSION, ReplayCheckpoint, ReplayEnvelope, ReplayInputEvent,
    SAVESTATE_FORMAT_VERSION, SaveStateEnvelope, StampedEvent, format_hex_bytes, format_hex_u64,
    xxhash64,
};
use ruffle_core::backend::navigator::NullNavigatorBackend;
use ruffle_core::backend::ui::NullUiBackend;
use ruffle_core::determinism::reset_deterministic_object_counter;
use ruffle_core::tag_utils::SwfMovieData;
use ruffle_core::{DeterministicConfig, Player, PlayerBuilder};
use ruffle_render::backend::ViewportDimensions;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

pub const DEFAULT_WASM_BUILD_ID: &str = concat!(
    "ruffle-det-vm-",
    env!("CARGO_PKG_VERSION"),
    "-single-flavor-v1"
);

/// Pure-Rust deterministic Ruffle VM instance with zero host/DOM handles inside
/// its state or WASM linear memory.
pub struct DeterministicVm {
    player: Arc<Mutex<Player>>,
    render_handle: ProxyRenderHandle,
    audio_handle: SyncAudioHandle,
    storage_handle: TrackedStorageHandle,
    config: DeterministicConfig,
    effective_fps: f64,
    stage_width: u32,
    stage_height: u32,
    frame_index: u32,
    swf_sha256: [u8; 32],
    swf_url: String,
    wasm_build_id: String,
    ruffle_commit: String,
    initial_sols: Vec<(String, Vec<u8>)>,
    event_log: Vec<StampedEvent>,
    checkpoints: Vec<ReplayCheckpoint>,
}

impl DeterministicVm {
    /// Boots a SWF deterministically, runs blocking preload + full GC, and settles
    /// at the post-preload baseline `T0` (`frame_index == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        swf_bytes: &[u8],
        swf_url: &str,
        config: DeterministicConfig,
        initial_sols: Vec<(String, Vec<u8>)>,
        wasm_build_id: String,
        ruffle_commit: String,
    ) -> Result<Self, String> {
        // Ensure AVM2 object hash IDs start cleanly from 1 for every fresh VM boot.
        reset_deterministic_object_counter();

        let swf_sha256: [u8; 32] = Sha256::digest(swf_bytes).into();
        let movie = SwfMovieData::from_data(swf_bytes, swf_url.to_string(), None, None)
            .map_err(|e| format!("Invalid SWF data: {e}"))?;

        let stage_width = movie.width().to_pixels().round().max(1.0) as u32;
        let stage_height = movie.height().to_pixels().round().max(1.0) as u32;
        let effective_fps = config
            .fixed_fps
            .filter(|fps| fps.is_finite() && *fps > 0.0)
            .unwrap_or_else(|| {
                let swf_fps = movie.frame_rate().to_f64();
                if swf_fps.is_finite() && swf_fps > 0.0 {
                    swf_fps
                } else {
                    30.0
                }
            });

        let dimensions = ViewportDimensions {
            width: stage_width,
            height: stage_height,
            scale_factor: 1.0,
        };
        let (renderer, render_handle) = ProxyRenderBackend::new(dimensions);
        let (audio, audio_handle) = SyncAudioBackend::new();
        let (storage, storage_handle) = TrackedStorageBackend::new(&initial_sols);

        let player = PlayerBuilder::new()
            .with_movie(movie)
            .with_determinism(config.with_fixed_fps(Some(effective_fps)))
            .with_viewport_dimensions(stage_width, stage_height, 1.0)
            .with_renderer(renderer)
            .with_audio(audio)
            .with_storage(storage)
            .with_navigator(NullNavigatorBackend::new())
            .with_ui(NullUiBackend::new())
            .with_autoplay(true)
            .build();

        // Reach deterministic post-preload baseline T0 and sweep dead preload garbage.
        {
            let mut lock = player.lock().unwrap();
            lock.preload_blocking();
            lock.collect_all_gc();
        }

        Ok(Self {
            player,
            render_handle,
            audio_handle,
            storage_handle,
            config: config.with_fixed_fps(Some(effective_fps)),
            effective_fps,
            stage_width,
            stage_height,
            frame_index: 0,
            swf_sha256,
            swf_url: swf_url.to_string(),
            wasm_build_id,
            ruffle_commit,
            initial_sols,
            event_log: Vec::new(),
            checkpoints: Vec::new(),
        })
    }

    /// Advances the VM by exactly 1 deterministic logical frame.
    /// When `render` is `true`, returns an encoded `RFDM` binary frame packet for the host
    /// canvas/WebAudio bridge; when `false`, skips draw & packet encoding for fast-forward/rollback.
    pub fn step_frame(&mut self, inputs: &[ReplayInputEvent], render: bool) -> Vec<u8> {
        let dt_ms = 1000.0 / self.effective_fps;

        for input in inputs {
            self.event_log.push(StampedEvent {
                frame: self.frame_index,
                event: input.clone(),
            });
        }

        {
            let mut lock = self.player.lock().unwrap();
            for input in inputs {
                if let Some(player_ev) = input.to_player_event() {
                    lock.handle_event(player_ev);
                }
            }
            lock.step_frame(dt_ms, render);
        }

        let pcm = self.audio_handle.mix_frame(dt_ms, render);
        let audio_digest = self.audio_handle.last_audio_digest();
        self.frame_index = self.frame_index.saturating_add(1);

        if render {
            self.render_handle
                .encode_frame_packet(self.frame_index, pcm, audio_digest)
        } else {
            Vec::new()
        }
    }

    /// Flushes SharedObjects and runs a full `gc_arena` compaction cycle before taking
    /// a WASM linear-memory snapshot so dead ActionScript objects don't bloat dirty pages.
    pub fn prepare_for_snapshot(&mut self) {
        let mut lock = self.player.lock().unwrap();
        lock.flush_shared_objects();
        lock.collect_all_gc();
    }

    /// Called immediately after restoring WASM linear memory from a snapshot or rollback.
    /// Marks every shape and bitmap dirty so the host renderer immediately re-hydrates
    /// all GPU/Canvas2D resources on the next rendered frame with zero stale externrefs.
    pub fn post_restore_sync(&mut self) {
        self.render_handle.mark_all_resources_dirty();
        self.audio_handle.clear_output_buffer();
    }

    /// Forces a render-only pass at the current frame without advancing simulation time.
    /// Used right after `loadStateDelta()` or `seek()` to refresh the host display immediately.
    pub fn render_current_frame_packet(&mut self) -> Vec<u8> {
        {
            let mut lock = self.player.lock().unwrap();
            lock.render();
        }
        let audio_digest = self.audio_handle.last_audio_digest();
        self.render_handle
            .encode_frame_packet(self.frame_index, &[], audio_digest)
    }

    /// Computes a deterministic 64-bit logical state digest over frame index, virtual clock,
    /// PRNG state, render command digest, audio digest, and `.sol` SharedObjects.
    pub fn logical_state_hash(&self) -> u64 {
        let lock = self.player.lock().unwrap();
        let (rng_u, rng_crypto) = lock.rng_state();
        let elapsed_ms = lock.virtual_elapsed_ms().unwrap_or(0.0);
        let epoch_ms = lock.virtual_epoch_ms().unwrap_or(0);
        drop(lock);

        let render_digest = self.render_handle.last_render_digest();
        let audio_digest = self.audio_handle.last_audio_digest();
        let sols = self.storage_handle.export_sols();

        let mut buf = Vec::with_capacity(96);
        buf.extend_from_slice(&self.frame_index.to_le_bytes());
        buf.extend_from_slice(&elapsed_ms.to_bits().to_le_bytes());
        buf.extend_from_slice(&epoch_ms.to_le_bytes());
        buf.extend_from_slice(&rng_u.to_le_bytes());
        buf.extend_from_slice(&rng_crypto.to_le_bytes());
        buf.extend_from_slice(&render_digest.to_le_bytes());
        buf.extend_from_slice(&audio_digest.to_le_bytes());
        buf.extend_from_slice(&(sols.len() as u32).to_le_bytes());
        for (k, v) in &sols {
            buf.extend_from_slice(&(k.len() as u32).to_le_bytes());
            buf.extend_from_slice(k.as_bytes());
            buf.extend_from_slice(&(v.len() as u32).to_le_bytes());
            buf.extend_from_slice(v);
        }
        xxhash64(&buf, self.config.seed ^ 0x5246_4C53)
    }

    pub fn logical_state_hash_hex(&self) -> String {
        format_hex_u64(self.logical_state_hash())
    }

    pub fn frame_index(&self) -> u32 {
        self.frame_index
    }

    pub fn effective_fps(&self) -> f64 {
        self.effective_fps
    }

    pub fn stage_width(&self) -> u32 {
        self.stage_width
    }

    pub fn stage_height(&self) -> u32 {
        self.stage_height
    }

    pub fn swf_sha256(&self) -> [u8; 32] {
        self.swf_sha256
    }

    pub fn swf_sha256_hex(&self) -> String {
        format_hex_bytes(&self.swf_sha256)
    }

    pub fn config(&self) -> DeterministicConfig {
        self.config
    }

    pub fn wasm_build_id(&self) -> &str {
        &self.wasm_build_id
    }

    pub fn ruffle_commit(&self) -> &str {
        &self.ruffle_commit
    }

    pub fn event_log(&self) -> &[StampedEvent] {
        &self.event_log
    }

    pub fn export_sols(&mut self) -> Vec<(String, Vec<u8>)> {
        {
            let mut lock = self.player.lock().unwrap();
            lock.flush_shared_objects();
        }
        self.storage_handle.export_sols()
    }

    pub fn import_sols(&mut self, sols: &[(String, Vec<u8>)]) {
        self.storage_handle.import_sols(sols);
    }

    pub fn add_checkpoint(&mut self, checkpoint: ReplayCheckpoint) {
        self.checkpoints.push(checkpoint);
    }

    /// Exports the recorded deterministic input log as a compressed `RFRP` v1 envelope.
    pub fn export_replay_envelope(&self) -> ReplayEnvelope {
        ReplayEnvelope {
            format_version: REPLAY_FORMAT_VERSION,
            wasm_build_id: self.wasm_build_id.clone(),
            ruffle_commit: self.ruffle_commit.clone(),
            swf_sha256: self.swf_sha256,
            seed: self.config.seed,
            start_epoch_ms: self.config.start_epoch_ms,
            fixed_fps: self.effective_fps,
            total_frames: self.frame_index,
            initial_sols: self.initial_sols.clone(),
            checkpoints: self.checkpoints.clone(),
            events: self.event_log.clone(),
        }
    }

    pub fn export_replay_bytes(&self) -> Result<Vec<u8>, String> {
        self.export_replay_envelope().encode()
    }

    /// Exports a cross-version survivable 3-layer `RFSS` v1 save state envelope:
    /// - Layer 1: Canonical input recipe from frame 0..=current frame
    /// - Layer 2: Optional 4 KB linear-memory page delta relative to `T0`
    /// - Layer 3: Flushed `.sol` SharedObjects
    pub fn export_save_state_envelope(
        &mut self,
        page_delta_gz: Option<Vec<u8>>,
        raw_mem_len: u32,
        mem_state_hash: Option<u64>,
    ) -> Result<SaveStateEnvelope, String> {
        let sols = self.export_sols();
        let canonical_recipe = self.export_replay_bytes()?;
        let state_hash = mem_state_hash.unwrap_or_else(|| self.logical_state_hash());

        Ok(SaveStateEnvelope {
            format_version: SAVESTATE_FORMAT_VERSION,
            wasm_build_id: self.wasm_build_id.clone(),
            ruffle_commit: self.ruffle_commit.clone(),
            swf_sha256: self.swf_sha256,
            frame_index: self.frame_index,
            seed: self.config.seed,
            start_epoch_ms: self.config.start_epoch_ms,
            fixed_fps: self.effective_fps,
            raw_mem_len,
            state_hash,
            canonical_recipe,
            page_delta_gz,
            sols,
        })
    }

    /// Reconstructs a `DeterministicVm` at `target_frame` by booting from frame 0 and
    /// headless fast-forwarding (`render: false`) the canonical replay recipe.
    ///
    /// Powers both arbitrary replay `seek()` and **cross-version save-state recovery**
    /// when a save state was created on a different `wasm_build_id` / Ruffle version!
    pub fn rebuild_from_replay(
        swf_bytes: &[u8],
        swf_url: &str,
        envelope: &ReplayEnvelope,
        target_frame: u32,
        wasm_build_id: String,
        ruffle_commit: String,
    ) -> Result<Self, String> {
        let swf_sha256: [u8; 32] = Sha256::digest(swf_bytes).into();
        if swf_sha256 != envelope.swf_sha256 {
            return Err(format!(
                "SWF SHA-256 mismatch: expected {}, got {}",
                format_hex_bytes(&envelope.swf_sha256),
                format_hex_bytes(&swf_sha256)
            ));
        }

        let cfg = DeterministicConfig::new(envelope.seed, envelope.start_epoch_ms)
            .with_fixed_fps(Some(envelope.fixed_fps));
        let mut vm = Self::new(
            swf_bytes,
            swf_url,
            cfg,
            envelope.initial_sols.clone(),
            wasm_build_id,
            ruffle_commit,
        )?;

        let clamped_target = target_frame.min(envelope.total_frames);
        let mut by_frame: BTreeMap<u32, Vec<ReplayInputEvent>> = BTreeMap::new();
        for stamped in &envelope.events {
            if stamped.frame < clamped_target {
                by_frame
                    .entry(stamped.frame)
                    .or_default()
                    .push(stamped.event.clone());
            }
        }

        for frame in 0..clamped_target {
            let is_last = frame + 1 == clamped_target;
            let frame_inputs = by_frame.remove(&frame).unwrap_or_default();
            vm.step_frame(&frame_inputs, is_last);
        }

        Ok(vm)
    }

    /// Rebuilds state from a `SaveStateEnvelope` using Layer 1 (canonical input recipe),
    /// enabling seamless cross-version recovery even when `wasm_build_id` changed!
    pub fn rebuild_from_save_state_recipe(
        swf_bytes: &[u8],
        swf_url: &str,
        save: &SaveStateEnvelope,
        wasm_build_id: String,
        ruffle_commit: String,
    ) -> Result<Self, String> {
        let swf_sha256: [u8; 32] = Sha256::digest(swf_bytes).into();
        if swf_sha256 != save.swf_sha256 {
            return Err(format!(
                "SWF SHA-256 mismatch: expected {}, got {}",
                format_hex_bytes(&save.swf_sha256),
                format_hex_bytes(&swf_sha256)
            ));
        }
        if save.canonical_recipe.is_empty() {
            return Err("Save state contains no Layer 1 canonical recipe for cross-version recovery".into());
        }
        let replay = ReplayEnvelope::decode(&save.canonical_recipe)?;
        Self::rebuild_from_replay(
            swf_bytes,
            swf_url,
            &replay,
            save.frame_index,
            wasm_build_id,
            ruffle_commit,
        )
    }

    pub fn swf_url(&self) -> &str {
        &self.swf_url
    }
}

/// Native rollback session harness for testing rollback-and-resimulate determinism
/// in Rust integration tests (in WASM, the JS controller performs instant O(1)
/// linear-memory ring-buffer rollback via 4 KB page copies!).
pub struct NativeRollbackSession {
    swf_bytes: Vec<u8>,
    swf_url: String,
    vm: DeterministicVm,
    /// Per-frame recorded inputs indexed by frame number.
    inputs_by_frame: BTreeMap<u32, Vec<ReplayInputEvent>>,
}

impl NativeRollbackSession {
    pub fn new(
        swf_bytes: Vec<u8>,
        swf_url: String,
        config: DeterministicConfig,
        initial_sols: Vec<(String, Vec<u8>)>,
    ) -> Result<Self, String> {
        let vm = DeterministicVm::new(
            &swf_bytes,
            &swf_url,
            config,
            initial_sols,
            DEFAULT_WASM_BUILD_ID.to_string(),
            "local".to_string(),
        )?;
        Ok(Self {
            swf_bytes,
            swf_url,
            vm,
            inputs_by_frame: BTreeMap::new(),
        })
    }

    pub fn step_frame(&mut self, inputs: Vec<ReplayInputEvent>, render: bool) -> Vec<u8> {
        let frame = self.vm.frame_index();
        if !inputs.is_empty() {
            self.inputs_by_frame.insert(frame, inputs.clone());
        }
        self.vm.step_frame(&inputs, render)
    }

    /// Rolls back to `target_frame`, replaces inputs for `[target_frame..current_frame)`
    /// with `corrected_inputs`, and headless-resimulates (`render: false`) back to `current_frame`.
    pub fn rollback_and_resimulate(
        &mut self,
        target_frame: u32,
        corrected_inputs: BTreeMap<u32, Vec<ReplayInputEvent>>,
    ) -> Result<(), String> {
        let current_frame = self.vm.frame_index();
        if target_frame > current_frame {
            return Err(format!(
                "Cannot rollback to future frame {target_frame} (current: {current_frame})"
            ));
        }

        // Apply corrected inputs for frames >= target_frame
        for frame in target_frame..current_frame {
            if let Some(corrected) = corrected_inputs.get(&frame) {
                self.inputs_by_frame.insert(frame, corrected.clone());
            } else {
                self.inputs_by_frame.remove(&frame);
            }
        }

        // Rebuild cleanly and fast-forward with render: false (render only on final frame)
        let mut events = Vec::new();
        for (&frame, evs) in &self.inputs_by_frame {
            if frame < current_frame {
                for ev in evs {
                    events.push(StampedEvent {
                        frame,
                        event: ev.clone(),
                    });
                }
            }
        }
        let mut envelope = self.vm.export_replay_envelope();
        envelope.total_frames = current_frame;
        envelope.events = events;

        self.vm = DeterministicVm::rebuild_from_replay(
            &self.swf_bytes,
            &self.swf_url,
            &envelope,
            current_frame,
            self.vm.wasm_build_id().to_string(),
            self.vm.ruffle_commit().to_string(),
        )?;
        Ok(())
    }

    pub fn vm(&self) -> &DeterministicVm {
        &self.vm
    }

    pub fn vm_mut(&mut self) -> &mut DeterministicVm {
        &mut self.vm
    }
}
