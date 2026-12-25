//! Core isolated deterministic VM (`DeterministicVm`) and rollback harness.

use crate::backends::{
    CaptureFsCommandHandle, CaptureFsCommandProvider, CaptureLogBackend, CaptureLogHandle,
    DeterministicUiBackend, DeterministicUiHandle, PendingAssetRequest, ProxyRenderBackend,
    ProxyRenderHandle, SyncAudioBackend, SyncAudioHandle, TrackedStorageBackend,
    TrackedStorageHandle, VirtualNavigatorBackend, VirtualNavigatorHandle,
};
use crate::format::{
    REPLAY_FORMAT_VERSION, ReplayCheckpoint, ReplayEnvelope, ReplayInputEvent,
    SAVESTATE_FORMAT_VERSION, SaveStateEnvelope, StampedEvent, TLV_ASSET_MANIFEST_SHA256,
    TLV_BASE_URL, TLV_MAX_TIMEOUT_CHECKS, TLV_PARAMETERS_JSON, TLV_REPLAY_METADATA_JSON,
    TLV_SWF_URL, TLV_TIMEZONE_OFFSET_SECS,
    decode_input_batch,
    format_hex_bytes, format_hex_u64, xxhash64,
};
use serde::Serialize;
use ruffle_core::tag_utils::SwfMovieData;
use ruffle_core::determinism::{DeterministicScopeGuard, VirtualClock};
use ruffle_core::{DeterministicConfig, Player, PlayerBuilder};
use ruffle_render::backend::ViewportDimensions;
use ruffle_video_software::backend::SoftwareVideoBackend;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

pub const DEFAULT_WASM_BUILD_ID: &str = concat!(
    "ruffle-det-vm-",
    env!("CARGO_PKG_VERSION"),
    "-single-flavor-v2"
);

/// Pure-Rust deterministic Ruffle VM instance with zero host/DOM handles inside
/// its state or WASM linear memory.
/// Deterministic canonical SWF URL derived solely from the SWF content hash so
/// identical SWFs loaded from different origins/mirrors or raw bytes share identical
/// `T0` linear memory and `.sol` SharedObject storage keys.
pub fn canonical_swf_url(swf_bytes: &[u8]) -> String {
    let swf_sha256: [u8; 32] = Sha256::digest(swf_bytes).into();
    canonical_swf_url_from_sha256(&swf_sha256)
}

fn canonical_swf_url_from_sha256(swf_sha256: &[u8; 32]) -> String {
    format!(
        "https://ruffle.det/{}/movie.swf",
        format_hex_bytes(swf_sha256)
    )
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MovieMetadata {
    pub width: u32,
    pub height: u32,
    pub frame_rate: f64,
    pub num_frames: u16,
    pub swf_version: u8,
    pub background_color: Option<String>,
    pub is_action_script_3: bool,
    pub uncompressed_length: u32,
}

pub struct DeterministicVm {
    player: Arc<Mutex<Player>>,
    render_handle: ProxyRenderHandle,
    audio_handle: SyncAudioHandle,
    storage_handle: TrackedStorageHandle,
    navigator_handle: VirtualNavigatorHandle,
    log_handle: CaptureLogHandle,
    fscommand_handle: CaptureFsCommandHandle,
    ui_handle: DeterministicUiHandle,
    virtual_clock: Option<VirtualClock>,
    config: DeterministicConfig,
    fixed_fps_locked: bool,
    initial_effective_fps: f64,
    effective_fps: f64,
    stage_width: u32,
    stage_height: u32,
    frame_index: u32,
    swf_sha256: [u8; 32],
    swf_url: String,
    base_url: Option<String>,
    parameters: Vec<(String, String)>,
    metadata: MovieMetadata,
    wasm_build_id: String,
    ruffle_commit: String,
    initial_sols: Vec<(String, Vec<u8>)>,
    /// When `false` (used by `WasmDeterministicVm`), input recording lives in the JS
    /// host controller so snapshotted WASM linear memory holds pure Flash VM state.
    record_events: bool,
    event_log: Vec<StampedEvent>,
    checkpoints: Vec<ReplayCheckpoint>,
    prepared_snapshot_frame: Option<u32>,
    last_logical_state_hash: u64,
    last_virtual_elapsed_ms: f64,
    last_virtual_epoch_ms: i64,
    last_shape_count: usize,
    last_bitmap_count: usize,
    last_sol_count: usize,
    last_frame_hit_op_limit: bool,
}

impl DeterministicVm {
    /// Boots a SWF deterministically with no virtual side-assets, runs blocking
    /// preload + full GC, and settles at the post-preload baseline `T0` (`frame_index == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        swf_bytes: &[u8],
        swf_url: &str,
        config: DeterministicConfig,
        initial_sols: Vec<(String, Vec<u8>)>,
        wasm_build_id: String,
        ruffle_commit: String,
    ) -> Result<Self, String> {
        Self::new_with_assets(
            swf_bytes,
            swf_url,
            config,
            initial_sols,
            BTreeMap::new(),
            wasm_build_id,
            ruffle_commit,
        )
    }

    /// Boots a SWF deterministically with an immutable virtual asset bundle for
    /// multi-SWF `Loader`/`loadMovie` and `URLLoader` requests.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_assets(
        swf_bytes: &[u8],
        swf_url: &str,
        config: DeterministicConfig,
        initial_sols: Vec<(String, Vec<u8>)>,
        virtual_assets: BTreeMap<String, Vec<u8>>,
        wasm_build_id: String,
        ruffle_commit: String,
    ) -> Result<Self, String> {
        Self::new_with_options(
            swf_bytes,
            swf_url,
            config,
            initial_sols,
            virtual_assets,
            Vec::new(),
            wasm_build_id,
            ruffle_commit,
        )
    }

    /// Boots a SWF deterministically with virtual assets and FlashVars (`parameters`).
    /// When `swf_url` is empty, derives a canonical deterministic URL from `swf_sha256`
    /// (`https://ruffle.det/<sha256>/movie.swf`) so cross-origin and raw-byte loads
    /// share identical `T0` linear memory and `.sol` storage keys.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_options(
        swf_bytes: &[u8],
        swf_url: &str,
        config: DeterministicConfig,
        initial_sols: Vec<(String, Vec<u8>)>,
        virtual_assets: BTreeMap<String, Vec<u8>>,
        parameters: Vec<(String, String)>,
        wasm_build_id: String,
        ruffle_commit: String,
    ) -> Result<Self, String> {
        Self::new_with_full_options(
            swf_bytes,
            swf_url,
            None,
            config,
            initial_sols,
            virtual_assets,
            false,
            parameters,
            wasm_build_id,
            ruffle_commit,
        )
    }

    /// Boots a SWF deterministically with explicit `base_url` resolution and optional
    /// host-driven on-demand (`lazy_assets_enabled`) external asset loading.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_full_options(
        swf_bytes: &[u8],
        swf_url: &str,
        base_url: Option<&str>,
        config: DeterministicConfig,
        initial_sols: Vec<(String, Vec<u8>)>,
        virtual_assets: BTreeMap<String, Vec<u8>>,
        lazy_assets_enabled: bool,
        parameters: Vec<(String, String)>,
        wasm_build_id: String,
        ruffle_commit: String,
    ) -> Result<Self, String> {
        let swf_sha256: [u8; 32] = Sha256::digest(swf_bytes).into();
        let explicit_base_url = base_url
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let effective_swf_url = if swf_url.trim().is_empty() {
            format!(
                "https://ruffle.det/{}/movie.swf",
                format_hex_bytes(&swf_sha256)
            )
        } else {
            swf_url.to_string()
        };

        let mut movie =
            SwfMovieData::from_data(swf_bytes, effective_swf_url.clone(), None, None)
                .map_err(|e| format!("Invalid SWF data: {e}"))?;
        if !parameters.is_empty() {
            movie.append_parameters(parameters.clone());
        }

        let stage_width = movie.width().to_pixels().round().max(1.0) as u32;
        let stage_height = movie.height().to_pixels().round().max(1.0) as u32;
        let swf_frame_rate = movie.frame_rate().to_f64();
        let fixed_fps_locked = config
            .fixed_fps
            .filter(|fps| fps.is_finite() && *fps > 0.0)
            .is_some();
        let effective_fps = config
            .fixed_fps
            .filter(|fps| fps.is_finite() && *fps > 0.0)
            .unwrap_or_else(|| {
                if swf_frame_rate.is_finite() && swf_frame_rate > 0.0 {
                    swf_frame_rate
                } else {
                    30.0
                }
            });
        let num_frames = movie.num_frames();
        let swf_version = movie.version();
        let is_action_script_3 = movie.is_action_script_3();
        let uncompressed_length = movie.uncompressed_len().max(0) as u32;

        let dimensions = ViewportDimensions {
            width: stage_width,
            height: stage_height,
            scale_factor: 1.0,
        };
        let (renderer, render_handle) = ProxyRenderBackend::new(dimensions);
        let (audio, audio_handle) = SyncAudioBackend::new();
        let (storage, storage_handle) = TrackedStorageBackend::new(&initial_sols);
        let (navigator, navigator_handle) = VirtualNavigatorBackend::new_with_options(
            &effective_swf_url,
            explicit_base_url.as_deref(),
            virtual_assets,
            lazy_assets_enabled,
        );
        let (log_backend, log_handle) = CaptureLogBackend::new();
        let (fscommand_provider, fscommand_handle) = CaptureFsCommandProvider::new();
        let (ui_backend, ui_handle) = DeterministicUiBackend::with_handle();

        let player = PlayerBuilder::new()
            .with_movie(movie)
            .with_determinism(config.with_fixed_fps(Some(effective_fps)))
            .with_viewport_dimensions(stage_width, stage_height, 1.0)
            .with_renderer(renderer)
            .with_audio(audio)
            .with_storage(Box::new(storage))
            .with_navigator(navigator)
            .with_log(log_backend)
            .with_fs_commands(Box::new(fscommand_provider))
            .with_ui(ui_backend)
            .with_video(SoftwareVideoBackend::new())
            .with_autoplay(true)
            .build();

        let virtual_clock = player.lock().unwrap().virtual_clock();

        // Reach deterministic post-preload baseline T0, flush SharedObjects, and sweep GC.
        {
            let mut lock = player.lock().unwrap();
            lock.preload_blocking();
        }
        {
            let _det_guard = virtual_clock.as_ref().map(DeterministicScopeGuard::enter);
            navigator_handle.poll_tasks();
        }
        let background_color = {
            let mut lock = player.lock().unwrap();
            let bg = lock
                .background_color()
                .map(|c| format!("#{:02X}{:02X}{:02X}", c.r, c.g, c.b));
            lock.flush_shared_objects();
            lock.collect_all_gc();
            bg
        };

        let metadata = MovieMetadata {
            width: stage_width,
            height: stage_height,
            frame_rate: if swf_frame_rate.is_finite() && swf_frame_rate > 0.0 {
                swf_frame_rate
            } else {
                effective_fps
            },
            num_frames,
            swf_version,
            background_color,
            is_action_script_3,
            uncompressed_length,
        };

        let mut vm = Self {
            player,
            render_handle,
            audio_handle,
            storage_handle,
            navigator_handle,
            log_handle,
            fscommand_handle,
            ui_handle,
            virtual_clock,
            config: config.with_fixed_fps(Some(effective_fps)),
            fixed_fps_locked,
            initial_effective_fps: effective_fps,
            effective_fps,
            stage_width,
            stage_height,
            frame_index: 0,
            swf_sha256,
            swf_url: effective_swf_url,
            base_url: explicit_base_url,
            parameters,
            metadata,
            wasm_build_id,
            ruffle_commit,
            initial_sols,
            record_events: true,
            event_log: Vec::new(),
            checkpoints: Vec::new(),
            prepared_snapshot_frame: Some(0),
            last_logical_state_hash: 0,
            last_virtual_elapsed_ms: 0.0,
            last_virtual_epoch_ms: config.start_epoch_ms,
            last_shape_count: 0,
            last_bitmap_count: 0,
            last_sol_count: 0,
            last_frame_hit_op_limit: false,
        };
        {
            let lock = vm.player.lock().unwrap();
            vm.last_frame_hit_op_limit = lock.deterministic_execution_timed_out();
            if !vm.fixed_fps_locked {
                let live_fps = lock.frame_rate();
                if live_fps.is_finite() && live_fps > 0.0 {
                    vm.effective_fps = live_fps.clamp(0.01, 1000.0);
                }
            }
        }
        vm.refresh_logical_state_hash();
        Ok(vm)
    }

    /// Enables or disables internal `event_log` recording inside VM memory.
    /// The WASM host controller disables internal recording and keeps the event log
    /// in JS so WASM linear memory stays pure Flash VM state.
    pub fn set_record_events(&mut self, record: bool) {
        self.record_events = record;
    }

    /// Fast-path frame step with zero input events (no slice / JSON overhead).
    pub fn step_frame_empty(&mut self, render: bool) -> Vec<u8> {
        self.step_frame(&[], render)
    }

    /// Fast-path frame step with a compact binary input batch (`encode_input_batch`).
    pub fn step_frame_bin(&mut self, batch_bytes: &[u8], render: bool) -> Result<Vec<u8>, String> {
        let inputs = decode_input_batch(batch_bytes)?;
        Ok(self.step_frame(&inputs, render))
    }

    /// Fast-path frame step with independent video and audio emission flags.
    pub fn step_frame_bin_with_flags(
        &mut self,
        batch_bytes: &[u8],
        render_video: bool,
        render_audio: bool,
    ) -> Result<Vec<u8>, String> {
        let inputs = decode_input_batch(batch_bytes)?;
        Ok(self.step_frame_with_flags(&inputs, render_video, render_audio))
    }

    /// High-throughput headless batch step advancing `total_frames` logical frames in one call.
    /// `packed_schedule` format:
    /// `[entry_count: u32 LE]` followed by `entry_count` strictly-ascending entries of
    /// `[rel_frame: u32 LE][batch_len: u32 LE][batch_bytes: u8; batch_len]`.
    /// Skips intermediate frame rendering, `Vec<u8>` packet allocations, and per-frame
    /// `refresh_logical_state_hash()` recomputations; renders only the final frame if `render_last`
    /// is true and refreshes the logical state hash once at the end.
    pub fn step_frames_batch(
        &mut self,
        total_frames: u32,
        packed_schedule: &[u8],
        render_last: bool,
    ) -> Result<Vec<u8>, String> {
        let mut schedule: Vec<(u32, Vec<ReplayInputEvent>)> = Vec::new();
        if !packed_schedule.is_empty() {
            if packed_schedule.len() < 4 {
                return Err("Truncated batch schedule header".to_string());
            }
            let entry_count = u32::from_le_bytes([
                packed_schedule[0],
                packed_schedule[1],
                packed_schedule[2],
                packed_schedule[3],
            ]) as usize;
            let mut off = 4usize;
            schedule.reserve(entry_count.min(4096));
            let mut prev_rel: Option<u32> = None;
            for _ in 0..entry_count {
                if off + 8 > packed_schedule.len() {
                    return Err("Truncated batch schedule entry header".to_string());
                }
                let rel_frame = u32::from_le_bytes([
                    packed_schedule[off],
                    packed_schedule[off + 1],
                    packed_schedule[off + 2],
                    packed_schedule[off + 3],
                ]);
                let batch_len = u32::from_le_bytes([
                    packed_schedule[off + 4],
                    packed_schedule[off + 5],
                    packed_schedule[off + 6],
                    packed_schedule[off + 7],
                ]) as usize;
                off += 8;
                if rel_frame >= total_frames {
                    return Err(format!(
                        "Batch schedule relative frame {rel_frame} out of range (total_frames={total_frames})"
                    ));
                }
                if let Some(prev) = prev_rel
                    && rel_frame <= prev
                {
                    return Err(format!(
                        "Batch schedule relative frames must be strictly ascending ({rel_frame} <= {prev})"
                    ));
                }
                if off + batch_len > packed_schedule.len() {
                    return Err("Truncated batch schedule input payload".to_string());
                }
                let inputs = decode_input_batch(&packed_schedule[off..off + batch_len])?;
                off += batch_len;
                prev_rel = Some(rel_frame);
                schedule.push((rel_frame, inputs));
            }
        }

        if total_frames == 0 {
            return Ok(Vec::new());
        }

        let mut sched_idx = 0usize;
        let mut final_packet = Vec::new();
        let has_headless_prefix = !render_last || total_frames > 1;
        if has_headless_prefix {
            self.render_handle.set_suppress_frame_submit(true);
        }

        for rel in 0..total_frames {
            let dt_ms = 1000.0 / self.effective_fps;
            let inputs: &[ReplayInputEvent] =
                if sched_idx < schedule.len() && schedule[sched_idx].0 == rel {
                    let slice = schedule[sched_idx].1.as_slice();
                    sched_idx += 1;
                    slice
                } else {
                    &[]
                };
            let render = render_last && (rel + 1 == total_frames);
            if render && has_headless_prefix {
                self.render_handle.set_suppress_frame_submit(false);
            }

            if self.record_events {
                for input in inputs {
                    self.event_log.push(StampedEvent {
                        frame: self.frame_index,
                        player_id: 0,
                        event: input.clone(),
                    });
                }
            }

            {
                let mut lock = self.player.lock().unwrap();
                lock.begin_deterministic_frame();
                for input in inputs {
                    if let Some(player_ev) = input.to_player_event() {
                        lock.handle_event(player_ev);
                    }
                }
                lock.step_frame(dt_ms, render);
                self.last_frame_hit_op_limit = lock.deterministic_execution_timed_out();
                if !self.fixed_fps_locked {
                    let live_fps = lock.frame_rate();
                    if live_fps.is_finite() && live_fps > 0.0 {
                        self.effective_fps = live_fps.clamp(0.01, 1000.0);
                    }
                }
            }

            {
                let _det_guard = self
                    .virtual_clock
                    .as_ref()
                    .map(DeterministicScopeGuard::enter);
                self.navigator_handle.poll_tasks();
            }

            let (pcm, audio_digest) = self.audio_handle.mix_frame(dt_ms, render);
            self.frame_index = self.frame_index.saturating_add(1);
            self.prepared_snapshot_frame = None;

            if render {
                final_packet = self.render_handle.encode_frame_packet_with_ui(
                    self.frame_index,
                    pcm,
                    audio_digest,
                    self.ui_handle.mouse_visible(),
                    self.ui_handle.mouse_cursor_code(),
                );
            }
        }

        if !render_last {
            self.render_handle.set_suppress_frame_submit(false);
        }

        self.refresh_logical_state_hash();
        Ok(final_packet)
    }

    /// Advances the VM by exactly 1 deterministic logical frame.
    /// When `render` is `true`, returns an encoded `RFD2` binary frame packet for the host
    /// canvas/WebAudio bridge; when `false`, skips draw & packet encoding for fast-forward/rollback.
    pub fn step_frame(&mut self, inputs: &[ReplayInputEvent], render: bool) -> Vec<u8> {
        self.step_frame_with_flags(inputs, render, render)
    }

    /// Advances the VM by exactly 1 deterministic logical frame with independent video and
    /// audio output flags. When `render_video == false && render_audio == true`, skips video
    /// rendering and `cacheAsBitmap` rasterization while still returning an audio-only `RFD2`
    /// packet containing exact stereo 44.1 kHz PCM samples.
    pub fn step_frame_with_flags(
        &mut self,
        inputs: &[ReplayInputEvent],
        render_video: bool,
        render_audio: bool,
    ) -> Vec<u8> {
        let dt_ms = 1000.0 / self.effective_fps;

        if self.record_events {
            for input in inputs {
                self.event_log.push(StampedEvent {
                    frame: self.frame_index,
                    player_id: 0,
                    event: input.clone(),
                });
            }
        }

        {
            let mut lock = self.player.lock().unwrap();
            lock.begin_deterministic_frame();
            for input in inputs {
                if let Some(player_ev) = input.to_player_event() {
                    lock.handle_event(player_ev);
                }
            }
            if !render_video {
                self.render_handle.set_suppress_frame_submit(true);
            }
            lock.step_frame(dt_ms, render_video);
            if !render_video {
                self.render_handle.set_suppress_frame_submit(false);
            }
            self.last_frame_hit_op_limit = lock.deterministic_execution_timed_out();
            if !self.fixed_fps_locked {
                let live_fps = lock.frame_rate();
                if live_fps.is_finite() && live_fps > 0.0 {
                    self.effective_fps = live_fps.clamp(0.01, 1000.0);
                }
            }
        }

        // Poll any virtual Loader/URLLoader futures synchronously in deterministic FIFO order
        // inside the active deterministic scope so async tasks see the virtual clock/object IDs.
        {
            let _det_guard = self
                .virtual_clock
                .as_ref()
                .map(DeterministicScopeGuard::enter);
            self.navigator_handle.poll_tasks();
        }

        let (pcm, audio_digest) = self.audio_handle.mix_frame(dt_ms, render_audio);
        self.frame_index = self.frame_index.saturating_add(1);
        self.prepared_snapshot_frame = None;

        let mouse_visible = self.ui_handle.mouse_visible();
        let mouse_cursor = self.ui_handle.mouse_cursor_code();
        let packet = if render_video {
            self.render_handle.encode_frame_packet_with_ui(
                self.frame_index,
                pcm,
                audio_digest,
                mouse_visible,
                mouse_cursor,
            )
        } else if render_audio {
            self.render_handle.encode_audio_only_packet_with_ui(
                self.frame_index,
                pcm,
                audio_digest,
                mouse_visible,
                mouse_cursor,
            )
        } else {
            Vec::new()
        };
        self.refresh_logical_state_hash();
        packet
    }

    /// Flushes SharedObjects and runs a full `gc_arena` compaction cycle before taking
    /// a WASM linear-memory snapshot so dead ActionScript objects don't bloat dirty pages.
    pub fn prepare_for_snapshot(&mut self) {
        if self.prepared_snapshot_frame == Some(self.frame_index) {
            return;
        }
        {
            let mut lock = self.player.lock().unwrap();
            lock.flush_shared_objects();
            lock.collect_all_gc();
        }
        self.prepared_snapshot_frame = Some(self.frame_index);
        self.refresh_logical_state_hash();
    }

    /// Flushes pending SharedObjects without running a full `gc_arena` compaction cycle.
    /// Used by instant in-session quick saves (`skipGc: true`) to avoid 15-30 ms GC pauses.
    pub fn flush_shared_objects(&mut self) {
        {
            let mut lock = self.player.lock().unwrap();
            lock.flush_shared_objects();
        }
        self.refresh_logical_state_hash();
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
        let pkt = self.render_handle.encode_frame_packet_with_ui(
            self.frame_index,
            &[],
            audio_digest,
            self.ui_handle.mouse_visible(),
            self.ui_handle.mouse_cursor_code(),
        );
        self.refresh_logical_state_hash();
        pkt
    }

    fn refresh_logical_state_hash(&mut self) {
        let lock = self.player.lock().unwrap();
        let (rng_u, rng_crypto) = lock.rng_state();
        let elapsed_ms = lock.virtual_elapsed_ms().unwrap_or(0.0);
        let epoch_ms = lock
            .virtual_epoch_ms()
            .unwrap_or(self.config.start_epoch_ms);
        drop(lock);

        let (shape_count, bitmap_count) = self.render_handle.resource_counts();
        let audio_digest = self.audio_handle.last_audio_digest();
        let (sol_count, sols_digest) = self.storage_handle.hash_sols(self.config.seed);

        // Intentionally exclude `last_render_digest` from `logical_state_hash` so headless
        // (`render: false`) and rendered (`render: true`) peers report identical logical hashes
        // on every frame; callers wanting render verification read `last_render_digest()` /
        // `getLastFrameDigests()`.
        let mut buf = [0u8; 56];
        buf[0..4].copy_from_slice(&self.frame_index.to_le_bytes());
        buf[4..8].copy_from_slice(&sol_count.to_le_bytes());
        buf[8..16].copy_from_slice(&elapsed_ms.to_bits().to_le_bytes());
        buf[16..24].copy_from_slice(&epoch_ms.to_le_bytes());
        buf[24..32].copy_from_slice(&u64::from(rng_u).to_le_bytes());
        buf[32..40].copy_from_slice(&rng_crypto.to_le_bytes());
        buf[40..48].copy_from_slice(&audio_digest.to_le_bytes());
        buf[48..56].copy_from_slice(&sols_digest.to_le_bytes());
        self.last_logical_state_hash = xxhash64(&buf, self.config.seed ^ 0x5246_4C53);
        self.last_virtual_elapsed_ms = elapsed_ms;
        self.last_virtual_epoch_ms = epoch_ms;
        self.last_shape_count = shape_count;
        self.last_bitmap_count = bitmap_count;
        self.last_sol_count = sol_count as usize;
    }

    /// Configures an optional deterministic per-frame script timeout-check budget
    /// (`None` = unlimited, `Some(n)` = abort infinite loops after `n` checks per frame).
    pub fn set_max_timeout_checks(&mut self, max_checks: Option<u32>) {
        self.config.max_timeout_checks = max_checks;
        self.player
            .lock()
            .unwrap()
            .set_deterministic_max_timeout_checks(max_checks);
    }

    /// Returns the configured deterministic per-frame op-count check budget (`None` = unlimited).
    pub fn max_timeout_checks(&self) -> Option<u32> {
        self.config.max_timeout_checks
    }

    /// Returns `true` if the most recently executed frame hit the deterministic op-count cap.
    /// Reads a cached field on `DeterministicVm` (never locks `Mutex<Player>`) so observing it
    /// is strictly observation-pure and never perturbs raw WASM memory hashes.
    pub fn did_last_frame_hit_op_limit(&self) -> bool {
        self.last_frame_hit_op_limit
    }

    /// Returns the cached deterministic 64-bit logical state digest over frame index,
    /// virtual clock, PRNG state, audio digest, and `.sol` SharedObjects (render-invariant).
    /// Reading this field writes zero bytes to WASM linear memory (no heap or shadow-stack
    /// mutation), so observing `getLogicalStateHash()` never perturbs raw `getStateHash()`.
    pub fn logical_state_hash(&self) -> u64 {
        self.last_logical_state_hash
    }

    pub fn logical_state_hash_hex(&self) -> String {
        format_hex_u64(self.logical_state_hash())
    }

    pub fn last_render_digest(&self) -> u64 {
        self.render_handle.last_render_digest()
    }

    pub fn last_audio_digest(&self) -> u64 {
        self.audio_handle.last_audio_digest()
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

    pub fn asset_manifest_sha256(&self) -> [u8; 32] {
        self.navigator_handle.asset_manifest_sha256()
    }

    pub fn asset_manifest_sha256_hex(&self) -> String {
        if self.navigator_handle.has_assets() {
            format_hex_bytes(&self.navigator_handle.asset_manifest_sha256())
        } else {
            String::new()
        }
    }

    pub fn render_resource_counts(&self) -> (usize, usize) {
        self.render_handle.resource_counts()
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

    pub fn sol_count(&self) -> usize {
        self.last_sol_count
    }

    /// Whether Flash currently has an editable TextField focused and wants a
    /// soft/virtual keyboard shown on touch devices.
    pub fn is_virtual_keyboard_open(&self) -> bool {
        self.ui_handle.is_virtual_keyboard_open()
    }

    /// Monotonic counter incremented every time Flash calls `open_virtual_keyboard()`,
    /// allowing hosts to re-open a dismissed soft keyboard when the user re-taps
    /// an already-focused TextField.
    pub fn virtual_keyboard_open_seq(&self) -> u32 {
        self.ui_handle.virtual_keyboard_open_seq()
    }

    /// Returns a fast cached deterministic xxHash64 digest over all stored `.sol` keys & payloads.
    pub fn sol_digest(&self) -> u64 {
        self.storage_handle.hash_sols(self.config.seed).1
    }

    pub fn export_sols(&mut self) -> Vec<(String, Vec<u8>)> {
        {
            let mut lock = self.player.lock().unwrap();
            lock.flush_shared_objects();
        }
        self.refresh_logical_state_hash();
        self.storage_handle.export_sols()
    }

    pub fn import_sols(&mut self, sols: &[(String, Vec<u8>)]) {
        self.storage_handle.import_sols(sols);
        self.player.lock().unwrap().evict_shared_objects(None);
        self.refresh_logical_state_hash();
    }

    pub fn merge_sols(&mut self, sols: &[(String, Vec<u8>)]) {
        self.storage_handle.merge_sols(sols);
        if !sols.is_empty() {
            let keys: Vec<&str> = sols.iter().map(|(k, _)| k.as_str()).collect();
            self.player
                .lock()
                .unwrap()
                .evict_shared_objects(Some(&keys));
        }
        self.refresh_logical_state_hash();
    }

    pub fn add_checkpoint(&mut self, checkpoint: ReplayCheckpoint) {
        self.checkpoints.push(checkpoint);
    }

    /// Exports the recorded deterministic input log as a compressed `RFRP` v1 envelope.
    pub fn export_replay_envelope(&self) -> ReplayEnvelope {
        self.export_replay_envelope_with_overrides(None, None, None)
    }

    /// Exports a `RFRP` v1 envelope, optionally supplying host-owned events, checkpoints,
    /// and metadata JSON (used by `WasmDeterministicVm` so event logs live outside WASM RAM).
    pub fn export_replay_envelope_with_overrides(
        &self,
        events: Option<&[StampedEvent]>,
        checkpoints: Option<&[ReplayCheckpoint]>,
        metadata_json: Option<&str>,
    ) -> ReplayEnvelope {
        let mut extensions = Vec::new();
        if self.navigator_handle.has_assets() {
            extensions.push((
                TLV_ASSET_MANIFEST_SHA256,
                self.navigator_handle.asset_manifest_sha256().to_vec(),
            ));
        }
        if let Some(meta) = metadata_json
            && !meta.trim().is_empty()
        {
            extensions.push((TLV_REPLAY_METADATA_JSON, meta.as_bytes().to_vec()));
        }
        if self.config.timezone_offset_secs != 0 {
            extensions.push((
                TLV_TIMEZONE_OFFSET_SECS,
                self.config.timezone_offset_secs.to_le_bytes().to_vec(),
            ));
        }
        if let Some(max_checks) = self.config.max_timeout_checks.filter(|&v| v > 0) {
            extensions.push((TLV_MAX_TIMEOUT_CHECKS, max_checks.to_le_bytes().to_vec()));
        }
        if !self.parameters.is_empty()
            && let Ok(params_json) = serde_json::to_vec(&self.parameters)
        {
            extensions.push((TLV_PARAMETERS_JSON, params_json));
        }
        if self.swf_url != canonical_swf_url_from_sha256(&self.swf_sha256) {
            extensions.push((TLV_SWF_URL, self.swf_url.as_bytes().to_vec()));
        }
        if let Some(ref base) = self.base_url {
            extensions.push((TLV_BASE_URL, base.as_bytes().to_vec()));
        }

        ReplayEnvelope {
            format_version: REPLAY_FORMAT_VERSION,
            wasm_build_id: self.wasm_build_id.clone(),
            ruffle_commit: self.ruffle_commit.clone(),
            swf_sha256: self.swf_sha256,
            seed: self.config.seed,
            start_epoch_ms: self.config.start_epoch_ms,
            fixed_fps: self.initial_effective_fps,
            total_frames: self.frame_index,
            initial_sols: self.initial_sols.clone(),
            checkpoints: checkpoints
                .map(|c| c.to_vec())
                .unwrap_or_else(|| self.checkpoints.clone()),
            events: events
                .map(|e| e.to_vec())
                .unwrap_or_else(|| self.event_log.clone()),
            extensions,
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
        self.export_save_state_envelope_with_overrides(
            page_delta_gz,
            raw_mem_len,
            mem_state_hash,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn export_save_state_envelope_with_overrides(
        &mut self,
        page_delta_gz: Option<Vec<u8>>,
        raw_mem_len: u32,
        mem_state_hash: Option<u64>,
        events: Option<&[StampedEvent]>,
        metadata_json: Option<&str>,
    ) -> Result<SaveStateEnvelope, String> {
        let sols = self.export_sols();
        let canonical_recipe = self
            .export_replay_envelope_with_overrides(events, Some(&[]), metadata_json)
            .encode()?;
        let state_hash = mem_state_hash.unwrap_or_else(|| self.logical_state_hash());
        let mut extensions = Vec::new();
        if self.navigator_handle.has_assets() {
            extensions.push((
                TLV_ASSET_MANIFEST_SHA256,
                self.navigator_handle.asset_manifest_sha256().to_vec(),
            ));
        }
        if self.config.timezone_offset_secs != 0 {
            extensions.push((
                TLV_TIMEZONE_OFFSET_SECS,
                self.config.timezone_offset_secs.to_le_bytes().to_vec(),
            ));
        }
        if let Some(max_checks) = self.config.max_timeout_checks.filter(|&v| v > 0) {
            extensions.push((TLV_MAX_TIMEOUT_CHECKS, max_checks.to_le_bytes().to_vec()));
        }
        if !self.parameters.is_empty()
            && let Ok(params_json) = serde_json::to_vec(&self.parameters)
        {
            extensions.push((TLV_PARAMETERS_JSON, params_json));
        }
        if self.swf_url != canonical_swf_url_from_sha256(&self.swf_sha256) {
            extensions.push((TLV_SWF_URL, self.swf_url.as_bytes().to_vec()));
        }
        if let Some(ref base) = self.base_url {
            extensions.push((TLV_BASE_URL, base.as_bytes().to_vec()));
        }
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
            extensions,
        })
    }

    /// Reconstructs a `DeterministicVm` at `target_frame` by booting from frame 0 and
    /// headless fast-forwarding (`render: false`) the canonical replay recipe.
    pub fn rebuild_from_replay(
        swf_bytes: &[u8],
        swf_url: &str,
        envelope: &ReplayEnvelope,
        target_frame: u32,
        wasm_build_id: String,
        ruffle_commit: String,
    ) -> Result<Self, String> {
        Self::rebuild_from_replay_with_assets(
            swf_bytes,
            swf_url,
            envelope,
            target_frame,
            BTreeMap::new(),
            wasm_build_id,
            ruffle_commit,
        )
    }

    /// Reconstructs a `DeterministicVm` with virtual side-assets and validates
    /// `TLV_ASSET_MANIFEST_SHA256` if present on the replay envelope.
    #[allow(clippy::too_many_arguments)]
    pub fn rebuild_from_replay_with_assets(
        swf_bytes: &[u8],
        swf_url: &str,
        envelope: &ReplayEnvelope,
        target_frame: u32,
        virtual_assets: BTreeMap<String, Vec<u8>>,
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

        let actual_manifest = crate::backends::compute_asset_manifest_sha256(&virtual_assets);
        match envelope.asset_manifest_sha256() {
            Some(expected_manifest) if expected_manifest != actual_manifest => {
                return Err(format!(
                    "Virtual asset manifest SHA-256 mismatch: expected {}, got {}",
                    format_hex_bytes(&expected_manifest),
                    format_hex_bytes(&actual_manifest)
                ));
            }
            None if !virtual_assets.is_empty() => {
                return Err(format!(
                    "Virtual asset manifest SHA-256 mismatch: replay has no virtual assets, host provided {}",
                    format_hex_bytes(&actual_manifest)
                ));
            }
            _ => {}
        }

        let mut cfg = DeterministicConfig::new(envelope.seed, envelope.start_epoch_ms)
            .with_fixed_fps(Some(envelope.fixed_fps));
        if let Some(tz) = envelope.timezone_offset_secs() {
            cfg = cfg.with_timezone_offset_secs(tz);
        }
        if let Some(max_checks) = envelope.max_timeout_checks() {
            cfg = cfg.with_max_timeout_checks(Some(max_checks));
        }
        let parameters = envelope.parameters();
        let effective_swf_url = if swf_url.trim().is_empty() {
            envelope.swf_url().unwrap_or("")
        } else {
            swf_url
        };
        let mut vm = Self::new_with_full_options(
            swf_bytes,
            effective_swf_url,
            envelope.base_url(),
            cfg,
            envelope.initial_sols.clone(),
            virtual_assets,
            false,
            parameters,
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
        Self::rebuild_from_save_state_recipe_with_assets(
            swf_bytes,
            swf_url,
            save,
            BTreeMap::new(),
            wasm_build_id,
            ruffle_commit,
        )
    }

    pub fn rebuild_from_save_state_recipe_with_assets(
        swf_bytes: &[u8],
        swf_url: &str,
        save: &SaveStateEnvelope,
        virtual_assets: BTreeMap<String, Vec<u8>>,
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
        let actual_manifest = crate::backends::compute_asset_manifest_sha256(&virtual_assets);
        match save.asset_manifest_sha256() {
            Some(expected_manifest) if expected_manifest != actual_manifest => {
                return Err(format!(
                    "Virtual asset manifest SHA-256 mismatch: expected {}, got {}",
                    format_hex_bytes(&expected_manifest),
                    format_hex_bytes(&actual_manifest)
                ));
            }
            None if !virtual_assets.is_empty() => {
                return Err(format!(
                    "Virtual asset manifest SHA-256 mismatch: save state has no virtual assets, host provided {}",
                    format_hex_bytes(&actual_manifest)
                ));
            }
            _ => {}
        }
        if save.canonical_recipe.is_empty() {
            return Err("Save state does not contain a Layer 1 canonical recipe for cross-version recovery".into());
        }
        let mut replay = ReplayEnvelope::decode(&save.canonical_recipe)?;
        if replay.base_url().is_none()
            && let Some(save_base) = save.base_url()
        {
            replay.set_base_url(save_base);
        }
        if save.frame_index > replay.total_frames {
            return Err(format!(
                "Save state frame_index ({}) exceeds canonical recipe total_frames ({})",
                save.frame_index, replay.total_frames
            ));
        }
        let effective_swf_url = if swf_url.trim().is_empty() {
            save.swf_url().unwrap_or("")
        } else {
            swf_url
        };
        Self::rebuild_from_replay_with_assets(
            swf_bytes,
            effective_swf_url,
            &replay,
            save.frame_index,
            virtual_assets,
            wasm_build_id,
            ruffle_commit,
        )
    }

    pub fn swf_url(&self) -> &str {
        &self.swf_url
    }

    pub fn base_url(&self) -> Option<&str> {
        self.base_url.as_deref()
    }

    pub fn effective_base_url(&self) -> &str {
        self.navigator_handle.base_url_str()
    }

    pub fn lazy_assets_enabled(&self) -> bool {
        self.navigator_handle.lazy_assets_enabled()
    }

    pub fn has_pending_asset_requests(&self) -> bool {
        self.navigator_handle.has_pending_asset_requests()
    }

    pub fn pending_asset_requests(&self) -> Vec<PendingAssetRequest> {
        self.navigator_handle.pending_asset_requests()
    }

    /// Provides bytes for an on-demand external asset request and synchronously polls
    /// waiting navigator tasks inside the active deterministic scope.
    pub fn provide_virtual_asset(&mut self, url: &str, bytes: &[u8]) {
        self.provide_virtual_asset_with_options(url, None, None, bytes);
    }

    /// Provides bytes for an on-demand external asset request with optional redirected
    /// `final_url` and explicit `request_key`, then synchronously polls navigator tasks.
    pub fn provide_virtual_asset_with_options(
        &mut self,
        url: &str,
        final_url: Option<&str>,
        request_key: Option<&str>,
        bytes: &[u8],
    ) {
        self.navigator_handle
            .provide_asset_with_options(url, final_url, request_key, bytes.to_vec());
        {
            let _det_guard = self
                .virtual_clock
                .as_ref()
                .map(DeterministicScopeGuard::enter);
            self.navigator_handle.poll_tasks();
        }
        self.prepared_snapshot_frame = None;
        self.refresh_logical_state_hash();
    }

    /// Marks an on-demand external asset request as failed and synchronously polls
    /// waiting navigator tasks inside the active deterministic scope.
    pub fn fail_virtual_asset(&mut self, url: &str, error_message: &str) {
        self.fail_virtual_asset_with_key(url, None, error_message);
    }

    /// Marks an on-demand external asset request as failed with an optional explicit
    /// `request_key`, then synchronously polls waiting navigator tasks.
    pub fn fail_virtual_asset_with_key(
        &mut self,
        url: &str,
        request_key: Option<&str>,
        error_message: &str,
    ) {
        self.navigator_handle
            .fail_asset_with_key(url, request_key, error_message);
        {
            let _det_guard = self
                .virtual_clock
                .as_ref()
                .map(DeterministicScopeGuard::enter);
            self.navigator_handle.poll_tasks();
        }
        self.prepared_snapshot_frame = None;
        self.refresh_logical_state_hash();
    }

    /// Rebuilds state from a `ReplayEnvelope` while resolving on-demand external assets
    /// through a host callback (supporting lazy-mode runs and hybrid pre-packed + lazy runs).
    #[allow(clippy::too_many_arguments)]
    pub fn rebuild_from_replay_with_resolver<F>(
        swf_bytes: &[u8],
        swf_url: &str,
        envelope: &ReplayEnvelope,
        target_frame: u32,
        virtual_assets: BTreeMap<String, Vec<u8>>,
        wasm_build_id: String,
        ruffle_commit: String,
        mut resolver: F,
    ) -> Result<Self, String>
    where
        F: FnMut(&PendingAssetRequest) -> Result<Option<(Vec<u8>, Option<String>)>, String>,
    {
        let swf_sha256: [u8; 32] = Sha256::digest(swf_bytes).into();
        if swf_sha256 != envelope.swf_sha256 {
            return Err(format!(
                "SWF SHA-256 mismatch: expected {}, got {}",
                format_hex_bytes(&envelope.swf_sha256),
                format_hex_bytes(&swf_sha256)
            ));
        }

        let actual_manifest = crate::backends::compute_asset_manifest_sha256(&virtual_assets);
        match envelope.asset_manifest_sha256() {
            Some(expected_manifest) if expected_manifest != actual_manifest => {
                return Err(format!(
                    "Virtual asset manifest SHA-256 mismatch: expected {}, got {}",
                    format_hex_bytes(&expected_manifest),
                    format_hex_bytes(&actual_manifest)
                ));
            }
            None if !virtual_assets.is_empty() => {
                return Err(format!(
                    "Virtual asset manifest SHA-256 mismatch: replay has no virtual assets, host provided {}",
                    format_hex_bytes(&actual_manifest)
                ));
            }
            _ => {}
        }

        let mut cfg = DeterministicConfig::new(envelope.seed, envelope.start_epoch_ms)
            .with_fixed_fps(Some(envelope.fixed_fps));
        if let Some(tz) = envelope.timezone_offset_secs() {
            cfg = cfg.with_timezone_offset_secs(tz);
        }
        if let Some(max_checks) = envelope.max_timeout_checks() {
            cfg = cfg.with_max_timeout_checks(Some(max_checks));
        }
        let parameters = envelope.parameters();
        let effective_swf_url = if swf_url.trim().is_empty() {
            envelope.swf_url().unwrap_or("")
        } else {
            swf_url
        };
        let mut vm = Self::new_with_full_options(
            swf_bytes,
            effective_swf_url,
            envelope.base_url(),
            cfg,
            envelope.initial_sols.clone(),
            virtual_assets,
            true,
            parameters,
            wasm_build_id,
            ruffle_commit,
        )?;

        let mut drain_pending = |vm: &mut Self| -> Result<(), String> {
            for _round in 0..64 {
                if !vm.has_pending_asset_requests() {
                    break;
                }
                let pending = vm.pending_asset_requests();
                if pending.is_empty() {
                    break;
                }
                for req in pending {
                    match resolver(&req) {
                        Ok(Some((bytes, final_url))) => {
                            vm.provide_virtual_asset_with_options(
                                &req.resolved_url,
                                final_url.as_deref(),
                                Some(&req.request_key),
                                &bytes,
                            );
                        }
                        Ok(None) => {
                            vm.fail_virtual_asset_with_key(
                                &req.resolved_url,
                                Some(&req.request_key),
                                &format!("Asset resolver returned no data for {}", req.resolved_url),
                            );
                        }
                        Err(err) => {
                            vm.fail_virtual_asset_with_key(
                                &req.resolved_url,
                                Some(&req.request_key),
                                &err,
                            );
                        }
                    }
                }
            }
            Ok(())
        };

        drain_pending(&mut vm)?;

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
            drain_pending(&mut vm)?;
        }

        Ok(vm)
    }

    /// Rebuilds state from a `SaveStateEnvelope`'s Layer 1 canonical recipe while resolving
    /// on-demand external assets through a host callback.
    #[allow(clippy::too_many_arguments)]
    pub fn rebuild_from_save_state_recipe_with_resolver<F>(
        swf_bytes: &[u8],
        swf_url: &str,
        save: &SaveStateEnvelope,
        virtual_assets: BTreeMap<String, Vec<u8>>,
        wasm_build_id: String,
        ruffle_commit: String,
        resolver: F,
    ) -> Result<Self, String>
    where
        F: FnMut(&PendingAssetRequest) -> Result<Option<(Vec<u8>, Option<String>)>, String>,
    {
        let swf_sha256: [u8; 32] = Sha256::digest(swf_bytes).into();
        if swf_sha256 != save.swf_sha256 {
            return Err(format!(
                "SWF SHA-256 mismatch: expected {}, got {}",
                format_hex_bytes(&save.swf_sha256),
                format_hex_bytes(&swf_sha256)
            ));
        }
        let actual_manifest = crate::backends::compute_asset_manifest_sha256(&virtual_assets);
        match save.asset_manifest_sha256() {
            Some(expected_manifest) if expected_manifest != actual_manifest => {
                return Err(format!(
                    "Virtual asset manifest SHA-256 mismatch: expected {}, got {}",
                    format_hex_bytes(&expected_manifest),
                    format_hex_bytes(&actual_manifest)
                ));
            }
            None if !virtual_assets.is_empty() => {
                return Err(format!(
                    "Virtual asset manifest SHA-256 mismatch: save state has no virtual assets, host provided {}",
                    format_hex_bytes(&actual_manifest)
                ));
            }
            _ => {}
        }
        if save.canonical_recipe.is_empty() {
            return Err(
                "Save state does not contain a Layer 1 canonical recipe for cross-version recovery"
                    .into(),
            );
        }
        let mut replay = ReplayEnvelope::decode(&save.canonical_recipe)?;
        if replay.base_url().is_none()
            && let Some(save_base) = save.base_url()
        {
            replay.set_base_url(save_base);
        }
        if save.frame_index > replay.total_frames {
            return Err(format!(
                "Save state frame_index ({}) exceeds canonical recipe total_frames ({})",
                save.frame_index, replay.total_frames
            ));
        }
        let effective_swf_url = if swf_url.trim().is_empty() {
            save.swf_url().unwrap_or("")
        } else {
            swf_url
        };
        Self::rebuild_from_replay_with_resolver(
            swf_bytes,
            effective_swf_url,
            &replay,
            save.frame_index,
            virtual_assets,
            wasm_build_id,
            ruffle_commit,
            resolver,
        )
    }

    pub fn parameters(&self) -> &[(String, String)] {
        &self.parameters
    }

    pub fn timezone_offset_secs(&self) -> i32 {
        self.config.timezone_offset_secs
    }

    pub fn metadata(&self) -> &MovieMetadata {
        &self.metadata
    }

    pub fn movie_metadata_json(&self) -> Result<String, String> {
        serde_json::to_string(&self.metadata).map_err(|e| e.to_string())
    }

    /// Deterministically rasterizes the current live frame on CPU via `SoftCanvas` into
    /// `(width, height, straight_rgba_bytes)` — 100% browser/GPU-independent.
    ///
    /// Always invokes `Player::render()` with one-shot command capture so advancing with
    /// `render: false` never returns stale pixels and steady-state WASM RAM never retains
    /// a duplicate command-list AST.
    pub fn render_frame_rgba(&mut self) -> (u32, u32, Vec<u8>) {
        self.render_handle.begin_rgba_capture();
        {
            let mut lock = self.player.lock().unwrap();
            lock.render();
        }
        self.render_handle.finish_rgba_capture_and_rasterize()
    }

    /// Returns the cached `(shape_count, bitmap_count)` without locking or touching
    /// WASM shadow stack so `getMemoryStats()` never perturbs raw `getStateHash()`.
    pub fn resource_counts(&self) -> (usize, usize) {
        (self.last_shape_count, self.last_bitmap_count)
    }

    /// Returns the cached virtual elapsed milliseconds without locking or touching
    /// WASM shadow stack so `getVirtualTimeMs()` / predicate `stepUntil()` never
    /// perturb raw `getStateHash()`.
    pub fn virtual_elapsed_ms(&self) -> f64 {
        self.last_virtual_elapsed_ms
    }

    /// Returns the cached virtual Unix epoch milliseconds without locking or touching
    /// WASM shadow stack so `getVirtualTimeMs()` / predicate `stepUntil()` never
    /// perturb raw `getStateHash()`.
    pub fn virtual_epoch_ms(&self) -> i64 {
        self.last_virtual_epoch_ms
    }

    pub fn set_capture_traces(&mut self, enabled: bool) {
        self.log_handle.set_enabled(enabled);
    }

    pub fn drain_traces(&mut self) -> Vec<String> {
        self.log_handle.drain()
    }

    pub fn set_capture_fscommands(&mut self, enabled: bool) {
        self.fscommand_handle.set_enabled(enabled);
    }

    pub fn drain_fscommands(&mut self) -> Vec<(String, String)> {
        self.fscommand_handle.drain()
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

        // Apply corrected inputs for frames >= target_frame (preserving omitted frames,
        // matching the web `DeterministicPlayerController::rollbackAndResimulate` semantics).
        for frame in target_frame..current_frame {
            if let Some(corrected) = corrected_inputs.get(&frame) {
                if corrected.is_empty() {
                    self.inputs_by_frame.remove(&frame);
                } else {
                    self.inputs_by_frame.insert(frame, corrected.clone());
                }
            }
        }

        // Rebuild cleanly and fast-forward with render: false (render only on final frame)
        let mut events = Vec::new();
        for (&frame, evs) in &self.inputs_by_frame {
            if frame < current_frame {
                for ev in evs {
                    events.push(StampedEvent {
                        frame,
                        player_id: 0,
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
