//! Isolated Deterministic Ruffle VM (`ruffle_det_vm`).
//!
//! Compiles to a standalone, zero-`externref` WASM module (`ruffle_det_vm.wasm`)
//! for 100% deterministic Flash playback, portable 4 KB page-delta save states
//! with cross-version Layer-1 recipe fallback, tiny shareable replays, and
//! rollback-ready frame stepping.

pub mod backends;
pub mod format;
pub mod vm;

#[cfg(target_family = "wasm")]
mod wasm_entropy;

#[cfg(all(target_family = "wasm", feature = "wasm_bindgen_api"))]
pub mod wasm_api;

#[cfg(all(target_family = "wasm", feature = "wasm_c_abi"))]
pub mod c_abi;
