# Ruffle Deterministic Libretro Core (`ruffle_det_libretro`)

Standalone Libretro core for RetroArch powered by `ruffle_det_vm` inside an embedded `wasmtime` JIT sandbox and `ruffle_render_wgpu` hardware Vulkan / OpenGL rendering (with automatic deterministic `SoftCanvas` CPU fallback).

## Building

1. Build the zero-import generic C-ABI WASM guest module:
   ```bash
   RUSTFLAGS='--cfg getrandom_backend="custom"' cargo build --release      --target wasm32-unknown-unknown -p ruffle_det_vm      --no-default-features --features wasm_c_abi
   ```
2. Build the Libretro core shared library (embeds `ruffle_det_vm.wasm` automatically):
   ```bash
   cargo build --manifest-path libretro/Cargo.toml --release
   ```
3. Run the headless Libretro E2E, Rewind/Netplay, GPU, and performance test suite:
   ```bash
   cargo test --manifest-path libretro/Cargo.toml --release -- --nocapture --test-threads=1
   ```

## Installing in RetroArch

Copy the built core (`ruffle_det_libretro.so` / `.dll` / `.dylib`) into RetroArch's `cores/` directory and `ruffle_det_libretro.info` into RetroArch's `info/` directory.
