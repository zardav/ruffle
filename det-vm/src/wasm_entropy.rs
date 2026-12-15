//! Deterministic `getrandom` v0.4 custom backend for `wasm32-unknown-unknown` builds.
//!
//! Activated via `RUSTFLAGS='--cfg getrandom_backend="custom"'`.
//! Shared across all WASM export surfaces (`wasm_bindgen_api` and `wasm_c_abi`).
//!
//! NOTE: `getrandom` v0.4 expects the exported symbol `__getrandom_v03_custom`.
//! If upgrading `getrandom` in `Cargo.toml`, verify its custom backend ABI symbol name.

#[cfg(getrandom_backend = "custom")]
static DET_ENTROPY_STATE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0x5246_4445_5448_4153);

pub(crate) fn seed_det_entropy(seed: u64) {
    #[cfg(getrandom_backend = "custom")]
    {
        DET_ENTROPY_STATE.store(
            seed ^ 0x5246_4445_5448_4153,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    #[cfg(not(getrandom_backend = "custom"))]
    let _ = seed;
}

#[cfg(getrandom_backend = "custom")]
#[unsafe(no_mangle)]
unsafe extern "Rust" fn __getrandom_v03_custom(
    dest: *mut u8,
    len: usize,
) -> Result<(), getrandom::Error> { // det-allow: custom deterministic getrandom backend implementation
    use std::sync::atomic::Ordering;
    // SAFETY: Caller (`getrandom`) guarantees `dest` is valid for writes of `len` bytes.
    let mut offset = 0usize;
    while offset < len {
        let mut x = DET_ENTROPY_STATE
            .fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed)
            .wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let word = (x ^ (x >> 31)).to_le_bytes();
        let take = (len - offset).min(8);
        for (i, &b) in word[..take].iter().enumerate() {
            unsafe {
                dest.add(offset + i).write(b);
            }
        }
        offset += take;
    }
    Ok(())
}
