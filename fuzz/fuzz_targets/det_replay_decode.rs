#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(env) = ruffle_det_vm::format::ReplayEnvelope::decode(data) {
        let _ = env.encode();
    }
});
