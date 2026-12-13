#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(events) = ruffle_det_vm::format::decode_input_batch(data) {
        let _ = ruffle_det_vm::format::encode_input_batch(&events);
    }
});
