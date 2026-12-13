#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let baseline = [0u8; 65_536];
    let _ = ruffle_det_vm::format::PageDeltaCodec::decode_raw(&baseline, data);
});
