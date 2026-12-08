#![no_main]
use libfuzzer_sys::fuzz_target;

// Repacking a JPEG as JPEG XL, including rebuilding the original from its parsed description.
fuzz_target!(|data: &[u8]| {
    let _ = rc_jxl::encode_jpeg_reversible(data);
});
