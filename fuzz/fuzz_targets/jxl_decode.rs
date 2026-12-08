#![no_main]
use libfuzzer_sys::fuzz_target;

// Reading a JPEG XL file or bare codestream.
fuzz_target!(|data: &[u8]| {
    if rc_jxl::dimensions(data).is_ok_and(|(w, h)| u64::from(w) * u64::from(h) <= 1 << 20) {
        let _ = rc_jxl::decode(data);
    }
});
