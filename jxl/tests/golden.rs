//! There is no JPEG XL decoder here, so these pin the exact output of files that libjxl decoded back to the input
//! pixels, or to the input JPEG byte for byte. If the encoder changes on purpose, check the new output with libjxl
//! (`djxl`) before updating the hashes.
use rc_core::image::{ColorType, Image};
use rc_core::util::checksum::crc32;

fn picture(w: u32, h: u32, color: ColorType, depth: u8) -> Image {
    let len = w as usize * h as usize * color.channels() * usize::from(depth / 8);
    let data = (0..len).map(|i| (i * 7 + i / 1000) as u8).collect();
    Image::new(w, h, color, depth, data).unwrap()
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read([env!("CARGO_MANIFEST_DIR"), "..", "fixtures", name].iter().collect::<std::path::PathBuf>()).unwrap()
}

#[test]
fn lossless_output_is_unchanged() {
    for (w, h, color, depth, expected) in [
        (1, 1, ColorType::Gray, 8, 0x0d904bfa),
        (300, 20, ColorType::Rgb, 8, 0x8bb53b45),
        (17, 9, ColorType::Rgba, 16, 0x333e4856),
        (40, 600, ColorType::GrayAlpha, 8, 0x89dc5a0b),
    ] {
        let out = rc_jxl::encode_lossless(&picture(w, h, color, depth)).unwrap();
        assert_eq!(crc32(&out), expected, "{w}x{h} {color:?} {depth}");
    }
}

#[test]
fn jpeg_repacking_is_unchanged() {
    for (name, expected) in [("gray8.jpg", 0x4206b02a), ("icc.jpg", 0x79d0be39), ("rgb8_prog.jpg", 0x1ee048b0)] {
        let out = rc_jxl::encode_jpeg_reversible(&fixture(name)).unwrap();
        assert_eq!(crc32(&out), expected, "{name}");
    }
}

#[test]
fn what_cannot_be_kept_is_refused() {
    // Arithmetic coding cannot be reproduced, and four-component files cannot be carried at all.
    for name in ["arith_gray.jpg", "cmyk.jpg"] {
        assert!(rc_jxl::encode_jpeg_reversible(&fixture(name)).is_err(), "{name}");
    }
    // A profile for the wrong number of channels.
    let mut img = picture(4, 4, ColorType::Rgb, 8);
    img.meta.icc = Some(vec![0; 128]);
    assert!(rc_jxl::encode_lossless(&img).is_err());
}

#[test]
fn damaged_jpegs_do_not_panic() {
    for name in ["gray8.jpg", "rgb8_prog.jpg"] {
        let original = fixture(name);
        for at in 2..original.len() {
            let mut data = original.clone();
            data[at] ^= 0x41;
            let _ = rc_jxl::encode_jpeg_reversible(&data);
            let _ = rc_jxl::encode_jpeg_reversible(&original[..at]);
        }
    }
}
