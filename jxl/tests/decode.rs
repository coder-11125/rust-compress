//! Reading: what the encoder writes comes back unchanged, as do files made by libjxl, and damage is an error.

use rc_core::animation::{AnimFrame, Animation};
use rc_core::image::{ColorType, Image};
use rc_jxl::{Decoded, decode};

fn picture(w: u32, h: u32, color: ColorType, depth: u8) -> Image {
    let samples = w as usize * h as usize * color.channels();
    let value = |i: usize| ((i * 31 + (i / 97) * (i / 89)) % 251) as u8;
    let data = (0..samples * usize::from(depth / 8)).map(value).collect();
    Image::new(w, h, color, depth, data).unwrap()
}

fn still(data: &[u8]) -> Image {
    match decode(data).unwrap() {
        Decoded::Still(image) => image,
        Decoded::Animation(_) => panic!("expected a still"),
    }
}

#[test]
fn lossless_output_comes_back() {
    for color in [ColorType::Gray, ColorType::GrayAlpha, ColorType::Rgb, ColorType::Rgba] {
        for depth in [8, 16] {
            for (w, h) in [(1, 1), (67, 45), (300, 270)] {
                let image = picture(w, h, color, depth);
                assert_eq!(still(&rc_jxl::encode_lossless(&image).unwrap()), image, "{color:?} {depth} {w}x{h}");
            }
        }
    }
}

#[test]
fn profile_and_metadata_come_back() {
    let mut image = picture(20, 10, ColorType::Rgb, 8);
    let mut icc = vec![0u8; 400];
    icc[..4].copy_from_slice(&400u32.to_be_bytes());
    icc[16..20].copy_from_slice(b"RGB ");
    icc[36..40].copy_from_slice(b"acsp");
    for (i, b) in icc.iter_mut().enumerate().skip(128) {
        *b = (i % 17) as u8;
    }
    image.meta.icc = Some(icc);
    image.meta.xmp = Some(b"<x:xmpmeta/>".to_vec());
    assert_eq!(still(&rc_jxl::encode_lossless(&image).unwrap()), image);
}

#[test]
fn animations_come_back() {
    let frame = |d| AnimFrame { image: picture(33, 21, ColorType::Rgba, 8), duration_ms: d };
    let anim = Animation { width: 33, height: 21, frames: vec![frame(40), frame(250)], loop_forever: true };
    let Decoded::Animation(back) = decode(&rc_jxl::encode_animation(&anim).unwrap()).unwrap() else {
        panic!("expected an animation")
    };
    assert_eq!(back.loop_forever, anim.loop_forever);
    let durations: Vec<u32> = back.frames.iter().map(|f| f.duration_ms).collect();
    assert_eq!(durations, [40, 250]);
    assert!(back.frames.iter().zip(&anim.frames).all(|(a, b)| a.image == b.image));
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let error: f64 = a.iter().zip(b).map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2)).sum();
    10.0 * (255.0 * 255.0 * a.len() as f64 / error.max(1e-9)).log10()
}

/// A smooth picture, which a lossy coder keeps closely.
fn smooth(w: u32, h: u32, color: ColorType) -> Image {
    let channels = color.channels();
    let value = |i: usize| {
        let (x, y, c) = (i / channels % w as usize, i / channels / w as usize, i % channels);
        (128.0 + 60.0 * ((x + 30 * c) as f32 / 23.0).sin() + 50.0 * (y as f32 / 31.0).cos()) as u8
    };
    Image::new(w, h, color, 8, (0..w as usize * h as usize * channels).map(value).collect()).unwrap()
}

#[test]
fn lossy_output_comes_back_closely() {
    for color in [ColorType::Gray, ColorType::Rgb] {
        for (w, h) in [(1, 1), (67, 45), (300, 270)] {
            let image = smooth(w, h, color);
            let back = still(&rc_jxl::encode_lossy(&image, 90).unwrap());
            assert_eq!((back.width, back.height, back.color), (w, h, color));
            let quality = psnr(&back.data, &image.data);
            assert!(quality > 36.0, "{color:?} {w}x{h}: {quality}");
        }
    }
}

#[test]
fn lossy_keeps_transparency_and_the_colour_profile() {
    // Transparency is exact, whether it fits one group or spans several.
    for (w, h) in [(60, 40), (300, 270)] {
        let colour = smooth(w, h, ColorType::Rgb);
        let alpha: Vec<u8> = (0..w * h).map(|i| (i % 251) as u8).collect();
        let data = colour.data.chunks_exact(3).zip(&alpha).flat_map(|(p, &a)| [p[0], p[1], p[2], a]).collect();
        let image = Image::new(w, h, ColorType::Rgba, 8, data).unwrap();
        let back = still(&rc_jxl::encode_lossy(&image, 90).unwrap());
        assert_eq!(back.color, ColorType::Rgba);
        assert!(back.data.iter().skip(3).step_by(4).eq(alpha.iter()));
    }

    let jpeg = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../fixtures/icc.jpg")).unwrap();
    let image = rc_jpeg::decode::decode(&jpeg).unwrap();
    let back = still(&rc_jxl::encode_lossy(&image, 95).unwrap());
    assert_eq!(back.meta.icc, image.meta.icc);
    // Converting through the profile costs nothing: the same pixels taken as sRGB come back no closer.
    let mut untagged = image.clone();
    untagged.meta.icc = None;
    let plain = still(&rc_jxl::encode_lossy(&untagged, 95).unwrap());
    let (with, without) = (psnr(&back.data, &image.data), psnr(&plain.data, &image.data));
    assert!(with > without - 1.0, "{with} {without}");
}

#[test]
fn lossy_animations_keep_frames_and_timing() {
    let frames = [30, 500]
        .map(|ms| rc_core::animation::AnimFrame { image: smooth(40, 24, ColorType::Rgb), duration_ms: ms })
        .to_vec();
    let anim = rc_core::animation::Animation { width: 40, height: 24, frames, loop_forever: true };
    let Decoded::Animation(back) = decode(&rc_jxl::encode_lossy_animation(&anim, 90).unwrap()).unwrap() else {
        panic!("not an animation")
    };
    assert_eq!(back.frames.iter().map(|f| f.duration_ms).collect::<Vec<_>>(), [30, 500]);
    assert!(psnr(&back.frames[1].image.data, &anim.frames[1].image.data) > 36.0);
}

#[test]
fn repacked_jpegs_are_read() {
    for name in ["rgb8_prog.jpg", "gray8.jpg", "icc.jpg"] {
        let jpeg = std::fs::read(format!("{}/../fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap();
        let coefficients = rc_jpeg::decode::parse(&jpeg).unwrap().into_coefs().unwrap();
        let expected = rc_jpeg::decode::decode(&jpeg).unwrap();
        let back = still(&rc_jxl::encode_jpeg(&coefficients, 1).unwrap());
        assert_eq!((back.width, back.height), (expected.width, expected.height), "{name}");
        // The two differ only in how they round and upsample.
        let quality = psnr(&back.data, &expected.data);
        assert!(quality > 30.0, "{name}: {quality}");
    }
}

/// Lossy files written by libjxl (see `fixtures/make_jxl.py`): small and large transforms, both filters.
#[test]
fn reads_libjxl_lossy_files() {
    for (name, minimum) in [("libjxl_lossy", 40.0), ("libjxl_lossy_alpha", 40.0)] {
        let path = format!("{}/../fixtures/{name}.jxl", env!("CARGO_MANIFEST_DIR"));
        let image = still(&std::fs::read(path).unwrap());
        assert_eq!((image.width, image.height), (300, 270), "{name}");
        let channels = image.color.channels();
        let expected: Vec<u8> = (0..300 * 270 * channels)
            .map(|i| {
                let (x, y, c) = (i / channels % 300, i / channels / 300, i % channels);
                (128.0 + 60.0 * ((x + 30 * c) as f64 / 23.0).sin() + 50.0 * (y as f64 / 31.0).cos()) as u8
            })
            .collect();
        let quality = psnr(&image.data, &expected);
        assert!(quality > minimum, "{name}: {quality}");
    }
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("{}/../fixtures/libjxl_{name}.jxl", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

/// EXIF and XMP stored in Brotli-compressed `brob` boxes are read like plain ones.
#[test]
fn reads_compressed_metadata() {
    let image = still(&fixture("brob"));
    let expected: Vec<u8> = (0..8 * 8 * 3).map(|i| ((i / 3 % 8) * 30 + (i / 24) * 3 + (i % 3) * 50) as u8).collect();
    assert_eq!(image.data, expected);
    let xmp = String::from_utf8(image.meta.xmp.clone().unwrap()).unwrap();
    assert!(xmp.contains("<dc:title>Brotli compressed metadata</dc:title>"), "{xmp}");
    let exif = image.meta.exif.clone().unwrap();
    assert!(exif.windows(9).any(|w| w == b"brob test"));
}

/// A CMYK picture with its own profile comes out as sRGB, by the profile's table. The expected colours are what lcms2
/// makes of the same inks (a plain `(1 - c) * (1 - k)` would be up to 13 levels off).
#[test]
fn converts_cmyk_through_the_profile() {
    let image = still(&fixture("cmyk"));
    assert_eq!((image.width, image.height, image.color, image.depth), (24, 24, ColorType::Rgb, 8));
    assert!(image.meta.icc.is_none());
    for (x, y, rgb) in [
        (0, 0, [255, 255, 255]),
        (23, 0, [2, 93, 52]),
        (0, 23, [255, 4, 140]),
        (23, 23, [10, 3, 29]),
        (12, 5, [102, 163, 138]),
        (5, 12, [201, 124, 170]),
        (20, 3, [25, 119, 76]),
    ] {
        let at = (y * 24 + x) * 3;
        for c in 0..3 {
            let got = i32::from(image.data[at + c]);
            assert!((got - rgb[c]).abs() <= 2, "({x}, {y}) channel {c}: {got} against {}", rgb[c]);
        }
    }
}

/// The 300 by 270 picture behind most of the libjxl fixtures.
fn original() -> Vec<u8> {
    (0..300 * 270 * 3)
        .map(|i| {
            let (x, y, c) = (i / 3 % 300, i / 3 / 300, i % 3);
            (128.0 + 60.0 * ((x + 30 * c) as f64 / 23.0).sin() + 50.0 * (y as f64 / 31.0).cos()) as u8
        })
        .collect()
}

/// Progressive passes with a separate low-frequency frame, squeeze, lossy Modular, upsampling with noise, layers and
/// patches.
#[test]
fn reads_libjxl_frame_features() {
    let original = original();
    for (name, minimum) in [("progressive", 40.0), ("modular_lossy", 40.0), ("upsampled_noise", 30.0)] {
        let image = still(&fixture(name));
        assert_eq!((image.width, image.height), (300, 270), "{name}");
        let quality = psnr(&image.data, &original);
        assert!(quality > minimum, "{name}: {quality}");
    }
    assert_eq!(still(&fixture("squeeze")).data, original);

    let mut layered = original.clone();
    for y in 0..60 {
        for x in 0..70 {
            for c in 0..3 {
                layered[((y + 30) * 300 + x) * 3 + c] = 255 - original[(y * 300 + x + 10) * 3 + c];
            }
        }
    }
    assert_eq!(still(&fixture("layers")).data, layered);

    // Black strokes on white, every nine pixels.
    let image = still(&fixture("patches"));
    let at = |x: usize, y: usize| image.data[(y * 300 + x) * 3];
    assert!(at(0, 0) < 40 && at(4, 4) < 40 && at(4, 1) > 215 && at(90, 20) < 40 && at(94, 17) > 215);
}

#[test]
fn reads_floating_point_and_hdr() {
    // Float samples are rounded into 16 bits.
    let image = still(&fixture("float"));
    assert_eq!((image.width, image.height, image.depth), (60, 40, 16));
    let original = original();
    for (i, v) in image.data.chunks_exact(2).enumerate() {
        let (x, y, c) = (i / 3 % 60, i / 3 / 60, i % 3);
        let expected = u32::from(original[(y * 300 + x) * 3 + c]) * 257;
        assert!(u32::from(u16::from_be_bytes([v[0], v[1]])).abs_diff(expected) <= 1);
    }

    // The colour space comes out as a profile, and named for PNG.
    let image = still(&fixture("p3_pq"));
    assert!(image.meta.icc.is_some_and(|p| p.len() > 128 && &p[36..40] == b"acsp"));
    assert_eq!(image.meta.png_color, [(*b"cICP", vec![12, 16, 0, 1])]);
    let high: Vec<u8> = image.data.iter().step_by(2).copied().collect();
    assert!(psnr(&high, &original) > 35.0);
}

#[test]
fn damaged_files_do_not_panic() {
    let files = [
        rc_jxl::encode_lossless(&picture(61, 33, ColorType::Rgba, 8)).unwrap(),
        std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../fixtures/libjxl_rgb.jxl")).unwrap(),
        std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../fixtures/libjxl_palette.jxl")).unwrap(),
        std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../fixtures/libjxl_lossy.jxl")).unwrap(),
        std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../fixtures/libjxl_lossy_alpha.jxl")).unwrap(),
        rc_jxl::encode_lossy(&smooth(61, 33, ColorType::Rgb), 70).unwrap(),
        fixture("progressive"),
        fixture("squeeze"),
        fixture("modular_lossy"),
        fixture("upsampled_noise"),
        fixture("layers"),
        fixture("patches"),
        fixture("float"),
        fixture("p3_pq"),
        fixture("brob"),
        fixture("cmyk"),
    ];
    for data in &files {
        for cut in 0..data.len().min(200) {
            assert!(decode(&data[..cut]).is_err());
        }
        let mut state = 7u64;
        for _ in 0..150 {
            let mut bad = data.clone();
            for _ in 0..3 {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let at = (state >> 33) as usize % bad.len();
                bad[at] ^= 1 << (state % 8);
            }
            let _ = decode(&bad);
        }
    }
}

/// Files written by libjxl, whose pixels follow the same formula as the ones in `fixtures/make_jxl.py`.
#[test]
fn reads_libjxl_files() {
    for (name, channels, colours) in [("libjxl_rgb", 3, 0), ("libjxl_palette", 3, 5), ("libjxl_gray16", 1, 0)] {
        let path = format!("{}/../fixtures/{name}.jxl", env!("CARGO_MANIFEST_DIR"));
        let image = still(&std::fs::read(path).unwrap());
        assert_eq!((image.width, image.height, image.color.channels()), (300, 270, channels), "{name}");
        let mut expected = Vec::new();
        for y in 0..270usize {
            for x in 0..300usize {
                let k = if colours > 0 { (x / 7 + y / 5) % colours } else { 0 };
                for c in 0..channels {
                    if image.depth == 16 {
                        expected.extend((((x * x + y * 977) % 65536) as u16).to_be_bytes());
                    } else if colours > 0 {
                        expected.push((k * 50 + c * 3) as u8);
                    } else {
                        expected.push(((x * 3 + y * (c + 1) + x * y / 64) % 256) as u8);
                    }
                }
            }
        }
        assert!(image.data == expected, "{name}");
    }
}
