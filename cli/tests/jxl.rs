//! `-f jxl` and `.jxl` input: lossless and lossy output, JPEG repacking, reading, and refusals instead of silently
//! losing something.
use assert_cmd::Command;
use std::path::PathBuf;

fn fixture_path(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "..", "fixtures", name].iter().collect()
}

fn rc() -> Command {
    Command::cargo_bin("rc").unwrap()
}

#[test]
fn writes_a_jxl_codestream() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("a.jxl");
    rc().arg(fixture_path("rgb8_key.png")).args(["-f", "jxl", "-o"]).arg(&out).assert().success();
    assert!(std::fs::read(&out).unwrap().starts_with(&[0xFF, 0x0A]));
}

#[test]
fn refuses_what_it_cannot_do() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("a.jxl");
    for (input, extra) in [("cmyk.jpg", None), ("libjxl_rgb.jxl", Some("--target-ssim=0.9"))] {
        rc().arg(fixture_path(input)).args(["-f", "jxl", "-o"]).arg(&out).args(extra).assert().failure();
        assert!(!out.exists(), "{input} {extra:?}");
    }
}

#[test]
fn repacks_jpegs_and_writes_animations() {
    let dir = tempfile::tempdir().unwrap();
    for (input, extra, start) in [
        ("rgb8_prog.jpg", None, &[0xFF, 0x0A][..]),
        // Keeping metadata means keeping the JPEG recoverable, which needs the container.
        ("rgb8_prog.jpg", Some("--keep-metadata"), b"\0\0\0\x0cJXL "),
        ("apng_anim.png", None, &[0xFF, 0x0A]),
    ] {
        let out = dir.path().join("a.jxl");
        rc().arg(fixture_path(input)).args(["-f", "jxl", "--force", "-o"]).arg(&out).args(extra).assert().success();
        assert!(std::fs::read(&out).unwrap().starts_with(start), "{input} {extra:?}");
    }
}

#[test]
fn writes_lossy_and_reads_lossless() {
    let dir = tempfile::tempdir().unwrap();
    let lossy = dir.path().join("lossy.jxl");
    rc().arg(fixture_path("rgb8.png")).args(["-f", "jxl", "--lossy", "-o"]).arg(&lossy).assert().success();
    assert!(std::fs::read(&lossy).unwrap().starts_with(&[0xFF, 0x0A]));

    let png = dir.path().join("a.png");
    rc().arg(fixture_path("libjxl_rgb.jxl")).args(["-f", "png", "-o"]).arg(&png).assert().success();
    assert!(std::fs::read(&png).unwrap().starts_with(b"\x89PNG"));
}

#[test]
fn lossy_takes_transparency_animation_and_targets() {
    let dir = tempfile::tempdir().unwrap();
    for (input, extra) in
        [("rgb8_key.png", None), ("apng_anim.png", None), ("rgb8.png", Some("--target-ssimulacra2=60"))]
    {
        let out = dir.path().join("a.jxl");
        let args = ["-f", "jxl", "--lossy", "--force", "-o"];
        rc().arg(fixture_path(input)).args(args).arg(&out).args(extra).assert().success();
        let back = dir.path().join("a.png");
        rc().arg(&out).args(["-f", "png", "--force", "-o"]).arg(&back).assert().success();
    }
}

#[test]
fn animation_metadata_is_kept_only_on_request() {
    use rc_core::animation::{AnimFrame, Animation};
    use rc_core::image::{ColorType, Image};
    let mut image = Image::new(16, 16, ColorType::Rgb, 8, vec![90; 768]).unwrap();
    image.meta.xmp = Some(b"<secret-place/>".to_vec());
    let frames = vec![AnimFrame { image, duration_ms: 100 }; 2];
    let anim = Animation { width: 16, height: 16, frames, loop_forever: true };
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("in.jxl");
    std::fs::write(&source, rc_jxl::encode_animation(&anim).unwrap()).unwrap();

    let out = dir.path().join("out.jxl");
    for (extra, kept) in [(&[][..], false), (&["--lossy"][..], false), (&["--keep-metadata"][..], true)] {
        rc().arg(&source).args(["-f", "jxl", "--force", "-o"]).arg(&out).args(extra).assert().success();
        let found = std::fs::read(&out).unwrap().windows(12).any(|w| w == b"secret-place");
        assert_eq!(found, kept, "{extra:?}");
    }
}

#[test]
fn refuses_a_layer_far_larger_than_the_picture() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("a.png");
    rc().arg(fixture_path("jxl_huge_layer.jxl")).args(["-f", "png", "-o"]).arg(&out).assert().failure();
    assert!(!out.exists());
}
