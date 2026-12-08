//! Per-file processing: read -> decode -> encode -> never-grow check -> atomic write.

use crate::cli::{ArithmeticArg, BitDepthArg, Cli, SubsamplingArg};
use crate::collect::{Format, Job, is_stdio, target_format};
use crate::report::{Report, Status};
use rc_avif as avif;
use rc_core::animation::{AnimFrame, Animation};
use rc_core::error::{Error, Result};
use rc_core::exif;
use rc_core::image::{ColorType, Image, Metadata};
use rc_core::metrics;
use rc_core::resize;
use rc_gif as gif;
use rc_jpeg as jpeg;
use rc_png as png;
use rc_webp as webp;
use std::fs;
use std::io::{Read, Write};
use std::path::Path;

/// An encoded file plus an optional note for the report (e.g. the quality that was chosen).
struct Encoded {
    bytes: Vec<u8>,
    note: Option<String>,
    /// The user asked for a change (resizing) that the original bytes cannot satisfy, so the
    /// never-grow fallback to the original file must not apply.
    forced: bool,
}

impl From<Vec<u8>> for Encoded {
    fn from(bytes: Vec<u8>) -> Self {
        Encoded { bytes, note: None, forced: false }
    }
}

impl Encoded {
    /// Record that the image was resized, folding the description into the report note.
    fn resized(mut self, what: Option<String>) -> Self {
        if let Some(what) = what {
            self.forced = true;
            self.note = Some(match self.note.take() {
                Some(n) => format!("{what}, {n}"),
                None => what,
            });
        }
        self
    }
}

/// Shrink `img` as requested by `--resize`. Returns the image and a report note if it changed.
fn resize_image(img: Image, cli: &Cli) -> (Image, Option<String>) {
    let Some(spec) = cli.resize else { return (img, None) };
    let (w, h) = (img.width, img.height);
    let (nw, nh) = resize::target_size(spec, w, h);
    if (nw, nh) == (w, h) {
        return (img, None);
    }
    let space = if cli.resize_encoded { resize::Space::Encoded } else { resize::Space::Linear };
    let mut out = resize::resize_in(&img, nw, nh, space);
    let fix = exif::Fix { dims: Some((nw, nh)), drop_thumbnail: true, ..Default::default() };
    if let Some(e) = out.meta.exif.as_mut() {
        exif::tidy(e, fix);
    }
    (out, Some(format!("resized {w}x{h} -> {nw}x{nh}")))
}

/// Whether the JPEG written for this input uses arithmetic coding. `source_arithmetic` says the input was an
/// arithmetic-coded JPEG, which `--arithmetic auto` keeps.
fn use_arithmetic(cli: &Cli, source_arithmetic: bool) -> bool {
    match cli.arithmetic {
        ArithmeticArg::On => true,
        ArithmeticArg::Off => false,
        ArithmeticArg::Auto => source_arithmetic,
    }
}

/// Serialize quantized coefficients with the smaller of the baseline/progressive layouts of the chosen coding.
fn write_jpeg_bytes(ci: &jpeg::encode::CoefImage, arithmetic: bool) -> Vec<u8> {
    if arithmetic { jpeg::arith::write_arithmetic(ci) } else { jpeg::encode::write_best(ci) }
}

/// Append `extra` to the report note.
fn add_note(e: &mut Encoded, extra: &str) {
    e.note = Some(match e.note.take() {
        Some(n) => format!("{n}, {extra}"),
        None => extra.to_string(),
    });
}

#[derive(Clone, Copy)]
enum Target {
    Ssim(f64),
    Psnr(f64),
    MsSsim(f64),
    Ssimulacra2(f64),
    Size(u64),
}

fn target(cli: &Cli) -> Option<Target> {
    if let Some(v) = cli.target_ssim {
        Some(Target::Ssim(v))
    } else if let Some(v) = cli.target_psnr {
        Some(Target::Psnr(v))
    } else if let Some(v) = cli.target_ms_ssim {
        Some(Target::MsSsim(v))
    } else if let Some(v) = cli.target_ssimulacra2 {
        Some(Target::Ssimulacra2(v))
    } else {
        cli.target_size.map(Target::Size)
    }
}

fn metric_name(t: Target) -> &'static str {
    match t {
        Target::Ssim(_) => "ssim",
        Target::Psnr(_) => "psnr",
        Target::MsSsim(_) => "ms-ssim",
        Target::Ssimulacra2(_) => "ssimulacra2",
        Target::Size(_) => "size",
    }
}

fn target_value(t: Target) -> f64 {
    match t {
        Target::Ssim(v) | Target::Psnr(v) | Target::MsSsim(v) | Target::Ssimulacra2(v) => v,
        Target::Size(_) => 0.0,
    }
}

fn score(reference: &Image, candidate: &Image, t: Target) -> Result<f64> {
    Ok(match t {
        Target::Ssim(_) => metrics::ssim(reference, candidate),
        Target::Psnr(_) => metrics::psnr(reference, candidate),
        Target::MsSsim(_) => metrics::ms_ssim(reference, candidate),
        Target::Ssimulacra2(_) => return rc_core::ssimulacra2::ssimulacra2(reference, candidate),
        Target::Size(_) => 0.0,
    })
}

/// Canonical 8-bit RGBA view for metric comparisons.
fn rgba8(img: &Image) -> Image {
    let src = img.to_depth8();
    let ch = src.color.channels();
    let mut data = Vec::with_capacity(src.data.len() / ch * 4);
    for p in src.data.chunks_exact(ch) {
        match src.color {
            ColorType::Gray => data.extend_from_slice(&[p[0], p[0], p[0], 255]),
            ColorType::GrayAlpha => data.extend_from_slice(&[p[0], p[0], p[0], p[1]]),
            ColorType::Rgb => data.extend_from_slice(&[p[0], p[1], p[2], 255]),
            ColorType::Rgba => data.extend_from_slice(&p[..4]),
        }
    }
    Image::new(src.width, src.height, ColorType::Rgba, 8, data).expect("rgba8 keeps dimensions")
}

/// Smallest parameter whose score still meets `target` (score is assumed to grow with the parameter).
fn bisect_score(min: u16, max: u16, target: f64, mut score: impl FnMut(u16) -> Result<f64>) -> Result<(u16, f64)> {
    let top = score(max)?;
    if top < target {
        return Ok((max, top));
    }
    let (mut lo, mut hi) = (min, max);
    let mut best = (hi, top);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let s = score(mid)?;
        if s >= target {
            hi = mid;
            best = (mid, s);
        } else {
            lo = mid + 1;
        }
    }
    Ok(best)
}

/// Largest parameter whose encoded length fits `limit`; falls back to `min` when even that is too big.
fn bisect_size(min: u16, max: u16, limit: u64, mut len: impl FnMut(u16) -> Result<u64>) -> Result<u16> {
    if len(max)? <= limit {
        return Ok(max);
    }
    let (mut lo, mut hi, mut best) = (min, max - 1, min);
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        if len(mid)? <= limit {
            best = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    Ok(best)
}

/// A perceptual goal for the JPEG quality search.
#[derive(Clone, Copy)]
enum JpegGoal {
    Ssim(f64),
    Ssimulacra2(f64),
}

fn jpeg_goal(cli: &Cli) -> Option<JpegGoal> {
    cli.target_ssim.map(JpegGoal::Ssim).or(cli.target_ssimulacra2.map(JpegGoal::Ssimulacra2))
}

/// Search the JPEG quality for `goal`; returns the result and the metric's name for the report.
fn find_jpeg_quality(
    reference: &Image,
    goal: JpegGoal,
    make: impl FnMut(u8) -> jpeg::encode::CoefImage,
) -> Result<(jpeg::target::Found, &'static str)> {
    match goal {
        JpegGoal::Ssim(t) => Ok((jpeg::target::find_quality(reference, t, 100, make), "ssim")),
        JpegGoal::Ssimulacra2(t) => {
            if reference.width < rc_core::ssimulacra2::MIN_SIDE || reference.height < rc_core::ssimulacra2::MIN_SIDE {
                return Err(Error::unsupported("--target-ssimulacra2 needs an image of at least 8x8 pixels"));
            }
            let metric = |a: &Image, b: &Image| rc_core::ssimulacra2::ssimulacra2(a, b).unwrap_or(f64::MIN);
            Ok((jpeg::target::find_quality_with(reference, t, 100, make, metric), "ssimulacra2"))
        }
    }
}

/// Encode pixels as JPEG, honoring `--target-ssim` / `--target-ssimulacra2` when given.
fn encode_jpeg_pixels(img: &Image, cli: &Cli, quality: u8, arithmetic: bool) -> Result<Encoded> {
    let mut encoded = match jpeg_goal(cli) {
        None => {
            if img.width > 65535 || img.height > 65535 {
                return Err(Error::unsupported("JPEG dimensions are limited to 65535 pixels"));
            }
            let flat = img.flatten(cli.background);
            let ci = jpeg::encode::build_coefs(&flat, &jpeg_options(cli, quality));
            Encoded::from(write_jpeg_bytes(&ci, arithmetic))
        }
        Some(goal) => {
            let reference = img.flatten(cli.background);
            let (found, metric) =
                find_jpeg_quality(&reference, goal, |q| jpeg::encode::build_coefs(&reference, &jpeg_options(cli, q)))?;
            let note = format!("q{}, {metric} {:.4}", found.quality, found.score);
            Encoded { bytes: write_jpeg_bytes(&found.coefs, arithmetic), note: Some(note), forced: false }
        }
    };
    if arithmetic {
        add_note(&mut encoded, "arithmetic coding");
    }
    Ok(encoded)
}

/// Apply the metadata policy to a freshly decoded image.
fn apply_metadata_policy(meta: &mut Metadata, cli: &Cli) {
    meta.drop_invalid_icc();
    if !cli.keep_metadata {
        meta.drop_descriptive();
    }
    if cli.strip_icc {
        meta.icc = None;
        meta.png_color.clear();
    }
}

/// Bake an EXIF orientation into the pixels, keeping any carried EXIF block consistent with the result.
fn upright(img: Image, orientation: u8) -> Image {
    if orientation == 1 {
        return img;
    }
    let mut img = img.oriented(orientation);
    let fix = exif::Fix { reset_orientation: true, dims: Some((img.width, img.height)), drop_thumbnail: true };
    if let Some(e) = img.meta.exif.as_mut() {
        exif::tidy(e, fix);
    }
    img
}

fn decode(data: &[u8], fmt: Format) -> Result<Image> {
    match fmt {
        Format::Png => png::decode::decode(data),
        Format::Gif => gif::decode(data),
        Format::Webp => webp::decode(data),
        Format::Avif => avif::decode(data),
        // The orientation is baked into the pixels, so the tag must not rotate them a second time.
        Format::Jpeg => Ok(upright(jpeg::decode::decode(data)?, jpeg::decode::exif_orientation(data))),
        Format::Jxl => Ok(match rc_jxl::decode(data)? {
            rc_jxl::Decoded::Still(img) => img,
            rc_jxl::Decoded::Animation(mut anim) => anim.frames.swap_remove(0).image,
        }),
    }
}

fn jpeg_options(cli: &Cli, quality: u8) -> jpeg::encode::EncodeOptions {
    jpeg::encode::EncodeOptions {
        quality,
        subsampling: match cli.subsampling {
            SubsamplingArg::Auto => jpeg::encode::Subsampling::Auto,
            SubsamplingArg::S444 => jpeg::encode::Subsampling::S444,
            SubsamplingArg::S422 => jpeg::encode::Subsampling::S422,
            SubsamplingArg::S420 => jpeg::encode::Subsampling::S420,
        },
        background: cli.background,
        trellis: !cli.no_trellis,
    }
}

/// JPEG -> JPEG. Works on DCT coefficients whenever pixels do not need to change: sources at or
/// below the target quality are transcoded losslessly (just better entropy coding), higher-quality
/// sources are re-quantized in the DCT domain. Falls back to a pixel round trip when chroma
/// subsampling or orientation must change.
fn jpeg_to_jpeg(data: &[u8], cli: &Cli) -> Result<Encoded> {
    let parsed = jpeg::decode::parse(data)?;
    let info = parsed.info();
    let orientation = jpeg::decode::exif_orientation(data);
    let three = info.sampling.len() == 3;
    let is444 = three && info.sampling.iter().all(|&s| s == (1, 1));
    let is422 = three && info.sampling[0] == (2, 1) && info.sampling[1..].iter().all(|&s| s == (1, 1));
    let is420 = three && info.sampling[0] == (2, 2) && info.sampling[1..].iter().all(|&s| s == (1, 1));
    let effective_q = cli.quality.min(info.source_quality);
    let arithmetic = use_arithmetic(cli, info.arithmetic);
    // Dimensions as they will look once the orientation is applied.
    let (ow, oh) = if orientation >= 5 { (info.height, info.width) } else { (info.width, info.height) };
    let resizing = cli.resize.is_some_and(|s| resize::target_size(s, ow as u32, oh as u32) != (ow as u32, oh as u32));
    let resample = three
        && match cli.subsampling {
            // With a quality search the final quality is unknown up front: keep the source layout.
            SubsamplingArg::Auto => is444 && effective_q < 90 && cli.target_ssim.is_none(),
            SubsamplingArg::S420 => !is420,
            SubsamplingArg::S422 => !is422,
            SubsamplingArg::S444 => !is444,
        };
    // A lossless JPEG stays lossless: the same samples, recoded with the cheapest predictor and optimized tables.
    // Changing the pixels (resizing, an orientation to bake in) or asking for `--lossy` leaves that route.
    if info.lossless && !cli.lossy && !resizing && orientation == 1 {
        let recoded = parsed.lossless_frame().and_then(|mut frame| {
            apply_metadata_policy(&mut frame.meta, cli);
            frame.write(&jpeg::lossless::LosslessOptions { arithmetic, ..Default::default() })
        });
        return Ok(match recoded {
            Ok(r) => Encoded {
                bytes: r.bytes,
                note: Some(format!(
                    "lossless JPEG, predictor {}{}",
                    r.predictor,
                    if arithmetic { ", arithmetic coding" } else { "" }
                )),
                // Asking for the other entropy coding is a change the original bytes cannot satisfy.
                forced: arithmetic != info.arithmetic,
            },
            // A structure that cannot be recoded here (arithmetic coding, mixed predictors) is kept as it is.
            Err(_) => Encoded {
                bytes: data.to_vec(),
                note: Some("lossless JPEG left unchanged (use --lossy to re-encode)".into()),
                forced: false,
            },
        });
    }
    // A hierarchical JPEG is a sequence of frames that only a decoder can flatten. Re-encoding it would add a
    // generation of loss (or, for an exact one, throw exactness away), so like lossy WebP it is left alone unless a
    // re-encode is asked for.
    if info.hierarchical && !cli.lossy && !resizing && orientation == 1 {
        return Ok(Encoded {
            bytes: data.to_vec(),
            note: Some("hierarchical JPEG left unchanged (use --lossy to re-encode)".into()),
            forced: false,
        });
    }
    // 12-bit files have no DCT-domain path: they are decoded to 16-bit pixels and written as 8-bit JPEG.
    if orientation == 1
        && !resample
        && !info.coded_rgb
        && !resizing
        && info.precision == 8
        && !info.lossless
        && !info.hierarchical
    {
        let mut ci = parsed.into_coefs()?;
        apply_metadata_policy(&mut ci.meta, cli);
        if let Some(goal) = jpeg_goal(cli) {
            let reference = jpeg::decode::reconstruct(&ci)?;
            let (found, metric) = find_jpeg_quality(&reference, goal, |q| {
                let mut c = ci.clone();
                c.requantize(q, !cli.no_trellis);
                c
            })?;
            let note = format!("q{}, {metric} {:.4}", found.quality, found.score);
            let mut encoded =
                Encoded { bytes: write_jpeg_bytes(&found.coefs, arithmetic), note: Some(note), forced: false };
            if arithmetic {
                add_note(&mut encoded, "arithmetic coding");
            }
            encoded.forced = arithmetic != info.arithmetic;
            return Ok(encoded);
        }
        let before = ci.qtables;
        ci.requantize(cli.quality, !cli.no_trellis);
        let mut encoded: Encoded = write_jpeg_bytes(&ci, arithmetic).into();
        if info.cmyk {
            add_note(&mut encoded, if ci.qtables == before { "CMYK, lossless" } else { "CMYK, requantized" });
        }
        if arithmetic {
            add_note(&mut encoded, "arithmetic coding");
        }
        // Asking for the other entropy coding is a change the original bytes cannot satisfy, even if the result
        // is larger (Huffman for a source that was arithmetic-coded, say, to make it open everywhere).
        encoded.forced = arithmetic != info.arithmetic;
        return Ok(encoded);
    }
    let img = upright(parsed.into_image()?, orientation);
    let mut img = img;
    apply_metadata_policy(&mut img.meta, cli);
    let (img, resized) = resize_image(img, cli);
    let mut encoded = encode_jpeg_pixels(&img, cli, effective_q, arithmetic)?;
    if info.lossless {
        add_note(&mut encoded, "lossless JPEG re-encoded as lossy");
    } else if info.hierarchical {
        add_note(&mut encoded, "hierarchical JPEG re-encoded as an ordinary JPEG");
    } else if info.precision == 12 {
        add_note(&mut encoded, "12-bit reduced to 8-bit");
    }
    encoded.forced |= arithmetic != info.arithmetic;
    Ok(encoded.resized(resized))
}

/// JPEG -> JPEG XL without decoding to pixels: the same coefficients, so nothing is lost and the file gets smaller.
fn jpeg_to_jxl(data: &[u8], cli: &Cli) -> Result<Encoded> {
    if target(cli).is_some() {
        return Err(Error::unsupported("JPEG XL output has no quality target"));
    }
    let (bytes, note) = if cli.keep_metadata {
        if cli.strip_icc {
            return Err(Error::unsupported("--strip-icc cannot keep the original JPEG recoverable"));
        }
        (rc_jxl::encode_jpeg_reversible(data)?, "original JPEG recoverable")
    } else {
        let mut coefs = jpeg::decode::parse(data)?.into_coefs()?;
        apply_metadata_policy(&mut coefs.meta, cli);
        (rc_jxl::encode_jpeg(&coefs, jpeg::decode::exif_orientation(data))?, "JPEG coefficients carried over")
    };
    Ok(Encoded { bytes, note: Some(note.into()), forced: false })
}

fn png_opts(cli: &Cli) -> png::encode::EncodeOptions {
    png::encode::EncodeOptions { level: cli.effort(7) as u32, clean_alpha: !cli.keep_hidden_pixels }
}

fn avif_opts(cli: &Cli, quality: u8, depth: u8) -> avif::encode::EncodeOptions {
    let full_chroma = match cli.subsampling {
        SubsamplingArg::Auto => quality >= 90,
        SubsamplingArg::S444 => true,
        SubsamplingArg::S422 | SubsamplingArg::S420 => false,
    };
    let bit_depth = match cli.bit_depth {
        BitDepthArg::Auto if depth == 16 => 10,
        BitDepthArg::Auto | BitDepthArg::B8 => 8,
        BitDepthArg::B10 => 10,
    };
    avif::encode::EncodeOptions { quality, full_chroma, effort: cli.effort(7), bit_depth }
}

fn encode(img: &Image, fmt: Format, cli: &Cli) -> Result<Encoded> {
    match fmt {
        Format::Png => {
            let opts = png_opts(cli);
            if cli.lossy {
                if let Some(t) = target(cli) {
                    let max_colors = cli.colors.clamp(2, 256);
                    if let Target::Size(limit) = t {
                        let colors = bisect_size(2, max_colors, limit, |c| {
                            let q = png::quant::quantize(img, c as usize, cli.dither);
                            Ok(png::encode::encode(&q, &opts).len() as u64)
                        })?;
                        let q = png::quant::quantize(img, colors as usize, cli.dither);
                        let mut encoded: Encoded = png::encode::encode(&q, &opts).into();
                        encoded.note = Some(format!("{colors} colors, size target"));
                        return Ok(encoded);
                    }
                    let reference = rgba8(img);
                    let tv = target_value(t);
                    let (colors, s) = bisect_score(2, max_colors, tv, |c| {
                        let q = png::quant::quantize(img, c as usize, cli.dither);
                        score(&reference, &rgba8(&q), t)
                    })?;
                    let q = png::quant::quantize(img, colors as usize, cli.dither);
                    let mut encoded: Encoded = png::encode::encode(&q, &opts).into();
                    encoded.note = Some(format!("{colors} colors, {} {:.4}", metric_name(t), s));
                    return Ok(encoded);
                }
                let quantized = png::quant::quantize(img, cli.colors as usize, cli.dither);
                return Ok(png::encode::encode(&quantized, &opts).into());
            }
            Ok(png::encode::encode(img, &opts).into())
        }
        Format::Jpeg => {
            if target(cli).is_some_and(|t| !matches!(t, Target::Ssim(_) | Target::Ssimulacra2(_))) {
                return Err(Error::unsupported(
                    "--target-psnr/--target-ms-ssim/--target-size need lossy WebP, AVIF or --lossy PNG",
                ));
            }
            encode_jpeg_pixels(img, cli, cli.quality, use_arithmetic(cli, false))
        }
        Format::Webp => {
            if cli.lossy {
                let level = cli.effort(7) as u32;
                let clean = !cli.keep_hidden_pixels;
                if let Some(t) = target(cli) {
                    if let Target::Size(limit) = t {
                        let q = bisect_size(1, 100, limit, |q| {
                            Ok(webp::encode_lossy(img, q as u8, level, clean)?.len() as u64)
                        })?;
                        let bytes = webp::encode_lossy(img, q as u8, level, clean)?;
                        let mut encoded: Encoded = bytes.into();
                        encoded.note = Some(format!("q{q}, size target"));
                        return Ok(encoded);
                    }
                    let reference = rgba8(img);
                    let tv = target_value(t);
                    let (q, s) = bisect_score(1, 100, tv, |q| {
                        let bytes = webp::encode_lossy(img, q as u8, level, clean)?;
                        score(&reference, &rgba8(&webp::decode(&bytes)?), t)
                    })?;
                    let bytes = webp::encode_lossy(img, q as u8, level, clean)?;
                    let mut encoded: Encoded = bytes.into();
                    encoded.note = Some(format!("q{q}, {} {:.4}", metric_name(t), s));
                    return Ok(encoded);
                }
                let bytes = webp::encode_lossy(img, cli.quality, level, clean)?;
                let mut encoded: Encoded = bytes.into();
                encoded.forced = false;
                if img.depth == 16 {
                    encoded.note = Some("16-bit reduced to 8-bit".into());
                }
                return Ok(encoded);
            }
            if img.width > webp::MAX_DIMENSION || img.height > webp::MAX_DIMENSION {
                return Err(Error::unsupported(format!(
                    "WebP images are limited to {0}x{0} pixels",
                    webp::MAX_DIMENSION
                )));
            }
            let opts = webp::EncodeOptions {
                level: cli.effort(WEBP_LOSSLESS_DEFAULT_LEVEL) as u32,
                clean_alpha: !cli.keep_hidden_pixels,
            };
            let mut encoded: Encoded = webp::encode(img, &opts).into();
            if img.depth == 16 {
                encoded.note = Some("16-bit reduced to 8-bit".into());
            }
            Ok(encoded)
        }
        Format::Avif => {
            if let Some(t) = target(cli) {
                if let Target::Size(limit) = t {
                    let q = bisect_size(1, 100, limit, |q| {
                        Ok(avif::encode::encode(img, &avif_opts(cli, q as u8, img.depth))?.len() as u64)
                    })?;
                    let mut encoded: Encoded = avif::encode::encode(img, &avif_opts(cli, q as u8, img.depth))?.into();
                    encoded.note = Some(format!("q{q}, size target"));
                    return Ok(encoded);
                }
                let reference = rgba8(img);
                let tv = target_value(t);
                let (q, s) = bisect_score(1, 100, tv, |q| {
                    let bytes = avif::encode::encode(img, &avif_opts(cli, q as u8, img.depth))?;
                    score(&reference, &rgba8(&avif::decode(&bytes)?), t)
                })?;
                let mut encoded: Encoded = avif::encode::encode(img, &avif_opts(cli, q as u8, img.depth))?.into();
                encoded.note = Some(format!("q{q}, {} {:.4}", metric_name(t), s));
                return Ok(encoded);
            }
            let opts = avif_opts(cli, cli.quality, img.depth);
            let mut encoded: Encoded = avif::encode::encode(img, &opts)?.into();
            if img.depth == 16 && opts.bit_depth == 8 {
                encoded.note = Some("16-bit reduced to 8-bit".into());
            }
            Ok(encoded)
        }
        Format::Jxl => {
            let Some(t) = target(cli) else {
                if cli.lossy {
                    return Ok(rc_jxl::encode_lossy(img, cli.quality)?.into());
                }
                return Ok(rc_jxl::encode_lossless(img)?.into());
            };
            if !cli.lossy {
                return Err(Error::unsupported("a quality target needs --lossy for JPEG XL output"));
            }
            let (q, note) = if let Target::Size(limit) = t {
                let q = bisect_size(1, 100, limit, |q| Ok(rc_jxl::encode_lossy(img, q as u8)?.len() as u64))?;
                (q, format!("q{q}, size target"))
            } else {
                let reference = rgba8(img);
                let (q, s) = bisect_score(1, 100, target_value(t), |q| {
                    let rc_jxl::Decoded::Still(back) = rc_jxl::decode(&rc_jxl::encode_lossy(img, q as u8)?)? else {
                        return Err(Error::invalid("expected a still picture"));
                    };
                    score(&reference, &rgba8(&back), t)
                })?;
                (q, format!("q{q}, {} {:.4}", metric_name(t), s))
            };
            let mut encoded: Encoded = rc_jxl::encode_lossy(img, q as u8)?.into();
            encoded.note = Some(note);
            Ok(encoded)
        }
        Format::Gif => {
            let frame = AnimFrame { image: img.clone(), duration_ms: rc_core::animation::DEFAULT_DELAY_MS };
            let still = Animation { width: img.width, height: img.height, frames: vec![frame], loop_forever: false };
            let mut encoded: Encoded = gif::encode_animation(&still, &gif_options(cli))?.into();
            if img.depth == 16 {
                encoded.note = Some("16-bit reduced to 8-bit".into());
            }
            Ok(encoded)
        }
    }
}

/// An in-place input as it was when it was read. If the file differs by the time the result is ready, somebody has
/// written to it meanwhile and replacing it would silently throw their edit away.
struct Snapshot {
    len: u64,
    modified: Option<std::time::SystemTime>,
}

impl Snapshot {
    fn of(m: &fs::Metadata) -> Self {
        Snapshot { len: m.len(), modified: m.modified().ok() }
    }

    fn unchanged(&self, path: &Path) -> bool {
        fs::metadata(path).is_ok_and(|m| m.len() == self.len && m.modified().ok() == self.modified)
    }
}

/// Where `--in-place` writes for `input`, and what the file looks like now. A symlink is followed, so the link keeps
/// pointing at the updated file (replacing the link itself would leave its target unoptimized). A file with several
/// hard links is refused: replacing it atomically would split the links, and rewriting it in place is not atomic.
fn in_place_target(input: &Path) -> std::io::Result<(std::path::PathBuf, Snapshot)> {
    let real = fs::canonicalize(input)?;
    let meta = fs::metadata(&real)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.nlink() > 1 {
            return Err(std::io::Error::other(format!(
                "has {} hard links, which --in-place would split; write a copy with -o instead",
                meta.nlink()
            )));
        }
    }
    Ok((real, Snapshot::of(&meta)))
}

fn write_atomic(path: &Path, data: &[u8], guard: Option<&Snapshot>) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let tmp = path.with_file_name(format!(".{name}.{}.tmp", std::process::id()));
    let result = (|| {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(data)?;
        f.sync_all().ok();
        if guard.is_some_and(|g| !g.unchanged(path)) {
            return Err(std::io::Error::other("the file changed while it was being processed; left as it is now"));
        }
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result.map_err(Error::from)
}

/// Write an in-place result: like [`write_output`], but refuses if the file changed since `guard` was taken, and keeps
/// the original's permissions and modification time.
fn write_output_preserving(path: &Path, data: &[u8], guard: Option<&Snapshot>) -> Result<()> {
    let Some(guard) = guard else {
        return write_output(path, data);
    };
    let meta = std::fs::metadata(path).ok();
    write_atomic(path, data, Some(guard))?;
    if let Some(m) = meta {
        let _ = std::fs::set_permissions(path, m.permissions());
        if let (Ok(t), Ok(f)) = (m.modified(), std::fs::File::options().write(true).open(path)) {
            let _ = f.set_modified(t);
        }
    }
    Ok(())
}

/// Write the result to its destination: standard output for `-`, otherwise an atomically replaced file.
fn write_output(path: &Path, data: &[u8]) -> Result<()> {
    if is_stdio(path) {
        let mut out = std::io::stdout().lock();
        out.write_all(data)?;
        out.flush()?;
        return Ok(());
    }
    write_atomic(path, data, None)
}

/// Keep a file as it is because re-encoding it would not help. The default is still to drop descriptive metadata, so
/// EXIF, text chunks and comments are cut out of the original bytes (without touching the image data); that is a
/// real, if small, saving and is reported as one. With `--keep-metadata`, or for a format this cannot cut, the
/// original bytes are copied unchanged.
fn keep_original(
    job: &Job,
    cli: &Cli,
    data: &[u8],
    format: Format,
    note: Option<String>,
    guard: Option<&Snapshot>,
) -> Result<(Status, u64, Option<String>)> {
    let stripped = if cli.keep_metadata { None } else { crate::strip::descriptive_metadata(data, format) };
    if let Some(bytes) = stripped {
        if !cli.dry_run {
            write_output_preserving(&job.output, &bytes, guard)?;
        }
        let note = match note {
            Some(n) => format!("{n}, descriptive metadata removed"),
            None => "descriptive metadata removed".to_string(),
        };
        return Ok((Status::Compressed, bytes.len() as u64, Some(note)));
    }
    if !cli.in_place && !cli.dry_run {
        write_output(&job.output, data)?;
    }
    Ok((Status::NoGain, data.len() as u64, note))
}

fn run(job: &Job, cli: &Cli, data: &[u8], guard: Option<&Snapshot>) -> Result<(Status, u64, Option<String>)> {
    let in_fmt = Format::sniff(data)
        .or_else(|| Format::from_extension(&job.input))
        .ok_or_else(|| Error::unsupported("unrecognized image format (supported: PNG, JPEG, WebP, AVIF, GIF)"))?;
    let out_fmt = target_format(cli, in_fmt);
    if out_fmt == Format::Jpeg && target(cli).is_some_and(|t| !matches!(t, Target::Ssim(_) | Target::Ssimulacra2(_))) {
        return Err(Error::unsupported(
            "--target-psnr/--target-ms-ssim/--target-size need lossy WebP, AVIF or --lossy PNG",
        ));
    }
    if cli.in_place && out_fmt != in_fmt {
        return Err(Error::unsupported("--in-place cannot be combined with a format change"));
    }
    if !cli.in_place && !cli.force && !cli.dry_run && !is_stdio(&job.output) && job.output.exists() {
        return Err(Error::unsupported(format!("{} already exists (use --force)", job.output.display())));
    }
    // Recompressing an animation as a still would drop every frame but the first. Lossy WebP and
    // lossy AVIF are left as they are unless --lossy explicitly asks for a re-encode (otherwise a
    // re-encode would only add generation loss).
    let untouchable = match (in_fmt, out_fmt) {
        (Format::Png, Format::Png) if png::is_animated(data) => Some("animated PNG left unchanged"),
        (Format::Webp, Format::Webp) => webp::unsupported_reason(data)
            .filter(|r| !(cli.lossy && matches!(*r, "lossy WebP" | "animated WebP")))
            .map(|r| {
                if r == "lossy WebP" {
                    "lossy WebP left unchanged"
                } else {
                    "animated WebP left unchanged (use --lossy to re-encode)"
                }
            }),
        // Re-encoding a lossy AVIF would only add generation loss, so it needs an explicit --lossy.
        (Format::Avif, Format::Avif) if !cli.lossy && cli.resize.is_none() => {
            Some("AVIF left unchanged (use --lossy to re-encode)")
        }
        _ => None,
    };
    if let Some(note) = untouchable {
        return keep_original(job, cli, data, in_fmt, Some(note.into()), guard);
    }
    let animation = if matches!(out_fmt, Format::Avif | Format::Gif | Format::Webp | Format::Png | Format::Jxl) {
        decode_animation(data, in_fmt)?
    } else {
        None
    };
    let encoded = if let Some(anim) = animation {
        match animation_to(anim, in_fmt, out_fmt, cli)? {
            Some(encoded) => encoded,
            None => {
                // A GIF whose frames do not fit one palette would need a lossy re-quantization.
                let note = "GIF left unchanged (use --lossy to re-quantize)";
                return keep_original(job, cli, data, in_fmt, Some(note.into()), guard);
            }
        }
    } else if in_fmt == Format::Jpeg && out_fmt == Format::Jpeg {
        jpeg_to_jpeg(data, cli)?
    } else if in_fmt == Format::Jpeg && out_fmt == Format::Jxl && cli.resize.is_none() && !cli.lossy {
        jpeg_to_jxl(data, cli)?
    } else {
        let mut img = decode(data, in_fmt)?;
        apply_metadata_policy(&mut img.meta, cli);
        let (img, resized) = resize_image(img, cli);
        encode(&img, out_fmt, cli)?.resized(resized)
    };
    let note = encoded.note;
    let forced = encoded.forced;
    let encoded = encoded.bytes;
    let same_format = in_fmt == out_fmt;
    if same_format && !forced && encoded.len() >= data.len() {
        // Never make the file bigger. Keep the original bytes (copy them when writing elsewhere).
        return keep_original(job, cli, data, in_fmt, note, guard);
    }
    if !cli.dry_run {
        write_output_preserving(&job.output, &encoded, guard)?;
    }
    // Only a format change or a resize gets here with a bigger result (see the never-grow check above).
    let status = if encoded.len() > data.len() { Status::Larger } else { Status::Compressed };
    Ok((status, encoded.len() as u64, note))
}

/// The frames of an animated input, `None` for a still (or a format without animation here).
fn decode_animation(data: &[u8], fmt: Format) -> Result<Option<Animation>> {
    let anim = match fmt {
        Format::Gif => Some(gif::decode_animation(data)?),
        Format::Webp if webp::unsupported_reason(data) == Some("animated WebP") => Some(webp::decode_animation(data)?),
        Format::Png if png::is_animated(data) => Some(png::apng::decode_animation(data)?),
        Format::Avif => Some(avif::decode_animation(data)?),
        Format::Jxl => match rc_jxl::decode(data)? {
            rc_jxl::Decoded::Animation(anim) => Some(anim),
            rc_jxl::Decoded::Still(_) => None,
        },
        _ => None,
    };
    Ok(anim.filter(|a| a.frames.len() > 1))
}

/// Default effort for lossless WebP. Level 5 is as small as 7 for about half the time on the images measured, and 6 is
/// larger than both; see tools/bench_webp.py --lossless.
const WEBP_LOSSLESS_DEFAULT_LEVEL: u8 = 5;

fn gif_options(cli: &Cli) -> gif::EncodeOptions {
    gif::EncodeOptions {
        colors: cli.colors as usize,
        dither: cli.dither,
        lossy: cli.gif_lossy.unwrap_or(if cli.lossy { 80 } else { 0 }),
    }
}

/// Encode an animation as an animated AVIF, WebP or GIF, resizing every frame when asked. `None` means the
/// original GIF should be kept: its frames do not fit one palette and re-quantizing them is lossy.
fn animation_to(mut anim: Animation, in_fmt: Format, out_fmt: Format, cli: &Cli) -> Result<Option<Encoded>> {
    // Frames carry their source's metadata, which some encoders write out.
    for f in &mut anim.frames {
        apply_metadata_policy(&mut f.image.meta, cli);
    }
    let mut resized = None;
    if cli.resize.is_some() {
        for f in &mut anim.frames {
            let (img, r) =
                resize_image(std::mem::replace(&mut f.image, Image::new(1, 1, ColorType::Gray, 8, vec![0])?), cli);
            f.image = img;
            resized = r;
        }
        anim.width = anim.frames[0].image.width;
        anim.height = anim.frames[0].image.height;
    }
    let n = anim.frames.len();
    let mut encoded: Encoded = match out_fmt {
        Format::Avif => {
            let full_chroma = match cli.subsampling {
                SubsamplingArg::Auto => cli.quality >= 90,
                SubsamplingArg::S444 => true,
                SubsamplingArg::S422 | SubsamplingArg::S420 => false,
            };
            let bit_depth = if cli.bit_depth == BitDepthArg::B10 { 10 } else { 8 };
            let opts =
                avif::encode::EncodeOptions { quality: cli.quality, full_chroma, effort: cli.effort(7), bit_depth };
            let mut e: Encoded = avif::encode::encode_animation(&anim, &opts)?.into();
            e.forced = true;
            e
        }
        Format::Webp => {
            let opts = webp::AnimOptions {
                level: cli.effort(if cli.lossy { 7 } else { WEBP_LOSSLESS_DEFAULT_LEVEL }) as u32,
                clean_alpha: !cli.keep_hidden_pixels,
                lossy_quality: cli.lossy.then_some(cli.quality),
            };
            webp::encode_animation(&anim, &opts)?.into()
        }
        Format::Png => {
            if cli.lossy {
                for f in &mut anim.frames {
                    f.image = png::quant::quantize(&f.image, cli.colors as usize, 0.0);
                }
            }
            let opts = png::encode::EncodeOptions { level: cli.effort(7) as u32, clean_alpha: !cli.keep_hidden_pixels };
            png::apng::encode_animation(&anim, &opts)?.into()
        }
        Format::Gif => {
            let opts = gif_options(cli);
            if in_fmt == Format::Gif && !cli.lossy && resized.is_none() && !gif::palette_is_exact(&anim, opts.colors) {
                return Ok(None);
            }
            gif::encode_animation(&anim, &opts)?.into()
        }
        Format::Jxl => {
            if target(cli).is_some() {
                return Err(Error::unsupported("JPEG XL animations have no quality target"));
            }
            let mut e: Encoded = if cli.lossy {
                rc_jxl::encode_lossy_animation(&anim, cli.quality)?.into()
            } else {
                rc_jxl::encode_animation(&anim)?.into()
            };
            e.forced = true;
            e
        }
        Format::Jpeg => {
            return Err(Error::unsupported("animations can be written as AVIF, WebP, GIF, PNG or JPEG XL"));
        }
    };
    encoded.note = Some(format!("{n} frames"));
    Ok(Some(encoded.resized(resized)))
}

pub fn process(job: &Job, cli: &Cli, budget: &crate::budget::Budget) -> Report {
    let mut report = Report {
        input: job.input.clone(),
        output: job.output.clone(),
        in_size: 0,
        out_size: 0,
        status: Status::NoGain,
        note: None,
    };
    // `--in-place` works on the file a symlink points to, and remembers what it looked like before reading it.
    let mut work = job.clone();
    let mut guard = None;
    if cli.in_place && !is_stdio(&job.input) {
        match in_place_target(&job.input) {
            Ok((real, snapshot)) => {
                work.output = real;
                guard = Some(snapshot);
            }
            Err(e) => {
                report.status = Status::Failed(e.to_string());
                return report;
            }
        }
    }
    let read = if is_stdio(&job.input) {
        let mut buf = Vec::new();
        std::io::stdin().lock().read_to_end(&mut buf).map(|_| buf)
    } else {
        fs::read(&job.input)
    };
    let data = match read {
        Ok(d) => d,
        Err(e) => {
            report.status = Status::Failed(e.to_string());
            return report;
        }
    };
    report.in_size = data.len() as u64;
    // Wait here, before decoding, while other images hold too much memory.
    let _reserved = budget.acquire(crate::budget::estimate_bytes(&data));
    match run(&work, cli, &data, guard.as_ref()) {
        Ok((status, out_size, note)) => {
            report.note = note;
            report.status = status;
            report.out_size = out_size;
        }
        Err(e) => report.status = Status::Failed(e.to_string()),
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_in_place_write_is_refused_when_the_file_changed_since_it_was_read() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("a.png");
        fs::write(&path, b"the contents rc read").unwrap();
        let snapshot = Snapshot::of(&fs::metadata(&path).unwrap());

        // The user saves new content while the image is being compressed.
        fs::write(&path, b"newer, longer contents saved meanwhile").unwrap();
        let err = write_output_preserving(&path, b"rc result", Some(&snapshot)).unwrap_err();
        assert!(err.to_string().contains("changed while it was being processed"), "{err}");
        assert_eq!(fs::read(&path).unwrap(), b"newer, longer contents saved meanwhile");
        let leftovers: Vec<_> = fs::read_dir(d.path()).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(leftovers.len(), 1, "no temporary file may stay behind: {leftovers:?}");

        // An untouched file is replaced as before.
        let snapshot = Snapshot::of(&fs::metadata(&path).unwrap());
        write_output_preserving(&path, b"rc result", Some(&snapshot)).unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"rc result");
    }
}
