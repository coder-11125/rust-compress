//! Lossy encoding: pixels to the XYB colour space, variable-size DCTs, and quantization that is finest where
//! the eye is.

use crate::analysis::analyse;
use crate::decode::profile::Output;
use crate::varblocks::{self, Alpha};
use crate::{Filter, Header, codestream_start, with_metadata};
use rc_core::animation::Animation;
use rc_core::error::{Error, Result};
use rc_core::image::Image;

/// Linear RGB to the mixed cone responses of XYB, and the bias added before the cube root.
const OPSIN: [[f32; 3]; 3] = [[0.30, 0.622, 0.078], [0.23, 0.692, 0.078], [0.243_422_69, 0.204_767_44, 0.551_809_87]];
const BIAS: f32 = 0.003_793_073_3;

/// X, Y and B planes of the picture, `w` by `h`.
fn xyb(img: &Image) -> Result<[Vec<f32>; 3]> {
    let channels = img.color.channels();
    let bps = img.bytes_per_sample();
    let max = (1u32 << img.depth) - 1;
    // Either sRGB, or a profile made of a matrix and curves.
    let profile = match &img.meta.icc {
        Some(icc) => Some(
            Output::profile(icc, img.color.is_gray())
                .ok_or_else(|| Error::unsupported("JPEG XL: lossy encoding cannot convert this colour profile"))?,
        ),
        None => None,
    };
    let source = profile.unwrap_or_else(Output::srgb);
    let matrix = source.to_srgb().ok_or_else(|| Error::unsupported("JPEG XL: unusable colour profile"))?;
    let linear: [Vec<f32>; 3] =
        std::array::from_fn(|c| (0..=max).map(|v| source.light(c, v as f32 / max as f32)).collect());
    let root = BIAS.cbrt();
    let pixels = img.width as usize * img.height as usize;
    let mut planes = [vec![0.0; pixels], vec![0.0; pixels], vec![0.0; pixels]];
    let dot = |row: [f32; 3], v: [f32; 3]| row[0] * v[0] + row[1] * v[1] + row[2] * v[2];
    for (i, px) in img.data.chunks_exact(channels * bps).enumerate() {
        let sample = |c: usize| {
            let at = if channels < 3 { 0 } else { c };
            linear[c][px[at * bps..(at + 1) * bps].iter().fold(0, |v, &b| (v << 8) | usize::from(b))]
        };
        let device = [sample(0), sample(1), sample(2)];
        let rgb = matrix.map(|row| dot(row, device));
        let [l, m, s] = OPSIN.map(|row| (dot(row, rgb) + BIAS).max(0.0).cbrt() - root);
        planes[0][i] = (l - m) / 2.0;
        planes[1][i] = (l + m) / 2.0;
        planes[2][i] = s;
    }
    Ok(planes)
}

/// The last channel, if there is transparency that hides anything.
fn alpha(img: &Image) -> Option<Alpha> {
    if !img.color.has_alpha() {
        return None;
    }
    let bps = img.bytes_per_sample();
    let plane: Vec<i32> = img
        .data
        .chunks_exact(img.color.channels() * bps)
        .map(|px| px[px.len() - bps..].iter().fold(0, |v, &b| (v << 8) | i32::from(b)))
        .collect();
    let opaque = (1 << img.depth) - 1;
    plane.iter().any(|&a| a != opaque).then_some(Alpha {
        plane,
        width: img.width as usize,
        height: img.height as usize,
    })
}

fn check(img: &Image) -> Result<()> {
    let (w, h) = (img.width as usize, img.height as usize);
    if w == 0 || h == 0 || w > 65535 || h > 65535 || w as u64 * h as u64 > rc_core::image::max_pixels() {
        return Err(Error::unsupported("JPEG XL: image size"));
    }
    if img.data.len() != img.expected_len() {
        return Err(Error::invalid("pixel buffer size does not match dimensions"));
    }
    let tagged_srgb = img.meta.png_color.iter().any(|(t, _)| t == b"sRGB");
    if img.meta.icc.is_none() && !tagged_srgb && !img.meta.png_color.is_empty() {
        return Err(Error::unsupported("JPEG XL: gamma and chromaticity chunks are not supported"));
    }
    Ok(())
}

/// The visual distance libjxl associates with a quality from 1 to 100.
fn distance(quality: u8) -> f32 {
    let q = f32::from(quality.clamp(1, 100));
    if q >= 30.0 { 0.1 + (100.0 - q) * 0.09 } else { 6.4 + 2.5f32.powf((30.0 - q) / 5.0) / 6.25 }
}

fn header(img: &Image, alpha: bool, animation: Option<bool>) -> Header<'_> {
    Header { alpha, animation, xyb: true, ..Header::of(img) }
}

/// One round of the edge-preserving filter, at medium strength: measured against libjxl at equal SSIMULACRA 2 it makes
/// files 0.6% smaller on photographs, where more rounds or Gaborish (even with its blur pre-compensated) made them larger.
const FILTER: Filter = Filter { gaborish: false, epf: 1 };

fn frame(img: &Image, quality: u8, alpha: Option<&Alpha>, animation: Option<(u32, bool)>) -> Result<Vec<u8>> {
    let analysis = analyse(&xyb(img)?, img.width as usize, img.height as usize, distance(quality))?;
    varblocks::frame(&analysis, alpha, animation, FILTER)
}

/// Encode `img` lossily, with transparency kept exactly. `quality` runs from 1 to 100 as for the other formats.
pub fn encode_lossy(img: &Image, quality: u8) -> Result<Vec<u8>> {
    check(img)?;
    let alpha = alpha(img);
    let mut out = codestream_start(&header(img, alpha.is_some(), None))?;
    out.extend(frame(img, quality, alpha.as_ref(), None)?);
    with_metadata(out, &img.meta)
}

/// Encode an animation lossily: every frame is the whole canvas, replacing the one before.
pub fn encode_lossy_animation(anim: &Animation, quality: u8) -> Result<Vec<u8>> {
    let first = &anim.frames.first().ok_or_else(|| Error::invalid("animation without frames"))?.image;
    let same =
        |i: &Image| (i.width, i.height, i.color, i.depth) == (first.width, first.height, first.color, first.depth);
    if anim.frames.iter().any(|f| !same(&f.image) || f.image.meta.icc != first.meta.icc) {
        return Err(Error::unsupported("JPEG XL: animation frames of differing format"));
    }
    check(first)?;
    // One transparent frame means they all carry alpha.
    let any_alpha = anim.frames.iter().any(|f| alpha(&f.image).is_some());
    let mut out = codestream_start(&header(first, any_alpha, Some(anim.loop_forever)))?;
    let opaque = Alpha {
        plane: vec![(1 << first.depth) - 1; if any_alpha { first.width as usize * first.height as usize } else { 0 }],
        width: first.width as usize,
        height: first.height as usize,
    };
    for (i, f) in anim.frames.iter().enumerate() {
        check(&f.image)?;
        let own = alpha(&f.image);
        let alpha = any_alpha.then(|| own.as_ref().unwrap_or(&opaque));
        // A duration of zero would make the frame invisible.
        let timing = (f.duration_ms.max(1), i + 1 == anim.frames.len());
        out.extend(frame(&f.image, quality, alpha, Some(timing))?);
    }
    with_metadata(out, &first.meta)
}
