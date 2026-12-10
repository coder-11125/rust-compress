//! Reading JPEG XL: lossless (Modular) and lossy (VarDCT) frames, stills and animations. Features not handled yet are
//! reported as unsupported.

mod cmyk;
mod colour;
mod entropy;
mod features;
mod filters;
mod frame;
mod header;
mod modular;
mod noise;
pub(crate) mod profile;
pub(crate) mod quant;
mod splines;
#[allow(clippy::excessive_precision, clippy::unreadable_literal, clippy::approx_constant)]
#[rustfmt::skip]
mod tables;
pub(crate) mod transform;
pub(crate) mod vardct;

use crate::brotli;
use entropy::{Bits, corrupt};
use features::{Frame, Reference, References};
use header::{FrameHeader, ImageHeader};
use rc_core::animation::{AnimFrame, Animation, MAX_ANIMATION_FRAMES, MAX_ANIMATION_PIXELS};
use rc_core::error::{Error, Result};
use rc_core::exif;
use rc_core::image::{ColorType, Image};

/// What a file holds: one picture, or an animation.
pub enum Decoded {
    Still(Image),
    Animation(Animation),
}

struct Contents {
    stream: Vec<u8>,
    exif: Option<Vec<u8>>,
    xmp: Option<Vec<u8>>,
}

/// The most a compressed metadata box may expand to.
const MAX_METADATA: usize = 1 << 26;

/// Remember the contents of an EXIF or XMP box.
fn keep_metadata(kind: &[u8], body: Vec<u8>, exif: &mut Option<Vec<u8>>, xmp: &mut Option<Vec<u8>>) {
    match kind {
        // A 4-byte offset precedes the TIFF header.
        b"Exif" => *exif = body.get(4..).map(<[u8]>::to_vec),
        b"xml " => *xmp = Some(body),
        _ => {}
    }
}

/// The codestream of `data`, which is either one already or a container holding one (possibly in parts).
fn codestream(data: &[u8]) -> Result<Contents> {
    if data.starts_with(&[0xff, 0x0a]) {
        return Ok(Contents { stream: data.to_vec(), exif: None, xmp: None });
    }
    if !data.starts_with(b"\0\0\0\x0cJXL \r\n\x87\n") {
        return Err(Error::invalid("not a JPEG XL file"));
    }
    let (mut stream, mut exif, mut xmp) = (Vec::new(), None, None);
    let mut at = 12;
    while at + 8 <= data.len() {
        let mut size = u64::from(u32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]));
        let kind = &data[at + 4..at + 8];
        let mut header = 8;
        if size == 1 {
            let long = data.get(at + 8..at + 16).ok_or_else(corrupt)?;
            size = long.iter().fold(0, |v, &b| (v << 8) | u64::from(b));
            header = 16;
        }
        let end = if size == 0 { data.len() } else { (at as u64).saturating_add(size).min(data.len() as u64) as usize };
        let body = data.get(at + header..end).ok_or_else(corrupt)?;
        match kind {
            b"jxlc" => stream.extend_from_slice(body),
            b"jxlp" => stream.extend_from_slice(body.get(4..).ok_or_else(corrupt)?),
            b"brob" => {
                // The real type, then the box's contents compressed with Brotli. Metadata that cannot be read is dropped.
                if let Some((real, packed)) = body.split_first_chunk::<4>()
                    && let Ok(inner) = brotli::decompress(packed, MAX_METADATA)
                {
                    keep_metadata(real, inner, &mut exif, &mut xmp);
                }
            }
            _ => keep_metadata(kind, body.to_vec(), &mut exif, &mut xmp),
        }
        at = end;
    }
    if stream.is_empty() {
        return Err(corrupt());
    }
    Ok(Contents { stream, exif, xmp })
}

/// Dimensions as displayed, without decoding the picture.
pub fn dimensions(data: &[u8]) -> Result<(u32, u32)> {
    let Contents { stream, .. } = codestream(data)?;
    let h = ImageHeader::read(&mut Bits::new(&stream))?;
    let (w, ht) = (h.width as u32, h.height as u32);
    Ok(if h.orientation >= 5 { (ht, w) } else { (w, ht) })
}

/// The picture on the canvas as an `Image`.
fn to_image(canvas: &Frame, header: &ImageHeader) -> Result<Image> {
    let alpha = header.extra.iter().position(|e| e.alpha);
    let kind = match (header.gray, alpha.is_some()) {
        (true, false) => ColorType::Gray,
        (true, true) => ColorType::GrayAlpha,
        (false, false) => ColorType::Rgb,
        (false, true) => ColorType::Rgba,
    };
    // Outputs hold 8 or 16 bits; deeper and floating-point samples are rounded into 16.
    let narrow = |d: header::Depth| d.exponent == 0 && d.bits <= 8;
    let depth = if narrow(header.depth) && alpha.is_none_or(|a| narrow(header.extra[a].depth)) { 8 } else { 16 };
    let max = ((1u32 << depth) - 1) as f32;
    let area = header.width * header.height;
    let mut data = Vec::with_capacity(area * kind.channels() * usize::from(depth / 8));
    let mut push = |v: f32| {
        let v = (v.clamp(0.0, 1.0) * max + 0.5) as u32;
        if depth == 16 {
            data.extend((v as u16).to_be_bytes());
        } else {
            data.push(v as u8);
        }
    };
    // CMYK pictures are converted to sRGB; the profile that described the inks no longer applies.
    let black = header.extra.iter().position(|e| e.black).zip(header.cmyk.as_ref()).filter(|_| canvas.colours == 3);
    for i in 0..area {
        let rgb = black.map(|(k, cmyk)| {
            let ink = |c: usize| canvas.planes[c][i];
            cmyk.to_srgb([ink(0), ink(1), ink(2), canvas.planes[canvas.colours + k][i]])
        });
        let alpha = alpha.map(|a| (a, canvas.planes[canvas.colours + a][i]));
        // PNG and the other outputs want colour that is not multiplied by alpha.
        let scale = match alpha {
            Some((a, value)) if header.extra[a].premultiplied => 1.0 / value.max(1.0 / 65535.0),
            _ => 1.0,
        };
        for (c, plane) in canvas.planes[..canvas.colours].iter().enumerate() {
            let mut value = rgb.map_or(plane[i], |rgb| rgb[c]);
            // Spot colours are paint over the picture, as thick as their channel says.
            for (e, extra) in header.extra.iter().enumerate() {
                if let Some(spot) = extra.spot.filter(|_| canvas.colours == 3) {
                    let mix = spot[3] * canvas.planes[canvas.colours + e][i];
                    value = mix * spot[c] + (1.0 - mix) * value;
                }
            }
            push(value * scale);
        }
        if let Some((_, value)) = alpha {
            push(value);
        }
    }
    let mut image = Image::new(header.width as u32, header.height as u32, kind, depth, data)?;
    if black.is_none() {
        image.meta.icc.clone_from(&header.icc);
    }
    if let Some(cicp) = header.cicp {
        image.meta.png_color.push((*b"cICP", cicp.to_vec()));
    }
    if let Some(gamma) = header.gamma {
        image.meta.png_color.push((*b"gAMA", gamma.to_be_bytes().to_vec()));
    }
    Ok(if header.orientation == 1 { image } else { image.oriented(header.orientation) })
}

/// Read a JPEG XL file.
pub fn decode(data: &[u8]) -> Result<Decoded> {
    let Contents { stream, exif, xmp } = codestream(data)?;
    let mut br = Bits::new(&stream);
    let mut header = ImageHeader::read(&mut br)?;
    let (w, h) = (header.width as u64, header.height as u64);
    if w == 0 || h == 0 || w > 1 << 30 || h > 1 << 30 || w * h > rc_core::image::max_pixels() {
        return Err(Error::unsupported("JPEG XL: image size"));
    }
    let mut at = br.byte_pos();
    at += header.skip_preview(stream.get(at..).ok_or_else(corrupt)?)?;
    let mut frames = Vec::new();
    let mut references: References = Default::default();
    let mut low_frequencies: [Option<Frame>; 4] = Default::default();
    // Layers and reference frames take work without producing output, so their number and size are bounded.
    let mut work = 0u64;
    // Shown frames so far, and hidden ones since the last shown: noise is seeded with these.
    let mut counts = (0u64, 0u64);
    for _ in 0..1 << 14 {
        let rest = stream.get(at..).ok_or_else(corrupt)?;
        let mut br = Bits::new(rest);
        let frame_header = FrameHeader::read(&mut br, &header)?;
        work = work.saturating_add(frame_header.width as u64 * frame_header.height as u64);
        if work > MAX_ANIMATION_PIXELS.max(4 * w * h) {
            return Err(Error::unsupported("JPEG XL: too many frames"));
        }
        let shown = matches!(frame_header.kind, header::REGULAR | header::SKIP_PROGRESSIVE);
        let output = shown && (frame_header.is_last || frame_header.duration > 0);
        counts = if output { (counts.0 + 1, 0) } else { (counts.0, counts.1 + 1) };
        // The frame header is not byte aligned; the table of contents starts right after it.
        let (mut frame, used) = frame::decode(rest, br, &header, &frame_header, &references, &low_frequencies, counts)?;
        at += used;
        if frame_header.kind == header::LOW_FREQUENCY {
            low_frequencies[frame_header.dc_level - 1] = Some(frame);
            continue;
        }
        let keep = frame_header.can_be_referenced();
        if keep && frame_header.save_before_colour {
            references[frame_header.save_as] = Some(Reference { frame: frame.clone(), before_colour: true });
            if !shown {
                continue;
            }
        }
        colour::to_rgb(&mut frame.planes[..frame.colours], &header, &frame_header);
        if header.gray && frame.colours == 3 {
            // The three are equal up to coding error.
            frame.planes.remove(2);
            frame.planes.remove(0);
            frame.colours = 1;
        }
        let whole = (frame_header.x0, frame_header.y0) == (0, 0)
            && (frame.width, frame.height) == (header.width, header.height);
        if shown && (!whole || frame_header.blending.iter().any(|b| b.mode != 0)) {
            frame = features::compose(&frame, &frame_header, header.width, header.height, &header.extra, &references)?;
        }
        // A frame that lasts no time only matters to later ones, unless it is the last.
        if output {
            let mut image = to_image(&frame, &header)?;
            // The codestream's orientation, already applied, is the one that counts: the EXIF tag must not rotate again.
            image.meta.exif = exif.clone().map(|mut t| {
                exif::tidy(&mut t, exif::Fix { reset_orientation: true, dims: None, drop_thumbnail: false });
                t
            });
            image.meta.xmp.clone_from(&xmp);
            let Some((_, numerator, denominator)) = header.animation else {
                return Ok(Decoded::Still(image));
            };
            let ms = u64::from(frame_header.duration) * 1000 * u64::from(denominator) / u64::from(numerator.max(1));
            frames.push(AnimFrame { image, duration_ms: ms.min(u64::from(u32::MAX)) as u32 });
            if frames.len() > MAX_ANIMATION_FRAMES || frames.len() as u64 * w * h > MAX_ANIMATION_PIXELS {
                return Err(Error::unsupported("JPEG XL: animation too large"));
            }
        }
        if keep && !frame_header.save_before_colour {
            references[frame_header.save_as] = Some(Reference { frame, before_colour: false });
        }
        if frame_header.is_last {
            let loop_forever = header.animation.is_some_and(|a| a.0);
            let (width, height) = frames.first().map(|f| (f.image.width, f.image.height)).ok_or_else(corrupt)?;
            return Ok(Decoded::Animation(Animation { width, height, frames, loop_forever }));
        }
    }
    Err(Error::unsupported("JPEG XL: too many frames"))
}
