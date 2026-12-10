//! JPEG XL, written from scratch: a decoder, and encoders for lossless pictures, lossy ones and the coefficients of a
//! JPEG.
//!
//! Lossless pixels are coded in Modular mode: a reversible YCoCg transform for colour, then for each channel whichever
//! of the clamped gradient and the weighted predictor is cheaper, with residuals coded in contexts chosen by how rough
//! the neighbourhood is. 256x256 groups are coded in parallel.

mod analysis;
mod ans;
#[doc(hidden)]
pub mod brotli;
mod decode;
mod entropy;
mod icc;
mod jbrd;
mod lossy;
mod model;
mod predict;
mod varblocks;
mod vardct;

pub use decode::{Decoded, decode, dimensions};
pub use lossy::{encode_lossy, encode_lossy_animation};
pub use vardct::{encode_jpeg, encode_jpeg_reversible};

use entropy::tokenize;
use model::Model;
use rayon::prelude::*;
use rc_core::animation::Animation;
use rc_core::error::{Error, Result};
use rc_core::image::{Image, Metadata};
use rc_core::util::bitio::LsbWriter;

const GROUP: usize = 256;
const LF_GROUP: usize = 2048;

/// Encode `img` losslessly, with its ICC profile if it has one. EXIF and XMP present in `img.meta` are stored in
/// container boxes; other metadata is not written. An image whose colours depend on gamma or chromaticity chunks
/// instead of a profile is refused.
pub fn encode_lossless(img: &Image) -> Result<Vec<u8>> {
    check(img)?;
    let mut out = codestream_start(&Header::of(img))?;
    out.extend(frame(img, None)?);
    with_metadata(out, &img.meta)
}

/// `codestream` as it is, or in a container with the EXIF and XMP when there are any.
fn with_metadata(out: Vec<u8>, meta: &Metadata) -> Result<Vec<u8>> {
    let exif = meta.exif.as_ref().map(|tiff| [&[0; 4][..], tiff].concat());
    if exif.is_none() && meta.xmp.is_none() {
        return Ok(out);
    }
    let mut boxes: Vec<(&[u8; 4], &[u8])> = Vec::new();
    boxes.extend(exif.as_deref().map(|b| (b"Exif", b)));
    boxes.extend(meta.xmp.as_deref().map(|b| (b"xml ", b)));
    boxes.push((b"jxlc", &out));
    container(&boxes).ok_or_else(|| Error::unsupported("JPEG XL: file too large"))
}

/// Encode an animation losslessly: every frame is the whole canvas, replacing the one before.
pub fn encode_animation(anim: &Animation) -> Result<Vec<u8>> {
    let first = &anim.frames.first().ok_or_else(|| Error::invalid("animation without frames"))?.image;
    let same =
        |i: &Image| (i.width, i.height, i.color, i.depth) == (first.width, first.height, first.color, first.depth);
    if anim.frames.iter().any(|f| !same(&f.image) || f.image.meta.icc != first.meta.icc) {
        return Err(Error::unsupported("JPEG XL: animation frames of differing format"));
    }
    let header = Header { animation: Some(anim.loop_forever), ..Header::of(first) };
    check(first)?;
    let mut out = codestream_start(&header)?;
    for (i, f) in anim.frames.iter().enumerate() {
        check(&f.image)?;
        // A duration of zero would make the frame invisible.
        out.extend(frame(&f.image, Some((f.duration_ms.max(1), i + 1 == anim.frames.len())))?);
    }
    with_metadata(out, &first.meta)
}

fn container(boxes: &[(&[u8; 4], &[u8])]) -> Option<Vec<u8>> {
    let mut out = b"\0\0\0\x0cJXL \r\n\x87\n\0\0\0\x14ftypjxl \0\0\0\0jxl ".to_vec();
    for (name, body) in boxes {
        out.extend(u32::try_from(body.len().checked_add(8)?).ok()?.to_be_bytes());
        out.extend(*name);
        out.extend_from_slice(body);
    }
    Some(out)
}

fn codestream_start(header: &Header) -> Result<Vec<u8>> {
    let mut out = LsbWriter::new();
    out.put(0x0aff, 16);
    image_header(&mut out, header)?;
    Ok(out.finish())
}

fn check(img: &Image) -> Result<()> {
    let (w, h) = (img.width as usize, img.height as usize);
    if w == 0 || h == 0 || w > 1 << 30 || h > 1 << 30 || w as u64 * h as u64 > rc_core::image::max_pixels() {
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

/// One frame, starting on a byte boundary. `animation` is its duration in milliseconds and whether it is the last.
fn frame(img: &Image, animation: Option<(u32, bool)>) -> Result<Vec<u8>> {
    let (w, h) = (img.width as usize, img.height as usize);
    let planes = planes(img);
    let (gx, gy) = (w.div_ceil(GROUP), h.div_ceil(GROUP));
    let rects: Vec<_> = (0..gx * gy)
        .map(|g| {
            let (x0, y0) = (g % gx * GROUP, g / gx * GROUP);
            ((x0, y0), (GROUP.min(w - x0), GROUP.min(h - y0)))
        })
        .collect();
    let model = Model::choose(&planes, w, &rects, img.depth);

    // The global section: dequantization defaults, the tree, the residual codes and the global group header.
    let mut global = LsbWriter::new();
    global.put(1, 1); // default DC dequantization
    global.put(1, 1); // a global tree follows
    let order = entropy::write_tree(&mut global, &model.tree());
    let identity = (0..order.len()).map(|c| c as u8).collect();
    let coder = ans::Coder::new(identity, &model.histograms(&order));
    coder.write_header(&mut global);
    group_header(&mut global, img.color.channels() >= 3);

    // Code one group's pixels, channel after channel.
    let context_of = model.contexts(&order);
    let write_group = |out: &mut LsbWriter, &(origin, size): &model::Rect| {
        let mut tokens = ans::Tokens::new();
        for (c, plane) in planes.iter().enumerate() {
            let choice = model.channel(c);
            predict::residuals(choice.predictor, plane, w, origin, size, |property, residual| {
                let context = context_of[c][choice.bucket(property)];
                tokens.push((context as u16, tokenize(((residual << 1) ^ (residual >> 31)) as u32)));
            });
        }
        coder.write(out, &tokens);
    };

    let sections = if rects.len() == 1 {
        write_group(&mut global, &rects[0]);
        vec![global.finish()]
    } else {
        // Global, one (empty) section per LF group, an empty HF global section, then the groups.
        let mut sections = vec![global.finish()];
        sections.resize(2 + w.div_ceil(LF_GROUP) * h.div_ceil(LF_GROUP), Vec::new());
        sections.par_extend(rects.par_iter().map(|rect| {
            let mut s = LsbWriter::new();
            group_header(&mut s, false);
            write_group(&mut s, rect);
            s.finish()
        }));
        sections
    };

    let mut out = LsbWriter::new();
    frame_header(&mut out, img.color.has_alpha(), animation);
    finish(out, &sections)
}

/// The table of contents and the sections, after the frame header.
fn finish(mut out: LsbWriter, sections: &[Vec<u8>]) -> Result<Vec<u8>> {
    out.put(0, 1); // sections are in their natural order
    out.align();
    for s in sections {
        toc_entry(&mut out, s.len())?;
    }
    out.align();
    for s in sections {
        out.put_bytes(s);
    }
    Ok(out.finish())
}

/// Split into planes, replacing R, G, B by Y, Co, Cg.
fn planes(img: &Image) -> Vec<Vec<i32>> {
    let channels = img.color.channels();
    let bps = img.bytes_per_sample();
    let mut planes: Vec<Vec<i32>> = (0..channels)
        .map(|c| {
            img.data
                .chunks_exact(channels * bps)
                .map(|px| {
                    let s = &px[c * bps..(c + 1) * bps];
                    s.iter().fold(0, |v, &b| (v << 8) | i32::from(b))
                })
                .collect()
        })
        .collect();
    if let [r, g, b, ..] = planes.as_mut_slice() {
        for ((r, g), b) in r.iter_mut().zip(g).zip(b) {
            let co = *r - *b;
            let tmp = *b + (co >> 1);
            let cg = *g - tmp;
            (*r, *g, *b) = (tmp + (cg >> 1), co, cg);
        }
    }
    planes
}

struct Header<'a> {
    width: u32,
    height: u32,
    depth: u8,
    gray: bool,
    alpha: bool,
    /// EXIF orientation, 1..=8.
    orientation: u8,
    icc: Option<&'a [u8]>,
    /// For an animation, whether it repeats forever. Frame durations are in milliseconds.
    animation: Option<bool>,
    /// Samples are coded in the XYB colour space.
    xyb: bool,
}

impl Header<'_> {
    fn of(img: &Image) -> Header<'_> {
        let (gray, alpha) = (img.color.is_gray(), img.color.has_alpha());
        let icc = img.meta.icc.as_deref();
        Header {
            width: img.width,
            height: img.height,
            depth: img.depth,
            gray,
            alpha,
            orientation: 1,
            icc,
            animation: None,
            xyb: false,
        }
    }
}

fn image_header(out: &mut LsbWriter, h: &Header) -> Result<()> {
    out.put(0, 1); // not a small size
    dimension(out, h.height);
    out.put(0, 3); // width is not given as a ratio
    dimension(out, h.width);

    let bit_depth = |out: &mut LsbWriter| {
        out.put(0, 1); // integer samples
        if h.depth == 8 {
            out.put(0, 2);
        } else {
            out.put(3, 2);
            out.put(u32::from(h.depth) - 1, 6);
        }
    };
    out.put(0, 1); // metadata: not all default
    if h.orientation == 1 && h.animation.is_none() {
        out.put(0, 1); // no orientation, preview or animation
    } else {
        out.put(1, 1);
        out.put(u32::from(h.orientation) - 1, 3);
        out.put(0, 2); // no intrinsic size or preview
        out.put(u32::from(h.animation.is_some()), 1);
        if let Some(forever) = h.animation {
            out.put(1, 2); // 1000 ticks ...
            out.put(0, 2); // ... per second
            if forever {
                out.put(0, 2); // repeat without end
            } else {
                out.put(1, 2); // a 3-bit count
                out.put(1, 3);
            }
            out.put(0, 1); // no timecodes
        }
    }
    bit_depth(out);
    out.put(u32::from(h.depth == 8), 1); // 16-bit buffers suffice
    if h.alpha {
        out.put(1, 2); // one extra channel
        out.put(u32::from(h.depth == 8), 1); // the default is 8-bit unassociated alpha
        if h.depth != 8 {
            out.put(0, 2); // type: alpha
            bit_depth(out);
            out.put(0, 2); // full resolution
            out.put(0, 2); // no name
            out.put(0, 1); // not premultiplied
        }
    } else {
        out.put(0, 2);
    }
    out.put(u32::from(h.xyb), 1);
    if let Some(icc) = h.icc {
        if icc::is_gray(icc) != Some(h.gray) {
            return Err(Error::unsupported("JPEG XL: the colour profile does not match the image's channels"));
        }
        out.put(0, 1); // not the default colour encoding
        out.put(1, 1); // an ICC profile follows the headers
        out.put(u32::from(h.gray), 2);
    } else {
        out.put(u32::from(!h.gray), 1); // the default colour encoding is sRGB
    }
    if h.gray && h.icc.is_none() {
        out.put(0, 1); // no ICC profile
        out.put(1, 2); // grey
        out.put(1, 2); // D65
        out.put(0, 1); // no explicit gamma
        out.put(2, 2); // enum value 2..=17 follows
        out.put(13 - 2, 4); // sRGB transfer function
        out.put(1, 2); // relative rendering intent
    }
    if h.orientation != 1 || h.animation.is_some() {
        out.put(1, 1); // default tone mapping, present with the fields above
    }
    out.put(0, 2); // no extensions
    out.put(1, 1); // default transform data
    if let Some(icc) = h.icc {
        icc::write(out, icc)?;
    }
    Ok(())
}

fn dimension(out: &mut LsbWriter, v: u32) {
    let v = v - 1;
    let (selector, bits) = match v {
        0..0x200 => (0, 9),
        0x200..0x2000 => (1, 13),
        0x2000..0x40000 => (2, 18),
        _ => (3, 30),
    };
    out.put(selector, 2);
    out.put(v, bits);
}

fn frame_header(out: &mut LsbWriter, alpha: bool, animation: Option<(u32, bool)>) {
    out.put(0, 1); // not all default
    out.put(0, 2); // regular frame
    out.put(1, 1); // Modular
    out.put(0, 2); // no flags
    out.put(0, 1); // not YCbCr
    out.put(0, 2); // no upsampling
    if alpha {
        out.put(0, 2); // nor for alpha
    }
    out.put(1, 2); // 256x256 groups
    out.put(0, 2); // one pass
    out.put(0, 1); // covers the whole image
    out.put(0, 2); // replace
    if alpha {
        out.put(0, 2);
    }
    frame_end(out, animation, Filter::NONE);
}

/// The loop filters a frame header asks the decoder for.
#[derive(Clone, Copy)]
pub(crate) struct Filter {
    pub gaborish: bool,
    /// Rounds of the edge-preserving filter, 0 to 3.
    pub epf: u32,
}

impl Filter {
    pub const NONE: Filter = Filter { gaborish: false, epf: 0 };
}

/// What ends every frame header written here: timing, the loop filters, and no extensions.
fn frame_end(out: &mut LsbWriter, animation: Option<(u32, bool)>, filter: Filter) {
    let last = animation.is_none_or(|(_, last)| last);
    if let Some((duration, _)) = animation {
        match duration {
            1 => out.put(1, 2),
            2..=255 => {
                out.put(2, 2);
                out.put(duration, 8);
            }
            _ => {
                out.put(3, 2);
                out.put(duration, 32);
            }
        }
    }
    out.put(u32::from(last), 1);
    if !last {
        out.put(0, 2); // not kept as a reference
    }
    out.put(0, 2); // no name
    if filter.gaborish && filter.epf == 2 {
        out.put(1, 1); // loop filter: all default
    } else {
        out.put(0, 1);
        out.put(u32::from(filter.gaborish), 1);
        if filter.gaborish {
            out.put(0, 1); // default weights
        }
        out.put(filter.epf, 2);
        if filter.epf > 0 {
            out.put(0, 3); // default sharpness, channel scales and sigma
        }
        out.put(0, 2); // no loop filter extensions
    }
    out.put(0, 2); // no frame header extensions
}

fn group_header(out: &mut LsbWriter, ycocg: bool) {
    out.put(1, 1); // use the global tree
    out.put(1, 1); // default weighted-predictor parameters
    if ycocg {
        out.put(1, 2); // one transform
        out.put(0, 2); // reversible colour transform
        out.put(0, 2); // starting at channel 0 ...
        out.put(0, 3);
        out.put(0, 2); // ... of type 6, YCoCg
    } else {
        out.put(0, 2);
    }
}

fn toc_entry(out: &mut LsbWriter, len: usize) -> Result<()> {
    let len = u32::try_from(len).map_err(|_| Error::unsupported("JPEG XL: section too large"))?;
    let (selector, offset, bits) = match len {
        0..1024 => (0, 0, 10),
        1024..17408 => (1, 1024, 14),
        17408..4211712 => (2, 17408, 22),
        _ => (3, 4211712, 30),
    };
    out.put(selector, 2);
    out.put(len - offset, bits);
    Ok(())
}
