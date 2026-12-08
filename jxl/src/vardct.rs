//! JPEG carried over into JPEG XL: the same quantized DCT coefficients and quantization tables in a VarDCT frame with
//! 8x8 transforms only, so no further generation loss, coded with better contexts than JPEG's.

use crate::ans::{Coder, Histogram, Tokens};
use crate::entropy::{self, ALPHABET, Tree, tokenize};
use crate::predict::{self, Predictor};
use crate::{Header, finish, image_header};
use rayon::prelude::*;
use rc_core::error::{Error, Result};
use rc_core::util::bitio::LsbWriter;
use rc_jpeg::ZIGZAG;
use rc_jpeg::encode::CoefImage;

/// Blocks per side of a group and of an LF group.
pub(crate) const GROUP: usize = 32;
pub(crate) const LF_GROUP: usize = 256;

/// The weighted predictor's error estimate is split at these values to choose a context for DC residuals.
pub(crate) const DC_THRESHOLDS: [i32; 8] = [48, 20, 8, 2, -2, -8, -20, -48];
/// Contexts of the global tree: the quantization table, all-zero metadata, then the DC buckets.
const QUANT_CONTEXT: usize = 0;
const ZERO_CONTEXT: usize = 1;
pub(crate) const DC_CONTEXT: usize = 2;

/// Block contexts: luma and chroma.
pub(crate) const BLOCK_CONTEXTS: usize = 2;
pub(crate) const NONZERO_BUCKETS: usize = 37;
pub(crate) const DENSITY_CONTEXTS: usize = 458;
pub(crate) const AC_CONTEXTS: usize = BLOCK_CONTEXTS * (NONZERO_BUCKETS + DENSITY_CONTEXTS);
const MAX_CLUSTERS: usize = 64;

const FREQ_CONTEXT: [usize; 64] = [
    0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15, 16, 16, 17, 17, 18, 18, 19, 19, 20, 20, 21, 21, 22,
    22, 23, 23, 23, 23, 24, 24, 24, 24, 25, 25, 25, 25, 26, 26, 26, 26, 27, 27, 27, 27, 28, 28, 28, 28, 29, 29, 29, 29,
    30, 30, 30, 30,
];

fn nonzero_context(left: usize) -> usize {
    match left {
        0..=1 => 0,
        2 => 31,
        3..=4 => 62,
        5..=8 => 93,
        9..=12 => 123,
        13..=20 => 152,
        21..=32 => 180,
        _ => 206,
    }
}

/// One colour channel in JPEG XL's order: Cb, Y, Cr for a JPEG, or X, Y, B.
pub struct Channel {
    /// Size in blocks.
    pub w: usize,
    pub h: usize,
    /// Log2 of the subsampling.
    pub shift: (usize, usize),
    /// The 2-bit code of the sampling factors in the frame header.
    pub mode: u32,
    pub dc: Vec<i32>,
    /// 64 coefficients per block, in the order they are coded.
    pub ac: Vec<i16>,
    pub quant: [i32; 64],
}

fn channels(ci: &CoefImage) -> Result<[Channel; 3]> {
    let gray = ci.comps.len() == 1;
    if !(gray || ci.comps.len() == 3) || ci.adobe_transform == Some(0) {
        return Err(Error::unsupported("JPEG XL: only grayscale and YCbCr JPEGs can be carried over"));
    }
    let max = |f: fn(&rc_jpeg::encode::CoefComponent) -> usize| ci.comps.iter().map(f).max().unwrap_or(1);
    let (hmax, vmax) = if gray { (1, 1) } else { (max(|c| c.h), max(|c| c.v)) };
    if hmax > 2 || vmax > 2 {
        return Err(Error::unsupported("JPEG XL: chroma subsampled by more than two"));
    }
    // Size of the image in blocks, padded to whole MCUs.
    let (bw, bh) = (ci.width.div_ceil(8 * hmax) * hmax, ci.height.div_ceil(8 * vmax) * vmax);

    // Where the k-th coefficient in JPEG XL's order sits in the JPEG's zigzag order. JPEG XL transposes blocks.
    let mut unzigzag = [0; 64];
    for (k, &n) in ZIGZAG.iter().enumerate() {
        unzigzag[n] = k;
    }
    let source: [usize; 64] = std::array::from_fn(|k| unzigzag[ZIGZAG[k] % 8 * 8 + ZIGZAG[k] / 8]);

    let channel = |c: usize| -> Result<Channel> {
        let j = &ci.comps[if gray { 0 } else { [1, 0, 2][c] }];
        let (h, v) = if gray { (1, 1) } else { (j.h, j.v) };
        let mode = match (h, v) {
            (1, 1) => 0,
            (2, 2) => 1,
            (2, 1) => 2,
            (1, 2) => 3,
            _ => return Err(Error::unsupported("JPEG XL: sampling factors")),
        };
        let shift = ((hmax / h).trailing_zeros() as usize, (vmax / v).trailing_zeros() as usize);
        let (w, rows) = (bw >> shift.0, bh >> shift.1);
        let table =
            ci.qtables.get(j.tq).copied().flatten().ok_or_else(|| Error::invalid("missing quantization table"))?;
        let quant = std::array::from_fn(|i| i32::from(table[i % 8 * 8 + i / 8]));
        let (mut dc, mut ac) = (vec![0; w * rows], vec![0; w * rows * 64]);
        if !(gray && c != 1) {
            for y in 0..rows {
                for x in 0..w {
                    let at = (y * j.blocks_w + x) * 64;
                    let block = j.coefs.get(at..at + 64).ok_or_else(|| Error::invalid("JPEG coefficients missing"))?;
                    dc[y * w + x] = i32::from(block[0]);
                    for (out, &k) in ac[(y * w + x) * 64..][..64].iter_mut().zip(&source) {
                        *out = block[k];
                    }
                }
            }
        }
        Ok(Channel { w, h: rows, shift, mode, dc, ac, quant })
    };
    Ok([channel(0)?, channel(1)?, channel(2)?])
}

pub(crate) fn pack_signed(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

/// The header of a Modular stream: global tree, default weighted predictor, no transforms.
pub(crate) fn stream_header(out: &mut LsbWriter) {
    out.put(1, 1);
    out.put(1, 1);
    out.put(0, 2);
}

fn tree(lf_groups: usize) -> Tree {
    let leaf = |predictor, id| Tree::Leaf { predictor, id };
    let split =
        |property, value, above, rest| Tree::Split { property, value, above: Box::new(above), rest: Box::new(rest) };
    let weighted = Predictor::Weighted as u32;
    let mut dc = leaf(weighted, DC_CONTEXT + DC_THRESHOLDS.len());
    for (i, &t) in DC_THRESHOLDS.iter().enumerate().rev() {
        dc = split(15, t, leaf(weighted, DC_CONTEXT + i), dc);
    }
    // Property 1 is the stream: DC first, then (unused) modular DC and AC metadata, then the quantization tables.
    let other = split(1, 3 * lf_groups as i32, leaf(Predictor::Gradient as u32, QUANT_CONTEXT), leaf(0, ZERO_CONTEXT));
    split(1, lf_groups as i32, other, dc)
}

pub(crate) fn dc_tokens(channels: &[Channel; 3], (x0, y0): (usize, usize), (bw, bh): (usize, usize)) -> Tokens {
    let mut tokens = Vec::new();
    for c in [1, 0, 2] {
        let ch = &channels[c];
        let (sx, sy) = ch.shift;
        let origin = (x0 >> sx, y0 >> sy);
        let size = (bw >> sx, bh >> sy);
        predict::residuals(Predictor::Weighted, &ch.dc, ch.w, origin, size, |property, residual| {
            let bucket = DC_THRESHOLDS.iter().position(|&t| property > t).unwrap_or(DC_THRESHOLDS.len());
            tokens.push(((DC_CONTEXT + bucket) as u16, tokenize(pack_signed(residual))));
        });
    }
    tokens
}

/// The AC coefficients of the group whose first block is `(x0, y0)`.
fn ac_tokens(channels: &[Channel; 3], (x0, y0): (usize, usize), (bw, bh): (usize, usize)) -> Tokens {
    let mut tokens = Vec::new();
    // Nonzero counts of the blocks coded so far, for predicting the next one.
    let mut counts = [[0usize; GROUP * GROUP]; 3];
    for by in 0..bh {
        for bx in 0..bw {
            for c in [1, 0, 2] {
                let ch = &channels[c];
                let (sx, sy) = ch.shift;
                if bx >> sx << sx != bx || by >> sy << sy != by {
                    continue;
                }
                let (x, y) = (bx >> sx, by >> sy);
                let block = &ch.ac[(((y0 >> sy) + y) * ch.w + (x0 >> sx) + x) * 64..][..64];
                let counts = &mut counts[c];
                let at = y * GROUP + x;
                let predicted = match (x, y) {
                    (0, 0) => 32,
                    (0, _) => counts[at - GROUP],
                    (_, 0) => counts[at - 1],
                    _ => (counts[at - GROUP] + counts[at - 1]).div_ceil(2),
                };
                let nonzeros = block[1..].iter().filter(|&&v| v != 0).count();
                counts[at] = nonzeros;
                let block_context = usize::from(c != 1);
                let bucket = if predicted < 8 { predicted } else { 4 + predicted.min(64) / 2 };
                tokens.push(((bucket * BLOCK_CONTEXTS + block_context) as u16, tokenize(nonzeros as u32)));

                let base = BLOCK_CONTEXTS * NONZERO_BUCKETS + DENSITY_CONTEXTS * block_context;
                let mut previous = usize::from(nonzeros <= 4);
                let mut left = nonzeros;
                for k in 1..64 {
                    if left == 0 {
                        break;
                    }
                    let context = base + (nonzero_context(left) + FREQ_CONTEXT[k]) * 2 + previous;
                    let v = i32::from(block[k]);
                    tokens.push((context as u16, tokenize(pack_signed(v))));
                    previous = usize::from(v != 0);
                    left -= previous;
                }
            }
        }
    }
    tokens
}

/// Approximate bits to code `h` with its own code.
fn cost(h: &Histogram) -> f64 {
    let total: u32 = h.iter().sum();
    h.iter().filter(|&&n| n > 0).map(|&n| f64::from(n) * (f64::from(total) / f64::from(n)).log2()).sum()
}

/// Share distributions between contexts with similar statistics.
pub(crate) fn cluster(sections: &[Tokens], contexts: usize) -> Coder {
    let mut histograms = vec![[0u32; ALPHABET]; contexts];
    for &(context, t) in sections.iter().flatten() {
        histograms[usize::from(context)][t.symbol()] += 1;
    }
    let mut by_size: Vec<(u32, usize)> = histograms.iter().map(|h| h.iter().sum()).zip(0..).collect();
    by_size.sort_unstable_by(|a, b| b.cmp(a));

    let mut map = vec![0u8; contexts];
    let mut clusters: Vec<(Histogram, f64)> = Vec::new();
    for (total, context) in by_size {
        if total == 0 {
            break;
        }
        let h = histograms[context];
        // What a new code costs: its description, roughly.
        let own = cost(&h) + 5.0 * h.iter().filter(|&&n| n > 0).count() as f64 + 40.0;
        let mut best = (f64::MAX, 0);
        for (i, (sum, sum_cost)) in clusters.iter().enumerate() {
            let merged: Histogram = std::array::from_fn(|s| sum[s] + h[s]);
            let added = cost(&merged) - sum_cost;
            if added < best.0 {
                best = (added, i);
            }
        }
        if best.0 > own && clusters.len() < MAX_CLUSTERS {
            map[context] = clusters.len() as u8;
            clusters.push((h, cost(&h)));
        } else {
            let (sum, sum_cost) = &mut clusters[best.1];
            for (s, n) in sum.iter_mut().zip(h) {
                *s += n;
            }
            *sum_cost = cost(sum);
            map[context] = best.1 as u8;
        }
    }
    if clusters.is_empty() {
        clusters.push(([0; ALPHABET], 0.0));
    }
    let histograms: Vec<Histogram> = clusters.iter().map(|&(h, _)| h).collect();
    Coder::new(map, &histograms)
}

/// What a VarDCT frame holds.
pub struct Frame {
    pub channels: [Channel; 3],
    /// Perceptual XYB samples rather than a JPEG's YCbCr.
    pub xyb: bool,
    /// What one unit of each channel's DC stands for.
    pub dc_steps: [f32; 3],
    /// What one unit of an entry of the quantization tables stands for.
    pub quant_scale: f32,
}

fn frame_header(out: &mut LsbWriter, frame: &Frame) {
    out.put(0, 1); // not all default
    out.put(0, 2); // regular frame
    out.put(0, 1); // VarDCT
    out.put(2, 2); // flags: 17 + 8 bits ...
    out.put(128 - 17, 8); // ... skip adaptive DC smoothing
    if frame.xyb {
        out.put(0, 2); // no upsampling
        out.put(2, 3); // X steps as given
        out.put(2, 3); // B steps as given
    } else {
        out.put(1, 1); // YCbCr
        for c in &frame.channels {
            out.put(c.mode, 2);
        }
        out.put(0, 2); // no upsampling
    }
    out.put(0, 2); // one pass
    out.put(0, 1); // covers the whole image
    out.put(0, 2); // replace
    out.put(1, 1); // last frame
    out.put(0, 2); // no name
    out.put(0, 1); // loop filter: not all default
    out.put(0, 1); // no Gaborish
    out.put(0, 2); // no edge-preserving filter
    out.put(0, 2); // no loop filter extensions
    out.put(0, 2); // no frame header extensions
}

/// Half-precision float, truncated as libjxl does. `v` must be zero or a normal value of that format.
fn half(v: f32) -> u32 {
    if v == 0.0 {
        return 0;
    }
    let bits = v.to_bits();
    ((bits >> 16) & 0x8000) | ((((bits >> 23) & 0xff) - 112) << 10) | ((bits >> 13) & 0x3ff)
}

/// Everything the first section holds: the DC steps, the quantizer, the block contexts and the Modular tree and codes.
fn lf_global(frame: &Frame, lf_groups: usize, modular: &[Tokens]) -> (LsbWriter, Coder) {
    let mut out = LsbWriter::new();
    out.put(0, 1); // custom DC steps
    for step in frame.dc_steps {
        out.put(half(step * 128.0), 16);
    }
    out.put(3, 2); // global scale: 8193 + 16 bits ...
    out.put(65536 - 8193, 16); // ... for a scale of one
    out.put(1, 2); // DC quantizer: 1 + 5 bits
    out.put(0, 5);
    out.put(0, 1); // custom block contexts
    out.put(0, 16); // no DC or quantizer thresholds
    out.put(1, 1); // context map in the fixed-width form
    out.put(1, 2); // one bit each
    for i in 0..39 {
        out.put(u32::from(i >= 13), 1); // luma, then both chroma channels
    }
    if frame.xyb {
        out.put(1, 1); // default chroma-from-luma: Y is added to B
    } else {
        out.put(0, 1); // custom chroma-from-luma: none
        out.put(0, 2); // color factor 84
        out.put(half(0.0), 16);
        out.put(half(0.0), 16);
        out.put(128, 8);
        out.put(128, 8);
    }

    out.put(1, 1); // a global tree follows
    let order = entropy::write_tree(&mut out, &tree(lf_groups));
    // The streams carry leaf ids as contexts; map each to the context the tree gives it.
    let mut map = vec![0u8; order.len()];
    for (leaf, &id) in order.iter().enumerate() {
        map[id] = leaf as u8;
    }
    let mut histograms = vec![[0u32; ALPHABET]; order.len()];
    for &(context, t) in modular.iter().flatten() {
        histograms[usize::from(map[usize::from(context)])][t.symbol()] += 1;
    }
    // The header's context map is the identity: `map` is applied to the tokens instead.
    let coder = Coder::new((0..order.len() as u8).collect(), &histograms);
    coder.write_header(&mut out);
    (out, coder.remapped(map))
}

/// A JPEG XL file from which `data`, a JPEG, can be recovered byte for byte, metadata and all.
pub fn encode_jpeg_reversible(data: &[u8]) -> Result<Vec<u8>> {
    let ci = rc_jpeg::decode::parse(data)?.into_coefs()?;
    let codestream = encode_jpeg(&ci, rc_jpeg::decode::exif_orientation(data))?;
    crate::jbrd::reconstruction_data(data, &ci)
        .and_then(|jbrd| crate::container(&[(b"jbrd", &jbrd), (b"jxlc", &codestream)]))
        .ok_or_else(|| Error::unsupported("JPEG XL: this JPEG could not be rebuilt byte for byte"))
}

/// Write the coefficients of a JPEG as a JPEG XL codestream. `orientation` is the EXIF orientation.
pub fn encode_jpeg(ci: &CoefImage, orientation: u8) -> Result<Vec<u8>> {
    let (w, h) = (ci.width, ci.height);
    if w == 0 || h == 0 || w > 65535 || h > 65535 || w as u64 * h as u64 > rc_core::image::max_pixels() {
        return Err(Error::unsupported("JPEG XL: image size"));
    }
    let channels = channels(ci)?;
    let dc_steps = std::array::from_fn(|c| channels[c].quant[0] as f32 / (255.0 * 8.0));
    let frame = Frame { channels, xyb: false, dc_steps, quant_scale: 1.0 / (8.0 * 255.0) };
    let gray = ci.comps.len() == 1;
    let icc = ci.meta.icc.as_deref();
    let header = Header {
        width: w as u32,
        height: h as u32,
        depth: 8,
        gray,
        alpha: false,
        orientation,
        icc,
        animation: None,
        xyb: false,
    };
    write_codestream(&header, &frame)
}

/// The whole codestream for a still picture in one VarDCT frame.
pub fn write_codestream(header: &Header, frame: &Frame) -> Result<Vec<u8>> {
    let channels = &frame.channels;
    let (w, h) = (header.width as usize, header.height as usize);
    // Size in blocks; the luma grid may be padded beyond it.
    let (bw, bh) = (w.div_ceil(8), h.div_ceil(8));
    let padded = (channels[1].w, channels[1].h);
    let grid = |dim: usize| -> Vec<((usize, usize), (usize, usize))> {
        let across = bw.div_ceil(dim);
        (0..across * bh.div_ceil(dim))
            .map(|g| {
                let (x0, y0) = (g % across * dim, g / across * dim);
                ((x0, y0), (dim.min(padded.0 - x0), dim.min(padded.1 - y0)))
            })
            .collect()
    };
    let (groups, lf) = (grid(GROUP), grid(LF_GROUP));

    // The Modular streams: DC and metadata per LF group, then the quantization table.
    let dc: Vec<Tokens> = lf.par_iter().map(|&(o, s)| dc_tokens(channels, o, s)).collect();
    let metadata: Vec<Tokens> = lf
        .iter()
        .map(|&(_, (w, h))| {
            // Two chroma-from-luma maps, transform and quantizer per block, filter sharpness: all zero.
            let n = 2 * w.div_ceil(8) * h.div_ceil(8) + 3 * w * h;
            vec![(ZERO_CONTEXT as u16, tokenize(0)); n]
        })
        .collect();
    let mut quant: Tokens = Vec::new();
    for c in channels {
        predict::residuals(Predictor::Gradient, &c.quant, 8, (0, 0), (8, 8), |_, residual| {
            quant.push((QUANT_CONTEXT as u16, tokenize(pack_signed(residual))));
        });
    }
    let modular: Vec<Tokens> = dc.iter().chain(&metadata).cloned().chain([quant.clone()]).collect();

    let ac: Vec<Tokens> = groups.par_iter().map(|&(o, s)| ac_tokens(channels, o, s)).collect();
    let ac_coder = cluster(&ac, AC_CONTEXTS);

    let (mut global, coder) = lf_global(frame, lf.len(), &modular);

    let write_lf = |out: &mut LsbWriter, i: usize| {
        let (lw, lh) = lf[i].1;
        out.put(0, 2); // no extra DC precision
        stream_header(out);
        coder.write(out, &dc[i]);
        let blocks = lw * lh;
        out.put(blocks as u32 - 1, usize::BITS - (blocks - 1).leading_zeros()); // number of transforms
        stream_header(out);
        coder.write(out, &metadata[i]);
    };
    let write_hf = |out: &mut LsbWriter| {
        out.put(0, 1); // custom quantization matrices
        out.put(7, 3); // the first is given as a table ...
        out.put(half(frame.quant_scale), 16);
        stream_header(out);
        coder.write(out, &quant);
        for _ in 1..17 {
            out.put(0, 3); // ... the others are unused defaults
        }
        out.put(0, usize::BITS - (groups.len() - 1).leading_zeros()); // one set of histograms
        out.put(2, 2); // natural coefficient order
        ac_coder.write_header(out);
    };

    let sections = if groups.len() == 1 {
        write_lf(&mut global, 0);
        write_hf(&mut global);
        ac_coder.write(&mut global, &ac[0]);
        vec![global.finish()]
    } else {
        let mut sections = vec![global.finish()];
        for i in 0..lf.len() {
            let mut s = LsbWriter::new();
            write_lf(&mut s, i);
            sections.push(s.finish());
        }
        let mut s = LsbWriter::new();
        write_hf(&mut s);
        sections.push(s.finish());
        sections.par_extend(ac.par_iter().map(|tokens| {
            let mut s = LsbWriter::new();
            ac_coder.write(&mut s, tokens);
            s.finish()
        }));
        sections
    };

    let mut out = LsbWriter::new();
    out.put(0x0aff, 16);
    image_header(&mut out, header)?;
    out.align();
    frame_header(&mut out, frame);
    finish(out, &sections)
}
