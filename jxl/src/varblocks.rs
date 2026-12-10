//! Writing a lossy frame: variable block sizes with their quantizers and chroma-from-luma, in XYB.

use crate::analysis::{Analysis, B_QM_SCALE, COVERED, X_QM_SCALE};
use crate::ans::{Coder, Histogram, Tokens};
use crate::decode::transform::{SHAPE, natural_order};
use crate::decode::vardct::{frequency_context, nonzero_context};
use crate::entropy::{self, ALPHABET, Tree, tokenize};
use crate::predict::{self, Predictor};
use crate::vardct::{AC_CONTEXTS, BLOCK_CONTEXTS, Channel, DENSITY_CONTEXTS, GROUP, LF_GROUP, NONZERO_BUCKETS};
use crate::vardct::{DC_CONTEXT, DC_THRESHOLDS, cluster, dc_tokens, pack_signed, stream_header};
use crate::{Filter, finish};
use rayon::prelude::*;
use rc_core::error::Result;
use rc_core::util::bitio::LsbWriter;

/// Contexts of the global tree: chroma-from-luma, transforms, quantizers, filter sharpness, then the DC buckets.
const FROM_LUMA: usize = 0;
const STRATEGY: usize = 1;
const QUANT: usize = 2;
const SHARPNESS: usize = 3;
const ALPHA: usize = 4;
const SMALL_ALPHA: usize = 5;
const DC: usize = 6;

/// Transparency, kept exactly.
pub struct Alpha {
    pub plane: Vec<i32>,
    pub width: usize,
    pub height: usize,
}

impl Alpha {
    fn tokens(&self, context: usize, origin: (usize, usize), size: (usize, usize)) -> Tokens {
        let mut tokens = Vec::new();
        predict::residuals(Predictor::Gradient, &self.plane, self.width, origin, size, |_, residual| {
            tokens.push((context as u16, tokenize(pack_signed(residual))));
        });
        tokens
    }
}

fn tree(lf_groups: usize) -> Tree {
    let leaf = |predictor: u32, id| Tree::Leaf { predictor, id };
    let split =
        |property, value, above, rest| Tree::Split { property, value, above: Box::new(above), rest: Box::new(rest) };
    let (zero, west, gradient, weighted) = (0, 1, 5, 6);
    let mut dc = leaf(weighted, DC + DC_THRESHOLDS.len());
    for (i, &t) in DC_THRESHOLDS.iter().enumerate().rev() {
        dc = split(15, t, leaf(weighted, DC + i), dc);
    }
    // Property 1 is the stream: transparency of a small picture, DC, metadata, then transparency of the groups.
    let dc = split(1, 0, dc, leaf(gradient, SMALL_ALPHA));
    // Property 0 is the channel and 2 the row; streams after the DC ones hold the metadata.
    let transforms = split(2, 0, leaf(west, QUANT), leaf(zero, STRATEGY));
    let metadata = split(0, 2, leaf(zero, SHARPNESS), split(0, 1, transforms, leaf(gradient, FROM_LUMA)));
    let low = split(1, lf_groups as i32, metadata, dc);
    split(1, 3 * lf_groups as i32 + 16, leaf(gradient, ALPHA), low)
}

/// The chroma-from-luma maps, transforms, quantizers and sharpness of the DC group at `(x0, y0)`.
fn metadata_tokens(a: &Analysis, (x0, y0): (usize, usize), (w, h): (usize, usize), sharpness: i32) -> (usize, Tokens) {
    let mut tokens = Vec::new();
    let mut put = |context: usize, v: i32| tokens.push((context as u16, tokenize(pack_signed(v))));
    let tiles_across = a.width.div_ceil(8);
    let (tw, th) = (w.div_ceil(8), h.div_ceil(8));
    for map in &a.from_luma {
        let at = |x: usize, y: usize| map[(y0 / 8 + y) * tiles_across + x0 / 8 + x];
        for y in 0..th {
            for x in 0..tw {
                let west = if x > 0 {
                    at(x - 1, y)
                } else if y > 0 {
                    at(x, y - 1)
                } else {
                    0
                };
                let north = if y > 0 { at(x, y - 1) } else { west };
                let corner = if x > 0 && y > 0 { at(x - 1, y - 1) } else { west };
                let guess = (west + north - corner).clamp(west.min(north), west.max(north));
                put(FROM_LUMA, at(x, y) - guess);
            }
        }
    }
    let first: Vec<usize> =
        (0..w * h).map(|i| (y0 + i / w) * a.width + x0 + i % w).filter(|&b| a.strategy[b] < COVERED).collect();
    for &b in &first {
        put(STRATEGY, i32::from(a.strategy[b]));
    }
    // Each quantizer is predicted by the one before it, the first by the first transform.
    let mut previous = i32::from(a.strategy[first[0]]);
    for &b in &first {
        put(QUANT, a.quant[b] - 1 - previous);
        previous = a.quant[b] - 1;
    }
    for _ in 0..w * h {
        put(SHARPNESS, sharpness);
    }
    (first.len(), tokens)
}

/// The AC coefficients of the group whose first block is `(x0, y0)`.
fn ac_tokens(a: &Analysis, orders: &[Vec<u32>], (x0, y0): (usize, usize), (bw, bh): (usize, usize)) -> Tokens {
    let mut tokens = Vec::new();
    let mut counts = [[0usize; GROUP * GROUP]; 3];
    for by in 0..bh {
        for bx in 0..bw {
            let at = (y0 + by) * a.width + x0 + bx;
            if a.strategy[at] >= COVERED {
                continue;
            }
            let strategy = usize::from(a.strategy[at]);
            let (rows, cols) = SHAPE[strategy];
            let covered = rows * cols;
            let log = covered.trailing_zeros() as usize;
            let size = covered * 64;
            let order = &orders[strategy];
            for c in [1, 0, 2] {
                let values = &a.ac[at][c];
                let counts = &mut counts[c];
                let here = by * GROUP + bx;
                let predicted = match (bx, by) {
                    (0, 0) => 32,
                    (0, _) => counts[here - GROUP],
                    (_, 0) => counts[here - 1],
                    _ => (counts[here - GROUP] + counts[here - 1]).div_ceil(2),
                }
                .min(64);
                let nonzeros = order[covered..].iter().filter(|&&p| values[p as usize] != 0).count();
                for iy in 0..rows {
                    for ix in 0..cols {
                        counts[here + iy * GROUP + ix] = (nonzeros + covered - 1) >> log;
                    }
                }
                let block_context = usize::from(c != 1);
                let bucket = if predicted < 8 { predicted } else { 4 + predicted / 2 };
                tokens.push(((bucket * BLOCK_CONTEXTS + block_context) as u16, tokenize(nonzeros as u32)));

                let base = BLOCK_CONTEXTS * NONZERO_BUCKETS + DENSITY_CONTEXTS * block_context;
                let mut previous = usize::from(nonzeros <= size / 16);
                let mut left = nonzeros;
                for k in covered..size {
                    if left == 0 {
                        break;
                    }
                    let context = base
                        + (nonzero_context((left + covered - 1) >> log) + frequency_context(k >> log)) * 2
                        + previous;
                    let v = values[order[k] as usize];
                    tokens.push((context as u16, tokenize(pack_signed(v))));
                    previous = usize::from(v != 0);
                    left -= previous;
                }
            }
        }
    }
    tokens
}

/// A U32 whose four forms are an offset plus so many bits.
fn u32_field(out: &mut LsbWriter, v: u32, forms: [(u32, u32); 4]) {
    for (selector, &(offset, bits)) in forms.iter().enumerate() {
        if v >= offset && v - offset < 1 << bits {
            out.put(selector as u32, 2);
            out.put(v - offset, bits);
            return;
        }
    }
    unreachable!("value outside the field's range");
}

/// `animation` is the frame's duration in milliseconds and whether it is the last.
fn frame_header(out: &mut LsbWriter, alpha: bool, animation: Option<(u32, bool)>, filter: Filter) {
    out.put(0, 1); // not all default
    out.put(0, 2); // regular frame
    out.put(0, 1); // VarDCT
    out.put(2, 2); // flags: 17 + 8 bits ...
    out.put(128 - 17, 8); // ... skip adaptive DC smoothing
    out.put(0, 2); // no upsampling
    if alpha {
        out.put(0, 2); // nor for alpha
    }
    out.put(X_QM_SCALE, 3);
    out.put(B_QM_SCALE, 3);
    out.put(0, 2); // one pass
    out.put(0, 1); // covers the whole image
    out.put(0, 2); // replace
    if alpha {
        out.put(0, 2);
    }
    crate::frame_end(out, animation, filter);
}

/// One lossy frame, starting on a byte boundary.
pub fn frame(a: &Analysis, alpha: Option<&Alpha>, animation: Option<(u32, bool)>, filter: Filter) -> Result<Vec<u8>> {
    let (bw, bh) = (a.width, a.height);
    let grid = |dim: usize| -> Vec<((usize, usize), (usize, usize))> {
        let across = bw.div_ceil(dim);
        (0..across * bh.div_ceil(dim))
            .map(|g| {
                let (x0, y0) = (g % across * dim, g / across * dim);
                ((x0, y0), (dim.min(bw - x0), dim.min(bh - y0)))
            })
            .collect()
    };
    let (groups, lf) = (grid(GROUP), grid(LF_GROUP));
    // The edge-preserving filter, when on, works at a middling strength everywhere.
    let sharpness = if filter.epf > 0 { 4 } else { 0 };

    let channels: [Channel; 3] = std::array::from_fn(|c| Channel {
        w: bw,
        h: bh,
        shift: (0, 0),
        mode: 0,
        dc: a.dc[c].clone(),
        ac: Vec::new(),
        quant: [0; 64],
    });
    let dc: Vec<Tokens> = lf
        .par_iter()
        .map(|&(o, s)| {
            let tokens = dc_tokens(&channels, o, s);
            tokens.into_iter().map(|(c, t)| (c - DC_CONTEXT as u16 + DC as u16, t)).collect()
        })
        .collect();
    let metadata: Vec<(usize, Tokens)> = lf.iter().map(|&(o, s)| metadata_tokens(a, o, s, sharpness)).collect();

    let orders: Vec<Vec<u32>> = {
        let mut used = [false; 27];
        a.strategy.iter().filter(|&&s| s < COVERED).for_each(|&s| used[usize::from(s)] = true);
        (0..27).map(|s| if used[s] { natural_order(s) } else { Vec::new() }).collect()
    };
    let ac: Vec<Tokens> = groups.par_iter().map(|&(o, s)| ac_tokens(a, &orders, o, s)).collect();
    let ac_coder = cluster(&ac, AC_CONTEXTS);

    // Transparency goes in the first section if it fits in one group, and otherwise follows each group's AC.
    let small = alpha.filter(|_| groups.len() == 1);
    let small: Tokens = small.map_or_else(Vec::new, |p| p.tokens(SMALL_ALPHA, (0, 0), (p.width, p.height)));
    let large: Vec<Tokens> = match alpha.filter(|_| groups.len() > 1) {
        Some(p) => groups
            .par_iter()
            .map(|&((x, y), _)| {
                let (x, y) = (x * 8, y * 8);
                p.tokens(ALPHA, (x, y), ((GROUP * 8).min(p.width - x), (GROUP * 8).min(p.height - y)))
            })
            .collect(),
        None => Vec::new(),
    };

    let mut global = LsbWriter::new();
    global.put(1, 1); // default DC steps
    u32_field(&mut global, a.global_scale, [(1, 11), (2049, 11), (4097, 12), (8193, 16)]);
    u32_field(&mut global, a.quant_dc, [(16, 0), (1, 5), (1, 8), (1, 16)]);
    global.put(0, 1); // custom block contexts
    global.put(0, 16); // no DC or quantizer thresholds
    global.put(1, 1); // context map in the fixed-width form
    global.put(1, 2); // one bit each
    for i in 0..39 {
        global.put(u32::from(i >= 13), 1); // luma, then both chroma channels
    }
    global.put(1, 1); // default chroma-from-luma
    global.put(1, 1); // a global tree follows
    let order = entropy::write_tree(&mut global, &tree(lf.len()));
    let mut map = vec![0u8; order.len()];
    for (leaf, &id) in order.iter().enumerate() {
        map[id] = leaf as u8;
    }
    let mut histograms = vec![[0u32; ALPHABET]; order.len()];
    let modular = dc.iter().chain(metadata.iter().map(|m| &m.1)).chain(&large).chain([&small]);
    for &(context, t) in modular.flatten() {
        let h: &mut Histogram = &mut histograms[usize::from(map[usize::from(context)])];
        h[t.symbol()] += 1;
    }
    let coder = Coder::new((0..order.len() as u8).collect(), &histograms);
    coder.write_header(&mut global);
    let coder = coder.remapped(map);
    if alpha.is_some() {
        stream_header(&mut global);
        if groups.len() == 1 {
            coder.write(&mut global, &small);
        }
    }

    let write_lf = |out: &mut LsbWriter, i: usize| {
        let (lw, lh) = lf[i].1;
        out.put(0, 2); // no extra DC precision
        stream_header(out);
        coder.write(out, &dc[i]);
        let blocks = lw * lh;
        out.put(metadata[i].0 as u32 - 1, usize::BITS - (blocks - 1).leading_zeros());
        stream_header(out);
        coder.write(out, &metadata[i].1);
    };
    let write_hf = |out: &mut LsbWriter| {
        out.put(1, 1); // default quantization matrices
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
        sections.par_extend(ac.par_iter().enumerate().map(|(g, tokens)| {
            let mut s = LsbWriter::new();
            ac_coder.write(&mut s, tokens);
            if let Some(tokens) = large.get(g) {
                stream_header(&mut s);
                coder.write(&mut s, tokens);
            }
            s.finish()
        }));
        sections
    };

    let mut out = LsbWriter::new();
    frame_header(&mut out, alpha.is_some(), animation, filter);
    finish(out, &sections)
}
