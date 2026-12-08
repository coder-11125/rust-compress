//! What goes on top of a frame's own samples: upsampling, patches and blending.

use super::entropy::{Bits, Code, Reader, corrupt};
use super::filters::mirror;
use super::header::{Extra, FrameHeader};
use rayon::prelude::*;
use rc_core::error::Result;

/// A frame as float planes: the colour channels (one or three), then the extra ones.
#[derive(Clone)]
pub struct Frame {
    pub width: usize,
    pub height: usize,
    pub colours: usize,
    pub planes: Vec<Vec<f32>>,
}

/// A frame kept for later ones.
pub struct Reference {
    pub frame: Frame,
    /// Whether it was kept in the coded colour space, as patches need it.
    pub before_colour: bool,
}

pub type References = [Option<Reference>; 4];

/// Enlarge a `w` by `h` plane `factor` times and crop to `out_w` by `out_h`.
pub fn upsample(plane: &[f32], w: usize, factor: usize, weights: &[f32], out_w: usize, out_h: usize) -> Vec<f32> {
    let h = plane.len() / w;
    let half = factor / 2;
    // One 5x5 kernel for each position in the factor x factor cell, mirrored from the top left quarter.
    let mut kernels = vec![[0.0f32; 25]; factor * factor];
    for ky in 0..half {
        for kx in 0..half {
            for py in 0..5 {
                for px in 0..5 {
                    let (i, j) = (5 * kx + px, 5 * ky + py);
                    let (low, high) = (i.min(j), i.max(j));
                    let weight = weights[5 * half * low + high - low - low * low.saturating_sub(1) / 2];
                    let (fx, fy) = (factor - 1 - kx, factor - 1 - ky);
                    kernels[ky * factor + kx][py * 5 + px] = weight;
                    kernels[ky * factor + fx][py * 5 + 4 - px] = weight;
                    kernels[fy * factor + kx][(4 - py) * 5 + px] = weight;
                    kernels[fy * factor + fx][(4 - py) * 5 + 4 - px] = weight;
                }
            }
        }
    }
    let mut out = vec![0.0; out_w * out_h];
    out.par_chunks_mut(out_w * factor).enumerate().for_each(|(y, rows)| {
        for x in 0..w.min(out_w.div_ceil(factor)) {
            let around: [f32; 25] = std::array::from_fn(|i| {
                let sy = mirror(y as isize + (i / 5) as isize - 2, h);
                plane[sy * w + mirror(x as isize + (i % 5) as isize - 2, w)]
            });
            let low = around.iter().copied().fold(f32::MAX, f32::min);
            let high = around.iter().copied().fold(f32::MIN, f32::max);
            for (oy, row) in rows.chunks_mut(out_w).enumerate() {
                for ox in 0..factor.min(out_w - x * factor) {
                    let kernel = &kernels[oy * factor + ox];
                    let sum: f32 = around.iter().zip(kernel).map(|(a, k)| a * k).sum();
                    row[x * factor + ox] = sum.max(low).min(high);
                }
            }
        }
    });
    out
}

/// One of the blend operations: 0 keep, 1 replace, 2 add, 3 multiply, 4 and 5 alpha blend above and below, 6 and 7
/// alpha-weighted add above and below.
#[derive(Clone, Copy)]
pub struct Operation {
    pub mode: u32,
    pub alpha: usize,
    pub clamp: bool,
}

/// Combine one pixel: `new` onto `old` into `out`. Each holds `colours` colour values and then the extra ones, and
/// `operations` has one entry for colour followed by one per extra channel.
pub fn blend(old: &[f32], new: &[f32], out: &mut [f32], colours: usize, operations: &[Operation], extra: &[Extra]) {
    let clamped = |v: f32, clamp: bool| if clamp { v.clamp(0.0, 1.0) } else { v };
    let has_alpha = extra.iter().any(|e| e.alpha);
    // `top` over `bottom` at channel `i`, whose alpha is extra channel `alpha`.
    let over = |bottom: &[f32], top: &[f32], i: usize, op: Operation| {
        let a = colours + op.alpha;
        let top_alpha = clamped(top[a], op.clamp);
        let total = 1.0 - (1.0 - top_alpha) * (1.0 - bottom[a]);
        if i == a {
            total
        } else if extra[op.alpha].premultiplied {
            top[i] + bottom[i] * (1.0 - top_alpha)
        } else if total > 0.0 {
            (top[i] * top_alpha + bottom[i] * bottom[a] * (1.0 - top_alpha)) / total
        } else {
            0.0
        }
    };
    let weighted = |bottom: &[f32], top: &[f32], i: usize, op: Operation| {
        let a = colours + op.alpha;
        if i == a { bottom[i] } else { bottom[i] + top[i] * clamped(top[a], op.clamp) }
    };
    let apply = |i: usize, op: Operation, with_alpha: bool| match op.mode {
        1 => new[i],
        2 => old[i] + new[i],
        3 => old[i] * clamped(new[i], op.clamp),
        4 if with_alpha => over(old, new, i, op),
        5 if with_alpha => over(new, old, i, op),
        4 | 5 => new[i],
        6 if with_alpha => weighted(old, new, i, op),
        7 if with_alpha => weighted(new, old, i, op),
        6 | 7 => old[i] + new[i],
        _ => old[i],
    };
    for (e, &op) in operations[1..].iter().enumerate() {
        out[colours + e] = apply(colours + e, op, true);
    }
    let op = operations[0];
    for c in 0..colours {
        out[c] = apply(c, op, has_alpha);
    }
    // Blending colour by alpha also composes that alpha.
    if has_alpha && matches!(op.mode, 4 | 5) {
        out[colours + op.alpha] = over(old, new, colours + op.alpha, op);
    }
}

struct Patch {
    slot: usize,
    from: (usize, usize),
    size: (usize, usize),
    to: (usize, usize),
    operations: Vec<Operation>,
}

pub struct Patches(Vec<Patch>);

impl Patches {
    /// Read the patch dictionary of a `width` by `height` frame.
    pub fn read(br: &mut Bits, width: usize, height: usize, extras: usize, references: &References) -> Result<Patches> {
        let code = Code::read(br, 10)?;
        let mut reader = Reader::new(&code, br, 0);
        let mut get = |br: &mut Bits, context: usize| reader.get(br, context) as usize;
        let kinds = get(br, 0);
        let limit = 1024 + width * height / 4;
        if kinds > limit {
            return Err(corrupt());
        }
        let mut out: Vec<Patch> = Vec::new();
        for _ in 0..kinds {
            br.check()?;
            let slot = get(br, 1);
            let source = references.get(slot).and_then(Option::as_ref).filter(|r| r.before_colour);
            let source = &source.ok_or_else(corrupt)?.frame;
            let from = (get(br, 3), get(br, 3));
            let size = (get(br, 2) + 1, get(br, 2) + 1);
            if from.0.saturating_add(size.0) > source.width
                || from.1.saturating_add(size.1) > source.height
                || size.0 > width
                || size.1 > height
            {
                return Err(corrupt());
            }
            let count = get(br, 7) + 1;
            if count > limit * 4 || out.len() + count > limit * 4 {
                return Err(corrupt());
            }
            let mut to = (0usize, 0usize);
            for i in 0..count {
                br.check()?;
                if i == 0 {
                    to = (get(br, 4), get(br, 4));
                } else {
                    let step = |v: usize, from: usize| {
                        let delta = (v >> 1) as isize ^ -((v & 1) as isize);
                        from.checked_add_signed(delta).ok_or_else(corrupt)
                    };
                    let dx = get(br, 6);
                    let dy = get(br, 6);
                    to = (step(dx, to.0)?, step(dy, to.1)?);
                }
                if to.0 > width - size.0 || to.1 > height - size.1 {
                    return Err(corrupt());
                }
                let mut operations = Vec::with_capacity(1 + extras);
                for _ in 0..=extras {
                    let mode = get(br, 5) as u32;
                    if mode >= 8 {
                        return Err(corrupt());
                    }
                    let alpha = if mode >= 4 && extras > 1 { get(br, 8) } else { 0 };
                    if mode >= 4 && alpha >= extras.max(1) {
                        return Err(corrupt());
                    }
                    let clamp = mode >= 3 && get(br, 9) != 0;
                    operations.push(Operation { mode, alpha, clamp });
                }
                out.push(Patch { slot, from, size, to, operations });
            }
        }
        reader.finish()?;
        // Many large patches would cost far more than the picture itself.
        let area: u64 = out.iter().map(|p| (p.size.0 * p.size.1) as u64).sum();
        if area > 16 * (width * height) as u64 + (1 << 20) {
            return Err(corrupt());
        }
        Ok(Patches(out))
    }

    pub fn apply(&self, frame: &mut Frame, extra: &[Extra], references: &References) -> Result<()> {
        let channels = frame.planes.len();
        let (mut old, mut new, mut out) = (vec![0.0; channels], vec![0.0; channels], vec![0.0; channels]);
        for patch in &self.0 {
            let source = &references[patch.slot].as_ref().ok_or_else(corrupt)?.frame;
            if source.colours != frame.colours || source.planes.len() != channels {
                return Err(corrupt());
            }
            for y in 0..patch.size.1 {
                for x in 0..patch.size.0 {
                    let at = (patch.to.1 + y) * frame.width + patch.to.0 + x;
                    let from = (patch.from.1 + y) * source.width + patch.from.0 + x;
                    for c in 0..channels {
                        (old[c], new[c]) = (frame.planes[c][at], source.planes[c][from]);
                    }
                    blend(&old, &new, &mut out, frame.colours, &patch.operations, extra);
                    for c in 0..channels {
                        frame.planes[c][at] = out[c];
                    }
                }
            }
        }
        Ok(())
    }
}

/// Put a frame on a `width` by `height` canvas, over the references its blending names.
pub fn compose(
    frame: &Frame,
    header: &FrameHeader,
    width: usize,
    height: usize,
    extra: &[Extra],
    references: &References,
) -> Result<Frame> {
    let colours = frame.colours;
    let channels = frame.planes.len();
    // The blending of channel `c`.
    let of = |c: usize| header.blending[if c < colours { 0 } else { 1 + c - colours }];
    let mut planes = Vec::with_capacity(channels);
    for c in 0..channels {
        planes.push(match &references[of(c).source] {
            None => vec![0.0; width * height],
            Some(r) => {
                let f = &r.frame;
                if r.before_colour || f.colours != colours || (f.width, f.height) != (width, height) {
                    return Err(corrupt());
                }
                f.planes[c].clone()
            }
        });
    }
    let operations: Vec<Operation> = header
        .blending
        .iter()
        .map(|b| Operation { mode: [1, 2, 4, 6, 3][b.mode as usize], alpha: b.alpha, clamp: b.clamp })
        .collect();
    let (mut old, mut new, mut out) = (vec![0.0; channels], vec![0.0; channels], vec![0.0; channels]);
    let span = |origin: i64, len: usize, limit: usize| {
        let start = origin.clamp(0, limit as i64);
        let end = origin.saturating_add(len as i64).clamp(0, limit as i64);
        start as usize..end as usize
    };
    for y in span(header.y0, frame.height, height) {
        for x in span(header.x0, frame.width, width) {
            let at = y * width + x;
            let from = (y as i64 - header.y0) as usize * frame.width + (x as i64 - header.x0) as usize;
            for c in 0..channels {
                (old[c], new[c]) = (planes[c][at], frame.planes[c][from]);
            }
            blend(&old, &new, &mut out, colours, &operations, extra);
            for c in 0..channels {
                planes[c][at] = out[c];
            }
        }
    }
    Ok(Frame { width, height, colours, planes })
}
