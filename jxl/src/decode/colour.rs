//! From the coded colour space to RGB samples.

use super::header::{FrameHeader, ImageHeader};
use rayon::prelude::*;

/// The `w` by `h` picture from a plane that is `stride` wide and subsampled by `shifts`.
pub fn full_size(plane: &[f32], stride: usize, shifts: (usize, usize), w: usize, h: usize) -> Vec<f32> {
    let (cw, ch) = (w.div_ceil(1 << shifts.0), h.div_ceil(1 << shifts.1));
    // Doubling puts each new sample a quarter of the way between two old ones.
    let source = |i: usize, shift: usize, n: usize| {
        if shift == 0 {
            return (i, i, 0.0);
        }
        let near = i / 2;
        let far = if i.is_multiple_of(2) { near.saturating_sub(1) } else { (near + 1).min(n - 1) };
        (near, far, 0.25)
    };
    let mut out = vec![0.0; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let (y0, y1, wy) = source(y, shifts.1, ch);
        for (x, v) in row.iter_mut().enumerate() {
            let (x0, x1, wx) = source(x, shifts.0, cw);
            let at = |x: usize, y: usize| plane[y * stride + x];
            let near = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * wx;
            let far = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * wx;
            *v = near + (far - near) * wy;
        }
    });
    out
}

/// Turn XYB or YCbCr planes into RGB from 0 to 1, in place; other planes are RGB or grey already.
pub fn to_rgb(planes: &mut [Vec<f32>], image: &ImageHeader, header: &FrameHeader) {
    let [a, b, c, ..] = planes else { return };
    let bias = image.opsin_bias;
    let roots = bias.map(f32::cbrt);
    let scale = 255.0 / image.intensity;
    for ((p, q), r) in a.iter_mut().zip(b).zip(c) {
        if image.xyb {
            let (x, y, z) = (*p, *q, *r);
            let gamma = [y + x, y - x, z];
            let mixed: [f32; 3] = std::array::from_fn(|i| {
                let g = gamma[i] - roots[i];
                g * g * g + bias[i]
            });
            let linear = image.inverse_opsin.map(|m| (m[0] * mixed[0] + m[1] * mixed[1] + m[2] * mixed[2]) * scale);
            [*p, *q, *r] = image.output.encode(linear);
        } else if header.ycbcr {
            let (cb, y, cr) = (*p, *q + 128.0 / 255.0, *r);
            *p = y + 1.402 * cr;
            *q = y - 0.114 * 1.772 / 0.587 * cb - 0.299 * 1.402 / 0.587 * cr;
            *r = y + 1.772 * cb;
        }
    }
}
