//! Smoothing: of the DC image, and of the reconstructed picture (Gaborish and the edge-preserving filter).

use rayon::prelude::*;

pub fn smooth_dc(dc: &mut [Vec<f32>; 3], width: usize, height: usize, steps: [f32; 3]) {
    if width <= 2 || height <= 2 {
        return;
    }
    const SIDE: f32 = 0.203_451_4;
    const CORNER: f32 = 0.033_482_92;
    const CENTRE: f32 = 1.0 - 4.0 * (SIDE + CORNER);
    let source = dc.clone();
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let at = y * width + x;
            let mut gap = 0.5f32;
            let smoothed: [f32; 3] = std::array::from_fn(|c| {
                let p = &source[c];
                let corners = p[at - width - 1] + p[at - width + 1] + p[at + width - 1] + p[at + width + 1];
                let sides = p[at - 1] + p[at + 1] + p[at - width] + p[at + width];
                let s = corners * CORNER + sides * SIDE + p[at] * CENTRE;
                gap = gap.max(((p[at] - s) / steps[c]).abs());
                s
            });
            let factor = (3.0 - 4.0 * gap).max(0.0);
            for c in 0..3 {
                dc[c][at] = source[c][at] + (smoothed[c] - source[c][at]) * factor;
            }
        }
    }
}

pub struct LoopFilter {
    /// Neighbour and diagonal weights per channel.
    pub gaborish: Option<[(f32, f32); 3]>,
    pub iterations: u32,
    pub sharpness: [f32; 8],
    pub channel_scale: [f32; 3],
    pub quant_mul: f32,
    pub pass0_scale: f32,
    pub pass2_scale: f32,
    pub border_mul: f32,
    pub modular_sigma: f32,
}

impl Default for LoopFilter {
    fn default() -> Self {
        LoopFilter {
            gaborish: Some([(1.1 * 0.104_699_57, 1.1 * 0.055_680_54); 3]),
            iterations: 2,
            sharpness: std::array::from_fn(|i| i as f32 / 7.0),
            channel_scale: [40.0, 5.0, 3.5],
            quant_mul: 0.46,
            pass0_scale: 0.9,
            pass2_scale: 6.5,
            border_mul: 2.0 / 3.0,
            modular_sigma: 1.0,
        }
    }
}

/// One round of the edge-preserving filter: whether to run it, the neighbours it weighs, whether it compares
/// plus-shaped patches, and its sigma scale.
type Pass<'a> = (bool, &'a [(isize, isize)], bool, f32);

/// Index into a line of `n` samples, mirrored at both ends.
pub fn mirror(mut i: isize, n: usize) -> usize {
    loop {
        if i < 0 {
            i = -i - 1;
        } else if i >= n as isize {
            i = 2 * n as isize - 1 - i;
        } else {
            return i as usize;
        }
    }
}

/// Gaborish: each sample becomes a weighted mean of itself and its eight neighbours, `side` for the four beside it and
/// `corner` for the four diagonal.
pub fn blur(plane: &[f32], width: usize, height: usize, side: f32, corner: f32) -> Vec<f32> {
    let norm = 1.0 / (1.0 + 4.0 * (side + corner));
    let mut out = vec![0.0; plane.len()];
    out.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
        let line = |dy: isize| &plane[mirror(y as isize + dy, height) * width..][..width];
        let (up, here, down) = (line(-1), line(0), line(1));
        for (x, out) in row.iter_mut().enumerate() {
            let (l, r) = (mirror(x as isize - 1, width), mirror(x as isize + 1, width));
            let sides = here[l] + here[r] + up[x] + down[x];
            let corners = up[l] + up[r] + down[l] + down[r];
            *out = (here[x] + sides * side + corners * corner) * norm;
        }
    });
    out
}

impl LoopFilter {
    /// Filter the three planes. `sigma` holds one value per 8x8 block, `blocks_across` apart.
    pub fn apply(&self, planes: &mut [Vec<f32>], width: usize, height: usize, sigma: &[f32], blocks_across: usize) {
        if let Some(weights) = self.gaborish {
            for (plane, (side, corner)) in planes.iter_mut().take(3).zip(weights) {
                *plane = blur(plane, width, height, side, corner);
            }
        }
        const NEAR: [(isize, isize); 4] = [(0, -1), (-1, 0), (1, 0), (0, 1)];
        #[rustfmt::skip]
        const FAR: [(isize, isize); 12] =
            [(0,-2),(-1,-1),(0,-1),(1,-1),(-2,0),(-1,0),(1,0),(2,0),(-1,1),(0,1),(1,1),(0,2)];
        const PLUS: [(isize, isize); 5] = [(0, 0), (0, -1), (-1, 0), (0, 1), (1, 0)];
        let passes: [Pass; 3] = [
            (self.iterations >= 3, &FAR, true, self.pass0_scale),
            (self.iterations >= 1, &NEAR, true, 1.0),
            (self.iterations >= 2, &NEAR, false, self.pass2_scale),
        ];
        for (_, neighbours, patches, scale) in passes.into_iter().filter(|p| p.0) {
            // The edge-preserving filter compares all three channels; grey pictures count one of them thrice.
            let source: [Vec<f32>; 3] = std::array::from_fn(|c| planes[c.min(planes.len() - 1)].clone());
            let multiplier = scale * 1.65;
            let rows: Vec<Vec<[f32; 3]>> = (0..height)
                .into_par_iter()
                .map(|y| {
                    (0..width)
                        .map(|x| {
                            let at = |c: usize, dx: isize, dy: isize| {
                                source[c][mirror(y as isize + dy, height) * width + mirror(x as isize + dx, width)]
                            };
                            let centre = [at(0, 0, 0), at(1, 0, 0), at(2, 0, 0)];
                            let inverse = sigma[y / 8 * blocks_across + x / 8];
                            if inverse < -3.905_243 {
                                return centre;
                            }
                            let border = matches!(x % 8, 0 | 7) || matches!(y % 8, 0 | 7);
                            let inverse = inverse * multiplier * if border { self.border_mul } else { 1.0 };
                            let (mut total, mut sum) = (1.0f32, centre);
                            for &(dx, dy) in neighbours {
                                let mut difference = 0.0;
                                for c in 0..3 {
                                    let d: f32 = if patches {
                                        PLUS.iter()
                                            .map(|&(px, py)| (at(c, px, py) - at(c, dx + px, dy + py)).abs())
                                            .sum()
                                    } else {
                                        (at(c, dx, dy) - centre[c]).abs()
                                    };
                                    difference += d * self.channel_scale[c];
                                }
                                let weight = (1.0 + difference * inverse).max(0.0);
                                total += weight;
                                for c in 0..3 {
                                    sum[c] += weight * at(c, dx, dy);
                                }
                            }
                            sum.map(|v| v / total)
                        })
                        .collect()
                })
                .collect();
            for (i, v) in rows.into_iter().flatten().enumerate() {
                for c in 0..planes.len().min(3) {
                    planes[c][i] = v[c];
                }
            }
        }
    }
}
