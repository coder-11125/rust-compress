//! The block transforms: their shapes, coefficient orders, and the way back to samples.

use super::tables::AFV_BASIS;

pub const STRATEGIES: usize = 27;
pub const ORDERS: usize = 13;

/// Size in blocks (rows, columns) of each strategy.
#[rustfmt::skip]
pub const SHAPE: [(usize, usize); STRATEGIES] = [
    (1,1),(1,1),(1,1),(1,1),(2,2),(4,4),(2,1),(1,2),(4,1),(1,4),(4,2),(2,4),(1,1),(1,1),(1,1),(1,1),(1,1),(1,1),
    (8,8),(8,4),(4,8),(16,16),(16,8),(8,16),(32,32),(32,16),(16,32),
];

/// Which of the shared coefficient orders each strategy uses.
pub const ORDER_OF: [usize; STRATEGIES] =
    [0, 1, 1, 1, 2, 3, 4, 4, 5, 5, 6, 6, 1, 1, 1, 1, 1, 1, 7, 8, 8, 9, 10, 10, 11, 12, 12];

/// Which quantization table each strategy uses.
pub const TABLE_OF: [usize; STRATEGIES] =
    [0, 1, 2, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 10, 10, 11, 12, 12, 13, 14, 14, 15, 16, 16];

/// Coefficients are stored wider than tall: (rows, columns) in blocks.
pub fn layout(strategy: usize) -> (usize, usize) {
    let (r, c) = SHAPE[strategy];
    (r.min(c), r.max(c))
}

/// The default coding order: the low frequencies kept from the DC image first, then a zigzag.
pub fn natural_order(strategy: usize) -> Vec<u32> {
    let (cy, cx) = layout(strategy);
    let ratio = cx / cy;
    let side = cx * 8;
    let mut out = vec![0u32; cx * cy * 64];
    let mut next = cx * cy;
    let diagonals = (0..side).chain((0..side - 1).rev());
    for (n, i) in diagonals.enumerate() {
        let second = n >= side;
        for j in 0..=i {
            let (mut x, mut y) = if second { (side - 1 - (i - j), side - 1 - j) } else { (j, i - j) };
            if i % 2 == 1 {
                std::mem::swap(&mut x, &mut y);
            }
            if y % ratio != 0 {
                continue;
            }
            let y = y / ratio;
            let k = if !second && x < cx && y < cy {
                y * cx + x
            } else {
                next += 1;
                next - 1
            };
            out[k] = (y * side + x) as u32;
        }
    }
    out
}

/// `basis[k * n + x]`, scaled so that the first coefficient is the mean.
pub struct Bases([Vec<f32>; 9]);

impl Bases {
    pub fn new() -> Bases {
        Bases(std::array::from_fn(|log| {
            let n = 1usize << log;
            let value = |i: usize| {
                let (k, x) = (i / n, i % n);
                let scale = if k == 0 { 1.0 } else { std::f64::consts::SQRT_2 };
                (scale * (std::f64::consts::PI * (k * (2 * x + 1)) as f64 / (2 * n) as f64).cos()) as f32
            };
            (0..n * n).map(value).collect()
        }))
    }

    fn of(&self, n: usize) -> &[f32] {
        &self.0[n.trailing_zeros() as usize]
    }

    /// Inverse DCT of `rows` by `cols` samples from coefficients in storage layout (wider than tall).
    fn inverse(&self, coef: &[f32], rows: usize, cols: usize, out: &mut [f32], stride: usize) {
        let (down, across) = (self.of(rows), self.of(cols));
        // By vertical then horizontal frequency.
        let at = |v: usize, u: usize| if rows < cols { coef[v * cols + u] } else { coef[u * rows + v] };
        let mut mid = vec![0.0f32; rows * cols];
        for v in 0..rows {
            for u in 0..cols {
                let c = at(v, u);
                if c == 0.0 {
                    continue;
                }
                for (m, &b) in mid[v * cols..][..cols].iter_mut().zip(&across[u * cols..][..cols]) {
                    *m += c * b;
                }
            }
        }
        for y in 0..rows {
            let line = &mut out[y * stride..][..cols];
            line.fill(0.0);
            for v in 0..rows {
                let b = down[v * rows + y];
                for (o, &m) in line.iter_mut().zip(&mid[v * cols..][..cols]) {
                    *o += b * m;
                }
            }
        }
    }

    /// Turn the coefficients of one varblock into samples.
    pub fn samples(&self, strategy: usize, coef: &[f32], out: &mut [f32], stride: usize) {
        let (rows, cols) = (SHAPE[strategy].0 * 8, SHAPE[strategy].1 * 8);
        match strategy {
            // Single samples around a per-quadrant average.
            1 => {
                let dcs = hadamard(coef);
                for q in 0..4 {
                    let (y, x) = (q / 2, q % 2);
                    let at = |iy: usize, ix: usize| coef[(y + iy * 2) * 8 + x + ix * 2];
                    let rest: f32 = (1..16).map(|i| at(i / 4, i % 4)).sum();
                    let base = dcs[q] - rest / 16.0;
                    let corner = (y * 4) * stride + x * 4;
                    for i in 0..16 {
                        out[corner + i / 4 * stride + i % 4] = at(i / 4, i % 4) + base;
                    }
                    out[corner + stride + 1] = base;
                    out[corner] = at(1, 1) + base;
                }
            }
            // Three levels of 2x2 transforms.
            2 => {
                let mut b: [f32; 64] = std::array::from_fn(|i| coef[i]);
                for half in [1, 2, 4] {
                    let mut t = b;
                    for y in 0..half {
                        for x in 0..half {
                            let c = [
                                b[y * 8 + x],
                                b[y * 8 + half + x],
                                b[(y + half) * 8 + x],
                                b[(y + half) * 8 + half + x],
                            ];
                            let r = hadamard4(c);
                            for (q, &v) in r.iter().enumerate() {
                                t[(y * 2 + q / 2) * 8 + x * 2 + q % 2] = v;
                            }
                        }
                    }
                    b = t;
                }
                for y in 0..8 {
                    out[y * stride..][..8].copy_from_slice(&b[y * 8..][..8]);
                }
            }
            // Four 4x4 transforms.
            3 => {
                let dcs = hadamard(coef);
                for q in 0..4 {
                    let (y, x) = (q / 2, q % 2);
                    let mut block: [f32; 16] = std::array::from_fn(|i| coef[(y + i / 4 * 2) * 8 + x + i % 4 * 2]);
                    block[0] = dcs[q];
                    self.inverse(&block, 4, 4, &mut out[y * 4 * stride + x * 4..], stride);
                }
            }
            // Two halves: 4 rows of 8 each (12), or 8 rows of 4 side by side (13).
            12 | 13 => {
                let dcs = [coef[0] + coef[8], coef[0] - coef[8]];
                for half in 0..2 {
                    let mut block: [f32; 32] = std::array::from_fn(|i| coef[(half + i / 8 * 2) * 8 + i % 8]);
                    block[0] = dcs[half];
                    if strategy == 12 {
                        self.inverse(&block, 4, 8, &mut out[half * 4 * stride..], stride);
                    } else {
                        self.inverse(&block, 8, 4, &mut out[half * 4..], stride);
                    }
                }
            }
            14..=17 => self.corner(strategy - 14, coef, out, stride),
            _ => self.inverse(coef, rows, cols, out, stride),
        }
    }

    /// A 4x4 corner with its own basis, a 4x4 DCT beside it and a 4x8 DCT for the other half.
    fn corner(&self, kind: usize, coef: &[f32], out: &mut [f32], stride: usize) {
        let (fx, fy) = (kind & 1, kind / 2);
        let (a, b, c) = (coef[0], coef[1], coef[8]);
        let mut block: [f32; 16] = std::array::from_fn(|i| coef[i / 4 * 16 + i % 4 * 2]);
        block[0] = (a + c + b) * 4.0;
        for iy in 0..4 {
            for ix in 0..4 {
                let y = if fy == 1 { 3 - iy } else { iy };
                let x = if fx == 1 { 3 - ix } else { ix };
                out[(iy + fy * 4) * stride + fx * 4 + ix] = (0..16).map(|k| block[k] * AFV_BASIS[k][y * 4 + x]).sum();
            }
        }
        let mut block: [f32; 16] = std::array::from_fn(|i| coef[i / 4 * 16 + i % 4 * 2 + 1]);
        block[0] = a + c - b;
        self.inverse(&block, 4, 4, &mut out[fy * 4 * stride + if fx == 1 { 0 } else { 4 }..], stride);
        let mut block: [f32; 32] = std::array::from_fn(|i| coef[(1 + i / 8 * 2) * 8 + i % 8]);
        block[0] = a - c;
        self.inverse(&block, 4, 8, &mut out[(if fy == 1 { 0 } else { 4 }) * stride..], stride);
    }

    /// Forward DCT of `rows` by `cols` samples into storage layout.
    pub fn forward(&self, samples: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let (down, across) = (self.of(rows), self.of(cols));
        let mut mid = vec![0.0f32; rows * cols];
        for y in 0..rows {
            for u in 0..cols {
                let line = samples[y * cols..][..cols].iter().zip(&across[u * cols..][..cols]);
                mid[y * cols + u] = line.map(|(s, b)| s * b).sum::<f32>() / cols as f32;
            }
        }
        let mut out = vec![0.0f32; rows * cols];
        for v in 0..rows {
            for u in 0..cols {
                let sum: f32 = (0..rows).map(|y| mid[y * cols + u] * down[v * rows + y]).sum();
                let at = if rows < cols { v * cols + u } else { u * rows + v };
                out[at] = sum / rows as f32;
            }
        }
        out
    }

    /// The DC values, row by row, of the blocks a varblock covers: the inverse of `lowest_frequencies`.
    pub fn low_to_dc(&self, strategy: usize, coef: &[f32]) -> Vec<f32> {
        let (rows, cols) = SHAPE[strategy];
        if rows * cols == 1 {
            return vec![coef[0]];
        }
        let (down, across) = (self.of(rows), self.of(cols));
        let (_, stored_cols) = layout(strategy);
        let mut out = vec![0.0; rows * cols];
        for v in 0..rows {
            for u in 0..cols {
                let (r, c) = if rows < cols { (v, u) } else { (u, v) };
                let value = coef[r * stored_cols * 8 + c] * kept(v, rows) * kept(u, cols);
                for (i, o) in out.iter_mut().enumerate() {
                    *o += value * down[v * rows + i / cols] * across[u * cols + i % cols];
                }
            }
        }
        out
    }

    /// The lowest frequencies of a varblock, from the DC values of the blocks it covers.
    pub fn lowest_frequencies(&self, strategy: usize, dc: &[f32], dc_stride: usize, coef: &mut [f32]) {
        let (rows, cols) = SHAPE[strategy];
        if rows * cols == 1 {
            coef[0] = dc[0];
            return;
        }
        let (down, across) = (self.of(rows), self.of(cols));
        let (_, stored_cols) = layout(strategy);
        for v in 0..rows {
            for u in 0..cols {
                let mut sum = 0.0;
                for y in 0..rows {
                    for x in 0..cols {
                        sum += dc[y * dc_stride + x] * down[v * rows + y] * across[u * cols + x];
                    }
                }
                let value = sum / (rows * cols) as f32 / (kept(v, rows) * kept(u, cols));
                let (r, c) = if rows < cols { (v, u) } else { (u, v) };
                coef[r * stored_cols * 8 + c] = value;
            }
        }
    }
}

/// What averaging 8 samples does to frequency `k` of an 8n-point transform.
fn kept(k: usize, n: usize) -> f32 {
    let a = std::f64::consts::PI * k as f64 / (16 * n) as f64;
    (a.cos() * (2.0 * a).cos() * (4.0 * a).cos()) as f32
}

fn hadamard4([a, b, c, d]: [f32; 4]) -> [f32; 4] {
    [a + b + c + d, a + b - c - d, a - b + c - d, a - b - c + d]
}

fn hadamard(coef: &[f32]) -> [f32; 4] {
    hadamard4([coef[0], coef[1], coef[8], coef[9]])
}
