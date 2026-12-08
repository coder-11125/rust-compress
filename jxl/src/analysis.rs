//! Deciding what a lossy frame holds: transform sizes, quantizers, chroma-from-luma, and the quantized coefficients.

use crate::decode::quant::Encoding;
use crate::decode::transform::{Bases, SHAPE, TABLE_OF, layout};
use rayon::prelude::*;
use rc_core::error::Result;

/// The transforms tried: 8x8, 16x16, 32x32, 16x8, 8x16, 32x16 and 16x32.
const DCT8: usize = 0;
const DCT16: usize = 4;
const DCT32: usize = 5;
const TALL16: usize = 6;
const WIDE16: usize = 7;
const TALL32: usize = 10;
const WIDE32: usize = 11;
const USED: [usize; 7] = [DCT8, DCT16, DCT32, TALL16, WIDE16, TALL32, WIDE32];

/// Blocks along a side of the areas decided on their own, and of a chroma-from-luma tile.
const AREA: usize = 4;
const TILE: usize = 8;
/// Marks a block covered by a transform that starts elsewhere.
pub const COVERED: u8 = 128;

/// Constants chosen by measuring size against SSIMULACRA 2 on photographs.
pub struct Tuning {
    /// AC and DC quantizer at distance 1.
    pub ac: f32,
    pub dc: f32,
    /// How strongly busy areas are quantized more coarsely.
    pub masking: f32,
    /// What a bit is worth against a unit of squared error, in quantizer steps.
    pub rate: f32,
    /// AC magnitudes round up only past this fraction.
    pub rounding: f32,
}

pub const TUNING: Tuning = Tuning { ac: 0.6522, dc: 1.8900, masking: 0.1852, rate: 0.1200, rounding: 0.5800 };

/// X (relative to B and Y) quantization tables are scaled by 0.8 to the power of this less 2.
pub const X_QM_SCALE: u32 = 3;
pub const B_QM_SCALE: u32 = 2;

pub struct Analysis {
    /// Size in blocks.
    pub width: usize,
    pub height: usize,
    pub global_scale: u32,
    pub quant_dc: u32,
    /// Per block: the transform that starts there, or the one covering it with `COVERED` set.
    pub strategy: Vec<u8>,
    /// Per block, from 1 to 256.
    pub quant: Vec<i32>,
    /// Per tile: the X and B factors.
    pub from_luma: [Vec<i32>; 2],
    /// Quantized low frequencies of X, Y and B, one per block.
    pub dc: [Vec<i32>; 3],
    /// For each varblock's first block, the coefficients of X, Y and B in storage layout.
    pub ac: Vec<[Vec<i32>; 3]>,
}

struct Tables {
    bases: Bases,
    /// Steps of each used transform's table, three channels one after another.
    steps: Vec<Vec<f32>>,
}

impl Tables {
    fn new() -> Result<Tables> {
        let mut steps = vec![Vec::new(); 27];
        for s in USED {
            steps[s] = Encoding::Library.steps(TABLE_OF[s])?;
        }
        Ok(Tables { bases: Bases::new(), steps })
    }
}

/// The three planes being coded, `width` by `height` samples.
struct Source<'a> {
    planes: &'a [Vec<f32>; 3],
    width: usize,
    height: usize,
}

impl Source<'_> {
    /// Coefficients of channel `c` for a `strategy` transform at block (`bx`, `by`), in storage layout.
    fn transform(&self, tables: &Tables, strategy: usize, c: usize, bx: usize, by: usize) -> Vec<f32> {
        let (rows, cols) = (SHAPE[strategy].0 * 8, SHAPE[strategy].1 * 8);
        // Edges are extended to whole blocks.
        let block: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let x = (bx * 8 + i % cols).min(self.width - 1);
                let y = (by * 8 + i / cols).min(self.height - 1);
                self.planes[c][y * self.width + x]
            })
            .collect();
        tables.bases.forward(&block, rows, cols)
    }
}

/// AC steps of one channel of a varblock.
fn steps(tables: &Tables, strategy: usize, c: usize) -> &[f32] {
    let size = SHAPE[strategy].0 * SHAPE[strategy].1 * 64;
    &tables.steps[strategy][c * size..][..size]
}

/// Whether position `i` of a varblock's coefficients is one of the low frequencies, which the DC image carries.
fn is_low(strategy: usize, i: usize) -> bool {
    let (rows, cols) = layout(strategy);
    i % (cols * 8) < cols && i / (cols * 8) < rows
}

fn quantize(v: f32, rounding: f32) -> i32 {
    let magnitude = (v.abs() + 1.0 - rounding).floor().min(30000.0);
    magnitude.copysign(v) as i32
}

/// What a decoder makes of a quantized value.
fn restored(q: i32, c: usize) -> f32 {
    const ONE: [f32; 3] = [1.0 - 0.054_650_074, 1.0 - 0.070_054_5, 1.0 - 0.049_935_103];
    match q {
        0 => 0.0,
        1 => ONE[c],
        -1 => -ONE[c],
        _ => q as f32 - 0.145 / q as f32,
    }
}

/// The quantizer's divisor for channel `c`: a coefficient over `step * scale` is the value to round.
fn channel_scale(global_scale: u32, quant: i32, c: usize) -> f32 {
    let x = 0.8f32.powi(X_QM_SCALE as i32 - 2);
    let b = 0.8f32.powi(B_QM_SCALE as i32 - 2);
    65536.0 / global_scale as f32 / quant as f32 * [x, 1.0, b][c]
}

/// A rough price of coding one varblock: bits, plus the error left behind.
fn price(
    tables: &Tables,
    source: &Source,
    strategy: usize,
    bx: usize,
    by: usize,
    global_scale: u32,
    quant: i32,
) -> f32 {
    let mut total = 0.0;
    let mut luma = Vec::new();
    for c in [1, 0, 2] {
        let mut coefficients = source.transform(tables, strategy, c, bx, by);
        // B mostly follows Y.
        if c == 2 {
            coefficients.iter_mut().zip(&luma).for_each(|(b, y)| *b -= y);
        }
        let scale = channel_scale(global_scale, quant, c);
        let (mut bits, mut error, mut nonzeros) = (0.0f32, 0.0f32, 0u32);
        for (i, (&v, &step)) in coefficients.iter().zip(steps(tables, strategy, c)).enumerate() {
            if is_low(strategy, i) {
                continue;
            }
            let v = v / (step * scale);
            let q = quantize(v, TUNING.rounding);
            if q != 0 {
                nonzeros += 1;
                bits += 2.0 + 2.0 * (q.unsigned_abs() as f32).log2();
            }
            error += (v - restored(q, c)).powi(2);
        }
        total += error + (bits + 2.0 * (1.0 + nonzeros as f32).log2() + 1.0) / TUNING.rate;
        if c == 1 {
            luma = coefficients;
        }
    }
    total
}

/// Choose the transforms of the area of blocks at (`ax`, `ay`).
fn choose(
    tables: &Tables,
    source: &Source,
    (bw, bh): (usize, usize),
    (ax, ay): (usize, usize),
    global_scale: u32,
    quant: &[i32],
) -> Vec<(usize, usize, usize)> {
    let fits = |s: usize, x: usize, y: usize| x + SHAPE[s].1 <= bw && y + SHAPE[s].0 <= bh;
    let cost = |s: usize, x: usize, y: usize| {
        let q = mean_quant(quant, bw, s, x, y);
        price(tables, source, s, x, y, global_scale, q)
    };
    // The cheapest way to fill the 2x2 blocks at (x, y).
    let quarter = |x: usize, y: usize| -> (f32, Vec<(usize, usize, usize)>) {
        let mut singles = (0.0, Vec::new());
        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            if x + dx < bw && y + dy < bh {
                singles.0 += cost(DCT8, x + dx, y + dy);
                singles.1.push((DCT8, x + dx, y + dy));
            }
        }
        let mut best = singles;
        for (s, places) in [(DCT16, &[(0, 0)][..]), (TALL16, &[(0, 0), (1, 0)]), (WIDE16, &[(0, 0), (0, 1)])] {
            if places.iter().all(|&(dx, dy)| fits(s, x + dx, y + dy)) && fits(DCT16, x, y) {
                let total: f32 = places.iter().map(|&(dx, dy)| cost(s, x + dx, y + dy)).sum();
                if total < best.0 {
                    best = (total, places.iter().map(|&(dx, dy)| (s, x + dx, y + dy)).collect());
                }
            }
        }
        best
    };
    let mut best = (0.0, Vec::new());
    for (dx, dy) in [(0, 0), (2, 0), (0, 2), (2, 2)] {
        if ax + dx < bw && ay + dy < bh {
            let (c, mut blocks) = quarter(ax + dx, ay + dy);
            best.0 += c;
            best.1.append(&mut blocks);
        }
    }
    if fits(DCT32, ax, ay) {
        for (s, places) in [(DCT32, &[(0, 0)][..]), (TALL32, &[(0, 0), (2, 0)]), (WIDE32, &[(0, 0), (0, 2)])] {
            let total: f32 = places.iter().map(|&(dx, dy)| cost(s, ax + dx, ay + dy)).sum();
            if total < best.0 {
                best = (total, places.iter().map(|&(dx, dy)| (s, ax + dx, ay + dy)).collect());
            }
        }
    }
    best.1
}

fn mean_quant(quant: &[i32], bw: usize, strategy: usize, x: usize, y: usize) -> i32 {
    let (rows, cols) = SHAPE[strategy];
    let sum: i32 = (0..rows * cols).map(|i| quant[(y + i / cols) * bw + x + i % cols]).sum();
    (sum + (rows * cols) as i32 / 2) / (rows * cols) as i32
}

/// A quantizer for each block: coarser where there is already a lot going on to hide errors.
fn adaptive(source: &Source, bw: usize, bh: usize) -> Vec<i32> {
    let (w, h) = (source.width, source.height);
    let y = &source.planes[1];
    let activity: Vec<f32> = (0..bw * bh)
        .into_par_iter()
        .map(|b| {
            let mut sum = 0.0;
            for dy in 0..8 {
                for dx in 0..8 {
                    let (px, py) = ((b % bw * 8 + dx).min(w - 1), (b / bw * 8 + dy).min(h - 1));
                    let v = y[py * w + px];
                    sum += (v - y[py * w + px.saturating_sub(1)]).abs() + (v - y[py.saturating_sub(1) * w + px]).abs();
                }
            }
            (sum / 128.0 + 0.002).ln()
        })
        .collect();
    let mean = activity.iter().sum::<f32>() / activity.len() as f32;
    activity.iter().map(|a| (32.0 * (-(a - mean) * TUNING.masking).exp().clamp(0.6, 1.7)).round() as i32).collect()
}

/// Choose everything for a frame of `width` by `height` samples at the visual distance `distance`.
pub fn analyse(planes: &[Vec<f32>; 3], width: usize, height: usize, distance: f32) -> Result<Analysis> {
    let tables = Tables::new()?;
    let source = Source { planes, width, height };
    let (bw, bh) = (width.div_ceil(8), height.div_ceil(8));
    // A typical block gets a quantizer of 32.
    let global_scale = ((65536.0 * TUNING.ac / distance / 32.0).round() as u32).clamp(1, 32768);
    let quant_dc = ((65536.0 * TUNING.dc / distance / global_scale as f32).round() as u32).clamp(1, 65536);
    let wanted = adaptive(&source, bw, bh);

    let areas: Vec<(usize, usize)> =
        (0..bh).step_by(AREA).flat_map(|y| (0..bw).step_by(AREA).map(move |x| (x, y))).collect();
    let chosen: Vec<(usize, usize, usize)> =
        areas.par_iter().flat_map_iter(|&at| choose(&tables, &source, (bw, bh), at, global_scale, &wanted)).collect();
    let mut strategy = vec![0u8; bw * bh];
    let mut quant = wanted.clone();
    for &(s, x, y) in &chosen {
        let q = mean_quant(&wanted, bw, s, x, y).clamp(1, 256);
        for i in 0..SHAPE[s].0 * SHAPE[s].1 {
            let at = (y + i / SHAPE[s].1) * bw + x + i % SHAPE[s].1;
            strategy[at] = s as u8 | if i > 0 { COVERED } else { 0 };
            quant[at] = q;
        }
    }

    // Transform, then quantize Y, which the other two are predicted from.
    let dc_inverse = 65536.0 / global_scale as f32 / quant_dc as f32;
    let dc_steps = [1.0 / 4096.0, 1.0 / 512.0, 1.0 / 256.0].map(|q: f32| q * dc_inverse);
    struct Block {
        at: usize,
        strategy: usize,
        coefficients: [Vec<f32>; 3],
        luma: Vec<i32>,
        /// Y as a decoder will have it.
        restored: Vec<f32>,
    }
    let blocks: Vec<Block> = chosen
        .par_iter()
        .map(|&(s, x, y)| {
            let coefficients: [Vec<f32>; 3] = std::array::from_fn(|c| source.transform(&tables, s, c, x, y));
            let scale = channel_scale(global_scale, quant[y * bw + x], 1);
            let mut luma = vec![0; coefficients[1].len()];
            let mut back = vec![0.0; coefficients[1].len()];
            for (i, (&v, &step)) in coefficients[1].iter().zip(steps(&tables, s, 1)).enumerate() {
                if !is_low(s, i) {
                    luma[i] = quantize(v / (step * scale), TUNING.rounding);
                    back[i] = restored(luma[i], 1) * step * scale;
                }
            }
            Block { at: y * bw + x, strategy: s, coefficients, luma, restored: back }
        })
        .collect();

    // The least-squares factor of X and B on Y in each tile.
    let (tw, th) = (bw.div_ceil(TILE), bh.div_ceil(TILE));
    let tile_of = |at: usize| at / bw / TILE * tw + at % bw / TILE;
    let mut sums = vec![[(0.0f64, 0.0f64); 2]; tw * th];
    for block in &blocks {
        let tile = &mut sums[tile_of(block.at)];
        for (k, c) in [0, 2].into_iter().enumerate() {
            let base = [0.0, 1.0][k];
            for (i, (&v, &step)) in block.coefficients[c].iter().zip(steps(&tables, block.strategy, c)).enumerate() {
                if is_low(block.strategy, i) {
                    continue;
                }
                let weight = f64::from(1.0 / (step * step));
                let y = f64::from(block.restored[i]);
                tile[k].0 += weight * y * (f64::from(v) - base * y);
                tile[k].1 += weight * y * y;
            }
        }
    }
    let from_luma: [Vec<i32>; 2] = std::array::from_fn(|k| {
        sums.iter()
            .map(|t| if t[k].1 > 0.0 { (84.0 * t[k].0 / t[k].1).round().clamp(-128.0, 127.0) as i32 } else { 0 })
            .collect()
    });

    let mut dc: [Vec<i32>; 3] = std::array::from_fn(|_| vec![0; bw * bh]);
    let mut ac: Vec<[Vec<i32>; 3]> = vec![Default::default(); bw * bh];
    // A varblock's position and transform, the DC values of its blocks, and its quantized AC.
    type Finished = (usize, usize, [Vec<f32>; 3], [Vec<i32>; 3]);
    let finished: Vec<Finished> = blocks
        .into_par_iter()
        .map(|block| {
            let Block { at, strategy: s, coefficients, luma, restored: back } = block;
            let (x, y) = (at % bw, at / bw);
            let low: [Vec<f32>; 3] = std::array::from_fn(|c| tables.bases.low_to_dc(s, &coefficients[c]));
            let tile = tile_of(y * bw + x);
            let mut values: [Vec<i32>; 3] = [Vec::new(), luma, Vec::new()];
            for (k, c) in [0, 2].into_iter().enumerate() {
                let factor = [0.0, 1.0][k] + from_luma[k][tile] as f32 / 84.0;
                let scale = channel_scale(global_scale, quant[at], c);
                values[c] = coefficients[c]
                    .iter()
                    .zip(steps(&tables, s, c))
                    .enumerate()
                    .map(|(i, (&v, &step))| {
                        if is_low(s, i) {
                            0
                        } else {
                            quantize((v - factor * back[i]) / (step * scale), TUNING.rounding)
                        }
                    })
                    .collect();
            }
            (at, s, low, values)
        })
        .collect();
    for (at, s, low, values) in finished {
        let (rows, cols) = SHAPE[s];
        for i in 0..rows * cols {
            let b = at + i / cols * bw + i % cols;
            let luma = (low[1][i] / dc_steps[1]).round();
            dc[1][b] = luma as i32;
            // A decoder adds Y to B, and nothing to X.
            dc[0][b] = (low[0][i] / dc_steps[0]).round() as i32;
            dc[2][b] = ((low[2][i] - luma * dc_steps[1]) / dc_steps[2]).round() as i32;
        }
        ac[at] = values;
    }

    Ok(Analysis { width: bw, height: bh, global_scale, quant_dc, strategy, quant, from_luma, dc, ac })
}
