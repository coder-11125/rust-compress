//! Dequantization matrices, described by a handful of numbers each.

use super::entropy::{Bits, corrupt};
use super::tables::LIBRARY;
use rc_core::error::Result;

pub const TABLES: usize = 17;

/// Size in blocks of each table: the narrower and the wider side.
#[rustfmt::skip]
pub const SIZE: [(usize, usize); TABLES] = [
    (1,1),(1,1),(1,1),(1,1),(2,2),(4,4),(1,2),(1,4),(2,4),(1,1),(1,1),(8,8),(4,8),(16,16),(8,16),(32,32),(16,32),
];

/// Distance bands per channel.
type Bands = [Vec<f32>; 3];

pub enum Encoding {
    Library,
    Identity([[f32; 3]; 3]),
    Dct2([[f32; 6]; 3]),
    Dct4([[f32; 2]; 3], Bands),
    Dct4x8([f32; 3], Bands),
    Dct(Bands),
    Corner([[f32; 9]; 3], Bands, Bands),
    /// The step of every coefficient, already multiplied out.
    Raw(Vec<f32>),
}

const TINY: f32 = 1e-8;

pub fn half(br: &mut Bits) -> Result<f32> {
    let bits = br.read(16);
    let (sign, exponent, mantissa) = (bits >> 15, (bits >> 10) & 31, bits & 1023);
    if exponent == 31 {
        return Err(corrupt());
    }
    let magnitude = if exponent == 0 {
        mantissa as f32 / (1 << 24) as f32
    } else {
        f32::from_bits(((exponent + 112) << 23) | (mantissa << 13))
    };
    Ok(if sign == 1 { -magnitude } else { magnitude })
}

fn halves<const N: usize>(br: &mut Bits, scale: f32) -> Result<[[f32; N]; 3]> {
    let mut out = [[0.0; N]; 3];
    for v in out.iter_mut().flatten() {
        let x = half(br)?;
        if x.abs() < TINY {
            return Err(corrupt());
        }
        *v = x * scale;
    }
    Ok(out)
}

fn bands(br: &mut Bits) -> Result<Bands> {
    let count = br.read(4) as usize + 1;
    let mut out: Bands = Default::default();
    for channel in &mut out {
        for _ in 0..count {
            channel.push(half(br)?);
        }
        if channel[0] < TINY {
            return Err(corrupt());
        }
        channel[0] *= 64.0;
    }
    Ok(out)
}

impl Encoding {
    /// Read the description of table `table`, except for a raw one: `None` asks the caller to read it.
    pub fn read(br: &mut Bits, table: usize) -> Result<Option<Encoding>> {
        let mode = br.read(3);
        let single = SIZE[table] == (1, 1);
        if matches!(mode, 1..=5) && !single {
            return Err(corrupt());
        }
        Ok(Some(match mode {
            0 => Encoding::Library,
            1 => Encoding::Identity(halves(br, 64.0)?),
            2 => Encoding::Dct2(halves(br, 64.0)?),
            3 => {
                // The multipliers come first.
                let multipliers = halves(br, 1.0)?;
                Encoding::Dct4(multipliers, bands(br)?)
            }
            4 => {
                let mut multipliers = [0.0; 3];
                for m in &mut multipliers {
                    *m = half(br)?;
                    if m.abs() < TINY {
                        return Err(corrupt());
                    }
                }
                Encoding::Dct4x8(multipliers, bands(br)?)
            }
            5 => {
                let mut weights = [[0.0; 9]; 3];
                for channel in &mut weights {
                    for (i, w) in channel.iter_mut().enumerate() {
                        *w = half(br)?;
                        if i < 6 {
                            *w *= 64.0;
                        }
                    }
                }
                let a = bands(br)?;
                Encoding::Corner(weights, a, bands(br)?)
            }
            6 => Encoding::Dct(bands(br)?),
            _ => return Ok(None),
        }))
    }

    fn library(table: usize) -> Encoding {
        let v = LIBRARY[table];
        let split = |v: &[f32]| -> Bands { std::array::from_fn(|c| v[c * v.len() / 3..][..v.len() / 3].to_vec()) };
        match table {
            1 => Encoding::Identity(std::array::from_fn(|c| std::array::from_fn(|i| v[c * 3 + i]))),
            2 => Encoding::Dct2(std::array::from_fn(|c| std::array::from_fn(|i| v[c * 6 + i]))),
            3 => Encoding::Dct4(std::array::from_fn(|c| std::array::from_fn(|i| v[12 + c * 2 + i])), split(&v[..12])),
            9 => Encoding::Dct4x8([v[12], v[13], v[14]], split(&v[..12])),
            10 => Encoding::Corner(
                std::array::from_fn(|c| std::array::from_fn(|i| v[c * 9 + i])),
                split(&LIBRARY[9][..12]),
                split(&LIBRARY[3][..12]),
            ),
            _ => Encoding::Dct(split(v)),
        }
    }

    /// The step of every coefficient of table `table`, for the three channels one after another.
    pub fn steps(&self, table: usize) -> Result<Vec<f32>> {
        let (rows, cols) = (SIZE[table].0 * 8, SIZE[table].1 * 8);
        let size = rows * cols;
        let mut weights = vec![1.0f32; 3 * size];
        match self {
            Encoding::Library => return Encoding::library(table).steps(table),
            Encoding::Raw(steps) => return Ok(steps.clone()),
            Encoding::Dct(b) => {
                for c in 0..3 {
                    radial(rows, cols, &b[c], &mut weights[c * size..][..size])?;
                }
            }
            Encoding::Identity(id) => {
                for c in 0..3 {
                    let w = &mut weights[c * 64..][..64];
                    w.fill(id[c][0]);
                    (w[1], w[8], w[9]) = (id[c][1], id[c][1], id[c][2]);
                }
            }
            Encoding::Dct2(d) => {
                for c in 0..3 {
                    for (i, w) in weights[c * 64..][..64].iter_mut().enumerate() {
                        let (y, x) = (i / 8, i % 8);
                        *w = d[c][match x.max(y) {
                            0 | 1 => usize::from(x == 1 && y == 1),
                            2 | 3 => 2 + usize::from(x >= 2 && y >= 2),
                            _ => 4 + usize::from(x >= 4 && y >= 4),
                        }];
                    }
                }
            }
            Encoding::Dct4(multipliers, b) => {
                for c in 0..3 {
                    let mut small = [0.0; 16];
                    radial(4, 4, &b[c], &mut small)?;
                    let w = &mut weights[c * 64..][..64];
                    for (i, w) in w.iter_mut().enumerate() {
                        *w = small[i / 16 * 4 + i % 8 / 2];
                    }
                    w[1] /= multipliers[c][0];
                    w[8] /= multipliers[c][0];
                    w[9] /= multipliers[c][1];
                }
            }
            Encoding::Dct4x8(multipliers, b) => {
                for c in 0..3 {
                    let mut small = [0.0; 32];
                    radial(4, 8, &b[c], &mut small)?;
                    let w = &mut weights[c * 64..][..64];
                    for (i, w) in w.iter_mut().enumerate() {
                        *w = small[i / 16 * 8 + i % 8];
                    }
                    w[8] /= multipliers[c];
                }
            }
            Encoding::Corner(own, wide, square) => {
                const FREQUENCIES: [f32; 16] = [
                    0.0,
                    0.0,
                    0.851_777_9,
                    5.377_784_4,
                    0.0,
                    0.0,
                    4.734_748,
                    5.449_245_5,
                    1.659_827,
                    4.0,
                    7.275_749,
                    10.423_227,
                    2.662_932_3,
                    7.630_657_7,
                    8.962_388,
                    12.971_662,
                ];
                const LOW: f32 = 0.851_777_9;
                const SPAN: f32 = 12.971_662 - LOW + 1e-6;
                for c in 0..3 {
                    let mut b = [own[c][5]; 4];
                    for i in 1..4 {
                        b[i] = b[i - 1] * stretch(own[c][i + 5]);
                    }
                    if b.iter().any(|&v| v < TINY) {
                        return Err(corrupt());
                    }
                    let (mut a, mut s) = ([0.0; 32], [0.0; 16]);
                    radial(4, 8, &wide[c], &mut a)?;
                    radial(4, 4, &square[c], &mut s)?;
                    let w = &mut weights[c * 64..][..64];
                    (w[8], w[1], w[16], w[2], w[18]) = (own[c][0], own[c][1], own[c][2], own[c][3], own[c][4]);
                    for y in 0..4 {
                        for x in 0..4 {
                            if x >= 2 || y >= 2 {
                                w[2 * y * 8 + 2 * x] = interpolate(FREQUENCIES[y * 4 + x] - LOW, SPAN, &b);
                            }
                        }
                        for x in 0..8 {
                            if x > 0 || y > 0 {
                                w[(2 * y + 1) * 8 + x] = a[y * 8 + x];
                            }
                        }
                        for x in 0..4 {
                            if x > 0 || y > 0 {
                                w[2 * y * 8 + 2 * x + 1] = s[y * 4 + x];
                            }
                        }
                    }
                }
            }
        }
        if weights.iter().any(|&w| !(TINY..1.0 / TINY).contains(&w)) {
            return Err(corrupt());
        }
        Ok(weights.into_iter().map(|w| 1.0 / w).collect())
    }
}

fn stretch(v: f32) -> f32 {
    if v > 0.0 { 1.0 + v } else { 1.0 / (1.0 - v) }
}

/// Geometric interpolation between `values`, spread evenly over `0..max`.
fn interpolate(position: f32, max: f32, values: &[f32]) -> f32 {
    let scaled = position * (values.len() - 1) as f32 / max;
    let i = (scaled as usize).min(values.len() - 2);
    values[i] * (values[i + 1] / values[i]).powf(scaled - i as f32)
}

/// Weights that depend on the distance from the lowest frequency.
fn radial(rows: usize, cols: usize, relative: &[f32], out: &mut [f32]) -> Result<()> {
    let mut b = vec![relative[0]];
    for &r in &relative[1..] {
        b.push(b[b.len() - 1] * stretch(r));
    }
    if b.iter().any(|&v| v < TINY) {
        return Err(corrupt());
    }
    for (i, w) in out.iter_mut().enumerate() {
        let dy = (i / cols) as f32 / (rows - 1) as f32;
        let dx = (i % cols) as f32 / (cols - 1) as f32;
        *w = if b.len() == 1 {
            b[0]
        } else {
            interpolate((dx * dx + dy * dy).sqrt(), std::f32::consts::SQRT_2 + 1e-6, &b)
        };
    }
    Ok(())
}
