//! Synthetic grain, generated the same way by every decoder.

use super::entropy::{Bits, corrupt};
use super::features::Frame;
use super::filters::mirror;
use rayon::prelude::*;
use rc_core::error::Result;

/// How strong the noise is at eight brightness levels.
pub struct Noise([f32; 8]);

fn split_mix(z: u64) -> u64 {
    let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Eight xorshift128+ generators side by side.
struct Generator {
    a: [u64; 8],
    b: [u64; 8],
}

impl Generator {
    fn new(high: [u64; 2], low: [u64; 2]) -> Generator {
        let seed = |i: usize| split_mix(((high[i] << 32).wrapping_add(low[i])).wrapping_add(0x9E37_79B9_7F4A_7C15));
        let chain = |first: u64| {
            let mut v = [first; 8];
            for i in 1..8 {
                v[i] = split_mix(v[i - 1]);
            }
            v
        };
        Generator { a: chain(seed(0)), b: chain(seed(1)) }
    }

    /// Sixteen values from 1 to 2.
    fn batch(&mut self) -> [f32; 16] {
        let mut out = [0.0; 16];
        for i in 0..8 {
            let (mut s1, s0) = (self.a[i], self.b[i]);
            let bits = s1.wrapping_add(s0);
            self.a[i] = s0;
            s1 ^= s1 << 23;
            self.b[i] = s1 ^ s0 ^ (s1 >> 18) ^ (s0 >> 5);
            for (k, half) in [bits as u32, (bits >> 32) as u32].into_iter().enumerate() {
                out[2 * i + k] = f32::from_bits((half >> 9) | 0x3F80_0000);
            }
        }
        out
    }
}

impl Noise {
    pub fn read(br: &mut Bits) -> Noise {
        Noise(std::array::from_fn(|_| br.read(10) as f32 / 1024.0))
    }

    /// Add noise to an XYB frame. `frames` counts the visible frames so far and the hidden ones since, and the random
    /// values come in tiles of `tile` pixels a side.
    pub fn add(&self, frame: &mut Frame, frames: (u64, u64), tile: usize, correlation: (f32, f32)) -> Result<()> {
        if frame.colours != 3 {
            return Err(corrupt());
        }
        if self.0.iter().all(|&v| v == 0.0) {
            return Ok(());
        }
        let (width, height) = (frame.width, frame.height);
        let mut random: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0; width * height]);
        for y0 in (0..height).step_by(tile) {
            for x0 in (0..width).step_by(tile) {
                let mut generator = Generator::new([frames.0, x0 as u64], [frames.1, y0 as u64]);
                for plane in &mut random {
                    for y in y0..(y0 + tile).min(height) {
                        let row = &mut plane[y * width + x0..y * width + (x0 + tile).min(width)];
                        for part in row.chunks_mut(16) {
                            part.copy_from_slice(&generator.batch()[..part.len()]);
                        }
                    }
                }
            }
        }
        // Remove the low frequencies, so that what is left looks like grain.
        let sharpened = random.map(|source| {
            let mut out = vec![0.0; width * height];
            out.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
                for (x, v) in row.iter_mut().enumerate() {
                    let mut around = 0.0;
                    for dy in -2..=2 {
                        let line = mirror(y as isize + dy, height) * width;
                        for dx in -2..=2 {
                            around += source[line + mirror(x as isize + dx, width)];
                        }
                    }
                    let centre = source[y * width + x];
                    *v = (around - centre) * 0.16 - centre * 3.84;
                }
            });
            out
        });
        let strength = |v: f32| {
            let scaled = (v * 6.0).max(0.0);
            let (i, t) = if scaled >= 7.0 { (6, 1.0) } else { (scaled as usize, scaled.fract()) };
            (self.0[i] + (self.0[i + 1] - self.0[i]) * t).clamp(0.0, 1.0)
        };
        let [x, y, b, ..] = &mut frame.planes[..] else { return Err(corrupt()) };
        for i in 0..width * height {
            let (red, green) = (strength((y[i] + x[i]) * 0.5), strength((y[i] - x[i]) * 0.5));
            let [own_red, own_green, shared] = [0, 1, 2].map(|c| sharpened[c][i] * 0.22);
            let red = red * (own_red / 128.0 + shared * (127.0 / 128.0));
            let green = green * (own_green / 128.0 + shared * (127.0 / 128.0));
            let both = red + green;
            x[i] += correlation.0 * both + red - green;
            y[i] += both;
            b[i] += correlation.1 * both;
        }
        Ok(())
    }
}
