//! CMYK pictures: ink amounts to sRGB, through the profile's device-to-PCS table when it has one.
//!
//! A JPEG XL file with a black channel holds cyan, magenta and yellow as its colour channels and black as an extra one,
//! all as the device values of an embedded CMYK profile (0 is no ink).

use super::profile::sampled_curve;

/// Interpolate in a table of samples spread evenly over 0 to 1.
fn lookup(table: &[f32], v: f32) -> f32 {
    let at = v.clamp(0.0, 1.0) * (table.len() - 1) as f32;
    let i = (at as usize).min(table.len() - 2);
    table[i] + (table[i + 1] - table[i]) * (at - i as f32)
}

fn be16(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes(b.get(at..at + 2)?.try_into().ok()?))
}

fn be32(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

fn s15(b: &[u8], at: usize) -> Option<f32> {
    Some(be32(b, at)? as i32 as f32 / 65536.0)
}

/// The most nodes a table may have.
const MAX_NODES: usize = 1 << 24;

/// A profile's CMYK to PCS conversion.
struct Table {
    inputs: [Vec<f32>; 4],
    grid: [usize; 4],
    /// Three values per node, 0 to 1, the first input varying slowest.
    nodes: Vec<f32>,
    /// Then, for `mAB` tables: curves, and a matrix with its offsets.
    middle: Option<([Vec<f32>; 3], [f32; 12])>,
    outputs: [Vec<f32>; 3],
    lab: bool,
    /// Whether the PCS is coded as in version 2 profiles' 16-bit tables.
    legacy: bool,
}

/// The conversion from CMYK to sRGB: through the profile's table, or plain arithmetic when it has none.
pub struct Cmyk(Option<Box<Table>>);

/// The `n` curves of an `mAB` section, which follow one another each padded to four bytes.
fn curves<const N: usize>(b: &[u8], mut at: usize) -> Option<[Vec<f32>; N]> {
    let mut out = Vec::with_capacity(N);
    for _ in 0..N {
        let t = b.get(at..)?;
        let size = match t.get(..4)? {
            b"curv" => 12 + 2 * be32(t, 8)? as usize,
            b"para" => 12 + 4 * [1, 3, 4, 5, 7].get(usize::from(be16(t, 8)?))?,
            _ => return None,
        };
        out.push(sampled_curve(t.get(..size)?)?);
        at += size.next_multiple_of(4);
    }
    out.try_into().ok()
}

impl Cmyk {
    pub fn new(icc: &[u8]) -> Cmyk {
        Cmyk(Table::read(icc).map(Box::new))
    }

    /// For a black channel without a profile to say what the inks are.
    pub fn plain() -> Cmyk {
        Cmyk(None)
    }

    /// sRGB from 0 to 1 for ink amounts from 0 to 1.
    pub fn to_srgb(&self, ink: [f32; 4]) -> [f32; 3] {
        match &self.0 {
            None => {
                let light = 1.0 - ink[3].clamp(0.0, 1.0);
                std::array::from_fn(|c| (1.0 - ink[c].clamp(0.0, 1.0)) * light)
            }
            Some(t) => t.to_srgb(ink),
        }
    }
}

impl Table {
    fn read(icc: &[u8]) -> Option<Table> {
        if icc.get(16..20)? != b"CMYK" {
            return None;
        }
        let lab = match icc.get(20..24)? {
            b"Lab " => true,
            b"XYZ " => false,
            _ => return None,
        };
        let count = be32(icc, 128)?.min(1024) as usize;
        // The perceptual table, or failing that the colorimetric ones.
        let find = |name: &[u8; 4]| {
            let e = (0..count).map(|i| 132 + 12 * i).find(|&e| icc.get(e..e + 4) == Some(name))?;
            let (offset, size) = (be32(icc, e + 4)? as usize, be32(icc, e + 8)? as usize);
            icc.get(offset..offset.checked_add(size)?)
        };
        let tag = find(b"A2B0").or_else(|| find(b"A2B1"))?;
        match tag.get(..4)? {
            b"mft1" => Table::lut(tag, 1, lab),
            b"mft2" => Table::lut(tag, 2, lab),
            b"mAB " => Table::lut_a_to_b(tag, lab),
            _ => None,
        }
    }

    /// The 8-bit (`mft1`) and 16-bit (`mft2`) tables.
    fn lut(t: &[u8], bytes: usize, lab: bool) -> Option<Table> {
        if *t.get(8)? != 4 || *t.get(9)? != 3 {
            return None;
        }
        let g = usize::from(*t.get(10)?);
        let (n_in, n_out, start) =
            if bytes == 1 { (256, 256, 48) } else { (be16(t, 48)? as usize, be16(t, 50)? as usize, 52) };
        if g < 2 || n_in < 2 || n_out < 2 {
            return None;
        }
        let sample = |at: usize| -> Option<f32> {
            Some(if bytes == 1 { f32::from(*t.get(at)?) / 255.0 } else { f32::from(be16(t, at)?) / 65535.0 })
        };
        let table = |at: usize, n: usize| (0..n).map(|i| sample(at + bytes * i)).collect::<Option<Vec<f32>>>();
        let inputs: [Vec<f32>; 4] = std::array::from_fn(|i| table(start + bytes * n_in * i, n_in).unwrap_or_default());
        let clut = start + bytes * n_in * 4;
        let nodes = g.checked_pow(4).filter(|&n| n <= MAX_NODES)?;
        let nodes = (0..nodes * 3).map(|i| sample(clut + bytes * i)).collect::<Option<Vec<f32>>>()?;
        let out = clut + bytes * g.pow(4) * 3;
        let outputs: [Vec<f32>; 3] = std::array::from_fn(|i| table(out + bytes * n_out * i, n_out).unwrap_or_default());
        if inputs.iter().chain(&outputs).any(Vec::is_empty) {
            return None;
        }
        Some(Table { inputs, grid: [g; 4], nodes, middle: None, outputs, lab, legacy: bytes == 2 })
    }

    /// The `mAB` tables of version 4: curves, a table, curves, a matrix, curves.
    fn lut_a_to_b(t: &[u8], lab: bool) -> Option<Table> {
        if *t.get(8)? != 4 || *t.get(9)? != 3 {
            return None;
        }
        let offset = |at: usize| be32(t, at).map(|v| v as usize);
        let (b, matrix, m, clut, a) = (offset(12)?, offset(16)?, offset(20)?, offset(24)?, offset(28)?);
        if b == 0 || clut == 0 || a == 0 {
            return None;
        }
        let inputs = curves::<4>(t, a)?;
        let outputs = curves::<3>(t, b)?;
        let mut grid = [0usize; 4];
        for (i, g) in grid.iter_mut().enumerate() {
            *g = usize::from(*t.get(clut + i)?);
        }
        let total = grid.iter().try_fold(1usize, |n, &g| n.checked_mul(g))?;
        if grid.iter().any(|&g| g < 2) || total > MAX_NODES {
            return None;
        }
        let bytes = usize::from(*t.get(clut + 16)?);
        let sample = |at: usize| -> Option<f32> {
            match bytes {
                1 => Some(f32::from(*t.get(at)?) / 255.0),
                2 => Some(f32::from(be16(t, at)?) / 65535.0),
                _ => None,
            }
        };
        let nodes = (0..total * 3).map(|i| sample(clut + 20 + bytes * i)).collect::<Option<Vec<f32>>>()?;
        let middle = if m != 0 && matrix != 0 {
            let values: Vec<f32> = (0..12).map(|i| s15(t, matrix + 4 * i)).collect::<Option<_>>()?;
            Some((curves::<3>(t, m)?, values.try_into().ok()?))
        } else {
            None
        };
        Some(Table { inputs, grid, nodes, middle, outputs, lab, legacy: false })
    }

    /// The table's three values at ink amounts (already through the input curves), by linear interpolation along
    /// the first input and tetrahedral interpolation over the other three.
    fn interpolate(&self, v: [f32; 4]) -> [f32; 3] {
        let cell = |i: usize| {
            let g = self.grid[i];
            let at = v[i] * (g - 1) as f32;
            let base = (at as usize).min(g - 2);
            (base, at - base as f32)
        };
        let strides = [self.grid[1] * self.grid[2] * self.grid[3], self.grid[2] * self.grid[3], self.grid[3], 1];
        let (c0, fc) = cell(0);
        let ((m, rx), (y, ry), (k, rz)) = (cell(1), cell(2), cell(3));
        let node = |c: usize, dx: usize, dy: usize, dz: usize, ch: usize| {
            let i = (c * strides[0] + (m + dx) * strides[1] + (y + dy) * strides[2] + (k + dz) * strides[3]) * 3;
            self.nodes[i + ch]
        };
        let tetra = |c: usize, ch: usize| {
            let n = |dx, dy, dz| node(c, dx, dy, dz, ch);
            let base = n(0, 0, 0);
            let (c1, c2, c3) = if rx >= ry && ry >= rz {
                (n(1, 0, 0) - base, n(1, 1, 0) - n(1, 0, 0), n(1, 1, 1) - n(1, 1, 0))
            } else if rx >= rz && rz >= ry {
                (n(1, 0, 0) - base, n(1, 1, 1) - n(1, 0, 1), n(1, 0, 1) - n(1, 0, 0))
            } else if rz >= rx && rx >= ry {
                (n(1, 0, 1) - n(0, 0, 1), n(1, 1, 1) - n(1, 0, 1), n(0, 0, 1) - base)
            } else if ry >= rx && rx >= rz {
                (n(1, 1, 0) - n(0, 1, 0), n(0, 1, 0) - base, n(1, 1, 1) - n(1, 1, 0))
            } else if ry >= rz && rz >= rx {
                (n(1, 1, 1) - n(0, 1, 1), n(0, 1, 0) - base, n(0, 1, 1) - n(0, 1, 0))
            } else {
                (n(1, 1, 1) - n(0, 1, 1), n(0, 1, 1) - n(0, 0, 1), n(0, 0, 1) - base)
            };
            base + c1 * rx + c2 * ry + c3 * rz
        };
        std::array::from_fn(|ch| {
            let low = tetra(c0, ch);
            if fc == 0.0 { low } else { low + (tetra(c0 + 1, ch) - low) * fc }
        })
    }

    fn to_srgb(&self, ink: [f32; 4]) -> [f32; 3] {
        let v: [f32; 4] = std::array::from_fn(|i| lookup(&self.inputs[i], ink[i]));
        let mut pcs = self.interpolate(v);
        if let Some((curves, m)) = &self.middle {
            let at: [f32; 3] = std::array::from_fn(|i| lookup(&curves[i], pcs[i]));
            pcs = std::array::from_fn(|i| m[3 * i] * at[0] + m[3 * i + 1] * at[1] + m[3 * i + 2] * at[2] + m[9 + i]);
        }
        let pcs: [f32; 3] = std::array::from_fn(|i| lookup(&self.outputs[i], pcs[i]));
        let xyz = if self.lab {
            // Version 2 tables code lightness 100 as 0xFF00 and a and b with an offset of 128 in 256ths.
            let (l, a, b) = if self.legacy {
                (pcs[0] * 65535.0 / 65280.0 * 100.0, pcs[1] * 65535.0 / 256.0 - 128.0, pcs[2] * 65535.0 / 256.0 - 128.0)
            } else {
                (pcs[0] * 100.0, pcs[1] * 255.0 - 128.0, pcs[2] * 255.0 - 128.0)
            };
            let fy = (l + 16.0) / 116.0;
            let (fx, fz) = (fy + a / 500.0, fy - b / 200.0);
            let inverse =
                |t: f32| if t > 6.0 / 29.0 { t * t * t } else { 3.0 * (6.0f32 / 29.0).powi(2) * (t - 4.0 / 29.0) };
            [0.964_203 * inverse(fx), inverse(fy), 0.824_905 * inverse(fz)]
        } else {
            pcs.map(|v| v * 65535.0 / 32768.0)
        };
        // D50 XYZ to linear sRGB, then the sRGB curve.
        const TO_SRGB: [[f32; 3]; 3] = [
            [3.133_856, -1.616_866_7, -0.490_614_6],
            [-0.978_768_4, 1.916_141_5, 0.033_454_0],
            [0.071_945_3, -0.228_991_4, 1.405_242_7],
        ];
        TO_SRGB.map(|row| {
            let linear = (row[0] * xyz[0] + row[1] * xyz[1] + row[2] * xyz[2]).clamp(0.0, 1.0);
            if linear <= 0.003_130_8 { linear * 12.92 } else { 1.055 * linear.powf(1.0 / 2.4) - 0.055 }
        })
    }
}
