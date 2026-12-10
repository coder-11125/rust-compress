//! Colour descriptions: making an ICC profile for one, reading the simple kind of profile, and taking linear sRGB (what
//! XYB decodes to) into either.

type Matrix = [[f64; 3]; 3];
type Xy = [f64; 2];

const D65: Xy = [0.3127, 0.329];
const D50_XYZ: [f64; 3] = [0.964_203, 1.0, 0.824_905];
pub const SRGB_PRIMARIES: [Xy; 3] =
    [[0.639_998_686, 0.330_010_138], [0.300_003_784, 0.600_003_357], [0.150_002_046, 0.059_997_204]];

#[derive(Clone, Copy, PartialEq)]
pub enum Transfer {
    Srgb,
    Linear,
    /// The encoding exponent.
    Gamma(f64),
    Bt709,
    Pq,
    Hlg,
    Dci,
}

impl Transfer {
    /// Linear light to coded value, for light that is not negative.
    fn encode(self, v: f32) -> f32 {
        match self {
            Transfer::Srgb if v <= 0.003_130_8 => v * 12.92,
            Transfer::Srgb => 1.055 * v.powf(1.0 / 2.4) - 0.055,
            Transfer::Linear => v,
            Transfer::Gamma(g) => v.powf(g as f32),
            Transfer::Bt709 if v < 0.018 => v * 4.5,
            Transfer::Bt709 => 1.099 * v.powf(0.45) - 0.099,
            // Of 10000 nits.
            Transfer::Pq => {
                let y = v.powf(2610.0 / 16384.0);
                ((0.835_937_5 + 18.851_563 * y) / (1.0 + 18.6875 * y)).powf(2523.0 / 32.0)
            }
            Transfer::Hlg if v <= 1.0 / 12.0 => (3.0 * v).sqrt(),
            Transfer::Hlg => 0.178_832_77 * (12.0 * v - 0.284_668_92).ln() + 0.559_910_7,
            Transfer::Dci => v.powf(1.0 / 2.6),
        }
    }

    /// Coded value to linear light.
    fn decode(self, v: f64) -> f64 {
        match self {
            Transfer::Srgb if v <= 0.040_45 => v / 12.92,
            Transfer::Srgb => ((v + 0.055) / 1.055).powf(2.4),
            Transfer::Linear => v,
            Transfer::Gamma(g) => v.powf(1.0 / g),
            Transfer::Bt709 if v < 0.081 => v / 4.5,
            Transfer::Bt709 => ((v + 0.099) / 1.099).powf(1.0 / 0.45),
            Transfer::Pq => {
                let y = v.powf(32.0 / 2523.0);
                ((y - 0.835_937_5).max(0.0) / (18.851_563 - 18.6875 * y)).powf(16384.0 / 2610.0)
            }
            Transfer::Hlg if v <= 0.5 => v * v / 3.0,
            Transfer::Hlg => (((v - 0.559_910_7) / 0.178_832_77).exp() + 0.284_668_92) / 12.0,
            Transfer::Dci => v.powf(2.6),
        }
    }
}

/// A colour space as the format spells it out.
#[derive(Clone, Copy)]
pub struct Space {
    pub gray: bool,
    pub white: Xy,
    pub primaries: [Xy; 3],
    pub transfer: Transfer,
}

fn multiply(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn apply(m: &Matrix, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

fn invert(m: &Matrix) -> Option<Matrix> {
    let cofactor = |i: usize, j: usize| {
        let [a, b] = [(i + 1) % 3, (i + 2) % 3];
        let [c, d] = [(j + 1) % 3, (j + 2) % 3];
        m[a][c] * m[b][d] - m[a][d] * m[b][c]
    };
    let determinant: f64 = (0..3).map(|j| m[0][j] * cofactor(0, j)).sum();
    (determinant.abs() > 1e-12).then(|| std::array::from_fn(|i| std::array::from_fn(|j| cofactor(j, i) / determinant)))
}

fn xyz_of([x, y]: Xy) -> Option<[f64; 3]> {
    (y.abs() > 1e-6).then(|| [x / y, 1.0, (1.0 - x - y) / y])
}

/// Linear RGB with these primaries and white to XYZ.
fn to_xyz(primaries: [Xy; 3], white: Xy) -> Option<Matrix> {
    let columns = [xyz_of(primaries[0])?, xyz_of(primaries[1])?, xyz_of(primaries[2])?];
    let m: Matrix = std::array::from_fn(|i| std::array::from_fn(|j| columns[j][i]));
    let scale = apply(&invert(&m)?, xyz_of(white)?);
    Some(std::array::from_fn(|i| std::array::from_fn(|j| m[i][j] * scale[j])))
}

/// The Bradford adaptation from one white to another, both as XYZ.
fn adapt(from: [f64; 3], to: [f64; 3]) -> Option<Matrix> {
    const CONE: Matrix = [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]];
    let (a, b) = (apply(&CONE, from), apply(&CONE, to));
    let scale: Matrix = std::array::from_fn(|i| std::array::from_fn(|j| if i == j { b[i] / a[i] } else { 0.0 }));
    Some(multiply(&invert(&CONE)?, &multiply(&scale, &CONE)))
}

/// How a channel's linear light becomes a coded value.
enum Curve {
    Function(Transfer),
    /// A profile's coded-to-linear curve, sampled evenly, to be searched backwards.
    Inverse(Vec<f32>),
}

impl Curve {
    /// The linear light a coded value in 0..=1 stands for.
    fn decode(&self, v: f32) -> f32 {
        match self {
            Curve::Function(t) => t.decode(f64::from(v)) as f32,
            Curve::Inverse(table) => {
                let at = v.clamp(0.0, 1.0) * (table.len() - 1) as f32;
                let i = (at as usize).min(table.len() - 2);
                table[i] + (table[i + 1] - table[i]) * (at - i as f32)
            }
        }
    }

    fn encode(&self, v: f32) -> f32 {
        match self {
            // Pure power curves are too steep at zero for tiny or negative light to mean anything.
            Curve::Function(Transfer::Gamma(_) | Transfer::Dci) if v <= 1e-5 => 0.0,
            // Otherwise out of gamut values keep their sign.
            Curve::Function(t) => t.encode(v.abs()).copysign(v),
            Curve::Inverse(table) => {
                let above = table.partition_point(|&t| t < v).clamp(1, table.len() - 1);
                let (low, high) = (table[above - 1], table[above]);
                let part = if high > low { ((v - low) / (high - low)).clamp(0.0, 1.0) } else { 0.0 };
                (above as f32 - 1.0 + part) / (table.len() - 1) as f32
            }
        }
    }
}

/// Where decoded XYB goes: from linear sRGB, by a matrix and then curves.
pub struct Output {
    matrix: [[f32; 3]; 3],
    curves: [Curve; 3],
    /// For HLG: the exponent that undoes the display's system gamma, with the luminance of each primary.
    scene: Option<(f32, [f32; 3])>,
    /// What linear 1.0 is worth to the curve.
    scale: f32,
}

impl Output {
    fn new(matrix: &Matrix, curves: [Curve; 3]) -> Output {
        let matrix = std::array::from_fn(|i| std::array::from_fn(|j| matrix[i][j] as f32));
        Output { matrix, curves, scene: None, scale: 1.0 }
    }

    pub fn srgb() -> Output {
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        Output::new(&identity, std::array::from_fn(|_| Curve::Function(Transfer::Srgb)))
    }

    /// `intensity` is the brightness in nits of linear 1.0.
    pub fn described(space: &Space, intensity: f32) -> Option<Output> {
        let target = to_xyz(space.primaries, space.white)?;
        let source = multiply(&adapt(xyz_of(D65)?, xyz_of(space.white)?)?, &to_xyz(SRGB_PRIMARIES, D65)?);
        let matrix = if space.gray {
            Output::srgb().matrix.map(|r| r.map(f64::from))
        } else {
            multiply(&invert(&target)?, &source)
        };
        let mut out = Output::new(&matrix, std::array::from_fn(|_| Curve::Function(space.transfer)));
        match space.transfer {
            Transfer::Pq => out.scale = intensity / 10_000.0,
            Transfer::Hlg => {
                let gamma = 1.2 * 1.111f32.powf((intensity / 1000.0).log2());
                out.scene = Some((1.0 / gamma - 1.0, target[1].map(|v| v as f32)));
            }
            _ => {}
        }
        Some(out)
    }

    /// For encoding: the linear light of a channel's coded value.
    pub fn light(&self, channel: usize, v: f32) -> f32 {
        self.curves[channel].decode(v)
    }

    /// The matrix from that light to linear sRGB.
    pub fn to_srgb(&self) -> Option<[[f32; 3]; 3]> {
        let inverse = invert(&self.matrix.map(|r| r.map(f64::from)))?;
        Some(inverse.map(|r| r.map(|v| v as f32)))
    }

    /// For a profile made of a matrix and curves; `None` for the kinds that need a colour management system.
    pub fn profile(icc: &[u8], gray: bool) -> Option<Output> {
        let word = |at: usize| icc.get(at..at + 4).map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]));
        let tag = |name: &[u8; 4]| {
            let count = word(128)?.min(1024) as usize;
            let entry = (0..count).map(|i| 132 + 12 * i).find(|&e| icc.get(e..e + 4) == Some(name))?;
            let (offset, size) = (word(entry + 4)? as usize, word(entry + 8)? as usize);
            icc.get(offset..offset.checked_add(size)?)
        };
        if gray {
            let curve = inverse_curve(tag(b"kTRC")?)?;
            let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            let copy = |c: &Curve| match c {
                Curve::Inverse(t) => Curve::Inverse(t.clone()),
                Curve::Function(f) => Curve::Function(*f),
            };
            return Some(Output::new(&identity, [copy(&curve), copy(&curve), curve]));
        }
        let column = |name: &[u8; 4]| -> Option<[f64; 3]> {
            let t = tag(name)?;
            let value = |i: usize| {
                let b = t.get(8 + 4 * i..12 + 4 * i)?;
                Some(f64::from(i32::from_be_bytes([b[0], b[1], b[2], b[3]])) / 65536.0)
            };
            Some([value(0)?, value(1)?, value(2)?])
        };
        let columns = [column(b"rXYZ")?, column(b"gXYZ")?, column(b"bXYZ")?];
        let device: Matrix = std::array::from_fn(|i| std::array::from_fn(|j| columns[j][i]));
        let source = multiply(&adapt(xyz_of(D65)?, D50_XYZ)?, &to_xyz(SRGB_PRIMARIES, D65)?);
        let curves = [inverse_curve(tag(b"rTRC")?)?, inverse_curve(tag(b"gTRC")?)?, inverse_curve(tag(b"bTRC")?)?];
        Some(Output::new(&multiply(&invert(&device)?, &source), curves))
    }

    pub fn encode(&self, rgb: [f32; 3]) -> [f32; 3] {
        let mut v = self.matrix.map(|m| (m[0] * rgb[0] + m[1] * rgb[1] + m[2] * rgb[2]) * self.scale);
        if let Some((power, luminance)) = self.scene {
            let y: f32 = v.iter().zip(luminance).map(|(a, b)| a * b).sum();
            let ratio = if y > 0.0 { y.powf(power).min(1e9) } else { 0.0 };
            v = v.map(|c| c * ratio);
        }
        std::array::from_fn(|c| self.curves[c].encode(v[c]))
    }
}

/// A profile's `curv` or `para` curve as evenly spaced samples of its output, from input 0 to input 1.
pub(super) fn sampled_curve(t: &[u8]) -> Option<Vec<f32>> {
    match inverse_curve(t)? {
        Curve::Inverse(table) => Some(table),
        Curve::Function(_) => None,
    }
}

/// Sample a profile's `curv` or `para` curve so that it can be inverted.
fn inverse_curve(t: &[u8]) -> Option<Curve> {
    const SAMPLES: usize = 4096;
    let be16 = |at: usize| t.get(at..at + 2).map(|b| f64::from(u16::from_be_bytes([b[0], b[1]])));
    let fixed = |i: usize| {
        let b = t.get(12 + 4 * i..16 + 4 * i)?;
        Some(f64::from(i32::from_be_bytes([b[0], b[1], b[2], b[3]])) / 65536.0)
    };
    let sample = |f: &dyn Fn(f64) -> f64| {
        let table = (0..SAMPLES).map(|i| f(i as f64 / (SAMPLES - 1) as f64).clamp(0.0, 1.0) as f32).collect();
        Some(Curve::Inverse(table))
    };
    match t.get(..4)? {
        b"curv" => {
            let count = u32::from_be_bytes(t.get(8..12)?.try_into().ok()?) as usize;
            match count {
                0 => sample(&|x| x),
                1 => {
                    let gamma = be16(12)? / 256.0;
                    sample(&|x| x.powf(gamma))
                }
                _ => {
                    let count = count.min(1 << 16);
                    let points = (0..count).map(|i| Some(be16(12 + 2 * i)? / 65535.0)).collect::<Option<Vec<_>>>()?;
                    sample(&|x| {
                        let at = x * (count - 1) as f64;
                        let i = (at as usize).min(count - 2);
                        points[i] + (points[i + 1] - points[i]) * (at - i as f64)
                    })
                }
            }
        }
        b"para" => {
            let kind = be16(8)? as usize;
            let used = *[1, 3, 4, 5, 7].get(kind)?;
            let mut p = [0.0; 7];
            for (i, v) in p.iter_mut().enumerate().take(used) {
                *v = fixed(i)?;
            }
            let [g, a, b, c, d, e, f] = p;
            let power = move |x: f64| (a * x + b).max(0.0).powf(g);
            match kind {
                0 => sample(&|x| x.powf(g)),
                1 => sample(&|x| if x >= -b / a { power(x) } else { 0.0 }),
                2 => sample(&|x| if x >= -b / a { power(x) + c } else { c }),
                3 => sample(&|x| if x >= d { power(x) } else { c * x }),
                _ => sample(&|x| if x >= d { power(x) + e } else { c * x + f }),
            }
        }
        _ => None,
    }
}

/// A version 4 display profile for `space`.
pub fn icc(space: &Space) -> Option<Vec<u8>> {
    let fixed = |v: f64| ((v * 65536.0).round() as i32).to_be_bytes();
    let xyz = |v: [f64; 3]| {
        let mut out = b"XYZ \0\0\0\0".to_vec();
        v.iter().for_each(|&v| out.extend(fixed(v)));
        out
    };
    let text = |s: &str| {
        let mut out = b"mluc\0\0\0\0\0\0\0\x01\0\0\0\x0cenUS".to_vec();
        out.extend((2 * s.len() as u32).to_be_bytes());
        out.extend(28u32.to_be_bytes());
        s.encode_utf16().for_each(|c| out.extend(c.to_be_bytes()));
        out
    };
    let mut curve = b"curv\0\0\0\0".to_vec();
    curve.extend(4096u32.to_be_bytes());
    for i in 0..4096 {
        let linear = space.transfer.decode(f64::from(i) / 4095.0).clamp(0.0, 1.0);
        curve.extend(((linear * 65535.0).round() as u16).to_be_bytes());
    }

    let mut tags: Vec<(&[u8; 4], Vec<u8>)> =
        vec![(b"desc", text("JPEG XL colour")), (b"cprt", text("CC0")), (b"wtpt", xyz(D50_XYZ))];
    if space.gray {
        tags.push((b"kTRC", curve));
    } else {
        let m = multiply(&adapt(xyz_of(space.white)?, D50_XYZ)?, &to_xyz(space.primaries, space.white)?);
        for (j, name) in [b"rXYZ", b"gXYZ", b"bXYZ"].into_iter().enumerate() {
            tags.push((name, xyz([m[0][j], m[1][j], m[2][j]])));
        }
        for name in [b"rTRC", b"gTRC", b"bTRC"] {
            tags.push((name, curve.clone()));
        }
    }

    let mut table = (tags.len() as u32).to_be_bytes().to_vec();
    let mut body = Vec::new();
    let start = 128 + 4 + 12 * tags.len();
    for (name, data) in &tags {
        table.extend_from_slice(*name);
        table.extend(((start + body.len()) as u32).to_be_bytes());
        table.extend((data.len() as u32).to_be_bytes());
        body.extend_from_slice(data);
        body.resize(body.len().next_multiple_of(4), 0);
    }
    let mut out = vec![0u8; 128];
    out[..4].copy_from_slice(&((start + body.len()) as u32).to_be_bytes());
    out[8] = 4;
    out[12..16].copy_from_slice(b"mntr");
    out[16..20].copy_from_slice(if space.gray { b"GRAY" } else { b"RGB " });
    out[20..24].copy_from_slice(b"XYZ ");
    out[24..26].copy_from_slice(&2000u16.to_be_bytes());
    out[27] = 1;
    out[29] = 1;
    out[36..40].copy_from_slice(b"acsp");
    for (at, v) in [68, 72, 76].into_iter().zip(D50_XYZ) {
        out[at..at + 4].copy_from_slice(&fixed(v));
    }
    out.extend(table);
    out.extend(body);
    Some(out)
}
