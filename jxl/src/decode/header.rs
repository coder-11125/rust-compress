//! The image header, the colour profile and frame headers.

use super::cmyk::Cmyk;
use super::entropy::{Bits, Code, Reader, corrupt};
use super::filters::LoopFilter;
use super::profile::{self, Output, SRGB_PRIMARIES, Space, Transfer};
use super::quant::half;
use super::tables::{UPSAMPLING_2, UPSAMPLING_4, UPSAMPLING_8};
use rc_core::error::{Error, Result};

pub fn unsupported(what: &str) -> Error {
    Error::unsupported(format!("JPEG XL with {what} cannot be read yet"))
}

fn enumeration(br: &mut Bits) -> u32 {
    br.u32([(0, 0), (1, 0), (2, 4), (18, 6)])
}

#[derive(Clone, Copy)]
pub struct Depth {
    pub bits: u32,
    /// Zero for integers.
    pub exponent: u32,
}

impl Depth {
    /// A stored integer as a sample: from 0 to 1 for integers, or the float whose bits it holds.
    pub fn sample(self, v: i32) -> f32 {
        if self.exponent == 0 {
            return v as f32 / ((1u64 << self.bits) - 1) as f32;
        }
        if self.bits == 32 {
            return f32::from_bits(v as u32);
        }
        let mantissa_bits = self.bits - self.exponent - 1;
        let (v, bias) = (v as u32, (1i32 << (self.exponent - 1)) - 1);
        let sign = if v >> (self.bits - 1) & 1 == 1 { -1.0 } else { 1.0 };
        let exponent = (v >> mantissa_bits) & ((1 << self.exponent) - 1);
        let mantissa = (v & ((1 << mantissa_bits) - 1)) as f32 / (1u32 << mantissa_bits) as f32;
        let (power, whole) = if exponent == 0 { (1 - bias, 0.0) } else { (exponent as i32 - bias, 1.0) };
        sign * (whole + mantissa) * 2.0f32.powi(power)
    }
}

pub struct Extra {
    pub alpha: bool,
    pub depth: Depth,
    /// Red, green, blue and solidity of a spot colour.
    pub spot: Option<[f32; 4]>,
    /// Log2 of how much smaller than the picture the channel is meant to be.
    pub dim_shift: u32,
    /// Whether colour samples are already multiplied by this alpha.
    pub premultiplied: bool,
    /// The black ink of a CMYK picture, whose colour channels are cyan, magenta and yellow.
    pub black: bool,
}

pub struct ImageHeader {
    pub width: usize,
    pub height: usize,
    pub orientation: u8,
    pub depth: Depth,
    pub gray: bool,
    pub extra: Vec<Extra>,
    /// Whether the animation, if there is one, repeats forever; and its ticks per second as a fraction.
    pub animation: Option<(bool, u32, u32)>,
    pub icc: Option<Vec<u8>>,
    /// How to turn the colour channels and the black channel into RGB, for CMYK.
    pub cmyk: Option<Cmyk>,
    pub gamma: Option<u32>,
    pub cicp: Option<[u8; 4]>,
    /// The colour space XYB is decoded into.
    pub output: Output,
    /// The inverse of the XYB mixing matrix, its biases, and how quantized values are nudged towards zero.
    pub inverse_opsin: [[f32; 3]; 3],
    pub opsin_bias: [f32; 3],
    pub quant_bias: [f32; 4],
    preview: Option<(usize, usize)>,
    /// Whether samples are coded in the perceptual XYB space.
    pub xyb: bool,
    /// The brightness in nits that the largest sample value stands for.
    pub intensity: f32,
    pub timecodes: bool,
    /// Weights for upsampling by 2, 4 and 8.
    pub upsampling: [Vec<f32>; 3],
}

fn size(br: &mut Bits) -> (usize, usize) {
    let small = br.bool();
    let side = |br: &mut Bits| {
        if small { (br.read(5) as usize + 1) * 8 } else { br.u32([(1, 9), (1, 13), (1, 18), (1, 30)]) as usize }
    };
    let height = side(br);
    let width = match br.read(3) {
        0 => side(br),
        ratio => {
            let (n, d) = [(1, 1), (12, 10), (4, 3), (3, 2), (16, 9), (5, 4), (2, 1)][ratio as usize - 1];
            height.saturating_mul(n) / d
        }
    };
    (width, height)
}

fn bit_depth(br: &mut Bits) -> Result<Depth> {
    if br.bool() {
        let bits = br.u32([(32, 0), (16, 0), (24, 0), (1, 6)]);
        let exponent = br.read(4) + 1;
        let mantissa = bits.checked_sub(exponent + 1).ok_or_else(corrupt)?;
        if !(2..=8).contains(&exponent) || !(2..=23).contains(&mantissa) {
            return Err(corrupt());
        }
        return Ok(Depth { bits, exponent });
    }
    let bits = br.u32([(8, 0), (10, 0), (12, 0), (1, 6)]);
    if bits > 31 {
        return Err(corrupt());
    }
    Ok(Depth { bits, exponent: 0 })
}

fn preview_size(br: &mut Bits) -> (usize, usize) {
    let eighths = br.bool();
    let side = |br: &mut Bits| {
        if eighths {
            br.u32([(16, 0), (32, 0), (1, 5), (33, 9)]) as usize * 8
        } else {
            br.u32([(1, 6), (65, 8), (321, 10), (1345, 12)]) as usize
        }
    };
    let height = side(br);
    let width = match br.read(3) {
        0 => side(br),
        ratio => {
            let (n, d) = [(1, 1), (12, 10), (4, 3), (3, 2), (16, 9), (5, 4), (2, 1)][ratio as usize - 1];
            height * n / d
        }
    };
    (width, height)
}

fn name(br: &mut Bits) {
    let len = br.u32([(0, 0), (0, 4), (16, 5), (48, 10)]);
    for _ in 0..len {
        br.read(8);
    }
}

fn extensions(br: &mut Bits) -> Result<()> {
    let present = br.u64();
    let mut total = 0u64;
    for _ in 0..present.count_ones() {
        total = total.saturating_add(br.u64());
    }
    br.check()?;
    if total > 1 << 20 {
        return Err(corrupt());
    }
    br.consume(total as u32);
    Ok(())
}

struct Colour {
    gray: bool,
    /// The profile is embedded rather than described.
    want_icc: bool,
    space: Space,
}

fn chromaticity(br: &mut Bits) -> [f64; 2] {
    std::array::from_fn(|_| {
        let v = br.u32([(0, 19), (524_288, 19), (1_048_576, 20), (2_097_152, 21)]);
        f64::from((v >> 1) as i32 ^ -((v & 1) as i32)) / 1e6
    })
}

fn colour(br: &mut Bits) -> Result<Colour> {
    let mut c = Colour {
        gray: false,
        want_icc: false,
        space: Space { gray: false, white: [0.3127, 0.329], primaries: SRGB_PRIMARIES, transfer: Transfer::Srgb },
    };
    if br.bool() {
        return Ok(c);
    }
    c.want_icc = br.bool();
    let space = enumeration(br);
    if space > 1 && !c.want_icc {
        return Err(unsupported("an XYB or unknown colour space"));
    }
    c.gray = space == 1;
    c.space.gray = c.gray;
    if c.want_icc {
        return Ok(c);
    }
    c.space.white = match enumeration(br) {
        1 => c.space.white,
        2 => chromaticity(br),
        10 => [1.0 / 3.0, 1.0 / 3.0],
        11 => [0.314, 0.351],
        _ => return Err(corrupt()),
    };
    if !c.gray {
        c.space.primaries = match enumeration(br) {
            1 => SRGB_PRIMARIES,
            2 => std::array::from_fn(|_| chromaticity(br)),
            9 => [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]],
            11 => [[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]],
            _ => return Err(corrupt()),
        };
    }
    c.space.transfer = if br.bool() {
        Transfer::Gamma(f64::from(br.read(24).max(1)) / 1e7)
    } else {
        match enumeration(br) {
            1 => Transfer::Bt709,
            8 => Transfer::Linear,
            13 => Transfer::Srgb,
            16 => Transfer::Pq,
            17 => Transfer::Dci,
            18 => Transfer::Hlg,
            _ => return Err(unsupported("an unknown transfer function")),
        }
    };
    enumeration(br); // rendering intent
    Ok(c)
}

impl ImageHeader {
    fn metadata(&mut self, br: &mut Bits) -> Result<Colour> {
        let extra_fields = br.bool();
        if extra_fields {
            self.orientation = br.read(3) as u8 + 1;
            if br.bool() {
                size(br); // intrinsic size
            }
            if br.bool() {
                self.preview = Some(preview_size(br));
            }
            if br.bool() {
                let numerator = br.u32([(100, 0), (1000, 0), (1, 10), (1, 30)]);
                let denominator = br.u32([(1, 0), (1001, 0), (1, 8), (1, 10)]);
                let loops = br.u32([(0, 0), (0, 3), (0, 16), (0, 32)]);
                self.timecodes = br.bool();
                self.animation = Some((loops == 0, numerator, denominator));
            }
        }
        self.depth = bit_depth(br)?;
        br.bool(); // whether 16-bit buffers suffice
        let extra = br.u32([(0, 0), (1, 0), (2, 4), (1, 12)]);
        if extra > 4 {
            return Err(unsupported("more than four extra channels"));
        }
        for _ in 0..extra {
            let depth = Depth { bits: 8, exponent: 0 };
            let mut channel =
                Extra { alpha: true, depth, spot: None, dim_shift: 0, premultiplied: false, black: false };
            if !br.bool() {
                let kind = enumeration(br);
                channel.depth = bit_depth(br)?;
                channel.dim_shift = br.u32([(0, 0), (3, 0), (4, 0), (1, 3)]);
                if channel.dim_shift > 3 {
                    return Err(corrupt());
                }
                name(br);
                channel.alpha = kind == 0;
                match kind {
                    0 => channel.premultiplied = br.bool(),
                    2 => channel.spot = Some([half(br)?, half(br)?, half(br)?, half(br)?]),
                    4 => channel.black = true,
                    5 => {
                        br.u32([(1, 0), (0, 2), (3, 4), (19, 8)]);
                    }
                    1 | 3 | 6 | 15 | 16 => {}
                    _ => return Err(corrupt()),
                }
            }
            self.extra.push(channel);
        }
        self.xyb = br.bool();
        let colour = colour(br)?;
        self.gray = colour.gray;
        if extra_fields && !br.bool() {
            self.intensity = half(br)?;
            br.read(16);
            br.bool();
            br.read(16); // the rest of the tone mapping only matters for display
            if self.intensity <= 0.0 {
                return Err(corrupt());
            }
        }
        extensions(br)?;
        Ok(colour)
    }

    /// Say what a described colour space is in the terms an image file has.
    fn describe(&mut self, space: &Space) -> Result<()> {
        self.output = Output::described(space, self.intensity).ok_or_else(corrupt)?;
        let near = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4;
        let d65 = near(space.white, [0.3127, 0.329]);
        let primaries = |p: &[[f64; 2]; 3]| space.gray || p.iter().zip(space.primaries).all(|(&a, b)| near(a, b));
        if d65 && primaries(&SRGB_PRIMARIES) {
            match space.transfer {
                Transfer::Srgb => return Ok(()),
                Transfer::Linear => self.gamma = Some(100_000),
                Transfer::Gamma(g) => self.gamma = Some((g * 1e5).round() as u32),
                _ => {}
            }
            if self.gamma.is_some() {
                return Ok(());
            }
        }
        self.icc = Some(profile::icc(space).ok_or_else(corrupt)?);
        // PNG can also name the HDR spaces, which a profile only approximates.
        let transfer = match space.transfer {
            Transfer::Pq => 16,
            Transfer::Hlg => 18,
            _ => return Ok(()),
        };
        let code = if !d65 {
            None
        } else if primaries(&[[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]]) {
            Some(9)
        } else if primaries(&[[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]]) {
            Some(12)
        } else if primaries(&SRGB_PRIMARIES) {
            Some(1)
        } else {
            None
        };
        self.cicp = code.map(|p| [p, transfer, 0, 1]);
        Ok(())
    }

    /// Pass over the preview, a small frame of its own before the real ones.
    pub fn skip_preview(&mut self, data: &[u8]) -> Result<usize> {
        let Some((width, height)) = self.preview else { return Ok(0) };
        let real = (std::mem::replace(&mut self.width, width), std::mem::replace(&mut self.height, height));
        let mut br = Bits::new(data);
        let skipped = FrameHeader::read(&mut br, self).and_then(|f| {
            let (w, h) = (f.width.div_ceil(f.upsampling), f.height.div_ceil(f.upsampling));
            let groups = w.div_ceil(f.group_dim).saturating_mul(h.div_ceil(f.group_dim));
            let lf_groups = w.div_ceil(8 * f.group_dim).saturating_mul(h.div_ceil(8 * f.group_dim));
            let entries = if groups == 1 && f.passes == 1 { 1 } else { 2 + lf_groups + groups * f.passes };
            if entries > 1 << 16 {
                return Err(corrupt());
            }
            let sections = toc(&mut br, entries)?;
            Ok(br.byte_pos() + sections.iter().map(|&(o, l)| o + l).max().unwrap_or(0))
        });
        (self.width, self.height) = real;
        skipped
    }

    /// Read everything up to the first frame, leaving `br` byte aligned.
    pub fn read(br: &mut Bits) -> Result<ImageHeader> {
        if br.read(16) != 0x0aff {
            return Err(Error::invalid("not a JPEG XL codestream"));
        }
        let (width, height) = size(br);
        let mut h = ImageHeader {
            width,
            height,
            orientation: 1,
            depth: Depth { bits: 8, exponent: 0 },
            gray: false,
            extra: Vec::new(),
            animation: None,
            icc: None,
            cmyk: None,
            gamma: None,
            cicp: None,
            output: Output::srgb(),
            #[rustfmt::skip]
            inverse_opsin: [
                [11.031_567, -9.866_944, -0.164_622_99],
                [-3.254_147_4, 4.418_770_3, -0.164_622_99],
                [-3.658_851_4, 2.712_923, 1.945_928_2],
            ],
            opsin_bias: [-0.003_793_073_3; 3],
            quant_bias: [1.0 - 0.054_650_074, 1.0 - 0.070_054_5, 1.0 - 0.049_935_103, 0.145],
            preview: None,
            xyb: true,
            intensity: 255.0,
            timecodes: false,
            upsampling: [UPSAMPLING_2.to_vec(), UPSAMPLING_4.to_vec(), UPSAMPLING_8.to_vec()],
        };
        // All defaults: an 8-bit sRGB picture coded in XYB.
        let mut described = None;
        if !br.bool() {
            described = Some(h.metadata(br)?);
        }
        if !br.bool() {
            if h.xyb && !br.bool() {
                for v in h.inverse_opsin.iter_mut().flatten() {
                    *v = half(br)?;
                }
                for v in h.opsin_bias.iter_mut().chain(&mut h.quant_bias) {
                    *v = half(br)?;
                }
            }
            let custom = br.read(3);
            for (i, weights) in h.upsampling.iter_mut().enumerate() {
                if custom & (1 << i) != 0 {
                    for w in weights {
                        *w = half(br)?;
                    }
                }
            }
        }
        br.check()?;
        if let Some(colour) = described {
            if colour.want_icc {
                let profile = icc(br)?;
                if h.extra.iter().any(|e| e.black) {
                    h.cmyk = Some(Cmyk::new(&profile));
                }
                // A profile that cannot be followed leaves XYB pictures in sRGB, which needs no profile.
                match Output::profile(&profile, h.gray).filter(|_| h.xyb) {
                    Some(output) => (h.output, h.icc) = (output, Some(profile)),
                    None if !h.xyb => h.icc = Some(profile),
                    None => {}
                }
            } else {
                h.describe(&colour.space)?;
            }
        }
        if h.cmyk.is_none() && h.extra.iter().any(|e| e.black) {
            h.cmyk = Some(Cmyk::plain());
        }
        br.align();
        br.check()?;
        Ok(h)
    }
}

fn icc_context(i: usize, b1: u8, b2: u8) -> usize {
    if i <= 128 {
        return 0;
    }
    let first = match b1 {
        b'a'..=b'z' | b'A'..=b'Z' => 0,
        b'0'..=b'9' | b'.' | b',' => 1,
        0 => 2,
        1 => 3,
        2..=15 => 4,
        255 => 6,
        241..=254 => 5,
        _ => 7,
    };
    let second = match b2 {
        b'a'..=b'z' | b'A'..=b'Z' => 0,
        b'0'..=b'9' | b'.' | b',' => 1,
        0..=15 => 2,
        241..=255 => 3,
        _ => 4,
    };
    1 + first + second * 8
}

fn icc(br: &mut Bits) -> Result<Vec<u8>> {
    let size = br.u64();
    if size > 1 << 23 {
        return Err(corrupt());
    }
    let code = Code::read(br, 41)?;
    let mut reader = Reader::new(&code, br, 0);
    let mut data = Vec::new();
    for i in 0..size as usize {
        let b1 = if i > 0 { data[i - 1] } else { 0 };
        let b2 = if i > 1 { data[i - 2] } else { 0 };
        data.push(reader.get(br, icc_context(i, b1, b2)) as u8);
        br.check()?;
    }
    reader.finish()?;
    unpredict(&data).ok_or_else(corrupt)
}

fn varint(data: &[u8], pos: &mut usize) -> Option<usize> {
    let mut v = 0u64;
    for i in 0..9 {
        let b = *data.get(*pos)?;
        *pos += 1;
        v |= u64::from(b & 0x7f) << (7 * i);
        if b < 0x80 {
            return u32::try_from(v).ok().map(|v| v as usize);
        }
    }
    None
}

/// Undo the column-major order multi-byte values are stored in.
fn unshuffle(data: &[u8], width: usize) -> Vec<u8> {
    let height = data.len().div_ceil(width);
    let (mut start, mut j) = (0, 0);
    (0..data.len())
        .map(|_| {
            let v = data[j];
            j += height;
            if j >= data.len() {
                start += 1;
                j = start;
            }
            v
        })
        .collect()
}

/// Rebuild the profile from its stored form: predicted header bytes, a tag list, then commands.
fn unpredict(enc: &[u8]) -> Option<Vec<u8>> {
    const LIMIT: usize = 1 << 23;
    let mut pos = 0;
    let size = varint(enc, &mut pos)?;
    let command_bytes = varint(enc, &mut pos)?;
    let commands = enc.get(pos..pos.checked_add(command_bytes)?)?;
    let data = &enc[pos + command_bytes..];
    let (mut c, mut d) = (0, 0);
    let take = |d: &mut usize, n: usize| -> Option<&[u8]> {
        let s = data.get(*d..d.checked_add(n)?)?;
        *d += n;
        Some(s)
    };
    if size > LIMIT {
        return None;
    }

    let mut header = [0u8; 128];
    header[..4].copy_from_slice(&(size as u32).to_be_bytes());
    header[8] = 4;
    header[12..24].copy_from_slice(b"mntrRGB XYZ ");
    header[36..40].copy_from_slice(b"acsp");
    header[70..72].copy_from_slice(&[246, 214]);
    header[73] = 1;
    header[78..80].copy_from_slice(&[211, 45]);
    let mut out: Vec<u8> = Vec::new();
    for i in 0..size.min(128) {
        match i {
            8 => header[80..84].copy_from_slice(&out[4..8]),
            41 if out[40] == b'A' => header[41..44].copy_from_slice(b"PPL"),
            41 if out[40] == b'M' => header[41..44].copy_from_slice(b"SFT"),
            42 if out[40..42] == *b"SG" => header[42..44].copy_from_slice(b"I "),
            42 if out[40..42] == *b"SU" => header[42..44].copy_from_slice(b"NW"),
            _ => {}
        }
        out.push(take(&mut d, 1)?[0].wrapping_add(header[i]));
    }
    if size <= 128 {
        return (commands.is_empty() && d == data.len()).then_some(out);
    }

    const TAGS: [&[u8; 4]; 17] = [
        b"cprt", b"wtpt", b"bkpt", b"rXYZ", b"gXYZ", b"bXYZ", b"kXYZ", b"rTRC", b"gTRC", b"bTRC", b"kTRC", b"chad",
        b"desc", b"chrm", b"dmnd", b"dmdd", b"lumi",
    ];
    let tags = varint(commands, &mut c)?;
    if tags != 0 {
        let tags = tags - 1;
        out.extend((tags as u32).to_be_bytes());
        let mut previous_start = 128 + tags.checked_mul(12)?;
        let mut previous_size = 0;
        while c < commands.len() {
            let command = commands[c];
            c += 1;
            let code = usize::from(command & 63);
            let tag: [u8; 4] = match code {
                0 => break,
                1 => take(&mut d, 4)?.try_into().ok()?,
                2 => *b"rTRC",
                3 => *b"rXYZ",
                _ => **TAGS.get(code - 4)?,
            };
            let mut length = previous_size;
            if [b"rXYZ", b"gXYZ", b"bXYZ", b"kXYZ", b"wtpt", b"bkpt", b"lumi"].contains(&&tag) {
                length = 20;
            }
            let start = if command & 64 != 0 { varint(commands, &mut c)? } else { previous_start + previous_size };
            if command & 128 != 0 {
                length = varint(commands, &mut c)?;
            }
            let entry = |out: &mut Vec<u8>, tag: &[u8; 4], start: usize| {
                out.extend_from_slice(tag);
                out.extend((start as u32).to_be_bytes());
                out.extend((length as u32).to_be_bytes());
            };
            entry(&mut out, &tag, start);
            if code == 2 {
                entry(&mut out, b"gTRC", start);
                entry(&mut out, b"bTRC", start);
            }
            if code == 3 {
                entry(&mut out, b"gXYZ", start.checked_add(length)?);
                entry(&mut out, b"bXYZ", start.checked_add(length.checked_mul(2)?)?);
            }
            (previous_start, previous_size) = (start, length);
            if out.len() > size || start > LIMIT || length > LIMIT {
                return None;
            }
        }
    }

    while c < commands.len() {
        let command = commands[c];
        c += 1;
        match command {
            1..=3 => {
                let n = varint(commands, &mut c)?;
                let bytes = take(&mut d, n)?;
                match command {
                    1 => out.extend_from_slice(bytes),
                    _ => out.extend(unshuffle(bytes, if command == 2 { 2 } else { 4 })),
                }
            }
            4 => {
                let flags = *commands.get(c)?;
                c += 1;
                let width = usize::from(flags & 3) + 1;
                let order = (flags >> 2) & 3;
                if width == 3 || order == 3 {
                    return None;
                }
                let stride = if flags & 16 != 0 { varint(commands, &mut c)? } else { width };
                if stride < width || out.is_empty() || (out.len() - 1) / 4 < stride {
                    return None;
                }
                let n = varint(commands, &mut c)?;
                let bytes = take(&mut d, n)?;
                let bytes = if width > 1 { unshuffle(bytes, width) } else { bytes.to_vec() };
                let start = out.len();
                for (i, &residual) in bytes.iter().enumerate() {
                    // The value `n` strides back, big endian.
                    let back = |n: usize| {
                        let at = start + (i - i % width) - stride * n;
                        out[at..at + width].iter().fold(0u32, |v, &b| (v << 8) | u32::from(b))
                    };
                    let (p1, p2, p3) = (back(1), back(2), back(3));
                    let predicted = match order {
                        0 => p1,
                        1 => p1.wrapping_mul(2).wrapping_sub(p2),
                        _ => p1.wrapping_mul(3).wrapping_sub(p2.wrapping_mul(3)).wrapping_add(p3),
                    };
                    let byte = (predicted >> (8 * (width - 1 - i % width))) as u8;
                    out.push(byte.wrapping_add(residual));
                }
            }
            10 => {
                out.extend_from_slice(b"XYZ \0\0\0\0");
                out.extend_from_slice(take(&mut d, 12)?);
            }
            16..=23 => {
                const TYPES: [&[u8; 4]; 8] = [b"XYZ ", b"desc", b"text", b"mluc", b"para", b"curv", b"sf32", b"gbd "];
                out.extend_from_slice(TYPES[usize::from(command - 16)]);
                out.extend([0; 4]);
            }
            _ => return None,
        }
        if out.len() > size {
            return None;
        }
    }
    (d == data.len() && out.len() == size).then_some(out)
}

/// How a frame, or a patch, combines with what is under it.
#[derive(Clone, Copy, Default)]
pub struct Blending {
    pub mode: u32,
    pub alpha: usize,
    pub clamp: bool,
    pub source: usize,
}

pub const REGULAR: u32 = 0;
pub const LOW_FREQUENCY: u32 = 1;
pub const REFERENCE_ONLY: u32 = 2;
pub const SKIP_PROGRESSIVE: u32 = 3;

pub struct FrameHeader {
    pub kind: u32,
    pub vardct: bool,
    pub noise: bool,
    pub patches: bool,
    pub splines: bool,
    pub use_dc_frame: bool,
    pub smooth_dc: bool,
    pub ycbcr: bool,
    /// Log2 of the subsampling of each colour channel, horizontally and vertically.
    pub shifts: [(usize, usize); 3],
    pub upsampling: usize,
    pub extra_upsampling: Vec<usize>,
    pub group_dim: usize,
    pub x_qm_scale: u32,
    pub b_qm_scale: u32,
    pub passes: usize,
    /// How far the coefficients of each pass but the last are shifted up.
    pub pass_shifts: Vec<u32>,
    /// (downsampling factor reached, index of the pass that reaches it).
    pub downsampling: Vec<(u32, usize)>,
    pub dc_level: usize,
    /// Where the frame goes on the canvas, and its size there.
    pub x0: i64,
    pub y0: i64,
    pub width: usize,
    pub height: usize,
    /// For the colour channels, then each extra channel.
    pub blending: Vec<Blending>,
    /// Duration in animation ticks.
    pub duration: u32,
    pub is_last: bool,
    pub save_as: usize,
    pub save_before_colour: bool,
    pub filter: LoopFilter,
}

fn loop_filter(br: &mut Bits, modular: bool) -> Result<LoopFilter> {
    let mut f = LoopFilter::default();
    if br.bool() {
        return Ok(f);
    }
    if br.bool() {
        if br.bool() {
            let mut weights = [(0.0, 0.0); 3];
            for w in &mut weights {
                *w = (half(br)?, half(br)?);
                if (1.0 + (w.0 + w.1) * 4.0).abs() < 1e-8 {
                    return Err(corrupt());
                }
            }
            f.gaborish = Some(weights);
        }
    } else {
        f.gaborish = None;
    }
    f.iterations = br.read(2);
    if f.iterations > 0 {
        if !modular && br.bool() {
            for s in &mut f.sharpness {
                *s = half(br)?;
            }
        }
        if br.bool() {
            for s in &mut f.channel_scale {
                *s = half(br)?;
            }
            br.read(32); // zeroflush thresholds, which have no effect
        }
        if br.bool() {
            if !modular {
                f.quant_mul = half(br)?;
            }
            f.pass0_scale = half(br)?;
            f.pass2_scale = half(br)?;
            f.border_mul = half(br)?;
        }
        if modular {
            f.modular_sigma = half(br)?;
            if f.modular_sigma < 1e-8 {
                return Err(corrupt());
            }
        }
    }
    extensions(br)?;
    Ok(f)
}

fn blending(br: &mut Bits, extras: usize, partial: bool) -> Result<Blending> {
    let mut b = Blending { mode: br.u32([(0, 0), (1, 0), (2, 0), (3, 2)]), ..Blending::default() };
    if b.mode > 4 {
        return Err(corrupt());
    }
    let uses_alpha = extras > 0 && matches!(b.mode, 2 | 3);
    if uses_alpha {
        b.alpha = br.u32([(0, 0), (1, 0), (2, 0), (3, 3)]) as usize;
        if b.alpha >= extras {
            return Err(corrupt());
        }
    }
    if uses_alpha || b.mode == 4 {
        b.clamp = br.bool();
    }
    if b.mode != 0 || partial {
        b.source = br.read(2) as usize;
    }
    Ok(b)
}

impl FrameHeader {
    pub fn read(br: &mut Bits, image: &ImageHeader) -> Result<FrameHeader> {
        let extras = image.extra.len();
        let mut f = FrameHeader {
            kind: REGULAR,
            vardct: true,
            noise: false,
            patches: false,
            splines: false,
            use_dc_frame: false,
            smooth_dc: true,
            ycbcr: false,
            shifts: [(0, 0); 3],
            upsampling: 1,
            extra_upsampling: image.extra.iter().map(|e| 1 << e.dim_shift).collect(),
            group_dim: 256,
            x_qm_scale: if image.xyb { 3 } else { 2 },
            b_qm_scale: 2,
            passes: 1,
            pass_shifts: Vec::new(),
            downsampling: Vec::new(),
            dc_level: 0,
            x0: 0,
            y0: 0,
            width: image.width,
            height: image.height,
            blending: vec![Blending::default(); 1 + extras],
            duration: 0,
            is_last: true,
            save_as: 0,
            save_before_colour: false,
            filter: LoopFilter::default(),
        };
        if br.bool() {
            return Ok(f);
        }
        f.kind = br.read(2);
        f.vardct = !br.bool();
        let flags = br.u64();
        f.noise = flags & 1 != 0;
        f.splines = flags & 16 != 0;
        f.patches = flags & 2 != 0;
        f.use_dc_frame = flags & 32 != 0;
        f.smooth_dc = flags & (32 | 128) == 0;
        if !image.xyb {
            f.ycbcr = br.bool();
        }
        if f.ycbcr && !f.use_dc_frame {
            let modes: [(usize, usize); 3] =
                std::array::from_fn(|_| [(0, 0), (1, 1), (1, 0), (0, 1)][br.read(2) as usize]);
            // Each mode is a sampling factor; what counts is how much less than the largest.
            let most = |axis: fn((usize, usize)) -> usize| modes.iter().map(|&m| axis(m)).max().unwrap_or(0);
            let (h, v) = (most(|m| m.0), most(|m| m.1));
            f.shifts = modes.map(|m| (h - m.0, v - m.1));
        }
        if !f.use_dc_frame {
            f.upsampling = 1 << br.read(2);
            for (u, e) in f.extra_upsampling.iter_mut().zip(&image.extra) {
                *u = (1 << br.read(2)) << e.dim_shift;
                if *u < f.upsampling || *u > 8 {
                    return Err(corrupt());
                }
            }
        }
        if !f.vardct {
            f.group_dim = 128 << br.read(2);
        }
        (f.x_qm_scale, f.b_qm_scale) = if f.vardct && image.xyb { (br.read(3), br.read(3)) } else { (2, 2) };
        if f.kind != REFERENCE_ONLY {
            f.passes = br.u32([(1, 0), (2, 0), (3, 0), (4, 3)]) as usize;
            if f.passes != 1 {
                let count = br.u32([(0, 0), (1, 0), (2, 0), (3, 1)]) as usize;
                if count >= f.passes {
                    return Err(corrupt());
                }
                f.pass_shifts = (1..f.passes).map(|_| br.read(2)).collect();
                let factors: Vec<u32> = (0..count).map(|_| 1 << br.read(2)).collect();
                f.downsampling =
                    factors.into_iter().map(|d| (d, br.u32([(0, 0), (1, 0), (2, 0), (0, 3)]) as usize)).collect();
            }
        }
        if f.kind == LOW_FREQUENCY {
            f.dc_level = br.read(2) as usize + 1;
        }
        let mut partial = false;
        let cropped = f.kind != LOW_FREQUENCY && br.bool();
        if cropped {
            const RANGES: [(u32, u32); 4] = [(0, 8), (256, 11), (2304, 14), (18688, 30)];
            let positioned = f.kind != REFERENCE_ONLY;
            if positioned {
                let signed = |br: &mut Bits| {
                    let v = br.u32(RANGES);
                    i64::from(v >> 1) ^ -i64::from(v & 1)
                };
                (f.x0, f.y0) = (signed(br), signed(br));
            }
            (f.width, f.height) = (br.u32(RANGES) as usize, br.u32(RANGES) as usize);
            if f.width == 0 || f.height == 0 {
                return Err(corrupt());
            }
            // Callers budget memory by the picture's size, so a layer may not dwarf it.
            let canvas = image.width as u64 * image.height as u64;
            if f.width as u64 * f.height as u64 > (4 * canvas).max(1 << 22) {
                return Err(Error::unsupported("JPEG XL: a layer much larger than the picture"));
            }
            partial = positioned
                && (f.x0 > 0
                    || f.y0 > 0
                    || f.width as i64 + f.x0 < image.width as i64
                    || f.height as i64 + f.y0 < image.height as i64);
        }
        let shown = f.kind == REGULAR || f.kind == SKIP_PROGRESSIVE;
        if shown {
            for b in &mut f.blending {
                *b = blending(br, extras, partial)?;
            }
            if image.animation.is_some() {
                f.duration = br.u32([(0, 0), (1, 0), (0, 8), (0, 32)]);
                if image.timecodes {
                    br.read(32);
                }
            }
            f.is_last = br.bool();
        } else {
            f.is_last = false;
        }
        if f.kind != LOW_FREQUENCY && !f.is_last {
            f.save_as = br.read(2) as usize;
        }
        if f.kind == LOW_FREQUENCY {
            f.save_before_colour = true;
        } else if f.kind == REFERENCE_ONLY || (f.can_be_referenced() && f.blending[0].mode == 0 && !partial) {
            f.save_before_colour = br.bool();
        }
        name(br);
        f.filter = loop_filter(br, !f.vardct)?;
        extensions(br)?;
        br.check()?;
        Ok(f)
    }

    pub fn can_be_referenced(&self) -> bool {
        !self.is_last && self.kind != LOW_FREQUENCY && (self.duration == 0 || self.save_as != 0)
    }

    /// The range of channel shifts a pass carries.
    pub fn shift_bracket(&self, pass: usize) -> (i32, i32) {
        let (mut low, mut high) = (3, 2);
        for i in 0..self.passes {
            for &(factor, last) in &self.downsampling {
                if i == last {
                    low = factor.trailing_zeros() as i32;
                }
            }
            if i == self.passes - 1 {
                low = 0;
            }
            if i == pass {
                break;
            }
            high = low - 1;
        }
        (low, high)
    }
}

fn lowest_bit(i: usize) -> usize {
    if i == 0 { 0 } else { 1 << i.trailing_zeros() }
}

/// A permutation of `size` entries whose first `skip` stay in place, as a Lehmer code.
pub fn permutation(br: &mut Bits, reader: &mut Reader, skip: usize, size: usize) -> Result<Vec<usize>> {
    let context = |v: u32| (u32::BITS - v.leading_zeros()).min(7) as usize;
    let end = (reader.get(br, context(size as u32)) as usize).saturating_add(skip);
    if end > size {
        return Err(corrupt());
    }
    // How many unused entries each node of a Fenwick tree covers, so that picking the n-th one stays cheap.
    let free = size - skip;
    let mut tree: Vec<usize> = (0..=free).map(lowest_bit).collect();
    let mut used = vec![false; free];
    let mut order: Vec<usize> = (0..skip).collect();
    let mut last = 0;
    for i in skip..end {
        last = reader.get(br, context(last));
        br.check()?;
        if last as usize >= size - i {
            return Err(corrupt());
        }
        let (mut at, mut left) = (0, last as usize);
        let mut step = (free + 1).next_power_of_two() / 2;
        while step > 0 {
            if at + step <= free && tree[at + step] <= left {
                at += step;
                left -= tree[at];
            }
            step /= 2;
        }
        used[at] = true;
        order.push(skip + at);
        let mut node = at + 1;
        while node <= free {
            tree[node] -= 1;
            node += lowest_bit(node);
        }
    }
    order.extend((0..free).filter(|&i| !used[i]).map(|i| skip + i));
    Ok(order)
}

/// The table of contents: where each section is, in logical order, as (offset, length) after the table.
pub fn toc(br: &mut Bits, entries: usize) -> Result<Vec<(usize, usize)>> {
    let mut order = None;
    if br.bool() {
        let code = Code::read(br, 8)?;
        let mut reader = Reader::new(&code, br, 0);
        order = Some(permutation(br, &mut reader, 0, entries)?);
        reader.finish()?;
    }
    br.align();
    let mut offset = 0usize;
    let mut sections = Vec::with_capacity(entries);
    for _ in 0..entries {
        let len = br.u32([(0, 10), (1024, 14), (17408, 22), (4_211_712, 30)]) as usize;
        sections.push((offset, len));
        offset = offset.checked_add(len).ok_or_else(corrupt)?;
        br.check()?;
    }
    br.align();
    Ok(match order {
        Some(order) => order.into_iter().map(|i| sections[i]).collect(),
        None => sections,
    })
}
