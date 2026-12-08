//! Lossy frames: a DC image coded with Modular, then variable-size DCT coefficients in groups.

use super::entropy::{Bits, Code, Reader, corrupt};
use super::filters::{LoopFilter, smooth_dc};
use super::header::{FrameHeader, permutation};
use super::modular::{Channel, Model, Stream};
use super::quant::{Encoding, SIZE, TABLES, half};
use super::transform::{Bases, ORDER_OF, ORDERS, SHAPE, STRATEGIES, TABLE_OF, layout, natural_order};
use rc_core::error::{Error, Result};

const NONZERO_BUCKETS: usize = 37;
const DENSITY_CONTEXTS: usize = 458;
/// What an unset block holds in the strategy map.
const FREE: u8 = 255;
/// Marks a block covered by a varblock that starts elsewhere.
const COVERED: u8 = 128;

struct BlockContexts {
    dc_thresholds: [Vec<i32>; 3],
    qf_thresholds: Vec<u32>,
    map: Vec<u8>,
    count: usize,
}

pub struct Global {
    global_scale: u32,
    quant_dc: u32,
    dc_quant: [f32; 3],
    contexts: BlockContexts,
    colour_factor: u32,
    base_x: f32,
    base_b: f32,
    dc_x: i32,
    dc_b: i32,
}

/// The steps of the low-frequency values of X, Y and B.
pub fn dc_quant(br: &mut Bits) -> Result<[f32; 3]> {
    let mut steps = [1.0 / 4096.0, 1.0 / 512.0, 1.0 / 256.0];
    if !br.bool() {
        for q in &mut steps {
            *q = half(br)? / 128.0;
            if *q < 1e-8 {
                return Err(corrupt());
            }
        }
    }
    Ok(steps)
}

fn unpack(v: u32) -> i32 {
    ((v >> 1) ^ (v & 1).wrapping_neg()) as i32
}

impl Global {
    /// Read what follows the DC steps in the first section.
    pub fn read(br: &mut Bits, dc_quant: [f32; 3]) -> Result<Global> {
        let global_scale = br.u32([(1, 11), (2049, 11), (4097, 12), (8193, 16)]);
        let quant_dc = br.u32([(16, 0), (1, 5), (1, 8), (1, 16)]);
        let contexts = if br.bool() {
            #[rustfmt::skip]
            let map = vec![
                0, 1, 2, 2, 3, 3, 4, 5, 6, 6, 6, 6, 6,
                7, 8, 9, 9, 10, 11, 12, 13, 14, 14, 14, 14, 14,
                7, 8, 9, 9, 10, 11, 12, 13, 14, 14, 14, 14, 14,
            ];
            BlockContexts { dc_thresholds: Default::default(), qf_thresholds: Vec::new(), map, count: 15 }
        } else {
            let mut dc_thresholds: [Vec<i32>; 3] = Default::default();
            let mut dc_count = 1;
            for t in &mut dc_thresholds {
                let n = br.read(4);
                *t = (0..n).map(|_| unpack(br.u32([(0, 4), (16, 8), (272, 16), (65808, 32)]))).collect();
                dc_count *= t.len() + 1;
            }
            let n = br.read(4);
            let qf_thresholds: Vec<u32> =
                (0..n).map(|_| br.u32([(0, 2), (4, 3), (12, 5), (44, 8)]).wrapping_add(1)).collect();
            if dc_count * (qf_thresholds.len() + 1) > 64 {
                return Err(corrupt());
            }
            let size = 3 * ORDERS * dc_count * (qf_thresholds.len() + 1);
            let (map, count) = super::entropy::read_context_map(br, size)?;
            if count > 16 {
                return Err(corrupt());
            }
            BlockContexts { dc_thresholds, qf_thresholds, map, count }
        };
        let mut g = Global {
            global_scale,
            quant_dc,
            dc_quant,
            contexts,
            colour_factor: 84,
            base_x: 0.0,
            base_b: 1.0,
            dc_x: 0,
            dc_b: 0,
        };
        if !br.bool() {
            g.colour_factor = br.u32([(84, 0), (256, 0), (2, 8), (258, 16)]);
            g.base_x = half(br)?;
            g.base_b = half(br)?;
            if g.base_x.abs() > 4.0 || g.base_b.abs() > 4.0 {
                return Err(corrupt());
            }
            g.dc_x = br.read(8) as i32 - 128;
            g.dc_b = br.read(8) as i32 - 128;
        }
        br.check()?;
        Ok(g)
    }

    /// How much of Y goes into X and B where no tile says otherwise.
    pub fn correlation(&self) -> (f32, f32) {
        (self.base_x, self.base_b)
    }

    fn dc_steps(&self) -> [f32; 3] {
        let inverse = 65536.0 / self.global_scale as f32 / self.quant_dc as f32;
        self.dc_quant.map(|q| q * inverse)
    }
}

/// The per-block side of a frame, filled in one DC group at a time.
pub struct Blocks {
    pub width: usize,
    pub height: usize,
    /// DC values of X (or Cb), Y and B (or Cr), each at its own subsampled size but `width` apart.
    pub dc: [Vec<f32>; 3],
    dc_context: Vec<u8>,
    pub strategy: Vec<u8>,
    pub quant: Vec<u32>,
    pub sharpness: Vec<u8>,
    /// Chroma-from-luma factors per 64x64 tile.
    from_luma: [Vec<i32>; 2],
    tiles_across: usize,
}

impl Blocks {
    pub fn new(width: usize, height: usize) -> Blocks {
        let n = width * height;
        let tiles = width.div_ceil(8) * height.div_ceil(8);
        Blocks {
            width,
            height,
            dc: std::array::from_fn(|_| vec![0.0; n]),
            dc_context: vec![0; n],
            strategy: vec![FREE; n],
            quant: vec![1; n],
            sharpness: vec![0; n],
            from_luma: std::array::from_fn(|_| vec![0; tiles]),
            tiles_across: width.div_ceil(8),
        }
    }
}

/// Where a DC group is, in blocks.
#[derive(Clone, Copy)]
pub struct Rect {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

pub fn read_dc(
    br: &mut Bits,
    g: &Global,
    header: &FrameHeader,
    blocks: &mut Blocks,
    r: Rect,
    id: usize,
    model: Option<&Model>,
) -> Result<()> {
    let extra = br.read(2);
    let channel = |c: usize| {
        let (h, v) = header.shifts[c];
        Channel::new(r.w >> h, r.h >> v)
    };
    let mut stream = Stream::new(vec![channel(1), channel(0), channel(2)], 32);
    stream.decode(br, 1 + id, usize::MAX, model)?;
    br.check()?;
    stream.restore()?;
    let got = &stream.channels;
    if got.len() != 3 || [(0, 1), (1, 0), (2, 2)].iter().any(|&(at, c)| got[at].data.len() != channel(c).data.len()) {
        return Err(corrupt());
    }
    let steps = g.dc_steps().map(|s| s / (1 << extra) as f32);
    let from_luma =
        [g.base_x + g.dc_x as f32 / g.colour_factor as f32, g.base_b + g.dc_b as f32 / g.colour_factor as f32];
    for c in 0..3 {
        let (h, v) = header.shifts[c];
        let source = &got[[1, 0, 2][c]];
        for y in 0..source.h {
            for x in 0..source.w {
                let at = ((r.y >> v) + y) * blocks.width + (r.x >> h) + x;
                let mut value = source.data[y * source.w + x] as f32 * steps[c];
                if c != 1 && header.shifts == [(0, 0); 3] {
                    let luma = got[0].data[y * source.w + x] as f32 * steps[1];
                    value += luma * from_luma[c / 2];
                }
                blocks.dc[c][at] = value;
            }
        }
    }
    let t = &g.contexts.dc_thresholds;
    if t.iter().any(|t| !t.is_empty()) {
        let bucket = |c: usize, x: usize, y: usize| {
            let (h, v) = header.shifts[c];
            let source = &got[[1, 0, 2][c]];
            let value = source.data[(y >> v) * source.w + (x >> h)];
            t[c].iter().filter(|&&t| value > t).count()
        };
        for y in 0..r.h {
            for x in 0..r.w {
                let b = (bucket(0, x, y) * (t[2].len() + 1) + bucket(2, x, y)) * (t[1].len() + 1) + bucket(1, x, y);
                blocks.dc_context[(r.y + y) * blocks.width + r.x + x] = b as u8;
            }
        }
    }
    Ok(())
}

/// Smooth the DC image once every group of it is read.
pub fn finish_dc(g: &Global, blocks: &mut Blocks) {
    smooth_dc(&mut blocks.dc, blocks.width, blocks.height, g.dc_steps());
}

/// Chroma-from-luma maps, transform choices, quantizers and filter strengths of a DC group.
pub fn read_metadata(
    br: &mut Bits,
    header: &FrameHeader,
    blocks: &mut Blocks,
    r: Rect,
    id: usize,
    model: Option<&Model>,
) -> Result<()> {
    let bits = usize::BITS - (r.w * r.h - 1).leading_zeros();
    let count = br.read(bits) as usize + 1;
    let (tw, th) = (r.w.div_ceil(8), r.h.div_ceil(8));
    let channels = vec![Channel::new(tw, th), Channel::new(tw, th), Channel::new(count, 2), Channel::new(r.w, r.h)];
    let mut stream = Stream::new(channels, 32);
    stream.decode(br, id, usize::MAX, model)?;
    br.check()?;
    stream.restore()?;
    let got = &stream.channels;
    let sizes = [tw * th, tw * th, count * 2, r.w * r.h];
    if got.len() != 4 || got.iter().zip(sizes).any(|(c, n)| c.data.len() != n) {
        return Err(corrupt());
    }
    for c in 0..2 {
        for y in 0..th {
            for x in 0..tw {
                let at = (r.y / 8 + y) * blocks.tiles_across + r.x / 8 + x;
                blocks.from_luma[c][at] = got[c].data[y * tw + x].clamp(-128, 127);
            }
        }
    }
    let mut next = 0;
    for y in 0..r.h {
        for x in 0..r.w {
            let at = (r.y + y) * blocks.width + r.x + x;
            let sharpness = got[3].data[y * r.w + x];
            blocks.sharpness[at] = u8::try_from(sharpness).ok().filter(|&s| s < 8).ok_or_else(corrupt)?;
            if blocks.strategy[at] != FREE {
                continue;
            }
            if next >= count {
                return Err(corrupt());
            }
            let strategy = usize::try_from(got[2].data[next]).ok().filter(|&s| s < STRATEGIES).ok_or_else(corrupt)?;
            let (rows, cols) = SHAPE[strategy];
            if (rows > 1 || cols > 1) && header.shifts != [(0, 0); 3] {
                return Err(corrupt());
            }
            // A varblock stays inside its group and the DC group.
            if (r.x + x) % 32 + cols > 32 || (r.y + y) % 32 + rows > 32 || x + cols > r.w || y + rows > r.h {
                return Err(corrupt());
            }
            let quant = 1 + got[2].data[count + next].clamp(0, 255) as u32;
            for iy in 0..rows {
                for ix in 0..cols {
                    let b = at + iy * blocks.width + ix;
                    if blocks.strategy[b] != FREE {
                        return Err(corrupt());
                    }
                    blocks.strategy[b] = strategy as u8 | if ix + iy > 0 { COVERED } else { 0 };
                    blocks.quant[b] = quant;
                }
            }
            next += 1;
        }
    }
    Ok(())
}

struct Pass {
    /// For each order kind and channel, where the k-th coded coefficient goes.
    orders: Vec<[Vec<u32>; 3]>,
    code: Code,
}

pub struct HighFrequencies {
    steps: Vec<Vec<f32>>,
    passes: Vec<Pass>,
    histograms: usize,
}

/// Read the quantization matrices, coefficient orders and codes.
pub fn read_hf_global(
    br: &mut Bits,
    g: &Global,
    blocks: &Blocks,
    groups: usize,
    lf_groups: usize,
    passes: usize,
    model: Option<&Model>,
) -> Result<HighFrequencies> {
    let mut used = [false; STRATEGIES];
    for &s in &blocks.strategy {
        if s < COVERED {
            used[usize::from(s)] = true;
        }
    }
    let mut encodings: Vec<Encoding> = (0..TABLES).map(|_| Encoding::Library).collect();
    if !br.bool() {
        for (table, encoding) in encodings.iter_mut().enumerate() {
            *encoding = match Encoding::read(br, table)? {
                Some(e) => e,
                None => {
                    let scale = half(br)?;
                    if scale < 1e-8 {
                        return Err(corrupt());
                    }
                    let (rows, cols) = (SIZE[table].0 * 8, SIZE[table].1 * 8);
                    let mut stream = Stream::new(vec![Channel::new(rows, cols); 3], 32);
                    stream.decode(br, 1 + 3 * lf_groups + table, usize::MAX, model)?;
                    br.check()?;
                    stream.restore()?;
                    let values: Vec<i32> = stream.channels.iter().flat_map(|c| c.data.iter().copied()).collect();
                    if values.len() != 3 * rows * cols || values.iter().any(|&v| v <= 0) {
                        return Err(corrupt());
                    }
                    Encoding::Raw(values.into_iter().map(|v| v as f32 * scale).collect())
                }
            };
            br.check()?;
        }
    }
    let mut steps = vec![Vec::new(); TABLES];
    for s in 0..STRATEGIES {
        let t = TABLE_OF[s];
        if used[s] && steps[t].is_empty() {
            steps[t] = encodings[t].steps(t)?;
        }
    }
    let bits = usize::BITS - (groups - 1).leading_zeros();
    let histograms = br.read(bits) as usize + 1;
    br.check()?;

    let passes = (0..passes).map(|_| read_pass_codes(br, g, &used, histograms)).collect::<Result<_>>()?;
    Ok(HighFrequencies { steps, passes, histograms })
}

/// The coefficient orders and codes of one pass.
fn read_pass_codes(br: &mut Bits, g: &Global, used: &[bool; STRATEGIES], histograms: usize) -> Result<Pass> {
    let custom = br.u32([(0x5F, 0), (0x13, 0), (0, 0), (0, ORDERS as u32)]);
    let code = if custom != 0 { Some(Code::read(br, 8)?) } else { None };
    let mut reader = code.as_ref().map(|c| Reader::new(c, br, 0));
    let mut orders: Vec<[Vec<u32>; 3]> = vec![Default::default(); ORDERS];
    let mut seen = [false; ORDERS];
    for s in 0..STRATEGIES {
        let o = ORDER_OF[s];
        if std::mem::replace(&mut seen[o], true) {
            continue;
        }
        let wanted = (0..STRATEGIES).any(|t| used[t] && ORDER_OF[t] == o);
        let natural = if wanted { natural_order(s) } else { Vec::new() };
        let (cy, cx) = layout(s);
        for c in 0..3 {
            orders[o][c] = match &mut reader {
                Some(reader) if custom & (1 << o) != 0 => {
                    let order = permutation(br, reader, cx * cy, cx * cy * 64)?;
                    if wanted { order.into_iter().map(|k| natural[k]).collect() } else { Vec::new() }
                }
                _ => natural.clone(),
            };
        }
    }
    if let Some(reader) = &reader {
        reader.finish()?;
    }
    let contexts = histograms * g.contexts.count * (NONZERO_BUCKETS + DENSITY_CONTEXTS);
    let mut code = Code::read(br, contexts)?;
    // Damaged data can ask for a few contexts past the end.
    code.pad(16);
    br.check()?;
    Ok(Pass { orders, code })
}

pub(crate) fn nonzero_context(left: usize) -> usize {
    match left {
        0..=1 => 0,
        2 => 31,
        3..=4 => 62,
        5..=8 => 93,
        9..=12 => 123,
        13..=20 => 152,
        21..=32 => 180,
        _ => 206,
    }
}

pub(crate) fn frequency_context(k: usize) -> usize {
    match k {
        0 => 0,
        1..=15 => k - 1,
        16..=31 => 15 + (k - 16) / 2,
        _ => 23 + (k - 32) / 4,
    }
}

/// How one colour channel's coefficients are scaled for a frame.
pub struct Scales {
    pub x: f32,
    pub b: f32,
    /// What a quantized 1 stands for in each channel, and the pull on larger values.
    pub bias: [f32; 4],
}

/// The quantized coefficients of a group, each channel's varblocks one after another in raster order.
pub fn empty_coefficients(header: &FrameHeader, r: Rect) -> [Vec<i32>; 3] {
    std::array::from_fn(|c| {
        let (h, v) = header.shifts[c];
        vec![0; (r.w >> h) * (r.h >> v) * 64]
    })
}

/// Add one pass's coefficients of a group, `r` being the group in blocks.
#[allow(clippy::too_many_arguments)]
pub fn read_coefficients(
    br: &mut Bits,
    g: &Global,
    hf: &HighFrequencies,
    header: &FrameHeader,
    blocks: &Blocks,
    r: Rect,
    pass: usize,
    coefficients: &mut [Vec<i32>; 3],
) -> Result<()> {
    let bits = usize::BITS - (hf.histograms - 1).leading_zeros();
    let set = br.read(bits) as usize;
    if set >= hf.histograms {
        return Err(corrupt());
    }
    let offset = set * g.contexts.count * (NONZERO_BUCKETS + DENSITY_CONTEXTS);
    let codes = &hf.passes[pass];
    let shift = header.pass_shifts.get(pass).copied().unwrap_or(0);
    let mut reader = Reader::new(&codes.code, br, 0);
    let mut counts = [[0u32; 32 * 32]; 3];
    let mut cursor = [0usize; 3];

    for by in 0..r.h {
        for bx in 0..r.w {
            let at = (r.y + by) * blocks.width + r.x + bx;
            let strategy = blocks.strategy[at];
            if strategy >= COVERED {
                continue;
            }
            let strategy = usize::from(strategy);
            let (rows, cols) = SHAPE[strategy];
            let covered = rows * cols;
            let log = covered.trailing_zeros() as usize;
            let size = covered * 64;
            let quant = blocks.quant[at];
            let order_kind = ORDER_OF[strategy];

            for c in [1, 0, 2] {
                let (h, v) = header.shifts[c];
                if bx >> h << h != bx || by >> v << v != by {
                    continue;
                }
                let (x, y) = (bx >> h, by >> v);
                let counts = &mut counts[c];
                let here = y * 32 + x;
                let predicted = match (x, y) {
                    (0, 0) => 32,
                    (0, _) => counts[here - 32],
                    (_, 0) => counts[here - 1],
                    _ => (counts[here - 32] + counts[here - 1]).div_ceil(2),
                } as usize;

                let t = &g.contexts;
                let qf = t.qf_thresholds.iter().filter(|&&q| quant > q).count();
                let dc_count: usize = t.dc_thresholds.iter().map(|d| d.len() + 1).product();
                let mut index = [1, 0, 2][c] * ORDERS + order_kind;
                index = index * (t.qf_thresholds.len() + 1) + qf;
                index = index * dc_count + usize::from(blocks.dc_context[at]);
                let block_context = usize::from(t.map[index]);

                let predicted = predicted.min(64);
                let bucket = if predicted < 8 { predicted } else { 4 + predicted / 2 };
                let mut left = reader.get(br, offset + bucket * t.count + block_context) as usize;
                if left > size - covered {
                    return Err(corrupt());
                }
                for iy in 0..rows {
                    for ix in 0..cols {
                        counts[here + iy * 32 + ix] = ((left + covered - 1) >> log) as u32;
                    }
                }
                let base = offset + t.count * NONZERO_BUCKETS + DENSITY_CONTEXTS * block_context;
                let order = &codes.orders[order_kind][c];
                let values = &mut coefficients[c][cursor[c]..][..size];
                cursor[c] += size;
                let mut previous = usize::from(left <= size / 16);
                for k in covered..size {
                    if left == 0 {
                        break;
                    }
                    let context = base
                        + (nonzero_context((left + covered - 1) >> log) + frequency_context(k >> log)) * 2
                        + previous;
                    let q = unpack(reader.get(br, context));
                    previous = usize::from(q != 0);
                    left -= previous;
                    let position = order[k] as usize;
                    values[position] = values[position].wrapping_add(q.wrapping_shl(shift));
                }
                if left != 0 {
                    return Err(corrupt());
                }
                br.check()?;
            }
        }
    }
    reader.finish().map_err(|_| Error::invalid("corrupt JPEG XL data"))
}

/// Dequantize a group's coefficients and turn them into the group's planes.
#[allow(clippy::too_many_arguments)]
pub fn reconstruct(
    g: &Global,
    hf: &HighFrequencies,
    header: &FrameHeader,
    blocks: &Blocks,
    r: Rect,
    scales: &Scales,
    bases: &Bases,
    quantized: &[Vec<i32>; 3],
) -> [Vec<f32>; 3] {
    let stride = r.w * 8;
    let mut out: [Vec<f32>; 3] = std::array::from_fn(|c| vec![0.0; quantized[c].len()]);
    let mut cursor = [0usize; 3];
    let inverse_scale = 65536.0 / g.global_scale as f32;
    let bias = scales.bias;

    for by in 0..r.h {
        for bx in 0..r.w {
            let at = (r.y + by) * blocks.width + r.x + bx;
            let strategy = blocks.strategy[at];
            if strategy >= COVERED {
                continue;
            }
            let strategy = usize::from(strategy);
            let (rows, cols) = SHAPE[strategy];
            let size = rows * cols * 64;
            let mut coefficients: [Vec<f32>; 3] = Default::default();
            for c in [1, 0, 2] {
                let (h, v) = header.shifts[c];
                if bx >> h << h != bx || by >> v << v != by {
                    continue;
                }
                let table = &hf.steps[TABLE_OF[strategy]][c * size..][..size];
                let scale = inverse_scale / blocks.quant[at] as f32 * [scales.x, 1.0, scales.b][c];
                let values = &quantized[c][cursor[c]..][..size];
                cursor[c] += size;
                coefficients[c] = values
                    .iter()
                    .zip(table)
                    .map(|(&q, &step)| {
                        let adjusted = match q {
                            0 => 0.0,
                            1 => bias[c],
                            -1 => -bias[c],
                            _ => q as f32 - bias[3] / q as f32,
                        };
                        adjusted * step * scale
                    })
                    .collect();
            }

            // Y predicts the other two, unless they are subsampled.
            if header.shifts == [(0, 0); 3] {
                let tile = (r.y + by) / 8 * blocks.tiles_across + (r.x + bx) / 8;
                let factors = [
                    g.base_x + blocks.from_luma[0][tile] as f32 / g.colour_factor as f32,
                    g.base_b + blocks.from_luma[1][tile] as f32 / g.colour_factor as f32,
                ];
                let [x, y, b] = &mut coefficients;
                for (other, factor) in [(x, factors[0]), (b, factors[1])] {
                    for (o, &l) in other.iter_mut().zip(y.iter()) {
                        *o += factor * l;
                    }
                }
            }
            for c in 0..3 {
                if coefficients[c].is_empty() {
                    continue;
                }
                let (h, v) = header.shifts[c];
                let dc_at = ((r.y + by) >> v) * blocks.width + ((r.x + bx) >> h);
                bases.lowest_frequencies(strategy, &blocks.dc[c][dc_at..], blocks.width, &mut coefficients[c]);
                let plane_stride = stride >> h;
                let corner = (by >> v) * 8 * plane_stride + (bx >> h) * 8;
                bases.samples(strategy, &coefficients[c], &mut out[c][corner..], plane_stride);
            }
        }
    }
    out
}

/// The filters that follow reconstruction, with the per-block strength of the edge-preserving one.
pub fn sigmas(g: &Global, filter: &LoopFilter, blocks: &Blocks) -> Vec<f32> {
    let scale = g.global_scale as f32 / 65536.0;
    (0..blocks.width * blocks.height)
        .map(|b| {
            let numerator = filter.quant_mul / (scale * blocks.quant[b] as f32 * -1.171_572_9);
            1.0 / (numerator * filter.sharpness[usize::from(blocks.sharpness[b])]).min(-1e-4)
        })
        .collect()
}
