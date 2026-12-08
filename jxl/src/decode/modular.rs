//! The Modular image coder: channels predicted pixel by pixel in contexts chosen by a decision tree, then the
//! reversible transforms (colour and palette) undone.

use super::entropy::{Bits, Code, Reader, corrupt};
use crate::predict::{Weighted, WeightedParams};
use rc_core::error::Result;

#[derive(Clone)]
pub struct Channel {
    pub w: usize,
    pub h: usize,
    pub data: Vec<i32>,
    /// Log2 of how much smaller than the picture the channel is, each way; negative for a palette.
    pub hshift: i32,
    pub vshift: i32,
}

impl Channel {
    pub fn new(w: usize, h: usize) -> Channel {
        Channel { w, h, data: vec![0; w * h], hshift: 0, vshift: 0 }
    }

    pub fn shifted(w: usize, h: usize, hshift: i32, vshift: i32) -> Channel {
        Channel { hshift, vshift, ..Channel::new(w, h) }
    }
}

enum Node {
    Split { property: usize, value: i32, above: usize, rest: usize },
    Leaf { context: usize, predictor: u32, offset: i32, multiplier: u32 },
}

/// A decision tree and the codes its leaves use.
pub struct Model {
    tree: Vec<Node>,
    code: Code,
    properties: usize,
    weighted: bool,
}

const PROPERTIES: usize = 16;

fn unpack(v: u32) -> i32 {
    ((v >> 1) ^ (v & 1).wrapping_neg()) as i32
}

/// Splits on the longest path of a decision tree.
const MAX_DEPTH: usize = 512;

impl Model {
    pub fn read(br: &mut Bits, limit: usize) -> Result<Model> {
        let code = Code::read(br, 6)?;
        let mut reader = Reader::new(&code, br, 0);
        let mut tree = Vec::new();
        let (mut pending, mut leaves) = (1usize, 0);
        let (mut properties, mut weighted) = (PROPERTIES, false);
        // Nodes come level by level; every pixel walks one path, so the paths are kept short.
        let mut depths = std::collections::VecDeque::from([0]);
        while let Some(depth) = depths.pop_front() {
            br.check()?;
            if tree.len() > limit.min(1 << 20) {
                return Err(corrupt());
            }
            pending -= 1;
            let property = reader.get(br, 1);
            if property > 256 {
                return Err(corrupt());
            }
            if property == 0 {
                let predictor = reader.get(br, 2);
                let offset = unpack(reader.get(br, 3));
                let log = reader.get(br, 4);
                let bits = reader.get(br, 5);
                if predictor >= 14 || log >= 31 || u64::from(bits) >= (1u64 << (31 - log)) - 1 {
                    return Err(corrupt());
                }
                weighted |= predictor == 6;
                tree.push(Node::Leaf { context: leaves, predictor, offset, multiplier: (bits + 1) << log });
                leaves += 1;
            } else {
                let property = property as usize - 1;
                weighted |= property == 15;
                properties = properties.max(property + 1);
                let value = unpack(reader.get(br, 0));
                let above = tree.len() + pending + 1;
                tree.push(Node::Split { property, value, above, rest: above + 1 });
                pending += 2;
                if depth >= MAX_DEPTH {
                    return Err(rc_core::error::Error::unsupported("JPEG XL: decision tree too deep"));
                }
                depths.extend([depth + 1; 2]);
            }
        }
        reader.finish()?;
        let code = Code::read(br, leaves)?;
        Ok(Model { tree, code, properties, weighted })
    }
}

#[derive(Clone, Copy)]
struct Squeeze {
    horizontal: bool,
    /// Whether the residuals follow the squeezed channels directly, instead of going to the end.
    in_place: bool,
    begin: usize,
    count: usize,
}

enum Transform {
    Squeeze(Vec<Squeeze>),
    Rct { begin: usize, kind: u32 },
    Palette { begin: usize, count: usize, colours: usize, deltas: usize, predictor: u32 },
}

/// The channels of one Modular stream. The first `meta` of them are palettes.
pub struct Stream {
    pub channels: Vec<Channel>,
    meta: usize,
    transforms: Vec<Transform>,
    params: WeightedParams,
    bits: u32,
}

fn weighted_params(br: &mut Bits) -> WeightedParams {
    if br.bool() {
        return WeightedParams::default();
    }
    let mut p = [0; 7];
    for v in &mut p {
        *v = br.read(5) as i64;
    }
    let weights = std::array::from_fn(|_| br.read(4));
    WeightedParams { p1: p[0], p2: p[1], p3: [p[2], p[3], p[4], p[5], p[6]], weights }
}

impl Stream {
    pub fn new(channels: Vec<Channel>, bits: u32) -> Stream {
        Stream { channels, meta: 0, transforms: Vec::new(), params: WeightedParams::default(), bits }
    }

    /// Read the stream's own header and every channel that is no larger than `max_size` (palettes always), up to the
    /// first that is. `global` is the model to use if the stream does not bring its own.
    pub fn decode(&mut self, br: &mut Bits, id: usize, max_size: usize, global: Option<&Model>) -> Result<()> {
        if self.channels.is_empty() {
            return Ok(());
        }
        let use_global = br.bool();
        self.params = weighted_params(br);
        let count = br.u32([(0, 0), (1, 0), (2, 4), (18, 8)]);
        for _ in 0..count {
            let transform = match br.read(2) {
                0 => {
                    let begin = br.u32([(0, 3), (8, 6), (72, 10), (1096, 13)]) as usize;
                    let kind = br.u32([(6, 0), (0, 2), (2, 4), (10, 6)]);
                    if kind >= 42 {
                        return Err(corrupt());
                    }
                    self.check_equal(begin, 3)?;
                    Transform::Rct { begin, kind }
                }
                1 => {
                    let begin = br.u32([(0, 3), (8, 6), (72, 10), (1096, 13)]) as usize;
                    let count = br.u32([(1, 0), (3, 0), (4, 0), (1, 13)]) as usize;
                    let colours = br.u32([(0, 8), (256, 10), (1280, 12), (5376, 16)]) as usize;
                    let deltas = br.u32([(0, 0), (1, 8), (257, 10), (1281, 16)]) as usize;
                    let predictor = br.read(4);
                    if predictor >= 14 {
                        return Err(corrupt());
                    }
                    self.check_equal(begin, count)?;
                    // The indices stay in `begin`; the other channels go, and the palette comes first.
                    if begin >= self.meta {
                        self.meta += 1;
                    } else if begin + count <= self.meta && self.meta + 2 > count {
                        self.meta = self.meta + 2 - count;
                    } else {
                        return Err(corrupt());
                    }
                    self.channels.drain(begin + 1..begin + count);
                    self.channels.insert(0, Channel::shifted(colours + deltas, count, -1, -1));
                    Transform::Palette { begin, count, colours: colours + deltas, deltas, predictor }
                }
                2 => Transform::Squeeze(self.squeeze(br)?),
                _ => return Err(corrupt()),
            };
            self.transforms.push(transform);
        }
        br.check()?;

        let meta = self.meta;
        let fits = |i: usize, c: &Channel| i < meta || (c.w <= max_size && c.h <= max_size);
        let decodable = self.channels.iter().enumerate().take_while(|&(i, c)| fits(i, c)).count();
        let widest = self.channels[..decodable].iter().filter(|c| c.h > 0).map(|c| c.w).max().unwrap_or(0);
        if widest == 0 {
            return Ok(());
        }
        let local;
        let model = if use_global {
            global.ok_or_else(corrupt)?
        } else {
            let pixels: usize = self.channels[..decodable].iter().map(|c| c.data.len()).sum();
            local = Model::read(br, pixels.saturating_add(1024))?;
            &local
        };
        let mut reader = Reader::new(&model.code, br, widest);
        for i in 0..decodable {
            if self.channels[i].w == 0 || self.channels[i].h == 0 {
                continue;
            }
            self.channel(br, &mut reader, model, i, id)?;
        }
        reader.finish()
    }

    /// Read the squeeze steps and give the channel list the shape the data has.
    fn squeeze(&mut self, br: &mut Bits) -> Result<Vec<Squeeze>> {
        let count = br.u32([(0, 0), (1, 4), (9, 6), (41, 8)]);
        let mut steps: Vec<Squeeze> = (0..count)
            .map(|_| Squeeze {
                horizontal: br.bool(),
                in_place: br.bool(),
                begin: br.u32([(0, 3), (8, 6), (72, 10), (1096, 13)]) as usize,
                count: br.u32([(1, 0), (2, 0), (3, 0), (4, 4)]) as usize,
            })
            .collect();
        br.check()?;
        if steps.is_empty() {
            steps = self.default_squeeze()?;
        }
        for step in &steps {
            let end = step.begin + step.count;
            if end > self.channels.len() || self.channels.len() > 1 << 12 {
                return Err(corrupt());
            }
            if step.begin < self.meta {
                if end > self.meta || !step.in_place {
                    return Err(corrupt());
                }
                self.meta += step.count;
            }
            let to = if step.in_place { end } else { self.channels.len() };
            for i in 0..step.count {
                let c = &mut self.channels[step.begin + i];
                if c.w == 0 || c.h == 0 || c.hshift > 30 || c.vshift > 30 {
                    return Err(corrupt());
                }
                let (mut w, mut h) = (c.w, c.h);
                if step.horizontal {
                    c.w = w.div_ceil(2);
                    c.hshift += i32::from(c.hshift >= 0);
                    w -= c.w;
                } else {
                    c.h = h.div_ceil(2);
                    c.vshift += i32::from(c.vshift >= 0);
                    h -= c.h;
                }
                c.data.truncate(c.w * c.h);
                let residual = Channel::shifted(w, h, c.hshift, c.vshift);
                self.channels.insert(to + i, residual);
            }
        }
        Ok(steps)
    }

    /// Chroma first, then everything, halving until the first preview is at most 8 samples a side.
    fn default_squeeze(&self) -> Result<Vec<Squeeze>> {
        let count = self.channels.len().checked_sub(self.meta).filter(|&n| n > 0).ok_or_else(corrupt)?;
        let first = &self.channels[self.meta];
        let (mut w, mut h) = (first.w, first.h);
        let mut steps = Vec::new();
        if count > 2 && (self.channels[self.meta + 1].w, self.channels[self.meta + 1].h) == (w, h) {
            for horizontal in [true, false] {
                steps.push(Squeeze { horizontal, in_place: false, begin: self.meta + 1, count: 2 });
            }
        }
        let mut step = |horizontal| steps.push(Squeeze { horizontal, in_place: true, begin: self.meta, count });
        if w <= h && h > 8 {
            step(false);
            h = h.div_ceil(2);
        }
        while w > 8 || h > 8 {
            if w > 8 {
                step(true);
                w = w.div_ceil(2);
            }
            if h > 8 {
                step(false);
                h = h.div_ceil(2);
            }
        }
        Ok(steps)
    }

    fn restore_squeeze(&mut self, steps: &[Squeeze]) -> Result<()> {
        for step in steps.iter().rev() {
            let end = step.begin + step.count;
            let from =
                if step.in_place { end } else { self.channels.len().checked_sub(step.count).ok_or_else(corrupt)? };
            if from < end || from + step.count > self.channels.len() {
                return Err(corrupt());
            }
            if step.begin < self.meta {
                self.meta = self.meta.checked_sub(step.count).ok_or_else(corrupt)?;
            }
            let residuals: Vec<Channel> = self.channels.drain(from..from + step.count).collect();
            for (i, residual) in residuals.iter().enumerate() {
                let average = &self.channels[step.begin + i];
                self.channels[step.begin + i] = unsqueeze(average, residual, step.horizontal)?;
            }
        }
        Ok(())
    }

    fn check_equal(&self, begin: usize, count: usize) -> Result<()> {
        let end = begin.checked_add(count).ok_or_else(corrupt)?;
        if count == 0 || end > self.channels.len() || (begin < self.meta && end > self.meta) {
            return Err(corrupt());
        }
        let first = &self.channels[begin];
        if self.channels[begin..end].iter().any(|c| (c.w, c.h) != (first.w, first.h)) {
            return Err(corrupt());
        }
        Ok(())
    }

    fn channel(&mut self, br: &mut Bits, reader: &mut Reader, model: &Model, index: usize, id: usize) -> Result<()> {
        let (before, rest) = self.channels.split_at_mut(index);
        let channel = &mut rest[0];
        let (w, h) = (channel.w, channel.h);
        // Earlier channels of the same size provide four more properties each, nearest first.
        let references: Vec<&Channel> = before
            .iter()
            .rev()
            .filter(|c| (c.w, c.h, c.hshift, c.vshift) == (w, h, channel.hshift, channel.vshift))
            .take((model.properties - PROPERTIES).div_ceil(4))
            .collect();
        let mut p = vec![0i32; model.properties.max(PROPERTIES + 4 * references.len())];
        p[0] = index as i32;
        p[1] = id as i32;
        let mut weighted = model.weighted.then(|| Weighted::new(w, self.params));
        for y in 0..h {
            p[2] = y as i32;
            p[9] = 0;
            for x in 0..w {
                let n = neighbours(&channel.data, w, x, y);
                p[3] = x as i32;
                p[4] = n.n.saturating_abs();
                p[5] = n.w.saturating_abs();
                p[6] = n.n;
                p[7] = n.w;
                p[8] = n.w.wrapping_sub(p[9]);
                p[9] = n.w.wrapping_add(n.n).wrapping_sub(n.nw);
                p[10] = n.w.wrapping_sub(n.nw);
                p[11] = n.nw.wrapping_sub(n.n);
                p[12] = n.n.wrapping_sub(n.ne);
                p[13] = n.n.wrapping_sub(n.nn);
                p[14] = n.w.wrapping_sub(n.ww);
                let mut wp = 0;
                if let Some(state) = &mut weighted {
                    let (guess, property) = state.predict(x, y, [n.n, n.w, n.ne, n.nw, n.nn]);
                    wp = guess;
                    p[15] = property;
                }
                for (k, r) in references.iter().enumerate() {
                    let at = y * w + x;
                    let v = r.data[at];
                    let west = if x > 0 { r.data[at - 1] } else { 0 };
                    let north = if y > 0 { r.data[at - w] } else { west };
                    let north_west = if x > 0 && y > 0 { r.data[at - w - 1] } else { west };
                    let difference = v.wrapping_sub(gradient(west, north, north_west));
                    p[PROPERTIES + 4 * k..][..4].copy_from_slice(&[
                        v.saturating_abs(),
                        v,
                        difference.saturating_abs(),
                        difference,
                    ]);
                }
                let mut node = 0;
                let (context, predictor, offset, multiplier) = loop {
                    match model.tree[node] {
                        Node::Split { property, value, above, rest } => {
                            node = if p[property] > value { above } else { rest };
                        }
                        Node::Leaf { context, predictor, offset, multiplier } => {
                            break (context, predictor, offset, multiplier);
                        }
                    }
                };
                let residual = unpack(reader.get(br, context));
                let value = residual
                    .wrapping_mul(multiplier as i32)
                    .wrapping_add(offset)
                    .wrapping_add(predict(predictor, &n, wp));
                channel.data[y * w + x] = value;
                if let Some(state) = &mut weighted {
                    state.update(x, y, value);
                }
            }
            br.check()?;
        }
        Ok(())
    }

    /// The first channel too large for a stream limited to `size`; it and all after it come in groups.
    pub fn first_large(&self, size: usize) -> usize {
        let small = |c: &&Channel| c.w <= size && c.h <= size;
        self.meta + self.channels[self.meta..].iter().take_while(small).count()
    }

    /// Undo the transforms, last first.
    pub fn restore(&mut self) -> Result<()> {
        while let Some(t) = self.transforms.pop() {
            match t {
                Transform::Squeeze(steps) => self.restore_squeeze(&steps)?,
                Transform::Rct { begin, kind } => self.restore_colour(begin, kind),
                Transform::Palette { begin, count, colours, deltas, predictor } => {
                    self.restore_palette(begin, count, colours, deltas, predictor)?;
                }
            }
        }
        Ok(())
    }

    fn restore_colour(&mut self, begin: usize, kind: u32) {
        let (permutation, custom) = ((kind / 7) as usize, kind % 7);
        let mut three: [Vec<i32>; 3] = std::array::from_fn(|i| std::mem::take(&mut self.channels[begin + i].data));
        let [a, b, c] = &mut three;
        for ((a, b), c) in a.iter_mut().zip(b.iter_mut()).zip(c.iter_mut()) {
            if custom == 6 {
                let tmp = a.wrapping_sub(*c >> 1);
                let green = c.wrapping_add(tmp);
                let blue = tmp.wrapping_sub(*b >> 1);
                (*a, *b, *c) = (blue.wrapping_add(*b), green, blue);
                continue;
            }
            if custom & 1 == 1 {
                *c = c.wrapping_add(*a);
            }
            match custom >> 1 {
                1 => *b = b.wrapping_add(*a),
                2 => *b = b.wrapping_add(a.wrapping_add(*c) >> 1),
                _ => {}
            }
        }
        let to = [permutation % 3, (permutation + 1 + permutation / 3) % 3, (permutation + 2 - permutation / 3) % 3];
        for (data, to) in three.into_iter().zip(to) {
            self.channels[begin + to].data = data;
        }
    }

    fn restore_palette(
        &mut self,
        begin: usize,
        count: usize,
        colours: usize,
        deltas: usize,
        predictor: u32,
    ) -> Result<()> {
        let palette = self.channels.remove(0);
        if (palette.w, palette.h) != (colours, count) {
            return Err(corrupt());
        }
        if begin < self.meta.saturating_sub(1) {
            self.meta = self.meta + count - 2;
        } else {
            self.meta -= 1;
        }
        let indices = self.channels.get(begin).ok_or_else(corrupt)?.clone();
        let (w, h) = (indices.w, indices.h);
        let bits = self.bits.min(24);
        let mut outputs = Vec::with_capacity(count);
        for c in 0..count {
            let mut out = Channel::shifted(w, h, indices.hshift, indices.vshift);
            let mut weighted = (predictor == 6).then(|| Weighted::new(w, self.params));
            for y in 0..h {
                for x in 0..w {
                    let index = indices.data[y * w + x];
                    let clamped = if count == 1 && deltas == 0 && predictor == 0 {
                        index.clamp(0, colours.saturating_sub(1) as i32)
                    } else {
                        index
                    };
                    let mut value = palette_value(&palette, clamped, c, colours as i64, bits);
                    if deltas > 0 || predictor != 0 {
                        let n = neighbours(&out.data, w, x, y);
                        let wp = match &mut weighted {
                            Some(state) => state.predict(x, y, [n.n, n.w, n.ne, n.nw, n.nn]).0,
                            None => 0,
                        };
                        if i64::from(index) < deltas as i64 {
                            value = value.wrapping_add(predict(predictor, &n, wp));
                        }
                    }
                    out.data[y * w + x] = value;
                    if let Some(state) = &mut weighted {
                        state.update(x, y, value);
                    }
                }
            }
            outputs.push(out);
        }
        self.channels.splice(begin..=begin, outputs);
        Ok(())
    }
}

/// How far apart a pair is expected to be, from the sample before it and the averages on both sides.
fn tendency(before: i64, average: i64, next: i64) -> i64 {
    let mut difference = 0;
    if before >= average && average >= next {
        difference = (4 * before - 3 * next - average + 6) / 12;
        if difference - (difference & 1) > 2 * (before - average) {
            difference = 2 * (before - average) + 1;
        }
        if difference + (difference & 1) > 2 * (average - next) {
            difference = 2 * (average - next);
        }
    } else if before <= average && average <= next {
        difference = (4 * before - 3 * next - average - 6) / 12;
        if difference + (difference & 1) < 2 * (before - average) {
            difference = 2 * (before - average) - 1;
        }
        if difference - (difference & 1) < 2 * (average - next) {
            difference = 2 * (average - next);
        }
    }
    difference
}

/// Rebuild the channel that was halved into pair averages and differences.
fn unsqueeze(average: &Channel, residual: &Channel, horizontal: bool) -> Result<Channel> {
    // Work along `n` samples, over `lines` of them.
    let split = |c: &Channel| if horizontal { (c.w, c.h) } else { (c.h, c.w) };
    let (n, lines) = split(average);
    let (rest, residual_lines) = split(residual);
    if residual_lines != lines || (n != rest && n != rest + 1) {
        return Err(corrupt());
    }
    let (w, h) = if horizontal { (n + rest, lines) } else { (lines, n + rest) };
    let drop = |shift: i32| shift - i32::from(shift > 0);
    let (hshift, vshift) =
        if horizontal { (drop(average.hshift), average.vshift) } else { (average.hshift, drop(average.vshift)) };
    let mut out = Channel::shifted(w, h, hshift, vshift);
    let at = |c: &Channel, i: usize, line: usize| if horizontal { line * c.w + i } else { i * c.w + line };
    for line in 0..lines {
        for i in 0..rest {
            let a = i64::from(average.data[at(average, i, line)]);
            let next = if i + 1 < n { i64::from(average.data[at(average, i + 1, line)]) } else { a };
            let before = if i > 0 { i64::from(out.data[at(&out, 2 * i - 1, line)]) } else { a };
            let difference = i64::from(residual.data[at(residual, i, line)]) + tendency(before, a, next);
            let first = a + difference / 2;
            let to = at(&out, 2 * i, line);
            out.data[to] = first as i32;
            let to = at(&out, 2 * i + 1, line);
            out.data[to] = (first - difference) as i32;
        }
        if n > rest {
            let to = at(&out, 2 * rest, line);
            out.data[to] = average.data[at(average, rest, line)];
        }
    }
    Ok(out)
}

struct Neighbours {
    n: i32,
    w: i32,
    ne: i32,
    nw: i32,
    nn: i32,
    ww: i32,
    nee: i32,
}

fn neighbours(data: &[i32], width: usize, x: usize, y: usize) -> Neighbours {
    let at = y * width + x;
    let w = if x > 0 {
        data[at - 1]
    } else if y > 0 {
        data[at - width]
    } else {
        0
    };
    let n = if y > 0 { data[at - width] } else { w };
    let nw = if x > 0 && y > 0 { data[at - width - 1] } else { w };
    let ne = if x + 1 < width && y > 0 { data[at - width + 1] } else { n };
    let ww = if x > 1 { data[at - 2] } else { w };
    let nn = if y > 1 { data[at - 2 * width] } else { n };
    let nee = if x + 2 < width && y > 0 { data[at - width + 2] } else { ne };
    Neighbours { n, w, ne, nw, nn, ww, nee }
}

fn gradient(w: i32, n: i32, nw: i32) -> i32 {
    let guess = i64::from(w) + i64::from(n) - i64::from(nw);
    guess.clamp(i64::from(w.min(n)), i64::from(w.max(n))) as i32
}

fn predict(predictor: u32, v: &Neighbours, weighted: i32) -> i32 {
    let [n, w, ne, nw, nn, ww, nee] = [v.n, v.w, v.ne, v.nw, v.nn, v.ww, v.nee].map(i64::from);
    let guess = match predictor {
        1 => w,
        2 => n,
        3 => (w + n) / 2,
        4 => {
            let p = w + n - nw;
            if (p - w).abs() < (p - n).abs() { w } else { n }
        }
        5 => i64::from(gradient(v.w, v.n, v.nw)),
        6 => i64::from(weighted),
        7 => ne,
        8 => nw,
        9 => ww,
        10 => (w + nw) / 2,
        11 => (nw + n) / 2,
        12 => (n + ne) / 2,
        13 => (6 * n - 2 * nn + 7 * w + ww + nee + 3 * ne + 8) / 16,
        _ => 0,
    };
    guess as i32
}

/// Entry `index` of the palette; indices outside it stand for built-in colours and deltas.
fn palette_value(palette: &Channel, index: i32, c: usize, size: i64, bits: u32) -> i32 {
    #[rustfmt::skip]
    const DELTAS: [[i32; 3]; 72] = [
        [0,0,0],[4,4,4],[11,0,0],[0,0,-13],[0,-12,0],[-10,-10,-10],[-18,-18,-18],[-27,-27,-27],[-18,-18,0],
        [0,0,-32],[-32,0,0],[-37,-37,-37],[0,-32,-32],[24,24,45],[50,50,50],[-45,-24,-24],[-24,-45,-45],[0,-24,-24],
        [-34,-34,0],[-24,0,-24],[-45,-45,-24],[64,64,64],[-32,0,-32],[0,-32,0],[-32,0,32],[-24,-45,-24],[45,24,45],
        [24,-24,-45],[-45,-24,24],[80,80,80],[64,0,0],[0,0,-64],[0,-64,-64],[-24,-24,45],[96,96,96],[64,64,0],
        [45,-24,-24],[34,-34,0],[112,112,112],[24,-45,-45],[45,45,-24],[0,-32,32],[24,-24,45],[0,96,96],[45,-24,24],
        [24,-45,-24],[-24,-45,24],[0,-64,0],[96,0,0],[128,128,128],[64,0,64],[144,144,144],[96,96,0],[-36,-36,36],
        [45,-24,-45],[45,-45,-24],[0,0,-96],[0,128,128],[0,96,0],[45,24,-45],[-128,0,0],[24,-45,24],[-45,24,-45],
        [64,0,-64],[64,-64,-64],[96,0,96],[45,-45,24],[24,45,-45],[64,64,-64],[128,128,0],[0,0,-128],[-24,45,-45],
    ];
    let max = (1u64 << bits) - 1;
    let mut index = i64::from(index);
    if index < 0 {
        if c >= 3 {
            return 0;
        }
        let i = (-(index + 1)) % 143;
        let sign = if i & 1 == 0 { -1 } else { 1 };
        let value = DELTAS[((i + 1) >> 1) as usize][c] * sign;
        return if bits > 8 { value << (bits - 8) } else { value };
    }
    if index >= size {
        if c >= 3 {
            return 0;
        }
        index -= size;
        // A coarse 4x4x4 colour cube, then a 5x5x5 one.
        if index < 64 {
            let level = (index >> (2 * c)) % 4;
            return ((level as u64 * max) >> 2) as i32 + (1 << bits.saturating_sub(3));
        }
        let level = ((index - 64) / [1, 5, 25][c]) % 5;
        return ((level as u64 * max) >> 2) as i32;
    }
    palette.data[c * palette.w + index as usize]
}
