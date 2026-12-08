//! Reading bits and entropy-coded integers: prefix codes, ANS, hybrid integers, LZ77 and context maps.

use rc_core::error::{Error, Result};

pub fn corrupt() -> Error {
    Error::invalid("corrupt JPEG XL data")
}

/// Least significant bit first. Reading past the end yields zeros, which [`Bits::check`] reports.
pub struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Bits<'a> {
    pub fn new(data: &'a [u8]) -> Bits<'a> {
        Bits { data, pos: 0 }
    }

    pub fn peek(&self, n: u32) -> u32 {
        let byte = self.pos / 8;
        let mut word = 0u64;
        for (i, &b) in self.data.iter().skip(byte).take(8).enumerate() {
            word |= u64::from(b) << (8 * i);
        }
        ((word >> (self.pos % 8)) & ((1u64 << n) - 1)) as u32
    }

    pub fn consume(&mut self, n: u32) {
        self.pos = self.pos.saturating_add(n as usize);
    }

    /// Up to 32 bits.
    pub fn read(&mut self, n: u32) -> u32 {
        let v = self.peek(n);
        self.consume(n);
        v
    }

    pub fn bool(&mut self) -> bool {
        self.read(1) == 1
    }

    /// A 2-bit selector, then `bits` more above `offset`.
    pub fn u32(&mut self, ranges: [(u32, u32); 4]) -> u32 {
        let (offset, bits) = ranges[self.read(2) as usize];
        offset.wrapping_add(self.read(bits))
    }

    pub fn u64(&mut self) -> u64 {
        match self.read(2) {
            0 => 0,
            1 => 1 + u64::from(self.read(4)),
            2 => 17 + u64::from(self.read(8)),
            _ => {
                let mut value = u64::from(self.read(12));
                let mut shift = 12;
                while self.bool() {
                    if shift == 60 {
                        value |= u64::from(self.read(4)) << shift;
                        break;
                    }
                    value |= u64::from(self.read(8)) << shift;
                    shift += 8;
                }
                value
            }
        }
    }

    /// Skip to a byte boundary.
    pub fn align(&mut self) {
        self.pos = self.pos.div_ceil(8) * 8;
    }

    /// Byte position, once aligned.
    pub fn byte_pos(&self) -> usize {
        self.pos / 8
    }

    pub fn check(&self) -> Result<()> {
        if self.pos > self.data.len() * 8 {
            return Err(Error::invalid("truncated JPEG XL data"));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
struct Hybrid {
    split: u32,
    msb: u32,
    lsb: u32,
}

impl Hybrid {
    fn read(br: &mut Bits, log_alpha: u32) -> Result<Hybrid> {
        let width = |v: u32| u32::BITS - v.leading_zeros();
        let split = br.read(width(log_alpha));
        if split > log_alpha {
            return Err(corrupt());
        }
        let (mut msb, mut lsb) = (0, 0);
        if split != log_alpha {
            msb = br.read(width(split));
            if msb > split {
                return Err(corrupt());
            }
            lsb = br.read(width(split - msb));
        }
        if msb + lsb > split {
            return Err(corrupt());
        }
        Ok(Hybrid { split, msb, lsb })
    }

    fn value(self, br: &mut Bits, token: u32) -> u32 {
        if token < 1 << self.split {
            return token;
        }
        let above = token - (1 << self.split);
        let n = (self.split - self.msb - self.lsb + (above >> (self.msb + self.lsb))) & 31;
        let low = token & ((1 << self.lsb) - 1);
        let top = (1 << self.msb) | ((token >> self.lsb) & ((1 << self.msb) - 1));
        let bits = br.read(n);
        ((((u64::from(top) << n) | u64::from(bits)) << self.lsb) | u64::from(low)) as u32
    }
}

/// A prefix code as a flat table indexed by the next 15 bits: (symbol, length).
struct Prefix {
    table: Vec<(u16, u8)>,
    bits: u32,
}

impl Prefix {
    fn from_lengths(lengths: &[u8]) -> Result<Prefix> {
        let bits = u32::from(lengths.iter().copied().max().unwrap_or(0));
        let used: Vec<usize> = (0..lengths.len()).filter(|&s| lengths[s] > 0).collect();
        if used.len() == 1 {
            return Ok(Prefix { table: vec![(used[0] as u16, 0)], bits: 0 });
        }
        let space: u64 = used.iter().map(|&s| 1u64 << (15 - lengths[s])).sum();
        if space != 1 << 15 {
            return Err(corrupt());
        }
        let mut table = vec![(0, 0); 1 << bits];
        let mut code = 0u32;
        for len in 1..=bits as u8 {
            for &s in used.iter().filter(|&&s| lengths[s] == len) {
                let reversed = (code.reverse_bits() >> (32 - u32::from(len))) as usize;
                for slot in (reversed..table.len()).step_by(1 << len) {
                    table[slot] = (s as u16, len);
                }
                code += 1;
            }
            code <<= 1;
        }
        Ok(Prefix { table, bits })
    }

    /// A Brotli-style code description.
    fn read(br: &mut Bits, alphabet: usize) -> Result<Prefix> {
        if alphabet <= 1 {
            return Ok(Prefix { table: vec![(0, 0)], bits: 0 });
        }
        let mut lengths = vec![0u8; alphabet];
        let kind = br.read(2);
        if kind == 1 {
            let width = usize::BITS - (alphabet - 1).leading_zeros();
            let count = br.read(2) as usize + 1;
            let mut symbols = [0usize; 4];
            for i in 0..count {
                let s = br.read(width) as usize;
                if s >= alphabet || symbols[..i].contains(&s) {
                    return Err(corrupt());
                }
                symbols[i] = s;
            }
            let sizes: &[u8] = match count {
                1 => &[1],
                2 => &[1, 1],
                3 => &[1, 2, 2],
                _ if br.bool() => &[1, 2, 3, 3],
                _ => &[2, 2, 2, 2],
            };
            for (&s, &len) in symbols.iter().zip(sizes) {
                lengths[s] = len;
            }
            return Prefix::from_lengths(&lengths);
        }
        // First the code that the lengths are coded with.
        const ORDER: [usize; 18] = [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        // The fixed code for those: 4 bits peeked -> (length, value).
        const FIXED: [(u32, u8); 16] = [
            (2, 0),
            (2, 4),
            (2, 3),
            (3, 2),
            (2, 0),
            (2, 4),
            (2, 3),
            (4, 1),
            (2, 0),
            (2, 4),
            (2, 3),
            (3, 2),
            (2, 0),
            (2, 4),
            (2, 3),
            (4, 5),
        ];
        let mut meta = [0u8; 18];
        let (mut space, mut count) = (32i32, 0);
        for &i in &ORDER[kind as usize..] {
            if space <= 0 {
                break;
            }
            let (len, v) = FIXED[br.peek(4) as usize];
            br.consume(len);
            meta[i] = v;
            if v != 0 {
                space -= 32 >> v;
                count += 1;
            }
        }
        if !(count == 1 || space == 0) {
            return Err(corrupt());
        }
        let meta = Prefix::from_lengths(&meta)?;
        let (mut symbol, mut previous, mut space) = (0, 8u8, 32768i64);
        let (mut repeat, mut repeated) = (0usize, 0u8);
        while symbol < alphabet && space > 0 {
            let code = meta.get(br) as u8;
            br.check()?;
            if code < 16 {
                lengths[symbol] = code;
                symbol += 1;
                repeat = 0;
                if code != 0 {
                    previous = code;
                    space -= 32768 >> code;
                }
                continue;
            }
            // 16 repeats the previous nonzero length, 17 repeats zero; consecutive ones multiply.
            let extra = if code == 16 { 2 } else { 3 };
            let new = if code == 16 { previous } else { 0 };
            if repeated != new {
                repeat = 0;
                repeated = new;
            }
            let before = repeat;
            if repeat > 0 {
                repeat = (repeat - 2) << extra;
            }
            repeat += br.read(extra) as usize + 3;
            let more = repeat - before;
            if symbol + more > alphabet {
                return Err(corrupt());
            }
            lengths[symbol..symbol + more].fill(new);
            symbol += more;
            if new != 0 {
                space -= (more as i64) << (15 - new);
            }
        }
        Prefix::from_lengths(&lengths)
    }

    fn get(&self, br: &mut Bits) -> u16 {
        let (symbol, len) = self.table[br.peek(self.bits) as usize];
        br.consume(u32::from(len));
        symbol
    }
}

#[derive(Clone, Copy, Default)]
struct Alias {
    cutoff: u32,
    right: u32,
    offset: u32,
    freq: u32,
    right_freq: u32,
}

fn var_len(br: &mut Bits, width: u32) -> u32 {
    if !br.bool() {
        return 0;
    }
    let n = br.read(width);
    br.read(n) + (1 << n)
}

fn ans_counts(br: &mut Bits) -> Result<Vec<u32>> {
    const RANGE: u32 = 4096;
    if br.bool() {
        let n = br.read(1) + 1;
        let first = var_len(br, 3) as usize;
        if n == 1 {
            let mut counts = vec![0; first + 1];
            counts[first] = RANGE;
            return Ok(counts);
        }
        let second = var_len(br, 3) as usize;
        if first == second {
            return Err(corrupt());
        }
        let mut counts = vec![0; first.max(second) + 1];
        counts[first] = br.read(12);
        counts[second] = RANGE - counts[first];
        return Ok(counts);
    }
    if br.bool() {
        let n = var_len(br, 3) + 1;
        return Ok((0..n).map(|i| RANGE / n + u32::from(i < RANGE % n)).collect());
    }
    let mut log = 0;
    while log < 3 && br.bool() {
        log += 1;
    }
    let shift = (br.read(log) | (1 << log)) - 1;
    if shift > 13 {
        return Err(corrupt());
    }
    let length = var_len(br, 3) as usize + 3;
    // The fixed code for count magnitudes: (bits of the code, value).
    const CODE: [(u32, u32); 14] = [
        (17, 5),
        (11, 4),
        (15, 4),
        (3, 4),
        (9, 4),
        (7, 4),
        (4, 3),
        (2, 3),
        (5, 3),
        (6, 3),
        (0, 3),
        (33, 6),
        (1, 7),
        (65, 7),
    ];
    let mut magnitude = vec![0i32; length];
    let mut run = vec![0usize; length];
    let (mut omit_log, mut omit) = (-1, None);
    let mut i = 0;
    while i < length {
        let peeked = br.peek(7);
        let (value, len) = (0u32..)
            .zip(CODE)
            .find(|&(_, (code, len))| peeked & ((1 << len) - 1) == code)
            .map(|(v, (_, len))| (v, len))
            .ok_or_else(corrupt)?;
        br.consume(len);
        magnitude[i] = value as i32 - 1;
        if magnitude[i] == 12 {
            let n = var_len(br, 3) as usize;
            run[i] = n + 5;
            i += n + 4;
            continue;
        }
        if magnitude[i] > omit_log {
            omit_log = magnitude[i];
            omit = Some(i);
        }
        i += 1;
    }
    let omit = omit.ok_or_else(corrupt)?;
    if omit + 1 < length && magnitude[omit + 1] == 12 {
        return Err(corrupt());
    }
    let mut counts = vec![0u32; length];
    let (mut total, mut same, mut previous) = (0u32, 0, 0);
    for i in 0..length {
        if run[i] > 0 {
            same = run[i] - 1;
            previous = if i > 0 { counts[i - 1] } else { 0 };
        }
        if same > 0 {
            counts[i] = previous;
            same -= 1;
        } else {
            let code = magnitude[i];
            if i == omit || code < 0 {
                continue;
            }
            let code = code as u32;
            counts[i] = if shift == 0 || code == 0 {
                1 << code
            } else {
                let bits = (shift as i32 - ((12 - code) >> 1) as i32).clamp(0, code as i32) as u32;
                (1 << code) + (br.read(bits) << (code - bits))
            };
        }
        total = total.saturating_add(counts[i]);
    }
    if total >= RANGE {
        return Err(corrupt());
    }
    counts[omit] = RANGE - total;
    Ok(counts)
}

fn alias_table(mut counts: Vec<u32>, log_alpha: u32) -> Result<Vec<Alias>> {
    let size = 1usize << log_alpha;
    let entry = 4096u32 >> log_alpha;
    while counts.last() == Some(&0) {
        counts.pop();
    }
    if counts.is_empty() {
        counts.push(4096);
    }
    if counts.len() > size || counts.iter().sum::<u32>() != 4096 {
        return Err(corrupt());
    }
    if let Some(s) = counts.iter().position(|&c| c == 4096) {
        let make = |i| Alias { cutoff: 0, right: s as u32, offset: entry * i, freq: 0, right_freq: 4096 };
        return Ok((0..size as u32).map(make).collect());
    }
    let used = counts.len();
    let mut cutoff = vec![0u32; size];
    cutoff[..used].copy_from_slice(&counts);
    let mut table = vec![Alias::default(); size];
    let mut over: Vec<usize> = (0..used).filter(|&i| cutoff[i] > entry).collect();
    let mut under: Vec<usize> = (0..size).filter(|&i| i >= used || cutoff[i] < entry).collect();
    while let Some(o) = over.pop() {
        let u = under.pop().ok_or_else(corrupt)?;
        cutoff[o] -= entry - cutoff[u];
        table[u].right = o as u32;
        table[u].offset = cutoff[o];
        if cutoff[o] < entry {
            under.push(o);
        } else if cutoff[o] > entry {
            over.push(o);
        }
    }
    for (i, a) in table.iter_mut().enumerate() {
        if cutoff[i] == entry {
            a.right = i as u32;
            a.offset = 0;
            a.cutoff = 0;
        } else {
            a.offset = a.offset.wrapping_sub(cutoff[i]);
            a.cutoff = cutoff[i];
        }
        a.freq = counts.get(i).copied().unwrap_or(0);
        a.right_freq = counts.get(a.right as usize).copied().unwrap_or(0);
    }
    Ok(table)
}

enum Codes {
    Prefix(Vec<Prefix>),
    Ans(Vec<Vec<Alias>>, u32),
}

struct Lz77 {
    min_symbol: u32,
    min_length: u32,
    length: Hybrid,
    context: usize,
}

/// The codes of an entropy-coded stream.
pub struct Code {
    map: Vec<u8>,
    configs: Vec<Hybrid>,
    codes: Codes,
    lz77: Option<Lz77>,
}

fn context_map(br: &mut Bits, size: usize, depth: u32) -> Result<(Vec<u8>, usize)> {
    let mut map = vec![0u8; size];
    if br.bool() {
        let bits = br.read(2);
        for m in &mut map {
            *m = br.read(bits) as u8;
        }
    } else {
        let mtf = br.bool();
        let code = Code::read_at(br, 1, size > 2 && depth == 0, depth + 1)?;
        let mut reader = Reader::new(&code, br, 0);
        for m in &mut map {
            *m = u8::try_from(reader.get(br, 0)).map_err(|_| corrupt())?;
            br.check()?;
        }
        reader.finish()?;
        if mtf {
            let mut list: [u8; 256] = std::array::from_fn(|i| i as u8);
            for m in &mut map {
                let index = usize::from(*m);
                let value = list[index];
                *m = value;
                list.copy_within(0..index, 1);
                list[0] = value;
            }
        }
    }
    let count = usize::from(*map.iter().max().unwrap_or(&0)) + 1;
    if (0..count).any(|c| !map.contains(&(c as u8))) {
        return Err(corrupt());
    }
    Ok((map, count))
}

/// A context map on its own: the map and how many distinct entries it has.
pub fn read_context_map(br: &mut Bits, size: usize) -> Result<(Vec<u8>, usize)> {
    context_map(br, size, 0)
}

impl Code {
    /// Let `n` further contexts exist, using the first code.
    pub fn pad(&mut self, n: usize) {
        self.map.resize(self.map.len() + n, 0);
    }

    pub fn read(br: &mut Bits, contexts: usize) -> Result<Code> {
        Code::read_at(br, contexts, true, 0)
    }

    fn read_at(br: &mut Bits, contexts: usize, allow_lz77: bool, depth: u32) -> Result<Code> {
        let mut contexts = contexts;
        let mut lz77 = None;
        if br.bool() {
            let min_symbol = br.u32([(224, 0), (512, 0), (4096, 0), (8, 15)]);
            let min_length = br.u32([(3, 0), (4, 0), (5, 2), (9, 8)]);
            let length = Hybrid::read(br, 8)?;
            if !allow_lz77 {
                return Err(corrupt());
            }
            lz77 = Some(Lz77 { min_symbol, min_length, length, context: 0 });
            contexts += 1;
        }
        let (map, histograms) = if contexts > 1 { context_map(br, contexts, depth)? } else { (vec![0], 1) };
        if let Some(l) = &mut lz77 {
            l.context = usize::from(map[contexts - 1]);
        }
        let prefix = br.bool();
        let log_alpha = if prefix { 15 } else { br.read(2) + 5 };
        let configs = (0..histograms).map(|_| Hybrid::read(br, log_alpha)).collect::<Result<Vec<_>>>()?;
        br.check()?;
        let codes = if prefix {
            let sizes: Vec<usize> = (0..histograms).map(|_| var_len(br, 4) as usize + 1).collect();
            if sizes.iter().any(|&s| s > 1 << 15) {
                return Err(corrupt());
            }
            Codes::Prefix(sizes.into_iter().map(|s| Prefix::read(br, s)).collect::<Result<_>>()?)
        } else {
            let table = |_| alias_table(ans_counts(br)?, log_alpha);
            Codes::Ans((0..histograms).map(table).collect::<Result<_>>()?, log_alpha)
        };
        br.check()?;
        Ok(Code { map, configs, codes, lz77 })
    }
}

const WINDOW: usize = 1 << 20;

/// WebP lossless's table of short two-dimensional distances.
#[rustfmt::skip]
const SPECIAL: [(i8, i8); 120] = [
    (0,1),(1,0),(1,1),(-1,1),(0,2),(2,0),(1,2),(-1,2),(2,1),(-2,1),(2,2),(-2,2),(0,3),(3,0),(1,3),(-1,3),
    (3,1),(-3,1),(2,3),(-2,3),(3,2),(-3,2),(0,4),(4,0),(1,4),(-1,4),(4,1),(-4,1),(3,3),(-3,3),(2,4),(-2,4),
    (4,2),(-4,2),(0,5),(3,4),(-3,4),(4,3),(-4,3),(5,0),(1,5),(-1,5),(5,1),(-5,1),(2,5),(-2,5),(5,2),(-5,2),
    (4,4),(-4,4),(3,5),(-3,5),(5,3),(-5,3),(0,6),(6,0),(1,6),(-1,6),(6,1),(-6,1),(2,6),(-2,6),(6,2),(-6,2),
    (4,5),(-4,5),(5,4),(-5,4),(3,6),(-3,6),(6,3),(-6,3),(0,7),(7,0),(1,7),(-1,7),(5,5),(-5,5),(7,1),(-7,1),
    (4,6),(-4,6),(6,4),(-6,4),(2,7),(-2,7),(7,2),(-7,2),(3,7),(-3,7),(7,3),(-7,3),(5,6),(-5,6),(6,5),(-6,5),
    (8,0),(4,7),(-4,7),(7,4),(-7,4),(8,1),(8,2),(6,6),(-6,6),(8,3),(5,7),(-5,7),(7,5),(-7,5),(8,4),(6,7),
    (-6,7),(7,6),(-7,6),(8,5),(7,7),(-7,7),(8,6),(8,7),
];

/// Decodes one stream.
pub struct Reader<'a> {
    code: &'a Code,
    state: u32,
    window: Vec<u32>,
    decoded: usize,
    copy_from: usize,
    to_copy: u32,
    distance_multiplier: usize,
}

impl<'a> Reader<'a> {
    pub fn new(code: &'a Code, br: &mut Bits, distance_multiplier: usize) -> Reader<'a> {
        let state = if matches!(code.codes, Codes::Ans(..)) { br.read(32) } else { 0x13 << 16 };
        Reader { code, state, window: Vec::new(), decoded: 0, copy_from: 0, to_copy: 0, distance_multiplier }
    }

    fn symbol(&mut self, br: &mut Bits, histogram: usize) -> u32 {
        match &self.code.codes {
            Codes::Prefix(codes) => u32::from(codes[histogram].get(br)),
            Codes::Ans(tables, log_alpha) => {
                let slot = self.state & 4095;
                let log_entry = 12 - log_alpha;
                let i = slot >> log_entry;
                let pos = slot & ((1 << log_entry) - 1);
                let a = tables[histogram][i as usize];
                let (symbol, offset, freq) = if pos >= a.cutoff {
                    (a.right, a.offset.wrapping_add(pos), a.right_freq)
                } else {
                    (i, pos, a.freq)
                };
                self.state = freq.wrapping_mul(self.state >> 12).wrapping_add(offset);
                if self.state < 1 << 16 {
                    self.state = (self.state << 16) | br.read(16);
                }
                symbol
            }
        }
    }

    fn remember(&mut self, v: u32) {
        if self.window.len() < WINDOW {
            self.window.push(v);
        } else {
            self.window[self.decoded % WINDOW] = v;
        }
        self.decoded += 1;
    }

    fn copied(&mut self) -> u32 {
        let v = self.window.get(self.copy_from % WINDOW).copied().unwrap_or(0);
        self.copy_from += 1;
        self.to_copy -= 1;
        self.remember(v);
        v
    }

    /// The next integer, in `context`.
    pub fn get(&mut self, br: &mut Bits, context: usize) -> u32 {
        if self.to_copy > 0 {
            return self.copied();
        }
        let code = self.code;
        let histogram = usize::from(code.map[context]);
        let token = self.symbol(br, histogram);
        let Some(lz77) = &code.lz77 else {
            return code.configs[histogram].value(br, token);
        };
        if token >= lz77.min_symbol {
            self.to_copy = lz77.length.value(br, token - lz77.min_symbol).saturating_add(lz77.min_length);
            let d_token = self.symbol(br, lz77.context);
            let mut distance = code.configs[lz77.context].value(br, d_token) as usize;
            if self.distance_multiplier == 0 {
                distance += 1;
            } else if let Some(&(dx, dy)) = SPECIAL.get(distance) {
                let d = i64::from(dx) + self.distance_multiplier as i64 * i64::from(dy);
                distance = d.max(1) as usize;
            } else {
                distance -= SPECIAL.len() - 1;
            }
            let distance = distance.min(self.decoded).min(WINDOW);
            self.copy_from = self.decoded - distance;
            return self.copied();
        }
        let v = code.configs[histogram].value(br, token);
        self.remember(v);
        v
    }

    /// An ANS stream has to end in the state its encoder started from.
    pub fn finish(&self) -> Result<()> {
        if matches!(self.code.codes, Codes::Ans(..)) && self.state != 0x13 << 16 {
            return Err(corrupt());
        }
        Ok(())
    }
}
