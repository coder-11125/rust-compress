//! Brotli decompression (RFC 7932), for the `brob` boxes that wrap compressed metadata in a JPEG XL container.
//!
//! The static dictionary and the 121 word transforms are part of the format; they are data, not code.

mod transforms;

use rc_core::error::{Error, Result};
use transforms::TRANSFORMS;

/// The 122,784-byte static dictionary of RFC 7932, appendix A.
static DICTIONARY: &[u8] = include_bytes!("dictionary.bin");
/// Literal context lookup: four modes (LSB6, MSB6, UTF8, signed) of 512 bytes each, for the byte before and the one before that.
static CONTEXT: &[u8; 2048] = include_bytes!("context.bin");

/// Dictionary words are 4 to 24 bytes; there are `1 << DICT_BITS[len]` of each length.
const DICT_BITS: [u8; 25] = [0, 0, 0, 0, 10, 10, 11, 11, 10, 10, 10, 10, 10, 9, 9, 8, 7, 7, 8, 7, 7, 6, 6, 5, 5];

fn corrupt() -> Error {
    Error::invalid("corrupt Brotli data")
}

fn dict_offset(len: usize) -> usize {
    (4..len).map(|l| l << DICT_BITS[l]).sum()
}

/// Least significant bit first; reading past the end is an error when the bits are consumed.
struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Bits<'a> {
    /// The next `n` (at most 24) bits without consuming them; zeros beyond the end.
    fn peek(&self, n: u32) -> u32 {
        let at = self.pos >> 3;
        let word = (0..4).fold(0u64, |v, i| v | u64::from(self.data.get(at + i).copied().unwrap_or(0)) << (8 * i));
        ((word >> (self.pos & 7)) & ((1 << n) - 1)) as u32
    }

    fn skip(&mut self, n: u32) -> Result<()> {
        self.pos += n as usize;
        if self.pos > self.data.len() * 8 { Err(corrupt()) } else { Ok(()) }
    }

    fn read(&mut self, n: u32) -> Result<u32> {
        let v = self.peek(n);
        self.skip(n)?;
        Ok(v)
    }

    fn bool(&mut self) -> Result<bool> {
        Ok(self.read(1)? == 1)
    }

    /// Skip to the next byte boundary; the bits passed over must be zero.
    fn align(&mut self) -> Result<()> {
        let pad = (8 - (self.pos & 7) as u32) & 7;
        if self.read(pad)? != 0 {
            return Err(corrupt());
        }
        Ok(())
    }
}

/// A canonical prefix code. Codes are numbered by length, then symbol, and read most significant bit first.
struct Code {
    count: [u16; 16],
    symbols: Vec<u16>,
    /// A code with one symbol takes no bits.
    single: Option<u16>,
}

impl Code {
    fn single(symbol: u16) -> Code {
        Code { count: [0; 16], symbols: Vec::new(), single: Some(symbol) }
    }

    /// From code lengths; they must fill the code exactly.
    fn from_lengths(lengths: &[u8]) -> Result<Code> {
        let mut count = [0u16; 16];
        for &l in lengths {
            count[usize::from(l)] += 1;
        }
        count[0] = 0;
        let mut left = 1i32;
        for &c in &count[1..] {
            left = (left << 1) - i32::from(c);
            if left < 0 {
                return Err(corrupt());
            }
        }
        if left != 0 {
            return Err(corrupt());
        }
        let mut symbols = Vec::with_capacity(lengths.len());
        for len in 1..16u8 {
            symbols.extend((0..lengths.len()).filter(|&s| lengths[s] == len).map(|s| s as u16));
        }
        Ok(Code { count, symbols, single: None })
    }

    fn decode(&self, br: &mut Bits) -> Result<u16> {
        if let Some(s) = self.single {
            return Ok(s);
        }
        let bits = br.peek(15);
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= ((bits >> (len - 1)) & 1) as i32;
            let count = i32::from(self.count[len]);
            if code - count < first {
                br.skip(len as u32)?;
                return Ok(self.symbols[(index + code - first) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(corrupt())
    }
}

/// The order in which the lengths of the code length code are stored.
const CODE_LENGTH_ORDER: [usize; 18] = [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
/// How many bits of the code length code's own (fixed) code a value takes, and what it is, by the next four bits.
const CL_BITS: [u8; 16] = [2, 2, 2, 3, 2, 2, 2, 4, 2, 2, 2, 3, 2, 2, 2, 4];
const CL_VALUE: [u8; 16] = [0, 4, 3, 2, 0, 4, 3, 1, 0, 4, 3, 2, 0, 4, 3, 5];

/// Read a prefix code over `alphabet` symbols.
fn read_code(br: &mut Bits, alphabet: usize) -> Result<Code> {
    let skip = br.read(2)? as usize;
    if skip == 1 {
        let count = br.read(2)? as usize + 1;
        let width = usize::BITS - (alphabet - 1).leading_zeros();
        let mut symbols = [0u16; 4];
        for i in 0..count {
            let s = br.read(width)? as usize;
            if s >= alphabet || symbols[..i].contains(&(s as u16)) {
                return Err(corrupt());
            }
            symbols[i] = s as u16;
        }
        let lengths: &[u8] = match count {
            1 => return Ok(Code::single(symbols[0])),
            2 => &[1, 1],
            3 => &[1, 2, 2],
            _ if br.bool()? => &[1, 2, 3, 3],
            _ => &[2, 2, 2, 2],
        };
        let mut all = vec![0u8; alphabet];
        for (&s, &l) in symbols.iter().zip(lengths) {
            all[usize::from(s)] = l;
        }
        return Code::from_lengths(&all);
    }
    let mut lengths = [0u8; 18];
    let (mut space, mut used) = (32i32, 0);
    for &slot in &CODE_LENGTH_ORDER[skip..] {
        let at = br.peek(4) as usize;
        br.skip(u32::from(CL_BITS[at]))?;
        let value = CL_VALUE[at];
        lengths[slot] = value;
        if value != 0 {
            space -= 32 >> value;
            used += 1;
            if space <= 0 {
                break;
            }
        }
    }
    let lengths_code = match lengths.iter().position(|&l| l != 0) {
        Some(s) if used == 1 => Code::single(s as u16),
        _ if space == 0 => Code::from_lengths(&lengths)?,
        _ => return Err(corrupt()),
    };
    let mut out = vec![0u8; alphabet];
    let (mut at, mut previous, mut repeat, mut repeated, mut space) = (0, 8u8, 0usize, 0u8, 32768i32);
    while at < alphabet && space > 0 {
        let symbol = lengths_code.decode(br)? as u8;
        if symbol < 16 {
            repeat = 0;
            out[at] = symbol;
            at += 1;
            if symbol != 0 {
                previous = symbol;
                space -= 32768 >> symbol;
            }
            continue;
        }
        // 16 repeats the last length, 17 repeats zeros; consecutive repeats of the same kind multiply.
        let (bits, value) = if symbol == 16 { (2, previous) } else { (3, 0) };
        if repeated != value {
            repeat = 0;
            repeated = value;
        }
        let before = repeat;
        if repeat > 0 {
            repeat = (repeat - 2) << bits;
        }
        repeat += br.read(bits)? as usize + 3;
        let n = repeat - before;
        if at + n > alphabet {
            return Err(corrupt());
        }
        out[at..at + n].fill(value);
        at += n;
        if value != 0 {
            space -= (n as i32) << (15 - value);
        }
    }
    if space != 0 {
        return Err(corrupt());
    }
    Code::from_lengths(&out)
}

/// A count that is one, or a power of two's worth of more: 1, 2, 3-4, 5-8, ...
fn read_count(br: &mut Bits) -> Result<usize> {
    if !br.bool()? {
        return Ok(1);
    }
    let n = br.read(3)?;
    Ok((1usize << n) + 1 + br.read(n)? as usize)
}

/// A context map of `size` entries naming one of `trees` codes.
fn read_context_map(br: &mut Bits, size: usize, trees: usize) -> Result<Vec<u8>> {
    if trees == 1 {
        return Ok(vec![0; size]);
    }
    let runs = if br.bool()? { br.read(4)? + 1 } else { 0 };
    let code = read_code(br, trees + runs as usize)?;
    let mut map = Vec::with_capacity(size);
    while map.len() < size {
        let s = u32::from(code.decode(br)?);
        match s {
            0 => map.push(0),
            1..=16 if s <= runs => {
                let n = (1usize << s) + br.read(s)? as usize;
                if map.len() + n > size {
                    return Err(corrupt());
                }
                map.resize(map.len() + n, 0);
            }
            _ => map.push((s - runs) as u8),
        }
    }
    if br.bool()? {
        let mut order: Vec<u8> = (0..=255).collect();
        for v in &mut map {
            let at = usize::from(*v);
            let value = order.remove(at);
            order.insert(0, value);
            *v = value;
        }
    }
    Ok(map)
}

/// Blocks of one kind (literals, commands or distances): the types, and how long the current block lasts.
struct Blocks {
    types: usize,
    kind: usize,
    previous: usize,
    left: usize,
    codes: Option<(Code, Code)>,
}

const BLOCK_COUNT_BASE: [u32; 26] = [
    1, 5, 9, 13, 17, 25, 33, 41, 49, 65, 81, 97, 113, 145, 177, 209, 241, 305, 369, 497, 753, 1265, 2289, 4337, 8433,
    16625,
];
const BLOCK_COUNT_BITS: [u32; 26] = [2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 7, 8, 9, 10, 11, 12, 13, 24];

impl Blocks {
    fn read(br: &mut Bits) -> Result<Blocks> {
        let types = read_count(br)?;
        if types == 1 {
            return Ok(Blocks { types, kind: 0, previous: 1, left: usize::MAX, codes: None });
        }
        let kinds = read_code(br, types + 2)?;
        let counts = read_code(br, 26)?;
        let mut blocks = Blocks { types, kind: 0, previous: 1, left: 0, codes: Some((kinds, counts)) };
        blocks.left = blocks.count(br)?;
        Ok(blocks)
    }

    fn count(&self, br: &mut Bits) -> Result<usize> {
        let s = usize::from(self.codes.as_ref().ok_or_else(corrupt)?.1.decode(br)?);
        Ok(BLOCK_COUNT_BASE[s] as usize + br.read(BLOCK_COUNT_BITS[s])? as usize)
    }

    /// Account for one symbol, starting a new block when the last one is used up.
    fn next(&mut self, br: &mut Bits) -> Result<usize> {
        if self.left == 0 {
            let code = usize::from(self.codes.as_ref().ok_or_else(corrupt)?.0.decode(br)?);
            let kind = match code {
                0 => self.previous,
                1 => (self.kind + 1) % self.types,
                n => n - 2,
            };
            if kind >= self.types {
                return Err(corrupt());
            }
            self.previous = self.kind;
            self.kind = kind;
            self.left = self.count(br)?;
        }
        self.left -= 1;
        Ok(self.kind)
    }
}

const INSERT_BASE: [u32; 24] =
    [0, 1, 2, 3, 4, 5, 6, 8, 10, 14, 18, 26, 34, 50, 66, 98, 130, 194, 322, 578, 1090, 2114, 6210, 22594];
const INSERT_BITS: [u32; 24] = [0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 12, 14, 24];
const COPY_BASE: [u32; 24] =
    [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 18, 22, 30, 38, 54, 70, 102, 134, 198, 326, 582, 1094, 2118];
const COPY_BITS: [u32; 24] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 24];
/// Where a command's insert and copy codes start, for the command symbols from 128 up in groups of 64.
const INSERT_START: [u8; 9] = [0, 0, 8, 8, 0, 16, 8, 16, 16];
const COPY_START: [u8; 9] = [0, 8, 0, 8, 16, 0, 16, 8, 16];

struct Stream<'a> {
    br: Bits<'a>,
    out: Vec<u8>,
    limit: usize,
    window: usize,
    /// The last four distances, latest first.
    recent: [i64; 4],
}

/// Decompress a Brotli stream; fails when the result would be larger than `limit` bytes.
pub fn decompress(data: &[u8], limit: usize) -> Result<Vec<u8>> {
    let mut br = Bits { data, pos: 0 };
    let bits = if !br.bool()? {
        16
    } else {
        match br.read(3)? {
            0 => match br.read(3)? {
                0 => 17,
                1 => return Err(Error::unsupported("Brotli large windows")),
                n => 8 + n,
            },
            n => 17 + n,
        }
    };
    let mut s = Stream { br, out: Vec::new(), limit, window: (1 << bits) - 16, recent: [4, 11, 15, 16] };
    while s.meta_block()? {}
    Ok(s.out)
}

impl Stream<'_> {
    /// Decode one meta-block; false after the last.
    fn meta_block(&mut self) -> Result<bool> {
        let last = self.br.bool()?;
        if last && self.br.bool()? {
            return Ok(false);
        }
        let nibbles = self.br.read(2)?;
        if nibbles == 3 {
            if self.br.bool()? {
                return Err(corrupt());
            }
            let bytes = self.br.read(2)?;
            let mut skip = 0usize;
            for i in 0..bytes {
                let b = self.br.read(8)? as usize;
                if i > 0 && i + 1 == bytes && b == 0 {
                    return Err(corrupt());
                }
                skip |= b << (8 * i);
            }
            if bytes > 0 {
                skip += 1;
            }
            self.br.align()?;
            self.br.skip(8 * skip as u32).map_err(|_| corrupt())?;
            return Ok(!last);
        }
        let nibbles = 4 + nibbles;
        let coded = self.br.read(4 * nibbles)? as usize;
        // A longer count must not have been written with a leading zero nibble.
        if nibbles > 4 && coded >> (4 * (nibbles - 1)) == 0 {
            return Err(corrupt());
        }
        let length = coded + 1;
        if self.out.len() + length > self.limit {
            return Err(Error::unsupported("Brotli output too large"));
        }
        if !last && self.br.bool()? {
            self.br.align()?;
            let start = self.br.pos / 8;
            let bytes = self.br.data.get(start..start + length).ok_or_else(corrupt)?;
            self.out.extend_from_slice(bytes);
            self.br.pos += 8 * length;
            return Ok(true);
        }
        self.compressed(length)?;
        Ok(!last)
    }

    fn compressed(&mut self, mut remaining: usize) -> Result<()> {
        let br = &mut self.br;
        let mut literals = Blocks::read(br)?;
        let mut commands = Blocks::read(br)?;
        let mut distances = Blocks::read(br)?;
        let postfix = br.read(2)?;
        let direct = (br.read(4)? << postfix) as usize;
        let modes: Vec<usize> = (0..literals.types).map(|_| br.read(2).map(|m| m as usize)).collect::<Result<_>>()?;
        let literal_trees = read_count(br)?;
        let literal_map = read_context_map(br, 64 * literals.types, literal_trees)?;
        let distance_trees = read_count(br)?;
        let distance_map = read_context_map(br, 4 * distances.types, distance_trees)?;
        let literal_codes: Vec<Code> = (0..literal_trees).map(|_| read_code(br, 256)).collect::<Result<_>>()?;
        let command_codes: Vec<Code> = (0..commands.types).map(|_| read_code(br, 704)).collect::<Result<_>>()?;
        let alphabet = 16 + direct + (48 << postfix);
        let distance_codes: Vec<Code> = (0..distance_trees).map(|_| read_code(br, alphabet)).collect::<Result<_>>()?;

        while remaining > 0 {
            let br = &mut self.br;
            let command = usize::from(command_codes[commands.next(br)?].decode(br)?);
            let group = command >> 6;
            let (insert_code, copy_code) = if group < 2 {
                ((command >> 3) & 7, (command & 7) + 8 * group)
            } else {
                let g = group - 2;
                (usize::from(INSERT_START[g]) + ((command >> 3) & 7), usize::from(COPY_START[g]) + (command & 7))
            };
            let insert = INSERT_BASE[insert_code] as usize + br.read(INSERT_BITS[insert_code])? as usize;
            let copy = COPY_BASE[copy_code] as usize + br.read(COPY_BITS[copy_code])? as usize;
            if insert > remaining {
                return Err(corrupt());
            }
            for _ in 0..insert {
                let kind = literals.next(br)?;
                let n = self.out.len();
                let (p1, p2) = (
                    if n > 0 { usize::from(self.out[n - 1]) } else { 0 },
                    if n > 1 { usize::from(self.out[n - 2]) } else { 0 },
                );
                let table = &CONTEXT[modes[kind] * 512..][..512];
                let context = usize::from(table[p1] | table[256 + p2]);
                let tree = usize::from(literal_map[kind * 64 + context]);
                self.out.push(literal_codes[tree].decode(br)? as u8);
            }
            remaining -= insert;
            if remaining == 0 {
                break;
            }
            let code = if group < 2 {
                0
            } else {
                let kind = distances.next(br)?;
                let tree = usize::from(distance_map[kind * 4 + copy.saturating_sub(2).min(3)]);
                usize::from(distance_codes[tree].decode(br)?)
            };
            let distance = self.distance(code, postfix, direct)?;
            let reach = self.out.len().min(self.window);
            if distance as usize <= reach {
                if copy > remaining {
                    return Err(corrupt());
                }
                if code != 0 {
                    self.recent = [distance, self.recent[0], self.recent[1], self.recent[2]];
                }
                let from = self.out.len() - distance as usize;
                for i in 0..copy {
                    self.out.push(self.out[from + i]);
                }
                remaining -= copy;
            } else {
                let produced = self.word(copy, distance as usize - reach - 1)?;
                if produced > remaining {
                    return Err(corrupt());
                }
                remaining -= produced;
            }
        }
        Ok(())
    }

    /// The distance a distance symbol stands for.
    fn distance(&mut self, code: usize, postfix: u32, direct: usize) -> Result<i64> {
        let r = &self.recent;
        let distance = match code {
            0..=3 => r[code],
            4..=9 => r[0] + [-1, 1, -2, 2, -3, 3][code - 4],
            10..=15 => r[1] + [-1, 1, -2, 2, -3, 3][code - 10],
            _ if code < 16 + direct => (code - 15) as i64,
            _ => {
                let c = code - direct - 16;
                let bits = 1 + (c >> (postfix + 1)) as u32;
                let high = c >> postfix;
                let low = c & ((1 << postfix) - 1);
                let offset = ((2 + (high & 1)) << bits) - 4;
                let extra = self.br.read(bits)? as usize;
                (((offset + extra) << postfix) + low + direct + 1) as i64
            }
        };
        if distance <= 0 { Err(corrupt()) } else { Ok(distance) }
    }

    /// Copy a transformed dictionary word to the output; its length.
    fn word(&mut self, len: usize, id: usize) -> Result<usize> {
        if !(4..=24).contains(&len) {
            return Err(corrupt());
        }
        let bits = DICT_BITS[len];
        let (index, transform) = (id & ((1 << bits) - 1), id >> bits);
        if transform >= TRANSFORMS.len() {
            return Err(corrupt());
        }
        let at = dict_offset(len) + index * len;
        let mut word = DICTIONARY[at..at + len].to_vec();
        let (prefix, edit, suffix) = TRANSFORMS[transform];
        let word: &mut [u8] = match edit {
            0 | 10 | 11 => &mut word[..],
            1..=9 => &mut word[..len - usize::from(edit).min(len)],
            _ => &mut word[(usize::from(edit) - 11).min(len)..],
        };
        match edit {
            10 => {
                capitalize(word);
            }
            11 => {
                let mut at = 0;
                while at < word.len() {
                    at += capitalize(&mut word[at..]);
                }
            }
            _ => {}
        }
        let before = self.out.len();
        self.out.extend_from_slice(prefix);
        self.out.extend_from_slice(word);
        self.out.extend_from_slice(suffix);
        let made = self.out.len() - before;
        if self.out.len() > self.limit {
            return Err(Error::unsupported("Brotli output too large"));
        }
        Ok(made)
    }
}

/// Upper-case the UTF-8 character at the start of `word`, as Brotli defines it; how many bytes it spans.
fn capitalize(word: &mut [u8]) -> usize {
    match word.first() {
        None => 0,
        Some(&b) if b < 0xc0 => {
            if b.is_ascii_lowercase() {
                word[0] ^= 32;
            }
            1
        }
        Some(&b) if b < 0xe0 => {
            if let Some(second) = word.get_mut(1) {
                *second ^= 32;
            }
            2
        }
        Some(_) => {
            if let Some(third) = word.get_mut(2) {
                *third ^= 5;
            }
            3
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dictionary_is_the_published_one() {
        assert_eq!(DICTIONARY.len(), 122_784);
        assert_eq!(dict_offset(5), 4096);
        assert_eq!(dict_offset(25), DICTIONARY.len());
        assert_eq!(rc_core::util::checksum::crc32(DICTIONARY), 0x5136cb04);
    }

    #[test]
    fn the_empty_stream_and_a_stored_block() {
        assert_eq!(decompress(&[0x06], 10).unwrap(), b"");
        let stored = [
            0x83, 0x09, 0x80, 0x28, 0x29, 0x2a, 0x2b, 0x2c, 0x2d, 0x2e, 0x2f, 0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36,
            0x37, 0x38, 0x39, 0x3a, 0x3b, 0x03,
        ];
        let expected: Vec<u8> = (40..60).collect();
        assert_eq!(decompress(&stored, 20).unwrap(), expected);
        assert!(decompress(&stored, 19).is_err());
        assert!(decompress(&stored[..10], 20).is_err());
    }

    /// Made by libbrotli at quality 11: text that uses the dictionary and its transforms.
    #[test]
    fn text_with_dictionary_words() {
        let packed = [
            0x42, 0x10, 0x00, 0x94, 0x91, 0xd2, 0xcd, 0x5c, 0x04, 0x31, 0x3b, 0xd2, 0x9b, 0xb7, 0x40, 0x12, 0x0d, 0xb0,
            0x55, 0x90, 0x25, 0xfd, 0x57, 0xd8, 0x9b, 0x53, 0x0e, 0x1c, 0x0a, 0xac, 0xb5, 0xfc, 0x44, 0x5f, 0x76, 0x50,
            0xbe, 0xc7, 0xd8, 0x1a, 0x4a, 0x24, 0x13, 0x79, 0x8f, 0x0d, 0xa1, 0x12, 0x27, 0x1f, 0x12, 0xb2, 0x10, 0x3c,
            0x8d, 0xff, 0x88, 0xa5, 0x60, 0xaf, 0x20, 0x6c, 0xbc, 0xda, 0x30, 0x87, 0x85, 0x61, 0x7b, 0x54, 0x6c, 0x00,
        ];
        let text = "The quick brown fox jumps over the lazy dog. The quick brown fox, the lazy dog; \
                    <html><body>International Information</body></html>";
        assert_eq!(decompress(&packed, 1000).unwrap(), text.as_bytes());
        for cut in 0..packed.len() {
            assert!(decompress(&packed[..cut], 1000).is_err(), "cut at {cut}");
        }
    }

    #[test]
    fn repeats_and_small_windows() {
        let packed = [0xe2, 0x02, 0x00, 0x80, 0x78, 0x00, 0x1c, 0x0f, 0x7d, 0xc2, 0x21, 0x28, 0xa7, 0x3b];
        assert_eq!(decompress(&packed, 100).unwrap(), [0, 1, 2, 3, 4, 5, 6, 7].repeat(3));
    }
}
