//! The parts of JPEG XL's entropy coding the encoder uses: "hybrid integers" (a prefix-coded token plus raw bits) and
//! Brotli-style prefix code descriptions.

use rc_core::util::bitio::LsbWriter;
use rc_core::util::huffman::{build_lengths, lsb_codes};

/// Values below `1 << SPLIT` are their own token; larger ones put their exponent and top mantissa bit in the token.
const SPLIT: u32 = 4;
const MSB_IN_TOKEN: u32 = 2;

#[derive(Clone, Copy)]
pub struct Token {
    symbol: u16,
    nbits: u8,
    bits: u32,
}

pub fn tokenize(v: u32) -> Token {
    if v < 1 << SPLIT {
        return Token { symbol: v as u16, nbits: 0, bits: 0 };
    }
    let exp = v.ilog2();
    let nbits = exp - MSB_IN_TOKEN;
    let top = (v >> nbits) & ((1 << MSB_IN_TOKEN) - 1);
    let symbol = (1 << SPLIT) + ((exp - SPLIT) << MSB_IN_TOKEN) + top;
    Token { symbol: symbol as u16, nbits: nbits as u8, bits: v & ((1 << nbits) - 1) }
}

/// Number of symbols a code can have: enough for any `u32`.
pub const ALPHABET: usize = (1 << SPLIT) + ((32 - SPLIT as usize) << MSB_IN_TOKEN);

impl Token {
    pub fn symbol(self) -> usize {
        usize::from(self.symbol)
    }

    /// The raw bits that follow the symbol.
    pub fn put_extra(self, out: &mut LsbWriter) {
        out.put(self.bits, u32::from(self.nbits));
    }

    pub fn extra_bits(self) -> u32 {
        u32::from(self.nbits)
    }
}

/// One prefix code over token symbols.
pub struct Code {
    lengths: Vec<u8>,
    codes: Vec<u16>,
}

impl Code {
    pub fn from_freqs(freqs: &[u32]) -> Code {
        // A code that only ever says 0 has a one-symbol alphabet: no description, and no bits per token.
        if freqs.iter().skip(1).all(|&f| f == 0) {
            return Code { lengths: vec![0], codes: vec![0] };
        }
        let mut freqs = freqs.to_vec();
        freqs.resize(freqs.len().max(2), 0);
        // The description below needs at least two symbols.
        if freqs.iter().filter(|&&f| f > 0).count() < 2 {
            freqs[0] = freqs[0].saturating_add(1);
            freqs[1] = freqs[1].saturating_add(1);
        }
        let lengths = build_lengths(&freqs, 15);
        let codes = lsb_codes(&lengths);
        Code { lengths, codes }
    }

    pub fn put(&self, out: &mut LsbWriter, t: Token) {
        let s = t.symbol();
        out.put(u32::from(self.codes[s]), u32::from(self.lengths[s]));
        out.put(t.bits, u32::from(t.nbits));
    }

    fn alphabet(&self) -> usize {
        self.lengths.iter().rposition(|&l| l > 0).map_or(1, |i| i + 1)
    }

    fn write_lengths(&self, out: &mut LsbWriter) {
        // A complex code with no lengths skipped. Every code length 0..=15 gets a 4-bit code of its own; the two
        // repeat codes are unused. In the fixed code for these lengths, "4" is `01` and "0" is `00`.
        out.put(0, 2);
        for symbol in [1u8, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15] {
            out.put(u32::from(symbol < 16), 2);
        }
        for &len in &self.lengths[..self.alphabet()] {
            out.put(u32::from(len).reverse_bits() >> 28, 4);
        }
    }
}

/// The prefix codes of an entropy-coded stream, one per context.
fn write_codes(out: &mut LsbWriter, codes: &[Code]) {
    out.put(1, 1); // prefix codes
    for _ in codes {
        write_uint_config(out, 15);
    }
    for c in codes {
        write_alphabet_size(out, c.alphabet() as u32);
    }
    for c in codes.iter().filter(|c| c.alphabet() > 1) {
        c.write_lengths(out);
    }
}

/// The context map, itself entropy coded.
pub fn write_context_map(out: &mut LsbWriter, map: &[u8]) {
    out.put(0, 1); // not the fixed-width form
    out.put(0, 1); // no move-to-front
    let tokens: Vec<Token> = map.iter().map(|&c| tokenize(u32::from(c))).collect();
    let code = Code::from_freqs(&histogram(&tokens));
    out.put(0, 1); // no LZ77
    write_codes(out, std::slice::from_ref(&code));
    for t in tokens {
        code.put(out, t);
    }
}

fn histogram(tokens: &[Token]) -> [u32; ALPHABET] {
    let mut h = [0; ALPHABET];
    for t in tokens {
        h[t.symbol()] += 1;
    }
    h
}

/// How values split into token and raw bits; `log_alpha` is the width of the alphabet the stream declares.
pub fn write_uint_config(out: &mut LsbWriter, log_alpha: u32) {
    out.put(SPLIT, u32::BITS - log_alpha.leading_zeros()); // split exponent
    out.put(MSB_IN_TOKEN, 3); // most significant bits in the token
    out.put(0, 32 - (SPLIT - MSB_IN_TOKEN).leading_zeros()); // no least significant bits
}

fn write_alphabet_size(out: &mut LsbWriter, size: u32) {
    let n = size - 1;
    if n == 0 {
        out.put(0, 1);
        return;
    }
    let exp = n.ilog2();
    out.put(1, 1);
    out.put(exp, 4);
    out.put(n - (1 << exp), exp);
}

/// A decision tree: pixels go to `above` when the property exceeds `value`, else to `rest`.
pub enum Tree {
    Split { property: u32, value: i32, above: Box<Tree>, rest: Box<Tree> },
    Leaf { predictor: u32, id: usize },
}

fn pack_signed(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

/// Write the tree breadth first, which is the order a decoder numbers the leaves (and so the contexts) in. Returns the
/// `id` of each leaf in that order.
pub fn write_tree(out: &mut LsbWriter, root: &Tree) -> Vec<usize> {
    let mut tokens = Vec::new();
    let mut order = Vec::new();
    let mut queue = std::collections::VecDeque::from([root]);
    while let Some(node) = queue.pop_front() {
        match node {
            Tree::Split { property, value, above, rest } => {
                tokens.extend([tokenize(property + 1), tokenize(pack_signed(*value))]);
                queue.extend([above.as_ref(), rest.as_ref()]);
            }
            Tree::Leaf { predictor, id } => {
                // leaf marker, predictor, offset, multiplier log, multiplier bits
                tokens.extend([0, *predictor, 0, 0, 0].map(tokenize));
                order.push(*id);
            }
        }
    }
    let code = Code::from_freqs(&histogram(&tokens));
    out.put(0, 1); // no LZ77
    out.put(1, 1); // the six tree contexts share ...
    out.put(0, 2); // ... one code
    write_codes(out, std::slice::from_ref(&code));
    for t in tokens {
        code.put(out, t);
    }
    order
}
