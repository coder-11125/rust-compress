//! JPEG XL's asymmetric numeral system coder. Unlike a prefix code it can spend much less than a bit on a likely
//! symbol, which is what zero coefficients and flat areas need.

use crate::entropy::{self, ALPHABET, Token};
use rc_core::util::bitio::LsbWriter;

/// Probabilities are fractions of `1 << LOG_TABLE`.
const LOG_TABLE: u32 = 12;
const TABLE: u32 = 1 << LOG_TABLE;
/// The alias table has `1 << LOG_ALPHA` entries, enough for every token symbol.
const LOG_ALPHA: u32 = 7;
const _: () = assert!(ALPHABET == 1 << LOG_ALPHA);
const ENTRY: u32 = TABLE >> LOG_ALPHA;
/// The state a decoder starts a stream's end with.
const FINAL_STATE: u32 = 0x13 << 16;

pub type Histogram = [u32; ALPHABET];

/// A token and the context it is coded in.
pub type Tokens = Vec<(u16, Token)>;

struct Distribution {
    freqs: [u32; ALPHABET],
    /// `slots[first[s]..][..freqs[s]]` are the table positions that decode to `s`, in order of their offset.
    first: [u32; ALPHABET],
    slots: Vec<u16>,
}

/// Scale counts so they add up to `TABLE`, keeping every symbol that occurs.
fn normalize(histogram: &Histogram) -> [u32; ALPHABET] {
    let total: u64 = histogram.iter().map(|&n| u64::from(n)).sum();
    let mut freqs = [0u32; ALPHABET];
    if total == 0 {
        freqs[0] = TABLE;
        return freqs;
    }
    for (f, &n) in freqs.iter_mut().zip(histogram) {
        if n > 0 {
            *f = (((u64::from(n) * u64::from(TABLE) + total / 2) / total) as u32).max(1);
        }
    }
    let mut sum: u32 = freqs.iter().sum();
    while sum != TABLE {
        let largest = (0..ALPHABET).max_by_key(|&s| freqs[s]).unwrap_or(0);
        let change = if sum > TABLE { (sum - TABLE).min(freqs[largest] - 1) } else { TABLE - sum };
        if sum > TABLE {
            freqs[largest] -= change;
            sum -= change;
        } else {
            freqs[largest] += change;
            sum += change;
        }
    }
    freqs
}

impl Distribution {
    fn new(histogram: &Histogram) -> Distribution {
        let freqs = normalize(histogram);
        let mut first = [0; ALPHABET];
        let mut sum = 0;
        for (f, &n) in first.iter_mut().zip(&freqs) {
            *f = sum;
            sum += n;
        }
        // The decoder's alias table, built the same way it builds it.
        let used = freqs.iter().rposition(|&f| f > 0).map_or(0, |i| i + 1);
        let single = freqs.iter().position(|&f| f == TABLE);
        let mut cutoff = [0u32; ALPHABET];
        let mut right = [0usize; ALPHABET];
        let mut offset = [0u32; ALPHABET];
        if let Some(s) = single {
            for i in 0..ALPHABET {
                right[i] = s;
                offset[i] = ENTRY * i as u32;
            }
        } else {
            cutoff[..used].copy_from_slice(&freqs[..used]);
            let mut over: Vec<usize> = (0..used).filter(|&i| cutoff[i] > ENTRY).collect();
            let mut under: Vec<usize> = (0..ALPHABET).filter(|&i| i >= used || cutoff[i] < ENTRY).collect();
            while let Some(o) = over.pop() {
                let u = under.pop().expect("counts add up to the table size");
                cutoff[o] -= ENTRY - cutoff[u];
                right[u] = o;
                offset[u] = cutoff[o];
                if cutoff[o] < ENTRY {
                    under.push(o);
                } else if cutoff[o] > ENTRY {
                    over.push(o);
                }
            }
            for i in 0..ALPHABET {
                if cutoff[i] == ENTRY {
                    right[i] = i;
                    offset[i] = 0;
                    cutoff[i] = 0;
                } else {
                    offset[i] -= cutoff[i];
                }
            }
        }
        let mut slots = vec![0u16; TABLE as usize];
        for value in 0..TABLE {
            let (i, pos) = ((value / ENTRY) as usize, value % ENTRY);
            let (symbol, off) = if pos >= cutoff[i] { (right[i], offset[i] + pos) } else { (i, pos) };
            slots[(first[symbol] + off) as usize] = value as u16;
        }
        Distribution { freqs, first, slots }
    }

    fn write(&self, out: &mut LsbWriter) {
        let var_len = |out: &mut LsbWriter, v: u32| {
            if v == 0 {
                out.put(0, 1);
            } else {
                let n = v.ilog2();
                out.put(1, 1);
                out.put(n, 3);
                out.put(v - (1 << n), n);
            }
        };
        if let Some(s) = self.freqs.iter().position(|&f| f == TABLE) {
            out.put(1, 1); // simple form ...
            out.put(0, 1); // ... with one symbol
            var_len(out, s as u32);
            return;
        }
        out.put(0, 2); // neither simple nor flat
        out.put(0b111, 3); // counts are given ...
        out.put(5, 3); // ... in full precision
        let length = self.freqs.iter().rposition(|&f| f > 0).map_or(0, |i| i + 1).max(3);
        var_len(out, length as u32 - 3);
        // Each count's magnitude (0 for none, else its bit length) in a fixed prefix code.
        const CODE: [(u32, u32); 13] = [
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
        ];
        let bits = |f: u32| (u32::BITS - f.leading_zeros()) as usize;
        for &f in &self.freqs[..length] {
            out.put(CODE[bits(f)].0, CODE[bits(f)].1);
        }
        // The first of the longest counts is left out: it is whatever remains.
        let longest = self.freqs.iter().map(|&f| bits(f)).max().unwrap_or(0);
        let omitted = self.freqs.iter().position(|&f| bits(f) == longest).unwrap_or(0);
        for (s, &f) in self.freqs[..length].iter().enumerate() {
            if s != omitted && f > 1 {
                let n = f.ilog2();
                out.put(f - (1 << n), n);
            }
        }
    }
}

/// The codes of an entropy-coded stream: which distribution each context uses, and the distributions.
pub struct Coder {
    map: Vec<u8>,
    distributions: Vec<Distribution>,
}

impl Coder {
    pub fn new(map: Vec<u8>, histograms: &[Histogram]) -> Coder {
        Coder { map, distributions: histograms.iter().map(Distribution::new).collect() }
    }

    /// The same codes, for tokens whose contexts are numbered differently from the header's.
    pub fn remapped(self, map: Vec<u8>) -> Coder {
        Coder { map, ..self }
    }

    /// Everything that precedes the streams.
    pub fn write_header(&self, out: &mut LsbWriter) {
        out.put(0, 1); // no LZ77
        if self.map.len() > 1 {
            entropy::write_context_map(out, &self.map);
        }
        out.put(0, 1); // not prefix codes
        out.put(LOG_ALPHA - 5, 2);
        for _ in &self.distributions {
            entropy::write_uint_config(out, LOG_ALPHA);
        }
        for d in &self.distributions {
            d.write(out);
        }
    }

    /// One stream of tokens.
    pub fn write(&self, out: &mut LsbWriter, tokens: &[(u16, Token)]) {
        // The coder is last in, first out: encode backwards, remembering what the decoder has to refill with.
        let mut state = FINAL_STATE;
        let mut refills = vec![None; tokens.len()];
        for (refill, &(context, t)) in refills.iter_mut().zip(tokens).rev() {
            let d = &self.distributions[usize::from(self.map[usize::from(context)])];
            let (freq, first) = (d.freqs[t.symbol()], d.first[t.symbol()]);
            if u64::from(state) >= u64::from(freq) << (32 - LOG_TABLE) {
                *refill = Some(state & 0xffff);
                state >>= 16;
            }
            state = ((state / freq) << LOG_TABLE) + u32::from(d.slots[(first + state % freq) as usize]);
        }
        out.put(state, 32);
        for (refill, &(_, t)) in refills.iter().zip(tokens) {
            if let Some(bits) = *refill {
                out.put(bits, 16);
            }
            t.put_extra(out);
        }
    }
}
