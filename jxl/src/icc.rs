//! ICC colour profiles. The codestream stores a profile as differences from a predicted header followed by commands;
//! the one command used here copies the rest as it is.

use crate::ans::{Coder, Histogram, Tokens};
use crate::entropy::{ALPHABET, tokenize};
use rc_core::error::{Error, Result};
use rc_core::util::bitio::LsbWriter;

const HEADER: usize = 128;
const CONTEXTS: usize = 41;

fn varint(out: &mut Vec<u8>, mut v: usize) {
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn predicted(icc: &[u8]) -> Vec<u8> {
    let mut header = [0u8; HEADER];
    header[..4].copy_from_slice(&(icc.len() as u32).to_be_bytes());
    header[8] = 4;
    header[12..24].copy_from_slice(b"mntrRGB XYZ ");
    header[36..40].copy_from_slice(b"acsp");
    header[70..72].copy_from_slice(&[246, 214]);
    header[73] = 1;
    header[78..80].copy_from_slice(&[211, 45]);

    let mut residuals = Vec::new();
    for (i, &byte) in icc.iter().take(HEADER).enumerate() {
        // Later bytes are guessed from earlier ones.
        match i {
            8 => header[80..84].copy_from_slice(&icc[4..8]),
            41 if icc[40] == b'A' => header[41..44].copy_from_slice(b"PPL"),
            41 if icc[40] == b'M' => header[41..44].copy_from_slice(b"SFT"),
            42 if icc[40..42] == *b"SG" => header[42..44].copy_from_slice(b"I "),
            42 if icc[40..42] == *b"SU" => header[42..44].copy_from_slice(b"NW"),
            _ => {}
        }
        residuals.push(byte.wrapping_sub(header[i]));
    }
    let mut commands = Vec::new();
    if icc.len() > HEADER {
        commands.push(0); // no tag list
        commands.push(1); // copy ...
        varint(&mut commands, icc.len() - HEADER); // ... the remainder
    }
    let mut out = Vec::new();
    varint(&mut out, icc.len());
    varint(&mut out, commands.len());
    out.extend(commands);
    out.extend(residuals);
    out.extend(icc.get(HEADER..).unwrap_or_default());
    out
}

/// Whether `icc` is a profile for grey (`Some(true)`) or RGB (`Some(false)`) data.
pub fn is_gray(icc: &[u8]) -> Option<bool> {
    match icc.get(16..20)? {
        b"GRAY" => Some(true),
        b"RGB " => Some(false),
        _ => None,
    }
}

/// Write the profile as it appears after the image header.
pub fn write(out: &mut LsbWriter, icc: &[u8]) -> Result<()> {
    if icc.len() > 1 << 24 {
        return Err(Error::unsupported("JPEG XL: colour profile too large"));
    }
    let data = predicted(icc);
    // The length, as a variable-width integer.
    let mut rest = data.len() as u64;
    out.put(3, 2);
    out.put(rest as u32 & 0xfff, 12);
    rest >>= 12;
    while rest > 0 {
        out.put(1, 1);
        out.put(rest as u32 & 0xff, 8);
        rest >>= 8;
    }
    out.put(0, 1);

    let tokens: Tokens = data.iter().map(|&b| (0, tokenize(u32::from(b)))).collect();
    let mut histogram: Histogram = [0; ALPHABET];
    for &(_, t) in &tokens {
        histogram[t.symbol()] += 1;
    }
    let coder = Coder::new(vec![0; CONTEXTS], &[histogram]);
    coder.write_header(out);
    coder.write(out, &tokens);
    Ok(())
}
