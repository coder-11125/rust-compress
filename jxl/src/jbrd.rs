//! What it takes to rebuild a JPEG file byte for byte from the coefficients in the codestream: its markers, tables,
//! scan layout and metadata, stored in the container's `jbrd` box.
//!
//! The file is rewritten from the parsed description and compared with the original before the box is made, so a file
//! written by an unusual encoder (odd padding bits, redundant zero runs, data between markers) is reported as not
//! reversible rather than being recovered wrongly.

use rc_core::util::bitio::LsbWriter;
use rc_jpeg::ZIGZAG;
use rc_jpeg::encode::CoefImage;

/// Correction bits after which libjpeg ends an end-of-band run early.
const MAX_REFINEMENT_BITS: usize = 937;

struct Quant {
    precision: u8,
    index: u8,
    last: bool,
    values: [u16; 64],
}

struct Huffman {
    ac: bool,
    id: u8,
    last: bool,
    counts: [u8; 16],
    values: Vec<u8>,
}

struct Component {
    id: u8,
    h: usize,
    v: usize,
    table: u8,
}

struct Scan {
    /// Component index, DC table, AC table.
    components: Vec<(usize, u8, u8)>,
    ss: u8,
    se: u8,
    ah: u8,
    al: u8,
    /// Blocks before which an end-of-band run was ended without having to be.
    resets: Vec<u32>,
}

#[derive(Default)]
struct Jpeg {
    /// The second byte of every marker after the start of image.
    markers: Vec<u8>,
    /// Application and comment segments, each from its marker byte on.
    app: Vec<Vec<u8>>,
    com: Vec<Vec<u8>>,
    quant: Vec<Quant>,
    huffman: Vec<Huffman>,
    components: Vec<Component>,
    sof: u8,
    width: usize,
    height: usize,
    restart_interval: usize,
    scans: Vec<Scan>,
    tail: Vec<u8>,
}

fn parse(data: &[u8]) -> Option<Jpeg> {
    let mut j = Jpeg::default();
    if !data.starts_with(&[0xff, 0xd8]) {
        return None;
    }
    let mut at = 2;
    loop {
        if *data.get(at)? != 0xff {
            return None;
        }
        let marker = *data.get(at + 1)?;
        j.markers.push(marker);
        if j.markers.len() > 16384 {
            return None;
        }
        if marker == 0xd9 {
            j.tail = data[at + 2..].to_vec();
            break;
        }
        let len = usize::from(*data.get(at + 2)?) << 8 | usize::from(*data.get(at + 3)?);
        let segment = data.get(at + 4..at + 2 + len)?;
        let whole = &data[at + 1..at + 2 + len];
        at += 2 + len;
        match marker {
            0xc0..=0xc2 => {
                if j.sof != 0 || *segment.first()? != 8 {
                    return None;
                }
                j.sof = marker;
                j.height = usize::from(*segment.get(1)?) << 8 | usize::from(*segment.get(2)?);
                j.width = usize::from(*segment.get(3)?) << 8 | usize::from(*segment.get(4)?);
                let n = usize::from(*segment.get(5)?);
                if !(n == 1 || n == 3) || segment.len() != 6 + 3 * n {
                    return None;
                }
                for c in segment[6..].chunks_exact(3) {
                    j.components.push(Component {
                        id: c[0],
                        h: usize::from(c[1] >> 4),
                        v: usize::from(c[1] & 15),
                        table: c[2],
                    });
                }
            }
            0xc4 => {
                let mut s = segment;
                while !s.is_empty() {
                    let counts: [u8; 16] = s.get(1..17)?.try_into().ok()?;
                    let n: usize = counts.iter().map(|&c| usize::from(c)).sum();
                    let values = s.get(17..17 + n)?.to_vec();
                    let (ac, id) = (s[0] >> 4, s[0] & 15);
                    let repeated = (1..values.len()).any(|i| values[..i].contains(&values[i]));
                    if ac > 1 || id > 3 || n == 0 || n > 256 || repeated || (ac == 0 && values.iter().any(|&v| v >= 12))
                    {
                        return None;
                    }
                    s = &s[17 + n..];
                    j.huffman.push(Huffman { ac: ac == 1, id, last: s.is_empty(), counts, values });
                }
                if segment.is_empty() {
                    return None;
                }
            }
            0xdb => {
                let mut s = segment;
                if s.is_empty() {
                    return None;
                }
                while !s.is_empty() {
                    let (precision, index) = (s[0] >> 4, s[0] & 15);
                    let size = 64 << precision.min(1);
                    let raw = s.get(1..1 + size)?;
                    let mut values = [0; 64];
                    for (k, &n) in ZIGZAG.iter().enumerate() {
                        values[n] = if precision == 0 {
                            u16::from(raw[k])
                        } else {
                            u16::from(raw[2 * k]) << 8 | u16::from(raw[2 * k + 1])
                        };
                    }
                    if precision > 1 || index > 3 || j.quant.iter().any(|q| q.index == index) {
                        return None;
                    }
                    s = &s[1 + size..];
                    j.quant.push(Quant { precision, index, last: s.is_empty(), values });
                }
            }
            0xdd => {
                if segment.len() != 2 {
                    return None;
                }
                // The format keeps a single interval, so every definition has to agree, and none may be late.
                let interval = usize::from(segment[0]) << 8 | usize::from(segment[1]);
                let first = j.markers.iter().filter(|&&m| m == 0xdd).count() == 1;
                if if first { !j.scans.is_empty() } else { interval != j.restart_interval } {
                    return None;
                }
                j.restart_interval = interval;
            }
            0xda => {
                let n = usize::from(*segment.first()?);
                if !(1..=3).contains(&n) || segment.len() != 4 + 2 * n || j.sof == 0 {
                    return None;
                }
                let mut components = Vec::new();
                for c in segment[1..1 + 2 * n].chunks_exact(2) {
                    let index = j.components.iter().position(|x| x.id == c[0])?;
                    let (dc, ac) = (c[1] >> 4, c[1] & 15);
                    if dc > 3 || ac > 3 {
                        return None;
                    }
                    components.push((index, dc, ac));
                }
                let (ss, se, a) = (segment[1 + 2 * n], segment[2 + 2 * n], segment[3 + 2 * n]);
                if ss > 63 || se > 63 || ss > se {
                    return None;
                }
                j.scans.push(Scan { components, ss, se, ah: a >> 4, al: a & 15, resets: Vec::new() });
                // Skip the entropy-coded data: it ends at the first marker that is not stuffing or a restart.
                while !(*data.get(at)? == 0xff && !matches!(*data.get(at + 1)?, 0 | 0xd0..=0xd7)) {
                    at += 1;
                }
            }
            0xe0..=0xef => j.app.push(whole.to_vec()),
            0xfe => j.com.push(whole.to_vec()),
            _ => return None,
        }
    }
    (!j.scans.is_empty() && j.quant.len() <= 3).then_some(j)
}

/// The JPEG's bit order, with a zero stuffed after every `0xFF`.
struct Bits<'a> {
    out: &'a mut Vec<u8>,
    acc: u32,
    n: u32,
}

impl Bits<'_> {
    fn put(&mut self, value: u32, n: u32) {
        for i in (0..n).rev() {
            self.acc = self.acc << 1 | (value >> i & 1);
            self.n += 1;
            if self.n == 8 {
                self.out.push(self.acc as u8);
                if self.acc == 0xff {
                    self.out.push(0);
                }
                (self.acc, self.n) = (0, 0);
            }
        }
    }

    /// Fill the last byte with ones.
    fn pad(&mut self) {
        if self.n > 0 {
            self.put(0xff, 8 - self.n);
        }
    }
}

/// Code and length of each symbol; length 0 for a symbol the table does not have.
struct Table([(u16, u8); 256]);

impl Table {
    fn new(h: &Huffman) -> Table {
        let mut table = [(0, 0); 256];
        let mut code = 0u32;
        let mut values = h.values.iter();
        for (len, &count) in (1u8..).zip(&h.counts) {
            for &v in values.by_ref().take(usize::from(count)) {
                table[usize::from(v)] = (code as u16, len);
                code += 1;
            }
            code <<= 1;
        }
        Table(table)
    }

    fn put(&self, bits: &mut Bits, symbol: u32) -> Option<()> {
        let (code, len) = self.0[symbol as usize & 255];
        bits.put(u32::from(code), u32::from(len));
        (len > 0).then_some(())
    }
}

/// An end-of-band run being collected, with the correction bits that follow it.
#[derive(Default)]
struct Run {
    length: u32,
    refinements: Vec<u8>,
}

impl Run {
    fn flush(&mut self, bits: &mut Bits, ac: Option<&Table>) -> Option<()> {
        if self.length > 0 {
            let n = self.length.ilog2();
            ac?.put(bits, n << 4)?;
            bits.put(self.length, n);
            self.length = 0;
        }
        for &b in &self.refinements {
            bits.put(u32::from(b), 1);
        }
        self.refinements.clear();
        Some(())
    }

    fn add(&mut self, bits: &mut Bits, ac: &Table, refinements: &[u8]) -> Option<()> {
        self.length += 1;
        self.refinements.extend_from_slice(refinements);
        if self.length == 0x7fff {
            self.flush(bits, Some(ac))?;
        }
        Some(())
    }
}

/// The magnitude category of `v` and its extra bits.
fn category(v: i32) -> (u32, u32) {
    let n = u32::BITS - v.unsigned_abs().leading_zeros();
    let extra = if v < 0 { v - 1 } else { v };
    (n, extra as u32 & ((1u32 << n) - 1))
}

/// One block of a sequential scan, or of a progressive scan that sends coefficients for the first time.
/// `block` is in zigzag order.
#[allow(clippy::too_many_arguments)]
fn first_pass(
    bits: &mut Bits,
    block: &[i16],
    scan: (usize, usize, u8),
    progressive: bool,
    dc: Option<&Table>,
    ac: Option<&Table>,
    last_dc: &mut i32,
    run: &mut Run,
) -> Option<()> {
    let (mut ss, se, al) = scan;
    if ss == 0 {
        let v = i32::from(block[0]) >> al;
        let (n, extra) = category(v - *last_dc);
        *last_dc = v;
        dc?.put(bits, n)?;
        bits.put(extra, n);
        ss = 1;
    }
    if ss > se {
        return Some(());
    }
    let ac = ac?;
    let mut zeros = 0;
    for &c in &block[ss..=se] {
        // The point transform rounds AC coefficients toward zero.
        let v = i32::from(c).signum() * (i32::from(c).abs() >> al);
        if v == 0 {
            zeros += 1;
            continue;
        }
        run.flush(bits, Some(ac))?;
        while zeros > 15 {
            ac.put(bits, 0xf0)?;
            zeros -= 16;
        }
        let (n, extra) = category(v);
        ac.put(bits, zeros << 4 | n)?;
        bits.put(extra, n);
        zeros = 0;
    }
    if zeros > 0 {
        if progressive {
            run.add(bits, ac, &[])?;
        } else {
            ac.put(bits, 0)?;
        }
    }
    Some(())
}

/// One block of a successive-approximation refinement scan.
fn refine(bits: &mut Bits, block: &[i16], scan: (usize, usize, u8), ac: Option<&Table>, run: &mut Run) -> Option<()> {
    let (mut ss, se, al) = scan;
    if ss == 0 {
        bits.put((i32::from(block[0]) >> al) as u32 & 1, 1);
        ss = 1;
    }
    if ss > se {
        return Some(());
    }
    let ac = ac?;
    let magnitude = |k: usize| i32::from(block[k]).abs() >> al;
    let last_new = (ss..=se).rev().find(|&k| magnitude(k) == 1).unwrap_or(0);
    let mut zeros = 0;
    let mut pending: Vec<u8> = Vec::new();
    for k in ss..=se {
        let m = magnitude(k);
        if m == 0 {
            zeros += 1;
            continue;
        }
        while zeros > 15 && k <= last_new {
            run.flush(bits, Some(ac))?;
            ac.put(bits, 0xf0)?;
            zeros -= 16;
            for b in pending.drain(..) {
                bits.put(u32::from(b), 1);
            }
        }
        if m > 1 {
            pending.push((m & 1) as u8);
            continue;
        }
        run.flush(bits, Some(ac))?;
        ac.put(bits, zeros << 4 | 1)?;
        bits.put(u32::from(block[k] > 0), 1);
        for b in pending.drain(..) {
            bits.put(u32::from(b), 1);
        }
        zeros = 0;
    }
    if zeros > 0 || !pending.is_empty() {
        run.add(bits, ac, &pending)?;
    }
    Some(())
}

/// The entropy-coded data of a scan. Records in `scan.resets` where runs were ended early.
fn write_scan(j: &Jpeg, scan: &mut Scan, ci: &CoefImage, tables: &[Option<Table>; 8], out: &mut Vec<u8>) -> Option<()> {
    let progressive = j.sof == 0xc2;
    let (ss, se, al) = if progressive { (usize::from(scan.ss), usize::from(scan.se), scan.al) } else { (0, 63, 0) };
    let hmax = j.components.iter().map(|c| c.h).max()?;
    let vmax = j.components.iter().map(|c| c.v).max()?;
    let interleaved = scan.components.len() > 1;
    // A scan of one component walks its own blocks; an interleaved one walks whole MCUs.
    let first = &j.components[scan.components[0].0];
    let (gh, gv) = if interleaved { (1, 1) } else { (first.h, first.v) };
    let (across, down) = ((j.width * gh).div_ceil(8 * hmax), (j.height * gv).div_ceil(8 * vmax));

    let mut bits = Bits { out, acc: 0, n: 0 };
    let mut run = Run::default();
    let mut last_dc = [0i32; 3];
    let (mut to_restart, mut restarts) = (j.restart_interval, 0);
    let mut block_index = 0u32;
    let mut reset_next = false;
    let run_table = scan.components[0].2;
    for my in 0..down {
        for mx in 0..across {
            if j.restart_interval > 0 {
                if to_restart == 0 {
                    run.flush(&mut bits, tables[4 + usize::from(run_table)].as_ref())?;
                    bits.pad();
                    bits.out.extend([0xff, 0xd0 + (restarts % 8) as u8]);
                    restarts += 1;
                    to_restart = j.restart_interval;
                    last_dc = [0; 3];
                }
                to_restart -= 1;
            }
            for &(index, dc, ac) in &scan.components {
                let c = &j.components[index];
                let source = ci.comps.get(index)?;
                let (nh, nv) = if interleaved { (c.h, c.v) } else { (1, 1) };
                let (dc, ac) = (tables[usize::from(dc)].as_ref(), tables[4 + usize::from(ac)].as_ref());
                for v in 0..nv {
                    for h in 0..nh {
                        let at = ((my * nv + v) * source.blocks_w + mx * nh + h) * 64;
                        let block = source.coefs.get(at..at + 64)?;
                        if reset_next {
                            run.flush(&mut bits, ac)?;
                            scan.resets.push(block_index);
                        }
                        if !progressive || scan.ah == 0 {
                            first_pass(
                                &mut bits,
                                block,
                                (ss, se, al),
                                progressive,
                                dc,
                                ac,
                                &mut last_dc[index],
                                &mut run,
                            )?;
                        } else {
                            refine(&mut bits, block, (ss, se, al), ac, &mut run)?;
                        }
                        reset_next = run.length > 0 && run.refinements.len() > MAX_REFINEMENT_BITS;
                        block_index += 1;
                    }
                }
            }
        }
    }
    run.flush(&mut bits, tables[4 + usize::from(run_table)].as_ref())?;
    bits.pad();
    Some(())
}

/// The file the description stands for.
fn rewrite(j: &mut Jpeg, ci: &CoefImage) -> Option<Vec<u8>> {
    let mut out = vec![0xff, 0xd8];
    let mut scans = std::mem::take(&mut j.scans);
    let mut tables: [Option<Table>; 8] = Default::default();
    let (mut app, mut com, mut quant, mut huffman, mut scan) = (0, 0, 0, 0, 0);
    let segment = |out: &mut Vec<u8>, marker: u8, body: &[u8]| {
        out.extend([0xff, marker]);
        out.extend(((body.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(body);
    };
    for &marker in &j.markers {
        match marker {
            0xc0..=0xc2 => {
                let mut body = vec![8];
                body.extend((j.height as u16).to_be_bytes());
                body.extend((j.width as u16).to_be_bytes());
                body.push(j.components.len() as u8);
                for c in &j.components {
                    body.extend([c.id, (c.h << 4 | c.v) as u8, c.table]);
                }
                segment(&mut out, marker, &body);
            }
            0xc4 => {
                let mut body = Vec::new();
                loop {
                    let h = j.huffman.get(huffman)?;
                    huffman += 1;
                    body.push(u8::from(h.ac) << 4 | h.id);
                    body.extend(h.counts);
                    body.extend(&h.values);
                    tables[usize::from(h.ac) * 4 + usize::from(h.id)] = Some(Table::new(h));
                    if h.last {
                        break;
                    }
                }
                segment(&mut out, marker, &body);
            }
            0xdb => {
                let mut body = Vec::new();
                loop {
                    let q = j.quant.get(quant)?;
                    quant += 1;
                    body.push(q.precision << 4 | q.index);
                    for &n in &ZIGZAG {
                        if q.precision == 0 {
                            body.push(q.values[n] as u8);
                        } else {
                            body.extend(q.values[n].to_be_bytes());
                        }
                    }
                    if q.last {
                        break;
                    }
                }
                segment(&mut out, marker, &body);
            }
            0xdd => segment(&mut out, marker, &(j.restart_interval as u16).to_be_bytes()),
            0xda => {
                let s = scans.get_mut(scan)?;
                scan += 1;
                let mut body = vec![s.components.len() as u8];
                for &(index, dc, ac) in &s.components {
                    body.extend([j.components[index].id, dc << 4 | ac]);
                }
                body.extend([s.ss, s.se, s.ah << 4 | s.al]);
                segment(&mut out, marker, &body);
                write_scan(j, s, ci, &tables, &mut out)?;
            }
            0xe0..=0xef => {
                out.push(0xff);
                out.extend(j.app.get(app)?);
                app += 1;
            }
            0xfe => {
                out.push(0xff);
                out.extend(j.com.get(com)?);
                com += 1;
            }
            _ => {
                out.extend([0xff, 0xd9]);
                out.extend(&j.tail);
            }
        }
    }
    j.scans = scans;
    Some(out)
}

/// A field with four ranges: a 2-bit selector, then `bits` more above `offset`.
fn ranged(out: &mut LsbWriter, v: u32, ranges: [(u32, u32); 4]) -> Option<()> {
    let (selector, (offset, bits)) =
        (0u32..).zip(ranges).find(|&(_, (offset, bits))| v >= offset && u64::from(v - offset) < 1 << bits)?;
    out.put(selector, 2);
    out.put(v - offset, bits);
    Some(())
}

/// An uncompressed Brotli stream.
fn brotli_stored(out: &mut LsbWriter, data: &[u8]) {
    out.put(0, 1); // 64 KiB window
    for chunk in data.chunks(1 << 16) {
        out.put(0, 1); // not the last block
        out.put(0, 2); // a 16-bit length
        out.put(chunk.len() as u32 - 1, 16);
        out.put(1, 1); // uncompressed
        out.align();
        out.put_bytes(chunk);
    }
    out.put(3, 2); // an empty last block
}

fn serialize(j: &Jpeg) -> Option<Vec<u8>> {
    let mut out = LsbWriter::new();
    let gray = j.components.len() == 1;
    out.put(u32::from(gray), 1);
    for &m in &j.markers {
        out.put(u32::from(m.checked_sub(0xc0)?), 6);
    }
    for a in &j.app {
        out.put(0, 2); // kept verbatim
        out.put(u32::try_from(a.len() - 1).ok()?, 16);
    }
    for c in &j.com {
        out.put(u32::try_from(c.len() - 1).ok()?, 16);
    }
    ranged(&mut out, j.quant.len() as u32, [(1, 0), (2, 0), (3, 0), (4, 0)])?;
    for q in &j.quant {
        out.put(u32::from(q.precision), 1);
        out.put(u32::from(q.index), 2);
        out.put(u32::from(q.last), 1);
    }
    let ids: Vec<u8> = j.components.iter().map(|c| c.id).collect();
    match ids.as_slice() {
        [1] => out.put(0, 2),
        [1, 2, 3] => out.put(1, 2),
        _ => {
            out.put(3, 2);
            ranged(&mut out, ids.len() as u32, [(1, 0), (2, 0), (3, 0), (4, 0)])?;
            for &id in &ids {
                out.put(u32::from(id), 8);
            }
        }
    }
    for c in &j.components {
        out.put(j.quant.iter().position(|q| q.index == c.table)? as u32, 2);
    }
    ranged(&mut out, j.huffman.len() as u32, [(4, 0), (2, 3), (10, 4), (26, 6)])?;
    for h in &j.huffman {
        out.put(u32::from(h.ac), 1);
        out.put(u32::from(h.id), 2);
        out.put(u32::from(h.last), 1);
        // One more code of the longest length stands for the unused end-of-input symbol.
        let longest = h.counts.iter().rposition(|&c| c > 0)?;
        for len in 0..=16 {
            let count = if len == 0 { 0 } else { u32::from(h.counts[len - 1]) + u32::from(len - 1 == longest) };
            ranged(&mut out, count, [(0, 0), (1, 0), (2, 3), (0, 8)])?;
        }
        for v in h.values.iter().map(|&v| u32::from(v)).chain([256]) {
            ranged(&mut out, v, [(0, 2), (4, 2), (8, 4), (1, 8)])?;
        }
    }
    for s in &j.scans {
        ranged(&mut out, s.components.len() as u32, [(1, 0), (2, 0), (3, 0), (4, 0)])?;
        out.put(u32::from(s.ss), 6);
        out.put(u32::from(s.se), 6);
        out.put(u32::from(s.al), 4);
        out.put(u32::from(s.ah), 4);
        for &(index, dc, ac) in &s.components {
            out.put(index as u32, 2);
            out.put(u32::from(ac), 2);
            out.put(u32::from(dc), 2);
        }
        ranged(&mut out, 0, [(0, 0), (1, 0), (2, 0), (3, 3)])?; // no particular pass needed
    }
    if j.markers.contains(&0xdd) {
        out.put(j.restart_interval as u32, 16);
    }
    for s in &j.scans {
        ranged(&mut out, s.resets.len() as u32, [(0, 0), (1, 2), (4, 4), (20, 16)])?;
        let mut next = 0;
        for &block in &s.resets {
            ranged(&mut out, block - next, [(0, 0), (1, 3), (9, 5), (41, 28)])?;
            next = block + 1;
        }
        ranged(&mut out, 0, [(0, 0), (1, 2), (4, 4), (20, 16)])?; // no extra zero runs
    }
    ranged(&mut out, u32::try_from(j.tail.len()).ok()?, [(0, 0), (1, 8), (257, 16), (65793, 22)])?;
    out.put(0, 1); // padding bits are all ones
    out.align();
    let verbatim: Vec<u8> = j.app.iter().chain(&j.com).chain([&j.tail]).flatten().copied().collect();
    brotli_stored(&mut out, &verbatim);
    Some(out.finish())
}

/// The contents of the `jbrd` box for the JPEG `data`, whose coefficients are `ci`; `None` if the file could not be
/// rebuilt exactly.
pub fn reconstruction_data(data: &[u8], ci: &CoefImage) -> Option<Vec<u8>> {
    let mut j = parse(data)?;
    // The decoder takes the sampling factors and tables from the codestream.
    if j.components.len() != ci.comps.len()
        || (j.components.len() == 1 && (j.components[0].h, j.components[0].v) != (1, 1))
    {
        return None;
    }
    let used: Vec<u8> = j.components.iter().map(|c| c.table).collect();
    for (i, q) in j.quant.iter().enumerate() {
        if !used.contains(&q.index) && (i == 0 || q.values != j.quant[i - 1].values) {
            return None;
        }
    }
    for c in &j.components {
        let carried = ci.qtables.get(usize::from(c.table)).copied().flatten()?;
        let q = j.quant.iter().find(|q| q.index == c.table)?;
        if q.values.iter().zip(carried).any(|(&a, b)| a != u16::from(b)) {
            return None;
        }
    }
    (rewrite(&mut j, ci)? == data).then(|| serialize(&j))?
}
