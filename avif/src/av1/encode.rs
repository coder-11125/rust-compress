//! AV1 intra-frame encoder: block planning on top of the shared tile coder.
//!
//! The syntax is written by [`TileCoder`] with a [`SymbolEncoder`]; this module decides what to write. Planning
//! happens inside the coder's traversal: when it reaches a partition node or a block it asks the planner
//! (methods of `TileCoder` defined here) for the decision, which also reconstructs the block so later blocks see
//! the decoder's pixels.

use super::coef_tables::SCAN_TABLE;
use super::consts::*;
use super::entropy::Coder;
use super::frame::Plane;
use super::itx::{self, ADST_ADST, ADST_DCT, DCT_ADST, DCT_DCT};
use super::tile::{Blk, FrameState, StoredCoefs, TileCoder};

/// Source pictures and encoder tuning, attached to a [`TileCoder`] that encodes.
pub struct EncSrc {
    /// Source planes padded to the frame buffer size (edge replicated).
    pub planes: Vec<Plane>,
    /// Lagrange multiplier: cost = sse + lambda * bits (bits in 1/256 units are converted by the caller).
    pub lambda: f64,
    /// Fixed block size used by the simple planner.
    pub fixed_bsize: u8,
    /// Rounding offset of the quantizer, 0..=256 (256 = round to nearest).
    pub quant_round: i64,
    /// Rounding offset that decides between zero and one (never above `quant_round`): a one costs more bits than the
    /// squared error it saves unless the coefficient is clearly past the half.
    pub zero_round: i64,
    /// Search effort 0..=9: higher examines more partitions and modes.
    pub effort: u8,
    /// Choose partitions with cheap evaluations first, then evaluate the chosen blocks in full.
    pub fast: bool,
    /// Edge directions of the luma source, for the cheap search.
    pub orient: Option<std::sync::Arc<super::rdo::Orient>>,
    /// Index of the source for finding intra block copy vectors, when the frame allows them.
    pub ibc: Option<std::sync::Arc<super::ibc_search::IbcIndex>>,
}

/// Pad (replicating edges) the planes of a picture to the size of the frame buffers in `fs`.
pub fn pad_source(fs: &FrameState, src: &super::frame::Frame) -> Vec<Plane> {
    let mut out = Vec::new();
    for (p, dst) in fs.planes.iter().enumerate() {
        let sp = &src.planes[p];
        let mut pl = Plane::new(dst.width, dst.height);
        for y in 0..dst.height {
            let sy = y.min(sp.height - 1);
            let row = sp.row(sy);
            let drow = pl.row_mut(y);
            for (x, d) in drow.iter_mut().enumerate() {
                *d = row[x.min(sp.width - 1)];
            }
        }
        out.push(pl);
    }
    out
}

/// Quantize forward-transform output (`coefs`, row stride = transform width) into the specification's raster
/// order, returning the number of coefficients up to the last non-zero one in scan order.
#[allow(clippy::too_many_arguments)]
pub fn quantize(
    coefs: &[i32],
    tx_sz: u8,
    tx_type: u8,
    dc_q: i64,
    ac_q: i64,
    round: i64,
    zero_round: i64,
    qm: Option<&[u8]>,
    out: &mut [i32; 1024],
) -> usize {
    let tw = TX_W[tx_sz as usize] as usize;
    let th = TX_H[tx_sz as usize] as usize;
    let (cw, ch) = (tw.min(32), th.min(32));
    let tx_sz_ctx = ((TX_SQR[tx_sz as usize] + TX_SQR_UP[tx_sz as usize] + 1) >> 1) as i32;
    let shift = (tx_sz_ctx - 2).max(0);
    let mut any = false;
    for i in 0..ch {
        let (src, dst) = (&coefs[i * tw..i * tw + cw], &mut out[i * cw..(i + 1) * cw]);
        for (j, (&c, o)) in src.iter().zip(dst.iter_mut()).enumerate() {
            let mut step = if i == 0 && j == 0 { dc_q } else { ac_q };
            if let Some(m) = qm {
                step = (step * m[i * cw + j] as i64 + 16) >> 5;
            }
            let c = c as i64;
            let (num, den) = (((c.abs() << shift) * 256) + step * round, step * 256);
            let num = {
                // Zero versus one is decided with its own (smaller) rounding offset: a one is worth less than it costs.
                let r0 = zero_round.min(round);
                let zero_num = ((c.abs() << shift) * 256) + step * r0;
                if zero_num < den {
                    zero_num
                } else if num < 2 * den {
                    den
                } else {
                    num
                }
            };
            // Most coefficients quantize to zero: skip the division. Narrow operands use the cheaper 32-bit one.
            let mag = if (0..den).contains(&num) {
                0
            } else if num >= 0 && num <= u32::MAX as i64 && den <= u32::MAX as i64 {
                (num as u32 / den as u32) as i64
            } else {
                num / den
            };
            let q = mag.min(0xfffff) as i32;
            *o = if c < 0 { -q } else { q };
            any |= q != 0;
        }
    }
    if !any {
        return 0;
    }
    let class = tx_class(tx_type);
    let kind = if tx_type == IDTX {
        0
    } else {
        match class {
            TX_CLASS_VERT => 1,
            TX_CLASS_HORIZ => 2,
            _ => 0,
        }
    };
    let scan = SCAN_TABLE[tx_sz as usize][kind];
    let mut eob = 0;
    for (idx, &pos) in scan.iter().enumerate().rev() {
        if out[pos as usize] != 0 {
            eob = idx + 1;
            break;
        }
    }
    eob
}

/// Efforts up to this one choose the partition with cheap evaluations first (see `plan_sb`); above it every
/// candidate is evaluated in full.
pub const FAST_SEARCH_MAX_EFFORT: u8 = 7;

/// The cheap search's blocks are coded a little more coarsely: its rate estimates run low.
const FAST_LAMBDA: f64 = 1.2;

/// Rate model of the partition search: bits (1/256) = c0 + c1 * eob + c2 * nonzero + c3 * sum log2(1 + |level|),
/// fitted per transform size to the real coefficient cost of DCT blocks.
const FAST_RATE: [[f32; 4]; 13] = [
    [1375.63, 229.39, -70.89, 556.68],
    [1535.02, 112.54, 137.72, 500.35],
    [2567.26, 58.63, 260.54, 474.84],
    [3521.77, 28.69, 445.16, 406.11],
    [4700.47, 37.94, 375.9, 433.1],
    [1734.81, 156.75, 51.96, 522.9],
    [1672.38, 144.14, 93.67, 512.29],
    [1996.66, 83.09, 225.06, 478.71],
    [1864.72, 87.95, 200.45, 488.34],
    [2834.42, 41.18, 407.75, 412.79],
    [2598.86, 38.72, 436.48, 398.51],
    [4357.23, 28.67, 442.96, 413.76],
    [3554.58, 39.84, 222.91, 520.61],
];

/// log2(1 + n) for small n.
static LOG2_P1: [f32; 64] = {
    let mut t = [0f32; 64];
    let mut i = 0;
    while i < 64 {
        // 1 + log2 of the integer part, refined linearly: good enough for a rate model.
        let n = (i + 1) as u32;
        let fl = 31 - n.leading_zeros();
        let frac = (n as f32) / ((1u32 << fl) as f32) - 1.0;
        t[i] = fl as f32 + frac;
        i += 1;
    }
    t
};

impl<C: Coder> TileCoder<'_, C> {
    /// Partition decision for the node at (r, c): from the superblock search, or the next logged one when replaying.
    pub(crate) fn next_partition(&mut self, _r: usize, _c: usize, _bsize: u8, _has_rows: bool, _has_cols: bool) -> u8 {
        if self.replay {
            return self.part_queue.pop_front().unwrap_or(0);
        }
        let p = self.part_cache.pop_front().unwrap_or(PARTITION_SPLIT);
        self.part_log.push(p);
        p
    }

    /// The planned block at (r, c): run the analysis to obtain its coefficients and queue them for the writer.
    pub(crate) fn next_block(&mut self, r: usize, c: usize, bsize: u8) -> Blk {
        if self.replay {
            return self.blk_queue.pop_front().unwrap_or_default();
        }
        let mut b = self.blk_cache.pop_front().unwrap_or_default();
        b.mi_row = r;
        b.mi_col = c;
        b.bsize = bsize;
        self.set_block_geometry(&mut b);
        let log = self.analyze_block(&mut b);
        b.skip = log.iter().all(|s| s.eob == 0);
        if self_check() {
            let np = if b.has_chroma { 3 } else { 1 };
            let mut snap = Vec::new();
            for plane in 0..np {
                let (sx, sy) = self.plane_sub(plane);
                let (x0, y0) = ((b.mi_col >> sx) * 4, (b.mi_row >> sy) * 4);
                let (w, h) = ((block_width(b.bsize) >> sx).max(4), (block_height(b.bsize) >> sy).max(4));
                let pl = &self.f.planes[plane];
                let mut v = Vec::with_capacity(w * h);
                for i in 0..h {
                    for j in 0..w {
                        v.push(pl.at(x0 + j, y0 + i));
                    }
                }
                snap.push(v);
            }
            self.dbg_snap = Some(snap);
        }
        // A skipped block codes no coefficients at all, so nothing is queued for it.
        if !b.skip {
            for sc in &log {
                self.coef_queue.push_back(sc.clone());
                self.coef_log.push(sc.clone());
            }
        }
        self.blk_log.push(b.clone());
        b
    }

    /// Run the residual traversal in analysis mode: predict, transform, quantize and reconstruct every transform
    /// block of `b`, returning the coefficients in coding order.
    pub(crate) fn analyze_block(&mut self, b: &mut Blk) -> Vec<StoredCoefs> {
        let saved = self.block_decoded;
        if b.is_inter {
            // The transform tree reads InterTxSizes, which the block's syntax would set; the plan is unsplit.
            let (rows, cols) = (self.f.mi_rows, self.f.mi_cols);
            let (bw4, bh4) = (NUM_4X4_WIDE[b.bsize as usize] as usize, NUM_4X4_HIGH[b.bsize as usize] as usize);
            for row in b.mi_row..(b.mi_row + bh4).min(rows) {
                for col in b.mi_col..(b.mi_col + bw4).min(cols) {
                    self.f.inter_tx_size[row * cols + col] = b.tx_size;
                }
            }
        }
        self.pre_coefs.clear();
        if let Some(pre) = &b.pre {
            self.pre_coefs.extend(pre.iter().cloned());
        }
        self.analyzing = true;
        self.analysis_log.clear();
        let _ = self.residual(b);
        self.analyzing = false;
        self.block_decoded = saved;
        std::mem::take(&mut self.analysis_log)
    }

    /// Transform block analysis: pick the transform type, quantize, and reconstruct into the frame buffer
    /// (which already holds the prediction).
    pub(crate) fn analyze_tx(&mut self, b: &Blk, plane: usize, x: usize, y: usize, tx_sz: u8) -> StoredCoefs {
        let tw = TX_W[tx_sz as usize] as usize;
        let th = TX_H[tx_sz as usize] as usize;
        let bit_depth = self.f.seq.color.bit_depth;
        let (dc_q, ac_q) = self.quant_steps(b, plane);
        let (round, lambda, zero_round) =
            self.enc_src.as_ref().map_or((128, 0.0, 128), |e| (e.quant_round, e.lambda, e.zero_round));
        // Residual = source - prediction (the frame buffer holds the prediction).
        let [mut residual, mut coefs, mut best_quant] = std::mem::take(&mut self.an_scratch);
        residual.resize(tw * th, 0);
        {
            let src = &self.enc_src.as_ref().expect("encoder source").planes[plane];
            let cur = &self.f.planes[plane];
            for i in 0..th {
                let s = &src.data[(y + i) * src.stride + x..][..tw];
                let c = &cur.data[(y + i) * cur.stride + x..][..tw];
                for ((r, &sv), &cv) in residual[i * tw..(i + 1) * tw].iter_mut().zip(s).zip(c) {
                    *r = sv as i32 - cv as i32;
                }
            }
        }
        // Only compared with the hash of the same residual computed later in this run: four independent lanes. (The
        // cheap search keeps nothing to compare with.)
        let hash = if self.proxy {
            1
        } else {
            let mut lanes = [0xcbf2_9ce4_8422_2325u64; 4];
            let mut chunks = residual.chunks_exact(4);
            for c in &mut chunks {
                for (h, &r) in lanes.iter_mut().zip(c) {
                    *h = (*h ^ (r as u32 as u64)).wrapping_mul(0x0100_0000_01b3);
                }
            }
            for (h, &r) in lanes.iter_mut().zip(chunks.remainder()) {
                *h = (*h ^ (r as u32 as u64)).wrapping_mul(0x0100_0000_01b3);
            }
            lanes.iter().fold(0u64, |a, &h| (a.rotate_left(17) ^ h).wrapping_mul(0x9e37_79b9_7f4a_7c15)) | 1
        };
        if let Some(sc) = self.pre_coefs.pop_front()
            && sc.hash == hash
        {
            {
                // The search already chose this block's coefficients for this very residual: only rebuild the
                // reconstruction.
                if sc.eob > 0 {
                    for &(pos, v) in &sc.coefs {
                        self.cb.quant[pos as usize] = v;
                    }
                    self.cb.tx_type = sc.tx_type;
                    self.reconstruct(b, plane, x, y, tx_sz);
                }
                if plane == 0 {
                    self.store_tx_type(x >> 2, y >> 2, tw >> 2, th >> 2, if sc.eob > 0 { sc.tx_type } else { DCT_DCT });
                }
                self.an_scratch = [residual, coefs, best_quant];
                return sc;
            }
        }
        let setup = self.txb_setup(b, plane, x, y, tx_sz);
        let effort = self.enc_src.as_ref().map_or(9, |e| e.effort);
        let types: &[u8] = if let Some(t) = setup.fixed_type {
            &[t][..]
        } else if setup.is_inter {
            // Block copy residuals are often sparse: the identity transform and 1-D transforms matter.
            if !self.full_tx || setup.tx_set == 3 {
                &[DCT_DCT, IDTX]
            } else {
                &[DCT_DCT, IDTX, V_DCT, H_DCT, ADST_ADST, ADST_DCT, DCT_ADST]
            }
        } else if effort < 2 || !self.full_tx {
            &[DCT_DCT]
        } else if effort >= 5 && self.enc_src.as_ref().is_some_and(|e| e.fast) {
            // The cheap search: the identity and one-dimensional transforms rarely win on natural pictures and tend to
            // be chosen on noise, which costs more than the extra types gain.
            &[DCT_DCT, ADST_ADST]
        } else if effort < 5 {
            &[DCT_DCT, ADST_ADST, IDTX]
        } else if setup.tx_set == 1 {
            &[DCT_DCT, ADST_DCT, DCT_ADST, ADST_ADST, IDTX, V_DCT, H_DCT]
        } else {
            &[DCT_DCT, ADST_DCT, DCT_ADST, ADST_ADST, IDTX]
        };
        let (cw, ch) = (tw.min(32), th.min(32));
        // Every use writes what it reads (`quantize` fills the coded area, `code_txb` clears its level scratch).
        let mut cb = self.an_cb.take().unwrap_or_default();
        // The forward transform overwrites every coefficient.
        coefs.resize(tw * th, 0);
        // (cost, type, eob, bits) of the best candidate so far, its quantized levels in `best_quant`. Candidates are
        // ranked by their coefficient-domain error (scaled to pixels), which avoids reconstructing each of them.
        let mut best: Option<(f64, u8, usize, u64)> = None;
        for &tx_type in types {
            itx::forward_transform(&residual, tw, tx_sz, tx_type, b.lossless, bit_depth, &mut coefs);
            let qm = self.quant_matrix(b, plane, tx_sz, tx_type);
            let eob = quantize(&coefs, tx_sz, tx_type, dc_q as i64, ac_q as i64, round, zero_round, qm, &mut cb.quant);
            cb.eob = eob;
            cb.tx_type = tx_type;
            let bits = if self.proxy && plane == 0 && eob > 0 {
                // The partition search only needs rough rates: a linear model of the coefficient statistics.
                let m = FAST_RATE[(tx_sz as usize).min(12)];
                let (mut nnz, mut sl) = (0f32, 0f32);
                for &q in &cb.quant[..cw * ch] {
                    if q != 0 {
                        nnz += 1.0;
                        sl += LOG2_P1[(q.unsigned_abs() as usize).min(63)];
                    }
                }
                (m[0] + m[1] * eob as f32 + m[2] * nnz + m[3] * sl).max(0.0) as u64
            } else {
                self.txb_cost(b, plane, x, y, tx_sz, &mut cb)
            };
            // Squared coefficient error: the energy of the coded area (the rest of the block is zero), corrected at
            // the nonzero levels. All sums are integers far below 2^53, so they equal the floating-point sums.
            let mut e: i64 = 0;
            for i in 0..ch {
                e += coefs[i * tw..i * tw + cw].iter().map(|&c| i64::from(c) * i64::from(c)).sum::<i64>();
            }
            if eob > 0 && !b.lossless {
                let tx_sz_ctx = ((TX_SQR[tx_sz as usize] + TX_SQR_UP[tx_sz as usize] + 1) >> 1) as i32;
                let dq_shift = (tx_sz_ctx - 2).max(0);
                let limit = 1i64 << (7 + bit_depth as i32);
                for i in 0..ch {
                    for j in 0..cw {
                        let pos = i * cw + j;
                        let q = cb.quant[pos];
                        if q == 0 {
                            continue;
                        }
                        let mut step = if pos == 0 { dc_q } else { ac_q } as i64;
                        if let Some(m) = qm {
                            step = (step * m[pos] as i64 + 16) >> 5;
                        }
                        let mut d = ((q.unsigned_abs() as i64 * step) & 0xff_ffff) >> dq_shift;
                        if q < 0 {
                            d = -d;
                        }
                        let d = d.clamp(-limit, limit - 1);
                        let c = i64::from(coefs[i * tw + j]);
                        e += (c - d) * (c - d) - c * c;
                    }
                }
            }
            let err = e as f64;
            let sse = if b.lossless { 0.0 } else { err * itx::dist_scale(tx_sz, tx_type) };
            let j = sse + lambda * bits as f64 / 256.0;
            if best.as_ref().is_none_or(|b| j < b.0) {
                best_quant.clear();
                best_quant.extend_from_slice(&cb.quant[..cw * ch]);
                best = Some((j, tx_type, eob, bits));
            }
            if tx_type == DCT_DCT && eob == 0 {
                break;
            }
        }
        let (_, tx_type, eob, bits) = best.expect("at least one transform type");
        self.an_bits += bits;
        if plane == 0 {
            self.store_tx_type(setup.x4, setup.y4, setup.w4, setup.h4, if eob > 0 { tx_type } else { DCT_DCT });
        }
        let mut sc = StoredCoefs { tx_type, eob, coefs: Vec::new(), hash };
        if eob > 0 {
            for pos in 0..cw * ch {
                if best_quant[pos] != 0 {
                    if self.keep_coefs {
                        sc.coefs.push((pos as u16, best_quant[pos]));
                    }
                    self.cb.quant[pos] = best_quant[pos];
                }
            }
            self.cb.tx_type = tx_type;
            self.reconstruct(b, plane, x, y, tx_sz);
        }
        // Exact pixel-domain error of the chosen candidate.
        {
            let src = &self.enc_src.as_ref().expect("encoder source").planes[plane];
            let cur = &self.f.planes[plane];
            let mut sse = 0u64;
            for i in 0..th {
                let s = &src.data[(y + i) * src.stride + x..][..tw];
                let c = &cur.data[(y + i) * cur.stride + x..][..tw];
                for (&sv, &cv) in s.iter().zip(c) {
                    let d = sv as i64 - cv as i64;
                    sse += (d * d) as u64;
                }
            }
            self.an_dist += sse as f64;
        }
        self.an_scratch = [residual, coefs, best_quant];
        self.an_cb = Some(cb);
        sc
    }
}

// -------------------------------------------------------------------------------------------------
// Frame level
// -------------------------------------------------------------------------------------------------

use super::bits::BitWriter;
use super::cdf_tables::Cdfs;
use super::entropy::SymbolEncoder;
use super::frame::Frame;
use super::ibc_search;
use super::obu::{self, ColorConfig, FrameHeader, OperatingPoint, SequenceHeader};
use super::obu_write;
use rayon::prelude::*;
use rc_core::error::Result;

#[derive(Clone, Debug)]
pub struct EncodeParams {
    pub base_q_idx: u8,
    pub fixed_bsize: u8,
    pub quant_round: i64,
    pub lambda_scale: f64,
    /// Quantize for how the picture looks (matrices, finer DC and chroma) rather than for squared error. Off for
    /// planes that are not looked at, such as alpha.
    pub perceptual: bool,
    /// Search effort 0..=9 (default 7): 8 and 9 examine every partition, lower values prune the search.
    pub effort: u8,
    /// A single still picture (reduced headers) rather than a frame of a sequence.
    pub still: bool,
    /// Try intra block copy for pictures with repeated content (and keep it only if it wins).
    pub intrabc: bool,
    /// This pass codes the frame with intra block copy allowed (set by the trial, not by callers).
    pub ibc_frame: bool,
    /// Try palette mode for pictures with flat or few-colour areas (and keep it only if it wins).
    pub palette: bool,
    /// This pass codes the frame with palette mode allowed (set by the trial, not by callers).
    pub palette_frame: bool,
    /// Code an inter frame predicted from this picture (the previous output) instead of a key frame.
    pub reference: Option<std::sync::Arc<Frame>>,
}

impl Default for EncodeParams {
    fn default() -> Self {
        EncodeParams {
            base_q_idx: 100,
            fixed_bsize: BLOCK_16X16,
            quant_round: 120,
            lambda_scale: 0.108,
            perceptual: true,
            effort: 7,
            still: true,
            intrabc: true,
            ibc_frame: false,
            palette: true,
            palette_frame: false,
            reference: None,
        }
    }
}

/// An encoded still picture.
pub struct Encoded {
    /// Sequence header OBU followed by the frame OBU (no temporal delimiter).
    pub data: Vec<u8>,
    /// The picture the decoder will produce (after the loop filters). Left unbuilt for a still picture, which nothing
    /// predicts from; `recon()` builds it on demand.
    pub recon: Option<Frame>,
    pending: Option<Box<FrameState>>,
    pub seq: SequenceHeader,
    pub hdr: FrameHeader,
}

impl Encoded {
    /// The reconstruction, built now if it has not been yet.
    pub fn recon(&mut self) -> Result<&Frame> {
        if self.recon.is_none() {
            let fs = self.pending.take().expect("an encoded picture holds its reconstruction or the state to build it");
            self.recon = Some(super::decoder::finish_frame(*fs)?);
        }
        Ok(self.recon.as_ref().expect("built above"))
    }
}

fn level_for(width: usize, height: usize) -> u8 {
    const LIMITS: [(usize, u8); 7] =
        [(147_456, 0), (278_784, 1), (665_856, 4), (1_065_024, 5), (2_359_296, 8), (8_912_896, 12), (35_651_584, 16)];
    let area = width * height;
    LIMITS.iter().find(|(max, _)| area <= *max).map_or(31, |&(_, level)| level)
}

pub fn make_sequence_header(color: &ColorConfig, width: usize, height: usize, still: bool) -> SequenceHeader {
    let bits = |n: usize| (usize::BITS - (n.max(2) - 1).leading_zeros()).max(1);
    // Profile 2 carries 4:2:2 and every 12-bit picture; profile 1 is 4:4:4 up to 10 bits; profile 0 the rest.
    let profile = if color.bit_depth == 12 || (color.sub_x == 1 && color.sub_y == 0 && !color.mono_chrome) {
        2
    } else if color.sub_x == 0 && color.sub_y == 0 && !color.mono_chrome {
        1
    } else {
        0
    };
    SequenceHeader {
        profile,
        still_picture: still,
        reduced_still_picture_header: still,
        operating_points: vec![OperatingPoint {
            idc: 0,
            level: level_for(width, height),
            tier: false,
            decoder_model_present: false,
        }],
        frame_width_bits: bits(width),
        frame_height_bits: bits(height),
        max_frame_width: width as u32,
        max_frame_height: height as u32,
        use_128x128_superblock: false,
        enable_filter_intra: false,
        enable_intra_edge_filter: true,
        seq_force_screen_content_tools: obu::SELECT_SCREEN_CONTENT_TOOLS,
        seq_force_integer_mv: obu::SELECT_INTEGER_MV,
        enable_superres: false,
        enable_cdef: true,
        enable_restoration: true,
        color: color.clone(),
        film_grain_params_present: false,
        ..Default::default()
    }
}

/// Encode one picture (planes already at the sequence's bit depth and subsampling). For pictures with repeated
/// content (screenshots, text, UI) a second pass allows intra block copy, and the cheaper of the two in
/// rate-distortion terms is kept: block copy frames cannot use the deblocking, CDEF and restoration filters.
pub fn encode_picture(src: &Frame, color: &ColorConfig, p: &EncodeParams) -> Result<Encoded> {
    let stats = std::env::var_os("AV1_STATS").is_some();
    if p.base_q_idx == 0 {
        return Err(rc_core::error::Error::unsupported("lossless AV1 encoding"));
    }
    if p.palette_frame || p.ibc_frame {
        // A pass the caller forces (the trials below, or a test): no comparison.
        return encode_frame(src, color, p);
    }
    let plain_params = EncodeParams { ibc_frame: false, palette_frame: false, ..p.clone() };
    let mut best = encode_frame(src, color, &plain_params)?;
    let trials_allowed = !p.ibc_frame && !p.palette_frame;
    if !trials_allowed {
        return Ok(best);
    }
    // Same quantizer on every side, so compare error plus lambda times bits.
    let q = ac_q_for(p.base_q_idx, color.bit_depth) / 8.0;
    // The weight of a bit the search itself uses (see `FAST_LAMBDA`).
    let lambda = p.lambda_scale * q * q * if p.effort <= FAST_SEARCH_MAX_EFFORT { FAST_LAMBDA } else { 1.0 };
    let cost = |e: &mut Encoded| -> Result<f64> {
        let len = e.data.len();
        let recon = e.recon()?;
        let sse: f64 = (0..src.planes.len()).map(|pl| plane_sse(recon, src, pl)).sum();
        Ok(sse + lambda * 8.0 * len as f64)
    };
    if p.palette && std::env::var_os("AV1_NO_PALETTE").is_none() && palette_like(src) {
        match encode_frame(src, color, &EncodeParams { palette_frame: true, ..plain_params.clone() }) {
            Ok(mut pal) => {
                let (j_best, j_pal) = (cost(&mut best)?, cost(&mut pal)?);
                if stats {
                    eprintln!(
                        "palette trial: plain {} bytes (J {j_best:.0}), palette {} bytes (J {j_pal:.0})",
                        best.data.len(),
                        pal.data.len(),
                    );
                }
                if j_pal < j_best {
                    best = pal;
                }
            }
            Err(e) => {
                if stats {
                    eprintln!("palette trial failed: {e}");
                }
            }
        }
    } else if stats {
        eprintln!("palette: picture has too few palette-like blocks");
    }
    if !p.intrabc || p.reference.is_some() || src.width < 128 || src.height < 64 {
        // (Block copy is for key frames only.)
        return Ok(best);
    }
    let (w, h) = (src.width, src.height);
    let probe = ibc_search::IbcIndex::build(&src.planes[0], w, h);
    if !probe.as_ref().is_some_and(ibc_search::looks_repetitive) {
        if stats {
            eprintln!("intra block copy: picture not repetitive enough");
        }
        return Ok(best);
    }
    drop(probe);
    // Block copy frames cannot use the deblocking, CDEF and restoration filters; they allow palette mode too.
    let mut copy = match encode_frame(src, color, &EncodeParams { ibc_frame: true, ..plain_params.clone() }) {
        Ok(c) => c,
        Err(e) => {
            if stats {
                eprintln!("intra block copy trial failed: {e}");
            }
            return Ok(best);
        }
    };
    let (j_best, j_copy) = (cost(&mut best)?, cost(&mut copy)?);
    if stats {
        eprintln!(
            "intra block copy trial: best so far {} bytes (J {j_best:.0}), copy {} bytes (J {j_copy:.0})",
            best.data.len(),
            copy.data.len(),
        );
    }
    Ok(if j_copy < j_best { copy } else { best })
}

/// Does the picture have enough small flat-colour blocks (text, UI, line art) to be worth a palette trial? Counts 8x8
/// luma blocks with two to eight distinct values that are far apart: a smooth gradient also has few values per block,
/// but they are neighbours, and trying palette mode on a photograph costs a whole second encode for nothing.
fn palette_like(src: &Frame) -> bool {
    let pl = &src.planes[0];
    let (w, h) = (src.width, src.height);
    if w < 16 || h < 16 {
        return false;
    }
    let (mut blocks, mut hits) = (0u32, 0u32);
    for by in (0..h - 7).step_by(8) {
        for bx in (0..w - 7).step_by(8) {
            let mut seen = [0u16; 9];
            let (mut lo, mut hi) = (u16::MAX, 0u16);
            let mut n = 0;
            'blk: for y in 0..8 {
                for x in 0..8 {
                    let v = pl.at(bx + x, by + y);
                    (lo, hi) = (lo.min(v), hi.max(v));
                    if !seen[..n].contains(&v) {
                        if n == 9 {
                            break 'blk;
                        }
                        seen[n] = v;
                        n += 1;
                    }
                }
            }
            blocks += 1;
            hits += ((2..=8).contains(&n) && hi - lo >= 48 << (src.bit_depth - 8)) as u32;
        }
    }
    blocks > 0 && hits * 50 >= blocks
}

fn encode_frame(src: &Frame, color: &ColorConfig, p: &EncodeParams) -> Result<Encoded> {
    let (w, h) = (src.width, src.height);
    let seq = make_sequence_header(color, w, h, p.still);
    let mut hdr = FrameHeader {
        frame_type: obu::KEY_FRAME,
        show_frame: true,
        frame_width: w,
        frame_height: h,
        upscaled_width: w,
        render_width: w,
        render_height: h,
        superres_denom: 8,
        mi_cols: 2 * w.div_ceil(8),
        mi_rows: 2 * h.div_ceil(8),
        ..Default::default()
    };
    let (cols_log2, rows_log2) = tile_layout(w, h, p.effort <= FAST_SEARCH_MAX_EFFORT);
    hdr.tile_info = obu_write::uniform_tile_info(&seq, hdr.mi_cols, hdr.mi_rows, cols_log2, rows_log2);
    hdr.quant.base_q_idx = p.base_q_idx;
    if p.perceptual && p.base_q_idx > 0 {
        // Finer DC and chroma, paid for by quantization matrices that spend less on fine detail. The matrices are
        // flatter at higher quality. Chosen by size at equal SSIMULACRA 2 on photographs.
        hdr.quant.delta_q_y_dc = -8;
        (hdr.quant.delta_q_u_dc, hdr.quant.delta_q_u_ac) = (-8, -8);
        (hdr.quant.delta_q_v_dc, hdr.quant.delta_q_v_ac) = (-8, -8);
        let level = (7 - (i32::from(p.base_q_idx) - 110) * 24 / 256 - 5).clamp(0, 14) as u8;
        hdr.quant.using_qmatrix = true;
        (hdr.quant.qm_y, hdr.quant.qm_u, hdr.quant.qm_v) = (level, level, level);
        hdr.seg_qm_level = [[level; 8]; 3];
    }
    hdr.coded_lossless = p.base_q_idx == 0;
    hdr.all_lossless = hdr.coded_lossless;
    hdr.lossless_array = [p.base_q_idx == 0; 8];
    hdr.loop_filter.ref_deltas = [1, 0, 0, 0, -1, 0, -1, -1];
    hdr.cdef.damping = 3;
    hdr.tx_mode_select = true;
    if p.ibc_frame || p.palette_frame {
        // Palette mode is a screen content tool; so is block copy, which also needs integer vectors.
        hdr.allow_screen_content_tools = true;
        hdr.force_integer_mv = p.reference.is_none();
        hdr.allow_intrabc = p.ibc_frame;
    }

    if p.reference.is_some() {
        hdr.frame_type = obu::INTER_FRAME;
        hdr.refresh_frame_flags = 1;
        hdr.ref_frame_idx = [0; 7];
        hdr.interpolation_filter = EIGHTTAP;
        hdr.primary_ref_frame = obu::PRIMARY_REF_NONE;
        hdr.gm_params = [obu::DEFAULT_GM_PARAMS; 8];
        hdr.loop_filter.delta_enabled = false;
    }
    let mut fs = FrameState::new(&seq, &hdr)?;
    if let Some(rf) = &p.reference {
        let mut set = super::refs::RefSet::default();
        for i in 1..8 {
            set.views[i] = Some(super::refs::RefView {
                frame: rf.clone(),
                upscaled_width: w,
                frame_width: w,
                frame_height: h,
                mi_cols: hdr.mi_cols,
                mi_rows: hdr.mi_rows,
                order_hint: 0,
                frame_type: obu::KEY_FRAME,
                saved_order_hints: [0; 8],
                mf_ref_frames: None,
                mf_mvs: None,
            });
        }
        fs.refs = Some(std::sync::Arc::new(set));
    }
    let planes = pad_source(&fs, src);
    let ibc = if p.ibc_frame {
        ibc_search::IbcIndex::build(&planes[0], planes[0].width, planes[0].height).map(std::sync::Arc::new)
    } else {
        None
    };
    let orient = (p.effort <= FAST_SEARCH_MAX_EFFORT && p.reference.is_none() && !p.ibc_frame)
        .then(|| std::sync::Arc::new(super::rdo::Orient::build(&planes[0])));
    let ti = hdr.tile_info.clone();
    let tiles: Vec<((usize, usize), (usize, usize))> = (0..ti.rows)
        .flat_map(|r| {
            let ti = &ti;
            (0..ti.cols).map(move |c| {
                ((ti.mi_row_starts[r], ti.mi_row_starts[r + 1]), (ti.mi_col_starts[c], ti.mi_col_starts[c + 1]))
            })
        })
        .collect();
    let q = ac_q_for(p.base_q_idx, color.bit_depth) / 8.0;
    let fast = p.effort <= FAST_SEARCH_MAX_EFFORT && p.reference.is_none() && !p.ibc_frame;
    let lambda = p.lambda_scale * q * q * if fast { FAST_LAMBDA } else { 1.0 };
    let hdr_disable_cdf_update = hdr.disable_cdf_update;
    // Code one tile: searching and writing in one go, or (given its logs) only writing what was decided before.
    let encode_tile = |fs: &mut FrameState,
                       rows: (usize, usize),
                       cols: (usize, usize),
                       replay: Option<&TileLogs>|
     -> Result<(Vec<u8>, TileLogs)> {
        let cdf = Cdfs::new(p.base_q_idx as u32);
        let enc = SymbolEncoder::new(!hdr_disable_cdf_update);
        let mut tc = TileCoder::new(fs, cdf, enc, rows, cols);
        if let Some(logs) = replay {
            tc.replay = true;
            tc.part_queue = logs.part.iter().copied().collect();
            tc.blk_queue = logs.blk.iter().cloned().collect();
            tc.coef_queue = logs.coef.iter().cloned().collect();
        } else {
            tc.enc_src = Some(EncSrc {
                planes: planes.clone(),
                lambda,
                fixed_bsize: p.fixed_bsize,
                quant_round: p.quant_round,
                zero_round: if fast { p.quant_round * 9 / 10 } else { p.quant_round },
                effort: p.effort,
                ibc: ibc.clone(),
                fast,
                orient: orient.clone(),
            });
        }
        tc.decode_tile()?;
        if replay.is_none() && std::env::var_os("AV1_STATS").is_some() {
            print_stats(&tc);
        }
        let logs = TileLogs {
            part: std::mem::take(&mut tc.part_log),
            blk: std::mem::take(&mut tc.blk_log),
            coef: std::mem::take(&mut tc.coef_log),
        };
        Ok((tc.c.finish(), logs))
    };
    // Run every tile (in parallel when there are several; they are independent) and merge their pictures.
    let run_tiles = |fs: &mut FrameState, logs: Option<&[TileLogs]>| -> Result<(Vec<Vec<u8>>, Vec<TileLogs>)> {
        if tiles.len() == 1 {
            let (d, l) = encode_tile(fs, tiles[0].0, tiles[0].1, logs.map(|l| &l[0]))?;
            return Ok((vec![d], vec![l]));
        }
        let results: Vec<Result<(TileOut, FrameState)>> = tiles
            .par_iter()
            .enumerate()
            .map(|(i, &(rows, cols))| {
                let mut local = fs.clone();
                let out = encode_tile(&mut local, rows, cols, logs.map(|l| &l[i]))?;
                Ok((out, local))
            })
            .collect();
        let (mut data, mut all_logs) = (Vec::new(), Vec::new());
        for (res, &(rows, cols)) in results.into_iter().zip(&tiles) {
            let ((d, l), local) = res?;
            merge_tile(fs, &local, rows, cols);
            data.push(d);
            all_logs.push(l);
        }
        Ok((data, all_logs))
    };
    let (mut tile_data, tile_logs) = run_tiles(&mut fs, None)?;
    let filtered = if p.ibc_frame { None } else { choose_filters(&mut fs, src, p.base_q_idx, p.effort) };
    let mut hdr = fs.hdr.clone();

    // Loop restoration needs the final pictures, but its parameters are coded inside the tile data: choose them,
    // then write the tiles again from the decisions already made.
    if let Some((deblocked, cdef_out)) = filtered
        && !hdr.coded_lossless
    {
        {
            let choice = super::lr_search::search_frame(&cdef_out, &deblocked, src, lambda, p.effort);
            if choice.uses_lr() {
                hdr.lr.uses_lr = true;
                for (i, pc) in choice.planes.iter().enumerate() {
                    hdr.lr.kind[i] = pc.kind;
                    hdr.lr.unit_size[i] = pc.unit_size;
                }
                hdr.lr.unit_size[0] = choice.planes[0].unit_size;
                if choice.planes.len() > 1 {
                    hdr.lr.unit_size[1] = choice.planes[1].unit_size;
                    hdr.lr.unit_size[2] = choice.planes[1].unit_size;
                }
                let mut fs2 = FrameState::new(&seq, &hdr)?;
                fs2.refs = fs.refs.clone();
                for (i, pc) in choice.planes.iter().enumerate() {
                    if pc.kind == obu::RESTORE_NONE {
                        continue;
                    }
                    let params = pc.units.iter().map(super::tile::LrUnitParams::from_unit).collect();
                    fs2.lr_units[i] = (pc.units_per_row, pc.units_per_col, params);
                }
                let (data2, _) = run_tiles(&mut fs2, Some(&tile_logs))?;
                tile_data = data2;
                fs = fs2;
            }
        }
    }
    let mut hw = BitWriter::new();
    obu_write::frame_header_bits(&seq, &hdr, &mut hw);
    let mut payload = hw.finish();
    if tile_data.len() > 1 {
        // tile_start_and_end_present_flag = 0, then byte alignment.
        payload.push(0);
    }
    let last = tile_data.len() - 1;
    for (i, t) in tile_data.iter().enumerate() {
        if i != last {
            payload.extend_from_slice(&((t.len() - 1) as u32).to_le_bytes());
        }
        payload.extend_from_slice(t);
    }
    let mut data = obu_write::write_obu(obu::OBU_SEQUENCE_HEADER, &obu_write::sequence_header_payload(&seq));
    data.extend(obu_write::write_obu(obu::OBU_FRAME, &payload));
    if p.still {
        return Ok(Encoded { data, recon: None, pending: Some(Box::new(fs)), seq, hdr });
    }
    let recon = Some(super::decoder::finish_frame(fs)?);
    Ok(Encoded { data, recon, pending: None, seq, hdr })
}

type TileOut = (Vec<u8>, TileLogs);

/// What a tile coder decided, in the order the writer consumes it.
struct TileLogs {
    part: Vec<u8>,
    blk: Vec<Blk>,
    coef: Vec<StoredCoefs>,
}

fn print_stats<C: Coder>(tc: &TileCoder<'_, C>) {
    let mut sizes = [0usize; 22];
    let mut skips = 0;
    let mut modes = [0usize; 14];
    let mut txs = [0usize; 19];
    let mut uvm = [0usize; 14];
    for b in &tc.blk_log {
        sizes[b.bsize as usize] += 1;
        skips += b.skip as usize;
        modes[b.y_mode as usize] += 1;
        if b.has_chroma {
            uvm[b.uv_mode as usize] += 1;
        }
        txs[b.tx_size as usize] += 1;
    }
    eprintln!(
        "blocks {} skip {skips}\nsizes {sizes:?}\nymodes {modes:?}\nuvmodes {uvm:?}\ntx {txs:?}",
        tc.blk_log.len()
    );
    let (mut nz, mut tot) = (0usize, 0usize);
    for c in &tc.coef_log {
        nz += c.coefs.len();
        tot += 1;
    }
    eprintln!("tx blocks {tot}, nonzero coefs {nz}");
}

/// Sum of squared differences over the visible area of one plane.
fn plane_sse(a: &Frame, b: &Frame, plane: usize) -> f64 {
    let (pa, pb) = (&a.planes[plane], &b.planes[plane]);
    let (sx, sy) = if plane == 0 { (0, 0) } else { (a.sub_x as usize, a.sub_y as usize) };
    let (w, h) = ((b.width + sx) >> sx, (b.height + sy) >> sy);
    let mut sse = 0f64;
    for y in 0..h {
        let (ra, rb) = (pa.row(y), pb.row(y));
        let mut acc = 0u64;
        for x in 0..w {
            let d = ra[x] as i64 - rb[x] as i64;
            acc += (d * d) as u64;
        }
        sse += acc as f64;
    }
    sse
}

/// Local structural dissimilarity of one plane against the source: the sum over 8x8 windows (every 4 samples) of
/// 1 - SSIM, in units of windows. Unlike squared error it charges for detail a filter blurs away.
fn plane_dissim(a: &Frame, b: &Frame, plane: usize) -> f64 {
    let (pa, pb) = (&a.planes[plane], &b.planes[plane]);
    let (sx, sy) = if plane == 0 { (0, 0) } else { (a.sub_x as usize, a.sub_y as usize) };
    let (w, h) = ((b.width + sx) >> sx, (b.height + sy) >> sy);
    let k = f64::from(1u32 << (a.bit_depth - 8));
    let (c1, c2) = ((0.01 * 255.0 * k).powi(2), (0.03 * 255.0 * k).powi(2));
    let (cw, ch) = (w / 4, h / 4);
    if cw < 2 || ch < 2 {
        return plane_sse(a, b, plane);
    }
    // Sums of x, y, x^2, y^2, xy over each 4x4 cell.
    let mut cells = vec![[0f64; 5]; cw * ch];
    for cy in 0..ch {
        for i in 0..4 {
            let (ra, rb) = (pa.row(cy * 4 + i), pb.row(cy * 4 + i));
            for cx in 0..cw {
                let c = &mut cells[cy * cw + cx];
                for j in 0..4 {
                    let (x, y) = (f64::from(ra[cx * 4 + j]), f64::from(rb[cx * 4 + j]));
                    c[0] += x;
                    c[1] += y;
                    c[2] += x * x;
                    c[3] += y * y;
                    c[4] += x * y;
                }
            }
        }
    }
    let mut total = 0f64;
    for cy in 0..ch - 1 {
        for cx in 0..cw - 1 {
            let mut t = [0f64; 5];
            for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let c = &cells[(cy + dy) * cw + cx + dx];
                for (ti, ci) in t.iter_mut().zip(c) {
                    *ti += ci;
                }
            }
            let n = 64.0;
            let (mx, my) = (t[0] / n, t[1] / n);
            let (vx, vy, cv) = (t[2] / n - mx * mx, t[3] / n - my * my, t[4] / n - mx * my);
            let ssim = (2.0 * mx * my + c1) * (2.0 * cv + c2) / ((mx * mx + my * my + c1) * (vx + vy + c2));
            total += 1.0 - ssim;
        }
    }
    total
}

/// Pick the deblocking levels and the CDEF strengths that minimise the error against the source, and store them
/// in the frame header. The entropy-coded data does not depend on them.
fn choose_filters(fs: &mut FrameState, src: &Frame, base_q_idx: u8, effort: u8) -> Option<(Frame, Frame)> {
    use super::cdef::{CdefParams, cdef_directions, cdef_dissim_change, cdef_frame};
    use super::deblock::deblock_planes;
    use super::decoder::{build_deblock, coded_frame};
    if fs.hdr.coded_lossless || std::env::var_os("AV1_NOFILT").is_some() {
        return None;
    }
    let np = fs.num_planes;
    let mut cur0 = coded_frame(fs);
    cur0.width = fs.hdr.frame_width;
    cur0.height = fs.hdr.frame_height;
    let (params0, mi) = build_deblock(fs);
    // The planes in `planes` deblocked at `levels`; the others are left as coded.
    let deblocked_with = |levels: [u8; 4], planes: u8| -> Frame {
        // Only the planes being filtered are copied; the others are never read.
        let mut f = Frame {
            planes: cur0
                .planes
                .iter()
                .enumerate()
                .map(|(i, pl)| if planes >> i & 1 == 1 { pl.clone() } else { Plane::new(0, 0) })
                .collect(),
            bit_depth: cur0.bit_depth,
            sub_x: cur0.sub_x,
            sub_y: cur0.sub_y,
            width: cur0.width,
            height: cur0.height,
        };
        let mut p = params0.clone();
        p.filter_level = levels;
        deblock_planes(&mut f, &p, &mi, planes);
        f
    };
    let level_step = if effort <= FAST_SEARCH_MAX_EFFORT { 16 } else { 8 };
    let luma_level = search_level(level_step, |l| plane_dissim(&deblocked_with([l, l, 0, 0], 1), src, 0));
    let mut levels = [luma_level, luma_level, 0, 0];
    if luma_level > 0 && np > 1 {
        for pl in 1..3 {
            levels[1 + pl] = search_level(level_step, |l| {
                let mut lv = [luma_level, luma_level, 0, 0];
                lv[1 + pl] = l;
                plane_dissim(&deblocked_with(lv, 1 << pl), src, pl)
            });
        }
    }
    fs.hdr.loop_filter.level = levels;
    let deblocked = deblocked_with(levels, 7);

    // CDEF: one strength set for the whole frame.
    let damping = (3 + (base_q_idx >> 6)).min(6);
    let skip: Vec<bool> = fs.skip.iter().map(|&s| s != 0).collect();
    let dirs = cdef_directions(&deblocked, &fs.cdef_idx, fs.cdef_stride, &skip, fs.mi_cols, fs.mi_rows);
    // Below the top effort levels the candidates are compared on a fixed subset (a sixteenth, at most) of the 8x8 blocks
    // of a picture with enough of them, and over fewer primary strengths: the choice rarely changes.
    let cdef_sample =
        if effort <= FAST_SEARCH_MAX_EFFORT { ((fs.mi_rows / 2) * (fs.mi_cols / 2) / 600).clamp(1, 16) } else { 1 };
    let cdef_cost = |y: (u8, u8), uv: (u8, u8), plane: usize| -> f64 {
        let p = CdefParams { damping, bits: 0, y_pri: [y.0; 8], y_sec: [y.1; 8], uv_pri: [uv.0; 8], uv_sec: [uv.1; 8] };
        let (cols, rows, stride) = (fs.mi_cols, fs.mi_rows, fs.cdef_stride);
        let (sx, sy) = if plane == 0 { (0, 0) } else { (src.sub_x as usize, src.sub_y as usize) };
        let visible = ((src.width + sx) >> sx, (src.height + sy) >> sy);
        cdef_dissim_change(
            &deblocked,
            &src.planes[plane],
            visible,
            &p,
            &fs.cdef_idx,
            stride,
            &skip,
            cols,
            rows,
            plane,
            &dirs,
            cdef_sample,
        )
    };
    let pris: &[u8] =
        if effort <= FAST_SEARCH_MAX_EFFORT { &[0u8, 1, 3, 6, 11, 15] } else { &[0u8, 1, 2, 3, 4, 6, 8, 11, 15] };
    let secs = [0u8, 1, 2, 4];
    // Primary strength first (no secondary), then the secondary strength on top of the best primary.
    let climb = |cost: &(dyn Fn((u8, u8)) -> f64 + Sync)| -> (u8, u8) {
        let prim: Vec<f64> = pris.par_iter().map(|&pr| cost((pr, 0))).collect();
        let (pi, _) = prim.iter().enumerate().fold((0, f64::MAX), |b, (i, &c)| if c < b.1 { (i, c) } else { b });
        let pri = pris[pi];
        let sec: Vec<f64> = secs[1..].par_iter().map(|&sc| cost((pri, sc))).collect();
        let mut best = ((pri, 0u8), prim[pi]);
        for (&sc, &c) in secs[1..].iter().zip(&sec) {
            if c < best.1 {
                best = ((pri, sc), c);
            }
        }
        best.0
    };
    let ybest = climb(&|y| cdef_cost(y, (0, 0), 0));
    let mut uvbest = (0u8, 0u8);
    if np > 1 {
        uvbest = climb(&|uv| cdef_cost(ybest, uv, 1) + cdef_cost(ybest, uv, 2));
    }
    let (yb, uvb) = ((0.0, ybest), (0.0, uvbest));
    fs.hdr.cdef.damping = damping;
    fs.hdr.cdef.bits = 0;
    fs.hdr.cdef.y_pri[0] = yb.1.0;
    fs.hdr.cdef.y_sec[0] = yb.1.1;
    fs.hdr.cdef.uv_pri[0] = uvb.1.0;
    fs.hdr.cdef.uv_sec[0] = uvb.1.1;
    // The picture the restoration filters will see.
    let p = CdefParams {
        damping,
        bits: 0,
        y_pri: [ybest.0; 8],
        y_sec: [ybest.1; 8],
        uv_pri: [uvbest.0; 8],
        uv_sec: [uvbest.1; 8],
    };
    let mut out = deblocked.clone();
    cdef_frame(&deblocked, &mut out, &p, &fs.cdef_idx, fs.cdef_stride, &skip, fs.mi_cols, fs.mi_rows);
    Some((deblocked, out))
}

/// Deblocking level minimising `cost`: a coarse parallel scan in steps of `coarse_step`, then halving steps around
/// the best.
fn search_level(coarse_step: usize, cost: impl Fn(u8) -> f64 + Sync) -> u8 {
    let coarse: Vec<u8> = (0..=56).step_by(coarse_step).collect();
    let costs: Vec<f64> = coarse.par_iter().map(|&l| cost(l)).collect();
    let (mut level, mut best) = (0u8, f64::MAX);
    for (&l, &c) in coarse.iter().zip(&costs) {
        if c < best {
            (level, best) = (l, c);
        }
    }
    let mut step = coarse_step as i32 / 2;
    while step >= 1 {
        let cands: Vec<u8> =
            [-step, step].iter().map(|d| (level as i32 + d).clamp(0, 63) as u8).filter(|&c| c != level).collect();
        let cs: Vec<f64> = cands.par_iter().map(|&l| cost(l)).collect();
        for (&l, &c) in cands.iter().zip(&cs) {
            if c < best {
                (level, best) = (l, c);
            }
        }
        step /= 2;
    }
    level
}

/// Tile columns / rows (as log2) for an image: about one tile per 400k pixels so that large pictures encode in
/// parallel, never narrower than 256 pixels. At the faster efforts a picture of 140k pixels or more gets at least two
/// tiles, since tiles are what lets a picture use more than one core. Depends only on the picture size and effort,
/// so output is machine independent.
fn tile_layout(w: usize, h: usize, fast: bool) -> (u32, u32) {
    let mut n = (w * h / 400_000).clamp(1, 16);
    if fast {
        n = n.max((w * h / 70_000).clamp(1, 2));
    }
    let total = n.ilog2();
    let mut cols = 0;
    while cols < total.div_ceil(2) && (w >> (cols + 1)) >= 256 {
        cols += 1;
    }
    let mut rows = 0;
    while cols + rows < total && (h >> (rows + 1)) >= 256 {
        rows += 1;
    }
    (cols, rows)
}

/// Copy the part of `src` that the tile `rows` x `cols` (in 4x4 units) produced into `dst`.
fn merge_tile(dst: &mut FrameState, src: &FrameState, rows: (usize, usize), cols: (usize, usize)) {
    let last_row = rows.1 == dst.mi_rows;
    let last_col = cols.1 == dst.mi_cols;
    for p in 0..dst.num_planes {
        let (sx, sy) = if p == 0 { (0, 0) } else { (dst.sub_x, dst.sub_y) };
        let (x0, y0) = ((cols.0 * 4) >> sx, (rows.0 * 4) >> sy);
        let stride = dst.planes[p].stride;
        let x1 = if last_col { stride } else { (cols.1 * 4) >> sx };
        let y1 = if last_row { dst.planes[p].data.len() / stride } else { (rows.1 * 4) >> sy };
        for y in y0..y1 {
            dst.planes[p].data[y * stride + x0..y * stride + x1]
                .copy_from_slice(&src.planes[p].data[y * stride + x0..y * stride + x1]);
        }
        let ls = dst.lf_stride[p];
        let (lx0, lx1) = (cols.0 >> sx, ((cols.1 + sx) >> sx).min(ls));
        let lrows = dst.lf_tx[p].len() / ls;
        for y in (rows.0 >> sy)..((rows.1 + sy) >> sy).min(lrows) {
            dst.lf_tx[p][y * ls + lx0..y * ls + lx1].copy_from_slice(&src.lf_tx[p][y * ls + lx0..y * ls + lx1]);
        }
    }
    let w = dst.mi_cols;
    fn copy<T: Copy>(d: &mut [T], s: &[T], w: usize, rows: (usize, usize), cols: (usize, usize)) {
        for r in rows.0..rows.1 {
            d[r * w + cols.0..r * w + cols.1].copy_from_slice(&s[r * w + cols.0..r * w + cols.1]);
        }
    }
    copy(&mut dst.mi_size, &src.mi_size, w, rows, cols);
    copy(&mut dst.skip, &src.skip, w, rows, cols);
    copy(&mut dst.y_mode, &src.y_mode, w, rows, cols);
    copy(&mut dst.uv_mode, &src.uv_mode, w, rows, cols);
    copy(&mut dst.seg_id, &src.seg_id, w, rows, cols);
    copy(&mut dst.tx_size, &src.tx_size, w, rows, cols);
    copy(&mut dst.is_inter, &src.is_inter, w, rows, cols);
    copy(&mut dst.pal_size[0], &src.pal_size[0], w, rows, cols);
    copy(&mut dst.pal_size[1], &src.pal_size[1], w, rows, cols);
    copy(&mut dst.delta_lf, &src.delta_lf, w, rows, cols);
    let cs = dst.cdef_stride;
    for r in (rows.0 / 16)..rows.1.div_ceil(16) {
        for c in (cols.0 / 16)..cols.1.div_ceil(16) {
            dst.cdef_idx[r * cs + c] = src.cdef_idx[r * cs + c];
        }
    }
}

fn ac_q_for(qidx: u8, bit_depth: u8) -> f64 {
    use super::coef_tables::{AC_Q, AC_Q_10, AC_Q_12};
    let t = match bit_depth {
        8 => &AC_Q,
        10 => &AC_Q_10,
        _ => &AC_Q_12,
    };
    t[qidx as usize] as f64
}

/// Whether the debug self-check (`AV1_CHECK`) is on; read once, since it is queried per block.
fn self_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("AV1_CHECK").is_some())
}
