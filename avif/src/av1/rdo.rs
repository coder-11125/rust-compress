//! Rate-distortion search for the intra encoder: partition tree, intra modes, transform size and type.
//!
//! Costs are `J = distortion (sum of squared errors) + lambda * bits`. Rates come from the live adaptive CDFs
//! (static estimates of the symbols about to be coded), distortion from actually reconstructing the candidate.

use super::cdf_tables::Cdfs;
use super::consts::*;
use super::entropy::{Coder, prob_cost};
use super::tile::{Blk, CoefBlock, StoredCoefs, TileCoder};

/// Result of searching a partition node: its cost and the decisions in decoder traversal order.
#[derive(Clone, Default)]
pub(crate) struct Node {
    pub j: f64,
    pub parts: Vec<u8>,
    pub blks: Vec<Blk>,
}

fn cdf_cost(cdf: &[u16], v: usize) -> u64 {
    let lo = if v > 0 { cdf[v - 1] as u32 } else { 0 };
    prob_cost(cdf[v] as u32 - lo) as u64
}

/// Integral images of the source's luma gradient products: the dominant edge direction of any block, from which
/// the cheap search picks the directional modes worth predicting.
pub struct Orient {
    stride: usize,
    ixx: Vec<u64>,
    iyy: Vec<u64>,
    ixy: Vec<i64>,
}

impl Orient {
    pub fn build(pl: &super::frame::Plane) -> Orient {
        let (w, h) = (pl.width, pl.height);
        let stride = w + 1;
        let mut o = Orient {
            stride,
            ixx: vec![0; stride * (h + 1)],
            iyy: vec![0; stride * (h + 1)],
            ixy: vec![0; stride * (h + 1)],
        };
        let at = |x: usize, y: usize| i64::from(pl.data[y * pl.stride + x]);
        for y in 0..h {
            let (mut rxx, mut ryy, mut rxy) = (0u64, 0u64, 0i64);
            for x in 0..w {
                let gx = at((x + 1).min(w - 1), y) - at(x.saturating_sub(1), y);
                let gy = at(x, (y + 1).min(h - 1)) - at(x, y.saturating_sub(1));
                rxx += (gx * gx) as u64;
                ryy += (gy * gy) as u64;
                rxy += gx * gy;
                let (i, up) = ((y + 1) * stride + x + 1, y * stride + x + 1);
                o.ixx[i] = o.ixx[up] + rxx;
                o.iyy[i] = o.iyy[up] + ryy;
                o.ixy[i] = o.ixy[up] + rxy;
            }
        }
        o
    }

    /// The two directional modes whose prediction direction is closest to the block's edge direction.
    pub fn modes(&self, x: usize, y: usize, w: usize, h: usize) -> [u8; 2] {
        let rows = self.ixx.len() / self.stride - 1;
        let (x1, y1) = ((x + w).min(self.stride - 1), (y + h).min(rows));
        let sum = |v: &[u64]| {
            v[y1 * self.stride + x1] + v[y * self.stride + x] - v[y * self.stride + x1] - v[y1 * self.stride + x]
        };
        let (sxx, syy) = (sum(&self.ixx) as f64, sum(&self.iyy) as f64);
        let sxy = (self.ixy[y1 * self.stride + x1] + self.ixy[y * self.stride + x]
            - self.ixy[y * self.stride + x1]
            - self.ixy[y1 * self.stride + x]) as f64;
        // Gradient direction, then the direction of the edge across it, as the angle of the prediction.
        let grad = 0.5 * (2.0 * sxy).atan2(sxx - syy).to_degrees();
        let pred = (180.0 - (grad + 90.0)).rem_euclid(180.0);
        const ANGLES: [(u8, f64); 8] = [
            (V_PRED, 90.0),
            (H_PRED, 0.0),
            (D45_PRED, 45.0),
            (D135_PRED, 135.0),
            (D113_PRED, 113.0),
            (D157_PRED, 157.0),
            (D203_PRED, 23.0),
            (D67_PRED, 67.0),
        ];
        let dist = |a: f64| {
            let d = (a - pred).abs();
            d.min(180.0 - d)
        };
        let mut sorted = ANGLES;
        sorted.sort_by(|a, b| dist(a.1).total_cmp(&dist(b.1)));
        [sorted[0].0, sorted[1].0]
    }
}

const MODES: [u8; 13] = [
    DC_PRED,
    V_PRED,
    H_PRED,
    D45_PRED,
    D135_PRED,
    D113_PRED,
    D157_PRED,
    D203_PRED,
    D67_PRED,
    SMOOTH_PRED,
    SMOOTH_V_PRED,
    SMOOTH_H_PRED,
    PAETH_PRED,
];

impl<C: Coder> TileCoder<'_, C> {
    fn lambda(&self) -> f64 {
        self.enc_src.as_ref().map_or(1.0, |e| e.lambda)
    }

    /// Cost of the partition symbol at a node (1/256 bits), from the live CDFs.
    fn partition_bits(&self, r: usize, c: usize, bsize: u8, partition: u8, has_rows: bool, has_cols: bool) -> u64 {
        if bsize < BLOCK_8X8 {
            return 0;
        }
        let bsl = (NUM_4X4_WIDE[bsize as usize] as usize).ilog2() as usize;
        let avail_u = self.mi_row_start < r;
        let avail_l = self.mi_col_start < c;
        let above = avail_u && (NUM_4X4_WIDE[self.f.mi_size[self.mi(r - 1, c)] as usize] as usize).ilog2() < bsl as u32;
        let left = avail_l && (NUM_4X4_HIGH[self.f.mi_size[self.mi(r, c - 1)] as usize] as usize).ilog2() < bsl as u32;
        let ctx = left as usize * 2 + above as usize;
        if has_rows && has_cols {
            let cdf: &[u16] = match bsl {
                1 => &self.cdf.partition_w8[ctx],
                5 => &self.cdf.partition_w128[ctx],
                n => &self.cdf.partition[(n - 2) * 4 + ctx],
            };
            cdf_cost(cdf, partition as usize)
        } else if has_rows || has_cols {
            256
        } else {
            0
        }
    }

    /// Bits of the block-level syntax other than coefficients (1/256 bit).
    fn mode_bits(&self, b: &Blk, skip: bool) -> u64 {
        let mut bits = 0;
        let (r, c) = (b.mi_row, b.mi_col);
        let mut ctx = 0;
        if b.avail_u {
            ctx += self.f.skip[self.mi(r - 1, c)] as usize;
        }
        if b.avail_l {
            ctx += self.f.skip[self.mi(r, c - 1)] as usize;
        }
        bits += cdf_cost(&self.cdf.skip[ctx], skip as usize);
        if self.f.hdr.allow_intrabc {
            bits += cdf_cost(&self.cdf.intrabc, b.use_intrabc as usize);
        }
        if b.use_intrabc {
            // The vector, and a transform split flag per maximum-size transform (always "not split").
            bits += self.dv_bits(b.mv[0]);
            if self.f.hdr.tx_mode_select && b.bsize > BLOCK_4X4 && !skip {
                bits += cdf_cost(&self.cdf.txfm_split[0], 0);
            }
            return bits;
        }
        if self.f.hdr.is_intra() {
            let above = if b.avail_u { self.f.y_mode[self.mi(r - 1, c)] } else { DC_PRED };
            let left = if b.avail_l { self.f.y_mode[self.mi(r, c - 1)] } else { DC_PRED };
            let (ac, lc) = (INTRA_MODE_CONTEXT[above as usize] as usize, INTRA_MODE_CONTEXT[left as usize] as usize);
            bits += cdf_cost(&self.cdf.kf_y_mode[ac][lc], b.y_mode as usize);
        } else {
            bits += cdf_cost(&self.cdf.is_inter[self.is_inter_ctx(b)], 0);
            bits += cdf_cost(&self.cdf.y_mode[SIZE_GROUP[b.bsize as usize] as usize], b.y_mode as usize);
        }
        if b.bsize >= BLOCK_8X8 && is_directional(b.y_mode) {
            bits += cdf_cost(&self.cdf.angle_delta[(b.y_mode - V_PRED) as usize], (b.angle_y + 3) as usize);
        }
        if b.has_chroma {
            let cfl_allowed = block_width(b.bsize).max(block_height(b.bsize)) <= 32;
            let ym = b.y_mode as usize;
            bits += if cfl_allowed {
                cdf_cost(&self.cdf.uv_mode_cfl[ym], b.uv_mode as usize)
            } else {
                cdf_cost(&self.cdf.uv_mode[ym], b.uv_mode as usize)
            };
            if b.uv_mode == UV_CFL_PRED {
                let sign_of = |a: i8| {
                    if a == 0 {
                        0
                    } else if a < 0 {
                        1
                    } else {
                        2
                    }
                };
                let (su, sv) = (sign_of(b.cfl_alpha_u), sign_of(b.cfl_alpha_v));
                let joint = (su * 3 + sv) - 1;
                bits += cdf_cost(&self.cdf.cfl_sign, joint);
                if su != 0 {
                    let ctx = (su - 1) * 3 + sv;
                    bits += cdf_cost(&self.cdf.cfl_alpha[ctx], b.cfl_alpha_u.unsigned_abs() as usize - 1);
                }
                if sv != 0 {
                    let ctx = (sv - 1) * 3 + su;
                    bits += cdf_cost(&self.cdf.cfl_alpha[ctx], b.cfl_alpha_v.unsigned_abs() as usize - 1);
                }
            } else if b.bsize >= BLOCK_8X8 && is_directional(b.uv_mode) {
                bits += cdf_cost(&self.cdf.angle_delta[(b.uv_mode - V_PRED) as usize], (b.angle_uv + 3) as usize);
            }
        }
        bits += self.palette_bits(b);
        if self.f.seq.enable_filter_intra
            && b.y_mode == DC_PRED
            && b.pal_size_y == 0
            && block_width(b.bsize).max(block_height(b.bsize)) <= 32
        {
            bits += cdf_cost(&self.cdf.use_filter_intra[b.bsize as usize], b.use_filter_intra as usize);
            if b.use_filter_intra {
                bits += cdf_cost(&self.cdf.filter_intra_mode, b.filter_intra_mode as usize);
            }
        }
        if self.f.hdr.tx_mode_select && b.bsize > BLOCK_4X4 && !b.lossless {
            let max_rect = MAX_TX_SIZE_RECT[b.bsize as usize];
            let mut depth = 0usize;
            let mut t = max_rect;
            while t != b.tx_size && depth < 2 {
                t = SPLIT_TX_SIZE[t as usize];
                depth += 1;
            }
            let ctx = 0;
            bits += match MAX_TX_DEPTH[b.bsize as usize] {
                1 => cdf_cost(&self.cdf.tx_size_8x8[ctx], depth),
                2 => cdf_cost(&self.cdf.tx_size[0][ctx], depth),
                3 => cdf_cost(&self.cdf.tx_size[1][ctx], depth),
                _ => cdf_cost(&self.cdf.tx_size[2][ctx], depth),
            };
        }
        bits
    }

    /// Run the analysis on selected planes and return (coefficients, distortion, coefficient bits).
    fn analyze_planes(&mut self, b: &mut Blk, planes: u8) -> (Vec<StoredCoefs>, f64, u64) {
        self.an_planes = planes;
        self.an_dist = 0.0;
        self.an_bits = 0;
        let log = self.analyze_block(b);
        self.an_planes = 7;
        (log, self.an_dist, self.an_bits)
    }

    fn sad_of(&self, plane: usize, x: usize, y: usize, w: usize, h: usize) -> u64 {
        let src = &self.enc_src.as_ref().expect("encoder source").planes[plane];
        let cur = &self.f.planes[plane];
        let mut sad = 0u64;
        for i in 0..h {
            let (rs, rc) = (&src.data[(y + i) * src.stride + x..][..w], &cur.data[(y + i) * cur.stride + x..][..w]);
            // At most 64 samples of at most 16 bits: the row sum fits in 32 bits.
            sad += u64::from(rs.iter().zip(rc).map(|(&a, &b)| u32::from(a.abs_diff(b))).sum::<u32>());
        }
        sad
    }

    /// Choose and evaluate the best leaf block of the given size, intra or (in a frame that allows it) intra block
    /// copy. Returns its cost and syntax, with the frame buffer holding the block's reconstruction.
    pub(crate) fn eval_leaf(&mut self, r: usize, c: usize, bsize: u8) -> (f64, Blk) {
        if self.proxy {
            return self.eval_leaf_proxy(r, c, bsize);
        }
        let ibc = self.eval_ibc(r, c, bsize);
        let inter = self.eval_inter(r, c, bsize);
        let (j, blk) = self.eval_leaf_intra(r, c, bsize);
        let mut best = (j, blk, false);
        for cand in [ibc, inter].into_iter().flatten() {
            if cand.0 < best.0 {
                best = (cand.0, cand.1, true);
            }
        }
        let (j, mut blk, redo) = best;
        if redo {
            // The intra evaluation overwrote the buffer; put the winning reconstruction back.
            self.full_tx = true;
            let (log, _, _) = self.analyze_planes(&mut blk, 7);
            blk.skip = log.iter().all(|s| s.eob == 0);
            blk.pre = Some(std::sync::Arc::new(log));
            if blk.use_intrabc {
                self.last_dv = blk.mv[0];
            }
        }
        self.store_block_info(&blk);
        (j, blk)
    }

    /// The best intra block copy candidate for a block, as (cost, block), or None when there is none.
    fn eval_ibc(&mut self, r: usize, c: usize, bsize: u8) -> Option<(f64, Blk)> {
        if !self.f.hdr.allow_intrabc || self.f.hdr.coded_lossless || bsize < BLOCK_8X8 {
            return None;
        }
        let lambda = self.lambda();
        let effort = self.enc_src.as_ref().map_or(9, |e| e.effort);
        let mut base = Blk { mi_row: r, mi_col: c, bsize, ..Default::default() };
        self.set_block_geometry(&mut base);
        base.use_intrabc = true;
        base.is_inter = true;
        base.ref_frame = [INTRA_FRAME, NONE_FRAME];
        base.y_mode = DC_PRED;
        base.uv_mode = DC_PRED;
        base.tx_size = MAX_TX_SIZE_RECT[bsize as usize];
        let mut cands = self.ibc_candidates(&base, if effort >= 8 { 4 } else { 2 });
        if !cands.contains(&self.last_dv) && self.dv_is_valid(&base, self.last_dv) && self.last_dv != [0, 0] {
            cands.push(self.last_dv);
        }
        let mut best: Option<(f64, Blk)> = None;
        self.full_tx = effort >= 8;
        for mv in cands {
            let mut t = base.clone();
            t.mv = [mv, [0, 0]];
            let (log, dist, coef_bits) = self.analyze_planes(&mut t, 7);
            let skip = log.iter().all(|s| s.eob == 0);
            t.skip = skip;
            let bits = coef_bits + self.mode_bits(&t, skip);
            let j = dist + lambda * bits as f64 / 256.0;
            if best.as_ref().is_none_or(|b| j < b.0) {
                best = Some((j, t));
            }
        }
        self.full_tx = true;
        best
    }

    /// Rough cost, in 1/256 bit, of a displacement vector: nearly free when it repeats the previous one.
    fn dv_bits(&self, mv: [i32; 2]) -> u64 {
        if mv == self.last_dv {
            return 2 * 256;
        }
        let mut bits = 2.0;
        for v in mv {
            if v != 0 {
                let m = (v.abs() / 8).max(1) as f64;
                bits += 3.0 + 2.0 * m.log2();
            }
        }
        (bits * 256.0) as u64
    }

    /// Choose and evaluate the best intra leaf block of the given size. Returns its cost and syntax.
    /// A cheap stand-in for `eval_leaf_intra` while the partition is being chosen: the one mode with the smallest
    /// prediction error, analysed on luma with the DCT only, at the largest transform size. Chroma and the other
    /// refinements are left to the full evaluation of the blocks that are kept.
    /// The intra modes worth predicting for the luma area (x, y, w, h): all of them, or in the cheap search the
    /// non-directional ones and the directional mode closest to the area's edge direction.
    fn mode_list(&self, x: usize, y: usize, w: usize, h: usize) -> Vec<u8> {
        match self.enc_src.as_ref().and_then(|e| e.orient.as_ref()) {
            Some(o) => {
                let mut v = vec![DC_PRED, SMOOTH_PRED, PAETH_PRED, SMOOTH_V_PRED, SMOOTH_H_PRED];
                v.extend(o.modes(x, y, w, h));
                v
            }
            None => MODES.to_vec(),
        }
    }

    fn eval_leaf_proxy(&mut self, r: usize, c: usize, bsize: u8) -> (f64, Blk) {
        let lambda = self.lambda();
        let mut base = Blk { mi_row: r, mi_col: c, bsize, ref_frame: [INTRA_FRAME, NONE_FRAME], ..Default::default() };
        self.set_block_geometry(&mut base);
        let max_rect = MAX_TX_SIZE_RECT[bsize as usize];
        base.tx_size = max_rect;
        let (x, y) = (c * 4, r * 4);
        let (txw, txh) = (TX_W[max_rect as usize] as usize, TX_H[max_rect as usize] as usize);
        let edges = self.intra_edges(0, x, y, txw, txh, base.avail_l, base.avail_u, false, false);
        let mut best = (u64::MAX, DC_PRED);
        let mut blk = base;
        let modes = self.mode_list(x, y, block_width(bsize), block_height(bsize));
        for &mode in &modes {
            self.predict_intra_edges(&blk, 0, x, y, txw, txh, blk.avail_l, blk.avail_u, mode, &edges);
            best = best.min((self.sad_of(0, x, y, txw, txh), mode));
        }
        blk.y_mode = best.1;
        if is_directional(best.1) && bsize >= BLOCK_8X8 {
            // The angle that predicts best, so that the cheap evaluation sees what a directional block can do.
            let mut ba = (u64::MAX, 0i8);
            for d in -3i8..=3 {
                blk.angle_y = d;
                self.predict_intra_edges(&blk, 0, x, y, txw, txh, blk.avail_l, blk.avail_u, best.1, &edges);
                ba = ba.min((self.sad_of(0, x, y, txw, txh), d));
            }
            blk.angle_y = ba.1;
        }
        self.full_tx = false;
        self.keep_coefs = false;
        let (log, dist, coef_bits) = self.analyze_planes(&mut blk, 1);
        self.keep_coefs = true;
        self.full_tx = true;
        blk.skip = log.iter().all(|s| s.eob == 0);
        let bits = coef_bits + self.mode_bits(&blk, blk.skip);
        self.store_block_info(&blk);
        (dist + lambda * bits as f64 / 256.0, blk)
    }

    fn eval_leaf_intra(&mut self, r: usize, c: usize, bsize: u8) -> (f64, Blk) {
        let lambda = self.lambda();
        let mut base = Blk { mi_row: r, mi_col: c, bsize, ref_frame: [INTRA_FRAME, NONE_FRAME], ..Default::default() };
        self.set_block_geometry(&mut base);
        let max_rect = MAX_TX_SIZE_RECT[bsize as usize];
        base.tx_size = max_rect;
        let (x, y) = (c * 4, r * 4);
        let (tw, th) = (block_width(bsize).min(64), block_height(bsize).min(64));
        let _ = (tw, th);

        // --- Luma mode ranking by prediction error (whole block at once).
        let (txw, txh) = (TX_W[max_rect as usize] as usize, TX_H[max_rect as usize] as usize);
        let mut ranked: Vec<(u64, u8)> = Vec::with_capacity(13);
        // The neighbouring samples do not depend on the mode (nor on what the predictions write inside the block).
        let edges = self.intra_edges(0, x, y, txw, txh, base.avail_l, base.avail_u, false, false);
        for &mode in &MODES {
            self.predict_intra_edges(&base, 0, x, y, txw, txh, base.avail_l, base.avail_u, mode, &edges);
            ranked.push((self.sad_of(0, x, y, txw, txh), mode));
        }
        ranked.sort();
        let mut cands: Vec<(u8, i8)> = Vec::new();
        let effort = self.enc_src.as_ref().map_or(9, |e| e.effort);
        let n_modes = if effort >= 6 {
            3
        } else if effort >= 3 {
            2
        } else {
            1
        };
        for &(_, mode) in ranked.iter().take(n_modes) {
            if is_directional(mode) && base.bsize >= BLOCK_8X8 {
                // Refine the angle by prediction error.
                let mut best = (u64::MAX, 0i8);
                let mut t = base.clone();
                t.y_mode = mode;
                for d in -3i8..=3 {
                    t.angle_y = d;
                    self.predict_intra_edges(&t, 0, x, y, txw, txh, base.avail_l, base.avail_u, mode, &edges);
                    let sad = self.sad_of(0, x, y, txw, txh);
                    if sad < best.0 {
                        best = (sad, d);
                    }
                }
                cands.push((mode, best.1));
            } else {
                cands.push((mode, 0));
            }
        }
        // --- Full evaluation of the candidates (luma only), keeping the best. Mode decisions use DCT only.
        self.keep_coefs = false;
        self.full_tx = effort >= 8 || self.enc_src.as_ref().is_some_and(|e| e.fast);
        let mut best: Option<(f64, Blk)> = None;
        for &(mode, angle) in &cands {
            let mut t = base.clone();
            t.y_mode = mode;
            t.angle_y = angle;
            let (log, dist, coef_bits) = self.analyze_planes(&mut t, 1);
            let skip = log.iter().all(|s| s.eob == 0);
            let bits = coef_bits + self.mode_bits(&t, skip);
            let j = dist + lambda * bits as f64 / 256.0;
            if best.as_ref().is_none_or(|b| j < b.0) {
                best = Some((j, t));
            }
        }
        if self.palette_allowed(bsize) {
            for cand in self.luma_palette_candidates(&base) {
                let mut t = base.clone();
                self.set_luma_palette(&mut t, &cand);
                let (log, dist, coef_bits) = self.analyze_planes(&mut t, 1);
                let skip = log.iter().all(|s| s.eob == 0);
                let bits = coef_bits + self.mode_bits(&t, skip);
                let j = dist + lambda * bits as f64 / 256.0;
                if best.as_ref().is_none_or(|b| j < b.0) {
                    best = Some((j, t));
                }
            }
        }
        let (best_j, mut blk) = best.expect("at least one candidate");

        // --- Transform size for the winner.
        if self.f.hdr.tx_mode_select && bsize > BLOCK_4X4 && !blk.lossless && effort >= 4 {
            let max_depth = if MAX_TX_DEPTH[bsize as usize] == 1 { 1 } else { 2 };
            let mut t = max_rect;
            let mut best_tx = (f64::MAX, max_rect);
            for depth in 0..=max_depth {
                if depth > 0 {
                    t = SPLIT_TX_SIZE[t as usize];
                }
                let j = if depth == 0 {
                    // The winning candidate was analysed at exactly this size already.
                    best_j
                } else {
                    let mut tb = blk.clone();
                    tb.tx_size = t;
                    let (log, dist, coef_bits) = self.analyze_planes(&mut tb, 1);
                    let skip = log.iter().all(|s| s.eob == 0);
                    let bits = coef_bits + self.mode_bits(&tb, skip);
                    dist + lambda * bits as f64 / 256.0
                };
                if j < best_tx.0 {
                    best_tx = (j, t);
                }
                if t == TX_4X4 {
                    break;
                }
            }
            blk.tx_size = best_tx.1;
        }

        // --- Chroma.
        self.full_tx = effort >= 8;
        if blk.has_chroma {
            let (sx, sy) = (self.f.sub_x, self.f.sub_y);
            let uv_tx = self.get_tx_size(&blk, 1);
            let (cx, cy) = ((blk.mi_col >> sx) * 4, (blk.mi_row >> sy) * 4);
            let (cw, ch) = (TX_W[uv_tx as usize] as usize, TX_H[uv_tx as usize] as usize);
            let mut ranked: Vec<(u64, u8)> = Vec::new();
            let uv_edges = self.intra_edges(1, cx, cy, cw, ch, blk.avail_l_chroma, blk.avail_u_chroma, false, false);
            for &mode in &MODES {
                self.predict_intra_edges(
                    &blk,
                    1,
                    cx,
                    cy,
                    cw,
                    ch,
                    blk.avail_l_chroma,
                    blk.avail_u_chroma,
                    mode,
                    &uv_edges,
                );
                ranked.push((self.sad_of(1, cx, cy, cw, ch), mode));
            }
            ranked.sort();
            let mut uv_cands: Vec<(u8, i8)> = ranked.iter().take(2).map(|&(_, m)| (m, 0i8)).collect();
            // Chroma-from-luma needs the reconstructed luma of this block: analyse luma once.
            let cfl_allowed = block_width(bsize).max(block_height(bsize)) <= 32;
            if cfl_allowed {
                uv_cands.push((UV_CFL_PRED, 0));
            }
            let mut best_uv: Option<(f64, Blk)> = None;
            if cfl_allowed {
                let mut t = blk.clone();
                self.analyze_planes(&mut t, 1);
            }
            for &(mode, _) in &uv_cands {
                let mut t = blk.clone();
                t.uv_mode = mode;
                if mode == UV_CFL_PRED {
                    // Fit the scale factors from the prediction error, then evaluate.
                    self.fit_cfl(&mut t);
                    if t.cfl_alpha_u == 0 && t.cfl_alpha_v == 0 {
                        continue;
                    }
                }
                let (log, dist, coef_bits) = self.analyze_planes(&mut t, 6);
                let skip = log.iter().all(|s| s.eob == 0);
                let bits = coef_bits + self.mode_bits(&t, skip);
                let j = dist + lambda * bits as f64 / 256.0;
                if best_uv.as_ref().is_none_or(|b| j < b.0) {
                    best_uv = Some((j, t));
                }
            }
            if self.palette_allowed(bsize) {
                for cand in self.chroma_palette_candidates(&blk) {
                    let mut t = blk.clone();
                    self.set_chroma_palette(&mut t, &cand);
                    let (log, dist, coef_bits) = self.analyze_planes(&mut t, 6);
                    let skip = log.iter().all(|s| s.eob == 0);
                    let bits = coef_bits + self.mode_bits(&t, skip);
                    let j = dist + lambda * bits as f64 / 256.0;
                    if best_uv.as_ref().is_none_or(|b| j < b.0) {
                        best_uv = Some((j, t));
                    }
                }
            }
            if let Some((_, t)) = best_uv {
                blk.pal_size_uv = t.pal_size_uv;
                blk.pal_u = t.pal_u;
                blk.pal_v = t.pal_v;
                blk.pal_v_delta_encode = t.pal_v_delta_encode;
                blk.pal_map_uv = t.pal_map_uv.clone();
                blk.uv_mode = t.uv_mode;
                blk.angle_uv = t.angle_uv;
                blk.cfl_alpha_u = t.cfl_alpha_u;
                blk.cfl_alpha_v = t.cfl_alpha_v;
            }
        }

        // --- Final cost of the chosen configuration, with the complete transform-type search.
        self.keep_coefs = true;
        self.full_tx = true;
        let (log, dist, coef_bits) = self.analyze_planes(&mut blk, 7);
        let skip = log.iter().all(|s| s.eob == 0);
        let bits = if skip {
            self.mode_bits(&blk, true) + self.skip_residual_bits(&blk)
        } else {
            coef_bits + self.mode_bits(&blk, false)
        };
        blk.skip = skip;
        blk.pre = Some(std::sync::Arc::new(log));
        let j = dist + lambda * bits as f64 / 256.0;
        (j, blk)
    }

    /// Bits for the transform blocks of a skipped block: none.
    fn skip_residual_bits(&self, _b: &Blk) -> u64 {
        0
    }

    /// Choose CfL alphas by least squares between the AC part of the subsampled luma and the source chroma.
    fn fit_cfl(&mut self, t: &mut Blk) {
        let (sx, sy) = (self.f.sub_x, self.f.sub_y);
        let uv_tx = self.get_tx_size(t, 1);
        let (w, h) = (TX_W[uv_tx as usize] as usize, TX_H[uv_tx as usize] as usize);
        let (cx, cy) = ((t.mi_col >> sx) * 4, (t.mi_row >> sy) * 4);
        // Luma AC contribution as the decoder would form it (before scaling).
        let mut luma = vec![0i32; w * h];
        let mut sum = 0i64;
        {
            let lp = &self.f.planes[0];
            for i in 0..h {
                for j in 0..w {
                    let (ly, lx) = ((cy + i) << sy, (cx + j) << sx);
                    let mut s = 0i32;
                    for dy in 0..=sy {
                        for dx in 0..=sx {
                            s += lp.at(lx + dx, ly + dy) as i32;
                        }
                    }
                    let v = s << (3 - sx - sy);
                    luma[i * w + j] = v;
                    sum += v as i64;
                }
            }
        }
        let avg = (sum + (w * h) as i64 / 2) / (w * h) as i64;
        for v in luma.iter_mut() {
            *v -= avg as i32;
        }
        t.uv_mode = DC_PRED;
        let mut alphas = [0i8; 2];
        for (pi, plane) in [1usize, 2].iter().enumerate() {
            // DC prediction first (the decoder starts from it).
            self.predict_intra_block(
                t,
                *plane,
                cx,
                cy,
                uv_tx,
                t.avail_l_chroma,
                t.avail_u_chroma,
                false,
                false,
                DC_PRED,
            );
            let src = &self.enc_src.as_ref().expect("src").planes[*plane];
            let cur = &self.f.planes[*plane];
            let (mut num, mut den) = (0i64, 0i64);
            for i in 0..h {
                for j in 0..w {
                    let e = src.at(cx + j, cy + i) as i64 - cur.at(cx + j, cy + i) as i64;
                    let l = luma[i * w + j] as i64;
                    num += e * l;
                    den += l * l;
                }
            }
            // alpha is in 1/8 steps: scaled = Round2(alpha * ac, 6) with ac carrying a factor 8.
            let a = if den == 0 { 0.0 } else { num as f64 / den as f64 * 64.0 };
            alphas[pi] = a.round().clamp(-16.0, 16.0) as i8;
        }
        t.uv_mode = UV_CFL_PRED;
        t.cfl_alpha_u = alphas[0];
        t.cfl_alpha_v = alphas[1];
    }

    /// Search the partition tree rooted at a node.
    pub(crate) fn search_node(&mut self, r: usize, c: usize, bsize: u8) -> Node {
        if r >= self.f.mi_rows || c >= self.f.mi_cols {
            return Node::default();
        }
        let lambda = self.lambda();
        let num4 = NUM_4X4_WIDE[bsize as usize] as usize;
        let half = num4 >> 1;
        let has_rows = (r + half) < self.f.mi_rows;
        let has_cols = (c + half) < self.f.mi_cols;
        if bsize < BLOCK_8X8 {
            let (j, b) = self.eval_leaf(r, c, bsize);
            return Node { j, parts: Vec::new(), blks: vec![b] };
        }
        let mut options: Vec<u8> = Vec::new();
        if has_rows && has_cols {
            options.extend([PARTITION_NONE, PARTITION_SPLIT, PARTITION_HORZ, PARTITION_VERT]);
            if bsize == BLOCK_8X8 {
                // 8x4 / 4x8 halves are allowed, but are rarely worth the extra evaluation.
            }
        } else if has_cols {
            options.extend([PARTITION_HORZ, PARTITION_SPLIT]);
        } else if has_rows {
            options.extend([PARTITION_VERT, PARTITION_SPLIT]);
        } else {
            options.push(PARTITION_SPLIT);
        }
        if self.f.num_planes > 1 {
            // A partition may not produce a block whose chroma size does not exist (4x8 in 4:2:2, say).
            let (sx, sy) = (self.f.sub_x as u8, self.f.sub_y as u8);
            options.retain(|&p| subsampled_size(partition_subsize(p, bsize), sx, sy) != BLOCK_INVALID);
        }
        let effort = self.enc_src.as_ref().map_or(9, |e| e.effort);
        self.clear_planned(r, c, num4);
        let (mut none_j, mut split_j): (Option<f64>, Option<f64>) = (None, None);
        let mut best: Option<Node> = None;
        let mut last: Option<Node> = None;
        for &p in &options {
            if effort < 8 && (p == PARTITION_HORZ || p == PARTITION_VERT) {
                // Rectangular shapes only pay off when the square options are close; otherwise skip the work.
                let (jn, js) = (none_j.unwrap_or(f64::MAX), split_j.unwrap_or(f64::MAX));
                if (jn - js).abs() > 0.15 * jn.min(js) {
                    continue;
                }
            }
            // Not decoded yet as far as the options of this node are concerned.
            self.clear_planned(r, c, num4);
            let pbits = self.partition_bits(r, c, bsize, p, has_rows, has_cols);
            let mut node = Node { j: lambda * pbits as f64 / 256.0, parts: vec![p], blks: Vec::new() };
            let sub = partition_subsize(p, bsize);
            match p {
                PARTITION_NONE => {
                    let (j, b) = self.eval_leaf(r, c, sub);
                    node.j += j;
                    node.blks.push(b);
                }
                PARTITION_HORZ => {
                    let (j, b) = self.eval_leaf(r, c, sub);
                    node.j += j;
                    node.blks.push(b);
                    if has_rows {
                        let (j2, b2) = self.eval_leaf(r + half, c, sub);
                        node.j += j2;
                        node.blks.push(b2);
                    }
                }
                PARTITION_VERT => {
                    let (j, b) = self.eval_leaf(r, c, sub);
                    node.j += j;
                    node.blks.push(b);
                    if has_cols {
                        let (j2, b2) = self.eval_leaf(r, c + half, sub);
                        node.j += j2;
                        node.blks.push(b2);
                    }
                }
                _ => {
                    // Split: four children, each re-applied before the next is evaluated.
                    for (dr, dc) in [(0, 0), (0, half), (half, 0), (half, half)] {
                        let child = self.search_node(r + dr, c + dc, sub);
                        node.j += child.j;
                        node.parts.extend(child.parts.iter().copied());
                        node.blks.extend(child.blks.iter().cloned());
                    }
                }
            }
            if p == PARTITION_NONE {
                none_j = Some(node.j);
            } else if p == PARTITION_SPLIT {
                split_j = Some(node.j);
            }
            let skipped_whole = p == PARTITION_NONE && effort < 8 && bsize >= BLOCK_16X16 && node.blks[0].skip;
            if best.as_ref().is_none_or(|b| node.j < b.j) {
                best = Some(node.clone());
            }
            last = Some(node);
            if skipped_whole {
                // A flat block that codes no residual: finer partitions cannot beat it by enough to matter.
                break;
            }
        }
        let best = best.expect("a partition option");
        // Leave the frame buffer in the state of the winning option.
        let wins_last = last.as_ref().is_some_and(|l| l.parts == best.parts && l.j == best.j);
        if !wins_last {
            self.apply_blocks(&best.blks);
        }
        best
    }

    /// Mark the positions of a square region as not yet decoded (what the motion vector scans look for).
    fn clear_planned(&mut self, r: usize, c: usize, n4: usize) {
        let (rows, cols) = (self.f.mi_rows, self.f.mi_cols);
        for y in r..(r + n4).min(rows) {
            for x in c..(c + n4).min(cols) {
                self.f.ref_frame[y * cols + x] = [super::mvpred::UNWRITTEN, NONE_FRAME];
            }
        }
    }

    /// Reconstruct planned blocks into the frame buffer (so later predictions see them).
    pub(crate) fn apply_blocks(&mut self, blks: &[Blk]) {
        if self.proxy {
            // The partition search's cheap evaluation: luma only, DCT only.
            self.full_tx = false;
            self.keep_coefs = false;
            for b in blks {
                let mut t = b.clone();
                self.set_block_geometry(&mut t);
                self.analyze_planes(&mut t, 1);
                self.store_block_info(&t);
            }
            self.keep_coefs = true;
            self.full_tx = true;
            return;
        }
        let full = std::mem::replace(&mut self.full_tx, true);
        for b in blks {
            let mut t = b.clone();
            self.set_block_geometry(&mut t);
            self.analyze_planes(&mut t, 7);
            self.store_block_info(&t);
        }
        self.full_tx = full;
    }

    /// Search one superblock and queue its decisions for the traversal.
    pub(crate) fn plan_sb(&mut self, r: usize, c: usize) {
        let bs = self.sb_size();
        // The search records candidate palettes as neighbours for the blocks after them; the writing pass must see
        // only what was really written.
        let saved = self.save_palette_ctx(r, c, NUM_4X4_WIDE[bs as usize] as usize);
        let node = if self.enc_src.as_ref().is_some_and(|e| e.fast) {
            // Choose the partition with cheap evaluations of every candidate block, then evaluate the blocks it
            // keeps in full.
            self.proxy = true;
            let mut node = self.search_node(r, c, bs);
            self.proxy = false;
            self.clear_planned(r, c, NUM_4X4_WIDE[bs as usize] as usize);
            for b in node.blks.iter_mut() {
                *b = self.eval_leaf(b.mi_row, b.mi_col, b.bsize).1;
            }
            node
        } else {
            self.search_node(r, c, bs)
        };
        self.restore_palette_ctx(saved);
        // The traversal writes the blocks in order and sees only what precedes each of them.
        self.clear_planned(r, c, NUM_4X4_WIDE[bs as usize] as usize);
        self.part_cache = node.parts.into();
        self.blk_cache = node.blks.into();
    }
}

// -------------------------------------------------------------------------------------------------
// Inter blocks (predicted from the previous frame)
// -------------------------------------------------------------------------------------------------

impl<C: Coder> TileCoder<'_, C> {
    /// `is_inter`'s context.
    fn is_inter_ctx(&self, b: &Blk) -> usize {
        let intra_of = |r: usize, c: usize| self.f.ref_frame[self.mi(r, c)][0] <= INTRA_FRAME;
        let (above, left) =
            (b.avail_u.then(|| intra_of(b.mi_row - 1, b.mi_col)), b.avail_l.then(|| intra_of(b.mi_row, b.mi_col - 1)));
        match (above, left) {
            (Some(a), Some(l)) => {
                if a && l {
                    3
                } else {
                    (a || l) as usize
                }
            }
            (Some(x), None) | (None, Some(x)) => 2 * x as usize,
            (None, None) => 0,
        }
    }

    /// Cost in 1/256 bit of coding one vector component difference.
    fn mv_comp_bits(&self, comp: usize, want: i32) -> u64 {
        let force_integer = self.f.hdr.force_integer_mv;
        let hp = self.f.hdr.allow_high_precision_mv;
        let v = want.unsigned_abs() as i32 - 1;
        let class = if v < 16 { 0 } else { v.ilog2() as usize - 3 };
        let ctx = 0;
        let mut bits = cdf_cost(&self.cdf.mv_sign[ctx][comp], (want < 0) as usize);
        bits += cdf_cost(&self.cdf.mv_class[ctx][comp], class);
        if class == 0 {
            let bit = (v >> 3) as usize & 1;
            bits += cdf_cost(&self.cdf.mv_class0[ctx][comp], bit);
            if !force_integer {
                bits += cdf_cost(&self.cdf.mv_class0_fp[ctx][comp][bit], ((v >> 1) & 3) as usize);
            }
            if hp {
                bits += cdf_cost(&self.cdf.mv_class0_hp[ctx][comp], (v & 1) as usize);
            }
        } else {
            let d = (v - (8 << class)) >> 3;
            for i in 0..class {
                bits += cdf_cost(&self.cdf.mv_bits[ctx][comp][i], ((d >> i) & 1) as usize);
            }
            if !force_integer {
                bits += cdf_cost(&self.cdf.mv_fp[ctx][comp], ((v >> 1) & 3) as usize);
            }
            if hp {
                bits += cdf_cost(&self.cdf.mv_hp[ctx][comp], (v & 1) as usize);
            }
        }
        bits
    }

    fn mv_diff_bits(&self, diff: [i32; 2]) -> u64 {
        let joint = match (diff[0] != 0, diff[1] != 0) {
            (false, false) => 0,
            (false, true) => 1,
            (true, false) => 2,
            (true, true) => 3,
        };
        let mut bits = cdf_cost(&self.cdf.mv_joints[0], joint);
        for comp in 0..2 {
            if diff[comp] != 0 {
                bits += self.mv_comp_bits(comp, diff[comp]);
            }
        }
        bits
    }

    /// Bits of the mode info of a single-reference inter block (1/256 bit), without coefficients.
    fn inter_mode_bits(&self, t: &Blk, st: &super::mvpred::MvStack, pred: [i32; 2]) -> u64 {
        let mut bits = 0;
        let (r, c) = (t.mi_row, t.mi_col);
        let mut ctx = 0;
        if t.avail_u {
            ctx += self.f.skip[self.mi(r - 1, c)] as usize;
        }
        if t.avail_l {
            ctx += self.f.skip[self.mi(r, c - 1)] as usize;
        }
        bits += cdf_cost(&self.cdf.skip[ctx], t.skip as usize);
        bits += cdf_cost(&self.cdf.is_inter[self.is_inter_ctx(t)], 1);
        bits += 64; // reference frame: always the same one, nearly free once adapted
        let mode = t.y_mode;
        bits += cdf_cost(&self.cdf.new_mv[st.new_mv_context], (mode != NEWMV) as usize);
        if mode != NEWMV {
            bits += cdf_cost(&self.cdf.zero_mv[st.zero_mv_context], (mode != GLOBALMV) as usize);
            if mode != GLOBALMV {
                bits += cdf_cost(&self.cdf.ref_mv[st.ref_mv_context], (mode == NEARMV) as usize);
            }
        }
        if mode == NEWMV {
            for idx in 0..2 {
                if st.num_found > idx + 1 {
                    bits += cdf_cost(&self.cdf.drl_mode[st.drl_ctx[idx]], (t.ref_mv_idx as usize > idx) as usize);
                    if t.ref_mv_idx as usize <= idx {
                        break;
                    }
                }
            }
            bits += self.mv_diff_bits([t.mv[0][0] - pred[0], t.mv[0][1] - pred[1]]);
        } else if mode == NEARMV {
            for idx in 1..3 {
                if st.num_found > idx + 1 {
                    bits += cdf_cost(&self.cdf.drl_mode[st.drl_ctx[idx]], (t.ref_mv_idx as usize > idx) as usize);
                    if t.ref_mv_idx as usize <= idx {
                        break;
                    }
                }
            }
        }
        if self.f.hdr.tx_mode_select && t.bsize > BLOCK_4X4 && !t.skip {
            bits += cdf_cost(&self.cdf.txfm_split[0], 0);
        }
        bits
    }

    /// The best inter candidate (vector predicted or searched) for a block, as (cost, block), or None.
    pub(crate) fn eval_inter(&mut self, r: usize, c: usize, bsize: u8) -> Option<(f64, Blk)> {
        if self.f.hdr.is_intra() || self.f.refs.is_none() || self.f.hdr.coded_lossless {
            return None;
        }
        let lambda = self.lambda();
        let effort = self.enc_src.as_ref().map_or(9, |e| e.effort);
        let mut base = Blk { mi_row: r, mi_col: c, bsize, ..Default::default() };
        self.set_block_geometry(&mut base);
        base.is_inter = true;
        base.compound_type = COMPOUND_AVERAGE;
        base.ref_frame = [LAST_FRAME, NONE_FRAME];
        base.interp_filter = [self.f.hdr.interpolation_filter; 2];
        base.tx_size = MAX_TX_SIZE_RECT[bsize as usize];
        base.y_mode = NEARESTMV;
        base.uv_mode = DC_PRED;
        let st = self.find_mv_stack(&base, base.ref_frame, false);
        let nearest = st.mv[0][0];
        let mut cands: Vec<(u8, u8, [i32; 2])> = vec![(NEARESTMV, 0, nearest)];
        if st.num_found > 1 {
            cands.push((NEARMV, 1, st.mv[1][0]));
        }
        cands.push((GLOBALMV, 0, st.global_mvs[0]));
        let searched = self.motion_search(&base, &st);
        if !cands.iter().any(|&(_, _, mv)| mv == searched) {
            cands.push((NEWMV, 0, searched));
        }
        let mut best: Option<(f64, Blk)> = None;
        self.full_tx = effort >= 8;
        let mask: u32 = std::env::var("AV1_INTER_MODES").ok().and_then(|v| v.parse().ok()).unwrap_or(15);
        for (mode, idx, mv) in cands {
            let bit = match mode {
                NEARESTMV => 1,
                NEARMV => 2,
                GLOBALMV => 4,
                _ => 8,
            };
            if mask & bit == 0 {
                continue;
            }
            let mut t = base.clone();
            t.y_mode = mode;
            t.ref_mv_idx = idx;
            t.mv = [mv, [0, 0]];
            let (log, dist, coef_bits) = self.analyze_planes(&mut t, 7);
            t.skip = log.iter().all(|s| s.eob == 0);
            let bits = coef_bits + self.inter_mode_bits(&t, &st, nearest);
            let j = dist + lambda * bits as f64 / 256.0;
            if best.as_ref().is_none_or(|b| j < b.0) {
                best = Some((j, t));
            }
        }
        self.full_tx = true;
        best
    }

    /// Block matching of the luma block against the previous frame: integer search from several starting points,
    /// then half and quarter sample refinement. Returns the vector in 1/8 sample units.
    fn motion_search(&mut self, b: &Blk, st: &super::mvpred::MvStack) -> [i32; 2] {
        let effort = self.enc_src.as_ref().map_or(9, |e| e.effort);
        let (bw, bh) = (block_width(b.bsize), block_height(b.bsize));
        let (bx, by) = ((b.mi_col * 4) as i32, (b.mi_row * 4) as i32);
        let refs = self.f.refs.clone().expect("reference frames");
        let view = refs.get(LAST_FRAME).expect("LAST_FRAME");
        let (rw, rh) = (view.upscaled_width as i32, view.frame_height as i32);
        let rp = &view.frame.planes[0];
        let src = &self.enc_src.as_ref().expect("encoder source").planes[0];
        let lam = self.lambda().sqrt();
        let pred = st.mv[0][0];
        let row_step = if bh >= 32 { 2 } else { 1 };
        let (dx_min, dx_max) = (-(bx + bw as i32) - 16, rw - bx + 16);
        let (dy_min, dy_max) = (-(by + bh as i32) - 16, rh - by + 16);
        // Cost of an integer displacement: SAD plus the vector's bits (as a rough Lagrangian).
        let mvbits = |dy: i32, dx: i32| -> f64 {
            let d0 = (dy * 8 - pred[0]).abs() as f64 / 8.0;
            let d1 = (dx * 8 - pred[1]).abs() as f64 / 8.0;
            2.0 + 2.0 * ((1.0 + d0).log2() + (1.0 + d1).log2())
        };
        let sad_int = |dy: i32, dx: i32, limit: f64| -> f64 {
            let mut sad = 0u64;
            let mut i = 0;
            while i < bh {
                let yy = (by + dy + i as i32).clamp(0, rh - 1) as usize;
                let row = &rp.data[yy * rp.stride..];
                let srow = &src.data[(by as usize + i) * src.stride + bx as usize..];
                for j in 0..bw {
                    let xx = (bx + dx + j as i32).clamp(0, rw - 1) as usize;
                    sad += (srow[j] as i64 - row[xx] as i64).unsigned_abs();
                }
                if sad as f64 > limit {
                    break;
                }
                i += row_step;
            }
            sad as f64 * row_step as f64
        };
        let cost_int = |dy: i32, dx: i32, limit: f64| sad_int(dy, dx, limit) + lam * mvbits(dy, dx);
        let round8 = |v: i32| (v + 4) >> 3;
        let mut starts: Vec<(i32, i32)> =
            vec![(0, 0), (round8(pred[0]), round8(pred[1])), (round8(st.mv[1][0][0]), round8(st.mv[1][0][1]))];
        for (avail, rr, cc) in
            [(b.avail_u, b.mi_row.wrapping_sub(1), b.mi_col), (b.avail_l, b.mi_row, b.mi_col.wrapping_sub(1))]
        {
            if avail {
                let i = self.mi(rr, cc);
                if self.f.ref_frame[i][0] == LAST_FRAME {
                    starts.push((round8(self.f.mvs[i][0][0]), round8(self.f.mvs[i][0][1])));
                }
            }
        }
        let clampd = |(dy, dx): (i32, i32)| (dy.clamp(dy_min, dy_max), dx.clamp(dx_min, dx_max));
        let mut best = (f64::MAX, (0, 0));
        for s in starts {
            let s = clampd(s);
            let j = cost_int(s.0, s.1, best.0);
            if j < best.0 {
                best = (j, s);
            }
        }
        let steps: &[i32] = if effort >= 5 { &[32, 16, 8, 4, 2, 1] } else { &[16, 4, 1] };
        for &step in steps {
            for _ in 0..16 {
                let centre = best.1;
                let mut moved = false;
                for (dy, dx) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)] {
                    let p = clampd((centre.0 + dy * step, centre.1 + dx * step));
                    if p == centre {
                        continue;
                    }
                    let j = cost_int(p.0, p.1, best.0);
                    if j < best.0 {
                        best = (j, p);
                        moved = true;
                    }
                }
                if !moved {
                    break;
                }
            }
        }
        // Sub-sample refinement with the real interpolation filter.
        let bd = self.f.seq.color.bit_depth as i32;
        let rnd = super::inter_pred::Rounding::new(bd, false);
        let filt = b.interp_filter;
        let mut mv = [best.1.0 * 8, best.1.1 * 8];
        let sub_cost = |this: &Self, mv: [i32; 2]| -> f64 {
            let pred_px = this.block_inter(view, 0, bx as usize, by as usize, bw, bh, mv, filt, rnd);
            let mut sad = 0u64;
            for i in 0..bh {
                let srow = &src.data[(by as usize + i) * src.stride + bx as usize..];
                for j in 0..bw {
                    sad += (srow[j] as i64 - pred_px[i * bw + j] as i64).unsigned_abs();
                }
            }
            let d0 = (mv[0] - pred[0]).abs() as f64 / 8.0;
            let d1 = (mv[1] - pred[1]).abs() as f64 / 8.0;
            sad as f64 + lam * (2.0 + 2.0 * ((1.0 + d0).log2() + (1.0 + d1).log2()))
        };
        let mut best_sub = sub_cost(self, mv);
        let sub_steps: &[i32] = if effort >= 3 { &[4, 2] } else { &[4] };
        for &step in sub_steps {
            let centre = mv;
            for (dy, dx) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)] {
                let cand = [centre[0] + dy * step, centre[1] + dx * step];
                let j = sub_cost(self, cand);
                if j < best_sub {
                    best_sub = j;
                    mv = cand;
                }
            }
        }
        mv
    }
}

/// Unused helper kept for symmetry with the decoder-side context code.
#[allow(dead_code)]
fn unused(_: &Cdfs, _: &CoefBlock) {}
