//! Pixel prediction exactly as a decoder performs it: the clamped gradient and JPEG XL's self-correcting "weighted"
//! predictor (default parameters), each with the property its contexts are chosen by.

/// The two predictors the encoder chooses between, with their numbers in the bitstream.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Predictor {
    Gradient = 5,
    Weighted = 6,
}

impl Predictor {
    /// The tree property used for contexts: `W - NW` for the gradient, the largest recent error for the weighted one.
    pub fn property(self) -> u32 {
        match self {
            Predictor::Gradient => 10,
            Predictor::Weighted => 15,
        }
    }
}

const DIV: [u32; 64] = {
    let mut t = [0u32; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = (1 << 24) / (i as u32 + 1);
        i += 1;
    }
    t
};
/// The weighted predictor's tunable parameters, which a stream may override.
#[derive(Clone, Copy)]
pub struct WeightedParams {
    pub p1: i64,
    pub p2: i64,
    pub p3: [i64; 5],
    pub weights: [u32; 4],
}

impl Default for WeightedParams {
    fn default() -> Self {
        WeightedParams { p1: 16, p2: 10, p3: [7, 7, 7, 0, 0], weights: [13, 12, 12, 12] }
    }
}

pub struct Weighted {
    params: WeightedParams,
    width: usize,
    errors: [Vec<u32>; 4],
    error: Vec<i64>,
    sub: [i64; 4],
    pred: i64,
}

impl Weighted {
    pub fn new(width: usize, params: WeightedParams) -> Self {
        let n = (width + 2) * 2;
        Weighted { params, width, errors: std::array::from_fn(|_| vec![0; n]), error: vec![0; n], sub: [0; 4], pred: 0 }
    }

    fn rows(&self, y: usize) -> (usize, usize) {
        let w = self.width + 2;
        if y & 1 == 1 { (0, w) } else { (w, 0) }
    }

    /// Returns the prediction and the context property.
    pub fn predict(&mut self, x: usize, y: usize, [n, w, ne, nw, nn]: [i32; 5]) -> (i32, i32) {
        let (cur, prev) = self.rows(y);
        let pos_n = prev + x;
        let pos_ne = if x + 1 < self.width { pos_n + 1 } else { pos_n };
        let pos_nw = if x > 0 { pos_n - 1 } else { pos_n };
        let mut weights: [u32; 4] = std::array::from_fn(|i| {
            let e = &self.errors[i];
            let sum = e[pos_n].wrapping_add(e[pos_ne]).wrapping_add(e[pos_nw]);
            let shift = (u64::from(sum) + 1).ilog2().saturating_sub(5);
            4 + ((self.params.weights[i] * DIV[(sum >> shift) as usize]) >> shift)
        });
        let [n, w, ne, nw, nn] = [n, w, ne, nw, nn].map(|v| i64::from(v) << 3);
        let WeightedParams { p1, p2, p3: [a, b, c, d, e], .. } = self.params;
        let te_w = if x == 0 { 0 } else { self.error[cur + x - 1] };
        let (te_n, te_nw, te_ne) = (self.error[pos_n], self.error[pos_nw], self.error[pos_ne]);
        let sum_wn = te_n + te_w;
        let mut property = te_w;
        for e in [te_n, te_nw, te_ne] {
            if e.abs() > property.abs() {
                property = e;
            }
        }
        self.sub = [
            w + ne - n,
            n - (((sum_wn + te_ne) * p1) >> 5),
            w - (((sum_wn + te_nw) * p2) >> 5),
            n - ((te_nw * a + te_n * b + te_ne * c + (nn - n) * d + (nw - w) * e) >> 5),
        ];
        let log = weights.iter().sum::<u32>().ilog2();
        for v in &mut weights {
            *v >>= log - 4;
        }
        let total: u32 = weights.iter().sum();
        let sum = self.sub.iter().zip(weights).fold(i64::from(total >> 1) - 1, |s, (&p, k)| s + p * i64::from(k));
        self.pred = (sum * i64::from(DIV[total as usize - 1])) >> 24;
        if ((te_n ^ te_w) | (te_n ^ te_nw)) <= 0 {
            self.pred = self.pred.clamp(w.min(ne).min(n), w.max(ne).max(n));
        }
        (((self.pred + 3) >> 3) as i32, property as i32)
    }

    pub fn update(&mut self, x: usize, y: usize, value: i32) {
        let (cur, prev) = self.rows(y);
        let value = i64::from(value) << 3;
        // Kept to 32 bits, as decoders do, so that it cannot grow without bound.
        self.error[cur + x] = i64::from((self.pred - value) as i32);
        for (errors, sub) in self.errors.iter_mut().zip(self.sub) {
            let e = (((sub - value).abs() + 3) >> 3) as u32;
            errors[cur + x] = e;
            errors[prev + x + 1] = errors[prev + x + 1].wrapping_add(e);
        }
    }
}

/// Run `predictor` over one group of one plane, calling `visit(property, residual)` for every pixel in raster order.
/// Nothing outside the group is looked at.
pub fn residuals(
    predictor: Predictor,
    plane: &[i32],
    stride: usize,
    (x0, y0): (usize, usize),
    (w, h): (usize, usize),
    mut visit: impl FnMut(i32, i32),
) {
    let mut weighted = (predictor == Predictor::Weighted).then(|| Weighted::new(w, WeightedParams::default()));
    for y in 0..h {
        let row = |y: usize| &plane[(y0 + y) * stride + x0..][..w];
        let cur = row(y);
        let above = (y > 0).then(|| row(y - 1));
        for x in 0..w {
            let west = if x > 0 { cur[x - 1] } else { above.map_or(0, |a| a[x]) };
            let north = above.map_or(west, |a| a[x]);
            let north_west = match above {
                Some(a) if x > 0 => a[x - 1],
                _ => west,
            };
            let (guess, property) = match &mut weighted {
                Some(wp) => {
                    let north_east = match above {
                        Some(a) if x + 1 < w => a[x + 1],
                        _ => north,
                    };
                    wp.predict(x, y, [north, west, north_east, 0, 0])
                }
                None => {
                    let guess = (north + west - north_west).clamp(north.min(west), north.max(west));
                    (guess, west - north_west)
                }
            };
            visit(property, cur[x] - guess);
            if let Some(wp) = &mut weighted {
                wp.update(x, y, cur[x]);
            }
        }
    }
}
