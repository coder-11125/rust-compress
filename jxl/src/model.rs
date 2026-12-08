//! Choosing, per channel, the predictor and whether to split its residuals into contexts.

use crate::entropy::{ALPHABET, Tree, tokenize};
use crate::predict::{Predictor, residuals};
use rayon::prelude::*;

/// Context boundaries on the property, for 8-bit samples.
const THRESHOLDS: [i32; 15] = [-127, -63, -31, -15, -7, -3, -1, 0, 1, 3, 7, 15, 31, 63, 127];
const BUCKETS: usize = THRESHOLDS.len() + 1;

type Histograms = Vec<[u32; ALPHABET]>;
/// A group's origin and size in the image.
pub type Rect = ((usize, usize), (usize, usize));

pub struct Channel {
    pub predictor: Predictor,
    thresholds: Vec<i32>,
    histograms: Histograms,
}

impl Channel {
    /// The number of thresholds below `property`.
    pub fn bucket(&self, property: i32) -> usize {
        self.thresholds.partition_point(|&t| t < property)
    }
}

pub struct Model(Vec<Channel>);

/// Estimated size in bits of coding the symbols of `h` with their own code, including the code's description.
fn cost(h: &[u32; ALPHABET]) -> f64 {
    let total: u64 = h.iter().map(|&n| u64::from(n)).sum();
    if total == 0 {
        return 0.0;
    }
    let entropy: f64 = h.iter().filter(|&&n| n > 0).map(|&n| f64::from(n) * (total as f64 / f64::from(n)).log2()).sum();
    let used = h.iter().rposition(|&n| n > 0).map_or(0, |i| i + 1);
    entropy + 60.0 + 4.0 * used as f64
}

impl Model {
    pub fn choose(planes: &[Vec<i32>], stride: usize, rects: &[Rect], depth: u8) -> Model {
        let scale = if depth == 8 { 1 } else { 256 };
        let thresholds: Vec<i32> = THRESHOLDS.iter().map(|&t| t * scale).collect();
        let channels = planes.iter().map(|plane| {
            let mut best: Option<(f64, Channel)> = None;
            for predictor in [Predictor::Gradient, Predictor::Weighted] {
                // The weighted predictor's error property is in eighths of a sample.
                let ts: Vec<i32> = match predictor {
                    Predictor::Gradient => thresholds.clone(),
                    Predictor::Weighted => thresholds.iter().map(|&t| t * 4).collect(),
                };
                let split = Channel { predictor, thresholds: ts, histograms: Vec::new() };
                // Histograms of the symbols; the raw extra bits cost the same however they are split.
                let (histograms, extra) = rects
                    .par_iter()
                    .map(|&(origin, size)| {
                        let mut h = vec![[0u32; ALPHABET]; BUCKETS];
                        let mut extra = 0u64;
                        residuals(predictor, plane, stride, origin, size, |property, r| {
                            let t = tokenize(((r << 1) ^ (r >> 31)) as u32);
                            h[split.bucket(property)][t.symbol()] += 1;
                            extra += u64::from(t.extra_bits());
                        });
                        (h, extra)
                    })
                    .reduce(
                        || (vec![[0; ALPHABET]; BUCKETS], 0),
                        |(mut a, x), (b, y)| {
                            for (a, b) in a.iter_mut().zip(b) {
                                a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                            }
                            (a, x + y)
                        },
                    );
                let mut whole = [0u32; ALPHABET];
                for h in &histograms {
                    whole.iter_mut().zip(h).for_each(|(a, b)| *a += b);
                }
                let split_cost = histograms.iter().map(cost).sum::<f64>() + extra as f64;
                let whole_cost = cost(&whole) + extra as f64;
                let candidate = if split_cost < whole_cost {
                    (split_cost, Channel { histograms, ..split })
                } else {
                    (whole_cost, Channel { predictor, thresholds: Vec::new(), histograms: vec![whole] })
                };
                if best.as_ref().is_none_or(|b| candidate.0 < b.0) {
                    best = Some(candidate);
                }
            }
            best.expect("two predictors were tried").1
        });
        Model(channels.collect())
    }

    pub fn channel(&self, c: usize) -> &Channel {
        &self.0[c]
    }

    /// Leaf ids number the (channel, bucket) pairs consecutively.
    fn first_id(&self, c: usize) -> usize {
        self.0[..c].iter().map(|c| c.histograms.len()).sum()
    }

    /// Split on the channel number, then on each channel's property.
    pub fn tree(&self) -> Tree {
        self.channels_tree(0, self.0.len())
    }

    fn channels_tree(&self, lo: usize, hi: usize) -> Tree {
        if hi - lo == 1 {
            return self.bucket_tree(lo, 0, self.0[lo].histograms.len());
        }
        let mid = (lo + hi) / 2;
        Tree::Split {
            property: 0,
            value: mid as i32 - 1,
            above: Box::new(self.channels_tree(mid, hi)),
            rest: Box::new(self.channels_tree(lo, mid)),
        }
    }

    fn bucket_tree(&self, c: usize, lo: usize, hi: usize) -> Tree {
        let channel = &self.0[c];
        if hi - lo == 1 {
            return Tree::Leaf { predictor: channel.predictor as u32, id: self.first_id(c) + lo };
        }
        let mid = (lo + hi) / 2;
        Tree::Split {
            property: channel.predictor.property(),
            value: channel.thresholds[mid - 1],
            above: Box::new(self.bucket_tree(c, mid, hi)),
            rest: Box::new(self.bucket_tree(c, lo, mid)),
        }
    }

    /// The histograms in context order, which is the order the leaves were written in.
    pub fn histograms(&self, order: &[usize]) -> Vec<[u32; ALPHABET]> {
        let all: Vec<&[u32; ALPHABET]> = self.0.iter().flat_map(|c| &c.histograms).collect();
        order.iter().map(|&id| *all[id]).collect()
    }

    /// For each channel and bucket, its context number.
    pub fn contexts(&self, order: &[usize]) -> Vec<Vec<usize>> {
        let mut context = vec![0; order.len()];
        for (ctx, &id) in order.iter().enumerate() {
            context[id] = ctx;
        }
        (0..self.0.len()).map(|c| context[self.first_id(c)..][..self.0[c].histograms.len()].to_vec()).collect()
    }
}
