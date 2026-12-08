//! Splines: thin curves painted over a frame, with colour and width varying along them.

use super::entropy::{Bits, Code, Reader, corrupt};
use super::features::Frame;
use rc_core::error::Result;

/// Coordinates stay well inside what `f32` holds exactly.
const FARTHEST: i64 = 1 << 23;
const WEIGHTS: [f32; 4] = [0.0042, 0.075, 0.07, 0.3333];

struct Spline {
    points: Vec<(i64, i64)>,
    /// Cosine series along the curve for X, Y, B and the width.
    series: [[i32; 32]; 4],
}

pub struct Splines {
    adjustment: i32,
    splines: Vec<Spline>,
}

fn signed(v: u32) -> i64 {
    i64::from(v >> 1) ^ -i64::from(v & 1)
}

impl Splines {
    pub fn read(br: &mut Bits, pixels: usize) -> Result<Splines> {
        let code = Code::read(br, 6)?;
        let mut reader = Reader::new(&code, br, 0);
        let limit = (pixels / 2).min(1 << 20);
        let count = reader.get(br, 2) as usize + 1;
        if count > limit {
            return Err(corrupt());
        }
        let mut starts = Vec::with_capacity(count);
        let mut last = (0i64, 0i64);
        for i in 0..count {
            br.check()?;
            let (x, y) = (reader.get(br, 1), reader.get(br, 1));
            last = if i == 0 { (i64::from(x), i64::from(y)) } else { (last.0 + signed(x), last.1 + signed(y)) };
            if last.0.abs() >= FARTHEST || last.1.abs() >= FARTHEST {
                return Err(corrupt());
            }
            starts.push(last);
        }
        let adjustment = signed(reader.get(br, 0)) as i32;
        let mut total = count;
        let mut splines = Vec::with_capacity(count);
        for start in starts {
            let more = reader.get(br, 3) as usize;
            total = total.saturating_add(more);
            br.check()?;
            if total > limit {
                return Err(corrupt());
            }
            // Control points are stored as second differences.
            let mut points = vec![start];
            let (mut at, mut step) = (start, (0i64, 0i64));
            for _ in 0..more {
                step.0 += signed(reader.get(br, 4));
                step.1 += signed(reader.get(br, 4));
                at = (at.0 + step.0, at.1 + step.1);
                let outside = |v: i64| v.abs() >= FARTHEST;
                // Two equal neighbours leave the curve without a direction.
                if outside(step.0) || outside(step.1) || outside(at.0) || outside(at.1) || step == (0, 0) {
                    return Err(corrupt());
                }
                points.push(at);
            }
            let mut series = [[0; 32]; 4];
            for v in series.iter_mut().flatten() {
                *v = signed(reader.get(br, 5)) as i32;
            }
            splines.push(Spline { points, series });
        }
        reader.finish()?;
        Ok(Splines { adjustment, splines })
    }

    /// Add the curves to the first three planes. `correlation` is how much of Y goes into X and B.
    pub fn draw(&self, frame: &mut Frame, correlation: (f32, f32)) -> Result<()> {
        if frame.colours != 3 {
            return Err(corrupt());
        }
        let scale = if self.adjustment >= 0 {
            1.0 / (1.0 + 0.125 * self.adjustment as f32)
        } else {
            1.0 - 0.125 * self.adjustment as f32
        };
        // Damaged files must not ask for endless drawing.
        let mut budget = 64 * (frame.width * frame.height) as u64 + (1 << 24);
        for spline in &self.splines {
            let length: i64 = spline.points.windows(2).map(|p| (p[1].0 - p[0].0).abs() + (p[1].1 - p[0].1).abs()).sum();
            budget = budget.checked_sub(length as u64 * 4).ok_or_else(corrupt)?;
            let mut series = [[0.0f32; 32]; 4];
            for (k, (out, stored)) in series.iter_mut().zip(&spline.series).enumerate() {
                for (i, (o, &v)) in out.iter_mut().zip(stored).enumerate() {
                    let first = if i == 0 { std::f32::consts::FRAC_1_SQRT_2 } else { 1.0 };
                    *o = v as f32 * first * WEIGHTS[k] * scale;
                }
            }
            for i in 0..32 {
                series[0][i] += correlation.0 * series[1][i];
                series[2][i] += correlation.1 * series[1][i];
            }
            let (points, last) = evenly_spaced(&curve(&spline.points));
            let length = points.len() as f32 - 2.0 + last;
            if length <= 0.0 {
                continue;
            }
            for (i, &centre) in points.iter().enumerate() {
                let t = 31.0 * (i as f32 / length).min(1.0);
                let value = |series: &[f32; 32]| -> f32 {
                    let term = |(k, &c): (usize, &f32)| c * (std::f32::consts::PI / 32.0 * k as f32 * (t + 0.5)).cos();
                    std::f32::consts::SQRT_2 * series.iter().enumerate().map(term).sum::<f32>()
                };
                let colour = [value(&series[0]), value(&series[1]), value(&series[2])];
                let multiplier = if i + 1 == points.len() { last } else { 1.0 };
                dot(frame, centre, colour, value(&series[3]), multiplier, &mut budget)?;
            }
        }
        Ok(())
    }
}

/// A centripetal Catmull-Rom curve through the control points, 16 samples a segment.
fn curve(control: &[(i64, i64)]) -> Vec<(f32, f32)> {
    let mut p: Vec<(f32, f32)> = control.iter().map(|&(x, y)| (x as f32, y as f32)).collect();
    if p.len() == 1 {
        return p;
    }
    let beyond = |a: (f32, f32), b: (f32, f32)| (2.0 * a.0 - b.0, 2.0 * a.1 - b.1);
    p.insert(0, beyond(p[0], p[1]));
    p.push(beyond(p[p.len() - 1], p[p.len() - 2]));
    let lerp = |a: (f32, f32), b: (f32, f32), t: f32| (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1));
    let mut out = Vec::new();
    for s in p.windows(4) {
        out.push(s[1]);
        let d: [f32; 3] = std::array::from_fn(|k| (s[k + 1].0 - s[k].0).hypot(s[k + 1].1 - s[k].1).sqrt());
        let t = [0.0, d[0], d[0] + d[1], d[0] + d[1] + d[2]];
        for i in 1..16 {
            let at = d[0] + i as f32 / 16.0 * d[1];
            let a: [(f32, f32); 3] = std::array::from_fn(|k| lerp(s[k], s[k + 1], (at - t[k]) / d[k]));
            let b: [(f32, f32); 2] = std::array::from_fn(|k| lerp(a[k], a[k + 1], (at - t[k]) / (d[k] + d[k + 1])));
            out.push(lerp(b[0], b[1], (at - t[1]) / d[1]));
        }
    }
    out.push(p[p.len() - 2]);
    out
}

/// Points one unit of arc apart along the curve, and how far the last is from the one before.
fn evenly_spaced(points: &[(f32, f32)]) -> (Vec<(f32, f32)>, f32) {
    let mut current = points[0];
    let mut out = vec![current];
    let mut next = 0;
    loop {
        let (mut previous, mut travelled) = (current, 0.0f32);
        loop {
            let Some(&to) = points.get(next) else {
                out.push(previous);
                return (out, travelled);
            };
            let distance = (to.0 - previous.0).hypot(to.1 - previous.1);
            if travelled + distance >= 1.0 {
                let t = (1.0 - travelled) / distance;
                current = (previous.0 + t * (to.0 - previous.0), previous.1 + t * (to.1 - previous.1));
                out.push(current);
                break;
            }
            travelled += distance;
            previous = to;
            next += 1;
        }
    }
}

/// The error function, closely enough.
fn erf(x: f32) -> f32 {
    let a = x.abs();
    let d = (((a * 7.773_944e-2 + 2.052_600_2e-4) * a + 2.321_202e-1) * a + 2.778_208e-1) * a + 1.0;
    let inverse = 1.0 / (d * d);
    let value = 1.0 - inverse * inverse;
    if x <= 0.0 { -value } else { value }
}

/// A Gaussian dot of width `sigma` at `centre`.
fn dot(
    frame: &mut Frame,
    centre: (f32, f32),
    colour: [f32; 3],
    sigma: f32,
    multiplier: f32,
    budget: &mut u64,
) -> Result<()> {
    if !(sigma.is_finite() && sigma != 0.0 && (1.0 / sigma).is_finite() && multiplier.is_finite()) {
        return Ok(());
    }
    let strongest = colour.iter().fold(0.01f32, |m, c| m.max((c * multiplier).abs()));
    let reach = (-2.0 * sigma * sigma * (0.1f32.ln() * 5.0 - strongest.ln())).sqrt();
    let range = |c: f32, n: usize| {
        let from = (c - reach).round().max(0.0) as usize;
        let to = ((c + reach).round() + 1.0).clamp(0.0, n as f32) as usize;
        from..to.max(from)
    };
    let (columns, rows) = (range(centre.0, frame.width), range(centre.1, frame.height));
    *budget = budget.checked_sub((columns.len() * rows.len()) as u64 + 1).ok_or_else(corrupt)?;
    for y in rows {
        for x in columns.clone() {
            let distance = (x as f32 - centre.0).hypot(y as f32 - centre.1);
            let near = |sign: f32| erf((distance * 0.5 + sign * 0.353_553_4) / sigma);
            let across = near(1.0) - near(-1.0);
            let intensity = 0.25 * sigma * multiplier * across * across;
            for (plane, c) in frame.planes.iter_mut().zip(colour) {
                plane[y * frame.width + x] += c * intensity;
            }
        }
    }
    Ok(())
}
