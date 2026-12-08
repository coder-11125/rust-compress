//! One frame: its sections decoded and its planes brought to full size, still in the coded colour space.

use super::colour::full_size;
use super::entropy::{Bits, corrupt};
use super::features::{Frame, Patches, References, upsample};
use super::header::{self, FrameHeader, ImageHeader};
use super::modular::{Channel, Model, Stream};
use super::noise::Noise;
use super::splines::Splines;
use super::{transform, vardct};
use rayon::prelude::*;
use rc_core::error::{Error, Result};

/// Where one group's part of a channel is.
struct Part {
    channel: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

/// The parts of the large channels that belong to the group at (`x0`, `y0`) of side `side`.
fn parts(full: &Stream, first: usize, x0: usize, y0: usize, side: usize, shifts: (i32, i32)) -> Vec<Part> {
    (first..full.channels.len())
        .filter_map(|channel| {
            let c = &full.channels[channel];
            let (hs, vs) = (c.hshift.clamp(0, 30) as u32, c.vshift.clamp(0, 30) as u32);
            let shift = hs.min(vs) as i32;
            if shift < shifts.0 || shift > shifts.1 {
                return None;
            }
            let (x, y) = (x0 >> hs, y0 >> vs);
            let (w, h) = ((side >> hs).min(c.w.saturating_sub(x)), (side >> vs).min(c.h.saturating_sub(y)));
            (w > 0 && h > 0).then_some(Part { channel, x, y, w, h })
        })
        .collect()
}

fn read_parts(
    br: &mut Bits,
    full: &Stream,
    parts: &[Part],
    id: usize,
    bits: u32,
    model: Option<&Model>,
) -> Result<Stream> {
    let channels = parts
        .iter()
        .map(|p| {
            let c = &full.channels[p.channel];
            Channel::shifted(p.w, p.h, c.hshift, c.vshift)
        })
        .collect();
    let mut stream = Stream::new(channels, bits);
    stream.decode(br, id, usize::MAX, model)?;
    br.check()?;
    stream.restore()?;
    Ok(stream)
}

fn place(full: &mut Stream, parts: &[Part], stream: &Stream) -> Result<()> {
    if stream.channels.len() != parts.len() {
        return Err(corrupt());
    }
    for (p, got) in parts.iter().zip(&stream.channels) {
        let to = &mut full.channels[p.channel];
        if (got.w, got.h) != (p.w, p.h) {
            return Err(corrupt());
        }
        for y in 0..p.h {
            to.data[(p.y + y) * to.w + p.x..][..p.w].copy_from_slice(&got.data[y * p.w..][..p.w]);
        }
    }
    Ok(())
}

fn section_of(data: &[u8], (offset, len): (usize, usize)) -> Result<&[u8]> {
    data.get(offset..).and_then(|d| d.get(..len)).ok_or_else(|| Error::invalid("truncated JPEG XL data"))
}

/// Decode the frame whose header `br` has just passed, and return how many bytes of `data` it took.
pub fn decode(
    data: &[u8],
    mut br: Bits,
    image: &ImageHeader,
    header: &FrameHeader,
    references: &References,
    low_frequencies: &[Option<Frame>; 4],
    frames_so_far: (u64, u64),
) -> Result<(Frame, usize)> {
    // The size on the canvas, and the size the samples are coded at.
    let shrink = 3 * header.dc_level as u32;
    let (up_w, up_h) = (header.width.div_ceil(1 << shrink), header.height.div_ceil(1 << shrink));
    let (w, h) = (up_w.div_ceil(header.upsampling), up_h.div_ceil(header.upsampling));
    if up_w as u64 * up_h as u64 > rc_core::image::max_pixels() || up_w > 1 << 24 || up_h > 1 << 24 {
        return Err(Error::unsupported("JPEG XL: image size"));
    }
    let dim = header.group_dim;
    let (across, down) = (w.div_ceil(dim), h.div_ceil(dim));
    let groups = across * down;
    let (lf_across, lf_down) = (w.div_ceil(8 * dim), h.div_ceil(8 * dim));
    let lf_groups = lf_across * lf_down;
    // A frame of one group and pass has everything in one section, read on from where the last part ended.
    let single = groups == 1 && header.passes == 1;
    let entries = if single { 1 } else { 2 + lf_groups + groups * header.passes };
    if entries > 1 << 16 {
        return Err(Error::unsupported("JPEG XL: image size"));
    }
    let sections = header::toc(&mut br, entries)?;
    let base = br.byte_pos();
    let tail = data.get(base..).unwrap_or_default();
    let section = |i: usize| section_of(tail, sections[i]);
    let total: usize = sections.iter().map(|&(o, l)| o + l).max().unwrap_or(0);

    let mut global = Bits::new(section(0)?);
    let vardct = header.vardct;
    let patches =
        if header.patches { Some(Patches::read(&mut global, w, h, image.extra.len(), references)?) } else { None };
    let splines = if header.splines { Some(Splines::read(&mut global, w * h)?) } else { None };
    let noise = header.noise.then(|| Noise::read(&mut global));
    let dc_quant = vardct::dc_quant(&mut global)?;
    let lossy = if vardct { Some(vardct::Global::read(&mut global, dc_quant)?) } else { None };

    // The Modular channels: colour (unless coded as coefficients), then the extra channels.
    let colours = if !vardct && image.gray && !image.xyb && !header.ycbcr { 1 } else { 3 };
    let modular_colours = if vardct { 0 } else { colours };
    let mut channels = Vec::new();
    for c in 0..modular_colours {
        let (hs, vs) = header.shifts[c];
        channels.push(Channel::shifted(w.div_ceil(1 << hs), h.div_ceil(1 << vs), hs as i32, vs as i32));
    }
    let extra_size = |u: usize| (up_w.div_ceil(u), up_h.div_ceil(u));
    for &u in &header.extra_upsampling {
        let (ew, eh) = extra_size(u);
        let shift = (u / header.upsampling).trailing_zeros() as i32;
        channels.push(Channel::shifted(ew, eh, shift, shift));
    }
    let count = channels.len();
    let model = if global.bool() {
        let limit = 1024usize.saturating_add(w * h * count.max(1) / 16);
        Some(Model::read(&mut global, limit)?)
    } else {
        None
    };
    let model = model.as_ref();
    let mut full = Stream::new(channels, image.depth.bits);
    full.decode(&mut global, 0, dim, model)?;
    global.check()?;
    // Channels too large for the global section are cut into groups.
    let first_large = full.first_large(dim);
    let large = first_large < full.channels.len();

    let (blocks_across, blocks_down) = if vardct { (w.div_ceil(8), h.div_ceil(8)) } else { (0, 0) };
    // Subsampled chroma needs the luma grid padded to a whole number of its blocks.
    let max_shift = |f: fn((usize, usize)) -> usize| header.shifts.iter().map(|&s| f(s)).max().unwrap_or(0);
    let (hs, vs) = (max_shift(|s| s.0), max_shift(|s| s.1));
    let padded = (blocks_across.div_ceil(1 << hs) << hs, blocks_down.div_ceil(1 << vs) << vs);
    let mut blocks = vardct::Blocks::new(padded.0, padded.1);
    let rect = |g: usize, across: usize, side: usize| {
        let (x, y) = (g % across * side, g / across * side);
        vardct::Rect { x, y, w: side.min(padded.0 - x), h: side.min(padded.1 - y) }
    };
    if vardct && header.use_dc_frame {
        let source = low_frequencies[header.dc_level].as_ref().ok_or_else(corrupt)?;
        if source.colours != 3 || (source.width, source.height) != (blocks_across, blocks_down) {
            return Err(corrupt());
        }
        for c in 0..3 {
            for y in 0..padded.1 {
                for x in 0..padded.0 {
                    let from = y.min(source.height - 1) * source.width + x.min(source.width - 1);
                    blocks.dc[c][y * padded.0 + x] = source.planes[c][from];
                }
            }
        }
    }

    // Low-frequency groups, in order.
    if vardct || large {
        for i in 0..lf_groups {
            let mut own;
            let br = if single {
                &mut global
            } else {
                own = Bits::new(section(1 + i)?);
                &mut own
            };
            let r = lossy.is_some().then(|| rect(i, lf_across, 256));
            if let (Some(g), Some(r), false) = (&lossy, r, header.use_dc_frame) {
                vardct::read_dc(br, g, header, &mut blocks, r, i, model)?;
            }
            // The channels of a single group were all read with the global section.
            if !single {
                let side = 8 * dim;
                let (x0, y0) = (i % lf_across * side, i / lf_across * side);
                let wanted = parts(&full, first_large, x0, y0, side, (3, i32::MAX));
                let stream = read_parts(br, &full, &wanted, 1 + lf_groups + i, image.depth.bits, model)?;
                place(&mut full, &wanted, &stream)?;
            }
            if let Some(r) = r {
                vardct::read_metadata(br, header, &mut blocks, r, 1 + 2 * lf_groups + i, model)?;
            }
            br.check()?;
        }
    }
    if let Some(g) = &lossy
        && header.smooth_dc
        && header.shifts == [(0, 0); 3]
    {
        vardct::finish_dc(g, &mut blocks);
    }
    let high = match &lossy {
        Some(g) => {
            let mut own;
            let br = if single {
                &mut global
            } else {
                own = Bits::new(section(1 + lf_groups)?);
                &mut own
            };
            Some(vardct::read_hf_global(br, g, &blocks, groups, lf_groups, header.passes, model)?)
        }
        None => None,
    };

    let bases = transform::Bases::new();
    let scales = vardct::Scales {
        x: 0.8f32.powf(header.x_qm_scale as f32 - 2.0),
        b: 0.8f32.powf(header.b_qm_scale as f32 - 2.0),
        bias: image.quant_bias,
    };
    type Group = (Option<[Vec<f32>; 3]>, Vec<(Vec<Part>, Stream)>);
    let group = |shared: Option<&mut Bits>, i: usize| -> Result<Group> {
        let r = lossy.is_some().then(|| rect(i, across, 32));
        let mut coefficients = r.map(|r| vardct::empty_coefficients(header, r));
        let mut modular = Vec::new();
        let mut shared = shared;
        for pass in 0..header.passes {
            let mut read = |br: &mut Bits| -> Result<()> {
                if let (Some(g), Some(hf), Some(r), Some(coefficients)) = (&lossy, &high, r, &mut coefficients) {
                    vardct::read_coefficients(br, g, hf, header, &blocks, r, pass, coefficients)?;
                }
                if large && !single {
                    let (x0, y0) = (i % across * dim, i / across * dim);
                    let wanted = parts(&full, first_large, x0, y0, dim, header.shift_bracket(pass));
                    let id = 1 + 3 * lf_groups + 17 + pass * groups + i;
                    let stream = read_parts(br, &full, &wanted, id, image.depth.bits, model)?;
                    modular.push((wanted, stream));
                }
                br.check()
            };
            match &mut shared {
                Some(br) => read(br)?,
                None => read(&mut Bits::new(section(2 + lf_groups + pass * groups + i)?))?,
            }
        }
        let samples = match (&lossy, &high, r, &coefficients) {
            (Some(g), Some(hf), Some(r), Some(c)) => {
                Some(vardct::reconstruct(g, hf, header, &blocks, r, &scales, &bases, c))
            }
            _ => None,
        };
        Ok((samples, modular))
    };
    let decoded: Vec<Group> = if single {
        vec![group(Some(&mut global), 0)?]
    } else if vardct || large {
        (0..groups).into_par_iter().map(|i| group(None, i)).collect::<Result<_>>()?
    } else {
        Vec::new()
    };

    let size = |c: usize| {
        let (hs, vs) = header.shifts[c];
        ((padded.0 >> hs) * 8, (padded.1 >> vs) * 8)
    };
    let mut samples: [Vec<f32>; 3] =
        std::array::from_fn(|c| if vardct { vec![0.0; size(c).0 * size(c).1] } else { Vec::new() });
    for (i, (part, modular)) in decoded.into_iter().enumerate() {
        if let Some(part) = part {
            let r = rect(i, across, 32);
            for (c, part) in part.iter().enumerate() {
                let (hs, vs) = header.shifts[c];
                let (pw, stride) = ((r.w >> hs) * 8, size(c).0);
                for (y, row) in part.chunks_exact(pw.max(1)).enumerate() {
                    let to = ((r.y >> vs) * 8 + y) * stride + (r.x >> hs) * 8;
                    samples[c][to..to + pw].copy_from_slice(row);
                }
            }
        }
        for (wanted, stream) in &modular {
            place(&mut full, wanted, stream)?;
        }
    }
    full.restore()?;
    let mut expected = (0..modular_colours)
        .map(|c| (w.div_ceil(1 << header.shifts[c].0), h.div_ceil(1 << header.shifts[c].1)))
        .chain(header.extra_upsampling.iter().map(|&u| extra_size(u)));
    if full.channels.len() != count || !full.channels.iter().all(|c| expected.next() == Some((c.w, c.h))) {
        return Err(corrupt());
    }

    // Colour planes at the coded size, every channel of the same size.
    let mut planes: Vec<Vec<f32>> = if vardct {
        (0..3).map(|c| full_size(&samples[c], size(c).0, header.shifts[c], w, h)).collect()
    } else if image.xyb {
        // Coded as Y, X and B minus Y, in steps of the low-frequency quantizer.
        let ints = |c: usize| full_size_ints(&full.channels[c], header.shifts[c], w, h);
        let (y, x, b) = (ints(0), ints(1), ints(2));
        vec![
            x.iter().map(|&v| v * dc_quant[0]).collect(),
            y.iter().map(|&v| v * dc_quant[1]).collect(),
            b.iter().zip(&y).map(|(&b, &y)| (b + y) * dc_quant[2]).collect(),
        ]
    } else {
        (0..colours)
            .map(|c| {
                let channel = &full.channels[c];
                let plane: Vec<f32> = channel.data.iter().map(|&v| image.depth.sample(v)).collect();
                let mut plane = if header.shifts[c] == (0, 0) {
                    plane
                } else {
                    full_size(&plane, channel.w, header.shifts[c], w, h)
                };
                // Chroma is centred on zero, as it is in lossy frames.
                let centre = if header.ycbcr && c == 1 { 128.0 / 255.0 } else { 0.0 };
                plane.iter_mut().for_each(|v| *v -= centre);
                plane
            })
            .collect()
    };

    let sigma;
    let sigma_across;
    if let Some(g) = &lossy {
        sigma = vardct::sigmas(g, &header.filter, &blocks);
        sigma_across = blocks.width;
    } else {
        sigma_across = w.div_ceil(8);
        sigma = vec![-1.171_572_9 / header.filter.modular_sigma; sigma_across * h.div_ceil(8)];
    }
    header.filter.apply(&mut planes, w, h, &sigma, sigma_across);

    // Extra channels, at the size they were coded.
    let mut extras: Vec<Vec<f32>> = image
        .extra
        .iter()
        .zip(&full.channels[modular_colours..])
        .map(|(e, c)| c.data.iter().map(|&v| e.depth.sample(v)).collect())
        .collect();
    let enlarge = |plane: &[f32], from_w: usize, factor: usize, to_w: usize, to_h: usize| {
        upsample(plane, from_w, factor, &image.upsampling[factor.trailing_zeros() as usize - 1], to_w, to_h)
    };
    // Extra channels that are coded smaller than colour are enlarged first, so that patches see equal sizes.
    let together = header.extra_upsampling.iter().all(|&u| u == header.upsampling);
    if !together {
        for (plane, &u) in extras.iter_mut().zip(&header.extra_upsampling) {
            if u != 1 {
                *plane = enlarge(plane, extra_size(u).0, u, up_w, up_h);
            }
        }
        if header.upsampling != 1 && (patches.is_some() || !extras.is_empty()) {
            return Err(header::unsupported("extra channels and colour upsampled differently"));
        }
    }
    planes.append(&mut extras);
    let mut frame = Frame { width: w, height: h, colours, planes };
    if let Some(patches) = &patches {
        patches.apply(&mut frame, &image.extra, references)?;
    }
    let correlation = lossy.as_ref().map_or((0.0, 1.0), vardct::Global::correlation);
    if let Some(splines) = &splines {
        splines.draw(&mut frame, correlation)?;
    }
    if header.upsampling != 1 {
        for plane in &mut frame.planes {
            *plane = enlarge(plane, w, header.upsampling, up_w, up_h);
        }
        (frame.width, frame.height) = (up_w, up_h);
    }
    if let Some(noise) = &noise {
        noise.add(&mut frame, frames_so_far, header.group_dim, correlation)?;
    }
    Ok((frame, base + total))
}

/// A Modular colour channel as floats at the frame's size.
fn full_size_ints(channel: &Channel, shifts: (usize, usize), w: usize, h: usize) -> Vec<f32> {
    let plane: Vec<f32> = channel.data.iter().map(|&v| v as f32).collect();
    if shifts == (0, 0) { plane } else { full_size(&plane, channel.w, shifts, w, h) }
}
