//! Deblocking: a decoder-side filter that smooths the steps at 8x8 block edges
//! (added 2026-11-13; modern codecs have similar in-decoder filters).
//!
//! At every block edge it looks at two pixels on each side, p1 p0 | q0 q1. The edge is
//! only smoothed when the step |p0 - q0| is small enough to be a coding artefact and both
//! sides are smooth; a bigger step is taken for a real edge in the photo and left alone.
//! "Small enough" scales with the quantizer step of the two blocks (coarsely coded blocks
//! get a stronger filter, finely coded ones almost none) and with a per-image level
//! 0..15 that the encoder picks (0 = off) and writes into the file header.
//!
//! Encoder and decoder run exactly this code on the same numbers, so the decoded image is
//! bit-identical to what the encoder measured.

/// Smooths one edge: v[a] v[b] | v[c] v[e] = p1 p0 | q0 q1.
#[inline]
fn edge(v: &mut [f32], a: usize, b: usize, c: usize, e: usize, thr: f32) {
    let (p1, p0, q0, q1) = (v[a], v[b], v[c], v[e]);
    let half = 0.5 * thr;
    if (p0 - q0).abs() < thr && (p1 - p0).abs() < half && (q1 - q0).abs() < half {
        let d = (((q0 - p0) * 4.0 + (p1 - q1)) * 0.125).clamp(-half, half);
        v[b] = p0 + d;
        v[c] = q0 - d;
        v[a] = p1 + 0.5 * d;
        v[e] = q1 - 0.5 * d;
    }
}

/// Long version for the edge between two big blocks (AIQ4 with EPF): turns the step into a
/// linear ramp over `len` pixels on each side (8 between 16x16 blocks, 16 between 32x32), when
/// the step is artefact-sized and both sides are flat over that length. `at(i)` is the index
/// of the i-th pixel counted from the edge: i = 0 is the first pixel of the q side, -1 the
/// last of the p side.
/// The step may be 4x the normal threshold: between two blocks that are flat over the whole
/// ramp length, a medium step is almost always a smooth gradient that the big blocks could
/// not keep (sharp edges are coded with 8x8 blocks), and the flatness test still has the
/// normal threshold.
#[inline]
fn long_edge(v: &mut [f32], at: impl Fn(isize) -> usize, len: usize, thr: f32) {
    let l = len as isize;
    let (p0, q0) = (v[at(-1)], v[at(0)]);
    let (pl, ql) = (v[at(-l)], v[at(l - 1)]);
    let s = q0 - p0;
    if s.abs() < 4.0 * thr && (pl - p0).abs() < thr && (ql - q0).abs() < thr {
        // both sides meet at the middle value; the correction fades out over len pixels
        let half = 0.5 * s;
        for i in 0..len {
            let f = (len - i) as f32 / (len as f32 + 1.0);
            let pi = at(-1 - i as isize);
            let qi = at(i as isize);
            v[pi] += half * f;
            v[qi] -= half * f;
        }
    }
}

/// Threshold factor (times the quantizer step) of a level: geometric, x sqrt(2) per level,
/// from ~0.022 (level 1) through 0.25 (level 8) and 1 (level 12) to ~2.8 (level 15).
#[inline]
pub fn strength(level: u8) -> f32 {
    2f32.powf((level.min(15) as f32 - 6.0) * 0.5) / 8.0
}

/// Filters a plane in place. `d` holds `bh` block rows of width `w = bw * 8`; `q[i]` is
/// the quantizer step of block i (raster order). Vertical edges first, then horizontal.
/// `unit[i]` = size class of block i: 0 = 8x8, 1 = part of a 16x16 block, 2 = part of a
/// 32x32 block (the edges inside a big block are not block edges);
/// `by0` = image block row of the first row in `d` (for a strip of the plane).
pub fn filter(d: &mut [f32], w: usize, bw: usize, bh: usize, q: &[f32], level: u8, unit: &[u8], by0: usize) {
    filter_ext(d, w, bw, bh, q, level, unit, by0, false)
}

/// `filter` with `long`: edges between two big blocks get the long ramp (`long_edge`,
/// AIQ4 files with the edge-preserving filter); otherwise exactly `filter`.
pub fn filter_ext(d: &mut [f32], w: usize, bw: usize, bh: usize, q: &[f32], level: u8, unit: &[u8], by0: usize, long: bool) {
    if level == 0 || bw * bh == 0 {
        return;
    }
    // ramp length for an edge between blocks of size classes a and b (0 = normal edge)
    // (half the smaller block: flat big blocks are joined centre to centre by a linear ramp)
    let ramp = |a: u8, b: u8| if !long { 0 } else { match a.min(b) { 1 => 8usize, 2 => 16, _ => 0 } };
    let k = strength(level);
    // inside one big block: same size class on both sides and the edge is not on that
    // size's grid (big blocks are aligned to multiples of their size)
    let inside = |a: u8, b: u8, pos: usize| a == b && ((a == 1 && pos % 2 == 1) || (a == 2 && pos % 4 != 0));
    let inner_v = |i: usize, bx: usize| inside(unit[i - 1], unit[i], bx);
    let inner_h = |i: usize, by: usize| inside(unit[i - bw], unit[i], by0 + by);
    {
        use rayon::prelude::*;
        d[..bh * 8 * w].par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            let r0 = (y / 8) * bw;
            for bx in 1..bw {
                if inner_v(r0 + bx, bx) {
                    continue;
                }
                let thr = k * 0.5 * (q[r0 + bx - 1] + q[r0 + bx]);
                let x = bx * 8;
                match ramp(unit[r0 + bx - 1], unit[r0 + bx]).min(x).min(w - x) {
                    0 | 1 => edge(row, x - 2, x - 1, x, x + 1, thr),
                    len => long_edge(row, |i| (x as isize + i) as usize, len, thr),
                }
            }
        });
    }
    for by in 1..bh {
        let y = by * 8;
        for x in 0..bw * 8 {
            let bx = x / 8;
            let i = by * bw + bx;
            if inner_h(i, by) {
                continue;
            }
            let thr = k * 0.5 * (q[i - bw] + q[i]);
            match ramp(unit[i - bw], unit[i]).min(y).min(bh * 8 - y) {
                0 | 1 => edge(d, (y - 2) * w + x, (y - 1) * w + x, y * w + x, (y + 1) * w + x, thr),
                len => long_edge(d, |r| ((y as isize + r) as usize) * w + x, len, thr),
            }
        }
    }
}

/// Picks the level (0..15) that brings `rec` closest to `orig` (sum of squared errors over
/// all given planes). To stay cheap it filters a sample of horizontal strips (two block rows
/// each, about 32 strips per plane) instead of whole planes. Every plane is
/// (original, reconstruction, blocks per row, block rows, step per block, block size map).
pub fn choose_level(planes: &[(&crate::color::Plane, &crate::color::Plane, usize, usize, &[f32], &[u8])]) -> u8 {
    choose_level_ext(planes, false)
}

/// `choose_level` for `filter_ext` with `long`.
pub fn choose_level_ext(planes: &[(&crate::color::Plane, &crate::color::Plane, usize, usize, &[f32], &[u8])], long: bool) -> u8 {
    use rayon::prelude::*;
    let sse = |level: u8| -> f64 {
        let mut tot = 0f64;
        for &(orig, rec, bw, bh, q, big) in planes {
            if bh < 2 {
                continue;
            }
            let w = rec.w;
            // strip = `half` block rows on each side of a sampled edge (2 for the long ramps)
            let half = if long { 2 } else { 1 };
            if bh < 2 * half {
                continue;
            }
            let stride = (bh / 32).max(2 * half);
            let mut buf = vec![0f32; 16 * half * w];
            for by in (half..=bh - half).step_by(stride) {
                // block rows by-half .. by+half
                let y0 = (by - half) * 8;
                buf.copy_from_slice(&rec.d[y0 * w..(y0 + 16 * half) * w]);
                let rows = (by - half) * bw..(by + half) * bw;
                filter_ext(&mut buf, w, bw, 2 * half, &q[rows.clone()], level, &big[rows], by - half, long);
                // rows around the middle edge
                let mid = 8 * half;
                for r in mid - 2..mid + 6 {
                    let y = y0 + r;
                    if y >= orig.h {
                        break;
                    }
                    for x in 0..orig.w {
                        let e = orig.d[y * orig.w + x] as f64 - buf[r * w + x].clamp(0.0, 255.0) as f64;
                        tot += e * e;
                    }
                }
            }
        }
        tot
    };
    let scores: Vec<(u8, f64)> = (0..16u8).into_par_iter().map(|l| (l, sse(l))).collect();
    // lowest error; ties go to the weaker filter
    scores.iter().fold((0u8, f64::MAX), |b, &(l, s)| if s < b.1 { (l, s) } else { b }).0
}

// ---------------------------------------------------------------- edge-preserving filter (AIQ4)
//
// The deblocking filter above only touches the two pixels next to a block edge, and only
// between smooth sides. At low quality, big blocks also leave patterns *inside* the block
// (a few DCT waves imitating grain) and steps between grainy blocks. This second filter
// works on every pixel: it averages a pixel with those of its 8 neighbours whose small
// cross-shaped patch looks alike (mean absolute difference below a threshold), so coding
// noise is smoothed while real edges (very different patches) are left alone. The
// threshold scales with the quantizer step of the pixel's block and a per-image level
// 0..15 (0 = off) that the encoder picks and stores (AIQ4 flags bit 7). Same idea as the
// edge-preserving filters of modern codecs.

/// Threshold factor (times the quantizer step) of an EPF level: x sqrt(2) per level,
/// level 6 = 1/16 of the step, level 10 = 1/4, level 14 = 1, level 15 ~ 1.4.
#[inline]
pub fn epf_strength(level: u8) -> f32 {
    if level == 0 {
        0.0
    } else {
        2f32.powf((level.min(15) as f32 - 6.0) * 0.5) / 16.0
    }
}

/// Filters rows y0..y1 of `src` (width w, height h, blocks per row bw, step per block q)
/// into `out` (the same rows, row-major, width w). Reads `src` only, so any subset of rows
/// gives exactly the rows of the full-plane result.
pub fn epf_rows(src: &[f32], w: usize, h: usize, bw: usize, q: &[f32], level: u8, y0: usize, y1: usize, out: &mut [f32]) {
    use rayon::prelude::*;
    let k = epf_strength(level);
    const NB: [(isize, isize); 8] = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)];
    const PATCH: [(isize, isize); 5] = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)];
    let (wi, hi) = (w as isize, h as isize);
    let at = |x: isize, y: isize| src[(y.clamp(0, hi - 1) * wi + x.clamp(0, wi - 1)) as usize];
    // neighbour and patch offsets as flat index steps, for the fast path away from borders
    let wo = w as isize;
    let nbo: [isize; 8] = NB.map(|(dx, dy)| dy * wo + dx);
    let po: [isize; 5] = PATCH.map(|(ox, oy)| oy * wo + ox);
    out[..(y1 - y0) * w].par_chunks_mut(w).enumerate().for_each(|(r, row)| {
        let y = (y0 + r) as isize;
        let qrow = &q[(y as usize / 8) * bw..];
        let inner_y = y >= 2 && y < hi - 2;
        for x in 0..w {
            let xi = x as isize;
            let i = y * wo + xi;
            let c = src[i as usize];
            let tau = k * qrow[x / 8];
            if tau <= 0.0 {
                row[x] = c;
                continue;
            }
            let inv = 1.0 / (tau * PATCH.len() as f32);
            let (mut sum, mut wsum) = (c, 1.0f32);
            if inner_y && xi >= 2 && xi < wi - 2 {
                // fast path: every pixel read is inside the plane
                for &nb in nbo.iter() {
                    let mut dist = 0.0;
                    for &o in po.iter() {
                        dist += (src[(i + nb + o) as usize] - src[(i + o) as usize]).abs();
                    }
                    let wgt = 1.0 - dist * inv;
                    if wgt > 0.0 {
                        sum += wgt * src[(i + nb) as usize];
                        wsum += wgt;
                    }
                }
            } else {
                for &(dx, dy) in NB.iter() {
                    let mut dist = 0.0;
                    for &(ox, oy) in PATCH.iter() {
                        dist += (at(xi + dx + ox, y + dy + oy) - at(xi + ox, y + oy)).abs();
                    }
                    let wgt = 1.0 - dist * inv;
                    if wgt > 0.0 {
                        sum += wgt * at(xi + dx, y + dy);
                        wsum += wgt;
                    }
                }
            }
            row[x] = sum / wsum;
        }
    });
}

/// Filters a whole plane in place (data `d`, width w, height h).
pub fn epf(d: &mut Vec<f32>, w: usize, h: usize, bw: usize, q: &[f32], level: u8) {
    if level == 0 {
        return;
    }
    let mut out = vec![0f32; w * h];
    epf_rows(d, w, h, bw, q, level, 0, h, &mut out);
    *d = out;
}

/// Picks the EPF level (0..15) with the lowest squared error against the original, on a
/// sample of 8-row bands (at most 24 per plane, at most every 4th band), trying a coarse set
/// of levels first and then the neighbours of the best one. Planes: (original,
/// reconstruction, blocks per row, step per block).
pub fn epf_choose(planes: &[(&crate::color::Plane, &crate::color::Plane, usize, &[f32])]) -> u8 {
    use rayon::prelude::*;
    let sse = |level: u8| -> f64 {
        let mut tot = 0f64;
        for &(orig, rec, bw, q) in planes {
            let (w, h) = (rec.w, rec.h);
            let stride = ((h / 8) / 24).max(4) * 8;
            let mut buf = vec![0f32; 8 * w];
            let mut y0 = 0;
            while y0 + 8 <= h.min(orig.h) {
                epf_rows(&rec.d, w, h, bw, q, level, y0, y0 + 8, &mut buf);
                for r in 0..8 {
                    for x in 0..orig.w {
                        let e = orig.d[(y0 + r) * orig.w + x] as f64 - buf[r * w + x].clamp(0.0, 255.0) as f64;
                        tot += e * e;
                    }
                }
                y0 += stride;
            }
        }
        tot
    };
    let best = |cands: &[u8]| -> (u8, f64) {
        let s: Vec<(u8, f64)> = cands.par_iter().map(|&l| (l, sse(l))).collect();
        s.iter().fold((0u8, f64::MAX), |b, &(l, v)| if v < b.1 { (l, v) } else { b })
    };
    let (c, cs) = best(&[0, 3, 6, 9, 12, 15]);
    let near: Vec<u8> = [c.saturating_sub(1), (c + 1).min(15)].into_iter().filter(|&l| l != c).collect();
    let (n, ns) = best(&near);
    if ns < cs { n } else { c }
}

#[cfg(test)]
mod tests {
    #[test]
    fn epf_smooths_noise_but_keeps_an_edge() {
        use super::epf;
        // 16x8 plane: left half ~100 with +-2 noise, right half 200 (a real edge)
        let (w, h) = (16usize, 8usize);
        let mut d: Vec<f32> = (0..w * h).map(|i| if i % w < 8 { 100.0 + if (i * 7) % 3 == 0 { 2.0 } else { -2.0 } } else { 200.0 }).collect();
        let before = d.clone();
        epf(&mut d, w, h, 2, &[40.0, 40.0], 14);
        let var = |v: &[f32]| { let s: Vec<f32> = (0..h).flat_map(|y| (1..6).map(move |x| y * w + x)).map(|i| v[i]).collect(); let m = s.iter().sum::<f32>() / s.len() as f32; s.iter().map(|x| (x - m) * (x - m)).sum::<f32>() };
        assert!(var(&d) < var(&before) * 0.7, "noise should shrink");
        assert!((d[w + 7] - before[w + 7]).abs() < 3.0 && (d[w + 8] - 200.0).abs() < 3.0, "edge stays");
    }
}

#[cfg(test)]
mod tests_deblock {
    use super::*;

    #[test]
    fn smooths_a_small_step_but_keeps_a_real_edge() {
        // two blocks side by side, one row: left = 100, right = 104 (artefact-sized step)
        let (bw, bh, w) = (2usize, 1usize, 16usize);
        let mut d = vec![0f32; w * 8];
        for y in 0..8 {
            for x in 0..16 {
                d[y * w + x] = if x < 8 { 100.0 } else { 104.0 };
            }
        }
        let q = vec![40.0f32; bw * bh];
        let nobig = vec![0u8; bw * bh];
        let mut s = d.clone();
        filter(&mut s, w, bw, bh, &q, 6, &nobig, 0);
        assert!((s[8] - s[7]).abs() < 4.0, "step should shrink");
        // a real edge (100 -> 200) stays (level 12: threshold = 1 x step = 40)
        let mut e = d.clone();
        for y in 0..8 {
            for x in 8..16 {
                e[y * w + x] = 200.0;
            }
        }
        let before = e.clone();
        filter(&mut e, w, bw, bh, &q, 12, &nobig, 0);
        assert_eq!(e, before);
        // level 0 does nothing
        let mut z = d.clone();
        filter(&mut z, w, bw, bh, &q, 0, &nobig, 0);
        assert_eq!(z, d);
        // the edge inside a 16x16 block is left alone
        let mut g = d.clone();
        filter(&mut g, w, bw, bh, &q, 6, &[1, 1], 0);
        assert_eq!(g, d);
        // ... and inside a 32x32 block (edge at bx = 1, not on the 4-block grid)
        let mut h = d.clone();
        filter(&mut h, w, bw, bh, &q, 6, &[2, 2], 0);
        assert_eq!(h, d);
    }
}
