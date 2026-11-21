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

/// Threshold factor (times the quantizer step) of a level: geometric, x sqrt(2) per level,
/// from ~0.022 (level 1) through 0.25 (level 8) and 1 (level 12) to ~2.8 (level 15).
#[inline]
pub fn strength(level: u8) -> f32 {
    2f32.powf((level.min(15) as f32 - 6.0) * 0.5) / 8.0
}

/// Filters a plane in place. `d` holds `bh` block rows of width `w = bw * 8`; `q[i]` is
/// the quantizer step of block i (raster order). Vertical edges first, then horizontal.
/// `big[i]` = block i is part of a 16x16 block (the edges inside one are not block edges);
/// `by0` = image block row of the first row in `d` (for a strip of the plane).
pub fn filter(d: &mut [f32], w: usize, bw: usize, bh: usize, q: &[f32], level: u8, big: &[bool], by0: usize) {
    if level == 0 || bw * bh == 0 {
        return;
    }
    let k = strength(level);
    // inside a 16x16 block: both blocks big and the edge is the middle of a 2x2 group
    let inner_v = |i: usize, bx: usize| bx % 2 == 1 && big[i - 1] && big[i];
    let inner_h = |i: usize, by: usize| (by0 + by) % 2 == 1 && big[i - bw] && big[i];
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
                edge(row, x - 2, x - 1, x, x + 1, thr);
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
            edge(d, (y - 2) * w + x, (y - 1) * w + x, y * w + x, (y + 1) * w + x, thr);
        }
    }
}

/// Picks the level (0..15) that brings `rec` closest to `orig` (sum of squared errors over
/// all given planes). To stay cheap it filters a sample of horizontal strips (two block rows
/// each, about 32 strips per plane) instead of whole planes. Every plane is
/// (original, reconstruction, blocks per row, block rows, step per block, big-block map).
pub fn choose_level(planes: &[(&crate::color::Plane, &crate::color::Plane, usize, usize, &[f32], &[bool])]) -> u8 {
    use rayon::prelude::*;
    let sse = |level: u8| -> f64 {
        let mut tot = 0f64;
        for &(orig, rec, bw, bh, q, big) in planes {
            if bh < 2 {
                continue;
            }
            let w = rec.w;
            let stride = (bh / 32).max(2);
            let mut buf = vec![0f32; 16 * w];
            for by in (1..bh).step_by(stride) {
                // block rows by-1 and by, i.e. pixel rows by*8-8 .. by*8+8
                let y0 = by * 8 - 8;
                buf.copy_from_slice(&rec.d[y0 * w..(y0 + 16) * w]);
                let rows = (by - 1) * bw..(by + 1) * bw;
                filter_strip(&mut buf, w, bw, &q[rows.clone()], level, &big[rows], by - 1);
                // rows around the middle edge that the next edge does not touch
                for r in 6..14 {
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

/// `filter` on a two-block-row strip (16 pixel rows), computing only the rows 6..14 that
/// `choose_level` measures: vertical edges on rows 6..14 (rows 6..10 feed the horizontal
/// edge at row 8), then that horizontal edge. Gives exactly the same values on those rows
/// as the full `filter`, at half the work and without nested threads (2026-11-21).
fn filter_strip(d: &mut [f32], w: usize, bw: usize, q: &[f32], level: u8, big: &[bool], by0: usize) {
    if level == 0 || bw == 0 {
        return;
    }
    let k = strength(level);
    for y in 6..14 {
        let row = &mut d[y * w..(y + 1) * w];
        let r0 = (y / 8) * bw;
        for bx in 1..bw {
            if bx % 2 == 1 && big[r0 + bx - 1] && big[r0 + bx] {
                continue;
            }
            let thr = k * 0.5 * (q[r0 + bx - 1] + q[r0 + bx]);
            let x = bx * 8;
            edge(row, x - 2, x - 1, x, x + 1, thr);
        }
    }
    let (by, y) = (1usize, 8usize);
    for x in 0..bw * 8 {
        let bx = x / 8;
        let i = by * bw + bx;
        if (by0 + by) % 2 == 1 && big[i - bw] && big[i] {
            continue;
        }
        let thr = k * 0.5 * (q[i - bw] + q[i]);
        edge(d, (y - 2) * w + x, (y - 1) * w + x, y * w + x, (y + 1) * w + x, thr);
    }
}

#[cfg(test)]
mod tests {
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
        let nobig = vec![false; bw * bh];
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
        filter(&mut g, w, bw, bh, &q, 6, &[true, true], 0);
        assert_eq!(g, d);
    }
}
