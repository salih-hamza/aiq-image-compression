//! Bjontegaard delta rate (BD-rate): average bitrate difference at equal quality.

/// Least-squares cubic fit y = c0 + c1 x + c2 x^2 + c3 x^3 (x centred for stability).
fn polyfit3(xs: &[f64], ys: &[f64], xc: f64) -> [f64; 4] {
    let mut a = [[0f64; 5]; 4];
    for (&x, &y) in xs.iter().zip(ys) {
        let x = x - xc;
        let p = [1.0, x, x * x, x * x * x];
        for i in 0..4 {
            for j in 0..4 {
                a[i][j] += p[i] * p[j];
            }
            a[i][4] += p[i] * y;
        }
    }
    // Gaussian elimination with partial pivoting
    for c in 0..4 {
        let piv = (c..4).max_by(|&i, &j| a[i][c].abs().partial_cmp(&a[j][c].abs()).unwrap()).unwrap();
        a.swap(c, piv);
        for r in 0..4 {
            if r != c && a[c][c].abs() > 1e-12 {
                let f = a[r][c] / a[c][c];
                for k in c..5 {
                    a[r][k] -= f * a[c][k];
                }
            }
        }
    }
    let mut out = [0f64; 4];
    for i in 0..4 {
        out[i] = if a[i][i].abs() > 1e-12 { a[i][4] / a[i][i] } else { 0.0 };
    }
    out
}

fn integral(c: &[f64; 4], lo: f64, hi: f64) -> f64 {
    let f = |x: f64| c[0] * x + c[1] * x * x / 2.0 + c[2] * x.powi(3) / 3.0 + c[3] * x.powi(4) / 4.0;
    f(hi) - f(lo)
}

/// Percent bitrate change of `test` vs `anchor` at equal PSNR (negative = test is better).
/// Each curve: (rate, psnr) points, at least 4.
pub fn bd_rate(anchor: &[(f64, f64)], test: &[(f64, f64)]) -> Option<f64> {
    if anchor.len() < 4 || test.len() < 4 {
        return None;
    }
    let pa: Vec<f64> = anchor.iter().map(|p| p.1).collect();
    let pt: Vec<f64> = test.iter().map(|p| p.1).collect();
    let ra: Vec<f64> = anchor.iter().map(|p| p.0.ln()).collect();
    let rt: Vec<f64> = test.iter().map(|p| p.0.ln()).collect();
    let mn = |v: &[f64]| v.iter().cloned().fold(f64::MAX, f64::min);
    let mx = |v: &[f64]| v.iter().cloned().fold(f64::MIN, f64::max);
    let lo = mn(&pa).max(mn(&pt));
    let hi = mx(&pa).min(mx(&pt));
    if hi <= lo {
        return None;
    }
    let xc = 0.5 * (lo + hi);
    let ca = polyfit3(&pa, &ra, xc);
    let ct = polyfit3(&pt, &rt, xc);
    let avg = (integral(&ct, lo - xc, hi - xc) - integral(&ca, lo - xc, hi - xc)) / (hi - lo);
    Some((avg.exp() - 1.0) * 100.0)
}

/// ln(rate) of a curve at quality `qv`, by linear interpolation between its points
/// (points sorted by quality). None if qv is outside the curve (no extrapolation).
fn log_rate_at(curve: &[(f64, f64)], qv: f64) -> Option<f64> {
    let mut pts: Vec<(f64, f64)> = curve.iter().map(|&(r, q)| (q, r.ln())).collect();
    pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    if pts.is_empty() || qv < pts[0].0 || qv > pts[pts.len() - 1].0 {
        return None;
    }
    for w in pts.windows(2) {
        let ((q0, l0), (q1, l1)) = (w[0], w[1]);
        if qv >= q0 && qv <= q1 {
            return Some(if q1 - q0 < 1e-12 { l0.min(l1) } else { l0 + (l1 - l0) * (qv - q0) / (q1 - q0) });
        }
    }
    Some(pts[pts.len() - 1].1)
}

/// Percent rate change of `test` vs `anchor` averaged over the quality interval [qlo, qhi]
/// (32 sample points, piecewise-linear curves). Negative = test is smaller at equal quality.
/// None if either curve does not cover the whole interval.
pub fn band_delta(anchor: &[(f64, f64)], test: &[(f64, f64)], qlo: f64, qhi: f64) -> Option<f64> {
    let (lo, hi) = (qlo.min(qhi), qlo.max(qhi));
    let n = 32;
    let mut acc = 0.0;
    for i in 0..n {
        let qv = lo + (hi - lo) * (i as f64 + 0.5) / n as f64;
        acc += log_rate_at(test, qv)? - log_rate_at(anchor, qv)?;
    }
    Some(((acc / n as f64).exp() - 1.0) * 100.0)
}

#[cfg(test)]
mod tests {
    #[test]
    fn band_delta_half_rate() {
        let a: Vec<(f64, f64)> = (1..10).map(|i| (i as f64, 30.0 + 2.0 * i as f64)).collect();
        let t: Vec<(f64, f64)> = a.iter().map(|&(r, q)| (r * 0.5, q)).collect();
        let d = super::band_delta(&a, &t, 34.0, 44.0).unwrap();
        assert!((d + 50.0).abs() < 0.01, "{d}");
    }
    use super::*;
    #[test]
    fn bd_rate_half_rate() {
        let a: Vec<(f64, f64)> = (0..5).map(|i| (1.0 + i as f64, 30.0 + 3.0 * (1.0 + i as f64).ln())).collect();
        let t: Vec<(f64, f64)> = a.iter().map(|&(r, p)| (r * 0.5, p)).collect();
        let bd = bd_rate(&a, &t).unwrap();
        assert!((bd + 50.0).abs() < 0.5, "{bd}");
    }
}
