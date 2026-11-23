//! Planes, RGB <-> YCbCr (JPEG full range), 4:2:0 chroma, quality metrics.

use image::RgbImage;

#[derive(Clone)]
pub struct Plane {
    pub w: usize,
    pub h: usize,
    pub d: Vec<f32>,
}

impl Plane {
    pub fn new(w: usize, h: usize) -> Self {
        Plane { w, h, d: vec![0.0; w * h] }
    }
    /// Pixel with edge replication outside the plane.
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> f32 {
        self.d[y.min(self.h - 1) * self.w + x.min(self.w - 1)]
    }
}

pub struct Ycc {
    pub y: Plane,
    pub cb: Plane,
    pub cr: Plane,
}

pub fn rgb_to_ycc(img: &RgbImage) -> Ycc {
    let full = rgb_to_ycc_444(img);
    let (cb, cr) = rayon::join(|| down2(&full.cb), || down2(&full.cr));
    Ycc { y: full.y, cb, cr }
}

/// Full-resolution 4:4:4 YCbCr (no 2x chroma subsampling): preserves fine coloured edges and
/// avoids chroma bleeding/desaturation on sharp details.
pub fn rgb_to_ycc_444(img: &RgbImage) -> Ycc {
    use rayon::prelude::*;
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut y = Plane::new(w, h);
    let mut cbf = Plane::new(w, h);
    let mut crf = Plane::new(w, h);
    // rows in parallel (2026-11-21); same per-pixel arithmetic as before
    let raw = img.as_raw();
    y.d.par_chunks_mut(w)
        .zip(cbf.d.par_chunks_mut(w))
        .zip(crf.d.par_chunks_mut(w))
        .enumerate()
        .for_each(|(py, ((yr, cbr), crr))| {
            let src = &raw[py * w * 3..(py + 1) * w * 3];
            for (i, p) in src.chunks_exact(3).enumerate() {
                let (r, g, b) = (p[0] as f32, p[1] as f32, p[2] as f32);
                yr[i] = 0.299 * r + 0.587 * g + 0.114 * b;
                cbr[i] = -0.168_736 * r - 0.331_264 * g + 0.5 * b + 128.0;
                crr[i] = 0.5 * r - 0.418_688 * g - 0.081_312 * b + 128.0;
            }
        });
    Ycc { y, cb: cbf, cr: crf }
}

// ---------------------------------------------------------------- XYB (AIQ6 feature bit 3)
const OPSIN: [[f32; 3]; 3] = [
    [0.30, 0.622, 0.078],
    [0.23, 0.692, 0.078],
    [0.243_422_69, 0.204_767_44, 0.551_809_87],
];
const OPSIN_BIAS: f32 = 0.003_793_073_3;
/// Scales of Y, X and B-Y into the codec's working range (X and B-Y around 128); part of the
/// format. Chosen on Kodak against JPEG XL (2026-11-23): X 2000 beat 1000/1400/4000/8000,
/// B-Y 300 beat 150/400/600.
pub const XYB_SY: f32 = 300.0;
pub const XYB_SX: f32 = 2000.0;
pub const XYB_SB: f32 = 300.0;

fn srgb_to_lin(v: f32) -> f32 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}
fn lin_to_srgb(v: f32) -> f32 {
    let v = v.max(0.0);
    if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
}

/// RGB -> scaled (Y, X, B-Y) planes; X and B-Y 2x subsampled unless `full`.
pub fn rgb_to_xyb(img: &RgbImage, full: bool) -> Ycc {
    use rayon::prelude::*;
    let (w, h) = (img.width() as usize, img.height() as usize);
    let lut: Vec<f32> = (0..256).map(|i| srgb_to_lin(i as f32 / 255.0)).collect();
    let cb0 = OPSIN_BIAS.cbrt();
    let (mut y, mut xp, mut bp) = (Plane::new(w, h), Plane::new(w, h), Plane::new(w, h));
    let raw = img.as_raw();
    y.d.par_chunks_mut(w)
        .zip(xp.d.par_chunks_mut(w))
        .zip(bp.d.par_chunks_mut(w))
        .enumerate()
        .for_each(|(py, ((yr, xr), br))| {
            for (i, p) in raw[py * w * 3..(py + 1) * w * 3].chunks_exact(3).enumerate() {
                let (r, g, b) = (lut[p[0] as usize], lut[p[1] as usize], lut[p[2] as usize]);
                let m = |k: usize| (OPSIN[k][0] * r + OPSIN[k][1] * g + OPSIN[k][2] * b + OPSIN_BIAS).max(0.0).cbrt() - cb0;
                let (l, mm, s) = (m(0), m(1), m(2));
                let (xx, yy) = (0.5 * (l - mm), 0.5 * (l + mm));
                yr[i] = yy * XYB_SY;
                xr[i] = 128.0 + xx * XYB_SX;
                br[i] = 128.0 + (s - yy) * XYB_SB;
            }
        });
    if full {
        Ycc { y, cb: xp, cr: bp }
    } else {
        let (cb, cr) = rayon::join(|| down2(&xp), || down2(&bp));
        Ycc { y, cb, cr }
    }
}

/// Inverse of [`rgb_to_xyb`] (bilinear chroma upsampling as for YCbCr); the decoder's last step.
pub fn xyb_to_rgb(y: &Plane, x: &Plane, b: &Plane, w: usize, h: usize, full: bool) -> RgbImage {
    use rayon::prelude::*;
    let inv = invert3(&OPSIN);
    let cb0 = OPSIN_BIAS.cbrt();
    let mut buf = vec![0u8; w * h * 3];
    buf.par_chunks_mut(w * 3).enumerate().for_each(|(py, row)| {
        for (px, out) in row.chunks_exact_mut(3).enumerate() {
            let yy = y.at(px, py) / XYB_SY;
            let (xv, bv) = if full { (x.at(px, py), b.at(px, py)) } else { (up2(x, px, py), up2(b, px, py)) };
            let xx = (xv - 128.0) / XYB_SX;
            let s = (bv - 128.0) / XYB_SB + yy;
            let (l, m) = (yy + xx, yy - xx);
            let cube = |v: f32| (v + cb0).powi(3) - OPSIN_BIAS;
            let (lm, mm, sm) = (cube(l), cube(m), cube(s));
            for k in 0..3 {
                let lin = inv[k][0] * lm + inv[k][1] * mm + inv[k][2] * sm;
                out[k] = round_u8(lin_to_srgb(lin) * 255.0);
            }
        }
    });
    RgbImage::from_raw(w as u32, h as u32, buf).expect("buffer size matches")
}
fn invert3(m: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let m = m.map(|r| r.map(|v| v as f64));
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let c = |a: usize, b: usize, cc: usize, d: usize| m[a][b] * m[cc][d] - m[a][d] * m[cc][b];
    let r = [
        [c(1, 1, 2, 2), -c(0, 1, 2, 2), c(0, 1, 1, 2)],
        [-c(1, 0, 2, 2), c(0, 0, 2, 2), -c(0, 0, 1, 2)],
        [c(1, 0, 2, 1), -c(0, 0, 2, 1), c(0, 0, 1, 1)],
    ];
    r.map(|row| row.map(|v| (v / det) as f32))
}

fn down2(p: &Plane) -> Plane {
    use rayon::prelude::*;
    let (w, h) = ((p.w + 1) / 2, (p.h + 1) / 2);
    let mut o = Plane::new(w, h);
    // rows in parallel (2026-11-22; same arithmetic)
    o.d[..w * h].par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, v) in row.iter_mut().enumerate() {
            let (sx, sy) = (2 * x, 2 * y);
            *v = 0.25 * (p.at(sx, sy) + p.at(sx + 1, sy) + p.at(sx, sy + 1) + p.at(sx + 1, sy + 1));
        }
    });
    o
}

/// Just the luma plane of [`rgb_to_ycc`] (same numbers), for quality measurements that
/// only look at luma (SSIM): a third of the work.
pub fn rgb_to_y(img: &RgbImage) -> Plane {
    use rayon::prelude::*;
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut y = Plane::new(w, h);
    let raw = img.as_raw();
    y.d[..w * h].par_chunks_mut(w).enumerate().for_each(|(py, yr)| {
        let src = &raw[py * w * 3..(py + 1) * w * 3];
        for (i, p) in src.chunks_exact(3).enumerate() {
            let (r, g, b) = (p[0] as f32, p[1] as f32, p[2] as f32);
            yr[i] = 0.299 * r + 0.587 * g + 0.114 * b;
        }
    });
    y
}

/// Bilinear 2x upsampling (centre-aligned), sampled at full-res pixel (x, y).
#[inline]
fn up2(p: &Plane, x: usize, y: usize) -> f32 {
    let sx = ((x as f32 + 0.5) * 0.5 - 0.5).max(0.0);
    let sy = ((y as f32 + 0.5) * 0.5 - 0.5).max(0.0);
    let (x0, y0) = (sx as usize, sy as usize);
    let (fx, fy) = (sx - x0 as f32, sy - y0 as f32);
    let a = p.at(x0, y0) * (1.0 - fx) + p.at(x0 + 1, y0) * fx;
    let b = p.at(x0, y0 + 1) * (1.0 - fx) + p.at(x0 + 1, y0 + 1) * fx;
    a * (1.0 - fy) + b * fy
}

pub fn ycc_to_rgb(y: &Plane, cb: &Plane, cr: &Plane, w: usize, h: usize) -> RgbImage {
    ycc_to_rgb_mode(y, cb, cr, w, h, false)
}

pub fn ycc_to_rgb_mode(y: &Plane, cb: &Plane, cr: &Plane, w: usize, h: usize, full_chroma: bool) -> RgbImage {
    use rayon::prelude::*;
    if full_chroma {
        let mut buf = vec![0u8; w * h * 3];
        buf.par_chunks_mut(w * 3).enumerate().for_each(|(py, row)| {
            let yrow = &y.d[py.min(y.h - 1) * y.w..];
            let cbrow = &cb.d[py.min(cb.h - 1) * cb.w..];
            let crrow = &cr.d[py.min(cr.h - 1) * cr.w..];
            for (px, out) in row.chunks_exact_mut(3).enumerate() {
                let yy = yrow[px.min(y.w - 1)];
                let b_ = cbrow[px.min(cb.w - 1)] - 128.0;
                let r_ = crrow[px.min(cr.w - 1)] - 128.0;
                out[0] = round_u8(yy + 1.402 * r_);
                out[1] = round_u8(yy - 0.344_136 * b_ - 0.714_136 * r_);
                out[2] = round_u8(yy + 1.772 * b_);
            }
        });
        return RgbImage::from_raw(w as u32, h as u32, buf).expect("buffer size matches");
    }
    // Same arithmetic as `up2` per pixel (bit-identical output), but the column positions
    // and weights are computed once, rows run in parallel, and rounding avoids the slow
    // libm `roundf` call (2026-11-21: this function was ~55% of decode time).
    let cols: Vec<(usize, f32)> = (0..w)
        .map(|x| {
            let sx = ((x as f32 + 0.5) * 0.5 - 0.5).max(0.0);
            let x0 = sx as usize;
            (x0, sx - x0 as f32)
        })
        .collect();
    let mut buf = vec![0u8; w * h * 3];
    buf.par_chunks_mut(w * 3).enumerate().for_each(|(py, row)| {
        let sy = ((py as f32 + 0.5) * 0.5 - 0.5).max(0.0);
        let y0 = sy as usize;
        let fy = sy - y0 as f32;
        let yrow = &y.d[py.min(y.h - 1) * y.w..];
        for (px, out) in row.chunks_exact_mut(3).enumerate() {
            let (x0, fx) = cols[px];
            let bil = |p: &Plane| {
                let a = p.at(x0, y0) * (1.0 - fx) + p.at(x0 + 1, y0) * fx;
                let b = p.at(x0, y0 + 1) * (1.0 - fx) + p.at(x0 + 1, y0 + 1) * fx;
                a * (1.0 - fy) + b * fy
            };
            let yy = yrow[px.min(y.w - 1)];
            let b_ = bil(cb) - 128.0;
            let r_ = bil(cr) - 128.0;
            let r = yy + 1.402 * r_;
            let g = yy - 0.344_136 * b_ - 0.714_136 * r_;
            let b = yy + 1.772 * b_;
            out[0] = round_u8(r);
            out[1] = round_u8(g);
            out[2] = round_u8(b);
        }
    });
    RgbImage::from_raw(w as u32, h as u32, buf).expect("buffer size matches")
}

/// `v.round().clamp(0.0, 255.0) as u8` without the libm call: clamp first (same result,
/// since round(-0.4) = -0 clamps to 0 and round(254.6) = 255), then round half away from
/// zero on a non-negative value with an exact truncation.
#[inline]
fn round_u8(v: f32) -> u8 {
    let v = v.clamp(0.0, 255.0);
    let t = v as u32;
    (t + (v - t as f32 >= 0.5) as u32) as u8
}

/// MSE between an original plane and a (possibly padded) reconstruction,
/// with the reconstruction clamped to the 8-bit range.
pub fn plane_mse(orig: &Plane, rec: &Plane) -> f64 {
    let mut s = 0f64;
    for y in 0..orig.h {
        for x in 0..orig.w {
            let d = orig.d[y * orig.w + x] as f64 - rec.d[y * rec.w + x].clamp(0.0, 255.0) as f64;
            s += d * d;
        }
    }
    s / (orig.w * orig.h) as f64
}

pub fn rgb_mse(a: &RgbImage, b: &RgbImage) -> f64 {
    let mut s = 0f64;
    for (p, q) in a.as_raw().iter().zip(b.as_raw().iter()) {
        let d = *p as f64 - *q as f64;
        s += d * d;
    }
    s / a.as_raw().len() as f64
}

/// Mean SSIM (Wang et al. 2004: 11x11 Gaussian window, sigma 1.5) between an original
/// plane and a (possibly padded) reconstruction clamped to 0..255.
pub fn ssim(orig: &Plane, rec: &Plane) -> f64 {
    SsimRef::new(orig).ssim(rec)
}

fn ssim_kernel() -> [f32; 11] {
    let mut g = [0f32; 11];
    let mut s = 0.0;
    for (i, v) in g.iter_mut().enumerate() {
        let d = i as f32 - 5.0;
        *v = (-d * d / (2.0 * 1.5 * 1.5)).exp();
        s += *v;
    }
    g.iter_mut().for_each(|v| *v /= s);
    g
}

/// Separable 11-tap blur with edge clamping; rows run in parallel (rayon).
fn ssim_blur(m: &[f32], w: usize, h: usize, g: &[f32; 11]) -> Vec<f32> {
    use rayon::prelude::*;
    let n = w * h;
    // 2026-11-22: written so the compiler can vectorise it (no clamping inside the rows,
    // whole rows added at a time in the vertical pass); every output is still the sum of
    // g[0]*.. + g[1]*.. + .. + g[10]*.. in that order, so the numbers are exactly the same
    let mut t = vec![0f32; n];
    t.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let src = &m[y * w..(y + 1) * w];
        let tap = |x: usize| {
            let mut acc = 0.0;
            for (k, gk) in g.iter().enumerate() {
                let xx = (x as isize + k as isize - 5).clamp(0, w as isize - 1) as usize;
                acc += gk * src[xx];
            }
            acc
        };
        if w <= 10 {
            for (x, v) in row.iter_mut().enumerate() {
                *v = tap(x);
            }
            return;
        }
        for x in (0..5).chain(w - 5..w) {
            row[x] = tap(x);
        }
        for x in 5..w - 5 {
            let s = &src[x - 5..x + 6];
            let mut acc = 0.0;
            for k in 0..11 {
                acc += g[k] * s[k];
            }
            row[x] = acc;
        }
    });
    let mut o = vec![0f32; n];
    o.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        row.fill(0.0);
        for (k, gk) in g.iter().enumerate() {
            let yy = (y as isize + k as isize - 5).clamp(0, h as isize - 1) as usize;
            let src = &t[yy * w..(yy + 1) * w];
            for (v, s) in row.iter_mut().zip(src) {
                *v += gk * s;
            }
        }
    });
    o
}

/// The original's half of the SSIM computation (its blurred mean and blurred square),
/// done once and reused for every reconstruction it is compared with (e.g. the app's
/// quality search). Gives exactly the same numbers as computing everything each time.
pub struct SsimRef {
    w: usize,
    h: usize,
    g: [f32; 11],
    a: Vec<f32>,
    mu_a: Vec<f32>,
    saa: Vec<f32>,
}

impl SsimRef {
    pub fn new(orig: &Plane) -> SsimRef {
        let (w, h) = (orig.w, orig.h);
        let g = ssim_kernel();
        let a: Vec<f32> = orig.d[..w * h].to_vec();
        let aa: Vec<f32> = a.iter().map(|v| v * v).collect();
        let (mu_a, saa) = rayon::join(|| ssim_blur(&a, w, h, &g), || ssim_blur(&aa, w, h, &g));
        SsimRef { w, h, g, a, mu_a, saa }
    }

    /// Mean SSIM of a (possibly padded) reconstruction clamped to 0..255.
    pub fn ssim(&self, rec: &Plane) -> f64 {
        use rayon::prelude::*;
        let (w, h) = (self.w, self.h);
        let n = w * h;
        let mut bm = vec![0f32; n];
        let mut bb = vec![0f32; n];
        let mut ab = vec![0f32; n];
        bm.par_chunks_mut(w).zip(bb.par_chunks_mut(w)).zip(ab.par_chunks_mut(w)).enumerate().for_each(|(y, ((bmr, bbr), abr))| {
            for x in 0..w {
                let a = self.a[y * w + x];
                let b = rec.d[y * rec.w + x].clamp(0.0, 255.0);
                bmr[x] = b;
                bbr[x] = b * b;
                abr[x] = a * b;
            }
        });
        let g = &self.g;
        let maps = [bm, bb, ab];
        let blurred: Vec<Vec<f32>> = maps.par_iter().map(|m| ssim_blur(m, w, h, g)).collect();
        let (mu_b, sbb, sab) = (&blurred[0], &blurred[1], &blurred[2]);
        let (c1, c2) = (6.5025f64, 58.5225f64);
        let row_sums: Vec<f64> = (0..h)
            .into_par_iter()
            .map(|y| {
                let mut s = 0f64;
                for i in y * w..(y + 1) * w {
                    let (ma, mb) = (self.mu_a[i] as f64, mu_b[i] as f64);
                    let va = self.saa[i] as f64 - ma * ma;
                    let vb = sbb[i] as f64 - mb * mb;
                    let cov = sab[i] as f64 - ma * mb;
                    s += ((2.0 * ma * mb + c1) * (2.0 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2));
                }
                s
            })
            .collect();
        row_sums.iter().sum::<f64>() / n as f64
    }
}

/// Colour-aware SSIM reference: tracks luma `Y` and chroma `(Cb + Cr) / 2` separately so
/// "same quality" must reach BOTH luma sharpness AND colour fidelity (high chroma quality
/// is never allowed to trade away luma sharpness).
pub struct ColorSsimRef {
    full_chroma: bool,
    y: SsimRef,
    cb: SsimRef,
    cr: SsimRef,
}

impl ColorSsimRef {
    pub fn new(orig: &RgbImage, full_chroma: bool) -> Self {
        let ycc = if full_chroma { rgb_to_ycc_444(orig) } else { rgb_to_ycc(orig) };
        let (y, (cb, cr)) = rayon::join(|| SsimRef::new(&ycc.y), || rayon::join(|| SsimRef::new(&ycc.cb), || SsimRef::new(&ycc.cr)));
        ColorSsimRef { full_chroma, y, cb, cr }
    }

    /// Returns `(luma_ssim, chroma_ssim)` for any decoded RGB image.
    pub fn ssim_rgb_pair(&self, rec: &RgbImage) -> (f64, f64) {
        let ycc = if self.full_chroma { rgb_to_ycc_444(rec) } else { rgb_to_ycc(rec) };
        self.ssim_planes_pair(&ycc.y, &ycc.cb, &ycc.cr)
    }

    /// Returns `(luma_ssim, chroma_ssim)` directly from reconstructed YCbCr planes.
    pub fn ssim_planes_pair(&self, y: &Plane, cb: &Plane, cr: &Plane) -> (f64, f64) {
        let (sy, (scb, scr)) = rayon::join(|| self.y.ssim(y), || rayon::join(|| self.cb.ssim(cb), || self.cr.ssim(cr)));
        (sy, 0.5 * (scb + scr))
    }

    /// Monotone score in dB for matching `(ref_y, ref_c)`: reaches `ssim_db(ref_y)` only when
    /// BOTH `sy >= ref_y` (never blurrier luma) AND `sc >= ref_c` (never worse chroma).
    pub fn match_db(sy: f64, sc: f64, ref_c: f64) -> f64 {
        ssim_db(sy) - (ssim_db(ref_c) - ssim_db(sc)).max(0.0)
    }
}

/// SSIM on a dB scale, so it can be used like PSNR in BD-rate.
pub fn ssim_db(s: f64) -> f64 {
    -10.0 * (1.0 - s).max(1e-10).log10()
}

pub fn psnr(mse: f64) -> f64 {
    if mse <= 1e-12 {
        99.0
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    }
}
