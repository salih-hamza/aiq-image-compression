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
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut y = Plane::new(w, h);
    let mut cbf = Plane::new(w, h);
    let mut crf = Plane::new(w, h);
    for (i, p) in img.pixels().enumerate() {
        let (r, g, b) = (p[0] as f32, p[1] as f32, p[2] as f32);
        y.d[i] = 0.299 * r + 0.587 * g + 0.114 * b;
        cbf.d[i] = -0.168_736 * r - 0.331_264 * g + 0.5 * b + 128.0;
        crf.d[i] = 0.5 * r - 0.418_688 * g - 0.081_312 * b + 128.0;
    }
    Ycc { y, cb: down2(&cbf), cr: down2(&crf) }
}

fn down2(p: &Plane) -> Plane {
    let (w, h) = ((p.w + 1) / 2, (p.h + 1) / 2);
    let mut o = Plane::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let (sx, sy) = (2 * x, 2 * y);
            o.d[y * w + x] =
                0.25 * (p.at(sx, sy) + p.at(sx + 1, sy) + p.at(sx, sy + 1) + p.at(sx + 1, sy + 1));
        }
    }
    o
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
    let mut img = RgbImage::new(w as u32, h as u32);
    for py in 0..h {
        for px in 0..w {
            let yy = y.at(px, py);
            let b_ = up2(cb, px, py) - 128.0;
            let r_ = up2(cr, px, py) - 128.0;
            let r = yy + 1.402 * r_;
            let g = yy - 0.344_136 * b_ - 0.714_136 * r_;
            let b = yy + 1.772 * b_;
            let c = |v: f32| v.round().clamp(0.0, 255.0) as u8;
            img.put_pixel(px as u32, py as u32, image::Rgb([c(r), c(g), c(b)]));
        }
    }
    img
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
    let (w, h) = (orig.w, orig.h);
    let mut g = [0f32; 11];
    let mut s = 0.0;
    for (i, v) in g.iter_mut().enumerate() {
        let d = i as f32 - 5.0;
        *v = (-d * d / (2.0 * 1.5 * 1.5)).exp();
        s += *v;
    }
    g.iter_mut().for_each(|v| *v /= s);
    let n = w * h;
    let mut maps = vec![vec![0f32; n]; 5];
    for y in 0..h {
        for x in 0..w {
            let a = orig.d[y * w + x];
            let b = rec.d[y * rec.w + x].clamp(0.0, 255.0);
            let i = y * w + x;
            maps[0][i] = a;
            maps[1][i] = b;
            maps[2][i] = a * a;
            maps[3][i] = b * b;
            maps[4][i] = a * b;
        }
    }
    // separable blur with edge clamping; rows run in parallel (rayon), the per-pixel
    // arithmetic is unchanged
    use rayon::prelude::*;
    let blur = |m: &Vec<f32>| -> Vec<f32> {
        let mut t = vec![0f32; n];
        t.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for x in 0..w {
                let mut acc = 0.0;
                for k in 0..11 {
                    let xx = (x as isize + k as isize - 5).clamp(0, w as isize - 1) as usize;
                    acc += g[k] * m[y * w + xx];
                }
                row[x] = acc;
            }
        });
        let mut o = vec![0f32; n];
        o.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for x in 0..w {
                let mut acc = 0.0;
                for k in 0..11 {
                    let yy = (y as isize + k as isize - 5).clamp(0, h as isize - 1) as usize;
                    acc += g[k] * t[yy * w + x];
                }
                row[x] = acc;
            }
        });
        o
    };
    let b: Vec<Vec<f32>> = maps.par_iter().map(blur).collect();
    let (c1, c2) = (6.5025f64, 58.5225f64);
    let row_sums: Vec<f64> = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut s = 0f64;
            for i in y * w..(y + 1) * w {
                let (ma, mb) = (b[0][i] as f64, b[1][i] as f64);
                let va = b[2][i] as f64 - ma * ma;
                let vb = b[3][i] as f64 - mb * mb;
                let cov = b[4][i] as f64 - ma * mb;
                s += ((2.0 * ma * mb + c1) * (2.0 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2));
            }
            s
        })
        .collect();
    row_sums.iter().sum::<f64>() / n as f64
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
