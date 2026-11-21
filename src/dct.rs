//! Orthonormal 8x8 DCT-II (same scaling as JPEG, so the JPEG tables apply directly).

use std::sync::OnceLock;

/// ZIGZAG[k] = raster index of the k-th coefficient in zigzag order.
pub const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58,
    59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

pub struct Dct {
    c: [[f32; 8]; 8],
}

pub fn dct() -> &'static Dct {
    static D: OnceLock<Dct> = OnceLock::new();
    D.get_or_init(|| {
        let mut c = [[0f32; 8]; 8];
        for (u, row) in c.iter_mut().enumerate() {
            let a = if u == 0 { (1.0f64 / 8.0).sqrt() } else { (2.0f64 / 8.0).sqrt() };
            for (x, v) in row.iter_mut().enumerate() {
                let ang = ((2 * x + 1) as f64) * (u as f64) * std::f64::consts::PI / 16.0;
                *v = (a * ang.cos()) as f32;
            }
        }
        Dct { c }
    })
}

impl Dct {
    /// Basis value of frequency `u` at pixel position `x` (orthonormal, as in `forward`).
    #[inline]
    pub fn basis(&self, u: usize, x: usize) -> f32 {
        self.c[u][x]
    }

    /// x: pixels row-major [y*8+x]  ->  F[v*8+u] (v = vertical frequency).
    pub fn forward(&self, x: &[f32; 64]) -> [f32; 64] {
        let c = &self.c;
        let mut r = [0f32; 64];
        for y in 0..8 {
            for u in 0..8 {
                let mut s = 0.0;
                for xx in 0..8 {
                    s += c[u][xx] * x[y * 8 + xx];
                }
                r[y * 8 + u] = s;
            }
        }
        let mut f = [0f32; 64];
        for v in 0..8 {
            for u in 0..8 {
                let mut s = 0.0;
                for y in 0..8 {
                    s += c[v][y] * r[y * 8 + u];
                }
                f[v * 8 + u] = s;
            }
        }
        f
    }

    pub fn inverse(&self, f: &[f32; 64]) -> [f32; 64] {
        let c = &self.c;
        let mut r = [0f32; 64];
        for y in 0..8 {
            for u in 0..8 {
                let mut s = 0.0;
                for v in 0..8 {
                    s += c[v][y] * f[v * 8 + u];
                }
                r[y * 8 + u] = s;
            }
        }
        let mut x = [0f32; 64];
        for y in 0..8 {
            for xx in 0..8 {
                let mut s = 0.0;
                for u in 0..8 {
                    s += c[u][xx] * r[y * 8 + u];
                }
                x[y * 8 + xx] = s;
            }
        }
        x
    }
}

// ---------------------------------------------------------------- 16x16 (big blocks)
/// Orthonormal 16x16 DCT-II for the big blocks (since 2026-11-13). Orthonormal like the
/// 8x8 one, so a coefficient step gives the same per-pixel error in both sizes.
pub struct Dct16 {
    c: Vec<[f32; 16]>,
    /// zigzag[k] = raster index (v*16+u) of the k-th coefficient
    pub zigzag: [usize; 256],
}

pub fn dct16() -> &'static Dct16 {
    static D: OnceLock<Dct16> = OnceLock::new();
    D.get_or_init(|| {
        let mut c = vec![[0f32; 16]; 16];
        for (u, row) in c.iter_mut().enumerate() {
            let a = if u == 0 { (1.0f64 / 16.0).sqrt() } else { (2.0f64 / 16.0).sqrt() };
            for (x, v) in row.iter_mut().enumerate() {
                let ang = ((2 * x + 1) as f64) * (u as f64) * std::f64::consts::PI / 32.0;
                *v = (a * ang.cos()) as f32;
            }
        }
        // zigzag over anti-diagonals, alternating direction (as JPEG's 8x8 order)
        let mut zigzag = [0usize; 256];
        let mut k = 0;
        for s in 0..31usize {
            let lo = s.saturating_sub(15);
            let hi = s.min(15);
            let range: Vec<usize> = if s % 2 == 0 { (lo..=hi).rev().collect() } else { (lo..=hi).collect() };
            for v in range {
                let u = s - v;
                zigzag[k] = v * 16 + u;
                k += 1;
            }
        }
        Dct16 { c, zigzag }
    })
}

impl Dct16 {
    /// x: pixels row-major [y*16+x] -> F[v*16+u]
    pub fn forward(&self, x: &[f32; 256]) -> [f32; 256] {
        let c = &self.c;
        let mut r = [0f32; 256];
        for y in 0..16 {
            for u in 0..16 {
                let mut s = 0.0;
                for xx in 0..16 {
                    s += c[u][xx] * x[y * 16 + xx];
                }
                r[y * 16 + u] = s;
            }
        }
        let mut f = [0f32; 256];
        for v in 0..16 {
            for u in 0..16 {
                let mut s = 0.0;
                for y in 0..16 {
                    s += c[v][y] * r[y * 16 + u];
                }
                f[v * 16 + u] = s;
            }
        }
        f
    }

    pub fn inverse(&self, f: &[f32; 256]) -> [f32; 256] {
        let c = &self.c;
        let mut r = [0f32; 256];
        for y in 0..16 {
            for u in 0..16 {
                let mut s = 0.0;
                for v in 0..16 {
                    s += c[v][y] * f[v * 16 + u];
                }
                r[y * 16 + u] = s;
            }
        }
        let mut x = [0f32; 256];
        for y in 0..16 {
            for xx in 0..16 {
                let mut s = 0.0;
                for u in 0..16 {
                    s += c[u][xx] * r[y * 16 + u];
                }
                x[y * 16 + xx] = s;
            }
        }
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dct16_roundtrip_and_zigzag() {
        let mut x = [0f32; 256];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i * 53) % 255) as f32 - 128.0;
        }
        let d = dct16();
        let y = d.inverse(&d.forward(&x));
        for i in 0..256 {
            assert!((x[i] - y[i]).abs() < 1e-2);
        }
        let mut seen = [false; 256];
        for &z in d.zigzag.iter() {
            assert!(!seen[z]);
            seen[z] = true;
        }
        assert_eq!(d.zigzag[0], 0);
        assert_eq!(d.zigzag[255], 255);
    }

    #[test]
    fn dct_roundtrip() {
        let mut x = [0f32; 64];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i * 37) % 255) as f32 - 128.0;
        }
        let f = dct().forward(&x);
        let y = dct().inverse(&f);
        for i in 0..64 {
            assert!((x[i] - y[i]).abs() < 1e-3);
        }
        // energy preserved (orthonormal)
        let ex: f32 = x.iter().map(|v| v * v).sum();
        let ef: f32 = f.iter().map(|v| v * v).sum();
        assert!((ex - ef).abs() / ex < 1e-4);
    }
}
