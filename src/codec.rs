//! The AIQ image codec.
//!
//! Per 8x8 block: DCT -> quantize with one of the table set's modes -> context-adaptive
//! binary arithmetic coding. The mode is chosen per block by a `Strategy`
//! (fixed / oracle RD search / simple rule / small neural net) and is sent with
//! ceil(log2(n)) arithmetic-coded bits (usually much less in practice).
//!
//! File: "AIQ2" | w u32 | h u32 | quality u8 | flags u8 | table set | 3 x (len u32, plane)
//! flags: bit0 = adaptive modes, bits1-3 = fixed mode (when not adaptive).
//! table set: n u8, then n x (base table id u8, strength f32).

use crate::color::{self, Plane};
use crate::dataset::{Sample, DATA_MODES};
use crate::dct::{dct, dct16, ZIGZAG};
use crate::quant::{tables, PlaneKind, TableSet, Tables, MAX_MODES};
use crate::rc::{CostEst, Coder, Decoder, Encoder, PROB_INIT};
use crate::select::{block_features, block_mean, model_input, Strategy};
use image::RgbImage;

const NBANDS: usize = 22;
const MAGIC: &[u8; 4] = b"AIQ2";
/// AIQ2 + deblocking levels (since 2026-11-13)
const MAGIC3: &[u8; 4] = b"AIQ3";
/// AIQ3 + independent horizontal strips, neighbour contexts and sign prediction
/// (since 2026-11-21): AIQ3 header + strip height u16 (in 32-row units)
const MAGIC4: &[u8; 4] = b"AIQ4";
/// AIQ4 coding + the tools of the local v0.5-v0.7 line (2026-11-23 merge): flags bit 5 =
/// 32x32 blocks, bit 6 = MED DC prediction, bit 7 = edge-preserving filter (+ one byte of
/// levels); then always a feature byte (bit 0 = gradient restoration, bit 1 = fine DC for
/// big blocks) and the strip height u16.
/// (AIQ5 and an earlier local "AIQ4" with these tools were never published; they don't open.)
const MAGIC6: &[u8; 4] = b"AIQ6";
/// "no neighbour" state for the mode context
const NONE: usize = MAX_MODES;

// ---------------------------------------------------------------- contexts
pub struct Ctx {
    /// mode tree (up to 15 nodes = 4 levels) per (left, above) neighbour state
    mode: [[u16; 15]; (MAX_MODES + 1) * (MAX_MODES + 1)],
    dc_nz: [u16; MAX_MODES],
    dc_eg: [[u16; 16]; MAX_MODES],
    last: [[u16; 64]; MAX_MODES],
    sig: [[[u16; 3]; NBANDS]; MAX_MODES],
    gt1: [[[u16; 3]; 4]; MAX_MODES],
    mag: [[[u16; 16]; 4]; MAX_MODES],
    // big blocks (16x16, AIQ3 with flags bit 4)
    /// "this 2x2 group is one 16x16 block", context = left big + above big (0..2)
    big: [u16; 3],
    dc_nz16: [u16; MAX_MODES],
    dc_eg16: [[u16; 16]; MAX_MODES],
    last16: [[u16; 256]; MAX_MODES],
    sig16: [[[u16; 3]; NBANDS16]; MAX_MODES],
    gt1_16: [[[u16; 3]; 4]; MAX_MODES],
    mag16: [[[u16; 16]; 4]; MAX_MODES],
    // 32x32 blocks (AIQ4 with flags bit 5)
    /// "this 4x4 group is one 32x32 block", context = left 32 + above 32 (0..2)
    big32: [u16; 3],
    dc_nz32: [u16; MAX_MODES],
    dc_eg32: [[u16; 16]; MAX_MODES],
    /// 10-level tree per mode: MAX_MODES x 1024
    last32: Vec<u16>,
    sig32: [[[u16; 3]; NBANDS16]; MAX_MODES],
    gt1_32: [[[u16; 3]; 4]; MAX_MODES],
    mag32: [[[u16; 16]; 4]; MAX_MODES],
    // AIQ4/AIQ6 neighbour contexts (2026-11-21), see `Nb`
    sig_n: [[[[u16; 3]; NLVL]; NBANDS]; MAX_MODES],
    gt1_n: [[[[u16; 3]; NLVL]; 4]; MAX_MODES],
    last_n: [[[u16; 64]; NLAST]; MAX_MODES],
    /// AIQ4/AIQ6 sign prediction: "sign differs from the prediction", by confidence,
    /// magnitude class and frequency class
    sgn: [[[u16; 3]; 3]; 3],
}

const NBANDS16: usize = 26;

impl Ctx {
    pub fn new() -> Box<Self> {
        Box::new(Ctx {
            mode: [[PROB_INIT; 15]; (MAX_MODES + 1) * (MAX_MODES + 1)],
            dc_nz: [PROB_INIT; MAX_MODES],
            dc_eg: [[PROB_INIT; 16]; MAX_MODES],
            last: [[PROB_INIT; 64]; MAX_MODES],
            sig: [[[PROB_INIT; 3]; NBANDS]; MAX_MODES],
            gt1: [[[PROB_INIT; 3]; 4]; MAX_MODES],
            mag: [[[PROB_INIT; 16]; 4]; MAX_MODES],
            big: [PROB_INIT; 3],
            dc_nz16: [PROB_INIT; MAX_MODES],
            dc_eg16: [[PROB_INIT; 16]; MAX_MODES],
            last16: [[PROB_INIT; 256]; MAX_MODES],
            sig16: [[[PROB_INIT; 3]; NBANDS16]; MAX_MODES],
            gt1_16: [[[PROB_INIT; 3]; 4]; MAX_MODES],
            mag16: [[[PROB_INIT; 16]; 4]; MAX_MODES],
            big32: [PROB_INIT; 3],
            dc_nz32: [PROB_INIT; MAX_MODES],
            dc_eg32: [[PROB_INIT; 16]; MAX_MODES],
            last32: vec![PROB_INIT; MAX_MODES * 1024],
            sig32: [[[PROB_INIT; 3]; NBANDS16]; MAX_MODES],
            gt1_32: [[[PROB_INIT; 3]; 4]; MAX_MODES],
            mag32: [[[PROB_INIT; 16]; 4]; MAX_MODES],
            sig_n: [[[[PROB_INIT; 3]; NLVL]; NBANDS]; MAX_MODES],
            gt1_n: [[[[PROB_INIT; 3]; NLVL]; 4]; MAX_MODES],
            last_n: [[[PROB_INIT; 64]; NLAST]; MAX_MODES],
            sgn: [[[PROB_INIT; 3]; 3]; 3],
        })
    }
}

#[inline]
fn band16(k: usize) -> usize {
    if k < 16 {
        k
    } else {
        16 + ((k - 16) / 24).min(9)
    }
}

#[inline]
fn bandc16(k: usize) -> usize {
    match k {
        0..=5 => 0,
        6..=27 => 1,
        28..=99 => 2,
        _ => 3,
    }
}

/// 8-bit binary tree (values 0..255).
fn code_tree8<C: Coder>(c: &mut C, ctx: &mut [u16; 256], v: u32) -> u32 {
    let mut node = 1usize;
    for i in (0..8).rev() {
        let b = c.bit(&mut ctx[node], (v >> i) & 1);
        node = node * 2 + b as usize;
    }
    (node - 256) as u32
}

/// Codes one quantized 16x16 block (zigzag order, q[0] = DC prediction residual in
/// 8x8-equivalent units). Same scheme as `code_block`, with its own contexts.
fn code_block16<C: Coder>(c: &mut C, cx: &mut Ctx, mode: usize, q: &mut [i32; 256]) {
    let nz = c.bit(&mut cx.dc_nz16[mode], (q[0] != 0) as u32);
    if nz == 1 {
        let s = c.bypass((q[0] < 0) as u32);
        let m = code_eg(c, &mut cx.dc_eg16[mode], q[0].unsigned_abs().saturating_sub(1)) + 1;
        q[0] = if s == 1 { -(m as i32) } else { m as i32 };
    }
    let mut last_enc = 0usize;
    for k in (1..256).rev() {
        if q[k] != 0 {
            last_enc = k;
            break;
        }
    }
    let last = code_tree8(c, &mut cx.last16[mode], last_enc as u32) as usize;
    for k in 1..=last {
        let n1 = (k >= 2 && q[k - 1] != 0) as usize;
        let n2 = (k >= 3 && q[k - 2] != 0) as usize;
        let nzc = n1 + n2;
        let sig = if k == last { 1 } else { c.bit(&mut cx.sig16[mode][band16(k)][nzc], (q[k] != 0) as u32) };
        if sig == 1 {
            let bc = bandc16(k);
            let a = q[k].unsigned_abs().saturating_sub(1);
            let g = c.bit(&mut cx.gt1_16[mode][bc][nzc], (a > 0) as u32);
            let mag = if g == 1 { 2 + code_eg(c, &mut cx.mag16[mode][bc], a.saturating_sub(1)) } else { 1 };
            let s = c.bypass((q[k] < 0) as u32);
            q[k] = if s == 1 { -(mag as i32) } else { mag as i32 };
        } else {
            q[k] = 0;
        }
    }
}

/// A quantized 16x16 block. Coefficient (v, u) uses the 8x8 table's step at (v/2, u/2)
/// (same frequency); the DC is coded in 8x8-equivalent units (DC16 / 2), so it shares
/// the 8x8 blocks' DC prediction and step and gives the same per-pixel DC error.
pub struct QBlock16 {
    q: [i32; 256],
    rec: [f32; 256],
    dist: f32,
    /// reconstructed DC in 8x8-equivalent units (stored for the neighbours' prediction)
    dc8: f32,
}

#[inline]
fn step16(step: &[f32; 64], i: usize) -> f32 {
    step[(i / 16 / 2) * 8 + (i % 16) / 2]
}

/// DC step factor of a block of `n` x `n` cells: 1, or with the AIQ5 "fine DC" feature
/// 1/2 for 16x16 and 1/4 for 32x32 blocks. One DC covers a large area there, so its rounding
/// error shows as a flat offset (a colour cast over a whole sky); the finer step costs ~1-2 bits
/// per big block.
#[inline]
pub fn dc_factor(n: usize, fine: bool) -> f32 {
    match (fine, n) {
        (true, 2) => 0.5,
        (true, 4) => 0.25,
        _ => 1.0,
    }
}

fn quantize16(coef: &[f32; 256], step: &[f32; 64], dc_pred: f32, dcf: f32) -> QBlock16 {
    let zz = &dct16().zigzag;
    let mut q = [0i32; 256];
    let mut rec = [0f32; 256];
    let ds = step[0] * dcf;
    let r = ((coef[0] * 0.5 - dc_pred) / ds).round();
    q[0] = r as i32;
    let dc8 = dc_pred + r * ds;
    rec[0] = 2.0 * dc8;
    let d0 = coef[0] - rec[0];
    let mut dist = d0 * d0;
    for k in 1..256 {
        let i = zz[k];
        let s = step16(step, i);
        let v = round_ac(coef[i] / s, dead_zone());
        q[k] = v as i32;
        rec[i] = v * s;
        let d = coef[i] - rec[i];
        dist += d * d;
    }
    QBlock16 { q, rec, dist, dc8 }
}

fn dequantize16(q: &[i32; 256], step: &[f32; 64], dc_pred: f32, dcf: f32) -> ([f32; 256], f32) {
    let zz = &dct16().zigzag;
    let mut rec = [0f32; 256];
    let dc8 = dc_pred + q[0] as f32 * (step[0] * dcf);
    rec[0] = 2.0 * dc8;
    for k in 1..256 {
        let i = zz[k];
        rec[i] = q[k] as f32 * step16(step, i);
    }
    (rec, dc8)
}

fn write_block16(recon: &mut Plane, bx: usize, by: usize, px: &[f32; 256]) {
    for y in 0..16 {
        let row = (by * 8 + y) * recon.w + bx * 8;
        for x in 0..16 {
            recon.d[row + x] = px[y * 16 + x] + 128.0;
        }
    }
}

/// Context of the big-block flag of the 2x2 group whose top-left 8x8 block is `idx`.
#[inline]
fn big_ctx(units: &[u8], bw: usize, bx: usize, by: usize) -> usize {
    let idx = by * bw + bx;
    (bx > 0 && units[idx - 1] > 0) as usize + (by > 0 && units[idx - bw] > 0) as usize
}

/// The 8x8 blocks of a 16x16 block, as (dx, dy) offsets.
const QUAD: [(usize, usize); 4] = [(0, 0), (1, 0), (0, 1), (1, 1)];

// ---------------------------------------------------------------- 32x32 blocks (AIQ4)
#[inline]
fn band32(k: usize) -> usize {
    if k < 16 {
        k
    } else {
        16 + ((k - 16) / 100).min(9)
    }
}

#[inline]
fn bandc32(k: usize) -> usize {
    match k {
        0..=5 => 0,
        6..=40 => 1,
        41..=300 => 2,
        _ => 3,
    }
}

/// 10-bit binary tree (values 0..1023); `ctx` holds the 1024 nodes of one mode.
fn code_tree10<C: Coder>(c: &mut C, ctx: &mut [u16], v: u32) -> u32 {
    let mut node = 1usize;
    for i in (0..10).rev() {
        let b = c.bit(&mut ctx[node], (v >> i) & 1);
        node = node * 2 + b as usize;
    }
    (node - 1024) as u32
}

/// Codes one quantized 32x32 block (zigzag order, q[0] = DC residual in 8x8-equivalent
/// units); the scheme of `code_block16` with its own contexts.
fn code_block32<C: Coder>(c: &mut C, cx: &mut Ctx, mode: usize, q: &mut [i32]) {
    let nz = c.bit(&mut cx.dc_nz32[mode], (q[0] != 0) as u32);
    if nz == 1 {
        let s = c.bypass((q[0] < 0) as u32);
        let m = code_eg(c, &mut cx.dc_eg32[mode], q[0].unsigned_abs().saturating_sub(1)) + 1;
        q[0] = if s == 1 { -(m as i32) } else { m as i32 };
    }
    let mut last_enc = 0usize;
    for k in (1..1024).rev() {
        if q[k] != 0 {
            last_enc = k;
            break;
        }
    }
    let last = code_tree10(c, &mut cx.last32[mode * 1024..(mode + 1) * 1024], last_enc as u32) as usize;
    for k in 1..=last {
        let n1 = (k >= 2 && q[k - 1] != 0) as usize;
        let n2 = (k >= 3 && q[k - 2] != 0) as usize;
        let nzc = n1 + n2;
        let sig = if k == last { 1 } else { c.bit(&mut cx.sig32[mode][band32(k)][nzc], (q[k] != 0) as u32) };
        if sig == 1 {
            let bc = bandc32(k);
            let a = q[k].unsigned_abs().saturating_sub(1);
            let g = c.bit(&mut cx.gt1_32[mode][bc][nzc], (a > 0) as u32);
            let mag = if g == 1 { 2 + code_eg(c, &mut cx.mag32[mode][bc], a.saturating_sub(1)) } else { 1 };
            let s = c.bypass((q[k] < 0) as u32);
            q[k] = if s == 1 { -(mag as i32) } else { mag as i32 };
        } else {
            q[k] = 0;
        }
    }
}

/// A quantized 32x32 block: coefficient (v, u) uses the 8x8 step at (v/4, u/4); the DC
/// is coded in 8x8-equivalent units (DC32 / 4).
pub struct QBlock32 {
    q: Vec<i32>,
    rec: Vec<f32>,
    dist: f32,
    dc8: f32,
}

#[inline]
fn step32(step: &[f32; 64], i: usize) -> f32 {
    step[(i / 32 / 4) * 8 + (i % 32) / 4]
}

fn quantize32(coef: &[f32], step: &[f32; 64], dc_pred: f32, dcf: f32) -> QBlock32 {
    let zz = &crate::dct::dct32().zigzag;
    let mut q = vec![0i32; 1024];
    let mut rec = vec![0f32; 1024];
    let ds = step[0] * dcf;
    let r = ((coef[0] * 0.25 - dc_pred) / ds).round();
    q[0] = r as i32;
    let dc8 = dc_pred + r * ds;
    rec[0] = 4.0 * dc8;
    let d0 = coef[0] - rec[0];
    let mut dist = d0 * d0;
    for k in 1..1024 {
        let i = zz[k];
        let s = step32(step, i);
        let v = round_ac(coef[i] / s, dead_zone());
        q[k] = v as i32;
        rec[i] = v * s;
        let d = coef[i] - rec[i];
        dist += d * d;
    }
    QBlock32 { q, rec, dist, dc8 }
}

fn dequantize32(q: &[i32], step: &[f32; 64], dc_pred: f32, dcf: f32) -> (Vec<f32>, f32) {
    let zz = &crate::dct::dct32().zigzag;
    let mut rec = vec![0f32; 1024];
    let dc8 = dc_pred + q[0] as f32 * (step[0] * dcf);
    rec[0] = 4.0 * dc8;
    for k in 1..1024 {
        let i = zz[k];
        rec[i] = q[k] as f32 * step32(step, i);
    }
    (rec, dc8)
}

fn write_block32(recon: &mut Plane, bx: usize, by: usize, px: &[f32]) {
    for y in 0..32 {
        let row = (by * 8 + y) * recon.w + bx * 8;
        for x in 0..32 {
            recon.d[row + x] = px[y * 32 + x] + 128.0;
        }
    }
}

/// A 32x32 block is tried only when at least this many of the four 2x2 groups came out
/// cheaper as 16x16 blocks. Default 0 = always tried: requiring 4 saved no time on a 12 MP
/// photo but gave ~1.5 % larger files (AIQ_B32_MIN overrides for tests).
fn big32_min_smooth() -> usize {
    static T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("AIQ_B32_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// Most "detail" coefficients (AC that survive the coarsest table, over the 16 8x8
/// blocks) a 4x4 group may have for a 32x32 block to be considered (AIQ_B32_D for tests).
fn big32_max_detail() -> usize {
    static T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("AIQ_B32_D").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX))
}

/// Context of the 32x32 flag: left / upper neighbour is part of a 32x32 block.
#[inline]
fn big32_ctx(units: &[u8], bw: usize, bx: usize, by: usize) -> usize {
    let idx = by * bw + bx;
    (bx > 0 && units[idx - 1] == 2) as usize + (by > 0 && units[idx - bw] == 2) as usize
}

/// 1 - SSIM summed over the 8x8 tiles of an n x n block (n = 16 or 32): the big-block
/// distortion in the same units as n*n/64 separate 8x8 blocks.
fn tiles_ssim_loss(orig: &[f32], rec: &[f32], n: usize) -> f32 {
    let mut loss = 0.0;
    for ty in 0..n / 8 {
        for tx in 0..n / 8 {
            let (mut a, mut b) = ([0f32; 64], [0f32; 64]);
            for y in 0..8 {
                for x in 0..8 {
                    let i = (ty * 8 + y) * n + tx * 8 + x;
                    a[y * 8 + x] = orig[i];
                    b[y * 8 + x] = rec[i];
                }
            }
            loss += 1.0 - block_ssim(&a, &b);
        }
    }
    loss
}

// ---------------------------------------------------------------- AIQ4 neighbour contexts
/// Level classes of the neighbours' amplitude at one frequency, in units of this block's step.
const NLVL: usize = 4;
/// Classes of the neighbours' last nonzero position.
const NLAST: usize = 5;

/// What the left and upper 8x8 blocks (already coded, same strip) say about this block:
/// per zigzag position a class of their dequantized amplitude relative to this block's
/// step, and a class of their last nonzero position. Textured neighbours make nonzero
/// coefficients (and a late last one) more likely; flat ones make zeros more likely.
pub struct Nb {
    lvl: [u8; 64],
    last: u8,
}

/// Per-block record kept for the neighbours: |q| * step per zigzag position, last position.
#[derive(Clone, Copy)]
struct Seen {
    amp: [f32; 64],
    last: u8,
}

const UNSEEN: Seen = Seen { amp: [0.0; 64], last: 0 };

fn seen_of(q: &[i32; 64], step: &[f32; 64]) -> Seen {
    let mut amp = [0f32; 64];
    let mut last = 0u8;
    for k in 1..64 {
        if q[k] != 0 {
            amp[k] = q[k].unsigned_abs() as f32 * step[ZIGZAG[k]];
            last = k as u8;
        }
    }
    Seen { amp, last }
}

fn neighbours(seen: &[Seen], bw: usize, bx: usize, by: usize, step: &[f32; 64]) -> Nb {
    let i = by * bw + bx;
    let l = (bx > 0).then(|| &seen[i - 1]);
    let a = (by > 0).then(|| &seen[i - bw]);
    let mut lvl = [0u8; 64];
    let (sum_last, n) = match (l, a) {
        (Some(l), Some(a)) => (l.last as u32 + a.last as u32, 2),
        (Some(x), None) | (None, Some(x)) => (x.last as u32, 1),
        _ => (0, 0),
    };
    if n > 0 {
        for k in 1..64 {
            let amp = l.map_or(0.0, |s| s.amp[k]) + a.map_or(0.0, |s| s.amp[k]);
            let r = amp * (2.0 / n as f32) / step[ZIGZAG[k]];
            lvl[k] = if r < 0.5 {
                0
            } else if r < 1.5 {
                1
            } else if r < 3.5 {
                2
            } else {
                3
            };
        }
    }
    let avg = (sum_last + n / 2) / n.max(1);
    let last = match avg {
        0 => 0,
        1..=3 => 1,
        4..=10 => 2,
        11..=25 => 3,
        _ => 4,
    };
    Nb { lvl, last }
}

// ---------------------------------------------------------------- AIQ4 sign prediction
/// Highest zigzag position whose sign is predicted.
const SGN_K: usize = 63;

/// Contribution of a unit coefficient (raster index) to the block's left column (0..8)
/// and top row (8..16) pixels.
fn boundary_basis() -> &'static [[f32; 16]; 64] {
    static B: std::sync::OnceLock<[[f32; 16]; 64]> = std::sync::OnceLock::new();
    B.get_or_init(|| {
        let d = dct();
        let mut b = [[0f32; 16]; 64];
        for i in 0..64 {
            let (v, u) = (i / 8, i % 8);
            for j in 0..8 {
                b[i][j] = d.basis(v, j) * d.basis(u, 0); // left column, row j
                b[i][8 + j] = d.basis(v, 0) * d.basis(u, j); // top row, column j
            }
        }
        b
    })
}

/// Sign prediction for the low frequencies of an 8x8 block (2026-11-21): a coefficient's
/// sign is guessed as the one that makes the block's left column / top row continue the
/// already decoded neighbour pixels best, given the DC and the coefficients before it.
/// The coder then only sends whether the guess was wrong, with an adaptive probability.
pub struct SignPred {
    /// neighbour pixels next to the left column (0..8) and top row (8..16), minus 128
    t: [f32; 16],
    /// 1 where that neighbour exists (same strip), else 0
    w: [f32; 16],
    step: [f32; 64],
    dc_pred: f32,
}

fn sign_pred(recon: &Plane, bx: usize, by: usize, step: &[f32; 64], dc_pred: f32) -> Option<SignPred> {
    if bx == 0 && by == 0 {
        return None;
    }
    let (mut t, mut w) = ([0f32; 16], [0f32; 16]);
    for j in 0..8 {
        if bx > 0 {
            t[j] = recon.d[(by * 8 + j) * recon.w + bx * 8 - 1] - 128.0;
            w[j] = 1.0;
        }
        if by > 0 {
            t[8 + j] = recon.d[(by * 8 - 1) * recon.w + bx * 8 + j] - 128.0;
            w[8 + j] = 1.0;
        }
    }
    Some(SignPred { t, w, step: *step, dc_pred })
}

/// Bits needed to send a mode index out of n.
#[inline]
pub fn mode_bits(n: usize) -> u32 {
    match n {
        0 | 1 => 0,
        2 => 1,
        3 | 4 => 2,
        5..=8 => 3,
        _ => 4,
    }
}

#[inline]
fn band(k: usize) -> usize {
    if k < 16 {
        k
    } else {
        16 + ((k - 16) / 8).min(5)
    }
}

#[inline]
fn bandc(k: usize) -> usize {
    match k {
        0..=2 => 0,
        3..=9 => 1,
        10..=27 => 2,
        _ => 3,
    }
}

// ---------------------------------------------------------------- symmetric primitives
/// Exp-Golomb with adaptive prefix bits and bypass suffix bits.
fn code_eg<C: Coder>(c: &mut C, ctx: &mut [u16], v: u32) -> u32 {
    let n_enc = 31 - (v.saturating_add(1)).leading_zeros(); // floor(log2(v+1))
    let mut n = 0u32;
    let last = ctx.len() - 1;
    loop {
        let more = c.bit(&mut ctx[(n as usize).min(last)], (n < n_enc) as u32);
        if more == 0 || n >= 30 {
            break;
        }
        n += 1;
    }
    let vv = v.wrapping_add(1);
    let mut r = 1u32;
    for i in (0..n).rev() {
        let b = c.bypass((vv >> i) & 1);
        r = (r << 1) | b;
    }
    r - 1
}

/// 6-bit binary tree (values 0..63).
fn code_tree6<C: Coder>(c: &mut C, ctx: &mut [u16; 64], v: u32) -> u32 {
    let mut node = 1usize;
    for i in (0..6).rev() {
        let b = c.bit(&mut ctx[node], (v >> i) & 1);
        node = node * 2 + b as usize;
    }
    (node - 64) as u32
}

/// Binary tree with `nb` levels; contexts are the tree nodes (1..2^nb-1).
fn code_mode<C: Coder>(c: &mut C, ctx: &mut [u16; 15], nb: u32, m: usize) -> usize {
    let mut node = 1usize;
    for i in (0..nb).rev() {
        let b = c.bit(&mut ctx[node - 1], ((m >> i) & 1) as u32);
        node = node * 2 + b as usize;
    }
    node - (1 << nb)
}

/// Codes one quantized block. q is in zigzag order, q[0] = DC prediction residual.
/// Encoder: q is read. Decoder: q must be all zeros and is filled in.
/// `nb`: AIQ4 neighbour contexts; None = the AIQ2/AIQ3 contexts.
/// `sp`: AIQ4 sign prediction (None = signs are sent as plain bits).
fn code_block<C: Coder>(c: &mut C, cx: &mut Ctx, mode: usize, q: &mut [i32; 64], nb: Option<&Nb>, sp: Option<&SignPred>) {
    // DC residual
    let nz = c.bit(&mut cx.dc_nz[mode], (q[0] != 0) as u32);
    if nz == 1 {
        let s = c.bypass((q[0] < 0) as u32);
        let m = code_eg(c, &mut cx.dc_eg[mode], q[0].unsigned_abs().saturating_sub(1)) + 1;
        q[0] = if s == 1 { -(m as i32) } else { m as i32 };
    }
    // AIQ4 sign prediction: boundary pixels of the partial reconstruction so far
    let bb = boundary_basis();
    let mut bnd = [0f32; 16];
    if let Some(p) = sp {
        let dc = p.dc_pred + q[0] as f32 * p.step[0];
        for j in 0..16 {
            bnd[j] = dc * bb[0][j];
        }
    }
    // AC
    let mut last_enc = 0usize;
    for k in (1..64).rev() {
        if q[k] != 0 {
            last_enc = k;
            break;
        }
    }
    let last = match nb {
        Some(n) => code_tree6(c, &mut cx.last_n[mode][n.last as usize], last_enc as u32) as usize,
        None => code_tree6(c, &mut cx.last[mode], last_enc as u32) as usize,
    };
    for k in 1..=last {
        let n1 = (k >= 2 && q[k - 1] != 0) as usize;
        let n2 = (k >= 3 && q[k - 2] != 0) as usize;
        let nzc = n1 + n2;
        let sig = if k == last {
            1
        } else {
            let ctx = match nb {
                Some(n) => &mut cx.sig_n[mode][band(k)][n.lvl[k] as usize][nzc],
                None => &mut cx.sig[mode][band(k)][nzc],
            };
            c.bit(ctx, (q[k] != 0) as u32)
        };
        if sig == 1 {
            let bc = bandc(k);
            let a = q[k].unsigned_abs().saturating_sub(1);
            let gctx = match nb {
                Some(n) => &mut cx.gt1_n[mode][bc][n.lvl[k] as usize][nzc],
                None => &mut cx.gt1[mode][bc][nzc],
            };
            let g = c.bit(gctx, (a > 0) as u32);
            let mag = if g == 1 { 2 + code_eg(c, &mut cx.mag[mode][bc], a.saturating_sub(1)) } else { 1 };
            let s = match sp {
                Some(p) if k <= SGN_K => {
                    let i = ZIGZAG[k];
                    let amp = mag as f32 * p.step[i];
                    let (mut dot, mut vv) = (0f32, 0f32);
                    for j in 0..16 {
                        let v = bb[i][j] * amp;
                        dot += p.w[j] * v * (p.t[j] - bnd[j]);
                        vv += p.w[j] * v * v;
                    }
                    let guess = (dot < 0.0) as u32; // 1 = negative
                    let r = dot.abs() / (vv + 1e-6);
                    let conf = if r < 0.5 { 0 } else if r < 1.5 { 1 } else { 2 };
                    let mc = (mag as usize - 1).min(2);
                    let kc = if k <= 2 { 0 } else if k <= 14 { 1 } else { 2 };
                    let wrong = c.bit(&mut cx.sgn[conf][mc][kc], ((q[k] < 0) as u32) ^ guess);
                    let s = wrong ^ guess;
                    let sv = if s == 1 { -amp } else { amp };
                    for j in 0..16 {
                        bnd[j] += bb[i][j] * sv;
                    }
                    s
                }
                _ => c.bypass((q[k] < 0) as u32),
            };
            q[k] = if s == 1 { -(mag as i32) } else { mag as i32 };
        } else {
            q[k] = 0;
        }
    }
}

// ---------------------------------------------------------------- quantization
pub struct QBlock {
    q: [i32; 64],
    /// dequantized coefficients, raster order
    rec: [f32; 64],
    dist: f32,
}

/// Encoder-only experiments (no format change): AIQ_DZ = dead zone for AC coefficients
/// (0 = plain rounding; 0.2 = magnitudes below 0.7 steps become 0, ...); AIQ_SIZE_BLUR =
/// box-blur radius of the reference the block-size decision compares against (0 = off), so
/// fine grain does not count as detail that only 8x8 blocks can keep.
fn dead_zone() -> f32 {
    static T: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("AIQ_DZ").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0))
}

fn filter_ref_blur() -> usize {
    static T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("AIQ_FILTER_REF_BLUR").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

fn size_blur() -> usize {
    static T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("AIQ_SIZE_BLUR").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// Rounding of an AC coefficient (in step units) with the dead zone.
#[inline]
fn round_ac(x: f32, dz: f32) -> f32 {
    if dz == 0.0 {
        x.round() // exactly the old behaviour
    } else {
        x.signum() * (x.abs() + 0.5 - dz).floor().max(0.0)
    }
}

/// Box-blurred copy of a plane (radius r): the reference for the block-size decision.
fn blur_plane(p: &Plane, r: usize) -> Plane {
    let (w, h) = (p.w, p.h);
    let n = (2 * r + 1) as f32;
    let mut t = Plane::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let mut s = 0.0;
            for k in 0..=2 * r {
                s += p.d[y * w + (x + k).saturating_sub(r).min(w - 1)];
            }
            t.d[y * w + x] = s / n;
        }
    }
    let mut o = Plane::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let mut s = 0.0;
            for k in 0..=2 * r {
                s += t.d[(y + k).saturating_sub(r).min(h - 1) * w + x];
            }
            o.d[y * w + x] = s / n;
        }
    }
    o
}

fn quantize(coef: &[f32; 64], step: &[f32; 64], dc_pred: f32) -> QBlock {
    let dz = dead_zone();
    let mut q = [0i32; 64];
    let mut rec = [0f32; 64];
    let r = ((coef[0] - dc_pred) / step[0]).round();
    q[0] = r as i32;
    rec[0] = dc_pred + r * step[0];
    let d0 = coef[0] - rec[0];
    let mut dist = d0 * d0;
    for k in 1..64 {
        let i = ZIGZAG[k];
        let v = round_ac(coef[i] / step[i], dz);
        q[k] = v as i32;
        rec[i] = v * step[i];
        let d = coef[i] - rec[i];
        dist += d * d;
    }
    QBlock { q, rec, dist }
}

/// AIQ_RDOQ: lambda of the rate-distortion optimised quantization, in squared step units per
/// bit (encoder only, no format change; 0 = plain rounding).
pub fn rdoq_lambda() -> f32 {
    static T: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("AIQ_RDOQ").ok().and_then(|v| v.parse().ok()).filter(|v: &f32| v.is_finite() && *v >= 0.0).unwrap_or(RDOQ_DEFAULT)
    })
}
/// Default RDOQ lambda (squared steps per bit). Kodak 24, 8 qualities, vs JPEG (2026-11-23):
/// aiq_v3 PSNR-RGB -39.7 -> -41.7 %, SSIM -28.7 -> -29.7 %, SSIMULACRA2 -25.2 -> -28.9 %;
/// aiq_v4 -21.7 -> -21.3 %, -19.3 -> -19.5 %, -42.7 -> -44.3 %. (Distortion in pixel units
/// instead of step units was clearly worse on aiq_v4's PSNR-HVS tables.)
pub const RDOQ_DEFAULT: f32 = 0.03;

/// Greedy RDOQ of one block: from the highest-frequency non-zero AC coefficient down to k = 1,
/// lower a magnitude by one when (x - q)^2 + lam * bits gets smaller. `x` = coefficient / step
/// in zigzag order (index 0, the DC, is left alone); `bits` estimates the block's bits with the
/// coder's current contexts. Returns whether anything changed.
fn rdoq(q: &mut [i32], x: &[f32], lam: f32, bits: &mut dyn FnMut(&[i32]) -> f32) -> bool {
    let mut b0 = bits(q);
    let mut changed = false;
    for k in (1..q.len()).rev() {
        let a = q[k];
        if a == 0 {
            continue;
        }
        let c = a - a.signum();
        let dd = (x[k] - c as f32).powi(2) - (x[k] - a as f32).powi(2);
        q[k] = c;
        let b1 = bits(q);
        if dd + lam * (b1 - b0) < 0.0 {
            b0 = b1;
            changed = true;
        } else {
            q[k] = a;
        }
    }
    changed
}

fn dequantize(q: &[i32; 64], step: &[f32; 64], dc_pred: f32) -> [f32; 64] {
    let mut rec = [0f32; 64];
    rec[0] = dc_pred + q[0] as f32 * step[0];
    for k in 1..64 {
        let i = ZIGZAG[k];
        rec[i] = q[k] as f32 * step[i];
    }
    rec
}

/// DC prediction from the left / upper neighbours' DCs (8x8-equivalent units).
/// `med` (AIQ4 flags bit 6): the median edge detector of LOCO-I / JPEG-LS,
/// median(left, above, left + above - upper-left), which follows gradients and picks
/// one side at an edge; otherwise the average of left and above (AIQ2/AIQ3).
#[inline]
fn dc_pred(dcs: &[f32], bw: usize, bx: usize, by: usize, med: bool) -> f32 {
    let i = by * bw + bx;
    match (bx > 0, by > 0) {
        (true, true) if med => {
            let (a, b, c) = (dcs[i - 1], dcs[i - bw], dcs[i - bw - 1]);
            if c >= a.max(b) {
                a.min(b)
            } else if c <= a.min(b) {
                a.max(b)
            } else {
                a + b - c
            }
        }
        (true, true) => 0.5 * (dcs[i - 1] + dcs[i - bw]),
        (true, false) => dcs[i - 1],
        (false, true) => dcs[i - bw],
        _ => 0.0,
    }
}

#[inline]
fn mode_ctx(left: Option<u8>, above: Option<u8>) -> usize {
    left.map_or(NONE, |m| m as usize) * (MAX_MODES + 1) + above.map_or(NONE, |m| m as usize)
}

fn write_block(recon: &mut Plane, bx: usize, by: usize, px: &[f32; 64]) {
    for y in 0..8 {
        let row = (by * 8 + y) * recon.w + bx * 8;
        for x in 0..8 {
            recon.d[row + x] = px[y * 8 + x] + 128.0;
        }
    }
}

// ---------------------------------------------------------------- distortion metrics
/// AIQ_MIX = w (encoder / teacher switch, default 0.45 since aiq_v5): the SSIM metric's distortion
/// becomes (1 - w) * SSIM loss + w * SSE (both in SSE units), so the choices keep flat areas' accuracy.
pub(crate) const DEFAULT_MIX: f32 = 0.45;
fn mix_w() -> f32 {
    static T: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("AIQ_MIX").ok().and_then(|v| v.parse().ok()).filter(|w: &f32| (0.0..=1.0).contains(w)).unwrap_or(DEFAULT_MIX))
}

/// AIQ_CHROMA_CAP = i (encoder test switch): cap on the model's chroma table index (default none).
fn chroma_cap() -> Option<usize> {
    static C: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("AIQ_CHROMA_CAP").ok().and_then(|v| v.parse().ok()))
}

/// AIQ_CHROMA_HQ = q (encoder test switch): from this quality on, the model's chroma cap is 5.
fn chroma_hq() -> u8 {
    static C: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("AIQ_CHROMA_HQ").ok().and_then(|v| v.parse().ok()).unwrap_or(90))
}

#[inline]
fn mixd(ssim_loss: f32, sse: f32) -> f32 {
    let w = mix_w();
    if w == 0.0 { ssim_loss } else { (1.0 - w) * ssim_loss + w * sse }
}

/// What the oracle minimises on the luma plane (chroma always uses SSE).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Metric {
    Sse,
    /// 1 - SSIM of the 8x8 block, scaled to SSE-like units (see `ssim_norm`).
    Ssim,
}

const C1: f32 = 6.5025; // (0.01*255)^2
const C2: f32 = 58.5225; // (0.03*255)^2

/// SSIM of two 8x8 blocks given as (pixel - 128).
#[inline]
fn block_ssim(a: &[f32; 64], b: &[f32; 64]) -> f32 {
    let (mut sa, mut sb, mut saa, mut sbb, mut sab) = (0f32, 0f32, 0f32, 0f32, 0f32);
    for i in 0..64 {
        let x = a[i] + 128.0;
        let y = (b[i] + 128.0).clamp(0.0, 255.0);
        sa += x;
        sb += y;
        saa += x * x;
        sbb += y * y;
        sab += x * y;
    }
    let n = 64.0;
    let (ma, mb) = (sa / n, sb / n);
    let va = (saa / n - ma * ma).max(0.0);
    let vb = (sbb / n - mb * mb).max(0.0);
    let cov = sab / n - ma * mb;
    ((2.0 * ma * mb + C1) * (2.0 * cov + C2)) / ((ma * ma + mb * mb + C1) * (va + vb + C2))
}

/// SSIM of the 8x8 window that starts (dx, dy) pixels left of / above the block at
/// (x0, y0): its pixels inside the block come from the candidate `px`, the others from
/// the already reconstructed left / upper neighbours (oracleb: sees blocking at edges).
fn edge_window_ssim(p: &Plane, recon: &Plane, px: &[f32; 64], x0: usize, y0: usize, dx: usize, dy: usize) -> f32 {
    let (wx, wy) = (x0 - dx, y0 - dy);
    let mut a = [0f32; 64];
    let mut b = [0f32; 64];
    for j in 0..8 {
        for i in 0..8 {
            let (x, y) = (wx + i, wy + j);
            a[j * 8 + i] = p.at(x, y) - 128.0;
            b[j * 8 + i] = if x >= x0 && y >= y0 { px[(y - y0) * 8 + (x - x0)] } else { recon.d[y * recon.w + x] - 128.0 };
        }
    }
    block_ssim(&a, &b)
}

/// Scale that turns (1 - SSIM) into SSE-like units for the whole plane:
/// 64 * (2 * mean block variance + C2). For a block of average variance (1-SSIM)*norm ~ SSE,
/// so the same lambda range works for both metrics.
fn ssim_norm(p: &Plane, bw: usize, bh: usize) -> f32 {
    let mut tot = 0f64;
    for by in 0..bh {
        for bx in 0..bw {
            let (mut s, mut ss) = (0f32, 0f32);
            for y in 0..8 {
                for x in 0..8 {
                    let v = p.at(bx * 8 + x, by * 8 + y);
                    s += v;
                    ss += v * v;
                }
            }
            tot += (ss / 64.0 - (s / 64.0) * (s / 64.0)).max(0.0) as f64;
        }
    }
    let mv = (tot / (bw * bh).max(1) as f64) as f32;
    64.0 * (2.0 * mv + C2)
}

/// Image-level model input: log of the SSIM scale (0 when SSE is used).
#[inline]
pub fn global_feature(norm: f32) -> f32 {
    if norm > 0.0 {
        norm.ln() - 11.0
    } else {
        0.0
    }
}

// ---------------------------------------------------------------- plane encode / decode
#[derive(Clone, Copy)]
pub struct EncodeParams<'a> {
    pub q: u8,
    pub k_lambda: f32,
    pub metric: Metric,
    pub set: &'a TableSet,
    pub strategy: &'a Strategy,
    /// Collect training samples with this probability per block (oracle only).
    pub sample_rate: f32,
    pub seed: u64,
    /// Decoder-side deblocking filter (see deblock.rs): the encoder picks a level per
    /// plane kind and writes an AIQ3 file; with every level 0 the file stays AIQ2.
    pub deblock: bool,
    /// Big blocks: every 2x2 group of 8x8 blocks may be coded as one 16x16 block
    /// (AIQ3, flags bit 4). The oracle decides by cost; the model when the four 8x8
    /// blocks would keep (almost) nothing but their DC.
    pub big: bool,
    /// 32x32 blocks: every 4x4 group may be one 32x32 block, decided by cost (AIQ4, flags bit 5).
    pub big32: bool,
    /// Median (MED) DC prediction instead of the left/above average (AIQ4, flags bit 6).
    pub dcmed: bool,
    /// Edge-preserving filter in the decoder (AIQ4, flags bit 7 + one byte of levels).
    pub epf: bool,
    /// Gradient restoration in the decoder (AIQ5, feature bit 0): flat blocks get the
    /// gentle slope their neighbours imply, within what the file allows (see restore_gradients).
    pub grad: bool,
    /// Finer DC steps for 16x16 / 32x32 blocks (AIQ5, feature bit 1; see dc_factor).
    pub dcfine: bool,
    /// Full-resolution 4:4:4 chroma (AIQ6, feature bit 2): no 2x chroma subsampling.
    pub full_chroma: bool,
    /// XYB colour space (AIQ6, feature bit 3): JPEG XL's opsin space, Y / X / B-Y planes.
    pub xyb: bool,
    /// Chroma-from-luma (AIQ6, feature bit 4): chroma predicted per 16x16 block from the luma
    /// reconstruction, only the residual is coded.
    pub cfl: bool,
    /// AIQ4/AIQ6 strips (2026-11-21): luma pixel rows per horizontal strip (a multiple of 32;
    /// 0 = whole planes). Every strip of every plane is coded on its own (own range coder and
    /// contexts, no prediction from the strip above), so encoder and decoder can work on all
    /// strips at the same time. With 0 and any of big32 / dcmed / epf / grad / dcfine the
    /// file is AIQ6 with one strip per plane; with 0 and none of them AIQ2/AIQ3 as before.
    pub strip: usize,
}

/// Model path: a 2x2 group whose four 8x8 blocks keep more nonzero AC coefficients than
/// this is clearly detailed and stays 8x8 without trying 16x16 (saves time).
/// AIQ_BIG_T overrides it for experiments.
fn big_t_max() -> usize {
    static T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("AIQ_BIG_T").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX))
}

/// The 8x8 quadrant (dx, dy) of two 16x16 pixel blocks.
fn quad8(a: &[f32; 256], b: &[f32; 256], dx: usize, dy: usize) -> ([f32; 64], [f32; 64]) {
    let (mut qa, mut qb) = ([0f32; 64], [0f32; 64]);
    for y in 0..8 {
        for x in 0..8 {
            let i = (dy * 8 + y) * 16 + dx * 8 + x;
            qa[y * 8 + x] = a[i];
            qb[y * 8 + x] = b[i];
        }
    }
    (qa, qb)
}

/// Quantizer step of every block (first AC step of its mode): the deblocking strength scale.
fn block_steps(set: &TableSet, kind: PlaneKind, q: u8, modes: &[u8]) -> Vec<f32> {
    let t = tables(set, kind, q, 0.0);
    modes.iter().map(|&m| t.step[(m as usize).min(set.n() - 1)][1]).collect()
}

/// Orthonormal DCT-II basis of size n for frequencies 0..=GRAD_K: c[x][k] (pixel x, frequency k).
/// NOTE: the exact f32 arithmetic of `restore_gradients` is part of the AIQ5 format (the encoder
/// and every decoder must compute the same pixels); freeze it before AIQ5 files are published.
fn grad_basis(n: usize) -> Vec<[f32; GRAD_K + 1]> {
    (0..n)
        .map(|x| {
            let mut b = [0f32; GRAD_K + 1];
            for (k, v) in b.iter_mut().enumerate() {
                let a = if k == 0 { (1.0 / n as f64).sqrt() } else { (2.0 / n as f64).sqrt() };
                *v = (a * (std::f64::consts::PI * (2 * x + 1) as f64 * k as f64 / (2 * n) as f64).cos()) as f32;
            }
            b
        })
        .collect()
}

/// Highest horizontal / vertical frequency gradient restoration may fill in (0..=2: slope
/// and gentle curvature; finer detail is never invented).
const GRAD_K: usize = 2;
/// Smoothness gate: a region may hold AC energy of at most this many coefficients of one step.
const GRAD_SMOOTH: f32 = 6.0;

/// Gradient restoration (AIQ5 feature bit 0; runs on the reconstruction before EPF and
/// deblocking, identically in the encoder and the decoder).
///
/// At low quality a smooth sky keeps little more than each block's DC: the gentle slope inside
/// a block is quantized away and the sky turns into visible squares (8x8, 16x16 or 32x32).
/// For every block this builds a bilinear surface through the means of the block and of its
/// 8 same-size neighbours and looks at the block's lowest frequencies (up to GRAD_K in each
/// direction). Every such coefficient that the file left at 0 is set to the surface's value,
/// clamped to +-0.49 steps, i.e. to a value that would still have been quantized to 0; every
/// coefficient the file did send stays exactly as decoded, and so does the DC. So the result
/// never contradicts the file; among the images the file allows it picks the smooth one.
/// The block means themselves are quantized too (a sky then shows squares one DC step lighter
/// or darker than their neighbours), so first every block's mean moves towards the average of
/// its neighbours, by at most 0.49 DC steps (again inside the file's rounding cell).
/// A neighbour more than 2.5 DC steps away (an edge: a mountain next to the sky) does not pull.
/// Only smooth places take part: the block itself and every neighbour region must be nearly
/// flat (pixel variance at most GRAD_SMOOTH quantization steps' worth of AC energy), so
/// textures (leaves, rock, grain) are left exactly as decoded.
/// Returns true when it changed any pixel (the encoder then sets the AIQ5 feature bit; otherwise
/// the file can stay AIQ4, which older readers open).
pub fn restore_gradients(p: &mut Plane, units: &[u8], modes: &[u8], t: &Tables, dcfine: bool) -> bool {
    let (w, h) = (p.w, p.h);
    let (bw, bh) = (w / 8, h / 8);
    if bw == 0 || bh == 0 || units.len() < bw * bh || modes.len() < bw * bh || t.step.is_empty() {
        return false;
    }
    // 8x8 cell means and second moments, all taken from the unmodified reconstruction. The
    // moments are summed in f64 around 128 (in f32 around 0, E[x^2] - m^2 at brightness ~250
    // cancelled to rounding noise that was larger than the smoothness gate at high quality).
    let mut mean = vec![0f32; bw * bh];
    let mut m1 = vec![0f64; bw * bh];
    let mut m2 = vec![0f64; bw * bh];
    for by in 0..bh {
        for bx in 0..bw {
            let (mut s, mut s1, mut s2) = (0f32, 0f64, 0f64);
            for y in 0..8 {
                let row = (by * 8 + y) * w + bx * 8;
                for &v in &p.d[row..row + 8] {
                    s += v;
                    let c = v as f64 - 128.0;
                    s1 += c;
                    s2 += c * c;
                }
            }
            let j = by * bw + bx;
            mean[j] = s / 64.0;
            m1[j] = s1 / 64.0;
            m2[j] = s2 / 64.0;
        }
    }
    // a region (x0, y0, n cells) is smooth when its pixel variance around its own mean stays
    // below GRAD_SMOOTH coefficients of step s spread over the region
    let smooth = |x0: usize, y0: usize, n: usize, s: f32| -> bool {
        let (mut sm, mut sv) = (0f64, 0f64);
        for cy in y0..y0 + n {
            for cx in x0..x0 + n {
                let j = cy * bw + cx;
                sm += m1[j];
                sv += m2[j];
            }
        }
        let k = (n * n) as f64;
        let (m, ex2) = (sm / k, sv / k);
        (ex2 - m * m).max(0.0) <= GRAD_SMOOTH as f64 * (s as f64) * (s as f64) / (64.0 * k)
    };
    let nmodes = t.step.len();
    // the unit each 8x8 cell belongs to: (top-left cell, size in cells)
    let unit_of = |bx: usize, by: usize| -> (usize, usize, usize) {
        let n = match units[by * bw + bx] {
            0 => 1,
            1 => 2,
            _ => 4,
        };
        let (x0, y0) = (bx - bx % n, by - by % n);
        if x0 + n > bw || y0 + n > bh { (bx, by, 1) } else { (x0, y0, n) }
    };
    let region = |field: &[f32], x0: isize, y0: isize, n: usize| -> Option<f32> {
        if x0 < 0 || y0 < 0 || x0 as usize + n > bw || y0 as usize + n > bh {
            return None;
        }
        let mut s = 0f32;
        for cy in y0 as usize..y0 as usize + n {
            for cx in x0 as usize..x0 as usize + n {
                s += field[cy * bw + cx];
            }
        }
        Some(s / (n * n) as f32)
    };
    // smoothed means: every unit's mean moves towards its near neighbours' average
    let mut mean2 = mean.clone();
    for by in 0..bh {
        for bx in 0..bw {
            let (x0, y0, n) = unit_of(bx, by);
            if (x0, y0) != (bx, by) {
                continue;
            }
            let i = by * bw + bx;
            let step = &t.step[(modes[i] as usize).min(nmodes - 1)];
            let dcs = step[0] / 8.0;
            let sac = step[1];
            if !smooth(bx, by, n, sac) {
                continue;
            }
            let m0 = region(&mean, bx as isize, by as isize, n).unwrap();
            let (mut s, mut k) = (0f32, 0f32);
            for dj in -1isize..=1 {
                for di in -1isize..=1 {
                    if di == 0 && dj == 0 {
                        continue;
                    }
                    let (nx, ny) = (bx as isize + di * n as isize, by as isize + dj * n as isize);
                    if let Some(v) = region(&mean, nx, ny, n) {
                        if (v - m0).abs() <= 2.5 * dcs && smooth(nx as usize, ny as usize, n, sac) {
                            s += v;
                            k += 1.0;
                        }
                    }
                }
            }
            if k > 0.0 {
                let target = (m0 + s) / (k + 1.0);
                // inside this block's rounding cell (finer for big blocks with "fine DC")
                let l = 0.49 * dcs * dc_factor(n, dcfine);
                let m1 = m0 + (target - m0).clamp(-l, l);
                for cy in by..by + n {
                    for cx in bx..bx + n {
                        mean2[cy * bw + cx] = mean[cy * bw + cx] + (m1 - m0);
                    }
                }
            }
        }
    }
    let bases = [grad_basis(8), grad_basis(16), grad_basis(32)];
    let debug = std::env::var("AIQ_GRAD_DEBUG").is_ok();
    let (mut c_units, mut c_done, mut c_coef) = ([0usize; 3], [0usize; 3], 0usize);
    let mut surf = vec![0f32; 32 * 32];
    for by in 0..bh {
        for bx in 0..bw {
            let i = by * bw + bx;
            // unit size in cells; only the unit's top-left cell does the work
            let (n, kind) = match units[i] {
                0 => (1, 0),
                1 => (2, 1),
                _ => (4, 2),
            };
            if bx % n != 0 || by % n != 0 || bx + n > bw || by + n > bh {
                continue;
            }
            c_units[kind] += 1;
            let nn = 8 * n;
            let sac = t.step[(modes[i] as usize).min(nmodes - 1)][1];
            if !smooth(bx, by, n, sac) {
                continue;
            }
            let m_orig = region(&mean, bx as isize, by as isize, n).unwrap();
            let m0 = region(&mean2, bx as isize, by as isize, n).unwrap();
            let dshift = m0 - m_orig;
            let step = &t.step[(modes[i] as usize).min(nmodes - 1)];
            // the DC step in pixel-mean units is step[0] / 8 for every block size
            let near = 2.5 * step[0] / 8.0;
            // means of the 3x3 same-size regions around the block (missing or edge -> centre)
            let mut m = [[m0; 3]; 3];
            let mut any = false;
            for dj in 0..3usize {
                for di in 0..3usize {
                    if di == 1 && dj == 1 {
                        continue;
                    }
                    let (x0, y0) = (bx as isize + (di as isize - 1) * n as isize, by as isize + (dj as isize - 1) * n as isize);
                    if x0 < 0 || y0 < 0 || x0 as usize + n > bw || y0 as usize + n > bh {
                        continue;
                    }
                    let v = region(&mean2, x0, y0, n).unwrap();
                    if (v - m0).abs() <= near && smooth(x0 as usize, y0 as usize, n, sac) {
                        m[dj][di] = v;
                        any |= v != m0;
                    }
                }
            }
            if !any && dshift == 0.0 {
                continue;
            }
            // bilinear surface between the block centre and the neighbour centres
            for y in 0..nn {
                let v = (y as f32 + 0.5) / nn as f32 - 0.5;
                let (sy, wy) = (if v >= 0.0 { 2 } else { 0 }, v.abs());
                for x in 0..nn {
                    let u = (x as f32 + 0.5) / nn as f32 - 0.5;
                    let (sx, wx) = (if u >= 0.0 { 2 } else { 0 }, u.abs());
                    surf[y * nn + x] = (1.0 - wx) * (1.0 - wy) * m[1][1] + wx * (1.0 - wy) * m[1][sx] + (1.0 - wx) * wy * m[sy][1] + wx * wy * m[sy][sx];
                }
            }
            let c = &bases[kind];
            // the block's and the surface's lowest coefficients (v = vertical, u = horizontal)
            let mut fb = [[0f32; GRAD_K + 1]; GRAD_K + 1];
            let mut fs = [[0f32; GRAD_K + 1]; GRAD_K + 1];
            for y in 0..nn {
                let row = (by * 8 + y) * w + bx * 8;
                let (mut rb, mut rs) = ([0f32; GRAD_K + 1], [0f32; GRAD_K + 1]);
                for x in 0..nn {
                    let (a, b) = (p.d[row + x], surf[y * nn + x]);
                    for u in 0..=GRAD_K {
                        rb[u] += a * c[x][u];
                        rs[u] += b * c[x][u];
                    }
                }
                for v in 0..=GRAD_K {
                    for u in 0..=GRAD_K {
                        fb[v][u] += rb[u] * c[y][v];
                        fs[v][u] += rs[u] * c[y][v];
                    }
                }
            }
            // fill the coefficients the file left at 0
            let mut add = [[0f32; GRAD_K + 1]; GRAD_K + 1];
            let mut changed = false;
            for v in 0..=GRAD_K {
                for u in 0..=GRAD_K {
                    if v == 0 && u == 0 {
                        continue;
                    }
                    // the step of raster coefficient (v, u) in this block size
                    let k = v * nn + u;
                    let s = match n {
                        1 => step[k],
                        2 => step16(step, k),
                        _ => step32(step, k),
                    };
                    if fb[v][u].abs() < 0.02 {
                        let l = 0.49 * s;
                        add[v][u] = fs[v][u].clamp(-l, l);
                        changed |= add[v][u] != 0.0;
                        c_coef += 1;
                    }
                }
            }
            if !changed && dshift == 0.0 {
                continue;
            }
            c_done[kind] += 1;
            for y in 0..nn {
                let row = (by * 8 + y) * w + bx * 8;
                let mut ry = [0f32; GRAD_K + 1];
                for u in 0..=GRAD_K {
                    for v in 0..=GRAD_K {
                        ry[u] += add[v][u] * c[y][v];
                    }
                }
                for x in 0..nn {
                    let mut d = dshift;
                    for u in 0..=GRAD_K {
                        d += ry[u] * c[x][u];
                    }
                    p.d[row + x] += d;
                }
            }
        }
    }
    if debug {
        eprintln!("grad {}x{}: units 8/16/32 {:?}, changed {:?}, zero low coefs filled {}", w, h, c_units, c_done, c_coef);
    }
    c_done.iter().any(|&n| n > 0)
}

pub struct PlaneOut {
    pub bytes: Vec<u8>,
    /// padded to a multiple of 8
    pub recon: Plane,
    pub mode_hist: [u64; MAX_MODES],
    pub samples: Vec<Sample>,
    /// chosen mode per block, raster order
    pub modes: Vec<u8>,
    /// per 8x8 block: 0 = 8x8, 1 = part of a 16x16 block, 2 = part of a 32x32 block
    pub units: Vec<u8>,
    /// estimated bits of the strength (mode) choices and of the block-size flags
    pub mode_bits: f64,
    pub flag_bits: f64,
}

#[inline]
fn hash01(seed: u64, i: u64) -> f32 {
    let mut x = seed ^ i.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x >> 40) as f32 / (1u64 << 24) as f32
}

pub fn encode_plane(p: &Plane, kind: PlaneKind, prm: &EncodeParams) -> PlaneOut {
    if let Strategy::Oracle(o) = prm.strategy {
        if o.two_pass && prm.set.n() > 1 {
            // pass 1 only provides the neighbours' modes for pass 2 (no samples from it)
            let first = encode_pass(p, kind, &EncodeParams { sample_rate: 0.0, ..*prm }, None, None);
            return encode_pass(p, kind, prm, Some(&first.modes), None);
        }
    }
    encode_pass(p, kind, prm, None, None)
}

/// One encoding pass. `prior` = every block's mode from an earlier pass (oracle2): the
/// oracle then also counts the bits its choice costs the right and lower neighbours.
/// `norm`: the image-wide texture level when `p` is only a strip of the plane (AIQ4/AIQ6).
/// With `prm.strip > 0` the AIQ4/AIQ6 coding is used (fast-start contexts, neighbour
/// contexts and sign prediction for 8x8 blocks).
fn encode_pass(p: &Plane, kind: PlaneKind, prm: &EncodeParams, prior: Option<&[u8]>, norm_in: Option<f32>) -> PlaneOut {
    let t: Tables = tables(prm.set, kind, prm.q, prm.k_lambda);
    let n = prm.set.n();
    let nb = mode_bits(n);
    // AIQ_CHROMA_CAP = i (test switch): highest table index the model may pick for chroma.
    // aiq_v4 needed a cap of n/2 (3.7x washed out subtle colours); aiq_v5 does not: on Kodak 24
    // vs JPEG XL, cap 4 -> none = +2.5/-6.2/-1.4/-12.5 % -> -3.9/-8.7/-8.3/-15.6 % (PSNR-YUV/RGB/SSIM/SSIM2).
    // At high q the app's chroma-SSIM floor prefers cap 5 (AIQ_CHROMA_HQ = q from which it applies).
    let model_cap = if kind == PlaneKind::Chroma {
        chroma_cap().unwrap_or(if prm.q >= chroma_hq() { 5 } else { n - 1 }).min(n - 1)
    } else {
        n - 1
    };
    let (bw, bh) = ((p.w + 7) / 8, (p.h + 7) / 8);
    let v4 = prm.strip > 0;
    let mut enc = Encoder::with_fast(v4);
    let mut cx = Ctx::new();
    let mut seen = vec![UNSEEN; if v4 { bw * bh } else { 0 }];
    let mut modes = vec![0u8; bw * bh];
    let mut dcs = vec![0f32; bw * bh];
    let mut recon = Plane::new(bw * 8, bh * 8);
    let mut hist = [0u64; MAX_MODES];
    let mut samples = Vec::new();
    let adaptive = prm.strategy.is_adaptive();
    let d = dct();
    let use_ssim = prm.metric == Metric::Ssim && kind == PlaneKind::Luma;
    // The oracle needs `norm` for the distortion; the model needs it as an input, because the
    // oracle's trade-off depends on this image-wide texture level (one cheap pass).
    let boundary = use_ssim && matches!(prm.strategy, Strategy::Oracle(o) if o.boundary);
    let norm = if use_ssim && matches!(prm.strategy, Strategy::Oracle(_) | Strategy::Model(_)) {
        norm_in.unwrap_or_else(|| ssim_norm(p, bw, bh))
    } else {
        0.0
    };
    let gfeat = global_feature(norm);
    // block-size decisions compare against this reference (a blurred copy with AIQ_SIZE_BLUR)
    let pref_owned = if size_blur() > 0 && (prm.big || prm.big32) { Some(blur_plane(p, size_blur())) } else { None };
    let pr: &Plane = pref_owned.as_ref().unwrap_or(p);
    let d16 = dct16();
    let d32 = crate::dct::dct32();
    let med = prm.dcmed;
    // 32x32 blocks build on the 16x16 ones (a 4x4 group that is not one 32x32 block is
    // coded as four 2x2 groups)
    let big16 = prm.big || prm.big32;
    // bits spent on side information, for the report only (estimated with the coder's current
    // probabilities just before each symbol is really coded)
    let (mut mode_bits, mut flag_bits) = (0f64, 0f64);
    let mut covered = vec![false; bw * bh];
    let mut units = vec![0u8; bw * bh];

    for by in 0..bh {
        for bx in 0..bw {
            let idx = by * bw + bx;
            if covered[idx] {
                continue; // inside a big block coded at its top-left position
            }
            if prm.big32 && bx % 4 == 0 && by % 4 == 0 && bx + 3 < bw && by + 3 < bh {
                let c32 = big32_ctx(&units, bw, bx, by);
                let pred = dc_pred(&dcs, bw, bx, by, med);
                let left = (bx > 0).then(|| modes[idx - 1]);
                let above = (by > 0).then(|| modes[idx - bw]);
                let mctx = mode_ctx(left, above);
                let lam = t.lambda;
                let mut blk32 = vec![0f32; 1024];
                for y in 0..32 {
                    for x in 0..32 {
                        blk32[y * 32 + x] = p.at(bx * 8 + x, by * 8 + y) - 128.0;
                    }
                }
                let mut blk32r = vec![0f32; 1024];
                for y in 0..32 {
                    for x in 0..32 {
                        blk32r[y * 32 + x] = pr.at(bx * 8 + x, by * 8 + y) - 128.0;
                    }
                }
                // cost of one 8x8 block with the strategy's table(s), no coder state change
                let cost8 = |cx: &mut Ctx, b8: &[f32; 64], c8: &[f32; 64], sp: f32, lm: Option<u8>, am: Option<u8>| -> (usize, f32, f32) {
                    let tries: Vec<usize> = match prm.strategy {
                        Strategy::Model(net) => {
                            let f = block_features(c8, &t.ref_step, sp);
                            vec![net.pick(&model_input(&f, block_mean(c8), gfeat, kind, prm.q, lm, am)).min(model_cap)]
                        }
                        Strategy::Rule(r) => vec![r.pick(kind, &block_features(c8, &t.ref_step, sp)).min(n - 1)],
                        Strategy::Fixed(m) => vec![(*m).min(n - 1)],
                        Strategy::Oracle(_) => (0..n).collect(),
                    };
                    let sctx = mode_ctx(lm, am);
                    let mut best = (0usize, 0f32, f32::MAX);
                    for m in tries {
                        let qb = quantize(c8, &t.step[m], sp);
                        let mut est = CostEst::new();
                        if adaptive {
                            code_mode(&mut est, &mut cx.mode[sctx], nb, m);
                        }
                        let mut tmp = qb.q;
                        code_block(&mut est, cx, m, &mut tmp, None, None);
                        let dist = if use_ssim { mixd((1.0 - block_ssim(b8, &d.inverse(&qb.rec))) * norm, qb.dist) } else { qb.dist };
                        let j = dist + lam * est.bits;
                        if j < best.2 {
                            best = (m, qb.rec[0], j);
                        }
                    }
                    best
                };
                // the strategy's candidate tables for a big block, given its 8x8 picks
                let big_cands = |picks: &[usize]| -> Vec<usize> {
                    match prm.strategy {
                        Strategy::Oracle(_) => (0..n).collect(),
                        Strategy::Model(_) => {
                            let avg = ((picks.iter().sum::<usize>() + picks.len() / 2) / picks.len().max(1)).min(model_cap);
                            if avg + 1 <= model_cap { vec![avg, avg + 1] } else { vec![avg] }
                        }
                        // no-AI baseline: big blocks allowed, but always with its one table
                        Strategy::Fixed(m) => vec![(*m).min(n - 1)],
                        _ => vec![],
                    }
                };
                // In 4:2:0 a 32x32 chroma block covers 64x64 image pixels and smears small colours;
                // skip 32x32 on 4:2:0 chroma (still writing the 0 flag bit so AIQ6 stays compatible).
                let allow_big32 = kind == PlaneKind::Luma || prm.full_chroma;
                let choice: Option<(usize, QBlock32)> = if !allow_big32 {
                    None
                } else {
                // --- not 32x32: the four 2x2 groups in Z order, each the cheaper of four
                // 8x8 blocks and one 16x16 block (neighbours: simulated inside, real outside)
                // Cheap first check: AC coefficients that would survive even the coarsest
                // table. A detailed area has many and never becomes one 32x32 block, so the
                // expensive estimate below is skipped there.
                let coarse = &t.step[n - 1];
                let mut detail = 0usize;
                for ly in 0..4 {
                    for lx in 0..4 {
                        let mut b8 = [0f32; 64];
                        for y in 0..8 {
                            for x in 0..8 {
                                b8[y * 8 + x] = blk32[(ly * 8 + y) * 32 + lx * 8 + x];
                            }
                        }
                        let c8 = d.forward(&b8);
                        detail += (1..64).filter(|&k| c8[k].abs() > 0.5 * coarse[k]).count();
                    }
                }
                if detail <= big32_max_detail() {
                let mut lmode = [[None::<u8>; 4]; 4];
                let mut ldc = [[0f32; 4]; 4];
                let nbr = |lx: usize, ly: usize, lmode: &[[Option<u8>; 4]; 4], ldc: &[[f32; 4]; 4]| {
                    let l = if lx > 0 {
                        (lmode[ly][lx - 1], Some(ldc[ly][lx - 1]))
                    } else if ly == 0 && bx > 0 {
                        (Some(modes[idx - 1]), Some(dcs[idx - 1]))
                    } else {
                        (None, None)
                    };
                    let a = if ly > 0 {
                        (lmode[ly - 1][lx], Some(ldc[ly - 1][lx]))
                    } else if by > 0 {
                        (Some(modes[idx - bw + lx]), Some(dcs[idx - bw + lx]))
                    } else {
                        (None, None)
                    };
                    let sp = match (l.1, a.1) {
                        (Some(x), Some(y)) => 0.5 * (x + y),
                        (Some(x), None) => x,
                        (None, Some(y)) => y,
                        _ => 0.0,
                    };
                    (l.0, a.0, sp)
                };
                let mut j_not = 0f32;
                let mut picks_all = Vec::with_capacity(16);
                // groups that came out cheaper as one 16x16 block: a 32x32 block is only
                // tried when all four did (smooth area), which keeps the encoder fast
                let mut smooth_groups = 0usize;
                for (gx, gy) in [(0usize, 0usize), (2, 0), (0, 2), (2, 2)] {
                    let mut j8 = 0f32;
                    let mut picks = Vec::with_capacity(4);
                    for &(dx, dy) in QUAD.iter() {
                        let (lx, ly) = (gx + dx, gy + dy);
                        let (lm, am, sp) = nbr(lx, ly, &lmode, &ldc);
                        let mut b8 = [0f32; 64];
                        for y in 0..8 {
                            for x in 0..8 {
                                b8[y * 8 + x] = blk32[(ly * 8 + y) * 32 + lx * 8 + x];
                            }
                        }
                        let mut b8r = [0f32; 64];
                        for y in 0..8 {
                            for x in 0..8 {
                                b8r[y * 8 + x] = blk32r[(ly * 8 + y) * 32 + lx * 8 + x];
                            }
                        }
                        let (m, dc, j) = cost8(&mut cx, &b8r, &d.forward(&b8), sp, lm, am);
                        lmode[ly][lx] = Some(m as u8);
                        ldc[ly][lx] = dc;
                        j8 += j;
                        picks.push(m);
                    }
                    picks_all.extend_from_slice(&picks);
                    // the same group as one 16x16 block
                    let (glm, gam, gp) = nbr(gx, gy, &lmode, &ldc);
                    let gctx = mode_ctx(glm, gam);
                    let mut b16 = [0f32; 256];
                    let mut b16r = [0f32; 256];
                    for y in 0..16 {
                        for x in 0..16 {
                            b16[y * 16 + x] = blk32[(gy * 8 + y) * 32 + gx * 8 + x];
                            b16r[y * 16 + x] = blk32r[(gy * 8 + y) * 32 + gx * 8 + x];
                        }
                    }
                    let c16 = d16.forward(&b16);
                    let mut best16: Option<(usize, f32, f32)> = None;
                    for m in big_cands(&picks) {
                        let qb = quantize16(&c16, &t.step[m], gp, dc_factor(2, prm.dcfine));
                        let mut est = CostEst::new();
                        if adaptive {
                            code_mode(&mut est, &mut cx.mode[gctx], nb, m);
                        }
                        let mut tmp = qb.q;
                        code_block16(&mut est, &mut cx, m, &mut tmp);
                        let dist = if use_ssim { mixd(tiles_ssim_loss(&b16r, &d16.inverse(&qb.rec), 16) * norm, qb.dist) } else { qb.dist };
                        let j = dist + lam * est.bits;
                        if best16.map_or(true, |b| j < b.2) {
                            best16 = Some((m, qb.dc8, j));
                        }
                    }
                    match best16 {
                        Some((m, dc8, j16)) if j16 < j8 => {
                            for &(dx, dy) in QUAD.iter() {
                                lmode[gy + dy][gx + dx] = Some(m as u8);
                                ldc[gy + dy][gx + dx] = dc8;
                            }
                            j_not += j16;
                            smooth_groups += 1;
                        }
                        _ => j_not += j8,
                    }
                }
                let mut flag0 = CostEst::new();
                flag0.bit(&mut cx.big32[c32], 0);
                j_not += lam * flag0.bits;
                // --- one 32x32 block
                let mut best32: Option<(usize, QBlock32)> = None;
                let mut j32 = f32::MAX;
                let cands = big_cands(&picks_all);
                if !cands.is_empty() && smooth_groups >= big32_min_smooth() {
                    let coef32 = d32.forward(&blk32);
                    for m in cands {
                        let qb = quantize32(&coef32, &t.step[m], pred, dc_factor(4, prm.dcfine));
                        let mut est = CostEst::new();
                        est.bit(&mut cx.big32[c32], 1);
                        if adaptive {
                            code_mode(&mut est, &mut cx.mode[mctx], nb, m);
                        }
                        let mut tmp = qb.q.clone();
                        code_block32(&mut est, &mut cx, m, &mut tmp);
                        let dist = if use_ssim { mixd(tiles_ssim_loss(&blk32r, &d32.inverse(&qb.rec), 32) * norm, qb.dist) } else { qb.dist };
                        let j = dist + lam * est.bits;
                        if j < j32 {
                            j32 = j;
                            best32 = Some((m, qb));
                        }
                    }
                }
                if j32 < j_not {
                    best32
                } else {
                    None
                }
                } else {
                    None
                }
                };
                let mut e = CostEst::new();
                e.bit(&mut cx.big32[c32], choice.is_some() as u32);
                flag_bits += e.bits as f64;
                enc.bit(&mut cx.big32[c32], choice.is_some() as u32);
                if let Some((m, qb)) = choice {
                    if adaptive {
                        let mut e = CostEst::new();
                        code_mode(&mut e, &mut cx.mode[mctx], nb, m);
                        mode_bits += e.bits as f64;
                        code_mode(&mut enc, &mut cx.mode[mctx], nb, m);
                    }
                    let mut qb = qb;
                    let rl = rdoq_lambda();
                    if rl > 0.0 {
                        let st = &t.step[m];
                        let zz = &d32.zigzag;
                        let c32 = d32.forward(&blk32);
                        let (mut x, mut sz) = (vec![0f32; 1024], vec![0f32; 1024]);
                        for k in 0..1024 {
                            sz[k] = step32(st, zz[k]);
                            x[k] = c32[zz[k]] / sz[k];
                        }
                        let mut bits = |q: &[i32]| {
                            let mut tmp = q.to_vec();
                            let mut e = CostEst::new();
                            code_block32(&mut e, &mut cx, m, &mut tmp);
                            e.bits
                        };
                        if rdoq(&mut qb.q, &x, rl, &mut bits) {
                            for k in 1..1024 {
                                let i = zz[k];
                                qb.rec[i] = qb.q[k] as f32 * step32(st, i);
                            }
                        }
                    }
                    let mut qq = qb.q.clone();
                    code_block32(&mut enc, &mut cx, m, &mut qq);
                    let px = d32.inverse(&qb.rec);
                    write_block32(&mut recon, bx, by, &px);
                    for dy in 0..4 {
                        for dx in 0..4 {
                            let i = (by + dy) * bw + bx + dx;
                            modes[i] = m as u8;
                            dcs[i] = qb.dc8;
                            covered[i] = true;
                            units[i] = 2;
                        }
                    }
                    hist[m] += 16;
                    continue;
                }
            }
            if big16 && bx % 2 == 0 && by % 2 == 0 && bx + 1 < bw && by + 1 < bh {
                let bctx = big_ctx(&units, bw, bx, by);
                let pred = dc_pred(&dcs, bw, bx, by, med);
                let left = (bx > 0).then(|| modes[idx - 1]);
                let above = (by > 0).then(|| modes[idx - bw]);
                let mctx = mode_ctx(left, above);
                let mut blk16 = [0f32; 256];
                for y in 0..16 {
                    for x in 0..16 {
                        blk16[y * 16 + x] = p.at(bx * 8 + x, by * 8 + y) - 128.0;
                    }
                }
                let mut blk16r = [0f32; 256];
                for y in 0..16 {
                    for x in 0..16 {
                        blk16r[y * 16 + x] = pr.at(bx * 8 + x, by * 8 + y) - 128.0;
                    }
                }
                // The four 8x8 blocks as they would be coded (table, DC), with the
                // neighbours that are known at this point; `pick` chooses the table.
                let mut four = |cx: &mut Ctx, pick: &mut dyn FnMut(&mut Ctx, &[f32; 64], &[f32; 64], f32, Option<u8>, Option<u8>) -> (usize, f32, f32, usize)| {
                    let (mut sm, mut sd) = ([0u8; 4], [0f32; 4]);
                    let (mut cost, mut nz) = (0f32, 0usize);
                    for (s, &(dx, dy)) in QUAD.iter().enumerate() {
                        let si = (by + dy) * bw + bx + dx;
                        let (lm, ld) = if dx == 1 {
                            (Some(sm[s - 1]), Some(sd[s - 1]))
                        } else if dy == 0 && bx > 0 {
                            (Some(modes[si - 1]), Some(dcs[si - 1]))
                        } else {
                            (None, None) // the lower-left block's left neighbour is not coded yet
                        };
                        let (am, ad) = if dy == 1 {
                            (Some(sm[s - 2]), Some(sd[s - 2]))
                        } else if by > 0 {
                            (Some(modes[si - bw]), Some(dcs[si - bw]))
                        } else {
                            (None, None)
                        };
                        let sp = match (ld, ad) {
                            (Some(l), Some(a)) => 0.5 * (l + a),
                            (Some(l), None) => l,
                            (None, Some(a)) => a,
                            _ => 0.0,
                        };
                        let (b8, b8r) = quad8(&blk16, &blk16r, dx, dy);
                        let c8 = d.forward(&b8);
                        let (m, dc, j, z) = pick(cx, &b8r, &c8, sp, lm, am);
                        sm[s] = m as u8;
                        sd[s] = dc;
                        cost += j;
                        nz += z;
                    }
                    (sm, cost, nz)
                };
                let choice: Option<(usize, QBlock16)> = match prm.strategy {
                    Strategy::Oracle(_) => {
                        let coef16 = d16.forward(&blk16);
                        let mut best16: Option<(usize, QBlock16)> = None;
                        let mut j16 = f32::MAX;
                        for m in 0..n {
                            let qb = quantize16(&coef16, &t.step[m], pred, dc_factor(2, prm.dcfine));
                            let mut est = CostEst::new();
                            est.bit(&mut cx.big[bctx], 1);
                            code_mode(&mut est, &mut cx.mode[mctx], nb, m);
                            let mut tmp = qb.q;
                            code_block16(&mut est, &mut cx, m, &mut tmp);
                            let dist = if use_ssim {
                                let px = d16.inverse(&qb.rec);
                                let mut loss = 0.0;
                                for &(dx, dy) in QUAD.iter() {
                                    let (a, b) = quad8(&blk16r, &px, dx, dy);
                                    loss += 1.0 - block_ssim(&a, &b);
                                }
                                mixd(loss * norm, qb.dist)
                            } else {
                                qb.dist
                            };
                            let j = dist + t.lambda * est.bits;
                            if j < j16 {
                                j16 = j;
                                best16 = Some((m, qb));
                            }
                        }
                        let mut flag0 = CostEst::new();
                        flag0.bit(&mut cx.big[bctx], 0);
                        let lam = t.lambda;
                        let (_, j8, _) = four(&mut cx, &mut |cx: &mut Ctx, b8: &[f32; 64], c8: &[f32; 64], sp: f32, lm: Option<u8>, am: Option<u8>| {
                            let sctx = mode_ctx(lm, am);
                            let mut best = (0usize, 0f32, f32::MAX, 0usize);
                            for m in 0..n {
                                let qb = quantize(c8, &t.step[m], sp);
                                let mut est = CostEst::new();
                                code_mode(&mut est, &mut cx.mode[sctx], nb, m);
                                let mut tmp = qb.q;
                                code_block(&mut est, cx, m, &mut tmp, None, None);
                                let dist = if use_ssim { mixd((1.0 - block_ssim(b8, &d.inverse(&qb.rec))) * norm, qb.dist) } else { qb.dist };
                                let j = dist + lam * est.bits;
                                if j < best.2 {
                                    best = (m, qb.rec[0], j, 0);
                                }
                            }
                            best
                        });
                        if j16 < j8 + lam * flag0.bits {
                            best16
                        } else {
                            None
                        }
                    }
                    Strategy::Model(_) | Strategy::Fixed(_) => {
                        // The model picks the four 8x8 tables as usual; the size is then
                        // decided by cost, like the oracle does, but only against the 16x16
                        // block with the four tables' average and the next coarser table
                        // (2 tries instead of all tables: the model stays fast).
                        // Fixed (the no-AI baseline) uses its one table everywhere.
                        let lam = t.lambda;
                        let fixed = match prm.strategy {
                            Strategy::Fixed(fm) => Some((*fm).min(n - 1)),
                            _ => None,
                        };
                        let (sm, j8, nz) = four(&mut cx, &mut |cx: &mut Ctx, b8: &[f32; 64], c8: &[f32; 64], sp: f32, lm: Option<u8>, am: Option<u8>| {
                            let m = match (prm.strategy, fixed) {
                                (Strategy::Model(net), _) => {
                                    let f = block_features(c8, &t.ref_step, sp);
                                    net.pick(&model_input(&f, block_mean(c8), gfeat, kind, prm.q, lm, am)).min(model_cap)
                                }
                                (_, Some(fm)) => fm,
                                _ => 0,
                            };
                            let qb = quantize(c8, &t.step[m], sp);
                            let mut est = CostEst::new();
                            if adaptive {
                                code_mode(&mut est, &mut cx.mode[mode_ctx(lm, am)], nb, m);
                            }
                            let mut tmp = qb.q;
                            code_block(&mut est, cx, m, &mut tmp, None, None);
                            let dist = if use_ssim { mixd((1.0 - block_ssim(b8, &d.inverse(&qb.rec))) * norm, qb.dist) } else { qb.dist };
                            let z = qb.q[1..].iter().filter(|v| **v != 0).count();
                            (m, qb.rec[0], dist + lam * est.bits, z)
                        });
                        if nz > big_t_max() {
                            None // clearly detailed: keep 8x8 without trying
                        } else {
                            let mut flag0 = CostEst::new();
                            flag0.bit(&mut cx.big[bctx], 0);
                            let avg = ((sm.iter().map(|&v| v as usize).sum::<usize>() + 2) / 4).min(model_cap);
                            let coef16 = d16.forward(&blk16);
                            let mut best16: Option<(usize, QBlock16)> = None;
                            let mut j16 = f32::MAX;
                            let tries = match fixed {
                                Some(fm) => vec![fm],
                                None => vec![avg, (avg + 1).min(model_cap)],
                            };
                            for m in tries {
                                if best16.as_ref().is_some_and(|b| b.0 == m) {
                                    continue;
                                }
                                let qb = quantize16(&coef16, &t.step[m], pred, dc_factor(2, prm.dcfine));
                                let mut est = CostEst::new();
                                est.bit(&mut cx.big[bctx], 1);
                                if adaptive {
                                    code_mode(&mut est, &mut cx.mode[mctx], nb, m);
                                }
                                let mut tmp = qb.q;
                                code_block16(&mut est, &mut cx, m, &mut tmp);
                                let dist = if use_ssim {
                                    let px = d16.inverse(&qb.rec);
                                    let mut loss = 0.0;
                                    for &(dx, dy) in QUAD.iter() {
                                        let (a, b) = quad8(&blk16r, &px, dx, dy);
                                        loss += 1.0 - block_ssim(&a, &b);
                                    }
                                    mixd(loss * norm, qb.dist)
                                } else {
                                    qb.dist
                                };
                                let j = dist + lam * est.bits;
                                if j < j16 {
                                    j16 = j;
                                    best16 = Some((m, qb));
                                }
                            }
                            if j16 < j8 + lam * flag0.bits {
                                best16
                            } else {
                                None
                            }
                        }
                    }
                    _ => None,
                };
                let mut e = CostEst::new();
                e.bit(&mut cx.big[bctx], choice.is_some() as u32);
                flag_bits += e.bits as f64;
                enc.bit(&mut cx.big[bctx], choice.is_some() as u32);
                if let Some((m, qb)) = choice {
                    if adaptive {
                        let mut e = CostEst::new();
                        code_mode(&mut e, &mut cx.mode[mctx], nb, m);
                        mode_bits += e.bits as f64;
                        code_mode(&mut enc, &mut cx.mode[mctx], nb, m);
                    }
                    let mut qb = qb;
                    let rl = rdoq_lambda();
                    if rl > 0.0 {
                        let st = &t.step[m];
                        let zz = &d16.zigzag;
                        let c16 = d16.forward(&blk16);
                        let (mut x, mut sz) = ([0f32; 256], [0f32; 256]);
                        for k in 0..256 {
                            sz[k] = step16(st, zz[k]);
                            x[k] = c16[zz[k]] / sz[k];
                        }
                        let mut bits = |q: &[i32]| {
                            let mut tmp: [i32; 256] = q.try_into().unwrap();
                            let mut e = CostEst::new();
                            code_block16(&mut e, &mut cx, m, &mut tmp);
                            e.bits
                        };
                        if rdoq(&mut qb.q, &x, rl, &mut bits) {
                            for k in 1..256 {
                                let i = zz[k];
                                qb.rec[i] = qb.q[k] as f32 * step16(st, i);
                            }
                        }
                    }
                    let mut qq = qb.q;
                    code_block16(&mut enc, &mut cx, m, &mut qq);
                    let px = d16.inverse(&qb.rec);
                    write_block16(&mut recon, bx, by, &px);
                    for &(dx, dy) in QUAD.iter() {
                        let i = (by + dy) * bw + bx + dx;
                        modes[i] = m as u8;
                        dcs[i] = qb.dc8;
                        covered[i] = true;
                        units[i] = 1;
                    }
                    hist[m] += 4;
                    continue;
                }
            }
            let mut blk = [0f32; 64];
            for y in 0..8 {
                for x in 0..8 {
                    blk[y * 8 + x] = p.at(bx * 8 + x, by * 8 + y) - 128.0;
                }
            }
            let coef = d.forward(&blk);
            let pred = dc_pred(&dcs, bw, bx, by, med);
            let left = (bx > 0).then(|| modes[idx - 1]);
            let above = (by > 0).then(|| modes[idx - bw]);
            let mctx = mode_ctx(left, above);

            let (mode, qb) = match prm.strategy {
                Strategy::Fixed(m) => {
                    let m = (*m).min(n - 1);
                    (m, quantize(&coef, &t.step[m], pred))
                }
                Strategy::Oracle(_) => {
                    let mut js = [0f32; MAX_MODES];
                    let mut best: Option<(usize, QBlock)> = None;
                    let mut best_j = f32::MAX;
                    for m in 0..n {
                        let qb = quantize(&coef, &t.step[m], pred);
                        let mut est = CostEst::new();
                        code_mode(&mut est, &mut cx.mode[mctx], nb, m);
                        let mut tmp = qb.q;
                        let nbm = v4.then(|| neighbours(&seen, bw, bx, by, &t.step[m]));
                        code_block(&mut est, &mut cx, m, &mut tmp, nbm.as_ref(), None);
                        let dist = if use_ssim {
                            // the expensive part: reconstruct the pixels for every candidate
                            let px = d.inverse(&qb.rec);
                            let mut loss = 1.0 - block_ssim(&blk, &px);
                            if boundary {
                                // + the windows across the left, top and top-left edges
                                let mut cnt = 1.0;
                                for (dx, dy) in [(4usize, 0usize), (0, 4), (4, 4)] {
                                    if (dx == 0 || bx > 0) && (dy == 0 || by > 0) {
                                        loss += 1.0 - edge_window_ssim(p, &recon, &px, bx * 8, by * 8, dx, dy);
                                        cnt += 1.0;
                                    }
                                }
                                loss /= cnt;
                            }
                            mixd(loss * norm, qb.dist)
                        } else {
                            qb.dist
                        };
                        let mut j = dist + t.lambda * est.bits;
                        if let Some(pm) = prior {
                            // bits of the right and lower neighbours' modes (from pass 1),
                            // which are coded with this block's mode as context
                            let mut e2 = CostEst::new();
                            if bx + 1 < bw {
                                let above_r = (by > 0).then(|| modes[idx - bw + 1]);
                                code_mode(&mut e2, &mut cx.mode[mode_ctx(Some(m as u8), above_r)], nb, pm[idx + 1] as usize);
                            }
                            if by + 1 < bh {
                                let left_b = (bx > 0).then(|| pm[idx + bw - 1]);
                                code_mode(&mut e2, &mut cx.mode[mode_ctx(left_b, Some(m as u8))], nb, pm[idx + bw] as usize);
                            }
                            j += t.lambda * e2.bits;
                        }
                        js[m] = j;
                        if j < best_j {
                            best_j = j;
                            best = Some((m, qb));
                        }
                    }
                    let (m, qb) = best.unwrap();
                    if prm.sample_rate > 0.0 && n <= DATA_MODES && hash01(prm.seed, idx as u64) < prm.sample_rate {
                        let mut regret = [0f32; DATA_MODES];
                        for k in 0..n {
                            regret[k] = (js[k] - best_j) / t.lambda; // in bits
                        }
                        samples.push(Sample {
                            f: block_features(&coef, &t.ref_step, pred),
                            mean: block_mean(&coef),
                            global: gfeat,
                            kind: kind as u8,
                            q: prm.q,
                            n: n as u8,
                            left: left.map_or(NONE as u8, |v| v),
                            above: above.map_or(NONE as u8, |v| v),
                            label: m as u8,
                            regret,
                        });
                    }
                    (m, qb)
                }
                Strategy::Rule(r) => {
                    let f = block_features(&coef, &t.ref_step, pred);
                    let m = r.pick(kind, &f).min(n - 1);
                    (m, quantize(&coef, &t.step[m], pred))
                }
                Strategy::Model(net) => {
                    let f = block_features(&coef, &t.ref_step, pred);
                    let x = model_input(&f, block_mean(&coef), gfeat, kind, prm.q, left, above);
                    let m = net.pick(&x).min(model_cap);
                    (m, quantize(&coef, &t.step[m], pred))
                }
            };

            if adaptive {
                let mut e = CostEst::new();
                code_mode(&mut e, &mut cx.mode[mctx], nb, mode);
                mode_bits += e.bits as f64;
                code_mode(&mut enc, &mut cx.mode[mctx], nb, mode);
            }
            let mut qb = qb;
            let nbm = v4.then(|| neighbours(&seen, bw, bx, by, &t.step[mode]));
            let spm = if v4 { sign_pred(&recon, bx, by, &t.step[mode], pred) } else { None };
            let rl = rdoq_lambda();
            if rl > 0.0 {
                let st = &t.step[mode];
                let (mut x, mut sz) = ([0f32; 64], [0f32; 64]);
                for k in 0..64 {
                    sz[k] = st[ZIGZAG[k]];
                    x[k] = coef[ZIGZAG[k]] / sz[k];
                }
                let mut bits = |q: &[i32]| {
                    let mut tmp: [i32; 64] = q.try_into().unwrap();
                    let mut e = CostEst::new();
                    code_block(&mut e, &mut cx, mode, &mut tmp, nbm.as_ref(), spm.as_ref());
                    e.bits
                };
                if rdoq(&mut qb.q, &x, rl, &mut bits) {
                    for k in 1..64 {
                        let i = ZIGZAG[k];
                        qb.rec[i] = qb.q[k] as f32 * st[i];
                    }
                }
            }
            let mut qq = qb.q;
            code_block(&mut enc, &mut cx, mode, &mut qq, nbm.as_ref(), spm.as_ref());
            if v4 {
                seen[idx] = seen_of(&qb.q, &t.step[mode]);
            }
            modes[idx] = mode as u8;
            dcs[idx] = qb.rec[0];
            hist[mode] += 1;
            let px = d.inverse(&qb.rec);
            write_block(&mut recon, bx, by, &px);
        }
    }
    PlaneOut { bytes: enc.finish(), recon, mode_hist: hist, samples, modes, units, mode_bits, flag_bits }
}

pub fn decode_plane(
    data: &[u8],
    w: usize,
    h: usize,
    kind: PlaneKind,
    q: u8,
    set: &TableSet,
    adaptive: bool,
    fixed_mode: usize,
    big: bool,
    big32: bool,
    med: bool,
    dcfine: bool,
    fast: bool,
) -> (Plane, Vec<u8>, Vec<u8>) {
    let t = tables(set, kind, q, 0.0);
    let n = set.n();
    let nb = mode_bits(n);
    let (bw, bh) = ((w + 7) / 8, (h + 7) / 8);
    // fast = AIQ4/AIQ6 coding: fast-start contexts, neighbour contexts, sign prediction
    let mut dec = Decoder::with_fast(data, fast);
    let mut cx = Ctx::new();
    let mut seen = vec![UNSEEN; if fast { bw * bh } else { 0 }];
    let mut modes = vec![0u8; bw * bh];
    let mut dcs = vec![0f32; bw * bh];
    let mut recon = Plane::new(bw * 8, bh * 8);
    let d = dct();
    let d16 = dct16();
    let d32 = crate::dct::dct32();
    let mut covered = vec![false; bw * bh];
    let mut units = vec![0u8; bw * bh];
    for by in 0..bh {
        for bx in 0..bw {
            let idx = by * bw + bx;
            if covered[idx] {
                continue;
            }
            let left = (bx > 0).then(|| modes[idx - 1]);
            let above = (by > 0).then(|| modes[idx - bw]);
            if big32 && bx % 4 == 0 && by % 4 == 0 && bx + 3 < bw && by + 3 < bh {
                let c32 = big32_ctx(&units, bw, bx, by);
                if dec.bit(&mut cx.big32[c32], 0) == 1 {
                    let mode = if adaptive {
                        code_mode(&mut dec, &mut cx.mode[mode_ctx(left, above)], nb, 0).min(n - 1)
                    } else {
                        fixed_mode.min(n - 1)
                    };
                    let mut q = vec![0i32; 1024];
                    code_block32(&mut dec, &mut cx, mode, &mut q);
                    let pred = dc_pred(&dcs, bw, bx, by, med);
                    let (rec, dc8) = dequantize32(&q, &t.step[mode], pred, dc_factor(4, dcfine));
                    let px = d32.inverse(&rec);
                    write_block32(&mut recon, bx, by, &px);
                    for dy in 0..4 {
                        for dx in 0..4 {
                            let i = (by + dy) * bw + bx + dx;
                            modes[i] = mode as u8;
                            dcs[i] = dc8;
                            covered[i] = true;
                            units[i] = 2;
                        }
                    }
                    continue;
                }
            }
            if big && bx % 2 == 0 && by % 2 == 0 && bx + 1 < bw && by + 1 < bh {
                let bctx = big_ctx(&units, bw, bx, by);
                if dec.bit(&mut cx.big[bctx], 0) == 1 {
                    let mode = if adaptive {
                        code_mode(&mut dec, &mut cx.mode[mode_ctx(left, above)], nb, 0).min(n - 1)
                    } else {
                        fixed_mode.min(n - 1)
                    };
                    let mut q = [0i32; 256];
                    code_block16(&mut dec, &mut cx, mode, &mut q);
                    let pred = dc_pred(&dcs, bw, bx, by, med);
                    let (rec, dc8) = dequantize16(&q, &t.step[mode], pred, dc_factor(2, dcfine));
                    let px = d16.inverse(&rec);
                    write_block16(&mut recon, bx, by, &px);
                    for &(dx, dy) in QUAD.iter() {
                        let i = (by + dy) * bw + bx + dx;
                        modes[i] = mode as u8;
                        dcs[i] = dc8;
                        covered[i] = true;
                        units[i] = 1;
                    }
                    continue;
                }
            }
            let mode = if adaptive {
                // a corrupt stream could give an index >= n; clamp instead of panicking
                code_mode(&mut dec, &mut cx.mode[mode_ctx(left, above)], nb, 0).min(n - 1)
            } else {
                fixed_mode.min(n - 1)
            };
            let mut q = [0i32; 64];
            let nbm = fast.then(|| neighbours(&seen, bw, bx, by, &t.step[mode]));
            let pred = dc_pred(&dcs, bw, bx, by, med);
            let spm = if fast { sign_pred(&recon, bx, by, &t.step[mode], pred) } else { None };
            code_block(&mut dec, &mut cx, mode, &mut q, nbm.as_ref(), spm.as_ref());
            if fast {
                seen[idx] = seen_of(&q, &t.step[mode]);
            }
            let rec = dequantize(&q, &t.step[mode], pred);
            modes[idx] = mode as u8;
            dcs[idx] = rec[0];
            let px = d.inverse(&rec);
            write_block(&mut recon, bx, by, &px);
        }
    }
    (recon, modes, units)
}

// ---------------------------------------------------------------- image level
pub struct Encoded {
    pub bytes: Vec<u8>,
    pub w: usize,
    pub h: usize,
    pub planes: [Plane; 3],
    pub mode_hist: [[u64; MAX_MODES]; 3],
    pub samples: Vec<Sample>,
    pub mse_y: f64,
    pub mse_cb: f64,
    pub mse_cr: f64,
    /// chosen mode per luma block (raster, (w+7)/8 per row)
    pub luma_modes: Vec<u8>,
    /// block size class per luma 8x8 block (0 = 8x8, 1 = 16x16, 2 = 32x32)
    pub luma_units: Vec<u8>,
    /// estimated bits of all strength choices and all block-size flags (all planes)
    pub signal_bits: [f64; 2],
    /// true = 4:4:4 full-resolution chroma, false = 4:2:0
    pub full_chroma: bool,
    /// XYB prototype (AIQ_XYB): planes are Y, X, B-Y
    pub xyb: bool,
}

impl Encoded {
    pub fn bpp(&self) -> f64 {
        self.bytes.len() as f64 * 8.0 / (self.w * self.h) as f64
    }
    /// YCbCr PSNR with 6:1:1 weighting (common in codec research).
    pub fn psnr_yuv(&self) -> f64 {
        color::psnr((6.0 * self.mse_y + self.mse_cb + self.mse_cr) / 8.0)
    }
    pub fn psnr_y(&self) -> f64 {
        color::psnr(self.mse_y)
    }
    pub fn to_rgb(&self) -> RgbImage {
        if self.xyb {
            return color::xyb_to_rgb(&self.planes[0], &self.planes[1], &self.planes[2], self.w, self.h, self.full_chroma);
        }
        color::ycc_to_rgb_mode(&self.planes[0], &self.planes[1], &self.planes[2], self.w, self.h, self.full_chroma)
    }
}

/// CfL block size in chroma pixels (AIQ6 feature bit 4).
pub const CFL_B: usize = 16;

/// CfL alpha blocks per row of a padded chroma plane of width `pw`.
fn cfl_cols(pw: usize) -> usize {
    (pw + CFL_B - 1) / CFL_B
}

/// Luma reconstruction at chroma resolution (2x2 mean for 4:2:0), as both sides compute it.
#[inline]
fn cfl_luma(yrec: &Plane, x: usize, y: usize, full: bool) -> f32 {
    if full {
        yrec.at(x, y)
    } else {
        0.25 * (yrec.at(2 * x, 2 * y) + yrec.at(2 * x + 1, 2 * y) + yrec.at(2 * x, 2 * y + 1) + yrec.at(2 * x + 1, 2 * y + 1))
    }
}

/// Encoder: per CFL_B x CFL_B block of chroma plane `c` (padded size), the least-squares
/// slope of the mean-free chroma on the mean-free luma reconstruction, rounded to 1/8 in
/// [-2, 2]; 0 when the prediction would not lower the block's squared error. Returned as
/// indices 0..=32 (16 = no prediction), raster order.
fn cfl_alphas(yrec: &Plane, c: &Plane, full: bool) -> Vec<u8> {
    let (pw, ph) = ((c.w + 7) / 8 * 8, (c.h + 7) / 8 * 8);
    let (cols, rows) = (cfl_cols(pw), cfl_cols(ph));
    let mut out = vec![16u8; cols * rows];
    for r in 0..rows {
        for k in 0..cols {
            let (bx, by) = (k * CFL_B, r * CFL_B);
            let (x1, y1) = ((bx + CFL_B).min(pw), (by + CFL_B).min(ph));
            let n = ((x1 - bx) * (y1 - by)) as f32;
            let (mut ml, mut mc) = (0f32, 0f32);
            for y in by..y1 {
                for x in bx..x1 {
                    ml += cfl_luma(yrec, x, y, full);
                    mc += c.at(x, y);
                }
            }
            ml /= n;
            mc /= n;
            let (mut slc, mut sll) = (0f32, 0f32);
            for y in by..y1 {
                for x in bx..x1 {
                    let a = cfl_luma(yrec, x, y, full) - ml;
                    slc += a * (c.at(x, y) - mc);
                    sll += a * a;
                }
            }
            let alpha = if sll > 1e-3 { slc / sll } else { 0.0 };
            let aq = (alpha * 8.0).round().clamp(-16.0, 16.0);
            let a = aq / 8.0;
            // squared-error gain of the prediction: 2 a slc - a^2 sll
            if 2.0 * a * slc - a * a * sll > 0.0 {
                out[r * cols + k] = (aq as i32 + 16) as u8;
            }
        }
    }
    out
}

/// Encoder and decoder: the CfL prediction alpha * (luma - block mean) at the padded chroma
/// size `pw` x `ph` (the block's mean is kept by the coded DC).
fn cfl_pred(yrec: &Plane, alphas: &[u8], pw: usize, ph: usize, full: bool) -> Plane {
    let (cols, rows) = (cfl_cols(pw), cfl_cols(ph));
    let mut pred = Plane::new(pw, ph);
    for r in 0..rows {
        for k in 0..cols {
            let ai = alphas[r * cols + k];
            if ai == 16 {
                continue;
            }
            let a = (ai as f32 - 16.0) / 8.0;
            let (bx, by) = (k * CFL_B, r * CFL_B);
            let (x1, y1) = ((bx + CFL_B).min(pw), (by + CFL_B).min(ph));
            let n = ((x1 - bx) * (y1 - by)) as f32;
            let mut ml = 0f32;
            for y in by..y1 {
                for x in bx..x1 {
                    ml += cfl_luma(yrec, x, y, full);
                }
            }
            ml /= n;
            for y in by..y1 {
                for x in bx..x1 {
                    pred.d[y * pw + x] = a * (cfl_luma(yrec, x, y, full) - ml);
                }
            }
        }
    }
    pred
}

/// Codes the alpha indices (6-bit tree, context = whether the left block has a prediction).
fn cfl_code_alphas<C: Coder>(c: &mut C, a: &mut [u8], cols: usize) {
    let mut ctx = [[PROB_INIT; 64]; 2];
    for i in 0..a.len() {
        let left = i % cols > 0 && a[i - 1] != 16;
        a[i] = code_tree6(c, &mut ctx[left as usize], a[i] as u32).min(32) as u8;
    }
}

fn cfl_encode_alphas(a: &[u8], cols: usize) -> Vec<u8> {
    let mut enc = Encoder::with_fast(true);
    let mut v = a.to_vec();
    cfl_code_alphas(&mut enc, &mut v, cols);
    enc.finish()
}

fn cfl_decode_alphas(data: &[u8], n: usize, cols: usize) -> Vec<u8> {
    let mut dec = Decoder::with_fast(data, true);
    let mut v = vec![0u8; n];
    cfl_code_alphas(&mut dec, &mut v, cols);
    v
}

/// Pixel rows of strip `s` in a plane of height `h` with `rows` rows per strip.
fn strip_range(s: usize, rows: usize, h: usize) -> (usize, usize) {
    (s * rows, ((s + 1) * rows).min(h))
}

/// A copy of rows y0..y1 of a plane (the strip's own picture: edge replication at its
/// bottom only matters for the last strip, where it is the plane's own bottom edge).
fn sub_plane(p: &Plane, y0: usize, y1: usize) -> Plane {
    Plane { w: p.w, h: y1 - y0, d: p.d[y0 * p.w..y1 * p.w].to_vec() }
}

/// AIQ4/AIQ6: encodes every strip of every plane in parallel and puts the strips' pictures,
/// modes and block-size maps back together into whole-plane outputs. Returns those and
/// the coded bytes per plane per strip.
fn encode_strips(srcs: &[&Plane; 3], prm: &EncodeParams, strip: usize, which: &[usize]) -> (Vec<PlaneOut>, Vec<Vec<Vec<u8>>>) {
    use rayon::prelude::*;
    let h = srcs[0].h;
    let ns = (h + strip - 1) / strip;
    // the model's image-level input stays the whole plane's texture level
    let norms: Vec<Option<f32>> = (0..3)
        .map(|i| {
            let p = srcs[i];
            (i == 0 && which.contains(&0)).then(|| ssim_norm(p, (p.w + 7) / 8, (p.h + 7) / 8))
        })
        .collect();
    let jobs: Vec<(usize, usize)> = which.iter().flat_map(|&i| (0..ns).map(move |s| (i, s))).collect();
    let parts: Vec<PlaneOut> = jobs
        .par_iter()
        .map(|&(i, s)| {
            let kind = if i == 0 { PlaneKind::Luma } else { PlaneKind::Chroma };
            let rows = if i == 0 || prm.full_chroma { strip } else { strip / 2 };
            let (y0, y1) = strip_range(s, rows, srcs[i].h);
            let sub = sub_plane(srcs[i], y0, y1);
            let p = EncodeParams { seed: prm.seed.wrapping_add((i * 1000 + s) as u64 * 7919), strip, ..*prm };
            encode_pass(&sub, kind, &p, None, norms[i])
        })
        .collect();
    let mut outs = Vec::new();
    let mut bytes = Vec::new();
    let mut it = parts.into_iter();
    for &i in which {
        let p = srcs[i];
        let (bw, bh) = ((p.w + 7) / 8, (p.h + 7) / 8);
        let mut recon = Plane::new(bw * 8, bh * 8);
        let (mut modes, mut units, mut samples) = (Vec::new(), Vec::new(), Vec::new());
        let mut hist = [0u64; MAX_MODES];
        let (mut mb, mut fb) = (0f64, 0f64);
        let mut pb = Vec::new();
        let mut row = 0;
        for _ in 0..ns {
            let o = it.next().unwrap();
            let n = o.recon.d.len();
            recon.d[row * recon.w..row * recon.w + n].copy_from_slice(&o.recon.d);
            row += o.recon.h;
            modes.extend(o.modes);
            units.extend(o.units);
            samples.extend(o.samples);
            for m in 0..MAX_MODES {
                hist[m] += o.mode_hist[m];
            }
            mb += o.mode_bits;
            fb += o.flag_bits;
            pb.push(o.bytes);
        }
        outs.push(PlaneOut { bytes: Vec::new(), recon, mode_hist: hist, samples, modes, units, mode_bits: mb, flag_bits: fb });
        bytes.push(pb);
    }
    (outs, bytes)
}

pub fn encode_image(img: &RgbImage, prm: &EncodeParams) -> Encoded {
    // XYB (AIQ6 feature bit 3): JPEG XL's colour space, Y as luma, X and B-Y as chroma
    let ycc = if prm.xyb {
        color::rgb_to_xyb(img, prm.full_chroma)
    } else if prm.full_chroma {
        color::rgb_to_ycc_444(img)
    } else {
        color::rgb_to_ycc(img)
    };
    let (w, h) = (img.width() as usize, img.height() as usize);
    let srcs = [&ycc.y, &ycc.cb, &ycc.cr];
    // The tools of the v0.5-v0.8 line only exist in AIQ6, which is always strip-coded: without
    // a strip height there is one strip per plane.
    let tools = prm.big32 || prm.dcmed || prm.epf || prm.grad || prm.dcfine || prm.full_chroma || prm.xyb || prm.cfl;
    let strip = if prm.strip > 0 {
        ((prm.strip + 31) / 32 * 32).min(1 << 16)
    } else if tools {
        ((h + 31) / 32 * 32).max(32)
    } else {
        0
    };
    let mut strip_bytes: Vec<Vec<Vec<u8>>> = Vec::new();
    let mut cfl_streams: Vec<Vec<u8>> = Vec::new();
    let outs: Vec<PlaneOut> = if strip == 0 {
        use rayon::prelude::*;
        (0..3usize)
            .into_par_iter()
            .map(|i| {
                let kind = if i == 0 { PlaneKind::Luma } else { PlaneKind::Chroma };
                let p = EncodeParams { seed: prm.seed.wrapping_add(i as u64 * 7919), ..*prm };
                encode_plane(srcs[i], kind, &p)
            })
            .collect()
    } else if !prm.cfl {
        let (outs, bytes) = encode_strips(&srcs, prm, strip, &[0, 1, 2]);
        strip_bytes = bytes;
        outs
    } else {
        // CfL (AIQ6 feature bit 4): luma first; each chroma plane is coded as the residual after
        // the prediction alpha * (luma - mean) per 16x16 chroma block from the luma
        // reconstruction (before the filters), the alphas in their own stream after the strips
        let (mut outs, mut bytes) = encode_strips(&srcs, prm, strip, &[0]);
        let yrec = &outs[0].recon;
        let (pw, ph) = ((ycc.cb.w + 7) / 8 * 8, (ycc.cb.h + 7) / 8 * 8);
        let alphas = [cfl_alphas(yrec, &ycc.cb, prm.full_chroma), cfl_alphas(yrec, &ycc.cr, prm.full_chroma)];
        let preds = [cfl_pred(yrec, &alphas[0], pw, ph, prm.full_chroma), cfl_pred(yrec, &alphas[1], pw, ph, prm.full_chroma)];
        let res = |src: &Plane, pr: &Plane| {
            let mut r = Plane::new(src.w, src.h);
            for y in 0..src.h {
                for x in 0..src.w {
                    r.d[y * src.w + x] = src.d[y * src.w + x] - pr.d[y * pr.w + x];
                }
            }
            r
        };
        let (rcb, rcr) = (res(&ycc.cb, &preds[0]), res(&ycc.cr, &preds[1]));
        let (oc, bc) = encode_strips(&[&ycc.y, &rcb, &rcr], prm, strip, &[1, 2]);
        for (k, (mut o, b)) in oc.into_iter().zip(bc).enumerate() {
            let pr = &preds[k];
            for (v, p) in o.recon.d.iter_mut().zip(&pr.d) {
                *v += p;
            }
            outs.push(o);
            bytes.push(b);
        }
        cfl_streams = alphas.iter().map(|a| cfl_encode_alphas(a, cfl_cols(pw))).collect();
        strip_bytes = bytes;
        outs
    };
    let mut outs = outs;

    // Gradient restoration first (AIQ5), so the filter levels below are chosen on the
    // image the decoder will really filter.
    // The feature bit is only set when restoration changed something: otherwise the file stays
    // AIQ4 (exactly equivalent, and older readers open it).
    let grad_used = prm.grad && {
        use rayon::prelude::*;
        outs.par_iter_mut()
            .enumerate()
            .map(|(i, o)| {
                let kind = if i == 0 { PlaneKind::Luma } else { PlaneKind::Chroma };
                let t = tables(prm.set, kind, prm.q, 0.0);
                restore_gradients(&mut o.recon, &o.units, &o.modes, &t, prm.dcfine)
            })
            .collect::<Vec<bool>>()
            .into_iter()
            .any(|c| c)
    };

    // Filters: with EPF (AIQ4) the edge-preserving filter runs first (it removes the grain
    // patterns, so the block edges become smooth enough for deblocking), then deblocking with
    // long ramps between big blocks; without EPF deblocking alone, exactly as in AIQ3.
    // One level for luma and one shared by both chroma planes for each filter.
    let (mut ly, mut lc) = (0u8, 0u8);
    let (mut ey, mut ec) = (0u8, 0u8);
    let dims = |o: &PlaneOut| (o.recon.w / 8, o.recon.h / 8);
    // The filter levels are chosen against this reference: the original, or (with
    // AIQ_FILTER_REF_BLUR = r) a blurred copy, so that grain in the photo does not make the
    // smoothing look like an error (encoder only).
    let fr = filter_ref_blur();
    let ref_owned = (fr > 0 && (prm.deblock || prm.epf)).then(|| [blur_plane(&ycc.y, fr), blur_plane(&ycc.cb, fr), blur_plane(&ycc.cr, fr)]);
    let (ry, rcb, rcr) = match &ref_owned {
        Some(r) => (&r[0], &r[1], &r[2]),
        None => (&ycc.y, &ycc.cb, &ycc.cr),
    };
    let steps: Vec<Vec<f32>> = if prm.deblock || prm.epf {
        outs.iter()
            .enumerate()
            .map(|(i, o)| block_steps(prm.set, if i == 0 { PlaneKind::Luma } else { PlaneKind::Chroma }, prm.q, &o.modes))
            .collect()
    } else {
        Vec::new()
    };
    if prm.epf {
        ey = crate::deblock::epf_choose(&[(ry, &outs[0].recon, dims(&outs[0]).0, &steps[0][..])]);
        ec = crate::deblock::epf_choose(&[
            (rcb, &outs[1].recon, dims(&outs[1]).0, &steps[1][..]),
            (rcr, &outs[2].recon, dims(&outs[2]).0, &steps[2][..]),
        ]);
        for (i, o) in outs.iter_mut().enumerate() {
            let (bw, _) = dims(o);
            let (w, h) = (o.recon.w, o.recon.h);
            crate::deblock::epf(&mut o.recon.d, w, h, bw, &steps[i], if i == 0 { ey } else { ec });
        }
    }
    let long = ey > 0 || ec > 0;
    if prm.deblock {
        let (yb, cb) = (dims(&outs[0]), dims(&outs[1]));
        ly = crate::deblock::choose_level_ext(&[(ry, &outs[0].recon, yb.0, yb.1, &steps[0][..], &outs[0].units[..])], long);
        lc = crate::deblock::choose_level_ext(
            &[
                (rcb, &outs[1].recon, cb.0, cb.1, &steps[1][..], &outs[1].units[..]),
                (rcr, &outs[2].recon, cb.0, cb.1, &steps[2][..], &outs[2].units[..]),
            ],
            long,
        );
        for (i, o) in outs.iter_mut().enumerate() {
            let (bw, bh) = dims(o);
            let w = o.recon.w;
            crate::deblock::filter_ext(&mut o.recon.d, w, bw, bh, &steps[i], if i == 0 { ly } else { lc }, &o.units, 0, long);
        }
    }

    let mut bytes = Vec::with_capacity(16 + outs.iter().map(|o| o.bytes.len() + 4).sum::<usize>());
    // Strip-coded: AIQ6 when a tool of the v0.5-v0.7 line is really used (32x32 blocks, MED
    // DC prediction, edge-preserving filter, gradient restoration, fine DC), otherwise AIQ4
    // (exactly the 2026-11-21 format, which its readers open). Whole planes: AIQ3 for filter
    // levels and/or 16x16 blocks, otherwise exactly AIQ2 (older readers refuse what they
    // can't read).
    let epf_on = ey > 0 || ec > 0;
    let v6 = strip > 0 && (grad_used || prm.dcfine || prm.big32 || prm.dcmed || epf_on || prm.full_chroma || prm.xyb || prm.cfl);
    let v4 = strip > 0 && !v6;
    let v3 = v6 || v4 || ly > 0 || lc > 0 || prm.big;
    bytes.extend_from_slice(if v6 { MAGIC6 } else if v4 { MAGIC4 } else if v3 { MAGIC3 } else { MAGIC });
    bytes.extend_from_slice(&(w as u32).to_le_bytes());
    bytes.extend_from_slice(&(h as u32).to_le_bytes());
    bytes.push(prm.q);
    let flags = match prm.strategy {
        Strategy::Fixed(m) => ((*m).min(prm.set.n() - 1) as u8) << 1,
        _ => 1,
    } | if prm.big || prm.big32 { 16 } else { 0 }
        | if v6 && prm.big32 { 32 } else { 0 }
        | if v6 && prm.dcmed { 64 } else { 0 }
        | if v6 && epf_on { 128 } else { 0 };
    bytes.push(flags);
    if v3 {
        bytes.push(ly << 4 | lc);
    }
    if v6 {
        if epf_on {
            bytes.push(ey << 4 | ec); // AIQ6 flags bit 7: EPF levels
        }
        // AIQ6 feature byte: bit 0 = gradient restoration, bit 1 = fine DC, bit 2 = 4:4:4 full
        // chroma, bit 3 = XYB colour space, bit 4 = chroma-from-luma (alpha streams at the end)
        bytes.push(grad_used as u8 | (prm.dcfine as u8) << 1 | (prm.full_chroma as u8) << 2 | (prm.xyb as u8) << 3 | (prm.cfl as u8) << 4);
    }
    if strip > 0 {
        bytes.extend_from_slice(&((strip / 32) as u16).to_le_bytes());
    }
    prm.set.write(&mut bytes);
    if strip > 0 {
        // per plane, per strip: length + range coder stream
        for planes in &strip_bytes {
            for st in planes {
                bytes.extend_from_slice(&(st.len() as u32).to_le_bytes());
                bytes.extend_from_slice(st);
            }
        }
        // CfL: per chroma plane, length + range coder stream of the alphas
        for st in &cfl_streams {
            bytes.extend_from_slice(&(st.len() as u32).to_le_bytes());
            bytes.extend_from_slice(st);
        }
    } else {
        for o in &outs {
            bytes.extend_from_slice(&(o.bytes.len() as u32).to_le_bytes());
            bytes.extend_from_slice(&o.bytes);
        }
    }

    let mse_y = color::plane_mse(&ycc.y, &outs[0].recon);
    let mse_cb = color::plane_mse(&ycc.cb, &outs[1].recon);
    let mse_cr = color::plane_mse(&ycc.cr, &outs[2].recon);
    let mut mode_hist = [[0u64; MAX_MODES]; 3];
    let mut samples = Vec::new();
    let mut planes = Vec::new();
    let mut luma_modes = Vec::new();
    let mut luma_units = Vec::new();
    let mut signal_bits = [0f64; 2];
    for (i, o) in outs.into_iter().enumerate() {
        mode_hist[i] = o.mode_hist;
        samples.extend(o.samples);
        planes.push(o.recon);
        if i == 0 {
            luma_modes = o.modes;
            luma_units = o.units;
        }
        signal_bits[0] += o.mode_bits;
        signal_bits[1] += o.flag_bits;
    }
    let planes: [Plane; 3] = planes.try_into().ok().unwrap();
    Encoded { bytes, w, h, planes, mode_hist, samples, mse_y, mse_cb, mse_cr, luma_modes, luma_units, signal_bits, full_chroma: prm.full_chroma, xyb: prm.xyb }
}

pub fn decode_image(bytes: &[u8]) -> Result<RgbImage, String> {
    // AIQ2; AIQ3 = AIQ2 + one byte of deblocking levels (luma << 4 | chroma) after flags;
    // AIQ4 = AIQ3 + strip height u16, strip-coded; AIQ6 = AIQ4 coding with flags bits 5-7,
    // an EPF level byte (bit 7), a feature byte and then the strip height
    let magic = bytes.get(0..4);
    let v6 = magic == Some(MAGIC6.as_slice());
    let v4 = magic == Some(MAGIC4.as_slice());
    let v3 = v6 || v4 || magic == Some(MAGIC3.as_slice());
    if bytes.len() < 15 || !(v3 || magic == Some(MAGIC.as_slice())) {
        return Err("not an AIQ file (or made by a newer AIQ)".into());
    }
    let rd = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
    let (w, h) = (rd(4), rd(8));
    if w == 0 || h == 0 || w > 1 << 16 || h > 1 << 16 {
        return Err("bad image size in header".into());
    }
    let q = bytes[12];
    let flags = bytes[13];
    let adaptive = flags & 1 == 1;
    let fixed = ((flags >> 1) & 7) as usize;
    let (levels, mut hdr) = if v3 { ([bytes[14] >> 4, bytes[14] & 15], 15) } else { ([0, 0], 14) };
    // flags bit 4 (AIQ3 and later): 16x16 big blocks are allowed
    let big = v3 && flags & 16 != 0;
    let (big32, med) = (v6 && flags & 32 != 0, v6 && flags & 64 != 0);
    // flags bit 7 (AIQ6 only): edge-preserving filter, one more byte of levels
    let epf_levels = if v6 && flags & 128 != 0 {
        let b = *bytes.get(hdr).ok_or("truncated header")?;
        hdr += 1;
        [b >> 4, b & 15]
    } else {
        [0, 0]
    };
    let features = if v6 {
        let b = *bytes.get(hdr).ok_or("truncated header")?;
        hdr += 1;
        b
    } else {
        0
    };
    // refuse features this decoder does not know (a newer encoder's step would be missing)
    if features & !31 != 0 {
        return Err(format!("unsupported AIQ6 feature bits {:#04x} (made by a newer AIQ)", features & !31));
    }
    let full_chroma = features & 4 != 0;
    let (xyb, cfl) = (features & 8 != 0, features & 16 != 0);
    let tools = Tools { big, big32, med, grad: features & 1 != 0, dcfine: features & 2 != 0, levels, epf_levels };
    let strip = if v4 || v6 {
        if bytes.len() < hdr + 2 {
            return Err("truncated file".into());
        }
        let s = u16::from_le_bytes([bytes[hdr], bytes[hdr + 1]]) as usize * 32;
        hdr += 2;
        if s == 0 {
            return Err("bad strip height".into());
        }
        s
    } else {
        0
    };
    let (set, used) = TableSet::read(&bytes[hdr..])?;
    let mut pos = hdr + used;
    let (cw, ch) = if full_chroma { (w, h) } else { ((w + 1) / 2, (h + 1) / 2) };
    let dims = [(w, h, PlaneKind::Luma), (cw, ch, PlaneKind::Chroma), (cw, ch, PlaneKind::Chroma)];
    use rayon::prelude::*;
    let mut planes: Vec<(Plane, Vec<u8>, Vec<u8>)> = if strip == 0 {
        let mut streams = Vec::new();
        for _ in 0..3 {
            if pos + 4 > bytes.len() {
                return Err("truncated file".into());
            }
            let len = rd(pos);
            pos += 4;
            if pos + len > bytes.len() {
                return Err("truncated file".into());
            }
            streams.push(&bytes[pos..pos + len]);
            pos += len;
        }
        (0..3usize)
            .into_par_iter()
            .map(|i| decode_plane(streams[i], dims[i].0, dims[i].1, dims[i].2, q, &set, adaptive, fixed, big, false, false, false, false))
            .collect()
    } else {
        // per plane, per strip a length and a stream; all strips of all planes in parallel
        let ns = (h + strip - 1) / strip;
        let mut jobs = Vec::new();
        for i in 0..3 {
            let rows = if i == 0 || full_chroma { strip } else { strip / 2 };
            for s in 0..ns {
                if pos + 4 > bytes.len() {
                    return Err("truncated file".into());
                }
                let len = rd(pos);
                pos += 4;
                if pos + len > bytes.len() {
                    return Err("truncated file".into());
                }
                let (y0, y1) = strip_range(s, rows, dims[i].1);
                if y0 >= y1 {
                    return Err("bad strip layout".into());
                }
                jobs.push((i, y1 - y0, &bytes[pos..pos + len]));
                pos += len;
            }
        }
        let parts: Vec<(Plane, Vec<u8>, Vec<u8>)> = jobs
            .par_iter()
            .map(|&(i, sh, data)| decode_plane(data, dims[i].0, sh, dims[i].2, q, &set, adaptive, fixed, big, big32, med, tools.dcfine, true))
            .collect();
        let mut it = parts.into_iter();
        let mut out = Vec::new();
        for i in 0..3 {
            let (pw, ph) = (dims[i].0, dims[i].1);
            let (bw, bh) = ((pw + 7) / 8, (ph + 7) / 8);
            let mut p = Plane::new(bw * 8, bh * 8);
            let (mut modes, mut units) = (Vec::new(), Vec::new());
            let mut row = 0;
            for _ in 0..ns {
                let (sp, m, u) = it.next().unwrap();
                let n = sp.d.len();
                p.d[row * p.w..row * p.w + n].copy_from_slice(&sp.d);
                row += sp.h;
                modes.extend(m);
                units.extend(u);
            }
            out.push((p, modes, units));
        }
        out
    };
    // CfL: add the chroma prediction from the luma reconstruction (before any filter)
    if cfl {
        if strip == 0 {
            return Err("bad file: chroma-from-luma without strips".into());
        }
        let (pw, ph) = (planes[1].0.w, planes[1].0.h);
        let (cols, n) = (cfl_cols(pw), cfl_cols(pw) * cfl_cols(ph));
        let mut preds = Vec::new();
        for _ in 0..2 {
            if pos + 4 > bytes.len() {
                return Err("truncated file".into());
            }
            let len = rd(pos);
            pos += 4;
            if pos + len > bytes.len() {
                return Err("truncated file".into());
            }
            let a = cfl_decode_alphas(&bytes[pos..pos + len], n, cols);
            pos += len;
            preds.push(cfl_pred(&planes[0].0, &a, pw, ph, full_chroma));
        }
        for (k, pr) in preds.iter().enumerate() {
            for (v, p) in planes[k + 1].0.d.iter_mut().zip(&pr.d) {
                *v += p;
            }
        }
    }
    // whole-plane steps after the blocks, in the encoder's order
    planes.par_iter_mut().enumerate().for_each(|(i, (p, modes, units))| post_filter(p, modes, units, &set, dims[i].2, q, i, &tools));
    if xyb {
        return Ok(color::xyb_to_rgb(&planes[0].0, &planes[1].0, &planes[2].0, w, h, full_chroma));
    }
    Ok(color::ycc_to_rgb_mode(&planes[0].0, &planes[1].0, &planes[2].0, w, h, full_chroma))
}

/// The decoder-side tools of a file (what the header says).
struct Tools {
    #[allow(dead_code)]
    big: bool,
    #[allow(dead_code)]
    big32: bool,
    #[allow(dead_code)]
    med: bool,
    grad: bool,
    dcfine: bool,
    levels: [u8; 2],
    epf_levels: [u8; 2],
}

/// Gradient restoration, then EPF, then deblocking (long ramps with EPF): the same steps and
/// order as `encode_image`.
#[allow(clippy::too_many_arguments)]
fn post_filter(p: &mut Plane, modes: &[u8], units: &[u8], set: &TableSet, kind: PlaneKind, q: u8, i: usize, tl: &Tools) {
    if tl.grad {
        let t = tables(set, kind, q, 0.0);
        restore_gradients(p, units, modes, &t, tl.dcfine);
    }
    let level = tl.levels[(i > 0) as usize];
    let elevel = tl.epf_levels[(i > 0) as usize];
    if level > 0 || elevel > 0 {
        let steps = block_steps(set, kind, q, modes);
        let (bw, bh, pw, ph) = (p.w / 8, p.h / 8, p.w, p.h);
        let long = tl.epf_levels[0] > 0 || tl.epf_levels[1] > 0;
        crate::deblock::epf(&mut p.d, pw, ph, bw, &steps, elevel);
        if level > 0 {
            crate::deblock::filter_ext(&mut p.d, pw, bw, bh, &steps, level, units, 0, long);
        }
    }
}

#[cfg(test)]
mod tests_grad {
    use super::*;

    /// A synthetic photo: a gentle two-way sky gradient, a hard-edged "mountain" and some
    /// deterministic grain, so that restoration, its edge test and its texture gate all act.
    fn photo(w: u32, h: u32) -> RgbImage {
        RgbImage::from_fn(w, h, |x, y| {
            let (fx, fy) = (x as f32 / w.max(1) as f32, y as f32 / h.max(1) as f32);
            let grain = (((x * 7919 + y * 104729) % 23) as f32 - 11.0) * 0.6;
            let ridge = fy > 0.6 + 0.2 * (fx * 9.0).sin();
            let base = if ridge { [70.0, 60.0 + 30.0 * fx, 50.0] } else { [150.0 + 40.0 * fy, 175.0 + 30.0 * fy, 230.0 - 20.0 * fx] };
            let px = |v: f32| (v + if ridge { grain * 4.0 } else { grain * 0.3 }).clamp(0.0, 255.0) as u8;
            image::Rgb([px(base[0]), px(base[1]), px(base[2])])
        })
    }

    fn enc(img: &RgbImage, q: u8, grad: bool) -> Encoded {
        let set = TableSet::parse("flat:0.5,flat:0.7,flat:0.9,flat:1.2,flat:1.6,flat:2.1,flat:2.8,flat:3.7").unwrap();
        let strat = Strategy::Fixed(7);
        encode_image(
            img,
            &EncodeParams { q, k_lambda: 0.08, metric: Metric::Ssim, set: &set, strategy: &strat, sample_rate: 0.0, seed: 1, deblock: true, big: true, big32: true, dcmed: false, epf: true, grad, dcfine: false, full_chroma: false, xyb: false, cfl: false, strip: 256 },
        )
    }

    /// With gradient restoration the file must decode to exactly the encoder's reconstruction,
    /// for odd sizes, a single pixel and photos smaller or larger than one 32x32 block.
    #[test]
    fn gradient_restoration_round_trips_bit_exactly() {
        for &(w, h) in &[(1, 1), (7, 9), (17, 33), (65, 31), (100, 75), (300, 200)] {
            for &q in &[10u8, 30, 60, 95] {
                let img = photo(w, h);
                let e = enc(&img, q, true);
                let dec = decode_image(&e.bytes).unwrap_or_else(|err| panic!("{w}x{h} q{q}: {err}"));
                assert_eq!(dec.as_raw(), e.to_rgb().as_raw(), "{w}x{h} q{q}: decode differs from the encoder");
            }
        }
    }

    /// The v0.5-v0.7 tools (here 32x32 blocks) make an AIQ6 file; restoration sets feature
    /// bit 0 only when it changed something.
    #[test]
    fn aiq6_feature_bit_only_when_restoration_is_used() {
        let img = photo(300, 200);
        let at = |b: &[u8]| 15 + (b[13] & 128 != 0) as usize;
        let a = enc(&img, 30, true).bytes;
        assert_eq!(&a[0..4], MAGIC6);
        assert_eq!(a[at(&a)] & 1, 1);
        let b = enc(&img, 30, false).bytes;
        assert_eq!(b[at(&b)] & 1, 0);
        let flat = RgbImage::from_pixel(64, 64, image::Rgb([128, 128, 128]));
        let c = enc(&flat, 30, true).bytes;
        assert_eq!(c[at(&c)] & 1, 0);
    }

    /// "Fine DC" (feature bit 1) with and without restoration decodes bit-exactly too.
    #[test]
    fn fine_dc_round_trips_bit_exactly() {
        let set = TableSet::parse("flat:0.5,flat:0.7,flat:0.9,flat:1.2,flat:1.6,flat:2.1,flat:2.8,flat:3.7").unwrap();
        let strat = Strategy::Fixed(7);
        for &(w, h) in &[(17, 33), (100, 75), (300, 200)] {
            for &grad in &[false, true] {
                for &q in &[10u8, 50, 90] {
                    let img = photo(w, h);
                    let e = encode_image(
                        &img,
                        &EncodeParams { q, k_lambda: 0.08, metric: Metric::Ssim, set: &set, strategy: &strat, sample_rate: 0.0, seed: 1, deblock: true, big: true, big32: true, dcmed: false, epf: true, grad, dcfine: true, full_chroma: false, xyb: false, cfl: false, strip: 256 },
                    );
                    assert_eq!(&e.bytes[0..4], MAGIC6);
                    let dec = decode_image(&e.bytes).unwrap();
                    assert_eq!(dec.as_raw(), e.to_rgb().as_raw(), "{w}x{h} q{q} grad {grad}");
                }
            }
        }
    }

    /// Full chroma 4:4:4 (feature bit 2) decodes bit-exactly for odd sizes and multiple strips.
    #[test]
    fn full_chroma_444_round_trips_bit_exactly() {
        let set = TableSet::parse("flat:0.5,flat:0.7,flat:0.9,flat:1.2,flat:1.6,flat:2.1,flat:2.8,flat:3.7").unwrap();
        let strat = Strategy::Fixed(4);
        for &(w, h) in &[(1, 1), (17, 33), (65, 31), (100, 75), (300, 200)] {
            for &q in &[15u8, 60, 90] {
                let img = photo(w, h);
                let e = encode_image(
                    &img,
                    &EncodeParams { q, k_lambda: 0.08, metric: Metric::Ssim, set: &set, strategy: &strat, sample_rate: 0.0, seed: 1, deblock: true, big: true, big32: true, dcmed: false, epf: true, grad: true, dcfine: true, full_chroma: true, xyb: false, cfl: false, strip: 64 },
                );
                assert_eq!(&e.bytes[0..4], MAGIC6);
                let dec = decode_image(&e.bytes).unwrap();
                assert_eq!(dec.as_raw(), e.to_rgb().as_raw(), "444 {w}x{h} q{q}");
            }
        }
    }

    /// Unknown AIQ6 feature bits are refused instead of being silently ignored.
    #[test]
    fn unknown_aiq6_feature_bits_are_refused() {
        let mut b = enc(&photo(300, 200), 30, true).bytes;
        assert_eq!(&b[0..4], MAGIC6);
        // feature byte: after magic, w, h, q, flags, levels and (flags bit 7) the EPF byte
        let at = 15 + (b[13] & 128 != 0) as usize;
        assert_eq!(b[at], 1);
        b[at] |= 32;
        assert!(decode_image(&b).is_err());
    }

    /// XYB (feature bit 3) and chroma-from-luma (bit 4) decode bit-exactly, alone and together,
    /// in 4:2:0 and 4:4:4, for odd sizes and several strips.
    #[test]
    fn xyb_and_cfl_round_trip_bit_exactly() {
        let set = TableSet::parse("psnrhvs:0.5,psnrhvs:0.7,psnrhvs:0.9,psnrhvs:1.2,psnrhvs:1.6,psnrhvs:2.1,psnrhvs:2.8,psnrhvs:3.7").unwrap();
        let strat = Strategy::Fixed(4);
        for &(xyb, cfl) in &[(true, false), (false, true), (true, true)] {
            for &full_chroma in &[false, true] {
                for &(w, h) in &[(1, 1), (17, 33), (65, 31), (300, 200)] {
                    for &q in &[15u8, 75] {
                        let img = photo(w, h);
                        let e = encode_image(
                            &img,
                            &EncodeParams { q, k_lambda: 0.08, metric: Metric::Ssim, set: &set, strategy: &strat, sample_rate: 0.0, seed: 1, deblock: true, big: true, big32: true, dcmed: false, epf: true, grad: true, dcfine: true, full_chroma, xyb, cfl, strip: 64 },
                        );
                        assert_eq!(&e.bytes[0..4], MAGIC6);
                        let dec = decode_image(&e.bytes).unwrap();
                        assert_eq!(dec.as_raw(), e.to_rgb().as_raw(), "xyb {xyb} cfl {cfl} 444 {full_chroma} {w}x{h} q{q}");
                    }
                }
            }
        }
    }

    /// Oracle sampling with strips and CfL collects both luma and chroma samples and round-trips.
    #[test]
    fn oracle_strip_cfl_collects_samples() {
        let set = TableSet::parse("msssim:0.5,msssim:0.9,msssim:1.6,msssim:3.7").unwrap();
        let strat = Strategy::Oracle(crate::select::OracleOpts::default());
        let img = photo(96, 80);
        let e = encode_image(
            &img,
            &EncodeParams { q: 60, k_lambda: 0.08, metric: Metric::Ssim, set: &set, strategy: &strat, sample_rate: 1.0, seed: 42, deblock: false, big: false, big32: false, dcmed: false, epf: false, grad: false, dcfine: false, full_chroma: false, xyb: false, cfl: true, strip: 64 },
        );
        let luma_n = e.samples.iter().filter(|s| s.kind == 0).count();
        let chroma_n = e.samples.iter().filter(|s| s.kind == 1).count();
        assert_eq!(luma_n, 12 * 10, "expected one sample per luma 8x8 block");
        assert_eq!(chroma_n, 2 * 6 * 5, "expected one sample per chroma 8x8 block");
        let dec = decode_image(&e.bytes).unwrap();
        assert_eq!(dec.as_raw(), e.to_rgb().as_raw());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::select::Strategy;

    fn test_image(w: u32, h: u32) -> RgbImage {
        RgbImage::from_fn(w, h, |x, y| {
            let v = ((x * 7 + y * 3) % 256) as u8;
            let n = ((x * 31 + y * 17) % 23) as u8;
            image::Rgb([v, v.wrapping_add(n), 255 - v])
        })
    }

    /// AIQ4: the decoder gives exactly the picture the encoder measured, for strip layouts
    /// with a short last strip and odd sizes.
    #[test]
    fn aiq4_strips_roundtrip() {
        let set = TableSet::parse("annexk:0.6,annexk:1,annexk:1.6,annexk:2.6").unwrap();
        let strat = Strategy::Fixed(1);
        for &(w, h, strip) in &[(70u32, 101u32, 32usize), (64, 64, 64), (33, 200, 96), (100, 31, 32)] {
            let img = test_image(w, h);
            for &(deblock, big) in &[(false, false), (true, true)] {
                let prm = EncodeParams {
                    q: 40,
                    k_lambda: 0.02,
                    metric: Metric::Sse,
                    set: &set,
                    strategy: &strat,
                    sample_rate: 0.0,
                    seed: 1,
                    deblock,
                    big,
                    big32: false,
                    dcmed: false,
                    epf: false,
                    grad: false,
                    dcfine: false,
                    full_chroma: false,
                    xyb: false,
                    cfl: false,
                    strip,
                };
                let enc = encode_image(&img, &prm);
                assert_eq!(&enc.bytes[0..4], MAGIC4);
                let dec = decode_image(&enc.bytes).expect("decodes");
                assert_eq!(dec.as_raw(), enc.to_rgb().as_raw(), "{w}x{h} strip {strip}");
            }
        }
    }
}
