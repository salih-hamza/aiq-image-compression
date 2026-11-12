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

fn quantize16(coef: &[f32; 256], step: &[f32; 64], dc_pred: f32) -> QBlock16 {
    let zz = &dct16().zigzag;
    let mut q = [0i32; 256];
    let mut rec = [0f32; 256];
    let r = ((coef[0] * 0.5 - dc_pred) / step[0]).round();
    q[0] = r as i32;
    let dc8 = dc_pred + r * step[0];
    rec[0] = 2.0 * dc8;
    let d0 = coef[0] - rec[0];
    let mut dist = d0 * d0;
    for k in 1..256 {
        let i = zz[k];
        let s = step16(step, i);
        let v = (coef[i] / s).round();
        q[k] = v as i32;
        rec[i] = v * s;
        let d = coef[i] - rec[i];
        dist += d * d;
    }
    QBlock16 { q, rec, dist, dc8 }
}

fn dequantize16(q: &[i32; 256], step: &[f32; 64], dc_pred: f32) -> ([f32; 256], f32) {
    let zz = &dct16().zigzag;
    let mut rec = [0f32; 256];
    let dc8 = dc_pred + q[0] as f32 * step[0];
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
fn big_ctx(bigmap: &[bool], bw: usize, bx: usize, by: usize) -> usize {
    let idx = by * bw + bx;
    (bx > 0 && bigmap[idx - 1]) as usize + (by > 0 && bigmap[idx - bw]) as usize
}

/// The 8x8 blocks of a 16x16 block, as (dx, dy) offsets.
const QUAD: [(usize, usize); 4] = [(0, 0), (1, 0), (0, 1), (1, 1)];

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
fn code_block<C: Coder>(c: &mut C, cx: &mut Ctx, mode: usize, q: &mut [i32; 64]) {
    // DC residual
    let nz = c.bit(&mut cx.dc_nz[mode], (q[0] != 0) as u32);
    if nz == 1 {
        let s = c.bypass((q[0] < 0) as u32);
        let m = code_eg(c, &mut cx.dc_eg[mode], q[0].unsigned_abs().saturating_sub(1)) + 1;
        q[0] = if s == 1 { -(m as i32) } else { m as i32 };
    }
    // AC
    let mut last_enc = 0usize;
    for k in (1..64).rev() {
        if q[k] != 0 {
            last_enc = k;
            break;
        }
    }
    let last = code_tree6(c, &mut cx.last[mode], last_enc as u32) as usize;
    for k in 1..=last {
        let n1 = (k >= 2 && q[k - 1] != 0) as usize;
        let n2 = (k >= 3 && q[k - 2] != 0) as usize;
        let nzc = n1 + n2;
        let sig = if k == last {
            1
        } else {
            c.bit(&mut cx.sig[mode][band(k)][nzc], (q[k] != 0) as u32)
        };
        if sig == 1 {
            let bc = bandc(k);
            let a = q[k].unsigned_abs().saturating_sub(1);
            let g = c.bit(&mut cx.gt1[mode][bc][nzc], (a > 0) as u32);
            let mag = if g == 1 { 2 + code_eg(c, &mut cx.mag[mode][bc], a.saturating_sub(1)) } else { 1 };
            let s = c.bypass((q[k] < 0) as u32);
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

fn quantize(coef: &[f32; 64], step: &[f32; 64], dc_pred: f32) -> QBlock {
    let mut q = [0i32; 64];
    let mut rec = [0f32; 64];
    let r = ((coef[0] - dc_pred) / step[0]).round();
    q[0] = r as i32;
    rec[0] = dc_pred + r * step[0];
    let d0 = coef[0] - rec[0];
    let mut dist = d0 * d0;
    for k in 1..64 {
        let i = ZIGZAG[k];
        let v = (coef[i] / step[i]).round();
        q[k] = v as i32;
        rec[i] = v * step[i];
        let d = coef[i] - rec[i];
        dist += d * d;
    }
    QBlock { q, rec, dist }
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

#[inline]
fn dc_pred(dcs: &[f32], bw: usize, bx: usize, by: usize) -> f32 {
    let i = by * bw + bx;
    match (bx > 0, by > 0) {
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

pub struct PlaneOut {
    pub bytes: Vec<u8>,
    /// padded to a multiple of 8
    pub recon: Plane,
    pub mode_hist: [u64; MAX_MODES],
    pub samples: Vec<Sample>,
    /// chosen mode per block, raster order
    pub modes: Vec<u8>,
    /// per 8x8 block: part of a 16x16 block
    pub bigmap: Vec<bool>,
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
            let first = encode_pass(p, kind, &EncodeParams { sample_rate: 0.0, ..*prm }, None);
            return encode_pass(p, kind, prm, Some(&first.modes));
        }
    }
    encode_pass(p, kind, prm, None)
}

/// One encoding pass. `prior` = every block's mode from an earlier pass (oracle2): the
/// oracle then also counts the bits its choice costs the right and lower neighbours.
fn encode_pass(p: &Plane, kind: PlaneKind, prm: &EncodeParams, prior: Option<&[u8]>) -> PlaneOut {
    let t: Tables = tables(prm.set, kind, prm.q, prm.k_lambda);
    let n = prm.set.n();
    let nb = mode_bits(n);
    let (bw, bh) = ((p.w + 7) / 8, (p.h + 7) / 8);
    let mut enc = Encoder::new();
    let mut cx = Ctx::new();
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
        ssim_norm(p, bw, bh)
    } else {
        0.0
    };
    let gfeat = global_feature(norm);
    let d16 = dct16();
    let mut covered = vec![false; bw * bh];
    let mut bigmap = vec![false; bw * bh];

    for by in 0..bh {
        for bx in 0..bw {
            let idx = by * bw + bx;
            if covered[idx] {
                continue; // inside a 16x16 block coded at its top-left position
            }
            if prm.big && bx % 2 == 0 && by % 2 == 0 && bx + 1 < bw && by + 1 < bh {
                let bctx = big_ctx(&bigmap, bw, bx, by);
                let pred = dc_pred(&dcs, bw, bx, by);
                let left = (bx > 0).then(|| modes[idx - 1]);
                let above = (by > 0).then(|| modes[idx - bw]);
                let mctx = mode_ctx(left, above);
                let mut blk16 = [0f32; 256];
                for y in 0..16 {
                    for x in 0..16 {
                        blk16[y * 16 + x] = p.at(bx * 8 + x, by * 8 + y) - 128.0;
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
                        let (b8, _) = quad8(&blk16, &blk16, dx, dy);
                        let c8 = d.forward(&b8);
                        let (m, dc, j, z) = pick(cx, &b8, &c8, sp, lm, am);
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
                            let qb = quantize16(&coef16, &t.step[m], pred);
                            let mut est = CostEst::new();
                            est.bit(&mut cx.big[bctx], 1);
                            code_mode(&mut est, &mut cx.mode[mctx], nb, m);
                            let mut tmp = qb.q;
                            code_block16(&mut est, &mut cx, m, &mut tmp);
                            let dist = if use_ssim {
                                let px = d16.inverse(&qb.rec);
                                let mut loss = 0.0;
                                for &(dx, dy) in QUAD.iter() {
                                    let (a, b) = quad8(&blk16, &px, dx, dy);
                                    loss += 1.0 - block_ssim(&a, &b);
                                }
                                loss * norm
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
                                code_block(&mut est, cx, m, &mut tmp);
                                let dist = if use_ssim { (1.0 - block_ssim(b8, &d.inverse(&qb.rec))) * norm } else { qb.dist };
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
                    Strategy::Model(net) => {
                        // The model picks the four 8x8 tables as usual; the size is then
                        // decided by cost, like the oracle does, but only against the 16x16
                        // block with the four tables' average and the next coarser table
                        // (2 tries instead of all tables: the model stays fast).
                        let lam = t.lambda;
                        let (sm, j8, nz) = four(&mut cx, &mut |cx: &mut Ctx, b8: &[f32; 64], c8: &[f32; 64], sp: f32, lm: Option<u8>, am: Option<u8>| {
                            let f = block_features(c8, &t.ref_step, sp);
                            let x = model_input(&f, block_mean(c8), gfeat, kind, prm.q, lm, am);
                            let m = net.pick(&x).min(n - 1);
                            let qb = quantize(c8, &t.step[m], sp);
                            let mut est = CostEst::new();
                            code_mode(&mut est, &mut cx.mode[mode_ctx(lm, am)], nb, m);
                            let mut tmp = qb.q;
                            code_block(&mut est, cx, m, &mut tmp);
                            let dist = if use_ssim { (1.0 - block_ssim(b8, &d.inverse(&qb.rec))) * norm } else { qb.dist };
                            let z = qb.q[1..].iter().filter(|v| **v != 0).count();
                            (m, qb.rec[0], dist + lam * est.bits, z)
                        });
                        if nz > big_t_max() {
                            None // clearly detailed: keep 8x8 without trying
                        } else {
                            let mut flag0 = CostEst::new();
                            flag0.bit(&mut cx.big[bctx], 0);
                            let avg = ((sm.iter().map(|&v| v as usize).sum::<usize>() + 2) / 4).min(n - 1);
                            let coef16 = d16.forward(&blk16);
                            let mut best16: Option<(usize, QBlock16)> = None;
                            let mut j16 = f32::MAX;
                            for m in [avg, (avg + 1).min(n - 1)] {
                                if best16.as_ref().is_some_and(|b| b.0 == m) {
                                    continue;
                                }
                                let qb = quantize16(&coef16, &t.step[m], pred);
                                let mut est = CostEst::new();
                                est.bit(&mut cx.big[bctx], 1);
                                code_mode(&mut est, &mut cx.mode[mctx], nb, m);
                                let mut tmp = qb.q;
                                code_block16(&mut est, &mut cx, m, &mut tmp);
                                let dist = if use_ssim {
                                    let px = d16.inverse(&qb.rec);
                                    let mut loss = 0.0;
                                    for &(dx, dy) in QUAD.iter() {
                                        let (a, b) = quad8(&blk16, &px, dx, dy);
                                        loss += 1.0 - block_ssim(&a, &b);
                                    }
                                    loss * norm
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
                enc.bit(&mut cx.big[bctx], choice.is_some() as u32);
                if let Some((m, qb)) = choice {
                    if adaptive {
                        code_mode(&mut enc, &mut cx.mode[mctx], nb, m);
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
                        bigmap[i] = true;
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
            let pred = dc_pred(&dcs, bw, bx, by);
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
                        code_block(&mut est, &mut cx, m, &mut tmp);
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
                            loss * norm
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
                    let m = net.pick(&x).min(n - 1);
                    (m, quantize(&coef, &t.step[m], pred))
                }
            };

            if adaptive {
                code_mode(&mut enc, &mut cx.mode[mctx], nb, mode);
            }
            let mut qq = qb.q;
            code_block(&mut enc, &mut cx, mode, &mut qq);
            modes[idx] = mode as u8;
            dcs[idx] = qb.rec[0];
            hist[mode] += 1;
            let px = d.inverse(&qb.rec);
            write_block(&mut recon, bx, by, &px);
        }
    }
    PlaneOut { bytes: enc.finish(), recon, mode_hist: hist, samples, modes, bigmap }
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
) -> (Plane, Vec<u8>, Vec<bool>) {
    let t = tables(set, kind, q, 0.0);
    let n = set.n();
    let nb = mode_bits(n);
    let (bw, bh) = ((w + 7) / 8, (h + 7) / 8);
    let mut dec = Decoder::new(data);
    let mut cx = Ctx::new();
    let mut modes = vec![0u8; bw * bh];
    let mut dcs = vec![0f32; bw * bh];
    let mut recon = Plane::new(bw * 8, bh * 8);
    let d = dct();
    let d16 = dct16();
    let mut covered = vec![false; bw * bh];
    let mut bigmap = vec![false; bw * bh];
    for by in 0..bh {
        for bx in 0..bw {
            let idx = by * bw + bx;
            if covered[idx] {
                continue;
            }
            let left = (bx > 0).then(|| modes[idx - 1]);
            let above = (by > 0).then(|| modes[idx - bw]);
            if big && bx % 2 == 0 && by % 2 == 0 && bx + 1 < bw && by + 1 < bh {
                let bctx = big_ctx(&bigmap, bw, bx, by);
                if dec.bit(&mut cx.big[bctx], 0) == 1 {
                    let mode = if adaptive {
                        code_mode(&mut dec, &mut cx.mode[mode_ctx(left, above)], nb, 0).min(n - 1)
                    } else {
                        fixed_mode.min(n - 1)
                    };
                    let mut q = [0i32; 256];
                    code_block16(&mut dec, &mut cx, mode, &mut q);
                    let pred = dc_pred(&dcs, bw, bx, by);
                    let (rec, dc8) = dequantize16(&q, &t.step[mode], pred);
                    let px = d16.inverse(&rec);
                    write_block16(&mut recon, bx, by, &px);
                    for &(dx, dy) in QUAD.iter() {
                        let i = (by + dy) * bw + bx + dx;
                        modes[i] = mode as u8;
                        dcs[i] = dc8;
                        covered[i] = true;
                        bigmap[i] = true;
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
            code_block(&mut dec, &mut cx, mode, &mut q);
            let pred = dc_pred(&dcs, bw, bx, by);
            let rec = dequantize(&q, &t.step[mode], pred);
            modes[idx] = mode as u8;
            dcs[idx] = rec[0];
            let px = d.inverse(&rec);
            write_block(&mut recon, bx, by, &px);
        }
    }
    (recon, modes, bigmap)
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
        color::ycc_to_rgb(&self.planes[0], &self.planes[1], &self.planes[2], self.w, self.h)
    }
}

pub fn encode_image(img: &RgbImage, prm: &EncodeParams) -> Encoded {
    let ycc = color::rgb_to_ycc(img);
    let (w, h) = (img.width() as usize, img.height() as usize);
    let srcs = [&ycc.y, &ycc.cb, &ycc.cr];
    let outs: Vec<PlaneOut> = {
        use rayon::prelude::*;
        (0..3usize)
            .into_par_iter()
            .map(|i| {
                let kind = if i == 0 { PlaneKind::Luma } else { PlaneKind::Chroma };
                let p = EncodeParams { seed: prm.seed.wrapping_add(i as u64 * 7919), ..*prm };
                encode_plane(srcs[i], kind, &p)
            })
            .collect()
    };
    let mut outs = outs;

    // deblocking: one level for luma, one shared by both chroma planes
    let (mut ly, mut lc) = (0u8, 0u8);
    if prm.deblock {
        let dims = |o: &PlaneOut| (o.recon.w / 8, o.recon.h / 8);
        let steps: Vec<Vec<f32>> = outs
            .iter()
            .enumerate()
            .map(|(i, o)| block_steps(prm.set, if i == 0 { PlaneKind::Luma } else { PlaneKind::Chroma }, prm.q, &o.modes))
            .collect();
        let (yb, cb) = (dims(&outs[0]), dims(&outs[1]));
        ly = crate::deblock::choose_level(&[(&ycc.y, &outs[0].recon, yb.0, yb.1, &steps[0][..], &outs[0].bigmap[..])]);
        lc = crate::deblock::choose_level(&[
            (&ycc.cb, &outs[1].recon, cb.0, cb.1, &steps[1][..], &outs[1].bigmap[..]),
            (&ycc.cr, &outs[2].recon, cb.0, cb.1, &steps[2][..], &outs[2].bigmap[..]),
        ]);
        for (i, o) in outs.iter_mut().enumerate() {
            let (bw, bh) = dims(o);
            let w = o.recon.w;
            crate::deblock::filter(&mut o.recon.d, w, bw, bh, &steps[i], if i == 0 { ly } else { lc }, &o.bigmap, 0);
        }
    }

    let mut bytes = Vec::with_capacity(16 + outs.iter().map(|o| o.bytes.len() + 4).sum::<usize>());
    // AIQ3 when a new tool is used (filter levels and/or big blocks); otherwise exactly AIQ2
    let v3 = ly > 0 || lc > 0 || prm.big;
    bytes.extend_from_slice(if v3 { MAGIC3 } else { MAGIC });
    bytes.extend_from_slice(&(w as u32).to_le_bytes());
    bytes.extend_from_slice(&(h as u32).to_le_bytes());
    bytes.push(prm.q);
    let flags = match prm.strategy {
        Strategy::Fixed(m) => ((*m).min(prm.set.n() - 1) as u8) << 1,
        _ => 1,
    } | if prm.big { 16 } else { 0 };
    bytes.push(flags);
    if v3 {
        bytes.push(ly << 4 | lc);
    }
    prm.set.write(&mut bytes);
    for o in &outs {
        bytes.extend_from_slice(&(o.bytes.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&o.bytes);
    }

    let mse_y = color::plane_mse(&ycc.y, &outs[0].recon);
    let mse_cb = color::plane_mse(&ycc.cb, &outs[1].recon);
    let mse_cr = color::plane_mse(&ycc.cr, &outs[2].recon);
    let mut mode_hist = [[0u64; MAX_MODES]; 3];
    let mut samples = Vec::new();
    let mut planes = Vec::new();
    let mut luma_modes = Vec::new();
    for (i, o) in outs.into_iter().enumerate() {
        mode_hist[i] = o.mode_hist;
        samples.extend(o.samples);
        planes.push(o.recon);
        if i == 0 {
            luma_modes = o.modes;
        }
    }
    let planes: [Plane; 3] = planes.try_into().ok().unwrap();
    Encoded { bytes, w, h, planes, mode_hist, samples, mse_y, mse_cb, mse_cr, luma_modes }
}

pub fn decode_image(bytes: &[u8]) -> Result<RgbImage, String> {
    // AIQ2, or AIQ3 = AIQ2 + one byte of deblocking levels (luma << 4 | chroma) after flags
    let v3 = bytes.len() >= 4 && &bytes[0..4] == MAGIC3;
    if bytes.len() < 15 || !(v3 || &bytes[0..4] == MAGIC) {
        return Err("not an AIQ file".into());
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
    let (levels, hdr) = if v3 { ([bytes[14] >> 4, bytes[14] & 15], 15) } else { ([0, 0], 14) };
    // flags bit 4 (AIQ3 only): 16x16 big blocks are allowed
    let big = v3 && flags & 16 != 0;
    let (set, used) = TableSet::read(&bytes[hdr..])?;
    let mut pos = hdr + used;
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
    let (cw, ch) = ((w + 1) / 2, (h + 1) / 2);
    let dims = [(w, h, PlaneKind::Luma), (cw, ch, PlaneKind::Chroma), (cw, ch, PlaneKind::Chroma)];
    use rayon::prelude::*;
    let planes: Vec<Plane> = (0..3usize)
        .into_par_iter()
        .map(|i| {
            let (mut p, modes, bigmap) = decode_plane(streams[i], dims[i].0, dims[i].1, dims[i].2, q, &set, adaptive, fixed, big);
            let level = levels[(i > 0) as usize];
            if level > 0 {
                let steps = block_steps(&set, dims[i].2, q, &modes);
                let (bw, bh, pw) = (p.w / 8, p.h / 8, p.w);
                crate::deblock::filter(&mut p.d, pw, bw, bh, &steps, level, &bigmap, 0);
            }
            p
        })
        .collect();
    Ok(color::ycc_to_rgb(&planes[0], &planes[1], &planes[2], w, h))
}
