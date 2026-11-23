//! Mode-selection strategies: fixed, oracle (RD search), a simple fitted rule, and a tiny MLP.

use crate::dataset::Sample;
use crate::quant::PlaneKind;
use std::fmt::Write as _;

/// Table-set size the model input is laid out for (the released v3 model: 8).
pub const MODEL_MODES: usize = 8;
const MAX_MODES: usize = MODEL_MODES;

/// Variants of the oracle ("teacher"), added 2026-11-13 to see whether a stronger teacher
/// would be worth retraining the model on.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct OracleOpts {
    /// Two passes: the second one also counts what a block's mode costs its right and
    /// lower neighbours (their mode is coded with this block's mode as context; their
    /// modes are taken from the first pass).
    pub two_pass: bool,
    /// SSIM also on the 8x8 windows that straddle the block's left / top / top-left
    /// edges (closer to the full-image SSIM we report, and it sees blocking at edges).
    pub boundary: bool,
}

pub enum Strategy {
    /// Same table for every block (classic JPEG-like baseline).
    Fixed(usize),
    /// Try every mode and keep the one with the lowest distortion + lambda*bits.
    Oracle(OracleOpts),
    /// Activity threshold rule fitted on the dataset.
    Rule(Rule),
    /// Small neural net trained to imitate the oracle.
    Model(Mlp),
}

impl Strategy {
    pub fn is_adaptive(&self) -> bool {
        !matches!(self, Strategy::Fixed(_))
    }
    pub fn name(&self) -> String {
        match self {
            Strategy::Fixed(m) => format!("fixed{m}"),
            Strategy::Oracle(o) => {
                format!("oracle{}{}", if o.two_pass { "2" } else { "" }, if o.boundary { "b" } else { "" })
            }
            Strategy::Rule(_) => "rule".into(),
            Strategy::Model(_) => "model".into(),
        }
    }
}

// ---------------------------------------------------------------- features
/// |coef| / base step in raster order; [0] is the DC *prediction residual*.
/// Normalising by the step makes the features (mostly) quality independent.
pub fn block_features(coef: &[f32; 64], step: &[f32; 64], dc_pred: f32) -> [f32; 64] {
    let mut f = [0f32; 64];
    f[0] = (coef[0] - dc_pred).abs() / step[0];
    for i in 1..64 {
        f[i] = coef[i].abs() / step[i];
    }
    f
}

/// Block brightness in 0..1 (SSIM's luminance term depends on it).
#[inline]
pub fn block_mean(coef: &[f32; 64]) -> f32 {
    ((coef[0] / 8.0 + 128.0) / 255.0).clamp(0.0, 1.0)
}

pub const NIN: usize = 64 + 4 + 2 * (MAX_MODES + 1);

pub fn model_input(
    f: &[f32; 64],
    mean: f32,
    global: f32,
    kind: PlaneKind,
    q: u8,
    left: Option<u8>,
    above: Option<u8>,
) -> [f32; NIN] {
    let none = MAX_MODES as u8;
    input_raw(f, mean, global, kind as u8, q, left.unwrap_or(none), above.unwrap_or(none))
}

/// sqrt compresses the range like a log but is ~10x cheaper (vectorises).
/// `global` = image-level texture feature (see codec::global_feature).
pub fn input_raw(f: &[f32; 64], mean: f32, global: f32, kind: u8, q: u8, left: u8, above: u8) -> [f32; NIN] {
    let mut x = [0f32; NIN];
    for i in 0..64 {
        x[i] = f[i].sqrt();
    }
    x[64] = kind as f32;
    x[65] = q as f32 / 100.0;
    x[66] = mean;
    x[67] = global;
    // neighbour modes one-hot, MAX_MODES + 1 slots each (last = no neighbour)
    x[68 + (left as usize).min(MAX_MODES)] = 1.0;
    x[68 + MAX_MODES + 1 + (above as usize).min(MAX_MODES)] = 1.0;
    x
}

pub fn sample_input(s: &Sample) -> [f32; NIN] {
    input_raw(&s.f, s.mean, s.global, s.kind, s.q, s.left, s.above)
}

/// One number per block: log of the normalised AC energy.
pub fn activity(f: &[f32; 64]) -> f32 {
    f[1..].iter().map(|v| v * v).sum::<f32>().ln_1p()
}

// ---------------------------------------------------------------- rule
/// Per plane kind: sorted bin lower edges and the mode for each bin.
pub struct Rule {
    pub edges: [Vec<f32>; 2],
    pub modes: [Vec<u8>; 2],
}

impl Rule {
    pub fn pick(&self, kind: PlaneKind, f: &[f32; 64]) -> usize {
        let k = kind as usize;
        let s = activity(f);
        let i = self.edges[k].partition_point(|&e| e <= s).saturating_sub(1);
        self.modes[k][i] as usize
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let mut out = String::from("aiq-rule 1\n");
        for k in 0..2 {
            writeln!(out, "{}", self.edges[k].len()).unwrap();
            for (e, m) in self.edges[k].iter().zip(&self.modes[k]) {
                writeln!(out, "{e} {m}").unwrap();
            }
        }
        std::fs::write(path, out)
    }

    pub fn load(path: &str) -> Result<Rule, String> {
        let txt = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let mut it = txt.split_whitespace().skip(2);
        let mut next = || it.next().ok_or("rule file too short".to_string());
        let mut edges: [Vec<f32>; 2] = [vec![], vec![]];
        let mut modes: [Vec<u8>; 2] = [vec![], vec![]];
        for k in 0..2 {
            let n: usize = next()?.parse().map_err(|_| "bad rule file")?;
            for _ in 0..n {
                edges[k].push(next()?.parse().map_err(|_| "bad rule file")?);
                modes[k].push(next()?.parse().map_err(|_| "bad rule file")?);
            }
        }
        Ok(Rule { edges, modes })
    }
}

/// Fits a monotone activity -> mode mapping (64 quantile bins) that minimises the
/// total regret on the samples. Tries both "busier = coarser" and "busier = finer".
/// (The ordering is by mode index, which only means "stronger" for strength-only sets.)
pub fn fit_rule(samples: &[Sample]) -> Rule {
    const NB: usize = 64;
    let nm = samples.first().map_or(1, |s| s.n as usize);
    let mut edges: [Vec<f32>; 2] = [vec![], vec![]];
    let mut modes: [Vec<u8>; 2] = [vec![], vec![]];
    for k in 0..2u8 {
        let mut acts: Vec<(f32, &Sample)> =
            samples.iter().filter(|s| s.kind == k).map(|s| (activity(&s.f), s)).collect();
        if acts.is_empty() {
            edges[k as usize] = vec![f32::NEG_INFINITY];
            modes[k as usize] = vec![1];
            continue;
        }
        acts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let mut e = vec![f32::NEG_INFINITY];
        for b in 1..NB {
            let v = acts[b * acts.len() / NB].0;
            if v > *e.last().unwrap() {
                e.push(v);
            }
        }
        let nb = e.len();
        let mut cost = vec![[0f64; MAX_MODES]; nb];
        for (a, s) in &acts {
            let b = e.partition_point(|&x| x <= *a) - 1;
            for m in 0..nm {
                cost[b][m] += s.regret[m] as f64;
            }
        }
        let mut best: Option<(f64, Vec<u8>)> = None;
        for dir in [false, true] {
            // dp over bins, mode non-decreasing in "rank" (rank = m or n-1-m)
            let rank = |r: usize| if dir { nm - 1 - r } else { r };
            let mut dp = vec![[f64::MAX; MAX_MODES]; nb];
            let mut from = vec![[0usize; MAX_MODES]; nb];
            for r in 0..nm {
                dp[0][r] = cost[0][rank(r)];
            }
            for b in 1..nb {
                for r in 0..nm {
                    let (mut bv, mut bi) = (f64::MAX, 0);
                    for pr in 0..=r {
                        if dp[b - 1][pr] < bv {
                            bv = dp[b - 1][pr];
                            bi = pr;
                        }
                    }
                    dp[b][r] = bv + cost[b][rank(r)];
                    from[b][r] = bi;
                }
            }
            let (mut r, mut tot) = (0, f64::MAX);
            for rr in 0..nm {
                if dp[nb - 1][rr] < tot {
                    tot = dp[nb - 1][rr];
                    r = rr;
                }
            }
            let mut ms = vec![0u8; nb];
            for b in (0..nb).rev() {
                ms[b] = rank(r) as u8;
                r = from[b][r];
            }
            if best.as_ref().map_or(true, |(t, _)| tot < *t) {
                best = Some((tot, ms));
            }
        }
        edges[k as usize] = e;
        modes[k as usize] = best.unwrap().1;
    }
    Rule { edges, modes }
}

// ---------------------------------------------------------------- MLP
pub struct Layer {
    pub nin: usize,
    pub nout: usize,
    /// w[i * nout + o]
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

pub struct Mlp {
    pub layers: Vec<Layer>,
}

impl Mlp {
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut cur = x.to_vec();
        let n = self.layers.len();
        for (li, l) in self.layers.iter().enumerate() {
            let mut out = l.b.clone();
            for (i, &xi) in cur.iter().enumerate() {
                if xi == 0.0 {
                    continue;
                }
                let row = &l.w[i * l.nout..(i + 1) * l.nout];
                for (o, w) in out.iter_mut().zip(row) {
                    *o += xi * w;
                }
            }
            if li + 1 < n {
                for v in out.iter_mut() {
                    *v = v.max(0.0);
                }
            }
            cur = out;
        }
        cur
    }

    /// Allocation-free forward pass on stack buffers (layers up to 128 wide).
    pub fn pick(&self, x: &[f32]) -> usize {
        let mut a = [0f32; 128];
        let mut b = [0f32; 128];
        let mut n = x.len();
        a[..n].copy_from_slice(x);
        let nl = self.layers.len();
        for (li, l) in self.layers.iter().enumerate() {
            let out = &mut b[..l.nout];
            out.copy_from_slice(&l.b);
            for i in 0..n {
                let xi = a[i];
                if xi != 0.0 {
                    let row = &l.w[i * l.nout..(i + 1) * l.nout];
                    for (o, w) in out.iter_mut().zip(row) {
                        *o += xi * w;
                    }
                }
            }
            if li + 1 < nl {
                for v in out.iter_mut() {
                    *v = v.max(0.0);
                }
            }
            n = l.nout;
            a[..n].copy_from_slice(&b[..n]);
        }
        let mut best = 0;
        for i in 1..n {
            if a[i] > a[best] {
                best = i;
            }
        }
        best
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let mut out = format!("aiq-mlp {}\n", self.layers.len());
        for l in &self.layers {
            writeln!(out, "{} {}", l.nin, l.nout).unwrap();
            for v in &l.w {
                write!(out, "{v} ").unwrap();
            }
            out.push('\n');
            for v in &l.b {
                write!(out, "{v} ").unwrap();
            }
            out.push('\n');
        }
        std::fs::write(path, out)
    }

    pub fn load(path: &str) -> Result<Mlp, String> {
        let txt = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        Mlp::parse(&txt)
    }

    /// The released model, compiled into the binary (so `aiq` works with no extra files).
    pub fn builtin() -> Mlp {
        Mlp::parse(include_str!("../models/aiq_v4.txt")).expect("built-in model is valid")
    }

    /// The earlier model (v0.3-v0.7 local line, flat tables), kept as a fallback (`--model v3`).
    pub fn builtin_v3() -> Mlp {
        Mlp::parse(include_str!("../models/aiq_v3.txt")).expect("built-in model is valid")
    }

    pub fn parse(txt: &str) -> Result<Mlp, String> {
        let mut it = txt.split_whitespace();
        if it.next() != Some("aiq-mlp") {
            return Err("not an aiq-mlp file".into());
        }
        let mut num = || -> Result<f32, String> {
            it.next().ok_or("model file too short")?.parse::<f32>().map_err(|e| e.to_string())
        };
        let nl = num()? as usize;
        let mut layers = Vec::new();
        for _ in 0..nl {
            let (nin, nout) = (num()? as usize, num()? as usize);
            let mut w = Vec::with_capacity(nin * nout);
            for _ in 0..nin * nout {
                w.push(num()?);
            }
            let mut b = Vec::with_capacity(nout);
            for _ in 0..nout {
                b.push(num()?);
            }
            layers.push(Layer { nin, nout, w, b });
        }
        if layers.first().map(|l| l.nin) != Some(NIN) || layers.last().map_or(true, |l| l.nout > MODEL_MODES) {
            return Err(format!("model must have {NIN} inputs and at most {MAX_MODES} outputs (old model? retrain)"));
        }
        if layers.iter().any(|l| l.nout > 128) {
            return Err("layers wider than 128 are not supported".into());
        }
        Ok(Mlp { layers })
    }
}

/// Average regret (bits/block) and oracle agreement of any picker on samples.
pub fn evaluate(samples: &[Sample], pick: impl Fn(&Sample) -> usize) -> (f64, f64) {
    let (mut reg, mut hit) = (0f64, 0usize);
    for s in samples {
        let m = pick(s);
        reg += s.regret[m] as f64;
        hit += (m == s.label as usize) as usize;
    }
    let n = samples.len().max(1) as f64;
    (reg / n, hit as f64 / n)
}
