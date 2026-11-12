//! Training of the mode-selection MLP with Burn 0.22 (GPU via wgpu, or CPU via flex).
//!
//! Loss = expected regret (softmax-weighted extra bits vs the oracle) + 0.1 * cross-entropy.
//! Minimising expected regret teaches the net that some wrong picks are cheap and others
//! expensive, which matters more than raw accuracy.

use crate::dataset::{self, Sample};
use crate::select::{self, Layer, Mlp, NIN};
use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::{activation, Device, DeviceKind, Int, Tensor, TensorData};
use std::time::Instant;

pub struct TrainConfig {
    pub epochs: usize,
    pub hidden: usize,
    pub batch: usize,
    pub lr: f64,
    pub gpu: bool,
    /// cap on training records kept in memory
    pub max: usize,
}

#[derive(Module, Debug)]
pub struct Net {
    l1: Linear,
    l2: Linear,
    l3: Linear,
}

impl Net {
    fn new(hidden: usize, nout: usize, device: &Device) -> Self {
        Net {
            l1: LinearConfig::new(NIN, hidden).init(device),
            l2: LinearConfig::new(hidden, hidden / 2).init(device),
            l3: LinearConfig::new(hidden / 2, nout).init(device),
        }
    }
    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let x = activation::relu(self.l1.forward(x));
        let x = activation::relu(self.l2.forward(x));
        self.l3.forward(x)
    }
}

fn layer_to_cpu(l: &Linear) -> Layer {
    let w = l.weight.val();
    let [nin, nout] = w.dims();
    let w: Vec<f32> = w.into_data().convert::<f32>().to_vec().unwrap();
    let b: Vec<f32> = match &l.bias {
        Some(b) => b.val().into_data().convert::<f32>().to_vec().unwrap(),
        None => vec![0.0; nout],
    };
    Layer { nin, nout, w, b }
}

fn to_mlp(n: &Net) -> Mlp {
    Mlp { layers: vec![layer_to_cpu(&n.l1), layer_to_cpu(&n.l2), layer_to_cpu(&n.l3)] }
}

struct Split {
    x: Vec<f32>,
    regret: Vec<f32>,
    label: Vec<i64>,
    n: usize,
}

impl Split {
    fn push(&mut self, v: &Sample, nm: usize) {
        self.x.extend_from_slice(&select::sample_input(v));
        // cap regrets so a few huge blocks don't dominate the loss
        self.regret.extend(v.regret[..nm].iter().map(|r| r.min(64.0)));
        self.label.push(v.label as i64);
        self.n += 1;
    }
}

/// Loads one or more data files (comma separated) without holding raw records in memory.
/// The last 5% of every file (= its last images) is held out for validation. If the files
/// hold more than `max` training records, every k-th record is kept (uniform thinning).
fn load_streaming(data: &str, max: usize) -> Result<(Split, Vec<Sample>, usize), String> {
    let files: Vec<&str> = data.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
    let mut total_train = 0usize;
    let mut counts = Vec::new();
    for f in &files {
        let n = dataset::count(f).map_err(|e| format!("{f}: {e}"))?;
        counts.push(n);
        total_train += n - n / 20;
    }
    let keep_every = total_train.div_ceil(max.max(1)).max(1);
    let cap = total_train / keep_every + files.len();
    let mut split = Split {
        x: Vec::with_capacity(cap * NIN),
        regret: Vec::with_capacity(cap * crate::dataset::DATA_MODES),
        label: Vec::with_capacity(cap),
        n: 0,
    };
    let mut val = Vec::new();
    let mut nm = 0usize;
    for (f, &n) in files.iter().zip(&counts) {
        let val_from = n - n / 20;
        let mut err = None;
        dataset::stream(f, |i, s| {
            if nm == 0 {
                nm = s.n as usize;
            } else if s.n as usize != nm && err.is_none() {
                err = Some(format!("{f}: table sets with different sizes cannot be mixed"));
            }
            if i >= val_from {
                val.push(s);
            } else if i % keep_every == 0 {
                split.push(&s, nm);
            }
        })
        .map_err(|e| format!("{f}: {e}"))?;
        if let Some(e) = err {
            return Err(e);
        }
    }
    if keep_every > 1 {
        println!("{total_train} training records, keeping every {keep_every}th (--max {max})");
    }
    Ok((split, val, nm))
}

pub fn run(data: &str, out: &str, cfg: &TrainConfig) -> Result<(), String> {
    let (train, val, nm) = load_streaming(data, cfg.max)?;
    if train.n < 1000 {
        return Err(format!("only {} samples, need more data", train.n));
    }
    let val = &val[..];
    let dev = if cfg.gpu {
        println!("backend: GPU (wgpu)");
        Device::wgpu(DeviceKind::DefaultDevice).autodiff()
    } else {
        println!("backend: CPU (flex)");
        Device::flex().autodiff()
    };
    println!(
        "train {} / val {} samples, {nm} modes, batch {}, hidden {}",
        train.n,
        val.len(),
        cfg.batch,
        cfg.hidden
    );

    let mut model = Net::new(cfg.hidden, nm, &dev);
    let mut optim = AdamConfig::new().init();
    let mut order: Vec<i64> = (0..train.n as i64).collect();
    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut best_reg = f64::MAX;
    let t0 = Instant::now();

    // The whole training set lives in GPU memory (uploaded once, ~0.4 KB per record);
    // every batch is gathered on the GPU, so the CPU no longer builds and copies batches.
    let ntr = train.n;
    let tu = Instant::now();
    let x_all = Tensor::<2>::from_data(TensorData::new(train.x, [ntr, NIN]), &dev);
    let r_all = Tensor::<2>::from_data(TensorData::new(train.regret, [ntr, nm]), &dev);
    let y_all = Tensor::<1, Int>::from_data(TensorData::new(train.label, [ntr]), &dev);
    println!("training set uploaded to the device in {:.1}s", tu.elapsed().as_secs_f64());

    for epoch in 0..cfg.epochs {
        let t = Instant::now();
        for i in (1..order.len()).rev() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            order.swap(i, (rng % (i as u64 + 1)) as usize);
        }
        let perm = Tensor::<1, Int>::from_data(TensorData::new(order.clone(), [ntr]), &dev);
        // cosine learning-rate decay
        let lr = cfg.lr * 0.5 * (1.0 + (std::f64::consts::PI * epoch as f64 / cfg.epochs as f64).cos());
        let mut loss_sum = 0f64;
        let mut nb = 0usize;
        let mut start = 0usize;
        while start < ntr {
            let end = (start + cfg.batch).min(ntr);
            let idx = perm.clone().slice([start..end]);
            start = end;
            let x = x_all.clone().select(0, idx.clone());
            let r = r_all.clone().select(0, idx.clone());
            let y = y_all.clone().select(0, idx);
            let logp = activation::log_softmax(model.forward(x), 1);
            let exp_regret = (logp.clone().exp() * r).sum_dim(1).mean();
            let ce = (logp * y.one_hot(nm).float()).sum_dim(1).mean().neg();
            let loss = exp_regret + ce * 0.1;
            // reading the loss forces a GPU sync; only do it every 50 batches
            if nb % 50 == 0 {
                loss_sum += loss.clone().into_scalar::<f32>() as f64;
            }
            nb += 1;
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optim.step(lr, model, grads);
        }
        // validation on CPU with the exported weights (exactly what the codec will run)
        let mlp = to_mlp(&model);
        let (vr, va) = select::evaluate(val, |s| mlp.pick(&select::sample_input(s)));
        println!(
            "epoch {:>2}: loss {:.4}  val regret {:.3} bits/block  val agree {:.1}%  lr {:.5}  {:.1}s",
            epoch + 1,
            loss_sum / ((nb + 49) / 50).max(1) as f64,
            vr,
            va * 100.0,
            lr,
            t.elapsed().as_secs_f64()
        );
        if vr < best_reg {
            best_reg = vr;
            mlp.save(out).map_err(|e| e.to_string())?;
        }
    }
    println!("baselines on the same validation images:");
    for m in 0..nm {
        let (r, _) = select::evaluate(val, |_| m);
        println!("  always mode {m}: regret {r:.3} bits/block");
    }
    println!("best val regret {best_reg:.3} -> saved {out}  (total {:.0}s)", t0.elapsed().as_secs_f64());
    Ok(())
}

/// Trains on ALL records: the training part of every file is cut into chunks of CHUNK
/// records, every chunk is uploaded to GPU memory once (~0.4 KB per record: 24M records
/// ~ 9.4 GB VRAM; RAM holds one chunk at a time). Each epoch visits the chunks in random
/// order, GROUP at a time (mixed from different files), joined and shuffled on the GPU.
pub fn run_chunked(data: &str, out: &str, cfg: &TrainConfig) -> Result<(), String> {
    const CHUNK: usize = 500_000;
    const GROUP: usize = 8;
    let files: Vec<&str> = data.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
    let mut chunks: Vec<(usize, usize, usize)> = Vec::new();
    let mut val: Vec<Sample> = Vec::new();
    let mut nm = 0usize;
    for (fi, f) in files.iter().enumerate() {
        let n = dataset::count(f).map_err(|e| format!("{f}: {e}"))?;
        let vfrom = n - n / 20;
        let mut s = 0;
        while s < vfrom {
            let l = CHUNK.min(vfrom - s);
            chunks.push((fi, s, l));
            s += l;
        }
        // held-out part (last images of the file); every 4th record keeps validation quick
        let v = dataset::read_range(f, vfrom, n - vfrom).map_err(|e| format!("{f}: {e}"))?;
        for s in v.into_iter().step_by(4) {
            if nm == 0 {
                nm = s.n as usize;
            } else if s.n as usize != nm {
                return Err(format!("{f}: table sets with different sizes cannot be mixed"));
            }
            val.push(s);
        }
    }
    let total: usize = chunks.iter().map(|c| c.2).sum();
    if total == 0 {
        return Err("no training records".into());
    }
    let dev = if cfg.gpu {
        println!("backend: GPU (wgpu), chunked training over all records");
        Device::wgpu(DeviceKind::DefaultDevice).autodiff()
    } else {
        println!("backend: CPU (flex), chunked training over all records");
        Device::flex().autodiff()
    };
    println!(
        "train {total} records in {} chunks ({} files) / val {} samples, {nm} modes, batch {}, hidden {}",
        chunks.len(),
        files.len(),
        val.len(),
        cfg.batch,
        cfg.hidden
    );

    let mut model = Net::new(cfg.hidden, nm, &dev);
    let mut optim = AdamConfig::new().init();
    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut next = move |m: u64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng % m
    };
    // Upload every chunk once; the whole dataset then stays in GPU memory (VRAM), and RAM
    // only ever holds one chunk while it is being converted.
    let tu = Instant::now();
    let mut gpu: Vec<(Tensor<2>, Tensor<2>, Tensor<1, Int>, usize)> = Vec::with_capacity(chunks.len());
    // ~300k training records kept on the CPU: their regret next to the validation regret
    // shows whether the model starts to memorise (train keeps falling, val does not)
    let probe_step = (total / 300_000).max(1);
    let mut probe: Vec<Sample> = Vec::with_capacity(total / probe_step + chunks.len());
    for (ci, &(fi, s, l)) in chunks.iter().enumerate() {
        let v = dataset::read_range(files[fi], s, l).map_err(|e| e.to_string())?;
        probe.extend(v.iter().step_by(probe_step).cloned());
        let mut split = Split { x: Vec::with_capacity(l * NIN), regret: Vec::with_capacity(l * nm), label: Vec::with_capacity(l), n: 0 };
        for x in &v {
            split.push(x, nm);
        }
        drop(v);
        let n = split.n;
        gpu.push((
            Tensor::<2>::from_data(TensorData::new(split.x, [n, NIN]), &dev),
            Tensor::<2>::from_data(TensorData::new(split.regret, [n, nm]), &dev),
            Tensor::<1, Int>::from_data(TensorData::new(split.label, [n]), &dev),
            n,
        ));
        if (ci + 1) % 10 == 0 || ci + 1 == chunks.len() {
            println!("  uploaded {}/{} chunks to the GPU ({:.0}s)", ci + 1, chunks.len(), tu.elapsed().as_secs_f64());
        }
    }
    let mut ids: Vec<usize> = (0..gpu.len()).collect();

    let mut best_reg = f64::MAX;
    let t0 = Instant::now();
    for epoch in 0..cfg.epochs {
        let t = Instant::now();
        let lr = cfg.lr * 0.5 * (1.0 + (std::f64::consts::PI * epoch as f64 / cfg.epochs as f64).cos());
        for i in (1..ids.len()).rev() {
            let j = next(i as u64 + 1) as usize;
            ids.swap(i, j);
        }
        let (mut loss_sum, mut nb, mut nl) = (0f64, 0usize, 0usize);
        for group in ids.chunks(GROUP) {
            // join GROUP chunks (from different files) on the GPU and shuffle across them
            let x_all = Tensor::cat(group.iter().map(|&i| gpu[i].0.clone()).collect(), 0);
            let r_all = Tensor::cat(group.iter().map(|&i| gpu[i].1.clone()).collect(), 0);
            let y_all = Tensor::cat(group.iter().map(|&i| gpu[i].2.clone()).collect(), 0);
            let ng: usize = group.iter().map(|&i| gpu[i].3).sum();
            let mut order: Vec<i64> = (0..ng as i64).collect();
            for i in (1..ng).rev() {
                let j = next(i as u64 + 1) as usize;
                order.swap(i, j);
            }
            let perm = Tensor::<1, Int>::from_data(TensorData::new(order, [ng]), &dev);
            let mut start = 0usize;
            while start < ng {
                let end = (start + cfg.batch).min(ng);
                let idx = perm.clone().slice([start..end]);
                start = end;
                let x = x_all.clone().select(0, idx.clone());
                let r = r_all.clone().select(0, idx.clone());
                let y = y_all.clone().select(0, idx);
                let logp = activation::log_softmax(model.forward(x), 1);
                let exp_regret = (logp.clone().exp() * r).sum_dim(1).mean();
                let ce = (logp * y.one_hot(nm).float()).sum_dim(1).mean().neg();
                let loss = exp_regret + ce * 0.1;
                if nb % 50 == 0 {
                    loss_sum += loss.clone().into_scalar::<f32>() as f64;
                    nl += 1;
                }
                nb += 1;
                let grads = GradientsParams::from_grads(loss.backward(), &model);
                model = optim.step(lr, model, grads);
            }
        }
        let mlp = to_mlp(&model);
        let (vr, va) = select::evaluate(&val, |s| mlp.pick(&select::sample_input(s)));
        let (tr, ta) = select::evaluate(&probe, |s| mlp.pick(&select::sample_input(s)));
        println!(
            "epoch {:>2}: loss {:.4}  train regret {:.3} ({:.1}%)  val regret {:.3} bits/block  val agree {:.1}%  gap {:+.3}  lr {:.5}  {:.1}s",
            epoch + 1,
            loss_sum / nl.max(1) as f64,
            tr,
            ta * 100.0,
            vr,
            va * 100.0,
            vr - tr,
            lr,
            t.elapsed().as_secs_f64()
        );
        if vr < best_reg {
            best_reg = vr;
            mlp.save(out).map_err(|e| e.to_string())?;
        }
    }
    println!("best val regret {best_reg:.3} -> saved {out}  (total {:.0}s)", t0.elapsed().as_secs_f64());
    Ok(())
}
