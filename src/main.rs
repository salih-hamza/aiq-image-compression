//! aiq — DCT image codec with per-block quantization-mode choice (fixed / oracle / rule / AI).
// The desktop build is a windowed app on Windows (no console window when double-clicked);
// command-line use attaches to the console it was started from (see attach_console).
#![cfg_attr(all(windows, feature = "gui"), windows_subsystem = "windows")]

mod codec;
mod color;
mod dataset;
mod dct;
mod deblock;
#[cfg(feature = "gui")]
mod gui;
mod metrics;
mod quant;
mod rc;
mod select;
mod server;
#[cfg(feature = "train")]
mod train;

use codec::{decode_image, encode_image, EncodeParams, Metric};
use rayon::prelude::*;
use select::{Mlp, Rule, Strategy};
use std::collections::HashMap;
use std::time::Instant;

/// Lambda factor; 0.02 gave the best oracle BD-rate on Kodak (sweep 0.006..0.1).
const DEFAULT_K: f32 = 0.02;

const USAGE: &str = "\
aiq v0.9 — AI-guided adaptive quantization image codec (AIQ6 / aiq_v5)

  aiq encode <in.png> <out.aiq> [--q 50] [--mode oracle|fixed0..7|rule=FILE|model=FILE] [--k 0.08]
  aiq decode <in.aiq> <out.png>
  aiq bench  <image dir> [--q 25,40,55,70,85] [--modes jpeg,jxl,model=...] [--k 0.08] [--strip 256]
             [--verify] [--ssimulacra2] [--bands 10-40,45-75,78-90,91-97] [--json out.json] [--limit N]
  aiq gen-data <image dir> <out.bin> [--q 10,25,40,55,70,82,90,95,98] [--sample 0.02] [--k 0.08]
               [--strip 256] [--cfl] [--limit N]
  aiq sitepics <a.png,b.png,...> <out dir> [--ref-q 85] [--mode model=FILE] [--jxl] [--ssimulacra2]
               [--strip 256] [--deblock] [--big] [--big32] [--epf] [--grad] [--dcfine] [--cfl]
       website side-by-side PNGs (AIQ, JPEG, optional JPEG XL) + 8-colour decision map + pics.js
  aiq demo <in.png> <out dir> [--q 40] [--mode oracle] [--k 0.08]
       same file size: fixed table vs per-block choice, plus a colour map of the chosen tables
  aiq abtest <a.png,b.png,...> <out dir> [--q 30] [--mode model=FILE]
       blind-test material: the mode vs JPEG / fixed Annex K / fixed flat at the same file size
  aiq [file]                             (no arguments, or one .aiq/.png/.jpg file) desktop build:
       open the app window; command-line build: start the web app and open the browser
  aiq serve [--model FILE|v3] [--port 8099] [--444] [--no-cfl] [--no-browser]
            [--no-deblock] [--no-big] [--no-big32] [--no-epf] [--no-grad] [--no-dcfine] [--strip 256]
       local web app: drop a photo, compare JPEG / JPEG XL vs AIQ v0.9; results at /results/
  aiq origtest <a.png,...> <out dir> [--ref-q 90] [--ratios 1,0.8,0.7,0.6] [--mode model=FILE]
       'which one is the original?' material: JPEG q90 and the mode at fractions of its size
  Encoding flags: --metric sse|ssim, --deblock (~db), --big (~16), --big32 (~32), --epf (~epf),
  --dcmed (~med), --grad (~gr, gradient restoration), --dcfine (~dcf, finer 16x16/32x32 DC),
  --cfl (~cfl, chroma-from-luma), --444 (~444, full chroma), --strip N (parallel rows, 256 default in app),
  --sizemap FILE (encode: writes block-size colour map). Files use the AIQ6 format (decoders need zero AI).
  Built-in release model (app default): aiq_v5 (19,912 params, 86->128->64->8) with msssim x8 tables,
  RDOQ (AIQ_RDOQ=0.03), CfL, 8/16/32 DCT, gradient restoration, fine DC, EPF, deblocking, 256-row strips.
  Tables: --tables SET (default annexk:0.6,1,1.6,2.6 for raw CLI; msssim:0.5..3.7 in app).
  Base tables: annexk flat msssim robidoux psnrhvs klein watson ahumada peterson.
  In bench --modes, NAME@SET~flags uses its own set with '+' between modes (e.g. model=models/aiq_v5.txt@msssim:0.5+...~32~db~epf~gr~dcf~cfl).
  aiq fit-rule <data.bin> <rule.txt>
  aiq eval <data.bin> [--rule rule.txt] [--model model.txt]
  aiq train <a.bin,b.bin,...> <model.txt> [--backend gpu|cpu] [--epochs 15] [--hidden 128] [--batch 4096] [--lr 0.002]
       [--max 6000000 (thin to fit RAM) | --all (chunked: every record, ~1.5 GB RAM)]
";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // Desktop build: no arguments, or a single file (double-clicked .aiq, "Open with",
    // dropped on the program) opens the window.
    #[cfg(feature = "gui")]
    {
        let one_file = args.len() == 1 && std::path::Path::new(&args[0]).is_file();
        if args.is_empty() || one_file {
            let first = one_file.then(|| std::path::PathBuf::from(&args[0]));
            if let Err(e) = gui::run(first) {
                // wgpu could not start: try again in a new process with OpenGL
                if std::env::var_os("AIQ_RENDERER").is_none() {
                    if let Ok(exe) = std::env::current_exe() {
                        let st = std::process::Command::new(exe).args(&args).env("AIQ_RENDERER", "glow").env("AIQ_FIRST_ERROR", &e).status();
                        if let Ok(st) = st {
                            std::process::exit(st.code().unwrap_or(1));
                        }
                    }
                }
                // no usable graphics at all (e.g. a VM): fall back to the browser app
                let first = std::env::var("AIQ_FIRST_ERROR").map(|f| format!("{f}\n")).unwrap_or_default();
                gui::message(&format!("The AIQ window could not be opened:\n{first}{e}\n\nStarting the browser version instead."));
                if let Err(e) = server::run(app_config(true)) {
                    gui::message(&format!("AIQ could not start: {e}"));
                    std::process::exit(1);
                }
            }
            return;
        }
        attach_console();
    }
    // No arguments (e.g. double-clicked): start the web app and open the browser.
    if args.is_empty() {
        if let Err(e) = server::run(app_config(true)) {
            eprintln!("error: {e}");
            eprintln!("Press Enter to close.");
            let _ = std::io::stdin().read_line(&mut String::new());
            std::process::exit(1);
        }
        return;
    }
    // A single .aiq file (double-clicked with "Open with -> aiq", or dropped on aiq.exe):
    // decode it and show it in the system's image viewer.
    if args.len() == 1 && args[0].to_ascii_lowercase().ends_with(".aiq") && std::path::Path::new(&args[0]).is_file() {
        if let Err(e) = view_aiq(&args[0]) {
            eprintln!("error: {e}");
            eprintln!("Press Enter to close.");
            let _ = std::io::stdin().read_line(&mut String::new());
            std::process::exit(1);
        }
        return;
    }
    let (pos, opt) = parse_args(&args);
    let cmd = pos.first().map(String::as_str).unwrap_or("");
    let res = match cmd {
        "encode" if pos.len() >= 3 => cmd_encode(&pos[1], &pos[2], &opt),
        "decode" if pos.len() >= 3 => cmd_decode(&pos[1], &pos[2]),
        "bench" if pos.len() >= 2 => cmd_bench(&pos[1], &opt),
        "gen-data" if pos.len() >= 3 => cmd_gen_data(&pos[1], &pos[2], &opt),
        "demo" if pos.len() >= 3 => cmd_demo(&pos[1], &pos[2], &opt),
        "abtest" if pos.len() >= 3 => cmd_abtest(&pos[1], &pos[2], &opt),
        "origtest" if pos.len() >= 3 => cmd_origtest(&pos[1], &pos[2], &opt),
        "sitepics" if pos.len() >= 3 => cmd_sitepics(&pos[1], &pos[2], &opt),
        "calib" if pos.len() >= 3 => cmd_calib(&pos[1], &pos[2], &opt),
        "qtest" if pos.len() >= 2 => cmd_qtest(&pos[1], &opt),
        "serve" => cmd_serve(&opt),
        "fit-rule" if pos.len() >= 3 => cmd_fit_rule(&pos[1], &pos[2]),
        "eval" if pos.len() >= 2 => cmd_eval(&pos[1], &opt),
        "train" if pos.len() >= 3 => cmd_train(&pos[1], &pos[2], &opt),
        _ => {
            eprint!("{USAGE}");
            std::process::exit(2);
        }
    };
    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

/// Decodes an .aiq file to a PNG in the temp folder and opens it with the default viewer.
fn view_aiq(path: &str) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let img = codec::decode_image(&bytes)?;
    let stem = std::path::Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or("aiq");
    let dir = std::env::temp_dir().join("aiq-view");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let png = dir.join(format!("{stem}.png"));
    img.save(&png).map_err(|e| e.to_string())?;
    let p = png.to_string_lossy().to_string();
    #[cfg(target_os = "windows")]
    let r = server::quiet("cmd").args(["/C", "start", "", &p]).status();
    #[cfg(target_os = "macos")]
    let r = std::process::Command::new("open").arg(&p).status();
    #[cfg(all(unix, not(target_os = "macos")))]
    let r = std::process::Command::new("xdg-open").arg(&p).status();
    if r.map(|s| !s.success()).unwrap_or(true) {
        println!("Decoded to {p}");
    }
    Ok(())
}

/// Settings of the released app (web and desktop): built-in model, release tables, AIQ6
/// (strips + 32x32 blocks, edge-preserving filter, gradient restoration, fine DC).
fn app_config(open_browser: bool) -> server::Config {
    server::Config {
        port: 8099,
        model: None,
        set: quant::TableSet::parse(RELEASE_SET).expect("valid table set"),
        k: 0.08,
        deblock: true,
        big: true,
        big32: true,
        dcmed: false,
        epf: true,
        grad: true,
        dcfine: true,
        full_chroma: false,
        // XYB is in the format but not the app default yet: with the app's colour-SSIM floor it
        // can blow up on colourful photos (kodim06 vs JPEG XL q60: +68 % vs +9 % with CfL only)
        xyb: false,
        cfl: true,
        strip: RELEASE_STRIP,
        open_browser,
    }
}

/// Windowed (desktop) build on Windows: print to the console the command was typed in.
#[cfg(feature = "gui")]
fn attach_console() {
    #[cfg(windows)]
    {
        extern "system" {
            fn AttachConsole(process_id: u32) -> i32;
        }
        // ATTACH_PARENT_PROCESS; fails harmlessly when there is no parent console
        unsafe {
            AttachConsole(u32::MAX);
        }
    }
}

type Opts = HashMap<String, String>;

fn parse_args(args: &[String]) -> (Vec<String>, Opts) {
    let mut pos = Vec::new();
    let mut opt = HashMap::new();
    let mut i = 0;
    while i < args.len() {
        if let Some(k) = args[i].strip_prefix("--") {
            if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                opt.insert(k.to_string(), args[i + 1].clone());
                i += 2;
            } else {
                opt.insert(k.to_string(), String::new());
                i += 1;
            }
        } else {
            pos.push(args[i].clone());
            i += 1;
        }
    }
    (pos, opt)
}

fn get<T: std::str::FromStr>(o: &Opts, k: &str, d: T) -> Result<T, String> {
    match o.get(k) {
        Some(v) => v.parse().map_err(|_| format!("bad value for --{k}: {v}")),
        None => Ok(d),
    }
}

fn qlist(o: &Opts) -> Result<Vec<u8>, String> {
    o.get("q")
        .map(String::as_str)
        .unwrap_or("25,40,55,70,85")
        .split(',')
        .map(|s| s.trim().parse::<u8>().map_err(|_| format!("bad quality {s}")))
        .collect()
}

fn metric(o: &Opts) -> Result<Metric, String> {
    match o.get("metric").map(String::as_str).unwrap_or("sse") {
        "sse" | "psnr" => Ok(Metric::Sse),
        "ssim" => Ok(Metric::Ssim),
        m => Err(format!("unknown metric '{m}' (sse|ssim)")),
    }
}

/// Lambda factor default: best values found on Kodak (SSE 0.02, SSIM 0.04).
fn kval(o: &Opts, met: Metric) -> Result<f32, String> {
    get(o, "k", if met == Metric::Ssim { 0.04 } else { DEFAULT_K })
}

/// --tables "robidoux:1,klein:1.6" (or with '+' instead of ',')
fn table_set(o: &Opts) -> Result<quant::TableSet, String> {
    parse_set(o.get("tables").map(String::as_str).unwrap_or(quant::DEFAULT_SET))
}

fn parse_set(s: &str) -> Result<quant::TableSet, String> {
    quant::TableSet::parse(&s.replace('+', ","))
}

/// "NAME" or "NAME@SET" where SET uses '+' between modes, e.g. oracle@robidoux:1+klein:1.6
fn parse_strategy_set(s: &str, default: &quant::TableSet) -> Result<(Strategy, quant::TableSet), String> {
    let (name, set) = match s.split_once('@') {
        Some((n, set)) => (n, parse_set(set)?),
        None => (s, default.clone()),
    };
    let st = parse_strategy(name)?;
    if let Strategy::Fixed(m) = st {
        if m >= set.n() {
            return Err(format!("{name}: the table set has only {} modes", set.n()));
        }
    }
    Ok((st, set))
}

fn parse_strategy(s: &str) -> Result<Strategy, String> {
    if let Some(m) = s.strip_prefix("fixed") {
        let m: usize = m.parse().map_err(|_| format!("bad mode {s}"))?;
        // the file header has 3 bits for a fixed mode
        if m >= 8 {
            return Err(format!("mode {m} out of range (fixed modes 0..7)"));
        }
        return Ok(Strategy::Fixed(m));
    }
    // oracle, oracle2 (two passes, neighbour-aware), oracleb (edge-aware SSIM), oracle2b (both)
    if let Some(rest) = s.strip_prefix("oracle") {
        let opts = match rest {
            "" => select::OracleOpts::default(),
            "2" => select::OracleOpts { two_pass: true, boundary: false },
            "b" => select::OracleOpts { two_pass: false, boundary: true },
            "2b" => select::OracleOpts { two_pass: true, boundary: true },
            _ => return Err(format!("unknown mode '{s}' (oracle, oracle2, oracleb, oracle2b)")),
        };
        return Ok(Strategy::Oracle(opts));
    }
    if let Some(p) = s.strip_prefix("rule=") {
        return Ok(Strategy::Rule(Rule::load(p)?));
    }
    if let Some(p) = s.strip_prefix("model=") {
        return Ok(Strategy::Model(Mlp::load(p)?));
    }
    Err(format!("unknown mode '{s}'"))
}

/// Images in one or more directories (comma separated), each sorted by name, in the given
/// directory order. `limit` caps the total.
fn list_images(dir: &str, limit: usize) -> Result<Vec<std::path::PathBuf>, String> {
    let mut v = Vec::new();
    for d in dir.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let mut part: Vec<_> = std::fs::read_dir(d)
            .map_err(|e| format!("{d}: {e}"))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.extension()
                    .and_then(|x| x.to_str())
                    .map(|x| matches!(x.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg" | "bmp"))
                    .unwrap_or(false)
            })
            .collect();
        part.sort();
        v.extend(part);
    }
    v.truncate(limit);
    if v.is_empty() {
        return Err(format!("no images in {dir}"));
    }
    Ok(v)
}

/// JPEG XL round trip with the official libjxl tools (cjxl -q q, effort 7).
/// Tools folder from AIQ_JXL_BIN. Always encodes `ref_png` so JPEG inputs are compressed lossily
/// from identical RGB pixels rather than losslessly transcoded.
/// Returns (file bytes, decoded image, encode seconds, decode seconds).
fn jxl_roundtrip(ref_png: &std::path::Path, tag: u64, q: u8, threads: usize) -> Result<(usize, image::RgbImage, f64, f64), String> {
    use std::process::Stdio;
    let bin = server::jxl_bin().ok_or("JPEG XL tools (cjxl/djxl) not found; set AIQ_JXL_BIN or install libjxl")?;
    let stem = std::env::temp_dir().join(format!("aiqjxl_{}_{:x}_{q}", std::process::id(), tag));
    let (jxl, png) = (stem.with_extension("jxl"), stem.with_extension("png"));
    let th = threads.to_string();
    let t = Instant::now();
    let st = server::quiet(bin.join("cjxl"))
        .arg(ref_png).arg(&jxl).args(["-q", &q.to_string(), "-e", "7", "--num_threads", &th])
        .stdout(Stdio::null()).stderr(Stdio::null()).status().map_err(|e| format!("cjxl: {e}"))?;
    let enc_secs = t.elapsed().as_secs_f64();
    if !st.success() {
        return Err(format!("cjxl failed on {}", ref_png.display()));
    }
    let td = Instant::now();
    let st = server::quiet(bin.join("djxl"))
        .arg(&jxl).arg(&png).args(["--num_threads", &th])
        .stdout(Stdio::null()).stderr(Stdio::null()).status().map_err(|e| format!("djxl: {e}"))?;
    let dec_secs = td.elapsed().as_secs_f64();
    if !st.success() {
        let _ = std::fs::remove_file(&jxl);
        return Err(format!("djxl failed on {}", ref_png.display()));
    }
    let n = std::fs::metadata(&jxl).map_err(|e| e.to_string())?.len() as usize;
    let dec = load_rgb(&png)?;
    let _ = std::fs::remove_file(&jxl);
    let _ = std::fs::remove_file(&png);
    Ok((n, dec, enc_secs, dec_secs))
}

/// Computes SSIMULACRA2 (higher = better, up to 100) using `ssimulacra2` from AIQ_JXL_BIN.
fn ssimulacra2_score(ref_png: &std::path::Path, dist: &image::RgbImage, tag: u64, si: usize, q: u8) -> Result<f64, String> {
    let bin = std::env::var("AIQ_JXL_BIN").map_err(|_| "set AIQ_JXL_BIN for --ssimulacra2")?;
    let tmp = std::env::temp_dir().join(format!("aiqs2_{}_{:x}_{si}_{q}.png", std::process::id(), tag));
    dist.save(&tmp).map_err(|e| e.to_string())?;
    let out = server::quiet(format!("{bin}/ssimulacra2"))
        .arg(ref_png).arg(&tmp).output().map_err(|e| format!("ssimulacra2: {e}"))?;
    let _ = std::fs::remove_file(&tmp);
    if !out.status.success() {
        return Err(format!("ssimulacra2 failed on {}", ref_png.display()));
    }
    let s = String::from_utf8_lossy(&out.stdout);
    s.trim().lines().last().unwrap_or("").trim().parse::<f64>()
        .map_err(|_| format!("bad ssimulacra2 output: {}", s.trim()))
}

/// Standard JPEG at libjpeg quality q (Annex K tables), 4:2:0, optimised Huffman tables.
fn jpeg_encode(img: &image::RgbImage, q: u8) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    let mut e = jpeg_encoder::Encoder::new(&mut buf, q.clamp(1, 100));
    // F_2_2 = classic 4:2:0 (luma 2x2, chroma 1x1). The R_4_2_0 variant wrote files that
    // the `image` decoder misread (green stripes).
    e.set_sampling_factor(jpeg_encoder::SamplingFactor::F_2_2);
    e.set_optimized_huffman_tables(true);
    e.encode(img.as_raw(), img.width() as u16, img.height() as u16, jpeg_encoder::ColorType::Rgb)
        .map_err(|e| e.to_string())?;
    Ok(buf)
}

/// Decodes a JPEG with the `jpeg-decoder` crate (the `image` crate's decoder misread files
/// from jpeg-encoder; Windows' own decoder confirmed the files are fine).
fn jpeg_decode(bytes: &[u8]) -> Result<image::RgbImage, String> {
    let mut d = jpeg_decoder::Decoder::new(bytes);
    let px = d.decode().map_err(|e| e.to_string())?;
    let info = d.info().ok_or("no JPEG info")?;
    if info.pixel_format != jpeg_decoder::PixelFormat::RGB24 {
        return Err(format!("unexpected JPEG pixel format {:?}", info.pixel_format));
    }
    image::RgbImage::from_raw(info.width as u32, info.height as u32, px).ok_or_else(|| "bad JPEG buffer".into())
}

/// Decodes a PNG / JPEG upright and converts embedded ICC colour profiles (Display P3,
/// Adobe RGB, etc.) to sRGB so phone and camera photos keep their colours instead of looking
/// washed out.
pub fn decode_upright(bytes: &[u8]) -> Result<image::RgbImage, String> {
    use image::ImageDecoder;
    let reader = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format().map_err(|e| e.to_string())?;
    let mut dec = reader.into_decoder().map_err(|e| e.to_string())?;
    let orientation = dec.orientation().unwrap_or(image::metadata::Orientation::NoTransforms);
    let icc = dec.icc_profile().ok().flatten();
    let mut img = image::DynamicImage::from_decoder(dec).map_err(|e| e.to_string())?;
    img.apply_orientation(orientation);
    let mut rgb = img.to_rgb8();
    if let Some(icc) = icc {
        if let Some(src) = qcms::Profile::new_from_slice(&icc, false) {
            let dst = qcms::Profile::new_sRGB();
            if let Some(xform) = qcms::Transform::new(&src, &dst, qcms::DataType::RGB8, qcms::Intent::Perceptual) {
                xform.apply(rgb.as_mut());
            }
        }
    }
    Ok(rgb)
}

fn load_rgb(p: &std::path::Path) -> Result<image::RgbImage, String> {
    let bytes = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
    decode_upright(&bytes).map_err(|e| format!("{}: {e}", p.display()))
}

// ---------------------------------------------------------------- commands
fn cmd_encode(inp: &str, out: &str, o: &Opts) -> Result<(), String> {
    let img = load_rgb(inp.as_ref())?;
    let met = metric(o)?;
    let (strat, set) = parse_strategy_set(o.get("mode").map(String::as_str).unwrap_or("oracle"), &table_set(o)?)?;
    let prm = EncodeParams {
        q: get(o, "q", 50u8)?,
        k_lambda: kval(o, met)?,
        metric: met,
        set: &set,
        strategy: &strat,
        sample_rate: 0.0,
        seed: 1,
        deblock: o.contains_key("deblock"),
        big: o.contains_key("big"),
        big32: o.contains_key("big32"),
        dcmed: o.contains_key("dcmed"),
        epf: o.contains_key("epf"),
        grad: o.contains_key("grad"),
        dcfine: o.contains_key("dcfine"),
        full_chroma: o.contains_key("444"),
        xyb: o.contains_key("xyb"),
        cfl: o.contains_key("cfl"),
        strip: get(o, "strip", 0usize)?,
    };
    let t = Instant::now();
    let enc = encode_image(&img, &prm);
    let dt = t.elapsed().as_secs_f64();
    std::fs::write(out, &enc.bytes).map_err(|e| e.to_string())?;
    let rgb_psnr = color::psnr(color::rgb_mse(&img, &enc.to_rgb()));
    let ssim = color::ssim(&color::rgb_to_ycc(&img).y, &enc.planes[0]);
    let tot: u64 = enc.mode_hist[0].iter().sum();
    println!(
        "{} -> {}: {} bytes, {:.3} bpp, PSNR-YUV {:.2} dB, PSNR-RGB {:.2} dB, SSIM {:.4}, {:.1} ms",
        inp,
        out,
        enc.bytes.len(),
        enc.bpp(),
        enc.psnr_yuv(),
        rgb_psnr,
        ssim,
        dt * 1000.0
    );
    println!(
        "luma modes: {:?} (%)",
        enc.mode_hist[0].iter().map(|&c| (100 * c / tot.max(1)) as u32).collect::<Vec<_>>()
    );
    let nb = enc.luma_units.len().max(1) as f64;
    let share = |u: u8| 100.0 * enc.luma_units.iter().filter(|&&x| x == u).count() as f64 / nb;
    println!("luma block sizes: 8x8 {:.1}%  16x16 {:.1}%  32x32 {:.1}%", share(0), share(1), share(2));
    let tb = enc.bytes.len() as f64 * 8.0;
    println!(
        "side info: strength choices {:.0} bits ({:.2}% of the file), block-size flags {:.0} bits ({:.2}%)",
        enc.signal_bits[0],
        100.0 * enc.signal_bits[0] / tb,
        enc.signal_bits[1],
        100.0 * enc.signal_bits[1] / tb
    );
    // --sizemap FILE: the photo in grey with the block size as colour (8x8 grey, 16x16 blue, 32x32 green)
    if let Some(path) = o.get("sizemap") {
        let bw = (img.width() as usize + 7) / 8;
        let mut m = image::RgbImage::new(img.width(), img.height());
        for (x, y, px) in m.enumerate_pixels_mut() {
            let p = img.get_pixel(x, y);
            let g = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
            let c: [f32; 3] = match enc.luma_units[(y as usize / 8) * bw + x as usize / 8] {
                0 => [g, g, g],
                1 => [40.0, 110.0, 230.0],
                _ => [40.0, 200.0, 90.0],
            };
            let mix = |cc: f32| (0.45 * g + 0.55 * cc).clamp(0.0, 255.0) as u8;
            *px = image::Rgb([mix(c[0]), mix(c[1]), mix(c[2])]);
        }
        m.save(path).map_err(|e| e.to_string())?;
        println!("block size map -> {path}");
    }
    Ok(())
}

fn cmd_decode(inp: &str, out: &str) -> Result<(), String> {
    let bytes = std::fs::read(inp).map_err(|e| e.to_string())?;
    let t = Instant::now();
    let img = decode_image(&bytes)?;
    let dt = t.elapsed().as_secs_f64();
    img.save(out).map_err(|e| e.to_string())?;
    println!("{inp} -> {out}: {}x{}, {:.1} ms", img.width(), img.height(), dt * 1000.0);
    Ok(())
}

struct Point {
    bits: f64,
    pixels: f64,
    psnr_yuv: f64,
    psnr_rgb: f64,
    /// luma SSIM on a dB scale: -10 log10(1 - SSIM)
    ssim_db: f64,
    ssim: f64,
    /// SSIMULACRA2 score (NaN when --ssimulacra2 is off)
    s2: f64,
    secs: f64,
    dec_secs: f64,
    hist: [u64; quant::MAX_MODES],
}

fn cmd_bench(dir: &str, o: &Opts) -> Result<(), String> {
    use std::hash::{Hash, Hasher};
    let qs = qlist(o)?;
    let met = metric(o)?;
    let k: f32 = kval(o, met)?;
    let limit: usize = get(o, "limit", usize::MAX)?;
    let strip: usize = get(o, "strip", 0)?;
    let verify = o.contains_key("verify");
    let use_s2 = o.contains_key("ssimulacra2");
    let names: Vec<String> = o
        .get("modes")
        .map(String::as_str)
        .unwrap_or("fixed1,oracle")
        .split(',')
        .map(String::from)
        .collect();
    let default_set = table_set(o)?;
    // "jpeg" = a real baseline JPEG file (libjpeg quality scale, 4:2:0, optimised Huffman)
    // "jxl"  = JPEG XL via the official libjxl cjxl/djxl tools
    let is_jpeg: Vec<bool> = names.iter().map(|s| s == "jpeg" || s == "jxl").collect();
    let is_jxl: Vec<bool> = names.iter().map(|s| s == "jxl").collect();
    // suffixes per method: "~db" = deblocking filter, "~16" = 16x16 big blocks
    // (e.g. model=m.txt~16~db); --deblock / --big turn them on for every method
    let has = |s: &str, tag: &str| s.split('~').skip(1).any(|t| t == tag);
    let dbs: Vec<bool> = names.iter().map(|s| has(s, "db") || o.contains_key("deblock")).collect();
    let bigs: Vec<bool> = names.iter().map(|s| has(s, "16") || o.contains_key("big")).collect();
    // "~32" = 32x32 blocks (implies 16x16), "~med" = MED DC prediction
    let big32s: Vec<bool> = names.iter().map(|s| has(s, "32") || o.contains_key("big32")).collect();
    let meds: Vec<bool> = names.iter().map(|s| has(s, "med") || o.contains_key("dcmed")).collect();
    // "~epf" = edge-preserving filter in the decoder
    let epfs: Vec<bool> = names.iter().map(|s| has(s, "epf") || o.contains_key("epf")).collect();
    // "~gr" = gradient restoration in the decoder (AIQ5/AIQ6)
    let grads: Vec<bool> = names.iter().map(|s| has(s, "gr") || o.contains_key("grad")).collect();
    // "~dcf" = finer DC steps for big blocks (AIQ5/AIQ6)
    let dcfs: Vec<bool> = names.iter().map(|s| has(s, "dcf") || o.contains_key("dcfine")).collect();
    // "~444" = full chroma 4:4:4 (AIQ6)
    let full_chromas: Vec<bool> = names.iter().map(|s| has(s, "444") || o.contains_key("444")).collect();
    let strats: Vec<(Strategy, quant::TableSet)> = names
        .iter()
        .map(|s| s.split('~').next().unwrap_or(s))
        .map(|s| if s == "jpeg" || s == "jxl" { Ok((Strategy::Fixed(0), default_set.clone())) } else { parse_strategy_set(s, &default_set) })
        .collect::<Result<_, _>>()?;
    let files = list_images(dir, limit)?;
    let need_ref_png = use_s2 || is_jxl.iter().any(|&x| x);
    println!("bench: {} images, q = {:?}, k = {k}, metric = {met:?}, strip = {strip}, ssimulacra2 = {use_s2}, modes = {:?}", files.len(), qs, names);

    // results[image][strategy][q]
    let results: Vec<Result<Vec<Vec<Point>>, String>> = files
        .par_iter()
        .map(|f| {
            let img = load_rgb(f)?;
            let orig = color::rgb_to_ycc(&img);
            let orig_y = &orig.y;
            let mut h = std::collections::hash_map::DefaultHasher::new();
            f.hash(&mut h);
            let tag = h.finish();
            // Ensure an RGB PNG reference exists for cjxl and ssimulacra2
            let is_png = f.extension().and_then(|x| x.to_str()).map(|x| x.eq_ignore_ascii_case("png")).unwrap_or(false);
            let tmp_ref = if need_ref_png && !is_png {
                let p = std::env::temp_dir().join(format!("aiqref_{}_{:x}.png", std::process::id(), tag));
                img.save(&p).map_err(|e| e.to_string())?;
                Some(p)
            } else {
                None
            };
            let ref_png = tmp_ref.as_deref().unwrap_or(f.as_path());
            let mut per_s = Vec::new();
            for (si, (st, set)) in strats.iter().enumerate() {
                let mut per_q = Vec::new();
                if is_jpeg[si] {
                    for &q in &qs {
                        let (nbytes, dec, secs, dec_secs) = if is_jxl[si] {
                            jxl_roundtrip(ref_png, tag, q, 1)?
                        } else {
                            let t = Instant::now();
                            let bytes = jpeg_encode(&img, q)?;
                            let secs = t.elapsed().as_secs_f64();
                            let td = Instant::now();
                            let dec = jpeg_decode(&bytes)?;
                            let dec_secs = td.elapsed().as_secs_f64();
                            (bytes.len(), dec, secs, dec_secs)
                        };
                        if dec.dimensions() != img.dimensions() {
                            if let Some(p) = &tmp_ref { let _ = std::fs::remove_file(p); }
                            return Err(format!("{}: decoded size differs", f.display()));
                        }
                        let dy = color::rgb_to_ycc(&dec);
                        let ssim = color::ssim(orig_y, &dy.y);
                        let s2 = if use_s2 { ssimulacra2_score(ref_png, &dec, tag, si, q)? } else { f64::NAN };
                        let (my, mb, mr) = (
                            color::plane_mse(orig_y, &dy.y),
                            color::plane_mse(&orig.cb, &dy.cb),
                            color::plane_mse(&orig.cr, &dy.cr),
                        );
                        per_q.push(Point {
                            bits: nbytes as f64 * 8.0,
                            pixels: (img.width() * img.height()) as f64,
                            psnr_yuv: color::psnr((6.0 * my + mb + mr) / 8.0),
                            psnr_rgb: color::psnr(color::rgb_mse(&img, &dec)),
                            ssim_db: color::ssim_db(ssim),
                            ssim,
                            s2,
                            secs,
                            dec_secs,
                            hist: [0; quant::MAX_MODES],
                        });
                    }
                    per_s.push(per_q);
                    continue;
                }
                for &q in &qs {
                    let prm = EncodeParams {
                        q,
                        k_lambda: k,
                        metric: met,
                        set,
                        strategy: st,
                        sample_rate: 0.0,
                        seed: 1,
                        deblock: dbs[si],
                        big: bigs[si],
                        big32: big32s[si],
                        dcmed: meds[si],
                        epf: epfs[si],
                        grad: grads[si],
                        dcfine: dcfs[si],
                        full_chroma: full_chromas[si],
                        xyb: has(&names[si], "xyb") || o.contains_key("xyb"),
                        cfl: has(&names[si], "cfl") || o.contains_key("cfl"),
                        strip,
                    };
                    let t = Instant::now();
                    let enc = encode_image(&img, &prm);
                    let secs = t.elapsed().as_secs_f64();
                    let rec = enc.to_rgb();
                    let td = Instant::now();
                    let dec = decode_image(&enc.bytes)?;
                    let dec_secs = td.elapsed().as_secs_f64();
                    if verify && dec.as_raw() != rec.as_raw() {
                        if let Some(p) = &tmp_ref { let _ = std::fs::remove_file(p); }
                        return Err(format!("decode mismatch: {} q{q} {}", f.display(), st.name()));
                    }
                    // XYB prototype: its first plane is not YCbCr luma, measure on the RGB result
                    let ssim = if enc.xyb { color::ssim(orig_y, &color::rgb_to_y(&rec)) } else { color::ssim(orig_y, &enc.planes[0]) };
                    let s2 = if use_s2 { ssimulacra2_score(ref_png, &rec, tag, si, q)? } else { f64::NAN };
                    per_q.push(Point {
                        bits: enc.bytes.len() as f64 * 8.0,
                        pixels: (enc.w * enc.h) as f64,
                        psnr_yuv: enc.psnr_yuv(),
                        psnr_rgb: color::psnr(color::rgb_mse(&img, &rec)),
                        ssim_db: color::ssim_db(ssim),
                        ssim,
                        s2,
                        secs,
                        dec_secs,
                        hist: enc.mode_hist[0],
                    });
                }
                per_s.push(per_q);
            }
            if let Some(p) = &tmp_ref { let _ = std::fs::remove_file(p); }
            Ok(per_s)
        })
        .collect();
    let results: Vec<Vec<Vec<Point>>> = results.into_iter().collect::<Result<_, _>>()?;
    if verify {
        println!("verify: every file decoded bit-exactly to the encoder's reconstruction");
    }
    let n = results.len() as f64;

    // short labels: "model=C:\...\m.txt" -> "model:m.txt"; "oracle@set" -> "oracle@S2" + legend
    let label = |i: usize, s: &str| -> String {
        let (s, tag) = match s.split_once('@') {
            Some((a, _)) => (a, format!("@S{i}")),
            None => (s, String::new()),
        };
        let base = match s.split_once('=') {
            Some((a, p)) => {
                format!("{a}:{}", std::path::Path::new(p).file_name().and_then(|f| f.to_str()).unwrap_or(p))
            }
            None => s.to_string(),
        };
        format!("{base}{tag}")
    };
    for (i, (s, (_, set))) in names.iter().zip(&strats).enumerate() {
        if s.contains('@') || i == 0 {
            println!("  S{i}: {}", set.describe());
        }
    }
    let raw_names = names.clone();
    let names: Vec<String> = names.iter().enumerate().map(|(i, s)| label(i, s)).collect();
    println!(
        "\n{:<28} {:>4} {:>8} {:>9} {:>9} {:>8} {:>7} {:>8} {:>8}  luma modes %",
        "mode", "q", "bpp", "PSNR-YUV", "PSNR-RGB", "SSIM", "SSIM2", "enc/MP", "dec/MP"
    );
    let show_table = qs.len() <= 8 || o.contains_key("table");
    for (si, name) in names.iter().enumerate().filter(|_| show_table) {
        let nm = strats[si].1.n();
        for (qi, q) in qs.iter().enumerate() {
            let (mut bpp, mut py, mut pr, mut ps, mut ps2, mut ms, mut dms) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            let mut hist = [0u64; quant::MAX_MODES];
            for r in &results {
                let p = &r[si][qi];
                bpp += p.bits / p.pixels / n;
                py += p.psnr_yuv / n;
                pr += p.psnr_rgb / n;
                ps += p.ssim / n;
                if use_s2 { ps2 += p.s2 / n; }
                ms += p.secs * 1000.0 / (p.pixels / 1e6) / n;
                dms += p.dec_secs * 1000.0 / (p.pixels / 1e6) / n;
                for m in 0..quant::MAX_MODES {
                    hist[m] += p.hist[m];
                }
            }
            let tot: u64 = hist.iter().sum::<u64>().max(1);
            let hp: Vec<String> = hist[..nm].iter().map(|&c| format!("{:>3}", 100 * c / tot)).collect();
            let s2s = if use_s2 { format!("{ps2:>7.2}") } else { "      -".into() };
            println!(
                "{:<28} {:>4} {:>8.4} {:>9.3} {:>9.3} {:>8.4} {} {:>8.1} {:>8.1}  {}",
                name, q, bpp, py, pr, ps, s2s, ms, dms, hp.join(" ")
            );
        }
    }

    let jxl_idx = is_jxl.iter().position(|&x| x);
    let print_bd = |anchor_i: usize| -> String {
        println!("\nBD-rate vs {} (negative = smaller files at the same quality):", names[anchor_i]);
        let mut jb = String::new();
        for (si, name) in names.iter().enumerate() {
            if si == anchor_i { continue; }
            let (mut by, mut br, mut bs, mut bs2) = (0.0, 0.0, 0.0, 0.0);
            let (mut cnt, mut cnt_s2) = (0.0, 0.0);
            for r in &results {
                // 0 = PSNR-YUV, 1 = PSNR-RGB, 2 = SSIM-dB, 3 = SSIMULACRA2
                let curve = |s: usize, which: u8| -> Vec<(f64, f64)> {
                    r[s].iter()
                        .map(|p| {
                            let qv = match which {
                                0 => p.psnr_yuv,
                                1 => p.psnr_rgb,
                                2 => p.ssim_db,
                                _ => p.s2,
                            };
                            (p.bits / p.pixels, qv)
                        })
                        .collect()
                };
                if let (Some(a), Some(b), Some(c)) = (
                    metrics::bd_rate(&curve(anchor_i, 0), &curve(si, 0)),
                    metrics::bd_rate(&curve(anchor_i, 1), &curve(si, 1)),
                    metrics::bd_rate(&curve(anchor_i, 2), &curve(si, 2)),
                ) {
                    by += a;
                    br += b;
                    bs += c;
                    cnt += 1.0;
                }
                if use_s2 {
                    if let Some(d) = metrics::bd_rate(&curve(anchor_i, 3), &curve(si, 3)) {
                        bs2 += d;
                        cnt_s2 += 1.0;
                    }
                }
            }
            if cnt > 0.0 {
                let s2_str = if use_s2 && cnt_s2 > 0.0 {
                    format!("   SSIM2 {:+7.2}% ({} img)", bs2 / cnt_s2, cnt_s2)
                } else {
                    String::new()
                };
                println!(
                    "  {:<28} PSNR-YUV {:+7.2}%   PSNR-RGB {:+7.2}%   SSIM {:+7.2}%{}   ({} images)",
                    name, by / cnt, br / cnt, bs / cnt, s2_str, cnt
                );
                let s2_json = if use_s2 && cnt_s2 > 0.0 { format!("{:.3}", bs2 / cnt_s2) } else { "null".into() };
                jb.push_str(&format!(
                    "{{\"anchor\":\"{}\",\"method\":\"{}\",\"psnr_yuv\":{:.3},\"psnr\":{:.3},\"ssim\":{:.3},\"s2\":{s2_json},\"n\":{},\"n_s2\":{}}},",
                    names[anchor_i].replace('\\', "/"),
                    name.replace('\\', "/"),
                    by / cnt, br / cnt, bs / cnt, cnt as usize, cnt_s2 as usize
                ));
            } else {
                println!("  {name}: need >= 4 quality points");
            }
        }
        jb
    };
    let mut json_bd = print_bd(0);
    if let Some(ji) = jxl_idx {
        if ji != 0 {
            json_bd.push_str(&print_bd(ji));
        }
    }

    // --json FILE: averaged curves per method (for the results website)
    let mut json_bands = String::new();
    let mut json_bands_jxl = String::new();
    // --bands "10-40,45-75": quality intervals defined by the anchor (first mode) at those q.
    // Every method's size is read off its own curve at equal quality (no curve fitting).
    if let Some(bands) = o.get("bands") {
        let eval_bands = |anchor_i: usize, band_ref_i: usize, out_json: &mut String| -> Result<(), String> {
            println!("\nPer band vs {} (quality ranges defined by {}) at equal quality (negative = smaller files):", names[anchor_i], names[band_ref_i]);
            for band in bands.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                let (lo, hi) = band.split_once('-').ok_or(format!("bad band '{band}'"))?;
                let (lo, hi): (u8, u8) = (lo.parse().map_err(|_| "bad band")?, hi.parse().map_err(|_| "bad band")?);
                let (ilo, ihi) = match (qs.iter().position(|&q| q == lo), qs.iter().position(|&q| q == hi)) {
                    (Some(a), Some(b)) => (a, b),
                    _ => return Err(format!("band {band}: --q must contain {lo} and {hi}")),
                };
                println!("  band q{lo}-q{hi} of {}:", names[band_ref_i]);
                for (si, name) in names.iter().enumerate() {
                    if si == anchor_i { continue; }
                    let (mut ss, mut ps, mut s2s, mut cs, mut cp, mut c2) = (0.0, 0.0, 0.0, 0usize, 0usize, 0usize);
                    for r in &results {
                        let curve = |s: usize, which: u8| -> Vec<(f64, f64)> {
                            r[s].iter().map(|p| (p.bits / p.pixels, match which { 0 => p.ssim_db, 1 => p.psnr_rgb, _ => p.s2 })).collect()
                        };
                        let (ref_s, ref_p) = (curve(band_ref_i, 0), curve(band_ref_i, 1));
                        let (anc_s, anc_p) = (curve(anchor_i, 0), curve(anchor_i, 1));
                        if let Some(d) = metrics::band_delta(&anc_s, &curve(si, 0), ref_s[ilo].1, ref_s[ihi].1) {
                            ss += d;
                            cs += 1;
                        }
                        if let Some(d) = metrics::band_delta(&anc_p, &curve(si, 1), ref_p[ilo].1, ref_p[ihi].1) {
                            ps += d;
                            cp += 1;
                        }
                        if use_s2 {
                            let ref_2 = curve(band_ref_i, 2);
                            let anc_2 = curve(anchor_i, 2);
                            if let Some(d) = metrics::band_delta(&anc_2, &curve(si, 2), ref_2[ilo].1, ref_2[ihi].1) {
                                s2s += d;
                                c2 += 1;
                            }
                        }
                    }
                    let f = |s: f64, c: usize| if c > 0 { format!("{:+7.2}% ({c} img)", s / c as f64) } else { "   n/a".into() };
                    let s2_out = if use_s2 { format!("   SSIM2 {}", f(s2s, c2)) } else { String::new() };
                    println!("    {:<28} SSIM {}   PSNR-RGB {}{}", name, f(ss, cs), f(ps, cp), s2_out);
                    let s2_val = if use_s2 && c2 > 0 { format!("{:.3}", s2s / c2 as f64) } else { "null".into() };
                    out_json.push_str(&format!(
                        "{{\"band\":\"{lo}-{hi}\",\"method\":\"{}\",\"ssim\":{:.3},\"psnr\":{:.3},\"s2\":{s2_val},\"n_ssim\":{cs},\"n_psnr\":{cp},\"n_s2\":{c2}}},",
                        name.replace('\\', "/"),
                        if cs > 0 { ss / cs as f64 } else { f64::NAN },
                        if cp > 0 { ps / cp as f64 } else { f64::NAN }
                    ));
                }
            }
            Ok(())
        };
        eval_bands(0, 0, &mut json_bands)?;
        if let Some(ji) = jxl_idx {
            if ji != 0 {
                eval_bands(ji, 0, &mut json_bands_jxl)?;
            }
        }
    }
    if let Some(path) = o.get("json") {
        let mut j = String::from("{\"images\":");
        j.push_str(&results.len().to_string());
        j.push_str(",\"methods\":[");
        for (si, name) in names.iter().enumerate() {
            j.push_str(&format!(
                "{{\"name\":\"{}\",\"spec\":\"{}\",\"points\":[",
                name.replace('\\', "/"),
                raw_names[si].replace('\\', "/")
            ));
            for (qi, q) in qs.iter().enumerate() {
                let (mut bpp, mut ssim, mut sdb, mut prgb, mut pyuv, mut ps2, mut ms, mut dms) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                for r in &results {
                    let p = &r[si][qi];
                    bpp += p.bits / p.pixels / n;
                    ssim += p.ssim / n;
                    sdb += p.ssim_db / n;
                    prgb += p.psnr_rgb / n;
                    pyuv += p.psnr_yuv / n;
                    if use_s2 { ps2 += p.s2 / n; }
                    ms += p.secs * 1000.0 / (p.pixels / 1e6) / n;
                    dms += p.dec_secs * 1000.0 / (p.pixels / 1e6) / n;
                }
                let s2_j = if use_s2 { format!(",\"s2\":{ps2:.3}") } else { String::new() };
                j.push_str(&format!(
                    "{{\"q\":{q},\"bpp\":{bpp:.5},\"ssim\":{ssim:.5},\"ssim_db\":{sdb:.4},\"psnr_rgb\":{prgb:.4},\"psnr_yuv\":{pyuv:.4}{s2_j},\"ms_per_mp\":{ms:.2},\"dec_ms_per_mp\":{dms:.2}}}{}",
                    if qi + 1 < qs.len() { "," } else { "" }
                ));
            }
            j.push_str(&format!("]}}{}", if si + 1 < names.len() { "," } else { "" }));
        }
        j.push_str("],\"bd\":[");
        j.push_str(json_bd.trim_end_matches(','));
        j.push_str("],\"bands\":[");
        j.push_str(json_bands.trim_end_matches(','));
        j.push_str("],\"bands_vs_jxl\":[");
        j.push_str(json_bands_jxl.trim_end_matches(','));
        j.push_str("]}\n");
        // NaN is not valid JSON
        std::fs::write(path, j.replace("NaN", "null")).map_err(|e| e.to_string())?;
        println!("json -> {path}");
    }
    Ok(())
}

/// Table set of the released model (aiq_v5: MS-SSIM-shaped tables, teacher AIQ_MIX 0.45 +
/// AIQ_LAM_POW 0.75; aiq_v4 used psnrhvs, the earlier aiq_v3 the same eight scales of flat).
const RELEASE_SET: &str =
    "msssim:0.5,msssim:0.7,msssim:0.9,msssim:1.2,msssim:1.6,msssim:2.1,msssim:2.8,msssim:3.7";
/// Table set of the earlier aiq_v3 model (kept as a fallback: `--model v3`).
const V3_SET: &str = "flat:0.5,flat:0.7,flat:0.9,flat:1.2,flat:1.6,flat:2.1,flat:2.8,flat:3.7";
/// Strip height of the app's AIQ4/AIQ6 files (luma pixel rows; see EncodeParams::strip).
const RELEASE_STRIP: usize = 256;

/// Local web app (see server.rs). Without --model it uses the built-in model (aiq_v5);
/// `--model v3` uses the earlier built-in aiq_v3 with its flat tables.
fn cmd_serve(o: &Opts) -> Result<(), String> {
    let model = o.get("model").cloned();
    let v3 = model.as_deref() == Some("v3");
    let set = parse_set(o.get("tables").map(String::as_str).unwrap_or(if v3 { V3_SET } else { RELEASE_SET }))?;
    server::run(server::Config {
        port: get(o, "port", 8099u16)?,
        model,
        set,
        k: get(o, "k", 0.08f32)?,
        // the app uses both new tools unless told not to
        deblock: !o.contains_key("no-deblock"),
        big: !o.contains_key("no-big"),
        big32: !o.contains_key("no-big32"),
        dcmed: o.contains_key("dcmed"),
        epf: !o.contains_key("no-epf"),
        grad: !o.contains_key("no-grad"),
        dcfine: !o.contains_key("no-dcfine"),
        full_chroma: o.contains_key("444"),
        xyb: o.contains_key("xyb"),
        cfl: !o.contains_key("no-cfl"),
        strip: get(o, "strip", RELEASE_STRIP)?,
        open_browser: !o.contains_key("no-browser"),
    })
}

/// Data for the app's one-shot quality prediction (scripts/fit_qpred.py): per photo the
/// luma SSIM and size of the app's AIQ files on a q grid and of JPEG on a quality grid.
/// CSV rows: file,w,h,codec,q,bytes,ssim
fn cmd_calib(dir: &str, out: &str, o: &Opts) -> Result<(), String> {
    use std::io::Write;
    let files = list_images(dir, get(o, "limit", usize::MAX)?)?;
    let cfg = app_config(false);
    let strat = Strategy::Model(Mlp::builtin());
    let aq: Vec<u8> = (1..=100u8).filter(|q| q % 3 == 1 || *q == 100).collect();
    let jq: Vec<u8> = (5..=100u8).filter(|q| q % 5 == 0).collect();
    let mut f = std::fs::File::create(out).map_err(|e| e.to_string())?;
    writeln!(f, "file,w,h,codec,q,bytes,ssim").map_err(|e| e.to_string())?;
    for p in &files {
        let img = load_rgb(p)?;
        let sref = color::SsimRef::new(&color::rgb_to_ycc(&img).y);
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("?");
        let t = Instant::now();
        let a: Vec<(u8, usize, f64)> = aq
            .par_iter()
            .map(|&q| {
                let e = encode_image(&img, &EncodeParams { q, k_lambda: cfg.k, metric: Metric::Ssim, set: &cfg.set, strategy: &strat, sample_rate: 0.0, seed: 1, deblock: cfg.deblock, big: cfg.big, big32: cfg.big32, dcmed: cfg.dcmed, epf: cfg.epf, grad: cfg.grad, dcfine: cfg.dcfine, full_chroma: cfg.full_chroma, xyb: cfg.xyb, cfl: cfg.cfl, strip: cfg.strip });
                (q, e.bytes.len(), if e.xyb { sref.ssim(&color::rgb_to_y(&e.to_rgb())) } else { sref.ssim(&e.planes[0]) })
            })
            .collect();
        let j: Vec<(u8, usize, f64)> = jq
            .par_iter()
            .map(|&q| {
                let b = jpeg_encode(&img, q).unwrap();
                let d = jpeg_decode(&b).unwrap();
                (q, b.len(), sref.ssim(&color::rgb_to_ycc(&d).y))
            })
            .collect();
        for (c, v) in [("aiq", &a), ("jpeg", &j)] {
            for (q, b, s) in v {
                writeln!(f, "{name},{},{},{c},{q},{b},{s:.6}", img.width(), img.height()).map_err(|e| e.to_string())?;
            }
        }
        eprintln!("{name}: {:.1}s", t.elapsed().as_secs_f64());
    }
    Ok(())
}

/// The app's compression, exact search vs one-shot (sample probe): time, quality, size.
fn cmd_qtest(dir: &str, o: &Opts) -> Result<(), String> {
    let files = list_images(dir, get(o, "limit", usize::MAX)?)?;
    let levels: Vec<u8> = o.get("levels").map(String::as_str).unwrap_or("50,70,85,95").split(',').map(|s| s.trim().parse().unwrap()).collect();
    let cfg = app_config(false);
    let strat = Strategy::Model(Mlp::builtin());
    let exact = !o.contains_key("no-exact");
    println!("file,level,q_exact,q_fast,q_probe,full_encodes,bytes_exact,bytes_fast,ms_exact,ms_fast");
    for p in &files {
        let img = load_rgb(p)?;
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("?");
        for &l in &levels {
            let t = Instant::now();
            let a = if exact { Some(server::match_jpeg(&img, l, &cfg, &strat, None, false)?) } else { None };
            let ta = t.elapsed().as_secs_f64() * 1000.0;
            let t = Instant::now();
            let b = server::match_jpeg(&img, l, &cfg, &strat, None, true)?;
            let tb = t.elapsed().as_secs_f64() * 1000.0;
            let (aq, ab) = a.map(|a| (a.q as i32, a.bytes.len() as i64)).unwrap_or((-1, -1));
            println!("{name},{l},{aq},{},{},{},{ab},{},{ta:.0},{tb:.0}", b.q, b.q_probe.map(|q| q as i32).unwrap_or(-1), b.full_encodes, b.bytes.len());
        }
    }
    Ok(())
}

/// Side-by-side material for the website: per image a JPEG at --ref-q (default 85),
/// our mode (a) at the same SSIM (smaller file) and (b) at the same file size, an 8-colour
/// block decision map PNG, and optionally (--jxl) JPEG XL at the same SSIM & same file size.
fn cmd_sitepics(list: &str, outdir: &str, o: &Opts) -> Result<(), String> {
    use std::hash::{Hash, Hasher};
    let met = metric(o)?;
    let k = kval(o, met)?;
    let ref_q: u8 = get(o, "ref-q", 85u8)?;
    let strip: usize = get(o, "strip", 0)?;
    let use_jxl = o.contains_key("jxl");
    let use_s2 = o.contains_key("ssimulacra2");
    let (strat, set) = parse_strategy_set(o.get("mode").map(String::as_str).unwrap_or("oracle"), &table_set(o)?)?;
    std::fs::create_dir_all(outdir).map_err(|e| e.to_string())?;
    let mut js = String::from("window.PICS = [\n");
    for path in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let img = load_rgb(path.as_ref())?;
        let stem = std::path::Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or("img").replace(' ', "_");
        let orig_y = color::rgb_to_ycc(&img).y;
        let orig_path = std::path::PathBuf::from(format!("{outdir}/{stem}_orig.png"));
        let jb = jpeg_encode(&img, ref_q)?;
        let jdec = jpeg_decode(&jb)?;
        let jssim = color::ssim(&orig_y, &color::rgb_to_ycc(&jdec).y);
        let jpsnr = color::psnr(color::rgb_mse(&img, &jdec));
        img.save(&orig_path).map_err(|e| e.to_string())?;
        jdec.save(format!("{outdir}/{stem}_jpeg.png")).map_err(|e| e.to_string())?;
        let mut h = std::collections::hash_map::DefaultHasher::new();
        stem.hash(&mut h);
        let tag = h.finish();
        let js2 = if use_s2 { Some(ssimulacra2_score(&orig_path, &jdec, tag, 0, ref_q)?) } else { None };
        let fmt_s2 = |v: Option<f64>| v.map(|x| format!(",s2:{x:.2}")).unwrap_or_default();
        let encs: Vec<(u8, codec::Encoded, f64)> = (1..=100u8)
            .into_par_iter()
            .map(|q| {
                let e = encode_image(&img, &EncodeParams { q, k_lambda: k, metric: met, set: &set, strategy: &strat, sample_rate: 0.0, seed: 1, deblock: o.contains_key("deblock"), big: o.contains_key("big"), big32: o.contains_key("big32"), dcmed: o.contains_key("dcmed"), epf: o.contains_key("epf"), grad: o.contains_key("grad"), dcfine: o.contains_key("dcfine"), full_chroma: o.contains_key("444"), xyb: o.contains_key("xyb"), cfl: o.contains_key("cfl"), strip });
                let s = color::ssim(&orig_y, &e.planes[0]);
                (q, e, s)
            })
            .collect();
        // (a) smallest file whose SSIM is at least the JPEG's
        let same_q = encs
            .iter()
            .filter(|(_, _, s)| *s >= jssim)
            .min_by_key(|(_, e, _)| e.bytes.len())
            .or_else(|| encs.iter().max_by(|a, b| a.2.partial_cmp(&b.2).unwrap()))
            .unwrap();
        // (b) closest file size to the JPEG
        let same_size = encs.iter().min_by_key(|(_, e, _)| (e.bytes.len() as i64 - jb.len() as i64).abs()).unwrap();
        // 8-colour per-block quantization decision map (pure colours for CSS opacity overlay)
        let map_file = format!("{stem}_ai_map.png");
        let (w, hh) = (img.width(), img.height());
        let bw = (w as usize + 7) / 8;
        let mut map = image::RgbImage::new(w, hh);
        for y in 0..hh {
            for x in 0..w {
                let m = same_q.1.luma_modes[(y as usize / 8) * bw + x as usize / 8] as usize;
                let c = server::RAMP[m.min(server::RAMP.len() - 1)];
                map.put_pixel(x, y, image::Rgb(c));
            }
        }
        map.save(format!("{outdir}/{map_file}")).map_err(|e| e.to_string())?;
        let mut entry = format!(
            "  {{img:\"{stem}\",w:{w},h:{hh},orig:\"{stem}_orig.png\",map:\"{map_file}\",jpeg:{{file:\"{stem}_jpeg.png\",q:{ref_q},bytes:{},ssim:{jssim:.4},psnr:{jpsnr:.2}{}}}",
            jb.len(),
            fmt_s2(js2)
        );
        for (ti, (tag_name, (aq, e, s))) in [("same_quality", same_q), ("same_size", same_size)].iter().enumerate() {
            let file = format!("{stem}_ai_{tag_name}.png");
            let rgb = e.to_rgb();
            rgb.save(format!("{outdir}/{file}")).map_err(|e| e.to_string())?;
            let p = color::psnr(color::rgb_mse(&img, &rgb));
            let s2 = if use_s2 { Some(ssimulacra2_score(&orig_path, &rgb, tag, ti + 1, *aq)?) } else { None };
            entry.push_str(&format!(",{tag_name}:{{file:\"{file}\",q:{aq},bytes:{},ssim:{s:.4},psnr:{p:.2}{}}}", e.bytes.len(), fmt_s2(s2)));
            println!("  {stem:<24} {tag_name:<13} AI {:>8} B SSIM {s:.4} PSNR {p:.2} | JPEG q{ref_q} {:>8} B SSIM {jssim:.4} PSNR {jpsnr:.2}", e.bytes.len(), jb.len());
        }
        if use_jxl {
            let jqs: Vec<u8> = (10..=99u8).filter(|q| *q >= 75 || q % 2 == 0).collect();
            let jxls: Vec<(u8, usize, image::RgbImage, f64)> = jqs
                .into_par_iter()
                .map(|jq| {
                    let (nb, dec, _, _) = jxl_roundtrip(&orig_path, tag, jq, 1)?;
                    let s = color::ssim(&orig_y, &color::rgb_to_ycc(&dec).y);
                    Ok((jq, nb, dec, s))
                })
                .collect::<Result<Vec<_>, String>>()?;
            let jxl_sq = jxls
                .iter()
                .filter(|(_, _, _, s)| *s >= jssim)
                .min_by_key(|(_, nb, _, _)| *nb)
                .or_else(|| jxls.iter().max_by(|a, b| a.3.partial_cmp(&b.3).unwrap()))
                .unwrap();
            let jxl_ss = jxls.iter().min_by_key(|(_, nb, _, _)| (*nb as i64 - jb.len() as i64).abs()).unwrap();
            for (ti, (tag_name, (jq, nb, rgb, s))) in [("jxl_same_quality", jxl_sq), ("jxl_same_size", jxl_ss)].iter().enumerate() {
                let file = format!("{stem}_{tag_name}.png");
                rgb.save(format!("{outdir}/{file}")).map_err(|e| e.to_string())?;
                let p = color::psnr(color::rgb_mse(&img, rgb));
                let s2 = if use_s2 { Some(ssimulacra2_score(&orig_path, rgb, tag, ti + 10, *jq)?) } else { None };
                entry.push_str(&format!(",{tag_name}:{{file:\"{file}\",q:{jq},bytes:{nb},ssim:{s:.4},psnr:{p:.2}{}}}", fmt_s2(s2)));
                println!("  {stem:<24} {tag_name:<16} JXL {:>7} B SSIM {s:.4} PSNR {p:.2}", nb);
            }
        }
        entry.push_str("},\n");
        js.push_str(&entry);
    }
    js.push_str("];\n");
    std::fs::write(format!("{outdir}/pics.js"), js).map_err(|e| e.to_string())?;
    println!("site pictures -> {outdir} (pics.js)");
    Ok(())
}

/// Visual check: per-block choice vs one fixed table at (almost) the same file size.
/// Writes original/fixed/adaptive PNGs, a colour map of the chosen tables, a side-by-side
/// image, and 3x zooms of the region that improved most and the one that got worst.
fn cmd_demo(inp: &str, outdir: &str, o: &Opts) -> Result<(), String> {
    use image::{Rgb, RgbImage};
    let img = load_rgb(inp.as_ref())?;
    let met = metric(o)?;
    let (strat, set) = parse_strategy_set(o.get("mode").map(String::as_str).unwrap_or("oracle"), &table_set(o)?)?;
    let k: f32 = kval(o, met)?;
    let q: u8 = get(o, "q", 40u8)?;
    std::fs::create_dir_all(outdir).map_err(|e| e.to_string())?;
    let orig_y = color::rgb_to_ycc(&img).y;

    let ad = encode_image(
        &img,
        &EncodeParams { q, k_lambda: k, metric: met, set: &set, strategy: &strat, sample_rate: 0.0, seed: 1, deblock: o.contains_key("deblock"), big: o.contains_key("big"), big32: o.contains_key("big32"), dcmed: o.contains_key("dcmed"), epf: o.contains_key("epf"), grad: o.contains_key("grad"), dcfine: o.contains_key("dcfine"), full_chroma: o.contains_key("444"), xyb: o.contains_key("xyb"), cfl: o.contains_key("cfl"), strip: 0 },
    );
    // baseline: one fixed table (--baseline, default Annex K) at the quality whose file size
    // is closest to the adaptive file
    let base_set = parse_set(o.get("baseline").map(String::as_str).unwrap_or("annexk:1"))?;
    let fixed = Strategy::Fixed(0);
    let fx = (1..=100u8)
        .into_par_iter()
        .map(|fq| {
            encode_image(
                &img,
                &EncodeParams { q: fq, k_lambda: k, metric: met, set: &base_set, strategy: &fixed, sample_rate: 0.0, seed: 1, deblock: o.contains_key("deblock"), big: o.contains_key("big"), big32: o.contains_key("big32"), dcmed: o.contains_key("dcmed"), epf: o.contains_key("epf"), grad: o.contains_key("grad"), dcfine: o.contains_key("dcfine"), full_chroma: o.contains_key("444"), xyb: o.contains_key("xyb"), cfl: o.contains_key("cfl"), strip: 0 },
            )
        })
        .min_by_key(|e| (e.bytes.len() as i64 - ad.bytes.len() as i64).abs())
        .unwrap();

    let (ra, rf) = (ad.to_rgb(), fx.to_rgb());
    let report = |name: &str, e: &codec::Encoded, rgb: &RgbImage| {
        println!(
            "  {:<9} {:>7} bytes  {:.3} bpp  PSNR-RGB {:.2} dB  SSIM {:.4}",
            name,
            e.bytes.len(),
            e.bpp(),
            color::psnr(color::rgb_mse(&img, rgb)),
            color::ssim(&orig_y, &e.planes[0])
        );
    };
    println!("demo {inp} (q {q}, {}, metric {met:?}):", strat.name());
    report("fixed", &fx, &rf);
    report("adaptive", &ad, &ra);

    // colour map of the chosen tables over a grey copy of the image
    let (w, h) = (img.width(), img.height());
    let bw = (w as usize + 7) / 8;
    // fine (blue) -> coarse (purple); one colour per table, up to MAX_MODES = 8
    let pal = server::RAMP;
    let mut map = RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let m = ad.luma_modes[(y as usize / 8) * bw + x as usize / 8] as usize;
            let g = orig_y.d[y as usize * w as usize + x as usize];
            let c = pal[m];
            let mix = |cc: u8| (0.45 * g + 0.55 * cc as f32).clamp(0.0, 255.0) as u8;
            map.put_pixel(x, y, Rgb([mix(c[0]), mix(c[1]), mix(c[2])]));
        }
    }

    let mut side = RgbImage::new(w * 3, h);
    for (i, im) in [&rf, &ra, &map].iter().enumerate() {
        image::imageops::replace(&mut side, *im, (i as u32 * w) as i64, 0);
    }

    // windows where the per-block choice helped most / hurt most (luma squared error)
    let win = 96u32.min(w).min(h);
    let err = |e: &codec::Encoded, x0: u32, y0: u32| -> f64 {
        let mut s = 0.0;
        for y in y0..y0 + win {
            for x in x0..x0 + win {
                let a = orig_y.d[(y * w + x) as usize] as f64;
                let b = e.planes[0].d[y as usize * e.planes[0].w + x as usize].clamp(0.0, 255.0) as f64;
                s += (a - b) * (a - b);
            }
        }
        s
    };
    let (mut best, mut worst) = ((0u32, 0u32, f64::MIN), (0u32, 0u32, f64::MAX));
    for y0 in (0..=h - win).step_by(32) {
        for x0 in (0..=w - win).step_by(32) {
            let gain = err(&fx, x0, y0) - err(&ad, x0, y0);
            if gain > best.2 {
                best = (x0, y0, gain);
            }
            if gain < worst.2 {
                worst = (x0, y0, gain);
            }
        }
    }
    let zoom = |x0: u32, y0: u32| -> RgbImage {
        let z = 3;
        let mut out = RgbImage::new(win * z * 3 + 8, win * z);
        for (i, im) in [&img, &rf, &ra].iter().enumerate() {
            for y in 0..win * z {
                for x in 0..win * z {
                    let p = *im.get_pixel(x0 + x / z, y0 + y / z);
                    out.put_pixel(i as u32 * (win * z + 4) + x, y, p);
                }
            }
        }
        out
    };
    let p = |n: &str| format!("{outdir}/{n}");
    let save = |im: &RgbImage, n: &str| im.save(p(n)).map_err(|e| e.to_string());
    save(&img, "0_original.png")?;
    save(&rf, "1_fixed.png")?;
    save(&ra, "2_adaptive.png")?;
    save(&map, "3_mode_map.png")?;
    save(&side, "4_side_by_side.png")?;
    save(&zoom(best.0, best.1), "5_zoom_most_improved.png")?;
    save(&zoom(worst.0, worst.1), "6_zoom_most_worse.png")?;
    let tot = ad.luma_modes.len().max(1);
    let colours = ["blue", "cyan", "green", "lime", "yellow", "orange", "red", "purple"];
    let share: Vec<String> = (0..set.n())
        .map(|m| {
            let c = ad.luma_modes.iter().filter(|&&x| x as usize == m).count() as f64;
            format!("{} ({}) {:.0}%", set.describe().split(',').nth(m).unwrap_or("?"), colours[m], 100.0 * c / tot as f64)
        })
        .collect();
    println!("  luma table share: {}", share.join(" / "));
    println!("  zoom most improved at ({}, {}), most worse at ({}, {}); files in {outdir}", best.0, best.1, worst.0, worst.1);
    Ok(())
}

/// Blind A/B material: for each image, the chosen strategy (usually the AI) against a real
/// JPEG, fixed Annex K and fixed flat (both in our codec), each at the closest file size.
/// Writes PNGs plus pairs.js (window.PAIRS) for the HTML viewer.
fn cmd_abtest(list: &str, outdir: &str, o: &Opts) -> Result<(), String> {
    let met = metric(o)?;
    let k = kval(o, met)?;
    let q: u8 = get(o, "q", 30u8)?;
    let (strat, set) = parse_strategy_set(o.get("mode").map(String::as_str).unwrap_or("oracle"), &table_set(o)?)?;
    std::fs::create_dir_all(outdir).map_err(|e| e.to_string())?;
    let mut js = String::from("window.PAIRS = [\n");
    for path in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let img = load_rgb(path.as_ref())?;
        let stem = std::path::Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or("img").to_string();
        let orig_y = color::rgb_to_ycc(&img).y;
        let enc = |s: &Strategy, set: &quant::TableSet, q: u8| {
            encode_image(&img, &EncodeParams { q, k_lambda: k, metric: met, set, strategy: s, sample_rate: 0.0, seed: 1, deblock: o.contains_key("deblock"), big: o.contains_key("big"), big32: o.contains_key("big32"), dcmed: o.contains_key("dcmed"), epf: o.contains_key("epf"), grad: o.contains_key("grad"), dcfine: o.contains_key("dcfine"), full_chroma: o.contains_key("444"), xyb: o.contains_key("xyb"), cfl: o.contains_key("cfl"), strip: 0 })
        };
        let ai = enc(&strat, &set, q);
        let target = ai.bytes.len() as i64;
        // (label, bytes, decoded rgb, luma plane for SSIM)
        let mut versions: Vec<(String, usize, image::RgbImage, color::Plane)> = Vec::new();
        versions.push((format!("AI ({} mod)", set.n()), ai.bytes.len(), ai.to_rgb(), ai.planes[0].clone()));
        let jp = (1..=100u8)
            .into_par_iter()
            .map(|jq| jpeg_encode(&img, jq).map(|b| (jq, b)))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .min_by_key(|(_, b)| (b.len() as i64 - target).abs())
            .unwrap();
        let jdec = jpeg_decode(&jp.1)?;
        std::fs::write(format!("{outdir}/{stem}_jpeg_q{}.jpg", jp.0), &jp.1).map_err(|e| e.to_string())?;
        versions.push(("JPEG".into(), jp.1.len(), jdec.clone(), color::rgb_to_ycc(&jdec).y));
        for (label, tbl) in [("Sabit Annex K", "annexk:1"), ("Sabit flat", "flat:1")] {
            let bs = parse_set(tbl)?;
            let fx = (1..=100u8)
                .into_par_iter()
                .map(|fq| enc(&Strategy::Fixed(0), &bs, fq))
                .min_by_key(|e| (e.bytes.len() as i64 - target).abs())
                .unwrap();
            versions.push((label.into(), fx.bytes.len(), fx.to_rgb(), fx.planes[0].clone()));
        }
        img.save(format!("{outdir}/{stem}_orig.png")).map_err(|e| e.to_string())?;
        let mut entries = Vec::new();
        for (i, (label, bytes, rgb, y)) in versions.iter().enumerate() {
            let file = format!("{stem}_v{i}.png");
            rgb.save(format!("{outdir}/{file}")).map_err(|e| e.to_string())?;
            let ssim = color::ssim(&orig_y, y);
            let psnr = color::psnr(color::rgb_mse(&img, rgb));
            println!("  {stem:<8} {label:<14} {bytes:>7} bytes  SSIM {ssim:.4}  PSNR-RGB {psnr:.2} dB");
            entries.push(format!(
                "{{file:\"{file}\",label:\"{label}\",bytes:{bytes},ssim:{ssim:.4},psnr:{psnr:.2}}}"
            ));
        }
        // AI against each competitor
        for c in 1..entries.len() {
            js.push_str(&format!("  {{img:\"{stem}\",orig:\"{stem}_orig.png\",a:{},b:{}}},\n", entries[0], entries[c]));
        }
    }
    js.push_str("];\n");
    std::fs::write(format!("{outdir}/pairs.js"), js).map_err(|e| e.to_string())?;
    println!("abtest material -> {outdir} (pairs.js)");
    Ok(())
}

/// "Which one is the original?" material for high quality: per image a reference JPEG
/// (--ref-q, default 90) and our mode at --ratios of that JPEG's size (default
/// 1,0.8,0.7,0.6). Writes PNGs plus trials.js (window.TRIALS) for the HTML viewer.
fn cmd_origtest(list: &str, outdir: &str, o: &Opts) -> Result<(), String> {
    let met = metric(o)?;
    let k = kval(o, met)?;
    let ref_q: u8 = get(o, "ref-q", 90u8)?;
    let ratios: Vec<f64> = o
        .get("ratios")
        .map(String::as_str)
        .unwrap_or("1,0.8,0.7,0.6")
        .split(',')
        .map(|s| s.trim().parse::<f64>().map_err(|_| format!("bad ratio {s}")))
        .collect::<Result<_, _>>()?;
    let (strat, set) = parse_strategy_set(o.get("mode").map(String::as_str).unwrap_or("oracle"), &table_set(o)?)?;
    std::fs::create_dir_all(outdir).map_err(|e| e.to_string())?;
    let mut js = String::from("window.TRIALS = [\n");
    for path in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let img = load_rgb(path.as_ref())?;
        let stem = std::path::Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or("img").replace(' ', "_");
        let orig_y = color::rgb_to_ycc(&img).y;
        img.save(format!("{outdir}/{stem}_orig.png")).map_err(|e| e.to_string())?;
        let jb = jpeg_encode(&img, ref_q)?;
        let jdec = jpeg_decode(&jb)?;
        let jfile = format!("{stem}_jpeg{ref_q}.png");
        jdec.save(format!("{outdir}/{jfile}")).map_err(|e| e.to_string())?;
        let jssim = color::ssim(&orig_y, &color::rgb_to_ycc(&jdec).y);
        println!("  {stem:<22} JPEG q{ref_q:<3}        {:>8} bytes  SSIM {jssim:.4}", jb.len());
        js.push_str(&format!(
            "  {{img:\"{stem}\",orig:\"{stem}_orig.png\",file:\"{jfile}\",label:\"JPEG q{ref_q}\",ratio:1,bytes:{},ssim:{jssim:.4}}},\n",
            jb.len()
        ));
        // our encodes for every quality once, then pick the closest size per ratio
        let encs: Vec<codec::Encoded> = (1..=100u8)
            .into_par_iter()
            .map(|q| encode_image(&img, &EncodeParams { q, k_lambda: k, metric: met, set: &set, strategy: &strat, sample_rate: 0.0, seed: 1, deblock: o.contains_key("deblock"), big: o.contains_key("big"), big32: o.contains_key("big32"), dcmed: o.contains_key("dcmed"), epf: o.contains_key("epf"), grad: o.contains_key("grad"), dcfine: o.contains_key("dcfine"), full_chroma: o.contains_key("444"), xyb: o.contains_key("xyb"), cfl: o.contains_key("cfl"), strip: 0 }))
            .collect();
        for &r in &ratios {
            let target = (jb.len() as f64 * r) as i64;
            let e = encs.iter().min_by_key(|e| (e.bytes.len() as i64 - target).abs()).unwrap();
            let file = format!("{stem}_ai{:.0}.png", r * 100.0);
            e.to_rgb().save(format!("{outdir}/{file}")).map_err(|e| e.to_string())?;
            let ssim = color::ssim(&orig_y, &e.planes[0]);
            let label = format!("AI %{:.0}", r * 100.0);
            println!("  {stem:<22} {label:<16} {:>8} bytes  SSIM {ssim:.4}", e.bytes.len());
            js.push_str(&format!(
                "  {{img:\"{stem}\",orig:\"{stem}_orig.png\",file:\"{file}\",label:\"{label}\",ratio:{r},bytes:{},ssim:{ssim:.4}}},\n",
                e.bytes.len()
            ));
        }
    }
    js.push_str("];\n");
    std::fs::write(format!("{outdir}/trials.js"), js).map_err(|e| e.to_string())?;
    println!("origtest material -> {outdir} (trials.js)");
    Ok(())
}

fn cmd_gen_data(dir: &str, out: &str, o: &Opts) -> Result<(), String> {
    let qs = qlist(o)?;
    let met = metric(o)?;
    let k: f32 = kval(o, met)?;
    let rate: f32 = get(o, "sample", 0.02f32)?;
    let limit: usize = get(o, "limit", usize::MAX)?;
    let strip: usize = get(o, "strip", 0)?;
    let cfl = o.contains_key("cfl");
    let set = table_set(o)?;
    if set.n() > dataset::DATA_MODES {
        return Err(format!("the data format holds at most {} modes", dataset::DATA_MODES));
    }
    // --teacher oracle|oracle2|oracleb|oracle2b (default: the original oracle)
    let teacher = o.get("teacher").map(String::as_str).unwrap_or("oracle");
    let strat = parse_strategy(teacher)?;
    if !matches!(strat, Strategy::Oracle(_)) {
        return Err("--teacher must be an oracle variant".into());
    }
    let files = list_images(dir, limit)?;
    let mix = std::env::var("AIQ_MIX").unwrap_or_else(|_| codec::DEFAULT_MIX.to_string());
    let lpow = std::env::var("AIQ_LAM_POW").unwrap_or_else(|_| quant::DEFAULT_LAM_POW.to_string());
    println!(
        "gen-data: {} images, q = {:?}, sample rate {rate}, k = {k}, metric = {met:?}, strip = {strip}, cfl = {cfl}, mix = {mix}, lam_pow = {lpow}, tables = {}, teacher = {}",
        files.len(),
        qs,
        set.describe(),
        strat.name()
    );
    let mut w = std::io::BufWriter::new(std::fs::File::create(out).map_err(|e| e.to_string())?);
    let t = Instant::now();
    let (mut total, mut labels) = (0usize, [0usize; quant::MAX_MODES]);
    for (ci, chunk) in files.chunks(32).enumerate() {
        let parts: Vec<Result<Vec<dataset::Sample>, String>> = chunk
            .par_iter()
            .enumerate()
            .map(|(i, f)| {
                let img = load_rgb(f)?;
                let mut v = Vec::new();
                for &q in &qs {
                    let seed = ((ci * 32 + i) as u64) << 8 | q as u64;
                    let prm = EncodeParams {
                        q,
                        k_lambda: k,
                        metric: met,
                        set: &set,
                        strategy: &strat,
                        sample_rate: rate,
                        seed,
                        deblock: false,
                        big: false,
                        big32: false,
                        dcmed: false,
                        epf: false,
                        grad: false,
                        dcfine: false,
                        full_chroma: false,
                        xyb: false,
                        cfl,
                        strip,
                    };
                    v.extend(encode_image(&img, &prm).samples);
                }
                Ok(v)
            })
            .collect();
        for p in parts {
            let p = p?;
            for s in &p {
                labels[s.label as usize] += 1;
            }
            total += p.len();
            dataset::append(&mut w, &p).map_err(|e| e.to_string())?;
        }
        println!(
            "  {}/{} images, {} samples, {:.0}s",
            (ci * 32 + chunk.len()).min(files.len()),
            files.len(),
            total,
            t.elapsed().as_secs_f64()
        );
    }
    use std::io::Write;
    w.flush().map_err(|e| e.to_string())?;
    let pct: Vec<String> =
        labels[..set.n()].iter().map(|&c| format!("{:.1}%", 100.0 * c as f64 / total.max(1) as f64)).collect();
    println!("done: {total} samples -> {out}; oracle mode share {:?}", pct);
    Ok(())
}

fn report_baselines(s: &[dataset::Sample]) {
    let nm = s.first().map_or(0, |x| x.n as usize);
    for m in 0..nm {
        let (r, a) = select::evaluate(s, |_| m);
        println!("  always mode {m}: regret {r:.3} bits/block, agrees with oracle {:.1}%", a * 100.0);
    }
}

fn cmd_fit_rule(data: &str, out: &str) -> Result<(), String> {
    let s = dataset::load(data).map_err(|e| e.to_string())?;
    println!("{} samples", s.len());
    report_baselines(&s);
    let rule = select::fit_rule(&s);
    let (r, a) = select::evaluate(&s, |x| rule.pick(if x.kind == 0 { quant::PlaneKind::Luma } else { quant::PlaneKind::Chroma }, &x.f));
    println!("  fitted rule:   regret {r:.3} bits/block, agrees with oracle {:.1}%", a * 100.0);
    rule.save(out).map_err(|e| e.to_string())?;
    println!("rule -> {out}");
    Ok(())
}

fn cmd_eval(data: &str, o: &Opts) -> Result<(), String> {
    let s = dataset::load(data).map_err(|e| e.to_string())?;
    println!("{} samples", s.len());
    report_baselines(&s);
    let kind = |x: &dataset::Sample| if x.kind == 0 { quant::PlaneKind::Luma } else { quant::PlaneKind::Chroma };
    if let Some(p) = o.get("rule") {
        let rule = Rule::load(p)?;
        let (r, a) = select::evaluate(&s, |x| rule.pick(kind(x), &x.f));
        println!("  rule:  regret {r:.3} bits/block, agrees with oracle {:.1}%", a * 100.0);
    }
    if let Some(p) = o.get("model") {
        let net = Mlp::load(p)?;
        let (r, a) = select::evaluate(&s, |x| net.pick(&select::sample_input(x)));
        println!("  model: regret {r:.3} bits/block, agrees with oracle {:.1}%", a * 100.0);
    }
    Ok(())
}

#[cfg(feature = "train")]
fn cmd_train(data: &str, out: &str, o: &Opts) -> Result<(), String> {
    let cfg = train::TrainConfig {
        epochs: get(o, "epochs", 8usize)?,
        hidden: get(o, "hidden", 64usize)?,
        batch: get(o, "batch", 4096usize)?,
        lr: get(o, "lr", 0.002f64)?,
        gpu: o.get("backend").map(String::as_str).unwrap_or("gpu") == "gpu",
        // ~370 bytes per record in memory: 6M records ~ 2.2 GB
        max: get(o, "max", 6_000_000usize)?,
    };
    // --all: chunked training over every record instead of thinning to --max
    if o.contains_key("all") {
        train::run_chunked(data, out, &cfg)
    } else {
        train::run(data, out, &cfg)
    }
}

#[cfg(not(feature = "train"))]
fn cmd_train(_: &str, _: &str, _: &Opts) -> Result<(), String> {
    Err("built without training support; rebuild with: cargo build --release --features train".into())
}
