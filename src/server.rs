//! `aiq serve`: a small local web app. Drop any photo in the browser and get
//! (1) a standard JPEG at a chosen quality level, (2) the AIQ (AI) version at the same
//! quality (smallest file) or the same file size, (3) a map of the AI's per-block choices,
//! with downloads and an .aiq viewer. Single user, runs on 127.0.0.1.

use crate::codec::{decode_image, encode_image, EncodeParams, Encoded, Metric};
use crate::color;
use crate::quant::TableSet;
use crate::select::{Mlp, Strategy};
use image::{Rgb, RgbImage};
use std::collections::HashMap;
use std::io::Read;
use std::time::Instant;
use tiny_http::{Header, Method, Response, Server};

const PAGE: &str = include_str!("../app/index.html");

/// The results website (docs/site), compiled in and served under /results/.
const SITE: &[(&str, &[u8], &str)] = &[
    ("index.html", include_bytes!("../docs/site/index.html"), "text/html; charset=utf-8"),
    ("results.js", include_bytes!("../docs/site/results.js"), "application/javascript; charset=utf-8"),
    ("final.js", include_bytes!("../docs/site/final.js"), "application/javascript; charset=utf-8"),
    ("pics/pics.js", include_bytes!("../docs/site/pics/pics.js"), "application/javascript; charset=utf-8"),
    ("pics/kodim03_orig.png", include_bytes!("../docs/site/pics/kodim03_orig.png"), "image/png"),
    ("pics/kodim03_jpeg.png", include_bytes!("../docs/site/pics/kodim03_jpeg.png"), "image/png"),
    ("pics/kodim03_ai_same_quality.png", include_bytes!("../docs/site/pics/kodim03_ai_same_quality.png"), "image/png"),
    ("pics/kodim03_ai_same_size.png", include_bytes!("../docs/site/pics/kodim03_ai_same_size.png"), "image/png"),
    ("pics/kodim23_orig.png", include_bytes!("../docs/site/pics/kodim23_orig.png"), "image/png"),
    ("pics/kodim23_jpeg.png", include_bytes!("../docs/site/pics/kodim23_jpeg.png"), "image/png"),
    ("pics/kodim23_ai_same_quality.png", include_bytes!("../docs/site/pics/kodim23_ai_same_quality.png"), "image/png"),
    ("pics/kodim23_ai_same_size.png", include_bytes!("../docs/site/pics/kodim23_ai_same_size.png"), "image/png"),
];
/// Sample photos (Kodak, free to use) so the app can be tried without one's own photo.
const SAMPLES: &[(&str, &[u8])] = &[
    ("kodim06.png", include_bytes!("../app/samples/kodim06.png")),
    ("kodim14.png", include_bytes!("../app/samples/kodim14.png")),
    ("kodim16.png", include_bytes!("../app/samples/kodim16.png")),
    ("kodim22.png", include_bytes!("../app/samples/kodim22.png")),
    ("kodim24.png", include_bytes!("../app/samples/kodim24.png")),
];
const MAX_UPLOAD: usize = 80 << 20; // 80 MB
/// Results whose previews stay downloadable. Only the one on screen is really needed; every
/// change of quality/mode is recomputed (a 12-megapixel job holds ~75 MB of previews).
const KEEP_JOBS: usize = 3;

pub struct Config {
    pub port: u16,
    /// None = the model compiled into the binary
    pub model: Option<String>,
    pub set: TableSet,
    pub k: f32,
    /// decoder-side deblocking filter (AIQ3 files)
    pub deblock: bool,
    /// 16x16 big blocks (AIQ3 files)
    pub big: bool,
    /// AIQ4 strip height (0 = AIQ3 files)
    pub strip: usize,
    /// open the app in the default browser once the server is up
    pub open_browser: bool,
}

fn open_in_browser(url: &str) {
    #[cfg(target_os = "windows")]
    let r = std::process::Command::new("cmd").args(["/C", "start", "", url]).spawn();
    #[cfg(target_os = "macos")]
    let r = std::process::Command::new("open").arg(url).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let r = std::process::Command::new("xdg-open").arg(url).spawn();
    if r.is_err() {
        println!("Open {url} in your browser.");
    }
}

/// True if an AIQ app already answers on this port.
fn aiq_running(port: u16) -> bool {
    use std::io::Write;
    let Ok(mut s) = std::net::TcpStream::connect_timeout(&([127, 0, 0, 1], port).into(), std::time::Duration::from_millis(300)) else {
        return false;
    };
    let _ = s.set_read_timeout(Some(std::time::Duration::from_millis(800)));
    if s.write_all(b"GET / HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n").is_err() {
        return false;
    }
    let mut buf = Vec::new();
    let _ = s.take(4096).read_to_end(&mut buf);
    String::from_utf8_lossy(&buf).contains("AIQ")
}

struct Job {
    files: HashMap<&'static str, (Stored, &'static str)>, // name -> (content, content type)
}

/// A result file: ready bytes, or a picture made into a PNG only when the browser asks for
/// it (the original, the decision map and some references are often never looked at, and a
/// 12 MP PNG takes about half a second to make).
enum Stored {
    Bytes(Vec<u8>),
    Png(RgbImage),
}

/// Sequential blue ramp (light = gentle compression, dark = strong), 8 steps.
const RAMP: [[u8; 3]; 8] = [
    [0xcd, 0xe2, 0xfb], [0x9e, 0xc5, 0xf4], [0x6d, 0xa7, 0xec], [0x39, 0x87, 0xe5],
    [0x2a, 0x78, 0xd6], [0x1c, 0x5c, 0xab], [0x10, 0x42, 0x81], [0x0d, 0x36, 0x6b],
];

fn png_bytes(img: &RgbImage) -> Result<Vec<u8>, String> {
    use image::codecs::png::{CompressionType, FilterType, PngEncoder};
    use image::ImageEncoder;
    let mut out = Vec::new();
    PngEncoder::new_with_quality(&mut out, CompressionType::Fast, FilterType::Adaptive)
        .write_image(img.as_raw(), img.width(), img.height(), image::ExtendedColorType::Rgb8)
        .map_err(|e| e.to_string())?;
    Ok(out)
}

fn mode_map(img: &RgbImage, e: &Encoded) -> RgbImage {
    let (w, h) = (img.width(), img.height());
    let bw = (w as usize + 7) / 8;
    let mut m = RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let p = img.get_pixel(x, y);
            let g = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
            let mi = e.luma_modes[(y as usize / 8) * bw + x as usize / 8] as usize;
            let c = RAMP[mi.min(7)];
            let mix = |cc: u8| (0.35 * g + 0.65 * cc as f32).clamp(0.0, 255.0) as u8;
            m.put_pixel(x, y, Rgb([mix(c[0]), mix(c[1]), mix(c[2])]));
        }
    }
    m
}

fn query(url: &str) -> HashMap<String, String> {
    url.split_once('?')
        .map(|(_, q)| {
            q.split('&')
                .filter_map(|kv| kv.split_once('='))
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect()
        })
        .unwrap_or_default()
}

fn json_resp(s: String, code: u16) -> Response<std::io::Cursor<Vec<u8>>> {
    Response::from_string(s)
        .with_status_code(code)
        .with_header(Header::from_bytes(&b"Content-Type"[..], &b"application/json; charset=utf-8"[..]).unwrap())
}

pub fn run(cfg: Config) -> Result<(), String> {
    let net = match &cfg.model {
        Some(p) => Mlp::load(p)?,
        None => Mlp::builtin(),
    };
    let strat = Strategy::Model(net);
    // use the requested port; if it is taken by a running AIQ just open that one,
    // otherwise try the next few ports
    let mut bound = None;
    for port in cfg.port..cfg.port.saturating_add(10) {
        if aiq_running(port) {
            let url = format!("http://127.0.0.1:{port}/");
            println!("AIQ is already running at {url}");
            if cfg.open_browser {
                open_in_browser(&url);
            }
            return Ok(());
        }
        if let Ok(s) = Server::http(("127.0.0.1", port)) {
            bound = Some((s, port));
            break;
        }
    }
    let (server, port) = bound.ok_or("no free port found")?;
    let url = format!("http://127.0.0.1:{port}/");
    println!("AIQ is running at {url}");
    println!("  model: {}", cfg.model.as_deref().unwrap_or("built-in (aiq_v4)"));
    println!("  results and tables: {url}results/");
    println!("Keep this window open while you use the app; close it (or press Ctrl+C) to stop.");
    if cfg.open_browser {
        open_in_browser(&url);
    }
    let mut jobs: Vec<(u64, Job)> = Vec::new();
    let mut next_id = 1u64;
    // (photo+mode+reference hash, JPEG quality, AI quality found) of the last compression
    let mut last_answer: Option<(u64, u8, u8)> = None;

    for mut req in server.incoming_requests() {
        let url = req.url().to_string();
        let path = url.split('?').next().unwrap_or("/").to_string();
        let method = req.method().clone();
        let result: Result<Response<std::io::Cursor<Vec<u8>>>, String> = (|| {
            match (method, path.as_str()) {
                (Method::Get, "/") | (Method::Get, "/index.html") => Ok(Response::from_string(PAGE)
                    .with_header(Header::from_bytes(&b"Content-Type"[..], &b"text/html; charset=utf-8"[..]).unwrap())),
                (Method::Get, "/favicon.ico") | (Method::Get, "/favicon.png") => Ok(Response::from_data(include_bytes!("../assets/aiq-256.png").to_vec())
                    .with_header(Header::from_bytes(&b"Content-Type"[..], &b"image/png"[..]).unwrap())),
                (Method::Get, "/api/refs") => {
                    let list: Vec<String> =
                        reference_codecs().iter().map(|c| format!("{{\"id\":\"{}\",\"name\":\"{}\"}}", c.0, c.1)).collect();
                    Ok(json_resp(format!("[{}]", list.join(",")), 200))
                }
                (Method::Get, "/samples") => {
                    let list: Vec<String> = SAMPLES.iter().map(|(n, _)| format!("\"{n}\"")).collect();
                    Ok(json_resp(format!("[{}]", list.join(",")), 200))
                }
                (Method::Get, p) if p.starts_with("/samples/") => {
                    let name = &p["/samples/".len()..];
                    let (_, bytes) = SAMPLES.iter().find(|(n, _)| *n == name).ok_or("not found")?;
                    Ok(Response::from_data(bytes.to_vec()).with_header(Header::from_bytes(&b"Content-Type"[..], &b"image/png"[..]).unwrap()))
                }
                (Method::Get, "/results") => Ok(Response::from_string("")
                    .with_status_code(301)
                    .with_header(Header::from_bytes(&b"Location"[..], &b"/results/"[..]).unwrap())),
                (Method::Get, p) if p.starts_with("/results/") => {
                    let name = &p["/results/".len()..];
                    let name = if name.is_empty() { "index.html" } else { name };
                    let (_, bytes, ct) = SITE.iter().find(|(n, _, _)| *n == name).ok_or("not found")?;
                    Ok(Response::from_data(bytes.to_vec()).with_header(Header::from_bytes(&b"Content-Type"[..], ct.as_bytes()).unwrap()))
                }
                (Method::Post, "/api/compress") => {
                    let body = read_body(&mut req)?;
                    let q = query(&url);
                    let jq: u8 = q.get("q").and_then(|v| v.parse().ok()).unwrap_or(85).clamp(1, 100);
                    let mode = q.get("mode").cloned().unwrap_or_else(|| "same_quality".into());
                    let refc = q.get("ref").cloned().unwrap_or_else(|| "jpeg".into());
                    // same photo, same mode and reference as last time: start the search next
                    // to the previous answer, shifted by the change of the JPEG quality
                    let key = {
                        use std::hash::{Hash, Hasher};
                        let mut h = std::collections::hash_map::DefaultHasher::new();
                        body.hash(&mut h);
                        mode.hash(&mut h);
                        refc.hash(&mut h);
                        h.finish()
                    };
                    let guess = match last_answer {
                        Some((k, pjq, paq)) if k == key => Some((paq as i32 + jq as i32 - pjq as i32).clamp(1, 100) as u8),
                        _ => None,
                    };
                    // exact=1: the full search instead of the one-shot estimate (for comparisons)
                    let exact = q.get("exact").is_some_and(|v| v == "1");
                    let (json, job, aq) = compress(&body, jq, &mode, &refc, &strat, &cfg, next_id, guess, exact)?;
                    last_answer = Some((key, jq, aq));
                    jobs.push((next_id, job));
                    if jobs.len() > KEEP_JOBS {
                        jobs.remove(0);
                    }
                    next_id += 1;
                    Ok(json_resp(json, 200))
                }
                (Method::Post, "/api/decode") => {
                    let body = read_body(&mut req)?;
                    let t = Instant::now();
                    let img = decode_image(&body)?;
                    let ms = t.elapsed().as_secs_f64() * 1000.0;
                    let (w, h) = img.dimensions();
                    let mut files = HashMap::new();
                    files.insert("decoded.png", (Stored::Png(img), "image/png"));
                    jobs.push((next_id, Job { files }));
                    if jobs.len() > KEEP_JOBS {
                        jobs.remove(0);
                    }
                    let json = format!(
                        "{{\"id\":{next_id},\"w\":{w},\"h\":{h},\"bytes\":{},\"ms\":{ms:.1}}}",
                        body.len()
                    );
                    next_id += 1;
                    Ok(json_resp(json, 200))
                }
                (Method::Get, p) if p.starts_with("/r/") => {
                    // /r/<id>/<name>
                    let mut it = p[3..].splitn(2, '/');
                    let id: u64 = it.next().and_then(|v| v.parse().ok()).ok_or("bad id")?;
                    let name = it.next().ok_or("bad name")?;
                    let job = jobs.iter_mut().find(|(i, _)| *i == id).map(|(_, j)| j).ok_or("result expired, compress again")?;
                    let (stored, ct) = job.files.get_mut(name).ok_or("no such file")?;
                    if let Stored::Png(img) = stored {
                        *stored = Stored::Bytes(png_bytes(img)?);
                    }
                    let Stored::Bytes(bytes) = stored else { unreachable!() };
                    let mut r = Response::from_data(bytes.clone())
                        .with_header(Header::from_bytes(&b"Content-Type"[..], ct.as_bytes()).unwrap());
                    if q_has(&url, "download") {
                        let disp = format!("attachment; filename=\"{name}\"");
                        r = r.with_header(Header::from_bytes(&b"Content-Disposition"[..], disp.as_bytes()).unwrap());
                    }
                    Ok(r)
                }
                _ => Err("not found".into()),
            }
        })();
        let resp = match result {
            Ok(r) => r,
            Err(e) => json_resp(format!("{{\"error\":{:?}}}", e), 400),
        };
        let _ = req.respond(resp);
    }
    Ok(())
}

fn q_has(url: &str, key: &str) -> bool {
    query(url).contains_key(key)
}

fn read_body(req: &mut tiny_http::Request) -> Result<Vec<u8>, String> {
    let mut body = Vec::new();
    req.as_reader().take(MAX_UPLOAD as u64 + 1).read_to_end(&mut body).map_err(|e| e.to_string())?;
    if body.len() > MAX_UPLOAD {
        return Err("file too large (max 80 MB)".into());
    }
    if body.is_empty() {
        return Err("empty upload".into());
    }
    Ok(body)
}

/// A reference codec the app compares AIQ against:
/// (id, display name, download file name, mime type, name of the file the browser shows).
pub type RefCodec = (&'static str, &'static str, &'static str, &'static str, &'static str);

/// Reference codecs offered by this build (the public build compares with JPEG).
pub fn reference_codecs() -> Vec<RefCodec> {
    vec![("jpeg", "JPEG", "reference.jpg", "image/jpeg", "reference.jpg")]
}

struct RefOut {
    file: Vec<u8>,
    decoded: RgbImage,
    ms: f64,
}

fn encode_reference(id: &str, img: &RgbImage, q: u8) -> Result<RefOut, String> {
    match id {
        "jpeg" => {
            let t = Instant::now();
            let file = crate::jpeg_encode(img, q)?;
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            let decoded = crate::jpeg_decode(&file)?;
            Ok(RefOut { file, decoded, ms })
        }
        _ => Err(format!("unknown reference codec '{id}'")),
    }
}

/// Finds the smallest q in 1..=100 for which `probe(q).0` holds (`largest` = false: false
/// below some q and true from there on), or the largest such q (`largest` = true: true up
/// to some q), and returns it with its payload. Every round tries 3 qualities at once (in
/// parallel: one encode keeps only ~3 of the CPU's threads busy), which cuts the range to
/// a quarter, so ~4 rounds instead of the 7 steps of a binary search. With a guess (the
/// answer for the same photo at the previous slider position) the first round tries the
/// guess and its two neighbours, usually the only round needed. Same answer as a binary
/// search whenever the test really is monotone in q. Also returns the number of tries.
fn search_q<T: Send>(
    largest: bool,
    guess: Option<u8>,
    probe: impl Fn(u8) -> (bool, T) + Sync,
) -> (Option<(u8, T)>, usize) {
    use rayon::prelude::*;
    // work on t = position in "false ... false true ... true" order
    let to_q = |t: i32| if largest { 101 - t } else { t } as u8;
    let (mut lo, mut hi) = (1i32, 100i32);
    let mut ans: Option<(i32, T)> = None;
    let mut tries = 0usize;
    let mut first = guess.map(|g| {
        let t = if largest { 101 - g.clamp(1, 100) as i32 } else { g.clamp(1, 100) as i32 };
        vec![t - 1, t, t + 1]
    });
    while lo <= hi {
        let mut pts: Vec<i32> = match first.take() {
            Some(p) => p,
            None if hi - lo < 3 => (lo..=hi).collect(),
            None => (1..=3).map(|i| lo + (hi - lo) * i / 4).collect(),
        };
        pts.retain(|t| (lo..=hi).contains(t));
        pts.dedup();
        if pts.is_empty() {
            break;
        }
        tries += pts.len();
        let mut res: Vec<(i32, bool, T)> = pts
            .par_iter()
            .map(|&t| {
                let (ok, p) = probe(to_q(t));
                (t, ok, p)
            })
            .collect();
        // first passing point; everything below the last failing point is out
        let fail_max = res.iter().filter(|r| !r.1).map(|r| r.0).max();
        if let Some(i) = res.iter().position(|r| r.1) {
            let (t, _, p) = res.swap_remove(i);
            ans = Some((t, p));
            hi = t - 1;
        }
        if let Some(f) = fail_max {
            lo = f + 1;
        }
    }
    (ans.map(|(t, p)| (to_q(t), p)), tries)
}

fn compress(
    body: &[u8],
    jq: u8,
    mode: &str,
    refc: &str,
    strat: &Strategy,
    cfg: &Config,
    id: u64,
    guess: Option<u8>,
    exact: bool,
) -> Result<(String, Job, u8), String> {
    let codec = reference_codecs().into_iter().find(|c| c.0 == refc).ok_or(format!("unknown reference codec '{refc}'"))?;
    let t_all = Instant::now();
    let img = crate::decode_upright(body).map_err(|e| format!("cannot read image: {e}"))?;
    if img.width() < 8 || img.height() < 8 || img.width() > 16384 || img.height() > 16384 {
        return Err("image must be between 8 and 16384 pixels per side".into());
    }
    let t_load = t_all.elapsed().as_secs_f64() * 1000.0;
    let mp = (img.width() * img.height()) as f64 / 1e6;
    let same_size = mode == "same_size";

    // reference (JPEG by default), the original's half of SSIM (reused by every try) and
    // the AIQ quality estimated on a sample of the photo (for either mode)
    let ((refo, sref), q_probe) = rayon::join(
        || rayon::join(|| encode_reference(codec.0, &img, jq), || color::SsimRef::new(&color::rgb_to_y(&img))),
        || {
            if exact {
                Ok(None)
            } else if same_size {
                probe_q_size(&img, codec.0, jq, cfg, strat)
            } else {
                probe_q(&img, codec.0, jq, cfg, strat)
            }
        },
    );
    let RefOut { file: jb, decoded: jdec, ms: jpeg_ms } = refo?;
    if jdec.dimensions() != img.dimensions() {
        return Err("reference codec returned a different image size".into());
    }
    let jssim = sref.ssim(&color::rgb_to_y(&jdec));
    let jpsnr = color::psnr(color::rgb_mse(&img, &jdec));
    let t_ref = t_all.elapsed().as_secs_f64() * 1000.0 - t_load;

    // AI. same_quality = smallest q that reaches the reference's SSIM, same_size = largest q
    // that still fits in the reference's size: one encode at the estimate (see one_shot,
    // one_shot_size), or the exact search for photos too small to sample.
    let enc = |q: u8| encode_app(&img, q, cfg, strat);
    let q_probe = q_probe?;
    let one_shot_used = q_probe.is_some();
    let (aq, ai, assim, ai_ms, steps) = match q_probe {
        Some(qp) => {
            let t = Instant::now();
            let (q, e, s, n) = if same_size {
                let (q, e, n) = one_shot_size(&img, jb.len(), qp, cfg, strat);
                let s = sref.ssim(&e.planes[0]);
                (q, e, s, n)
            } else {
                one_shot(&img, &sref, jssim, qp, cfg, strat)
            };
            (q, e, s, t.elapsed().as_secs_f64() * 1000.0 / n as f64, n)
        }
        None => {
            let (found, steps) = search_q(same_size, guess, |q| {
                let t = Instant::now();
                let e = enc(q);
                let ms = t.elapsed().as_secs_f64() * 1000.0;
                let (ok, s) = if same_size {
                    (e.bytes.len() <= jb.len(), None)
                } else {
                    let s = sref.ssim(&e.planes[0]);
                    (s >= jssim, Some(s))
                };
                // failing tries are dropped right away (a 12 MP encode holds ~75 MB)
                (ok, ok.then_some((e, s, ms)))
            });
            match found {
                Some((q, Some((e, s, ms)))) => {
                    let s = s.unwrap_or_else(|| sref.ssim(&e.planes[0]));
                    (q, e, s, ms, steps)
                }
                _ => {
                    let q = if same_size { 1 } else { 100 };
                    let t = Instant::now();
                    let e = enc(q);
                    let ms = t.elapsed().as_secs_f64() * 1000.0;
                    let s = sref.ssim(&e.planes[0]);
                    (q, e, s, ms, steps + 1)
                }
            }
        }
    };
    let t_search = t_all.elapsed().as_secs_f64() * 1000.0 - t_load - t_ref;
    let arg = ai.to_rgb();
    // safety check (the file must decode to exactly what we show) and the previews, in parallel
    let (_, ref_name, ref_file, ref_mime, ref_view) = codec;
    // (the other previews are made when the browser asks for them, see Stored)
    let ((check, ai_png), map) = rayon::join(|| rayon::join(|| decode_image(&ai.bytes), || png_bytes(&arg)), || mode_map(&img, &ai));
    if check?.as_raw() != arg.as_raw() {
        return Err("internal error: decode mismatch".into());
    }
    let apsnr = color::psnr(color::rgb_mse(&img, &arg));

    let mut hist = [0u64; 8];
    for &m in &ai.luma_modes {
        hist[(m as usize).min(7)] += 1;
    }
    let tot: u64 = hist.iter().sum::<u64>().max(1);
    let share: Vec<String> = hist[..cfg.set.n()].iter().map(|&c| format!("{:.1}", 100.0 * c as f64 / tot as f64)).collect();

    let (w0, h0) = img.dimensions();
    let mut files: HashMap<&'static str, (Stored, &'static str)> = HashMap::new();
    // the original as uploaded when the browser shows that format itself (no PNG to make;
    // browsers turn photos upright by their EXIF orientation, like decode_upright)
    let original = match image::guess_format(body) {
        Ok(image::ImageFormat::Jpeg) => (Stored::Bytes(body.to_vec()), "image/jpeg"),
        Ok(image::ImageFormat::Png) => (Stored::Bytes(body.to_vec()), "image/png"),
        _ => (Stored::Png(img), "image/png"),
    };
    files.insert("original.png", original);
    if ref_view != ref_file {
        // the browser cannot show this format: also keep a PNG of the decoded reference
        files.insert(ref_view, (Stored::Png(jdec), "image/png"));
    }
    files.insert(ref_file, (Stored::Bytes(jb.clone()), ref_mime));
    files.insert("ai.png", (Stored::Bytes(ai_png?), "image/png"));
    files.insert("ai.aiq", (Stored::Bytes(ai.bytes.clone()), "application/octet-stream"));
    files.insert("map.png", (Stored::Png(map), "image/png"));
    let strengths: Vec<String> = cfg.set.modes.iter().map(|m| format!("{}", m.scale)).collect();
    let t_finish = t_all.elapsed().as_secs_f64() * 1000.0 - t_load - t_ref - t_search;

    let json = format!(
        concat!(
            "{{\"id\":{id},\"w\":{w},\"h\":{h},\"mp\":{mp:.2},\"upload_bytes\":{ub},\"mode\":\"{mode}\",",
            "\"ref\":{{\"id\":\"{rid}\",\"name\":\"{rname}\",\"file\":\"{rfile}\",\"view\":\"{rview}\"}},",
            "\"jpeg\":{{\"q\":{jq},\"bytes\":{jbytes},\"ssim\":{jssim:.5},\"psnr\":{jpsnr:.3},\"ms\":{jms:.1}}},",
            "\"ai\":{{\"q\":{aq},\"bytes\":{abytes},\"ssim\":{assim:.5},\"psnr\":{apsnr:.3},\"ms\":{ams:.1},\"search_steps\":{steps},\"one_shot\":{one_shot_used}}},",
            "\"strengths\":[{strengths}],\"share\":[{share}],",
            "\"timings_ms\":{{\"load\":{t_load:.0},\"reference\":{t_ref:.0},\"search\":{t_search:.0},\"finish\":{t_finish:.0}}},",
            "\"total_ms\":{tms:.0}}}"
        ),
        t_load = t_load,
        one_shot_used = one_shot_used,
        t_ref = t_ref,
        t_search = t_search,
        t_finish = t_finish,
        id = id,
        w = w0,
        h = h0,
        mp = mp,
        ub = body.len(),
        mode = if same_size { "same_size" } else { "same_quality" },
        rid = codec.0,
        rname = ref_name,
        rfile = ref_file,
        rview = ref_view,
        jq = jq,
        jbytes = jb.len(),
        jssim = jssim,
        jpsnr = jpsnr,
        jms = jpeg_ms,
        aq = aq,
        abytes = ai.bytes.len(),
        assim = assim,
        apsnr = apsnr,
        ams = ai_ms,
        steps = steps,
        strengths = strengths.join(","),
        share = share.join(","),
        tms = t_all.elapsed().as_secs_f64() * 1000.0,
    );
    Ok((json, Job { files }, aq))
}

/// Result of [`match_jpeg`]: an AIQ file and the JPEG it was matched against.
#[cfg_attr(not(feature = "gui"), allow(dead_code))]
pub struct Matched {
    /// the .aiq file
    pub bytes: Vec<u8>,
    /// what the file decodes to
    pub rgb: RgbImage,
    /// AIQ quality knob that was chosen
    pub q: u8,
    pub jpeg_bytes: usize,
    pub psnr: f64,
    pub jpeg_psnr: f64,
    /// quality found on the sample (fast mode) and number of full-size encodes
    pub q_probe: Option<u8>,
    pub full_encodes: usize,
}

/// The desktop app's compression (same rule as the web app's "same quality" mode): the
/// smallest AIQ file whose SSIM is at least that of a JPEG at quality `jq`. `guess` is the
/// AIQ quality found for the same photo last time (speeds up the exact search). The file is
/// checked to decode to exactly the returned image.
///
/// `fast`: instead of the exact search (~10 encodes of the whole photo), the quality is
/// estimated on a sample of the photo ([`probe_q`]) and the whole photo is encoded once,
/// again one step higher only while it falls short of the JPEG ([`one_shot`]). Very small
/// photos (under ~0.4 MP) use the exact search.
#[cfg_attr(not(feature = "gui"), allow(dead_code))]
pub fn match_jpeg(img: &RgbImage, jq: u8, cfg: &Config, strat: &Strategy, guess: Option<u8>, fast: bool) -> Result<Matched, String> {
    if img.width() < 8 || img.height() < 8 || img.width() > 16384 || img.height() > 16384 {
        return Err("image must be between 8 and 16384 pixels per side".into());
    }
    // full-size JPEG and SSIM reference, and (in parallel) the quality found on the sample
    let ((refo, sref), q_probe) = rayon::join(
        || rayon::join(|| encode_reference("jpeg", img, jq), || color::SsimRef::new(&color::rgb_to_y(img))),
        || if fast { probe_q(img, "jpeg", jq, cfg, strat) } else { Ok(None) },
    );
    let (refo, q_probe) = (refo?, q_probe?);
    let jssim = sref.ssim(&color::rgb_to_y(&refo.decoded));
    let jpeg_psnr = color::psnr(color::rgb_mse(img, &refo.decoded));
    let (q, e, full_encodes) = match q_probe {
        Some(qp) => {
            let (q, e, _, n) = one_shot(img, &sref, jssim, qp, cfg, strat);
            (q, e, n)
        }
        None => search_ssim(img, &sref, jssim, guess, cfg, strat),
    };
    let rgb = e.to_rgb();
    if decode_image(&e.bytes)?.as_raw() != rgb.as_raw() {
        return Err("internal error: decode mismatch".into());
    }
    let psnr = color::psnr(color::rgb_mse(img, &rgb));
    Ok(Matched { bytes: e.bytes, rgb, q, jpeg_bytes: refo.file.len(), psnr, jpeg_psnr, q_probe, full_encodes })
}

/// AIQ file of the app's settings at quality q.
fn encode_app(img: &RgbImage, q: u8, cfg: &Config, strat: &Strategy) -> Encoded {
    encode_image(
        img,
        &EncodeParams { q, k_lambda: cfg.k, metric: Metric::Ssim, set: &cfg.set, strategy: strat, sample_rate: 0.0, seed: 1, deblock: cfg.deblock, big: cfg.big, strip: cfg.strip },
    )
}

/// Exact search: the smallest q whose SSIM reaches `jssim` (100 if none does); also
/// returns the number of encodes.
fn search_ssim(img: &RgbImage, sref: &color::SsimRef, jssim: f64, guess: Option<u8>, cfg: &Config, strat: &Strategy) -> (u8, Encoded, usize) {
    let (found, tries) = search_q(false, guess, |q| {
        let e = encode_app(img, q, cfg, strat);
        let ok = sref.ssim(&e.planes[0]) >= jssim;
        (ok, ok.then_some(e))
    });
    match found {
        Some((q, Some(e))) => (q, e, tries),
        _ => (100, encode_app(img, 100, cfg, strat), tries + 1),
    }
}

/// One-shot "same quality": the whole photo encoded once at `q0` (from [`probe_q`]), then
/// one step higher at a time only while it falls short of `target` SSIM. Returns quality,
/// file, its SSIM and the number of full encodes.
fn one_shot(img: &RgbImage, sref: &color::SsimRef, target: f64, q0: u8, cfg: &Config, strat: &Strategy) -> (u8, Encoded, f64, usize) {
    let mut q = q0;
    let mut e = encode_app(img, q, cfg, strat);
    let mut s = sref.ssim(&e.planes[0]);
    let mut n = 1;
    while q < 100 && s < target {
        q += 1;
        e = encode_app(img, q, cfg, strat);
        s = sref.ssim(&e.planes[0]);
        n += 1;
    }
    (q, e, s, n)
}

/// "Same size" in one go: the whole photo encoded at `q0` (from [`probe_q_size`]), one step
/// lower at a time only while the file is larger than `max_bytes`. Returns quality, file
/// and the number of full encodes.
fn one_shot_size(img: &RgbImage, max_bytes: usize, q0: u8, cfg: &Config, strat: &Strategy) -> (u8, Encoded, usize) {
    let mut q = q0;
    let mut e = encode_app(img, q, cfg, strat);
    let mut n = 1;
    while q > 1 && e.bytes.len() > max_bytes {
        q -= 1;
        e = encode_app(img, q, cfg, strat);
        n += 1;
    }
    (q, e, n)
}

/// Where [`one_shot_size`] starts: the largest AIQ quality whose file is no larger than the
/// reference codec's at quality `jq`, both measured on the same sample of the photo.
pub fn probe_q_size(img: &RgbImage, refc: &str, jq: u8, cfg: &Config, strat: &Strategy) -> Result<Option<u8>, String> {
    let Some(m) = mosaic(img) else { return Ok(None) };
    let rb = encode_reference(refc, &m, jq)?.file.len();
    let (found, _) = search_q(true, Some(typical_q(jq)), |q| (encode_app(&m, q, cfg, strat).bytes.len() <= rb, ()));
    Ok(Some(found.map_or(1, |(q, _)| q)))
}

/// Typical AIQ quality matching a JPEG at quality `jq` (median over the 64 test photos,
/// CLIC + Kodak): where the sample searches start, so they usually end after one round.
fn typical_q(jq: u8) -> u8 {
    const JQ: [f32; 19] = [10., 15., 20., 25., 30., 35., 40., 45., 50., 55., 60., 65., 70., 75., 80., 85., 90., 95., 100.];
    const AQ: [f32; 19] = [28., 43., 55., 63., 69., 72., 75., 77., 78., 80., 81., 82., 84., 86., 88., 90., 93., 96., 100.];
    let x = (jq as f32).clamp(10.0, 100.0);
    let i = JQ.iter().rposition(|&v| v <= x).unwrap_or(0).min(JQ.len() - 2);
    let t = (x - JQ[i]) / (JQ[i + 1] - JQ[i]);
    (AQ[i] + t * (AQ[i + 1] - AQ[i])).round().clamp(1.0, 100.0) as u8
}

/// Where [`one_shot`] starts: the AIQ quality that matches reference codec `refc` at
/// quality `jq`, found on a sample of the photo ([`mosaic`], against the reference codec on
/// the same sample, searching from [`typical_q`]). Measured against the exact search on the
/// whole photo (CLIC 2 MP, Kodak 0.4 MP, CLIC enlarged to 8 MP; 176 cases): the same
/// quality in 74%, one or more steps too high in 21%, too low in 5% (one_shot then steps
/// up): 1.13 full encodes on average, files ~1.3% larger, never below the reference.
/// None if the photo is too small to sample.
pub fn probe_q(img: &RgbImage, refc: &str, jq: u8, cfg: &Config, strat: &Strategy) -> Result<Option<u8>, String> {
    let Some(m) = mosaic(img) else { return Ok(None) };
    let (r, mref) = rayon::join(|| encode_reference(refc, &m, jq), || color::SsimRef::new(&color::rgb_to_y(&m)));
    let js = mref.ssim(&color::rgb_to_y(&r?.decoded));
    Ok(Some(search_ssim(&m, &mref, js, Some(typical_q(jq)), cfg, strat).0))
}

/// A sample of the photo for quick quality probes: about 160 of its 64x64 tiles (0.65 MP,
/// at least every 4th tile), picked on a diagonal lattice (so every region and row/column
/// position is represented) and packed into a roughly square image. None if the photo is
/// too small for sampling to pay off (under ~24 tiles).
pub fn mosaic(img: &RgbImage) -> Option<RgbImage> {
    const T: u32 = 64;
    let (tw, th) = (img.width() / T, img.height() / T);
    let pick = |step: u32| -> Vec<(u32, u32)> { (0..th).flat_map(|ty| (0..tw).map(move |tx| (tx, ty))).filter(|(tx, ty)| (tx + 3 * ty) % step == 0).collect() };
    // about 160 tiles (0.65 MP) whatever the photo's size, so the probe costs the same for a
    // 2 MP and a 48 MP photo; at least every 4th tile (small photos)
    let step = ((tw * th) as f64 / 160.0).ceil().max(4.0) as u32;
    let picks = pick(step);
    if picks.len() < 24 {
        return None;
    }
    let cols = (picks.len() as f64).sqrt().ceil() as u32;
    let rows = (picks.len() as u32).div_ceil(cols);
    let mut out = RgbImage::new(cols * T, rows * T);
    for i in 0..(cols * rows) as usize {
        // last row: repeat the first tiles so the sample has no empty space
        let (tx, ty) = picks[i % picks.len()];
        let (ox, oy) = ((i as u32 % cols) * T, (i as u32 / cols) * T);
        for y in 0..T {
            for x in 0..T {
                out.put_pixel(ox + x, oy + y, *img.get_pixel(tx * T + x, ty * T + y));
            }
        }
    }
    Some(out)
}
