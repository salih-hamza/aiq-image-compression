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
    files: HashMap<&'static str, (Vec<u8>, &'static str)>, // name -> (bytes, content type)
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
    println!("  model: {}", cfg.model.as_deref().unwrap_or("built-in (aiq_v3)"));
    println!("  results and tables: {url}results/");
    println!("Keep this window open while you use the app; close it (or press Ctrl+C) to stop.");
    if cfg.open_browser {
        open_in_browser(&url);
    }
    let mut jobs: Vec<(u64, Job)> = Vec::new();
    let mut next_id = 1u64;

    for mut req in server.incoming_requests() {
        let url = req.url().to_string();
        let path = url.split('?').next().unwrap_or("/").to_string();
        let method = req.method().clone();
        let result: Result<Response<std::io::Cursor<Vec<u8>>>, String> = (|| {
            match (method, path.as_str()) {
                (Method::Get, "/") | (Method::Get, "/index.html") => Ok(Response::from_string(PAGE)
                    .with_header(Header::from_bytes(&b"Content-Type"[..], &b"text/html; charset=utf-8"[..]).unwrap())),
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
                    let (json, job) = compress(&body, jq, &mode, &refc, &strat, &cfg, next_id)?;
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
                    let png = png_bytes(&img)?;
                    let mut files = HashMap::new();
                    files.insert("decoded.png", (png, "image/png"));
                    jobs.push((next_id, Job { files }));
                    if jobs.len() > KEEP_JOBS {
                        jobs.remove(0);
                    }
                    let json = format!(
                        "{{\"id\":{next_id},\"w\":{},\"h\":{},\"bytes\":{},\"ms\":{ms:.1}}}",
                        img.width(),
                        img.height(),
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
                    let job = jobs.iter().find(|(i, _)| *i == id).map(|(_, j)| j).ok_or("result expired, compress again")?;
                    let (bytes, ct) = job.files.get(name).ok_or("no such file")?;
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

fn compress(
    body: &[u8],
    jq: u8,
    mode: &str,
    refc: &str,
    strat: &Strategy,
    cfg: &Config,
    id: u64,
) -> Result<(String, Job), String> {
    let codec = reference_codecs().into_iter().find(|c| c.0 == refc).ok_or(format!("unknown reference codec '{refc}'"))?;
    let t_all = Instant::now();
    let img = image::load_from_memory(body).map_err(|e| format!("cannot read image: {e}"))?.to_rgb8();
    if img.width() < 8 || img.height() < 8 || img.width() > 16384 || img.height() > 16384 {
        return Err("image must be between 8 and 16384 pixels per side".into());
    }
    let orig_y = color::rgb_to_ycc(&img).y;
    let mp = (img.width() * img.height()) as f64 / 1e6;

    // reference (JPEG by default)
    let RefOut { file: jb, decoded: jdec, ms: jpeg_ms } = encode_reference(codec.0, &img, jq)?;
    if jdec.dimensions() != img.dimensions() {
        return Err("reference codec returned a different image size".into());
    }
    let jssim = color::ssim(&orig_y, &color::rgb_to_ycc(&jdec).y);
    let jpsnr = color::psnr(color::rgb_mse(&img, &jdec));

    // AI: binary search on our quality knob
    let enc = |q: u8| {
        encode_image(&img, &EncodeParams { q, k_lambda: cfg.k, metric: Metric::Ssim, set: &cfg.set, strategy: strat, sample_rate: 0.0, seed: 1 })
    };
    let same_size = mode == "same_size";
    let (mut lo, mut hi) = (1u8, 100u8);
    let mut best: Option<(u8, Encoded, f64)> = None;
    let mut steps = 0;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let e = enc(mid);
        steps += 1;
        let ok = if same_size {
            e.bytes.len() <= jb.len()
        } else {
            color::ssim(&orig_y, &e.planes[0]) >= jssim
        };
        if same_size {
            // largest q that still fits in the JPEG's size
            if ok {
                let s = color::ssim(&orig_y, &e.planes[0]);
                best = Some((mid, e, s));
                lo = mid + 1;
            } else {
                if mid == 1 {
                    break;
                }
                hi = mid - 1;
            }
        } else if ok {
            // smallest q that reaches the JPEG's quality
            let s = color::ssim(&orig_y, &e.planes[0]);
            best = Some((mid, e, s));
            if mid == 1 {
                break;
            }
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }
    let (aq, ai, assim) = match best {
        Some(b) => b,
        None => {
            let e = enc(if same_size { 1 } else { 100 });
            let s = color::ssim(&orig_y, &e.planes[0]);
            (if same_size { 1 } else { 100 }, e, s)
        }
    };
    // timing of one AI encode at the chosen quality (what a user would pay)
    let t = Instant::now();
    let _ = enc(aq);
    let ai_ms = t.elapsed().as_secs_f64() * 1000.0;
    let arg = ai.to_rgb();
    let apsnr = color::psnr(color::rgb_mse(&img, &arg));
    // safety: the file must decode to exactly what we show
    let check = decode_image(&ai.bytes)?;
    if check.as_raw() != arg.as_raw() {
        return Err("internal error: decode mismatch".into());
    }

    let mut hist = [0u64; 8];
    for &m in &ai.luma_modes {
        hist[(m as usize).min(7)] += 1;
    }
    let tot: u64 = hist.iter().sum::<u64>().max(1);
    let share: Vec<String> = hist[..cfg.set.n()].iter().map(|&c| format!("{:.1}", 100.0 * c as f64 / tot as f64)).collect();

    let mut files: HashMap<&'static str, (Vec<u8>, &'static str)> = HashMap::new();
    files.insert("original.png", (png_bytes(&img)?, "image/png"));
    let (_, ref_name, ref_file, ref_mime, ref_view) = codec;
    if ref_view != ref_file {
        // the browser cannot show this format: also keep a PNG of the decoded reference
        files.insert(ref_view, (png_bytes(&jdec)?, "image/png"));
    }
    files.insert(ref_file, (jb.clone(), ref_mime));
    files.insert("ai.png", (png_bytes(&arg)?, "image/png"));
    files.insert("ai.aiq", (ai.bytes.clone(), "application/octet-stream"));
    files.insert("map.png", (png_bytes(&mode_map(&img, &ai))?, "image/png"));
    let strengths: Vec<String> = cfg.set.modes.iter().map(|m| format!("{}", m.scale)).collect();

    let json = format!(
        concat!(
            "{{\"id\":{id},\"w\":{w},\"h\":{h},\"mp\":{mp:.2},\"upload_bytes\":{ub},\"mode\":\"{mode}\",",
            "\"ref\":{{\"id\":\"{rid}\",\"name\":\"{rname}\",\"file\":\"{rfile}\",\"view\":\"{rview}\"}},",
            "\"jpeg\":{{\"q\":{jq},\"bytes\":{jbytes},\"ssim\":{jssim:.5},\"psnr\":{jpsnr:.3},\"ms\":{jms:.1}}},",
            "\"ai\":{{\"q\":{aq},\"bytes\":{abytes},\"ssim\":{assim:.5},\"psnr\":{apsnr:.3},\"ms\":{ams:.1},\"search_steps\":{steps}}},",
            "\"strengths\":[{strengths}],\"share\":[{share}],\"total_ms\":{tms:.0}}}"
        ),
        id = id,
        w = img.width(),
        h = img.height(),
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
    Ok((json, Job { files }))
}
