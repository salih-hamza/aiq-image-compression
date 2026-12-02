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

/// The archived results website (docs/archive/site), compiled in and served under /results/.
const SITE: &[(&str, &[u8], &str)] = &[
    ("index.html", include_bytes!("../docs/archive/site/index.html"), "text/html; charset=utf-8"),
    ("idea.html", include_bytes!("../docs/archive/site/idea.html"), "text/html; charset=utf-8"),
    ("learn.html", include_bytes!("../docs/archive/site/learn.html"), "text/html; charset=utf-8"),
    ("nasil-calisir.html", include_bytes!("../docs/nasil-calisir.html"), "text/html; charset=utf-8"),
    ("site.css", include_bytes!("../docs/archive/site/site.css"), "text/css; charset=utf-8"),
    ("fonts/sans-latin.woff2", include_bytes!("../docs/archive/site/fonts/sans-latin.woff2"), "font/woff2"),
    ("fonts/sans-latin-ext.woff2", include_bytes!("../docs/archive/site/fonts/sans-latin-ext.woff2"), "font/woff2"),
    ("fonts/serif-latin.woff2", include_bytes!("../docs/archive/site/fonts/serif-latin.woff2"), "font/woff2"),
    ("fonts/serif-latin-ext.woff2", include_bytes!("../docs/archive/site/fonts/serif-latin-ext.woff2"), "font/woff2"),
    ("results.js", include_bytes!("../docs/archive/site/results.js"), "application/javascript; charset=utf-8"),
    ("v05.js", include_bytes!("../docs/archive/site/v05.js"), "application/javascript; charset=utf-8"),
    ("jxl.js", include_bytes!("../docs/archive/site/jxl.js"), "application/javascript; charset=utf-8"),
    ("final.js", include_bytes!("../docs/archive/site/final.js"), "application/javascript; charset=utf-8"),
    ("pics/pics.js", include_bytes!("../docs/archive/site/pics/pics.js"), "application/javascript; charset=utf-8"),
    ("pics/kodim03_orig.png", include_bytes!("../docs/archive/site/pics/kodim03_orig.png"), "image/png"),
    ("pics/kodim03_jpeg.png", include_bytes!("../docs/archive/site/pics/kodim03_jpeg.png"), "image/png"),
    ("pics/kodim03_ai_same_quality.png", include_bytes!("../docs/archive/site/pics/kodim03_ai_same_quality.png"), "image/png"),
    ("pics/kodim03_ai_same_size.png", include_bytes!("../docs/archive/site/pics/kodim03_ai_same_size.png"), "image/png"),
    ("pics/kodim23_orig.png", include_bytes!("../docs/archive/site/pics/kodim23_orig.png"), "image/png"),
    ("pics/kodim23_jpeg.png", include_bytes!("../docs/archive/site/pics/kodim23_jpeg.png"), "image/png"),
    ("pics/kodim23_ai_same_quality.png", include_bytes!("../docs/archive/site/pics/kodim23_ai_same_quality.png"), "image/png"),
    ("pics/kodim23_ai_same_size.png", include_bytes!("../docs/archive/site/pics/kodim23_ai_same_size.png"), "image/png"),
];
/// Sample photos (Kodak, free to use) so the app can be tried without one's own photo.
const SAMPLES: &[(&str, &[u8])] = &[
    ("kodim06.png", include_bytes!("../app/samples/kodim06.png")),
    ("kodim14.png", include_bytes!("../app/samples/kodim14.png")),
    ("kodim16.png", include_bytes!("../app/samples/kodim16.png")),
    ("kodim22.png", include_bytes!("../app/samples/kodim22.png")),
    ("kodim24.png", include_bytes!("../app/samples/kodim24.png")),
];
/// A sample photo: one of the built-in Kodak ones, or a large one from a samples folder.
pub struct Sample {
    pub name: String,
    /// None = built in (SAMPLES)
    pub path: Option<std::path::PathBuf>,
}

impl Sample {
    pub fn bytes(&self) -> Result<Vec<u8>, String> {
        match &self.path {
            Some(p) => std::fs::read(p).map_err(|e| e.to_string()),
            None => SAMPLES.iter().find(|(n, _)| *n == self.name).map(|(_, b)| b.to_vec()).ok_or_else(|| "not found".to_string()),
        }
    }
}

/// Folders searched for the large sample photos (4K, see samples/README.md): `samples` next
/// to the program (installers put them there), then the user's app data folder
/// (%LOCALAPPDATA%\AIQ\samples on Windows, ~/.local/share/aiq/samples elsewhere).
pub fn sample_dirs() -> Vec<std::path::PathBuf> {
    let mut v = Vec::new();
    if let Some(d) = std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.to_path_buf())) {
        v.push(d.join("samples"));
        // macOS app bundle: AIQ.app/Contents/MacOS/aiq -> Contents/Resources/samples
        v.push(d.join("../Resources/samples"));
    }
    if let Ok(l) = std::env::var("LOCALAPPDATA") {
        v.push(std::path::PathBuf::from(l).join("AIQ").join("samples"));
    } else if let Ok(x) = std::env::var("XDG_DATA_HOME") {
        v.push(std::path::PathBuf::from(x).join("aiq").join("samples"));
    } else if let Ok(h) = std::env::var("HOME") {
        v.push(std::path::PathBuf::from(h).join(".local/share/aiq/samples"));
    }
    v.push(std::path::PathBuf::from("samples"));
    v
}

/// The large sample photos (first folder of `sample_dirs` that has any), then the built-in ones.
pub fn all_samples() -> Vec<Sample> {
    let mut big: Vec<Sample> = Vec::new();
    for d in sample_dirs() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            let ext = p.extension().and_then(|x| x.to_str()).unwrap_or("").to_ascii_lowercase();
            if matches!(ext.as_str(), "jpg" | "jpeg" | "png") && p.is_file() {
                if let Some(n) = p.file_name().and_then(|n| n.to_str()) {
                    big.push(Sample { name: n.to_string(), path: Some(p.clone()) });
                }
            }
        }
        if !big.is_empty() {
            break;
        }
    }
    big.sort_by(|a, b| a.name.cmp(&b.name));
    big.extend(SAMPLES.iter().map(|(n, _)| Sample { name: n.to_string(), path: None }));
    big
}

/// A small RGB preview (112 px high) of a sample photo (EXIF-upright).
pub fn sample_thumb_rgb(s: &Sample) -> Result<RgbImage, String> {
    let img = crate::decode_upright(&s.bytes()?)?;
    Ok(image::DynamicImage::ImageRgb8(img).thumbnail(10_000, 112).to_rgb8())
}

/// A small JPEG preview (112 px high) of a sample, made once and kept.
pub fn sample_thumb(s: &Sample) -> Result<Vec<u8>, String> {
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<String, Vec<u8>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(t) = cache.lock().unwrap().get(&s.name) {
        return Ok(t.clone());
    }
    let th = sample_thumb_rgb(s)?;
    let t = crate::jpeg_encode(&th, 85)?;
    cache.lock().unwrap().insert(s.name.clone(), t.clone());
    Ok(t)
}

/// %XX escapes in a URL path segment (sample file names may contain spaces).
fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

const MAX_UPLOAD: usize = 80 << 20; // 80 MB
/// Results whose previews stay downloadable. Only the one on screen is really needed; every
/// change of quality/mode is recomputed (a 12-megapixel job holds ~75 MB of previews).
const KEEP_JOBS: usize = 3;

#[derive(Clone)]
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
    /// 32x32 blocks and MED DC prediction (AIQ6 files)
    pub big32: bool,
    pub dcmed: bool,
    /// edge-preserving filter in the decoder (AIQ6)
    pub epf: bool,
    /// gradient restoration in the decoder (AIQ6)
    pub grad: bool,
    /// finer DC steps for 16x16/32x32 blocks (AIQ6)
    pub dcfine: bool,
    /// full-resolution 4:4:4 chroma (AIQ6 feature bit 2)
    pub full_chroma: bool,
    /// XYB colour space (AIQ6 feature bit 3)
    pub xyb: bool,
    /// chroma-from-luma (AIQ6 feature bit 4)
    pub cfl: bool,
    /// strip height (AIQ4/AIQ6; 0 = whole planes)
    pub strip: usize,
    /// open the app in the default browser once the server is up
    pub open_browser: bool,
}

/// A command for a helper program that opens no console window of its own (on Windows a
/// console program started from the windowed desktop app would flash a black window).
pub fn quiet(program: impl AsRef<std::ffi::OsStr>) -> std::process::Command {
    #[allow(unused_mut)]
    let mut c = std::process::Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        c.creation_flags(CREATE_NO_WINDOW);
    }
    c
}

fn open_in_browser(url: &str) {
    #[cfg(target_os = "windows")]
    let r = quiet("cmd").args(["/C", "start", "", url]).spawn();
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

/// Colour scale of the 8 strengths, fine (blue) -> coarse (purple); same as gui::SHADES,
/// app/index.html and the `demo` command.
pub const RAMP: [[u8; 3]; 8] = [
    [0x28, 0x6e, 0xff], [0x28, 0xbe, 0xe6], [0x28, 0xc8, 0x50], [0xa0, 0xd7, 0x28],
    [0xfa, 0xd2, 0x1e], [0xfa, 0x8c, 0x1e], [0xeb, 0x32, 0x28], [0xaa, 0x28, 0xa0],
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

/// True when the browser shows this PNG exactly as the codec saw it, so it can be served as it
/// is instead of being re-encoded (seconds on 20 MP): 8-bit RGB, and none of the chunks that make
/// a browser draw it differently (tRNS transparency, iCCP/gAMA/cHRM/cICP colour management, acTL
/// animation). The chunks that matter all come before the first IDAT.
fn png_shows_as_decoded(b: &[u8]) -> bool {
    if b.len() < 33 || !b.starts_with(b"\x89PNG\r\n\x1a\n") || &b[12..16] != b"IHDR" || b[24] != 8 || b[25] != 2 {
        return false;
    }
    let mut p = 8usize;
    while p + 8 <= b.len() {
        let len = u32::from_be_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]) as usize;
        let kind = &b[p + 4..p + 8];
        match kind {
            b"IDAT" => return true,
            b"tRNS" | b"iCCP" | b"gAMA" | b"cHRM" | b"cICP" | b"acTL" => return false,
            _ => {}
        }
        // length + type + data + CRC
        p = match p.checked_add(12).and_then(|v| v.checked_add(len)) {
            Some(v) => v,
            None => return false,
        };
    }
    false
}

/// Colour map of the AI's per-block strengths over a grey copy of the photo.
pub fn mode_map(img: &RgbImage, e: &Encoded) -> RgbImage {
    mode_map_with(img, e, true)
}

/// `photo` = false: the strength colours alone, without the photo behind them.
pub fn mode_map_with(img: &RgbImage, e: &Encoded, photo: bool) -> RgbImage {
    let (w, h) = (img.width(), img.height());
    let bw = (w as usize + 7) / 8;
    let mut m = RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let mi = e.luma_modes[(y as usize / 8) * bw + x as usize / 8] as usize;
            let c = RAMP[mi.min(7)];
            if !photo {
                m.put_pixel(x, y, Rgb(c));
                continue;
            }
            let p = img.get_pixel(x, y);
            let g = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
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
        Some(p) if p == "v3" => Mlp::builtin_v3(),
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
    println!("  model: {}", cfg.model.as_deref().unwrap_or("built-in (aiq_v5)"));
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
                    // the large sample photos (samples folder) first, then the built-in Kodak ones
                    let list: Vec<String> = all_samples().iter().map(|s| format!("{{\"name\":{:?},\"big\":{}}}", s.name, s.path.is_some())).collect();
                    Ok(json_resp(format!("[{}]", list.join(",")), 200))
                }
                (Method::Get, p) if p.starts_with("/samples/") => {
                    let name = percent_decode(&p["/samples/".len()..]);
                    // only names from the list (no paths)
                    let s = all_samples().into_iter().find(|s| s.name == name).ok_or("not found")?;
                    if q_has(&url, "thumb") {
                        let t = sample_thumb(&s)?;
                        return Ok(Response::from_data(t).with_header(Header::from_bytes(&b"Content-Type"[..], &b"image/jpeg"[..]).unwrap()));
                    }
                    let bytes = s.bytes()?;
                    let ct = if name.to_ascii_lowercase().ends_with(".png") { "image/png" } else { "image/jpeg" };
                    Ok(Response::from_data(bytes).with_header(Header::from_bytes(&b"Content-Type"[..], ct.as_bytes()).unwrap()))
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
                    // what "same quality" means: equal SSIM (default) or equal PSNR
                    let qm = if q.get("metric").map(String::as_str) == Some("psnr") { "psnr" } else { "ssim" };
                    let full_chroma = match q.get("chroma").map(String::as_str) {
                        Some("444") => true,
                        Some("420") => false,
                        _ => cfg.full_chroma,
                    };
                    let mut req_cfg = cfg.clone();
                    req_cfg.full_chroma = full_chroma;
                    // how hard to search: oneshot (default: the sample search + one encode),
                    // fast (rounds on the sample, no correction) or exact (until the answer is
                    // exact); exact=1 and the old mode=fast are still understood
                    let speed = if q.get("exact").is_some_and(|v| v == "1") {
                        "exact"
                    } else if mode == "fast" {
                        "fast"
                    } else {
                        match q.get("speed").map(String::as_str) {
                            Some("fast") => "fast",
                            Some("exact") => "exact",
                            _ => "oneshot",
                        }
                    };
                    // same photo, same mode and reference as last time: start the search next
                    // to the previous answer, shifted by the change of the JPEG quality
                    let key = {
                        use std::hash::{Hash, Hasher};
                        let mut h = std::collections::hash_map::DefaultHasher::new();
                        body.hash(&mut h);
                        mode.hash(&mut h);
                        refc.hash(&mut h);
                        qm.hash(&mut h);
                        speed.hash(&mut h);
                        full_chroma.hash(&mut h);
                        h.finish()
                    };
                    let guess = match last_answer {
                        Some((k, pjq, paq)) if k == key => Some((paq as i32 + jq as i32 - pjq as i32).clamp(1, 100) as u8),
                        _ => None,
                    };
                    let (json, job, aq) = compress(&body, jq, &mode, &refc, qm, speed, &strat, &req_cfg, next_id, guess)?;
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
    url.split_once('?')
        .is_some_and(|(_, q)| q.split('&').any(|kv| kv.split('=').next() == Some(key)))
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
    let mut v = vec![("jpeg", "JPEG", "reference.jpg", "image/jpeg", "reference.jpg")];
    // LOCAL ONLY (not in the public repo): JPEG XL through the official libjxl tools
    if jxl_bin().is_some() {
        v.push(("jxl", "JPEG XL", "reference.jxl", "image/jxl", "reference_view.png"));
    }
    v
}

/// Folder with cjxl/djxl: AIQ_JXL_BIN, bundled `jxl/` next to the executable (including
/// macOS AIQ.app/Contents/Resources/jxl), Homebrew / system paths, PATH, or the local
/// Windows tools folder.
pub fn jxl_bin() -> Option<std::path::PathBuf> {
    let (enc, dec) = if cfg!(windows) { ("cjxl.exe", "djxl.exe") } else { ("cjxl", "djxl") };
    let has_tools = |d: &std::path::Path| d.join(enc).is_file() && d.join(dec).is_file();
    let mut dirs: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(env) = std::env::var("AIQ_JXL_BIN") {
        if !env.is_empty() {
            dirs.push(std::path::PathBuf::from(env));
        }
    }
    if let Some(d) = std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.to_path_buf())) {
        dirs.push(d.join("jxl"));
        dirs.push(d.clone());
        dirs.push(d.join("../Resources/jxl"));
        dirs.push(d.join("../Resources"));
    }
    if !cfg!(windows) {
        dirs.push(std::path::PathBuf::from("/opt/homebrew/bin"));
        dirs.push(std::path::PathBuf::from("/usr/local/bin"));
        dirs.push(std::path::PathBuf::from("/usr/bin"));
    }
    if let Some(path_os) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&path_os));
    }
    if cfg!(windows) {
        if let Ok(home) = std::env::var("USERPROFILE") {
            dirs.push(
                std::path::PathBuf::from(home)
                    .join("Desktop/Image Processing/data/tools/libjxl/bin2/x64-windows-static/bin"),
            );
        }
    }
    dirs.into_iter().find(|d| has_tools(d))
}

/// LOCAL ONLY: JPEG XL at cjxl quality q (effort 7); with `decode` also decoded with djxl.
/// Returns (file, encode ms, decoded image).
fn jxl_encode(img: &RgbImage, q: u8, decode: bool) -> Result<(Vec<u8>, f64, Option<RgbImage>), String> {
    use std::process::Stdio;
    use std::sync::atomic::{AtomicU64, Ordering};
    // a fresh name per call: one request may run the tool twice (full photo, probe mosaic)
    static CALL: AtomicU64 = AtomicU64::new(0);
    let bin = jxl_bin().ok_or("JPEG XL tools not found")?;
    let stem = std::env::temp_dir().join(format!("aiqapp_{}_{}_{}", std::process::id(), CALL.fetch_add(1, Ordering::Relaxed), q));
    let (src, jxl, dec) = (stem.with_extension("src.png"), stem.with_extension("jxl"), stem.with_extension("dec.png"));
    let cleanup = || {
        for f in [&src, &jxl, &dec] {
            let _ = std::fs::remove_file(f);
        }
    };
    img.save(&src).map_err(|e| e.to_string())?;
    let t = Instant::now();
    let ok = quiet(bin.join("cjxl")).arg(&src).arg(&jxl).args(["-q", &q.to_string(), "-e", "7"])
        .stdout(Stdio::null()).stderr(Stdio::null()).status().map_err(|e| format!("cjxl: {e}"))?.success();
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    if !ok {
        cleanup();
        return Err("cjxl failed".into());
    }
    let decoded = if decode {
        let ok = quiet(bin.join("djxl")).arg(&jxl).arg(&dec)
            .stdout(Stdio::null()).stderr(Stdio::null()).status().map_err(|e| format!("djxl: {e}"))?.success();
        if !ok {
            cleanup();
            return Err("djxl failed".into());
        }
        Some(image::open(&dec).map_err(|e| e.to_string())?.to_rgb8())
    } else {
        None
    };
    let file = std::fs::read(&jxl).map_err(|e| e.to_string());
    cleanup();
    Ok((file?, ms, decoded))
}

/// LOCAL ONLY: JPEG XL reference (encoded and decoded).
fn jxl_reference(img: &RgbImage, q: u8) -> Result<RefOut, String> {
    let (file, ms, decoded) = jxl_encode(img, q, true)?;
    Ok(RefOut { file, decoded: decoded.ok_or("djxl gave no image")?, ms })
}

/// Only the reference's file (no decoding): what "same size" needs on the probe mosaic.
fn reference_file(id: &str, img: &RgbImage, q: u8) -> Result<Vec<u8>, String> {
    match id {
        "jpeg" => crate::jpeg_encode(img, q),
        "jxl" => Ok(jxl_encode(img, q, false)?.0),
        _ => Err(format!("unknown reference codec '{id}'")),
    }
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
        "jxl" => jxl_reference(img, q),
        _ => Err(format!("unknown reference codec '{id}'")),
    }
}

// Starting points for the probe search: for every reference quality (index) the AIQ setting
// whose AVERAGE quality equals the reference's, read off the measured mean curves (JPEG: CLIC
// 2020 valid, 102 photos; JPEG XL: Kodak, 24 photos; AIQ v0.7 with gradient restoration and fine
// DC, work\v07d_*.json). Single photos differ from the
// average by up to ~15 settings, so these only seed the search (or, in the hidden "table" test
// mode, are used as they are). JPEG XL rows are local only (not for the public repository).
/// JPEG vs AIQ by SSIM: index = reference quality, value = AIQ setting
const CAL_JPEG_SSIM: [u8; 101] = [1, 12, 12, 12, 12, 12, 15, 17, 20, 22, 26, 27, 29, 31, 33, 35, 37, 39, 41, 43, 46, 47, 48, 50, 51, 53, 54, 55, 56, 58, 59, 59, 60, 61, 62, 63, 63, 64, 65, 66, 66, 67, 67, 68, 68, 69, 69, 69, 70, 70, 71, 71, 71, 72, 72, 73, 73, 74, 74, 75, 75, 76, 76, 76, 77, 77, 78, 78, 79, 79, 79, 80, 80, 81, 81, 81, 82, 83, 83, 83, 84, 84, 85, 85, 86, 87, 87, 87, 88, 89, 89, 90, 91, 91, 92, 93, 94, 95, 96, 100, 100];
/// JPEG vs AIQ by PSNR: index = reference quality, value = AIQ setting
const CAL_JPEG_PSNR: [u8; 101] = [1, 10, 10, 10, 10, 10, 13, 16, 18, 21, 25, 26, 28, 30, 31, 34, 36, 38, 40, 43, 45, 47, 48, 49, 51, 52, 54, 55, 56, 58, 59, 60, 61, 61, 62, 63, 64, 65, 65, 66, 67, 67, 68, 68, 68, 69, 69, 70, 70, 71, 71, 71, 72, 72, 73, 73, 74, 74, 75, 75, 76, 76, 76, 77, 77, 77, 78, 78, 79, 79, 80, 80, 81, 81, 82, 82, 83, 83, 84, 84, 85, 85, 86, 86, 87, 87, 88, 88, 89, 90, 90, 91, 92, 92, 93, 94, 95, 95, 96, 97, 97];
/// JXL vs AIQ by SSIM: index = reference quality, value = AIQ setting
const CAL_JXL_SSIM: [u8; 101] = [1, 24, 24, 24, 24, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 38, 39, 40, 41, 42, 44, 45, 46, 47, 48, 49, 50, 51, 51, 52, 52, 53, 53, 54, 54, 55, 55, 56, 56, 57, 57, 57, 58, 59, 59, 60, 60, 61, 61, 62, 62, 63, 64, 64, 65, 66, 66, 67, 67, 68, 69, 69, 70, 71, 71, 72, 73, 74, 75, 76, 76, 77, 78, 79, 79, 80, 81, 82, 83, 83, 84, 85, 86, 87, 87, 88, 89, 89, 90, 91, 92, 93, 94, 94, 95, 96, 98, 98];
/// JXL vs AIQ by PSNR: index = reference quality, value = AIQ setting
const CAL_JXL_PSNR: [u8; 101] = [1, 25, 25, 25, 25, 25, 25, 26, 26, 27, 28, 28, 29, 30, 30, 31, 33, 35, 38, 40, 43, 44, 45, 47, 48, 50, 51, 52, 52, 53, 54, 55, 55, 56, 56, 57, 57, 57, 58, 58, 59, 59, 60, 60, 61, 61, 62, 62, 63, 64, 64, 65, 65, 66, 66, 67, 67, 68, 69, 69, 70, 71, 71, 72, 72, 73, 74, 75, 76, 76, 77, 78, 78, 79, 79, 80, 81, 82, 82, 83, 84, 84, 85, 86, 87, 87, 88, 89, 90, 90, 91, 92, 93, 93, 94, 95, 96, 97, 100, 100, 100];

/// Starting setting for the probe search (see the CAL_ tables); None for other reference codecs.
fn calibrated(refc: &str, by_psnr: bool, jq: u8) -> Option<u8> {
    let t = match (refc, by_psnr) {
        ("jpeg", false) => &CAL_JPEG_SSIM,
        ("jpeg", true) => &CAL_JPEG_PSNR,
        ("jxl", false) => &CAL_JXL_SSIM,
        ("jxl", true) => &CAL_JXL_PSNR,
        _ => return None,
    };
    Some(t[jq.min(100) as usize])
}

/// Probe sampling, see `probe_tiles`: tile side (AIQ_PROBE_TILE, multiple of 64), share of the
/// photo (AIQ_PROBE_SHARE), most tiles (AIQ_PROBE_MAX). Environment overrides are for tests.
fn probe_cfg() -> (u32, f64, u32) {
    static C: std::sync::OnceLock<(u32, f64, u32)> = std::sync::OnceLock::new();
    *C.get_or_init(|| {
        let get = |k: &str| std::env::var(k).ok();
        // multiples of 64: a tile then starts on the chroma planes' 32x32 block grid too
        let t = get("AIQ_PROBE_TILE").and_then(|v| v.parse::<u32>().ok()).unwrap_or(PROBE_TILE).clamp(64, 512) / 64 * 64;
        let s = get("AIQ_PROBE_SHARE").and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite()).unwrap_or(PROBE_SHARE).clamp(0.01, 0.3);
        let m = get("AIQ_PROBE_MAX").and_then(|v| v.parse::<u32>().ok()).unwrap_or(PROBE_MAX).clamp(6, 400);
        (t, s, m)
    })
}
// Chosen by measuring against the full search (20 cases: 6 CLIC photos + a 20 MP photo, JPEG and
// JPEG XL references): many small tiles sample a photo far better than a few big ones. 128 px at
// 20 %: 15/20 settings identical, the rest one setting higher, never below the target; 256 px
// at 8 %: 6/20 identical, 10/20 below the target, up to 5 settings off.
const PROBE_TILE: u32 = 128;
const PROBE_SHARE: f64 = 0.20;
const PROBE_MAX: u32 = 400;
/// Below this many pixels the full search is cheap (well under a second) and exact: no probes.
const PROBE_MIN_PX: f64 = 1.5e6;

/// "Same quality" with the probe search: after the single full encode the true quality is known;
/// when it misses the target, one corrected encode (AIQ_PROBE_FIX=0 turns this off for tests).
fn probe_fix() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("AIQ_PROBE_FIX").map_or(true, |v| v != "0"))
}

/// Tiles for the probe search on a large photo: a cols x rows grid of squares spread evenly over
/// the photo (see `probe_cfg`: share, side, most tiles; at least 6), each aligned to 64 pixels
/// so the codec's block grid falls the same way as in the full photo (luma 32x32 blocks and the
/// half-resolution chroma planes' 32x32 blocks). None below PROBE_MIN_PX (1.5 MP) or when even 6
/// tiles would cover more than 30 % of the photo: there the full search is cheap anyway.
/// Returns the tiles' top-left corners (row by row), the number of columns and the tile side.
fn probe_tiles(w: u32, h: u32) -> Option<(Vec<(u32, u32)>, u32, u32)> {
    let (tile, share, most) = probe_cfg();
    let area = w as f64 * h as f64;
    if w < 2 * tile || h < 2 * tile || area < PROBE_MIN_PX {
        return None;
    }
    let tt = (tile * tile) as f64;
    // never more than 30 % of the photo
    let cap = (0.3 * area / tt).floor() as u32;
    let k = ((area * share) / tt).round().clamp(6.0, most as f64) as u32;
    let k = k.min(cap);
    if k < 6 {
        return None;
    }
    let cols = ((k as f64 * w as f64 / h as f64).sqrt().round() as u32).clamp(1, k);
    let mut rows = k.div_ceil(cols);
    while rows > 1 && cols * rows > cap {
        rows -= 1;
    }
    if cols * rows > cap {
        return None;
    }
    let mut t = Vec::with_capacity((cols * rows) as usize);
    for r in 0..rows {
        for c in 0..cols {
            let cx = ((2 * c + 1) as u64 * w as u64 / (2 * cols) as u64) as u32;
            let cy = ((2 * r + 1) as u64 * h as u64 / (2 * rows) as u64) as u32;
            let x = cx.saturating_sub(tile / 2).min(w - tile) / 64 * 64;
            let y = cy.saturating_sub(tile / 2).min(h - tile) / 64 * 64;
            t.push((x, y));
        }
    }
    Some((t, cols, tile))
}

/// The tiles side by side in the same cols x rows layout (no empty slots).
fn mosaic(img: &RgbImage, tiles: &[(u32, u32)], cols: u32, tile: u32) -> RgbImage {
    let rows = (tiles.len() as u32).div_ceil(cols);
    let mut m = RgbImage::new(cols * tile, rows * tile);
    let (sw, row) = (img.width() as usize * 3, tile as usize * 3);
    let mw = m.width() as usize * 3;
    let (src, dst) = (img.as_raw(), &mut *m);
    for (i, &(x, y)) in tiles.iter().enumerate() {
        let (ox, oy) = ((i as u32 % cols) * tile, (i as u32 / cols) * tile);
        for yy in 0..tile as usize {
            let s = (y as usize + yy) * sw + x as usize * 3;
            let d = (oy as usize + yy) * mw + ox as usize * 3;
            dst[d..d + row].copy_from_slice(&src[s..s + row]);
        }
    }
    m
}

/// How many settings one search round tries at the same time (AIQ_SEARCH_WIDTH overrides).
fn search_width() -> usize {
    static W: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *W.get_or_init(|| {
        std::env::var("AIQ_SEARCH_WIDTH")
            .ok()
            .and_then(|v| v.parse().ok())
            // 3: every try costs CPU time and one encode already keeps several threads busy,
            // so wider rounds only added tries (measured on 20 MP: 17 tries instead of 10, no faster)
            .unwrap_or(3)
            .clamp(1, 16)
    })
}

/// Finds the smallest q in 1..=100 for which `probe(q).0` holds (`largest` = false: false
/// below some q and true from there on), or the largest such q (`largest` = true: true up
/// to some q), and returns it with its payload. Every round tries 3 qualities at once (in
/// parallel: one encode keeps only ~3 of the CPU's threads busy), which cuts the range to
/// a quarter, so ~4 rounds instead of the 7 steps of a binary search. With a guess (the
/// answer for the same photo at the previous slider position) the first round tries the
/// guess and its two neighbours, usually the only round needed. Same answer as a binary
/// search whenever the test really is monotone in q. Also returns the number of tries.
/// (Used for "same size"; "same quality" uses `fast_match`.)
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
    // tries per round: enough to keep every core busy (each encode itself uses ~1-2 threads)
    let width = search_width() as i32;
    let mut first = guess.map(|g| {
        let t = if largest { 101 - g.clamp(1, 100) as i32 } else { g.clamp(1, 100) as i32 };
        let r = (width - 1) / 2;
        (t - r..=t + r).collect::<Vec<i32>>()
    });
    while lo <= hi {
        let mut pts: Vec<i32> = match first.take() {
            Some(p) => p,
            None if hi - lo < width => (lo..=hi).collect(),
            None => (1..=width).map(|i| lo + (hi - lo) * i / (width + 1)).collect(),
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

/// Result of `fast_match`.
struct Match {
    /// the smallest tried setting that reaches the target (else the tried one closest to it)
    q: u8,
    /// its encode and encode time
    enc: Encoded,
    ms: f64,
    tries: usize,
    /// `q` when it is known to be the smallest setting that reaches the target, otherwise the
    /// setting interpolated from the tries (inside the open bracket)
    estimate: u8,
    /// how much the measure rises per setting near the answer (> 0; None when unknown)
    slope: Option<f64>,
}

/// "Same quality" search: rounds of tries in parallel (`search_width`, 3). Round 1 tries
/// `first` (the previous answer and its neighbours, or a spread around a calibrated start);
/// without it three settings spread from a bit below `jq` up to 100. The measured quality
/// (`measure`, SSIM in dB or PSNR, rising with q) gives an interpolated setting for `target`;
/// the next round tries it and its neighbours, up to `rounds` more rounds. Stops early once the
/// exact answer is known (a setting that reaches the target right above one that does not), or,
/// with `stop_at_bracket`, as soon as tries lie on both sides of the target (the caller then
/// uses the interpolated `estimate`).
fn fast_match(
    jq: u8,
    first: Option<Vec<u8>>,
    enc: &(dyn Fn(u8) -> Encoded + Sync),
    measure: &(dyn Fn(&Encoded) -> f64 + Sync),
    target: f64,
    rounds: usize,
    stop_at_bracket: bool,
) -> Match {
    use rayon::prelude::*;
    let cq = |v: i32| v.clamp(1, 100) as u8;
    let mut tried: Vec<(u8, f64)> = Vec::new();
    let mut pass: Option<(u8, Encoded, f64)> = None; // smallest q reaching the target
    let mut fail: Option<(u8, Encoded, f64, f64)> = None; // closest below the target (value last)
    let mut round = |qs: Vec<u8>, tried: &mut Vec<(u8, f64)>| {
        let mut qs: Vec<u8> = qs.into_iter().filter(|q| !tried.iter().any(|t| t.0 == *q)).collect();
        qs.sort();
        qs.dedup();
        let res: Vec<(u8, Encoded, f64, f64)> = qs
            .par_iter()
            .map(|&q| {
                let t = Instant::now();
                let e = enc(q);
                let ms = t.elapsed().as_secs_f64() * 1000.0;
                let v = measure(&e);
                (q, e, ms, v)
            })
            .collect();
        for (q, e, ms, v) in res {
            tried.push((q, v));
            if v >= target {
                if pass.as_ref().map_or(true, |p| q < p.0) {
                    pass = Some((q, e, ms));
                }
            } else if fail.as_ref().map_or(true, |f| v > f.3) {
                fail = Some((q, e, ms, v));
            }
        }
        tried.sort_by_key(|t| t.0);
    };
    // exact when the smallest passing q has its lower neighbour tried and failing (or is 1)
    let exact = |tried: &[(u8, f64)]| {
        let p = tried.iter().find(|t| t.1 >= target);
        p.is_some_and(|p| p.0 == 1 || tried.iter().any(|t| t.0 == p.0 - 1 && t.1 < target))
    };
    // as many tries per round as keep the cores busy (3 on a small CPU, up to 8)
    let width = search_width() as i32;
    let first = first.unwrap_or_else(|| {
        let lo = jq as i32 - 8;
        (0..width).map(|k| cq(lo + (100 - lo) * k / width)).collect()
    });
    round(first, &mut tried);
    // interpolate (or extrapolate) the setting that hits the target
    let estimate = |tried: &[(u8, f64)]| -> i32 {
        let i = tried.iter().position(|t| t.1 >= target);
        let (a, b) = match i {
            Some(0) => (0, 1.min(tried.len() - 1)),
            Some(i) => (i - 1, i),
            None => (tried.len().saturating_sub(2), tried.len() - 1),
        };
        if tried.len() >= 2 && tried[b].1 > tried[a].1 {
            let (qa, va, qb, vb) = (tried[a].0 as f64, tried[a].1, tried[b].0 as f64, tried[b].1);
            (qa + (target - va) * (qb - qa) / (vb - va)).round() as i32
        } else if i.is_some() {
            tried[0].0 as i32 - 4
        } else {
            tried[tried.len() - 1].0 as i32 + 4
        }
    };
    // the open bracket: above the highest failing q, below the lowest passing q
    let bracket = |tried: &[(u8, f64)]| {
        let lo = tried.iter().filter(|t| t.1 < target).map(|t| t.0 as i32).max().unwrap_or(0);
        let hi = tried.iter().filter(|t| t.1 >= target).map(|t| t.0 as i32).min().unwrap_or(101);
        (lo, hi)
    };
    // up to `rounds` more rounds (fast: 2; exact same quality: until exact), each narrowing
    // the bracket (last failing q, first passing q)
    for _ in 0..rounds {
        let (lo, hi) = bracket(&tried);
        if exact(&tried) || (stop_at_bracket && lo > 0 && hi < 101) {
            break;
        }
        let est = estimate(&tried);
        let inside = |q: i32| q > lo && q < hi && (1..=100).contains(&q);
        // the estimate and its neighbours, filled up with evenly spread points of the bracket
        let r = (width - 1) / 2;
        let mut c: Vec<i32> = (0..=2 * r).map(|d| est + if d % 2 == 0 { d / 2 } else { -(d + 1) / 2 }).filter(|&q| inside(q)).collect();
        for k in 1..=width {
            if c.len() as i32 >= width {
                break;
            }
            let q = lo + (hi - lo) * k / (width + 1);
            if inside(q) && !c.contains(&q) {
                c.push(q);
            }
        }
        if c.is_empty() {
            break;
        }
        round(c.into_iter().map(cq).collect(), &mut tried);
    }
    let n = tried.len();
    let is_exact = exact(&tried);
    let (lo, hi) = bracket(&tried);
    let (q, e, ms) = match (pass, fail) {
        (Some(p), _) => p,
        (None, Some((q, e, ms, _))) => (q, e, ms),
        (None, None) => unreachable!("at least one try"),
    };
    // the estimate for a caller that stops early: interpolated inside the open bracket when tries
    // lie on both sides of the target; without a bracket no extrapolation (it can run far off on
    // noisy neighbours), the tried setting `q` instead
    let estimate = if is_exact || !(lo > 0 && hi < 101) {
        q
    } else {
        estimate(&tried).clamp(lo + 1, (hi - 1).max(lo + 1)).clamp(1, 100) as u8
    };
    // measure per setting near the answer: a least-squares line through the tries within 8
    // settings of it (one adjacent step alone is too irregular: the filter levels are a per-photo
    // choice), else through all tries; None when it does not rise
    let fit = |pts: &[&(u8, f64)]| -> Option<f64> {
        if pts.len() < 2 {
            return None;
        }
        let k = pts.len() as f64;
        let mx = pts.iter().map(|p| p.0 as f64).sum::<f64>() / k;
        let my = pts.iter().map(|p| p.1).sum::<f64>() / k;
        let sxx: f64 = pts.iter().map(|p| (p.0 as f64 - mx).powi(2)).sum();
        let sxy: f64 = pts.iter().map(|p| (p.0 as f64 - mx) * (p.1 - my)).sum();
        (sxx > 0.0 && sxy > 0.0).then(|| sxy / sxx)
    };
    let near: Vec<&(u8, f64)> = tried.iter().filter(|t| (t.0 as i32 - q as i32).abs() <= 8).collect();
    let slope = fit(&near).or_else(|| fit(&tried.iter().collect::<Vec<_>>()));
    Match { q, enc: e, ms, tries: n, estimate, slope }
}

/// Everything one comparison gives (the web app's /api/compress and the desktop window).
pub struct Compared {
    pub img: RgbImage,
    /// the reference codec: (id, name, file name, mime type, view file name)
    pub codec: RefCodec,
    pub jq: u8,
    pub ref_file: Vec<u8>,
    pub ref_dec: RgbImage,
    pub ref_ms: f64,
    pub jssim: f64,
    pub jpsnr: f64,
    pub aq: u8,
    pub ai: Encoded,
    pub ai_rgb: RgbImage,
    pub assim: f64,
    pub apsnr: f64,
    /// time of one full AIQ encode (`ms_alone` false: measured next to other tries, an upper bound)
    pub ai_ms: f64,
    pub ms_alone: bool,
    pub steps: usize,
    pub probes: usize,
    pub probe_share: f64,
    pub full_encodes: usize,
    pub one_shot: bool,
    pub same_size: bool,
    pub mode_name: &'static str,
    pub speed_name: &'static str,
    pub metric: &'static str,
    /// share of luma blocks per strength, percent
    pub share: Vec<f64>,
    /// ms for the reference and for the AI search
    pub t_ref: f64,
    pub t_search: f64,
}

impl Compared {
    /// The colour map of the AI's per-block strengths.
    pub fn map(&self) -> RgbImage {
        mode_map(&self.img, &self.ai)
    }
    /// The same map without the photo behind it.
    pub fn map_plain(&self) -> RgbImage {
        mode_map_with(&self.img, &self.ai, false)
    }
    /// Full AIQ encodes (without probes every try was one).
    pub fn fulls(&self) -> usize {
        if self.probes > 0 || self.one_shot { self.full_encodes } else { self.steps }
    }
}

/// Compares the reference codec `refc` at quality `jq` with AIQ: `mode` same_quality /
/// same_size (hidden test modes exact, exact_size, table), `qmetric` ssim / psnr, `speed`
/// oneshot / fast / exact (see compress). `guess`: the AIQ quality found last time.
#[allow(clippy::too_many_arguments)]
pub fn compare(img: RgbImage, jq: u8, mode: &str, refc: &str, qmetric: &str, speed: &str, strat: &Strategy, cfg: &Config, guess: Option<u8>) -> Result<Compared, String> {
    let codec = reference_codecs().into_iter().find(|c| c.0 == refc).ok_or(format!("unknown reference codec '{refc}'"))?;
    if img.width() < 8 || img.height() < 8 || img.width() > 16384 || img.height() > 16384 {
        return Err("image must be between 8 and 16384 pixels per side".into());
    }
    let t_all = Instant::now();
    // hidden test modes "exact" / "exact_size": the full-photo search, for measuring the probes
    let same_size = mode == "same_size" || mode == "exact_size";
    let by_psnr = qmetric == "psnr";
    // Speeds (same quality and same size): "oneshot" = the AIQ quality searched on a small
    // sample (sample_mosaic, ~160 tiles of 64x64) and the whole photo encoded once (stepped
    // only while it misses); "fast" = rounds on a larger mosaic until the target is bracketed,
    // no correction; "exact" = on the mosaic until exact, then corrected on the full photo.
    // One-shot measures SSIM only: by PSNR it runs as "fast".
    let exact_full = mode == "exact" || mode == "exact_size";
    let table_only = mode == "table";
    let oneshot = speed == "oneshot" && !by_psnr && !exact_full && !table_only;
    let fast = speed == "fast" || (speed == "oneshot" && !oneshot && !exact_full && !table_only);
    // reference (JPEG by default), the original's half of SSIM (reused by every try) and,
    // for one-shot, the quality found on the sample (in parallel)
    let ((refo, sref), q_probe) = rayon::join(
        || rayon::join(|| encode_reference(codec.0, &img, jq), || color::ColorSsimRef::new(&img, cfg.full_chroma)),
        || {
            if !oneshot {
                Ok(None)
            } else if same_size {
                probe_q_size(&img, codec.0, jq, cfg, strat)
            } else {
                probe_q(&img, codec.0, jq, cfg, strat)
            }
        },
    );
    let q_probe = q_probe?;
    let RefOut { file: jb, decoded: jdec, ms: jpeg_ms } = refo?;
    if jdec.dimensions() != img.dimensions() {
        return Err("reference codec returned a different image size".into());
    }
    let (jssim, jcssim) = sref.ssim_rgb_pair(&jdec);
    let jpsnr = color::psnr(color::rgb_mse(&img, &jdec));
    let t_ref = t_all.elapsed().as_secs_f64() * 1000.0;

    // AI: search on our quality knob. same_quality = smallest q that reaches the reference's
    // SSIM (or PSNR, qmetric = psnr); same_size = largest q that still fits in its size.
    let enc = |q: u8| encode_app(&img, q, cfg, strat);
    // Modes: same_quality (default) and fast match the reference's quality, same_size its file
    // size. Hidden test modes for measuring the search: "exact" = the full-photo search on every
    // photo, "table" = the calibrated setting with no probing at all.
    let target = if by_psnr { jpsnr } else { color::ssim_db(jssim) };
    // first round of the full-photo search: the previous answer and its neighbours
    let near = |g: u8| -> Vec<u8> { (g as i32 - 1..=g as i32 + 1).map(|v| v.clamp(1, 100) as u8).collect() };
    // Large photos: the search runs on a mosaic of tiles (~20 % of the pixels in 128-pixel
    // squares, each try ~1/5 of a full encode) and the full photo is compressed once (twice when
    // the one correction is needed). Every mode works this way (same quality, fast, same size).
    let tiles = if exact_full || table_only || q_probe.is_some() { None } else { probe_tiles(img.width(), img.height()) };
    let mut probes = 0usize;
    let mut probe_share = 0f64;
    let mut ms_alone = false;
    let mut full_encodes = 0usize;
    let (found, steps) = if let Some(qp) = q_probe {
        // one-shot: one full encode at the sample's answer (more only while it misses)
        let t = Instant::now();
        let (q, e, s, n) = if same_size {
            let (q, e, n) = one_shot_size(&img, jb.len(), qp, cfg, strat);
            (q, e, None, n)
        } else {
            let (q, e, s, n) = one_shot(&img, &sref, (jssim, jcssim), qp, cfg, strat);
            (q, e, Some(s), n)
        };
        full_encodes = n;
        ms_alone = n == 1;
        (Some((q, Some((e, s, t.elapsed().as_secs_f64() * 1000.0 / n as f64)))), n)
    } else if table_only {
        // no probing: the calibrated setting (or the slider's value) as it is
        let q = calibrated(codec.0, by_psnr, jq).unwrap_or(jq);
        let t = Instant::now();
        let e = enc(q);
        ms_alone = true;
        (Some((q, Some((e, None, t.elapsed().as_secs_f64() * 1000.0)))), 1)
    } else if let Some((tl, cols, tile)) = &tiles {
        let mo = mosaic(&img, tl, *cols, *tile);
        probe_share = (mo.width() as f64 * mo.height() as f64) / (img.width() as f64 * img.height() as f64);
        // One search for both goals. The search wants a measure that rises with its setting `s`
        // and the smallest `s` that reaches the target:
        //   same quality: s = q, measure = quality (SSIM in dB or PSNR) >= the reference's;
        //   same size:    s = 101 - q, measure = -ln(bytes) >= -ln(reference bytes), i.e. the
        //                 largest q whose file still fits.
        // On the mosaic the target is the reference's value on the same tiles (the reference is
        // cut from the full photo for quality, encoded on the mosaic itself for size).
        let to_q = |s: u8| if same_size { 101 - s } else { s };
        let msref = (!same_size && !by_psnr).then(|| color::ColorSsimRef::new(&mo, cfg.full_chroma));
        let (mtarget, mc_ref) = if same_size {
            // only the reference's size is needed: no decoding
            (-(reference_file(codec.0, &mo, jq)?.len() as f64).ln(), 0.0)
        } else {
            let mr = mosaic(&jdec, tl, *cols, *tile);
            match &msref {
                Some(r) => {
                    let (my, mc) = r.ssim_rgb_pair(&mr);
                    (color::ssim_db(my), mc)
                }
                None => (color::psnr(color::rgb_mse(&mo, &mr)), 0.0),
            }
        };
        let enc_m = |s: u8| encode_app(&mo, to_q(s), cfg, strat);
        let measure_m = |e: &Encoded| -> f64 {
            if same_size {
                -(e.bytes.len() as f64).ln()
            } else if let Some(r) = &msref {
                let (sy, sc) = planes_pair(r, &e);
                color::ColorSsimRef::match_db(sy, sc, mc_ref)
            } else {
                color::psnr(color::rgb_mse(&mo, &e.to_rgb()))
            }
        };
        // start: the previous answer for this photo, else a spread around the calibrated setting
        // (same size: a little above it, AIQ's file is smaller at equal quality)
        let start = guess.map(|g| to_q(g)).map(near).or_else(|| {
            calibrated(codec.0, by_psnr, jq).map(|g| {
                let g = to_q(if same_size { (g as i32 + 5).min(100) as u8 } else { g }) as i32;
                [g - 6, g, g + 6].iter().map(|v| (*v).clamp(1, 100) as u8).collect()
            })
        });
        // exact on the mosaic; fast: only until the target is bracketed, then the interpolated setting
        let m = fast_match(jq, start, &enc_m, &measure_m, mtarget, if fast { 2 } else { 8 }, fast);
        probes = m.tries;
        let (s1, slope) = (if fast { m.estimate } else { m.q }, m.slope);
        drop(m);
        // the full photo: the measure in the same terms (and the plain luma SSIM for the result)
        let full_target = if same_size { -(jb.len() as f64).ln() } else { target };
        let full = |e: &Encoded| -> (f64, Option<f64>) {
            if same_size {
                (-(e.bytes.len() as f64).ln(), None)
            } else if by_psnr {
                (color::psnr(color::rgb_mse(&img, &e.to_rgb())), None)
            } else {
                let (sy, sc) = planes_pair(&sref, &e);
                (color::ColorSsimRef::match_db(sy, sc, jcssim), Some(sy))
            }
        };
        let timed = |s: u8| {
            let t = Instant::now();
            let e = enc(to_q(s));
            (e, t.elapsed().as_secs_f64() * 1000.0)
        };
        let (mut sv, (mut e, mut ms)) = (s1, timed(s1));
        let (mut v, mut ss) = full(&e);
        full_encodes = 1;
        // The mosaic is only a sample, so the full photo has the last word (fast: no correction,
        // the card shows the measured difference):
        // - short of the target (quality too low / file too big): step further until it is met
        //   or the setting runs out, so the promise always holds (same quality never below the
        //   reference unless q = 100, same size never bigger unless q = 1). The step comes from the
        //   probes' slope, then from the full photo's own last two encodes. Usually one step.
        // - clearly past it (more than 1.5 steps): one try back, kept only if it still meets it.
        if !fast && probe_fix() {
            let mut step = slope;
            if v < full_target {
                while v < full_target && sv < 100 {
                    let d = step.map_or(1, |k| (((full_target - v) / k).ceil() as i32).clamp(1, 8));
                    let s2 = (sv as i32 + d).min(100) as u8;
                    let (e2, ms2) = timed(s2);
                    let (v2, ss2) = full(&e2);
                    full_encodes += 1;
                    // the full photo's own step is more reliable than the mosaic's
                    if v2 > v {
                        step = Some((v2 - v) / (s2 - sv) as f64);
                    }
                    (sv, e, ms, v, ss) = (s2, e2, ms2, v2, ss2);
                }
            } else if let Some(k) = step.filter(|k| v - full_target > 1.5 * k && sv > 1) {
                let d = (((v - full_target) / k).floor() as i32).clamp(1, 8);
                let s2 = (sv as i32 - d).max(1) as u8;
                let (e2, ms2) = timed(s2);
                let (v2, ss2) = full(&e2);
                full_encodes += 1;
                if v2 >= full_target {
                    (sv, e, ms, v, ss) = (s2, e2, ms2, v2, ss2);
                }
            }
        }
        let _ = v;
        ms_alone = true;
        (Some((to_q(sv), Some((e, ss, ms)))), probes + full_encodes)
    } else if fast || !same_size {
        // smaller photos (and the "exact" test mode): the search on the full photo. Exact keeps
        // going until the smallest passing setting sits right above a failing one (the old
        // bisection's answer in 6-9 tries); fast stops after three rounds.
        let rounds = if fast { 2 } else { 8 };
        let m = fast_match(jq, guess.map(near), &|q| enc(q), &|e: &Encoded| {
            if by_psnr {
                color::psnr(color::rgb_mse(&img, &e.to_rgb()))
            } else {
                let (sy, sc) = planes_pair(&sref, &e);
                color::ColorSsimRef::match_db(sy, sc, jcssim)
            }
        }, target, rounds, false);
        (Some((m.q, Some((m.enc, None, m.ms)))), m.tries)
    } else {
        search_q(same_size, guess, |q| {
        let t = Instant::now();
        let e = enc(q);
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        let (ok, s) = if same_size {
            (e.bytes.len() <= jb.len(), None)
        } else if by_psnr {
            (color::psnr(color::rgb_mse(&img, &e.to_rgb())) >= jpsnr, None)
        } else {
            let (sy, sc) = planes_pair(&sref, &e);
            (sy >= jssim && sc >= jcssim, Some(sy))
        };
        // failing tries are dropped right away (a 12 MP encode holds ~75 MB)
        (ok, ok.then_some((e, s, ms)))
        })
    };
    let (aq, ai, assim, ai_ms) = match found {
        Some((q, Some((e, s, ms)))) => {
            let s = s.unwrap_or_else(|| planes_pair(&sref, &e).0);
            (q, e, s, ms)
        }
        _ => {
            let q = if same_size { 1 } else { 100 };
            let t = Instant::now();
            let e = enc(q);
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            let s = planes_pair(&sref, &e).0;
            (q, e, s, ms)
        }
    };
    // The time shown: with the probe search the single full encode ran alone (exact); with the
    // full-photo search it is the chosen try's time measured while the other tries of its round
    // ran too (an upper bound; the app marks it with "≈" when ms_alone is false).
    let t_search = t_all.elapsed().as_secs_f64() * 1000.0 - t_ref;
    let arg = ai.to_rgb();
    // safety check: the file must decode to exactly what is shown
    if decode_image(&ai.bytes)?.as_raw() != arg.as_raw() {
        return Err("internal error: decode mismatch".into());
    }
    let apsnr = color::psnr(color::rgb_mse(&img, &arg));

    let mut hist = [0u64; 8];
    for &m in &ai.luma_modes {
        hist[(m as usize).min(7)] += 1;
    }
    let tot: u64 = hist.iter().sum::<u64>().max(1);
    let share: Vec<f64> = hist[..cfg.set.n()].iter().map(|&c| 100.0 * c as f64 / tot as f64).collect();
    Ok(Compared {
        mode_name: if same_size { "same_size" } else if exact_full { "exact" } else if table_only { "table" } else { "same_quality" },
        speed_name: if q_probe.is_some() { "oneshot" } else if fast { "fast" } else { "exact" },
        one_shot: q_probe.is_some(),
        metric: if by_psnr { "psnr" } else { "ssim" },
        img,
        codec,
        jq,
        ref_file: jb,
        ref_dec: jdec,
        ref_ms: jpeg_ms,
        jssim,
        jpsnr,
        aq,
        ai,
        ai_rgb: arg,
        assim,
        apsnr,
        ai_ms,
        ms_alone,
        steps,
        probes,
        probe_share,
        full_encodes,
        same_size,
        share,
        t_ref,
        t_search,
    })
}

fn compress(
    body: &[u8],
    jq: u8,
    mode: &str,
    refc: &str,
    qmetric: &str,
    speed: &str,
    strat: &Strategy,
    cfg: &Config,
    id: u64,
    guess: Option<u8>,
) -> Result<(String, Job, u8), String> {
    let t_all = Instant::now();
    // phone photos turned upright by their EXIF orientation
    let img = crate::decode_upright(body).map_err(|e| format!("cannot read image: {e}"))?;
    let t_load = t_all.elapsed().as_secs_f64() * 1000.0;
    let r = compare(img, jq, mode, refc, qmetric, speed, strat, cfg, guess)?;
    let mp = (r.img.width() * r.img.height()) as f64 / 1e6;
    let (_, ref_name, ref_file, ref_mime, ref_view) = r.codec;
    // the AI picture as PNG and the decision map in parallel (the other previews are made when
    // the browser asks for them, see Stored)
    // (the page lays the colours over the photo itself, with the opacity from its slider)
    let (ai_png, map_plain) = rayon::join(|| png_bytes(&r.ai_rgb), || r.map_plain());
    let share: Vec<String> = r.share.iter().map(|v| format!("{v:.1}")).collect();
    let fulls = r.fulls();
    let (t_ref, t_search) = (r.t_ref, r.t_search);
    let (mode_name, speed_name, one_shot, metric) = (r.mode_name, r.speed_name, r.one_shot, r.metric);
    let (jssim, jpsnr, jpeg_ms, assim, apsnr, ai_ms, steps, probes, probe_share, ms_alone) =
        (r.jssim, r.jpsnr, r.ref_ms, r.assim, r.apsnr, r.ai_ms, r.steps, r.probes, r.probe_share, r.ms_alone);
    let codec_id = r.codec.0;
    let Compared { img, ref_file: jb, ref_dec: jdec, ai, aq, .. } = r;
    let (w0, h0) = img.dimensions();
    let mut files: HashMap<&'static str, (Stored, &'static str)> = HashMap::new();
    // the original as uploaded when the browser shows that format itself (no PNG to make;
    // browsers turn photos upright by their EXIF orientation, like decode_upright); a PNG with
    // transparency or colour management becomes a PNG of what was compressed
    let original = match image::guess_format(body) {
        Ok(image::ImageFormat::Jpeg) => (Stored::Bytes(body.to_vec()), "image/jpeg"),
        Ok(image::ImageFormat::Png) if png_shows_as_decoded(body) => (Stored::Bytes(body.to_vec()), "image/png"),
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
    files.insert("map_plain.png", (Stored::Png(map_plain), "image/png"));
    let strengths: Vec<String> = cfg.set.modes.iter().map(|m| format!("{}", m.scale)).collect();
    let t_finish = t_all.elapsed().as_secs_f64() * 1000.0 - t_load - t_ref - t_search;

    let json = format!(
        concat!(
            "{{\"id\":{id},\"w\":{w},\"h\":{h},\"mp\":{mp:.2},\"upload_bytes\":{ub},\"mode\":\"{mode}\",\"speed\":\"{speed}\",\"metric\":\"{qmetric}\",\"chroma\":\"{chroma}\",",
            "\"ref\":{{\"id\":\"{rid}\",\"name\":\"{rname}\",\"file\":\"{rfile}\",\"view\":\"{rview}\"}},",
            "\"jpeg\":{{\"q\":{jq},\"bytes\":{jbytes},\"ssim\":{jssim:.5},\"psnr\":{jpsnr:.3},\"ms\":{jms:.1}}},",
            "\"ai\":{{\"q\":{aq},\"bytes\":{abytes},\"ssim\":{assim:.5},\"psnr\":{apsnr:.3},\"ms\":{ams:.1},\"search_steps\":{steps},\"probes\":{probes},\"probe_share\":{pshare:.3},\"ms_alone\":{alone},\"full_encodes\":{fulls},\"one_shot\":{one_shot}}},",
            "\"strengths\":[{strengths}],\"share\":[{share}],",
            "\"timings_ms\":{{\"load\":{t_load:.0},\"reference\":{t_ref:.0},\"search\":{t_search:.0},\"finish\":{t_finish:.0}}},",
            "\"total_ms\":{tms:.0}}}"
        ),
        t_load = t_load,
        t_ref = t_ref,
        t_search = t_search,
        t_finish = t_finish,
        id = id,
        w = w0,
        h = h0,
        mp = mp,
        ub = body.len(),
        mode = mode_name,
        speed = speed_name,
        one_shot = one_shot,
        qmetric = metric,
        chroma = if cfg.full_chroma { "444" } else { "420" },
        rid = codec_id,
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
        probes = probes,
        pshare = probe_share,
        alone = ms_alone,
        // without probes every try was a full encode
        fulls = fulls,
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
        || rayon::join(|| encode_reference("jpeg", img, jq), || color::ColorSsimRef::new(img, cfg.full_chroma)),
        || if fast { probe_q(img, "jpeg", jq, cfg, strat) } else { Ok(None) },
    );
    let (refo, q_probe) = (refo?, q_probe?);
    let jssim = sref.ssim_rgb_pair(&refo.decoded);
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
        &EncodeParams { q, k_lambda: cfg.k, metric: Metric::Ssim, set: &cfg.set, strategy: strat, sample_rate: 0.0, seed: 1, deblock: cfg.deblock, big: cfg.big, big32: cfg.big32, dcmed: cfg.dcmed, epf: cfg.epf, grad: cfg.grad, dcfine: cfg.dcfine, full_chroma: cfg.full_chroma, xyb: cfg.xyb, cfl: cfg.cfl, strip: cfg.strip },
    )
}

/// (luma SSIM, chroma SSIM) of an encoding against the reference; XYB files' planes are not
/// YCbCr, so those are measured on their RGB result.
fn planes_pair(r: &color::ColorSsimRef, e: &Encoded) -> (f64, f64) {
    if e.xyb {
        r.ssim_rgb_pair(&e.to_rgb())
    } else {
        r.ssim_planes_pair(&e.planes[0], &e.planes[1], &e.planes[2])
    }
}

/// Exact search: the smallest q whose luma AND chroma SSIM both reach `target` (100 if none does);
/// also returns the number of encodes.
fn search_ssim(img: &RgbImage, sref: &color::ColorSsimRef, target: (f64, f64), guess: Option<u8>, cfg: &Config, strat: &Strategy) -> (u8, Encoded, usize) {
    let (found, tries) = search_q(false, guess, |q| {
        let e = encode_app(img, q, cfg, strat);
        let (sy, sc) = planes_pair(&sref, &e);
        let ok = sy >= target.0 && sc >= target.1;
        (ok, ok.then_some(e))
    });
    match found {
        Some((q, Some(e))) => (q, e, tries),
        _ => (100, encode_app(img, 100, cfg, strat), tries + 1),
    }
}

/// One-shot "same quality": the whole photo encoded once at `q0` (from [`probe_q`]), then
/// one step higher at a time only while luma OR chroma SSIM falls short of `target`. Returns
/// quality, file, its luma SSIM and the number of full encodes.
fn one_shot(img: &RgbImage, sref: &color::ColorSsimRef, target: (f64, f64), q0: u8, cfg: &Config, strat: &Strategy) -> (u8, Encoded, f64, usize) {
    let mut q = q0;
    let mut e = encode_app(img, q, cfg, strat);
    let (mut sy, mut sc) = planes_pair(&sref, &e);
    let mut n = 1;
    while q < 100 && (sy < target.0 || sc < target.1) {
        q += 1;
        e = encode_app(img, q, cfg, strat);
        (sy, sc) = planes_pair(&sref, &e);
        n += 1;
    }
    (q, e, sy, n)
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
    let Some(m) = sample_mosaic(img) else { return Ok(None) };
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
/// quality `jq`, found on a sample of the photo ([`sample_mosaic`], against the reference codec on
/// the same sample, searching from [`typical_q`]). Measured against the exact search on the
/// whole photo (CLIC 2 MP, Kodak 0.4 MP, CLIC enlarged to 8 MP; 176 cases): the same
/// quality in 74%, one or more steps too high in 21%, too low in 5% (one_shot then steps
/// up): 1.13 full encodes on average, files ~1.3% larger, never below the reference.
/// None if the photo is too small to sample.
pub fn probe_q(img: &RgbImage, refc: &str, jq: u8, cfg: &Config, strat: &Strategy) -> Result<Option<u8>, String> {
    let Some(m) = sample_mosaic(img) else { return Ok(None) };
    let (r, mref) = rayon::join(|| encode_reference(refc, &m, jq), || color::ColorSsimRef::new(&m, cfg.full_chroma));
    let js = mref.ssim_rgb_pair(&r?.decoded);
    Ok(Some(search_ssim(&m, &mref, js, Some(typical_q(jq)), cfg, strat).0))
}

/// A sample of the photo for quick quality probes: about 160 of its 64x64 tiles (0.65 MP,
/// at least every 4th tile), picked on a diagonal lattice (so every region and row/column
/// position is represented) and packed into a roughly square image. None if the photo is
/// too small for sampling to pay off (under ~24 tiles).
pub fn sample_mosaic(img: &RgbImage) -> Option<RgbImage> {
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
