//! Desktop app (cargo feature "gui"): a native window that shows .aiq files and compresses
//! photos to .aiq, with the same comparison as the browser version: the reference codec (JPEG,
//! or JPEG XL when its tools are installed) against AIQ at the same quality (SSIM or PSNR) or
//! the same file size, three search speeds, cards with sizes / times / quality, a split view
//! (reference | AI, original | AI, the AI's decisions), zoom buttons and the session's results.
//! Opened by double-clicking the program or an .aiq file, or by dropping a file on it. The
//! heavy work runs on background threads; the window stays responsive.

use crate::select::{Mlp, Strategy};
use crate::server::{self, Compared};
use eframe::egui;
use image::RgbImage;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::Instant;

const ICON: &[u8] = include_bytes!("../assets/aiq-256.png");
const IMAGE_EXT: [&str; 3] = ["png", "jpg", "jpeg"];
const DEFAULT_LEVEL: u8 = 85;
/// Quality presets (as in the browser version)
const PRESETS: [(u8, &str); 4] = [(70, "Web"), (85, "Telefon fotoğrafı"), (90, "Yüksek"), (95, "Neredeyse kayıpsız")];
/// Extra magnification steps over "fit" (− / + buttons)
const MAGS: [f32; 9] = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0];
/// Colours of the 8 strengths in the decision map, fine (blue) -> coarse (purple)
const SHADES: [[u8; 3]; 8] = server::RAMP;
/// Share of the grey photo behind the decision map when a result first opens (the old fixed mix)
const MAP_PHOTO: f32 = 0.35;
const GOOD: egui::Color32 = egui::Color32::from_rgb(60, 180, 75);
const BAD: egui::Color32 = egui::Color32::from_rgb(230, 90, 80);

/// Opens the window (blocks until it is closed). `first` = file to show right away.
/// Draws with wgpu (DirectX 12 / Metal / Vulkan) unless AIQ_RENDERER=glow (OpenGL), which
/// main() uses as the second try when wgpu cannot start.
pub fn run(first: Option<PathBuf>) -> Result<(), String> {
    let mut vp = egui::ViewportBuilder::default()
        .with_title("AIQ")
        .with_app_id("aiq")
        .with_inner_size([1240.0, 860.0])
        .with_min_inner_size([640.0, 420.0])
        .with_drag_and_drop(true);
    if let Ok(img) = image::load_from_memory(ICON) {
        let img = img.to_rgba8();
        vp = vp.with_icon(egui::IconData { width: img.width(), height: img.height(), rgba: img.into_raw() });
    }
    let renderer = if std::env::var("AIQ_RENDERER").is_ok_and(|r| r == "glow") { eframe::Renderer::Glow } else { eframe::Renderer::Wgpu };
    let mut wgpu_options = eframe::egui_wgpu::WgpuConfiguration::default();
    if let eframe::egui_wgpu::WgpuSetup::CreateNew(c) = &mut wgpu_options.wgpu_setup {
        c.native_adapter_selector = Some(Arc::new(pick_adapter));
    }
    let opts = eframe::NativeOptions { viewport: vp, renderer, wgpu_options, ..Default::default() };
    eframe::run_native("AIQ", opts, Box::new(move |cc| Ok(Box::new(App::new(cc, first))))).map_err(|e| e.to_string())
}

/// Graphics adapter for the window: a GPU that can draw to it (integrated first: plenty for
/// showing pictures and easier on laptop batteries), else a software one (e.g. Windows'
/// WARP on machines or VMs without a graphics driver).
fn pick_adapter(adapters: &[eframe::wgpu::Adapter], surface: Option<&eframe::wgpu::Surface<'_>>) -> Result<eframe::wgpu::Adapter, String> {
    use eframe::wgpu::DeviceType;
    let rank = |a: &eframe::wgpu::Adapter| match a.get_info().device_type {
        DeviceType::IntegratedGpu => 0,
        DeviceType::DiscreteGpu => 1,
        DeviceType::VirtualGpu => 2,
        DeviceType::Other => 3,
        DeviceType::Cpu => 4,
    };
    adapters
        .iter()
        .filter(|a| surface.is_none_or(|s| a.is_surface_supported(s)))
        .min_by_key(|a| rank(a))
        .cloned()
        .ok_or_else(|| format!("no graphics adapter can draw the window ({} found)", adapters.len()))
}

/// A message box (used when even the window fails).
pub fn message(text: &str) {
    let _ = rfd::MessageDialog::new().set_title("AIQ").set_description(text).set_level(rfd::MessageLevel::Warning).show();
}

/// The compression engine: built-in model and the released settings.
struct Engine {
    cfg: server::Config,
    strat: Strategy,
}

/// An image on screen: texture (maybe scaled down to fit the GPU) and its real size.
struct Shown {
    tex: egui::TextureHandle,
    w: usize,
    h: usize,
}

/// A decoded .aiq file.
struct Viewed {
    path: PathBuf,
    file_bytes: u64,
    img: Arc<RgbImage>,
    shown: Shown,
}

/// A photo being compressed.
struct Photo {
    path: PathBuf,
    file_bytes: u64,
    orig: Arc<RgbImage>,
    shown: Shown,
    result: Option<Done>,
    /// AIQ quality found last time for the same settings (search hint), keyed by settings
    guess: Option<(Settings, u8)>,
}

/// The settings one result was made with ("Oluştur" is enabled when they change).
#[derive(Clone, PartialEq)]
struct Settings {
    level: u8,
    same_size: bool,
    speed: &'static str,
    psnr: bool,
    full_chroma: bool,
    refc: &'static str,
}

impl Settings {
    /// same photo + same everything but the quality: the previous answer is a good start
    fn same_kind(&self, o: &Settings) -> bool {
        self.same_size == o.same_size && self.speed == o.speed && self.psnr == o.psnr && self.full_chroma == o.full_chroma && self.refc == o.refc
    }
}

struct Done {
    set: Settings,
    c: Compared,
    ai: Shown,
    refv: Shown,
    /// the strength colours alone (laid over the photo with the chosen opacity)
    map_plain: Shown,
    secs: f64,
}

enum Doc {
    Empty,
    View(Viewed),
    Photo(Photo),
}

enum Msg {
    Viewed { path: PathBuf, file_bytes: u64, img: RgbImage },
    Photo { path: PathBuf, file_bytes: u64, img: RgbImage },
    Encoded { job: u64, set: Settings, c: Box<Compared>, map_plain: RgbImage, secs: f64 },
    Failed { job: Option<u64>, err: String },
    /// previews of the sample photos: (name, large, picture)
    Thumbs(Vec<(String, bool, RgbImage)>),
}

/// A sample photo in the gallery.
struct SampleItem {
    name: String,
    big: bool,
    thumb: Shown,
}

/// What the viewer compares.
#[derive(Clone, Copy, PartialEq)]
enum ViewKind {
    RefAi,
    OrigAi,
    Map,
}

/// Zoom and pan of the image view. zoom 1 = whole image fits; split = divider position 0..1.
#[derive(Clone, Copy)]
struct ViewState {
    zoom: f32,
    pan: egui::Vec2,
    split: f32,
    /// the divider is being dragged
    moving: bool,
    /// fit scale of the last frame (screen px per image px at zoom 1)
    fit: f32,
}

impl Default for ViewState {
    fn default() -> Self {
        ViewState { zoom: 1.0, pan: egui::Vec2::ZERO, split: 0.5, moving: false, fit: 1.0 }
    }
}

/// One row of the session's results.
struct Hist {
    name: String,
    level: u8,
    mode: String,
    refname: &'static str,
    ref_bytes: usize,
    ai_bytes: usize,
    jssim: f64,
    assim: f64,
}

struct App {
    engine: Arc<Engine>,
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    doc: Doc,
    level: u8,
    same_size: bool,
    speed: &'static str,
    psnr: bool,
    full_chroma: bool,
    refc: &'static str,
    /// reference codecs this build offers: (id, name, file name)
    refs: Vec<(&'static str, &'static str, &'static str)>,
    viewk: ViewKind,
    /// how much of the grey photo shows through the decision map, 0..=1 (0 = colours alone)
    map_photo: f32,
    view: ViewState,
    /// jobs running (opening a file, compressing)
    busy: usize,
    /// id of the newest compression; older results are dropped
    job: u64,
    status: String,
    error: Option<String>,
    /// last save: what was written and how much smaller it is (shown in green)
    saved: Option<String>,
    /// true when the user switched to the "Fotoğraf deneme alanı" gallery while a photo is open
    show_gallery: bool,
    samples: Vec<SampleItem>,
    history: Vec<Hist>,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>, first: Option<PathBuf>) -> Self {
        // light / dark theme as chosen last time (AIQ_TEST_THEME=light|dark for the screenshots)
        let light = std::env::var("AIQ_TEST_THEME").map(|v| v == "light").unwrap_or_else(|_| load_light());
        cc.egui_ctx.set_theme(if light { egui::Theme::Light } else { egui::Theme::Dark });
        let (tx, rx) = channel();
        let engine = Arc::new(Engine { cfg: crate::app_config(false), strat: Strategy::Model(Mlp::builtin()) });
        let refs = server::reference_codecs().into_iter().map(|c| (c.0, c.1, c.2)).collect();
        let mut app = App {
            engine,
            tx,
            rx,
            doc: Doc::Empty,
            level: DEFAULT_LEVEL,
            same_size: false,
            speed: "oneshot",
            psnr: false,
            full_chroma: false,
            refc: "jpeg",
            refs,
            // AIQ_TEST_VIEW=map|orig: start in that view (for the automated UI screenshots)
            viewk: match std::env::var("AIQ_TEST_VIEW").as_deref() {
                Ok("map") => ViewKind::Map,
                Ok("orig") => ViewKind::OrigAi,
                _ => ViewKind::RefAi,
            },
            // AIQ_TEST_MAP=0..100: start with that much photo behind the map (automated screenshots)
            map_photo: std::env::var("AIQ_TEST_MAP").ok().and_then(|v| v.parse::<f32>().ok()).map_or(MAP_PHOTO, |v| (v / 100.0).clamp(0.0, 1.0)),
            view: ViewState::default(),
            busy: 0,
            job: 0,
            status: String::new(),
            error: None,
            saved: None,
            show_gallery: false,
            samples: Vec::new(),
            history: Vec::new(),
        };
        if let Some(p) = first {
            app.open(&cc.egui_ctx, p);
        }
        {
            let (tx, ctx) = (app.tx.clone(), cc.egui_ctx.clone());
            std::thread::spawn(move || {
                let v: Vec<(String, bool, RgbImage)> = server::all_samples()
                    .iter()
                    .filter_map(|s| Some((s.name.clone(), s.path.is_some(), server::sample_thumb_rgb(s).ok()?)))
                    .collect();
                let _ = tx.send(Msg::Thumbs(v));
                ctx.request_repaint();
            });
        }
        app
    }

    fn settings(&self) -> Settings {
        Settings { level: self.level, same_size: self.same_size, speed: self.speed, psnr: self.psnr && !self.same_size, full_chroma: self.full_chroma, refc: self.refc }
    }

    fn ref_name(&self, id: &str) -> &'static str {
        self.refs.iter().find(|r| r.0 == id).map_or("JPEG", |r| r.1)
    }

    /// Runs `f` on a background thread; its message arrives in `update`.
    fn spawn(&mut self, ctx: &egui::Context, f: impl FnOnce() -> Msg + Send + 'static) {
        self.busy += 1;
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(f());
            ctx.request_repaint();
        });
    }

    fn open(&mut self, ctx: &egui::Context, path: PathBuf) {
        self.error = None;
        self.saved = None;
        self.show_gallery = false;
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        let file_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        if ext == "aiq" {
            self.status = format!("Açılıyor: {}", file_name(&path));
            self.spawn(ctx, move || match std::fs::read(&path).map_err(|e| e.to_string()).and_then(|b| crate::codec::decode_image(&b)) {
                Ok(img) => Msg::Viewed { path, file_bytes, img },
                Err(e) => Msg::Failed { job: None, err: format!("{}: {e}", file_name(&path)) },
            });
        } else if IMAGE_EXT.contains(&ext.as_str()) {
            self.status = format!("Açılıyor: {}", file_name(&path));
            // upright (EXIF orientation of phone photos)
            self.spawn(ctx, move || match std::fs::read(&path).map_err(|e| e.to_string()).and_then(|b| crate::decode_upright(&b)) {
                Ok(img) => Msg::Photo { path, file_bytes, img },
                Err(e) => Msg::Failed { job: None, err: format!("{}: {e}", file_name(&path)) },
            });
        } else {
            self.error = Some(format!("{}: AIQ .aiq, .png ve .jpg dosyalarını açabilir.", file_name(&path)));
        }
    }

    fn compress(&mut self, ctx: &egui::Context) {
        let set = self.settings();
        let Doc::Photo(p) = &self.doc else { return };
        self.saved = None;
        self.job += 1;
        let guess = p.guess.as_ref().filter(|(s, _)| s.same_kind(&set)).map(|(s, q)| (*q as i32 + set.level as i32 - s.level as i32).clamp(1, 100) as u8);
        let (job, img, eng) = (self.job, p.orig.clone(), self.engine.clone());
        self.status = format!(
            "Sıkıştırılıyor (kalite %{}, {}, {} + AI arıyor)… büyük fotoğraflarda birkaç saniye sürer",
            set.level,
            mode_text(set.same_size, set.psnr, set.speed),
            self.ref_name(set.refc)
        );
        self.spawn(ctx, move || {
            let t = Instant::now();
            let mode = if set.same_size { "same_size" } else { "same_quality" };
            let metric = if set.psnr { "psnr" } else { "ssim" };
            let mut cfg = eng.cfg.clone();
            cfg.full_chroma = set.full_chroma;
            match server::compare((*img).clone(), set.level, mode, set.refc, metric, set.speed, &eng.strat, &cfg, guess) {
                Ok(c) => {
                    let map_plain = c.map_plain();
                    Msg::Encoded { job, set, c: Box::new(c), map_plain, secs: t.elapsed().as_secs_f64() }
                }
                Err(e) => Msg::Failed { job: Some(job), err: e },
            }
        });
    }

    fn receive(&mut self, ctx: &egui::Context) {
        while let Ok(msg) = self.rx.try_recv() {
            if let Msg::Thumbs(v) = msg {
                self.samples = v
                    .into_iter()
                    .map(|(name, big, img)| {
                        let (w, h) = (img.width() as usize, img.height() as usize);
                        let ci = egui::ColorImage::from_rgb([w, h], img.as_raw());
                        let tex = ctx.load_texture(format!("thumb-{name}"), ci, egui::TextureOptions::LINEAR);
                        SampleItem { thumb: Shown { tex, w, h }, name, big }
                    })
                    .collect();
                continue;
            }
            self.busy = self.busy.saturating_sub(1);
            match msg {
                Msg::Viewed { path, file_bytes, img } => {
                    let shown = show(ctx, "aiq", &img);
                    self.status = format!("{} açıldı", file_name(&path));
                    self.doc = Doc::View(Viewed { path, file_bytes, img: Arc::new(img), shown });
                    self.view = ViewState::default();
                    set_title(ctx, &self.doc);
                }
                Msg::Photo { path, file_bytes, img } => {
                    let shown = show(ctx, "orig", &img);
                    self.doc = Doc::Photo(Photo { path, file_bytes, orig: Arc::new(img), shown, result: None, guess: None });
                    self.view = ViewState::default();
                    set_title(ctx, &self.doc);
                    // compressed only when "Oluştur" is pressed
                    // (AIQ_COMPRESS_ON_OPEN=1: right away, for the automated UI tests)
                    self.status = "Kaliteyi ve modu seç, sonra Oluştur'a bas".into();
                    if std::env::var_os("AIQ_COMPRESS_ON_OPEN").is_some() {
                        self.compress(ctx);
                    }
                }
                Msg::Encoded { job, set, c, map_plain, secs } => {
                    if job != self.job {
                        continue;
                    }
                    let refname = self.ref_name(set.refc);
                    if let Doc::Photo(p) = &mut self.doc {
                        let c = *c;
                        let (ai, refv) = (show(ctx, "aiq", &c.ai_rgb), show(ctx, "ref", &c.ref_dec));
                        let map_plain = show(ctx, "map_plain", &map_plain);
                        p.guess = Some((set.clone(), c.aq));
                        self.history.insert(
                            0,
                            Hist {
                                name: file_name(&p.path),
                                level: set.level,
                                mode: format!("{}{}", mode_text(set.same_size, set.psnr, c.speed_name), if set.full_chroma { " · 4:4:4" } else { "" }),
                                refname,
                                ref_bytes: c.ref_file.len(),
                                ai_bytes: c.ai.bytes.len(),
                                jssim: c.jssim,
                                assim: c.assim,
                            },
                        );
                        self.status = format!("Hazır ({secs:.1} sn)");
                        p.result = Some(Done { set, c, ai, refv, map_plain, secs });
                    }
                }
                Msg::Failed { job, err } => {
                    if job.is_some_and(|j| j != self.job) {
                        continue;
                    }
                    self.status.clear();
                    self.error = Some(err);
                }
                Msg::Thumbs(_) => {}
            }
        }
    }

    fn open_sample(&mut self, ctx: &egui::Context, name: &str) {
        let Some(s) = server::all_samples().into_iter().find(|s| s.name == name) else { return };
        let path = match s.path {
            Some(p) => p,
            None => {
                let dir = std::env::temp_dir().join("aiq-samples");
                let p = dir.join(&s.name);
                let r = std::fs::create_dir_all(&dir).map_err(|e| e.to_string()).and_then(|_| s.bytes()).and_then(|b| std::fs::write(&p, b).map_err(|e| e.to_string()));
                if let Err(e) = r {
                    self.error = Some(e);
                    return;
                }
                p
            }
        };
        self.open(ctx, path);
    }

    /// Clickable previews of the sample photos ("Fotoğraf deneme alanı"), wrapped into rows that fit.
    fn gallery(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let mut pick = None;
        let avail = ui.available_width().max(240.0);
        let h = 112.0f32;
        let pad = 6.0f32;
        let gap = 12.0f32;

        let groups: [(&str, Vec<usize>); 2] = [
            ("4K Örnek Fotoğraflar", self.samples.iter().enumerate().filter(|(_, s)| s.big).map(|(i, _)| i).collect()),
            ("Kodak Klasikleri", self.samples.iter().enumerate().filter(|(_, s)| !s.big).map(|(i, _)| i).collect()),
        ];

        for (gi, (heading, idxs)) in groups.into_iter().enumerate() {
            if idxs.is_empty() {
                continue;
            }
            if gi > 0 {
                ui.add_space(16.0);
            }
            ui.vertical_centered(|ui| {
                ui.label(egui::RichText::new(heading).size(13.0).strong().color(subtle(ui)));
            });
            ui.add_space(8.0);

            // Split cards into rows that strictly fit `avail` so nothing clips off the right edge.
            let mut rows: Vec<(Vec<(usize, f32)>, f32)> = Vec::new();
            let mut cur: Vec<(usize, f32)> = Vec::new();
            let mut cur_w = 0.0f32;
            for i in idxs {
                let s = &self.samples[i];
                let iw = (h * s.thumb.w as f32 / s.thumb.h.max(1) as f32).clamp(112.0, 220.0);
                let cw = iw + pad * 2.0;
                let add_w = if cur.is_empty() { cw } else { gap + cw };
                if !cur.is_empty() && cur_w + add_w > avail {
                    rows.push((std::mem::take(&mut cur), cur_w));
                    cur_w = cw;
                    cur.push((i, iw));
                } else {
                    cur_w += add_w;
                    cur.push((i, iw));
                }
            }
            if !cur.is_empty() {
                rows.push((cur, cur_w));
            }

            for (row, row_w) in rows {
                let left = ((avail - row_w) * 0.5).max(0.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = gap;
                    if left > 0.0 {
                        ui.add_space((left - gap).max(0.0));
                    }
                    for (i, iw) in row {
                        let s = &self.samples[i];
                        let dark = ui.visuals().dark_mode;
                        let frame = egui::Frame::new()
                            .fill(if dark { egui::Color32::from_gray(34) } else { egui::Color32::WHITE })
                            .stroke(egui::Stroke::new(1.0, if dark { egui::Color32::from_gray(56) } else { egui::Color32::from_gray(205) }))
                            .corner_radius(6.0)
                            .inner_margin(egui::Margin::same(pad as i8));
                        frame.show(ui, |ui| {
                            ui.set_width(iw);
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 5.0;
                                let img = egui::Image::from_texture(egui::load::SizedTexture::new(s.thumb.tex.id(), egui::vec2(iw, h)));
                                let r = ui.add(egui::Button::image(img).frame(false));
                                ui.horizontal(|ui| {
                                    ui.label(egui::RichText::new(sample_label(&s.name)).size(12.0).color(ui.visuals().text_color()));
                                    if s.big {
                                        let c = if dark { egui::Color32::from_rgb(90, 200, 150) } else { egui::Color32::from_rgb(20, 130, 85) };
                                        ui.label(egui::RichText::new("4K").size(11.0).strong().color(c));
                                    }
                                });
                                if r.on_hover_text("Aç ve karşılaştır").clicked() {
                                    pick = Some(s.name.clone());
                                }
                            });
                        });
                    }
                });
                ui.add_space(10.0);
            }
        }
        if let Some(n) = pick {
            self.open_sample(ctx, &n);
        }
    }

    fn open_dialog(&mut self, ctx: &egui::Context) {
        let mut d = rfd::FileDialog::new()
            .set_title("Dosya aç")
            .add_filter("AIQ ve resimler", &["aiq", "png", "jpg", "jpeg"])
            .add_filter("AIQ", &["aiq"])
            .add_filter("Resimler", &IMAGE_EXT[..]);
        if let Some(dir) = self.current_path().and_then(|p| p.parent()) {
            d = d.set_directory(dir);
        }
        if let Some(p) = d.pick_file() {
            self.open(ctx, p);
        }
    }

    fn current_path(&self) -> Option<&Path> {
        match &self.doc {
            Doc::Empty => None,
            Doc::View(v) => Some(&v.path),
            Doc::Photo(p) => Some(&p.path),
        }
    }

    /// Save dialog for `bytes` (or, with `img`, a PNG of it). Returns the file and its size.
    fn save(&mut self, title: &str, ext: &str, name: String, bytes: Option<&[u8]>, img: Option<&RgbImage>) -> Option<(PathBuf, u64)> {
        let mut d = rfd::FileDialog::new().set_title(title).add_filter(ext.to_uppercase(), &[ext]).set_file_name(name);
        if let Some(dir) = self.current_path().and_then(|p| p.parent()) {
            d = d.set_directory(dir);
        }
        if let Some(out) = d.save_file() {
            let out = with_ext(out, ext);
            let r = match (bytes, img) {
                (Some(b), _) => std::fs::write(&out, b).map_err(|e| e.to_string()),
                (None, Some(i)) => i.save(&out).map_err(|e| e.to_string()),
                _ => return None,
            };
            match r {
                Ok(()) => {
                    self.error = None;
                    let n = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
                    return Some((out, n));
                }
                Err(e) => self.error = Some(format!("{}: {e}", out.display())),
            }
        }
        None
    }

    /// "Kaydedildi" line for a saved file of `n` bytes: its size and how much smaller it is than
    /// the photo's own file, the raw (uncompressed) picture and, for the AI file, the reference.
    fn saved_note(&mut self, out: &Path, n: u64, vs_ref: Option<(&str, usize)>) {
        let Doc::Photo(p) = &self.doc else {
            self.saved = Some(format!("Kaydedildi: {} · {}", out.display(), size_text(n)));
            return;
        };
        let raw = (p.shown.w * p.shown.h * 3) as f64;
        let pct = |base: f64| {
            let v = (1.0 - n as f64 / base.max(1.0)) * 100.0;
            if v >= 0.0 { format!("%{v:.0} küçük") } else { format!("%{:.0} büyük", -v) }
        };
        let mut t = format!(
            "✔ Kaydedildi: {} · {} · orijinal dosyadan ({}) {} · ham görüntüden ({}) {} (1:{:.0})",
            file_name(out),
            size_text(n),
            size_text(p.file_bytes),
            pct(p.file_bytes as f64),
            size_text(raw as u64),
            pct(raw),
            raw / (n.max(1) as f64)
        );
        if let Some((name, b)) = vs_ref {
            t += &format!(" · {name} dosyasından ({}) {}", size_text(b as u64), pct(b as f64));
        }
        self.status = format!("Kaydedildi: {}", out.display());
        self.saved = Some(t);
    }

    fn save_aiq(&mut self) {
        let Doc::Photo(p) = &self.doc else { return };
        let Some(r) = &p.result else { return };
        let (name, bytes) = (format!("{}.aiq", stem(&p.path)), r.c.ai.bytes.clone());
        let (rname, rbytes) = (r.c.codec.1, r.c.ref_file.len());
        if let Some((out, n)) = self.save(".aiq olarak kaydet", "aiq", name, Some(&bytes), None) {
            self.saved_note(&out, n, Some((rname, rbytes)));
        }
    }

    fn save_ref(&mut self) {
        let Doc::Photo(p) = &self.doc else { return };
        let Some(r) = &p.result else { return };
        let ext = Path::new(r.c.codec.2).extension().and_then(|e| e.to_str()).unwrap_or("jpg").to_string();
        let (name, bytes) = (format!("{}.{ext}", stem(&p.path)), r.c.ref_file.clone());
        let title = format!("{} dosyasını kaydet", r.c.codec.1);
        if let Some((out, n)) = self.save(&title, &ext, name, Some(&bytes), None) {
            self.saved_note(&out, n, None);
        }
    }

    fn save_png(&mut self) {
        let (img, name) = match &self.doc {
            Doc::View(v) => (v.img.clone(), format!("{}.png", stem(&v.path))),
            Doc::Photo(p) => match &p.result {
                Some(r) => (Arc::new(r.c.ai_rgb.clone()), format!("{}.png", stem(&p.path))),
                None => return,
            },
            Doc::Empty => return,
        };
        if let Some((out, n)) = self.save("PNG olarak kaydet", "png", name, None, Some(&img)) {
            self.saved_note(&out, n, None);
        }
    }

    /// First rows: open, gallery, quality, mode / speed / metric / reference, Create.
    fn controls(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let mut compress = false;
        let in_gallery = matches!(self.doc, Doc::Empty) || self.show_gallery;
        ui.horizontal_wrapped(|ui| {
            if ui.button("🗁  Aç…").on_hover_text("Bir .aiq dosyası ya da fotoğraf (PNG, JPG) aç").clicked() {
                self.open_dialog(ctx);
            }
            let light = !ctx.style().visuals.dark_mode;
            if ui.button(if light { "🌙  Koyu" } else { "☀  Açık" }).on_hover_text("Açık / koyu renk teması (seçim hatırlanır)").clicked() {
                ctx.set_theme(if light { egui::Theme::Dark } else { egui::Theme::Light });
                save_light(!light);
            }
            if ui
                .add(egui::Button::new("🖼  Fotoğraf deneme alanı").selected(in_gallery))
                .on_hover_text("Hazır 4K ve Kodak örnek fotoğraflarla deneme yap")
                .clicked()
            {
                if !matches!(self.doc, Doc::Empty) {
                    self.show_gallery = !self.show_gallery;
                }
            }
            if !self.samples.is_empty() {
                let mut pick = None;
                ui.menu_button("Örnekler ▾", |ui| {
                    for s in &self.samples {
                        let label = sample_label(&s.name);
                        if ui.button(if s.big { format!("{label}  (4K)") } else { label }).clicked() {
                            pick = Some(s.name.clone());
                            ui.close_menu();
                        }
                    }
                });
                if let Some(n) = pick {
                    self.open_sample(ctx, &n);
                }
            }
            if in_gallery {
                return;
            }
            if let Doc::View(_) = &self.doc {
                ui.separator();
                if ui.button("🖼  PNG olarak kaydet…").clicked() {
                    self.save_png();
                }
            }
            if !matches!(self.doc, Doc::Photo(_)) {
                return;
            }
            ui.separator();
            let rname = if self.refc == "jxl" { "JPEG XL" } else { "JPEG" };
            ui.label("Kalite");
            ui.add(egui::Slider::new(&mut self.level, 10..=100).suffix(" %"))
                .on_hover_text(format!("{rname} kalitesi gibi: AIQ v0.9, bu kalitedeki bir {rname} ile karşılaştırılır"));
            for (q, name) in PRESETS {
                if ui.add(egui::Button::new(format!("{name} %{q}")).selected(self.level == q)).clicked() {
                    self.level = q;
                }
            }
        });
        if in_gallery || !matches!(self.doc, Doc::Photo(_)) {
            return;
        }
        ui.horizontal_wrapped(|ui| {
            let rname = if self.refc == "jxl" { "JPEG XL" } else { "JPEG" };
            ui.add(egui::Button::new("Aynı kalite, en küçük dosya").selected(!self.same_size))
                .on_hover_text(format!("AI, {rname} ile aynı kaliteye en küçük dosyayla ulaşır"))
                .clicked()
                .then(|| self.same_size = false);
            ui.add(egui::Button::new("Aynı boyut, en iyi kalite").selected(self.same_size))
                .on_hover_text(format!("AI, {rname} dosyasının boyutuna sığan en iyi kaliteyi verir"))
                .clicked()
                .then(|| self.same_size = true);
            ui.separator();
            ui.label("Arama:");
            let fast_tip = format!("Örnek parçalarda hedef iki yandan çevrelenene kadar dener, fotoğrafı bir kez sıkıştırır; kalite {rname} sonucunun biraz altında kalabilir (kart farkı gösterir)");
            for (id, name, tip) in [
                ("oneshot", "Çok hızlı", "Ayar fotoğrafın küçük bir örneğinde bulunur, sonra fotoğraf bir kez sıkıştırılır (yalnızca hedefin altında kalırsa bir kez daha). Dosyalar tam aramadan ~%1 büyük. PSNR ile eşitlemede Hızlı gibi çalışır."),
                ("fast", "Hızlı", fast_tip.as_str()),
                ("exact", "Tam arama", "Tam sonuç bulunana kadar dener, sonra fotoğrafın tamamında kontrol edip düzeltir: en küçük dosya, en uzun süre"),
            ] {
                if ui.add(egui::Button::new(name).selected(self.speed == id)).on_hover_text(tip).clicked() {
                    self.speed = id;
                }
            }
            if !self.same_size {
                ui.separator();
                ui.label("Eşitle:");
                ui.add(egui::Button::new("SSIM").selected(!self.psnr)).on_hover_text("Renkli yapısal benzerlik (Y+Cb+Cr): kaliteyi göze daha yakın ölçer").clicked().then(|| self.psnr = false);
                ui.add(egui::Button::new("PSNR").selected(self.psnr)).on_hover_text("Düz piksel hatası: her piksel farkı eşit sayılır").clicked().then(|| self.psnr = true);
            }
            ui.separator();
            ui.label("Renk:");
            ui.add(egui::Button::new("Standart (4:2:0)").selected(!self.full_chroma))
                .on_hover_text("Küçük dosya · renk koruma açık (chroma 32×32 kapalı, yumuşak kuantalama)")
                .clicked()
                .then(|| self.full_chroma = false);
            ui.add(egui::Button::new("Tam renk (4:4:4)").selected(self.full_chroma))
                .on_hover_text("Renk çözünürlüğü hiç düşürülmez — ince detaylarda ve canlı renklerde sıfır soluklaşma (dosya biraz daha büyük)")
                .clicked()
                .then(|| self.full_chroma = true);
            if self.refs.len() > 1 {
                ui.separator();
                ui.label("Karşılaştır:");
                let refs = self.refs.clone();
                for (id, name, _) in refs {
                    if ui.add(egui::Button::new(name).selected(self.refc == id)).clicked() {
                        self.refc = id;
                    }
                }
            }
            ui.separator();
            let set = self.settings();
            let Doc::Photo(p) = &self.doc else { return };
            let done = p.result.as_ref().is_some_and(|r| r.set == set);
            let label = if self.busy > 0 {
                "Oluşturuluyor…"
            } else if done {
                "Oluşturuldu ✔"
            } else if p.result.is_some() {
                "Yeniden oluştur"
            } else {
                "Oluştur"
            };
            let ready = !done && self.busy == 0;
            let mut b = egui::Button::new(egui::RichText::new(label).strong().size(15.0)).min_size(egui::vec2(140.0, 28.0));
            if ready {
                b = b.fill(egui::Color32::from_rgb(0x23, 0x68, 0xc4));
            }
            compress = ui.add_enabled(ready, b).on_hover_text("Enter").clicked() || (ready && ui.input(|i| i.key_pressed(egui::Key::Enter)));
            if p.result.is_some() && !done && self.busy == 0 {
                ui.weak("Ayarlar değişti: aşağıdaki sonuç önceki ayara ait");
            }
            if self.busy > 0 {
                ui.spinner();
            }
        });
        if compress {
            self.compress(ctx);
        }
    }

    /// The three cards: original, reference, AI.
    fn cards(&self, ui: &mut egui::Ui) {
        let Doc::Photo(p) = &self.doc else { return };
        let Some(r) = &p.result else { return };
        let c = &r.c;
        let raw = (p.shown.w * p.shown.h * 3).max(1) as f64;
        let (jb, ab) = (c.ref_file.len() as f64, c.ai.bytes.len() as f64);
        let max = jb.max(ab).max(p.file_bytes as f64).max(1.0);
        let ext = p.path.extension().and_then(|e| e.to_str()).unwrap_or("").to_uppercase();
        let w = ((ui.available_width() - 24.0) / 3.0).max(200.0);
        ui.horizontal(|ui| {
            card(ui, w, |ui| {
                ui.weak(format!("Orijinal{}", if ext.is_empty() { String::new() } else { format!(" · {ext}") }));
                ui.label(egui::RichText::new(size_text(p.file_bytes)).size(22.0).strong());
                ui.weak(format!("{}×{} · {:.1} megapiksel · sıkıştırılmamış {}", p.shown.w, p.shown.h, raw / 3e6, size_text(raw as u64)));
                ratio_bar(ui, p.file_bytes as f64, max, raw);
            });
            card(ui, w, |ui| {
                ui.weak(format!("{} · kalite %{}", c.codec.1, c.jq));
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(size_text(jb as u64)).size(22.0).strong());
                    ui.weak(format!("· ⏱ {}", secs_text(c.ref_ms, false))).on_hover_text(format!("Fotoğrafı {} ile bir kez sıkıştırma süresi", c.codec.1));
                });
                ui.weak(format!("SSIM {:.4} · PSNR {:.2} dB", c.jssim, c.jpsnr));
                ratio_bar(ui, jb, max, raw);
            });
            card(ui, w, |ui| {
                ui.weak(format!("AI ({})", mode_text(c.same_size, c.metric == "psnr", c.speed_name)));
                let saving = (1.0 - ab / jb.max(1.0)) * 100.0;
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(size_text(ab as u64)).size(22.0).strong());
                    let col = if saving > 0.5 { GOOD } else if saving < -0.5 { BAD } else { ui.visuals().text_color() };
                    ui.label(egui::RichText::new(format!("{}%{:.0}", if saving >= 0.0 { "−" } else { "+" }, saving.abs())).size(16.0).strong().color(col));
                    ui.weak(format!("· ⏱ {}", secs_text(c.ai_ms, !c.ms_alone))).on_hover_text(if c.ms_alone {
                        "Fotoğrafı seçilen ayarla AIQ ile bir kez sıkıştırma süresi"
                    } else {
                        "Fotoğrafı seçilen ayarla AIQ ile bir kez sıkıştırma süresi; aramada diğer denemelerle aynı anda ölçüldü (yani en fazla bu kadar)"
                    });
                });
                let (ds, dp) = (c.assim - c.jssim, c.apsnr - c.jpsnr);
                ui.weak(format!("SSIM {:.4} ({}) · PSNR {:.2} dB ({})", c.assim, signed(ds, 4), c.apsnr, signed(dp, 2)));
                ratio_bar(ui, ab, max, raw);
                if c.same_size && c.aq >= 100 && ab < 0.95 * jb {
                    ui.weak(format!("Not: AIQ'nun en yüksek ayarı bile bu {} dosyasından küçük, \"aynı boyut\"a ulaşılamadı.", c.codec.1));
                }
            });
        });
        let how = if c.one_shot {
            format!("örnekte arama + {} sıkıştırma", c.full_encodes)
        } else if c.probes > 0 {
            format!("{} örnek deneme + {} sıkıştırma", c.probes, c.full_encodes)
        } else {
            format!("{} deneme", c.steps)
        };
        ui.weak(format!("Toplam {:.1} sn · {how} · AIQ ayarı {}", r.secs, c.aq)).on_hover_text(if c.one_shot {
            "Çok hızlı arama: ayar fotoğrafın küçük bir örneğinde (64×64 piksellik ~160 parça) bulundu, sonra fotoğraf sıkıştırıldı.".to_string()
        } else if c.probes > 0 {
            format!("Ayar küçük örnek parçalarda {} denemeyle bulundu (fotoğrafın %{:.0}'i), sonra fotoğraf {} kez sıkıştırıldı.", c.probes, 100.0 * c.probe_share, c.full_encodes)
        } else {
            "Küçük bir fotoğrafta ayarlar doğrudan fotoğrafın tamamında denenir.".to_string()
        });
    }

    /// Row above the picture: what to compare, zoom, downloads.
    fn view_bar(&mut self, ui: &mut egui::Ui) {
        let has = matches!(&self.doc, Doc::Photo(p) if p.result.is_some());
        let refname = match &self.doc {
            Doc::Photo(p) => p.result.as_ref().map_or("JPEG", |r| r.c.codec.1),
            _ => "JPEG",
        };
        let (mut save_aiq, mut save_ref, mut save_png) = (false, false, false);
        ui.horizontal_wrapped(|ui| {
            if has {
                ui.selectable_value(&mut self.viewk, ViewKind::RefAi, format!("{refname} ↔ AI"));
                ui.selectable_value(&mut self.viewk, ViewKind::OrigAi, "Orijinal ↔ AI");
                ui.selectable_value(&mut self.viewk, ViewKind::Map, "AI'nın kararları");
                if self.viewk == ViewKind::Map {
                    let mut pct = self.map_photo * 100.0;
                    ui.add(egui::Slider::new(&mut pct, 0.0..=100.0).step_by(5.0).fixed_decimals(0).prefix("Fotoğraf %"))
                        .on_hover_text("Haritanın arkasındaki fotoğrafın ne kadar görüneceği. %0 = sadece renkler, %100 = sadece fotoğraf (renkli). Ayırıcıyla yine karşılaştırabilirsin.");
                    self.map_photo = pct / 100.0;
                }
                ui.separator();
            }
            if !matches!(self.doc, Doc::Empty) {
                let v = &mut self.view;
                if ui.button("−").on_hover_text("Uzaklaştır").clicked() {
                    let next = MAGS.iter().rev().find(|&&m| m < v.zoom - 1e-3).copied().unwrap_or(1.0);
                    zoom_to(v, next);
                }
                ui.label(egui::RichText::new(format!("{:.0}%", 100.0 * v.fit * v.zoom)).monospace())
                    .on_hover_text("Ekranda bir resim pikselinin boyutu (100% = bire bir)");
                if ui.button("+").on_hover_text("Yakınlaştır").clicked() {
                    let next = MAGS.iter().find(|&&m| m > v.zoom + 1e-3).copied().unwrap_or(16.0);
                    zoom_to(v, next);
                }
                if ui.button("1:1").on_hover_text("Bire bir (100%)").clicked() {
                    let z = (1.0 / v.fit).max(1.0);
                    zoom_to(v, z);
                }
                if ui.button("Sığdır").on_hover_text("Tüm görünüme dön (çift tıklama da aynı)").clicked() {
                    zoom_to(v, 1.0);
                }
                ui.weak("(?)").on_hover_text("Ayırıcıyı sürükle · tekerlek ya da iki parmak: yakınlaştır · yakınken sürükle: gez · çift tıkla: sığdır · Boşluk basılı: AI yerine orijinal");
            }
            if has {
                ui.separator();
                let (ab, jb, ob) = match &self.doc {
                    Doc::Photo(p) => p.result.as_ref().map_or((0, 0, 0), |r| (r.c.ai.bytes.len() as u64, r.c.ref_file.len() as u64, p.file_bytes)),
                    _ => (0, 0, 0),
                };
                let lbl = |b: u64| {
                    let v = (1.0 - b as f64 / ob.max(1) as f64) * 100.0;
                    if v >= 0.0 { format!("{}, −%{v:.0}", size_text(b)) } else { format!("{}, +%{:.0}", size_text(b), -v) }
                };
                save_aiq = ui.button(format!("💾  .aiq kaydet ({})…", lbl(ab))).on_hover_text("Boyut ve orijinal dosyaya göre küçülme").clicked();
                save_ref = ui.button(format!("💾  {refname} kaydet ({})…", lbl(jb))).on_hover_text("Boyut ve orijinal dosyaya göre küçülme").clicked();
                save_png = ui.button("🖼  AI'ı PNG kaydet…").clicked();
            }
        });
        if save_aiq {
            self.save_aiq();
        }
        if save_ref {
            self.save_ref();
        }
        if save_png {
            self.save_png();
        }
    }

    /// Legend of the decision map.
    fn legend(&self, ui: &mut egui::Ui) {
        let Doc::Photo(p) = &self.doc else { return };
        let Some(r) = &p.result else { return };
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 2.0;
            ui.weak("ince ");
            for (i, m) in self.engine.cfg.set.modes.iter().enumerate().take(8) {
                let c = SHADES[i];
                let bg = egui::Color32::from_rgb(c[0], c[1], c[2]);
                let fg = if (1..=5).contains(&i) { egui::Color32::from_rgb(11, 18, 32) } else { egui::Color32::WHITE };
                let share = r.c.share.get(i).copied().unwrap_or(0.0);
                egui::Frame::new().fill(bg).corner_radius(3.0).inner_margin(egui::Margin::symmetric(8, 3)).show(ui, |ui| {
                    ui.label(egui::RichText::new(format!("{:.1}  %{share:.1}", m.scale)).color(fg).strong().size(12.0));
                });
            }
            ui.weak(" kaba");
        });
        ui.weak("Mavi = ince niceleme (ayrıntı korunur), mor = kaba niceleme (göz fark etmeyeceği için bit tasarrufu). Sayı, blokların yüzde kaçında o gücün seçildiği.");
    }

    fn history_table(&self, ui: &mut egui::Ui) {
        if self.history.is_empty() {
            return;
        }
        egui::CollapsingHeader::new(format!("Bu oturumdaki sonuçlar ({})", self.history.len())).default_open(false).show(ui, |ui| {
            egui::ScrollArea::vertical().max_height(150.0).show(ui, |ui| {
                egui::Grid::new("hist").striped(true).spacing([18.0, 4.0]).show(ui, |ui| {
                    for h in ["Dosya", "Kalite", "Mod", "Karşılaştırılan", "Referans", "AI", "Fark", "SSIM ref / AI"] {
                        ui.strong(h);
                    }
                    ui.end_row();
                    for h in &self.history {
                        ui.label(&h.name);
                        ui.label(format!("%{}", h.level));
                        ui.label(&h.mode);
                        ui.label(h.refname);
                        ui.label(size_text(h.ref_bytes as u64));
                        ui.label(size_text(h.ai_bytes as u64));
                        ui.label(format!("%{:.0}", (1.0 - h.ai_bytes as f64 / h.ref_bytes.max(1) as f64) * 100.0));
                        ui.label(format!("{:.4} / {:.4}", h.jssim, h.assim));
                        ui.end_row();
                    }
                });
            });
        });
    }

    fn status_bar(&self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            match &self.doc {
                Doc::Empty => {
                    ui.label("AIQ v0.9 · aiq_v5 (19.9K) — yapay zekâ destekli resim sıkıştırma");
                }
                Doc::View(v) => {
                    let px = (v.shown.w * v.shown.h).max(1) as f64;
                    ui.strong(file_name(&v.path));
                    ui.label(format!("{} × {}", v.shown.w, v.shown.h));
                    ui.label(format!("{}  ({:.2} bit/piksel)", size_text(v.file_bytes), v.file_bytes as f64 * 8.0 / px));
                }
                Doc::Photo(p) => {
                    ui.strong(file_name(&p.path));
                    ui.label(format!("{} × {}", p.shown.w, p.shown.h));
                }
            }
            if !self.status.is_empty() {
                ui.separator();
                ui.weak(&self.status);
            }
        });
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.receive(ctx);
        // files dropped on the window
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().filter_map(|f| f.path.clone()).collect());
        if let Some(p) = dropped.into_iter().next() {
            self.open(ctx, p);
        }
        let hovering = ctx.input(|i| !i.raw.hovered_files.is_empty());
        let space = ctx.input(|i| i.key_down(egui::Key::Space));

        let in_gallery = matches!(self.doc, Doc::Empty) || self.show_gallery;
        egui::TopBottomPanel::top("controls").show(ctx, |ui| {
            ui.add_space(4.0);
            self.controls(ui, ctx);
            if !in_gallery {
                ui.add_space(2.0);
                self.cards(ui);
                ui.add_space(2.0);
                self.view_bar(ui);
                if self.viewk == ViewKind::Map && matches!(&self.doc, Doc::Photo(p) if p.result.is_some()) {
                    self.legend(ui);
                }
            }
            ui.add_space(4.0);
        });
        egui::TopBottomPanel::bottom("status").show(ctx, |ui| {
            ui.add_space(2.0);
            if let Some(e) = &self.error {
                ui.colored_label(BAD, e);
            }
            if let Some(t) = &self.saved {
                ui.label(egui::RichText::new(t).color(GOOD).strong());
            }
            self.history_table(ui);
            self.status_bar(ui);
            ui.add_space(2.0);
        });
        egui::CentralPanel::default().frame(egui::Frame::new().fill(canvas_fill(ctx))).show(ctx, |ui| {
            if in_gallery {
                let open_name = self.current_path().map(file_name);
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.add_space(28.0);
                    ui.vertical_centered(|ui| {
                        ui.label(egui::RichText::new("Fotoğraf deneme alanı").size(22.0).strong().color(ui.visuals().strong_text_color()));
                        ui.add_space(6.0);
                        ui.label(
                            egui::RichText::new("Bir fotoğrafı ya da .aiq dosyasını buraya sürükleyip bırak, üstteki Aç… düğmesini kullan veya aşağıdan bir örnek seç")
                                .size(14.0)
                                .color(subtle(ui)),
                        );
                        if let Some(name) = open_name {
                            ui.add_space(10.0);
                            if ui.button(format!("← Mevcut fotoğrafa dön ({name})")).clicked() {
                                self.show_gallery = false;
                            }
                        }
                    });
                    if !self.samples.is_empty() {
                        ui.add_space(18.0);
                        egui::Frame::NONE.inner_margin(egui::Margin::symmetric(24, 4)).show(ui, |ui| {
                            self.gallery(ui, ctx);
                        });
                    }
                    ui.add_space(20.0);
                });
            } else {
                match &self.doc {
                    Doc::Empty => {}
                    Doc::View(v) => image_view(ui, &v.shown, None, None, &mut self.view),
                    Doc::Photo(p) => match &p.result {
                        None => image_view(ui, &p.shown, None, None, &mut self.view),
                        Some(r) => {
                            // hold Space: the AI side shows the original
                            let (a, b, ta, tb) = match self.viewk {
                                ViewKind::RefAi => (&r.refv, &r.ai, format!("{} %{} · {}", r.c.codec.1, r.c.jq, size_text(r.c.ref_file.len() as u64)), format!("AI · {}", size_text(r.c.ai.bytes.len() as u64))),
                                ViewKind::OrigAi => (&p.shown, &r.ai, format!("Orijinal · {}", size_text(p.file_bytes)), format!("AI · {}", size_text(r.c.ai.bytes.len() as u64))),
                                ViewKind::Map => (&r.ai, &p.shown, "AI".to_string(), "AI'nın seçtiği güç".to_string()),
                            };
                            let (b, tb) = if space && self.viewk != ViewKind::Map { (&p.shown, format!("Orijinal · {}", size_text(p.file_bytes))) } else { (b, tb) };
                            // the decision map: strength colours over the photo, opacity from the slider
                            let over = (self.viewk == ViewKind::Map).then(|| (&r.map_plain, 1.0 - self.map_photo));
                            image_view(ui, a, Some((b, &ta, &tb)), over, &mut self.view);
                        }
                    },
                }
                // label while the photo is being compressed the first time
                if let Doc::Photo(p) = &self.doc {
                    if p.result.is_none() && self.busy > 0 {
                        let r = ui.max_rect();
                        ui.painter().text(r.center_top() + egui::vec2(0.0, 24.0), egui::Align2::CENTER_TOP, "Oluşturuluyor…", egui::FontId::proportional(18.0), egui::Color32::WHITE);
                    }
                }
            }
            if hovering {
                let r = ui.max_rect().shrink(8.0);
                ui.painter().rect_stroke(r, 12.0, egui::Stroke::new(3.0, egui::Color32::from_rgb(90, 170, 255)), egui::StrokeKind::Inside);
            }
        });
    }
}

/// A card (rounded box) of width `w`.
fn card(ui: &mut egui::Ui, w: f32, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::group(ui.style()).inner_margin(egui::Margin::symmetric(12, 8)).show(ui, |ui| {
        ui.set_width(w - 26.0);
        ui.vertical(add);
    });
}

/// Bar of a file's size against the largest of the three, and its ratio to the raw size.
fn ratio_bar(ui: &mut egui::Ui, b: f64, max: f64, raw: f64) {
    ui.horizontal(|ui| {
        let w = (ui.available_width() - 70.0).max(40.0);
        let (r, _) = ui.allocate_exact_size(egui::vec2(w, 6.0), egui::Sense::hover());
        let p = ui.painter();
        p.rect_filled(r, 3.0, ui.visuals().widgets.inactive.bg_fill);
        let f = (b / max).clamp(0.015, 1.0) as f32;
        p.rect_filled(egui::Rect::from_min_size(r.min, egui::vec2(r.width() * f, r.height())), 3.0, egui::Color32::from_rgb(0x2a, 0x78, 0xd6));
        ui.weak(format!("1:{:.0}", raw / b.max(1.0))).on_hover_text(format!("ham (sıkıştırılmamış) boyutun %{:.1}'i", 100.0 * b / raw));
    });
}

/// Sets the extra magnification (1 = fit), keeping the centre of the view.
fn zoom_to(v: &mut ViewState, z: f32) {
    let z = z.clamp(1.0, (32.0 / v.fit).max(1.0));
    v.pan *= z / v.zoom;
    v.zoom = z;
    if z <= 1.0 + 1e-4 {
        v.pan = egui::Vec2::ZERO;
    }
}

/// Fit-to-window image with mouse-wheel / pinch zoom around the pointer, drag to pan and
/// double-click to reset. With `cmp` = (right image, left tag, right tag) a split view: the
/// left image `a` on the left of the divider, the other on its right, both with the same
/// zoom and pan (so the divider compares the same pixels). At fit, dragging anywhere moves
/// the divider; when zoomed in, dragging near the divider moves it and elsewhere pans.
/// `over` = (layer, opacity 0..=1) drawn on top of the right-hand picture (the decision map).
fn image_view(ui: &mut egui::Ui, a: &Shown, cmp: Option<(&Shown, &str, &str)>, over: Option<(&Shown, f32)>, v: &mut ViewState) {
    let (rect, resp) = ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
    let (iw, ih) = (a.w as f32, a.h as f32);
    // small images are shown at 1:1, larger ones scaled down to fit
    let fit = (rect.width() / iw).min(rect.height() / ih).min(1.0).max(1e-4);
    v.fit = fit;
    if resp.hovered() {
        let (scroll, pinch) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
        let f = pinch * (scroll * 0.002).exp();
        if (f - 1.0).abs() > 1e-4 {
            let old = v.zoom;
            v.zoom = (v.zoom * f).clamp(1.0, (32.0 / fit).max(1.0));
            if let Some(p) = resp.hover_pos() {
                let c = rect.center() + v.pan;
                v.pan += (p - c) * (1.0 - v.zoom / old);
            }
            if v.zoom <= 1.0 + 1e-4 {
                v.pan = egui::Vec2::ZERO;
            }
        }
    }
    let scale = fit * v.zoom;
    let size = egui::vec2(iw * scale, ih * scale);
    // keep the picture over the view when zoomed in
    let lim = ((size - rect.size()) * 0.5).max(egui::Vec2::ZERO);
    v.pan = v.pan.clamp(-lim, lim);
    let img_rect = egui::Rect::from_center_size(rect.center() + v.pan, size);
    let shown = img_rect.intersect(rect);
    let div_x = |v: &ViewState| shown.left() + v.split * shown.width();
    if cmp.is_some() {
        if resp.drag_started() {
            let near = resp.interact_pointer_pos().is_some_and(|p| (p.x - div_x(v)).abs() < 14.0);
            v.moving = v.zoom <= 1.0 + 1e-4 || near;
        }
        if resp.drag_stopped() {
            v.moving = false;
        }
    }
    if resp.dragged() {
        if v.moving {
            if let Some(p) = resp.interact_pointer_pos() {
                v.split = ((p.x - shown.left()) / shown.width().max(1.0)).clamp(0.0, 1.0);
            }
        } else {
            v.pan += resp.drag_delta();
        }
    }
    if resp.double_clicked() {
        let split = v.split;
        *v = ViewState { split, fit, ..ViewState::default() };
    }
    let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
    match cmp {
        None => {
            ui.painter_at(rect).image(a.tex.id(), img_rect, uv, egui::Color32::WHITE);
        }
        Some((b, ta, tb)) => {
            let x = div_x(v);
            let left = egui::Rect::from_min_max(rect.min, egui::pos2(x, rect.max.y));
            let right = egui::Rect::from_min_max(egui::pos2(x, rect.min.y), rect.max);
            ui.painter_at(left).image(a.tex.id(), img_rect, uv, egui::Color32::WHITE);
            ui.painter_at(right).image(b.tex.id(), img_rect, uv, egui::Color32::WHITE);
            if let Some((o, alpha)) = over {
                let k = (alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
                if k > 0 {
                    ui.painter_at(right).image(o.tex.id(), img_rect, uv, egui::Color32::from_white_alpha(k));
                }
            }
            let p = ui.painter_at(rect);
            p.line_segment([egui::pos2(x, shown.top()), egui::pos2(x, shown.bottom())], egui::Stroke::new(2.0, egui::Color32::WHITE));
            let c = egui::pos2(x, shown.center().y);
            p.circle_filled(c, 16.0, egui::Color32::WHITE);
            p.text(c, egui::Align2::CENTER_CENTER, "◀▶", egui::FontId::proportional(13.0), egui::Color32::from_gray(40));
            let tag = |pos: egui::Pos2, align: egui::Align2, t: &str| {
                let g = p.layout_no_wrap(t.to_string(), egui::FontId::proportional(13.0), egui::Color32::WHITE);
                let r = align.anchor_size(pos, g.size()).expand2(egui::vec2(7.0, 3.0));
                p.rect_filled(r, 5.0, egui::Color32::from_black_alpha(170));
                p.galley(r.min + egui::vec2(7.0, 3.0), g, egui::Color32::WHITE);
            };
            tag(rect.left_top() + egui::vec2(16.0, 14.0), egui::Align2::LEFT_TOP, ta);
            tag(rect.right_top() + egui::vec2(-16.0, 14.0), egui::Align2::RIGHT_TOP, tb);
        }
    }
    if (v.zoom - 1.0).abs() > 1e-3 {
        ui.painter_at(rect).text(
            rect.right_bottom() - egui::vec2(10.0, 8.0),
            egui::Align2::RIGHT_BOTTOM,
            format!("%{:.0}", scale * 100.0),
            egui::FontId::proportional(13.0),
            ui.visuals().weak_text_color(),
        );
    }
}

/// Uploads an image as a texture (scaled down if it is larger than the GPU allows).
fn show(ctx: &egui::Context, name: &str, img: &RgbImage) -> Shown {
    let max = ctx.input(|i| i.max_texture_side).max(1024) as u32;
    let (w, h) = (img.width(), img.height());
    let scaled;
    let src = if w > max || h > max {
        let k = max as f64 / w.max(h) as f64;
        let (sw, sh) = (((w as f64 * k) as u32).clamp(1, max), ((h as f64 * k) as u32).clamp(1, max));
        scaled = image::imageops::resize(img, sw, sh, image::imageops::FilterType::Triangle);
        &scaled
    } else {
        img
    };
    let ci = egui::ColorImage::from_rgb([src.width() as usize, src.height() as usize], src.as_raw());
    // pixels stay sharp when zoomed in (to see the blocks), smooth when scaled down
    let opts = egui::TextureOptions {
        magnification: egui::TextureFilter::Nearest,
        minification: egui::TextureFilter::Linear,
        mipmap_mode: Some(egui::TextureFilter::Linear),
        ..egui::TextureOptions::LINEAR
    };
    Shown { tex: ctx.load_texture(name, ci, opts), w: w as usize, h: h as usize }
}

/// Where the window keeps its one setting (the theme): %APPDATA%\AIQ\tema.txt, else ~/.config/aiq/tema.txt.
fn theme_file() -> Option<PathBuf> {
    let base = std::env::var_os("APPDATA").map(|a| PathBuf::from(a).join("AIQ"))
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config").join("aiq")))?;
    Some(base.join("tema.txt"))
}

fn load_light() -> bool {
    theme_file().and_then(|f| std::fs::read_to_string(f).ok()).is_some_and(|s| s.trim() == "light")
}

fn save_light(light: bool) {
    if let Some(f) = theme_file() {
        if let Some(d) = f.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let _ = std::fs::write(f, if light { "light" } else { "dark" });
    }
}

/// Secondary text that stays readable in both themes (egui's weak colour is very pale when light).
fn subtle(ui: &egui::Ui) -> egui::Color32 {
    if ui.visuals().dark_mode { ui.visuals().weak_text_color() } else { egui::Color32::from_gray(100) }
}

/// Background of the picture area: near black in the dark theme, light grey in the light one.
fn canvas_fill(ctx: &egui::Context) -> egui::Color32 {
    if ctx.style().visuals.dark_mode { egui::Color32::from_gray(24) } else { egui::Color32::from_gray(232) }
}

fn set_title(ctx: &egui::Context, doc: &Doc) {
    let t = match doc {
        Doc::Empty => "AIQ".to_string(),
        Doc::View(v) => format!("{} — AIQ", file_name(&v.path)),
        Doc::Photo(p) => format!("{} — AIQ", file_name(&p.path)),
    };
    ctx.send_viewport_cmd(egui::ViewportCommand::Title(t));
}

/// "kodim06.png" -> "kodim06", "Lake-at-dawn.jpg" -> "Lake at dawn"
fn sample_label(name: &str) -> String {
    let stem = Path::new(name).file_stem().and_then(|s| s.to_str()).unwrap_or(name);
    stem.replace(['-', '_'], " ")
}

fn mode_text(same_size: bool, psnr: bool, speed: &str) -> String {
    let sp = match speed {
        "oneshot" => "çok hızlı",
        "fast" => "hızlı",
        _ => "tam arama",
    };
    if same_size {
        format!("aynı boyut · {sp}")
    } else {
        format!("aynı kalite · {} · {sp}", if psnr { "PSNR" } else { "SSIM" })
    }
}

fn secs_text(ms: f64, approx: bool) -> String {
    let t = if ms >= 1000.0 { format!("{:.1} sn", ms / 1000.0) } else { format!("{ms:.0} ms") };
    if approx { format!("≈ {t}") } else { t }
}

fn signed(v: f64, d: usize) -> String {
    format!("{}{:.*}", if v >= 0.0 { "+" } else { "−" }, d, v.abs())
}

fn file_name(p: &Path) -> String {
    p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

fn stem(p: &Path) -> String {
    p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "resim".into())
}

fn with_ext(p: PathBuf, ext: &str) -> PathBuf {
    if p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case(ext)) {
        p
    } else {
        let mut s = p.into_os_string();
        s.push(".");
        s.push(ext);
        PathBuf::from(s)
    }
}

fn size_text(b: u64) -> String {
    if b >= 1 << 20 {
        format!("{:.2} MB", b as f64 / (1u64 << 20) as f64)
    } else {
        format!("{:.1} KB", b as f64 / 1024.0)
    }
}
