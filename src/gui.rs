//! Desktop app (cargo feature "gui"): a native window that shows .aiq files and compresses
//! photos to .aiq. Opened by double-clicking the program or an .aiq file, or by dropping a
//! file on it. The heavy work runs on background threads; the window stays responsive.

use crate::select::{Mlp, Strategy};
use crate::server::{self, Matched};
use eframe::egui;
use image::RgbImage;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::Instant;

const ICON: &[u8] = include_bytes!("../assets/aiq-256.png");
const IMAGE_EXT: [&str; 3] = ["png", "jpg", "jpeg"];
const DEFAULT_LEVEL: u8 = 85;

/// Opens the window (blocks until it is closed). `first` = file to show right away.
/// Draws with wgpu (DirectX 12 / Metal / Vulkan) unless AIQ_RENDERER=glow (OpenGL), which
/// main() uses as the second try when wgpu cannot start.
pub fn run(first: Option<PathBuf>) -> Result<(), String> {
    let mut vp = egui::ViewportBuilder::default()
        .with_title("AIQ")
        .with_app_id("aiq")
        .with_inner_size([1120.0, 780.0])
        .with_min_inner_size([560.0, 380.0])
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
    result: Option<Compressed>,
    /// AIQ quality found last time (search hint)
    guess: Option<u8>,
}

struct Compressed {
    level: u8,
    m: Matched,
    shown: Shown,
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
    Encoded { job: u64, level: u8, m: Matched, secs: f64 },
    Failed { job: Option<u64>, err: String },
}

/// Zoom and pan of the image view. zoom 1 = whole image fits.
#[derive(Clone, Copy)]
struct ViewState {
    zoom: f32,
    pan: egui::Vec2,
}

impl Default for ViewState {
    fn default() -> Self {
        ViewState { zoom: 1.0, pan: egui::Vec2::ZERO }
    }
}

struct App {
    engine: Arc<Engine>,
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    doc: Doc,
    level: u8,
    show_orig: bool,
    view: ViewState,
    /// jobs running (opening a file, compressing)
    busy: usize,
    /// id of the newest compression; older results are dropped
    job: u64,
    status: String,
    error: Option<String>,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>, first: Option<PathBuf>) -> Self {
        let (tx, rx) = channel();
        let engine = Arc::new(Engine { cfg: crate::app_config(false), strat: Strategy::Model(Mlp::builtin()) });
        let mut app = App {
            engine,
            tx,
            rx,
            doc: Doc::Empty,
            level: DEFAULT_LEVEL,
            show_orig: false,
            view: ViewState::default(),
            busy: 0,
            job: 0,
            status: String::new(),
            error: None,
        };
        if let Some(p) = first {
            app.open(&cc.egui_ctx, p);
        }
        app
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
        let Doc::Photo(p) = &self.doc else { return };
        self.job += 1;
        let (job, level, img, guess, eng) = (self.job, self.level, p.orig.clone(), p.guess, self.engine.clone());
        self.status = format!("Sıkıştırılıyor (kalite {level})…");
        self.spawn(ctx, move || {
            let t = Instant::now();
            match server::match_jpeg(&img, level, &eng.cfg, &eng.strat, guess, true) {
                Ok(m) => Msg::Encoded { job, level, m, secs: t.elapsed().as_secs_f64() },
                Err(e) => Msg::Failed { job: Some(job), err: e },
            }
        });
    }

    fn receive(&mut self, ctx: &egui::Context) {
        while let Ok(msg) = self.rx.try_recv() {
            self.busy = self.busy.saturating_sub(1);
            match msg {
                Msg::Viewed { path, file_bytes, img } => {
                    let shown = show(ctx, "aiq", &img);
                    self.status = format!("{} açıldı", file_name(&path));
                    self.doc = Doc::View(Viewed { path, file_bytes, img: Arc::new(img), shown });
                    self.view = ViewState::default();
                    self.show_orig = false;
                    set_title(ctx, &self.doc);
                }
                Msg::Photo { path, file_bytes, img } => {
                    let shown = show(ctx, "orig", &img);
                    self.doc = Doc::Photo(Photo { path, file_bytes, orig: Arc::new(img), shown, result: None, guess: None });
                    self.view = ViewState::default();
                    self.show_orig = false;
                    set_title(ctx, &self.doc);
                    // compressed only when the "Sıkıştır" button is pressed
                    // (AIQ_COMPRESS_ON_OPEN=1: right away, for the automated UI tests)
                    self.status = "Kaliteyi seç ve Sıkıştır'a bas".into();
                    if std::env::var_os("AIQ_COMPRESS_ON_OPEN").is_some() {
                        self.compress(ctx);
                    }
                }
                Msg::Encoded { job, level, m, secs } => {
                    if job != self.job {
                        continue;
                    }
                    if let Doc::Photo(p) = &mut self.doc {
                        let shown = show(ctx, "aiq", &m.rgb);
                        p.guess = Some(m.q);
                        self.status = format!("Hazır ({secs:.1} sn)");
                        p.result = Some(Compressed { level, m, shown, secs });
                    }
                }
                Msg::Failed { job, err } => {
                    if job.is_some_and(|j| j != self.job) {
                        continue;
                    }
                    self.status.clear();
                    self.error = Some(err);
                }
            }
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

    fn save_aiq(&mut self) {
        let Doc::Photo(p) = &self.doc else { return };
        let Some(r) = &p.result else { return };
        let name = format!("{}.aiq", stem(&p.path));
        let mut d = rfd::FileDialog::new().set_title(".aiq olarak kaydet").add_filter("AIQ", &["aiq"]).set_file_name(name);
        if let Some(dir) = p.path.parent() {
            d = d.set_directory(dir);
        }
        if let Some(out) = d.save_file() {
            let out = with_ext(out, "aiq");
            match std::fs::write(&out, &r.m.bytes) {
                Ok(()) => self.status = format!("Kaydedildi: {}", out.display()),
                Err(e) => self.error = Some(format!("{}: {e}", out.display())),
            }
        }
    }

    fn save_png(&mut self) {
        let (img, path): (&RgbImage, &Path) = match &self.doc {
            Doc::View(v) => (v.img.as_ref(), v.path.as_path()),
            Doc::Photo(p) => match &p.result {
                Some(r) => (&r.m.rgb, p.path.as_path()),
                None => return,
            },
            Doc::Empty => return,
        };
        let mut d = rfd::FileDialog::new().set_title("PNG olarak kaydet").add_filter("PNG", &["png"]).set_file_name(format!("{}.png", stem(path)));
        if let Some(dir) = path.parent() {
            d = d.set_directory(dir);
        }
        if let Some(out) = d.save_file() {
            let out = with_ext(out, "png");
            match img.save(&out) {
                Ok(()) => self.status = format!("Kaydedildi: {}", out.display()),
                Err(e) => self.error = Some(format!("{}: {e}", out.display())),
            }
        }
    }

    fn toolbar(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.horizontal(|ui| {
            if ui.button("🗁  Aç…").on_hover_text("Bir .aiq dosyası ya da fotoğraf (PNG, JPG) aç").clicked() {
                self.open_dialog(ctx);
            }
            let mut compress = false;
            let mut save_aiq = false;
            let mut save_png = false;
            match &self.doc {
                Doc::Empty => {}
                Doc::View(_) => {
                    ui.separator();
                    save_png = ui.button("🖼  PNG olarak kaydet…").clicked();
                }
                Doc::Photo(p) => {
                    ui.separator();
                    ui.label("Kalite");
                    ui.add(egui::Slider::new(&mut self.level, 10..=100))
                        .on_hover_text("JPEG kalitesi gibi: AIQ, bu kalitedeki bir JPEG kadar iyi görünen en küçük dosyayı üretir");
                    // the button: compress at the chosen quality (again after a change)
                    let done = p.result.as_ref().is_some_and(|r| r.level == self.level);
                    let label = if self.busy > 0 {
                        "Sıkıştırılıyor…"
                    } else if done {
                        "Sıkıştırıldı ✔"
                    } else if p.result.is_some() {
                        "Yeniden sıkıştır"
                    } else {
                        "Sıkıştır"
                    };
                    let ready = !done && self.busy == 0;
                    let mut b = egui::Button::new(egui::RichText::new(label).strong()).min_size(egui::vec2(120.0, 0.0));
                    if ready {
                        b = b.fill(ui.visuals().selection.bg_fill);
                    }
                    compress = ui.add_enabled(ready, b).on_hover_text("Enter").clicked() || (ready && ui.input(|i| i.key_pressed(egui::Key::Enter)));
                    ui.separator();
                    let ready = p.result.is_some();
                    save_aiq = ui.add_enabled(ready, egui::Button::new("💾  .aiq kaydet…")).clicked();
                    save_png = ui.add_enabled(ready, egui::Button::new("🖼  PNG kaydet…")).clicked();
                    if p.result.is_some() {
                        ui.separator();
                        ui.selectable_value(&mut self.show_orig, false, "AIQ");
                        ui.selectable_value(&mut self.show_orig, true, "Orijinal").on_hover_text("Karşılaştırmak için (ya da Boşluk tuşunu basılı tut)");
                    }
                }
            }
            if self.busy > 0 {
                ui.separator();
                ui.spinner();
            }
            if compress {
                self.compress(ctx);
            }
            if save_aiq {
                self.save_aiq();
            }
            if save_png {
                self.save_png();
            }
        });
    }

    fn status_bar(&self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            match &self.doc {
                Doc::Empty => {
                    ui.label("AIQ — yapay zekâ destekli resim sıkıştırma");
                }
                Doc::View(v) => {
                    let px = (v.shown.w * v.shown.h).max(1) as f64;
                    ui.strong(file_name(&v.path));
                    ui.label(format!("{} × {}", v.shown.w, v.shown.h));
                    ui.label(format!("{}  ({:.2} bit/piksel)", size_text(v.file_bytes), v.file_bytes as f64 * 8.0 / px));
                }
                Doc::Photo(p) => {
                    let px = (p.shown.w * p.shown.h).max(1) as f64;
                    ui.strong(file_name(&p.path));
                    ui.label(format!("{} × {}", p.shown.w, p.shown.h));
                    ui.label(format!("Orijinal {}", size_text(p.file_bytes)));
                    if let Some(r) = &p.result {
                        let a = r.m.bytes.len() as f64;
                        let j = r.m.jpeg_bytes.max(1) as f64;
                        ui.separator();
                        ui.strong(format!("AIQ {}", size_text(r.m.bytes.len() as u64)));
                        ui.label(format!("({:.2} bit/piksel)", a * 8.0 / px));
                        ui.separator();
                        let pct = 100.0 * (1.0 - a / j);
                        let cmp = if pct >= 0.0 { format!("%{pct:.0} daha küçük") } else { format!("%{:.0} daha büyük", -pct) };
                        ui.label(format!("aynı kalitedeki JPEG {}, AIQ {cmp}", size_text(r.m.jpeg_bytes as u64)))
                            .on_hover_text(format!("JPEG kalite {}: PSNR {:.2} dB\nAIQ: PSNR {:.2} dB, {:.1} sn", r.level, r.m.jpeg_psnr, r.m.psnr, r.secs));
                    }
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

        egui::TopBottomPanel::top("toolbar").show(ctx, |ui| {
            ui.add_space(4.0);
            self.toolbar(ui, ctx);
            ui.add_space(4.0);
        });
        egui::TopBottomPanel::bottom("status").show(ctx, |ui| {
            ui.add_space(2.0);
            if let Some(e) = &self.error {
                ui.colored_label(egui::Color32::from_rgb(230, 80, 70), e);
            }
            self.status_bar(ui);
            ui.add_space(2.0);
        });
        egui::CentralPanel::default().frame(egui::Frame::new().fill(egui::Color32::from_gray(24))).show(ctx, |ui| {
            let shown = match &self.doc {
                Doc::Empty => None,
                Doc::View(v) => Some(&v.shown),
                Doc::Photo(p) => match (&p.result, self.show_orig || space) {
                    (Some(r), false) => Some(&r.shown),
                    _ => Some(&p.shown),
                },
            };
            match shown {
                Some(s) => image_view(ui, s, &mut self.view),
                None => {
                    ui.centered_and_justified(|ui| {
                        ui.label(
                            egui::RichText::new("Bir .aiq dosyasını ya da fotoğrafı buraya sürükleyip bırak\nveya üstteki  Aç…  düğmesini kullan")
                                .size(18.0)
                                .color(egui::Color32::from_gray(170)),
                        );
                    });
                }
            }
            // label while the photo is still being compressed the first time
            if let Doc::Photo(p) = &self.doc {
                if p.result.is_none() && self.busy > 0 {
                    let r = ui.max_rect();
                    ui.painter().text(r.center_top() + egui::vec2(0.0, 24.0), egui::Align2::CENTER_TOP, "Sıkıştırılıyor…", egui::FontId::proportional(18.0), egui::Color32::WHITE);
                }
            }
            if hovering {
                let r = ui.max_rect().shrink(8.0);
                ui.painter().rect_stroke(r, 12.0, egui::Stroke::new(3.0, egui::Color32::from_rgb(90, 170, 255)), egui::StrokeKind::Inside);
            }
        });
    }
}

/// Fit-to-window image with mouse-wheel / pinch zoom around the pointer, drag to pan and
/// double-click to reset.
fn image_view(ui: &mut egui::Ui, s: &Shown, v: &mut ViewState) {
    let (rect, resp) = ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
    let (iw, ih) = (s.w as f32, s.h as f32);
    // small images are shown at 1:1, larger ones scaled down to fit
    let fit = (rect.width() / iw).min(rect.height() / ih).min(1.0).max(1e-4);
    if resp.hovered() {
        let (scroll, pinch) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
        let f = pinch * (scroll * 0.002).exp();
        if (f - 1.0).abs() > 1e-4 {
            let old = v.zoom;
            v.zoom = (v.zoom * f).clamp(0.2, (32.0 / fit).max(1.0));
            if let Some(p) = resp.hover_pos() {
                let c = rect.center() + v.pan;
                v.pan += (p - c) * (1.0 - v.zoom / old);
            }
        }
    }
    if resp.dragged() {
        v.pan += resp.drag_delta();
    }
    if resp.double_clicked() {
        *v = ViewState::default();
    }
    let scale = fit * v.zoom;
    let r = egui::Rect::from_center_size(rect.center() + v.pan, egui::vec2(iw * scale, ih * scale));
    let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
    ui.painter_at(rect).image(s.tex.id(), r, uv, egui::Color32::WHITE);
    if (v.zoom - 1.0).abs() > 1e-3 {
        ui.painter_at(rect).text(
            rect.right_bottom() - egui::vec2(10.0, 8.0),
            egui::Align2::RIGHT_BOTTOM,
            format!("%{:.0}", scale * 100.0),
            egui::FontId::proportional(13.0),
            egui::Color32::from_gray(200),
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

fn set_title(ctx: &egui::Context, doc: &Doc) {
    let t = match doc {
        Doc::Empty => "AIQ".to_string(),
        Doc::View(v) => format!("{} — AIQ", file_name(&v.path)),
        Doc::Photo(p) => format!("{} — AIQ", file_name(&p.path)),
    };
    ctx.send_viewport_cmd(egui::ViewportCommand::Title(t));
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
