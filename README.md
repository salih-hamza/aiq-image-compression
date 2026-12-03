# AIQ v0.9 — AI-guided adaptive quantization for photos

🇹🇷 **Türkçe özet, grafikler ve kurulum: [BENIOKU.md](BENIOKU.md)** · 🌐 **Interactive Results & Curves: [Results Website](https://salih-hamza.github.io/aiq-image-compression/site/index.html)** · 🧪 **Interactive Explainer (TR): [Nasıl çalışır?](https://salih-hamza.github.io/aiq-image-compression/nasil-calisir.html)**

> **Quick jump:** [Install](#install-the-app) · [BD-Rate & Turnaround](#v09-results-at-a-glance-aiq_v5--aiq6) · [Rate–Distortion Curves](#ratedistortion-curves-all-4-metrics) · [Quality Band Savings](#quality-band-savings-q1040-to-q9197) · [Ablation & AI Share](#step-by-step-ablation-isolated-ai--rdoq) · [4:2:0 vs 4:4:4](#chroma-subsampling-420-vs-444) · [Model Card & `aiq eval`](#model-card--held-out-verification-aiq_v5) · [Speed](#encoding--decoding-speed) · [Codec Matrix](#codec-architecture-comparison) · [Visual Examples](#visual-examples-kodak) · [Build & CLI](#build--command-line)

**AIQ** is a DCT image codec written in Rust in which a tiny **encoder-only** neural network (**`aiq_v5`**, **19,912 parameters**, 251 KB) picks one of 8 **MS-SSIM** quantization strengths **for every 8×8 block of a photo**. Smooth skies, skin and sharp edges keep fine detail; foliage, gravel and complex texture compress harder. **The decoder uses zero AI** and every output is verified bit-exact (`--verify`).

![AIQ v0.9 Results Website](docs/screenshot_site.png)

---

## Install the app

Download from the **[latest release](../../releases/latest)**:

| System | File | What you get |
|---|---|---|
| **Windows** | `AIQ-Setup-windows-x64.exe` | Installer (no admin rights): Start menu entry, **.aiq opens on double-click**, "Compress with AIQ" on PNG/JPG right-click, **bundled official `libjxl v0.13.0` (`cjxl`/`djxl`)** |
| **macOS** (Apple silicon + Intel) | `AIQ-macos.dmg` | Universal `AIQ.app` + **bundled universal `libjxl v0.13.0` (`cjxl`/`djxl`)**; drag to Applications |
| **Linux** | `aiq-linux-x64.tar.gz` | Unpack and run `sh install.sh` (optional JPEG XL: install `libjxl` or set `AIQ_JXL_BIN`) |

Portable / CLI archives (`aiq-windows-x64.zip`, `aiq-macos.zip`) are included in every release. See [`docs/HOW_TO_USE.txt`](docs/HOW_TO_USE.txt) (English + Turkish).

* **Desktop & Web App (`aiq` / `aiq serve`):** Drop any PNG/JPG or pick from the built-in 4K / Kodak playground, compare **AIQ v0.9** side by side with **JPEG** or **JPEG XL** (`Same quality, smallest file` by SSIM/PSNR, or `Same size, best quality`), toggle **Standard (4:2:0)** vs **Full color (4:4:4)**, pick search speed (*Very fast* one-shot 160-tile probe / *Fast* / *Exact*), inspect the **8-colour AI decision map**, and hold **Space** to peek at the original.
* Everything runs **100% locally** on your CPU; no photos are ever uploaded.
* The full v0.9 results website and interactive explainer are compiled directly into the app at `/results/` and `/results/nasil-calisir.html`.

![AIQ v0.9 App](docs/screenshot_app.png)

---

## v0.9 Results at a Glance (`aiq_v5` / `AIQ6`)

BD-rate reports the average file-size change at **equal quality** across the full overlapping curve (**negative = smaller files**). Measured against baseline JPEG (`libjpeg`, 4:2:0, optimised Huffman) and official **JPEG XL (`libjxl v0.13.0`, `cjxl -e 7`)** with bit-exact decode checks (`--verify`). AIQ v0.9 beats JPEG XL in **16 / 16** dataset × metric cells.

![BD-Rate Overview and v0.8 to v0.9 Turnaround](docs/charts/bdrate_turnaround.png)

### Overall BD-Rate Across All 4 Datasets (`aiq_v5`, 4:2:0)

| Dataset | Images | Points | Anchor | PSNR-YUV | PSNR-RGB | SSIM | SSIMULACRA2 |
|---|---:|---:|---|---:|---:|---:|---:|
| **Tecnick 1200×1200** *(final holdout, never seen)* | 40 | 22 q | **vs JPEG XL** | **−12.88 %** | **−24.26 %** | **−8.74 %** | **−4.92 %** |
| **Tecnick 1200×1200** | 40 | 22 q | vs JPEG | −48.10 % | −60.25 % | −43.49 % | −60.79 % |
| **CLIC 2020 valid** *(never seen)* | 100 | 15 q | **vs JPEG XL** | **−1.23 %** | **−8.35 %** | **−7.19 %** | **−13.95 %** |
| **CLIC 2020 valid** | 100 | 15 q | vs JPEG | −38.12 % | −49.33 % | −39.03 % | −58.12 % |
| **6× 4K CC0 camera photos** (`samples/`) | 6 | 15 q | **vs JPEG XL** | **−9.61 %** | **−17.97 %** | **−9.46 %** | **−10.76 %** |
| **6× 4K CC0 camera photos** (`samples/`) | 6 | 15 q | vs JPEG | −44.84 % | −55.87 % | −43.19 % | −63.94 % |
| **Kodak** | 24 | 22 q | **vs JPEG XL** | **−1.75 %** | **−8.46 %** | **−5.58 %** | **−15.57 %** |
| **Kodak** | 24 | 22 q | vs JPEG | −29.17 % | −39.88 % | −29.96 % | −51.16 % |

### Generation Leap: `v0.8 (aiq_v4)` → `v0.9 (aiq_v5)` vs JPEG XL

Moving from pure-SSIM `aiq_v4` (`psnrhvs` tables) to the mixed-teacher `aiq_v5` (`AIQ_MIX = 0.45`, `AIQ_LAM_POW = 0.75`, `MS-SSIM` tables, CfL and RDOQ) eliminated the PSNR regression while pushing perceptual metrics even further ahead of JPEG XL:

| Dataset | Benchmark basis | PSNR-YUV (`v0.8 → v0.9`) | PSNR-RGB (`v0.8 → v0.9`) | SSIM (`v0.8 → v0.9`) | SSIMULACRA2 (`v0.8 → v0.9`) |
|---|---|---:|---:|---:|---:|
| **Kodak 24** | Released v0.8 → v0.9 | +21.69 → **−1.75 %** *(−23.44 pp)* | +12.59 → **−8.46 %** *(−21.05 pp)* | +1.98 → **−5.58 %** *(−7.56 pp)* | −9.71 → **−15.57 %** *(−5.86 pp)* |
| **Kodak 24** | Same v0.9 binary | +13.78 → **−1.75 %** *(−15.53 pp)* | +8.99 → **−8.46 %** *(−17.45 pp)* | −0.98 → **−5.58 %** *(−4.60 pp)* | −11.06 → **−15.57 %** *(−4.51 pp)* |
| **CLIC 2020 (100)** | Same v0.9 binary | +15.95 → **−1.23 %** *(−17.18 pp)* | +11.10 → **−8.35 %** *(−19.45 pp)* | −3.55 → **−7.19 %** *(−3.64 pp)* | −9.79 → **−13.95 %** *(−4.16 pp)* |
| **6× 4K CC0** | Same v0.9 binary | +2.90 → **−9.61 %** *(−12.51 pp)* | +0.50 → **−17.97 %** *(−18.47 pp)* | −4.31 → **−9.46 %** *(−5.15 pp)* | −6.07 → **−10.76 %** *(−4.69 pp)* |
| **Tecnick 40** | Same JSON run | −7.39 → **−12.88 %** *(−5.49 pp)* | −21.94 → **−24.26 %** *(−2.32 pp)* | −8.44 → **−8.74 %** *(−0.30 pp)* | −4.16 → **−4.92 %** *(−0.76 pp)* |

---

## Rate–Distortion Curves (All 4 Metrics)

Every chart below is generated directly from `docs/data/v09_*.json` via [`scripts/generate_readme_charts.py`](scripts/generate_readme_charts.py). **Top-left = higher quality at smaller bit rate (bpp).** For interactive hover tooltips and full-range zoom, open the [live results website](https://salih-hamza.github.io/aiq-image-compression/site/index.html).

### SSIMULACRA2 (Perceptual)

![Rate-Distortion Curves — SSIMULACRA2](docs/charts/curves_ssimulacra2.png)

### SSIM (Structural)

![Rate-Distortion Curves — SSIM](docs/charts/curves_ssim.png)

### PSNR-RGB (dB)

![Rate-Distortion Curves — PSNR-RGB](docs/charts/curves_psnr_rgb.png)

### PSNR-YUV (dB)

![Rate-Distortion Curves — PSNR-YUV](docs/charts/curves_psnr_yuv.png)

---

## Quality Band Savings (`q10–40` to `q91–97`)

Full-curve BD-rate averages every quality point together. Breaking the curve into JPEG quality bands shows **where** AIQ v0.9 shines and where JPEG XL catches up: AIQ dominates **low (`q10–40`) and web (`q45–75`) bit rates** on all metrics, stays neck-and-neck at **phone quality (`q78–90`)**, while JPEG XL pulls slightly ahead in perceptual SSIMULACRA2 at **near-lossless (`q91–97`)** (whereas AIQ remains stronger in PSNR-RGB on Tecnick and 4K).

![Quality Band Savings Overview](docs/charts/bands_overview.png)

> **Overlap note (`n`):** In `q10–40`, JPEG XL's minimum tested `q=5` already produces higher quality than JPEG `q=10` on most scenes, so exact curve overlap counts are listed in parentheses whenever `n < total images`.

### Equal-Quality Savings vs Baseline JPEG (All 4 Datasets)

| Dataset | Method | Metric | `q10–40` (Low) | `q45–75` (Web) | `q78–90` (Phone) | `q91–97` (High) |
|---|---|---|---:|---:|---:|---:|
| **Tecnick 40** | **AIQ v0.9 (4:2:0)** | SSIMULACRA2 | **−56.3 %** | −45.3 % | −48.3 % | −60.8 % |
| **Tecnick 40** | JPEG XL v0.13 | SSIMULACRA2 | −45.4 % *(n=2)* | **−45.9 %** | **−50.9 %** | **−62.7 %** |
| **Tecnick 40** | **AIQ v0.9 (4:2:0)** | SSIM | **−46.8 %** | **−34.2 %** | **−32.3 %** | **−40.7 %** *(n=27)* |
| **Tecnick 40** | JPEG XL v0.13 | SSIM | −29.3 % *(n=16)* | −33.2 % | −31.4 % | −28.8 % |
| **Tecnick 40** | **AIQ v0.9 (4:2:0)** | PSNR-RGB | **−58.2 %** | **−54.7 %** | **−56.3 %** | **−61.2 %** |
| **Tecnick 40** | JPEG XL v0.13 | PSNR-RGB | −27.5 % *(n=12)* | −36.7 % | −39.7 % | −49.0 % |
| **CLIC 100** | **AIQ v0.9 (4:2:0)** | SSIMULACRA2 | **−57.0 %** | **−40.1 %** | **−35.4 %** | −41.1 % *(n=96)* |
| **CLIC 100** | JPEG XL v0.13 | SSIMULACRA2 | −23.8 % *(n=9)* | −34.9 % | −35.0 % | **−43.8 %** |
| **CLIC 100** | Same codec, no AI | SSIMULACRA2 | −52.9 % *(n=88)* | −38.7 % | −35.4 % | −41.1 % |
| **CLIC 100** | **AIQ v0.9 (4:2:0)** | SSIM | **−41.5 %** *(n=97)* | **−29.2 %** | −26.6 % | **−32.9 %** *(n=94)* |
| **CLIC 100** | JPEG XL v0.13 | SSIM | −21.0 % *(n=56)* | −27.5 % | **−31.2 %** | −32.7 % |
| **CLIC 100** | **AIQ v0.9 (4:2:0)** | PSNR-RGB | **−52.5 %** | **−43.0 %** | **−37.9 %** | −37.7 % |
| **CLIC 100** | JPEG XL v0.13 | PSNR-RGB | −27.5 % *(n=40)* | −35.5 % | −36.1 % | **−38.2 %** |
| **6× 4K CC0** | **AIQ v0.9 (4:2:0)** | SSIMULACRA2 | **−62.6 %** | **−47.0 %** | −42.8 % | −47.0 % *(n=5)* |
| **6× 4K CC0** | JPEG XL v0.13 | SSIMULACRA2 | −26.8 % *(n=1)* | −42.2 % | **−43.0 %** | **−49.2 %** |
| **6× 4K CC0** | Same codec, no AI | SSIMULACRA2 | −50.0 % *(n=3)* | −45.7 % | −43.0 % | −44.3 % |
| **6× 4K CC0** | **AIQ v0.9 (4:2:0)** | SSIM | **−45.4 %** | **−37.4 %** | −31.0 % | **−17.1 %** *(n=2)* |
| **6× 4K CC0** | JPEG XL v0.13 | SSIM | −25.7 % *(n=4)* | −33.2 % | **−32.8 %** | −12.1 % *(n=3)* |
| **6× 4K CC0** | **AIQ v0.9 (4:2:0)** | PSNR-RGB | **−56.6 %** | **−49.3 %** | **−47.4 %** | **−49.0 %** *(n=5)* |
| **6× 4K CC0** | JPEG XL v0.13 | PSNR-RGB | −32.6 % *(n=3)* | −37.0 % | −40.4 % | −41.4 % |
| **Kodak 24** | **AIQ v0.9 (4:2:0)** | SSIMULACRA2 | **−46.3 %** | **−30.8 %** | −30.5 % | −37.7 % |
| **Kodak 24** | JPEG XL v0.13 | SSIMULACRA2 | −19.2 % *(n=6)* | −26.5 % | **−31.2 %** | **−41.5 %** |
| **Kodak 24** | Same codec, no AI | SSIMULACRA2 | −44.5 % | −29.3 % | −29.1 % | −37.5 % |
| **Kodak 24** | **AIQ v0.9 (4:2:0)** | SSIM | **−28.0 %** | **−25.8 %** | −23.8 % | −26.4 % |
| **Kodak 24** | JPEG XL v0.13 | SSIM | −12.6 % *(n=23)* | −24.2 % | **−30.0 %** | **−31.5 %** |
| **Kodak 24** | **AIQ v0.9 (4:2:0)** | PSNR-RGB | **−42.4 %** | **−34.0 %** | −30.1 % | −29.7 % |
| **Kodak 24** | JPEG XL v0.13 | PSNR-RGB | −20.7 % *(n=14)* | −29.2 % | **−31.0 %** | **−32.8 %** |

### Direct Head-to-Head Band Delta: `AIQ v0.9 (4:2:0)` vs `JPEG XL v0.13`

*(Negative = AIQ file is smaller than JPEG XL at identical quality inside that JPEG quality band.)*

| Dataset | Metric | `q10–40` (Low) | `q45–75` (Web) | `q78–90` (Phone) | `q91–97` (High) |
|---|---|---:|---:|---:|---:|
| **Tecnick 40** | SSIMULACRA2 | **−4.04 %** *(n=2)* | +1.21 % | +5.83 % | +6.31 % |
| **Tecnick 40** | SSIM | **−9.69 %** *(n=16)* | **−1.08 %** | **−0.62 %** | **−14.43 %** *(n=27)* |
| **Tecnick 40** | PSNR-RGB | **−29.09 %** *(n=12)* | **−25.98 %** | **−25.09 %** | **−21.67 %** |
| **CLIC 100** | SSIMULACRA2 | **−19.56 %** *(n=9)* | **−7.79 %** | **−0.12 %** | +5.49 % *(n=96)* |
| **CLIC 100** | SSIM | **−14.58 %** *(n=56)* | **−2.19 %** | +6.96 % | **−0.66 %** *(n=94)* |
| **CLIC 100** | PSNR-RGB | **−18.50 %** *(n=40)* | **−11.91 %** | **−2.91 %** | +0.98 % |
| **6× 4K CC0** | SSIMULACRA2 | **−17.08 %** *(n=1)* | **−8.28 %** | +0.23 % | +7.91 % *(n=5)* |
| **6× 4K CC0** | SSIM | **−10.63 %** *(n=4)* | **−6.88 %** | +2.71 % | **−6.07 %** *(n=2)* |
| **6× 4K CC0** | PSNR-RGB | **−19.71 %** *(n=3)* | **−19.29 %** | **−13.02 %** | **−10.76 %** *(n=5)* |
| **Kodak 24** | SSIMULACRA2 | **−20.99 %** *(n=6)* | **−5.46 %** | +1.35 % | +6.85 % |
| **Kodak 24** | SSIM | **−16.84 %** *(n=23)* | **−2.12 %** | +8.90 % | +7.44 % |
| **Kodak 24** | PSNR-RGB | **−20.64 %** *(n=14)* | **−6.58 %** | +1.45 % | +4.80 % |

---

## Step-by-Step Ablation, Isolated AI & RDOQ

Every feature inside `AIQ6` was toggled incrementally on **Kodak 24 (22 quality points, BD-rate vs JPEG)** so the classical codec gain and the neural network gain are completely separated.

![Step-by-Step Ablation Waterfall](docs/charts/ablation_waterfall.png)

### Kodak 24 Incremental Ablation (BD-Rate vs JPEG)

| # | Codec configuration | Type | PSNR-YUV | PSNR-RGB | SSIM | Δ SSIM | SSIMULACRA2 | Δ S2 |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Base AIQ (`8×8` DCT + arithmetic range coder) | Codec | −23.82 % | −26.94 % | −21.96 % | — | −31.19 % | — |
| 2 | `+` Long-ramp deblocking filter (`~db`) | Codec | −25.12 % | −28.57 % | −23.49 % | −1.53 pp | −35.77 % | −4.58 pp |
| 3 | `+` `16×16` large blocks (`~16`) | Codec | −24.02 % | −26.79 % | −22.80 % | +0.69 pp | −27.08 % | +8.69 pp |
| 4 | `+` `32×32` blocks & edge-preserving filter (`~32~epf`) | Codec | −26.68 % | −29.83 % | −24.70 % | −1.90 pp | −29.34 % | −2.26 pp |
| 5 | `+` Gradient restoration & fine DC (`~gr~dcf`) | Codec | −27.31 % | −31.12 % | −24.42 % | +0.28 pp | −35.06 % | −5.72 pp |
| 6 | `+` Chroma-from-luma (`~cfl`) | Codec | −27.17 % | −33.10 % | −24.17 % | +0.25 pp | −35.47 % | −0.41 pp |
| 7 | `+` MS-SSIM base table (`fixed0@msssim:1.2`, **no AI**) | Codec | **−30.27 %** | **−39.95 %** | −24.43 % | −0.26 pp | −46.54 % | −11.07 pp |
| 8 | **`+` Per-block AI selection (`aiq_v5`, 8 scales)** | **AI** | −29.17 % | −39.88 % | **−29.96 %** | **−5.53 pp** | **−51.16 %** | **−4.62 pp** |

### Isolated AI Contribution Across 3 Datasets (Same v0.9 Codec: `fixed0@msssim:1.2` → `aiq_v5`)

| Dataset | Anchor | PSNR-YUV (`no AI → AI`) | PSNR-RGB (`no AI → AI`) | SSIM (`no AI → AI`) | SSIMULACRA2 (`no AI → AI`) |
|---|---|---:|---:|---:|---:|
| **Kodak 24** | vs JPEG | −30.27 → −29.17 % *(+1.10 pp)* | −39.95 → −39.88 % *(+0.07 pp)* | −24.43 → **−29.96 %** *(−5.53 pp)* | −46.54 → **−51.16 %** *(−4.62 pp)* |
| **CLIC 2020 (100)** | vs JPEG | −36.77 → **−38.12 %** *(−1.35 pp)* | −46.58 → **−49.33 %** *(−2.75 pp)* | −32.59 → **−39.03 %** *(−6.44 pp)* | −52.54 → **−58.12 %** *(−5.58 pp)* |
| **6× 4K CC0** | vs JPEG | −41.43 → **−44.84 %** *(−3.41 pp)* | −52.73 → **−55.87 %** *(−3.14 pp)* | −34.63 → **−43.19 %** *(−8.56 pp)* | −57.72 → **−63.94 %** *(−6.22 pp)* |
| **Kodak 24** | vs JPEG XL | −4.39 → −1.75 % | −9.85 → −8.46 % | +0.67 → **−5.58 %** *(−6.25 pp)* | −12.06 → **−15.57 %** *(−3.51 pp)* |
| **CLIC 2020 (100)** | vs JPEG XL | −3.42 → −1.23 % | −7.82 → **−8.35 %** | −1.95 → **−7.19 %** *(−5.24 pp)* | −11.98 → **−13.95 %** *(−1.97 pp)* |
| **6× 4K CC0** | vs JPEG XL | −8.50 → **−9.61 %** | −14.59 → **−17.97 %** | −6.53 → **−9.46 %** *(−2.93 pp)* | −11.24 → −10.76 % |

### Isolated RDOQ Contribution (Kodak 24, full `aiq_v5` v0.9, BD-Rate vs JPEG)

| Setting | PSNR-YUV | PSNR-RGB | SSIM | SSIMULACRA2 |
|---|---:|---:|---:|---:|
| Without RDOQ (`λ = 0`) | −28.52 % | −39.41 % | −29.34 % | −49.62 % |
| **With RDOQ (`λ = 0.03`, default)** | **−29.17 %** | **−39.88 %** | **−29.96 %** | **−51.16 %** |
| **Delta** | **−0.65 pp** | **−0.47 pp** | **−0.62 pp** | **−1.54 pp** |

---

## Chroma Subsampling: `4:2:0` vs `4:4:4`

Default **`4:2:0`** delivers maximum compression for camera photos. Optional **`4:4:4`** (`--444` on CLI or *Full color* toggle in the app) keeps full chroma resolution for saturated red text, UI screenshots and graphics at a bit-rate cost:

| Dataset | Mode | vs JPEG (`YUV / RGB / SSIM / S2`) | vs JPEG XL (`YUV / RGB / SSIM / S2`) |
|---|---|---|---|
| **Kodak 24** | **4:2:0** *(default)* | **−29.17 / −39.88 / −29.96 / −51.16 %** | **−1.75 / −8.46 / −5.58 / −15.57 %** |
| **Kodak 24** | 4:4:4 *(full chroma)* | −10.76 / −31.39 / −10.04 / −42.41 % | +23.54 / +1.75 / +21.19 / **−3.83 %** |
| **CLIC 100** | **4:2:0** *(default)* | **−38.12 / −49.33 / −39.03 / −58.12 %** | **−1.23 / −8.35 / −7.19 / −13.95 %** |
| **CLIC 100** | 4:4:4 *(full chroma)* | −19.01 / −41.25 / −17.55 / −48.22 % | +30.28 / +2.09 / +26.86 / +4.03 % |
| **6× 4K CC0** | **4:2:0** *(default)* | **−44.84 / −55.87 / −43.19 / −63.94 %** | **−9.61 / −17.97 / −9.46 / −10.76 %** |
| **6× 4K CC0** | 4:4:4 *(full chroma)* | −22.85 / −48.41 / −18.42 / −52.18 % | +27.33 / **−9.53** / +30.71 / +12.47 % |

---

## Model Card & Held-Out Verification (`aiq_v5`)

![Model Evaluation Regret and 4K Throughput](docs/charts/model_and_speed.png)

### How `AIQ6` Pipeline Works

```text
RGB (ICC→sRGB, EXIF upright)
  → YCbCr (4:2:0 default, optional 4:4:4)
  → 8×8 / 16×16 / 32×32 DCT (rate-distortion block size choice)
  → aiq_v5 MLP (86 → 128 → 64 → 8, 19,912 params) picks 1 of 8 MS-SSIM scales
  → Quantization + RDOQ (λ = 0.03)
  → Neighbour DC prediction + AC sign prediction + CfL (chroma-from-luma)
  → Context-adaptive binary range coder (256-row parallel strips) → .aiq (AIQ6)

Decoder (ZERO AI, bit-exact):
  → Parallel strip decode → Inverse DCT → Gradient restoration + Fine DC
  → Edge-preserving filter (EPF) → Long-ramp deblocking → sRGB
```

### Summary Card (`models/aiq_v5.txt`)

| Property | Value |
|---|---|
| Release / Model / Format | **v0.9** · **`aiq_v5`** · **`AIQ6`** |
| Architecture | Fully-connected MLP: **`86 → 128 → 64 → 8`** (ReLU) |
| Total Parameters | **`19,912`** (`19,712` weights + `200` biases) |
| Compute (encoder-only) | **`19,712`** MACs per 8×8 block (`~5.54 G` MACs on a 12 MP 4:2:0 photo) |
| Decoder AI compute | **`0`** (decoder only reads the stored `0..7` table index) |
| Weight file | [`models/aiq_v5.txt`](models/aiq_v5.txt) — **251 KB** plain text (`256,888 B`, compiled into binary) |
| Quantization tables (8 scales) | `msssim:0.5, 0.7, 0.9, 1.2, 1.6, 2.1, 2.8, 3.7` |
| Teacher objective | `J = D + λ·R`, `D = 0.55·(1−SSIM) + 0.45·SSE` (`AIQ_MIX = 0.45`), `λ ∝ (mean step²)^0.75 = step^1.5` (`AIQ_LAM_POW = 0.75`) |
| Training set & recipe | 3,000 photos × 9 qualities ≈ **9M blocks**, PyTorch (Colab L4), 15 epochs, AdamW + OneCycleLR, expected regret + `0.1 × CE` |

### Layer-by-Layer Parameter Math

| Layer | Shape (`in → out`) | Activation | Weights (MACs) | Biases | Total Params |
|---|---|---|---:|---:|---:|
| Dense 1 | `86 → 128` | ReLU | 11,008 | 128 | 11,136 |
| Dense 2 | `128 → 64` | ReLU | 8,192 | 64 | 8,256 |
| Output | `64 → 8` | Linear (argmax) | 512 | 8 | 520 |
| **Total** | **`86 → 128 → 64 → 8`** | — | **19,712** | **200** | **19,912** |

### Exact 86 Input Features (`src/select.rs`)

| Indices | Count | Feature group | Description |
|---|---:|---|---|
| `0` | 1 | DC residual | `√(\|DC − DC_pred\| / step[0])` |
| `1..63` | 63 | AC spectrum | `√(\|DCT[i]\| / step[i])` for all 63 AC coefficients |
| `64..67` | 4 | Context scalars | Plane kind (`Y/Cb/Cr`), quality `q / 100`, block mean brightness, global image texture |
| `68..76` | 9 | Left neighbour mode | One-hot encoding of left block's chosen table (`0..7` + none/border) |
| `77..85` | 9 | Above neighbour mode | One-hot encoding of above block's chosen table (`0..7` + none/border) |
| **Total** | **86** | — | Computed in microseconds on encoder side only |

### Held-Out `aiq eval` Across Model Generations (Kodak 24 + CLIC, 9 Qualities)

Each model is evaluated on unseen blocks against its **own** table family and teacher (`q = 10, 25, 40, 55, 70, 82, 90, 95, 98`):

| Model | Release | Table family | Unseen blocks | Oracle match | Model regret | Best single fixed mode | Regret reduction |
|---|---|---|---:|---:|---:|---|---:|
| **`aiq_v5`** | **v0.9** | **`msssim` × 8** | **827,186** | **85.1 %** | **1.313 bit/blk** | mode 7 (`11.090 bit/blk`, 59.4 %) | **8.4× lower** |
| `aiq_v4` | v0.5–v0.8 | `psnrhvs` × 8 | 827,186 | 78.6 % | 11.356 bit/blk | mode 2 (`39.574 bit/blk`, 3.1 %) | 3.5× lower |
| `aiq_v3` | v0.3–v0.4 | `flat` × 8 | 828,553 | 82.1 % | 3.081 bit/blk | mode 5 (`29.642 bit/blk`, 9.4 %) | 9.6× lower |

<details>
<summary><b>All 8 fixed-mode baselines for <code>aiq_v5</code> (827,186 unseen blocks)</b></summary>

| Strategy | Table scale | Mean regret (`bit/blk`) | Oracle agreement |
|---|---|---:|---:|
| Always mode 0 | `msssim:0.5` *(finest)* | 60.227 | 0.3 % |
| Always mode 1 | `msssim:0.7` | 46.754 | 0.6 % |
| Always mode 2 | `msssim:0.9` | 37.999 | 1.2 % |
| Always mode 3 | `msssim:1.2` | 29.633 | 2.3 % |
| Always mode 4 | `msssim:1.6` | 22.177 | 5.2 % |
| Always mode 5 | `msssim:2.1` | 17.645 | 10.1 % |
| Always mode 6 | `msssim:2.8` | 14.761 | 20.7 % |
| Always mode 7 | `msssim:3.7` *(coarsest)* | 11.090 | 59.4 % |
| **`aiq_v5` MLP** | **Adaptive (`0..7` per block)** | **1.313** | **85.1 %** |

</details>

---

## Encoding & Decoding Speed

Median wall-clock latency across **`q = 40..95` (`encode / decode ms per megapixel`)**. On large images (**4K** and **Tecnick**), AIQ's 256-row parallel strips scale cleanly across CPU cores. Note that on **Kodak** and **CLIC** inside Google Colab, parallel per-image benchmarking causes thread contention, and `cjxl`/`djxl` runs with `--num_threads 1` per image.

| Dataset | Baseline JPEG | JPEG XL (`cjxl -e 7`) | **AIQ v0.9 (`4:2:0`)** | AIQ v0.9 (`4:4:4`) | Same codec, no AI |
|---|---:|---:|---:|---:|---:|
| **6× 4K CC0** | 22.6 / 7.9 | 615.4 / 136.4 | **608.4 / 89.6** | 1160.0 / 157.5 | 448.8 / 89.7 |
| **Tecnick 40** | 19.9 / 6.7 | 535.1 / 185.1 | **577.5 / 134.8** | — | — |
| **CLIC 100** *(Colab parallel)* | 34.0 / 13.4 | 903.7 / 208.8 | **1541.6 / 313.5** | 2734.5 / 506.2 | 1359.3 / 273.1 |
| **Kodak 24** *(Colab parallel)* | 39.9 / 16.3 | 1002.0 / 237.4 | **1977.2 / 283.1** | 3270.2 / 607.1 | 1532.8 / 278.6 |

*(Notice that on 4K, **`aiq_v5` decoding is identical to no-AI decoding (`89.6` vs `89.7 ms/MP`)** because there is zero AI in the decoder.)*

---

## Codec Architecture Comparison

| Capability | Baseline JPEG (`libjpeg`) | **AIQ v0.9 (`AIQ6`)** | JPEG XL (`libjxl v0.13.0`) |
|---|---|---|---|
| Transform sizes | `8×8` DCT only | `8×8`, `16×16`, `32×32` DCT | VarDCT (`8×8` up to `256×256` + rect) + Modular |
| Per-block quantization | Single global table | **Encoder-only MLP (`aiq_v5`, 8 MS-SSIM scales)** | Butteraugli adaptive quantization field |
| Colour space / chroma | YCbCr `4:2:0` / `4:4:4` | YCbCr `4:2:0` (default) / `4:4:4` + CfL | XYB perceptual colour space + CfL |
| Entropy coding | Huffman | Context-adaptive binary range coder | ANS / rANS + LZ77 + Brotli-style contexts |
| Quantization refinement | Scalar rounding | **RDOQ (`λ = 0.03`)** + AC sign pred | Trellis / perceptual error diffusion |
| Loop / post filters | None | Deblocking + EPF + fine DC + gradient restore | Gaborish + EPF (3 passes) |
| Parallelism | Serial scan | **256-row parallel strips** | 256×256 groups + SIMD |
| Lossless / HDR / Alpha / Anim | No *(baseline)* | No *(lossy 8-bit sRGB only)* | **Yes** |
| Decoder AI overhead | None | **None (0 AI)** | None |
| Browser / OS support | Universal | Requires AIQ app or CLI | Growing (Safari, Firefox flag, tools) |

---

## Visual Examples (Kodak)

### 3-Way Comparison Preview (`kodim23` — Equal SSIM vs JPEG `q85` + 8-Colour AI Map)

| JPEG `q85` (`57,971 B`) | JPEG XL `q85` (`40,889 B`) | **AIQ v0.9 `q96` (`48,533 B`)** | 8-Colour AI Decision Map |
|---|---|---|---|
| ![kodim23 JPEG q85](docs/site/pics/kodim23_jpeg.png) | ![kodim23 JPEG XL](docs/site/pics/kodim23_jxl_same_quality.png) | ![kodim23 AIQ v0.9](docs/site/pics/kodim23_ai_same_quality.png) | ![kodim23 AI map](docs/site/pics/kodim23_ai_map.png) |

### 3-Way Metrics: Equal SSIM & Equal Size (`docs/site/pics/pics.js`)

| Image | Variant | `q` | Size (bytes) | vs JPEG | SSIM | PSNR-RGB | SSIMULACRA2 |
|---|---|---:|---:|---:|---:|---:|---:|
| **`kodim23`** | JPEG baseline | 85 | 57,971 B | 0.0 % | 0.9694 | 38.24 dB | 80.29 |
| **`kodim23`** | **AIQ v0.9 (equal SSIM)** | 96 | 48,533 B | **−16.3 %** | 0.9713 | **39.82 dB** | **84.64** |
| **`kodim23`** | JPEG XL (equal SSIM) | 85 | **40,889 B** | **−29.5 %** | 0.9702 | 38.14 dB | 84.30 |
| **`kodim23`** | **AIQ v0.9 (equal size)** | 97 | 61,282 B | +5.7 % | 0.9771 | **40.64 dB** | 86.79 |
| **`kodim23`** | JPEG XL (equal size) | 90 | 56,730 B | −2.1 % | **0.9777** | 39.50 dB | **87.59** |
| **`kodim03`** | JPEG baseline | 85 | 61,259 B | 0.0 % | 0.9726 | 38.38 dB | 79.82 |
| **`kodim03`** | **AIQ v0.9 (equal SSIM)** | 96 | 54,215 B | **−11.5 %** | **0.9776** | **40.49 dB** | **85.27** |
| **`kodim03`** | JPEG XL (equal SSIM) | 83 | **43,899 B** | **−28.3 %** | 0.9737 | 38.06 dB | 81.70 |
| **`kodim03`** | **AIQ v0.9 (equal size)** | 97 | 65,691 B | +7.2 % | 0.9830 | **41.60 dB** | **87.46** |
| **`kodim03`** | JPEG XL (equal size) | 90 | 62,146 B | +1.4 % | **0.9834** | 39.76 dB | 87.37 |

### Included Example Folders ([`examples/`](examples/))

Every folder includes `original.png`, `jpeg_q85.jpg`, `aiq.aiq` (`AIQ6`), bit-exact `aiq_decoded.png` and an 8-colour `aiq_block_map.png` (AIQ matched at equal-or-better SSIM vs JPEG `q85`):

| Image | AIQ `q` | JPEG `q85` | AIQ v0.9 | Saving | SSIM (`JPEG → AIQ`) | PSNR (`JPEG → AIQ`) |
|---|---:|---:|---:|---:|---|---|
| [`kodim03`](examples/kodim03/) | 96 | 61,259 B | 54,215 B | **−11.5 %** | 0.9726 → 0.9776 | 38.38 → 40.49 dB |
| [`kodim07`](examples/kodim07/) | 94 | 72,183 B | 52,666 B | **−27.0 %** | 0.9780 → 0.9792 | 37.74 → 38.68 dB |
| [`kodim15`](examples/kodim15/) | 93 | 71,956 B | 54,617 B | **−24.1 %** | 0.9612 → 0.9630 | 36.65 → 37.49 dB |
| [`kodim23`](examples/kodim23/) | 96 | 57,971 B | 48,533 B | **−16.3 %** | 0.9694 → 0.9713 | 38.24 → 39.82 dB |

---

## Build & Command Line

```sh
# Desktop app (native egui window) + CLI + embedded /results/ website
cargo build --release --features gui

# CLI + browser app only (lighter build)
cargo build --release
./target/release/aiq serve      # opens http://127.0.0.1:8099 and /results/

# Compress / decompress with v0.9 release settings (add --444 for full chroma)
./target/release/aiq encode photo.png photo.aiq --q 85 --metric ssim --k 0.08 --strip 256 \
    --deblock --big --big32 --epf --grad --dcfine --cfl \
    --tables "msssim:0.5,msssim:0.7,msssim:0.9,msssim:1.2,msssim:1.6,msssim:2.1,msssim:2.8,msssim:3.7" \
    --mode model=models/aiq_v5.txt
./target/release/aiq decode photo.aiq photo_decoded.png
```

To reproduce all measurements against JPEG and JPEG XL on Google Colab, run [`scripts/AIQ_v09_Tam_Olcum.ipynb`](scripts/AIQ_v09_Tam_Olcum.ipynb) (or local [`scripts/reproduce.ps1`](scripts/reproduce.ps1)). To regenerate site data & README charts from the raw JSONs:

```sh
python scripts/build_site_data.py --check
python scripts/generate_readme_charts.py
```

---

## Repository Layout

| Path | Description |
|---|---|
| `src/codec.rs` | `8/16/32` DCT, RDOQ, CfL, neighbour/sign prediction, `AIQ6` parallel strips & filters |
| `src/deblock.rs` | Decoder-side EPF and long-ramp deblocking filters |
| `src/rc.rs` | Context-adaptive binary range coder (fast-start contexts) |
| `src/dct.rs` | Orthonormal `8×8`, `16×16` and `32×32` DCT + zigzag scan |
| `src/quant.rs` | 9 base quantization tables (incl. MS-SSIM), table sets, `λ` scaling |
| `src/color.rs` | YCbCr `4:2:0` / `4:4:4`, XYB prototype, PSNR, color-aware SSIM |
| `src/select.rs` | Selection strategies (`fixed`/`oracle`/`rule`/MLP), 86 features, `aiq_v5` inference |
| `src/dataset.rs` | Binary format for oracle training samples |
| `src/train.rs` | Burn GPU/CPU trainer (`--features train`) |
| `src/metrics.rs` | Cubic BD-rate and equal-quality band savings |
| `src/server.rs` | Local web app (`tiny_http`), one-shot `probe_q` search, embedded `/results/` |
| `src/gui.rs` | Native desktop app (`eframe` / `egui`, `--features gui`) |
| `src/main.rs` | CLI (`encode`, `decode`, `bench`, `gen-data`, `eval`, `train`, `sitepics`, `serve`) |
| `app/index.html` | Browser app UI (compiled into binary) |
| `models/` | `aiq_v5.txt` (v0.9, 251 KB), `aiq_v4.txt` (v0.8), `aiq_v3.txt` (v0.4) |
| `samples/` | 6 CC0 4K camera photos for the built-in playground |
| `examples/` | 4 Kodak examples (`AIQ6`, JPEG `q85`, decoded PNG, 8-colour decision map) |
| `docs/site/` | Live v0.9 results website (interactive curves, model card, idea, learn, 3-way slider) |
| `docs/charts/` | 8 auto-generated dark-themed PNG charts embedded in this README |
| `docs/nasil-calisir.html` | Interactive Turkish codec explainer & live browser demos |
| `docs/data/` | Verified JSON & CSV benchmark logs (see [`docs/data/README.md`](docs/data/README.md)) |
| `scripts/` | `build_site_data.py`, `generate_readme_charts.py`, `AIQ_v09_Tam_Olcum.ipynb`, `reproduce.ps1` |

---

## Honest Limitations

* **Lossy sRGB only:** No lossless mode, HDR / 10-bit+, animation or alpha channel yet (unlike JPEG XL).
* **Custom container:** `.aiq` files require the AIQ app or CLI to view (not built into browsers or phones).
* **High-quality band:** While AIQ v0.9 wins full-curve BD-rate across all 16 dataset × metric cells, JPEG XL pulls ~5–8 % ahead on perceptual SSIMULACRA2 at near-lossless (`q91–97`).
* **Speed:** Much slower to encode than baseline `libjpeg`; comparable speed ballpark to `cjxl -e 7` on 4K/Tecnick, and slower single-threaded decoding than `libjxl`'s SIMD rANS.
* **Chroma sharpness on UI/text:** In default `4:2:0`, saturated red text/UI can show chroma softening — switch to **`4:4:4`** in the app or `--444` on CLI when needed.

## License

Code: MIT (see [`LICENSE`](LICENSE)). Bundled `libjxl` tools keep their BSD-3-Clause licence; example images are from the Kodak Lossless True Color Image Suite and CC0 samples in `samples/`.
