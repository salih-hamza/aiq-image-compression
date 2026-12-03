# AIQ v0.9 — AI-guided adaptive quantization for photos

🇹🇷 **Türkçe özet ve kurulum: [BENIOKU.md](BENIOKU.md)** · 🌐 **Live Results & Curves: [Results Website](https://salih-hamza.github.io/aiq-image-compression/site/index.html)** · 🧪 **Interactive Explainer (TR): [Nasıl çalışır?](https://salih-hamza.github.io/aiq-image-compression/nasil-calisir.html)**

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
* The full v0.9 results website and interactive explainer are also compiled directly into the app at `/results/` and `/results/nasil-calisir.html`.

![AIQ v0.9 App](docs/screenshot_app.png)

---

## v0.9 Results at a Glance (`aiq_v5` / `AIQ6`)

BD-rate: average file-size change at **equal quality** (**negative = smaller files**). Measured against baseline JPEG (libjpeg, 4:2:0, optimised Huffman) and official **JPEG XL (`libjxl v0.13.0`, `cjxl -e 7`)** with bit-exact decode checks (`--verify`).

| Dataset | Anchor | PSNR-YUV | PSNR-RGB | SSIM | SSIMULACRA2 |
|---|---|---:|---:|---:|---:|
| **Tecnick 1200×1200** (40 scenes, 22 q, never seen) | **vs JPEG XL** | **−12.88 %** | **−24.26 %** | **−8.74 %** | **−4.92 %** |
| **Tecnick 1200×1200** (40 scenes, 22 q) | vs JPEG | −48.10 % | −60.25 % | −43.49 % | −60.79 % |
| **CLIC 2020 valid** (100 photos, 15 q, never seen) | **vs JPEG XL** | **−1.23 %** | **−8.35 %** | **−7.19 %** | **−13.95 %** |
| **CLIC 2020 valid** (100 photos, 15 q) | vs JPEG | −38.12 % | −49.33 % | −39.03 % | −58.12 % |
| **6× 4K CC0 camera photos** (`samples/`, 15 q) | **vs JPEG XL** | **−9.61 %** | **−17.97 %** | **−9.46 %** | **−10.76 %** |
| **6× 4K CC0 camera photos** (`samples/`, 15 q) | vs JPEG | −44.84 % | −55.87 % | −43.19 % | −63.94 % |
| **Kodak** (24 photos, 22 q) | **vs JPEG XL** | **−1.75 %** | **−8.46 %** | **−5.58 %** | **−15.57 %** |
| **Kodak** (24 photos, 22 q) | vs JPEG | −29.17 % | −39.88 % | −29.96 % | −51.16 % |

> **v0.8 → v0.9 turnaround:** With the previous pure-SSIM model (`aiq_v4`, `psnrhvs`), Kodak vs JPEG XL was `+21.7 / +12.6 / +2.0 / −9.7 %` (with v0.8 tools). Moving to the mixed teacher (`AIQ_MIX = 0.45`, `AIQ_LAM_POW = 0.75`), MS-SSIM tables, CfL and RDOQ (`λ = 0.03`) in **`aiq_v5`** brought **all four metrics** ahead of JPEG XL across **every** dataset.
>
> **Isolated AI & RDOQ contribution (same v0.9 codec):**
> * Replacing fixed `msssim:1.2` with **`aiq_v5`** (all other tools identical): **Kodak 24** SSIM `−24.43% → −29.96%` (**−5.53 pp**), SSIMULACRA2 `−46.54% → −51.16%` (**−4.62 pp**); **CLIC 100** SSIM `−32.59% → −39.03%` (**−6.44 pp**), SSIMULACRA2 `−52.54% → −58.12%` (**−5.58 pp**), PSNR-RGB `−46.58% → −49.33%` (**−2.75 pp**).
> * Enabling **RDOQ (`λ = 0.03` vs `0`)** on Kodak 24 improves every metric: SSIMULACRA2 `−49.62% → −51.16%` (**−1.54 pp**), SSIM `−29.34% → −29.96%`, PSNR-RGB `−39.41% → −39.88%`.

### Example images ([`examples/`](examples/))

AIQ v0.9 (`aiq_v5` / `AIQ6`, `4:2:0`, exact search) matching **JPEG q85** at equal-or-better color-aware SSIM:

| Image | JPEG q85 | AIQ v0.9 | Saving | SSIM JPEG → AIQ | PSNR JPEG → AIQ |
|---|---:|---:|---:|---|---|
| `kodim03` | 61,259 B | 54,215 B | **−11.5 %** | 0.9726 → 0.9776 | 38.38 → 40.49 dB |
| `kodim07` | 72,183 B | 52,666 B | **−27.0 %** | 0.9780 → 0.9792 | 37.74 → 38.68 dB |
| `kodim15` | 71,956 B | 54,617 B | **−24.1 %** | 0.9612 → 0.9630 | 36.65 → 37.49 dB |
| `kodim23` | 57,971 B | 48,533 B | **−16.3 %** | 0.9694 → 0.9713 | 38.23 → 39.82 dB |

Every folder contains `original.png`, `jpeg_q85.jpg`, `aiq.aiq` (`AIQ6`), bit-exact `aiq_decoded.png` and an 8-colour `aiq_block_map.png`.

---

## How AIQ v0.9 works (`AIQ6` pipeline)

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

### Model Card (`models/aiq_v5.txt`)

| Property | Value |
|---|---|
| Release / Model / Format | **v0.9** · **`aiq_v5`** · **`AIQ6`** |
| Architecture | Fully-connected MLP: **`86 → 128 → 64 → 8`** (ReLU) |
| Parameters | **`19,912`** (`11,136 + 8,256 + 520`) |
| Compute (encoder-only) | **`19,712`** multiply-adds per 8×8 block (`~5.54 G` MACs on a 12 MP 4:2:0 photo) |
| Decoder AI compute | **`0`** (decoder only reads the stored 0..7 table index) |
| Weight file | [`models/aiq_v5.txt`](models/aiq_v5.txt) — **251 KB** plain text (`256,888 B`, compiled into binary) |
| Quantization tables | `msssim:0.5, 0.7, 0.9, 1.2, 1.6, 2.1, 2.8, 3.7` |
| 86 inputs (`src/select.rs`) | `64` normalized DCT (`√(|coef|/step)`, DC residual + 63 AC) + `4` scalars (plane, `q/100`, block brightness, global texture) + `18` one-hot left/above neighbour modes |
| Teacher & training | `J = D + λ·R`, `D = 0.55·(1−SSIM) + 0.45·SSE` (`AIQ_MIX=0.45`), `λ ∝ (mean step²)^0.75 = step^1.5` (`AIQ_LAM_POW=0.75`); 3,000 photos × 9 qualities ≈ **9M blocks**, PyTorch (Colab L4), 15 epochs, AdamW + OneCycleLR, expected regret + `0.1×CE` |
| Held-out `aiq eval` | **85.1 %** oracle agreement · **1.313 bits/block** regret on `827,186` unseen blocks (Kodak 24 + CLIC 100) — **8.4× lower regret** than the best single fixed table (`11.090 bits/block`, 59.4 %) |

Legacy models remain available for comparison (`models/aiq_v4.txt` for v0.5–v0.8 `psnrhvs`, `models/aiq_v3.txt` for v0.3–v0.4 `flat` via `aiq serve --model v3`).

---

## Build & Command Line

```sh
# Desktop app (native egui window) + CLI + embedded /results/ website
cargo build --release --features gui

# CLI + browser app only (lighter build)
cargo build --release
./target/release/aiq serve      # opens http://127.0.0.1:8099 and /results/

# Compress / decompress with v0.9 release settings
./target/release/aiq encode photo.png photo.aiq --q 85 --metric ssim --k 0.08 --strip 256 \
    --deblock --big --big32 --epf --grad --dcfine --cfl \
    --tables "msssim:0.5,msssim:0.7,msssim:0.9,msssim:1.2,msssim:1.6,msssim:2.1,msssim:2.8,msssim:3.7" \
    --mode model=models/aiq_v5.txt
./target/release/aiq decode photo.aiq photo_decoded.png
```

For full benchmarks against JPEG and JPEG XL on Google Colab, open [`scripts/AIQ_v09_Tam_Olcum.ipynb`](scripts/AIQ_v09_Tam_Olcum.ipynb) (or local [`scripts/reproduce.ps1`](scripts/reproduce.ps1)).

---

## Repository Layout

```text
src/
  codec.rs      8/16/32 DCT, RDOQ, CfL, neighbour/sign prediction, AIQ6 strips & filters
  deblock.rs    decoder-side EPF and long-ramp deblocking filters
  rc.rs         context-adaptive binary range coder (fast-start contexts)
  dct.rs        orthonormal 8×8, 16×16 and 32×32 DCT + zigzag
  quant.rs      9 base tables (incl. MS-SSIM), table sets, λ scaling
  color.rs      YCbCr 4:2:0 / 4:4:4, XYB prototype, PSNR, color-aware SSIM
  select.rs     strategies (fixed / oracle / rule / MLP), 86 features, aiq_v5 inference
  dataset.rs    oracle training-sample binary format
  train.rs      Burn GPU/CPU trainer (--features train)
  metrics.rs    BD-rate and equal-quality band savings
  server.rs     local web app (tiny_http), one-shot probe_q search, embedded /results/
  gui.rs        native desktop app (eframe / egui, --features gui)
  main.rs       CLI (encode, decode, bench, gen-data, eval, train, sitepics, serve)
app/index.html  browser app UI (embedded)
models/         aiq_v5.txt (v0.9, 251 KB), aiq_v4.txt (v0.8), aiq_v3.txt (v0.4)
samples/        6 CC0 4K camera photos for the built-in playground
examples/       4 Kodak examples (AIQ6, JPEG q85, decoded PNG, 8-colour decision map)
docs/
  site/         live v0.9 results website (curves, model card, idea, learn, 3-way slider)
  nasil-calisir.html  interactive Turkish codec explainer & live demos
  data/         verified JSON & CSV benchmark data
scripts/        build_site_data.py, AIQ_v09_Tam_Olcum.ipynb, reproduce.ps1
```

---

## Honest Limitations

* **Lossy sRGB only:** No lossless mode, HDR / 10-bit+, animation or alpha channel yet (unlike JPEG XL).
* **Custom container:** `.aiq` files require the AIQ app or CLI to view (not built into browsers or phones).
* **Speed:** Much slower to encode than baseline `libjpeg`; comparable speed ballpark to `cjxl -e 7`, and decoding is slower than libjxl's SIMD rANS.
* **High-quality chroma nuance:** In default `4:2:0`, saturated red text/UI can show chroma softening (switch to **`4:4:4`** in the app or `--444` on CLI for full color resolution).

## License

Code: MIT (see [`LICENSE`](LICENSE)). Bundled `libjxl` tools keep their BSD-3-Clause licence; example images are from the Kodak Lossless True Color Image Suite and CC0 samples in `samples/`.
