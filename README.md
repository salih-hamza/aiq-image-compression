# AIQ — AI-guided adaptive quantization for photos

🇹🇷 **Türkçe özet ve kurulum: [BENIOKU.md](BENIOKU.md)**

**AIQ** is a small DCT image codec, written in Rust, in which a tiny neural network decides,
**for every 8×8 block of a photo, how strongly that block should be quantized.**
Blocks the eye will scrutinise (smooth skies, skin, edges) keep their detail; blocks where
errors hide (foliage, feathers, gravel) are compressed harder. The result is a smaller file
than JPEG at the same visual quality.

## Install the app

Download from the **[latest release](../../releases/latest)**:

| System | File | What you get |
|---|---|---|
| Windows | `AIQ-Setup-windows-x64.exe` | Installer (no admin rights needed): Start menu entry, **.aiq files open on double-click**, "Compress with AIQ" on PNG/JPG right-click |
| macOS (Apple silicon + Intel) | `AIQ-macos.dmg` | Drag **AIQ** to Applications; .aiq files open on double-click |
| Linux | `aiq-linux-x64.tar.gz` | Unpack, run `sh install.sh`: app menu entry and the .aiq file type |

AIQ is a desktop app with its own window: **open or drop a .aiq file to view it**, or **drop a
photo (PNG/JPG) to compress it**. A quality slider works like JPEG's quality; AIQ makes the
smallest file that looks at least as good (SSIM) as a JPEG at that quality and shows how much
smaller it is. Switch between AIQ and the original (or hold Space), zoom with the mouse wheel
or pinch, drag to pan, double-click to fit; save as .aiq or PNG.

The downloads are not signed yet, so the first start shows a warning: on Windows
*More info → Run anyway*; on macOS *System Settings → Privacy & Security → Open Anyway*
(or in Terminal `xattr -dr com.apple.quarantine /Applications/AIQ.app`).

Portable / command-line builds are in the same release (`aiq-windows-x64.zip`,
`aiq-macos.zip`): `aiq encode`, `aiq decode`, and `aiq serve` for the browser version.
See [`docs/HOW_TO_USE.txt`](docs/HOW_TO_USE.txt) (English + Turkish).

**One encode instead of ten.** Matching a JPEG's quality needs the right AIQ quality setting
for each photo. The exact way is a search (about 10 encodes of the whole photo); the app
instead searches on a sample of the photo (about 160 tiles of 64×64 on a lattice, 0.65 MP,
whatever the photo's size) and then encodes the whole photo once. Against the exact search
(CLIC 2 MP, Kodak 0.4 MP, CLIC enlarged to 8 MP; 176 cases), never below the JPEG's
quality: 1.13 full encodes on average, files ~1.3% larger. On 2 CPU cores a 12 MP photo
takes about 3 s instead of 14 s, a 24 MP photo about 6 s instead of 50 s (server time; the
SSIM measurements and the colour conversion were also made faster, with the same results). The browser version (`aiq serve`) works the same way, also
in its "same size" mode (largest AIQ quality whose file fits in the JPEG's size, estimated
on the sample; never over the size), and has the same viewer: Ctrl + wheel / pinch /
double-click to zoom, drag to move, hold Space for the original.

![Results website](docs/screenshot_site.png)

* **Results website** (charts, per-band savings, final test, model card, JPEG ↔ AIQ slider):
  **<https://salih-hamza.github.io/aiq-image-compression/archive/site/>** (archived, earlier versions), also built into the app at
  `/results/` and in [`docs/archive/site/`](docs/archive/site/index.html). The site and the app are in English
  with a one-click Turkish switch (EN / TR, remembered).
* **All result data** (JSON + CSV): [`docs/data/`](docs/data/)

---

## New in v0.8: both lines in one codec (AIQ6)

v0.5 (below) and a separate line of decoder tools (32×32 blocks, an edge-preserving filter,
gradient restoration, fine DC) were developed side by side; v0.8 joins them:

* **AIQ6 files** = the AIQ4 coding (parallel strips, neighbour contexts, sign prediction,
  fast-start contexts) **plus** those tools:
  * **32×32 blocks.** 16 neighbouring 8×8 blocks can be coded as one 32×32 block when that is
    cheaper (distortion + λ·bits); this helps most on large phone photos with big smooth areas.
  * **Edge-preserving filter.** At low quality a second decoder filter smooths faint wave
    patterns and soft tile borders left by big blocks, only where neighbouring pixels look
    alike, so real edges stay sharp; deblocking then uses long ramps between big blocks.
  * **Gradient restoration and fine DC.** Smooth gradients across big blocks are restored
    (only within what the file allows), and big blocks get a finer DC step so a large sky does
    not get a flat colour cast.
  AIQ2, AIQ3 and AIQ4 files still open.
* **Model:** `aiq_v5` is built in (MS-SSIM-shaped tables `msssim:0.5..3.7`, teacher
  `AIQ_MIX=0.45` + `AIQ_LAM_POW=0.75`, now the encoder defaults; 86→128→64→8, trained on
  ~9 M blocks of 3,000 photos with AIQ6 strips + CfL). Kodak 24, 22 qualities, BD-rate vs
  JPEG XL (PSNR-YUV / PSNR-RGB / SSIM / SSIMULACRA2): `aiq_v4` +18.0 / +6.9 / +3.2 / −13.7 %,
  `aiq_v5` −1.8 / −8.5 / −5.6 / −15.6 % (teacher oracle −4.4 / −8.9 / −9.2 / −15.0 %). The old
  chroma cap (model picks ≤ table 4 for chroma) is gone below q90 and 5 from q90 on
  (`AIQ_CHROMA_HQ`; no cap at all: −3.9 / −8.7 / −8.3 / −15.6 %, but the app's chroma-SSIM
  floor then grows files at high quality). In the app ("same quality as JPEG", 8 Kodak photos)
  files are 8 % smaller than with `aiq_v4`. `AIQ_CHROMA_CAP=4` restores the old cap
  (+2.5 / −6.2 / −1.4 / −12.5 %). `aiq_v4.txt` stays in `models/` and
  works with `--model models/aiq_v4.txt --tables psnrhvs:…`; the earlier `aiq_v3` stays built
  in (`aiq serve --model v3`, with its flat tables).
* **Three search speeds** in the app for "same quality" and "same size": *Very fast* (the
  one-shot sample search below, default), *Fast* (rounds on larger sample tiles until the
  target is bracketed, no second encode) and *Exact* (until exact, then checked and corrected
  on the whole photo).
* **App:** "same quality" by **SSIM or PSNR**, compression time next to each file size,
  zoom buttons (1×–16×) besides wheel / pinch / double-click, hold Space for the original.
* **JPEG XL comparison** in the app: set `AIQ_JXL_BIN` to a folder with the official
  `cjxl`/`djxl` tools and a "Compare with" selector appears. Without it the app compares with
  JPEG only.
* The results website of earlier versions is kept in [`docs/archive/`](docs/archive/) and is
  no longer updated.

v0.8 has not been re-measured as a whole yet; the numbers below are those of v0.5 and v0.4.

## New in v0.5: a perceptual teacher, a bigger model, parallel AIQ4 files

* **New model (`aiq_v4`) trained against a perceptual target.** The v3 model learned from an
  SSIM teacher over eight strengths of a *flat* table, which scores well on SSIM/PSNR but not
  on what the eye sees. Five teachers were compared by Butteraugli on 54 test photos; the
  winner, **PSNR-HVS-shaped tables + SSIM**, was used to label 6.3 M blocks from 3,000 training
  photos, and a 86→128→64→8 network was trained on a GPU (PyTorch, exported to the same
  plain-text format). The model matches its teacher (−27.7% vs −27.6% Butteraugli BD-rate).
* **AIQ4 files.** Each plane is cut into 256-row strips that are coded independently, so
  encoding and decoding use all CPU cores. Contexts start with fast adaptation (a 4-bit
  counter per context), neighbouring blocks feed the coefficient contexts, and AC signs are
  predicted from how the block edge continues its neighbours. AIQ2/AIQ3 files still open,
  bit-identically.
* **Faster code paths** (same output): colour conversion, deblock level search.
* **Open `.aiq` files by double-click:** *Open with → aiq.exe* (or `aiq photo.aiq`) decodes it
  and shows it in your image viewer.

All 124 test photos (Kodak 24 + CLIC 2020 valid 100), size difference at equal quality,
per-photo BD-rate (negative = smaller):

| | Butteraugli (3-norm) | PSNR-RGB |
|---|---:|---:|
| v0.4 vs JPEG | −10.2% | −31.5% |
| **v0.5 vs JPEG** | **−28.6%** | −27.8% |
| **v0.5 vs v0.4** | **−21.1%** | +2.6% |

Speed on a 12-core machine (12 largest CLIC photos, q55, ms per megapixel, encode / decode):

| Cores | v0.4 | v0.5 |
|---:|---:|---:|
| 1 | 225 / 65 | 255 / 63 |
| 4 | 160 / 58 | **80 / 21** |
| 12 | 161 / 58 | **60 / 14** |

The PSNR trade-off is expected: the model now minimises the error the eye sees rather than
the squared error. On one core, encoding is ~13% slower (the model is twice as large).
Measured with the Colab notebooks of this round (`AIQ_5_egitim`, `AIQ_6_son_dogrulama`);
SSIMULACRA2 was not available there. The v0.4 section below and the results website
describe earlier versions.

---

## New in v0.4: deblocking filter and 16×16 blocks

Two classic codec tools, **same AI model (v3), no retraining**:

* **Deblocking filter.** When a file is opened, the decoder smooths the small steps at block
  edges (only artefact-sized steps between smooth sides; real edges are kept). Its strength
  follows each block's quantizer step and a per-image level the encoder picks and stores in
  one header byte.
* **16×16 blocks.** Every 2×2 group of 8×8 blocks can be coded as one 16×16 block. The AI picks
  the four 8×8 tables as before; the encoder then compares the cost (distortion + λ·bits) of the
  four 8×8 blocks with a 16×16 block and keeps the cheaper one. Smooth areas (sky, walls, skin)
  become 16×16; detail stays 8×8. No fixed quality threshold.

Files that use them are **AIQ3**; AIQ2 files from earlier versions still open. The app uses
both by default (`aiq serve --no-deblock --no-big` turns them off). Encoding takes about 1.75×
as long (12 MP: ~0.35 s → ~0.6 s per encode); decoding is unchanged.

Savings vs JPEG at equal quality (SSIM / PSNR-RGB), v0.3 → v0.4:

| Set | Low (q10–40) | Web (q45–75) | Phone (q78–90) | Near-lossless (q91–97) | Overall (BD-rate) |
|---|---:|---:|---:|---:|---:|
| Kodak (24) | −11.8 / −17.0 → **−25.5 / −24.1** | −21.2 / −20.0 → **−27.4 / −24.7** | −28.7 / −23.9 → **−32.1 / −27.3** | −34.9 / −28.2 → **−36.5 / −29.9** | −29.6 / −25.4 → **−34.8 / −29.4** |
| CLIC 2020 valid (102) | −15.1 / −23.7 → **−37.3 / −33.9** | −17.7 / −22.0 → **−29.1 / −30.0** | −26.6 / −26.0 → **−32.4 / −31.6** | −35.6 / −31.8 → **−38.4 / −35.1** | −30.8 / −30.5 → **−40.1 / −37.4** |

These are development images (the filter scale was set on two Kodak photos; CLIC was not used
for any v0.4 decision), so treat them as optimistic. The final Tecnick test below and the
results website still describe v0.3; the Tecnick set is not re-run, it stays a one-time test.

---

## Results at a glance

All numbers compare file size **at equal quality** against a standard baseline JPEG
(libjpeg quality scale, 4:2:0, optimised Huffman tables). Negative means AIQ is smaller.

### Final test: images never used for training, tuning or model selection

Tecnick SAMPLING set, 40 scenes at 1200×1200. Every design decision (model, table set,
λ) was locked **before** this test, which was run once; nothing was tuned on it.

| Quality level (JPEG range) | AIQ vs JPEG, SSIM | AIQ vs JPEG, PSNR |
|---|---:|---:|
| Low (q10–40) | −10.8 % | −22.1 % |
| Web (q45–75) | −12.4 % | −26.4 % |
| **Phone photo (q78–90)** | **−19.8 %** | **−37.8 %** |
| Near-lossless (q91–97) | −31.8 % | −50.4 % |

The higher the quality, the larger the saving, which is where photos are usually stored.

### Development test set (226 photos)

Kodak (24) + DIV2K validation (100) + CLIC 2020 validation (102). The λ and the table set
were chosen by looking at these images, so these numbers are **optimistic**; the final test
above is the realistic expectation.

| Quality level | AIQ codec, fixed table (no AI) | **AIQ (AI)** | Oracle (upper bound) |
|---|---:|---:|---:|
| Low | −16.2 % | −14.0 % | −18.2 % |
| Web | −12.4 % | −18.9 % | −21.6 % |
| Phone | −14.1 % | −27.1 % | −29.2 % |
| Near-lossless | −17.8 % | −35.0 % | −36.4 % |

(SSIM-based; savings vs JPEG at equal SSIM.)

### Example images (in [`examples/`](examples/))

AIQ at the **same or better SSIM** than JPEG q85:

| Image | JPEG q85 | AIQ | Saving | SSIM JPEG → AIQ | PSNR JPEG → AIQ |
|---|---:|---:|---:|---|---|
| kodim03 | 61,259 B | 45,600 B | **−25.6 %** | 0.9726 → 0.9730 | 38.38 → 39.03 dB |
| kodim07 | 72,183 B | 58,685 B | **−18.7 %** | 0.9780 → 0.9797 | 37.74 → 38.54 dB |
| kodim15 | 71,956 B | 51,862 B | **−27.9 %** | 0.9612 → 0.9628 | 36.65 → 36.39 dB |
| kodim23 | 57,971 B | 46,716 B | **−19.4 %** | 0.9694 → 0.9710 | 38.24 → 38.93 dB |

Each folder holds `original.png`, `jpeg_q85.jpg`, `aiq.aiq` (the compressed file),
`aiq_decoded.png` (what the `.aiq` decodes to) and `aiq_block_map.png` (which strength the
AI chose for every block; light = gentle, dark = strong compression).

### Blind eye tests (one viewer, small samples, treat as a signal)

* *Which looks better?* at very low quality: AIQ preferred over JPEG in 4 of 5 pairs.
* *Which one is the original?* at high quality: the viewer never spotted AIQ at JPEG q90's
  file size, spotted AIQ at 80 % of that size less often than JPEG q90 itself, and AIQ at
  70 % as often as JPEG q90. At 60 % the difference became visible. That suggests a
  **≈ 20–30 % saving at equal perceived quality**, consistent with the SSIM numbers.

---

## How it works

```
RGB ──► YCbCr 4:2:0 ──► 8×8 blocks ──► DCT ──► quantize with 1 of 8 strengths ──► adaptive
                                                    ▲                              arithmetic
                                    tiny MLP picks ─┘                              coder ──► .aiq
```

1. **Colour and blocks:** YCbCr with 4:2:0 chroma, as in JPEG; each plane is cut into 8×8 blocks.
2. **DCT:** an orthonormal 8×8 DCT turns 64 pixels into 64 frequencies.
3. **Per-block quantization (the core idea):** JPEG uses one table for the whole image.
   AIQ offers **8 modes**: a flat table at strengths ×0.5, 0.7, 0.9, 1.2, 1.6, 2.1, 2.8,
   3.7 (scaled by the usual libjpeg quality factor). Every block picks one.
4. **Entropy coding:** a context-adaptive binary range coder (LZMA style) codes the DC
   prediction residual, the last non-zero position, significance flags and magnitudes. The
   chosen mode is coded too, conditioned on the neighbouring blocks' modes.

### The oracle (teacher)

For each block the oracle **actually tries all 8 modes**: it counts the bits each costs and
decodes the block to measure the distortion, then keeps the one minimising

```
J = (1 − SSIM_block) · scale  +  λ · bits
```

It is the best possible choice but slow (up to ~0.5 s per megapixel at high quality), and its
decisions double as **free training labels**: no hand-labelled data is needed.

### The model (student)

A small MLP, **86 → 64 → 32 → 8**, looks at a block once and predicts the oracle's choice.

| Model card | |
|---|---|
| Parameters | **7,912** (5,568 + 2,080 + 264) |
| Compute | 7,808 multiply-adds per 8×8 block (~2.2 G for a 12 MP photo) |
| File | `models/aiq_v4.txt` (v0.5), 252 KB plain text; v0.4 model: `models/aiq_v3.txt`, 91 KB |
| Training data | 24.4 M oracle-labelled blocks from ~5,083 photos |
| Training | 10 epochs, 286 s on an AMD RX 9070 XT (all data in VRAM, 12.3 GB) |
| Agreement with the oracle | 84.8 % on held-out blocks; average cost of a wrong pick 1.29 bits/block |
| One model for all qualities | the quality setting is an input; per-band models were tried and were no better |

Details:

* inputs: the 64 DCT coefficients (normalised by the reference step, square-rooted), block
  brightness, an image-level texture feature, the quality setting, the plane (luma/chroma)
  and the modes already chosen for the left and upper neighbours;
* loss: **expected regret**, i.e. how many bits a wrong choice costs (plus 0.1 × cross-entropy),
  so expensive mistakes count more than cheap ones;
* inference runs on the CPU in a few thousand multiply-adds per block; at high quality it is
  roughly 8× faster than the oracle and reaches about 90–95 % of the oracle's gain on the
  development set.

### Training

* **Data:** about 5,000 photos (DIV2K train 800, Flickr2K 2,650, CLIC 2020 professional 585
  and mobile 1,048). The oracle labelled **24.4 million blocks** over four quality bands.
* **Hardware:** Rust + [Burn](https://github.com/tracel-ai/burn) on the wgpu backend
  (AMD RX 9070 XT). All 24.4 M records are kept in GPU memory (~12 GB VRAM, 1.4 GB RAM);
  10 epochs take under 5 minutes.
* **Table research:** the nine classic tables collected in mozjpeg (Annex K, flat,
  MS-SSIM/PSNR-HVS-tuned, Robidoux, Klein, Watson, Ahumada, Peterson) were compared. The
  finding: *per-block strength* is what pays; letting blocks pick between table *shapes*
  added almost nothing, so the released set is one flat table at eight strengths.

---

## Quick start (from source)

Just want to use it? Take the ready-made download from [Releases](../../releases/latest) (see
the top of this page). To build it yourself you need a recent Rust toolchain (`rustup`), and
on Windows the MSVC build tools.

### Hardware

* **Encoding, decoding and the web app run on the CPU**, so any machine works: NVIDIA, AMD,
  Intel or no GPU at all, on Windows, Linux or macOS.
* **Training** uses Burn's `wgpu` backend (Vulkan / DirectX 12 / Metal), which runs on
  NVIDIA, AMD and Intel GPUs without code changes. For NVIDIA, Burn's CUDA backend is an
  option for more speed (enable Burn's `cuda` feature and pick the CUDA device in
  `src/train.rs`).
* `--all` keeps every training record in GPU memory (~12 GB VRAM for 24 M records); on
  smaller cards use `--max 6000000` (~2 GB).
* Tested on: AMD Ryzen 5 7500X3D + AMD RX 9070 XT (16 GB), Windows 11. Not yet tested on an
  NVIDIA GPU.

### Desktop app

    cargo build --release --features gui

Needs, on Linux, `libgtk-3-dev` (file dialogs). The window uses wgpu (DirectX 12 / Metal /
Vulkan) and falls back to OpenGL, then to the browser version. Without `--features gui` you
get the command-line tool and the browser app only. The installers are built by
[`.github/workflows/release.yml`](.github/workflows/release.yml) (see `packaging/`).

### Web app (drop a photo, compare with JPEG)

```sh
cargo build --release
./target/release/aiq          # no arguments: starts the app and opens http://127.0.0.1:8099
```

(`aiq serve --port 8099 --no-browser` does the same without opening a browser;
`--model FILE` loads another model instead of the built-in one.)

Pick a quality anywhere from 10 % to 100 % (presets: web 70, phone 85, high 90,
near-lossless 95) and a mode. Changing either re-runs the same photo immediately:

* **Same quality, smallest file:** AIQ searches for the smallest file whose SSIM is at least
  the JPEG's.
* **Same size, best quality:** AIQ uses the JPEG's byte budget.

You get a slider comparison (JPEG ↔ AIQ, original ↔ AIQ, and the AI's block map) plus
downloads of the `.aiq`, the `.jpg` and a PNG of the decoded result. Dropping a `.aiq` file
opens it. Everything runs locally; images never leave the machine. A 12-megapixel photo takes
about 10 s (most of it is the quality search; one AIQ encode is ~0.5 s).

> Note: phone photos are usually already JPEGs. Re-compressing them is still a fair
> comparison (both codecs start from the same pixels), but differences are smaller than
> on lossless sources (PNG/RAW).

### Command line

```sh
# compress / decompress
aiq encode photo.png photo.aiq --q 85 --metric ssim --k 0.08 \
    --tables flat:0.5,flat:0.7,flat:0.9,flat:1.2,flat:1.6,flat:2.1,flat:2.8,flat:3.7 \
    --mode model=models/aiq_v3.txt
aiq decode photo.aiq photo_decoded.png

# compare methods on a folder of images, per quality band, vs JPEG
aiq bench data/kodak --metric ssim --k 0.08 --tables <set> \
    --q 5,10,15,20,25,30,35,40,45,55,65,75,78,82,86,90,91,93,95,97,98,99 \
    --bands 10-40,45-75,78-90,91-97 --modes jpeg,fixed0@annexk:1,model=models/aiq_v3.txt,oracle
```

Run `aiq` without arguments for the full list (`gen-data`, `train`, `fit-rule`, `eval`,
`demo`, `abtest`, `origtest`, `sitepics`, `serve`). Training needs
`cargo build --release --features train` (pulls in Burn).

> The `.aiq` file stores its table set in the header, so `decode` needs no options. The
> model is only needed for encoding.

---

## Repository layout

```
src/
  codec.rs     block coding (8×8 and 16×16), oracle, per-block mode choice, file format (AIQ2/AIQ3)
  deblock.rs   decoder-side deblocking filter and its per-image level choice
  rc.rs        adaptive binary range coder + bit-cost estimator
  dct.rs       orthonormal 8×8 and 16×16 DCT, zigzag
  quant.rs     the 9 base tables, table sets, quality scaling
  color.rs     YCbCr 4:2:0, PSNR, SSIM (11×11 Gaussian, parallel)
  select.rs    strategies (fixed / oracle / rule / MLP), model features, MLP inference
  dataset.rs   training-sample format, streaming reader
  train.rs     Burn training (GPU), incl. the all-in-VRAM chunked trainer
  metrics.rs   BD-rate and equal-quality band comparison
  server.rs    the local web app (tiny_http)
  main.rs      command-line interface, JPEG baseline, benchmarks
app/index.html web app UI (embedded into the binary)
models/        aiq_v4.txt, the released model (v0.5, 252 KB); aiq_v3.txt (v0.4, 91 KB)
examples/      4 Kodak images: original, JPEG q85, .aiq, decoded, block map
docs/          archived results website (docs/archive/site/index.html), raw results (JSON), screenshots
scripts/       run-app.bat / run-app.sh, reproduce.ps1 (full training pipeline)
.github/       release workflow: builds Windows / Linux / macOS binaries for every v* tag
```

---

## Reproducing

Datasets are **not** included (size and licences). Download them into `data/`:

| Dataset | Use | Source |
|---|---|---|
| DIV2K (train 800, valid 100) | train / dev test | <https://data.vision.ee.ethz.ch/cvl/DIV2K/> |
| Flickr2K (2,650) | train | <https://huggingface.co/datasets/yangtao9009/Flickr2K> (unofficial mirror) |
| CLIC 2020 professional + mobile | train / dev test | <https://data.vision.ee.ethz.ch/cvl/clic/> |
| Kodak (24) | dev test, examples | <http://r0k.us/graphics/kodak/> |
| Tecnick SAMPLING 8-bit RGB 1200×1200 | final test | <https://testimages.org> |

Then run `scripts/reproduce.ps1`. Oracle labelling is CPU-bound (≈ 1.5 h on a 6-core
Ryzen); training on the GPU takes minutes.

### Evaluation method

* Every method is run on a dense quality grid (22 points). For a quality band, the band's
  limits are the SSIM (or PSNR) that **JPEG** reaches at its two ends; each method's file
  size is read off its own curve at equal quality (piecewise-linear, no curve fitting), and
  the log-size difference is averaged over the band.
* Quality is SSIM on luma (11×11 Gaussian window) or PSNR on RGB.
* Every reported encode was decoded again and checked to be bit-exact.

---

## Limitations, said plainly

* **Much of the SSIM gain is the entropy coder, not the AI.** On the final test, measured by
  SSIM, the AI beats the same codec with a fixed table only at high quality (+1 % at phone
  quality, +4 % near-lossless) and loses at low/mid quality. Measured by PSNR, the AI version is
  clearly ahead in every band.
* SSIM and PSNR do not model viewing distance; the eye tests are small (one viewer).
* `.aiq` is a research format; image viewers cannot open it (use `aiq decode` or the app).
* Baseline JPEG only; mozjpeg/jpegli, WebP, AVIF and JPEG XL are stronger references and were
  not compared.
* The model sees one block at a time. A larger network looking at the whole image is the
  obvious next step.

## License

Code: MIT (see `LICENSE`). Example images are from the Kodak Lossless True Color Image Suite.
The datasets keep their own licences.
