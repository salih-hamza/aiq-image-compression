# Result data (`docs/data/`)

All verified JSON and CSV datasets powering [`docs/site/`](../site/index.html), [`README.md`](../../README.md) and [`BENIOKU.md`](../../BENIOKU.md). Run `python scripts/build_site_data.py` after updating any `v09_*.json` file to rebuild `docs/site/v09_data.js` and the summary CSVs automatically.

## v0.9 (`aiq_v5` / `AIQ6`) datasets

| File | What it contains |
|---|---|
| `v09_tecnick_jxl.json` / `v09_tecnick_full.json` | **Final clean test** — Tecnick 40 scenes (1200×1200, never seen in training), 22 quality points, `--verify --ssimulacra2`, AIQ v0.9 vs JPEG XL (`libjxl v0.13.0`, `cjxl -e 7`) & JPEG |
| `v09_jxl_kodak.json` | Kodak 24, 22 qualities, `--verify --ssimulacra2`: JPEG, JPEG XL, AIQ v0.9 (4:2:0 & 4:4:4), AIQ v0.8 (`aiq_v4`), AIQ v0.6 (`aiq_v3`), and same codec without AI (`fixed0@msssim:1.2`) |
| `v09_ablation_kodak.json` & `v09_rdoq0_kodak.json` | Step-by-step Kodak 24 ablation (base → deblock → 16×16 → 32×32+EPF → grad+fineDC → CfL → MS-SSIM → `aiq_v5` + isolated RDOQ) |
| `v09_jxl_4k.json` | 6 CC0 4K camera photos (`samples/`), 15 quality points covering all 4 bands, `--verify --ssimulacra2` |
| `v09_jxl_clic.json` | CLIC 2020 validation (102 deduplicated photos, never seen in training), 15 quality points, `--verify --ssimulacra2` |
| `v09_model_eval.json` | Held-out `aiq eval` oracle agreement (%) and regret (bits/block) for `aiq_v5`, `aiq_v4`, and `aiq_v3` |
| `rate_quality_curves.csv` | Machine-readable v0.9 rate–quality curves across all measured datasets (bpp, SSIM, SSIM-dB, PSNR-RGB, PSNR-YUV, SSIMULACRA2, speed) |
| `band_savings_vs_jpeg.csv` | Machine-readable v0.9 per-band savings vs JPEG and vs JPEG XL (`q10-40`, `q45-75`, `q78-90`, `q91-97`) |
| `examples_kodak_q85.json` | The 4 Kodak example images in `examples/` (AIQ v0.9 vs JPEG q85, bit-exact) |

## Historical reference datasets (v0.3 – v0.8)

| File | What it contains |
|---|---|
| `v08_jxl_kodak.json`, `v08_jxl_4k.json`, `v08_settings_tecnick_jxl.json` | AIQ v0.8 (`aiq_v4`, `psnrhvs`) vs JPEG XL & JPEG (kept for transparent v0.8 → v0.9 comparison) |
| `final_tecnick40.json`, `final_tecnick360.json`, `dev226_curves_and_bands.json` | Original v0.3 (`aiq_v3`, `flat`) benchmarks |
