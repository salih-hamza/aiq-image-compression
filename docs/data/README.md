# Result data

Everything behind the tables in the main README and the results website.

| File | What it contains |
|---|---|
| `band_savings_vs_jpeg.csv` | Per quality band: file-size change vs JPEG at equal SSIM and at equal PSNR (negative = smaller), for every method and test set |
| `rate_quality_curves.csv` | Average rate–quality curves: for each method and quality setting `q`, bits per pixel, SSIM, SSIM in dB, PSNR (RGB) and encode time in ms per megapixel |
| `dev226_curves_and_bands.json` | Development test set (226 photos), JPEG / fixed table (no AI) / AIQ v3: curves + bands, as produced by `aiq bench --json` |
| `final_tecnick40.json` | **Final clean test**, Tecnick 40 scenes (run once, after all decisions were locked) |
| `final_tecnick360.json` | Same, all 360 Tecnick files (40 scenes × 9 near-identical variants; same result as the 40) |
| `examples_kodak_q85.json` | The four example images in `examples/` (JPEG q85 vs AIQ, same quality) |
| `v08_jxl_kodak.json` | AIQ v0.8 (`aiq_v4` 4:2:0 & 4:4:4, `aiq_v3` flat) vs JPEG XL (`libjxl 0.13.0`, `cjxl -e 7`) and baseline JPEG on Kodak (24 photos, 22 quality points, `--verify`, SSIMULACRA2 + SSIM + PSNR-RGB + encode/decode speed) |
| `v08_jxl_4k.json` | Same 5-mode AIQ v0.8 vs JPEG XL comparison on the 6 CC0 4K camera sample photos in `samples/` (3840 px, 7.5–10.4 MP, 8 quality points, `--verify`, SSIMULACRA2 + SSIM + PSNR-RGB + speed) |

Notes

* Methods: `jpeg` = baseline JPEG (libjpeg quality scale, 4:2:0, optimised Huffman);
  `fixed_annexk_no_ai` = the AIQ codec with one fixed JPEG Annex K table, no AI;
  `v3_genel.txt` = AIQ with the released model (`models/aiq_v3.txt`);
  `oracle` = tries all 8 modes per block (upper bound). The oracle band numbers come from an
  earlier run with identical settings on the same 226 photos (it is too slow to rerun for
  every report); no oracle curve is included.
* Bands are JPEG quality ranges: `10-40` low, `45-75` web, `78-90` phone, `91-97`
  near-lossless. A band's limits are the quality JPEG reaches at its ends; each method's
  size is read off its own curve at equal quality.
* The development set was used to choose λ and the table set, so its numbers are
  optimistic. Use the Tecnick numbers as the realistic expectation.
