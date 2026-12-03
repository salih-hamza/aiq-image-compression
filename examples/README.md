# Examples (AIQ v0.9 · `aiq_v5` / `AIQ6`)

Four Kodak images, compressed by the AIQ v0.9 app (`aiq serve`, exact search, `4:2:0`, CfL + RDOQ) at
**"phone photo (JPEG q85)"** in **"same quality, smallest file"** mode (color-aware SSIM ≥ JPEG q85):

| Image | JPEG q85 | AIQ v0.9 | Saving | SSIM JPEG → AIQ | PSNR JPEG → AIQ |
|---|---:|---:|---:|---|---|
| kodim03 | 61,259 B | 54,215 B | **−11.5 %** | 0.9726 → 0.9776 | 38.38 → 40.49 dB |
| kodim07 | 72,183 B | 52,666 B | **−27.0 %** | 0.9780 → 0.9792 | 37.74 → 38.68 dB |
| kodim15 | 71,956 B | 54,617 B | **−24.1 %** | 0.9612 → 0.9630 | 36.65 → 37.49 dB |
| kodim23 | 57,971 B | 48,533 B | **−16.3 %** | 0.9694 → 0.9713 | 38.23 → 39.82 dB |

Files in every folder:

* `original.png`: the source image
* `jpeg_q85.jpg`: standard JPEG (libjpeg q85, 4:2:0, optimised Huffman)
* `aiq.aiq`: the compressed **AIQ6** file (open with `aiq decode aiq.aiq out.png` or drop into the app)
* `aiq_decoded.png`: bit-exact output decoded from `aiq.aiq`
* `aiq_block_map.png`: 8-colour per-block quantization strength map (blue = fine, purple = coarse)

Verify bit-exact decoding yourself:

```sh
aiq decode examples/kodim23/aiq.aiq /tmp/k23.png    # identical to aiq_decoded.png
```

`summary.json` holds the same numbers in machine-readable form.
