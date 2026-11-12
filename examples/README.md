# Examples

Four Kodak images, compressed by the AIQ web app (`aiq serve`) at the level
**"phone photo (JPEG q85)"** in the mode **"same quality, smallest file"**: AIQ searched for
the smallest file whose SSIM is at least the JPEG's.

| Image | JPEG q85 | AIQ | Saving | SSIM JPEG → AIQ | PSNR JPEG → AIQ |
|---|---:|---:|---:|---|---|
| kodim03 | 61,259 B | 45,600 B | −25.6 % | 0.9726 → 0.9730 | 38.38 → 39.03 dB |
| kodim07 | 72,183 B | 58,685 B | −18.7 % | 0.9780 → 0.9797 | 37.74 → 38.54 dB |
| kodim15 | 71,956 B | 51,862 B | −27.9 % | 0.9612 → 0.9628 | 36.65 → 36.39 dB |
| kodim23 | 57,971 B | 46,716 B | −19.4 % | 0.9694 → 0.9710 | 38.24 → 38.93 dB |

Files in every folder:

* `original.png`: the source image
* `jpeg_q85.jpg`: standard JPEG (open it anywhere)
* `aiq.aiq`: the AIQ file (open it with `aiq decode aiq.aiq out.png` or drop it into the app)
* `aiq_decoded.png`: exactly what `aiq.aiq` decodes to
* `aiq_block_map.png`: the strength chosen for each 8×8 block (light = gentle, dark = strong)

Check one yourself:

```sh
aiq decode examples/kodim23/aiq.aiq /tmp/k23.png    # identical to aiq_decoded.png
```

`summary.json` has the same numbers in machine-readable form.
