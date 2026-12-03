#!/usr/bin/env python3
"""
Builds unified v0.9 (aiq_v5) website data (`docs/site/v09_data.js`), updates
`docs/data/*.csv`, optionally recalibrates `src/server.rs` (`CAL_*`, `typical_q`),
and verifies no stale v0.3-v0.8 parameter counts or claims remain across screens.

Usage:
  python scripts/build_site_data.py [--zip path/to/v09_olcumler.zip] [--update-server] [--check]
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import re
import statistics
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "docs" / "data"
SITE_DIR = ROOT / "docs" / "site"
SERVER_RS = ROOT / "src" / "server.rs"


def classify_method(m: dict, idx: int) -> str:
    spec = (m.get("spec") or m.get("name") or "").lower()
    name = (m.get("name") or "").lower()
    if name == "jpeg" or spec == "jpeg":
        return "jpeg"
    if name == "jxl" or spec == "jxl":
        return "jxl"
    if "aiq_v5" in spec or "aiq_v5" in name:
        return "aiq_v5_444" if "~444" in spec else "aiq_v5"
    if "aiq_v4" in spec or "aiq_v4" in name:
        has_spec = bool(m.get("spec"))
        return "aiq_v4_444" if ("~444" in spec or (not has_spec and name.endswith("@s4"))) else "aiq_v4"
    if "aiq_v3" in spec or "aiq_v3" in name or "v3_genel" in name:
        return "aiq_v3"
    if "fixed0" in spec or "fixed0" in name:
        if "msssim" in spec:
            return "no_ai"
        if "annexk" in spec:
            return f"fixed_{idx}"
        return "no_ai"
    return f"other_{idx}"


def clean_speed(points: list[dict], field: str) -> float | None:
    vals = [
        p[field] for p in points
        if field in p and p[field] is not None and 40 <= p.get("q", 0) <= 95 and p[field] > 0
    ]
    if not vals:
        vals = [p[field] for p in points if field in p and p[field] is not None and p[field] > 0]
    if not vals:
        return None
    med = statistics.median(vals)
    filtered = [v for v in vals if v <= med * 3.0]
    return round(statistics.median(filtered or vals), 1)


def normalize_dataset(raw: dict, key: str, label_en: str, label_tr: str, source_file: str) -> dict:
    methods_by_key: dict[str, dict] = {}
    name_to_key: dict[str, str] = {}
    for idx, m in enumerate(raw.get("methods", [])):
        mk = classify_method(m, idx)
        # Avoid overwriting if two specs classify identically
        if mk in methods_by_key:
            mk = f"{mk}_{idx}"
        name_to_key[m["name"]] = mk
        pts = []
        for p in m.get("points", []):
            pt = {
                "q": p["q"],
                "bpp": round(float(p["bpp"]), 5),
                "ssim": round(float(p["ssim"]), 5),
                "ssim_db": round(float(p["ssim_db"]), 4),
                "psnr_rgb": round(float(p["psnr_rgb"]), 4),
            }
            if p.get("psnr_yuv") is not None:
                pt["psnr_yuv"] = round(float(p["psnr_yuv"]), 4)
            if p.get("s2") is not None:
                pt["s2"] = round(float(p["s2"]), 3)
            if p.get("ms_per_mp") is not None:
                pt["enc_ms"] = round(float(p["ms_per_mp"]), 2)
            if p.get("dec_ms_per_mp") is not None:
                pt["dec_ms"] = round(float(p["dec_ms_per_mp"]), 2)
            pts.append(pt)
        methods_by_key[mk] = {
            "raw_name": m["name"],
            "spec": m.get("spec", m["name"]),
            "points": pts,
            "enc_ms_mp": clean_speed(pts, "enc_ms"),
            "dec_ms_mp": clean_speed(pts, "dec_ms"),
        }

    bd_map: dict[str, dict[str, dict]] = {"jpeg": {}, "jxl": {}}
    for row in raw.get("bd", []):
        anc = name_to_key.get(row["anchor"], row["anchor"])
        mk = name_to_key.get(row["method"], row["method"])
        if anc in bd_map:
            bd_map[anc][mk] = {
                "psnr_yuv": round(row["psnr_yuv"], 2) if row.get("psnr_yuv") is not None else None,
                "psnr_rgb": round(row["psnr"], 2) if row.get("psnr") is not None else None,
                "ssim": round(row["ssim"], 2) if row.get("ssim") is not None else None,
                "s2": round(row["s2"], 2) if row.get("s2") is not None else None,
                "n": row.get("n"),
                "n_s2": row.get("n_s2"),
            }

    def norm_bands(rows: list[dict]) -> dict[str, list[dict]]:
        out: dict[str, list[dict]] = {}
        for r in rows:
            mk = name_to_key.get(r["method"], r["method"])
            out.setdefault(mk, []).append({
                "band": r["band"],
                "ssim": round(r["ssim"], 2) if r.get("ssim") is not None else None,
                "psnr_rgb": round(r["psnr"], 2) if r.get("psnr") is not None else None,
                "s2": round(r["s2"], 2) if r.get("s2") is not None else None,
                "n_ssim": r.get("n_ssim"),
                "n_psnr": r.get("n_psnr"),
                "n_s2": r.get("n_s2"),
            })
        return out

    has_psnr_yuv = any(
        "psnr_yuv" in pt
        for m in methods_by_key.values()
        for pt in m["points"]
    )
    return {
        "key": key,
        "label_en": label_en,
        "label_tr": label_tr,
        "images": raw.get("images"),
        "source": source_file,
        "pending_curves": False,
        "has_psnr_yuv": has_psnr_yuv,
        "methods": methods_by_key,
        "bd": bd_map,
        "bands_vs_jpeg": norm_bands(raw.get("bands", [])),
        "bands_vs_jxl": norm_bands(raw.get("bands_vs_jxl", [])),
    }


def load_json_if(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def parse_ablation(abl_raw: dict | None, rdoq0_raw: dict | None) -> dict | None:
    if not abl_raw:
        return None
    step_labels = [
        ("fixed0@annexk:1", "Base AIQ (8×8 + arithmetic coder)", "Temel AIQ (8×8 + aralık kodlayıcı)", "tool"),
        ("fixed0@annexk:1~db", "+ Deblocking filter", "+ Blok izi temizleme (deblock)", "tool"),
        ("fixed0@annexk:1~16~db", "+ 16×16 blocks", "+ 16×16 büyük bloklar", "tool"),
        ("fixed0@annexk:1~32~db~epf", "+ 32×32 blocks & EPF", "+ 32×32 bloklar ve EPF", "tool"),
        ("fixed0@annexk:1~32~db~epf~gr~dcf", "+ Gradient restoration & fine DC", "+ Gradyan geri kazanımı ve ince DC", "tool"),
        ("fixed0@annexk:1~32~db~epf~gr~dcf~cfl", "+ CfL (chroma-from-luma)", "+ CfL (renk tahmini)", "tool"),
        ("fixed0@msssim:1.2~32~db~epf~gr~dcf~cfl", "+ MS-SSIM quantization shape (no AI)", "+ MS-SSIM tablo şekli (hâlâ AI yok)", "tool"),
        ("aiq_v5", "+ AI per-block strength (aiq_v5)", "+ AI blok başına güç seçimi (aiq_v5)", "ai"),
    ]
    bd_vs_jpeg = {r["method"]: r for r in abl_raw.get("bd", []) if r.get("anchor") == "jpeg"}
    steps = []
    for m in abl_raw.get("methods", []):
        if m["name"] == "jpeg":
            continue
        spec = (m.get("spec") or m["name"]).lower()
        row = bd_vs_jpeg.get(m["name"])
        if not row:
            continue
        matched = None
        for pat, en, tr, kind in step_labels:
            if pat == "aiq_v5" and "aiq_v5" in spec:
                matched = (en, tr, kind)
                break
            elif spec == pat:
                matched = (en, tr, kind)
                break
        if not matched:
            matched = (m["name"], m["name"], "tool")
        steps.append({
            "name": m["name"],
            "spec": m.get("spec", m["name"]),
            "label_en": matched[0],
            "label_tr": matched[1],
            "kind": matched[2],
            "psnr_yuv": round(row["psnr_yuv"], 2),
            "psnr_rgb": round(row["psnr"], 2),
            "ssim": round(row["ssim"], 2),
            "s2": round(row["s2"], 2) if row.get("s2") is not None else None,
        })

    rdoq_delta = None
    if rdoq0_raw and steps:
        r0 = next((r for r in rdoq0_raw.get("bd", []) if r.get("anchor") == "jpeg" and "aiq_v5" in r["method"]), None)
        full = next((s for s in steps if s["kind"] == "ai"), None)
        if r0 and full:
            rdoq_delta = {
                "without_rdoq": {
                    "psnr_yuv": round(r0["psnr_yuv"], 2),
                    "psnr_rgb": round(r0["psnr"], 2),
                    "ssim": round(r0["ssim"], 2),
                    "s2": round(r0["s2"], 2) if r0.get("s2") is not None else None,
                },
                "with_rdoq": {
                    "psnr_yuv": full["psnr_yuv"],
                    "psnr_rgb": full["psnr_rgb"],
                    "ssim": full["ssim"],
                    "s2": full["s2"],
                },
            }

    no_ai_step = next((s for s in steps if "msssim:1.2" in s["spec"].lower()), None)
    ai_step = next((s for s in steps if s["kind"] == "ai"), None)
    ai_share = None
    if no_ai_step and ai_step:
        ai_share = {
            "no_ai_vs_jpeg": {k: no_ai_step[k] for k in ("psnr_yuv", "psnr_rgb", "ssim", "s2")},
            "ai_vs_jpeg": {k: ai_step[k] for k in ("psnr_yuv", "psnr_rgb", "ssim", "s2")},
            "ai_delta_pp": {
                k: round(ai_step[k] - no_ai_step[k], 2)
                for k in ("psnr_yuv", "psnr_rgb", "ssim", "s2")
                if ai_step.get(k) is not None and no_ai_step.get(k) is not None
            },
        }

    return {
        "images": abl_raw.get("images", 24),
        "steps": steps,
        "ai_share": ai_share,
        "rdoq": rdoq_delta,
    }


def interp_curve(xs: list[float], ys: list[float], x: float) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            if xs[i + 1] == xs[i]:
                return ys[i]
            t = (x - xs[i]) / (xs[i + 1] - xs[i])
            return ys[i] + t * (ys[i + 1] - ys[i])
    return ys[-1]


def build_cal_table(datasets: list[dict], ref_key: str, metric: str) -> list[int] | None:
    """Computes [u8; 101]: index = reference q (0..100), value = AIQ v0.9 q reaching equal mean metric."""
    curves = []
    for ds in datasets:
        if ds.get("pending_curves"):
            continue
        rm = ds["methods"].get(ref_key)
        am = ds["methods"].get("aiq_v5")
        if not rm or not am:
            continue
        rpts = sorted(rm["points"], key=lambda p: p["q"])
        apts = sorted(am["points"], key=lambda p: p["q"])
        rq = [float(p["q"]) for p in rpts]
        rv = [float(p[metric]) for p in rpts]
        # Ensure monotone metric for inverse lookup
        aq_m, av_m = [], []
        for p in apts:
            v = float(p[metric])
            if not av_m or v > av_m[-1]:
                aq_m.append(float(p["q"]))
                av_m.append(v)
        if len(rq) >= 4 and len(aq_m) >= 4:
            curves.append((rq, rv, av_m, aq_m))
    if not curves:
        return None
    out = [1]
    for q in range(1, 101):
        vals = []
        for rq, rv, av_m, aq_m in curves:
            target = interp_curve(rq, rv, float(q))
            aq = interp_curve(av_m, aq_m, target)
            vals.append(aq)
        v = int(round(sum(vals) / len(vals)))
        v = max(out[-1] if q > 1 else 1, min(100, v))
        out.append(v)
    return out


def update_server_cal(datasets: dict[str, dict]) -> bool:
    ds_list = [datasets[k] for k in ("clic", "kodak", "tecnick") if k in datasets and not datasets[k].get("pending_curves")]
    if not ds_list:
        print("[warn] No full v0.9 curves yet to recalibrate server.rs")
        return False
    cal_js = build_cal_table(ds_list, "jpeg", "ssim_db")
    cal_jp = build_cal_table(ds_list, "jpeg", "psnr_rgb")
    cal_xs = build_cal_table(ds_list, "jxl", "ssim_db")
    cal_xp = build_cal_table(ds_list, "jxl", "psnr_rgb")
    if not all((cal_js, cal_jp, cal_xs, cal_xp)):
        print("[warn] Incomplete curves for server.rs recalibration")
        return False

    src = SERVER_RS.read_text(encoding="utf-8")
    names = ", ".join(f"{d['label_en']}" for d in ds_list)

    def fmt_arr(name: str, vals: list[int]) -> str:
        return f"const {name}: [u8; 101] = [{', '.join(str(v) for v in vals)}];"

    src = re.sub(r"const CAL_JPEG_SSIM: \[u8; 101\] = \[[^\]]+\];", fmt_arr("CAL_JPEG_SSIM", cal_js), src)
    src = re.sub(r"const CAL_JPEG_PSNR: \[u8; 101\] = \[[^\]]+\];", fmt_arr("CAL_JPEG_PSNR", cal_jp), src)
    src = re.sub(r"const CAL_JXL_SSIM: \[u8; 101\] = \[[^\]]+\];", fmt_arr("CAL_JXL_SSIM", cal_xs), src)
    src = re.sub(r"const CAL_JXL_PSNR: \[u8; 101\] = \[[^\]]+\];", fmt_arr("CAL_JXL_PSNR", cal_xp), src)

    # Update typical_q AQ array (at JQ = 10, 15, ..., 100) from CAL_JPEG_SSIM
    jqs = list(range(10, 105, 5))
    aqs = [f"{cal_js[q]}." for q in jqs]
    src = re.sub(
        r"const AQ: \[f32; 19\] = \[[^\]]+\];",
        f"const AQ: [f32; 19] = [{', '.join(aqs)}];",
        src,
    )
    # Clean outdated v0.7/local-only comment above CAL_JPEG_SSIM
    src = re.sub(
        r"// Starting points for the probe search:[\s\S]*?/// JPEG vs AIQ by SSIM:",
        f"// Starting points for the probe search: for every reference quality (index) the AIQ v0.9\n"
        f"// (aiq_v5) setting whose mean quality equals the reference's, generated by\n"
        f"// scripts/build_site_data.py from {names}.\n"
        f"/// JPEG vs AIQ by SSIM:",
        src,
        count=1,
    )
    SERVER_RS.write_text(src, encoding="utf-8")
    print(f"Updated CAL_* and typical_q in {SERVER_RS.name} from: {names}")
    return True


def write_csvs(datasets: dict[str, dict]):
    curve_path = DATA_DIR / "rate_quality_curves.csv"
    band_path = DATA_DIR / "band_savings_vs_jpeg.csv"

    with open(curve_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["version", "test_set", "method", "q", "bpp", "ssim", "ssim_db", "psnr_rgb", "psnr_yuv", "ssimulacra2", "enc_ms_per_mp", "dec_ms_per_mp"])
        for dk in ("tecnick", "kodak", "clic", "fourk"):
            ds = datasets.get(dk)
            if not ds or ds.get("pending_curves"):
                continue
            for mk, m in ds["methods"].items():
                for p in m["points"]:
                    w.writerow([
                        "v0.9", dk, mk, p["q"], p["bpp"], p["ssim"], p["ssim_db"],
                        p["psnr_rgb"], p.get("psnr_yuv", ""), p.get("s2", ""),
                        p.get("enc_ms", ""), p.get("dec_ms", ""),
                    ])

    with open(band_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["version", "test_set", "images", "anchor", "band_jpeg_q", "method", "ssim_pct", "psnr_rgb_pct", "ssimulacra2_pct", "n_ssim", "n_psnr", "n_s2"])
        for dk in ("tecnick", "kodak", "clic", "fourk"):
            ds = datasets.get(dk)
            if not ds or ds.get("pending_curves"):
                continue
            for anc_label, field in (("jpeg", "bands_vs_jpeg"), ("jxl", "bands_vs_jxl")):
                for mk, rows in ds.get(field, {}).items():
                    for r in rows:
                        w.writerow([
                            "v0.9", dk, ds["images"], anc_label, r["band"], mk,
                            r["ssim"] if r["ssim"] is not None else "",
                            r["psnr_rgb"] if r["psnr_rgb"] is not None else "",
                            r["s2"] if r["s2"] is not None else "",
                            r.get("n_ssim", ""), r.get("n_psnr", ""), r.get("n_s2", ""),
                        ])
    print(f"Updated CSVs: {curve_path.name}, {band_path.name}")


def run_check() -> int:
    """Checks updated HTML/MD files for accidental stale v0.3-v0.8 claims outside historical rows."""
    targets = [
        SITE_DIR / "index.html",
        SITE_DIR / "idea.html",
        SITE_DIR / "learn.html",
        ROOT / "docs" / "nasil-calisir.html",
        ROOT / "app" / "index.html",
        ROOT / "README.md",
        ROOT / "BENIOKU.md",
    ]
    bad_patterns = [
        (r"local page \(JPEG XL comparison stays on this computer\)", "Outdated local-only JXL footer"),
        (r"New in v0\.4[–-]v0\.6", "Outdated v0.4-v0.6 section title"),
        (r"24\.4\s*M\s*blocks?", "Stale v0.3 24.4M training block count"),
        (r"CLIC.*not measured|Tecnick.*untouched", "Stale unmeasured CLIC/Tecnick claim"),
        (r"λ\s*∝\s*adım\^0[.,]75(?!\s*\))", "Imprecise lambda formula (should be (adım²)^0,75 = adım^1,5)"),
        (r"archived.*no longer updated|arşivlendi", "Outdated archived site notice"),
    ]
    issues = 0
    for p in targets:
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8")
        for pat, desc in bad_patterns:
            for m in re.finditer(pat, txt, flags=re.IGNORECASE):
                line_no = txt[:m.start()].count("\n") + 1
                print(f"[CHECK FAIL] {p.relative_to(ROOT)}:{line_no} — {desc}: {m.group(0)!r}")
                issues += 1
    if issues == 0:
        print("[CHECK OK] 0 stale claims found across checked screens and docs.")
    return issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", help="Path to Colab v09_olcumler.zip to extract into docs/data/")
    ap.add_argument("--update-server", action="store_true", help="Recalibrate CAL_* and typical_q in src/server.rs")
    ap.add_argument("--check", action="store_true", help="Audit HTML/MD files for stale numbers/claims")
    args = ap.parse_args()

    if args.zip:
        zp = Path(args.zip)
        with zipfile.ZipFile(zp) as zf:
            for member in zf.namelist():
                name = Path(member).name
                if name.startswith("v09_") and name.endswith(".json"):
                    dst = DATA_DIR / name
                    dst.write_bytes(zf.read(member))
                    print(f"Extracted -> {dst.relative_to(ROOT)}")

    datasets: dict[str, dict] = {}

    # 1) Tecnick 40 (never-seen final test)
    tec_full = load_json_if(DATA_DIR / "v09_tecnick_full.json")
    tec_v09 = load_json_if(DATA_DIR / "v09_tecnick_jxl.json")
    if tec_full:
        datasets["tecnick"] = normalize_dataset(tec_full, "tecnick", "Tecnick 40 (final test)", "Tecnick 40 (son test)", "v09_tecnick_full.json")
    elif tec_v09:
        ds = normalize_dataset(tec_v09, "tecnick", "Tecnick 40 (final test)", "Tecnick 40 (son test)", "v09_tecnick_jxl.json")
        # Merge v0.8 Tecnick curve for progression comparison
        tec_v08 = load_json_if(DATA_DIR / "v08_settings_tecnick_jxl.json")
        if tec_v08:
            ds_v08 = normalize_dataset(tec_v08, "tecnick_v08", "", "", "v08_settings_tecnick_jxl.json")
            if "aiq_v4" in ds_v08["methods"]:
                ds["methods"]["aiq_v4"] = ds_v08["methods"]["aiq_v4"]
                for anc in ("jpeg", "jxl"):
                    if "aiq_v4" in ds_v08["bd"].get(anc, {}):
                        ds["bd"][anc]["aiq_v4"] = ds_v08["bd"][anc]["aiq_v4"]
        datasets["tecnick"] = ds

    # 2) Kodak 24
    kodak_v09 = load_json_if(DATA_DIR / "v09_jxl_kodak.json")
    if kodak_v09:
        datasets["kodak"] = normalize_dataset(kodak_v09, "kodak", "Kodak 24", "Kodak 24", "v09_jxl_kodak.json")
    else:
        # Verified v0.9 Kodak BD-rate summary from work/v5_final_kodak.log (curves awaiting Colab zip)
        datasets["kodak"] = {
            "key": "kodak",
            "label_en": "Kodak 24",
            "label_tr": "Kodak 24",
            "images": 24,
            "source": "v5_final_kodak.log (awaiting Colab JSON)",
            "pending_curves": True,
            "has_psnr_yuv": False,
            "methods": {},
            "bd": {
                "jpeg": {"aiq_v5": {"psnr_yuv": -29.17, "psnr_rgb": -39.88, "ssim": -29.96, "s2": -51.16, "n": 24, "n_s2": 24}},
                "jxl": {"aiq_v5": {"psnr_yuv": -1.75, "psnr_rgb": -8.46, "ssim": -5.58, "s2": -15.56, "n": 24, "n_s2": 24}},
            },
            "bands_vs_jpeg": {},
            "bands_vs_jxl": {},
        }

    # 3) CLIC 2020 valid
    clic_v09 = load_json_if(DATA_DIR / "v09_jxl_clic.json")
    if clic_v09:
        datasets["clic"] = normalize_dataset(clic_v09, "clic", f"CLIC 2020 ({clic_v09.get('images', 102)})", f"CLIC 2020 ({clic_v09.get('images', 102)})", "v09_jxl_clic.json")
    else:
        datasets["clic"] = {
            "key": "clic",
            "label_en": "CLIC 2020 (100)",
            "label_tr": "CLIC 2020 (100)",
            "images": 100,
            "source": "final_clic_v5 summary (awaiting Colab JSON)",
            "pending_curves": True,
            "has_psnr_yuv": False,
            "methods": {},
            "bd": {
                "jpeg": {"aiq_v5": {"psnr_yuv": -34.30, "psnr_rgb": -44.80, "ssim": -34.60, "s2": -55.40, "n": 100, "n_s2": 100}},
                "jxl": {"aiq_v5": {"psnr_yuv": -1.90, "psnr_rgb": -9.81, "ssim": -3.72, "s2": -12.64, "n": 100, "n_s2": 100}},
            },
            "bands_vs_jpeg": {},
            "bands_vs_jxl": {},
        }

    # 4) 6× 4K CC0
    fourk_v09 = load_json_if(DATA_DIR / "v09_jxl_4k.json")
    if fourk_v09:
        datasets["fourk"] = normalize_dataset(fourk_v09, "fourk", "6× 4K photos", "6× 4K fotoğraf", "v09_jxl_4k.json")
    else:
        datasets["fourk"] = {
            "key": "fourk",
            "label_en": "6× 4K photos",
            "label_tr": "6× 4K fotoğraf",
            "images": 6,
            "source": "awaiting Colab JSON",
            "pending_curves": True,
            "has_psnr_yuv": False,
            "methods": {},
            "bd": {"jpeg": {}, "jxl": {}},
            "bands_vs_jpeg": {},
            "bands_vs_jxl": {},
        }

    ablation = parse_ablation(
        load_json_if(DATA_DIR / "v09_ablation_kodak.json"),
        load_json_if(DATA_DIR / "v09_rdoq0_kodak.json"),
    )
    model_eval = load_json_if(DATA_DIR / "v09_model_eval.json")

    # Historical v0.8 Kodak & Tecnick for transparent v0.8 -> v0.9 turnaround comparison
    v08_kodak_raw = load_json_if(DATA_DIR / "v08_jxl_kodak.json")
    v08_tec_raw = load_json_if(DATA_DIR / "v08_settings_tecnick_jxl.json")
    historical = {
        "v08_kodak_vs_jxl": next((r for r in (v08_kodak_raw or {}).get("bd", []) if r.get("anchor") == "jxl" and "aiq_v4" in r["method"] and r["method"].endswith("@S2")), None),
        "v08_tecnick_vs_jxl": next((r for r in (v08_tec_raw or {}).get("bd", []) if r.get("anchor") == "jxl" and "aiq_v4" in r["method"]), None),
    }

    payload = {
        "version": "0.9",
        "format": "AIQ6",
        "jxl_version": "libjxl v0.13.0 (cjxl -e 7)",
        "model": {
            "name": "aiq_v5",
            "file": "models/aiq_v5.txt",
            "size_bytes": (ROOT / "models" / "aiq_v5.txt").stat().st_size if (ROOT / "models" / "aiq_v5.txt").exists() else 256888,
            "layers": [86, 128, 64, 8],
            "params": 19912,
            "macs_per_block": 19712,
            "layer_breakdown": [
                {"from": 86, "to": 128, "weights": 86 * 128, "biases": 128, "total": 86 * 128 + 128},
                {"from": 128, "to": 64, "weights": 128 * 64, "biases": 64, "total": 128 * 64 + 64},
                {"from": 64, "to": 8, "weights": 64 * 8, "biases": 8, "total": 64 * 8 + 8},
            ],
            "tables": "msssim:0.5, 0.7, 0.9, 1.2, 1.6, 2.1, 2.8, 3.7",
            "teacher": {
                "mix": 0.45,
                "lam_pow": 0.75,
                "k": 0.08,
                "rdoq": 0.03,
                "cfl": True,
                "strip": 256,
                "train_photos": 3000,
                "train_qualities": 9,
                "train_blocks_m": 9.0,
                "epochs": 15,
            },
            "evolution": [
                {"model": "aiq_v3", "codec": "v0.3–v0.4", "arch": "86 → 64 → 32 → 8", "params": 7912, "macs": 7808, "kb": 89, "tables": "flat × 8", "teacher": "SSIM only"},
                {"model": "aiq_v4", "codec": "v0.5–v0.8", "arch": "86 → 128 → 64 → 8", "params": 19912, "macs": 19712, "kb": 252, "tables": "psnrhvs × 8", "teacher": "SSIM only"},
                {"model": "aiq_v5", "codec": "v0.9", "arch": "86 → 128 → 64 → 8", "params": 19912, "macs": 19712, "kb": 251, "tables": "msssim × 8", "teacher": "0.55 SSIM + 0.45 SSE, λ ∝ (step²)^0.75, CfL"},
            ],
        },
        "datasets": datasets,
        "ablation": ablation,
        "model_eval": model_eval,
        "historical": historical,
    }

    SITE_DIR.mkdir(parents=True, exist_ok=True)
    out_js = SITE_DIR / "v09_data.js"
    out_js.write_text("window.AIQ_DATA = " + json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + ";\n", encoding="utf-8")
    print(f"Wrote {out_js.relative_to(ROOT)} ({out_js.stat().st_size / 1024:.1f} KB)")

    ready = [k for k, d in datasets.items() if not d.get("pending_curves")]
    pending = [k for k, d in datasets.items() if d.get("pending_curves")]
    print(f"Datasets with full curves: {ready} | awaiting Colab JSON: {pending} | ablation: {'yes' if ablation else 'pending'} | eval: {'yes' if model_eval else 'pending'}")

    if ready:
        write_csvs(datasets)

    if args.update_server:
        update_server_cal(datasets)

    if args.check:
        issues = run_check()
        if issues:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
