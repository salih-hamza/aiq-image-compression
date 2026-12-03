#!/usr/bin/env python3
"""
Generates publication-grade dark-themed PNG charts in `docs/charts/` directly from
`docs/site/v09_data.js`, matching the exact palette and typography of `docs/site/`.
"""
from __future__ import annotations
from decimal import Decimal, ROUND_HALF_UP
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_JS = ROOT / "docs" / "site" / "v09_data.js"
OUT_DIR = ROOT / "docs" / "charts"
FONTS_DIR = ROOT / "docs" / "site" / "fonts"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

DATA = json.loads(
    DATA_JS.read_text(encoding="utf-8")
    .removeprefix("window.AIQ_DATA = ")
    .rstrip(";\n")
)

SERIES = [
    ("aiq_v5",     "AIQ v0.9 (4:2:0)",   "#22c55e", 2.9, ""),
    ("aiq_v5_444", "AIQ v0.9 (4:4:4)",   "#2dd4bf", 2.1, "6 3"),
    ("jxl",        "JPEG XL (v0.13)",    "#a78bfa", 2.5, ""),
    ("jpeg",       "JPEG",               "#60a5fa", 2.1, ""),
    ("no_ai",      "Same codec, no AI",  "#f59e0b", 1.9, "4 3"),
    ("aiq_v4",     "AIQ v0.8 (aiq_v4)",  "#94a3b8", 1.6, "2 3"),
    ("aiq_v3",     "AIQ v0.6 (aiq_v3)",  "#64748b", 1.4, "2 4"),
]

BASE_CSS = f"""
@font-face {{ font-family:"Plus Jakarta Sans"; font-weight:400 800; src:url("{(FONTS_DIR / 'sans-latin.woff2').as_uri()}") format("woff2"); }}
@font-face {{ font-family:"Plus Jakarta Sans"; font-weight:400 800; src:url("{(FONTS_DIR / 'sans-latin-ext.woff2').as_uri()}") format("woff2"); unicode-range:U+0100-02BA; }}
@font-face {{ font-family:"Newsreader"; font-weight:400 700; src:url("{(FONTS_DIR / 'serif-latin.woff2').as_uri()}") format("woff2"); }}
@font-face {{ font-family:"Newsreader"; font-weight:400 700; src:url("{(FONTS_DIR / 'serif-latin-ext.woff2').as_uri()}") format("woff2"); unicode-range:U+0100-02BA; }}
* {{ box-sizing: border-box; }}
html, body {{
  margin: 0; padding: 0;
  overflow: hidden;
  background: #111622; color: #eef2f8;
  font-family: "Plus Jakarta Sans", "Segoe UI", system-ui, sans-serif;
  -webkit-font-smoothing: antialiased;
}}
::-webkit-scrollbar {{ display: none; }}
code {{
  font-family: ui-monospace, "Cascadia Mono", Consolas, monospace;
  background: #202a3d; border: 1px solid #2a364c;
  padding: 1px 5px; border-radius: 5px;
  font-size: 0.87em; color: #dbe5f4; font-weight: 500;
}}
.frame {{ padding: 26px 28px 24px; }}
.ey {{ font-size: 12px; font-weight: 700; letter-spacing: .04em; color: #22c55e; margin-bottom: 4px; }}
h1 {{ font-family: "Newsreader", Georgia, serif; font-size: 30px; font-weight: 600; margin: 0 0 6px; letter-spacing: -0.02em; }}
.sub {{ font-size: 13.5px; color: #9aa7bc; margin: 0 0 14px; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
.leg {{
  display: inline-flex; align-items: center; gap: 7px;
  font-size: 12px; font-weight: 650; color: #c5cedc;
  background: #182030; border: 1px solid #2a364c; border-radius: 99px;
  padding: 5px 11px;
}}
.leg i {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
.grid2 {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; }}
.grid3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }}
.panel {{
  background: #182030; border: 1px solid #2a364c; border-radius: 14px;
  padding: 14px 16px 12px;
}}
.phead {{ display: flex; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 8px; }}
.phead b {{ font-size: 15px; color: #eef2f8; }}
.phead .tag {{ font-size: 11.5px; font-weight: 700; color: #22c55e; background: rgba(34,197,94,.13); border: 1px solid rgba(34,197,94,.32); padding: 2px 8px; border-radius: 99px; font-variant-numeric: tabular-nums; }}
.phead .tag.m {{ color: #a78bfa; background: rgba(167,139,250,.13); border-color: rgba(167,139,250,.32); }}
.plot {{ background: #202a3d; border: 1px solid #2a364c; border-radius: 10px; padding: 6px 4px 2px; }}
svg {{ width: 100%; height: auto; display: block; }}
.foot {{ margin-top: 10px; font-size: 11.5px; color: #7e8ca3; display: flex; justify-content: space-between; }}
.bar-row {{ display: grid; grid-template-columns: 150px 1fr 64px; align-items: center; gap: 8px; margin: 6px 0; font-size: 12.5px; }}
.track {{ height: 11px; background: #263248; border-radius: 99px; overflow: hidden; }}
.fill {{ height: 100%; border-radius: 99px; }}
.val {{ text-align: right; font-weight: 700; font-variant-numeric: tabular-nums; }}
.good {{ color: #22c55e; }} .bad {{ color: #f87171; }}
"""


def fmt_pct(v: float | None, d: int = 1) -> str:
    if v is None:
        return "—"
    q = Decimal("10") ** -d
    mag = Decimal(str(abs(v))).quantize(q, rounding=ROUND_HALF_UP)
    return f"{'+' if v > 0 else '−'}{mag}%"


def render_rd_svg(ds: dict, field: str, y_label: str, prac_y: tuple[float, float], dec: int, W: int = 620, H: int = 320) -> str:
    series_pts = []
    for mk, lbl, col, sw, dash in SERIES:
        m = ds["methods"].get(mk)
        if not m:
            continue
        pts = sorted(
            [p for p in m["points"] if p.get(field) is not None],
            key=lambda p: p["bpp"],
        )
        if len(pts) >= 2:
            series_pts.append((mk, lbl, col, sw, dash, pts))

    all_pts = [p for *_, pts in series_pts for p in pts]
    x_min = 0.0
    x_max = min(max(p["bpp"] for p in all_pts), max(1.8, min(3.0, max(p["bpp"] for p in all_pts) * 0.78)))
    y_min = max(min(p[field] for p in all_pts), prac_y[0])
    y_max = min(max(p[field] for p in all_pts), prac_y[1])
    if field == "ssim":
        y_max = 1.0
    yp = (y_max - y_min) * 0.05 or 1.0
    if field != "ssim":
        y_max += yp
    y_min -= yp * 0.6

    PL, PR, PT, PB = 56, 16, 14, 38
    PW, PH = W - PL - PR, H - PT - PB
    sx = lambda x: PL + (x - x_min) / max(1e-9, x_max - x_min) * PW
    sy = lambda y: PT + PH - (y - y_min) / max(1e-9, y_max - y_min) * PH

    cid = f"c_{ds['key']}_{field}"
    out = [f'<svg viewBox="0 0 {W} {H}">']
    out.append(f'<defs><clipPath id="{cid}"><rect x="{PL}" y="{PT}" width="{PW}" height="{PH}"/></clipPath></defs>')
    for i in range(6):
        yv = y_min + (y_max - y_min) * i / 5
        yy = sy(yv)
        da = '' if i == 0 else 'stroke-dasharray="3 4"'
        out.append(f'<line x1="{PL}" y1="{yy:.1f}" x2="{W-PR}" y2="{yy:.1f}" stroke="#2c3952" {da}/>')
        out.append(f'<text x="{PL-8}" y="{yy+4:.1f}" text-anchor="end" fill="#8c99ae" font-size="11">{yv:.{dec}f}</text>')
    for i in range(6):
        xv = x_min + (x_max - x_min) * i / 5
        xx = sx(xv)
        da = '' if i == 0 else 'stroke-dasharray="3 4"'
        out.append(f'<line x1="{xx:.1f}" y1="{PT}" x2="{xx:.1f}" y2="{H-PB}" stroke="#2c3952" {da}/>')
        out.append(f'<text x="{xx:.1f}" y="{H-PB+16}" text-anchor="middle" fill="#8c99ae" font-size="11">{xv:.2f}</text>')
    out.append(f'<text x="{PL+PW/2:.1f}" y="{H-5}" text-anchor="middle" fill="#b4bfd1" font-size="11.5" font-weight="600">Bit rate (bpp — left is smaller)</text>')
    out.append(f'<text transform="translate(14,{PT+PH/2:.1f}) rotate(-90)" text-anchor="middle" fill="#b4bfd1" font-size="11.5" font-weight="600">{y_label}</text>')

    out.append(f'<g clip-path="url(#{cid})">')
    # Draw secondary curves first, AIQ v0.9 & JXL on top so key curves pop
    order = ["aiq_v3", "aiq_v4", "jpeg", "no_ai", "aiq_v5_444", "jxl", "aiq_v5"]
    series_pts.sort(key=lambda t: order.index(t[0]) if t[0] in order else 0)
    for mk, lbl, col, sw, dash, pts in series_pts:
        path = " ".join(f"{'M' if i==0 else 'L'}{sx(p['bpp']):.1f},{sy(p[field]):.1f}" for i, p in enumerate(pts))
        da = f'stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<path d="{path}" fill="none" stroke="{col}" stroke-width="{sw}" {da} stroke-linecap="round" stroke-linejoin="round"/>')
        for p in pts:
            cx, cy = sx(p["bpp"]), sy(p[field])
            if PL - 2 <= cx <= W - PR + 2 and PT - 2 <= cy <= H - PB + 2:
                out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.9" fill="{col}" stroke="#182030" stroke-width="1.1"/>')
    out.append("</g></svg>")
    return "".join(out)


def page_html(body: str) -> str:
    return f"<!doctype html><html><head><meta charset='utf-8'><style>{BASE_CSS}</style></head><body><div class='frame'>{body}</div></body></html>"


def build_rd_grid(metric: str, title: str, y_label: str, prac_y: tuple[float, float], dec: int, keys: list[str], bd_field: str) -> tuple[str, int, int]:
    leg = "".join(
        f'<span class="leg"><i style="background:{col}"></i>{lbl}</span>'
        for mk, lbl, col, *_ in SERIES
        if any(mk in DATA["datasets"][k]["methods"] for k in keys)
    )
    panels = []
    for k in keys:
        ds = DATA["datasets"][k]
        vj = ds["bd"]["jpeg"].get("aiq_v5", {}).get(bd_field)
        vx = ds["bd"]["jxl"].get("aiq_v5", {}).get(bd_field)
        w_svg, h_svg = (430, 310) if len(keys) == 3 else (630, 315)
        svg = render_rd_svg(ds, metric, y_label, prac_y, dec, w_svg, h_svg)
        panels.append(f"""
        <div class="panel">
          <div class="phead">
            <b>{ds['label_en']}</b>
            <span>
              <span class="tag">vs JPEG {fmt_pct(vj, 1)}</span>
              <span class="tag m">vs JXL {fmt_pct(vx, 1)}</span>
            </span>
          </div>
          <div class="plot">{svg}</div>
        </div>""")
    cls = "grid3" if len(keys) == 3 else "grid2"
    foot_left = (
        "Generated from docs/data/v09_*.json · Tecnick per-point PSNR-YUV omitted in upstream JSON (BD-rate −12.88% vs JXL)"
        if metric == "psnr_yuv"
        else "Generated automatically from docs/data/v09_*.json"
    )
    html = page_html(f"""
      <div class="ey">AIQ v0.9 · aiq_v5 (19,912 params) · AIQ6 · libjxl v0.13.0 (cjxl -e 7)</div>
      <h1>Rate–Distortion Curves — {title}</h1>
      <p class="sub">Top-left = higher visual quality at smaller file size. Practical operating range shown; every AIQ file bit-exact verified (<code>--verify</code>).</p>
      <div class="legend">{leg}</div>
      <div class="{cls}">{''.join(panels)}</div>
      <div class="foot"><span>{foot_left}</span><span>Negative BD-rate = smaller files at equal quality</span></div>
    """)
    return html, 1400, (575 if len(keys) == 3 else 990)


def build_bdrate_turnaround() -> tuple[str, int, int]:
    # Left: v0.9 vs JXL across all 4 datasets (4 metrics)
    # Right: v0.8 (aiq_v4) vs v0.9 (aiq_v5) on Kodak 24 & CLIC 100 (vs JXL)
    metrics = [("s2", "SSIMULACRA2", "#22c55e"), ("ssim", "SSIM", "#2dd4bf"), ("psnr_rgb", "PSNR-RGB", "#60a5fa"), ("psnr_yuv", "PSNR-YUV", "#a78bfa")]
    ds_keys = ["tecnick", "fourk", "clic", "kodak"]

    left_blocks = []
    for dk in ds_keys:
        ds = DATA["datasets"][dk]
        bx = ds["bd"]["jxl"]["aiq_v5"]
        rows = []
        for mk, mlbl, col in metrics:
            v = bx[mk]
            w = min(100, abs(v) / 26.0 * 100)
            rows.append(f'<div class="bar-row"><span style="color:#c5cedc;font-weight:600">{mlbl}</span><div class="track"><div class="fill" style="width:{w:.1f}%;background:{col}"></div></div><span class="val good">{fmt_pct(v, 2)}</span></div>')
        left_blocks.append(f'<div style="margin-bottom:13px"><div style="font-size:13.5px;font-weight:750;margin-bottom:4px;color:#eef2f8">{ds["label_en"]} <span style="color:#7e8ca3;font-weight:500">({ds["images"]} images)</span></div>{"".join(rows)}</div>')

    # Right: diverging horizontal bar chart v0.8 vs v0.9 on Kodak 24 & CLIC 100 vs JXL
    def turn_block(title: str, v4: dict, v5: dict) -> str:
        items = []
        for mk, mlbl, _ in metrics:
            a = v4[mk]
            b = v5[mk]
            def div_bar(val: float, is_v5: bool) -> str:
                scale = 24.0
                w = min(48.0, abs(val) / scale * 48.0)
                left = (50.0 - w) if val < 0 else 50.0
                col = "#22c55e" if (val < 0 and is_v5) else ("#64748b" if val < 0 else "#f87171")
                return f'<div style="position:relative;height:10px;background:#263248;border-radius:99px"><div style="position:absolute;left:50%;top:0;bottom:0;width:1px;background:#5b6b86"></div><div style="position:absolute;left:{left:.1f}%;width:{w:.1f}%;top:0;bottom:0;background:{col};border-radius:99px"></div></div>'
            items.append(f"""
              <div style="display:grid;grid-template-columns:108px 1fr 70px;align-items:center;gap:8px;margin:4px 0;font-size:12px">
                <span style="color:#9aa7bc">{mlbl} (v0.8)</span>{div_bar(a, False)}<span class="val {'good' if a<0 else 'bad'}">{fmt_pct(a, 1)}</span>
              </div>
              <div style="display:grid;grid-template-columns:108px 1fr 70px;align-items:center;gap:8px;margin:2px 0 9px;font-size:12px">
                <span style="color:#eef2f8;font-weight:700">{mlbl} (v0.9)</span>{div_bar(b, True)}<span class="val good">{fmt_pct(b, 1)}</span>
              </div>""")
        return f'<div style="margin-bottom:14px"><div style="font-size:13.5px;font-weight:750;margin-bottom:6px;color:#eef2f8">{title} <span style="color:#7e8ca3;font-weight:500">(← smaller than JXL | larger →)</span></div>{"".join(items)}</div>'

    h8k = DATA["historical"]["v08_kodak_vs_jxl"]
    v4_kod = {"s2": h8k["s2"], "ssim": h8k["ssim"], "psnr_rgb": h8k["psnr"], "psnr_yuv": h8k["psnr_yuv"]}
    v5_kod = DATA["datasets"]["kodak"]["bd"]["jxl"]["aiq_v5"]
    v4_clic = DATA["datasets"]["clic"]["bd"]["jxl"]["aiq_v4"]
    v5_clic = DATA["datasets"]["clic"]["bd"]["jxl"]["aiq_v5"]

    html = page_html(f"""
      <div class="ey">BD-Rate Overview &amp; Generation Leap</div>
      <h1>AIQ v0.9 vs JPEG XL v0.13.0 — All 4 Datasets &amp; v0.8 → v0.9 Turnaround</h1>
      <p class="sub">Switching from pure-SSIM <code>aiq_v4</code> (PSNR-HVS) to mixed-teacher <code>aiq_v5</code> (MS-SSIM + CfL + RDOQ) puts AIQ ahead of JPEG XL across all 16 dataset×metric cells.</p>
      <div class="grid2">
        <div class="panel">
          <div class="phead"><b>v0.9 (aiq_v5) BD-rate vs JPEG XL</b><span class="tag">16 / 16 wins</span></div>
          {''.join(left_blocks)}
        </div>
        <div class="panel">
          <div class="phead"><b>v0.8 (aiq_v4) → v0.9 (aiq_v5) vs JPEG XL</b><span class="tag m">Mixed teacher impact</span></div>
          {turn_block("Kodak 24 (22 q)", v4_kod, v5_kod)}
          {turn_block("CLIC 2020 valid (100 photos, 15 q)", v4_clic, v5_clic)}
        </div>
      </div>
      <div class="foot"><span>Measured with official libjxl v0.13.0 (cjxl -e 7) and ssimulacra2</span><span>Negative = smaller file at identical quality</span></div>
    """)
    return html, 1400, 755


def build_ablation_and_speed() -> tuple[str, int, int]:
    steps = DATA["ablation"]["steps"]
    rdoq = DATA["ablation"]["rdoq"]

    def wf_panel(field: str, title: str) -> str:
        mx = max(abs(s[field]) for s in steps) * 1.05
        rows = []
        prev = 0.0
        for s in steps:
            v = s[field]
            delta = v - prev
            prev = v
            w = abs(v) / mx * 100
            col = "#22c55e" if s["kind"] == "ai" else "#f59e0b"
            rows.append(f"""
              <div style="display:grid;grid-template-columns:255px 1fr 122px;align-items:center;gap:10px;padding:7px 0;border-bottom:1px solid #263248;font-size:12.5px">
                <span style="color:{'#eef2f8' if s['kind']=='ai' else '#c5cedc'};font-weight:{'750' if s['kind']=='ai' else '550'}">{s['label_en']}</span>
                <div class="track" style="height:13px"><div class="fill" style="width:{w:.1f}%;background:{col}"></div></div>
                <span class="val"><span class="good">{fmt_pct(v, 1)}</span> <span style="color:#7e8ca3;font-size:11px;font-weight:500">({fmt_pct(delta, 1)})</span></span>
              </div>""")
        return f"""
        <div class="panel">
          <div class="phead"><b>{title}</b><span class="tag">Kodak 24 · 22 q</span></div>
          {''.join(rows)}
          <div style="margin-top:10px;font-size:12px;color:#9aa7bc">
            Isolated <b>RDOQ (λ=0 → 0.03)</b>: {fmt_pct(rdoq['without_rdoq'][field], 2)} → <b class="good">{fmt_pct(rdoq['with_rdoq'][field], 2)}</b>
            &nbsp;·&nbsp; <span style="color:#f59e0b">■</span> codec tools &nbsp; <span style="color:#22c55e">■</span> <code>aiq_v5</code> neural net
          </div>
        </div>"""

    html = page_html(f"""
      <div class="ey">Step-by-Step Ablation (Kodak 24 · BD-rate vs JPEG)</div>
      <h1>Where Does the Compression Saving Come From?</h1>
      <p class="sub">Incremental contribution of every component inside the v0.9 codec. Adding <code>16×16</code> blocks alone on Annex K temporarily dips SSIMULACRA2 before EPF, gradient restoration and MS-SSIM tables unlock the full gain.</p>
      <div class="grid2">
        {wf_panel("s2", "SSIMULACRA2 BD-rate vs JPEG")}
        {wf_panel("ssim", "SSIM BD-rate vs JPEG")}
      </div>
      <div class="foot"><span>Source: docs/data/v09_ablation_kodak.json &amp; v09_rdoq0_kodak.json</span><span>Delta in parentheses = step gain</span></div>
    """)
    return html, 1400, 545


def build_bands_overview() -> tuple[str, int, int]:
    ds_keys = ["tecnick", "clic", "fourk", "kodak"]
    band_labels = [("10-40", "q10–40 · Low"), ("45-75", "q45–75 · Web"), ("78-90", "q78–90 · Phone"), ("91-97", "q91–97 · High")]
    panels = []
    for dk in ds_keys:
        ds = DATA["datasets"][dk]
        bv = ds["bands_vs_jpeg"]
        b_cards = []
        for bk, blbl in band_labels:
            rows = []
            for mk, mlbl, col in [("aiq_v5", "AIQ v0.9 (4:2:0)", "#22c55e"), ("jxl", "JPEG XL v0.13", "#a78bfa"), ("no_ai", "No AI (fixed)", "#f59e0b")]:
                arr = bv.get(mk)
                if not arr:
                    continue
                r = next((x for x in arr if x["band"] == bk), None)
                if not r or r["s2"] is None:
                    continue
                w = min(100, abs(r["s2"]) / 66.0 * 100)
                ntag = f' <span style="color:#7e8ca3;font-size:10px">(n={r["n_s2"]})</span>' if r.get("n_s2", ds["images"]) < ds["images"] else ""
                rows.append(f'<div style="display:grid;grid-template-columns:138px 1fr 56px;align-items:center;gap:7px;margin:3px 0;font-size:11.5px"><span style="color:#c5cedc">{mlbl}{ntag}</span><div class="track" style="height:9px"><div class="fill" style="width:{w:.1f}%;background:{col}"></div></div><span class="val good">{fmt_pct(r["s2"], 1)}</span></div>')
            n_ai = next((x["n_s2"] for x in bv.get("aiq_v5", []) if x["band"] == bk), ds["images"])
            b_cards.append(f'<div style="background:#202a3d;border:1px solid #2a364c;border-radius:9px;padding:9px 11px"><div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:5px"><b>{blbl}</b><span style="color:#7e8ca3">n={n_ai}/{ds["images"]}</span></div>{"".join(rows)}</div>')
        panels.append(f'<div class="panel"><div class="phead"><b>{ds["label_en"]}</b><span class="tag">{ds["images"]} images</span></div><div class="grid2" style="gap:9px">{"".join(b_cards)}</div></div>')

    html = page_html(f"""
      <div class="ey">Quality Band Savings vs Baseline JPEG (SSIMULACRA2)</div>
      <h1>File-Size Savings Across Low, Web, Phone &amp; Near-Lossless Bands</h1>
      <p class="sub">Bands are defined by JPEG's quality intervals (<code>q10–40</code>, <code>q45–75</code>, <code>q78–90</code>, <code>q91–97</code>). Every method's file size is interpolated on its own curve at identical SSIMULACRA2.</p>
      <div class="grid2">{''.join(panels)}</div>
      <div class="foot"><span>In q10–40, JXL's minimum q5 already exceeds JPEG q10 on most scenes (see README table for exact JXL n)</span><span>Negative = smaller than JPEG</span></div>
    """)
    return html, 1400, 725


def build_model_and_speed() -> tuple[str, int, int]:
    ev = DATA["model_eval"]["models"]
    ev_rows = []
    for m, lbl, col in [("aiq_v5", "aiq_v5 (v0.9 · msssim)", "#22c55e"), ("aiq_v3", "aiq_v3 (v0.4 · flat)", "#60a5fa"), ("aiq_v4", "aiq_v4 (v0.8 · psnrhvs)", "#94a3b8")]:
        info = ev[m]
        bf = info["best_fixed"]
        ratio = bf["regret"] / info["regret_bits_per_block"]
        w_m = info["regret_bits_per_block"] / 42.0 * 100
        w_f = bf["regret"] / 42.0 * 100
        ev_rows.append(f"""
          <div style="margin-bottom:11px;padding:10px 12px;background:#202a3d;border:1px solid #2a364c;border-radius:9px">
            <div style="display:flex;justify-content:space-between;font-size:12.5px;margin-bottom:5px">
              <b>{lbl}</b>
              <span style="color:{col};font-weight:750">{info['oracle_agree_pct']:.1f}% oracle match · {ratio:.1f}× lower regret</span>
            </div>
            <div style="display:grid;grid-template-columns:125px 1fr 82px;align-items:center;gap:8px;font-size:11.5px;margin:3px 0">
              <span style="color:#eef2f8">Neural network</span><div class="track"><div class="fill" style="width:{w_m:.1f}%;background:{col}"></div></div><span class="val">{info['regret_bits_per_block']:.3f} bit/blk</span>
            </div>
            <div style="display:grid;grid-template-columns:125px 1fr 82px;align-items:center;gap:8px;font-size:11.5px;margin:3px 0">
              <span style="color:#8c99ae">Best fixed mode</span><div class="track"><div class="fill" style="width:{w_f:.1f}%;background:#475569"></div></div><span class="val" style="color:#9aa7bc">{bf['regret']:.2f} bit/blk</span>
            </div>
          </div>""")

    fk = DATA["datasets"]["fourk"]["methods"]
    sp_items = [("jpeg", "JPEG", "#60a5fa"), ("aiq_v5", "AIQ v0.9 (4:2:0)", "#22c55e"), ("jxl", "JPEG XL (cjxl -e 7)", "#a78bfa"), ("aiq_v5_444", "AIQ v0.9 (4:4:4)", "#2dd4bf")]
    sp_rows = []
    for k, lbl, col in sp_items:
        enc, dec = fk[k]["enc_ms_mp"], fk[k]["dec_ms_mp"]
        sp_rows.append(f"""
          <div style="margin-bottom:10px">
            <div style="font-size:12.5px;font-weight:700;margin-bottom:3px;color:#eef2f8">{lbl}</div>
            <div style="display:grid;grid-template-columns:70px 1fr 78px;align-items:center;gap:8px;font-size:11.5px;margin:2px 0">
              <span style="color:#9aa7bc">Encode</span><div class="track"><div class="fill" style="width:{enc/1200*100:.1f}%;background:{col}"></div></div><span class="val">{enc:.0f} ms/MP</span>
            </div>
            <div style="display:grid;grid-template-columns:70px 1fr 78px;align-items:center;gap:8px;font-size:11.5px;margin:2px 0">
              <span style="color:#9aa7bc">Decode</span><div class="track"><div class="fill" style="width:{dec/1200*100:.1f}%;background:{col};opacity:.65"></div></div><span class="val">{dec:.0f} ms/MP</span>
            </div>
          </div>""")

    html = page_html(f"""
      <div class="ey">Model Verification (827,186 Unseen Blocks) &amp; 4K Speed</div>
      <h1>aiq_v5 Architecture (19,912 Params), Regret &amp; 4K Throughput</h1>
      <p class="sub"><code>86 → 128 → 64 → 8</code> ReLU MLP = <code>11,136 + 8,256 + 520 = 19,912</code> params (19,712 MACs/block, 251 KB plain text, <b>0 AI in decoder</b>).</p>
      <div class="grid2">
        <div class="panel">
          <div class="phead"><b>Held-out <code>aiq eval</code> Regret vs Best Fixed Table</b><span class="tag">85.1% match</span></div>
          {''.join(ev_rows)}
          <div style="font-size:11.5px;color:#7e8ca3">Evaluated on Kodak 24 + CLIC 100 unseen blocks; each model tested against its own table set &amp; teacher.</div>
        </div>
        <div class="panel">
          <div class="phead"><b>6× 4K CC0 Median Speed (q40–95, 256-row strips)</b><span class="tag m">90 ms/MP dec</span></div>
          {''.join(sp_rows)}
          <div style="font-size:11.5px;color:#7e8ca3">AIQ parallelizes 256-row strips across CPU cores; cjxl/djxl invoked with <code>--num_threads 1</code> per image inside parallel bench.</div>
        </div>
      </div>
      <div class="foot"><span>Sources: docs/data/v09_model_eval.json &amp; v09_jxl_4k.json</span><span>Lower regret &amp; lower ms/MP are better</span></div>
    """)
    return html, 1400, 565


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("curves_ssimulacra2.png", *build_rd_grid("s2", "SSIMULACRA2 (Perceptual)", "SSIMULACRA2 (higher is better)", (25, 96), 0, ["tecnick", "clic", "fourk", "kodak"], "s2")),
        ("curves_ssim.png",        *build_rd_grid("ssim", "SSIM (Structural)", "SSIM (higher is better)", (0.85, 1.0), 3, ["tecnick", "clic", "fourk", "kodak"], "ssim")),
        ("curves_psnr_rgb.png",    *build_rd_grid("psnr_rgb", "PSNR-RGB (dB)", "PSNR-RGB dB (higher is better)", (28, 46), 1, ["tecnick", "clic", "fourk", "kodak"], "psnr_rgb")),
        ("curves_psnr_yuv.png",    *build_rd_grid("psnr_yuv", "PSNR-YUV (dB)", "PSNR-YUV dB (higher is better)", (30, 48), 1, ["clic", "fourk", "kodak"], "psnr_yuv")),
        ("bdrate_turnaround.png",  *build_bdrate_turnaround()),
        ("ablation_waterfall.png", *build_ablation_and_speed()),
        ("bands_overview.png",     *build_bands_overview()),
        ("model_and_speed.png",    *build_model_and_speed()),
    ]
    tmp = Path(tempfile.mkdtemp(prefix="aiq_charts_"))
    prof = Path(tempfile.mkdtemp(prefix="aiq_edge_ch_"))
    try:
        for fname, html, w, h in jobs:
            hp = tmp / (fname + ".html")
            hp.write_text(html, encoding="utf-8")
            dst = OUT_DIR / fname
            subprocess.run([
                str(EDGE), "--headless=new", "--disable-gpu",
                "--force-device-scale-factor=1",
                f"--user-data-dir={prof}",
                f"--window-size={w},{h}",
                "--virtual-time-budget=1200",
                f"--screenshot={dst}",
                hp.as_uri(),
            ], check=True, capture_output=True, timeout=30)
            print(f"CHART OK: docs/charts/{fname} ({w}x{h}, {dst.stat().st_size // 1024} KB)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(prof, ignore_errors=True)


if __name__ == "__main__":
    main()
