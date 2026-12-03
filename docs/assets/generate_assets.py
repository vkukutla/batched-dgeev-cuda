#!/usr/bin/env python3
"""Regenerates the README's SVG assets (banner and order-80 benchmark chart, light and dark variants).

    python3 docs/assets/generate_assets.py

Standard library only. Inputs:
  docs/assets/spectrum_n80.csv   the eigenvalues of one random 80 x 80 matrix (N(0,1)/sqrt(80) entries), computed with this
                                 repository's CPU port of DGEEV (see the header of that file); the banner is drawn from them.
  BENCH below                    the order-80 timings, copied from the raw logs named in the comments.
  results/a100_fma_cost/raw/ea_bit.csv the Ehrlich-Aberth grid (n = 80, default build), read directly by ea_chart().
  results/a100_full/raw/cpu_sweep.csv, results/a100_sweep2/raw/gpu_sweep_auto.txt, results/raw/gpu_sweep_auto.txt
                                 the order sweep, read by sweep_chart() (same series and normalization as scripts/figures/make_figures.py).
  results/a100_full/ea_truth.csv       errors against 50-digit references, read by truth_chart().
The SVGs use only the system font stack (GitHub renders README images without web fonts) and a fixed palette, so they look the
same everywhere; light and dark files are selected by <picture> in the README.
"""
import csv
import math
import os
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))

SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"

# Same hues as the figures in docs/img (ours = blue, GPU = purple, Eigen = green, OpenBLAS = orange), lifted for dark mode.
THEMES = {
    "light": dict(bg0="#ffffff", bg1="#f1f2fb", panel_stroke="#d0d7de", ink="#1f2328", muted="#57606a", faint="#8c959f",
                  grid="#d8dce6", axis="#aeb6c2", purple="#6250d6", blue="#2a78d6", green="#1baf7a", orange="#d9531c",
                  neutral="#9aa4b2", glow_a="#6250d6", glow_b="#2a78d6", glow_op=0.10, dot_halo=0.22, track="#eef0f4"),
    "dark": dict(bg0="#0d1117", bg1="#141a2c", panel_stroke="#30363d", ink="#f0f6fc", muted="#9198a1", faint="#6e7681",
                 grid="#252c3a", axis="#3b4352", purple="#8b7cf6", blue="#58a6ff", green="#3fb68b", orange="#f0883e",
                 neutral="#6e7681", glow_a="#6250d6", glow_b="#2a78d6", glow_op=0.22, dot_halo=0.35, track="#1a2030"),
}


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def lerp(a, b, t):
    return a + (b - a) * t


def hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def mix(c0, c1, t):
    a, b = hex_to_rgb(c0), hex_to_rgb(c1)
    return "#%02x%02x%02x" % tuple(round(lerp(x, y, t)) for x, y in zip(a, b))


def ramp(th, t):
    """purple (t=0) -> blue (t=.5) -> green (t=1)"""
    t = max(0.0, min(1.0, t))
    return mix(th["purple"], th["blue"], t * 2) if t < 0.5 else mix(th["blue"], th["green"], (t - 0.5) * 2)


# --------------------------------------------------------------------------------------------------------------- banner
def load_spectrum():
    with open(os.path.join(HERE, "spectrum_n80.csv"), encoding="utf-8") as f:
        rows = [ln for ln in f if ln.strip() and not ln.startswith("#")]
    rd = csv.DictReader(rows)
    return [(float(r["re"]), float(r["im"])) for r in rd]


def banner(name):
    th = THEMES[name]
    W, H = 1280, 380
    cx, cy, R = 985, 190, 142
    pts = load_spectrum()
    o = []
    a = o.append
    a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d">')
    a('<title id="t">batched-dgeev-cuda</title>')
    a('<desc id="d">Banner: the eigenvalues of a random 80 by 80 nonsymmetric matrix, computed by this library, plotted in the complex plane. '
      'They fill the unit disk in complex-conjugate pairs.</desc>')
    a("<defs>")
    a(f'<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{th["bg0"]}"/><stop offset="1" stop-color="{th["bg1"]}"/></linearGradient>')
    a(f'<radialGradient id="gA" cx="{cx}" cy="{cy}" r="520" gradientUnits="userSpaceOnUse"><stop offset="0" stop-color="{th["glow_a"]}" stop-opacity="{th["glow_op"]}"/><stop offset="1" stop-color="{th["glow_a"]}" stop-opacity="0"/></radialGradient>')
    a(f'<radialGradient id="gB" cx="260" cy="400" r="520" gradientUnits="userSpaceOnUse"><stop offset="0" stop-color="{th["glow_b"]}" stop-opacity="{th["glow_op"] * 0.8}"/><stop offset="1" stop-color="{th["glow_b"]}" stop-opacity="0"/></radialGradient>')
    a(f'<linearGradient id="word" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{th["purple"]}"/><stop offset="1" stop-color="{th["blue"]}"/></linearGradient>')
    a(f'<pattern id="dots" width="28" height="28" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1.1" fill="{th["grid"]}"/></pattern>')
    a('<linearGradient id="fade" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset="0.45" stop-color="#fff" stop-opacity="0.9"/><stop offset="1" stop-color="#fff" stop-opacity="1"/></linearGradient>')
    a(f'<mask id="dotmask"><rect width="{W}" height="{H}" fill="url(#fade)"/></mask>')
    a('<filter id="blur" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="5"/></filter>')
    a(f'<clipPath id="panel"><rect width="{W}" height="{H}" rx="20"/></clipPath>')
    a("</defs>")
    a('<g clip-path="url(#panel)">')
    a(f'<rect width="{W}" height="{H}" fill="url(#bg)"/>')
    a(f'<rect width="{W}" height="{H}" fill="url(#gA)"/><rect width="{W}" height="{H}" fill="url(#gB)"/>')
    a(f'<rect width="{W}" height="{H}" fill="url(#dots)" mask="url(#dotmask)"/>')
    # complex plane: rings, axes, ticks
    for k, dash in ((0.25, "2 6"), (0.5, "2 6"), (0.75, "2 6"), (1.0, "")):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        op = 0.9 if k == 1.0 else 0.8
        a(f'<circle cx="{cx}" cy="{cy}" r="{R * k:.1f}" fill="none" stroke="{th["axis"]}" stroke-width="{1.4 if k == 1.0 else 1}"{d} opacity="{op}"/>')
    a(f'<line x1="{cx - R - 28}" y1="{cy}" x2="{cx + R + 28}" y2="{cy}" stroke="{th["axis"]}" stroke-width="1.2"/>')
    a(f'<line x1="{cx}" y1="{cy - R - 22}" x2="{cx}" y2="{cy + R + 22}" stroke="{th["axis"]}" stroke-width="1.2"/>')
    a(f'<text x="{cx + R + 34}" y="{cy + 5}" font-family="{MONO}" font-size="14" fill="{th["faint"]}">Re</text>')
    a(f'<text x="{cx + 8}" y="{cy - R - 28}" font-family="{MONO}" font-size="14" fill="{th["faint"]}">Im</text>')
    # conjugate-pair links, then halos, then dots
    seen = set()
    for re, im in pts:
        if im > 1e-12 and (round(re, 9), round(im, 9)) not in seen:
            seen.add((round(re, 9), round(im, 9)))
            x, y = cx + re * R, cy - im * R
            a(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x:.1f}" y2="{2 * cy - y:.1f}" stroke="{th["axis"]}" stroke-width="1" opacity="0.55"/>')
    a(f'<g filter="url(#blur)" opacity="{th["dot_halo"]}">')
    for re, im in pts:
        a(f'<circle cx="{cx + re * R:.1f}" cy="{cy - im * R:.1f}" r="9" fill="{ramp(th, (re + 1.05) / 2.1)}"/>')
    a("</g>")
    for re, im in pts:
        a(f'<circle cx="{cx + re * R:.1f}" cy="{cy - im * R:.1f}" r="4.6" fill="{ramp(th, (re + 1.05) / 2.1)}"/>')
    a(f'<text x="{cx - R - 28}" y="{H - 28}" font-family="{MONO}" font-size="13.5" fill="{th["faint"]}">spectrum of one 80 × 80 matrix, computed by this library</text>')
    a("</g>")
    a(f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="19.5" fill="none" stroke="{th["panel_stroke"]}"/>')
    # text
    a(f'<text x="72" y="118" font-family="{MONO}" font-size="16" letter-spacing="3.2" fill="{th["muted"]}">BATCHED · BIT-REPRODUCIBLE · CUDA</text>')
    a(f'<text x="70" y="200" font-family="{SANS}" font-size="66" font-weight="700" letter-spacing="-1.6" fill="{th["ink"]}">batched-<tspan fill="url(#word)">dgeev</tspan>-cuda</text>')
    a(f'<text x="72" y="256" font-family="{SANS}" font-size="27" fill="{th["muted"]}">Eigenvalues of thousands of small, dense,</text>')
    a(f'<text x="72" y="292" font-family="{SANS}" font-size="27" fill="{th["muted"]}">nonsymmetric matrices at once. LAPACK numerics.</text>')
    a("</svg>")
    return "\n".join(o) + "\n"


# --------------------------------------------------------------------------------------------------------------- bar chart
# Time per matrix in microseconds, order 80, 14,400 DPR1 matrices (diagonal-plus-rank-one, real block form), median of 5 runs.
# Platform: Google Cloud a2-highgpu-1g, A100-SXM4-40GB host with 12 vCPUs of an Intel Xeon at 2.2 GHz.
#   CPU rows:           results/a100_full/raw/n80_dpr1_*_cpu.txt   (generated table: gpu_n80)
#   A100 kernel / e2e:  results/a100_sweep2/raw/n80_dpr1_bitbuild_gpu.txt ("GPU auto, kernel only", "...end-to-end, pinned host memory")
#   cuSOLVER Xgeev:     results/a100_full/raw/n80_dpr1_*_gpu.txt (a loop of single-matrix calls)
#   Intel MKL dgeev:    results/a100_profile/raw/cpu_sweep_mkl.txt, N=80, 12 threads (sequential MKL, one matrix per thread)
# kind: base = other library, ours = this work on the CPU, gpu = this work on the A100
BENCH = [
    ("CPU, 1 thread", [
        ("OpenBLAS dgeev", 4113, "base"),
        ("reference LAPACK dgeev", 3484, "base"),
        ("Eigen 3.4 EigenSolver", 2566, "base"),
        ("this work", 1988, "ours"),
    ]),
    ("CPU, 12 threads", [
        ("OpenBLAS dgeev", 622.4, "base"),
        ("reference LAPACK dgeev", 521.5, "base"),
        ("Eigen 3.4 EigenSolver", 375.0, "base"),
        ("this work", 276.4, "ours"),
        ("Intel MKL dgeev †", 168.4, "base"),
    ]),
    ("GPU, one NVIDIA A100", [
        ("cuSOLVER Xgeev, one call per matrix", 13030, "base"),
        ("this work, end to end (pinned memory)", 30.2, "gpu2"),
        ("this work, kernel only", 25.4, "gpu"),
    ]),
]


def fmt(v):
    return f"{v:,.0f}" if v >= 1000 else (f"{v:.0f}" if v >= 100 else f"{v:.1f}")


def bench_chart(name):
    th = THEMES[name]
    W = 1000
    x0, ppd, lo, hi = 316, 182, 1.0, 4.18  # label column, px per decade, log10 range
    X = lambda v: x0 + (math.log10(v) - lo) * ppd
    top, pitch, bar_h, grp_h = 132, 32, 20, 34
    n_rows = sum(len(g[1]) for g in BENCH)
    H = top + n_rows * pitch + len(BENCH) * grp_h + 70
    o = []
    a = o.append
    a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d">')
    a('<title id="t">Time per matrix at order 80</title>')
    a('<desc id="d">Horizontal bar chart on a log scale, lower is better. One CPU thread: this work 1,988 microseconds, '
      'against 2,566 to 4,113 for Eigen, reference LAPACK and OpenBLAS. Twelve CPU threads: this work 276, Intel MKL 168. '
      'One A100: this work 25.4 microseconds for the kernel and 30.2 end to end; cuSOLVER Xgeev in a loop 13,030.</desc>')
    a("<defs>")
    a(f'<linearGradient id="gpu" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{th["purple"]}"/><stop offset="1" stop-color="{th["blue"]}"/></linearGradient>')
    a("</defs>")
    a(f'<rect width="{W}" height="{H}" rx="14" fill="{th["bg0"]}"/>')
    a(f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="13.5" fill="none" stroke="{th["panel_stroke"]}"/>')
    a(f'<text x="32" y="48" font-family="{SANS}" font-size="24" font-weight="650" fill="{th["ink"]}">Time per matrix at order 80</text>')
    a(f'<text x="32" y="74" font-family="{SANS}" font-size="15" fill="{th["muted"]}">Microseconds per matrix, log scale, lower is better. 14,400 DPR1 matrices, median of 5 runs.</text>')
    a(f'<text x="32" y="95" font-family="{SANS}" font-size="15" fill="{th["muted"]}">Google Cloud a2-highgpu-1g: NVIDIA A100-SXM4-40GB, 12 vCPUs of an Intel Xeon at 2.2 GHz.</text>')
    # gridlines
    y_top, y_bot = top - 8, H - 62
    for dec, label in ((1, "10"), (2, "100"), (3, "1,000"), (4, "10,000")):
        x = x0 + (dec - lo) * ppd
        a(f'<line x1="{x:.1f}" y1="{y_top}" x2="{x:.1f}" y2="{y_bot}" stroke="{th["grid"]}" stroke-width="1"/>')
        a(f'<text x="{x:.1f}" y="{y_bot + 22}" text-anchor="middle" font-family="{SANS}" font-size="14" fill="{th["muted"]}">{label}</text>')
    a(f'<text x="{x0 + (hi - lo) * ppd:.0f}" y="{y_bot + 44}" text-anchor="end" font-family="{SANS}" font-size="13" fill="{th["faint"]}">µs per matrix</text>')
    y = top
    for gname, rows in BENCH:
        a(f'<text x="32" y="{y + 20}" font-family="{MONO}" font-size="13" letter-spacing="1.4" fill="{th["faint"]}">{esc(gname.upper())}</text>')
        a(f'<line x1="32" y1="{y + 8}" x2="{x0 - 14}" y2="{y + 8}" stroke="{th["grid"]}" stroke-width="0"/>')
        y += grp_h
        for label, v, kind in rows:
            fill = {"base": th["neutral"], "ours": th["blue"], "gpu": "url(#gpu)", "gpu2": th["purple"]}[kind]
            op = (0.55 if name == "light" else 0.7) if kind == "gpu2" else 1
            weight = 650 if kind in ("ours", "gpu", "gpu2") else 400
            colr = th["ink"] if kind != "base" else th["muted"]
            by = y + (pitch - bar_h) / 2
            a(f'<text x="{x0 - 14}" y="{y + pitch / 2 + 5:.1f}" text-anchor="end" font-family="{SANS}" font-size="15" font-weight="{weight}" fill="{colr}">{esc(label)}</text>')
            w = X(v) - x0
            a(f'<rect x="{x0}" y="{by:.1f}" width="{w:.1f}" height="{bar_h}" rx="3" fill="{fill}" opacity="{op}"/>')
            a(f'<text x="{x0 + w + 8:.1f}" y="{y + pitch / 2 + 5:.1f}" font-family="{SANS}" font-size="14.5" font-weight="{weight}" fill="{th["ink"] if kind != "base" else th["muted"]}">{fmt(v)}</text>')
            if kind == "gpu":
                ax = 500  # right of the two short A100 bars, clear of their value labels
                # row above (end to end, pinned) and this row (kernel only)
                a(f'<text x="{ax}" y="{y - pitch / 2 + 5:.1f}" font-family="{SANS}" font-size="14.5" fill="{th["muted"]}">'
                  f'<tspan font-weight="650" fill="{th["ink"]}">37.3</tspan> with pageable host memory</text>')
                a(f'<text x="{ax}" y="{y + pitch / 2 + 5:.1f}" font-family="{SANS}" font-size="14.5" fill="{th["muted"]}">'
                  f'<tspan font-weight="650" fill="{th["ink"]}">6.6×</tspan> faster than Intel MKL, <tspan font-weight="650" fill="{th["ink"]}">10.9×</tspan> than this work (12 threads)</text>')
            y += pitch
    a(f'<text x="32" y="{H - 16}" font-family="{SANS}" font-size="13" fill="{th["faint"]}">† Intel MKL 2026.0.1, sequential, one matrix per thread, from the order sweep on the same machine (DPR1, n = 80).</text>')
    a("</svg>")
    return "\n".join(o) + "\n"


def tick_label(th, x, y, e):
    """10^e (or 1) as an SVG text with a superscript."""
    body = "1" if e == 0 else f'10<tspan dy="-6" font-size="10">{e}</tspan>'
    return f'<text x="{x:.1f}" y="{y}" text-anchor="middle" font-family="{SANS}" font-size="13.5" fill="{th["muted"]}">{body}</text>'


# --------------------------------------------------------------------------------------------------------------- EA chart
def ea_chart(name):
    """EA with certificate (and dense fallback for the matrices it cannot certify) against the dense kernel, n = 80, A100.
    Same data and filter as the EA figure of scripts/figures/make_figures.py (real_frac = 0), with a y-range that shows it."""
    th = THEMES[name]
    path = os.path.join(HERE, "..", "..", "results", "a100_fma_cost", "raw", "ea_bit.csv")
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    dense = statistics.median(float(r["us_dense"]) for r in rows if int(r["n"]) == 80)
    series = []
    for band, label, col in (("lin", "linear band", th["blue"]),
                             ("log4", "log, 4 decades", th["orange"]),
                             ("wide7", "log, 7 decades", th["green"])):
        rs = sorted((r for r in rows if r["band"] == band and float(r["real_frac"]) == 0 and int(r["n"]) == 80), key=lambda r: float(r["s"]))
        series.append((label, col, [(float(r["s"]), float(r["us_combined"]), 100.0 * int(r["flagged"]) / int(r["batch"])) for r in rs]))
    W, H = 1000, 400
    yt, yb = 150, 330
    panels = {"L": (84, 470), "R": (588, 950)}
    o = []
    a = o.append
    a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d">')
    a('<title id="t">Ehrlich-Aberth solver against the dense kernel, order 80</title>')
    lo_ea = min(v for _, _, ss in series for _, v, _ in ss)
    hi_ea = max(v for _, _, ss in series for _, v, _ in ss)
    maxfb = max(fb for _, _, ss in series for _, _, fb in ss)
    a(f'<desc id="d">Left: time per matrix against residue scale s from 1e-6 to 1. The Ehrlich-Aberth path takes {lo_ea:.2f} to {hi_ea:.1f} microseconds, '
      f'the dense GPU kernel about {dense:.0f}. Right: share of matrices sent to the dense fallback, 0 up to s = 1e-3 and at most {maxfb:.1f} percent at s = 1.</desc>')
    a(f'<rect width="{W}" height="{H}" rx="14" fill="{th["bg0"]}"/>')
    a(f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="13.5" fill="none" stroke="{th["panel_stroke"]}"/>')
    a(f'<text x="32" y="48" font-family="{SANS}" font-size="24" font-weight="650" fill="{th["ink"]}">Ehrlich–Aberth against the dense kernel</text>')
    a(f'<text x="32" y="74" font-family="{SANS}" font-size="15" fill="{th["muted"]}">Order 80, 14,400 matrices per point, A100. The EA time includes the dense fallback for every matrix it cannot certify.</text>')
    # legend
    lx = 32
    for label, col, _ in series:
        a(f'<line x1="{lx}" y1="104" x2="{lx + 22}" y2="104" stroke="{col}" stroke-width="3" stroke-linecap="round"/><circle cx="{lx + 11}" cy="104" r="3.6" fill="{col}"/>')
        a(f'<text x="{lx + 30}" y="109" font-family="{SANS}" font-size="14" fill="{th["muted"]}">{esc(label)}</text>')
        lx += 30 + 7.6 * len(label) + 34
    xs = lambda s_, x_l, x_r: x_l + (math.log10(s_) + 6) / 6 * (x_r - x_l)
    # left panel: time, log y from 0.2 to 40
    xl, xr = panels["L"]
    ylo, yhi = math.log10(0.2), math.log10(40)
    Y = lambda v: yb - (math.log10(v) - ylo) / (yhi - ylo) * (yb - yt)
    for v, lab in ((0.3, "0.3"), (1, "1"), (3, "3"), (10, "10"), (30, "30")):
        a(f'<line x1="{xl}" y1="{Y(v):.1f}" x2="{xr}" y2="{Y(v):.1f}" stroke="{th["grid"]}"/>')
        a(f'<text x="{xl - 10}" y="{Y(v) + 5:.1f}" text-anchor="end" font-family="{SANS}" font-size="13.5" fill="{th["muted"]}">{lab}</text>')
    for e in range(-6, 1):
        x = xs(10.0 ** e, xl, xr)
        a(f'<line x1="{x:.1f}" y1="{yt}" x2="{x:.1f}" y2="{yb}" stroke="{th["grid"]}" stroke-width="0.8"/>')
        a(tick_label(th, x, yb + 22, e))
    a(f'<text x="{(xl + xr) / 2}" y="{yb + 48}" text-anchor="middle" font-family="{SANS}" font-size="14" fill="{th["muted"]}">residue scale s</text>')
    a(f'<text x="{xl - 52}" y="{yt - 14}" font-family="{SANS}" font-size="14" fill="{th["muted"]}">µs per matrix (log)</text>')
    a(f'<line x1="{xl}" y1="{Y(dense):.1f}" x2="{xr}" y2="{Y(dense):.1f}" stroke="{th["purple"]}" stroke-width="2.4"/>')
    a(f'<text x="{xl + 8}" y="{Y(dense) - 8:.1f}" font-family="{SANS}" font-size="14" font-weight="600" fill="{th["purple"]}">dense GPU kernel, median {dense:.0f} µs</text>')
    for label, col, ss in series:
        pts = " ".join(f"{xs(s_, xl, xr):.1f},{Y(v):.1f}" for s_, v, _ in ss)
        a(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.6" stroke-linejoin="round"/>')
        for s_, v, _ in ss:
            a(f'<circle cx="{xs(s_, xl, xr):.1f}" cy="{Y(v):.1f}" r="3.8" fill="{col}"/>')
    a(f'<text x="{xl + 8}" y="{Y(5.2):.1f}" font-family="{SANS}" font-size="14" fill="{th["muted"]}">8.7 to 49 times faster over the 30 configurations of the grid</text>')
    # right panel: fallback share
    xl, xr = panels["R"]
    top = math.ceil(maxfb)
    Yr = lambda v: yb - v / top * (yb - yt)
    for v in range(0, top + 1):
        a(f'<line x1="{xl}" y1="{Yr(v):.1f}" x2="{xr}" y2="{Yr(v):.1f}" stroke="{th["grid"]}"/>')
        a(f'<text x="{xl - 10}" y="{Yr(v) + 5:.1f}" text-anchor="end" font-family="{SANS}" font-size="13.5" fill="{th["muted"]}">{v}</text>')
    for e in range(-6, 1):
        x = xs(10.0 ** e, xl, xr)
        a(f'<line x1="{x:.1f}" y1="{yt}" x2="{x:.1f}" y2="{yb}" stroke="{th["grid"]}" stroke-width="0.8"/>')
        a(tick_label(th, x, yb + 22, e))
    a(f'<text x="{(xl + xr) / 2}" y="{yb + 48}" text-anchor="middle" font-family="{SANS}" font-size="14" fill="{th["muted"]}">residue scale s</text>')
    a(f'<text x="{xl - 52}" y="{yt - 14}" font-family="{SANS}" font-size="14" fill="{th["muted"]}">matrices sent to the dense kernel (%)</text>')
    for label, col, ss in series:
        pts = " ".join(f"{xs(s_, xl, xr):.1f},{Yr(fb):.1f}" for s_, _, fb in ss)
        a(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.6" stroke-linejoin="round"/>')
        for s_, _, fb in ss:
            a(f'<circle cx="{xs(s_, xl, xr):.1f}" cy="{Yr(fb):.1f}" r="3.8" fill="{col}"/>')
    a("</svg>")
    return "\n".join(o) + "\n"


# --------------------------------------------------------------------------------------------------------------- shared helpers
REPO = os.path.join(HERE, "..", "..")


def marker(kind, x, y, r, color, bg, hollow=False):
    """SVG marker: circle, square, tri_up, tri_down, diamond."""
    fill = bg if hollow else color
    st = f'fill="{fill}" stroke="{color}" stroke-width="{1.8 if hollow else 1}"'
    if kind == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" {st}/>'
    if kind == "square":
        return f'<rect x="{x - r:.1f}" y="{y - r:.1f}" width="{2 * r}" height="{2 * r}" {st}/>'
    if kind == "tri_up":
        pts = [(x, y - r * 1.25), (x - r * 1.15, y + r * 0.85), (x + r * 1.15, y + r * 0.85)]
    elif kind == "tri_down":
        pts = [(x, y + r * 1.25), (x - r * 1.15, y - r * 0.85), (x + r * 1.15, y - r * 0.85)]
    else:  # diamond
        pts = [(x, y - r * 1.35), (x + r * 1.2, y), (x, y + r * 1.35), (x - r * 1.2, y)]
    return f'<polygon points="{" ".join(f"{px:.1f},{py:.1f}" for px, py in pts)}" {st}/>'


def read_gpu_sweep(path):
    """{n: [us per matrix for batch 1, 100, 1000, 14400]} from a gpu_sweep_auto.txt (ms in the file)."""
    out, n = {}, None
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"N=(\d+)", line)
            if m:
                n = int(m.group(1))
            m = re.match(r"\s+auto\s+(.*)", line)
            if m and n:
                out[n] = [float(v) * 1000 if v != "skipped" else None for v in m.group(1).split()]
    return out


# --------------------------------------------------------------------------------------------------------------- order sweep
def sweep_chart(name):
    """Time per matrix / n^3 against the order, one CPU thread and 12 threads with the GPU kernels (the cpu_gpu_sweep figure)."""
    th = THEMES[name]
    with open(os.path.join(REPO, "results", "a100_full", "raw", "cpu_sweep.csv"), encoding="utf-8") as f:
        cpu = {(int(r["n"]), r["impl"], int(r["threads"])): float(r["us_per_matrix"]) for r in csv.DictReader(f)}
    ns = sorted({k[0] for k in cpu})
    allthr = max(k[2] for k in cpu)
    gpu_a = read_gpu_sweep(os.path.join(REPO, "results", "a100_sweep2", "raw", "gpu_sweep_auto.txt"))
    gpu_r = read_gpu_sweep(os.path.join(REPO, "results", "raw", "gpu_sweep_auto.txt"))
    # grey of the "reference" series: darker than the neutral bars so it stays visible
    ref_col = "#52514e" if name == "light" else "#a3acb8"
    series = [("ref", "reference LAPACK", ref_col, "square"), ("openblas", "OpenBLAS", th["orange"], "tri_up"),
              ("eigen", "Eigen", th["green"], "diamond"), ("ours", "this work (CPU)", th["blue"], "circle")]
    gpu_pts = lambda sw: [(n, sw[n][3 if sw[n][3] else 2] * 1000 / n ** 3) for n in ns if n in sw and sw[n][2] is not None]
    W, H = 1000, 470
    yt, yb = 150, 350
    panels = [("one thread (Xeon 2.2 GHz)", 1, 86, 470, 15, 5), (f"{allthr} threads, with the GPU kernel (one device)", allthr, 588, 962, 3, 1)]
    o = []
    a = o.append
    a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d">')
    a('<title id="t">Time per matrix across matrix orders</title>')
    a('<desc id="d">Two line charts of time per matrix divided by n cubed for orders 16 to 400. Left, one CPU thread: this work is lowest at most orders, '
      'then OpenBLAS at order 400. Right, twelve CPU threads, with the GPU kernel on the A100 and on the RTX 4070 SUPER far below every CPU curve.</desc>')
    a(f'<rect width="{W}" height="{H}" rx="14" fill="{th["bg0"]}"/>')
    a(f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="13.5" fill="none" stroke="{th["panel_stroke"]}"/>')
    a(f'<text x="32" y="48" font-family="{SANS}" font-size="24" font-weight="650" fill="{th["ink"]}">Time per matrix across matrix orders</text>')
    a(f'<text x="32" y="74" font-family="{SANS}" font-size="15" fill="{th["muted"]}">Time per matrix divided by n³, in nanoseconds; lower is better. DPR1 matrices, cloud platform; GPU rows are 14,400-matrix batches.</text>')
    lo, hi = math.log2(ns[0]), math.log2(ns[-1])
    for title, thr, xl, xr, ymax, ystep in panels:
        X = lambda n_: xl + (math.log2(n_) - lo) / (hi - lo) * (xr - xl)
        Y = lambda v: yb - v / ymax * (yb - yt)
        a(f'<text x="{(xl + xr) / 2:.0f}" y="{yt - 22}" text-anchor="middle" font-family="{SANS}" font-size="15" font-weight="600" fill="{th["ink"]}">{esc(title)}</text>')
        v = 0
        while v <= ymax + 1e-9:
            a(f'<line x1="{xl}" y1="{Y(v):.1f}" x2="{xr}" y2="{Y(v):.1f}" stroke="{th["grid"]}"/>')
            a(f'<text x="{xl - 10}" y="{Y(v) + 5:.1f}" text-anchor="end" font-family="{SANS}" font-size="13.5" fill="{th["muted"]}">{v:g}</text>')
            v += ystep
        for n_ in ns:
            a(f'<text x="{X(n_):.1f}" y="{yb + 22}" text-anchor="middle" font-family="{SANS}" font-size="13" fill="{th["muted"]}">{n_}</text>')
        a(f'<text x="{(xl + xr) / 2:.0f}" y="{yb + 46}" text-anchor="middle" font-family="{SANS}" font-size="14" fill="{th["muted"]}">matrix order n</text>')
        for key, label, col, mk in series:
            pts = [(n_, cpu[(n_, key, thr)] * 1000 / n_ ** 3) for n_ in ns]
            a(f'<polyline points="{" ".join(f"{X(n_):.1f},{Y(v_):.1f}" for n_, v_ in pts)}" fill="none" stroke="{col}" stroke-width="2.2" stroke-linejoin="round"/>')
            for n_, v_ in pts:
                a(marker(mk, X(n_), Y(v_), 4.2, col, th["bg0"]))
        if thr == allthr:
            for sw, hollow, dash in ((gpu_a, False, ""), (gpu_r, True, ' stroke-dasharray="6 4"')):
                pts = gpu_pts(sw)
                a(f'<polyline points="{" ".join(f"{X(n_):.1f},{Y(v_):.1f}" for n_, v_ in pts)}" fill="none" stroke="{th["purple"]}" stroke-width="2.2"{dash}/>')
                for n_, v_ in pts:
                    a(marker("tri_down", X(n_), Y(v_), 4.2, th["purple"], th["bg0"], hollow))
    a(f'<text x="32" y="{yt - 22}" font-family="{SANS}" font-size="14" fill="{th["muted"]}">ns</text>')
    # legend, two rows of three
    leg = [(label, col, mk, False) for _, label, col, mk in series[:3]] + [(series[3][1], series[3][2], series[3][3], False),
          ("GPU kernel, A100", th["purple"], "tri_down", False), ("GPU kernel, RTX 4070 SUPER", th["purple"], "tri_down", True)]
    xs_ = [150, 390, 600]
    for i, (label, col, mk, hollow) in enumerate(leg):
        lx, ly = xs_[i % 3], 412 + 26 * (i // 3)
        dash = ' stroke-dasharray="6 4"' if hollow else ""
        a(f'<line x1="{lx}" y1="{ly}" x2="{lx + 28}" y2="{ly}" stroke="{col}" stroke-width="2.2"{dash}/>')
        a(marker(mk, lx + 14, ly, 4.2, col, th["bg0"], hollow))
        a(f'<text x="{lx + 38}" y="{ly + 5}" font-family="{SANS}" font-size="14" fill="{th["muted"]}">{esc(label)}</text>')
    a("</svg>")
    return "\n".join(o) + "\n"


# --------------------------------------------------------------------------------------------------------------- EA error scatter
def truth_chart(name):
    """Max relative error of EA against the dense kernel, both against 50-digit references (the ea_truth figure)."""
    th = THEMES[name]
    with open(os.path.join(REPO, "results", "a100_full", "ea_truth.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["ea_status"]) == 0]
    W, H = 640, 520
    xl, xr, yt, yb = 96, 600, 96, 430
    lo, hi = -17, -5
    X = lambda v: xl + (math.log10(v) - lo) / (hi - lo) * (xr - xl)
    Y = lambda v: yb - (math.log10(v) - lo) / (hi - lo) * (yb - yt)
    o = []
    a = o.append
    a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d">')
    a('<title id="t">Ehrlich-Aberth error against dense-kernel error</title>')
    a(f'<desc id="d">Log-log scatter of {len(rows)} certified matrices of the order-80 grid: maximum relative error of the Ehrlich-Aberth solver '
      f'against that of the dense kernel, both against 50-digit references. Every point lies far below the diagonal, so Ehrlich-Aberth is more accurate.</desc>')
    a(f'<rect width="{W}" height="{H}" rx="14" fill="{th["bg0"]}"/>')
    a(f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="13.5" fill="none" stroke="{th["panel_stroke"]}"/>')
    a(f'<text x="32" y="44" font-family="{SANS}" font-size="22" font-weight="650" fill="{th["ink"]}">Error against 50-digit references</text>')
    a(f'<text x="32" y="68" font-family="{SANS}" font-size="14.5" fill="{th["muted"]}">Maximum relative error per matrix, {len(rows)} certified matrices of the order-80 grid.</text>')
    for e in range(lo, hi + 1, 2):
        a(f'<line x1="{xl}" y1="{Y(10.0 ** e):.1f}" x2="{xr}" y2="{Y(10.0 ** e):.1f}" stroke="{th["grid"]}"/>')
        a(f'<line x1="{X(10.0 ** e):.1f}" y1="{yt}" x2="{X(10.0 ** e):.1f}" y2="{yb}" stroke="{th["grid"]}"/>')
        a(tick_label(th, X(10.0 ** e), yb + 22, e))
        a(f'<text x="{xl - 10}" y="{Y(10.0 ** e) + 5:.1f}" text-anchor="end" font-family="{SANS}" font-size="13.5" fill="{th["muted"]}">10<tspan dy="-6" font-size="10">{e}</tspan></text>')
    a(f'<line x1="{X(1e-17):.1f}" y1="{Y(1e-17):.1f}" x2="{X(1e-5):.1f}" y2="{Y(1e-5):.1f}" stroke="{th["faint"]}" stroke-width="1.4"/>')
    for r in rows:
        a(f'<circle cx="{X(float(r["dgeev_err"])):.1f}" cy="{Y(float(r["ea_err"])):.1f}" r="3.6" fill="{th["blue"]}" fill-opacity="0.85" stroke="{th["bg0"]}" stroke-width="0.8"/>')
    a(f'<text x="{xl + 10}" y="{yt + 22}" font-family="{SANS}" font-size="14" fill="{th["muted"]}">EA less accurate</text>')
    a(f'<text x="{xr - 10}" y="{yb - 150}" text-anchor="end" font-family="{SANS}" font-size="14" fill="{th["muted"]}">EA more accurate</text>')
    a(f'<text x="{(xl + xr) / 2:.0f}" y="{yb + 52}" text-anchor="middle" font-family="{SANS}" font-size="14.5" fill="{th["muted"]}">dense kernel: max relative error</text>')
    a(f'<text transform="translate(34 {(yt + yb) / 2:.0f}) rotate(-90)" text-anchor="middle" font-family="{SANS}" font-size="14.5" fill="{th["muted"]}">Ehrlich–Aberth: max relative error</text>')
    a("</svg>")
    return "\n".join(o) + "\n"


def main():
    from xml.dom import minidom
    for name in THEMES:
        for stem, fn in (("banner", banner), ("bench-n80", bench_chart), ("ea", ea_chart), ("sweep", sweep_chart), ("truth", truth_chart)):
            path = os.path.join(HERE, f"{stem}-{name}.svg")
            svg = fn(name)
            minidom.parseString(svg)  # fails loudly if the SVG is not well-formed XML
            with open(path, "w", encoding="utf-8") as f:
                f.write(svg)
            print("wrote", os.path.relpath(path), os.path.getsize(path), "bytes")


if __name__ == "__main__":
    main()
