"""Residue-scale table from the dumps written by capture.py.

    python scripts/vf/residue_table.py --dump data/vf/dump --out results/vf

For every VF iteration: the effective scale |r_k| / (|p_k| |d~|) of the relocation matrix (the quantity the
synthetic DPR1 generator calls s: c_k ~ N(0,1)*|p_k|*s with d = 1) as median / 90th percentile / maximum over
all poles of all matrices, the range of Im p (rad/s) over the complex poles, |d~| min / max, and the
share of poles that are real. Groups: each dataset, and "public_real" = ieee370 + vfit3 + skrf (measured
data only; the seeded synthetic multiport is reported separately and never mixed in).
Writes residue_scale.csv, residue_scale.md and residue_scale.tex.
"""
import argparse
import csv
import os

import numpy as np

REAL = ["ieee370", "vfit3", "skrf"]


def load(dump, ds, n):
    z = np.load(os.path.join(dump, f"vf_{ds}_N{n}.npz"))
    its = sorted(int(k.split("_it")[1]) for k in z.files if k.startswith("d_it"))
    return {it: {k: z[f"{k}_it{it}"] for k in ("p", "r", "d", "npair", "nreal")} for it in its}


def pooled(parts):
    return {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}


def row(group, it, m, n):
    used = np.arange(n)[None, :] < (m["npair"] + m["nreal"])[:, None]
    p, r = m["p"][used], m["r"][used]
    d = np.repeat(m["d"], used.sum(axis=1))
    scale = np.abs(r) / (np.abs(p) * np.abs(d))
    im = p.imag[p.imag > 0]
    return dict(group=group, iteration=it, matrices=len(m["d"]), poles=len(p),
                scale_median=np.median(scale), scale_p90=np.percentile(scale, 90), scale_max=scale.max(),
                im_p_min=im.min() if len(im) else np.nan, im_p_max=im.max() if len(im) else np.nan,
                abs_d_min=np.abs(m["d"]).min(), abs_d_median=np.median(np.abs(m["d"])), abs_d_max=np.abs(m["d"]).max(),
                real_pole_share=float(m["nreal"].sum()) / (m["npair"] * 2 + m["nreal"]).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=os.path.join("data", "vf", "dump"))
    ap.add_argument("--out", default=os.path.join("results", "vf"))
    ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = {}
    for ds in REAL + ["synth"]:
        if os.path.exists(os.path.join(a.dump, f"vf_{ds}_N{a.n}.npz")):
            data[ds] = load(a.dump, ds, a.n)
    groups = dict(data)
    have = [d for d in REAL if d in data]
    if have:
        groups = {"public_real": {it: pooled([data[d][it] for d in have]) for it in data[have[0]]}, **data}
    rows = [row(g, it, m, a.n) for g, its in groups.items() for it, m in its.items()]
    keys = list(rows[0])
    with open(os.path.join(a.out, "residue_scale.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    md = ["| group | iter | matrices | median | p90 | max | Im p range (rad/s) | abs(d) min / max | real poles |", "|---|---|---|---|---|---|---|---|---|"]
    tex = []
    for r in rows:
        md.append(f"| {r['group']} | {r['iteration']} | {r['matrices']} | {r['scale_median']:.2g} | {r['scale_p90']:.2g} | {r['scale_max']:.2g} | "
                  f"{r['im_p_min']:.1e} - {r['im_p_max']:.1e} | {r['abs_d_min']:.1e} / {r['abs_d_max']:.1e} | {100 * r['real_pole_share']:.0f}% |")
        if r["group"] == "public_real":
            tex.append(f"{r['iteration']} & {r['scale_median']:.1e} & {r['scale_p90']:.1e} & {r['scale_max']:.1e} & "
                       f"{r['im_p_min']:.1e}--{r['im_p_max']:.1e} & {r['abs_d_min']:.1e}--{r['abs_d_max']:.1e} \\\\")
    open(os.path.join(a.out, "residue_scale.md"), "w").write("\n".join(md) + "\n")
    open(os.path.join(a.out, "residue_scale.tex"), "w").write("\n".join(tex) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
