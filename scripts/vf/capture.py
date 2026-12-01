"""Run per-element relaxed VF on public data and dump the relocation eigenproblems (p, c~, d~).

    python scripts/vf/fetch_data.py                       # once: IEEE P370 and fdne.txt
    python scripts/vf/capture.py --datasets ieee370,vfit3,skrf,synth --n 50 --iters 5 --out data/vf/dump

For every dataset and every VF iteration k = 1..iters one file  vf_<dataset>_N<n>_it<k>.bin  holds one record
per element (all elements are fitted independently, each with its own pole set, "all splitting"). The
matrix of iteration k is the relocation matrix of the poles that iteration STARTS with:
H = A - b c~^T / d~ (Gustavsen 2006, Eq. (10)), c~ and d~ coming from that iteration's least-squares solve.
Iteration 1 therefore uses the standard starting poles (alpha = -beta/100, beta linear over the data band).

Binary format ("VFM1", little endian, read by tests/common/vf_matrices.hpp)
  header  16 bytes : char magic[4] = "VFM1"; int32 version = 1; int32 count; int32 N
  record  24 + 32*N bytes, `count` of them:
      int32 npair, nreal   (2*npair + nreal == N; complex pairs first, then real poles)
      int32 elem           (row of elements.csv)
      int32 flags          (bit 0: |d~| < 1e-8 safeguard fired for this solve; bit 1: VF would flip an
                            unstable zero of this matrix)
      float64 d            (d~ as used in H; if the safeguard fired this is +-1e-8)
      N x { float64 p_re, p_im, r_re, r_im }  the first npair+nreal slots are used, the rest are zero.
          p: pole with Im p > 0 for a pair (its conjugate is implicit), real pole otherwise;
          r = c1 + j c2 for a pair (the residue of p), real for a real pole.
  sigma(z) = d + sum_k [ r_k/(z-p_k) + conj(r_k)/(z-conj p_k) ] (conjugate term only for pairs); its zeros are
  the eigenvalues of H, where H has the block layout of tests/common/generators.hpp (dpr1_matrix).

Also written: vf_<dataset>_N<n>.npz (arrays p, r, d, npair, nreal, flags per iteration), elements.csv, and
stats.json (matrices per iteration, safeguard counts, |d~| range). *.bin and *.npz are git-ignored.
"""
import argparse
import csv
import json
import os
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets  # noqa: E402
from vf_core import ElementFit  # noqa: E402


def fit_element(args):
    el, n, iters = args
    try:
        vf = ElementFit(el["omega"], el["f"], n=n)
        recs = []
        for _ in range(iters):
            rec = vf.step()
            rec.pop("H")
            recs.append(rec)
        return recs
    except Exception as e:  # singular or non-finite data: skip the element, record why
        return repr(e)


def write_bin(path, N, records):
    with open(path, "wb") as f:
        f.write(b"VFM1" + struct.pack("<iii", 1, len(records), N))
        for elem, rec in records:
            flags = int(rec["safeguard"]) | (int(rec["n_unstable"] > 0) << 1)
            f.write(struct.pack("<iiiid", rec["npair"], rec["nreal"], elem, flags, rec["d"]))
            slots = np.zeros((N, 4))
            m = len(rec["p"])
            slots[:m, 0], slots[:m, 1] = rec["p"].real, rec["p"].imag
            slots[:m, 2], slots[:m, 3] = rec["r"].real, rec["r"].imag
            f.write(slots.astype("<f8").tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="ieee370,vfit3,skrf,synth")
    ap.add_argument("--raw", default=os.path.join("data", "vf", "raw"))
    ap.add_argument("--out", default=os.path.join("data", "vf", "dump"))
    ap.add_argument("--n", type=int, default=50, help="number of poles (even)")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--max-samples", type=int, default=3000, help="decimate Touchstone data to at most this many samples")
    ap.add_argument("--synth-ports", type=int, default=40)
    ap.add_argument("--synth-seed", type=int, default=12345)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    stats, el_rows = {}, []
    for ds in a.datasets.split(","):
        if ds == "ieee370":
            els = datasets.load_ieee370(a.raw, a.max_samples)
        elif ds == "vfit3":
            els = datasets.load_vfit3(a.raw) if os.path.exists(os.path.join(a.raw, "vfit3", "fdne.txt")) else []
        elif ds == "skrf":
            els = datasets.load_skrf(a.max_samples)
        elif ds == "synth":
            els = datasets.synth_multiport(a.synth_ports, a.synth_seed)
        else:
            raise SystemExit(f"unknown dataset {ds}")
        if not els:
            print(f"{ds}: no data (run fetch_data.py?), skipped")
            continue
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(fit_element, [(e, a.n, a.iters) for e in els], chunksize=2))
        kept = [(k, e, r) for k, (e, r) in enumerate(zip(els, res)) if not isinstance(r, str)]
        failed = [(els[k]["source"], els[k]["i"], els[k]["j"], r) for k, r in enumerate(res) if isinstance(r, str)]
        for idx, (_, e, _) in enumerate(kept):
            el_rows.append([ds, idx, e["source"], e["i"], e["j"], len(e["omega"])])
        st = dict(elements=len(kept), failed=failed, iterations={})
        npz = {}
        for it in range(a.iters):
            recs = [(idx, r[it]) for idx, (_, _, r) in enumerate(kept)]
            write_bin(os.path.join(a.out, f"vf_{ds}_N{a.n}_it{it + 1}.bin"), a.n, recs)
            d = np.array([r["d"] for _, r in recs])
            sg = int(sum(r["safeguard"] for _, r in recs))
            st["iterations"][it + 1] = dict(
                matrices=len(recs), safeguard_fired=sg, abs_d_min=float(np.abs(d).min()), abs_d_max=float(np.abs(d).max()),
                abs_d_below_1em4=int((np.abs(d) < 1e-4).sum()), with_unstable_zero=int(sum(r["n_unstable"] > 0 for _, r in recs)),
                unstable_zeros_total=int(sum(r["n_unstable"] for _, r in recs)),
                real_poles_total=int(sum(r["nreal"] for _, r in recs)))
            npz[f"p_it{it + 1}"] = np.array([np.pad(r["p"], (0, a.n - len(r["p"]))) for _, r in recs])
            npz[f"r_it{it + 1}"] = np.array([np.pad(r["r"], (0, a.n - len(r["r"]))) for _, r in recs])
            npz[f"d_it{it + 1}"] = d
            npz[f"npair_it{it + 1}"] = np.array([r["npair"] for _, r in recs])
            npz[f"nreal_it{it + 1}"] = np.array([r["nreal"] for _, r in recs])
        np.savez_compressed(os.path.join(a.out, f"vf_{ds}_N{a.n}.npz"), **npz)
        stats[ds] = st
        print(ds, json.dumps({k: v for k, v in st.items() if k != "iterations"}), flush=True)
    with open(os.path.join(a.out, "elements.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "elem", "source", "i", "j", "nsamples"])
        w.writerows(el_rows)
    with open(os.path.join(a.out, "stats.json"), "w") as f:
        json.dump(dict(n=a.n, iters=a.iters, max_samples=a.max_samples, datasets=stats), f, indent=1)


if __name__ == "__main__":
    main()
