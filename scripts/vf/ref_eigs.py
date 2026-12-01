"""50-digit reference zeros of the VF relocation eigenproblems, on a sample of the dumped matrices.

    python scripts/vf/ref_eigs.py --dump data/vf/dump --out data/vf/ref --per-set 8 --iters 1,2,3,5

For each (dataset, iteration) file a seeded sample of matrices (plus the one with the smallest |d~| and the one
with the largest effective residue scale) is selected. The relocation matrix H = A - b c~^T/d~ is formed densely
(this is the matrix the dense kernel sees) and its eigenvalues from numpy/LAPACK are used only as Newton
starting points for the secular function
        sigma(z) = d~ + sum_k r_k/(z - p_k)      (n explicit poles, conjugates listed, as dpr1_explicit does)
in 50-digit mpmath arithmetic (same method as scripts/ea_truth.py). The n refined zeros must be pairwise distinct
(relative separation > 1e-30); otherwise the matrix is flagged and the reference is not written. The data (p, r, d~)
are taken as exact; H in double carries its own rounding, which is the point of comparing "EA on (p, r, d)"
with "dense on H".

Output per (dataset, iteration): <out>/vf_<dataset>_N<n>_it<k>_ref.csv in the long format of ea_truth.py /
bench_ea --dump:  matrix,field,index,re,im  with fields
   p, r   (n explicit complex entries each: pair (p, r) followed by (conj p, conj r), then real poles)
   D      (index 0, re = d~)
   ref    (the n zeros, 40 significant digits, sorted by (re, im))
   meta   (index 0: re = original element number in the dump, im = flags)
plus <out>/ref_summary.csv. The CSV is self-contained (it does not need the .bin dump).
"""
import argparse
import csv
import os
import struct

import mpmath as mp
import numpy as np

mp.mp.dps = 50


def read_bin(path):
    raw = open(path, "rb").read()
    assert raw[:4] == b"VFM1"
    ver, count, N = struct.unpack_from("<iii", raw, 4)
    assert ver == 1
    rec = 24 + 32 * N
    out = []
    for k in range(count):
        off = 16 + k * rec
        npair, nreal, elem, flags, d = struct.unpack_from("<iiiid", raw, off)
        slots = np.frombuffer(raw, "<f8", 4 * N, off + 24).reshape(N, 4)
        m = npair + nreal
        out.append(dict(npair=npair, nreal=nreal, elem=elem, flags=flags, d=d,
                        p=slots[:m, 0] + 1j * slots[:m, 1], r=slots[:m, 2] + 1j * slots[:m, 3]))
    return N, out


def explicit(m):
    """Explicit-conjugate (p, r): pairs as (p, r), (conj p, conj r), then reals."""
    npair = m["npair"]
    p = np.concatenate([np.ravel(np.column_stack([m["p"][:npair], np.conj(m["p"][:npair])])), m["p"][npair:]])
    r = np.concatenate([np.ravel(np.column_stack([m["r"][:npair], np.conj(m["r"][:npair])])), m["r"][npair:]])
    return p, r


def dense_H(m):
    npair, nreal = m["npair"], m["nreal"]
    n = 2 * npair + nreal
    H = np.zeros((n, n))
    b, c = np.zeros(n), np.zeros(n)
    for k in range(npair):
        i, a = 2 * k, m["p"][k]
        H[i, i] = H[i + 1, i + 1] = a.real
        H[i, i + 1], H[i + 1, i] = a.imag, -a.imag
        b[i] = 2.0
        c[i], c[i + 1] = m["r"][k].real, m["r"][k].imag
    for k in range(nreal):
        j = 2 * npair + k
        H[j, j] = m["p"][npair + k].real
        b[j] = 1.0
        c[j] = m["r"][npair + k].real
    return H - np.outer(b, c) / m["d"]


def refine(z0, pm, rm, Dm):
    z = mp.mpc(z0.real, z0.imag)
    for _ in range(80):
        s, ds = Dm, mp.mpc(0)
        for pk, rk in zip(pm, rm):
            t = 1 / (z - pk)
            s += rk * t
            ds -= rk * t * t
        step = s / ds
        z -= step
        if abs(step) <= mp.mpf(10) ** (-45) * abs(z):
            break
    return z


def reference(m):
    p, r = explicit(m)
    pm = [mp.mpc(x.real, x.imag) for x in p]
    rm = [mp.mpc(x.real, x.imag) for x in r]
    Dm = mp.mpf(m["d"])
    z0 = np.linalg.eigvals(dense_H(m))
    zs = [refine(z, pm, rm, Dm) for z in z0]
    sep = min((abs(zs[i] - zs[j]) / abs(zs[i]) for i in range(len(zs)) for j in range(i)), default=mp.inf)
    return zs, sep > mp.mpf(10) ** -30


def fmt(x):
    return mp.nstr(x, 40)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=os.path.join("data", "vf", "dump"))
    ap.add_argument("--out", default=os.path.join("data", "vf", "ref"))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--per-set", type=int, default=8)
    ap.add_argument("--iters", default="1,2,3,5")
    ap.add_argument("--datasets", default="ieee370,vfit3,skrf,synth")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    summ = []
    for ds in a.datasets.split(","):
        for it in map(int, a.iters.split(",")):
            path = os.path.join(a.dump, f"vf_{ds}_N{a.n}_it{it}.bin")
            if not os.path.exists(path):
                continue
            N, mats = read_bin(path)
            scale = [np.max(np.abs(m["r"]) / (np.abs(m["p"]) * abs(m["d"]))) for m in mats]
            rng = np.random.default_rng(a.seed + 1000 * it + sum(map(ord, ds)))
            pick = set(rng.choice(len(mats), min(a.per_set - 2, len(mats)), replace=False).tolist())
            pick |= {int(np.argmin([abs(m["d"]) for m in mats])), int(np.argmax(scale))}
            with open(os.path.join(a.out, f"vf_{ds}_N{a.n}_it{it}_ref.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["matrix", "field", "index", "re", "im"])
                row = 0
                for k in sorted(pick):
                    m = mats[k]
                    zs, ok = reference(m)
                    summ.append([ds, it, k, m["elem"], 2 * m["npair"] + m["nreal"], m["npair"], m["nreal"], f"{m['d']:.6g}",
                                 f"{scale[k]:.4g}", int(ok)])
                    if not ok:
                        continue
                    p, r = explicit(m)
                    w.writerow([row, "D", 0, repr(float(m["d"])), 0])
                    for i, (pi, ri) in enumerate(zip(p, r)):
                        w.writerow([row, "p", i, repr(pi.real), repr(pi.imag)])
                        w.writerow([row, "r", i, repr(ri.real), repr(ri.imag)])
                    for i, z in enumerate(sorted(zs, key=lambda z: (float(z.real), float(z.imag)))):
                        w.writerow([row, "ref", i, fmt(z.real), fmt(z.imag)])
                    w.writerow([row, "meta", 0, m["elem"], m["flags"]])
                    row += 1
            print(ds, it, "done", flush=True)
    with open(os.path.join(a.out, "ref_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "iteration", "dump_index", "elem", "n", "npair", "nreal", "d", "max_eff_scale", "distinct"])
        w.writerows(summ)


if __name__ == "__main__":
    main()
