"""Compare Ehrlich-Aberth and dgeev eigenvalues of DPR1 matrices against 50-digit references.

Reads the per-configuration dumps written by `bench_ea --dump DIR` (long CSV: matrix,field,index,re,im)
and, for each dumped matrix, refines every zero of sigma(z) = D + sum_k r_k/(z - p_k) by Newton's method
in mpmath, starting from the dgeev value (and checking that the n refined zeros are distinct). Writes one
CSV row per matrix: the largest relative error of the accepted EA zeros and of the dgeev zeros, and the
EA certificate bound with the ratio true error / bound.

    python scripts/ea_truth.py results/raw/ea_dump results/ea_truth.csv [--per-config 5]
"""
import csv
import glob
import os
import sys
from collections import defaultdict

import mpmath as mp

mp.mp.dps = 50


def load(path):
    mats = defaultdict(lambda: defaultdict(dict))
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            m, fld, i = int(row["matrix"]), row["field"], int(row["index"])
            mats[m][fld][i] = complex(float(row["re"]), float(row["im"]))
    out = {}
    for m, flds in mats.items():
        def vec(name):
            d = flds.get(name, {})
            return [d[i] for i in sorted(d)]
        out[m] = {k: vec(k) for k in flds}
    return out


def refine(z0, p, r, D):
    z = mp.mpc(z0.real, z0.imag)
    pm = [mp.mpc(x.real, x.imag) for x in p]
    rm = [mp.mpc(x.real, x.imag) for x in r]
    Dm = mp.mpf(D)
    for _ in range(60):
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


def match_err(approx, truth):
    """Largest relative error after greedy nearest matching (truth zeros are distinct)."""
    left = list(truth)
    worst = 0.0
    for a in approx:
        am = mp.mpc(a.real, a.imag)
        j = min(range(len(left)), key=lambda k: abs(left[k] - am))
        worst = max(worst, float(abs(left[j] - am) / abs(left[j])))
        left.pop(j)
    return worst


def main():
    src, dst = sys.argv[1], sys.argv[2]
    per = int(sys.argv[sys.argv.index("--per-config") + 1]) if "--per-config" in sys.argv else 5
    rows = []
    for path in sorted(glob.glob(os.path.join(src, "*.csv"))):
        cfg = os.path.splitext(os.path.basename(path))[0]
        mats = load(path)
        for m in sorted(mats)[:per]:
            d = mats[m]
            p, r, D = d["p"], d["r"], d["D"][0].real
            truth = [refine(z, p, r, D) for z in d["dgeev"]]
            n = len(truth)
            distinct = all(abs(truth[i] - truth[j]) > mp.mpf(10) ** (-30) * abs(truth[i])
                           for i in range(n) for j in range(i))
            status = int(d["ea_status"][0].real)
            bound = d["ea_bound"][0].real
            ea_err = match_err(d["ea"], truth) if status == 0 else float("nan")
            dg_err = match_err(d["dgeev"], truth)
            rows.append(dict(config=cfg, matrix=m, n=n, distinct=int(distinct), ea_status=status,
                             ea_sweeps=int(d["ea_sweeps"][0].real), ea_err=ea_err, dgeev_err=dg_err,
                             ea_bound=bound, err_over_bound=(ea_err / bound if status == 0 and bound > 0 else float("nan"))))
            print(cfg, m, status, f"ea {ea_err:.2e} dgeev {dg_err:.2e} bound {bound:.2e}", flush=True)
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
