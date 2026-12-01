"""True errors of the certified Ehrlich-Aberth zeros against 50-digit references, and bound tightness.

Reads the dump written by `test_ea_rigor --dump FILE` (long CSV: matrix,family,field,index,re,im; fields
p, r, D, x, radius, bound, berr, dgeev) and, for each dumped (accepted) matrix, refines every zero of
sigma(z) = D + sum_k r_k/(z - p_k) by Newton's method in mpmath starting from the EA value, checks that
the n refined zeros are pairwise distinct (then they are ALL the zeros of the degree-n polynomial q), and
matches each EA zero and each dgeev zero to its nearest true zero.

Per matrix it reports: the largest true absolute error of the EA zeros and the largest ratio
error_i / radius_i (must be <= 1: the inclusion theorem), the largest true relative error, the certified
bound (max R_i/|x_i|) and its ratio to the true max relative error (tightness), the dgeev max relative error,
and the EA structured-backward-error bound berr and the true structured backward error
|sigma(x_i)| / sum |r_k/(x_i - p_k)| (max over i).

    python scripts/ea_rigor_truth.py DUMP.csv OUT.csv [--limit 400]
"""
import csv
import sys
from collections import defaultdict

import mpmath as mp

mp.mp.dps = 50


def load(path):
    mats = {}
    fam = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            m, fld, i = int(row["matrix"]), row["field"], int(row["index"])
            d = mats.setdefault(m, defaultdict(dict))
            d[fld][i] = complex(float(row["re"]), float(row["im"]))
            fam[m] = row["family"]
    out = {}
    for m, flds in mats.items():
        out[m] = {k: [v[i] for i in sorted(v)] for k, v in flds.items()}
        out[m]["family"] = fam[m]
    return out


def sigma(z, pm, rm, Dm):
    s, ds, mag = Dm, mp.mpc(0), abs(Dm)
    for pk, rk in zip(pm, rm):
        t = rk / (z - pk)
        s += t
        ds -= t / (z - pk)
        mag += abs(t)
    return s, ds, mag


def refine(z0, pm, rm, Dm):
    z = mp.mpc(z0.real, z0.imag)
    for _ in range(80):
        s, ds, _ = sigma(z, pm, rm, Dm)
        if s == 0:
            break
        step = s / ds
        z -= step
        if abs(step) <= mp.mpf(10) ** (-46) * max(abs(z), mp.mpf(10) ** (-30)):
            break
    return z


def nearest(a, truth):
    best, bi = None, -1
    for j, t in enumerate(truth):
        d = abs(a - t)
        if best is None or d < best:
            best, bi = d, j
    return best, bi


def main():
    dump, outp = sys.argv[1], sys.argv[2]
    limit = 10**9
    if "--limit" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--limit") + 1])
    mats = load(dump)
    rows = []
    for m in sorted(mats)[:limit]:
        d = mats[m]
        p, r, D = d["p"], d["r"], d["D"][0].real
        x, R = d["x"], [v.real for v in d["radius"]]
        bound, berr = d["bound"][0].real, d["berr"][0].real
        pm = [mp.mpc(v.real, v.imag) for v in p]
        rm = [mp.mpc(v.real, v.imag) for v in r]
        Dm = mp.mpf(D)
        truth = [refine(z, pm, rm, Dm) for z in x]
        distinct = min(abs(truth[i] - truth[j]) for i in range(len(truth)) for j in range(i)) > 0
        # distinct and every residual tiny => truth is the complete zero set
        resid_ok = all(abs(sigma(t, pm, rm, Dm)[0]) <= mp.mpf(10) ** (-30) * sigma(t, pm, rm, Dm)[2] for t in truth)
        if not (distinct and resid_ok):
            rows.append(dict(matrix=m, family=d["family"], n=len(x), status="truth_unreliable"))
            continue
        errs, ratios, rels = [], [], []
        for xi, Ri in zip(x, R):
            e, j = nearest(mp.mpc(xi.real, xi.imag), truth)
            errs.append(e)
            ratios.append(e / Ri if Ri > 0 else mp.inf)
            rels.append(e / abs(truth[j]) if truth[j] != 0 else mp.inf)
        dg = d.get("dgeev", [])
        drel = []
        for lam in dg:
            e, j = nearest(mp.mpc(lam.real, lam.imag), truth)
            drel.append(e / abs(truth[j]) if truth[j] != 0 else mp.inf)
        tbe = []
        for xi in x:
            s, _, mag = sigma(mp.mpc(xi.real, xi.imag), pm, rm, Dm)
            tsum = mag - abs(Dm)
            tbe.append(abs(s) / tsum)
        mrel = max(rels)
        rows.append(dict(
            matrix=m, family=d["family"], n=len(x), status="ok",
            max_abs_err=float(max(errs)), max_err_over_radius=float(max(ratios)),
            median_err_over_radius=float(sorted(ratios)[len(ratios) // 2]),
            max_rel_err=float(mrel), bound=bound, bound_over_true=(bound / float(mrel) if mrel > 0 else float("inf")),
            dgeev_max_rel_err=(float(max(drel)) if drel else float("nan")),
            berr_bound=berr, true_berr=float(max(tbe)),
            inclusion_violated=int(max(ratios) > 1),
        ))
    keys = ["matrix", "family", "n", "status", "max_abs_err", "max_err_over_radius", "median_err_over_radius", "max_rel_err",
            "bound", "bound_over_true", "dgeev_max_rel_err", "berr_bound", "true_berr", "inclusion_violated"]
    with open(outp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow(row)
    ok = [r for r in rows if r["status"] == "ok"]
    print(f"{len(ok)} of {len(rows)} matrices verified; inclusion violated in {sum(r['inclusion_violated'] for r in ok)}")
    bfam = defaultdict(list)
    for r in ok:
        bfam[r["family"].split("_")[0]].append(r)
    print(f"{'family':12s} {'count':>5s} {'max err/R':>10s} {'med bound/true':>14s} {'med rel err':>11s} {'med dgeev rel':>13s} {'med berr bound/true':>20s}")
    for fam, rs in sorted(bfam.items()):
        def med(k):
            v = sorted(x[k] for x in rs)
            return v[len(v) // 2]
        rb = sorted(x["berr_bound"] / x["true_berr"] for x in rs if x["true_berr"] > 0)
        print(f"{fam:12s} {len(rs):5d} {max(x['max_err_over_radius'] for x in rs):10.3e} {med('bound_over_true'):14.3e} "
              f"{med('max_rel_err'):11.3e} {med('dgeev_max_rel_err'):13.3e} {(rb[len(rb)//2] if rb else float('nan')):20.3e}")


if __name__ == "__main__":
    main()
