"""True errors of the certified Ehrlich-Aberth zeros against reference zeros that do not start from the solver's output.

Reads the dump of `test_ea_rigor --dump FILE --dump-every 1` (long CSV: matrix,family,field,index,re,im; fields p, r,
D, x, radius, bound, berr, dgeev). For every dumped (accepted) matrix it forms the numerator polynomial
    q(z) = D prod_k (z - p_k) + sum_k r_k prod_{j != k} (z - p_j)
exactly from the double-precision data (p, r, D) in ball arithmetic (python-flint / Arb, 1200 bits), and isolates all n
of its roots with certified enclosures (acb_poly.roots, tolerance 1e-80). The computed zeros x_i never enter the reference. Each computed
zero is then matched to the nearest reference root and the ratio error/radius (inclusion theorem: <= 1) is recorded.

A matrix is reported as "unchecked" with its reason when the n roots cannot be isolated (a multiple zero of q), when
the leading coefficient D is zero (then q has degree < n), or when the root finder fails at the working precision.

    python scripts/ea_rigor_truth_independent.py DUMP.csv OUT.csv SUMMARY.txt [--prec 1200]
"""
import csv
import sys
from collections import defaultdict

import flint
from flint import acb, acb_poly, ctx


def load(path):
    mats, fam = {}, {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            m, fld, i = int(row["matrix"]), row["field"], int(row["index"])
            d = mats.setdefault(m, defaultdict(dict))
            d[fld][i] = (float(row["re"]), float(row["im"]))
            fam[m] = row["family"]
    out = {}
    for m, flds in mats.items():
        out[m] = {k: [v[i] for i in sorted(v)] for k, v in flds.items()}
        out[m]["family"] = fam[m]
    return out


def numerator(p, r, D):
    """q(z) = D prod (z - p_k) + sum_k r_k prod_{j != k} (z - p_j), exact in ball arithmetic."""
    z = acb_poly([0, 1])
    lin = [z - acb(*pk) for pk in p]
    full = acb_poly([acb(D)])
    for l in lin:
        full = full * l
    n = len(p)
    pre = [acb_poly([1])]
    for l in lin:
        pre.append(pre[-1] * l)
    suf = [acb_poly([1])]
    for l in reversed(lin):
        suf.append(suf[-1] * l)
    suf = suf[::-1]
    q = full
    for k in range(n):
        q = q + acb(*r[k]) * (pre[k] * suf[k + 1])
    return q


def main():
    dump, outp, summ = sys.argv[1], sys.argv[2], sys.argv[3]
    prec = int(sys.argv[sys.argv.index("--prec") + 1]) if "--prec" in sys.argv else 1200
    ctx.prec = prec
    mats = load(dump)
    rows = []
    for m in sorted(mats):
        d = mats[m]
        fam = d["family"]
        p, r = d["p"], d["r"]
        D = d["D"][0][0]
        x, R = d["x"], [v[0] for v in d["radius"]]
        n = len(x)
        base = dict(matrix=m, family=fam, n=n)
        if D == 0.0:
            rows.append(dict(base, status="unchecked", reason="D_zero"))
            continue
        q = numerator(p, r, D)
        try:
            roots = q.roots(tol=1e-80)
        except Exception:  # not isolated: multiple zero, or working precision too low
            rows.append(dict(base, status="unchecked", reason="not_isolated"))
            continue
        ref = list(roots)
        if len(ref) != n:
            rows.append(dict(base, status="unchecked", reason="root_count_%d" % len(ref)))
            continue
        mult_max = 1  # acb_poly.roots returns only isolated simple roots; a multiple zero raises
        bound = d["bound"][0][0]
        ratios, errs, rad_over_err, assigned, rels = [], [], [], [], []
        for xi, Ri in zip(x, R):
            xa = acb(*xi)
            best, bj = None, -1
            for j, t in enumerate(ref):
                e = abs(xa - t).upper()
                if best is None or e < best:
                    best, bj = e, j
            e = float(best)
            errs.append(e)
            tz = abs(ref[bj]).upper()
            rels.append(e / float(tz) if tz > 0 else float("inf"))
            assigned.append(bj)
            ratios.append(e / Ri if Ri > 0 else float("inf"))
            rad_over_err.append(Ri / e if e > 0 else float("inf"))
        rows.append(dict(base, status="ok", max_abs_err=max(errs), max_err_over_radius=max(ratios),
                         bijective=int(len(set(assigned)) == n), mult_max=mult_max,
                         inclusion_violated=int(max(ratios) > 1), rad_over_err=rad_over_err,
                         max_rel_err=max(rels), bound=bound,
                         bound_over_true=(bound / max(rels) if max(rels) > 0 else float("inf"))))
    keys = ["matrix", "family", "n", "status", "reason", "max_abs_err", "max_err_over_radius", "bijective", "mult_max",
            "inclusion_violated", "max_rel_err", "bound", "bound_over_true"]
    with open(outp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)

    def med(v):
        v = sorted(v)
        return v[len(v) // 2] if v else float("nan")

    lines = []
    ok = [r for r in rows if r["status"] == "ok"]
    lines.append(f"flint {flint.__version__}, working precision {prec} bits")
    lines.append(f"{len(ok)} of {len(rows)} accepted matrices checked; inclusion violated in "
                 f"{sum(r['inclusion_violated'] for r in ok)}; non-bijective matching in {sum(1 - r['bijective'] for r in ok)}")
    lines.append(f"{'family':12s} {'matrices':>8s} {'checked':>7s} {'unchecked (reason)':>34s} {'max err/R':>10s} "
                 f"{'median R/err':>13s} {'med bound/true':>14s} {'zeros':>7s} {'err=0':>6s}")
    fams = defaultdict(list)
    for r in rows:
        fams[r["family"].split("_")[0]].append(r)
    allr = []
    for fam, rs in sorted(fams.items()):
        okf = [r for r in rs if r["status"] == "ok"]
        unc = defaultdict(int)
        for r in rs:
            if r["status"] != "ok":
                unc[r["reason"]] += 1
        allv = [v for r in okf for v in r["rad_over_err"]]
        finite = [v for v in allv if v != float("inf")]
        allr += finite
        us = ", ".join(f"{k}:{v}" for k, v in sorted(unc.items())) or "-"
        mx = max((r["max_err_over_radius"] for r in okf), default=float("nan"))
        lines.append(f"{fam:12s} {len(rs):8d} {len(okf):7d} {us:>34s} {mx:10.3e} {med(finite):13.3e} {med([r['bound_over_true'] for r in okf]):14.3e} {len(allv):7d} {len(allv) - len(finite):6d}")
    nz = sum(len(r["rad_over_err"]) for r in ok)
    lines.append(f"{'all':12s} {len(rows):8d} {len(ok):7d} {'':>34s} {max((r['max_err_over_radius'] for r in ok), default=float('nan')):10.3e} "
                 f"{med(allr):13.3e} {med([r['bound_over_true'] for r in ok]):14.3e} {nz:7d}")
    lines.append(f"orders of the checked matrices: {sorted({r['n'] for r in ok})}; multiplicities > 1 among checked: "
                 f"{sum(1 for r in ok if r['mult_max'] > 1)}")
    text = "\n".join(lines)
    print(text)
    with open(summ, "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
