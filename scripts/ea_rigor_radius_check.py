"""Instance-by-instance check of the certificate arithmetic of the Ehrlich-Aberth kernel.

The kernel accepts a matrix when radii R_i, computed in double precision with directed rounding, satisfy the hypotheses
of the inclusion theorem of the paper for the data (p, r, D) and its output x:
    (a)  R_i >= n |w_i|,   w_i = q(x_i) / prod_{j != i} (x_i - x_j),   q monic with q(z) = sigma(z)/D prod_k (z - p_k),
    (b)  the closed discs B(x_i, R_i) are pairwise disjoint:  |x_i - x_j| > R_i + R_j.
Proposition "code" of the paper claims that the kernel's rounding analysis guarantees (a) and (b) for every accepted
matrix. This script recomputes both in ball arithmetic (python-flint / Arb, 1200 bits) from the dumped doubles and
tests them for every zero of every accepted matrix. It is a test of that analysis (the constants 10 and 8n + 32 of the
running error bound and every rounding direction) on the dumped instances, not a proof.

Input: the dump of `test_ea_rigor --dump FILE --dump-every 1` (long CSV, optionally gzipped: matrix,family,field,
index,re,im with fields p, r, D, x, radius). It also reports R_i / (n |w_i|), the looseness of the computed radius
over the exact radius of the theorem.

    python scripts/ea_rigor_radius_check.py DUMP.csv[.gz] OUT.csv SUMMARY.txt [--prec 1200]
"""
import csv
import gzip
import io
import sys
from collections import defaultdict

from flint import acb, arb, ctx


def load(path):
    mats, fam = {}, {}
    f = io.TextIOWrapper(gzip.open(path, "rb"), newline="") if path.endswith(".gz") else open(path, newline="")
    with f:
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


def median(v):
    s = sorted(v)
    return s[len(s) // 2] if s else float("nan")


def main():
    dump, outp, summ = sys.argv[1], sys.argv[2], sys.argv[3]
    ctx.prec = int(sys.argv[sys.argv.index("--prec") + 1]) if "--prec" in sys.argv else 1200
    mats = load(dump)
    rows = []
    per_fam = defaultdict(lambda: {"mats": 0, "zeros": 0, "viol_a": 0, "viol_b": 0, "undecided": 0, "ratios": []})
    for m in sorted(mats):
        d = mats[m]
        if "x" not in d or "radius" not in d:
            continue
        p = [acb(*v) for v in d["p"]]
        r = [acb(*v) for v in d["r"]]
        D = arb(d["D"][0][0])
        x = [acb(*v) for v in d["x"]]
        R = [arb(v[0]) for v in d["radius"]]
        n = len(p)
        fam = d["family"]
        st = per_fam[fam]
        st["mats"] += 1
        viol_a = viol_b = undecided = 0
        ratios = []
        for i in range(n):
            sig = acb(D)
            num = acb(1)
            for k in range(n):
                dk = x[i] - p[k]
                sig += r[k] / dk
                num *= dk
            den = acb(1)
            for j in range(n):
                if j != i:
                    den *= x[i] - x[j]
            w = abs(sig * num / (acb(D) * den))  # arb ball enclosing |w_i|
            bound = w * n
            if R[i] >= bound:  # certainly true
                pass
            elif R[i] < bound:  # certainly false
                viol_a += 1
            else:
                undecided += 1
            lo = float(bound.upper())
            ratios.append(float(R[i].mid()) / lo if lo > 0 else float("inf"))
        for i in range(n):
            for j in range(i + 1, n):
                dist = abs(x[i] - x[j])
                s = R[i] + R[j]
                if dist > s:
                    pass
                elif dist <= s:
                    viol_b += 1
                else:
                    undecided += 1
        st["zeros"] += n
        st["viol_a"] += viol_a
        st["viol_b"] += viol_b
        st["undecided"] += undecided
        st["ratios"] += ratios
        rows.append((m, fam, n, viol_a, viol_b, undecided, min(ratios), median(ratios), max(ratios)))

    with open(outp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["matrix", "family", "n", "radius_below_exact", "discs_not_disjoint", "undecided", "ratio_min",
                    "ratio_med", "ratio_max"])
        for row in rows:
            w.writerow([row[0], row[1], row[2], row[3], row[4], row[5]] + ["%.6g" % v for v in row[6:]])

    lines = ["certificate arithmetic recomputed in ball arithmetic (%d bits) from %s" % (ctx.prec, dump),
             "ratio = R_i / (n |w_i|): computed radius over the exact radius of the theorem (must be >= 1)", "",
             "%-28s %6s %7s %7s %7s %7s | %10s %10s %10s" % ("family", "mats", "zeros", "R<exact", "overlap", "undec",
                                                            "ratio_min", "ratio_med", "ratio_max")]
    tot = {"mats": 0, "zeros": 0, "viol_a": 0, "viol_b": 0, "undecided": 0, "ratios": []}
    for fam in sorted(per_fam):
        s = per_fam[fam]
        lines.append("%-28s %6d %7d %7d %7d %7d | %10.4g %10.4g %10.4g" % (
            fam, s["mats"], s["zeros"], s["viol_a"], s["viol_b"], s["undecided"], min(s["ratios"]), median(s["ratios"]),
            max(s["ratios"])))
        for k in tot:
            tot[k] += s[k]
    lines.append("%-28s %6d %7d %7d %7d %7d | %10.4g %10.4g %10.4g" % (
        "total", tot["mats"], tot["zeros"], tot["viol_a"], tot["viol_b"], tot["undecided"], min(tot["ratios"]),
        median(tot["ratios"]), max(tot["ratios"])))
    q = sorted(tot["ratios"])
    lines.append("quantiles of the ratio over all zeros: " + "  ".join(
        "q%g %.4g" % (100 * f, q[min(len(q) - 1, int(f * len(q)))]) for f in (0.25, 0.5, 0.75, 0.99)))
    lines.append("")
    ok = tot["viol_a"] == 0 and tot["viol_b"] == 0 and tot["undecided"] == 0
    lines.append("%d matrices, %d zeros: %s" % (tot["mats"], tot["zeros"],
                 "every radius is at least the exact one and all discs are disjoint -> PASS" if ok else "FAIL"))
    text = "\n".join(lines) + "\n"
    with open(summ, "w") as f:
        f.write(text)
    sys.stdout.write(text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
