#!/usr/bin/env python3
"""Compare a freshly produced CSV (or digest list) with the committed one, column by column.

    compare_csv.py csv NEW COMMITTED --key file,index --exact bit_eq_pipeline,info_port --rtol 1e-6 [--atol 1e-300]
                      [--timing-cols us_ea_cert,us_dense --timing-rtol 0.10]
    compare_csv.py digests NEW_DIGESTS COMMITTED_DIGESTS      # lines "<fnv-hex> <file name>"

csv:     rows are matched on the --key columns; --exact columns must be equal as strings (the bitwise criterion);
         every other column that parses as a number must agree within rtol (relative) or atol (absolute),
         empty cells must stay empty. Columns named in --timing-cols are timings: they must agree within
         --timing-rtol (relative), the tolerance of the timing replication criterion (README).
digests: every file that appears in both lists must have the same 64-bit FNV-1a digest. Files that exist in only
         one list are reported but do not fail (the committed list covers inputs that need a network or a GPU).
Exit status 0 if everything compared agrees, 1 otherwise. A one-line summary is printed.
"""
import argparse
import csv
import math
import sys


def load_csv(path, key):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        rows = {}
        for r in rd:
            rows[tuple(r[k] for k in key)] = r
    return rows


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def cmd_csv(a):
    key = a.key.split(",")
    exact = set(a.exact.split(",")) if a.exact else set()
    timing = set(a.timing_cols.split(",")) if a.timing_cols else set()
    new, old = load_csv(a.new, key), load_csv(a.committed, key)
    common = sorted(set(new) & set(old))
    only_new, only_old = len(set(new) - set(old)), len(set(old) - set(new))  # counts
    bad = 0
    shown = 0
    for k in common:
        for col, ov in old[k].items():
            if col in key or col not in new[k]:
                continue
            nv = new[k][col]
            if col in exact:
                ok = nv == ov
            elif a.exact_only:
                continue
            else:
                x, y = num(nv), num(ov)
                if x is None or y is None:
                    ok = nv == ov
                elif math.isnan(x) and math.isnan(y):
                    ok = True
                elif math.isinf(x) or math.isinf(y):
                    ok = x == y
                else:
                    tol = a.timing_rtol if col in timing else a.rtol
                    ok = abs(x - y) <= max(a.atol, tol * max(abs(x), abs(y)))
            if not ok:
                bad += 1
                if shown < 10:
                    print(f"  MISMATCH {dict(zip(key, k))} {col}: new {nv!r} committed {ov!r}")
                    shown += 1
    print(f"{a.new}: {len(common)} rows compared, {bad} mismatching cells, {only_new} rows only in new, {only_old} only in committed")
    return 1 if (bad or not common) else 0


def read_digests(path):
    d = {}
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2 and len(parts[0]) == 16 and parts[1] != "matrices":
                d[parts[1]] = parts[0]
    return d


def cmd_digests(a):
    new, old = read_digests(a.new), read_digests(a.committed)
    common = sorted(set(new) & set(old))
    bad = [f for f in common if new[f] != old[f]]
    for f in bad:
        print(f"  DIGEST MISMATCH {f}: new {new[f]} committed {old[f]}")
    print(f"{len(common)} input files compared with the committed digests, {len(bad)} differ, "
          f"{len(set(new) - set(old))} only in new, {len(set(old) - set(new))} only in committed")
    return 1 if (bad or not common) else 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("csv")
    c.add_argument("new")
    c.add_argument("committed")
    c.add_argument("--key", required=True)
    c.add_argument("--exact", default="")
    c.add_argument("--exact-only", action="store_true",
                   help="compare only the --exact columns (the inputs differ in the last bits)")
    c.add_argument("--rtol", type=float, default=1e-6)
    c.add_argument("--atol", type=float, default=0.0)
    c.add_argument("--timing-cols", default="")
    c.add_argument("--timing-rtol", type=float, default=0.10)
    c.set_defaults(fn=cmd_csv)
    d = sub.add_parser("digests")
    d.add_argument("new")
    d.add_argument("committed")
    d.set_defaults(fn=cmd_digests)
    a = ap.parse_args()
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
