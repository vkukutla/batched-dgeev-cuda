#!/usr/bin/env python3
"""Compare two result dumps of dense_digest / dense_gpu_run (records: int32 n, int32 info, wr[n], wi[n]).

Prints the number of records, how many differ bitwise, and for the differing ones the order n, the
largest relative eigenvalue difference after matching, and the first few record indices.
Usage: dense_dump_diff.py A.bin B.bin [--show 5]
"""
import struct, sys
import numpy as np
from scipy.optimize import linear_sum_assignment


def records(path):
    raw = open(path, "rb").read()
    o, out = 0, []
    while o < len(raw):
        n, info = struct.unpack_from("<ii", raw, o)
        w = np.frombuffer(raw, dtype=np.float64, count=2 * n, offset=o + 8)
        out.append((n, info, w[:n].copy(), w[n:].copy(), raw[o:o + 8 + 16 * n]))
        o += 8 + 16 * n
    return out


def main():
    a, b = records(sys.argv[1]), records(sys.argv[2])
    show = int(sys.argv[sys.argv.index("--show") + 1]) if "--show" in sys.argv else 5
    if len(a) != len(b):
        print("different record counts", len(a), len(b)); return 1
    diff = [i for i in range(len(a)) if a[i][4] != b[i][4]]
    print(f"{len(a)} records, {len(diff)} differ bitwise")
    by_n = {}
    worst = 0.0
    for i in diff:
        n = a[i][0]
        by_n[n] = by_n.get(n, 0) + 1
        if a[i][1] == 0 and b[i][1] == 0 and n > 0:
            za, zb = a[i][2] + 1j * a[i][3], b[i][2] + 1j * b[i][3]
            # optimal matching of the two eigenvalue sets (the differing builds may order them differently)
            C = np.abs(za[:, None] - zb[None, :])
            r, c = linear_sum_assignment(C)
            zb = zb[c]
            scale = max(np.max(np.abs(za)), 1e-300)
            worst = max(worst, float(np.max(np.abs(za - zb)) / scale))
    print("differing records per order n:", dict(sorted(by_n.items())))
    print(f"worst max_i|dz|/max|z| (matched) over differing records with info == 0: {worst:.3g}")
    for i in diff[:show]:
        print(" record", i, "n", a[i][0], "info", a[i][1], b[i][1])
    return 0


if __name__ == "__main__":
    sys.exit(main())
