#!/usr/bin/env python
"""Reference zeros for a secsolve instance that is too large for the mpmath iteration of convert_secsolve.py (deg500).

Aberth iteration on the secular equation sum_k r_k/(z - p_k) - 1 = 0 with the data of the converted .sec file (rounded to
double, i.e. what the kernel sees), in python-flint midpoint arithmetic. It is run twice, at BITS and 2*BITS working
precision, and the file is written only if the two sets agree to 1e-30 relative.

MPSolve cannot serve as the reference for this file: deg500.pol (like test100.pol and test1000.pol) has no "Secular;"
line, so MPSolve reads its numbers as the monomial coefficients of a polynomial.

  python ref_secsolve_large.py NAME.sec NAME.ref.csv [--bits 400]

Needs python-flint (requirements.txt).
"""
import argparse
import struct
import sys
import time

from flint import acb, arb, ctx


def read_sec(path):
    raw = open(path, "rb").read()
    assert raw[:8] == b"DGEEVSEC", path
    n = struct.unpack_from("<iiq", raw, 8)[1]
    d = struct.unpack_from("<d", raw, 24)[0]
    v = struct.unpack_from(f"<{4 * n}d", raw, 32)
    p = [complex(v[2 * i], v[2 * i + 1]) for i in range(n)]
    r = [complex(v[2 * n + 2 * i], v[2 * n + 2 * i + 1]) for i in range(n)]
    return d, p, r


def aberth(d, p, r, z, bits, iters=1000):
    ctx.prec = bits
    n = len(p)
    p = [acb(x.real, x.imag) for x in p]
    r = [acb(x.real, x.imag) for x in r]
    z = [acb(x.real, x.imag) if isinstance(x, complex) else x for x in z]
    tol = arb(2) ** (-bits // 2)
    done = [False] * n
    for it in range(iters):
        for i in range(n):
            if done[i]:
                continue
            s, ds, sp = acb(d), acb(0), acb(0)
            for k in range(n):
                t = 1 / (z[i] - p[k])
                rt = r[k] * t
                s += rt
                ds -= rt * t
                sp += t
            ratio = 1 / (ds / s + sp).mid()
            corr = acb(0)
            for j in range(n):
                if j != i:
                    corr += 1 / (z[i] - z[j])
            step = (ratio / (1 - ratio * corr)).mid()
            z[i] = (z[i] - step).mid()
            if abs(step).mid() <= (tol * abs(z[i])).mid():
                done[i] = True
        print(f"  {bits} bits, sweep {it + 1}: {sum(done)} of {n} converged", flush=True)
        if all(done):
            return z
    sys.exit("did not converge")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sec")
    ap.add_argument("out")
    ap.add_argument("--bits", type=int, default=400)
    a = ap.parse_args()
    d, p, r = read_sec(a.sec)
    t0 = time.perf_counter()
    # first-order guess z = p_k - r_k/D, moved off the real axis so that a real problem can leave it
    z0 = [p[k] - r[k] / d * complex(1.0, 0.3) for k in range(len(p))]
    z1 = aberth(d, p, r, z0, a.bits)
    z2 = aberth(d, p, r, z1, 2 * a.bits)
    ctx.prec = 2 * a.bits
    diff = max(float((abs(u - v) / abs(v)).mid()) for u, v in zip(z1, z2))
    # the n zeros must be distinct, otherwise the iteration found one zero twice
    sep = min(float((abs(z2[i] - z2[j]) / abs(z2[i])).mid()) for i in range(len(z2)) for j in range(i))
    print(f"max relative difference between the two precisions {diff:.2e}, smallest relative separation {sep:.2e}")
    if not (diff < 1e-30 and sep > 1e-20):
        sys.exit("reference rejected")
    z2.sort(key=lambda w: (float(w.real.mid()), float(w.imag.mid())))
    with open(a.out, "w") as f:
        f.write("rank,re,im\n")
        for i, w in enumerate(z2):
            f.write(f"{i},{w.real.mid().str(50, radius=False)},{w.imag.mid().str(50, radius=False)}\n")
    print(f"wrote {a.out} ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
