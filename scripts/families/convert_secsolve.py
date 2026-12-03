#!/usr/bin/env python
"""Convert MPSolve `secsolve` secular test files (*.pol; Bini & Robol 2014; MPSolve is GPL-3.0, NOT bundled) to the
(p, r, d) binary form used by the Ehrlich-Aberth kernel, and compute 50-digit reference zeros.

MPSolve's secular equation is   S(x) = sum_i a_i / (x - b_i) - 1 = 0,   (n lines "a_i b_i" per file, real/integer files;
or "Re a, Im a, Re b, Im b" for complex files). That is sigma(z) = D + sum_k r_k/(z - p_k) with
   D = -1,  r_k = a_k,  p_k = b_k.
deg500, test100 and test1000 have no "Secular;" line, so MPSolve itself reads them as polynomials in the monomial basis;
they are converted here as secular data, and MPSolve's output is no reference for them (see ref_secsolve_large.py).
The file is converted with the data ROUNDED TO DOUBLE (this is what the kernel sees); the reference zeros are computed for the
same rounded data in mpmath (50 digits) by Aberth iteration started from numpy's dense eigenvalues of the DPR1 matrix.

Output (one file per instance), little endian:
   8 bytes "DGEEVSEC", int32 version=1, int32 n, int64 reserved, then
   double D, p[n] as (re, im) doubles, r[n] as (re, im) doubles.
and <name>.ref.csv (rank, re, im; 50 digits as strings) when n <= --max-ref-n.

  python convert_secsolve.py SECSOLVE_DIR OUT_DIR [--max-ref-n 120]
"""
import argparse, glob, os, re, struct, sys
import numpy as np
import mpmath as mp

mp.mp.dps = 200  # working precision of the reference iteration; zeros are written with 50 digits


def parse_pol(path):
    kw, nums = {}, []
    for line in open(path):
        line = line.split("!")[0].strip()
        if not line:
            continue
        low = line.lower().rstrip(";")
        if re.match(r"^[a-z]", low):
            for part in low.split(";"):
                part = part.strip()
                if "=" in part:
                    k, v = part.split("=")
                    kw[k.strip()] = v.strip()
                elif part:
                    kw[part] = True
            continue
        nums.append(line.split())
    n = int(kw["degree"])
    cplx = "real" not in kw  # MPSolve default data type is complex (test100.pol has no type line and 4 columns)
    ncol = 4 if cplx else 2
    flat = [t for row in nums for t in row]  # some rows wrap over several lines
    assert len(flat) >= n * ncol, (path, len(flat), n * ncol)
    flat = flat[: n * ncol]  # test100.pol declares degree 100 but lists 1000 rows; the first 100 are used
    v = [mp.mpf(x) for x in flat]
    a = []; b = []
    for i in range(n):
        if cplx:
            a.append(mp.mpc(v[4 * i], v[4 * i + 1])); b.append(mp.mpc(v[4 * i + 2], v[4 * i + 3]))
        else:
            a.append(mp.mpc(v[2 * i], 0)); b.append(mp.mpc(v[2 * i + 1], 0))
    return n, a, b


def aberth_ref(p, r, D, z0=None, iters=2000):
    n = len(p)
    R = max(abs(x) for x in p) + sum(abs(x) for x in r) + 1  # Gershgorin radius of diag(p) - 1 r^T / D
    z = [R * mp.expjpi(mp.mpf(2 * k) / n + mp.mpf("0.1234")) for k in range(n)]
    for _ in range(iters):
        worst = mp.mpf(0)
        for i in range(n):
            s = mp.mpc(D); ds = mp.mpc(0); sp = mp.mpc(0)
            for k in range(n):
                t = 1 / (z[i] - p[k])
                s += r[k] * t
                ds -= r[k] * t * t
                sp += t
            # P = sigma * prod (z - p_k) has the same zeros; P'/P = sigma'/sigma + sum 1/(z - p_k)
            if s == 0:
                continue
            ratio = 1 / (ds / s + sp)
            corr = mp.mpc(0)
            for j in range(n):
                if j != i:
                    corr += 1 / (z[i] - z[j])
            step = ratio / (1 - ratio * corr)
            z[i] -= step
            worst = max(worst, abs(step) / max(abs(z[i]), mp.mpf(10) ** -40))
        if worst < mp.mpf(10) ** -60:
            break
    return z, worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--max-ref-n", type=int, default=120)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(a.src, "*.pol"))):
        name = os.path.splitext(os.path.basename(path))[0]
        parsed = parse_pol(path)
        if parsed is None:
            print(f"{name}: skipped (not in secular form)")
            continue
        n, am, bm = parsed
        # round to double, then back to mp so the reference sees the same data
        ad = np.array([complex(float(x.real), float(x.imag)) for x in am])
        bd = np.array([complex(float(x.real), float(x.imag)) for x in bm])
        if len(set(bd.tolist())) < n:
            print(f"{name}: skipped (poles collide when rounded to double; needs multiprecision)")
            continue
        with open(os.path.join(a.out, name + ".sec"), "wb") as f:
            f.write(b"DGEEVSEC" + struct.pack("<iiq", 1, n, 0))
            f.write(struct.pack("<d", -1.0))
            f.write(np.stack([bd.real, bd.imag], 1).astype("<f8").tobytes())
            f.write(np.stack([ad.real, ad.imag], 1).astype("<f8").tobytes())
        status = "no reference (n > max-ref-n)"
        if n <= a.max_ref_n:
            M = np.diag(bd) - np.outer(np.ones(n), ad) / (-1.0)  # diag(p) - b c^T / D with b = 1, c = r, D = -1
            z0 = np.linalg.eigvals(M)
            p = [mp.mpc(x.real, x.imag) for x in bd]
            r = [mp.mpc(x.real, x.imag) for x in ad]
            z, worst = aberth_ref(p, r, -1, z0)
            z.sort(key=lambda w: (float(w.real), float(w.imag)))
            if worst > mp.mpf(10) ** -40:
                print(f"{name}: n={n}; mpmath reference did NOT converge (rel step {mp.nstr(worst, 3)}); use mpsolve_ref.py instead")
                continue
            with open(os.path.join(a.out, name + ".ref.csv"), "w") as f:
                f.write("rank,re,im\n")
                for i, w in enumerate(z):
                    f.write(f"{i},{mp.nstr(w.real, 50)},{mp.nstr(w.imag, 50)}\n")
            status = f"ref ok, final rel step {mp.nstr(worst, 3)}, max|dense - ref|/|ref| " + \
                     f"{max(min(abs(complex(w) - e) for e in z0) / max(abs(complex(w)), 1e-300) for w in z):.2e}"
        print(f"{name}: n={n} {'complex' if np.any(bd.imag) or np.any(ad.imag) else 'real'}; {status}")


if __name__ == "__main__":
    main()
