#!/usr/bin/env python
"""Run MPSolve (GPL-3.0; built from https://github.com/robol/MPSolve, never bundled) on the secsolve *.pol files:
guaranteed inclusion radii (goal 'isolate'), wall time, and reference zeros for the instances that convert_secsolve.py does not
treat with mpmath.

  python mpsolve_ref.py MPSOLVE_EXE POL_DIR OUT_DIR [--digits 15] [--timeout 600]

Build (MSYS2 UCRT64 or Linux): ./autogen.sh && ./configure --disable-ui --disable-examples --disable-documentation \
  --disable-shared && make     (needs autoconf, automake, libtool, GMP, bison, flex)
Per file it writes OUT_DIR/<name>.mps.csv (rank,re,im,radius) and appends to OUT_DIR/mpsolve_times.csv
(name,n,seconds,max_radius,max_rel_radius). The secular algorithm is selected with -as, goal -Gi, output -Of.
Files without a "Secular;" line (deg500, test100, test1000) are skipped: MPSolve reads their numbers as the monomial
coefficients of a polynomial, so its zeros are not those of the secular equation that convert_secsolve.py sets up.
MPSolve treats the data as the exact decimal input; convert_secsolve.py rounds the same data to double.
"""
import argparse, csv, glob, os, re, subprocess, sys, time


def parse_full(text):
    zs = []
    blocks = text.strip().split("\n\n")
    for b in blocks:
        lines = [l for l in b.strip().splitlines() if l.strip()]
        if len(lines) < 2 or not lines[0].startswith("("):
            continue
        m = re.match(r"\(\s*([^,]+),\s*([^)]+)\)", lines[0])
        re_, im_ = m.group(1).strip(), m.group(2).strip()
        rad = lines[1].strip().replace("x", "e")
        zs.append((re_, im_, rad))
    return zs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exe")
    ap.add_argument("pol_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--digits", type=int, default=15)
    ap.add_argument("--timeout", type=int, default=600)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rows = []
    for pol in sorted(glob.glob(os.path.join(a.pol_dir, "*.pol"))):
        name = os.path.splitext(os.path.basename(pol))[0]
        header = " ".join(l.split("!")[0] for l in open(pol)).lower()
        if "secular" not in header:
            print(f"{name}: skipped (no Secular line, MPSolve would solve a polynomial)"); continue
        t0 = time.perf_counter()
        try:
            r = subprocess.run([a.exe, "-as", "-Gi", f"-o{a.digits}", "-Of", pol], capture_output=True, text=True, timeout=a.timeout)
        except subprocess.TimeoutExpired:
            print(f"{name}: timeout"); continue
        dt = time.perf_counter() - t0
        zs = parse_full(r.stdout)
        if not zs:
            print(f"{name}: no output ({r.stderr.strip()[:80]})"); continue
        with open(os.path.join(a.out_dir, name + ".mps.csv"), "w") as f:
            f.write("rank,re,im,radius\n")
            for i, (x, y, rad) in enumerate(zs):
                f.write(f"{i},{x.replace('e', 'e')},{y},{rad}\n")
        def tofloat(s):
            return float(s.replace("e", "E")) if s else 0.0
        mx = max(tofloat(z[2]) for z in zs)
        mrel = max(tofloat(z[2]) / max((tofloat(z[0]) ** 2 + tofloat(z[1]) ** 2) ** 0.5, 1e-300) for z in zs)
        rows.append((name, len(zs), dt, mx, mrel))
        print(f"{name}: {len(zs)} zeros, {dt:.3f} s wall, max inclusion radius {mx:.2e}, max relative radius {mrel:.2e}")
    with open(os.path.join(a.out_dir, "mpsolve_times.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "n", "seconds_wall", "max_radius", "max_rel_radius"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
