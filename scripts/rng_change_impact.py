"""How the switch to the portable generators changed the old numbers: compares the raw logs of the benchmarks as committed before the
change (git revision OLD, default HEAD~N of the branch point c99ec19) with the regenerated ones in results/raw.

    python scripts/rng_change_impact.py [OLD_REV] > results/portable_rng/impact.txt

Timing columns are compared as ratios new/old (they depend on the generator only through the number of QR iterations and EA
sweeps, so ratios near 1 are expected, apart from machine load); EA acceptance and bound columns are compared as counts."""
import csv
import io
import os
import re
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD = sys.argv[1] if len(sys.argv) > 1 else "c99ec19"


def old_text(path):
    return subprocess.run(["git", "show", f"{OLD}:{path}"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout


def new_text(path):
    return open(os.path.join(ROOT, path), encoding="utf-8-sig", errors="replace").read()


def medians(text):
    out = {}
    for line in text.splitlines():
        m = re.search(r"^(.*?)\s+median\s+([0-9.]+)\s*us", line)
        if m:
            out[m.group(1).strip()[:48]] = float(m.group(2))
    return out


print(f"old = {OLD}, new = working tree")
print("\n== n = 80 tables (median us per matrix, new / old)")
for f in ("n80_dpr1_bitbuild_msvc_cpu", "n80_dpr1_fma_gpu", "n80_dpr1_mingw_cpu", "n80_random_bitbuild_msvc_cpu", "n80_random_fma_gpu", "n80_random_mingw_cpu"):
    o, n = medians(old_text(f"results/raw/{f}.txt")), medians(new_text(f"results/raw/{f}.txt"))
    print(f" {f}")
    for k in o:
        if k in n:
            print(f"   {k:50s} old {o[k]:9.1f}  new {n[k]:9.1f}  ratio {n[k] / o[k]:.3f}")

print("\n== EA grid (results/raw/ea_fma.csv, 30 configurations, n = 80, 14,400 matrices each)")
ro = list(csv.DictReader(io.StringIO(old_text("results/raw/ea_fma.csv"))))
rn = list(csv.DictReader(io.StringIO(new_text("results/raw/ea_fma.csv"))))
key = lambda r: (r["band"], r["s"], r["real_frac"])
do, dn = {key(r): r for r in ro if r["n"] == "80"}, {key(r): r for r in rn if r["n"] == "80"}
common = sorted(set(do) & set(dn))
print(f" configurations: old {len(do)}, new {len(dn)}, common {len(common)}")
for col in ("flagged", "status1", "status2", "accepted_over_1e8", "tol_violations"):
    so, sn = sum(int(float(do[k][col])) for k in common), sum(int(float(dn[k][col])) for k in common)
    print(f"   sum of {col:18s} old {so:8d}  new {sn:8d}")
for col in ("us_ea_cert", "us_dense", "us_combined", "sweeps_med", "bound_med", "bound_max", "maxrel_accepted"):
    rat = [float(dn[k][col]) / float(do[k][col]) for k in common if float(do[k][col]) > 0]
    print(f"   {col:18s} new/old per configuration: median {statistics.median(rat):.3f}, min {min(rat):.3f}, max {max(rat):.3f}")

print("\n== EA order sweep (results/raw/ea_nsweep.csv)")
so, sn = list(csv.DictReader(io.StringIO(old_text("results/raw/ea_nsweep.csv")))), list(csv.DictReader(io.StringIO(new_text("results/raw/ea_nsweep.csv"))))
k2 = lambda r: (r["n"], r["band"], r["s"], r["real_frac"])
a, b = {k2(r): r for r in so}, {k2(r): r for r in sn}
for k in sorted(set(a) & set(b), key=lambda t: (int(t[0]), t[2])):
    print(f"   n={k[0]:>3s} s={k[2]:>5s}: flagged old {a[k]['flagged']:>6s} new {b[k]['flagged']:>6s}; combined us old {float(a[k]['us_combined']):6.2f} new {float(b[k]['us_combined']):6.2f}")

print("\n== CPU sweep (results/raw/cpu_sweep.csv, us per matrix, new / old)")
co = {(r["n"], r["impl"], r["threads"]): float(r["us_per_matrix"]) for r in csv.DictReader(io.StringIO(old_text("results/raw/cpu_sweep.csv")))}
cn = {(r["n"], r["impl"], r["threads"]): float(r["us_per_matrix"]) for r in csv.DictReader(io.StringIO(new_text("results/raw/cpu_sweep.csv")))}
rat = {k: cn[k] / co[k] for k in co if k in cn}
print(f"   {len(rat)} cells, ratio median {statistics.median(rat.values()):.3f}, min {min(rat.values()):.3f}, max {max(rat.values()):.3f}")
for impl in ("ours", "ref", "openblas", "eigen"):
    v = [r for k, r in rat.items() if k[1] == impl]
    print(f"   {impl:9s} median ratio {statistics.median(v):.3f}  (min {min(v):.3f}, max {max(v):.3f})")

print("\n== GPU order sweep (results/raw/gpu_sweep_auto.txt; ms per batch of 14,400, new / old)")
def sweep(text):
    out, n = {}, None
    for line in text.splitlines():
        m = re.match(r"N=(\d+)", line)
        if m:
            n = int(m.group(1))
        m = re.match(r"\s+auto\s+(.*)", line)
        if m and n:
            out[n] = [float(x) if x != "skipped" else None for x in m.group(1).split()]
    return out
so, sn = sweep(old_text("results/raw/gpu_sweep_auto.txt")), sweep(new_text("results/raw/gpu_sweep_auto.txt"))
for n in sorted(set(so) & set(sn)):
    if so[n][-1] and sn[n][-1]:
        print(f"   n={n:3d}: old {so[n][-1]:8.3f} ms  new {sn[n][-1]:8.3f} ms  ratio {sn[n][-1] / so[n][-1]:.3f}")
