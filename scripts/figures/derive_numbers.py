"""Derived macros: ratios and counts computed from numbers.tex and from raw cloud logs
(results/a100_full). Writes results/derived/numbers_derived.tex. Run after make_figures.py:  python scripts/figures/derive_numbers.py"""
import csv
import os
import re
import statistics as st

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
DERIVED = os.path.join(ROOT, "results", "derived")
C = os.path.join(ROOT, "results", "a100_full")
N = {}


def macros():
    d = {}
    for ln in open(os.path.join(DERIVED, "numbers.tex"), encoding="utf-8"):
        m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", ln)
        if m:
            d[m.group(1)] = m.group(2)
    return d


M = macros()


def f(name):
    return float(M[name].replace("{,}", "").replace("$\\times$", ""))


GPU_TAG = os.environ.get("MF_GPU", "a100_sweep2")
GPU_RERUN = {"ea_fma.csv", "ea_nsweep.csv", "gpu_sweep_auto.txt", "gpu_sweep_storage.txt"}


def cpath(path):
    """results/a100_full/<path>, or the rerun with the current library (results/<MF_GPU>) for the GPU timing logs."""
    q = os.path.join(ROOT, "results", GPU_TAG, path)
    if os.path.basename(path) in GPU_RERUN and os.path.exists(q):
        return q
    return os.path.join(C, path)


def rd(path):
    return list(csv.DictReader(open(cpath(path), encoding="utf-8")))


def fmt(x, nd=1):
    return ("%." + str(nd) + "f") % x


def c(x):
    return "{:,}".format(x).replace(",", "{,}")


# --- CPU libraries over the A100, all 12 threads, DPR1 n = 80 -----------------------------------
g = f("aautok")
N["dGpuOverRefAll"] = fmt(f("crefalle") / g, 1)
N["dGpuOverOpenblasAll"] = fmt(f("copenblasalle") / g, 1)
N["dGpuOverEigenAll"] = fmt(f("ceigenalle") / g, 1)
N["dCpuOneOverTwelve"] = fmt(f("gcpuOne") / f("gcpusust"), 1)

# --- same-algorithm baseline (random matrices, one thread) ---------------------------------------
by = {}
for r in rd("dense_validation/baseline_random_normal.csv"):
    by.setdefault(int(r["n"]), {})[r["variant"]] = float(r["us_per_matrix_median"])
pp = {n: v["fpipe"] / v["port"] for n, v in by.items() if "fpipe" in v and "port" in v}
pd = {n: v["fdgeev"] / v["port"] for n, v in by.items() if "fdgeev" in v and "port" in v}
N["dPipeSlowMin"] = "%d" % round((min(pp.values()) - 1) * 100)
N["dPipeSlowMax"] = "%d" % round((max(pp.values()) - 1) * 100)
N["dDgeevOverPortMin"] = fmt(min(pd.values()), 2)
N["dDgeevOverPortMax"] = fmt(max(pd.values()), 2)
N["dGpuOverPipeEighty"] = "%d" % round(by[80]["fpipe"] / f("arautok"))

# --- OpenBLAS DGEBAL+DGEHRD+DLAHQR against the port, DPR1, one thread ----------------------------
ob = {}
for r in rd("dense_validation/openblas_pipeline.csv"):
    if r["gen"].startswith("dpr1") and r["threads"] == "1":
        ob.setdefault(int(r["n"]), {})[r["impl"]] = float(r["us_per_matrix"])
for n, nm in ((80, "Eighty"), (128, "OneTwoEight"), (200, "TwoHundred"), (400, "FourHundred")):
    N["dObPipeOverPort" + nm] = fmt(ob[n]["openblas_lahqr"] / ob[n]["ours"], 2)
    N["dPortOverObPipe" + nm] = fmt(ob[n]["ours"] / ob[n]["openblas_lahqr"], 2)

# --- EA, 30 smooth configurations (n = 80, A100) -------------------------------------------------
# default (bit-identical) build, stage fmacost (results/<MF_EA>/raw)
EA_DIR = os.path.join(ROOT, "results", os.environ.get("MF_EA", "a100_fma_cost"), "raw")
rde = lambda name: list(csv.DictReader(open(os.path.join(EA_DIR, name), encoding="utf-8-sig")))
ea = rde("ea_bit.csv")
sp = lambda x: float(x["us_dense"]) / float(x["us_combined"])
small = [sp(x) for x in ea if float(x["s"]) <= 1e-3 and x["real_frac"] == "0"]
N["dEaSmallSpMin"] = fmt(min(small), 0)
N["dEaSmallSpMax"] = fmt(max(small), 0)
fl = [x for x in ea if int(x["flagged"]) > 0]
N["dEaFlSpMin"] = fmt(min(sp(x) for x in fl), 1)
N["dEaFlSpMax"] = fmt(max(sp(x) for x in fl), 1)
N["dEaFlaggedMaxPct"] = fmt(100 * max(int(x["flagged"]) for x in ea) / 14400.0, 1)
N["dEaSweepsMedLo"] = "%d" % min(int(x["sweeps_med"]) for x in fl)
N["dEaSweepsMedHi"] = "%d" % max(int(x["sweeps_med"]) for x in fl)
N["dEaWideOverEightMax"] = c(max(int(x["accepted_over_1e8"]) for x in ea))
N["dEaMaxRelDiff"] = r"\num{%.1e}" % max(float(x["maxrel_accepted"]) for x in ea)
ns = {(int(x["n"]), x["s"]): x for x in rde("ea_nsweep_bit.csv")}
sp2 = lambda n, s: float(ns[(n, s)]["us_dense"]) / float(ns[(n, s)]["us_combined"])
N["dNsSmallLo"] = fmt(sp2(16, "0.001"), 1)
N["dNsSmallHi"] = fmt(sp2(256, "0.001"), 0)
N["dNsOneThirtyTwo"] = fmt(sp2(32, "1"), 1)
N["dNsOneOneTwoEight"] = fmt(sp2(128, "1"), 1)
N["dNsOneTwoFiveSix"] = fmt(sp2(256, "1"), 1)
N["dNsFlagOneTwoEight"] = "%d" % round(100 * int(ns[(128, "1")]["flagged"]) / 14400.0)
N["dNsFlagTwoFiveSix"] = "%d" % round(100 * int(ns[(256, "1")]["flagged"]) / 14400.0)

# --- certificate cost (bench_ea_rigor, A100) -----------------------------------------------------
rg = rd("raw/bench_ea_rigor_bit.csv")
col = lambda k: [float(x[k]) for x in rg]
N["dRigNewUs"] = fmt(st.median(col("us_new_cert")), 2)
N["dRigLegUs"] = fmt(st.median(col("us_legacy_cert")), 2)
N["dRigExtraUs"] = fmt(st.median([a - b for a, b in zip(col("us_new_cert"), col("us_legacy_cert"))]), 2)
N["dRigExtraPct"] = "%d" % round(100 * st.median([a / b - 1 for a, b in zip(col("us_new_cert"), col("us_legacy_cert"))]))
N["dRigCertUs"] = fmt(st.median([a - b for a, b in zip(col("us_new_cert"), col("us_new_nocert"))]), 2)
N["dRigAccNew"] = c(int(sum(col("acc_new"))))
N["dRigAccLeg"] = c(int(sum(col("acc_legacy"))))
N["dRigAccOf"] = c(len(rg) * 14400)
N["dRigBoundFactor"] = fmt(1 / st.median(col("ratio_med")), 0)

# --- A100 sweeps: batch size and the thread-count table at n = 128 -------------------------------
def sweep_block(fn, header):
    t = open(cpath("raw/" + fn), encoding="utf-8").read()
    i = t.index(header)
    rows = {}
    for ln in t[i:].splitlines()[1:]:
        if ln.startswith("N="):
            break
        m = re.match(r"\s+(\w+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", ln)
        if m:
            rows[m.group(1)] = [float(x) for x in m.groups()[1:]]
    return rows


a80 = sweep_block("gpu_sweep_auto.txt", "N=80 storage=auto")["auto"]
N["dBatchPenaltyA"] = "%d" % round(100 * (a80[2] / a80[3] - 1))
a128 = sweep_block("gpu_sweep_auto.txt", "N=128 storage=auto")["auto"][3]
best = min(v[3] for v in sweep_block("gpu_sweep_storage.txt", "N=128 storage=global").values())
N["dNOneTwoEightBestGain"] = "%d" % round(100 * (1 - best / a128))
N["dNOneTwoEightBestUs"] = "%d" % round(best * 1000)
N["dNOneTwoEightAutoUs"] = "%d" % round(a128 * 1000)
g128 = sweep_block("gpu_sweep_storage.txt", "N=128 storage=global")
N["dNOneTwoEightBestThreads"] = min(g128, key=lambda k: g128[k][3])
# shared against global at the orders where one block fits per multiprocessor: best setting of each path at 14,400 matrices
for n, nm in ((111, "OneEleven"), (128, "OneTwoEight")):
    sh = min(v[3] for v in sweep_block("gpu_sweep_storage.txt", "N=%d storage=shared" % n).values())
    gl = min(v[3] for v in sweep_block("gpu_sweep_storage.txt", "N=%d storage=global" % n).values())
    N["dStorGlobalGain" + nm] = "%d" % round(100 * (1 - gl / sh))
N["dXfNinetyRatio"] = "%.1f" % (f("rtxXfPowerIeeeThreeNinefixGpu") / f("xfPowerIeeeThreeNinefixGpu"))
N["dRtxPipeFast"] = "%d" % round(100 * (1 - f("rtxBaselinePipeOverPortEighty")))

# --- 50-digit truth of the A100 EA dump ----------------------------------------------------------
tr = rd("ea_truth.csv")
acc = [x for x in tr if x["ea_status"] == "0"]
ee = [float(x["ea_err"]) for x in acc]
de = [float(x["dgeev_err"]) for x in acc]
N["dTruthAcc"] = "%d" % len(acc)
N["dTruthAll"] = "%d" % len(tr)
N["dTruthEaMin"] = r"\num{%.0e}" % min(ee)
N["dTruthEaMax"] = r"\num{%.0e}" % max(ee)
N["dTruthDenseMin"] = r"\num{%.0e}" % min(de)
N["dTruthDenseMax"] = r"\num{%.1e}" % max(de)
N["dTruthMinFactor"] = "%d" % int(min(d / e for d, e in zip(de, ee)))


# --- adversarial EA suite (test_ea_rigor on the A100) --------------------------------------------
def parse(fn):
    t = open(cpath("raw/" + fn), encoding="utf-8").read()
    o = {}
    o["checks"] = int(re.search(r"(\d+) checks, (\d+) failures", t).group(1))
    m = re.search(r"total (\d+) matrices: (\d+) accepted; naturally flagged status 2: (\d+)", t)
    o["total"], o["acc"], o["st2"] = map(int, m.groups())
    o["ratio"] = re.search(r"R \+ dense bound\) = ([\d.]+)", t).group(1)
    o["pert"] = [(int(a), int(b)) for a, b in re.findall(r"delta [\d.e-]+: certified (\d+), rejected \(status 2\) (\d+)", t)]
    o["dneg"] = int(re.search(r"D -> -D rejected (\d+) of", t).group(1))
    o["rpert"] = [int(a) for a in re.findall(r"r \(1 \+ [\d.e-]+\): rejected (\d+) of", t)]
    fam = {}
    for ln in t.splitlines():
        m = re.match(r"(cluster|coalesce|dup|heavy|nearmult|realspd|smalld|zero0)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", ln)
        if m:
            fam[m.group(1)] = tuple(int(x) for x in m.groups()[1:])
    o["fam"] = fam
    return o


d16, d64 = parse("test_ea_rigor_bit_default.txt"), parse("test_ea_rigor_bit_sweeps64.txt")
N["rigTotal"] = c(d64["total"])
N["rigChecksSixtyFour"] = c(d64["checks"])
N["rigChecksDefault"] = c(d16["checks"])
N["rigWorstRatio"] = d64["ratio"]
N["rigAccSixtyFour"] = c(d64["acc"])
N["rigAccDefault"] = c(d16["acc"])
N["rigTwoSixtyFour"] = c(d64["st2"])
N["rigTwoDefault"] = c(d16["st2"])
for k, nm in (("cluster", "Cluster"), ("coalesce", "Coalesce"), ("nearmult", "Nearmult"), ("zero0", "Zero"),
              ("realspd", "Real"), ("smalld", "Smalld"), ("heavy", "Heavy")):
    N["rigAcc" + nm + "Default"] = c(d16["fam"][k][1])
    N["rigCount" + nm] = c(d16["fam"][k][0])
    N["rigTwo" + nm + "SixtyFour"] = c(d64["fam"][k][3])
    N["rigAcc" + nm + "SixtyFour"] = c(d64["fam"][k][1])
# median ratio of the reported structured-backward-error bound to the true one (50-digit, desktop-GPU dump)
_bt = []
for ln in open(os.path.join(ROOT, "results", "gpu_tests", "ea_rigor_truth_summary.txt"), encoding="utf-8"):
    w = ln.split()
    if len(w) == 7 and w[0] in ("cluster", "coalesce", "heavy", "nearmult", "realspd", "smalld", "zero0"):
        _bt.append(float(w[6]))
_lo, _hi = [v for v in _bt if v < 5], [v for v in _bt if v >= 5]
N["rigBerrRatioLo"] = "%.1f" % min(_lo)
N["rigBerrRatioHi"] = "%.1f" % (-(-max(_lo) * 10 // 1) / 10)
N["rigBerrRatioBadLo"] = "%d" % round(min(_hi))
N["rigBerrRatioBadHi"] = "%d" % round(max(_hi))
# near-origin family by subfamily (real zero vs complex pair), with and without the backward-error stop;
# the nobw log exists only for the portable generator (results/gpu_tests)
def zero0_rows(path):
    o = {}
    for ln in open(path, encoding="utf-8"):
        m = re.match(r"(zero0_(real|pair)_\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", ln)
        if m:
            o[m.group(1)] = (m.group(2), *(int(x) for x in m.groups()[2:]))
    return o


_z64 = zero0_rows(cpath("raw/test_ea_rigor_bit_sweeps64.txt"))
_znb = zero0_rows(os.path.join(ROOT, "results", "gpu_tests", "ea_rigor_sweeps64_nobw.txt"))
_sum = lambda d, kind, i: sum(v[i] for k, v in d.items() if v[0] == kind)
N["rigZeroRealCount"] = c(_sum(_z64, "real", 1))
N["rigZeroRealAccNobw"] = c(_sum(_znb, "real", 2))
N["rigZeroRealAccSixtyFour"] = c(_sum(_z64, "real", 2))
N["rigZeroPairCount"] = c(_sum(_z64, "pair", 1))
N["rigZeroPairAccSixtyFour"] = c(_sum(_z64, "pair", 2))
N["rigZeroPairTwoSixtyFour"] = c(_sum(_z64, "pair", 4))
for (cert, rej), nm in zip(d64["pert"], ("A", "B", "C", "D", "E")):
    N["rigPert" + nm] = c(rej)
N["rigDneg"] = c(d64["dneg"])
for v, nm in zip(d64["rpert"], ("A", "B", "C", "D")):
    N["rigRpert" + nm] = c(v)

# --- counts of the GPU host-interface test programs (A100), for a validation table -------------------
_t = open(os.path.join(ROOT, "results", "a100_host", "raw", "gpu_tests_hostapi.txt"), encoding="utf-8").read().splitlines()
_chk = [int(m.group(1)) for ln in _t for m in [re.match(r"(?:test_\w+: )?(\d+) checks", ln)] if m]
# order in the log: launch plan, global path (forced), global path (large), multi-device, EA, pipeline, hybrid
assert len(_chk) == 7, _chk
N["valGlobal"] = c(_chk[1] + _chk[2])
N["valMulti"] = c(_chk[3])
N["valEa"] = c(_chk[4])
N["valPipeline"] = c(_chk[5])
N["valHybrid"] = c(_chk[6])

# --- balancing: serial visits against parallel rounds (scripts/count_balancing_rounds.cpp) ----------------------------
for ln in open(os.path.join(ROOT, "results", "balancing_rounds.txt"), encoding="utf-8"):
    m = re.match(r"n=(\d+) .*serial visits ([\d.]+), mean parallel rounds ([\d.]+)", ln)
    if m and m.group(1) == "80":
        N["balSerialSteps"] = "%d" % round(float(m.group(2)), -1)
        N["balParallelRounds"] = "%d" % round(float(m.group(3)), -1)

# --- Tines table (same program times the port and Tines) -------------------------------------------
NAMES = {"power_kundur": "Kundur two-area", "power_ieee14": "IEEE 14-bus", "power_ieee39fix": "IEEE 39-bus (repaired)",
         "combustion_gri30": "GRI-Mech 3.0 Jacobians"}


def tines_table(csvpath, out, thr):
    rows = list(csv.DictReader(open(csvpath, encoding="utf-8")))
    lines = ["% generated by derive_numbers.py from " + os.path.relpath(csvpath, ROOT).replace(os.sep, "/"),
             r"\begin{tabular}{@{}l r r r r r r@{}}", r"\toprule",
             (r"family & $n$ & Schur failures & port, %d thr. & Tines, %d thr. & Tines/port & Tines/port, 1 thr. \\" % (thr, thr)),
             r" & & of Tines & \multicolumn{2}{c}{\si{\micro\second} per matrix} & & \\", r"\midrule"]
    for r in rows:
        ta, pa = float(r["us_tines_all"]), float(r["us_port_all"])
        t1, p1 = float(r["us_tines_1"]), float(r["us_port_1"])
        lines.append("%s & %s & %s & %s & %s & %.2f & %.2f " % (NAMES[r["family"]], r["n"], r["tines_not_converged"],
                     "{:,.1f}".format(pa).replace(",", "{,}"), "{:,.1f}".format(ta).replace(",", "{,}"), ta / pa, t1 / p1) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")


tines_table(os.path.join(C, "families", "tines.csv"), os.path.join(DERIVED, "tables", "tines.tex"), 12)
tines_table(os.path.join(ROOT, "results", "families", "tines.csv"), os.path.join(DERIVED, "tables", "rtx", "tines.tex"), 20)

# convergence survey at larger orders (desktop, scripts/run_survey.ps1 -Large): n = 200, 300, 400
_sl = {"trials": 0, "fail": 0, "nonfin": 0, "pipe": 0, "dgeev": 0, "per": set(), "cells": 0}
for _n in (200, 300, 400):
    for r in csv.DictReader(open(os.path.join(ROOT, "results", "survey", "survey_n%d.csv" % _n), encoding="utf-8")):
        _sl["trials"] += int(r["trials"]); _sl["fail"] += int(r["port_info_nonzero"]); _sl["nonfin"] += int(r["nonfinite_output"])
        _sl["pipe"] += int(r["port_ne_pipeline"]); _sl["dgeev"] += int(r["dgeev_info_nonzero"])
        _sl["per"].add(int(r["trials"])); _sl["cells"] += 1
N["surveyLargeTrials"] = c(_sl["trials"])
N["surveyLargeFailures"] = c(_sl["fail"] + _sl["nonfin"])
N["surveyLargePipelineDiff"] = c(_sl["pipe"])
N["surveyLargeDgeevFail"] = c(_sl["dgeev"])
N["surveyLargePerFamily"] = c(max(_sl["per"]))
N["surveyLargeBound"] = "\\num{%.1e}" % (1 - 0.05 ** (1.0 / _sl["trials"]))

# FTZ/DAZ experiment of the CPU port (tests/validation/fpenv_experiment.cpp, desktop)
_fz = open(os.path.join(ROOT, "results", "fpenv", "ftz_daz_experiment.txt"), encoding="utf-8").read()
_m = re.search(r"^TOTAL\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", _fz, re.M)
_fzt = [int(x) for x in _m.groups()]
N["fpenvCases"], N["fpenvSubIn"], N["fpenvTouched"] = c(_fzt[0]), c(_fzt[1]), c(_fzt[2])
N["fpenvChanged"], N["fpenvChangedFtz"], N["fpenvChangedDaz"], N["fpenvChangedUntouched"] = (c(x) for x in _fzt[3:])
N["fpenvFamiliesChanged"] = c(sum(1 for ln in _fz.splitlines()
                                  if re.match(r"^\S+\s+\d+\s+\d+\s+\d+\s+[1-9]\d*\s", ln) and not ln.startswith("TOTAL")))

with open(os.path.join(DERIVED, "numbers_derived.tex"), "w", encoding="utf-8") as fh:
    fh.write("% generated by derive_numbers.py from numbers.tex and results/a100_full; do not edit\n")
    for k in sorted(N):
        fh.write("\\newcommand{\\%s}{%s}\n" % (k, N[k]))
print(len(N), "macros")
