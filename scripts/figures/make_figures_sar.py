"""Vendor GPU baselines, Tines on the GPU and the cost of the host fallback (the vendor-baseline runs,
label "sar"), from the A100 session of scripts/cloud/sar_stages.sh.

Run alone:  python scripts/figures/make_figures_sar.py        (MF_SAR = directory under results/, default a100_sar)

Inputs (results/<MF_SAR>/sar/, written by the cloud stages; nothing is re-measured):
  vendor_synth.csv        bench_vendor_gpu: our kernel (kernel only, end to end), cusolverDnXgeev on S = 1, 4, 8, 16 streams
                          (one host thread per stream: issue "threads"; one thread for all: "serial"), XsyevBatched on the
                          symmetric part (A + A^T)/2; n = 32, 80, 160, random and DPR1 matrices
  vendor_synth.txt        the log of the same run (cuSOLVER status of the failed rows)
  vendor_families.csv     the same (ours, Xgeev) on the power-system, combustion and VF families; vendor_families.txt its log
  magma_synth.csv, magma_families.csv   magma_dgeev(MagmaNoVec, MagmaNoVec) in a loop, OpenBLAS threads = all cores
  tines_gpu.csv           bench_tines_gpu: Tines' Hessenberg + Schur on the GPU, team path and device-driver path
  tines_gpu_ours.csv      our kernel on the same matrices and batch sizes as tines_gpu.csv
  fallback.csv            bench_fallback: 14,400 x n = 80 with a fraction of non-convergent hard7 matrices, host DGEEV fallback
  tines_gpu_versions.txt, magma_version.txt, machine_cusolver.txt   versions (text macros)

Outputs:
  results/derived/numbers_sar.tex          macros (letters only, prefix "sar")
  results/derived/tables/vendor_gpu.tex    n x generator: ours, Xgeev 1 stream / best S, MAGMA, XsyevBatched (dagger: different problem)
  results/derived/tables/vendor_families.tex   per application family: ours, Xgeev 1 / best S, MAGMA, Xgeev best / ours
  results/derived/tables/tines_gpu.tex     per family: ours, Tines team / device path, non-converged (team), max diff vs DGEEV (team)
  results/derived/tables/fallback.tex      per fraction of failing matrices: failures, kernel, pipelined, fallback 1 / T threads, totals

Xgeev "best S" is the fastest of S = 4, 8, 16 with one host thread per stream. A row whose pass failed (cuSOLVER error) has
us_per_matrix = nan in the CSV; it is shown as "--" and listed in \\sarXgeevFailedRows.
"""
import csv
import math
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DERIVED = os.path.join(ROOT, "results", "derived")  # generated tables and number macros (gitignored)
TAG = os.environ.get("MF_SAR", "a100_sar")
SAR = os.path.join(ROOT, "results", TAG, "sar")
TAB = os.path.join(DERIVED, "tables")
NL = "\n"
N = {}
MISSING = []

GENS = (("dpr1", "DPR1", "Dpr"), ("random", "random", "Random"))
NS = ((32, "ThirtyTwo"), (80, "Eighty"), (160, "OneSixty"))
FAMS = (("power_kundur", "Kundur two-area", "Kundur"), ("power_ieee14", "IEEE 14-bus", "IeeeFourteen"),
        ("power_ieee39fix", "IEEE 39-bus (repaired)", "IeeeThirtyNine"), ("combustion_gri30", "GRI-Mech 3.0 Jacobians", "Gri"),
        ("vf_ieee370", "VF, IEEE P370", "VfIeee"), ("vf_vfit3", "VF, VFIT3", "VfVfit"), ("vf_skrf", "VF, scikit-rf", "VfSkrf"),
        ("vf_synth", "VF, synthetic network", "VfSynth"))
FAMNAME = {k: v for k, v, _ in FAMS}
STATUS = {"1": "CUSOLVER\\_STATUS\\_NOT\\_INITIALIZED", "2": "CUSOLVER\\_STATUS\\_ALLOC\\_FAILED",
          "3": "CUSOLVER\\_STATUS\\_INVALID\\_VALUE", "6": "CUSOLVER\\_STATUS\\_EXECUTION\\_FAILED",
          "7": "CUSOLVER\\_STATUS\\_INTERNAL\\_ERROR"}


def path(name):
    p = os.path.join(SAR, name)
    if not os.path.exists(p):
        MISSING.append(name)
    return p


def rd(name):
    p = path(name)
    return list(csv.DictReader(open(p, encoding="utf-8"))) if os.path.exists(p) else []


def fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def isnan(x):
    return x != x


def thou(s):
    return s.replace(",", "{,}")


def us(x):
    """microseconds per matrix: 3 significant digits, thousands separated."""
    if isnan(x):
        return "--"
    if x < 10:
        return "%.2f" % x
    if x < 100:
        return "%.1f" % x
    return thou("{:,.0f}".format(x))


def ms(x):
    if isnan(x):
        return "--"
    if x == 0:
        return "0"
    if x < 10:
        return "%.2f" % x
    return thou("{:,.1f}".format(x)) if x < 1000 else thou("{:,.0f}".format(x))


def ratio(x):
    if isnan(x):
        return "--"
    if x >= 100:
        return thou("{:,.0f}".format(x))
    if x >= 10:
        return "%.0f" % x
    return "%.1f" % x


def pct(x):
    return "--" if isnan(x) else "%.0f" % x


def rng(vals, f=ratio):
    v = [x for x in vals if not isnan(x)]
    return (f(min(v)), f(max(v))) if v else ("--", "--")


def sci(x):
    if isnan(x):
        return "--"
    if x == 0:
        return "0"
    return r"\num{%.1e}" % x


def table(name, header, rows, spec):
    os.makedirs(TAB, exist_ok=True)
    with open(os.path.join(TAB, name + ".tex"), "w", encoding="utf-8") as f:
        f.write("%% generated by make_figures_sar.py from results/%s/sar; do not edit" % TAG + NL)
        f.write(r"\begin{tabular}{" + spec + "}" + NL + r"\toprule" + NL)
        for h in header:
            f.write(h + NL)
        f.write(r"\midrule" + NL)
        for r in rows:
            f.write((r if isinstance(r, str) else " & ".join(r) + r" \\") + NL)
        f.write(r"\bottomrule" + NL + r"\end{tabular}" + NL)


def tt(s):
    return r"\texttt{%s}" % s.replace("_", r"\_")


# ----------------------------------------------------------------------------------------------------------------------
def pick(rows, source, solver, streams=None, issue=None):
    for r in rows:
        if r["source"] == source and r["solver"] == solver and (streams is None or int(r["streams"]) == streams) \
                and (issue is None or r["issue"] == issue):
            return fl(r["us_per_matrix"])
    return math.nan


def best_threads(rows, source):
    """fastest Xgeev with S in 4, 8, 16 and one host thread per stream: (us, S); (nan, 0) if every such row failed."""
    c = [(fl(r["us_per_matrix"]), int(r["streams"])) for r in rows
         if r["source"] == source and r["solver"] == "xgeev" and r["issue"] == "threads" and int(r["streams"]) > 1]
    c = [x for x in c if not isnan(x[0])]
    return min(c) if c else (math.nan, 0)


def failed_rows(rows, label):
    out = []
    for r in rows:
        if r["solver"] == "xgeev" and isnan(fl(r["us_per_matrix"])):
            out.append((label(r), int(r["streams"]), r["issue"]))
    return out


def log_status(name):
    p = path(name)
    if not os.path.exists(p):
        return set()
    return set(re.findall(r"cuSOLVER error (\d+) in cusolverDnXgeev", open(p, encoding="utf-8", errors="replace").read()))


def vendor_synth():
    v = rd("vendor_synth.csv")
    mg = rd("magma_synth.csv")
    rows, gains, serial = [], [], []
    for n, nw in NS:
        for g, gname, gm in GENS:
            src = [r for r in v if r["source"] == g and int(r["n"]) == n]
            mgs = [r for r in mg if r["source"] == g and int(r["n"]) == n]
            ok = pick(src, g, "ours_kernel")
            e2e = pick(src, g, "ours_e2e")
            x1 = pick(src, g, "xgeev", 1, "threads")
            xb, sb = best_threads(src, g)
            mag = pick(mgs, g, "magma_dgeev")
            sy = pick(src, g, "syevbatched")
            if not isnan(xb):
                gains.append(x1 / xb)
            for s in (4, 8, 16):
                serial.append(x1 / pick(src, g, "xgeev", s, "serial"))
            rows.append([str(n), gname, us(ok), us(e2e), us(x1), us(xb), "--" if not sb else str(sb), us(mag), us(sy)])
            if n == 80:
                N["sarXgeevOneOverOurs" + gm + nw] = ratio(x1 / ok)
                N["sarXgeevBestOverOurs" + gm + nw] = ratio(xb / ok)
                N["sarXgeevBestStreams" + gm + nw] = str(sb)
                N["sarMagmaOverOurs" + gm + nw] = ratio(mag / ok)
                N["sarOursOverSyev" + gm + nw] = ratio(ok / sy)
                N["sarOursKernel" + gm + nw] = us(ok)
                N["sarXgeevOne" + gm + nw] = us(x1)
                N["sarXgeevBest" + gm + nw] = us(xb)
                N["sarMagma" + gm + nw] = us(mag)
                N["sarSyev" + gm + nw] = us(sy)
    N["sarStreamGainMin"], N["sarStreamGainMax"] = rng(gains)
    N["sarSerialGainMin"], N["sarSerialGainMax"] = rng(serial, lambda x: "%.2f" % x)
    table("vendor_gpu",
          [r"$n$ & matrices & \multicolumn{2}{c}{this work} & \multicolumn{3}{c}{\texttt{cusolverDnXgeev}, one matrix per call}"
           r" & MAGMA & \texttt{Xsyev}- \\",
           r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}",
           r" & & kernel & end to end & 1 stream & best $S$ & $S$ & \texttt{dgeev} loop & \texttt{Batched}$^\dagger$ \\"],
          rows, "@{}r l rr rrr r r@{}")
    return v


def vendor_families():
    v = rd("vendor_families.csv")
    mg = rd("magma_families.csv")
    rows, rb, r1, rm, gains = [], [], [], [], []
    for key, name, mac in FAMS:
        src = [r for r in v if r["source"] == key]
        if not src:
            continue
        n = src[0]["n"]
        ok = pick(src, key, "ours_kernel")
        x1 = pick(src, key, "xgeev", 1, "threads")
        xb, sb = best_threads(src, key)
        mag = pick(mg, key, "magma_dgeev")
        rows.append([name, n, us(ok), us(x1), us(xb), "--" if not sb else str(sb), us(mag), ratio(xb / ok)])
        rb.append(xb / ok)
        r1.append(x1 / ok)
        rm.append(mag / ok)
        if not isnan(xb):
            gains.append(x1 / xb)
        N["sarFamXgeevBestOverOurs" + mac] = ratio(xb / ok)
    N["sarFamXgeevBestOverOursMin"], N["sarFamXgeevBestOverOursMax"] = rng(rb)
    N["sarFamXgeevOneOverOursMin"], N["sarFamXgeevOneOverOursMax"] = rng(r1)
    N["sarFamMagmaOverOursMin"], N["sarFamMagmaOverOursMax"] = rng(rm)
    N["sarFamStreamGainMin"], N["sarFamStreamGainMax"] = rng(gains)
    table("vendor_families",
          [r"family & $n$ & this work & \multicolumn{3}{c}{\texttt{cusolverDnXgeev}} & MAGMA & Xgeev best \\",
           r"\cmidrule(lr){4-6}",
           r" & & kernel & 1 stream & best $S$ & $S$ & \texttt{dgeev} loop & / this work \\"],
          rows, "@{}l r r rrr r r@{}")
    return v


def failures(vs, vf):
    fr = failed_rows(vs, lambda r: "%s, $n=%s$" % ("DPR1" if r["source"] == "dpr1" else r["source"], r["n"]))
    fr += failed_rows(vf, lambda r: FAMNAME.get(r["source"], r["source"]))
    groups = {}
    for lab, s, issue in fr:
        groups.setdefault((lab, issue), []).append(s)
    parts = ["%s ($S=%s$%s)" % (lab, ",".join(str(s) for s in sorted(ss)), ", one thread per stream" if issue == "threads" else ", one thread")
             for (lab, issue), ss in groups.items()]
    N["sarXgeevFailedRows"] = "; ".join(parts) if parts else "none"
    N["sarXgeevFailedCount"] = str(len(fr))
    st = sorted(log_status("vendor_synth.txt") | log_status("vendor_families.txt"))
    N["sarXgeevFailedStatus"] = ", ".join("%s (\\texttt{%s})" % (s, STATUS.get(s, "?")) for s in st) if st else "none"


def tines():
    t = rd("tines_gpu.csv")
    o = rd("tines_gpu_ours.csv")
    rows, team, dev, nc = [], [], [], 0
    for key, name, mac in FAMS[:4]:
        tt_ = [r for r in t if r["family"] == key and r["path"] == "team"]
        td = [r for r in t if r["family"] == key and r["path"] == "device"]
        ok = pick(o, key, "ours_kernel")
        if not tt_:
            continue
        a, b = fl(tt_[0]["us_per_matrix"]), fl(td[0]["us_per_matrix"]) if td else math.nan
        k = int(tt_[0]["not_converged"])
        nc += k
        team.append(a / ok)
        dev.append(b / ok)
        rows.append([name, tt_[0]["n"], thou("{:,}".format(int(tt_[0]["matrices"]))), us(ok), us(a), us(b), ratio(a / ok), str(k),
                     sci(fl(tt_[0]["maxdiff_vs_dgeev"]))])
        N["sarTinesNotConv" + mac] = str(k)
        N["sarTinesOverOurs" + mac] = ratio(a / ok)
    N["sarTinesOverOursMin"], N["sarTinesOverOursMax"] = rng(team)
    N["sarTinesDeviceOverOursMin"], N["sarTinesDeviceOverOursMax"] = rng(dev)
    N["sarTinesNotConvTotal"] = str(nc)
    table("tines_gpu",
          [r"family & $n$ & matrices & this work & \multicolumn{2}{c}{Tines on the GPU} & Tines team & Schur not & max.\ diff. \\",
           r"\cmidrule(lr){5-6}",
           r" & & & kernel & team & device & / this work & converged & vs.\ \texttt{DGEEV} \\"],
          rows, "@{}l r r r rr r r r@{}")


def fallback():
    f = rd("fallback.csv")
    ref = [r for r in f if "reference" in r["lapack"]]
    ob = [r for r in f if "openblas" in r["lapack"].lower()]
    rows = []
    thr = ref[0]["threads"] if ref else "?"
    for g, gname, gm in GENS:
        rr = sorted([r for r in ref if r["gen"] == g], key=lambda r: fl(r["fraction"]))
        if not rr:
            continue
        if rows:
            rows.append(r"\midrule")
        base = rr[0]
        for r in rr:
            fr = fl(r["fraction"]) * 100
            rows.append([gname, ("%g" % fr) + r"\,\%", r["failed"], ms(fl(r["ms_kernel"])), ms(fl(r["ms_gpu_pipe"])), ms(fl(r["ms_fb_1"])),
                         ms(fl(r["ms_fb_T"])), ms(fl(r["ms_total_pipe_T"])), "--" if int(r["failed"]) == 0 else us(fl(r["us_per_failed_fb_1"])),
                         ms(fl(r["ms_overlap_T"]))])
        top = rr[-1]
        N["sarFbUsPerFailed" + gm] = us(fl(top["us_per_failed_fb_1"]))
        N["sarFbTotalSlowdown" + gm] = pct(100 * (fl(top["ms_total_pipe_T"]) / fl(base["ms_total_pipe_T"]) - 1))
        N["sarFbKernelSlowdown" + gm] = pct(100 * (fl(top["ms_kernel"]) / fl(base["ms_kernel"]) - 1))
        N["sarFbOverlapVsPipe" + gm] = pct(100 * (fl(top["ms_overlap_T"]) / fl(top["ms_total_pipe_T"]) - 1))
        N["sarFbOverlapVsPipeZero" + gm] = pct(100 * (fl(base["ms_overlap_T"]) / fl(base["ms_total_pipe_T"]) - 1))
        N["sarFbFailedTop" + gm] = top["failed"]
        N["sarFbFractionTop" + gm] = "%g" % (fl(top["fraction"]) * 100)
        N["sarFbBatch"] = thou("{:,}".format(int(top["batch"])))
    if ob:
        top = max(ob, key=lambda r: fl(r["fraction"]))
        N["sarFbUsPerFailedOpenblas"] = us(fl(top["us_per_failed_fb_1"]))
    N["sarFbThreads"] = thr
    N["sarFbBitsOk"] = "yes" if f and all(r["bits_ok"] == "1" for r in f) else "no"
    table("fallback",
          [r"matrices & failing & failures & kernel & pipelined & \multicolumn{2}{c}{host \texttt{DGEEV} fallback} & pipelined & "
           r"\si{\micro\second} per & overlap \\",
           r"\cmidrule(lr){6-7}",
           r" & & & \multicolumn{2}{c}{\si{\milli\second} per batch} & 1 thread & %s threads & + fallback & failure & %s chunks \\" %
           (thr, ref[0]["chunks"] if ref else "?")],
          rows, "@{}l r r rr rr r r r@{}")


def versions():
    m = path("machine_cusolver.txt")
    txt = open(m, encoding="utf-8", errors="replace").read() if os.path.exists(m) else ""
    mm = re.search(r"release (\d+\.\d+)", txt)
    N["sarCudaVersion"] = mm.group(1) if mm else "--"
    vs = rd("vendor_synth.csv")
    N["sarCusolverVersion"] = vs[0]["cusolver"] if vs else "--"
    N["sarGpuName"] = vs[0]["gpu"].replace("NVIDIA ", "") if vs else "--"
    mg = rd("magma_synth.csv")
    N["sarMagmaVersion"] = mg[0]["magma"] if mg else "--"
    p = path("magma_version.txt")
    t = open(p, encoding="utf-8").read() if os.path.exists(p) else ""
    mm = re.search(r"openblasp?-r(\d+\.\d+\.\d+)", t)
    N["sarMagmaOpenblasVersion"] = mm.group(1) if mm else "--"
    p = path("tines_gpu_versions.txt")
    t = open(p, encoding="utf-8").read() if os.path.exists(p) else ""
    mm = re.search(r"Kokkos: (\S+)", t)
    N["sarKokkosVersion"] = mm.group(1) if mm else "--"
    mm = re.search(r"Tines commit: ([0-9a-f]{7})", t)
    N["sarTinesCommit"] = mm.group(1) if mm else "--"
    mm = re.search(r"ARCH: (sm_\d+)", t)
    N["sarTinesArch"] = mm.group(1).replace("_", r"\_") if mm else "--"
    mm = re.search(r"CPU\(s\):\s+(\d+)", txt)
    N["sarHostThreads"] = mm.group(1) if mm else "--"


def _main():
    vs = vendor_synth()
    vf = vendor_families()
    failures(vs, vf)
    tines()
    fallback()
    versions()
    bad = [k for k in N if not re.fullmatch(r"[A-Za-z]+", k)]
    assert not bad, bad
    # no clash with the macros of the other generated files
    other = set()
    for fn in os.listdir(DERIVED):
        if fn.endswith(".tex") and fn != "numbers_sar.tex":
            other |= set(re.findall(r"\\(?:re)?newcommand\{?\\([A-Za-z]+)", open(os.path.join(DERIVED, fn), encoding="utf-8", errors="replace").read()))
    clash = sorted(set(N) & other)
    assert not clash, clash
    with open(os.path.join(DERIVED, "numbers_sar.tex"), "w", encoding="utf-8") as f:
        f.write("%% generated by make_figures_sar.py from results/%s/sar; do not edit\n" % TAG)
        for k in sorted(N):
            f.write("\\newcommand{\\%s}{%s}\n" % (k, N[k]))
    print(len(N), "macros;", "missing inputs: %s" % sorted(set(MISSING)) if MISSING else "all inputs found")


if __name__ == "__main__":
    _main()
