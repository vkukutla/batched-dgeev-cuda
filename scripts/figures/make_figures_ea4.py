"""Tables and macros that exist only for the cloud platform: thread scaling of the CPU solvers on the VM's server CPU
(results/<cloud>/raw/cpu_scaling.csv), the same-algorithm Fortran baseline with one copy per core / per hardware thread
(results/<cloud>/dense_validation/baseline_all*), and the second (many-core) CPU VM if its results exist
(results/<MF_CPU2>/raw/cpu_scaling.csv). Called from make_figures_ea2.build_rest."""
import csv
import glob
import os
import statistics

from make_figures_ea import LOCAL_RES, PLAT, RES, num, rd, write_table


def _words(s):
    from make_figures_ea2 import words
    return words(s)


def cpu_scaling_table(N):
    for tag, name in ((None, "cpu_scaling"), (os.environ.get("MF_CPU2", "cpu_n2"), "cpu_scaling_manycore")):
        p = os.path.join(RES if tag is None else os.path.join(LOCAL_RES, tag), "raw", "cpu_scaling.csv")
        if not os.path.exists(p) or (tag is not None and PLAT != "cloud"):
            continue
        rows = list(csv.DictReader(open(p)))
        by = {}
        for r in rows:
            by[(r["impl"], int(r["threads"]))] = float(r["us_per_matrix"])
        thr = sorted({k[1] for k in by})
        out = []
        for t in thr:
            ours, ref, ob = by.get(("ours", t)), by.get(("ref", t)), by.get(("openblas", t))
            cells = [str(t)]
            for v in (ours, ref, ob):
                cells.append(num(v) if v else "--")
            if ours and by.get(("ours", 1)):
                sp = by[("ours", 1)] / ours
                cells += ["%.1f" % sp, "%.2f" % (sp / t)]
            else:
                cells += ["--", "--"]
            out.append(cells)
        write_table(name, [r"threads & ours & reference LAPACK & OpenBLAS & speed-up (ours) & efficiency (ours) \\",
                           r" & \multicolumn{3}{c}{\si{\micro\second} per matrix, $n=80$, DPR1} & vs 1 thread & \\"],
                    out, "@{}r rrr rr@{}")
        key = "cpuScale" if tag is None else "cpuScaleMany"
        tmax = thr[-1]
        if by.get(("ours", 1)) and by.get(("ours", tmax)):
            N[key + "Max"] = str(tmax)
            N[key + "Speedup"] = "%.1f" % (by[("ours", 1)] / by[("ours", tmax)])
            N[key + "Efficiency"] = "%.2f" % (by[("ours", 1)] / by[("ours", tmax)] / tmax)
            N[key + "OursAllUs"] = num(by[("ours", tmax)])


def baseline_allcores(N):
    d = os.path.join(RES, "dense_validation")
    single = {}
    for gen in ("random_normal", "dpr1_lin_s1_d1"):
        for r in rd(os.path.join("dense_validation", "baseline_repeat_%s.csv" % gen)) or rd(os.path.join("dense_validation", "baseline_%s.csv" % gen)):
            single[(gen, int(r["n"]), r["variant"])] = r["us_per_matrix_median"]
    out = []
    for mode in ("cores", "threads"):
        for gen, gl in (("dpr1_lin_s1_d1", "DPR1"), ("random_normal", "random")):
            files = sorted(glob.glob(os.path.join(d, "baseline_all%s_%s_cpu*.csv" % (mode, gen))))
            if not files:
                continue
            agg = {}
            for f in files:
                for r in csv.DictReader(open(f)):
                    agg.setdefault((int(r["n"]), r["variant"]), []).append(float(r["us_per_matrix_median"]))
            for n in sorted({k[0] for k in agg}):
                row = [gl, "%d %s" % (len(files), mode), str(n)]
                for v in ("port", "fpipe", "fdgeev"):
                    t = statistics.median(agg[(n, v)])
                    t1 = single.get((gen, n, v))
                    row.append(num(t, 0) + (" (%.2f)" % (t / t1) if t1 else ""))
                    if v == "port":
                        thr_all = len(files) / t  # matrices per microsecond over all copies
                        if t1:
                            N["baselineAll" + _words(mode.capitalize()) + _words(gl) + _words(str(n)) + "Throughput"] = "%.1f" % (thr_all * t1)
                out.append(row)
    if out:
        write_table("dense_baseline_cores",
                    [r"matrices & copies & $n$ & port & Fortran pipeline & \texttt{DGEEV} \\",
                     r" & & & \multicolumn{3}{c}{\si{\micro\second} per matrix, all copies running (ratio to one copy alone)} \\"],
                    out, "@{}l l r r r r@{}")


def build(N):
    cpu_scaling_table(N)
    baseline_allcores(N)
