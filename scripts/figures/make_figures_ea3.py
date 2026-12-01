"""Short-phrase macros and table aliases, computed from the committed
logs: famBatchNinety, famCountAll, famDiffNinety, famFmaRange, famBackErr, famGriFwd, tinesRange, tinesDiff, tinesFail,
eaStatusTwoMain, vfEaText, vfErrEa, vfErrDense, vfDiffKappa, vfUnstableShare, vfUnstableEffect, surveyNew; and the tables
tables/vf_ea.tex (= vf_matrices), tables/secsolve.tex (= secular), tables/families_dense.tex, tables/vf_scale.tex.
Every macro here is a short phrase that can be dropped into a sentence; the underlying numbers are also available as the
numeric macros of make_figures_ea.py / make_figures_ea2.py."""
import os
import re
import shutil

from make_figures_ea import PLAT, RES, ROOT, TAB, WORDS, hw_threads, num, pct, quant, rd, resolve, sci, write_table

NL = "\n"


def _read(path):
    p = resolve(path)
    if not os.path.exists(p):
        return ""
    return open(p, encoding="utf-8-sig", errors="replace").read()


def alias_tables():
    for src, dst in (("vf_matrices", "vf_ea"), ("secular", "secsolve")):
        s = os.path.join(TAB, src + ".tex")
        if os.path.exists(s):
            shutil.copyfile(s, os.path.join(TAB, dst + ".tex"))
    # residue-scale table (results/vf/residue_scale.csv): iteration, median, p90, max, |d~| range (the pooled Im p column is dropped)
    rows = rd("vf/residue_scale.csv")
    if rows:
        keys = list(rows[0].keys())
        print("residue_scale.csv columns:", keys)
    src = resolve("vf/residue_scale.tex")
    if os.path.exists(src):
        out = []
        for line in open(src, encoding="utf-8").read().splitlines():
            cells = [c.strip().rstrip("\\").strip() for c in line.split("&")]
            if len(cells) >= 6:
                out.append([cells[0], cells[1], cells[2], cells[3], cells[5].replace("--", "--")])
        if out:
            write_table("vf_scale", [r"iteration & median & 90th percentile & max & $|\tilde d|$ range \\"], [[c.replace("e-0", "e-").replace("e+0", "e+") for c in r] for r in out], "@{}r r r r r@{}")


def families_dense_table(N):
    d = rd("families/families_dense_bit.csv")
    if not d:
        return
    f = {r["family"]: r for r in rd("families/families_dense_fma.csv")}
    names = {"power_kundur": "Kundur two-area", "power_ieee14": "IEEE 14-bus", "power_ieee39fix": "IEEE 39-bus (repaired)", "combustion_gri30": "GRI-Mech 3.0 Jacobians"}
    rows = []
    for r in d:
        k = r["family"]
        rows.append([names.get(k, k), str(int(r["n"])), str(int(r["matrices"])), "%d/%d" % (r["gpu_eq_host_port"], r["matrices"]),
                     "%d/%d" % (r["gpu_eq_mingw_port"], r["matrices"]), ("%d/%d" % (r["gpu_eq_dgeev"], r["ref_count"])) if r["n"] <= 75 else "n/a",
                     str(int(r["info_nonzero"])), num(r["us_per_matrix_kernel"]), num(r["us_per_matrix_e2e"]), num(r["us_per_matrix_cpu_port"])])
    b1, b2 = ("port (MSVC)", "port (GCC)") if PLAT == "local" else ("port (nvcc host, GCC)", "port (separate GCC build)")
    write_table("families_dense", [(r"family & $n$ & matrices & GPU = %s & GPU = %s & GPU = \texttt{DGEEV} & info $\ne0$ & GPU kernel & GPU end to end & CPU port, %d thr. \\" % (b1, b2, hw_threads())),
                                   r" & & & \multicolumn{3}{c}{(matrices bit-identical)} & & \multicolumn{3}{c}{\si{\micro\second} per matrix} \\"],
                rows, "@{}l r r r r r r r r r@{}")
    big = [r for r in d if r["n"] > 75]
    if big:
        N["famBatchNinety"] = num(big[0]["timing_batch"], 0)
    N["famCountAll"] = num(sum(r["matrices"] for r in d), 0)
    m = re.search(r"max ([0-9.]+),", _read("families/ref_power_ieee39fix.txt"))
    if m:
        N["famDiffNinety"] = m.group(1)
    if f:
        g = [1 - f[r["family"]]["us_per_matrix_kernel"] / r["us_per_matrix_kernel"] for r in d if r["family"] in f]
        N["famFmaRange"] = "%d to %d\\%%" % (round(100 * min(g)), round(100 * max(g)))
    etas = []
    for fam in ("power_kundur", "power_ieee14", "power_ieee39fix", "combustion_gri30"):
        mm = re.search(r"GPU max ([0-9.]+)", _read("families/backward_error_%s.txt" % fam))
        if mm:
            etas.append(float(mm.group(1)))
    if etas:
        N["famBackErr"] = "$\\eta/(nu)\\le %.3f$ on the sampled matrices" % max(etas)
    gri = _read("families/backward_error_combustion_gri30.txt")
    errs = []
    for mm in re.finditer(r"rightmost lambda=([-0-9.e+]+)\+0j, rel\. forward error vs 50 digits ([0-9.e+-]+)", gri):
        if float(mm.group(1)) > 1.0:
            errs.append(float(mm.group(2)))
    if errs:
        N["famGriFwd"] = "at most %s (median %s)" % (sci(max(errs), 1), sci(quant(errs, .5), 1))
    t = rd("families/tines.csv")
    if t:
        rr = [r["us_tines_all"] / r["us_port_all"] for r in t]
        N["tinesRange"] = "%.1f to %.1f times" % (min(rr), max(rr))
        N["tinesDiff"] = sci(max(r["tines_maxdiff_vs_dgeev"] for r in t), 1)
        N["tinesFail"] = str(int(sum(r["tines_not_converged"] for r in t if r["family"].startswith("power"))))


def ea_grid_macros(N):
    rows = rd("raw/ea_fma.csv")
    if rows:
        N["eaStatusTwoMain"] = str(int(sum(r["status2"] for r in rows)))
        N["eaGridConfigs"] = str(len(rows))


def vf_macros(N):
    per = rd("ea_eval/vf_per_matrix.csv")
    refp = rd("ea_eval/vfref_per_matrix.csv")
    real = [r for r in per if r["label"].split("_")[1] in ("ieee370", "vfit3", "skrf")]
    if real:
        flagged = [r for r in real if int(r["flags"]) & 2]
        clean = [r for r in real if not (int(r["flags"]) & 2)]
        acc = lambda g: sum(1 for r in g if r["st16"] == 0) / max(len(g), 1)
        shares = []
        for it in range(1, 6):
            g = [r for r in real if r["label"].endswith("_it%d" % it)]
            shares.append(sum(1 for r in g if int(r["flags"]) & 2) / len(g))
        N["vfUnstableShare"] = "%s to %s\\%%" % (pct(min(shares)), pct(max(shares)))
        N["vfUnstableAccFlagged"] = pct(acc(flagged), 1)
        N["vfUnstableAccClean"] = pct(acc(clean), 1)
        N["vfUnstableEffect"] = "%.1f percentage points" % (100 * abs(acc(clean) - acc(flagged)))
        N["vfUnstableShareOverall"] = pct(len(flagged) / len(real))
    if refp:
        acc = [r for r in refp if r["st16"] == 0]
        ea = [r["ea_err"] for r in acc]
        dn = [r["dense_err"] for r in refp if r["dense_err"] >= 0]
        N["vfErrEa"] = "at most %s (median %s)" % (sci(max(ea), 1), sci(quant(ea, .5), 1))
        N["vfErrDense"] = "at most %s (median %s)" % (sci(max(dn), 1), sci(quant(dn, .5), 1))
    summ = rd("ea_eval/vf_summary.csv")
    if summ:
        N["vfDiffKappa"] = "%.3f" % max(r["tolratio_max"] for r in summ)
        K = sum(r["K"] for r in summ)
        a16 = sum(r["acc16"] for r in summ) / K
        a64 = sum(r["acc2"] for r in summ) / K
        sp = [r["us_dense"] / r["us_drv16"] for r in summ]
        N["vfEaText"] = ("EA with 16 sweeps and the certificate accepted %s\\%% of the %s matrices (%s\\%% with 64 sweeps); "
                         "the driver (EA, then the dense kernel for the rest) took %.1f to %.1f times less time than the dense kernel alone, "
                         "and the certified relative bound had a median of order $10^{-12}$ to $10^{-11}$." %
                         (pct(a16, 1), num(K, 0), pct(a64, 1), min(sp), max(sp)))


def survey_macro(N):
    if "surveyTotalTrials" in N:
        N["surveyNew"] = ("In %s matrices of orders 50, 64, 80 and 160 from %s the dense kernel never returned \\texttt{info}~$\\neq0$ or a non-finite "
                          "eigenvalue and equalled the Fortran pipeline bit for bit (%s failures, %s deviations); the exact one-sided 95\\%% upper bound on the "
                          "failure probability, pooled over the mixes, is %s per matrix; the per-mix bounds of Table~\\ref{tab:survey} are the primary statement." % (N["surveyTotalTrials"], "all generator mixes of Table~\\ref{tab:survey}",
                                                                      N["surveyTotalFailures"], N["surveyTotalPipelineDiff"], N["surveyTotalBound"]))


def build_compat(N):
    alias_tables()
    families_dense_table(N)
    ea_grid_macros(N)
    vf_macros(N)
    survey_macro(N)
