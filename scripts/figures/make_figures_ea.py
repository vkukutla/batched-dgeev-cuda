"""Second half of scripts/figures/make_figures.py: every number, table and figure that comes from the second round of
experiments (VF relocation matrices, new synthetic families, cross-field families, MPSolve secular set, EA CPU build,
robustness survey, dense conditioning). It is executed by make_figures.py (`import make_figures_ea; make_figures_ea.build(...)`)
and can also be run alone (`python scripts/figures/make_figures_ea.py`; macros are then written to results/derived/numbers_ea.tex only).

Inputs (all committed raw logs, listed per table/figure in results/MANIFEST.md):
  results/ea_eval/vf_summary.csv, vf_per_matrix.csv              bench_ea_eval on the VF relocation dumps (FMA build)
  results/ea_eval/vfref_summary.csv, vfref_per_matrix.csv        the same on the 50-digit-reference matrices
  results/ea_eval/vf_summary_bit.csv, vf_summary_bitcheck.csv    --fmad=false build with the single-thread CPU build of the EA code
  results/ea_eval/families_summary.csv                           synthetic families (baseline and new)
  results/secular/*.csv                                          MPSolve secsolve set, EA budgets 16 / 64 / 256, CPU build
  results/survey/*.csv                                           convergence survey per generator mix
  results/dense_validation/dpr1_scatter.csv                      dense error against kappa u
  results/families/*.csv                                         cross-field families (power systems, combustion)
  results/ea_rigor/*                                             adversarial EA tests, cost of the rigorous certificate

Macros written to results/derived/numbers_ea.tex when run alone (merged into numbers.tex by make_figures.py). Names use letters only; a trailing
One..Five is the VF iteration, Real = the three public datasets pooled (IEEE P370, VFIT3, scikit-rf: 141 matrices per
iteration), Synth = the seeded 40-port synthetic network (820 matrices per iteration).
Tables (results/derived/tables/): vf_matrices, vf_matrices_datasets, vf_accuracy, families_new, families_new_n50, ea_cpu, survey,
secular, crossfield, dense_baseline.  Figures (docs/figures/ and docs/img/): vf_acceptance, vf_truth, vf_bound, dpr1_scatter.
The values of every macro are in results/derived/numbers.tex after a run.
"""
import csv
import math
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DERIVED = os.path.join(ROOT, "results", "derived")  # generated tables and number macros (gitignored)
# Platform of this pass (see make_figures.py): MF_PLAT=cloud reads results/<MF_CLOUD> (the Google Cloud A100 VM and its server CPU),
# MF_PLAT=local reads results/ (desktop i7 + RTX 4070 SUPER) and writes results/derived/tables/rtx. Inputs that do not depend on the machine
# (public-data statistics, test logs of the EA certificate) are taken from results/ in either pass.
PLAT = os.environ.get("MF_PLAT", "cloud")
LOCAL_RES = os.path.join(ROOT, "results")
RES = os.path.join(LOCAL_RES, os.environ.get("MF_CLOUD", "a100_full")) if PLAT == "cloud" else LOCAL_RES
TAB = os.path.join(DERIVED, "tables") if PLAT == "cloud" else os.path.join(DERIVED, "tables", "rtx")
SHARED_PREFIXES = ("vf/", "ea_rigor/", "gpu_tests/", "portable_rng/")
MISSING = []


# GPU timing logs that were measured again with the current library (wave-aligned launch plan):
# results/<MF_GPU>/raw/ replaces the file of the same name in the cloud directory (a100_full) when it exists.
GPU_TAG = os.environ.get("MF_GPU", "a100_sweep2")
GPU_RERUN = {"ea_fma.csv", "ea_fma.txt", "ea_nsweep.csv", "ea_nsweep.txt", "gpu_sweep_auto.txt", "gpu_sweep_storage.txt",
             "multigpu_hybrid.txt", "n80_dpr1_bitbuild_gpu.txt", "n80_random_bitbuild_gpu.txt", "n80_dpr1_fma_gpu.txt",
             "n80_random_fma_gpu.txt", "tests.txt", "families_dense_bit.csv", "families_dense_fma.csv"}


def gpu_rerun(path):
    """Path of the rerun version of raw/<name> if the GPU job was repeated, else None."""
    if PLAT != "cloud" or os.path.basename(path) not in GPU_RERUN or not (path.startswith("raw/") or path.startswith("families/")):
        return None
    q = os.path.join(LOCAL_RES, GPU_TAG, path)
    return q if os.path.exists(q) else None


def resolve(path):
    """Absolute path of a results file: the platform's own directory, or results/ for machine-independent inputs."""
    if os.path.isabs(path):
        return path
    q = gpu_rerun(path)
    if q:
        return q
    p = os.path.join(RES, path)
    if not os.path.exists(p) and path.startswith(SHARED_PREFIXES):
        q = os.path.join(LOCAL_RES, path)
        if os.path.exists(q):
            return q
    if not os.path.exists(p):
        MISSING.append(path)
    return p

WORDS = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five"}
NL = "\n"


def rd(path):
    """Rows of a CSV as dicts; numeric strings converted, others kept. Empty list if the file does not exist."""
    p = resolve(path)
    if not os.path.exists(p):
        return []
    rows = []
    with open(p, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            for k, v in list(r.items()):
                if v is None:
                    r[k] = ""
                    continue
                try:
                    r[k] = float(v)
                except ValueError:
                    pass
            rows.append(r)
    return rows


def hw_threads():
    """Hardware threads of the CPU of this platform, from the log of the cross-field benchmark (20 on the desktop)."""
    import re

    p = resolve("families/dense_bit_power_kundur.txt")
    if os.path.exists(p):
        m = re.search(r"host: (\d+) hardware threads", open(p, encoding="utf-8", errors="replace").read())
        if m:
            return int(m.group(1))
    return 20


def quant(v, q):
    v = sorted(x for x in v if x == x)
    if not v:
        return float("nan")
    i = min(len(v) - 1, int(q * (len(v) - 1) + 0.5))
    return v[i]


def sci(x, d=1):
    """LaTeX scientific notation via siunitx \\num: 1.2e-12 -> \\num{1.2e-12}."""
    if x != x:
        return "--"
    if x == 0:
        return "0"
    return r"\num{%.*e}" % (d, x)


def pct(x, d=0):
    return "%.*f" % (d, 100.0 * x)


def num(x, d=1):
    if x != x:
        return "--"
    return f"{x:,.{d}f}".replace(",", "{,}")


def write_table(name, header_lines, rows, spec):
    os.makedirs(TAB, exist_ok=True)
    with open(os.path.join(TAB, name + ".tex"), "w", encoding="utf-8") as f:
        f.write("% generated by make_figures_ea.py" + NL + r"\begin{tabular}{" + spec + "}" + NL + r"\toprule" + NL)
        for h in header_lines:
            f.write(h + NL)
        f.write(r"\midrule" + NL)
        for r in rows:
            f.write((r if isinstance(r, str) else " & ".join(r) + r" \\") + NL)
        f.write(r"\bottomrule" + NL + r"\end{tabular}" + NL)


def build(N, save, plt, C, INK, MUTED):
    """Adds macros to the dict N, writes tables, and saves figures with `save(fig, name)`."""
    vf_tables(N, save, plt, C, INK, MUTED)
    import make_figures_ea2

    make_figures_ea2.build_rest(N, save, plt, C, INK, MUTED)
    return N


def _main():
    import sys

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    C = {"ours": "#2a78d6", "ref": "#52514e", "openblas": "#eb6834", "eigen": "#1baf7a", "gpu": "#6250d6", "s1": "#2a78d6", "s2": "#eb6834", "s3": "#1baf7a"}
    os.makedirs(os.path.join(ROOT, "docs", "figures"), exist_ok=True)

    def _save(fig, name):
        fig.savefig(os.path.join(ROOT, "docs", "figures", name + ".pdf"), bbox_inches="tight")
        plt.close(fig)

    Nn = {}
    build(Nn, _save, plt, C, "#0b0b0b", "#52514e")
    os.makedirs(DERIVED, exist_ok=True)
    with open(os.path.join(DERIVED, "numbers_ea.tex"), "w") as f:
        f.write("% generated by make_figures_ea.py from results/; do not edit\n")
        for k in sorted(Nn):
            f.write("\\newcommand{\\%s}{%s}\n" % (k, Nn[k]))
    print(len(Nn), "macros")


# ------------------------------------------------------------------------------------------------------------------
def vf_tables(N, save, plt, C, INK, MUTED):
    summ = rd("ea_eval/vf_summary.csv")
    per = rd("ea_eval/vf_per_matrix.csv")
    if not summ or not per:
        return
    real = ("ieee370", "vfit3", "skrf")

    def ds_it(label):
        parts = label.split("_")
        return parts[1], int(parts[2][2:])

    S = {ds_it(r["label"]): r for r in summ}
    P = {}
    for r in per:
        P.setdefault(ds_it(r["label"]), []).append(r)

    def pooled(dss, it):
        rows = [r for ds in dss for r in P[(ds, it)]]
        srows = [S[(ds, it)] for ds in dss]
        K = sum(s["K"] for s in srows)
        w = [s["K"] / K for s in srows]
        wavg = lambda key: sum(wi * s[key] for wi, s in zip(w, srows))
        acc16 = sum(1 for r in rows if r["st16"] == 0) / K
        acc64 = sum(1 for r in rows if r["st2"] == 0) / K
        bs = [r["bound16"] for r in rows if r["st16"] == 0]
        sw = [r["sw16"] for r in rows]
        return dict(K=int(K), acc16=acc16, acc64=acc64, sw_med=quant(sw, 0.5), sw_p95=quant(sw, 0.95), b_med=quant(bs, 0.5),
                    b_p95=quant(bs, 0.95), b_max=max(bs), ea=wavg("us_ea16"), dense=wavg("us_dense"), drv=wavg("us_drv16"),
                    ea2=wavg("us_ea2"), drv2=wavg("us_drv2"), st2=sum(1 for r in rows if r["st16"] == 2),
                    dense_nz=sum(int(s["dense_info_nz"]) for s in srows),
                    tolviol=sum(int(s["tol_viol"]) for s in srows), diffmax=max(s["diff_max"] for s in srows),
                    tolr=max(s["tolratio_max"] for s in srows), over8=sum(int(s["diff_over_1e8"]) for s in srows))

    rows_tab = []
    stats = {}
    for grp, dss in (("Real", real), ("Synth", ("synth",))):
        for it in range(1, 6):
            d = pooled(dss, it)
            stats[(grp, it)] = d
            tag = grp + WORDS[it]
            N["vfAcc" + tag] = pct(d["acc16"])
            N["vfAccBudget" + tag] = pct(d["acc64"])
            N["vfFallback" + tag] = pct(1 - d["acc16"])
            N["vfSweepsMed" + tag] = "%.0f" % d["sw_med"]
            N["vfBoundMed" + tag] = sci(d["b_med"])
            N["vfBoundMax" + tag] = sci(d["b_max"])
            N["vfSpeedup" + tag] = "%.1f" % (d["dense"] / d["drv"])
            N["vfEaUs" + tag] = "%.1f" % d["ea"]
            N["vfDenseUs" + tag] = "%.1f" % d["dense"]
            N["vfDriverUs" + tag] = "%.1f" % d["drv"]
        N["vf%sMatrices" % grp] = str(stats[(grp, 1)]["K"])
        rows_tab.append(r"\midrule" if grp == "Synth" else "")
    N["vfRealMatricesTotal"] = str(sum(stats[("Real", it)]["K"] for it in range(1, 6)))
    N["vfSynthMatricesTotal"] = str(sum(stats[("Synth", it)]["K"] for it in range(1, 6)))
    # overall pooled acceptance
    for grp in ("Real", "Synth"):
        K = sum(stats[(grp, it)]["K"] for it in range(1, 6))
        N["vfAccAll" + grp] = pct(sum(stats[(grp, it)]["acc16"] * stats[(grp, it)]["K"] for it in range(1, 6)) / K, 1)
        N["vfAccBudgetAll" + grp] = pct(sum(stats[(grp, it)]["acc64"] * stats[(grp, it)]["K"] for it in range(1, 6)) / K, 1)
    allsp = [stats[(g, it)]["dense"] / stats[(g, it)]["drv"] for g in ("Real", "Synth") for it in range(1, 6)]
    N["vfSpeedupMin"], N["vfSpeedupMax"] = "%.1f" % min(allsp), "%.1f" % max(allsp)
    N["vfEaUsMin"] = "%.1f" % min(stats[k]["ea"] for k in stats)
    N["vfEaUsMax"] = "%.1f" % max(stats[k]["ea"] for k in stats)
    N["vfDenseUsMin"] = "%.0f" % min(stats[k]["dense"] for k in stats)
    N["vfDenseUsMax"] = "%.0f" % max(stats[k]["dense"] for k in stats)
    N["vfStatusTwoTotal"] = str(sum(stats[k]["st2"] for k in stats))
    N["vfDenseInfoTotal"] = str(sum(stats[k]["dense_nz"] for k in stats))
    N["vfTolViolTotal"] = str(sum(stats[k]["tolviol"] for k in stats))
    N["vfDiffMax"] = sci(max(stats[k]["diffmax"] for k in stats))
    N["vfTolRatioMax"] = "%.3f" % max(stats[k]["tolr"] for k in stats)
    N["vfDiffOverEightTotal"] = str(sum(stats[k]["over8"] for k in stats))
    # worst single dataset/iteration
    worst = min(S.items(), key=lambda kv: kv[1]["acc16"] / kv[1]["K"])
    N["vfWorstAccPct"] = pct(worst[1]["acc16"] / worst[1]["K"])
    N["vfWorstAccWhere"] = "%s, iteration %d" % ({"ieee370": "IEEE P370", "vfit3": "VFIT3", "skrf": "scikit-rf", "synth": "synthetic"}[worst[0][0]], worst[0][1])

    rows = []
    for grp, name in (("Real", "public data (141)"), ("Synth", "synthetic network (820)")):
        rows.append(r"\multicolumn{12}{@{}l}{\emph{%s}} \\" % name)
        for it in range(1, 6):
            d = stats[(grp, it)]
            rows.append([str(it), pct(d["acc16"]), pct(d["acc64"]), "%.0f" % d["sw_med"], "%.0f" % d["sw_p95"], sci(d["b_med"], 1),
                         sci(d["b_max"], 1), num(d["ea"]), num(d["dense"], 0), num(d["drv"]), "%.1f" % (d["dense"] / d["drv"])])
    write_table("vf_matrices", [r" & \multicolumn{2}{c}{accepted (\%)} & \multicolumn{2}{c}{sweeps} & \multicolumn{2}{c}{certified bound} & \multicolumn{4}{c}{\si{\micro\second} per matrix} \\",
                                r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-11}",
                                r"iter. & 16 sw. & 64 sw. & med. & p95 & med. & max & EA & dense & driver & dense/driver \\"],
                rows, "@{}r rr rr rr rrrr r@{}")

    # per-dataset table
    rows = []
    for ds, nm in (("ieee370", "IEEE P370"), ("vfit3", "VFIT3"), ("skrf", "scikit-rf"), ("synth", "synthetic")):
        rows.append(r"\multicolumn{7}{@{}l}{\emph{%s}} \\" % nm)
        for it in range(1, 6):
            s = S[(ds, it)]
            rows.append([str(it), str(int(s["K"])), pct(s["acc16"] / s["K"]), pct(s["acc2"] / s["K"]), "%.0f" % s["sw16_med"],
                         sci(s["bound16_max"], 0), "%.1f" % (s["us_dense"] / s["us_drv16"])])
    write_table("vf_matrices_datasets", [r"iter. & matrices & 16 sw. (\%) & 64 sw. (\%) & median sweeps & max bound & dense/driver \\"], rows, "@{}r r r r r r r@{}")

    # figure: acceptance vs iteration
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    cols = {"ieee370": C["s1"], "vfit3": C["s2"], "skrf": C["s3"], "synth": C["gpu"]}
    names = {"ieee370": "IEEE P370", "vfit3": "VFIT3", "skrf": "scikit-rf", "synth": "synthetic"}
    for ds in cols:
        its = range(1, 6)
        ax.plot(its, [100 * S[(ds, it)]["acc16"] / S[(ds, it)]["K"] for it in its], marker="o", color=cols[ds], label=names[ds])
        ax.plot(its, [100 * S[(ds, it)]["acc2"] / S[(ds, it)]["K"] for it in its], marker="o", mfc="white", ls="--", color=cols[ds], lw=0.9)
    ax.set_xlabel("vector-fitting iteration")
    ax.set_ylabel("matrices accepted by EA (%)")
    ax.set_xticks(range(1, 6))
    ax.set_ylim(40, 101)
    ax.legend(fontsize=6.5, loc="lower right")
    ax.text(1.05, 45, "solid: 16 sweeps, dashed: 64 sweeps", fontsize=6.5, color=MUTED)
    save(fig, "vf_acceptance")

    # accuracy against 50-digit references
    rs = rd("ea_eval/vfref_summary.csv")
    rp = rd("ea_eval/vfref_per_matrix.csv")
    if rs and rp:
        def lab(l):
            p = l.split("_")
            return p[1], int(p[2][2:])
        R = {}
        for r in rp:
            R.setdefault(lab(r["label"])[1], []).append(r)
        rows = []
        tot = dict(n=0, acc=0, viol=0)
        ea_all, dn_all, drv_all, inc_all = [], [], [], []
        for it in (1, 2, 3, 5):
            g = R[it]
            acc = [r for r in g if r["st16"] == 0]
            ea = [r["ea_err"] for r in acc]
            dn = [r["dense_err"] for r in g if r["dense_err"] == r["dense_err"] and r["dense_err"] >= 0]
            drv = [r["drv_err"] for r in g]
            inc = [r["incl_ratio"] for r in acc if r["incl_ratio"] >= 0]
            ea_all += ea; dn_all += dn; drv_all += drv; inc_all += inc
            tot["n"] += len(g); tot["acc"] += len(acc)
            tot["viol"] += sum(1 for x in inc if x > 1)
            tag = "Ref" + WORDS[it]
            N["vfEaErrMed" + tag] = sci(quant(ea, .5)); N["vfEaErrMax" + tag] = sci(max(ea))
            N["vfDenseErrMed" + tag] = sci(quant(dn, .5)); N["vfDenseErrMax" + tag] = sci(max(dn))
            N["vfDriverErrMax" + tag] = sci(max(drv))
            N["vfRefMatrices" + WORDS[it]] = str(len(g))
            rows.append([str(it), str(len(g)), str(len(acc)), sci(quant(ea, .5), 1), sci(max(ea), 1), sci(quant(dn, .5), 1), sci(max(dn), 1),
                         sci(max(drv), 1), "%.3f" % max(inc), str(sum(1 for x in inc if x > 1))])
        N["vfRefMatricesTotal"] = str(tot["n"]); N["vfRefAccepted"] = str(tot["acc"])
        N["vfRefInclusionViolations"] = str(tot["viol"])
        N["vfRefErrOverRadiusMax"] = "%.3f" % max(inc_all)
        N["vfRefEaErrMax"] = sci(max(ea_all)); N["vfRefEaErrMed"] = sci(quant(ea_all, .5))
        N["vfRefDenseErrMax"] = sci(max(dn_all)); N["vfRefDenseErrMed"] = sci(quant(dn_all, .5))
        N["vfRefDriverErrMax"] = sci(max(drv_all))
        better = sum(1 for r in rp if r["st16"] == 0 and r["dense_err"] > r["ea_err"])
        N["vfRefEaBetterCount"] = str(better)
        N["vfRefEaBetterOf"] = str(tot["acc"])
        write_table("vf_accuracy", [r"iter. & matrices & EA acc. & \multicolumn{2}{c}{EA error} & \multicolumn{2}{c}{dense error} & driver & max err/$R$ & outside \\",
                                    r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
                                    r" & & & med. & max & med. & max & max & & disc \\"],
                    rows, "@{}r r r rr rr r r r@{}")
        # scatter dense vs EA error
        fig, ax = plt.subplots(figsize=(3.4, 2.8))
        dcol = {"ieee370": C["s1"], "vfit3": C["s2"], "skrf": C["s3"], "synth": C["gpu"]}
        for r in rp:
            ds = r["label"].split("_")[1]
            ok = r["st16"] == 0
            if r["dense_err"] < 0 or r["ea_err"] < 0:
                continue
            ax.scatter([max(r["dense_err"], 1e-17)], [max(r["ea_err"], 1e-17)], s=9, color=dcol[ds] if ok else "none", edgecolor=dcol[ds], linewidth=0.6)
        lo, hi = 1e-17, 1e0
        ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel("dense kernel: max relative error"); ax.set_ylabel("Ehrlich--Aberth: max relative error")
        for ds in dcol:
            ax.scatter([], [], s=9, color=dcol[ds], label=names[ds])
        ax.scatter([], [], s=9, color="none", edgecolor=MUTED, label="not accepted")
        ax.legend(fontsize=6, loc="upper left")
        save(fig, "vf_truth")
        # certified relative bound vs true error
        fig, ax = plt.subplots(figsize=(3.4, 2.8))
        xs, ys = [], []
        for r in rp:
            if r["st16"] == 0 and r["ea_err"] > 0:
                xs.append(r["ea_err"]); ys.append(r["bound16"])
        ax.scatter(xs, ys, s=9, color=C["s1"], edgecolor="white", linewidth=0.4)
        lo, hi = 1e-17, 1e-3
        ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, 1e-3)
        ax.set_xlabel("true maximum relative error"); ax.set_ylabel("certified bound $\\max_i R_i/|x_i|$")
        if xs:
            N["vfBoundOverErrMed"] = "%.0f" % statistics.median(b / e for b, e in zip(ys, xs))
        save(fig, "vf_bound")


if __name__ == "__main__":
    _main()
