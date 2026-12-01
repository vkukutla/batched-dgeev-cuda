"""Tables and figures of make_figures_ea.py, part two: families, CPU build of EA, survey, MPSolve secular set, conditioning
scatter, cross-field families, same-algorithm CPU baseline. See the header of make_figures_ea.py for inputs and outputs."""
import glob
import math
import os

from make_figures_ea import PLAT, RES, ROOT, hw_threads, num, pct, quant, rd, sci, write_table

BASE_FAMILIES = ("dpr1_lin_s1_d1", "dpr1_log4_s1", "dpr1_wide7_s0.1", "dpr1_lin_s0.1_real0.5")
FAM_TITLE = {
    "dpr1_lin_s1_d1": "linear band, $s=1$ (original)", "dpr1_log4_s1": "4 decades, $s=1$ (original)",
    "dpr1_wide7_s0.1": "7 decades, $s=0.1$ (original)", "dpr1_lin_s0.1_real0.5": "linear, $s=0.1$, 50\\% real (original)",
    "dpr1_lin_s1_ht4": "heavy tail 4 decades, linear", "dpr1_lin_s1_ht4_rf0.25": "heavy tail 4 decades, linear, 25\\% real",
    "dpr1_log4_s1_ht6": "heavy tail 6 decades, 4-decade band", "dpr1_log4_s1_ht6_rf0.25": "heavy tail 6 decades, 4-decade band, 25\\% real",
    "dpr1_wide7_s1_ht8": "heavy tail 8 decades, 7-decade band", "dpr1_wide7_s1_ht8_rf0.25": "heavy tail 8 decades, 7-decade band, 25\\% real",
    "dpr1_lin_s0.1_dsmall0.1": "linear, $d=10^{-1}$", "dpr1_lin_s0.1_dsmall0.01": "linear, $d=10^{-2}$",
    "dpr1_lin_s0.1_dsmall0.001": "linear, $d=10^{-3}$", "dpr1_lin_s0.1_dsmall0.0001": "linear, $d=10^{-4}$",
    "dpr1_log4_s0.1_dsmall0.1": "4 decades, $d=10^{-1}$", "dpr1_log4_s0.1_dsmall0.01": "4 decades, $d=10^{-2}$",
    "dpr1_log4_s0.1_dsmall0.001": "4 decades, $d=10^{-3}$", "dpr1_log4_s0.1_dsmall0.0001": "4 decades, $d=10^{-4}$",
    "dpr1_lin_unstable0.5": "unstable zeros 50\\%, linear", "dpr1_log4_unstable0.5": "unstable zeros 50\\%, 4 decades",
    "dpr1_log4_unstable1": "unstable zeros 100\\%, 4 decades", "dpr1_wide7_unstable0.5": "unstable zeros 50\\%, 7 decades",
}
DIGITS = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}


def words(s):
    """Macro-safe suffix: alphanumerics only, digits spelled out."""
    return "".join(DIGITS.get(c, c) for c in s if c.isalnum())


def families_tables(N):
    rows = rd("ea_eval/families_summary.csv")
    if not rows:
        return
    for n in (80, 50):
        sel = [r for r in rows if int(r["n"]) == n]
        if not sel:
            continue
        by = {r["label"].rsplit("_n", 1)[0]: r for r in sel}
        out = []
        order = list(BASE_FAMILIES) + [k for k in FAM_TITLE if k not in BASE_FAMILIES]
        first_new = True
        for k in order:
            if k not in by:
                continue
            r = by[k]
            if k not in BASE_FAMILIES and first_new:
                out.append(r"\midrule")
                first_new = False
            K = r["K"]
            out.append([FAM_TITLE.get(k, k), pct(r["acc16"] / K), pct(r["acc2"] / K), "%.0f" % r["sw16_med"], sci(r["bound16_med"], 0),
                        num(r["us_ea16"]), num(r["us_dense"], 0), num(r["us_drv16"]), "%.1f" % (r["us_dense"] / r["us_drv16"]),
                        sci(r["diff_max"], 0), str(int(r["tol_viol"]))])
        write_table("families_new" + ("" if n == 80 else "_n50"),
                    [r"family ($n=%d$) & \multicolumn{2}{c}{accepted (\%%)} & sweeps & bound & \multicolumn{3}{c}{\si{\micro\second} per matrix} & dense/ & max EA--dense & outside \\" % n,
                     r"\cmidrule(lr){2-3}\cmidrule(lr){6-8}",
                     r" & 16 sw. & 64 sw. & med. & med. & EA & dense & driver & driver & difference & tol. \\"],
                    out, "@{}l rr r r rrr r r r@{}")
        if n == 80:
            new = [by[k] for k in order if k in by and k not in BASE_FAMILIES]
            base = [by[k] for k in order if k in by and k in BASE_FAMILIES]
            fa = lambda r: r["acc16"] / r["K"]
            fb = lambda r: r["acc2"] / r["K"]
            worst = min(new, key=fa)
            N["famNewAccMin"] = pct(fa(worst))
            N["famNewAccMinName"] = FAM_TITLE[worst["label"].rsplit("_n", 1)[0]]
            N["famNewAccBudgetMin"] = pct(min(fb(r) for r in new))
            N["famNewAccMax"] = pct(max(fa(r) for r in new))
            N["famBaseAccMin"] = pct(min(fa(r) for r in base))
            N["famBaseAccMax"] = pct(max(fa(r) for r in base))
            sp = [r["us_dense"] / r["us_drv16"] for r in new + base]
            N["famSpeedupMin"], N["famSpeedupMax"] = "%.1f" % min(sp), "%.1f" % max(sp)
            slow = [r for r in new + base if r["us_drv16"] > r["us_dense"]]
            N["famDriverSlowerCount"] = str(len(slow))
            N["famDriverSlowerNames"] = ", ".join(FAM_TITLE[r["label"].rsplit("_n", 1)[0]] for r in slow) if slow else "none"
            N["famTolViolTotal"] = str(sum(int(r["tol_viol"]) for r in rows))
            N["famDenseInfoTotal"] = str(sum(int(r["dense_info_nz"]) for r in rows))
            N["famMatricesTotal"] = str(sum(int(r["K"]) for r in rows))
            for key, nm in (("dpr1_lin_s0.1_dsmall0.0001", "SmallDLin"), ("dpr1_log4_s0.1_dsmall0.0001", "SmallDLog"),
                            ("dpr1_wide7_s1_ht8", "HeavyWide"), ("dpr1_log4_unstable1", "UnstableAll"), ("dpr1_lin_s1_ht4", "HeavyLin"),
                            ("dpr1_log4_s1_ht6_rf0.25", "HeavyLogReal")):
                if key in by:
                    N["famAcc" + nm] = pct(fa(by[key]))
                    N["famAccBudget" + nm] = pct(fb(by[key]))
                    N["famSpeedup" + nm] = "%.1f" % (by[key]["us_dense"] / by[key]["us_drv16"])
                    N["famSweepsMed" + nm] = "%.0f" % by[key]["sw16_med"]


def cpu_table(N):
    bit = rd("ea_eval/vf_summary_bit.csv")
    chk = rd("ea_eval/vf_summary_bitcheck.csv")
    if not bit:
        return
    Kt = sum(r["K"] for r in bit)
    wavg = lambda g, key: sum(r["K"] * r[key] for r in g) / sum(r["K"] for r in g)
    N["cpuEaUs"] = "%.0f" % wavg(bit, "us_cpu_ea")
    N["cpuDenseUs"] = "%.0f" % wavg(bit, "us_cpu_dense")
    N["cpuEaGpuRatio"] = "%.0f" % (wavg(bit, "us_cpu_ea") / wavg(bit, "us_ea16"))
    N["cpuEaVsDense"] = "%.1f" % (wavg(bit, "us_cpu_ea") / wavg(bit, "us_cpu_dense"))
    N["cpuStatusEqual"] = str(int(sum(r["cpu_status_eq"] for r in bit)))
    N["cpuStatusOf"] = str(int(Kt))
    N["cpuGpuDenseUs"] = "%.0f" % wavg(bit, "us_dense")
    N["cpuGpuEaUs"] = "%.1f" % wavg(bit, "us_ea16")
    N["cpuBitAcceptedWithKick"] = str(int(sum(r["cpu_bits_eq"] for r in bit)))
    N["cpuBitAcceptedWithKickOf"] = str(int(sum(r["cpu_acc"] for r in bit)))
    if chk:
        N["cpuBitCheck"] = str(int(sum(r["cpu_bits_eq"] for r in chk)))
        N["cpuBitCheckOf"] = str(int(sum(r["cpu_acc"] for r in chk)))
        N["cpuBitCheckStatus"] = str(int(sum(r["cpu_status_eq"] for r in chk)))
        N["cpuBitCheckStatusOf"] = str(int(sum(r["K"] for r in chk)))
    rows = []
    names = {"ieee370": "IEEE P370", "vfit3": "VFIT3", "skrf": "scikit-rf", "synth": "synthetic"}
    for ds in ("ieee370", "vfit3", "skrf", "synth"):
        g = [r for r in bit if r["label"].split("_")[1] == ds]
        rows.append([names[ds], num(wavg(g, "us_cpu_ea"), 0), num(wavg(g, "us_cpu_dense"), 0), num(wavg(g, "us_ea16")), num(wavg(g, "us_dense"), 1),
                     "%.1f" % (wavg(g, "us_cpu_ea") / wavg(g, "us_cpu_dense")), "%.0f" % (wavg(g, "us_cpu_ea") / wavg(g, "us_ea16"))])
    write_table("ea_cpu", [r" & \multicolumn{2}{c}{CPU, 1 thread} & \multicolumn{2}{c}{GPU, batch of 14{,}400} & CPU EA/ & CPU EA/ \\",
                           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
                           r"data ($n=50$) & EA & dense & EA & dense & CPU dense & GPU EA \\"], rows, "@{}l rr rr r r@{}")


def survey_table(N):
    files = sorted(glob.glob(os.path.join(RES, "survey", "survey_n*.csv")))
    if not files:
        return
    rows = []
    for f in files:
        rows += rd(f)
    mixes = {}
    for r in rows:
        mixes.setdefault((r["mix"], int(r["n"])), []).append(r)
    ns = sorted({k[1] for k in mixes})
    tot_tr = tot_fail = tot_pipe = tot_dg = 0
    out = []
    for mix, title in (("standard", "original generator families"), ("vf_families", "heavy-tailed, small-$d$, unstable-zero families"),
                       ("ea_adversarial", "adversarial EA instances"), ("vf_relocation", "VF relocation matrices (public data)")):
        cells = [title]
        for n in ns:
            g = mixes.get((mix, n))
            if not g:
                cells += ["--", "--"]
                continue
            tr = sum(int(r["trials"]) for r in g)
            fl = sum(int(r["port_info_nonzero"]) + int(r["nonfinite_output"]) for r in g)
            pipe = sum(int(r["port_ne_pipeline"]) for r in g)
            dg = sum(int(r["dgeev_info_nonzero"]) for r in g)
            tot_tr += tr; tot_fail += fl; tot_pipe += pipe; tot_dg += dg
            ub = 1 - 0.05 ** (1.0 / tr)
            cells += [num(tr, 0), str(fl) + (" ($\\neq$ pipeline: %d)" % pipe if pipe else "") + ", " + sci(ub, 1)]
            base = "survey" + words(mix.title())
            N[base + "Trials" + words(str(n))] = num(tr, 0)
            N[base + "Bound" + words(str(n))] = sci(ub, 1)
            N[base + "Fail" + words(str(n))] = str(fl)
        out.append(cells)
    N["surveyTotalTrials"] = num(tot_tr, 0)
    N["surveyTotalFailures"] = str(tot_fail)
    N["surveyTotalPipelineDiff"] = str(tot_pipe)
    N["surveyTotalDgeevFail"] = str(tot_dg)
    N["surveyTotalBound"] = sci(1 - 0.05 ** (1.0 / tot_tr), 1) if tot_tr else "--"
    hdr, sub, spec = ["mix"], [""], "@{}l"
    for n in ns:
        hdr.append(r"\multicolumn{2}{c}{$n=%d$}" % n)
        sub += ["matrices", "failures, 95\\% bound"]
        spec += " rl"
    write_table("survey", [" & ".join(hdr) + r" \\", " & ".join(sub) + r" \\"], out, spec + "@{}")


def secular_table(N):
    budgets = {}
    for f in sorted(glob.glob(os.path.join(RES, "secular", "secular_sweeps*.csv"))):
        b = int(os.path.basename(f)[len("secular_sweeps"):-4])
        budgets[b] = {r["instance"]: r for r in rd(f)}
    if not budgets:
        return
    keys = sorted(budgets)
    inst = sorted(budgets[keys[0]], key=lambda k: budgets[keys[0]][k]["n"])
    out = []
    for name in inst:
        r0 = budgets[keys[0]][name]
        cells = [name.replace("_", r"\_"), str(int(r0["n"]))]
        stat = []
        for b in keys:
            r = budgets[b].get(name)
            if r is None:
                cells.append("--"); stat.append("-")
            elif r["ea_status"] == 99:
                cells.append("n/a"); stat.append("L")
            else:
                st = int(r["ea_status"])
                cells.append(("acc." if st == 0 else "st.%d" % st) + " (%d)" % int(r["ea_sweeps"]))
                stat.append(str(st))
        N["secular" + words(name) + "Status"] = ",".join(stat)
        r = budgets[keys[-1]].get(name)
        good = r is not None and r["ea_status"] != 99
        val = lambda row, key: row[key] if row is not None and row[key] != "" and row[key] == row[key] else float("nan")
        cells.append(sci(val(r, "ea_maxrel_err"), 0) if good else "--")
        incons = val(r, "mpsolve_inconsistent") if r is not None else float("nan")
        cells.append(sci(val(r0, "mpsolve_max_rel_radius"), 0) + (r"$^\dagger$" if incons == incons and incons > 0 else ""))
        cells.append(sci(val(r, "ea_max_rel_radius"), 0) if good else "--")
        cu = val(r0, "cpu_ea_us")
        cells.append(num(cu, 0) if cu == cu else "--")
        out.append(cells)
    hdr = r"instance & $n$ & " + " & ".join("EA %d sweeps" % b for b in keys) + r" & max rel. err. & MPSolve rel. radius & EA rel. radius & CPU EA (\si{\micro\second}) \\"
    write_table("secular", [hdr], out, "@{}l r " + "l" * len(keys) + " r r r r@{}")
    N["secularInstances"] = str(len(inst))
    N["secularBudgetSmall"] = str(keys[0])
    N["secularBudgetLarge"] = str(keys[-1])
    N["secularAccSmall"] = str(sum(1 for k in inst if budgets[keys[0]][k]["ea_status"] == 0))
    N["secularAccLarge"] = str(sum(1 for k in inst if budgets[keys[-1]].get(k, {}).get("ea_status") == 0))
    inc = [int(r["mpsolve_inconsistent"]) for b in keys for r in budgets[b].values()
           if r.get("mpsolve_inconsistent", "") != "" and r["mpsolve_inconsistent"] == r["mpsolve_inconsistent"] and r["mpsolve_inconsistent"] >= 0]
    # per instance (largest budget): did EA's discs and MPSolve's discs fail to intersect for some zero? (a disagreement of the inputs)
    last = budgets[keys[-1]]
    cmp_ = [k for k, r in last.items() if r.get("mpsolve_inconsistent", "") != "" and r["mpsolve_inconsistent"] == r["mpsolve_inconsistent"] and r["mpsolve_inconsistent"] >= 0]
    N["secularMpsCompared"] = str(len(cmp_))
    N["secularMpsInconsistent"] = str(sum(1 for k in cmp_ if last[k]["mpsolve_inconsistent"] > 0))
    N["secularMpsInconsistentZeros"] = str(sum(int(last[k]["mpsolve_inconsistent"]) for k in cmp_ if last[k]["mpsolve_inconsistent"] > 0))


def scatter_figure(N, save, plt, C, INK, MUTED):
    rows = rd("dense_validation/dpr1_scatter.csv")
    if not rows:
        return
    isnum = lambda v: isinstance(v, float) and v == v
    tr = [r for r in rows if isnum(r.get("dgeev_err")) and isnum(r.get("ea_err"))]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    cols = {"lin": C["s1"], "log4": C["s2"], "wide7": C["s3"]}
    lab = {"lin": "linear band", "log4": "4 decades", "wide7": "7 decades"}
    lo, hi = 1e-14, 1e-4
    ax = axes[0]
    for b in cols:
        g = [r for r in rows if r["band"] == b]
        ax.scatter([max(r["pred_rel"], 1e-20) for r in g], [max(r["diff_ea_dense_rel"], 1e-20) for r in g], s=7, color=cols[b], edgecolor="none", alpha=0.8, label=lab[b])
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(1e-17, hi)
    ax.set_xlabel("first-order prediction $\\max_i u\\|H\\|_F\\kappa_i/|\\lambda_i|$")
    ax.set_ylabel("EA vs dense: max relative difference")
    ax.legend(fontsize=6.5, loc="upper left")
    ax = axes[1]
    for b in cols:
        g = [r for r in tr if r["band"] == b]
        ax.scatter([r["pred_rel"] for r in g], [max(r["dgeev_err"], 1e-20) for r in g], s=7, color=cols[b], edgecolor="none", label="dense" if b == "lin" else None)
        ax.scatter([r["pred_rel"] for r in g], [max(r["ea_err"], 1e-20) for r in g], s=7, facecolor="none", edgecolor=cols[b], linewidth=0.6, label="EA" if b == "lin" else None)
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(1e-17, hi)
    ax.set_xlabel("first-order prediction $\\max_i u\\|H\\|_F\\kappa_i/|\\lambda_i|$")
    ax.set_ylabel("max relative error vs 50-digit reference")
    ax.legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    save(fig, "dpr1_scatter")
    N["condMatrices"] = str(len(rows))
    N["condTruthMatrices"] = str(len(tr))
    N["condKappaMax"] = "%.0f" % max(r["kappa_max"] for r in rows)
    N["condDiffOverPredMax"] = "%.1f" % max(r["diff_over_pred"] for r in rows)
    N["condDiffOverBoundMax"] = "%.3f" % max(r["diff_over_bound10"] for r in rows)
    N["condOverEightCount"] = str(sum(1 for r in rows if r["diff_ea_dense_rel"] > 1e-8))
    if tr:
        N["condDenseOverPredMax"] = "%.1f" % max(r["dgeev_err"] / r["pred_rel"] for r in tr)
        N["condEaOverPredMax"] = sci(max(r["ea_err"] / r["pred_rel"] for r in tr), 1)
        N["condDenseWorseCount"] = str(sum(1 for r in tr if r["dgeev_err"] > r["ea_err"]))
        N["condDenseWorst"] = sci(max(r["dgeev_err"] for r in tr), 1)
        N["condEaWorst"] = sci(max(r["ea_err"] for r in tr), 1)
        pts = [(math.log10(r["pred_rel"]), math.log10(r["dgeev_err"])) for r in tr if r["dgeev_err"] > 0]
        mx, my = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
        cov = sum((a - mx) * (b - my) for a, b in pts)
        N["condPearson"] = "%.2f" % (cov / math.sqrt(sum((a - mx) ** 2 for a, _ in pts) * sum((b - my) ** 2 for _, b in pts)))


def crossfield_table(N):
    d = {r["family"]: r for r in rd("families/families_dense_bit.csv")}
    t = {r["family"]: r for r in rd("families/tines.csv")}
    if not d:
        return
    names = {"power_kundur": "Kundur two-area", "power_ieee14": "IEEE 14-bus", "power_ieee39fix": "IEEE 39-bus (repaired)", "combustion_gri30": "GRI-Mech 3.0 Jacobians"}
    out = []
    for k, nm in names.items():
        if k not in d:
            continue
        r = d[k]
        tn = t.get(k)
        out.append([nm, str(int(r["n"])), str(int(r["matrices"])), "%d/%d" % (r["gpu_eq_host_port"], r["matrices"]),
                    ("%d/%d" % (r["gpu_eq_dgeev"], r["ref_count"])) if r["n"] <= 75 else "n/a", num(r["us_per_matrix_kernel"]), num(r["us_per_matrix_cpu_port"]),
                    num(tn["us_tines_all"]) if tn else "--"])
        N["xf" + words("".join(w.capitalize() for w in k.split("_"))) + "Gpu"] = "%.1f" % r["us_per_matrix_kernel"]
    write_table("crossfield", [(r"family & $n$ & matrices & GPU = CPU port & GPU = \texttt{DGEEV} & GPU kernel & CPU port, %d thr. & Tines, %d thr. \\" % (hw_threads(), hw_threads())),
                               r" & & & (bits) & (bits) & \multicolumn{3}{c}{\si{\micro\second} per matrix} \\"], out, "@{}l r r r r r r r@{}")


def dense_baseline_table(N):
    rows = rd("dense_validation/baseline_random_normal.csv")
    if not rows:
        return
    by = {}
    for r in rows:
        by.setdefault(int(r["n"]), {})[r["variant"]] = r
    out = []
    for n in sorted(by):
        g = by[n]
        if not all(k in g for k in ("port", "fpipe", "fdgeev")):
            continue
        p, f, e = g["port"]["us_per_matrix_median"], g["fpipe"]["us_per_matrix_median"], g["fdgeev"]["us_per_matrix_median"]
        out.append([str(n), num(p, 0), num(f, 0), num(e, 0), "%.2f" % (f / p), "%.2f" % (e / p)])
        if n == 80:
            N["baselinePipeOverPortEighty"] = "%.2f" % (f / p)
            N["baselineDgeevOverPortEighty"] = "%.2f" % (e / p)
    if out:
        write_table("dense_baseline", [r"$n$ & port & Fortran pipeline & \texttt{DGEEV} & pipeline/port & \texttt{DGEEV}/port \\"], out, "@{}r r r r r r@{}")


def build_rest(N, save, plt, C, INK, MUTED):
    for fn in (families_tables, cpu_table, survey_table, secular_table, crossfield_table, dense_baseline_table):
        fn(N)
    scatter_figure(N, save, plt, C, INK, MUTED)
    import make_figures_ea3

    make_figures_ea3.build_compat(N)
    import make_figures_ea4

    make_figures_ea4.build(N)
    from make_figures_ea import MISSING

    if MISSING:
        print("!! MISSING INPUT FILES of this platform (tables/macros that need them were skipped or are stale):")
        for m in sorted(set(MISSING)):
            print("   ", m)
