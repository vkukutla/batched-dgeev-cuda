"""Tables, figures and macros of the profiling job on the A100 cloud VM (results/a100_profile/, scripts/profile/):

  Nsight Compute profile of the dense kernel (ncu_summary.csv, ncu_stalls.csv from scripts/profile/ncu_summary.py), exact flop
  counts (flops_dpr1_lin_s1_d1.csv), achieved GFLOP/s and share of peak, the n = 128 batch anomaly and the launch plan, the clock64
  phase profile in the throughput regime, the Intel MKL baseline and its CNR study, and GPU energy per matrix (NVML).

Called from make_figures.py (cloud pass only): `make_figures_profile.build(N, save, plt, C, INK, MUTED)`. Macros carry the prefix
pf (profile); tables go to results/derived/tables/, figures to docs/figures/ and docs/img/. Nothing is read from outside the repository.
"""
import csv
import glob
import os
import re

from make_figures_ea import LOCAL_RES, PLAT, num, write_table

PEAK_A100 = 9746.0   # GFLOP/s, 108 SMs x 32 FP64 FMA lanes x 2 x 1.41 GHz (NVIDIA: 9.7 TFLOP/s)
PEAK_4070 = 550.0    # GFLOP/s, "about 0.55 TFLOP/s" (Section setup)
NL = "\n"


def _csv(p):
    return list(csv.DictReader(open(p, encoding="utf-8"))) if os.path.exists(p) else []


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _sweep(path):
    """gpu_sweep_auto.txt -> {n: [us per matrix at batch 1, 100, 1000, 14400]} (None for skipped)."""
    out, n = {}, None
    for line in open(path, encoding="utf-8"):
        m = re.match(r"N=(\d+)", line)
        if m:
            n = int(m.group(1))
        m = re.match(r"\s+auto\s+(.*)", line)
        if m and n:
            out[n] = [float(v) * 1000 if v != "skipped" else None for v in m.group(1).split()]
    return out


def build(N, save, plt, C, INK, MUTED):
    if PLAT != "cloud":
        return
    P = os.path.join(LOCAL_RES, os.environ.get("MF_PROFILE", "a100_profile"))
    if not os.path.isdir(P):
        print("make_figures_profile: no", P)
        return
    RAW = os.path.join(P, "raw")
    CL = os.path.join(LOCAL_RES, os.environ.get("MF_CLOUD", "a100_full"), "raw")
    # P2: the same measurements repeated with the current library (wave-aligned launch plan; results/<MF_GPU>), if present.
    # P (a100_profile, the earlier kernel and host interface) stays the "before" of the launch-plan story and the source
    # of the flop counts, the MKL baseline and the diagnosis of the n = 128 anomaly.
    P2 = os.path.join(LOCAL_RES, os.environ.get("MF_GPU", "a100_sweep2"))
    RAW2 = os.path.join(P2, "raw")
    SW = RAW2 if os.path.exists(os.path.join(RAW2, "gpu_sweep_auto.txt")) else CL   # A100 order sweep of the current library
    pf = {}   # macros, without the prefix

    # ------------------------------------------------------------ flops, achieved GFLOP/s, share of peak
    fl = {int(r["n"]): _f(r["flops_per_matrix"]) for r in _csv(os.path.join(P, "flops_dpr1_lin_s1_d1.csv")) if r["flops_per_matrix"]}
    flr = {int(r["n"]): _f(r["flops_per_matrix"]) for r in _csv(os.path.join(P, "flops_random_normal.csv")) if r["flops_per_matrix"]}
    sweepA = _sweep(os.path.join(SW, "gpu_sweep_auto.txt"))
    sweepR = _sweep(os.path.join(LOCAL_RES, "raw", "gpu_sweep_auto.txt"))
    cpu = {(int(r["n"]), r["impl"], int(r["threads"])): _f(r["us_per_matrix"]) for r in _csv(os.path.join(CL, "cpu_sweep.csv"))}
    if fl:
        thr = max(k[2] for k in cpu)
        rows, gf = [], {}
        for n in sorted(fl):
            if n not in sweepA:
                continue
            ta = sweepA[n][3] or sweepA[n][2]
            tr = (sweepR.get(n) or [None] * 4)
            tr = tr[3] or tr[2] if tr else None
            g_a = fl[n] / ta / 1e3           # flop / us = Mflop/s ; /1e3 -> GFLOP/s
            g_r = fl[n] / tr / 1e3 if tr else float("nan")
            c1, ct = cpu.get((n, "ours", 1)), cpu.get((n, "ours", thr))
            g_1 = fl[n] / c1 / 1e3 if c1 else float("nan")
            g_t = fl[n] / ct / 1e3 if ct else float("nan")
            gf[n] = (g_a, g_r, g_1, g_t)
            rows.append([str(n), num(fl[n] / 1e6, 2), num(ta, 1), num(g_a, 0), num(100 * g_a / PEAK_A100, 1), num(g_r, 0),
                         num(100 * g_r / PEAK_4070, 1), num(g_1, 1), num(g_t, 1)])
        write_table("gflops_a100", [r"$n$ & Mflop per matrix & A100 $\mu$s & A100 GFLOP/s & \% of peak & 4070\,S GFLOP/s & \% of peak "
                                    r"& Xeon, 1 thread & Xeon, " + str(thr) + r" threads \\"],
                    rows, "@{}rrrrrrrrr@{}")
        for n, key in ((16, "Sixteen"), (32, "ThirtyTwo"), (80, "Eighty"), (128, "OneTwentyEight"), (200, "TwoHundred"), (400, "FourHundred")):
            if n in gf:
                pf["GflopsA" + key] = f"{gf[n][0]:.0f}"
                pf["PeakShareA" + key] = f"{100 * gf[n][0] / PEAK_A100:.1f}"
                pf["GflopsRtx" + key] = f"{gf[n][1]:.0f}"
                pf["GflopsXeonOne" + key] = f"{gf[n][2]:.1f}"
                pf["GflopsXeonAll" + key] = f"{gf[n][3]:.1f}"
            if n in fl:
                pf["FlopsM" + key] = f"{fl[n] / 1e6:.2f}"
        pf["PeakAGflops"] = f"{PEAK_A100:.0f}"
        pf["GflopsAMin"] = f"{min(v[0] for v in gf.values()):.0f}"
        pf["GflopsAMax"] = f"{max(v[0] for v in gf.values()):.0f}"
        pf["PeakShareAMin"] = f"{min(100 * v[0] / PEAK_A100 for v in gf.values()):.1f}"
        pf["PeakShareAMax"] = f"{max(100 * v[0] / PEAK_A100 for v in gf.values()):.1f}"
        if 80 in fl:
            pf["FlopsOverNCubedEighty"] = f"{fl[80] / 80 ** 3:.1f}"
        if 80 in flr:
            pf["FlopsMRandomEighty"] = f"{flr[80] / 1e6:.2f}"

    # ------------------------------------------------------------ Nsight Compute
    summ = _csv(os.path.join(P, "ncu_summary.csv"))
    stalls = _csv(os.path.join(P, "ncu_stalls.csv"))
    by = {(r["case"], r["launch"]): r for r in summ}
    st = {}
    for r in stalls:
        st.setdefault((r["case"], r["launch"]), {})[r["reason"]] = _f(r["share_pct"])
    # the default-policy cases of the repeated profile replace those of the first one; the cases that diagnose the old launch plan
    # (n128_b*_launches, ...bpl...) stay as measured
    MAIN = ("n80_shared_bit", "n80_global_bit", "n80_auto_bit", "n80_auto_fma", "n80_auto_lat_bit", "n128_auto_bit", "n200_auto_bit", "n400_auto_bit")
    for r in _csv(os.path.join(P2, "ncu_summary.csv")):
        if r["case"] in MAIN:
            by[(r["case"], r["launch"])] = r
    for r in _csv(os.path.join(P2, "ncu_stalls.csv")):
        if r["case"] in MAIN:
            st.setdefault((r["case"], r["launch"]), {})
            st[(r["case"], r["launch"])][r["reason"]] = _f(r["share_pct"])
    cases = [("n80_shared_bit", "$n=80$ shared (default)"), ("n80_global_bit", "$n=80$ global"), ("n128_auto_bit", "$n=128$ (global)"),
             ("n200_auto_bit", "$n=200$ (global)"), ("n400_auto_bit", "$n=400$ (global)")]
    cases = [c for c in cases if (c[0], "0") in by]
    if cases:
        def cell(case, key, d=1, scale=1.0):
            r = by[(case, "0")]
            return num(_f(r[key]) * scale, d)

        spec = "@{}l" + "r" * len(cases) + "@{}"
        head = [" & " + " & ".join(c[1] for c in cases) + r" \\"]
        rowsd = [
            ("kernel storage path", lambda c: by[(c, "0")]["path"]),
            ("blocks in the profiled launch", lambda c: num(_f(by[(c, "0")]["grid"]), 0)),
            ("threads per block", lambda c: num(_f(by[(c, "0")]["block"]), 0)),
            ("resident blocks per SM (limit)", lambda c: num(_f(by[(c, "0")]["blocks_per_sm_limit"]), 0)),
            ("theoretical occupancy (\\% of 64 warps)", lambda c: cell(c, "occ_theory_pct")),
            ("achieved occupancy (\\%)", lambda c: cell(c, "occ_achieved_pct")),
            ("SM active fraction of the launch", lambda c: cell(c, "sm_active_frac", 2)),
            ("kernel time per matrix ($\\mu$s)", lambda c: cell(c, "us_per_matrix")),
            ("FP64 pipe, \\% of peak issue", lambda c: cell(c, "fp64_pipe_pct")),
            ("issue slots used (\\%)", lambda c: cell(c, "issue_active_pct")),
            ("L1 hit rate, global/local (\\%)", lambda c: cell(c, "l1_hit_pct")),
            ("L2 hit rate (\\%)", lambda c: cell(c, "l2_hit_pct")),
            ("DRAM read per matrix (MB)", lambda c: num(_f(by[(c, "0")]["dram_read_mb"]) / _f(by[(c, "0")]["grid"]), 2)),
            ("FP64 thread ops executed (Mflop-eq.\\ per matrix)", lambda c: cell(c, "fp64_thread_ops_per_matrix_m", 2)),
            ("useful flops per matrix (M, counted)", lambda c: cell(c, "useful_flops_per_matrix_m", 2)),
            ("useful GFLOP/s", lambda c: cell(c, "useful_gflops", 0)),
            ("\\% of the 9.7 TFLOP/s FP64 peak", lambda c: cell(c, "pct_of_peak", 1)),
        ]
        rows = [[lab] + [fn(c[0]) for c in cases] for lab, fn in rowsd]
        write_table("prof_ncu", head, rows, spec)
        # stall reasons
        order = ["barrier", "wait", "short_scoreboard", "branch_resolving", "selected", "no_instruction", "long_scoreboard",
                 "math_pipe_throttle", "not_selected", "mio_throttle", "lg_throttle", "dispatch_stall", "misc"]
        label = {"barrier": "barrier (\\texttt{\\_\\_syncthreads})", "wait": "fixed-latency dependency (wait)",
                 "short_scoreboard": "short scoreboard (shared memory, SFU)", "branch_resolving": "branch resolving",
                 "selected": "selected (issuing)", "no_instruction": "no instruction (fetch)", "long_scoreboard": "long scoreboard (L1/global)",
                 "math_pipe_throttle": "math pipe throttle", "not_selected": "not selected", "mio_throttle": "MIO throttle",
                 "lg_throttle": "LG throttle", "dispatch_stall": "dispatch stall", "misc": "misc"}
        have = [k for k in order if any(k in st.get((c[0], "0"), {}) for c in cases)]
        have = [k for k in have if max(st.get((c[0], "0"), {}).get(k, 0) for c in cases) >= 0.5]
        rows = []
        for k in have:
            rows.append([label[k]] + [num(st[(c[0], "0")].get(k, float("nan")), 1) for c in cases])
        write_table("prof_stalls", [" & " + " & ".join(c[1] for c in cases) + r" \\"], rows, spec)
        for c, key in (("n80_shared_bit", "Eighty"), ("n80_global_bit", "EightyGlobal"), ("n128_auto_bit", "OneTwentyEight"),
                       ("n200_auto_bit", "TwoHundred"), ("n400_auto_bit", "FourHundred")):
            if (c, "0") not in by:
                continue
            r = by[(c, "0")]
            pf["Occ" + key] = f"{_f(r['occ_achieved_pct']):.0f}"
            pf["OccTheory" + key] = f"{_f(r['occ_theory_pct']):.0f}"
            pf["BlocksPerSm" + key] = f"{_f(r['blocks_per_sm_limit']):.0f}"
            pf["Fp64Pipe" + key] = f"{_f(r['fp64_pipe_pct']):.0f}"
            pf["IssueActive" + key] = f"{_f(r['issue_active_pct']):.0f}"
            pf["L1Hit" + key] = f"{_f(r['l1_hit_pct']):.0f}"
            pf["L2Hit" + key] = f"{_f(r['l2_hit_pct']):.0f}"
            pf["SmActive" + key] = f"{_f(r['sm_active_frac']):.2f}"
            pf["NcuUs" + key] = f"{_f(r['us_per_matrix']):.1f}"
            pf["NcuGflops" + key] = f"{_f(r['useful_gflops']):.0f}" if r["useful_gflops"] else "--"
            pf["NcuPeak" + key] = f"{_f(r['pct_of_peak']):.1f}" if r["pct_of_peak"] else "--"
            s = st.get((c, "0"), {})
            for k, nm in (("barrier", "Barrier"), ("wait", "Wait"), ("short_scoreboard", "ShortSb"), ("branch_resolving", "Branch"),
                          ("long_scoreboard", "LongSb"), ("selected", "Selected")):
                pf["Stall" + nm + key] = f"{s.get(k, float('nan')):.0f}"
        r0, r1 = by.get(("n80_shared_bit", "0")), by.get(("n80_global_bit", "0"))
        if r0 and r1:
            pf["SharedVsGlobalNcu"] = f"{_f(r1['us_per_matrix']) / _f(r0['us_per_matrix']):.2f}"
            pf["OpsRatioGlobalShared"] = f"{_f(r1['fp64_thread_ops_per_matrix_m']) / _f(r0['fp64_thread_ops_per_matrix_m']):.2f}"
            pf["RedundancyEighty"] = f"{_f(r0['fp64_thread_ops_per_matrix_m']) / _f(r0['useful_flops_per_matrix_m']):.1f}"
        rl = by.get(("n80_auto_lat_bit", "0"))
        if rl and r0:
            pf["Fp64PipeLatency"] = f"{_f(rl['fp64_pipe_pct']):.0f}"
            pf["OccLatency"] = f"{_f(rl['occ_achieved_pct']):.0f}"
            pf["NcuUsLatency"] = f"{_f(rl['us_per_matrix']):.1f}"

    # ------------------------------------------------------------ n = 128 anomaly and the launch plan
    an = _csv(os.path.join(RAW, "anomaly_times.csv"))
    plan = _csv(os.path.join(RAW, "plan_times.csv"))
    if an:
        def t(tag, rows=an):
            v = [_f(r["us_per_matrix"]) for r in rows if r["tag"] == tag]
            return v[-1] if v else float("nan")

        # per-launch pace from ncu: the library's 665-block launch against the 335-block remainder
        l665, l335 = by.get(("n128_b1000_launches", "0")), by.get(("n128_b1000_launches", "1"))
        rows = []
        for lab, tag in (("1,000 matrices, library plan (665 + 335 blocks)", "auto_b1000"), ("14,400 matrices, library plan (22 launches of 665)", "auto_b14400"),
                         ("14,400, 540 blocks per launch", "w_b14400_bpl540"), ("14,400, 648 blocks per launch (one full wave)", "w_b14400_bpl648"),
                         ("14,400, 1,296 blocks per launch (two waves)", "w_b14400_bpl1296"), ("14,400, 3,240 blocks per launch", "w_b14400_bpl3240"),
                         ("1,296 matrices, 648 blocks per launch", "w_b1296_bpl648")):
            if not (t(tag) == t(tag)):
                continue
            rows.append([lab, num(t(tag), 1)])
        if rows:
            write_table("anomaly128", [r"configuration ($n=128$, A100, default 96 threads) & $\mu$s per matrix \\"], rows, "@{}lr@{}")
        pf["AnomOneK"] = f"{t('auto_b1000'):.0f}"
        pf["AnomFull"] = f"{t('auto_b14400'):.0f}"
        w648 = t("w_b14400_bpl648")
        if w648 == w648:
            pf["AnomBplWave"] = f"{w648:.0f}"
            pf["AnomWaveGain"] = f"{100 * (1 - w648 / t('auto_b14400')):.0f}"
            pf["AnomWaveGainOneK"] = f"{100 * (1 - t('w_b1296_bpl648') / t('auto_b1000')):.0f}" if t("w_b1296_bpl648") == t("w_b1296_bpl648") else "--"
        if l665 and l335:
            pf["AnomLaunchBig"] = f"{_f(l665['us_per_matrix']):.0f}"
            pf["AnomLaunchSmall"] = f"{_f(l335['us_per_matrix']):.0f}"
            pf["AnomSmActiveBig"] = f"{_f(l665['sm_active_frac']):.2f}"
            pf["AnomSmActiveSmall"] = f"{_f(l335['sm_active_frac']):.2f}"
            pf["AnomL2Big"] = f"{_f(l665['l2_hit_pct']):.0f}"
            pf["AnomL2Small"] = f"{_f(l335['l2_hit_pct']):.0f}"
            pf["AnomDramBigGb"] = f"{_f(l665['dram_read_mb']) / 1e3:.1f}"
            pf["AnomDramSmallGb"] = f"{_f(l335['dram_read_mb']) / 1e3:.1f}"
            pf["AnomPredictedOneK"] = f"{(_f(l665['duration_ms']) + _f(l335['duration_ms'])) / 1000 * 1e3:.0f}"
        # figure: us per matrix against blocks per launch
        pts = sorted((int(r["blocks_per_launch"]), _f(r["us_per_matrix"]), r["batch"]) for r in an
                     if r["tag"].startswith(("bpl", "w_b14400_bpl")) and int(r["batch"]) == 14400)
        if pts:
            fig, ax = plt.subplots(figsize=(3.4, 2.4))
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color=C["gpu"], label="14,400 matrices")
            pts2 = sorted((int(r["blocks_per_launch"]), _f(r["us_per_matrix"])) for r in an if r["tag"].startswith("b1000_bpl"))
            if pts2:
                ax.plot([p[0] for p in pts2], [p[1] for p in pts2], marker="s", color=C["openblas"], ls="--", mfc="white", label="1,000 matrices")
            ax.axvline(648, color=MUTED, lw=0.8, ls=":")
            ax.text(660, ax.get_ylim()[1] * 0.97, "648 = resident", fontsize=7, color=MUTED, va="top")
            ax.axvline(665, color=C["s2"], lw=0.8, ls=":")
            ax.set_xscale("log", base=2)
            ax.set_xlabel("blocks per launch")
            ax.set_ylabel("$\\mu$s per matrix ($n=128$)")
            ax.legend(fontsize=7)
            save(fig, "anomaly128")
    if plan:
        rows = []
        for n in (111, 128, 200, 400):
            auto = [r for r in plan if r["tag"] == f"plan_n{n}_auto"]
            if not auto:
                continue
            a = auto[-1]
            best = min((r for r in plan if r["tag"].startswith(f"plan_n{n}_bpl")), key=lambda r: _f(r["us_per_matrix"]))
            rows.append([str(n), num(_f(a["resident_blocks"]), 0), num(_f(a["blocks_per_launch"]), 0), num(_f(a["us_per_matrix"]), 1),
                         num(_f(best["blocks_per_launch"]), 0), num(_f(best["us_per_matrix"]), 1),
                         num(100 * (1 - _f(best["us_per_matrix"]) / _f(a["us_per_matrix"])), 0)])
            pf[f"PlanGain{n}"] = f"{100 * (1 - _f(best['us_per_matrix']) / _f(a['us_per_matrix'])):.0f}"
            pf[f"PlanBest{n}"] = f"{_f(best['us_per_matrix']):.0f}"
            pf[f"PlanAuto{n}"] = f"{_f(a['us_per_matrix']):.0f}"
            pf[f"PlanBestBpl{n}"] = f"{_f(best['blocks_per_launch']):.0f}"
            pf[f"PlanAutoBpl{n}"] = f"{_f(a['blocks_per_launch']):.0f}"
            pf[f"PlanResident{n}"] = f"{_f(a['resident_blocks']):.0f}"
        if rows:
            write_table("plan_a100", [r"$n$ & resident blocks & blocks per launch (library) & $\mu$s per matrix & best blocks per launch & $\mu$s per matrix & gain (\%) \\"],
                        rows, "@{}rrrrrrr@{}")

    # the same measurements with the current library (wave-aligned plan): library plan against the best of 11 settings, and the
    # per-matrix time against the batch size at the library's setting
    an2 = _csv(os.path.join(RAW2, "anomaly_times.csv"))
    plan2 = _csv(os.path.join(RAW2, "plan_times.csv"))
    if an2:
        def t2(tag):
            v = [_f(r["us_per_matrix"]) for r in an2 if r["tag"] == tag]
            return v[-1] if v else float("nan")
        pf["AnomNewOneK"] = f"{t2('auto_b1000'):.0f}"
        pf["AnomNewFull"] = f"{t2('auto_b14400'):.0f}"
        pf["AnomNewWave"] = f"{t2('fine_b648'):.0f}"
        pf["AnomNewWaveOver"] = f"{t2('fine_b649'):.0f}"
        pf["AnomNewEightK"] = f"{t2('auto_b8000'):.0f}"
        stair = sorted((int(r["batch"]), _f(r["us_per_matrix"])) for r in an2 if r["tag"].startswith(("fine_b", "rep1_b", "rep2_b", "rep3_b")))
        if stair:
            lo, hi = min(v for _, v in stair), max(v for _, v in stair)
            pf["AnomNewStairMin"], pf["AnomNewStairMax"] = f"{lo:.0f}", f"{hi:.0f}"
    if plan2:
        rows = []
        for n in (111, 128, 200, 400):
            auto = [r for r in plan2 if r["tag"] == f"plan_n{n}_auto"]
            if not auto:
                continue
            a = auto[-1]
            cand = [r for r in plan2 if r["tag"].startswith(f"plan_n{n}_bpl")]
            best = min(cand, key=lambda r: _f(r["us_per_matrix"])) if cand else a
            gain = 100 * (1 - _f(best["us_per_matrix"]) / _f(a["us_per_matrix"]))
            rows.append([str(n), num(_f(a["resident_blocks"]), 0), num(_f(a["blocks_per_launch"]), 0), num(_f(a["us_per_matrix"]), 1),
                         num(_f(best["blocks_per_launch"]), 0), num(_f(best["us_per_matrix"]), 1), num(gain, 0)])
            pf[f"PlanNewGain{n}"] = f"{gain:.0f}"
            pf[f"PlanNewAuto{n}"] = f"{_f(a['us_per_matrix']):.0f}"
            pf[f"PlanNewBest{n}"] = f"{_f(best['us_per_matrix']):.0f}"
            pf[f"PlanNewAutoBpl{n}"] = f"{_f(a['blocks_per_launch']):.0f}"
            pf[f"PlanNewBestBpl{n}"] = f"{_f(best['blocks_per_launch']):.0f}"
        if rows:
            write_table("plan_after_a100", [r"$n$ & resident blocks & blocks per launch (library) & $\mu$s per matrix & best blocks per launch & $\mu$s per matrix & gain (\%) \\"],
                        rows, "@{}rrrrrrr@{}")

    # ------------------------------------------------------------ phase profile
    PH = RAW2 if os.path.exists(os.path.join(RAW2, "phase_profile.csv")) else RAW
    ph = _csv(os.path.join(PH, "phase_profile.csv"))
    plain = {r["tag"]: _f(r["us_per_matrix"]) for r in _csv(os.path.join(PH, "phase_plain_times.csv"))}
    if ph:
        pcases = [("n80_b14400_auto", "$n=80$ default (shared), 14,400"), ("n80_b14400_global", "$n=80$ global, 14,400"),
                  ("n80_b108_auto", "$n=80$ default, 108 (one wave)"), ("n128_b14400_auto", "$n=128$, 14,400"),
                  ("n200_b14400_auto", "$n=200$, 14,400"), ("n200_b108_auto", "$n=200$, 108")]
        byt = {r["tag"]: r for r in ph}
        pcases = [c for c in pcases if c[0] in byt]
        spec = "@{}l" + "r" * len(pcases) + "@{}"
        parts = [("dgebal (permutation + scaling)", "dgebal"), ("dgehd2 (Hessenberg reduction)", "dgehd2"), ("QR iteration (DLAHQR)", "dlahqr"),
                 ("\\quad shifts and start search", "shifts"), ("\\quad reflector (serial)", "reflector"), ("\\quad apply from the left", "apply_left"),
                 ("\\quad apply from the right", "apply_right"), ("\\quad split test", "find_split"), ("load and norm", "load")]
        rows = []
        for lab, k in parts:
            rows.append([lab] + [num(100 * _f(byt[c[0]][k]) / _f(byt[c[0]]["total"]), 1) for c in pcases])
        rows.append([r"block residency (Mcycles per matrix)"] + [num(_f(byt[c[0]]["total"]) / 1e6, 2) for c in pcases])
        rows.append([r"blocks per SM"] + [num(_f(byt[c[0]]["occ"]), 0) for c in pcases])
        rows.append([r"instrumented kernel ($\mu$s per matrix)"] + [num(_f(byt[c[0]]["us_per_matrix_instrumented"]), 1) for c in pcases])
        rows.append([r"uninstrumented kernel ($\mu$s per matrix)"] + [num(plain.get(c[0], float("nan")), 1) for c in pcases])
        rows.append([r"QR iterations / bulge-chase steps"] + [f"{_f(byt[c[0]]['qr_its']):.0f} / {_f(byt[c[0]]['bulge_steps']):,.0f}".replace(",", "{,}") for c in pcases])
        write_table("prof_phase", [" & " + " & ".join(c[1] for c in pcases) + r" \\"], rows, spec)
        for c, key in (("n80_b14400_auto", "Eighty"), ("n80_b14400_global", "EightyGlobal"), ("n80_b108_auto", "EightyLatency"),
                       ("n128_b14400_auto", "OneTwentyEight"), ("n200_b14400_auto", "TwoHundred")):
            if c not in byt:
                continue
            r = byt[c]
            T = _f(r["total"])
            for k, nm in (("dgebal", "Balance"), ("dgehd2", "Hess"), ("dlahqr", "Qr"), ("reflector", "Refl"), ("apply_left", "Left"),
                          ("apply_right", "Right"), ("shifts", "Shifts")):
                pf["Ph" + nm + key] = f"{100 * _f(r[k]) / T:.0f}"
            pf["PhMatprod" + key] = f"{100 * (_f(r['dgehd2']) + _f(r['apply_left']) + _f(r['apply_right'])) / T:.0f}"
            pf["PhPerturb" + key] = f"{100 * (_f(r['us_per_matrix_instrumented']) / plain[c] - 1):.0f}" if c in plain else "--"
            pf["PhQrIts" + key] = f"{_f(r['qr_its']):.0f}"
        if "n80_b14400_auto" in byt and "n80_b108_auto" in byt:
            pf["PhResidencyRatio"] = f"{_f(byt['n80_b14400_auto']['total']) / _f(byt['n80_b108_auto']['total']):.2f}"
        # stacked bars
        labels = [c[1].replace("$", "") for c in pcases]
        fig, ax = plt.subplots(figsize=(3.6, 2.5))
        keys = [("dgebal", "balance", C["s3"]), ("dgehd2", "Hessenberg", C["openblas"]), ("reflector", "reflector (serial)", C["gpu"]),
                ("apply_left", "apply left", C["s1"]), ("apply_right", "apply right", "#8fb8ee"), ("shifts", "shifts, start", MUTED)]
        left = [0.0] * len(pcases)
        xs = list(range(len(pcases)))
        for k, lab, col in keys:
            vals = [100 * _f(byt[c[0]][k]) / _f(byt[c[0]]["total"]) for c in pcases]
            ax.bar(xs, vals, bottom=left, color=col, label=lab, width=0.7)
            left = [a + b for a, b in zip(left, vals)]
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{c[0].split('_')[0][1:]}\n{'wave' if 'b108' in c[0] else ('glob.' if 'global' in c[0] else 'tput')}" for c in pcases], fontsize=7)
        ax.set_ylabel("share of block residency (%)")
        ax.set_ylim(0, 100)
        ax.legend(fontsize=6.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.28))
        save(fig, "phase_profile")

    # ------------------------------------------------------------ MKL
    mk = {(int(r["n"]), r["impl"], int(r["threads"])): _f(r["us_per_matrix"]) for r in _csv(os.path.join(RAW, "cpu_sweep_mkl.csv"))}
    if mk:
        thr = max(k[2] for k in mk)
        nsl = sorted({k[0] for k in mk})
        ga = {n: (sweepA[n][3] or sweepA[n][2]) for n in nsl if n in sweepA}
        for tcount, name, tlabel in ((1, "mkl_one", "one thread"), (thr, "mkl_all", f"{thr} threads")):
            rows = []
            for n in nsl:
                o, ref, ob, eg = (cpu.get((n, i, tcount)) for i in ("ours", "ref", "openblas", "eigen"))
                m, ml, mlk = mk.get((n, "mkl", tcount)), mk.get((n, "mkl_lahqr", tcount)), mk.get((n, "mkl_lapacke", tcount))
                oo = mk.get((n, "ours", tcount))
                best = min(v for v in (o, ref, ob, eg, m, ml) if v)
                cells = [str(n)]
                for v in (o, ref, ob, m, ml):
                    s = num(v, 1) if v and v < 1000 else (num(v, 0) if v else "--")
                    cells.append((r"\textbf{" + s + "}") if v and abs(v - best) < 1e-9 else s)
                cells.append(num(o / m, 2) if o and m else "--")
                cells.append(num(m / ga[n], 1) if m and n in ga else "--")
                rows.append(cells)
            write_table(name, [r"$n$ & port & reference LAPACK & OpenBLAS & MKL \texttt{dgeev} & MKL pipeline & port / MKL & MKL / A100 \\"],
                        rows, "@{}rrrrrrrr@{}")
        for n, key in ((16, "Sixteen"), (32, "ThirtyTwo"), (64, "SixtyFour"), (80, "Eighty"), (128, "OneTwentyEight"), (200, "TwoHundred"), (400, "FourHundred")):
            for tcount, tk in ((1, "One"), (thr, "All")):
                m, o = mk.get((n, "mkl", tcount)), cpu.get((n, "ours", tcount))
                if m:
                    pf[f"Mkl{tk}{key}"] = f"{m:.1f}" if m < 1000 else f"{m:,.0f}".replace(",", "{,}")
                    pf[f"MklPortRatio{tk}{key}"] = f"{o / m:.2f}" if o else "--"
                    if tk == "All" and n in ga:
                        pf[f"AVsMkl{key}"] = f"{m / ga[n]:.1f}"
        allr = [cpu[(n, "ours", thr)] / mk[(n, "mkl", thr)] for n in nsl if (n, "mkl", thr) in mk and (n, "ours", thr) in cpu]
        oner = [cpu[(n, "ours", 1)] / mk[(n, "mkl", 1)] for n in nsl if (n, "mkl", 1) in mk and (n, "ours", 1) in cpu]
        if allr:
            pf["MklPortRatioAllMin"], pf["MklPortRatioAllMax"] = f"{min(allr):.2f}", f"{max(allr):.2f}"
            pf["MklPortRatioOneMin"], pf["MklPortRatioOneMax"] = f"{min(oner):.2f}", f"{max(oner):.2f}"
        arat = [mk[(n, "mkl", thr)] / ga[n] for n in nsl if (n, "mkl", thr) in mk and n in ga]
        pf["AVsMklMin"], pf["AVsMklMax"] = f"{min(arat):.1f}", f"{max(arat):.1f}"
        # does MKL's own number of "ours" agree with the first run (same binary design)? report the spread
        sp = [abs(mk[(n, "ours", t)] / cpu[(n, "ours", t)] - 1) for n in nsl for t in (1, thr) if (n, "ours", t) in mk and (n, "ours", t) in cpu]
        if sp:
            pf["MklOursSpread"] = f"{100 * max(sp):.0f}"
        # best CPU over all solvers incl. MKL, all threads, over the A100
        bests = []
        for n in nsl:
            v = [x for x in (cpu.get((n, i, thr)) for i in ("ours", "ref", "openblas", "eigen")) if x] + [mk[(n, i, thr)] for i in ("mkl", "mkl_lahqr") if (n, i, thr) in mk]
            if n in ga and v:
                bests.append(min(v) / ga[n])
        if bests:
            pf["ABestCpuMklMin"], pf["ABestCpuMklMax"] = f"{min(bests):.1f}", f"{max(bests):.1f}"
        rnd = {(r["impl"], int(r["threads"])): _f(r["us_per_matrix"]) for r in _csv(os.path.join(RAW, "cpu_random80_mkl.csv"))}
        for (impl, t), v in rnd.items():
            if impl in ("mkl", "ours"):
                pf[f"Rnd{impl.capitalize()}{'One' if t == 1 else 'All'}"] = f"{v:.1f}"
        sc = _csv(os.path.join(RAW, "cpu_scaling_mkl.csv"))
        if sc:
            scd = {(r["impl"], int(r["threads"])): _f(r["us_per_matrix"]) for r in sc}
            tt = sorted({k[1] for k in scd})
            rows = [[str(t), num(scd[("ours", t)], 1), num(scd[("mkl", t)], 1), num(scd[("ours", t)] / scd[("mkl", t)], 2),
                     num(scd[("mkl", 1)] / scd[("mkl", t)], 1)] for t in tt if ("ours", t) in scd and ("mkl", t) in scd]
            write_table("mkl_scaling", [r"threads & port & MKL \texttt{dgeev} & port / MKL & MKL speed-up \\"], rows, "@{}rrrrr@{}")
    # MKL CNR
    cb = os.path.join(RAW, "mkl_cbwr.txt")
    if os.path.exists(cb):
        txt = open(cb, encoding="utf-8").read()
        runs = re.findall(r"bench_mkl_cbwr: n=(\d+) batch=(\d+) gen=\S+; (.*)\n\s+MKL_CBWR env=([^;]+); branch in effect: ([^;]+); MKL failures (\d+)\n\s+MKL digest (\w+)\s+port digest (\w+)\s+matrices with MKL bits == port bits: (\d+) of (\d+)\s+MKL ([0-9.]+) us/matrix", txt)
        cmps = re.findall(r"cmp (\S+) vs (\S+): n=(\d+) batch=(\d+), matrices with different eigenvalue bits: (\d+) \(([0-9.]+)%\), of which with a different eigenvalue order: (\d+); max \|dlambda\| / spectral radius \(matched\) (\S+)", txt)
        rows = []

        def nm(path, n):
            base = os.path.basename(path)[:-4]
            m = re.match(r"mkl_thr(\d+)$", base)
            if m:
                return f"default branch, {m.group(1)} thread" + ("s" if m.group(1) != "1" else "")
            base = base[len("mkl_n" + n + "_"):]
            return base[: -len("_STRICT")] + ",STRICT" if base.endswith("_STRICT") else base

        for a, b, n, bt, d, p, ro, w in cmps:
            rows.append([n, nm(a, n).replace("_", r"\_"), nm(b, n).replace("_", r"\_"), f"{d} of {bt}", f"{ro}", f"{_f(w):.1e}"])
        if rows:
            write_table("mkl_cbwr", [r"$n$ & \texttt{MKL\_CBWR} A & B & matrices with different bits & of which reordered & max $|\Delta\lambda|/\rho$ \\"], rows, "@{}rllrrr@{}")
        cross = [(a, b, n, float(p), _f(w)) for a, b, n, bt, d, p, ro, w in cmps if "thr" not in a and "STRICT" not in a + b]
        if cross:
            pf["CbwrCrossBranchDiffPct"] = f"{min(c[3] for c in cross):.0f}"   # smallest share of matrices whose bits differ between two branches
            pf["CbwrCrossBranchMaxRel"] = f"{max(c[4] for c in cross):.1e}"
        for a, b, n, bt, d, p, ro, w in cmps:
            if "STRICT" in a + b:
                pf["CbwrStrictDiffPctN" + n] = p
        tm = {}
        for n, bt, ver, env, br, fail, dg, pdg, same, tot, us in runs:
            tm[(n, env.strip())] = _f(us)
            pf.setdefault("MklVersion", ver.split(",")[0].replace("Intel oneMKL ", ""))
            pf.setdefault("MklSameAsPort", same)
            pf.setdefault("MklFailures", fail)
        if ("80", "COMPATIBLE") in tm and ("80", "AUTO") in tm:
            pf["CbwrCompatSlowdown"] = f"{tm[('80', 'COMPATIBLE')] / tm[('80', 'AUTO')]:.2f}"
            pf["CbwrAutoUs"] = f"{tm[('80', 'AUTO')]:.0f}"
            pf["CbwrCompatUs"] = f"{tm[('80', 'COMPATIBLE')]:.0f}"
        thr_c = re.findall(r"cmp /tmp/mkl_thr1.bin vs /tmp/mkl_thr(\d+).bin: n=(\d+) batch=(\d+), matrices with different eigenvalue bits: (\d+) \(([0-9.]+)%\)", txt)
        if thr_c:
            pf["CbwrThreadsDiffPct"] = f"{max(float(x[4]) for x in thr_c):.0f}"

    # ------------------------------------------------------------ energy
    en = _csv(os.path.join(RAW2 if os.path.exists(os.path.join(RAW2, "energy.csv")) else RAW, "energy.csv"))
    if en:
        agg = {}
        for r in en:
            k = re.sub(r"_r\d+$", "", r["tag"])
            agg.setdefault(k, []).append(r)

        def med(rows, key):
            v = sorted(_f(r[key]) for r in rows)
            return v[len(v) // 2]

        lab = {"dense80_auto": "dense kernel, default (shared), $n=80$", "dense80_global": "dense kernel, global path, $n=80$",
               "dense80_fma": "dense kernel, FMA build, $n=80$", "ea80_s1e-3": "EA kernel with certificate, $s=10^{-3}$",
               "ea80_s1": "EA kernel with certificate, $s=1$", "eadense80_s1e-3": "EA + dense fallback (driver), $s=10^{-3}$",
               "eadense80_s1": "EA + dense fallback (driver), $s=1$", "dense200_auto": "dense kernel, $n=200$", "dense16_auto": "dense kernel, $n=16$"}
        rows = []
        for k in lab:
            if k not in agg:
                continue
            rr = agg[k]
            us = 1e6 * med(rr, "seconds") / med(rr, "matrices")
            rows.append([lab[k], num(us, 2), num(med(rr, "mean_w"), 0), num(med(rr, "uj_per_matrix"), 0), num(med(rr, "uj_net_per_matrix"), 0)])
            key = k.replace("-", "m").replace("e", "E") if False else re.sub(r"[^A-Za-z0-9]", "", k.replace("1e-3", "Small").replace("dense80_auto", "DenseEighty").replace("dense80_global", "DenseEightyGlobal").replace("dense80_fma", "DenseEightyFma").replace("eadense80_sSmall", "DriverSmall").replace("eadense80_s1", "DriverOne").replace("ea80_sSmall", "EaSmall").replace("ea80_s1", "EaOne").replace("dense200_auto", "DenseTwoHundred").replace("dense16_auto", "DenseSixteen"))
            pf["EnergyUj" + key] = f"{med(rr, 'uj_per_matrix'):.0f}"
            pf["EnergyNetUj" + key] = f"{med(rr, 'uj_net_per_matrix'):.0f}"
            pf["EnergyW" + key] = f"{med(rr, 'mean_w'):.0f}"
            pf["EnergyIdleW"] = f"{med(rr, 'idle_w'):.0f}"
        # CPU energy is not reported: RAPL is not exposed by the VM (rapl_check.txt) and a model is not evidence.
        if rows:
            write_table("energy", [r"workload (A100, 14,400 matrices per batch unless stated) & $\mu$s per matrix & mean board power (W) & $\mu$J per matrix & $\mu$J net of idle \\"],
                        rows, "@{}lrrrr@{}")
        if "dense80_auto" in agg and "eadense80_s1e-3" in agg:
            pf["EnergyDriverGain"] = f"{med(agg['dense80_auto'], 'uj_per_matrix') / med(agg['eadense80_s1e-3'], 'uj_per_matrix'):.1f}"
        if "dense80_auto" in agg and "ea80_s1e-3" in agg:
            pf["EnergyEaGain"] = f"{med(agg['dense80_auto'], 'uj_per_matrix') / med(agg['ea80_s1e-3'], 'uj_per_matrix'):.1f}"
    rapl = os.path.join(RAW, "rapl_check.txt")
    if os.path.exists(rapl):
        t = open(rapl, encoding="utf-8").read()
        pf["RaplAvailable"] = "yes" if "energy_uj" in t and "No such file" not in t.split("--- msr")[0] else "no"
    dig = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]
    for k, v in pf.items():   # macro names cannot contain digits
        N["pf" + re.sub(r"\d", lambda m: dig[int(m.group())], k)] = v
    print(f"make_figures_profile: {len(pf)} macros (prefix pf)")
