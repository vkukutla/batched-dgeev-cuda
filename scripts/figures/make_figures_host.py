"""Tables and macros of the host-interface job on the A100 cloud VM (results/a100_host/, scripts/cloud/hostapi.sh):

  launch plan before/after the wave alignment (old plan = frozen kernel in bench/legacy), whole-wave sweep, transfer overlap
  (bench_overlap: single / kernel only / pipelined), chunk and depth sweep behind the defaults, hybrid throughput probe.

Called from make_figures.py (cloud pass only): `make_figures_host.build(N, save, plt, C, INK, MUTED)`. Macros carry the prefixes
host (launch plan, overlap) and hybrid (probe); tables go to results/derived/tables/. Nothing is read from outside the repository.
Environment: MF_HOST = directory under results/ (default a100_host), MF_HOST_AFTER = optional second directory with the
overlap rows measured after the pipeline chunk-alignment fix (default a100_host2).
"""
import csv
import os
import re
import statistics

from make_figures_ea import LOCAL_RES, PLAT, write_table

DIG = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]
ORD = {8: "Eight", 16: "Sixteen", 32: "ThirtyTwo", 48: "FortyEight", 64: "SixtyFour", 80: "Eighty", 100: "Hundred",
       111: "OneEleven", 128: "OneTwentyEight", 200: "TwoHundred", 400: "FourHundred"}


def _csv(p):
    return list(csv.DictReader(open(p, encoding="utf-8"))) if os.path.exists(p) else []


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def th(x, d=0):
    """Number with a LaTeX thousands separator."""
    return f"{x:,.{d}f}".replace(",", "{,}")


def us(x):
    return th(x, 1 if x < 100 else 0)


def r0(x):
    """Rounded to an integer, never -0."""
    v = round(x)
    return str(int(v) if v else 0)


def nm(n):
    return ORD.get(n, str(n))


def build(N, save, plt, C, INK, MUTED):
    if PLAT != "cloud":
        return
    RAW = os.path.join(LOCAL_RES, os.environ.get("MF_HOST", "a100_host"), "raw")
    if not os.path.isdir(RAW):
        print("make_figures_host: no", RAW)
        return
    h = {}   # macros with their final names (host..., hybrid...)

    # ------------------------------------------------------------ launch plan before / after
    agg = {}
    for r in _csv(os.path.join(RAW, "launch_plan_times.csv")):
        m = re.match(r"r(\d+)_(old|new)_n(\d+)_b(\d+)$", r["tag"])
        if m:
            a = agg.setdefault((int(m.group(3)), int(m.group(4)), m.group(2)),
                               {"t": [], "bpl": int(r["blocks_per_launch"]), "res": int(r["resident_blocks"]), "st": r["storage"]})
            a["t"].append(_f(r["us_per_matrix"]))
    tab = []
    for n, b in sorted({(k[0], k[1]) for k in agg}):
        if (n, b, "old") not in agg or (n, b, "new") not in agg:
            continue
        o, w = agg[(n, b, "old")], agg[(n, b, "new")]
        to, tn = statistics.median(o["t"]), statistics.median(w["t"])
        gain = 100.0 * (1.0 - tn / to)
        spread = max((max(a["t"]) - min(a["t"])) / statistics.median(a["t"]) for a in (o, w))
        tab.append((n, b, o, w, to, tn, gain, spread))
        k = nm(n) + ("Full" if b == 14400 else "OneK")
        h["hostPlanGain" + k] = r0(gain)
        h["hostPlanOld" + k] = f"{to:.0f}"
        h["hostPlanNew" + k] = f"{tn:.0f}"
    if tab:
        write_table("plan_ab_a100",
                    [r"$n$ & batch & resident & \multicolumn{2}{c}{blocks per launch} & \multicolumn{2}{c}{$\mu$s per matrix} & gain \\",
                     r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
                     r" & & blocks & before & after & before & after & (\%) \\"],
                    [" & ".join([str(n), th(b), str(o["res"]), th(o["bpl"]), th(w["bpl"]), us(to), us(tn), r0(g)]) + r" \\"
                     for (n, b, o, w, to, tn, g, sp) in tab], "@{}rrrrrrrr@{}")
        h["hostPlanSpreadMax"] = f"{100 * max(t[7] for t in tab if t[0] >= 111):.1f}"
        glob = [t for t in tab if t[0] >= 111]
        h["hostPlanGainMaxGlobal"] = f"{max(t[6] for t in glob):.0f}"
        h["hostPlanGainMinGlobal"] = f"{min(t[6] for t in glob):.0f}"
        shared = [t for t in tab if t[0] < 111]
        h["hostPlanSharedWorst"] = f"{min(t[6] for t in shared):.1f}"
        h["hostPlanSharedBest"] = f"{max(t[6] for t in shared):.1f}"

    # whole-wave sweep (new build; for n = 111, 128 the wave of the 64-matrix probe was one block per SM)
    byn = {}
    wf = os.path.join(RAW, "launch_plan_waves.csv")   # written without a header line
    cols = "tag,n,batch,storage,threads,resident_blocks,blocks_per_launch,launches,us_per_matrix".split(",")
    for r in (csv.DictReader(open(wf, encoding="utf-8"), fieldnames=cols) if os.path.exists(wf) else []):
        m = re.match(r"waves_n(\d+)_k(\d+)$", r["tag"])
        if m and int(r["blocks_per_launch"]) % int(r["resident_blocks"]) == 0:
            byn.setdefault(int(m.group(1)), {})[int(m.group(2))] = (_f(r["us_per_matrix"]), int(r["blocks_per_launch"]))
    for n, d in byn.items():
        if 1 in d:
            h["hostWaveOneExcess" + nm(n)] = f"{100 * (d[1][0] / min(v[0] for v in d.values()) - 1):.1f}"

    # ------------------------------------------------------------ transfer overlap
    def overlap_rows(path):
        return _csv(path)

    # final numbers: the run after the pipeline fix (a100_host2) if it exists, else the first run (a100_host)
    RAW2 = os.path.join(LOCAL_RES, os.environ.get("MF_HOST_AFTER", "a100_host2"), "raw")
    ov = overlap_rows(os.path.join(RAW2, "overlap.csv")) or overlap_rows(os.path.join(RAW, "overlap.csv"))
    if ov:
        def pick(rows, n, b, row, depth=None):
            for r in rows:
                if int(r["n"]) == n and int(r["batch"]) == b and r["row"].startswith(row) and (depth is None or int(r["depth"]) == depth):
                    return r
            return None
        trows = []
        for b in (14400, 1000):
            for n in sorted({int(r["n"]) for r in ov}):
                s, d = pick(ov, n, b, "single"), pick(ov, n, b, "device")
                p = {k: pick(ov, n, b, "pipelined", k) for k in (1, 2, 3)}
                if not (s and d and p[3]):
                    continue
                ts, td = _f(s["median_us_per_matrix"]), _f(d["median_us_per_matrix"])
                t2, t3 = _f(p[2]["median_us_per_matrix"]), _f(p[3]["median_us_per_matrix"])
                best = min(t2, t3)
                removed = 100 * (ts - best) / (ts - td) if ts > td else float("nan")
                trows.append((n, b, ts, t2, t3, td, 100 * (1 - best / ts), removed, ts / td))
                if b == 14400:
                    k = nm(n)
                    h["hostSingle" + k] = f"{ts:.1f}"
                    h["hostPipe" + k] = f"{t3:.1f}"
                    h["hostPipeBest" + k] = f"{best:.1f}"
                    h["hostDevice" + k] = f"{td:.1f}"
                    h["hostRemoved" + k] = f"{removed:.0f}"
                    h["hostXferShare" + k] = f"{100 * (ts / td - 1):.0f}"
                    h["hostPipeGain" + k] = f"{100 * (1 - best / ts):.0f}"
        if trows:
            write_table("overlap_a100",
                        [r"$n$ & batch & single stream & depth 2 & depth 3 & kernel only & gain (\%) & pipelined / kernel only \\"],
                        [" & ".join([str(n), th(b), us(ts), us(t2), us(t3), us(td), r0(g), f"{min(t2, t3) / td:.2f}"]) + r" \\"
                         for (n, b, ts, t2, t3, td, g, rm, _) in trows], "@{}rrrrrrrr@{}")
            fr = [t for t in trows if t[1] == 14400]
            h["hostXferShareMin"] = f"{min(100 * (t[8] - 1) for t in fr):.0f}"
            h["hostXferShareMax"] = f"{max(100 * (t[8] - 1) for t in fr):.0f}"
        bits = [r for r in ov if r["row"].startswith("pipelined")]
        h["hostBitsAll"] = "yes" if bits and all(r["bits_equal_single"] == "1" for r in bits) else "no"

    # chunk and depth sweep behind the defaults (median us per matrix; chunk 0 = the automatic size)
    ch = {}
    for c in (0, 250, 500, 1000, 2000, 4000):
        for r in _csv(os.path.join(RAW, f"overlap_chunk{c}.csv")):
            if r["row"].startswith("pipelined"):
                ch[(int(r["n"]), c, int(r["depth"]))] = (_f(r["median_us_per_matrix"]), int(r["chunk"]))
    if ch:
        ns = sorted({k[0] for k in ch})
        cs = sorted({k[1] for k in ch})
        ds = sorted({k[2] for k in ch})
        lines = []
        for n in ns:
            for d in ds:
                cells = []
                for c in cs:
                    v = ch.get((n, c, d))
                    best = min(x[0] for k, x in ch.items() if k[0] == n)
                    t = us(v[0]) if v else ""
                    cells.append(r"\textbf{" + t + "}" if v and v[0] == best else t)
                lines.append(" & ".join([str(n) if d == ds[0] else "", str(d)] + cells) + r" \\")
            lines.append(r"\addlinespace")
        write_table("overlap_chunks_a100",
                    [r"$n$ & depth & " + " & ".join(("auto" if c == 0 else th(c)) for c in cs) + r" \\"],
                    lines[:-1], "@{}rr" + "r" * len(cs) + "@{}")
        for n in ns:
            bv, bk = min(((v[0], k) for k, v in ch.items() if k[0] == n))
            h["hostChunkBestUs" + nm(n)] = f"{bv:.1f}"
            h["hostChunkBestChunk" + nm(n)] = str(ch[bk][1])
            h["hostChunkBestDepth" + nm(n)] = str(bk[2])
            auto3 = ch.get((n, 0, 3))
            if auto3:
                h["hostChunkAutoThree" + nm(n)] = f"{auto3[0]:.1f}"
                h["hostChunkAutoLoss" + nm(n)] = f"{100 * (auto3[0] / bv - 1):.1f}"

    # chunk_residents sweep after the chunk alignment fix (second run): depth 2, 3, 4 x 1, 2, 4 resident waves per chunk
    cr = {}
    for c in (1, 2, 4):
        for r in _csv(os.path.join(RAW2, f"overlap_cr{c}.csv")):
            if r["row"].startswith("pipelined"):
                cr[(int(r["n"]), int(r["depth"]), c)] = (_f(r["median_us_per_matrix"]), int(r["chunk"]))
    if cr:
        lines = []
        for n in sorted({k[0] for k in cr}):
            for d in (2, 3, 4):
                best = min(v[0] for k, v in cr.items() if k[0] == n)
                cells = [(r"\textbf{" + us(cr[(n, d, c)][0]) + "}") if cr[(n, d, c)][0] == best else us(cr[(n, d, c)][0]) for c in (1, 2, 4)]
                lines.append(" & ".join([str(n) if d == 2 else "", str(d)] + cells + [th(cr[(n, d, 1)][1])]) + r" \\")
            lines.append(r"\addlinespace")
        write_table("overlap_cr_a100", [r"$n$ & depth & 1 wave & 2 waves & 4 waves & chunk (1 wave) \\"], lines[:-1], "@{}rrrrrr@{}")
        for n in sorted({k[0] for k in cr}):
            h["hostCrOne" + nm(n)] = f"{cr[(n, 3, 1)][0]:.1f}"
            h["hostCrFour" + nm(n)] = f"{cr[(n, 3, 4)][0]:.1f}"
            h["hostCrGain" + nm(n)] = f"{100 * (1 - cr[(n, 3, 1)][0] / cr[(n, 3, 4)][0]):.1f}"
        h["hostChunkResidents"] = "1"
        h["hostDepth"] = "3"

    # ------------------------------------------------------------ hybrid probe
    hy = _csv(os.path.join(RAW, "hybrid_probe.csv"))
    # n = 200 with all 14,400 matrices (the first run was cut to 10,066 by the default --max-bytes): rerun in results/<MF_GPU>
    hy2 = _csv(os.path.join(LOCAL_RES, os.environ.get("MF_GPU", "a100_sweep2"), "raw", "hybrid_probe_n200_full.csv"))
    if hy2:
        hy = [r for r in hy if int(r["n"]) != 200] + hy2
    if hy:
        lines = []
        for n in sorted({int(r["n"]) for r in hy}):
            rows_n = [r for r in hy if int(r["n"]) == n]
            ref = [r for r in rows_n if r["row"].startswith("gpu")]
            if not ref:
                continue
            tg = _f(ref[0]["median_us_per_matrix"])
            for r in rows_n:
                t = _f(r["median_us_per_matrix"])
                lab = r["row"].replace("_", r"\_").replace("%", r"\%")
                lines.append(" & ".join([str(n), lab, us(t), f"{t / tg:.2f}", th(_f(r["cpu_matrices"]))]) + r" \\")
            k = nm(n)
            h["hybridGpu" + k] = f"{tg:.1f}"
            for lab, key in (("hybrid dynamic", "Dyn"), ("probe", "Probe")):
                rr = [r for r in rows_n if r["row"].startswith(lab)]
                if rr:
                    h[f"hybrid{key}{k}"] = f"{_f(rr[0]['median_us_per_matrix']):.1f}"
            pr = [r for r in rows_n if r["row"].startswith("probe")]
            if pr:
                h["hybridDecision" + k] = {"0": "work stealing", "1": "GPU only", "2": "CPU kept"}.get(pr[0]["decision"], "?")
                h["hybridShare" + k] = f"{100 * _f(pr[0]['share_used']):.1f}"
        write_table("hybrid_probe_a100", [r"$n$ & row & $\mu$s per matrix & against GPU only & CPU matrices \\"], lines, "@{}rlrrr@{}")

    thr = []
    for t in (1, 4, 10):
        rr = _csv(os.path.join(RAW, f"hybrid_probe_t{t}.csv"))
        g = [r for r in rr if r["row"].startswith("gpu")]
        d = [r for r in rr if r["row"].startswith("hybrid dynamic")]
        pr = [r for r in rr if r["row"].startswith("probe")]
        if g and d and pr:
            tg = _f(g[0]["median_us_per_matrix"])
            dec = {"0": "work stealing", "1": "CPU retired", "2": "CPU kept"}.get(pr[0]["decision"], "?")
            thr.append(" & ".join([str(t), f"{100 * _f(pr[0]['share_used']):.1f}", us(tg), us(_f(d[0]["median_us_per_matrix"])),
                                   us(_f(pr[0]["median_us_per_matrix"])), dec]) + r" \\")
            h[f"hybridThreadsProbe{t}"] = f"{_f(pr[0]['median_us_per_matrix']):.1f}"
            h[f"hybridThreadsGpu{t}"] = f"{tg:.1f}"
    if thr:
        write_table("hybrid_threads_a100", [r"CPU threads & CPU share (\%) & GPU only & work stealing & probe & probe decision \\"], thr, "@{}rrrrrl@{}")

    for k, v in h.items():   # macro names cannot contain digits
        N[re.sub(r"\d", lambda m: DIG[int(m.group())], k)] = v
    print(f"make_figures_host: {len(h)} macros (prefixes host, hybrid)")
