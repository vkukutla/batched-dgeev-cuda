#!/usr/bin/env python3
"""Condense the Nsight Compute raw-page CSV exports of results/<TAG>/ncu/ into two small tables.

  python scripts/profile/ncu_summary.py results/a100_profile

writes  <dir>/ncu_summary.csv   one row per profiled kernel launch (metrics below)
        <dir>/ncu_stalls.csv    warp stall reasons of every launch (average warps stalled per issue-active cycle and share)

Definitions (all from the ncu metrics named in the column header comments below; none is derived from timing):
  us_per_matrix           gpu__time_duration / grid size (blocks = matrices)
  occ_theory_pct          sm__maximum_warps_per_active_cycle_pct (resident warps allowed by registers / shared memory / block size)
  occ_achieved_pct        sm__warps_active.avg.pct_of_peak_sustained_active
  sm_active_frac          sm__cycles_active.avg / sm__cycles_elapsed.avg (fraction of the launch during which an SM had work;
                          below 1 = launch tail or an under-filled GPU)
  fp64_pipe_pct           sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active (FP64 pipe issue, of the SM's peak)
  issue_active_pct        smsp__issue_active.avg.pct_of_peak_sustained_active
  l1_hit_pct, l2_hit_pct  l1tex__t_sector_hit_rate.pct, lts__t_sector_hit_rate.pct (global/local traffic through L1; L2 sectors)
  dram_read_mb, dram_write_mb, l2_gb
  fp64_thread_ops_per_matrix_m   (dadd + dmul + 2 dfma) thread instructions of the launch / matrices, in millions: what the
                          hardware executed, counting the redundant per-thread copies of scalar work
  useful_flops_per_matrix_m      the exact add/sub/mul/div/sqrt count of the CPU core for this order (flops_<family>.csv)
  useful_gflops, pct_of_peak     useful flops x matrices / duration, and its share of the 9.7 TFLOP/s FP64 peak (non-tensor FMA)
  fp64_ops_gflops         executed FP64 thread ops / duration (the same with redundancy counted)
"""
import csv
import glob
import os
import re
import sys

PEAK_GFLOPS = 9746.0  # 108 SMs x 32 FP64 FMA lanes x 2 flop x 1.41 GHz; NVIDIA states 9.7 TFLOP/s


def num(x):
    try:
        return float(str(x).replace(",", ""))
    except ValueError:
        return float("nan")


def unit_factor(unit, to):
    # ncu prints times in ms/us/ns, bytes in Mbyte/Gbyte/Kbyte/byte
    f = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "usecond": 1e-6, "msecond": 1e-3, "ns": 1e-9, "nsecond": 1e-9, "second": 1.0,
         "byte": 1.0, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "KB": 1e3, "MB": 1e6, "GB": 1e9}
    return f.get(unit, 1.0)


def flops_table(d):
    t = {}
    for fn in glob.glob(os.path.join(d, "flops_dpr1_lin_s1_d1.csv")):
        for r in csv.DictReader(open(fn)):
            if r["flops_per_matrix"]:
                t[int(r["n"])] = float(r["flops_per_matrix"])
    return t


def main(d):
    flops = flops_table(d)
    out_rows, stall_rows = [], []
    for fn in sorted(glob.glob(os.path.join(d, "ncu", "*.raw.csv"))):
        case = os.path.basename(fn)[: -len(".raw.csv")]
        rows = list(csv.reader(open(fn, encoding="utf-8")))
        if len(rows) < 3:
            continue
        h, u = rows[0], rows[1]
        idx = {k: i for i, k in enumerate(h)}
        for lid, v in enumerate(rows[2:]):
            def g(k, default=float("nan")):
                return num(v[idx[k]]) if k in idx else default

            def gu(k):  # value in SI units
                if k not in idx:
                    return float("nan")
                return num(v[idx[k]]) * unit_factor(u[idx[k]], None)

            name = v[idx["Kernel Name"]]
            path = "global" if "<1>" in name else "shared"
            grid = g("launch__grid_size")
            dur = gu("gpu__time_duration.sum")
            m = re.search(r"n(\d+)", case)
            n = int(m.group(1)) if m else 0
            dadd, dmul, dfma = g("sm__sass_thread_inst_executed_op_dadd_pred_on.sum"), g("sm__sass_thread_inst_executed_op_dmul_pred_on.sum"), g("sm__sass_thread_inst_executed_op_dfma_pred_on.sum")
            ops = dadd + dmul + 2 * dfma
            fl = flops.get(n, float("nan"))
            useful = fl * grid / dur / 1e9 if dur > 0 else float("nan")
            row = dict(
                case=case, launch=lid, n=n, path=path, grid=int(grid), block=int(g("launch__block_size")),
                regs=int(g("launch__registers_per_thread")), smem_kb=round(g("launch__shared_mem_per_block_dynamic"), 1),
                blocks_per_sm_limit=int(min(g("launch__occupancy_limit_registers"), g("launch__occupancy_limit_shared_mem"),
                                            g("launch__occupancy_limit_warps"), g("launch__occupancy_limit_blocks"))),
                waves=round(g("launch__waves_per_multiprocessor"), 2),
                duration_ms=round(dur * 1e3, 3), us_per_matrix=round(dur * 1e6 / grid, 3),
                occ_theory_pct=round(g("sm__maximum_warps_per_active_cycle_pct"), 1),
                occ_achieved_pct=round(g("sm__warps_active.avg.pct_of_peak_sustained_active"), 1),
                sm_active_frac=round(g("sm__cycles_active.avg") / g("sm__cycles_elapsed.avg"), 3),
                fp64_pipe_pct=round(g("sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active"), 1),
                issue_active_pct=round(g("smsp__issue_active.avg.pct_of_peak_sustained_active"), 1),
                l1_hit_pct=round(g("l1tex__t_sector_hit_rate.pct"), 1), l2_hit_pct=round(g("lts__t_sector_hit_rate.pct"), 1),
                dram_read_mb=round(gu("dram__bytes_read.sum") / 1e6, 1), dram_write_mb=round(gu("dram__bytes_write.sum") / 1e6, 1),
                l2_gb=round(gu("lts__t_bytes.sum") / 1e9, 2),
                threads_per_warp_inst=round(g("smsp__thread_inst_executed_per_inst_executed.ratio"), 2),
                fp64_thread_ops_per_matrix_m=round(ops / grid / 1e6, 3),
                useful_flops_per_matrix_m=round(fl / 1e6, 3) if fl == fl else "",
                useful_gflops=round(useful, 1) if useful == useful else "",
                pct_of_peak=round(100 * useful / PEAK_GFLOPS, 2) if useful == useful else "",
                fp64_ops_gflops=round(ops / dur / 1e9, 1) if dur > 0 else "",
            )
            out_rows.append(row)
            stalls = {}
            for k in idx:
                mm = re.match(r"smsp__average_warps_issue_stalled_(.+)_per_issue_active\.ratio", k)
                if mm:
                    stalls[mm.group(1)] = g(k)
            tot = sum(stalls.values())
            for r_, x in sorted(stalls.items(), key=lambda t: -t[1]):
                stall_rows.append(dict(case=case, launch=lid, reason=r_, warps_per_issue=round(x, 4), share_pct=round(100 * x / tot, 2)))
    with open(os.path.join(d, "ncu_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    with open(os.path.join(d, "ncu_stalls.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case", "launch", "reason", "warps_per_issue", "share_pct"])
        w.writeheader()
        w.writerows(stall_rows)
    print(f"{len(out_rows)} launches, {len(stall_rows)} stall rows")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/a100_profile")
