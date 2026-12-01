#!/usr/bin/env python3
"""Scatter data and summary for 'dense path on wide DPR1 matrices is conditioning, not a bug'.

Inputs
  COND.csv   tests/validation/dpr1_conditioning output (kappa, first-order prediction, EA-vs-dense difference)
  TRUTH.csv  results/ea_truth.csv (errors of EA and of the dense kernel against 50-digit references, 5 matrices per configuration)
  EAFMA.csv  results/raw/ea_fma.csv (full-batch bench_ea table: accepted_over_1e8, tol_violations, maxrel_accepted)
Outputs
  OUT_PREFIX.csv      one row per dumped matrix: x = pred_rel (u ||H||_F kappa_i / |lambda_i|, max over i),
                      y = EA-vs-dense difference, plus the truth errors where available
  OUT_PREFIX_summary.txt   the summary numbers (quoted in README.md)
  OUT_PREFIX.png      scatter (log-log) if matplotlib is available
Usage: dense_conditioning_scatter.py COND.csv TRUTH.csv EAFMA.csv OUT_PREFIX
"""
import sys
import numpy as np
import pandas as pd


def band(name):
    for b in ("lin", "log4", "wide7"):
        if name.startswith("dpr1_" + b + "_"):
            return b
    return "?"


def main():
    cond = pd.read_csv(sys.argv[1])
    truth = pd.read_csv(sys.argv[2])
    ea = pd.read_csv(sys.argv[3])
    out = sys.argv[4]
    cond["band"] = cond.config.map(band)
    m = cond.merge(truth[["config", "matrix", "ea_err", "dgeev_err"]], on=["config", "matrix"], how="left")
    m.to_csv(out + ".csv", index=False, float_format="%.6g")
    lines = []
    P = lines.append
    P(f"matrices with condition numbers: {len(cond)} in {cond.config.nunique()} configurations (first 20 matrices of each bench_ea configuration)")
    P(f"matrices with a 50-digit truth error: {m.dgeev_err.notna().sum()}")
    P("")
    P("per band: kappa_max (max over matrices of max_i kappa_i), median of the prediction, max of diff/pred, max of diff_over_bound10")
    for b, g in m.groupby("band"):
        P(f"  {b:6s} kappa_max {g.kappa_max.max():.3g}  median pred_rel {g.pred_rel.median():.3g}  max diff/pred {g.diff_over_pred.max():.3g}  "
          f"max diff/bound10 {g.diff_over_bound10.max():.3g}")
    P("")
    P(f"diff_over_bound10 over all {len(m)} matrices: max {m.diff_over_bound10.max():.3g}, fraction > 1: {(m.diff_over_bound10 > 1).mean():.3g}")
    P(f"diff_over_pred over all matrices: max {m.diff_over_pred.max():.3g}, median {m.diff_over_pred.median():.3g}")
    acc = m[m.ea_status == 0]
    P(f"(accepted matrices only: {len(acc)}) max diff/pred {acc.diff_over_pred.max():.3g}")
    w = m[m.diff_ea_dense_rel > 1e-8]
    P("")
    if len(w):
        P(f"matrices with EA-dense difference > 1e-8: {len(w)} of {len(m)}; all have pred_rel >= {w.pred_rel.min():.3g} "
          f"(kappa_max between {w.kappa_max.min():.3g} and {w.kappa_max.max():.3g}, median ||H||_F {w.hnorm.median():.3g})")
    else:
        P("no matrix above 1e-8")
    t = m[m.dgeev_err.notna()].copy()
    if len(t):
        t["dense_over_pred"] = t.dgeev_err / t.pred_rel
        t["ea_over_pred"] = t.ea_err / t.pred_rel
        P("")
        P(f"truth subset ({len(t)} matrices): dense error / pred_rel  max {t.dense_over_pred.max():.3g}, median {t.dense_over_pred.median():.3g}")
        P(f"                                  EA error / pred_rel     max {t.ea_over_pred.max():.3g}, median {t.ea_over_pred.median():.3g}")
        P(f"  dense error larger than EA error in {(t.dgeev_err > t.ea_err).sum()} of {len(t)}")
        r = np.corrcoef(np.log10(t.pred_rel), np.log10(t.dgeev_err))[0, 1]
        P(f"  Pearson correlation of log10(pred_rel) and log10(dense error): {r:.3f}")
    ea["band"] = ea.band
    P("")
    P("full-batch table (results/raw/ea_fma.csv, n = 80, 14,400 matrices per configuration):")
    P(f"  accepted_over_1e8 max {ea.accepted_over_1e8.max()} (config {ea.loc[ea.accepted_over_1e8.idxmax(), 'family']}), "
      f"maxrel_accepted max {ea.maxrel_accepted.max():.3g}, tol_violations total {ea.tol_violations.sum()} over {len(ea)} configurations")
    P(ea.groupby("band")[["accepted_over_1e8", "maxrel_accepted"]].max().to_string())
    open(out + "_summary.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
        col = {"lin": "tab:blue", "log4": "tab:orange", "wide7": "tab:red"}
        for b, g in m.groupby("band"):
            ax[0].scatter(g.pred_rel, g.diff_ea_dense_rel.clip(lower=1e-17), s=6, c=col[b], label=b)
        xs = np.logspace(np.log10(m.pred_rel.min()), np.log10(m.pred_rel.max()), 2)
        ax[0].plot(xs, xs, "k--", lw=0.8, label="y = x")
        ax[0].plot(xs, 10 * 80 * xs, "k:", lw=0.8, label="y = 10 n x")
        ax[0].set_xscale("log"); ax[0].set_yscale("log")
        ax[0].set_xlabel(r"$\max_i\, u\|H\|_F\kappa_i/|\lambda_i|$"); ax[0].set_ylabel("max relative EA vs dense difference")
        ax[0].legend(fontsize=7)
        if len(t):
            ax[1].scatter(t.pred_rel, t.dgeev_err, s=8, c="tab:red", label="dense vs 50-digit truth")
            ax[1].scatter(t.pred_rel, t.ea_err, s=8, c="tab:green", label="EA vs 50-digit truth")
            ax[1].plot(xs, xs, "k--", lw=0.8)
            ax[1].set_xscale("log"); ax[1].set_yscale("log")
            ax[1].set_xlabel(r"$\max_i\, u\|H\|_F\kappa_i/|\lambda_i|$"); ax[1].set_ylabel("max relative error"); ax[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out + ".png", dpi=150)
    except Exception as e:  # matplotlib missing
        print("no plot:", e)


if __name__ == "__main__":
    main()
