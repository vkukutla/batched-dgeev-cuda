#!/usr/bin/env python
"""Power-system Monte Carlo small-signal-stability matrices with ANDES (GPL-3.0, called not bundled).

  pip install andes
  python gen_power.py --case kundur/kundur_full.xlsx --batch 1000 --out ../../data/families/power_kundur.bin

Per sample: every PQ load's p0 and q0 is scaled by an independent U(lo, hi) factor (numpy default_rng(seed)),
then power flow + TDS.init + EIG.calc_As(dense=True). The dense reduced state matrix
A_s = T^-1 (f_x - f_y g_y^-1 g_x) is stored. Samples whose power flow fails are discarded and counted.
--fix-ieeest replaces the all-zero IEEEST filter constants of ieee39_full (the cause of the spurious +1 modes,
see investigate_39*.py) by A1=A3=A5=0.02, A2=A4=A6=1e-4 (double pole at -100 rad/s).
"""
import argparse, json, os, time
import numpy as np
import andes
from famio import write_batch


def load_case(path, fix_ieeest=False):
    ss = andes.load(path, setup=True, default_config=True, no_output=True)
    if fix_ieeest and getattr(ss, "IEEEST", None) is not None and ss.IEEEST.n:
        st = ss.IEEEST
        for k in ("A1", "A3", "A5"):
            st.__dict__[k].v[:] = 0.02
        for k in ("A2", "A4", "A6"):
            st.__dict__[k].v[:] = 1e-4
    return ss


def sample_matrix(ss):
    ss.PFlow.run()
    if not ss.PFlow.converged:
        return None
    ss.TDS.init()
    ss.EIG.run()
    ss.EIG.calc_As(dense=True)
    As = ss.EIG.As
    return np.array(As.todense() if hasattr(As, "todense") else As, float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="kundur/kundur_full.xlsx")
    ap.add_argument("--batch", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261011)
    ap.add_argument("--lo", type=float, default=0.8)
    ap.add_argument("--hi", type=float, default=1.2)
    ap.add_argument("--fix-ieeest", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    andes.config_logger(stream_level=40)
    path = andes.get_case(a.case)
    rng = np.random.default_rng(a.seed)
    mats, failed, maxre = [], 0, []
    t0 = time.time()
    tries = 0
    while len(mats) < a.batch and tries < 3 * a.batch:
        tries += 1
        ss = load_case(path, a.fix_ieeest)
        p0 = np.array(ss.PQ.p0.v, float)
        q0 = np.array(ss.PQ.q0.v, float)
        fp = rng.uniform(a.lo, a.hi, len(p0))
        fq = rng.uniform(a.lo, a.hi, len(p0))
        ss.PQ.p0.v[:] = p0 * fp
        ss.PQ.q0.v[:] = q0 * fq
        try:
            As = sample_matrix(ss)
        except Exception:
            As = None
        if As is None:
            failed += 1
            continue
        mats.append(As)
        maxre.append(float(np.max(np.linalg.eigvals(As).real)))
    mats = np.stack(mats)
    write_batch(a.out, mats)
    meta = dict(case=a.case, andes=andes.__version__, n=int(mats.shape[1]), batch=int(mats.shape[0]),
                seed=a.seed, fix_ieeest=a.fix_ieeest, scale=[a.lo, a.hi], pf_failed=failed, gen_seconds=time.time() - t0,
                max_re_lambda_min=min(maxre), max_re_lambda_max=max(maxre),
                nnz_frac=float(np.mean(mats != 0)))
    json.dump(meta, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    print(meta)


if __name__ == "__main__":
    main()
