#!/usr/bin/env python
"""GRI-Mech 3.0 chemical Jacobians along constant-pressure CH4/air ignition trajectories (Cantera, BSD-3).

  pip install cantera
  python gen_combustion.py --states 10000 --out ../../data/families/combustion_gri30.bin

Jacobian definition (as used in chemical explosive mode analysis, CEMA; Lu et al., Combust. Flame 2010):
  state vector      y = (T, Y_1, ..., Y_53)                      n = 54  (53 species of gri30.yaml + temperature)
  source term       omega(y) = d y / dt of the homogeneous constant-pressure reactor:
                      dT/dt   = -(1/(rho cp)) sum_k h_k W_k wdot_k
                      dY_k/dt =  W_k wdot_k / rho
  Jacobian          J = d omega / d y, the dense 54x54 matrix, formed here by CENTRAL FINITE DIFFERENCES of omega
                    at fixed pressure, step h_j = 6e-6 * max(|y_j|, 1e-3) (Y_j: 6e-6 * max(Y_j,1e-3)), because that is the
                    definition independent of Cantera's internal Jacobian. (The CEMA eigenvalue of interest is
                    the one with the largest real part; only eigenvalues are used by the benchmark.)
Trajectories: phi ~ U[0.5, 1.5], T0 ~ U[1000, 1400] K, p ~ logU[1, 30] atm (numpy default_rng(seed)); each is integrated
with a ConstPressureReactor until T > T0 + 0.95 (T_ad - T0) or 50 ms; `per_traj` states are taken at equal increments
of the step index so that the induction, ignition and relaxation phases are all represented.
Matrix element [i][j] = d omega_i / d y_j (row = output). Stored via famio (column-major).
"""
import argparse, json, os, time
import numpy as np
import cantera as ct
from famio import write_batch


def omega(gas, p, y):
    T = y[0]
    Y = y[1:]
    gas.TPY = T, p, Y
    wdot = gas.net_production_rates  # kmol/m3/s
    W = gas.molecular_weights
    rho = gas.density
    h = gas.partial_molar_enthalpies  # J/kmol
    cp = gas.cp_mass
    out = np.empty_like(y)
    out[0] = -np.dot(h, wdot) / (rho * cp)
    out[1:] = W * wdot / rho
    return out


def jacobian(gas, p, y):
    n = len(y)
    J = np.empty((n, n))
    for j in range(n):
        h = 6e-6 * max(abs(y[j]), 1e-3) if j else 6e-6 * y[0]
        yp = y.copy(); ym = y.copy()
        yp[j] += h; ym[j] -= h
        J[:, j] = (omega(gas, p, yp) - omega(gas, p, ym)) / (2 * h)
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=int, default=10000)
    ap.add_argument("--per-traj", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261011)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gas = ct.Solution("gri30.yaml")
    rng = np.random.default_rng(a.seed)
    mats, meta_states = [], []
    t0 = time.time()
    ntraj = 0
    while len(mats) < a.states:
        phi = rng.uniform(0.5, 1.5)
        T0 = rng.uniform(1000, 1400)
        p = 101325.0 * np.exp(rng.uniform(0.0, np.log(30.0)))
        gas.set_equivalence_ratio(phi, "CH4:1", "O2:1, N2:3.76")
        gas.TP = T0, p
        eq = ct.Solution("gri30.yaml"); eq.TPX = gas.TPX; eq.equilibrate("HP")
        Tad = eq.T
        r = ct.IdealGasConstPressureReactor(gas)
        net = ct.ReactorNet([r])
        traj = [np.concatenate(([r.T], r.Y))]
        t = 0.0
        while r.T < T0 + 0.95 * (Tad - T0) and t < 0.05 and len(traj) < 20000:
            t = net.step()
            traj.append(np.concatenate(([r.T], r.Y)))
        idx = np.unique(np.linspace(0, len(traj) - 1, a.per_traj).astype(int))
        for k in idx:
            if len(mats) >= a.states:
                break
            y = traj[k]
            mats.append(jacobian(gas, p, y))
            meta_states.append((phi, T0, p, k))
        ntraj += 1
    mats = np.stack(mats)
    write_batch(a.out, mats)
    ev = [np.linalg.eigvals(m) for m in mats[:: max(1, len(mats) // 200)]]
    meta = dict(mechanism="gri30.yaml", cantera=ct.__version__, n=int(mats.shape[1]), batch=int(mats.shape[0]),
                seed=a.seed, trajectories=ntraj, nnz_frac=float(np.mean(mats != 0)),
                nnz_frac_abs_gt_1em12=float(np.mean(np.abs(mats) > 1e-12)),
                max_re_lambda_sampled=float(max(e.real.max() for e in ev)),
                gen_seconds=time.time() - t0)
    json.dump(meta, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    print(meta)


if __name__ == "__main__":
    main()
