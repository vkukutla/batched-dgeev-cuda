"""Self-test of vf_core.py (no data download needed):  python scripts/vf/selftest.py

1. Relaxed VF converges (sigma -> 1) on an exact order-8 rational function.
2. In iteration 1 the eigenvalues of H = A - b c~^T/d~ are zeros of sigma (secular form).
3. The |d~| < tol safeguard branch runs (forced with a large tol) and fixes d~ at +-tol.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vf_core as vf  # noqa: E402


def main():
    rng = np.random.default_rng(1)
    true_p = np.array([-1e8 + 3e9j, -4e7 + 1.5e10j, -2e8 + 7e9j, -3e7 + 2.2e10j])
    true_r = rng.standard_normal(4) + 1j * rng.standard_normal(4)
    omega = np.linspace(1e8, 3e10, 400)
    s = 1j * omega
    f = 0.3 + sum(r / (s - p) + np.conj(r) / (s - np.conj(p)) for p, r in zip(true_p, true_r * 1e9))
    fit = vf.ElementFit(omega, f, n=8)
    for it in range(6):
        rec = fit.step()
        # eigenvalues of H vs the zeros of sigma(z) = d + sum r/(z-p) (Newton from the eigenvalues)
        lam = np.linalg.eigvals(rec["H"])
        pe = np.concatenate([rec["p"][:rec["npair"]], np.conj(rec["p"][:rec["npair"]]), rec["p"][rec["npair"]:]])
        re_ = np.concatenate([rec["r"][:rec["npair"]], np.conj(rec["r"][:rec["npair"]]), rec["r"][rec["npair"]:]])
        sig = lambda z: rec["d"] + np.sum(re_ / (z - pe))
        worst = max(abs(sig(z)) / (abs(rec["d"]) + np.sum(np.abs(re_) / np.abs(z - pe))) for z in lam)
        if it == 0:  # later iterations of this exact-order test are degenerate (zeros ~ poles, sigma -> 1)
            assert worst < 1e-9, worst
    ct, dt, sg = vf.fit_sigma(s, f, np.ones(len(s)) / np.sqrt(np.abs(f)), fit.pairs, fit.reals)
    assert abs(abs(dt) - 1.0) < 1e-2, dt  # converged: sigma -> 1
    print("iterations ok; |d~| after convergence = %.3g, safeguard fired: %s" % (abs(dt), sg))
    ct, dt, sg = vf.fit_sigma(s, f, np.ones(len(s)), fit.pairs, fit.reals, tol=1e9)
    assert sg and abs(dt) == 1e9
    print("safeguard branch ok (forced with tol = 1e9): d~ = %g" % dt)


if __name__ == "__main__":
    main()
