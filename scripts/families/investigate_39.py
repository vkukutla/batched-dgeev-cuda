"""Investigate the positive eigenvalue (about +1.03) of the stock ANDES IEEE 39-bus case.

Prints the rightmost eigenvalues, the participation of states, and re-runs with candidate causes switched off.
"""
import sys
import numpy as np
import andes

andes.config_logger(stream_level=40)
case = sys.argv[1] if len(sys.argv) > 1 else "ieee39/ieee39_full.xlsx"
path = andes.get_case(case)


def run(mod=None):
    ss = andes.load(path, setup=True, default_config=True, no_output=True)
    if mod:
        mod(ss)
    ss.PFlow.run()
    ss.TDS.init()
    ss.EIG.run()
    ss.EIG.calc_As(dense=True)
    return ss


ss = run()
mu = ss.EIG.mu
order = np.argsort(-mu.real)
print("n =", ss.EIG.As.shape[0], " PF converged:", ss.PFlow.converged)
print("rightmost eigenvalues:")
for k in order[:8]:
    print("  ", mu[k])
# participation factors for the worst mode
ss.EIG.run()
try:
    pf = np.abs(ss.EIG.pfs if hasattr(ss.EIG, "pfs") else ss.EIG.pf)
    k = order[0]
    col = pf[:, k] if pf.shape[0] == len(mu) else pf[k, :]
    top = np.argsort(-col)[:8]
    names = ss.EIG.x_name
    print("participation of worst mode (state, pf):")
    for t in top:
        print("  ", names[t], col[t])
except Exception as e:
    print("pf failed:", e)
print("model list with states:")
for name, m in ss.models.items():
    if getattr(m, "n", 0) and m.states:
        print("  ", name, m.n, [s for s in m.states])
