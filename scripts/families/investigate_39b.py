"""Which states carry the +1 modes of the stock ANDES IEEE 39-bus case, and do they vanish when a device is removed?"""
import sys
import numpy as np
import scipy.linalg as sl
import andes

andes.config_logger(stream_level=40)
path = andes.get_case("ieee39/ieee39_full.xlsx")


def build(drop=None):
    ss = andes.load(path, setup=False, default_config=True, no_output=True)
    if drop:
        for m in drop:
            getattr(ss, m).alter if False else None
    ss.setup()
    return ss


def eig_of(ss):
    ss.PFlow.run()
    ss.TDS.init()
    ss.EIG.run()
    ss.EIG.calc_As(dense=True)
    return np.array(ss.EIG.As), ss


As, ss = eig_of(build())
w, V = np.linalg.eig(As)
Wl = np.linalg.inv(V)
names = ss.EIG.x_name
# states retained in As (zero-time-constant states are removed): As is indexed by ss.EIG.x_name if lengths agree
print("len names", len(names), "As", As.shape)
for k in np.argsort(-w.real)[:3]:
    pf = np.abs(V[:, k] * Wl[k, :])
    pf = pf / pf.sum()
    top = np.argsort(-pf)[:6]
    print("mode", w[k], [(names[t] if t < len(names) else t, round(pf[t], 3)) for t in top])

# Parameters of the exciter and its saturation
ex = ss.IEEEX1
print("IEEEX1 fields:", [p for p in ex.params])
for p in ("KA", "TA", "KE", "TE", "KF", "TF", "E1", "SE1", "E2", "SE2", "VRMAX", "VRMIN"):
    try:
        print(p, ex.__dict__[p].v[:3])
    except Exception as e:
        print(p, "n/a", e)
