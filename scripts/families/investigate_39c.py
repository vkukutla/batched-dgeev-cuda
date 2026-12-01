"""IEEEST parameters in the stock ANDES IEEE 39-bus case and the effect of disabling the PSS (u=0) on the spectrum."""
import numpy as np
import andes

andes.config_logger(stream_level=40)
path = andes.get_case("ieee39/ieee39_full.xlsx")
ss = andes.load(path, setup=True, default_config=True, no_output=True)
st = ss.IEEEST
print("IEEEST params:")
for p in st.params:
    try:
        print(" ", p, np.array(st.__dict__[p].v)[:10])
    except Exception:
        pass
# characteristic polynomial of filter F1: s^2 A5? print poles of 1/(A0 + A1 s + A2 s^2) style
A = {k: np.array(st.__dict__[k].v) for k in ("A1", "A2", "A3", "A4", "A5", "A6") if k in st.__dict__}
for i in range(len(A["A1"])):
    a1, a2, a3, a4 = (A[k][i] for k in ("A1", "A2", "A3", "A4"))
    print("PSS", i, "den (F1) = 1 + A1 s + A2 s^2 ->", np.roots([a2, a1, 1.0]) if a2 else None,
          " F2 den = 1 + A3 s + A4 s^2 ->", np.roots([a4, a3, 1.0]) if a4 else None)


def eigs(mod):
    s = andes.load(path, setup=True, default_config=True, no_output=True)
    mod(s)
    s.PFlow.run()
    s.TDS.init()
    s.EIG.run()
    return s.EIG.mu


def off(s):
    s.IEEEST.u.v[:] = 0


mu = eigs(lambda s: None)
print("stock: n=", len(mu), "max Re =", mu.real.max(), " # Re>1e-6:", int((mu.real > 1e-6).sum()))
try:
    mu2 = eigs(off)
    print("PSS off: n=", len(mu2), "max Re =", mu2.real.max(), " # Re>1e-6:", int((mu2.real > 1e-6).sum()))
except Exception as e:
    print("PSS off failed:", e)
