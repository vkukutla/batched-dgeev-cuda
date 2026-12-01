"""Hypothesis: the +1 modes of ieee39_full come from the degenerate IEEEST filter blocks (A1..A6 = 0).
Give the two 2nd-order filter blocks small, stable, non-degenerate time constants (A1=A3=0.02, A2=A4=1e-4 -> double pole at -100 rad/s)
with A5=A3, A6=A4 so F2 has unity gain, and look at the spectrum.
"""
import numpy as np
import andes

andes.config_logger(stream_level=40)
path = andes.get_case("ieee39/ieee39_full.xlsx")


def eigs(mod):
    s = andes.load(path, setup=True, default_config=True, no_output=True)
    mod(s)
    s.PFlow.run()
    s.TDS.init()
    s.EIG.run()
    return s.EIG.mu


def fixed(s, t1=0.02, t2=1e-4):
    st = s.IEEEST
    st.A1.v[:] = t1; st.A2.v[:] = t2
    st.A3.v[:] = t1; st.A4.v[:] = t2
    st.A5.v[:] = t1; st.A6.v[:] = t2


for label, mod in (("stock", lambda s: None), ("A fixed", fixed),
                   ("A fixed (0.05,1e-3)", lambda s: fixed(s, 0.05, 1e-3))):
    mu = eigs(mod)
    nz = mu[np.abs(mu) > 1e-6]
    print(f"{label}: n={len(mu)}, max Re={mu.real.max():.4g}, #Re>1e-6={(mu.real > 1e-6).sum()}, "
          f"#|mu|<1e-6={(np.abs(mu) < 1e-6).sum()}, max Re of the rest={nz.real.max():.4g}")
