"""Self-test of the Python binding (needs a GPU and the built lapack_cpp_c library):

    python python/test_binding.py

Checks the dense call against numpy.linalg.eigvals (tolerance: the eigenvalues of a random matrix agree to
1e-9 after sorting) and the DPR1 call against the dense call on the equivalent real matrices (the secular zeros).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import batched_dgeev as bd  # noqa: E402


def dpr1_problem(batch, npair, rng):
    n = 2 * npair + 1
    p = np.zeros((batch, n), complex)
    r = np.zeros((batch, n), complex)
    H = np.zeros((batch, n, n))
    for m in range(batch):
        b = np.zeros(n)
        c = np.zeros(n)
        for k in range(npair):
            pk = complex(-0.05 * (k + 1), (k + 1) * (1 + 0.001 * m))
            rk = complex(0.3 + 0.1 * k, 0.2 - 0.05 * m / batch)
            a = 2 * k
            p[m, a], p[m, a + 1] = pk, pk.conjugate()
            r[m, a], r[m, a + 1] = rk, rk.conjugate()
            H[m, a, a] = H[m, a + 1, a + 1] = pk.real
            H[m, a, a + 1], H[m, a + 1, a] = pk.imag, -pk.imag
            b[a] = 2.0
            c[a], c[a + 1] = rk.real, rk.imag
        p[m, n - 1], r[m, n - 1] = -0.5, 0.1
        H[m, n - 1, n - 1] = -0.5
        b[n - 1], c[n - 1] = 1.0, 0.1
        H[m] -= np.outer(b, c)  # D = 1
    return p, r, np.ones(batch), H


def main():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((300, 40, 40))
    w, info = bd.dgeev_eigvals(A)
    assert (info == 0).all()
    ref = np.array([np.linalg.eigvals(a) for a in A])
    err = max(np.abs(np.sort_complex(w[m]) - np.sort_complex(ref[m])).max() for m in range(len(A)))
    print(f"dense: 300 matrices of order 40, max |difference| to numpy {err:.2e}")
    assert err < 1e-9

    p, r, D, H = dpr1_problem(200, 3, rng)
    w1, info1, route1, bound1 = bd.dpr1_eigvals(p, r, D, H)
    w2, info2, route2, _ = bd.dpr1_eigvals(p, r, D)  # H built by the library
    wd, infod = bd.dgeev_eigvals(H)
    assert (info1 == 0).all() and (info2 == 0).all() and (infod == 0).all()
    assert np.array_equal(w1, w2)
    diff = max(np.abs(np.sort_complex(w1[m]) - np.sort_complex(wd[m])).max() for m in range(len(H)))
    print(f"dpr1: {int((route1 == 0).sum())} of {len(route1)} certified by EA, max |EA - dense| {diff:.2e}, "
          f"max certified bound {bound1[route1 == 0].max():.1e}")
    assert diff < 1e-12

    # unified error conventions: D == 0 is rejected also without the certificate, non-finite data and a
    # tiny |D| are routed away from Ehrlich-Aberth, fallback=False reports -6, the dense kernel's codes are unchanged
    pp, rr, DD = p[:4].copy(), r[:4].copy(), np.ones(4)
    DD[0] = 0.0                       # D == 0
    rr[1, 2] = complex(np.nan, 0)     # NaN residue
    DD[2] = 1e-12                     # |D| < d_tol
    for certify in (True, False):
        _, inf, rt, _ = bd.dpr1_eigvals(pp, rr, DD, certify=certify)
        assert list(rt) == [4, 4, 3, 0] and inf[0] == -4 and inf[1] == -4 and inf[2] == 0 and inf[3] == 0, (certify, rt, inf)
    _, inf, rt, _ = bd.dpr1_eigvals(pp, rr, DD, fallback=False)
    assert list(inf[:3]) == [-6, -6, -6] and inf[3] == 0, inf
    Anan = np.eye(3)[None].repeat(2, axis=0)
    Anan[1, 0, 0] = np.inf
    _, inf = bd.dgeev_eigvals(Anan)
    assert list(inf) == [0, -4], inf
    # whole-call errors become exceptions (a negative return value of the library)
    try:
        bd._check(-1003, "probe")
        raise AssertionError("a negative return value must raise")
    except RuntimeError as e:
        print("whole-call error reported as an exception:", e)
    print("PASS")


if __name__ == "__main__":
    main()
