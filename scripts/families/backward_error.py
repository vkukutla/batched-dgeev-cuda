#!/usr/bin/env python
"""Accuracy of the GPU eigenvalues of a family (bench_families --eig) on a sample of matrices.

  python backward_error.py FAMILY.bin GPU.eig [--sample 20] [--cema] > log

Per sampled matrix and per eigenvalue lambda_hat:
  eta = sigma_min(A - lambda_hat I) / ||A||_F       (normwise backward error of the eigenvalue: lambda_hat is an exact eigenvalue of
                                                      A + E with ||E||_2 = sigma_min), reported as eta / (n u), u = 2^-53.
and, with --cema (n <= 100), the FORWARD error of the rightmost eigenvalue (the explosive mode for combustion, the
least stable mode for power systems) against a 50-digit value from inverse iteration in mpmath on the exact double data.
Structurally singular matrices (power systems) have exact zero eigenvalues and condition numbers around 1e17-1e22; forward errors of those eigenvalues are not meaningful, the backward error is.
"""
import argparse, struct, sys
import numpy as np
import mpmath as mp
from famio import read_batch

U = 2.0 ** -53


def read_eig(path):
    with open(path, "rb") as f:
        assert f.read(8) == b"DGEEVEIG"
        n, k = struct.unpack("<iq", f.read(12))
        info = np.zeros(k, np.int32)
        w = np.zeros((k, n), complex)
        for m in range(k):
            info[m] = struct.unpack("<i", f.read(4))[0]
            wr = np.frombuffer(f.read(8 * n), "<f8")
            wi = np.frombuffer(f.read(8 * n), "<f8")
            w[m] = wr + 1j * wi
    return n, info, w


def mp_refine(A, lam):
    """50-digit eigenvalue near lam by shifted inverse iteration on the double data A."""
    mp.mp.dps = 50
    n = A.shape[0]
    M = mp.matrix(n, n)
    for i in range(n):
        for j in range(n):
            M[i, j] = mp.mpf(float(A[i, j]))
    x = mp.matrix([mp.mpc(1) + mp.mpc(0.1 * (i % 7), 0.05 * (i % 5)) for i in range(n)])
    shift = mp.mpc(lam.real, lam.imag) * (1 + mp.mpf(10) ** -9) + mp.mpf(10) ** -12
    S = M - shift * mp.eye(n)
    for _ in range(4):
        x = mp.lu_solve(S, x)
        x = x / mp.norm(x)
    Ax = M * x
    k = max(range(n), key=lambda i: abs(x[i]))
    return Ax[k] / x[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin")
    ap.add_argument("eig")
    ap.add_argument("--sample", type=int, default=20)
    ap.add_argument("--cema", action="store_true")
    a = ap.parse_args()
    mats = read_batch(a.bin)
    n, info, w = read_eig(a.eig)
    K = mats.shape[0]
    idx = np.linspace(0, K - 1, min(a.sample, K)).astype(int)
    etas, etas_np = [], []
    fwd = []
    print(f"{a.bin}: n={n}, {K} matrices, sample {len(idx)}; info!=0 in file: {(info != 0).sum()}")
    for m in idx:
        A = mats[m].astype(complex)
        nf = np.linalg.norm(A)
        eta = np.array([np.linalg.svd(A - lam * np.eye(n), compute_uv=False)[-1] for lam in w[m]]) / nf
        lnp = np.linalg.eigvals(mats[m])  # numpy/LAPACK dgeev, for context
        eta_np = np.array([np.linalg.svd(A - lam * np.eye(n), compute_uv=False)[-1] for lam in lnp]) / nf
        etas.append(eta.max() / (n * U))
        etas_np.append(eta_np.max() / (n * U))
        line = f"  matrix {m}: ||A||_F={nf:.3e}, max eta/(n u): GPU {etas[-1]:.3f}, numpy dgeev {etas_np[-1]:.3f}"
        if a.cema and n <= 100:
            k = int(np.argmax(w[m].real))
            ref = mp_refine(mats[m], w[m][k])
            e = abs(complex(w[m][k]) - complex(ref)) / abs(complex(ref)) if abs(ref) > 0 else abs(w[m][k])
            fwd.append(float(e))
            line += f"; rightmost lambda={w[m][k]:.8g}, rel. forward error vs 50 digits {e:.2e}"
        print(line)
    print(f"SUMMARY backward error eta/(n u): GPU max {max(etas):.3f} median {np.median(etas):.3f}; numpy dgeev max {max(etas_np):.3f} median {np.median(etas_np):.3f}")
    if fwd:
        print(f"SUMMARY rightmost-eigenvalue forward error: max {max(fwd):.2e}, median {np.median(fwd):.2e} (u = {U:.2e})")


if __name__ == "__main__":
    main()
