#!/usr/bin/env python3
"""Named test matrices for the dense-path validation.

Writes one binary file per matrix (format of bench/cpu_ref_bench.cpp:
int32 n, int32 count, count*n*n float64 column-major) into OUTDIR, plus
named_index.csv (file, family, n, note).

Families (Matrix Computation Toolbox definitions; Higham, Accuracy and
Stability of Numerical Algorithms, 2nd ed., ch. 28 and the toolbox manual):
  grcar    Hessenberg Toeplitz, -1 sub, 1 diag, 3 super-diagonals (very non-normal)
  kahan    upper triangular, theta = 1.2, pert = 25 eps; also rotated by a seeded
           orthogonal similarity so that DGEBAL cannot isolate it
  frank    upper Hessenberg, small eigenvalues ill-conditioned
  forsythe Jordan block of order n with the (n,1) entry sqrt(eps)
  lesp     tridiagonal, real ill-conditioned eigenvalues
  pei      alpha*I + ones, alpha = 1
  clement  tridiagonal, eigenvalues +-(n-1), +-(n-3), ... exactly
  triw     upper triangular, 1 on the diagonal, -1 above (Ostrowski), also rotated
  wilk     companion matrix of the Wilkinson polynomial prod_{k=1}^{N}(x-k)
  nep_*    Matrix Market NEP collection: tols90, bwm200, olm100, bfw62a, bfw62b,
           downloaded from https://math.nist.gov/pub/MatrixMarket2/NEP/ (cached)
"""
import csv, gzip, io, os, struct, sys, urllib.request
import numpy as np

NEP = {
    "tols90": "mvmtls/tols90", "bwm200": "mvmbwm/bwm200", "olm100": "olmstead/olm100",
    "bfw62a": "bfwave/bfw62a", "bfw62b": "bfwave/bfw62b",
}
EPS = np.finfo(float).eps


def grcar(n, k=3):
    A = -np.eye(n, k=-1)
    for d in range(0, k + 1):
        A += np.eye(n, k=d)
    return A


def kahan(n, theta=1.2, pert=25.0):
    s, c = np.sin(theta), np.cos(theta)
    R = np.eye(n) - c * np.triu(np.ones((n, n)), 1)
    R = np.diag(s ** np.arange(n)) @ R
    return R + pert * EPS * np.diag(np.arange(n, 0, -1.0))


def frank(n):
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if j >= i - 1:
                A[i, j] = n - max(i, j)
    return A


def forsythe(n, alpha=np.sqrt(EPS), lam=0.0):
    A = lam * np.eye(n) + np.eye(n, k=1)
    A[n - 1, 0] = alpha
    return A


def lesp(n):
    A = np.zeros((n, n))
    for i in range(n):
        A[i, i] = -(2.0 * (i + 1) + 3.0)
        if i + 1 < n:
            A[i, i + 1] = i + 2.0
            A[i + 1, i] = 1.0 / (i + 2.0)
    return A


def pei(n, alpha=1.0):
    return alpha * np.eye(n) + np.ones((n, n))


def clement(n):
    A = np.zeros((n, n))
    for i in range(n - 1):
        A[i, i + 1] = n - 1 - i
        A[i + 1, i] = i + 1
    return A


def triw(n):
    return np.eye(n) - np.triu(np.ones((n, n)), 1)


def wilk(N):
    from numpy.polynomial import polynomial as P
    # exact integer coefficients of prod (x-k), then rounded to double
    coef = [1]
    for k in range(1, N + 1):
        new = [0] * (len(coef) + 1)
        for i, c in enumerate(coef):
            new[i + 1] += c          # x * c
            new[i] -= k * c
        coef = new
    # coef[i] multiplies x^i; monic. Companion (Hessenberg): first row = -a_{N-1..0}
    a = [float(c) for c in coef]     # rounding to double happens here
    C = np.zeros((N, N))
    C[0, :] = [-a[N - 1 - j] for j in range(N)]
    for i in range(1, N):
        C[i, i - 1] = 1.0
    return C


def rotate(A, seed):
    n = A.shape[0]
    Q, R = np.linalg.qr(np.random.default_rng(seed).standard_normal((n, n)))
    return Q @ A @ Q.T


def write(outdir, name, A, rows, fam, note=""):
    A = np.ascontiguousarray(A, dtype=np.float64)
    n = A.shape[0]
    path = os.path.join(outdir, f"named_{name}.bin")
    with open(path, "wb") as f:
        f.write(struct.pack("<ii", n, 1))
        f.write(np.asfortranarray(A).tobytes(order="F"))
    rows.append((os.path.basename(path), fam, n, note))


def fetch_nep(cache, short):
    path = os.path.join(cache, short + ".mtx.gz")
    if not os.path.exists(path):
        url = "https://math.nist.gov/pub/MatrixMarket2/NEP/" + NEP[short] + ".mtx.gz"
        # the NIST server answers HTTP 403 to Python's default user agent
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
        with urllib.request.urlopen(req, timeout=60) as r, open(path, "wb") as o:
            o.write(r.read())
    import scipy.io
    with gzip.open(path, "rb") as g:
        M = scipy.io.mmread(io.BytesIO(g.read()))
    return M.toarray() if hasattr(M, "toarray") else np.asarray(M)


def main():
    outdir = sys.argv[1]
    cache = sys.argv[2] if len(sys.argv) > 2 else os.path.join(outdir, "nep_cache")
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(cache, exist_ok=True)
    rows = []
    for n in (10, 16, 35, 80, 100):
        write(outdir, f"grcar_n{n}", grcar(n), rows, "grcar")
    for n in (10, 16, 35, 80):
        K = kahan(n)
        write(outdir, f"kahan_n{n}", K, rows, "kahan", "upper triangular: eigenvalues = diagonal")
        write(outdir, f"kahanrot_n{n}", rotate(K, 100 + n), rows, "kahan", "orthogonally rotated (seed %d)" % (100 + n))
    for n in (10, 12, 14, 16, 20):
        write(outdir, f"frank_n{n}", frank(n), rows, "frank")
    for n in (10, 16, 35):
        write(outdir, f"forsythe_n{n}", forsythe(n), rows, "forsythe", "eigenvalues: n-th roots of sqrt(eps)")
    for n in (16, 35, 80):
        write(outdir, f"lesp_n{n}", lesp(n), rows, "lesp")
    for n in (10, 35):
        write(outdir, f"pei_n{n}", pei(n), rows, "pei", "eigenvalues: 1 (n-1 times), n+1")
    for n in (16, 35):
        write(outdir, f"clement_n{n}", clement(n), rows, "clement", "eigenvalues: n-1, n-3, ..., -(n-1)")
    for n in (16, 35):
        T = triw(n)
        write(outdir, f"triw_n{n}", T, rows, "triw", "upper triangular: eigenvalues all 1")
        write(outdir, f"triwrot_n{n}", rotate(T, 200 + n), rows, "triw", "orthogonally rotated (seed %d)" % (200 + n))
    for N in (10, 15, 20):
        write(outdir, f"wilk_n{N}", wilk(N), rows, "wilkinson", "companion of prod(x-k), double-rounded coefficients")
    for short in NEP:
        try:
            M = fetch_nep(cache, short)
            write(outdir, f"nep_{short}", M, rows, "nep", "Matrix Market NEP collection")
        except Exception as e:  # network failure: report, continue
            print("NEP", short, "skipped:", e, file=sys.stderr)
    with open(os.path.join(outdir, "named_index.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "family", "n", "note"])
        w.writerows(rows)
    print(len(rows), "matrices written to", outdir)


if __name__ == "__main__":
    main()
