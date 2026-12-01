#!/usr/bin/env python3
"""Backward and forward error analysis of the dense path.

Input: the .bin matrix files and the .eig files written by
tests/validation/dense_validate.cpp (eigenvalues of the port and of reference
DGEEV for every matrix).  For every matrix with info == 0 it computes, in the
units of the unit roundoff u = 2^-53 and the problem order n:

  backward error   eta_i = sigma_min(A - lambda_i I) / ||A||_F  for every computed
                   eigenvalue lambda_i (the exact normwise backward error of
                   that single eigenvalue), reported as max_i eta_i / (n u)
  forward error    max over computed eigenvalues j of min over reference eigenvalues i of
                   |lambda_j(computed) - lambda_i(reference)| / (kappa_i u ||A||_F),
                   kappa_i = ||x_i|| ||y_i|| / |y_i^H x_i| (60-digit eigenvectors when the
                   reference comes from mpmath, double precision otherwise). Taking the nearest
                   reference eigenvalue (a Gershgorin-type measure) needs no separation of the
                   eigenvalues; a one-to-one matching is ambiguous for eigenvalues clustered at
                   the level of kappa u ||A|| and was found to overstate the error there.
                   The reference is
                   * the diagonal for (exactly) triangular matrices,
                   * the n-th roots of alpha for the Forsythe matrix,
                   * mpmath eig at 50 digits (80 for the Wilkinson companion)
                     for n <= --mp-max; matrices above that get no forward error.
                   The kappa-scaled ratio is only meaningful in the first-order
                   regime, so rows with n u kappa_max > 0.01 are flagged
                   'first_order = 0' (their eta is still exact).
  port vs DGEEV    the same measure between the port's eigenvalues and DGEEV's
                   (0 when the two are bit-identical).

All matrices are first scaled by an exact power of two so that max|a_ij| is in
[0.5, 1) (the eigenvalues scale with them), so the type 17/18 matrices with norms
near overflow/underflow do not leave the double range.

Usage: dense_validation_analysis.py INDIR EIGDIR OUT.csv [--mp-max 35] [--mp-n80-reps 1] [--procs 12]
"""
import argparse, csv, glob, os, struct, sys
import numpy as np
import scipy.linalg as sla

U = 2.0 ** -53


def load_bin(path):
    raw = open(path, "rb").read()
    n, cnt = struct.unpack_from("<ii", raw, 0)
    A = np.frombuffer(raw, dtype=np.float64, offset=8).reshape(cnt, n, n).transpose(0, 2, 1)  # A[m][i][j]
    return n, cnt, A


def load_eig(path, n, cnt):
    raw = open(path, "rb").read()
    rec = 8 + 4 * n * 8
    assert len(raw) == rec * cnt, (path, len(raw), rec * cnt)
    out = []
    for m in range(cnt):
        o = m * rec
        ip, idg = struct.unpack_from("<ii", raw, o)
        w = np.frombuffer(raw, dtype=np.float64, count=4 * n, offset=o + 8).reshape(4, n)
        out.append((ip, idg, w[0] + 1j * w[1], w[2] + 1j * w[3]))
    return out


def reference_eigs(A, label):
    """High-precision reference eigenvalues as an mpmath list, or None."""
    import mpmath as mp
    n = A.shape[0]
    if np.all(np.tril(A, -1) == 0) or np.all(np.triu(A, 1) == 0):
        return [mp.mpc(float(A[i, i])) for i in range(n)], "diag", None
    if label.startswith("forsythe"):
        mp.mp.dps = 50
        # char. poly of the cyclic shift: x^n = a_n1 * prod(superdiagonal)  (the matrix may be 2^k-scaled)
        alpha = mp.mpf(float(A[n - 1, 0]))
        for i in range(n - 1):
            alpha *= mp.mpf(float(A[i, i + 1]))
        return [mp.root(alpha, n) * mp.expjpi(mp.mpf(2 * k) / n) for k in range(n)], "roots", None
    mp.mp.dps = 80 if label.startswith("wilk") else 50
    M = mp.matrix(A.tolist())
    E, EL, ER = mp.eig(M, left=True, right=True)
    kap = []
    for i in range(n):
        x, y = ER[:, i], EL[i, :]
        den = abs(sum(y[k] * x[k] for k in range(n)))
        kap.append(float(mp.norm(x) * mp.norm(y) / den) if den != 0 else float("inf"))
    return list(E), "mp", kap


def kappas(A):
    """double-precision condition numbers of the eigenvalues; returns (lam, kappa)."""
    lam, VL, VR = sla.eig(A, left=True, right=True)
    k = np.empty(len(lam))
    for i in range(len(lam)):
        x, y = VR[:, i], VL[:, i]
        s = abs(np.vdot(y, x))
        k[i] = np.linalg.norm(x) * np.linalg.norm(y) / s if s > 0 else np.inf
    return lam, k


def analyse(args):
    fname, idx, label, n, A0, ip, idg, wp0, wd0, do_mp = args
    row = dict(file=fname, index=idx, label=label, n=n, info_port=ip, info_dgeev=idg)
    if ip != 0:
        return row
    # exact power-of-two scaling
    amax = np.max(np.abs(A0))
    e = 0 if amax == 0 else int(np.frexp(amax)[1])
    A = np.ldexp(A0, -e)
    wp = np.ldexp(wp0.real, -e) + 1j * np.ldexp(wp0.imag, -e)
    wd = np.ldexp(wd0.real, -e) + 1j * np.ldexp(wd0.imag, -e)
    fro = np.linalg.norm(A, "fro")
    row["scale_exp"] = e
    if fro == 0:
        row.update(eta_max_nu=0.0, eta_med_nu=0.0)
        return row
    eta = np.empty(n)
    I = np.eye(n)
    for i in range(n):
        eta[i] = sla.svdvals(A - wp[i] * I)[-1] / fro
    row["eta_max_nu"] = float(eta.max() / (n * U))
    row["eta_med_nu"] = float(np.median(eta) / (n * U))
    # condition numbers (double) and matching to DGEEV
    try:
        lam_d, kap = kappas(A)
    except Exception:
        return row
    row["kappa_max"] = float(np.max(kap))
    first_order = n * U * np.max(kap) < 1e-2
    row["first_order"] = int(first_order)

    def nearest_kappa(w, lam, kk):
        """kappa of the eigenvalue of `lam` (with condition numbers kk) nearest to each entry of w"""
        return kk[np.argmin(np.abs(w[:, None] - lam[None, :]), axis=1)]

    def disc_ratio(D, kk):
        """max_j min_i D[j, i] / (kappa_i u ||A||_F): every computed eigenvalue lies within kappa_i u ||A||_F * ratio of SOME
        reference eigenvalue i (a Gershgorin-type measure; it needs no separation of the eigenvalues, unlike a one-to-one matching,
        which is ambiguous when the eigenvalues are clustered at the level of kappa u ||A||)."""
        return float(np.max(np.min(D / (kk[None, :] * U * fro), axis=1)))

    # port vs DGEEV in units of kappa u ||A|| (kappa of the DGEEV eigenvalue, double precision)
    kd0 = nearest_kappa(wd, lam_d, kap)
    row["port_vs_dgeev_ratio"] = disc_ratio(np.abs(wp[:, None] - wd[None, :]), kd0)
    # reference
    if do_mp:
        import mpmath as mp
        ref, kind, kap_mp = reference_eigs(A, label)
        refc = np.array([complex(z) for z in ref])
        # kappa of the reference eigenvalue: from 80/50-digit eigenvectors ('mp'), else double precision
        kref = np.array(kap_mp) if kap_mp is not None else nearest_kappa(refc, lam_d, kap)
        row["ref_kind"] = kind
        Dp = np.array([[float(abs(mp.mpc(z.real, z.imag) - r)) for r in ref] for z in wp])
        Dd = np.array([[float(abs(mp.mpc(z.real, z.imag) - r)) for r in ref] for z in wd])
        row["fwd_ratio"] = disc_ratio(Dp, kref)
        row["fwd_ratio_dgeev"] = disc_ratio(Dd, kref)
        if kap_mp is not None:
            row["kappa_max"] = float(np.max(kref))
            row["first_order"] = int(n * U * np.max(kref) < 1e-2)
            kd1 = nearest_kappa(wd, refc, kref)
            row["port_vs_dgeev_ratio"] = disc_ratio(np.abs(wp[:, None] - wd[None, :]), kd1)
        row["fwd_abs"] = float(np.max(np.min(Dp, axis=1)))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("indir")
    ap.add_argument("eigdir")
    ap.add_argument("out")
    ap.add_argument("--mp-max", type=int, default=35)
    ap.add_argument("--mp-big", type=int, default=0, help="also do mp for this many matrices of each n > mp-max (lowest indices)")
    ap.add_argument("--mp-big-max-n", type=int, default=80, help="orders above this never get an mpmath reference")
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--only", default="")
    a = ap.parse_args()

    # labels
    named = {}
    p = os.path.join(a.indir, "named_index.csv")
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            named[r["file"]] = r["file"][len("named_"):-4]
    tasks = []
    for eigp in sorted(glob.glob(os.path.join(a.eigdir, "*.eig"))):
        base = os.path.basename(eigp)[:-4]
        if a.only and a.only not in base:
            continue
        binp = os.path.join(a.indir, base + ".bin")
        n, cnt, A = load_bin(binp)
        E = load_eig(eigp, n, cnt)
        types = {}
        tp = os.path.join(a.indir, base + ".csv")
        if os.path.exists(tp):
            for r in csv.DictReader(open(tp)):
                types[int(r["index"])] = "type%02d" % (int(r["index"]) % 21 + 1)
        for m in range(cnt):
            label = types.get(m, named.get(base + ".bin", base))
            do_mp = n <= a.mp_max or (m < a.mp_big and n <= a.mp_big_max_n)
            ip, idg, wp, wd = E[m]
            tasks.append((base, m, label, n, np.array(A[m]), ip, idg, wp, wd, do_mp))
    # longest first
    tasks.sort(key=lambda t: -t[3])
    print(len(tasks), "matrices", flush=True)
    if a.procs > 1:
        from multiprocessing import Pool
        with Pool(a.procs) as pool:
            rows = []
            for i, r in enumerate(pool.imap_unordered(analyse, tasks, chunksize=1)):
                rows.append(r)
                if i % 20 == 0:
                    print(i, flush=True)
    else:
        rows = [analyse(t) for t in tasks]
    rows.sort(key=lambda r: (r["file"], r["index"]))
    cols = ["file", "index", "label", "n", "info_port", "info_dgeev", "scale_exp", "eta_max_nu", "eta_med_nu",
            "kappa_max", "first_order", "port_vs_dgeev_ratio", "ref_kind", "fwd_ratio", "fwd_ratio_dgeev", "fwd_abs"]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("%.4g" % v if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
