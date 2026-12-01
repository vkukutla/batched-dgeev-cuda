"""Frequency-response elements for per-element vector fitting, from public data or a seeded generator.

Every loader returns a list of elements: dict(dataset, source, i, j, omega (rad/s, increasing), f (complex)).
Reciprocal multiports are fitted on the upper triangle (i <= j) only; duplicate files (identical
SHA-256) are dropped.

  ieee370 : IEEE P370 appendix Touchstone files (BSD-3-Clause), as fetched by fetch_data.py; S-parameters.
  vfit3   : Gustavsen's fdne.txt, 6x6 admittance, 300 samples (fetched by fetch_data.py); the 21 elements
            of the lower triangle, as in ex4c.m.
  skrf    : the Touchstone files bundled with scikit-rf (BSD-3-Clause) that have at least 50 samples.
  synth   : seeded synthetic P-port network (pole-residue model with a shared pole set plus noise): NOT
            real data, a documented stand-in used to reach production-sized batches.
"""
import glob
import hashlib
import os

import numpy as np


def _is_zero(f):
    return not np.isfinite(f).all() or np.max(np.abs(f)) < 1e-12


def _from_network(dataset, source, f_hz, S, max_samples):
    n = S.shape[1]
    sel = np.arange(len(f_hz))
    if max_samples and len(sel) > max_samples:
        sel = np.unique(np.linspace(0, len(f_hz) - 1, max_samples).round().astype(int))
    out = []
    for i in range(n):
        for j in range(i, n):
            fe = S[sel, i, j]
            if _is_zero(fe):
                continue
            out.append(dict(dataset=dataset, source=source, i=i, j=j, omega=2 * np.pi * f_hz[sel], f=fe.astype(complex)))
    return out


def _touchstone(paths, dataset, max_samples, min_samples=50):
    import skrf
    out, seen = [], set()
    for p in sorted(paths):
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        net = skrf.Network(p)
        if len(net.f) < min_samples or net.f[0] < 0:
            continue
        out += _from_network(dataset, os.path.basename(p), np.asarray(net.f, float), net.s, max_samples)
    return out


def load_ieee370(raw_dir, max_samples=3000):
    paths = glob.glob(os.path.join(raw_dir, "ieee370", "*.s[24]p"))
    return _touchstone(paths, "ieee370", max_samples)


def load_skrf(max_samples=3000):
    import skrf
    d = os.path.join(os.path.dirname(skrf.__file__), "data")
    paths = glob.glob(os.path.join(d, "*.s*p"))
    return _touchstone(paths, "skrf", max_samples)


def load_vfit3(raw_dir):
    """fdne.txt: Nc, Ns, then per sample: omega, Nc*Nc (re, im) pairs, row-major."""
    tok = open(os.path.join(raw_dir, "vfit3", "fdne.txt")).read().split()
    nc, ns = int(float(tok[0])), int(float(tok[1]))
    data = np.array(tok[2:], dtype=float).reshape(ns, 1 + 2 * nc * nc)
    omega = data[:, 0]
    Y = (data[:, 1::2] + 1j * data[:, 2::2]).reshape(ns, nc, nc)
    out = []
    for col in range(nc):
        for row in range(col, nc):
            out.append(dict(dataset="vfit3", source="fdne.txt", i=row, j=col, omega=omega, f=Y[:, row, col].copy()))
    return out


def synth_multiport(ports=40, seed=12345, n_true_pairs=20, n_samples=400, noise=1e-3, f_band=(1e7, 1e10)):
    """Seeded P-port network Y(s) = D + sum_m [R_m/(s-p_m) + conj(R_m)/(s-conj(p_m))], R_m = g_m g_m^T (a_m + j b_m).

    Poles: damping ratio zeta ~ U(0.002, 0.05) (lightly damped resonances), natural frequencies log-uniform
    over the band, so the response is resonant like an interconnect. Port vectors g_m ~ N(0, I_P) give the
    P(P+1)/2 elements a shared pole set (as in a physical network) but very different residue magnitudes.
    Complex Gaussian noise of relative level `noise` (relative to the element's rms) is added per element,
    which keeps the per-element fits from collapsing onto the exact model. Same seed -> same elements.
    """
    rng = np.random.default_rng(seed)
    wmin, wmax = 2 * np.pi * np.array(f_band)
    wn = np.exp(rng.uniform(np.log(wmin), np.log(wmax), n_true_pairs))
    zeta = rng.uniform(0.002, 0.05, n_true_pairs)
    poles = -zeta * wn + 1j * wn * np.sqrt(1 - zeta ** 2)
    g = rng.standard_normal((n_true_pairs, ports))
    ab = (rng.standard_normal(n_true_pairs) + 1j * rng.standard_normal(n_true_pairs)) * wn
    D = rng.standard_normal((ports, ports)) * 1e-2
    D = 0.5 * (D + D.T)
    omega = np.linspace(wmin, wmax, n_samples)
    s = 1j * omega
    kern = 1.0 / (s[:, None] - poles[None, :])
    kernc = 1.0 / (s[:, None] - np.conj(poles)[None, :])
    out = []
    for i in range(ports):
        for j in range(i, ports):
            Rm = g[:, i] * g[:, j] * ab
            f = D[i, j] + kern @ Rm + kernc @ np.conj(Rm)
            rms = np.sqrt(np.mean(np.abs(f) ** 2))
            f = f + noise * rms * (rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples)) / np.sqrt(2)
            out.append(dict(dataset="synth", source=f"synth_P{ports}_seed{seed}", i=i, j=j, omega=omega, f=f))
    return out
