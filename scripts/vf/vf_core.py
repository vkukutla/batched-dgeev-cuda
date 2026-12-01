"""Relaxed vector fitting, one pole set per matrix element, used to generate pole-relocation matrices.

Clean, minimal implementation of the algorithm of
  B. Gustavsen and A. Semlyen, IEEE Trans. Power Delivery 14(3), 1999 (vector fitting, VF),
  B. Gustavsen, IEEE Trans. Power Delivery 21(3), 2006 (relaxed non-triviality constraint),
for a single response f(s) sampled at s = j*omega. Only what is needed to produce the
relocation eigenproblems is implemented:

  * relaxed VF, fitting sigma(s) = sum_k c~_k Phi_k(s) + d~ and f*sigma = sum_k c_k Phi_k(s) + d,
    asymp = 2 (a constant term d, no proportional term);
  * real arithmetic: a complex pole pair a = alpha +- j beta is the 2x2 real block
    [[alpha, beta], [-beta, alpha]], with basis functions 1/(s-a)+1/(s-a*) and j/(s-a)-j/(s-a*);
  * relocation matrix  H = A - b c~^T / d~  (Gustavsen 2006, Eq. (10)); its eigenvalues are the zeros of
    sigma, i.e. the new poles; unstable ones are flipped into the left half-plane;
  * the 2006 safeguard: if |d~| < tol = 1e-8 the least-squares problem is solved again with d~ fixed
    at tol * d~/|d~| (and without the relaxation row). The result records when that happened.

Poles are stored in the layout of tests/common/generators.hpp: first the complex pairs (only the
member with Im > 0), then the real poles. Dense H uses b = [2, 0] for a pair, 1 for a real pole,
and the residue of a pair is r = c1 + j c2 so that
  sigma(z) = d~ + sum_k [ r_k/(z - p_k) + conj(r_k)/(z - conj(p_k)) ]   (conjugate term only for a pair).
"""
import numpy as np

TOL_D = 1e-8  # Gustavsen 2006, Sec. III: |d~| < tol -> re-solve with d~ fixed at tol*sign(d~)


def start_poles(omega, n):
    """VF starting poles: n/2 complex pairs, beta linear over the data band, alpha = -beta/100
    (Gustavsen and Semlyen 1999, Eq. (9)). n must be even. Returns (pairs, reals)."""
    if n % 2:
        raise ValueError("number of starting poles must be even")
    lo = omega[0] if omega[0] > 0 else 1e-3 * omega[-1]
    beta = np.linspace(lo, omega[-1], n // 2)
    return -beta / 100.0 + 1j * beta, np.zeros(0)


def basis(s, pairs, reals):
    """Columns Phi_k(s) of the real-arithmetic pole representation (pairs first, then reals)."""
    cols = []
    for a in pairs:
        u, v = 1.0 / (s - a), 1.0 / (s - np.conj(a))
        cols.append(u + v)
        cols.append(1j * u - 1j * v)
    for a in reals:
        cols.append(1.0 / (s - a))
    return np.stack(cols, axis=1) if cols else np.zeros((len(s), 0), complex)


def _ls(A, rhs):
    """Column-scaled least squares (VF's 'Escale')."""
    sc = np.linalg.norm(A, axis=0)
    sc[sc == 0] = 1.0
    x = np.linalg.lstsq(A / sc, rhs, rcond=None)[0]
    return x / sc


def fit_sigma(s, f, w, pairs, reals, tol=TOL_D):
    """One relaxed-VF least-squares solve. Returns (ct, dt, safeguard): ct are the real coefficients of
    sigma in the basis (pair: c1, c2 with residue c1 + j c2; then reals), dt = d~, and safeguard is True
    iff |d~| < tol forced the re-solve with d~ fixed."""
    ns = len(s)
    N = 2 * len(pairs) + len(reals)
    Phi = basis(s, pairs, reals)
    wc = w[:, None]
    # unknowns x = [c (N), d, c~ (N), d~]; row: w (Phi c + d - f (Phi c~ + d~)) = 0
    A0 = np.hstack([wc * Phi, wc, -wc * f[:, None] * Phi, -(w * f)[:, None]])
    A0 = np.vstack([A0.real, A0.imag])
    # relaxation row: Re sum_k sigma(s_k) = ns (scaled). It keeps sigma from vanishing identically
    # but does not bound d~ away from zero.
    scale = np.linalg.norm(w * f) / ns
    row = np.concatenate([np.zeros(N + 1), scale * Phi.real.sum(axis=0), [scale * ns]])
    A = np.vstack([A0, row])
    rhs = np.concatenate([np.zeros(2 * ns), [scale * ns]])
    x = _ls(A, rhs)
    ct, dt = x[N + 1:2 * N + 1], x[2 * N + 1]
    if abs(dt) >= tol:
        return ct, dt, False
    dt = tol * (1.0 if dt >= 0 else -1.0)           # numpy sign(0) = 0: take +
    x2 = _ls(A0[:, :2 * N + 1], -A0[:, 2 * N + 1] * dt)  # d~ column moved to the right-hand side
    return x2[N + 1:], dt, True


def relocation_matrix(pairs, reals, ct, dt):
    """Dense real H = A - b c~^T / d~ (pairs first) and the secular data (p, r) of sigma."""
    npair, nreal = len(pairs), len(reals)
    n = 2 * npair + nreal
    H = np.zeros((n, n))
    b = np.zeros(n)
    for k, a in enumerate(pairs):
        i = 2 * k
        H[i, i] = H[i + 1, i + 1] = a.real
        H[i, i + 1], H[i + 1, i] = a.imag, -a.imag
        b[i] = 2.0
    for k, a in enumerate(reals):
        H[2 * npair + k, 2 * npair + k] = a
        b[2 * npair + k] = 1.0
    H -= np.outer(b, ct) / dt
    r = np.concatenate([ct[0:2 * npair:2] + 1j * ct[1:2 * npair:2], ct[2 * npair:].astype(complex)])
    p = np.concatenate([np.asarray(pairs, complex), np.asarray(reals, complex)])
    return H, p, r


def classify(lam):
    """Eigenvalues of a real matrix -> (pairs with Im > 0, reals); unstable ones flipped (Re -> -Re)."""
    lam = np.where(lam.real > 0, -lam.real + 1j * lam.imag, lam)
    pairs = lam[lam.imag > 0]
    pairs = pairs[np.argsort(pairs.imag)]
    reals = np.sort(lam[lam.imag == 0].real)
    return pairs, reals


class ElementFit:
    """Per-element VF state; `step()` performs one relaxed-VF iteration and returns its record."""

    def __init__(self, omega, f, n=50, weight="inv_sqrt"):
        omega = np.asarray(omega, float)
        self.s = 1j * omega
        self.f = np.asarray(f, complex)
        a = np.abs(self.f)
        a[a == 0] = a.max() if a.max() > 0 else 1.0
        self.w = {"inv_sqrt": 1 / np.sqrt(a), "inv": 1 / a, "none": np.ones_like(a)}[weight]
        self.pairs, self.reals = start_poles(omega, n)
        self.n_unstable_flipped = 0

    def step(self):
        ct, dt, sg = fit_sigma(self.s, self.f, self.w, self.pairs, self.reals)
        H, p, r = relocation_matrix(self.pairs, self.reals, ct, dt)
        rec = dict(H=H, p=p, r=r, d=float(dt), npair=len(self.pairs), nreal=len(self.reals), safeguard=sg)
        lam = np.linalg.eigvals(H)
        rec["n_unstable"] = int(np.count_nonzero(lam.real > 0))  # zeros VF has to flip
        self.pairs, self.reals = classify(lam)
        if 2 * len(self.pairs) + len(self.reals) != H.shape[0]:
            raise RuntimeError("eigenvalue set is not closed under complex conjugation")
        return rec
