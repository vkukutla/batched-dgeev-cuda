#pragma once
// Single-thread CPU build of the Ehrlich-Aberth kernel of cuda/dpr1_eigvals_ea.cu, for the algorithm-versus-hardware
// comparison. It runs the same algorithm in the same operation order: scaling by an exact power of two,
// the Newton start, Jacobi sweeps (every root updated from the previous iterate of the others), the kick at sweep
// kick_sweep, the backward-error stop, conjugate symmetrisation, the distinctness rule, the directed-rounding
// certificate (radius, relative bound, structured backward error), and the DGEEV-order output. One matrix is one call;
// the "threads" of the CUDA block are loops over the roots.
//
// Directed rounding: CUDA's __dadd_ru etc. are emulated with exact error terms (TwoSum, fma residuals) and nextafter,
// which gives the same results as the hardware instructions (up to the underflow range, which the certificate's range
// checks exclude). Compile with floating-point contraction OFF (g++ -ffp-contract=off, MSVC /fp:strict) so that the
// round-to-nearest parts equal the GPU's --fmad=false build. Not bit-identical where the CUDA code calls device-library
// functions that differ from the host's (hypot for the real-pole start offset, sincospi for the kick direction): those
// only matter for matrices with real poles or roots still iterating at the kick sweep.
//
// Host-only, header-only. Options mirror lapack_cpp::cuda::ea::Options (the fields used here).
#include <cfloat>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <vector>

#include "portable_math.hpp"

namespace eacpu {

struct Options {
  int max_sweeps = 16, kick_sweep = 4;
  double kick_eps = 0.05, real_offset = 0.1, tol = 1e-14, bw_factor = 8.0, distinct_tol = 1e-9;
  bool certify = true, symmetrize = true;
};

struct Result {
  int status = 1;      // 0 accepted, 1 not converged / invalid, 2 certificate failed
  int sweeps = 0;
  double bound = -1.0; // max_i R_i/|x_i| (accepted, certified only)
  double berr = -1.0;
};

namespace detail {

constexpr double kU = 1.1102230246251565e-16;
constexpr double kNnLo = 1.0e-288, kNnHi = 1.0e288;
const double kInf = HUGE_VAL;

inline double up(double x) { return std::nextafter(x, kInf); }
inline double dn(double x) { return std::nextafter(x, -kInf); }

inline double add_ru(double a, double b) {
  const double s = a + b;
  if (!std::isfinite(s)) return s;
  const double bb = s - a, e = (a - (s - bb)) + (b - bb);
  return e > 0.0 ? up(s) : s;
}
inline double add_rd(double a, double b) {
  const double s = a + b;
  if (!std::isfinite(s)) return s;
  const double bb = s - a, e = (a - (s - bb)) + (b - bb);
  return e < 0.0 ? dn(s) : s;
}
inline double sub_ru(double a, double b) { return add_ru(a, -b); }
inline double sub_rd(double a, double b) { return add_rd(a, -b); }
inline double mul_ru(double a, double b) {
  const double p = a * b;
  if (!std::isfinite(p)) return p;
  return std::fma(a, b, -p) > 0.0 ? up(p) : p;
}
inline double mul_rd(double a, double b) {
  const double p = a * b;
  if (!std::isfinite(p)) return p;
  return std::fma(a, b, -p) < 0.0 ? dn(p) : p;
}
inline double div_ru(double a, double b) {
  const double q = a / b;
  if (!std::isfinite(q)) return q;
  const double rem = std::fma(-q, b, a);
  return (rem != 0.0 && ((rem > 0.0) == (b > 0.0))) ? up(q) : q;
}
inline double sqrt_ru(double x) {
  const double s = std::sqrt(x);
  return std::fma(-s, s, x) > 0.0 ? up(s) : s;
}
inline double sqrt_rd(double x) {
  const double s = std::sqrt(x);
  return std::fma(-s, s, x) < 0.0 ? dn(s) : s;
}

struct cd {
  double x, y;
};
inline cd mk(double x, double y) { return {x, y}; }
inline cd operator+(cd a, cd b) { return {a.x + b.x, a.y + b.y}; }
inline cd operator-(cd a, cd b) { return {a.x - b.x, a.y - b.y}; }
inline cd operator*(cd a, cd b) { return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x}; }
inline double nrm2(cd a) { return a.x * a.x + a.y * a.y; }
inline cd rcp(cd a) {
  const double t = 1.0 / nrm2(a);
  return {a.x * t, -a.y * t};
}
inline cd operator/(cd a, cd b) { return a * rcp(b); }

inline void split_pos(double v, int& ex, double& f) {
  std::uint64_t b;
  std::memcpy(&b, &v, 8);
  ex = static_cast<int>((b >> 52) & 0x7ffull) - 1022;
  const std::uint64_t fb = (b & 0x800FFFFFFFFFFFFFull) | (1022ull << 52);
  std::memcpy(&f, &fb, 8);
}
struct MX {
  double m;
  int e;
};
inline MX mx_one() { return {0.5, 1}; }
inline void mx_mul_up(MX& a, double v) {
  int ex;
  double f;
  split_pos(v, ex, f);
  a.m = mul_ru(a.m, f);
  a.e += ex;
  if (a.m < 0.5) { a.m *= 2.0; a.e -= 1; }
}
inline void mx_mul_dn(MX& a, double v) {
  int ex;
  double f;
  split_pos(v, ex, f);
  a.m = mul_rd(a.m, f);
  a.e += ex;
  if (a.m < 0.5) { a.m *= 2.0; a.e -= 1; }
}
inline double absdiff_lo(double a, double b) {
  const double lo = sub_rd(a, b), hi = sub_ru(a, b);
  return lo > 0.0 ? lo : (hi < 0.0 ? -hi : 0.0);
}
inline double absdiff_hi(double a, double b) { return std::fmax(std::fabs(sub_rd(a, b)), std::fabs(sub_ru(a, b))); }
inline double dist2_lo(cd x, cd y) {
  const double ax = absdiff_lo(x.x, y.x), ay = absdiff_lo(x.y, y.y);
  return add_rd(mul_rd(ax, ax), mul_rd(ay, ay));
}

}  // namespace detail

// Per-call scratch (reused across matrices to avoid allocation).
struct Work {
  std::vector<detail::cd> sp, sr, sz, z;
  std::vector<double> R, aux, rel, eta;
  std::vector<int> part, slot;
  std::vector<char> done;
  void size(int n) {
    sp.resize(n); sr.resize(n); sz.resize(n); z.resize(n);
    R.resize(n); aux.resize(n); rel.resize(n); eta.resize(n);
    part.resize(n); slot.resize(n); done.resize(n);
  }
};

// Solves one matrix. p, r: n complex entries (conjugate pairs listed explicitly), D real. Writes wr, wi (DGEEV order)
// and radius[n] (absolute inclusion radii, -1 if not accepted; may be null).
inline Result solve(int n, const std::complex<double>* p, const std::complex<double>* r, double D, const Options& o,
                    Work& w, double* wr, double* wi, double* radius) {
  using namespace detail;
  w.size(n);
  Result res;
  int fail = 0;       // bit 0: status 1, bit 1: status 2
  // ---- scaling ----
  double smax = 0.0;
  bool badin = (D == 0.0) || !std::isfinite(D);
  for (int k = 0; k < n; ++k) {
    smax = std::fmax(smax, std::fmax(std::fabs(p[k].real()), std::fabs(p[k].imag())));
    badin = badin || !std::isfinite(p[k].real()) || !std::isfinite(p[k].imag()) || !std::isfinite(r[k].real()) ||
            !std::isfinite(r[k].imag());
  }
  if (!(smax > 0.0) || !std::isfinite(smax)) smax = 1.0;
  int sex;
  {
    int ex;
    std::frexp(smax, &ex);
    if (ex > 900 || ex < -900) { badin = true; ex = 0; }
    sex = ex;
    smax = std::ldexp(1.0, ex);
  }
  const double sinv = std::ldexp(1.0, -sex);
  bool inexact = false;
  for (int k = 0; k < n; ++k) {
    const double px = p[k].real(), py = p[k].imag(), rx = r[k].real(), ry = r[k].imag();
    const cd qs = mk(px * sinv, py * sinv), cs = mk(rx * sinv, ry * sinv);
    w.sp[k] = qs;
    w.sr[k] = cs;
    if (!(qs.x * smax == px && qs.y * smax == py && cs.x * smax == rx && cs.y * smax == ry)) inexact = true;
  }
  if (badin || inexact) fail |= 1;
  const bool bad_input = fail != 0;
  auto& sp = w.sp;
  auto& sr = w.sr;
  auto& sz = w.sz;
  auto& z = w.z;

  // ---- exact conjugate closure of the input ----
  int s_sym = 0;
  if (!bad_input && o.symmetrize) {
    for (int t = 0; t < n; ++t) {
      const cd pk = sp[t], rk = sr[t];
      bool ok = true;
      if (pk.y == 0.0) {
        ok = (rk.y == 0.0);
      } else {
        int same = 0, conj = 0;
        for (int j = 0; j < n; ++j) {
          same += (sp[j].x == pk.x && sp[j].y == pk.y && sr[j].x == rk.x && sr[j].y == rk.y);
          conj += (sp[j].x == pk.x && sp[j].y == -pk.y && sr[j].x == rk.x && sr[j].y == -rk.y);
        }
        ok = (same == conj);
      }
      if (!ok) s_sym = 2;
    }
  }
  const bool sym = o.symmetrize && !bad_input && (s_sym == 0);

  // ---- start ----
  for (int t = 0; t < n; ++t) {
    w.done[t] = bad_input ? 1 : 0;
    z[t] = mk(0.0, 0.0);
  }
  if (!bad_input) {
    for (int t = 0; t < n; ++t) {
      const cd pk = sp[t];
      cd acc = mk(D, 0.0);
      for (int j = 0; j < n; ++j) {
        if (j == t) continue;
        acc = acc + sr[j] / (pk - sp[j]);
      }
      cd zz = pk - sr[t] / acc;
      if (pk.y == 0.0) {
        int cnt = 0;
        for (int j = 0; j < t; ++j) cnt += (sp[j].y == 0.0);
        const double sgn = (cnt & 1) ? -1.0 : 1.0;
        zz.y += sgn * o.real_offset * std::hypot(zz.x, zz.y);
      }
      z[t] = zz;
      sz[t] = zz;
    }
  }
  const double bwlim = o.bw_factor * kU;
  std::vector<int> bwcnt(n, 0);
  std::vector<cd> znew(n);
  int used = 0;
  for (int sweep = 1; sweep <= o.max_sweeps; ++sweep) {
    for (int t = 0; t < n; ++t) {
      cd c = mk(0.0, 0.0);
      cd zt = z[t];
      if (!w.done[t]) {
        cd s = mk(D, 0.0), spp = mk(0.0, 0.0), pol = mk(0.0, 0.0);
        double sab = std::fabs(D);
        for (int k = 0; k < n; ++k) {
          const cd inv = rcp(zt - sp[k]);
          const cd tk = sr[k] * inv;
          s = s + tk;
          sab += std::fabs(tk.x) + std::fabs(tk.y);
          spp = spp - tk * inv;
          pol = pol + inv;
        }
        cd ab = mk(0.0, 0.0);
        for (int j = 0; j < n; ++j) {
          if (j == t) continue;
          ab = ab + rcp(zt - sz[j]);
        }
        if (s.x == 0.0 && s.y == 0.0) {
          w.done[t] = 1;
        } else {
          c = rcp((spp / s) + pol - ab);
          zt = zt - c;
          if (bwlim > 0.0 && std::fabs(s.x) + std::fabs(s.y) <= bwlim * sab) ++bwcnt[t]; else bwcnt[t] = 0;
          if (!(nrm2(c) > o.tol * o.tol * nrm2(zt)) || bwcnt[t] >= 2) w.done[t] = std::isfinite(zt.x) && std::isfinite(zt.y);
        }
      }
      znew[t] = zt;
    }
    for (int t = 0; t < n; ++t) { z[t] = znew[t]; sz[t] = znew[t]; }
    used = sweep;
    bool all = true;
    for (int t = 0; t < n; ++t) all = all && w.done[t];
    if (all) break;
    if (sweep == o.kick_sweep) {
      for (int t = 0; t < n; ++t) {
        if (w.done[t]) continue;
        double ks, kc;
        const double frac = std::fmod(t * (0.6180339887 * 7.0) + 0.3, 1.0);
        tu::dm::sincos(6.283185307179586 * frac, ks, kc);
        z[t] = z[t] * mk(1.0 + o.kick_eps * kc, o.kick_eps * ks);
        sz[t] = z[t];
      }
    }
  }
  res.sweeps = used;

  // ---- validity ----
  if (!bad_input) {
    bool ok = true;
    for (int t = 0; t < n; ++t) ok = ok && w.done[t] && std::isfinite(z[t].x) && std::isfinite(z[t].y);
    if (!ok) fail |= 1;
  }
  // ---- conjugate symmetrisation ----
  bool symdone = false;
  if (sym && fail == 0) {
    for (int t = 0; t < n; ++t) {
      double best = kInf;
      int bj = -1;
      for (int j = 0; j < n; ++j) {
        if (j == t) continue;
        const double dx = sz[j].x - z[t].x, dy = sz[j].y + z[t].y;
        const double d2 = dx * dx + dy * dy;
        if (d2 < best) { best = d2; bj = j; }
      }
      const double self = 4.0 * z[t].y * z[t].y;
      w.part[t] = (bj >= 0 && best < self) ? bj : -1;
    }
    for (int t = 0; t < n; ++t)
      if (w.part[t] >= 0 && w.part[w.part[t]] != t) fail |= 1;
    if (fail == 0) {
      std::vector<cd> xs(n);
      for (int t = 0; t < n; ++t) {
        const int j = w.part[t];
        if (j < 0) {
          xs[t] = mk(z[t].x, 0.0);
        } else {
          const cd zj = sz[j];
          const double a = 0.5 * (z[t].x + zj.x);
          const double b = 0.5 * (std::fabs(z[t].y) + std::fabs(zj.y));
          const bool upper = (z[t].y > zj.y) || (z[t].y == zj.y && t < j);
          xs[t] = mk(a, upper ? b : -b);
        }
      }
      for (int t = 0; t < n; ++t) { z[t] = xs[t]; sz[t] = xs[t]; }
      symdone = true;
    }
  }
  // ---- distinctness ----
  if (fail == 0) {
    for (int t = 0; t < n && !(fail & 1); ++t) {
      const double zz = nrm2(z[t]);
      for (int j = 0; j < n; ++j) {
        if (j == t) continue;
        const double dx = z[t].x - sz[j].x, dy = z[t].y - sz[j].y;
        const double d2 = dx * dx + dy * dy;
        if (o.certify ? (d2 == 0.0) : (d2 < o.distinct_tol * o.distinct_tol * zz)) { fail |= 1; break; }
      }
    }
  }
  int status = fail ? 1 : 0;
  double bnd = -1.0, berr = -1.0;
  std::vector<double>& Rv = w.R;
  if (status == 0 && o.certify) {
    bool anybad = false;
    for (int t = 0; t < n; ++t) {
      bool bad = false;
      double Ri = 0.0, rel_i = 0.0, eta_i = 0.0;
      double sx = D, sy = 0.0, T1u = 0.0, T1d = 0.0, A1 = 0.0;
      MX num = mx_one();
      for (int k = 0; k < n; ++k) {
        const double px = sp[k].x, py = sp[k].y, rx = sr[k].x, ry = sr[k].y;
        const double dx = z[t].x - px, dy = z[t].y - py;
        const double nn = dx * dx + dy * dy;
        if (!(nn >= kNnLo && nn <= kNnHi)) { bad = true; break; }
        const double tt = 1.0 / nn;
        const double ix = dx * tt, iy = -(dy * tt);
        const double tx = rx * ix - ry * iy;
        const double ty = rx * iy + ry * ix;
        sx = sx + tx;
        sy = sy + ty;
        T1u = add_ru(T1u, add_ru(std::fabs(tx), std::fabs(ty)));
        T1d = add_rd(T1d, add_rd(std::fabs(tx), std::fabs(ty)));
        A1 = add_ru(A1, add_ru(std::fabs(sx), std::fabs(sy)));
        const double hx = absdiff_hi(z[t].x, px), hy = absdiff_hi(z[t].y, py);
        const double nnu = add_ru(mul_ru(hx, hx), mul_ru(hy, hy));
        if (!(nnu >= kNnLo && nnu <= kNnHi)) { bad = true; break; }
        mx_mul_up(num, nnu);
      }
      MX den = mx_one();
      for (int j = 0; j < n && !bad; ++j) {
        if (j == t) continue;
        const double nnl = dist2_lo(z[t], sz[j]);
        if (!(nnl >= kNnLo && nnl <= kNnHi)) { bad = true; break; }
        mx_mul_dn(den, nnl);
      }
      if (!bad) {
        const double tiny = 4.9406564584124654e-324;
        const double slack = mul_ru(tiny, static_cast<double>(8 * n + 32));
        const double E = add_ru(mul_ru(kU, add_ru(mul_ru(10.0, T1u), A1)), slack);
        const double s2 = add_ru(mul_ru(std::fabs(sx), std::fabs(sx)), mul_ru(std::fabs(sy), std::fabs(sy)));
        const double sig = add_ru(sqrt_ru(s2), E);
        double Q = div_ru(num.m, den.m);
        int e = num.e - den.e;
        if (e & 1) { Q *= 2.0; e -= 1; }
        const double sq = sqrt_ru(Q);
        const double A = div_ru(mul_ru(static_cast<double>(n), sig), std::fabs(D));
        double Rm = mul_ru(A, sq);
        if (!std::isfinite(Rm)) {
          bad = true;
        } else {
          Rm = std::fmax(Rm, 1.0e-270);
          int ex2;
          double f2;
          split_pos(Rm, ex2, f2);
          const int tt2 = ex2 + e / 2;
          if (tt2 > 1000) bad = true;
          else Ri = (tt2 < -1000) ? std::ldexp(1.0, -1000) : std::ldexp(f2, tt2);
        }
        const double xl = sqrt_rd(add_rd(mul_rd(std::fabs(z[t].x), std::fabs(z[t].x)), mul_rd(std::fabs(z[t].y), std::fabs(z[t].y))));
        rel_i = div_ru(Ri, xl);
        const double Tlo = mul_rd(T1d, 0.7071067) * 0.999999;
        eta_i = (Tlo > 0.0) ? div_ru(sig, Tlo) : kInf;
      }
      Rv[t] = bad ? kInf : Ri;
      w.rel[t] = rel_i;
      w.eta[t] = eta_i;
      anybad = anybad || bad;
    }
    if (anybad) fail |= 2;
    if (!anybad) {
      for (int t = 0; t < n && !(fail & 2); ++t) {
        for (int j = 0; j < n; ++j) {
          if (j == t) continue;
          const double rs = add_ru(Rv[t], Rv[j]);
          const double rs2 = mul_ru(rs, rs);
          const double nnl = dist2_lo(z[t], sz[j]);
          if (!(nnl > rs2)) { fail |= 2; break; }
        }
      }
    }
    status = fail ? (((fail & 1) ? 1 : 2)) : 0;
    if (status == 0) {
      double mx = 0.0, me = 0.0;
      for (int j = 0; j < n; ++j) { mx = std::fmax(mx, w.rel[j]); me = std::fmax(me, w.eta[j]); }
      bnd = mx;
      berr = me;
    }
  }
  // ---- output in DGEEV order ----
  for (int t = 0; t < n; ++t) {
    int slot = t;
    if (symdone) {
      slot = 0;
      for (int k = 0; k < t; ++k) {
        const int pk_ = w.part[k];
        slot += (pk_ < 0) ? 1 : (sz[k].y > 0.0 ? 2 : 0);
      }
      const int pt = w.part[t];
      if (pt >= 0 && !(sz[t].y > 0.0)) {
        int s2 = 0;
        for (int k = 0; k < pt; ++k) {
          const int q = w.part[k];
          s2 += (q < 0) ? 1 : (sz[k].y > 0.0 ? 2 : 0);
        }
        slot = s2 + 1;
      }
    }
    wr[slot] = std::ldexp(z[t].x, sex);
    wi[slot] = std::ldexp(z[t].y, sex);
    if (radius) radius[slot] = (status == 0) ? (o.certify ? mul_ru(Rv[t], smax) : 0.0) : -1.0;
  }
  res.status = status;
  res.bound = status == 0 ? (o.certify ? bnd : 0.0) : -1.0;
  res.berr = status == 0 ? (o.certify ? berr : 0.0) : -1.0;
  return res;
}

}  // namespace eacpu
