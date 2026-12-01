#pragma once
// Adversarial DPR1 instances for the Ehrlich-Aberth kernel (tests/gpu/test_ea_rigor.cu, bench/bench_ea_rigor.cu).
//
// An instance is the explicit conjugate-closed data (p, r, D) of sigma(z) = D + sum_k r_k / (z - p_k), the
// equivalent real block matrix H = A - b c^T / D (same convention as tests/common/dpr1_util.hpp and the library's
// builder: a pair (p, r), Im p > 0, is the block [[a, w], [-w, a]] with b = (2, 0), c = (Re r, Im r); a real pole
// is p with b = 1, c = r), and the unitary-equivalent complex factors b', c' for eigenvalue condition numbers.
//
// Families (all deterministic from a seed; none uses tests/common/generators.hpp):
//   nearmult   a cluster of 2 or 3 zeros of relative spacing eps in {1e-3 .. 1e-11} (zeros prescribed, residues from
//              the partial-fraction formula)
//   coalesce   a real pair a +- eps turning into a complex pair a +- i eps through a double zero
//   smalld     VF-like poles, Gaussian residues, D in {1, 1e-1, ..., 1e-4}
//   heavy      residue magnitudes log-uniform over 7 decades (per pole)
//   zeronear0  generic zeros plus one real zero or a complex pair at 1e-8 .. 1e-14 of the pole scale
//   cluster    poles in tight clusters (MPSolve-style secular test), width 1e-3 .. 1e-8
//   realspd    all poles real, residues > 0, D > 0: all n zeros are real
//   dup        repeated poles (the start formula breaks down: dense fallback expected)
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "portable_math.hpp"
#include "test_util.hpp"

namespace eaadv {

using cplx = std::complex<double>;
using ccx = std::complex<long double>;

struct Inst {
  std::string family;
  int n = 0;
  std::vector<cplx> p, r, bp, cp;  // explicit conjugate-closed data; bp, cp: unitary-equivalent factors
  double D = 1.0;
  std::vector<double> H;           // n x n column-major real block matrix
  double hnorm = 0.0;
};

struct Structure {
  std::vector<cplx> up;       // poles with Im > 0
  std::vector<double> real;   // real poles
  int n() const { return 2 * static_cast<int>(up.size()) + static_cast<int>(real.size()); }
};

// Fill explicit lists and H from structure + residues (r_up per upper pole, r_real per real pole).
inline Inst assemble(const std::string& family, const Structure& s, const std::vector<cplx>& r_up,
                     const std::vector<double>& r_real, double D) {
  Inst I;
  I.family = family;
  I.n = s.n();
  I.D = D;
  const int n = I.n;
  for (std::size_t j = 0; j < s.up.size(); ++j) {
    I.p.push_back(s.up[j]);
    I.r.push_back(r_up[j]);
    I.p.push_back(std::conj(s.up[j]));
    I.r.push_back(std::conj(r_up[j]));
  }
  for (std::size_t j = 0; j < s.real.size(); ++j) {
    I.p.push_back(cplx(s.real[j], 0.0));
    I.r.push_back(cplx(r_real[j], 0.0));
  }
  I.H.assign(static_cast<std::size_t>(n) * n, 0.0);
  std::vector<double> diag(n, 0.0), off(n, 0.0), b(n, 0.0), c(n, 0.0);
  std::vector<int> offc(n, -1);
  I.bp.assign(n, 0.0);
  I.cp.assign(n, 0.0);
  int pos = 0;
  const double rt2 = std::sqrt(2.0);
  for (std::size_t j = 0; j < s.up.size(); ++j) {
    const cplx a = s.up[j], rr = r_up[j];
    diag[pos] = a.real(); off[pos] = a.imag(); offc[pos] = pos + 1; b[pos] = 2.0; c[pos] = rr.real();
    diag[pos + 1] = a.real(); off[pos + 1] = -a.imag(); offc[pos + 1] = pos; b[pos + 1] = 0.0; c[pos + 1] = rr.imag();
    I.bp[pos] = rt2; I.cp[pos] = rr / rt2;
    I.bp[pos + 1] = rt2; I.cp[pos + 1] = std::conj(rr) / rt2;
    pos += 2;
  }
  for (std::size_t j = 0; j < s.real.size(); ++j) {
    diag[pos] = s.real[j]; b[pos] = 1.0; c[pos] = r_real[j];
    I.bp[pos] = 1.0; I.cp[pos] = r_real[j];
    ++pos;
  }
  double s2 = 0.0;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      double v = 0.0;
      if (j == i) v = diag[i];
      if (j == offc[i]) v = off[i];
      v -= b[i] * c[j] / D;
      I.H[i + static_cast<std::size_t>(j) * n] = v;
      s2 += v * v;
    }
  I.hnorm = std::sqrt(s2);
  return I;
}

// Rebuild an instance (H, b', c', ||H||) from explicit conjugate-closed data (p, r, D): upper poles and real poles
// are taken in list order, lower poles are implied.
inline Inst from_explicit(const std::string& family, const std::vector<cplx>& p, const std::vector<cplx>& r, double D) {
  Structure s;
  std::vector<cplx> rup;
  std::vector<double> rre;
  for (std::size_t k = 0; k < p.size(); ++k) {
    if (p[k].imag() > 0.0) { s.up.push_back(p[k]); rup.push_back(r[k]); }
    else if (p[k].imag() == 0.0) { s.real.push_back(p[k].real()); rre.push_back(r[k].real()); }
  }
  return assemble(family, s, rup, rre, D);
}

// Residues from prescribed zeros: sigma(z) = D prod_i (z - zeta_i) / prod_k (z - p_k), r_k = D prod_i (p_k - zeta_i) /
// prod_{j != k} (p_k - p_j). zeta: upper zeros (mirrored) and real zeros. Evaluated in portable double-double
// arithmetic (tu::dm::dd; the factors are interleaved so that no intermediate overflows). Earlier revisions used
// long double, which is 64 bits on MSVC and 80 bits on GCC.
inline Inst from_zeros(const std::string& family, const Structure& s, const std::vector<cplx>& zup,
                       const std::vector<double>& zreal, double D) {
  using tu::dm::dd::C;
  std::vector<C> P, Z;
  for (cplx a : s.up) { P.push_back(tu::dm::dd::from(a.real(), a.imag())); P.push_back(tu::dm::dd::from(a.real(), -a.imag())); }
  for (double a : s.real) P.push_back(tu::dm::dd::from(a, 0.0));
  for (cplx a : zup) { Z.push_back(tu::dm::dd::from(a.real(), a.imag())); Z.push_back(tu::dm::dd::from(a.real(), -a.imag())); }
  for (double a : zreal) Z.push_back(tu::dm::dd::from(a, 0.0));
  auto res = [&](const C& pk, std::size_t self) {
    C r = tu::dm::dd::from(D, 0.0);
    const std::size_t m = std::max(Z.size(), P.size());
    for (std::size_t i = 0; i < m; ++i) {
      if (i < Z.size()) r = tu::dm::dd::mul(r, tu::dm::dd::sub(pk, Z[i]));
      if (i < P.size() && i != self) r = tu::dm::dd::div(r, tu::dm::dd::sub(pk, P[i]));
    }
    return tu::dm::dd::to_double(r);
  };
  std::vector<cplx> rup;
  std::vector<double> rre;
  std::size_t idx = 0;
  for (std::size_t j = 0; j < s.up.size(); ++j, idx += 2) rup.push_back(res(P[idx], idx));
  for (std::size_t j = 0; j < s.real.size(); ++j, ++idx) rre.push_back(res(P[idx], idx).real());
  return assemble(family, s, rup, rre, D);
}

// Portable generator (tu::Rng: std::mt19937_64 + deterministic Box-Muller, see test_util.hpp).
struct Rng {
  tu::Rng g;
  explicit Rng(std::uint64_t seed) : g(seed * 0x9E3779B97F4A7C15ull + 12345) {}
  double u(double a, double b) { return g.uniform(a, b); }
  double nrm() { return g.normal(); }
};

// A complex N(0,1) + i N(0,1) value; the two draws are sequenced (function-argument order is unspecified).
inline cplx nrm_cplx(Rng& g) {
  const double re = g.nrm();
  const double im = g.nrm();
  return cplx(re, im);
}

// VF-like pole structure: upper poles p = -beta/100 + i beta, beta linear in [1, 100]; nreal real poles.
inline Structure vf_poles(int npair, int nreal, Rng& g, bool jitter = true) {
  Structure s;
  for (int j = 0; j < npair; ++j) {
    const double beta = 1.0 + 99.0 * (j + 0.5) / npair * (jitter ? g.u(0.9, 1.1) : 1.0);
    s.up.push_back(cplx(-beta / 100.0, beta));
  }
  for (int j = 0; j < nreal; ++j) s.real.push_back(-tu::dm::pow10(g.u(-1.0, 1.8)) * (1.0 + 1e-3 * j));
  return s;
}

inline void split_n(int n, double real_frac, int& npair, int& nreal) {
  nreal = static_cast<int>(real_frac * n + 0.5);
  if ((n - nreal) % 2) ++nreal;
  if (nreal > n) nreal = n - (n % 2);
  npair = (n - nreal) / 2;
}

// zeros near the poles (generic): each zero is a pole displaced by a relative offset.
inline void generic_zeros(const Structure& s, Rng& g, std::vector<cplx>& zup, std::vector<double>& zreal, double spread) {
  for (cplx a : s.up) {
    const double zr_ = spread * g.nrm();
    const double zi_ = spread * g.nrm();
    cplx z = tu::dm::mul(a, cplx(1.0 + zr_, zi_));
    if (z.imag() <= 0) z = cplx(z.real(), -z.imag() + 1e-3 * tu::dm::abs(a));
    zup.push_back(z);
  }
  for (double a : s.real) zreal.push_back(a * (1.0 + spread * std::fabs(g.nrm()) + 0.05));
}

inline Inst make_nearmult(int n, int k, double eps, std::uint64_t seed) {
  Rng g(seed);
  int npair, nreal;
  split_n(n, 0.15, npair, nreal);
  Structure s = vf_poles(npair, nreal, g);
  std::vector<cplx> zup;
  std::vector<double> zre;
  generic_zeros(s, g, zup, zre, 0.2);
  // replace the first k upper zeros by a cluster of spacing eps around the first one
  const int kk = std::min<int>(k, static_cast<int>(zup.size()));
  const cplx c = zup[0];
  for (int j = 1; j < kk; ++j) zup[j] = c + eps * tu::dm::abs(c) * cplx(tu::dm::cos(1.3 * j), tu::dm::sin(1.3 * j) * 0.5 + 0.3);
  char nm[64];
  std::snprintf(nm, sizeof nm, "nearmult_k%d_e%.0e", k, eps);
  return from_zeros(nm, s, zup, zre, 1.0);
}

inline Inst make_coalesce(int n, double eps, bool complex_pair, std::uint64_t seed) {
  Rng g(seed);
  int npair, nreal;
  split_n(n, 0.25, npair, nreal);
  if (nreal < 2) { nreal += 2; --npair; }
  Structure s = vf_poles(npair, nreal, g);
  std::vector<cplx> zup;
  std::vector<double> zre;
  generic_zeros(s, g, zup, zre, 0.2);
  const double a = zre.empty() ? -1.0 : zre[0];
  if (complex_pair) {
    // swap the first two real zeros for one complex pair a +- i eps: need one fewer real zero pair
    zre.erase(zre.begin(), zre.begin() + 2);
    zup.push_back(cplx(a, eps * std::fabs(a)));
    // keep n: one upper zero (two entries) replaced two real zeros
  } else {
    zre[0] = a * (1.0 - eps);
    zre[1] = a * (1.0 + eps);
  }
  char nm[64];
  std::snprintf(nm, sizeof nm, "coalesce_%s_e%.0e", complex_pair ? "cplx" : "real", eps);
  // fix the zero count to n if needed (zup grew by one pair, zre shrank by two)
  Structure s2 = s;
  if (complex_pair) {
    // n unchanged: 2 real zeros -> 1 pair
  }
  return from_zeros(nm, s2, zup, zre, 1.0);
}

inline Inst make_smalld(int n, double D, double scale, double real_frac, std::uint64_t seed) {
  Rng g(seed);
  int npair, nreal;
  split_n(n, real_frac, npair, nreal);
  Structure s = vf_poles(npair, nreal, g);
  std::vector<cplx> rup;
  std::vector<double> rre;
  for (cplx a : s.up) rup.push_back(nrm_cplx(g) * tu::dm::abs(a) * scale);
  for (double a : s.real) rre.push_back(g.nrm() * std::fabs(a) * scale);
  char nm[64];
  std::snprintf(nm, sizeof nm, "smalld_D%.0e_s%.0e", D, scale);
  return assemble(nm, s, rup, rre, D);
}

inline Inst make_heavy(int n, double real_frac, std::uint64_t seed) {
  Rng g(seed);
  int npair, nreal;
  split_n(n, real_frac, npair, nreal);
  Structure s = vf_poles(npair, nreal, g);
  std::vector<cplx> rup;
  std::vector<double> rre;
  for (cplx a : s.up) {
    const double mag = tu::dm::abs(a) * tu::dm::pow10(g.u(-5.0, 2.0));
    const double ph = g.u(0.0, 6.283185307179586);
    rup.push_back(cplx(tu::dm::cos(ph), tu::dm::sin(ph)) * mag);
  }
  for (double a : s.real) {
    const double sgn = g.u(0, 1) < 0.5 ? -1.0 : 1.0;  // draws sequenced: argument evaluation order is unspecified
    const double ex = g.u(-5.0, 2.0);
    rre.push_back(sgn * std::fabs(a) * tu::dm::pow10(ex));
  }
  return assemble("heavy_tail", s, rup, rre, 1.0);
}

inline Inst make_zeronear0(int n, int expo, bool pair, std::uint64_t seed) {
  Rng g(seed);
  int npair, nreal;
  split_n(n, 0.25, npair, nreal);
  if (nreal < 2) { nreal += 2; --npair; }
  Structure s = vf_poles(npair, nreal, g);
  std::vector<cplx> zup;
  std::vector<double> zre;
  generic_zeros(s, g, zup, zre, 0.2);
  const double tiny = tu::dm::pow10(-expo);
  if (pair) {
    zre.erase(zre.begin(), zre.begin() + 2);
    zup.push_back(cplx(0.0, tiny * 100.0));
  } else {
    zre[0] = (seed % 2 ? -1.0 : 1.0) * tiny;  // one tiny real zero; the others generic
  }
  char nm[64];
  std::snprintf(nm, sizeof nm, "zero0_%s_1e-%d", pair ? "pair" : "real", expo);
  return from_zeros(nm, s, zup, zre, 1.0);
}

inline Inst make_cluster(int n, int cluster_size, double width, std::uint64_t seed) {
  Rng g(seed);
  Structure s;
  const int npair = n / 2, nreal = n - 2 * npair;
  const int ncl = std::max(1, npair / cluster_size);
  for (int j = 0; j < npair; ++j) {
    const int cl = j % ncl;
    const double beta = 1.0 + 99.0 * (cl + 0.5) / ncl;
    const double t = width * beta * (j / ncl + g.u(0.0, 1.0));
    s.up.push_back(cplx(-beta / 100.0 + t * 0.3, beta + t));
  }
  for (int j = 0; j < nreal; ++j) s.real.push_back(-1.0 - width * j);
  std::vector<cplx> rup;
  std::vector<double> rre;
  for (cplx a : s.up) rup.push_back(nrm_cplx(g) * tu::dm::abs(a) * 0.1);
  for (double a : s.real) rre.push_back(g.nrm() * 0.1);
  char nm[64];
  std::snprintf(nm, sizeof nm, "cluster_c%d_w%.0e", cluster_size, width);
  return assemble(nm, s, rup, rre, 1.0);
}

inline Inst make_realspd(int n, std::uint64_t seed) {
  Rng g(seed);
  Structure s;
  for (int j = 0; j < n; ++j) s.real.push_back(-1.0 - j * g.u(0.5, 1.5));
  std::sort(s.real.begin(), s.real.end());
  std::vector<double> rre;
  for (int j = 0; j < n; ++j) rre.push_back(tu::dm::pow10(g.u(-2, 1)));
  return assemble("realspd", s, {}, rre, 1.0 + g.u(0.0, 1.0));
}

inline Inst make_dup(int n, std::uint64_t seed) {
  Rng g(seed);
  int npair, nreal;
  split_n(n, 0.0, npair, nreal);
  Structure s = vf_poles(npair, nreal, g);
  if (s.up.size() >= 2) s.up[1] = s.up[0];
  std::vector<cplx> rup;
  std::vector<double> rre;
  for (cplx a : s.up) rup.push_back(nrm_cplx(g) * tu::dm::abs(a) * 0.3);
  for (double a : s.real) rre.push_back(g.nrm() * std::fabs(a) * 0.3);
  return assemble("dup_poles", s, rup, rre, 1.0);
}

}  // namespace eaadv
