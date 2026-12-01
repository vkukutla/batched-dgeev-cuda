#pragma once
// Test-matrix generators for the end-to-end harness, the GPU tests and the
// benchmarks.
//
// Refs:    [GVL13] §7.2
//
// Four kinds of input, all as column-major n x n matrices:
//   (a) random normal, and (b) a smooth deterministic "legacy" matrix;
//   (c) DPR1 matrices: diagonal-plus-rank-one in real block form,
//       H = A - b c^T / d (see dpr1_matrix), in several variants (linear,
//       4-decade and 7-decade log-spaced spectra of A, residue scales from
//       1e-6 to 1, several d, real poles);
//   (d) edge cases: n = 0, 1, 2, zero, identity, triangular, permuted
//       triangular, block-isolated, companion, Jordan, 1e+-300 scalings, NaN and
//       Inf entries.
//
// Every generator is a pure function of (name, n, seed): the same arguments
// give the same bits on every run. Header-only, host-only (uses std::).
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "test_util.hpp"

namespace gen {

using cplx = std::complex<double>;

constexpr double kPi = 3.14159265358979323846;

// What the DPR1 generator knows about its matrix: enough to evaluate the
// secular function
//   sigma(z) = d + sum_k [ r_k/(z - p_k) + conj(r_k)/(z - conj(p_k)) ]
// (the conjugate term only for a complex pair) whose zeros are the eigenvalues
// of H.
struct Dpr1Data {
  std::vector<cplx> p;        // p_k: the pole with Im p_k > 0 for a pair; real for a real pole
  std::vector<cplx> r;        // r_k = c1 + i*c2 for a pair; real for a real pole
  std::vector<char> is_real;  // 1: real pole (b = 1, one row of H); 0: complex pair (two rows)
  double d = 1.0;             // the scalar d of H = A - b c^T / d
  std::vector<cplx> zeros;    // the prescribed eigenvalues (all n, conjugates listed), when built with unstable_frac >= 0
};

// One generated matrix plus what a test may assume about it.
struct TestMatrix {
  std::string name;
  int n = 0;
  int lda = 1;                // max(n, 1): the matrix is stored compactly
  std::vector<double> a;      // lda * max(n, 1) entries, column-major
  bool standard = false;      // finite and expected to converge: tests demand info == 0
  bool nonfinite = false;     // holds a NaN or an Inf (the contract is info = -4)
  bool has_dpr1 = false;
  Dpr1Data dpr1;              // valid when has_dpr1
  std::vector<cplx> known;    // exact eigenvalues, when known (else empty)
  double known_tol = 0.0;     // |lambda - known| <= known_tol * max(1, |known|)

  double& at(int i, int j) {  // 0-based (i = row, j = column)
    return a[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * static_cast<std::size_t>(lda)];
  }
  double at(int i, int j) const {
    return a[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * static_cast<std::size_t>(lda)];
  }
};

// A named, size- and seed-parameterised generator.
struct Family {
  std::string name;
  bool standard;
  std::function<TestMatrix(int n, std::uint64_t seed)> make;
  // Largest n the end-to-end test runs this family at (families() still builds
  // any n). The scaling-boundary families only need small matrices, and the
  // N > 75 checks (dgeevx, DLAQR0) are slow.
  int max_n = 1 << 30;
};

namespace detail {

// FNV-1a over a family name: the default random-stream key of a family.
inline std::uint64_t name_key(const std::string& name) {
  std::uint64_t h = 1469598103934665603ull;
  for (char ch : name) h = (h ^ static_cast<unsigned char>(ch)) * 1099511628211ull;
  return h;
}

// Random-stream seed of matrix (key, n, seed).
inline std::uint64_t mix_key(std::uint64_t h, int n, std::uint64_t seed) {
  h ^= static_cast<std::uint64_t>(n) * 0x9E3779B97F4A7C15ull;
  h ^= (seed + 1) * 0xBF58476D1CE4E5B9ull;
  h ^= h >> 31;
  return h;
}

inline std::uint64_t mix(const std::string& name, int n, std::uint64_t seed) {
  return mix_key(name_key(name), n, seed);
}

inline TestMatrix blank(const std::string& name, int n) {
  TestMatrix t;
  t.name = name;
  t.n = n;
  t.lda = n > 1 ? n : 1;
  t.a.assign(static_cast<std::size_t>(t.lda) * (n > 1 ? n : 1), 0.0);
  return t;
}

inline void shuffle(std::vector<int>& v, tu::Rng& rng) {
  for (int i = static_cast<int>(v.size()) - 1; i >= 1; --i) {
    const int j = rng.uniform_int(0, i);
    const int t = v[i];
    v[i] = v[j];
    v[j] = t;
  }
}

// P A P^T for the permutation i -> perm[i]: out(perm[i], perm[j]) = in(i, j).
inline void permute_symmetric(TestMatrix& t, const std::vector<int>& perm) {
  const std::vector<double> src = t.a;
  for (int j = 0; j < t.n; ++j)
    for (int i = 0; i < t.n; ++i)
      t.a[static_cast<std::size_t>(perm[i]) + static_cast<std::size_t>(perm[j]) * t.lda] =
          src[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * t.lda];
}

inline TestMatrix random_dense(const std::string& name, int n, std::uint64_t seed) {
  TestMatrix t = blank(name, n);
  tu::Rng rng(mix(name, n, seed));
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) t.at(i, j) = rng.normal();
  return t;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// dpr1_beta: imaginary part beta (rad/s) of pole k at band position t in [0, 1]
//
// Lin is the default: beta = 2*pi*f with f linear over [1.6e5, 1.6e8], i.e.
// beta in [1.0053e6, 1.0053e9] rad/s, uniformly spaced. Log4 and Log4Norm are
// log-spaced over 4 decades (2*pi*[1e6, 1e10] rad/s; Log4Norm divides
// the whole matrix by 2*pi*1e10 so that max |p| is about 1), Wide7 over 7
// decades (2*pi*[1e3, 1e10] rad/s).
// ---------------------------------------------------------------------------
enum class Band {
  Lin,       // linear, 2*pi*[1.6e5, 1.6e8] rad/s
  Log4,      // log-spaced, 2*pi*[1e6, 1e10] rad/s, unnormalized
  Log4Norm,  // the same, divided by 2*pi*1e10
  Wide7      // log-spaced, 2*pi*[1e3, 1e10] rad/s (7 decades)
};

inline double dpr1_beta(Band band, double t) {
  double f;
  switch (band) {
    case Band::Lin: {
      const double fmax = 160e6, fmin = fmax / 1000.0;
      f = fmin + (fmax - fmin) * t;                     // linear
      break;
    }
    case Band::Log4:
    case Band::Log4Norm:
      f = 1e6 * tu::dm::pow(1e10 / 1e6, t);                // log-spaced over 4 decades
      break;
    default:  // Band::Wide7
      f = 1e3 * tu::dm::pow(1e10 / 1e3, t);                // log-spaced over 7 decades
      break;
  }
  return 2.0 * kPi * f;                                 // rad/s
}

// Knobs of one DPR1 test matrix.
struct Dpr1Spec {
  Band band = Band::Lin;
  double res_scale = 0.1;     // s: residues c ~ N(0,1) * |p| * s
  double d = 1.0;             // the scalar d of H = A - b c^T / d
  double real_frac = 0.0;     // fraction of the pairs replaced by two real poles each
  double matrix_scale = 1.0;  // whole matrix multiplied by this (1e+-150 variants)
  // Heavy-tailed residues (0 = off, the default, which leaves the random stream untouched): each pole gets
  // the scale s_k = s * 10^u_k with u_k uniform in [-res_logspan/2, +res_logspan/2], i.e. the residue scales
  // are log-uniform over res_logspan decades. Real VF relocation matrices span more than 7 decades.
  double res_logspan = 0.0;
  // Prescribed zeros (negative = off, the default). When >= 0 the residues are NOT drawn at random: the
  // eigenvalues of H are prescribed, each near its pole (z_k = +-|Re p_k|*g_k + i*Im p_k*(1 + 0.1 N(0,1)),
  // g_k log-uniform in [0.1, 10]; real pole: z = +-|p|*(1 + 0.1 N(0,1))), and a fraction `unstable_frac` of
  // them gets the positive sign, i.e. lies in the right half-plane (the zeros VF flips). The residues then
  // follow from sigma(z) = d prod(z - z_i)/prod(z - p_k): r_k = d prod_i (p_k - z_i) / prod_{j != k} (p_k - p_j).
  double unstable_frac = -1.0;
};

// ---------------------------------------------------------------------------
// dpr1_matrix: diagonal-plus-rank-one matrix in real block form,
// H = A - b c^T / d
//
// A is block diagonal. A complex pole pair p, conj(p) with p = -beta/100 + i*beta
// is the 2x2 block A_k = [[Re p, Im p], [-Im p, Re p]] with b_k = [2, 0] and
// c_k = [Re r, Im r]; a real pole p is the 1x1 block A = p with b = 1, c = r.
// n odd forces one real pole. By the matrix determinant lemma the eigenvalues
// of H are the zeros of sigma(z) = d + c^T (zI - A)^{-1} b, which is
//   d + sum_pairs [ r/(z - p) + conj(r)/(z - conj(p)) ] + sum_real r/(z - p)
// (dpr1_sigma). The rank-one update is applied entry by entry as b[i]*c[j]/d.
//
// key: random-stream key (0 = derived from `name`); the families below pass
// fixed keys so that their matrices stay identical across renames.
// ---------------------------------------------------------------------------
inline TestMatrix dpr1_matrix(int n, const Dpr1Spec& spec, std::uint64_t seed, const std::string& name,
                              std::uint64_t key = 0) {
  TestMatrix tm = detail::blank(name, n);
  tm.standard = true;
  tm.has_dpr1 = true;
  tm.dpr1.d = spec.d;
  if (n == 0) return tm;

  int nreal = n % 2 + 2 * static_cast<int>(spec.real_frac * (n / 2));
  if (nreal > n) nreal = n;
  const int npair = (n - nreal) / 2;
  const double wnorm = spec.band == Band::Log4Norm ? 2.0 * kPi * 1e10 : 1.0;

  tu::Rng rng(detail::mix_key(key != 0 ? key : detail::name_key(name), n, seed));
  std::vector<double> b(n, 0.0), c(n, 0.0);
  int row = 0;
  for (int k = 0; k < npair; ++k) {
    const double t = npair == 1 ? 0.0 : double(k) / (npair - 1);
    const double beta = dpr1_beta(spec.band, t);
    const cplx p(-beta / 100.0 / wnorm, beta / wnorm);        // Re p = -beta/100, Im p > 0
    double sc = tu::dm::hypot(p.real(), p.imag()) * spec.res_scale;  // N(0,1)*|p|*s
    if (spec.res_logspan > 0.0) sc *= tu::dm::pow10(rng.uniform(-0.5 * spec.res_logspan, 0.5 * spec.res_logspan));
    const double c1 = rng.normal() * sc, c2 = rng.normal() * sc;
    tm.at(row, row) = p.real();      tm.at(row, row + 1) = p.imag();
    tm.at(row + 1, row) = -p.imag(); tm.at(row + 1, row + 1) = p.real();
    b[row] = 2.0;  b[row + 1] = 0.0;
    c[row] = c1;   c[row + 1] = c2;
    tm.dpr1.p.push_back(p);
    tm.dpr1.r.push_back(cplx(c1, c2));
    tm.dpr1.is_real.push_back(0);
    row += 2;
  }
  for (int j = 0; j < nreal; ++j) {
    const double t = (j + 0.5) / nreal;                       // real poles fill the band midpoints
    const double pr = -dpr1_beta(spec.band, t) / wnorm;
    double rsc = std::fabs(pr) * spec.res_scale;
    if (spec.res_logspan > 0.0) rsc *= tu::dm::pow10(rng.uniform(-0.5 * spec.res_logspan, 0.5 * spec.res_logspan));
    const double cr = rng.normal() * rsc;
    tm.at(row, row) = pr;
    b[row] = 1.0;
    c[row] = cr;
    tm.dpr1.p.push_back(cplx(pr, 0.0));
    tm.dpr1.r.push_back(cplx(cr, 0.0));
    tm.dpr1.is_real.push_back(1);
    row += 1;
  }
  if (spec.unstable_frac >= 0.0) {  // prescribed zeros: overwrite the residues (and c) accordingly
    std::vector<cplx> pe, ze;       // explicit poles and zeros, conjugates listed (pairs first, as dpr1_explicit)
    std::vector<cplx> zrep;         // one zero per entry of tm.dpr1.p
    tu::Rng zr(detail::mix_key(key != 0 ? key : detail::name_key(name), n, seed ^ 0x5A17C0DEull));
    for (std::size_t k = 0; k < tm.dpr1.p.size(); ++k) {
      const cplx pk = tm.dpr1.p[k];
      const double sgn = zr.uniform(0.0, 1.0) < spec.unstable_frac ? 1.0 : -1.0;  // +: right half-plane
      if (tm.dpr1.is_real[k]) {
        zrep.push_back(cplx(sgn * std::fabs(pk.real()) * (1.0 + 0.1 * zr.normal()), 0.0));
      } else {
        const double g = tu::dm::pow10(zr.uniform(-1.0, 1.0));
        zrep.push_back(cplx(sgn * std::fabs(pk.real()) * g, pk.imag() * (1.0 + 0.1 * zr.normal())));
      }
    }
    for (std::size_t k = 0; k < tm.dpr1.p.size(); ++k) {
      pe.push_back(tm.dpr1.p[k]);
      ze.push_back(zrep[k]);
      if (!tm.dpr1.is_real[k]) { pe.push_back(std::conj(tm.dpr1.p[k])); ze.push_back(std::conj(zrep[k])); }
    }
    int e = 0;  // index of the explicit entry of pole k
    for (std::size_t k = 0; k < tm.dpr1.p.size(); ++k) {
      // zero i is paired with pole i in the product so that every factor stays O(1) (no overflow for n ~ 100)
      cplx r(spec.d, 0.0);
      for (std::size_t i = 0; i < pe.size(); ++i) {
        r = tu::dm::mul(r, pe[e] - ze[i]);
        if (static_cast<int>(i) != e) r = tu::dm::div(r, pe[e] - pe[i]);
      }
      if (tm.dpr1.is_real[k]) r = cplx(r.real(), 0.0);  // exactly real for a real pole
      tm.dpr1.r[k] = r;
      e += tm.dpr1.is_real[k] ? 1 : 2;
    }
    // rows of c: pair k occupies rows 2k, 2k+1; real poles follow
    int rowc = 0;
    for (std::size_t k = 0; k < tm.dpr1.p.size(); ++k) {
      if (tm.dpr1.is_real[k]) { c[rowc] = tm.dpr1.r[k].real(); rowc += 1; }
      else { c[rowc] = tm.dpr1.r[k].real(); c[rowc + 1] = tm.dpr1.r[k].imag(); rowc += 2; }
    }
    tm.dpr1.zeros = ze;
  }
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) tm.at(i, j) -= b[i] * c[j] / spec.d;  // rank-one update
  if (spec.matrix_scale != 1.0)
    for (double& v : tm.a) v *= spec.matrix_scale;
  return tm;
}

// ---------------------------------------------------------------------------
// dpr1_sigma: sigma(z) and sigma'(z) for a generated DPR1 matrix
//
// sigma(z) = d + sum_k [ r_k/(z-p_k) + conj(r_k)/(z-conj(p_k)) ] (the second
// term is absent for a real pole). Its zeros are the eigenvalues of H by the
// matrix determinant lemma. *mag receives |d| + sum |terms|, the scale against
// which a relative residual |sigma|/mag is meaningful.
// ---------------------------------------------------------------------------
inline cplx dpr1_sigma(const Dpr1Data& v, cplx s, cplx* dsigma = nullptr, double* mag = nullptr) {
  cplx f = v.d, df = 0.0;
  double m = std::fabs(v.d);
  for (std::size_t k = 0; k < v.p.size(); ++k) {
    const cplx u = 1.0 / (s - v.p[k]);
    const cplx t1 = v.r[k] * u;
    f += t1;
    df -= t1 * u;
    m += std::abs(t1);
    if (!v.is_real[k]) {                                   // the conjugate half of the pair
      const cplx w = 1.0 / (s - std::conj(v.p[k]));
      const cplx t2 = std::conj(v.r[k]) * w;
      f += t2;
      df -= t2 * w;
      m += std::abs(t2);
    }
  }
  if (dsigma) *dsigma = df;
  if (mag) *mag = m;
  return f;
}

// ---------------------------------------------------------------------------
// dpr1_explicit: the same data in explicit-conjugate complex form, as the
// Ehrlich-Aberth kernel (cuda/dpr1_eigvals_ea.cuh) takes it: n poles and n
// residues, each pair listed as (p, r) followed by (conj p, conj r), so that
// sigma(z) = d + sum_{k<n} r_k / (z - p_k) exactly. Returns the number of
// entries written (== n for a matrix made by dpr1_matrix).
// ---------------------------------------------------------------------------
inline int dpr1_explicit(const Dpr1Data& v, cplx* p, cplx* r) {
  int m = 0;
  for (std::size_t k = 0; k < v.p.size(); ++k) {
    p[m] = v.p[k];
    r[m] = v.r[k];
    ++m;
    if (!v.is_real[k]) {
      p[m] = std::conj(v.p[k]);
      r[m] = std::conj(v.r[k]);
      ++m;
    }
  }
  return m;
}

namespace detail {

inline Family dpr1_family(const std::string& name, const Dpr1Spec& spec, std::uint64_t key) {
  return Family{name, true, [name, spec, key](int n, std::uint64_t seed) {
                  return dpr1_matrix(n, spec, seed, name, key);
                }};
}

inline std::string fmt(const char* f, double x) {
  char buf[64];
  std::snprintf(buf, sizeof buf, f, x);
  return buf;
}

// Wrap a plain generator body (TestMatrix& filled in place) as a Family.
template <class F>
Family plain_family(const std::string& name, bool standard, F fill) {
  return Family{name, standard, [name, standard, fill](int n, std::uint64_t seed) {
                  TestMatrix t = random_dense(name, n, seed);  // random base, fill may overwrite
                  t.standard = standard;
                  fill(t, n, seed);
                  return t;
                }};
}

inline double eps_p() { return std::numeric_limits<double>::epsilon(); }

}  // namespace detail

// ---------------------------------------------------------------------------
// hard_b7_matrix: matrices on which DLAHQR does not converge (info > 0)
//
// Refs:    [LUG99] the DGEEV driver and its INFO codes
//
// kHardB7 is a 7x7 matrix of +-1 on the pattern (i+j)%3 == 0 (0-based).
// Permuted by residue class mod 3 it is block diagonal: a 3x3 block E with
// eigenvalues -1 and -1 +- i sqrt(3), and a 4x4 block [[0,C],[D,0]] with
// C*D = -2 I, so +-i sqrt(2) are double eigenvalues (diagonalizable). The QR
// iteration cannot separate that double pair when the entries are large:
// DLAHQR returns info = 7 on c*B for every power of two c = 2^k with k >= 120
// that was tried (2^100 and below converge), and so on DGEEV's scaled-up
// copy, whose entries are BIGNUM = 2^459 ~ 1.5e138 whenever the input is above
// that. Scaled DOWN (x1e-200, entries SMLNUM = 2^-459) it converges. It is
// the only matrix known to this project that
// makes the DGEEV driver return info > 0 without a NaN, and so the only way
// to reach its info > 0 undo-scaling path (dgeev.f:517-533). Natural info > 0
// never occurs on the standard set.
//
// A layout embeds B between other blocks so that DGEBAL isolates or separates
// them, and the failure shows up with ilo > 1, ihi < n and eigenvalues that
// converged before it:
//   TriB      [[T1, X], [0, B]]            ilo = n-6, ihi = n, info = n
//   BTri      [[B, Z], [0, T2]]            ilo = 1, ihi = 7 < n, info = 7, n-7 isolated
//   TriBTri   [[T1,X,Y],[0,B,Z],[0,0,T2]] ilo = k1+1, ihi = k1+7, info = ihi
//   BG        [[B, 0], [0, G]]             ilo = 1, ihi = n, info = 7: G (n-7
//                                          eigenvalues) converges FIRST, so
//                                          wr(8:n) are valid and wr(1:7) are not
//   GB        [[G, 0], [0, B]]             info = n: B is the first window
//   GBG       [[G1,0,0],[0,B,0],[0,0,G2]]  info = k1+7 with eigenvalues above it
// T are upper triangular and G dense; every other entry is uniform on (-1, 1),
// so |entry| <= 1 and the largest entry of the whole matrix is exactly the
// 1 * scale of B: the driver scales it by exactly the same factor as it scales B
// alone. n < 7 gives the leading n x n corner of B, n == 7 is B for every layout.
// ---------------------------------------------------------------------------
enum class HardLayout { TriB, BTri, TriBTri, BG, GB, GBG };

inline const double kHardB7[7][7] = {
    {-1, 0, 0, -1, 0, 0, -1}, {0, 0, -1, 0, 0, 1, 0},  {0, 1, 0, 0, 1, 0, 0}, {1, 0, 0, -1, 0, 0, -1},
    {0, 0, -1, 0, 0, -1, 0},  {0, -1, 0, 0, 1, 0, 0}, {1, 0, 0, 1, 0, 0, -1}};

inline const char* hard_layout_name(HardLayout l) {
  switch (l) {
    case HardLayout::TriB: return "TriB";
    case HardLayout::BTri: return "BTri";
    case HardLayout::TriBTri: return "TriBTri";
    case HardLayout::BG: return "BG";
    case HardLayout::GB: return "GB";
    case HardLayout::GBG: return "GBG";
  }
  return "?";
}

inline TestMatrix hard_b7_matrix(int n, HardLayout layout, double scale, std::uint64_t seed,
                                 const std::string& name) {
  TestMatrix t = detail::blank(name, n);
  if (n < 1) return t;
  if (n < 7) {                                    // too small for the pattern: its corner
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) t.at(i, j) = kHardB7[i][j] * scale;
    return t;
  }
  int k1 = 0;                                     // size of the block before B; n - 7 - k1 come after it
  switch (layout) {
    case HardLayout::TriB:
    case HardLayout::GB: k1 = n - 7; break;
    case HardLayout::BTri:
    case HardLayout::BG: k1 = 0; break;
    case HardLayout::TriBTri:
    case HardLayout::GBG: k1 = (n - 7) / 2; break;
  }
  tu::Rng rng(detail::mix(name, n, seed));
  for (int i = 0; i < 7; ++i)
    for (int j = 0; j < 7; ++j) t.at(k1 + i, k1 + j) = kHardB7[i][j];
  const bool tri = layout == HardLayout::TriB || layout == HardLayout::BTri || layout == HardLayout::TriBTri;
  if (tri) {                                      // everything above B's diagonal blocks: T1, X, Y, Z, T2
    for (int j = 0; j < n; ++j)
      for (int i = 0; i <= j; ++i) {
        const bool in_b = i >= k1 && i < k1 + 7 && j >= k1 && j < k1 + 7;
        if (!in_b) t.at(i, j) = rng.uniform(-1.0, 1.0);
      }
  } else {                                        // dense G blocks, nothing couples them to B
    auto fill = [&](int lo, int hi) {
      for (int j = lo; j < hi; ++j)
        for (int i = lo; i < hi; ++i) t.at(i, j) = rng.uniform(-1.0, 1.0);
    };
    fill(0, k1);
    fill(k1 + 7, n);
  }
  if (scale != 1.0)
    for (double& v : t.a) v *= scale;
  return t;
}

// ---------------------------------------------------------------------------
// random_anrm_matrix: N(0,1) matrix whose largest entry is exactly `anrm`
//
// Fortran: SRC/dgeev.f:348-358 (LAPACK 3.12)
// Refs:    [LUG99]
//
// DGEEV scales A when ANRM < SMLNUM = 2^-459 (~6.7e-139) or ANRM > BIGNUM =
// 2^459 (~1.5e138). A random matrix times a decimal factor only lands near
// those thresholds by luck; here ANRM is set exactly (to a multiple of
// SMLNUM or BIGNUM, 1 +- 1 ulp and 4x included) so that every comparison in
// the driver is decided by a known margin, and the scaling factor
// cscale/anrm is a generic (not power-of-two) number whenever the mutated and
// the real threshold disagree. Blocks hides triangular blocks T1 and T2 behind
// a random permutation as the isolated_blocks family does, so that DGEBAL
// isolates them and the scaled pipeline runs with ilo > 1 and ihi < n.
// ---------------------------------------------------------------------------
enum class IsoLayout { Dense, Blocks };

inline TestMatrix random_anrm_matrix(int n, std::uint64_t seed, double anrm, IsoLayout iso,
                                     const std::string& name) {
  TestMatrix t = detail::random_dense(name, n, seed);
  t.standard = true;
  if (n < 1) return t;
  if (iso == IsoLayout::Blocks) {
    const int k1 = n / 4, k2 = n / 4, m1 = n - k2;  // [0,k1) T1, [k1,m1) B, [m1,n) T2
    for (int j = 0; j < n; ++j)
      for (int i = j + 1; i < n; ++i) {
        const bool both_in_b = i >= k1 && i < m1 && j >= k1 && j < m1;
        if (!both_in_b) t.at(i, j) = 0.0;
      }
    tu::Rng rng(detail::mix("anrmperm", n, seed));
    std::vector<int> perm(n);
    for (int i = 0; i < n; ++i) perm[i] = i;
    detail::shuffle(perm, rng);
    detail::permute_symmetric(t, perm);
  }
  // Normalise: largest |entry| becomes exactly `anrm`, every other one is <= it.
  int bi = 0, bj = 0;
  double amax = 0.0;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      if (std::fabs(t.at(i, j)) > amax) { amax = std::fabs(t.at(i, j)); bi = i; bj = j; }
  const double m = anrm / amax;
  for (double& v : t.a) {
    v *= m;
    if (std::fabs(v) > anrm) v = std::copysign(anrm, v);  // a rounding of the product only
  }
  t.at(bi, bj) = std::copysign(anrm, t.at(bi, bj));
  return t;
}

// ---------------------------------------------------------------------------
// families: every size- and seed-parameterised generator, in a fixed order
//
// Refs:    [GVL13] §7.2
//
// `standard` families are finite and must converge (info == 0). The others are
// edge cases: the C++ must still match the Fortran pipeline bit for bit,
// including info, but convergence is not demanded.
// ---------------------------------------------------------------------------
inline const std::vector<Family>& families() {
  static const std::vector<Family> fams = [] {
    std::vector<Family> f;
    using detail::fmt;

    // (a) random normal, (b) a smooth deterministic matrix.
    f.push_back(Family{"random_normal", true,
                       [](int n, std::uint64_t seed) {
                         TestMatrix t = detail::random_dense("random_normal", n, seed);
                         t.standard = true;
                         return t;
                       }});
    f.push_back(Family{"legacy", true, [](int n, std::uint64_t) {
                         TestMatrix t = detail::blank("legacy", n);
                         t.standard = true;
                         for (int j = 0; j < n; ++j)
                           for (int i = 0; i < n; ++i)  // a(i,j) = (i+1)*0.1 + (j+1)*0.01 + sin((i+1)*(j+1)*0.1)
                             t.at(i, j) = (i + 1) * 0.1 + (j + 1) * 0.01 + tu::dm::sin((i + 1) * (j + 1) * 0.1);
                         return t;
                       }});

    // (c) DPR1 real block form. Each family keeps a fixed random-stream key
    // (an FNV-1a hash) so that its matrices are reproducible across versions.
    // Lin band first: beta linear over 2*pi*[1.6e5, 1.6e8] rad/s.
    {
      struct Lin { double d, s; std::uint64_t key; };
      const Lin lin[] = {{0.5, 1e-3, 0x7F212A5F4BB40F35ull}, {0.5, 1e-1, 0x5C9C48397D1B0D75ull},
                         {0.5, 1.0, 0x05B5785B3EB1C5D7ull},  {1.0, 1e-3, 0x26801695A561484Bull},
                         {1.0, 1e-1, 0x7FF776BAC9B85C8Bull}, {1.0, 1.0, 0xA9F6D06E53609E39ull},
                         {2.0, 1e-3, 0x26801795A56149FEull}, {2.0, 1e-1, 0x7FF777BAC9B85E3Eull},
                         {2.0, 1.0, 0xA9F6CD6E53609920ull}};
      for (const Lin& l : lin) {
        Dpr1Spec sp;
        sp.res_scale = l.s;
        sp.d = l.d;
        f.push_back(detail::dpr1_family("dpr1_lin_s" + fmt("%g", l.s) + "_d" + fmt("%g", l.d), sp, l.key));
      }
    }
    {
      Dpr1Spec sp;
      sp.res_scale = 1e-6;  // tiny residues: nearly block diagonal H
      f.push_back(detail::dpr1_family("dpr1_lin_s1e-6", sp, 0x0DA38C7A1E10CD61ull));
      sp.res_scale = 0.0;   // c = 0: H = A exactly, block diagonal
      f.push_back(detail::dpr1_family("dpr1_lin_s0", sp, 0x4184738799F3390Cull));
      sp = Dpr1Spec{};
      sp.real_frac = 0.5;   // half of the pairs become two real poles each
      f.push_back(detail::dpr1_family("dpr1_lin_s0.1_real0.5", sp, 0xF94BA738BDE1CE7Dull));
    }
    for (Band band : {Band::Log4, Band::Log4Norm}) {
      const std::string tag = band == Band::Log4 ? "dpr1_log4_s" : "dpr1_log4norm_s";
      const std::uint64_t keys[2][3] = {{0x351D28A6C1D93BA1ull, 0x41A06F0ED04A9F91ull, 0x8F28422551C82283ull},
                                        {0xD54212A3AF74FD73ull, 0x8A52DEE700EA5E93ull, 0x9997C6767E119BD1ull}};
      const double scales[3] = {1e-3, 1e-1, 1.0};
      for (int i = 0; i < 3; ++i) {
        Dpr1Spec sp;
        sp.band = band;
        sp.res_scale = scales[i];
        f.push_back(detail::dpr1_family(tag + fmt("%g", scales[i]), sp, keys[band == Band::Log4 ? 0 : 1][i]));
      }
    }
    {
      Dpr1Spec sp;
      sp.band = Band::Log4;
      sp.res_scale = 1e-6;
      f.push_back(detail::dpr1_family("dpr1_log4_s1e-6", sp, 0xB742E10E77EDFD6Full));
      sp = Dpr1Spec{};
      sp.band = Band::Wide7;  // 7 decades
      sp.res_scale = 1e-1;
      f.push_back(detail::dpr1_family("dpr1_wide7_s0.1", sp, 0xA64BE1FB95AF7388ull));
      sp.res_scale = 1e-6;
      f.push_back(detail::dpr1_family("dpr1_wide7_s1e-6", sp, 0x9762C690A102FFFDull));
    }

    // (d) edge cases and structure.
    f.push_back(detail::plain_family("zero", false, [](TestMatrix& t, int, std::uint64_t) {
      for (double& v : t.a) v = 0.0;
      t.known.assign(t.n, cplx(0.0, 0.0));
      t.known_tol = 100 * detail::eps_p() * (t.n > 1 ? t.n : 1);
    }));
    f.push_back(detail::plain_family("identity", false, [](TestMatrix& t, int n, std::uint64_t) {
      for (double& v : t.a) v = 0.0;
      for (int i = 0; i < n; ++i) t.at(i, i) = 1.0;
      t.known.assign(n, cplx(1.0, 0.0));
      t.known_tol = 100 * detail::eps_p() * (n > 1 ? n : 1);
    }));
    f.push_back(detail::plain_family("upper_triangular", false, [](TestMatrix& t, int n, std::uint64_t) {
      for (int j = 0; j < n; ++j) {
        for (int i = j + 1; i < n; ++i) t.at(i, j) = 0.0;
        t.known.push_back(cplx(t.at(j, j), 0.0));
      }
      t.known_tol = 100 * detail::eps_p() * (n > 1 ? n : 1);
    }));
    f.push_back(detail::plain_family("lower_triangular", false, [](TestMatrix& t, int n, std::uint64_t) {
      for (int j = 0; j < n; ++j) {
        for (int i = 0; i < j; ++i) t.at(i, j) = 0.0;
        t.known.push_back(cplx(t.at(j, j), 0.0));
      }
      t.known_tol = 100 * detail::eps_p() * (n > 1 ? n : 1);
    }));
    f.push_back(detail::plain_family("permuted_triangular", false, [](TestMatrix& t, int n, std::uint64_t seed) {
      for (int j = 0; j < n; ++j) {
        for (int i = j + 1; i < n; ++i) t.at(i, j) = 0.0;
        t.known.push_back(cplx(t.at(j, j), 0.0));
      }
      tu::Rng rng(detail::mix("perm", n, seed));
      std::vector<int> perm(n);
      for (int i = 0; i < n; ++i) perm[i] = i;
      detail::shuffle(perm, rng);
      detail::permute_symmetric(t, perm);
      t.known_tol = 100 * detail::eps_p() * (n > 1 ? n : 1);
    }));
    // Block upper triangular [[T1, X, Y], [0, B, Z], [0, 0, T2]] with T1, T2
    // triangular, then hidden by a random permutation: DGEBAL must isolate
    // the T1 and T2 eigenvalues, so ILO > 1 and IHI < N in every later stage.
    f.push_back(detail::plain_family("isolated_blocks", false, [](TestMatrix& t, int n, std::uint64_t seed) {
      const int k1 = n / 4, k2 = n / 4, m1 = n - k2;  // [0,k1) T1, [k1,m1) B, [m1,n) T2
      for (int j = 0; j < n; ++j)
        for (int i = j + 1; i < n; ++i) {
          const bool both_in_b = i >= k1 && i < m1 && j >= k1 && j < m1;
          if (!both_in_b) t.at(i, j) = 0.0;  // below the diagonal only B stays dense
        }
      tu::Rng rng(detail::mix("isoperm", n, seed));
      std::vector<int> perm(n);
      for (int i = 0; i < n; ++i) perm[i] = i;
      detail::shuffle(perm, rng);
      detail::permute_symmetric(t, perm);
    }));
    f.push_back(detail::plain_family("sparse_random", false, [](TestMatrix& t, int n, std::uint64_t seed) {
      tu::Rng rng(detail::mix("sparse", n, seed));
      for (double& v : t.a)
        if (rng.uniform(0.0, 1.0) > 0.15) v = 0.0;  // ~85% zeros: many isolated eigenvalues
    }));
    f.push_back(detail::plain_family("symmetric", false, [](TestMatrix& t, int n, std::uint64_t) {
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < j; ++i) t.at(j, i) = t.at(i, j) = 0.5 * (t.at(i, j) + t.at(j, i));
    }));
    f.push_back(detail::plain_family("skew_symmetric", false, [](TestMatrix& t, int n, std::uint64_t) {
      for (int j = 0; j < n; ++j) {
        t.at(j, j) = 0.0;
        for (int i = 0; i < j; ++i) {
          const double g = t.at(i, j) - t.at(j, i);
          t.at(i, j) = g;
          t.at(j, i) = -g;
        }
      }
    }));
    f.push_back(detail::plain_family("graded_mild", false, [](TestMatrix& t, int n, std::uint64_t seed) {
      tu::Rng rng(detail::mix("grade", n, seed));
      std::vector<double> d(n);
      for (double& v : d) v = tu::dm::pow10(rng.uniform(-4.0, 4.0));
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) t.at(i, j) = t.at(i, j) * d[i] / d[j];  // D G D^-1
    }));
    f.push_back(detail::plain_family("graded_wild", false, [](TestMatrix& t, int n, std::uint64_t seed) {
      tu::Rng rng(detail::mix("gradew", n, seed));
      std::vector<double> d(n);
      for (double& v : d) v = tu::dm::pow10(rng.uniform(-150.0, 150.0));
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) t.at(i, j) = t.at(i, j) * d[i] / d[j];  // entries up to ~1e300
    }));
    // Companion matrix of z^n - 1: a cyclic permutation, eigenvalues the n-th
    // roots of unity (normal, perfectly conditioned, known exactly).
    f.push_back(detail::plain_family("companion_unity", false, [](TestMatrix& t, int n, std::uint64_t) {
      for (double& v : t.a) v = 0.0;
      for (int i = 1; i < n; ++i) t.at(i, i - 1) = 1.0;
      if (n >= 1) t.at(0, n - 1) = 1.0;  // -c_0 with c_0 = -1
      for (int k = 0; k < n; ++k)
        t.known.push_back(cplx(tu::dm::cos(2.0 * kPi * k / n), tu::dm::sin(2.0 * kPi * k / n)));
      t.known_tol = 100 * detail::eps_p() * (n > 1 ? n : 1);
    }));
    // Companion matrix of prod (z - r_k): roots 1..n for n <= 12 (exact
    // integer coefficients, eigenvalues known for n <= 8), Chebyshev nodes
    // beyond that so the coefficients stay finite.
    f.push_back(detail::plain_family("companion_roots", false, [](TestMatrix& t, int n, std::uint64_t) {
      for (double& v : t.a) v = 0.0;
      if (n == 0) return;
      std::vector<double> roots(n);
      for (int k = 0; k < n; ++k) roots[k] = n <= 12 ? double(k + 1) : tu::dm::cos(kPi * (2 * k + 1) / (2.0 * n));
      std::vector<double> c(n + 1, 0.0);  // c[i] multiplies z^i
      c[0] = 1.0;
      int deg = 0;
      for (int k = 0; k < n; ++k) {       // multiply by (z - roots[k])
        for (int i = deg + 1; i >= 0; --i) c[i] = (i > 0 ? c[i - 1] : 0.0) - roots[k] * c[i];
        ++deg;
      }
      for (int i = 1; i < n; ++i) t.at(i, i - 1) = 1.0;
      for (int i = 0; i < n; ++i) t.at(i, n - 1) = -c[i];
      if (n <= 8) {
        for (int k = 0; k < n; ++k) t.known.push_back(cplx(roots[k], 0.0));
        t.known_tol = 1e-8;
      }
    }));
    // Defective Jordan block J_n(2): one eigenvalue of algebraic multiplicity
    // n. Backward stability only guarantees an error ~ eps^(1/n), so the
    // known-eigenvalue tolerance is that, with a safety factor.
    f.push_back(detail::plain_family("jordan", false, [](TestMatrix& t, int n, std::uint64_t) {
      for (double& v : t.a) v = 0.0;
      for (int i = 0; i < n; ++i) {
        t.at(i, i) = 2.0;
        if (i + 1 < n) t.at(i, i + 1) = 1.0;
      }
      t.known.assign(n, cplx(2.0, 0.0));
      t.known_tol = 20.0 * std::pow(detail::eps_p(), 1.0 / (n > 1 ? n : 1));
    }));
    // Whole matrix scaled so DGEEV's range check fires (SMLNUM ~ 6.7e-139,
    // BIGNUM ~ 1.5e138): exercises DLASCL on both sides and the undo at the end.
    for (double sc : {1e300, 1e-300, 1e150, 1e-150, 1e-310}) {
      const std::string nm = "random_x" + detail::fmt("%g", sc);
      f.push_back(detail::plain_family(nm, false, [sc](TestMatrix& t, int, std::uint64_t) {
        for (double& v : t.a) v *= sc;
      }));
    }
    for (double sc : {1e150, 1e-170}) {
      Dpr1Spec sp;
      sp.matrix_scale = sc;
      const std::string nm = "dpr1_lin_x" + detail::fmt("%g", sc);
      const std::uint64_t key = sc > 1.0 ? 0xD17FB95DC5068404ull : 0xFB90052B2205B2ACull;
      f.push_back(Family{nm, false, [nm, sp, key](int n, std::uint64_t seed) {
                           TestMatrix t = dpr1_matrix(n, sp, seed, nm, key);
                           t.standard = false;
                           return t;
                         }});
    }
    // The thresholds themselves. SMLNUM = 2^-459 ~ 6.7e-139 and BIGNUM = 2^459
    // ~ 1.5e138, so these decimal factors put the largest entry of an N(0,1)
    // matrix (about 1 to 4, growing with n) on either side of them depending on
    // n: the whole neighbourhood of each threshold is swept by the size loop.
    for (double sc : {1e138, 2e138, 3e138, 4e138, 7e137, 1e-139, 2e-139, 5e-139, 1e-138}) {
      const std::string nm = "random_x" + detail::fmt("%g", sc);
      f.push_back(detail::plain_family(nm, true, [sc](TestMatrix& t, int, std::uint64_t) {
        for (double& v : t.a) v *= sc;
      }));
    }
    // ANRM set exactly, as multiples of the thresholds (see random_anrm_matrix):
    // 1 +- 1 ulp decide ">" against "<="; 1.3 .. 1.9 sit between the threshold
    // and twice it, 2.7 and 3.9 between twice and four times it, 4 and 5 above
    // four times it; 0.51 .. 0.9 below the threshold (where the other side of a
    // threshold constant that is off by a factor of two would act).
    {
      const double smlnum = 0x1p-459, bignum = 0x1p459;
      const double up = 1.0 + 0x1p-52, dn = 1.0 - 0x1p-53;
      struct Mult { std::string tag; double m; };
      const std::vector<Mult> all = {{"1-ulp", dn}, {"1", 1.0}, {"1+ulp", up}, {"0.51", 0.51}, {"0.7", 0.7},
                                     {"0.9", 0.9},  {"1.3", 1.3}, {"1.5", 1.5},  {"1.9", 1.9},   {"2.7", 2.7},
                                     {"3.9", 3.9},  {"4", 4.0},   {"5", 5.0}};
      const std::vector<Mult> iso = {{"0.7", 0.7}, {"1+ulp", up}, {"1.5", 1.5}, {"3.9", 3.9}};
      for (int side = 0; side < 2; ++side) {                  // 0: SMLNUM, 1: BIGNUM
        const double thr = side == 0 ? smlnum : bignum;
        const char* thr_name = side == 0 ? "smlnum" : "bignum";
        for (int lay = 0; lay < 2; ++lay) {                   // 0: dense, 1: isolated blocks (ilo > 1, ihi < n)
          for (const Mult& mu : lay == 0 ? all : iso) {
            const std::string nm = std::string("anrm_") + thr_name + "_x" + mu.tag + (lay ? "_iso" : "");
            const double target = thr * mu.m;
            const IsoLayout il = lay ? IsoLayout::Blocks : IsoLayout::Dense;
            f.push_back(Family{nm, true,
                               [nm, target, il](int n, std::uint64_t seed) {
                                 return random_anrm_matrix(n, seed, target, il, nm);
                               },
                               64});
          }
        }
      }
    }
    // The 7x7 matrix on which DLAHQR fails when large, embedded in the layouts
    // of hard_b7_matrix. x1e200 and x1e139 are scaled DOWN by DGEEV to BIGNUM
    // and fail; x1e-200 is scaled UP to SMLNUM and converges. None is a
    // standard case: the failing ones must return info > 0 (bit for bit the
    // same as the Fortran pipeline), and that is the point.
    for (HardLayout lay : {HardLayout::TriB, HardLayout::BTri, HardLayout::TriBTri, HardLayout::BG,
                           HardLayout::GB, HardLayout::GBG}) {
      for (double sc : {1e200, 1e139, 1e-200}) {
        const std::string nm = std::string("hard7_") + hard_layout_name(lay) + "_x" + detail::fmt("%g", sc);
        f.push_back(Family{nm, false,
                           [nm, lay, sc](int n, std::uint64_t seed) {
                             return hard_b7_matrix(n, lay, sc, seed, nm);
                           },
                           75});
      }
    }
    // Non-finite input: the contract is info = -4 (deviation 4).
    f.push_back(detail::plain_family("nan_entry", false, [](TestMatrix& t, int n, std::uint64_t seed) {
      if (n >= 1) {
        t.at((n / 2 + static_cast<int>(seed)) % n, n / 3) = std::numeric_limits<double>::quiet_NaN();
        t.nonfinite = true;
      }
    }));
    f.push_back(detail::plain_family("inf_entry", false, [](TestMatrix& t, int n, std::uint64_t seed) {
      if (n >= 1) {
        t.at(n / 3, (n / 2 + static_cast<int>(seed)) % n) =
            (seed % 2 ? -1.0 : 1.0) * std::numeric_limits<double>::infinity();
        t.nonfinite = true;
      }
    }));
    return f;
  }();
  return fams;
}

// ---------------------------------------------------------------------------
// fixed_edge_cases: hand-written n = 0, 1, 2, 3 inputs
//
// Refs:    [GVL13] §7.4
//
// The 2x2 cases walk the DLANV2 branches (c = 0, b = 0, a = d with opposite
// or equal-sign b and c, nearly defective, 1e+-300). Entries are given
// row-major for readability.
// ---------------------------------------------------------------------------
inline std::vector<TestMatrix> fixed_edge_cases() {
  std::vector<TestMatrix> out;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  auto add = [&](const char* name, int n, std::initializer_list<double> row_major, bool nonfinite = false) {
    TestMatrix t = detail::blank(name, n);
    int idx = 0;
    for (double v : row_major) {
      t.at(idx / n, idx % n) = v;
      ++idx;
    }
    t.nonfinite = nonfinite;
    out.push_back(t);
  };
  add("n0", 0, {});
  add("n1_zero", 1, {0.0});
  add("n1_negzero", 1, {-0.0});
  add("n1_one", 1, {1.0});
  add("n1_neg", 1, {-3.5});
  add("n1_huge", 1, {1e300});
  add("n1_tiny", 1, {1e-300});
  add("n1_denorm", 1, {5e-324});
  add("n1_nan", 1, {nan}, true);
  add("n1_inf", 1, {inf}, true);
  add("n2_zero", 2, {0, 0, 0, 0});
  add("n2_identity", 2, {1, 0, 0, 1});
  add("n2_nilpotent", 2, {0, 1, 0, 0});
  add("n2_general", 2, {1, 2, 3, 4});
  add("n2_rotation", 2, {0, 1, -1, 0});
  add("n2_defective", 2, {1, 1, 0, 1});
  add("n2_c_zero", 2, {2, 5, 0, 3});
  add("n2_b_zero", 2, {2, 0, 5, 3});
  add("n2_equal_diag_samesign", 2, {1, 2, 2, 1});
  add("n2_equal_diag_oppsign", 2, {1, -4, 1, 1});
  add("n2_nearly_defective", 2, {1, 1, 1e-17, 1});
  add("n2_huge", 2, {1e300, 1e300, -1e300, 1e300});
  add("n2_tiny", 2, {1e-300, 1e-300, -1e-300, 1e-300});
  add("n2_nan", 2, {1, nan, 0, 1}, true);
  add("n2_inf", 2, {1, inf, 0, 1}, true);
  add("n3_cyclic", 3, {0, 0, 1, 1, 0, 0, 0, 1, 0});
  add("n3_nilpotent", 3, {0, 1, 0, 0, 0, 1, 0, 0, 0});
  add("n3_singular", 3, {1, 2, 3, 4, 5, 6, 7, 8, 9});
  add("n3_wide_diag", 3, {1e300, 0, 0, 0, 1, 0, 0, 0, 1e-300});
  return out;
}

// ---------------------------------------------------------------------------
// vf_families: DPR1 families that mimic vector-fitting (VF) relocation matrices more closely
//
// Kept apart from families() so that the existing end-to-end and GPU suites (and the
// matrix counts quoted in the documentation) do not change. Every family is a standard, finite DPR1
// matrix with has_dpr1 set. All draw their random stream from a key derived from the family
// name (FNV-1a), like any dpr1_family called with key 0.
//
//   dpr1_<band>_s1_ht<L>[_rf0.25]  heavy-tailed residues: scale s = 1 times 10^u, u uniform in
//                                  [-L/2, L/2] per pole (log-uniform over L decades); the "_rf0.25"
//                                  variants replace 25% of the pairs by two real poles each, which
//                                  mimics later VF iterations. Real VF residues span > 7 decades.
//   dpr1_<band>_s0.1_dsmall<d>     small d~: d = 1e-1 .. 1e-4 (the d~ of real relaxed-VF data spans
//                                  1e-6 .. 1e2). H = A - b c^T / d, so a small d inflates the effective
//                                  residues r/d.
//   dpr1_<band>_unstable<f>        prescribed unstable zeros: eigenvalues placed near the poles with a
//                                  fraction f of them in the right half-plane (VF flips those).
// ---------------------------------------------------------------------------
inline const std::vector<Family>& vf_families() {
  static const std::vector<Family> fams = [] {
    std::vector<Family> f;
    using detail::fmt;
    struct B { Band band; const char* tag; double span; };
    const B bands[] = {{Band::Lin, "lin", 4.0}, {Band::Log4, "log4", 6.0}, {Band::Wide7, "wide7", 8.0}};
    for (const B& b : bands)
      for (double rf : {0.0, 0.25}) {
        Dpr1Spec sp;
        sp.band = b.band;
        sp.res_scale = 1.0;
        sp.res_logspan = b.span;
        sp.real_frac = rf;
        f.push_back(detail::dpr1_family(std::string("dpr1_") + b.tag + "_s1_ht" + fmt("%g", b.span) + (rf > 0 ? "_rf0.25" : ""),
                                        sp, 0));
      }
    for (Band band : {Band::Lin, Band::Log4}) {
      for (double d : {1e-1, 1e-2, 1e-3, 1e-4}) {
        Dpr1Spec sp;
        sp.band = band;
        sp.res_scale = 0.1;
        sp.d = d;
        f.push_back(detail::dpr1_family(std::string("dpr1_") + (band == Band::Lin ? "lin" : "log4") + "_s0.1_dsmall" + fmt("%g", d),
                                        sp, 0));
      }
    }
    for (const B& b : bands)
      for (double fr : {0.5, 1.0}) {
        if (b.band != Band::Log4 && fr == 1.0) continue;
        Dpr1Spec sp;
        sp.band = b.band;
        sp.unstable_frac = fr;
        f.push_back(detail::dpr1_family(std::string("dpr1_") + b.tag + "_unstable" + fmt("%g", fr), sp, 0));
      }
    return f;
  }();
  return fams;
}

// ---------------------------------------------------------------------------
// padded: a copy of a test matrix with leading dimension lda >= max(n, 1)
//
// Refs:    [LAP12]
//
// The padding rows hold N(0,1) values, so a stray write to them (a routine
// that confuses n with lda) shows up in the whole-array stage comparisons.
// ---------------------------------------------------------------------------
inline std::vector<double> padded(const TestMatrix& tm, int lda, std::uint64_t seed) {
  const int n = tm.n;
  tu::Rng rng(seed ^ 0xA5A5A5A5ull);
  std::vector<double> a(static_cast<std::size_t>(lda) * (n > 1 ? n : 1));
  for (double& v : a) v = rng.normal();
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      a[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * lda] = tm.at(i, j);
  return a;
}

}  // namespace gen
