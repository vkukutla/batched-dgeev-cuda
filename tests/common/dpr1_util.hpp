#pragma once
// Host helpers shared by tests/gpu/test_ea.cu and bench/bench_ea.cu: batches
// of DPR1 matrices (generators.hpp, dpr1_matrix) in both forms the kernels
// take, matching of two eigenvalue sets, and a per-eigenvalue condition number.
//
// Two forms of the same problem:
//   real block form   H = A - b c^T / d (n x n, column-major), the input of the
//                     dense DGEEV kernel;
//   explicit complex  p, r (n complex entries each, conjugate pairs listed
//                     explicitly) and D = d, the input of the Ehrlich-Aberth
//                     kernel: sigma(z) = D + sum_k r_k / (z - p_k).
// The 2x2 block [[a, w], [-w, a]] is diagonalised by the UNITARY matrix
// U = [[1, 1], [i, -i]] / sqrt(2): U^* A U = diag(a + iw, a - iw), U^* b =
// [sqrt 2, sqrt 2] and c^T U = [r, conj r] / sqrt 2 with r = c1 + i c2. So H is
// unitarily similar to diag(p) - b' c'^T / d with b'_k c'_k = r_k: same
// eigenvalues (the zeros of sigma) and the same eigenvalue condition numbers.
//
// Host-only, header-only.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "generators.hpp"

namespace dpr1u {

using cplx = std::complex<double>;

// One configuration of the synthetic DPR1 workload.
struct Config {
  gen::Band band = gen::Band::Lin;
  double s = 1.0;          // residue scale
  double real_frac = 0.0;  // fraction of the pairs replaced by two real poles each
  double d = 1.0;
};

inline const char* band_name(gen::Band b) {
  switch (b) {
    case gen::Band::Lin: return "lin";
    case gen::Band::Log4: return "log4";
    case gen::Band::Log4Norm: return "log4norm";
    default: return "wide7";
  }
}

// Family name of a configuration, e.g. "dpr1_log4_s0.001_rf0.25". When a family
// of generators.hpp has exactly this configuration (real_frac = 0, d = 1), its
// name is returned instead and `*registered` is set, so the matrices are the
// same as those of the tests and of bench_gpu_eigvals (e.g. dpr1_lin_s1_d1).
inline std::string config_name(const Config& c, const gen::Family** registered = nullptr) {
  char buf[96];
  if (registered) *registered = nullptr;
  // %g, with "e-06" written "e-6"
  auto num = [&buf](double x) {
    std::snprintf(buf, sizeof buf, "%g", x);
    std::string t = buf;
    const std::size_t e = t.find("e-0");
    if (e != std::string::npos) t.erase(e + 2, 1);
    return t;
  };
  const std::string sg = num(c.s);
  if (c.real_frac == 0.0 && c.d == 1.0) {
    std::string cand;
    if (c.band == gen::Band::Lin)
      cand = (c.s == 1e-6 || c.s == 0.0) ? "dpr1_lin_s" + sg : "dpr1_lin_s" + sg + "_d1";
    else
      cand = std::string("dpr1_") + band_name(c.band) + "_s" + sg;
    for (const gen::Family& f : gen::families())
      if (f.name == cand) {
        if (registered) *registered = &f;
        return cand;
      }
  }
  return std::string("dpr1_") + band_name(c.band) + "_s" + sg + "_rf" + num(c.real_frac) + "_d" + num(c.d);
}

// A batch in both forms. Matrix m uses seed m.
struct Batch {
  std::string name;
  int n = 0, batch = 0;
  std::vector<double> H;        // batch * n * n, column-major, lda = n
  std::vector<cplx> p, r;       // batch * n, explicit-conjugate form
  std::vector<cplx> bp, cp;     // batch * n: b'_k, c'_k of the unitary-equivalent complex form
  std::vector<double> D;        // batch
  std::vector<double> hnorm;    // ||H||_F per matrix
};

inline Batch make_batch(const Config& c, int n, int batch) {
  Batch b;
  const gen::Family* fam = nullptr;
  b.name = config_name(c, &fam);
  b.n = n;
  b.batch = batch;
  const std::size_t nn = static_cast<std::size_t>(n) * n;
  b.H.resize(nn * batch);
  b.p.resize(static_cast<std::size_t>(n) * batch);
  b.r.resize(b.p.size());
  b.bp.resize(b.p.size());
  b.cp.resize(b.p.size());
  b.D.resize(batch);
  b.hnorm.resize(batch);
  gen::Dpr1Spec sp;
  sp.band = c.band;
  sp.res_scale = c.s;
  sp.real_frac = c.real_frac;
  sp.d = c.d;
  const double rt2 = std::sqrt(2.0);
  auto one = [&](int m) {
    const gen::TestMatrix tm = fam ? fam->make(n, static_cast<std::uint64_t>(m))
                                   : gen::dpr1_matrix(n, sp, static_cast<std::uint64_t>(m), b.name);
    std::copy(tm.a.begin(), tm.a.begin() + nn, b.H.begin() + nn * m);
    double s2 = 0.0;
    for (std::size_t i = 0; i < nn; ++i) s2 += tm.a[i] * tm.a[i];
    b.hnorm[m] = std::sqrt(s2);
    cplx* pm = &b.p[static_cast<std::size_t>(m) * n];
    cplx* rm = &b.r[static_cast<std::size_t>(m) * n];
    const int cnt = gen::dpr1_explicit(tm.dpr1, pm, rm);
    if (cnt != n) {
      std::fprintf(stderr, "dpr1u::make_batch: %d explicit entries for n = %d\n", cnt, n);
      std::exit(2);
    }
    int k = 0;
    for (std::size_t j = 0; j < tm.dpr1.p.size(); ++j) {
      if (tm.dpr1.is_real[j]) {
        b.bp[static_cast<std::size_t>(m) * n + k] = 1.0;
        b.cp[static_cast<std::size_t>(m) * n + k] = tm.dpr1.r[j];
        ++k;
      } else {
        b.bp[static_cast<std::size_t>(m) * n + k] = rt2;
        b.cp[static_cast<std::size_t>(m) * n + k] = tm.dpr1.r[j] / rt2;
        b.bp[static_cast<std::size_t>(m) * n + k + 1] = rt2;
        b.cp[static_cast<std::size_t>(m) * n + k + 1] = std::conj(tm.dpr1.r[j]) / rt2;
        k += 2;
      }
    }
    b.D[m] = tm.dpr1.d;
  };
  // Every matrix is independent: fill them on all hardware threads.
  std::atomic<int> next{0};
  auto worker = [&]() {
    for (int m; (m = next.fetch_add(1)) < batch;) one(m);
  };
  const unsigned hc = std::thread::hardware_concurrency();
  const int nt = std::max(1, std::min(batch / 16, hc > 0 ? static_cast<int>(hc) : 1));
  std::vector<std::thread> pool;
  for (int t = 1; t < nt; ++t) pool.emplace_back(worker);
  worker();
  for (std::thread& t : pool) t.join();
  return b;
}

// sigma(z) = D + sum r_k / (z - p_k) and |D| + sum |r_k / (z - p_k)|.
inline cplx sigma(int n, const cplx* p, const cplx* r, double D, cplx z, double* mag = nullptr) {
  cplx f = D;
  double m = std::fabs(D);
  for (int k = 0; k < n; ++k) {
    const cplx t = r[k] / (z - p[k]);
    f += t;
    m += std::abs(t);
  }
  if (mag) *mag = m;
  return f;
}

// Eigenvalue condition number of lambda for diag(p) - b' c'^T / D:
// ||x|| ||y|| / |y^* x| with x = (lambda - p)^{-1} b', y^T = c'^T (lambda - p)^{-1}.
inline double eig_cond(int n, const cplx* p, const cplx* bp, const cplx* cp, cplx lambda) {
  double sx = 0.0, sy = 0.0;
  cplx yx = 0.0;
  for (int k = 0; k < n; ++k) {
    const cplx u = 1.0 / (lambda - p[k]);
    sx += std::norm(bp[k] * u);
    sy += std::norm(cp[k] * u);
    yx += cp[k] * bp[k] * u * u;
  }
  const double den = std::abs(yx);
  if (!(den > 0.0)) return HUGE_VAL;
  return std::sqrt(sx) * std::sqrt(sy) / den;
}

// Matching of two sets of n complex numbers: greedy over all pairs in order of
// increasing distance (each element used once). perm[i] = index in `b` matched
// to a[i]; dist[i] = |a[i] - b[perm[i]]| (inf for NaN).
inline void match_sets(int n, const cplx* a, const cplx* b, std::vector<int>& perm, std::vector<double>& dist) {
  struct P { double d; int i, j; };
  std::vector<P> c;
  c.reserve(static_cast<std::size_t>(n) * n);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      const double d = std::abs(a[i] - b[j]);
      c.push_back({std::isnan(d) ? HUGE_VAL : d, i, j});
    }
  std::sort(c.begin(), c.end(), [](const P& x, const P& y) {
    return x.d < y.d || (x.d == y.d && (x.i < y.i || (x.i == y.i && x.j < y.j)));
  });
  perm.assign(n, -1);
  dist.assign(n, HUGE_VAL);
  std::vector<char> ub(n, 0);
  int left = n;
  for (const P& x : c) {
    if (left == 0) break;
    if (perm[x.i] >= 0 || ub[x.j]) continue;
    perm[x.i] = x.j;
    dist[x.i] = x.d;
    ub[x.j] = 1;
    --left;
  }
}

// Median / percentile of a copy (q in [0, 1]); 0 for an empty vector.
template <class T>
inline T quantile(std::vector<T> v, double q) {
  if (v.empty()) return T(0);
  std::sort(v.begin(), v.end());
  std::size_t i = static_cast<std::size_t>(q * (v.size() - 1) + 0.5);
  if (i >= v.size()) i = v.size() - 1;
  return v[i];
}

}  // namespace dpr1u
