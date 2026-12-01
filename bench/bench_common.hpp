#pragma once
// Shared pieces of the CPU benchmark (bench_cpu.cpp): the batch and its
// generators, timing, eigenvalue comparison.
//
// This header declares NO LAPACK routine, so it can be included next to any
// LAPACK binding.
//
// Generators (matrix m is a pure function of (generator, n, seed, m), so a
// small batch is a prefix of a large one):
//   dpr1_log4_jitter  (default) DPR1 matrix in real block form, complex pairs
//                     -0.01*beta +- i*beta, beta log-spaced over
//                     2*pi*[1e6, 1e10] rad/s and jittered by +-10% per matrix,
//                     residues N(0,1)*|p|*0.1, d = 1; odd n adds a real pole.
//   dpr1_log4_fixed   the same spectrum without the jitter (every matrix shares
//                     the poles; only the residues change), even n only.
//   random            dense N(0,1).
//   <family>          any family of tests/common/generators.hpp, e.g.
//                     dpr1_lin_s1_d1 (the default of bench_gpu_eigvals); the
//                     seed is the matrix index.
//   file:PATH         the matrices of a bench_gpu_eigvals --dump file.
#include <algorithm>
#include <chrono>
#include <cfloat>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "generators.hpp"
#include "lapack_cpp/batched_cpu.hpp"
#include "test_util.hpp"

namespace bench {

namespace lc = lapack_cpp;

inline int hw_threads() {
  const unsigned hc = std::thread::hardware_concurrency();
  return hc > 0 ? static_cast<int>(hc) : 1;
}
inline int resolve_threads(int t) { return t > 0 ? t : hw_threads(); }

// ---- input generators --------------------------------------------------------
inline std::uint64_t splitmix64(std::uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

// dpr1_log4_jitter: see the header comment. Pair k is the 2x2 block
// [[Re p, Im p], [-Im p, Re p]] with b = [2, 0] and c = [N(0,1)|p| 0.1, N(0,1)|p| 0.1];
// H = A - b c^T / d with d = 1.
inline void generate_dpr1_log4_jitter(int n, std::uint64_t seed, int m, double* h) {
  const double two_pi = 6.283185307179586;
  const int npairs = n / 2;
  const bool real_pole = (n % 2) == 1;
  const int npoles = npairs + (real_pole ? 1 : 0);
  tu::Rng rng(splitmix64(seed ^ splitmix64(static_cast<std::uint64_t>(m) + 1)));

  std::vector<double> b(static_cast<std::size_t>(n), 0.0), ct(static_cast<std::size_t>(n), 0.0);
  std::fill(h, h + static_cast<std::size_t>(n) * n, 0.0);
  auto at = [&](int i, int j) -> double& { return h[i + static_cast<std::size_t>(j) * n]; };

  for (int k = 0; k < npoles; ++k) {
    const double t = npoles == 1 ? 0.0 : static_cast<double>(k) / (npoles - 1);
    const double beta = two_pi * tu::dm::pow10(6.0 + 4.0 * t) * (1.0 + 0.1 * rng.uniform(-1.0, 1.0));
    const int i = 2 * k;
    if (k < npairs) {
      const double alpha = -0.01 * beta;
      const double mag = tu::dm::hypot(alpha, beta);
      at(i, i) = alpha;      at(i, i + 1) = beta;
      at(i + 1, i) = -beta;  at(i + 1, i + 1) = alpha;
      b[i] = 2.0;
      ct[i] = rng.normal() * mag * 0.1;
      ct[i + 1] = rng.normal() * mag * 0.1;
    } else {
      at(i, i) = -beta;
      b[i] = 1.0;
      ct[i] = rng.normal() * beta * 0.1;
    }
  }
  const double dt = 1.0;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) at(i, j) -= b[i] * ct[j] / dt;
}

// Deterministic generator of dpr1_log4_fixed (splitmix64 + Box-Muller, one
// value per call).
struct FixedRng {
  std::uint64_t state;
  explicit FixedRng(std::uint64_t seed) : state(seed) {}
  std::uint64_t next() {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  double uniform01() { return (static_cast<double>(next() >> 11) + 1.0) * 0x1.0p-53; }  // (0, 1]
  double normal() {
    const double u1 = uniform01(), u2 = uniform01();
    return std::sqrt(-2.0 * tu::dm::log(u1)) * tu::dm::cos(2.0 * 3.14159265358979323846 * u2);
  }
};

// dpr1_log4_fixed: n/2 pairs p_k = -0.01 beta_k + i beta_k, beta_k log-spaced
// over 2*pi*[1e6, 1e10] rad/s (the same for every matrix), residues
// (g1 + i g2) |p_k| 0.1, d = 1, b = [2, 0, 2, 0, ...]. n must be even.
inline void generate_dpr1_log4_fixed(int n, std::uint64_t seed, int m, double* h) {
  const double kPi = 3.14159265358979323846;
  const int npairs = n / 2;
  std::vector<std::complex<double>> p(npairs);
  for (int k = 0; k < npairs; ++k) {
    const double t = npairs == 1 ? 0.0 : static_cast<double>(k) / (npairs - 1);
    const double beta = 2.0 * kPi * tu::dm::pow10(6.0 + 4.0 * t);
    p[k] = std::complex<double>(-0.01 * beta, beta);
  }
  FixedRng rng(seed ^ (0xD1B54A32D192ED03ull * (static_cast<std::uint64_t>(m) + 1)));
  std::vector<double> c(n);
  for (int k = 0; k < npairs; ++k) {
    const double scale = tu::dm::abs(p[k]) * 0.1;
    c[2 * k] = rng.normal() * scale;
    c[2 * k + 1] = rng.normal() * scale;
  }
  std::fill(h, h + static_cast<std::size_t>(n) * n, 0.0);
  auto at = [&](int i, int j) -> double& { return h[i + static_cast<std::size_t>(j) * n]; };
  for (int k = 0; k < npairs; ++k) {
    const int i = 2 * k;
    at(i, i) = p[k].real();      at(i, i + 1) = p[k].imag();
    at(i + 1, i) = -p[k].imag(); at(i + 1, i + 1) = p[k].real();
  }
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; i += 2) at(i, j) -= 2.0 * c[j];  // b_i = 2 on even rows, d = 1
}

// Dense N(0,1).
inline void generate_random(int n, std::uint64_t seed, int m, double* h) {
  tu::Rng rng(splitmix64(seed ^ splitmix64(static_cast<std::uint64_t>(m) + 1)));
  for (std::size_t i = 0; i < static_cast<std::size_t>(n) * n; ++i) h[i] = rng.normal();
}

// Default seed of a generator (each keeps the seed its matrices were defined with).
inline std::uint64_t default_seed(const std::string& gen) { return gen == "dpr1_log4_fixed" ? 20261006ull : 1ull; }

// Fills `out` (batch * n * n, lda = n) with generator `gen`. For file: input,
// n and batch are taken from the file (batch is capped at the requested value
// when that is > 0). Returns false (after printing why) for an unknown
// generator or a bad file.
inline bool generate_batch(const std::string& gen, int& n, int& batch, std::uint64_t seed, std::vector<double>& out) {
  if (gen.rfind("file:", 0) == 0) {
    const std::string path = gen.substr(5);
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { std::perror(path.c_str()); return false; }
    int hdr[2] = {0, 0};
    bool ok = std::fread(hdr, sizeof(int), 2, f) == 2 && hdr[0] > 0 && hdr[1] > 0;
    if (ok) {
      n = hdr[0];
      batch = batch > 0 ? std::min(batch, hdr[1]) : hdr[1];
      out.resize(static_cast<std::size_t>(n) * n * batch);
      ok = std::fread(out.data(), sizeof(double), out.size(), f) == out.size();
    }
    std::fclose(f);
    if (!ok) std::fprintf(stderr, "%s: not a bench_gpu_eigvals --dump file\n", path.c_str());
    return ok;
  }
  const std::size_t nn = static_cast<std::size_t>(n) * n;
  out.resize(nn * batch);
  const gen::Family* fam = nullptr;
  if (gen != "dpr1_log4_jitter" && gen != "dpr1_log4_fixed" && gen != "random") {
    for (const gen::Family& f : gen::families())
      if (f.name == gen) fam = &f;
    if (!fam) {
      std::fprintf(stderr, "unknown generator %s\n", gen.c_str());
      return false;
    }
  }
  if (gen == "dpr1_log4_fixed" && n % 2 != 0) {
    std::fprintf(stderr, "dpr1_log4_fixed needs an even n\n");
    return false;
  }
  const lc::BatchedCpuPlan plan = lc::batched_cpu_plan(batch, n, 0);
  lc::parallel_for_dynamic(batch, plan.workers, 16, [&](int, int m) {
    double* h = out.data() + static_cast<std::size_t>(m) * nn;
    if (fam) {
      const gen::TestMatrix tm = fam->make(n, static_cast<std::uint64_t>(m));
      std::copy(tm.a.begin(), tm.a.begin() + nn, h);
    } else if (gen == "dpr1_log4_jitter") {
      generate_dpr1_log4_jitter(n, seed, m, h);
    } else if (gen == "dpr1_log4_fixed") {
      generate_dpr1_log4_fixed(n, seed, m, h);
    } else {
      generate_random(n, seed, m, h);
    }
  });
  return true;
}

// ---- the batch and its results -------------------------------------------------
struct Result {
  std::vector<double> wr, wi;
  std::vector<int> info;
};

struct Batch {
  int n = 0, batch = 0;
  std::vector<double> pristine;  // as generated; copied into `work` before every run
  std::vector<double> work;      // destroyed by each run (DGEEV overwrites A)
  Result out;

  std::ptrdiff_t stride_a() const { return static_cast<std::ptrdiff_t>(n) * n; }
  std::ptrdiff_t stride_w() const { return n; }
  double* a() { return work.data(); }

  // Takes the generated matrices (batch * n * n).
  Batch(int n_, int batch_, std::vector<double>&& mats) : n(n_), batch(batch_), pristine(std::move(mats)) {
    work.resize(pristine.size());
    out.wr.resize(static_cast<std::size_t>(batch) * n);
    out.wi.resize(static_cast<std::size_t>(batch) * n);
    out.info.resize(static_cast<std::size_t>(batch));
  }

  // Untimed. Also poisons the outputs, so a run that silently does nothing
  // cannot pass for a run that worked.
  void restore() {
    const std::size_t nn = static_cast<std::size_t>(n) * n;
    const lc::BatchedCpuPlan plan = lc::batched_cpu_plan(batch, n, 0);
    lc::parallel_for_dynamic(batch, plan.workers, 16, [&](int, int m) {
      std::memcpy(work.data() + static_cast<std::size_t>(m) * nn,
                  pristine.data() + static_cast<std::size_t>(m) * nn, nn * sizeof(double));
    });
    std::fill(out.wr.begin(), out.wr.end(), std::nan(""));
    std::fill(out.wi.begin(), out.wi.end(), std::nan(""));
    std::fill(out.info.begin(), out.info.end(), -1);
  }
};

// ---- timing ------------------------------------------------------------------
struct Timing {
  double median_ms = 0, min_ms = 0, max_ms = 0;
  int failed = 0;  // from the last run (every run sees identical input)
};

// run() performs one whole batch on b.work/b.out and returns the failed count.
// `warmup` untimed runs, then the median of `reps` timed runs (wall clock per batch).
template <class RunFn>
inline Timing time_batch(Batch& b, int warmup, int reps, RunFn&& run) {
  std::vector<double> ms;
  Timing t;
  for (int r = 0; r < warmup + reps; ++r) {
    b.restore();
    const auto t0 = std::chrono::steady_clock::now();
    t.failed = run();
    const auto t1 = std::chrono::steady_clock::now();
    if (r >= warmup) ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  std::sort(ms.begin(), ms.end());
  t.min_ms = ms.front();
  t.max_ms = ms.back();
  t.median_ms = ms.size() % 2 ? ms[ms.size() / 2] : 0.5 * (ms[ms.size() / 2 - 1] + ms[ms.size() / 2]);
  return t;
}

// ---- eigenvalue comparison -------------------------------------------------------
struct Delta {
  bool have = false;      // false: nothing to compare against
  double max_abs = 0;     // max |lambda - lambda_ref| over matched pairs
  double max_rel = 0;     // max |lambda - lambda_ref| / |lambda_ref|
  int compared = 0;       // matrices with info == 0 on both sides
  int skipped = 0;        // matrices where either side reported info != 0
  int identical = 0;      // compared matrices whose eigenvalues match bit for bit
};

// Eigenvalue ORDER can differ between algorithms (DLAQR0 vs DLAHQR), so
// matrices that are not bit-identical are compared by a greedy nearest-
// neighbour matching. That is an upper bound on the optimal-matching error,
// never an underestimate, which is the safe direction for a bench diagnostic.
inline Delta compare_eigs(int n, int batch, const Result& x, const Result& ref) {
  Delta d;
  d.have = true;
  std::vector<char> used(static_cast<std::size_t>(n));
  for (int m = 0; m < batch; ++m) {
    if (x.info[m] != 0 || ref.info[m] != 0) { ++d.skipped; continue; }
    ++d.compared;
    const std::size_t o = static_cast<std::size_t>(m) * n;
    if (std::memcmp(&x.wr[o], &ref.wr[o], n * sizeof(double)) == 0 &&
        std::memcmp(&x.wi[o], &ref.wi[o], n * sizeof(double)) == 0) {
      ++d.identical;
      continue;
    }
    std::fill(used.begin(), used.end(), 0);
    for (int i = 0; i < n; ++i) {
      double best = HUGE_VAL;
      int bj = -1;
      for (int j = 0; j < n; ++j) {
        if (used[j]) continue;
        const double dist = std::hypot(x.wr[o + i] - ref.wr[o + j], x.wi[o + i] - ref.wi[o + j]);
        if (dist < best) { best = dist; bj = j; }
      }
      if (bj < 0) {  // NaN everywhere: report it as an infinite error
        d.max_abs = d.max_rel = HUGE_VAL;
        continue;
      }
      used[bj] = 1;
      const double mag = std::hypot(ref.wr[o + bj], ref.wi[o + bj]);
      d.max_abs = std::max(d.max_abs, best);
      d.max_rel = std::max(d.max_rel, best / std::max(mag, DBL_MIN));
    }
  }
  return d;
}

// Exactly equal info, wr and wi, bit for bit (poisoned NaNs included).
inline bool same_bits(const Result& x, const Result& y) {
  return x.info == y.info && x.wr.size() == y.wr.size() &&
         std::memcmp(x.wr.data(), y.wr.data(), x.wr.size() * sizeof(double)) == 0 &&
         std::memcmp(x.wi.data(), y.wi.data(), x.wi.size() * sizeof(double)) == 0;
}

}  // namespace bench
