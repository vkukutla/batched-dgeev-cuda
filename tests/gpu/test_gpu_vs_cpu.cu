// The GPU kernel against the CPU core, same matrices.
//
// Two builds of the GPU side (see scripts/build.ps1):
//   bit  (-DGPU_TEST_EXPECT_BITS, kernel compiled with --fmad=false): wr, wi and info
//        must be BIT-IDENTICAL to the CPU core (any NaN matches any NaN).
//        Any mismatch is a bug in the kernel.
//   tol  (default nvcc, FMA contraction on): eigenvalues agree to a
//        condition-scaled tolerance (tests/common/compare.hpp
//        cond_scaled_error: |dlambda| / (u*ABNRM/RCONDE) <= 10*N); info must
//        agree except that a case at the edge of convergence is allowed to
//        differ between FMA and non-FMA arithmetic, which is only reported.
//
// Reference side. The case pool is built by the same generators the e2e tests
// use (gpu_cases.hpp). The condition bounds need reference dgeevx, which cannot
// link into an MSVC binary, so the MinGW tool dump_cpu_cases.exe writes a
// file with the inputs, the CPU core's wr/wi/info (the MinGW -ffp-contract=off
// build, bit-identical to Fortran) and the bounds. With --ref FILE the test
// uses the file's inputs and results, and ALSO re-runs the CPU core compiled
// by MSVC on every input and requires bit equality with the file: that is
// the link between the MSVC build and the Fortran-proven MinGW build. Without
// --ref the pool is generated in process and the MSVC core is the reference
// (bit mode only).
//
// Batches. Pool matrices are grouped by (n, lda); each group is tiled into
// batches of 1, 7, 14, 400 matrices (and 14400 for the big n with --big), with
// padded strides on some, wr/wi pre-filled with a sentinel that must survive
// outside the written range. Launches are chunked inside the adapter
// (gpu_adapter.hpp) so no kernel runs long enough to trip the display watchdog.
//
//   test_gpu_vs_cpu [--ref FILE] [--nmax N] [--batches 1,7,14,400] [--big]
//                   [--chunk M] [--quiet]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "gpu_adapter.hpp"
#include "gpu_cases.hpp"

namespace lc = lapack_cpp;

#ifdef GPU_TEST_EXPECT_BITS
constexpr bool kBitMode = true;
#else
constexpr bool kBitMode = false;
#endif
constexpr double kSentinel = -7777.0;

struct Ref {
  std::string name;
  int n = 0, lda = 1, info = 0;
  std::vector<double> a, wr, wi, bound;  // bound empty when not from a file
};

static long g_checks = 0, g_fail = 0, g_warn = 0, g_list_diff = 0;
static std::set<std::string> g_warned;  // each matrix name warns once, not once per batch size
#define FAILF(...)                                                   \
  do {                                                               \
    ++g_fail;                                                        \
    if (g_fail <= 40) { std::printf("FAIL " __VA_ARGS__); std::printf("\n"); } \
    else if (g_fail == 41) std::printf("... further failures not printed\n"); \
  } while (0)
#define WARNF(...)                                                   \
  do {                                                               \
    ++g_warn;                                                        \
    if (g_warn <= 40) { std::printf("WARN " __VA_ARGS__); std::printf("\n"); } \
  } while (0)

static bool load_file(const char* path, std::vector<Ref>& out) {
  std::FILE* f = std::fopen(path, "rb");
  if (!f) { std::printf("cannot open %s\n", path); return false; }
  char magic[8];
  std::int64_t count = 0;
  if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "GPUCASE1", 8) != 0 ||
      std::fread(&count, 8, 1, f) != 1) {
    std::printf("%s: bad header\n", path);
    std::fclose(f);
    return false;
  }
  out.resize(static_cast<size_t>(count));
  auto rd = [&](void* p, size_t sz) { return sz == 0 || std::fread(p, 1, sz, f) == sz; };
  for (Ref& r : out) {
    std::int32_t len = 0, n = 0, lda = 0, info = 0;
    bool ok = rd(&len, 4);
    r.name.resize(static_cast<size_t>(len));
    ok = ok && rd(&r.name[0], static_cast<size_t>(len)) && rd(&n, 4) && rd(&lda, 4) && rd(&info, 4);
    if (!ok) { std::printf("%s: truncated\n", path); std::fclose(f); return false; }
    r.n = n; r.lda = lda; r.info = info;
    const size_t nn = static_cast<size_t>(n > 0 ? n : 0);
    r.a.resize(static_cast<size_t>(lda) * (n > 1 ? n : 1));
    r.wr.resize(nn); r.wi.resize(nn); r.bound.resize(nn);
    ok = rd(r.a.data(), r.a.size() * 8) && rd(r.wr.data(), nn * 8) && rd(r.wi.data(), nn * 8) &&
         rd(r.bound.data(), nn * 8);
    if (!ok) { std::printf("%s: truncated\n", path); std::fclose(f); return false; }
  }
  std::fclose(f);
  return true;
}

static bool same_bits(double x, double y) {
  if (std::isnan(x) && std::isnan(y)) return true;
  return tu::bits_of(x) == tu::bits_of(y);
}

// Run the MSVC-compiled CPU core on a pool item. wr/wi start as the sentinel.
static void run_cpu_core(Ref& r) {
  const int n = r.n;
  std::vector<double> a = r.a, work(static_cast<size_t>(lc::dgeev_eigvals_workspace(n)));
  r.wr.assign(static_cast<size_t>(n > 0 ? n : 0), kSentinel);
  r.wi.assign(static_cast<size_t>(n > 0 ? n : 0), kSentinel);
  std::vector<double> wr(n > 0 ? n : 1, kSentinel), wi(n > 0 ? n : 1, kSentinel);
  r.info = lc::dgeev_eigvals(n, a.data(), r.lda, wr.data(), wi.data(), work.data());
  for (int i = 0; i < n; ++i) { r.wr[i] = wr[i]; r.wi[i] = wi[i]; }
}

// Greedy nearest matching of the test eigenvalues against the reference
// (only used when the positional comparison exceeds the tolerance, e.g. when
// FMA turns a conjugate pair into two reals or reorders a cluster).
static double matched_error(int n, const double* tr, const double* ti, const Ref& r) {
  struct C { double d; int i, j; };
  std::vector<C> c;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      const double d = std::hypot(tr[i] - r.wr[j], ti[i] - r.wi[j]);
      c.push_back({std::isnan(d) ? INFINITY : d, i, j});
    }
  std::sort(c.begin(), c.end(), [](const C& p, const C& q) { return p.d < q.d; });
  std::vector<char> ui(n, 0), uj(n, 0);
  double worst = 0.0;
  for (const C& x : c) {
    if (ui[x.i] || uj[x.j]) continue;
    ui[x.i] = uj[x.j] = 1;
    const double b = r.bound[x.j];
    if (!(b < INFINITY)) continue;  // unbounded eigenvalue (RCONDE == 0): not judged
    worst = std::max(worst, x.d / b);
  }
  return worst;
}

struct Stats {
  long matrices = 0, bit_equal = 0, info_nonzero = 0;
  double max_err = 0.0;
  std::string worst_name;
};

static void compare_matrix(const Ref& r, int idx_in_batch, int batch, int n, const double* gwr, const double* gwi,
                           int ginfo, Stats& st) {
  ++st.matrices;
  ++g_checks;
  if (ginfo != 0) ++st.info_nonzero;
  bool identical = ginfo == r.info;
  for (int i = 0; i < n && identical; ++i) identical = same_bits(gwr[i], r.wr[i]) && same_bits(gwi[i], r.wi[i]);
  if (identical) ++st.bit_equal;

  if (kBitMode) {
    if (ginfo != r.info) {
      FAILF("%s n=%d [%d/%d]: info gpu %d cpu %d", r.name.c_str(), n, idx_in_batch, batch, ginfo, r.info);
      return;
    }
    for (int i = 0; i < n; ++i) {
      if (!same_bits(gwr[i], r.wr[i]) || !same_bits(gwi[i], r.wi[i])) {
        FAILF("%s n=%d [%d/%d] info=%d: eigenvalue %d gpu (%.17g, %.17g) cpu (%.17g, %.17g)", r.name.c_str(), n,
              idx_in_batch, batch, r.info, i, gwr[i], gwi[i], r.wr[i], r.wi[i]);
        return;
      }
    }
    return;
  }

  // tolerance mode
  if (ginfo < 0 || r.info < 0) {
    if (ginfo != r.info) FAILF("%s n=%d: info gpu %d cpu %d", r.name.c_str(), n, ginfo, r.info);
    return;
  }
  if (r.info == 0 && ginfo > 0) {
    FAILF("%s n=%d [%d/%d]: gpu did not converge (info %d), cpu did", r.name.c_str(), n, idx_in_batch, batch, ginfo);
    return;
  }
  if (r.info > 0 && ginfo == 0 && g_warned.insert(r.name).second) WARNF("%s n=%d: gpu converged, cpu info %d", r.name.c_str(), n, r.info);
  if (r.info > 0 || ginfo > 0) {
    if (ginfo != r.info && r.info > 0 && ginfo > 0 && g_warned.insert(r.name).second) WARNF("%s n=%d: info gpu %d cpu %d", r.name.c_str(), n, ginfo, r.info);
    return;  // eigenvalues of a failed matrix are not defined
  }
  const double tol = 10.0 * (n > 1 ? n : 1);
  double err = 0.0;
  for (int i = 0; i < n; ++i) {
    const double b = r.bound[i];
    if (!(b < INFINITY)) continue;  // unbounded (RCONDE == 0): not judged
    const double d = std::hypot(gwr[i] - r.wr[i], gwi[i] - r.wi[i]);
    const double e = std::isnan(d) ? INFINITY : d / b;
    err = std::max(err, e);
  }
  if (!(err <= tol)) err = std::min(err, matched_error(n, gwr, gwi, r));
  if (!(err <= tol)) {
    FAILF("%s n=%d [%d/%d]: cond-scaled error %.3g > %.3g", r.name.c_str(), n, idx_in_batch, batch, err, tol);
  }
  if (err > st.max_err) { st.max_err = err; st.worst_name = r.name; }
}

static std::vector<int> parse_list(const char* s) {
  std::vector<int> v;
  while (*s) {
    v.push_back(std::atoi(s));
    while (*s && *s != ',') ++s;
    if (*s == ',') ++s;
  }
  return v;
}

int main(int argc, char** argv) {
  const char* ref_path = nullptr;
  int nmax = 80;
  bool big = false, quiet = false;
  std::vector<int> batches = {1, 7, 14, 400};
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--ref") && i + 1 < argc) ref_path = argv[++i];
    else if (!std::strcmp(argv[i], "--nmax") && i + 1 < argc) nmax = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--batches") && i + 1 < argc) batches = parse_list(argv[++i]);
    else if (!std::strcmp(argv[i], "--chunk") && i + 1 < argc) gputest::chunk_matrices() = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--big")) big = true;
    else if (!std::strcmp(argv[i], "--quiet")) quiet = true;
    else { std::printf("unknown argument %s\n", argv[i]); return 2; }
  }
  std::printf("test_gpu_vs_cpu: backend %s, mode %s\n", gputest::backend_name(),
              kBitMode ? "BIT-IDENTICAL (wr, wi, info)" : "condition-scaled tolerance (10*N)");
#ifndef GPU_TEST_FAKE
  {
    cudaDeviceProp p;
    GPU_TEST_CUDA(cudaGetDeviceProperties(&p, 0));
    std::printf("GPU: %s (sm_%d%d), chunk %d matrices per launch\n", p.name, p.major, p.minor, gputest::chunk_matrices());
    // Run-time self-test of the kernel build: 0 in bit mode (--fmad=false). In tolerance mode (--fmad=true) it is
    // only reported; it then shows the contraction (kBuildFmad, and kBuildDigest on the built-in matrices).
    const int bits = lc::cuda::check_bit_identical_build();
    std::printf("check_bit_identical_build: %d\n", bits);
    ++g_checks;
    if (bits < 0) FAILF("check_bit_identical_build: CUDA error %d", bits);
    else if (kBitMode && bits != 0) FAILF("kernel build is not bit-identical (self-test bits %d)", bits);
  }
#endif

  // ---- build the reference pool -------------------------------------------
  std::vector<Ref> pool;
  if (ref_path) {
    if (!load_file(ref_path, pool)) return 2;
    std::printf("loaded %zu matrices from %s\n", pool.size(), ref_path);
    // The link: the MSVC-compiled CPU core must reproduce the MinGW file bit for bit.
    long linked = 0, linkbad = 0;
    for (const Ref& r : pool) {
      if (r.n > nmax) continue;
      Ref c = r;
      run_cpu_core(c);
      ++g_checks;
      bool ok = c.info == r.info;
      for (int i = 0; i < r.n && ok; ++i) ok = same_bits(c.wr[i], r.wr[i]) && same_bits(c.wi[i], r.wi[i]);
      ++linked;
      if (!ok) { ++linkbad; FAILF("MSVC core != MinGW file: %s n=%d (info %d vs %d)", r.name.c_str(), r.n, c.info, r.info); }
    }
    std::printf("MSVC CPU core vs MinGW-dumped results: %ld matrices, %ld mismatches\n", linked, linkbad);
  } else {
    if (!kBitMode) {
      std::printf("tolerance mode needs --ref FILE (condition bounds come from the MinGW dumper)\n");
      return 2;
    }
    for (const gputest::PoolItem& it : gputest::build_pool(nmax)) {
      Ref r;
      r.name = it.name; r.n = it.n; r.lda = it.lda; r.a = it.a;
      run_cpu_core(r);
      pool.push_back(std::move(r));
    }
    std::printf("generated %zu matrices in process (MSVC CPU core is the reference)\n", pool.size());
  }

  // ---- group by (n, lda) and run batches ----------------------------------
  std::map<std::pair<int, int>, std::vector<int>> groups;
  for (size_t i = 0; i < pool.size(); ++i)
    if (pool[i].n <= nmax) groups[{pool[i].n, pool[i].lda}].push_back(static_cast<int>(i));

  std::map<int, Stats> by_n;
  long nbatches = 0;
  double gpu_seconds = 0.0;
  for (auto& kv : groups) {
    const int n = kv.first.first, lda = kv.first.second;
    const std::vector<int>& g = kv.second;
    std::vector<int> sizes = batches;
    if (big && (n == 80 || n == 40)) sizes.push_back(14400);
    for (int B : sizes) {
      const bool padded = (B == 7 || B == 400 || B == 14400);
      const std::ptrdiff_t nn = n > 1 ? n : 1;
      const std::ptrdiff_t stride_a = static_cast<std::ptrdiff_t>(lda) * nn + (padded ? 5 : 0);
      const std::ptrdiff_t stride_w = nn + (padded ? 3 : 0);
      std::vector<double> a(static_cast<size_t>(stride_a) * B, 0.0);
      std::vector<double> wr(static_cast<size_t>(stride_w) * B, kSentinel), wi(wr);
      std::vector<int> info(static_cast<size_t>(B), -12345);
      const size_t P = g.size();
      const size_t off = (static_cast<size_t>(B) * 7) % P;
      auto item = [&](int m) -> const Ref& { return pool[g[(off + static_cast<size_t>(m)) % P]]; };
      for (int m = 0; m < B; ++m) {
        const Ref& r = item(m);
        std::copy(r.a.begin(), r.a.begin() + static_cast<std::ptrdiff_t>(lda) * nn, a.begin() + m * stride_a);
      }
      const auto t0 = std::chrono::steady_clock::now();
      gputest::gpu_eigvals_batched(B, n, a.data(), lda, stride_a, wr.data(), wi.data(), stride_w, info.data());
      gpu_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      ++nbatches;

      Stats& st = by_n[n];
      std::vector<int> ref_fail, gpu_fail;
      for (int m = 0; m < B; ++m) {
        const Ref& r = item(m);
        compare_matrix(r, m, B, n, wr.data() + m * stride_w, wi.data() + m * stride_w, info[m], st);
        if (r.info > 0) ref_fail.push_back(m);
        if (info[m] > 0) gpu_fail.push_back(m);
        // outside the written range (padding between matrices) the sentinel must survive
        for (std::ptrdiff_t k = nn; k < stride_w; ++k) {
          ++g_checks;
          if (wr[m * stride_w + k] != kSentinel || wi[m * stride_w + k] != kSentinel)
            FAILF("%s n=%d: write outside wr/wi range (matrix %d, offset %lld)", r.name.c_str(), n, m, (long long)k);
        }
        if (n == 0) {
          ++g_checks;
          if (wr[m * stride_w] != kSentinel) FAILF("n=0 wrote wr");
        }
      }
      ++g_checks;
      if (ref_fail != gpu_fail) {
        auto lst = [](const std::vector<int>& v) {
          std::string s;
          for (size_t i = 0; i < v.size() && i < 12; ++i) s += (i ? "," : "") + std::to_string(v[i]);
          if (v.size() > 12) s += ",...(" + std::to_string(v.size()) + ")";
          return s;
        };
        if (kBitMode) FAILF("n=%d batch %d: failing-matrix lists differ: cpu {%s} gpu {%s}", n, B, lst(ref_fail).c_str(), lst(gpu_fail).c_str());
        else ++g_list_diff;  // explained by the per-matrix WARNs above
      }
    }
  }

  // ---- summary --------------------------------------------------------------
  long tot = 0, eq = 0, nz = 0;
  double worst = 0.0;
  std::string worst_name;
  for (auto& kv : by_n) {
    tot += kv.second.matrices; eq += kv.second.bit_equal; nz += kv.second.info_nonzero;
    if (kv.second.max_err > worst) { worst = kv.second.max_err; worst_name = kv.second.worst_name; }
    if (!quiet)
      std::printf("  n=%3d: %6ld matrices, %6ld bit-identical, %5ld with info!=0%s\n", kv.first, kv.second.matrices,
                  kv.second.bit_equal, kv.second.info_nonzero, "");
  }
  std::printf("%ld batches, %ld matrices compared (%ld bit-identical to the CPU core, %ld with info != 0), %ld launches\n",
              nbatches, tot, eq, nz, gputest::launches());
  if (!kBitMode) std::printf("max condition-scaled error %.3g (%s), bound 10*N\n", worst, worst_name.c_str());
  std::printf("GPU interface time %.2f s\n", gpu_seconds);
  if (!kBitMode)
    std::printf("%ld batches had a failing-matrix list different from the CPU core (info>0 near the convergence "
                "edge, FMA vs non-FMA); %zu distinct matrices warned\n", g_list_diff, g_warned.size());
  std::printf("test_gpu_vs_cpu[%s]: %ld checks, %ld failures, %ld warnings -> %s\n", kBitMode ? "bit" : "tol", g_checks,
              g_fail, g_warn, g_fail == 0 ? "PASS" : "FAIL");
  return g_fail == 0 ? 0 : 1;
}
