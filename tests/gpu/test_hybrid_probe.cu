// Hybrid CPU+GPU split modes (static CPU share, throughput probe) against the GPU-only multi-GPU call, bit for bit.
//
//   (default)  everything below
//   --small    fewer cases (for compute-sanitizer)
//
// Every split gives the same bits because each matrix runs the same arithmetic on either device. Checks: wr, wi,
// info, the return value and (write_back_a) A are bit-identical to the GPU-only call on the same input; the
// accounting (CPU matrices + GPU matrices == batch); the exact CPU count of a static share (llround(share x
// batch)); the probe's decision and rates are consistent with the options (min share, probe size); argument errors fill info; sentinel-initialised outputs keep their values for unconverged entries
// (hard7 families, info > 0) and non-finite input gives info -4. With --fmad=false (GPU_TEST_EXPECT_BITS) the
// hybrid output is also compared with the CPU core (lapack_cpp::dgeev_eigvals). The probe's CHOICE depends on
// timing and is not asserted beyond those consistency checks.
#if defined(_MSC_VER) && !defined(__clang__)
#define __attribute__(x)
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>
#include "dgeev_eigvals_batched.cuh"
#include "dgeev_eigvals_multigpu.cuh"
#include "generators.hpp"
#include "lapack_cpp/batched_cpu.hpp"

namespace lc = lapack_cpp;
namespace lcu = lapack_cpp::cuda;
constexpr double kSent = -7777.0;
static long g_checks = 0, g_fail = 0, g_runs = 0, g_info_pos = 0, g_info_m4 = 0;
static long g_dec[3] = {0, 0, 0};
#define FAILF(...) do { ++g_fail; if (g_fail <= 40) { std::printf("FAIL " __VA_ARGS__); std::printf("\n"); } } while (0)

static bool same_bits(double x, double y) {
  if (std::isnan(x) && std::isnan(y)) return true;
  return tu::bits_of(x) == tu::bits_of(y);
}
struct Set {
  int n = 0, lda = 1, B = 0;
  std::ptrdiff_t sa = 0, sw = 0;
  std::vector<double> a;
};
struct Out {
  std::vector<double> a, wr, wi;
  std::vector<int> info;
};
static Set make_set(int n, int lda_extra, const std::vector<std::vector<double>>& mats, int a_pad, int w_pad) {
  Set s;
  s.n = n;
  s.lda = (n > 1 ? n : 1) + lda_extra;
  s.B = (int)mats.size();
  const std::ptrdiff_t nn = n > 1 ? n : 1;
  s.sa = (std::ptrdiff_t)s.lda * nn + a_pad;
  s.sw = nn + w_pad;
  s.a.assign((size_t)s.sa * s.B, 0.25);
  for (int m = 0; m < s.B; ++m) std::copy(mats[m].begin(), mats[m].end(), s.a.begin() + m * s.sa);
  return s;
}
static void reset_out(const Set& s, Out& o) {
  o.a = s.a;
  o.wr.assign((size_t)s.sw * s.B, kSent);
  o.wi = o.wr;
  o.info.assign(s.B, -12345);
}
static std::vector<std::vector<double>> family_batch(int n, int lda, int B, int seed0, bool hard_only, bool inject_nonfinite) {
  std::vector<const gen::Family*> fams;
  for (const gen::Family& f : gen::families()) {
    if (n > f.max_n && !hard_only) continue;
    const bool hard = f.name.rfind("hard7_", 0) == 0;
    if (hard_only && !hard) continue;
    fams.push_back(&f);
  }
  std::vector<std::vector<double>> v;
  for (int m = 0; m < B; ++m) {
    const gen::Family& f = *fams[(size_t)(m + seed0) % fams.size()];
    const gen::TestMatrix tm = f.make(n, (std::uint64_t)(seed0 * 1000 + m));
    std::vector<double> a = gen::padded(tm, lda, (std::uint64_t)(seed0 * 1000 + m));
    if (inject_nonfinite && n >= 1) {
      if (m % 11 == 3) a[0] = std::nan("");
      if (m % 13 == 5) a[(size_t)(n - 1) * lda + (n - 1)] = INFINITY;
    }
    v.push_back(std::move(a));
  }
  return v;
}

static int run_gpu(const Set& s, Out& o, int cnt, const std::vector<int>& devs, bool wb) {
  reset_out(s, o);
  lcu::MultiGpuOptions mo;
  mo.gpu.write_back_a = wb;
  ++g_runs;
  return lcu::dgeev_eigvals_batched_multigpu(cnt, s.n, o.a.data(), s.lda, s.sa, o.wr.data(), o.wi.data(), s.sw, o.info.data(), devs.data(), (int)devs.size(), mo);
}
static int run_hyb(const Set& s, Out& o, int cnt, const std::vector<int>& devs, lcu::HybridOptions ho, lcu::MultiGpuStats* st) {
  reset_out(s, o);
  ho.multi.stats = st;
  ++g_runs;
  return lcu::dgeev_eigvals_batched_hybrid(cnt, s.n, o.a.data(), s.lda, s.sa, o.wr.data(), o.wi.data(), s.sw, o.info.data(), devs.data(), (int)devs.size(), ho);
}

static bool same_out(const char* tag, const Set& s, const Out& ref, int rc_ref, const Out& o, int rc, int cnt) {
  ++g_checks;
  auto fail = [&](const char* what, int m) {
    FAILF("%s n=%d cnt=%d: %s (m=%d)", tag, s.n, cnt, what, m);
    return false;
  };
  if (rc != rc_ref) return fail("return value differs from the GPU-only call", -1);
  for (int m = 0; m < s.B; ++m) {
    if (o.info[m] != ref.info[m]) return fail("info differs", m);
    if (m < cnt && o.info[m] > 0) ++g_info_pos;
    if (m < cnt && o.info[m] == -4) ++g_info_m4;
    for (std::ptrdiff_t k = 0; k < s.sw; ++k)
      if (!same_bits(o.wr[m * s.sw + k], ref.wr[m * s.sw + k]) || !same_bits(o.wi[m * s.sw + k], ref.wi[m * s.sw + k])) return fail("wr/wi differ", m);
  }
  for (size_t k = 0; k < o.a.size(); ++k)
    if (!same_bits(o.a[k], ref.a[k])) return fail("A differs", (int)(k / s.sa));
  return true;
}

#ifdef GPU_TEST_EXPECT_BITS
static void check_cpu_core(const Set& s, const Out& o, int cnt) {
  ++g_checks;
  const int n = s.n;
  std::vector<double> work((size_t)lc::dgeev_eigvals_workspace(n) + 8, 0.0), copy((size_t)s.lda * (n > 1 ? n : 1)), wr(s.sw), wi(s.sw);
  for (int m = 0; m < cnt; ++m) {
    std::copy(s.a.begin() + m * s.sa, s.a.begin() + m * s.sa + copy.size(), copy.begin());
    std::fill(wr.begin(), wr.end(), kSent);
    std::fill(wi.begin(), wi.end(), kSent);
    const int info = lc::dgeev_eigvals(n, copy.data(), s.lda, wr.data(), wi.data(), work.data());
    if (info != o.info[m]) { FAILF("n=%d m=%d: info %d, CPU %d", n, m, o.info[m], info); return; }
    for (int k = 0; k < n; ++k)
      if (!same_bits(o.wr[m * s.sw + k], wr[k]) || !same_bits(o.wi[m * s.sw + k], wi[k])) { FAILF("n=%d m=%d: eigenvalue %d differs from the CPU core", n, m, k); return; }
  }
}
#endif

static long long gpu_total(const lcu::MultiGpuStats& st) {
  long long t = 0;
  for (long long d : st.device_matrices) t += d;
  return t;
}

static void test_splits(bool small) {
  Out ref, o;
  const std::vector<int> orders = small ? std::vector<int>{5, 33} : std::vector<int>{1, 5, 33, 80};
  const std::vector<int> counts = small ? std::vector<int>{1, 3, 60} : std::vector<int>{1, 2, 3, 20, 200, 700};
  for (int n : orders) {
    const int B = 700;
    Set s = make_set(n, n % 2 ? 2 : 0, family_batch(n, (n > 1 ? n : 1) + (n % 2 ? 2 : 0), B, n, false, true), 3, 2);
    for (int G : {1, 2}) {
      const std::vector<int> devs(G, 0);
      for (int wb = 0; wb < 2; ++wb) {
        for (int cnt : counts) {
          const int rr = run_gpu(s, ref, cnt, devs, wb);
          if (rr < 0) { FAILF("gpu-only n=%d returned %d", n, rr); continue; }
          struct Case { int split; double share; int probe_n; double minsh; };
          std::vector<Case> cases = {{lcu::kSplitDynamic, 0, 0, 0.05}, {lcu::kSplitStatic, 0.0, 0, 0.05}, {lcu::kSplitStatic, 0.1, 0, 0.05},
                                     {lcu::kSplitStatic, 0.5, 0, 0.05}, {lcu::kSplitStatic, 1.0, 0, 0.05}, {lcu::kSplitProbe, 0, 0, 0.05},
                                     {lcu::kSplitProbe, 0, 0, 0.0}, {lcu::kSplitProbe, 0, 0, 1.0}, {lcu::kSplitProbe, 0, 7, 0.0},
                                     {lcu::kSplitProbe, 0, 7, 1.0}, {lcu::kSplitProbe, 0, 100000, 0.0}};
          if (small) cases.resize(7);
          for (const Case& c : cases) {
            lcu::HybridOptions ho;
            ho.multi.gpu.write_back_a = wb;
            ho.cpu_threads = 1 + (n + cnt) % 3;
            ho.split = c.split;
            ho.cpu_share = c.share;
            ho.probe_matrices = c.probe_n;
            ho.probe_min_share = c.minsh;
            lcu::MultiGpuStats st;
            const int rc = run_hyb(s, o, cnt, devs, ho, &st);
            if (rc < 0) { FAILF("hybrid split=%d share=%g n=%d cnt=%d returned %d", c.split, c.share, n, cnt, rc); continue; }
            same_out("hybrid-split", s, ref, rr, o, rc, cnt);
            ++g_checks;
            if (st.cpu_matrices + gpu_total(st) != cnt) FAILF("split=%d n=%d cnt=%d: %lld CPU + %lld GPU != %d", c.split, n, cnt, st.cpu_matrices, gpu_total(st), cnt);
            if (c.split == lcu::kSplitStatic) {
              ++g_checks;
              const long long want = std::llround(c.share * cnt);
              if (st.cpu_matrices != want) FAILF("static share %g cnt=%d: CPU did %lld, expected %lld", c.share, cnt, st.cpu_matrices, want);
              if (c.share == 0.0 && (st.split_decision != lcu::kDecisionGpuOnly || st.cpu_threads != ho.cpu_threads)) FAILF("static share 0: decision %d", st.split_decision);
              if (c.share == 1.0 && gpu_total(st) != 0) FAILF("static share 1: GPU did %lld", gpu_total(st));
            }
            if (c.split == lcu::kSplitProbe) {
              ++g_checks;
              ++g_dec[std::max(0, std::min(2, st.split_decision))];
              if (st.probe_matrices < 0 || st.probe_matrices > cnt / 2) FAILF("probe target %lld for cnt=%d", st.probe_matrices, cnt);
              if (c.probe_n > 0 && st.probe_matrices != std::min<long long>(c.probe_n, cnt / 2)) FAILF("probe target %lld, asked %d cnt=%d", st.probe_matrices, c.probe_n, cnt);
              if (st.split_decision != lcu::kDecisionDynamic && !(st.probe_cpu_rate >= 0 && st.probe_gpu_rate > 0)) FAILF("probe decided with rates cpu %g gpu %g", st.probe_cpu_rate, st.probe_gpu_rate);
              if (st.split_decision == lcu::kDecisionGpuOnly && st.cpu_share >= c.minsh) FAILF("probe retired the CPU at share %g >= min %g", st.cpu_share, c.minsh);
              if (st.split_decision == lcu::kDecisionSplit && st.cpu_share < c.minsh) FAILF("probe kept the CPU at share %g < min %g", st.cpu_share, c.minsh);
              if (c.minsh == 0.0 && st.split_decision == lcu::kDecisionGpuOnly) FAILF("min share 0 must never retire the CPU");
              if (c.minsh == 1.0 && st.split_decision == lcu::kDecisionSplit) FAILF("min share 1 must never keep the CPU");
            }
          }
#ifdef GPU_TEST_EXPECT_BITS
          if (!wb && G == 1) {
            lcu::HybridOptions ho;
            ho.split = lcu::kSplitProbe;
            ho.cpu_threads = 2;
            run_hyb(s, o, cnt, devs, ho, nullptr);
            check_cpu_core(s, o, cnt);
          }
#endif
        }
      }
    }
  }
  std::printf("splits: done (probe decisions: %ld dynamic, %ld GPU only, %ld split)\n", g_dec[0], g_dec[1], g_dec[2]);
}

static void test_hard7() {
  Out ref, o;
  for (int n : {7, 14, 40, 80}) {
    Set s = make_set(n, 0, family_batch(n, n, 90, n, true, false), 0, 0);
    const std::vector<int> devs{0};
    const int rr = run_gpu(s, ref, s.B, devs, false);
    for (int split : {lcu::kSplitStatic, lcu::kSplitProbe}) {
      lcu::HybridOptions ho;
      ho.split = split;
      ho.cpu_share = 0.3;
      ho.probe_min_share = 0.0;
      ho.cpu_threads = 3;
      const int rc = run_hyb(s, o, s.B, devs, ho, nullptr);
      if (rc < 0) { FAILF("hard7 n=%d split=%d returned %d", n, split, rc); continue; }
      same_out("hard7", s, ref, rr, o, rc, s.B);
    }
  }
  std::printf("hard7: done (info>0 seen so far: %ld)\n", g_info_pos);
}

static void test_edges() {
  Out o;
  Set s = make_set(20, 0, family_batch(20, 20, 30, 3, false, false), 0, 0);
  const std::vector<int> devs{0};
  struct Bad { int split; double share; int probe_n; double minsh; };
  for (const Bad& b : {Bad{7, 0, 0, 0.05}, Bad{-1, 0, 0, 0.05}, Bad{lcu::kSplitStatic, -0.1, 0, 0.05}, Bad{lcu::kSplitStatic, 1.5, 0, 0.05},
                       Bad{lcu::kSplitProbe, 0, -3, 0.05}, Bad{lcu::kSplitProbe, 0, 0, -0.1}, Bad{lcu::kSplitProbe, 0, 0, 1.5}}) {
    lcu::HybridOptions ho;
    ho.split = b.split;
    ho.cpu_share = b.share;
    ho.probe_matrices = b.probe_n;
    ho.probe_min_share = b.minsh;
    const int rc = run_hyb(s, o, 30, devs, ho, nullptr);
    ++g_checks;
    if (rc != lcu::kErrBadArg || o.info[0] != lcu::kErrBadArg || o.info[29] != lcu::kErrBadArg) FAILF("bad option split=%d share=%g: rc %d", b.split, b.share, rc);
  }
  // Split modes are ignored without GPUs (CPU only) and with cpu_threads < 0 (GPU only).
  {
    Out ref;
    const int rr = run_gpu(s, ref, 30, devs, false);
    lcu::HybridOptions ho;
    ho.split = lcu::kSplitProbe;
    ho.cpu_threads = 2;
    lcu::MultiGpuStats st;
    reset_out(s, o);
    ho.multi.stats = &st;
    int rc = lcu::dgeev_eigvals_batched_hybrid(30, 20, o.a.data(), 20, s.sa, o.wr.data(), o.wi.data(), s.sw, o.info.data(), devs.data(), 0, ho);  // no GPU
    ++g_checks;
    if (rc != rr || st.cpu_matrices != 30) FAILF("CPU-only with probe: rc %d cpu %lld", rc, st.cpu_matrices);
    same_out("cpu-only", s, ref, rr, o, rc, 30);
    ho.cpu_threads = -1;
    rc = run_hyb(s, o, 30, devs, ho, &st);
    ++g_checks;
    if (rc != rr || st.cpu_matrices != 0) FAILF("GPU-only with probe: rc %d cpu %lld", rc, st.cpu_matrices);
    same_out("gpu-only", s, ref, rr, o, rc, 30);
  }
  std::printf("edges: done\n");
}

int main(int argc, char** argv) {
  bool small = false;
  for (int i = 1; i < argc; ++i)
    if (!std::strcmp(argv[i], "--small")) small = true;
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) { std::printf("no CUDA device\n"); return 2; }
  std::printf("hybrid split/probe test: %d visible CUDA device(s); the device list {0,0} is two virtual devices on GPU 0\n", ndev);
  test_edges();
  test_splits(small);
  test_hard7();
  lcu::multigpu_release_buffers();
  std::printf("%ld checks, %ld runs, %ld info>0 and %ld info=-4 matrices seen, %ld FAILURES\n", g_checks, g_runs, g_info_pos, g_info_m4, g_fail);
  std::printf(g_fail == 0 ? "PASS\n" : "FAIL\n");
  return g_fail == 0 ? 0 : 1;
}
