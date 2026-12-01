// Multi-GPU and hybrid CPU+GPU drivers against the CPU core, bit for bit.
//
//   (default)  everything below
//   --small    only small batches (for compute-sanitizer; no 14,400-matrix runs)
//   --real-devices  on a multi-GPU machine: device lists cycle over the visible GPUs instead of repeating device 0
//
// Virtual devices: the device list {0,0,...,0} is G threads/streams/buffer sets on the ONE physical GPU
// of this machine. That tests the splitting, scheduling, error handling and bit-identity; it cannot test
// multi-GPU speedup.
//
// Checks per run: wr, wi and info bit-identical to lapack_cpp::dgeev_eigvals (the CPU core, run per matrix
// with the same sentinel-initialised output), the return value == number of info != 0, nothing written
// outside [0, cnt) matrices / outside the n entries of a wr row, A unchanged (or the CPU's Hessenberg
// form with write_back_a). Build with --fmad=false (scripts/build.ps1 multigpu).
#if defined(_MSC_VER) && !defined(__clang__)
#define __attribute__(x)
#endif
#include <algorithm>
#include <chrono>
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
using Clock = std::chrono::steady_clock;
constexpr double kSent = -7777.0;
static long g_checks = 0, g_fail = 0, g_runs = 0, g_info_pos = 0, g_info_m4 = 0;
#define FAILF(...) do { ++g_fail; if (g_fail <= 40) { std::printf("FAIL " __VA_ARGS__); std::printf("\n"); } } while (0)

static bool same_bits(double x, double y) {
  if (std::isnan(x) && std::isnan(y)) return true;
  return tu::bits_of(x) == tu::bits_of(y);
}
static int g_real_devices = 0;  // --real-devices: device lists cycle over the visible GPUs; else all entries are device 0
static std::vector<int> make_devs(int G) {
  std::vector<int> d(G, 0);
  if (g_real_devices > 1)
    for (int i = 0; i < G; ++i) d[i] = i % g_real_devices;
  return d;
}
static double secs(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

struct Set {
  std::string name;
  int n = 0, lda = 1, B = 0;
  std::ptrdiff_t sa = 0, sw = 0;
  std::vector<double> a;
};
struct Ref {
  std::vector<double> wr, wi, h;
  std::vector<int> info;
};
struct Out {
  std::vector<double> a, wr, wi;
  std::vector<int> info;
};

static Set make_set(const std::string& name, int n, int lda_extra, std::vector<std::vector<double>>&& mats, int a_pad, int w_pad) {
  Set s;
  s.name = name;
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

// CPU core reference, parallel over matrices (each on a private copy).
static Ref cpu_ref(const Set& s, bool keep_h) {
  Ref r;
  r.wr.assign((size_t)s.sw * s.B, kSent);
  r.wi = r.wr;
  r.info.assign(s.B, -12345);
  if (keep_h) r.h = s.a;
  const int n = s.n;
  const int workers = std::max(1, (int)std::thread::hardware_concurrency());
  std::vector<std::vector<double>> work(workers), copy(workers);
  lc::parallel_for_dynamic(s.B, workers, 1, [&](int w, int m) {
    if (work[w].empty()) work[w].assign((size_t)lc::dgeev_eigvals_workspace(n) + 8, 0.0);
    double* a;
    if (keep_h) a = r.h.data() + m * s.sa;
    else {
      if (copy[w].empty()) copy[w].assign((size_t)s.lda * (n > 1 ? n : 1), 0.0);
      std::copy(s.a.begin() + m * s.sa, s.a.begin() + m * s.sa + copy[w].size(), copy[w].begin());
      a = copy[w].data();
    }
    r.info[m] = lc::dgeev_eigvals(n, a, s.lda, r.wr.data() + m * s.sw, r.wi.data() + m * s.sw, work[w].data());
  });
  return r;
}

static unsigned long long fold(const double* p, size_t cnt) {
  unsigned long long h = 1469598103934665603ull;
  for (size_t i = 0; i < cnt; ++i) {
    unsigned long long v;
    std::memcpy(&v, p + i, 8);
    h = (h ^ v) * 1099511628211ull;
    h ^= h >> 29;
  }
  return h;
}

static void reset_out(const Set& s, Out& o) {
  o.a = s.a;
  o.wr.assign((size_t)s.sw * s.B, kSent);
  o.wi = o.wr;
  o.info.assign(s.B, -12345);
}

// Compare matrices [0,cnt) of the output with the reference; matrices >= cnt must be untouched.
static void check(const char* tag, const Set& s, const Ref& ref, const Out& o, int cnt, int rc, bool wb, bool deep_a) {
  ++g_checks;
  const int n = s.n;
  int expect_fail = 0;
  for (int m = 0; m < cnt; ++m) expect_fail += (ref.info[m] != 0);
  if (rc != expect_fail) { FAILF("%s %s: return %d, expected %d", tag, s.name.c_str(), rc, expect_fail); return; }
  std::vector<int> idx(cnt + 1), idx_ref(cnt + 1);
  const int c1 = lcu::failed_indices(cnt, o.info.data(), idx.data());
  const int c2 = lcu::failed_indices(cnt, ref.info.data(), idx_ref.data());
  if (c1 != c2 || !std::equal(idx.begin(), idx.begin() + c1, idx_ref.begin())) { FAILF("%s %s: failed index lists differ", tag, s.name.c_str()); return; }
  for (int m = 0; m < s.B; ++m) {
    const double* gr = o.wr.data() + m * s.sw;
    const double* gi = o.wi.data() + m * s.sw;
    if (m >= cnt) {
      if (o.info[m] != -12345) { FAILF("%s %s: info[%d] written beyond the batch", tag, s.name.c_str(), m); return; }
      for (std::ptrdiff_t k = 0; k < s.sw; ++k)
        if (gr[k] != kSent || gi[k] != kSent) { FAILF("%s %s: wr/wi written beyond the batch (m=%d)", tag, s.name.c_str(), m); return; }
      continue;
    }
    if (o.info[m] != ref.info[m]) { FAILF("%s %s n=%d m=%d: info %d, CPU %d", tag, s.name.c_str(), n, m, o.info[m], ref.info[m]); return; }
    if (o.info[m] > 0) ++g_info_pos;
    if (o.info[m] == -4) ++g_info_m4;
    const double* rr = ref.wr.data() + m * s.sw;
    const double* ri = ref.wi.data() + m * s.sw;
    for (std::ptrdiff_t k = 0; k < s.sw; ++k)
      if (!same_bits(gr[k], rr[k]) || !same_bits(gi[k], ri[k])) {
        FAILF("%s %s n=%d m=%d info=%d: wr/wi[%d] (%.17g,%.17g) CPU (%.17g,%.17g)", tag, s.name.c_str(), n, m, ref.info[m], (int)k, gr[k], gi[k], rr[k], ri[k]);
        return;
      }
    if (deep_a) {
      const double* ga = o.a.data() + m * s.sa;
      const double* sa0 = s.a.data() + m * s.sa;
      const double* ha = wb && ref.info[m] >= 0 && !ref.h.empty() ? ref.h.data() + m * s.sa : sa0;
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < s.lda; ++i) {
          const size_t q = (size_t)j * s.lda + i;
          const bool inside = i < n;
          const double want = inside ? ha[q] : sa0[q];
          if (!same_bits(ga[q], want)) { FAILF("%s %s n=%d m=%d: A differs at (%d,%d) wb=%d", tag, s.name.c_str(), n, m, i, j, (int)wb); return; }
        }
    }
  }
}

// Run the multi-GPU call on matrices [0,cnt) of the set (the whole set's buffers, so the tail must stay untouched).
static int run_multi(const Set& s, Out& o, int cnt, const std::vector<int>& devs, const lcu::MultiGpuOptions& mo, double* sec = nullptr) {
  reset_out(s, o);
  const auto t0 = Clock::now();
  const int rc = lcu::dgeev_eigvals_batched_multigpu(cnt, s.n, o.a.data(), s.lda, s.sa, o.wr.data(), o.wi.data(), s.sw, o.info.data(),
                                                     devs.empty() ? nullptr : devs.data(), (int)devs.size(), mo);
  if (sec) *sec = secs(t0);
  ++g_runs;
  return rc;
}
static int run_hybrid(const Set& s, Out& o, int cnt, const std::vector<int>* devs, const lcu::HybridOptions& ho, double* sec = nullptr) {
  reset_out(s, o);
  const auto t0 = Clock::now();
  const int rc = lcu::dgeev_eigvals_batched_hybrid(cnt, s.n, o.a.data(), s.lda, s.sa, o.wr.data(), o.wi.data(), s.sw, o.info.data(),
                                                   devs ? (devs->empty() ? (const int*)&s.n : devs->data()) : nullptr, devs ? (int)devs->size() : 0, ho);
  if (sec) *sec = secs(t0);
  ++g_runs;
  return rc;
}

static const gen::Family* find_family(const char* name) {
  for (const gen::Family& f : gen::families())
    if (f.name == name) return &f;
  return nullptr;
}

// ---------------------------------------------------------------------------
// Test 1: N = 80, DPR1, big batches. G x batch sizes.
// ---------------------------------------------------------------------------
static void test_big() {
  std::printf("big: generating 14,400 80x80 DPR1 matrices ...\n");
  const gen::Family* f = find_family("dpr1_lin_s1_d1");
  if (!f) { FAILF("family dpr1_lin_s1_d1 missing"); return; }
  std::vector<std::vector<double>> mats(14400);
  {
    const int workers = std::max(1, (int)std::thread::hardware_concurrency());
    lc::parallel_for_dynamic(14400, workers, 1, [&](int, int m) { mats[m] = f->make(80, (std::uint64_t)m).a; });
  }
  Set s = make_set("dpr1_80", 80, 0, std::move(mats), 3, 2);
  Ref ref = cpu_ref(s, false);
  long nf = 0;
  for (int v : ref.info) nf += (v != 0);
  std::printf("big: CPU reference done (%ld of %d matrices with info != 0)\n", nf, s.B);
  const unsigned long long h0 = fold(s.a.data(), s.a.size());
  Out o;
  for (int G : {1, 2, 4, 8}) {
    std::vector<int> devs = make_devs(G);
    for (int cnt : {1, 7, 100, 7260, 14400}) {
      lcu::MultiGpuStats st;
      lcu::MultiGpuOptions mo;
      mo.stats = &st;
      double sec;
      const int rc = run_multi(s, o, cnt, devs, mo, &sec);
      if (rc < 0) { FAILF("multigpu G=%d cnt=%d returned %d (cuda %s)", G, cnt, rc, cudaGetErrorString(lcu::multigpu_last_cuda_error())); continue; }
      check("multi", s, ref, o, cnt, rc, false, false);
      if (fold(o.a.data(), s.a.size()) != h0) FAILF("multi G=%d cnt=%d: A changed", G, cnt);
      long long tot = 0;
      std::string per;
      for (int i = 0; i < G; ++i) { tot += st.device_matrices[i]; per += (i ? "," : "") + std::to_string(st.device_chunks[i]); }
      if (tot != cnt) FAILF("multi G=%d cnt=%d: devices did %lld matrices", G, cnt, tot);
      std::printf("  multi  G=%d cnt=%5d  %7.1f ms  %6.1f us/matrix  chunks/device %s\n", G, cnt, 1e3 * sec, 1e6 * sec / cnt, per.c_str());
    }
  }
  // Hybrid
  for (int cnt : {100, 7260, 14400}) {
    for (int G : {0, 1, 2}) {
      std::vector<int> devs = make_devs(G);
      lcu::MultiGpuStats st;
      lcu::HybridOptions ho;
      ho.multi.stats = &st;
      double sec;
      const int rc = run_hybrid(s, o, cnt, &devs, ho, &sec);
      if (rc < 0) { FAILF("hybrid G=%d cnt=%d returned %d", G, cnt, rc); continue; }
      check("hybrid", s, ref, o, cnt, rc, false, false);
      if (fold(o.a.data(), s.a.size()) != h0) FAILF("hybrid G=%d cnt=%d: A changed", G, cnt);
      long long tot = st.cpu_matrices;
      for (long long d : st.device_matrices) tot += d;
      if (tot != cnt) FAILF("hybrid G=%d cnt=%d: %lld matrices accounted", G, cnt, tot);
      std::printf("  hybrid G=%d cnt=%5d  %7.1f ms  %6.1f us/matrix  cpu %lld (%d threads) gpu %lld\n", G, cnt, 1e3 * sec, 1e6 * sec / cnt,
                  st.cpu_matrices, st.cpu_threads, tot - st.cpu_matrices);
    }
  }
}

// ---------------------------------------------------------------------------
// Mixed-N small batches over the generator families, hard7, non-finite.
// ---------------------------------------------------------------------------
static std::vector<std::vector<double>> family_batch(int n, int lda, int B, int seed0, bool hard_only, bool inject_nonfinite, std::vector<std::string>* names = nullptr) {
  std::vector<const gen::Family*> fams;
  for (const gen::Family& f : gen::families()) {
    if (n > f.max_n && !hard_only) continue;  // hard7 families are small-n generators but build at any n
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
    if (names) names->push_back(f.name);
    v.push_back(std::move(a));
  }
  return v;
}

static void test_mixed() {
  Out o;
  for (int n : {1, 2, 3, 5, 8, 17, 33, 48, 49, 64, 100, 130}) {
    for (int lda_extra : {0, 3}) {
      const int lda = (n > 1 ? n : 1) + lda_extra;
      Set s = make_set("mixed", n, lda_extra, family_batch(n, lda, 37, n + lda_extra, false, true), 5, 3);
      Ref ref = cpu_ref(s, true);
      for (int G : {1, 2, 3}) {
        for (int wb = 0; wb < 2; ++wb) {
          std::vector<int> devs = make_devs(G);
          lcu::MultiGpuOptions mo;
          mo.gpu.write_back_a = wb;
          for (int cnt : {1, 20, 37}) {
            const int rc = run_multi(s, o, cnt, devs, mo);
            if (rc < 0) { FAILF("mixed n=%d G=%d returned %d", n, G, rc); continue; }
            check("multi", s, ref, o, cnt, rc, wb, true);
            lcu::HybridOptions ho;
            ho.multi = mo;
            ho.cpu_threads = 2;
            const int rh = run_hybrid(s, o, cnt, &devs, ho);
            if (rh < 0) { FAILF("mixed hybrid n=%d returned %d", n, rh); continue; }
            check("hybrid", s, ref, o, cnt, rh, wb, true);
          }
        }
      }
    }
  }
  std::printf("mixed: done\n");
}

static void test_hard7() {
  Out o;
  for (int n : {7, 14, 40, 80}) {
    Set s = make_set("hard7", n, 0, family_batch(n, n, 60, n, true, false), 0, 0);
    Ref ref = cpu_ref(s, false);
    for (int G : {1, 4}) {
      std::vector<int> devs = make_devs(G);
      lcu::MultiGpuOptions mo;
      const int rc = run_multi(s, o, s.B, devs, mo);
      if (rc < 0) { FAILF("hard7 n=%d returned %d", n, rc); continue; }
      check("hard7", s, ref, o, s.B, rc, false, false);
      lcu::HybridOptions ho;
      ho.cpu_threads = 3;
      const int rh = run_hybrid(s, o, s.B, &devs, ho);
      check("hard7-hyb", s, ref, o, s.B, rh, false, false);
    }
  }
  std::printf("hard7: done (info>0 seen so far: %ld)\n", g_info_pos);
}

static void test_edges() {
  Out o;
  std::vector<int> d1 = make_devs(1), d4 = make_devs(4);
  // n = 0, n = -1 (-3), lda < n (-5), batch = 0, null info
  {
    Set s = make_set("n0", 0, 0, family_batch(1, 1, 5, 1, false, false), 0, 0);
    s.n = 0;
    s.lda = 1;
    for (const auto& dv : {d1, d4}) {
      reset_out(s, o);
      int rc = lcu::dgeev_eigvals_batched_multigpu(5, 0, o.a.data(), 1, s.sa, o.wr.data(), o.wi.data(), s.sw, o.info.data(), dv.data(), (int)dv.size());
      ++g_checks;
      if (rc != 0) FAILF("n=0 returned %d", rc);
      for (int m = 0; m < 5; ++m) if (o.info[m] != 0) FAILF("n=0 info[%d]=%d", m, o.info[m]);
      for (double v : o.wr) if (v != kSent) { FAILF("n=0 wrote wr"); break; }
      reset_out(s, o);
      rc = lcu::dgeev_eigvals_batched_multigpu(5, -1, o.a.data(), 1, s.sa, o.wr.data(), o.wi.data(), s.sw, o.info.data(), dv.data(), (int)dv.size());
      ++g_checks;
      if (rc != 5 || o.info[0] != -3 || o.info[4] != -3) FAILF("n=-1: rc %d info %d", rc, o.info[0]);
      reset_out(s, o);
      rc = lcu::dgeev_eigvals_batched_multigpu(5, 4, o.a.data(), 3, s.sa, o.wr.data(), o.wi.data(), s.sw, o.info.data(), dv.data(), (int)dv.size());
      ++g_checks;
      if (rc != 5 || o.info[0] != -5 || o.info[4] != -5) FAILF("lda<n: rc %d info %d", rc, o.info[0]);
      ++g_checks;
      rc = lcu::dgeev_eigvals_batched_multigpu(0, 4, o.a.data(), 4, s.sa, o.wr.data(), o.wi.data(), s.sw, o.info.data(), dv.data(), (int)dv.size());
      if (rc != 0) FAILF("batch=0 returned %d", rc);
      rc = lcu::dgeev_eigvals_batched_multigpu(5, 4, o.a.data(), 4, s.sa, o.wr.data(), o.wi.data(), s.sw, nullptr, dv.data(), (int)dv.size());
      if (rc != lcu::kErrBadArg) FAILF("null info returned %d", rc);
      reset_out(s, o);
      rc = lcu::dgeev_eigvals_batched_hybrid(5, -1, o.a.data(), 1, s.sa, o.wr.data(), o.wi.data(), s.sw, o.info.data(), dv.data(), (int)dv.size());
      ++g_checks;
      if (rc != 5 || o.info[0] != -3) FAILF("hybrid n=-1: rc %d", rc);
    }
  }
  // Errors: never hang, whole-call code, info filled.
  {
    Set s = make_set("err", 200, 0, family_batch(200, 200, 12, 7, false, false), 0, 0);
    reset_out(s, o);
    lcu::MultiGpuOptions mo;
    mo.gpu.storage = lcu::kStorageShared;  // 200x200 does not fit in shared memory
    int rc = lcu::dgeev_eigvals_batched_multigpu(12, 200, o.a.data(), 200, s.sa, o.wr.data(), o.wi.data(), s.sw, o.info.data(), d4.data(), 4, mo);
    ++g_checks;
    bool all = rc == lcu::kErrSharedMemory;
    for (int m = 0; m < 12; ++m) all = all && o.info[m] == lcu::kErrSharedMemory;
    if (!all) FAILF("shared overflow: rc %d info0 %d (expected %d everywhere)", rc, o.info[0], lcu::kErrSharedMemory);
    lcu::HybridOptions ho;
    ho.multi = mo;
    ho.cpu_threads = 2;
    rc = lcu::dgeev_eigvals_batched_hybrid(12, 200, o.a.data(), 200, s.sa, o.wr.data(), o.wi.data(), s.sw, o.info.data(), d4.data(), 4, ho);
    ++g_checks;
    if (rc != lcu::kErrSharedMemory || o.info[11] != lcu::kErrSharedMemory) FAILF("hybrid shared overflow: rc %d", rc);
    // bad device id
    std::vector<int> bad{0, 99};
    rc = lcu::dgeev_eigvals_batched_multigpu(12, 200, o.a.data(), 200, s.sa, o.wr.data(), o.wi.data(), s.sw, o.info.data(), bad.data(), 2);
    ++g_checks;
    if (rc != lcu::kErrBadArg || o.info[3] != lcu::kErrBadArg) FAILF("bad device: rc %d", rc);
    // bad threads_per_block
    lcu::MultiGpuOptions mo2;
    mo2.gpu.threads_per_block = 33;
    rc = lcu::dgeev_eigvals_batched_multigpu(12, 200, o.a.data(), 200, s.sa, o.wr.data(), o.wi.data(), s.sw, o.info.data(), d4.data(), 4, mo2);
    ++g_checks;
    if (rc != lcu::kErrBadArg) FAILF("bad threads: rc %d", rc);
    // no devices at all for the plain call
    rc = lcu::dgeev_eigvals_batched_multigpu(12, 200, o.a.data(), 200, s.sa, o.wr.data(), o.wi.data(), s.sw, o.info.data(), d4.data(), 0);
    ++g_checks;
    if (rc != lcu::kErrBadArg) FAILF("empty device list: rc %d", rc);
    // a good call right after the failures (nothing leaked / stuck)
    Set s2 = make_set("after", 20, 0, family_batch(20, 20, 30, 3, false, false), 0, 0);
    Ref ref2 = cpu_ref(s2, false);
    rc = run_multi(s2, o, 30, d4, lcu::MultiGpuOptions());
    check("after-error", s2, ref2, o, 30, rc, false, true);
#if defined(LAPACK_CPP_FPENV_X86)
    // Floating-point environment (include/lapack_cpp/fpenv.hpp), FTZ set on the calling thread: the hybrid call
    // with CPU workers refuses (kErrFpEnv, info filled), and runs with check_fp_env = false; the GPU-only call
    // does no host arithmetic and ignores it. These matrices have no subnormals, so the bits stay the CPU core's.
    const unsigned csr = _mm_getcsr();
    lcu::HybridOptions hf;
    hf.cpu_threads = 2;
    _mm_setcsr(csr | (1u << 15));
    rc = run_hybrid(s2, o, 30, &d1, hf);
    _mm_setcsr(csr);
    ++g_checks;
    if (rc != lcu::kErrFpEnv || o.info[0] != lcu::kErrFpEnv || o.info[29] != lcu::kErrFpEnv)
      FAILF("hybrid under FTZ: rc %d info0 %d (expected kErrFpEnv)", rc, o.info[0]);
    hf.check_fp_env = false;
    _mm_setcsr(csr | (1u << 15));
    rc = run_hybrid(s2, o, 30, &d1, hf);
    _mm_setcsr(csr);
    check("fpenv-hybrid-unchecked", s2, ref2, o, 30, rc, false, true);
    _mm_setcsr(csr | (1u << 15));
    rc = run_multi(s2, o, 30, d1, lcu::MultiGpuOptions());
    _mm_setcsr(csr);
    check("fpenv-gpu-only", s2, ref2, o, 30, rc, false, true);
#endif
  }
  // Default device list (all visible) and the single-GPU equivalence: same bits as the single-GPU call.
  {
    Set s = make_set("k1eq", 80, 0, family_batch(80, 80, 200, 5, false, true), 0, 0);
    Ref ref = cpu_ref(s, false);
    reset_out(s, o);
    int rc = lcu::dgeev_eigvals_batched_multigpu(s.B, 80, o.a.data(), 80, s.sa, o.wr.data(), o.wi.data(), s.sw, o.info.data());
    check("default-devices", s, ref, o, s.B, rc, false, true);
    Out k;
    reset_out(s, k);
    const int rk = lcu::dgeev_eigvals_batched(s.B, 80, k.a.data(), 80, s.sa, k.wr.data(), k.wi.data(), s.sw, k.info.data());
    ++g_checks;
    if (rk != rc || k.info != o.info) FAILF("single-GPU call differs in info");
    for (size_t i = 0; i < k.wr.size(); ++i)
      if (!same_bits(k.wr[i], o.wr[i]) || !same_bits(k.wi[i], o.wi[i])) { FAILF("single-GPU call differs at %zu", i); break; }
  }
  std::printf("edges: done\n");
}

// ---------------------------------------------------------------------------
// Stress: random chunk sizes, device counts, n, batch.
// ---------------------------------------------------------------------------
static void test_stress(int trials) {
  Out o;
  tu::Rng rng(20240611);
  for (int t = 0; t < trials; ++t) {
    const int n = 2 + (int)(rng.uniform(0.0, 1.0) * 99);
    const int B = 1 + (int)(rng.uniform(0.0, 1.0) * 300);
    const int G = 1 + (int)(rng.uniform(0.0, 1.0) * 8);
    const int lda_extra = (int)(rng.uniform(0.0, 1.0) * 4);
    Set s = make_set("stress", n, lda_extra, family_batch(n, n + lda_extra, B, t, false, true), 2, 1);
    Ref ref = cpu_ref(s, false);
    std::vector<int> devs = make_devs(G);
    lcu::MultiGpuOptions mo;
    mo.random_chunk_seed = 1 + (unsigned)(rng.uniform(0.0, 1.0) * 1e6);
    mo.chunk = 1 + (int)(rng.uniform(0.0, 1.0) * 40);
    mo.gpu.write_back_a = false;
    mo.keep_buffers = (t % 2 == 0);  // both pool and no-pool paths
    lcu::MultiGpuStats st;
    mo.stats = &st;
    const int rc = run_multi(s, o, B, devs, mo);
    if (rc < 0) { FAILF("stress t=%d n=%d B=%d G=%d returned %d", t, n, B, G, rc); continue; }
    check("stress", s, ref, o, B, rc, false, true);
    lcu::HybridOptions ho;
    ho.multi = mo;
    ho.cpu_threads = 1 + (int)(rng.uniform(0.0, 1.0) * 4);
    ho.cpu_grain = 1 + (int)(rng.uniform(0.0, 1.0) * 3);
    const int rh = run_hybrid(s, o, B, &devs, ho);
    check("stress-hyb", s, ref, o, B, rh, false, true);
    // deterministic chunking (no random) with a forced small chunk
    lcu::MultiGpuOptions m3;
    m3.chunk = 1 + (int)(rng.uniform(0.0, 1.0) * 9);
    const int r3 = run_multi(s, o, B, devs, m3);
    check("stress-fixed", s, ref, o, B, r3, false, true);
  }
  std::printf("stress: %d trials done\n", trials);
}

int main(int argc, char** argv) {
  bool small = false;
  for (int i = 1; i < argc; ++i)
    if (!std::strcmp(argv[i], "--small")) small = true;
    else if (!std::strcmp(argv[i], "--real-devices")) g_real_devices = -1;
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) { std::printf("no CUDA device\n"); return 2; }
  std::printf("multi-GPU test: %d visible CUDA device(s); virtual devices all map to device 0\n", ndev);
  test_edges();
  test_mixed();
  test_hard7();
  test_stress(small ? 6 : 30);
  if (!small) test_big();
  lcu::multigpu_release_buffers();  // frees the pooled buffers (a leak check sees none left)
  std::printf("%ld checks, %ld runs, %ld info>0 and %ld info=-4 matrices seen, %ld FAILURES\n", g_checks, g_runs, g_info_pos, g_info_m4, g_fail);
  std::printf(g_fail == 0 ? "PASS\n" : "FAIL\n");
  return g_fail == 0 ? 0 : 1;
}
