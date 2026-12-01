// Double-buffered multi-stream host interface (dgeev_eigvals_batched_pipelined) against the single-stream host call.
//
//   (default)  everything below
//   --small    smaller sweeps and no 14,400-matrix run (for compute-sanitizer)
//
// Checks per run: wr, wi, info, the return value and (write_back_a) A are BIT-IDENTICAL to dgeev_eigvals_batched
// (the single-stream call) run on the same input with the same sentinel-initialised outputs; with --fmad=false
// (GPU_TEST_EXPECT_BITS) also to lapack_cpp::dgeev_eigvals on the host; nothing is written beyond the batch
// prefix; A is unchanged unless write_back_a. Sweeps: matrix order, lda padding, depth 1..4, explicit and
// automatic chunk sizes (including chunk 1 and chunk > batch), pooled and unpooled buffers, forced shared and
// global storage, matrices with info > 0 (hard7), non-finite input (info -4), argument errors, and 4 host
// threads calling concurrently.
#if defined(_MSC_VER) && !defined(__clang__)
#define __attribute__(x)
#endif
#include <algorithm>
#include <atomic>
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
#include "dgeev_eigvals_pipeline.cuh"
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

struct Set {
  std::string name;
  int n = 0, lda = 1, B = 0;
  std::ptrdiff_t sa = 0, sw = 0;
  std::vector<double> a;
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

// Single-stream reference on the first cnt matrices.
static int run_single(const Set& s, Out& o, int cnt, const lcu::Options& opt) {
  reset_out(s, o);
  return lcu::dgeev_eigvals_batched(cnt, s.n, o.a.data(), s.lda, s.sa, o.wr.data(), o.wi.data(), s.sw, o.info.data(), opt);
}
static int run_pipe(const Set& s, Out& o, int cnt, const lcu::PipelineOptions& po) {
  reset_out(s, o);
  ++g_runs;
  return lcu::dgeev_eigvals_batched_pipelined(cnt, s.n, o.a.data(), s.lda, s.sa, o.wr.data(), o.wi.data(), s.sw, o.info.data(), po);
}

// Bit-for-bit equality of two outputs, plus "nothing beyond cnt touched".
static bool same_out(const char* tag, const Set& s, const Out& ref, int rc_ref, const Out& o, int rc, int cnt, bool compare_a, std::atomic<long>* mt = nullptr) {
  ++g_checks;
  auto fail = [&](const char* what, int m) {
    if (mt) { ++*mt; return false; }
    FAILF("%s %s n=%d lda=%d cnt=%d: %s (m=%d)", tag, s.name.c_str(), s.n, s.lda, cnt, what, m);
    return false;
  };
  if (rc != rc_ref) return fail("return value differs from the single-stream call", -1);
  if (o.info != ref.info) {
    for (int m = 0; m < s.B; ++m)
      if (o.info[m] != ref.info[m]) return fail("info differs", m);
  }
  for (int m = 0; m < s.B; ++m) {
    if (m < cnt && o.info[m] > 0) { if (!mt) ++g_info_pos; }
    if (m < cnt && o.info[m] == -4) { if (!mt) ++g_info_m4; }
    const double* gr = o.wr.data() + m * s.sw;
    const double* gi = o.wi.data() + m * s.sw;
    const double* rr = ref.wr.data() + m * s.sw;
    const double* ri = ref.wi.data() + m * s.sw;
    for (std::ptrdiff_t k = 0; k < s.sw; ++k)
      if (!same_bits(gr[k], rr[k]) || !same_bits(gi[k], ri[k])) return fail("wr/wi differ", m);
    if (m >= cnt && o.info[m] != -12345) return fail("info written beyond the batch", m);
  }
  if (compare_a)
    for (size_t k = 0; k < o.a.size(); ++k)
      if (!same_bits(o.a[k], ref.a[k])) return fail("A differs", (int)(k / s.sa));
  return true;
}

#ifdef GPU_TEST_EXPECT_BITS
// The CPU core, matrix by matrix, must agree with the pipelined output bit for bit (the chain GPU = CPU = LAPACK).
static void check_cpu_core(const char* tag, const Set& s, const Out& o, int cnt) {
  ++g_checks;
  const int n = s.n;
  std::vector<double> work((size_t)lc::dgeev_eigvals_workspace(n) + 8, 0.0), copy((size_t)s.lda * (n > 1 ? n : 1));
  std::vector<double> wr(s.sw), wi(s.sw);
  for (int m = 0; m < cnt; ++m) {
    std::copy(s.a.begin() + m * s.sa, s.a.begin() + m * s.sa + copy.size(), copy.begin());
    std::fill(wr.begin(), wr.end(), kSent);
    std::fill(wi.begin(), wi.end(), kSent);
    const int info = lc::dgeev_eigvals(n, copy.data(), s.lda, wr.data(), wi.data(), work.data());
    if (info != o.info[m]) { FAILF("%s n=%d m=%d: info %d, CPU %d", tag, n, m, o.info[m], info); return; }
    for (int k = 0; k < n; ++k)
      if (!same_bits(o.wr[m * s.sw + k], wr[k]) || !same_bits(o.wi[m * s.sw + k], wi[k])) { FAILF("%s n=%d m=%d: eigenvalue %d differs from the CPU core", tag, n, m, k); return; }
  }
}
#endif

static void test_sweep(bool small) {
  Out ref, o;
  const std::vector<int> orders = small ? std::vector<int>{1, 2, 17, 49, 100} : std::vector<int>{1, 2, 3, 5, 8, 17, 33, 48, 49, 64, 100, 130};
  for (int n : orders) {
    for (int lda_extra : {0, 3}) {
      const int lda = (n > 1 ? n : 1) + lda_extra;
      Set s = make_set("mixed", n, lda_extra, family_batch(n, lda, 37, n + lda_extra, false, true), 5, 3);
      for (int wb = 0; wb < 2; ++wb) {
        lcu::Options opt;
        opt.write_back_a = wb;
        for (int cnt : {1, 5, 37}) {
          const int rr = run_single(s, ref, cnt, opt);
          if (rr < 0) { FAILF("single call n=%d returned %d", n, rr); continue; }
          for (int depth : {1, 2, 3, 4}) {
            for (int chunk : {0, 1, 3, 7, 16, 100}) {
              if (small && depth == 3) continue;
              lcu::PipelineOptions po;
              po.gpu = opt;
              po.depth = depth;
              po.chunk = chunk;
              po.keep_buffers = ((n + depth + chunk) % 2 == 0);
              lcu::PipelineStats st;
              po.stats = &st;
              const int rc = run_pipe(s, o, cnt, po);
              if (rc < 0) { FAILF("pipelined n=%d depth=%d chunk=%d returned %d (cuda %s)", n, depth, chunk, rc, cudaGetErrorString(lcu::pipeline_last_cuda_error())); continue; }
              same_out("pipe", s, ref, rr, o, rc, cnt, true);
              ++g_checks;
              if (st.chunks != (cnt + st.chunk - 1) / st.chunk || st.depth > depth || st.depth < 1) FAILF("stats n=%d: chunks %d chunk %d depth %d cnt %d", n, st.chunks, st.chunk, st.depth, cnt);
            }
          }
#ifdef GPU_TEST_EXPECT_BITS
          if (!wb) {
            lcu::PipelineOptions po;
            run_pipe(s, o, cnt, po);
            check_cpu_core("pipe-vs-cpu", s, o, cnt);
          }
#endif
        }
      }
    }
  }
  std::printf("sweep: done\n");
}

static void test_hard7_and_storage() {
  Out ref, o;
  for (int n : {7, 14, 40, 80}) {
    Set s = make_set("hard7", n, 0, family_batch(n, n, 60, n, true, false), 0, 0);
    for (int storage : {lcu::kStorageAuto, lcu::kStorageShared, lcu::kStorageGlobal}) {
      lcu::Options opt;
      opt.storage = storage;
      const int rr = run_single(s, ref, s.B, opt);
      if (rr < 0) { FAILF("hard7 single n=%d storage=%d returned %d", n, storage, rr); continue; }
      for (int depth : {1, 2, 4}) {
        lcu::PipelineOptions po;
        po.gpu = opt;
        po.depth = depth;
        po.chunk = 1 + (n % 9);
        const int rc = run_pipe(s, o, s.B, po);
        if (rc < 0) { FAILF("hard7 pipelined n=%d returned %d", n, rc); continue; }
        same_out("hard7", s, ref, rr, o, rc, s.B, true);
      }
    }
  }
  // Larger order on the global path, odd thread count.
  {
    Set s = make_set("global200", 200, 1, family_batch(200, 201, 12, 7, false, false), 2, 2);
    lcu::Options opt;
    opt.threads_per_block = 128;
    const int rr = run_single(s, ref, s.B, opt);
    lcu::PipelineOptions po;
    po.gpu = opt;
    po.chunk = 5;
    po.depth = 3;
    const int rc = run_pipe(s, o, s.B, po);
    if (rc < 0) FAILF("global200 returned %d", rc); else same_out("global200", s, ref, rr, o, rc, s.B, true);
  }
  std::printf("hard7/storage: done (info>0 seen so far: %ld)\n", g_info_pos);
}

static void test_edges() {
  Out o;
  Set s = make_set("edge", 20, 0, family_batch(20, 20, 6, 3, false, false), 0, 0);
  reset_out(s, o);
  auto call = [&](int batch, int n, int lda, std::ptrdiff_t sa, std::ptrdiff_t sw, int* info, const lcu::PipelineOptions& po, bool null_a = false) {
    reset_out(s, o);
    return lcu::dgeev_eigvals_batched_pipelined(batch, n, null_a ? nullptr : o.a.data(), lda, sa, o.wr.data(), o.wi.data(), sw, info, po);
  };
  lcu::PipelineOptions po;
  int rc;
  ++g_checks; rc = call(0, 20, 20, s.sa, s.sw, o.info.data(), po);
  if (rc != 0) FAILF("batch=0 returned %d", rc);
  ++g_checks; rc = call(6, 0, 1, s.sa, s.sw, o.info.data(), po);
  if (rc != 0 || o.info[0] != 0 || o.info[5] != 0) FAILF("n=0: rc %d", rc);
  ++g_checks; rc = call(6, -1, 1, s.sa, s.sw, o.info.data(), po);
  if (rc != 6 || o.info[0] != -3 || o.info[5] != -3) FAILF("n=-1: rc %d info %d", rc, o.info[0]);
  ++g_checks; rc = call(6, 20, 19, s.sa, s.sw, o.info.data(), po);
  if (rc != 6 || o.info[0] != -5 || o.info[5] != -5) FAILF("lda<n: rc %d info %d", rc, o.info[0]);
  ++g_checks; rc = call(6, 20, 20, s.sa, s.sw, nullptr, po);
  if (rc != lcu::kErrBadArg) FAILF("null info: rc %d", rc);
  ++g_checks; rc = call(6, 20, 20, s.sa, s.sw, o.info.data(), po, true);
  if (rc != lcu::kErrBadArg || o.info[0] != lcu::kErrBadArg) FAILF("null a: rc %d info %d", rc, o.info[0]);
  ++g_checks; rc = call(6, 20, 20, 399, s.sw, o.info.data(), po);   // stride_a < one matrix
  if (rc != lcu::kErrBadArg || o.info[3] != lcu::kErrBadArg) FAILF("stride_a too small: rc %d", rc);
  ++g_checks; rc = call(6, 20, 20, s.sa, 19, o.info.data(), po);
  if (rc != lcu::kErrBadArg) FAILF("stride_w too small: rc %d", rc);
  for (int bad_depth : {0, 9, -1}) {
    lcu::PipelineOptions p2;
    p2.depth = bad_depth;
    ++g_checks; rc = call(6, 20, 20, s.sa, s.sw, o.info.data(), p2);
    if (rc != lcu::kErrBadArg || o.info[2] != lcu::kErrBadArg) FAILF("depth %d: rc %d", bad_depth, rc);
  }
  {
    lcu::PipelineOptions p2;
    p2.chunk = -2;
    ++g_checks; rc = call(6, 20, 20, s.sa, s.sw, o.info.data(), p2);
    if (rc != lcu::kErrBadArg) FAILF("chunk<0: rc %d", rc);
    p2 = lcu::PipelineOptions();
    p2.chunk = 4;
    p2.max_stage_bytes = 1000;  // four 20x20 matrices do not fit
    ++g_checks; rc = call(6, 20, 20, s.sa, s.sw, o.info.data(), p2);
    if (rc != lcu::kErrBadArg) FAILF("chunk > max_stage_bytes: rc %d", rc);
    p2 = lcu::PipelineOptions();
    p2.gpu.threads_per_block = 33;
    ++g_checks; rc = call(6, 20, 20, s.sa, s.sw, o.info.data(), p2);
    if (rc != lcu::kErrBadArg) FAILF("threads 33: rc %d", rc);
    p2 = lcu::PipelineOptions();
    p2.gpu.device = 99;
    ++g_checks; rc = call(6, 20, 20, s.sa, s.sw, o.info.data(), p2);
    if (rc != lcu::kErrCuda || o.info[1] != lcu::kErrCuda) FAILF("device 99: rc %d", rc);
  }
  {  // forced shared storage that does not fit
    Set big = make_set("shared-overflow", 200, 0, family_batch(200, 200, 4, 5, false, false), 0, 0);
    Out ob;
    reset_out(big, ob);
    lcu::PipelineOptions p2;
    p2.gpu.storage = lcu::kStorageShared;
    rc = lcu::dgeev_eigvals_batched_pipelined(4, 200, ob.a.data(), 200, big.sa, ob.wr.data(), ob.wi.data(), big.sw, ob.info.data(), p2);
    ++g_checks;
    if (rc != lcu::kErrSharedMemory || ob.info[0] != lcu::kErrSharedMemory || ob.info[3] != lcu::kErrSharedMemory) FAILF("shared overflow: rc %d", rc);
  }
  // The current device is restored, the library is usable after the errors, and one matrix per call works.
  {
    int dev0 = -1;
    cudaGetDevice(&dev0);
    Out ref, p;
    const int rr = run_single(s, ref, s.B, lcu::Options());
    lcu::PipelineOptions p3;
    p3.gpu.device = 0;
    const int rcp = run_pipe(s, p, s.B, p3);
    int dev1 = -1;
    cudaGetDevice(&dev1);
    ++g_checks;
    if (dev0 != dev1) FAILF("current device changed %d -> %d", dev0, dev1);
    same_out("after-errors", s, ref, rr, p, rcp, s.B, true);
    const int r1 = run_pipe(s, p, 1, lcu::PipelineOptions());
    const int rr1 = run_single(s, ref, 1, lcu::Options());
    same_out("one-matrix", s, ref, rr1, p, r1, 1, true);
  }
  std::printf("edges: done\n");
}

// Concurrent calls from several host threads, disjoint arrays, different orders.
static void test_threads() {
  const int T = 4;
  std::vector<Set> sets(T);
  std::vector<Out> refs(T), outs(T);
  std::vector<int> rr(T), rc(T, 0);
  const int orders[T] = {24, 48, 80, 33};
  for (int t = 0; t < T; ++t) {
    sets[t] = make_set("thread", orders[t], t % 2, family_batch(orders[t], orders[t] + t % 2, 150, 11 + t, false, true), 1, 1);
    rr[t] = run_single(sets[t], refs[t], sets[t].B, lcu::Options());
  }
  std::vector<std::thread> th;
  for (int rep = 0; rep < 3; ++rep) {
    for (int t = 0; t < T; ++t)
      th.emplace_back([&, t]() {
        lcu::PipelineOptions po;
        po.depth = 2 + t % 2;
        po.chunk = 9 + 5 * t;
        po.keep_buffers = (rep % 2 == 0);
        Set& s = sets[t];
        Out& o = outs[t];
        reset_out(s, o);
        rc[t] = lcu::dgeev_eigvals_batched_pipelined(s.B, s.n, o.a.data(), s.lda, s.sa, o.wr.data(), o.wi.data(), s.sw, o.info.data(), po);
      });
    for (auto& x : th) x.join();
    th.clear();
    for (int t = 0; t < T; ++t) {
      if (rc[t] < 0) { FAILF("thread %d returned %d (cuda %s / %s)", t, rc[t], cudaGetErrorString(lcu::pipeline_last_cuda_error()), cudaGetErrorString(lcu::last_cuda_error())); continue; }
      same_out("threads", sets[t], refs[t], rr[t], outs[t], rc[t], sets[t].B, true);
    }
  }
  std::printf("threads: done\n");
}

static void test_big() {
  std::printf("big: generating 14,400 80x80 DPR1 matrices ...\n");
  const gen::Family* fam = nullptr;
  for (const gen::Family& f : gen::families())
    if (f.name == "dpr1_lin_s1_d1") fam = &f;
  if (!fam) { FAILF("family dpr1_lin_s1_d1 missing"); return; }
  std::vector<std::vector<double>> mats(14400);
  lc::parallel_for_dynamic(14400, std::max(1u, std::thread::hardware_concurrency()), 1, [&](int, int m) { mats[m] = fam->make(80, (std::uint64_t)m).a; });
  Set s = make_set("dpr1_80", 80, 0, std::move(mats), 3, 2);
  Out ref, o;
  const auto t0 = Clock::now();
  const int rr = run_single(s, ref, s.B, lcu::Options());
  const double t_single = std::chrono::duration<double>(Clock::now() - t0).count();
  std::printf("  single-stream call: %.1f ms, %.1f us/matrix, %d with info != 0\n", 1e3 * t_single, 1e6 * t_single / s.B, rr);
  for (int depth : {1, 2, 3}) {
    for (int cnt : {7, 1000, 14400}) {
      lcu::PipelineOptions po;
      po.depth = depth;
      lcu::PipelineStats st;
      po.stats = &st;
      const int rs = run_single(s, ref, cnt, lcu::Options());
      const auto t1 = Clock::now();
      const int rc = run_pipe(s, o, cnt, po);
      const double sec = std::chrono::duration<double>(Clock::now() - t1).count();
      if (rc < 0) { FAILF("big depth=%d cnt=%d returned %d", depth, cnt, rc); continue; }
      same_out("big", s, ref, rs, o, rc, cnt, false);
      std::printf("  pipelined depth=%d cnt=%5d: %7.1f ms %6.1f us/matrix  chunk %d x %d  stage %.0f ms wait %.0f ms setup %.0f ms\n", depth, cnt,
                  1e3 * sec, 1e6 * sec / cnt, st.chunk, st.chunks, 1e3 * st.stage_seconds, 1e3 * st.wait_seconds, 1e3 * st.setup_seconds);
    }
  }
}

int main(int argc, char** argv) {
  bool small = false;
  for (int i = 1; i < argc; ++i)
    if (!std::strcmp(argv[i], "--small")) small = true;
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) { std::printf("no CUDA device\n"); return 2; }
  std::printf("pipeline test: %d visible CUDA device(s)\n", ndev);
  test_edges();
  test_sweep(small);
  test_hard7_and_storage();
  test_threads();
  if (!small) test_big();
  lcu::pipeline_release_buffers();
  std::printf("%ld checks, %ld runs, %ld info>0 and %ld info=-4 matrices seen, %ld FAILURES\n", g_checks, g_runs, g_info_pos, g_info_m4, g_fail);
  std::printf(g_fail == 0 ? "PASS\n" : "FAIL\n");
  return g_fail == 0 ? 0 : 1;
}
