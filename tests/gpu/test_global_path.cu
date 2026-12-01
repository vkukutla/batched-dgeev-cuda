// The global-memory (large-N) path of the GPU kernel against the CPU core.
//
//   --forced         Options::storage = global AND shared at N in {2,7,16,40,80}
//                    over every generator family (hard7, random, DPR1, ...), lda>n
//                    variants, n=0/1 and the fixed edge cases: global == shared ==
//                    CPU core, bit for bit (wr, wi, info; Hessenberg A with
//                    write_back_a for a subset).
//   --large          auto storage at N in {112,128,160,200,256,400} (override with
//                    --ns) on DPR1, random, legacy and hard7: bit identical to the
//                    CPU core.
//   --time           global path vs the CPU core on all hardware threads at N in
//                    {80,128,200,400} (override --ns), ~2 s of work each.
//   --dump FILE      (with --large) write each case's input matrix and the CPU core's
//                   wr/wi bits (tests/gpu/global_path_mingw_check.cpp re-runs them under MinGW).
//
// Build with --fmad=false (scripts/build.ps1 global): the contract is bit-identity.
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
#include "generators.hpp"
#include "lapack_cpp/batched_cpu.hpp"

namespace lc = lapack_cpp;
namespace lcu = lapack_cpp::cuda;
using Clock = std::chrono::steady_clock;
constexpr double kSent = -7777.0;
static long g_checks = 0, g_fail = 0;
static int g_threads = 0;
static int g_bpl = 0;  // --bpl: force blocks per launch (timing calibration)
#define FAILF(...) do { ++g_fail; if (g_fail <= 40) { std::printf("FAIL " __VA_ARGS__); std::printf("\n"); } } while (0)

static bool same_bits(double x, double y) {
  if (std::isnan(x) && std::isnan(y)) return true;
  return tu::bits_of(x) == tu::bits_of(y);
}

struct Case {
  std::string name;
  int n, lda;
  std::vector<double> a;  // lda * max(n,1)
};

struct Cpu {
  std::vector<double> wr, wi, h;  // h: Hessenberg A left by the core
  int info;
};

static Cpu run_cpu(const Case& c) {
  Cpu r;
  const int n = c.n;
  r.h = c.a;
  std::vector<double> work(static_cast<size_t>(lc::dgeev_eigvals_workspace(n)) + 1);
  r.wr.assign(n > 0 ? n : 1, kSent);
  r.wi = r.wr;
  r.info = lc::dgeev_eigvals(n, r.h.data(), c.lda, r.wr.data(), r.wi.data(), work.data());
  return r;
}

struct GpuRun {
  std::vector<double> wr, wi, a;
  std::vector<int> info;
  std::ptrdiff_t stride_a, stride_w;
};
static int run_gpu(const std::vector<const Case*>& cs, int storage, bool wb, GpuRun& g) {
  const int B = (int)cs.size(), n = cs[0]->n, lda = cs[0]->lda;
  const std::ptrdiff_t nn = n > 1 ? n : 1;
  g.stride_a = (std::ptrdiff_t)lda * nn + 5;
  g.stride_w = nn + 3;
  g.a.assign((size_t)g.stride_a * B, 0.0);
  g.wr.assign((size_t)g.stride_w * B, kSent);
  g.wi = g.wr;
  g.info.assign(B, -12345);
  for (int m = 0; m < B; ++m) std::copy(cs[m]->a.begin(), cs[m]->a.begin() + (std::ptrdiff_t)lda * nn, g.a.begin() + m * g.stride_a);
  lcu::Options o;
  o.storage = storage;
  o.write_back_a = wb;
  const int r = lcu::dgeev_eigvals_batched(B, n, g.a.data(), lda, g.stride_a, g.wr.data(), g.wi.data(), g.stride_w, g.info.data(), o);
  if (r < 0) { FAILF("n=%d storage=%d: call returned %d (cuda %s)", n, storage, r, cudaGetErrorString(lcu::last_cuda_error())); }
  return r;
}

static void compare(const char* tag, const Case& c, const Cpu& ref, const GpuRun& g, int m, bool wb) {
  ++g_checks;
  const int n = c.n;
  if (g.info[m] != ref.info) { FAILF("%s %s n=%d: info gpu %d cpu %d", tag, c.name.c_str(), n, g.info[m], ref.info); return; }
  for (int i = 0; i < n; ++i)
    if (!same_bits(g.wr[m * g.stride_w + i], ref.wr[i]) || !same_bits(g.wi[m * g.stride_w + i], ref.wi[i])) {
      FAILF("%s %s n=%d info=%d: eig %d gpu (%.17g,%.17g) cpu (%.17g,%.17g)", tag, c.name.c_str(), n, ref.info, i,
            g.wr[m * g.stride_w + i], g.wi[m * g.stride_w + i], ref.wr[i], ref.wi[i]);
      return;
    }
  for (std::ptrdiff_t k = n > 1 ? n : 1; k < g.stride_w; ++k)
    if (g.wr[m * g.stride_w + k] != kSent) { FAILF("%s %s: wrote outside wr range", tag, c.name.c_str()); return; }
  if (n == 0 && g.wr[m * g.stride_w] != kSent) { FAILF("%s n=0 wrote wr", tag); return; }
  if (wb && ref.info >= 0 && n > 0) {
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        if (!same_bits(g.a[m * g.stride_a + i + (size_t)j * c.lda], ref.h[i + (size_t)j * c.lda])) {
          FAILF("%s %s n=%d: written-back A differs at (%d,%d)", tag, c.name.c_str(), n, i, j);
          return;
        }
  }
}

static Case make_case(const gen::Family& f, int n, int seed, int lda_extra) {
  const gen::TestMatrix tm = f.make(n, (std::uint64_t)seed);
  Case c;
  c.name = tm.name + "_s" + std::to_string(seed);
  c.n = n;
  c.lda = (n > 1 ? n : 1) + lda_extra;
  c.a = gen::padded(tm, c.lda, (std::uint64_t)seed);
  return c;
}

static std::vector<int> parse_list(const char* s) {
  std::vector<int> v;
  while (*s) { v.push_back(std::atoi(s)); while (*s && *s != ',') ++s; if (*s == ',') ++s; }
  return v;
}

// Compare `cs` (same n, lda) in storage_main (and optionally shared) against the CPU core.
static void check_group(const std::vector<Case>& cs, bool also_shared, int storage_main, bool wb, std::FILE* dump) {
  std::vector<const Case*> p;
  std::vector<Cpu> ref;
  for (const Case& c : cs) { p.push_back(&c); ref.push_back(run_cpu(c)); }
  GpuRun g, s;
  run_gpu(p, storage_main, wb, g);
  if (also_shared) run_gpu(p, lcu::kStorageShared, wb, s);
  for (size_t m = 0; m < cs.size(); ++m) {
    compare(storage_main == lcu::kStorageGlobal ? "global" : "auto", cs[m], ref[m], g, (int)m, wb);
    if (also_shared) compare("shared", cs[m], ref[m], s, (int)m, wb);
    if (dump) {
      const int n = cs[m].n;
      std::fprintf(dump, "%s %d %d", cs[m].name.c_str(), n, ref[m].info);
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) std::fprintf(dump, " %016llx", (unsigned long long)tu::bits_of(cs[m].a[i + (size_t)j * cs[m].lda]));
      for (int i = 0; i < n; ++i)
        std::fprintf(dump, " %016llx %016llx", (unsigned long long)tu::bits_of(ref[m].wr[i]), (unsigned long long)tu::bits_of(ref[m].wi[i]));
      std::fprintf(dump, "\n");
    }
  }
}

static void forced(const std::vector<int>& ns) {
  long cases = 0;
  for (int n : ns) {
    for (int lda_extra : {0, 3}) {
      std::vector<Case> cs;
      for (const gen::Family& f : gen::families()) {
        if (n > f.max_n) continue;
        for (int seed = 0; seed < (n <= 16 ? 2 : 1); ++seed) cs.push_back(make_case(f, n, seed, lda_extra));
      }
      for (size_t i = 0; i < cs.size(); i += 40) {  // batches of up to 40 different matrices
        std::vector<Case> grp(cs.begin() + i, cs.begin() + std::min(cs.size(), i + 40));
        check_group(grp, true, lcu::kStorageGlobal, (i / 40) % 2 == 0, nullptr);
        cases += (long)grp.size();
      }
    }
    std::printf("  forced-global n=%d done\n", n);
  }
  for (int lda_extra : {0, 2}) {  // fixed edge cases (n = 0, 1, 2, ...)
    std::vector<std::vector<Case>> by_n(40);
    for (const gen::TestMatrix& tm : gen::fixed_edge_cases()) {
      if (tm.n >= 40) continue;
      Case c; c.name = tm.name; c.n = tm.n; c.lda = (tm.n > 1 ? tm.n : 1) + lda_extra;
      c.a = gen::padded(tm, c.lda, 99);
      by_n[tm.n].push_back(c);
    }
    for (auto& g : by_n) if (!g.empty()) { check_group(g, true, lcu::kStorageGlobal, true, nullptr); cases += (long)g.size(); }
  }
  for (int n : {0, 1}) {
    std::vector<Case> g;
    for (int s = 0; s < 5; ++s) { Case c; c.name = "tiny"; c.n = n; c.lda = 1; c.a.assign(1, 0.5 * (s + 1)); g.push_back(c); }
    check_group(g, true, lcu::kStorageGlobal, true, nullptr); cases += 5;
  }
  std::printf("forced: %ld matrices (global == shared == CPU core)\n", cases);
}

static void large(const std::vector<int>& ns, std::FILE* dump) {
  const char* want[] = {"random_normal", "legacy", "dpr1_lin_s1_d1", "dpr1_lin_s0.1_d1", "dpr1_log4_s1", "dpr1_wide7_s1e-6"};
  long cases = 0;
  for (int n : ns) {
    std::vector<Case> cs;
    int hard = 0;
    for (const gen::Family& f : gen::families()) {
      bool take = false;
      for (const char* w : want) take = take || f.name == w;
      if (f.name.rfind("hard7_", 0) == 0 && hard < 4) { take = true; ++hard; }
      if (take) cs.push_back(make_case(f, n, 0, (cs.size() % 3 == 2) ? 3 : 0));
    }
    std::vector<Case> g1, g2;
    for (const Case& c : cs) (c.lda == c.n ? g1 : g2).push_back(c);
    if (!g1.empty()) check_group(g1, false, lcu::kStorageAuto, true, dump);
    if (!g2.empty()) check_group(g2, false, lcu::kStorageAuto, false, dump);
    cases += (long)cs.size();
    std::printf("  auto n=%d: %zu cases, shared bytes %zu (max shared n %d)\n", n, cs.size(), lcu::dgeev_eigvals_shared_bytes(n), lcu::dgeev_eigvals_max_n());
  }
  std::printf("large: %ld matrices (auto == CPU core)\n", cases);
}

static void timing(const std::vector<int>& ns, double target_s) {
  cudaDeviceProp p;
  cudaGetDeviceProperties(&p, 0);
  const int thr = std::thread::hardware_concurrency() > 0 ? (int)std::thread::hardware_concurrency() : 1;
  std::printf("Timing on %s; CPU threads used %d\n", p.name, thr);
  const gen::Family* fam = nullptr;
  for (const gen::Family& f : gen::families()) if (f.name == "dpr1_lin_s1_d1") fam = &f;
  for (int n : ns) {
    auto build = [&](int B) {
      std::vector<double> A((size_t)n * n * B);
      for (int m = 0; m < B; ++m) { auto tm = fam->make(n, (std::uint64_t)m); std::copy(tm.a.begin(), tm.a.begin() + (size_t)n * n, A.begin() + (size_t)m * n * n); }
      return A;
    };
    lcu::Options o;
    o.storage = lcu::kStorageGlobal;
    o.blocks_per_launch = g_bpl;
    o.threads_per_block = g_threads;
    const int B0 = 20;
    std::vector<double> A = build(B0), wr((size_t)n * B0), wi(wr), w = A;
    std::vector<int> info(B0);
    auto t0 = Clock::now();
    int r = lcu::dgeev_eigvals_batched(B0, n, w.data(), n, (std::ptrdiff_t)n * n, wr.data(), wi.data(), n, info.data(), o);
    const double tgpu0 = std::chrono::duration<double>(Clock::now() - t0).count();
    if (r < 0) { std::printf("n=%d: GPU call failed %d\n", n, r); continue; }
    int B = (int)std::max(8.0, std::min(60000.0, B0 * target_s / std::max(tgpu0, 1e-3)));
    double tg = 0.0;
    std::vector<double> wr2, wi2;
    std::vector<int> info2;
    for (int pass = 0; pass < 2; ++pass) {  // 2nd pass rescales the batch to ~target_s of GPU work
      A = build(B); wr.assign((size_t)n * B, 0.0); wi = wr; info.assign(B, 0);
      wr2 = wr; wi2 = wr; info2.assign(B, 0);
      w = A;
      t0 = Clock::now();
      r = lcu::dgeev_eigvals_batched(B, n, w.data(), n, (std::ptrdiff_t)n * n, wr.data(), wi.data(), n, info.data(), o);
      tg = std::chrono::duration<double>(Clock::now() - t0).count();
      if (pass == 0 && (tg < 0.8 * target_s || tg > 1.25 * target_s))
        B = (int)std::max(8.0, std::min(60000.0, B * target_s / tg));
      else
        break;
    }
    w = A;
    t0 = Clock::now();
    lc::dgeev_eigvals_batched(B, n, w.data(), n, (std::ptrdiff_t)n * n, wr2.data(), wi2.data(), n, info2.data(), thr);
    const double tc = std::chrono::duration<double>(Clock::now() - t0).count();
    long bad = 0;
    for (size_t i = 0; i < wr.size(); ++i) bad += !same_bits(wr[i], wr2[i]) || !same_bits(wi[i], wi2[i]);
    std::printf("n=%3d batch=%6d  GPU(global, end-to-end) %7.3f s = %8.2f ms/matrix | CPU %d thr %7.3f s = %8.2f ms/matrix | CPU/GPU time %.2f | mismatches %ld (calib %d in %.2fs)\n",
                n, B, tg, 1e3 * tg / B, thr, tc, 1e3 * tc / B, tc / tg, bad, B0, tgpu0);
  }
}

int main(int argc, char** argv) {
  bool do_forced = false, do_large = false, do_time = false;
  std::vector<int> ns;
  const char* dump_path = nullptr;
  double target = 2.0;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--forced")) do_forced = true;
    else if (!std::strcmp(argv[i], "--large")) do_large = true;
    else if (!std::strcmp(argv[i], "--time")) do_time = true;
    else if (!std::strcmp(argv[i], "--ns") && i + 1 < argc) ns = parse_list(argv[++i]);
    else if (!std::strcmp(argv[i], "--dump") && i + 1 < argc) dump_path = argv[++i];
    else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) g_threads = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--bpl") && i + 1 < argc) g_bpl = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--target") && i + 1 < argc) target = std::atof(argv[++i]);
    else { std::printf("unknown argument %s\n", argv[i]); return 2; }
  }
  cudaDeviceProp p;
  cudaGetDeviceProperties(&p, 0);
  std::printf("test_global_path on %s (max shared n = %d)\n", p.name, lcu::dgeev_eigvals_max_n());
  if (do_forced) forced(ns.empty() ? std::vector<int>{2, 7, 16, 40, 80} : ns);
  if (do_large) {
    std::FILE* d = dump_path ? std::fopen(dump_path, "w") : nullptr;
    large(ns.empty() ? std::vector<int>{112, 128, 160, 200, 256, 400} : ns, d);
    if (d) std::fclose(d);
  }
  if (do_time) timing(ns.empty() ? std::vector<int>{80, 128, 200, 400} : ns, target);
  if (do_forced || do_large) std::printf("test_global_path: %ld checks, %ld failures -> %s\n", g_checks, g_fail, g_fail == 0 ? "PASS" : "FAIL");
  return g_fail == 0 ? 0 : 1;
}
