// bench_hybrid_probe: hybrid CPU+GPU scheduling, GPU only vs work stealing vs static CPU share vs throughput probe.
//
//   bench_hybrid_probe [--n 80,200] [--batches 14400] [--reps 7] [--rest 0] [--cpu-threads T (0 = auto)]
//                      [--shares 0.02,0.05,0.1,0.2,0.3] [--family dpr1_lin_s1_d1] [--max-bytes 3221225472]
//                      [--rows gpu,dynamic,static,probe] [--csv FILE] [--no-verify] [--per-run]
//
// Rows (host pointers in and out, dgeev_eigvals_batched_hybrid / _multigpu, G = 1 device):
//   gpu       the GPU alone (multigpu call)                         -- the reference for "does the CPU help"
//   dynamic   HybridOptions::split = kSplitDynamic (work stealing, the library default)
//   static    kSplitStatic with the CPU share s of the batch for each --shares value
//   probe     kSplitProbe: measured rates, chosen share, decision (printed per row)
// Method as bench_multigpu: ONE set of matrices (seed = matrix index), warm-up call, median of --reps (min and
// max printed), --rest seconds of idle before each timed call (burst CPU behaviour; 0 = back to back).
// All hybrid rows are checked bit for bit against the `gpu` row (wr, wi, info) unless --no-verify.
// `vs gpu` > 1 means faster than the GPU alone. The last line per (n, batch) names the best static share and
// whether the probe came within 5% of it.
#if defined(_MSC_VER) && !defined(__clang__)
#define __attribute__(x)
#endif
#include <algorithm>
#include <chrono>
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

namespace lcu = lapack_cpp::cuda;
using Clock = std::chrono::steady_clock;

static double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }
static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
template <class T>
static std::vector<T> parse_list(const char* s) {
  std::vector<T> v;
  for (const char* p = s; *p;) {
    v.push_back((T)std::atof(p));
    while (*p && *p != ',') ++p;
    if (*p == ',') ++p;
  }
  return v;
}

int main(int argc, char** argv) {
  std::vector<int> orders{80, 200}, batches{14400};
  std::vector<double> shares{0.02, 0.05, 0.1, 0.2, 0.3};
  int reps = 7, cpu_threads = 0;
  double rest = 0, max_bytes = 3.0 * 1024 * 1024 * 1024;
  std::string family = "dpr1_lin_s1_d1", rows = "gpu,dynamic,static,probe", csv_path;
  bool verify = true, per_run = false;
  for (int i = 1; i < argc; ++i) {
    auto is = [&](const char* s) { return !std::strcmp(argv[i], s) && i + 1 < argc; };
    if (is("--n")) orders = parse_list<int>(argv[++i]);
    else if (is("--batches")) batches = parse_list<int>(argv[++i]);
    else if (is("--shares")) shares = parse_list<double>(argv[++i]);
    else if (is("--reps")) reps = std::atoi(argv[++i]);
    else if (is("--rest")) rest = std::atof(argv[++i]);
    else if (is("--cpu-threads")) cpu_threads = std::atoi(argv[++i]);
    else if (is("--family")) family = argv[++i];
    else if (is("--rows")) rows = argv[++i];
    else if (is("--max-bytes")) max_bytes = std::atof(argv[++i]);
    else if (is("--csv")) csv_path = argv[++i];
    else if (!std::strcmp(argv[i], "--no-verify")) verify = false;
    else if (!std::strcmp(argv[i], "--per-run")) per_run = true;
  }
  auto want = [&](const char* r) { return rows.find(r) != std::string::npos; };
  const gen::Family* fam = nullptr;
  for (const gen::Family& f : gen::families())
    if (f.name == family) fam = &f;
  if (!fam) { std::printf("unknown family %s\n", family.c_str()); return 2; }
  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) { std::printf("no CUDA device\n"); return 2; }
  std::printf("bench_hybrid_probe: %s (sm_%d%d), family %s, reps %d, rest %.1f s, CPU worker threads %s, hardware threads %u\n", prop.name,
              prop.major, prop.minor, family.c_str(), reps, rest, cpu_threads ? std::to_string(cpu_threads).c_str() : "auto",
              std::thread::hardware_concurrency());
  std::FILE* csv = csv_path.empty() ? nullptr : std::fopen(csv_path.c_str(), "w");
  if (csv) std::fprintf(csv, "n,batch,row,share_requested,median_us_per_matrix,min_us,max_us,vs_gpu,bits_equal_gpu,cpu_matrices,decision,share_used,probe_cpu_rate,probe_gpu_rate\n");

  const int devs[1] = {0};
  for (int n : orders) {
    const std::ptrdiff_t sa = (std::ptrdiff_t)n * n;
    const int Bmax = *std::max_element(batches.begin(), batches.end());
    const int Bcap = (int)std::max(1.0, std::min<double>(Bmax, max_bytes / ((double)sa * sizeof(double))));
    std::vector<double> a((size_t)sa * Bcap);
    lapack_cpp::parallel_for_dynamic(Bcap, std::thread::hardware_concurrency(), 1, [&](int, int m) {
      const auto tm = fam->make(n, (std::uint64_t)m);
      std::copy(tm.a.begin(), tm.a.end(), a.begin() + (size_t)sa * m);
    });
    std::vector<double> wr((size_t)n * Bcap, 0.0), wi(wr.size(), 0.0), wr_ref, wi_ref;
    std::vector<int> info(Bcap, 0), info_ref;
    for (int Breq : batches) {
      const int B = std::min(Breq, Bcap);
      char lab_b[48];
      std::snprintf(lab_b, sizeof lab_b, "n=%d B=%d", n, B);
      double t_gpu = 0, t_probe = 0, t_best_static = 1e300, best_share = -1;
      bool have_ref = false;
      lcu::MultiGpuStats ms;
      auto row = [&](const char* label, double share_req, bool is_ref, auto&& fn) {
        int rc = fn();  // warm-up
        if (rc < 0) { std::printf("  ERROR rc=%d\n", rc); return 0.0; }
        std::vector<double> t;
        for (int r = 0; r < reps; ++r) {
          if (rest > 0) std::this_thread::sleep_for(std::chrono::duration<double>(rest));
          const auto t0 = Clock::now();
          rc = fn();
          t.push_back(secs(t0, Clock::now()));
          if (rc < 0) std::printf("  ERROR rc=%d\n", rc);
          if (per_run && !is_ref)
            std::printf("    run %d: %.1f us/matrix, cpu %lld, decision %d, share %.3f, rates cpu %.0f gpu %.0f\n", r, 1e6 * t.back() / B,
                        ms.cpu_matrices, ms.split_decision, ms.cpu_share, ms.probe_cpu_rate, ms.probe_gpu_rate);
        }
        if (is_ref) {
          wr_ref.assign(wr.begin(), wr.begin() + (size_t)n * B);
          wi_ref.assign(wi.begin(), wi.begin() + (size_t)n * B);
          info_ref.assign(info.begin(), info.begin() + B);
          have_ref = true;
        }
        int bits = -1;
        if (!is_ref && verify && have_ref)
          bits = (std::memcmp(wr.data(), wr_ref.data(), sizeof(double) * (size_t)n * B) == 0 &&
                  std::memcmp(wi.data(), wi_ref.data(), sizeof(double) * (size_t)n * B) == 0 &&
                  std::equal(info.begin(), info.begin() + B, info_ref.begin()))
                     ? 1 : 0;
        const double med = median(t) / B;
        std::printf("%-14s %-24s median %7.1f us/matrix (min %.1f max %.1f)", lab_b, label, 1e6 * med,
                    1e6 * *std::min_element(t.begin(), t.end()) / B, 1e6 * *std::max_element(t.begin(), t.end()) / B);
        if (t_gpu > 0 && !is_ref) std::printf("  %.3fx vs gpu", t_gpu / med);
        if (bits >= 0) std::printf("  bits %s", bits ? "identical" : "DIFFER");
        if (!is_ref) std::printf("  cpu %lld of %d matrices", ms.cpu_matrices, B);
        if (std::strncmp(label, "probe", 5) == 0)
          std::printf("  [probe %lld matrices: cpu %.0f/s gpu %.0f/s -> share %.3f, %s]", ms.probe_matrices, ms.probe_cpu_rate, ms.probe_gpu_rate,
                      ms.cpu_share, ms.split_decision == lcu::kDecisionGpuOnly ? "GPU only" : ms.split_decision == lcu::kDecisionSplit ? "split" : "dynamic");
        std::printf("\n");
        std::fflush(stdout);
        if (csv)
          std::fprintf(csv, "%d,%d,%s,%.3f,%.3f,%.3f,%.3f,%.4f,%d,%lld,%d,%.4f,%.1f,%.1f\n", n, B, label, share_req, 1e6 * med,
                       1e6 * *std::min_element(t.begin(), t.end()) / B, 1e6 * *std::max_element(t.begin(), t.end()) / B,
                       t_gpu > 0 ? t_gpu / med : 1.0, bits, is_ref ? 0LL : ms.cpu_matrices, ms.split_decision, ms.cpu_share, ms.probe_cpu_rate,
                       ms.probe_gpu_rate);
        return med;
      };
      auto hyb = [&](int split, double share) {
        lcu::HybridOptions ho;
        ho.cpu_threads = cpu_threads;
        ho.split = split;
        ho.cpu_share = share;
        ho.multi.stats = &ms;
        return lcu::dgeev_eigvals_batched_hybrid(B, n, a.data(), n, sa, wr.data(), wi.data(), n, info.data(), devs, 1, ho);
      };
      // The reference row always runs (the others are checked against it).
      t_gpu = row("gpu only (multigpu G=1)", 0.0, true, [&]() {
        lcu::MultiGpuOptions mo;
        mo.stats = &ms;
        return lcu::dgeev_eigvals_batched_multigpu(B, n, a.data(), n, sa, wr.data(), wi.data(), n, info.data(), devs, 1, mo);
      });
      if (want("dynamic")) row("hybrid dynamic", 0.0, false, [&]() { return hyb(lcu::kSplitDynamic, 0.0); });
      if (want("static"))
        for (double s : shares) {
          char lab[48];
          std::snprintf(lab, sizeof lab, "hybrid static s=%.2f", s);
          const double t = row(lab, s, false, [&]() { return hyb(lcu::kSplitStatic, s); });
          if (t > 0 && t < t_best_static) { t_best_static = t; best_share = s; }
        }
      if (want("probe")) t_probe = row("probe", -1.0, false, [&]() { return hyb(lcu::kSplitProbe, 0.0); });
      if (t_probe > 0 && best_share >= 0)
        std::printf("%-14s best static share %.2f (%.1f us/matrix); probe %.1f us/matrix = %.1f%% %s the best static%s\n", lab_b, best_share,
                    1e6 * t_best_static, 1e6 * t_probe, 100.0 * (t_probe / t_best_static - 1.0), t_probe >= t_best_static ? "above" : "below",
                    t_probe <= 1.05 * t_best_static ? " (within 5%)" : "");
    }
  }
  lcu::multigpu_release_buffers();
  if (csv) std::fclose(csv);
  return 0;
}
