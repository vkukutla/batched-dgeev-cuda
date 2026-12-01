// bench_overlap: end-to-end time per matrix of the double-buffered multi-stream host interface
// (dgeev_eigvals_batched_pipelined) against the single-stream host call (dgeev_eigvals_batched).
//
//   bench_overlap [--n 32,80,128,200] [--batches 1000,14400] [--reps 7] [--depths 1,2,3]
//                 [--chunk C (0 = automatic)] [--chunk-residents R] [--stage-mb 192] [--family dpr1_lin_s1_d1] [--max-bytes 3221225472]
//                 [--rows single,pipe,device] [--csv FILE] [--no-verify]
//
// Rows, all with host pointers in and host pointers out except `device`:
//   single   dgeev_eigvals_batched: copy in, kernel, copy out, synchronise, one chunk after another, pageable memory
//   pipe     dgeev_eigvals_batched_pipelined with depth d (d = 1 is pinned staging without overlap)
//   device   dgeev_eigvals_batched_device on data already resident on the GPU: kernel only, the floor that no
//            host interface can beat (copies and staging excluded)
// Method as bench_gpu_eigvals / bench_multigpu: ONE set of matrices (seed = matrix index), warm-up call (also
// fills the buffer pool), then the median of --reps calls; min and max are printed; the GPU clock is sampled
// with nvidia-smi while each row runs. Every pipelined row is checked bit for bit against the single row
// (wr, wi, info) unless --no-verify. `overlap gain` = 1 - T(pipe) / T(single); `of transfer cost` =
// (T(single) - T(pipe)) / (T(single) - T(device)), the share of the non-kernel time that the overlap removed.
// A matrix set larger than --max-bytes (host RAM) is cut down and the row says so. The build for the reported results is
// --fmad=false (bit-identical kernel); the timing is of the kernel as built.
#if defined(_MSC_VER) && !defined(__clang__)
#define __attribute__(x)
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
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

namespace lcu = lapack_cpp::cuda;
using Clock = std::chrono::steady_clock;

static double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }
static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
static std::vector<int> parse_list(const char* s) {
  std::vector<int> v;
  for (const char* p = s; *p;) {
    v.push_back(std::atoi(p));
    while (*p && *p != ',') ++p;
    if (*p == ',') ++p;
  }
  return v;
}

#ifdef _WIN32
#define SMI_POPEN _popen
#define SMI_PCLOSE _pclose
#define SMI_DEVNULL "nul"
#else
#define SMI_POPEN popen
#define SMI_PCLOSE pclose
#define SMI_DEVNULL "/dev/null"
#endif
struct ClockSampler {
  std::atomic<bool> run{false};
  std::thread th;
  std::vector<double> sm;
  void start() {
    sm.clear();
    run = true;
    th = std::thread([this]() {
      while (run) {
        std::FILE* p = SMI_POPEN("nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits 2>" SMI_DEVNULL, "r");
        if (p) {
          double a = 0;
          if (std::fscanf(p, " %lf", &a) == 1) sm.push_back(a);
          SMI_PCLOSE(p);
        }
        for (int i = 0; i < 5 && run; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
      }
    });
  }
  std::string stop() {
    run = false;
    if (th.joinable()) th.join();
    if (sm.empty()) return "clk n/a";
    char b[64];
    std::snprintf(b, sizeof b, "SM %.0f MHz", median(sm));
    return b;
  }
};

int main(int argc, char** argv) {
  std::vector<int> orders{32, 80, 128, 200}, batches{1000, 14400}, depths{1, 2, 3};
  int reps = 7, chunk = 0, chunk_residents = 0;  // 0: the library default
  std::string family = "dpr1_lin_s1_d1", rows = "single,pipe,device", csv_path;
  double max_bytes = 3.0 * 1024 * 1024 * 1024;
  bool verify = true;
  double stage_mb = 192;
  for (int i = 1; i < argc; ++i) {
    auto is = [&](const char* s) { return !std::strcmp(argv[i], s) && i + 1 < argc; };
    if (is("--n")) orders = parse_list(argv[++i]);
    else if (is("--batches")) batches = parse_list(argv[++i]);
    else if (is("--depths")) depths = parse_list(argv[++i]);
    else if (is("--reps")) reps = std::atoi(argv[++i]);
    else if (is("--chunk")) chunk = std::atoi(argv[++i]);
    else if (is("--chunk-residents")) chunk_residents = std::atoi(argv[++i]);
    else if (is("--stage-mb")) stage_mb = std::atof(argv[++i]);
    else if (is("--family")) family = argv[++i];
    else if (is("--rows")) rows = argv[++i];
    else if (is("--max-bytes")) max_bytes = std::atof(argv[++i]);
    else if (is("--csv")) csv_path = argv[++i];
    else if (!std::strcmp(argv[i], "--no-verify")) verify = false;
  }
  auto want = [&](const char* r) { return rows.find(r) != std::string::npos; };
  const gen::Family* fam = nullptr;
  for (const gen::Family& f : gen::families())
    if (f.name == family) fam = &f;
  if (!fam) { std::printf("unknown family %s\n", family.c_str()); return 2; }
  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) { std::printf("no CUDA device\n"); return 2; }
  std::printf("bench_overlap: %s (sm_%d%d), family %s, reps %d, chunk %s, hardware threads %u\n", prop.name, prop.major, prop.minor,
              family.c_str(), reps, chunk ? std::to_string(chunk).c_str() : "auto", std::thread::hardware_concurrency());
  std::FILE* csv = csv_path.empty() ? nullptr : std::fopen(csv_path.c_str(), "w");
  if (csv) std::fprintf(csv, "n,batch,row,depth,chunk,median_us_per_matrix,min_us,max_us,vs_single,bits_equal_single,stage_ms,wait_ms\n");

  ClockSampler cs;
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
      std::snprintf(lab_b, sizeof lab_b, "n=%d B=%d%s", n, B, B < Breq ? " (capped by --max-bytes)" : "");
      double t_single = 0, t_device = 0;
      bool have_ref = false;
      auto row = [&](const char* label, int depth, auto&& fn, bool check_bits, const lcu::PipelineStats* st) {
        std::fill(wr.begin(), wr.end(), 0.0);
        std::fill(wi.begin(), wi.end(), 0.0);
        int rc = fn();  // warm-up (also allocates the pinned pool)
        if (rc < 0) { std::printf("  ERROR rc=%d\n", rc); return 0.0; }
        std::vector<double> t;
        cs.start();
        for (int r = 0; r < reps; ++r) {
          const auto t0 = Clock::now();
          rc = fn();
          t.push_back(secs(t0, Clock::now()));
          if (rc < 0) std::printf("  ERROR rc=%d\n", rc);
        }
        const std::string clk = cs.stop();
        const double med = median(t) / B;
        int bits = -1;
        if (check_bits && verify && have_ref)
          bits = (std::memcmp(wr.data(), wr_ref.data(), sizeof(double) * (size_t)n * B) == 0 &&
                  std::memcmp(wi.data(), wi_ref.data(), sizeof(double) * (size_t)n * B) == 0 &&
                  std::equal(info.begin(), info.begin() + B, info_ref.begin()))
                     ? 1 : 0;
        std::printf("%-22s %-26s median %7.1f us/matrix (min %.1f max %.1f)", lab_b, label, 1e6 * med,
                    1e6 * *std::min_element(t.begin(), t.end()) / B, 1e6 * *std::max_element(t.begin(), t.end()) / B);
        if (t_single > 0 && std::strncmp(label, "single", 6) != 0) std::printf("  %.2fx vs single", t_single / med);
        if (bits >= 0) std::printf("  bits %s", bits ? "identical" : "DIFFER");
        if (st) std::printf("  [chunk %d x %d, stage %.0f ms, wait %.0f ms]", st->chunk, st->chunks, 1e3 * st->stage_seconds, 1e3 * st->wait_seconds);
        std::printf("  %s\n", clk.c_str());
        if (csv)
          std::fprintf(csv, "%d,%d,%s,%d,%d,%.3f,%.3f,%.3f,%.4f,%d,%.2f,%.2f\n", n, B, label, depth, st ? st->chunk : 0, 1e6 * med,
                       1e6 * *std::min_element(t.begin(), t.end()) / B, 1e6 * *std::max_element(t.begin(), t.end()) / B,
                       t_single > 0 ? t_single / med : 1.0, bits, st ? 1e3 * st->stage_seconds : 0.0, st ? 1e3 * st->wait_seconds : 0.0);
        std::fflush(stdout);
        return med;
      };
      if (want("single") || want("pipe")) {
        t_single = row("single", 0, [&]() {
          return lcu::dgeev_eigvals_batched(B, n, a.data(), n, sa, wr.data(), wi.data(), n, info.data());
        }, false, nullptr);
        wr_ref.assign(wr.begin(), wr.begin() + (size_t)n * B);
        wi_ref.assign(wi.begin(), wi.begin() + (size_t)n * B);
        info_ref.assign(info.begin(), info.begin() + B);
        have_ref = true;
      }
      if (want("device")) {
        double *da = nullptr, *dwr = nullptr, *dwi = nullptr;
        int* dinfo = nullptr;
        if (cudaMalloc(&da, sizeof(double) * (size_t)sa * B) == cudaSuccess && cudaMalloc(&dwr, sizeof(double) * (size_t)n * B) == cudaSuccess &&
            cudaMalloc(&dwi, sizeof(double) * (size_t)n * B) == cudaSuccess && cudaMalloc(&dinfo, sizeof(int) * B) == cudaSuccess) {
          cudaMemcpy(da, a.data(), sizeof(double) * (size_t)sa * B, cudaMemcpyHostToDevice);
          t_device = row("device (kernel only)", 0, [&]() {
            return lcu::dgeev_eigvals_batched_device(B, n, da, n, sa, dwr, dwi, n, dinfo);
          }, false, nullptr);
        } else {
          std::printf("%-22s device row skipped (device allocation failed)\n", lab_b);
          cudaGetLastError();
        }
        cudaFree(da); cudaFree(dwr); cudaFree(dwi); cudaFree(dinfo);
      }
      if (want("pipe")) {
        for (int d : depths) {
          lcu::PipelineStats st;
          lcu::PipelineOptions po;
          po.depth = d;
          po.chunk = chunk;
          if (chunk_residents > 0) po.chunk_residents = chunk_residents;
          po.max_stage_bytes = (std::size_t)(stage_mb * 1024 * 1024);
          po.stats = &st;
          char lab[48];
          std::snprintf(lab, sizeof lab, "pipelined depth=%d", d);
          const double t = row(lab, d, [&]() {
            return lcu::dgeev_eigvals_batched_pipelined(B, n, a.data(), n, sa, wr.data(), wi.data(), n, info.data(), po);
          }, true, &st);
          if (t > 0 && t_single > 0 && t_device > 0 && t_single > t_device)
            std::printf("%-22s %-26s overlap gain %+.1f%%, removes %.0f%% of the non-kernel time\n", "", "", 100.0 * (1.0 - t / t_single),
                        100.0 * (t_single - t) / (t_single - t_device));
        }
      }
    }
  }
  lcu::pipeline_release_buffers();
  if (csv) std::fclose(csv);
  return 0;
}
