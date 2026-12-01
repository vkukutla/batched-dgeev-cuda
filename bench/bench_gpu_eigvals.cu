// bench_gpu_eigvals: timing of the batched GPU kernel (one block per matrix) against the CPU core.
//
// Modes
//   (default)  the full table for one N (method below; bench/run_definitive.ps1 runs it):
//                bench_gpu_eigvals [--n 80] [--batch 14400] [--gen dpr1|random|<family>] [--reps 5]
//                                  [--dump FILE] [--no-cpu] [--sustained-secs 30] [--rest 4]
//                                  [--threads T] [--cusolver-count 0]
//   --sweep    kernel-only sweep of threads per block x N x batch:
//                bench_gpu_eigvals --sweep [--gen dpr1] [--reps 3] [--storage auto|shared|global]
//                                  [--sweep-n N] [--auto-only]
//
// Method (table mode): ONE set of matrices (tests/common/generators.hpp; --gen dpr1 is the
// family dpr1_lin_s1_d1, random is random_normal; seeds 0..batch-1) is used by every row; --dump
// writes them so cpu_ref_bench (MinGW g++ -O2 -ffp-contract=off) times the very same bytes.
// Every GPU row has a warm-up run, then the median of --reps runs (min and max printed). The GPU clock (nvidia-smi, sampled once a second while the row runs) is
// printed with each row. CPU rows: short burst after a rest, and sustained back-to-back.
//   GPU kernel only   device API, data resident
//   GPU end-to-end    host API (H2D + kernel + D2H, chunked), pageable and pinned host memory
//   shared vs global  Options::storage = kStorageShared / kStorageGlobal
//
// Hardware label: every figure is for the GPU printed in the header. FP64 throughput differs by
// more than an order of magnitude between consumer cards (FP64 at 1/64 of FP32) and datacenter
// parts, so figures do not transfer between them.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>
#include <cusolverDn.h>

#include "generators.hpp"
#include "cpu_timing.hpp"
#include "dgeev_eigvals_batched.cuh"

namespace lc = lapack_cpp;
using Clock = std::chrono::steady_clock;

#define CK(call)                                                                          \
  do {                                                                                    \
    cudaError_t e_ = (call);                                                              \
    if (e_ != cudaSuccess) {                                                              \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__,     \
                   cudaGetErrorString(e_));                                               \
      std::exit(3);                                                                       \
    }                                                                                     \
  } while (0)

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
static double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

#ifdef _WIN32
#define POPEN _popen
#define PCLOSE _pclose
#define SMI_DEVNULL "nul"
#else
#define POPEN popen
#define PCLOSE pclose
#define SMI_DEVNULL "/dev/null"
#endif

// Samples `nvidia-smi` once a second on a helper thread (the call itself takes ~0.1-0.3 s).
struct ClockSampler {
  std::atomic<bool> run{false};
  std::thread th;
  std::vector<double> sm, mem, pw, temp;
  void start() {
    sm.clear(); mem.clear(); pw.clear(); temp.clear();
    run = true;
    th = std::thread([this]() {
      while (run) {
        std::FILE* p = POPEN("nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu "
                             "--format=csv,noheader,nounits 2>" SMI_DEVNULL, "r");
        if (p) {
          double a = 0, b = 0, c = 0, d = 0;
          if (std::fscanf(p, " %lf , %lf , %lf , %lf", &a, &b, &c, &d) == 4) {
            sm.push_back(a); mem.push_back(b); pw.push_back(c); temp.push_back(d);
          }
          PCLOSE(p);
        }
        for (int i = 0; i < 5 && run; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
      }
    });
  }
  std::string stop() {
    run = false;
    if (th.joinable()) th.join();
    if (sm.empty()) return "clk n/a";
    char b[160];
    std::snprintf(b, sizeof b, "SM %.0f MHz (%.0f-%.0f), mem %.0f, %.0f W, %.0f C", median(sm),
                  *std::min_element(sm.begin(), sm.end()), *std::max_element(sm.begin(), sm.end()), median(mem),
                  median(pw), *std::max_element(temp.begin(), temp.end()));
    return b;
  }
};

// Largest relative eigenvalue difference between two spectra of the same matrix, matched
// greedily (positional order is not guaranteed across solvers).
static double spectrum_diff(int n, const double* ar, const double* ai, const double* br, const double* bi) {
  std::vector<char> used(n, 0);
  double worst = 0.0;
  for (int i = 0; i < n; ++i) {
    int bj = -1;
    double bd = INFINITY;
    for (int j = 0; j < n; ++j) {
      if (used[j]) continue;
      const double d = std::hypot(ar[i] - br[j], ai[i] - bi[j]);
      if (d < bd) { bd = d; bj = j; }
    }
    used[bj] = 1;
    worst = std::max(worst, bd / std::max(1.0, std::hypot(ar[i], ai[i])));
  }
  return worst;
}

static std::vector<double> make_matrices(const std::string& genname, int n, int batch) {
  const std::ptrdiff_t stride_a = static_cast<std::ptrdiff_t>(n) * n;
  std::vector<double> A(static_cast<size_t>(stride_a) * batch);
  const gen::Family* fam = nullptr;
  const std::string want = genname == "dpr1" ? "dpr1_lin_s1_d1" : genname == "random" ? "random_normal" : genname;
  for (const gen::Family& f : gen::families())
    if (f.name == want) fam = &f;
  if (!fam) { std::fprintf(stderr, "family %s not found\n", want.c_str()); std::exit(2); }
  for (int m = 0; m < batch; ++m) {
    const gen::TestMatrix tm = fam->make(n, static_cast<std::uint64_t>(m));
    std::copy(tm.a.begin(), tm.a.begin() + stride_a, A.begin() + m * stride_a);
  }
  return A;
}

static const char* st_name(int s) { return s == lc::cuda::kStorageGlobal ? "global" : s == lc::cuda::kStorageShared ? "shared" : "auto"; }

struct Dev {
  double *a = nullptr, *wr = nullptr, *wi = nullptr;
  int* info = nullptr;
  int batch = 0, n = 0;
  void alloc(int batch_, int n_) {
    batch = batch_; n = n_;
    CK(cudaMalloc(&a, sizeof(double) * (size_t)n * n * batch));
    CK(cudaMalloc(&wr, sizeof(double) * (size_t)n * batch));
    CK(cudaMalloc(&wi, sizeof(double) * (size_t)n * batch));
    CK(cudaMalloc(&info, sizeof(int) * batch));
  }
  void free_() { cudaFree(a); cudaFree(wr); cudaFree(wi); cudaFree(info); a = wr = wi = nullptr; info = nullptr; }
};

// Kernel-only seconds for one pass; returns <0 on failure.
static double kernel_pass(const Dev& d, const lc::cuda::Options& opt) {
  const auto t0 = Clock::now();
  const int r = lc::cuda::dgeev_eigvals_batched_device(d.batch, d.n, d.a, d.n, (std::ptrdiff_t)d.n * d.n, d.wr, d.wi, d.n, d.info, opt);
  CK(cudaDeviceSynchronize());
  const double t = secs(t0, Clock::now());
  if (r < 0) { std::fprintf(stderr, "GPU device call failed: %d\n", r); return -1; }
  return t;
}

// ---------------------------------------------------------------------------
// --sweep: threads per block x N x batch (kernel only, data resident)
// ---------------------------------------------------------------------------
static int run_sweep(const std::string& genname, int reps, int storage, const std::string& only_n, bool auto_only) {
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  std::printf("sweep on %s (%d SMs), gen=%s, kernel only, ms per matrix = median of %d runs (1 warm-up)\n", prop.name,
              prop.multiProcessorCount, genname.c_str(), reps);
  std::vector<int> Ns = {16, 32, 48, 64, 80, 100, 111, 128, 200, 400};
  if (!only_n.empty()) Ns = {std::atoi(only_n.c_str())};
  const int Bs[] = {1, 100, 1000, 14400};
  const int Ts[] = {32, 64, 96, 128, 192, 256};
  const double budget = 40.0;  // seconds per (N, storage): skip cells projected above this
  for (int n : Ns) {

    const int bmax = 14400;
    std::vector<double> A = make_matrices(genname, n, bmax);
    Dev d;
    d.alloc(bmax, n);
    CK(cudaMemcpy(d.a, A.data(), A.size() * sizeof(double), cudaMemcpyHostToDevice));
    const int maxn = lc::cuda::dgeev_eigvals_max_n();
    for (int s : {lc::cuda::kStorageShared, lc::cuda::kStorageGlobal, lc::cuda::kStorageAuto}) {
      if (storage != lc::cuda::kStorageAuto && storage != s) continue;
      if (auto_only && s != lc::cuda::kStorageAuto) continue;
      if (s == lc::cuda::kStorageShared && n > maxn) continue;
      std::printf("N=%d storage=%s%s\n  %6s", n, st_name(s),
                  s == lc::cuda::kStorageAuto ? " (library policy, threads auto)" : "", "T\\batch");
      for (int b : Bs) std::printf(" %12d", b);
      std::printf("\n");
      for (int T : (s == lc::cuda::kStorageAuto ? std::vector<int>{0} : std::vector<int>(Ts, Ts + 6))) {
        if (T == 0) std::printf("  %6s", "auto"); else std::printf("  %6d", T);
        double last_per = -1;  // ms per matrix at the previous (smaller) batch
        for (int b : Bs) {
          d.batch = b;
          lc::cuda::Options o;
          o.storage = s;
          o.threads_per_block = T;
          int runs = reps + 1;  // run 0 is the warm-up
          // projection from the last batch >= 100 (0.6: larger batches amortise better)
          const double t_est = last_per > 0 ? 0.6 * last_per * 1e-3 * b : 0.0;
          if (t_est > budget) {
            std::printf(" %12s", "skipped");
            continue;
          }
          if (t_est * runs > budget) runs = 2;  // warm-up + one timed run
          std::vector<double> ts;
          bool bad = false;
          for (int rep = 0; rep < runs; ++rep) {
            const double t = kernel_pass(d, o);
            if (t < 0) { bad = true; break; }
            if (rep >= 1) ts.push_back(t);
          }
          if (bad) { std::printf(" %12s", "error"); continue; }
          const double per = 1e3 * median(ts) / b;
          if (b >= 100) last_per = per;
          std::printf(" %12.4f", per);
        }
        std::printf("\n");
        std::fflush(stdout);
      }
    }
    d.free_();
  }
  return 0;
}

int main(int argc, char** argv) {
  int n = 80, batch = 14400, reps = 5, cs_count = 0, cpu_threads = 0;
  double sust = 30, rest = 4;
  std::string genname = "dpr1", dump, only_n;
  bool no_cpu = false, sweep = false, no_gpu_clock = false, auto_only = false;
  int storage = lc::cuda::kStorageAuto;
  for (int i = 1; i < argc; ++i) {
    auto next = [&]() { return i + 1 < argc ? argv[++i] : (char*)"0"; };
    if (!std::strcmp(argv[i], "--n")) { n = std::atoi(next()); only_n = argv[i]; }
    else if (!std::strcmp(argv[i], "--batch")) batch = std::atoi(next());
    else if (!std::strcmp(argv[i], "--reps")) reps = std::atoi(next());
    else if (!std::strcmp(argv[i], "--gen")) genname = next();
    else if (!std::strcmp(argv[i], "--dump")) dump = next();
    else if (!std::strcmp(argv[i], "--sustained-secs")) sust = std::atof(next());
    else if (!std::strcmp(argv[i], "--rest")) rest = std::atof(next());
    else if (!std::strcmp(argv[i], "--cusolver-count")) cs_count = std::atoi(next());
    else if (!std::strcmp(argv[i], "--threads")) cpu_threads = std::atoi(next());
    else if (!std::strcmp(argv[i], "--no-cpu")) no_cpu = true;
    else if (!std::strcmp(argv[i], "--no-gpu-clock")) no_gpu_clock = true;
    else if (!std::strcmp(argv[i], "--sweep")) sweep = true;
    else if (!std::strcmp(argv[i], "--sweep-n")) only_n = next();
    else if (!std::strcmp(argv[i], "--auto-only")) auto_only = true;
    else if (!std::strcmp(argv[i], "--storage")) {
      const std::string s = next();
      storage = s == "shared" ? lc::cuda::kStorageShared : s == "global" ? lc::cuda::kStorageGlobal : lc::cuda::kStorageAuto;
    }
    else { std::fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
  }
  if (reps < 1) reps = 1;
  if (sweep) return run_sweep(genname, std::max(1, reps), storage, only_n, auto_only);

  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  int clk_khz = 0, fp64_ratio = 0;
  cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, 0);
  cudaDeviceGetAttribute(&fp64_ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, 0);
  int cuda_rt = 0, cuda_drv = 0;
  cudaRuntimeGetVersion(&cuda_rt);
  cudaDriverGetVersion(&cuda_drv);
  const unsigned hw = std::thread::hardware_concurrency();
  std::printf("bench_gpu_eigvals: n=%d batch=%d gen=%s reps=%d (warm-up + median of reps)\n", n, batch, genname.c_str(), reps);
  std::printf("GPU: %s (sm_%d%d, %d SMs, %d MHz boost, FP32:FP64 = %d:1, %d KB shared/block opt-in)\n", prop.name,
              prop.major, prop.minor, prop.multiProcessorCount, clk_khz / 1000, fp64_ratio,
              (int)(prop.sharedMemPerBlockOptin / 1024));
  std::printf("CUDA runtime %d, driver %d; CPU threads available %u; kernel build: %s\n", cuda_rt, cuda_drv, hw,
#ifdef BENCH_BITBUILD
              "--fmad=false (bit-identical to CPU core)"
#else
              "default (FMA contraction on)"
#endif
  );

  const std::ptrdiff_t stride_a = static_cast<std::ptrdiff_t>(n) * n, stride_w = n;
  const std::vector<double> A = make_matrices(genname, n, batch);
  if (!dump.empty()) {
    std::FILE* f = std::fopen(dump.c_str(), "wb");
    if (!f) { std::fprintf(stderr, "cannot write %s\n", dump.c_str()); return 2; }
    const int hdr[2] = {n, batch};
    std::fwrite(hdr, sizeof(int), 2, f);
    std::fwrite(A.data(), sizeof(double), A.size(), f);
    std::fclose(f);
    std::printf("dumped %d matrices to %s\n", batch, dump.c_str());
  }
  std::vector<double> wr_cpu(static_cast<size_t>(stride_w) * batch), wi_cpu(wr_cpu);
  std::vector<int> info_cpu(batch);
  std::vector<double> work_copy;

  // ---- CPU (MSVC) -----------------------------------------------------------
  const int thr_all = cpu_threads > 0 ? cpu_threads : (hw ? (int)hw : 1);
  // a full CPU pass for the cross-check and the failure count (not timed)
  work_copy = A;
  lc::dgeev_eigvals_batched(batch, n, work_copy.data(), n, stride_a, wr_cpu.data(), wi_cpu.data(), stride_w,
                            info_cpu.data(), thr_all);
  int cpu_fail = 0;
  for (int m = 0; m < batch; ++m) cpu_fail += info_cpu[m] != 0;
  std::printf("\n== CPU, this binary (MSVC /O2 /fp:strict), same matrices ==\n");
  if (!no_cpu) cputime::report("msvc", A, batch, n, thr_all, reps, sust, rest);
  work_copy.clear();
  work_copy.shrink_to_fit();

  // ---- GPU ------------------------------------------------------------------
  Dev d;
  d.alloc(batch, n);
  CK(cudaMemcpy(d.a, A.data(), A.size() * sizeof(double), cudaMemcpyHostToDevice));
  std::vector<double> wr_gpu(wr_cpu.size()), wi_gpu(wr_cpu.size());
  std::vector<int> info_gpu(batch);
  // pinned copies for the end-to-end rows
  double *p_a, *p_wr, *p_wi;
  int* p_info;
  CK(cudaHostAlloc(&p_a, A.size() * sizeof(double), cudaHostAllocDefault));
  CK(cudaHostAlloc(&p_wr, wr_cpu.size() * sizeof(double), cudaHostAllocDefault));
  CK(cudaHostAlloc(&p_wi, wr_cpu.size() * sizeof(double), cudaHostAllocDefault));
  CK(cudaHostAlloc(&p_info, sizeof(int) * batch, cudaHostAllocDefault));
  std::memcpy(p_a, A.data(), A.size() * sizeof(double));

  struct Row { std::string name; double med, mn, mx; std::string clk; };
  std::vector<Row> rows;
  ClockSampler cs;
  auto add_row = [&](const std::string& name, const std::vector<double>& ts, const std::string& clk) {
    rows.push_back({name, median(ts), *std::min_element(ts.begin(), ts.end()), *std::max_element(ts.begin(), ts.end()), clk});
    const Row& r = rows.back();
    std::printf("GPU %-44s median %8.1f us/matrix (min %.1f max %.1f)  [%s]\n", name.c_str(), 1e6 * r.med / batch,
                1e6 * r.mn / batch, 1e6 * r.mx / batch, clk.c_str());
    std::fflush(stdout);
  };

  std::printf("\n== GPU (%s) ==\n", prop.name);
  int gpu_fail = 0, info_mismatch = 0;
  double worst_rel = 0.0;
  for (int s : {lc::cuda::kStorageShared, lc::cuda::kStorageGlobal, lc::cuda::kStorageAuto}) {
    if (s == lc::cuda::kStorageShared && n > lc::cuda::dgeev_eigvals_max_n()) continue;
    lc::cuda::Options opt;
    opt.storage = s;
    {  // kernel only
      std::vector<double> ts;
      if (!no_gpu_clock) cs.start();
      for (int rep = -1; rep < reps; ++rep) {
        const double t = kernel_pass(d, opt);
        if (t < 0) return 3;
        if (rep >= 0) ts.push_back(t);
      }
      const std::string clk = no_gpu_clock ? "" : cs.stop();
      add_row(std::string(st_name(s)) + ", kernel only (data resident)", ts, clk);
    }
    for (int pinned = 0; pinned < 2; ++pinned) {  // end to end
      std::vector<double> ts;
      double* ha = pinned ? p_a : const_cast<double*>(A.data());
      double* hwr = pinned ? p_wr : wr_gpu.data();
      double* hwi = pinned ? p_wi : wi_gpu.data();
      int* hinfo = pinned ? p_info : info_gpu.data();
      if (!no_gpu_clock) cs.start();
      for (int rep = -1; rep < reps; ++rep) {
        const auto t0 = Clock::now();
        const int r = lc::cuda::dgeev_eigvals_batched(batch, n, ha, n, stride_a, hwr, hwi, stride_w, hinfo, opt);
        const double te = secs(t0, Clock::now());
        if (r < 0) { std::fprintf(stderr, "GPU host call failed: %d\n", r); return 3; }
        if (rep >= 0) ts.push_back(te);
      }
      const std::string clk = no_gpu_clock ? "" : cs.stop();
      add_row(std::string(st_name(s)) + ", end-to-end, " + (pinned ? "pinned" : "pageable") + " host memory", ts, clk);
      if (pinned) { std::memcpy(wr_gpu.data(), p_wr, wr_gpu.size() * sizeof(double)); std::memcpy(wi_gpu.data(), p_wi, wr_gpu.size() * sizeof(double)); std::memcpy(info_gpu.data(), p_info, sizeof(int) * batch); }
    }
    gpu_fail = 0; info_mismatch = 0; worst_rel = 0.0;
    for (int m = 0; m < batch; ++m) {
      gpu_fail += info_gpu[m] != 0;
      info_mismatch += info_gpu[m] != info_cpu[m];
      if (info_gpu[m] == 0 && info_cpu[m] == 0)
        worst_rel = std::max(worst_rel, spectrum_diff(n, &wr_gpu[m * stride_w], &wi_gpu[m * stride_w], &wr_cpu[m * stride_w], &wi_cpu[m * stride_w]));
    }
    std::printf("   (%s) GPU info != 0: %d (CPU %d); info mismatches vs CPU: %d; worst rel. eigenvalue difference vs CPU: %.2e\n",
                st_name(s), gpu_fail, cpu_fail, info_mismatch, worst_rel);
  }

  // ---- cuSOLVER Xgeev (baseline, optional) ---------------------------------
  if (cs_count > 0) {
    cusolverDnHandle_t h;
    cusolverDnParams_t params;
    cusolverStatus_t st = cusolverDnCreate(&h);
    if (st == CUSOLVER_STATUS_SUCCESS) st = cusolverDnCreateParams(&params);
    size_t wdev = 0, whost = 0;
    double* d_work_a;
    void* d_w;
    CK(cudaMalloc(&d_work_a, stride_a * sizeof(double)));
    CK(cudaMalloc(&d_w, n * sizeof(cuDoubleComplex)));
    if (st == CUSOLVER_STATUS_SUCCESS)
      st = cusolverDnXgeev_bufferSize(h, params, CUSOLVER_EIG_MODE_NOVECTOR, CUSOLVER_EIG_MODE_NOVECTOR, n, CUDA_R_64F,
                                      d_work_a, n, CUDA_C_64F, d_w, CUDA_R_64F, nullptr, 1, CUDA_R_64F, nullptr, 1,
                                      CUDA_R_64F, &wdev, &whost);
    if (st == CUSOLVER_STATUS_SUCCESS) {
      void* d_buf = nullptr;
      CK(cudaMalloc(&d_buf, wdev ? wdev : 1));
      std::vector<char> h_buf(whost ? whost : 1);
      int* d_i;
      CK(cudaMalloc(&d_i, sizeof(int)));
      const int cnt = std::min(cs_count, batch);
      double per = -1;
      for (int rep = 0; rep < 2; ++rep) {
        const auto t0 = Clock::now();
        for (int m = 0; m < cnt; ++m) {
          CK(cudaMemcpy(d_work_a, d.a + m * stride_a, stride_a * sizeof(double), cudaMemcpyDeviceToDevice));
          st = cusolverDnXgeev(h, params, CUSOLVER_EIG_MODE_NOVECTOR, CUSOLVER_EIG_MODE_NOVECTOR, n, CUDA_R_64F, d_work_a, n,
                               CUDA_C_64F, d_w, CUDA_R_64F, nullptr, 1, CUDA_R_64F, nullptr, 1, CUDA_R_64F, d_buf, wdev,
                               h_buf.data(), whost, d_i);
          if (st != CUSOLVER_STATUS_SUCCESS) break;
          int hi = 0;
          CK(cudaMemcpy(&hi, d_i, sizeof(int), cudaMemcpyDeviceToHost));
        }
        if (st != CUSOLVER_STATUS_SUCCESS) break;
        if (rep == 1) per = secs(t0, Clock::now()) / cnt;
      }
      if (per > 0) std::printf("GPU cuSOLVER Xgeev looped: %.1f us/matrix (measured over %d matrices)\n", 1e6 * per, cnt);
    }
  }
  std::printf("\n(FP32:FP64 throughput ratio %d:1 on this GPU; figures do not transfer across GPU classes.)\n", fp64_ratio);
  return 0;
}
