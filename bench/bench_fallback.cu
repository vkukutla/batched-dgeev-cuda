// bench_fallback: cost of the host DGEEV fallback for the matrices on which the kernel's DLAHQR does not converge.
//
//   bench_fallback [--n 80] [--batch 14400] [--gen random|dpr1] [--fractions 0,0.0001,0.001,0.01] [--reps 5]
//                  [--threads T] [--chunks 8] [--lapack LIB[:SYMBOL]] [--csv FILE]
//
// Input: a batch of `batch` order-n matrices of the generator family (random = random_normal, dpr1 = dpr1_lin_s1_d1,
// seeds 0..batch-1) in which round(fraction * batch) matrices, evenly spaced through the batch, are replaced by the
// constructed non-convergent cases of tests/common/generators.hpp (hard7_*: the 7x7 block on which DLAHQR does not
// converge, embedded by hard_b7_matrix in six layouts and scaled by 1e200 / 1e139). Only the (layout, scale) families
// that fail at this order on the CPU port are used; the program lists them.
//
// Per fraction (warm-up, then the median of --reps passes; times are for the whole batch):
//   kernel      dgeev_eigvals_batched_device, data resident (the failing matrices run DLAHQR to its iteration limit)
//   gpu_host    host interface dgeev_eigvals_batched (pageable: H2D + kernel + D2H, chunked by the library)
//   gpu_pipe    host interface dgeev_eigvals_batched_pipelined (double/triple buffered, the fastest host path)
//   scan        failed_indices over info
//   fb_1 / fb_T host DGEEV(JOBVL = JOBVR = 'N') on each failed matrix from the caller's saved input, 1 thread / T threads
//   total_*     gpu_host + scan + fb (the library runs the fallback after the batch: there is no overlap inside it)
//   overlap     user-level overlap: the batch cut into --chunks pieces; a GPU thread runs the pipelined call on chunk
//               c+1 while the calling thread runs the T-thread fallback of chunk c; wall time from start to last result.
// Checks (printed and in the CSV): failures found == matrices replaced; every fallback DGEEV returns info = 0; the
// fallback eigenvalues of the 1-thread and the T-thread runs are bit-identical; the non-failing results of gpu_host,
// gpu_pipe and overlap are bit-identical to each other.
//
// DGEEV: built with -DFALLBACK_LINK_DGEEV the binary calls the linked dgeev_ (reference LAPACK in the Docker image);
// otherwise --lapack names a shared library and the symbol to load at run time, e.g.
//   --lapack bench/build/libscipy_openblas.dll:scipy_dgeev_      (OpenBLAS 0.3.34 of the scipy-openblas32 wheel)
// OPENBLAS_NUM_THREADS=1 is set before loading (one matrix per thread).
//
// CSV columns (--csv, appended): gen,n,batch,fraction,replaced,failed,rescued,still_failing,lapack,threads,chunks,
//   ms_kernel,ms_gpu_host,ms_gpu_pipe,ms_scan,ms_fb_1,ms_fb_T,ms_total_host_1,ms_total_host_T,ms_total_pipe_T,ms_overlap_T,
//   us_per_failed_fb_1,us_per_matrix_total_pipe_T,us_per_matrix_overlap_T,bits_ok,gpu,build
#if defined(_MSC_VER) && !defined(__clang__)
#define __attribute__(x)
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "dgeev_eigvals_batched.cuh"
#include "dgeev_eigvals_pipeline.cuh"
#include "generators.hpp"
#include "lapack_cpp/batched_cpu.hpp"
#include "lapack_cpp/dgeev_eigvals.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace lc = lapack_cpp;
namespace lcu = lapack_cpp::cuda;
using Clock = std::chrono::steady_clock;

#define CK(call)                                                                                              \
  do {                                                                                                        \
    cudaError_t e_ = (call);                                                                                  \
    if (e_ != cudaSuccess) {                                                                                  \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, cudaGetErrorString(e_)); \
      std::exit(3);                                                                                           \
    }                                                                                                         \
  } while (0)

static double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }
static double median(std::vector<double> v) {
  if (v.empty()) return NAN;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// ---- DGEEV provider ------------------------------------------------------------------------------------------
// Fortran ABI: every argument by pointer, hidden CHARACTER lengths at the end (porting note 15).
typedef void (*dgeev_t)(const char*, const char*, const int*, double*, const int*, double*, double*, double*, const int*,
                        double*, const int*, double*, const int*, int*, size_t, size_t);
#ifndef FALLBACK_LAPACK_NAME
#define FALLBACK_LAPACK_NAME "reference LAPACK"
#endif
#ifdef FALLBACK_LINK_DGEEV
extern "C" void dgeev_(const char*, const char*, const int*, double*, const int*, double*, double*, double*, const int*, double*,
                       const int*, double*, const int*, int*, size_t, size_t);
#endif
static dgeev_t g_dgeev = nullptr;
static std::string g_lapack = "none";

static bool load_lapack(const std::string& spec) {
  if (spec.empty()) {
#ifdef FALLBACK_LINK_DGEEV
    g_dgeev = &dgeev_;
    g_lapack = "linked dgeev_ (" FALLBACK_LAPACK_NAME ")";
    return true;
#else
    std::fprintf(stderr, "no DGEEV: build with -DFALLBACK_LINK_DGEEV or pass --lapack LIB[:SYMBOL]\n");
    return false;
#endif
  }
  std::string lib = spec, sym = "dgeev_";
  const size_t c = spec.rfind(':');
  if (c != std::string::npos && c > 1) { lib = spec.substr(0, c); sym = spec.substr(c + 1); }  // c > 1: keep "C:" drive letters
#ifdef _WIN32
  _putenv_s("OPENBLAS_NUM_THREADS", "1");
  HMODULE h = LoadLibraryA(lib.c_str());
  if (!h) { std::fprintf(stderr, "cannot load %s (error %lu)\n", lib.c_str(), (unsigned long)GetLastError()); return false; }
  g_dgeev = reinterpret_cast<dgeev_t>(reinterpret_cast<void*>(GetProcAddress(h, sym.c_str())));
#else
  setenv("OPENBLAS_NUM_THREADS", "1", 1);
  void* h = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!h) { std::fprintf(stderr, "cannot load %s: %s\n", lib.c_str(), dlerror()); return false; }
  g_dgeev = reinterpret_cast<dgeev_t>(dlsym(h, sym.c_str()));
#endif
  if (!g_dgeev) { std::fprintf(stderr, "symbol %s not found in %s\n", sym.c_str(), lib.c_str()); return false; }
  g_lapack = lib + ":" + sym;
  return true;
}

struct DgeevWork {
  std::vector<double> a, work;
  int lwork = 0;
  void init(int n) {
    a.resize((size_t)n * n);
    double q = 0, dummy = 0;
    int info = 0, lw = -1, one = 1;
    std::vector<double> r(n), i(n);
    g_dgeev("N", "N", &n, a.data(), &n, r.data(), i.data(), &dummy, &one, &dummy, &one, &q, &lw, &info, 1, 1);
    lwork = std::max((int)q, 4 * n);
    work.resize(lwork);
  }
  int solve(int n, const double* in, double* wr, double* wi) {
    std::memcpy(a.data(), in, (size_t)n * n * sizeof(double));
    int info = 0, one = 1;
    double dummy = 0;
    g_dgeev("N", "N", &n, a.data(), &n, wr, wi, &dummy, &one, &dummy, &one, work.data(), &lwork, &info, 1, 1);
    return info;
  }
};

// Fallback over the listed matrices with `threads` threads; returns seconds. Writes wr/wi/info of those matrices.
static double fallback(int n, const std::vector<double>& input, const std::vector<int>& idx, int cnt, std::vector<double>& wr,
                       std::vector<double>& wi, std::vector<int>& info, std::vector<DgeevWork>& ws, int threads) {
  const auto t0 = Clock::now();
  const size_t nn = (size_t)n * n;
  if (cnt > 0)
    lc::parallel_for_dynamic(cnt, std::max(1, std::min(threads, cnt)), 1, [&](int w, int k) {
      const int m = idx[k];
      info[m] = ws[w].solve(n, &input[nn * m], &wr[(size_t)n * m], &wi[(size_t)n * m]);
    });
  return secs(t0, Clock::now());
}

static bool same_bits(const double* a, const double* b, size_t cnt) { return std::memcmp(a, b, cnt * sizeof(double)) == 0; }

int main(int argc, char** argv) {
  int n = 80, B = 14400, reps = 5, threads = 0, chunks = 8;
  std::string gen = "random", lapack_spec, csv;
  std::vector<double> fractions{0.0, 1e-4, 1e-3, 1e-2};
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); }
      return argv[++i];
    };
    if (a == "--n") n = std::atoi(next().c_str());
    else if (a == "--batch") B = std::atoi(next().c_str());
    else if (a == "--gen") gen = next();
    else if (a == "--reps") reps = std::atoi(next().c_str());
    else if (a == "--threads") threads = std::atoi(next().c_str());
    else if (a == "--chunks") chunks = std::atoi(next().c_str());
    else if (a == "--lapack") lapack_spec = next();
    else if (a == "--csv") csv = next();
    else if (a == "--fractions") {
      fractions.clear();
      std::string s = next();
      for (size_t p = 0; p < s.size();) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        fractions.push_back(std::atof(s.substr(p, q - p).c_str()));
        p = q + 1;
      }
    } else { std::fprintf(stderr, "unknown argument %s (see the header of bench/bench_fallback.cu)\n", a.c_str()); return 2; }
  }
  if (threads <= 0) threads = std::max(1, (int)std::thread::hardware_concurrency());
  reps = std::max(1, reps);
  chunks = std::max(1, chunks);
  if (!load_lapack(lapack_spec)) return 2;

  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  const char* build =
#ifdef BENCH_BITBUILD
      "bit";
#else
      "fma";
#endif
  std::printf("bench_fallback: %s, n=%d, batch=%d, gen=%s, reps=%d, fallback threads=%d (hardware %u), chunks=%d, DGEEV: %s, kernel build %s\n",
              prop.name, n, B, gen.c_str(), reps, threads, std::thread::hardware_concurrency(), chunks, g_lapack.c_str(), build);

  // ---- the hard cases that fail at this order on the CPU port ----
  std::vector<const gen::Family*> hard;
  {
    std::vector<double> work((size_t)lc::dgeev_eigvals_workspace(n)), wr(n), wi(n);
    for (const gen::Family& f : gen::families()) {
      if (f.name.rfind("hard7_", 0) != 0) continue;
      gen::TestMatrix t = f.make(n, 0);
      const int info = lc::dgeev_eigvals(n, t.a.data(), t.lda, wr.data(), wi.data(), work.data());
      std::printf("  %-22s n=%d seed 0: CPU port info = %d%s\n", f.name.c_str(), n, info, info > 0 ? "  (used)" : "");
      if (info > 0) hard.push_back(&f);
    }
  }
  if (hard.empty()) { std::fprintf(stderr, "no hard7 family fails at n = %d\n", n); return 3; }

  // ---- base batch ----
  const gen::Family* base = nullptr;
  const std::string want = gen == "dpr1" ? "dpr1_lin_s1_d1" : gen == "random" ? "random_normal" : gen;
  for (const gen::Family& f : gen::families())
    if (f.name == want) base = &f;
  if (!base) { std::fprintf(stderr, "family %s not found\n", want.c_str()); return 2; }
  const size_t nn = (size_t)n * n;
  std::vector<double> A0(nn * B);
  lc::parallel_for_dynamic(B, std::max(1u, std::thread::hardware_concurrency()), 1, [&](int, int m) {
    const gen::TestMatrix t = base->make(n, (std::uint64_t)m);
    std::copy(t.a.begin(), t.a.begin() + nn, A0.begin() + nn * m);
  });

  std::vector<DgeevWork> ws(threads);
  for (auto& w : ws) w.init(n);

  // device buffers for the kernel-only row
  double *dA, *dwr, *dwi;
  int* dinfo;
  CK(cudaMalloc(&dA, nn * B * sizeof(double)));
  CK(cudaMalloc(&dwr, (size_t)n * B * sizeof(double)));
  CK(cudaMalloc(&dwi, (size_t)n * B * sizeof(double)));
  CK(cudaMalloc(&dinfo, (size_t)B * sizeof(int)));

  for (double frac : fractions) {
    const int k = (int)std::lround(frac * B);
    std::vector<double> A(A0);
    std::vector<int> repl;
    for (int j = 0; j < k; ++j) {
      const int m = (int)(((double)j + 0.5) * B / k);
      const gen::TestMatrix t = hard[j % hard.size()]->make(n, (std::uint64_t)(j / hard.size()));
      std::copy(t.a.begin(), t.a.begin() + nn, A.begin() + nn * m);
      repl.push_back(m);
    }
    std::printf("\n== fraction %g: %d of %d matrices replaced by hard7 cases ==\n", frac, k, B);
    std::fflush(stdout);
    const double NaNv = std::nan("");

    // kernel only
    CK(cudaMemcpy(dA, A.data(), nn * B * sizeof(double), cudaMemcpyHostToDevice));
    std::vector<double> tk;
    for (int r = -1; r < reps; ++r) {
      const auto t0 = Clock::now();
      const int rc = lcu::dgeev_eigvals_batched_device(B, n, dA, n, (std::ptrdiff_t)nn, dwr, dwi, n, dinfo);
      CK(cudaDeviceSynchronize());
      if (rc < 0) { std::fprintf(stderr, "device call failed %d\n", rc); return 3; }
      if (r >= 0) tk.push_back(secs(t0, Clock::now()));
    }

    // gpu_host: plain host interface
    std::vector<double> wr_h((size_t)n * B, NaNv), wi_h(wr_h);
    std::vector<int> info_h(B, 0);
    std::vector<double> th;
    int nfail = 0;
    for (int r = -1; r < reps; ++r) {
      const auto t0 = Clock::now();
      nfail = lcu::dgeev_eigvals_batched(B, n, A.data(), n, (std::ptrdiff_t)nn, wr_h.data(), wi_h.data(), n, info_h.data());
      if (r >= 0) th.push_back(secs(t0, Clock::now()));
      if (nfail < 0) { std::fprintf(stderr, "host call failed %d\n", nfail); return 3; }
    }
    // gpu_pipe: pipelined host interface
    std::vector<double> wr_p((size_t)n * B, NaNv), wi_p(wr_p);
    std::vector<int> info_p(B, 0);
    std::vector<double> tp;
    for (int r = -1; r < reps; ++r) {
      const auto t0 = Clock::now();
      const int rc = lcu::dgeev_eigvals_batched_pipelined(B, n, A.data(), n, (std::ptrdiff_t)nn, wr_p.data(), wi_p.data(), n, info_p.data());
      if (r >= 0) tp.push_back(secs(t0, Clock::now()));
      if (rc < 0) { std::fprintf(stderr, "pipelined call failed %d\n", rc); return 3; }
    }
    // scan
    std::vector<int> idx(B);
    std::vector<double> ts;
    int cnt = 0;
    for (int r = 0; r < reps; ++r) {
      const auto t0 = Clock::now();
      cnt = lcu::failed_indices(B, info_h.data(), idx.data());
      ts.push_back(secs(t0, Clock::now()));
    }
    int replaced_failed = 0;
    for (int m : repl) replaced_failed += info_h[m] > 0;
    // fallback, 1 thread and T threads (outputs into copies so the GPU results stay for the comparison)
    std::vector<double> wr1(wr_h), wi1(wi_h), wrT(wr_h), wiT(wi_h);
    std::vector<int> info1(info_h), infoT(info_h);
    std::vector<double> tf1, tfT;
    for (int r = -1; r < reps; ++r) {
      const double t1 = fallback(n, A, idx, cnt, wr1, wi1, info1, ws, 1);
      const double tT = fallback(n, A, idx, cnt, wrT, wiT, infoT, ws, threads);
      if (r >= 0) { tf1.push_back(t1); tfT.push_back(tT); }
    }
    int still = 0;
    bool bits_ok = true;
    for (int q = 0; q < cnt; ++q) {
      const int m = idx[q];
      still += info1[m] != 0;
      bits_ok = bits_ok && infoT[m] == info1[m] && same_bits(&wr1[(size_t)n * m], &wrT[(size_t)n * m], n) &&
                same_bits(&wi1[(size_t)n * m], &wiT[(size_t)n * m], n);
    }

    // overlap: chunks through the pipelined call on a GPU thread, fallback of finished chunks on this thread
    std::vector<double> wr_o((size_t)n * B, NaNv), wi_o(wr_o);
    std::vector<int> info_o(B, 0);
    std::vector<double> to;
    const int csz = (B + chunks - 1) / chunks;
    for (int r = -1; r < reps; ++r) {
      std::fill(info_o.begin(), info_o.end(), 0);
      std::mutex mu;
      std::condition_variable cv;
      std::deque<int> done;
      bool gpu_err = false;
      const auto t0 = Clock::now();
      std::thread gpu([&]() {
        CK(cudaSetDevice(0));
        for (int c = 0; c * csz < B; ++c) {
          const int lo = c * csz, cnt_c = std::min(csz, B - lo);
          const int rc = lcu::dgeev_eigvals_batched_pipelined(cnt_c, n, A.data() + nn * lo, n, (std::ptrdiff_t)nn, wr_o.data() + (size_t)n * lo,
                                                              wi_o.data() + (size_t)n * lo, n, info_o.data() + lo);
          std::lock_guard<std::mutex> g(mu);
          if (rc < 0) gpu_err = true;
          done.push_back(c);
          cv.notify_one();
        }
      });
      int handled = 0;
      std::vector<int> cidx(csz);
      while (handled * csz < B) {
        int c;
        {
          std::unique_lock<std::mutex> g(mu);
          cv.wait(g, [&] { return !done.empty(); });
          c = done.front();
          done.pop_front();
        }
        const int lo = c * csz, cnt_c = std::min(csz, B - lo);
        const int f = lcu::failed_indices(cnt_c, info_o.data() + lo, cidx.data());
        for (int q = 0; q < f; ++q) cidx[q] += lo;
        fallback(n, A, cidx, f, wr_o, wi_o, info_o, ws, threads);
        ++handled;
      }
      gpu.join();
      if (gpu_err) { std::fprintf(stderr, "pipelined chunk failed\n"); return 3; }
      if (r >= 0) to.push_back(secs(t0, Clock::now()));
    }
    // bit checks: non-failing matrices equal across host / pipelined / overlap; rescued ones equal to the fallback run
    for (int m = 0; m < B && bits_ok; ++m) {
      const size_t o = (size_t)n * m;
      if (info_h[m] == 0)
        bits_ok = info_p[m] == 0 && info_o[m] == 0 && same_bits(&wr_h[o], &wr_p[o], n) && same_bits(&wi_h[o], &wi_p[o], n) &&
                  same_bits(&wr_h[o], &wr_o[o], n) && same_bits(&wi_h[o], &wi_o[o], n);
      else
        bits_ok = info_p[m] == info_h[m] && info_o[m] == info1[m] && same_bits(&wr1[o], &wr_o[o], n) && same_bits(&wi1[o], &wi_o[o], n);
    }

    const double mk = 1e3 * median(tk), mh = 1e3 * median(th), mp = 1e3 * median(tp), msc = 1e3 * median(ts);
    const double mf1 = 1e3 * median(tf1), mfT = 1e3 * median(tfT), mo = 1e3 * median(to);
    std::printf("  failures: %d (replaced %d, of them failing %d); fallback DGEEV info != 0 afterwards: %d; bit checks: %s\n", cnt, k,
                replaced_failed, still, bits_ok ? "OK" : "MISMATCH");
    std::printf("  kernel only           %9.1f ms  (%.2f us/matrix)\n", mk, 1e3 * mk / B);
    std::printf("  GPU host interface    %9.1f ms  (%.2f us/matrix)\n", mh, 1e3 * mh / B);
    std::printf("  GPU pipelined         %9.1f ms  (%.2f us/matrix)\n", mp, 1e3 * mp / B);
    std::printf("  scan failed_indices   %9.3f ms\n", msc);
    std::printf("  fallback, 1 thread    %9.1f ms  (%.1f us per failed matrix)\n", mf1, cnt ? 1e3 * mf1 / cnt : 0.0);
    std::printf("  fallback, %2d threads  %9.1f ms\n", threads, mfT);
    std::printf("  total host+fb(1)      %9.1f ms  (%.2f us/matrix)\n", mh + msc + mf1, 1e3 * (mh + msc + mf1) / B);
    std::printf("  total host+fb(%d)     %9.1f ms  (%.2f us/matrix)\n", threads, mh + msc + mfT, 1e3 * (mh + msc + mfT) / B);
    std::printf("  total pipe+fb(%d)     %9.1f ms  (%.2f us/matrix)\n", threads, mp + msc + mfT, 1e3 * (mp + msc + mfT) / B);
    std::printf("  overlap, %d chunks    %9.1f ms  (%.2f us/matrix)\n", chunks, mo, 1e3 * mo / B);
    std::fflush(stdout);
    if (!csv.empty()) {
      bool exists = false;
      if (std::FILE* t = std::fopen(csv.c_str(), "rb")) { exists = true; std::fclose(t); }
      if (std::FILE* f = std::fopen(csv.c_str(), "ab")) {
        if (!exists)
          std::fprintf(f, "gen,n,batch,fraction,replaced,failed,rescued,still_failing,lapack,threads,chunks,ms_kernel,ms_gpu_host,ms_gpu_pipe,"
                          "ms_scan,ms_fb_1,ms_fb_T,ms_total_host_1,ms_total_host_T,ms_total_pipe_T,ms_overlap_T,us_per_failed_fb_1,"
                          "us_per_matrix_total_pipe_T,us_per_matrix_overlap_T,bits_ok,gpu,build\n");
        std::string lap = g_lapack;
        std::replace(lap.begin(), lap.end(), ',', ';');
        std::fprintf(f, "%s,%d,%d,%g,%d,%d,%d,%d,%s,%d,%d,%.3f,%.3f,%.3f,%.4f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f,%.3f,%.3f,%d,%s,%s\n",
                     gen.c_str(), n, B, frac, k, cnt, cnt - still, still, lap.c_str(), threads, chunks, mk, mh, mp, msc, mf1, mfT,
                     mh + msc + mf1, mh + msc + mfT, mp + msc + mfT, mo, cnt ? 1e3 * mf1 / cnt : 0.0, 1e3 * (mp + msc + mfT) / B,
                     1e3 * mo / B, bits_ok ? 1 : 0, prop.name, build);
        std::fclose(f);
      }
    }
  }
  lcu::pipeline_release_buffers();
  cudaFree(dA); cudaFree(dwr); cudaFree(dwi); cudaFree(dinfo);
  return 0;
}
