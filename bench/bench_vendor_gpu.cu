// bench_vendor_gpu: vendor GPU eigensolvers as reference points next to the batched kernel, on the SAME matrices.
// Every solver computes eigenvalues only (no eigenvectors):
//   ours         dgeev_eigvals_batched_device (kernel only, data resident) and the host API (end to end, pageable)
//   xgeev        cusolverDnXgeev(jobvl = jobvr = CUSOLVER_EIG_MODE_NOVECTOR), one matrix per call, over the whole set,
//                with S = 1, 4, 8, 16 streams; one cuSOLVER handle, params, device and host workspace and stream per lane;
//                matrix m goes to lane m mod S (round robin). Issue mode "threads": one host thread per lane (the calls
//                of different lanes can overlap even if Xgeev synchronises internally); "serial": one host thread
//                issues every call, round robin over the lanes (shows whether Xgeev returns before the GPU is done).
//   syevbatched  cusolverDnXsyevBatched(jobz = CUSOLVER_EIG_MODE_NOVECTOR) on the SYMMETRIC part (A + A^T)/2 of the same
//                matrices, one batched call. A DIFFERENT, easier problem (symmetric, real spectrum): reported only as an
//                upper bound for what a vendor batched eigensolver reaches. Never compare it as a competitor.
//   magma        magma_dgeev(MagmaNoVec, MagmaNoVec, ...) in a loop over the set (host-pointer hybrid CPU+GPU interface),
//                only in a build with -DBENCH_HAVE_MAGMA (scripts/cloud/sar_stages.sh, stage sar_magma).
//
//   bench_vendor_gpu [--ns 32,80,160] [--gens random,dpr1] [--streams 1,4,8,16] [--issue threads,serial]
//                    [--solvers ours,xgeev,syevbatched,magma] [--set-size 1000] [--min-count 32] [--budget 20]
//                    [--ours-batch 14400] [--syev-batch 14400] [--syev-max-gb 1.5] [--reps 3] [--threads T]
//                    [--set NAME:fam:FILE] [--set NAME:vfm:FILE1,FILE2,...] [--no-synthetic] [--csv FILE]
//
// Matrices. Synthetic: families of tests/common/generators.hpp (random = random_normal, dpr1 = dpr1_lin_s1_d1), seeds
// 0..set_size-1 for each order. --set adds a stored set: a DGEEVFAM file (scripts/families/, power-system and combustion
// Jacobians) or VFM1 relocation dumps (data/vf/dump, several files concatenated); all matrices of the set are used.
// The one-matrix-per-call solvers (xgeev, magma) are timed on the first `count` matrices of the set:
//   count = clamp(budget / t_single, min_count, set_size), rounded down to a multiple of 16,
// where t_single is the time of one Xgeev call (S = 1, after a warm-up), so each (set, n) costs about `budget`
// seconds per row; the same count is used for every S and issue mode of that set. The batched solvers (ours,
// syevbatched) run on the set repeated cyclically up to --ours-batch / --syev-batch matrices (ours capped at ~1 GB of
// matrix data as in bench_families, but never below the set size; syev capped at --syev-max-gb). Warm-up first, then the median of --reps passes (Xgeev/MAGMA: --reps-single, default 1).
//
// Accuracy check: every solver's eigenvalues are matched greedily against the CPU port on the same matrix and the largest
// |dlambda| / max|lambda| over the timed matrices is reported (syevbatched: against the CPU port on the symmetric part).
//
// CSV (--csv, appended; header written when the file is new):
//   source,kind,n,set_size,solver,streams,issue,matrices,us_per_matrix,us_min,us_max,reps,info_nonzero,max_err_vs_port,
//   gpu,cuda_runtime,cusolver,magma,build,notes
// us_per_matrix = wall time of the pass / matrices.
#if defined(_MSC_VER) && !defined(__clang__)
#define __attribute__(x)
#endif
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

#include "dgeev_eigvals_batched.cuh"
#include "family_matrices.hpp"
#include "generators.hpp"
#include "lapack_cpp/batched_cpu.hpp"
#include "vf_matrices.hpp"

#ifdef BENCH_HAVE_MAGMA
#include "magma_v2.h"
#endif

// cusolverDnXsyevBatched appeared in CUDA 12.6 Update 2 (cuSOLVER 11.7.1). Define BENCH_NO_SYEVBATCHED to drop it.
#if !defined(BENCH_NO_SYEVBATCHED) && defined(CUSOLVER_VERSION) && CUSOLVER_VERSION >= 11701
#define BENCH_HAVE_SYEVBATCHED 1
#else
#define BENCH_HAVE_SYEVBATCHED 0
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
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
static std::vector<std::string> split(const std::string& s, char c) {
  std::vector<std::string> out;
  size_t a = 0;
  while (a <= s.size()) {
    size_t b = s.find(c, a);
    if (b == std::string::npos) b = s.size();
    if (b > a) out.push_back(s.substr(a, b - a));
    a = b + 1;
  }
  return out;
}
static std::vector<int> split_int(const std::string& s) {
  std::vector<int> v;
  for (const auto& t : split(s, ',')) v.push_back(std::atoi(t.c_str()));
  return v;
}

static const char* build_name() {
#ifdef BENCH_BITBUILD
  return "bit";
#else
  return "fma";
#endif
}

// Largest |dlambda| over a greedy matching, divided by max |lambda| of the reference spectrum (br, bi).
static double spectrum_err(int n, const double* ar, const double* ai, const double* br, const double* bi) {
  std::vector<char> used(n, 0);
  double worst = 0.0, scale = 0.0;
  for (int i = 0; i < n; ++i) scale = std::max(scale, std::hypot(br[i], bi[i]));
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(ar[i]) || !std::isfinite(ai[i])) return INFINITY;
    int bj = -1;
    double bd = INFINITY;
    for (int j = 0; j < n; ++j) {
      if (used[j]) continue;
      const double d = std::hypot(ar[i] - br[j], ai[i] - bi[j]);
      if (d < bd) { bd = d; bj = j; }
    }
    if (bj < 0) return INFINITY;
    used[bj] = 1;
    worst = std::max(worst, bd);
  }
  return scale > 0 ? worst / scale : worst;
}

// ---------------------------------------------------------------------------------------------------------------
struct MatSet {
  std::string name, kind;  // kind: random, dpr1, fam, vfm
  int n = 0, K = 0;
  std::vector<double> a;    // K column-major n x n matrices
  std::vector<double> wr, wi;  // CPU port eigenvalues (reference for the accuracy check)
  std::vector<int> info;
  const double* mat(int m) const { return a.data() + (size_t)m * n * n; }
};

static void cpu_reference(MatSet& s, int threads) {
  std::vector<double> w(s.a);
  s.wr.assign((size_t)s.n * s.K, 0.0);
  s.wi = s.wr;
  s.info.assign(s.K, 0);
  lc::dgeev_eigvals_batched(s.K, s.n, w.data(), s.n, (std::ptrdiff_t)s.n * s.n, s.wr.data(), s.wi.data(), s.n, s.info.data(),
                            threads);
}

static bool make_synthetic(const std::string& gen, int n, int K, MatSet& s) {
  const std::string want = gen == "dpr1" ? "dpr1_lin_s1_d1" : gen == "random" ? "random_normal" : gen;
  const gen::Family* fam = nullptr;
  for (const gen::Family& f : gen::families())
    if (f.name == want) fam = &f;
  if (!fam) { std::fprintf(stderr, "family %s not found\n", want.c_str()); return false; }
  s.name = gen;
  s.kind = gen;
  s.n = n;
  s.K = K;
  const size_t nn = (size_t)n * n;
  s.a.resize(nn * K);
  lc::parallel_for_dynamic(K, std::max(1u, std::thread::hardware_concurrency()), 1, [&](int, int m) {
    const gen::TestMatrix tm = fam->make(n, (std::uint64_t)m);
    std::copy(tm.a.begin(), tm.a.begin() + nn, s.a.begin() + nn * m);
  });
  return true;
}

static bool load_set(const std::string& spec, MatSet& s) {
  const auto parts = split(spec, ':');
  if (parts.size() < 3) { std::fprintf(stderr, "--set NAME:fam|vfm:FILE[,FILE...] expected, got %s\n", spec.c_str()); return false; }
  // FILE may contain ':' (Windows drive letters): everything after the second ':' is the file list
  const size_t p2 = spec.find(':', spec.find(':') + 1);
  const auto files = split(spec.substr(p2 + 1), ',');
  s.name = parts[0];
  s.kind = parts[1];
  if (s.kind == "fam") {
    fam::Batch b;
    if (files.size() != 1 || !fam::load_batch(files[0], b)) return false;
    s.n = b.n;
    s.K = (int)b.batch;
    s.a = std::move(b.a);
    return s.K > 0;
  }
  if (s.kind == "vfm") {
    s.a.clear();
    s.K = 0;
    for (const auto& f : files) {
      vfm::File vf;
      std::string err;
      if (!vfm::load_bin(f, vf, &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return false; }
      if (s.n == 0) s.n = vf.N;
      if (vf.N != s.n) { std::fprintf(stderr, "%s: order %d differs from %d\n", f.c_str(), vf.N, s.n); return false; }
      for (size_t k = 0; k < vf.recs.size(); ++k) {
        const gen::TestMatrix tm = vfm::to_test_matrix(vf.recs[k], vf.N, "vf");
        s.a.insert(s.a.end(), tm.a.begin(), tm.a.begin() + (size_t)s.n * s.n);
        ++s.K;
      }
    }
    return s.K > 0;
  }
  std::fprintf(stderr, "unknown set kind %s (fam or vfm)\n", s.kind.c_str());
  return false;
}

// ---------------------------------------------------------------------------------------------------------------
struct Env {
  std::string gpu, csv, cusolver_ver, magma_ver = "none";
  int cuda_rt = 0;
};

struct Result {
  std::string solver, issue, notes;
  int streams = 0, matrices = 0, reps = 0, info_nz = 0;
  double us = NAN, us_min = NAN, us_max = NAN, err = NAN;
};

static void emit(const Env& env, const MatSet& s, const Result& r) {
  std::printf("  %-12s S=%-2d %-7s %6d matrices  %10.2f us/matrix (min %.2f max %.2f, %d rep%s)  info!=0: %d  max err vs port %.2e  %s\n",
              r.solver.c_str(), r.streams, r.issue.c_str(), r.matrices, r.us, r.us_min, r.us_max, r.reps, r.reps == 1 ? "" : "s",
              r.info_nz, r.err, r.notes.c_str());
  std::fflush(stdout);
  if (env.csv.empty()) return;
  bool exists = false;
  if (std::FILE* t = std::fopen(env.csv.c_str(), "rb")) { exists = true; std::fclose(t); }
  std::FILE* f = std::fopen(env.csv.c_str(), "ab");
  if (!f) { std::perror("csv"); return; }
  if (!exists)
    std::fprintf(f, "source,kind,n,set_size,solver,streams,issue,matrices,us_per_matrix,us_min,us_max,reps,info_nonzero,max_err_vs_port,"
                    "gpu,cuda_runtime,cusolver,magma,build,notes\n");
  std::fprintf(f, "%s,%s,%d,%d,%s,%d,%s,%d,%.3f,%.3f,%.3f,%d,%d,%.3e,%s,%d,%s,%s,%s,%s\n", s.name.c_str(), s.kind.c_str(), s.n, s.K,
               r.solver.c_str(), r.streams, r.issue.c_str(), r.matrices, r.us, r.us_min, r.us_max, r.reps, r.info_nz, r.err,
               env.gpu.c_str(), env.cuda_rt, env.cusolver_ver.c_str(), env.magma_ver.c_str(), build_name(), r.notes.c_str());
  std::fclose(f);
}

// ---------------------------------------------------------------------------------------------------------------
// ours: kernel only (device API, data resident) and host API (end to end, pageable), on the set repeated to B matrices.
static void run_ours(const Env& env, const MatSet& s, int B, int reps) {
  const size_t nn = (size_t)s.n * s.n;
  // at most ~1 GB of matrix data (as bench_families), but never fewer than the set itself
  B = std::min(B, std::max(s.K, (int)std::max(1000.0, 1.0e9 / (8.0 * (double)nn))));
  std::vector<double> T(nn * B);
  for (int m = 0; m < B; ++m) std::memcpy(&T[nn * m], s.mat(m % s.K), nn * sizeof(double));
  double *dA, *dwr, *dwi;
  int* dinfo;
  CK(cudaMalloc(&dA, T.size() * sizeof(double)));
  CK(cudaMalloc(&dwr, (size_t)s.n * B * sizeof(double)));
  CK(cudaMalloc(&dwi, (size_t)s.n * B * sizeof(double)));
  CK(cudaMalloc(&dinfo, (size_t)B * sizeof(int)));
  CK(cudaMemcpy(dA, T.data(), T.size() * sizeof(double), cudaMemcpyHostToDevice));
  std::vector<double> tk;
  for (int r = -1; r < reps; ++r) {
    const auto t0 = Clock::now();
    const int rc = lcu::dgeev_eigvals_batched_device(B, s.n, dA, s.n, (std::ptrdiff_t)nn, dwr, dwi, s.n, dinfo);
    CK(cudaDeviceSynchronize());
    if (rc < 0) { std::fprintf(stderr, "ours: device call failed %d\n", rc); std::exit(3); }
    if (r >= 0) tk.push_back(secs(t0, Clock::now()));
  }
  std::vector<double> wr((size_t)s.n * B), wi(wr);
  std::vector<int> info(B);
  CK(cudaMemcpy(wr.data(), dwr, wr.size() * sizeof(double), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(wi.data(), dwi, wi.size() * sizeof(double), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(info.data(), dinfo, info.size() * sizeof(int), cudaMemcpyDeviceToHost));
  cudaFree(dA); cudaFree(dwr); cudaFree(dwi); cudaFree(dinfo);
  Result r;
  r.solver = "ours_kernel";
  r.issue = "batched";
  r.streams = 1;
  r.matrices = B;
  r.reps = reps;
  r.us = 1e6 * median(tk) / B;
  r.us_min = 1e6 * *std::min_element(tk.begin(), tk.end()) / B;
  r.us_max = 1e6 * *std::max_element(tk.begin(), tk.end()) / B;
  r.err = 0;
  for (int m = 0; m < B; ++m) {
    r.info_nz += info[m] != 0;
    const int q = m % s.K;
    if (info[m] == 0 && s.info[q] == 0)
      r.err = std::max(r.err, spectrum_err(s.n, &wr[(size_t)m * s.n], &wi[(size_t)m * s.n], &s.wr[(size_t)q * s.n], &s.wi[(size_t)q * s.n]));
  }
  r.notes = "set repeated cyclically; data resident";
  emit(env, s, r);
  // host API, end to end, pageable host memory
  std::vector<double> te;
  for (int k = -1; k < reps; ++k) {
    const auto t0 = Clock::now();
    const int rc = lcu::dgeev_eigvals_batched(B, s.n, T.data(), s.n, (std::ptrdiff_t)nn, wr.data(), wi.data(), s.n, info.data());
    if (rc < 0) { std::fprintf(stderr, "ours: host call failed %d\n", rc); std::exit(3); }
    if (k >= 0) te.push_back(secs(t0, Clock::now()));
  }
  r.solver = "ours_e2e";
  r.us = 1e6 * median(te) / B;
  r.us_min = 1e6 * *std::min_element(te.begin(), te.end()) / B;
  r.us_max = 1e6 * *std::max_element(te.begin(), te.end()) / B;
  r.notes = "set repeated cyclically; host API pageable";
  emit(env, s, r);
}

// ---------------------------------------------------------------------------------------------------------------
// cusolverDnXgeev, values only, one matrix per call. One Lane per stream.
#define CS(call)                                                                                     \
  do {                                                                                               \
    cusolverStatus_t s_ = (call);                                                                    \
    if (s_ != CUSOLVER_STATUS_SUCCESS) {                                                             \
      std::fprintf(stderr, "cuSOLVER error %d in %s at %s:%d\n", (int)s_, #call, __FILE__, __LINE__); \
      return false;                                                                                  \
    }                                                                                                \
  } while (0)

struct Lane {
  cudaStream_t stream = nullptr;
  cusolverDnHandle_t h = nullptr;
  cusolverDnParams_t params = nullptr;
  double* d_a = nullptr;  // working copy of one matrix (Xgeev overwrites A)
  void* d_buf = nullptr;
  std::vector<char> h_buf;
  size_t wdev = 0, whost = 0;
  bool init(int n, cuDoubleComplex* some_w) {
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CS(cusolverDnCreate(&h));
    CS(cusolverDnSetStream(h, stream));
    CS(cusolverDnCreateParams(&params));
    CK(cudaMalloc(&d_a, (size_t)n * n * sizeof(double)));
    CS(cusolverDnXgeev_bufferSize(h, params, CUSOLVER_EIG_MODE_NOVECTOR, CUSOLVER_EIG_MODE_NOVECTOR, n, CUDA_R_64F, d_a, n,
                                  CUDA_C_64F, some_w, CUDA_R_64F, nullptr, 1, CUDA_R_64F, nullptr, 1, CUDA_R_64F, &wdev, &whost));
    CK(cudaMalloc(&d_buf, wdev ? wdev : 1));
    h_buf.assign(whost ? whost : 1, 0);
    return true;
  }
  // matrix m of the device set d_set into W[m], info[m]; asynchronous on `stream` (Xgeev may synchronise internally)
  bool solve(int n, const double* d_set, int m, cuDoubleComplex* d_w, int* d_info) {
    const size_t nn = (size_t)n * n;
    CK(cudaMemcpyAsync(d_a, d_set + nn * m, nn * sizeof(double), cudaMemcpyDeviceToDevice, stream));
    // jobvl = jobvr = NOVECTOR: eigenvalues only (VL, VR not referenced)
    CS(cusolverDnXgeev(h, params, CUSOLVER_EIG_MODE_NOVECTOR, CUSOLVER_EIG_MODE_NOVECTOR, n, CUDA_R_64F, d_a, n, CUDA_C_64F,
                       d_w + (size_t)n * m, CUDA_R_64F, nullptr, 1, CUDA_R_64F, nullptr, 1, CUDA_R_64F, d_buf, wdev,
                       h_buf.data(), whost, d_info + m));
    return true;
  }
  void destroy() {
    if (stream) cudaStreamSynchronize(stream);
    cudaFree(d_a); cudaFree(d_buf);
    if (params) cusolverDnDestroyParams(params);
    if (h) cusolverDnDestroy(h);
    if (stream) cudaStreamDestroy(stream);
    d_a = nullptr; d_buf = nullptr; params = nullptr; h = nullptr; stream = nullptr;
  }
};

struct DevSet {
  double* a = nullptr;
  cuDoubleComplex* w = nullptr;
  int* info = nullptr;
  int n = 0, K = 0;
  void upload(const MatSet& s, int K_) {
    n = s.n; K = K_;
    CK(cudaMalloc(&a, (size_t)n * n * K * sizeof(double)));
    CK(cudaMalloc(&w, (size_t)n * K * sizeof(cuDoubleComplex)));
    CK(cudaMalloc(&info, (size_t)K * sizeof(int)));
    CK(cudaMemcpy(a, s.a.data(), (size_t)n * n * K * sizeof(double), cudaMemcpyHostToDevice));
  }
  void clear_out() const {
    CK(cudaMemset(w, 0xff, (size_t)n * K * sizeof(cuDoubleComplex)));  // NaN pattern: unwritten entries fail the check
    CK(cudaMemset(info, 0, (size_t)K * sizeof(int)));
  }
  void free_() { cudaFree(a); cudaFree(w); cudaFree(info); a = nullptr; w = nullptr; info = nullptr; }
};

// accuracy of W[0..count) against the CPU port
static void check_w(const MatSet& s, const DevSet& d, int count, Result& r) {
  std::vector<cuDoubleComplex> w((size_t)s.n * count);
  std::vector<int> info(count);
  CK(cudaMemcpy(w.data(), d.w, w.size() * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(info.data(), d.info, info.size() * sizeof(int), cudaMemcpyDeviceToHost));
  std::vector<double> wr(s.n), wi(s.n);
  r.info_nz = 0;
  r.err = 0;
  for (int m = 0; m < count; ++m) {
    r.info_nz += info[m] != 0;
    for (int i = 0; i < s.n; ++i) { wr[i] = w[(size_t)m * s.n + i].x; wi[i] = w[(size_t)m * s.n + i].y; }
    if (info[m] == 0 && s.info[m] == 0)
      r.err = std::max(r.err, spectrum_err(s.n, wr.data(), wi.data(), &s.wr[(size_t)m * s.n], &s.wi[(size_t)m * s.n]));
  }
}

// One pass over matrices [0, count) with S lanes. threads: one host thread per lane. Returns seconds, < 0 on error.
static double xgeev_pass(std::vector<Lane>& lanes, int S, bool threads, const DevSet& d, int count) {
  std::atomic<bool> ok{true};
  const auto t0 = Clock::now();
  if (threads) {
    std::vector<std::thread> th;
    for (int l = 0; l < S; ++l)
      th.emplace_back([&, l]() {
        CK(cudaSetDevice(0));
        for (int m = l; m < count && ok; m += S)
          if (!lanes[l].solve(d.n, d.a, m, d.w, d.info)) ok = false;
        CK(cudaStreamSynchronize(lanes[l].stream));
      });
    for (auto& t : th) t.join();
  } else {
    for (int m = 0; m < count && ok; ++m)
      if (!lanes[m % S].solve(d.n, d.a, m, d.w, d.info)) ok = false;
    for (int l = 0; l < S; ++l) CK(cudaStreamSynchronize(lanes[l].stream));
  }
  const double t = secs(t0, Clock::now());
  return ok ? t : -1.0;
}

// Time of a single Xgeev call (after a warm-up), for sizing the pass.
static double xgeev_single(const MatSet& s, const DevSet& d) {
  std::vector<Lane> one(1);
  if (!one[0].init(s.n, d.w)) return -1;
  const int m = std::min(4, d.K);
  xgeev_pass(one, 1, false, d, 1);  // warm-up
  const double t = xgeev_pass(one, 1, false, d, m);
  one[0].destroy();
  return t < 0 ? t : t / m;
}

static int choose_count(double t_single, double budget, int min_count, int K) {
  int c = t_single > 0 ? (int)std::floor(budget / t_single) : min_count;
  c = std::max(min_count, std::min(c, K));
  if (c >= 16) c -= c % 16;
  return std::max(1, std::min(c, K));
}

static void run_xgeev(const Env& env, const MatSet& s, const DevSet& d, int count, const std::vector<int>& streams,
                      const std::vector<std::string>& issues, int reps) {
  for (const std::string& issue : issues) {
    for (int S : streams) {
      if (S < 1) continue;
      if (issue == "serial" && S == 1 && std::find(issues.begin(), issues.end(), "threads") != issues.end()) continue;  // same as threads, S = 1
      std::vector<Lane> lanes(S);
      bool ok = true;
      for (int l = 0; l < S && ok; ++l) ok = lanes[l].init(s.n, d.w);
      if (!ok) { std::printf("  xgeev S=%d: setup failed\n", S); for (auto& l : lanes) l.destroy(); continue; }
      // warm-up: one call per lane
      for (int l = 0; l < S && ok; ++l) ok = lanes[l].solve(d.n, d.a, l % d.K, d.w, d.info);
      for (int l = 0; l < S; ++l) CK(cudaStreamSynchronize(lanes[l].stream));
      std::vector<double> ts;
      for (int r = 0; r < reps && ok; ++r) {
        d.clear_out();
        CK(cudaDeviceSynchronize());
        const double t = xgeev_pass(lanes, S, issue == "threads", d, count);
        if (t < 0) ok = false; else ts.push_back(t);
      }
      Result res;
      res.solver = "xgeev";
      res.issue = issue;
      res.streams = S;
      res.matrices = count;
      res.reps = (int)ts.size();
      if (ok && !ts.empty()) {
        res.us = 1e6 * median(ts) / count;
        res.us_min = 1e6 * *std::min_element(ts.begin(), ts.end()) / count;
        res.us_max = 1e6 * *std::max_element(ts.begin(), ts.end()) / count;
        check_w(s, d, count, res);
      }
      res.notes = std::string("NOVECTOR; one handle+workspace+stream per lane; round robin; ") +
                  (issue == "threads" ? "one host thread per lane" : "one host thread for all lanes");
      if (!ok) res.notes += "; FAILED";
      emit(env, s, res);
      for (auto& l : lanes) l.destroy();
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
static void run_syevbatched(const Env& env, const MatSet& s, int Breq, double max_gb, int reps, int threads) {
#if BENCH_HAVE_SYEVBATCHED
  const size_t nn = (size_t)s.n * s.n;
  int B = Breq;
  const double cap = max_gb * 1e9 / (8.0 * nn);
  if (B > cap) B = std::max(1, (int)cap);
  // symmetric part of each matrix of the set, repeated cyclically
  std::vector<double> S(nn * B);
  for (int m = 0; m < B; ++m) {
    const double* a = s.mat(m % s.K);
    double* o = &S[nn * m];
    for (int j = 0; j < s.n; ++j)
      for (int i = 0; i < s.n; ++i) o[i + (size_t)j * s.n] = 0.5 * (a[i + (size_t)j * s.n] + a[j + (size_t)i * s.n]);
  }
  Result res;
  res.solver = "syevbatched";
  res.issue = "batched";
  res.streams = 1;
  res.matrices = B;
  res.notes = "SYMMETRIC part (A+A^T)/2: different problem; upper bound only; jobz=NOVECTOR";
  cusolverDnHandle_t h = nullptr;
  cusolverDnParams_t params = nullptr;
  double *dS, *dWork, *dW;
  int* dinfo;
  CK(cudaMalloc(&dS, S.size() * sizeof(double)));
  CK(cudaMalloc(&dWork, S.size() * sizeof(double)));
  CK(cudaMalloc(&dW, (size_t)s.n * B * sizeof(double)));
  CK(cudaMalloc(&dinfo, (size_t)B * sizeof(int)));
  CK(cudaMemcpy(dS, S.data(), S.size() * sizeof(double), cudaMemcpyHostToDevice));
  bool ok = cusolverDnCreate(&h) == CUSOLVER_STATUS_SUCCESS && cusolverDnCreateParams(&params) == CUSOLVER_STATUS_SUCCESS;
  size_t wdev = 0, whost = 0;
  cusolverStatus_t st = CUSOLVER_STATUS_SUCCESS;
  if (ok) {
    st = cusolverDnXsyevBatched_bufferSize(h, params, CUSOLVER_EIG_MODE_NOVECTOR, CUBLAS_FILL_MODE_LOWER, s.n, CUDA_R_64F, dWork, s.n,
                                           CUDA_R_64F, dW, CUDA_R_64F, &wdev, &whost, B);
    ok = st == CUSOLVER_STATUS_SUCCESS;
  }
  void* d_buf = nullptr;
  std::vector<char> h_buf;
  std::vector<double> ts;
  if (ok) {
    CK(cudaMalloc(&d_buf, wdev ? wdev : 1));
    h_buf.assign(whost ? whost : 1, 0);
    for (int r = -1; r < reps && ok; ++r) {
      CK(cudaMemcpy(dWork, dS, S.size() * sizeof(double), cudaMemcpyDeviceToDevice));  // A is destroyed by the call
      CK(cudaDeviceSynchronize());
      const auto t0 = Clock::now();
      st = cusolverDnXsyevBatched(h, params, CUSOLVER_EIG_MODE_NOVECTOR, CUBLAS_FILL_MODE_LOWER, s.n, CUDA_R_64F, dWork, s.n, CUDA_R_64F,
                                  dW, CUDA_R_64F, d_buf, wdev, h_buf.data(), whost, dinfo, B);
      CK(cudaDeviceSynchronize());
      ok = st == CUSOLVER_STATUS_SUCCESS;
      if (ok && r >= 0) ts.push_back(secs(t0, Clock::now()));
    }
  }
  if (ok && !ts.empty()) {
    res.reps = (int)ts.size();
    res.us = 1e6 * median(ts) / B;
    res.us_min = 1e6 * *std::min_element(ts.begin(), ts.end()) / B;
    res.us_max = 1e6 * *std::max_element(ts.begin(), ts.end()) / B;
    // check the first min(K, 64) matrices against the CPU port on the symmetric matrix (real spectrum)
    const int chk = std::min(std::min(s.K, B), 64);
    std::vector<double> W((size_t)s.n * chk), Sc(S.begin(), S.begin() + nn * chk), cr((size_t)s.n * chk), ci(cr);
    std::vector<int> info(B), cinfo(chk);
    CK(cudaMemcpy(W.data(), dW, W.size() * sizeof(double), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(info.data(), dinfo, info.size() * sizeof(int), cudaMemcpyDeviceToHost));
    lc::dgeev_eigvals_batched(chk, s.n, Sc.data(), s.n, (std::ptrdiff_t)nn, cr.data(), ci.data(), s.n, cinfo.data(), threads);
    std::vector<double> zero(s.n, 0.0);
    res.err = 0;
    for (int m = 0; m < B; ++m) res.info_nz += info[m] != 0;
    for (int m = 0; m < chk; ++m)
      if (info[m] == 0 && cinfo[m] == 0)
        res.err = std::max(res.err, spectrum_err(s.n, &W[(size_t)m * s.n], zero.data(), &cr[(size_t)m * s.n], &ci[(size_t)m * s.n]));
    res.notes += "; err checked on the first " + std::to_string(chk) + " matrices";
  } else {
    res.notes += "; FAILED (cuSOLVER status " + std::to_string((int)st) + ")";
  }
  emit(env, s, res);
  cudaFree(d_buf); cudaFree(dS); cudaFree(dWork); cudaFree(dW); cudaFree(dinfo);
  if (params) cusolverDnDestroyParams(params);
  if (h) cusolverDnDestroy(h);
#else
  (void)Breq; (void)max_gb; (void)reps; (void)threads;
  Result res;
  res.solver = "syevbatched";
  res.issue = "batched";
  res.notes = "not available in this cuSOLVER (needs CUDA >= 12.6 Update 2)";
  emit(env, s, res);
#endif
}

// ---------------------------------------------------------------------------------------------------------------
#ifdef BENCH_HAVE_MAGMA
// magma_dgeev (values only) in a loop over matrices [0, count); host pointers (MAGMA's hybrid CPU+GPU interface).
static void run_magma(const Env& env, const MatSet& s, int count_req, double budget, int min_count, int reps) {
  const int n = s.n;
  const size_t nn = (size_t)n * n;
  std::vector<double> A(nn), wr(n), wi(n), allr((size_t)n * s.K, NAN), alli(allr);
  std::vector<int> infos(s.K, 0);
  magma_int_t info = 0, lwork = -1;
  double wq = 0;
  double dummy = 0;
  // workspace query
  magma_dgeev(MagmaNoVec, MagmaNoVec, n, A.data(), n, wr.data(), wi.data(), &dummy, 1, &dummy, 1, &wq, lwork, &info);
  lwork = (magma_int_t)wq;
  if (lwork < 1) lwork = 1;
  std::vector<double> work((size_t)lwork);
  auto one = [&](int m) {
    std::memcpy(A.data(), s.mat(m), nn * sizeof(double));
    magma_dgeev(MagmaNoVec, MagmaNoVec, n, A.data(), n, &allr[(size_t)m * n], &alli[(size_t)m * n], &dummy, 1, &dummy, 1, work.data(),
                lwork, &info);
    infos[m] = (int)info;
  };
  one(0);  // warm-up
  auto t0 = Clock::now();
  const int probe = std::min(4, s.K);
  for (int m = 0; m < probe; ++m) one(m);
  const double t_single = secs(t0, Clock::now()) / probe;
  const int count = count_req > 0 ? std::min(count_req, s.K) : choose_count(t_single, budget, min_count, s.K);
  std::vector<double> ts;
  for (int r = 0; r < reps; ++r) {
    t0 = Clock::now();
    for (int m = 0; m < count; ++m) one(m);
    ts.push_back(secs(t0, Clock::now()));
  }
  Result res;
  res.solver = "magma_dgeev";
  res.issue = "loop";
  res.streams = 1;
  res.matrices = count;
  res.reps = reps;
  res.us = 1e6 * median(ts) / count;
  res.us_min = 1e6 * *std::min_element(ts.begin(), ts.end()) / count;
  res.us_max = 1e6 * *std::max_element(ts.begin(), ts.end()) / count;
  res.err = 0;
  for (int m = 0; m < count; ++m) {
    res.info_nz += infos[m] != 0;
    if (infos[m] == 0 && s.info[m] == 0)
      res.err = std::max(res.err, spectrum_err(n, &allr[(size_t)m * n], &alli[(size_t)m * n], &s.wr[(size_t)m * n], &s.wi[(size_t)m * n]));
  }
  res.notes = "MagmaNoVec; host pointers; one host thread; lwork=" + std::to_string((long long)lwork);
  emit(env, s, res);
}
#endif

// ---------------------------------------------------------------------------------------------------------------
int main(int argc, char** argv) {
  std::vector<int> ns{32, 80, 160}, streams{1, 4, 8, 16};
  std::vector<std::string> gens{"random", "dpr1"}, issues{"threads", "serial"}, solvers{"ours", "xgeev", "syevbatched", "magma"}, sets;
  int set_size = 1000, min_count = 32, ours_batch = 14400, syev_batch = 14400, reps = 3, reps_single = 1, cpu_threads = 0, fixed_count = 0;
  double budget = 20.0, syev_max_gb = 1.5;
  bool synthetic = true;
  Env env;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); }
      return argv[++i];
    };
    if (a == "--ns") ns = split_int(next());
    else if (a == "--gens") gens = split(next(), ',');
    else if (a == "--streams") streams = split_int(next());
    else if (a == "--issue") issues = split(next(), ',');
    else if (a == "--solvers") solvers = split(next(), ',');
    else if (a == "--set-size") set_size = std::atoi(next().c_str());
    else if (a == "--min-count") min_count = std::atoi(next().c_str());
    else if (a == "--count") fixed_count = std::atoi(next().c_str());
    else if (a == "--budget") budget = std::atof(next().c_str());
    else if (a == "--ours-batch") ours_batch = std::atoi(next().c_str());
    else if (a == "--syev-batch") syev_batch = std::atoi(next().c_str());
    else if (a == "--syev-max-gb") syev_max_gb = std::atof(next().c_str());
    else if (a == "--reps") reps = std::atoi(next().c_str());
    else if (a == "--reps-single") reps_single = std::atoi(next().c_str());
    else if (a == "--threads") cpu_threads = std::atoi(next().c_str());
    else if (a == "--set") sets.push_back(next());
    else if (a == "--no-synthetic") synthetic = false;
    else if (a == "--csv") env.csv = next();
    else { std::fprintf(stderr, "unknown argument %s (see the header of bench/bench_vendor_gpu.cu)\n", a.c_str()); return 2; }
  }
  if (cpu_threads <= 0) cpu_threads = std::max(1, (int)std::thread::hardware_concurrency());
  reps = std::max(1, reps);
  reps_single = std::max(1, reps_single);
  auto want = [&](const char* s) { return std::find(solvers.begin(), solvers.end(), std::string(s)) != solvers.end(); };

  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  int drv = 0, cs_major = 0, cs_minor = 0, cs_patch = 0;
  cudaRuntimeGetVersion(&env.cuda_rt);
  cudaDriverGetVersion(&drv);
  cusolverGetProperty(MAJOR_VERSION, &cs_major);
  cusolverGetProperty(MINOR_VERSION, &cs_minor);
  cusolverGetProperty(PATCH_LEVEL, &cs_patch);
  env.gpu = prop.name;
  env.cusolver_ver = std::to_string(cs_major) + "." + std::to_string(cs_minor) + "." + std::to_string(cs_patch);
#ifdef BENCH_HAVE_MAGMA
  magma_init();
  {
    magma_int_t ma = 0, mi = 0, mc = 0;
    magma_version(&ma, &mi, &mc);
    env.magma_ver = std::to_string((int)ma) + "." + std::to_string((int)mi) + "." + std::to_string((int)mc);
  }
#endif
  std::printf("bench_vendor_gpu: %s (sm_%d%d, %d SMs), CUDA runtime %d, driver %d, cuSOLVER %s, MAGMA %s; kernel build %s; "
              "dgeev_eigvals_max_n (shared path) = %d; host threads %d\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount, env.cuda_rt, drv, env.cusolver_ver.c_str(), env.magma_ver.c_str(),
              build_name(), lcu::dgeev_eigvals_max_n(), cpu_threads);
  std::printf("all solvers eigenvalues only: Xgeev jobvl=jobvr=CUSOLVER_EIG_MODE_NOVECTOR; XsyevBatched jobz=NOVECTOR (symmetric part, "
              "upper bound only); magma_dgeev(MagmaNoVec, MagmaNoVec)\n");
  if (!BENCH_HAVE_SYEVBATCHED) std::printf("(cusolverDnXsyevBatched not available in this build)\n");
#ifndef BENCH_HAVE_MAGMA
  if (want("magma")) std::printf("(MAGMA rows: not in this build; build with -DBENCH_HAVE_MAGMA)\n");
#endif

  auto run_set = [&](MatSet& s) {
    std::printf("\n== %s (%s), n = %d, %d matrices in the set ==\n", s.name.c_str(), s.kind.c_str(), s.n, s.K);
    std::fflush(stdout);
    cpu_reference(s, cpu_threads);
    int cpu_fail = 0;
    for (int m = 0; m < s.K; ++m) cpu_fail += s.info[m] != 0;
    if (cpu_fail) std::printf("  (CPU port: info != 0 on %d matrices; they are left out of the accuracy check)\n", cpu_fail);
    if (want("ours")) run_ours(env, s, std::max(ours_batch, s.K), reps);
    if (want("xgeev")) {
      DevSet d;
      d.upload(s, s.K);
      d.clear_out();
      const double t1 = xgeev_single(s, d);
      const int count = fixed_count > 0 ? std::min(fixed_count, s.K) : choose_count(t1, budget, min_count, s.K);
      std::printf("  xgeev: single call %.1f us; timing %d matrices per pass (budget %.0f s)\n", 1e6 * t1, count, budget);
      run_xgeev(env, s, d, count, streams, issues, reps_single);
      d.free_();
    }
    if (want("syevbatched")) run_syevbatched(env, s, std::max(syev_batch, s.K), syev_max_gb, reps, cpu_threads);
#ifdef BENCH_HAVE_MAGMA
    if (want("magma")) run_magma(env, s, fixed_count, budget, min_count, reps_single);
#endif
  };

  if (synthetic)
    for (const std::string& g : gens)
      for (int n : ns) {
        MatSet s;
        if (!make_synthetic(g, n, set_size, s)) return 2;
        run_set(s);
      }
  for (const std::string& spec : sets) {
    MatSet s;
    if (!load_set(spec, s)) { std::fprintf(stderr, "skipping set %s\n", spec.c_str()); continue; }
    run_set(s);
  }
#ifdef BENCH_HAVE_MAGMA
  magma_finalize();
#endif
  return 0;
}
