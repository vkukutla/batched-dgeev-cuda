// bench_families: the batched kernels on matrix families from other fields (power-system small-signal stability,
// GRI-Mech 3.0 chemical Jacobians) and on MPSolve's secular test files. Generators: scripts/families/.
//
// Dense mode (family .bin written by scripts/families/gen_*.py; loader tests/common/family_matrices.hpp):
//   bench_families --dense FILE.bin [--ref FILE.ref] [--name TAG] [--timing-batch B] [--reps 5] [--csv FILE]
//                  [--eig FILE] [--cpu-threads T]
//   * GPU host API on all matrices of the file; compares, bit for bit, with (a) the CPU port compiled in this
//     binary (MSVC /fp:strict), (b) the MinGW port and (c) reference DGEEV from FILE.ref (written by
//     bench/families_ref.cpp). Bit identity with DGEEV is expected for n <= 75; above that DGEEV switches to DLAQR0
//     and the largest matched eigenvalue difference (relative to max |lambda| of the matrix) is reported instead.
//   * info histogram (0 converged; >0 DLAHQR failure; -4 non-finite input).
//   * timing on B matrices (the file's matrices repeated cyclically up to B; default max(file, 14400)):
//     kernel only (data on device), end to end with pinned host memory, and the CPU port on all threads.
//   * --eig writes the GPU eigenvalues for scripts/families/backward_error.py.
// Secular mode:
//   bench_families --secular FILE.sec [--ref FILE.ref.csv] [--batch 1000] [--reps 5] [--csv FILE] [--max-sweeps 16]
//                  [--mps FILE.mps.csv] [--cpu-ea] [--roots-csv FILE]
//   --mps: MPSolve zeros and inclusion radii; --cpu-ea: also the single-thread CPU build of the EA code (bench/ea_cpu.hpp).
//   EA kernel with certificate on the instance repeated --batch times: status, sweeps, certified bound, error against the
//   50-digit reference, kernel time; for real instances also the dense kernel on diag(p) - 1 r^T / D.
// Build: scripts/build.ps1 bench_families (the --fmad=false build is the bit-identical one; the header says which ran).
#if defined(_MSC_VER) && !defined(__clang__)
#define __attribute__(x)
#endif
#include <algorithm>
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

#include "dgeev_eigvals_batched.cuh"
#include "dpr1_eigvals_ea.cuh"
#include "ea_cpu.hpp"
#include "ea_cpu.hpp"
#include "family_matrices.hpp"
#include "lapack_cpp/batched_cpu.hpp"

namespace lcu = lapack_cpp::cuda;
using Clock = std::chrono::steady_clock;

#define CK(call)                                                                      \
  do {                                                                                \
    cudaError_t e_ = (call);                                                          \
    if (e_ != cudaSuccess) {                                                          \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, \
                   cudaGetErrorString(e_));                                           \
      std::exit(3);                                                                   \
    }                                                                                 \
  } while (0)

static double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }
static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
static const char* build_name() {
#ifdef BENCH_BITBUILD
  return "bit (--fmad=false)";
#else
  return "fma (default)";
#endif
}

// Largest distance between two spectra of one matrix matched greedily, divided by max |lambda| of the first.
static double spectrum_diff(int n, const double* ar, const double* ai, const double* br, const double* bi) {
  std::vector<char> used(n, 0);
  double worst = 0.0, scale = 0.0;
  for (int i = 0; i < n; ++i) scale = std::max(scale, std::hypot(ar[i], ai[i]));
  for (int i = 0; i < n; ++i) {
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

static std::string arg_after(int argc, char** argv, int& i) {
  if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", argv[i]); std::exit(2); }
  return argv[++i];
}

static void append_csv(const std::string& path, const std::string& header, const std::string& row) {
  if (path.empty()) return;
  bool exists = false;
  if (std::FILE* t = std::fopen(path.c_str(), "rb")) { exists = true; std::fclose(t); }
  std::FILE* f = std::fopen(path.c_str(), "ab");
  if (!f) { std::perror("csv"); return; }
  if (!exists) std::fprintf(f, "%s\n", header.c_str());
  std::fprintf(f, "%s\n", row.c_str());
  std::fclose(f);
}

// ---------------------------------------------------------------------------------------------------------------
static int run_dense(const std::string& path, const std::string& ref_path, const std::string& name_in, int timing_batch,
                     int reps, const std::string& csv, const std::string& eig_path, int cpu_threads) {
  fam::Batch b;
  if (!fam::load_batch(path, b)) return 2;
  const int n = b.n, K = static_cast<int>(b.batch);
  const std::string name = name_in.empty() ? path : name_in;
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  std::printf("bench_families dense: %s, n=%d, %d matrices; GPU %s; kernel build: %s\n", name.c_str(), n, K, prop.name, build_name());
  const size_t nn = static_cast<size_t>(n) * n;

  // ---- GPU on the file's matrices (host API) ----
  std::vector<double> A(b.a), gwr(static_cast<size_t>(n) * K, -7777.0), gwi(static_cast<size_t>(n) * K, -7777.0);
  std::vector<int> ginfo(K, 0);
  const int nfail_gpu = lcu::dgeev_eigvals_batched(K, n, A.data(), n, static_cast<std::ptrdiff_t>(nn), gwr.data(), gwi.data(), n,
                                                    ginfo.data());
  if (nfail_gpu < 0) { std::fprintf(stderr, "GPU call failed: %d\n", nfail_gpu); return 3; }

  // ---- CPU port in this binary ----
  std::vector<double> C(b.a), cwr(static_cast<size_t>(n) * K, -7777.0), cwi(static_cast<size_t>(n) * K, -7777.0);
  std::vector<int> cinfo(K, 0);
  lapack_cpp::dgeev_eigvals_batched(K, n, C.data(), n, static_cast<std::ptrdiff_t>(nn), cwr.data(), cwi.data(), n, cinfo.data(), cpu_threads);

  auto same = [&](const double* x, const double* y, size_t cnt) { return std::memcmp(x, y, cnt * sizeof(double)) == 0; };
  long bit_host = 0, info_nz = 0;
  std::vector<int> hist_keys;
  std::vector<long> hist_cnt;
  for (int m = 0; m < K; ++m) {
    bit_host += cinfo[m] == ginfo[m] && same(&cwr[(size_t)m * n], &gwr[(size_t)m * n], n) && same(&cwi[(size_t)m * n], &gwi[(size_t)m * n], n);
    info_nz += ginfo[m] != 0;
    size_t k = 0;
    for (; k < hist_keys.size(); ++k) if (hist_keys[k] == ginfo[m]) break;
    if (k == hist_keys.size()) { hist_keys.push_back(ginfo[m]); hist_cnt.push_back(0); }
    ++hist_cnt[k];
  }
  std::printf("  GPU vs CPU port (this binary): bit-identical %d / %d\n", static_cast<int>(bit_host), K);
  std::printf("  info flags:");
  for (size_t k = 0; k < hist_keys.size(); ++k) std::printf(" info=%d: %ld;", hist_keys[k], hist_cnt[k]);
  std::printf("  not converged/failed: %ld\n", info_nz);

  // ---- vs the MinGW reference file ----
  long bit_ref_port = -1, bit_ref_dgeev = -1, ref_cnt = 0;
  double max_diff_dgeev = 0.0;
  if (!ref_path.empty()) {
    std::FILE* f = std::fopen(ref_path.c_str(), "rb");
    char mg[8];
    std::int32_t rn = 0;
    std::int64_t cnt = 0;
    if (!f || std::fread(mg, 1, 8, f) != 8 || std::memcmp(mg, "FAMREF01", 8) != 0 || std::fread(&rn, 4, 1, f) != 1 ||
        std::fread(&cnt, 8, 1, f) != 1 || rn != n || cnt > K) {
      std::fprintf(stderr, "bad reference file %s\n", ref_path.c_str());
      return 2;
    }
    ref_cnt = cnt;
    bit_ref_port = bit_ref_dgeev = 0;
    std::vector<double> pwr(n), pwi(n), dwr(n), dwi(n);
    for (std::int64_t m = 0; m < cnt; ++m) {
      std::int32_t ip, id;
      bool ok = std::fread(&ip, 4, 1, f) == 1 && std::fread(&id, 4, 1, f) == 1 && std::fread(pwr.data(), 8, n, f) == (size_t)n &&
                std::fread(pwi.data(), 8, n, f) == (size_t)n && std::fread(dwr.data(), 8, n, f) == (size_t)n &&
                std::fread(dwi.data(), 8, n, f) == (size_t)n;
      if (!ok) { std::fprintf(stderr, "truncated reference file\n"); return 2; }
      const double* gr = &gwr[(size_t)m * n];
      const double* gi = &gwi[(size_t)m * n];
      bit_ref_port += ip == ginfo[m] && same(pwr.data(), gr, n) && same(pwi.data(), gi, n);
      const bool eq = id == ginfo[m] && same(dwr.data(), gr, n) && same(dwi.data(), gi, n);
      bit_ref_dgeev += eq;
      if (!eq && id == 0 && ginfo[m] == 0) max_diff_dgeev = std::max(max_diff_dgeev, spectrum_diff(n, dwr.data(), dwi.data(), gr, gi));
    }
    std::fclose(f);
    std::printf("  GPU vs MinGW CPU port (g++ -ffp-contract=off): bit-identical %ld / %ld\n", bit_ref_port, ref_cnt);
    std::printf("  GPU vs reference LAPACK DGEEV: bit-identical %ld / %ld%s; max matched |dlambda| / max|lambda| over the differing matrices: %.3g\n",
                bit_ref_dgeev, ref_cnt, n > 75 ? " (n > 75: DGEEV uses DLAQR0)" : "", max_diff_dgeev);
  }
  if (!eig_path.empty()) {
    if (std::FILE* f = std::fopen(eig_path.c_str(), "wb")) {
      const std::int32_t n32 = n;
      const std::int64_t k64 = K;
      std::fwrite("DGEEVEIG", 1, 8, f);
      std::fwrite(&n32, 4, 1, f);
      std::fwrite(&k64, 8, 1, f);
      for (int m = 0; m < K; ++m) {
        std::fwrite(&ginfo[m], 4, 1, f);
        std::fwrite(&gwr[(size_t)m * n], 8, n, f);
        std::fwrite(&gwi[(size_t)m * n], 8, n, f);
      }
      std::fclose(f);
    }
  }

  // ---- timing ----
  // default timing batch: the file repeated up to 14400 matrices, but at most 1 GB of matrix data (pinned copy + device copy)
  const int cap = static_cast<int>(std::max<double>(1000.0, 1.0e9 / (8.0 * n * n)));
  const int B = timing_batch > 0 ? timing_batch : std::min(std::max(K, 14400), std::max(cap, K));
  std::vector<double> T(static_cast<size_t>(B) * nn);
  for (int m = 0; m < B; ++m) std::memcpy(&T[(size_t)m * nn], b.matrix(m % K), nn * sizeof(double));
  double *dA, *dwr, *dwi;
  int* dinfo;
  CK(cudaMalloc(&dA, T.size() * sizeof(double)));
  CK(cudaMalloc(&dwr, (size_t)n * B * sizeof(double)));
  CK(cudaMalloc(&dwi, (size_t)n * B * sizeof(double)));
  CK(cudaMalloc(&dinfo, (size_t)B * sizeof(int)));
  CK(cudaMemcpy(dA, T.data(), T.size() * sizeof(double), cudaMemcpyHostToDevice));
  std::vector<double> tk;
  for (int r = 0; r < reps + 1; ++r) {
    const auto t0 = Clock::now();
    const int rc = lcu::dgeev_eigvals_batched_device(B, n, dA, n, static_cast<std::ptrdiff_t>(nn), dwr, dwi, n, dinfo);
    CK(cudaDeviceSynchronize());
    if (rc < 0) { std::fprintf(stderr, "device call failed %d\n", rc); return 3; }
    if (r > 0) tk.push_back(secs(t0, Clock::now()));
  }
  double *hA, *hwr, *hwi;
  int* hinfo;
  CK(cudaMallocHost(&hA, T.size() * sizeof(double)));
  CK(cudaMallocHost(&hwr, (size_t)n * B * sizeof(double)));
  CK(cudaMallocHost(&hwi, (size_t)n * B * sizeof(double)));
  CK(cudaMallocHost(&hinfo, (size_t)B * sizeof(int)));
  std::memcpy(hA, T.data(), T.size() * sizeof(double));
  std::vector<double> te;
  for (int r = 0; r < reps + 1; ++r) {
    const auto t0 = Clock::now();
    const int rc = lcu::dgeev_eigvals_batched(B, n, hA, n, static_cast<std::ptrdiff_t>(nn), hwr, hwi, n, hinfo);
    if (rc < 0) { std::fprintf(stderr, "host call failed %d\n", rc); return 3; }
    if (r > 0) te.push_back(secs(t0, Clock::now()));
  }
  std::vector<double> tc;
  std::vector<double> CW(static_cast<size_t>(n) * B), CI(static_cast<size_t>(n) * B);
  std::vector<int> cinfo2(B);
  for (int r = 0; r < 3; ++r) {
    std::vector<double> Tc(T);  // the CPU path overwrites A
    const auto t0 = Clock::now();
    lapack_cpp::dgeev_eigvals_batched(B, n, Tc.data(), n, static_cast<std::ptrdiff_t>(nn), CW.data(), CI.data(), n, cinfo2.data(), cpu_threads);
    tc.push_back(secs(t0, Clock::now()));
  }
  const double us_k = median(tk) / B * 1e6, us_e = median(te) / B * 1e6, us_c = median(tc) / B * 1e6;
  std::printf("  timing on %d matrices (file repeated cyclically), median of %d (CPU: 3) runs, microseconds per matrix:\n", B, reps);
  std::printf("    (host: %u hardware threads)\n", std::thread::hardware_concurrency());
  std::printf("    GPU kernel only %.2f (min %.2f, max %.2f);  GPU end to end (pinned) %.2f;  CPU port, %s threads: %.2f\n", us_k,
              *std::min_element(tk.begin(), tk.end()) / B * 1e6, *std::max_element(tk.begin(), tk.end()) / B * 1e6, us_e,
              cpu_threads > 0 ? std::to_string(cpu_threads).c_str() : "all", us_c);
  char row[1024];
  std::snprintf(row, sizeof row, "%s,%d,%d,%s,%s,%d,%d,%ld,%ld,%ld,%ld,%.3g,%d,%.3f,%.3f,%.3f", name.c_str(), n, K, prop.name,
                std::strstr(build_name(), "bit") ? "bit" : "fma", bit_host == K, (int)(nfail_gpu), bit_host, bit_ref_port, bit_ref_dgeev,
                ref_cnt, max_diff_dgeev, B, us_k, us_e, us_c);
  append_csv(csv, "family,n,matrices,gpu,build,gpu_eq_host_port_all,info_nonzero,gpu_eq_host_port,gpu_eq_mingw_port,gpu_eq_dgeev,ref_count,maxdiff_vs_dgeev_rel,timing_batch,us_per_matrix_kernel,us_per_matrix_e2e,us_per_matrix_cpu_port", row);
  cudaFree(dA); cudaFree(dwr); cudaFree(dwi); cudaFree(dinfo);
  cudaFreeHost(hA); cudaFreeHost(hwr); cudaFreeHost(hwi); cudaFreeHost(hinfo);
  return 0;
}

// ---------------------------------------------------------------------------------------------------------------
static double max_rel_err(const std::vector<std::complex<double>>& z, const std::vector<std::complex<double>>& ref) {
  std::vector<char> used(ref.size(), 0);
  double worst = 0.0;
  for (const auto& a : z) {
    int bj = -1;
    double bd = INFINITY;
    for (size_t j = 0; j < ref.size(); ++j) {
      if (used[j]) continue;
      const double d = std::abs(a - ref[j]);
      if (d < bd) { bd = d; bj = (int)j; }
    }
    if (bj < 0) return INFINITY;
    used[bj] = 1;
    worst = std::max(worst, bd / std::max(std::abs(ref[bj]), 1e-300));
  }
  return worst;
}

// max |z - ref| over the greedy matching, divided by max |ref| (a normwise error that is meaningful when some zeros are tiny)
static double max_norm_err(const std::vector<std::complex<double>>& z, const std::vector<std::complex<double>>& ref) {
  std::vector<char> used(ref.size(), 0);
  double worst = 0.0, scale = 0.0;
  for (const auto& r : ref) scale = std::max(scale, std::abs(r));
  for (const auto& a : z) {
    int bj = -1;
    double bd = INFINITY;
    for (size_t j = 0; j < ref.size(); ++j) {
      if (used[j]) continue;
      const double d = std::abs(a - ref[j]);
      if (d < bd) { bd = d; bj = (int)j; }
    }
    if (bj < 0) return INFINITY;
    used[bj] = 1;
    worst = std::max(worst, bd);
  }
  return scale > 0 ? worst / scale : worst;
}

// MPSolve output (scripts/families/mpsolve_ref.py): rank,re,im,radius
static bool load_mps(const std::string& path, std::vector<std::complex<double>>& z, std::vector<double>& rad) {
  std::FILE* f = std::fopen(path.c_str(), "r");
  if (!f) return false;
  char line[2048];
  z.clear(); rad.clear();
  if (!std::fgets(line, sizeof line, f)) { std::fclose(f); return false; }
  while (std::fgets(line, sizeof line, f)) {
    int rank;
    char a[512], b[512], c[512];
    if (std::sscanf(line, "%d,%511[^,],%511[^,],%511s", &rank, a, b, c) == 4) {
      z.emplace_back(std::strtod(a, nullptr), std::strtod(b, nullptr));
      rad.push_back(std::strtod(c, nullptr));
    }
  }
  std::fclose(f);
  return !z.empty();
}

static void cpu_ea_run(const fam::Secular& s, int max_sweeps, double& us, int& status) {
  const int n = s.n;
  eacpu::Options co;
  co.max_sweeps = max_sweeps;
  eacpu::Work work;
  std::vector<double> cwr(n), cwi(n), crad(n);
  std::vector<double> passes;
  const auto ts = Clock::now();
  eacpu::Result R;
  do {
    const auto t0 = Clock::now();
    R = eacpu::solve(n, s.p.data(), s.r.data(), s.D, co, work, cwr.data(), cwi.data(), crad.data());
    passes.push_back(secs(t0, Clock::now()));
  } while (secs(ts, Clock::now()) < 0.3 || passes.size() < 3);
  us = median(passes) * 1e6;
  status = R.status;
  std::printf("  CPU EA, 1 thread (same code, bench/ea_cpu.hpp): status %d, sweeps %d, bound %.3g, %.2f us per instance\n", R.status, R.sweeps, R.bound, us);
}

static int run_secular(const std::string& path, const std::string& ref_path, int batch, int reps, const std::string& csv,
                       int max_sweeps, bool do_cpu, const std::string& mps_path, const std::string& roots_csv) {
  fam::Secular s;
  if (!fam::load_secular(path, s)) return 2;
  const int n = s.n;
  std::string name = path.substr(path.find_last_of("/\\") == std::string::npos ? 0 : path.find_last_of("/\\") + 1);
  if (name.size() > 4 && name.substr(name.size() - 4) == ".sec") name.resize(name.size() - 4);
  std::vector<std::complex<double>> ref;
  const bool have_ref = !ref_path.empty() && fam::load_secular_ref(ref_path, ref) && (int)ref.size() == n;
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  std::printf("bench_families secular: %s, n=%d (%s), D=%g, batch %d; GPU %s; kernel build: %s; reference: %s\n", name.c_str(), n,
              s.is_real() ? "real data" : "complex data", s.D, batch, prop.name, build_name(), have_ref ? "reference file (mpmath 50 digits or MPSolve)" : "none");
  std::vector<double2> hp((size_t)n * batch), hr((size_t)n * batch);
  std::vector<double> hD(batch, s.D);
  for (int m = 0; m < batch; ++m)
    for (int k = 0; k < n; ++k) {
      hp[(size_t)m * n + k] = make_double2(s.p[k].real(), s.p[k].imag());
      hr[(size_t)m * n + k] = make_double2(s.r[k].real(), s.r[k].imag());
    }
  double2 *dp, *dr, *dz;
  double *dD, *dbound, *drad;
  int *dstatus, *dsweeps;
  CK(cudaMalloc(&dp, hp.size() * sizeof(double2)));
  CK(cudaMalloc(&dr, hr.size() * sizeof(double2)));
  CK(cudaMalloc(&dz, hp.size() * sizeof(double2)));
  CK(cudaMalloc(&dD, batch * sizeof(double)));
  CK(cudaMalloc(&dbound, batch * sizeof(double)));
  CK(cudaMalloc(&drad, hp.size() * sizeof(double)));
  CK(cudaMalloc(&dstatus, batch * sizeof(int)));
  CK(cudaMalloc(&dsweeps, batch * sizeof(int)));
  CK(cudaMemcpy(dp, hp.data(), hp.size() * sizeof(double2), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dr, hr.data(), hr.size() * sizeof(double2), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dD, hD.data(), batch * sizeof(double), cudaMemcpyHostToDevice));
  lcu::ea::Options eo;
  eo.threads = std::max(96, (n + 31) / 32 * 32);
  eo.max_sweeps = max_sweeps;
  eo.max_sweeps = max_sweeps;
  std::vector<double> t_ea;
  cudaError_t e = cudaSuccess;
  for (int r = 0; r < reps + 1 && e == cudaSuccess; ++r) {
    const auto t0 = Clock::now();
    lcu::ea::Outputs eout;
    eout.z = dz; eout.status = dstatus; eout.sweeps = dsweeps; eout.bound = dbound; eout.radius = drad;
    e = lcu::ea::secular_zeros_batched(batch, n, dp, dr, dD, eout, eo);
    cudaError_t e2 = cudaDeviceSynchronize();
    if (e == cudaSuccess) e = e2;
    if (r > 0) t_ea.push_back(secs(t0, Clock::now()));
  }
  if (e != cudaSuccess) {
    std::printf("  EA kernel launch failed for n=%d (%s): not run (shared memory per block 56n bytes = %d)\n", n, cudaGetErrorString(e), 56 * n);
    cudaGetLastError();
    double us_c = NAN;
    int cs = -1;
    if (do_cpu) cpu_ea_run(s, max_sweeps, us_c, cs);
    char frow[512];
    std::snprintf(frow, sizeof frow, "%s,%d,%d,%d,\"%s\",%s,%d,99,,,,,,,,,,,,,,%.2f,%d", name.c_str(), n, s.is_real() ? 1 : 0, batch, prop.name,
                  std::strstr(build_name(), "bit") ? "bit" : "fma", max_sweeps, us_c, cs);
    append_csv(csv, "instance,n,real,batch,gpu,build,max_sweeps,ea_status,ea_sweeps,ea_bound,ea_maxrel_err,ea_normwise_err,ea_us_per_instance,dense_info,dense_maxrel_err,dense_normwise_err,dense_us_per_instance,ea_max_rel_radius,mpsolve_max_rel_radius,mpsolve_inconsistent,radius_ratio_med,cpu_ea_us,cpu_ea_status", frow);
    return 0;
  }
  int status = -1, sweeps = 0;
  double bound = 0.0;
  std::vector<double2> hz(n);
  CK(cudaMemcpy(&status, dstatus, sizeof(int), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&sweeps, dsweeps, sizeof(int), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&bound, dbound, sizeof(double), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hz.data(), dz, n * sizeof(double2), cudaMemcpyDeviceToHost));
  std::vector<std::complex<double>> zc(n);
  for (int k = 0; k < n; ++k) zc[k] = {hz[k].x, hz[k].y};
  double err_ea = have_ref ? max_rel_err(zc, ref) : NAN;
  const double nerr_ea = have_ref ? max_norm_err(zc, ref) : NAN;
  const double us_ea = median(t_ea) / batch * 1e6;
  std::printf("  EA: status %d (0 accepted, 1 not converged, 2 certificate failed), sweeps %d, certified bound %.3g, max rel error vs reference %.3g (normwise %.3g), %.3f us per instance\n",
              status, sweeps, bound, err_ea, nerr_ea, us_ea);

  // ---- certified radii and comparison with MPSolve's guaranteed inclusion radii ----
  std::vector<double> hrad(n);
  CK(cudaMemcpy(hrad.data(), drad, n * sizeof(double), cudaMemcpyDeviceToHost));
  double mps_maxrel = NAN, ea_maxrelrad = NAN, ratio_med = NAN;
  int mps_inconsistent = -1;
  if (status == 0) {
    ea_maxrelrad = 0;
    for (int k = 0; k < n; ++k) ea_maxrelrad = std::max(ea_maxrelrad, hrad[k] / std::max(std::abs(zc[k]), 1e-300));
  }
  std::vector<std::complex<double>> mz;
  std::vector<double> mr;
  if (!mps_path.empty() && load_mps(mps_path, mz, mr) && (int)mz.size() == n) {
    mps_maxrel = 0;
    for (int k = 0; k < n; ++k) mps_maxrel = std::max(mps_maxrel, mr[k] / std::max(std::abs(mz[k]), 1e-300));
    if (status == 0) {
      // the true zeros lie in both families of discs, so matched discs must intersect: |z_i - m_j| <= R_i + r_j
      mps_inconsistent = 0;
      std::vector<char> used(n, 0);
      std::vector<double> ratios;
      for (int i = 0; i < n; ++i) {
        int bj = -1;
        double bd = INFINITY;
        for (int j = 0; j < n; ++j) if (!used[j]) { const double d = std::abs(zc[i] - mz[j]); if (d < bd) { bd = d; bj = j; } }
        used[bj] = 1;
        if (bd > hrad[i] + mr[bj]) ++mps_inconsistent;
        if (mr[bj] > 0) ratios.push_back(hrad[i] / mr[bj]);
      }
      std::sort(ratios.begin(), ratios.end());
      ratio_med = ratios.empty() ? NAN : ratios[ratios.size() / 2];
    }
    std::printf("  MPSolve inclusion radii (%s): max relative radius %.3g; EA max relative radius %.3g; matched discs disjoint (inconsistent) %d; median EA radius / MPSolve radius %.3g\n",
                mps_path.c_str(), mps_maxrel, ea_maxrelrad, mps_inconsistent, ratio_med);
  }
  if (!roots_csv.empty() && status == 0) {
    std::FILE* rf = std::fopen(roots_csv.c_str(), "a");
    if (rf) {
      for (int k = 0; k < n; ++k) std::fprintf(rf, "%s,%d,%d,%.17g,%.17g,%.6e\n", name.c_str(), max_sweeps, k, zc[k].real(), zc[k].imag(), hrad[k]);
      std::fclose(rf);
    }
  }
  // ---- single-thread CPU build of the same EA code (no shared-memory limit on n) ----
  double us_cpu_ea = NAN;
  int cpu_status = -1;
  if (do_cpu) cpu_ea_run(s, max_sweeps, us_cpu_ea, cpu_status);

  int dinfo_v = 99;
  double err_d = NAN, nerr_d = NAN, us_d = NAN;
  if (s.is_real()) {
    std::vector<double> H = s.dense_real();
    std::vector<double> HB((size_t)n * n * batch);
    for (int m = 0; m < batch; ++m) std::memcpy(&HB[(size_t)m * n * n], H.data(), H.size() * sizeof(double));
    double *dH, *dwr, *dwi;
    int* dinfo;
    CK(cudaMalloc(&dH, HB.size() * sizeof(double)));
    CK(cudaMalloc(&dwr, (size_t)n * batch * sizeof(double)));
    CK(cudaMalloc(&dwi, (size_t)n * batch * sizeof(double)));
    CK(cudaMalloc(&dinfo, batch * sizeof(int)));
    CK(cudaMemcpy(dH, HB.data(), HB.size() * sizeof(double), cudaMemcpyHostToDevice));
    std::vector<double> t_d;
    int rc = 0;
    for (int r = 0; r < reps + 1 && rc >= 0; ++r) {
      const auto t0 = Clock::now();
      rc = lcu::dgeev_eigvals_batched_device(batch, n, dH, n, (std::ptrdiff_t)n * n, dwr, dwi, n, dinfo);
      CK(cudaDeviceSynchronize());
      if (r > 0) t_d.push_back(secs(t0, Clock::now()));
    }
    if (rc >= 0) {
      std::vector<double> wr(n), wi(n);
      CK(cudaMemcpy(&dinfo_v, dinfo, sizeof(int), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(wr.data(), dwr, n * sizeof(double), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(wi.data(), dwi, n * sizeof(double), cudaMemcpyDeviceToHost));
      std::vector<std::complex<double>> dz2(n);
      for (int k = 0; k < n; ++k) dz2[k] = {wr[k], wi[k]};
      if (have_ref && dinfo_v == 0) { err_d = max_rel_err(dz2, ref); nerr_d = max_norm_err(dz2, ref); }
      us_d = median(t_d) / batch * 1e6;
      std::printf("  dense kernel on diag(p) - 1 r^T/D: info %d, max rel error vs reference %.3g (normwise %.3g), %.3f us per instance\n", dinfo_v, err_d, nerr_d, us_d);
    } else {
      std::printf("  dense kernel failed (%d)\n", rc);
    }
    cudaFree(dH); cudaFree(dwr); cudaFree(dwi); cudaFree(dinfo);
  }
  char row[1024];
  std::snprintf(row, sizeof row, "%s,%d,%d,%d,\"%s\",%s,%d,%d,%d,%.3g,%.3g,%.3g,%.4f,%d,%.3g,%.3g,%.4f,%.3g,%.3g,%d,%.3g,%.2f,%d", name.c_str(), n, s.is_real() ? 1 : 0, batch, prop.name,
                std::strstr(build_name(), "bit") ? "bit" : "fma", max_sweeps, status, sweeps, bound, err_ea, nerr_ea, us_ea, dinfo_v, err_d, nerr_d, us_d,
                ea_maxrelrad, mps_maxrel, mps_inconsistent, ratio_med, us_cpu_ea, cpu_status);
  append_csv(csv, "instance,n,real,batch,gpu,build,max_sweeps,ea_status,ea_sweeps,ea_bound,ea_maxrel_err,ea_normwise_err,ea_us_per_instance,dense_info,dense_maxrel_err,dense_normwise_err,dense_us_per_instance,ea_max_rel_radius,mpsolve_max_rel_radius,mpsolve_inconsistent,radius_ratio_med,cpu_ea_us,cpu_ea_status", row);
  cudaFree(dp); cudaFree(dr); cudaFree(dz); cudaFree(dD); cudaFree(dbound); cudaFree(drad); cudaFree(dstatus); cudaFree(dsweeps);
  return 0;
}

int main(int argc, char** argv) {
  std::string dense, secular, ref, name, csv, eig;
  int timing_batch = 0, batch = 1000, reps = 5, cpu_threads = 0, max_sweeps = 16;
  bool do_cpu = false;
  std::string mps, roots;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--dense") dense = arg_after(argc, argv, i);
    else if (a == "--secular") secular = arg_after(argc, argv, i);
    else if (a == "--ref") ref = arg_after(argc, argv, i);
    else if (a == "--name") name = arg_after(argc, argv, i);
    else if (a == "--csv") csv = arg_after(argc, argv, i);
    else if (a == "--eig") eig = arg_after(argc, argv, i);
    else if (a == "--timing-batch") timing_batch = std::atoi(arg_after(argc, argv, i).c_str());
    else if (a == "--batch") batch = std::atoi(arg_after(argc, argv, i).c_str());
    else if (a == "--reps") reps = std::atoi(arg_after(argc, argv, i).c_str());
    else if (a == "--max-sweeps") max_sweeps = std::atoi(arg_after(argc, argv, i).c_str());
    else if (a == "--cpu-ea") do_cpu = true;
    else if (a == "--mps") mps = arg_after(argc, argv, i);
    else if (a == "--roots-csv") roots = arg_after(argc, argv, i);
    else if (a == "--cpu-threads") cpu_threads = std::atoi(arg_after(argc, argv, i).c_str());
    else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
  }
  if (!dense.empty()) return run_dense(dense, ref, name, timing_batch, reps, csv, eig, cpu_threads);
  if (!secular.empty()) return run_secular(secular, ref, batch, reps, csv, max_sweeps, do_cpu, mps, roots);
  std::fprintf(stderr, "usage: bench_families --dense FILE.bin [--ref FILE.ref] ... | --secular FILE.sec [--ref FILE.ref.csv] ...\n");
  return 2;
}
