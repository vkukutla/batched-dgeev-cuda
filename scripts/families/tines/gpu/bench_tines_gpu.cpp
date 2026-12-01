// bench_tines_gpu: Sandia Tines (https://github.com/sandialabs/Tines, BSD-2) eigenvalue path on the GPU (Kokkos CUDA backend),
// on a matrix family file. Built by scripts/families/tines/build_tines_gpu.sh (Kokkos 3.7.02 with
// Kokkos_ENABLE_CUDA, Tines at the commit of the CPU comparison, a718f2c).
//
// Two GPU paths, both batched over the matrices of the file (one Kokkos team per matrix):
//   team    the pipeline of the CPU comparison (scripts/families/tines/bench_tines.cpp) in a TeamPolicy<Cuda> kernel:
//             Tines::Hessenberg::invoke -> SetTriangularMatrix<Lower>(2) -> Tines::Schur::invoke (accumulating Q)
//           with the return code of Schur kept per matrix (non-convergence count). Team shape as Tines' own device drivers
//           choose it for np <= 100000 (team 16 x vector 16 for m <= 256), or --team T --vector V.
//   device  Tines' batched device drivers: Tines::HessenbergDevice<Cuda> (Hessenberg + forming Q) then
//           Tines::SchurDevice<Cuda> (Schur form with Z), the API Tines exposes for GPU batches. They discard Schur's
//           return code, so non-convergence is not reported on this path.
// Tines has no eigenvalue-only routine: both paths compute the Schur form and accumulate the orthogonal factor, which
// is more work than DGEEV(JOBVL = JOBVR = 'N') and our kernel. (Tines' SolveEigenvaluesNonSymmetricProblemDevice<Cuda>
// is not used: at this commit it runs the Schur step on the HOST through LAPACK dlahqr_, then eigenvectors on the GPU.)
//
// Timing: the matrices are on the device; each pass restores A from a device copy (not timed), then times the kernel(s)
// with Kokkos::fence(); warm-up, then the median of --reps passes. Microseconds per matrix = pass time / matrices.
// Accuracy: eigenvalues matched greedily against the CPU port of this repository (lapack_cpp::dgeev_eigvals_batched,
// compiled in this binary) and, with --ref, against reference DGEEV (FAMREF01 file of bench/families_ref.cpp);
// largest |dlambda| / max |lambda| per matrix, maximum over the batch.
//
//   bench_tines_gpu FAMILY.bin [--ref FILE.ref] [--name TAG] [--count K] [--reps 5] [--team T --vector V] [--csv FILE]
//
// CSV (appended): family,n,matrices,path,team,vector,us_per_matrix,us_min,us_max,reps,not_converged,maxdiff_vs_port,
//                 maxdiff_vs_dgeev,gpu,kokkos,tines_commit,cuda_arch
#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "Tines.hpp"
#include "family_matrices.hpp"
#include "lapack_cpp/batched_cpu.hpp"

#ifndef TINES_COMMIT
#define TINES_COMMIT "unknown"
#endif
#ifndef BENCH_CUDA_ARCH
#define BENCH_CUDA_ARCH "unknown"
#endif

using exec_space = Kokkos::Cuda;
using device_type = Tines::UseThisDevice<exec_space>::type;
using V3 = Tines::value_type_3d_view<double, device_type>;
using V2 = Tines::value_type_2d_view<double, device_type>;
using I2 = Tines::value_type_2d_view<int, device_type>;
using I1 = Tines::value_type_1d_view<int, device_type>;
using Clock = std::chrono::steady_clock;

static double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }
static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

static double spectrum_diff(int n, const double* ar, const double* ai, const double* br, const double* bi) {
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

// the team pipeline of the CPU comparison, one team per matrix
static void run_team(const V3& A, const V3& Q, const V2& t, const V2& w, const V2& er, const V2& ei, const I2& b, const I1& info,
                     int team, int vector) {
  using policy_type = Kokkos::TeamPolicy<exec_space>;
  const int np = (int)A.extent(0);
  policy_type policy(np, team, vector);
  Kokkos::parallel_for(
      "bench_tines_gpu::team", policy, KOKKOS_LAMBDA(const typename policy_type::member_type& member) {
        const int p = member.league_rank();
        const auto _A = Kokkos::subview(A, p, Kokkos::ALL(), Kokkos::ALL());
        const auto _Q = Kokkos::subview(Q, p, Kokkos::ALL(), Kokkos::ALL());
        const auto _t = Kokkos::subview(t, p, Kokkos::ALL());
        const auto _w = Kokkos::subview(w, p, Kokkos::ALL());
        const auto _er = Kokkos::subview(er, p, Kokkos::ALL());
        const auto _ei = Kokkos::subview(ei, p, Kokkos::ALL());
        const auto _b = Kokkos::subview(b, p, Kokkos::ALL());
        Tines::Hessenberg::invoke(member, _A, _t, _w);
        member.team_barrier();
        Tines::SetTriangularMatrix<Tines::Uplo::Lower>::invoke(member, 2, 0.0, _A);
        member.team_barrier();
        const int r = Tines::Schur::invoke(member, _A, _Q, _er, _ei, _b);
        Kokkos::single(Kokkos::PerTeam(member), [&]() { info(p) = r; });
      });
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s FAMILY.bin [--ref FILE.ref] [--name TAG] [--count K] [--reps 5] [--team T --vector V] [--csv FILE]\n", argv[0]);
    return 2;
  }
  std::string ref, csv, name = argv[1];
  int reps = 5, team = 0, vector = 0;
  long long count = 0;
  for (int i = 2; i + 1 < argc; i += 2) {
    const std::string a = argv[i];
    if (a == "--ref") ref = argv[i + 1];
    else if (a == "--name") name = argv[i + 1];
    else if (a == "--count") count = std::atoll(argv[i + 1]);
    else if (a == "--reps") reps = std::atoi(argv[i + 1]);
    else if (a == "--team") team = std::atoi(argv[i + 1]);
    else if (a == "--vector") vector = std::atoi(argv[i + 1]);
    else if (a == "--csv") csv = argv[i + 1];
    else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
  }
  fam::Batch fb;
  if (!fam::load_batch(argv[1], fb, count)) return 2;
  const int n = fb.n, K = (int)fb.batch;
  if (team <= 0 || vector <= 0) {  // Tines' own choice in HessenbergDeviceCuda / SchurDeviceCuda for np <= 100000
    vector = 16;
    team = (n <= 256 ? 256 : n <= 512 ? 512 : 768) / vector;
  }
  reps = std::max(1, reps);

  // CPU port eigenvalues (accuracy reference)
  std::vector<double> pwr((size_t)n * K), pwi(pwr);
  std::vector<int> pinfo(K);
  {
    std::vector<double> w(fb.a);
    lapack_cpp::dgeev_eigvals_batched(K, n, w.data(), n, (std::ptrdiff_t)n * n, pwr.data(), pwi.data(), n, pinfo.data(),
                                      std::max(1, (int)std::thread::hardware_concurrency()));
  }
  // reference DGEEV (optional)
  std::vector<double> dwr, dwi;
  std::vector<int> dinfo;
  if (!ref.empty()) {
    std::FILE* f = std::fopen(ref.c_str(), "rb");
    char mg[8];
    std::int32_t rn = 0;
    std::int64_t cnt = 0;
    if (f && std::fread(mg, 1, 8, f) == 8 && !std::memcmp(mg, "FAMREF01", 8) && std::fread(&rn, 4, 1, f) == 1 && std::fread(&cnt, 8, 1, f) == 1 && rn == n) {
      const int c = (int)std::min<std::int64_t>(cnt, K);
      dwr.assign((size_t)n * c, 0.0); dwi = dwr; dinfo.assign(c, 0);
      std::vector<double> skip(2 * (size_t)n);
      for (int m = 0; m < c; ++m) {
        std::int32_t ip, id;
        if (std::fread(&ip, 4, 1, f) != 1 || std::fread(&id, 4, 1, f) != 1 || std::fread(skip.data(), 8, 2 * n, f) != 2 * (size_t)n ||
            std::fread(&dwr[(size_t)m * n], 8, n, f) != (size_t)n || std::fread(&dwi[(size_t)m * n], 8, n, f) != (size_t)n) {
          dwr.resize((size_t)m * n); dwi.resize((size_t)m * n); dinfo.resize(m);
          break;
        }
        dinfo[m] = id;
      }
    } else {
      std::fprintf(stderr, "cannot use reference file %s\n", ref.c_str());
    }
    if (f) std::fclose(f);
  }

  int kargc = 1;
  char* kargv[] = {argv[0], nullptr};
  Kokkos::initialize(kargc, kargv);
  {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::printf("bench_tines_gpu %s: n=%d, %d matrices; GPU %s; Kokkos %d.%d.%d (CUDA backend); Tines commit %s; arch %s; team %d x vector %d\n",
                name.c_str(), n, K, prop.name, KOKKOS_VERSION / 10000, (KOKKOS_VERSION / 100) % 100, KOKKOS_VERSION % 100, TINES_COMMIT,
                BENCH_CUDA_ARCH, team, vector);
    V3 A0("A0", K, n, n), A("A", K, n, n), Q("Q", K, n, n);
    V2 t("t", K, n), w("w", K, n), er("er", K, n), ei("ei", K, n);
    I2 b("b", K, n);
    I1 info("info", K);
    {
      auto h = Kokkos::create_mirror_view(A0);
      for (int p = 0; p < K; ++p) {
        const double* a = fb.matrix(p);
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < n; ++i) h(p, i, j) = a[i + (size_t)j * n];
      }
      Kokkos::deep_copy(A0, h);
    }
    auto check = [&](long& not_conv, double& dport, double& ddgeev, bool use_info) {
      auto her = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), er);
      auto hei = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ei);
      auto hinfo = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), info);
      std::vector<double> r(n), im(n);
      not_conv = 0;
      dport = 0;
      ddgeev = dwr.empty() ? NAN : 0.0;
      for (int p = 0; p < K; ++p) {
        const bool bad = use_info && hinfo(p) != 0;
        not_conv += bad;
        if (bad) continue;
        for (int i = 0; i < n; ++i) { r[i] = her(p, i); im[i] = hei(p, i); }
        if (pinfo[p] == 0) dport = std::max(dport, spectrum_diff(n, r.data(), im.data(), &pwr[(size_t)p * n], &pwi[(size_t)p * n]));
        if (p < (int)dinfo.size() && dinfo[p] == 0)
          ddgeev = std::max(ddgeev, spectrum_diff(n, r.data(), im.data(), &dwr[(size_t)p * n], &dwi[(size_t)p * n]));
      }
    };
    auto emit = [&](const char* path, const std::vector<double>& ts, long not_conv, double dport, double ddgeev, const char* note) {
      const double us = 1e6 * median(ts) / K, mn = 1e6 * *std::min_element(ts.begin(), ts.end()) / K,
                   mx = 1e6 * *std::max_element(ts.begin(), ts.end()) / K;
      std::printf("  Tines GPU %-7s %10.2f us/matrix (min %.2f max %.2f, %d reps)  Schur not converged: %s  max |dlambda|/max|lambda| vs port %.3g, vs DGEEV %.3g  %s\n",
                  path, us, mn, mx, (int)ts.size(), not_conv < 0 ? "n/a" : std::to_string(not_conv).c_str(), dport, ddgeev, note);
      std::fflush(stdout);
      if (csv.empty()) return;
      bool exists = false;
      if (std::FILE* t0 = std::fopen(csv.c_str(), "rb")) { exists = true; std::fclose(t0); }
      if (std::FILE* f = std::fopen(csv.c_str(), "ab")) {
        if (!exists)
          std::fprintf(f, "family,n,matrices,path,team,vector,us_per_matrix,us_min,us_max,reps,not_converged,maxdiff_vs_port,maxdiff_vs_dgeev,gpu,kokkos,tines_commit,cuda_arch\n");
        std::fprintf(f, "%s,%d,%d,%s,%d,%d,%.3f,%.3f,%.3f,%d,%ld,%.3g,%.3g,%s,%d,%s,%s\n", name.c_str(), n, K, path, team, vector, us, mn, mx,
                     (int)ts.size(), not_conv, dport, ddgeev, prop.name, KOKKOS_VERSION, TINES_COMMIT, BENCH_CUDA_ARCH);
        std::fclose(f);
      }
    };

    // ---- team path ----
    {
      std::vector<double> ts;
      for (int r = -1; r < reps; ++r) {
        Kokkos::deep_copy(A, A0);
        Kokkos::deep_copy(Q, 0.0);
        Kokkos::fence();
        const auto t0 = Clock::now();
        run_team(A, Q, t, w, er, ei, b, info, team, vector);
        Kokkos::fence();
        if (r >= 0) ts.push_back(secs(t0, Clock::now()));
      }
      long nc;
      double dp, dd;
      check(nc, dp, dd, true);
      emit("team", ts, nc, dp, dd, "Hessenberg + Schur with Q, return code per matrix");
    }
    // ---- device-driver path ----
    {
      std::vector<double> ts;
      Kokkos::deep_copy(info, 0);
      for (int r = -1; r < reps; ++r) {
        Kokkos::deep_copy(A, A0);
        Kokkos::fence();
        const auto t0 = Clock::now();
        Tines::HessenbergDevice<exec_space>::invoke(exec_space(), A, Q, t, w);
        Tines::SchurDevice<exec_space>::invoke(exec_space(), A, Q, er, ei, b);
        Kokkos::fence();
        if (r >= 0) ts.push_back(secs(t0, Clock::now()));
      }
      long nc;
      double dp, dd;
      check(nc, dp, dd, false);
      emit("device", ts, -1, dp, dd, "HessenbergDevice (forms Q) + SchurDevice; return codes discarded by Tines");
    }
  }
  Kokkos::finalize();
  return 0;
}
