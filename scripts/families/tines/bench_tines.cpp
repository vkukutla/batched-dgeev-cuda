// bench_tines: Sandia Tines (BSD-2, https://github.com/sandialabs/Tines) eigenvalue solver on a matrix family, timed against this
// repository's CPU port on the same matrices, threads and machine.
//
// Tines path per matrix (the pipeline of Tines' own example Tines_EigenvalueSchur.cpp, host Serial team member, no LAPACKE):
//   Tines::Hessenberg::invoke   Householder reduction to upper Hessenberg form
//   Tines::Schur::invoke        Francis double-shift QR on the Hessenberg matrix, accumulating Q (the library offers no
//                               eigenvalue-only variant, so it does more work than DGEEV with JOBVR = 'N')
// The batch runs under an OpenMP parallel-for over matrices (one matrix per thread), as Tines/TChem do on host.
//
//   bench_tines FAMILY.bin [--ref FILE.ref] [--threads T] [--count K] [--reps 3] [--csv FILE] [--name TAG]
// Prints: microseconds per matrix for Tines and for lapack_cpp::dgeev_eigvals_batched with the same number of threads
// (also 1 thread), the number of matrices where Tines' Schur did not converge, and the largest matched eigenvalue difference to
// reference DGEEV (FILE.ref from bench/families_ref.cpp), relative to max |lambda| of the matrix.
//
// Build (MSYS2 UCRT64): see scripts/families/tines/build_tines.sh
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "Tines.hpp"
#include "family_matrices.hpp"
#include "lapack_cpp/batched_cpu.hpp"

using Clock = std::chrono::steady_clock;
using host_space = Kokkos::Serial;
using host_device = Tines::UseThisDevice<host_space>::type;
using Mat = Kokkos::View<double **, Kokkos::LayoutRight, host_device>;
using Vec = Kokkos::View<double *, Kokkos::LayoutRight, host_device>;
using IVec = Kokkos::View<int *, Kokkos::LayoutRight, host_device>;

struct Work {
  Mat A, Q;
  Vec er, ei, t, w;
  IVec b;
  Work(int n) : A("A", n, n), Q("Q", n, n), er("er", n), ei("ei", n), t("t", n), w("w", n), b("b", n) {}
};

static double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }
static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// returns 0 on success, nonzero if Schur reports non-convergence
static int tines_eigvals(Work& W, int n, const double* a_colmajor, double* wr, double* wi) {
  const auto member = Tines::HostSerialTeamMember();
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) W.A(i, j) = a_colmajor[i + static_cast<size_t>(j) * n];
  Tines::Hessenberg::invoke(member, W.A, W.t, W.w);
  Tines::SetTriangularMatrix<Tines::Uplo::Lower>::invoke(member, 2, 0.0, W.A);
  const int r = Tines::Schur::invoke(member, W.A, W.Q, W.er, W.ei, W.b);
  for (int i = 0; i < n; ++i) { wr[i] = W.er(i); wi[i] = W.ei(i); }
  return r;
}

static double spectrum_diff(int n, const double* ar, const double* ai, const double* br, const double* bi) {
  std::vector<char> used(n, 0);
  double worst = 0.0, scale = 0.0;
  for (int i = 0; i < n; ++i) scale = std::max(scale, std::hypot(br[i], bi[i]));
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

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s FAMILY.bin [--ref FILE.ref] [--threads T] [--count K] [--reps 3] [--csv FILE] [--name TAG]\n", argv[0]); return 2; }
  std::string ref, csv, name = argv[1];
  int threads = omp_get_max_threads(), reps = 3;
  long long count = 0;
  for (int i = 2; i + 1 < argc; i += 2) {
    const std::string a = argv[i];
    if (a == "--ref") ref = argv[i + 1];
    else if (a == "--threads") threads = std::atoi(argv[i + 1]);
    else if (a == "--count") count = std::atoll(argv[i + 1]);
    else if (a == "--reps") reps = std::atoi(argv[i + 1]);
    else if (a == "--csv") csv = argv[i + 1];
    else if (a == "--name") name = argv[i + 1];
  }
  fam::Batch b;
  if (!fam::load_batch(argv[1], b, count)) return 2;
  const int n = b.n, K = static_cast<int>(b.batch);
  omp_set_num_threads(threads);
  int kargc = 1;  // Kokkos 3 rejects our own options (--threads, --ref, ...): give it only the program name
  char* kargv[] = {argv[0], nullptr};
  Kokkos::initialize(kargc, kargv);
  int rc_main = 0;
  {
    std::vector<std::unique_ptr<Work>> work;
    for (int t = 0; t < threads; ++t) work.emplace_back(new Work(n));
    std::vector<double> wr(static_cast<size_t>(n) * K), wi(static_cast<size_t>(n) * K);
    std::vector<int> bad(K, 0);

    auto run_tines = [&](int nth) {
      omp_set_num_threads(nth);
#pragma omp parallel for schedule(dynamic, 4) num_threads(nth)
      for (int m = 0; m < K; ++m)
        bad[m] = tines_eigvals(*work[omp_get_thread_num()], n, b.matrix(m), &wr[static_cast<size_t>(m) * n], &wi[static_cast<size_t>(m) * n]);
    };
    run_tines(threads);  // warm-up and results
    long nbad = 0;
    for (int m = 0; m < K; ++m) nbad += bad[m] != 0;

    // accuracy against reference DGEEV
    double maxdiff = NAN;
    if (!ref.empty()) {
      std::FILE* f = std::fopen(ref.c_str(), "rb");
      char mg[8];
      std::int32_t rn = 0;
      std::int64_t cnt = 0;
      if (f && std::fread(mg, 1, 8, f) == 8 && !std::memcmp(mg, "FAMREF01", 8) && std::fread(&rn, 4, 1, f) == 1 && std::fread(&cnt, 8, 1, f) == 1 && rn == n) {
        maxdiff = 0.0;
        std::vector<double> pwr(n), pwi(n), dwr(n), dwi(n);
        for (std::int64_t m = 0; m < std::min<std::int64_t>(cnt, K); ++m) {
          std::int32_t ip, id;
          if (std::fread(&ip, 4, 1, f) != 1 || std::fread(&id, 4, 1, f) != 1 || std::fread(pwr.data(), 8, n, f) != (size_t)n ||
              std::fread(pwi.data(), 8, n, f) != (size_t)n || std::fread(dwr.data(), 8, n, f) != (size_t)n || std::fread(dwi.data(), 8, n, f) != (size_t)n) break;
          if (bad[m] == 0 && id == 0) maxdiff = std::max(maxdiff, spectrum_diff(n, &wr[(size_t)m * n], &wi[(size_t)m * n], dwr.data(), dwi.data()));
        }
      }
      if (f) std::fclose(f);
    }

    auto time_tines = [&](int nth) {
      std::vector<double> t;
      for (int r = 0; r < reps; ++r) {
        const auto t0 = Clock::now();
        run_tines(nth);
        t.push_back(secs(t0, Clock::now()));
      }
      return median(t) / K * 1e6;
    };
    auto time_port = [&](int nth) {
      std::vector<double> t, w1(static_cast<size_t>(n) * K), w2(static_cast<size_t>(n) * K);
      std::vector<int> info(K);
      for (int r = 0; r < reps; ++r) {
        std::vector<double> A(b.a);
        const auto t0 = Clock::now();
        lapack_cpp::dgeev_eigvals_batched(K, n, A.data(), n, static_cast<std::ptrdiff_t>(n) * n, w1.data(), w2.data(), n, info.data(), nth);
        t.push_back(secs(t0, Clock::now()));
      }
      return median(t) / K * 1e6;
    };
    const double tin_all = time_tines(threads), tin_1 = time_tines(1);
    const double port_all = time_port(threads), port_1 = time_port(1);
    std::printf("bench_tines %s: n=%d, %d matrices, %d OpenMP threads (%d hardware)\n", name.c_str(), n, K, threads, omp_get_num_procs());
    std::printf("  Tines (Hessenberg + Schur with Q, Serial team): Schur not converged for %ld matrices; max matched |dlambda|/max|lambda| vs reference DGEEV: %.3g\n", nbad, maxdiff);
    std::printf("  microseconds per matrix:  Tines %d threads %.2f | Tines 1 thread %.2f | lapack_cpp port %d threads %.2f | port 1 thread %.2f\n", threads, tin_all, tin_1, threads,
                port_all, port_1);
    std::printf("  ratio Tines / port: %.2f (%d threads), %.2f (1 thread)\n", tin_all / port_all, threads, tin_1 / port_1);
    if (!csv.empty()) {
      bool exists = false;
      if (std::FILE* t = std::fopen(csv.c_str(), "rb")) { exists = true; std::fclose(t); }
      if (std::FILE* f = std::fopen(csv.c_str(), "ab")) {
        if (!exists) std::fprintf(f, "family,n,matrices,threads,tines_not_converged,tines_maxdiff_vs_dgeev,us_tines_all,us_tines_1,us_port_all,us_port_1\n");
        std::fprintf(f, "%s,%d,%d,%d,%ld,%.3g,%.3f,%.3f,%.3f,%.3f\n", name.c_str(), n, K, threads, nbad, maxdiff, tin_all, tin_1, port_all, port_1);
        std::fclose(f);
      }
    }
  }
  Kokkos::finalize();
  return rc_main;
}
