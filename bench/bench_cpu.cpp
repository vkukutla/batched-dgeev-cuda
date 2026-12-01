// bench_cpu: batched eigenvalues (DGEEV, JOBVL = JOBVR = 'N') on the CPU, the
// port against the usual alternatives, on the SAME matrices:
//
//   ours            lapack_cpp::dgeev_eigvals_batched (this library)
//   ours_laqr0      the same pool with HqrAlgorithm::kDlaqr0 (multishift QR above
//                   n = 75, as reference DGEEV); not in the default --impl list. A
//                   matrix that reaches an unported branch counts as failed.
//   ref             reference LAPACK 3.12 dgeev_ looped over the batch
//   openblas        vendor dgeev_ looped over the batch (OpenBLAS: the
//                   scipy-openblas32 wheel by default, see bench/Makefile)
//   openblas_lahqr  vendor DGEBAL + DGEHRD + DLAHQR (the port's algorithm with
//                   vendor kernels; vendor_eigvals.hpp), optional
//   eigen           Eigen 3.4 EigenSolver(H, false), one solver per thread
//
// Every implementation runs through the same std::thread pool (one matrix per
// grab, batched_cpu.hpp), except openblas_lahqr, which has its own identical
// pool. Vendor libraries run single-threaded inside it.
//
// Timing protocol, per (N, implementation, thread count): `--warmup` untimed
// runs (default 1), then the median of `--reps` timed runs (default 5) of
// wall-clock time per batch; the matrices are restored (untimed) before every
// run. Accuracy: max |dlambda| / |lambda| against reference dgeev_ (greedy
// matching) and the number of matrices bit-identical to it.
//
//   bench_cpu [--n 80 | --ns 16,32,64,80,128] [--batch 14400 | --flop-batch]
//             [--gen dpr1_log4_jitter|dpr1_log4_fixed|random|<family>|file:PATH]
//             [--seed S] [--impl ours,ref,openblas,eigen] [--threads 1,0]
//             [--reps 5] [--warmup 1] [--csv FILE]
//
//   --flop-batch  batch = 14400 * (80/N)^3 (constant N^3 work per batch), capped
//                 at --batch-cap (default 900000)
//   --threads     comma list; 0 = hardware concurrency
//   --csv         append one row per (N, impl, threads) to FILE
//
// Build: bench/Makefile (MinGW / gcc) or CMake target bench_cpu.
//   -DBENCH_HAVE_VENDOR   link vendor_openblas.cpp (openblas rows)
//   -DBENCH_HAVE_EIGEN    Eigen 3.4 on the include path (eigen row)
//   -DBENCH_NO_REFERENCE  no reference LAPACK (no ref row; accuracy is then
//                         measured against "ours")
//   -DBENCH_VENDOR_LABEL=mkl  print the vendor rows ("openblas", "openblas_lahqr") under this name
//                         (an Intel MKL build: link libmkl_rt, no reference LAPACK, no -DVENDOR_SCIPY_OPENBLAS;
//                         bench/Makefile target build/bench_cpu_mkl). The names openblas and openblas_lahqr are
//                         still accepted by --impl, mkl and mkl_lahqr as aliases.
//   -DBENCH_HAVE_MKL_LAPACKE  add the impl "mkl_lapacke": LAPACKE_dgeev (row-major-free, column-major interface of MKL)
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "bench_common.hpp"
#include "lapack_cpp/batched_cpu.hpp"

#ifndef BENCH_NO_REFERENCE
#include "bench_refkernel.hpp"
#endif
#ifdef BENCH_HAVE_VENDOR
#include "vendor_api.hpp"
#endif
#ifdef BENCH_HAVE_EIGEN
#include <Eigen/Eigenvalues>
#endif
#ifdef BENCH_HAVE_MKL_LAPACKE
#include <mkl_lapacke.h>
#endif

namespace {

struct Options {
  std::vector<int> ns = {80};
  int batch = 14400;
  bool flop_batch = false;
  int batch_cap = 900000;
  std::string gen = "dpr1_log4_jitter";
  bool seed_set = false;
  std::uint64_t seed = 1;
  std::vector<std::string> impls;
  std::vector<int> threads = {1, 0};
  int reps = 5, warmup = 1;
  std::string csv;
};

std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> v;
  std::size_t p = 0;
  while (p <= s.size()) {
    std::size_t e = s.find(',', p);
    if (e == std::string::npos) e = s.size();
    if (e > p) v.push_back(s.substr(p, e - p));
    p = e + 1;
  }
  return v;
}

#ifdef BENCH_VENDOR_LABEL
#define BENCH_STR2_(x) #x
#define BENCH_STR_(x) BENCH_STR2_(x)
const char* const kVendorLabel = BENCH_STR_(BENCH_VENDOR_LABEL);
#else
const char* const kVendorLabel = "openblas";
#endif
// the name a row is printed under
std::string shown(const std::string& impl) {
  if (impl == "openblas") return kVendorLabel;
  if (impl == "openblas_lahqr") return std::string(kVendorLabel) + "_lahqr";
  return impl;
}
// accepts the vendor label as an alias of the internal name
std::string canon(const std::string& impl) {
  if (impl == std::string(kVendorLabel)) return "openblas";
  if (impl == std::string(kVendorLabel) + "_lahqr") return "openblas_lahqr";
  return impl;
}

bool available(const std::string& impl) {
  if (impl == "ours" || impl == "ours_laqr0") return true;
#ifdef BENCH_HAVE_MKL_LAPACKE
  if (impl == "mkl_lapacke") return true;
#endif
#ifndef BENCH_NO_REFERENCE
  if (impl == "ref") return true;
#endif
#ifdef BENCH_HAVE_VENDOR
  if (impl == "openblas" || impl == "openblas_lahqr") return true;
#endif
#ifdef BENCH_HAVE_EIGEN
  if (impl == "eigen") return true;
#endif
  return false;
}

void usage(const char* prog) {
  std::printf(
      "usage: %s [--n N | --ns N1,N2,...] [--batch B | --flop-batch [--batch-cap C]]\n"
      "          [--gen dpr1_log4_jitter|dpr1_log4_fixed|random|<generators.hpp family>|file:PATH]\n"
      "          [--seed S] [--impl ours,ours_laqr0,ref,openblas,openblas_lahqr,eigen] [--threads 1,0]\n"
      "          [--reps 5] [--warmup 1] [--csv FILE]\n"
      "compiled in:", prog);
  for (const char* i : {"ours", "ours_laqr0", "ref", "openblas", "openblas_lahqr", "eigen", "mkl_lapacke"})
    if (available(i)) std::printf(" %s", shown(i).c_str());
  std::printf("\n");
}

bool parse(int argc, char** argv, Options& o) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&]() -> const char* {
      if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); return nullptr; }
      return argv[++i];
    };
    const char* v = nullptr;
    if (a == "--help" || a == "-h") { usage(argv[0]); std::exit(0); }
    else if (a == "--n") { if (!(v = need())) return false; o.ns = {std::atoi(v)}; }
    else if (a == "--ns") { if (!(v = need())) return false; o.ns.clear(); for (auto& s : split(v)) o.ns.push_back(std::atoi(s.c_str())); }
    else if (a == "--batch") { if (!(v = need())) return false; o.batch = std::atoi(v); }
    else if (a == "--flop-batch") o.flop_batch = true;
    else if (a == "--batch-cap") { if (!(v = need())) return false; o.batch_cap = std::atoi(v); }
    else if (a == "--gen") { if (!(v = need())) return false; o.gen = v; }
    else if (a == "--seed") { if (!(v = need())) return false; o.seed = std::strtoull(v, nullptr, 10); o.seed_set = true; }
    else if (a == "--impl") { if (!(v = need())) return false; o.impls = split(v); for (auto& i : o.impls) i = canon(i); }
    else if (a == "--threads") { if (!(v = need())) return false; o.threads.clear(); for (auto& s : split(v)) o.threads.push_back(std::atoi(s.c_str())); }
    else if (a == "--reps") { if (!(v = need())) return false; o.reps = std::atoi(v); }
    else if (a == "--warmup") { if (!(v = need())) return false; o.warmup = std::atoi(v); }
    else if (a == "--csv") { if (!(v = need())) return false; o.csv = v; }
    else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); usage(argv[0]); return false; }
  }
  if (o.impls.empty())
    for (const char* i : {"ours", "ref", "openblas", "eigen"})
      if (available(i)) o.impls.push_back(i);
  for (const std::string& i : o.impls)
    if (!available(i)) { std::fprintf(stderr, "implementation %s is not compiled in\n", i.c_str()); return false; }
  if (!o.seed_set) o.seed = bench::default_seed(o.gen);
  if (o.ns.empty() || o.reps < 1 || o.warmup < 0 || o.threads.empty()) return false;
  // Unique resolved thread counts, in the given order.
  std::vector<int> uniq;
  for (int t : o.threads) {
    bool dup = false;
    for (int u : uniq) dup = dup || bench::resolve_threads(u) == bench::resolve_threads(t);
    if (!dup) uniq.push_back(t);
  }
  o.threads = uniq;
  return true;
}

#ifdef BENCH_HAVE_EIGEN
// Eigen EigenSolver as a per-matrix kernel; one solver per pool thread.
int eigen_kernel(int n, double* a, int lda, double* wr, double* wi, double*) {
  thread_local Eigen::EigenSolver<Eigen::MatrixXd> solver;
  Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> M(a, n, n, Eigen::OuterStride<>(lda));
  solver.compute(M, false);
  if (solver.info() != Eigen::Success) return 1;
  const auto& ev = solver.eigenvalues();
  for (int i = 0; i < n; ++i) {
    wr[i] = ev[i].real();
    wi[i] = ev[i].imag();
  }
  return 0;
}
#endif

#ifdef BENCH_HAVE_MKL_LAPACKE
int mkl_lapacke_kernel(int n, double* a, int lda, double* wr, double* wi, double*) {
  return static_cast<int>(LAPACKE_dgeev(LAPACK_COL_MAJOR, 'N', 'N', n, a, lda, wr, wi, nullptr, 1, nullptr, 1));
}
#endif

#ifdef BENCH_HAVE_VENDOR
int vendor_kernel(int n, double* a, int lda, double* wr, double* wi, double*) {
  return vendor::dgeev_one(n, a, lda, wr, wi);
}
#endif

int laqr0_kernel(int n, double* a, int lda, double* wr, double* wi, double* work) {
  return lapack_cpp::dgeev_eigvals(n, a, lda, wr, wi, work, lapack_cpp::HqrAlgorithm::kDlaqr0);
}

// One timed run of `impl` over the whole batch with `t` threads.
int run_impl(const std::string& impl, bench::Batch& b, int t) {
  if (impl == "ours")
    return lapack_cpp::dgeev_eigvals_batched(b.batch, b.n, b.a(), b.n, b.stride_a(), b.out.wr.data(), b.out.wi.data(),
                                             b.stride_w(), b.out.info.data(), t);
  if (impl == "ours_laqr0")
    return lapack_cpp::eigvals_batched_with(
        laqr0_kernel, lapack_cpp::dgeev_eigvals_workspace(b.n, lapack_cpp::HqrAlgorithm::kDlaqr0), b.batch, b.n, b.a(),
        b.n, b.stride_a(), b.out.wr.data(), b.out.wi.data(), b.stride_w(), b.out.info.data(), t);
#ifndef BENCH_NO_REFERENCE
  if (impl == "ref") {
    const bench::RefKernel k = bench::make_ref_kernel(b.n);
    return lapack_cpp::eigvals_batched_with(k, k.lwork, b.batch, b.n, b.a(), b.n, b.stride_a(), b.out.wr.data(),
                                            b.out.wi.data(), b.stride_w(), b.out.info.data(), t);
  }
#endif
#ifdef BENCH_HAVE_MKL_LAPACKE
  if (impl == "mkl_lapacke")
    return lapack_cpp::eigvals_batched_with(mkl_lapacke_kernel, 1, b.batch, b.n, b.a(), b.n, b.stride_a(), b.out.wr.data(),
                                            b.out.wi.data(), b.stride_w(), b.out.info.data(), t);
#endif
#ifdef BENCH_HAVE_VENDOR
  if (impl == "openblas")
    return lapack_cpp::eigvals_batched_with(vendor_kernel, 1, b.batch, b.n, b.a(), b.n, b.stride_a(), b.out.wr.data(),
                                            b.out.wi.data(), b.stride_w(), b.out.info.data(), t);
  if (impl == "openblas_lahqr")
    return vendor::eigvals_batched(b.batch, b.n, b.a(), b.n, b.stride_a(), b.out.wr.data(), b.out.wi.data(),
                                   b.stride_w(), b.out.info.data(), bench::resolve_threads(t));
#endif
#ifdef BENCH_HAVE_EIGEN
  if (impl == "eigen")
    return lapack_cpp::eigvals_batched_with(eigen_kernel, 1, b.batch, b.n, b.a(), b.n, b.stride_a(), b.out.wr.data(),
                                            b.out.wi.data(), b.stride_w(), b.out.info.data(), t);
#endif
  std::fprintf(stderr, "internal: no implementation %s\n", impl.c_str());
  std::exit(2);
}

}  // namespace

int main(int argc, char** argv) {
  Options o;
  if (!parse(argc, argv, o)) return 2;
#ifdef BENCH_HAVE_VENDOR
  vendor::set_single_threaded();
#endif
  std::printf("bench_cpu: eigenvalues only, gen=%s seed=%llu reps=%d (median) warmup=%d, hardware threads=%d\n",
              o.gen.c_str(), static_cast<unsigned long long>(o.seed), o.reps, o.warmup, bench::hw_threads());
#ifdef BENCH_HAVE_VENDOR
  std::printf("  vendor: %s\n", vendor::backend_name());
#endif
#ifdef BENCH_HAVE_EIGEN
  std::printf("  Eigen %d.%d.%d\n", EIGEN_WORLD_VERSION, EIGEN_MAJOR_VERSION, EIGEN_MINOR_VERSION);
#endif
  for (const char* v : {"OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"}) {
    const char* val = std::getenv(v);
    std::printf("  %s=%s\n", v, val ? val : "(unset)");
  }
  std::FILE* csv = nullptr;
  if (!o.csv.empty()) {
    std::FILE* probe = std::fopen(o.csv.c_str(), "r");
    const bool fresh = probe == nullptr;
    if (probe) std::fclose(probe);
    csv = std::fopen(o.csv.c_str(), "a");
    if (!csv) { std::perror(o.csv.c_str()); return 2; }
    if (fresh)
      std::fprintf(csv, "gen,n,batch,impl,threads,ms_median,ms_min,ms_max,us_per_matrix,failed,speedup_vs_ref,"
                        "max_rel_vs_ref,identical,compared\n");
  }

  for (int n0 : o.ns) {
    int n = n0;
    int batch = o.batch;
    if (o.flop_batch) {
      const double b = 14400.0 * (80.0 / n) * (80.0 / n) * (80.0 / n);
      batch = static_cast<int>(std::min<double>(o.batch_cap, std::max(1.0, b + 0.5)));
    }
    std::vector<double> mats;
    if (!bench::generate_batch(o.gen, n, batch, o.seed, mats)) return 2;
    bench::Batch b(n, batch, std::move(mats));
    std::printf("\nN=%d batch=%d (%.1f MB per copy)\n", n, batch, 8.0 * b.pristine.size() / 1e6);

    // Accuracy reference: reference dgeev_ (untimed, all threads).
    bench::Result ref;
#ifndef BENCH_NO_REFERENCE
    ref = bench::compute_reference(b, 0);
    const char* refname = "reference dgeev_";
#else
    b.restore();
    run_impl("ours", b, 0);
    ref = b.out;
    const char* refname = "ours";
#endif
    std::printf("  %-15s %7s %11s %10s %10s %11s %7s %9s %12s %10s\n", "impl", "threads", "ms/batch", "min ms", "max ms",
                "us/matrix", "failed", "vs ref", "max|dl|/|l|", "identical");
    std::vector<double> ref_ms(o.threads.size(), 0.0);
    // ref first, so the speedup column can be filled
    std::vector<std::string> order;
    for (const std::string& i : o.impls) if (i == "ref") order.push_back(i);
    for (const std::string& i : o.impls) if (i != "ref") order.push_back(i);
    for (const std::string& impl : order) {
      for (std::size_t ti = 0; ti < o.threads.size(); ++ti) {
        const int t = o.threads[ti];
        const bench::Timing tm = bench::time_batch(b, o.warmup, o.reps, [&] { return run_impl(impl, b, t); });
        const bench::Delta d = bench::compare_eigs(b.n, b.batch, b.out, ref);
        if (impl == "ref") ref_ms[ti] = tm.median_ms;
        const double sp = ref_ms[ti] > 0 ? ref_ms[ti] / tm.median_ms : 0.0;
        char spb[32] = "n/a";
        if (sp > 0) std::snprintf(spb, sizeof spb, "%.2fx", sp);
        std::printf("  %-15s %7d %11.2f %10.2f %10.2f %11.2f %7d %9s %12.3e %5d/%-5d\n", shown(impl).c_str(),
                    bench::resolve_threads(t), tm.median_ms, tm.min_ms, tm.max_ms, 1000.0 * tm.median_ms / batch,
                    tm.failed, spb, d.max_rel, d.identical, d.compared);
        std::fflush(stdout);
        if (csv) {
          std::fprintf(csv, "%s,%d,%d,%s,%d,%.4f,%.4f,%.4f,%.4f,%d,%.4f,%.4e,%d,%d\n", o.gen.c_str(), n, batch,
                       shown(impl).c_str(), bench::resolve_threads(t), tm.median_ms, tm.min_ms, tm.max_ms,
                       1000.0 * tm.median_ms / batch, tm.failed, sp, d.max_rel, d.identical, d.compared);
          std::fflush(csv);
        }
      }
    }
    std::printf("  vs ref = reference dgeev_ time / this time at the same thread count; max|dl|/|l| and identical\n"
                "  against %s over matrices with info == 0 on both sides.\n", refname);
  }
  if (csv) std::fclose(csv);
  return 0;
}
