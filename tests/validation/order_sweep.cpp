// Order sweep: the C++ port against the reference LAPACK 3.12 Fortran, for every matrix order in a range, on a
// documented set of generator families with a documented seed. Replaces the unlogged sweep whose counts
// ("2,550 matrices for 2 <= n <= 75 and 730 for 76 <= n <= 400") could not be reproduced.
//
// For every (order n, family f, replicate k) it builds the matrix with the portable generator of tests/common
// (gen::families(): the matrix depends only on (family, n, seed), never on the platform or the standard library),
// with seed = SEED * 1000003 + k, and compares the port (lapack_cpp::dgeev_eigvals) with
//   (a) the Fortran pipeline DGEBAL -> DGEHD2 -> DLAHQR (cmp::pipeline_reference), and
//   (b) reference DGEEV('N','N') (cmp::dgeev_reference),
// bit for bit on info, wr and wi. Expected: (a) identical for every order; (b) identical for n <= 75 (DGEEV calls
// the same DLAHQR); for n > 75 DGEEV uses DLAQR0 and only a small difference is expected, which is measured
// (matched eigenvalues, cmp::match_eigenvalues).
//
// Counts (exact, printed at the start of the log and checked at the end):
//   low range   2 <= n <= LO_MAX (75)        : (LO_MAX - 1) orders x F families x N_LO replicates
//   high range  LO_MAX < n <= HI_MAX (400)   : orders LO_MAX+1, LO_MAX+1+HI_STEP, ... <= HI_MAX, x F x N_HI
// Defaults: F = 5 families, N_LO = 10, N_HI = 2, HI_STEP = 1  ->  74 x 5 x 10 = 3,700 and 325 x 5 x 2 = 3,250,
// 6,950 matrices in all.
//
//   order_sweep [--out PREFIX] [--seed S] [--families a,b,c] [--lo-max 75] [--hi-max 400] [--n-lo 10] [--n-hi 2]
//               [--hi-step 1] [--min-n 2] [--quick]
// PREFIX.txt is the log (also printed), PREFIX.csv one row per matrix. Default PREFIX results/dense_validation/order_sweep_full
// (--quick: order_sweep_quick, N_LO = 1, N_HI = 1, HI_STEP = 60, HI_MAX = 200: a smoke run in seconds).
// Exit status 0 iff (a) holds everywhere, (b) holds for n <= 75, and all counts match.
//
// Multishift mode (--alg laqr0): the port runs lapack_cpp::dgeev_eigvals with HqrAlgorithm::kDlaqr0, which must equal
// reference DGEEV('N','N') (workspace-query LWORK) bit for bit on info, wr and wi at EVERY order; the pipeline comparison
// is not made. Extra options:
//   --bin FILE    also run every matrix of FILE (int32 n, int32 count, count*n*n doubles; repeatable), e.g. the DDRVEV
//                 types written by gen_lapack_types
//   --lwork3n     also run reference DGEEV with LWORK = 3N and count the matrices whose bits differ from the query-LWORK run
// A family name ending in '*' selects every family with that prefix (e.g. dpr1_*). Matrices that reach a branch the port
// does not have (unported.hpp) are counted per code and fail the run. Exit status 0 iff every matrix is identical.
//
// Build (tests/validation/Makefile, target build/order_sweep, or by hand):
//   g++ -std=c++17 -O2 -ffp-contract=off -D__USE_MINGW_ANSI_STDIO=1 -Iinclude -Itests/common -Ibench
//       tests/validation/order_sweep.cpp $LAPACK_REF_DIR/lib/liblapack.a $LAPACK_REF_DIR/lib/libblas.a -lgfortran
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <string>
#include <vector>

#include "compare.hpp"
#include "generators.hpp"

namespace {

struct Tee {
  std::FILE* f = nullptr;
  void printf(const char* fmt, ...);
};
void Tee::printf(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  va_list ap2;
  va_copy(ap2, ap);
  std::vprintf(fmt, ap);
  if (f) std::vfprintf(f, fmt, ap2);
  va_end(ap2);
  va_end(ap);
}

bool bits_equal(const double* a, const double* b, int n) { return std::memcmp(a, b, sizeof(double) * n) == 0; }

std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> v;
  std::string cur;
  for (char c : s) {
    if (c == ',') { v.push_back(cur); cur.clear(); }
    else cur += c;
  }
  if (!cur.empty()) v.push_back(cur);
  return v;
}

struct Gate {
  long count = 0, equal = 0, unp_dgehrd = 0, unp_dormqr = 0, unp_dlaqr4 = 0, info_port_nz = 0, info_dgeev_nz = 0,
       differs_from_lahqr = 0, lwork3n_differs = 0;
  void add(const Gate& o) {
    count += o.count; equal += o.equal; unp_dgehrd += o.unp_dgehrd; unp_dormqr += o.unp_dormqr; unp_dlaqr4 += o.unp_dlaqr4;
    info_port_nz += o.info_port_nz; info_dgeev_nz += o.info_dgeev_nz; differs_from_lahqr += o.differs_from_lahqr;
    lwork3n_differs += o.lwork3n_differs;
  }
};

// Reference DGEEV('N','N') with LWORK = 3N (the documented minimum).
int dgeev_lwork3n(int n, const double* a_in, int lda, std::vector<double>& wr, std::vector<double>& wi) {
  std::vector<double> a(a_in, a_in + static_cast<std::size_t>(lda) * n), work(3 * static_cast<std::size_t>(n));
  wr.assign(n, cmp::kSentinel);
  wi.assign(n, cmp::kSentinel);
  double dummy = 0.0;
  int info = 0;
  fref::dgeev('N', 'N', n, a.data(), lda, wr.data(), wi.data(), &dummy, 1, &dummy, 1, work.data(), 3 * n, info);
  return info;
}

// One matrix of the multishift mode.
void gate_case(int n, const double* a, int lda, bool lwork3n, Gate& g, std::vector<std::string>& problems,
               const std::string& what, std::FILE* csv) {
  namespace lc = lapack_cpp;
  const std::size_t sz = static_cast<std::size_t>(lda) * n;
  std::vector<double> w(a, a + sz), wr(n, cmp::kSentinel), wi(n, cmp::kSentinel),
      work(lc::dgeev_eigvals_workspace(n, lc::HqrAlgorithm::kDlaqr0));
  const int info = lc::dgeev_eigvals(n, w.data(), lda, wr.data(), wi.data(), work.data(), lc::HqrAlgorithm::kDlaqr0);
  std::vector<double> rwr, rwi;
  const int rinfo = cmp::dgeev_reference(n, a, lda, rwr, rwi);
  const bool eq = info == rinfo && bits_equal(wr.data(), rwr.data(), n) && bits_equal(wi.data(), rwi.data(), n);
  ++g.count;
  g.equal += eq;
  g.unp_dgehrd += info == lc::kUnportedDgehrdBlocked;
  g.unp_dormqr += info == lc::kUnportedDormqrBlocked;
  g.unp_dlaqr4 += info == lc::kUnportedDlaqr4;
  g.info_port_nz += info > 0;
  g.info_dgeev_nz += rinfo != 0;
  // Does the multishift result differ at all from the DLAHQR path? (Evidence that the path was exercised.)
  std::vector<double> w2(a, a + sz), wr2(n, cmp::kSentinel), wi2(n, cmp::kSentinel), work2(lc::dgeev_eigvals_workspace(n));
  lc::dgeev_eigvals(n, w2.data(), lda, wr2.data(), wi2.data(), work2.data());
  g.differs_from_lahqr += !(bits_equal(wr.data(), wr2.data(), n) && bits_equal(wi.data(), wi2.data(), n));
  int l3 = -1;
  if (lwork3n) {
    std::vector<double> xwr, xwi;
    const int xinfo = dgeev_lwork3n(n, a, lda, xwr, xwi);
    l3 = !(xinfo == rinfo && bits_equal(xwr.data(), rwr.data(), n) && bits_equal(xwi.data(), rwi.data(), n));
    g.lwork3n_differs += l3;
  }
  std::fprintf(csv, "%d,%s,%d,%d,%d,%d\n", n, what.c_str(), info, rinfo, (int)eq, l3);
  if (!eq && problems.size() < 50) {
    char buf[256];
    std::snprintf(buf, sizeof buf, "MISMATCH n=%d %s info_port=%d info_dgeev=%d", n, what.c_str(), info, rinfo);
    problems.push_back(buf);
  }
}

struct Agg {
  long count = 0, pipe_eq = 0, dgeev_eq = 0, info_port_nz = 0, info_dgeev_nz = 0, info_differs = 0;
  double max_abs = 0, max_rel = 0;  // matched difference port vs DGEEV, only where both have info == 0 and the bits differ
  long differ_with_info0 = 0;
};

}  // namespace

int main(int argc, char** argv) {
  std::string prefix, tag;
  std::string fam_arg = "random_normal,dpr1_lin_s1_d1,dpr1_wide7_s0.1,graded_mild,sparse_random";
  std::uint64_t seed = 20261012;
  int lo_max = 75, hi_max = 400, n_lo = 10, n_hi = 2, hi_step = 1, min_n = 2;
  bool quick = false, lwork3n = false;
  std::string alg = "lahqr";
  std::vector<std::string> bins;
  for (int i = 1; i < argc; ++i) {
    auto is = [&](const char* s) { return !std::strcmp(argv[i], s) && i + 1 < argc; };
    if (is("--out")) prefix = argv[++i];
    else if (is("--seed")) seed = std::strtoull(argv[++i], nullptr, 10);
    else if (is("--families")) fam_arg = argv[++i];
    else if (is("--lo-max")) lo_max = std::atoi(argv[++i]);
    else if (is("--hi-max")) hi_max = std::atoi(argv[++i]);
    else if (is("--n-lo")) n_lo = std::atoi(argv[++i]);
    else if (is("--n-hi")) n_hi = std::atoi(argv[++i]);
    else if (is("--hi-step")) hi_step = std::atoi(argv[++i]);
    else if (is("--min-n")) min_n = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--quick")) quick = true;
    else if (is("--alg")) alg = argv[++i];
    else if (is("--bin")) bins.push_back(argv[++i]);
    else if (!std::strcmp(argv[i], "--lwork3n")) lwork3n = true;
    else { std::fprintf(stderr, "unknown or incomplete option %s\n", argv[i]); return 2; }
  }
  if (quick) {  // every low order once, every 60th high order once: 74 x 5 + 3 x 5 = 385 matrices
    hi_step = 60;
    n_lo = 1;
    n_hi = 1;
    hi_max = std::min(hi_max, 200);
  }
  if (prefix.empty())
    prefix = std::string("results/dense_validation/order_sweep_") + (alg == "laqr0" ? "laqr0_" : "") + (quick ? "quick" : "full");
  if (min_n < 2 || lo_max < min_n || hi_max < lo_max || n_lo < 1 || n_hi < 0 || hi_step < 1) { std::fprintf(stderr, "bad range\n"); return 2; }

  if (alg != "lahqr" && alg != "laqr0") { std::fprintf(stderr, "bad --alg %s\n", alg.c_str()); return 2; }
  std::vector<const gen::Family*> fams;
  for (const std::string& name : split(fam_arg)) {
    const bool prefix_match = !name.empty() && name.back() == '*';
    bool any = false;
    for (const gen::Family& f : gen::families()) {
      if (prefix_match ? f.name.compare(0, name.size() - 1, name, 0, name.size() - 1) != 0 : f.name != name) continue;
      any = true;
      bool have = false;
      for (const gen::Family* g : fams) have = have || g == &f;
      if (!have) fams.push_back(&f);
    }
    if (!any) { std::fprintf(stderr, "unknown family %s\n", name.c_str()); return 2; }
  }
  Tee T;
  T.f = std::fopen((prefix + ".txt").c_str(), "w");
  if (!T.f) { std::perror((prefix + ".txt").c_str()); return 2; }
  std::FILE* csv = std::fopen((prefix + ".csv").c_str(), "w");
  if (!csv) { std::perror((prefix + ".csv").c_str()); return 2; }
  if (alg == "laqr0") {
    std::fprintf(csv, "n,source,info_port,info_dgeev,bit_eq_dgeev,lwork3n_differs\n");
    T.printf("order sweep, multishift mode (port DLAQR0 path vs reference DGEEV, bit for bit)\n");
#ifdef __VERSION__
    T.printf("compiler: %s\n", __VERSION__);
#endif
    T.printf("families (%zu):", fams.size());
    for (const gen::Family* f : fams) T.printf(" %s", f->name.c_str());
    T.printf("\norders %d..%d with %d replicates, %d..%d step %d with %d replicates; seed = %llu * 1000003 + k; %zu bin files\n",
             min_n, lo_max, n_lo, lo_max + 1, hi_max, hi_step, n_hi, static_cast<unsigned long long>(seed), bins.size());
    std::vector<std::string> problems;
    std::map<std::string, Gate> by;  // "a: n <= 75" / "b: n > 75", per source
    const auto t0 = std::chrono::steady_clock::now();
    long expect = 0;
    auto key = [](int n, const std::string& s) { return std::string(n > 75 ? "n>75  " : "n<=75 ") + s; };
    auto run = [&](int from, int to, int step, int reps) {
      for (int n = from; n <= to; n += step) {
        for (const gen::Family* fam : fams) {
          for (int k = 0; k < reps; ++k) {
            const std::uint64_t s = seed * 1000003ull + static_cast<std::uint64_t>(k);
            const gen::TestMatrix tm = fam->make(n, s);
            gate_case(n, tm.a.data(), tm.lda, lwork3n, by[key(n, fam->name)], problems,
                      fam->name + " replicate " + std::to_string(k), csv);
            ++expect;
          }
        }
        std::fflush(stdout);
      }
    };
    run(min_n, lo_max, 1, n_lo);
    run(lo_max + 1, hi_max, hi_step, n_hi);
    for (const std::string& file : bins) {
      std::FILE* f = std::fopen(file.c_str(), "rb");
      if (!f) { std::perror(file.c_str()); return 2; }
      int hdr[2];
      if (std::fread(hdr, sizeof(int), 2, f) != 2) { std::fprintf(stderr, "bad file %s\n", file.c_str()); return 2; }
      const int n = hdr[0], cnt = hdr[1];
      std::vector<double> A(static_cast<std::size_t>(n) * n);
      const std::string base = file.substr(file.find_last_of("/\\") + 1);
      for (int m = 0; m < cnt; ++m) {
        if (std::fread(A.data(), sizeof(double), A.size(), f) != A.size()) { std::fprintf(stderr, "short file %s\n", file.c_str()); return 2; }
        gate_case(n, A.data(), n, lwork3n, by[key(n, "ddrvev type " + std::to_string(100 + m % 21 + 1).substr(1))], problems,
                  base + " matrix " + std::to_string(m), csv);
        ++expect;
      }
      std::fclose(f);
    }
    std::fclose(csv);
    T.printf("\n  %-36s %8s %8s %8s %8s %8s %6s %6s %9s %9s\n", "range / source", "matrices", "==DGEEV", "unp.hrd", "unp.mqr",
             "unp.qr4", "info>0", "dg!=0", "!=lahqr", "3N!=query");
    Gate all[2];
    for (const auto& kv : by) {
      const Gate& g = kv.second;
      all[kv.first[1] == '>'].add(g);
      T.printf("  %-36s %8ld %8ld %8ld %8ld %8ld %6ld %6ld %9ld %9ld\n", kv.first.c_str(), g.count, g.equal, g.unp_dgehrd,
               g.unp_dormqr, g.unp_dlaqr4, g.info_port_nz, g.info_dgeev_nz, g.differs_from_lahqr, g.lwork3n_differs);
    }
    long total = 0, equal = 0, unp = 0;
    for (int hi = 0; hi < 2; ++hi) {
      const Gate& g = all[hi];
      T.printf("  %-36s %8ld %8ld %8ld %8ld %8ld %6ld %6ld %9ld %9ld\n", hi ? "ALL n>75" : "ALL n<=75", g.count, g.equal,
               g.unp_dgehrd, g.unp_dormqr, g.unp_dlaqr4, g.info_port_nz, g.info_dgeev_nz, g.differs_from_lahqr, g.lwork3n_differs);
      total += g.count;
      equal += g.equal;
      unp += g.unp_dgehrd + g.unp_dormqr + g.unp_dlaqr4;
    }
    T.printf("\nSUMMARY: %ld matrices; port == reference DGEEV: %ld; unported branch reached: %ld; LWORK=3N %s; %.0f s\n", total,
             equal, unp, lwork3n ? "compared (last column)" : "not run",
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    for (const std::string& p : problems) T.printf("%s\n", p.c_str());
    const bool ok = total == expect && equal == total && unp == 0;
    T.printf("%s\n", ok ? "PASS" : "FAIL");
    std::fclose(T.f);
    return ok ? 0 : 1;
  }
  if (!bins.empty() || lwork3n) { std::fprintf(stderr, "--bin and --lwork3n need --alg laqr0\n"); return 2; }
  std::fprintf(csv, "n,family,replicate,seed,info_port,info_pipeline,info_dgeev,bit_eq_pipeline,bit_eq_dgeev,max_abs_diff_dgeev,max_rel_diff_dgeev\n");

  // Exact counts.
  std::vector<int> lo_orders, hi_orders;
  for (int n = min_n; n <= lo_max; ++n) lo_orders.push_back(n);
  for (int n = lo_max + 1; n <= hi_max; n += hi_step) hi_orders.push_back(n);
  const long F = static_cast<long>(fams.size());
  const long expect_lo = static_cast<long>(lo_orders.size()) * F * n_lo;
  const long expect_hi = static_cast<long>(hi_orders.size()) * F * n_hi;
  const std::time_t now = std::time(nullptr);
  char stamp[64];
  std::strftime(stamp, sizeof stamp, "%Y-%m-%d %H:%M:%S", std::localtime(&now));
  T.printf("order sweep, run %s\n", stamp);
#ifdef __VERSION__
  T.printf("compiler: %s\n", __VERSION__);
#endif
  T.printf("generator: tests/common/generators.hpp (portable RNG, tests/common/test_util.hpp); matrix(family, n, k) = family.make(n, seed), seed = %llu * 1000003 + k\n",
           static_cast<unsigned long long>(seed));
  T.printf("families (%ld):", F);
  for (const gen::Family* f : fams) T.printf(" %s", f->name.c_str());
  T.printf("\n");
  T.printf("low range : n = %d..%d (%zu orders) x %ld families x %d replicates = %ld matrices\n", min_n, lo_max, lo_orders.size(), F, n_lo, expect_lo);
  T.printf("high range: n = %d..%d step %d (%zu orders) x %ld families x %d replicates = %ld matrices\n", lo_max + 1, hi_max, hi_step,
           hi_orders.size(), F, n_hi, expect_hi);
  T.printf("total %ld matrices\n\n", expect_lo + expect_hi);
  std::fflush(stdout);

  std::map<std::string, Agg> by_family_lo, by_family_hi;
  Agg all_lo, all_hi;
  std::vector<std::string> problems;
  long done = 0;
  const auto t_start = std::chrono::steady_clock::now();
  auto run_range = [&](const std::vector<int>& orders, int reps, bool high) {
    for (int n : orders) {
      for (const gen::Family* fam : fams) {
        for (int k = 0; k < reps; ++k) {
          const std::uint64_t s = seed * 1000003ull + static_cast<std::uint64_t>(k);
          gen::TestMatrix tm = fam->make(n, s);
          const double* a = tm.a.data();
          std::vector<double> w(tm.a), wr(n), wi(n), work(lapack_cpp::dgeev_eigvals_workspace(n));
          std::fill(wr.begin(), wr.end(), cmp::kSentinel);
          std::fill(wi.begin(), wi.end(), cmp::kSentinel);
          const int info_port = lapack_cpp::dgeev_eigvals(n, w.data(), tm.lda, wr.data(), wi.data(), work.data());
          cmp::Stages st;
          cmp::pipeline_reference(n, a, tm.lda, st);
          const bool eq_pipe = info_port == st.info && bits_equal(wr.data(), st.wr.data(), n) && bits_equal(wi.data(), st.wi.data(), n);
          std::vector<double> rwr, rwi;
          const int info_dge = cmp::dgeev_reference(n, a, tm.lda, rwr, rwi);
          const bool eq_dge = info_port == info_dge && bits_equal(wr.data(), rwr.data(), n) && bits_equal(wi.data(), rwi.data(), n);
          double mabs = 0, mrel = 0;
          if (!eq_dge && info_port == 0 && info_dge == 0) {
            std::vector<int> perm;
            std::vector<double> dist;
            cmp::match_eigenvalues(n, wr.data(), wi.data(), rwr.data(), rwi.data(), perm, dist);
            for (int i = 0; i < n; ++i) {
              mabs = std::max(mabs, dist[i]);
              const double mag = std::hypot(rwr[perm[i]], rwi[perm[i]]);
              mrel = std::max(mrel, mag > 0 ? dist[i] / mag : dist[i]);
            }
          }
          std::fprintf(csv, "%d,%s,%d,%llu,%d,%d,%d,%d,%d,%.3e,%.3e\n", n, fam->name.c_str(), k, static_cast<unsigned long long>(s), info_port, st.info,
                       info_dge, (int)eq_pipe, (int)eq_dge, mabs, mrel);
          for (Agg* g : {&(high ? by_family_hi : by_family_lo)[fam->name], high ? &all_hi : &all_lo}) {
            ++g->count;
            g->pipe_eq += eq_pipe;
            g->dgeev_eq += eq_dge;
            g->info_port_nz += info_port != 0;
            g->info_dgeev_nz += info_dge != 0;
            g->info_differs += info_port != info_dge;
            if (!eq_dge && info_port == 0 && info_dge == 0) {
              ++g->differ_with_info0;
              g->max_abs = std::max(g->max_abs, mabs);
              g->max_rel = std::max(g->max_rel, mrel);
            }
          }
          char buf[200];
          if (!eq_pipe) {
            std::snprintf(buf, sizeof buf, "PIPELINE MISMATCH n=%d family=%s replicate=%d seed=%llu info_port=%d info_pipeline=%d", n, fam->name.c_str(), k,
                          static_cast<unsigned long long>(s), info_port, st.info);
            problems.push_back(buf);
          }
          if (!high && !eq_dge) {
            std::snprintf(buf, sizeof buf, "DGEEV MISMATCH (n<=%d) n=%d family=%s replicate=%d seed=%llu info_port=%d info_dgeev=%d", lo_max, n, fam->name.c_str(), k,
                          static_cast<unsigned long long>(s), info_port, info_dge);
            problems.push_back(buf);
          }
          ++done;
        }
      }
      if (done % 500 < static_cast<long>(F) * reps) {
        std::printf("  ... n=%d, %ld matrices done, %.0f s\n", n, done, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
        std::fflush(stdout);
      }
    }
  };
  run_range(lo_orders, n_lo, false);
  run_range(hi_orders, n_hi, true);
  std::fclose(csv);
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

  auto report = [&](const char* title, const std::map<std::string, Agg>& by, const Agg& all, const char* dgeev_expect) {
    T.printf("%s\n", title);
    T.printf("  %-24s %8s %12s %12s %9s %9s %9s %12s %12s\n", "family", "matrices", "==pipeline", "==DGEEV", "info!=0", "dgeev!=0", "info diff", "max abs diff", "max rel diff");
    auto line = [&](const std::string& name, const Agg& g) {
      T.printf("  %-24s %8ld %12ld %12ld %9ld %9ld %9ld %12.3e %12.3e\n", name.c_str(), g.count, g.pipe_eq, g.dgeev_eq, g.info_port_nz, g.info_dgeev_nz,
               g.info_differs, g.max_abs, g.max_rel);
    };
    for (const auto& kv : by) line(kv.first, kv.second);
    line("ALL", all);
    T.printf("  (==pipeline: wr, wi, info bit for bit with DGEBAL/DGEHD2/DLAHQR; ==DGEEV: bit for bit with reference DGEEV, %s;\n", dgeev_expect);
    T.printf("   max diffs: over matrices where DGEEV differs and both returned info 0, after matching the eigenvalues; absolute and relative to |lambda|)\n\n");
  };
  report("Low range (DGEEV and the pipeline run the same DLAHQR: bit identity expected for both)", by_family_lo, all_lo, "expected for all");
  report("High range (DGEEV uses DLAQR0: only the pipeline is expected to be identical)", by_family_hi, all_hi, "not expected");

  const long total = all_lo.count + all_hi.count;
  bool ok = true;
  if (all_lo.count != expect_lo || all_hi.count != expect_hi) { T.printf("COUNT MISMATCH: ran %ld + %ld, expected %ld + %ld\n", all_lo.count, all_hi.count, expect_lo, expect_hi); ok = false; }
  T.printf("SUMMARY: %ld matrices (%ld with n <= %d, %ld above); port == Fortran DGEBAL/DGEHD2/DLAHQR pipeline: %ld of %ld; port == reference DGEEV for n <= %d: %ld of %ld;\n",
           total, all_lo.count, lo_max, all_hi.count, all_lo.pipe_eq + all_hi.pipe_eq, total, lo_max, all_lo.dgeev_eq, all_lo.count);
  T.printf("         for n > %d: port == DGEEV on %ld of %ld matrices, max matched difference %.3e absolute, %.3e relative; info != 0: port %ld, DGEEV %ld; %.0f s\n",
           lo_max, all_hi.dgeev_eq, all_hi.count, all_hi.max_abs, all_hi.max_rel, all_lo.info_port_nz + all_hi.info_port_nz,
           all_lo.info_dgeev_nz + all_hi.info_dgeev_nz, secs);
  for (const std::string& p : problems) T.printf("%s\n", p.c_str());
  if (!problems.empty()) ok = false;
  T.printf("%s\n", ok ? "PASS" : "FAIL");
  std::fclose(T.f);
  return ok ? 0 : 1;
}
