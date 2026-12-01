// Single-thread CPU baselines for the dense path.
//
// The README compares the port with reference DGEEV('N','N'). For n >= 76
// reference DGEEV does not run the algorithm the port runs: DHSEQR switches to
// the multishift DLAQR0 (and DGEHRD blocks from NH = 130 on). The like-for-like
// baseline is therefore the reference Fortran DGEBAL -> DGEHD2 -> DLAHQR
// pipeline (with DGEEV's scaling), which is what the port translates. This
// program times, on identical matrices, one thread, interleaved:
//
//   port      lapack_cpp::dgeev_eigvals (header-only, g++ -O2 -ffp-contract=off)
//   fpipe     Fortran DGEBAL('B') -> DGEHD2 -> DLAHQR(eigenvalues only), after DGEEV's DLANGE/DLASCL scaling
//   fpipe_hrd the same with blocked DGEHRD instead of DGEHD2
//   fdgeev    reference DGEEV('N','N') (DHSEQR: DLAHQR for n <= 75, DLAQR0 above)
//
// and checks port == fpipe bit for bit (all n) and port == fdgeev (n <= 75).
//
// Build: g++ -std=c++17 -O2 -ffp-contract=off -D__USE_MINGW_ANSI_STDIO=1 -Iinclude -Itests/common -Ibench \
//            bench/bench_dense_baseline.cpp $LAPACK_REF_DIR/lib/liblapack.a $LAPACK_REF_DIR/lib/libblas.a -lgfortran
// Run:   bench_dense_baseline [--gen random_normal] [--n 16,32,...] [--reps 7] [--budget 3.0] [--csv FILE]
//        --budget: seconds of the slowest variant per (n, rep) pass; sets the number of matrices.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "compare.hpp"  // pulls fortran_ref.hpp (defines xerbla_) and the port
#include "fortran_ref.hpp"
#include "generators.hpp"

namespace {
using Clock = std::chrono::steady_clock;

int fpipe(int n, double* a, double* wr, double* wi, double* scale, double* tau, double* work, bool blocked,
          int lwork) {
  const double smlnum = std::sqrt(fref::dlamch('S')) / fref::dlamch('P');
  const double bignum = 1.0 / smlnum;
  double dum = 0;
  const double anrm = fref::dlange('M', n, n, a, n, &dum);
  double cscale = 0;
  bool scalea = false;
  int ierr = 0;
  if (anrm > 0 && anrm < smlnum) { scalea = true; cscale = smlnum; }
  else if (anrm > bignum) { scalea = true; cscale = bignum; }
  if (scalea) fref::dlascl('G', 0, 0, anrm, cscale, n, n, a, n, ierr);
  int ilo, ihi, info = 0;
  fref::dgebal('B', n, a, n, ilo, ihi, scale, ierr);
  if (blocked) fref::dgehrd(n, ilo, ihi, a, n, tau, work, lwork, ierr);
  else {
    for (int i = 0; i < ilo - 1; ++i) tau[i] = 0.0;
    for (int i = std::max(ihi, 1) - 1; i < n - 1; ++i) tau[i] = 0.0;
    if (ihi - ilo + 1 > 1) fref::dgehd2(n, ilo, ihi, a, n, tau, work, ierr);
  }
  for (int i = 1; i <= ilo - 1; ++i) { wr[i - 1] = a[(i - 1) + (size_t)(i - 1) * n]; wi[i - 1] = 0.0; }
  for (int i = ihi + 1; i <= n; ++i) { wr[i - 1] = a[(i - 1) + (size_t)(i - 1) * n]; wi[i - 1] = 0.0; }
  if (ilo == ihi) { wr[ilo - 1] = a[(ilo - 1) + (size_t)(ilo - 1) * n]; wi[ilo - 1] = 0.0; }
  else { double z = 0; fref::dlahqr(false, false, n, ilo, ihi, a, n, wr, wi, ilo, ihi, &z, 1, info); }
  if (scalea) {
    const int m = n - info;
    fref::dlascl('G', 0, 0, cscale, anrm, m, 1, wr + info, std::max(m, 1), ierr);
    fref::dlascl('G', 0, 0, cscale, anrm, m, 1, wi + info, std::max(m, 1), ierr);
  }
  return info;
}

std::vector<int> parse_list(const std::string& s) {
  std::vector<int> v;
  size_t p = 0;
  while (p < s.size()) {
    size_t q = s.find(',', p);
    if (q == std::string::npos) q = s.size();
    v.push_back(std::atoi(s.substr(p, q - p).c_str()));
    p = q + 1;
  }
  return v;
}
}  // namespace

int main(int argc, char** argv) {
  std::string gname = "random_normal", csvp;
  std::vector<int> ns = {16, 32, 48, 64, 76, 80, 96, 112, 128, 160, 200, 256, 320, 400};
  int reps = 7;
  double budget = 2.0;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
    if (a == "--gen") gname = next();
    else if (a == "--n") ns = parse_list(next());
    else if (a == "--reps") reps = std::atoi(next().c_str());
    else if (a == "--budget") budget = std::atof(next().c_str());
    else if (a == "--csv") csvp = next();
  }
  const gen::Family* fam = nullptr;
  for (const gen::Family& f : gen::families())
    if (f.name == gname) fam = &f;
  if (!fam) { std::fprintf(stderr, "unknown generator %s\n", gname.c_str()); return 2; }
  std::FILE* csv = nullptr;
  if (!csvp.empty()) {
    bool fresh = true;
    if (std::FILE* p = std::fopen(csvp.c_str(), "r")) { std::fclose(p); fresh = false; }
    csv = std::fopen(csvp.c_str(), "a");
    if (fresh) std::fprintf(csv, "gen,n,matrices,variant,us_per_matrix_median,us_min,us_max,variant_over_port,bitequal_port\n");
  }
  std::printf("bench_dense_baseline: gen=%s reps=%d (median), one thread, interleaved\n", gname.c_str(), reps);
  std::printf("%5s %8s | %10s %10s %10s %10s | %9s %9s %9s | %s\n", "n", "matrices", "port", "fpipe", "fpipe_hrd", "fdgeev",
              "fpipe/port", "hrd/port", "fdgeev/port", "bit-equal port==fpipe, port==fdgeev");
  for (int n : ns) {
    // matrix count: calibrate with a tiny pass so the slowest variant takes ~budget seconds
    const size_t nn = (size_t)n * n;
    auto mk = [&](int m) { return fam->make(n, (std::uint64_t)m).a; };
    int cal = 4;
    std::vector<std::vector<double>> pool;
    {
      std::vector<double> w(nn), wr(n), wi(n), wk(lapack_cpp::dgeev_eigvals_workspace(n));
      auto a = mk(0);
      const auto t0 = Clock::now();
      for (int k = 0; k < cal; ++k) { w = a; lapack_cpp::dgeev_eigvals(n, w.data(), n, wr.data(), wi.data(), wk.data()); }
      const double per = std::chrono::duration<double>(Clock::now() - t0).count() / cal;
      cal = std::max(8, std::min(2000, (int)(budget / (1.3 * per))));
    }
    const int cnt = cal;
    pool.reserve(cnt);
    for (int m = 0; m < cnt; ++m) pool.push_back(mk(m));
    std::vector<double> w(nn), wr(n), wi(n), wr2(n), wi2(n), wr3(n), wi3(n), wr4(n), wi4(n), scale(n), tau(n),
        wk(lapack_cpp::dgeev_eigvals_workspace(n));
    std::vector<double> fwk(n + 8);
    const int lwork = 64 * n + 64;
    std::vector<double> blk(lwork);
    std::vector<double> dgwork;
    {
      double q = 0, d = 0; int info = 0;
      std::vector<double> a = pool[0];
      fref::dgeev('N', 'N', n, a.data(), n, wr.data(), wi.data(), &d, 1, &d, 1, &q, -1, info);
      dgwork.resize((size_t)std::max(1.0, q));
    }
    int bit_pipe = 0, bit_dg = 0;
    std::vector<double> tp[4];
    for (int r = -1; r < reps; ++r) {  // r = -1: warm-up pass, also the equality check
      double t[4] = {0, 0, 0, 0};
      for (int m = 0; m < cnt; ++m) {
        const std::vector<double>& a = pool[m];
        w = a;
        auto t0 = Clock::now();
        const int i1 = lapack_cpp::dgeev_eigvals(n, w.data(), n, wr.data(), wi.data(), wk.data());
        t[0] += std::chrono::duration<double>(Clock::now() - t0).count();
        w = a;
        t0 = Clock::now();
        const int i2 = fpipe(n, w.data(), wr2.data(), wi2.data(), scale.data(), tau.data(), fwk.data(), false, 0);
        t[1] += std::chrono::duration<double>(Clock::now() - t0).count();
        w = a;
        t0 = Clock::now();
        fpipe(n, w.data(), wr3.data(), wi3.data(), scale.data(), tau.data(), blk.data(), true, lwork);
        t[2] += std::chrono::duration<double>(Clock::now() - t0).count();
        w = a;
        int i4 = 0;
        double d = 0;
        t0 = Clock::now();
        fref::dgeev('N', 'N', n, w.data(), n, wr4.data(), wi4.data(), &d, 1, &d, 1, dgwork.data(), (int)dgwork.size(), i4);
        t[3] += std::chrono::duration<double>(Clock::now() - t0).count();
        if (r < 0) {
          bit_pipe += i1 == i2 && !std::memcmp(wr.data(), wr2.data(), n * 8) && !std::memcmp(wi.data(), wi2.data(), n * 8);
          bit_dg += i1 == i4 && !std::memcmp(wr.data(), wr4.data(), n * 8) && !std::memcmp(wi.data(), wi4.data(), n * 8);
        }
      }
      if (r >= 0) for (int v = 0; v < 4; ++v) tp[v].push_back(1e6 * t[v] / cnt);
    }
    double med[4], mn[4], mx[4];
    for (int v = 0; v < 4; ++v) {
      std::sort(tp[v].begin(), tp[v].end());
      med[v] = tp[v][tp[v].size() / 2]; mn[v] = tp[v].front(); mx[v] = tp[v].back();
    }
    std::printf("%5d %8d | %10.1f %10.1f %10.1f %10.1f | %9.3f %9.3f %9.3f | %d/%d, %d/%d\n", n, cnt, med[0], med[1],
                med[2], med[3], med[1] / med[0], med[2] / med[0], med[3] / med[0], bit_pipe, cnt, bit_dg, cnt);
    std::fflush(stdout);
    if (csv) {
      const char* names[4] = {"port", "fpipe", "fpipe_hrd", "fdgeev"};
      for (int v = 0; v < 4; ++v)
        std::fprintf(csv, "%s,%d,%d,%s,%.2f,%.2f,%.2f,%.4f,%d\n", gname.c_str(), n, cnt, names[v], med[v], mn[v], mx[v],
                     med[v] / med[0], v == 1 ? bit_pipe : v == 3 ? bit_dg : -1);
      std::fflush(csv);
    }
  }
  std::printf("columns are microseconds per matrix (median over reps); fpipe/port > 1 means the port is faster.\n");
  if (csv) std::fclose(csv);
  return 0;
}
