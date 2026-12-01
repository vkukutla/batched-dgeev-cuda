// Unit test: lapack_cpp::dgebal vs reference DGEBAL, bit for bit.
//
// Refs:    [PR69], [JLL14], [LAP12]
//
// Compares A, ILO, IHI, SCALE and INFO exactly (whole buffers, so a stray
// write to the lda padding or past SCALE(N) is caught) for jobs N/P/S/B over
// kSizes, 10 seeds, lda = n and lda = n + 3, on these matrix families:
//   random        dense N(0,1)
//   triangular    permuted block upper-triangular [T1 X Y; 0 B Z; 0 0 T2]
//                 (isolatable eigenvalues; exercises the porting note 6 loops)
//   sparse        random sparsity, 2%..60% density
//   zero-rowcol   rows/columns that are zero off the diagonal, or zero outright
//   graded        row and column scalings 10^(+-150), 2^(+-500), 10^(-300..300)
//   extreme       whole matrix scaled to 1e-320 .. 1e300
//   dpr1          real block form A - b c^T / d with poles spread over 1e6..1e10
//   nan/inf       any of the above with NaN or Inf injected (INFO = -3)
// plus argument-error cases (the reference XERBLA is the non-stopping one from
// fortran_ref.hpp, porting note 18) and a few hand-built matrices.
//
// Additional targeted cases: test_guard_matrices, 2x2
// matrices at the edge of the double range, each run through run_case (A, ILO,
// IHI, SCALE and INFO bit for bit against the reference). The random families
// above never reach these guards, because they need entries near 1e-324 or
// 1e300 next to a zero diagonal. Each matrix is listed with the guard term it
// pins; deleting that term changes the reference's answer on it (verified by
// compiling this test against a header with the term removed).
#ifndef _WIN32
#include <unistd.h>  // alarm()
#endif

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "fortran_ref.hpp"
#include "lapack_cpp/dgebal.hpp"
#include "test_util.hpp"

namespace lc = lapack_cpp;
using tu::Rng;

namespace {

using Dense = std::vector<double>;  // n x n, column-major, lda = n

inline double& at(Dense& a, int n, int i, int j) { return a[i + static_cast<std::size_t>(j) * n]; }
inline double at(const Dense& a, int n, int i, int j) { return a[i + static_cast<std::size_t>(j) * n]; }

// Coverage counters: the tests must really reach the interesting paths.
struct Coverage {
  long runs = 0, permuted = 0, scaled = 0, triangular_return = 0, nan_info = 0;
} cov;

// ---- one comparison ---------------------------------------------------------
// Runs both implementations on the same buffer (dense n x n embedded in lda =
// n + pad with random padding) and compares everything observable.
void run_case(char job, int n, const Dense& dense, int pad, Rng& rng, const char* family, int seed) {
  const int lda = n + pad;
  std::vector<double> ac(static_cast<std::size_t>(lda) * (n > 0 ? n : 1));
  for (double& v : ac) v = rng.normal();  // padding rows get junk that must not change
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) ac[i + static_cast<std::size_t>(j) * lda] = at(dense, n, i, j);
  std::vector<double> af = ac;

  // SCALE gets sentinel values, plus two extra entries that must stay untouched.
  const double kSentinel = -5.5;
  std::vector<double> sc(n + 2, kSentinel), sf(n + 2, kSentinel);
  int ilo_c = -111, ihi_c = -222, info_c = 12345;
  int ilo_f = -111, ihi_f = -222, info_f = 12345;

  lc::dgebal(job, n, ac.data(), lda, ilo_c, ihi_c, sc.data(), info_c);
  fref::reset_xerbla();
  fref::dgebal(job, n, af.data(), lda, ilo_f, ihi_f, sf.data(), info_f);

  const char* ctx = family;
  CHECK(info_c == info_f, "%s job=%c n=%d pad=%d seed=%d: info %d vs %d", ctx, job, n, pad, seed,
        info_c, info_f);
  CHECK(ilo_c == ilo_f, "%s job=%c n=%d pad=%d seed=%d: ilo %d vs %d", ctx, job, n, pad, seed, ilo_c,
        ilo_f);
  CHECK(ihi_c == ihi_f, "%s job=%c n=%d pad=%d seed=%d: ihi %d vs %d", ctx, job, n, pad, seed, ihi_c,
        ihi_f);
  const long da = tu::first_diff(ac.data(), af.data(), ac.size());
  CHECK(da < 0, "%s job=%c n=%d pad=%d seed=%d: A differs first at flat index %ld (%.17g vs %.17g)", ctx,
        job, n, pad, seed, da, da < 0 ? 0.0 : ac[da], da < 0 ? 0.0 : af[da]);
  const long ds = tu::first_diff(sc.data(), sf.data(), sc.size());
  CHECK(ds < 0, "%s job=%c n=%d pad=%d seed=%d: scale differs first at %ld (%.17g vs %.17g)", ctx, job,
        n, pad, seed, ds, ds < 0 ? 0.0 : sc[ds], ds < 0 ? 0.0 : sf[ds]);

  // The reference calls XERBLA exactly when INFO < 0, with the argument number.
  if (info_f < 0) {
    CHECK(fref::g_xerbla.count == 1 && fref::g_xerbla.info == -info_f &&
              std::strcmp(fref::g_xerbla.name, "DGEBAL") == 0,
          "%s: reference xerbla record count=%d info=%d name=%s for dgebal info=%d", ctx,
          fref::g_xerbla.count, fref::g_xerbla.info, fref::g_xerbla.name, info_f);
  } else {
    CHECK(fref::g_xerbla.count == 0, "%s: unexpected xerbla call", ctx);
  }

  // Bookkeeping (from the reference result).
  ++cov.runs;
  if (info_f == -3) ++cov.nan_info;
  if (info_f == 0) {
    if (lc::lsame(job, 'N')) {
      // nothing to count
    } else {
      if (ilo_f > 1 || ihi_f < n) ++cov.permuted;
      if (ilo_f == 1 && ihi_f == 1 && n > 1) ++cov.triangular_return;
      if (!lc::lsame(job, 'P')) {
        for (int i = ilo_f; i <= ihi_f; ++i)
          if (sf[i - 1] != 1.0) {
            ++cov.scaled;
            break;
          }
      }
    }
  }
}

// ---- generators --------------------------------------------------------------
Dense gen_random(int n, Rng& rng) {
  Dense a(static_cast<std::size_t>(n) * n);
  for (double& v : a) v = rng.normal();
  return a;
}

std::vector<int> random_perm(int n, Rng& rng) {
  std::vector<int> p(n);
  for (int i = 0; i < n; ++i) p[i] = i;
  for (int i = n - 1; i > 0; --i) {
    const int j = rng.uniform_int(0, i);
    const int t = p[i];
    p[i] = p[j];
    p[j] = t;
  }
  return p;
}

// P^T M P for a random permutation, so the structure is hidden from the search.
Dense permute_sym(const Dense& m, int n, Rng& rng) {
  const std::vector<int> p = random_perm(n, rng);
  Dense a(m.size());
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) at(a, n, i, j) = at(m, n, p[i], p[j]);
  return a;
}

// [T1 X Y; 0 B Z; 0 0 T2] (T1, T2 upper triangular), hidden by a random
// symmetric permutation so the search must find the structure.
//   shape  0 random n1, n2     1 fully upper triangular (B empty, T2 empty)
//          2 T2 = everything   3 n1 = n2 = n/3, dense B in the middle
//          4 random, <= n/2 each   5 no B (T1 and T2 fill the matrix)
//   sparse zero out a random fraction of the allowed off-diagonal entries
//   lower  transpose first: the column search does the work instead of the rows
Dense gen_block_triangular(int n, Rng& rng, int shape, bool sparse, bool lower) {
  int n1 = 0, n2 = 0;
  switch (shape % 6) {
    case 0: n1 = rng.uniform_int(0, n); n2 = rng.uniform_int(0, n - n1); break;
    case 1: n1 = n; break;
    case 2: n2 = n; break;
    case 3: n1 = n / 3; n2 = n / 3; break;
    case 4: n1 = rng.uniform_int(0, n / 2); n2 = rng.uniform_int(0, n / 2); break;
    case 5: n1 = n / 2; n2 = n - n / 2; break;
  }
  const int nb = n - n1 - n2;
  Dense m(static_cast<std::size_t>(n) * n, 0.0);
  const double keep = sparse ? rng.uniform(0.2, 0.9) : 1.0;
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      const bool in_t1 = i < n1 && j < n1;
      const bool in_t2 = i >= n1 + nb && j >= n1 + nb;
      bool nonzero;
      if (in_t1 || in_t2) nonzero = i <= j;                    // upper triangular
      else if (i >= n1 && j < n1) nonzero = false;             // zero block below T1 and B
      else if (i >= n1 + nb && j < n1 + nb) nonzero = false;   // zero block left of T2
      else nonzero = true;                                     // X, Y, Z, B
      if (nonzero && (i == j || rng.uniform(0.0, 1.0) < keep)) at(m, n, i, j) = rng.normal();
    }
  }
  if (lower) {
    Dense t(m.size());
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) at(t, n, i, j) = at(m, n, j, i);
    m = t;
  }
  return permute_sym(m, n, rng);
}

Dense gen_sparse(int n, Rng& rng) {
  const double density = rng.uniform(0.02, 0.6);
  Dense a(static_cast<std::size_t>(n) * n, 0.0);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      if (i == j || rng.uniform(0.0, 1.0) < density) at(a, n, i, j) = rng.normal();
  return a;
}

// Random matrix with some rows/columns zero off the diagonal, and some zero
// outright (so DNRM2 gives C == 0 or R == 0 and the CYCLE at dgebal.f:354 runs).
Dense gen_zero_rowcol(int n, Rng& rng, int flavor) {
  Dense a = gen_random(n, rng);
  if (flavor % 7 == 0) return Dense(static_cast<std::size_t>(n) * n, 0.0);          // zero matrix
  if (flavor % 7 == 1) {                                                           // identity
    Dense id(static_cast<std::size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) at(id, n, i, i) = 1.0;
    return id;
  }
  const int nzr = rng.uniform_int(0, n);
  const int nzc = rng.uniform_int(0, n);
  for (int t = 0; t < nzr; ++t) {
    const int i = rng.uniform_int(0, n - 1);
    const bool whole = flavor % 7 >= 4 && rng.uniform_int(0, 1) == 1;
    for (int j = 0; j < n; ++j)
      if (j != i || whole) at(a, n, i, j) = rng.uniform_int(0, 3) == 0 ? -0.0 : 0.0;
  }
  for (int t = 0; t < nzc; ++t) {
    const int j = rng.uniform_int(0, n - 1);
    const bool whole = flavor % 7 >= 4 && rng.uniform_int(0, 1) == 1;
    for (int i = 0; i < n; ++i)
      if (i != j || whole) at(a, n, i, j) = rng.uniform_int(0, 3) == 0 ? -0.0 : 0.0;
  }
  return a;
}

// Graded: A(i,j) = rs(i) * N(0,1) * cs(j). The exponent ranges are chosen so
// that no product overflows. `kind` selects the grading.
Dense gen_graded(int n, Rng& rng, int kind) {
  std::vector<double> rs(n), cs(n);
  for (int i = 0; i < n; ++i) {
    switch (kind % 5) {
      case 0:  // 1e+-150 on both sides: entries within 1e+-300
        rs[i] = std::pow(10.0, rng.uniform(-150.0, 150.0));
        cs[i] = std::pow(10.0, rng.uniform(-150.0, 150.0));
        break;
      case 1:  // powers of two, 2^+-500
        rs[i] = std::ldexp(1.0, rng.uniform_int(-500, 500));
        cs[i] = std::ldexp(1.0, rng.uniform_int(-500, 500));
        break;
      case 2:  // rows tiny, columns huge: entries 1e-300 .. 1e300, hits the SFMIN/SFMAX guards
        rs[i] = std::pow(10.0, rng.uniform(-300.0, 0.0));
        cs[i] = std::pow(10.0, rng.uniform(0.0, 300.0));
        break;
      case 3:  // rows huge, columns tiny
        rs[i] = std::pow(10.0, rng.uniform(0.0, 300.0));
        cs[i] = std::pow(10.0, rng.uniform(-300.0, 0.0));
        break;
      default:  // one-sided grading, rows only: 1e+-150
        rs[i] = std::pow(10.0, rng.uniform(-150.0, 150.0));
        cs[i] = 1.0;
        break;
    }
  }
  Dense a(static_cast<std::size_t>(n) * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) at(a, n, i, j) = rs[i] * rng.normal() * cs[j];
  return a;
}

// Whole matrix scaled into the extremes of the double range.
Dense gen_extreme(int n, Rng& rng, int kind) {
  static const double scales[] = {1e-320, 1e-310, 1e-300, 1e-290, 1e-160, 1e160, 1e290, 1e300};
  Dense a = gen_random(n, rng);
  const double s = scales[kind % 8];
  for (double& v : a) v *= s;
  return a;
}

// Diagonal-plus-rank-one matrix in real block form, H = A - b c^T / d.
// Complex pole pair k gives the block [[a, b], [-b, a]] with b_k = [2, 0], c_k =
// [Re, Im]; an odd N adds one real pole with b = 1. Poles lie in [lo, hi] rad/s.
Dense gen_dpr1(int n, Rng& rng, int kind) {
  const bool four_decades = kind % 4 != 3;  // 1e6..1e10 mostly, the 3-decade band sometimes
  const double lo = 1e6, hi = four_decades ? 1e10 : 1e9;
  const int npairs = n / 2;
  const bool has_real = (n % 2) == 1;
  const int spacing = (kind / 4) % 3;       // 0 log, 1 linear, 2 random log-uniform
  const int order = (kind / 12) % 3;        // 0 ascending, 1 descending, 2 shuffled
  const int resid = (kind / 36) % 3;        // early / mid / late residue scale
  const double rscale = resid == 0 ? 1.0 : (resid == 1 ? 1e-2 : 1e-6);
  const bool starting = (kind / 108) % 2 == 0;  // alpha = beta/100 (lightly damped) or random

  std::vector<double> beta(npairs), alpha(npairs);
  for (int k = 0; k < npairs; ++k) {
    const double t = npairs == 1 ? 0.5 : static_cast<double>(k) / (npairs - 1);
    if (spacing == 0) beta[k] = lo * std::pow(hi / lo, t);
    else if (spacing == 1) beta[k] = lo + (hi - lo) * t;
    else beta[k] = lo * std::pow(hi / lo, rng.uniform(0.0, 1.0));
    alpha[k] = starting ? -beta[k] / 100.0 : -beta[k] * std::pow(10.0, rng.uniform(-3.0, -0.3));
  }
  if (order == 1) {
    for (int k = 0; k < npairs / 2; ++k) {
      std::swap(beta[k], beta[npairs - 1 - k]);
      std::swap(alpha[k], alpha[npairs - 1 - k]);
    }
  } else if (order == 2) {
    const std::vector<int> p = random_perm(npairs, rng);
    std::vector<double> b2(npairs), a2(npairs);
    for (int k = 0; k < npairs; ++k) {
      b2[k] = beta[p[k]];
      a2[k] = alpha[p[k]];
    }
    beta = b2;
    alpha = a2;
  }

  Dense h(static_cast<std::size_t>(n) * n, 0.0);
  std::vector<double> b(n, 0.0), c(n, 0.0);
  for (int k = 0; k < npairs; ++k) {
    const int i = 2 * k;
    at(h, n, i, i) = alpha[k];        at(h, n, i, i + 1) = beta[k];
    at(h, n, i + 1, i) = -beta[k];    at(h, n, i + 1, i + 1) = alpha[k];
    b[i] = 2.0;
    b[i + 1] = 0.0;
    c[i] = rng.normal() * rscale * beta[k];
    c[i + 1] = rng.normal() * rscale * beta[k];
  }
  if (has_real) {
    const double p = -lo * std::pow(hi / lo, rng.uniform(0.0, 1.0));
    at(h, n, n - 1, n - 1) = p;
    b[n - 1] = 1.0;
    c[n - 1] = rng.normal() * rscale * (-p);
  }
  const double dt = rng.uniform(0.5, 2.0);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) at(h, n, i, j) -= b[i] * c[j] / dt;
  return h;
}

// Inject NaN / +-Inf at one to three random positions.
Dense inject_nonfinite(Dense a, int n, Rng& rng, int kind) {
  const int count = 1 + rng.uniform_int(0, 2);
  for (int t = 0; t < count; ++t) {
    const int i = rng.uniform_int(0, n - 1), j = rng.uniform_int(0, n - 1);
    double v;
    switch ((kind + t) % 4) {
      case 0: v = std::numeric_limits<double>::quiet_NaN(); break;
      case 1: v = std::numeric_limits<double>::infinity(); break;
      case 2: v = -std::numeric_limits<double>::infinity(); break;
      default: v = -std::numeric_limits<double>::quiet_NaN(); break;
    }
    at(a, n, (t == 1 && kind % 3 == 0) ? j : i, j) = v;  // some on a column / diagonal
  }
  return a;
}

Dense base_for_nonfinite(int n, Rng& rng, int kind) {
  switch (kind % 5) {
    case 0: return gen_random(n, rng);
    case 1: return gen_dpr1(n, rng, kind);
    case 2: return gen_block_triangular(n, rng, kind, kind % 2 == 0, false);
    case 3: return gen_graded(n, rng, kind);
    default: return gen_sparse(n, rng);
  }
}

// ---- driver ---------------------------------------------------------------------
void run_all_jobs(int n, const Dense& a, Rng& rng, const char* family, int seed) {
  static const char jobs_upper[] = {'N', 'P', 'S', 'B'};
  static const char jobs_lower[] = {'n', 'p', 's', 'b'};
  for (int jb = 0; jb < 4; ++jb) {
    for (int pad : {0, 3}) {
      // LSAME is case-insensitive: use lowercase on odd seeds.
      run_case(seed % 2 ? jobs_lower[jb] : jobs_upper[jb], n, a, pad, rng, family, seed);
    }
  }
}

// Argument errors and tiny sizes (n = 0, 1, bad JOB / N / LDA).
void test_arguments() {
  Rng rng(99);
  // The reference tests (JOB, N, LDA) in that order. Use a valid buffer for all.
  for (char job : {'X', 'B', 'z', ' '}) {
    for (int n : {-1, 0, 1, 5}) {
      for (int lda : {0, 1, 4, 5, 8}) {
        std::vector<double> a(64), b;
        for (double& v : a) v = rng.normal();
        b = a;
        std::vector<double> sc(10, -5.5), sf(10, -5.5);
        int ilo_c = -111, ihi_c = -222, info_c = 777;
        int ilo_f = -111, ihi_f = -222, info_f = 777;
        lc::dgebal(job, n, a.data(), lda, ilo_c, ihi_c, sc.data(), info_c);
        fref::reset_xerbla();
        fref::dgebal(job, n, b.data(), lda, ilo_f, ihi_f, sf.data(), info_f);
        CHECK(info_c == info_f && ilo_c == ilo_f && ihi_c == ihi_f,
              "args job=%c n=%d lda=%d: info %d/%d ilo %d/%d ihi %d/%d", job, n, lda, info_c, info_f,
              ilo_c, ilo_f, ihi_c, ihi_f);
        CHECK(tu::bits_equal(a.data(), b.data(), a.size()), "args job=%c n=%d lda=%d: A differs", job,
              n, lda);
        CHECK(tu::bits_equal(sc.data(), sf.data(), sc.size()), "args job=%c n=%d lda=%d: scale differs",
              job, n, lda);
        if (info_f < 0)
          CHECK(fref::g_xerbla.count == 1 && fref::g_xerbla.info == -info_f,
                "args job=%c n=%d lda=%d: xerbla info %d for dgebal info %d", job, n, lda,
                fref::g_xerbla.info, info_f);
      }
    }
  }
  // The documented codes, spelled out (not just "same as the reference").
  {
    double a[4] = {1, 2, 3, 4}, sc[2] = {0, 0};
    int ilo = 7, ihi = 8, info = 0;
    lc::dgebal('Q', 2, a, 2, ilo, ihi, sc, info);
    CHECK(info == -1 && ilo == 7 && ihi == 8, "bad job: info=%d ilo=%d ihi=%d", info, ilo, ihi);
    lc::dgebal('B', -1, a, 2, ilo, ihi, sc, info);
    CHECK(info == -2 && ilo == 7 && ihi == 8, "bad n: info=%d", info);
    lc::dgebal('B', 2, a, 1, ilo, ihi, sc, info);
    CHECK(info == -4 && ilo == 7 && ihi == 8, "bad lda: info=%d", info);
    lc::dgebal('B', 0, a, 1, ilo, ihi, sc, info);
    CHECK(info == 0 && ilo == 1 && ihi == 0, "n=0: info=%d ilo=%d ihi=%d", info, ilo, ihi);
  }
}

// Hand-built matrices whose answer is known without the reference.
void test_hand_built() {
  // Upper triangular: row L is isolated each time, so the search ends with L == 1,
  // ILO = IHI = 1, and SCALE(L) = L for every L (no swaps needed).
  {
    const int n = 4;
    double a[16] = {1, 0, 0, 0, 2, 3, 0, 0, 4, 5, 6, 0, 7, 8, 9, 10};  // columns of an upper triangle
    double sc[4];
    int ilo = 0, ihi = 0, info = -1;
    lc::dgebal('B', n, a, n, ilo, ihi, sc, info);
    CHECK(info == 0 && ilo == 1 && ihi == 1, "upper triangular: ilo=%d ihi=%d", ilo, ihi);
    CHECK(sc[3] == 4 && sc[2] == 3 && sc[1] == 2 && sc[0] == 1, "upper triangular scale %g %g %g %g",
          sc[0], sc[1], sc[2], sc[3]);
  }
  // Diagonal matrix, job 'S': c == r == |a_ii| for every i, so f stays 1 and
  // the sweep changes nothing: SCALE is all ones.
  {
    const int n = 3;
    double a[9] = {5, 0, 0, 0, -2, 0, 0, 0, 0.25};
    double sc[3];
    int ilo = 0, ihi = 0, info = -1;
    lc::dgebal('S', n, a, n, ilo, ihi, sc, info);
    CHECK(info == 0 && ilo == 1 && ihi == 3 && sc[0] == 1 && sc[1] == 1 && sc[2] == 1,
          "diagonal S: ilo=%d ihi=%d", ilo, ihi);
  }
  // [[1, 100], [1e-2, 1]] traced by hand: sweep 1 takes f = 8 for index 1 and
  // f = 1/4 for index 2, sweep 2 takes f = 2 for index 1, and sweep 3 is quiet.
  // SCALE = (16, 1/4); a12 = 100/64, a21 = 1e-2*64 (exact: powers of two).
  {
    double a[4] = {1.0, 1e-2, 100.0, 1.0};
    double sc[2];
    int ilo = 0, ihi = 0, info = -1;
    lc::dgebal('B', 2, a, 2, ilo, ihi, sc, info);
    CHECK(info == 0 && ilo == 1 && ihi == 2, "2x2: ilo=%d ihi=%d", ilo, ihi);
    CHECK(sc[0] == 16.0 && sc[1] == 0.25, "2x2 scale %g %g", sc[0], sc[1]);
    CHECK(a[0] == 1.0 && a[3] == 1.0 && a[2] == 100.0 / 64.0 && a[1] == 1e-2 * 64.0,
          "2x2 matrix %.17g %.17g %.17g %.17g", a[0], a[1], a[2], a[3]);
  }
}

// 2x2 matrices that pin single terms of dgebal's loop guards (dgebal.f:368-369,
// 380-381, 396-398). Data are column-major {a11, a21, a12, a22}. With a zero
// diagonal, C = |a21| and R = |a12|, and the scaling loops run until a guard
// stops them at the edge of the double range, so each term of the guard
// decides the result for some matrix below. SFMIN1 = 2^-970 and SFMAX1 = 2^970
// (the SCALE(I) limits); SFMIN2 = 2^-969 and SFMAX2 = 2^969 (the loop limits).
struct GuardCase {
  const char* label;
  double a[4];
  const char* jobs;
};

void test_guard_matrices() {
  const GuardCase cases[] = {
      // SCALE(I) grows to near SFMAX1: the test `SCALE(I) >= SFMAX1/F`
      // (dgebal.f:396-398) must refuse the step that would push it past.
      // Without it SCALE(1) overflows to Inf. (kills: that branch removed)
      {"overflow-branch", {1.5768533169352792e-138, 0.0, 1.1094116353280511e+218,
                           -4.1783122541155237e+231}, "S"},
      // Loop 1 (C < G) with C = 1e-310 subnormal and R = 1e-290 within 2^6 of
      // SFMIN2: G = R/2 reaches SFMIN2 one step before R does, so G must be
      // in the MIN of the loop-1 guard (dgebal.f:369). The mirror swaps C and
      // R. (kills: G dropped from that MIN)
      {"loop1-g", {0.0, 1e-310, 1e-290, 0.0}, "SB"},
      {"loop1-g-mirror", {0.0, 1e-290, 1e-310, 0.0}, "SB"},
      // Loop 1 with C the smallest subnormal and R = 1e300: F reaches SFMAX2
      // long before C or CA does, so F must be in the MAX of the loop-1 guard
      // (dgebal.f:368). (kills: F dropped from that MAX)
      {"loop1-f-max", {0.0, 4.94e-324, 1e300, 0.0}, "SB"},
      // Loop 2 (G >= R) with C = 1e300 and R tiny: F falls to SFMIN2 long
      // before R grows enough, so F must be in the MIN of the loop-2 guard
      // (dgebal.f:381). (kills: F dropped from that MIN)
      {"loop2-f-min-subnormal", {0.0, 1e300, 4.94e-324, 0.0}, "SB"},
      {"loop2-f-min", {0.0, 1e300, 1e-300, 0.0}, "SB"},
  };
  Rng rng(4242);
  for (const GuardCase& gc : cases) {
    const Dense dense(gc.a, gc.a + 4);
    for (const char* jp = gc.jobs; *jp != '\0'; ++jp)
      for (int pad : {0, 3}) run_case(*jp, 2, dense, pad, rng, gc.label, 0);
  }
}

}  // namespace

int main() {
#ifndef _WIN32
  alarm(300);  // a hang (e.g. an infinite loop on NaN) fails the test instead of blocking it
#endif

  test_arguments();
  test_hand_built();
  test_guard_matrices();

  std::vector<int> sizes = {0, 6, 7, 12, 20, 40};  // 0 and the DPR1 sizes beyond kSizes
  sizes.insert(sizes.end(), tu::kSizes.begin(), tu::kSizes.end());

  for (int n : sizes) {
    for (int seed = 0; seed < 10; ++seed) {
      Rng rng(1000003ull * (n + 1) + 7919ull * seed + 17);
      const int kind = seed + 10 * (n % 7);  // varies per (n, seed) so each kind gets covered

      if (n == 0) {
        Dense empty;
        run_all_jobs(0, empty, rng, "n=0", seed);
        continue;
      }
      run_all_jobs(n, gen_random(n, rng), rng, "random", seed);
      run_all_jobs(n, gen_block_triangular(n, rng, seed + n, false, false), rng, "triangular", seed);
      run_all_jobs(n, gen_block_triangular(n, rng, seed + 1, true, false), rng, "triangular-sparse", seed);
      run_all_jobs(n, gen_block_triangular(n, rng, seed + 2, seed % 2 == 1, true), rng,
                   "triangular-lower", seed);
      run_all_jobs(n, gen_sparse(n, rng), rng, "sparse", seed);
      run_all_jobs(n, gen_zero_rowcol(n, rng, kind), rng, "zero-rowcol", seed);
      run_all_jobs(n, gen_zero_rowcol(n, rng, seed), rng, "zero-rowcol2", seed);
      for (int g = 0; g < 5; ++g) run_all_jobs(n, gen_graded(n, rng, g + seed), rng, "graded", seed);
      run_all_jobs(n, gen_extreme(n, rng, seed), rng, "extreme", seed);
      run_all_jobs(n, gen_extreme(n, rng, seed + 3), rng, "extreme", seed);
      // Graded + permuted triangular: permutation then scaling in one call.
      {
        Dense t = gen_block_triangular(n, rng, seed + 3, false, seed % 3 == 0);
        Dense gr = gen_graded(n, rng, seed);
        for (std::size_t q = 0; q < t.size(); ++q) t[q] = t[q] != 0.0 ? gr[q] : 0.0;
        run_all_jobs(n, t, rng, "triangular-graded", seed);
      }
      // DPR1 family: 4 variants per (n, seed) spanning band, spacing, order, residue scale.
      for (int v = 0; v < 4; ++v) run_all_jobs(n, gen_dpr1(n, rng, seed * 11 + v * 37 + n), rng, "dpr1", seed);
      // Non-finite input.
      for (int v = 0; v < 3; ++v) {
        run_all_jobs(n, inject_nonfinite(base_for_nonfinite(n, rng, seed + v), n, rng, seed + v), rng,
                     "nonfinite", seed);
      }
    }
  }

  // Coverage: the families above must actually reach each path, or the test is vacuous.
  std::printf("coverage: runs=%ld permuted=%ld scaled=%ld triangular_return=%ld nan_info=%ld\n",
              cov.runs, cov.permuted, cov.scaled, cov.triangular_return, cov.nan_info);
  CHECK(cov.permuted > 1000, "too few runs with ILO>1 or IHI<N: %ld", cov.permuted);
  CHECK(cov.scaled > 1000, "too few runs with a non-unit SCALE: %ld", cov.scaled);
  CHECK(cov.triangular_return > 100, "too few runs ending with L == 1: %ld", cov.triangular_return);
  CHECK(cov.nan_info > 100, "too few runs with INFO = -3: %ld", cov.nan_info);

  return tu::finish("test_dgebal");
}
