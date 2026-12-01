// Unit test: lapack_cpp DORM2R, DORMQR, DORMHR and the two workspace queries vs
// the reference LAPACK, bit for bit.
//
// Refs:    [LAP12]
//
// Both sides run on identical copies. a, tau, the whole of c (padding
// included), the whole work buffer (with guard entries) and info are compared
// by bit pattern.
//
// Whether the reference took its blocked branch is observed, not predicted:
// work is prefilled with a sentinel, DORM2R writes only work(1:nw), and the
// blocked branch writes DLARFT's T factor beyond work(nw*nb). Blocked or not,
// every side/trans must match bit for bit (the whole work buffer included).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <vector>

#include "fortran_ref.hpp"
#include "lapack_cpp/dormqr.hpp"
#include "test_util.hpp"

extern "C" {
void dorm2r_(const char* side, const char* trans, const int* m, const int* n, const int* k,
             double* a, const int* lda, const double* tau, double* c, const int* ldc,
             double* work, int* info, std::size_t, std::size_t);
void dormqr_(const char* side, const char* trans, const int* m, const int* n, const int* k,
             double* a, const int* lda, const double* tau, double* c, const int* ldc,
             double* work, const int* lwork, int* info, std::size_t, std::size_t);
void dormhr_(const char* side, const char* trans, const int* m, const int* n, const int* ilo,
             const int* ihi, double* a, const int* lda, const double* tau, double* c,
             const int* ldc, double* work, const int* lwork, int* info, std::size_t, std::size_t);
void dgeqr2_(const int* m, const int* n, double* a, const int* lda, double* tau, double* work,
             int* info);
int ilaenv_(const int* ispec, const char* name, const char* opts, const int* n1, const int* n2,
            const int* n3, const int* n4, std::size_t name_len, std::size_t opts_len);
}

namespace lc = lapack_cpp;
using tu::Rng;

namespace {

constexpr double kSentinel = -7.25e33;
constexpr int kTsize = 65 * 64;
constexpr int kGuard = 8;

struct Tally {
  long calls = 0, errors = 0, queries = 0, quick = 0, unblocked = 0, unblocked_k_gt_32 = 0,
       reduced_nb_unblocked = 0;
  // Blocked calls per variant LN, LT, RN, RT, and those with a reduced NB.
  long blocked[4] = {0, 0, 0, 0}, blocked_reduced_nb[4] = {0, 0, 0, 0};
};
Tally t2r, tqr, thr, t3;

int variant(char side, char trans) {
  return (lc::lsame(side, 'L') ? 0 : 2) + (lc::lsame(trans, 'N') ? 0 : 1);
}

void tally_blocked(Tally& t, char side, char trans, bool reduced) {
  ++t.blocked[variant(side, trans)];
  if (reduced) ++t.blocked_reduced_nb[variant(side, trans)];
}

double zz(Rng& rng) { return rng.uniform_int(0, 1) ? 0.0 : -0.0; }

std::vector<double> rand_vec(Rng& rng, std::size_t n) {
  std::vector<double> v(n ? n : 1);
  for (double& x : v) x = rng.normal();
  return v;
}

// C with, depending on pat, zero blocks (so ILADLC/ILADLR trim), signed zeros,
// or extreme magnitudes.
std::vector<double> make_c(Rng& rng, int m, int n, int ldc, int pat) {
  std::vector<double> c = rand_vec(rng, static_cast<std::size_t>(ldc) * std::max(n, 1));
  if (m < 1 || n < 1) return c;
  auto at = [&](int i, int j) -> double& { return c[i + static_cast<std::size_t>(j) * ldc]; };
  switch (pat) {
    case 1:  // all zero, mixed signs
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) at(i, j) = zz(rng);
      break;
    case 2: {  // trailing zero rows and columns
      const int r = rng.uniform_int(0, m), s = rng.uniform_int(0, n);
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i)
          if (i >= r || j >= s) at(i, j) = zz(rng);
      break;
    }
    case 3:  // sparse
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i)
          if (rng.uniform_int(0, 3) != 0) at(i, j) = zz(rng);
      break;
    case 4:
    case 5: {
      const double s = pat == 4 ? 1e300 : 1e-300;
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) at(i, j) *= s;
      break;
    }
    default: break;
  }
  return c;
}

// k reflectors of order nq from DGEQR2, then perturbed: tau = +-0, tau = 2,
// arbitrary tau, trailing zeros in v, v = 0.
void make_reflectors(Rng& rng, int nq, int k, int lda, std::vector<double>& a,
                     std::vector<double>& tau, int pat) {
  a = rand_vec(rng, static_cast<std::size_t>(lda) * std::max(k, 1));
  tau = rand_vec(rng, static_cast<std::size_t>(std::max(k, 1)));
  if (nq < 1 || k < 1) return;
  std::vector<double> work(static_cast<std::size_t>(k) + 1);
  int info = 0;
  dgeqr2_(&nq, &k, a.data(), &lda, tau.data(), work.data(), &info);
  CHECK(info == 0, "dgeqr2 info=%d", info);
  for (int i = 0; i < k; ++i) {
    double* col = a.data() + static_cast<std::size_t>(i) * lda;
    if (pat == 1 && rng.uniform_int(0, 2) == 0) tau[i] = zz(rng);
    if (pat == 2) tau[i] = zz(rng);
    if (pat == 3 && rng.uniform_int(0, 1) == 0) {
      const int cut = rng.uniform_int(i + 1, nq);
      for (int r = cut; r < nq; ++r) col[r] = zz(rng);
    }
    if (pat == 4 && rng.uniform_int(0, 1) == 0)
      tau[i] = rng.uniform_int(0, 1) ? 2.0 : rng.normal();
    // The diagonal and above are never read as part of v: poison them.
    if (pat == 5)
      for (int r = 0; r <= i && r < nq; ++r) col[r] = std::nan("");
  }
}

bool same(const std::vector<double>& x, const std::vector<double>& y) {
  return x.size() == y.size() && tu::bits_equal(x.data(), y.data(), x.size());
}

// Did the reference write past work(1:nw)? Only the blocked branch does.
bool wrote_beyond(const std::vector<double>& work, int nw) {
  for (std::size_t i = static_cast<std::size_t>(std::max(nw, 1)); i < work.size(); ++i)
    if (!tu::bits_equal(work[i], kSentinel)) return true;
  return false;
}

// ---- dorm2r ---------------------------------------------------------------
void run_dorm2r(char side, char trans, int m, int n, int k, const std::vector<double>& a, int lda,
                const std::vector<double>& tau, const std::vector<double>& c, int ldc,
                std::size_t worklen) {
  ++t2r.calls;
  std::vector<double> a1 = a, a2 = a, tau1 = tau, tau2 = tau, c1 = c, c2 = c;
  std::vector<double> w1(worklen, kSentinel), w2 = w1;
  int i1 = 999, i2 = 999;
  lc::dorm2r(side, trans, m, n, k, a1.data(), lda, tau1.data(), c1.data(), ldc, w1.data(), i1);
  fref::reset_xerbla();
  dorm2r_(&side, &trans, &m, &n, &k, a2.data(), &lda, tau2.data(), c2.data(), &ldc, w2.data(), &i2,
          1, 1);
  if (i2 != 0) ++t2r.errors;
  CHECK((i2 != 0) == (fref::g_xerbla.count == 1), "xerbla count %d info %d", fref::g_xerbla.count, i2);
  CHECK(i1 == i2, "dorm2r %c%c m=%d n=%d k=%d lda=%d ldc=%d info %d vs %d", side, trans, m, n, k,
        lda, ldc, i1, i2);
  CHECK(same(c1, c2), "dorm2r %c%c m=%d n=%d k=%d: C differs", side, trans, m, n, k);
  CHECK(same(w1, w2), "dorm2r %c%c m=%d n=%d k=%d: work differs", side, trans, m, n, k);
  CHECK(same(a1, a2) && same(a1, a) && same(tau1, tau2) && same(tau1, tau), "dorm2r inputs");
}

// ---- dormqr ---------------------------------------------------------------
void run_dormqr(char side, char trans, int m, int n, int k, const std::vector<double>& a, int lda,
                const std::vector<double>& tau, const std::vector<double>& c, int ldc, int lwork) {
  ++tqr.calls;
  const bool left = lc::lsame(side, 'L');
  const int nw = std::max(1, left ? n : m);
  const std::size_t len = static_cast<std::size_t>(std::max(lwork, 1)) + kGuard;
  std::vector<double> a1 = a, a2 = a, tau1 = tau, tau2 = tau, c1 = c, c2 = c;
  std::vector<double> w1(len, kSentinel), w2 = w1;
  int i1 = 999, i2 = 999;
  lc::dormqr(side, trans, m, n, k, a1.data(), lda, tau1.data(), c1.data(), ldc, w1.data(), lwork, i1);
  fref::reset_xerbla();
  dormqr_(&side, &trans, &m, &n, &k, a2.data(), &lda, tau2.data(), c2.data(), &ldc, w2.data(),
          &lwork, &i2, 1, 1);
  CHECK((i2 != 0) == (fref::g_xerbla.count == 1), "xerbla count %d info %d", fref::g_xerbla.count, i2);
  CHECK(same(a1, a) && same(a2, a) && same(tau1, tau) && same(tau2, tau), "dormqr inputs");
  const bool blocked = i2 == 0 && lwork != -1 && wrote_beyond(w2, nw);
  CHECK(i1 == i2, "dormqr %c%c m=%d n=%d k=%d lda=%d ldc=%d lwork=%d info %d vs %d", side, trans, m,
        n, k, lda, ldc, lwork, i1, i2);
  CHECK(same(c1, c2), "dormqr %c%c m=%d n=%d k=%d lwork=%d: C differs", side, trans, m, n, k, lwork);
  CHECK(same(w1, w2), "dormqr %c%c m=%d n=%d k=%d lwork=%d: work differs", side, trans, m, n, k, lwork);
  if (i2 != 0) {
    ++tqr.errors;
  } else if (lwork == -1) {
    ++tqr.queries;
    CHECK(w2[0] == lc::dormqr_lwork(side, trans, m, n, k), "dormqr_lwork %d vs %g",
          lc::dormqr_lwork(side, trans, m, n, k), w2[0]);
  } else if (m == 0 || n == 0 || k == 0) {
    ++tqr.quick;
  } else if (blocked) {
    tally_blocked(tqr, side, trans, lwork < nw * 32 + kTsize);
  } else {
    ++tqr.unblocked;
    if (k > 32) {
      ++tqr.unblocked_k_gt_32;
      if (lwork < nw * 32 + kTsize) ++tqr.reduced_nb_unblocked;
    }
  }
}

// ---- dormhr ---------------------------------------------------------------
void tally_hr(Tally& t, int info, int lwork, int m, int n, int nh, int nw) {
  if (info != 0) {
    ++t.errors;
  } else if (lwork == -1) {
    ++t.queries;
  } else if (m == 0 || n == 0 || nh == 0) {
    ++t.quick;
  } else {
    ++t.unblocked;
    if (nh > 32) {
      ++t.unblocked_k_gt_32;
      if (lwork < nw * 32 + kTsize) ++t.reduced_nb_unblocked;
    }
  }
}

void run_dormhr(char side, char trans, int m, int n, int ilo, int ihi, const std::vector<double>& a,
                int lda, const std::vector<double>& tau, const std::vector<double>& c, int ldc,
                int lwork) {
  ++thr.calls;
  const bool left = lc::lsame(side, 'L');
  const int nw = std::max(1, left ? n : m);
  const std::size_t len = static_cast<std::size_t>(std::max(lwork, 1)) + kGuard;
  std::vector<double> a1 = a, a2 = a, tau1 = tau, tau2 = tau, c1 = c, c2 = c;
  std::vector<double> w1(len, kSentinel), w2 = w1;
  int i1 = 999, i2 = 999;
  lc::dormhr(side, trans, m, n, ilo, ihi, a1.data(), lda, tau1.data(), c1.data(), ldc, w1.data(),
             lwork, i1);
  fref::reset_xerbla();
  dormhr_(&side, &trans, &m, &n, &ilo, &ihi, a2.data(), &lda, tau2.data(), c2.data(), &ldc,
          w2.data(), &lwork, &i2, 1, 1);
  CHECK((i2 != 0) == (fref::g_xerbla.count == 1), "xerbla count %d info %d", fref::g_xerbla.count, i2);
  CHECK(same(a1, a) && same(a2, a) && same(tau1, tau) && same(tau2, tau), "dormhr inputs");
  const bool blocked = i2 == 0 && lwork != -1 && wrote_beyond(w2, nw);
  CHECK(i1 == i2, "dormhr %c%c m=%d n=%d ilo=%d ihi=%d lda=%d ldc=%d lwork=%d info %d vs %d", side,
        trans, m, n, ilo, ihi, lda, ldc, lwork, i1, i2);
  CHECK(same(c1, c2), "dormhr %c%c m=%d n=%d ilo=%d ihi=%d lwork=%d: C differs", side, trans, m, n,
        ilo, ihi, lwork);
  CHECK(same(w1, w2), "dormhr %c%c m=%d n=%d ilo=%d ihi=%d lwork=%d: work differs", side, trans, m,
        n, ilo, ihi, lwork);
  if (blocked) {
    tally_blocked(thr, side, trans, lwork < nw * 32 + kTsize);
  } else {
    tally_hr(thr, i2, lwork, m, n, ihi - ilo, nw);
  }
  if (i2 == 0 && lwork == -1)
    CHECK(w2[0] == lc::dormhr_lwork(side, trans, m, n, ilo, ihi), "dormhr_lwork");
}

std::vector<int> lwork_values(int nw, Rng& rng) {
  const int opt = nw * 32 + kTsize;
  return {-1,
          nw - 1,
          nw,
          nw + 1,
          nw * 32,
          kTsize - 3 * nw,  // negative NB
          kTsize - 1,
          kTsize,
          kTsize + nw - 1,
          kTsize + nw,
          kTsize + 2 * nw - 1,  // largest lwork that still gives NB = 1
          kTsize + 2 * nw,      // smallest that gives NB = 2
          rng.uniform_int(nw, opt),
          opt - 1,
          opt,
          opt + 100};
}

void test_qr_family() {
  Rng rng(31337);
  const char sides[] = {'L', 'R', 'l', 'r'};
  const char transes[] = {'N', 'T', 'n', 't'};

  // Small and medium shapes: every side/trans, k from 0 to nq.
  const int dims[] = {0, 1, 2, 3, 4, 7, 12, 20};
  for (int m : dims)
    for (int n : dims)
      for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
          const int nq = s == 0 ? m : n;
          for (int k = 0; k <= nq; ++k) {
            for (int pat = 0; pat < 6; ++pat) {
              const int pad = (pat % 2) * rng.uniform_int(1, 4);
              const int lda = std::max(1, nq) + pad;
              const int ldc = std::max(1, m) + pad;
              const char side = sides[s + 2 * rng.uniform_int(0, 1)];
              const char trans = transes[t + 2 * rng.uniform_int(0, 1)];
              std::vector<double> a, tau;
              make_reflectors(rng, nq, k, lda, a, tau, pat);
              const std::vector<double> c = make_c(rng, m, n, ldc, rng.uniform_int(0, 5));
              const int nw = std::max(1, s == 0 ? n : m);
              run_dorm2r(side, trans, m, n, k, a, lda, tau, c, ldc,
                         static_cast<std::size_t>(nw) + kGuard);
              const int lws[] = {-1, nw, nw * 32 + kTsize};
              run_dormqr(side, trans, m, n, k, a, lda, tau, c, ldc, lws[pat % 3]);
              run_dormqr(side, trans, m, n, k, a, lda, tau, c, ldc, nw);
            }
          }
        }

  // k around and above the block size: the LWORK decision table.
  const int big[][3] = {{40, 5, 32}, {40, 5, 33}, {70, 3, 40}, {33, 33, 33}, {50, 64, 50},
                        {90, 1, 65}, {130, 17, 100}, {200, 150, 140}};
  for (const auto& shape : big)
    for (int s = 0; s < 2; ++s)
      for (int t = 0; t < 2; ++t) {
        const int nq = shape[0], other = shape[1], k = shape[2];
        const int m = s == 0 ? nq : other, n = s == 0 ? other : nq;
        const int lda = nq + rng.uniform_int(0, 3), ldc = m + rng.uniform_int(0, 3);
        const int nw = std::max(1, other);
        std::vector<double> a, tau;
        const int pat = rng.uniform_int(0, 4);
        make_reflectors(rng, nq, k, lda, a, tau, pat == 2 ? 0 : pat);
        const std::vector<double> c = make_c(rng, m, n, ldc, 0);
        run_dorm2r(sides[s], transes[t], m, n, k, a, lda, tau, c, ldc,
                   static_cast<std::size_t>(nw) + kGuard);
        for (int lwork : lwork_values(nw, rng))
          run_dormqr(sides[s], transes[t], m, n, k, a, lda, tau, c, ldc, lwork);
      }

  // Arguments: random, often invalid, combinations (checks and their order).
  const char bad_sides[] = {'L', 'R', 'l', 'r', 'X'};
  const char bad_trans[] = {'N', 'T', 'n', 't', 'C', 'X'};
  const std::vector<double> a = rand_vec(rng, 64), tau = rand_vec(rng, 8), c = rand_vec(rng, 64);
  for (int rep = 0; rep < 60000; ++rep) {
    const char side = bad_sides[rng.uniform_int(0, 9) == 0 ? 4 : rng.uniform_int(0, 3)];
    const char trans = bad_trans[rng.uniform_int(0, 9) == 0 ? rng.uniform_int(4, 5) : rng.uniform_int(0, 3)];
    const int m = rng.uniform_int(-1, 4), n = rng.uniform_int(-1, 4), k = rng.uniform_int(-1, 5);
    const int lda = rng.uniform_int(0, 6), ldc = rng.uniform_int(0, 6);
    const int lwork = rng.uniform_int(-2, 6);
    run_dorm2r(side, trans, m, n, k, a, lda, tau, c, ldc, 32);
    run_dormqr(side, trans, m, n, k, a, lda, tau, c, ldc, lwork);
    const int ilo = rng.uniform_int(0, 5), ihi = rng.uniform_int(-1, 5);
    run_dormhr(side, trans, m, n, ilo, ihi, a, lda, tau, c, ldc, lwork);
  }
}

// Reflectors as DGEHD2 leaves them; tau outside ilo..ihi-1 stays random.
void make_hessenberg_reflectors(Rng& rng, int nq, int ilo, int ihi, int lda, std::vector<double>& a,
                                std::vector<double>& tau, int pat) {
  a = rand_vec(rng, static_cast<std::size_t>(lda) * std::max(nq, 1));
  tau = rand_vec(rng, static_cast<std::size_t>(std::max(nq, 1)));
  if (nq < 1) return;
  if (pat == 3)  // sparse input: some reflectors are trivial or have zeros
    for (double& x : a)
      if (rng.uniform_int(0, 2) != 0) x = zz(rng);
  std::vector<double> work(static_cast<std::size_t>(nq));
  int info = 0;
  fref::dgehd2(nq, ilo, ihi, a.data(), lda, tau.data(), work.data(), info);
  CHECK(info == 0, "dgehd2 info=%d", info);
  for (int i = ilo; i < ihi; ++i) {
    if (pat == 1 && rng.uniform_int(0, 2) == 0) tau[i - 1] = zz(rng);
    if (pat == 2) tau[i - 1] = zz(rng);
  }
}

void test_hr() {
  Rng rng(271828);
  const int orders[] = {1, 2, 3, 5, 9, 17, 34, 35, 60};
  for (int nq : orders)
    for (int other : {0, 1, 4, 13})
      for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t)
          for (int rep = 0; rep < 8; ++rep) {
            const int ilo = rep < 2 ? 1 : rng.uniform_int(1, nq);
            const int ihi = rep == 0 ? nq : rng.uniform_int(ilo, nq);
            const int m = s == 0 ? nq : other, n = s == 0 ? other : nq;
            const int lda = nq + (rep % 2) * rng.uniform_int(1, 4);
            const int ldc = std::max(1, m) + (rep % 2) * rng.uniform_int(1, 4);
            const char side = s == 0 ? 'L' : 'R', trans = t == 0 ? 'N' : 'T';
            std::vector<double> a, tau;
            make_hessenberg_reflectors(rng, nq, ilo, ihi, lda, a, tau, rep % 4);
            const std::vector<double> c = make_c(rng, m, n, ldc, rng.uniform_int(0, 5));
            const int nw = std::max(1, other);
            for (int lwork : {-1, nw, nw * 32, nw * 32 + kTsize})
              run_dormhr(side, trans, m, n, ilo, ihi, a, lda, tau, c, ldc, lwork);
          }

  // Quick returns with NQ = 0 (IHI = 0 < ILO = 1).
  for (char side : {'L', 'R'}) {
    const int m = side == 'L' ? 0 : 3, n = side == 'L' ? 3 : 0;
    const std::vector<double> a = rand_vec(rng, 4), tau = rand_vec(rng, 4), c = rand_vec(rng, 12);
    for (int lwork : {-1, 3, 96}) run_dormhr(side, 'N', m, n, 1, 0, a, 3, tau, c, 3, lwork);
  }

  // Larger orders: the LWORK table through DORMHR.
  const int big[][2] = {{40, 7}, {80, 30}, {80, 139}, {120, 200}, {150, 2}};
  for (const auto& shape : big)
    for (int s = 0; s < 2; ++s)
      for (int t = 0; t < 2; ++t) {
        const int nq = shape[0], other = shape[1];
        const int ilo = rng.uniform_int(1, 4), ihi = nq - rng.uniform_int(0, 3);
        const int m = s == 0 ? nq : other, n = s == 0 ? other : nq;
        const int lda = nq + rng.uniform_int(0, 3), ldc = m + rng.uniform_int(0, 3);
        std::vector<double> a, tau;
        make_hessenberg_reflectors(rng, nq, ilo, ihi, lda, a, tau, 0);
        const std::vector<double> c = make_c(rng, m, n, ldc, 0);
        for (int lwork : lwork_values(std::max(1, other), rng))
          run_dormhr(s == 0 ? 'L' : 'R', t == 0 ? 'N' : 'T', m, n, ilo, ihi, a, lda, tau, c, ldc,
                     lwork);
      }
}

// The call DLAQR3 makes: DORMHR('R','N', JW, NS, 1, NS, T, LDT, WORK, V, LDV,
// WORK(JW+1), LWORK-JW), TAU and the workspace in one array.
void test_dlaqr3_shape() {
  Rng rng(1618);
  for (int jw : {2, 3, 4, 8, 16, 33, 40, 64, 75, 96, 150, 200})
    for (int rep = 0; rep < 12; ++rep) {
      const int ns = rep == 0 ? jw : (rep == 1 ? 1 : rng.uniform_int(1, jw));
      const int ldt = jw + rng.uniform_int(0, 3), ldv = jw + rng.uniform_int(0, 3);
      const int opt = jw * 32 + kTsize;
      const int lws[] = {jw, jw * 32, opt, kTsize + 2 * jw - 1, kTsize + 2 * jw};
      std::vector<double> t = rand_vec(rng, static_cast<std::size_t>(ldt) * jw);
      for (int j = 0; j < jw; ++j)
        for (int i = j + 2; i < jw; ++i) t[i + static_cast<std::size_t>(j) * ldt] = 0.0;
      const std::vector<double> v = make_c(rng, jw, jw, ldv, rep % 4);
      for (int inner : lws) {
        const int lwork = jw + inner;
        std::vector<double> work(static_cast<std::size_t>(lwork) + kGuard, kSentinel);
        // DLAQR3 reduces T(1:NS,1:NS) first, with TAU in WORK(1:NS).
        std::vector<double> t_red = t;
        std::vector<double> hw(static_cast<std::size_t>(jw));
        int info = 0;
        fref::dgehd2(jw, 1, ns, t_red.data(), ldt, work.data(), hw.data(), info);
        CHECK(info == 0, "dgehd2 info=%d", info);

        std::vector<double> t1 = t_red, t2 = t_red, v1 = v, v2 = v, w1 = work, w2 = work;
        const int m = jw, n = ns, ilo = 1, ihi = ns, lw = lwork - jw;
        int i1 = 999, i2 = 999;
        lc::dormhr('R', 'N', m, n, ilo, ihi, t1.data(), ldt, w1.data(), v1.data(), ldv,
                   w1.data() + jw, lw, i1);
        dormhr_("R", "N", &m, &n, &ilo, &ihi, t2.data(), &ldt, w2.data(), v2.data(), &ldv,
                w2.data() + jw, &lw, &i2, 1, 1);
        ++t3.calls;
        CHECK(same(t1, t_red) && same(t2, t_red), "T modified");
        bool blocked = false;
        for (std::size_t q = static_cast<std::size_t>(2 * jw); q < w2.size(); ++q)
          if (!tu::bits_equal(w2[q], work[q])) blocked = true;
        // 'R', 'N': blocked or not, everything must match.
        CHECK(i1 == 0 && i2 == 0, "jw=%d ns=%d lw=%d info %d vs %d", jw, ns, lw, i1, i2);
        CHECK(same(v1, v2), "jw=%d ns=%d lw=%d: V differs", jw, ns, lw);
        CHECK(same(w1, w2), "jw=%d ns=%d lw=%d: work differs", jw, ns, lw);
        if (blocked) {
          tally_blocked(t3, 'R', 'N', lw < jw * 32 + kTsize);
        } else {
          tally_hr(t3, i2, lw, m, n, ns - 1, jw);
        }
      }
    }
}

// The blocked branch, all four side/trans: every block size from 1 to above
// NB = 32 through LWORK, K at and around multiples of it (short last block),
// the other dimension of C from 1, NQ = K and NQ > K, and the reflector and C
// patterns.
void test_blocked() {
  Rng rng(4242);
  const int ks[] = {3, 4, 5, 33, 34, 40, 63, 64, 65, 96, 97, 130};
  const int nbs[] = {1, 2, 3, 5, 8, 16, 31, 32, 33};
  for (int s = 0; s < 2; ++s)
    for (int tr = 0; tr < 2; ++tr)
      for (int k : ks)
        for (int extra : {0, 1, 9})
          for (int other : {1, 4, 23}) {
            const int nq = k + extra;
            const int m = s == 0 ? nq : other, n = s == 0 ? other : nq;
            for (int nb : nbs) {
              const int pat = rng.uniform_int(0, 5);
              const int lda = nq + rng.uniform_int(0, 3), ldc = m + rng.uniform_int(0, 3);
              std::vector<double> a, tau;
              make_reflectors(rng, nq, k, lda, a, tau, pat);
              const std::vector<double> c = make_c(rng, m, n, ldc, rng.uniform_int(0, 5));
              // nb = 32 and 33 give lwork >= the optimum, so NB = 32.
              const int lwork = kTsize + nb * other + (nb % 2) * rng.uniform_int(0, other - 1);
              const bool lower = rng.uniform_int(0, 3) == 0;
              const char side = s == 0 ? 'L' : 'R', trans = tr == 0 ? 'N' : 'T';
              run_dormqr(lower ? static_cast<char>(side | 0x20) : side,
                         lower ? static_cast<char>(trans | 0x20) : trans, m, n, k, a, lda, tau, c,
                         ldc, lwork);
              // The same reflectors through DORMHR (ilo = 1, ihi = nq: order
              // nq, nh = nq - 1 reflectors).
              if (extra == 0 && k > 3) {
                std::vector<double> ha, htau;
                make_hessenberg_reflectors(rng, nq, 1, nq, lda, ha, htau, pat % 4);
                run_dormhr(side, trans, m, n, 1, nq, ha, lda, htau, c, ldc, lwork);
              }
            }
          }
}

void test_ilaenv_constants() {
  const char* const opts[] = {"LN", "LT", "RN", "RT", "ln", "rt"};
  for (const char* o : opts)
    for (int a : {-1, 0, 1, 33, 1000})
      for (int b : {0, 1, 33, 1000}) {
        const int one = 1, two = 2, m1 = -1;
        CHECK(ilaenv_(&one, "DORMQR", o, &a, &b, &a, &m1, 6, 2) == lc::detail::kDormqrIlaenvNb, "NB");
        CHECK(ilaenv_(&two, "DORMQR", o, &a, &b, &a, &m1, 6, 2) == lc::detail::kDormqrIlaenvNbmin,
              "NBMIN");
      }
}

void report(const char* name, const Tally& t) {
  std::printf("%s: %ld calls: %ld arg errors, %ld queries, %ld quick returns, %ld unblocked "
              "(%ld with K > 32, %ld of those with reduced NB); blocked (reduced NB) LN %ld (%ld), "
              "LT %ld (%ld), RN %ld (%ld), RT %ld (%ld)\n",
              name, t.calls, t.errors, t.queries, t.quick, t.unblocked, t.unblocked_k_gt_32,
              t.reduced_nb_unblocked, t.blocked[0], t.blocked_reduced_nb[0], t.blocked[1],
              t.blocked_reduced_nb[1], t.blocked[2], t.blocked_reduced_nb[2], t.blocked[3],
              t.blocked_reduced_nb[3]);
}

}  // namespace

int main() {
  test_ilaenv_constants();
  test_qr_family();
  test_hr();
  test_dlaqr3_shape();
  test_blocked();
  std::printf("dorm2r: %ld calls, %ld arg errors\n", t2r.calls, t2r.errors);
  report("dormqr", tqr);
  report("dormhr", thr);
  report("dormhr (DLAQR3 shape)", t3);
  CHECK(tqr.reduced_nb_unblocked > 0 && tqr.errors > 0 && tqr.queries > 0, "dormqr coverage");
  CHECK(thr.reduced_nb_unblocked > 0 && thr.errors > 0 && thr.queries > 0, "dormhr coverage");
  for (int i = 0; i < 4; ++i)
    CHECK(tqr.blocked[i] > 0 && tqr.blocked_reduced_nb[i] > 0 && thr.blocked[i] > 0 &&
              thr.blocked_reduced_nb[i] > 0,
          "blocked coverage, variant %d", i);
  CHECK(t3.blocked[2] > 0 && t3.unblocked > 0, "DLAQR3 shape coverage");
  return tu::finish("test_dormqr");
}
