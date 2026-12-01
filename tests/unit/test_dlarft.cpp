// Unit test: lapack_cpp DLARFT ('F','C') and DLARFB ('F','C' with side 'L'/'R'
// and trans 'N'/'T') vs the reference LAPACK, bit for bit.
//
// Refs:    [LAP12]
//
// Both sides run on identical inputs. The whole of every array (padding and
// guard entries included) and the whole output buffer are compared by bit
// pattern. What neither routine may read (the diagonal and upper triangle of v,
// the strictly lower triangle of T in DLARFB, padding rows) is a NaN, so a
// stray read shows up in the results.
//
// Finite input is compared strictly. Input with an Inf or NaN in a part that is
// read is run separately: an element that is a NaN on both sides but with other
// bits is counted and printed as a "NaN-only" difference; any other difference
// is a failure.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <vector>

#include "fortran_ref.hpp"
#include "lapack_cpp/dlarfb.hpp"
#include "lapack_cpp/dlarft.hpp"
#include "test_util.hpp"

extern "C" {
void dlarft_(const char* direct, const char* storev, const int* n, const int* k, const double* v,
             const int* ldv, const double* tau, double* t, const int* ldt, std::size_t,
             std::size_t);
void dlarfb_(const char* side, const char* trans, const char* direct, const char* storev,
             const int* m, const int* n, const int* k, const double* v, const int* ldv,
             const double* t, const int* ldt, double* c, const int* ldc, double* work,
             const int* ldwork, std::size_t, std::size_t, std::size_t, std::size_t);
}

namespace lc = lapack_cpp;
using tu::Rng;

namespace {

using Vec = std::vector<double>;

constexpr double kSentinel = -7.25e33;
constexpr int kGuard = 8;
const double kNaN = std::numeric_limits<double>::quiet_NaN();

struct Tally {
  long larft = 0, larft_quick = 0, larft_base = 0, larft_full = 0, larft_other = 0;
  long larfb = 0, larfb_quick = 0, larfb_other = 0, larfb_dgehrd = 0;
  // Per variant LN, LT, RN, RT: order of H equal to K, and above K.
  long larfb_qk[4] = {0, 0, 0, 0}, larfb_q_gt_k[4] = {0, 0, 0, 0};
  long nonfinite = 0, nan_only_calls = 0, nan_only_entries = 0;
} tally;

double zz(Rng& rng) { return rng.uniform_int(0, 1) ? 0.0 : -0.0; }

std::size_t at(int i, int j, int ld) {  // 0-based
  return static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * ld;
}

bool same(const Vec& x, const Vec& y) {
  return x.size() == y.size() && tu::bits_equal(x.data(), y.data(), x.size());
}

constexpr int kVPatterns = 7;

// v: ldv x k, unit lower trapezoidal of order n. Only i > j, i < n is data; the
// rest is NaN.
Vec make_v(Rng& rng, int n, int k, int ldv, int pat) {
  Vec v(static_cast<std::size_t>(ldv) * std::max(k, 1) + kGuard, kNaN);
  for (int j = 0; j < k; ++j) {
    const int cut = pat == 2 ? rng.uniform_int(j + 1, std::max(j + 1, n)) : n;
    for (int i = j + 1; i < n; ++i) {
      double x = rng.normal();
      if (pat == 1 && rng.uniform_int(0, 2) != 0) x = zz(rng);  // sparse
      if (i >= cut) x = zz(rng);                                // trailing zeros
      if (pat == 3) x = zz(rng);                                // v = e_j
      if (pat == 4) x = rng.uniform_int(-1, 1);                 // small integers
      if (pat == 5) x *= 1e100;
      if (pat == 6) x *= 1e-200;                                // products underflow
      v[at(i, j, ldv)] = x;
    }
  }
  return v;
}

constexpr int kTauPatterns = 6;

Vec make_tau(Rng& rng, int k, int pat) {
  Vec tau(static_cast<std::size_t>(std::max(k, 1)) + kGuard, kNaN);
  for (int i = 0; i < std::max(k, 1); ++i) {
    double x = rng.uniform(0.5, 2.0);
    if (pat == 1 && rng.uniform_int(0, 2) == 0) x = zz(rng);
    if (pat == 2) x = zz(rng);
    if (pat == 3) x = rng.normal();
    if (pat == 4) x = rng.uniform_int(0, 1) ? 2.0 : 1.0;  // DTRMM's temp == 1
    if (pat == 5) x = i % 2 ? zz(rng) : 1.0;
    tau[i] = x;
  }
  return tau;
}

// ---- dlarft ---------------------------------------------------------------
void run_dlarft(char direct, char storev, int n, int k, const Vec& v, int ldv, const Vec& tau,
                int ldt) {
  ++tally.larft;
  const Vec t0(static_cast<std::size_t>(ldt) * std::max(k, 1) + kGuard, kSentinel);
  Vec v1 = v, v2 = v, tau1 = tau, tau2 = tau, t1 = t0, t2 = t0;
  lc::dlarft(direct, storev, n, k, v1.data(), ldv, tau1.data(), t1.data(), ldt);
  fref::reset_xerbla();
  dlarft_(&direct, &storev, &n, &k, v2.data(), &ldv, tau2.data(), t2.data(), &ldt, 1, 1);
  CHECK(fref::g_xerbla.count == 0, "dlarft n=%d k=%d: xerbla %s %d", n, k, fref::g_xerbla.name,
        fref::g_xerbla.info);
  CHECK(same(t1, t2), "dlarft n=%d k=%d ldv=%d ldt=%d: T differs at %ld", n, k, ldv, ldt,
        tu::first_diff(t1.data(), t2.data(), t1.size()));
  CHECK(same(v1, v) && same(v2, v) && same(tau1, tau) && same(tau2, tau), "dlarft inputs");
  // Nothing below the diagonal and nothing in the padding is written.
  for (int j = 0; j < std::max(k, 1); ++j)
    for (int i = 0; i < ldt; ++i)
      if (i > j || i >= k)
        CHECK(tu::bits_equal(t1[at(i, j, ldt)], kSentinel), "dlarft wrote T(%d,%d), n=%d k=%d",
              i + 1, j + 1, n, k);
  if (n == 0 || k == 0) ++tally.larft_quick;
  else if (n == 1 || k == 1) ++tally.larft_base;
  else ++tally.larft_full;
}

void test_dlarft() {
  Rng rng(101);
  std::vector<int> ks;
  for (int k = 0; k <= 70; ++k) ks.push_back(k);  // every split shape up to 70
  for (int k : {95, 96, 97, 127, 128, 129, 200, 257}) ks.push_back(k);
  for (int k : ks) {
    const int ns[] = {k, k + 1, k + 2, k + 7, 2 * k + 5};
    for (int n : ns) {
      const int reps = k <= 16 ? 3 * kVPatterns : k <= 70 ? kVPatterns : 2;
      for (int rep = 0; rep < reps; ++rep) {
        const int ldv = std::max(1, n) + (rep % 2) * rng.uniform_int(1, 4);
        const int ldt = std::max(1, k) + (rep % 3 == 0 ? 0 : rng.uniform_int(0, 4));
        const int vpat = k <= 70 ? rep % kVPatterns : 0;
        const int tpat = k <= 16 ? rng.uniform_int(0, kTauPatterns - 1)
                                 : (rep + k) % kTauPatterns;
        const Vec v = make_v(rng, n, k, ldv, vpat);
        const Vec tau = make_tau(rng, k, tpat);
        const bool lower = rep % 4 == 3;
        run_dlarft(lower ? 'f' : 'F', lower ? 'c' : 'C', n, k, v, ldv, tau, ldt);
      }
    }
  }
  // Every tau pattern against every v pattern at a few shapes, tau = 0 included.
  for (int k : {2, 3, 4, 5, 6, 7, 8, 11, 31, 32, 33, 64})
    for (int vpat = 0; vpat < kVPatterns; ++vpat)
      for (int tpat = 0; tpat < kTauPatterns; ++tpat) {
        const int n = k + rng.uniform_int(0, 5);
        run_dlarft('F', 'C', n, k, make_v(rng, n, k, n + 1, vpat), n + 1, make_tau(rng, k, tpat),
                   k + 1);
      }
  // n = 0 or 1 with k > n: the Fortran's quick return and base case.
  for (int k : {1, 2, 5}) {
    const Vec v = make_v(rng, 1, k, 2, 0), tau = make_tau(rng, k, 0);
    run_dlarft('F', 'C', 0, k, v, 2, tau, k);
    run_dlarft('F', 'C', 1, k, v, 2, tau, k);
  }
}

// Not ported, or invalid: t stays as it was. No reference call.
void test_dlarft_nothing() {
  Rng rng(102);
  const char opts[][2] = {{'F', 'R'}, {'B', 'C'}, {'B', 'R'}, {'X', 'C'}, {'f', 'r'}};
  auto untouched = [&](char direct, char storev, int n, int k) {
    const int ld = 12;
    const Vec v = make_v(rng, ld, ld, ld, 0), tau = make_tau(rng, ld, 0);
    Vec t(ld * ld, kSentinel);
    lc::dlarft(direct, storev, n, k, v.data(), ld, tau.data(), t.data(), ld);
    ++tally.larft_other;
    CHECK(same(t, Vec(ld * ld, kSentinel)), "dlarft %c%c n=%d k=%d wrote T", direct, storev, n, k);
  };
  for (const auto& o : opts)
    for (int n : {1, 6})
      for (int k : {1, 4}) untouched(o[0], o[1], n, k);
  untouched('F', 'C', 3, 4);   // k > n
  untouched('F', 'C', 5, -2);  // k < 0
}

// ---- dlarfb ---------------------------------------------------------------
constexpr int kCPatterns = 6;

Vec make_c(Rng& rng, int m, int n, int ldc, int pat) {
  Vec c(static_cast<std::size_t>(ldc) * std::max(n, 1) + kGuard);
  for (double& x : c) x = rng.normal();
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      double& x = c[at(i, j, ldc)];
      if (pat == 1) x = zz(rng);
      if (pat == 2 && rng.uniform_int(0, 3) != 0) x = zz(rng);
      if (pat == 3) x = rng.uniform_int(-1, 1);
      if (pat == 4) x *= 1e150;
      if (pat == 5) x *= 1e-300;
    }
  return c;
}

// An upper triangular T with a NaN everywhere else. pat 0: from DLARFT; else
// arbitrary, with zeros (DTRMM's skips) and unit diagonal entries.
Vec make_t(Rng& rng, int n, int k, const Vec& v, int ldv, const Vec& tau, int ldt, int pat) {
  Vec t(static_cast<std::size_t>(ldt) * std::max(k, 1) + kGuard, kNaN);
  if (pat == 0 && k > 0 && n >= k) {
    dlarft_("F", "C", &n, &k, v.data(), &ldv, tau.data(), t.data(), &ldt, 1, 1);
    return t;
  }
  for (int j = 0; j < k; ++j)
    for (int i = 0; i <= j; ++i) {
      double x = rng.normal();
      if (pat == 2 && rng.uniform_int(0, 1)) x = zz(rng);
      if (pat == 3) x = i == j ? 1.0 : zz(rng);
      t[at(i, j, ldt)] = x;
    }
  return t;
}

// strict: finite input. Otherwise NaN-only differences are counted.
void compare_out(const char* name, const Vec& ours, const Vec& ref, bool strict, const char* opt,
                 int m, int n, int k, long& nan_only) {
  long bad = 0;
  std::size_t first = 0;
  for (std::size_t i = 0; i < ours.size(); ++i) {
    if (tu::bits_equal(ours[i], ref[i])) continue;
    if (!strict && std::isnan(ours[i]) && std::isnan(ref[i])) {
      if (tally.nan_only_entries++ == 0)
        std::printf("NaN-only: dlarfb %s %s m=%d n=%d k=%d [%zu] %016llx vs %016llx\n", opt, name, m,
                    n, k, i, static_cast<unsigned long long>(tu::bits_of(ours[i])),
                    static_cast<unsigned long long>(tu::bits_of(ref[i])));
      ++nan_only;
      continue;
    }
    if (bad++ == 0) first = i;
  }
  CHECK(bad == 0, "dlarfb %s %s m=%d n=%d k=%d: %ld entries differ, first [%ld] %a vs %a", opt, name,
        m, n, k, bad, static_cast<long>(first), bad ? ours[first] : 0.0, bad ? ref[first] : 0.0);
}

// Index of a ported variant: LN 0, LT 1, RN 2, RT 3.
int variant(char side, char trans) {
  return (lc::lsame(side, 'L') ? 0 : 2) + (lc::lsame(trans, 'N') ? 0 : 1);
}

void run_dlarfb(char side, char trans, char direct, char storev, int m, int n, int k, const Vec& v,
                int ldv, const Vec& t, int ldt, const Vec& c, int ldc, int ldwork,
                bool strict = true) {
  ++tally.larfb;
  const Vec w0(static_cast<std::size_t>(ldwork) * std::max(k, 1) + kGuard, kSentinel);
  Vec v1 = v, v2 = v, t1 = t, t2 = t, c1 = c, c2 = c, w1 = w0, w2 = w0;
  const bool done = lc::dlarfb(side, trans, direct, storev, m, n, k, v1.data(), ldv, t1.data(),
                               ldt, c1.data(), ldc, w1.data(), ldwork);
  fref::reset_xerbla();
  dlarfb_(&side, &trans, &direct, &storev, &m, &n, &k, v2.data(), &ldv, t2.data(), &ldt, c2.data(),
          &ldc, w2.data(), &ldwork, 1, 1, 1, 1);
  CHECK(done, "dlarfb returned false for %c%c%c%c", side, trans, direct, storev);
  CHECK(fref::g_xerbla.count == 0, "dlarfb m=%d n=%d k=%d: xerbla %s %d", m, n, k,
        fref::g_xerbla.name, fref::g_xerbla.info);
  const char opt[] = {side, trans, '\0'};
  long nan_only = 0;
  compare_out("C", c1, c2, strict, opt, m, n, k, nan_only);
  compare_out("WORK", w1, w2, strict, opt, m, n, k, nan_only);
  if (nan_only > 0) ++tally.nan_only_calls;
  CHECK(same(v1, v) && same(v2, v) && same(t1, t) && same(t2, t), "dlarfb inputs");
  const int q = lc::lsame(side, 'L') ? m : n;  // order of H
  if (strict && (m <= 0 || n <= 0)) {
    ++tally.larfb_quick;
    CHECK(same(c1, c) && same(w1, w0), "dlarfb quick return wrote");
  } else if (q == k) {
    ++tally.larfb_qk[variant(side, trans)];
  } else {
    ++tally.larfb_q_gt_k[variant(side, trans)];
  }
}

void test_dlarfb() {
  Rng rng(103);
  const int ks[] = {0, 1, 2, 3, 4, 5, 7, 8, 13, 16, 31, 32, 33, 64, 65};
  const int ps[] = {1, 2, 3, 5, 8, 17, 40};  // the other dimension of C
  for (char side : {'L', 'R'})
    for (char trans : {'N', 'T'})
      for (int k : ks) {
        const int qs[] = {k, k + 1, k + 2, k + 9, 2 * k + 5};  // the order of H
        for (int q : qs)
          for (int p : ps)
            for (int rep = 0; rep < 6; ++rep) {
              if (q == 0) continue;
              const int m = side == 'L' ? q : p, n = side == 'L' ? p : q;
              const int ldv = q + (rep % 2) * rng.uniform_int(1, 3);
              const int ldt = std::max(1, k) + (rep % 3 == 0 ? 0 : rng.uniform_int(0, 3));
              const int ldc = m + (rep % 2) * rng.uniform_int(1, 3);
              const int ldwork = p + (rep % 3 == 1 ? rng.uniform_int(1, 3) : 0);
              const int vpat = rng.uniform_int(0, 4);
              const Vec v = make_v(rng, q, k, ldv, vpat);
              const Vec tau = make_tau(rng, k, rng.uniform_int(0, kTauPatterns - 1));
              const Vec t = make_t(rng, q, k, v, ldv, tau, ldt, rep % 4);
              const Vec c = make_c(rng, m, n, ldc, (rep + p) % kCPatterns);
              const bool lower = rep == 5;
              run_dlarfb(lower ? static_cast<char>(side | 0x20) : side,
                         lower ? static_cast<char>(trans | 0x20) : trans, lower ? 'f' : 'F',
                         lower ? 'c' : 'C', m, n, k, v, ldv, t, ldt, c, ldc, ldwork);
            }
      }
  // Larger blocks, both dimensions well above K.
  for (char side : {'L', 'R'})
    for (char trans : {'N', 'T'})
      for (int k : {32, 64})
        for (int q : {k + 1, 150})
          for (int p : {1, 97, 150})
            for (int rep = 0; rep < 3; ++rep) {
              const int m = side == 'L' ? q : p, n = side == 'L' ? p : q;
              const Vec v = make_v(rng, q, k, q + 1, rep);
              const Vec tau = make_tau(rng, k, rep);
              const Vec t = make_t(rng, q, k, v, q + 1, tau, k + 1, 0);
              const Vec c = make_c(rng, m, n, m + 2, rep == 2 ? 2 : 0);
              run_dlarfb(side, trans, 'F', 'C', m, n, k, v, q + 1, t, k + 1, c, m + 2, p);
            }
  // Quick returns.
  for (char side : {'L', 'R'})
    for (char trans : {'N', 'T'})
      for (int m : {-1, 0, 3})
        for (int n : {-1, 0, 4}) {
          if (m > 0 && n > 0) continue;
          const Vec v = make_v(rng, 4, 2, 4, 0), tau = make_tau(rng, 2, 0);
          const Vec t = make_t(rng, 4, 2, v, 4, tau, 2, 1), c = make_c(rng, 3, 4, 3, 0);
          run_dlarfb(side, trans, 'F', 'C', m, n, 2, v, 4, t, 2, c, 3, 4);
        }
}

// The call blocked DGEHRD makes: DLARFB('L','T','F','C', IHI-I, N-I-IB+1, IB,
// A(I+1,I), LDA, T, LDT, A(I+1,I+IB), LDA, WORK, N), v and c in one array.
void test_dlarfb_dgehrd_shape() {
  Rng rng(106);
  for (int n : {10, 40, 75, 140, 200})
    for (int ib : {1, 2, 5, 8, 32})
      for (int rep = 0; rep < 8; ++rep) {
        if (n < ib + 3) continue;
        const int ihi = rep % 2 ? n : n - rng.uniform_int(0, 2);
        const int i = rep < 2 ? 1 : rng.uniform_int(1, std::max(1, ihi - ib));  // 1-based
        const int m = ihi - i, cols = n - i - ib + 1;
        if (m < ib || cols < 0) continue;
        const int lda = n + (rep % 3 == 0 ? 3 : 0), ldt = 65, ldwork = n;
        Vec a = make_c(rng, n, n, lda, rep % 4 == 3 ? 2 : 0);
        const std::size_t voff = at(i, i - 1, lda), coff = at(i, i + ib - 1, lda);
        Vec tau = make_tau(rng, ib, rep % 3 == 2 ? 1 : 0);
        Vec t(static_cast<std::size_t>(ldt) * ib + kGuard, kSentinel);
        dlarft_("F", "C", &m, &ib, a.data() + voff, &lda, tau.data(), t.data(), &ldt, 1, 1);
        Vec a1 = a, a2 = a;
        const Vec w0(static_cast<std::size_t>(ldwork) * ib + kGuard, kSentinel);
        Vec w1 = w0, w2 = w0;
        const bool done = lc::dlarfb('L', 'T', 'F', 'C', m, cols, ib, a1.data() + voff, lda, t.data(),
                                     ldt, a1.data() + coff, lda, w1.data(), ldwork);
        dlarfb_("L", "T", "F", "C", &m, &cols, &ib, a2.data() + voff, &lda, t.data(), &ldt,
                a2.data() + coff, &lda, w2.data(), &ldwork, 1, 1, 1, 1);
        ++tally.larfb_dgehrd;
        CHECK(done && same(a1, a2) && same(w1, w2), "dlarfb DGEHRD shape n=%d i=%d ib=%d m=%d", n, i,
              ib, m);
      }
}

void test_dlarfb_nonfinite() {
  Rng rng(104);
  const double bad[] = {kNaN, std::numeric_limits<double>::infinity(),
                        -std::numeric_limits<double>::infinity()};
  for (char side : {'L', 'R'})
    for (char trans : {'N', 'T'})
      for (int it = 0; it < 3000; ++it) {
        const int k = rng.uniform_int(1, 9), q = k + rng.uniform_int(0, 6), p = rng.uniform_int(1, 7);
        const int m = side == 'L' ? q : p, n = side == 'L' ? p : q;
        Vec v = make_v(rng, q, k, q, it % 2);
        const Vec tau = make_tau(rng, k, 1);
        Vec t = make_t(rng, q, k, v, q, tau, k, it % 3);
        Vec c = make_c(rng, m, n, m, it % 3 == 2 ? 2 : 0);
        for (int r = 0; r <= it % 3; ++r)
          c[at(rng.uniform_int(0, m - 1), rng.uniform_int(0, n - 1), m)] = bad[(it + r) % 3];
        if (it % 4 == 0 && q > 1) v[at(q - 1, 0, q)] = bad[it % 3];
        if (it % 5 == 0) t[at(0, k - 1, k)] = bad[it % 3];
        ++tally.nonfinite;
        run_dlarfb(side, trans, 'F', 'C', m, n, k, v, q, t, k, c, m, p, false);
      }
}

// Every other option combination: false, and nothing is written.
void test_dlarfb_unported() {
  Rng rng(105);
  const int ld = 6;
  const Vec v = make_v(rng, ld, 3, ld, 0), tau = make_tau(rng, 3, 0);
  const Vec t = make_t(rng, ld, 3, v, ld, tau, 3, 1);
  const Vec c0 = make_c(rng, ld, ld, ld, 0);
  for (char side : {'R', 'L', 'X'})
    for (char trans : {'N', 'T', 'C', 'X'})
      for (char direct : {'F', 'B'})
        for (char storev : {'C', 'R'})
          for (int m : {0, 4}) {
            if (side != 'X' && (trans == 'N' || trans == 'T') && direct == 'F' && storev == 'C')
              continue;
            Vec c = c0, w(ld * 3, kSentinel);
            const bool done = lc::dlarfb(side, trans, direct, storev, m, 5, 3, v.data(), ld,
                                         t.data(), 3, c.data(), ld, w.data(), ld);
            ++tally.larfb_other;
            CHECK(!done && same(c, c0) && same(w, Vec(ld * 3, kSentinel)),
                  "unported dlarfb %c%c%c%c", side, trans, direct, storev);
          }
}

}  // namespace

int main() {
  test_dlarft();
  test_dlarft_nothing();
  test_dlarfb();
  test_dlarfb_dgehrd_shape();
  test_dlarfb_nonfinite();
  test_dlarfb_unported();
  std::printf("dlarft: %ld compared with the reference (%ld quick returns, %ld base cases, %ld "
              "recursive); %ld unported/invalid calls left T alone\n",
              tally.larft, tally.larft_quick, tally.larft_base, tally.larft_full,
              tally.larft_other);
  std::printf("dlarfb: %ld compared with the reference (%ld quick returns); %ld DGEHRD-shape "
              "'L','T' calls; %ld unported option calls refused\n",
              tally.larfb, tally.larfb_quick, tally.larfb_dgehrd, tally.larfb_other);
  const char* const names[] = {"LN", "LT", "RN", "RT"};
  for (int i = 0; i < 4; ++i) {
    std::printf("dlarfb %s: %ld with order of H = K, %ld with order > K\n", names[i],
                tally.larfb_qk[i], tally.larfb_q_gt_k[i]);
    CHECK(tally.larfb_qk[i] > 0 && tally.larfb_q_gt_k[i] > 0, "dlarfb %s coverage", names[i]);
  }
  CHECK(tally.larfb_dgehrd > 0, "DGEHRD shape coverage");
  std::printf("dlarfb: %ld calls with non-finite input; %ld of them differ in NaN bit patterns "
              "only (%ld entries)\n",
              tally.nonfinite, tally.nan_only_calls, tally.nan_only_entries);
  return tu::finish("test_dlarft");
}
