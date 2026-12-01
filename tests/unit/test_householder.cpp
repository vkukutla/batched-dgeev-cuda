// Unit test: lapack_cpp ILADLC/ILADLR, DLARF1F and DGEHD2 vs the reference
// LAPACK, bit for bit.
//
// Refs:    [LAP12]
//
// Every routine runs on identical copies of the input. The whole output
// buffers are compared by bit pattern, including lda padding, the gaps
// between strided v entries, the work array and the untouched part of tau,
// so a stray read or write shows up too.
//
//  1. iladlc / iladlr: 14 zero patterns (all zero, trailing zero rows or
//     columns, a lone corner, -0.0, NaN, ...), tight and padded lda.
//  2. dlarf1f: both sides, incv 1/2/3, tau in {0, -0, 1, 2, [1,2], N(0,1),
//     tiny, huge}, v with trailing zeros (so LASTV < M or N), v = 0 (LASTV =
//     1), zero blocks in C (so LASTC < N or M, or LASTC = 0).
//  3. dgehd2: kSizes x 10 seeds, ilo/ihi sub-ranges (ilo > 1 and ihi < n),
//     dense / sparse / already-Hessenberg / balanced-structure inputs,
//     argument errors, and a DGEHRD cross-check for NH <= 129 (deviation 2
//     in docs/porting-notes.md: below NH = 130 DGEHRD is DGEHD2 plus TAU zeroing).
//
// Additional targeted cases:
//  - dlarf1f: v(1) is now +0.0 or -0.0 in half of the calls (it was only
//    NaN or N(0,1)). With v(2:) = 0 the trim loop must stop at LASTV = 1 and
//    never read V(1); a loop written `lastv > 0` reads V(1) = 0, drives LASTV
//    to 0, skips the DSCAL branch and leaves C unchanged where the Fortran
//    scales it by 1 - tau. A NaN or N(0,1) v(1) never made that loop differ.
//  - dgehd2 argument errors: the row {n=0, ilo=1, ihi=0, lda=0} -> -5. At
//    n = 0 the other three checks pass, so only LDA < MAX(1,N) rejects it
//    (dgehd2.f:186); a check written `lda < n` accepts it.
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "fortran_ref.hpp"
#include "lapack_cpp/householder.hpp"
#include "test_util.hpp"

namespace lc = lapack_cpp;

namespace {

const double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kSentinel = 12345.678;

// A zero that is -0.0 one time in four: the Fortran tests are `.EQ.ZERO` and
// `.NE.ZERO`, which must treat both signs alike.
double zz(tu::Rng& rng) { return rng.uniform_int(0, 3) == 0 ? -0.0 : 0.0; }

// 1-based column-major element of a buffer.
double& at(std::vector<double>& a, int ld, int i, int j) {
  return a[static_cast<std::size_t>(i - 1) + static_cast<std::size_t>(j - 1) * ld];
}

// ===========================================================================
// 1. ILADLC / ILADLR
// ===========================================================================
constexpr int kIlaPatterns = 14;

// m x n matrix, lda >= max(1,m); padding rows and unused entries are N(0,1).
std::vector<double> make_ila_matrix(tu::Rng& rng, int m, int n, int lda, int pat) {
  std::vector<double> a(static_cast<std::size_t>(lda) * (n > 0 ? n : 1));
  for (double& x : a) x = rng.normal();
  if (m < 1 || n < 1) return a;
  auto zero_rect = [&](int i0, int i1, int j0, int j1) {
    for (int j = j0; j <= j1; ++j)
      for (int i = i0; i <= i1; ++i) at(a, lda, i, j) = zz(rng);
  };
  const int ri = rng.uniform_int(1, m), rj = rng.uniform_int(1, n);
  switch (pat) {
    case 0: break;                                   // dense
    case 1: zero_rect(1, m, 1, n); break;            // all zero
    case 2: zero_rect(1, m, n - rng.uniform_int(1, n) + 1, n); break;  // trailing columns
    case 3: zero_rect(m - rng.uniform_int(1, m) + 1, m, 1, n); break;  // trailing rows
    case 4:                                          // sparse, 90% zero
    case 8:                                          // very sparse, 97% zero
      for (int j = 1; j <= n; ++j)
        for (int i = 1; i <= m; ++i)
          if (rng.uniform(0.0, 1.0) < (pat == 4 ? 0.9 : 0.97)) at(a, lda, i, j) = zz(rng);
      break;
    case 5:                                          // one nonzero, anywhere
      zero_rect(1, m, 1, n);
      at(a, lda, ri, rj) = rng.normal();
      break;
    case 6: {                                        // one nonzero, at a corner
      zero_rect(1, m, 1, n);
      const int ci = rng.uniform_int(0, 1) ? m : 1, cj = rng.uniform_int(0, 1) ? n : 1;
      at(a, lda, ci, cj) = rng.normal();
      break;
    }
    case 7:                                          // trailing rows and columns
      zero_rect(m - rng.uniform_int(1, m) + 1, m, 1, n);
      zero_rect(1, m, n - rng.uniform_int(1, n) + 1, n);
      break;
    case 9:                                          // zeros and a single NaN
      zero_rect(1, m, 1, n);
      at(a, lda, ri, rj) = kNaN;
      break;
    case 10: zero_rect(1, m, n, n); break;           // last column only is zero
    case 11:                                         // last row only nonzero in column rj
      zero_rect(1, m, 1, n);
      at(a, lda, m, rj) = rng.normal();
      if (m > 1) at(a, lda, m, 1) = 0.0;
      if (n > 1) at(a, lda, m, n) = 0.0;
      break;
    case 12:                                         // staircase: one nonzero per column
      zero_rect(1, m, 1, n);
      for (int j = 1; j <= n; ++j) at(a, lda, rng.uniform_int(1, m), j) = rng.normal();
      if (m > 1) {
        at(a, lda, m, 1) = 0.0;
        at(a, lda, m, n) = 0.0;
      }
      break;
    case 13:                                         // all -0.0 except one entry
      for (int j = 1; j <= n; ++j)
        for (int i = 1; i <= m; ++i) at(a, lda, i, j) = -0.0;
      at(a, lda, ri, rj) = rng.normal();
      break;
    default: break;
  }
  return a;
}

void test_ila_one(tu::Rng& rng, int m, int n, int pat) {
  const int lda_tight = m > 1 ? m : 1;
  for (int lda : {lda_tight, lda_tight + 3}) {
    const auto a = make_ila_matrix(rng, m, n, lda, pat);
    // iladlc reads A(m,n) once n >= 1, and iladlr reads A(m,1) once m >= 1,
    // so the Fortran is only defined for m >= 1 resp. n >= 1 (see header).
    if (m >= 1 || n == 0) {
      const int c = lc::iladlc(m, n, a.data(), lda);
      const int f = fref::iladlc(m, n, a.data(), lda);
      CHECK(c == f, "iladlc m=%d n=%d lda=%d pattern=%d: %d vs %d", m, n, lda, pat, c, f);
    }
    if (n >= 1 || m == 0) {
      const int c = lc::iladlr(m, n, a.data(), lda);
      const int f = fref::iladlr(m, n, a.data(), lda);
      CHECK(c == f, "iladlr m=%d n=%d lda=%d pattern=%d: %d vs %d", m, n, lda, pat, c, f);
    }
  }
}

void test_ila() {
  const std::vector<int> dims = {1, 2, 3, 4, 5, 8, 10, 17, 32, 33, 50};
  for (int seed = 0; seed < 10; ++seed) {
    tu::Rng rng(11000 + seed);
    for (int pat = 0; pat < kIlaPatterns; ++pat) {
      for (int m : dims)
        for (int n : dims) test_ila_one(rng, m, n, pat);
      // Empty dimensions: the Fortran returns before reading anything.
      for (int d : dims) {
        test_ila_one(rng, d, 0, pat);
        test_ila_one(rng, 0, d, pat);
      }
      test_ila_one(rng, 0, 0, pat);
    }
  }
  // Long and thin, and big.
  for (int seed = 0; seed < 10; ++seed) {
    tu::Rng rng(11500 + seed);
    for (int pat = 0; pat < kIlaPatterns; ++pat) {
      for (auto mn : {std::pair<int, int>{200, 200}, {129, 80}, {80, 129}, {1, 200}, {200, 1}})
        test_ila_one(rng, mn.first, mn.second, pat);
    }
  }
}

// ===========================================================================
// 2. DLARF1F
// ===========================================================================
constexpr int kTauModes = 8, kVModes = 4, kCModes = 7;

double make_tau(tu::Rng& rng, int mode) {
  switch (mode) {
    case 0: return rng.uniform(1.0, 2.0);  // what DLARFG produces
    case 1: return 0.0;
    case 2: return -0.0;
    case 3: return 1.0;                    // ONE - TAU = 0 on the LASTV = 1 path
    case 4: return 2.0;
    case 5: return rng.normal();
    case 6: return rng.uniform(1.0, 2.0) * 1e-300;
    default: return rng.normal() * 1e150;
  }
}

// One DLARF1F call on both implementations. vmode shapes v (L = length of the
// reflector), cmode shapes the m x n block C.
void run_dlarf1f(tu::Rng& rng, char side, int m, int n, int incv, int tau_mode, int vmode,
                 int cmode, int ldc_pad) {
  const int len = side == 'L' ? m : n;  // number of entries of u
  const double tau = make_tau(rng, tau_mode);

  // v: 1 + (len-1)*incv doubles; the gaps between entries are random too.
  std::vector<double> v(1 + static_cast<std::size_t>(len - 1) * incv);
  for (double& x : v) x = rng.normal();
  // u(1) = 1 is implicit: v(1) must never be read, whatever it holds. The
  // zeros matter: `lastv > 0` in the trim loop would read V(1) == 0 and drop
  // LASTV to 0 (see the header).
  switch (rng.uniform_int(0, 3)) {
    case 0: break;                   // N(0,1)
    case 1: v[0] = kNaN; break;
    case 2: v[0] = 0.0; break;
    default: v[0] = -0.0; break;
  }
  auto V = [&](int k) -> double& { return v[static_cast<std::size_t>(k - 1) * incv]; };
  switch (vmode) {
    case 0: break;                         // dense
    case 1:                                // trailing zeros: LASTV drops
      if (len >= 2) {
        const int k = rng.uniform_int(1, len - 1);
        for (int t = len - k + 1; t <= len; ++t) V(t) = zz(rng);
      }
      break;
    case 2:                                // v(2:) = 0: LASTV = 1, the DSCAL branch
      for (int t = 2; t <= len; ++t) V(t) = zz(rng);
      break;
    case 3:                                // interior zeros, trailing entries kept
      for (int t = 2; t <= len; ++t)
        if (rng.uniform(0.0, 1.0) < 0.4) V(t) = zz(rng);
      break;
    default: break;
  }

  // C: m x n inside an ldc x n buffer, everything N(0,1) first.
  const int ldc = (m > 0 ? m : 1) + ldc_pad;  // LDC >= 1 even when m = 0
  std::vector<double> c(static_cast<std::size_t>(ldc) * (n > 0 ? n : 1));
  for (double& x : c) x = rng.normal();
  auto zero_rect = [&](int i0, int i1, int j0, int j1) {
    for (int j = j0; j <= j1; ++j)
      for (int i = i0; i <= i1; ++i) at(c, ldc, i, j) = zz(rng);
  };
  switch (cmode) {
    case 0: break;                                              // dense
    case 1: zero_rect(1, m, n - rng.uniform_int(1, n) + 1, n); break;  // trailing columns
    case 2: zero_rect(m - rng.uniform_int(1, m) + 1, m, 1, n); break;  // trailing rows
    case 3:                                                     // sparse, 70% zero
      for (int j = 1; j <= n; ++j)
        for (int i = 1; i <= m; ++i)
          if (rng.uniform(0.0, 1.0) < 0.7) at(c, ldc, i, j) = zz(rng);
      break;
    case 4: zero_rect(1, m, 1, n); break;                       // all zero: LASTC = 0
    case 5:                                                     // zero block at the top/left:
      if (side == 'L') zero_rect(1, rng.uniform_int(1, m), 1, n);   // ILADLC sees rows 1:lastv only
      else zero_rect(1, m, 1, rng.uniform_int(1, n));
      break;
    case 6:                                                     // one corner nonzero
      zero_rect(1, m, 1, n);
      at(c, ldc, rng.uniform_int(0, 1) ? m : 1, rng.uniform_int(0, 1) ? n : 1) = rng.normal();
      break;
    default: break;
  }

  const std::size_t wlen = static_cast<std::size_t>((m > n ? m : n) + 4);
  std::vector<double> wc(wlen, kSentinel), wf(wlen, kSentinel);
  auto cc = c, cf = c;
  lc::dlarf1f(side, m, n, v.data(), incv, tau, cc.data(), ldc, wc.data());
  fref::dlarf1f(side, m, n, v.data(), incv, tau, cf.data(), ldc, wf.data());

  CHECK(tu::bits_equal(cc.data(), cf.data(), cc.size()),
        "dlarf1f C: side=%c m=%d n=%d incv=%d tau=%g (mode %d) vmode=%d cmode=%d ldc=%d first diff at %ld",
        side, m, n, incv, tau, tau_mode, vmode, cmode, ldc,
        tu::first_diff(cc.data(), cf.data(), cc.size()));
  CHECK(tu::bits_equal(wc.data(), wf.data(), wlen),
        "dlarf1f work: side=%c m=%d n=%d incv=%d tau=%g (mode %d) vmode=%d cmode=%d",
        side, m, n, incv, tau, tau_mode, vmode, cmode);
}

void test_dlarf1f() {
  // Exhaustive over every mode on small shapes.
  const int small[] = {1, 2, 5, 17};
  for (int seed = 0; seed < 2; ++seed) {
    tu::Rng rng(12000 + seed);
    for (char side : {'L', 'R'})
      for (int m : small)
        for (int n : small)
          for (int incv : {1, 2, 3})
            for (int t = 0; t < kTauModes; ++t)
              for (int vm = 0; vm < kVModes; ++vm)
                for (int cm = 0; cm < kCModes; ++cm)
                  run_dlarf1f(rng, side, m, n, incv, t, vm, cm, rng.uniform_int(0, 1) * 3);
  }

  // kSizes x 10 seeds on the shapes DGEHD2 produces: m x m, a tall and a wide
  // block, a single row and a single column.
  for (int s : tu::kSizes) {
    const int h = s / 2 + 1;
    const int shapes[][2] = {{s, s}, {s, h}, {h, s}, {s, 1}, {1, s}};
    for (int seed = 0; seed < 10; ++seed) {
      tu::Rng rng(13000 + 100 * s + seed);
      for (char side : {'L', 'R'}) {
        for (const auto& sh : shapes) {
          // Two random combinations, plus the typical one (dense, tau in [1,2]).
          for (int rep = 0; rep < 2; ++rep)
            run_dlarf1f(rng, side, sh[0], sh[1], rng.uniform_int(1, 3),
                        rng.uniform_int(0, kTauModes - 1), rng.uniform_int(0, kVModes - 1),
                        rng.uniform_int(0, kCModes - 1), rng.uniform_int(0, 1) * 3);
          run_dlarf1f(rng, side, sh[0], sh[1], 1, 0, 0, 0, 0);
          run_dlarf1f(rng, side, sh[0], sh[1], 1, 0, 1, 3, 3);  // trimmed v, sparse C
        }
      }
    }
  }

  // Empty C: both Fortran paths return before touching anything (L with n = 0,
  // R with m = 0); the port must too.
  tu::Rng rng(14000);
  for (int d : {1, 2, 5, 17}) {
    for (int tm : {0, 1}) {
      run_dlarf1f(rng, 'L', d, 0, 1, tm, 0, 0, 0);
      run_dlarf1f(rng, 'R', 0, d, 1, tm, 0, 0, 0);
    }
  }
}

// ===========================================================================
// 3. DGEHD2 (and the DGEHRD cross-check)
// ===========================================================================
constexpr int kAStructures = 6;

// n x n matrix with leading dimension lda, one of kAStructures shapes.
std::vector<double> make_dgehd2_input(tu::Rng& rng, int n, int lda, int ilo, int ihi,
                                      int structure) {
  std::vector<double> a = (structure == 2) ? tu::random_hessenberg(n, rng.next(), lda)
                                           : tu::random_matrix(n, rng.next(), lda);
  if (n < 1) return a;
  switch (structure) {
    case 0: break;                       // dense
    case 1:                              // sparse (60% zero): xnorm = 0 and tau = 0 columns
    case 5:                              // very sparse (90% zero)
      for (int j = 1; j <= n; ++j)
        for (int i = 1; i <= n; ++i)
          if (rng.uniform(0.0, 1.0) < (structure == 1 ? 0.6 : 0.9)) at(a, lda, i, j) = zz(rng);
      break;
    case 2: break;                       // already upper Hessenberg: every tau = 0
    case 3:                              // what DGEBAL leaves outside ilo:ihi
      for (int j = 1; j < ilo; ++j)      //   T1 upper triangular in the leading columns
        for (int i = j + 1; i <= n; ++i) at(a, lda, i, j) = 0.0;
      for (int i = ihi + 1; i <= n; ++i) //   T2 upper triangular, nothing below B
        for (int j = 1; j < i; ++j) at(a, lda, i, j) = 0.0;
      break;
    case 4: {                            // DPR1-like: every other entry below the subdiagonal is 0
      const int par = rng.uniform_int(0, 1);
      for (int j = 1; j <= n; ++j)
        for (int i = j + 2; i <= n; ++i)
          if ((i + par) % 2 == 0) at(a, lda, i, j) = zz(rng);
      break;
    }
    default: break;
  }
  return a;
}

struct Range {
  int ilo, ihi;
};

// The ilo/ihi sub-ranges worth running at size n (all valid for DGEHD2).
std::vector<Range> ranges_for(tu::Rng& rng, int n) {
  std::vector<Range> r = {{1, n}};
  if (n >= 2) {
    r.push_back({2, n});
    r.push_back({1, n - 1});
  }
  if (n >= 3) r.push_back({2, n - 1});
  if (n >= 4) {                          // random interior block with ilo > 1 and ihi < n
    const int lo = rng.uniform_int(2, n - 2);
    r.push_back({lo, rng.uniform_int(lo, n - 1)});
  }
  const int k = rng.uniform_int(1, n);   // ilo == ihi: nothing to reduce
  r.push_back({k, k});
  return r;
}

void run_dgehd2(tu::Rng& rng, int n, int lda, int ilo, int ihi, int structure) {
  const auto a0 = make_dgehd2_input(rng, n, lda, ilo, ihi, structure);
  const std::size_t tlen = static_cast<std::size_t>(n) + 1, wlen = static_cast<std::size_t>(n) + 2;
  std::vector<double> tc(tlen, -77.0), tf(tlen, -77.0);
  std::vector<double> wc(wlen, kSentinel), wf(wlen, kSentinel);
  auto ac = a0, af = a0;
  int ic = -999, iff = -999;
  lc::dgehd2(n, ilo, ihi, ac.data(), lda, tc.data(), wc.data(), ic);
  fref::dgehd2(n, ilo, ihi, af.data(), lda, tf.data(), wf.data(), iff);

  CHECK(ic == 0 && iff == 0, "dgehd2 info n=%d ilo=%d ihi=%d: %d vs %d", n, ilo, ihi, ic, iff);
  CHECK(tu::bits_equal(ac.data(), af.data(), ac.size()),
        "dgehd2 A: n=%d lda=%d ilo=%d ihi=%d structure=%d first diff at %ld", n, lda, ilo, ihi,
        structure, tu::first_diff(ac.data(), af.data(), ac.size()));
  CHECK(tu::bits_equal(tc.data(), tf.data(), tlen), "dgehd2 tau: n=%d ilo=%d ihi=%d structure=%d",
        n, ilo, ihi, structure);
  CHECK(tu::bits_equal(wc.data(), wf.data(), wlen), "dgehd2 work: n=%d ilo=%d ihi=%d structure=%d",
        n, ilo, ihi, structure);
}

// DGEHRD does TAU zeroing and then DGEHD2 when NH <= 129. The driver
// does the same, so this checks that "zero tau, then dgehd2" is DGEHRD.
void run_dgehrd_crosscheck(tu::Rng& rng, int n, int lda, int ilo, int ihi, int structure) {
  const auto a0 = make_dgehd2_input(rng, n, lda, ilo, ihi, structure);
  const std::size_t tlen = static_cast<std::size_t>(n) + 1;
  std::vector<double> tc(tlen, -77.0), tf(tlen, -77.0);
  std::vector<double> wc(static_cast<std::size_t>(n) + 2, kSentinel);
  const int lwork = n * 64 + 65 * 64 + 64;  // N*NB + TSIZE with NB <= NBMAX = 64
  std::vector<double> wf(static_cast<std::size_t>(lwork), kSentinel);
  auto ac = a0, af = a0;
  int ic = -999, iff = -999;

  for (int i = 1; i <= ilo - 1; ++i) tc[i - 1] = 0.0;           // dgehrd.f:249-251
  for (int i = lc::imax(1, ihi); i <= n - 1; ++i) tc[i - 1] = 0.0;  // dgehrd.f:252-254
  lc::dgehd2(n, ilo, ihi, ac.data(), lda, tc.data(), wc.data(), ic);
  fref::dgehrd(n, ilo, ihi, af.data(), lda, tf.data(), wf.data(), lwork, iff);

  CHECK(ic == 0 && iff == 0, "dgehrd info n=%d ilo=%d ihi=%d: %d vs %d", n, ilo, ihi, ic, iff);
  CHECK(tu::bits_equal(ac.data(), af.data(), ac.size()),
        "dgehrd A: n=%d ilo=%d ihi=%d structure=%d first diff at %ld", n, ilo, ihi, structure,
        tu::first_diff(ac.data(), af.data(), ac.size()));
  CHECK(tu::bits_equal(tc.data(), tf.data(), tlen), "dgehrd tau: n=%d ilo=%d ihi=%d structure=%d",
        n, ilo, ihi, structure);
}

void test_dgehd2() {
  for (int n : tu::kSizes) {
    for (int seed = 0; seed < 10; ++seed) {
      tu::Rng rng(15000 + 100 * n + seed);
      const auto ranges = ranges_for(rng, n);
      if (n <= 50) {
        // Small: every range x structure x lda.
        for (const Range& r : ranges)
          for (int st = 0; st < kAStructures; ++st)
            for (int lda : {n, n + 3}) run_dgehd2(rng, n, lda, r.ilo, r.ihi, st);
      } else {
        // Large: one rotating combination per seed; the 10 seeds cover every
        // structure and the full range, the sub-ranges and the lda padding.
        const std::size_t nr = ranges.size() - 1;  // skip the ilo == ihi range here
        const Range r = ranges[static_cast<std::size_t>(seed) % nr];
        run_dgehd2(rng, n, (seed & 1) ? n + 3 : n, r.ilo, r.ihi, seed % kAStructures);
      }
    }
  }

  // DGEHRD cross-check where DGEHRD is unblocked (NH <= 129): all sub-ranges.
  for (int n : tu::kSizes) {
    if (n > 129) continue;
    for (int seed = 0; seed < 3; ++seed) {
      tu::Rng rng(16000 + 100 * n + seed);
      for (const Range& r : ranges_for(rng, n)) {
        if (r.ihi - r.ilo + 1 > 129) continue;
        run_dgehrd_crosscheck(rng, n, n + (seed & 1) * 3, r.ilo, r.ihi, (seed + n) % kAStructures);
      }
    }
  }

  // Degenerate but valid sizes.
  {
    tu::Rng rng(17000);
    run_dgehd2(rng, 0, 1, 1, 0, 0);      // n = 0: ilo = 1, ihi = 0
    run_dgehd2(rng, 1, 1, 1, 1, 0);
    run_dgehd2(rng, 2, 2, 1, 2, 0);
  }

  // Argument errors: same info, A and tau untouched, XERBLA called with the
  // same routine name and argument number by the Fortran.
  struct Bad {
    int n, ilo, ihi, lda, expect;
  };
  const Bad bad[] = {
      {-1, 1, 1, 1, -1},  {5, 0, 3, 5, -2},  {5, 6, 6, 5, -2},   {0, 2, 0, 1, -2},
      {5, 3, 2, 5, -3},   {5, 1, 6, 5, -3},  {5, 5, 3, 5, -3}, {5, 1, 5, 4, -5},
      {5, 1, 5, 0, -5},   {0, 1, 0, 0, -5},  // n = 0: only LDA < MAX(1,N) rejects lda = 0
  };
  for (const Bad& b : bad) {
    const int nn = b.n > 0 ? b.n : 1;
    std::vector<double> a(static_cast<std::size_t>(nn) * nn + 8, 3.25);
    const auto a0 = a;
    std::vector<double> tc(nn + 1, -77.0), tf(nn + 1, -77.0), w(nn + 2, kSentinel);
    int ic = -999, iff = -999;
    lc::dgehd2(b.n, b.ilo, b.ihi, a.data(), b.lda, tc.data(), w.data(), ic);
    fref::reset_xerbla();
    auto af = a0;
    fref::dgehd2(b.n, b.ilo, b.ihi, af.data(), b.lda, tf.data(), w.data(), iff);
    CHECK(ic == b.expect && iff == b.expect, "dgehd2 error n=%d ilo=%d ihi=%d lda=%d: %d / %d, want %d",
          b.n, b.ilo, b.ihi, b.lda, ic, iff, b.expect);
    CHECK(fref::g_xerbla.count == 1 && fref::g_xerbla.info == -b.expect &&
              std::strcmp(fref::g_xerbla.name, "DGEHD2") == 0,
          "dgehd2 error n=%d ilo=%d ihi=%d lda=%d: xerbla %s %d (x%d)", b.n, b.ilo, b.ihi, b.lda,
          fref::g_xerbla.name, fref::g_xerbla.info, fref::g_xerbla.count);
    CHECK(tu::bits_equal(a.data(), a0.data(), a.size()), "dgehd2 error left A modified");
    CHECK(tu::bits_equal(tc.data(), tf.data(), tc.size()), "dgehd2 error left tau modified");
  }
}

}  // namespace

int main() {
  test_ila();
  test_dlarf1f();
  test_dgehd2();
  return tu::finish("test_householder");
}
