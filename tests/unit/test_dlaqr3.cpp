// Unit test: lapack_cpp DLAQR3 and dlaqr3_lwork vs the reference DLAQR3, bit
// for bit. test_dlaqr2.cpp includes this file with TEST_DLAQR2 defined and so
// runs the same cases on DLAQR2 and dlaqr2_lwork.
//
// Windows above 75 go through DLAQR4 in DLAQR3 (through DLAHQR in DLAQR2). The
// one branch still unported, blocked DGEHRD, needs a window with 130 or more
// undeflated eigenvalues and LWORK >= 3*JW + 4160: such calls are counted, not
// compared.
//
// Refs:    [BBM02]; [LAP12]
//
// Both sides run on identical copies of every array. NS, ND, SR, SI, H, Z, V,
// T, WV and WORK are compared by bit pattern over their whole buffers,
// padding and guard entries included (arrays that are only scratch too).
//
// Differences are classified, never silently accepted:
//   * the reference's results contain no NaN: every difference is a failure;
//   * the reference's results contain a NaN (non-finite input, or finite input
//     whose window overflows): differences are counted and printed in two
//     classes, "NaN-only" (every differing element is a NaN on both sides) and
//     "NaN-contaminated" (some are not). The latter come from the existing
//     ports of DLAHQR, DLANV2 and DTREXC, whose behaviour on NaN does not
//     follow the compiled reference.
//
// DORMQR's blocked branch ('R', 'N' here) is observed in the reference, not
// predicted: all other code writes only work(1:2*jw), DLARFT writes beyond it.
// Those calls are compared like all others, WORK included, and counted. With a
// window above 75 DLAQR3 calls DLAQR4, which writes WORK itself: there the
// branch is not observed.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include "fortran_ref.hpp"
#include "lapack_cpp/dlaqr2.hpp"
#include "lapack_cpp/dlaqr3.hpp"
#include "test_util.hpp"

#ifdef TEST_DLAQR2
#define AED_F dlaqr2_
#define AED_CPP lapack_cpp::dlaqr2
#define AED_LWORK lapack_cpp::dlaqr2_lwork
#define AED_NAME "dlaqr2"
constexpr bool kIsDlaqr3 = false;
#else
#define AED_F dlaqr3_
#define AED_CPP lapack_cpp::dlaqr3
#define AED_LWORK lapack_cpp::dlaqr3_lwork
#define AED_NAME "dlaqr3"
constexpr bool kIsDlaqr3 = true;
#endif

extern "C" void AED_F(const int* wantt, const int* wantz, const int* n, const int* ktop,
                        const int* kbot, const int* nw, double* h, const int* ldh,
                        const int* iloz, const int* ihiz, double* z, const int* ldz, int* ns,
                        int* nd, double* sr, double* si, double* v, const int* ldv,
                        const int* nh, double* t, const int* ldt, const int* nv, double* wv,
                        const int* ldwv, double* work, const int* lwork);

namespace lc = lapack_cpp;
using tu::Rng;

namespace {

constexpr double kSentinel = -7.25e33;
constexpr int kGuard = 8;

struct Tally {
  long calls = 0, full = 0, one_by_one = 0, empty = 0, all_deflate = 0, none_deflate = 0,
       partial = 0, pairs = 0, reflected = 0, infqr = 0, infqr_finite = 0, ormqr_blocked = 0,
       ormqr_blocked_strict = 0, ormqr_blocked_nan_diff = 0, ormqr_unblocked_ns_gt_33 = 0,
       jw_gt_75 = 0, jw_gt_75_strict = 0, gehrd_unported = 0, in_h = 0, min_lwork = 0, nonfinite = 0,
       ref_nan_calls = 0, nan_only_calls = 0, contaminated_calls = 0,
      contaminated_calls_finite = 0, strict_bad = 0, strict_bad_finite = 0, max_jw = 0;
} tally;

struct Case {
  const char* tag = "";
  bool wantt = true, wantz = true;
  int n = 1, ktop = 1, kbot = 1, nw = 1;
  int iloz = 1, ihiz = 1;
  int ldh = 1, ldz = 1, ldv = 1, nh = 1, ldt = 1, nv = 1, ldwv = 1;
  int lwork = 2;
  bool in_h = false;  // V, T, WV inside the lower triangle of H (dlaqr0.f:512-524)
};

struct Arrays {
  std::vector<double> h, z, sr, si, v, t, wv, work;
};

bool all_finite(const std::vector<double>& x) {
  for (double v : x)
    if (!std::isfinite(v)) return false;
  return true;
}

// Strict comparison, for results in which the reference has no NaN.
void compare(const Case& c, const char* name, const std::vector<double>& ours,
             const std::vector<double>& ref) {
  long diffs = 0;
  std::size_t first = 0;
  for (std::size_t i = 0; i < ours.size(); ++i)
    if (!tu::bits_equal(ours[i], ref[i]) && diffs++ == 0) first = i;
  CHECK(diffs == 0,
        "%s: %s differs in %ld entries, first at %ld: %a vs %a (n=%d ktop=%d kbot=%d nw=%d "
        "wantt=%d wantz=%d lwork=%d in_h=%d call %ld)",
        c.tag, name, diffs, static_cast<long>(first), diffs ? ours[first] : 0.0, diffs ? ref[first] : 0.0, c.n,
        c.ktop, c.kbot, c.nw, c.wantt, c.wantz, c.lwork, c.in_h, tally.calls);
}

bool has_nan(const std::vector<double>& x) {
  for (double v : x)
    if (std::isnan(v)) return true;
  return false;
}

// For results in which the reference has a NaN: count both kinds of difference
// and print the first calls of each.
void classify(const char* name, const std::vector<double>& ours, const std::vector<double>& ref,
              long& nan_only, long& other) {
  long n_here = 0, o_here = 0;
  std::size_t first_n = 0, first_o = 0;
  for (std::size_t i = 0; i < ours.size(); ++i) {
    if (tu::bits_equal(ours[i], ref[i])) continue;
    if (std::isnan(ours[i]) && std::isnan(ref[i])) {
      if (n_here++ == 0) first_n = i;
    } else {
      if (o_here++ == 0) first_o = i;
    }
  }
  nan_only += n_here;
  other += o_here;
  if (n_here > 0 && tally.nan_only_calls < 3)
    std::printf("NaN-only: call %ld %s, %ld entries, first [%zu] %016llx vs %016llx\n",
                tally.calls, name, n_here, first_n,
                static_cast<unsigned long long>(tu::bits_of(ours[first_n])),
                static_cast<unsigned long long>(tu::bits_of(ref[first_n])));
  if (o_here > 0 && tally.contaminated_calls < 3)
    std::printf("NaN-contaminated: call %ld %s, %ld entries, first [%zu] %a vs %a\n",
                tally.calls, name, o_here, first_o, ours[first_o], ref[first_o]);
}

std::vector<double> filled(std::size_t count) {
  return std::vector<double>(count + kGuard, kSentinel);
}

// Run one case on copies of h0 (ldh x n) and z0 (ldz x n).
void run(const Case& c, const std::vector<double>& h0, const std::vector<double>& z0) {
  ++tally.calls;
  const int jw = std::min(c.nw, c.kbot - c.ktop + 1);
  const std::size_t jc = static_cast<std::size_t>(std::max(jw, 1));
  Arrays a;
  a.h = h0;
  a.z = z0;
  a.sr = filled(static_cast<std::size_t>(c.n));
  a.si = a.sr;
  if (!c.in_h) {
    a.v = filled(static_cast<std::size_t>(c.ldv) * jc);
    // One spare column: the reference may read T(JW+1,JW) (dlaqr3.f:526).
    a.t = filled(static_cast<std::size_t>(c.ldt) * (std::max<std::size_t>(c.nh, jc) + 1));
    a.wv = filled(static_cast<std::size_t>(c.ldwv) * jc);
  }
  a.work = filled(static_cast<std::size_t>(std::max(c.lwork, 1)));
  Arrays b = a;

  auto ptrs = [&](Arrays& x, double*& v, double*& t, double*& wv) {
    if (c.in_h) {
      const int kv = c.n - c.nw + 1, kt = c.nw + 1, kwv = c.nw + 2;
      v = x.h.data() + (kv - 1);
      t = x.h.data() + (kv - 1) + static_cast<std::size_t>(kt - 1) * c.ldh;
      wv = x.h.data() + (kwv - 1);
    } else {
      v = x.v.data();
      t = x.t.data();
      wv = x.wv.data();
    }
  };

  double *v1, *t1, *wv1, *v2, *t2, *wv2;
  ptrs(a, v1, t1, wv1);
  ptrs(b, v2, t2, wv2);

  int ns1 = -99, nd1 = -99, ns2 = -99, nd2 = -99, unported = -99;
  AED_CPP(c.wantt, c.wantz, c.n, c.ktop, c.kbot, c.nw, a.h.data(), c.ldh, c.iloz, c.ihiz,
             a.z.data(), c.ldz, ns1, nd1, a.sr.data(), a.si.data(), v1, c.ldv, c.nh, t1, c.ldt,
             c.nv, wv1, c.ldwv, a.work.data(), c.lwork, unported);

  const int wt = c.wantt, wz = c.wantz;
  fref::reset_xerbla();
  AED_F(&wt, &wz, &c.n, &c.ktop, &c.kbot, &c.nw, b.h.data(), &c.ldh, &c.iloz, &c.ihiz,
          b.z.data(), &c.ldz, &ns2, &nd2, b.sr.data(), b.si.data(), v2, &c.ldv, &c.nh, t2, &c.ldt,
          &c.nv, wv2, &c.ldwv, b.work.data(), &c.lwork);
  CHECK(fref::g_xerbla.count == 0, "%s: xerbla %s %d", c.tag, fref::g_xerbla.name,
        fref::g_xerbla.info);

  if (c.lwork == -1) {
    CHECK(unported == 0 && ns1 == -99 && nd1 == -99, "query touched ns/nd");
    CHECK(a.work[0] == AED_LWORK(c.ktop, c.kbot, c.nw), "query value");
    compare(c, "WORK", a.work, b.work);
    compare(c, "H", a.h, b.h);
    compare(c, "Z", a.z, b.z);
    return;
  }

  const bool big = jw > 75 && c.ktop <= c.kbot;
  if (unported == lc::kUnportedDgehrdBlocked) {
    ++tally.gehrd_unported;
    CHECK(jw >= 130 && c.lwork >= 3 * jw + 4160, "%s: DGEHRD unported with jw=%d lwork=%d", c.tag,
          jw, c.lwork);
    return;
  }

  bool ref_blocked = false;
  if (c.ktop <= c.kbot && c.nw >= 1 && !(kIsDlaqr3 && big))
    for (std::size_t i = 2 * static_cast<std::size_t>(jw); i < b.work.size(); ++i)
      if (!tu::bits_equal(b.work[i], kSentinel)) ref_blocked = true;
  if (ref_blocked) ++tally.ormqr_blocked;
  CHECK(unported == 0, "%s: unported=%d (reference blocked=%d jw=%d lwork=%d)", c.tag, unported,
        ref_blocked, jw, c.lwork);

  const bool finite = all_finite(h0);
  if (!finite) ++tally.nonfinite;
  const bool ref_nan = has_nan(b.sr) || has_nan(b.si) || has_nan(b.h) || has_nan(b.z) ||
                       has_nan(b.v) || has_nan(b.t) || has_nan(b.wv) || has_nan(b.work);
  const struct {
    const char* name;
    const std::vector<double>&ours, &ref;
  } arrays[] = {{"SR", a.sr, b.sr}, {"SI", a.si, b.si}, {"H", a.h, b.h},
                {"Z", a.z, b.z},    {"V", a.v, b.v},    {"T", a.t, b.t},
                {"WV", a.wv, b.wv}, {"WORK", a.work, b.work}};
  if (!ref_nan) {
    if (ref_blocked) ++tally.ormqr_blocked_strict;
    const long before = tu::g_failures;
    CHECK(ns1 == ns2 && nd1 == nd2, "%s: ns %d vs %d, nd %d vs %d (n=%d ktop=%d kbot=%d nw=%d)",
          c.tag, ns1, ns2, nd1, nd2, c.n, c.ktop, c.kbot, c.nw);
    for (const auto& x : arrays) compare(c, x.name, x.ours, x.ref);
    if (tu::g_failures != before) {
      ++tally.strict_bad;
      if (finite) ++tally.strict_bad_finite;
    }
  } else {
    ++tally.ref_nan_calls;
    long nan_only = 0, other = 0;
    for (const auto& x : arrays) classify(x.name, x.ours, x.ref, nan_only, other);
    if (ns1 != ns2 || nd1 != nd2) ++other;
    if (ref_blocked && (other > 0 || nan_only > 0)) ++tally.ormqr_blocked_nan_diff;
    if (other > 0) {
      ++tally.contaminated_calls;
      if (finite) ++tally.contaminated_calls_finite;
    } else if (nan_only > 0) {
      ++tally.nan_only_calls;
    }
  }

  if (c.in_h) ++tally.in_h;
  if (big) {
    ++tally.jw_gt_75;
    if (!ref_nan) ++tally.jw_gt_75_strict;
  }
  if (c.ktop > c.kbot || c.nw < 1) {
    ++tally.empty;
    return;
  }
  if (jw == 1) {
    ++tally.one_by_one;
    return;
  }
  ++tally.full;
  tally.max_jw = std::max<long>(tally.max_jw, jw);
  if (c.lwork == 2 * jw) ++tally.min_lwork;
  const int infqr = jw - nd2 - ns2;
  if (infqr > 0) {
    ++tally.infqr;
    if (finite) ++tally.infqr_finite;
  }
  if (nd2 == jw) ++tally.all_deflate;
  else if (nd2 == 0) ++tally.none_deflate;
  else ++tally.partial;
  bool pair = false;
  for (int i = c.kbot - jw + 1; i <= c.kbot - infqr; ++i)
    if (b.si[i - 1] != 0.0) pair = true;
  if (pair) ++tally.pairs;
  if (ns2 + infqr > 1 && b.work[1] != kSentinel) ++tally.reflected;
  if (ns2 > 33 && !ref_blocked) ++tally.ormqr_unblocked_ns_gt_33;
}

// ---- matrices --------------------------------------------------------------

double tiny_value(Rng& rng) {
  const double list[] = {0.0,    -0.0,   1e-18,  -1e-12, 1e-8,    1e-15,
                         1e-100, 1e-290, 1e-300, 1e-308, 4.9e-324, 2.2e-16};
  return list[rng.uniform_int(0, 11)];
}

constexpr int kFamilies = 14;

// Fill the Hessenberg part of the leading n x n block of h by family. The
// padding rows keep their random values; everything below the subdiagonal of
// the block is zero.
void fill_family(Rng& rng, std::vector<double>& h, int n, int ldh, int family) {
  auto H = [&](int i, int j) -> double& {
    return h[(i - 1) + static_cast<std::size_t>(j - 1) * ldh];
  };
  for (int j = 1; j <= n; ++j)
    for (int i = 1; i <= n; ++i) H(i, j) = i <= j + 1 ? rng.normal() : 0.0;
  switch (family) {
    case 0:  // random Hessenberg
      break;
    case 1:  // many small subdiagonals: weakly coupled blocks, partial deflation
      for (int i = 2; i <= n; ++i)
        if (rng.uniform_int(0, 2) == 0)
          H(i, i - 1) *= std::ldexp(1.0, -rng.uniform_int(10, 60));
      break;
    case 2:  // all subdiagonals small
      for (int i = 2; i <= n; ++i) H(i, i - 1) *= std::ldexp(1.0, -rng.uniform_int(2, 20));
      break;
    case 3:  // zero and tiny subdiagonals
      for (int i = 2; i <= n; ++i)
        if (rng.uniform_int(0, 3) == 0) H(i, i - 1) = tiny_value(rng);
      break;
    case 4:  // graded
      for (int j = 1; j <= n; ++j) {
        const double g = std::ldexp(1.0, -3 * (rng.uniform_int(0, 1) ? j : n - j) % 200);
        for (int i = 1; i <= std::min(n, j + 1); ++i) H(i, j) *= g;
      }
      break;
    case 5:  // small integers, many zeros and ties
      for (int j = 1; j <= n; ++j)
        for (int i = 1; i <= std::min(n, j + 1); ++i) H(i, j) = rng.uniform_int(-1, 1);
      break;
    case 6:  // zero diagonal (FOO = 0 and |S| takes over)
      for (int j = 1; j <= n; ++j)
        for (int i = 1; i <= std::min(n, j + 1); ++i)
          H(i, j) = (i < j && rng.uniform_int(0, 1)) ? rng.normal() : 0.0;
      for (int i = 2; i <= n; ++i) H(i, i - 1) = rng.uniform_int(0, 1) ? 1.0 : 0.0;
      break;
    case 7: {  // cyclic shift, perturbed
      for (int j = 1; j <= n; ++j)
        for (int i = 1; i <= n; ++i) H(i, j) = 0.0;
      for (int i = 2; i <= n; ++i) H(i, i - 1) = 1.0;
      H(1, n) = 1.0;
      if (rng.uniform_int(0, 1) && n > 1) H(rng.uniform_int(1, n), n) += 1e-13;
      break;
    }
    case 8: {  // extreme magnitudes
      const double s[] = {1e300, 1e-300, 1e-310, 1e154, 1e-154, 5e307};
      const double f = s[rng.uniform_int(0, 5)];
      for (int j = 1; j <= n; ++j)
        for (int i = 1; i <= std::min(n, j + 1); ++i) H(i, j) *= f;
      break;
    }
    case 9: {  // equal and nearly equal complex pairs: DTREXC swaps near rejection
      const double re = rng.uniform_int(-2, 2), im = rng.uniform_int(1, 3);
      const double eps = std::ldexp(1.0, -rng.uniform_int(20, 52));
      for (int j = 1; j <= n; ++j)
        for (int i = 1; i <= std::min(n, j + 1); ++i)
          H(i, j) = i < j ? rng.normal() * (rng.uniform_int(0, 1) ? 1.0 : 1e4) : 0.0;
      for (int i = 1; i <= n; i += 2) {
        H(i, i) = re + eps * rng.uniform_int(-2, 2);
        if (i < n) {
          H(i + 1, i + 1) = H(i, i);
          H(i, i + 1) = im;
          H(i + 1, i) = -im - eps * rng.uniform_int(-2, 2);
          if (i + 2 <= n) H(i + 2, i + 1) = tiny_value(rng);
        }
      }
      break;
    }
    case 10: {  // clustered real eigenvalues, large coupling (graded Jordan-like)
      for (int j = 1; j <= n; ++j)
        for (int i = 1; i <= std::min(n, j + 1); ++i) H(i, j) = 0.0;
      for (int i = 1; i <= n; ++i) {
        H(i, i) = 1.0 + std::ldexp(static_cast<double>(rng.uniform_int(-3, 3)), -50);
        if (i < n) H(i, i + 1) = rng.uniform_int(0, 1) ? 1e3 : 1.0;
        if (i > 1) H(i, i - 1) = std::ldexp(1.0, -rng.uniform_int(10, 55));
      }
      break;
    }
    case 11:  // symmetric tridiagonal: all real eigenvalues
      for (int j = 1; j <= n; ++j)
        for (int i = 1; i <= j - 2; ++i) H(i, j) = 0.0;
      for (int i = 2; i <= n; ++i) {
        if (rng.uniform_int(0, 3) == 0) H(i, i - 1) *= 1e-9;
        H(i - 1, i) = H(i, i - 1);
      }
      break;
    case 12:  // skew-symmetric tridiagonal plus shift: only complex pairs
      for (int j = 1; j <= n; ++j)
        for (int i = 1; i <= j - 2; ++i) H(i, j) = 0.0;
      for (int i = 1; i <= n; ++i) H(i, i) = 0.5;
      for (int i = 2; i <= n; ++i) {
        H(i, i - 1) = 1.0 + std::fabs(H(i, i - 1));
        if (rng.uniform_int(0, 3) == 0) H(i, i - 1) *= 1e-7;
        H(i - 1, i) = -H(i, i - 1);
      }
      break;
    case 13:  // entries spread over many magnitudes
      for (int j = 1; j <= n; ++j)
        for (int i = 1; i <= std::min(n, j + 1); ++i)
          H(i, j) *= std::ldexp(1.0, rng.uniform_int(-60, 60));
      break;
    default: break;
  }
}

// A random case with its H and Z. nwmax bounds the window.
void random_case(Rng& rng, int n, int nwmax, int family, bool in_h, const char* tag) {
  Case c;
  c.tag = tag;
  c.n = n;
  c.in_h = in_h;
  c.wantt = rng.uniform_int(0, 1);
  c.wantz = rng.uniform_int(0, 1);

  // Active block.
  const int shape = rng.uniform_int(0, 3);
  c.ktop = 1;
  c.kbot = n;
  if (shape == 1) c.ktop = rng.uniform_int(1, n);
  if (shape == 2) c.kbot = rng.uniform_int(1, n);
  if (shape == 3) {
    c.ktop = rng.uniform_int(1, n);
    c.kbot = rng.uniform_int(c.ktop, n);
  }
  const int size = c.kbot - c.ktop + 1;
  c.nw = rng.uniform_int(1, std::min(size, nwmax));
  if (rng.uniform_int(0, 5) == 0) c.nw = std::min(size, nwmax);          // KWTOP = KTOP often
  if (rng.uniform_int(0, 7) == 0) c.nw = rng.uniform_int(1, std::min(size, 4));
  if (rng.uniform_int(0, 30) == 0 && size <= nwmax) c.nw = size + 3;     // NW > block

  c.ldh = n + rng.uniform_int(0, 3);
  c.ldz = n + rng.uniform_int(0, 3);
  c.iloz = rng.uniform_int(0, 1) ? 1 : rng.uniform_int(1, n);
  c.ihiz = rng.uniform_int(0, 1) ? n : rng.uniform_int(c.iloz, n);

  if (in_h) {
    // dlaqr0.f:420, 512-516: NW <= (N-1)/3.
    c.nw = rng.uniform_int(1, std::min({(n - 1) / 3, nwmax, size}));
    c.ldv = c.ldt = c.ldwv = c.ldh;
    c.nh = (n - c.nw - 1) - (c.nw + 1) + 1;
    c.nv = (n - c.nw) - (c.nw + 2) + 1;
  }
  const int jw = std::min(c.nw, size);
  if (!in_h) {
    c.ldv = jw + rng.uniform_int(0, 2);
    c.ldt = jw + rng.uniform_int(0, 2);
    c.nh = rng.uniform_int(0, 2) ? rng.uniform_int(1, 7) : jw + rng.uniform_int(0, n);
    c.nv = rng.uniform_int(0, 2) ? rng.uniform_int(1, 7) : jw + rng.uniform_int(0, n);
    c.ldwv = c.nv + rng.uniform_int(0, 2);
  }

  const int opt = AED_LWORK(c.ktop, c.kbot, c.nw);
  switch (rng.uniform_int(0, 4)) {
    case 0: c.lwork = std::max(2 * jw, 1); break;
    case 1: c.lwork = std::max(opt, 2 * c.nw); break;
    case 2: c.lwork = std::max(2 * jw, 1) + rng.uniform_int(0, 3 * jw + 1); break;
    // Around DORMQR's crossover to reduced NB: LWORK-JW = 2*JW + TSIZE.
    case 3: c.lwork = std::max(2 * jw, 3 * jw + 4160 + rng.uniform_int(-3, 3)); break;
    default: c.lwork = std::max(2 * jw, opt + rng.uniform_int(-2 * jw, 100)); break;
  }

  std::vector<double> h(static_cast<std::size_t>(c.ldh) * n + kGuard);
  for (double& x : h) x = rng.normal();
  fill_family(rng, h, n, c.ldh, family);
  auto H = [&](int i, int j) -> double& {
    return h[(i - 1) + static_cast<std::size_t>(j - 1) * c.ldh];
  };
  if (in_h) {
    // DLAQR0 leaves leftovers below the subdiagonal.
    for (int j = 1; j <= n; ++j)
      for (int i = j + 2; i <= n; ++i) H(i, j) = rng.uniform_int(0, 1) ? 0.0 : rng.normal();
  }
  if (c.ktop > 1) H(c.ktop, c.ktop - 1) = 0.0;
  if (c.kbot < n) H(c.kbot + 1, c.kbot) = 0.0;
  // The spike.
  const int kwtop = c.kbot - jw + 1;
  if (kwtop > c.ktop) {
    switch (rng.uniform_int(0, 5)) {
      case 0: H(kwtop, kwtop - 1) = tiny_value(rng); break;
      case 1: H(kwtop, kwtop - 1) *= std::ldexp(1.0, -rng.uniform_int(20, 60)); break;
      case 2: H(kwtop, kwtop - 1) *= std::ldexp(1.0, rng.uniform_int(0, 30)); break;
      default: break;
    }
  }
  std::vector<double> z(static_cast<std::size_t>(c.ldz) * n + kGuard);
  for (double& x : z) x = rng.normal();
  run(c, h, z);
}

// Plain full-block case on a given H (used for the targeted tests).
Case plain_case(const char* tag, int n, int ktop, int kbot, int nw, int lwork) {
  Case c;
  c.tag = tag;
  c.n = n;
  c.ktop = ktop;
  c.kbot = kbot;
  c.nw = nw;
  c.ihiz = n;
  const int jw = std::max(1, std::min(nw, kbot - ktop + 1));
  c.ldh = c.ldz = std::max(1, n);
  c.ldv = c.ldt = jw;
  c.nh = c.nv = c.ldwv = std::max(1, n);
  c.lwork = lwork;
  return c;
}

std::vector<double> family_h(Rng& rng, int n, int family) {
  std::vector<double> h(static_cast<std::size_t>(n) * n + kGuard, 1.5);
  fill_family(rng, h, n, n, family);
  return h;
}

void test_lwork() {
  std::vector<double> dummy;
  long checked = 0;
  for (int jw = 1; jw <= 7000; ++jw) {
    for (int variant = 0; variant < 2; ++variant) {
      if (variant == 1 && jw > 800) continue;
      // variant 1: a subrange, with NW larger than the block.
      const int ktop = variant ? 4 : 1;
      const int kbot = ktop + jw - 1;
      const int nw = variant ? jw + 5 : jw;
      const int n = kbot + (variant ? 2 : 0), query = -1, one = 1, ld = jw;
      const int wt = 1;
      int ns = 0, nd = 0;
      double work = kSentinel, x = 0.0;
      fref::reset_xerbla();
      AED_F(&wt, &wt, &n, &ktop, &kbot, &nw, &x, &n, &one, &n, &x, &n, &ns, &nd, &x, &x, &x,
              &ld, &jw, &x, &ld, &jw, &x, &ld, &work, &query);
      CHECK(fref::g_xerbla.count == 0, "jw=%d xerbla %s", jw, fref::g_xerbla.name);
      const int ours = AED_LWORK(ktop, kbot, nw);
      CHECK(work == ours, AED_NAME "_lwork(jw=%d, variant %d) = %d, reference %.0f", jw, variant,
            ours, work);
      ++checked;
      // The query through the routine itself.
      double mine = kSentinel;
      int unported = -1;
      AED_CPP(true, true, n, ktop, kbot, nw, &x, n, 1, n, &x, n, ns, nd, &x, &x, &x, ld, jw,
                 &x, ld, jw, &x, ld, &mine, -1, unported);
      CHECK(mine == work && unported == 0, "query call jw=%d", jw);
    }
  }
  // Empty block and empty window.
  for (int nw : {-1, 0, 1, 5}) {
    for (int kbot : {2, 3, 7}) {
      const int ktop = 3;
      Case c = plain_case("query-empty", 8, ktop, kbot, nw, -1);
      std::vector<double> h(64 + kGuard, 1.0), z = h;
      run(c, h, z);
    }
  }
  std::printf(AED_NAME "_lwork: %ld queries compared (jw = 1..7000)\n", checked);
}

void test_empty() {
  Rng rng(5);
  for (int nw : {-1, 0, 1, 3}) {
    Case c = plain_case("empty-block", 8, 5, 4, nw, 100);
    run(c, family_h(rng, 8, 0), family_h(rng, 8, 0));
    c = plain_case("empty-window", 8, 2, 7, std::min(nw, 0), 100);
    run(c, family_h(rng, 8, 0), family_h(rng, 8, 0));
  }
}

// jw = 1 with the subdiagonal exactly at, just below and just above the
// deflation threshold, and with a NaN (which the compiled MAX turns into
// SMLNUM).
void test_one_by_one() {
  Rng rng(6);
  const double eps = std::numeric_limits<double>::epsilon();
  for (double d : {3.0, -3.0, 0.0, 1e-320, 1e300,
                   std::numeric_limits<double>::quiet_NaN(),
                   std::numeric_limits<double>::infinity()}) {
    const int n = 4;
    const double smlnum = std::numeric_limits<double>::min() * (n / eps);
    const double thr = std::isnan(d) ? smlnum : std::max(smlnum, eps * std::fabs(d));
    for (double s : {0.0, thr, -thr, std::nextafter(thr, 0.0), std::nextafter(thr, 1e308), 1.0,
                     std::numeric_limits<double>::quiet_NaN()}) {
      for (int ktop : {1, 4}) {
        std::vector<double> h = family_h(rng, n, 0);
        h[3 + 3 * n] = d;
        h[3 + 2 * n] = ktop == 4 ? 0.0 : s;
        Case c = plain_case("jw=1", n, ktop, 4, 1, 2);
        run(c, h, family_h(rng, n, 0));
      }
    }
  }
}

// DORMQR's blocked branch: windows where (almost) nothing deflates, so that
// more than 33 shifts remain, with LWORK on both sides of every NB decision.
void test_many_shifts() {
  Rng rng(7);
  for (int jw : {33, 34, 35, 36, 50, 75}) {
    for (int extra : {1, 3}) {
      for (int rep = 0; rep < 3; ++rep) {
        const int n = jw + extra;
        std::vector<double> h = family_h(rng, n, rep == 2 ? 12 : 0);
        h[extra + static_cast<std::size_t>(extra - 1) * n] = 100.0;  // a large spike
        const int opt = AED_LWORK(1, n, jw);
        for (int lwork : {2 * jw, 3 * jw, 3 * jw + 4159, 3 * jw + 4160, 3 * jw + 4161,
                          33 * jw + 4159, 33 * jw + 4160, opt, opt + 1000}) {
          Case c = plain_case("many-shifts", n, 1, n, jw, lwork);
          c.wantt = rep != 1;
          run(c, h, family_h(rng, n, 0));
        }
      }
    }
  }
}

// The family of a random case above 75: not 8 (see below).
int large_family(int it) { return it % kFamilies == 8 ? 0 : it % kFamilies; }

// Around NMIN = 75 and up to 150 (DLAQR4 in DLAQR3), every family, with LWORK
// from the minimum to above the optimum.
void test_large_windows() {
  Rng rng(8);
  for (int jw : {75, 76, 77, 90, 100, 128, 129, 130, 131, 150}) {
    for (int family = 0; family < kFamilies; ++family) {
      // Family 8 (extreme magnitudes) often overflows; DLAQR4 then runs NaNs to
      // its iteration limit, tens of seconds a call: only the smallest sizes.
      if (family == 8 && jw > 77) continue;
      const int n = jw + 1 + family % 3;
      const std::vector<double> h = family_h(rng, n, family), z = family_h(rng, n, 0);
      const int opt = AED_LWORK(1, n, jw);
      for (int lwork : {2 * jw, 3 * jw + 4159, 3 * jw + 4160, opt, 40 * jw + 5000}) {
        Case c = plain_case("jw>75", n, 1, n, jw, lwork);
        c.wantt = family % 3 != 1;
        c.wantz = family % 4 != 2;
        run(c, h, z);
      }
    }
  }
  // A symmetric tridiagonal window with a large spike: no eigenvector has a
  // small first component, so nothing deflates except the one eigenvalue split
  // off at the bottom, and DGEHRD and DORMQR get NS = JW - 1. (With no
  // deflation at all the window is left as it was and neither is called.) From
  // NS = 130 and with LWORK >= 3*JW + 4160 DGEHRD would block.
  for (int jw : {100, 129, 130, 131, 140, 150}) {
    const int n = jw + 2;
    std::vector<double> h(static_cast<std::size_t>(n) * n + kGuard, 0.0);
    for (int i = 0; i < n; ++i) {
      h[i + static_cast<std::size_t>(i) * n] = 2.0 + 1e-3 * rng.normal();
      if (i + 1 < n) h[i + 1 + static_cast<std::size_t>(i) * n] = -1.0;
      if (i + 1 < n) h[i + static_cast<std::size_t>(i + 1) * n] = -1.0;
    }
    h[2 + static_cast<std::size_t>(1) * n] = 100.0;  // H(3,2), the spike
    h[(n - 1) + static_cast<std::size_t>(n - 2) * n] = 1e-30;
    h[(n - 2) + static_cast<std::size_t>(n - 1) * n] = 1e-30;
    const std::vector<double> z = family_h(rng, n, 0);
    for (int lwork : {2 * jw, 3 * jw, 3 * jw + 4159, 3 * jw + 4160, 33 * jw + 4160,
                      AED_LWORK(1, n, jw)}) {
      Case c = plain_case("jw>75 big spike", n, 1, n, jw, lwork);
      run(c, h, z);
    }
  }
  // Random shapes (subranges, strides, slab sizes), separate arrays.
  for (int it = 0; it < 1200; ++it) {
    Case c;
    c.tag = "jw>75 random";
    const int jw = rng.uniform_int(76, 150);
    const int below = rng.uniform_int(0, 3), above = rng.uniform_int(0, 12);
    c.kbot = above + jw;
    c.n = c.kbot + below;
    c.ktop = rng.uniform_int(0, 2) ? 1 : rng.uniform_int(1, above + 1);
    c.nw = jw;
    c.wantt = rng.uniform_int(0, 1);
    c.wantz = rng.uniform_int(0, 1);
    c.ldh = c.n + rng.uniform_int(0, 3);
    c.ldz = c.n + rng.uniform_int(0, 3);
    c.iloz = rng.uniform_int(0, 1) ? 1 : rng.uniform_int(1, c.n);
    c.ihiz = rng.uniform_int(0, 1) ? c.n : rng.uniform_int(c.iloz, c.n);
    c.ldv = jw + rng.uniform_int(0, 2);
    c.ldt = jw + rng.uniform_int(0, 2);
    c.nh = rng.uniform_int(0, 1) ? rng.uniform_int(1, 40) : jw + rng.uniform_int(0, c.n);
    c.nv = rng.uniform_int(0, 1) ? rng.uniform_int(1, 40) : jw + rng.uniform_int(0, c.n);
    c.ldwv = c.nv + rng.uniform_int(0, 2);
    const int opt = AED_LWORK(c.ktop, c.kbot, c.nw);
    switch (it % 4) {
      case 0: c.lwork = 2 * jw; break;
      case 1: c.lwork = 2 * jw + rng.uniform_int(0, 4 * jw); break;
      case 2: c.lwork = opt; break;
      default: c.lwork = 3 * jw + 4160 + rng.uniform_int(-200, 200); break;
    }
    std::vector<double> h(static_cast<std::size_t>(c.ldh) * c.n + kGuard);
    for (double& x : h) x = rng.normal();
    fill_family(rng, h, c.n, c.ldh, large_family(it));
    auto H = [&](int i, int j) -> double& {
      return h[(i - 1) + static_cast<std::size_t>(j - 1) * c.ldh];
    };
    if (c.ktop > 1) H(c.ktop, c.ktop - 1) = 0.0;
    if (c.kbot < c.n) H(c.kbot + 1, c.kbot) = 0.0;
    const int kwtop = c.kbot - jw + 1;
    if (kwtop > c.ktop && rng.uniform_int(0, 2) == 0)
      H(kwtop, kwtop - 1) *= std::ldexp(1.0, -rng.uniform_int(20, 60));
    std::vector<double> z(static_cast<std::size_t>(c.ldz) * c.n + kGuard);
    for (double& x : z) x = rng.normal();
    run(c, h, z);
  }
  // The DLAQR0 layout (leftovers below the subdiagonal; NW <= (N-1)/3).
  for (int it = 0; it < 250; ++it) {
    const int n = rng.uniform_int(229, 460);
    Case c;
    c.tag = "jw>75 in-H";
    c.n = n;
    c.in_h = true;
    c.wantt = rng.uniform_int(0, 1);
    c.wantz = rng.uniform_int(0, 1);
    c.ktop = 1;
    c.kbot = rng.uniform_int(0, 2) ? n : rng.uniform_int(n / 2, n);
    c.nw = rng.uniform_int(76, std::min({(n - 1) / 3, 150, c.kbot}));
    c.ldh = c.ldz = c.ldv = c.ldt = c.ldwv = n + rng.uniform_int(0, 3);
    c.nh = (n - c.nw - 1) - (c.nw + 1) + 1;
    c.nv = (n - c.nw) - (c.nw + 2) + 1;
    c.ihiz = n;
    c.lwork = it % 3 == 0 ? 2 * c.nw : (it % 3 == 1 ? AED_LWORK(c.ktop, c.kbot, c.nw) : n);
    c.lwork = std::max(c.lwork, 2 * c.nw);
    std::vector<double> h(static_cast<std::size_t>(c.ldh) * n + kGuard);
    for (double& x : h) x = rng.normal();
    fill_family(rng, h, n, c.ldh, large_family(it));
    for (int j = 1; j <= n; ++j)
      for (int i = j + 2; i <= n; ++i)
        h[(i - 1) + static_cast<std::size_t>(j - 1) * c.ldh] =
            rng.uniform_int(0, 1) ? 0.0 : rng.normal();
    if (c.kbot < n) h[c.kbot + static_cast<std::size_t>(c.kbot - 1) * c.ldh] = 0.0;
    std::vector<double> z(static_cast<std::size_t>(c.ldz) * n + kGuard);
    for (double& x : z) x = rng.normal();
    run(c, h, z);
  }
  // A non-finite entry in a window above 75.
  for (int it = 0; it < 12; ++it) {
    const int jw = 76 + 2 * it, n = jw + 1;
    std::vector<double> h = family_h(rng, n, it % 3);
    const int i = rng.uniform_int(2, n), j = rng.uniform_int(i - 1, n);
    h[(i - 1) + static_cast<std::size_t>(j - 1) * n] =
        it % 2 ? std::numeric_limits<double>::infinity()
               : std::numeric_limits<double>::quiet_NaN();
    Case c = plain_case("jw>75 non-finite", n, 1, n, jw, it % 4 < 2 ? 2 * jw : 4 * jw);
    run(c, h, family_h(rng, n, 0));
  }
}

// DLAHQR failure on the window. A NaN in the upper part of the window leaves
// the lower part converged and INFQR > 0.
void test_nan() {
  Rng rng(9);
  const double bad[] = {std::numeric_limits<double>::quiet_NaN(),
                        std::numeric_limits<double>::infinity(),
                        -std::numeric_limits<double>::infinity()};
  for (int it = 0; it < 3000; ++it) {
    const int n = rng.uniform_int(3, 30);
    const int jw = rng.uniform_int(2, n);
    std::vector<double> h = family_h(rng, n, it % 3);
    const int kwtop = n - jw + 1;
    // One non-finite entry in the Hessenberg part of the window, sometimes on
    // its last row or on the spike.
    int i = rng.uniform_int(kwtop, n);
    int j = rng.uniform_int(std::max(kwtop, i - 1), n);
    if (it % 2) {
      i = kwtop + rng.uniform_int(0, std::min(2, jw - 1));
      j = std::max(kwtop, i - 1 + rng.uniform_int(0, 1));
    }
    if (it % 11 == 0 && kwtop > 1) {
      i = kwtop;
      j = kwtop - 1;
    }
    h[(i - 1) + static_cast<std::size_t>(j - 1) * n] = bad[it % 5 < 3 ? 0 : 1 + it % 2];
    Case c = plain_case("non-finite", n, 1, n, jw, it % 2 ? 2 * jw : 100 * jw + 5000);
    c.wantt = it % 3 != 0;
    c.wantz = it % 4 != 0;
    run(c, h, family_h(rng, n, 0));
  }
}

// Small windows with entries drawn from a set of troublesome values: a search
// for finite input on which DLAHQR fails, and for rejected swaps.
void test_adversarial() {
  Rng rng(10);
  const double vals[] = {0.0,    1.0,      -1.0,   2.0,    0x1p-52, -0x1p-52, 1e-300, 1e300,
                         1e-308, 4.9e-324, 1e154,  1e-154, 1.7e308, -1.7e308, 0.5,    3.0};
  for (int it = 0; it < 60000; ++it) {
    const int n = rng.uniform_int(2, 12);
    const int jw = rng.uniform_int(2, n);
    std::vector<double> h(static_cast<std::size_t>(n) * n + kGuard, 1.5);
    const int nvals = it % 3 == 0 ? 16 : (it % 3 == 1 ? 7 : 5);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        h[i + static_cast<std::size_t>(j) * n] =
            i <= j + 1 ? vals[rng.uniform_int(0, nvals - 1)] : 0.0;
    Case c = plain_case("adversarial", n, 1, n, jw, it % 2 ? 2 * jw : 100 * jw + 5000);
    c.wantt = it % 5 != 0;
    run(c, h, family_h(rng, n, 0));
  }
}

// Nearly equal complex pairs with large coupling, hidden by a similarity and
// brought back to Hessenberg form: DTREXC rejects swaps while the sorting loop
// reorders the undeflated blocks (dlaqr3.f:558-562).
void test_close_pairs() {
  Rng rng(11);
  for (int it = 0; it < 40000; ++it) {
    const int pairs = rng.uniform_int(2, 4);
    const int m = 2 * pairs + (it % 4 == 0 ? 1 : 0);  // sometimes a real one too
    std::vector<double> q(static_cast<std::size_t>(m) * m, 0.0);
    auto Q = [&](int i, int j) -> double& { return q[i + static_cast<std::size_t>(j) * m]; };
    const double re = rng.uniform(-2.0, 2.0), im = rng.uniform(0.01, 2.0);
    const double delta = std::ldexp(1.0, -rng.uniform_int(8, 52));
    const double couple = std::ldexp(1.0, rng.uniform_int(0, 36));
    for (int j = 0; j < m; ++j)
      for (int i = 0; i < j; ++i) Q(i, j) = couple * rng.normal();
    for (int i = 0; i < m; i += 2) {
      Q(i, i) = re + delta * rng.normal();
      if (i + 1 < m) {
        const double skew = std::ldexp(1.0, rng.uniform_int(-12, 12));
        Q(i + 1, i + 1) = Q(i, i);
        Q(i, i + 1) = im * skew;
        Q(i + 1, i) = -im / skew * (1.0 + delta * rng.normal());
      }
    }
    // Similarity by a few plane rotations.
    for (int r = 0; r < 3 * m; ++r) {
      const int p = rng.uniform_int(0, m - 1), s = rng.uniform_int(0, m - 1);
      if (p == s) continue;
      const double t = rng.uniform(-1.0, 1.0);
      const double cs = 1.0 / std::sqrt(1.0 + t * t), sn = t * cs;
      lc::drot(m, &Q(p, 0), m, &Q(s, 0), m, cs, sn);
      lc::drot(m, &Q(0, p), 1, &Q(0, s), 1, cs, sn);
    }
    std::vector<double> tau(m), work(m);
    int info = 0;
    lc::dgehd2(m, 1, m, q.data(), m, tau.data(), work.data(), info);

    // Sometimes the window is scaled towards underflow (spike of order one),
    // where 2x2 swaps are rejected far more readily.
    const int shift = it % 2 == 0 ? rng.uniform_int(940, 1040) : 0;
    for (double& x : q) x = std::ldexp(x, -shift);
    // The window is the trailing block of a matrix one or two larger.
    const int extra = 1 + it % 2, n = m + extra;
    std::vector<double> h = family_h(rng, n, 0);
    for (int j = 0; j < m; ++j)
      for (int i = 0; i < m; ++i)
        h[(i + extra) + static_cast<std::size_t>(j + extra) * n] = i <= j + 1 ? Q(i, j) : 0.0;
    h[extra + static_cast<std::size_t>(extra - 1) * n] =
        shift ? 1.0 : couple * (1.0 + rng.uniform01());
    Case c = plain_case("close-pairs", n, 1, n, m, it % 3 ? 2 * m : 100 * m + 5000);
    c.wantt = it % 5 != 0;
    run(c, h, family_h(rng, n, 0));
  }
}

}  // namespace

int main() {
  test_lwork();
  test_empty();
  test_one_by_one();
  test_many_shifts();
  test_large_windows();
  test_nan();
  test_adversarial();
  test_close_pairs();

  Rng rng(20260102);
  // Small orders: every family many times (jw = 1, 2, 3 are frequent).
  for (int it = 0; it < 120000; ++it)
    random_case(rng, rng.uniform_int(1, 12), 75, it % kFamilies, false, "small");
  // Medium orders.
  for (int it = 0; it < 20000; ++it)
    random_case(rng, rng.uniform_int(13, 48), 75, it % kFamilies, false, "medium");
  // Large windows, up to 75.
  for (int it = 0; it < 2500; ++it)
    random_case(rng, rng.uniform_int(49, 110), 75, it % kFamilies, false, "large");
  // The DLAQR0 layout: V, T, WV inside the lower triangle of H.
  for (int it = 0; it < 20000; ++it)
    random_case(rng, rng.uniform_int(4, 60), 75, it % kFamilies, true, "in-H");
  for (int it = 0; it < 600; ++it)
    random_case(rng, rng.uniform_int(100, 240), 75, it % kFamilies, true, "in-H large");

  std::printf(
      AED_NAME ": %ld calls; %ld with jw >= 2 (max jw %ld): %ld all-deflate, %ld none-deflate, "
      "%ld partial, %ld with complex pairs, %ld with the spike reflected, %ld with "
      "LWORK = 2*JW\n",
      tally.calls, tally.full, tally.max_jw, tally.all_deflate, tally.none_deflate, tally.partial,
      tally.pairs, tally.reflected, tally.min_lwork);
  std::printf(
      AED_NAME ": %ld jw = 1; %ld empty; %ld in the DLAQR0 layout; %ld through DORMQR's blocked "
      "branch (%ld of them compared strictly, %ld with a NaN in the reference results and a "
      "difference); %ld with NS > 33 run unblocked\n",
      tally.one_by_one, tally.empty, tally.in_h, tally.ormqr_blocked, tally.ormqr_blocked_strict,
      tally.ormqr_blocked_nan_diff, tally.ormqr_unblocked_ns_gt_33);
  std::printf(AED_NAME ": %ld calls with jw > 75 compared (window factored by %s), %ld of them "
              "strictly; %ld more stopped at blocked DGEHRD (not compared)\n",
              tally.jw_gt_75, kIsDlaqr3 ? "DLAQR4" : "DLAHQR", tally.jw_gt_75_strict,
              tally.gehrd_unported);
  std::printf(
      AED_NAME ": DLAHQR failed on the window (INFQR > 0) in %ld calls, %ld of them with finite "
      "input; %ld calls with non-finite input\n",
      tally.infqr, tally.infqr_finite, tally.nonfinite);
  std::printf(
      AED_NAME ": %ld calls with NaN-free reference results differ (%ld of them with finite "
      "input)\n",
      tally.strict_bad, tally.strict_bad_finite);
  std::printf(
      AED_NAME ": calls whose reference results have no NaN were compared strictly. Reference "
      "results with a NaN: %ld calls; of these %ld differ only in NaN bit patterns and %ld "
      "differ elsewhere too (%ld of those with finite input)\n",
      tally.ref_nan_calls, tally.nan_only_calls, tally.contaminated_calls,
      tally.contaminated_calls_finite);
  CHECK(tally.all_deflate > 0 && tally.none_deflate > 0 && tally.partial > 0 && tally.pairs > 0,
        "a deflation outcome was not reached");
  CHECK(tally.gehrd_unported == 0, "DGEHRD reported unported: its blocked branch is ported");
  CHECK(tally.ormqr_blocked_strict > 0 && tally.ormqr_unblocked_ns_gt_33 > 0 &&
            tally.jw_gt_75_strict > 1000,
        "a DORMQR branch or the windows above 75 were not reached");
  CHECK(tally.infqr > 0 && tally.in_h > 0 && tally.min_lwork > 0, "a case class is empty");
  return tu::finish("test_" AED_NAME);
}
