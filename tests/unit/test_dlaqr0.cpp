// Unit test: lapack_cpp::dlaqr0 and dlaqr4 vs the reference DLAQR0 and DLAQR4,
// bit for bit, and dlaqr0_lwork / dlaqr4_lwork / dgeev_lwork vs the reference
// workspace queries.
//
// All of H (the lower triangle is DLAQR0's scratch), Z, WR, WI, INFO and all of
// WORK must be identical: (wantt, wantz) in all four combinations, ilo/ihi and
// iloz/ihiz subranges, LWORK at, below and above the optimum, and orders from 0
// to 900, and 3000. A case in which the port reports blocked DGEHRD
// (unported.hpp) is counted and not compared.
//
// The two paths into DLAQR4 are counted by running the DLAQR0 body once more
// with a policy that tallies them: deflation windows above 75 (DLAQR3 factors
// them with DLAQR4) and shift blocks above 75 (DLAQR0 calls DLAQR4).
//
// NaN input: only INFO is required to match. What the earlier ports (DLANV2,
// DROT) leave in the arrays on NaN input depends on the operand order the
// compiler picks (at -O2 they match, at -O0 some do not), so those differences
// are counted and printed. The DGEEV driver rejects non-finite input.
//
// The driver with the algorithm selector is checked at the end: equal to
// reference DGEEV up to kMaxMultishiftN (blocked DGEHRD runs from n = 139), and
// kUnsupportedOrder with nothing written above it.
#include <cmath>
#include <cstdio>
#include <vector>

#include "fortran_ref.hpp"
#include "lapack_cpp/dgeev_eigvals.hpp"
#include "lapack_cpp/dlaqr0.hpp"
#include "lapack_cpp/dlaqr4.hpp"
#include "test_util.hpp"

namespace lc = lapack_cpp;
using tu::Rng;

extern "C" void dlaqr0_(const int* wantt, const int* wantz, const int* n, const int* ilo,
                        const int* ihi, double* h, const int* ldh, double* wr, double* wi,
                        const int* iloz, const int* ihiz, double* z, const int* ldz, double* work,
                        const int* lwork, int* info);
extern "C" void dlaqr4_(const int* wantt, const int* wantz, const int* n, const int* ilo,
                        const int* ihi, double* h, const int* ldh, double* wr, double* wi,
                        const int* iloz, const int* ihiz, double* z, const int* ldz, double* work,
                        const int* lwork, int* info);

namespace {

using Vec = std::vector<double>;

struct Tally {
  long cases = 0, compared = 0, info_pos = 0, unp_other = 0, unp_dgehrd = 0,
       large = 0, nan_cases = 0, nan_differ = 0;
} g_t0, g_t4;

// Calls of DLAQR4 made on behalf of one DLAQR0 run (the top level only).
struct Paths {
  long windows = 0, shifts = 0, max_jw = 0, max_ns = 0;
} g_here;
struct PathTally {
  long runs = 0, runs_windows = 0, runs_shifts = 0, windows = 0, shifts = 0, max_jw = 0,
       max_ns = 0;
} g_paths;

struct Counting : lc::detail::Dlaqr0Variant {
  static void aed(bool wantt, bool wantz, int n, int ktop, int kbot, int nw, double* h, int ldh,
                  int iloz, int ihiz, double* z, int ldz, int& ns, int& nd, double* sr,
                  double* si, double* v, int ldv, int nh, double* t, int ldt, int nv, double* wv,
                  int ldwv, double* work, int lwork, int& unported) {
    const int jw = nw < kbot - ktop + 1 ? nw : kbot - ktop + 1;
    if (jw > 75) {  // dlaqr3.f: IF( JW.GT.NMIN ) CALL DLAQR4
      ++g_here.windows;
      if (jw > g_here.max_jw) g_here.max_jw = jw;
    }
    Dlaqr0Variant::aed(wantt, wantz, n, ktop, kbot, nw, h, ldh, iloz, ihiz, z, ldz, ns, nd, sr,
                       si, v, ldv, nh, t, ldt, nv, wv, ldwv, work, lwork, unported);
  }
  static void shift_qr(int ns, int nmin, double* a, int lda, double* wr, double* wi, double* work,
                       int lwork, int& inf) {
    if (ns > nmin) {
      ++g_here.shifts;
      if (ns > g_here.max_ns) g_here.max_ns = ns;
    }
    Dlaqr0Variant::shift_qr(ns, nmin, a, lda, wr, wi, work, lwork, inf);
  }
};

void test_queries() {
  // DLAQR4 and DLAQR0 queries on subranges and large orders.
  for (int n = 1; n <= 7000; n += n < 700 ? 1 : 37) {
    for (int variant = 0; variant < 3; ++variant) {
      const int ilo = variant == 0 ? 1 : 1 + n / 7;
      const int ihi = variant == 2 ? (n - n / 5 > ilo ? n - n / 5 : n) : n;
      const int wt = 0, wz = 0, one = 1, m1 = -1;
      double q = -1.0, dummy = 0.0, a = 0.0;
      int info = -1;
      dlaqr4_(&wt, &wz, &n, &ilo, &ihi, &a, &n, &dummy, &dummy, &one, &n, &dummy, &one, &q, &m1,
              &info);
      CHECK(lc::dlaqr4_lwork(n, ilo, ihi) == static_cast<int>(q),
            "dlaqr4_lwork(%d,%d,%d) = %d, ref %d", n, ilo, ihi, lc::dlaqr4_lwork(n, ilo, ihi),
            static_cast<int>(q));
      double mine = -1.0;
      int minfo = -1;
      lc::dlaqr4(false, false, n, ilo, ihi, &a, n, &dummy, &dummy, 1, n, &dummy, 1, &mine, -1,
                 minfo);
      CHECK(mine == q && minfo == 0, "dlaqr4 query call n=%d", n);
      q = -1.0;
      dlaqr0_(&wt, &wz, &n, &ilo, &ihi, &a, &n, &dummy, &dummy, &one, &n, &dummy, &one, &q, &m1,
              &info);
      CHECK(lc::dlaqr0_lwork(n, ilo, ihi) == static_cast<int>(q),
            "dlaqr0_lwork(%d,%d,%d) = %d, ref %d", n, ilo, ihi, lc::dlaqr0_lwork(n, ilo, ihi),
            static_cast<int>(q));
    }
  }
  for (int n = 1; n <= 700; ++n) {
    double q = -1.0, dummy = 0.0, a = 0.0;
    int info = -1;
    fref::dgeev('N', 'N', n, &a, n, &dummy, &dummy, &dummy, 1, &dummy, 1, &q, -1, info);
    CHECK(info == 0 && lc::dgeev_lwork(n) == static_cast<int>(q), "dgeev_lwork(%d) = %d, ref %d",
          n, lc::dgeev_lwork(n), static_cast<int>(q));
    const int wt = 0, wz = 0, one = 1, m1 = -1;
    int inf2 = -1;
    q = -1.0;
    dlaqr0_(&wt, &wz, &n, &one, &n, &a, &n, &dummy, &dummy, &one, &n, &dummy, &one, &q, &m1,
            &inf2);
    CHECK(lc::dlaqr0_lwork(n, 1, n) == static_cast<int>(q), "dlaqr0_lwork(%d) = %d, ref %d", n,
          lc::dlaqr0_lwork(n, 1, n), static_cast<int>(q));
  }
}

enum Kind { kRandom, kDgehd2, kCyclic, kZero, kTriangular, kSplits, kGraded, kTiny, kHuge, kOnes,
            kNan, kKinds };

Vec make(Kind kind, int n, std::uint64_t seed, int ld) {
  Rng rng(seed * 6151 + 7);
  if (kind == kDgehd2) {
    Vec a = tu::random_matrix(n, seed, ld), tau(n + 1), work(n + 1);
    int info = 0;
    fref::dgehd2(n, 1, n, a.data(), ld, tau.data(), work.data(), info);
    return a;
  }
  Vec a = tu::random_hessenberg(n, seed, ld);
  const auto at = [&](int i, int j) -> double& {
    return a[(i - 1) + static_cast<std::size_t>(j - 1) * ld];
  };
  const auto hess = [&](auto f) {
    for (int j = 1; j <= n; ++j)
      for (int i = 1; i <= (j + 1 < n ? j + 1 : n); ++i) f(i, j);
  };
  switch (kind) {
    case kCyclic:
      hess([&](int i, int j) { at(i, j) = 0.0; });
      for (int j = 1; j < n; ++j) at(j + 1, j) = 1.0;
      if (n >= 2) at(1, n) = 1.0;
      break;
    case kZero: hess([&](int i, int j) { at(i, j) = 0.0; }); break;
    case kTriangular:
      for (int j = 1; j < n; ++j) at(j + 1, j) = 0.0;
      break;
    case kSplits:
      for (int j = 1; j < n; ++j)
        if (rng.uniform_int(0, 9) == 0) at(j + 1, j) = 0.0;
        else if (rng.uniform_int(0, 9) == 0) at(j + 1, j) *= 1e-17;
      break;
    case kGraded: {
      Vec e(n);
      for (double& x : e) x = rng.uniform(-30.0, 30.0);
      hess([&](int i, int j) { at(i, j) *= std::pow(10.0, e[i - 1] - e[j - 1]); });
      break;
    }
    case kTiny: hess([&](int i, int j) { at(i, j) *= 1e-290; }); break;
    case kHuge: hess([&](int i, int j) { at(i, j) *= 1e130; }); break;
    case kOnes: hess([&](int i, int j) { at(i, j) = 1.0; }); break;
    case kNan: if (n >= 1) at(n, n) = std::nan(""); break;
    default: break;
  }
  return a;
}

// Compare one matrix h (ldh = lh) through DLAQR0 (laqr4 = false) or DLAQR4.
void run_matrix(bool laqr4, Kind kind, int n, int ilo, int ihi, int iloz, int ihiz, bool wantt,
                bool wantz, int lwork, std::uint64_t seed, Vec h, int lh) {
  Tally& g_t = laqr4 ? g_t4 : g_t0;
  // Z is not referenced without wantz: keep it small for the large orders.
  const int ldz = n + static_cast<int>(seed % 2);
  const int lz = ldz > 0 ? ldz : 1;
  // DLAQR0 assumes H(ILO,ILO-1) and H(IHI+1,IHI) are zero.
  if (ilo > 1) h[(ilo - 1) + static_cast<std::size_t>(ilo - 2) * lh] = 0.0;
  if (ihi < n) h[ihi + static_cast<std::size_t>(ihi - 1) * lh] = 0.0;
  Vec z = tu::random_matrix(n, seed + 5, lz);
  const int wl = lwork > 0 ? lwork : 1;
  Vec wr(n + 1, 3.25), wi(n + 1, -4.5), work(static_cast<std::size_t>(wl) + 4, 7.5);
  Vec h2 = h, z2 = z, wr2 = wr, wi2 = wi, work2 = work;
  const bool count_paths = !laqr4 && kind != kNan && n >= 229;
  Vec h3, z3, wr3, wi3, work3;
  if (count_paths) h3 = h, z3 = z, wr3 = wr, wi3 = wi, work3 = work;
  const int wt = wantt, wz = wantz;
  int info = -99, info2 = -98;
  (laqr4 ? lc::dlaqr4 : lc::dlaqr0)(wantt, wantz, n, ilo, ihi, h.data(), lh, wr.data(),
                                    wi.data(), iloz, ihiz, z.data(), lz, work.data(), lwork,
                                    info);
  ++g_t.cases;
  // DORMQR's blocked branch is ported for DLAQR3's call, so
  // kUnportedDormqrBlocked must not appear: it would fail the comparison below.
  if (info == lc::kUnportedDgehrdBlocked) { ++g_t.unp_dgehrd; return; }
  if (info < 0) ++g_t.unp_other;
  (laqr4 ? dlaqr4_ : dlaqr0_)(&wt, &wz, &n, &ilo, &ihi, h2.data(), &lh, wr2.data(), wi2.data(),
                              &iloz, &ihiz, z2.data(), &lz, work2.data(), &lwork, &info2);
  ++g_t.compared;
  if (info2 > 0) ++g_t.info_pos;
  if (n > 75) ++g_t.large;
  const auto same = [&](const Vec& a, const Vec& b) {
    return tu::bits_equal(a.data(), b.data(), a.size());
  };
  if (kind == kNan) {
    ++g_t.nan_cases;
    // Any NaN matches any NaN here; every other entry is compared bit for bit.
    const auto same_nan = [](const Vec& a, const Vec& b) {
      return tu::bits_equal_nan(a.data(), b.data(), a.size());
    };
    const bool all = same_nan(h, h2) && same_nan(z, z2) && same_nan(wr, wr2) && same_nan(wi, wi2) &&
                     same_nan(work, work2);
    g_t.nan_differ += !all;
    CHECK(info == info2, "NaN input n=%d seed=%llu: info %d/%d", n, (unsigned long long)seed, info,
          info2);
    return;
  }
  if (count_paths) {
    g_here = Paths{};
    int info3 = -97;
    lc::detail::dlaqr_multishift<Counting>(wantt, wantz, n, ilo, ihi, h3.data(), lh, wr3.data(),
                                           wi3.data(), iloz, ihiz, z3.data(), lz, work3.data(),
                                           lwork, info3);
    CHECK(info3 == info && same(h3, h) && same(wr3, wr) && same(wi3, wi) && same(work3, work),
          "counting run differs: n=%d seed=%llu", n, (unsigned long long)seed);
    ++g_paths.runs;
    g_paths.runs_windows += g_here.windows > 0;
    g_paths.runs_shifts += g_here.shifts > 0;
    g_paths.windows += g_here.windows;
    g_paths.shifts += g_here.shifts;
    if (g_here.max_jw > g_paths.max_jw) g_paths.max_jw = g_here.max_jw;
    if (g_here.max_ns > g_paths.max_ns) g_paths.max_ns = g_here.max_ns;
  }
  CHECK(info == info2 && same(h, h2) && same(z, z2) && same(wr, wr2) && same(wi, wi2) &&
            same(work, work2),
        "laqr%d kind=%d n=%d ilo=%d ihi=%d iloz=%d ihiz=%d wantt=%d wantz=%d lwork=%d seed=%llu: "
        "info %d/%d H@%ld Z@%ld wr@%ld wi@%ld work@%ld",
        laqr4 ? 4 : 0, (int)kind, n, ilo, ihi, iloz, ihiz, wt, wz, lwork, (unsigned long long)seed, info, info2,
        tu::first_diff(h.data(), h2.data(), h.size()), tu::first_diff(z.data(), z2.data(), z.size()),
        tu::first_diff(wr.data(), wr2.data(), wr.size()),
        tu::first_diff(wi.data(), wi2.data(), wi.size()),
        tu::first_diff(work.data(), work2.data(), work.size()));
}

void run_case(bool laqr4, Kind kind, int n, int ilo, int ihi, int iloz, int ihiz, bool wantt,
              bool wantz, int lwork, std::uint64_t seed) {
  const int ldh = n + static_cast<int>(seed % 3);
  const int lh = ldh > 0 ? ldh : 1;
  Vec h = make(kind, n, seed, lh);
  run_matrix(laqr4, kind, n, ilo, ihi, iloz, ihiz, wantt, wantz, lwork, seed, std::move(h), lh);
}

// Orders from 229, where the deflation window can pass 75 ((n-1)/3 >= 76), up
// to 900. LWORK limits the window (LWORK/2) and the shifts (2*LWORK/3).
void test_large_orders() {
  // The cyclic shift and the zero-diagonal-like families stagnate, so the
  // window doubles; from n = 501 on IPARMQ's window is above 75 at once.
  const struct {
    int n;
    Kind kind;
  } cases[] = {{229, kCyclic},  {229, kRandom}, {232, kDgehd2},  {240, kOnes},
               {250, kCyclic},  {260, kGraded}, {300, kSplits},  {300, kCyclic},
               {320, kHuge},    {320, kTiny},   {350, kRandom},  {400, kCyclic},
               {400, kDgehd2},  {420, kOnes},   {459, kRandom},  {480, kCyclic},
               {501, kRandom},  {520, kDgehd2}, {600, kRandom},  {600, kCyclic},
               {600, kSplits},  {640, kDgehd2}, {900, kRandom}};
  int k = 0;
  for (const auto& c : cases) {
    const int n = c.n;
    const std::uint64_t seed = 70000u + static_cast<unsigned>(++k);
    const int opt = lc::dlaqr0_lwork(n, 1, n);
    // Window limited to exactly 75, 76 and 100; what DGEEV hands down; the
    // optimum; and enough for the window to grow to (n-1)/3 and for DORMQR
    // and DGEHRD to block.
    const int lworks[] = {150, 152, 200, lc::dgeev_lwork(n) - n, opt, 40 * n};
    int m = 0;
    for (int lwork : lworks) {
      ++m;
      if (n >= 600 && (m == 1 || m == 3)) continue;
      const bool wantt = (m + k) % 2 == 0, wantz = (m + k) % 3 == 0;
      int ilo = 1, ihi = n;
      if ((m + k) % 5 == 0) ilo = 4, ihi = n - 3;
      run_case(false, c.kind, n, ilo, ihi, 1, n, wantt, wantz, lwork, seed);
      if (m % 2 == 0 || n <= 300)
        run_case(true, c.kind, n, ilo, ihi, 1, n, wantt, wantz, lwork, seed);
    }
  }
}

// Order 3000: the first at which IPARMQ's shift count (64 for IHI-ILO+1 =
// 590..2999) allows NS > 75, and with windows up to 193. The matrix is upper
// triangular apart from a few unreduced diagonal blocks: only the active block
// is swept (wantt = wantz = false), while the shift and window counts still
// come from IHI-ILO+1 = n.
//
// These runs do NOT reach DLAQR0's call of DLAQR4 for shifts. It needs
// deflation to leave at most NS/2 shifts; with the window limited by LWORK/2
// and NS by 2*LWORK/3 that takes some 20 sweeps in a row without a deflation
// (the window then shrinks), which no matrix tried here produces.
// test_shift_call() makes that call directly instead.
void test_large_shift_blocks() {
  const int n = 3000;
  struct Block {
    int first, order;
  };
  int k = 0;
  for (int lwork : {114, 150, 160, 400}) {
    for (int shape = 0; shape < 2; ++shape) {
      const std::uint64_t seed = 90000u + static_cast<unsigned>(++k);
      Vec h = tu::random_hessenberg(n, seed, n);
      const auto sub = [&](int j) -> double& {  // H(j+1,j)
        return h[j + static_cast<std::size_t>(j - 1) * n];
      };
      const std::vector<Block> blocks =
          shape == 0 ? std::vector<Block>{{100, 260}, {2000, 180}, {2800, 201}}
                     : std::vector<Block>{{1, 130}, {1500, 400}};
      std::vector<char> keep(n, 0);
      for (const Block& b : blocks)
        for (int j = b.first; j < b.first + b.order - 1; ++j) keep[j] = 1;
      for (int j = 1; j < n; ++j)
        if (!keep[j]) sub(j) = 0.0;
      run_matrix(false, kRandom, n, 1, n, 1, 1, false, false, lwork, seed, std::move(h), n);
    }
  }
}

// The statement of DLAQR0 that computes shifts, called directly with the
// arguments DLAQR0 passes: a block of order NS > 75 at H(KT,1) with leftovers
// below its subdiagonal, DLAQR0's WORK and LWORK. Compared with the reference
// DLAQR4 call of dlaqr0.f.
long g_shift_calls = 0;

void test_shift_call() {
  Rng rng(761);
  for (int ns : {76, 78, 100, 128, 256}) {
    for (int kind = 0; kind < 6; ++kind) {
      for (int lwork : {114, 2 * ns, 20 * ns}) {
        const int lda = 2 * ns + 7;
        Vec a(static_cast<std::size_t>(lda) * ns + 8);
        for (double& x : a) x = rng.normal();
        const Vec h = make(kind == 5 ? kCyclic : kind == 4 ? kSplits : kind == 3 ? kGraded
                           : kind == 2 ? kHuge : kind == 1 ? kTiny : kRandom,
                           ns, 11u * ns + kind, ns);
        for (int j = 1; j <= ns; ++j)
          for (int i = 1; i <= (j + 1 < ns ? j + 1 : ns); ++i)
            a[(i - 1) + static_cast<std::size_t>(j - 1) * lda] =
                h[(i - 1) + static_cast<std::size_t>(j - 1) * ns];
        Vec wr(ns + 1, 3.25), wi(ns + 1, -4.5), work(lwork + 4, 7.5);
        Vec a2 = a, wr2 = wr, wi2 = wi, work2 = work;
        int inf = -99, inf2 = -98;
        lc::detail::Dlaqr0Variant::shift_qr(ns, 75, a.data(), lda, wr.data(), wi.data(),
                                            work.data(), lwork, inf);
        const int no = 0, one = 1;
        double zdum = 0.0;
        dlaqr4_(&no, &no, &ns, &one, &ns, a2.data(), &lda, wr2.data(), wi2.data(), &one, &one,
                &zdum, &one, work2.data(), &lwork, &inf2);
        ++g_shift_calls;
        CHECK(inf == inf2 && tu::bits_equal(a.data(), a2.data(), a.size()) &&
                  tu::bits_equal(wr.data(), wr2.data(), wr.size()) &&
                  tu::bits_equal(wi.data(), wi2.data(), wi.size()) &&
                  tu::bits_equal(work.data(), work2.data(), work.size()),
              "shift call ns=%d kind=%d lwork=%d: info %d/%d", ns, kind, lwork, inf, inf2);
      }
    }
  }
}

// The exceptional shifts on a 2-by-2 active block (KS == KTOP, dlaqr0.f:569-574).
// A window of the block's size deflates it, so this takes LWORK = 3, below the
// documented minimum max(1,N): the window is then 1-by-1 and the shift count 2.
// A trailing block with complex eigenvalues never splits, so the run goes to the
// iteration limit and takes the exceptional shifts every KEXSH sweeps.
void test_exceptional_two_block() {
  int k = 0;
  for (int n : {76, 100, 129, 181}) {
    for (int mode = 0; mode < 4; ++mode) {
      for (int above : {0, 3}) {  // rows below IHI
        const std::uint64_t seed = 95000u + static_cast<unsigned>(++k);
        const int ihi = n - above;
        Vec h = tu::random_hessenberg(n, seed, n);
        const auto at = [&](int i, int j) -> double& {
          return h[(i - 1) + static_cast<std::size_t>(j - 1) * n];
        };
        at(ihi - 1, ihi - 2) = 0.0;
        at(ihi - 1, ihi - 1) = 1.0 + 0.125 * mode;
        at(ihi, ihi) = 0.5;
        at(ihi - 1, ihi) = -2.0;
        at(ihi, ihi - 1) = 3.0;
        for (int laqr4 = 0; laqr4 < 2; ++laqr4)
          run_matrix(laqr4 != 0, kRandom, n, 1, ihi, 1, n, (mode & 1) != 0, (mode & 2) != 0, 3,
                     seed, h, n);
      }
    }
  }
}

// The driver with the selector.
void test_driver() {
  for (int n : {76, 129, 130, 138, 139, 160, 229, 300, 400, 458, 459}) {
    const Vec a = tu::random_matrix(n, 42 + n, n);
    Vec w = a, wr(n, 3.5), wi(n, -2.5), work(lc::dgeev_eigvals_workspace(n, lc::HqrAlgorithm::kDlaqr0));
    const int info = lc::dgeev_eigvals(n, w.data(), n, wr.data(), wi.data(), work.data(),
                                       lc::HqrAlgorithm::kDlaqr0);
    if (n > lc::kMaxMultishiftN) {
      bool untouched = tu::bits_equal(w.data(), a.data(), a.size());
      for (int i = 0; i < n; ++i) untouched = untouched && wr[i] == 3.5 && wi[i] == -2.5;
      CHECK(info == lc::kUnsupportedOrder && untouched, "driver n=%d: info %d", n, info);
    } else {
      Vec r = a, rwr(n), rwi(n), rwork(lc::dgeev_lwork(n));
      double dummy = 0.0;
      int rinfo = -1;
      fref::dgeev('N', 'N', n, r.data(), n, rwr.data(), rwi.data(), &dummy, 1, &dummy, 1,
                  rwork.data(), lc::dgeev_lwork(n), rinfo);
      CHECK(info == rinfo && tu::bits_equal(wr.data(), rwr.data(), n) &&
                tu::bits_equal(wi.data(), rwi.data(), n),
            "driver n=%d: differs from DGEEV (info %d/%d)", n, info, rinfo);
    }
    // The selector with kDlahqr is the default driver.
    Vec w1 = a, w2 = a, wr1(n), wi1(n), wr2(n), wi2(n),
        s1(lc::dgeev_eigvals_workspace(n)),
        s2(lc::dgeev_eigvals_workspace(n, lc::HqrAlgorithm::kDlahqr));
    const int i1 = lc::dgeev_eigvals(n, w1.data(), n, wr1.data(), wi1.data(), s1.data());
    const int i2 = lc::dgeev_eigvals(n, w2.data(), n, wr2.data(), wi2.data(), s2.data(),
                                     lc::HqrAlgorithm::kDlahqr);
    CHECK(s1.size() == s2.size() && i1 == i2 && tu::bits_equal(wr1.data(), wr2.data(), n) &&
              tu::bits_equal(wi1.data(), wi2.data(), n),
          "selector kDlahqr n=%d", n);
  }
}

}  // namespace

int main() {
  test_queries();

  const int sizes[] = {0,  1,  2,  5,  11, 12, 15, 16, 17, 20,  31,  32,  48,  49,
                       60, 75, 76, 77, 89, 90, 96, 100, 128, 129, 150, 181, 200, 228};
  Rng rng(20261130);
  for (int n : sizes) {
    for (int kind = 0; kind < kKinds; ++kind) {
      // A NaN matrix runs to the iteration limit (30*n sweeps), so only a few are run.
      if (kind == kNan && (n == 0 || n > 48)) continue;
      const int reps = kind == kNan ? 1 : n <= 100 ? 4 : 2;
      for (int rep = 0; rep < reps; ++rep) {
        int ilo = 1, ihi = n;
        if (rep % 2 == 1 && n >= 6 && kind != kNan) {
          ilo = rng.uniform_int(1, n / 3);
          ihi = rng.uniform_int(n - n / 3, n);
        }
        int iloz = 1, ihiz = n;
        if (rep >= 2 && n >= 2) {
          iloz = rng.uniform_int(1, ilo);
          ihiz = rng.uniform_int(ihi, n);
        }
        const std::uint64_t seed = 1000u * static_cast<unsigned>(n) + 10u * kind + rep;
        const int opt = lc::dlaqr0_lwork(n, ilo, ihi);
        for (int mode = 0; mode < 4; ++mode) {
          const bool wantt = (mode & 1) != 0, wantz = (mode & 2) != 0;
          // LWORK: what DGEEV hands down, the optimum, a small and a large value.
          const int lworks[] = {lc::dgeev_lwork(n) - n, opt, n > 0 ? n : 1, 3 * opt + n};
          for (int lw : lworks) {
            const int lwork = lw > (n > 0 ? n : 1) ? lw : (n > 0 ? n : 1);
            run_case(false, static_cast<Kind>(kind), n, ilo, ihi, iloz, ihiz, wantt, wantz,
                     lwork, seed);
            // (NaN runs are slow: for DLAQR4 only the small orders.)
            if (kind != kNan || n <= 20)
              run_case(true, static_cast<Kind>(kind), n, ilo, ihi, iloz, ihiz, wantt, wantz,
                       lwork, seed);
          }
        }
      }
    }
  }

  test_large_orders();
  test_large_shift_blocks();
  test_shift_call();
  test_exceptional_two_block();
  std::printf("DLAQR0's shift statement called directly with NS > 75: %ld calls\n",
              g_shift_calls);
  for (int laqr4 = 0; laqr4 < 2; ++laqr4) {
    const Tally& t = laqr4 ? g_t4 : g_t0;
    const char* name = laqr4 ? "dlaqr4" : "dlaqr0";
    std::printf("%s: %ld cases, %ld compared bit for bit (%ld with n > 75, %ld with reference "
                "info > 0); stopped at blocked DGEHRD (not compared) %ld; other unported codes %ld\n",
                name, t.cases, t.compared, t.large, t.info_pos, t.unp_dgehrd, t.unp_other);
    std::printf("%s NaN input: %ld cases, %ld with arrays that differ from the reference\n", name,
                t.nan_cases, t.nan_differ);
    CHECK(t.unp_other == 0, "%s: unexpected unported codes", name);
  }
  std::printf("DLAQR0 -> DLAQR4: %ld runs with n >= 229 counted. DLAQR3 -> DLAQR4 (window > 75): "
              "%ld calls in %ld runs, largest window %ld. DLAQR0 -> DLAQR4 (shift block > 75): "
              "%ld calls in %ld runs, largest block %ld\n",
              g_paths.runs, g_paths.windows, g_paths.runs_windows, g_paths.max_jw, g_paths.shifts,
              g_paths.runs_shifts, g_paths.max_ns);
  CHECK(g_paths.windows > 100, "the path DLAQR3 -> DLAQR4 was not reached");
  test_driver();
  CHECK(g_t0.large > 500 && g_t4.large > 500, "large cases compared: %ld, %ld", g_t0.large,
        g_t4.large);
  return tu::finish("test_dlaqr0");
}
