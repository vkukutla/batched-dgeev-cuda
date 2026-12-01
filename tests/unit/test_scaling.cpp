// Unit test: the scaling helpers and the driver's stub-independent paths.
//
// Refs:    [LAP12]
//
// Bit-for-bit against the reference LAPACK:
//   dlange_max      vs DLANGE('M')
//   dlascl_g        vs DLASCL('G'), including the cfrom/cto that make the
//                   reference loop (1e+-300), return early (cfrom == cto),
//                   hit Inf and 0, and the invalid-argument returns
//   dhseqr_eigvals  vs DHSEQR('E','N') for ilo == ihi and for every invalid
//                   argument (the ilo < ihi path calls DLAHQR and is covered
//                   end to end by tests/e2e)
//   dgeev_eigvals   argument codes -3, -4, -5 and n = 0 (the numerical path
//                   needs DGEBAL, DGEHD2 and DLAHQR and is covered end to end)
// This file deliberately calls none of those three routines.
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "fortran_ref.hpp"
#include "lapack_cpp/dgeev_eigvals.hpp"
#include "test_util.hpp"

namespace lc = lapack_cpp;
using tu::bits_equal;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

constexpr int kDims[] = {0, 1, 7, 80};

enum Kind { kNormal, kWideScale, kSpecial, kZeros, kNegZeros, kNumKinds };
const char* kind_name(int k) {
  static const char* names[] = {"normal", "wide-scale", "special", "zeros", "neg-zeros"};
  return names[k];
}

// Fill the leading m x n block of an lda x max(n,1) column-major buffer with
// `kind` entries and every padding row (m..lda-1) with `pad`.
std::vector<double> make_matrix(int kind, int m, int n, int lda, double pad, tu::Rng& rng) {
  static const double pool[] = {0.0,      -0.0,    1.0,      -1.0,   kInf,   -kInf,  kNaN,
                                DBL_MAX,  -DBL_MAX, DBL_MIN,  4.9e-324, -4.9e-324, 1e-300, 1e300,
                                0.5,      3.0};
  const int npool = static_cast<int>(sizeof pool / sizeof pool[0]);
  std::vector<double> a(static_cast<std::size_t>(lda) * (n > 0 ? n : 1), pad);
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < m; ++i) {
      double v = 0.0;
      switch (kind) {
        case kNormal: v = rng.normal(); break;
        case kWideScale: v = rng.normal() * std::pow(10.0, rng.uniform(-300.0, 300.0)); break;
        case kSpecial: v = pool[rng.uniform_int(0, npool - 1)]; break;
        case kZeros: v = 0.0; break;
        case kNegZeros: v = -0.0; break;
      }
      a[i + static_cast<std::size_t>(j) * lda] = v;
    }
  }
  return a;
}

// ---- dlange_max -----------------------------------------------------------
void compare_dlange(const std::vector<double>& a, int m, int n, int lda, const char* what) {
  double work = 0.0;
  const double ref = fref::dlange('M', m, n, a.data(), lda, &work);
  const double got = lc::dlange_max(m, n, a.data(), lda);
  CHECK(bits_equal(got, ref), "dlange %s m=%d n=%d lda=%d: %.17g vs %.17g", what, m, n, lda, got, ref);
}

void test_dlange() {
  for (int m : kDims) {
    for (int n : kDims) {
      for (int lda : {lc::imax(1, m), m + 3}) {
        for (int kind = 0; kind < kNumKinds; ++kind) {
          for (int seed = 0; seed < 4; ++seed) {
            tu::Rng rng(11000 + 31 * seed + kind);
            // Padding rows are NaN: DLANGE must never read them.
            const auto a = make_matrix(kind, m, n, lda, kNaN, rng);
            compare_dlange(a, m, n, lda, kind_name(kind));
          }
        }
      }
    }
  }

  // One poisoned or extreme entry at every position of a 7 x 7 matrix, so the
  // NaN-sticks rule and the first-maximum rule are tested at each place.
  const int m = 7, n = 7, lda = 9;
  for (double special : {kNaN, kInf, -kInf, 1e300, -1e300, DBL_MAX}) {
    for (int p = 0; p < m * n; ++p) {
      tu::Rng rng(12000 + p);
      auto a = make_matrix(kNormal, m, n, lda, kNaN, rng);
      a[(p % m) + static_cast<std::size_t>(p / m) * lda] = special;
      compare_dlange(a, m, n, lda, "one special entry");
      // A second NaN or Inf after the first: the later one must not unstick it.
      auto b = a;
      const int q = (p * 5 + 3) % (m * n);
      b[(q % m) + static_cast<std::size_t>(q / m) * lda] = (p % 2) ? kNaN : -kInf;
      compare_dlange(b, m, n, lda, "two special entries");
    }
  }
}

// ---- dlascl_g -------------------------------------------------------------
// Values of cfrom/cto: a fixed list, then ones that steer DLASCL through
// each branch of its loop (equal values give MUL == 1; tiny/huge ratios take
// one to three passes; subnormals; negatives; NaN).
std::vector<double> scale_values() {
  return {1e-300, 1e-150, 1.0,  1e150,  1e300, 0.0,    kInf,   -1.0,      -1e300,
          -kInf,  kNaN,   -0.0, 1e-320, DBL_MAX, DBL_MIN, 0.5,   3.0,       1e-10,
          1e10,   1e-200, 1e200, 0x1p-459, 0x1p459, 1.7e308, 1e139, 1e-139};
}

struct SclResult {
  std::vector<double> a;
  int info;
};

void compare_dlascl(double cfrom, double cto, int m, int n, int lda,
                    const std::vector<double>& a0, const char* what) {
  auto ac = a0, af = a0;
  fref::reset_xerbla();
  int info = 0;
  fref::dlascl('G', 0, 0, cfrom, cto, m, n, af.data(), lda, info);
  lc::dlascl_g(cfrom, cto, m, n, ac.data(), lda);
  const long d = tu::first_diff(ac.data(), af.data(), ac.size());
  CHECK(d < 0, "dlascl %s cfrom=%g cto=%g m=%d n=%d lda=%d info_ref=%d first diff at %ld "
               "(%.17g vs %.17g)",
        what, cfrom, cto, m, n, lda, info, d, d < 0 ? 0.0 : ac[d], d < 0 ? 0.0 : af[d]);
  // The harness itself: XERBLA fires exactly when the reference reports an error.
  CHECK((info != 0) == (fref::g_xerbla.count == 1), "xerbla count %d with info %d",
        fref::g_xerbla.count, info);
}

void test_dlascl() {
  const auto vals = scale_values();
  for (double cfrom : vals) {
    for (double cto : vals) {
      for (int m : kDims) {
        for (int n : kDims) {
          // Keep the 80 x 80 case to a few matrix kinds to bound the run time.
          const bool big = (m == 80 && n == 80);
          for (int lda : {lc::imax(1, m), m + 3}) {
            for (int kind = 0; kind < kNumKinds; ++kind) {
              if (big && kind != kNormal && kind != kSpecial) continue;
              tu::Rng rng(13000 + kind);
              // Padding rows hold finite numbers: a stray multiply would change them.
              const auto a = make_matrix(kind, m, n, lda, 1.25, rng);
              compare_dlascl(cfrom, cto, m, n, lda, a, kind_name(kind));
            }
          }
        }
      }
    }
  }

  // The pairs DGEEV actually generates (anrm -> cscale and back), over a spread
  // of anrm on both sides of the [smlnum, bignum] window.
  const double smlnum = 0x1p-459, bignum = 0x1p459;
  for (double anrm : {1e-308, 1e-300, 3.7e-200, 1e-150, 1e-140, 6.7e-139, 1.5e138, 1e139, 1e200,
                      3.3e300, 1.7e308}) {
    const double cscale = anrm < 1.0 ? smlnum : bignum;
    for (int n : {1, 7, 80}) {
      tu::Rng rng(14000 + n);
      const auto a = make_matrix(kNormal, n, n, n, 0.0, rng);
      compare_dlascl(anrm, cscale, n, n, n, a, "driver scale");
      compare_dlascl(cscale, anrm, n, 1, n, a, "driver unscale column");
    }
  }

  // Invalid arguments: reference reports an error through XERBLA and leaves A
  // alone; so must we. m < 0, n < 0, lda < max(1, m), cfrom == 0 / NaN, cto NaN.
  struct Bad {
    double cfrom, cto;
    int m, n, lda;
  };
  const Bad bad[] = {{1.0, 2.0, -1, 4, 4}, {1.0, 2.0, 4, -1, 4}, {1.0, 2.0, 7, 7, 6},
                     {1.0, 2.0, 0, 3, 0},  {0.0, 2.0, 4, 4, 4},  {kNaN, 2.0, 4, 4, 4},
                     {1.0, kNaN, 4, 4, 4}, {-0.0, 1.0, 4, 4, 4}};
  for (const Bad& b : bad) {
    tu::Rng rng(15000);
    const auto a = make_matrix(kNormal, 8, 8, 8, 1.25, rng);
    compare_dlascl(b.cfrom, b.cto, b.m, b.n, b.lda, a, "invalid argument");
  }
}

// ---- dhseqr_eigvals -------------------------------------------------------
void compare_dhseqr(int n, int ilo, int ihi, int ldh, const std::vector<double>& h0,
                    const char* what) {
  const std::size_t nw = static_cast<std::size_t>(n > 0 ? n : 0) + 2;
  const double sentinel = 777.0;
  std::vector<double> wr_c(nw, sentinel), wi_c(nw, sentinel), wr_f(nw, sentinel), wi_f(nw, sentinel);
  auto hc = h0, hf = h0;
  std::vector<double> work(static_cast<std::size_t>(n > 0 ? n : 0) + 8, 0.0);
  double z = 0.0;
  int info_c = -123, info_f = -456;
  fref::reset_xerbla();
  fref::dhseqr('E', 'N', n, ilo, ihi, hf.data(), ldh, wr_f.data(), wi_f.data(), &z, 1,
               work.data(), static_cast<int>(work.size()), info_f);
  lc::dhseqr_eigvals(n, ilo, ihi, hc.data(), ldh, wr_c.data(), wi_c.data(), info_c);
  CHECK(info_c == info_f, "dhseqr %s n=%d ilo=%d ihi=%d ldh=%d: info %d vs %d", what, n, ilo, ihi,
        ldh, info_c, info_f);
  CHECK(tu::first_diff(wr_c.data(), wr_f.data(), nw) < 0, "dhseqr %s n=%d ilo=%d ihi=%d: wr", what,
        n, ilo, ihi);
  CHECK(tu::first_diff(wi_c.data(), wi_f.data(), nw) < 0, "dhseqr %s n=%d ilo=%d ihi=%d: wi", what,
        n, ilo, ihi);
  CHECK(tu::first_diff(hc.data(), hf.data(), hc.size()) < 0, "dhseqr %s n=%d ilo=%d ihi=%d: H", what,
        n, ilo, ihi);
}

void test_dhseqr() {
  // ilo == ihi: all eigenvalues are diagonal entries, no QR sweep runs.
  for (int n : {1, 2, 3, 7, 80}) {
    for (int ldh : {n, n + 3}) {
      std::vector<int> ks = {1, n, (n + 1) / 2};
      if (n == 7) ks = {1, 2, 3, 4, 5, 6, 7};
      for (int k : ks) {
        tu::Rng rng(16000 + n + k);
        const auto h = make_matrix(kNormal, n, n, ldh, 9.5, rng);
        compare_dhseqr(n, k, k, ldh, h, "ilo==ihi");
      }
    }
  }
  // n = 0: nothing to do, nothing written.
  compare_dhseqr(0, 1, 0, 1, std::vector<double>(4, 2.0), "n=0");

  // Invalid arguments: the code is the reference INFO, and nothing is written.
  tu::Rng rng(17000);
  const auto h5 = make_matrix(kNormal, 5, 5, 5, 0.0, rng);
  compare_dhseqr(-1, 1, 1, 1, h5, "n<0");                // -3
  compare_dhseqr(5, 0, 5, 5, h5, "ilo=0");               // -4
  compare_dhseqr(5, 6, 5, 5, h5, "ilo>n");               // -4
  compare_dhseqr(0, 2, 0, 1, h5, "n=0, ilo=2");          // -4
  compare_dhseqr(5, 3, 2, 5, h5, "ihi<ilo");             // -5
  compare_dhseqr(5, 1, 0, 5, h5, "ihi=0");               // -5
  compare_dhseqr(5, 1, 6, 5, h5, "ihi>n");               // -5
  compare_dhseqr(5, 1, 5, 4, h5, "ldh<n");               // -7
  compare_dhseqr(5, 5, 5, 4, h5, "ilo==ihi but ldh<n");  // -7: checked before the quick return
  compare_dhseqr(0, 1, 0, 0, h5, "n=0, ldh=0");          // -7: LDH < max(1, N) even for N = 0
}

// ---- DGEEV's range-check constants -----------------------------------------
// dgeev_eigvals writes SMLNUM = 2^-459 and BIGNUM = 2^459 as constants instead
// of evaluating dgeev.f:343-344 (SQRT(DLAMCH('S'))/DLAMCH('P'), then 1/SMLNUM)
// at run time. Pins down that the two spellings are the same doubles, so the
// constants in dgeev_eigvals.hpp cannot drift from the Fortran expression; the
// e2e test (scaling boundaries) pins the driver's use of them.
void test_range_constants() {
  const double smlnum = std::sqrt(fref::dlamch('S')) / fref::dlamch('P');
  const double bignum = 1.0 / smlnum;
  CHECK(bits_equal(smlnum, 0x1p-459), "SMLNUM from DLAMCH is %a", smlnum);
  CHECK(bits_equal(bignum, 0x1p459), "BIGNUM from DLAMCH is %a", bignum);
  // The same expression from the port's own machine constants, as a device
  // would have to compute it (an exact sqrt of 2^-1022).
  CHECK(bits_equal(std::sqrt(lc::mach::sfmin) / lc::mach::prec, 0x1p-459), "mach:: SMLNUM");
  CHECK(bits_equal(1.0 / (std::sqrt(lc::mach::sfmin) / lc::mach::prec), 0x1p459), "mach:: BIGNUM");
}

// ---- dgeev_eigvals: the paths that need no other stage ---------------------
void test_driver_args() {
  static_assert(lc::dgeev_eigvals_workspace(0) == 3, "workspace(0)");
  static_assert(lc::dgeev_eigvals_workspace(1) == 3, "workspace(1)");
  static_assert(lc::dgeev_eigvals_workspace(80) == 240, "workspace(80)");

  const double sentinel = 555.0;
  // Argument codes, compared with the reference DGEEV('N','N').
  struct Arg {
    int n, lda, expected;
  };
  const Arg args[] = {{-1, 1, -3}, {-1, 0, -3}, {-5, 5, -3}, {5, 4, -5},
                      {5, 0, -5},  {0, 0, -5},  {1, 0, -5},  {0, 1, 0},
                      {0, 7, 0}};
  for (const Arg& t : args) {
    std::vector<double> a(64, 1.5), wr(64, sentinel), wi(64, sentinel), work(256, sentinel);
    auto a0 = a;
    int info_ref = -999;
    {
      std::vector<double> ar(64, 1.5), wrr(64, sentinel), wir(64, sentinel), wk(256, 0.0);
      double dummy = 0.0;
      fref::reset_xerbla();
      fref::dgeev('N', 'N', t.n, ar.data(), t.lda, wrr.data(), wir.data(), &dummy, 1, &dummy, 1,
                  wk.data(), 256, info_ref);
    }
    const int info = lc::dgeev_eigvals(t.n, a.data(), t.lda, wr.data(), wi.data(), work.data());
    CHECK(info == t.expected, "dgeev_eigvals n=%d lda=%d: info %d, expected %d", t.n, t.lda, info,
          t.expected);
    CHECK(info == info_ref, "dgeev_eigvals n=%d lda=%d: info %d vs reference %d", t.n, t.lda, info,
          info_ref);
    // Nothing may be written on an error return or for n == 0.
    CHECK(tu::first_diff(a.data(), a0.data(), a.size()) < 0, "A touched, n=%d lda=%d", t.n, t.lda);
    bool untouched = true;
    for (double v : wr) untouched = untouched && v == sentinel;
    for (double v : wi) untouched = untouched && v == sentinel;
    for (double v : work) untouched = untouched && v == sentinel;
    CHECK(untouched, "wr/wi/work written, n=%d lda=%d", t.n, t.lda);
  }

  // Deviation 4: NaN or +-Inf anywhere in A gives -4 and nothing is written.
  for (int n : {1, 5, 8}) {
    for (double bad : {kNaN, kInf, -kInf}) {
      for (int p = 0; p < n * n; ++p) {
        tu::Rng rng(18000 + n * 100 + p);
        const int lda = n + 2;
        auto a = make_matrix(kNormal, n, n, lda, 0.0, rng);
        a[(p % n) + static_cast<std::size_t>(p / n) * lda] = bad;
        const auto a0 = a;
        std::vector<double> wr(n + 1, sentinel), wi(n + 1, sentinel),
            work(lc::dgeev_eigvals_workspace(n), sentinel);
        const int info = lc::dgeev_eigvals(n, a.data(), lda, wr.data(), wi.data(), work.data());
        CHECK(info == -4, "non-finite n=%d p=%d: info %d", n, p, info);
        CHECK(tu::first_diff(a.data(), a0.data(), a.size()) < 0, "non-finite: A touched");
        bool untouched = true;
        for (double v : wr) untouched = untouched && v == sentinel;
        for (double v : wi) untouched = untouched && v == sentinel;
        for (double v : work) untouched = untouched && v == sentinel;
        CHECK(untouched, "non-finite: wr/wi/work written, n=%d p=%d", n, p);
      }
    }
  }
}

}  // namespace

int main() {
  test_dlange();
  test_dlascl();
  test_dhseqr();
  test_range_constants();
  test_driver_args();
  return tu::finish("test_scaling");
}
