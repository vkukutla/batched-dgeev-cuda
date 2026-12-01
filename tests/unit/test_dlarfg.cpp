// Unit test: lapack_cpp::dlarfg vs reference DLARFG, bit for bit.
//
// Refs:    [LAP12]
//
// Covers kSizes, strides 1/2/3, 10 seeds, the rescaling loop (beta below
// SAFMIN = 2^-969), the H = I case (x == 0), signed zeros, and huge scales.
//
// Additional targeted cases:
//  - test_nonfinite: NaN alpha, NaN in x, and +-Inf alpha or x (alone, in
//    combination, and next to x == 0), n = 2..17, strides 1 and 2, with NaN
//    poisoning the stride gaps. These compare with NaN == NaN allowed (the
//    payload and sign of a NaN are not part of the contract), unlike the
//    strict bit comparison of compare(). They pin the NaN-propagating
//    xnorm == 0 test (a NaN xnorm must not take the H = I branch) and the
//    NaN/Inf paths through dnrm2, dlapy2 and dscal as dlarfg composes them.
//    The finite entries of x are scaled by 1, 1e-200 and 1e200 so that the
//    NaN or Inf meets each of dnrm2's three accumulators (amed, asml, abig).
//  - Not testable, for the record: porting note 2 (SAFMIN = DLAMCH('S')/DLAMCH('E'),
//    not 'P'). Swapping mach::eps for mach::prec rescales by 2^969 vs 2^970
//    and both are exact powers of two, so no output changes; no test can pin
//    it, and none is attempted here.
#include <cmath>
#include <limits>
#include <vector>

#include "fortran_ref.hpp"
#include "lapack_cpp/dlarfg.hpp"
#include "test_util.hpp"

namespace lc = lapack_cpp;

namespace {

// One call on both implementations; compares alpha, tau and the whole x buffer.
void compare(int n, double alpha, const std::vector<double>& x0, int incx, const char* what) {
  double alpha_c = alpha, alpha_f = alpha, tau_c = -77.0, tau_f = -77.0;
  auto xc = x0, xf = x0;
  lc::dlarfg(n, alpha_c, xc.data(), incx, tau_c);
  fref::dlarfg(n, alpha_f, xf.data(), incx, tau_f);
  CHECK(tu::bits_equal(alpha_c, alpha_f), "%s: alpha n=%d incx=%d alpha_in=%g: %.17g vs %.17g",
        what, n, incx, alpha, alpha_c, alpha_f);
  CHECK(tu::bits_equal(tau_c, tau_f), "%s: tau n=%d incx=%d alpha_in=%g: %.17g vs %.17g", what, n,
        incx, alpha, tau_c, tau_f);
  CHECK(tu::bits_equal(xc.data(), xf.data(), xc.size()), "%s: x n=%d incx=%d alpha_in=%g", what, n,
        incx, alpha);
}

// compare() with NaN == NaN allowed: alpha, tau and every element of x match
// bit for bit, except that any NaN matches any NaN.
void compare_nan(int n, double alpha, const std::vector<double>& x0, int incx, const char* what) {
  double alpha_c = alpha, alpha_f = alpha, tau_c = -77.0, tau_f = -77.0;
  auto xc = x0, xf = x0;
  lc::dlarfg(n, alpha_c, xc.data(), incx, tau_c);
  fref::dlarfg(n, alpha_f, xf.data(), incx, tau_f);
  CHECK(tu::bits_equal_nan(&alpha_c, &alpha_f, 1), "%s: alpha n=%d incx=%d alpha_in=%g: %g vs %g",
        what, n, incx, alpha, alpha_c, alpha_f);
  CHECK(tu::bits_equal_nan(&tau_c, &tau_f, 1), "%s: tau n=%d incx=%d alpha_in=%g: %g vs %g", what,
        n, incx, alpha, tau_c, tau_f);
  CHECK(tu::bits_equal_nan(xc.data(), xf.data(), xc.size()), "%s: x n=%d incx=%d alpha_in=%g",
        what, n, incx, alpha);
}

std::vector<double> make_x(tu::Rng& rng, int n, int incx, double scale, double zero_prob) {
  const int len = n > 1 ? n - 1 : 0;
  std::vector<double> x(len > 0 ? 1 + static_cast<std::size_t>(len - 1) * incx : 1);
  for (double& v : x) {
    v = rng.normal() * scale;
    if (zero_prob > 0.0 && rng.uniform(0.0, 1.0) < zero_prob) v = rng.uniform_int(0, 1) ? 0.0 : -0.0;
  }
  return x;
}

// NaN, +Inf and -Inf in alpha and in x (see the header comment).
//
// x holds n-1 logical entries at stride incx; entries in the stride gaps are
// NaN, so a read or write there changes the compared buffer. `fill` selects
// the logical entries: random finite values, or exactly zero (H = I, where
// alpha is returned untouched even when it is NaN or Inf).
void test_nonfinite() {
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  const double kInf = std::numeric_limits<double>::infinity();
  const double specials[] = {kNaN, kInf, -kInf};
  const double finite_alphas[] = {0.5, -2.0, 0.0, -0.0, 1e-300, -1e300, 0x1p-1074};

  for (int n : {2, 3, 4, 17}) {
    for (int incx : {1, 2}) {
      const int len = n - 1;
      auto build = [&](tu::Rng& rng, bool zero, double sc) {
        std::vector<double> x(1 + static_cast<std::size_t>(len - 1) * incx, kNaN);
        for (int i = 0; i < len; ++i)
          x[static_cast<std::size_t>(i) * incx] = zero ? 0.0 : rng.normal() * sc;
        return x;
      };
      // Logical positions that get a special value: first, middle, last.
      const int positions[] = {0, len / 2, len - 1};

      for (int seed = 0; seed < 9; ++seed) {
        tu::Rng rng(7500 + seed);
        const double sc = seed % 3 == 0 ? 1.0 : (seed % 3 == 1 ? 1e-200 : 1e200);
        const auto xr = build(rng, false, sc);
        const auto xz = build(rng, true, sc);

        // Special alpha, finite x.
        for (double a : specials) {
          compare_nan(n, a, xr, incx, "special alpha, finite x");
          compare_nan(n, a, xz, incx, "special alpha, x = 0");
        }

        for (double sv : specials) {
          for (int pos : positions) {
            for (const auto* base : {&xr, &xz}) {
              auto x = *base;
              x[static_cast<std::size_t>(pos) * incx] = sv;
              // Finite alpha (including 0, -0, tiny): NaN or Inf in x only.
              for (double a : finite_alphas) compare_nan(n, a, x, incx, "finite alpha, special x");
              // Special alpha and special x together.
              for (double a : specials) compare_nan(n, a, x, incx, "special alpha, special x");
            }
          }
        }
        // Several specials in one x (NaN and Inf of both signs).
        {
          auto x = xr;
          x[0] = kInf;
          x[static_cast<std::size_t>(len - 1) * incx] = -kInf;
          if (len > 2) x[static_cast<std::size_t>(len / 2) * incx] = kNaN;
          for (double a : {0.5, kNaN, kInf, -kInf}) compare_nan(n, a, x, incx, "mixed specials");
        }
      }
    }
  }
}

}  // namespace

int main() {
  const double scales[] = {1.0, 1e-300, 1e-290, 1e-310, 1e-320, 1e150, 1e300, 1e-150};
  std::vector<int> sizes = {0};
  sizes.insert(sizes.end(), tu::kSizes.begin(), tu::kSizes.end());

  for (int n : sizes) {
    for (int incx : {1, 2, 3}) {
      for (int seed = 0; seed < 10; ++seed) {
        tu::Rng rng(7000 + seed);
        for (double sc : scales) {
          const auto x = make_x(rng, n, incx, sc, 0.0);
          // alpha at the same scale, at a different scale, zero, and signed zeros.
          for (double alpha : {rng.normal() * sc, rng.normal(), 0.0, -0.0, 1.0, -1.0,
                               rng.normal() * 1e-300, rng.normal() * 1e300}) {
            compare(n, alpha, x, incx, "random");
          }
          // Sparse x: some entries exactly +-0, to hit trailing zeros and x == 0.
          const auto xs = make_x(rng, n, incx, sc, 0.6);
          compare(n, rng.normal() * sc, xs, incx, "sparse");
        }
        // x identically zero: H = I, tau = 0, alpha untouched.
        const auto z = make_x(rng, n, incx, 0.0, 1.0);
        compare(n, rng.normal(), z, incx, "x=0");
        compare(n, 0.0, z, incx, "x=0,alpha=0");
      }
    }
  }

  // Rescaling-loop corner cases: beta just below and above SAFMIN = 2^-969.
  const double safmin = 0x1p-969;
  for (double f : {0.5, 0.99, 1.0, 1.01, 2.0, 0.25}) {
    for (double alpha : {safmin * f, -safmin * f, 0.0}) {
      std::vector<double> x = {safmin * f, -safmin * f * 0.5, safmin * f * 0.25};
      compare(4, alpha, x, 1, "safmin edge");
    }
  }
  // Subnormal alpha with a subnormal x: the final multiply back by SAFMIN.
  compare(2, 0x1p-1074, std::vector<double>{0x1p-1074}, 1, "subnormal");
  compare(3, -0x1p-1070, std::vector<double>{0x1p-1073, 0x1p-1074}, 1, "subnormal3");

  // Overflow-safe norms: x and alpha near DBL_MAX.
  compare(3, 1.7e308, std::vector<double>{1.7e308, -1.7e308}, 1, "huge");
  compare(2, 1.0, std::vector<double>{std::numeric_limits<double>::infinity()}, 1, "inf");

  // n <= 1: tau = 0 and nothing is touched.
  compare(1, 3.5, std::vector<double>{9.0}, 1, "n=1");
  compare(0, 3.5, std::vector<double>{9.0}, 1, "n=0");

  test_nonfinite();

  return tu::finish("test_dlarfg");
}
