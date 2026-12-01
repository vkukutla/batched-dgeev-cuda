// Unit test: lapack_cpp BLAS kernels vs the reference BLAS, bit for bit.
//
// Refs:    [LAP12]
//
// Every routine is run on identical copies of random data and the whole
// buffers (including stride gaps and lda padding) are compared by bit
// pattern. Inputs cover size lists chosen per routine (each test below has its
// own; they are not tu::kSizes), strides 1/2/3, lda > n, tiny/huge scales,
// zeros (+0 and -0), and Inf/NaN (compared with NaN == NaN).
//
// Additional targeted cases:
//  - test_dnrm2_combine: dnrm2's small+medium combine,
//    sumsq = ymax^2*(1 + (ymin/ymax)^2) (dnrm2.f90:186). The earlier cases
//    rarely have both the asml and amed accumulators nonzero with comparable
//    sums, so replacing the formula with ymax^2 + ymin^2 passed everything.
//    The sweep puts values on both sides of tsml = 2^-511, scaled by 2^k for
//    k = -4..4, and counts how often that mutant would have differed from the
//    reference, so it cannot go blind silently.
#include <cmath>
#include <limits>
#include <vector>

#include "fortran_ref.hpp"
#include "lapack_cpp/blas.hpp"
#include "test_util.hpp"

namespace lc = lapack_cpp;

namespace {

const double kInf = std::numeric_limits<double>::infinity();
const double kNaN = std::numeric_limits<double>::quiet_NaN();

// Fill modes: which kind of data a vector holds.
enum Mode { kNormal, kTiny, kHuge, kMixed, kSparse, kZeros, kSpecial, kNumModes };

double scaled(tu::Rng& rng, double s) { return rng.normal() * s; }

// Vector of `n` logical entries at stride `inc`, as the raw buffer
// (1 + (n-1)*inc doubles). Gap entries are random too.
std::vector<double> make_vec(tu::Rng& rng, int n, int inc, Mode mode) {
  const std::size_t len = n > 0 ? 1 + static_cast<std::size_t>(n - 1) * inc : 1;
  std::vector<double> v(len);
  static const double kScales[] = {1e-300, 1e-160, 1e-100, 1.0, 1e100, 1e150, 1e300};
  for (std::size_t i = 0; i < len; ++i) {
    double x = rng.normal();
    switch (mode) {
      case kNormal: break;
      case kTiny: x *= 1e-300; break;
      case kHuge: x *= 1e300; break;
      case kMixed: x *= kScales[rng.uniform_int(0, 6)]; break;
      case kSparse:
        if (rng.uniform_int(0, 1) == 0) x = rng.uniform_int(0, 1) == 0 ? 0.0 : -0.0;
        break;
      case kZeros: x = rng.uniform_int(0, 1) == 0 ? 0.0 : -0.0; break;
      case kSpecial: {
        const int r = rng.uniform_int(0, 9);
        if (r == 0) x = kInf;
        else if (r == 1) x = -kInf;
        else if (r == 2) x = kNaN;
        else if (r == 3) x = 0.0;
        break;
      }
      default: break;
    }
    v[i] = x;
  }
  return v;
}

Mode random_mode(tu::Rng& rng) { return static_cast<Mode>(rng.uniform_int(0, kNumModes - 1)); }

// Whole-buffer comparison by bit pattern; a NaN matches any NaN, because the
// payload and sign of a NaN are not part of the contract (NaN input is
// rejected up front, deviation 4).
bool same(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() && tu::bits_equal_nan(a.data(), b.data(), a.size());
}

// Strict bit comparison unless a NaN is present on either side.
bool same_scalar(double a, double b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  return tu::bits_equal(a, b);
}

const int kIncs[] = {1, 2, 3};
const int kSeeds = 10;

void test_dnrm2() {
  for (int n : {0, 1, 2, 3, 4, 5, 7, 8, 16, 17, 31, 80, 129, 200}) {
    for (int incx : kIncs) {
      for (int seed = 0; seed < kSeeds; ++seed) {
        tu::Rng rng(1000 + seed);
        for (int m = 0; m < kNumModes; ++m) {
          auto x = make_vec(rng, n, incx, static_cast<Mode>(m));
          CHECK(same_scalar(lc::dnrm2(n, x.data(), incx), fref::dnrm2(n, x.data(), incx)),
                "n=%d incx=%d mode=%d seed=%d", n, incx, m, seed);
        }
      }
    }
  }
  // Blue's thresholds: exactly at, just below and just above tsml = 2^-511
  // and tbig = 2^486, alone and mixed with mid-range values.
  const double edges[] = {0x1p-511, std::nextafter(0x1p-511, 0.0), std::nextafter(0x1p-511, 1.0),
                          0x1p486,  std::nextafter(0x1p486, 0.0),  std::nextafter(0x1p486, kInf),
                          0x1p-1074, 0x1p-1022, 1e-160, 1e150, 1.7e308, 1.0,
                          kNaN, kInf, -kInf};  // NaN/Inf next to big or small values: the combine tests
  for (double e1 : edges) {
    for (double e2 : edges) {
      for (double e3 : {0.0, 1.0, 1e-200, 1e200}) {
        const double x[3] = {e1, e2, e3};
        CHECK(same_scalar(lc::dnrm2(3, x, 1), fref::dnrm2(3, x, 1)), "edges %g %g %g", e1, e2, e3);
      }
    }
  }
  // Overflow inside one accumulator, and Inf/NaN.
  const double ov[4] = {1.7e308, 1.7e308, 1.7e308, 1.7e308};
  CHECK(same_scalar(lc::dnrm2(4, ov, 1), fref::dnrm2(4, ov, 1)));
  const double inf2[3] = {1.0, kInf, 2.0};
  CHECK(same_scalar(lc::dnrm2(3, inf2, 1), fref::dnrm2(3, inf2, 1)));
  const double nan2[3] = {1.0, kNaN, 2.0};
  CHECK(same_scalar(lc::dnrm2(3, nan2, 1), fref::dnrm2(3, nan2, 1)));
}

// dnrm2 small+medium combine sweep (dnrm2.f90:162-186; blas.hpp dnrm2).
//
// Each vector has n entries at stride 1 or 2 (gap entries hold 1e300, so a
// stride bug reaches the abig accumulator and shows). Entries are
// +-m * 2^-511 * 2^k with m in [1,2) at random: k = -4..-1 lands below tsml
// (asml accumulator, scaled up by ssml), k = 0..4 at or above it (amed
// accumulator). One entry of each kind is forced so both accumulators are
// nonzero and the combine at dnrm2.f90:186 always runs. The k spread keeps
// ymin/ymax within about 2^8, often within 16x, where the rounding of
// ymax^2*(1+(ymin/ymax)^2) differs visibly from ymax^2 + ymin^2.
// A few entries sit exactly on the edge (tsml, nextafter below it).
//
// The sensitivity counters re-derive the two accumulators in the same order
// as dnrm2 and count the vectors on which the mutant formula
// sqrt(ymax*ymax + ymin*ymin) differs from the reference. If a future edit
// changes the sweep so that count collapses, the test fails instead of going
// blind.
void test_dnrm2_combine() {
  const double tsml = 0x1p-511, ssml = 0x1p537;
  tu::Rng rng(1500);
  long total = 0, mutant_differs = 0, mutant_differs_near = 0;
  for (int trial = 0; trial < 40000; ++trial) {
    static const int kLens[] = {2, 2, 3, 3, 4, 5, 8, 17};
    const int n = kLens[rng.uniform_int(0, 7)];
    const int incx = 1 + (trial & 1);
    std::vector<double> x(1 + static_cast<std::size_t>(n - 1) * incx, 1e300);
    const int p_lo = rng.uniform_int(0, n - 1);
    int p_hi = rng.uniform_int(0, n - 2);
    if (p_hi >= p_lo) ++p_hi;
    for (int i = 0; i < n; ++i) {
      const bool low = i == p_lo ? true : (i == p_hi ? false : rng.uniform_int(0, 1) == 0);
      const int k = low ? rng.uniform_int(-4, -1) : rng.uniform_int(0, 4);
      double v = tsml * std::ldexp(rng.uniform(1.0, 2.0), k);
      const int edge = rng.uniform_int(0, 15);  // occasionally exactly on the threshold
      if (edge == 0) v = low ? std::nextafter(tsml, 0.0) : tsml;
      x[static_cast<std::size_t>(i) * incx] = rng.uniform_int(0, 1) == 0 ? v : -v;
    }
    const double got = lc::dnrm2(n, x.data(), incx);
    const double ref = fref::dnrm2(n, x.data(), incx);
    CHECK(same_scalar(got, ref), "dnrm2 combine n=%d incx=%d trial=%d got=%a ref=%a", n, incx,
          trial, got, ref);

    // Sensitivity oracle: the same accumulators as dnrm2.f90:146-157, then the
    // mutant combine ymax^2 + ymin^2 in place of dnrm2.f90:186.
    double asml = 0.0, amed = 0.0;
    for (int i = 0; i < n; ++i) {
      const double ax = std::fabs(x[static_cast<std::size_t>(i) * incx]);
      if (ax < tsml) {
        const double t = ax * ssml;
        asml = asml + t * t;
      } else {
        amed = amed + ax * ax;
      }
    }
    CHECK(asml > 0.0 && amed > 0.0, "sweep must fill both accumulators, trial=%d", trial);
    const double ya = std::sqrt(asml) / ssml, ym = std::sqrt(amed);
    const double ymax = ya > ym ? ya : ym, ymin = ya > ym ? ym : ya;
    const double mutant = std::sqrt(ymax * ymax + ymin * ymin);
    ++total;
    if (!tu::bits_equal(mutant, ref)) {
      ++mutant_differs;
      if (ymax / ymin <= 16.0) ++mutant_differs_near;
    }
  }
  // Measured with the committed seed: 7164 of 40000 vectors (18%), 2591 of
  // them within 16x. The floors below are far under that and far over zero.
  CHECK(mutant_differs >= 2000, "mutant sensitivity: %ld of %ld", mutant_differs, total);
  CHECK(mutant_differs_near >= 500, "mutant sensitivity (<=16x): %ld", mutant_differs_near);
}

void test_idamax() {
  for (int n : {0, 1, 2, 3, 5, 17, 80, 200}) {
    for (int incx : kIncs) {
      for (int seed = 0; seed < kSeeds; ++seed) {
        tu::Rng rng(2000 + seed);
        for (int m = 0; m < kNumModes; ++m) {
          auto x = make_vec(rng, n, incx, static_cast<Mode>(m));
          CHECK(lc::idamax(n, x.data(), incx) == fref::idamax(n, x.data(), incx),
                "n=%d incx=%d mode=%d", n, incx, m);
        }
        // Ties must keep the first maximum.
        std::vector<double> t(1 + static_cast<std::size_t>(n > 0 ? n - 1 : 0) * incx, 0.0);
        for (int i = 0; i < n; ++i) t[static_cast<std::size_t>(i) * incx] = (i % 3 == 0) ? 2.0 : -2.0;
        CHECK(lc::idamax(n, t.data(), incx) == fref::idamax(n, t.data(), incx), "ties n=%d", n);
      }
    }
  }
  const double lead_nan[3] = {kNaN, 5.0, 1.0};
  CHECK(lc::idamax(3, lead_nan, 1) == fref::idamax(3, lead_nan, 1));
  CHECK(lc::idamax(-1, lead_nan, 1) == 0 && fref::idamax(-1, lead_nan, 1) == 0);
}

void test_level1() {
  const double das[] = {0.0, 1.0, -1.0, 0.5, -2.75, 1e-300, 1e300, kInf, kNaN};
  for (int n : {0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 16, 17, 31, 80, 129}) {
    for (int incx : kIncs) {
      for (int incy : kIncs) {
        for (int seed = 0; seed < kSeeds; ++seed) {
          tu::Rng rng(3000 + seed);
          const Mode mx = random_mode(rng), my = random_mode(rng);
          const auto x0 = make_vec(rng, n, incx, mx);
          const auto y0 = make_vec(rng, n, incy, my);

          for (double da : das) {
            {  // dscal
              auto a = x0, b = x0;
              lc::dscal(n, da, a.data(), incx);
              fref::dscal(n, da, b.data(), incx);
              CHECK(same(a, b), "dscal n=%d inc=%d da=%g", n, incx, da);
            }
            {  // daxpy
              auto ya = y0, yb = y0;
              lc::daxpy(n, da, x0.data(), incx, ya.data(), incy);
              fref::daxpy(n, da, x0.data(), incx, yb.data(), incy);
              CHECK(same(ya, yb), "daxpy n=%d incx=%d incy=%d da=%g", n, incx, incy, da);
            }
          }
          {  // dswap
            auto xa = x0, xb = x0, ya = y0, yb = y0;
            lc::dswap(n, xa.data(), incx, ya.data(), incy);
            fref::dswap(n, xb.data(), incx, yb.data(), incy);
            CHECK(same(xa, xb) && same(ya, yb), "dswap n=%d incx=%d incy=%d", n, incx, incy);
          }
          {  // dcopy
            auto ya = y0, yb = y0;
            lc::dcopy(n, x0.data(), incx, ya.data(), incy);
            fref::dcopy(n, x0.data(), incx, yb.data(), incy);
            CHECK(same(ya, yb), "dcopy n=%d incx=%d incy=%d", n, incx, incy);
          }
          {  // drot
            const double th = rng.uniform(-3.0, 3.0);
            const double c = std::cos(th), s = std::sin(th);
            for (int variant = 0; variant < 3; ++variant) {
              const double cc = variant == 0 ? c : (variant == 1 ? 1.0 : 0.0);
              const double ss = variant == 0 ? s : (variant == 1 ? 0.0 : -1.0);
              auto xa = x0, xb = x0, ya = y0, yb = y0;
              lc::drot(n, xa.data(), incx, ya.data(), incy, cc, ss);
              fref::drot(n, xb.data(), incx, yb.data(), incy, cc, ss);
              CHECK(same(xa, xb) && same(ya, yb), "drot n=%d incx=%d incy=%d v=%d", n, incx, incy, variant);
            }
          }
        }
      }
    }
  }
}

void test_dgemv() {
  const double alphas[] = {0.0, 1.0, -1.0, 0.37, -2.5};
  const double betas[] = {0.0, 1.0, 0.5, -2.25};
  for (int m : {0, 1, 2, 3, 5, 17, 80}) {
    for (int n : {0, 1, 2, 4, 17, 80}) {
      for (char trans : {'N', 'T', 'C', 'n', 't'}) {
        for (int pad : {0, 3}) {
          const int lda = (m > 1 ? m : 1) + pad;
          for (int incx : {1, 2}) {
            for (int incy : {1, 3}) {
              for (int seed = 0; seed < 3; ++seed) {
                tu::Rng rng(4000 + seed);
                const bool nt = lc::lsame(trans, 'N');
                const int lenx = nt ? n : m, leny = nt ? m : n;
                std::vector<double> a(static_cast<std::size_t>(lda) * (n > 0 ? n : 1));
                for (double& v : a) v = rng.normal();
                const auto x0 = make_vec(rng, lenx, incx, random_mode(rng));
                const auto y0 = make_vec(rng, leny, incy, random_mode(rng));
                for (double alpha : alphas) {
                  for (double beta : betas) {
                    auto ya = y0, yb = y0;
                    lc::dgemv(trans, m, n, alpha, a.data(), lda, x0.data(), incx, beta,
                              ya.data(), incy);
                    fref::dgemv(trans, m, n, alpha, a.data(), lda, x0.data(), incx, beta,
                                yb.data(), incy);
                    CHECK(same(ya, yb), "dgemv %c m=%d n=%d lda=%d incx=%d incy=%d alpha=%g beta=%g",
                          trans, m, n, lda, incx, incy, alpha, beta);
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  // beta == 0 must store zeros even when y holds NaN (never 0*NaN).
  const double nanvec[3] = {kNaN, kNaN, kNaN};
  const double ident[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  const double xv[3] = {1, 2, 3};
  double ya[3], yb[3];
  std::memcpy(ya, nanvec, sizeof ya);
  std::memcpy(yb, nanvec, sizeof yb);
  lc::dgemv('N', 3, 3, 1.0, ident, 3, xv, 1, 0.0, ya, 1);
  fref::dgemv('N', 3, 3, 1.0, ident, 3, xv, 1, 0.0, yb, 1);
  CHECK(tu::bits_equal(ya, yb, 3) && ya[0] == 1.0 && ya[2] == 3.0);
}

void test_dger() {
  const double alphas[] = {0.0, 1.0, -0.5, 2.5};
  for (int m : {0, 1, 2, 3, 5, 17, 80}) {
    for (int n : {0, 1, 2, 4, 17, 80}) {
      for (int pad : {0, 3}) {
        const int lda = (m > 1 ? m : 1) + pad;
        for (int incx : kIncs) {
          for (int incy : kIncs) {
            for (int seed = 0; seed < 3; ++seed) {
              tu::Rng rng(5000 + seed);
              std::vector<double> a0(static_cast<std::size_t>(lda) * (n > 0 ? n : 1));
              for (double& v : a0) v = rng.normal();
              const auto x0 = make_vec(rng, m, incx, random_mode(rng));
              // y with zero entries exercises the "skip column when y(j) == 0" path.
              const auto y0 = make_vec(rng, n, incy, seed == 0 ? kSparse : random_mode(rng));
              for (double alpha : alphas) {
                auto aa = a0, ab = a0;
                lc::dger(m, n, alpha, x0.data(), incx, y0.data(), incy, aa.data(), lda);
                fref::dger(m, n, alpha, x0.data(), incx, y0.data(), incy, ab.data(), lda);
                CHECK(same(aa, ab), "dger m=%d n=%d lda=%d incx=%d incy=%d alpha=%g", m, n, lda,
                      incx, incy, alpha);
              }
            }
          }
        }
      }
    }
  }
  // Inf in x must not spread into a column whose y(j) == 0.
  const double x[2] = {kInf, 1.0}, y[2] = {0.0, 2.0};
  double aa[4] = {1, 2, 3, 4}, ab[4] = {1, 2, 3, 4};
  lc::dger(2, 2, 1.0, x, 1, y, 1, aa, 2);
  fref::dger(2, 2, 1.0, x, 1, y, 1, ab, 2);
  CHECK(tu::bits_equal_nan(aa, ab, 4) && aa[0] == 1.0 && aa[1] == 2.0);
}

void test_dlapy2() {
  const double vals[] = {0.0,   -0.0, 1.0,   -1.0,  3.0,   4.0,    1e-300, -1e-300, 1e300,
                         -1e300, 1.7e308, 1e-310, kInf, -kInf, kNaN, 0x1p-1074, 5e-324, 2.5};
  for (double x : vals)
    for (double y : vals)
      CHECK(same_scalar(lc::dlapy2(x, y), fref::dlapy2(x, y)), "dlapy2(%g, %g)", x, y);
  tu::Rng rng(6000);
  static const double kScales[] = {1e-300, 1e-160, 1e-20, 1.0, 1e20, 1e160, 1e300};
  for (int i = 0; i < 20000; ++i) {
    const double x = scaled(rng, kScales[rng.uniform_int(0, 6)]);
    const double y = scaled(rng, kScales[rng.uniform_int(0, 6)]);
    CHECK(same_scalar(lc::dlapy2(x, y), fref::dlapy2(x, y)), "dlapy2(%g, %g)", x, y);
  }
}

}  // namespace

int main() {
  test_dnrm2();
  test_dnrm2_combine();
  test_idamax();
  test_level1();
  test_dgemv();
  test_dger();
  test_dlapy2();
  return tu::finish("test_blas");
}
