// Unit test: lapack_cpp::dlaqr1 vs the reference DLAQR1, bit for bit.
//
// Refs:    [LAP12]; [BBM02]
//
// The whole v buffer (with guard entries) is compared by bit pattern, and h
// must be unchanged. NaN results can arise from inputs near overflow
// (inf - inf, 0 * inf); they are compared by bit pattern too, and any that
// differ only in sign or payload are counted and reported separately.
//
// Inputs: n in {-1, 0, 1, 2, 3, 4, 5}; padded ldh; the two legal shift forms
// (two reals; a conjugate pair) and arbitrary shifts; entries at magnitudes
// from subnormal to near overflow, uniform or mixed per entry; signed zeros;
// the s == 0 branch for n = 2 and 3; an exhaustive grid over special values.
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <vector>

#include "fortran_ref.hpp"
#include "lapack_cpp/dlaqr1.hpp"
#include "test_util.hpp"

extern "C" void dlaqr1_(const int* n, const double* h, const int* ldh, const double* sr1,
                        const double* si1, const double* sr2, const double* si2, double* v);

namespace lc = lapack_cpp;
using tu::Rng;

namespace {

long g_cases = 0, g_nan_only = 0, g_nan_only_finite_in = 0, g_s0_n2 = 0, g_s0_n3 = 0, g_nonfinite = 0;

void run(int n, const std::vector<double>& h, int ldh, double sr1, double si1, double sr2,
         double si2) {
  ++g_cases;
  double a[5] = {11.0, 12.0, 13.0, 14.0, 15.0};
  double b[5] = {11.0, 12.0, 13.0, 14.0, 15.0};
  std::vector<double> h1 = h, h2 = h;
  lc::dlaqr1(n, h1.data(), ldh, sr1, si1, sr2, si2, a);
  dlaqr1_(&n, h2.data(), &ldh, &sr1, &si1, &sr2, &si2, b);
  if (n == 2 || n == 3) {
    double s = std::fabs(h[0] - sr2) + std::fabs(si2) + std::fabs(h[1]);
    if (n == 3) s += std::fabs(h[2]);
    if (s == 0.0) ++(n == 2 ? g_s0_n2 : g_s0_n3);
    for (int i = 0; i < n; ++i)
      if (!std::isfinite(b[i])) {
        ++g_nonfinite;
        break;
      }
  }
  if (!tu::bits_equal(a, b, 5)) {
    // Only NaN sign/payload may be excused, and it is counted.
    const long fd = tu::first_diff(a, b, 5);
    if (fd < 0) {
      ++g_nan_only;
      bool finite_in = std::isfinite(sr1) && std::isfinite(si1) && std::isfinite(sr2) &&
                       std::isfinite(si2);
      for (double x : h) finite_in = finite_in && std::isfinite(x);
      if (finite_in) ++g_nan_only_finite_in;
    } else {
      CHECK(false, "n=%d v[%ld] ours=%.17g ref=%.17g (sr=%.17g %.17g si=%.17g %.17g h11=%.17g h21=%.17g)",
            n, fd, a[fd], b[fd], sr1, sr2, si1, si2, h[0], h[1]);
    }
  } else {
    CHECK(true, "bit-identical");
  }
  CHECK(tu::bits_equal(h1.data(), h.data(), h.size()), "h modified");
}

double zz(Rng& rng) { return rng.uniform_int(0, 1) ? 0.0 : -0.0; }

}  // namespace

int main() {
  const double scales[] = {1.0,     1e-3,    1e3,     1e-100,  1e100,   1e-154, 1e154,
                           1e-200,  1e200,   1e-300,  1e300,   1e-308,  1e307,  DBL_MIN,
                           1e-310,  4.9e-324, DBL_MAX / 4};
  const int nscale = static_cast<int>(sizeof scales / sizeof scales[0]);
  Rng rng(20240611);

  for (int rep = 0; rep < 20000; ++rep) {
    for (int n : {-1, 0, 1, 2, 3, 4, 5}) {
      if ((n < 2 || n > 3) && rep >= 50) continue;
      const int ldh = (n > 0 ? n : 1) + rng.uniform_int(0, 3);
      const int mode = rng.uniform_int(0, 2);  // 0: one scale; 1: per entry; 2: two scales
      const double sc0 = scales[rng.uniform_int(0, nscale - 1)];
      const double sc1 = scales[rng.uniform_int(0, nscale - 1)];
      auto draw = [&]() {
        if (rng.uniform_int(0, 9) == 0) return zz(rng);
        double sc = sc0;
        if (mode == 1) sc = scales[rng.uniform_int(0, nscale - 1)];
        if (mode == 2 && rng.uniform_int(0, 1)) sc = sc1;
        return rng.uniform(-2.0, 2.0) * sc;
      };
      std::vector<double> h(static_cast<std::size_t>(ldh) * 5);
      for (double& x : h) x = draw();

      // two real shifts
      const double r1 = draw(), r2 = draw();
      run(n, h, ldh, r1, 0.0, r2, 0.0);
      run(n, h, ldh, r1, -0.0, r2, zz(rng));
      // conjugate pair
      const double re = draw(), im = draw();
      run(n, h, ldh, re, im, re, -im);
      // arbitrary (outside the documented contract, still the same arithmetic)
      run(n, h, ldh, draw(), draw(), draw(), draw());
      // shifts equal to diagonal entries: exact cancellation
      run(n, h, ldh, h[0], 0.0, h[0], -0.0);

      // s == 0: h11 == sr2, si2 = 0, h21 = 0 (and h31 = 0 for n = 3), with
      // either sign of every zero; then all but one of the terms zero.
      if (n == 2 || n == 3) {
        std::vector<double> g = h;
        g[1] = zz(rng);
        if (n == 3) g[2] = zz(rng);
        run(n, g, ldh, draw(), draw(), g[0], zz(rng));
        run(n, g, ldh, draw(), 0.0, g[0], 4.9e-324);  // s is the smallest subnormal
        run(n, g, ldh, draw(), draw(), g[0], draw());
        run(n, h, ldh, draw(), 0.0, h[0], zz(rng));   // only h21 (and h31) nonzero
      }
    }
  }

  // Every combination of special values in h11, h21, h31, sr2, si2 (the terms
  // of s), with the rest drawn from the same set.
  const double sp[] = {0.0, -0.0, 1.0, -1.0, 0.5, 4.9e-324, -4.9e-324, 1e-300, 1e300, DBL_MAX,
                       -DBL_MAX, HUGE_VAL, -HUGE_VAL, std::nan("")};
  const int nsp = static_cast<int>(sizeof sp / sizeof sp[0]);
  const auto pick = [&]() { return sp[rng.uniform_int(0, nsp - 1)]; };
  for (double h11 : sp)
    for (double h21 : sp)
      for (double h31 : sp)
        for (double sr2 : sp)
          for (double si2 : sp) {
            std::vector<double> h(9);
            for (double& x : h) x = pick();
            h[0] = h11;
            h[1] = h21;
            h[2] = h31;
            const double sr1 = pick(), si1 = pick();
            run(3, h, 3, sr1, si1, sr2, si2);
            run(2, h, 3, sr1, si1, sr2, si2);
          }

  std::printf("dlaqr1: %ld cases; s==0 taken n=2 %ld, n=3 %ld; non-finite results %ld; "
              "NaN sign/payload-only differences %ld (of those with all inputs finite: %ld)\n",
              g_cases, g_s0_n2, g_s0_n3, g_nonfinite, g_nan_only,
              g_nan_only_finite_in);
  CHECK(g_s0_n2 > 100 && g_s0_n3 > 100, "s == 0 coverage");
  // With finite inputs, also when they overflow into NaN, every bit matches.
  CHECK(g_nan_only_finite_in == 0, "%ld NaN bit differences with finite inputs", g_nan_only_finite_in);
  return tu::finish("test_dlaqr1");
}
