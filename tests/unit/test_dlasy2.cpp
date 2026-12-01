// Unit test: lapack_cpp::dlasy2 vs the reference DLASY2, bit for bit, for every
// n1, n2 in {0, 1, 2}, both transposes and both signs. scale, X (whole array
// with padding), xnorm and info are compared; the inputs must be unchanged.
// Sentinels check that n1 == 0 or n2 == 0 writes info only.
//
// The input families are chosen to reach singular and nearly singular systems
// (info = 1) with every pivot position, and the scaling branches. Tallies below
// recompute the 2x2 pivot index to assert that all four pivot cases occurred
// with and without info = 1.
//
// NaN: what DLASY2 does once a NaN is involved depends on the operand order the
// compiler gives each MAX (porting note 17); the port follows the gfortran 16
// x86-64 build, and a gfortran 13 reference differs in some such cases. So when
// an input is not finite, or the reference's scale, xnorm or X holds a NaN,
// differences are counted and printed instead of failed. All other cases must
// match bit for bit.
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "fortran_ref.hpp"
#include "lapack_cpp/dlasy2.hpp"
#include "test_util.hpp"

namespace lc = lapack_cpp;
using tu::Rng;

extern "C" void dlasy2_(const int* ltranl, const int* ltranr, const int* isgn, const int* n1,
                        const int* n2, const double* tl, const int* ldtl, const double* tr,
                        const int* ldtr, const double* b, const int* ldb, double* scale,
                        double* x, const int* ldx, double* xnorm, int* info);

namespace {

struct Tally {
  long calls = 0, info1 = 0, scaled = 0, nan_cases = 0, nan_differ = 0;
  long calls_by[5] = {}, info1_by[5] = {}, scaled_by[5] = {};
  long pivot[2][4][2] = {};  // [1x2 / 2x1][IPIV][info]
} g;

struct Input {
  double tl[3 * 3], tr[3 * 3], b[3 * 3];
  int ldtl, ldtr, ldb, ldx;
};

void compare(const Input& in, bool ltl, bool ltr, int isgn, int n1, int n2) {
  double x1[9], x2[9];
  for (int i = 0; i < 9; ++i) x1[i] = x2[i] = 100.0 + i;
  double scale1 = -7.0, scale2 = -7.0, xnorm1 = -8.0, xnorm2 = -8.0;
  int info1 = 55, info2 = 55;
  Input a = in, c = in;
  lc::dlasy2(ltl, ltr, isgn, n1, n2, a.tl, a.ldtl, a.tr, a.ldtr, a.b, a.ldb, scale1, x1, a.ldx,
             xnorm1, info1);
  const int il = ltl ? 1 : 0, ir = ltr ? 1 : 0;
  dlasy2_(&il, &ir, &isgn, &n1, &n2, c.tl, &c.ldtl, c.tr, &c.ldtr, c.b, &c.ldb, &scale2, x2,
          &c.ldx, &xnorm2, &info2);

  const long fd = tu::first_diff(x1, x2, 9);
  const double s1[2] = {scale1, xnorm1}, s2[2] = {scale2, xnorm2};
  const long sd = tu::first_diff(s1, s2, 2);
  bool nan_involved = false;
  for (int i = 0; i < 9; ++i)
    nan_involved = nan_involved || !std::isfinite(in.tl[i]) || !std::isfinite(in.tr[i]) ||
                   !std::isfinite(in.b[i]) || std::isnan(x2[i]);
  nan_involved = nan_involved || std::isnan(scale2) || std::isnan(xnorm2);
  if (nan_involved) {
    ++g.nan_cases;
    g.nan_differ += !(fd < 0 && sd < 0 && info1 == info2);
  } else {
    CHECK(fd < 0 && sd < 0 && info1 == info2,
          "n1=%d n2=%d ltl=%d ltr=%d isgn=%d: x diff %ld, scale %a/%a xnorm %a/%a info %d/%d "
          "tl=(%a %a %a %a) tr=(%a %a %a %a)",
          n1, n2, il, ir, isgn, fd, scale1, scale2, xnorm1, xnorm2, info1, info2, in.tl[0],
          in.tl[1], in.tl[in.ldtl], in.tl[in.ldtl + 1], in.tr[0], in.tr[1], in.tr[in.ldtr],
          in.tr[in.ldtr + 1]);
  }
  CHECK(tu::bits_equal(a.tl, in.tl, 9) && tu::bits_equal(a.tr, in.tr, 9) &&
            tu::bits_equal(a.b, in.b, 9),
        "inputs modified");

  ++g.calls;
  if (n1 == 0 || n2 == 0) return;
  const int kase = n1 + n1 + n2 - 2;
  ++g.calls_by[kase];
  if (info2 == 1) { ++g.info1; ++g.info1_by[kase]; }
  if (scale2 != 1.0) { ++g.scaled; ++g.scaled_by[kase]; }
  if (kase == 2 || kase == 3) {
    const double sgn = isgn;
    auto TL = [&](int i, int j) { return in.tl[(i - 1) + (j - 1) * in.ldtl]; };
    auto TR = [&](int i, int j) { return in.tr[(i - 1) + (j - 1) * in.ldtr]; };
    double tmp[4];
    tmp[0] = TL(1, 1) + sgn * TR(1, 1);
    if (kase == 2) {
      tmp[3] = TL(1, 1) + sgn * TR(2, 2);
      tmp[1] = sgn * (ltr ? TR(2, 1) : TR(1, 2));
      tmp[2] = sgn * (ltr ? TR(1, 2) : TR(2, 1));
    } else {
      tmp[3] = TL(2, 2) + sgn * TR(1, 1);
      tmp[1] = ltl ? TL(1, 2) : TL(2, 1);
      tmp[2] = ltl ? TL(2, 1) : TL(1, 2);
    }
    const int ipiv = fref::idamax(4, tmp, 1);
    ++g.pivot[kase - 2][ipiv - 1][info2 == 1 ? 1 : 0];
  }
}

void all_options(const Input& in, Rng& rng) {
  for (int n1 = 0; n1 <= 2; ++n1)
    for (int n2 = 0; n2 <= 2; ++n2) {
      const bool ltl = rng.uniform_int(0, 1), ltr = rng.uniform_int(0, 1);
      const int isgn = rng.uniform_int(0, 1) ? 1 : -1;
      compare(in, ltl, ltr, isgn, n1, n2);
    }
}

constexpr int kModes = 11;

double value(Rng& rng, int mode) {
  switch (mode) {
    case 0: return rng.normal();
    case 1: {  // small integers: exact singularity, pivot ties
      const double s[] = {0.0, -0.0, 1.0, -1.0, 2.0, -2.0};
      return s[rng.uniform_int(0, 5)];
    }
    case 2: return rng.uniform_int(0, 2) ? 0.0 : rng.normal();
    case 3: return rng.normal() * std::ldexp(1.0, rng.uniform_int(-1070, 1000));
    case 4: return rng.normal() * 1e-300;  // below / near SMLNUM = 2^-970
    case 5: return rng.normal() * 1e-292;
    case 6: return rng.normal() * 1e300;
    case 7: return rng.uniform_int(0, 1) ? rng.normal() * 1e300 : rng.normal() * 1e-300;
    case 8: {
      const double s[] = {0.0, 1.0, 1.0 + DBL_EPSILON, 1.0 - DBL_EPSILON, -1.0, 1e-17};
      return s[rng.uniform_int(0, 5)];
    }
    case 9:  // near overflow: sums and updates inside the solve become Inf / NaN
      return (rng.uniform_int(0, 1) ? 1.0 : -1.0) * DBL_MAX * rng.uniform(0.25, 1.0);
    default: {  // Inf and NaN inputs (any NaN matches any NaN); checks MAX order
      const int r = rng.uniform_int(0, 11);
      if (r == 0) return std::numeric_limits<double>::infinity();
      if (r == 1) return -std::numeric_limits<double>::infinity();
      if (r == 2) return std::numeric_limits<double>::quiet_NaN();
      return rng.normal();
    }
  }
}

void fill(Input& in, Rng& rng, int mtl, int mtr, int mb) {
  in.ldtl = rng.uniform_int(2, 3);
  in.ldtr = rng.uniform_int(2, 3);
  in.ldb = rng.uniform_int(2, 3);
  in.ldx = rng.uniform_int(2, 3);
  for (double& v : in.tl) v = value(rng, mtl);
  for (double& v : in.tr) v = value(rng, mtr);
  for (double& v : in.b) v = value(rng, mb);
}

}  // namespace

int main() {
  Rng rng(20240601);
  Input in;

  // Independent families for TL, TR and B.
  for (int mtl = 0; mtl < kModes; ++mtl)
    for (int mtr = 0; mtr < kModes; ++mtr)
      for (int mb = 0; mb < kModes; ++mb)
        for (int rep = 0; rep < 150; ++rep) {
          fill(in, rng, mtl, mtr, mb);
          all_options(in, rng);
        }

  // Nearly singular systems: TR = -isgn * TL (shared eigenvalues), perturbed by
  // a few ulps, at several scales; B from large to tiny (scale < 1).
  const double scales[] = {1.0, 1e-8, 1e8, 1e-150, 1e150, 1e-290, 1e-300, 1e290};
  for (double sc : scales)
    for (int rep = 0; rep < 6000; ++rep) {
      fill(in, rng, rng.uniform_int(0, 2), 0, 0);
      for (double& v : in.tl) v *= sc;
      const bool ltl = rng.uniform_int(0, 1), ltr = rng.uniform_int(0, 1);
      const int isgn = rng.uniform_int(0, 1) ? 1 : -1;
      const bool transpose = rng.uniform_int(0, 1);
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
          const double t = transpose ? in.tl[j + i * in.ldtl] : in.tl[i + j * in.ldtl];
          const double pert = 1.0 + rng.uniform_int(-3, 3) * DBL_EPSILON;
          in.tr[i + j * in.ldtr] = -isgn * t * (rng.uniform_int(0, 1) ? pert : 1.0);
        }
      const double bs = rng.uniform_int(0, 2) == 0 ? 1e300 : (rng.uniform_int(0, 1) ? 1.0 : sc);
      for (double& v : in.b) v = rng.normal() * bs;
      for (int n1 = 1; n1 <= 2; ++n1)
        for (int n2 = 1; n2 <= 2; ++n2) compare(in, ltl, ltr, isgn, n1, n2);
    }

  // Rank-one and rank-deficient 4x4 operators: pivots die at different stages.
  for (int rep = 0; rep < 60000; ++rep) {
    fill(in, rng, 1, 1, 0);
    // TL = a*I or a Jordan block, TR likewise.
    const double a = rng.uniform_int(-2, 2), c = rng.uniform_int(-2, 2);
    for (int j = 0; j < 2; ++j)
      for (int i = 0; i < 2; ++i) {
        in.tl[i + j * in.ldtl] = i == j ? a : (i < j ? rng.uniform_int(-1, 1) : 0.0);
        in.tr[i + j * in.ldtr] = i == j ? c : (rng.uniform_int(0, 3) ? 0.0 : 1.0);
      }
    all_options(in, rng);
  }

  // Every pivot position on purpose for the 2x2 systems, singular and not.
  for (int rep = 0; rep < 40000; ++rep) {
    fill(in, rng, 0, 0, 0);
    const bool ltl = rng.uniform_int(0, 1), ltr = rng.uniform_int(0, 1);
    const int isgn = rng.uniform_int(0, 1) ? 1 : -1;
    for (int n1 = 1; n1 <= 2; ++n1) {
      const int n2 = 3 - n1;
      // Choose the 2x2 matrix [m11 m12; m21 m22] = u*w^T (singular) or plus a
      // small / large perturbation, with the largest entry at a chosen place.
      double u[2] = {rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9)};
      double w[2] = {rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9)};
      u[rng.uniform_int(0, 1)] = 1.0;
      w[rng.uniform_int(0, 1)] = 1.0;
      if (rng.uniform_int(0, 1)) { u[0] = u[1] = 1.0; w[0] = w[1] = 1.0; }
      const double eps = rng.uniform_int(0, 1) ? 0.0 : rng.normal() * 1e-17;
      const double tl11 = rng.uniform_int(-2, 2) * 0.25;
      double m[2][2] = {{u[0] * w[0] + eps, u[0] * w[1]}, {u[1] * w[0], u[1] * w[1]}};
      if (n1 == 1) {
        in.tl[0] = tl11;
        in.tr[0] = (m[0][0] - tl11) / isgn;
        in.tr[1 + in.ldtr + 0] = (m[1][1] - tl11) / isgn;
        in.tr[ltr ? 1 : in.ldtr] = m[0][1] / isgn;  // tmp(2)
        in.tr[ltr ? in.ldtr : 1] = m[1][0] / isgn;  // tmp(3)
      } else {
        const double tr11 = tl11;
        in.tr[0] = tr11;
        in.tl[0] = m[0][0] - isgn * tr11;
        in.tl[1 + in.ldtl] = m[1][1] - isgn * tr11;
        in.tl[ltl ? in.ldtl : 1] = m[0][1];  // tmp(2)
        in.tl[ltl ? 1 : in.ldtl] = m[1][0];  // tmp(3)
      }
      compare(in, ltl, ltr, isgn, n1, n2);
    }
  }

  std::printf("dlasy2: %ld calls with non-finite input or NaN reference results, %ld of them differ\n",
              g.nan_cases, g.nan_differ);
  std::printf("dlasy2: %ld calls, info=1 %ld, scale!=1 %ld\n", g.calls, g.info1, g.scaled);
  const char* names[5] = {"", "1x1", "1x2", "2x1", "2x2"};
  for (int k = 1; k <= 4; ++k) {
    std::printf("  %s: %ld calls, info=1 %ld, scale!=1 %ld\n", names[k], g.calls_by[k],
                g.info1_by[k], g.scaled_by[k]);
    CHECK(g.info1_by[k] > 100, "singular coverage %d", k);
    CHECK(g.scaled_by[k] > 100, "scaling coverage %d", k);
  }
  for (int s = 0; s < 2; ++s)
    for (int p = 0; p < 4; ++p) {
      std::printf("  %s pivot %d: info=0 %ld, info=1 %ld\n", s == 0 ? "1x2" : "2x1", p + 1,
                  g.pivot[s][p][0], g.pivot[s][p][1]);
      CHECK(g.pivot[s][p][0] > 100 && g.pivot[s][p][1] > 100, "pivot coverage %d %d", s, p + 1);
    }
  return tu::finish("test_dlasy2");
}
