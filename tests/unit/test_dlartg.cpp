// Unit test: lapack_cpp::dlartg vs the reference DLARTG, bit for bit.
//
// Parts: (1) the full cross product of a list of special values (signed zeros,
// subnormals, DBL_MIN, the rtmin/rtmax thresholds and their neighbours, huge
// values, Inf, NaN); (2) random pairs with independent exponents over the whole
// range; (3) random pairs clustered at the thresholds.
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "fortran_ref.hpp"
#include "lapack_cpp/dlartg.hpp"
#include "test_util.hpp"

namespace lc = lapack_cpp;
using tu::Rng;

extern "C" void dlartg_(const double* f, const double* g, double* c, double* s, double* r);

namespace {

long g_cases = 0;
long g_zero_g = 0, g_zero_f = 0, g_unscaled = 0, g_scaled = 0;

void compare(double f, double g) {
  ++g_cases;
  const double rtmin = 0x1p-511, rtmax = std::sqrt(0x1p1021);
  const double f1 = std::fabs(f), g1 = std::fabs(g);
  if (g == 0.0) ++g_zero_g;
  else if (f == 0.0) ++g_zero_f;
  else if (f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax) ++g_unscaled;
  else ++g_scaled;

  double a[3] = {11.0, 12.0, 13.0}, b[3] = {11.0, 12.0, 13.0};
  lc::dlartg(f, g, a[0], a[1], a[2]);
  dlartg_(&f, &g, &b[0], &b[1], &b[2]);
  const long fd = tu::first_diff(a, b, 3);
  const long at = fd < 0 ? 0 : fd;
  CHECK(fd < 0, "dlartg f=%a g=%a: output %ld ours=%a ref=%a", f, g, fd, a[at], b[at]);
}

double wide(Rng& rng) {
  // Random sign, mantissa in [1, 2), exponent over the whole double range
  // (including the subnormal one).
  const double m = 1.0 + rng.uniform01();
  const int e = rng.uniform_int(-1076, 1023);
  return (rng.uniform_int(0, 1) ? 1.0 : -1.0) * std::ldexp(m, e);
}

}  // namespace

int main() {
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double rtmax = std::sqrt(0x1p1021);

  std::vector<double> pos = {0.0,     0x1p-1074, 0x1p-1040, DBL_MIN,  0x1p-1021, 1e-300,
                             1e-160,  0x1p-512,  0x1p-511,  0x1p-510, 1e-150,    1e-8,
                             0.5,     1.0,       1.0 + DBL_EPSILON,    2.0,       3.0,
                             4.0,     1e8,       1e150,     0x1p510,  0x1p511,   1e160,
                             1e300,   0x1p1022,  0x1p1023,  DBL_MAX,  inf};
  for (double t : {0x1p-511, rtmax, DBL_MIN, 0x1p1022}) {
    pos.push_back(std::nextafter(t, 0.0));
    pos.push_back(t);
    pos.push_back(std::nextafter(t, inf));
  }
  std::vector<double> g;
  for (double v : pos) {
    g.push_back(v);
    g.push_back(-v);
  }
  g.push_back(nan);
  for (double f : g)
    for (double h : g) compare(f, h);

  Rng rng(1234567);
  for (int i = 0; i < 400000; ++i) compare(wide(rng), wide(rng));
  // Comparable magnitudes at every scale.
  for (int i = 0; i < 400000; ++i) {
    const double sc = std::ldexp(1.0, rng.uniform_int(-1070, 1020));
    compare(rng.normal() * sc, rng.normal() * sc);
  }
  // Around the thresholds of the unscaled branch.
  const double at[] = {0x1p-511, rtmax};
  for (int i = 0; i < 200000; ++i) {
    const double a = at[rng.uniform_int(0, 1)] * (1.0 + (rng.uniform_int(-8, 8)) * DBL_EPSILON);
    const double b = at[rng.uniform_int(0, 1)] * rng.uniform(0.25, 4.0);
    const double sa = rng.uniform_int(0, 1) ? 1.0 : -1.0, sb = rng.uniform_int(0, 1) ? 1.0 : -1.0;
    compare(sa * a, sb * b);
    compare(sb * b, sa * a);
  }

  std::printf("dlartg: %ld pairs; g==0 %ld, f==0 %ld, unscaled %ld, scaled %ld\n", g_cases,
              g_zero_g, g_zero_f, g_unscaled, g_scaled);
  CHECK(g_zero_g > 50 && g_zero_f > 50 && g_unscaled > 10000 && g_scaled > 10000,
        "branch coverage");
  return tu::finish("test_dlartg");
}
