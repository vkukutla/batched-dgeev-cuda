// Unit test: lapack_cpp::dlarfx vs the reference DLARFX, bit for bit, for the
// ported orders (0 to 3) on both sides. The whole C array (with leading
// dimension padding and one extra column), v and work are compared. Orders
// above 3 are not ported: the test only checks that nothing is written.
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "fortran_ref.hpp"
#include "lapack_cpp/dlarfx.hpp"
#include "test_util.hpp"

namespace lc = lapack_cpp;
using tu::Rng;

extern "C" void dlarfx_(const char* side, const int* m, const int* n, const double* v,
                        const double* tau, double* c, const int* ldc, double* work,
                        size_t side_len);

namespace {

double value(Rng& rng, int mode) {
  switch (mode) {
    case 0: return rng.normal();
    case 1: {  // sparse, signed zeros, small integers
      const double s[] = {0.0, -0.0, 1.0, -1.0, 2.0, 0.5};
      return s[rng.uniform_int(0, 5)];
    }
    case 2: return rng.normal() * std::ldexp(1.0, rng.uniform_int(-1060, 1000));
    case 3: return rng.normal() * 1e300;
    case 4: return rng.normal() * 1e-308;
    default: {  // occasionally non-finite
      const int r = rng.uniform_int(0, 20);
      if (r == 0) return std::numeric_limits<double>::infinity();
      if (r == 1) return -std::numeric_limits<double>::infinity();
      if (r == 2) return std::numeric_limits<double>::quiet_NaN();
      return rng.normal();
    }
  }
}

long g_cases = 0;

void run(char side, int order, int other, int pad, int mode, int taumode, Rng& rng) {
  const bool left = (side == 'L' || side == 'l');
  const int m = left ? order : other;
  const int n = left ? other : order;
  const int ldc = (m > 0 ? m : 1) + pad;
  std::vector<double> c(static_cast<size_t>(ldc) * (n + 2));
  for (double& e : c) e = value(rng, mode);
  std::vector<double> v(order + 2);
  for (double& e : v) e = value(rng, mode);
  double tau = 0.0;
  switch (taumode) {
    case 0: tau = 0.0; break;
    case 1: tau = -0.0; break;
    case 2: tau = rng.uniform(0.0, 2.0); break;
    default: tau = value(rng, mode); break;
  }
  std::vector<double> work(other + order + 2);
  for (double& e : work) e = rng.normal();

  std::vector<double> c1 = c, c2 = c, w1 = work, w2 = work, v1 = v, v2 = v;
  lc::dlarfx(side, m, n, v1.data(), tau, c1.data(), ldc, w1.data());
  if (order <= 3) {
    ++g_cases;
    dlarfx_(&side, &m, &n, v2.data(), &tau, c2.data(), &ldc, w2.data(), 1);
    const long fd = tu::first_diff(c1.data(), c2.data(), c1.size());
    CHECK(fd < 0, "side=%c m=%d n=%d ldc=%d tau=%a: C differs at %ld", side, m, n, ldc, tau, fd);
    CHECK(tu::bits_equal(v1.data(), v2.data(), v.size()), "v modified");
    CHECK(tu::bits_equal(w1.data(), w2.data(), work.size()), "work differs");
  } else {
    CHECK(tu::bits_equal(c1.data(), c.data(), c.size()), "order %d must be a no-op", order);
    CHECK(tu::bits_equal(w1.data(), work.data(), work.size()), "order %d work", order);
  }
}

}  // namespace

int main() {
  Rng rng(99);
  for (char side : {'L', 'l', 'R', 'r'})
    for (int order = 0; order <= 3; ++order)
      for (int other = 0; other <= 9; ++other)
        for (int pad = 0; pad <= 2; ++pad)
          for (int mode = 0; mode <= 5; ++mode)
            for (int taumode = 0; taumode <= 3; ++taumode)
              for (int rep = 0; rep < 12; ++rep)
                run(side, order, other, pad, mode, taumode, rng);
  for (char side : {'L', 'R'})
    for (int order : {4, 7, 10, 11})
      for (int taumode : {0, 2}) run(side, order, 5, 1, 0, taumode, rng);

  std::printf("dlarfx: %ld compared calls (orders 0..3)\n", g_cases);
  return tu::finish("test_dlarfx");
}
