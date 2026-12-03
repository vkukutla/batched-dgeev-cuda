// Boundary test of the reflector fast path of the GPU kernel (reflector_fast in cuda/dgeev_eigvals_batched.cu;
// Proposition "larfg" of the paper) against the CPU port's dlarfg, which is bit-identical to the Fortran DLARFG
// (tests/unit/test_dlarfg.cpp).
//
// The fast path is taken when alpha is finite and every |x_j| lies in [t_sml, t_big] = [2^-511, 2^486], the
// range in which DNRM2 uses its medium accumulator only. The test enumerates vectors (alpha, x_1[, x_2]) of
// length 2 and 3 whose entries sit on, one unit in the last place below and one above each threshold, in the
// middle of the range, and outside it (zero, subnormal, near underflow and overflow), with three mantissas, and
// alpha zero, signed, small, large and comparable with the norm of x. Every output (beta, the scaled entries of
// x, tau) must have the bits of the port. The count of vectors inside and outside the fast-path domain is printed.
//
// Build: scripts/build.ps1 reflector (the kernel with -DLAPACK_CPP_TEST_REFLECTOR --fmad=false, host /fp:strict).
#if defined(_MSC_VER) && !defined(__clang__)
#define __attribute__(x)
#endif
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "lapack_cpp/dlarfg.hpp"

namespace lapack_cpp {
namespace cuda {
int test_reflector_fast(int count, const double* v_in, const int* nr, double* out);
}
}  // namespace lapack_cpp

int main() {
  const double tsml = 0x1p-511, tbig = 0x1p486;
  std::vector<double> xs;
  for (double m : {1.0, 1.0 + 0x1p-52, 1.7320508075688772}) {
    for (double b : {tsml, tbig}) {
      xs.push_back(b * m);
      if (m == 1.0) {
        xs.push_back(std::nextafter(b, 0.0));
        xs.push_back(std::nextafter(b, INFINITY));
      }
    }
    for (double e : {0x1p-300, 0x1p-1, 0x1p300, 0x1p-510, 0x1p485, 0x1p-512, 0x1p487, 0x1p-1000, 0x1p1000, 0x1p-1060})
      xs.push_back(e * m);
  }
  xs.push_back(0.0);
  const std::size_t nmag = xs.size();
  for (std::size_t i = 0; i < nmag; ++i) xs.push_back(-xs[i]);

  std::vector<double> vin;
  std::vector<int> nrs;
  long inside = 0, outside = 0;
  auto in_range = [&](double v) { return std::fabs(v) >= tsml && std::fabs(v) <= tbig; };
  auto alphas_for = [&](double xnorm_scale) {
    std::vector<double> a = {0.0, -0.0, 1.0, -1.0, 0x1p-600, -0x1p600, 0x1p-1070, 0x1p1000, tsml, -tbig};
    for (double f : {1.0, -1.0, 0.5, 3.0, 0x1p-30, -0x1p30}) a.push_back(f * xnorm_scale);
    return a;
  };
  for (std::size_t i = 0; i < xs.size(); ++i) {
    // length 2
    for (double al : alphas_for(xs[i])) {
      if (!std::isfinite(al)) continue;
      vin.insert(vin.end(), {al, xs[i], 0.0});
      nrs.push_back(2);
      (in_range(xs[i]) ? inside : outside) += 1;
    }
    // length 3: the second entry over the positive magnitudes (the signs of x_2 are covered by x_1's)
    for (std::size_t j = 0; j < nmag; ++j) {
      for (double al : alphas_for(std::fabs(xs[i]) > std::fabs(xs[j]) ? xs[i] : xs[j])) {
        if (!std::isfinite(al)) continue;
        vin.insert(vin.end(), {al, xs[i], xs[j]});
        nrs.push_back(3);
        (in_range(xs[i]) && in_range(xs[j]) ? inside : outside) += 1;
      }
    }
  }
  const int count = static_cast<int>(nrs.size());
  std::vector<double> out(static_cast<std::size_t>(count) * 4);
  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || lapack_cpp::cuda::test_reflector_fast(count, vin.data(), nrs.data(), out.data()) != 0) {
    std::printf("CUDA error\n");
    return 3;
  }
  long bad = 0, bad_inside = 0;
  for (int c = 0; c < count; ++c) {
    double alpha = vin[3 * c], x[2] = {vin[3 * c + 1], vin[3 * c + 2]}, tau = 0.0;
    lapack_cpp::dlarfg(nrs[c], alpha, x, 1, tau);
    const double ref[4] = {alpha, x[0], nrs[c] == 3 ? x[1] : 0.0, tau};
    bool same = true;
    for (int k = 0; k < 4; ++k) {
      const double g = out[4 * static_cast<std::size_t>(c) + k];
      if (std::memcmp(&g, &ref[k], 8) != 0 && !(g != g && ref[k] != ref[k])) same = false;
    }
    if (!same) {
      const bool ins = in_range(vin[3 * c + 1]) && (nrs[c] == 2 || in_range(vin[3 * c + 2]));
      if (bad < 5)
        std::printf("MISMATCH nr=%d alpha=%a x=(%a, %a): gpu (%a %a %a %a) port (%a %a %a %a)\n", nrs[c], vin[3 * c], vin[3 * c + 1],
                    vin[3 * c + 2], out[4 * c], out[4 * c + 1], out[4 * c + 2], out[4 * c + 3], ref[0], ref[1], ref[2], ref[3]);
      ++bad;
      bad_inside += ins;
    }
  }
  std::printf("test_reflector_fast on %s: %d vectors (%ld in the fast-path domain, %ld outside), %ld differ from the port (%ld in the domain) -> %s\n",
              prop.name, count, inside, outside, bad, bad_inside, bad == 0 ? "PASS" : "FAIL");
  return bad == 0 ? 0 : 1;
}
