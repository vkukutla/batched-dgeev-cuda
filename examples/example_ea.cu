// example_ea.cu: eigenvalues of diagonal-plus-rank-one (DPR1) matrices with the library driver.
//
// Each matrix is given by poles p_k, residues r_k and a real scalar D: its eigenvalues are the zeros of
// sigma(z) = D + sum_k r_k / (z - p_k). Here every matrix has 3 complex-conjugate pole pairs and 1 real pole
// (n = 7), the structure of a relaxed-vector-fitting relocation matrix A - b c^T / d.
//
// One call does everything: the Ehrlich-Aberth kernel solves all matrices and certifies each result; matrices it
// cannot certify (not converged, certificate failed, |D| < d_tol, non-finite data) are solved by the dense DGEEV
// kernel, which gets the real matrix H = A - b c^T / D built by the library from (p, r, D) (pass H yourself if you
// have it). The eigenvalues come back in DGEEV's (wr, wi) layout: a complex pair is two consecutive entries, the
// one with the positive imaginary part first; real zeros of certified matrices have wi == +0.
//
// Build (the dense kernel and the EA kernel are separate translation units; the driver ties them together):
//   nvcc -std=c++17 -O2 -arch=sm_80 --fmad=false -Iinclude -Icuda examples/example_ea.cu \
//        cuda/dpr1_eigvals_driver.cu cuda/dpr1_eigvals_ea.cu cuda/dgeev_eigvals_batched.cu -o example_ea
// or: cmake --build build --target example_ea
#include <cmath>
#include <cstdio>
#include <vector>

#include "dpr1_eigvals_driver.cuh"

namespace dpr1 = lapack_cpp::cuda::dpr1;

int main() {
  const int batch = 1000, npair = 3, n = 2 * npair + 1;
  // Host pointers. p and r hold 2*n doubles per matrix: (re, im) interleaved, conjugate pairs listed explicitly.
  std::vector<double> p(2 * n * batch), r(2 * n * batch), D(batch, 1.0);
  for (int m = 0; m < batch; ++m) {
    double* pm = &p[2 * n * m];
    double* rm = &r[2 * n * m];
    for (int k = 0; k < npair; ++k) {
      const double pre = -0.05 * (k + 1), pim = (k + 1) * (1.0 + 0.001 * m);
      const double rre = 0.3 + 0.1 * k, rim = 0.2 - 0.05 * m / batch;
      pm[4 * k] = pre;      pm[4 * k + 1] = pim;   rm[4 * k] = rre;      rm[4 * k + 1] = rim;
      pm[4 * k + 2] = pre;  pm[4 * k + 3] = -pim;  rm[4 * k + 2] = rre;  rm[4 * k + 3] = -rim;
    }
    pm[2 * (n - 1)] = -0.5;  pm[2 * (n - 1) + 1] = 0.0;  // the real pole
    rm[2 * (n - 1)] = 0.1;   rm[2 * (n - 1) + 1] = 0.0;
  }
  // Make two matrices unsuitable on purpose, to show the fallback: D = 1e-12 (< d_tol = 1e-8, the vector-fitting
  // guard) and D = 0 (a DPR1 matrix does not exist; the library reports info = -4).
  D[10] = 1e-12;
  D[20] = 0.0;

  std::vector<double> wr(n * batch), wi(n * batch), bound(batch), radius(n * batch), berr(batch);
  std::vector<int> info(batch), route(batch);
  const int failed = dpr1::dpr1_eigvals_batched(batch, n, p.data(), r.data(), D.data(),
                                                /*h=*/nullptr, /*ldh=*/n, /*stride_h=*/0, wr.data(), wi.data(),
                                                /*stride_w=*/n, info.data(), route.data(), bound.data(),
                                                radius.data(), berr.data());
  if (failed < 0) {
    std::printf("whole-call error %d\n", failed);  // kErrBadArg, kErrCuda, kErrSharedMemory
    return 1;
  }
  int count[5] = {0, 0, 0, 0, 0};
  for (int m = 0; m < batch; ++m) ++count[route[m]];
  std::printf("%d matrices: %d certified by Ehrlich-Aberth (route 0), %d dense: status 1: %d, status 2: %d, "
              "small |D|: %d, invalid: %d; %d with info != 0\n",
              batch, count[0], batch - count[0], count[1], count[2], count[3], count[4], failed);
  std::printf("matrix 0: relative inclusion bound %.1e, structured backward error %.1e\n", bound[0], berr[0]);
  for (int k = 0; k < n; ++k)
    std::printf("  lambda_%d = %+.15f %+.15fi   (absolute radius %.1e)\n", k, wr[k], wi[k], radius[k]);
  std::printf("matrix 10 (|D| = 1e-12): route %d, info %d\n", route[10], info[10]);
  std::printf("matrix 20 (D = 0):       route %d, info %d\n", route[20], info[20]);
  return 0;
}
