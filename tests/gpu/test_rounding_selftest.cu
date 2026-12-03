// Self-test of the FP64 rounding intrinsics behind the inclusion certificate (cuda/dpr1_eigvals_ea.cuh,
// rounding_selftest) and its negative controls.
//
// Built once normally and once for each value 1..4 of LAPACK_CPP_TEST_BREAK_ROUNDING, which corrupts the results of
// the probe kernel the way a device with wrong rounding would (see k_rounding_probe in cuda/dpr1_eigvals_ea.cu):
//   1  "round up" of sums and products rounds to nearest      2  subnormal results flushed to zero
//   3  directed division and square root round to nearest     4  one result of 1804 off by one unit in the last place
// The normal build must report 0 mismatching operand pairs and the others a positive number.
//
//   test_rounding_selftest            exit 0 if the result is as expected for this build
// Build: scripts/build.ps1 rounding (five executables); log in results/fpenv/rounding_selftest.txt.
#include <cstdio>

#include <cuda_runtime.h>

#include "dpr1_eigvals_ea.cuh"

#ifndef LAPACK_CPP_TEST_BREAK_ROUNDING
#define LAPACK_CPP_TEST_BREAK_ROUNDING 0
#endif

int main() {
  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
    std::printf("no CUDA device\n");
    return 3;
  }
  const int r = lapack_cpp::cuda::ea::rounding_selftest();
  const bool want_pass = LAPACK_CPP_TEST_BREAK_ROUNDING == 0;
  const bool ok = want_pass ? r == 0 : r > 0;
  std::printf("rounding_selftest on %s (compute capability %d.%d), probe corruption %d: %d mismatching operand pairs -> %s\n",
              prop.name, prop.major, prop.minor, LAPACK_CPP_TEST_BREAK_ROUNDING, r,
              ok ? (want_pass ? "PASS" : "PASS (detected)") : "FAIL");
  return ok ? 0 : 1;
}
