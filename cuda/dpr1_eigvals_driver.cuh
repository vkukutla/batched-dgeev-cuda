#pragma once
// Driver: batched eigenvalues of DPR1 matrices = Ehrlich-Aberth + certificate (dpr1_eigvals_ea.cuh), with
// the dense DGEEV kernel (dgeev_eigvals_batched.cuh) as automatic fallback. One call returns the eigenvalues
// of every matrix in DGEEV's (wr, wi) layout.
//
// A matrix is the DPR1 matrix with explicit complex data (p, r, D): n entries p_k, r_k (conjugate pairs listed
// explicitly), D real, eigenvalues = zeros of D + sum_k r_k / (z - p_k)  (see dpr1_eigvals_ea.cuh).
// Optionally the caller also supplies the equivalent REAL n x n matrix H = A - b c^T / D (real block form, the
// input of the dense kernel); if H is null the driver builds it from (p, r, D) for the matrices that need it
// (valid when (p, r) is exactly conjugate closed and D is finite and non-zero).
//
// Routing, per matrix:
//   route 0  accepted by EA with a valid certificate (when opt.ea.certify)  -> info 0
//   route 1  EA status 1: not converged / duplicate roots                  -> dense kernel on H
//   route 2  EA status 2: converged but the certificate failed             -> dense kernel on H
//   route 3  |D| < opt.d_tol (secular representation near-singular)        -> dense kernel on H
//   route 4  non-finite p, r or D, or D == 0                               -> dense kernel on H
//            (if H is null: nothing to solve, info = -4, wr/wi unspecified)
//   route 5  the device failed ea::rounding_selftest(), so no certificate  -> dense kernel on H
//            can be trusted (every finite matrix of the call; opt.ea.certify only)
// The self-test of the rounding intrinsics runs at the first certifying call on each device (about 1 ms) and its
// result is kept for the process; rounding_selftest_state() reports it.
// opt.fallback == false: flagged matrices are not solved, info = kInfoEaRejected, wr/wi unspecified.
//
// Error convention (unified with the dense kernel, same constants):
//   return value >= 0: number of matrices with info != 0; negative: whole-call error
//       kErrBadArg       null pointer / batch, n, stride out of range
//       kErrCuda         a CUDA call failed (the cudaError_t of the failing call is last_cuda_error())
//       kErrSharedMemory propagated from the dense kernel
//   info[m] per matrix, exactly the dense kernel's codes plus one:
//        0    success (route 0, or a dense solve that converged)
//       >0    the dense kernel did not converge (DLAHQR), as dgeev_eigvals_batched: host retry with a vendor dgeev
//       -4    non-finite input (H, or (p, r, D) when H is null / D == 0 without H)
//       kInfoEaRejected (-6)  opt.fallback == false and EA flagged the matrix
//   The EA kernel's cudaError_t is mapped as: cudaErrorInvalidValue -> kErrBadArg, any other -> kErrCuda.
//
// Output: wr/wi (DGEEV layout: a complex pair is two consecutive entries, positive imaginary part first;
// for EA-accepted matrices the pair has bit-identical real parts and exactly opposite imaginary parts and
// real zeros have wi == +0; dense-routed matrices keep DGEEV's own layout). Optional per-matrix outputs:
//   route[m]            as above
//   bound[m]            EA relative inclusion bound max_i R_i/|x_i| (-1 for dense-routed matrices)
//   radius[m*n + i]     EA absolute inclusion radius of wr/wi entry i (-1 for dense-routed matrices)
//   berr[m]             structured backward error, an estimate and not certified (see dpr1_eigvals_ea.cuh), -1 if dense-routed
#include <cstddef>
#include <cuda_runtime_api.h>

#include "dgeev_eigvals_batched.cuh"
#include "dpr1_eigvals_ea.cuh"

namespace lapack_cpp {
namespace cuda {
namespace dpr1 {

constexpr int kInfoEaRejected = -6;

constexpr int kRouteEa = 0;
constexpr int kRouteStatus1 = 1;
constexpr int kRouteStatus2 = 2;
constexpr int kRouteSmallD = 3;
constexpr int kRouteInvalid = 4;
constexpr int kRouteNoRounding = 5;

// Result of ea::rounding_selftest() on the current device, run on first use and then cached: 0 = passed,
// > 0 = number of operand pairs with a wrong result (the driver then certifies nothing), -1 = CUDA error.
int rounding_selftest_state();
// Test hook: a value >= 0 replaces the result on every device until reset with a negative value.
void rounding_selftest_override(int mismatches);

struct DriverOptions {
  ea::Options ea;          // EA kernel options (certify should stay true: it is what makes acceptance safe)
  lapack_cpp::cuda::Options dense;  // dense kernel options
  double d_tol = 1e-8;     // |D| < d_tol goes to the dense kernel (relaxed vector fitting discards |d~| < 1e-8)
  bool fallback = true;    // false: do not run the dense kernel, report kInfoEaRejected
  cudaStream_t stream = 0; // overrides ea.stream and dense.stream
};

// All pointers are DEVICE pointers. p, r: [batch][n] double2; D: [batch]; h: nullable, matrix m at
// h + m*stride_h (column-major, leading dimension ldh >= n); wr, wi: matrix m at + m*stride_w (stride_w >= n);
// info: [batch]; route, bound, berr: nullable [batch]; radius: nullable [batch][n]. Synchronous.
int dpr1_eigvals_batched_device(int batch, int n, const double2* p, const double2* r, const double* D,
                                const double* h, int ldh, std::ptrdiff_t stride_h, double* wr, double* wi,
                                std::ptrdiff_t stride_w, int* info, int* route = nullptr, double* bound = nullptr,
                                double* radius = nullptr, double* berr = nullptr,
                                const DriverOptions& opt = DriverOptions());

// All pointers are HOST pointers (complex numbers as interleaved (re, im) doubles: p and r have 2*n doubles
// per matrix, matrix m at p + 2*n*m); the call stages chunks through the device. Same arguments as above.
int dpr1_eigvals_batched(int batch, int n, const double* p, const double* r, const double* D, const double* h,
                         int ldh, std::ptrdiff_t stride_h, double* wr, double* wi, std::ptrdiff_t stride_w,
                         int* info, int* route = nullptr, double* bound = nullptr, double* radius = nullptr,
                         double* berr = nullptr, const DriverOptions& opt = DriverOptions());

}  // namespace dpr1
}  // namespace cuda
}  // namespace lapack_cpp
