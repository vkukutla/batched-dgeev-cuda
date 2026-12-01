// LEGACY copy of the original header; see dpr1_eigvals_ea_legacy.cu.
#pragma once
// Batched eigenvalues of diagonal-plus-rank-one (DPR1) matrices
//
//   M = diag(p) - b c^T / D,   with b_k c_k = r_k,
//
// i.e. the zeros of the secular function
//
//   sigma(z) = D + sum_{k<n} r_k / (z - p_k)
//
// (matrix determinant lemma: det(zI - M) = prod_k (z - p_k) * sigma(z) / D), by
// Ehrlich-Aberth iteration started at the poles [BR14], followed by an a
// posteriori inclusion-disc certificate. One thread block per matrix, one
// thread per root. Matrices that do not converge within the sweep budget, or
// whose certificate fails, are flagged (status != 0) for the dense kernel
// (dgeev_eigvals_batched.cuh).
//
// Input form: p, r are COMPLEX with n entries per matrix; a real matrix in real
// block form lists each conjugate pair explicitly, (p, r) followed by
// (conj p, conj r), so the sum above runs over all n entries.
#include <cuda_runtime_api.h>

namespace lapack_cpp {
namespace cuda {
namespace ea_legacy {

struct Options {
  int max_sweeps = 16;      // total sweep budget per matrix
  int kick_sweep = 4;       // symmetry-breaking kick on still-unconverged roots after this sweep
  double kick_eps = 0.05;
  double real_offset = 0.1; // imaginary offset (x |z0|) for starts at real poles
  double tol = 1e-14;       // per-root stop: |correction| <= tol |z|
  bool certify = true;      // a posteriori inclusion-disc certificate (see below); false = convergence test only
  int threads = 96;         // multiple of 32, >= n
  cudaStream_t stream = 0;
};

// status[m]: 0 = accepted; 1 = not converged / not finite / not distinct; 2 = converged but the
// inclusion-disc certificate failed. status != 0 -> use dgeev for that matrix.
//
// Certificate (opt.certify): with q(z) = sigma(z) prod_k (z - p_k) / D (monic, degree n) and the computed
// roots x_i, q's roots are the eigenvalues of diag(x) - 1 w^T, w_i = q(x_i) / prod_{j != i} (x_i - x_j).
// By Gerschgorin they lie in the discs B(x_i, n |w_i|); if the n discs are pairwise disjoint, each holds
// exactly one root, so the x_i are ALL the zeros and x_i has error <= n |w_i| (returned as bound[m] =
// max_i n |w_i| / |x_i|). |sigma(x_i)| is replaced by |sigma| + (n + 10) eps (|D| + sum |r_k|/|x_i - p_k|)
// to cover its rounding error (p, r are scaled by an exact power of two). Requires D != 0.
// sweeps[m] (optional, may be null): sweeps used. bound (optional, may be null): see above, -1 if
// the matrix was not accepted. All pointers are device pointers; complex numbers
// are interleaved (re, im) doubles, p and r are [batch][n], D is [batch], z (output) is [batch][n].
// Returns cudaSuccess or the launch error.
cudaError_t secular_roots_batched(int batch, int n, const double2* p, const double2* r, const double* D,
                                  double2* z, int* status, int* sweeps, const Options& opt = Options(),
                                  double* bound = nullptr);

}  // namespace ea_legacy
}  // namespace cuda
}  // namespace lapack_cpp
