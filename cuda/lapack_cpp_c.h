/* C binding of the batched eigenvalue library (host-pointer interfaces).
 *
 * Link with the lapack_cpp_cuda library (CUDA runtime required). All arrays are HOST pointers, column-major
 * matrices, real; complex numbers are interleaved (re, im) doubles.
 *
 * Return value of every call: >= 0, the number of matrices with info[m] != 0; < 0, a whole-call error
 *   LCU_ERR_BAD_ARG    -1003  null pointer / argument out of range
 *   LCU_ERR_CUDA       -1002  a CUDA runtime call failed
 *   LCU_ERR_SHARED_MEM -1001  matrix does not fit the shared-memory path (forced shared storage only)
 * info[m] (per matrix): 0 success; > 0 the dense kernel did not converge (retry on the host with LAPACK dgeev);
 * -4 non-finite input; LCU_INFO_EA_REJECTED (-6) the EA kernel flagged the matrix and fallback is off.
 */
#ifndef LAPACK_CPP_C_H
#define LAPACK_CPP_C_H

#include <stddef.h>

/* Symbol export for the shared library used by python/batched_dgeev.py (CMake option BUILD_PYTHON_BINDING).
 * Static builds (the default) define nothing. */
#if defined(_WIN32) && defined(LCU_SHARED)
#ifdef LCU_BUILDING
#define LCU_API __declspec(dllexport)
#else
#define LCU_API __declspec(dllimport)
#endif
#else
#define LCU_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define LCU_ERR_SHARED_MEM (-1001)
#define LCU_ERR_CUDA (-1002)
#define LCU_ERR_BAD_ARG (-1003)
#define LCU_INFO_EA_REJECTED (-6)

/* route[m] of the DPR1 driver */
#define LCU_ROUTE_EA 0       /* accepted by the Ehrlich-Aberth kernel with a valid inclusion certificate */
#define LCU_ROUTE_STATUS1 1  /* EA did not converge / duplicate roots -> dense kernel */
#define LCU_ROUTE_STATUS2 2  /* EA converged but the certificate failed -> dense kernel */
#define LCU_ROUTE_SMALL_D 3  /* |D| < d_tol -> dense kernel */
#define LCU_ROUTE_INVALID 4  /* non-finite p, r, D or D == 0 -> dense kernel on H (info -4 if H is NULL) */
#define LCU_ROUTE_NO_ROUNDING 5 /* the device failed lcu_check_rounding(): nothing is certified -> dense kernel */

typedef struct lcu_dpr1_options {
  int max_sweeps;     /* EA sweep budget (default 16) */
  double tol;         /* EA per-root stop |correction| <= tol |z| (default 1e-14) */
  double d_tol;       /* |D| < d_tol is routed to the dense kernel (default 1e-8) */
  int certify;        /* nonzero (default): inclusion certificate; zero: convergence test only */
  int symmetrize;     /* nonzero (default): conjugate-symmetrise the output of conjugate-closed input */
  int fallback;       /* nonzero (default): flagged matrices are solved by the dense kernel */
} lcu_dpr1_options;

LCU_API lcu_dpr1_options lcu_dpr1_default_options(void);

/* Eigenvalues of n x n DPR1 matrices given by (p, r, D): the zeros of D + sum_k r_k / (z - p_k).
 *   p, r      batch * n complex numbers (2 * n doubles per matrix), conjugate pairs listed explicitly
 *   D         batch real scalars, non-zero
 *   h         NULL, or the equivalent real matrices H = A - b c^T / D (column-major, leading dimension ldh >= n,
 *             matrix m at h + m * stride_h); if NULL the dense fallback builds H from (p, r, D)
 *   wr, wi    eigenvalues in DGEEV layout (a complex pair = two consecutive entries, positive imaginary part
 *             first), matrix m at wr / wi + m * stride_w, stride_w >= n
 *   info      batch ints
 *   route, bound, radius, berr   optional (may be NULL): route code (see above), relative inclusion bound,
 *             absolute inclusion radius per eigenvalue (batch * n), structured backward error; -1 for
 *             matrices solved by the dense kernel
 *   opt       NULL for the defaults */
LCU_API int lcu_dpr1_eigvals_batched(int batch, int n, const double* p, const double* r, const double* D, const double* h,
                             int ldh, ptrdiff_t stride_h, double* wr, double* wi, ptrdiff_t stride_w, int* info,
                             int* route, double* bound, double* radius, double* berr, const lcu_dpr1_options* opt);

/* Dense batched DGEEV (eigenvalues only) on the GPU: A is [lda x n] column-major, matrix m at a + m * stride_a;
 * wr / wi as above. Bit-identical to LAPACK's DGEBAL/DGEHD2/DLAHQR when the library is built with --fmad=false. */
LCU_API int lcu_dgeev_eigvals_batched(int batch, int n, double* a, int lda, ptrdiff_t stride_a, double* wr, double* wi,
                              ptrdiff_t stride_w, int* info);

/* The same call with a double-buffered multi-stream host interface (cuda/dgeev_eigvals_pipeline.cuh): chunks of the
 * batch are staged through pinned buffers and their copies overlap the kernel of other chunks. The results (wr, wi,
 * info, the return value) are bit-identical to lcu_dgeev_eigvals_batched; only the time differs. depth = chunks in
 * flight (1..8, 0 = the default, 3), chunk = matrices per chunk (0 = automatic). The call is synchronous and may be
 * made from several host threads at once on disjoint arrays. lcu_release_buffers frees the pinned and device
 * buffers the pipelined call keeps between calls (call it before cudaDeviceReset or at exit). */
LCU_API int lcu_dgeev_eigvals_batched_pipelined(int batch, int n, double* a, int lda, ptrdiff_t stride_a, double* wr,
                                        double* wi, ptrdiff_t stride_w, int* info, int depth, int chunk);
LCU_API void lcu_release_buffers(void);

/* Run-time self-test of the library build (FMA contraction and the nvcc fast-math options define no macro, so it
 * cannot be refused at compile time). Returns 0 when the dense kernel reproduces reference LAPACK bit for bit on
 * built-in matrices and both kernels were compiled with the validated flags (--fmad=false, no --use_fast_math,
 * -ftz=true, -prec-div=false, -prec-sqrt=false); otherwise a positive combination of the bits below; or
 * LCU_ERR_CUDA. About 10 ms. */
#define LCU_BUILD_DIGEST 1       /* dense kernel: eigenvalues of a self-test matrix differ from reference LAPACK */
#define LCU_BUILD_FMAD 2         /* dense kernel: FP64 a*b+c contracted (--fmad=true or --use_fast_math) */
#define LCU_BUILD_EA_FMAD 4      /* EA kernel: FP64 a*b+c contracted (iteration bits change; the certificate holds) */
#define LCU_BUILD_EA_FTZ32 8     /* EA kernel: FP32 subnormals flushed (-ftz=true) */
#define LCU_BUILD_EA_APPROX32 16 /* EA kernel: FP32 division or square root approximate (-prec-div/-prec-sqrt=false) */
LCU_API int lcu_check_bit_identical_build(void);

/* Self-test of the FP64 directed-rounding intrinsics behind the inclusion certificate, on the current device:
 * 0 if all 1804 operand pairs give the correctly rounded results (subnormal results included), the number of
 * failing pairs otherwise, or LCU_ERR_CUDA. Run by the DPR1 driver at its first certifying call on a device and
 * cached; if it fails the driver certifies nothing and every matrix takes LCU_ROUTE_NO_ROUNDING. */
LCU_API int lcu_check_rounding(void);

#ifdef __cplusplus
}
#endif
#endif
