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
// Ehrlich-Aberth iteration started at the poles [BR14], followed by a RIGOROUS
// a posteriori inclusion certificate (directed-rounding interval arithmetic, see
// below). One thread block per matrix, one thread per root. Matrices that do not
// converge within the sweep budget, or whose certificate fails, are flagged
// (status != 0) for the dense kernel (dgeev_eigvals_batched.cuh); the driver in
// dpr1_eigvals_driver.cuh does that routing.
//
// Input form: p, r are COMPLEX with n entries per matrix; a real matrix in real
// block form lists each conjugate pair explicitly, (p, r) followed by
// (conj p, conj r) (in any order), so the sum above runs over all n entries.
//
// Conjugate symmetry. If the input is exactly conjugate-closed (every non-real
// (p_k, r_k) has an exact partner (conj p_k, conj r_k) with the same
// multiplicity; real p_k have real r_k; D real -- then q below is a REAL
// polynomial) the output is exactly conjugate-closed too and laid out as DGEEV
// does: a complex pair occupies two consecutive entries, positive imaginary part
// first, with bit-identical real parts and exactly opposite imaginary parts; a
// real zero has imaginary part exactly +0. After the iteration converged the set
// of n approximations is symmetrised (each root is matched with the approximation
// nearest to its mirror image; matched pairs are averaged; a root nearer to the real
// axis than to any mirror partner is snapped to the real axis), and the certificate
// is evaluated on the symmetrised set. A real zero is thus certified by a disc
// centred on the real axis: q has real coefficients, so a disc symmetric about the
// real axis that contains exactly one root of q contains a real one. For input that
// is not conjugate-closed (or opt.symmetrize == false) no symmetrisation is done and
// the output is the plain complex set in the order of the starting points.
//
// Build flags. The certificate's own arithmetic is rounding-explicit FP64 intrinsics (__dadd_rn/_ru/_rd,
// __dmul_rn/_ru/_rd, ...) and exact operations; nvcc never contracts the intrinsics and no FP32 option touches
// FP64, so its bounds hold under any flags. The iteration itself uses plain operators: --fmad=true changes its bits (not its validity). The
// validated build is --fmad=false without -ftz=true, -prec-div=false, -prec-sqrt=false or --use_fast_math. nvcc
// sets no macro for any of these (CUDA 13.4), so build_flags() below measures them at run time.
#include <cstddef>
#include <cuda_runtime_api.h>

#if !defined(LAPACK_CPP_ALLOW_INEXACT) && (defined(__FAST_MATH__) || defined(_M_FP_FAST))
#error "lapack_cpp: host compiler in fast-math mode (-ffast-math, /fp:fast); define LAPACK_CPP_ALLOW_INEXACT to build anyway"
#endif

namespace lapack_cpp {
namespace cuda {
namespace ea {

struct Options {
  int max_sweeps = 16;      // total sweep budget per matrix
  int kick_sweep = 4;       // symmetry-breaking kick on still-unconverged roots after this sweep
  double kick_eps = 0.05;
  double real_offset = 0.1; // imaginary offset (x |z0|) for starts at real poles
  double tol = 1e-14;       // per-root stop: |correction| <= tol |z|
  // Per-root backward-error stop (MPSolve-style): the root also stops when, in two consecutive sweeps,
  //   |sigma(z)|_1 <= bw_factor * u * (|D| + sum_k |r_k| / |z - p_k|)_1,   u = 2^-53,
  // i.e. sigma(z) is at the rounding-noise floor of its own evaluation. This replaces the purely relative
  // stop for zeros near 0 (a relative step test can never be met by a root of tiny modulus). It is a
  // stopping heuristic only; correctness never depends on it (the certificate is a posteriori).
  // 0 disables it.
  double bw_factor = 8.0;
  // Only used when certify == false: two roots closer than distinct_tol * |z| count as one (status 1).
  // With certify == true distinctness is established by the disjoint discs themselves, so any pair of
  // different computed roots is allowed; exactly equal roots are status 1.
  double distinct_tol = 1e-9;
  bool certify = true;      // a posteriori inclusion-disc certificate (see below); false = convergence test only
  bool symmetrize = true;   // conjugate-symmetrise the output when the input is conjugate-closed
  int threads = 96;         // multiple of 32, >= n
  cudaStream_t stream = 0;
};

// Per-matrix status.
constexpr int kStatusAccepted = 0;     // converged (and, with certify, certified)
constexpr int kStatusNotConverged = 1; // not converged / not finite / duplicate roots / D == 0 or non-finite
                                       // input / scaling not exact / symmetrisation failed
constexpr int kStatusCertificate = 2;  // converged but the inclusion certificate failed
// status != 0 -> use the dense kernel for that matrix.
//
// Certificate (opt.certify). q(z) = sigma(z) prod_k (z - p_k) / D is monic of degree n (so D != 0 is
// required: D == 0 is status 1 whether or not certify is set), and for ANY n pairwise distinct numbers
// x_i,  q(z) = det(zI - diag(x) + 1 w^T),  w_i = q(x_i) / prod_{j != i} (x_i - x_j).
//
// THEOREM (inclusion). Let x_1..x_n be distinct complex numbers, none a pole, and R_i >= n |w_i|. If the
// closed discs B(x_i, R_i) are pairwise disjoint, then each contains exactly one zero of q (counted with
// multiplicity), so the x_i are an inclusion of ALL n zeros with |x_i - zero_i| <= R_i. If moreover q is real
// and the set {x_i} is closed under conjugation with x_i real for every disc centred on the real axis, that
// zero is real.
// Proof sketch: diag(x) - 1 w^T has characteristic polynomial q. Its i-th column has diagonal entry
// x_i - w_i and off-diagonal entries -w_i, so the Gerschgorin disc of column i lies in B(x_i, n |w_i|).
// Gerschgorin's theorem [Varga]: a union of m discs that is disjoint from the others contains exactly m
// eigenvalues. With pairwise disjoint discs, m = 1 for each. A real q has the zero set closed under
// conjugation; if the disc is symmetric about the real axis, its unique zero equals its conjugate.
//
// The hypotheses are decided in floating point WITHOUT any rounding assumption:
//  * the inputs are scaled by an exact power of two (checked: (v*2^-e)*2^e == v for every p, r);
//  * sigma(x_i) is evaluated with round-to-nearest operations in the order of the code, and its
//    rounding error is bounded by a running error bound:
//       |sigma_hat - sigma| <= u (10 T + A) + (8n + 32) 2^-1074,
//    T = sum_k (|re t_k| + |im t_k|), A = sum over the n additions of |s_k|_1 (all accumulated with
//    upward rounding, __dadd_ru), t_k = fl(r_k * fl(1/(x_i - p_k))); the constant 10 covers the relative
//    error 8u of each t_k (complex subtraction u, norm squared 2u, reciprocal u, two products u,
//    complex product 2*sqrt(2)u), and each addition contributes exactly one rounding error <= u |s_k|;
//    the last term covers underflow in the products (|x_i - p_k|^2 is checked to lie in [2^-960, 2^960]);
//  * |sigma(x_i)| is bounded above by |sigma_hat|_2 (upward rounded) + that error;
//  * prod_k |x_i - p_k|^2 is bounded ABOVE and prod_{j != i} |x_i - x_j|^2 BELOW with directed rounding
//    (the component differences are interval-bounded with __dsub_rd/__dsub_ru; the products are carried
//    as mantissa * 2^exponent, no logarithms, no overflow);
//  * R_i = n * |sigma|_up * sqrt(prod_up / prod_lo) / |D| is rounded up at each step, and the disjointness
//    test dist_lo(x_i, x_j)^2 > (R_i + R_j)^2 is evaluated with dist_lo rounded down and R_i + R_j and the
//    square rounded up. There is NO safety factor; the former n * 1.000001 is gone.
// Everything in the certificate is therefore a mathematical upper bound on the exact quantity for the
// double inputs p, r, D and the double outputs x (the outputs are exactly the numbers certified).
//
// Outputs (struct Outputs): all except status may be null.
//  z        interleaved (re, im), [batch][n]; wr / wi: the same as two real arrays, matrix m at m*wstride (DGEEV-like)
//  status   see above
//  sweeps   sweeps used
//  bound    max_i R_i / |x_i|, rounded up (-1 if status != 0, 0 without certify). This is the relative
//           bound of the inclusion discs; it is a RELATIVE ERROR GUARANTEE (|x_i - zero_i| <= bound |x_i|)
//           for every root, in the sense that the absolute radius R_i <= bound |x_i|; it is meaningful
//           (< 1) only if every disc excludes the origin. Roots very near 0 have large bound.
//  radius   absolute inclusion radii R_i in the units of the INPUT, [batch][n], in the output order
//           (-1 for all entries if status != 0, 0 without certify)
//  berr     structured backward error (an ESTIMATE: its lower bound of the denominator is not proved): max_i eta_i, eta_i ~ |sigma(x_i)| / sum_k |r_k/(x_i-p_k)|
//           -- x_i is an exact zero of D + sum_k r_k (1 + delta_k) / (z - p_k) with |delta_k| <= eta_i.
//           Rounded up (and conservative by at most sqrt(2)); it includes the evaluation error of sigma, so
//           it is >= about (n+10) u * (|D| + sum|t_k|) / sum|t_k|.  (-1 if status != 0, 0 without certify)
struct Outputs {
  double2* z = nullptr;
  double* wr = nullptr;
  double* wi = nullptr;
  std::ptrdiff_t wstride = 0;  // matrix stride of wr / wi; 0 = n
  int* status = nullptr;  // required
  int* sweeps = nullptr;
  double* bound = nullptr;
  double* radius = nullptr;
  double* berr = nullptr;
};

// All pointers are device pointers; p and r are [batch][n] interleaved (re, im), D is [batch].
// Returns cudaSuccess or the launch error (cudaErrorInvalidValue for bad arguments).
cudaError_t secular_zeros_batched(int batch, int n, const double2* p, const double2* r, const double* D,
                                  const Outputs& out, const Options& opt = Options());

// Certificate only: the n approximations z_in[m][0..n) (device, interleaved) are NOT iterated; they are
// symmetrised (if the input is conjugate closed and opt.symmetrize) and certified exactly as the output of
// secular_zeros_batched would be. status 0 = certified, 1 = invalid input (non-finite, D == 0, duplicates,
// symmetrisation failed), 2 = the discs are not disjoint (certificate failed). Used to test the certificate
// on deliberately perturbed approximations, and by callers that obtain roots elsewhere.
cudaError_t secular_certify_batched(int batch, int n, const double2* p, const double2* r, const double* D,
                                    const double2* z_in, const Outputs& out, const Options& opt = Options());

// Original interface: z (output) is [batch][n]; sweeps and bound optional. Same as secular_zeros_batched
// with Outputs{z, nullptr, nullptr, status, sweeps, bound}.
cudaError_t secular_roots_batched(int batch, int n, const double2* p, const double2* r, const double* D,
                                  double2* z, int* status, int* sweeps, const Options& opt = Options(),
                                  double* bound = nullptr);

// Floating-point flags this translation unit (dpr1_eigvals_ea.cu) was compiled with, measured by a one-block
// probe kernel: 0 for the validated build, otherwise a combination of the bits below; -1 if the probe could not
// run (a CUDA error). lcu_check_bit_identical_build (lapack_cpp_c.h) reports them next to the dense kernel's.
constexpr int kFlagFmad = 1;      // FP64 a*b+c contracted into an FMA (--fmad=true, nvcc's default; --use_fast_math)
constexpr int kFlagFtz32 = 2;     // FP32 subnormals flushed to zero (-ftz=true; --use_fast_math)
constexpr int kFlagApprox32 = 4;  // FP32 division or square root not correctly rounded (-prec-div=false,
                                  // -prec-sqrt=false; --use_fast_math)
int build_flags();

// Self-test of the FP64 rounding intrinsics the certificate is built from (__dadd, __dsub, __dmul in the modes
// rn/ru/rd, __ddiv_rn/_ru, __drcp_rn, __dsqrt_rn/_ru/_rd) on the current device. A probe kernel evaluates them on
// 1804 fixed operand pairs and the host derives the correctly rounded results in round-to-nearest from error-free
// transformations (TwoSum, std::fma residuals), without changing its rounding mode. The pairs include sums and
// products with subnormal results, so a device that flushes them to zero fails. Returns the number of pairs with a
// wrong result (0 = pass), or -1 if the probe could not run. This tests the hypothesis "the directed-rounding
// intrinsics are correctly rounded" of the certificate on a finite operand set; it does not prove it.
// The DPR1 driver (dpr1_eigvals_driver.cuh) runs it once per device and certifies nothing if it fails;
// secular_zeros_batched and secular_certify_batched do not run it.
int rounding_selftest();

}  // namespace ea
}  // namespace cuda
}  // namespace lapack_cpp
