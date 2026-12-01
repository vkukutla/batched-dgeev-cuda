#pragma once
// Batched DGEEV eigenvalue path on one CUDA GPU, one thread block per matrix;
// the matrix lives in dynamic shared memory or in per-block global scratch.
//
// Host API only: this header needs <cuda_runtime_api.h> and nothing else, so a
// plain C++ (MSVC/gcc) translation unit can include it and link against
// dgeev_eigvals_batched.cu.
//
// Numerics. The kernel runs the C++ core headers (include/lapack_cpp/) with
// the parallel loops split by the FREE index, so every dot product keeps the
// serial order. Compiled with `nvcc --fmad=false` the eigenvalues, `info` and
// every wr/wi entry are BIT-IDENTICAL to lapack_cpp::dgeev_eigvals on the
// host (compiled with -ffp-contract=off). With the default `--fmad=true` the
// compiler contracts a*b+c, so results differ in the last bits.
//
// Per-matrix `info` is dgeev_eigvals's code, unchanged:
//    0   success
//   >0   DLAHQR did not converge within ITMAX = 30*max(10, nh) iterations
//        (the hard limit; the kernel never loops longer). wr/wi hold only the
//        converged eigenvalues info+1..n and 1..ilo-1; the other entries are
//        left as the caller initialised them. The host recomputes these
//        matrices with a vendor dgeev (e.g. vendor_dgeev_one in
//        bench/vendor_eigvals.hpp): get the
//        list with failed_indices().
//   -3   n < 0           -4  A contains NaN or Inf (wr/wi untouched)
//   -5   lda < max(1,n)
// A is an INPUT: unlike the CPU path it is not overwritten, unless
// Options::write_back_a is set (then it holds the Hessenberg form DGEEV
// would leave, bit-identical to the CPU path).
//
// Layout: strided batch, as batched_cpu.hpp. Matrix m is at a + m*stride_a
// (column-major, leading dimension lda), eigenvalues at wr/wi + m*stride_w.
// stride_a >= lda*n and stride_w >= n are the caller's responsibility.
//
// Return value of the batched calls: the number of matrices with info != 0
// (>= 0), or a NEGATIVE whole-call error:
//   kErrSharedMemory  only with Options::storage == kStorageShared: the matrix
//                     exceeds the opt-in shared memory per block (see
//                     dgeev_eigvals_max_n). The default (auto) switches to the
//                     global-memory path instead.
//   kErrCuda          a CUDA runtime call failed; last_cuda_error() has it.
//   kErrBadArg        null pointer or batch/n/stride out of range.
// In all error cases info[0..batch) (when readable) is filled with the code.
//
// Watchdog friendliness: the batch is split into launches that each take a
// fraction of a second; the stream is synchronised after every launch. The
// calls are synchronous.
//
// Build flags. --fmad=true (nvcc's default), --use_fast_math (which implies
// it) and the FP32 options -ftz/-prec-div/-prec-sqrt set no macro that the
// source could test (CUDA 13.4: nvcc --dryrun passes them to cicc as options,
// not as -D), so a wrong kernel build cannot be refused at compile time.
// check_bit_identical_build() below detects it at run time. The host-side
// guards of include/lapack_cpp/config.hpp (-ffast-math, /fp:fast) apply to
// this header as well.
#include <cstddef>
#include <cuda_runtime_api.h>

#if !defined(LAPACK_CPP_ALLOW_INEXACT) && (defined(__FAST_MATH__) || defined(_M_FP_FAST))
#error "lapack_cpp: host compiler in fast-math mode (-ffast-math, /fp:fast); define LAPACK_CPP_ALLOW_INEXACT to build anyway"
#endif

namespace lapack_cpp {
namespace cuda {

constexpr int kErrSharedMemory = -1001;
constexpr int kErrCuda = -1002;
constexpr int kErrBadArg = -1003;
// Hybrid call only (dgeev_eigvals_multigpu.cuh): its CPU workers would run in a non-default host
// floating-point environment (FTZ/DAZ/rounding mode, include/lapack_cpp/fpenv.hpp). The GPU-only calls do no
// host arithmetic and do not check.
constexpr int kErrFpEnv = -1004;

// Options::storage values.
constexpr int kStorageAuto = 0;    // policy: shared for n <= 48, or when the batch is one wave of shared blocks; else global
constexpr int kStorageShared = 1;  // shared only (kErrSharedMemory if it does not fit)
constexpr int kStorageGlobal = 2;  // force the global-memory path (any n; used for tests)

struct Options {
  // Threads per block. 0 = automatic (the measured best for the path and n; 32 to 192);
  // otherwise a multiple of 32 in [32, 1024].
  int threads_per_block = 0;
  // Blocks per kernel launch. 0 = automatic: a whole number of waves of resident blocks (SMs x blocks per SM),
  // at least one wave, sized for ~0.25 s per launch; an explicit value is used as given.
  // (A launch of a wave plus a few blocks runs those few alone after the first wave: 24 percent slower at n = 128.)
  int blocks_per_launch = 0;
  // Copy the reduced Hessenberg matrix back over A (costs a write of n*n).
  bool write_back_a = false;
  // Stream for the calls (they synchronise it).
  cudaStream_t stream = 0;
  // Device ordinal; -1 = the current device.
  int device = -1;
  // Where the block keeps its matrix: kStorageAuto (default), kStorageShared,
  // kStorageGlobal. The global path keeps H, scale and tau in per-block
  // device scratch that the call allocates and frees itself (kErrCuda if the
  // allocation fails); results are bit-identical to the shared path.
  int storage = kStorageAuto;
};

// Dynamic shared memory bytes one block needs for order n (matrix with an odd
// leading dimension to avoid bank conflicts, plus scale[n] and tau[n]).
std::size_t dgeev_eigvals_shared_bytes(int n);

// Per-block global scratch bytes the global path uses for order n.
std::size_t dgeev_eigvals_global_bytes(int n);

// Largest n whose block fits the device's opt-in shared memory (0 on error).
int dgeev_eigvals_max_n(int device = -1);

// Every pointer is a DEVICE pointer (cudaMalloc). info[m] is written per
// matrix. Synchronous. d_a is written only when opt.write_back_a is set (the
// const is cast away then).
int dgeev_eigvals_batched_device(int batch, int n, const double* d_a, int lda,
                                 std::ptrdiff_t stride_a, double* d_wr, double* d_wi,
                                 std::ptrdiff_t stride_w, int* d_info,
                                 const Options& opt = Options());

// Every pointer is a HOST pointer; the call stages chunks through the device.
// Same signature and meaning as lapack_cpp::dgeev_eigvals_batched (CPU) except
// for the trailing Options, so the two are interchangeable in a harness.
// `a` is written only when opt.write_back_a is set.
int dgeev_eigvals_batched(int batch, int n, double* a, int lda, std::ptrdiff_t stride_a,
                          double* wr, double* wi, std::ptrdiff_t stride_w, int* info,
                          const Options& opt = Options());

// Blocks of the kernel that are resident on the device at once for order n (SMs x blocks per SM of
// the path Options::storage selects for a batch of `batch` matrices), or a negative kErr* code. Used by the
// multi-GPU scheduler to size work chunks. *blocks_per_launch (optional) gets the launch size used.
int dgeev_eigvals_resident_blocks(int n, int batch, const Options& opt = Options(), int* blocks_per_launch = nullptr);

// The launch parameters the planner picks for order n and a batch of `batch` matrices (a negative kErr* code
// on failure). storage is kStorageShared or kStorageGlobal (never kStorageAuto): the policy is evaluated for
// `batch`, so a caller that cuts the batch into pieces (dgeev_eigvals_batched_pipelined) fixes the path and the
// launch shape once for the whole batch and passes them back in Options. scratch_bytes is the per-launch
// global scratch (min(batch, blocks_per_launch) blocks) for the global path, 0 for the shared path.
struct KernelPlan {
  int storage = kStorageAuto;
  int threads_per_block = 0;
  int blocks_per_launch = 0;
  int resident_blocks = 0;
  std::size_t scratch_bytes = 0;
};
int dgeev_eigvals_plan(int n, int batch, const Options& opt, KernelPlan* out);

// ENQUEUE-ONLY device call, for callers that overlap kernels with copies on several streams. Pointers are
// DEVICE pointers; nothing is synchronised: the launches are queued on opt.stream and the call returns once
// they are queued (0, or a negative kErrBadArg / kErrSharedMemory / kErrCuda). info is NOT read back and the
// number of failures is not returned; the caller synchronises the stream and reads d_info. d_scratch is
// required by the global path (kErrBadArg if null): at least KernelPlan::scratch_bytes of the same options
// and batch, owned by the caller, and not shared by two calls that can run at the same time. The numbers
// written are those of dgeev_eigvals_batched_device. Argument errors that the synchronous call reports through
// info (n < 0, lda < n) are kErrBadArg here, and n == 0 is kErrBadArg as well.
int dgeev_eigvals_batched_device_async(int batch, int n, const double* d_a, int lda, std::ptrdiff_t stride_a,
                                       double* d_wr, double* d_wi, std::ptrdiff_t stride_w, int* d_info,
                                       double* d_scratch, const Options& opt = Options());

// Ascending indices m with info[m] != 0 into idx (capacity batch). Returns the
// count. Host helper for the "recompute failures with the vendor dgeev" step.
inline int failed_indices(int batch, const int* info, int* idx) {
  int c = 0;
  for (int m = 0; m < batch; ++m)
    if (info[m] != 0) idx[c++] = m;
  return c;
}

// The last CUDA error seen by this library (cudaSuccess if none).
cudaError_t last_cuda_error();

// Run-time self-test of the kernel build (the device counterpart of lapack_cpp::check_bit_identical_build() in
// include/lapack_cpp/selftest.hpp): solves the four built-in matrices of that header on the GPU, through the shared
// and the global-memory path, and compares the bits of wr, wi and info with reference LAPACK; and runs a one-thread
// probe of a*b+c in FP64 in this translation unit. Returns 0 when the kernel is bit-identical to LAPACK, a positive
// combination of the bits below otherwise, or kErrCuda. About 10 ms (mostly the first launch).
constexpr int kBuildDigest = 1;  // the eigenvalues of a self-test matrix differ from reference LAPACK in some bit
constexpr int kBuildFmad = 2;    // the kernel's translation unit contracts FP64 a*b+c (--fmad=true or --use_fast_math)
int check_bit_identical_build(int device = -1);

}  // namespace cuda
}  // namespace lapack_cpp
