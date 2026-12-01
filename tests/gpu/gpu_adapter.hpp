#pragma once
// The one thin adapter between the test harness and the GPU kernel.
//
//   int gputest::gpu_eigvals_batched(batch, n, a, lda, stride_a, wr, wi, stride_w, info)
//
// has the batched CPU signature but takes HOST pointers. The GPU host API
// uploads the batch in launches that each take a fraction of a second and
// synchronises after every one (this GPU drives the user's display and Windows
// resets it after ~2 s of one kernel). `a` is NOT overwritten (the kernel treats it as
// input). Returns the number of matrices with info != 0.
//
// Which kernel runs is chosen at compile time:
//   -DGPU_TEST_FAKE            the CPU core behind this interface (harness proof)
//   -DGPU_TEST_FAKE -DGPU_TEST_FAKE_CORRUPT   same, with deliberate corruption
//   (neither)                the GPU kernel: gpu_eigvals_batched() below is the
//                            ONLY code that touches the GPU API
//
// Header-only; include from one translation unit.
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "lapack_cpp/batched_cpu.hpp"

#ifndef GPU_TEST_FAKE
#include <cuda_runtime.h>
#include "dgeev_eigvals_batched.cuh"
#endif

namespace gputest {

// Matrices per launch. 512 80x80 matrices is a few tens of ms on a consumer
// GPU; far under the Windows display watchdog even for 10x slower kernels.
// Fake backend: matrices per fake launch. Real backend: 0 = the library's own
// automatic split (blocks_per_launch), else passed as blocks_per_launch.
inline int& chunk_matrices() {
#ifdef GPU_TEST_FAKE
  static int c = 512;
#else
  static int c = 0;
#endif
  return c;
}

// Wall-clock-free accounting the bench reads (kernel+copy time per call is
// measured by the caller; this only counts launches).
inline long& launches() {
  static long l = 0;
  return l;
}

#ifdef GPU_TEST_FAKE

inline const char* backend_name() {
#ifdef GPU_TEST_FAKE_CORRUPT
  return "FAKE (CPU core, deliberately corrupted)";
#else
  return "FAKE (CPU core behind the GPU interface)";
#endif
}

inline int gpu_eigvals_batched(int batch, int n, double* a, int lda, std::ptrdiff_t stride_a, double* wr,
                               double* wi, std::ptrdiff_t stride_w, int* info) {
  int bad = 0;
  for (int first = 0; first < batch; first += chunk_matrices()) {
    const int cnt = batch - first < chunk_matrices() ? batch - first : chunk_matrices();
    ++launches();
    bad += lapack_cpp::dgeev_eigvals_batched(cnt, n, a + first * stride_a, lda, stride_a, wr + first * stride_w,
                                             wi + first * stride_w, stride_w, info + first, 0);
  }
#ifdef GPU_TEST_FAKE_CORRUPT
  // Four independent corruptions; the harness must flag every one of them.
  if (batch >= 2 && n >= 3) {
    wr[1 * stride_w + 1] = std::nextafter(wr[1 * stride_w + 1], 1e300);  // 1 ulp in one wr
    if (batch >= 5) wi[4 * stride_w + 0] = -wi[4 * stride_w + 0] + 0.0; // sign of one wi
  }
  if (batch >= 7) info[6] = info[6] == 0 ? 1 : 0;                       // flip one info
  if (batch >= 3 && n >= 2) wr[2 * stride_w + 0] = -wr[2 * stride_w + 0] - 1.0;  // gross error
#endif
  return bad;
}

#else  // real GPU kernel

inline const char* backend_name() { return "CUDA kernel"; }

#define GPU_TEST_CUDA(call)                                                                  \
  do {                                                                                 \
    cudaError_t e_ = (call);                                                           \
    if (e_ != cudaSuccess) {                                                           \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__,  \
                   cudaGetErrorString(e_));                                            \
      std::exit(3);                                                                    \
    }                                                                                  \
  } while (0)

// ---- the only GPU-specific code: the host API (HOST pointers, chunked and
// synchronised per launch by the library, see dgeev_eigvals_batched.cuh) ------
inline int gpu_eigvals_batched(int batch, int n, double* a, int lda, std::ptrdiff_t stride_a, double* wr,
                               double* wi, std::ptrdiff_t stride_w, int* info) {
  lapack_cpp::cuda::Options opt;
  if (chunk_matrices() > 0) opt.blocks_per_launch = chunk_matrices();
  ++launches();
  const int r = lapack_cpp::cuda::dgeev_eigvals_batched(batch, n, a, lda, stride_a, wr, wi, stride_w, info, opt);
  if (r < 0) {
    std::fprintf(stderr, "GPU call failed with %d (cuda error %s)\n", r,
                 cudaGetErrorString(lapack_cpp::cuda::last_cuda_error()));
    std::exit(3);
  }
  return r;
}
// ---------------------------------------------------------------------------

#endif  // GPU_TEST_FAKE

}  // namespace gputest
