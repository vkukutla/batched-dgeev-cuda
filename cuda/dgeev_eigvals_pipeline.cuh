#pragma once
// Double-buffered, multi-stream host interface of the batched dense DGEEV eigenvalue kernel.
//
//   dgeev_eigvals_batched_pipelined  is a drop-in for dgeev_eigvals_batched (same arguments, same results to
//   the last bit) that overlaps host-to-device copies, the kernel and device-to-host copies of successive chunks
//   of the batch.
//
// Why. The plain host-pointer call (dgeev_eigvals_batched) copies a chunk in, runs it, copies it out and
// synchronises, one chunk at a time, from pageable host memory: the copy engines are idle while the kernel
// runs and the SMs are idle while the data moves. This call keeps `depth` chunks in flight, each on its own
// stream with its own PINNED staging buffers and device buffers:
//
//      host:    stage c    stage c+1   unstage c   stage c+2   unstage c+1 ...
//      stream0: H2D c      kernel c    D2H c       ...
//      stream1:            H2D c+1     kernel c+1  D2H c+1 ...
//
// The host copy between the caller's (pageable) arrays and the pinned staging buffers of one chunk runs while
// the GPU works on other chunks. The staging buffers and device buffers are allocated once and kept in a
// per-device pool for the next call (pinned allocation costs tens of milliseconds), see keep_buffers.
//
// Results. Every matrix goes through the same kernel with the same launch parameters as in the single call (the
// storage path, threads per block and launch size are resolved once for the WHOLE batch with
// dgeev_eigvals_plan and then fixed for every chunk), and matrices are independent, so wr, wi, info, the return
// value and (with write_back_a) A are BIT-IDENTICAL to dgeev_eigvals_batched for every chunk size and depth.
// The semantics of info, of the return value (number of matrices with info != 0, or a negative kErr* code),
// of the layout (strided batch) and of the "A is an input unless write_back_a" rule are those of
// dgeev_eigvals_batched (see dgeev_eigvals_batched.cuh). On a negative return info[0..batch) is filled with
// the code; wr/wi/A may be partly written; every stream has been drained and all buffers are released.
// Entries of wr/wi that the kernel does not write (info > 0: the entries outside the converged window) keep the
// values the caller initialised them with, as in the single call.
//
// Ordering. The call is synchronous: when it returns, every output of every matrix has been written. Chunks
// complete in order and their results are copied back to the caller's arrays in chunk order; nothing is
// written outside the n entries of a wr/wi row, info[0..batch) and (write_back_a) the (n-1)*lda+n elements
// each matrix owns in A.
//
// Threads. The call runs on the calling thread (no helper threads) and may be called concurrently from
// several host threads with disjoint output arrays: each call takes its own buffer set from the pool or
// allocates one. Two concurrent calls must not share an output array, and the arrays must not be modified
// by the caller while a call runs. The pool and the error record are protected by mutexes;
// pipeline_last_cuda_error() is process-wide, not per thread.
//
// Options::stream of `gpu` is ignored (the call creates its own non-blocking streams); `gpu.device` selects
// the device (-1 = the current one; the current device is restored on return).
#include <cstddef>
#include <cuda_runtime_api.h>
#include "dgeev_eigvals_batched.cuh"

namespace lapack_cpp {
namespace cuda {

struct PipelineStats {
  int chunks = 0;             // chunks processed
  int chunk = 0;              // matrices per chunk (the last one may be smaller)
  int depth = 0;              // buffer sets / streams used
  double setup_seconds = 0;   // planning and buffer acquisition (large only on the first call or after a size change)
  double stage_seconds = 0;   // host time copying to and from the pinned staging buffers
  double wait_seconds = 0;    // host time blocked in cudaStreamSynchronize (the GPU was the bottleneck)
  double total_seconds = 0;
};

struct PipelineOptions {
  // Per-chunk kernel options: threads_per_block, blocks_per_launch, write_back_a, storage, device
  // (stream is ignored).
  Options gpu;
  // Chunks in flight (buffer sets and streams), 1..8. 1 = no overlap (still pinned staging), 2 = double
  // buffering, 3 = triple (the default: on the desktop RTX 4070 SUPER it was 3-5% faster than 2, because the
  // next chunk's kernel is queued behind the running one and fills its ramp-down).
  int depth = 3;
  // Matrices per chunk. 0 = automatic: chunk_residents waves of resident blocks, but at most
  // ceil(batch / (2 * depth)), at least a quarter of the resident blocks, and limited by max_stage_bytes.
  int chunk = 0;
  // Default 1: on the A100 (n = 32..200, 14,400 matrices, depth 2..4) one resident wave per chunk was never slower than 2 or 4
  // and up to 4 percent faster (n = 80: 25.3 against 26.3 us per matrix); the desktop RTX 4070 SUPER agrees (74.0 against 74.9).
  // A chunk that is a whole number of kernel launches (the library rounds to that) leaves no nearly empty launch behind.
  int chunk_residents = 1;
  // Bytes of A one pinned buffer set holds (the device copy is the same size). Bounds the automatic chunk;
  // an explicit `chunk` larger than that is kErrBadArg.
  std::size_t max_stage_bytes = std::size_t(192) << 20;
  // Keep the buffers for the next call (pipeline_release_buffers frees them); false = free them before returning.
  bool keep_buffers = true;
  PipelineStats* stats = nullptr;  // optional, filled on return (also on error)
};

// Same arguments as dgeev_eigvals_batched, all HOST pointers. Returns the number of matrices with
// info != 0, or a negative kErrCuda / kErrBadArg / kErrSharedMemory.
int dgeev_eigvals_batched_pipelined(int batch, int n, double* a, int lda, std::ptrdiff_t stride_a, double* wr,
                                    double* wi, std::ptrdiff_t stride_w, int* info,
                                    const PipelineOptions& opt = PipelineOptions());

// Frees the idle buffers kept by calls with keep_buffers (call it before cudaDeviceReset).
void pipeline_release_buffers();

// The CUDA error behind the last kErrCuda returned by the pipelined call (any thread; cudaSuccess if none).
cudaError_t pipeline_last_cuda_error();

}  // namespace cuda
}  // namespace lapack_cpp
