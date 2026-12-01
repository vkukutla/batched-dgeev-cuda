#pragma once
// CPU batched driver for the DGEEV eigenvalue path (eigenvalues only).
//
// HOST-ONLY. This header uses <thread>, <atomic> and <vector>, which the
// device-compatibility rules (docs/porting-notes.md) forbid in the core, so
// lapack_cpp.hpp deliberately does not include it. Include it directly.
//
// What is here, from the bottom up:
//   batched_cpu_plan      how many threads, and how many matrices per grab
//   parallel_for_dynamic  the std::thread pool with an atomic work counter
//   eigvals_batched_with  the batch loop for ANY per-matrix kernel with the
//                         dgeev_eigvals signature (the CPU benchmark
//                         reuses it to loop vendor dgeev_ through the same pool)
//   dgeev_eigvals_batched the batched entry point (our core, per matrix); refuses
//                         to run in a non-default floating-point environment
//
// Threading model: one matrix per worker, never split a matrix across threads
// (the Francis QR step is a serial chain). Every
// matrix is independent, so the only shared state is the work counter.
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <system_error>
#include <thread>
#include <vector>

#include "config.hpp"
#include "dgeev_eigvals.hpp"
#include "fpenv.hpp"

namespace lapack_cpp {

// ---------------------------------------------------------------------------
// batched_cpu_plan: pick the thread count and the scheduling grain
//
// Fortran: none (host-side scheduling only)
// Refs:    none
//
// num_threads <= 0 means std::thread::hardware_concurrency(). The grain is the
// number of matrices a worker takes per counter grab; it is 1 for every size
// that matters (N >= 32) and grows only for tiny matrices.
// ---------------------------------------------------------------------------
struct BatchedCpuPlan {
  int workers;  // threads that run, including the calling thread (>= 1)
  int grain;    // matrices per atomic grab (>= 1)
};

inline BatchedCpuPlan batched_cpu_plan(int count, int n, int num_threads) {
  long long t = num_threads;
  if (t <= 0) {
    const unsigned hc = std::thread::hardware_concurrency();  // 0 = unknown
    t = hc > 0 ? hc : 1;
  }
  // A grab is one atomic fetch_add (~50 ns idle, ~1 us when 10+ threads fight
  // for the line). One matrix costs about 1.2 ns * N^3 (633 us at N = 80 on the
  // development machine), so grain = 32768 / N^3 keeps each grab to >= ~40 us of work: grain 1
  // for N >= 32, bigger only for tiny matrices where contention would show.
  const long long kGrabWork = 32768;
  long long nn = n > 1 ? n : 1;
  if (nn > 2048) nn = 2048;  // keep nn^3 inside 64 bits; grain is 1 there anyway
  long long grain = kGrabWork / (nn * nn * nn);
  // Dynamic scheduling only balances if each thread makes several grabs, so
  // leave at least ~8 per thread.
  const long long cap = count / (8 * t);
  if (grain > cap) grain = cap;
  if (grain < 1) grain = 1;
  // Never more threads than grabs.
  const long long chunks = (static_cast<long long>(count) + grain - 1) / grain;
  if (t > chunks) t = chunks;
  if (t < 1) t = 1;
  return BatchedCpuPlan{static_cast<int>(t), static_cast<int>(grain)};
}

// ---------------------------------------------------------------------------
// parallel_for_dynamic: run body(worker, item) for item = 0..count-1
//
// Fortran: none (host-side scheduling only)
// Refs:    none
//
// Dynamic scheduling: each worker repeatedly grabs the next `grain` items from
// an atomic counter, because the cost per matrix varies (balancing sweeps and
// QR iterations differ) and a static split would leave threads idle at the
// end. `worker` is in [0, workers) and unique per running thread, so callers
// can index per-thread state with it. Worker 0 is the calling thread: with
// workers == 1 nothing is spawned, so single-thread timings carry no thread
// start-up cost.
//
// body must not throw on a spawned thread (std::terminate). If it throws on
// the calling thread the pool is drained and joined before the exception
// propagates.
// ---------------------------------------------------------------------------
template <class Body>
inline void parallel_for_dynamic(int count, int workers, int grain, Body&& body) {
  if (count <= 0) return;
  if (workers < 1) workers = 1;
  if (grain < 1) grain = 1;

  // long long so first + grain cannot overflow int near INT_MAX items.
  std::atomic<long long> next(0);
  auto run = [&](int worker) {
    for (;;) {
      // Relaxed is enough: the counter only hands out indices. The data each
      // index touches is disjoint, and thread::join below publishes it.
      const long long first = next.fetch_add(grain, std::memory_order_relaxed);
      if (first >= count) break;
      const long long last = std::min<long long>(first + grain, count);
      for (long long item = first; item < last; ++item) {
        body(worker, static_cast<int>(item));
      }
    }
  };

  std::vector<std::thread> pool;
  if (workers > 1) {
    pool.reserve(static_cast<std::size_t>(workers - 1));
    for (int w = 1; w < workers; ++w) {
      try {
        pool.emplace_back(run, w);
      } catch (const std::system_error&) {
        break;  // out of threads: the ones already running drain the counter
      }
    }
  }
  try {
    run(0);
  } catch (...) {
    next.store(count, std::memory_order_relaxed);  // tell the others to stop
    for (auto& t : pool) t.join();
    throw;
  }
  for (auto& t : pool) t.join();
}

// ---------------------------------------------------------------------------
// eigvals_batched_with: the batch loop around any per-matrix kernel
//
// Fortran: none (host-side scheduling only)
// Refs:    none
//
// kernel(n, a, lda, wr, wi, work) -> info has exactly the signature of
// dgeev_eigvals, so vendor dgeev_ wrappers plug in unchanged.
// work_doubles is the workspace the kernel needs; every worker gets its own
// slice, so the hot loop never allocates.
//
// Layout (strided batch, as in cuBLAS/MAGMA): matrix m is at a + m*stride_a
// with leading dimension lda, its eigenvalues at wr + m*stride_w and
// wi + m*stride_w. The caller must make the matrices disjoint (stride_a >=
// lda*n, stride_w >= n); that is not checked, because overlapping output would
// be a data race, not a recoverable error. A is overwritten, as in DGEEV.
//
// Returns the number of matrices with info != 0; info[0..batch) says which.
// ---------------------------------------------------------------------------
template <class Kernel>
inline int eigvals_batched_with(Kernel&& kernel, int work_doubles, int batch, int n,
                                double* a, int lda, std::ptrdiff_t stride_a, double* wr,
                                double* wi, std::ptrdiff_t stride_w, int* info,
                                int num_threads = 0) {
  if (batch <= 0) return 0;
  const BatchedCpuPlan plan = batched_cpu_plan(batch, n, num_threads);

  // One allocation for all workers, made on the calling thread BEFORE any
  // thread starts, so a bad_alloc propagates cleanly. Each worker's slice is
  // rounded up to a multiple of 8 doubles (one 64-byte cache line) so two
  // workers' workspaces never share a line.
  const std::size_t line = 8;
  const std::size_t need = static_cast<std::size_t>(work_doubles > 0 ? work_doubles : 1);
  const std::size_t slice = (need + line - 1) / line * line;
  std::vector<double> work(slice * static_cast<std::size_t>(plan.workers));

  parallel_for_dynamic(batch, plan.workers, plan.grain, [&](int worker, int m) {
    const std::ptrdiff_t mm = m;  // widen before the multiply: strides are ptrdiff_t
    info[m] = kernel(n, a + mm * stride_a, lda, wr + mm * stride_w, wi + mm * stride_w,
                     work.data() + static_cast<std::size_t>(worker) * slice);
  });

  int failed = 0;
  for (int m = 0; m < batch; ++m) failed += (info[m] != 0);
  return failed;
}

// ---------------------------------------------------------------------------
// dgeev_eigvals_batched: eigenvalues of `batch` real n x n matrices on the CPU
//
// Fortran: none (host-side scheduling only; per matrix see dgeev_eigvals)
// Refs:    none
//
// info[m] is dgeev_eigvals's code for matrix m (0 ok, >0 DLAHQR did not
// converge, -4 non-finite input, ...); the return value counts the nonzero
// ones. Failures are NOT rescued here, because the core cannot link a vendor
// LAPACK (deviation 3 in docs/porting-notes.md): callers scan info and
// recompute those few with vendor dgeev, as vendor_eigvals_batched does. num_threads = 0 means
// hardware concurrency. Per-matrix results are independent of num_threads
// (each matrix runs start to finish on one thread).
//
// Floating-point environment (fpenv.hpp): unless check_fp_env is false, a call
// made with FTZ, DAZ or a rounding mode other than round-to-nearest set on the
// calling thread computes nothing, fills info[0..batch) with kErrFpEnv and
// returns kErrFpEnv (< 0), because its results would not be those of LAPACK.
//
// alg selects the eigenvalue iteration (HqrAlgorithm, dgeev_eigvals.hpp).
// kDlahqr (default) is DLAHQR at every order; kDlaqr0 follows reference DGEEV
// (multishift above n = 75), bit for bit up to n = kMaxMultishiftN, above which
// every info[m] is kUnsupportedOrder and nothing is computed.
// ---------------------------------------------------------------------------
inline int dgeev_eigvals_batched(int batch, int n, double* a, int lda,
                                 std::ptrdiff_t stride_a, double* wr, double* wi,
                                 std::ptrdiff_t stride_w, int* info, int num_threads = 0,
                                 bool check_fp_env = true,
                                 HqrAlgorithm alg = HqrAlgorithm::kDlahqr) {
  if (batch <= 0) return 0;
  if (check_fp_env && fp_environment_status() != 0) {
    for (int m = 0; m < batch; ++m) info[m] = kErrFpEnv;
    return kErrFpEnv;
  }
  if (alg == HqrAlgorithm::kDlaqr0) {
    return eigvals_batched_with(
        [](int n_, double* a_, int lda_, double* wr_, double* wi_, double* work_) {
          return dgeev_eigvals_alg<HqrAlgorithm::kDlaqr0>(n_, a_, lda_, wr_, wi_, work_);
        },
        dgeev_eigvals_workspace(n, alg), batch, n, a, lda, stride_a, wr, wi, stride_w, info,
        num_threads);
  }
  return eigvals_batched_with(
      [](int n_, double* a_, int lda_, double* wr_, double* wi_, double* work_) {
        return dgeev_eigvals(n_, a_, lda_, wr_, wi_, work_);
      },
      dgeev_eigvals_workspace(n), batch, n, a, lda, stride_a, wr, wi, stride_w, info,
      num_threads);
}

}  // namespace lapack_cpp
