#pragma once
// Multi-GPU and hybrid CPU+GPU batched DGEEV eigenvalues.
//
// Built on the single-GPU public API only (dgeev_eigvals_batched_device plus
// dgeev_eigvals_resident_blocks). Every pointer is a HOST pointer and the calls are
// synchronous, exactly like the single-GPU host-pointer call, with the same arguments
// plus a device list and options.
//
// Scheduling (both calls). The batch is cut into chunks pulled from ONE shared
// atomic counter ("work stealing"): one host thread and one stream per device (and lane), each
// with its own pinned staging buffers and device buffers allocated once per call.
// Chunk size is guided: min(chunk_residents x resident blocks of the device, remaining /
// (2 x devices)), never below a quarter of the resident capacity, so large batches
// move in big chunks and the tail shrinks. The matrices are independent and every
// chunk runs through the same kernel, so the results are BIT-IDENTICAL to the
// single-GPU call whatever the device count, chunking or who ran what. (Under
// `--fmad=false` also bit-identical to lapack_cpp::dgeev_eigvals on the host; the
// hybrid call relies on that.)
//
// The device list may repeat an id: G entries equal to 0 are G "virtual" devices on
// one physical GPU (each with its own thread, stream and buffers). This tests the
// scheduling and measures its overhead; it cannot show multi-GPU speedup.
//
// Hybrid split modes (HybridOptions::split): the default is the work stealing described above; kSplitStatic gives
// the CPU a fixed share of the batch; kSplitProbe measures the CPU and GPU rates online and retires the CPU
// workers when the CPU would not help. All of them give the same bits. See HybridOptions.
//
// Return value: number of matrices with info != 0 (>= 0), or a negative kErr* code
// (kErrCuda, kErrBadArg, kErrSharedMemory; kErrFpEnv from the hybrid call, see HybridOptions). On a negative code info[0..batch) is
// filled with it, no thread is left running and everything is freed; wr/wi/A may be
// partly written. failed_indices() works on info as before.
//
// Threads: the GPU worker threads block in cudaStreamSynchronize (default
// scheduling spins), so each occupies one hardware thread while its GPU is busy.
#include <cstddef>
#include <vector>

#include <cuda_runtime_api.h>
#include "dgeev_eigvals_batched.cuh"

namespace lapack_cpp {
namespace cuda {

struct MultiGpuStats {
  std::vector<long long> device_matrices;  // per entry of the device list
  std::vector<int> device_chunks;
  // Summed over device threads: host staging copies, device calls (copies + kernel + sync), buffer setup.
  double stage_seconds = 0, device_seconds = 0, setup_seconds = 0;
  long long cpu_matrices = 0;  // hybrid only
  int cpu_threads = 0;         // hybrid: CPU worker threads that ran
  // Hybrid with HybridOptions::split != kSplitDynamic (see HybridOptions):
  int split_decision = 0;      // kDecisionDynamic / kDecisionGpuOnly / kDecisionSplit
  double cpu_share = 0;        // kSplitStatic: the requested share; kSplitProbe: the measured r_cpu / (r_cpu + r_gpu) at the decision
  long long probe_matrices = 0;  // kSplitProbe: matrices that had to be done before the decision (0 = not probing)
  double probe_cpu_rate = 0, probe_gpu_rate = 0;  // measured matrices per second of the CPU workers and of the GPU workers
};

// MultiGpuStats::split_decision
constexpr int kDecisionDynamic = 0;  // work stealing over the whole batch (the default, or the probe never reached its decision point)
constexpr int kDecisionGpuOnly = 1;  // static share 0, or the probe retired the CPU workers: the GPUs did the rest alone
constexpr int kDecisionSplit = 2;    // static share > 0, or the probe kept the CPU (dynamic)

struct MultiGpuOptions {
  // Per-chunk single-GPU options: threads_per_block, blocks_per_launch, write_back_a, storage.
  // gpu.stream and gpu.device are ignored (the call makes one stream per device).
  Options gpu;
  // Largest chunk in matrices. 0 = chunk_residents x resident blocks of the device
  // (limited so that a staging buffer stays below max_stage_bytes).
  int chunk = 0;
  int chunk_residents = 3;
  // Host threads (each with its own stream and staging) per device entry. Their device sections are
  // serialised, so while one chunk runs on the GPU the other lane stages its next/previous chunk.
  // 0 = auto: 2 for a device id listed once, 1 for ids listed several times (virtual devices overlap each other).
  int lanes_per_device = 0;
  int chunk_min = 0;  // smallest chunk while the batch lasts; 0 = a quarter of the resident blocks
  std::size_t max_stage_bytes = std::size_t(192) << 20;  // per device, pinned and device copies each
  // Testing: nonzero = chunk sizes are pseudo-random in [1, maximum chunk], seeded by this value.
  unsigned random_chunk_seed = 0;
  // Keep the staging and device buffers (pinned memory costs tens of ms to allocate) for the next call;
  // multigpu_release_buffers() frees them. false = free everything before returning.
  bool keep_buffers = true;
  MultiGpuStats* stats = nullptr;  // optional, filled on return
};

// devices[0..ndev): CUDA ordinals, repeats allowed. devices == nullptr (or ndev <= 0
// with devices == nullptr) = every visible device. kErrBadArg for an id out of range.
int dgeev_eigvals_batched_multigpu(int batch, int n, double* a, int lda, std::ptrdiff_t stride_a,
                                   double* wr, double* wi, std::ptrdiff_t stride_w, int* info,
                                   const int* devices = nullptr, int ndev = 0,
                                   const MultiGpuOptions& opt = MultiGpuOptions());

// Frees the idle buffers kept by calls with keep_buffers (call it before cudaDeviceReset or when done).
void multigpu_release_buffers();

// The CUDA error behind the last kErrCuda returned by these calls (any thread; cudaSuccess if none).
// The single-GPU last_cuda_error() is per thread and does not see the worker threads.
cudaError_t multigpu_last_cuda_error();

// HybridOptions::split
constexpr int kSplitDynamic = 0;
constexpr int kSplitStatic = 1;
constexpr int kSplitProbe = 2;

struct HybridOptions {
  MultiGpuOptions multi;
  // CPU worker threads. 0 = std::thread::hardware_concurrency() - 2 (at least 1);
  // < 0 = none (GPU only, same as the multi-GPU call).
  int cpu_threads = 0;
  // Matrices per CPU grab. 0 = batched_cpu_plan's grain (1 for n >= 32).
  int cpu_grain = 0;

  // How the batch is divided between the CPU workers and the GPUs. Every choice gives BIT-IDENTICAL results
  // (each matrix goes through the same arithmetic on either device); only the time differs.
  //   kSplitDynamic (default)  one counter for all workers: CPU workers and GPU chunks take matrices as they
  //                            become free. Never idle and self-balancing, but a CPU that is slow against the GPU
  //                            (or whose threads take cores and memory bandwidth from the GPU feeder threads)
  //                            can make the call SLOWER than the GPUs alone (measured on an A100 host: 32.0 vs
  //                            31.3 us per matrix at n = 80).
  //   kSplitStatic             the CPU gets the first round(cpu_share * batch) matrices, the GPUs the rest, both
  //                            at once; no stealing in either direction. For experiments and for a known share.
  //   kSplitProbe              dynamic scheduling with an ONLINE throughput probe. All workers start; as soon as
  //                            probe_matrices matrices are done (0 = max(2 x resident blocks of the devices,
  //                            8 x CPU threads), at most batch/2) and the GPUs have completed two chunks, the
  //                            rates are taken over the busy windows of the workers: r_cpu = CPU matrices / time
  //                            since the CPU workers started; r_gpu = matrices of the GPU chunks after the first
  //                            / time between the first and the last completion (buffer setup and the cold first
  //                            chunk are not counted). If r_cpu / (r_cpu + r_gpu) < probe_min_share (default 5%)
  //                            the CPU "would not help": the CPU workers retire (they finish the matrices they
  //                            hold) and the GPUs take everything left, with no CPU threads competing. Otherwise
  //                            the CPU stays and scheduling remains dynamic, so a kept CPU costs nothing against
  //                            kSplitDynamic and a retired CPU removes its interference. The probe matrices are
  //                            results, not overhead; there is no barrier. A batch too small to reach the decision
  //                            point stays dynamic. Rates, share and decision are reported in MultiGpuStats.
  // Without GPUs (devices empty) or with cpu_threads < 0 the split mode is ignored.
  int split = kSplitDynamic;
  double cpu_share = 0.0;          // kSplitStatic: fraction of the batch for the CPU, in [0, 1]
  int probe_matrices = 0;          // kSplitProbe: matrices done before the decision; 0 = automatic
  double probe_min_share = 0.05;   // kSplitProbe: retire the CPU workers below this CPU share, in [0, 1]
  // With CPU workers (cpu_threads >= 0): refuse to run (kErrFpEnv, info filled) when the calling thread has FTZ,
  // DAZ or a rounding mode other than round-to-nearest set (include/lapack_cpp/fpenv.hpp), because the CPU
  // workers' results would then differ from the GPU's. false skips the check.
  bool check_fp_env = true;
};

// Concurrent CPU (batched_cpu.hpp's core on a thread pool) and GPU(s), pulling from one
// counter: GPU threads take guided large chunks, CPU workers take `cpu_grain` matrices.
// `devices == nullptr` = all visible devices (none visible: CPU only); `devices != nullptr
// && ndev == 0` = no GPU (CPU only). A is an input unless gpu.write_back_a (then the
// CPU matrices also hold the Hessenberg form, as the GPU ones do).
int dgeev_eigvals_batched_hybrid(int batch, int n, double* a, int lda, std::ptrdiff_t stride_a,
                                 double* wr, double* wi, std::ptrdiff_t stride_w, int* info,
                                 const int* devices = nullptr, int ndev = 0,
                                 const HybridOptions& opt = HybridOptions());

}  // namespace cuda
}  // namespace lapack_cpp
