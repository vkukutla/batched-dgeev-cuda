// Multi-GPU and hybrid CPU+GPU batched DGEEV eigenvalues. See the header.
// Build together with dgeev_eigvals_batched.cu: nvcc -std=c++17 -arch=sm_89 --fmad=false -I../include dgeev_eigvals_multigpu.cu dgeev_eigvals_batched.cu
// Host code only (std::thread); the kernel stays in dgeev_eigvals_batched.cu.
#include "dgeev_eigvals_multigpu.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>

#include "../include/lapack_cpp/batched_cpu.hpp"
#include "../include/lapack_cpp/dgeev_eigvals.hpp"

namespace lapack_cpp {
namespace cuda {
namespace {

std::uint64_t mix64(std::uint64_t z) {
  z += 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

// A half-open range of matrices [beg, end) claimed through an atomic counter.
struct Range {
  long long beg = 0, end = 0;
  std::atomic<long long> next{0};
  void reset(long long b, long long e) {
    beg = b;
    end = e;
    next.store(b);
  }
};

// State shared by all worker threads of one call.
struct Shared {
  int batch = 0, n = 0, lda = 0;
  double* a = nullptr;
  std::ptrdiff_t stride_a = 0, stride_w = 0;
  double* wr = nullptr;
  double* wi = nullptr;
  int* info = nullptr;
  const MultiGpuOptions* opt = nullptr;
  std::atomic<int> err{0};
  int ngpu = 1;               // work consumers sharing the counter (device threads, +1 if CPU workers run): guided chunk formula
  std::size_t a_elems = 0;    // compact per-matrix stride on staging and device
  std::size_t a_row = 0;      // elements one matrix really owns
  // Online throughput probe (HybridOptions::split == kSplitProbe); see probe_decide().
  bool probe = false;
  long long probe_target = 0;           // matrices that must be done before the decision
  double probe_min_share = 0;
  std::atomic<long long> done_cpu{0}, done_gpu{0};
  std::atomic<int> probe_state{0};      // 0 measuring, 1 CPU kept, 2 CPU workers retired
  std::mutex probe_mu;
  double cpu_t0 = 0;                    // CPU workers start
  int gpu_events = 0;                   // GPU chunk completions seen
  double gpu_t_first = 0, gpu_t_last = 0;
  long long gpu_n_first = 0, gpu_n_total = 0;
  double probe_cpu_rate = 0, probe_gpu_rate = 0;
  void set_err(int code) {
    int z = 0;
    err.compare_exchange_strong(z, code);
  }
};

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::mutex g_err_mutex;
cudaError_t g_mg_cuda_err = cudaSuccess;

int cuda_fail(Shared& sh, cudaError_t e) {
  {
    std::lock_guard<std::mutex> lk(g_err_mutex);
    g_mg_cuda_err = e;
  }
  sh.set_err(kErrCuda);
  return kErrCuda;
}

// Per-device scheduling constants.
struct DevPlan {
  int dev = 0;
  int minc = 1, maxc = 1, cap = 1, bpl = 1;  // chunk limits and staging capacity (matrices)
  int resident = 1;                          // resident blocks of the device (probe sizing)
};

// Take the next chunk [first, first+cnt) from the shared counter; cnt == 0 when empty.
// size_of(remaining) decides the chunk size under the CAS, so it is consistent with the
// remaining work at the moment of the grab.
template <class SizeOf>
bool grab(Range& rg, SizeOf&& size_of, long long& first, int& cnt) {
  long long cur = rg.next.load(std::memory_order_relaxed);
  for (;;) {
    if (cur >= rg.end) return false;
    long long sz = size_of(rg.end - cur);
    if (sz < 1) sz = 1;
    if (cur + sz > rg.end) sz = rg.end - cur;
    if (rg.next.compare_exchange_weak(cur, cur + sz, std::memory_order_relaxed)) {
      first = cur;
      cnt = static_cast<int>(sz);
      return true;
    }
  }
}

long long gpu_chunk_size(const Shared& sh, const DevPlan& dp, long long first_unclaimed_rem, long long position) {
  const MultiGpuOptions& o = *sh.opt;
  long long sz;
  if (o.random_chunk_seed != 0) {
    const std::uint64_t h = mix64(o.random_chunk_seed * 0x100000001b3ull + static_cast<std::uint64_t>(position));
    sz = 1 + static_cast<long long>(h % static_cast<std::uint64_t>(dp.maxc));
  } else {
    sz = sh.ngpu > 1 ? first_unclaimed_rem / (2ll * sh.ngpu) : dp.maxc;  // a lone consumer gains nothing from a shrinking tail
    sz = std::min<long long>(std::max<long long>(sz, dp.minc), dp.maxc);
    if (sz >= dp.bpl) sz = sz / dp.bpl * dp.bpl;  // whole kernel launches: a partial last launch costs a full latency
  }
  return std::min<long long>(sz, dp.cap);
}

struct GpuStats {
  long long matrices = 0;
  int chunks = 0;
  double stage_s = 0, device_s = 0, setup_s = 0;  // host staging copies, device call (copies + kernel + sync), buffer setup
  double win0 = 0, win1 = 0;                      // wall-clock window of the last phase: after buffer setup .. last chunk done
};
struct CpuStats {
  long long done = 0;
  double win0 = 0, win1 = 0;  // wall-clock window of the last phase
};

// The probe decision, taken by whichever worker first sees `probe_target` matrices done and at least two GPU chunk
// completions. Rates are matrices per second over the workers' own busy windows while BOTH sides were running:
//   CPU: done_cpu / (now - cpu_t0)      GPU: (matrices of all chunks after the first) / (last - first completion),
// which leaves out buffer setup and the cold first chunk of the GPUs and the chunk that is still in flight.
// share = r_cpu / (r_cpu + r_gpu); share < probe_min_share: the CPU workers retire (they finish the matrices they
// hold and take no more), the GPUs take everything that is left. Otherwise the CPU stays and scheduling remains
// dynamic. If the batch is too small to reach the decision point nothing changes: it stays dynamic.
void probe_decide(Shared& sh) {
  if (sh.probe_state.load(std::memory_order_acquire) != 0) return;
  if (sh.done_cpu.load() + sh.done_gpu.load() < sh.probe_target) return;
  std::lock_guard<std::mutex> lk(sh.probe_mu);
  if (sh.probe_state.load() != 0 || sh.gpu_events < 2 || sh.gpu_t_last <= sh.gpu_t_first) return;
  const double now = now_s();
  const double gr = static_cast<double>(sh.gpu_n_total - sh.gpu_n_first) / (sh.gpu_t_last - sh.gpu_t_first);
  const double cr = now > sh.cpu_t0 ? static_cast<double>(sh.done_cpu.load()) / (now - sh.cpu_t0) : 0.0;
  sh.probe_gpu_rate = gr;
  sh.probe_cpu_rate = cr;
  const double share = (cr + gr) > 0 ? cr / (cr + gr) : 0.0;
  sh.probe_state.store(share < sh.probe_min_share ? 2 : 1, std::memory_order_release);
}

void probe_gpu_chunk(Shared& sh, int cnt) {
  sh.done_gpu.fetch_add(cnt);
  if (sh.probe_state.load(std::memory_order_acquire) == 0) {
    {
      std::lock_guard<std::mutex> lk(sh.probe_mu);
      const double t = now_s();
      if (sh.gpu_events == 0) {
        sh.gpu_t_first = t;
        sh.gpu_n_first = cnt;
      }
      sh.gpu_t_last = t;
      sh.gpu_n_total += cnt;
      ++sh.gpu_events;
    }
    probe_decide(sh);
  }
}

// Staging and device buffers of one worker lane. Kept in a pool between calls (MultiGpuOptions::keep_buffers),
// because cudaMallocHost of ~100 MB costs tens of milliseconds: a per-call cost that would dominate small batches.
struct StageBuf {
  int dev = -1;
  double *sa = nullptr, *swr = nullptr, *swi = nullptr, *da = nullptr, *dwr = nullptr, *dwi = nullptr;
  int *sinfo = nullptr, *dinfo = nullptr;
  std::size_t a_cap = 0, w_cap = 0, i_cap = 0;  // capacities in elements
  cudaStream_t stream = nullptr;
};

std::mutex g_pool_mutex;
std::vector<StageBuf> g_pool;  // idle buffers

// Free one buffer set (the caller has made buf.dev current).
void free_buf(StageBuf& b) {
  if (b.stream) cudaStreamSynchronize(b.stream);
  cudaFree(b.da);
  cudaFree(b.dwr);
  cudaFree(b.dwi);
  cudaFree(b.dinfo);
  cudaFreeHost(b.sa);
  cudaFreeHost(b.swr);
  cudaFreeHost(b.swi);
  cudaFreeHost(b.sinfo);
  if (b.stream) cudaStreamDestroy(b.stream);
  b = StageBuf();
}

// Get a buffer set on `dev` (current) with at least the given capacities: a pooled one, else a new one.
cudaError_t acquire_buf(int dev, std::size_t a_el, std::size_t w_el, std::size_t i_el, StageBuf& out) {
  std::vector<StageBuf> stale;
  {
    std::lock_guard<std::mutex> lk(g_pool_mutex);
    std::size_t best = g_pool.size();
    for (std::size_t k = 0; k < g_pool.size(); ++k)
      if (g_pool[k].dev == dev && g_pool[k].a_cap >= a_el && g_pool[k].w_cap >= w_el && g_pool[k].i_cap >= i_el &&
          (best == g_pool.size() || g_pool[k].a_cap < g_pool[best].a_cap))
        best = k;
    if (best != g_pool.size()) {
      out = g_pool[best];
      g_pool.erase(g_pool.begin() + best);
      return cudaSuccess;
    }
    // None fits: the idle too-small ones of this device are dropped rather than left to pile up.
    for (std::size_t k = 0; k < g_pool.size();)
      if (g_pool[k].dev == dev) {
        stale.push_back(g_pool[k]);
        g_pool.erase(g_pool.begin() + k);
      } else {
        ++k;
      }
  }
  for (StageBuf& b : stale) free_buf(b);
  StageBuf b;
  b.dev = dev;
  b.a_cap = a_el;
  b.w_cap = w_el;
  b.i_cap = i_el;
  cudaError_t e = cudaStreamCreateWithFlags(&b.stream, cudaStreamNonBlocking);
  if (e == cudaSuccess) e = cudaMallocHost(&b.sa, a_el * sizeof(double));
  if (e == cudaSuccess) e = cudaMallocHost(&b.swr, w_el * sizeof(double));
  if (e == cudaSuccess) e = cudaMallocHost(&b.swi, w_el * sizeof(double));
  if (e == cudaSuccess) e = cudaMallocHost(&b.sinfo, i_el * sizeof(int));
  if (e == cudaSuccess) e = cudaMalloc(&b.da, a_el * sizeof(double));
  if (e == cudaSuccess) e = cudaMalloc(&b.dwr, w_el * sizeof(double));
  if (e == cudaSuccess) e = cudaMalloc(&b.dwi, w_el * sizeof(double));
  if (e == cudaSuccess) e = cudaMalloc(&b.dinfo, i_el * sizeof(int));
  if (e != cudaSuccess) {
    free_buf(b);
    return e;
  }
  out = b;
  return cudaSuccess;
}

// One device worker: buffers acquired once, chunks pulled until the batch or an error ends it.
void gpu_worker(Shared& sh, Range& rg, const DevPlan& dp, GpuStats& st, std::mutex& devlock) {
  StageBuf buf;
  bool have_buf = false;
  try {
    const double t_setup0 = now_s();
    const MultiGpuOptions& mo = *sh.opt;
    const int n = sh.n, lda = sh.lda;
    cudaError_t e = cudaSetDevice(dp.dev);
    const std::size_t cap = static_cast<std::size_t>(dp.cap);
    if (e == cudaSuccess) e = acquire_buf(dp.dev, sh.a_elems * cap, static_cast<std::size_t>(n) * cap, cap, buf);
    if (e != cudaSuccess) {
      cuda_fail(sh, e);
      return;
    }
    have_buf = true;
    double *sa = buf.sa, *swr = buf.swr, *swi = buf.swi, *da = buf.da, *dwr = buf.dwr, *dwi = buf.dwi;
    int *sinfo = buf.sinfo, *dinfo = buf.dinfo;
    cudaStream_t stream = buf.stream;
    st.setup_s += now_s() - t_setup0;
    st.win0 = st.win1 = now_s();
    Options o = mo.gpu;
    o.stream = stream;
    o.device = dp.dev;
    const std::size_t nbytes = static_cast<std::size_t>(n) * sizeof(double);
    long long first;
    int cnt;
    while (sh.err.load(std::memory_order_relaxed) == 0 &&
           grab(rg, [&](long long rem) { return gpu_chunk_size(sh, dp, rem, rg.end - rem); }, first, cnt)) {
      double t0 = now_s();
      for (int m = 0; m < cnt; ++m) {
        const std::ptrdiff_t g = static_cast<std::ptrdiff_t>(first) + m;
        std::memcpy(sa + sh.a_elems * m, sh.a + g * sh.stride_a, sh.a_row * sizeof(double));
        std::memcpy(swr + static_cast<std::size_t>(n) * m, sh.wr + g * sh.stride_w, nbytes);
        std::memcpy(swi + static_cast<std::size_t>(n) * m, sh.wi + g * sh.stride_w, nbytes);
      }
      const std::size_t a_used = sh.a_elems * (cnt - 1) + sh.a_row;
      st.stage_s += now_s() - t0;
      // One chunk at a time on a device entry; the other lane stages meanwhile (copy/compute overlap).
      std::unique_lock<std::mutex> dev_lk(devlock);
      if (sh.err.load(std::memory_order_relaxed) != 0) break;
      t0 = now_s();
      e = cudaMemcpyAsync(da, sa, a_used * sizeof(double), cudaMemcpyHostToDevice, stream);
      if (e == cudaSuccess)
        e = cudaMemcpyAsync(dwr, swr, static_cast<std::size_t>(n) * cnt * sizeof(double), cudaMemcpyHostToDevice, stream);
      if (e == cudaSuccess)
        e = cudaMemcpyAsync(dwi, swi, static_cast<std::size_t>(n) * cnt * sizeof(double), cudaMemcpyHostToDevice, stream);
      if (e != cudaSuccess) {
        cuda_fail(sh, e);
        break;
      }
      const int r = dgeev_eigvals_batched_device(cnt, n, da, lda, static_cast<std::ptrdiff_t>(sh.a_elems), dwr, dwi, n,
                                                 dinfo, o);
      if (r < 0) {
        if (r == kErrCuda) {
          std::lock_guard<std::mutex> lk(g_err_mutex);
          g_mg_cuda_err = last_cuda_error();
        }
        sh.set_err(r);
        break;
      }
      e = cudaMemcpyAsync(swr, dwr, static_cast<std::size_t>(n) * cnt * sizeof(double), cudaMemcpyDeviceToHost, stream);
      if (e == cudaSuccess)
        e = cudaMemcpyAsync(swi, dwi, static_cast<std::size_t>(n) * cnt * sizeof(double), cudaMemcpyDeviceToHost, stream);
      if (e == cudaSuccess && o.write_back_a)
        e = cudaMemcpyAsync(sa, da, a_used * sizeof(double), cudaMemcpyDeviceToHost, stream);
      if (e == cudaSuccess) e = cudaMemcpyAsync(sinfo, dinfo, sizeof(int) * cnt, cudaMemcpyDeviceToHost, stream);
      if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
      if (e != cudaSuccess) {
        cuda_fail(sh, e);
        break;
      }
      st.device_s += now_s() - t0;
      dev_lk.unlock();
      t0 = now_s();
      for (int m = 0; m < cnt; ++m) {
        const std::ptrdiff_t g = static_cast<std::ptrdiff_t>(first) + m;
        std::memcpy(sh.wr + g * sh.stride_w, swr + static_cast<std::size_t>(n) * m, nbytes);
        std::memcpy(sh.wi + g * sh.stride_w, swi + static_cast<std::size_t>(n) * m, nbytes);
        if (o.write_back_a) std::memcpy(sh.a + g * sh.stride_a, sa + sh.a_elems * m, sh.a_row * sizeof(double));
        sh.info[g] = sinfo[m];
      }
      st.stage_s += now_s() - t0;
      st.matrices += cnt;
      ++st.chunks;
      st.win1 = now_s();
      if (sh.probe) probe_gpu_chunk(sh, cnt);
    }
  } catch (...) {
    sh.set_err(kErrCuda);
  }
  if (have_buf) {
    cudaSetDevice(dp.dev);
    if (cudaStreamSynchronize(buf.stream) == cudaSuccess && sh.err.load() == 0 && sh.opt->keep_buffers) {
      std::lock_guard<std::mutex> lk(g_pool_mutex);
      g_pool.push_back(buf);
    } else {
      free_buf(buf);
    }
  }
}

// One CPU worker: matrix by matrix from the same counter. A is kept an input (a copy is
// run) unless write_back_a.
void cpu_worker(Shared& sh, Range& rg, int grain, CpuStats& cs) {
  cs.win0 = cs.win1 = now_s();
  try {
    const int n = sh.n;
    std::vector<double> work(static_cast<std::size_t>(lapack_cpp::dgeev_eigvals_workspace(n)) + 8);
    const bool in_place = sh.opt->gpu.write_back_a;
    std::vector<double> copy(in_place ? 0 : sh.a_elems);
    long long first;
    int cnt;
    while (sh.err.load(std::memory_order_relaxed) == 0 && sh.probe_state.load(std::memory_order_acquire) != 2 &&
           grab(rg, [&](long long) { return static_cast<long long>(grain); }, first, cnt)) {
      for (int m = 0; m < cnt; ++m) {
        const std::ptrdiff_t g = static_cast<std::ptrdiff_t>(first) + m;
        double* am = sh.a + g * sh.stride_a;
        if (!in_place) {
          std::memcpy(copy.data(), am, sh.a_row * sizeof(double));
          am = copy.data();
        }
        sh.info[g] = lapack_cpp::dgeev_eigvals(n, am, sh.lda, sh.wr + g * sh.stride_w, sh.wi + g * sh.stride_w, work.data());
      }
      cs.done += cnt;
      cs.win1 = now_s();
      if (sh.probe) {
        sh.done_cpu.fetch_add(cnt);
        probe_decide(sh);
      }
    }
  } catch (...) {
    sh.set_err(kErrCuda);
  }
}

int fill_info(int batch, int* info, int v) {
  for (int m = 0; m < batch; ++m) info[m] = v;
  return v;
}

// Common driver. cpu_threads < 0: no CPU workers. devs may be empty (CPU only).
int run(int batch, int n, double* a, int lda, std::ptrdiff_t stride_a, double* wr, double* wi,
        std::ptrdiff_t stride_w, int* info, const int* devices, int ndev, const MultiGpuOptions& mo,
        int cpu_threads, int cpu_grain, bool hybrid, const HybridOptions* ho = nullptr) {
  if (batch < 0 || !info) return kErrBadArg;
  if (batch == 0) return 0;
  if (n < 0 || lda < (n > 1 ? n : 1)) {
    fill_info(batch, info, n < 0 ? -3 : -5);
    return batch;
  }
  if (n == 0) {
    fill_info(batch, info, 0);
    return 0;
  }
  if (!a || !wr || !wi) return fill_info(batch, info, kErrBadArg);
  if (mo.gpu.threads_per_block != 0 &&
      (mo.gpu.threads_per_block < 32 || mo.gpu.threads_per_block > 1024 || mo.gpu.threads_per_block % 32 != 0))
    return fill_info(batch, info, kErrBadArg);
  if (mo.chunk < 0 || mo.chunk_residents < 1 || mo.lanes_per_device < 0 || mo.lanes_per_device > 8) return fill_info(batch, info, kErrBadArg);
  const int split = ho ? ho->split : kSplitDynamic;
  if (split < kSplitDynamic || split > kSplitProbe) return fill_info(batch, info, kErrBadArg);
  if (ho && (ho->cpu_share < 0.0 || ho->cpu_share > 1.0 || ho->probe_matrices < 0 || ho->probe_min_share < 0.0 ||
             ho->probe_min_share > 1.0))
    return fill_info(batch, info, kErrBadArg);
  // The CPU workers compute on the host: same floating-point environment check as the CPU batched driver.
  if (hybrid && cpu_threads >= 0 && (!ho || ho->check_fp_env) && lapack_cpp::fp_environment_status() != 0)
    return fill_info(batch, info, kErrFpEnv);

  // Device list.
  int visible = 0;
  cudaError_t ce = cudaGetDeviceCount(&visible);
  if (ce != cudaSuccess) {
    visible = 0;
    cudaGetLastError();
    if (!hybrid) {
      std::lock_guard<std::mutex> lk(g_err_mutex);
      g_mg_cuda_err = ce;
      return fill_info(batch, info, kErrCuda);
    }
  }
  std::vector<int> devs;
  if (devices == nullptr) {
    for (int d = 0; d < visible; ++d) devs.push_back(d);
  } else {
    for (int i = 0; i < ndev; ++i) {
      if (devices[i] < 0 || devices[i] >= visible) return fill_info(batch, info, kErrBadArg);
      devs.push_back(devices[i]);
    }
  }
  if (devs.empty() && !(hybrid && cpu_threads >= 0))
    return fill_info(batch, info, devices == nullptr ? kErrCuda : kErrBadArg);

  Shared sh;
  sh.batch = batch;
  sh.n = n;
  sh.lda = lda;
  sh.a = a;
  sh.stride_a = stride_a;
  sh.stride_w = stride_w;
  sh.wr = wr;
  sh.wi = wi;
  sh.info = info;
  sh.opt = &mo;
  sh.ngpu = static_cast<int>(devs.size()) + ((hybrid && cpu_threads >= 0) ? 1 : 0);
  if (sh.ngpu < 1) sh.ngpu = 1;
  sh.a_elems = static_cast<std::size_t>(lda) * n;
  sh.a_row = (static_cast<std::size_t>(n) - 1) * lda + n;

  // Per-device plans (resident capacity from the single-GPU planner, on the calling thread).
  std::vector<DevPlan> plans(devs.size());
  int cur_dev = 0;
  cudaGetDevice(&cur_dev);
  for (std::size_t i = 0; i < devs.size(); ++i) {
    DevPlan& dp = plans[i];
    dp.dev = devs[i];
    // Reuse the plan of an earlier entry for the same device.
    bool reused = false;
    for (std::size_t k = 0; k < i && !reused; ++k)
      if (devs[k] == devs[i]) {
        dp = plans[k];
        reused = true;
      }
    if (reused) continue;
    if (cudaSetDevice(dp.dev) != cudaSuccess) {
      cudaSetDevice(cur_dev);
      return fill_info(batch, info, kErrCuda);
    }
    Options po = mo.gpu;
    po.device = dp.dev;
    int bpl = 1;
    const int R = dgeev_eigvals_resident_blocks(n, batch, po, &bpl);
    dp.bpl = std::max(1, bpl);
    dp.resident = std::max(1, R);
    if (R < 1) {
      cudaSetDevice(cur_dev);
      if (R == kErrCuda) {
        std::lock_guard<std::mutex> lk(g_err_mutex);
        g_mg_cuda_err = last_cuda_error();
      }
      return fill_info(batch, info, R < 0 ? R : kErrBadArg);
    }
    long long maxc = mo.chunk > 0 ? mo.chunk : static_cast<long long>(mo.chunk_residents) * R;
    const long long mem_cap = std::max<long long>(1, static_cast<long long>(mo.max_stage_bytes / (sh.a_elems * sizeof(double))));
    if (mo.chunk <= 0) {
      maxc = std::min(maxc, mem_cap);
      if (maxc >= dp.bpl) maxc = maxc / dp.bpl * dp.bpl;
    }
    maxc = std::max<long long>(1, std::min<long long>(maxc, batch));
    dp.maxc = static_cast<int>(maxc);
    dp.minc = static_cast<int>(std::max<long long>(1, std::min<long long>(maxc, mo.chunk_min > 0 ? mo.chunk_min : R / 4)));
    long long cap = maxc;
    if (mo.random_chunk_seed == 0) {
      const long long guided = sh.ngpu > 1 ? (static_cast<long long>(batch) + 2ll * sh.ngpu - 1) / (2ll * sh.ngpu) : maxc;
      cap = std::min<long long>(cap, std::max<long long>(guided, dp.minc));
    }
    dp.cap = static_cast<int>(std::max<long long>(1, cap));
  }
  cudaSetDevice(cur_dev);

  int nthreads_cpu = 0;
  int grain = 1;
  if (hybrid && cpu_threads >= 0) {
    long long k = cpu_threads;
    if (k == 0) {
      const long long hc = std::thread::hardware_concurrency();
      k = std::max<long long>(1, hc - 2);
    }
    const BatchedCpuPlan bp = batched_cpu_plan(batch, n, static_cast<int>(k));
    grain = cpu_grain > 0 ? cpu_grain : bp.grain;
    nthreads_cpu = static_cast<int>(k);  // do not clip by the plan: GPUs share the counter
  }

    // Lanes: 0 = auto, 2 for a device id that appears once, 1 for repeated ids (virtual devices already overlap each other).
  std::vector<int> lanes(devs.size()), lane0(devs.size() + 1, 0);
  for (std::size_t i = 0; i < devs.size(); ++i) {
    const long copies = std::count(devs.begin(), devs.end(), devs[i]);
    lanes[i] = mo.lanes_per_device > 0 ? mo.lanes_per_device : (copies > 1 ? 1 : 2);
    lane0[i + 1] = lane0[i] + lanes[i];
  }
  std::vector<GpuStats> gst(lane0[devs.size()]);
  std::vector<std::mutex> locks(devs.size());
  std::vector<CpuStats> cst(static_cast<std::size_t>(nthreads_cpu));
  const int ndevs = static_cast<int>(devs.size());

  // One phase: GPU workers pull from `gr`, CPU workers (if use_cpu) from `cr` (the same Range = work stealing).
  struct Phase {
    long long gpu_m = 0, cpu_m = 0;
    double gpu_win = 0, cpu_win = 0;  // wall-clock windows (seconds) of the GPU and of the CPU workers
  };
  auto execute = [&](Range& gr, Range& cr, bool use_cpu, int consumers) -> Phase {
    sh.ngpu = std::max(1, consumers);
    long long g0 = 0, c0 = 0;
    for (const GpuStats& g : gst) g0 += g.matrices;
    for (const CpuStats& c : cst) c0 += c.done;
    std::vector<std::thread> pool;
    auto spawn = [&](auto&& fn) {
      try {
        pool.emplace_back(std::forward<decltype(fn)>(fn));
      } catch (...) {
        sh.set_err(kErrCuda);
      }
    };
    for (GpuStats& g : gst) g.win0 = g.win1 = 0;
    const int ncpu_run = use_cpu ? nthreads_cpu : 0;
    for (int t = 0; t < ncpu_run; ++t) cst[t].win0 = cst[t].win1 = 0;
    for (std::size_t i = 0; i < devs.size(); ++i)
      for (int l = 0; l < lanes[i]; ++l) spawn([&, i, l]() { gpu_worker(sh, gr, plans[i], gst[lane0[i] + l], locks[i]); });
    for (int t = 0; t < ncpu_run; ++t) spawn([&, t]() { cpu_worker(sh, cr, grain, cst[t]); });
    for (auto& th : pool) th.join();
    // If a thread could not be started and nothing else drained the counter, the call fails (set_err above).
    Phase ph;
    double gw0 = 1e300, gw1 = 0, cw0 = 1e300, cw1 = 0;
    long long g1 = 0, c1 = 0;
    for (const GpuStats& g : gst) {
      g1 += g.matrices;
      if (g.win1 > 0) {
        gw0 = std::min(gw0, g.win0);
        gw1 = std::max(gw1, g.win1);
      }
    }
    for (int t = 0; t < ncpu_run; ++t) {
      cw0 = std::min(cw0, cst[t].win0);
      cw1 = std::max(cw1, cst[t].win1);
    }
    for (const CpuStats& c : cst) c1 += c.done;
    ph.gpu_m = g1 - g0;
    ph.cpu_m = c1 - c0;
    ph.gpu_win = gw1 > gw0 ? gw1 - gw0 : 0;
    ph.cpu_win = cw1 > cw0 ? cw1 - cw0 : 0;
    return ph;
  };

  // Scheduling. Dynamic: one counter for everyone (CPU and GPU workers share the future). Static: the CPU owns the
  // head [0, nc), the GPUs the tail. Probe: dynamic, plus an online decision to retire the CPU workers (probe_decide).
  const bool cpu_on = hybrid && cpu_threads >= 0 && nthreads_cpu > 0;
  Range rg_all, rg_cpu, rg_gpu;
  int decision = kDecisionDynamic;
  double share_used = 0;
  if (!cpu_on || devs.empty() || split == kSplitDynamic) {
    rg_all.reset(0, batch);
    execute(rg_all, rg_all, cpu_on, ndevs + (cpu_on ? 1 : 0));
  } else if (split == kSplitStatic) {
    share_used = ho->cpu_share;
    long long nc = static_cast<long long>(std::llround(share_used * static_cast<double>(batch)));
    nc = std::max<long long>(0, std::min<long long>(nc, batch));
    rg_cpu.reset(0, nc);
    rg_gpu.reset(nc, batch);
    execute(rg_gpu, rg_cpu, nc > 0, ndevs);
    decision = nc > 0 ? kDecisionSplit : kDecisionGpuOnly;
  } else {
    long long P = ho->probe_matrices;
    if (P <= 0) {
      long long res = 0;
      for (const DevPlan& dp : plans) res += dp.resident;
      P = std::max<long long>(2 * res, 8ll * nthreads_cpu);
    }
    sh.probe = true;
    sh.probe_target = std::min<long long>(P, batch / 2);
    sh.probe_min_share = ho->probe_min_share;
    sh.cpu_t0 = now_s();
    rg_all.reset(0, batch);
    execute(rg_all, rg_all, true, ndevs + 1);
    const int ps = sh.probe_state.load();
    decision = ps == 2 ? kDecisionGpuOnly : ps == 1 ? kDecisionSplit : kDecisionDynamic;
    if (ps != 0) share_used = sh.probe_cpu_rate / (sh.probe_cpu_rate + sh.probe_gpu_rate);
  }

  cudaSetDevice(cur_dev);
  if (mo.stats) {
    mo.stats->device_matrices.assign(devs.size(), 0);
    mo.stats->device_chunks.assign(devs.size(), 0);
    for (std::size_t i = 0; i < devs.size(); ++i) {
      for (int l = 0; l < lanes[i]; ++l) {
        mo.stats->device_matrices[i] += gst[lane0[i] + l].matrices;
        mo.stats->device_chunks[i] += gst[lane0[i] + l].chunks;
      }
    }
    mo.stats->stage_seconds = mo.stats->device_seconds = mo.stats->setup_seconds = 0;
    for (const GpuStats& g : gst) {
      mo.stats->stage_seconds += g.stage_s;
      mo.stats->device_seconds += g.device_s;
      mo.stats->setup_seconds += g.setup_s;
    }
    mo.stats->cpu_matrices = 0;
    for (const CpuStats& c : cst) mo.stats->cpu_matrices += c.done;
    mo.stats->cpu_threads = nthreads_cpu;
    mo.stats->split_decision = decision;
    mo.stats->cpu_share = share_used;
    mo.stats->probe_matrices = sh.probe ? sh.probe_target : 0;
    mo.stats->probe_cpu_rate = sh.probe_cpu_rate;
    mo.stats->probe_gpu_rate = sh.probe_gpu_rate;
  }
  const int err = sh.err.load();
  if (err != 0) return fill_info(batch, info, err);
  int failed = 0;
  for (int m = 0; m < batch; ++m) failed += (info[m] != 0);
  return failed;
}

}  // namespace

void multigpu_release_buffers() {
  std::vector<StageBuf> idle;
  {
    std::lock_guard<std::mutex> lk(g_pool_mutex);
    idle.swap(g_pool);
  }
  int cur = 0;
  const bool have_cur = cudaGetDevice(&cur) == cudaSuccess;
  for (StageBuf& b : idle) {
    cudaSetDevice(b.dev);
    free_buf(b);
  }
  if (have_cur) cudaSetDevice(cur);
}

cudaError_t multigpu_last_cuda_error() {
  std::lock_guard<std::mutex> lk(g_err_mutex);
  return g_mg_cuda_err;
}

int dgeev_eigvals_batched_multigpu(int batch, int n, double* a, int lda, std::ptrdiff_t stride_a,
                                   double* wr, double* wi, std::ptrdiff_t stride_w, int* info,
                                   const int* devices, int ndev, const MultiGpuOptions& opt) {
  return run(batch, n, a, lda, stride_a, wr, wi, stride_w, info, devices, ndev, opt, -1, 1, false);
}

int dgeev_eigvals_batched_hybrid(int batch, int n, double* a, int lda, std::ptrdiff_t stride_a,
                                 double* wr, double* wi, std::ptrdiff_t stride_w, int* info,
                                 const int* devices, int ndev, const HybridOptions& opt) {
  // devices != nullptr && ndev == 0: no GPU.
  return run(batch, n, a, lda, stride_a, wr, wi, stride_w, info, devices, ndev, opt.multi, opt.cpu_threads,
             opt.cpu_grain, true, &opt);
}

}  // namespace cuda
}  // namespace lapack_cpp
