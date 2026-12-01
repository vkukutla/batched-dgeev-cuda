// Double-buffered multi-stream host interface. See the header.
// Build together with dgeev_eigvals_batched.cu: nvcc -std=c++17 -arch=sm_80 --fmad=false -I../include dgeev_eigvals_pipeline.cu dgeev_eigvals_batched.cu
#include "dgeev_eigvals_pipeline.cuh"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

namespace lapack_cpp {
namespace cuda {
namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::mutex g_err_mutex;
cudaError_t g_pl_err = cudaSuccess;
int cuda_fail(cudaError_t e) {
  std::lock_guard<std::mutex> lk(g_err_mutex);
  g_pl_err = e;
  return kErrCuda;
}

struct Slot {
  cudaStream_t stream = nullptr;
  double *sa = nullptr, *swr = nullptr, *swi = nullptr;  // pinned staging (inputs, then outputs)
  int* sinfo = nullptr;
  double *da = nullptr, *dwr = nullptr, *dwi = nullptr, *scratch = nullptr;
  int* dinfo = nullptr;
};

// One buffer set (one Slot per chunk in flight) on one device, pooled between calls.
struct Ctx {
  int dev = -1;
  std::vector<Slot> slots;
  std::size_t a_cap = 0, w_cap = 0, i_cap = 0, s_cap = 0;  // per slot: elements, elements, elements, bytes
};

std::mutex g_pool_mutex;
std::vector<Ctx> g_pool;

void free_ctx(Ctx& c) {
  for (Slot& s : c.slots) {
    if (s.stream) cudaStreamSynchronize(s.stream);
    cudaFree(s.da);
    cudaFree(s.dwr);
    cudaFree(s.dwi);
    cudaFree(s.dinfo);
    cudaFree(s.scratch);
    cudaFreeHost(s.sa);
    cudaFreeHost(s.swr);
    cudaFreeHost(s.swi);
    cudaFreeHost(s.sinfo);
    if (s.stream) cudaStreamDestroy(s.stream);
  }
  c.slots.clear();
}

// A pooled set on `dev` (current) with at least `depth` slots and the capacities, else a new one.
cudaError_t acquire(int dev, int depth, std::size_t a_el, std::size_t w_el, std::size_t i_el, std::size_t s_bytes, Ctx& out) {
  std::vector<Ctx> stale;
  {
    std::lock_guard<std::mutex> lk(g_pool_mutex);
    std::size_t best = g_pool.size();
    for (std::size_t k = 0; k < g_pool.size(); ++k) {
      const Ctx& c = g_pool[k];
      if (c.dev == dev && static_cast<int>(c.slots.size()) >= depth && c.a_cap >= a_el && c.w_cap >= w_el &&
          c.i_cap >= i_el && c.s_cap >= s_bytes && (best == g_pool.size() || c.a_cap < g_pool[best].a_cap))
        best = k;
    }
    if (best != g_pool.size()) {
      out = std::move(g_pool[best]);
      g_pool.erase(g_pool.begin() + best);
      return cudaSuccess;
    }
    for (std::size_t k = 0; k < g_pool.size();)  // none fits: the idle too-small sets of this device are dropped
      if (g_pool[k].dev == dev) {
        stale.push_back(std::move(g_pool[k]));
        g_pool.erase(g_pool.begin() + k);
      } else {
        ++k;
      }
  }
  for (Ctx& c : stale) free_ctx(c);
  Ctx c;
  c.dev = dev;
  c.a_cap = a_el;
  c.w_cap = w_el;
  c.i_cap = i_el;
  c.s_cap = s_bytes;
  c.slots.resize(static_cast<std::size_t>(depth));
  cudaError_t e = cudaSuccess;
  for (Slot& s : c.slots) {
    if (e == cudaSuccess) e = cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking);
    if (e == cudaSuccess) e = cudaMallocHost(&s.sa, a_el * sizeof(double));
    if (e == cudaSuccess) e = cudaMallocHost(&s.swr, w_el * sizeof(double));
    if (e == cudaSuccess) e = cudaMallocHost(&s.swi, w_el * sizeof(double));
    if (e == cudaSuccess) e = cudaMallocHost(&s.sinfo, i_el * sizeof(int));
    if (e == cudaSuccess) e = cudaMalloc(&s.da, a_el * sizeof(double));
    if (e == cudaSuccess) e = cudaMalloc(&s.dwr, w_el * sizeof(double));
    if (e == cudaSuccess) e = cudaMalloc(&s.dwi, w_el * sizeof(double));
    if (e == cudaSuccess) e = cudaMalloc(&s.dinfo, i_el * sizeof(int));
    if (e == cudaSuccess && s_bytes > 0) e = cudaMalloc(&s.scratch, s_bytes);
    if (e != cudaSuccess) break;
  }
  if (e != cudaSuccess) {
    free_ctx(c);
    return e;
  }
  out = std::move(c);
  return cudaSuccess;
}

int fill_info(int batch, int* info, int v) {
  for (int m = 0; m < batch; ++m) info[m] = v;
  return v;
}

}  // namespace

void pipeline_release_buffers() {
  std::vector<Ctx> idle;
  {
    std::lock_guard<std::mutex> lk(g_pool_mutex);
    idle.swap(g_pool);
  }
  int cur = 0;
  const bool have_cur = cudaGetDevice(&cur) == cudaSuccess;
  for (Ctx& c : idle) {
    cudaSetDevice(c.dev);
    free_ctx(c);
  }
  if (have_cur) cudaSetDevice(cur);
}

cudaError_t pipeline_last_cuda_error() {
  std::lock_guard<std::mutex> lk(g_err_mutex);
  return g_pl_err;
}

int dgeev_eigvals_batched_pipelined(int batch, int n, double* a, int lda, std::ptrdiff_t stride_a, double* wr,
                                    double* wi, std::ptrdiff_t stride_w, int* info, const PipelineOptions& po) {
  const double t_start = now_s();
  PipelineStats local;
  PipelineStats& st = po.stats ? *po.stats : local;
  st = PipelineStats();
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
  const std::size_t a_elems = static_cast<std::size_t>(lda) * n;          // compact device / staging stride
  const std::size_t a_row = (static_cast<std::size_t>(n) - 1) * lda + n;  // elements one matrix owns
  if (po.depth < 1 || po.depth > 8 || po.chunk < 0 || po.chunk_residents < 1 ||
      (batch > 1 && (stride_a < static_cast<std::ptrdiff_t>(a_row) || stride_w < n)))
    return fill_info(batch, info, kErrBadArg);

  int prev_dev = 0;
  const bool have_prev = cudaGetDevice(&prev_dev) == cudaSuccess;
  int dev = po.gpu.device;
  if (dev < 0) dev = have_prev ? prev_dev : 0;
  auto leave = [&](int rc) {
    if (have_prev) cudaSetDevice(prev_dev);
    st.total_seconds = now_s() - t_start;
    return rc;
  };
  if (cudaSetDevice(dev) != cudaSuccess) {
    cudaGetLastError();
    return leave(fill_info(batch, info, cuda_fail(cudaErrorInvalidDevice)));
  }

  // Resolve the kernel plan once, for the whole batch.
  Options o = po.gpu;
  o.stream = nullptr;
  o.device = dev;
  KernelPlan kp;
  int rc = dgeev_eigvals_plan(n, batch, o, &kp);
  if (rc != 0) {
    if (rc == kErrCuda) {
      std::lock_guard<std::mutex> lk(g_err_mutex);
      g_pl_err = last_cuda_error();
    }
    return leave(fill_info(batch, info, rc));
  }
  o.storage = kp.storage;
  o.threads_per_block = kp.threads_per_block;
  o.blocks_per_launch = kp.blocks_per_launch;

  // Chunk size.
  const int depth = po.depth;
  long long mem_cap = static_cast<long long>(po.max_stage_bytes / (a_elems * sizeof(double)));
  if (mem_cap < 1) mem_cap = 1;
  long long chunk = po.chunk;
  if (chunk > 0) {
    if (chunk > mem_cap && chunk > 1) return leave(fill_info(batch, info, kErrBadArg));
  } else {
    const long long R = std::max(1, kp.resident_blocks);
    chunk = static_cast<long long>(po.chunk_residents) * R;
    chunk = std::min<long long>(chunk, (static_cast<long long>(batch) + 2ll * depth - 1) / (2ll * depth));
    chunk = std::max<long long>(chunk, std::max<long long>(1, R / 4));
    chunk = std::min(chunk, mem_cap);  // staging-memory cap first, then whole launches (a capped chunk of
                                       // 1 launch + 89 blocks would end every chunk with a nearly empty launch)
    if (chunk >= kp.blocks_per_launch) chunk = chunk / kp.blocks_per_launch * kp.blocks_per_launch;
  }
  chunk = std::max<long long>(1, std::min<long long>(chunk, batch));
  const int ck = static_cast<int>(chunk);
  const int nchunks = static_cast<int>((static_cast<long long>(batch) + ck - 1) / ck);
  const int nslots = std::min(depth, nchunks);
  st.chunk = ck;
  st.depth = nslots;

  std::size_t scratch_bytes = 0;
  if (kp.storage == kStorageGlobal) {
    KernelPlan kc;
    rc = dgeev_eigvals_plan(n, ck, o, &kc);
    if (rc != 0) return leave(fill_info(batch, info, rc));
    scratch_bytes = kc.scratch_bytes;
  }
  Ctx ctx;
  cudaError_t e = acquire(dev, nslots, a_elems * static_cast<std::size_t>(ck), static_cast<std::size_t>(n) * ck,
                          static_cast<std::size_t>(ck), scratch_bytes, ctx);
  if (e != cudaSuccess) {
    cudaGetLastError();
    return leave(fill_info(batch, info, cuda_fail(e)));
  }
  st.setup_seconds = now_s() - t_start;

  const std::size_t nbytes = static_cast<std::size_t>(n) * sizeof(double);
  std::vector<int> pending(static_cast<std::size_t>(nslots), -1);  // chunk in flight per slot
  int failed = 0;
  int err = 0;

  auto chunk_count = [&](int c) { return std::min(ck, batch - c * ck); };
  // Wait for the slot's stream, copy its results to the caller's arrays.
  auto finish = [&](int s) -> bool {
    const int c = pending[s];
    pending[s] = -1;
    if (c < 0) return true;
    Slot& sl = ctx.slots[s];
    double t0 = now_s();
    cudaError_t ee = cudaStreamSynchronize(sl.stream);
    st.wait_seconds += now_s() - t0;
    if (ee != cudaSuccess) {
      cudaGetLastError();
      err = cuda_fail(ee);
      return false;
    }
    t0 = now_s();
    const int cnt = chunk_count(c);
    const std::ptrdiff_t first = static_cast<std::ptrdiff_t>(c) * ck;
    for (int m = 0; m < cnt; ++m) {
      const std::ptrdiff_t g = first + m;
      std::memcpy(wr + g * stride_w, sl.swr + static_cast<std::size_t>(n) * m, nbytes);
      std::memcpy(wi + g * stride_w, sl.swi + static_cast<std::size_t>(n) * m, nbytes);
      if (o.write_back_a) std::memcpy(a + g * stride_a, sl.sa + a_elems * m, a_row * sizeof(double));
      info[g] = sl.sinfo[m];
      failed += (sl.sinfo[m] != 0);
    }
    st.stage_seconds += now_s() - t0;
    ++st.chunks;
    return true;
  };

  for (int c = 0; c < nchunks && err == 0; ++c) {
    const int s = c % nslots;
    if (!finish(s)) break;
    Slot& sl = ctx.slots[s];
    const int cnt = chunk_count(c);
    const std::ptrdiff_t first = static_cast<std::ptrdiff_t>(c) * ck;
    double t0 = now_s();
    for (int m = 0; m < cnt; ++m) {
      const std::ptrdiff_t g = first + m;
      std::memcpy(sl.sa + a_elems * m, a + g * stride_a, a_row * sizeof(double));
      std::memcpy(sl.swr + static_cast<std::size_t>(n) * m, wr + g * stride_w, nbytes);
      std::memcpy(sl.swi + static_cast<std::size_t>(n) * m, wi + g * stride_w, nbytes);
    }
    st.stage_seconds += now_s() - t0;
    const std::size_t a_used = a_elems * (cnt - 1) + a_row;
    const std::size_t w_used = static_cast<std::size_t>(n) * cnt;
    e = cudaMemcpyAsync(sl.da, sl.sa, a_used * sizeof(double), cudaMemcpyHostToDevice, sl.stream);
    if (e == cudaSuccess) e = cudaMemcpyAsync(sl.dwr, sl.swr, w_used * sizeof(double), cudaMemcpyHostToDevice, sl.stream);
    if (e == cudaSuccess) e = cudaMemcpyAsync(sl.dwi, sl.swi, w_used * sizeof(double), cudaMemcpyHostToDevice, sl.stream);
    if (e != cudaSuccess) {
      cudaGetLastError();
      err = cuda_fail(e);
      break;
    }
    Options oc = o;
    oc.stream = sl.stream;
    const int r = dgeev_eigvals_batched_device_async(cnt, n, sl.da, lda, static_cast<std::ptrdiff_t>(a_elems), sl.dwr,
                                                     sl.dwi, n, sl.dinfo, sl.scratch, oc);
    if (r < 0) {
      if (r == kErrCuda) {
        std::lock_guard<std::mutex> lk(g_err_mutex);
        g_pl_err = last_cuda_error();
      }
      err = r;
      break;
    }
    e = cudaMemcpyAsync(sl.swr, sl.dwr, w_used * sizeof(double), cudaMemcpyDeviceToHost, sl.stream);
    if (e == cudaSuccess) e = cudaMemcpyAsync(sl.swi, sl.dwi, w_used * sizeof(double), cudaMemcpyDeviceToHost, sl.stream);
    if (e == cudaSuccess && o.write_back_a)
      e = cudaMemcpyAsync(sl.sa, sl.da, a_used * sizeof(double), cudaMemcpyDeviceToHost, sl.stream);
    if (e == cudaSuccess) e = cudaMemcpyAsync(sl.sinfo, sl.dinfo, sizeof(int) * cnt, cudaMemcpyDeviceToHost, sl.stream);
    if (e != cudaSuccess) {
      cudaGetLastError();
      err = cuda_fail(e);
      break;
    }
    pending[s] = c;
  }
  // Drain in chunk order.
  while (err == 0) {
    int best = -1;
    for (int s = 0; s < nslots; ++s)
      if (pending[s] >= 0 && (best < 0 || pending[s] < pending[best])) best = s;
    if (best < 0) break;
    if (!finish(best)) break;
  }
  const bool ok = err == 0;
  if (!ok) {
    for (Slot& sl : ctx.slots) cudaStreamSynchronize(sl.stream);
    cudaGetLastError();
  }
  if (ok && po.keep_buffers) {
    std::lock_guard<std::mutex> lk(g_pool_mutex);
    g_pool.push_back(std::move(ctx));
  } else {
    free_ctx(ctx);
  }
  if (!ok) return leave(fill_info(batch, info, err));
  return leave(failed);
}

}  // namespace cuda
}  // namespace lapack_cpp
