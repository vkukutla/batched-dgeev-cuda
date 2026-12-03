// EA -> dense fallback driver: see dpr1_eigvals_driver.cuh.
#include "dpr1_eigvals_driver.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <vector>

namespace lapack_cpp {
namespace cuda {
namespace dpr1 {
namespace {

constexpr int kStatusNoRounding = 3;  // driver only: the EA kernel was not run (rounding self-test failed)

// One thread per matrix: marks it as not certified and clears its radii (the EA kernel is skipped).
__global__ void k_no_rounding(int batch, int n, int* status, double* radius) {
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= batch) return;
  status[m] = kStatusNoRounding;
  if (radius) for (int i = 0; i < n; ++i) radius[static_cast<std::ptrdiff_t>(m) * n + i] = -1.0;
}

// One thread per matrix: final route, and the list of matrices for the dense kernel.
__global__ void k_route(int batch, int n, const double2* p, const double2* r, const double* D, const int* status,
                        double d_tol, int* route, int* idx, int* count) {
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= batch) return;
  const double d = D[m];
  bool finite = isfinite(d) && d != 0.0;
  for (int k = 0; k < n && finite; ++k) {
    const double2 a = p[static_cast<std::ptrdiff_t>(m) * n + k], b = r[static_cast<std::ptrdiff_t>(m) * n + k];
    finite = isfinite(a.x) && isfinite(a.y) && isfinite(b.x) && isfinite(b.y);
  }
  int rt;
  if (!finite) rt = kRouteInvalid;
  else if (status[m] == 1) rt = kRouteStatus1;
  else if (status[m] == 2) rt = kRouteStatus2;
  else if (status[m] == kStatusNoRounding) rt = kRouteNoRounding;
  else if (status[m] != 0) rt = kRouteStatus1;
  else if (fabs(d) < d_tol) rt = kRouteSmallD;
  else rt = kRouteEa;
  route[m] = rt;
  if (rt != kRouteEa) idx[atomicAdd(count, 1)] = m;
}

// Builds (or gathers) the real matrix for flagged matrix idx[blockIdx.x] into g (contiguous n x n).
// Real block form: conjugate pair (p, r) with Im p > 0 -> [[a, w], [-w, a]], b = (2, 0), c = (Re r, Im r);
// real pole -> p, b = 1, c = r. H = A - b c^T / D. Marks the matrix invalid (NaN at g[0]) if (p, r) is not
// exactly conjugate closed or D is not finite and non-zero.
__global__ void k_build_h(int n, const double2* p, const double2* r, const double* D, const int* idx, double* g) {
  extern __shared__ double sh[];  // diag[n], off[n], b[n], c[n], then int offc[n], int flag
  double* diag = sh;
  double* off = sh + n;
  double* bb = sh + 2 * n;
  double* cc = sh + 3 * n;
  int* offc = reinterpret_cast<int*>(sh + 4 * n);
  __shared__ int s_bad;
  const int m = idx[blockIdx.x];
  const double2* pm = p + static_cast<std::ptrdiff_t>(m) * n;
  const double2* rm = r + static_cast<std::ptrdiff_t>(m) * n;
  const double d = D[m];
  double* H = g + static_cast<std::ptrdiff_t>(blockIdx.x) * n * n;
  if (threadIdx.x == 0) {
    bool bad = !(isfinite(d) && d != 0.0);
    int pos = 0;
    for (int k = 0; k < n && !bad; ++k) {
      const double2 a = pm[k], b = rm[k];
      if (!(isfinite(a.x) && isfinite(a.y) && isfinite(b.x) && isfinite(b.y))) { bad = true; break; }
      if (a.y == 0.0) {
        if (b.y != 0.0 || pos >= n) { bad = true; break; }
        diag[pos] = a.x; off[pos] = 0.0; offc[pos] = -1; bb[pos] = 1.0; cc[pos] = b.x;
        pos += 1;
      } else if (a.y > 0.0) {
        if (pos + 1 >= n) { bad = true; break; }
        // exact partner count
        int same = 0, conj = 0;
        for (int j = 0; j < n; ++j) {
          same += (pm[j].x == a.x && pm[j].y == a.y && rm[j].x == b.x && rm[j].y == b.y);
          conj += (pm[j].x == a.x && pm[j].y == -a.y && rm[j].x == b.x && rm[j].y == -b.y);
        }
        if (same != conj) { bad = true; break; }
        diag[pos] = a.x; off[pos] = a.y; offc[pos] = pos + 1; bb[pos] = 2.0; cc[pos] = b.x;
        diag[pos + 1] = a.x; off[pos + 1] = -a.y; offc[pos + 1] = pos; bb[pos + 1] = 0.0; cc[pos + 1] = b.y;
        pos += 2;
      }
    }
    if (!bad && pos != n) bad = true;
    s_bad = bad ? 1 : 0;
  }
  __syncthreads();
  const int nn = n * n;
  for (int e = threadIdx.x; e < nn; e += blockDim.x) {
    const int i = e % n, j = e / n;
    double v = 0.0;
    if (!s_bad) {
      if (j == i) v = diag[i];
      if (j == offc[i]) v = off[i];
      v -= bb[i] * cc[j] / d;
    } else {
      v = NAN;
    }
    H[e] = v;
  }
}

__global__ void k_gather_h(int n, const double* h, int ldh, std::ptrdiff_t stride_h, const int* idx, double* g) {
  const double* src = h + static_cast<std::ptrdiff_t>(idx[blockIdx.x]) * stride_h;
  double* dst = g + static_cast<std::ptrdiff_t>(blockIdx.x) * n * n;
  for (int e = threadIdx.x; e < n * n; e += blockDim.x) dst[e] = src[(e % n) + static_cast<std::ptrdiff_t>(e / n) * ldh];
}

__global__ void k_scatter(int n, const int* idx, const double* twr, const double* twi, const int* tinfo, double* wr,
                          double* wi, std::ptrdiff_t stride_w, int* info, double* bound, double* radius, double* berr) {
  const int m = idx[blockIdx.x];
  for (int e = threadIdx.x; e < n; e += blockDim.x) {
    wr[static_cast<std::ptrdiff_t>(m) * stride_w + e] = twr[static_cast<std::ptrdiff_t>(blockIdx.x) * n + e];
    wi[static_cast<std::ptrdiff_t>(m) * stride_w + e] = twi[static_cast<std::ptrdiff_t>(blockIdx.x) * n + e];
    if (radius) radius[static_cast<std::ptrdiff_t>(m) * n + e] = -1.0;
  }
  if (threadIdx.x == 0) {
    info[m] = tinfo[blockIdx.x];
    if (bound) bound[m] = -1.0;
    if (berr) berr[m] = -1.0;
  }
}

__global__ void k_finalize_ok(int batch, const int* route, int* info) {
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m < batch) info[m] = route[m] == kRouteEa ? 0 : info[m];
}

__global__ void k_reject(int batch, const int* route, int* info, double* bound, double* berr) {
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m < batch && route[m] != kRouteEa) {
    info[m] = kInfoEaRejected;
    if (bound) bound[m] = -1.0;
    if (berr) berr[m] = -1.0;
  }
}

std::atomic<int> g_rs_state[64];      // per device: 0 = not run, 1 = passed, 2 + k = k mismatching pairs
std::atomic<int> g_rs_override{-1};

int map_cuda(cudaError_t e) {
  if (e == cudaSuccess) return 0;
  return e == cudaErrorInvalidValue ? kErrBadArg : kErrCuda;
}

struct Free {
  void* p[16] = {};
  int c = 0;
  void add(void* q) { p[c++] = q; }
  ~Free() { for (int i = 0; i < c; ++i) cudaFree(p[i]); }
};

}  // namespace

int rounding_selftest_state() {
  const int ov = g_rs_override.load();
  if (ov >= 0) return ov;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return -1;
  std::atomic<int>& slot = g_rs_state[dev & 63];
  int s = slot.load();
  if (s == 0) {
    const int r = ea::rounding_selftest();
    if (r < 0) return -1;
    s = r == 0 ? 1 : 2 + r;
    slot.store(s);
  }
  return s == 1 ? 0 : s - 2;
}

void rounding_selftest_override(int mismatches) { g_rs_override.store(mismatches < 0 ? -1 : mismatches); }

int dpr1_eigvals_batched_device(int batch, int n, const double2* p, const double2* r, const double* D,
                                const double* h, int ldh, std::ptrdiff_t stride_h, double* wr, double* wi,
                                std::ptrdiff_t stride_w, int* info, int* route, double* bound, double* radius,
                                double* berr, const DriverOptions& opt) {
  if (batch < 0 || !info) return kErrBadArg;
  if (batch == 0) return 0;
  if (n < 0) return kErrBadArg;
  if (n == 0) return cudaMemset(info, 0, sizeof(int) * batch) == cudaSuccess ? 0 : kErrCuda;
  if (!p || !r || !D || !wr || !wi || stride_w < n || (h && (ldh < n || stride_h < static_cast<std::ptrdiff_t>(n - 1) * ldh + n)))
    return kErrBadArg;

  Free fr;
  int *d_status = nullptr, *d_route = route, *d_idx = nullptr, *d_count = nullptr;
  cudaError_t e = cudaMalloc(&d_status, sizeof(int) * batch);
  if (e == cudaSuccess) fr.add(d_status);
  if (e == cudaSuccess && !d_route) { e = cudaMalloc(&d_route, sizeof(int) * batch); if (e == cudaSuccess) fr.add(d_route); }
  if (e == cudaSuccess) { e = cudaMalloc(&d_idx, sizeof(int) * batch); if (e == cudaSuccess) fr.add(d_idx); }
  if (e == cudaSuccess) { e = cudaMalloc(&d_count, sizeof(int)); if (e == cudaSuccess) fr.add(d_count); }
  if (e != cudaSuccess) return kErrCuda;

  ea::Options eo = opt.ea;
  eo.stream = opt.stream;
  if (eo.threads < n) eo.threads = (n + 31) / 32 * 32;
  ea::Outputs out;
  out.wr = wr;
  out.wi = wi;
  out.wstride = stride_w;
  out.status = d_status;
  out.bound = bound;
  out.radius = radius;
  out.berr = berr;
  int rs = 0;
  if (eo.certify) {
    rs = rounding_selftest_state();
    if (rs < 0) return kErrCuda;
  }
  if (rs == 0) {
    e = ea::secular_zeros_batched(batch, n, p, r, D, out, eo);
    if (e != cudaSuccess) return map_cuda(e);
  } else {  // the rounding intrinsics failed their self-test on this device: certify nothing
    k_no_rounding<<<(batch + 127) / 128, 128, 0, opt.stream>>>(batch, n, d_status, radius);
    if (cudaGetLastError() != cudaSuccess) return kErrCuda;
  }

  e = cudaMemsetAsync(d_count, 0, sizeof(int), opt.stream);
  if (e == cudaSuccess) {
    k_route<<<(batch + 127) / 128, 128, 0, opt.stream>>>(batch, n, p, r, D, d_status, opt.d_tol, d_route, d_idx, d_count);
    e = cudaGetLastError();
  }
  if (e == cudaSuccess) {
    k_finalize_ok<<<(batch + 127) / 128, 128, 0, opt.stream>>>(batch, d_route, info);
    e = cudaGetLastError();
  }
  int cnt = 0;
  if (e == cudaSuccess) e = cudaMemcpyAsync(&cnt, d_count, sizeof(int), cudaMemcpyDeviceToHost, opt.stream);
  if (e == cudaSuccess) e = cudaStreamSynchronize(opt.stream);
  if (e != cudaSuccess) return kErrCuda;

  if (cnt > 0 && !opt.fallback) {
    k_reject<<<(batch + 127) / 128, 128, 0, opt.stream>>>(batch, d_route, info, bound, berr);
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(opt.stream) != cudaSuccess) return kErrCuda;
  } else if (cnt > 0) {
    // dense fallback in chunks of at most ~256 MB of matrices
    const std::size_t nn = static_cast<std::size_t>(n) * n;
    std::size_t cap = (256ull << 20) / (nn * sizeof(double));
    if (cap < 1) cap = 1;
    const int chunk = static_cast<int>(std::min<std::size_t>(cap, static_cast<std::size_t>(cnt)));
    double *g = nullptr, *twr = nullptr, *twi = nullptr;
    int* tinfo = nullptr;
    Free f2;
    e = cudaMalloc(&g, nn * chunk * sizeof(double));
    if (e == cudaSuccess) f2.add(g);
    if (e == cudaSuccess) { e = cudaMalloc(&twr, sizeof(double) * n * chunk); if (e == cudaSuccess) f2.add(twr); }
    if (e == cudaSuccess) { e = cudaMalloc(&twi, sizeof(double) * n * chunk); if (e == cudaSuccess) f2.add(twi); }
    if (e == cudaSuccess) { e = cudaMalloc(&tinfo, sizeof(int) * chunk); if (e == cudaSuccess) f2.add(tinfo); }
    if (e != cudaSuccess) return kErrCuda;
    lapack_cpp::cuda::Options dopt = opt.dense;
    dopt.stream = opt.stream;
    const int thr = 128;
    for (int first = 0; first < cnt; first += chunk) {
      const int c = std::min(chunk, cnt - first);
      cudaMemsetAsync(twr, 0xFF, sizeof(double) * n * chunk, opt.stream);  // NaN where the dense kernel leaves entries
      cudaMemsetAsync(twi, 0xFF, sizeof(double) * n * chunk, opt.stream);
      if (h) {
        k_gather_h<<<c, thr, 0, opt.stream>>>(n, h, ldh, stride_h, d_idx + first, g);
      } else {
        const std::size_t sm = sizeof(double) * 4 * n + sizeof(int) * n;
        k_build_h<<<c, thr, sm, opt.stream>>>(n, p, r, D, d_idx + first, g);
      }
      e = cudaGetLastError();
      if (e != cudaSuccess) return kErrCuda;
      const int rc = dgeev_eigvals_batched_device(c, n, g, n, static_cast<std::ptrdiff_t>(nn), twr, twi, n, tinfo, dopt);
      if (rc < 0) return rc;
      k_scatter<<<c, thr, 0, opt.stream>>>(n, d_idx + first, twr, twi, tinfo, wr, wi, stride_w, info, bound, radius, berr);
      e = cudaGetLastError();
      if (e != cudaSuccess) return kErrCuda;
    }
    if (cudaStreamSynchronize(opt.stream) != cudaSuccess) return kErrCuda;
  }

  // number of matrices with info != 0
  std::vector<int> hinfo(batch);
  if (cudaMemcpy(hinfo.data(), info, sizeof(int) * batch, cudaMemcpyDeviceToHost) != cudaSuccess) return kErrCuda;
  int bad = 0;
  for (int m = 0; m < batch; ++m) bad += hinfo[m] != 0;
  return bad;
}

int dpr1_eigvals_batched(int batch, int n, const double* p, const double* r, const double* D, const double* h,
                         int ldh, std::ptrdiff_t stride_h, double* wr, double* wi, std::ptrdiff_t stride_w,
                         int* info, int* route, double* bound, double* radius, double* berr,
                         const DriverOptions& opt) {
  if (batch < 0 || !info) return kErrBadArg;
  if (batch == 0) return 0;
  if (n < 0) { for (int m = 0; m < batch; ++m) info[m] = -3; return batch; }
  if (n == 0) { for (int m = 0; m < batch; ++m) info[m] = 0; return 0; }
  if (!p || !r || !D || !wr || !wi || stride_w < n || (h && (ldh < n || stride_h < static_cast<std::ptrdiff_t>(n - 1) * ldh + n))) {
    for (int m = 0; m < batch; ++m) info[m] = kErrBadArg;
    return kErrBadArg;
  }
  const std::size_t per = sizeof(double) * (2 * 2 * n + 1 + 2 * n + n) + (h ? sizeof(double) * ldh * n : 0);
  std::size_t cap = (256ull << 20) / per;
  if (cap < 1) cap = 1;
  const int chunk = static_cast<int>(std::min<std::size_t>(cap, static_cast<std::size_t>(batch)));
  Free fr;
  double2 *dp = nullptr, *dr = nullptr;
  double *dD = nullptr, *dh = nullptr, *dwr = nullptr, *dwi = nullptr, *dbound = nullptr, *dradius = nullptr, *dberr = nullptr;
  int *dinfo = nullptr, *droute = nullptr;
  cudaError_t e = cudaMalloc(&dp, sizeof(double2) * n * chunk);
  auto grab = [&](auto** ptr, std::size_t bytes) {
    if (e != cudaSuccess) return;
    e = cudaMalloc(ptr, bytes);
    if (e == cudaSuccess) fr.add(*ptr);
  };
  if (e == cudaSuccess) fr.add(dp);
  grab(&dr, sizeof(double2) * n * chunk);
  grab(&dD, sizeof(double) * chunk);
  if (h) grab(&dh, sizeof(double) * ldh * n * chunk);
  grab(&dwr, sizeof(double) * n * chunk);
  grab(&dwi, sizeof(double) * n * chunk);
  grab(&dinfo, sizeof(int) * chunk);
  grab(&droute, sizeof(int) * chunk);
  if (bound) grab(&dbound, sizeof(double) * chunk);
  if (radius) grab(&dradius, sizeof(double) * n * chunk);
  if (berr) grab(&dberr, sizeof(double) * chunk);
  if (e != cudaSuccess) { for (int m = 0; m < batch; ++m) info[m] = kErrCuda; return kErrCuda; }
  const std::size_t a_row = (static_cast<std::size_t>(n) - 1) * ldh + n;
  int failed = 0;
  for (int first = 0; first < batch; first += chunk) {
    const int c = std::min(chunk, batch - first);
    e = cudaMemcpyAsync(dp, p + 2 * static_cast<std::size_t>(n) * first, sizeof(double2) * n * c, cudaMemcpyHostToDevice, opt.stream);
    if (e == cudaSuccess) e = cudaMemcpyAsync(dr, r + 2 * static_cast<std::size_t>(n) * first, sizeof(double2) * n * c, cudaMemcpyHostToDevice, opt.stream);
    if (e == cudaSuccess) e = cudaMemcpyAsync(dD, D + first, sizeof(double) * c, cudaMemcpyHostToDevice, opt.stream);
    if (e == cudaSuccess && h)
      e = cudaMemcpy2DAsync(dh, sizeof(double) * ldh * n, h + first * stride_h, sizeof(double) * stride_h,
                            sizeof(double) * a_row, c, cudaMemcpyHostToDevice, opt.stream);
    if (e != cudaSuccess) { for (int m = 0; m < batch; ++m) info[m] = kErrCuda; return kErrCuda; }
    const int rc = dpr1_eigvals_batched_device(c, n, dp, dr, dD, dh, ldh, static_cast<std::ptrdiff_t>(ldh) * n, dwr, dwi, n,
                                               dinfo, droute, dbound, dradius, dberr, opt);
    if (rc < 0) { for (int m = 0; m < batch; ++m) info[m] = rc; return rc; }
    failed += rc;
    e = cudaMemcpy2DAsync(wr + first * stride_w, sizeof(double) * stride_w, dwr, sizeof(double) * n, sizeof(double) * n, c,
                          cudaMemcpyDeviceToHost, opt.stream);
    if (e == cudaSuccess)
      e = cudaMemcpy2DAsync(wi + first * stride_w, sizeof(double) * stride_w, dwi, sizeof(double) * n, sizeof(double) * n, c,
                            cudaMemcpyDeviceToHost, opt.stream);
    if (e == cudaSuccess) e = cudaMemcpyAsync(info + first, dinfo, sizeof(int) * c, cudaMemcpyDeviceToHost, opt.stream);
    if (e == cudaSuccess && route) e = cudaMemcpyAsync(route + first, droute, sizeof(int) * c, cudaMemcpyDeviceToHost, opt.stream);
    if (e == cudaSuccess && bound) e = cudaMemcpyAsync(bound + first, dbound, sizeof(double) * c, cudaMemcpyDeviceToHost, opt.stream);
    if (e == cudaSuccess && radius) e = cudaMemcpyAsync(radius + static_cast<std::size_t>(n) * first, dradius, sizeof(double) * n * c, cudaMemcpyDeviceToHost, opt.stream);
    if (e == cudaSuccess && berr) e = cudaMemcpyAsync(berr + first, dberr, sizeof(double) * c, cudaMemcpyDeviceToHost, opt.stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(opt.stream);
    if (e != cudaSuccess) { for (int m = 0; m < batch; ++m) info[m] = kErrCuda; return kErrCuda; }
  }
  return failed;
}

}  // namespace dpr1
}  // namespace cuda
}  // namespace lapack_cpp
