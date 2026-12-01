// example_gpu.cu: batched eigenvalues on one CUDA GPU, host API and device API.
//
// Build:
//   nvcc -std=c++17 -O2 -arch=sm_89 -Iinclude -Icuda examples/example_gpu.cu cuda/dgeev_eigvals_batched.cu -o example_gpu
// (add --fmad=false for results bit-identical to the CPU core)
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#include "dgeev_eigvals_batched.cuh"

namespace lcu = lapack_cpp::cuda;

int main() {
  const int n = 80, batch = 2000;
  const std::ptrdiff_t stride_a = static_cast<std::ptrdiff_t>(n) * n, stride_w = n;
  std::vector<double> a(stride_a * batch), wr(stride_w * batch), wi(stride_w * batch);
  std::vector<int> info(batch);
  unsigned s = 12345u;  // a small LCG: uniform entries in [-1, 1)
  for (double& v : a) { s = s * 1664525u + 1013904223u; v = (s >> 8) * (2.0 / 16777216.0) - 1.0; }

  // ---- host API: host pointers in and out; the call stages chunks through the device ----
  int failed = lcu::dgeev_eigvals_batched(batch, n, a.data(), n, stride_a, wr.data(), wi.data(), stride_w,
                                          info.data());
  if (failed < 0) { std::printf("error %d (%s)\n", failed, cudaGetErrorString(lcu::last_cuda_error())); return 1; }
  std::printf("host API: %d of %d matrices with info != 0; matrix 0, lambda_0 = %+.12f %+.12fi\n", failed, batch,
              wr[0], wi[0]);

  // ---- device API: data already on the GPU (no copies inside the call) ----
  double *d_a, *d_wr, *d_wi;
  int* d_info;
  cudaMalloc(&d_a, sizeof(double) * a.size());
  cudaMalloc(&d_wr, sizeof(double) * wr.size());
  cudaMalloc(&d_wi, sizeof(double) * wi.size());
  cudaMalloc(&d_info, sizeof(int) * batch);
  cudaMemcpy(d_a, a.data(), sizeof(double) * a.size(), cudaMemcpyHostToDevice);
  lcu::Options opt;  // defaults: storage policy "auto", automatic threads per block
  failed = lcu::dgeev_eigvals_batched_device(batch, n, d_a, n, stride_a, d_wr, d_wi, stride_w, d_info, opt);
  std::vector<double> wr2(wr.size());
  cudaMemcpy(wr2.data(), d_wr, sizeof(double) * wr2.size(), cudaMemcpyDeviceToHost);
  std::printf("device API: %d matrices with info != 0; same result as the host API: %s\n", failed,
              wr2 == wr ? "yes" : "no");

  // Matrices with info > 0 (DLAHQR did not converge) would be recomputed with a vendor dgeev:
  std::vector<int> idx(batch);
  const int nfail = lcu::failed_indices(batch, info.data(), idx.data());
  std::printf("%d matrices to recompute on the host\n", nfail);
  cudaFree(d_a); cudaFree(d_wr); cudaFree(d_wi); cudaFree(d_info);
  return failed == 0 ? 0 : 1;
}
