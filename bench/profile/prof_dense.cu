// prof_dense: a minimal driver of the dense batched kernel for Nsight Compute and for the n = 128 batch-size study.
// One configuration per process, so that ncu can be pointed at it (kernel names k_dgeev_eigvals<true|false>).
//
//   prof_dense --n 80 --batch 14400 [--gen dpr1] [--storage auto|shared|global] [--threads 0] [--bpl 0]
//              [--warmup 1] [--reps 3] [--csv FILE] [--tag TEXT]
//
// Prints the plan the library chose (storage path, threads per block, resident blocks per SM, blocks per launch, number of
// launches) and the median kernel-only time per matrix (device API, data resident, same protocol as
// bench_gpu_eigvals --sweep). The library is the unmodified cuda/dgeev_eigvals_batched.cu.
// Build: scripts/profile/build_gpu.sh.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "generators.hpp"
#include "dgeev_eigvals_batched.cuh"

namespace lc = lapack_cpp;
using Clock = std::chrono::steady_clock;

#define CK(call)                                                                                  \
  do {                                                                                            \
    cudaError_t e_ = (call);                                                                      \
    if (e_ != cudaSuccess) {                                                                      \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, cudaGetErrorString(e_)); \
      std::exit(3);                                                                               \
    }                                                                                             \
  } while (0)

int main(int argc, char** argv) {
  int n = 80, batch = 14400, T = 0, bpl = 0, warmup = 1, reps = 3;
  std::string genname = "dpr1", storage = "auto", csv, tag;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto nx = [&]() { return i + 1 < argc ? argv[++i] : (char*)"0"; };
    if (a == "--n") n = std::atoi(nx());
    else if (a == "--batch") batch = std::atoi(nx());
    else if (a == "--gen") genname = nx();
    else if (a == "--storage") storage = nx();
    else if (a == "--threads") T = std::atoi(nx());
    else if (a == "--bpl") bpl = std::atoi(nx());
    else if (a == "--warmup") warmup = std::atoi(nx());
    else if (a == "--reps") reps = std::atoi(nx());
    else if (a == "--csv") csv = nx();
    else if (a == "--tag") tag = nx();
    else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
  }
  const std::string want = genname == "dpr1" ? "dpr1_lin_s1_d1" : genname == "random" ? "random_normal" : genname;
  const gen::Family* fam = nullptr;
  for (const gen::Family& f : gen::families())
    if (f.name == want) fam = &f;
  if (!fam) { std::fprintf(stderr, "family %s not found\n", want.c_str()); return 2; }
  const std::size_t nn = (std::size_t)n * n;
  std::vector<double> A(nn * batch);
  for (int m = 0; m < batch; ++m) {
    const gen::TestMatrix tm = fam->make(n, (std::uint64_t)m);
    std::copy(tm.a.begin(), tm.a.begin() + nn, A.begin() + m * nn);
  }
  double *da, *dwr, *dwi;
  int* dinfo;
  CK(cudaMalloc(&da, A.size() * sizeof(double)));
  CK(cudaMalloc(&dwr, sizeof(double) * (size_t)n * batch));
  CK(cudaMalloc(&dwi, sizeof(double) * (size_t)n * batch));
  CK(cudaMalloc(&dinfo, sizeof(int) * batch));
  CK(cudaMemcpy(da, A.data(), A.size() * sizeof(double), cudaMemcpyHostToDevice));

  lc::cuda::Options opt;
  opt.storage = storage == "shared" ? lc::cuda::kStorageShared : storage == "global" ? lc::cuda::kStorageGlobal : lc::cuda::kStorageAuto;
  opt.threads_per_block = T;
  opt.blocks_per_launch = bpl;
  int bl = 0;
  const int resident = lc::cuda::dgeev_eigvals_resident_blocks(n, batch, opt, &bl);
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  std::printf("prof_dense %s: %s, n=%d batch=%d gen=%s storage=%s threads=%d; resident blocks %d (%d SMs), blocks per launch %d, launches %d\n",
              tag.c_str(), prop.name, n, batch, want.c_str(), storage.c_str(), T, resident, prop.multiProcessorCount, bl,
              bl > 0 ? (batch + bl - 1) / bl : 1);
  std::vector<double> ts;
  for (int r = -warmup; r < reps; ++r) {
    const auto t0 = Clock::now();
    const int rc = lc::cuda::dgeev_eigvals_batched_device(batch, n, da, n, (std::ptrdiff_t)nn, dwr, dwi, n, dinfo, opt);
    CK(cudaDeviceSynchronize());
    const double t = std::chrono::duration<double>(Clock::now() - t0).count();
    if (rc < 0) { std::fprintf(stderr, "kernel call failed: %d\n", rc); return 3; }
    if (r >= 0) ts.push_back(t);
  }
  std::sort(ts.begin(), ts.end());
  const double med = ts.empty() ? 0.0 : ts[ts.size() / 2];
  std::printf("  median %.3f us/matrix (min %.3f max %.3f) over %zu runs\n", 1e6 * med / batch,
              ts.empty() ? 0.0 : 1e6 * ts.front() / batch, ts.empty() ? 0.0 : 1e6 * ts.back() / batch, ts.size());
  if (!csv.empty()) {
    std::FILE* f = std::fopen(csv.c_str(), "a");
    if (f) {
      std::fprintf(f, "%s,%d,%d,%s,%d,%d,%d,%d,%.4f\n", tag.c_str(), n, batch, storage.c_str(), T, resident, bl,
                   bl > 0 ? (batch + bl - 1) / bl : 1, 1e6 * med / batch);
      std::fclose(f);
    }
  }
  return 0;
}
