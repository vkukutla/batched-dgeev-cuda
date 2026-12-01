// phase_profile: where the cycles of one matrix go, measured inside the dense kernel with clock64() by thread 0 of every
// block (the DGEEV_GPU_PROFILE instrumentation of cuda/dgeev_eigvals_batched.cu, which the build compiles from a COPY
// of that file with -DDGEEV_GPU_PROFILE; cuda/ is not edited). Replaces the former phase table, whose source was not kept.
//
//   phase_profile --n 80 --batch 14400 [--storage auto|shared|global] [--threads 0] [--reps 3] [--csv FILE] [--tag T]
//
// Phases (cycles per matrix, summed over the blocks and divided by the batch; thread 0's clock, so barrier waits are
// included): total, load+anrm, dgebal (permutation and scaling), dgehd2 (Hessenberg reduction), qr (DLAHQR) with its parts
// find_split, shifts+find_start, reflector, apply_left, apply_right (the last three are summed over the bulge-chase steps),
// plus the counts of QR iterations and bulge-chase steps per matrix. It also reports the uninstrumented kernel time of the
// same batch (the instrumented run itself is timed: compare with prof_dense for the perturbation), and a consistency check:
// block residency per matrix / (SMs x resident blocks per SM) must equal the kernel time per matrix when the GPU is full.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "generators.hpp"
#include "dgeev_eigvals_batched.cuh"

namespace lapack_cpp {
namespace cuda {
void reset_profile();  // appended to the instrumented copy by scripts/profile/build_gpu.sh
void get_profile(unsigned long long* h16);
}  // namespace cuda
}  // namespace lapack_cpp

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
  int n = 80, batch = 14400, T = 0, reps = 3;
  std::string genname = "dpr1", storage = "auto", csv, tag;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto nx = [&]() { return i + 1 < argc ? argv[++i] : (char*)"0"; };
    if (a == "--n") n = std::atoi(nx());
    else if (a == "--batch") batch = std::atoi(nx());
    else if (a == "--gen") genname = nx();
    else if (a == "--storage") storage = nx();
    else if (a == "--threads") T = std::atoi(nx());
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
  int bl = 0;
  const int resident = lc::cuda::dgeev_eigvals_resident_blocks(n, batch, opt, &bl);
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  int clk_khz = 0;
  cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, 0);
  const int occ = resident / prop.multiProcessorCount;

  auto run = [&]() {
    const auto t0 = Clock::now();
    const int rc = lc::cuda::dgeev_eigvals_batched_device(batch, n, da, n, (std::ptrdiff_t)nn, dwr, dwi, n, dinfo, opt);
    CK(cudaDeviceSynchronize());
    if (rc < 0) { std::fprintf(stderr, "kernel call failed: %d\n", rc); std::exit(3); }
    return std::chrono::duration<double>(Clock::now() - t0).count();
  };
  std::vector<double> ts;
  run();  // warm-up
  for (int r = 0; r < reps; ++r) {
    lc::cuda::reset_profile();
    ts.push_back(run());
  }
  std::sort(ts.begin(), ts.end());
  const double med = ts[ts.size() / 2];
  unsigned long long h[16];
  lc::cuda::get_profile(h);  // of the last run
  const double B = (double)batch;
  const double tot = h[0] / B;
  const double clk = clk_khz * 1e3;
  std::printf("phase_profile %s: %s, n=%d batch=%d gen=%s storage=%s threads=%d, resident blocks/SM %d, blocks/launch %d\n", tag.c_str(),
              prop.name, n, batch, want.c_str(), storage.c_str(), T, occ, bl);
  std::printf("  instrumented kernel time %.3f us/matrix (median of %d); nominal SM clock %.0f MHz\n", 1e6 * med / B, reps, clk / 1e6);
  struct P { const char* name; int idx; };
  const P ps[] = {{"load+anrm", 1}, {"dgebal (perm + scaling)", 2}, {"  of which permutation", 12}, {"dgehd2 (Hessenberg)", 3},
                  {"dlahqr (QR iteration)", 4}, {"  find_split", 5}, {"  shifts + find_start", 6},
                  {"  reflector", 7}, {"  apply_left", 8}, {"  apply_right", 9}};
  std::printf("  %-26s %14s %9s\n", "phase", "cycles/matrix", "of total");
  std::printf("  %-26s %14.0f %8.1f%%\n", "total (block residency)", tot, 100.0);
  for (const P& p : ps) std::printf("  %-26s %14.0f %8.1f%%\n", p.name, h[p.idx] / B, 100.0 * h[p.idx] / (double)h[0]);
  std::printf("  QR iterations per matrix %.1f, bulge-chase steps per matrix %.1f\n", h[11] / B, h[10] / B);
  std::printf("  check: residency / (SMs x blocks per SM) = %.3f us/matrix implied by the cycle sum (a full GPU; compare the kernel time above)\n",
              1e6 * tot / clk / (double)(prop.multiProcessorCount * std::max(occ, 1)));
  if (!csv.empty()) {
    std::FILE* f = std::fopen(csv.c_str(), "a");
    if (f) {
      std::fprintf(f, "%s,%d,%d,%s,%d,%d,%.4f,%.0f", tag.c_str(), n, batch, storage.c_str(), T, occ, 1e6 * med / B, tot);
      for (const P& p : ps) std::fprintf(f, ",%.0f", h[p.idx] / B);
      std::fprintf(f, ",%.2f,%.2f\n", h[11] / B, h[10] / B);
      std::fclose(f);
    }
  }
  return 0;
}
