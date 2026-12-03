// One batch split between CPU and GPU, compared by digest with the same batch on one device.
//
// For each (family, n, batch) the batch is solved four ways:
//   cpu            lapack_cpp::dgeev_eigvals_batched (all matrices on host threads)
//   gpu            dgeev_eigvals_batched_multigpu on device 0 (all matrices on the GPU)
//   split-static   dgeev_eigvals_batched_hybrid, kSplitStatic, cpu_share 0.5: CPU gets the first half, GPU the rest
//   split-dynamic  the same call with the default work stealing
// and each run prints one 64-bit digest of the exact bits of (info, wr, wi) of all matrices in batch order
// (per matrix lapack_cpp::selftest::digest, FNV-1a; the per-matrix digests are folded the same way; NaN payloads
// are not normalised), with the number of matrices each device solved. PASS = the four digests agree in every
// case and both devices solved matrices in every split run. Build with --fmad=false (scripts/build.ps1 splitbatch).
#if defined(_MSC_VER) && !defined(__clang__)
#define __attribute__(x)
#endif
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>
#include "dgeev_eigvals_batched.cuh"
#include "dgeev_eigvals_multigpu.cuh"
#include "generators.hpp"
#include "lapack_cpp/batched_cpu.hpp"
#include "lapack_cpp/selftest.hpp"

namespace lc = lapack_cpp;
namespace lcu = lapack_cpp::cuda;

struct Out {
  std::vector<double> wr, wi;
  std::vector<int> info;
  Out(int batch, int n) : wr((size_t)batch * n, -7777.0), wi(wr), info(batch, -12345) {}
};

static std::uint64_t batch_digest(int n, const Out& o) {
  std::uint64_t h = 0xcbf29ce484222325ull;
  for (size_t m = 0; m < o.info.size(); ++m) {
    const std::uint64_t d = lc::selftest::digest(n, o.wr.data() + m * n, o.wi.data() + m * n, o.info[m]);
    for (int b = 0; b < 8; ++b) h = (h ^ ((d >> (8 * b)) & 0xffu)) * 0x100000001b3ull;
  }
  return h;
}

int main() {
  cudaDeviceProp p;
  if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) { std::printf("no CUDA device\n"); return 2; }
  int runtime = 0;
  cudaRuntimeGetVersion(&runtime);
  const int hw = (int)std::thread::hardware_concurrency();
  const int host_ok = lc::check_bit_identical_build() ? 1 : 0;
  const int dev_bits = lcu::check_bit_identical_build();
  std::printf("test_split_batch: %s (sm_%d%d), CUDA runtime %d, %d host threads\n", p.name, p.major, p.minor, runtime, hw);
  std::printf("bit-identity self-test: host %s, device %d (0 = identical)\n", host_ok ? "identical" : "NOT identical", dev_bits);
  if (!host_ok || dev_bits != 0) { std::printf("FAIL\n"); return 1; }

  struct Case { int n, batch; };
  const Case cases[] = {{32, 14400}, {75, 14400}, {80, 14400}, {128, 2000}, {200, 2000}};
  const char* families[] = {"dpr1_lin_s1_d1", "random_normal"};
  const int dev0 = 0;
  int runs = 0, bad = 0;

  for (const char* fname : families) {
    const gen::Family* fam = nullptr;
    for (const gen::Family& f : gen::families())
      if (f.name == fname) fam = &f;
    if (!fam) { std::printf("family %s missing\nFAIL\n", fname); return 1; }
    for (const Case& c : cases) {
      const int n = c.n, B = c.batch;
      const std::ptrdiff_t sa = (std::ptrdiff_t)n * n;
      std::vector<double> a((size_t)sa * B);
      lc::parallel_for_dynamic(B, hw, 1, [&](int, int m) {
        const gen::TestMatrix t = fam->make(n, (std::uint64_t)m);  // lda == n
        std::copy(t.a.begin(), t.a.begin() + sa, a.begin() + m * sa);
      });
      std::uint64_t ref = 0;
      auto report = [&](const char* mode, const Out& o, int rc, long long cpu, long long gpu) {
        const std::uint64_t h = batch_digest(n, o);
        if (runs % 4 == 0) ref = h;
        const bool split = cpu >= 0 && std::string(mode).rfind("split", 0) == 0;
        const bool ok = rc >= 0 && h == ref && cpu + gpu == B && (!split || (cpu > 0 && gpu > 0));
        bad += !ok;
        ++runs;
        std::printf("%-15s n=%3d batch=%5d %-13s cpu=%5lld gpu=%5lld info!=0: %d digest %016llx %s\n", fname, n, B, mode,
                    cpu, gpu, rc, (unsigned long long)h, ok ? "same" : "DIFFERENT");
        std::fflush(stdout);
      };
      {
        Out o(B, n);
        std::vector<double> copy = a;  // the CPU driver takes a non-const A
        const int rc = lc::dgeev_eigvals_batched(B, n, copy.data(), n, sa, o.wr.data(), o.wi.data(), n, o.info.data());
        report("cpu", o, rc, B, 0);
      }
      {
        Out o(B, n);
        lcu::MultiGpuStats st;
        lcu::MultiGpuOptions mo;
        mo.stats = &st;
        const int rc = lcu::dgeev_eigvals_batched_multigpu(B, n, a.data(), n, sa, o.wr.data(), o.wi.data(), n, o.info.data(), &dev0, 1, mo);
        report("gpu", o, rc, 0, st.device_matrices.empty() ? 0 : st.device_matrices[0]);
      }
      for (int split : {lcu::kSplitStatic, lcu::kSplitDynamic}) {
        Out o(B, n);
        lcu::MultiGpuStats st;
        lcu::HybridOptions ho;
        ho.multi.stats = &st;
        ho.split = split;
        ho.cpu_share = 0.5;
        const int rc = lcu::dgeev_eigvals_batched_hybrid(B, n, a.data(), n, sa, o.wr.data(), o.wi.data(), n, o.info.data(), &dev0, 1, ho);
        report(split == lcu::kSplitStatic ? "split-static" : "split-dynamic", o, rc, st.cpu_matrices,
               st.device_matrices.empty() ? 0 : st.device_matrices[0]);
      }
    }
  }
  lcu::multigpu_release_buffers();
  std::printf("%d runs, %d bad\n%s\n", runs, bad, bad == 0 ? "PASS" : "FAIL");
  return bad == 0 ? 0 : 1;
}
