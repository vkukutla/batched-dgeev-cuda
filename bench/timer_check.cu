// Validation of the timers used by the benchmarks of this repository.
//
// Every benchmark measures with std::chrono::steady_clock on the host around the work and a cudaDeviceSynchronize
// (bench_gpu_eigvals, bench_ea, bench_multigpu, ... use the same pattern, "Clock = std::chrono::steady_clock").
// This program checks, against references that do not depend on that clock, that those measurements are
// trustworthy at the durations the benchmarks produce (1 ms to a few seconds per timed region):
//
//   1. the host clock itself: steady_clock is monotonic, has a resolution far below 1 us, and advances at the rate
//      of system_clock (and of the OS sleep) within 0.5 % over 300 ms;
//   2. the device: a spin kernel that busy-waits T nanoseconds on the GPU's own %globaltimer. The wall time measured
//      the benchmark way (steady_clock around launch + cudaDeviceSynchronize) and the cudaEvent time must both
//      equal T up to a small constant overhead, for T = 1 ms ... 200 ms; the benchmark way must not differ
//      from the cudaEvent time by more than a launch overhead that is a negligible fraction of a 14,400-matrix batch;
//   3. the overhead floor: the cost of an empty launch + synchronize, which is what a timed region pays at minimum.
//
// Exit status 0 iff all checks hold. Output is a table plus PASS/FAIL lines (raw log: results/*/raw/timer_check.txt).
//
//   nvcc -std=c++17 -O2 -arch=sm_80 bench/timer_check.cu -o timer_check && ./timer_check
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

using Clock = std::chrono::steady_clock;

#define CK(x)                                                                       \
  do {                                                                              \
    cudaError_t e_ = (x);                                                           \
    if (e_ != cudaSuccess) {                                                        \
      std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      return 2;                                                                     \
    }                                                                               \
  } while (0)

__global__ void spin_ns(unsigned long long ns) {
  unsigned long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  } while (t - t0 < ns);
}
__global__ void empty_kernel() {}

static double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

int main() {
  int fails = 0;
  auto check = [&](bool ok, const char* what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++fails;
  };

  // ---- 1. host clock ----
  {
    bool mono = true;
    auto prev = Clock::now();
    for (int i = 0; i < 1000000; ++i) {
      auto now = Clock::now();
      if (now < prev) mono = false;
      prev = now;
    }
    double min_tick = 1e9;  // smallest nonzero difference of consecutive readings, ns
    for (int i = 0; i < 100000; ++i) {
      auto a = Clock::now(), b = Clock::now();
      while (b == a) b = Clock::now();
      min_tick = std::min(min_tick, std::chrono::duration<double, std::nano>(b - a).count());
    }
    const auto s0 = std::chrono::system_clock::now();
    const auto c0 = Clock::now();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const double dc = std::chrono::duration<double, std::milli>(Clock::now() - c0).count();
    const double ds = std::chrono::duration<double, std::milli>(std::chrono::system_clock::now() - s0).count();
    std::printf("host clock: smallest tick %.0f ns, steady %.3f ms vs system %.3f ms over a 300 ms sleep\n", min_tick,
                dc, ds);
    check(mono, "steady_clock is monotonic over 10^6 readings");
    check(min_tick < 1000.0, "steady_clock resolution is below 1 us");
    check(std::fabs(dc - ds) < 0.005 * 300.0, "steady_clock and system_clock agree within 0.5 % over 300 ms");
    check(dc >= 299.0 && dc < 330.0, "a 300 ms sleep is timed as 299..330 ms");
  }

  // ---- 2. device: wall time (the benchmark method) and cudaEvent time against a known on-GPU duration ----
  int dev = 0;
  CK(cudaGetDevice(&dev));
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, dev));
  std::printf("device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  spin_ns<<<1, 1>>>(1000000ull);  // warm-up
  CK(cudaDeviceSynchronize());
  std::printf("%10s %14s %14s %14s %12s\n", "target ms", "wall ms", "event ms", "wall-event ms", "wall/target");
  const double targets_ms[] = {1.0, 2.0, 10.0, 50.0, 200.0};
  double worst_rel_wall = 0, worst_rel_event = 0, worst_gap = 0;
  for (double T : targets_ms) {
    std::vector<double> wall, ev;
    for (int rep = 0; rep < 7; ++rep) {
      const auto t0 = Clock::now();
      CK(cudaEventRecord(e0));
      spin_ns<<<1, 1>>>(static_cast<unsigned long long>(T * 1e6));
      CK(cudaEventRecord(e1));
      CK(cudaDeviceSynchronize());
      wall.push_back(ms_since(t0));
      float f = 0;
      CK(cudaEventElapsedTime(&f, e0, e1));
      ev.push_back(f);
    }
    std::sort(wall.begin(), wall.end());
    std::sort(ev.begin(), ev.end());
    const double w = wall[wall.size() / 2], e = ev[ev.size() / 2];
    std::printf("%10.1f %14.3f %14.3f %14.3f %12.4f\n", T, w, e, w - e, w / T);
    if (T >= 10.0) {  // the constant launch overhead is below 1 % only from about 10 ms upwards
      worst_rel_wall = std::max(worst_rel_wall, std::fabs(w - T) / T);
      worst_rel_event = std::max(worst_rel_event, std::fabs(e - T) / T);
    }
    worst_gap = std::max(worst_gap, w - e);
  }
  check(worst_rel_wall < 0.01, "wall time (steady_clock + cudaDeviceSynchronize) equals the on-GPU duration within 1 % for T >= 10 ms");
  check(worst_rel_event < 0.01, "cudaEvent time equals the on-GPU duration within 1 % for T >= 10 ms");
  check(worst_gap < 1.0, "wall time minus event time (launch + synchronize overhead) is below 1 ms at every duration");

  // ---- 3. overhead floor of a timed region ----
  {
    std::vector<double> t;
    for (int i = 0; i < 2000; ++i) {
      const auto t0 = Clock::now();
      empty_kernel<<<1, 1>>>();
      CK(cudaDeviceSynchronize());
      t.push_back(ms_since(t0) * 1000.0);
    }
    std::sort(t.begin(), t.end());
    std::printf("empty launch + cudaDeviceSynchronize: median %.1f us, 10th percentile %.1f us, 90th %.1f us\n",
                t[t.size() / 2], t[t.size() / 10], t[t.size() * 9 / 10]);
    // A 14,400-matrix batch of order 80 takes 367 ms on the A100 (25.5 us per matrix): the overhead is a few
    // thousandths of a percent of it. Require the median overhead to stay below 1 ms.
    check(t[t.size() / 2] < 1000.0, "median launch + synchronize overhead is below 1 ms");
    std::printf("note: at 1 ms the overhead floor is %.1f %% of the timed region; the benchmarks time >= 1000 matrices per call\n",
                100.0 * t[t.size() / 2] / 1000.0);
  }
  CK(cudaEventDestroy(e0));
  CK(cudaEventDestroy(e1));
  std::printf("%s\n", fails ? "TIMER CHECK FAILED" : "TIMER CHECK PASSED");
  return fails ? 1 : 0;
}
