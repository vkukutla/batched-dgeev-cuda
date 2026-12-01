#pragma once
// The CPU timing procedure, shared by bench_gpu_eigvals.cu (MSVC /fp:strict)
// and cpu_ref_bench.cpp (MinGW g++ -O2 -ffp-contract=off) so both measure the
// same way on the same matrices.
//
//   burst      the batch is run once after a rest period (default 4 s idle), so the
//              CPU starts cool and at full turbo. Median of `reps`.
//   sustained  back-to-back passes over the batch for `secs` seconds (default 30);
//              reports first pass, median, last pass. The median is the figure for a
//              workload that keeps all cores busy (e.g. an outer iteration loop).
// Matrices are copied before the clock starts (dgeev_eigvals_batched overwrites A).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "lapack_cpp/batched_cpu.hpp"

namespace cputime {

using Clock = std::chrono::steady_clock;

inline double med(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

struct Stat {
  double med = 0, min = 0, max = 0, first = 0, last = 0;
  int passes = 0;
};

inline Stat stat_of(const std::vector<double>& v) {
  Stat s;
  s.med = med(v);
  s.min = *std::min_element(v.begin(), v.end());
  s.max = *std::max_element(v.begin(), v.end());
  s.first = v.front();
  s.last = v.back();
  s.passes = static_cast<int>(v.size());
  return s;
}

// One timed pass over `count` matrices starting at matrix 0 of A.
inline double one_pass(const std::vector<double>& A, std::vector<double>& work, std::vector<double>& wr,
                       std::vector<double>& wi, std::vector<int>& info, int count, int n, int threads) {
  const std::ptrdiff_t sa = static_cast<std::ptrdiff_t>(n) * n;
  std::memcpy(work.data(), A.data(), sizeof(double) * static_cast<size_t>(sa) * count);
  const auto t0 = Clock::now();
  lapack_cpp::dgeev_eigvals_batched(count, n, work.data(), n, sa, wr.data(), wi.data(), n, info.data(), threads);
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

// Returns seconds per pass over `count` matrices.
inline Stat burst(const std::vector<double>& A, int count, int n, int threads, int reps, double rest_s) {
  std::vector<double> work(static_cast<size_t>(n) * n * count), wr(static_cast<size_t>(n) * count), wi(wr);
  std::vector<int> info(count);
  std::vector<double> ts;
  one_pass(A, work, wr, wi, info, std::min(count, 64), n, threads);  // code/page warm-up on a few matrices
  for (int r = 0; r < reps; ++r) {
    std::this_thread::sleep_for(std::chrono::duration<double>(rest_s));
    ts.push_back(one_pass(A, work, wr, wi, info, count, n, threads));
  }
  return stat_of(ts);
}

inline Stat sustained(const std::vector<double>& A, int count, int n, int threads, double secs, int min_passes) {
  std::vector<double> work(static_cast<size_t>(n) * n * count), wr(static_cast<size_t>(n) * count), wi(wr);
  std::vector<int> info(count);
  std::vector<double> ts;
  const auto t_start = Clock::now();
  while (static_cast<int>(ts.size()) < min_passes ||
         std::chrono::duration<double>(Clock::now() - t_start).count() < secs)
    ts.push_back(one_pass(A, work, wr, wi, info, count, n, threads));
  return stat_of(ts);
}

// Prints the CPU block (us per matrix) in a fixed format that the report parses.
inline void report(const char* tag, const std::vector<double>& A, int batch, int n, int hw_threads, int reps,
                   double sust_secs, double rest_s) {
  const int b1 = std::min(batch, 1000);  // one thread: 1000 matrices (~10 s) is plenty
  const Stat s1 = burst(A, b1, n, 1, std::max(3, reps / 2), rest_s);
  std::printf("CPU[%s] 1 thread, burst (%d matrices): median %.1f us/matrix (min %.1f max %.1f)\n", tag, b1,
              1e6 * s1.med / b1, 1e6 * s1.min / b1, 1e6 * s1.max / b1);
  const Stat bN = burst(A, batch, n, hw_threads, reps, rest_s);
  std::printf("CPU[%s] %d threads, burst (rest %.0f s, %d matrices): median %.1f us/matrix (min %.1f max %.1f)\n", tag,
              hw_threads, rest_s, batch, 1e6 * bN.med / batch, 1e6 * bN.min / batch, 1e6 * bN.max / batch);
  const Stat sN = sustained(A, batch, n, hw_threads, sust_secs, 5);
  std::printf("CPU[%s] %d threads, sustained (%d passes, %.0f s): median %.1f us/matrix (first %.1f last %.1f min %.1f "
              "max %.1f)\n", tag, hw_threads, sN.passes, sust_secs, 1e6 * sN.med / batch, 1e6 * sN.first / batch,
              1e6 * sN.last / batch, 1e6 * sN.min / batch, 1e6 * sN.max / batch);
  std::fflush(stdout);
}

}  // namespace cputime
