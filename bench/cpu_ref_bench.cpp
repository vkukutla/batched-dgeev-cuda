// CPU reference timing on the matrices dumped by bench_gpu_eigvals --dump.
// Build with MinGW (fastest CPU reference): bench/Makefile or scripts/build.ps1 cpuref, i.e.
//   g++ -std=c++17 -O2 -ffp-contract=off -Iinclude -o cpu_ref_bench bench/cpu_ref_bench.cpp
// Run: cpu_ref_bench FILE [--batch B] [--reps 5] [--sustained-secs 30] [--rest 4] [--threads 0]
// File format: int32 n, int32 batch, then batch*n*n doubles (column major, lda = n).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "cpu_timing.hpp"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: cpu_ref_bench FILE [--batch B] [--reps R] [--sustained-secs S] [--rest S] [--threads T]\n");
    return 2;
  }
  int reps = 5, threads = 0, batch_cap = 0;
  double sust = 30, rest = 4;
  for (int i = 2; i < argc; ++i) {
    auto next = [&]() { return i + 1 < argc ? argv[++i] : (char*)"0"; };
    if (!std::strcmp(argv[i], "--reps")) reps = std::atoi(next());
    else if (!std::strcmp(argv[i], "--sustained-secs")) sust = std::atof(next());
    else if (!std::strcmp(argv[i], "--rest")) rest = std::atof(next());
    else if (!std::strcmp(argv[i], "--threads")) threads = std::atoi(next());
    else if (!std::strcmp(argv[i], "--batch")) batch_cap = std::atoi(next());
  }
  std::FILE* f = std::fopen(argv[1], "rb");
  if (!f) { std::perror("open"); return 2; }
  int hdr[2];
  if (std::fread(hdr, sizeof(int), 2, f) != 2) return 2;
  const int n = hdr[0];
  int batch = hdr[1];
  if (batch_cap > 0 && batch_cap < batch) batch = batch_cap;
  std::vector<double> A(static_cast<size_t>(n) * n * batch);
  if (std::fread(A.data(), sizeof(double), A.size(), f) != A.size()) return 2;
  std::fclose(f);
  const int hw = threads > 0 ? threads : static_cast<int>(std::thread::hardware_concurrency());
  std::printf("cpu_ref_bench (MinGW g++ -O2 -ffp-contract=off): %s n=%d batch=%d threads=%d\n", argv[1], n, batch, hw);
  cputime::report("mingw", A, batch, n, hw, reps, sust, rest);
  return 0;
}
