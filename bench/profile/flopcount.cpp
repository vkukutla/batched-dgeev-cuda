// flopcount: runs the port (lapack_cpp::dgeev_eigvals, one thread) on K matrices of a generator family, so that the number of
// floating-point instructions executed per matrix can be counted by valgrind/callgrind (scripts/profile/flopcount.sh,
// scripts/profile/count_flops.py). The matrices are always generated (two of them) so that the difference between a run with
// K = 0 and a run with K = 2 contains only the solver.
//   flopcount N K [family]            family defaults to dpr1_lin_s1_d1
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "bench_common.hpp"
#include "lapack_cpp/batched_cpu.hpp"

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: flopcount N K [family]\n"); return 2; }
  int n = std::atoi(argv[1]);
  const int K = std::atoi(argv[2]);
  const std::string gen = argc > 3 ? argv[3] : "dpr1_lin_s1_d1";
  int batch = 2;
  std::vector<double> mats;
  if (!bench::generate_batch(gen, n, batch, 1, mats)) return 2;
  std::vector<double> wr((std::size_t)n * batch), wi(wr.size());
  std::vector<int> info(batch);
  if (K > 0)
    lapack_cpp::dgeev_eigvals_batched(K, n, mats.data(), n, (std::ptrdiff_t)n * n, wr.data(), wi.data(), n, info.data(), 1);
  std::printf("n=%d K=%d info0=%d wr0=%.17g\n", n, K, K > 0 ? info[0] : -1, wr[0]);
  return 0;
}
