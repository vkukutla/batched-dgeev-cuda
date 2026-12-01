// MSVC == MinGW link for the large-N cases. Reads the file written by
//   test_global_path.exe --large --dump FILE
// (CPU core compiled by MSVC /fp:strict, which the GPU global path matched bit
// for bit), regenerates each case (family "<name>_s<seed>", n) here with the
// MinGW -ffp-contract=off build and compares wr/wi/info bits.
//
//   g++ -std=c++17 -O2 -ffp-contract=off -Iinclude -Itests/common -o global_path_mingw_check.exe tests/gpu/global_path_mingw_check.cpp
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "generators.hpp"
#include "lapack_cpp/lapack_cpp.hpp"

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s dumpfile\n", argv[0]); return 2; }
  std::FILE* f = std::fopen(argv[1], "r");
  if (!f) { std::perror("open"); return 2; }
  char name[256];
  int n, info, lines = 0, bad = 0;
  while (std::fscanf(f, "%255s %d %d", name, &n, &info) == 3) {
    std::vector<unsigned long long> wr(n), wi(n);
    std::vector<double> a((size_t)n * n);
    for (size_t i = 0; i < a.size(); ++i) {
      unsigned long long b;
      if (std::fscanf(f, "%llx", &b) != 1) { std::fprintf(stderr, "truncated\n"); return 2; }
      std::memcpy(&a[i], &b, 8);
    }
    for (int i = 0; i < n; ++i)
      if (std::fscanf(f, "%llx %llx", &wr[i], &wi[i]) != 2) { std::fprintf(stderr, "truncated\n"); return 2; }
    std::vector<double> w(n, -7777.0), wi_(n, -7777.0), work(lapack_cpp::dgeev_eigvals_workspace(n) + 1);
    const int inf = lapack_cpp::dgeev_eigvals(n, a.data(), n, w.data(), wi_.data(), work.data());
    bool ok = inf == info;
    for (int i = 0; i < n && ok; ++i) ok = tu::bits_of(w[i]) == wr[i] && tu::bits_of(wi_[i]) == wi[i];
    ++lines;
    if (!ok) { ++bad; std::printf("MISMATCH %s n=%d info %d vs %d\n", name, n, inf, info); }
  }
  std::printf("global_path_mingw_check: %d cases, %d mismatches -> %s\n", lines, bad, bad ? "FAIL" : "PASS");
  return bad != 0;
}
