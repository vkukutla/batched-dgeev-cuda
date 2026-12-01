#pragma once
// The fixed input set of the cross-build bit-identity runs (dense_digest.cpp for
// CPU builds, dense_gpu_run.cu for the GPU): the matrices of the .bin files named
// on the command line (format of bench/cpu_ref_bench.cpp), then every family of
// tests/common/generators.hpp for n in {3,16,40,80,130}, seeds 0..4.
// Both programs walk exactly this sequence, so their dumps are comparable byte for byte.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#include "generators.hpp"

namespace dinp {

// callback(source, n, count, A): `count` matrices of order n, concatenated, lda = n.
using Group = std::function<void(const std::string& source, int n, int count, const double* A)>;

inline bool for_each_group(const std::vector<std::string>& files, bool families, const Group& cb) {
  for (const std::string& path : files) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { std::perror(path.c_str()); return false; }
    int hdr[2];
    if (std::fread(hdr, sizeof(int), 2, f) != 2) return false;
    const int n = hdr[0], cnt = hdr[1];
    std::vector<double> A((size_t)n * n * cnt);
    if (std::fread(A.data(), sizeof(double), A.size(), f) != A.size()) return false;
    std::fclose(f);
    cb(path.substr(path.find_last_of("/\\") + 1), n, cnt, A.data());
  }
  if (families) {
    for (const gen::Family& fa : gen::families()) {
      for (int n : {3, 16, 40, 80, 130}) {
        if (n > fa.max_n) continue;
        std::vector<double> A;
        int cnt = 0;
        for (int seed = 0; seed < 5; ++seed) {
          const gen::TestMatrix tm = fa.make(n, (std::uint64_t)seed);
          if (tm.n != n) continue;
          A.insert(A.end(), tm.a.begin(), tm.a.begin() + (size_t)n * n);
          ++cnt;
        }
        if (cnt) cb("family:" + fa.name, n, cnt, A.data());
      }
    }
  }
  return true;
}

}  // namespace dinp
