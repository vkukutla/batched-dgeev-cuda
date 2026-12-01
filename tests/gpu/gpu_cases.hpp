#pragma once
// The case pool shared by the MinGW dumper and the GPU test.
//
// A "pool item" is one matrix (n, lda, padded column-major data) with a name.
// The pool is the generator families of tests/common/generators.hpp (DPR1 variants, hard7,
// random, legacy, the edge-case families) plus the fixed n=0/1/2 cases, swept
// over a list of N that covers 0..80 and the thresholds that matter. The
// same enumeration runs in the dumper (MinGW, reference LAPACK for the
// condition bounds) and in the test (MSVC) so file and in-process cases agree.
//
// Host-only; header-only. MSVC does not know __attribute__, which
// tests/common/test_util.hpp uses for printf format checking.
#if defined(_MSC_VER) && !defined(__clang__)
#define __attribute__(x)
#endif
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "generators.hpp"

namespace gputest {

struct PoolItem {
  std::string name;
  int n = 0;
  int lda = 1;
  std::vector<double> a;  // lda * max(n,1), padding rows hold N(0,1) values
  bool nonfinite = false;
};

// N values: all of 0..24, then thresholds and a stride-3 sweep up to nmax.
inline std::vector<int> sweep_sizes(int nmax) {
  std::vector<int> v;
  for (int n = 0; n <= 24 && n <= nmax; ++n) v.push_back(n);
  for (int n = 27; n <= nmax; n += 3) v.push_back(n);
  for (int n : {31, 32, 33, 48, 49, 50, 63, 64, 65, 74, 75, 76, 79, 80, 96})
    if (n <= nmax) v.push_back(n);
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
  return v;
}

// seeds per size: several for small N, few for big (80x80 matrices dominate the file size)
inline int seeds_for(int n) { return n <= 16 ? 3 : n <= 50 ? 2 : 1; }

inline std::vector<PoolItem> build_pool(int nmax) {
  std::vector<PoolItem> pool;
  for (const gen::Family& fam : gen::families()) {
    for (int n : sweep_sizes(nmax)) {
      if (n > fam.max_n) continue;
      for (int seed = 0; seed < seeds_for(n); ++seed) {
        const gen::TestMatrix tm = fam.make(n, static_cast<std::uint64_t>(seed));
        const int lda0 = n > 1 ? n : 1;
        const int lda = (seed % 3 == 2) ? lda0 + 3 : lda0;  // every third seed has lda > n
        PoolItem it;
        it.name = tm.name + "_s" + std::to_string(seed);
        it.n = n;
        it.lda = lda;
        it.a = gen::padded(tm, lda, static_cast<std::uint64_t>(seed));
        it.nonfinite = tm.nonfinite;
        pool.push_back(std::move(it));
      }
    }
  }
  for (const gen::TestMatrix& tm : gen::fixed_edge_cases()) {
    const int lda0 = tm.n > 1 ? tm.n : 1;
    for (int lda : {lda0, lda0 + 2}) {
      PoolItem it;
      it.name = tm.name + (lda == lda0 ? "" : "_ldapad");
      it.n = tm.n;
      it.lda = lda;
      it.a = gen::padded(tm, lda, 99);
      it.nonfinite = tm.nonfinite;
      pool.push_back(std::move(it));
    }
  }
  return pool;
}

}  // namespace gputest
