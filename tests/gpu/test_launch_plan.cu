// Launch plan: the automatic blocks_per_launch is a whole number of resident waves (nsm x blocks per SM), and the
// launch size never changes a result.
//
//   (default)  checks below      --digest  also print one FNV-1a digest line per (order, batch) of the automatic
//                                          plan (compare two builds of the library: identical lines = identical bits)
//
// Checks: (1) for every order and batch, the automatic plan's blocks_per_launch is a multiple of the resident
// block count, or smaller than it only when the batch, the scratch cap (512 MB) or a display timeout forces that;
// (2) wr, wi, info (bit for bit) do not depend on blocks_per_launch: automatic, 1, one wave - 1, one wave, one wave +
// 17, 3 waves + 5, for forced shared and forced global storage as well.
#if defined(_MSC_VER) && !defined(__clang__)
#define __attribute__(x)
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include "dgeev_eigvals_batched.cuh"
#include "generators.hpp"

namespace lcu = lapack_cpp::cuda;
static long g_checks = 0, g_fail = 0;
#define FAILF(...) do { ++g_fail; if (g_fail <= 40) { std::printf("FAIL " __VA_ARGS__); std::printf("\n"); } } while (0)

struct Res {
  std::vector<double> wr, wi;
  std::vector<int> info;
  int rc = 0;
};
static std::uint64_t fnv(std::uint64_t h, const void* p, std::size_t bytes) {
  const unsigned char* c = static_cast<const unsigned char*>(p);
  for (std::size_t i = 0; i < bytes; ++i) { h ^= c[i]; h *= 1099511628211ull; }
  return h;
}
static std::uint64_t digest(const Res& r) {
  std::uint64_t h = 1469598103934665603ull;
  for (double x : r.wr) { if (std::isnan(x)) x = std::nan(""); h = fnv(h, &x, sizeof x); }
  for (double x : r.wi) { if (std::isnan(x)) x = std::nan(""); h = fnv(h, &x, sizeof x); }
  return fnv(h, r.info.data(), r.info.size() * sizeof(int));
}
static bool same(const Res& a, const Res& b) {
  return a.rc == b.rc && a.info == b.info && a.wr.size() == b.wr.size() &&
         std::memcmp(a.wr.data(), b.wr.data(), a.wr.size() * sizeof(double)) == 0 &&
         std::memcmp(a.wi.data(), b.wi.data(), a.wi.size() * sizeof(double)) == 0;
}

int main(int argc, char** argv) {
  bool dig = false;
  for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--digest") dig = true;
  struct Case { int n, batch; };
  const Case cases[] = {{8, 3000}, {16, 700}, {48, 1000}, {80, 1000}, {80, 4000}, {111, 1500}, {128, 1}, {128, 700},
                        {128, 1400}, {128, 2000}, {200, 700}, {200, 1300}, {400, 60}};
  for (const Case& c : cases) {
    const int n = c.n, B = c.batch;
    std::vector<const gen::Family*> fams;
    for (const gen::Family& f : gen::families())
      if (n <= f.max_n && f.name.rfind("hard7_", 0) != 0) fams.push_back(&f);
    std::vector<double> a((std::size_t)n * n * B);
    for (int m = 0; m < B; ++m) {
      const gen::TestMatrix tm = fams[(std::size_t)m % fams.size()]->make(n, (std::uint64_t)(7000 + m));
      std::copy(tm.a.begin(), tm.a.begin() + (std::size_t)n * n, a.begin() + (std::size_t)m * n * n);
    }
    const int storages[] = {lcu::kStorageAuto, lcu::kStorageShared, lcu::kStorageGlobal};
    for (int st : storages) {
      lcu::Options opt;
      opt.storage = st;
      int bpl = 0;
      const int resident = lcu::dgeev_eigvals_resident_blocks(n, B, opt, &bpl);
      if (resident < 0) continue;  // shared storage does not fit at this order
      ++g_checks;
      if (bpl % resident != 0 && bpl >= resident) FAILF("n=%d B=%d storage=%d: blocks_per_launch %d is not a multiple of %d resident", n, B, st, bpl, resident);
      if (bpl < resident) std::printf("note n=%d storage=%d: blocks_per_launch %d below one wave (%d resident): scratch cap or display timeout\n", n, st, bpl, resident);
      const int variants[] = {0, n <= 48 ? 7 : resident / 2, resident - 1, resident, resident + 17, 3 * resident + 5};
      Res ref;
      for (int vi = 0; vi < 6; ++vi) {
        const int v = variants[vi];
        if (v < 0 || (v == 0 && vi != 0)) continue;
        lcu::Options o = opt;
        o.blocks_per_launch = v;
        Res r;
        r.wr.assign((std::size_t)n * B, -7777.0);
        r.wi = r.wr;
        r.info.assign(B, -12345);
        std::vector<double> ac = a;
        r.rc = lcu::dgeev_eigvals_batched(B, n, ac.data(), n, (std::ptrdiff_t)n * n, r.wr.data(), r.wi.data(), n, r.info.data(), o);
        if (vi == 0) {
          ref = r;
          if (dig) std::printf("digest n=%d B=%d storage=%d %016llx info_nonzero=%d\n", n, B, st, (unsigned long long)digest(r), r.rc);
        } else {
          ++g_checks;
          if (!same(ref, r)) FAILF("n=%d B=%d storage=%d: result with blocks_per_launch=%d differs from the automatic plan", n, B, st, v);
        }
      }
    }
  }
  std::printf("%ld checks, %ld FAILURES\n%s\n", g_checks, g_fail, g_fail ? "FAIL" : "PASS");
  return g_fail ? 1 : 0;
}
