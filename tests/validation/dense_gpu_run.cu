// GPU counterpart of dense_digest.cpp: runs the batched dense kernel on the same input set
// (dense_inputs.hpp) and prints the same FNV-1a digests / writes the same dump format
// (int32 n, int32 info, wr[n], wi[n] per matrix), so a GPU build can be compared with any CPU build.
//
// Bit-identity requires nvcc --fmad=false (and no --use_fast_math); the default
// FMA build is expected to differ in the last bits. Build (Windows, via scripts/build.ps1 or by hand):
//   nvcc -arch=sm_89 -std=c++17 -O2 --fmad=false -Iinclude -Itests/common -Icuda -Itests/validation \
//        -Xcompiler "/fp:strict /O2 /EHsc" tests/validation/dense_gpu_run.cu cuda/dgeev_eigvals_batched.cu
// Run: dense_gpu_run [--dump FILE] [--no-families] [--list FILE] [file.bin ...]
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "dense_inputs.hpp"
#include "dgeev_eigvals_batched.cuh"

namespace {
struct Fnv {
  std::uint64_t h = 1469598103934665603ull;
  void add(const void* p, size_t n) {
    const unsigned char* c = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) { h ^= c[i]; h *= 1099511628211ull; }
  }
};
}  // namespace

int main(int argc, char** argv) {
  bool fam = true;
  std::FILE* dump = nullptr;
  std::vector<std::string> files;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--dump" && i + 1 < argc) dump = std::fopen(argv[++i], "wb");
    else if (a == "--no-families") fam = false;
    else if (a == "--list" && i + 1 < argc) {  // newline-separated file names (command lines are length-limited on Windows)
      std::FILE* lf = std::fopen(argv[++i], "r");
      char line[4096];
      while (lf && std::fgets(line, sizeof line, lf)) {
        std::string t = line;
        while (!t.empty() && (t.back() == '\n' || t.back() == '\r')) t.pop_back();
        if (!t.empty()) files.push_back(t);
      }
      if (lf) std::fclose(lf);
    }
    else files.push_back(a);
  }
  std::vector<std::string> order;
  std::map<std::string, Fnv> per;
  long count = 0;
  int failures = 0;
  const bool ok = dinp::for_each_group(files, fam, [&](const std::string& src, int n, int cnt, const double* A) {
    if (!per.count(src)) order.push_back(src);
    Fnv& d = per[src];
    std::vector<double> a(A, A + (size_t)n * n * cnt), wr((size_t)n * cnt), wi((size_t)n * cnt);
    std::vector<int> info(cnt);
    const int rc = lapack_cpp::cuda::dgeev_eigvals_batched(cnt, n, a.data(), n, (std::ptrdiff_t)n * n, wr.data(), wi.data(),
                                                         n, info.data());
    if (rc < 0) { std::fprintf(stderr, "kernel failed (%d) on %s n=%d\n", rc, src.c_str(), n); ++failures; return; }
    for (int m = 0; m < cnt; ++m) {
      d.add(&info[m], sizeof(int));
      d.add(&wr[(size_t)m * n], sizeof(double) * n);
      d.add(&wi[(size_t)m * n], sizeof(double) * n);
      if (dump) {
        std::fwrite(&n, sizeof(int), 1, dump);
        std::fwrite(&info[m], sizeof(int), 1, dump);
        std::fwrite(&wr[(size_t)m * n], sizeof(double), n, dump);
        std::fwrite(&wi[(size_t)m * n], sizeof(double), n, dump);
      }
      ++count;
    }
  });
  if (!ok || failures) return 2;
  Fnv total;
  for (const std::string& s : order) {
    std::printf("%016llx %s\n", (unsigned long long)per[s].h, s.c_str());
    total.add(&per[s].h, sizeof per[s].h);
  }
  std::printf("TOTAL %016llx over %ld matrices\n", (unsigned long long)total.h, count);
  if (dump) std::fclose(dump);
  return 0;
}
