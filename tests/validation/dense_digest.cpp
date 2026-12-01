// Bit-identity digest of the CPU core across compilers and flags.
//
// Runs lapack_cpp::dgeev_eigvals (header-only, no LAPACK needed) on the input set of
// dense_inputs.hpp (the .bin files given on the command line, then every generator
// family at several orders) and prints an FNV-1a 64 digest of (info, wr bits, wi bits)
// per source and in total. With --dump FILE it also writes all results as raw bytes
// (int32 n, int32 info, wr[n], wi[n] per matrix) so that two builds can be compared with cmp(1).
// The GPU counterpart dense_gpu_run.cu writes the same format.
//
// Two builds are bit-identical iff their digests (and dumps) are equal.
//
// GCC:   g++ -std=c++17 -O2 -ffp-contract=off -Iinclude -Itests/common tests/validation/dense_digest.cpp
// MSVC:  cl /std:c++17 /EHsc /O2 /fp:strict /Iinclude /Itests/common tests/validation/dense_digest.cpp
// Run:   dense_digest [--dump FILE] [--no-families] [--list FILE] [file.bin ...]
//        dense_digest --write-inputs DIR     writes the generator families as DIR/<family>_n<N>.bin + DIR/inputs_list.txt
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "dense_inputs.hpp"
#include "lapack_cpp/dgeev_eigvals.hpp"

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
  std::string write_inputs;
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
    else if (a == "--write-inputs" && i + 1 < argc) write_inputs = argv[++i];
    else files.push_back(a);
  }
  if (!write_inputs.empty()) {
    // Materialise the generator families as .bin files (one per family and order) so that other builds (MSVC, nvcc)
    // read exactly these bits: std::normal_distribution & co. are implementation-defined, so a generator compiled
    // by another standard library produces different matrices.
    std::FILE* list = std::fopen((write_inputs + "/inputs_list.txt").c_str(), "w");
    const bool ok2 = dinp::for_each_group(files, fam, [&](const std::string& src, int n, int cnt, const double* A) {
      if (src.rfind("family:", 0) != 0) return;
      const std::string path = write_inputs + "/" + src.substr(7) + "_n" + std::to_string(n) + ".bin";
      if (std::FILE* f = std::fopen(path.c_str(), "wb")) {
        const int hdr[2] = {n, cnt};
        std::fwrite(hdr, sizeof(int), 2, f);
        std::fwrite(A, sizeof(double), (size_t)n * n * cnt, f);
        std::fclose(f);
        std::fprintf(list, "%s\n", path.c_str());
      }
    });
    std::fclose(list);
    return ok2 ? 0 : 2;
  }
  std::vector<std::string> order;
  std::map<std::string, Fnv> per;
  long count = 0;
  const bool ok = dinp::for_each_group(files, fam, [&](const std::string& src, int n, int cnt, const double* A) {
    if (!per.count(src)) order.push_back(src);
    Fnv& d = per[src];
    std::vector<double> w((size_t)n * n), wr(n), wi(n), work(lapack_cpp::dgeev_eigvals_workspace(n));
    for (int m = 0; m < cnt; ++m) {
      std::memcpy(w.data(), A + (size_t)n * n * m, sizeof(double) * (size_t)n * n);
      std::fill(wr.begin(), wr.end(), 0.0);  // entries a failing call leaves untouched stay 0 (the GPU runner starts from 0 too)
      std::fill(wi.begin(), wi.end(), 0.0);
      const int info = lapack_cpp::dgeev_eigvals(n, w.data(), n, wr.data(), wi.data(), work.data());
      d.add(&info, sizeof info);
      d.add(wr.data(), sizeof(double) * n);
      d.add(wi.data(), sizeof(double) * n);
      if (dump) {
        std::fwrite(&n, sizeof n, 1, dump);
        std::fwrite(&info, sizeof info, 1, dump);
        std::fwrite(wr.data(), sizeof(double), n, dump);
        std::fwrite(wi.data(), sizeof(double), n, dump);
      }
      ++count;
    }
  });
  if (!ok) return 2;
  Fnv total;
  for (const std::string& s : order) {
    std::printf("%016llx %s\n", (unsigned long long)per[s].h, s.c_str());
    total.add(&per[s].h, sizeof per[s].h);
  }
  std::printf("TOTAL %016llx over %ld matrices\n", (unsigned long long)total.h, count);
  if (dump) std::fclose(dump);
  return 0;
}
