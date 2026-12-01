// Digest of the multishift driver's outputs, to compare compilers (MinGW vs MSVC). Build with
//   g++ -std=c++17 -O2 -ffp-contract=off -Iinclude -Itests/common msvc_digest.cpp
//   cl /std:c++17 /O2 /EHsc /fp:strict /Iinclude /Itests\common msvc_digest.cpp
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "generators.hpp"
#include "lapack_cpp/dgeev_eigvals.hpp"

namespace lc = lapack_cpp;

static void mix(std::uint64_t& h, const void* p, std::size_t bytes) {
  const unsigned char* c = static_cast<const unsigned char*>(p);
  for (std::size_t i = 0; i < bytes; ++i) h = (h ^ c[i]) * 0x100000001B3ull;
}

int main() {
  std::uint64_t hin = 0xcbf29ce484222325ull, hout = 0xcbf29ce484222325ull;
  long count = 0, bad = 0;
  const std::vector<int> orders = {76, 90, 100, 128, 129, 139, 150, 181, 200, 229, 256, 300, 350, 400, 458};
  for (const gen::Family& f : gen::families()) {
    const std::string& nm = f.name;
    if (!(nm == "random_normal" || nm == "graded_mild" || nm == "sparse_random" || nm.compare(0, 5, "dpr1_") == 0)) continue;
    for (int n : orders)
      for (int k = 0; k < 2; ++k) {
        gen::TestMatrix tm = f.make(n, 20261012ull * 1000003ull + k);
        std::vector<double> a = tm.a, wr(n), wi(n), work(lc::dgeev_eigvals_workspace(n, lc::HqrAlgorithm::kDlaqr0));
        mix(hin, a.data(), a.size() * sizeof(double));
        const int info = lc::dgeev_eigvals(n, a.data(), tm.lda, wr.data(), wi.data(), work.data(), lc::HqrAlgorithm::kDlaqr0);
        mix(hout, &info, sizeof info);
        mix(hout, wr.data(), n * sizeof(double));
        mix(hout, wi.data(), n * sizeof(double));
        ++count;
        bad += info != 0;
      }
  }
  std::printf("matrices %ld, info!=0 %ld, input digest %016llx, output digest %016llx\n", count, bad,
              static_cast<unsigned long long>(hin), static_cast<unsigned long long>(hout));
  return 0;
}
