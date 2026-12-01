// rng_dump: byte-for-byte dump of everything the portable test generators produce, to check that two builds
// (MinGW GCC, MSVC, GCC/Linux, ...) generate identical matrices from the same seeds.
//
//   rng_dump OUT.bin          writes the dump to OUT.bin and prints one FNV-1a digest per section to stdout
//
// Sections: the raw tu::Rng streams (normal, uniform, uniform_int, shuffle), the tu::dm functions on a grid,
// every family of gen::families() and gen::vf_families() (dense matrix and DPR1 data) for n in {3, 16, 40, 80}
// and seeds 0..2, the instances of tests/common/ea_adversarial.hpp, and the benchmark generators of
// bench/bench_common.hpp. Compile with contraction off (GCC -ffp-contract=off, MSVC /fp:strict), as every
// bit-identity build of this repository. Compare the OUT.bin files with cmp.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "bench_common.hpp"
#include "ea_adversarial.hpp"
#include "generators.hpp"
#include "test_util.hpp"

namespace {

struct Out {
  std::FILE* f;
  std::uint64_t h = 1469598103934665603ull;
  void bytes(const void* p, std::size_t n) {
    std::fwrite(p, 1, n, f);
    const unsigned char* c = static_cast<const unsigned char*>(p);
    for (std::size_t i = 0; i < n; ++i) { h ^= c[i]; h *= 1099511628211ull; }
  }
  void d(double x) { bytes(&x, 8); }
  void d(const std::vector<double>& v) { bytes(v.data(), v.size() * 8); }
  void c(const std::complex<double>& z) { d(z.real()); d(z.imag()); }
  void c(const std::vector<std::complex<double>>& v) { for (const auto& z : v) c(z); }
  void i(long long x) { bytes(&x, 8); }
  void section(const char* name) {
    std::printf("%-28s %016llx\n", name, static_cast<unsigned long long>(h));
    h = 1469598103934665603ull;
  }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: rng_dump OUT.bin\n"); return 2; }
  Out o{std::fopen(argv[1], "wb")};
  if (!o.f) { std::perror(argv[1]); return 2; }

  for (std::uint64_t seed : {0ull, 1ull, 42ull, 20261011ull}) {
    tu::Rng r(seed);
    for (int i = 0; i < 2000; ++i) o.d(r.normal());
    for (int i = 0; i < 500; ++i) o.d(r.uniform(-3.0, 7.0));
    for (int i = 0; i < 500; ++i) o.i(r.uniform_int(0, 99));
    std::vector<int> v(64);
    for (int i = 0; i < 64; ++i) v[i] = i;
    tu::shuffle(v, r);
    for (int x : v) o.i(x);
  }
  o.section("rng_streams");

  for (int k = 0; k < 4000; ++k) {
    const double x = 1e-300 * tu::dm::pow10(0.15 * k);  // 1e-300 .. 1e300
    o.d(tu::dm::log(x));
  }
  for (int k = -2900; k <= 2900; ++k) o.d(tu::dm::pow10(0.1 * k));
  for (int k = 0; k < 4000; ++k) {
    const double x = -50.0 + 0.0251 * k;
    o.d(tu::dm::sin(x)); o.d(tu::dm::cos(x));
    o.d(tu::dm::pow(1e4, 0.00025 * k));
  }
  o.section("dm_functions");

  auto emit_family = [&](const gen::Family& fa) {
    for (int n : {3, 16, 40, 80}) {
      if (n > fa.max_n) continue;
      for (int seed = 0; seed < 3; ++seed) {
        const gen::TestMatrix tm = fa.make(n, static_cast<std::uint64_t>(seed));
        o.i(tm.n);
        o.d(tm.a);
        o.d(tm.dpr1.d);
        o.c(tm.dpr1.p);
        o.c(tm.dpr1.r);
        o.c(tm.dpr1.zeros);
      }
    }
  };
  for (const gen::Family& fa : gen::families()) emit_family(fa);
  o.section("families");
  for (const gen::Family& fa : gen::vf_families()) emit_family(fa);
  o.section("vf_families");

  for (int n : {16, 33, 80})
    for (std::uint64_t seed = 0; seed < 3; ++seed) {
      std::vector<eaadv::Inst> insts;
      for (int k : {2, 3}) for (double eps : {1e-3, 1e-7, 1e-11}) insts.push_back(eaadv::make_nearmult(n, k, eps, seed));
      for (double eps : {1e-2, 1e-6, 1e-12}) {
        insts.push_back(eaadv::make_coalesce(n, eps, false, seed));
        insts.push_back(eaadv::make_coalesce(n, eps, true, seed));
      }
      for (double D : {1.0, 1e-2, 1e-4}) insts.push_back(eaadv::make_smalld(n, D, 1.0, 0.25, seed));
      insts.push_back(eaadv::make_heavy(n, 0.25, seed));
      for (int e : {8, 11, 14}) { insts.push_back(eaadv::make_zeronear0(n, e, false, seed)); insts.push_back(eaadv::make_zeronear0(n, e, true, seed)); }
      insts.push_back(eaadv::make_cluster(n, 4, 1e-3, seed));
      insts.push_back(eaadv::make_realspd(n, seed));
      insts.push_back(eaadv::make_dup(n, seed));
      for (const eaadv::Inst& I : insts) {
        o.i(I.n); o.d(I.D); o.c(I.p); o.c(I.r); o.d(I.H); o.d(I.hnorm);
      }
    }
  o.section("ea_adversarial");

  std::vector<double> h;
  for (const char* g : {"dpr1_log4_jitter", "dpr1_log4_fixed", "random"})
    for (int n : {16, 40, 80}) {
      int nn = n, batch = 8;
      if (!bench::generate_batch(g, nn, batch, bench::default_seed(g), h)) return 3;
      o.d(h);
    }
  o.section("bench_generators");

  std::fclose(o.f);
  return 0;
}
