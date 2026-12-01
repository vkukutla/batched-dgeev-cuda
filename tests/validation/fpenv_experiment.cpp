// FTZ/DAZ experiment: which results of the CPU port change when the
// x86 MXCSR flush-to-zero (FTZ) and denormals-are-zero (DAZ) bits are set, and does the
// environment check (include/lapack_cpp/fpenv.hpp) catch it.
//
// Input set: exactly the matrices of tests/e2e/test_dgeev_eigvals.cpp (every generator family
// of tests/common/generators.hpp, n in {0} + tu::kSizes, the same seeds and lda), plus the
// hand-written fixed_edge_cases, each with lda = n and lda = n + 3. Every matrix is solved by
// dgeev_eigvals on the calling thread in four modes: default, FTZ, DAZ, FTZ+DAZ, and the bits of
// wr, wi and info are compared with the default run. In the default run the MXCSR exception
// flags DE (an operand was subnormal) and UE (a result was tiny and inexact) are cleared before
// and read after, which tells whether the computation touched the subnormal range at all.
//
// Then: fp_environment_status() and dgeev_eigvals_batched (which refuses with kErrFpEnv) under
// each mode, and the same batch under FTZ+DAZ with the check off on 1 and 4 threads (Windows
// starts every thread with the default MXCSR, Linux copies the creator's).
//
//   fpenv_experiment > results/fpenv/ftz_daz_experiment.txt
// Build: make -C tests/validation build/fpenv_experiment (no reference LAPACK needed).
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "generators.hpp"
#include "lapack_cpp/batched_cpu.hpp"
#include "lapack_cpp/dgeev_eigvals.hpp"
#include "lapack_cpp/fpenv.hpp"
#include "test_util.hpp"

#if !defined(LAPACK_CPP_FPENV_X86)
int main() {
  std::printf("fpenv_experiment: x86 only (MXCSR)\n");
  return 0;
}
#else
namespace {

constexpr unsigned kFtz = 1u << 15, kDaz = 1u << 6, kDE = 1u << 1, kUE = 1u << 4, kFlags = 0x3Fu;

struct Result {
  std::vector<double> wr, wi;
  int info = 0;
  bool operator==(const Result& o) const {
    return info == o.info && std::memcmp(wr.data(), o.wr.data(), wr.size() * sizeof(double)) == 0 &&
           std::memcmp(wi.data(), o.wi.data(), wi.size() * sizeof(double)) == 0;
  }
};

// One solve with MXCSR = base | mode; *flags gets the exception flags raised by it.
Result solve(int n, const std::vector<double>& a0, int lda, unsigned base, unsigned mode, unsigned* flags) {
  Result r;
  std::vector<double> a = a0, work(static_cast<std::size_t>(lapack_cpp::dgeev_eigvals_workspace(n)));
  r.wr.assign(static_cast<std::size_t>(n > 0 ? n : 1), -7777.0);
  r.wi.assign(r.wr.size(), -7777.0);
  _mm_setcsr((base & ~kFlags) | mode);
  r.info = lapack_cpp::dgeev_eigvals(n, a.data(), lda, r.wr.data(), r.wi.data(), work.data());
  const unsigned after = _mm_getcsr();
  _mm_setcsr(base);
  if (flags) *flags = after & kFlags;
  return r;
}

bool has_subnormal(int n, const std::vector<double>& a, int lda) {
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      const double v = std::fabs(a[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * lda]);
      if (v > 0.0 && v < DBL_MIN) return true;
    }
  return false;
}

struct Tally {
  long cases = 0, sub_in = 0, touched = 0, ch_both = 0, ch_ftz = 0, ch_daz = 0, ch_untouched = 0;
};

int seeds_for(int n) { return n <= 16 ? 6 : n <= 75 ? 3 : n <= 100 ? 2 : 1; }  // as test_dgeev_eigvals.cpp

}  // namespace

int main() {
  const unsigned base = _mm_getcsr() & ~kFlags;
  if (lapack_cpp::fp_environment_status() != 0) {
    std::printf("environment not default at start (status %d)\n", lapack_cpp::fp_environment_status());
    return 2;
  }
  std::map<std::string, Tally> fam;
  Tally all, edge_set;
  std::vector<std::string> changed_edge;
  auto one = [&](const std::string& family, const std::string& label, int n, const std::vector<double>& a, int lda,
                 bool is_edge) {
    unsigned flags = 0;
    const Result d = solve(n, a, lda, base, 0, &flags);
    const Result fd = solve(n, a, lda, base, kFtz | kDaz, nullptr);
    const Result f = solve(n, a, lda, base, kFtz, nullptr);
    const Result z = solve(n, a, lda, base, kDaz, nullptr);
    const bool sub = has_subnormal(n, a, lda), touched = (flags & (kDE | kUE)) != 0;
    for (Tally* t : {&fam[family], &all, is_edge ? &edge_set : nullptr}) {
      if (!t) continue;
      ++t->cases;
      t->sub_in += sub;
      t->touched += touched;
      t->ch_both += !(fd == d);
      t->ch_ftz += !(f == d);
      t->ch_daz += !(z == d);
      t->ch_untouched += !(fd == d) && !touched;
    }
    if (is_edge && !(fd == d)) changed_edge.push_back(label);
  };

  std::vector<int> sizes = {0};
  sizes.insert(sizes.end(), tu::kSizes.begin(), tu::kSizes.end());
  for (const gen::Family& fa : gen::families()) {
    for (int n : sizes) {
      if (n > fa.max_n) continue;
      for (int seed = 0; seed < seeds_for(n); ++seed) {
        const gen::TestMatrix tm = fa.make(n, static_cast<std::uint64_t>(seed));
        const int lda = seed % 3 == 2 ? tm.lda + 3 : tm.lda;
        one(fa.name, fa.name, n, gen::padded(tm, lda, static_cast<std::uint64_t>(seed)), lda, false);
      }
    }
  }
  for (const gen::TestMatrix& tm : gen::fixed_edge_cases()) {
    one("fixed_edge_cases", tm.name, tm.n, gen::padded(tm, tm.lda, 0), tm.lda, true);
    one("fixed_edge_cases", tm.name + " (lda+3)", tm.n, gen::padded(tm, tm.lda + 3, 1), tm.lda + 3, true);
  }

  std::printf("== FTZ/DAZ experiment: CPU port (dgeev_eigvals), x86-64 MXCSR ==\n");
  std::printf("input: the matrices of tests/e2e/test_dgeev_eigvals.cpp (%zu generator families, n in {0} + kSizes,\n"
              "the same seeds and lda) plus fixed_edge_cases with lda = n and n + 3\n\n", gen::families().size());
  std::printf("columns: cases | with a subnormal entry | default run touched subnormals (MXCSR DE or UE raised) |\n"
              "         changed (wr, wi or info bits) under FTZ+DAZ, FTZ alone, DAZ alone | changed without touching\n\n");
  std::printf("%-34s %6s %6s %7s %7s %6s %6s %6s\n", "family", "cases", "subIn", "touched", "chg", "chgFTZ", "chgDAZ",
              "chgUnt");
  for (const auto& kv : fam) {
    const Tally& t = kv.second;
    if (t.sub_in == 0 && t.touched == 0 && t.ch_both == 0 && t.ch_ftz == 0 && t.ch_daz == 0) continue;
    std::printf("%-34s %6ld %6ld %7ld %7ld %6ld %6ld %6ld\n", kv.first.c_str(), t.cases, t.sub_in, t.touched,
                t.ch_both, t.ch_ftz, t.ch_daz, t.ch_untouched);
  }
  long quiet = 0, quiet_cases = 0;
  for (const auto& kv : fam)
    if (kv.second.sub_in == 0 && kv.second.touched == 0 && kv.second.ch_both == 0 && kv.second.ch_ftz == 0 &&
        kv.second.ch_daz == 0) {
      ++quiet;
      quiet_cases += kv.second.cases;
    }
  std::printf("(%ld other families, %ld cases: no subnormal entry, none touched, none changed)\n\n", quiet,
              quiet_cases);
  std::printf("%-34s %6ld %6ld %7ld %7ld %6ld %6ld %6ld\n", "TOTAL", all.cases, all.sub_in, all.touched, all.ch_both,
              all.ch_ftz, all.ch_daz, all.ch_untouched);
  std::printf("fixed_edge_cases changed under FTZ+DAZ (%zu):", changed_edge.size());
  for (const std::string& s : changed_edge) std::printf(" %s;", s.c_str());
  std::printf("\n\n");

  // ---- the check ----
  std::printf("== environment check (fp_environment_status) and the batched driver ==\n");
  const gen::Family* sub_fam = nullptr;
  for (const gen::Family& fa : gen::families())
    if (fa.name == "random_x1e-310") sub_fam = &fa;
  const int n = 32, batch = 256;  // ~10 ms per call: every worker thread gets matrices
  std::vector<double> A;
  for (int s = 0; s < batch; ++s) {
    const gen::TestMatrix tm = sub_fam->make(n, static_cast<std::uint64_t>(s));
    A.insert(A.end(), tm.a.begin(), tm.a.begin() + n * n);
  }
  auto batched = [&](unsigned mode, bool check, int threads, std::vector<double>& wr, std::vector<double>& wi,
                     std::vector<int>& info) {
    std::vector<double> a = A;
    wr.assign(static_cast<std::size_t>(n) * batch, 0.0);
    wi.assign(wr.size(), 0.0);
    info.assign(batch, 0);
    _mm_setcsr(base | mode);
    const int rc = lapack_cpp::dgeev_eigvals_batched(batch, n, a.data(), n, n * n, wr.data(), wi.data(), n,
                                                     info.data(), threads, check);
    _mm_setcsr(base);
    return rc;
  };
  std::vector<double> wr0, wi0, wr1, wi1;
  std::vector<int> i0, i1;
  batched(0, true, 1, wr0, wi0, i0);
  struct M { const char* name; unsigned bits; };
  for (M m : {M{"FTZ", kFtz}, M{"DAZ", kDaz}, M{"FTZ+DAZ", kFtz | kDaz}, M{"RC up", 2u << 13}}) {
    _mm_setcsr(base | m.bits);
    const int st = lapack_cpp::fp_environment_status();
    _mm_setcsr(base);
    const int rc = batched(m.bits, true, 1, wr1, wi1, i1);
    std::printf("%-8s fp_environment_status %2d   dgeev_eigvals_batched returns %d (kErrFpEnv = %d), info[0] %d\n",
                m.name, st, rc, lapack_cpp::kErrFpEnv, i1[0]);
  }
  auto count_changed = [&](const std::vector<double>& wr, const std::vector<double>& wi) {
    int c = 0;
    for (int m = 0; m < batch; ++m)
      c += std::memcmp(&wr[m * n], &wr0[m * n], n * sizeof(double)) != 0 ||
           std::memcmp(&wi[m * n], &wi0[m * n], n * sizeof(double)) != 0;
    return c;
  };
  for (int threads : {1, 4, 8}) {
    std::printf("FTZ+DAZ, check off, %d thread(s), 3 runs: changed", threads);
    for (int rep = 0; rep < 3; ++rep) {
      batched(kFtz | kDaz, false, threads, wr1, wi1, i1);
      std::printf(" %d", count_changed(wr1, wi1));
    }
    std::printf(" of %d matrices of random_x1e-310 (n = %d)\n", batch, n);
  }
  std::printf("(the calling thread is worker 0 and has FTZ+DAZ; the threads the driver starts get the OS's initial\n"
              "MXCSR here, so the count is the share of the batch worker 0 happened to take: scheduling-dependent)\n");
  // Who did what: the driver's pool (parallel_for_dynamic) with the MXCSR each worker sees.
  for (int threads : {4, 8}) {
    const lapack_cpp::BatchedCpuPlan plan = lapack_cpp::batched_cpu_plan(batch, n, threads);
    std::vector<unsigned> csr(plan.workers, 0);
    std::vector<int> items(plan.workers, 0);
    _mm_setcsr(base | kFtz | kDaz);
    lapack_cpp::parallel_for_dynamic(batch, plan.workers, plan.grain, [&](int w, int m) {
      std::vector<double> a(A.begin() + static_cast<std::ptrdiff_t>(m) * n * n,
                            A.begin() + static_cast<std::ptrdiff_t>(m + 1) * n * n),
          wr(n), wi(n), work(3 * n);
      lapack_cpp::dgeev_eigvals(n, a.data(), n, wr.data(), wi.data(), work.data());
      csr[w] = _mm_getcsr() & ~kFlags;
      ++items[w];
    });
    _mm_setcsr(base);
    std::printf("pool of %d workers under FTZ+DAZ: (matrices, MXCSR)", plan.workers);
    for (int w = 0; w < plan.workers; ++w) std::printf(" w%d (%d, 0x%04x)", w, items[w], csr[w]);
    std::printf("\n");
  }
  return 0;
}
#endif
