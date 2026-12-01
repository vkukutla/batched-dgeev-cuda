// test_fpenv: the floating-point environment check (include/lapack_cpp/fpenv.hpp),
// its use in the CPU batched driver, and the build self-test
// (include/lapack_cpp/selftest.hpp).
//
// Refs:    Intel SDM vol. 1 §10.2.3 (MXCSR); C11 7.6 (fenv.h)
//
//   A  default environment: status 0, self-test passes (this file is built
//      with the bit-identical flags, -ffp-contract=off)
//   B  every MXCSR mode bit on its own (FTZ, DAZ, the three directed
//      rounding modes): the status names it, dgeev_eigvals_batched refuses
//      with kErrFpEnv and fills info, check_fp_env = false runs anyway
//   C  fesetround: the status sees it; the self-test fails under FE_UPWARD
//   D  why it matters: a matrix with subnormal entries gives other
//      eigenvalues under FTZ + DAZ; a normal one does not
//   E  informational: MXCSR of a thread started while FTZ/DAZ are set
//
// Build and run: make -C tests LAPACK_REF_DIR=... test TESTS=test_fpenv
#include <cfenv>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "lapack_cpp/batched_cpu.hpp"
#include "lapack_cpp/fpenv.hpp"
#include "lapack_cpp/selftest.hpp"
#include "test_util.hpp"

namespace lc = lapack_cpp;

namespace {

bool same_bits(const std::vector<double>& x, const std::vector<double>& y) {
  return x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(double)) == 0;
}

// One batched call on two copies of a 2 x 2 matrix; returns the call's return value.
struct Run {
  int rc = 0;
  std::vector<double> wr, wi;
  std::vector<int> info;
};
Run run_batched(const double* a2x2, bool check) {
  const int n = 2, batch = 2;
  std::vector<double> a(8);
  for (int m = 0; m < batch; ++m) std::memcpy(a.data() + 4 * m, a2x2, 4 * sizeof(double));
  Run r;
  r.wr.assign(4, -7.0);
  r.wi.assign(4, -7.0);
  r.info.assign(batch, 12345);
  r.rc = lc::dgeev_eigvals_batched(batch, n, a.data(), n, 4, r.wr.data(), r.wi.data(), n, r.info.data(), 1, check);
  return r;
}

const double kNormal[4] = {1.0, 3.0, -2.0, 4.0};                // column-major [[1, -2], [3, 4]]: complex pair
const double kSubnormal[4] = {1e-310, 3e-310, -2e-310, 4e-310};  // the same, scaled into the subnormal range

void test_default() {
  CHECK(lc::fp_environment_status() == 0, "default environment, status %d", lc::fp_environment_status());
  CHECK(lc::fp_environment_ok(), "fp_environment_ok");
  CHECK(lc::check_bit_identical_build(), "self-test: %d mismatches", lc::bit_identity_mismatches());
  const Run r = run_batched(kNormal, true);
  CHECK(r.rc == 0 && r.info[0] == 0 && r.info[1] == 0, "default run: rc %d", r.rc);
}

#if defined(LAPACK_CPP_FPENV_X86)
void test_mxcsr_bits() {
  struct Mode {
    const char* name;
    unsigned set;  // MXCSR bits to set
    int status;    // expected fp_environment_status() bits
  };
  const Mode modes[] = {
      {"FTZ", 1u << 15, lc::kFpEnvFtz},
      {"DAZ", 1u << 6, lc::kFpEnvDaz},
      {"FTZ+DAZ", (1u << 15) | (1u << 6), lc::kFpEnvFtz | lc::kFpEnvDaz},
      {"RC down", 1u << 13, lc::kFpEnvRounding},
      {"RC up", 2u << 13, lc::kFpEnvRounding},
      {"RC zero", 3u << 13, lc::kFpEnvRounding},
  };
  const unsigned saved = _mm_getcsr();
  for (const Mode& md : modes) {
    _mm_setcsr(saved | md.set);
    const int st = lc::fp_environment_status();
    const Run refused = run_batched(kNormal, true);
    const Run forced = run_batched(kNormal, false);
    _mm_setcsr(saved);
    // fegetround reads the SSE rounding control too on some C runtimes, so only the MXCSR bits are pinned.
    CHECK((st & ~lc::kFpEnvFeRound) == md.status, "%s: status %d, expected %d", md.name, st, md.status);
    CHECK(refused.rc == lc::kErrFpEnv, "%s: rc %d, expected kErrFpEnv", md.name, refused.rc);
    CHECK(refused.info[0] == lc::kErrFpEnv && refused.info[1] == lc::kErrFpEnv, "%s: info not filled", md.name);
    CHECK(refused.wr[0] == -7.0 && refused.wi[3] == -7.0, "%s: refused call wrote wr/wi", md.name);
    CHECK(forced.rc == 0 && forced.info[0] == 0, "%s: check_fp_env = false: rc %d", md.name, forced.rc);
  }
  CHECK(lc::fp_environment_status() == 0, "MXCSR restored");
}

void test_subnormal_matters() {
  const unsigned saved = _mm_getcsr();
  const Run d_norm = run_batched(kNormal, false), d_sub = run_batched(kSubnormal, false);
  _mm_setcsr(saved | (1u << 15) | (1u << 6));
  const Run f_norm = run_batched(kNormal, false), f_sub = run_batched(kSubnormal, false);
  _mm_setcsr(saved);
  CHECK(same_bits(d_norm.wr, f_norm.wr) && same_bits(d_norm.wi, f_norm.wi), "normal matrix changed under FTZ+DAZ");
  CHECK(!(same_bits(d_sub.wr, f_sub.wr) && same_bits(d_sub.wi, f_sub.wi)),
        "subnormal matrix gave the same bits under FTZ+DAZ (wr %g vs %g)", d_sub.wr[0], f_sub.wr[0]);
  std::printf("  subnormal 2x2: default wr %.17g wi %.17g; FTZ+DAZ wr %.17g wi %.17g\n", d_sub.wr[0], d_sub.wi[0],
              f_sub.wr[0], f_sub.wi[0]);
}

void test_thread_inherits() {
  const unsigned saved = _mm_getcsr();
  _mm_setcsr(saved | (1u << 15) | (1u << 6));
  unsigned child = 0;
  std::thread t([&child] { child = _mm_getcsr(); });
  t.join();
  _mm_setcsr(saved);
  std::printf("  MXCSR: caller 0x%04x with FTZ+DAZ set 0x%04x; a thread started then sees 0x%04x (%s)\n", saved,
              saved | (1u << 15) | (1u << 6), child,
              (child & ((1u << 15) | (1u << 6))) ? "inherited" : "OS default, not inherited");
}
#endif

void test_fesetround() {
  const int modes[] = {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  for (int md : modes) {
    if (std::fesetround(md) != 0) continue;  // mode not supported
    const int st = lc::fp_environment_status();
    const Run r = run_batched(kNormal, true);
    const bool self = md == FE_UPWARD ? lc::check_bit_identical_build() : false;
    std::fesetround(FE_TONEAREST);
    CHECK(st & lc::kFpEnvFeRound, "fesetround(%d): status %d", md, st);
    CHECK(r.rc == lc::kErrFpEnv, "fesetround(%d): rc %d", md, r.rc);
    if (md == FE_UPWARD) CHECK(!self, "self-test passed under FE_UPWARD");
  }
  CHECK(lc::fp_environment_status() == 0, "rounding restored");
}

}  // namespace

int main() {
  test_default();
#if defined(LAPACK_CPP_FPENV_X86)
  test_mxcsr_bits();
  test_subnormal_matters();
  test_thread_inherits();
#endif
  test_fesetround();
  test_default();  // and everything is back
  return tu::finish("test_fpenv");
}
