// Unit test: lapack_cpp DLAHR2 vs the reference DLAHR2, bit for bit.
//
// Refs:    [LAP12]
//
// Both sides run on identical copies. The whole of a (padding included), tau,
// t (leading dimension padding and the untouched triangle included) and y are
// compared by bit pattern, each with guard entries.
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <vector>

#include "fortran_ref.hpp"
#include "hrd_test_util.hpp"
#include "lapack_cpp/dlahr2.hpp"
#include "test_util.hpp"

extern "C" void dlahr2_(const int* n, const int* k, const int* nb, double* a, const int* lda,
                        double* tau, double* t, const int* ldt, double* y, const int* ldy);

namespace lc = lapack_cpp;
using hrd::kGuard;
using hrd::kSentinel;
using tu::Rng;

namespace {

struct Tally {
  long calls = 0, quick = 0, with_trailing = 0, square_end = 0, tau_zero = 0;
} tally;

void run(Rng& rng, int n, int k, int nb, int pat) {
  ++tally.calls;
  const int lda = std::max(1, n) + rng.uniform_int(0, 2);
  const int ldt = rng.uniform_int(0, 2) == 0 ? 65 : nb + rng.uniform_int(0, 2);
  const int ldy = std::max(1, n) + rng.uniform_int(0, 2);
  const int ncol = std::max(n - k + 1, nb + 1);

  const std::vector<double> a = hrd::make_matrix(rng, n, ncol, lda, pat);
  std::vector<double> a1 = a, a2 = a;
  std::vector<double> tau1(static_cast<std::size_t>(nb) + kGuard, kSentinel), tau2 = tau1;
  std::vector<double> t1(static_cast<std::size_t>(ldt) * nb + kGuard, kSentinel), t2 = t1;
  std::vector<double> y1(static_cast<std::size_t>(ldy) * nb + kGuard, kSentinel), y2 = y1;

  lc::dlahr2(n, k, nb, a1.data(), lda, tau1.data(), t1.data(), ldt, y1.data(), ldy);
  dlahr2_(&n, &k, &nb, a2.data(), &lda, tau2.data(), t2.data(), &ldt, y2.data(), &ldy);

  if (n <= 1) {
    ++tally.quick;
  } else {
    if (n > k + nb)
      ++tally.with_trailing;
    else
      ++tally.square_end;
    for (int i = 0; i < nb; ++i)
      if (tau2[i] == 0.0) {
        ++tally.tau_zero;
        break;
      }
  }

  const bool nan = hrd::has_nan(a2) || hrd::has_nan(tau2) || hrd::has_nan(t2) || hrd::has_nan(y2);
  if (nan) ++hrd::g_nan_results;
  CHECK(!nan || pat == hrd::kNearOverflow, "NaN outside the near-overflow pattern, pat=%d", pat);

  bool nan_only = false;
  long at = -1;
  const bool sa = hrd::same(a1, a2, nan_only, at);
  CHECK(sa, "n=%d k=%d nb=%d pat=%d: A differs at %ld", n, k, nb, pat, at);
  const bool stau = hrd::same(tau1, tau2, nan_only, at);
  CHECK(stau, "n=%d k=%d nb=%d pat=%d: tau differs at %ld", n, k, nb, pat, at);
  const bool st = hrd::same(t1, t2, nan_only, at);
  CHECK(st, "n=%d k=%d nb=%d pat=%d: T differs at %ld", n, k, nb, pat, at);
  const bool sy = hrd::same(y1, y2, nan_only, at);
  CHECK(sy, "n=%d k=%d nb=%d pat=%d: Y differs at %ld", n, k, nb, pat, at);
  if (nan_only) ++hrd::g_nan_only;
}

}  // namespace

int main() {
  Rng rng(20261130);

  // n <= 1: quick return.
  for (int pat = 0; pat < hrd::kPatterns; ++pat) {
    run(rng, 0, 0, 1, pat);
    run(rng, 1, 0, 1, pat);
  }

  // Every (k, nb) of the small orders.
  for (int n = 2; n <= 12; ++n)
    for (int k = 0; k < n; ++k)
      for (int nb = 1; nb <= n - k; ++nb)
        for (int pat = 0; pat < hrd::kPatterns; ++pat) run(rng, n, k, nb, pat);

  // Every order up to 520.
  for (int n = 13; n <= 520; ++n) {
    const int k = rng.uniform_int(1, n - 1);
    const int nb = std::min(n - k, rng.uniform_int(1, 33));
    run(rng, n, k, nb, n % hrd::kPatterns);
    run(rng, n, 1, std::min(n - 1, 2 + n % 31), (n / 7) % hrd::kPatterns);
  }

  // The shapes DGEHRD uses around its thresholds, for every pattern.
  for (int n : {127, 128, 129, 130, 131, 139, 160, 200, 256, 400, 458})
    for (int nb : {2, 3, 11, 22, 31, 32, 64})
      for (int pat = 0; pat < hrd::kPatterns; ++pat) {
        if (n >= 400 && pat % 3 != 0 && nb != 32) continue;
        run(rng, n, 1, nb, pat);
        run(rng, n, 1 + rng.uniform_int(0, n - nb - 1), nb, pat);
        run(rng, n, n - nb, nb, pat);  // the last reflector has length 1
      }

  std::printf(
      "dlahr2: %ld calls (%ld quick returns; %ld with N > K+NB, %ld with N = K+NB; %ld with some "
      "tau = 0); %ld results with NaN, %ld NaN-only mismatches\n",
      tally.calls, tally.quick, tally.with_trailing, tally.square_end, tally.tau_zero,
      hrd::g_nan_results, hrd::g_nan_only);
  CHECK(tally.quick > 0 && tally.with_trailing > 0 && tally.square_end > 0 && tally.tau_zero > 0,
        "a case class is empty");
  return tu::finish("test_dlahr2");
}
