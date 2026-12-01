// Unit test: lapack_cpp DGEHRD and dgehrd_lwork vs the reference DGEHRD, bit
// for bit.
//
// Refs:    [LAP12]
//
// Both sides run on identical copies; the whole of a (padding included), tau,
// the whole work buffer (sentinel-filled, with guard entries) and info are
// compared by bit pattern.
//
// Whether the reference took its blocked loop is observed, not predicted:
// DGEHD2 writes only work(1:n), DLAHR2 writes beyond it.
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <vector>

#include "fortran_ref.hpp"
#include "generators.hpp"
#include "hrd_test_util.hpp"
#include "lapack_cpp/dgehrd.hpp"
#include "test_util.hpp"

extern "C" int ilaenv_(const int* ispec, const char* name, const char* opts, const int* n1,
                       const int* n2, const int* n3, const int* n4, std::size_t name_len,
                       std::size_t opts_len);

namespace lc = lapack_cpp;
using hrd::kGuard;
using hrd::kSentinel;
using tu::Rng;

namespace {

constexpr int kTsize = 65 * 64;

struct Tally {
  long calls = 0, errors = 0, queries = 0, quick = 0, unblocked = 0, unblocked_nh_ge_130 = 0,
       blocked = 0, blocked_dgeev = 0, end_to_end = 0;
  long blocked_nb[33] = {0};  // blocked calls by block size
} tally;

// The LWORK that DGEEV hands to DGEHRD: its own optimum minus 2n.
int dgeev_hrd_lwork(int n) {
  double a = 0.0, wr = 0.0, wi = 0.0, vl = 0.0, vr = 0.0, q = 0.0;
  int info = 0;
  const int ld = std::max(1, n);
  fref::dgeev('N', 'N', n, &a, ld, &wr, &wi, &vl, 1, &vr, 1, &q, -1, info);
  CHECK(info == 0, "dgeev query n=%d info %d", n, info);
  return static_cast<int>(q) - 2 * n;
}

// Run both on the same input and compare everything.
void compare(const std::vector<double>& a, int n, int ilo, int ihi, int lda, int lwork, int pat) {
  ++tally.calls;
  std::vector<double> a1 = a, a2 = a;
  std::vector<double> tau(static_cast<std::size_t>(std::max(n, 1)) + kGuard, kSentinel);
  std::vector<double> t1 = tau, t2 = tau;
  const std::size_t wlen = static_cast<std::size_t>(std::max(lwork, std::max(n, 1))) + kGuard;
  std::vector<double> w1(wlen, kSentinel), w2 = w1;
  int i1 = 999, i2 = 999;
  lc::dgehrd(n, ilo, ihi, a1.data(), lda, t1.data(), w1.data(), lwork, i1);
  fref::reset_xerbla();
  fref::dgehrd(n, ilo, ihi, a2.data(), lda, t2.data(), w2.data(), lwork, i2);
  CHECK((i2 != 0) == (fref::g_xerbla.count == 1), "xerbla count %d info %d", fref::g_xerbla.count,
        i2);

  const bool nan = hrd::has_nan(a2) || hrd::has_nan(t2) || hrd::has_nan(w2);
  if (nan) ++hrd::g_nan_results;
  CHECK(!nan || pat == hrd::kNearOverflow, "NaN outside the near-overflow pattern, pat=%d", pat);

  CHECK(i1 == i2, "n=%d ilo=%d ihi=%d lda=%d lwork=%d info %d vs %d", n, ilo, ihi, lda, lwork, i1,
        i2);
  bool nan_only = false;
  long at = -1;
  const bool sa = hrd::same(a1, a2, nan_only, at);
  CHECK(sa, "n=%d ilo=%d ihi=%d lwork=%d pat=%d: A differs at %ld", n, ilo, ihi, lwork, pat, at);
  const bool st = hrd::same(t1, t2, nan_only, at);
  CHECK(st, "n=%d ilo=%d ihi=%d lwork=%d pat=%d: tau differs at %ld", n, ilo, ihi, lwork, pat, at);
  const bool sw = hrd::same(w1, w2, nan_only, at);
  CHECK(sw, "n=%d ilo=%d ihi=%d lwork=%d pat=%d: work differs at %ld", n, ilo, ihi, lwork, pat, at);
  if (nan_only) ++hrd::g_nan_only;

  bool blocked = false;
  if (i2 == 0 && lwork != -1)
    for (std::size_t i = static_cast<std::size_t>(std::max(n, 1)); i < wlen; ++i)
      if (!tu::bits_equal(w2[i], kSentinel)) {
        blocked = true;
        break;
      }

  if (i2 != 0) {
    ++tally.errors;
  } else if (lwork == -1) {
    ++tally.queries;
    CHECK(w2[0] == lc::dgehrd_lwork(n, ilo, ihi), "dgehrd_lwork(%d,%d,%d)=%d, reference %g", n,
          ilo, ihi, lc::dgehrd_lwork(n, ilo, ihi), w2[0]);
  } else if (ihi - ilo + 1 <= 1) {
    ++tally.quick;
  } else if (blocked) {
    ++tally.blocked;
    const int nb = lwork >= n * 32 + kTsize ? 32 : (lwork - kTsize) / n;
    CHECK(nb >= 2 && nb <= 32, "blocked with nb=%d", nb);
    if (nb >= 2 && nb <= 32) ++tally.blocked_nb[nb];
  } else {
    ++tally.unblocked;
    if (ihi - ilo + 1 >= 130) ++tally.unblocked_nh_ge_130;
  }
}

void run(Rng& rng, int n, int ilo, int ihi, int lda, int lwork, int pat) {
  const std::vector<double> a = hrd::make_matrix(rng, std::max(n, 0), std::max(n, 0), lda, pat);
  compare(a, n, ilo, ihi, lda, lwork, pat);
}

// Every interesting lwork for one (n, ilo, ihi).
void sweep_lwork(Rng& rng, int n, int ilo, int ihi, int lda, int pat) {
  const int opt = lc::dgehrd_lwork(n, ilo, ihi);
  const int m = std::max(1, n);
  const int list[] = {-1,
                      m,
                      m + 1,
                      2 * n + kTsize - 1,
                      2 * n + kTsize,
                      2 * n + kTsize + 1,
                      3 * n + kTsize,
                      11 * n + kTsize,
                      31 * n + kTsize,
                      opt - 1,
                      opt,
                      opt + 100,
                      n > 0 ? dgeev_hrd_lwork(n) : 1};
  for (int lwork : list) {
    if (lwork != -1 && lwork < m) continue;  // errors are tested separately
    run(rng, n, ilo, ihi, lda, lwork, pat);
  }
}

// The reduced block size nb.
int lwork_for_nb(int n, int nb) { return n * nb + kTsize; }

// dgebal_ then DGEHRD with DGEEV's workspace: ours against the reference.
void end_to_end(const std::vector<double>& m, int n) {
  std::vector<double> a = m;
  std::vector<double> scale(n);
  int ilo = 0, ihi = 0, info = 0;
  fref::dgebal('B', n, a.data(), n, ilo, ihi, scale.data(), info);
  CHECK(info == 0, "dgebal info %d", info);
  const long before = tally.blocked;
  compare(a, n, ilo, ihi, n, dgeev_hrd_lwork(n), 0);
  if (tally.blocked > before) ++tally.blocked_dgeev;
  ++tally.end_to_end;
}

}  // namespace

int main() {
  // The ILAENV values the header hard-codes.
  {
    const int one = 1, two = 2, three = 3, neg = -1;
    for (int n : {1, 5, 75, 200, 1000}) {
      const int ilo = 1;
      CHECK(ilaenv_(&one, "DGEHRD", " ", &n, &ilo, &n, &neg, 6, 1) == lc::detail::kDgehrdIlaenvNb,
            "NB, n=%d", n);
      CHECK(ilaenv_(&two, "DGEHRD", " ", &n, &ilo, &n, &neg, 6, 1) ==
                lc::detail::kDgehrdIlaenvNbmin,
            "NBMIN, n=%d", n);
      CHECK(ilaenv_(&three, "DGEHRD", " ", &n, &ilo, &n, &neg, 6, 1) ==
                lc::detail::kDgehrdIlaenvNx,
            "NX, n=%d", n);
    }
  }

  Rng rng(20260101);

  // Every (ilo, ihi) of the small orders.
  for (int n = 0; n <= 9; ++n)
    for (int ilo = 1; ilo <= std::max(1, n); ++ilo)
      for (int ihi = std::min(ilo, n); ihi <= n; ++ihi)
        for (int pat = 0; pat <= 4; ++pat)
          sweep_lwork(rng, n, ilo, ihi, std::max(1, n) + pat % 3, pat);

  // Random sizes and subranges.
  for (int it = 0; it < 300; ++it) {
    const int n = rng.uniform_int(10, 80);
    const int ilo = rng.uniform_int(1, n);
    const int ihi = rng.uniform_int(ilo, n);
    sweep_lwork(rng, n, ilo, ihi, n + rng.uniform_int(0, 3),
                rng.uniform_int(0, hrd::kPatterns - 1));
  }

  // Around the block size (NH = 32, 33) and the crossover (NH = 128..131),
  // with ilo > 1 and ihi < n.
  for (int nh : {2, 31, 32, 33, 34, 64, 75, 127, 128, 129, 130, 131, 132, 139, 161}) {
    for (int offset : {0, 1, 5}) {
      for (int tail : {0, 3}) {
        const int n = offset + nh + tail;
        sweep_lwork(rng, n, offset + 1, offset + nh, n + offset % 2,
                    offset == 5 ? 1 : (tail == 3 ? 5 : 0));
      }
    }
  }

  // Every order up to 520, the whole matrix: DGEEV's workspace, the optimum
  // and a reduced block size (one of the three above n = 300).
  for (int n = 1; n <= 520; ++n) {
    const int lda = n + n % 3;
    const int pat = n % 9;  // near overflow is run separately
    const int lw[3] = {std::max(n, dgeev_hrd_lwork(n)), lc::dgehrd_lwork(n, 1, n),
                       lwork_for_nb(n, 2 + n % 30) + n / 2};
    if (n <= 300) {
      for (int k = 0; k < 3; ++k) run(rng, n, 1, n, lda, std::max(n, lw[k]), pat);
    } else {
      run(rng, n, 1, n, lda, std::max(n, lw[n % 3]), pat);
    }
  }

  // The thresholds, every pattern.
  for (int n : {127, 128, 129, 130, 131, 139, 160, 200}) {
    for (int pat = 0; pat < hrd::kPatterns; ++pat) {
      for (int lwork : {n, dgeev_hrd_lwork(n), lc::dgehrd_lwork(n, 1, n), lwork_for_nb(n, 2),
                        lwork_for_nb(n, 7), lwork_for_nb(n, 31)})
        run(rng, n, 1, n, n + pat % 2, lwork, pat);
    }
  }
  for (int n : {256, 400, 458}) {
    for (int pat = 0; pat < hrd::kPatterns; ++pat) {
      run(rng, n, 1, n, n + pat % 2, dgeev_hrd_lwork(n), pat);
      run(rng, n, 1, n, n, lc::dgehrd_lwork(n, 1, n), pat);
    }
    for (int lwork : {n, lwork_for_nb(n, 2) - 1, lwork_for_nb(n, 2), lwork_for_nb(n, 5),
                      lc::dgehrd_lwork(n, 1, n) - 1})
      run(rng, n, 1, n, n, lwork, 0);
  }

  // Every block size, at both ends of its LWORK interval.
  for (int n : {160, 201}) {
    for (int nb = 1; nb <= 32; ++nb) {
      run(rng, n, 1, n, n, lwork_for_nb(n, nb), nb % 2 ? 0 : 5);
      run(rng, n, 1, n, n + 1, lwork_for_nb(n, nb + 1) - 1, 0);
    }
  }

  // Large subranges: random ilo/ihi with NH across the threshold.
  for (int it = 0; it < 150; ++it) {
    const int nh = rng.uniform_int(129, 260);
    const int offset = rng.uniform_int(0, 40);
    const int n = offset + nh + rng.uniform_int(0, 40);
    const int pick = it % 4;
    const int lwork = pick == 0   ? lc::dgehrd_lwork(n, offset + 1, offset + nh)
                      : pick == 1 ? std::max(n, dgeev_hrd_lwork(n))
                      : pick == 2 ? lwork_for_nb(n, rng.uniform_int(2, 31))
                                  : rng.uniform_int(n, lwork_for_nb(n, 3));
    run(rng, n, offset + 1, offset + nh, n + it % 3, lwork, it % hrd::kPatterns);
  }

  // Argument errors, including a workspace below max(1,n).
  run(rng, -1, 1, 0, 1, 10, 0);
  run(rng, 5, 0, 5, 5, 100, 0);
  run(rng, 5, 7, 5, 5, 100, 0);
  run(rng, 5, 3, 1, 5, 100, 0);
  run(rng, 5, 1, 6, 5, 100, 0);
  run(rng, 5, 1, 5, 4, 100, 0);
  run(rng, 5, 1, 5, 5, 4, 0);
  run(rng, 5, 1, 5, 5, 0, 0);
  run(rng, 5, 1, 5, 5, -2, 0);
  run(rng, 0, 1, 0, 1, 0, 0);
  run(rng, 5, 1, 5, 4, -1, 0);  // an error wins over the query

  // End to end as DGEEV calls it: dense and DPR1 matrices.
  for (int n : {139, 160, 200, 300, 400}) {
    for (std::uint64_t seed = 0; seed < 3; ++seed) {
      end_to_end(tu::random_matrix(n, 1000 * n + seed), n);
      const gen::Band bands[] = {gen::Band::Lin, gen::Band::Log4, gen::Band::Log4Norm,
                                 gen::Band::Wide7};
      for (gen::Band band : bands) {
        gen::Dpr1Spec spec;
        spec.band = band;
        spec.real_frac = seed == 2 ? 0.25 : 0.0;
        end_to_end(gen::dpr1_matrix(n, spec, seed, "dgehrd_dpr1").a, n);
      }
    }
  }

  int sizes_seen = 0;
  for (int nb = 2; nb <= 32; ++nb) sizes_seen += tally.blocked_nb[nb] > 0;
  std::printf("dgehrd blocked calls by nb:");
  for (int nb = 2; nb <= 32; ++nb) std::printf(" %d:%ld", nb, tally.blocked_nb[nb]);
  std::printf("\n");
  std::printf(
      "dgehrd: %ld calls (%ld unblocked, %ld of them with NH >= 130; %ld blocked; %ld queries; "
      "%ld quick returns; %ld argument errors; %ld end-to-end, %ld of them blocked); %ld results "
      "with NaN, %ld NaN-only mismatches\n",
      tally.calls, tally.unblocked, tally.unblocked_nh_ge_130, tally.blocked, tally.queries,
      tally.quick, tally.errors, tally.end_to_end, tally.blocked_dgeev, hrd::g_nan_results,
      hrd::g_nan_only);
  CHECK(tally.blocked > 0 && tally.unblocked_nh_ge_130 > 0 && tally.errors >= 9,
        "a case class is empty");
  CHECK(sizes_seen == 31, "block sizes 2..32 seen: %d", sizes_seen);
  CHECK(tally.blocked_dgeev == tally.end_to_end, "an end-to-end case did not go blocked");
  return tu::finish("test_dgehrd");
}
