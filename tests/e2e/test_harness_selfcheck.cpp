// Self-check of the end-to-end harness: it must pass without any C++ port.
//
// Refs:    [LUG99]; [LAP12]
//
// Proves that cmp::pipeline_reference (dlange -> dlascl -> dgebal('B') -> TAU
// zeroing -> dgehd2 -> isolated copy + dlahqr(F,F) -> dlascl) equals reference
// dgeev_ bit for bit, for every generator family and every N <= 75. Only then
// can "C++ == Fortran pipeline" be read as "C++ == DGEEV" (docs/porting-notes.md).
//
// What "equal" means, per kind of case:
//   * finite input, DLAHQR converges: wr, wi and info bit-identical to dgeev_.
//   * finite input, DLAHQR fails (info > 0): reference DHSEQR then rescues with
//     DLAQR0 (dhseqr.f:468-501), which the pipeline deliberately does not do
//     (deviation 3). These cases are counted and listed, not compared, and the
//     standard families must never need the rescue.
//   * NaN / Inf input: reference dgeev_ has no defined result. Where DGEBAL's
//     NaN guard fires it returns info = -3 with ILO/IHI unset and dgeev_ goes on
//     regardless; elsewhere (1x1 blocks, or Inf turned into zeros by DLASCL) it
//     returns a wrong spectrum with info 0. The pipeline's contract is info =
//     -4 (deviation 4), so the check is: pipeline info is -4, dgeev_ returns
//     (through the non-stopping XERBLA) without crashing, and the guard fires on
//     dense NaN input, which justifies rejecting such input up front.
//
// It also checks the harness's own tools: generator determinism, that DPR1
// eigenvalues are zeros of sigma, the matching, the condition-scaled error,
// the trace check, and the first-divergence report.
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "compare.hpp"
#include "fortran_ref.hpp"
#include "generators.hpp"
#include "test_util.hpp"

namespace {

struct Tally {
  long cases = 0, bitwise = 0, rescued = 0, nonfinite = 0;
  std::map<std::string, long> rescued_by_family;
  long guard_fired = 0, guard_missed = 0;  // DGEBAL's NaN guard on non-finite input
};

// Compare one matrix; returns nothing, records into CHECK and the tally.
void check_case(const gen::TestMatrix& tm, int lda, std::uint64_t seed, Tally& t) {
  const int n = tm.n;
  const std::vector<double> a = gen::padded(tm, lda, seed);
  cmp::Stages ref;
  cmp::pipeline_reference(n, a.data(), lda, ref);
  ++t.cases;

  std::vector<double> wr, wi;
  fref::reset_xerbla();
  const int info_g = cmp::dgeev_reference(n, a.data(), lda, wr, wi);

  if (tm.nonfinite) {
    ++t.nonfinite;
    CHECK(ref.info == -4, "%s n=%d: pipeline info %d, expected -4", tm.name.c_str(), n, ref.info);
    if (ref.info_bal == -3) {
      // DGEBAL's NaN guard (dgebal.f:360-364) fired. Reference dgeev_ ignores that info and
      // continues with ILO/IHI unset, so its result is undefined; it must still return,
      // having reported through XERBLA.
      ++t.guard_fired;
      CHECK(fref::g_xerbla.count >= 1, "%s n=%d: dgeev_ never reached XERBLA", tm.name.c_str(), n);
    } else {
      // The guard cannot fire when DGEBAL permutes the matrix into 1x1 blocks before it
      // measures any norm (n = 1, triangular input), or when DLASCL turned an Inf input
      // into zeros plus one NaN (ANRM = Inf: A is multiplied by 0, dlascl.f:262-267).
      // Reference dgeev_ then returns a wrong spectrum with info = 0, silently. The
      // contract (-4) rejects such input instead, which is why it is checked up front.
      ++t.guard_missed;
    }
    // A dense random matrix (n >= 2) with one NaN has no isolated rows or columns: the guard must fire.
    if (tm.name == "nan_entry" && n >= 2) CHECK(ref.info_bal == -3, "nan_entry n=%d: DGEBAL info %d, expected -3", n, ref.info_bal);
    return;
  }
  CHECK(ref.info_bal == 0, "%s n=%d: DGEBAL info %d on finite input", tm.name.c_str(), n, ref.info_bal);
  if (n == 0) {
    CHECK(info_g == 0 && ref.info == 0, "n=0: info %d / %d", info_g, ref.info);
    return;
  }
  if (ref.info > 0) {  // DLAHQR failed: dgeev_ rescued with DLAQR0
    ++t.rescued;
    ++t.rescued_by_family[tm.name];
    CHECK(!tm.standard, "%s n=%d seed=%llu: standard case needed the DLAQR0 rescue (info %d)",
          tm.name.c_str(), n, (unsigned long long)seed, ref.info);
    return;
  }
  ++t.bitwise;
  CHECK(info_g == ref.info, "%s n=%d seed=%llu: info dgeev_ %d vs pipeline %d", tm.name.c_str(), n,
        (unsigned long long)seed, info_g, ref.info);
  const long dr = tu::first_diff(wr.data(), ref.wr.data(), static_cast<std::size_t>(n));
  const long di = tu::first_diff(wi.data(), ref.wi.data(), static_cast<std::size_t>(n));
  CHECK(dr < 0, "%s n=%d seed=%llu lda=%d: wr[%ld] dgeev_ %.17g vs pipeline %.17g", tm.name.c_str(), n,
        (unsigned long long)seed, lda, dr, dr < 0 ? 0.0 : wr[dr], dr < 0 ? 0.0 : ref.wr[dr]);
  CHECK(di < 0, "%s n=%d seed=%llu lda=%d: wi[%ld] dgeev_ %.17g vs pipeline %.17g", tm.name.c_str(), n,
        (unsigned long long)seed, lda, di, di < 0 ? 0.0 : wi[di], di < 0 ? 0.0 : ref.wi[di]);
}

// Pipeline vs dgeev_ over every family. All N in 0..75 get 3 seeds; the
// kSizes <= 75 get 10 seeds in total (seeds 3..9 on top).
void sweep_pipeline_vs_dgeev(Tally& t) {
  for (const gen::Family& fam : gen::families()) {
    for (int n = 0; n <= 75; ++n) {
      bool in_ksizes = false;
      for (int k : tu::kSizes) in_ksizes |= (k == n);
      const int nseeds = in_ksizes ? 10 : 3;
      for (int seed = 0; seed < nseeds; ++seed) {
        const gen::TestMatrix tm = fam.make(n, seed);
        const int lda = (seed % 3 == 2) ? (n > 1 ? n : 1) + 2 : (n > 1 ? n : 1);  // some with padding
        check_case(tm, lda, seed, t);
      }
    }
  }
  for (const gen::TestMatrix& tm : gen::fixed_edge_cases()) {
    check_case(tm, tm.lda, 0, t);
    check_case(tm, tm.lda + 3, 1, t);
  }
}

// The DPR1 generator must build matrices whose eigenvalues are zeros of sigma.
void check_dpr1_generator() {
  const char* fams[] = {"dpr1_lin_s0.001_d1", "dpr1_lin_s0.1_d1", "dpr1_lin_s1_d1", "dpr1_lin_s0.1_d0.5",
                        "dpr1_lin_s0.1_d2", "dpr1_lin_s0.1_real0.5"};
  double worst = 0.0;
  for (const char* name : fams) {
    const gen::Family* fam = nullptr;
    for (const auto& f : gen::families())
      if (f.name == name) fam = &f;
    CHECK(fam != nullptr, "family %s missing", name);
    if (!fam) continue;
    for (int n : {1, 2, 3, 6, 21, 40, 79, 80}) {
      const gen::TestMatrix tm = fam->make(n, 5);
      CHECK(tm.has_dpr1, "%s has no DPR1 data", name);
      std::vector<double> wr, wi;
      const int info = cmp::dgeev_reference(n, tm.a.data(), tm.lda, wr, wi);
      CHECK(info == 0, "%s n=%d dgeev_ info %d", name, n, info);
      for (int i = 0; i < n; ++i) {
        double mag = 0.0;
        const gen::cplx f = gen::dpr1_sigma(tm.dpr1, gen::cplx(wr[i], wi[i]), nullptr, &mag);
        const double rel = std::abs(f) / mag;
        worst = std::max(worst, rel);
        CHECK(rel < 1e-6, "%s n=%d lambda_%d: |sigma|/sum|t| = %.3e", name, n, i, rel);
      }
    }
  }
  std::printf("DPR1 generator: worst |sigma(lambda)|/sum|terms| over dgeev_ eigenvalues = %.2e\n", worst);
}

void check_generator_determinism_and_structure() {
  for (const gen::Family& fam : gen::families()) {
    for (int n : {0, 1, 2, 7, 33}) {
      const gen::TestMatrix x = fam.make(n, 4), y = fam.make(n, 4);
      CHECK(x.n == n && x.lda == (n > 1 ? n : 1), "%s n=%d: bad shape", fam.name.c_str(), n);
      if (!x.nonfinite)
        CHECK(tu::bits_equal(x.a.data(), y.a.data(), x.a.size()), "%s n=%d: not deterministic",
              fam.name.c_str(), n);
      CHECK(x.standard == fam.standard, "%s: standard flag disagrees with family", fam.name.c_str());
      if (n >= 1) {
        const bool finite = cmp::all_finite(n, x.a.data(), x.lda);
        CHECK(finite == !x.nonfinite, "%s n=%d: nonfinite flag %d but finite=%d", fam.name.c_str(), n,
              (int)x.nonfinite, (int)finite);
      }
    }
  }
  // Different seeds must give different matrices for the random families.
  const gen::TestMatrix p = gen::families()[0].make(10, 1), q = gen::families()[0].make(10, 2);
  CHECK(!tu::bits_equal(p.a.data(), q.a.data(), p.a.size()), "random_normal: seeds 1 and 2 collide");
  // The Lin band: 40 pairs, beta linear from 2*pi*1.6e5 to 2*pi*1.6e8 rad/s,
  // Re p = -beta/100.
  gen::Dpr1Spec sp;
  const gen::TestMatrix t80 = gen::dpr1_matrix(80, sp, 0, "check");
  CHECK(t80.dpr1.p.size() == 40, "Lin band has %zu pairs", t80.dpr1.p.size());
  CHECK(std::fabs(t80.dpr1.p.front().imag() - 2.0 * gen::kPi * 0.16e6) < 1e-3, "lowest beta %.6e",
        t80.dpr1.p.front().imag());
  CHECK(std::fabs(t80.dpr1.p.back().imag() - 2.0 * gen::kPi * 160e6) < 1e-3, "highest beta %.6e",
        t80.dpr1.p.back().imag());
  CHECK(std::fabs(t80.dpr1.p.back().real() + t80.dpr1.p.back().imag() / 100.0) < 1e-3, "Re p != -beta/100");
}

void check_matching() {
  // A spectrum with reals and pairs, shuffled units, tiny perturbations.
  const int n = 7;
  const double ar[n] = {1.0, 2.0, 2.0, -3.0, -3.0, 0.5, 9.0};
  const double ai[n] = {0.0, 4.0, -4.0, 1.0, -1.0, 0.0, 0.0};
  const double br[n] = {-3.0 + 1e-13, -3.0 + 1e-13, 0.5 - 1e-12, 9.0 + 1e-12, 1.0 + 1e-13, 2.0 + 3e-13, 2.0 + 3e-13};
  const double bi[n] = {1.0, -1.0, 0.0, 0.0, 0.0, 4.0 + 1e-13, -4.0 - 1e-13};
  std::vector<int> perm;
  std::vector<double> dist;
  cmp::match_eigenvalues(n, ar, ai, br, bi, perm, dist);
  const int want[n] = {4, 5, 6, 0, 1, 2, 3};
  for (int i = 0; i < n; ++i) {
    CHECK(perm[i] == want[i], "match: perm[%d] = %d, want %d", i, perm[i], want[i]);
    CHECK(dist[i] < 1e-11, "match: dist[%d] = %.3e", i, dist[i]);
  }
  // A pair must map to a pair: conjugates stay adjacent and in order.
  CHECK(perm[2] == perm[1] + 1 && perm[4] == perm[3] + 1, "pairs split");
  // A real pair against a complex pair still gives a complete matching.
  const double cr[2] = {1.0, 1.0}, ci[2] = {0.0, 0.0}, dr[2] = {1.0, 1.0}, di[2] = {1e-9, -1e-9};
  cmp::match_eigenvalues(2, cr, ci, dr, di, perm, dist);
  CHECK((perm[0] == 0 && perm[1] == 1) || (perm[0] == 1 && perm[1] == 0), "mixed kinds: perm %d %d", perm[0],
        perm[1]);
  CHECK(dist[0] < 2e-9 && dist[1] < 2e-9, "mixed kinds: dist %.3e %.3e", dist[0], dist[1]);
}

void check_cond_error_and_trace() {
  const gen::Family* fam = nullptr;
  for (const auto& f : gen::families())
    if (f.name == "random_normal") fam = &f;
  for (int n : {1, 2, 10, 50, 80}) {
    const gen::TestMatrix tm = fam->make(n, 1);
    std::vector<double> wr, wi;
    const int info = cmp::dgeev_reference(n, tm.a.data(), tm.lda, wr, wi);
    CHECK(info == 0, "dgeev_ info %d", info);
    // The reference against itself: zero error, but dgeevx must have worked.
    cmp::CondError ce = cmp::cond_scaled_error(n, tm.a.data(), tm.lda, wr.data(), wi.data(), wr.data(), wi.data());
    CHECK(ce.ok && ce.max_err == 0.0, "n=%d self cond error %.3e ok=%d info=%d", n, ce.max_err, (int)ce.ok,
          ce.dgeevx_info);
    CHECK(ce.abnrm > 0.0, "n=%d abnrm %.3e", n, ce.abnrm);
    // A perturbation of a few ulps scaled by the bound: error must be of that order.
    std::vector<double> wr2 = wr, wi2 = wi;
    for (int i = 0; i < n; ++i) wr2[i] *= (1.0 + 4e-16);
    ce = cmp::cond_scaled_error(n, tm.a.data(), tm.lda, wr2.data(), wi2.data(), wr.data(), wi.data());
    CHECK(ce.ok && ce.max_err > 0.0 && ce.max_err < 10.0 * n, "n=%d perturbed cond error %.3e", n, ce.max_err);
    const cmp::TraceCheck tc = cmp::trace_check(n, tm.a.data(), tm.lda, wr.data());
    CHECK(tc.ok, "n=%d trace check: diff %.3e bound %.3e", n, tc.diff, tc.bound);
  }
  // A deliberately wrong eigenvalue sum must fail the trace check.
  const gen::TestMatrix tm = fam->make(20, 3);
  std::vector<double> wr, wi;
  cmp::dgeev_reference(20, tm.a.data(), tm.lda, wr, wi);
  wr[3] += 1e-6;
  CHECK(!cmp::trace_check(20, tm.a.data(), tm.lda, wr.data()).ok, "trace check missed a 1e-6 error");
}

void check_divergence_report() {
  // Build a reference, copy it as the "C++" side, then damage one stage at a time.
  const gen::Family* fam = nullptr;
  for (const auto& f : gen::families())
    if (f.name == "random_normal") fam = &f;
  const gen::TestMatrix tm = fam->make(12, 2);
  cmp::Stages ref;
  cmp::pipeline_reference(tm.n, tm.a.data(), tm.lda, ref);
  std::string msg;
  CHECK(cmp::first_divergence(ref, ref, msg) == cmp::kNone, "identical stages reported as different");

  auto flip = [](double& x) { x = std::nextafter(x, 1e300); };
  struct Case { int stage; std::function<void(cmp::Stages&)> damage; };
  const Case cases[] = {
      {cmp::kScaling, [&](cmp::Stages& s) { s.anrm *= 2.0; }},
      {cmp::kBalance, [&](cmp::Stages& s) { flip(s.a_bal[5]); }},
      {cmp::kBalance, [&](cmp::Stages& s) { s.ilo += 1; }},
      {cmp::kHessenberg, [&](cmp::Stages& s) { flip(s.tau[2]); }},
      {cmp::kHessenberg, [&](cmp::Stages& s) { flip(s.a_hess[20]); }},
      {cmp::kQr, [&](cmp::Stages& s) { flip(s.wr_raw[4]); }},
      {cmp::kQr, [&](cmp::Stages& s) { s.info_qr = 3; }},
      {cmp::kFinal, [&](cmp::Stages& s) { flip(s.wi[7]); }},
      {cmp::kFinal, [&](cmp::Stages& s) { s.info = 1; }},
  };
  for (const Case& c : cases) {
    cmp::Stages bad = ref;
    c.damage(bad);
    const int st = cmp::first_divergence(bad, ref, msg);
    CHECK(st == c.stage, "damage at stage %d reported at %d (%s)", c.stage, st, msg.c_str());
    CHECK(!msg.empty(), "empty divergence message");
  }
  // Two damages: the earlier stage is the one reported.
  cmp::Stages two = ref;
  flip(two.wr[1]);
  flip(two.a_bal[0]);
  CHECK(cmp::first_divergence(two, ref, msg) == cmp::kBalance, "earliest stage not reported first");
}

}  // namespace

int main() {
  Tally t;
  sweep_pipeline_vs_dgeev(t);
  std::printf("pipeline vs dgeev_: %ld cases; %ld bit-identical (wr, wi, info), %ld NaN/Inf checked by contract, "
              "%ld left out because DLAHQR failed and dgeev_ rescued with DLAQR0\n",
              t.cases, t.bitwise, t.nonfinite, t.rescued);
  for (const auto& kv : t.rescued_by_family)
    std::printf("  DLAQR0 rescue needed: %-24s %ld matrices\n", kv.first.c_str(), kv.second);
  std::printf("non-finite input: %ld cases, DGEBAL's NaN guard fired on %ld (dgeev_ undefined there), "
              "never reached on %ld (isolated 1x1 blocks or Inf scaled to zeros); contract info = -4 in all\n",
              t.nonfinite, t.guard_fired, t.guard_missed);
  check_dpr1_generator();
  check_generator_determinism_and_structure();
  check_matching();
  check_cond_error_and_trace();
  check_divergence_report();
  return tu::finish("test_harness_selfcheck");
}
