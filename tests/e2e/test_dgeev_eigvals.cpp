// End-to-end acceptance test for lapack_cpp::dgeev_eigvals.
//
// Refs:    [LUG99] error bounds; [GVL13] §7.2
//
// For every generator family, every size in {0} + kSizes, several seeds, and
// both lda = n and lda > n, it requires:
//   1. C++ staged pipeline == Fortran pipeline at every stage, bit for bit
//      (A after scaling, dgebal, dgehd2, dlahqr; ilo, ihi, scale, tau, wr, wi,
//      info). A failure names the FIRST diverging stage and the first element.
//   2. dgeev_eigvals (the driver) == Fortran pipeline: wr, wi, info bit for bit
//      (info = -4 for non-finite input, wr/wi then unspecified).
//   3. N <= 75: driver == reference dgeev_ bit for bit (wherever DLAHQR
//      converged; reference dgeev_ rescues failures with DLAQR0, deviation 3).
//   4. N > 75: max_i |dl_i| / (u * ABNRM / RCONDE_i) <= 10 N, with ABNRM and
//      RCONDE from dgeevx_('B','V','V','E'); the actual maximum is reported.
//   5. The trace check |sum wr - trace(A)| <= 10 N u ||A||_F.
//   6. No info != 0 on the standard set (random, legacy, every DPR1 family, and
//      the N(0,1) scaling-boundary families). Natural info > 0 never occurs on
//      that set, so the INFO > 0 path of the driver (dgeev_eigvals.hpp, the
//      undo-scaling block, and its twin in compare.hpp) is NOT reached by it.
//      It is reached by the hard7_* families (generators.hpp, hard_b7_matrix):
//      a 7x7 +-1 matrix on which DLAHQR returns info > 0 once DGEEV has scaled
//      it down to BIGNUM, embedded so that ilo > 1, ihi < n and eigenvalues
//      converge before the failure. Check 2 compares those bit for bit with the
//      Fortran pipeline INCLUDING the entries of wr/wi the driver never writes
//      (both sides start from the same sentinel), and check 8 verifies the INFO
//      contract from the raw DHSEQR output without using either undo-scaling
//      code. The run fails if those families stop producing the cases below
//      (see the coverage checks at the end of main).
//   7. Known eigenvalues (triangular, companion of z^n - 1, Jordan, ...) are
//      reproduced within the generator's tolerance.
//   8. INFO > 0: wr/wi hold the unscaled raw eigenvalues for 1..ilo-1 and
//      info+1..n and the untouched sentinel for ilo..info.
//   9. Scaling thresholds: the anrm_* families (generators.hpp,
//      random_anrm_matrix) set the largest entry to an exact multiple (0.51 ..
//      5, and 1 +- 1 ulp) of SMLNUM = 2^-459 or BIGNUM = 2^459, dense and with
//      isolated blocks (ilo > 1, ihi < n). Check 2 then pins every comparison
//      and constant in the driver's range test (a threshold off by a factor of
//      2 or 4 scales a matrix the Fortran leaves alone, or the reverse, and the
//      bits differ); check 9 pins the generator itself to the side of the
//      threshold its name says. Equal to the threshold (x1) is the one case
//      that cannot be told apart: DLASCL(c, c) is a no-op, so `>=` and `<=`
//      in the driver are equivalent mutants.
//
// If this test ever fails, the
// output is a table of how many cases first diverge at each stage (so the
// failing routine is named), plus the first few messages per category.
//
// Build with -DFORTRAN_STANDIN to replace the C++ side by the Fortran
// pipeline itself: every comparison then reduces to "Fortran == Fortran" and
// only the harness (thresholds, matching, dgeevx use) is exercised. That mode
// is how the N > 75 tolerance was validated before the port existed.
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "compare.hpp"
#include "fortran_ref.hpp"
#include "generators.hpp"
#include "test_util.hpp"
#include "lapack_cpp/fpenv.hpp"
#include "lapack_cpp/selftest.hpp"

namespace {

// ---- the C++ side (or its stand-in) ---------------------------------------
#ifdef FORTRAN_STANDIN
void cpp_pipeline(int n, const double* a, int lda, cmp::Stages& s) { cmp::pipeline_reference(n, a, lda, s); }
int cpp_driver(int n, std::vector<double> a, int lda, std::vector<double>& wr, std::vector<double>& wi) {
  cmp::Stages s;
  cmp::pipeline_reference(n, a.data(), lda, s);
  wr = s.wr;
  wi = s.wi;
  return s.info;
}
#else
void cpp_pipeline(int n, const double* a, int lda, cmp::Stages& s) { cmp::pipeline_cpp(n, a, lda, s); }
int cpp_driver(int n, std::vector<double> a, int lda, std::vector<double>& wr, std::vector<double>& wi) {
  wr.assign(static_cast<std::size_t>(n > 0 ? n : 1), cmp::kSentinel);
  wi.assign(static_cast<std::size_t>(n > 0 ? n : 1), cmp::kSentinel);
  std::vector<double> work(static_cast<std::size_t>(lapack_cpp::dgeev_eigvals_workspace(n)));
  return lapack_cpp::dgeev_eigvals(n, a.data(), lda, wr.data(), wi.data(), work.data());
}
#endif

// ---- reporting --------------------------------------------------------------
// Counts every failure, prints the first few per category, and feeds the
// shared CHECK counters so tu::finish() returns the exit code.
struct Category {
  long checks = 0, failures = 0;
  std::vector<std::string> first;
};
std::map<std::string, Category> g_cat;
constexpr std::size_t kShowPerCategory = 3;

void record(const std::string& category, bool ok, const std::string& label, const std::string& msg) {
  Category& c = g_cat[category];
  ++c.checks;
  ++tu::g_checks;
  if (ok) return;
  ++c.failures;
  ++tu::g_failures;
  if (c.first.size() < kShowPerCategory) c.first.push_back(label + ": " + msg);
}

std::string label_of(const gen::TestMatrix& tm, int lda, std::uint64_t seed) {
  char buf[160];
  std::snprintf(buf, sizeof buf, "%s n=%d seed=%llu lda=%d", tm.name.c_str(), tm.n, (unsigned long long)seed, lda);
  return buf;
}

// ---- running statistics -------------------------------------------------------
long g_stage_first[cmp::kNumStages + 2] = {0};  // index = stage + 2, kNonFinite = -2 ... kFinal = 4
double g_max_cond = 0.0;
std::string g_max_cond_label;
std::map<int, double> g_max_cond_by_n;
long g_cond_cases = 0, g_cond_unassessed = 0, g_cond_unbounded = 0;
std::map<std::string, long> g_unbounded_by_family;  // eigenvalues with RCONDE == 0, per family
double g_max_trace_ratio = 0.0;
std::string g_max_trace_label;
double g_max_known = 0.0;
long g_bit_cases = 0, g_dgeev_cases = 0, g_cases = 0, g_rescue_skipped = 0;
// Coverage of the INFO > 0 undo-scaling path (reference pipeline's own values).
long g_scaled_iso_to_big = 0, g_scaled_iso_to_sml = 0, g_anrm_cases = 0;  // scaled, ilo > 1, ihi < n, ilo < ihi, info 0
long g_info_pos = 0, g_info_pos_scaled = 0, g_info_pos_scaled_ilo = 0, g_info_pos_scaled_tail = 0,
     g_info_pos_scaled_partial = 0, g_info_pos_scaled_to_sml = 0;

bool bits_ok(const std::vector<double>& x, const std::vector<double>& y, int n, long* first) {
  *first = n > 0 ? tu::first_diff(x.data(), y.data(), static_cast<std::size_t>(n)) : -1;
  return *first < 0;
}

void run_case(const gen::TestMatrix& tm, int lda, std::uint64_t seed) {
  const int n = tm.n;
  const std::string label = label_of(tm, lda, seed);
  const std::vector<double> a = gen::padded(tm, lda, seed);
  ++g_cases;

  // 1. Stage by stage against the Fortran pipeline.
  cmp::Stages ref, cpp;
  cmp::pipeline_reference(n, a.data(), lda, ref);
  cpp_pipeline(n, a.data(), lda, cpp);
  std::string msg;
  const int stage = cmp::first_divergence(cpp, ref, msg);
  ++g_stage_first[stage + 2];
  record("1. stages == Fortran pipeline", stage == cmp::kNone, label,
         std::string("first diverging stage: ") + cmp::stage_name(stage) + ": " + msg);

  // 2. The driver itself against the Fortran pipeline.
  std::vector<double> wr, wi;
  const int info = cpp_driver(n, a, lda, wr, wi);
  long k = -1;
  if (tm.nonfinite) {
    record("2. driver == Fortran pipeline", info == ref.info, label,
           "info " + std::to_string(info) + " vs " + std::to_string(ref.info) + " (non-finite input)");
    return;  // wr/wi are unspecified for non-finite input; nothing more to compare
  }
  bool eq = info == ref.info;
  std::string why = eq ? "" : "info " + std::to_string(info) + " vs " + std::to_string(ref.info);
  if (eq && n > 0 && !bits_ok(wr, ref.wr, n, &k)) {
    eq = false;
    why = "wr[" + std::to_string(k) + "] " + std::to_string(wr[k]) + " vs " + std::to_string(ref.wr[k]) +
          (stage == cmp::kNone ? " (stages agree, so the glue in dgeev_eigvals differs)" : "");
  }
  if (eq && n > 0 && !bits_ok(wi, ref.wi, n, &k)) {
    eq = false;
    why = "wi[" + std::to_string(k) + "] differs from the pipeline";
  }
  record("2. driver == Fortran pipeline", eq, label, why);

  // 8. INFO > 0: the entries of wr/wi against an oracle independent of every
  // undo-scaling implementation, and the coverage of the path.
  if (info > 0) {
    const std::string e8 = cmp::info_entries_error(ref, wr, wi, info);
    record("8. info > 0: unscaled / untouched entries", e8.empty(), label, e8);
    ++g_info_pos;
    if (ref.scalea) {
      ++g_info_pos_scaled;
      if (ref.ilo > 1) ++g_info_pos_scaled_ilo;              // wr(1:ilo-1) must be unscaled (the info>0 block)
      if (n - info >= 1) ++g_info_pos_scaled_tail;           // wr(info+1:n) must be unscaled (offset wr + info)
      if (info < ref.ihi) ++g_info_pos_scaled_partial;       // some of the active block converged first
      if (ref.cscale < 1.0) ++g_info_pos_scaled_to_sml;        // scaled to SMLNUM (no failing matrix is known there)
    }
  }

  // 9. The scaling-boundary families must sit where their names say.
  if (tm.name.compare(0, 5, "anrm_") == 0 && n >= 1) {
    const bool sml = tm.name.compare(5, 6, "smlnum") == 0;
    std::string tag = tm.name.substr(13);                    // after "anrm_smlnum_x" / "anrm_bignum_x"
    if (tag.size() > 4 && tag.compare(tag.size() - 4, 4, "_iso") == 0) tag.erase(tag.size() - 4);
    const double mult = tag == "1-ulp" ? 1.0 - 0x1p-53 : tag == "1+ulp" ? 1.0 + 0x1p-52 : std::strtod(tag.c_str(), nullptr);
    const double thr = sml ? 0x1p-459 : 0x1p459;
    const bool want_scaled = sml ? mult < 1.0 : mult > 1.0;
    ++g_anrm_cases;
    char b9[200];
    std::snprintf(b9, sizeof b9, "anrm %.17g (want %.17g = %s x %s), scalea %d (want %d), cscale %g", ref.anrm,
                  thr * mult, sml ? "SMLNUM" : "BIGNUM", tag.c_str(), (int)ref.scalea, (int)want_scaled, ref.cscale);
    record("9. anrm_* families sit on the intended side of the threshold",
           tu::bits_equal(ref.anrm, thr * mult) && ref.scalea == want_scaled &&
               (!want_scaled || tu::bits_equal(ref.cscale, thr)),
           label, b9);
  }
  if (ref.scalea && ref.info == 0 && ref.ilo > 1 && ref.ihi < n && ref.ilo < ref.ihi) {
    if (ref.cscale < 1.0) ++g_scaled_iso_to_sml; else ++g_scaled_iso_to_big;
  }

  // 6. The standard set must converge.
  if (tm.standard) record("6. standard set has info == 0", info == 0, label, "info " + std::to_string(info));
  if (info != 0 || n == 0) return;

  // 3 and 4. Against reference dgeev_ (only where DLAHQR converged; otherwise
  // dgeev_ is the DLAQR0 rescue, deviation 3).
  if (ref.info == 0) {
    std::vector<double> wrg, wig;
    const int info_g = cmp::dgeev_reference(n, a.data(), lda, wrg, wig);
    ++g_dgeev_cases;
    if (n <= 75) {
      ++g_bit_cases;
      bool same = info == info_g;
      std::string w = same ? "" : "info " + std::to_string(info) + " vs dgeev_ " + std::to_string(info_g);
      if (same && !bits_ok(wr, wrg, n, &k)) { same = false; w = "wr[" + std::to_string(k) + "] differs from dgeev_"; }
      if (same && !bits_ok(wi, wig, n, &k)) { same = false; w = "wi[" + std::to_string(k) + "] differs from dgeev_"; }
      record("3. N <= 75: driver == dgeev_ bit for bit", same, label, w);
    } else if (info_g == 0) {
      const cmp::CondError ce =
          cmp::cond_scaled_error(n, a.data(), lda, wr.data(), wi.data(), wrg.data(), wig.data());
      if (!ce.ok) {
        ++g_cond_unassessed;  // dgeevx itself failed (info > 0): no bound to scale by
      } else {
        ++g_cond_cases;
        g_cond_unbounded += ce.n_unbounded;
        if (ce.n_unbounded > 0) g_unbounded_by_family[tm.name] += ce.n_unbounded;
        if (ce.max_err > g_max_cond) { g_max_cond = ce.max_err; g_max_cond_label = label; }
        double& m = g_max_cond_by_n[n];
        if (ce.max_err > m) m = ce.max_err;
        char buf[160];
        std::snprintf(buf, sizeof buf, "max condition-scaled error %.3e > 10N = %d (worst eigenvalue %d)",
                      ce.max_err, 10 * n, ce.worst);
        record("4. N > 75: condition-scaled error <= 10 N", ce.max_err <= 10.0 * n, label, buf);
      }
    }
  } else {
    ++g_rescue_skipped;
  }

  // 5. Trace check on the driver's result.
  const cmp::TraceCheck tc = cmp::trace_check(n, a.data(), lda, wr.data());
  if (tc.ratio > g_max_trace_ratio) { g_max_trace_ratio = tc.ratio; g_max_trace_label = label; }
  char tbuf[160];
  std::snprintf(tbuf, sizeof tbuf, "|sum wr - trace| = %.3e > bound %.3e", tc.diff, tc.bound);
  record("5. trace check", tc.ok, label, tbuf);

  // 7. Known eigenvalues.
  if (!tm.known.empty()) {
    const double err = cmp::known_eigenvalue_error(n, wr.data(), wi.data(), tm.known);
    g_max_known = std::max(g_max_known, err);
    char kbuf[160];
    std::snprintf(kbuf, sizeof kbuf, "max error vs known eigenvalues %.3e > tol %.3e", err, tm.known_tol);
    record("7. known eigenvalues", err <= tm.known_tol, label, kbuf);
  }
}

int seeds_for(int n) { return n <= 16 ? 6 : n <= 75 ? 3 : n <= 100 ? 2 : 1; }

}  // namespace

int main() {
#ifndef FORTRAN_STANDIN
  // 0. The build self-test (selftest.hpp) and the floating-point environment (fpenv.hpp): the bit-for-bit
  //    checks below assume both, and a failure here names the cause at once.
  record("selftest", lapack_cpp::fp_environment_ok(), "fp_environment_status",
         "non-default floating-point environment, status " + std::to_string(lapack_cpp::fp_environment_status()));
  record("selftest", lapack_cpp::check_bit_identical_build(), "check_bit_identical_build",
         std::to_string(lapack_cpp::bit_identity_mismatches()) + " of 4 self-test matrices differ from reference LAPACK");
#endif
  std::vector<int> sizes = {0};
  sizes.insert(sizes.end(), tu::kSizes.begin(), tu::kSizes.end());

  for (const gen::Family& fam : gen::families()) {
    for (int n : sizes) {
      if (n > fam.max_n) continue;
      for (int seed = 0; seed < seeds_for(n); ++seed) {
        const gen::TestMatrix tm = fam.make(n, seed);
        const int lda0 = tm.lda;
        run_case(tm, seed % 3 == 2 ? lda0 + 3 : lda0, seed);  // every third seed with lda > n
      }
    }
  }
  for (const gen::TestMatrix& tm : gen::fixed_edge_cases()) {
    run_case(tm, tm.lda, 0);
    run_case(tm, tm.lda + 3, 1);
  }

  // ---- summary ----------------------------------------------------------------
  std::printf("\n== test_dgeev_eigvals summary (%ld cases) ==\n", g_cases);
#ifdef FORTRAN_STANDIN
  std::printf("(Fortran stand-in build: the C++ side is the Fortran pipeline itself)\n");
#endif
  std::printf("first diverging stage, C++ pipeline vs Fortran pipeline:\n");
  for (int st = cmp::kNonFinite; st < cmp::kNumStages; ++st) {
    const long c = g_stage_first[st + 2];
    const char* name = st == cmp::kNone ? "none (bit-identical)" : cmp::stage_name(st);
    if (c > 0 || st >= cmp::kScaling || st == cmp::kNone) std::printf("  %-38s %ld\n", name, c);
  }
  for (const auto& kv : g_cat) {
    std::printf("%-46s %ld checks, %ld failures\n", kv.first.c_str(), kv.second.checks, kv.second.failures);
    for (const std::string& m : kv.second.first) std::printf("    FAIL %s\n", m.c_str());
  }
  std::printf("N <= 75 bit-for-bit vs dgeev_: %ld cases (DLAQR0-rescued cases left out: %ld)\n", g_bit_cases,
              g_rescue_skipped);
  std::printf("N > 75 condition-scaled error: %ld cases assessed, %ld not assessable (dgeevx failed), "
              "%ld eigenvalues with infinite bound (RCONDE = 0)\n",
              g_cond_cases, g_cond_unassessed, g_cond_unbounded);
  std::printf("  MAX condition-scaled error = %.3e  (bound 10N = 10 * n; case: %s)\n", g_max_cond,
              g_max_cond_label.empty() ? "-" : g_max_cond_label.c_str());
  for (const auto& kv : g_unbounded_by_family)
    std::printf("    RCONDE = 0 (no bound, excluded): %-24s %ld eigenvalues\n", kv.first.c_str(), kv.second);
  for (const auto& kv : g_max_cond_by_n)
    std::printf("    N = %3d: max %.3e  (bound %d)\n", kv.first, kv.second, 10 * kv.first);
  std::printf("trace check: max |sum wr - trace| / (10 N u ||A||_F) = %.3e (case: %s)\n", g_max_trace_ratio,
              g_max_trace_label.empty() ? "-" : g_max_trace_label.c_str());
  std::printf("known eigenvalues: max error %.3e\n", g_max_known);
  std::printf("INFO > 0 path: %ld cases with info > 0; %ld scaled; of those %ld with ilo > 1, %ld with "
              "eigenvalues info+1..n, %ld with info < ihi, %ld scaled to SMLNUM\n",
              g_info_pos, g_info_pos_scaled, g_info_pos_scaled_ilo, g_info_pos_scaled_tail,
              g_info_pos_scaled_partial, g_info_pos_scaled_to_sml);
  std::printf("scaling: %ld anrm_* cases on exact multiples of the thresholds; scaled with partial isolation "
              "(ilo > 1, ihi < n, info 0): %ld scaled to SMLNUM, %ld to BIGNUM\n",
              g_anrm_cases, g_scaled_iso_to_sml, g_scaled_iso_to_big);
  CHECK(g_anrm_cases >= 1000, "anrm_* families ran only %ld cases", g_anrm_cases);
  CHECK(g_scaled_iso_to_sml >= 50 && g_scaled_iso_to_big >= 50, "scaled + partial isolation: %ld scaled to SMLNUM, %ld to BIGNUM",
        g_scaled_iso_to_sml, g_scaled_iso_to_big);
  // Coverage: without these cases the undo-scaling block for INFO > 0 is dead
  // code as far as the tests are concerned (mutants of it survived otherwise).
  CHECK(g_info_pos_scaled >= 100, "INFO > 0 with scaling: only %ld cases", g_info_pos_scaled);
  CHECK(g_info_pos_scaled_ilo >= 20, "INFO > 0, scaled, ilo > 1: only %ld cases", g_info_pos_scaled_ilo);
  CHECK(g_info_pos_scaled_tail >= 20, "INFO > 0, scaled, n - info >= 1: only %ld cases", g_info_pos_scaled_tail);
  CHECK(g_info_pos_scaled_partial >= 20, "INFO > 0, scaled, info < ihi: only %ld cases", g_info_pos_scaled_partial);
  return tu::finish("test_dgeev_eigvals");
}
