#pragma once
// End-to-end comparison tools.
//
// Refs:    [LUG99] error bounds; [GVL13] §7.2; [LAP12]
//
// 1. pipeline_reference: DGEEV's eigenvalue path built from reference LAPACK
//    routines, stage by stage, with every intermediate array captured.
// 2. pipeline_cpp: the same path built from the individual lapack_cpp
//    functions, with the same capture.
// 3. first_divergence: the first stage at which the two differ, with a
//    message naming the array element.
// 4. match_eigenvalues, cond_scaled_error, trace_check: tolerance tools for
//    the cases where bit equality is not expected (N > 75, GPU builds).
//
// Include fortran_ref.hpp-bearing translation units only once (this header
// pulls in fortran_ref.hpp, which defines xerbla_).
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "fortran_ref.hpp"
#include "lapack_cpp/lapack_cpp.hpp"
#include "test_util.hpp"

namespace cmp {

// Written into wr/wi before a stage runs, so entries a routine never touches
// (DLAHQR failure, quick returns) still compare bit for bit.
constexpr double kSentinel = -7777.0;

// Spacing of the subnormal doubles, 2^-1074: the finest absolute resolution a
// computed eigenvalue can have.
constexpr double kSubnormalGrid = 0x1p-1074;

inline bool all_finite(int n, const double* a, int lda) {
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      if (!std::isfinite(a[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * lda])) return false;
  return true;
}

// The five stages in pipeline order. A mismatch is reported at the earliest
// one, which names the work package to look at.
enum Stage { kNonFinite = -2, kNone = -1, kScaling = 0, kBalance, kHessenberg, kQr, kFinal, kNumStages };
inline const char* stage_name(int st) {
  switch (st) {
    case kNonFinite: return "non-finite input (info = -4)";
    case kScaling: return "scaling (dlange_max / dlascl_g)";
    case kBalance: return "dgebal";
    case kHessenberg: return "dgehd2 (with TAU zeroing)";
    case kQr: return "dhseqr_eigvals / dlahqr";
    case kFinal: return "undo scaling (dlascl_g on wr/wi)";
    default: return "none";
  }
}

// Everything the pipeline produced, stage by stage. Arrays hold the whole
// lda x n storage, so a stray write to the padding rows shows up too.
struct Stages {
  int n = 0, lda = 1;
  bool nonfinite = false;
  // after scaling (DGEEV 338-361)
  double anrm = 0.0, cscale = 0.0;
  bool scalea = false;
  std::vector<double> a_scaled;
  // after DGEBAL('B') (DGEEV 364)
  int ilo = 0, ihi = 0, info_bal = 0;
  std::vector<double> a_bal, scale;
  // after TAU zeroing + DGEHD2 (DGEHRD 249-254, DGEEV 371)
  int info_hess = 0;
  std::vector<double> a_hess, tau;
  // after the DHSEQR eigenvalue path (DHSEQR 424-466), before undoing the scaling
  int info_qr = 0;
  std::vector<double> a_qr, wr_raw, wi_raw;
  // after undoing the scaling (DGEEV 517-533): the DGEEV result
  int info = 0;
  std::vector<double> wr, wi;
};

inline void init_stages(Stages& s, int n, int lda, const double* a) {
  s = Stages{};
  s.n = n;
  s.lda = lda;
  s.nonfinite = !all_finite(n, a, lda);
  const std::size_t m = static_cast<std::size_t>(n > 0 ? n : 1);
  s.wr_raw.assign(m, kSentinel);
  s.wi_raw.assign(m, kSentinel);
  s.wr.assign(m, kSentinel);
  s.wi.assign(m, kSentinel);
  s.scale.assign(m, kSentinel);
  s.tau.assign(m, kSentinel);
}

// ---------------------------------------------------------------------------
// scale_consts: DGEEV's range-check constants, shared by both pipelines
//
// Fortran: SRC/dgeev.f:340-346 (LAPACK 3.12)
// Refs:    [LUG99]
//
// porting note 2: SMLNUM = sqrt(DLAMCH('S')) / DLAMCH('P'), BIGNUM = 1 / SMLNUM. The
// two pipelines pass their own epsilon and safmin, so a wrong constant in
// lapack_cpp::mach shows up as a scaling-stage mismatch.
// ---------------------------------------------------------------------------
struct ScaleConsts {
  double smlnum, bignum;
};
inline ScaleConsts scale_consts(double eps_p, double safmin) {
  ScaleConsts c;
  c.smlnum = std::sqrt(safmin) / eps_p;
  c.bignum = 1.0 / c.smlnum;
  return c;
}

// ---------------------------------------------------------------------------
// pipeline_reference: DGEEV('N','N') from reference routines, stage by stage
//
// Fortran: SRC/dgeev.f:338-372 (scale, balance, reduce), SRC/dgeev.f:430-437,
//          SRC/dgeev.f:517-533 (undo scaling), SRC/dhseqr.f:424-466 (DHSEQR path),
//          SRC/dgehrd.f:249-254 (TAU zeroing)
// Refs:    [LUG99]; [BBM02] DHSEQR crossover
//
// Differs from reference DGEEV in exactly the ways docs/porting-notes.md lists, so that
// the C++ port can be held to it bit for bit at every N:
//   * DLAHQR at every N (DHSEQR uses DLAQR0 for N > 75, and as a rescue when
//     DLAHQR fails for N <= 75); DGEHD2 at every N (DGEHRD blocks at NH >= 130);
//   * non-finite input stops after DGEBAL and reports info = -4. Reference
//     DGEEV ignores DGEBAL's info = -3 and continues with ILO and IHI unset,
//     which is undefined behavior (porting note 18).
// For N <= 75 on convergent input it equals dgeev_ bit for bit; the
// self-check proves that.
// ---------------------------------------------------------------------------
inline void pipeline_reference(int n, const double* a_in, int lda, Stages& s) {
  init_stages(s, n, lda, a_in);
  std::vector<double> a(a_in, a_in + static_cast<std::size_t>(lda) * (n > 0 ? n : 1));
  if (n == 0) return;                                        // dgeev.f:335-336 quick return

  // dgeev.f:340-346 machine constants; dgeev.f:348-361 scale A if its largest
  // entry is outside [SMLNUM, BIGNUM].
  const ScaleConsts sc = scale_consts(fref::dlamch('P'), fref::dlamch('S'));
  double dum = 0.0;
  s.anrm = fref::dlange('M', n, n, a.data(), lda, &dum);
  if (s.anrm > 0.0 && s.anrm < sc.smlnum) {
    s.scalea = true;
    s.cscale = sc.smlnum;
  } else if (s.anrm > sc.bignum) {
    s.scalea = true;
    s.cscale = sc.bignum;
  }
  int ierr = 0;
  if (s.scalea) fref::dlascl('G', 0, 0, s.anrm, s.cscale, n, n, a.data(), lda, ierr);
  s.a_scaled = a;

  // dgeev.f:364 balance. info = -3 (a NaN reached DGEBAL's norms) leaves
  // ILO/IHI unset, so non-finite input ends here with the documented -4.
  fref::reset_xerbla();
  fref::dgebal('B', n, a.data(), lda, s.ilo, s.ihi, s.scale.data(), s.info_bal);
  s.a_bal = a;
  if (s.nonfinite) {
    s.info = -4;
    return;
  }

  // dgeev.f:371 DGEHRD, unblocked path (NH <= 129): zero TAU(1:ILO-1) and
  // TAU(max(1,IHI):N-1) first (dgehrd.f:249-254), then DGEHD2 on ILO..IHI.
  for (int i = 1; i <= s.ilo - 1; ++i) s.tau[i - 1] = 0.0;
  for (int i = (s.ihi > 1 ? s.ihi : 1); i <= n - 1; ++i) s.tau[i - 1] = 0.0;
  std::vector<double> work(static_cast<std::size_t>(n));
  if (s.ihi - s.ilo + 1 > 1) fref::dgehd2(n, s.ilo, s.ihi, a.data(), lda, s.tau.data(), work.data(), s.info_hess);
  s.a_hess = a;

  // dhseqr.f:424-466: copy the eigenvalues DGEBAL isolated, finish a 1x1
  // active block directly, otherwise DLAHQR(wantt = wantz = false).
  auto h = [&](int i, int j) -> double& {
    return a[static_cast<std::size_t>(i - 1) + static_cast<std::size_t>(j - 1) * lda];
  };
  for (int i = 1; i <= s.ilo - 1; ++i) { s.wr_raw[i - 1] = h(i, i); s.wi_raw[i - 1] = 0.0; }
  for (int i = s.ihi + 1; i <= n; ++i) { s.wr_raw[i - 1] = h(i, i); s.wi_raw[i - 1] = 0.0; }
  if (s.ilo == s.ihi) {
    s.wr_raw[s.ilo - 1] = h(s.ilo, s.ilo);
    s.wi_raw[s.ilo - 1] = 0.0;
    s.info_qr = 0;
  } else {
    double zdummy = 0.0;
    fref::dlahqr(false, false, n, s.ilo, s.ihi, a.data(), lda, s.wr_raw.data(), s.wi_raw.data(), s.ilo,
                 s.ihi, &zdummy, 1, s.info_qr);
  }
  s.a_qr = a;

  // dgeev.f:517-533 undo scaling. Done on the raw eigenvalues; with INFO > 0
  // only entries INFO+1..N and 1..ILO-1 are meaningful (porting note 13).
  s.wr = s.wr_raw;
  s.wi = s.wi_raw;
  s.info = s.info_qr;
  if (s.scalea) {
    const int m = n - s.info;
    const int ldm = m > 1 ? m : 1;
    fref::dlascl('G', 0, 0, s.cscale, s.anrm, m, 1, s.wr.data() + s.info, ldm, ierr);
    fref::dlascl('G', 0, 0, s.cscale, s.anrm, m, 1, s.wi.data() + s.info, ldm, ierr);
    if (s.info > 0) {
      fref::dlascl('G', 0, 0, s.cscale, s.anrm, s.ilo - 1, 1, s.wr.data(), n, ierr);
      fref::dlascl('G', 0, 0, s.cscale, s.anrm, s.ilo - 1, 1, s.wi.data(), n, ierr);
    }
  }
}

// ---------------------------------------------------------------------------
// pipeline_cpp: the same path built from the individual lapack_cpp functions
//
// Fortran: SRC/dgeev.f:338-372, SRC/dgeev.f:517-533
// Refs:    [LUG99]
//
// Mirrors pipeline_reference line for line, so that a mismatch with it is
// attributed to one routine. It stops early when a stage reports an error
// (info != 0), which only a broken or stubbed routine does on finite input.
// ---------------------------------------------------------------------------
inline void pipeline_cpp(int n, const double* a_in, int lda, Stages& s) {
  namespace lc = lapack_cpp;
  init_stages(s, n, lda, a_in);
  std::vector<double> a(a_in, a_in + static_cast<std::size_t>(lda) * (n > 0 ? n : 1));
  if (n == 0) return;
  if (s.nonfinite) {                                         // deviation 4: rejected up front
    s.info = -4;
    return;
  }

  const ScaleConsts sc = scale_consts(lc::mach::prec, lc::mach::sfmin);
  s.anrm = lc::dlange_max(n, n, a.data(), lda);
  if (s.anrm > 0.0 && s.anrm < sc.smlnum) {
    s.scalea = true;
    s.cscale = sc.smlnum;
  } else if (s.anrm > sc.bignum) {
    s.scalea = true;
    s.cscale = sc.bignum;
  }
  if (s.scalea) lc::dlascl_g(s.anrm, s.cscale, n, n, a.data(), lda);
  s.a_scaled = a;

  lc::dgebal('B', n, a.data(), lda, s.ilo, s.ihi, s.scale.data(), s.info_bal);
  s.a_bal = a;
  if (s.info_bal != 0) return;

  for (int i = 1; i <= s.ilo - 1; ++i) s.tau[i - 1] = 0.0;   // porting note 11
  for (int i = (s.ihi > 1 ? s.ihi : 1); i <= n - 1; ++i) s.tau[i - 1] = 0.0;
  std::vector<double> work(static_cast<std::size_t>(n));
  if (s.ihi - s.ilo + 1 > 1) lc::dgehd2(n, s.ilo, s.ihi, a.data(), lda, s.tau.data(), work.data(), s.info_hess);
  s.a_hess = a;
  if (s.info_hess != 0) return;

  lc::dhseqr_eigvals(n, s.ilo, s.ihi, a.data(), lda, s.wr_raw.data(), s.wi_raw.data(), s.info_qr);
  s.a_qr = a;

  s.wr = s.wr_raw;
  s.wi = s.wi_raw;
  s.info = s.info_qr;
  if (s.scalea && s.info >= 0) {                             // porting note 13
    const int m = n - s.info;
    const int ldm = m > 1 ? m : 1;                           // dgeev.f:521-526: LDA = MAX(N-INFO, 1)
    lc::dlascl_g(s.cscale, s.anrm, m, 1, s.wr.data() + s.info, ldm);
    lc::dlascl_g(s.cscale, s.anrm, m, 1, s.wi.data() + s.info, ldm);
    if (s.info > 0) {
      lc::dlascl_g(s.cscale, s.anrm, s.ilo - 1, 1, s.wr.data(), n);
      lc::dlascl_g(s.cscale, s.anrm, s.ilo - 1, 1, s.wi.data(), n);
    }
  }
}

// ---------------------------------------------------------------------------
// first_divergence: the earliest stage at which two pipelines differ
//
// Refs:    [LAP12]
//
// Returns kNone when every stage is bit-identical. Otherwise returns the
// stage and fills `msg` with the first differing element. After a failed
// early stage the later stages are not looked at, because they inherit the
// error. The H array after DLAHQR is compared only when DLAHQR converged:
// after a failure reference DHSEQR clears the lower part (dhseqr.f:505-507)
// and a driver need not.
// ---------------------------------------------------------------------------
inline std::string describe_array_diff(const char* what, const std::vector<double>& c,
                                       const std::vector<double>& f, int lda, bool matrix) {
  char buf[256];
  if (c.size() != f.size()) {
    std::snprintf(buf, sizeof buf, "%s: size %zu vs %zu (stage did not run?)", what, c.size(), f.size());
    return buf;
  }
  const long k = tu::first_diff(c.data(), f.data(), c.size());
  if (matrix && lda > 0)
    std::snprintf(buf, sizeof buf, "%s(%ld,%ld): C++ %.17g [%016llx] vs Fortran %.17g [%016llx]", what,
                  k % lda + 1, k / lda + 1, c[k], (unsigned long long)tu::bits_of(c[k]), f[k],
                  (unsigned long long)tu::bits_of(f[k]));
  else
    std::snprintf(buf, sizeof buf, "%s[%ld]: C++ %.17g [%016llx] vs Fortran %.17g [%016llx]", what, k + 1,
                  c[k], (unsigned long long)tu::bits_of(c[k]), f[k], (unsigned long long)tu::bits_of(f[k]));
  return buf;
}

inline bool vec_bits_equal(const std::vector<double>& a, const std::vector<double>& b, std::size_t count) {
  if (a.size() < count || b.size() < count) return false;
  return tu::bits_equal(a.data(), b.data(), count);
}

inline int first_divergence(const Stages& cpp, const Stages& ref, std::string& msg) {
  const int n = ref.n;
  const std::size_t nn = static_cast<std::size_t>(ref.lda) * (n > 0 ? n : 1);
  char buf[160];
  msg.clear();
  if (n == 0) return kNone;
  if (ref.nonfinite) {                                       // only the contract's info is defined
    if (cpp.info != ref.info) {
      std::snprintf(buf, sizeof buf, "info: C++ %d vs reference %d", cpp.info, ref.info);
      msg = buf;
      return kNonFinite;
    }
    return kNone;
  }
  // Stage 1: scaling.
  if (!tu::bits_equal(cpp.anrm, ref.anrm) || cpp.scalea != ref.scalea ||
      (ref.scalea && !tu::bits_equal(cpp.cscale, ref.cscale))) {
    std::snprintf(buf, sizeof buf, "anrm: C++ %.17g vs Fortran %.17g; scalea %d vs %d", cpp.anrm, ref.anrm,
                  (int)cpp.scalea, (int)ref.scalea);
    msg = buf;
    return kScaling;
  }
  if (!vec_bits_equal(cpp.a_scaled, ref.a_scaled, nn)) {
    msg = describe_array_diff("A after scaling", cpp.a_scaled, ref.a_scaled, ref.lda, true);
    return kScaling;
  }
  // Stage 2: DGEBAL.
  if (cpp.info_bal != ref.info_bal || cpp.ilo != ref.ilo || cpp.ihi != ref.ihi) {
    std::snprintf(buf, sizeof buf, "dgebal info/ilo/ihi: C++ %d/%d/%d vs Fortran %d/%d/%d", cpp.info_bal,
                  cpp.ilo, cpp.ihi, ref.info_bal, ref.ilo, ref.ihi);
    msg = buf;
    return kBalance;
  }
  if (!vec_bits_equal(cpp.scale, ref.scale, static_cast<std::size_t>(n))) {
    msg = describe_array_diff("scale", cpp.scale, ref.scale, 0, false);
    return kBalance;
  }
  if (!vec_bits_equal(cpp.a_bal, ref.a_bal, nn)) {
    msg = describe_array_diff("A after dgebal", cpp.a_bal, ref.a_bal, ref.lda, true);
    return kBalance;
  }
  // Stage 3: DGEHD2.
  if (cpp.info_hess != ref.info_hess) {
    std::snprintf(buf, sizeof buf, "dgehd2 info: C++ %d vs Fortran %d", cpp.info_hess, ref.info_hess);
    msg = buf;
    return kHessenberg;
  }
  if (!vec_bits_equal(cpp.tau, ref.tau, static_cast<std::size_t>(n > 1 ? n - 1 : 0))) {
    msg = describe_array_diff("tau", cpp.tau, ref.tau, 0, false);
    return kHessenberg;
  }
  if (!vec_bits_equal(cpp.a_hess, ref.a_hess, nn)) {
    msg = describe_array_diff("A after dgehd2", cpp.a_hess, ref.a_hess, ref.lda, true);
    return kHessenberg;
  }
  // Stage 4: the DHSEQR eigenvalue path.
  if (cpp.info_qr != ref.info_qr) {
    std::snprintf(buf, sizeof buf, "dlahqr info: C++ %d vs Fortran %d", cpp.info_qr, ref.info_qr);
    msg = buf;
    return kQr;
  }
  if (!vec_bits_equal(cpp.wr_raw, ref.wr_raw, static_cast<std::size_t>(n))) {
    msg = describe_array_diff("wr after dlahqr", cpp.wr_raw, ref.wr_raw, 0, false);
    return kQr;
  }
  if (!vec_bits_equal(cpp.wi_raw, ref.wi_raw, static_cast<std::size_t>(n))) {
    msg = describe_array_diff("wi after dlahqr", cpp.wi_raw, ref.wi_raw, 0, false);
    return kQr;
  }
  if (ref.info_qr == 0 && !vec_bits_equal(cpp.a_qr, ref.a_qr, nn)) {
    msg = describe_array_diff("H after dlahqr", cpp.a_qr, ref.a_qr, ref.lda, true);
    return kQr;
  }
  // Stage 5: undo scaling.
  if (cpp.info != ref.info) {
    std::snprintf(buf, sizeof buf, "info: C++ %d vs Fortran %d", cpp.info, ref.info);
    msg = buf;
    return kFinal;
  }
  if (!vec_bits_equal(cpp.wr, ref.wr, static_cast<std::size_t>(n))) {
    msg = describe_array_diff("wr", cpp.wr, ref.wr, 0, false);
    return kFinal;
  }
  if (!vec_bits_equal(cpp.wi, ref.wi, static_cast<std::size_t>(n))) {
    msg = describe_array_diff("wi", cpp.wi, ref.wi, 0, false);
    return kFinal;
  }
  return kNone;
}

// ---------------------------------------------------------------------------
// dgeev_reference: reference DGEEV('N','N') with the optimal workspace
//
// Fortran: SRC/dgeev.f:338-533
// Refs:    [LUG99]
//
// For non-finite input the reference is undefined (ILO/IHI unset after
// DGEBAL's info = -3, and with SCALEA set the undo-scaling DLASCL may write
// below WR(1)), so wr/wi get head and tail padding that absorbs it. The
// results for such input are meaningless; only that the call returns and
// reaches XERBLA matters.
// ---------------------------------------------------------------------------
inline int dgeev_reference(int n, const double* a_in, int lda, std::vector<double>& wr,
                           std::vector<double>& wi) {
  constexpr int kPad = 64;
  std::vector<double> a(a_in, a_in + static_cast<std::size_t>(lda) * (n > 0 ? n : 1));
  std::vector<double> wrp(static_cast<std::size_t>(n) + 2 * kPad, kSentinel),
      wip(static_cast<std::size_t>(n) + 2 * kPad, kSentinel);
  double dummy = 0.0, q = 0.0;
  int info = 0;
  fref::dgeev('N', 'N', n, a.data(), lda, wrp.data() + kPad, wip.data() + kPad, &dummy, 1, &dummy, 1, &q, -1,
              info);
  const int lwork = q > 1.0 ? static_cast<int>(q) : 1;
  std::vector<double> work(static_cast<std::size_t>(lwork));
  info = 0;
  fref::dgeev('N', 'N', n, a.data(), lda, wrp.data() + kPad, wip.data() + kPad, &dummy, 1, &dummy, 1,
              work.data(), lwork, info);
  wr.assign(wrp.begin() + kPad, wrp.begin() + kPad + (n > 0 ? n : 1));
  wi.assign(wip.begin() + kPad, wip.begin() + kPad + (n > 0 ? n : 1));
  if (n == 0) { wr.clear(); wi.clear(); }
  return info;
}

// ---------------------------------------------------------------------------
// info_entries_error: what a driver leaves in WR/WI when DLAHQR fails (INFO > 0)
//
// Fortran: SRC/dgeev.f:517-533, SRC/dhseqr.f:424-466, SRC/dlahqr.f:563-568 (LAPACK 3.12)
// Refs:    [LUG99] the DGEEV driver and its INFO codes
//
// An oracle for the INFO > 0 contract that does not share code with either
// undo-scaling implementation (pipeline_reference and pipeline_cpp both
// follow dgeev.f:517-533, and so does the driver). From the pipeline's raw
// DHSEQR output `s` it derives what a correct driver returns: entries
// 1..ilo-1 (isolated by DGEBAL) and info+1..n (converged before the failure)
// are the raw eigenvalues, multiplied back by anrm/cscale if DGEEV scaled A;
// entries ilo..info were never written, so they must still hold the sentinel
// the caller put there, bit for bit. The unscaling is done as
// (x / cscale) * anrm, so the comparison allows 1e-14 relative error where
// DLASCL's order of operations differs. Returns "" when `wr` and `wi` (the
// driver's output) satisfy this, otherwise a message naming the first entry.
// ---------------------------------------------------------------------------
inline std::string info_entries_error(const Stages& s, const std::vector<double>& wr,
                                      const std::vector<double>& wi, int info) {
  const int n = s.n;
  if (info <= 0 || n < 1 || static_cast<int>(wr.size()) < n || static_cast<int>(wi.size()) < n) return "";
  for (int i = 1; i <= n; ++i) {
    const bool valid = i < s.ilo || i > info;
    for (int part = 0; part < 2; ++part) {
      const double raw = (part == 0 ? s.wr_raw : s.wi_raw)[static_cast<std::size_t>(i - 1)];
      const double got = (part == 0 ? wr : wi)[static_cast<std::size_t>(i - 1)];
      const double want = !valid ? kSentinel : (s.scalea ? (raw / s.cscale) * s.anrm : raw);
      const bool ok = valid ? (want == 0.0 ? got == 0.0 : std::fabs(got - want) <= 1e-14 * std::fabs(want))
                            : tu::bits_equal(got, want);
      if (!ok) {
        char buf[200];
        std::snprintf(buf, sizeof buf, "%s[%d] = %.17g, expected %.17g (%s; ilo=%d info=%d n=%d)",
                      part == 0 ? "wr" : "wi", i, got, want,
                      valid ? "converged, unscaled" : "never written: still the sentinel", s.ilo, info, n);
        return buf;
      }
    }
  }
  return "";
}

// ---------------------------------------------------------------------------
// match_eigenvalues: greedy nearest-neighbour matching of two spectra
//
// Refs:    [GVL13] §7.2
//
// LAPACK returns a conjugate pair as consecutive entries (wi > 0 first). The
// matching keeps pairs together: real eigenvalues are matched with real ones
// and pairs with pairs, always the globally closest remaining candidates
// first. Whatever cannot be matched that way (a real pair against a complex
// pair, a lone complex value after a failure) is matched one eigenvalue at
// a time. The result is always a complete matching.
//
// perm[i] is the index in B matched to A's i; dist[i] = |A_i - B_perm[i]|.
// ---------------------------------------------------------------------------
inline void match_eigenvalues(int n, const double* war, const double* wai, const double* wbr,
                              const double* wbi, std::vector<int>& perm, std::vector<double>& dist) {
  struct Unit { int start; int kind; };                      // kind 0: real, 1: conjugate pair, 2: lone complex
  auto units_of = [n](const double* wi) {
    std::vector<Unit> u;
    for (int i = 0; i < n;) {
      if (wi[i] == 0.0) { u.push_back({i, 0}); i += 1; }
      else if (wi[i] > 0.0 && i + 1 < n && wi[i + 1] == -wi[i]) { u.push_back({i, 1}); i += 2; }
      else { u.push_back({i, 2}); i += 1; }
    }
    return u;
  };
  const std::vector<Unit> ua = units_of(wai), ub = units_of(wbi);
  perm.assign(static_cast<std::size_t>(n), -1);
  dist.assign(static_cast<std::size_t>(n), 0.0);
  auto d_between = [&](int i, int j) { return std::hypot(war[i] - wbr[j], wai[i] - wbi[j]); };

  // Phase 1: same-kind units (real-real, pair-pair), closest first.
  struct Cand { double d; int a, b; };
  std::vector<Cand> cands;
  for (int x = 0; x < static_cast<int>(ua.size()); ++x)
    for (int y = 0; y < static_cast<int>(ub.size()); ++y)
      if (ua[x].kind == ub[y].kind && ua[x].kind != 2) cands.push_back({d_between(ua[x].start, ub[y].start), x, y});
  std::sort(cands.begin(), cands.end(), [](const Cand& p, const Cand& q) {
    return p.d != q.d ? p.d < q.d : (p.a != q.a ? p.a < q.a : p.b < q.b);
  });
  std::vector<char> used_a(ua.size(), 0), used_b(ub.size(), 0);
  for (const Cand& c : cands) {
    if (used_a[c.a] || used_b[c.b]) continue;
    used_a[c.a] = used_b[c.b] = 1;
    const int len = ua[c.a].kind == 1 ? 2 : 1;
    for (int k = 0; k < len; ++k) {
      perm[ua[c.a].start + k] = ub[c.b].start + k;
      dist[ua[c.a].start + k] = d_between(ua[c.a].start + k, ub[c.b].start + k);
    }
  }
  // Phase 2: everything left, one eigenvalue at a time.
  std::vector<int> ra, rb;
  for (int x = 0; x < static_cast<int>(ua.size()); ++x)
    if (!used_a[x]) for (int k = 0; k < (ua[x].kind == 1 ? 2 : 1); ++k) ra.push_back(ua[x].start + k);
  for (int y = 0; y < static_cast<int>(ub.size()); ++y)
    if (!used_b[y]) for (int k = 0; k < (ub[y].kind == 1 ? 2 : 1); ++k) rb.push_back(ub[y].start + k);
  cands.clear();
  for (int x : ra) for (int y : rb) cands.push_back({d_between(x, y), x, y});
  std::sort(cands.begin(), cands.end(), [](const Cand& p, const Cand& q) {
    return p.d != q.d ? p.d < q.d : (p.a != q.a ? p.a < q.a : p.b < q.b);
  });
  std::vector<char> done_a(static_cast<std::size_t>(n), 0), done_b(static_cast<std::size_t>(n), 0);
  for (const Cand& c : cands) {
    if (done_a[c.a] || done_b[c.b]) continue;
    done_a[c.a] = done_b[c.b] = 1;
    perm[c.a] = c.b;
    dist[c.a] = c.d;
  }
}

// ---------------------------------------------------------------------------
// cond_scaled_error: eigenvalue error in units of its own error bound
//
// Fortran: SRC/dgeevx.f:506-514 (ABNRM), SRC/dgeevx.f:616-620 (DTRSNA call)
// Refs:    [LUG99] EERRBD = EPSMCH*ABNRM/RCONDE; [GVL13] §7.2
//
// err_i = |lambda_test(i) - lambda_ref(i)| / (u * ABNRM / RCONDE_i), u =
// DLAMCH('P'), with ABNRM and RCONDE from dgeevx_('B','V','V','E') on the
// original matrix. RCONDE belongs to dgeevx's own eigenvalue list, so each
// reference eigenvalue is matched to it first. An RCONDE of 0 means the bound
// is infinite: that eigenvalue is counted in n_unbounded and left out of the
// maximum. The bound is floored at 2^-1074 (the subnormal grid). ok is false
// when dgeevx itself failed.
// ---------------------------------------------------------------------------
struct CondError {
  bool ok = false;
  int dgeevx_info = 0;
  double max_err = 0.0;       // max_i err_i over eigenvalues with a finite bound
  int worst = -1;             // index (in the test list) of the maximum
  double abnrm = 0.0;
  int n_unbounded = 0;        // eigenvalues with RCONDE == 0
};

inline CondError cond_scaled_error(int n, const double* a_in, int lda, const double* wr_test,
                                   const double* wi_test, const double* wr_ref, const double* wi_ref) {
  CondError out;
  if (n == 0) { out.ok = true; return out; }
  std::vector<double> a(a_in, a_in + static_cast<std::size_t>(lda) * n);
  std::vector<double> wrx(static_cast<std::size_t>(n)), wix(static_cast<std::size_t>(n)),
      vl(static_cast<std::size_t>(n) * n), vr(static_cast<std::size_t>(n) * n),
      scale(static_cast<std::size_t>(n)), rconde(static_cast<std::size_t>(n)),
      rcondv(static_cast<std::size_t>(n));
  std::vector<int> iwork(static_cast<std::size_t>(2 * n));
  int ilo = 0, ihi = 0, info = 0;
  double abnrm = 0.0, q = 0.0;
  fref::dgeevx('B', 'V', 'V', 'E', n, a.data(), lda, wrx.data(), wix.data(), vl.data(), n, vr.data(), n, ilo,
               ihi, scale.data(), abnrm, rconde.data(), rcondv.data(), &q, -1, iwork.data(), info);
  std::vector<double> work(static_cast<std::size_t>(q > 3.0 * n ? q : 3.0 * n) + 1);
  fref::dgeevx('B', 'V', 'V', 'E', n, a.data(), lda, wrx.data(), wix.data(), vl.data(), n, vr.data(), n, ilo,
               ihi, scale.data(), abnrm, rconde.data(), rcondv.data(), work.data(),
               static_cast<int>(work.size()), iwork.data(), info);
  out.dgeevx_info = info;
  out.abnrm = abnrm;
  if (info != 0) return out;

  std::vector<int> t2r, r2x;                                 // test -> ref, ref -> dgeevx
  std::vector<double> d_tr, d_rx;
  match_eigenvalues(n, wr_test, wi_test, wr_ref, wi_ref, t2r, d_tr);
  match_eigenvalues(n, wr_ref, wi_ref, wrx.data(), wix.data(), r2x, d_rx);
  const double u = fref::dlamch('P');
  out.ok = true;
  for (int i = 0; i < n; ++i) {
    const double rc = rconde[r2x[t2r[i]]];
    if (!(rc > 0.0)) { ++out.n_unbounded; continue; }
    // The bound is floored at one unit of the subnormal grid, 2^-1074: results
    // that small are stored with that absolute spacing, so no tighter statement
    // can hold (and for ABNRM = 0 the bound itself would be 0).
    double den = u * abnrm / rc;
    if (den < kSubnormalGrid) den = kSubnormalGrid;
    const double err = d_tr[i] / den;
    if (err > out.max_err || out.worst < 0) { out.max_err = err; out.worst = i; }
  }
  return out;
}

// ---------------------------------------------------------------------------
// trace_check: sum of the eigenvalues against trace(A)
//
// Refs:    [GVL13] §7.4
//
// |sum wr - trace(A)| <= 10 * N * u * ||A||_F, u = DLAMCH('P'). Both sums use
// Neumaier compensation so the check measures the algorithm, not the order of
// summation; ||A||_F is scaled so a 1e300 matrix does not overflow.
// ---------------------------------------------------------------------------
struct TraceCheck {
  bool ok = true;
  double diff = 0.0, bound = 0.0, ratio = 0.0;  // ratio = diff / bound
};

inline TraceCheck trace_check(int n, const double* a, int lda, const double* wr) {
  struct Sum {
    double s = 0.0, c = 0.0;
    void add(double x) {
      const double t = s + x;
      c += (std::fabs(s) >= std::fabs(x)) ? (s - t) + x : (x - t) + s;
      s = t;
    }
    double value() const { return s + c; }
  };
  Sum tr, ev;
  double amax = 0.0;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) amax = std::max(amax, std::fabs(a[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * lda]));
  double ssq = 0.0;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      const double x = a[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * lda];
      if (amax > 0.0) ssq += (x / amax) * (x / amax);
    }
  for (int i = 0; i < n; ++i) {
    tr.add(a[static_cast<std::size_t>(i) + static_cast<std::size_t>(i) * lda]);
    ev.add(wr[i]);
  }
  TraceCheck t;
  t.diff = std::fabs(ev.value() - tr.value());
  t.bound = 10.0 * n * fref::dlamch('P') * (amax * std::sqrt(ssq));
  // Eigenvalues below DBL_MIN are stored on the subnormal grid (spacing 2^-1074), so
  // n of them can differ from the exact sum by n grid units however accurate the
  // algorithm was: floor the bound there (only matters for ~1e-310 matrices).
  if (t.bound < n * kSubnormalGrid) t.bound = n * kSubnormalGrid;
  t.ratio = t.bound > 0.0 ? t.diff / t.bound : (t.diff == 0.0 ? 0.0 : INFINITY);
  t.ok = t.diff <= t.bound;
  return t;
}

// ---------------------------------------------------------------------------
// known_eigenvalue_error: computed spectrum against an exactly known one
//
// Refs:    [GVL13] §7.2
//
// Largest |lambda - known| / max(1, |known|) over a greedy matching (the
// generators' `known` list is not in LAPACK's pair order, so it matches one
// eigenvalue at a time). Returns 0 when the generator knows no spectrum.
// ---------------------------------------------------------------------------
inline double known_eigenvalue_error(int n, const double* wr, const double* wi,
                                     const std::vector<std::complex<double>>& known) {
  if (static_cast<int>(known.size()) != n || n == 0) return 0.0;
  std::vector<double> kr(static_cast<std::size_t>(n)), ki(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) { kr[i] = known[i].real(); ki[i] = known[i].imag(); }
  // The known list is not in LAPACK pair order, so match eigenvalue by eigenvalue.
  std::vector<char> used(static_cast<std::size_t>(n), 0);
  std::vector<std::pair<double, std::pair<int, int>>> c;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) c.push_back({std::hypot(wr[i] - kr[j], wi[i] - ki[j]), {i, j}});
  std::sort(c.begin(), c.end());
  std::vector<char> ua(static_cast<std::size_t>(n), 0);
  double worst = 0.0;
  for (const auto& e : c) {
    const int i = e.second.first, j = e.second.second;
    if (ua[i] || used[j]) continue;
    ua[i] = used[j] = 1;
    worst = std::max(worst, e.first / std::max(1.0, std::hypot(kr[j], ki[j])));
  }
  return worst;
}

}  // namespace cmp
