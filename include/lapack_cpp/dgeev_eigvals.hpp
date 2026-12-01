#pragma once
// The DGEEV eigenvalue driver (JOBVL = JOBVR = 'N') and the helpers it needs
// that no other header owns: DLANGE('M'), DLASCL type 'G' and the eigenvalues-
// only DHSEQR. All ported line by line from the Fortran of Reference LAPACK
// (LAPACK 3.12), so results match it bit for bit (docs/porting-notes.md).
//
// Conventions shared by every routine here:
//  - column-major, raw pointers, 1-based loop indices as in the Fortran;
//  - Fortran argument checks that end in XERBLA become early returns (device
//    code cannot print or stop); where a result is observable the function
//    says so;
//  - the four intentional deviations from reference DGEEV (docs/porting-notes.md) are
//    marked "deviation N" at the place they happen.
//
// Algorithm selector (HqrAlgorithm). The default, kDlahqr, uses DGEHD2 and
// DLAHQR at every order (deviations 1 and 2). kDlaqr0 follows reference DGEEV:
// DGEHRD, and in DHSEQR the multishift DLAQR0 for n > 75, with DGEEV's own
// LWORK. It is verified against DGEEV up to order kMaxMultishiftN; above that
// it returns kUnsupportedOrder (unported.hpp), computes nothing and leaves A,
// WR and WI untouched.
//
// Compile with -ffp-contract=off (porting note 1).
#include "blas.hpp"
#include "config.hpp"
#include "dgebal.hpp"
#include "dlange.hpp"
#include "dlahqr.hpp"
#include "dlarfg.hpp"
#include "dgehrd.hpp"
#include "dlaqr0.hpp"
#include "householder.hpp"
#include "unported.hpp"

namespace lapack_cpp {

enum class HqrAlgorithm {
  kDlahqr,  // double-shift QR at every order (default)
  kDlaqr0   // reference DHSEQR: DLAQR0 above order 75
};

// ---------------------------------------------------------------------------
// dlascl_g: A := (cto/cfrom) * A without over- or underflow (DLASCL, 'G')
//
// Fortran: SRC/dlascl.f:240-288 (LAPACK 3.12)
// Refs:    [LAP12] reference LAPACK 3.12
//
// Never forms cto/cfrom directly: it multiplies by a sequence of safe
// factors (smlnum, bignum, or the exact ratio), as DLASCL does, so the
// rounding of every step matches the reference. Only type 'G' (full matrix)
// is ported: DGEEV uses no other.
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dlascl_g(double cfrom, double cto, int m, int n, double* a, int lda) {
  // dlascl.f:205-228,230-233  Argument checks. The reference calls XERBLA and
  // returns with A untouched; device code cannot call XERBLA, but returning
  // untouched keeps the two bit-identical (cfrom = 0 and NaN are tested).
  if (cfrom == 0.0 || cfrom != cfrom) return;   // INFO = -4
  if (cto != cto) return;                       // INFO = -5
  if (m < 0 || n < 0) return;                   // INFO = -6, -7
  if (lda < imax(1, m)) return;                 // INFO = -9 (ITYPE <= 3)

  if (n == 0 || m == 0) return;                 // dlascl.f:237-238

  // porting note 2: DLASCL's SMLNUM is plain DLAMCH('S'), not DGEEV's SMLNUM.
  const double smlnum = mach::sfmin;            // dlascl.f:242
  const double bignum = 1.0 / smlnum;           // dlascl.f:243

  double cfromc = cfrom;                        // dlascl.f:245
  double ctoc = cto;                            // dlascl.f:246

  bool done;
  do {                                          // dlascl.f:248  label 10
    const double cfrom1 = cfromc * smlnum;      // dlascl.f:249
    double mul;
    if (cfrom1 == cfromc) {                     // dlascl.f:250
      // cfromc is Inf (or 0, excluded above). Multiply by a correctly
      // signed zero for finite ctoc, or by NaN if ctoc is also infinite.
      mul = ctoc / cfromc;                      // dlascl.f:253
      done = true;
      // dlascl.f:255  CTO1 = CTOC is a dead store in the Fortran: CTO1 is
      // recomputed on the next pass and read only in the else-branch below.
    } else {
      const double cto1 = ctoc / bignum;        // dlascl.f:257
      if (cto1 == ctoc) {                       // dlascl.f:258
        // ctoc is 0 or Inf. It is then its own correct multiplier.
        mul = ctoc;                             // dlascl.f:261
        done = true;
        cfromc = 1.0;                           // dlascl.f:263
      } else if (::fabs(cfrom1) > ::fabs(ctoc) && ctoc != 0.0) {  // dlascl.f:264
        // cto/cfrom would underflow: shrink cfrom by smlnum and go around.
        mul = smlnum;                           // dlascl.f:265
        done = false;
        cfromc = cfrom1;                        // dlascl.f:267
      } else if (::fabs(cto1) > ::fabs(cfromc)) {                 // dlascl.f:268
        // cto/cfrom would overflow: shrink cto by bignum and go around.
        mul = bignum;                           // dlascl.f:269
        done = false;
        ctoc = cto1;                            // dlascl.f:271
      } else {
        mul = ctoc / cfromc;                    // dlascl.f:273 the final factor
        done = true;
        // porting note 14: a final factor of exactly 1 returns from the whole
        // routine (dlascl.f:275-276), also on a later pass. Multiplying by 1
        // is exact, so this only skips a pass over A; it is kept so that the
        // control flow, and the cost of the common no-op, match the Fortran.
        if (mul == 1.0) return;
      }
    }

    // dlascl.f:284-288  ITYPE = 0, full matrix. The product is A*MUL, in
    // that order, for every entry of the m x n block (the padding rows
    // m+1..lda are not touched).
    for (int j = 1; j <= n; ++j) {
      for (int i = 1; i <= m; ++i) {
        a[(i - 1) + static_cast<std::ptrdiff_t>(j - 1) * lda] =
            a[(i - 1) + static_cast<std::ptrdiff_t>(j - 1) * lda] * mul;
      }
    }
  } while (!done);                              // dlascl.f:360-361 GO TO 10
}

// ---------------------------------------------------------------------------
// dhseqr_eigvals: eigenvalues of an upper Hessenberg matrix, DHSEQR('E','N')
//
// Fortran: SRC/dhseqr.f:424-466 (LAPACK 3.12)
// Refs:    [BBM02] multishift QR; [Bye07] the DLAHQR/DLAQR0 crossover
//
// Always takes the DLAHQR branch (deviation 1) and never rescues a failure
// with DLAQR0 (deviation 3): info > 0 comes straight from DLAHQR with
// DGEEV's meaning, eigenvalues info+1..n converged. The ported-away tail
// (dhseqr.f:468-513) only rescues and clears the "trash" below the
// subdiagonal of H, which the eigenvalue-only driver never reads again.
// ---------------------------------------------------------------------------
// Template parameter Alg = kDlaqr0 takes DLAQR0 above n = 75 with WORK(LWORK),
// as the reference does; the DLAHQR instantiation contains no multishift code.
template <HqrAlgorithm Alg>
LAPACK_CPP_FN void dhseqr_eigvals_alg(int n, int ilo, int ihi, double* h, int ldh, double* wr,
                                      double* wi, double* work, int lwork, int& info) {
  // dhseqr.f:379-396,398-403  Argument checks that can fail for JOB = 'E',
  // COMPZ = 'N' (the others, -1, -2, -11, -13, concern arguments this port
  // does not have). The reference calls XERBLA; here the code is returned.
  info = 0;
  if (n < 0) {
    info = -3;
  } else if (ilo < 1 || ilo > imax(1, n)) {
    info = -4;
  } else if (ihi < imin(ilo, n) || ihi > n) {
    info = -5;
  } else if (ldh < imax(1, n)) {
    info = -7;
  }
  if (info != 0) return;
  if (n == 0) return;                           // dhseqr.f:405-409

  const Mat H{h, ldh};

  // dhseqr.f:426-433  Copy the eigenvalues that DGEBAL isolated: rows and
  // columns outside ilo..ihi are already triangular, so each eigenvalue is
  // its diagonal entry and is real.
  for (int i = 1; i <= ilo - 1; ++i) {          // dhseqr.f:426-429
    wr[i - 1] = H(i, i);
    wi[i - 1] = 0.0;
  }
  for (int i = ihi + 1; i <= n; ++i) {          // dhseqr.f:430-433
    wr[i - 1] = H(i, i);
    wi[i - 1] = 0.0;
  }

  // dhseqr.f:442-446  A 1 x 1 active block is its own eigenvalue.
  if (ilo == ihi) {
    wr[ilo - 1] = H(ilo, ilo);
    wi[ilo - 1] = 0.0;
    return;
  }

  // dhseqr.f:450-466  The reference picks DLAQR0 when n > NMIN = 75.
  // WANTT = WANTZ = .FALSE. (JOB = 'E', COMPZ = 'N'), so Z is never referenced
  // and may be null. ILOZ/IHIZ are ILO/IHI as in the Fortran calls.
  if constexpr (Alg == HqrAlgorithm::kDlaqr0) {
    if (n > kHqrNmin) {
      dlaqr0(false, false, n, ilo, ihi, h, ldh, wr, wi, ilo, ihi, nullptr, 1, work, lwork,
             info);
      return;
    }
  } else {
    (void)work;
    (void)lwork;
  }
  // Port deviation 1 (kDlahqr): DLAHQR at every order. For n <= 75 this is
  // also the reference's branch; its DLAQR0 rescue of a failed DLAHQR is not
  // ported (deviation 3).
  dlahqr(false, false, n, ilo, ihi, h, ldh, wr, wi, ilo, ihi, nullptr, 1, info);
}

LAPACK_CPP_FN void dhseqr_eigvals(int n, int ilo, int ihi, double* h, int ldh, double* wr,
                                  double* wi, int& info) {
  dhseqr_eigvals_alg<HqrAlgorithm::kDlahqr>(n, ilo, ihi, h, ldh, wr, wi, nullptr, 0, info);
}

// ---------------------------------------------------------------------------
// dgeev_eigvals_workspace: doubles of workspace dgeev_eigvals needs
//
// Fortran: SRC/dgeev.f:310 (MINWRK = 3*N for eigenvalues only)
// Refs:    [LUG99] LAPACK Users' Guide
//
// Layout: scale[n] | tau[n] | work[n]. DLAHQR needs none (its V(3) is a
// local), so this equals DGEEV's own minimum for JOBVL = JOBVR = 'N'.
// ---------------------------------------------------------------------------
LAPACK_CPP_HD constexpr int dgeev_eigvals_workspace(int n) {
  return 3 * (n > 1 ? n : 1);
}

// dgeev_lwork: the LWORK that reference DGEEV('N','N') returns to a workspace
// query (dgeev.f MAXWRK), which is what the multishift path runs with. LWORK
// limits DLAQR0's window and shift counts and the block sizes below it, so the
// value is part of the result.
LAPACK_CPP_FN int dgeev_lwork(int n) {
  if (n <= 0) return 1;
  int maxwrk = 2 * n + n * 32;                  // ILAENV(1, 'DGEHRD') = 32
  const int hswork = imax(imax(1, n), dlaqr0_lwork(n, 1, n));  // DHSEQR query
  maxwrk = imax(imax(maxwrk, n + 1), n + hswork);
  return imax(maxwrk, 3 * n);                   // MINWRK = 3*N
}

// Workspace for a given algorithm: the DLAHQR path needs 3n, the multishift
// path DGEEV's LWORK (never less than 3n).
LAPACK_CPP_FN int dgeev_eigvals_workspace(int n, HqrAlgorithm alg) {
  return alg == HqrAlgorithm::kDlaqr0 ? imax(dgeev_eigvals_workspace(n), dgeev_lwork(n))
                                      : dgeev_eigvals_workspace(n);
}

// ---------------------------------------------------------------------------
// dgeev_eigvals: eigenvalues of a general real matrix, DGEEV('N','N')
//
// Fortran: SRC/dgeev.f:338-372, 430-437, 517-533; TAU zeroing SRC/dgehrd.f:249-254
// Refs:    [LUG99] the DGEEV driver and its INFO codes
//
// A is destroyed. Returns info: 0; > 0 DLAHQR failed and only eigenvalues
// info+1..n and 1..ilo-1 are valid (deviation 3); -3 n < 0; -4 A contains
// NaN or Inf (deviation 4); -5 lda < max(1, n). `work` holds
// dgeev_eigvals_workspace(n) doubles: scale[n] | tau[n] | work[n].
// ---------------------------------------------------------------------------
template <HqrAlgorithm Alg>
LAPACK_CPP_FN int dgeev_eigvals_alg(int n, double* a, int lda, double* wr, double* wi,
                                    double* work) {
  // dgeev.f:253-256  The checks that exist with JOBVL = JOBVR = 'N'. INFO
  // keeps DGEEV's argument numbering (N is 3, LDA is 5) for the same reason.
  if (n < 0) return -3;
  if (lda < imax(1, n)) return -5;

  if (n == 0) return 0;                         // dgeev.f:335-336

  if constexpr (Alg == HqrAlgorithm::kDlaqr0) {
    if (n > kMaxMultishiftN) return kUnsupportedOrder;
  }

  // dgeev.f:340-344  Machine constants (porting note 2). Lines 341-342 first set
  // SMLNUM = DLAMCH('S') and BIGNUM = 1/SMLNUM, then 343-344 overwrite both,
  // so only the final values matter:
  //   SMLNUM = SQRT(DLAMCH('S')) / DLAMCH('P') = sqrt(2^-1022) / 2^-52
  //          = 2^-511 / 2^-52 = 2^-459,        BIGNUM = 1 / SMLNUM = 2^459.
  // Every step is exact (the square root of an even power of two is exact in
  // every rounding mode, and so are the division and the reciprocal), so the
  // two powers of two are written as constants. That keeps the driver
  // independent of the device's sqrt rounding mode and of whether a compiler
  // folds the sqrt. tests/unit/test_scaling.cpp checks both against the
  // Fortran expression.
  constexpr double smlnum = 0x1p-459;
  constexpr double bignum = 0x1p459;

  // dgeev.f:348  Largest entry of A.
  const double anrm = dlange_max(n, n, a, lda);

  // Deviation 4: reject NaN and +-Inf up front. NaN sticks in dlange_max and
  // any Inf makes it Inf, so one comparison catches both. It is written as
  // !(x <= max) because every comparison with NaN is false.
  if (!(anrm <= mach::ovfl)) return -4;

  // dgeev.f:349-358  Scale A into [smlnum, bignum] if its largest entry is
  // outside. A zero matrix (anrm == 0) is left alone.
  bool scalea = false;
  double cscale = 0.0;
  if (anrm > 0.0 && anrm < smlnum) {            // dgeev.f:350
    scalea = true;
    cscale = smlnum;
  } else if (anrm > bignum) {                   // dgeev.f:353
    scalea = true;
    cscale = bignum;
  }
  if (scalea) dlascl_g(anrm, cscale, n, n, a, lda);

  // Workspace slices: IBAL = 1, ITAU = IBAL+N, IWRK = ITAU+N (dgeev.f:363-370).
  double* scale = work;
  double* tau = work + n;
  double* wrk = work + 2 * static_cast<std::ptrdiff_t>(n);

  // dgeev.f:364  Permute and scale. The reference ignores IERR; only -3 (NaN)
  // can occur and non-finite input is already rejected, so a nonzero IERR is
  // unreachable. It maps to -4 to stay consistent with deviation 4.
  int ilo = 1, ihi = n, ierr = 0;
  dgebal('B', n, a, lda, ilo, ihi, scale, ierr);
  if (ierr != 0) return ierr == -3 ? -4 : ierr;

  // dgeev.f:371  DGEHRD, whose first act is to zero TAU outside the reduced
  // range (porting note 11, dgehrd.f:249-254), so that no later code reads an
  // uninitialized TAU(i) for the rows DGEBAL isolated. Then it calls DGEHD2
  // (deviation 2: DGEHRD's blocked code only starts at NH >= 130; with DGEEV's
  // LWORK it is first taken at n = 139, and only kDlaqr0 takes it).
  int info = 0;
  int lwork = 0;                                // DGEEV's LWORK (multishift path only)
  if constexpr (Alg == HqrAlgorithm::kDlaqr0) {
    lwork = dgeev_lwork(n);
    // dgeev.f:373-374  DGEHRD with LWORK-IWRK+1 = LWORK-2N.
    dgehrd(n, ilo, ihi, a, lda, tau, wrk, lwork - 2 * n, ierr);
    if (ierr != 0) return ierr;                 // arguments are valid: unreachable
  } else {
    for (int i = 1; i <= ilo - 1; ++i) tau[i - 1] = 0.0;               // dgehrd.f:249-251
    for (int i = imax(1, ihi); i <= n - 1; ++i) tau[i - 1] = 0.0;      // dgehrd.f:252-254
    dgehd2(n, ilo, ihi, a, lda, tau, wrk, ierr);
    if (ierr != 0) return ierr;                 // arguments are valid: unreachable
  }

  // dgeev.f:430-437  Eigenvalues only (porting note 12). INFO > 0 here still goes
  // through the unscaling below (dgeev.f:442-443 GO TO 50).
  // dgeev.f:436-438  DHSEQR's WORK starts at ITAU (over TAU, no longer needed),
  // with LWORK-IWRK+1 = LWORK-N doubles.
  dhseqr_eigvals_alg<Alg>(n, ilo, ihi, a, lda, wr, wi, tau, lwork - n, info);
  if (info < 0) return info;                    // cannot occur: no routine reports one now

  // dgeev.f:517-533  Undo scaling (porting note 13). The eigenvalues scale like A,
  // so multiply them back by anrm/cscale with the same safe DLASCL.
  if (scalea) {
    // Entries info+1..n are the converged ones (info = 0: all of them).
    // M = N-INFO rows, one column, leading dimension max(N-INFO, 1).
    dlascl_g(cscale, anrm, n - info, 1, wr + info, imax(n - info, 1));
    dlascl_g(cscale, anrm, n - info, 1, wi + info, imax(n - info, 1));
    if (info > 0) {
      // Eigenvalues 1..ilo-1 were copied from the diagonal by DHSEQR before
      // the iteration failed, so they are valid too. Entries ilo..info are
      // left as they are, as in the reference.
      dlascl_g(cscale, anrm, ilo - 1, 1, wr, n);
      dlascl_g(cscale, anrm, ilo - 1, 1, wi, n);
    }
  }
  return info;                                  // dgeev.f:535-536
}

LAPACK_CPP_FN int dgeev_eigvals(int n, double* a, int lda, double* wr, double* wi,
                                double* work) {
  return dgeev_eigvals_alg<HqrAlgorithm::kDlahqr>(n, a, lda, wr, wi, work);
}

// Runtime selector. `work` holds dgeev_eigvals_workspace(n, alg) doubles.
LAPACK_CPP_FN int dgeev_eigvals(int n, double* a, int lda, double* wr, double* wi,
                                double* work, HqrAlgorithm alg) {
  return alg == HqrAlgorithm::kDlaqr0
             ? dgeev_eigvals_alg<HqrAlgorithm::kDlaqr0>(n, a, lda, wr, wi, work)
             : dgeev_eigvals_alg<HqrAlgorithm::kDlahqr>(n, a, lda, wr, wi, work);
}

}  // namespace lapack_cpp
