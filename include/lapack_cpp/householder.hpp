#pragma once
// Householder Hessenberg reduction: ILADLC/ILADLR, DLARF1F and DGEHD2, ported
// line by line from the Fortran of Reference LAPACK 3.12 so that the
// results match it bit for bit (docs/porting-notes.md, notes 1, 4, 8, 9, 11).
//
// Conventions shared by every routine here (as in blas.hpp):
//  - column-major, raw pointers, increments > 0 only;
//  - XERBLA calls are omitted, because device code cannot print or stop;
//    DGEHD2 reports a bad argument through `info` and returns;
//  - a Fortran reference A(i,j) (1-based) is a[(i-1) + (j-1)*lda], computed in
//    std::ptrdiff_t so large lda*n cannot overflow int.
//
// Compile with -ffp-contract=off (porting note 1): a fused multiply-add rounds once
// where the reference rounds twice.
//
// DGEHRD (dgehrd.hpp) adds the blocked branch on top of DGEHD2. The default
// driver calls DGEHD2 only and does DGEHRD's TAU zeroing (dgehrd.f:249-254)
// itself (porting note 11); below NH = 130 DGEHRD is exactly DGEHD2.
#include "blas.hpp"
#include "config.hpp"
#include "dlarfg.hpp"

namespace lapack_cpp {

// ---------------------------------------------------------------------------
// iladlc: index of the last nonzero column of A (0 if A is all zero)
//
// Fortran: SRC/iladlc.f:101-112 (LAPACK 3.12)
// Refs:    [LAP12]
//
// DLARF1F uses it with side 'L' to find how many columns of C a reflector
// can change. Requires m >= 1 whenever n >= 1: the corner test reads A(m,n).
// ---------------------------------------------------------------------------
LAPACK_CPP_FN int iladlc(int m, int n, const double* a, int lda) {
  const std::ptrdiff_t ld = lda;
  // iladlc.f:101-104  quick test for the common case: a corner of the last
  // column is nonzero, so the answer is N without scanning anything.
  if (n == 0) return n;
  if (a[(n - 1) * ld] != 0.0 || a[(m - 1) + (n - 1) * ld] != 0.0) return n;

  // iladlc.f:106-111  scan each column from the end; the first nonzero wins.
  // Porting note 9: when every column is zero, Fortran's `DO ILADLC = N, 1, -1`
  // leaves the DO variable at 0, so "all zero" returns 0 (DLARF1F then
  // returns without touching C).
  for (int j = n; j >= 1; --j) {
    for (int i = 1; i <= m; ++i) {
      if (a[(i - 1) + (j - 1) * ld] != 0.0) return j;
    }
  }
  return 0;
}

// ---------------------------------------------------------------------------
// iladlr: index of the last nonzero row of A (0 if A is all zero)
//
// Fortran: SRC/iladlr.f:101-115 (LAPACK 3.12)
// Refs:    [LAP12]
//
// DLARF1F uses it with side 'R' to find how many rows of C a reflector can
// change. Requires n >= 1 whenever m >= 1: the corner test reads A(m,1) and
// A(m,n).
// ---------------------------------------------------------------------------
LAPACK_CPP_FN int iladlr(int m, int n, const double* a, int lda) {
  const std::ptrdiff_t ld = lda;
  // iladlr.f:101-104  quick test: a corner of the last row is nonzero.
  if (m == 0) return m;
  if (a[(m - 1)] != 0.0 || a[(m - 1) + (n - 1) * ld] != 0.0) return m;

  // iladlr.f:106-114  porting note 9: walk up each column to its last nonzero row
  // and keep the maximum over columns (rows are not scanned in row order).
  int result = 0;                    // iladlr.f:107
  for (int j = 1; j <= n; ++j) {
    int i = m;
    // The Fortran writes A(MAX(I,1),J).EQ.ZERO .AND. I.GE.1 because Fortran
    // does not promise to short-circuit .AND., so its index must stay valid
    // when I reaches 0. C++ && does short-circuit, so testing i >= 1 first
    // is equivalent and needs no clamp.
    while (i >= 1 && a[(i - 1) + (j - 1) * ld] == 0.0) {
      i = i - 1;
    }
    result = imax(result, i);        // iladlr.f:113
  }
  return result;
}

// ---------------------------------------------------------------------------
// dlarf1f: apply H = I - tau*u*u^T from the left or right, with u(1) = 1 implicit
//
// Fortran: SRC/dlarf1f.f:192-286 (LAPACK 3.12)
// Refs:    [GVL13] §5.1
//
// v holds u(2:), so v(1) is never read: in DGEHD2 its storage holds beta
// (porting note 8). work needs lastc <= n entries for side 'L' and <= m for 'R'.
// m = 0 or n = 0 returns at once. That equals the Fortran wherever the
// Fortran is defined, and it keeps the corner reads of ILADLC/ILADLR inside C.
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dlarf1f(char side, int m, int n, const double* v, int incv,
                           double tau, double* c, int ldc, double* work) {
  if (m <= 0 || n <= 0) return;      // see header: only undefined Fortran inputs differ

  const bool applyleft = lsame(side, 'L');  // dlarf1f.f:192
  // Porting note 8: LASTV starts at 1, which is what tau == 0 leaves it at; LASTC
  // starts at 0, so tau == 0 means "nothing to do".
  int lastv = 1;                     // dlarf1f.f:193
  int lastc = 0;                     // dlarf1f.f:194
  if (tau != 0.0) {                  // dlarf1f.f:195
    // dlarf1f.f:196-202  LASTV begins pointing to the end of V.
    lastv = applyleft ? m : n;
    // dlarf1f.f:203-207  incv > 0 only, so the Fortran's
    // INCV <= 0 branch (I = 1) is dropped. iv is the 0-based offset of V(I).
    std::ptrdiff_t iv = static_cast<std::ptrdiff_t>(lastv - 1) * incv;
    // dlarf1f.f:208-214  trim trailing zeros of v. LASTV stops at 1 because
    // u(1) = 1 is implicit and v(1) must not be read. The test is ==, so
    // -0.0 counts as zero and NaN stops the walk.
    while (lastv > 1 && v[iv] == 0.0) {
      lastv = lastv - 1;
      iv = iv - incv;
    }
    // dlarf1f.f:215-221  last nonzero column of C(1:lastv,:) for 'L', last
    // nonzero row of C(:,1:lastv) for 'R'. Porting note 8: 'L' scans with ILADLC
    // and 'R' with ILADLR.
    lastc = applyleft ? iladlc(lastv, n, c, ldc) : iladlr(m, lastv, c, ldc);
  }
  if (lastc == 0) return;            // dlarf1f.f:223-225  C is untouched

  if (applyleft) {
    // dlarf1f.f:226-255  form H*C
    if (lastv == 1) {                // dlarf1f.f:232
      // v = (1), so H = 1 - tau: scale row 1 of C (stride ldc across columns).
      dscal(lastc, 1.0 - tau, c, ldc);                       // dlarf1f.f:236
    } else {
      // The textbook w = C^T u would add c(1,j) first. The Fortran computes
      // the DGEMV sum over rows 2..lastv and adds row 1 afterwards, and the
      // bits depend on that order (docs: apply-reflector).
      // 'T' is all DGEMV looks at: the Fortran passes 'Transpose' and LSAME
      // compares the first letter. beta = 0 stores 0 into work, never 0*work.
      dgemv('T', lastv - 1, lastc, 1.0, c + 1, ldc, v + incv, incv, 0.0,
            work, 1);                                        // dlarf1f.f:242-243
      daxpy(lastc, 1.0, c, ldc, work, 1);                    // dlarf1f.f:245
      daxpy(lastc, -tau, work, 1, c, ldc);                   // dlarf1f.f:251
      dger(lastv - 1, lastc, -tau, v + incv, incv, work, 1, c + 1,
           ldc);                                             // dlarf1f.f:253-254
    }
  } else {
    // dlarf1f.f:256-286  form C*H
    if (lastv == 1) {                // dlarf1f.f:262
      dscal(lastc, 1.0 - tau, c, 1);                         // dlarf1f.f:266
    } else {
      // Same split as the left side, transposed: 'N' accumulates over columns
      // 2..lastv, then column 1 is added last.
      dgemv('N', lastc, lastv - 1, 1.0, c + ldc, ldc, v + incv, incv, 0.0,
            work, 1);                                        // dlarf1f.f:272-273
      daxpy(lastc, 1.0, c, 1, work, 1);                      // dlarf1f.f:275
      daxpy(lastc, -tau, work, 1, c, 1);                     // dlarf1f.f:281
      dger(lastc, lastv - 1, -tau, work, 1, v + incv, incv, c + ldc,
           ldc);                                             // dlarf1f.f:283-284
    }
  }
}

// ---------------------------------------------------------------------------
// dgehd2: reduce A(ilo:ihi, ilo:ihi) to upper Hessenberg form, unblocked
//
// Fortran: SRC/dgehd2.f:194-211 (LAPACK 3.12)
// Refs:    [Hou58] Householder reflectors; [GVL13] §7.4
//
// One reflector per column: DLARFG builds it, DLARF1F applies it from the
// right to A(1:ihi, i+1:ihi) and from the left to A(i+1:ihi, i+1:n). The
// vectors stay in A below the subdiagonal and tau(i) holds the scalars.
// tau outside ilo..ihi-1 is not touched: the driver zeroes it (porting note 11).
// work needs n entries. info: 0, or -1/-2/-3/-5 for n/ilo/ihi/lda.
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dgehd2(int n, int ilo, int ihi, double* a, int lda,
                          double* tau, double* work, int& info) {
  // dgehd2.f:177-192  argument checks. The XERBLA call is dropped; the
  // caller sees the same negative info.
  info = 0;
  if (n < 0) {
    info = -1;
  } else if (ilo < 1 || ilo > imax(1, n)) {
    info = -2;
  } else if (ihi < imin(ilo, n) || ihi > n) {
    info = -3;
  } else if (lda < imax(1, n)) {
    info = -5;
  }
  if (info != 0) return;

  const Mat A{a, lda};               // A(i,j) reads like the Fortran

  for (int i = ilo; i <= ihi - 1; ++i) {   // dgehd2.f:194  DO 10 I = ILO, IHI-1
    // dgehd2.f:196-199  reflector H(i) annihilating A(i+2:ihi, i). alpha is
    // A(i+1,i), which receives beta; x starts at A(min(i+2,n), i). The min
    // only matters when ihi-i = 1, where DLARFG returns before reading x.
    dlarfg(ihi - i, A(i + 1, i), &A(imin(i + 2, n), i), 1, tau[i - 1]);

    // dgehd2.f:201-204  H(i) from the right on A(1:ihi, i+1:ihi). Rows below
    // ihi are zero in these columns, so they need no update. v = A(i+1:ihi,i)
    // whose first entry holds beta: DLARF1F never reads it (porting note 8).
    dlarf1f('R', ihi, ihi - i, &A(i + 1, i), 1, tau[i - 1], &A(1, i + 1), lda,
            work);

    // dgehd2.f:206-209  H(i) from the left on A(i+1:ihi, i+1:n). Column i is
    // skipped: the left update would turn it into beta*e1, which DLARFG has
    // already stored.
    dlarf1f('L', ihi - i, n - i, &A(i + 1, i), 1, tau[i - 1], &A(i + 1, i + 1),
            lda, work);
  }
}

}  // namespace lapack_cpp
