#pragma once
// DGEHRD, ported from SRC/dgehrd.f (LAPACK 3.12.1): the argument checks, the
// TAU zeroing, the choice of block size, the blocked loop (DLAHR2, DGEMM,
// DTRMM, DLARFB) and the unblocked code (DGEHD2) on what remains. The results
// are bit for bit those of the reference for every lwork, workspace included.
// DLAQR3 uses it to return its deflation window to Hessenberg form.
//
// Conventions as in householder.hpp. XERBLA calls are omitted (device code
// cannot print or stop); a bad argument returns the same negative info.
//
// Device rules (docs/porting-notes.md): no std::, no allocation, no recursion.
// Compile with -ffp-contract=off (porting note 1).
//
// Refs:    [LAP12]
#include <cstddef>

#include "blas.hpp"   // daxpy
#include "blas3.hpp"  // dgemm, dtrmm
#include "config.hpp"
#include "dlahr2.hpp"
#include "dlarfb.hpp"
#include "householder.hpp"
#include "unported.hpp"  // dlaqr3.hpp names kUnportedDgehrdBlocked

namespace lapack_cpp {

namespace detail {
constexpr int kDgehrdNbmax = 64;                            // dgehrd.f:182
constexpr int kDgehrdLdt = kDgehrdNbmax + 1;                // dgehrd.f:182
constexpr int kDgehrdTsize = kDgehrdLdt * kDgehrdNbmax;     // dgehrd.f:183
// ILAENV(1, 2 and 3, 'DGEHRD', ...), whatever the sizes (ilaenv.f, C3 = 'HRD').
// test_dgehrd.cpp asserts all three.
constexpr int kDgehrdIlaenvNb = 32;
constexpr int kDgehrdIlaenvNbmin = 2;
constexpr int kDgehrdIlaenvNx = 128;
}  // namespace detail

// The LWKOPT that a DGEHRD workspace query returns in work(1)
// (dgehrd.f:230-238). The arguments are assumed valid.
LAPACK_CPP_FN int dgehrd_lwork(int n, int ilo, int ihi) {
  const int nh = ihi - ilo + 1;
  if (nh <= 1) return 1;
  const int nb = imin(detail::kDgehrdNbmax, detail::kDgehrdIlaenvNb);
  return n * nb + detail::kDgehrdTsize;
}

// ---------------------------------------------------------------------------
// dgehrd: reduce A(ilo:ihi, ilo:ihi) to upper Hessenberg form
//
// Fortran: SRC/dgehrd.f:212-355 (LAPACK 3.12.1)
//
// tau has n-1 entries; those outside ilo..ihi-1 are set to zero. lwork >=
// max(1,n); lwork = -1 is a workspace query (work(1) = dgehrd_lwork, nothing
// else happens). With lwork below dgehrd_lwork the block size is reduced to
// (lwork - TSIZE)/n, or the unblocked code is used, exactly as in the Fortran.
// info: 0, or -1/-2/-3/-5/-8.
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dgehrd(int n, int ilo, int ihi, double* a, int lda, double* tau,
                          double* work, int lwork, int& info) {
  constexpr double one = 1.0;

  info = 0;                                          // dgehrd.f:212
  const bool lquery = (lwork == -1);                 // dgehrd.f:213
  if (n < 0) {                                       // dgehrd.f:214-224
    info = -1;
  } else if (ilo < 1 || ilo > imax(1, n)) {
    info = -2;
  } else if (ihi < imin(ilo, n) || ihi > n) {
    info = -3;
  } else if (lda < imax(1, n)) {
    info = -5;
  } else if (lwork < imax(1, n) && !lquery) {
    info = -8;
  }

  const int nh = ihi - ilo + 1;                      // dgehrd.f:226
  int lwkopt = 0;
  if (info == 0) {                                   // dgehrd.f:227-239
    lwkopt = dgehrd_lwork(n, ilo, ihi);
    work[0] = lwkopt;
  }

  if (info != 0) {                                   // dgehrd.f:241-246
    return;
  } else if (lquery) {
    return;
  }

  for (int i = 1; i <= ilo - 1; ++i) tau[i - 1] = 0.0;           // dgehrd.f:250-252
  for (int i = imax(1, ihi); i <= n - 1; ++i) tau[i - 1] = 0.0;  // dgehrd.f:253-255

  if (nh <= 1) {                                     // dgehrd.f:259-262
    work[0] = 1;
    return;
  }

  // Determine the block size. dgehrd.f:266-295
  int nb = imin(detail::kDgehrdNbmax, detail::kDgehrdIlaenvNb);
  int nbmin = 2;
  int nx = 0;  // read only on the blocked path, where it has been set
  // With the ILAENV values above, nb < nh implies the first test, and a
  // blocked call (nb >= nbmin, nb < nh) has passed through it.
  if (nb > 1 && nb < nh) {
    nx = imax(nb, detail::kDgehrdIlaenvNx);
    if (nx < nh) {
      if (lwork < lwkopt) {
        nbmin = imax(2, detail::kDgehrdIlaenvNbmin);
        if (lwork >= n * nbmin + detail::kDgehrdTsize) {
          nb = (lwork - detail::kDgehrdTsize) / n;
        } else {
          nb = 1;
        }
      }
    }
  }

  const int ldwork = n;                              // dgehrd.f:296

  int i = ilo;
  if (nb < nbmin || nb >= nh) {                      // dgehrd.f:297-300
    // Unblocked code below, from i = ilo.
  } else {
    // Blocked code. work holds Y (n x nb) first, then T (LDT x NBMAX) from
    // work(iwt); the caller's lwork >= n*nb + TSIZE covers both.
    const Mat A{a, lda};
    const int iwt = 1 + n * nb;
    double* const t = work + (iwt - 1);
    // The DO variable i keeps its value after the loop: ilo if the loop body
    // never runs, else the first value past ihi-1-nx.
    for (i = ilo; i <= ihi - 1 - nx; i += nb) {      // dgehrd.f:305  DO 40
      const int ib = imin(nb, ihi - i);

      // Reduce columns i:i+ib-1 to Hessenberg form, returning V (in A) and T
      // of the block reflector H = I - V*T*V**T, and Y = A*V*T (in work).
      dlahr2(ihi, i, ib, &A(1, i), lda, &tau[i - 1], t, detail::kDgehrdLdt, work, ldwork);

      // A(1:ihi, i+ib:ihi) := A - Y*V**T, from the right.
      const double ei = A(i + ib, i + ib - 1);
      A(i + ib, i + ib - 1) = one;
      dgemm('N', 'T', ihi, ihi - i - ib + 1, ib, -one, work, ldwork, &A(i + ib, i), lda, one,
            &A(1, i + ib), lda);
      A(i + ib, i + ib - 1) = ei;

      // A(1:i, i+1:i+ib-1), from the right.
      dtrmm('R', 'L', 'T', 'U', i, ib - 1, one, &A(i + 1, i), lda, work, ldwork);
      for (int j = 0; j <= ib - 2; ++j) {            // DO 30
        daxpy(i, -one, work + static_cast<std::ptrdiff_t>(ldwork) * j, 1, &A(1, i + j + 1), 1);
      }

      // A(i+1:ihi, i+ib:n) := H**T*A, from the left. ('L','T','F','C') is
      // ported, so dlarfb cannot return false here.
      dlarfb('L', 'T', 'F', 'C', ihi - i, n - i - ib + 1, ib, &A(i + 1, i), lda, t,
             detail::kDgehrdLdt, &A(i + 1, i + ib), lda, work, ldwork);
    }
  }

  // Unblocked code on the rest of the matrix, from column i.
  int iinfo = 0;
  dgehd2(n, i, ihi, a, lda, tau, work, iinfo);       // dgehrd.f:353
  work[0] = lwkopt;                                  // dgehrd.f:355
}

}  // namespace lapack_cpp
