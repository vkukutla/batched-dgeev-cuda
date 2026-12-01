#pragma once
// DORM2R, DORMQR and DORMHR, ported line by line from SRC/dorm2r.f,
// SRC/dormqr.f and SRC/dormhr.f (LAPACK 3.12.1). DLAQR3 uses DORMHR to apply
// the reflectors of its window's Hessenberg reduction.
//
// DORMQR's blocked branch (DLARFT/DLARFB, dormqr.f:283-335) is ported for all
// four side/trans combinations, as is every decision that leads to it. The
// unblocked code is never substituted for the blocked code: their roundings
// differ.
//
// Conventions: column-major, raw pointers. The XERBLA calls are omitted
// (device code cannot print or stop); a bad argument returns the same negative
// info. A is never written, and its diagonal and upper triangle are never read.
// work is left as the Fortran leaves it (DORM2R's scratch, or DLARFB's W and
// DLARFT's T factor, and work(1)).
//
// Device rules (docs/porting-notes.md): no std::, no allocation, no recursion.
// Compile with -ffp-contract=off (porting note 1).
//
// Refs:    [LAP12]; [GVL13] §5.1
#include <cstddef>

#include "config.hpp"
#include "dlarfb.hpp"
#include "dlarft.hpp"
#include "householder.hpp"
#include "unported.hpp"  // kUnportedDormqrBlocked, for callers that test it

namespace lapack_cpp {

namespace detail {
constexpr int kDormqrNbmax = 64;                            // dormqr.f:184
constexpr int kDormqrLdt = kDormqrNbmax + 1;                // dormqr.f:184
constexpr int kDormqrTsize = kDormqrLdt * kDormqrNbmax;     // dormqr.f:185
// ILAENV(1, 'DORMQR', ...) and ILAENV(2, 'DORMQR', ...), whatever the options
// and sizes (ilaenv.f:412-417 and 579-583). test_dormqr.cpp asserts both.
constexpr int kDormqrIlaenvNb = 32;
constexpr int kDormqrIlaenvNbmin = 2;
}  // namespace detail

// ---------------------------------------------------------------------------
// dorm2r: C := op(Q)*C or C*op(Q), Q = H(1)...H(k) from DGEQRF, unblocked
//
// Fortran: SRC/dorm2r.f:195-271
//
// work needs n entries for side 'L' and m for side 'R'.
// info: 0, or -1/-2/-3/-4/-5/-7/-10.
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dorm2r(char side, char trans, int m, int n, int k, const double* a,
                          int lda, const double* tau, double* c, int ldc, double* work,
                          int& info) {
  info = 0;                                          // dorm2r.f:195
  const bool left = lsame(side, 'L');                // dorm2r.f:196
  const bool notran = lsame(trans, 'N');             // dorm2r.f:197
  const int nq = left ? m : n;                       // dorm2r.f:201-205  order of Q
  if (!left && !lsame(side, 'R')) {                  // dorm2r.f:206-220
    info = -1;
  } else if (!notran && !lsame(trans, 'T')) {
    info = -2;
  } else if (m < 0) {
    info = -3;
  } else if (n < 0) {
    info = -4;
  } else if (k < 0 || k > nq) {
    info = -5;
  } else if (lda < imax(1, nq)) {
    info = -7;
  } else if (ldc < imax(1, m)) {
    info = -10;
  }
  if (info != 0) return;                             // dorm2r.f:221-224

  if (m == 0 || n == 0 || k == 0) return;            // dorm2r.f:228-229

  int i1, i2, i3;                                    // dorm2r.f:231-240
  if ((left && !notran) || (!left && notran)) {
    i1 = 1;
    i2 = k;
    i3 = 1;
  } else {
    i1 = k;
    i2 = 1;
    i3 = -1;
  }

  int ni = 0, mi = 0, ic = 0, jc = 0;
  if (left) {                                        // dorm2r.f:242-248
    ni = n;
    jc = 1;
  } else {
    mi = m;
    ic = 1;
  }

  const std::ptrdiff_t ld_a = lda, ld_c = ldc;
  // DO 10 I = I1, I2, I3 (k >= 1 here, so the loop runs k times).
  for (int i = i1; i3 > 0 ? i <= i2 : i >= i2; i += i3) {  // dorm2r.f:250
    if (left) {                                      // dorm2r.f:251-256  H(i) on C(i:m,1:n)
      mi = m - i + 1;
      ic = i;
    } else {                                         // dorm2r.f:257-263  H(i) on C(1:m,i:n)
      ni = n - i + 1;
      jc = i;
    }
    dlarf1f(side, mi, ni, a + (i - 1) + (i - 1) * ld_a, 1, tau[i - 1],
            c + (ic - 1) + (jc - 1) * ld_c, ldc, work);    // dorm2r.f:267-269
  }
}

// The LWKOPT that a DORMQR workspace query returns in work(1) (dormqr.f:243-247).
// It depends on side, m and n only; the arguments are assumed valid.
LAPACK_CPP_FN int dormqr_lwork(char side, char trans, int m, int n, int k) {
  static_cast<void>(trans);
  static_cast<void>(k);
  const int nw = lsame(side, 'L') ? imax(1, n) : imax(1, m);
  const int nb = imin(detail::kDormqrNbmax, detail::kDormqrIlaenvNb);
  return nw * nb + detail::kDormqrTsize;
}

// ---------------------------------------------------------------------------
// dormqr: the same product as dorm2r, with DORMQR's choice of algorithm
//
// Fortran: SRC/dormqr.f:207-338
//
// lwork >= max(1,n) for side 'L', max(1,m) for 'R'; lwork = -1 is a workspace
// query (work(1) = dormqr_lwork, nothing else happens).
// info: 0, or -1/-2/-3/-4/-5/-7/-10/-12.
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dormqr(char side, char trans, int m, int n, int k, const double* a,
                          int lda, const double* tau, double* c, int ldc, double* work,
                          int lwork, int& info) {
  info = 0;                                          // dormqr.f:207
  const bool left = lsame(side, 'L');                // dormqr.f:208
  const bool notran = lsame(trans, 'N');             // dormqr.f:209
  const bool lquery = (lwork == -1);                 // dormqr.f:210

  // nq is the order of Q and nw the minimum dimension of work. dormqr.f:214-220
  const int nq = left ? m : n;
  const int nw = left ? imax(1, n) : imax(1, m);
  if (!left && !lsame(side, 'R')) {                  // dormqr.f:221-237
    info = -1;
  } else if (!notran && !lsame(trans, 'T')) {
    info = -2;
  } else if (m < 0) {
    info = -3;
  } else if (n < 0) {
    info = -4;
  } else if (k < 0 || k > nq) {
    info = -5;
  } else if (lda < imax(1, nq)) {
    info = -7;
  } else if (ldc < imax(1, m)) {
    info = -10;
  } else if (lwork < nw && !lquery) {
    info = -12;
  }

  int nb = 0, lwkopt = 0;
  if (info == 0) {                                   // dormqr.f:239-248
    nb = imin(detail::kDormqrNbmax, detail::kDormqrIlaenvNb);
    lwkopt = nw * nb + detail::kDormqrTsize;
    work[0] = lwkopt;
  }

  if (info != 0) {                                   // dormqr.f:250-255
    return;
  } else if (lquery) {
    return;
  }

  if (m == 0 || n == 0 || k == 0) {                  // dormqr.f:259-262
    work[0] = 1;
    return;
  }

  int nbmin = 2;                                     // dormqr.f:264
  const int ldwork = nw;                             // dormqr.f:265
  if (nb > 1 && nb < k) {                            // dormqr.f:266-273
    if (lwork < lwkopt) {
      // Integer division truncates toward zero in both languages, also for the
      // negative numerator that lwork < TSIZE gives.
      nb = (lwork - detail::kDormqrTsize) / ldwork;
      nbmin = imax(2, detail::kDormqrIlaenvNbmin);
    }
  }

  if (nb < nbmin || nb >= k) {                       // dormqr.f:275
    int iinfo = 0;
    dorm2r(side, trans, m, n, k, a, lda, tau, c, ldc, work, iinfo);  // dormqr.f:279-281
  } else {
    // Blocked code, reached exactly when 2 <= nb < k. dormqr.f:283-335
    const int iwt = 1 + nw * nb;                     // dormqr.f:286  T is work(iwt:)
    int i1, i2, i3;                                  // dormqr.f:287-295
    if ((left && !notran) || (!left && notran)) {
      i1 = 1;
      i2 = k;
      i3 = nb;
    } else {
      i1 = ((k - 1) / nb) * nb + 1;
      i2 = 1;
      i3 = -nb;
    }
    int ni = 0, mi = 0, ic = 0, jc = 0;
    if (left) {                                      // dormqr.f:297-303
      ni = n;
      jc = 1;
    } else {
      mi = m;
      ic = 1;
    }
    const std::ptrdiff_t ld_a = lda, ld_c = ldc;
    for (int i = i1; i3 > 0 ? i <= i2 : i >= i2; i += i3) {  // dormqr.f:306
      const int ib = imin(nb, k - i + 1);            // dormqr.f:307
      const double* const aii = a + (i - 1) + (i - 1) * ld_a;
      // T of H = H(i) H(i+1) ... H(i+ib-1).         dormqr.f:312-314
      dlarft('F', 'C', nq - i + 1, ib, aii, lda, tau + (i - 1), work + (iwt - 1),
             detail::kDormqrLdt);
      if (left) {                                    // dormqr.f:315-320  C(i:m,1:n)
        mi = m - i + 1;
        ic = i;
      } else {                                       // dormqr.f:321-326  C(1:m,i:n)
        ni = n - i + 1;
        jc = i;
      }
      // dormqr.f:331-334. The options are ported ones, so it returns true.
      static_cast<void>(dlarfb(side, trans, 'F', 'C', mi, ni, ib, aii, lda, work + (iwt - 1),
                               detail::kDormqrLdt, c + (ic - 1) + (jc - 1) * ld_c, ldc, work,
                               ldwork));
    }
  }
  work[0] = lwkopt;                                  // dormqr.f:337
}

// The LWKOPT that a DORMHR workspace query returns in work(1) (dormhr.f:249-255):
// nw*NB, without the TSIZE that DORMQR's own optimum includes. The arguments
// are assumed valid.
LAPACK_CPP_FN int dormhr_lwork(char side, char trans, int m, int n, int ilo, int ihi) {
  static_cast<void>(trans);
  static_cast<void>(ilo);
  static_cast<void>(ihi);
  const int nw = lsame(side, 'L') ? imax(1, n) : imax(1, m);
  return nw * detail::kDormqrIlaenvNb;
}

// ---------------------------------------------------------------------------
// dormhr: C := op(Q)*C or C*op(Q), Q = H(ilo)...H(ihi-1) from DGEHRD/DGEHD2
//
// Fortran: SRC/dormhr.f:212-288
//
// a and tau as DGEHD2 leaves them. lwork >= max(1,n) for side 'L', max(1,m)
// for 'R'; lwork = -1 is a workspace query.
// info: 0, or -1/-2/-3/-4/-5/-6/-8/-11/-13. As in the Fortran, DORMQR's info is
// discarded (it is always 0 there).
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dormhr(char side, char trans, int m, int n, int ilo, int ihi,
                          const double* a, int lda, const double* tau, double* c, int ldc,
                          double* work, int lwork, int& info) {
  info = 0;                                          // dormhr.f:212
  const int nh = ihi - ilo;                          // dormhr.f:213
  const bool left = lsame(side, 'L');                // dormhr.f:214
  const bool lquery = (lwork == -1);                 // dormhr.f:215

  const int nq = left ? m : n;                       // dormhr.f:219-225
  const int nw = left ? imax(1, n) : imax(1, m);
  if (!left && !lsame(side, 'R')) {                  // dormhr.f:226-246
    info = -1;
  } else if (!lsame(trans, 'N') && !lsame(trans, 'T')) {
    info = -2;
  } else if (m < 0) {
    info = -3;
  } else if (n < 0) {
    info = -4;
  } else if (ilo < 1 || ilo > imax(1, nq)) {
    info = -5;
  } else if (ihi < imin(ilo, nq) || ihi > nq) {
    info = -6;
  } else if (lda < imax(1, nq)) {
    info = -8;
  } else if (ldc < imax(1, m)) {
    info = -11;
  } else if (lwork < nw && !lquery) {
    info = -13;
  }

  int lwkopt = 0;
  if (info == 0) {                                   // dormhr.f:248-256
    const int nb = detail::kDormqrIlaenvNb;
    lwkopt = nw * nb;
    work[0] = lwkopt;
  }

  if (info != 0) {                                   // dormhr.f:258-263
    return;
  } else if (lquery) {
    return;
  }

  if (m == 0 || n == 0 || nh == 0) {                 // dormhr.f:267-270
    work[0] = 1;
    return;
  }

  int mi, ni, i1, i2;                                // dormhr.f:272-282
  if (left) {
    mi = nh;
    ni = n;
    i1 = ilo + 1;
    i2 = 1;
  } else {
    mi = m;
    ni = nh;
    i1 = 1;
    i2 = ilo + 1;
  }

  int iinfo = 0;
  dormqr(side, trans, mi, ni, nh, a + ilo + static_cast<std::ptrdiff_t>(ilo - 1) * lda, lda,
         tau + (ilo - 1), c + (i1 - 1) + static_cast<std::ptrdiff_t>(i2 - 1) * ldc, ldc, work,
         lwork, iinfo);                              // dormhr.f:284-285

  static_cast<void>(iinfo);
  work[0] = lwkopt;                                  // dormhr.f:287
}

}  // namespace lapack_cpp
