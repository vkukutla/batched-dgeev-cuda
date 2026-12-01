#pragma once
// DLAQR2 and DLAQR3: aggressive early deflation, ported line by line from
// SRC/dlaqr2.f and SRC/dlaqr3.f (LAPACK 3.12.1). The results are bit-for-bit
// those of the Fortran (docs/porting-notes.md), including the work arrays V, T,
// WV and WORK.
//
// The two Fortran routines differ in two places only: the workspace query
// (DLAQR3 adds DLAQR4's) and the Schur factorization of the deflation window
// (DLAQR2 always DLAHQR; DLAQR3 DLAQR4 above NMIN = 75). detail::dlaqr_aed is
// the common body, parametrized by those two places. This header has the body
// and DLAQR2; DLAQR3 is in dlaqr3.hpp, above DLAQR4 (dlaqr4.hpp), which uses
// DLAQR2. The call chain DLAQR0 -> DLAQR3 -> DLAQR4 -> DLAQR2 -> DLAHQR is
// fixed: there is no recursion.
//
// Device rules (docs/porting-notes.md): no std::, no allocation, no recursion.
// Compile with -ffp-contract=off (porting note 1).
//
// Refs:    [BBM02] aggressive early deflation; [Bye07]; [LAP12]
#include <cstddef>

#include "blas.hpp"
#include "blas3.hpp"
#include "config.hpp"
#include "dgehrd.hpp"
#include "dlaexc.hpp"  // dtrexc
#include "dlahqr.hpp"  // dlahqr, dlanv2
#include "dlarfg.hpp"
#include "dlasy2.hpp"  // detail::maxsd
#include "dormqr.hpp"  // dormhr
#include "householder.hpp"
#include "lacpy.hpp"
#include "unported.hpp"

namespace lapack_cpp {

// The LWKOPT that a DLAQR2 workspace query (LWORK = -1) returns in work(1)
// (dlaqr2.f, "Estimate optimal workspace": as DLAQR3 without the DLAQR4 term).
LAPACK_CPP_FN int dlaqr2_lwork(int ktop, int kbot, int nw) {
  const int jw = imin(nw, kbot - ktop + 1);
  if (jw <= 2) return 1;
  const int lwk1 = dgehrd_lwork(jw, 1, jw - 1);
  const int lwk2 = dormhr_lwork('R', 'N', jw, jw, 1, jw - 1);
  return jw + imax(lwk1, lwk2);
}

namespace detail {

// The body of DLAQR2 and DLAQR3. Line numbers refer to SRC/dlaqr3.f.
// Window supplies the two places in which the Fortran routines differ:
//   Window::lwork(ktop, kbot, nw)  what the workspace query returns
//   Window::schur(...)             Schur factorization of the jw x jw window;
//                                  infqr > 0 as DLAHQR, < 0 an unported.hpp code
template <class Window>
LAPACK_CPP_FN void dlaqr_aed(bool wantt, bool wantz, int n, int ktop, int kbot, int nw,
                             double* h, int ldh, int iloz, int ihiz, double* z, int ldz,
                             int& ns, int& nd, double* sr, double* si, double* v, int ldv,
                             int nh, double* t, int ldt, int nv, double* wv, int ldwv,
                             double* work, int lwork, int& unported) {
  unported = 0;

  // dlaqr3.f:322-349  estimate optimal workspace.
  int jw = imin(nw, kbot - ktop + 1);
  const int lwkopt = Window::lwork(ktop, kbot, nw);

  if (lwork == -1) {                                 // dlaqr3.f:353-356
    work[0] = static_cast<double>(lwkopt);
    return;
  }

  // dlaqr3.f:360-367  nothing to do for an empty active block or window.
  ns = 0;
  nd = 0;
  work[0] = 1.0;
  if (ktop > kbot) return;
  if (nw < 1) return;

  // dlaqr3.f:371-374  machine constants (SAFMIN = 'S', ULP = 'P'; SAFMAX is
  // computed there but never used).
  const double safmin = mach::sfmin;
  const double ulp = mach::prec;
  const double smlnum = safmin * (static_cast<double>(n) / ulp);

  const Mat H{h, ldh};
  const Mat Z{z, ldz};
  const Mat V{v, ldv};
  const Mat T{t, ldt};
  const Mat WV{wv, ldwv};

  // dlaqr3.f:378-384  set up the deflation window.
  jw = imin(nw, kbot - ktop + 1);
  const int kwtop = kbot - jw + 1;
  double s = (kwtop == ktop) ? 0.0 : H(kwtop, kwtop - 1);

  // Every floating-point MAX below is detail::maxsd(a, b) = a > b ? a : b, in
  // the operand order of the reference build (porting note 17): a NaN in
  // ULP*FOO gives SMLNUM.
  if (kbot == kwtop) {                               // dlaqr3.f:386-403
    // 1-by-1 deflation window.
    sr[kwtop - 1] = H(kwtop, kwtop);
    si[kwtop - 1] = 0.0;
    ns = 1;
    nd = 0;
    if (::fabs(s) <= detail::maxsd(ulp * ::fabs(H(kwtop, kwtop)), smlnum)) {
      ns = 0;
      nd = 1;
      if (kwtop > ktop) H(kwtop, kwtop - 1) = 0.0;
    }
    work[0] = 1.0;
    return;
  }

  // dlaqr3.f:411-424  convert to spike-triangular form.
  dlacpy('U', jw, jw, &H(kwtop, kwtop), ldh, t, ldt);
  dcopy(jw - 1, &H(kwtop + 1, kwtop), ldh + 1, &T(2, 1), ldt + 1);

  dlaset('A', jw, jw, 0.0, 1.0, v, ldv);
  int infqr = 0;
  // dlaqr3.f:416-423 (dlaqr2.f: the DLAHQR call)
  Window::schur(jw, t, ldt, sr + (kwtop - 1), si + (kwtop - 1), v, ldv, work, lwork, infqr);
  if (infqr < 0) {
    unported = infqr;
    return;
  }

  // dlaqr3.f:427-432  DTREXC needs a clean margin near the diagonal.
  for (int j = 1; j <= jw - 3; ++j) {
    T(j + 2, j) = 0.0;
    T(j + 3, j) = 0.0;
  }
  if (jw > 2) T(jw, jw - 2) = 0.0;

  // dlaqr3.f:436-501  deflation detection loop.
  ns = jw;
  int info = 0;
  int ilst = infqr + 1;
  while (ilst <= ns) {                               // label 20
    bool bulge;
    if (ns == 1) {
      bulge = false;
    } else {
      bulge = T(ns, ns - 1) != 0.0;
    }

    if (!bulge) {
      // Real eigenvalue.
      double foo = ::fabs(T(ns, ns));
      if (foo == 0.0) foo = ::fabs(s);
      if (::fabs(s * V(1, ns)) <= detail::maxsd(ulp * foo, smlnum)) {
        ns = ns - 1;                                 // deflatable
      } else {
        // Undeflatable: move it up out of the way.
        int ifst = ns;
        dtrexc('V', jw, t, ldt, v, ldv, ifst, ilst, work, info);
        ilst = ilst + 1;
      }
    } else {
      // Complex conjugate pair.
      double foo = ::fabs(T(ns, ns)) +
                   ::sqrt(::fabs(T(ns, ns - 1))) * ::sqrt(::fabs(T(ns - 1, ns)));
      if (foo == 0.0) foo = ::fabs(s);
      if (detail::maxsd(::fabs(s * V(1, ns - 1)), ::fabs(s * V(1, ns))) <=
          detail::maxsd(ulp * foo, smlnum)) {
        ns = ns - 2;                                 // deflatable
      } else {
        int ifst = ns;
        dtrexc('V', jw, t, ldt, v, ldv, ifst, ilst, work, info);
        ilst = ilst + 2;
      }
    }
  }

  // dlaqr3.f:506-507  return to Hessenberg form.
  if (ns == 0) s = 0.0;

  if (ns < jw) {
    // dlaqr3.f:509-575  bubble sort of the diagonal blocks of T.
    bool sorted = false;
    int i = ns + 1;
    while (!sorted) {                                // label 30
      sorted = true;

      const int kend = i - 1;
      i = infqr + 1;
      int k;
      // dlaqr3.f:524-530. With I = JW the Fortran reads T(JW+1,JW), outside
      // the window. Either result then exceeds KEND <= JW-1 and gives the
      // same outputs, so the read is skipped (i < jw).
      if (i == ns) {
        k = i + 1;
      } else if (i < jw && T(i + 1, i) == 0.0) {
        k = i + 1;
      } else {
        k = i + 2;
      }
      while (k <= kend) {                            // label 40
        double evi, evk;
        if (k == i + 1) {
          evi = ::fabs(T(i, i));
        } else {
          evi = ::fabs(T(i, i)) + ::sqrt(::fabs(T(i + 1, i))) * ::sqrt(::fabs(T(i, i + 1)));
        }

        if (k == kend) {
          evk = ::fabs(T(k, k));
        } else if (T(k + 1, k) == 0.0) {
          evk = ::fabs(T(k, k));
        } else {
          evk = ::fabs(T(k, k)) + ::sqrt(::fabs(T(k + 1, k))) * ::sqrt(::fabs(T(k, k + 1)));
        }

        if (evi >= evk) {
          i = k;
        } else {
          sorted = false;
          int ifst = i;
          ilst = k;
          dtrexc('V', jw, t, ldt, v, ldv, ifst, ilst, work, info);
          if (info == 0) {
            i = ilst;
          } else {
            i = k;
          }
        }
        if (i == kend) {
          k = i + 1;
        } else if (T(i + 1, i) == 0.0) {
          k = i + 1;
        } else {
          k = i + 2;
        }
      }
    }                                                // label 50
  }

  // dlaqr3.f:579-601  restore the shift/eigenvalue arrays from T.
  {
    int i = jw;
    while (i >= infqr + 1) {                         // label 60
      if (i == infqr + 1) {
        sr[kwtop + i - 2] = T(i, i);
        si[kwtop + i - 2] = 0.0;
        i = i - 1;
      } else if (T(i, i - 1) == 0.0) {
        sr[kwtop + i - 2] = T(i, i);
        si[kwtop + i - 2] = 0.0;
        i = i - 1;
      } else {
        double aa = T(i - 1, i - 1);
        double cc = T(i, i - 1);
        double bb = T(i - 1, i);
        double dd = T(i, i);
        double cs, sn;
        dlanv2(aa, bb, cc, dd, sr[kwtop + i - 3], si[kwtop + i - 3], sr[kwtop + i - 2],
               si[kwtop + i - 2], cs, sn);
        i = i - 2;
      }
    }
  }

  if (ns < jw || s == 0.0) {                         // dlaqr3.f:603
    if (ns > 1 && s != 0.0) {
      // dlaqr3.f:604-624  reflect the spike back into the lower triangle.
      dcopy(ns, v, ldv, work, 1);
      double beta = work[0];
      double tau;
      dlarfg(ns, beta, work + 1, 1, tau);

      dlaset('L', jw - 2, jw - 2, 0.0, 0.0, &T(3, 1), ldt);

      dlarf1f('L', ns, jw, work, 1, tau, t, ldt, work + jw);
      dlarf1f('R', ns, ns, work, 1, tau, t, ldt, work + jw);
      dlarf1f('R', jw, ns, work, 1, tau, v, ldv, work + jw);

      // INFO is not examined by the Fortran; the check below only guards against
      // an unported code, which DGEHRD no longer returns.
      dgehrd(jw, 1, ns, t, ldt, work, work + jw, lwork - jw, info);
      if (info == kUnportedDgehrdBlocked) {          // cannot occur
        unported = info;
        return;
      }
    }

    // dlaqr3.f:628-632  copy the updated reduced window into place.
    if (kwtop > 1) H(kwtop, kwtop - 1) = s * V(1, 1);
    dlacpy('U', jw, jw, t, ldt, &H(kwtop, kwtop), ldh);
    dcopy(jw - 1, &T(2, 1), ldt + 1, &H(kwtop + 1, kwtop), ldh + 1);

    // dlaqr3.f:637-640  accumulate the orthogonal matrix.
    if (ns > 1 && s != 0.0) {
      dormhr('R', 'N', jw, ns, 1, ns, t, ldt, work, v, ldv, work + jw, lwork - jw, info);
      if (info == kUnportedDormqrBlocked) {
        unported = info;
        return;
      }
    }

    // dlaqr3.f:644-655  update the vertical slab in H.
    const int ltop = wantt ? 1 : ktop;
    for (int krow = ltop; krow <= kwtop - 1; krow += nv) {
      const int kln = imin(nv, kwtop - krow);
      dgemm('N', 'N', kln, jw, jw, 1.0, &H(krow, kwtop), ldh, v, ldv, 0.0, wv, ldwv);
      dlacpy('A', kln, jw, &WV(1, 1), ldwv, &H(krow, kwtop), ldh);
    }

    // dlaqr3.f:659-667  update the horizontal slab in H.
    if (wantt) {
      for (int kcol = kbot + 1; kcol <= n; kcol += nh) {
        const int kln = imin(nh, n - kcol + 1);
        dgemm('C', 'N', jw, kln, jw, 1.0, v, ldv, &H(kwtop, kcol), ldh, 0.0, t, ldt);
        dlacpy('A', jw, kln, t, ldt, &H(kwtop, kcol), ldh);
      }
    }

    // dlaqr3.f:671-680  update the vertical slab in Z.
    if (wantz) {
      for (int krow = iloz; krow <= ihiz; krow += nv) {
        const int kln = imin(nv, ihiz - krow + 1);
        dgemm('N', 'N', kln, jw, jw, 1.0, &Z(krow, kwtop), ldz, v, ldv, 0.0, wv, ldwv);
        dlacpy('A', kln, jw, wv, ldwv, &Z(krow, kwtop), ldz);
      }
    }
  }

  // dlaqr3.f:685-697  number of deflations, number of shifts (subtracting
  // INFQR takes care of a QR failure on the window), optimal workspace.
  nd = jw - ns;
  ns = ns - infqr;
  work[0] = static_cast<double>(lwkopt);
}

// DLAQR2: the window is always factored by DLAHQR.
struct Dlaqr2Window {
  static LAPACK_CPP_FN int lwork(int ktop, int kbot, int nw) {
    return dlaqr2_lwork(ktop, kbot, nw);
  }
  static LAPACK_CPP_FN void schur(int jw, double* t, int ldt, double* wr, double* wi, double* v,
                                  int ldv, double* /*work*/, int /*lwork*/, int& infqr) {
    dlahqr(true, true, jw, 1, jw, t, ldt, wr, wi, 1, jw, v, ldv, infqr);
  }
};

}  // namespace detail

// ---------------------------------------------------------------------------
// dlaqr2: deflate converged eigenvalues from the trailing nw x nw window of
// the active block H(ktop:kbot, ktop:kbot)
//
// Fortran: SRC/dlaqr2.f (LAPACK 3.12.1). Arguments and `unported` as dlaqr3
// (dlaqr3.hpp).
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dlaqr2(bool wantt, bool wantz, int n, int ktop, int kbot, int nw,
                          double* h, int ldh, int iloz, int ihiz, double* z, int ldz,
                          int& ns, int& nd, double* sr, double* si, double* v, int ldv,
                          int nh, double* t, int ldt, int nv, double* wv, int ldwv,
                          double* work, int lwork, int& unported) {
  detail::dlaqr_aed<detail::Dlaqr2Window>(wantt, wantz, n, ktop, kbot, nw, h, ldh, iloz, ihiz, z,
                                          ldz, ns, nd, sr, si, v, ldv, nh, t, ldt, nv, wv, ldwv,
                                          work, lwork, unported);
}

}  // namespace lapack_cpp
