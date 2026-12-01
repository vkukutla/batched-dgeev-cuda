#pragma once
// DLAQR0: eigenvalues (and optionally the Schur form) of an upper Hessenberg
// matrix by the small-bulge multishift QR algorithm with aggressive early
// deflation [BBM02].
//
// Ported line by line from SRC/dlaqr0.f (LAPACK 3.12.1); results are
// bit-for-bit those of the Fortran (docs/porting-notes.md). LWORK is part of
// the algorithm (it limits the deflation window and the number of shifts), so
// it is carried through exactly as the Fortran does.
//
// The body is detail::dlaqr_multishift (dlaqr4.hpp), shared with DLAQR4. This
// header adds what differs: early deflation by DLAQR3, and shift blocks of
// order above NMIN = 75 solved by DLAQR4.
//
// Storage: H must be a full n x n array (leading dimension ldh): the unused
// lower triangle is used as scratch. WORK holds LWORK doubles.
//
// INFO: 0, or > 0 (not converged, eigenvalues info+1..ihi are valid). Every
// branch is ported; the kUnported* codes of unported.hpp are no longer returned.
//
// Device rules (docs/porting-notes.md): no std::, no recursion.
#include "config.hpp"
#include "dlahqr.hpp"
#include "dlaqr3.hpp"
#include "dlaqr4.hpp"
#include "unported.hpp"

namespace lapack_cpp {

// LWKOPT, what DLAQR0 returns to a workspace query (dlaqr0.f:332-398).
LAPACK_CPP_FN int dlaqr0_lwork(int n, int ilo, int ihi) {
  if (n <= detail::kDlaqrNtiny) return 1;
  const int nwr = detail::dlaqr0_nwr(n, ilo, ihi);
  const int nsr = detail::dlaqr0_nsr(n, ilo, ihi);
  return imax(3 * nsr / 2, dlaqr3_lwork(ilo, ihi, nwr + 1));
}

namespace detail {

struct Dlaqr0Variant {
  static LAPACK_CPP_FN int lwork(int n, int ilo, int ihi) { return dlaqr0_lwork(n, ilo, ihi); }
  static LAPACK_CPP_FN void aed(bool wantt, bool wantz, int n, int ktop, int kbot, int nw,
                                double* h, int ldh, int iloz, int ihiz, double* z, int ldz,
                                int& ns, int& nd, double* sr, double* si, double* v, int ldv,
                                int nh, double* t, int ldt, int nv, double* wv, int ldwv,
                                double* work, int lwork, int& unported) {
    dlaqr3(wantt, wantz, n, ktop, kbot, nw, h, ldh, iloz, ihiz, z, ldz, ns, nd, sr, si, v, ldv,
           nh, t, ldt, nv, wv, ldwv, work, lwork, unported);
  }
  // dlaqr0.f:588-601
  static LAPACK_CPP_FN void shift_qr(int ns, int nmin, double* a, int lda, double* wr, double* wi,
                                     double* work, int lwork, int& inf) {
    double zdum = 0.0;
    if (ns > nmin) {
      dlaqr4(false, false, ns, 1, ns, a, lda, wr, wi, 1, 1, &zdum, 1, work, lwork, inf);
    } else {
      dlahqr(false, false, ns, 1, ns, a, lda, wr, wi, 1, 1, &zdum, 1, inf);
    }
  }
};

}  // namespace detail

LAPACK_CPP_FN void dlaqr0(bool wantt, bool wantz, int n, int ilo, int ihi, double* h, int ldh,
                          double* wr, double* wi, int iloz, int ihiz, double* z, int ldz,
                          double* work, int lwork, int& info) {
  detail::dlaqr_multishift<detail::Dlaqr0Variant>(wantt, wantz, n, ilo, ihi, h, ldh, wr, wi, iloz,
                                                  ihiz, z, ldz, work, lwork, info);
}

}  // namespace lapack_cpp
