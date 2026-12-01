#pragma once
// DLAQR3: aggressive early deflation, ported line by line from SRC/dlaqr3.f
// (LAPACK 3.12.1). The results are bit-for-bit those of the Fortran
// (docs/porting-notes.md), including the work arrays V, T, WV and WORK.
//
// The body is detail::dlaqr_aed (dlaqr2.hpp), shared with DLAQR2. This header
// adds what differs: deflation windows of order JW > NMIN = 75 are factored by
// DLAQR4, and the workspace query includes DLAQR4's.
//
// Device rules (docs/porting-notes.md): no std::, no allocation, no recursion.
// Compile with -ffp-contract=off (porting note 1).
//
// Refs:    [BBM02] aggressive early deflation; [Bye07]; [LAP12]
#include "config.hpp"
#include "dlahqr.hpp"
#include "dlaqr2.hpp"
#include "dlaqr4.hpp"
#include "iparmq.hpp"

namespace lapack_cpp {

// The LWKOPT that a DLAQR3 workspace query (LWORK = -1) returns in work(1).
// Fortran: SRC/dlaqr3.f:322-349.
LAPACK_CPP_FN int dlaqr3_lwork(int ktop, int kbot, int nw) {
  const int jw = imin(nw, kbot - ktop + 1);
  if (jw <= 2) return 1;
  // LWK3: CALL DLAQR4(.true., .true., JW, 1, JW, ..., -1, INFO)
  return imax(dlaqr2_lwork(ktop, kbot, nw), dlaqr4_lwork(jw, 1, jw));
}

namespace detail {

// DLAQR3's window: DLAQR4 above NMIN, else DLAHQR (dlaqr3.f:416-423). NMIN is
// ILAENV(12, 'DLAQR3', ...) = IPARMQ's constant.
struct Dlaqr3Window {
  static LAPACK_CPP_FN int lwork(int ktop, int kbot, int nw) {
    return dlaqr3_lwork(ktop, kbot, nw);
  }
  static LAPACK_CPP_FN void schur(int jw, double* t, int ldt, double* wr, double* wi, double* v,
                                  int ldv, double* work, int lwork, int& infqr) {
    if (jw > kHqrNmin) {
      dlaqr4(true, true, jw, 1, jw, t, ldt, wr, wi, 1, jw, v, ldv, work, lwork, infqr);
    } else {
      dlahqr(true, true, jw, 1, jw, t, ldt, wr, wi, 1, jw, v, ldv, infqr);
    }
  }
};

}  // namespace detail

// ---------------------------------------------------------------------------
// dlaqr3: deflate converged eigenvalues from the trailing nw x nw window of
// the active block H(ktop:kbot, ktop:kbot)
//
// Fortran: SRC/dlaqr3.f:267-699 (LAPACK 3.12.1); the arguments are documented
// there. sr and si are the full arrays (Fortran SR(*)). v is ldv x nw, t is
// ldt x max(nh, nw), wv is ldwv x nw, nv >= 1 and nh >= 1 are the block sizes
// of the slab updates. lwork >= 2*nw, or -1 for a workspace query. As in the
// Fortran, no argument is checked.
//
// unported: 0. Every branch of the Fortran is ported; the argument stays so that
// callers can keep checking it.
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dlaqr3(bool wantt, bool wantz, int n, int ktop, int kbot, int nw,
                          double* h, int ldh, int iloz, int ihiz, double* z, int ldz,
                          int& ns, int& nd, double* sr, double* si, double* v, int ldv,
                          int nh, double* t, int ldt, int nv, double* wv, int ldwv,
                          double* work, int lwork, int& unported) {
  detail::dlaqr_aed<detail::Dlaqr3Window>(wantt, wantz, n, ktop, kbot, nw, h, ldh, iloz, ihiz, z,
                                          ldz, ns, nd, sr, si, v, ldv, nh, t, ldt, nv, wv, ldwv,
                                          work, lwork, unported);
}

}  // namespace lapack_cpp
