#pragma once
// DLAEXC and DTREXC: reorder the diagonal blocks of a real Schur form, ported
// line by line from SRC/dlaexc.f and SRC/dtrexc.f (LAPACK 3.12.1).
// Bit-for-bit with the Fortran. DLAQR3 calls DTREXC with compq = 'V'.
//
// Device rules (docs/porting-notes.md): no std::, no allocation, no recursion.
#include "blas.hpp"
#include "config.hpp"
#include "dlahqr.hpp"  // dlanv2
#include "dlange.hpp"
#include "dlarfg.hpp"
#include "dlarfx.hpp"
#include "dlartg.hpp"
#include "dlasy2.hpp"
#include "lacpy.hpp"

namespace lapack_cpp {

// ---------------------------------------------------------------------------
// dlaexc: swap the adjacent diagonal blocks T11 (order n1, at row j1) and T22
// (order n2) of an upper quasi-triangular matrix in standard Schur form
//
// Fortran: SRC/dlaexc.f:185-435 (3.12.1)
//
// info = 1: the swap was rejected (the result would be too far from Schur
// form); T and Q are then unchanged. work (n entries) is passed on to DLARFX,
// which does not touch it for reflectors of order 3.
// Every floating-point MAX is detail::maxsd (dlasy2.hpp) with the compiled
// operand order (porting note 17).
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dlaexc(bool wantq, int n, double* t, int ldt, double* q, int ldq, int j1,
                          int n1, int n2, double* work, int& info) {
  const Mat T{t, ldt};
  const Mat Q{q, ldq};

  info = 0;                                        // dlaexc.f:185
  if (n == 0 || n1 == 0 || n2 == 0) return;        // dlaexc.f:189-190
  if (j1 + n1 > n) return;                         // dlaexc.f:191-192

  const int j2 = j1 + 1;
  int j3 = j1 + 2;
  int j4 = j1 + 3;

  double cs, sn;

  if (n1 == 1 && n2 == 1) {
    // Swap two 1-by-1 blocks (dlaexc.f:202-225).
    const double t11 = T(j1, j1);
    const double t22 = T(j2, j2);

    double temp;
    dlartg(T(j1, j2), t22 - t11, cs, sn, temp);

    if (j3 <= n) drot(n - j1 - 1, &T(j1, j3), ldt, &T(j2, j3), ldt, cs, sn);
    drot(j1 - 1, &T(1, j1), 1, &T(1, j2), 1, cs, sn);

    T(j1, j1) = t22;
    T(j2, j2) = t11;

    if (wantq) drot(n, &Q(1, j1), 1, &Q(1, j2), 1, cs, sn);
    return;
  }

  // Swapping involves at least one 2-by-2 block. Copy the diagonal block of
  // order n1+n2 to D and compute its norm (dlaexc.f:234-249).
  constexpr int ldd = 4, ldx = 2;
  double d[ldd * 4];
  double x[ldx * 2];
  const Mat D{d, ldd};
  const Mat X{x, ldx};

  const int nd = n1 + n2;
  dlacpy('F', nd, nd, &T(j1, j1), ldt, d, ldd);
  const double dnorm = dlange_max(nd, nd, d, ldd);

  // Threshold for accepting the swap (dlaexc.f:241-243).
  const double eps = mach::prec;                   // DLAMCH('P')
  const double smlnum = mach::sfmin / eps;
  const double thresh = detail::maxsd(10.0 * eps * dnorm, smlnum);

  // Solve T11*X - X*T22 = scale*T12 for X (dlaexc.f:247-249).
  double scale, xnorm;
  int ierr;
  dlasy2(false, false, -1, n1, n2, d, ldd, &D(n1 + 1, n1 + 1), ldd, &D(1, n1 + 1), ldd, scale,
         x, ldx, xnorm, ierr);

  const int k = n1 + n1 + n2 - 3;                  // dlaexc.f:253

  if (k != 2 && k != 3) {
    // Label 10. n1 = 1, n2 = 2: H with (scale, X11, X12) H = (0, 0, *).
    double u[3];
    double tau;
    u[0] = scale;
    u[1] = X(1, 1);
    u[2] = X(1, 2);
    dlarfg(3, u[2], u, 1, tau);
    u[2] = 1.0;
    const double t11 = T(j1, j1);

    // Perform the swap provisionally on D.
    dlarfx('L', 3, 3, u, tau, d, ldd, work);
    dlarfx('R', 3, 3, u, tau, d, ldd, work);

    // Test whether to reject the swap (dlaexc.f:276-277).
    if (detail::maxsd(detail::maxsd(::fabs(D(3, 1)), ::fabs(D(3, 2))),
                      ::fabs(D(3, 3) - t11)) > thresh) {
      info = 1;                                    // label 50
      return;
    }

    // Accept: apply the transformation to the whole of T.
    dlarfx('L', 3, n - j1 + 1, u, tau, &T(j1, j1), ldt, work);
    dlarfx('R', j2, 3, u, tau, &T(1, j1), ldt, work);

    T(j3, j1) = 0.0;
    T(j3, j2) = 0.0;
    T(j3, j3) = t11;

    if (wantq) dlarfx('R', n, 3, u, tau, &Q(1, j1), ldq, work);

  } else if (k == 2) {
    // Label 20. n1 = 2, n2 = 1: H (-X11, -X21, scale)^T = (*, 0, 0)^T.
    double u[3];
    double tau;
    u[0] = -X(1, 1);
    u[1] = -X(2, 1);
    u[2] = scale;
    dlarfg(3, u[0], &u[1], 1, tau);
    u[0] = 1.0;
    const double t33 = T(j3, j3);

    dlarfx('L', 3, 3, u, tau, d, ldd, work);
    dlarfx('R', 3, 3, u, tau, d, ldd, work);

    // dlaexc.f:319-320
    if (detail::maxsd(detail::maxsd(::fabs(D(2, 1)), ::fabs(D(3, 1))),
                      ::fabs(D(1, 1) - t33)) > thresh) {
      info = 1;
      return;
    }

    dlarfx('R', j3, 3, u, tau, &T(1, j1), ldt, work);
    dlarfx('L', 3, n - j1, u, tau, &T(j1, j2), ldt, work);

    T(j1, j1) = t33;
    T(j2, j1) = 0.0;
    T(j3, j1) = 0.0;

    if (wantq) dlarfx('R', n, 3, u, tau, &Q(1, j1), ldq, work);

  } else {
    // Label 30. n1 = 2, n2 = 2: two reflectors H(1), H(2) with
    // H(2) H(1) [-X; scale*I] upper triangular on top of zeros.
    double u1[3], u2[3];
    double tau1, tau2;
    u1[0] = -X(1, 1);
    u1[1] = -X(2, 1);
    u1[2] = scale;
    dlarfg(3, u1[0], &u1[1], 1, tau1);
    u1[0] = 1.0;

    const double temp = -tau1 * (X(1, 2) + u1[1] * X(2, 2));
    u2[0] = -temp * u1[1] - X(2, 2);
    u2[1] = -temp * u1[2];
    u2[2] = scale;
    dlarfg(3, u2[0], &u2[1], 1, tau2);
    u2[0] = 1.0;

    dlarfx('L', 3, 4, u1, tau1, d, ldd, work);
    dlarfx('R', 4, 3, u1, tau1, d, ldd, work);
    dlarfx('L', 3, 4, u2, tau2, &D(2, 1), ldd, work);
    dlarfx('R', 4, 3, u2, tau2, &D(1, 2), ldd, work);

    // dlaexc.f:371-372 (compiled as a pairwise tree)
    if (detail::maxsd(detail::maxsd(::fabs(D(4, 1)), ::fabs(D(3, 2))),
                      detail::maxsd(::fabs(D(4, 2)), ::fabs(D(3, 1)))) > thresh) {
      info = 1;
      return;
    }

    dlarfx('L', 3, n - j1 + 1, u1, tau1, &T(j1, j1), ldt, work);
    dlarfx('R', j4, 3, u1, tau1, &T(1, j1), ldt, work);
    dlarfx('L', 3, n - j1 + 1, u2, tau2, &T(j2, j1), ldt, work);
    dlarfx('R', j4, 3, u2, tau2, &T(1, j2), ldt, work);

    T(j3, j1) = 0.0;
    T(j3, j2) = 0.0;
    T(j4, j1) = 0.0;
    T(j4, j2) = 0.0;

    if (wantq) {
      dlarfx('R', n, 3, u1, tau1, &Q(1, j1), ldq, work);
      dlarfx('R', n, 3, u2, tau2, &Q(1, j2), ldq, work);
    }
  }

  // Label 40.
  double wr1, wi1, wr2, wi2;
  if (n2 == 2) {
    // Standardize the new 2-by-2 block T11 (dlaexc.f:402-409).
    dlanv2(T(j1, j1), T(j1, j2), T(j2, j1), T(j2, j2), wr1, wi1, wr2, wi2, cs, sn);
    drot(n - j1 - 1, &T(j1, j1 + 2), ldt, &T(j2, j1 + 2), ldt, cs, sn);
    drot(j1 - 1, &T(1, j1), 1, &T(1, j2), 1, cs, sn);
    if (wantq) drot(n, &Q(1, j1), 1, &Q(1, j2), 1, cs, sn);
  }

  if (n1 == 2) {
    // Standardize the new 2-by-2 block T22 (dlaexc.f:416-425).
    j3 = j1 + n2;
    j4 = j3 + 1;
    dlanv2(T(j3, j3), T(j3, j4), T(j4, j3), T(j4, j4), wr1, wi1, wr2, wi2, cs, sn);
    if (j3 + 2 <= n) drot(n - j3 - 1, &T(j3, j3 + 2), ldt, &T(j4, j3 + 2), ldt, cs, sn);
    drot(j3 - 1, &T(1, j3), 1, &T(1, j4), 1, cs, sn);
    if (wantq) drot(n, &Q(1, j3), 1, &Q(1, j4), 1, cs, sn);
  }
}

// ---------------------------------------------------------------------------
// dtrexc: move the diagonal block at row ifst of a real Schur form to row ilst
//
// Fortran: SRC/dtrexc.f:185-428 (3.12.1)
//
// compq = 'V' accumulates into Q, 'N' does not touch Q. On exit ifst points to
// the first row of the block (if it pointed into the middle of a 2x2 block)
// and ilst to the block's final first row. info = 1: a swap was rejected, and
// ilst is the current position of the block. info = -i: argument i is illegal
// (the Fortran calls XERBLA and returns; here only info is set). work has n
// entries.
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dtrexc(char compq, int n, double* t, int ldt, double* q, int ldq, int& ifst,
                          int& ilst, double* work, int& info) {
  const Mat T{t, ldt};

  info = 0;                                        // dtrexc.f:185-199
  const bool wantq = lsame(compq, 'V');
  if (!wantq && !lsame(compq, 'N')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (ldt < imax(1, n)) {
    info = -4;
  } else if (ldq < 1 || (wantq && ldq < imax(1, n))) {
    info = -6;
  } else if ((ifst < 1 || ifst > n) && (n > 0)) {
    info = -7;
  } else if ((ilst < 1 || ilst > n) && (n > 0)) {
    info = -8;
  }
  if (info != 0) return;                           // dtrexc.f:200-203

  if (n <= 1) return;                              // dtrexc.f:207-208

  // First row of the specified block, and its order (dtrexc.f:213-221).
  if (ifst > 1) {
    if (T(ifst, ifst - 1) != 0.0) ifst = ifst - 1;
  }
  int nbf = 1;
  if (ifst < n) {
    if (T(ifst + 1, ifst) != 0.0) nbf = 2;
  }

  // First row of the final block, and its order (dtrexc.f:226-234).
  if (ilst > 1) {
    if (T(ilst, ilst - 1) != 0.0) ilst = ilst - 1;
  }
  int nbl = 1;
  if (ilst < n) {
    if (T(ilst + 1, ilst) != 0.0) nbl = 2;
  }

  if (ifst == ilst) return;                        // dtrexc.f:236-237

  int here;
  int nbnext;
  if (ifst < ilst) {
    // Update ilst (dtrexc.f:243-246).
    if (nbf == 2 && nbl == 1) ilst = ilst - 1;
    if (nbf == 1 && nbl == 2) ilst = ilst + 1;

    here = ifst;

    do {                                           // label 10: swap with the block below
      if (nbf == 1 || nbf == 2) {
        // Current block either 1 by 1 or 2 by 2.
        nbnext = 1;
        if (here + nbf + 1 <= n) {
          if (T(here + nbf + 1, here + nbf) != 0.0) nbnext = 2;
        }
        dlaexc(wantq, n, t, ldt, q, ldq, here, nbf, nbnext, work, info);
        if (info != 0) {
          ilst = here;
          return;
        }
        here = here + nbnext;

        // Does the 2 by 2 block break into two 1 by 1 blocks?
        if (nbf == 2) {
          if (T(here + 1, here) == 0.0) nbf = 3;
        }

      } else {
        // The block is two 1 by 1 blocks, each swapped individually.
        nbnext = 1;
        if (here + 3 <= n) {
          if (T(here + 3, here + 2) != 0.0) nbnext = 2;
        }
        dlaexc(wantq, n, t, ldt, q, ldq, here + 1, 1, nbnext, work, info);
        if (info != 0) {
          ilst = here;
          return;
        }
        if (nbnext == 1) {
          // Two 1 by 1 blocks: cannot fail.
          dlaexc(wantq, n, t, ldt, q, ldq, here, 1, nbnext, work, info);
          here = here + 1;
        } else {
          // Recompute nbnext in case the 2 by 2 block split.
          if (T(here + 2, here + 1) == 0.0) nbnext = 1;
          if (nbnext == 2) {
            // The 2 by 2 block did not split.
            dlaexc(wantq, n, t, ldt, q, ldq, here, 1, nbnext, work, info);
            if (info != 0) {
              ilst = here;
              return;
            }
            here = here + 2;
          } else {
            // The 2 by 2 block did split.
            dlaexc(wantq, n, t, ldt, q, ldq, here, 1, 1, work, info);
            dlaexc(wantq, n, t, ldt, q, ldq, here + 1, 1, 1, work, info);
            here = here + 2;
          }
        }
      }
    } while (here < ilst);                         // dtrexc.f:332-333

  } else {
    here = ifst;

    do {                                           // label 20: swap with the block above
      if (nbf == 1 || nbf == 2) {
        // Current block either 1 by 1 or 2 by 2.
        nbnext = 1;
        if (here >= 3) {
          if (T(here - 1, here - 2) != 0.0) nbnext = 2;
        }
        dlaexc(wantq, n, t, ldt, q, ldq, here - nbnext, nbnext, nbf, work, info);
        if (info != 0) {
          ilst = here;
          return;
        }
        here = here - nbnext;

        // Does the 2 by 2 block break into two 1 by 1 blocks?
        if (nbf == 2) {
          if (T(here + 1, here) == 0.0) nbf = 3;
        }

      } else {
        // The block is two 1 by 1 blocks, each swapped individually.
        nbnext = 1;
        if (here >= 3) {
          if (T(here - 1, here - 2) != 0.0) nbnext = 2;
        }
        dlaexc(wantq, n, t, ldt, q, ldq, here - nbnext, nbnext, 1, work, info);
        if (info != 0) {
          ilst = here;
          return;
        }
        if (nbnext == 1) {
          // Two 1 by 1 blocks: cannot fail.
          dlaexc(wantq, n, t, ldt, q, ldq, here, nbnext, 1, work, info);
          here = here - 1;
        } else {
          // Recompute nbnext in case the 2 by 2 block split.
          if (T(here, here - 1) == 0.0) nbnext = 1;
          if (nbnext == 2) {
            // The 2 by 2 block did not split.
            dlaexc(wantq, n, t, ldt, q, ldq, here - 1, 2, 1, work, info);
            if (info != 0) {
              ilst = here;
              return;
            }
            here = here - 2;
          } else {
            // The 2 by 2 block did split.
            dlaexc(wantq, n, t, ldt, q, ldq, here, 1, 1, work, info);
            dlaexc(wantq, n, t, ldt, q, ldq, here - 1, 1, 1, work, info);
            here = here - 2;
          }
        }
      }
    } while (here > ilst);                         // dtrexc.f:423-424
  }
  ilst = here;                                     // dtrexc.f:426
}

}  // namespace lapack_cpp
