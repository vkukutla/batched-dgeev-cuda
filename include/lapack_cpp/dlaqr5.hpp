#pragma once
// DLAQR5, ported line by line from SRC/dlaqr5.f (LAPACK 3.12.1): one
// small-bulge multishift QR sweep. Called by DLAQR0.
//
// Every output (H, Z, SR, SI and the workspaces V, U, WV, WH) is bit-for-bit
// that of the Fortran. Indices are the Fortran's 1-based ones; operation order,
// parentheses and loop order are the Fortran's.
//
// Arguments are those of DLAQR5. kacc22 = 1 or 2 accumulates the reflections
// in U and updates the far-from-diagonal entries with DGEMM; any other value
// applies them one by one. v is (ldv >= 3, nshfts/2). With accumulation u is
// (ldu >= 2*nshfts, 2*nshfts), wv is (ldwv >= nv, 2*nshfts) and wh is
// (ldwh >= 2*nshfts, nh), nv >= 1 and nh >= 1; without it u, wv and wh are not
// referenced. z is not referenced when !wantz. As in the Fortran there are no
// argument checks, and the arrays (or the parts of H that DLAQR0 passes as
// u, wv and wh) must not overlap the entries the sweep works on.
//
// DLAMCH values: SAFE MINIMUM and PRECISION (porting note 2). SAFMAX
// (dlaqr5.f:355) is never used and DTRMM (declared at dlaqr5.f:310) is never
// called, so neither appears here.
//
// MAX/MIN (porting note 17): every floating-point MAX/MIN operand is ABS(...),
// ULP*TST with TST >= 0, or the positive SMLNUM (n >= 1), so dmax/dmin agree
// with the Fortran for NaN-free operands. MAX(SMLNUM, ULP*TST) is written
// dmax(ulp*tst, smlnum) on purpose: dmax returns its second argument when the
// first is NaN, so a NaN TST gives SMLNUM, as gfortran's maxsd for these calls
// does on x86-64 (and fmaxnm would). The H11..H22 MAX/MIN make no promise for
// NaN operands.
//
// Device rules (docs/porting-notes.md): no std::, no allocation, no recursion,
// only ::fabs. Compile with -ffp-contract=off (porting note 1).
//
// Refs:    [BBM02]; [AT97]
#include "blas3.hpp"
#include "config.hpp"
#include "dlaqr1.hpp"
#include "dlarfg.hpp"
#include "lacpy.hpp"

namespace lapack_cpp {

namespace detail {

// The vigilant deflation check on H(k+1,k), for k >= ktop. The Fortran has the
// same text twice: dlaqr5.f:485-519 (2x2 bulge) and dlaqr5.f:673-705 (3x3
// bulges). It zeroes H(k+1,k) when both the small-compared-to-the-diagonal and
// the Ahues & Tisseur criteria hold.
LAPACK_CPP_FN void dlaqr5_vigilant(const Mat& H, int k, int ktop, int kbot, double smlnum,
                                   double ulp) {
  constexpr double zero = 0.0;
  if (H(k + 1, k) != zero) {
    double tst1 = ::fabs(H(k, k)) + ::fabs(H(k + 1, k + 1));
    if (tst1 == zero) {
      if (k >= ktop + 1) tst1 = tst1 + ::fabs(H(k, k - 1));
      if (k >= ktop + 2) tst1 = tst1 + ::fabs(H(k, k - 2));
      if (k >= ktop + 3) tst1 = tst1 + ::fabs(H(k, k - 3));
      if (k <= kbot - 2) tst1 = tst1 + ::fabs(H(k + 2, k + 1));
      if (k <= kbot - 3) tst1 = tst1 + ::fabs(H(k + 3, k + 1));
      if (k <= kbot - 4) tst1 = tst1 + ::fabs(H(k + 4, k + 1));
    }
    if (::fabs(H(k + 1, k)) <= dmax(ulp * tst1, smlnum)) {
      const double h12 = dmax(::fabs(H(k + 1, k)), ::fabs(H(k, k + 1)));
      const double h21 = dmin(::fabs(H(k + 1, k)), ::fabs(H(k, k + 1)));
      const double h11 = dmax(::fabs(H(k + 1, k + 1)), ::fabs(H(k, k) - H(k + 1, k + 1)));
      const double h22 = dmin(::fabs(H(k + 1, k + 1)), ::fabs(H(k, k) - H(k + 1, k + 1)));
      const double scl = h11 + h12;
      const double tst2 = h22 * (h11 / scl);

      if (tst2 == zero || h21 * (h12 / scl) <= dmax(ulp * tst2, smlnum)) {
        H(k + 1, k) = zero;
      }
    }
  }
}

}  // namespace detail

LAPACK_CPP_FN void dlaqr5(bool wantt, bool wantz, int kacc22, int n, int ktop, int kbot,
                          int nshfts, double* sr, double* si, double* h, int ldh, int iloz,
                          int ihiz, double* z, int ldz, double* v, int ldv, double* u, int ldu,
                          int nv, double* wv, int ldwv, int nh, double* wh, int ldwh) {
  constexpr double zero = 0.0, one = 1.0;        // dlaqr5.f:284-285

  const Mat H{h, ldh};
  const Mat Z{z, ldz};
  const Mat V{v, ldv};
  const Mat U{u, ldu};
  const auto SR = [&](int i) -> double& { return sr[i - 1]; };
  const auto SI = [&](int i) -> double& { return si[i - 1]; };

  // dlaqr5.f:316-323  nothing to do.
  if (nshfts < 2) return;
  if (ktop >= kbot) return;

  // dlaqr5.f:330-343  shuffle the shifts into pairs of reals and conjugate
  // pairs.
  for (int i = 1; i <= nshfts - 2; i += 2) {
    if (SI(i) != -SI(i + 1)) {
      double swap = SR(i);
      SR(i) = SR(i + 1);
      SR(i + 1) = SR(i + 2);
      SR(i + 2) = swap;

      swap = SI(i);
      SI(i) = SI(i + 1);
      SI(i + 1) = SI(i + 2);
      SI(i + 2) = swap;
    }
  }

  const int ns = nshfts - nshfts % 2;            // dlaqr5.f:350  drop an odd one

  const double safmin = mach::sfmin;             // dlaqr5.f:354
  const double ulp = mach::prec;                 // dlaqr5.f:356
  const double smlnum = safmin * (static_cast<double>(n) / ulp);  // dlaqr5.f:357

  const bool accum = (kacc22 == 1) || (kacc22 == 2);  // dlaqr5.f:362

  if (ktop + 2 <= kbot) H(ktop + 2, ktop) = zero;     // dlaqr5.f:366-367  clear trash

  const int nbmps = ns / 2;                      // dlaqr5.f:371  2-shift bulges
  const int kdu = 4 * nbmps;                     // dlaqr5.f:375  width of slab

  // dlaqr5.f:379  create and chase chains of nbmps bulges.
  for (int incol = ktop - 2 * nbmps + 1; incol <= kbot - 2; incol += 2 * nbmps) {

    // dlaqr5.f:383-389  where updates from the right start.
    int jtop;
    if (accum) {
      jtop = imax(ktop, incol);
    } else if (wantt) {
      jtop = 1;
    } else {
      jtop = ktop;
    }

    const int ndcol = incol + kdu;               // dlaqr5.f:391
    if (accum) dlaset('A', kdu, kdu, zero, one, u, ldu);

    // dlaqr5.f:407  near-the-diagonal bulge chase.
    const int krlast = imin(incol + 2 * nbmps - 1, kbot - 2);
    for (int krcol = incol; krcol <= krlast; ++krcol) {

      // dlaqr5.f:416-420  active bulges mtop..mbot, and maybe a 2x2 one below.
      const int mtop = imax(1, (ktop - krcol) / 2 + 1);
      const int mbot = imin(nbmps, (kbot - krcol - 1) / 2);
      const int m22 = mbot + 1;
      const bool bmp22 = (mbot < nbmps) && (krcol + 2 * (m22 - 1)) == (kbot - 2);

      if (bmp22) {
        // dlaqr5.f:425-444  2-by-2 reflection at the bottom.
        int k = krcol + 2 * (m22 - 1);
        double beta;
        if (k == ktop - 1) {
          dlaqr1(2, &H(k + 1, k + 1), ldh, SR(2 * m22 - 1), SI(2 * m22 - 1), SR(2 * m22),
                 SI(2 * m22), &V(1, m22));
          beta = V(1, m22);
          dlarfg(2, beta, &V(2, m22), 1, V(1, m22));
        } else {
          beta = H(k + 1, k);
          V(2, m22) = H(k + 2, k);
          dlarfg(2, beta, &V(2, m22), 1, V(1, m22));
          H(k + 1, k) = beta;
          H(k + 2, k) = zero;
        }

        // dlaqr5.f:449-455  update from the right within the window.
        double t1 = V(1, m22);
        double t2 = t1 * V(2, m22);
        for (int j = jtop; j <= imin(kbot, k + 3); ++j) {
          const double refsum = H(j, k + 1) + V(2, m22) * H(j, k + 2);
          H(j, k + 1) = H(j, k + 1) - refsum * t1;
          H(j, k + 2) = H(j, k + 2) - refsum * t2;
        }

        // dlaqr5.f:460-473  update from the left within the window.
        int jbot;
        if (accum) {
          jbot = imin(ndcol, kbot);
        } else if (wantt) {
          jbot = n;
        } else {
          jbot = kbot;
        }
        t1 = V(1, m22);
        t2 = t1 * V(2, m22);
        for (int j = k + 1; j <= jbot; ++j) {
          const double refsum = H(k + 1, j) + V(2, m22) * H(k + 2, j);
          H(k + 1, j) = H(k + 1, j) - refsum * t1;
          H(k + 2, j) = H(k + 2, j) - refsum * t2;
        }

        // dlaqr5.f:484-520
        if (k >= ktop) detail::dlaqr5_vigilant(H, k, ktop, kbot, smlnum, ulp);

        // dlaqr5.f:524-541  accumulate the transformation.
        if (accum) {
          const int kms = k - incol;
          t1 = V(1, m22);
          t2 = t1 * V(2, m22);
          for (int j = imax(1, ktop - incol); j <= kdu; ++j) {
            const double refsum = U(j, kms + 1) + V(2, m22) * U(j, kms + 2);
            U(j, kms + 1) = U(j, kms + 1) - refsum * t1;
            U(j, kms + 2) = U(j, kms + 2) - refsum * t2;
          }
        } else if (wantz) {
          t1 = V(1, m22);
          t2 = t1 * V(2, m22);
          for (int j = iloz; j <= ihiz; ++j) {
            const double refsum = Z(j, k + 1) + V(2, m22) * Z(j, k + 2);
            Z(j, k + 1) = Z(j, k + 1) - refsum * t1;
            Z(j, k + 2) = Z(j, k + 2) - refsum * t2;
          }
        }
      }

      // dlaqr5.f:546  normal case: chain of 3-by-3 reflections.
      for (int m = mbot; m >= mtop; --m) {
        const int k = krcol + 2 * (m - 1);
        if (k == ktop - 1) {
          // dlaqr5.f:549-553  introduce a new bulge.
          dlaqr1(3, &H(ktop, ktop), ldh, SR(2 * m - 1), SI(2 * m - 1), SR(2 * m), SI(2 * m),
                 &V(1, m));
          double alpha = V(1, m);
          dlarfg(3, alpha, &V(2, m), 1, V(1, m));
        } else {
          // dlaqr5.f:560-566  delayed transformation of the row below bulge m.
          double t1 = V(1, m);
          double t2 = t1 * V(2, m);
          double t3 = t1 * V(3, m);
          double refsum = V(3, m) * H(k + 3, k + 2);
          H(k + 3, k) = -(refsum * t1);
          H(k + 3, k + 1) = -(refsum * t2);
          H(k + 3, k + 2) = H(k + 3, k + 2) - refsum * t3;

          // dlaqr5.f:571-574  reflection that moves bulge m one step.
          double beta = H(k + 1, k);
          V(2, m) = H(k + 2, k);
          V(3, m) = H(k + 3, k);
          dlarfg(3, beta, &V(2, m), 1, V(1, m));

          // dlaqr5.f:581-582
          if (H(k + 3, k) != zero || H(k + 3, k + 1) != zero || H(k + 3, k + 2) == zero) {
            // Typical case: not collapsed (yet).
            H(k + 1, k) = beta;
            H(k + 2, k) = zero;
            H(k + 3, k) = zero;
          } else {
            // dlaqr5.f:591-605  collapsed. Try to reintroduce the bulge,
            // ignoring H(k+1,k) and H(k+2,k).
            double vt[3];
            dlaqr1(3, &H(k + 1, k + 1), ldh, SR(2 * m - 1), SI(2 * m - 1), SR(2 * m),
                   SI(2 * m), vt);
            double alpha = vt[0];
            dlarfg(3, alpha, &vt[1], 1, vt[0]);
            t1 = vt[0];
            t2 = t1 * vt[1];
            t3 = t1 * vt[2];
            refsum = H(k + 1, k) + vt[1] * H(k + 2, k);

            // dlaqr5.f:607-610
            if (::fabs(H(k + 2, k) - refsum * t2) + ::fabs(refsum * t3) >
                ulp * (::fabs(H(k, k)) + ::fabs(H(k + 1, k + 1)) + ::fabs(H(k + 2, k + 2)))) {
              // The new bulge would create non-negligible fill: keep the old.
              H(k + 1, k) = beta;
              H(k + 2, k) = zero;
              H(k + 3, k) = zero;
            } else {
              // Negligible fill: replace the old reflector with the new one.
              H(k + 1, k) = H(k + 1, k) - refsum * t1;
              H(k + 2, k) = zero;
              H(k + 3, k) = zero;
              V(1, m) = vt[0];
              V(2, m) = vt[1];
              V(3, m) = vt[2];
            }
          }
        }

        // dlaqr5.f:642-651  apply from the right.
        const double t1 = V(1, m);
        const double t2 = t1 * V(2, m);
        const double t3 = t1 * V(3, m);
        for (int j = jtop; j <= imin(kbot, k + 3); ++j) {
          const double refsum = H(j, k + 1) + V(2, m) * H(j, k + 2) + V(3, m) * H(j, k + 3);
          H(j, k + 1) = H(j, k + 1) - refsum * t1;
          H(j, k + 2) = H(j, k + 2) - refsum * t2;
          H(j, k + 3) = H(j, k + 3) - refsum * t3;
        }

        // dlaqr5.f:656-660  first column of the update from the left.
        const double refsum =
            H(k + 1, k + 1) + V(2, m) * H(k + 2, k + 1) + V(3, m) * H(k + 3, k + 1);
        H(k + 1, k + 1) = H(k + 1, k + 1) - refsum * t1;
        H(k + 2, k + 1) = H(k + 2, k + 1) - refsum * t2;
        H(k + 3, k + 1) = H(k + 3, k + 1) - refsum * t3;

        // dlaqr5.f:671-705
        if (k < ktop) continue;
        detail::dlaqr5_vigilant(H, k, ktop, kbot, smlnum, ulp);
      }

      // dlaqr5.f:710-730  multiply H by the reflections from the left.
      int jbot;
      if (accum) {
        jbot = imin(ndcol, kbot);
      } else if (wantt) {
        jbot = n;
      } else {
        jbot = kbot;
      }

      for (int m = mbot; m >= mtop; --m) {
        const int k = krcol + 2 * (m - 1);
        const double t1 = V(1, m);
        const double t2 = t1 * V(2, m);
        const double t3 = t1 * V(3, m);
        for (int j = imax(ktop, krcol + 2 * m); j <= jbot; ++j) {
          const double refsum = H(k + 1, j) + V(2, m) * H(k + 2, j) + V(3, m) * H(k + 3, j);
          H(k + 1, j) = H(k + 1, j) - refsum * t1;
          H(k + 2, j) = H(k + 2, j) - refsum * t2;
          H(k + 3, j) = H(k + 3, j) - refsum * t3;
        }
      }

      // dlaqr5.f:734-776  accumulate orthogonal transformations.
      if (accum) {
        // Accumulate U; Z is updated later with DGEMM.
        for (int m = mbot; m >= mtop; --m) {
          const int k = krcol + 2 * (m - 1);
          const int kms = k - incol;
          int i2 = imax(1, ktop - incol);
          i2 = imax(i2, kms - (krcol - incol) + 1);
          const int i4 = imin(kdu, krcol + 2 * (mbot - 1) - incol + 5);
          const double t1 = V(1, m);
          const double t2 = t1 * V(2, m);
          const double t3 = t1 * V(3, m);
          for (int j = i2; j <= i4; ++j) {
            const double refsum =
                U(j, kms + 1) + V(2, m) * U(j, kms + 2) + V(3, m) * U(j, kms + 3);
            U(j, kms + 1) = U(j, kms + 1) - refsum * t1;
            U(j, kms + 2) = U(j, kms + 2) - refsum * t2;
            U(j, kms + 3) = U(j, kms + 3) - refsum * t3;
          }
        }
      } else if (wantz) {
        // U is not accumulated: update Z now.
        for (int m = mbot; m >= mtop; --m) {
          const int k = krcol + 2 * (m - 1);
          const double t1 = V(1, m);
          const double t2 = t1 * V(2, m);
          const double t3 = t1 * V(3, m);
          for (int j = iloz; j <= ihiz; ++j) {
            const double refsum = Z(j, k + 1) + V(2, m) * Z(j, k + 2) + V(3, m) * Z(j, k + 3);
            Z(j, k + 1) = Z(j, k + 1) - refsum * t1;
            Z(j, k + 2) = Z(j, k + 2) - refsum * t2;
            Z(j, k + 3) = Z(j, k + 3) - refsum * t3;
          }
        }
      }
    }  // dlaqr5.f:780  end of the near-the-diagonal chase.

    // dlaqr5.f:786-831  use U to update the far-from-diagonal entries of H,
    // and Z.
    if (accum) {
      int jbot;
      if (wantt) {
        jtop = 1;
        jbot = n;
      } else {
        jtop = ktop;
        jbot = kbot;
      }
      const int k1 = imax(1, ktop - incol);
      const int nu = (kdu - imax(0, ndcol - kbot)) - k1 + 1;

      // Horizontal multiply (dlaqr5.f:799-806).
      for (int jcol = imin(ndcol, kbot) + 1; jcol <= jbot; jcol += nh) {
        const int jlen = imin(nh, jbot - jcol + 1);
        dgemm('C', 'N', nu, jlen, nu, one, &U(k1, k1), ldu, &H(incol + k1, jcol), ldh, zero,
              wh, ldwh);
        dlacpy('A', nu, jlen, wh, ldwh, &H(incol + k1, jcol), ldh);
      }

      // Vertical multiply (dlaqr5.f:810-817).
      for (int jrow = jtop; jrow <= imax(ktop, incol) - 1; jrow += nv) {
        const int jlen = imin(nv, imax(ktop, incol) - jrow);
        dgemm('N', 'N', jlen, nu, nu, one, &H(jrow, incol + k1), ldh, &U(k1, k1), ldu, zero,
              wv, ldwv);
        dlacpy('A', jlen, nu, wv, ldwv, &H(jrow, incol + k1), ldh);
      }

      // Z multiply, also vertical (dlaqr5.f:821-830).
      if (wantz) {
        for (int jrow = iloz; jrow <= ihiz; jrow += nv) {
          const int jlen = imin(nv, ihiz - jrow + 1);
          dgemm('N', 'N', jlen, nu, nu, one, &Z(jrow, incol + k1), ldz, &U(k1, k1), ldu, zero,
                wv, ldwv);
          dlacpy('A', jlen, nu, wv, ldwv, &Z(jrow, incol + k1), ldz);
        }
      }
    }
  }
}

}  // namespace lapack_cpp
