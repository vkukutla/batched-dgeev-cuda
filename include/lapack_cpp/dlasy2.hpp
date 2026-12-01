#pragma once
// DLASY2: solve the 1x1 to 2x2 Sylvester equation of DLAEXC, ported line by
// line from SRC/dlasy2.f (LAPACK 3.12.1). Bit-for-bit with the Fortran.
//
// Device rules (docs/porting-notes.md): no std::, no allocation, no recursion,
// no function-local static (the DATA tables are automatic const arrays).
#include "blas.hpp"
#include "config.hpp"

namespace lapack_cpp {

namespace detail {
// Fortran MAX as the reference build compiles it (porting note 17): maxsd,
// a > b ? a : b, which returns the SECOND operand when either is NaN. DLASY2
// and DLAEXC need this: finite entries near overflow can produce NaN inside a
// swap, and MAX then decides between accepting and rejecting it. dmax
// (a >= b ? a : b) is not enough, because the operand order matters too; the
// order at each call below is the one gfortran 16.2 -O2 emits on x86-64, which
// is not always the order written in the Fortran.
LAPACK_CPP_FN double maxsd(double a, double b) { return a > b ? a : b; }
}  // namespace detail

// ---------------------------------------------------------------------------
// dlasy2: op(TL)*X + isgn*X*op(TR) = scale*B, with n1, n2 in {0, 1, 2}
//
// Fortran: SRC/dlasy2.f:221-475 (3.12.1)
//
// As in the Fortran there are no argument checks, and for n1 == 0 or n2 == 0
// only info is written. info = 1 means a pivot was perturbed to smin.
// Every floating-point MAX is detail::maxsd with the compiled operand order.
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dlasy2(bool ltranl, bool ltranr, int isgn, int n1, int n2,
                          const double* tl, int ldtl, const double* tr, int ldtr,
                          const double* b, int ldb, double& scale, double* x, int ldx,
                          double& xnorm, int& info) {
  const auto TL = [&](int i, int j) -> double {
    return tl[(i - 1) + static_cast<std::ptrdiff_t>(j - 1) * ldtl];
  };
  const auto TR = [&](int i, int j) -> double {
    return tr[(i - 1) + static_cast<std::ptrdiff_t>(j - 1) * ldtr];
  };
  const auto B = [&](int i, int j) -> double {
    return b[(i - 1) + static_cast<std::ptrdiff_t>(j - 1) * ldb];
  };
  const Mat X{x, ldx};

  // dlasy2.f:221-224  DATA tables, indexed by the pivot position 1..4.
  const int locu12[4] = {3, 4, 1, 2};
  const int locl21[4] = {2, 1, 4, 3};
  const int locu22[4] = {4, 3, 2, 1};
  const bool xswpiv[4] = {false, false, true, true};
  const bool bswpiv[4] = {false, true, false, true};

  info = 0;                                        // dlasy2.f:230
  if (n1 == 0 || n2 == 0) return;                  // dlasy2.f:234-235

  const double eps = mach::prec;                   // dlasy2.f:239  DLAMCH('P')
  const double smlnum = mach::sfmin / eps;         // dlasy2.f:240
  const double sgn = isgn;                         // dlasy2.f:241

  const int kase = n1 + n1 + n2 - 2;               // dlasy2.f:243

  double btmp[4];
  double tmp[4];

  if (kase != 2 && kase != 3 && kase != 4) {
    // -----------------------------------------------------------------------
    // 1 by 1: TL11*X + SGN*X*TR11 = B11   (dlasy2.f:248-264)
    // -----------------------------------------------------------------------
    double tau1 = TL(1, 1) + sgn * TR(1, 1);
    double bet = ::fabs(tau1);
    if (bet <= smlnum) {
      tau1 = smlnum;
      bet = smlnum;
      info = 1;
    }

    scale = 1.0;
    const double gam = ::fabs(B(1, 1));
    if (smlnum * gam > bet) scale = 1.0 / gam;

    X(1, 1) = (B(1, 1) * scale) / tau1;
    xnorm = ::fabs(X(1, 1));
    return;
  }

  if (kase == 2 || kase == 3) {
    double smin;
    if (kase == 2) {
      // ---------------------------------------------------------------------
      // 1 by 2: TL11*[X11 X12] + ISGN*[X11 X12]*op(TR) = [B11 B12]
      // (dlasy2.f:270-286)
      // ---------------------------------------------------------------------
      smin = detail::maxsd(
          eps * detail::maxsd(
                    detail::maxsd(detail::maxsd(::fabs(TR(1, 1)), ::fabs(TR(2, 1))),
                                  ::fabs(TL(1, 1))),
                    detail::maxsd(::fabs(TR(2, 2)), ::fabs(TR(1, 2)))),
          smlnum);                                 // dlasy2.f:272-274
      tmp[0] = TL(1, 1) + sgn * TR(1, 1);
      tmp[3] = TL(1, 1) + sgn * TR(2, 2);
      if (ltranr) {
        tmp[1] = sgn * TR(2, 1);
        tmp[2] = sgn * TR(1, 2);
      } else {
        tmp[1] = sgn * TR(1, 2);
        tmp[2] = sgn * TR(2, 1);
      }
      btmp[0] = B(1, 1);
      btmp[1] = B(1, 2);
    } else {
      // ---------------------------------------------------------------------
      // 2 by 1: op(TL)*[X11; X21] + ISGN*[X11; X21]*TR11 = [B11; B21]
      // (dlasy2.f:292-306)
      // ---------------------------------------------------------------------
      smin = detail::maxsd(
          eps * detail::maxsd(
                    detail::maxsd(detail::maxsd(::fabs(TL(1, 1)), ::fabs(TL(2, 1))),
                                  ::fabs(TR(1, 1))),
                    detail::maxsd(::fabs(TL(2, 2)), ::fabs(TL(1, 2)))),
          smlnum);                                 // dlasy2.f:293-295
      tmp[0] = TL(1, 1) + sgn * TR(1, 1);
      tmp[3] = TL(2, 2) + sgn * TR(1, 1);
      if (ltranl) {
        tmp[1] = TL(1, 2);
        tmp[2] = TL(2, 1);
      } else {
        tmp[1] = TL(2, 1);
        tmp[2] = TL(1, 2);
      }
      btmp[0] = B(1, 1);
      btmp[1] = B(2, 1);
    }

    // Label 40: solve the 2 by 2 system with complete pivoting; pivots below
    // smin are set to smin (dlasy2.f:312-355).
    const int ipiv = idamax(4, tmp, 1);
    double u11 = tmp[ipiv - 1];
    if (::fabs(u11) <= smin) {
      info = 1;
      u11 = smin;
    }
    const double u12 = tmp[locu12[ipiv - 1] - 1];
    const double l21 = tmp[locl21[ipiv - 1] - 1] / u11;
    double u22 = tmp[locu22[ipiv - 1] - 1] - u12 * l21;
    const bool xswap = xswpiv[ipiv - 1];
    const bool bswap = bswpiv[ipiv - 1];
    if (::fabs(u22) <= smin) {
      info = 1;
      u22 = smin;
    }
    if (bswap) {
      const double temp = btmp[1];
      btmp[1] = btmp[0] - l21 * temp;
      btmp[0] = temp;
    } else {
      btmp[1] = btmp[1] - l21 * btmp[0];
    }
    scale = 1.0;
    if ((2.0 * smlnum) * ::fabs(btmp[1]) > ::fabs(u22) ||
        (2.0 * smlnum) * ::fabs(btmp[0]) > ::fabs(u11)) {
      scale = 0.5 / detail::maxsd(::fabs(btmp[0]), ::fabs(btmp[1]));
      btmp[0] = btmp[0] * scale;
      btmp[1] = btmp[1] * scale;
    }
    double x2[2];
    x2[1] = btmp[1] / u22;
    x2[0] = btmp[0] / u11 - (u12 / u11) * x2[1];
    if (xswap) {
      const double temp = x2[1];
      x2[1] = x2[0];
      x2[0] = temp;
    }
    X(1, 1) = x2[0];
    if (n1 == 1) {
      X(1, 2) = x2[1];
      xnorm = ::fabs(X(1, 1)) + ::fabs(X(1, 2));
    } else {
      X(2, 1) = x2[1];
      xnorm = detail::maxsd(::fabs(X(1, 1)), ::fabs(X(2, 1)));
    }
    return;
  }

  // -------------------------------------------------------------------------
  // 2 by 2: op(TL)*X + ISGN*X*op(TR) = B, solved as a 4 by 4 system with
  // complete pivoting (dlasy2.f:366-475).
  // -------------------------------------------------------------------------
  // dlasy2.f:366-370. The two MAX statements are compiled as one tree.
  double smin = detail::maxsd(
      detail::maxsd(detail::maxsd(::fabs(TR(1, 1)), ::fabs(TR(2, 1))),
                    detail::maxsd(::fabs(TL(2, 1)), ::fabs(TL(1, 1)))),
      detail::maxsd(detail::maxsd(::fabs(TR(2, 2)), ::fabs(TR(1, 2))),
                    detail::maxsd(::fabs(TL(1, 2)), ::fabs(TL(2, 2)))));
  smin = detail::maxsd(eps * smin, smlnum);
  btmp[0] = 0.0;
  double t16[16];
  const Mat T16{t16, 4};
  dcopy(16, btmp, 0, t16, 1);                      // dlasy2.f:372  zero T16
  T16(1, 1) = TL(1, 1) + sgn * TR(1, 1);
  T16(2, 2) = TL(2, 2) + sgn * TR(1, 1);
  T16(3, 3) = TL(1, 1) + sgn * TR(2, 2);
  T16(4, 4) = TL(2, 2) + sgn * TR(2, 2);
  if (ltranl) {
    T16(1, 2) = TL(2, 1);
    T16(2, 1) = TL(1, 2);
    T16(3, 4) = TL(2, 1);
    T16(4, 3) = TL(1, 2);
  } else {
    T16(1, 2) = TL(1, 2);
    T16(2, 1) = TL(2, 1);
    T16(3, 4) = TL(1, 2);
    T16(4, 3) = TL(2, 1);
  }
  if (ltranr) {
    T16(1, 3) = sgn * TR(1, 2);
    T16(2, 4) = sgn * TR(1, 2);
    T16(3, 1) = sgn * TR(2, 1);
    T16(4, 2) = sgn * TR(2, 1);
  } else {
    T16(1, 3) = sgn * TR(2, 1);
    T16(2, 4) = sgn * TR(2, 1);
    T16(3, 1) = sgn * TR(1, 2);
    T16(4, 2) = sgn * TR(1, 2);
  }
  btmp[0] = B(1, 1);
  btmp[1] = B(2, 1);
  btmp[2] = B(1, 2);
  btmp[3] = B(2, 2);

  // Elimination (DO 100). ipsv/jpsv live outside the loop as in the Fortran: if
  // every candidate is NaN no `>=` holds and the previous pivot position stays.
  // At i = 1 the four structural zeros of T16 always set them.
  int jpiv[4];
  int ipsv = 1, jpsv = 1;
  for (int i = 1; i <= 3; ++i) {
    double xmax = 0.0;
    for (int ip = i; ip <= 4; ++ip) {
      for (int jp = i; jp <= 4; ++jp) {
        if (::fabs(T16(ip, jp)) >= xmax) {         // >=: the LAST maximum wins
          xmax = ::fabs(T16(ip, jp));
          ipsv = ip;
          jpsv = jp;
        }
      }
    }
    if (ipsv != i) {
      dswap(4, &T16(ipsv, 1), 4, &T16(i, 1), 4);
      const double temp = btmp[i - 1];
      btmp[i - 1] = btmp[ipsv - 1];
      btmp[ipsv - 1] = temp;
    }
    if (jpsv != i) dswap(4, &T16(1, jpsv), 1, &T16(1, i), 1);
    jpiv[i - 1] = jpsv;
    if (::fabs(T16(i, i)) < smin) {
      info = 1;
      T16(i, i) = smin;
    }
    for (int j = i + 1; j <= 4; ++j) {
      T16(j, i) = T16(j, i) / T16(i, i);
      btmp[j - 1] = btmp[j - 1] - T16(j, i) * btmp[i - 1];
      for (int k = i + 1; k <= 4; ++k) T16(j, k) = T16(j, k) - T16(j, i) * T16(i, k);
    }
  }
  if (::fabs(T16(4, 4)) < smin) {
    info = 1;
    T16(4, 4) = smin;
  }
  scale = 1.0;
  if ((8.0 * smlnum) * ::fabs(btmp[0]) > ::fabs(T16(1, 1)) ||
      (8.0 * smlnum) * ::fabs(btmp[1]) > ::fabs(T16(2, 2)) ||
      (8.0 * smlnum) * ::fabs(btmp[2]) > ::fabs(T16(3, 3)) ||
      (8.0 * smlnum) * ::fabs(btmp[3]) > ::fabs(T16(4, 4))) {
    scale = (1.0 / 8.0) /                          // dlasy2.f:447-448
            detail::maxsd(detail::maxsd(::fabs(btmp[3]), ::fabs(btmp[1])),
                          detail::maxsd(::fabs(btmp[2]), ::fabs(btmp[0])));
    btmp[0] = btmp[0] * scale;
    btmp[1] = btmp[1] * scale;
    btmp[2] = btmp[2] * scale;
    btmp[3] = btmp[3] * scale;
  }
  for (int i = 1; i <= 4; ++i) {                   // back substitution, DO 120
    const int k = 5 - i;
    const double temp = 1.0 / T16(k, k);
    tmp[k - 1] = btmp[k - 1] * temp;
    for (int j = k + 1; j <= 4; ++j) {
      tmp[k - 1] = tmp[k - 1] - (temp * T16(k, j)) * tmp[j - 1];
    }
  }
  for (int i = 1; i <= 3; ++i) {                   // undo column pivoting, DO 130
    if (jpiv[4 - i - 1] != 4 - i) {
      const double temp = tmp[4 - i - 1];
      tmp[4 - i - 1] = tmp[jpiv[4 - i - 1] - 1];
      tmp[jpiv[4 - i - 1] - 1] = temp;
    }
  }
  X(1, 1) = tmp[0];
  X(2, 1) = tmp[1];
  X(1, 2) = tmp[2];
  X(2, 2) = tmp[3];
  // dlasy2.f:473-474 (second row sum first, as compiled).
  xnorm = detail::maxsd(::fabs(tmp[1]) + ::fabs(tmp[3]), ::fabs(tmp[0]) + ::fabs(tmp[2]));
}

}  // namespace lapack_cpp
