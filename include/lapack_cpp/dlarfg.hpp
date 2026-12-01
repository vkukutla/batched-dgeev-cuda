#pragma once
// DLARFG: generate an elementary Householder reflector, ported line by line
// from SRC/dlarfg.f (LAPACK 3.12). Bit-for-bit with the Fortran.
#include "blas.hpp"
#include "config.hpp"

namespace lapack_cpp {

// ---------------------------------------------------------------------------
// dlarfg: H = I - tau*[1; v]*[1; v]^T with H*[alpha; x] = [beta; 0]
//
// Fortran: SRC/dlarfg.f:140-186 (LAPACK 3.12)
// Refs:    [Hou58] Householder reflectors; [GVL13] §5.1
//
// On exit alpha holds beta and x holds v(2:n); the implicit v(1) = 1 is
// never stored (DGEHD2 keeps beta there instead).
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dlarfg(int n, double& alpha, double* x, int incx, double& tau) {
  if (n <= 1) {                      // dlarfg.f:140
    tau = 0.0;
    return;
  }

  double xnorm = dnrm2(n - 1, x, incx);  // dlarfg.f:145

  if (xnorm == 0.0) {                // dlarfg.f:147  H = I
    tau = 0.0;
  } else {
    // dlarfg.f:156  general case. fsign keeps the sign of -0.0 (porting note 5).
    double beta = -fsign(dlapy2(alpha, xnorm), alpha);
    // porting note 2: SAFMIN divides by DLAMCH('E') = 2^-53, not 'P' = 2^-52.
    const double safmin = mach::sfmin / mach::eps;  // dlarfg.f:157
    int knt = 0;
    if (::fabs(beta) < safmin) {     // dlarfg.f:159
      // dlarfg.f:163-170  xnorm and beta may be inaccurate: scale x up by an
      // exact power of two and retry, at most 20 times.
      const double rsafmn = 1.0 / safmin;
      do {
        knt = knt + 1;
        dscal(n - 1, rsafmn, x, incx);
        beta = beta * rsafmn;
        alpha = alpha * rsafmn;
      } while ((::fabs(beta) < safmin) && (knt < 20));
      // dlarfg.f:174-175  new beta is at most 1, at least safmin
      xnorm = dnrm2(n - 1, x, incx);
      beta = -fsign(dlapy2(alpha, xnorm), alpha);
    }
    tau = (beta - alpha) / beta;                    // dlarfg.f:177
    // Reciprocal first, then scale: x*(1/(alpha-beta)) differs from
    // x/(alpha-beta) in the last bit, so keep the Fortran's form.
    dscal(n - 1, 1.0 / (alpha - beta), x, incx);    // dlarfg.f:178
    // dlarfg.f:182-184  if alpha is subnormal it may lose relative accuracy
    for (int j = 1; j <= knt; ++j) {
      beta = beta * safmin;
    }
    alpha = beta;                                   // dlarfg.f:185
  }
}

}  // namespace lapack_cpp
