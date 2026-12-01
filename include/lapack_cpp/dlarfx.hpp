#pragma once
// DLARFX, orders 1 to 3 only, ported line by line from SRC/dlarfx.f
// (LAPACK 3.12.1). Bit-for-bit with the Fortran for those orders.
//
// NOT PORTED: reflectors of order 4 to 10 (the other unrolled blocks) and the
// general case that calls DLARF (order > 10). The order is m for side 'L' and
// n for side 'R'. For an order outside 1..3 this routine does nothing: C is
// left unchanged. That differs from the Fortran for every order >= 4 with
// tau != 0, so callers must not use it there. DLAEXC, the only caller here,
// always applies reflectors of order 3. (Order <= 0 is a no-op in the Fortran
// too.)
//
// Device rules (docs/porting-notes.md): no std::, no allocation, no recursion.
#include "config.hpp"

namespace lapack_cpp {

// ---------------------------------------------------------------------------
// dlarfx: C := H*C (side 'L') or C*H (otherwise), H = I - tau*v*v^T
//
// Fortran: SRC/dlarfx.f:154-205 (left), :433-471 (right). v is stored in full
// (v(1) is read, not implied). work is not referenced for orders 1 to 3.
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dlarfx(char side, int m, int n, const double* v, double tau, double* c,
                          int ldc, double* work) {
  (void)work;                                      // only DLARF would use it
  if (tau == 0.0) return;                          // dlarfx.f:154
  const Mat C{c, ldc};

  if (lsame(side, 'L')) {                          // dlarfx.f:156  H * C
    if (m == 1) {                                  // dlarfx.f:171-174
      const double t1 = 1.0 - tau * v[0] * v[0];
      for (int j = 1; j <= n; ++j) C(1, j) = t1 * C(1, j);
    } else if (m == 2) {                           // dlarfx.f:180-188
      const double v1 = v[0];
      const double t1 = tau * v1;
      const double v2 = v[1];
      const double t2 = tau * v2;
      for (int j = 1; j <= n; ++j) {
        const double sum = v1 * C(1, j) + v2 * C(2, j);
        C(1, j) = C(1, j) - sum * t1;
        C(2, j) = C(2, j) - sum * t2;
      }
    } else if (m == 3) {                           // dlarfx.f:194-205
      const double v1 = v[0];
      const double t1 = tau * v1;
      const double v2 = v[1];
      const double t2 = tau * v2;
      const double v3 = v[2];
      const double t3 = tau * v3;
      for (int j = 1; j <= n; ++j) {
        const double sum = v1 * C(1, j) + v2 * C(2, j) + v3 * C(3, j);
        C(1, j) = C(1, j) - sum * t1;
        C(2, j) = C(2, j) - sum * t2;
        C(3, j) = C(3, j) - sum * t3;
      }
    }
  } else {                                         // dlarfx.f:422  C * H
    if (n == 1) {                                  // dlarfx.f:437-440
      const double t1 = 1.0 - tau * v[0] * v[0];
      for (int j = 1; j <= m; ++j) C(j, 1) = t1 * C(j, 1);
    } else if (n == 2) {                           // dlarfx.f:446-454
      const double v1 = v[0];
      const double t1 = tau * v1;
      const double v2 = v[1];
      const double t2 = tau * v2;
      for (int j = 1; j <= m; ++j) {
        const double sum = v1 * C(j, 1) + v2 * C(j, 2);
        C(j, 1) = C(j, 1) - sum * t1;
        C(j, 2) = C(j, 2) - sum * t2;
      }
    } else if (n == 3) {                           // dlarfx.f:460-471
      const double v1 = v[0];
      const double t1 = tau * v1;
      const double v2 = v[1];
      const double t2 = tau * v2;
      const double v3 = v[2];
      const double t3 = tau * v3;
      for (int j = 1; j <= m; ++j) {
        const double sum = v1 * C(j, 1) + v2 * C(j, 2) + v3 * C(j, 3);
        C(j, 1) = C(j, 1) - sum * t1;
        C(j, 2) = C(j, 2) - sum * t2;
        C(j, 3) = C(j, 3) - sum * t3;
      }
    }
  }
}

}  // namespace lapack_cpp
