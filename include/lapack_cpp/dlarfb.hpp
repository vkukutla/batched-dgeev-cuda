#pragma once
// DLARFB: apply a block reflector H = I - V*T*V**T, or its transpose, ported
// line by line from SRC/dlarfb.f (LAPACK 3.12.1). The results are bit for bit
// those of the Fortran, the workspace included.
//
// Ported: DIRECT = 'F', STOREV = 'C' (QR storage) with SIDE 'L' or 'R' and TRANS
// 'N' or 'T', in either case:
//   side 'L': C := H*C ('N') or H**T*C ('T')   used by DORMQR; ('L','T') also
//                                              by blocked DGEHRD
//   side 'R': C := C*H ('N') or C*H**T ('T')   used by DORMQR
// The function returns true when it did what DLARFB does (including the quick
// return m <= 0 or n <= 0). For every other option combination (direct 'B',
// storev 'R', or a side/trans outside the ones above) it returns false and reads
// and writes nothing; no other variant is substituted. Callers must not ignore a
// false.
//
// q is the order of H: m for side 'L', n for side 'R'; p is the other dimension
// of C. v is ldv x k with ldv >= max(1,q); only the entries below its diagonal
// are read. t is ldt x k, ldt >= k; only its diagonal and upper triangle are
// read. c is m x n, work is ldwork x k with ldwork >= max(1,p). As in the
// Fortran no argument is checked; 0 <= k <= q is required.
//
// Device rules (docs/porting-notes.md): no std::, no allocation, no recursion.
// Compile with -ffp-contract=off (porting note 1).
//
// Refs:    [LAP12]; [GVL13] §5.1
#include <cstddef>

#include "blas.hpp"   // dcopy
#include "blas3.hpp"  // dgemm, dtrmm
#include "config.hpp"

namespace lapack_cpp {

// ---------------------------------------------------------------------------
// dlarfb: C := op(H)*C (side 'L') or C*op(H) (side 'R')
//
// Fortran: SRC/dlarfb.f:232-362 (the STOREV = 'C', DIRECT = 'F' paths)
// ---------------------------------------------------------------------------
LAPACK_CPP_FN bool dlarfb(char side, char trans, char direct, char storev, int m, int n, int k,
                          const double* v, int ldv, const double* t, int ldt, double* c, int ldc,
                          double* work, int ldwork) {
  constexpr double one = 1.0;                            // dlarfb.f:215

  const bool left = lsame(side, 'L');
  if ((!left && !lsame(side, 'R')) || (!lsame(trans, 'N') && !lsame(trans, 'T')) ||
      !lsame(direct, 'F') || !lsame(storev, 'C')) {
    return false;                                        // not ported
  }

  if (m <= 0 || n <= 0) return true;                     // dlarfb.f:232-233

  const char transt = lsame(trans, 'N') ? 'T' : 'N';     // dlarfb.f:235-239

  const std::ptrdiff_t ld_c = ldc, ld_w = ldwork;

  if (left) {
    // C := op(H)*C. W := C**T*V = C1**T*V1 + C2**T*V2, in work (n x k).
    for (int j = 1; j <= k; ++j) {                       // dlarfb.f:258-260  W := C1**T
      dcopy(n, c + (j - 1), ldc, work + (j - 1) * ld_w, 1);
    }
    dtrmm('R', 'L', 'N', 'U', n, k, one, v, ldv, work, ldwork);        // dlarfb.f:264-266
    if (m > k) {                                         // dlarfb.f:267-274  W := W + C2**T*V2
      dgemm('T', 'N', n, k, m - k, one, c + k, ldc, v + k, ldv, one, work, ldwork);
    }

    dtrmm('R', 'U', transt, 'N', n, k, one, t, ldt, work, ldwork);     // dlarfb.f:278-280

    // C := C - V*W**T
    if (m > k) {                                         // dlarfb.f:284-291  C2 := C2 - V2*W**T
      dgemm('N', 'T', m - k, n, k, -one, v + k, ldv, work, ldwork, one, c + k, ldc);
    }
    dtrmm('R', 'L', 'T', 'U', n, k, one, v, ldv, work, ldwork);        // dlarfb.f:295-297  W := W*V1**T
    for (int j = 1; j <= k; ++j) {                       // dlarfb.f:301-305  C1 := C1 - W**T
      for (int i = 1; i <= n; ++i) {
        c[(j - 1) + (i - 1) * ld_c] = c[(j - 1) + (i - 1) * ld_c] - work[(i - 1) + (j - 1) * ld_w];
      }
    }
  } else {
    // C := C*op(H). W := C*V = C1*V1 + C2*V2, in work (m x k).
    for (int j = 1; j <= k; ++j) {                       // dlarfb.f:315-317  W := C1
      dcopy(m, c + (j - 1) * ld_c, 1, work + (j - 1) * ld_w, 1);
    }
    dtrmm('R', 'L', 'N', 'U', m, k, one, v, ldv, work, ldwork);        // dlarfb.f:321-323
    if (n > k) {                                         // dlarfb.f:324-332  W := W + C2*V2
      dgemm('N', 'N', m, k, n - k, one, c + k * ld_c, ldc, v + k, ldv, one, work, ldwork);
    }

    dtrmm('R', 'U', trans, 'N', m, k, one, t, ldt, work, ldwork);      // dlarfb.f:336-337  W := W*op(T)

    // C := C - W*V**T
    if (n > k) {                                         // dlarfb.f:341-348  C2 := C2 - W*V2**T
      dgemm('N', 'T', m, n - k, k, -one, work, ldwork, v + k, ldv, one, c + k * ld_c, ldc);
    }
    dtrmm('R', 'L', 'T', 'U', m, k, one, v, ldv, work, ldwork);        // dlarfb.f:352-354  W := W*V1**T
    for (int j = 1; j <= k; ++j) {                       // dlarfb.f:358-362  C1 := C1 - W
      for (int i = 1; i <= m; ++i) {
        c[(i - 1) + (j - 1) * ld_c] = c[(i - 1) + (j - 1) * ld_c] - work[(i - 1) + (j - 1) * ld_w];
      }
    }
  }
  return true;
}

}  // namespace lapack_cpp
