#pragma once
// DLACPY and DLASET, ported line by line from SRC/dlacpy.f and SRC/dlaset.f
// (LAPACK 3.12.1). Used by the multishift QR path (DLAEXC, DLAQR3, DLAQR5).
//
// Device rules (docs/porting-notes.md): no std::, no allocation, no recursion.
#include <cstddef>

#include "config.hpp"

namespace lapack_cpp {

// B := A, all of it, or only the upper ('U') or lower ('L') trapezoid.
// Fortran: SRC/dlacpy.f:130-148.
LAPACK_CPP_FN void dlacpy(char uplo, int m, int n, const double* a, int lda, double* b,
                          int ldb) {
  const auto A = [&](int i, int j) -> double {
    return a[(i - 1) + static_cast<std::ptrdiff_t>(j - 1) * lda];
  };
  const Mat B{b, ldb};
  if (lsame(uplo, 'U')) {                          // dlacpy.f:130-135
    for (int j = 1; j <= n; ++j)
      for (int i = 1; i <= imin(j, m); ++i) B(i, j) = A(i, j);
  } else if (lsame(uplo, 'L')) {                   // dlacpy.f:136-141
    for (int j = 1; j <= n; ++j)
      for (int i = j; i <= m; ++i) B(i, j) = A(i, j);
  } else {                                         // dlacpy.f:142-147
    for (int j = 1; j <= n; ++j)
      for (int i = 1; i <= m; ++i) B(i, j) = A(i, j);
  }
}

// Off-diagonal entries := alpha, diagonal := beta, over the whole matrix or
// the strictly upper ('U') or strictly lower ('L') part plus the diagonal.
// Fortran: SRC/dlaset.f:138-175.
LAPACK_CPP_FN void dlaset(char uplo, int m, int n, double alpha, double beta, double* a,
                          int lda) {
  const Mat A{a, lda};
  if (lsame(uplo, 'U')) {                          // dlaset.f:138-147
    for (int j = 2; j <= n; ++j)
      for (int i = 1; i <= imin(j - 1, m); ++i) A(i, j) = alpha;
  } else if (lsame(uplo, 'L')) {                   // dlaset.f:149-158
    for (int j = 1; j <= imin(m, n); ++j)
      for (int i = j + 1; i <= m; ++i) A(i, j) = alpha;
  } else {                                         // dlaset.f:160-169
    for (int j = 1; j <= n; ++j)
      for (int i = 1; i <= m; ++i) A(i, j) = alpha;
  }
  for (int i = 1; i <= imin(m, n); ++i) A(i, i) = beta;  // dlaset.f:173-175
}

}  // namespace lapack_cpp
