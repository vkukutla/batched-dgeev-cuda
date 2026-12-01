#pragma once
// DLANGE('M'), used by the DGEEV driver and by DLAEXC.
#include <cstddef>

#include "config.hpp"

namespace lapack_cpp {

// ---------------------------------------------------------------------------
// dlange_max: largest absolute entry of an m x n matrix (DLANGE, NORM = 'M')
//
// Fortran: SRC/dlange.f:150-160 (LAPACK 3.12)
// Refs:    [LAP12] reference LAPACK 3.12
//
// Used by the driver for ANRM. NaN propagates (dlange.f:158), which the
// driver relies on to reject non-finite input (deviation 4).
// ---------------------------------------------------------------------------
LAPACK_CPP_FN double dlange_max(int m, int n, const double* a, int lda) {
  if (imin(m, n) == 0) return 0.0;          // dlange.f:148-149 empty matrix

  double value = 0.0;                       // dlange.f:154
  for (int j = 1; j <= n; ++j) {            // dlange.f:155
    for (int i = 1; i <= m; ++i) {          // dlange.f:156
      const double temp = ::fabs(a[(i - 1) + static_cast<std::ptrdiff_t>(j - 1) * lda]);
      // dlange.f:158  DISNAN(TEMP) is TEMP.NE.TEMP. The OR matters: once VALUE
      // is NaN, `value < temp` is false for every later entry, so only a
      // NaN entry can replace it. A NaN therefore sticks.
      if (value < temp || temp != temp) value = temp;
    }
  }
  return value;
}

}  // namespace lapack_cpp
