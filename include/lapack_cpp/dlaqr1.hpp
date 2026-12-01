#pragma once
// DLAQR1, ported line by line from SRC/dlaqr1.f (LAPACK 3.12.1). Used by DLAQR5
// to start a double-shift bulge.
//
// Sets v to a scalar multiple of the first column of
//   (H - (sr1 + i*si1)*I) * (H - (sr2 + i*si2)*I)
// for the leading 2x2 or 3x3 block of H, scaled to avoid overflow and most
// underflow. The shifts are two reals or a complex conjugate pair. Any n other
// than 2 or 3 returns without reading h or writing v.
//
// Device rules (docs/porting-notes.md): no std::, only ::fabs. Compile with
// -ffp-contract=off (porting note 1). Operation order and parentheses are the
// Fortran's.
//
// Refs:    [BBM02]
#include <cstddef>

#include "config.hpp"

namespace lapack_cpp {

LAPACK_CPP_FN void dlaqr1(int n, const double* h, int ldh, double sr1, double si1,
                          double sr2, double si2, double* v) {
  constexpr double zero = 0.0;
  const auto H = [&](int i, int j) -> double {
    return h[(i - 1) + static_cast<std::ptrdiff_t>(j - 1) * ldh];
  };

  if (n != 2 && n != 3) return;                  // dlaqr1.f:147-149

  if (n == 2) {                                  // dlaqr1.f:151
    const double s = ::fabs(H(1, 1) - sr2) + ::fabs(si2) + ::fabs(H(2, 1));  // dlaqr1.f:152
    if (s == zero) {                             // dlaqr1.f:153-155
      v[0] = zero;
      v[1] = zero;
    } else {
      const double h21s = H(2, 1) / s;           // dlaqr1.f:157
      v[0] = h21s * H(1, 2) + (H(1, 1) - sr1) * ((H(1, 1) - sr2) / s) -
             si1 * (si2 / s);                    // dlaqr1.f:158-159
      v[1] = h21s * (H(1, 1) + H(2, 2) - sr1 - sr2);                         // dlaqr1.f:160
    }
  } else {
    const double s = ::fabs(H(1, 1) - sr2) + ::fabs(si2) + ::fabs(H(2, 1)) +
                     ::fabs(H(3, 1));            // dlaqr1.f:163-164
    if (s == zero) {                             // dlaqr1.f:165-168
      v[0] = zero;
      v[1] = zero;
      v[2] = zero;
    } else {
      const double h21s = H(2, 1) / s;           // dlaqr1.f:170
      const double h31s = H(3, 1) / s;           // dlaqr1.f:171
      v[0] = (H(1, 1) - sr1) * ((H(1, 1) - sr2) / s) - si1 * (si2 / s) +
             H(1, 2) * h21s + H(1, 3) * h31s;    // dlaqr1.f:172-173
      v[1] = h21s * (H(1, 1) + H(2, 2) - sr1 - sr2) + H(2, 3) * h31s;        // dlaqr1.f:174-175
      v[2] = h31s * (H(1, 1) + H(3, 3) - sr1 - sr2) + h21s * H(3, 2);        // dlaqr1.f:176-177
    }
  }
}

}  // namespace lapack_cpp
