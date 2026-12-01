#pragma once
// DLARTG: generate a plane rotation, ported line by line from SRC/dlartg.f90
// and the constants of SRC/la_constants.f90 (LAPACK 3.12.1). Bit-for-bit with
// the Fortran. Used by DLAEXC.
//
// Device rules (docs/porting-notes.md): no std::, only ::sqrt/::fabs/::copysign.
#include "config.hpp"

namespace lapack_cpp {

// ---------------------------------------------------------------------------
// dlartg: [c s; -s c] * [f; g] = [r; 0] with c >= 0 and r = sign(f)*||(f,g)||
//
// Fortran: SRC/dlartg.f90:113-174 (3.12.1); the scaled algorithm of [And17].
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dlartg(double f, double g, double& c, double& s, double& r) {
  // la_constants.f90: dsafmin = 2^max(-1022, -1023) = 2^-1022 and
  // dsafmax = 1/dsafmin = 2^1022.
  constexpr double safmin = 0x1p-1022;
  constexpr double safmax = 0x1p1022;
  // dlartg.f90: rtmin = sqrt(safmin), rtmax = sqrt(safmax/2). sqrt(2^-1022) is
  // exactly 2^-511. sqrt(2^1021) is irrational; IEEE sqrt rounds it correctly,
  // which is the value gfortran folds the expression to.
  constexpr double rtmin = 0x1p-511;
  const double rtmax = ::sqrt(safmax / 2.0);

  const double f1 = ::fabs(f);
  const double g1 = ::fabs(g);
  if (g == 0.0) {
    c = 1.0;
    s = 0.0;
    r = f;
  } else if (f == 0.0) {
    c = 0.0;
    s = fsign(1.0, g);
    r = g1;
  } else if (f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax) {
    const double d = ::sqrt(f * f + g * g);
    c = f1 / d;
    r = fsign(d, f);
    s = g / r;
  } else {
    // u = min(safmax, max(safmin, f1, g1)). The operands are nonnegative, and
    // if f or g is NaN then c, s and r are NaN whatever u is (porting note 17).
    const double u = dmin(safmax, dmax(dmax(safmin, f1), g1));
    const double fs = f / u;
    const double gs = g / u;
    const double d = ::sqrt(fs * fs + gs * gs);
    c = ::fabs(fs) / d;
    r = fsign(d, f);
    s = gs / r;
    r = r * u;
  }
}

}  // namespace lapack_cpp
