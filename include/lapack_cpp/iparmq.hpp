#pragma once
// The DHSEQR/DLAQR* tuning values of IPARMQ, ported from SRC/iparmq.f
// (LAPACK 3.12.1). ILAENV(ISPEC, ...) with ISPEC = 12..16 only forwards to
// IPARMQ (ilaenv.f:740-745), so these are also what ILAENV returns.
//
// Every value depends on NH = IHI-ILO+1 only (iparmq.f:265), the order of the
// active block, never on N itself. In ILAENV's argument list IHI is N3 and ILO
// is N2. The callers clamp what they get (dlaqr0.f:368-415); those clamps are
// not applied here.
//
// Device rules (docs/porting-notes.md): no log. The one logarithm of IPARMQ is
// replaced by a chain of comparisons (see iparmq_nsr).
//
// Refs:    [Bye07]
#include "config.hpp"

namespace lapack_cpp {

// ISPEC = 12 (INMIN): above this order DHSEQR uses DLAQR0. iparmq.f:246, 282-289.
constexpr int kHqrNmin = 75;
// ISPEC = 14 (INIBL): the "nibble" crossover. iparmq.f:247, 291-297.
constexpr int kHqrNibble = 14;

// ISPEC = 15 (ISHFTS): number of simultaneous shifts, even and >= 2.
// Fortran: SRC/iparmq.f:265-279, 299-303.
LAPACK_CPP_FN int iparmq_nsr(int nh) {
  int ns = 2;                                    // iparmq.f:266
  if (nh >= 30) ns = 4;                          // iparmq.f:267-268
  if (nh >= 60) ns = 10;                         // iparmq.f:269-270
  if (nh >= 150) {                               // iparmq.f:271-272
    // NINT(LOG(REAL(NH))/LOG(TWO)), evaluated in SINGLE precision, is the
    // rounded base-2 logarithm. It steps up where log2(NH) passes a half
    // integer: 2^7.5 = 181.02 and 2^8.5 = 362.04, so 181 -> 7, 182 -> 8,
    // 362 -> 8, 363 -> 9. Both neighbours of each step are more than 1e-4
    // from the half integer, far above single-precision error. Only
    // 150 <= NH < 590 matters: from 590 on, iparmq.f:273-278 overwrite NS.
    const int log2nh = nh <= 181 ? 7 : (nh <= 362 ? 8 : 9);
    ns = imax(10, nh / log2nh);
  }
  if (nh >= 590) ns = 64;                        // iparmq.f:273-274
  if (nh >= 3000) ns = 128;                      // iparmq.f:275-276
  if (nh >= 6000) ns = 256;                      // iparmq.f:277-278
  return imax(2, ns - ns % 2);                   // iparmq.f:279
}

// ISPEC = 13 (INWIN): size of the deflation window.
// Fortran: SRC/iparmq.f:305-313 (KNWSWP = 500, iparmq.f:247).
LAPACK_CPP_FN int iparmq_nwr(int nh) {
  constexpr int knwswp = 500;
  const int ns = iparmq_nsr(nh);
  if (nh <= knwswp) return ns;
  return 3 * ns / 2;
}

// ISPEC = 16 (IACC22) for the names DHSEQR, DLAQR0, DLAQR3, DLAQR4 and DLAQR5.
// Fortran: SRC/iparmq.f:327, 385-390 (KACMIN = K22MIN = 14, iparmq.f:246).
// With the two thresholds equal, the result is 0 or 2, never 1. Other names
// (DGGHRD, DGGHD3, *EXC) follow other rules and are not covered.
LAPACK_CPP_FN int iparmq_kacc22(int nh) {
  constexpr int kacmin = 14, k22min = 14;
  const int ns = iparmq_nsr(nh);
  int result = 0;                                // iparmq.f:327
  if (ns >= kacmin) result = 1;                  // iparmq.f:387-388
  if (ns >= k22min) result = 2;                  // iparmq.f:389-390
  return result;
}

}  // namespace lapack_cpp
