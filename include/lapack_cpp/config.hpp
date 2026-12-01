#pragma once
#include <cfloat>
#include <cmath>
#include <cstddef>

// Build guards (porting note 1). Bit identity with reference LAPACK needs IEEE
// arithmetic without reassociation, contraction or flush to zero. The options
// that break it and announce themselves with a predefined macro are refused:
//   __FAST_MATH__          GCC/Clang -ffast-math (and -Ofast)
//   __FINITE_MATH_ONLY__   GCC/Clang -ffinite-math-only: the NaN tests of the
//                          driver (deviation 4) and of DLANGE fold to false
//   _M_FP_FAST             MSVC /fp:fast
//   _M_FP_CONTRACT         MSVC /fp:contract
// -ffp-contract=fast (GCC's default), Clang's default -ffp-contract=on and
// nvcc --fmad=true define nothing; check_bit_identical_build() (selftest.hpp)
// catches them at run time. nvcc --use_fast_math, -ftz, -prec-div and
// -prec-sqrt define nothing either (CUDA 13.4, checked with nvcc --dryrun).
// Define LAPACK_CPP_ALLOW_INEXACT to build anyway (results then differ from
// reference LAPACK in the last bits, or worse).
#if !defined(LAPACK_CPP_ALLOW_INEXACT)
#if defined(__FAST_MATH__)
#error "lapack_cpp: compiled with -ffast-math; bit identity with LAPACK needs IEEE arithmetic (define LAPACK_CPP_ALLOW_INEXACT to build anyway)"
#elif defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "lapack_cpp: compiled with -ffinite-math-only; the NaN checks would be removed (define LAPACK_CPP_ALLOW_INEXACT to build anyway)"
#endif
#if defined(_M_FP_FAST) || defined(_M_FP_CONTRACT)
#error "lapack_cpp: compiled with /fp:fast or /fp:contract; use /fp:strict or /fp:precise (define LAPACK_CPP_ALLOW_INEXACT to build anyway)"
#endif
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LAPACK_CPP_HD __host__ __device__
#else
#define LAPACK_CPP_HD
#endif
#define LAPACK_CPP_FN LAPACK_CPP_HD inline

namespace lapack_cpp {

// 1-based column-major view so ports read like the Fortran: A(i,j) == A(I,J).
struct Mat {
  double* p;
  int ld;
  LAPACK_CPP_HD double& operator()(int i, int j) const {
    return p[(i - 1) + static_cast<std::ptrdiff_t>(j - 1) * ld];
  }
};

// DLAMCH values (INSTALL/dlamch.f assumes rounding).
namespace mach {
constexpr double eps   = DBL_EPSILON * 0.5;  // DLAMCH('E') = 2^-53
constexpr double prec  = DBL_EPSILON;        // DLAMCH('P') = 2^-52
constexpr double sfmin = DBL_MIN;            // DLAMCH('S') = 2^-1022
constexpr double ovfl  = DBL_MAX;            // DLAMCH('O')
constexpr double base  = 2.0;                // DLAMCH('B')
}  // namespace mach

// Fortran SIGN(A,B); gfortran honours the sign of -0.0, as copysign does.
LAPACK_CPP_FN double fsign(double a, double b) { return ::copysign(::fabs(a), b); }
LAPACK_CPP_FN double dmax(double a, double b) { return a >= b ? a : b; }
LAPACK_CPP_FN double dmin(double a, double b) { return a <= b ? a : b; }
LAPACK_CPP_FN int imax(int a, int b) { return a >= b ? a : b; }
LAPACK_CPP_FN int imin(int a, int b) { return a <= b ? a : b; }
// LSAME: case-insensitive single-character option compare.
LAPACK_CPP_FN bool lsame(char a, char b) {
  return (a | 0x20) == (b | 0x20);
}

}  // namespace lapack_cpp
