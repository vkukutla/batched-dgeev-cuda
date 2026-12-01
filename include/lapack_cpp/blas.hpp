#pragma once
// Reference-BLAS level-1/2 kernels and DLAPY2, ported line by line from the
// Fortran of Reference LAPACK 3.12 so that results match it bit for
// bit (docs/porting-notes.md, notes 1-5).
//
// Conventions shared by every routine here:
//  - column-major, raw pointers, increments > 0 only;
//  - the Fortran argument checks that end in XERBLA are omitted, because
//    device code cannot print or stop; callers pass valid arguments;
//  - the Fortran "unrolled by 4/5/7" clean-up loops perform the same
//    arithmetic in the same order as a plain loop, so one loop is used.
//
// Compile with -ffp-contract=off (porting note 1): a fused multiply-add rounds
// once where the reference rounds twice.
#include "config.hpp"

namespace lapack_cpp {

// ---------------------------------------------------------------------------
// dnrm2: Euclidean norm of a vector, Blue's algorithm, no overflow/underflow
//
// Fortran: BLAS/SRC/dnrm2.f90:126-198 (LAPACK 3.12)
// Refs:    [Blu78] Blue's three accumulators; [And17] the 3.10 rewrite
//
// One left-to-right pass into three accumulators (big / medium / small), so
// the summation order is part of the result (docs: no tree reductions).
// ---------------------------------------------------------------------------
LAPACK_CPP_FN double dnrm2(int n, const double* x, int incx) {
  // dnrm2.f90:104-111  Blue's constants for IEEE double (radix 2,
  // minexponent -1021, maxexponent 1024, digits 53), all exact powers of two.
  constexpr double tsml = 0x1p-511;  // 2^ceiling((-1021-1)/2)
  constexpr double tbig = 0x1p486;   // 2^floor((1024-53+1)/2)
  constexpr double ssml = 0x1p537;   // 2^-floor((-1021-53)/2)
  constexpr double sbig = 0x1p-538;  // 2^-ceiling((1024+53-1)/2)
  constexpr double zero = 0.0, one = 1.0;
  constexpr double maxn = DBL_MAX;   // huge(0d0)

  if (n <= 0) return zero;           // dnrm2.f90:126-127 quick return

  double scl = one;
  double sumsq = zero;

  bool notbig = true;
  double asml = zero, amed = zero, abig = zero;
  int ix = 0;                        // 0-based; the Fortran's IX = 1
  for (int i = 1; i <= n; ++i) {     // dnrm2.f90:146-157
    const double ax = ::fabs(x[ix]);
    if (ax > tbig) {
      const double t = ax * sbig;
      abig = abig + t * t;           // (ax*sbig)**2
      notbig = false;
    } else if (ax < tsml) {
      if (notbig) {                  // small values vanish next to a big one
        const double t = ax * ssml;
        asml = asml + t * t;
      }
    } else {
      amed = amed + ax * ax;
    }
    ix += incx;
  }

  // dnrm2.f90:162-197  combine at most two accumulators.
  if (abig > zero) {
    // The three-way test is the Fortran's: it keeps a NaN or Inf in amed.
    if ((amed > zero) || (amed > maxn) || (amed != amed)) {
      abig = abig + (amed * sbig) * sbig;
    }
    scl = one / sbig;
    sumsq = abig;
  } else if (asml > zero) {
    if ((amed > zero) || (amed > maxn) || (amed != amed)) {
      amed = ::sqrt(amed);
      asml = ::sqrt(asml) / ssml;
      double ymin, ymax;
      if (asml > amed) {
        ymin = amed;
        ymax = asml;
      } else {
        ymin = asml;
        ymax = amed;
      }
      scl = one;
      sumsq = ymax * ymax * (one + (ymin / ymax) * (ymin / ymax));
    } else {
      scl = one / ssml;
      sumsq = asml;
    }
  } else {
    scl = one;                       // every value is mid-range
    sumsq = amed;
  }
  return scl * ::sqrt(sumsq);        // dnrm2.f90:198
}

// ---------------------------------------------------------------------------
// idamax: 1-based index of the first element of maximum absolute value
//
// Fortran: BLAS/SRC/idamax.f:93-123 (LAPACK 3.12)
// Refs:    [LAP12]
//
// Returns 0 if n < 1. Ties keep the first maximum (strict >), and a NaN is
// never greater than anything, so the result is as in the Fortran.
// ---------------------------------------------------------------------------
LAPACK_CPP_FN int idamax(int n, const double* x, int incx) {
  if (n < 1 || incx <= 0) return 0;  // idamax.f:93-94
  int result = 1;
  if (n == 1) return result;
  int ix = 0;
  double dmx = ::fabs(x[ix]);
  ix += incx;
  for (int i = 2; i <= n; ++i) {     // idamax.f:102-107 / 115-120
    if (::fabs(x[ix]) > dmx) {       // strict: keep the first maximum
      result = i;
      dmx = ::fabs(x[ix]);
    }
    ix += incx;
  }
  return result;
}

// ---------------------------------------------------------------------------
// dscal: x := da * x
//
// Fortran: BLAS/SRC/dscal.f:104-136 (LAPACK 3.12)
// Refs:    [LAP12]
//
// Quick return when da == 1 (porting note 4). Multiplying by 1 changes no value,
// but the reference skips it, so a NaN payload in x passes through untouched.
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dscal(int n, double da, double* x, int incx) {
  if (n <= 0 || incx <= 0 || da == 1.0) return;  // dscal.f:104
  int ix = 0;
  for (int i = 0; i < n; ++i) {
    x[ix] = da * x[ix];
    ix += incx;
  }
}

// ---------------------------------------------------------------------------
// dswap: exchange two vectors
//
// Fortran: BLAS/SRC/dswap.f:104-150 (LAPACK 3.12)
// Refs:    [LAP12]
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dswap(int n, double* x, int incx, double* y, int incy) {
  if (n <= 0) return;                // dswap.f:104
  int ix = 0, iy = 0;
  for (int i = 0; i < n; ++i) {
    const double dtemp = x[ix];
    x[ix] = y[iy];
    y[iy] = dtemp;
    ix += incx;
    iy += incy;
  }
}

// ---------------------------------------------------------------------------
// dcopy: y := x
//
// Fortran: BLAS/SRC/dcopy.f:103-143 (LAPACK 3.12)
// Refs:    [LAP12]
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dcopy(int n, const double* x, int incx, double* y, int incy) {
  if (n <= 0) return;                // dcopy.f:103
  int ix = 0, iy = 0;
  for (int i = 0; i < n; ++i) {
    y[iy] = x[ix];
    ix += incx;
    iy += incy;
  }
}

// ---------------------------------------------------------------------------
// daxpy: y := y + da * x
//
// Fortran: BLAS/SRC/daxpy.f:111-149 (LAPACK 3.12)
// Refs:    [LAP12]
//
// Quick return when da == 0 (porting note 4): a NaN or Inf in x must not reach y.
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void daxpy(int n, double da, const double* x, int incx, double* y,
                         int incy) {
  if (n <= 0) return;                // daxpy.f:111
  if (da == 0.0) return;             // daxpy.f:112
  int ix = 0, iy = 0;
  for (int i = 0; i < n; ++i) {
    y[iy] = y[iy] + da * x[ix];
    ix += incx;
    iy += incy;
  }
}

// ---------------------------------------------------------------------------
// drot: apply a plane rotation to two vectors
//
// Fortran: BLAS/SRC/drot.f:112-139 (LAPACK 3.12)
// Refs:    [LAP12]
//
// The temporary holds the new x because y's update needs the old x.
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void drot(int n, double* x, int incx, double* y, int incy, double c,
                        double s) {
  if (n <= 0) return;                // drot.f:112
  int ix = 0, iy = 0;
  for (int i = 0; i < n; ++i) {
    const double dtemp = c * x[ix] + s * y[iy];
    y[iy] = c * y[iy] - s * x[ix];
    x[ix] = dtemp;
    ix += incx;
    iy += incy;
  }
}

// ---------------------------------------------------------------------------
// dgemv: y := alpha * op(A) * x + beta * y, op(A) = A or A^T
//
// Fortran: BLAS/SRC/dgemv.f:196-326 (LAPACK 3.12)
// Refs:    [LAP12]
//
// trans 'N' scatters (axpy form, one pass over A by columns); 'T' and 'C'
// gather (dot form). Each dot product keeps its serial order, which is what
// lets the GPU split the free index only (the free-index rule of the CUDA kernel).
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dgemv(char trans, int m, int n, double alpha, const double* a,
                         int lda, const double* x, int incx, double beta,
                         double* y, int incy) {
  // dgemv.f:216-219 quick return
  if (m == 0 || n == 0 || (alpha == 0.0 && beta == 1.0)) return;

  const bool notrans = lsame(trans, 'N');
  const int leny = notrans ? m : n;  // dgemv.f:221-230

  // dgemv.f:245-272 first form y := beta*y.
  if (beta != 1.0) {
    int iy = 0;
    if (beta == 0.0) {               // stores 0 (never 0*y), so NaN in y is cleared
      for (int i = 0; i < leny; ++i) {
        y[iy] = 0.0;
        iy += incy;
      }
    } else {
      for (int i = 0; i < leny; ++i) {
        y[iy] = beta * y[iy];
        iy += incy;
      }
    }
  }
  if (alpha == 0.0) return;          // dgemv.f:273

  if (notrans) {
    // dgemv.f:274-297 y := alpha*A*x + y
    int jx = 0;
    for (int j = 0; j < n; ++j) {
      const double temp = alpha * x[jx];
      int iy = 0;
      for (int i = 0; i < m; ++i) {
        y[iy] = y[iy] + temp * a[i + static_cast<std::ptrdiff_t>(j) * lda];
        iy += incy;
      }
      jx += incx;
    }
  } else {
    // dgemv.f:298-324 y := alpha*A**T*x + y
    int jy = 0;
    for (int j = 0; j < n; ++j) {
      double temp = 0.0;
      int ix = 0;
      for (int i = 0; i < m; ++i) {
        temp = temp + a[i + static_cast<std::ptrdiff_t>(j) * lda] * x[ix];
        ix += incx;
      }
      y[jy] = y[jy] + alpha * temp;
      jy += incy;
    }
  }
}

// ---------------------------------------------------------------------------
// dger: A := A + alpha * x * y^T
//
// Fortran: BLAS/SRC/dger.f:163-221 (LAPACK 3.12)
// Refs:    [LAP12]
//
// Column j is skipped when y(j) == 0 (porting note 4), so an Inf or NaN in x
// cannot spread into a column whose update is exactly zero.
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dger(int m, int n, double alpha, const double* x, int incx,
                        const double* y, int incy, double* a, int lda) {
  if (m == 0 || n == 0 || alpha == 0.0) return;  // dger.f:182
  int jy = 0;
  for (int j = 0; j < n; ++j) {
    if (y[jy] != 0.0) {              // dger.f:194 / 209
      const double temp = alpha * y[jy];
      int ix = 0;
      for (int i = 0; i < m; ++i) {
        a[i + static_cast<std::ptrdiff_t>(j) * lda] =
            a[i + static_cast<std::ptrdiff_t>(j) * lda] + x[ix] * temp;
        ix += incx;
      }
    }
    jy += incy;
  }
}

// ---------------------------------------------------------------------------
// dlapy2: sqrt(x^2 + y^2) without needless overflow or underflow
//
// Fortran: SRC/dlapy2.f:95-111 (LAPACK 3.12)
// Refs:    [LAP12]
//
// NaN in either argument is returned (y wins if both are NaN, as in the
// Fortran). dmax/dmin take non-negative operands here (porting note 17).
// ---------------------------------------------------------------------------
LAPACK_CPP_FN double dlapy2(double x, double y) {
  const bool x_is_nan = (x != x);    // DISNAN
  const bool y_is_nan = (y != y);
  double result = 0.0;
  if (x_is_nan) result = x;          // dlapy2.f:97
  if (y_is_nan) result = y;          // dlapy2.f:98
  const double hugeval = mach::ovfl; // DLAMCH('Overflow')
  if (!(x_is_nan || y_is_nan)) {
    const double xabs = ::fabs(x);
    const double yabs = ::fabs(y);
    const double w = dmax(xabs, yabs);
    const double z = dmin(xabs, yabs);
    if (z == 0.0 || w > hugeval) {
      result = w;
    } else {
      result = w * ::sqrt(1.0 + (z / w) * (z / w));
    }
  }
  return result;
}

}  // namespace lapack_cpp
