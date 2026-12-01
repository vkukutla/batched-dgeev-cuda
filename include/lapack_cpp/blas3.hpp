#pragma once
// DGEMM, DTRMM and DTRMV, ported line by line from the Reference BLAS of
// LAPACK 3.12.1 (BLAS/SRC/dgemm.f, dtrmm.f, dtrmv.f) so that results match it
// bit for bit: the same loop order, summation order, parentheses, zero-scalar
// skips and quick returns. Indices i, j, k, l are the Fortran's 1-based ones.
//
// Where the reference calls XERBLA (an invalid argument) these routines return
// without touching anything; there is nothing to report to from device code.
//
// The output array must not overlap the inputs (as in Fortran).
//
// Compile with -ffp-contract=off (porting note 1).
// Device rules (docs/porting-notes.md): no std::, no allocation, no recursion.
#include <cstddef>

#include "config.hpp"

namespace lapack_cpp {

// ---------------------------------------------------------------------------
// dgemm: C := alpha*op(A)*op(B) + beta*C, op(X) = X or X^T ('C' means 'T')
//
// Fortran: BLAS/SRC/dgemm.f:228-376
//
// There is no skip on a zero element of B. With beta == 0, C is never read.
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dgemm(char transa, char transb, int m, int n, int k, double alpha,
                         const double* a, int lda, const double* b, int ldb, double beta,
                         double* c, int ldc) {
  constexpr double one = 1.0, zero = 0.0;                    // dgemm.f:221

  const bool nota = lsame(transa, 'N');                      // dgemm.f:228-239
  const bool notb = lsame(transb, 'N');
  const int nrowa = nota ? m : k;
  const int nrowb = notb ? k : n;

  // dgemm.f:243-266  the argument tests that end in XERBLA.
  if (!nota && !lsame(transa, 'C') && !lsame(transa, 'T')) return;   // INFO = 1
  if (!notb && !lsame(transb, 'C') && !lsame(transb, 'T')) return;   // INFO = 2
  if (m < 0) return;                                                 // INFO = 3
  if (n < 0) return;                                                 // INFO = 4
  if (k < 0) return;                                                 // INFO = 5
  if (lda < imax(1, nrowa)) return;                                  // INFO = 8
  if (ldb < imax(1, nrowb)) return;                                  // INFO = 10
  if (ldc < imax(1, m)) return;                                      // INFO = 13

  // dgemm.f:270-271  quick return.
  if (m == 0 || n == 0 || ((alpha == zero || k == 0) && beta == one)) return;

  const auto A = [&](int i, int j) -> double {
    return a[(i - 1) + static_cast<std::ptrdiff_t>(j - 1) * lda];
  };
  const auto B = [&](int i, int j) -> double {
    return b[(i - 1) + static_cast<std::ptrdiff_t>(j - 1) * ldb];
  };
  const Mat C{c, ldc};

  if (alpha == zero) {                                       // dgemm.f:275-290
    if (beta == zero) {
      for (int j = 1; j <= n; ++j)
        for (int i = 1; i <= m; ++i) C(i, j) = zero;
    } else {
      for (int j = 1; j <= n; ++j)
        for (int i = 1; i <= m; ++i) C(i, j) = beta * C(i, j);
    }
    return;
  }

  if (notb) {
    if (nota) {
      // dgemm.f:299-315  C := alpha*A*B + beta*C
      for (int j = 1; j <= n; ++j) {
        if (beta == zero) {
          for (int i = 1; i <= m; ++i) C(i, j) = zero;
        } else if (beta != one) {
          for (int i = 1; i <= m; ++i) C(i, j) = beta * C(i, j);
        }
        for (int l = 1; l <= k; ++l) {
          const double temp = alpha * B(l, j);
          for (int i = 1; i <= m; ++i) C(i, j) = C(i, j) + temp * A(i, l);
        }
      }
    } else {
      // dgemm.f:320-332  C := alpha*A**T*B + beta*C
      for (int j = 1; j <= n; ++j) {
        for (int i = 1; i <= m; ++i) {
          double temp = zero;
          for (int l = 1; l <= k; ++l) temp = temp + A(l, i) * B(l, j);
          if (beta == zero) {
            C(i, j) = alpha * temp;
          } else {
            C(i, j) = alpha * temp + beta * C(i, j);
          }
        }
      }
    }
  } else {
    if (nota) {
      // dgemm.f:339-355  C := alpha*A*B**T + beta*C
      for (int j = 1; j <= n; ++j) {
        if (beta == zero) {
          for (int i = 1; i <= m; ++i) C(i, j) = zero;
        } else if (beta != one) {
          for (int i = 1; i <= m; ++i) C(i, j) = beta * C(i, j);
        }
        for (int l = 1; l <= k; ++l) {
          const double temp = alpha * B(j, l);
          for (int i = 1; i <= m; ++i) C(i, j) = C(i, j) + temp * A(i, l);
        }
      }
    } else {
      // dgemm.f:360-372  C := alpha*A**T*B**T + beta*C
      for (int j = 1; j <= n; ++j) {
        for (int i = 1; i <= m; ++i) {
          double temp = zero;
          for (int l = 1; l <= k; ++l) temp = temp + A(l, i) * B(j, l);
          if (beta == zero) {
            C(i, j) = alpha * temp;
          } else {
            C(i, j) = alpha * temp + beta * C(i, j);
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// dtrmm: B := alpha*op(A)*B (side 'L') or alpha*B*op(A) (side 'R'), A
// triangular
//
// Fortran: BLAS/SRC/dtrmm.f:215-409
//
// Only the 'uplo' triangle of A is read, and not its diagonal when diag = 'U'.
// With alpha == 0, B is zeroed without being read and A is not read.
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dtrmm(char side, char uplo, char transa, char diag, int m, int n,
                         double alpha, const double* a, int lda, double* b, int ldb) {
  constexpr double one = 1.0, zero = 0.0;                    // dtrmm.f:210

  const bool lside = lsame(side, 'L');                       // dtrmm.f:215-222
  const int nrowa = lside ? m : n;
  const bool nounit = lsame(diag, 'N');
  const bool upper = lsame(uplo, 'U');

  // dtrmm.f:224-248  the argument tests that end in XERBLA.
  if (!lside && !lsame(side, 'R')) return;                           // INFO = 1
  if (!upper && !lsame(uplo, 'L')) return;                           // INFO = 2
  if (!lsame(transa, 'N') && !lsame(transa, 'T') && !lsame(transa, 'C')) return;  // INFO = 3
  if (!lsame(diag, 'U') && !lsame(diag, 'N')) return;                // INFO = 4
  if (m < 0) return;                                                 // INFO = 5
  if (n < 0) return;                                                 // INFO = 6
  if (lda < imax(1, nrowa)) return;                                  // INFO = 9
  if (ldb < imax(1, m)) return;                                      // INFO = 11

  if (m == 0 || n == 0) return;                              // dtrmm.f:252

  const auto A = [&](int i, int j) -> double {
    return a[(i - 1) + static_cast<std::ptrdiff_t>(j - 1) * lda];
  };
  const Mat B{b, ldb};

  if (alpha == zero) {                                       // dtrmm.f:256-263
    for (int j = 1; j <= n; ++j)
      for (int i = 1; i <= m; ++i) B(i, j) = zero;
    return;
  }

  if (lside) {
    if (lsame(transa, 'N')) {
      // B := alpha*A*B
      if (upper) {                                           // dtrmm.f:273-284
        for (int j = 1; j <= n; ++j) {
          for (int k = 1; k <= m; ++k) {
            if (B(k, j) != zero) {
              double temp = alpha * B(k, j);
              for (int i = 1; i <= k - 1; ++i) B(i, j) = B(i, j) + temp * A(i, k);
              if (nounit) temp = temp * A(k, k);
              B(k, j) = temp;
            }
          }
        }
      } else {                                               // dtrmm.f:286-297
        for (int j = 1; j <= n; ++j) {
          for (int k = m; k >= 1; --k) {
            if (B(k, j) != zero) {
              const double temp = alpha * B(k, j);
              B(k, j) = temp;
              if (nounit) B(k, j) = B(k, j) * A(k, k);
              for (int i = k + 1; i <= m; ++i) B(i, j) = B(i, j) + temp * A(i, k);
            }
          }
        }
      }
    } else {
      // B := alpha*A**T*B
      if (upper) {                                           // dtrmm.f:304-313
        for (int j = 1; j <= n; ++j) {
          for (int i = m; i >= 1; --i) {
            double temp = B(i, j);
            if (nounit) temp = temp * A(i, i);
            for (int k = 1; k <= i - 1; ++k) temp = temp + A(k, i) * B(k, j);
            B(i, j) = alpha * temp;
          }
        }
      } else {                                               // dtrmm.f:315-324
        for (int j = 1; j <= n; ++j) {
          for (int i = 1; i <= m; ++i) {
            double temp = B(i, j);
            if (nounit) temp = temp * A(i, i);
            for (int k = i + 1; k <= m; ++k) temp = temp + A(k, i) * B(k, j);
            B(i, j) = alpha * temp;
          }
        }
      }
    }
  } else {
    if (lsame(transa, 'N')) {
      // B := alpha*B*A. The diagonal scaling is done even when temp == 1.
      if (upper) {                                           // dtrmm.f:333-347
        for (int j = n; j >= 1; --j) {
          double temp = alpha;
          if (nounit) temp = temp * A(j, j);
          for (int i = 1; i <= m; ++i) B(i, j) = temp * B(i, j);
          for (int k = 1; k <= j - 1; ++k) {
            if (A(k, j) != zero) {
              temp = alpha * A(k, j);
              for (int i = 1; i <= m; ++i) B(i, j) = B(i, j) + temp * B(i, k);
            }
          }
        }
      } else {                                               // dtrmm.f:349-363
        for (int j = 1; j <= n; ++j) {
          double temp = alpha;
          if (nounit) temp = temp * A(j, j);
          for (int i = 1; i <= m; ++i) B(i, j) = temp * B(i, j);
          for (int k = j + 1; k <= n; ++k) {
            if (A(k, j) != zero) {
              temp = alpha * A(k, j);
              for (int i = 1; i <= m; ++i) B(i, j) = B(i, j) + temp * B(i, k);
            }
          }
        }
      }
    } else {
      // B := alpha*B*A**T. Here the diagonal scaling is skipped when temp == 1.
      if (upper) {                                           // dtrmm.f:370-386
        for (int k = 1; k <= n; ++k) {
          for (int j = 1; j <= k - 1; ++j) {
            if (A(j, k) != zero) {
              const double temp = alpha * A(j, k);
              for (int i = 1; i <= m; ++i) B(i, j) = B(i, j) + temp * B(i, k);
            }
          }
          double temp = alpha;
          if (nounit) temp = temp * A(k, k);
          if (temp != one) {
            for (int i = 1; i <= m; ++i) B(i, k) = temp * B(i, k);
          }
        }
      } else {                                               // dtrmm.f:388-404
        for (int k = n; k >= 1; --k) {
          for (int j = k + 1; j <= n; ++j) {
            if (A(j, k) != zero) {
              const double temp = alpha * A(j, k);
              for (int i = 1; i <= m; ++i) B(i, j) = B(i, j) + temp * B(i, k);
            }
          }
          double temp = alpha;
          if (nounit) temp = temp * A(k, k);
          if (temp != one) {
            for (int i = 1; i <= m; ++i) B(i, k) = temp * B(i, k);
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// dtrmv: x := op(A)*x, A triangular, op(A) = A or A^T
//
// Fortran: BLAS/SRC/dtrmv.f:184-337
//
// incx may be negative (the vector then runs backwards through x). With trans
// 'N' a zero x(j) skips column j; the transposed forms have no skip.
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dtrmv(char uplo, char trans, char diag, int n, const double* a, int lda,
                         double* x, int incx) {
  constexpr double zero = 0.0;                               // dtrmv.f:164

  // dtrmv.f:184-204  the argument tests that end in XERBLA.
  if (!lsame(uplo, 'U') && !lsame(uplo, 'L')) return;                // INFO = 1
  if (!lsame(trans, 'N') && !lsame(trans, 'T') && !lsame(trans, 'C')) return;  // INFO = 2
  if (!lsame(diag, 'U') && !lsame(diag, 'N')) return;                // INFO = 3
  if (n < 0) return;                                                 // INFO = 4
  if (lda < imax(1, n)) return;                                      // INFO = 6
  if (incx == 0) return;                                             // INFO = 8

  if (n == 0) return;                                        // dtrmv.f:208

  const bool nounit = lsame(diag, 'N');                      // dtrmv.f:210

  // dtrmv.f:215-219  1-based start of the vector (unused when incx == 1).
  int kx = incx <= 0 ? 1 - (n - 1) * incx : 1;

  const auto A = [&](int i, int j) -> double {
    return a[(i - 1) + static_cast<std::ptrdiff_t>(j - 1) * lda];
  };
  const auto X = [&](int i) -> double& { return x[i - 1]; };

  if (lsame(trans, 'N')) {
    // x := A*x
    if (lsame(uplo, 'U')) {
      if (incx == 1) {                                       // dtrmv.f:230-238
        for (int j = 1; j <= n; ++j) {
          if (X(j) != zero) {
            const double temp = X(j);
            for (int i = 1; i <= j - 1; ++i) X(i) = X(i) + temp * A(i, j);
            if (nounit) X(j) = X(j) * A(j, j);
          }
        }
      } else {                                               // dtrmv.f:240-252
        int jx = kx;
        for (int j = 1; j <= n; ++j) {
          if (X(jx) != zero) {
            const double temp = X(jx);
            int ix = kx;
            for (int i = 1; i <= j - 1; ++i) {
              X(ix) = X(ix) + temp * A(i, j);
              ix = ix + incx;
            }
            if (nounit) X(jx) = X(jx) * A(j, j);
          }
          jx = jx + incx;
        }
      }
    } else {
      if (incx == 1) {                                       // dtrmv.f:256-264
        for (int j = n; j >= 1; --j) {
          if (X(j) != zero) {
            const double temp = X(j);
            for (int i = n; i >= j + 1; --i) X(i) = X(i) + temp * A(i, j);
            if (nounit) X(j) = X(j) * A(j, j);
          }
        }
      } else {                                               // dtrmv.f:266-279
        kx = kx + (n - 1) * incx;
        int jx = kx;
        for (int j = n; j >= 1; --j) {
          if (X(jx) != zero) {
            const double temp = X(jx);
            int ix = kx;
            for (int i = n; i >= j + 1; --i) {
              X(ix) = X(ix) + temp * A(i, j);
              ix = ix - incx;
            }
            if (nounit) X(jx) = X(jx) * A(j, j);
          }
          jx = jx - incx;
        }
      }
    }
  } else {
    // x := A**T*x
    if (lsame(uplo, 'U')) {
      if (incx == 1) {                                       // dtrmv.f:288-295
        for (int j = n; j >= 1; --j) {
          double temp = X(j);
          if (nounit) temp = temp * A(j, j);
          for (int i = j - 1; i >= 1; --i) temp = temp + A(i, j) * X(i);
          X(j) = temp;
        }
      } else {                                               // dtrmv.f:297-308
        int jx = kx + (n - 1) * incx;
        for (int j = n; j >= 1; --j) {
          double temp = X(jx);
          int ix = jx;
          if (nounit) temp = temp * A(j, j);
          for (int i = j - 1; i >= 1; --i) {
            ix = ix - incx;
            temp = temp + A(i, j) * X(ix);
          }
          X(jx) = temp;
          jx = jx - incx;
        }
      }
    } else {
      if (incx == 1) {                                       // dtrmv.f:312-319
        for (int j = 1; j <= n; ++j) {
          double temp = X(j);
          if (nounit) temp = temp * A(j, j);
          for (int i = j + 1; i <= n; ++i) temp = temp + A(i, j) * X(i);
          X(j) = temp;
        }
      } else {                                               // dtrmv.f:321-332
        int jx = kx;
        for (int j = 1; j <= n; ++j) {
          double temp = X(jx);
          int ix = jx;
          if (nounit) temp = temp * A(j, j);
          for (int i = j + 1; i <= n; ++i) {
            ix = ix + incx;
            temp = temp + A(i, j) * X(ix);
          }
          X(jx) = temp;
          jx = jx + incx;
        }
      }
    }
  }
}

}  // namespace lapack_cpp
