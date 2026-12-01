#pragma once
// DLAHR2: the panel factorization of blocked Hessenberg reduction, ported line
// by line from SRC/dlahr2.f (LAPACK 3.12.1). The results are bit for bit those
// of the Fortran, including the parts of T and Y it uses as scratch.
//
// Conventions as in householder.hpp. As in the Fortran no argument is checked;
// the caller must give 0 <= k < n, 1 <= nb <= n-k, lda >= max(1,n), ldt >= nb
// and ldy >= max(1,n). The arrays must not overlap.
//
// Device rules (docs/porting-notes.md): no std::, no allocation, no recursion.
// Compile with -ffp-contract=off (porting note 1).
//
// Refs:    [LAP12]; [GVL13] §7.4
#include <cstddef>

#include "blas.hpp"   // dgemv, dcopy, dscal, daxpy
#include "blas3.hpp"  // dgemm, dtrmm, dtrmv
#include "config.hpp"
#include "dlarfg.hpp"
#include "lacpy.hpp"

namespace lapack_cpp {

// ---------------------------------------------------------------------------
// dlahr2: reduce the first nb columns of the n x (n-k+1) matrix A so that the
// entries below the k-th subdiagonal vanish, and return V (in A), tau, the
// upper triangular T and Y = A*V*T of the block reflector Q = I - V*T*V**T
//
// Fortran: SRC/dlahr2.f (LAPACK 3.12.1), executable part
//
// a is lda x (n-k+1), tau has nb entries, t is ldt x nb, y is ldy x nb. The
// last column of T serves as scratch while columns 2..nb are updated. n <= 1
// returns at once.
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dlahr2(int n, int k, int nb, double* a, int lda, double* tau, double* t,
                          int ldt, double* y, int ldy) {
  constexpr double zero = 0.0, one = 1.0;

  if (n <= 1) return;                                  // quick return

  const Mat A{a, lda};
  const Mat T{t, ldt};
  const Mat Y{y, ldy};

  // ei is set at the end of every pass and read from the second pass on (and
  // after the loop); the Fortran leaves it undefined until then.
  double ei = zero;
  for (int i = 1; i <= nb; ++i) {                      // DO 10 I = 1, NB
    if (i > 1) {
      // Update A(K+1:N,I): the i-th column of A - Y*V**T.
      dgemv('N', n - k, i - 1, -one, &Y(k + 1, 1), ldy, &A(k + i - 1, 1), lda, one,
            &A(k + 1, i), 1);

      // Apply I - V*T**T*V**T to this column from the left, with
      // V = (V1; V2), V1 unit lower triangular and b = (b1; b2).
      // w := V1**T*b1, in the last column of T.
      dcopy(i - 1, &A(k + 1, i), 1, &T(1, nb), 1);
      dtrmv('L', 'T', 'U', i - 1, &A(k + 1, 1), lda, &T(1, nb), 1);

      // w := w + V2**T*b2
      dgemv('T', n - k - i + 1, i - 1, one, &A(k + i, 1), lda, &A(k + i, i), 1, one,
            &T(1, nb), 1);

      // w := T**T*w
      dtrmv('U', 'T', 'N', i - 1, t, ldt, &T(1, nb), 1);

      // b2 := b2 - V2*w
      dgemv('N', n - k - i + 1, i - 1, -one, &A(k + i, 1), lda, &T(1, nb), 1, one,
            &A(k + i, i), 1);

      // b1 := b1 - V1*w
      dtrmv('L', 'N', 'U', i - 1, &A(k + 1, 1), lda, &T(1, nb), 1);
      daxpy(i - 1, -one, &T(1, nb), 1, &A(k + 1, i), 1);

      A(k + i - 1, i - 1) = ei;
    }

    // Reflector H(i) annihilating A(K+I+1:N,I).
    dlarfg(n - k - i + 1, A(k + i, i), &A(imin(k + i + 1, n), i), 1, tau[i - 1]);
    ei = A(k + i, i);
    A(k + i, i) = one;

    // Y(K+1:N,I)
    dgemv('N', n - k, n - k - i + 1, one, &A(k + 1, i + 1), lda, &A(k + i, i), 1, zero,
          &Y(k + 1, i), 1);
    dgemv('T', n - k - i + 1, i - 1, one, &A(k + i, 1), lda, &A(k + i, i), 1, zero, &T(1, i), 1);
    dgemv('N', n - k, i - 1, -one, &Y(k + 1, 1), ldy, &T(1, i), 1, one, &Y(k + 1, i), 1);
    dscal(n - k, tau[i - 1], &Y(k + 1, i), 1);

    // T(1:I,I)
    dscal(i - 1, -tau[i - 1], &T(1, i), 1);
    dtrmv('U', 'N', 'N', i - 1, t, ldt, &T(1, i), 1);
    T(i, i) = tau[i - 1];
  }
  A(k + nb, nb) = ei;

  // Y(1:K,1:NB)
  dlacpy('A', k, nb, &A(1, 2), lda, y, ldy);
  dtrmm('R', 'L', 'N', 'U', k, nb, one, &A(k + 1, 1), lda, y, ldy);
  if (n > k + nb) {
    dgemm('N', 'N', k, nb, n - k - nb, one, &A(1, 2 + nb), lda, &A(k + 1 + nb, 1), lda, one, y,
          ldy);
  }
  dtrmm('R', 'U', 'N', 'N', k, nb, one, t, ldt, y, ldy);
}

}  // namespace lapack_cpp
