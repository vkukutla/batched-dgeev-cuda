#pragma once
// DGEBAL: permute and scale a general matrix to improve the accuracy of its
// eigenvalues, ported line by line from SRC/dgebal.f (LAPACK 3.12).
// Bit-for-bit with the Fortran for A, ILO, IHI, SCALE and INFO.
#include "blas.hpp"
#include "config.hpp"

namespace lapack_cpp {

// ---------------------------------------------------------------------------
// dgebal: P^T A P, then D^-1 (.) D on the active block ILO..IHI
//
// Fortran: SRC/dgebal.f:222-412 (LAPACK 3.12; permutation 239-314, scaling 330-408)
// Refs:    [PR69] Parlett & Reinsch balancing; [JLL14] the 2-norm refactoring
//
// job 'N': nothing; 'P': permute only; 'S': scale only; 'B': both (DGEEV uses
// 'B'). On exit A is overwritten by the balanced matrix, ILO/IHI bound the
// active block, and SCALE holds the permutation indices outside ILO..IHI and
// the (power-of-two) scale factors inside it. Each factor is a power of 2, so
// the similarity is exact (docs: why-balance), except where a scaled entry
// underflows to a subnormal (it loses low bits) or overflows.
//
// Deviations from the Fortran, none of which change a result:
//  - XERBLA is not called (device code cannot print or stop). INFO carries
//    the same code the Fortran would pass to XERBLA, negated: -1 JOB, -2 N,
//    -4 LDA, and -3 for a NaN found while balancing (porting note 7).
//  - As in the Fortran, a failure leaves ILO and IHI untouched, and after
//    INFO = -3 the matrix is partly balanced; callers must discard it.
//  - The code measures 2-norms (DNRM2), not the 1-norms its docstring claims
//    (dgebal.f:140). We port the code, not the comment.
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dgebal(char job, int n, double* a_, int lda, int& ilo, int& ihi,
                          double* scale, int& info) {
  const Mat a{a_, lda};                   // 1-based view: a(i,j) == A(I,J)
  constexpr double sclfac = 2.0;          // dgebal.f:181  radix step
  constexpr double factor = 0.95;         // dgebal.f:183  need >= 5% improvement

  // dgebal.f:206-220  argument tests (XERBLA omitted, see header).
  info = 0;
  if (!lsame(job, 'N') && !lsame(job, 'P') && !lsame(job, 'S') && !lsame(job, 'B')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (lda < imax(1, n)) {
    info = -4;
  }
  if (info != 0) return;

  // dgebal.f:224-228  quick return; IHI = 0 < ILO = 1 marks the empty range.
  if (n == 0) {
    ilo = 1;
    ihi = 0;
    return;
  }

  // dgebal.f:230-237  JOB = 'N': identity, every scale factor is one.
  if (lsame(job, 'N')) {
    for (int i = 1; i <= n; ++i) scale[i - 1] = 1.0;
    ilo = 1;
    ihi = n;
    return;
  }

  // dgebal.f:241-242  active block is K..L; the permutation shrinks it.
  int k = 1;
  int l = n;

  // dgebal.f:244-314  permutation to isolate eigenvalues (skipped for 'S').
  if (!lsame(job, 'S')) {
    // dgebal.f:248-282  rows isolating an eigenvalue are pushed down. A pass
    // that swaps anything triggers another pass, because a swap can expose
    // a new isolated row.
    bool noconv = true;
    while (noconv) {                      // dgebal.f:249  DO WHILE( NOCONV )
      noconv = false;
      // porting note 6: Fortran fixes DO bounds at loop entry. L shrinks inside the
      // loop, but DO I = L, 1, -1 still makes its original number of passes,
      // so the start value is snapshotted. The inner DO J = 1, L below
      // restarts for every I and reads the live L, as the Fortran does.
      const int i_start = l;
      for (int i = i_start; i >= 1; --i) {  // dgebal.f:254
        bool canswap = true;
        for (int j = 1; j <= l; ++j) {    // dgebal.f:256-261  row I, columns 1..L
          if (i != j && a(i, j) != 0.0) {
            canswap = false;
            break;                        // dgebal.f:259  EXIT
          }
        }

        if (canswap) {                    // dgebal.f:263-279
          scale[l - 1] = i;               // dgebal.f:264  records the interchange
          if (i != l) {
            // dgebal.f:266-268  swap columns I and L (rows 1..L), then rows I
            // and L (columns K..N): a symmetric permutation, so the
            // eigenvalues are unchanged.
            dswap(l, &a(1, i), 1, &a(1, l), 1);
            dswap(n - k + 1, &a(i, k), lda, &a(l, k), lda);
          }
          noconv = true;

          if (l == 1) {                   // dgebal.f:272-276  matrix is triangular
            ilo = 1;
            ihi = 1;
            return;
          }

          l = l - 1;                      // dgebal.f:278
        }
      }
    }

    // dgebal.f:284-312  columns isolating an eigenvalue are pushed left.
    noconv = true;
    while (noconv) {                      // dgebal.f:285
      noconv = false;
      // porting note 6, again: DO J = K, L is fixed at entry while K grows inside
      // it, but the inner DO I = K, L reads the live K. L does not change in
      // this phase, so only the start needs a snapshot.
      const int j_start = k;
      const int j_end = l;
      for (int j = j_start; j <= j_end; ++j) {  // dgebal.f:290
        bool canswap = true;
        for (int i = k; i <= l; ++i) {    // dgebal.f:292-297  column J, rows K..L
          if (i != j && a(i, j) != 0.0) {
            canswap = false;
            break;
          }
        }

        if (canswap) {                    // dgebal.f:299-309
          scale[k - 1] = j;               // dgebal.f:300
          if (j != k) {
            // dgebal.f:302-304  swap columns J and K (rows 1..L), then rows
            // J and K (columns K..N).
            dswap(l, &a(1, j), 1, &a(1, k), 1);
            dswap(n - k + 1, &a(j, k), lda, &a(k, k), lda);
          }
          noconv = true;

          k = k + 1;                      // dgebal.f:308
        }
      }
    }
  }

  // dgebal.f:318-320  the non-permuted block starts with unit scale.
  for (int i = k; i <= l; ++i) scale[i - 1] = 1.0;

  // dgebal.f:324-328  permutation only: done.
  if (lsame(job, 'P')) {
    ilo = k;
    ihi = l;
    return;
  }

  // dgebal.f:334-337  porting note 2: SFMIN1 divides DLAMCH('S') by DLAMCH('P').
  const double sfmin1 = mach::sfmin / mach::prec;
  const double sfmax1 = 1.0 / sfmin1;
  const double sfmin2 = sfmin1 * sclfac;
  const double sfmax2 = 1.0 / sfmin2;

  // dgebal.f:339-408  iterate until a full sweep changes nothing.
  bool noconv = true;
  while (noconv) {                        // dgebal.f:340
    noconv = false;

    for (int i = k; i <= l; ++i) {        // dgebal.f:343  K and L are fixed here
      // dgebal.f:345-350  2-norms over the active block (C: column I, rows
      // K..L; R: row I, columns K..L) and the largest magnitudes over the
      // whole column (rows 1..L) and row (columns K..N), which only feed the
      // overflow/underflow guards below. IDAMAX keeps the first maximum
      // (porting note 4), so CA and RA are reproducible.
      double c = dnrm2(l - k + 1, &a(k, i), 1);
      double r = dnrm2(l - k + 1, &a(i, k), lda);
      const int ica = idamax(l, &a(1, i), 1);
      double ca = ::fabs(a(ica, i));
      const int ira = idamax(n - k + 1, &a(i, k), lda);
      double ra = ::fabs(a(i, ira + k - 1));

      // dgebal.f:354  a norm that underflowed to zero carries no information.
      if (c == 0.0 || r == 0.0) continue;

      // dgebal.f:358-362  porting note 7: a NaN would make the loops below spin
      // forever, since every comparison with NaN is false. x != x is DISNAN.
      // The sum keeps the Fortran's left-to-right order.
      const double sum = c + ca + r + ra;
      if (sum != sum) {
        info = -3;                        // the Fortran also calls XERBLA here
        return;                           // ILO and IHI stay as the caller left them
      }

      double g = r / sclfac;              // dgebal.f:364
      double f = 1.0;
      const double s = c + r;

      // dgebal.f:368-376  while the column is much smaller than the row,
      // scale the column up by 2 and the row down by 2. MAX/MIN here take
      // only non-negative, non-NaN operands, so the ternary dmax/dmin match
      // gfortran's fmaxnm/fminnm (porting note 17).
      while (c < g && dmax(dmax(f, c), ca) < sfmax2 && dmin(dmin(r, g), ra) > sfmin2) {
        f = f * sclfac;
        c = c * sclfac;
        ca = ca * sclfac;
        r = r / sclfac;
        g = g / sclfac;
        ra = ra / sclfac;
      }

      g = c / sclfac;                     // dgebal.f:378

      // dgebal.f:380-388  the opposite direction: column much larger than row.
      while (g >= r && dmax(r, ra) < sfmax2 && dmin(dmin(dmin(f, c), g), ca) > sfmin2) {
        f = f / sclfac;
        c = c / sclfac;
        g = g / sclfac;
        ca = ca / sclfac;
        r = r * sclfac;
        ra = ra * sclfac;
      }

      // dgebal.f:392-398  apply only a worthwhile change, and only one that
      // keeps the accumulated factor SCALE(I) inside [SFMIN1, SFMAX1].
      if ((c + r) >= factor * s) continue;
      if (f < 1.0 && scale[i - 1] < 1.0) {
        if (f * scale[i - 1] <= sfmin1) continue;
      }
      if (f > 1.0 && scale[i - 1] > 1.0) {
        if (scale[i - 1] >= sfmax1 / f) continue;
      }
      g = 1.0 / f;                        // dgebal.f:399  exact: F is a power of 2
      scale[i - 1] = scale[i - 1] * f;
      noconv = true;

      // dgebal.f:403-404  row I over columns K..N by 1/F, column I over rows
      // 1..L by F. The diagonal gets both, so it is unchanged. The ranges
      // reach beyond K..L so that X, Y and Z are transformed too. DSCAL's
      // quick return for da == 1 never fires: F == 1 fails the test above.
      dscal(n - k + 1, g, &a(i, k), lda);
      dscal(l, f, &a(1, i), 1);
    }
  }

  ilo = k;                                // dgebal.f:410-411
  ihi = l;
}

}  // namespace lapack_cpp
