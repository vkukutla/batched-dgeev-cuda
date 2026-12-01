/* example_c.c: the C interface (cuda/lapack_cpp_c.h) of the batched eigenvalue library.
 *
 * Solves a batch of dense matrices with lcu_dgeev_eigvals_batched and a batch of diagonal-plus-rank-one (vector
 * fitting relocation) matrices with lcu_dpr1_eigvals_batched, which tries the certified Ehrlich-Aberth kernel first
 * and falls back to the dense kernel by itself. All pointers are host pointers; matrices are column-major.
 *
 * Build (C compiler for this file, nvcc to link the CUDA library):
 *   cmake --build build --target example_c
 * or by hand:
 *   cc -c -Icuda examples/example_c.c -o example_c.o
 *   nvcc -std=c++17 -O2 --fmad=false -Iinclude -Icuda example_c.o cuda/lapack_cpp_c.cu cuda/dpr1_eigvals_driver.cu \
 *        cuda/dpr1_eigvals_ea.cu cuda/dgeev_eigvals_batched.cu -o example_c
 */
#include <stdio.h>
#include <stdlib.h>

#include "lapack_cpp_c.h"

int main(void) {
  const int batch = 2000, n = 40;

  /* ---- dense: A[m] is n x n column-major at a + m*n*n; a diagonally dominant test matrix with known eigenvalues
   *      would be nicer, a pseudo-random one is enough to show the calls ---- */
  double* a = (double*)malloc(sizeof(double) * (size_t)n * n * batch);
  double* wr = (double*)malloc(sizeof(double) * (size_t)n * batch);
  double* wi = (double*)malloc(sizeof(double) * (size_t)n * batch);
  int* info = (int*)malloc(sizeof(int) * batch);
  unsigned s = 12345u;
  for (size_t i = 0; i < (size_t)n * n * batch; ++i) {
    s = s * 1664525u + 1013904223u;
    a[i] = (double)(s >> 8) / 16777216.0 - 0.5;
  }
  int rc = lcu_dgeev_eigvals_batched(batch, n, a, n, (ptrdiff_t)n * n, wr, wi, n, info);
  if (rc < 0) { printf("dgeev: whole-call error %d\n", rc); return 1; }
  printf("dense: %d matrices of order %d, %d with info != 0; first eigenvalue of matrix 0: %+.12f %+.12fi\n", batch, n,
         rc, wr[0], wi[0]);

  /* ---- DPR1: p, r are 2*n doubles per matrix (re, im), conjugate pairs listed explicitly, D one real per matrix ---- */
  const int npair = 3, m7 = 2 * npair + 1, nb = 1000;
  double* p = (double*)malloc(sizeof(double) * 2 * m7 * nb);
  double* r = (double*)malloc(sizeof(double) * 2 * m7 * nb);
  double* D = (double*)malloc(sizeof(double) * nb);
  double* w1r = (double*)malloc(sizeof(double) * m7 * nb);
  double* w1i = (double*)malloc(sizeof(double) * m7 * nb);
  double* bound = (double*)malloc(sizeof(double) * nb);
  int* info1 = (int*)malloc(sizeof(int) * nb);
  int* route = (int*)malloc(sizeof(int) * nb);
  for (int m = 0; m < nb; ++m) {
    double* pm = p + 2 * (size_t)m7 * m;
    double* rm = r + 2 * (size_t)m7 * m;
    for (int k = 0; k < npair; ++k) {
      double pre = -0.05 * (k + 1), pim = (k + 1) * (1.0 + 0.001 * m);
      double rre = 0.3 + 0.1 * k, rim = 0.2 - 0.05 * m / nb;
      pm[4 * k] = pre;     pm[4 * k + 1] = pim;   rm[4 * k] = rre;     rm[4 * k + 1] = rim;
      pm[4 * k + 2] = pre; pm[4 * k + 3] = -pim;  rm[4 * k + 2] = rre; rm[4 * k + 3] = -rim;
    }
    pm[2 * (m7 - 1)] = -0.5; pm[2 * (m7 - 1) + 1] = 0.0;
    rm[2 * (m7 - 1)] = 0.1;  rm[2 * (m7 - 1) + 1] = 0.0;
    D[m] = 1.0;
  }
  lcu_dpr1_options opt = lcu_dpr1_default_options(); /* 16 sweeps, certificate on, |D| < 1e-8 and uncertified -> dense */
  rc = lcu_dpr1_eigvals_batched(nb, m7, p, r, D, /*h=*/NULL, m7, 0, w1r, w1i, m7, info1, route, bound,
                                /*radius=*/NULL, /*berr=*/NULL, &opt);
  if (rc < 0) { printf("dpr1: whole-call error %d\n", rc); return 1; }
  int ea = 0;
  for (int m = 0; m < nb; ++m) ea += (route[m] == LCU_ROUTE_EA);
  printf("dpr1: %d matrices, %d certified by Ehrlich-Aberth, %d solved by the dense kernel, %d with info != 0\n", nb, ea,
         nb - ea, rc);
  printf("matrix 0: relative inclusion bound %.1e, eigenvalues:", bound[0]);
  for (int k = 0; k < m7; ++k) printf(" (%+.6f%+.6fi)", w1r[k], w1i[k]);
  printf("\n");
  free(a); free(wr); free(wi); free(info); free(p); free(r); free(D); free(w1r); free(w1i); free(bound);
  free(info1); free(route);
  return 0;
}
