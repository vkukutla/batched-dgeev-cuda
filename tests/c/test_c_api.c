/* Small C test of the C binding (cuda/lapack_cpp_c.h): DPR1 eigenvalues by the EA driver with and without a
 * supplied real matrix H, the dense DGEEV kernel, error returns, and the DGEEV output layout.
 * Pure C99 (no complex.h); build: scripts/build_ea_rigor.ps1 test_c_api (MSVC cl /TC + nvcc link). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lapack_cpp_c.h"

static int failures = 0;
#define CHECK(cond, msg)                                              \
  do {                                                                \
    if (!(cond)) { ++failures; printf("FAIL %s (line %d)\n", msg, __LINE__); } \
  } while (0)

/* |sigma(z)| / (|D| + sum |r_k|/|z - p_k|) for sigma(z) = D + sum r_k / (z - p_k) */
static double residual(int n, const double* p, const double* r, double D, double zr, double zi) {
  double sr = D, si = 0.0, mag = fabs(D);
  int k;
  for (k = 0; k < n; ++k) {
    double dr = zr - p[2 * k], di = zi - p[2 * k + 1];
    double nn = dr * dr + di * di;
    double tr = (r[2 * k] * dr + r[2 * k + 1] * di) / nn;
    double ti = (r[2 * k + 1] * dr - r[2 * k] * di) / nn;
    sr += tr;
    si += ti;
    mag += sqrt(tr * tr + ti * ti);
  }
  return sqrt(sr * sr + si * si) / mag;
}

int main(void) {
  const int npair = 3, n = 2 * npair + 1, batch = 200;
  double* p = (double*)malloc(sizeof(double) * 2 * n * batch);
  double* r = (double*)malloc(sizeof(double) * 2 * n * batch);
  double* D = (double*)malloc(sizeof(double) * batch);
  double* H = (double*)calloc((size_t)n * n * batch, sizeof(double));
  double* wr = (double*)malloc(sizeof(double) * n * batch);
  double* wi = (double*)malloc(sizeof(double) * n * batch);
  double* wr2 = (double*)malloc(sizeof(double) * n * batch);
  double* wi2 = (double*)malloc(sizeof(double) * n * batch);
  double* rad = (double*)malloc(sizeof(double) * n * batch);
  double* bound = (double*)malloc(sizeof(double) * batch);
  int* info = (int*)malloc(sizeof(int) * batch);
  int* info2 = (int*)malloc(sizeof(int) * batch);
  int* route = (int*)malloc(sizeof(int) * batch);
  int m, k, i, j, rc;

  for (m = 0; m < batch; ++m) {
    double* pm = p + 2 * (size_t)n * m;
    double* rm = r + 2 * (size_t)n * m;
    double* h = H + (size_t)n * n * m;
    double b[7], c[7];
    memset(b, 0, sizeof b);
    memset(c, 0, sizeof c);
    for (k = 0; k < npair; ++k) {
      double pr = -0.05 * (k + 1), pi = (k + 1) * (1.0 + 0.001 * m);
      double rr = 0.3 + 0.1 * k, ri = 0.2 - 0.05 * m / batch;
      int a = 2 * k;
      pm[2 * a] = pr; pm[2 * a + 1] = pi; rm[2 * a] = rr; rm[2 * a + 1] = ri;
      pm[2 * (a + 1)] = pr; pm[2 * (a + 1) + 1] = -pi; rm[2 * (a + 1)] = rr; rm[2 * (a + 1) + 1] = -ri;
      h[a + a * n] = pr; h[a + (a + 1) * n] = pi; h[(a + 1) + a * n] = -pi; h[(a + 1) + (a + 1) * n] = pr;
      b[a] = 2.0; c[a] = rr; c[a + 1] = ri;
    }
    pm[2 * (n - 1)] = -0.5; pm[2 * (n - 1) + 1] = 0.0; rm[2 * (n - 1)] = 0.1; rm[2 * (n - 1) + 1] = 0.0;
    h[(n - 1) + (n - 1) * n] = -0.5;
    b[n - 1] = 1.0; c[n - 1] = 0.1;
    D[m] = 1.0;
    for (j = 0; j < n; ++j)
      for (i = 0; i < n; ++i) h[i + j * n] -= b[i] * c[j] / D[m];
  }

  /* with H, and with H built by the library */
  rc = lcu_dpr1_eigvals_batched(batch, n, p, r, D, H, n, (ptrdiff_t)n * n, wr, wi, n, info, route, bound, rad, NULL, NULL);
  CHECK(rc == 0, "dpr1 driver with H returned nonzero");
  rc = lcu_dpr1_eigvals_batched(batch, n, p, r, D, NULL, n, (ptrdiff_t)n * n, wr2, wi2, n, info2, NULL, NULL, NULL, NULL, NULL);
  CHECK(rc == 0, "dpr1 driver without H returned nonzero");
  CHECK(memcmp(wr, wr2, sizeof(double) * n * batch) == 0 && memcmp(wi, wi2, sizeof(double) * n * batch) == 0,
        "results differ with and without H");
  {
    int nea = 0;
    double worst = 0.0;
    for (m = 0; m < batch; ++m) {
      const double* pm = p + 2 * (size_t)n * m;
      const double* rm = r + 2 * (size_t)n * m;
      nea += route[m] == LCU_ROUTE_EA;
      CHECK(info[m] == 0, "info != 0");
      for (k = 0; k < n;) {
        double e = residual(n, pm, rm, D[m], wr[(size_t)n * m + k], wi[(size_t)n * m + k]);
        if (e > worst) worst = e;
        if (wi[(size_t)n * m + k] == 0.0) { k += 1; }
        else {
          CHECK(wi[(size_t)n * m + k] > 0.0 && k + 1 < n, "pair layout: positive imaginary part first");
          CHECK(wr[(size_t)n * m + k] == wr[(size_t)n * m + k + 1] && wi[(size_t)n * m + k + 1] == -wi[(size_t)n * m + k],
                "pair not exactly conjugate");
          k += 2;
        }
      }
    }
    printf("DPR1 driver: %d of %d matrices solved by EA, worst relative residual %.2e\n", nea, batch, worst);
    CHECK(worst < 1e-10, "residual too large");
    CHECK(nea > batch / 2, "EA accepted too few matrices");
  }
  /* dense kernel through the C binding agrees with the driver's eigenvalues as sets (loose) */
  {
    double* A = (double*)malloc(sizeof(double) * (size_t)n * n * batch);
    memcpy(A, H, sizeof(double) * (size_t)n * n * batch);
    rc = lcu_dgeev_eigvals_batched(batch, n, A, n, (ptrdiff_t)n * n, wr2, wi2, n, info2);
    CHECK(rc == 0, "dense C call failed");
    for (m = 0; m < batch; ++m) {
      double worst = 0.0;
      for (k = 0; k < n; ++k) {
        double e = residual(n, p + 2 * (size_t)n * m, r + 2 * (size_t)n * m, D[m], wr2[(size_t)n * m + k], wi2[(size_t)n * m + k]);
        if (e > worst) worst = e;
      }
      CHECK(worst < 1e-8, "dense eigenvalue is not a zero of sigma");
    }
    /* pipelined host interface: same bits as the plain call, for several depths and chunk sizes */
    {
      double* wr3 = (double*)malloc(sizeof(double) * (size_t)n * batch);
      double* wi3 = (double*)malloc(sizeof(double) * (size_t)n * batch);
      int* info3 = (int*)malloc(sizeof(int) * batch);
      int depth, chunk;
      for (depth = 0; depth <= 3; depth += 3) {
        for (chunk = 0; chunk <= 5; chunk += 5) {
          memset(wr3, 0, sizeof(double) * (size_t)n * batch);
          memset(wi3, 0, sizeof(double) * (size_t)n * batch);
          rc = lcu_dgeev_eigvals_batched_pipelined(batch, n, A, n, (ptrdiff_t)n * n, wr3, wi3, n, info3, depth, chunk);
          CHECK(rc == 0, "pipelined C call failed");
          CHECK(memcmp(wr3, wr2, sizeof(double) * (size_t)n * batch) == 0 && memcmp(wi3, wi2, sizeof(double) * (size_t)n * batch) == 0 &&
                memcmp(info3, info2, sizeof(int) * batch) == 0, "pipelined call differs from the plain call");
        }
      }
      CHECK(lcu_dgeev_eigvals_batched_pipelined(batch, n, A, n, (ptrdiff_t)n * n, wr3, wi3, n, info3, 99, 0) == LCU_ERR_BAD_ARG,
            "pipelined depth 99 must give LCU_ERR_BAD_ARG");
      lcu_release_buffers();
      free(wr3); free(wi3); free(info3);
    }
    free(A);
  }
  /* errors */
  CHECK(lcu_dpr1_eigvals_batched(batch, n, NULL, r, D, H, n, (ptrdiff_t)n * n, wr, wi, n, info, NULL, NULL, NULL, NULL, NULL) == LCU_ERR_BAD_ARG,
        "NULL p must give LCU_ERR_BAD_ARG");
  CHECK(lcu_dpr1_eigvals_batched(batch, n, p, r, D, H, n, (ptrdiff_t)n * n, wr, wi, n - 1, info, NULL, NULL, NULL, NULL, NULL) == LCU_ERR_BAD_ARG,
        "stride_w < n must give LCU_ERR_BAD_ARG");
  /* D == 0 without H: info -4, counted in the return value */
  D[0] = 0.0;
  rc = lcu_dpr1_eigvals_batched(batch, n, p, r, D, NULL, n, (ptrdiff_t)n * n, wr, wi, n, info, route, NULL, NULL, NULL, NULL);
  CHECK(rc == 1 && info[0] == -4 && route[0] == LCU_ROUTE_INVALID, "D == 0 without H");

  /* build self-test: 0 for the validated (--fmad=false) build; only reported with LAPACK_CPP_ALLOW_INEXACT */
  rc = lcu_check_bit_identical_build();
  printf("lcu_check_bit_identical_build: %d\n", rc);
  CHECK(rc >= 0, "self-test ran");
#ifndef LAPACK_CPP_ALLOW_INEXACT
  CHECK(rc == 0, "library built bit-identical");
#endif

  /* rounding self-test of the certificate on this device: 0 = all operand pairs correctly rounded */
  rc = lcu_check_rounding();
  printf("lcu_check_rounding: %d\n", rc);
  CHECK(rc == 0, "directed rounding self-test");

  printf("test_c_api: %s\n", failures == 0 ? "PASS" : "FAIL");
  free(p); free(r); free(D); free(H); free(wr); free(wi); free(wr2); free(wi2); free(rad); free(bound); free(info);
  free(info2); free(route);
  return failures == 0 ? 0 : 1;
}
