// C binding: see lapack_cpp_c.h.
#include "lapack_cpp_c.h"

#include "dgeev_eigvals_batched.cuh"
#include "dgeev_eigvals_pipeline.cuh"
#include "dpr1_eigvals_driver.cuh"

extern "C" {

lcu_dpr1_options lcu_dpr1_default_options(void) {
  lapack_cpp::cuda::dpr1::DriverOptions d;
  lcu_dpr1_options o;
  o.max_sweeps = d.ea.max_sweeps;
  o.tol = d.ea.tol;
  o.d_tol = d.d_tol;
  o.certify = d.ea.certify;
  o.symmetrize = d.ea.symmetrize;
  o.fallback = d.fallback;
  return o;
}

int lcu_dpr1_eigvals_batched(int batch, int n, const double* p, const double* r, const double* D, const double* h,
                             int ldh, ptrdiff_t stride_h, double* wr, double* wi, ptrdiff_t stride_w, int* info,
                             int* route, double* bound, double* radius, double* berr, const lcu_dpr1_options* opt) {
  lapack_cpp::cuda::dpr1::DriverOptions d;
  if (opt) {
    d.ea.max_sweeps = opt->max_sweeps;
    d.ea.tol = opt->tol;
    d.d_tol = opt->d_tol;
    d.ea.certify = opt->certify != 0;
    d.ea.symmetrize = opt->symmetrize != 0;
    d.fallback = opt->fallback != 0;
  }
  return lapack_cpp::cuda::dpr1::dpr1_eigvals_batched(batch, n, p, r, D, h, ldh, stride_h, wr, wi, stride_w, info,
                                                      route, bound, radius, berr, d);
}

int lcu_dgeev_eigvals_batched(int batch, int n, double* a, int lda, ptrdiff_t stride_a, double* wr, double* wi,
                              ptrdiff_t stride_w, int* info) {
  return lapack_cpp::cuda::dgeev_eigvals_batched(batch, n, a, lda, stride_a, wr, wi, stride_w, info);
}

int lcu_dgeev_eigvals_batched_pipelined(int batch, int n, double* a, int lda, ptrdiff_t stride_a, double* wr, double* wi,
                                        ptrdiff_t stride_w, int* info, int depth, int chunk) {
  lapack_cpp::cuda::PipelineOptions o;
  if (depth != 0) o.depth = depth;
  o.chunk = chunk;
  return lapack_cpp::cuda::dgeev_eigvals_batched_pipelined(batch, n, a, lda, stride_a, wr, wi, stride_w, info, o);
}

void lcu_release_buffers(void) { lapack_cpp::cuda::pipeline_release_buffers(); }

int lcu_check_bit_identical_build(void) {
  const int dense = lapack_cpp::cuda::check_bit_identical_build();
  if (dense < 0) return dense;
  const int ea = lapack_cpp::cuda::ea::build_flags();
  if (ea < 0) return LCU_ERR_CUDA;
  return dense | (ea << 2);
}

int lcu_check_rounding(void) {
  const int r = lapack_cpp::cuda::dpr1::rounding_selftest_state();
  return r < 0 ? LCU_ERR_CUDA : r;
}

}  // extern "C"
