#pragma once
// Reference LAPACK dgeev_('N','N') as a per-matrix kernel for
// lapack_cpp::eigvals_batched_with. Used by bench_cpu to compute the reference
// eigenvalues and to time the "ref" row.
//
// Refs:    none
//
// Includes tests/common/fortran_ref.hpp, which defines xerbla_ (porting note 18) and
// declares reference dgeev_. Include from exactly one TU (porting note 16).
#include "bench_common.hpp"
#include "fortran_ref.hpp"

namespace bench {

// dgeev_ with a workspace of `lwork` doubles per worker. Eigenvalues only
// (JOBVL = JOBVR = 'N').
struct RefKernel {
  int lwork;
  int operator()(int n, double* a, int lda, double* wr, double* wi, double* work) const {
    double dummy = 0.0;  // VL/VR are not referenced for 'N'
    int info = 0;
    fref::dgeev('N', 'N', n, a, lda, wr, wi, &dummy, 1, &dummy, 1, work, lwork, info);
    return info;
  }
};

// lwork = the optimal size from a workspace query (never below DGEEV's 3n
// minimum for eigenvalues only), so the reference gets the same workspace it
// would get from a normal caller.
inline RefKernel make_ref_kernel(int n) {
  double q = 0.0, dummy = 0.0;
  int info = 0;
  fref::dgeev('N', 'N', n, &dummy, n > 0 ? n : 1, &dummy, &dummy, &dummy, 1, &dummy, 1, &q, -1,
              info);
  const int opt = static_cast<int>(q);
  return RefKernel{opt > 3 * n ? opt : (3 * n > 1 ? 3 * n : 1)};
}

// Runs the reference over the whole batch with `threads` threads and returns
// the eigenvalues. Untimed; the reference for max |d lambda|.
inline Result compute_reference(Batch& b, int threads) {
  const RefKernel k = make_ref_kernel(b.n);
  b.restore();
  lc::eigvals_batched_with(k, k.lwork, b.batch, b.n, b.a(), b.n, b.stride_a(), b.out.wr.data(),
                           b.out.wi.data(), b.stride_w(), b.out.info.data(), threads);
  return b.out;
}

}  // namespace bench
