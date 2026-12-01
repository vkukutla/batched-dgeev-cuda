// The vendor-LAPACK side of bench_cpu (see vendor_api.hpp).
//
// -DVENDOR_SCIPY_OPENBLAS: the scipy-openblas32 wheel (OpenBLAS with LP64
// integers and every exported symbol prefixed with scipy_). The LAPACK symbols
// vendor_eigvals.hpp declares are renamed here, so this TU calls scipy_dgeev_
// and friends while the rest of the binary calls reference LAPACK's dgeev_.
// Without it: a vendor LAPACK with the plain Fortran names (OpenBLAS, MKL);
// then the benchmark must NOT also link reference LAPACK (build it with
// -DBENCH_NO_REFERENCE).
#ifdef VENDOR_SCIPY_OPENBLAS
#define dlange_ scipy_dlange_
#define dlascl_ scipy_dlascl_
#define dgebal_ scipy_dgebal_
#define dgehrd_ scipy_dgehrd_
#define dlahqr_ scipy_dlahqr_
#define dgeev_ scipy_dgeev_
extern "C" void scipy_openblas_set_num_threads(int);
extern "C" char* scipy_openblas_get_config(void);
#endif

#ifdef VENDOR_MKL
#include <mkl_service.h>
#endif
#include "vendor_api.hpp"
#include "vendor_eigvals.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace vendor {

const char* backend_name() {
#ifdef VENDOR_SCIPY_OPENBLAS
  static std::string s = std::string("OpenBLAS (scipy-openblas32: ") + scipy_openblas_get_config() + ")";
  return s.c_str();
#elif defined(VENDOR_MKL)
  static std::string s;
  if (s.empty()) {
    MKLVersion v;
    mkl_get_version(&v);
    char b[64];
    std::snprintf(b, sizeof b, "%d.%d.%d (%s)", v.MajorVersion, v.MinorVersion, v.UpdateVersion, v.Build);
    const char* cbwr = std::getenv("MKL_CBWR");
    s = std::string("Intel oneMKL ") + b + ", MKL_CBWR=" + (cbwr ? cbwr : "(unset)") + ", MKL_NUM_THREADS=" +
        (std::getenv("MKL_NUM_THREADS") ? std::getenv("MKL_NUM_THREADS") : "(unset)") + ", threading layer " +
        (std::getenv("MKL_THREADING_LAYER") ? std::getenv("MKL_THREADING_LAYER") : "(default)");
  }
  return s.c_str();
#elif VENDOR_LAPACK_ACCELERATE
  return "Accelerate";
#else
  return "vendor LAPACK (Fortran ABI)";
#endif
}

void set_single_threaded() {
  vendor_set_single_threaded();
#ifdef VENDOR_SCIPY_OPENBLAS
  scipy_openblas_set_num_threads(1);
#endif
#ifdef VENDOR_MKL
  mkl_set_num_threads(1);  // the benchmark threads over matrices
#endif
}

int dgeev_one(int n, double* a, int lda, double* wr, double* wi) { return vendor_dgeev_one(n, a, lda, wr, wi); }

int eigvals_batched(int batch, int n, double* a, int lda, long long stride_a, double* wr, double* wi,
                    long long stride_w, int* info, int num_threads) {
  return vendor_eigvals_batched(batch, n, a, lda, static_cast<std::ptrdiff_t>(stride_a), wr, wi,
                                static_cast<std::ptrdiff_t>(stride_w), info, num_threads);
}

}  // namespace vendor
