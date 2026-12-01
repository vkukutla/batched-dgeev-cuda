#pragma once
// The vendor LAPACK as seen by bench_cpu.cpp: plain C++ functions implemented
// in vendor_openblas.cpp, the only translation unit that includes
// vendor_eigvals.hpp. Keeping the vendor prototypes in their own TU lets the
// benchmark link reference LAPACK (dgeev_) and a vendor LAPACK whose symbols
// are renamed (scipy-openblas32: scipy_dgeev_) into one binary.
namespace vendor {

// Human-readable name of the backend (with the library's build string if known).
const char* backend_name();
// Best effort: one thread per vendor call (the benchmark threads over matrices).
void set_single_threaded();
// Plain vendor DGEEV('N','N') on one matrix; A is overwritten. Returns info.
int dgeev_one(int n, double* a, int lda, double* wr, double* wi);
// DGEBAL + DGEHRD + DLAHQR from the vendor (the port's algorithm, vendor
// kernels), pooled over a batch with the DGEEV rescue. Returns the number of
// matrices with info != 0.
int eigvals_batched(int batch, int n, double* a, int lda, long long stride_a, double* wr, double* wi,
                    long long stride_w, int* info, int num_threads);

}  // namespace vendor
