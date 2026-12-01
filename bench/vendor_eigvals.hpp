#pragma once
// ===========================================================================
// vendor_eigvals.hpp: the vendor-LAPACK eigenvalue baseline
//
// Fortran: SRC/dgeev.f:338-372, SRC/dgeev.f:430-437, SRC/dgeev.f:517-533
// Refs:    [LUG99] LAPACK Users' Guide (DGEEV, driver structure)
//
// What this is
//   The eigenvalue path of DGEEV(JOBVL='N', JOBVR='N') built from the vendor's
//   compiled LAPACK, plus a std::thread pool that runs it over a batch. It is
//   the obvious CPU alternative to the port and needs no new numerical code.
//
// What this is NOT
//   Host-only. It links the vendor LAPACK and is not part of the device core,
//   so it must not include anything from include/lapack_cpp/.
//
// Backends
//   macOS  Accelerate with ACCELERATE_NEW_LAPACK (LAPACK 3.9+ symbols), LP64.
//          Link with -framework Accelerate. Do not define
//          ACCELERATE_LAPACK_ILP64: this header uses 32-bit integers.
//   Linux  OpenBLAS or MKL, LP64 (32-bit integers). The Fortran prototypes
//          are declared here, every argument by pointer, with the hidden
//          trailing size_t length for each CHARACTER argument (porting note 15).
//          Link with -lopenblas, or MKL's LP64 line.
//   Define VENDOR_FORCE_FORTRAN_PROTOTYPES to use the generic Fortran
//   prototypes on macOS too. bench/vendor_openblas.cpp includes this header
//   with every LAPACK symbol renamed to the scipy-openblas32 exports
//   (scipy_dgeev_, ...), so that it can share a binary with reference LAPACK.
//
// Threading (read this before benchmarking)
//   The vendor library must run SINGLE-THREADED inside the pool. Otherwise
//   every call spawns its own BLAS threads and the pool oversubscribes the
//   cores. Set these before the process starts:
//       export VECLIB_MAXIMUM_THREADS=1   # Accelerate
//       export OPENBLAS_NUM_THREADS=1     # OpenBLAS
//       export MKL_NUM_THREADS=1          # MKL
//   (OpenBLAS and MKL read their variable when the library loads, so
//   setting it from main() is too late for them; vendor_set_single_threaded()
//   below is a best-effort convenience, mainly for Accelerate.)
//
// Never link this together with the reference LAPACK in one binary unless the
// vendor symbols are renamed (porting note 16): both export dgeev_.
// ===========================================================================

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__APPLE__) && !defined(VENDOR_FORCE_FORTRAN_PROTOTYPES)
#define VENDOR_LAPACK_ACCELERATE 1
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
// LP64 only: the public API below uses `int` for every integer argument.
static_assert(sizeof(__LAPACK_int) == sizeof(int),
              "vendor_eigvals.hpp needs LP64 Accelerate (do not define ACCELERATE_LAPACK_ILP64)");
#else
#define VENDOR_LAPACK_ACCELERATE 0
// Fortran ABI (porting note 15): all arguments by pointer, LOGICAL is int, and every
// CHARACTER argument is followed (after all other arguments) by a hidden size_t
// length. Same shapes as tests/common/fortran_ref.hpp, kept separate because
// this header must stay self-contained.
extern "C" {
double dlange_(const char* norm, const int* m, const int* n, const double* a, const int* lda,
               double* work, size_t norm_len);
void dlascl_(const char* type, const int* kl, const int* ku, const double* cfrom, const double* cto,
             const int* m, const int* n, double* a, const int* lda, int* info, size_t type_len);
void dgebal_(const char* job, const int* n, double* a, const int* lda, int* ilo, int* ihi,
             double* scale, int* info, size_t job_len);
void dgehrd_(const int* n, const int* ilo, const int* ihi, double* a, const int* lda, double* tau,
             double* work, const int* lwork, int* info);
void dlahqr_(const int* wantt, const int* wantz, const int* n, const int* ilo, const int* ihi,
             double* h, const int* ldh, double* wr, double* wi, const int* iloz, const int* ihiz,
             double* z, const int* ldz, int* info);
void dgeev_(const char* jobvl, const char* jobvr, const int* n, double* a, const int* lda,
            double* wr, double* wi, double* vl, const int* ldvl, double* vr, const int* ldvr,
            double* work, const int* lwork, int* info, size_t jobvl_len, size_t jobvr_len);
}
#endif

// ---------------------------------------------------------------------------
// vendor_detail: one thin wrapper per vendor routine, hiding the Accelerate vs
// Fortran-ABI difference (hidden string lengths) so the algorithm below reads
// like DGEEV. No logic lives here.
// ---------------------------------------------------------------------------
namespace vendor_detail {

// DLANGE('M'): max |a_ij|. NaN propagates (reference DLANGE keeps a NaN), which
// vendor_eigvals_one uses as its non-finite-input test.
inline double dlange_max(int n, const double* a, int lda) {
  double dum = 0.0;
#if VENDOR_LAPACK_ACCELERATE
  return dlange_("M", &n, &n, a, &lda, &dum);
#else
  return dlange_("M", &n, &n, a, &lda, &dum, 1);
#endif
}

// DLASCL type 'G' (full matrix), CFROM -> CTO, an m-by-ncols block.
inline void dlascl_g(double cfrom, double cto, int m, int ncols, double* a, int lda) {
  const int kl = 0, ku = 0;
  int ierr = 0;
#if VENDOR_LAPACK_ACCELERATE
  dlascl_("G", &kl, &ku, &cfrom, &cto, &m, &ncols, a, &lda, &ierr);
#else
  dlascl_("G", &kl, &ku, &cfrom, &cto, &m, &ncols, a, &lda, &ierr, 1);
#endif
}

inline void dgebal_b(int n, double* a, int lda, int& ilo, int& ihi, double* scale, int& info) {
#if VENDOR_LAPACK_ACCELERATE
  dgebal_("B", &n, a, &lda, &ilo, &ihi, scale, &info);
#else
  dgebal_("B", &n, a, &lda, &ilo, &ihi, scale, &info, 1);
#endif
}

inline void dgehrd(int n, int ilo, int ihi, double* a, int lda, double* tau, double* work,
                   int lwork, int& info) {
  dgehrd_(&n, &ilo, &ihi, a, &lda, tau, work, &lwork, &info);
}

// DLAHQR with WANTT = WANTZ = .FALSE.; Z is not referenced, so a dummy is fine.
inline void dlahqr_eigvals(int n, int ilo, int ihi, double* h, int ldh, double* wr, double* wi,
                           int& info) {
  const int wantt = 0, wantz = 0, ldz = 1;
  double zdummy = 0.0;
  dlahqr_(&wantt, &wantz, &n, &ilo, &ihi, h, &ldh, wr, wi, &ilo, &ihi, &zdummy, &ldz, &info);
}

inline void dgeev_nn(int n, double* a, int lda, double* wr, double* wi, double* work, int lwork,
                     int& info) {
  const int one = 1;
  double dummy = 0.0;
#if VENDOR_LAPACK_ACCELERATE
  dgeev_("N", "N", &n, a, &lda, wr, wi, &dummy, &one, &dummy, &one, work, &lwork, &info);
#else
  dgeev_("N", "N", &n, a, &lda, wr, wi, &dummy, &one, &dummy, &one, work, &lwork, &info, 1, 1);
#endif
}

// Per-thread cache of "n -> workspace query result", so the one-time workspace
// queries are not repeated for every matrix of a batch. The vendor result for a
// given n never changes, so a one-entry cache per thread is enough.
struct LworkCache {
  int n = -1;
  int lwork = 0;
};

}  // namespace vendor_detail

// ---------------------------------------------------------------------------
// vendor_set_single_threaded: best-effort "vendor library, one thread per call"
//
// Refs:    [LUG99]
//
// Sets VECLIB_MAXIMUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1.
// This only helps libraries that read the variable lazily (Accelerate does,
// at its first call); OpenBLAS and MKL need the variable in the environment
// before the process starts (or their own set_num_threads call).
// ---------------------------------------------------------------------------
inline void vendor_set_single_threaded() {
#if defined(_WIN32)
  _putenv_s("VECLIB_MAXIMUM_THREADS", "1");
  _putenv_s("OPENBLAS_NUM_THREADS", "1");
  _putenv_s("MKL_NUM_THREADS", "1");
#else
  ::setenv("VECLIB_MAXIMUM_THREADS", "1", 1);
  ::setenv("OPENBLAS_NUM_THREADS", "1", 1);
  ::setenv("MKL_NUM_THREADS", "1", 1);
#endif
}

// ---------------------------------------------------------------------------
// vendor_dgehrd_lwork: DGEHRD's optimal LWORK for an N x N problem
//
// Fortran: SRC/dgehrd.f:228-237 (the LWORK = -1 query; LWKOPT = N*NB + TSIZE)
// Refs:    [LUG99]
//
// Queried once per thread and N. The query uses ILO = 1, IHI = N, the worst
// case: DGEEV's own workspace comment (SRC/dgeev.f:264-271) does the same, since
// ILO and IHI are not known until DGEBAL has run.
// ---------------------------------------------------------------------------
inline int vendor_dgehrd_lwork(int n) {
  thread_local vendor_detail::LworkCache cache;
  const int nn = n > 1 ? n : 1;
  if (cache.n != n) {
    double w = 0.0, dummy = 0.0;  // LWORK = -1 reads no array, but pass valid pointers anyway
    int info = 0;
    vendor_detail::dgehrd(nn, 1, nn, &dummy, nn, &dummy, &w, -1, info);
    // DGEHRD refuses any LWORK < max(1,N) (dgehrd.f:221), so never go below it.
    cache.lwork = std::max(nn, static_cast<int>(w));
    cache.n = n;
  }
  return cache.lwork;
}

// ---------------------------------------------------------------------------
// vendor_eigvals_workspace: doubles of workspace vendor_eigvals_one needs
//
// Fortran: SRC/dgeev.f:363-372 (IBAL, ITAU, IWRK: scale, tau, then DGEHRD work)
// Refs:    [LUG99]
//
// Layout of the workspace passed to vendor_eigvals_one:
//     scale[n] | tau[n] | DGEHRD work[vendor_dgehrd_lwork(n)]
// The same layout as dgeev_eigvals_workspace except that
// the last block is DGEHRD's optimal size instead of n.
// ---------------------------------------------------------------------------
inline int vendor_eigvals_workspace(int n) {
  const int nn = n > 1 ? n : 1;
  return 2 * nn + vendor_dgehrd_lwork(n);
}

// ---------------------------------------------------------------------------
// vendor_eigvals_one: DGEEV('N','N') eigenvalue path from vendor routines
//
// Fortran: SRC/dgeev.f:338-372, SRC/dgeev.f:430-437, SRC/dgeev.f:517-533,
//          SRC/dhseqr.f:424-466
// Refs:    [LUG99] DGEEV driver; [BBM02] DHSEQR/DLAHQR crossover
//
// The steps, in DGEEV's order:
//   1. DLANGE('M') and DLASCL when max|a_ij| is outside [SMLNUM, BIGNUM];
//   2. DGEBAL('B');
//   3. DGEHRD (it zeroes TAU outside ILO..IHI-1 itself, porting note 11);
//   4. DHSEQR('E','N') replaced by its own steps (porting note 12): copy the
//      eigenvalues DGEBAL isolated, return early when ILO == IHI, otherwise
//      DLAHQR at every N (deviation 1: no DLAQR0 here);
//   5. undo the scaling on WR/WI (porting note 13).
//
// Differences from reference DGEEV, matching deviations 1, 3, 4 of the port:
//   * DLAHQR is used at every N; a DLAHQR failure returns info > 0 instead of
//     being rescued by DLAQR0. vendor_eigvals_batched does the rescue.
//   * Non-finite input returns info = -4 (DGEEV's argument number for A).
//     Reference DGEEV would call DGEBAL, whose NaN check raises XERBLA.
//
// Returns info: 0 on success; > 0 means DLAHQR failed and eigenvalues
// INFO+1..N converged (as DGEEV); -3 n < 0; -4 non-finite A; -5 lda < max(1,n).
// A is overwritten (balanced, then Hessenberg). work has
// vendor_eigvals_workspace(n) doubles.
// ---------------------------------------------------------------------------
inline int vendor_eigvals_one(int n, double* a, int lda, double* wr, double* wi, double* work) {
  if (n < 0) return -3;
  if (lda < (n > 1 ? n : 1)) return -5;
  if (n == 0) return 0;  // dgeev.f:335 quick return

  // Workspace layout (dgeev.f:363-370): IBAL = 1, ITAU = IBAL+N, IWRK = ITAU+N.
  double* scale = work;
  double* tau = work + n;
  double* hwork = work + 2 * static_cast<std::ptrdiff_t>(n);
  const int lwork = vendor_dgehrd_lwork(n);

  // dgeev.f:338-345 machine constants, in DGEEV's own order. DLAMCH('P') is
  // DBL_EPSILON, DLAMCH('S') is DBL_MIN (porting note 2); no vendor DLAMCH call so
  // the constants are the same on every backend.
  const double eps = DBL_EPSILON;
  double smlnum = DBL_MIN;
  double bignum = 1.0 / smlnum;
  smlnum = std::sqrt(smlnum) / eps;
  bignum = 1.0 / smlnum;

  // dgeev.f:346-356 scale A if its max element is outside [SMLNUM, BIGNUM].
  const double anrm = vendor_detail::dlange_max(n, a, lda);
  // Deviation 4: a NaN anywhere makes ANRM NaN and an Inf makes it Inf, so one
  // comparison (false for NaN) catches both before any vendor routine can hit
  // XERBLA or loop on garbage.
  if (!(anrm <= DBL_MAX)) return -4;
  bool scalea = false;
  double cscale = 0.0;
  if (anrm > 0.0 && anrm < smlnum) {
    scalea = true;
    cscale = smlnum;
  } else if (anrm > bignum) {
    scalea = true;
    cscale = bignum;
  }
  if (scalea) vendor_detail::dlascl_g(anrm, cscale, n, n, a, lda);  // dgeev.f:357-358

  // dgeev.f:364 balance (permute and scale); IERR is ignored by DGEEV, and it
  // cannot be -3 here because A is finite.
  int ilo = 1, ihi = n, ierr = 0;
  vendor_detail::dgebal_b(n, a, lda, ilo, ihi, scale, ierr);

  // dgeev.f:371-372 Hessenberg reduction. The Householder vectors left below
  // the subdiagonal are never read by DLAHQR.
  vendor_detail::dgehrd(n, ilo, ihi, a, lda, tau, hwork, lwork, ierr);

  // dgeev.f:431-436 -> dhseqr.f:424-466, eigenvalues only.
  int info = 0;
  for (int i = 1; i <= ilo - 1; ++i) {  // dhseqr.f:424-431 isolated eigenvalues
    wr[i - 1] = a[(i - 1) + static_cast<std::ptrdiff_t>(i - 1) * lda];
    wi[i - 1] = 0.0;
  }
  for (int i = ihi + 1; i <= n; ++i) {
    wr[i - 1] = a[(i - 1) + static_cast<std::ptrdiff_t>(i - 1) * lda];
    wi[i - 1] = 0.0;
  }
  if (ilo == ihi) {  // dhseqr.f:442-446 a single active eigenvalue
    wr[ilo - 1] = a[(ilo - 1) + static_cast<std::ptrdiff_t>(ilo - 1) * lda];
    wi[ilo - 1] = 0.0;
  } else {  // dhseqr.f:464 DLAHQR at every N (deviation 1)
    vendor_detail::dlahqr_eigvals(n, ilo, ihi, a, lda, wr, wi, info);
  }

  // dgeev.f:517-533 undo scaling (porting note 13). The eigenvalues INFO+1..N are the
  // converged ones; with INFO > 0 the isolated ones 1..ILO-1 were also stored
  // before the failure and are scaled too. M = 0 is skipped: DLASCL returns
  // immediately for it, so the result is the same.
  if (scalea) {
    const int m = n - info;
    if (m > 0) {
      vendor_detail::dlascl_g(cscale, anrm, m, 1, wr + info, m > 1 ? m : 1);
      vendor_detail::dlascl_g(cscale, anrm, m, 1, wi + info, m > 1 ? m : 1);
    }
    if (info > 0 && ilo - 1 > 0) {
      vendor_detail::dlascl_g(cscale, anrm, ilo - 1, 1, wr, n);
      vendor_detail::dlascl_g(cscale, anrm, ilo - 1, 1, wi, n);
    }
  }
  return info;
}

// ---------------------------------------------------------------------------
// vendor_dgeev_one: plain vendor DGEEV('N','N'), the rescue and the benchmark
//
// Fortran: SRC/dgeev.f:430-437 (the eigenvalues-only branch)
// Refs:    [LUG99]; [BBM02] DLAQR0 fallback inside DHSEQR
//
// Unlike vendor_eigvals_one, this uses the vendor's own DHSEQR, so for N above
// its crossover it runs the multishift DLAQR0, and a DLAHQR failure is
// rescued by DLAQR0 (dhseqr.f:466-503). It is slower, which is why it is only the
// rescue path. A is overwritten. Workspace is a per-thread buffer, grown on
// demand, so the call has no allocation after the first time at a given N.
//
// Returns the vendor's info (0 ok; > 0 failed to converge; < 0 bad argument).
// ---------------------------------------------------------------------------
inline int vendor_dgeev_one(int n, double* a, int lda, double* wr, double* wi) {
  if (n < 0) return -3;
  if (lda < (n > 1 ? n : 1)) return -5;
  if (n == 0) return 0;
  thread_local vendor_detail::LworkCache cache;
  thread_local std::vector<double> buf;
  int info = 0;
  if (cache.n != n) {
    double w = 0.0, dummy = 0.0;  // dgeev.f:274-319: LWORK = -1 returns MAXWRK in WORK(1)
    vendor_detail::dgeev_nn(n, &dummy, n, &dummy, &dummy, &w, -1, info);
    cache.lwork = std::max(3 * n, static_cast<int>(w));  // MINWRK = 3N for 'N','N'
    cache.n = n;
  }
  if (buf.size() < static_cast<std::size_t>(cache.lwork)) buf.resize(cache.lwork);
  vendor_detail::dgeev_nn(n, a, lda, wr, wi, buf.data(), cache.lwork, info);
  return info;
}

// ---------------------------------------------------------------------------
// vendor_eigvals_batched_ex: the thread pool over vendor_eigvals_one
//
// Fortran: SRC/dhseqr.f:464-503 (the DLAQR0 rescue after a DLAHQR failure)
// Refs:    [LUG99]; [BBM02]
//
// Matrix b lives at a + b*stride_a (leading dimension lda); its eigenvalues go
// to wr + b*stride_w and wi + b*stride_w. A is overwritten.
//
//   * A std::thread pool pulls matrices one at a time from an atomic counter
//     (the cost per matrix varies with the number of QR iterations).
//     num_threads = 0 means hardware concurrency; the calling thread is one of
//     the workers, and with one thread nothing is spawned.
//   * Each worker has its own workspace and a saved copy of the matrix it is
//     working on. When vendor_eigvals_one fails to converge (info > 0), the
//     matrix is recomputed from the copy with vendor_dgeev_one, whose DHSEQR
//     rescues it with DLAQR0 (deviation 3).
//   * info[b] (if info != nullptr) is the final info after any rescue: 0, the
//     vendor DGEEV's info if it failed too, or the negative argument code of
//     vendor_eigvals_one. A matrix with info < 0 (non-finite input or bad
//     arguments) is NOT sent to DGEEV: no algorithm can rescue it, and the
//     reference DGEEV would raise XERBLA on it.
//   * *num_rescued (if not nullptr) receives how many matrices needed the rescue.
//
// Returns the number of matrices that still have info != 0.
// ---------------------------------------------------------------------------
inline int vendor_eigvals_batched_ex(int batch, int n, double* a, int lda, std::ptrdiff_t stride_a,
                                     double* wr, double* wi, std::ptrdiff_t stride_w, int* info,
                                     int num_threads, int* num_rescued) {
  if (num_rescued) *num_rescued = 0;
  if (batch <= 0) return 0;

  int nthreads = num_threads > 0 ? num_threads : static_cast<int>(std::thread::hardware_concurrency());
  nthreads = std::max(1, std::min(nthreads, batch));

  // Allocate on the calling thread so an allocation failure is an ordinary
  // exception here, not a terminate() inside a worker.
  const std::size_t nn = n > 0 ? static_cast<std::size_t>(n) : 0;
  const int lw = vendor_eigvals_workspace(n);
  std::vector<std::vector<double>> work(nthreads, std::vector<double>(static_cast<std::size_t>(lw)));
  std::vector<std::vector<double>> saved(nthreads, std::vector<double>(nn * nn));

  std::atomic<int> next{0}, failing{0}, rescued{0};
  auto run = [&](int t) {
    double* w = work[t].data();
    double* copy = saved[t].data();
    for (;;) {
      const int b = next.fetch_add(1, std::memory_order_relaxed);
      if (b >= batch) break;
      double* ab = a + static_cast<std::ptrdiff_t>(b) * stride_a;
      double* wrb = wr + static_cast<std::ptrdiff_t>(b) * stride_w;
      double* wib = wi + static_cast<std::ptrdiff_t>(b) * stride_w;
      // Save the input: vendor_eigvals_one overwrites it, and the rescue needs it.
      for (std::size_t j = 0; j < nn; ++j)
        std::memcpy(copy + j * nn, ab + static_cast<std::ptrdiff_t>(j) * lda, nn * sizeof(double));
      int rc = vendor_eigvals_one(n, ab, lda, wrb, wib, w);
#ifdef VENDOR_EIGVALS_TEST_RESCUE_EVERY
      // Test hook: DLAHQR essentially never fails
      // on real inputs, so pretend every k-th matrix did, to run the rescue.
      if (rc == 0 && b % VENDOR_EIGVALS_TEST_RESCUE_EVERY == 0) rc = 1;
#endif
      if (rc > 0) {  // DLAHQR did not converge: let the vendor's DGEEV (DLAQR0) try
        rescued.fetch_add(1, std::memory_order_relaxed);
        rc = vendor_dgeev_one(n, copy, n, wrb, wib);
      }
      if (info) info[b] = rc;
      if (rc != 0) failing.fetch_add(1, std::memory_order_relaxed);
    }
  };

  std::vector<std::thread> pool;
  pool.reserve(nthreads - 1);
  for (int t = 1; t < nthreads; ++t) pool.emplace_back(run, t);
  run(0);
  for (auto& th : pool) th.join();

  if (num_rescued) *num_rescued = rescued.load();
  return failing.load();
}

// ---------------------------------------------------------------------------
// vendor_eigvals_batched: the batched entry point
//
// Refs:    [LUG99]
//
// Same contract as dgeev_eigvals_batched (include/lapack_cpp/batched_cpu.hpp),
// plus the automatic DGEEV rescue. Returns the number of matrices still failing.
// ---------------------------------------------------------------------------
inline int vendor_eigvals_batched(int batch, int n, double* a, int lda, std::ptrdiff_t stride_a,
                                  double* wr, double* wi, std::ptrdiff_t stride_w, int* info,
                                  int num_threads = 0) {
  return vendor_eigvals_batched_ex(batch, n, a, lda, stride_a, wr, wi, stride_w, info, num_threads,
                                   nullptr);
}
