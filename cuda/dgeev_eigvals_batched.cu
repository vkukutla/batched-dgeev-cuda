// Batched DGEEV eigenvalue path, one thread block per matrix, the
// matrix in dynamic shared memory. See dgeev_eigvals_batched.cuh for the API
// and the bit-identity contract.
//
// Build (bit-identical to the CPU core):
//   nvcc -std=c++17 -arch=sm_89 --fmad=false -I../include -c dgeev_eigvals_batched.cu
//
// Global-memory path: when the matrix does not fit the opt-in shared memory (n > 111 on the
// RTX 4070 SUPER) or Options::storage == kStorageGlobal, the same kernel body
// runs with H/scale/tau in per-block global scratch (template parameter GLOBAL).
//
// How the block works (T threads, n <= ~110):
//   serial pieces   thread 0 only, fenced by __syncthreads(): DGEBAL, DLARFG,
//                   dlahqr_reflector, dlahqr_deflate (DLANV2), DLASCL.
//   redundant       the shift computation reads H only, so every thread
//                   computes it itself (same code, same bits).
//   parallel        find_split / find_start: every index's test on its own
//                   thread, atomicMax of the index (max of ints: exact);
//                   apply_left per column, apply_right per row, DGEHD2's
//                   DGEMV/DGER split by the free index (rows for 'R', columns
//                   for 'L'): each thread runs the serial loop over the
//                   reduction index, so every dot product keeps its order.
// All control variables (i, l, m, kdefl, its) are derived identically by every
// thread from values read after a barrier, so every __syncthreads() is
// reached by all threads.
#include <cstdint>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

#include "dgeev_eigvals_batched.cuh"
#include "../include/lapack_cpp/lapack_cpp.hpp"
#include "../include/lapack_cpp/selftest.hpp"

namespace lapack_cpp {
namespace cuda {
namespace {

thread_local cudaError_t g_last_err = cudaSuccess;

int fail_cuda(cudaError_t e) {
  g_last_err = e;
  return kErrCuda;
}

inline int ld_for(int n) { return (n % 2 == 0) ? n + 1 : n; }  // odd: no bank conflicts

struct KArgs {
  int n, lda, ld, write_back;
  const double* a;
  double* a_out;
  std::ptrdiff_t stride_a;
  double* wr;
  double* wi;
  std::ptrdiff_t stride_w;
  int* info;
  double* scratch;  // global-storage variant: per-block H, scale, tau (else unused)
};


#ifdef DGEEV_GPU_PROFILE
__device__ unsigned long long g_prof[16];
#define PROF_T0(var) long long var = (tid == 0) ? clock64() : 0
#define PROF_ADD(idx, var) do { if (tid == 0) atomicAdd(&g_prof[idx], (unsigned long long)(clock64() - var)); } while (0)
#else
#define PROF_T0(var)
#define PROF_ADD(idx, var)
#endif

__global__ void k_fill_int(int* p, int count, int v) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) p[i] = v;
}

// x[0] * x[1] + x[2], compiled with this translation unit's flags (check_bit_identical_build). The operands
// come from memory, so the compiler cannot fold them: with x = (1 + 2^-30, 1 - 2^-30, -1) the product rounds
// to 1 and the result is 0, unless the multiply-add is contracted into an FMA, which gives -2^-60.
__global__ void k_fmad_probe(const double* x, double* y) { y[0] = x[0] * x[1] + x[2]; }

// ---------------------------------------------------------------------------
// Parallel DGEBAL scaling phase.
//
// dgebal.f:339-408 visits i = K..L in order; the decision for i (skip, or scale
// by the power of two F) is a pure function of (column i, row i, SCALE(i)) of the
// CURRENT matrix. Nothing changes until some i scales, so all i of the sweep
// decide in parallel (one thread each, speculatively) and the smallest i whose
// decision is "scale" is the first thing the serial code would have done. It is
// applied (row i by 1/F, then column i by F: exact power-of-two multiplies, in
// the Fortran's order), and the remaining i > that one decide again on the new
// matrix. Per matrix (dpr1_log4_jitter, n = 80) this replaces ~320 serial norm pairs by ~100 parallel windows (results/balancing_rounds.txt).
//
// Per thread, the norms are lapack_cpp::dnrm2's operations in the same order:
// the classification (ax > tbig, ax < tsml) is made on the IEEE bit pattern
// (non-negative doubles order like their bits), and the max for CA/RA (IDAMAX's
// value) is an integer max. A NaN bit pattern, or a NaN sum, hands the sweep to
// the verbatim serial code (bal_serial), so nothing depends on NaN handling here.
// ---------------------------------------------------------------------------
constexpr unsigned long long kAbsMask = 0x7FFFFFFFFFFFFFFFull;
constexpr unsigned long long kInfBits = 0x7FF0000000000000ull;
constexpr unsigned long long kTsmlBits = 0x2000000000000000ull;   // bits of 2^-511
constexpr unsigned long long kTbigBits = 0x5E50000000000000ull;   // bits of 2^486
static_assert(kTsmlBits == 0x2000000000000000ull, "2^-511 has biased exponent 1023-511 = 512 = 0x200");
static_assert(kTbigBits == 0x5E50000000000000ull, "2^486 has biased exponent 1023+486 = 1509 = 0x5E5");

__device__ inline unsigned long long abs_bits(double x) {
  return static_cast<unsigned long long>(__double_as_longlong(x)) & kAbsMask;
}

// lapack_cpp::dnrm2 (blas.hpp) for finite x; sets nan if a NaN is seen (result then unused).
__device__ double dnrm2_bits(int n, const double* x, int incx, bool& nan) {
  constexpr double ssml = 0x1p537;
  constexpr double sbig = 0x1p-538;
  constexpr double zero = 0.0, one = 1.0;
  constexpr double maxn = DBL_MAX;
  double scl = one, sumsq = zero;
  bool notbig = true;
  double asml = zero, amed = zero, abig = zero;
  int ix = 0;
  int i = 0;
  for (; i + 4 <= n; i += 4, ix += 4 * incx) {
    const double x0 = x[ix], x1 = x[ix + incx], x2 = x[ix + 2 * incx], x3 = x[ix + 3 * incx];
    const unsigned long long b0 = abs_bits(x0), b1 = abs_bits(x1), b2 = abs_bits(x2), b3 = abs_bits(x3);
    // all four mid-range (tsml <= ax <= tbig): the common case, pure amed chain
    if ((b0 - kTsmlBits) <= (kTbigBits - kTsmlBits) && (b1 - kTsmlBits) <= (kTbigBits - kTsmlBits) &&
        (b2 - kTsmlBits) <= (kTbigBits - kTsmlBits) && (b3 - kTsmlBits) <= (kTbigBits - kTsmlBits)) {
      const double a0 = ::fabs(x0), a1 = ::fabs(x1), a2 = ::fabs(x2), a3 = ::fabs(x3);
      amed = amed + a0 * a0;
      amed = amed + a1 * a1;
      amed = amed + a2 * a2;
      amed = amed + a3 * a3;
    } else {
      const unsigned long long bb[4] = {b0, b1, b2, b3};
      const double xx[4] = {x0, x1, x2, x3};
      for (int q = 0; q < 4; ++q) {
        const double ax = ::fabs(xx[q]);
        if (bb[q] > kInfBits) nan = true;
        if (bb[q] > kTbigBits) {
          const double t = ax * sbig;
          abig = abig + t * t;
          notbig = false;
        } else if (bb[q] < kTsmlBits) {
          if (notbig) {
            const double t = ax * ssml;
            asml = asml + t * t;
          }
        } else {
          amed = amed + ax * ax;
        }
      }
    }
  }
  for (; i < n; ++i, ix += incx) {
    const double ax = ::fabs(x[ix]);
    const unsigned long long b = abs_bits(ax);
    if (b > kInfBits) nan = true;
    if (b > kTbigBits) {
      const double t = ax * sbig;
      abig = abig + t * t;
      notbig = false;
    } else if (b < kTsmlBits) {
      if (notbig) {
        const double t = ax * ssml;
        asml = asml + t * t;
      }
    } else {
      amed = amed + ax * ax;
    }
  }
  if (abig > zero) {
    if ((amed > zero) || (amed > maxn) || (amed != amed)) abig = abig + (amed * sbig) * sbig;
    scl = one / sbig;
    sumsq = abig;
  } else if (asml > zero) {
    if ((amed > zero) || (amed > maxn) || (amed != amed)) {
      amed = ::sqrt(amed);
      asml = ::sqrt(asml) / ssml;
      double ymin, ymax;
      if (asml > amed) {
        ymin = amed;
        ymax = asml;
      } else {
        ymin = asml;
        ymax = amed;
      }
      scl = one;
      sumsq = ymax * ymax * (one + (ymin / ymax) * (ymin / ymax));
    } else {
      scl = one / ssml;
      sumsq = asml;
    }
  } else {
    scl = one;
    sumsq = amed;
  }
  return scl * ::sqrt(sumsq);
}

// The decision of dgebal.f:345-398 for index i on the current matrix. Returns 0 (skip),
// 1 (scale by f_out) or 2 (a NaN: use the serial code). `scale_i` is SCALE(i).
__device__ int bal_decide(const double* H, int ld, int k, int l, int n, int i, double scale_i, double& f_out) {
  constexpr double sclfac = 2.0, factor = 0.95;
  const double sfmin1 = mach::sfmin / mach::prec;
  const double sfmax1 = 1.0 / sfmin1;
  const double sfmin2 = sfmin1 * sclfac;
  const double sfmax2 = 1.0 / sfmin2;
  bool nan = false;
  const std::ptrdiff_t L = ld;
  double c = dnrm2_bits(l - k + 1, H + (k - 1) + (i - 1) * L, 1, nan);
  double r = dnrm2_bits(l - k + 1, H + (i - 1) + (k - 1) * L, ld, nan);
  unsigned long long mc = 0, mr = 0;
  for (int q = 0; q < l; ++q) {  // CA: max |a(1..L, i)|
    const unsigned long long b = abs_bits(H[q + (i - 1) * L]);
    mc = b > mc ? b : mc;
  }
  for (int q = k; q <= n; ++q) {  // RA: max |a(i, K..N)|
    const unsigned long long b = abs_bits(H[(i - 1) + (q - 1) * L]);
    mr = b > mr ? b : mr;
  }
  if (nan || mc > kInfBits || mr > kInfBits) {
    f_out = 0.0;
    return 2;
  }
  double ca = __longlong_as_double(static_cast<long long>(mc));
  double ra = __longlong_as_double(static_cast<long long>(mr));
  if (c == 0.0 || r == 0.0) return 0;
  const double sum = c + ca + r + ra;
  if (sum != sum) {
    f_out = 0.0;
    return 2;
  }
  double g = r / sclfac;
  double f = 1.0;
  const double s = c + r;
  while (c < g && dmax(dmax(f, c), ca) < sfmax2 && dmin(dmin(r, g), ra) > sfmin2) {
    f = f * sclfac;
    c = c * sclfac;
    ca = ca * sclfac;
    r = r / sclfac;
    g = g / sclfac;
    ra = ra / sclfac;
  }
  g = c / sclfac;
  while (g >= r && dmax(r, ra) < sfmax2 && dmin(dmin(dmin(f, c), g), ca) > sfmin2) {
    f = f / sclfac;
    c = c / sclfac;
    g = g / sclfac;
    ca = ca / sclfac;
    r = r * sclfac;
    ra = ra * sclfac;
  }
  if ((c + r) >= factor * s) return 0;
  if (f < 1.0 && scale_i < 1.0) {
    if (f * scale_i <= sfmin1) return 0;
  }
  if (f > 1.0 && scale_i > 1.0) {
    if (scale_i >= sfmax1 / f) return 0;
  }
  f_out = f;
  return 1;
}

// Verbatim dgebal.f:339-408 (lapack_cpp::dgebal's scaling loop), thread 0 only, for the
// rare NaN case. The first sweep starts at i_first; `noconv` carries whether an earlier part
// of that sweep already scaled something.
__device__ void bal_serial(double* a_, int lda, int n, int k, int l, double* scale, int i_first, bool noconv_in,
                           int& info) {
  const Mat a{a_, lda};
  constexpr double sclfac = 2.0, factor = 0.95;
  const double sfmin1 = mach::sfmin / mach::prec;
  const double sfmax1 = 1.0 / sfmin1;
  const double sfmin2 = sfmin1 * sclfac;
  const double sfmax2 = 1.0 / sfmin2;
  bool noconv = true;
  int istart = i_first;
  bool carry = noconv_in;
  while (noconv) {
    noconv = carry;
    carry = false;
    for (int i = istart; i <= l; ++i) {
      double c = dnrm2(l - k + 1, &a(k, i), 1);
      double r = dnrm2(l - k + 1, &a(i, k), lda);
      const int ica = idamax(l, &a(1, i), 1);
      double ca = ::fabs(a(ica, i));
      const int ira = idamax(n - k + 1, &a(i, k), lda);
      double ra = ::fabs(a(i, ira + k - 1));
      if (c == 0.0 || r == 0.0) continue;
      const double sum = c + ca + r + ra;
      if (sum != sum) {
        info = -3;
        return;
      }
      double g = r / sclfac;
      double f = 1.0;
      const double s = c + r;
      while (c < g && dmax(dmax(f, c), ca) < sfmax2 && dmin(dmin(r, g), ra) > sfmin2) {
        f = f * sclfac;
        c = c * sclfac;
        ca = ca * sclfac;
        r = r / sclfac;
        g = g / sclfac;
        ra = ra / sclfac;
      }
      g = c / sclfac;
      while (g >= r && dmax(r, ra) < sfmax2 && dmin(dmin(dmin(f, c), g), ca) > sfmin2) {
        f = f / sclfac;
        c = c / sclfac;
        g = g / sclfac;
        ca = ca / sclfac;
        r = r * sclfac;
        ra = ra * sclfac;
      }
      if ((c + r) >= factor * s) continue;
      if (f < 1.0 && scale[i - 1] < 1.0) {
        if (f * scale[i - 1] <= sfmin1) continue;
      }
      if (f > 1.0 && scale[i - 1] > 1.0) {
        if (scale[i - 1] >= sfmax1 / f) continue;
      }
      g = 1.0 / f;
      scale[i - 1] = scale[i - 1] * f;
      noconv = true;
      dscal(n - k + 1, g, &a(i, k), lda);
      dscal(l, f, &a(1, i), 1);
    }
    istart = k;
  }
}

// ---------------------------------------------------------------------------
// dlahqr_reflector with DLARFG specialised for the common case.
//
// The consumer GPU's FP64 pipe issues one warp instruction per ~19 cycles whatever the number of
// active lanes, so the thread-0 chain costs the SM pipe time for every instruction it executes, DSETP
// included. For x(1:nr-1) all in [tsml, tbig] (dnrm2: only the amed accumulator is used, and xnorm is
// then > 0) and a finite alpha, dlarfg's branches are all decided: the safmin loop cannot run
// (|beta| >= xnorm >= tsml > safmin), xnorm == 0 is false, the dscal quick return (da == 1) is the
// identity. What is left is the Fortran's arithmetic in the Fortran's order with the comparisons made
// on bit patterns. Anything else (tiny, huge, inf, NaN) takes the original dlarfg.
// ---------------------------------------------------------------------------
// lapack_cpp::dlarfg with dnrm2 replaced by dnrm2_bits (same value; a NaN hands back to dnrm2).
__device__ void dlarfg_bits(int n, double& alpha, double* x, int incx, double& tau) {
  if (n <= 1) {
    tau = 0.0;
    return;
  }
  bool nan = false;
  double xnorm = dnrm2_bits(n - 1, x, incx, nan);
  if (nan) xnorm = dnrm2(n - 1, x, incx);
  if (xnorm == 0.0) {
    tau = 0.0;
  } else {
    double beta = -fsign(dlapy2(alpha, xnorm), alpha);
    const double safmin = mach::sfmin / mach::eps;
    int knt = 0;
    if (::fabs(beta) < safmin) {
      const double rsafmn = 1.0 / safmin;
      do {
        knt = knt + 1;
        dscal(n - 1, rsafmn, x, incx);
        beta = beta * rsafmn;
        alpha = alpha * rsafmn;
      } while ((::fabs(beta) < safmin) && (knt < 20));
      xnorm = dnrm2(n - 1, x, incx);
      beta = -fsign(dlapy2(alpha, xnorm), alpha);
    }
    tau = (beta - alpha) / beta;
    dscal(n - 1, 1.0 / (alpha - beta), x, incx);
    for (int j = 1; j <= knt; ++j) beta = beta * safmin;
    alpha = beta;
  }
}

template <class HM>
__device__ inline void reflector_fast(const HM& h, int k, int m, int l, int i, double* v, double& t1, int& nr) {
  nr = imin(3, i - k + 1);
  if (k > m) {
    for (int j = 0; j < nr; ++j) v[j] = h(k + j, k - 1);
  }
  const double alpha = v[0];
  const unsigned long long ba = abs_bits(alpha);
  bool fast = ba < kInfBits;
  for (int j = 1; j < nr; ++j) fast = fast && (abs_bits(v[j]) - kTsmlBits) <= (kTbigBits - kTsmlBits);
  if (fast) {
    double amed = v[1] * v[1];  // 0 + ax*ax == ax*ax
    if (nr == 3) amed = amed + v[2] * v[2];
    const double xnorm = ::sqrt(amed);  // scl * sqrt(sumsq) with scl == 1
    double res;                         // dlapy2(alpha, xnorm)
    if (ba == 0ull) {
      res = xnorm;
    } else {
      const unsigned long long bx = abs_bits(xnorm);
      const double aa = ::fabs(alpha);
      const double w = ba >= bx ? aa : xnorm;
      const double z = ba >= bx ? xnorm : aa;
      const double q = z / w;
      res = w * ::sqrt(1.0 + q * q);
    }
    const double beta = -::copysign(res, alpha);
    // tau = (beta - alpha) / beta and 1 / (alpha - beta) are independent: lanes 0 and 1 of warp 0 both
    // run this code, each divides one pair in the SAME instruction sequence (one division's latency and
    // FP64 pipe time for both), and the quotients are exchanged by shuffle.
    const bool odd = (threadIdx.x & 1) != 0;
    const double q = (odd ? 1.0 : (beta - alpha)) / (odd ? (alpha - beta) : beta);
    t1 = __shfl_sync(0x3u, q, 0);
    const double rcp = __shfl_sync(0x3u, q, 1);
    v[1] = rcp * v[1];
    if (nr == 3) v[2] = rcp * v[2];
    v[0] = beta;
  } else {
    dlarfg(nr, v[0], v + 1, 1, t1);
  }
  __syncwarp(0x3u);  // lane 1 has read what lane 0 is about to overwrite
  if (threadIdx.x != 0) return;  // lane 1 only helped with the arithmetic
  if (k > m) {
    h(k, k - 1) = v[0];
    h(k + 1, k - 1) = 0.0;
    if (k < i - 1) h(k + 2, k - 1) = 0.0;
  } else if (m > l) {
    h(k, k - 1) = h(k, k - 1) * (1.0 - t1);
  }
}

// dlahqr_apply_left / dlahqr_apply_right (dlahqr.hpp) for the columns/rows j0, j0+T, ... <= jend of
// one thread, with t2 = t1*v2 and t3 = t1*v3 formed once per step instead of once per column
// (same operands, same operations: the same bits, two DMULs fewer per column).
__device__ inline void qr_apply_left(const Mat& h, int k, int nr, const double* v, double t1, int j0, int jend,
                                     int stride) {
  const double v2 = v[1], t2 = t1 * v2;
  if (nr == 3) {
    const double v3 = v[2], t3 = t1 * v3;
    for (int j = j0; j <= jend; j += stride) {
      const double sum = h(k, j) + v2 * h(k + 1, j) + v3 * h(k + 2, j);
      h(k, j) = h(k, j) - sum * t1;
      h(k + 1, j) = h(k + 1, j) - sum * t2;
      h(k + 2, j) = h(k + 2, j) - sum * t3;
    }
  } else if (nr == 2) {
    for (int j = j0; j <= jend; j += stride) {
      const double sum = h(k, j) + v2 * h(k + 1, j);
      h(k, j) = h(k, j) - sum * t1;
      h(k + 1, j) = h(k + 1, j) - sum * t2;
    }
  }
}

__device__ inline void qr_apply_right(const Mat& h, int k, int nr, const double* v, double t1, int j0, int jend,
                                      int stride) {
  const double v2 = v[1], t2 = t1 * v2;
  if (nr == 3) {
    const double v3 = v[2], t3 = t1 * v3;
    for (int j = j0; j <= jend; j += stride) {
      const double sum = h(j, k) + v2 * h(j, k + 1) + v3 * h(j, k + 2);
      h(j, k) = h(j, k) - sum * t1;
      h(j, k + 1) = h(j, k + 1) - sum * t2;
      h(j, k + 2) = h(j, k + 2) - sum * t3;
    }
  } else if (nr == 2) {
    for (int j = j0; j <= jend; j += stride) {
      const double sum = h(j, k) + v2 * h(j, k + 1);
      h(j, k) = h(j, k) - sum * t1;
      h(j, k + 1) = h(j, k + 1) - sum * t2;
    }
  }
}

// GLOBAL = false: H, scale, tau in dynamic shared memory. GLOBAL = true:
// the same arrays live in per-block global scratch (L2/L1 resident); the code is
// identical. __syncthreads() orders global as well as shared accesses among the
// threads of the block, and nothing else ever reads a block's scratch, so no
// __threadfence() is needed.
template <bool GLOBAL>
__global__ void k_dgeev_eigvals(KArgs g) {
  extern __shared__ double smem[];
  const int n = g.n, ld = g.ld, tid = threadIdx.x, T = blockDim.x;
  const std::ptrdiff_t mm = blockIdx.x;
  const double* ga = g.a + mm * g.stride_a;
  double* gwr = g.wr + mm * g.stride_w;
  double* gwi = g.wi + mm * g.stride_w;

  double* H = GLOBAL ? g.scratch + mm * (static_cast<std::ptrdiff_t>(n) * ld + 2 * static_cast<std::ptrdiff_t>(n))
                     : smem;             // n x n, leading dimension ld
  double* scale = H + static_cast<std::ptrdiff_t>(n) * ld;
  double* tau = scale + n;
  const Mat Hm{H, ld};

  __shared__ int s_k, s_m, s_flag, s_ilo, s_ihi, s_ierr, s_nr, s_lastv, s_lastc, s_balv[2];
  __shared__ unsigned long long s_max;
  __shared__ double s_v[3], s_t1;

  PROF_T0(t_all);
  if (tid == 0) {
    s_flag = 0;
    s_max = 0ull;
  }
  // Load A (coalesced along columns) into shared memory.
  for (int idx = tid; idx < n * n; idx += T) {
    const int i = idx % n, j = idx / n;
    H[i + static_cast<std::ptrdiff_t>(j) * ld] = ga[i + static_cast<std::ptrdiff_t>(j) * g.lda];
  }
  __syncthreads();

  // dgeev.f:348 ANRM and deviation 4. max is order independent; any entry that
  // is NaN or +-Inf (not fabs(x) <= DBL_MAX) sets the flag.
  {
    unsigned long long mx = 0ull;
    int bad = 0;
    for (int idx = tid; idx < n * n; idx += T) {
      const int i = idx % n, j = idx / n;
      const double x = ::fabs(H[i + static_cast<std::ptrdiff_t>(j) * ld]);
      if (!(x <= mach::ovfl)) {
        bad = 1;
      } else {
        const unsigned long long b = static_cast<unsigned long long>(__double_as_longlong(x));
        if (b > mx) mx = b;  // non-negative doubles order like their bits
      }
    }
    if (bad) atomicOr(&s_flag, 1);
    if (mx) atomicMax(&s_max, mx);
  }
  __syncthreads();

  int info = 0;
  if (s_flag) {
    info = -4;
    if (tid == 0) g.info[mm] = info;
    return;  // uniform
  }
  const double anrm = __longlong_as_double(static_cast<long long>(s_max));

  constexpr double smlnum_g = 0x1p-459;
  constexpr double bignum_g = 0x1p459;
  bool scalea = false;
  double cscale = 0.0;
  if (anrm > 0.0 && anrm < smlnum_g) {
    scalea = true;
    cscale = smlnum_g;
  } else if (anrm > bignum_g) {
    scalea = true;
    cscale = bignum_g;
  }

  PROF_ADD(1, t_all);
  PROF_T0(t_bal);
  if (tid == 0) {
    if (scalea) dlascl_g(anrm, cscale, n, n, H, ld);
    int ilo = 1, ihi = n, ierr = 0;
    PROF_T0(t_perm);
    dgebal('P', n, H, ld, ilo, ihi, scale, ierr);  // permutation, serial; scaling below, parallel
    PROF_ADD(12, t_perm);
    s_ilo = ilo;
    s_ihi = ihi;
    s_ierr = ierr;
  }
  __syncthreads();
  {
    // dgebal.f:339-408 (see bal_decide). k == l: the scaling loop cannot change anything.
    const int bk = s_ilo, bl = s_ihi;
    bool noconv = bk < bl;
    bool serial = false;
    int bpar = 0;
    while (noconv && !serial) {
      noconv = false;
      int i0 = bk;
      while (i0 <= bl) {
        int* const s_bal = &s_balv[bpar];  // alternate slots: the reset below never races a late reader
        bpar ^= 1;
        if (tid == 0) *s_bal = 0x7fffffff;
        __syncthreads();
        // One warp decides a window of 32 indices (the FP64 pipe charges per warp instruction, and a
        // scaling index is found within a few indices on average); no event in the window: next window.
        const int iend = imin(bl, i0 + 31);
        for (int i = i0 + tid; i <= iend; i += T) {
          double f;
          if (bal_decide(H, ld, bk, bl, n, i, scale[i - 1], f) != 0) {
            tau[i - 1] = f;  // f == 0: NaN seen, serial code (tau is free until DGEHRD)
            atomicMin(s_bal, i);
          }
        }
        __syncthreads();
        const int first = *s_bal;
        if (first == 0x7fffffff) {
          i0 = iend + 1;
          continue;
        }
        const double f = tau[first - 1];
        if (f == 0.0) {
          if (tid == 0) {
            int ierr = 0;
            bal_serial(H, ld, n, bk, bl, scale, first, noconv, ierr);
            s_ierr = ierr;
          }
          serial = true;
          break;
        }
        if (tid == 0) scale[first - 1] = scale[first - 1] * f;
        const double gi = 1.0 / f;  // exact: f is a power of 2
        for (int j = bk + tid; j <= n; j += T) H[(first - 1) + static_cast<std::ptrdiff_t>(j - 1) * ld] *= gi;
        __syncthreads();
        for (int r = 1 + tid; r <= bl; r += T) H[(r - 1) + static_cast<std::ptrdiff_t>(first - 1) * ld] *= f;
        __syncthreads();
        noconv = true;
        i0 = first + 1;
      }
    }
  }
  __syncthreads();
  const int ilo = s_ilo, ihi = s_ihi;
  if (s_ierr != 0) {
    if (tid == 0) g.info[mm] = (s_ierr == -3 ? -4 : s_ierr);
    return;
  }

  PROF_ADD(2, t_bal);
  PROF_T0(t_hess);
  // dgehrd.f:249-254 TAU zeroing.
  for (int i = 1 + tid; i <= ilo - 1; i += T) tau[i - 1] = 0.0;
  for (int i = imax(1, ihi) + tid; i <= n - 1; i += T) tau[i - 1] = 0.0;
  __syncthreads();

  // ---- DGEHD2 (dgehd2.f:194) with DLARF1F split by the free index --------
  for (int i = ilo; i <= ihi - 1; ++i) {
    // DLARFG + the trailing-zero scan and ILADLR for the 'R' application.
    if (tid == 0) {
      dlarfg_bits(ihi - i, Hm(i + 1, i), &Hm(imin(i + 2, n), i), 1, tau[i - 1]);
      const double t = tau[i - 1];
      int lastv = 1, lastc = 0;
      if (t != 0.0) {
        lastv = ihi - i;                       // dlarf1f 'R': LASTV = N
        while (lastv > 1 && Hm(i + 1 + (lastv - 1), i) == 0.0) lastv = lastv - 1;
        lastc = iladlr(ihi, lastv, &Hm(1, i + 1), ld);
      }
      s_lastv = lastv;
      s_lastc = lastc;
    }
    __syncthreads();
    {
      const double t = tau[i - 1];
      const int lastv = s_lastv, lastc = s_lastc;
      if (lastc != 0) {
        const double* vv = &Hm(i + 2, i);          // V + INCV (only read if lastv > 1)
        double* c = &Hm(1, i + 1);                 // C
        if (lastv == 1) {
          const double da = 1.0 - t;               // DSCAL(LASTC, ONE-TAU, C, 1)
          if (da != 1.0)
            for (int r = tid; r < lastc; r += T) c[r] = da * c[r];
        } else {
          const double nt = -t;
          // DGER's per-column factor temp = nt * v(jc) is the same for every row; compute it once
          // per column (scale[] is dead after DGEBAL) and test v(jc) != 0 on the bit pattern.
          double* tv = scale;
          for (int jc = tid; jc < lastv - 1; jc += T) tv[jc] = nt * vv[jc];
          __syncthreads();
          for (int r = tid; r < lastc; r += T) {   // one row per thread
            double w = 0.0;                        // DGEMV 'N', BETA = 0
            for (int jc = 0; jc < lastv - 1; ++jc) {
              const double temp = 1.0 * vv[jc];
              w = w + temp * c[r + static_cast<std::ptrdiff_t>(1 + jc) * ld];
            }
            w = w + 1.0 * c[r];                    // DAXPY(LASTC, 1, C, WORK)
            c[r] = c[r] + nt * w;                  // DAXPY(LASTC, -TAU, WORK, C)
            for (int jc = 0; jc < lastv - 1; ++jc) {  // DGER
              if (abs_bits(vv[jc]) != 0ull) {      // vv[jc] != 0.0 (NaN included)
                double* p = &c[r + static_cast<std::ptrdiff_t>(1 + jc) * ld];
                *p = *p + w * tv[jc];
              }
            }
          }
        }
      }
    }
    __syncthreads();
    // Scans for the 'L' application (they see the updated C).
    if (tid == 0) {
      const double t = tau[i - 1];
      int lastv = 1, lastc = 0;
      if (t != 0.0) {
        lastv = ihi - i;                           // dlarf1f 'L': LASTV = M
        while (lastv > 1 && Hm(i + 1 + (lastv - 1), i) == 0.0) lastv = lastv - 1;
        lastc = iladlc(lastv, n - i, &Hm(i + 1, i + 1), ld);
      }
      s_lastv = lastv;
      s_lastc = lastc;
    }
    __syncthreads();
    {
      const double t = tau[i - 1];
      const int lastv = s_lastv, lastc = s_lastc;
      if (lastc != 0) {
        const double* vv = &Hm(i + 2, i);
        double* c = &Hm(i + 1, i + 1);
        if (lastv == 1) {
          const double da = 1.0 - t;               // DSCAL(LASTC, ONE-TAU, C, LDC)
          if (da != 1.0)
            for (int jj = tid; jj < lastc; jj += T) {
              double* p = c + static_cast<std::ptrdiff_t>(jj) * ld;
              *p = da * *p;
            }
        } else {
          const double nt = -t;
          for (int jj = tid; jj < lastc; jj += T) {  // one column per thread
            double* col = c + static_cast<std::ptrdiff_t>(jj) * ld;
            double temp = 0.0;                       // DGEMV 'T'
            for (int r = 0; r < lastv - 1; ++r) temp = temp + col[1 + r] * vv[r];
            double w = 0.0;
            w = w + 1.0 * temp;
            w = w + 1.0 * col[0];                    // DAXPY(LASTC, 1, C, LDC, WORK)
            col[0] = col[0] + nt * w;                // DAXPY(LASTC, -TAU, WORK, C, LDC)
            if (w != 0.0) {                          // DGER
              const double tmp = nt * w;
              for (int r = 0; r < lastv - 1; ++r) col[1 + r] = col[1 + r] + vv[r] * tmp;
            }
          }
        }
      }
    }
    __syncthreads();
  }

  PROF_ADD(3, t_hess);
  PROF_T0(t_qr);
  // ---- DHSEQR('E','N') -> DLAHQR(.FALSE., .FALSE.) ------------------------
  for (int i = 1 + tid; i <= ilo - 1; i += T) {
    gwr[i - 1] = Hm(i, i);
    gwi[i - 1] = 0.0;
  }
  for (int i = ihi + 1 + tid; i <= n; i += T) {
    gwr[i - 1] = Hm(i, i);
    gwi[i - 1] = 0.0;
  }

  int dinfo = 0;
  if (ilo == ihi) {
    if (tid == 0) {
      gwr[ilo - 1] = Hm(ilo, ilo);
      gwi[ilo - 1] = 0.0;
    }
  } else {
    // "Clear out the trash" (dlahqr.f:262-267).
    for (int j = ilo + tid; j <= ihi - 3; j += T) {
      Hm(j + 2, j) = 0.0;
      Hm(j + 3, j) = 0.0;
    }
    if (tid == 0 && ilo <= ihi - 2) Hm(ihi, ihi - 2) = 0.0;
    __syncthreads();

    const int nh = ihi - ilo + 1;
    const double ulp = mach::prec;
    const double smlnum = mach::sfmin * (static_cast<double>(nh) / ulp);
    const int itmax = 30 * imax(10, nh);
    int kdefl = 0;
    int i = ihi;
    const Mat Zm{nullptr, 1};

    for (;;) {                                    // label 20
      if (i < ilo) break;
      int l = ilo;
      bool split_off = false;
      for (int its = 0; its <= itmax; ++its) {
#ifdef DGEEV_GPU_PROFILE
        if (tid == 0) atomicAdd(&g_prof[11], 1ull);
#endif
        PROF_T0(t_sp);
        if (tid == 0) {
          s_k = l;
          s_m = l;
        }
        __syncthreads();
        for (int k = l + 1 + tid; k <= i; k += T)
          if (dlahqr_split_test(Hm, k, ilo, ihi, smlnum, ulp)) atomicMax(&s_k, k);
        __syncthreads();
        l = s_k;
        if (tid == 0 && l > ilo) Hm(l, l - 1) = 0.0;
        if (l >= i - 1) {
          split_off = true;
          break;
        }
        kdefl = kdefl + 1;
        const int i1 = l, i2 = i;
        PROF_ADD(5, t_sp);
        PROF_T0(t_st);

        double rt1r, rt1i, rt2r, rt2i;            // computed redundantly by every thread
        dlahqr_shifts(Hm, l, i, kdefl, rt1r, rt1i, rt2r, rt2i);

        // DO 50: every M's test in parallel, take the max, recompute V there.
        for (int m = l + tid; m <= i - 2; m += T) {
          double vloc[3];
          if (dlahqr_start_test(Hm, m, l, rt1r, rt1i, rt2r, rt2i, ulp, vloc)) atomicMax(&s_m, m);
        }
        __syncthreads();
        const int m = s_m;
        double v[3];
        dlahqr_start_test(Hm, m, l, rt1r, rt1i, rt2r, rt2i, ulp, v);

        PROF_ADD(6, t_st);
        for (int k = m; k <= i - 1; ++k) {        // DO 130
#ifdef DGEEV_GPU_PROFILE
          if (tid == 0) atomicAdd(&g_prof[10], 1ull);
#endif
          PROF_T0(t_rf);
          if (tid < 2) {  // lanes 0 and 1 share the divisions (reflector_fast)
            double t1;
            int nr;
            reflector_fast(Hm, k, m, l, i, v, t1, nr);
            if (tid == 0) {
              s_v[0] = v[0];
              s_v[1] = v[1];
              s_v[2] = v[2];
              s_t1 = t1;
              s_nr = nr;
            }
          }
          __syncthreads();
          const int nr = s_nr;
          const double t1 = s_t1;
          double vv[3] = {s_v[0], s_v[1], s_v[2]};
          PROF_ADD(7, t_rf);
          PROF_T0(t_lf);
          qr_apply_left(Hm, k, nr, vv, t1, k + tid, i2, T);
          __syncthreads();
          PROF_ADD(8, t_lf);
          PROF_T0(t_rt);
          const int jhi = imin(k + 3, i);
          qr_apply_right(Hm, k, nr, vv, t1, i1 + tid, jhi, T);
          __syncthreads();
          PROF_ADD(9, t_rt);
        }
      }
      if (!split_off) {                           // hard ITMAX limit reached
        dinfo = i;
        break;
      }
      if (tid == 0)
        dlahqr_deflate(false, false, l, i, l, i, Hm, gwr, gwi, ilo, ihi, Zm);
      __syncthreads();
      kdefl = 0;
      i = l - 1;
    }
  }
  __syncthreads();
  PROF_ADD(4, t_qr);

  // dgeev.f:517-533 undo scaling (global memory, thread 0, rare).
  if (tid == 0) {
    if (scalea) {
      dlascl_g(cscale, anrm, n - dinfo, 1, gwr + dinfo, imax(n - dinfo, 1));
      dlascl_g(cscale, anrm, n - dinfo, 1, gwi + dinfo, imax(n - dinfo, 1));
      if (dinfo > 0) {
        dlascl_g(cscale, anrm, ilo - 1, 1, gwr, n);
        dlascl_g(cscale, anrm, ilo - 1, 1, gwi, n);
      }
    }
    g.info[mm] = dinfo;
  }
  PROF_ADD(0, t_all);
  if (g.write_back) {
    double* out = g.a_out + mm * g.stride_a;
    for (int idx = tid; idx < n * n; idx += T) {
      const int i = idx % n, j = idx / n;
      out[i + static_cast<std::ptrdiff_t>(j) * g.lda] = H[i + static_cast<std::ptrdiff_t>(j) * ld];
    }
  }
}

// ---------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------
struct Plan {
  bool use_global;
  int device, threads, blocks_per_launch, occ;  // occ: resident blocks per SM
  std::size_t bytes;
};

// Raises (never lowers) the dynamic shared memory limit of the shared-storage kernel on the current device.
// The limit is a property of the kernel function, not of a launch: setting it per call to that call's size
// would make two host threads that run different orders at the same time overwrite each other's value, and a
// launch that needs more than the last value fails with "invalid argument". Monotonic, under a mutex.
cudaError_t raise_dyn_smem(std::size_t bytes) {
  static std::mutex m;
  static int cur[64] = {0};
  int dev = 0;
  cudaError_t e = cudaGetDevice(&dev);
  if (e != cudaSuccess) return e;
  if (dev < 0 || dev >= 64) return cudaFuncSetAttribute(k_dgeev_eigvals<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
  std::lock_guard<std::mutex> lk(m);
  if (static_cast<int>(bytes) <= cur[dev]) return cudaSuccess;
  e = cudaFuncSetAttribute(k_dgeev_eigvals<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
  if (e == cudaSuccess) cur[dev] = static_cast<int>(bytes);
  return e;
}

// Common setup; returns 0 or a negative error code.
int make_plan(int n, int batch, const Options& opt, Plan& p) {
  int dev = opt.device;
  if (dev < 0) {
    cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess) return fail_cuda(e);
  }
  p.device = dev;
  p.bytes = dgeev_eigvals_shared_bytes(n);
  if (opt.storage < kStorageAuto || opt.storage > kStorageGlobal) return kErrBadArg;
  int optin = 0, nsm = 0;
  cudaError_t e = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  if (e != cudaSuccess) return fail_cuda(e);
  e = cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  if (e != cudaSuccess) return fail_cuda(e);
  cudaFuncAttributes fa;
  e = cudaFuncGetAttributes(&fa, k_dgeev_eigvals<false>);
  if (e != cudaSuccess) return fail_cuda(e);
  const bool fits = p.bytes + fa.sharedSizeBytes <= static_cast<std::size_t>(optin);
  if (opt.storage == kStorageShared && !fits) return kErrSharedMemory;
  // Storage policy (kStorageAuto), measured on the consumer RTX 4070 SUPER: the
  // FP64 pipe, not latency, limits a full GPU, and the shared path keeps only 1-2 blocks per SM for
  // n > ~48 (the matrix fills the 99 KB), against ~24 for the global path. Shared wins or ties up to
  // n = 48 and in the latency regime (the batch is one wave of resident shared blocks); the global path is faster for more
  // matrices than SMs from n ~ 48 on (1.3x at n = 64, 2.3x at n = 80, 2.1x at n = 100).
  // On GPUs with full-rate FP64 (FP32:FP64 at most 4:1; measured on an A100, 2:1) dependent
  // latency limits instead, and shared wins whenever two or more blocks fit per SM: 1.3x at
  // n = 64, 1.4x at n = 80, 1.25x at n = 100 (14,400 matrices). With one block per SM (n >= 111
  // on the A100) the global path's occupancy wins again for more matrices than SMs.
  constexpr int kAutoSharedMaxN = 48;
  int fp_ratio = 0;
  if (cudaDeviceGetAttribute(&fp_ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, dev) != cudaSuccess)
    fp_ratio = 0;
  const bool full_rate_fp64 = fp_ratio >= 1 && fp_ratio <= 4;
  bool want_global = opt.storage == kStorageGlobal;
  if (opt.storage == kStorageAuto) {
    want_global = !fits;
    if (fits && n > kAutoSharedMaxN) {
      // shared blocks resident per SM: when the whole batch fits in one wave, latency decides and
      // shared wins; with more waves the global path's occupancy wins (unless full-rate FP64, above).
      int occ_sh = 1;
      raise_dyn_smem(p.bytes);
      cudaFuncSetAttribute(k_dgeev_eigvals<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sh, k_dgeev_eigvals<false>, 64, p.bytes) != cudaSuccess ||
          occ_sh < 1)
        occ_sh = 1;
      want_global = !(full_rate_fp64 && occ_sh >= 2) &&
                    static_cast<long long>(batch) > static_cast<long long>(nsm) * occ_sh;
    }
  }
  p.use_global = want_global;
  if (p.use_global) p.bytes = 0;

  int T = opt.threads_per_block;
  if (T == 0) {
    // Measured best threads per block (sweep, 14,400 matrices unless noted).
    if (p.use_global) {
      if (n <= 90) T = batch >= 8 * nsm ? 32 : 96;  // small batches are latency bound: more threads help
      else if (n <= 128) T = 96;
      else if (n <= 256) T = 128;
      else T = 192;
    } else {
      T = n <= 48 ? 32 : n <= 72 ? 64 : n <= 90 ? 96 : 128;
    }
  } else if (T < 32 || T > 1024 || T % 32 != 0) {
    return kErrBadArg;
  }
  p.threads = T;

  int occ = 0;
  if (p.use_global) {
    // Carveout 25%: "all L1" (0) leaves room for only 7 resident blocks per SM at 32 threads, which
    // under-fills the FP64 pipe; 25% lets the register file limit (20 blocks) and is ~8% faster. More
    // shared memory does not help further.
    cudaFuncSetAttribute(k_dgeev_eigvals<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 25);
    e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_dgeev_eigvals<true>, T, 0);
  } else {
    e = raise_dyn_smem(p.bytes);
    if (e != cudaSuccess) return fail_cuda(e);
    cudaFuncSetAttribute(k_dgeev_eigvals<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_dgeev_eigvals<false>, T, p.bytes);
  }
  if (e != cudaSuccess) return fail_cuda(e);
  if (occ < 1) occ = 1;
  p.occ = occ;
  long long bpl = opt.blocks_per_launch;
  const bool auto_bpl = bpl <= 0;
  const long long wave = static_cast<long long>(nsm) * occ;  // blocks the device keeps resident at once
  bool can_raise = true;  // may a launch smaller than one wave be raised to a whole wave?
  if (bpl <= 0 && p.use_global) {
    // Global-storage cost model, measured on the consumer RTX 4070 SUPER (56 SMs,
    // T = 128, wall time of one launch of `b` blocks, all DPR1/random matrices):
    //   t(b) = t1 + k * max(0, b - nsm)
    //   t1: one matrix per SM, serial-latency bound: 21, 53, 145, 700 ms at
    //       n = 80, 128, 200, 400  (~ 21 ms * (n/80)^2.3)
    //   k : marginal cost of a further block: 0.1, 0.3, 0.9, 5 ms (~ 0.9 ms * (n/200)^2.2)
    // Target 0.25 s per launch; when even t1 exceeds it (n > ~220) run exactly one
    // block per SM (a single matrix cannot be split; n = 400 takes ~0.75 s, so the
    // 1 s bound holds up to n ~ 440).
    // The result is only the target SIZE of a launch. It is aligned to whole waves of resident
    // blocks below: a launch of wave + a few blocks runs those few blocks alone after the first
    // wave has finished (n = 128 on the A100: 665 blocks against 648 resident, 24 percent slower
    // than 648), and a launch of fewer blocks than a wave leaves SMs empty.
    const double t1 = 21e-3 * std::pow(n / 80.0, 2.3);
    const double k = 0.9e-3 * std::pow(n / 200.0, 2.2);
    double extra = (0.25 - t1) / k;
    if (extra < 0.0) extra = 0.0;
    if (extra > 1e6) extra = 1e6;
    bpl = static_cast<long long>(nsm) + static_cast<long long>(extra);
    // Display GPUs (kernel execution timeout, Windows WDDM ~2 s): do not raise a launch to a
    // wave whose modelled time exceeds ~1.2 s; the timeout would kill the process.
    int tmo = 0;
    if (cudaDeviceGetAttribute(&tmo, cudaDevAttrKernelExecTimeout, dev) == cudaSuccess && tmo != 0 &&
        t1 + k * static_cast<double>(wave > nsm ? wave - nsm : 0) > 1.2)
      can_raise = false;
  } else if (bpl <= 0) {
    // Aim at ~0.25 s per launch (display watchdog) from a cost model measured on
    // the consumer RTX 4070 SUPER: ~16 ms per 80x80 matrix per block, scaling
    // like n^3 with a floor for tiny n. Datacenter parts are several times faster.
    const double r = n / 80.0;
    double est = 16e-3 * r * r * r;
    if (est < 0.25e-3) est = 0.25e-3;
    double waves = std::floor(0.25 / est);  // whole waves
    if (waves < 1.0) waves = 1.0;
    if (waves > 1000.0) waves = 1000.0;
    bpl = static_cast<long long>(nsm) * occ * static_cast<long long>(waves);
  }
  if (bpl > 1 << 20) bpl = 1 << 20;
  if (auto_bpl) {  // whole waves; at least one unless the display timeout forbids it
    if (bpl >= wave) bpl = bpl / wave * wave;
    else if (can_raise) bpl = wave;
  }
  if (p.use_global) {  // per-block scratch is bounded to 512 MB per launch
    const long long per = static_cast<long long>(dgeev_eigvals_global_bytes(n));
    long long cap = (512ll << 20) / per;
    if (cap < 1) cap = 1;
    if (bpl > cap) bpl = (auto_bpl && cap >= wave) ? cap / wave * wave : cap;
  }
  p.blocks_per_launch = static_cast<int>(bpl);
  return 0;
}

// Shared body of the device entry points: launches the chunks (plan.blocks_per_launch
// blocks each); `scratch` holds plan.blocks_per_launch per-block arrays when
// plan.use_global.
int device_impl(int batch, int n, const double* d_a, int lda, std::ptrdiff_t stride_a, double* d_wr,
                double* d_wi, std::ptrdiff_t stride_w, int* d_info, const Options& opt,
                const Plan& plan, double* scratch, bool sync = true) {
  cudaError_t e;
  if (opt.device >= 0 && cudaSetDevice(plan.device) != cudaSuccess) return fail_cuda(cudaGetLastError());


  KArgs g;
  g.n = n;
  g.lda = lda;
  g.ld = ld_for(n);
  g.write_back = opt.write_back_a ? 1 : 0;
  g.stride_a = stride_a;
  g.stride_w = stride_w;
  g.scratch = scratch;
  static const bool trace = std::getenv("DGEEV_GPU_TRACE") != nullptr;
  for (int first = 0; first < batch; first += plan.blocks_per_launch) {
    const int cnt = batch - first < plan.blocks_per_launch ? batch - first : plan.blocks_per_launch;
    g.a = d_a + first * stride_a;
    g.a_out = const_cast<double*>(d_a) + first * stride_a;
    g.wr = d_wr + first * stride_w;
    g.wi = d_wi + first * stride_w;
    g.info = d_info + first;
    const auto t_launch = std::chrono::steady_clock::now();
    if (plan.use_global)
      k_dgeev_eigvals<true><<<cnt, plan.threads, 0, opt.stream>>>(g);
    else
      k_dgeev_eigvals<false><<<cnt, plan.threads, plan.bytes, opt.stream>>>(g);
    e = cudaGetLastError();
    if (e == cudaSuccess && sync) e = cudaStreamSynchronize(opt.stream);
    if (e != cudaSuccess) return fail_cuda(e);
    if (trace && sync)  // DGEEV_GPU_TRACE=1 in the environment: one line per launch (calibration aid)
      std::fprintf(stderr, "DGEEV_GPU_TRACE n=%d %s blocks=%d threads=%d occ=%d/SM launch %.1f ms\n", n,
                   plan.use_global ? "global" : "shared", cnt, plan.threads, plan.occ,
                   1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t_launch).count());
  }
  if (!sync) return 0;  // enqueue-only call: the caller synchronises the stream and reads info
  std::vector<int> h(static_cast<std::size_t>(batch));
  e = cudaMemcpy(h.data(), d_info, sizeof(int) * h.size(), cudaMemcpyDeviceToHost);
  if (e != cudaSuccess) return fail_cuda(e);
  int failed = 0;
  for (int v : h) failed += (v != 0);
  return failed;
}

}  // namespace

std::size_t dgeev_eigvals_shared_bytes(int n) {
  if (n < 1) return 0;
  return (static_cast<std::size_t>(n) * ld_for(n) + 2u * static_cast<std::size_t>(n)) * sizeof(double);
}

std::size_t dgeev_eigvals_global_bytes(int n) {
  return dgeev_eigvals_shared_bytes(n);  // same arrays, in global memory
}

int dgeev_eigvals_max_n(int device) {
  if (device < 0 && cudaGetDevice(&device) != cudaSuccess) return 0;
  int optin = 0;
  if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess)
    return 0;
  cudaFuncAttributes fa;
  if (cudaFuncGetAttributes(&fa, k_dgeev_eigvals<false>) != cudaSuccess) return 0;
  int n = 0;
  while (dgeev_eigvals_shared_bytes(n + 1) + fa.sharedSizeBytes <= static_cast<std::size_t>(optin)) ++n;
  return n;
}

int dgeev_eigvals_resident_blocks(int n, int batch, const Options& opt, int* blocks_per_launch) {
  if (n < 1 || batch < 1) return kErrBadArg;
  Plan plan;
  const int rc = make_plan(n, batch, opt, plan);
  if (rc != 0) return rc;
  int nsm = 0;
  if (cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, plan.device) != cudaSuccess) return kErrCuda;
  if (blocks_per_launch) *blocks_per_launch = plan.blocks_per_launch;
  return nsm * plan.occ;
}

cudaError_t last_cuda_error() { return g_last_err; }

int dgeev_eigvals_plan(int n, int batch, const Options& opt, KernelPlan* out) {
  if (n < 1 || batch < 1 || !out) return kErrBadArg;
  Plan plan;
  const int rc = make_plan(n, batch, opt, plan);
  if (rc != 0) return rc;
  int nsm = 0;
  if (cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, plan.device) != cudaSuccess) return kErrCuda;
  out->storage = plan.use_global ? kStorageGlobal : kStorageShared;
  out->threads_per_block = plan.threads;
  out->blocks_per_launch = plan.blocks_per_launch;
  out->resident_blocks = nsm * plan.occ;
  const long long nb = batch < plan.blocks_per_launch ? batch : plan.blocks_per_launch;
  out->scratch_bytes = plan.use_global ? dgeev_eigvals_global_bytes(n) * static_cast<std::size_t>(nb) : 0;
  return 0;
}

int dgeev_eigvals_batched_device_async(int batch, int n, const double* d_a, int lda, std::ptrdiff_t stride_a,
                                       double* d_wr, double* d_wi, std::ptrdiff_t stride_w, int* d_info,
                                       double* d_scratch, const Options& opt) {
  if (batch < 0) return kErrBadArg;
  if (batch == 0) return 0;
  if (n < 1 || lda < n || !d_a || !d_wr || !d_wi || !d_info) return kErrBadArg;
  Plan plan;
  int rc = make_plan(n, batch, opt, plan);
  if (rc != 0) return rc;
  if (plan.use_global && !d_scratch) return kErrBadArg;
  return device_impl(batch, n, d_a, lda, stride_a, d_wr, d_wi, stride_w, d_info, opt, plan, d_scratch, false);
}

#ifdef DGEEV_GPU_PROFILE
void print_profile(int matrices) {
  unsigned long long h[16];
  cudaMemcpyFromSymbol(h, g_prof, sizeof h);
  const char* nm[] = {"total", "load+anrm", "dgebal", "dgehd2", "qr", "find_split", "shifts+find_start",
                      "reflector(T0+bar)", "apply_left+bar", "apply_right+bar", "k-steps", "its", "dgebal permute(T0)"};
  for (int i = 0; i < 13; ++i)
    std::printf("  prof %-20s %12.0f cycles/matrix\n", nm[i], double(h[i]) / matrices);
}
#endif

int dgeev_eigvals_batched_device(int batch, int n, const double* d_a, int lda,
                                 std::ptrdiff_t stride_a, double* d_wr, double* d_wi,
                                 std::ptrdiff_t stride_w, int* d_info, const Options& opt) {
  if (batch < 0 || !d_info) return kErrBadArg;
  if (batch == 0) return 0;
  auto fill = [&](int v) {
    k_fill_int<<<(batch + 255) / 256, 256, 0, opt.stream>>>(d_info, batch, v);
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaStreamSynchronize(opt.stream);
    return e;
  };
  cudaError_t e;
  if (n < 0 || lda < (n > 1 ? n : 1)) {
    if ((e = fill(n < 0 ? -3 : -5)) != cudaSuccess) return fail_cuda(e);
    return batch;
  }
  if (n == 0) {
    if ((e = fill(0)) != cudaSuccess) return fail_cuda(e);
    return 0;
  }
  if (!d_a || !d_wr || !d_wi) return kErrBadArg;

  Plan plan;
  int rc = make_plan(n, batch, opt, plan);
  if (rc != 0) {
    if (rc == kErrSharedMemory || rc == kErrBadArg) fill(rc);
    return rc;
  }
  const std::size_t per = dgeev_eigvals_global_bytes(n);
  double* scratch = nullptr;
  if (plan.use_global) {
    const long long nb = batch < plan.blocks_per_launch ? batch : plan.blocks_per_launch;
    e = cudaMalloc(&scratch, per * static_cast<std::size_t>(nb));
    if (e != cudaSuccess) {
      fill(kErrCuda);
      return fail_cuda(e);
    }
  }
  rc = device_impl(batch, n, d_a, lda, stride_a, d_wr, d_wi, stride_w, d_info, opt, plan, scratch);
  cudaFree(scratch);
  return rc;
}

int dgeev_eigvals_batched(int batch, int n, double* a, int lda, std::ptrdiff_t stride_a,
                          double* wr, double* wi, std::ptrdiff_t stride_w, int* info,
                          const Options& opt) {
  if (batch < 0 || !info) return kErrBadArg;
  if (batch == 0) return 0;
  if (n < 0 || lda < (n > 1 ? n : 1)) {
    for (int m = 0; m < batch; ++m) info[m] = n < 0 ? -3 : -5;
    return batch;
  }
  if (n == 0) {
    for (int m = 0; m < batch; ++m) info[m] = 0;
    return 0;
  }
  if (!a || !wr || !wi) return kErrBadArg;

  Plan plan;
  int rc = make_plan(n, batch, opt, plan);
  if (rc != 0) {
    if (rc == kErrSharedMemory || rc == kErrBadArg)
      for (int m = 0; m < batch; ++m) info[m] = rc;
    return rc;
  }
  if (opt.device >= 0 && cudaSetDevice(plan.device) != cudaSuccess) return fail_cuda(cudaGetLastError());

  const std::size_t a_elems = static_cast<std::size_t>(lda) * n;  // compact device stride
  // Staging buffers: at most ~256 MB of matrices per chunk.
  long long cap = static_cast<long long>((256ull << 20) / (a_elems * sizeof(double)));
  if (cap < 1) cap = 1;
  int chunk = plan.blocks_per_launch < batch ? plan.blocks_per_launch : batch;
  if (chunk > cap) chunk = static_cast<int>(cap);
  const std::size_t a_row = (static_cast<std::size_t>(n) - 1) * lda + n;  // elements one matrix really owns
  double *da = nullptr, *dwr = nullptr, *dwi = nullptr;
  int* dinfo = nullptr;
  double* scratch = nullptr;
  auto cleanup = [&]() {
    cudaFree(da);
    cudaFree(dwr);
    cudaFree(dwi);
    cudaFree(dinfo);
    cudaFree(scratch);
  };
  cudaError_t e = cudaMalloc(&da, a_elems * chunk * sizeof(double));
  if (e == cudaSuccess && plan.use_global)
    e = cudaMalloc(&scratch, dgeev_eigvals_global_bytes(n) * static_cast<std::size_t>(chunk));
  if (e == cudaSuccess) e = cudaMalloc(&dwr, static_cast<std::size_t>(n) * chunk * sizeof(double));
  if (e == cudaSuccess) e = cudaMalloc(&dwi, static_cast<std::size_t>(n) * chunk * sizeof(double));
  if (e == cudaSuccess) e = cudaMalloc(&dinfo, sizeof(int) * chunk);
  if (e != cudaSuccess) {
    cleanup();
    return fail_cuda(e);
  }

  int failed = 0;
  Options o = opt;
  for (int first = 0; first < batch && e == cudaSuccess; first += chunk) {
    const int cnt = batch - first < chunk ? batch - first : chunk;
    const double* ha = a + first * stride_a;
    double* hwr = wr + first * stride_w;
    double* hwi = wi + first * stride_w;
    e = cudaMemcpy2DAsync(da, a_elems * sizeof(double), ha, stride_a * sizeof(double),
                          a_row * sizeof(double), cnt, cudaMemcpyHostToDevice, opt.stream);
    if (e == cudaSuccess)
      e = cudaMemcpy2DAsync(dwr, n * sizeof(double), hwr, stride_w * sizeof(double), n * sizeof(double),
                            cnt, cudaMemcpyHostToDevice, opt.stream);
    if (e == cudaSuccess)
      e = cudaMemcpy2DAsync(dwi, n * sizeof(double), hwi, stride_w * sizeof(double), n * sizeof(double),
                            cnt, cudaMemcpyHostToDevice, opt.stream);
    if (e == cudaSuccess) {
      int r = device_impl(cnt, n, da, lda, static_cast<std::ptrdiff_t>(a_elems), dwr, dwi, n, dinfo, o,
                          plan, scratch);
      if (r < 0) {
        cleanup();
        for (int m = 0; m < batch; ++m) info[m] = r;
        return r;
      }
    }
    if (e == cudaSuccess)
      e = cudaMemcpy2DAsync(hwr, stride_w * sizeof(double), dwr, n * sizeof(double), n * sizeof(double),
                            cnt, cudaMemcpyDeviceToHost, opt.stream);
    if (e == cudaSuccess)
      e = cudaMemcpy2DAsync(hwi, stride_w * sizeof(double), dwi, n * sizeof(double), n * sizeof(double),
                            cnt, cudaMemcpyDeviceToHost, opt.stream);
    if (e == cudaSuccess && opt.write_back_a)
      e = cudaMemcpy2DAsync(a + first * stride_a, stride_a * sizeof(double), da, a_elems * sizeof(double),
                            a_row * sizeof(double), cnt, cudaMemcpyDeviceToHost, opt.stream);
    if (e == cudaSuccess)
      e = cudaMemcpyAsync(info + first, dinfo, sizeof(int) * cnt, cudaMemcpyDeviceToHost, opt.stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(opt.stream);
    if (e == cudaSuccess)
      for (int m = 0; m < cnt; ++m) failed += (info[first + m] != 0);
  }
  cleanup();
  if (e != cudaSuccess) return fail_cuda(e);
  return failed;
}

int check_bit_identical_build(int device) {
  int bits = 0;
  // 1. The self-test matrices through both storage paths, one call per matrix.
  Options o;
  o.device = device;
  for (int storage : {kStorageShared, kStorageGlobal}) {
    o.storage = storage;
    for (int k = 0; k < selftest::kNumCases; ++k) {
      const int n = selftest::kCases[k].n;
      std::vector<double> a(static_cast<std::size_t>(n) * n), wr(n, 0.0), wi(n, 0.0);
      selftest::case_matrix(k, a.data());
      int info = 0;
      const int rc = dgeev_eigvals_batched(1, n, a.data(), n, static_cast<std::ptrdiff_t>(n) * n, wr.data(),
                                           wi.data(), n, &info, o);
      if (rc < 0) return rc;
      if (selftest::digest(n, wr.data(), wi.data(), info) != selftest::kCases[k].digest) bits |= kBuildDigest;
    }
  }
  // 2. The contraction probe.
  if (device >= 0 && cudaSetDevice(device) != cudaSuccess) return fail_cuda(cudaGetLastError());
  const double hx[3] = {1.0 + 0x1p-30, 1.0 - 0x1p-30, -1.0};
  double hy = 1.0;
  double* d = nullptr;
  cudaError_t e = cudaMalloc(&d, 4 * sizeof(double));
  if (e == cudaSuccess) e = cudaMemcpy(d, hx, sizeof hx, cudaMemcpyHostToDevice);
  if (e == cudaSuccess) {
    k_fmad_probe<<<1, 1>>>(d, d + 3);
    e = cudaGetLastError();
  }
  if (e == cudaSuccess) e = cudaMemcpy(&hy, d + 3, sizeof(double), cudaMemcpyDeviceToHost);
  cudaFree(d);
  if (e != cudaSuccess) return fail_cuda(e);
  if (hy != 0.0) bits |= kBuildFmad;
  return bits;
}

#ifdef LAPACK_CPP_TEST_REFLECTOR
// Test hook for tests/gpu/test_reflector_fast.cu: runs reflector_fast (the fast path of DLARFG and its fallback) on
// count vectors of length nr[c] in {2, 3} given as v_in[3c..3c+2] = (alpha, x_1, x_2), exactly as the QR sweep
// calls it (lanes 0 and 1 of a warp), and returns (beta, v_2, v_3, tau) in out[4c..4c+3]. Host pointers.
// Compiled only with -DLAPACK_CPP_TEST_REFLECTOR; it is appended here so that no earlier line number changes.
namespace {
struct ProbeH {
  double* p;
  __device__ double& operator()(int, int) const { return *p; }
};
__global__ void k_reflector_probe(const double* vin, const int* nr_in, double* out) {
  const int c = blockIdx.x;
  double v[3] = {vin[3 * c], vin[3 * c + 1], vin[3 * c + 2]};
  double dummy = 0.0, t1 = 0.0;
  int nr = 0;
  const ProbeH h{&dummy};
  // k = m = l = 1 and i = nr: the vector is taken from v, and no entry of h is read or written
  reflector_fast(h, 1, 1, 1, nr_in[c], v, t1, nr);
  if (threadIdx.x == 0) {
    out[4 * c] = v[0];
    out[4 * c + 1] = v[1];
    out[4 * c + 2] = nr == 3 ? v[2] : 0.0;
    out[4 * c + 3] = t1;
  }
}
}  // namespace

int test_reflector_fast(int count, const double* v_in, const int* nr, double* out) {
  double *dv = nullptr, *dout = nullptr;
  int* dn = nullptr;
  cudaError_t e = cudaMalloc(&dv, sizeof(double) * 3 * count);
  if (e == cudaSuccess) e = cudaMalloc(&dout, sizeof(double) * 4 * count);
  if (e == cudaSuccess) e = cudaMalloc(&dn, sizeof(int) * count);
  if (e == cudaSuccess) e = cudaMemcpy(dv, v_in, sizeof(double) * 3 * count, cudaMemcpyHostToDevice);
  if (e == cudaSuccess) e = cudaMemcpy(dn, nr, sizeof(int) * count, cudaMemcpyHostToDevice);
  if (e == cudaSuccess) {
    k_reflector_probe<<<count, 2>>>(dv, dn, dout);
    e = cudaGetLastError();
  }
  if (e == cudaSuccess) e = cudaMemcpy(out, dout, sizeof(double) * 4 * count, cudaMemcpyDeviceToHost);
  cudaFree(dv);
  cudaFree(dout);
  cudaFree(dn);
  return e == cudaSuccess ? 0 : -1;
}
#endif  // LAPACK_CPP_TEST_REFLECTOR

}  // namespace cuda
}  // namespace lapack_cpp
