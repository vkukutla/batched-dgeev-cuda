// Unit test: lapack_cpp::dgemm, dtrmm and dtrmv (blas3.hpp) vs the reference
// BLAS DGEMM, DTRMM and DTRMV, bit for bit.
//
// Refs:    [LAP12]
//
// Every call is run twice on identical copies of the arrays, once through the
// Fortran and once through the port, and the WHOLE allocation of the output
// (leading block, padding rows, stride gaps, tail guard) is compared as bytes.
// Inputs the reference must not read (padding, the other triangle, a unit
// diagonal, A and B when alpha == 0, C when beta == 0, columns behind a zero
// skip) are filled with a NaN or Inf, and the results are also checked to be
// free of NaN there, independently of the comparison.
//
// NaN inputs that do reach the arithmetic are a separate pass: there any NaN
// matches any NaN (tu::bits_equal_nan), because which of two NaN operands a
// commutative operation returns is the compiler's choice. The number of calls
// that differ in NaN bits only is printed.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "fortran_ref.hpp"
#include "lapack_cpp/blas.hpp"
#include "lapack_cpp/blas3.hpp"
#include "test_util.hpp"

extern "C" {
void dgemm_(const char* transa, const char* transb, const int* m, const int* n, const int* k,
            const double* alpha, const double* a, const int* lda, const double* b,
            const int* ldb, const double* beta, double* c, const int* ldc, size_t transa_len,
            size_t transb_len);
void dtrmm_(const char* side, const char* uplo, const char* transa, const char* diag,
            const int* m, const int* n, const double* alpha, const double* a, const int* lda,
            double* b, const int* ldb, size_t side_len, size_t uplo_len, size_t transa_len,
            size_t diag_len);
void dtrmv_(const char* uplo, const char* trans, const char* diag, const int* n,
            const double* a, const int* lda, double* x, const int* incx, size_t uplo_len,
            size_t trans_len, size_t diag_len);
}

namespace lc = lapack_cpp;
using tu::Rng;
using Vec = std::vector<double>;

namespace {

double from_bits(std::uint64_t u) {
  double d;
  std::memcpy(&d, &u, sizeof d);
  return d;
}
const double kPoison = from_bits(0x7ff8dead0000beefULL);  // quiet NaN with a payload
const double kSnan = from_bits(0x7ff4000000000123ULL);    // signalling NaN
const double kInf = std::numeric_limits<double>::infinity();

bool same_bytes(const Vec& a, const Vec& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}
long first_bit_diff(const Vec& a, const Vec& b) {
  for (std::size_t i = 0; i < a.size(); ++i)
    if (tu::bits_of(a[i]) != tu::bits_of(b[i])) return static_cast<long>(i);
  return -1;
}

// ---- element generators -----------------------------------------------------
enum Mode { kNormal, kSparse, kZeros, kSpecial, kWide, kNumModes };

double element(int mode, Rng& rng) {
  switch (mode) {
    case kNormal: return rng.normal();
    case kSparse:
      if (rng.uniform_int(0, 9) < 5) return rng.uniform_int(0, 1) ? 0.0 : -0.0;
      return rng.uniform_int(0, 4) == 0 ? (rng.uniform_int(0, 1) ? 1.0 : -1.0) : rng.normal();
    case kZeros: return rng.uniform_int(0, 1) ? 0.0 : -0.0;
    case kSpecial: {  // no NaN inputs: every NaN that appears is the default one
      const double v[] = {0.0,  -0.0,  0.0,   -0.0,   1.0,    -1.0,    0.5,     2.0,
                          kInf, -kInf, 1e308, -1e308, 1e-308, -1e-310, 4.9e-324, 1e-170};
      if (rng.uniform_int(0, 3) == 0) return rng.normal();
      return v[rng.uniform_int(0, 15)];
    }
    default: return rng.normal() * std::ldexp(1.0, rng.uniform_int(-600, 600));
  }
}

// ld x cols column-major array plus a tail guard. The m x cols leading block is
// random in the given mode; padding rows and the guard hold the poison NaN.
Vec make(int rows, int cols, int ld, int mode, Rng& rng) {
  const int l = std::max(ld, 1), c = std::max(cols, 0);
  Vec a(static_cast<std::size_t>(l) * c + 5, kPoison);
  for (int j = 0; j < c; ++j)
    for (int i = 0; i < rows && i < l; ++i) a[i + static_cast<std::size_t>(j) * l] = element(mode, rng);
  return a;
}

// True iff everything outside the m x n leading block still has its old bits.
bool outside_untouched(const Vec& before, const Vec& after, int m, int n, int ld) {
  for (std::size_t p = 0; p < before.size(); ++p) {
    const bool inside = ld > 0 && static_cast<int>(p % ld) < m && static_cast<int>(p / ld) < n;
    if (!inside && tu::bits_of(before[p]) != tu::bits_of(after[p])) return false;
  }
  return true;
}
bool block_has_nan(const Vec& a, int m, int n, int ld) {
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i)
      if (std::isnan(a[i + static_cast<std::size_t>(j) * ld])) return true;
  return false;
}

const double kScalars[] = {0.0, -0.0, 1.0, -1.0, 0.5, -2.7, 1.0 / 3.0};
double pick_scalar(Rng& rng) {
  if (rng.uniform_int(0, 7) == 7) return rng.normal();
  return kScalars[rng.uniform_int(0, 6)];
}

long g_gemm = 0, g_trmm = 0, g_trmv = 0;

// ===========================================================================
// dgemm
// ===========================================================================

struct Gemm {
  char ta, tb;
  int m, n, k, lda, ldb, ldc;
  double alpha, beta;
  Vec a, b, c;
};

// Allocate A, B and C for a problem. extra = padding rows.
Gemm make_gemm(char ta, char tb, int m, int n, int k, int ea, int eb, int ec, double alpha,
               double beta, int mode, Rng& rng) {
  Gemm p;
  p.ta = ta;
  p.tb = tb;
  p.m = m;
  p.n = n;
  p.k = k;
  p.alpha = alpha;
  p.beta = beta;
  const bool nota = lc::lsame(ta, 'N'), notb = lc::lsame(tb, 'N');
  const int ra = nota ? m : k, ca = nota ? k : m;
  const int rb = notb ? k : n, cb = notb ? n : k;
  p.lda = std::max(1, ra) + ea;
  p.ldb = std::max(1, rb) + eb;
  p.ldc = std::max(1, m) + ec;
  p.a = make(ra, ca, p.lda, mode, rng);
  p.b = make(rb, cb, p.ldb, mode, rng);
  p.c = make(m, n, p.ldc, mode, rng);
  return p;
}

// Runs both, compares the whole of C (and that A and B were not written).
// Returns the port's C.
Vec run_gemm(const Gemm& p, bool nan_pass = false, long* nan_only = nullptr) {
  Vec cr = p.c, cc = p.c, a = p.a, b = p.b;
  dgemm_(&p.ta, &p.tb, &p.m, &p.n, &p.k, &p.alpha, p.a.data(), &p.lda, p.b.data(), &p.ldb,
         &p.beta, cr.data(), &p.ldc, 1, 1);
  lc::dgemm(p.ta, p.tb, p.m, p.n, p.k, p.alpha, a.data(), p.lda, b.data(), p.ldb, p.beta,
            cc.data(), p.ldc);
  ++g_gemm;
  bool ok = same_bytes(cr, cc);
  if (nan_pass && !ok) {
    ok = tu::bits_equal_nan(cr.data(), cc.data(), cr.size());
    if (ok && nan_only) ++*nan_only;
  }
  CHECK(ok, "dgemm %c%c m=%d n=%d k=%d lda=%d ldb=%d ldc=%d alpha=%g beta=%g: first diff %ld",
        p.ta, p.tb, p.m, p.n, p.k, p.lda, p.ldb, p.ldc, p.alpha, p.beta, first_bit_diff(cr, cc));
  CHECK(same_bytes(a, p.a) && same_bytes(b, p.b), "dgemm wrote an input");
  return cc;
}

void test_dgemm_grid() {
  Rng rng(1001);
  const char opts[] = {'N', 'T', 'C', 'n', 't', 'c'};
  const int sizes[] = {0, 1, 2, 3, 5, 8};
  const double sc[] = {0.0, 1.0, -1.0, 0.7};
  for (char ta : opts)
    for (char tb : opts)
      for (int m : sizes)
        for (int n : sizes)
          for (int k : sizes)
            for (double alpha : sc)
              for (double beta : sc) {
                const double al = (alpha == 0.0 && rng.uniform_int(0, 1)) ? -0.0 : alpha;
                const double be = (beta == 0.0 && rng.uniform_int(0, 1)) ? -0.0 : beta;
                const Gemm p = make_gemm(ta, tb, m, n, k, rng.uniform_int(0, 3),
                                         rng.uniform_int(0, 3), rng.uniform_int(0, 3), al, be,
                                         rng.uniform_int(0, kNumModes - 1), rng);
                const Vec c = run_gemm(p);
                CHECK(outside_untouched(p.c, c, m, n, p.ldc), "dgemm wrote outside C");
              }
}

void test_dgemm_random() {
  Rng rng(1002);
  const char opts[] = {'N', 'T', 'C'};
  for (int rep = 0; rep < 6000; ++rep) {
    const int hi = rep % 50 == 0 ? 70 : 19;
    const Gemm p = make_gemm(opts[rng.uniform_int(0, 2)], opts[rng.uniform_int(0, 2)],
                             rng.uniform_int(0, hi), rng.uniform_int(0, hi),
                             rng.uniform_int(0, hi), rng.uniform_int(0, 4),
                             rng.uniform_int(0, 4), rng.uniform_int(0, 4), pick_scalar(rng),
                             pick_scalar(rng), rep % kNumModes, rng);
    run_gemm(p);
  }
}

// What the reference must not read: A and B when alpha == 0, C when
// beta == 0. Each is filled with the poison NaN.
void test_dgemm_unread() {
  Rng rng(1003);
  const char opts[] = {'N', 'T', 'C'};
  const int sizes[] = {1, 2, 3, 7};
  for (char ta : opts)
    for (char tb : opts)
      for (int m : sizes)
        for (int n : sizes)
          for (int k : {0, 1, 4}) {
            for (double alpha : {0.0, -0.0})
              for (double beta : {0.0, -0.0, 1.0, -1.0, 2.5}) {
                Gemm p = make_gemm(ta, tb, m, n, k, 1, 2, 1, alpha, beta, kNormal, rng);
                std::fill(p.a.begin(), p.a.end(), kPoison);
                std::fill(p.b.begin(), p.b.end(), kPoison);
                if (beta == 0.0) std::fill(p.c.begin(), p.c.end(), kPoison);
                const Vec c = run_gemm(p);
                CHECK(!block_has_nan(c, m, n, p.ldc), "dgemm alpha=0 read A, B or C");
              }
            for (double alpha : {1.0, -1.0, 0.3})
              for (double beta : {0.0, -0.0}) {
                Gemm p = make_gemm(ta, tb, m, n, k, 2, 1, 2, alpha, beta, kNormal, rng);
                std::fill(p.c.begin(), p.c.end(), kPoison);
                const Vec c = run_gemm(p);
                CHECK(!block_has_nan(c, m, n, p.ldc), "dgemm beta=0 read C");
                CHECK(outside_untouched(p.c, c, m, n, p.ldc), "dgemm wrote outside C");
              }
          }
}

// There is no zero skip on B in the 3.12 DGEMM: Inf in A must meet a zero in
// B and give NaN (alpha, beta finite), in every transpose combination.
void test_dgemm_no_zero_skip() {
  Rng rng(1004);
  for (char ta : {'N', 'T'})
    for (char tb : {'N', 'T'}) {
      Gemm p = make_gemm(ta, tb, 4, 3, 5, 1, 1, 1, 1.5, 0.5, kNormal, rng);
      for (double& v : p.a)
        if (!std::isnan(v)) v = kInf;
      for (double& v : p.b)
        if (!std::isnan(v)) v = 0.0;
      const Vec c = run_gemm(p);
      CHECK(block_has_nan(c, 4, 3, p.ldc), "0*Inf must reach C");
    }
}

// ===========================================================================
// dtrmm
// ===========================================================================

struct Trmm {
  char side, uplo, trans, diag;
  int m, n, lda, ldb;
  double alpha;
  Vec a, b;
};

// The unreferenced triangle of A, and its diagonal when diag = 'U', hold the
// poison NaN.
void poison_triangle(Vec& a, int na, int lda, char uplo, char diag) {
  const bool upper = lc::lsame(uplo, 'U'), unit = lc::lsame(diag, 'U');
  for (int j = 0; j < na; ++j)
    for (int i = 0; i < na; ++i)
      if ((upper ? i > j : i < j) || (unit && i == j)) a[i + static_cast<std::size_t>(j) * lda] = kPoison;
}

Trmm make_trmm(char side, char uplo, char trans, char diag, int m, int n, int ea, int eb,
               double alpha, int mode, Rng& rng) {
  Trmm p;
  p.side = side;
  p.uplo = uplo;
  p.trans = trans;
  p.diag = diag;
  p.m = m;
  p.n = n;
  p.alpha = alpha;
  const int na = lc::lsame(side, 'L') ? m : n;
  p.lda = std::max(1, na) + ea;
  p.ldb = std::max(1, m) + eb;
  p.a = make(na, na, p.lda, mode, rng);
  p.b = make(m, n, p.ldb, mode, rng);
  poison_triangle(p.a, na, p.lda, uplo, diag);
  return p;
}

Vec run_trmm(const Trmm& p, bool nan_pass = false, long* nan_only = nullptr) {
  Vec br = p.b, bc = p.b, a = p.a;
  dtrmm_(&p.side, &p.uplo, &p.trans, &p.diag, &p.m, &p.n, &p.alpha, p.a.data(), &p.lda,
         br.data(), &p.ldb, 1, 1, 1, 1);
  lc::dtrmm(p.side, p.uplo, p.trans, p.diag, p.m, p.n, p.alpha, a.data(), p.lda, bc.data(),
            p.ldb);
  ++g_trmm;
  bool ok = same_bytes(br, bc);
  if (nan_pass && !ok) {
    ok = tu::bits_equal_nan(br.data(), bc.data(), br.size());
    if (ok && nan_only) ++*nan_only;
  }
  CHECK(ok, "dtrmm %c%c%c%c m=%d n=%d lda=%d ldb=%d alpha=%g: first diff %ld", p.side, p.uplo,
        p.trans, p.diag, p.m, p.n, p.lda, p.ldb, p.alpha, first_bit_diff(br, bc));
  CHECK(same_bytes(a, p.a), "dtrmm wrote A");
  return bc;
}

const char kSides[] = {'L', 'R', 'l', 'r'};
const char kUplos[] = {'U', 'L', 'u', 'l'};
const char kTrans[] = {'N', 'T', 'C', 'n', 't', 'c'};
const char kDiags[] = {'U', 'N', 'u', 'n'};

void test_dtrmm_grid() {
  Rng rng(2001);
  const int sizes[] = {0, 1, 2, 3, 5, 8, 11};
  for (char side : kSides)
    for (char uplo : kUplos)
      for (char trans : kTrans)
        for (char diag : kDiags)
          for (int m : sizes)
            for (int n : sizes)
              for (double alpha : {0.0, 1.0, -1.0, 0.7}) {
                const double al = (alpha == 0.0 && rng.uniform_int(0, 1)) ? -0.0 : alpha;
                const int mode = rng.uniform_int(0, kNumModes - 1);
                const Trmm p = make_trmm(side, uplo, trans, diag, m, n, rng.uniform_int(0, 3),
                                         rng.uniform_int(0, 3), al, mode, rng);
                const Vec b = run_trmm(p);
                CHECK(outside_untouched(p.b, b, m, n, p.ldb), "dtrmm wrote outside B");
                if (mode == kNormal || mode == kSparse || mode == kZeros)
                  CHECK(!block_has_nan(b, m, n, p.ldb), "dtrmm read an unreferenced entry of A");
              }
}

void test_dtrmm_random() {
  Rng rng(2002);
  for (int rep = 0; rep < 20000; ++rep) {
    const int hi = rep % 100 == 0 ? 60 : 17;
    Trmm p = make_trmm(kSides[rng.uniform_int(0, 1)], kUplos[rng.uniform_int(0, 1)],
                       kTrans[rng.uniform_int(0, 2)], kDiags[rng.uniform_int(0, 1)],
                       rng.uniform_int(0, hi), rng.uniform_int(0, hi), rng.uniform_int(0, 4),
                       rng.uniform_int(0, 4), pick_scalar(rng), rep % kNumModes, rng);
    // Sometimes make alpha*A(k,k) exactly 1, the skip of the B*A**T forms.
    const int na = lc::lsame(p.side, 'L') ? p.m : p.n;
    if (rng.uniform_int(0, 3) == 0) {
      p.alpha = rng.uniform_int(0, 1) ? 2.0 : 1.0;
      if (!lc::lsame(p.diag, 'U'))
        for (int j = 0; j < na; ++j)
          if (rng.uniform_int(0, 1)) p.a[j + static_cast<std::size_t>(j) * p.lda] = 1.0 / p.alpha;
    }
    run_trmm(p);
  }
}

void test_dtrmm_unread() {
  Rng rng(2003);
  for (char side : {'L', 'R'})
    for (char uplo : {'U', 'L'})
      for (char trans : {'N', 'T', 'C'})
        for (char diag : {'U', 'N'})
          for (int m : {1, 2, 5, 9})
            for (int n : {1, 3, 6}) {
              // alpha == 0: neither A nor B is read.
              for (double alpha : {0.0, -0.0}) {
                Trmm p = make_trmm(side, uplo, trans, diag, m, n, 2, 2, alpha, kNormal, rng);
                std::fill(p.a.begin(), p.a.end(), kPoison);
                std::fill(p.b.begin(), p.b.end(), kPoison);
                const Vec b = run_trmm(p);
                CHECK(!block_has_nan(b, m, n, p.ldb), "dtrmm alpha=0 read A or B");
                CHECK(outside_untouched(p.b, b, m, n, p.ldb), "dtrmm wrote outside B");
              }
              const bool notrans = trans == 'N';
              if (side == 'L' && notrans) {
                // A row k of B that is zero: column k of A is skipped.
                Trmm p = make_trmm(side, uplo, trans, diag, m, n, 1, 1, 1.25, kNormal, rng);
                for (int k = 0; k < m; ++k) {
                  if (rng.uniform_int(0, 1)) continue;
                  for (int j = 0; j < n; ++j)
                    p.b[k + static_cast<std::size_t>(j) * p.ldb] = rng.uniform_int(0, 1) ? 0.0 : -0.0;
                  for (int i = 0; i < m; ++i) p.a[i + static_cast<std::size_t>(k) * p.lda] = kPoison;
                }
                const Vec b = run_trmm(p);
                CHECK(!block_has_nan(b, m, n, p.ldb), "dtrmm L,N: zero skip on B(k,j)");
              }
              if (side == 'R') {
                // Column s of B is Inf and every off-diagonal entry of A that
                // would carry it into another column is zero: the others stay
                // finite only if the A(k,j) == 0 skip is there.
                Trmm p = make_trmm(side, uplo, trans, diag, m, n, 1, 1, -0.5, kNormal, rng);
                const int s = rng.uniform_int(0, n - 1);
                for (int i = 0; i < m; ++i) p.b[i + static_cast<std::size_t>(s) * p.ldb] = kInf;
                for (int t = 0; t < n; ++t) {
                  const int row = notrans ? s : t, col = notrans ? t : s;
                  const bool stored = uplo == 'U' ? row < col : row > col;
                  if (stored)
                    p.a[row + static_cast<std::size_t>(col) * p.lda] = rng.uniform_int(0, 1) ? 0.0 : -0.0;
                }
                const Vec b = run_trmm(p);
                CHECK(!block_has_nan(b, m, n, p.ldb), "dtrmm R: zero skip on A(k,j)");
                for (int j = 0; j < n; ++j)
                  for (int i = 0; i < m; ++i)
                    if (j != s)
                      CHECK(std::isfinite(b[i + static_cast<std::size_t>(j) * p.ldb]),
                            "dtrmm R: Inf spread from column %d to %d", s, j);
              }
            }
}

// A multiplication by exactly 1 is visible only on a signalling NaN (it comes
// out quiet). With A the identity and alpha = 1, B*A**T must leave B's bits
// alone (TEMP.NE.ONE skip) while B*A multiplies anyway; the comparison with
// the Fortran checks whichever the reference does.
void test_dtrmm_snan() {
  Rng rng(2004);
  long untouched = 0, quieted = 0;
  for (char side : {'L', 'R'})
    for (char uplo : {'U', 'L'})
      for (char trans : {'N', 'T'})
        for (char diag : {'U', 'N'}) {
          Trmm p = make_trmm(side, uplo, trans, diag, 4, 3, 1, 1, 1.0, kNormal, rng);
          const int na = side == 'L' ? 4 : 3;
          for (int j = 0; j < na; ++j)
            for (int i = 0; i < na; ++i) {
              double& v = p.a[i + static_cast<std::size_t>(j) * p.lda];
              if (!std::isnan(v)) v = i == j ? 1.0 : 0.0;
            }
          for (double& v : p.b)
            if (!std::isnan(v)) v = kSnan;
          const Vec b = run_trmm(p, /*nan_pass=*/false);
          if (same_bytes(b, p.b)) ++untouched; else ++quieted;
        }
  std::printf("dtrmm signalling-NaN identity cases: %ld leave B untouched, %ld quiet it\n",
              untouched, quieted);
  CHECK(untouched > 0 && quieted > 0, "both behaviours must occur");
}

// ===========================================================================
// dtrmv
// ===========================================================================

struct Trmv {
  char uplo, trans, diag;
  int n, lda, incx;
  Vec a, x;
};

std::size_t xpos(int i, int n, int incx) {  // element i (0-based) of the vector
  return static_cast<std::size_t>(incx > 0 ? i * incx : (n - 1 - i) * (-incx));
}

// x: stride gaps and a tail guard hold the poison NaN.
Trmv make_trmv(char uplo, char trans, char diag, int n, int ea, int incx, int mode, Rng& rng) {
  Trmv p;
  p.uplo = uplo;
  p.trans = trans;
  p.diag = diag;
  p.n = n;
  p.incx = incx;
  p.lda = std::max(1, n) + ea;
  p.a = make(n, n, p.lda, mode, rng);
  poison_triangle(p.a, n, p.lda, uplo, diag);
  p.x.assign((n > 0 ? 1 + (n - 1) * std::abs(incx) : 0) + 5, kPoison);
  for (int i = 0; i < n; ++i) p.x[xpos(i, n, incx)] = element(mode, rng);
  return p;
}

Vec run_trmv(const Trmv& p, bool nan_pass = false, long* nan_only = nullptr) {
  Vec xr = p.x, xc = p.x, a = p.a;
  dtrmv_(&p.uplo, &p.trans, &p.diag, &p.n, p.a.data(), &p.lda, xr.data(), &p.incx, 1, 1, 1);
  lc::dtrmv(p.uplo, p.trans, p.diag, p.n, a.data(), p.lda, xc.data(), p.incx);
  ++g_trmv;
  bool ok = same_bytes(xr, xc);
  if (nan_pass && !ok) {
    ok = tu::bits_equal_nan(xr.data(), xc.data(), xr.size());
    if (ok && nan_only) ++*nan_only;
  }
  CHECK(ok, "dtrmv %c%c%c n=%d lda=%d incx=%d: first diff %ld", p.uplo, p.trans, p.diag, p.n,
        p.lda, p.incx, first_bit_diff(xr, xc));
  CHECK(same_bytes(a, p.a), "dtrmv wrote A");
  return xc;
}

bool gaps_untouched(const Trmv& p, const Vec& x) {
  std::vector<char> used(x.size(), 0);
  for (int i = 0; i < p.n; ++i) used[xpos(i, p.n, p.incx)] = 1;
  for (std::size_t q = 0; q < x.size(); ++q)
    if (!used[q] && tu::bits_of(x[q]) != tu::bits_of(p.x[q])) return false;
  return true;
}

void test_dtrmv_grid() {
  Rng rng(3001);
  const int sizes[] = {0, 1, 2, 3, 4, 5, 8, 13, 31, 64};
  for (char uplo : kUplos)
    for (char trans : kTrans)
      for (char diag : kDiags)
        for (int n : sizes)
          for (int incx : {1, 2, 3, -1, -2, -3})
            for (int rep = 0; rep < 2 * kNumModes; ++rep) {
              const int mode = rep % kNumModes;
              const Trmv p = make_trmv(uplo, trans, diag, n, rng.uniform_int(0, 3), incx, mode, rng);
              const Vec x = run_trmv(p);
              CHECK(gaps_untouched(p, x), "dtrmv wrote a stride gap");
              if (mode == kNormal || mode == kSparse || mode == kZeros)
                for (int i = 0; i < n; ++i)
                  CHECK(!std::isnan(x[xpos(i, n, incx)]), "dtrmv read an unreferenced entry");
            }
}

// trans 'N': a zero x(j) skips column j, which is poisoned here.
void test_dtrmv_zero_skip() {
  Rng rng(3002);
  for (char uplo : {'U', 'L'})
    for (char diag : {'U', 'N'})
      for (int n : {1, 2, 3, 6, 12})
        for (int incx : {1, 2, -1, -3})
          for (int rep = 0; rep < 8; ++rep) {
            Trmv p = make_trmv(uplo, 'N', diag, n, 1, incx, kNormal, rng);
            for (int j = 0; j < n; ++j) {
              if (rep > 0 && rng.uniform_int(0, 1)) continue;  // rep 0: x is all zero
              p.x[xpos(j, n, incx)] = rng.uniform_int(0, 1) ? 0.0 : -0.0;
              for (int i = 0; i < n; ++i) p.a[i + static_cast<std::size_t>(j) * p.lda] = kPoison;
            }
            const Vec x = run_trmv(p);
            for (int i = 0; i < n; ++i)
              CHECK(!std::isnan(x[xpos(i, n, incx)]), "dtrmv: zero skip on x(j)");
          }
}

// ===========================================================================
// NaN inputs that are read
// ===========================================================================

void sprinkle_nan(Vec& v, Rng& rng) {
  for (double& x : v)
    if (!std::isnan(x) && rng.uniform_int(0, 11) == 0) x = from_bits(0x7ff8000000000000ULL);
}

void test_nan_inputs() {
  Rng rng(4001);
  long nan_only = 0, calls = 0;
  for (int rep = 0; rep < 3000; ++rep) {
    Gemm g = make_gemm(kTrans[rng.uniform_int(0, 2)], kTrans[rng.uniform_int(0, 2)],
                       rng.uniform_int(1, 9), rng.uniform_int(1, 9), rng.uniform_int(1, 9), 1, 1,
                       1, pick_scalar(rng), pick_scalar(rng), rep % kNumModes, rng);
    sprinkle_nan(g.a, rng);
    sprinkle_nan(g.b, rng);
    sprinkle_nan(g.c, rng);
    run_gemm(g, true, &nan_only);
    Trmm t = make_trmm(kSides[rng.uniform_int(0, 1)], kUplos[rng.uniform_int(0, 1)],
                       kTrans[rng.uniform_int(0, 2)], kDiags[rng.uniform_int(0, 1)],
                       rng.uniform_int(1, 9), rng.uniform_int(1, 9), 1, 1, pick_scalar(rng),
                       rep % kNumModes, rng);
    sprinkle_nan(t.a, rng);
    sprinkle_nan(t.b, rng);
    run_trmm(t, true, &nan_only);
    Trmv v = make_trmv(kUplos[rng.uniform_int(0, 1)], kTrans[rng.uniform_int(0, 2)],
                       kDiags[rng.uniform_int(0, 1)], rng.uniform_int(1, 9), 1,
                       rng.uniform_int(0, 1) ? 1 : -2, rep % kNumModes, rng);
    sprinkle_nan(v.a, rng);
    sprinkle_nan(v.x, rng);
    run_trmv(v, true, &nan_only);
    calls += 3;
  }
  std::printf("NaN-input pass: %ld calls, %ld differ from the reference in NaN bits only\n",
              calls, nan_only);
}

// ===========================================================================
// Invalid arguments: the reference calls XERBLA and returns; the port returns.
// ===========================================================================

// Call both with a bad argument list; neither may write, and the reference must
// report argument `info` (info == 0: a valid list that must not call XERBLA).
void xerbla_gemm(char ta, char tb, int m, int n, int k, int lda, int ldb, int ldc, int info) {
  Rng rng(5001);
  const Vec a = tu::random_matrix(8, 1), b = tu::random_matrix(8, 2);
  const Vec c0 = tu::random_matrix(8, 3);
  Vec cr = c0, cc = c0;
  const double alpha = 1.5, beta = 0.5;
  fref::reset_xerbla();
  dgemm_(&ta, &tb, &m, &n, &k, &alpha, a.data(), &lda, b.data(), &ldb, &beta, cr.data(), &ldc, 1, 1);
  CHECK(info == 0 ? fref::g_xerbla.count == 0
                  : fref::g_xerbla.count == 1 && fref::g_xerbla.info == info,
        "dgemm reference INFO=%d count=%d, expected %d", fref::g_xerbla.info,
        fref::g_xerbla.count, info);
  lc::dgemm(ta, tb, m, n, k, alpha, a.data(), lda, b.data(), ldb, beta, cc.data(), ldc);
  ++g_gemm;
  CHECK(same_bytes(cr, cc), "dgemm argument case info=%d: differs", info);
  if (info != 0) CHECK(same_bytes(cc, c0), "dgemm info=%d: C was touched", info);
}

void xerbla_trmm(char side, char uplo, char trans, char diag, int m, int n, int lda, int ldb,
                 int info) {
  const Vec a = tu::random_matrix(8, 4);
  const Vec b0 = tu::random_matrix(8, 5);
  Vec br = b0, bc = b0;
  for (double alpha : {1.5, 0.0}) {
    br = b0;
    bc = b0;
    fref::reset_xerbla();
    dtrmm_(&side, &uplo, &trans, &diag, &m, &n, &alpha, a.data(), &lda, br.data(), &ldb, 1, 1, 1, 1);
    CHECK(info == 0 ? fref::g_xerbla.count == 0
                    : fref::g_xerbla.count == 1 && fref::g_xerbla.info == info,
          "dtrmm reference INFO=%d count=%d, expected %d", fref::g_xerbla.info,
          fref::g_xerbla.count, info);
    lc::dtrmm(side, uplo, trans, diag, m, n, alpha, a.data(), lda, bc.data(), ldb);
    ++g_trmm;
    CHECK(same_bytes(br, bc), "dtrmm argument case info=%d: differs", info);
    if (info != 0) CHECK(same_bytes(bc, b0), "dtrmm info=%d: B was touched", info);
  }
}

void xerbla_trmv(char uplo, char trans, char diag, int n, int lda, int incx, int info) {
  const Vec a = tu::random_matrix(8, 6);
  const Vec x0 = tu::random_matrix(8, 7);
  Vec xr = x0, xc = x0;
  fref::reset_xerbla();
  dtrmv_(&uplo, &trans, &diag, &n, a.data(), &lda, xr.data(), &incx, 1, 1, 1);
  CHECK(info == 0 ? fref::g_xerbla.count == 0
                  : fref::g_xerbla.count == 1 && fref::g_xerbla.info == info,
        "dtrmv reference INFO=%d count=%d, expected %d", fref::g_xerbla.info, fref::g_xerbla.count,
        info);
  lc::dtrmv(uplo, trans, diag, n, a.data(), lda, xc.data(), incx);
  ++g_trmv;
  CHECK(same_bytes(xr, xc), "dtrmv argument case info=%d: differs", info);
  if (info != 0) CHECK(same_bytes(xc, x0), "dtrmv info=%d: x was touched", info);
}

void test_invalid_arguments() {
  // dgemm: (ta, tb, m, n, k, lda, ldb, ldc, INFO)
  xerbla_gemm('X', 'N', 3, 3, 3, 3, 3, 3, 1);
  xerbla_gemm('N', 'X', 3, 3, 3, 3, 3, 3, 2);
  xerbla_gemm('N', 'N', -1, 3, 3, 3, 3, 3, 3);
  xerbla_gemm('N', 'N', 3, -1, 3, 3, 3, 3, 4);
  xerbla_gemm('N', 'N', 3, 3, -1, 3, 3, 3, 5);
  xerbla_gemm('N', 'N', 4, 3, 2, 3, 2, 4, 8);   // lda < m
  xerbla_gemm('T', 'N', 2, 3, 4, 3, 4, 2, 8);   // lda < k
  xerbla_gemm('N', 'N', 0, 3, 3, 0, 3, 1, 8);   // lda < 1
  xerbla_gemm('N', 'N', 2, 3, 4, 2, 3, 2, 10);  // ldb < k
  xerbla_gemm('N', 'T', 2, 4, 3, 2, 3, 2, 10);  // ldb < n
  xerbla_gemm('N', 'N', 4, 3, 2, 4, 2, 3, 13);
  xerbla_gemm('N', 'N', 0, 0, 0, 1, 1, 0, 13);
  // The smallest leading dimensions that are valid, where nrowa differs from
  // nrowb: a check using the wrong one would refuse these.
  xerbla_gemm('N', 'N', 4, 3, 2, 4, 2, 4, 0);
  xerbla_gemm('T', 'N', 4, 3, 2, 2, 2, 4, 0);
  xerbla_gemm('N', 'T', 4, 3, 2, 4, 3, 4, 0);
  xerbla_gemm('T', 'T', 4, 3, 2, 2, 3, 4, 0);

  // dtrmm: (side, uplo, trans, diag, m, n, lda, ldb, INFO)
  xerbla_trmm('X', 'U', 'N', 'N', 3, 3, 3, 3, 1);
  xerbla_trmm('L', 'X', 'N', 'N', 3, 3, 3, 3, 2);
  xerbla_trmm('L', 'U', 'X', 'N', 3, 3, 3, 3, 3);
  xerbla_trmm('L', 'U', 'N', 'X', 3, 3, 3, 3, 4);
  xerbla_trmm('L', 'U', 'N', 'N', -1, 3, 3, 3, 5);
  xerbla_trmm('L', 'U', 'N', 'N', 3, -1, 3, 3, 6);
  xerbla_trmm('L', 'U', 'N', 'N', 4, 2, 3, 4, 9);
  xerbla_trmm('R', 'U', 'N', 'N', 2, 4, 3, 2, 9);
  xerbla_trmm('L', 'U', 'N', 'N', 4, 2, 4, 3, 11);
  xerbla_trmm('R', 'U', 'N', 'N', 0, 0, 1, 0, 11);
  xerbla_trmm('L', 'U', 'N', 'N', 2, 4, 2, 2, 0);  // lda = m < n
  xerbla_trmm('R', 'L', 'T', 'U', 4, 2, 2, 4, 0);  // lda = n < m

  // dtrmv: (uplo, trans, diag, n, lda, incx, INFO)
  xerbla_trmv('X', 'N', 'N', 3, 3, 1, 1);
  xerbla_trmv('U', 'X', 'N', 3, 3, 1, 2);
  xerbla_trmv('U', 'N', 'X', 3, 3, 1, 3);
  xerbla_trmv('U', 'N', 'N', -1, 3, 1, 4);
  xerbla_trmv('U', 'N', 'N', 4, 3, 1, 6);
  xerbla_trmv('U', 'N', 'N', 0, 0, 1, 6);
  xerbla_trmv('U', 'N', 'N', 3, 3, 0, 8);
  xerbla_trmv('U', 'N', 'N', 0, 1, 0, 8);
  xerbla_trmv('U', 'N', 'N', 3, 3, 1, 0);
}

}  // namespace

int main() {
  test_dgemm_grid();
  test_dgemm_random();
  test_dgemm_unread();
  test_dgemm_no_zero_skip();
  test_dtrmm_grid();
  test_dtrmm_random();
  test_dtrmm_unread();
  test_dtrmm_snan();
  test_dtrmv_grid();
  test_dtrmv_zero_skip();
  test_nan_inputs();
  test_invalid_arguments();
  std::printf("calls compared: dgemm %ld, dtrmm %ld, dtrmv %ld\n", g_gemm, g_trmm, g_trmv);
  return tu::finish("test_blas3");
}
