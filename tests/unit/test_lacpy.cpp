// Unit test: lapack_cpp::dlacpy and lapack_cpp::dlaset (lacpy.hpp) vs the
// reference DLACPY and DLASET, bit for bit.
//
// Refs:    [LAP12]
//
// Both routines only move values, so every comparison is of raw bytes over the
// whole allocation, and the data are arbitrary 64-bit patterns (signed zeros,
// Inf, quiet and signalling NaN with payloads). A second check, independent of
// the Fortran, states which entries may change.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "fortran_ref.hpp"
#include "lapack_cpp/lacpy.hpp"
#include "test_util.hpp"

extern "C" {
void dlacpy_(const char* uplo, const int* m, const int* n, const double* a, const int* lda,
             double* b, const int* ldb, size_t uplo_len);
void dlaset_(const char* uplo, const int* m, const int* n, const double* alpha,
             const double* beta, double* a, const int* lda, size_t uplo_len);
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

const std::uint64_t kSpecialBits[] = {
    0x0000000000000000ULL, 0x8000000000000000ULL,  // +0, -0
    0x3ff0000000000000ULL, 0xbff0000000000000ULL,  // 1, -1
    0x7ff0000000000000ULL, 0xfff0000000000000ULL,  // +Inf, -Inf
    0x7ff8000000000000ULL, 0xfff8dead0000beefULL,  // quiet NaNs
    0x7ff4000000000123ULL, 0x0000000000000001ULL,  // signalling NaN, subnormal
};

double any_value(Rng& rng) {
  switch (rng.uniform_int(0, 2)) {
    case 0: return from_bits(kSpecialBits[rng.uniform_int(0, 9)]);
    case 1: return from_bits(rng.next());
    default: return rng.normal();
  }
}

Vec filled(int ld, int cols, Rng& rng) {
  Vec a(static_cast<std::size_t>(std::max(ld, 1)) * std::max(cols, 0) + 5);
  for (double& v : a) v = any_value(rng);
  return a;
}

bool same_bytes(const Vec& a, const Vec& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

// 'U', 'L' in both cases, and several characters that mean "all".
const char kUplos[] = {'U', 'u', 'L', 'l', 'A', 'G', 'F', 'N', ' '};
// Negative m or n: no argument check in either routine, the loops are empty.
const int kSizes[] = {-1, 0, 1, 2, 3, 4, 5, 7, 8, 13};

long g_lacpy = 0, g_laset = 0;

void check_lacpy(char uplo, int m, int n, int lda, int ldb, Rng& rng) {
  const Vec a0 = filled(lda, n, rng);
  const Vec b0 = filled(ldb, n, rng);
  Vec a = a0, br = b0, bc = b0;
  dlacpy_(&uplo, &m, &n, a0.data(), &lda, br.data(), &ldb, 1);
  lc::dlacpy(uplo, m, n, a.data(), lda, bc.data(), ldb);
  ++g_lacpy;
  CHECK(same_bytes(br, bc), "dlacpy %c m=%d n=%d lda=%d ldb=%d", uplo, m, n, lda, ldb);
  CHECK(same_bytes(a, a0), "dlacpy wrote A");

  const bool upper = uplo == 'U' || uplo == 'u', lower = uplo == 'L' || uplo == 'l';
  Vec want = b0;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i)
      if (upper ? i <= j : lower ? i >= j : true)
        std::memcpy(&want[i + static_cast<std::size_t>(j) * ldb],
                    &a0[i + static_cast<std::size_t>(j) * lda], sizeof(double));
  CHECK(same_bytes(bc, want), "dlacpy %c m=%d n=%d: wrong set of entries", uplo, m, n);
}

void check_laset(char uplo, int m, int n, int lda, double alpha, double beta, Rng& rng) {
  const Vec a0 = filled(lda, n, rng);
  Vec ar = a0, ac = a0;
  dlaset_(&uplo, &m, &n, &alpha, &beta, ar.data(), &lda, 1);
  lc::dlaset(uplo, m, n, alpha, beta, ac.data(), lda);
  ++g_laset;
  CHECK(same_bytes(ar, ac), "dlaset %c m=%d n=%d lda=%d", uplo, m, n, lda);

  const bool upper = uplo == 'U' || uplo == 'u', lower = uplo == 'L' || uplo == 'l';
  Vec want = a0;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      double& w = want[i + static_cast<std::size_t>(j) * lda];
      if (i == j) std::memcpy(&w, &beta, sizeof w);
      else if (upper ? i < j : lower ? i > j : true) std::memcpy(&w, &alpha, sizeof w);
    }
  CHECK(same_bytes(ac, want), "dlaset %c m=%d n=%d: wrong set of entries", uplo, m, n);
}

void test_grid() {
  Rng rng(6001);
  const double scalars[] = {0.0, -0.0, 1.0, -1.0, 3.25, from_bits(0x7ff0000000000000ULL),
                            from_bits(0x7ff8dead0000beefULL), from_bits(0x7ff4000000000123ULL)};
  for (char uplo : kUplos)
    for (int m : kSizes)
      for (int n : kSizes)
        for (int extra : {0, 1, 4}) {
          const int base = std::max(m, 1);
          check_lacpy(uplo, m, n, base + extra, base + (extra + 2) % 5, rng);
          for (double alpha : scalars)
            for (double beta : scalars) check_laset(uplo, m, n, base + extra, alpha, beta, rng);
        }
}

void test_random() {
  Rng rng(6002);
  for (int rep = 0; rep < 20000; ++rep) {
    const char uplo = kUplos[rng.uniform_int(0, 8)];
    const int hi = rep % 100 == 0 ? 90 : 20;
    const int m = rng.uniform_int(0, hi), n = rng.uniform_int(0, hi);
    const int lda = std::max(m, 1) + rng.uniform_int(0, 5);
    const int ldb = std::max(m, 1) + rng.uniform_int(0, 5);
    check_lacpy(uplo, m, n, lda, ldb, rng);
    check_laset(uplo, m, n, lda, any_value(rng), any_value(rng), rng);
  }
}

}  // namespace

int main() {
  test_grid();
  test_random();
  std::printf("calls compared: dlacpy %ld, dlaset %ld\n", g_lacpy, g_laset);
  return tu::finish("test_lacpy");
}
