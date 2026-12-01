#pragma once
// Run-time self-test of the build: does this binary compute LAPACK's bits?
//
// HOST-ONLY; lapack_cpp.hpp does not include it.
//
// FMA contraction (GCC's default -ffp-contract=fast, Clang's default
// -ffp-contract=on, both effective with -march=native or -mfma; nvcc's default
// --fmad=true) defines no macro, so config.hpp cannot refuse it at compile time
// (MSVC's /fp:contract and /fp:fast do define one and are refused). Instead
// check_bit_identical_build() runs dgeev_eigvals on four built-in matrices
// (orders 8, 12, 16, 20; small integers / 8, the third one graded by powers of
// two so that DGEBAL scales it) and compares a 64-bit digest of the bits of
// wr, wi and info with the digest of reference LAPACK 3.12 (dgeev_ built with
// -ffp-contract=off), which the port reproduces bit for bit. Each of the four
// changes in the last bits under contraction: checked with GCC 16
// -ffp-contract=fast -march=native (x86-64 with FMA3) and nvcc --fmad=true
// (results/fpenv/selftest.txt). The cost is about 0.1 ms.
//
// The answer is about the dgeev_eigvals that the CALLING translation unit
// instantiates: the core is header-only, so each translation unit compiles it
// with its own flags (and the linker keeps one copy of each inline function).
// Call it from the translation unit that calls the solver, or from a test
// built with the same flags. A false answer can also come from the run-time
// environment (FTZ/DAZ or a rounding mode set; see fpenv.hpp), not only from
// the flags. lapack_cpp::cuda::check_bit_identical_build() does the same for
// the GPU kernel.
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>

#include "dgeev_eigvals.hpp"

namespace lapack_cpp {
namespace selftest {

// The matrices: A(i,j) = v[i*n + j] / 8 * 2^(e_i - e_j), e_i = grade * ((3 i mod 7) - 3)
// (0-based i, j), every entry exact. v from a fixed xorshift64 stream, uniform in -9..9.
namespace data {
  inline constexpr signed char k8[64] = {  // row-major
       1,  5,  2,  2, -2,  4, -3,  9,
      -8,  3, -4, -1,  9, -2,  7, -8,
       0, -2,  0,  9, -8, -1, -1, -2,
      -5, -3,  2, -9,  4,  4, -7,  5,
       1, -6,  0,  8, -9, -6,  5, -7,
      -1,  5,  1, -8,  1,  4,  3, -2,
      -7, -6,  2,  7,  3,  7,  4, -5,
      -7, -4, -5,  0,  7,  4, -7,  9,
  };
  inline constexpr signed char k12[144] = {  // row-major
      -6, -4, -3,  9,  7,  8,  0, -1, -1,  6, -8,  7,
      -2,  9, -8, -8,  4, -5, -1, -9, -1,  9,  3,  7,
       1, -2,  3, -8, -8, -1, -4,  7, -5, -4, -7, -7,
      -9,  4, -3,  3, -2,  9, -8, -9, -1, -1,  8, -9,
      -3,  9,  8,  5, -1, -3, -7,  9,  6,  6, -2,  0,
       0,  4,  4,  4,  0,  1, -6, -6, -1, -4,  9,  9,
      -6, -7, -4,  5, -7,  5, -7,  2, -7,  6, -3, -3,
       2, -6, -9,  1,  1, -1, -3,  5, -2, -1, -1,  6,
       4,  0, -9, -7, -8, -5,  9, -5,  5,  0,  0,  6,
      -9, -5, -3,  8, -3,  4,  0, -6, -2,  6,  2,  8,
      -2,  4, -2, -4,  6, -7,  1, -7,  1,  2,  7, -9,
       2,  8,  8, -4,  8,  5, -2,  7,  9, -2, -8, -5,
  };
  inline constexpr signed char k16[256] = {  // row-major
      -6, -4,  5, -8, -6, -1, -4,  5,  1,  0, -1,  6, -4, -5, -2,  8,
      -9,  1, -8, -2, -1,  9,  8,  0,  5,  7, -9, -1,  0,  4, -8, -6,
      -5,  5, -1, -6,  6,  6, -8,  9, -1,  3,  9,  4,  7, -1,  4,  9,
      -9, -6,  8, -6,  5, -5,  6,  4,  1, -9,  2, -6,  3, -9,  7, -6,
      -2,  1,  6,  5, -8,  3, -1, -3, -9,  7,  7,  2,  2, -6,  2,  7,
      -7, -7,  7, -5, -5,  8, -2, -3, -2,  6,  4, -5,  0,  3,  0, -2,
       2, -5, -1,  4,  5, -6,  2, -6, -9,  2, -3, -6, -7, -7,  7, -7,
      -3, -6,  4,  2, -3,  2,  3,  3,  7, -3, -4,  9, -5, -9,  3,  2,
      -3, -5,  4,  3, -3,  3,  8,  4, -9,  4, -2,  7,  8,  9,  6, -9,
      -6,  3,  3, -8,  5,  4, -9,  2, -8,  3,  6,  1, -6,  4,  9,  2,
      -9,  8, -2, -8,  2,  5,  2, -7, -9, -4, -5,  9,  5, -6, -6,  0,
      -8, -8,  2,  1, -8, -6,  1,  6,  0,  8,  2,  8, -7,  0,  1, -2,
      -8,  1, -7,  1,  1, -8, -6, -3, -2,  9, -2,  4,  0, -9, -5, -7,
      -7, -5, -8,  7,  3, -2,  5,  0, -7, -2,  6,  6, -9,  0,  8,  8,
      -1, -4,  5,  7,  5, -3, -6, -9,  3, -2, -1, -9, -8,  0, -5,  6,
      -7,  9, -7, -5, -9,  7, -4, -3, -7,  3,  5,  4,  9,  3, -7,  3,
  };
  inline constexpr signed char k20[400] = {  // row-major
       4,  0, -9, -1,  3, -3,  6,  3,  9,  6,  3, -8, -5,  5,  2,  3, -9,  3, -6,  5,
      -2,  3,  7, -8, -8,  5,  3,  1, -3,  9, -1, -4, -9,  3, -1,  8,  8,  3,  7,  8,
       0, -4, -5, -3, -3,  2, -5,  7,  5,  8,  5,  1,  7, -9,  0, -1, -8, -6, -3, -6,
       2,  3, -2,  8,  6,  3, -6,  9,  7,  8,  2,  4, -8, -3, -8, -5,  9, -7,  7,  5,
       6, -3, -7, -7,  2,  6,  6, -5, -9, -1,  8,  4,  8,  2, -7,  7, -8,  5, -3,  7,
      -2,  3,  4,  4,  3,  4, -9,  4,  0, -7,  2,  9,  7, -2, -6, -7, -4,  6,  3, -4,
       4, -3,  9, -3,  1, -2,  3,  9,  8,  6,  6,  1, -5, -8,  2, -9,  5,  9, -1, -1,
      -3, -4, -9,  5, -1, -6, -1, -8,  4, -1, -5,  4, -6, -6, -4,  6, -5,  5, -4,  5,
       5, -1, -6,  6, -6,  4,  9,  6, -1, -4,  9,  0,  9,  5, -2,  1,  2,  0,  0,  3,
       9,  7,  6,  2,  5,  4,  8,  7,  0, -7,  3,  5,  0,  6, -1,  7, -9,  8, -2, -3,
       7, -6,  2,  2,  4, -8,  6, -8, -5,  7,  6, -9, -5,  1,  7, -7, -6,  0,  3, -8,
       0,  8, -3,  6,  5, -9,  8,  5, -7,  6, -5, -2, -8, -4, -5, -5,  7,  1,  2,  3,
      -3, -7, -3, -4, -8,  0,  8, -2,  4, -6, -3,  1, -1,  3,  9,  3, -4, -4, -4,  8,
       4, -8,  4, -5,  1,  8, -1,  3,  9,  3, -4,  1, -1,  6,  3,  7,  6,  0, -8,  6,
       3,  7,  3, -1, -9, -3, -4,  7, -6, -4,  1, -4,  2, -1,  9,  1, -1, -1,  7, -1,
       9,  8,  6,  5, -1,  7, -6,  6,  0,  0,  6,  1, -4, -9, -2,  4,  6,  3, -3,  4,
       3, -6,  3, -2, -8,  4, -4, -8,  2,  7,  2, -5,  2,  1,  6,  9,  0,  6,  6, -6,
       1,  4, -2, -4, -6,  9,  0,  9,  3, -4,  3,  2,  4,  2,  6,  3,  6,  2,  1, -7,
       8, -7,  9,  0,  4, -3, -9, -5, -7, -5,  9,  8,  6, -3,  5, -3,  8,  4,  6,  4,
       9, -6, -6, -4,  9, -1, -2,  5, -4, -4,  4, -9,  7,  9,  7,  0,  1,  2,  5,  2,
  };
}  // namespace data

struct Case {
  int n;
  int grade;
  const signed char* v;
  std::uint64_t digest;  // of reference LAPACK 3.12 dgeev_ (JOBVL = JOBVR = 'N')
};

inline constexpr int kNumCases = 4;
inline constexpr Case kCases[kNumCases] = {
    {8, 0, data::k8, 0x894cb5bc1b893b94ull},
    {12, 0, data::k12, 0x36985887812b5f3eull},
    {16, 2, data::k16, 0x1abef4635e55cf6dull},
    {20, 0, data::k20, 0xab879f7c8b1893bbull},
};
inline constexpr int kMaxN = 20;

// Column-major matrix of case k into a[0..n*n) (lda = n).
inline void case_matrix(int k, double* a) {
  const Case& c = kCases[k];
  for (int j = 0; j < c.n; ++j)
    for (int i = 0; i < c.n; ++i) {
      const int ei = c.grade * ((3 * i) % 7 - 3), ej = c.grade * ((3 * j) % 7 - 3);
      a[i + j * c.n] = std::ldexp(c.v[i * c.n + j] * 0.125, ei - ej);
    }
}

// FNV-1a over the bytes of info and of the bit patterns of wr[0..n), wi[0..n), little end first.
inline std::uint64_t digest(int n, const double* wr, const double* wi, int info) {
  std::uint64_t h = 0xcbf29ce484222325ull;
  auto word = [&h](std::uint64_t w) {
    for (int b = 0; b < 8; ++b) {
      h ^= (w >> (8 * b)) & 0xffu;
      h *= 0x100000001b3ull;
    }
  };
  word(static_cast<std::uint64_t>(static_cast<std::int64_t>(info)));
  for (int i = 0; i < n; ++i) {
    std::uint64_t r, s;
    std::memcpy(&r, wr + i, sizeof r);
    std::memcpy(&s, wi + i, sizeof s);
    word(r);
    word(s);
  }
  return h;
}

// Digest of case k as computed by this build of dgeev_eigvals.
inline std::uint64_t run_case(int k) {
  const int n = kCases[k].n;
  std::vector<double> a(static_cast<std::size_t>(n) * n), wr(n, 0.0), wi(n, 0.0),
      work(static_cast<std::size_t>(dgeev_eigvals_workspace(n)));
  case_matrix(k, a.data());
  const int info = dgeev_eigvals(n, a.data(), n, wr.data(), wi.data(), work.data());
  return digest(n, wr.data(), wi.data(), info);
}

}  // namespace selftest

// Number of self-test matrices whose eigenvalues differ from reference LAPACK
// in any bit (0..selftest::kNumCases).
inline int bit_identity_mismatches() {
  int bad = 0;
  for (int k = 0; k < selftest::kNumCases; ++k) bad += selftest::run_case(k) != selftest::kCases[k].digest;
  return bad;
}

// true when this build (flags and floating-point environment) reproduces
// reference LAPACK bit for bit on the self-test matrices.
inline bool check_bit_identical_build() { return bit_identity_mismatches() == 0; }

}  // namespace lapack_cpp
