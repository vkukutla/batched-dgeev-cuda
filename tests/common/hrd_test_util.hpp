#pragma once
// Shared by test_dgehrd.cpp and test_dlahr2.cpp: the matrix patterns and a
// bit-for-bit comparison that counts NaN-only mismatches apart.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <vector>

#include "test_util.hpp"

namespace hrd {

constexpr double kSentinel = -7.25e33;
constexpr int kGuard = 8;

// 0 normal, 1 mostly signed zeros, 2 huge, 3 tiny, 4 already Hessenberg (every
// tau = 0), 5 zero columns and an upper triangular leading part (tau = 0 inside
// a panel), 6 graded, 7 subnormal, 8 all zero, 9 near overflow (Inf/NaN arise).
constexpr int kPatterns = 10;
constexpr int kNearOverflow = 9;

// An m x ncol matrix in an lda x ncol buffer plus guard; padding rows are
// random, so a stray write shows up.
inline std::vector<double> make_matrix(tu::Rng& rng, int m, int ncol, int lda, int pat) {
  std::vector<double> a(
      static_cast<std::size_t>(std::max(lda, 1)) * std::max(ncol, 1) + kGuard);
  for (double& x : a) x = rng.normal();
  const int rows = std::min(m, lda);
  for (int j = 0; j < ncol; ++j) {
    const bool zero_col = pat == 5 && rng.uniform_int(0, 3) == 0;
    for (int i = 0; i < rows; ++i) {
      double& x = a[i + static_cast<std::size_t>(j) * lda];
      if (pat == 1 && rng.uniform_int(0, 3) != 0) x = rng.uniform_int(0, 1) ? 0.0 : -0.0;
      if (pat == 2) x *= 1e300;
      if (pat == 3) x *= 1e-300;
      if (pat == 4 && i > j + 1) x = 0.0;
      if (pat == 5 && (zero_col || (j < ncol / 3 + 3 && i > j))) x = 0.0;
      if (pat == 6) x = std::ldexp(x, -(8 * i) % 600 + (5 * j) % 400);
      if (pat == 7) x *= 1e-310;
      if (pat == 8) x = 0.0;
      if (pat == kNearOverflow) x *= 2e307;
    }
  }
  return a;
}

// Calls with NaN-only mismatches: both sides hold a NaN wherever they differ.
inline long g_nan_only = 0;
// Compared calls whose reference output holds a NaN.
inline long g_nan_results = 0;

inline bool has_nan(const std::vector<double>& x) {
  for (double v : x)
    if (std::isnan(v)) return true;
  return false;
}

// Bit-for-bit over the whole buffers. A mismatch where both values are NaN is
// counted in nan_only and not failed; any other mismatch fails.
inline bool same(const std::vector<double>& ours, const std::vector<double>& ref, bool& nan_only,
                 long& first) {
  first = -1;
  if (ours.size() != ref.size()) return false;
  for (std::size_t i = 0; i < ours.size(); ++i) {
    if (tu::bits_equal(ours[i], ref[i])) continue;
    if (std::isnan(ours[i]) && std::isnan(ref[i])) {
      nan_only = true;
      continue;
    }
    first = static_cast<long>(i);
    return false;
  }
  return true;
}

}  // namespace hrd
