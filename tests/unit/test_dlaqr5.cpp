// Unit test: lapack_cpp::dlaqr5 vs the reference DLAQR5, bit for bit.
//
// Refs:    [LAP12]; [BBM02]
//
// Every array DLAQR5 can touch (H, Z, SR, SI, V, U, WV, WH, with padding rows
// and a guard column or two) starts with the same bytes on both sides and is
// compared whole, by bit pattern. The one excused difference is the sign or
// payload of a NaN in the last section (Inf, NaN and near-overflow entries
// planted in the input); those are counted and reported separately. All other
// sections must also stay free of NaN.
//
// Two layouts:
//   separate: every array on its own, with padded leading dimensions;
//   in place: DLAQR0's (dlaqr0.f:701-713): U = H(KU,1), WH = H(KU,KWH) and
//             WV = H(KWV,1) inside H itself, V = WORK with LDV = 3.
// Every generated input is run with KACC22 = 0, 1, 2 and all of
// (wantt, wantz).
//
// Inputs: Hessenberg matrices of orders 1..160 (dense, graded, tiny,
// subnormal, huge, zero, sparse integer, zero or near-zero subdiagonals, zero
// diagonal, mixed magnitudes), with random entries or zeros below the
// subdiagonal; ktop > 1 and kbot < n, empty and 1x1 and 2x2 windows;
// iloz/ihiz subranges; nshfts 0, 1, 2, odd, and far more than the window
// holds; real, paired, zero, huge, tiny and unpaired shifts; nv, nh from 1.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <vector>

#include "fortran_ref.hpp"
#include "lapack_cpp/dlaqr5.hpp"
#include "test_util.hpp"

extern "C" void dlaqr5_(const int* wantt, const int* wantz, const int* kacc22, const int* n,
                        const int* ktop, const int* kbot, const int* nshfts, double* sr,
                        double* si, double* h, const int* ldh, const int* iloz,
                        const int* ihiz, double* z, const int* ldz, double* v, const int* ldv,
                        double* u, const int* ldu, const int* nv, double* wv, const int* ldwv,
                        const int* nh, double* wh, const int* ldwh);

namespace lc = lapack_cpp;
using tu::Rng;

namespace {

using Vec = std::vector<double>;

struct Case {
  bool inplace = false;
  int n = 1, ktop = 1, kbot = 1, nshfts = 2, iloz = 1, ihiz = 1;
  int ldh = 1, ldz = 1, ldv = 3, ldu = 1, nv = 1, ldwv = 1, nh = 1, ldwh = 1;
  Vec sr, si, h, z, v, u, wv, wh;  // u, wv, wh unused when inplace
  int mkind = 0, skind = 0;
};

long g_calls = 0, g_inputs = 0, g_inplace_inputs = 0, g_h_changed = 0;
long g_nan_calls = 0, g_nonfinite_calls = 0;
bool g_stress = false;  // the section with planted Inf, NaN, near-overflow
long g_nan_only_finite_in = 0, g_nan_only_nonfinite_in = 0, g_value_mismatch = 0;

bool has_nan(const Vec& a) {
  for (double x : a)
    if (std::isnan(x)) return true;
  return false;
}
bool all_finite(const Vec& a) {
  for (double x : a)
    if (!std::isfinite(x)) return false;
  return true;
}

void compare(const Case& c, int kacc22, bool wantt, bool wantz, const char* name,
             const Vec& ours, const Vec& ref) {
  if (tu::bits_equal(ours.data(), ref.data(), ref.size())) {
    CHECK(true, "bit-identical");
    return;
  }
  const long value_at = tu::first_diff(ours.data(), ref.data(), ref.size());
  long at = value_at;
  if (value_at < 0)
    for (std::size_t i = 0; i < ref.size(); ++i)
      if (tu::bits_of(ours[i]) != tu::bits_of(ref[i])) {
        at = static_cast<long>(i);
        break;
      }
  const bool finite_in =
      all_finite(c.h) && all_finite(c.z) && all_finite(c.sr) && all_finite(c.si);
  // The only excused difference: the sign or payload of a NaN, in the stress
  // section. It is counted and the first few of each kind are printed.
  const bool excused = value_at < 0 && g_stress;
  long count = 0;
  if (value_at >= 0)
    ++g_value_mismatch;
  else
    count = finite_in ? ++g_nan_only_finite_in : ++g_nan_only_nonfinite_in;
  if (excused && count > 3) return;
  char msg[512];
  std::snprintf(msg, sizeof msg,
                "%s[%ld] ours=%016llx ref=%016llx kacc22=%d wantt=%d wantz=%d n=%d ktop=%d "
                "kbot=%d nshfts=%d iloz=%d ihiz=%d nv=%d nh=%d inplace=%d mkind=%d skind=%d "
                "input %ld",
                name, at, static_cast<unsigned long long>(tu::bits_of(ours[at])),
                static_cast<unsigned long long>(tu::bits_of(ref[at])), kacc22, wantt, wantz, c.n,
                c.ktop, c.kbot, c.nshfts, c.iloz, c.ihiz, c.nv, c.nh, c.inplace, c.mkind, c.skind,
                g_inputs);
  if (excused)
    std::printf("NaN sign/payload only (%s input): %s\n", finite_in ? "finite" : "non-finite", msg);
  else
    CHECK(false, "%s", msg);
}

void run_one(const Case& c, int kacc22, bool wantt, bool wantz) {
  ++g_calls;
  Case a = c, b = c;  // a: C++, b: Fortran
  const int n = c.n;

  double *au = a.u.data(), *awv = a.wv.data(), *awh = a.wh.data();
  double *bu = b.u.data(), *bwv = b.wv.data(), *bwh = b.wh.data();
  int ldu = c.ldu, nv = c.nv, ldwv = c.ldwv, nh = c.nh, ldwh = c.ldwh;
  if (c.inplace) {  // dlaqr0.f:701-713
    const int kdu = 2 * (c.nshfts - c.nshfts % 2);
    const int ku = n - kdu + 1;
    const int kwh = kdu + 1;
    const int kwv = kdu + 4;
    nh = (n - kdu + 1 - 4) - (kdu + 1) + 1;
    nv = n - kdu - kwv + 1;
    ldu = ldwv = ldwh = c.ldh;
    const auto at = [&](Vec& h, int i, int j) {
      return h.data() + (i - 1) + static_cast<std::size_t>(j - 1) * c.ldh;
    };
    au = at(a.h, ku, 1);
    bu = at(b.h, ku, 1);
    awv = at(a.h, kwv, 1);
    bwv = at(b.h, kwv, 1);
    awh = at(a.h, ku, kwh);
    bwh = at(b.h, ku, kwh);
  }

  lc::dlaqr5(wantt, wantz, kacc22, n, c.ktop, c.kbot, c.nshfts, a.sr.data(), a.si.data(),
             a.h.data(), c.ldh, c.iloz, c.ihiz, a.z.data(), c.ldz, a.v.data(), c.ldv, au, ldu,
             nv, awv, ldwv, nh, awh, ldwh);
  const int iwantt = wantt ? 1 : 0, iwantz = wantz ? 1 : 0;
  dlaqr5_(&iwantt, &iwantz, &kacc22, &n, &c.ktop, &c.kbot, &c.nshfts, b.sr.data(), b.si.data(),
          b.h.data(), &c.ldh, &c.iloz, &c.ihiz, b.z.data(), &c.ldz, b.v.data(), &c.ldv, bu,
          &ldu, &nv, bwv, &ldwv, &nh, bwh, &ldwh);

  compare(c, kacc22, wantt, wantz, "H", a.h, b.h);
  compare(c, kacc22, wantt, wantz, "Z", a.z, b.z);
  compare(c, kacc22, wantt, wantz, "SR", a.sr, b.sr);
  compare(c, kacc22, wantt, wantz, "SI", a.si, b.si);
  compare(c, kacc22, wantt, wantz, "V", a.v, b.v);
  compare(c, kacc22, wantt, wantz, "U", a.u, b.u);
  compare(c, kacc22, wantt, wantz, "WV", a.wv, b.wv);
  compare(c, kacc22, wantt, wantz, "WH", a.wh, b.wh);

  if (!tu::bits_equal(b.h.data(), c.h.data(), c.h.size())) ++g_h_changed;
  if (has_nan(b.h) || has_nan(b.z) || has_nan(b.v) || has_nan(b.u) || has_nan(b.wv) ||
      has_nan(b.wh))
    ++g_nan_calls;
  if (!all_finite(b.h) || !all_finite(b.z)) ++g_nonfinite_calls;
}

void run_all(const Case& c) {
  ++g_inputs;
  if (c.inplace) ++g_inplace_inputs;
  for (int kacc22 : {0, 1, 2})
    for (int t = 0; t < 2; ++t)
      for (int w = 0; w < 2; ++w) run_one(c, kacc22, t != 0, w != 0);
}

// ---- generators -------------------------------------------------------------

constexpr int kMatrixKinds = 14;
constexpr int kShiftKinds = 8;

template <class T, std::size_t N>
T pick(Rng& rng, const T (&a)[N]) {
  return a[rng.uniform_int(0, static_cast<int>(N) - 1)];
}

// Overwrites the Hessenberg part (and, sometimes, what lies below it) of the
// n x n matrix in h.
void fill_matrix(Rng& rng, Vec& h, int n, int ldh, int kind) {
  const auto H = [&](int i, int j) -> double& {
    return h[(i - 1) + static_cast<std::size_t>(j - 1) * ldh];
  };
  const double zsign = rng.uniform_int(0, 1) ? 0.0 : -0.0;
  const double tiny_scales[] = {1e-150, 1e-200, 1e-280, 1e-290, 1e-300, 1e-305};
  const double sub_scales[] = {1e-307, 1e-310, 1e-315, 1e-320};
  const double huge_scales[] = {1e100, 1e150, 1e154, 1e200, 1e300};
  const double small_subs[] = {0.0,    -0.0,   1e-14,  1e-16,    2.2e-16, 1e-18,
                               1e-30,  1e-100, 1e-290, 4.9e-324, -1e-17,  1e-308};
  const double tiny = pick(rng, tiny_scales), sub = pick(rng, sub_scales),
               huge = pick(rng, huge_scales);
  const double grade = rng.uniform(-30.0, 30.0);
  const double p = rng.uniform(0.05, 0.7);

  for (int j = 1; j <= n; ++j) {
    for (int i = 1; i <= std::min(n, j + 1); ++i) {
      double x = rng.normal();
      switch (kind) {
        case 1:  // graded
          x = std::ldexp(
              x, std::max(-1070, std::min(1000, static_cast<int>(grade * (i + j - n) / 2.0))));
          break;
        case 2: x *= tiny; break;
        case 3: x *= sub; break;
        case 4: x = zsign; break;
        case 5:  // sparse small integers: exact cancellations
          x = rng.uniform01() < p ? 0.0 : static_cast<double>(rng.uniform_int(-2, 2));
          break;
        case 6:  // zero and negligible subdiagonals
          if (i == j + 1 && rng.uniform01() < p) x = pick(rng, small_subs);
          break;
        case 7:  // zero diagonal, some negligible subdiagonals
          if (i == j && rng.uniform01() < 0.9) x = zsign;
          if (i == j + 1 && rng.uniform01() < p) x = pick(rng, small_subs);
          if (i < j && rng.uniform01() < 0.5) x = 0.0;
          break;
        case 8: x *= huge; break;
        case 9:  // mixed magnitudes entry by entry
          if (rng.uniform01() < p) x *= pick(rng, tiny_scales);
          if (rng.uniform01() < 0.1) x = zsign;
          break;
        case 10:  // sparse mix of 0, 1 and negligible values
        {
          const double u = rng.uniform01();
          if (u < p) x = 0.0;
          else if (u < p + 0.2) x = pick(rng, small_subs);
          break;
        }
        case 11:  // diagonal near 1, strongly decaying off the diagonal
          if (i == j) x = 1.0 + 1e-15 * x;
          else x *= pick(rng, small_subs);
          break;
        case 12:  // tiny block structure: tiny matrix with zero diagonal
          x = (i == j) ? zsign : x * tiny;
          if (i == j + 1 && rng.uniform01() < p) x *= 1e-20;
          break;
        case 13:  // upper part negligible, so the collapse retries succeed
          if (i == j + 1) x *= (rng.uniform01() < p ? 1e-170 : 1.0);
          if (i < j && rng.uniform01() < 0.5) x *= 1e-170;
          break;
        default: break;  // 0: dense
      }
      H(i, j) = x;
    }
  }
  // Below the subdiagonal: zero, as DLAQR0 would have it initially, or left
  // random (DLAQR5 must treat it exactly as the Fortran does).
  if (rng.uniform_int(0, 1)) {
    for (int j = 1; j <= n; ++j)
      for (int i = j + 2; i <= n; ++i) H(i, j) = 0.0;
  }
}

void fill_shifts(Rng& rng, Vec& sr, Vec& si, int count, const Vec& h, int n, int ldh,
                 int kind) {
  const double scales[] = {1e-320, 1e-300, 1e-150, 1e-18, 1e18, 1e150, 1e300};
  const auto diag = [&](int i) { return h[(i - 1) + static_cast<std::size_t>(i - 1) * ldh]; };
  const double size = std::fabs(diag(rng.uniform_int(1, n))) + std::fabs(rng.normal());
  int i = 0;
  while (i < count) {
    double re = rng.normal(), im = rng.normal();
    bool pair = rng.uniform_int(0, 1) != 0;
    switch (kind) {
      case 1: pair = true; break;
      case 2: pair = false; break;
      case 3:  // zero shifts, either sign
        re = rng.uniform_int(0, 3) ? 0.0 : -0.0;
        im = 0.0;
        pair = false;
        break;
      case 4:  // diagonal entries
        re = diag(rng.uniform_int(1, n));
        pair = false;
        break;
      case 5:  // extreme magnitudes
      {
        const double s = pick(rng, scales);
        re *= s;
        im *= s;
        break;
      }
      case 6:  // the size of the matrix
        re *= size;
        im *= size;
        break;
      default: break;
    }
    if (kind == 7) {  // unpaired, outside the documented contract
      sr[i] = re;
      si[i] = rng.uniform_int(0, 2) ? im : 0.0;
      ++i;
    } else if (pair && i + 1 < count) {
      sr[i] = re;
      si[i] = im;
      sr[i + 1] = re;
      si[i + 1] = -im;
      i += 2;
    } else {
      sr[i] = re;
      si[i] = rng.uniform_int(0, 3) ? 0.0 : -0.0;
      ++i;
    }
  }
}

Vec noise(Rng& rng, std::size_t count) {
  Vec a(count);
  for (double& x : a) x = rng.normal();
  return a;
}

void set_window(Rng& rng, Case& c) {
  const int n = c.n;
  const int mode = rng.uniform_int(0, 9);
  if (mode < 4) {  // whole matrix
    c.ktop = 1;
    c.kbot = n;
  } else if (mode < 8) {  // random window
    c.ktop = rng.uniform_int(1, n);
    c.kbot = rng.uniform_int(c.ktop, n);
    if (c.kbot == c.ktop && n > 1) {
      if (c.kbot < n) ++c.kbot;
      else --c.ktop;
    }
  } else if (mode == 8) {  // 2x2, 3x3, 4x4 window
    const int w = std::min(n, rng.uniform_int(2, 4));
    c.ktop = rng.uniform_int(1, n - w + 1);
    c.kbot = c.ktop + w - 1;
  } else {  // empty or 1x1: quick return
    c.ktop = rng.uniform_int(1, n);
    c.kbot = rng.uniform_int(std::max(1, c.ktop - 2), c.ktop);
  }
  // Isolate the window, as DLAQR5 assumes; now and then do not.
  if (rng.uniform_int(0, 9) != 0) {
    const auto H = [&](int i, int j) -> double& {
      return c.h[(i - 1) + static_cast<std::size_t>(j - 1) * c.ldh];
    };
    if (c.ktop > 1) H(c.ktop, c.ktop - 1) = 0.0;
    if (c.kbot < n && c.kbot >= 1) H(c.kbot + 1, c.kbot) = 0.0;
  }
}

void set_z_range(Rng& rng, Case& c) {
  if (rng.uniform_int(0, 2) == 0) {
    c.iloz = 1;
    c.ihiz = c.n;
  } else {
    c.iloz = rng.uniform_int(1, c.n);
    c.ihiz = rng.uniform_int(c.iloz - 1, c.n);  // iloz - 1: empty range
  }
}

int block_width(Rng& rng, int n) {
  switch (rng.uniform_int(0, 4)) {
    case 0: return 1;
    case 1: return 2;
    case 2: return 3;
    case 3: return rng.uniform_int(1, n);
    default: return n + rng.uniform_int(0, 3);
  }
}

Case separate_case(Rng& rng, int n, int nshfts, int mkind, int skind) {
  Case c;
  c.n = n;
  c.nshfts = nshfts;
  c.mkind = mkind;
  c.skind = skind;
  c.ldh = n + rng.uniform_int(0, 3);
  c.ldz = n + rng.uniform_int(0, 3);
  c.ldv = 3 + rng.uniform_int(0, 2);
  const int nbmps = std::max(1, nshfts / 2);
  const int kdu = 4 * nbmps;
  c.ldu = kdu + rng.uniform_int(0, 2);
  c.nv = block_width(rng, n);
  c.ldwv = c.nv + rng.uniform_int(0, 2);
  c.nh = block_width(rng, n);
  c.ldwh = kdu + rng.uniform_int(0, 2);

  const int len = std::max(nshfts, 0);
  c.sr = noise(rng, len + 2);
  c.si = noise(rng, len + 2);
  c.h = noise(rng, static_cast<std::size_t>(c.ldh) * (n + 1));
  fill_matrix(rng, c.h, n, c.ldh, mkind);
  c.z = noise(rng, static_cast<std::size_t>(c.ldz) * (n + 1));
  c.v = noise(rng, static_cast<std::size_t>(c.ldv) * (nbmps + 1));
  c.u = noise(rng, static_cast<std::size_t>(c.ldu) * (kdu + 1));
  c.wv = noise(rng, static_cast<std::size_t>(c.ldwv) * (kdu + 1));
  c.wh = noise(rng, static_cast<std::size_t>(c.ldwh) * (c.nh + 1));
  fill_shifts(rng, c.sr, c.si, len, c.h, n, c.ldh, skind);
  set_window(rng, c);
  set_z_range(rng, c);
  return c;
}

// DLAQR0's layout: n >= 2*kdu + 4 so that NHO and NVE are at least 1.
Case inplace_case(Rng& rng, int n, int nshfts, int mkind, int skind) {
  Case c;
  c.inplace = true;
  c.n = n;
  c.nshfts = nshfts;
  c.mkind = mkind;
  c.skind = skind;
  c.ldh = n + rng.uniform_int(0, 3);
  c.ldz = n + rng.uniform_int(0, 3);
  c.ldv = 3;
  const int nbmps = std::max(1, nshfts / 2);
  c.sr = noise(rng, nshfts + 2);
  c.si = noise(rng, nshfts + 2);
  c.h = noise(rng, static_cast<std::size_t>(c.ldh) * (n + 1));
  fill_matrix(rng, c.h, n, c.ldh, mkind);
  c.z = noise(rng, static_cast<std::size_t>(c.ldz) * (n + 1));
  c.v = noise(rng, static_cast<std::size_t>(c.ldv) * (nbmps + 1));
  fill_shifts(rng, c.sr, c.si, nshfts, c.h, n, c.ldh, skind);
  set_window(rng, c);
  set_z_range(rng, c);
  return c;
}

int random_order(Rng& rng) {
  const int u = rng.uniform_int(0, 99);
  if (u < 45) return rng.uniform_int(2, 8);
  if (u < 75) return rng.uniform_int(9, 20);
  if (u < 95) return rng.uniform_int(21, 48);
  if (u < 99) return rng.uniform_int(49, 90);
  return rng.uniform_int(1, 1);
}

int random_nshfts(Rng& rng, int n) {
  const int fixed[] = {2, 2, 2, 3, 4, 4, 4, 5, 6, 6, 7, 8, 8, 10, 12, 16};
  const int u = rng.uniform_int(0, 19);
  if (u == 0) return rng.uniform_int(-1, 1);
  if (u < 3) return rng.uniform_int(2, 2 * n + 4);
  return pick(rng, fixed);
}

}  // namespace

int main() {
  Rng rng(20261130);

  // Random inputs, separate arrays.
  for (int rep = 0; rep < 40000; ++rep) {
    const int n = random_order(rng);
    run_all(separate_case(rng, n, random_nshfts(rng, n), rep % kMatrixKinds,
                          rng.uniform_int(0, kShiftKinds - 1)));
  }

  // Every window size from 3 up against few and many shifts, whole matrix and
  // interior window, every matrix kind.
  for (int mkind = 0; mkind < kMatrixKinds; ++mkind)
    for (int n = 2; n <= 12; ++n)
      for (int nshfts : {0, 1, 2, 3, 4, 5, 6, 8, 11, 16, 32})
        for (int rep = 0; rep < 2; ++rep) {
          Case c = separate_case(rng, n, nshfts, mkind, rng.uniform_int(0, kShiftKinds - 1));
          if (rep == 0) {
            c.ktop = 1;
            c.kbot = n;
          }
          run_all(c);
        }

  // Larger orders, long chains.
  for (int rep = 0; rep < 150; ++rep) {
    const int n = rng.uniform_int(60, 160);
    const int shifts[] = {2, 4, 10, 16, 24, 32, 48, 64};
    Case c = separate_case(rng, n, pick(rng, shifts), rep % kMatrixKinds,
                           rng.uniform_int(0, kShiftKinds - 1));
    if (rep % 2 == 0) {
      c.ktop = 1;
      c.kbot = n;
    }
    run_all(c);
  }

  // DLAQR0's in-place layout. DLAQR0 passes an even NS <= (N-3)/6; also the
  // largest NS for which NHO and NVE stay positive.
  for (int rep = 0; rep < 6000; ++rep) {
    int n = rng.uniform_int(12, 48);
    if (rep % 40 == 0) n = rng.uniform_int(76, 150);
    const int nsmax = (n - 4) / 4;
    int ns = 2 * rng.uniform_int(1, std::max(1, nsmax / 2));
    if (rng.uniform_int(0, 3) == 0) ns = 2 * (nsmax / 2);
    run_all(inplace_case(rng, n, ns, rep % kMatrixKinds, rng.uniform_int(0, kShiftKinds - 1)));
  }

  // KACC22 outside {0,1,2} means no accumulation.
  for (int rep = 0; rep < 200; ++rep) {
    const Case c = separate_case(rng, rng.uniform_int(3, 20), random_nshfts(rng, 10),
                                 rep % kMatrixKinds, rng.uniform_int(0, kShiftKinds - 1));
    run_one(c, -1, true, true);
    run_one(c, 3, false, true);
  }

  const long main_inputs = g_inputs, main_calls = g_calls, main_changed = g_h_changed;
  std::printf(
      "dlaqr5: %ld inputs (%ld in place), %ld calls; H changed in %ld; non-finite H or Z in "
      "%ld; NaN in the reference outputs in %ld\n",
      main_inputs, g_inplace_inputs, main_calls, main_changed, g_nonfinite_calls, g_nan_calls);
  CHECK(g_nan_calls == 0, "the main sweeps must stay NaN-free");

  // Stress: Inf, NaN and near-overflow entries planted in H, now and then in a
  // shift. Outside what DLAQR0 passes; every bit must still match except the
  // sign and payload of a NaN.
  g_stress = true;
  for (int rep = 0; rep < 4000; ++rep) {
    const double specials[] = {HUGE_VAL, -HUGE_VAL, std::nan(""), -std::nan(""), 1.7e308};
    const int n = rng.uniform_int(3, 24);
    Case c = separate_case(rng, n, 2 * rng.uniform_int(1, 5), rep % kMatrixKinds,
                           rng.uniform_int(0, kShiftKinds - 1));
    const int count = rng.uniform_int(1, 3);
    for (int q = 0; q < count; ++q) {
      const int j = rng.uniform_int(1, n);
      const int i = rng.uniform_int(1, std::min(n, j + 1));
      c.h[(i - 1) + static_cast<std::size_t>(j - 1) * c.ldh] = pick(rng, specials);
    }
    if (rep % 8 == 0) c.sr[0] = pick(rng, specials);
    run_all(c);
  }
  // Negligible subdiagonals with NaN or Inf on and above the diagonal: a NaN
  // can then reach TST1 while H(k+1,k) is below SMLNUM, which is where the
  // operand order of MAX(SMLNUM, ULP*TST) shows in the values.
  for (int rep = 0; rep < 4000; ++rep) {
    const double specials[] = {HUGE_VAL, -HUGE_VAL, std::nan(""), -std::nan("")};
    const double subs[] = {1e-300, -1e-300, 1e-295, 1e-308, 4.9e-324, 0.0};
    const int n = rng.uniform_int(3, 16);
    Case c = separate_case(rng, n, 2 * rng.uniform_int(1, 4), 0,
                           rng.uniform_int(0, kShiftKinds - 1));
    const auto H = [&](int i, int j) -> double& {
      return c.h[(i - 1) + static_cast<std::size_t>(j - 1) * c.ldh];
    };
    for (int i = 1; i < n; ++i) H(i + 1, i) = pick(rng, subs);
    const int count = rng.uniform_int(1, 2);
    for (int q = 0; q < count; ++q) {
      const int j = rng.uniform_int(1, n);
      H(rng.uniform_int(0, 1) ? j : rng.uniform_int(1, j), j) = pick(rng, specials);
    }
    run_all(c);
  }

  std::printf(
      "dlaqr5 stress: %ld inputs, %ld calls, NaN in the reference outputs in %ld; arrays "
      "differing in values: %ld; arrays differing in NaN sign/payload only: %ld with finite "
      "input, %ld with non-finite input\n",
      g_inputs - main_inputs, g_calls - main_calls, g_nan_calls, g_value_mismatch,
      g_nan_only_finite_in, g_nan_only_nonfinite_in);
  CHECK(g_h_changed > g_calls / 2, "the sweep did something");
  return tu::finish("test_dlaqr5");
}
