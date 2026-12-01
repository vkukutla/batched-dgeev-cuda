// Unit test: lapack_cpp::dlanv2 and lapack_cpp::dlahqr vs the reference
// DLANV2 / DLAHQR, bit for bit, plus the "split composition" test.
//
// Refs:    [LAP12]; [AT97]
//
// Three parts:
//   1. dlanv2 on a grid of 2x2 inputs (b = 0, c = 0, a = d, same and opposite
//      sign b/c, near-equal real eigenvalues, magnitudes 1e+-300 so the
//      SAFMN2/SAFMX2 rescaling loop runs), and on random structured families.
//   2. dlahqr vs dlahqr_ for (wantt, wantz) in {FF, TF, TT, FT} on Hessenberg
//      matrices from dgehd2_ (random and DPR1 inputs) and on hand-built
//      edge cases (cyclic shift: forces exceptional shifts; zero, triangular,
//      split, graded, tiny and huge matrices), across kSizes, ilo/ihi
//      subranges and iloz/ihiz subranges. H, Z, wr, wi and info must all be
//      bit-identical.
//   3. Split composition: a test-only driver runs the same iteration as
//      lapack_cpp::dlahqr, but (a) find_split and find_start evaluate EVERY
//      index's test in random order and take the max, with find_start then
//      recomputing v at the chosen index, and (b) every apply call's J range
//      is cut into random chunks applied in random order (Z updates at a
//      random point of the pass). It must also match dlahqr_ bit for bit.
//      This is the GPU decomposition proved on the CPU.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <map>
#include <utility>
#include <vector>

#include "fortran_ref.hpp"
#include "lapack_cpp/dlahqr.hpp"
#include "test_util.hpp"

namespace lc = lapack_cpp;
using tu::Rng;

namespace {

// ===========================================================================
// Part 1: dlanv2
// ===========================================================================

struct Dlanv2Tally {
  long total = 0, c0 = 0, b0 = 0, eq_opp = 0, real_branch = 0, scaled_branch = 0,
       scaled_up = 0, scaled_down = 0, scaled_real_out = 0, scaled_cplx_out = 0;
};
Dlanv2Tally g_v2;

// Which branch of DLANV2 the input takes. Mirrors the tests at dlanv2.f:164-197
// so the test can assert that every branch, including both rescaling
// directions (dlanv2.f:223-234), was hit.
void tally_dlanv2(double a, double b, double c, double d, double c_out) {
  ++g_v2.total;
  if (c == 0.0) { ++g_v2.c0; return; }
  if (b == 0.0) { ++g_v2.b0; return; }
  if ((a - d) == 0.0 && lc::fsign(1.0, b) != lc::fsign(1.0, c)) { ++g_v2.eq_opp; return; }
  const double temp = a - d, p = 0.5 * temp;
  const double bcmax = std::fmax(std::fabs(b), std::fabs(c));
  const double bcmis = std::fmin(std::fabs(b), std::fabs(c)) * lc::fsign(1.0, b) * lc::fsign(1.0, c);
  const double scale = std::fmax(std::fabs(p), bcmax);
  const double z = (p / scale) * p + (bcmax / scale) * bcmis;
  if (z >= 4.0 * lc::mach::prec) { ++g_v2.real_branch; return; }
  ++g_v2.scaled_branch;
  const double sigma = b + c;
  const double s = std::fmax(std::fabs(temp), std::fabs(sigma));
  if (s >= 0x1p485) ++g_v2.scaled_up;
  if (s <= 0x1p-485) ++g_v2.scaled_down;
  if (s >= 0x1p485 || s <= 0x1p-485) {
    if (c_out == 0.0) ++g_v2.scaled_real_out; else ++g_v2.scaled_cplx_out;
  }
}

void compare_dlanv2(double a, double b, double c, double d) {
  double x[10] = {a, b, c, d, 11, 12, 13, 14, 15, 16};
  double y[10] = {a, b, c, d, 11, 12, 13, 14, 15, 16};
  lc::dlanv2(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8], x[9]);
  fref::dlanv2(y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7], y[8], y[9]);
  tally_dlanv2(a, b, c, d, x[2]);
  const long fd = tu::first_diff(x, y, 10);
  const long at = fd < 0 ? 0 : fd;
  CHECK(fd < 0, "dlanv2 in=(%.17g %.17g %.17g %.17g) first diff at output %ld: ours=%.17g ref=%.17g",
        a, b, c, d, fd, x[at], y[at]);
}

void test_dlanv2() {
  // The constant SAFMN2 = 2^-485 that dlanv2 hard-codes must be what the
  // Fortran computes: DLAMCH('B')**INT(LOG(SAFMIN/EPS)/LOG(DLAMCH('B'))/TWO).
  {
    const double safmin = fref::dlamch('S'), eps = fref::dlamch('P'), base = fref::dlamch('B');
    const int e = static_cast<int>(std::log(safmin / eps) / std::log(base) / 2.0);
    CHECK(std::ldexp(1.0, e) == 0x1p-485, "SAFMN2 exponent from libm is %d", e);
    // The constant dlanv2 really uses (a wrong exponent changes DLANV2's bits
    // only in extreme over/underflow corners, so the grid alone would miss it).
    CHECK(tu::bits_equal(lc::detail::kDlanv2Safmn2, std::ldexp(1.0, e)),
          "detail::kDlanv2Safmn2 = %a, libm gives 2^%d", lc::detail::kDlanv2Safmn2, e);
    // DLAMCH values the port assumes (config.hpp mach::), porting note 2.
    CHECK(tu::bits_equal(safmin, lc::mach::sfmin), "sfmin");
    CHECK(tu::bits_equal(eps, lc::mach::prec), "prec");
    CHECK(tu::bits_equal(fref::dlamch('E'), lc::mach::eps), "eps");
  }

  // Full grid: zeros of both signs, +-1, 2, 0.5, 3, small, large, subnormal,
  // and the extremes 1e+-200, 1e+-300 (no Inf can form: a-d <= 2e300).
  const double u = 1.0 + 0x1p-52;
  const std::vector<double> g = {0.0,   -0.0,   1.0,    -1.0,   2.0,    -2.0,   0.5,
                                 -3.0,  1e-3,   -1e-3,  1e3,    -1e3,   1e-200, -1e-200,
                                 1e200, -1e200, u,      -u,     1e-300, 1e300,  -1e300,
                                 1e-310};
  for (double a : g)
    for (double b : g)
      for (double c : g)
        for (double d : g) compare_dlanv2(a, b, c, d);

  // Structured random families.
  const double scales[] = {1.0,   1e-3,   1e3,    1e-100, 1e100,  1e-150, 1e150,
                           1e-160, 1e160, 1e-200, 1e200,  1e-250, 1e250,  1e-300, 1e300};
  Rng rng(424242);
  for (double sc : scales) {
    for (int rep = 0; rep < 4000; ++rep) {
      const double x = rng.normal() * sc, y = rng.normal() * sc;
      const double sgn = rng.uniform_int(0, 1) ? 1.0 : -1.0;
      // Fully random.
      compare_dlanv2(rng.normal() * sc, rng.normal() * sc, rng.normal() * sc, rng.normal() * sc);
      // a = d (the equal-diagonal early exit and its neighbours).
      compare_dlanv2(x, y, sgn * std::fabs(rng.normal() * sc), x);
      compare_dlanv2(x, y, -y, x);
      compare_dlanv2(x, y, y, x);
      // Zero b or c, with signed zeros.
      compare_dlanv2(x, rng.uniform_int(0, 1) ? 0.0 : -0.0, y, rng.normal() * sc);
      compare_dlanv2(x, y, rng.uniform_int(0, 1) ? 0.0 : -0.0, rng.normal() * sc);
      // Near-equal real eigenvalues: (a-d)^2/4 + b*c ~ 0 with b*c < 0, which
      // puts z at the 4*eps threshold; straddle it. The "p" is a-d over 2.
      const double dd = rng.normal() * sc;
      const double pp = rng.normal() * sc;           // half of a-d
      const double aa = dd + 2.0 * pp;
      const double bb = x;
      if (bb != 0.0) {
        const double cc = -(pp * pp / bb);
        for (double del : {0.0, 1e-17, -1e-17, 1e-16, -1e-16, 1e-15, -1e-15, 1e-12, -1e-12}) {
          compare_dlanv2(aa, bb, cc * (1.0 + del), dd);
          compare_dlanv2(aa, -bb, -cc * (1.0 + del), dd);
          compare_dlanv2(dd, bb, cc * (1.0 + del), aa);
        }
        // Exactly equal real eigenvalues, same-sign b/c: b*c = p^2 > 0 is not
        // the near-equal case, but a = d + tiny keeps z small.
        compare_dlanv2(dd * u, bb, -cc, dd);
      }
      // Complex pair: a = d + tiny difference, b*c < 0.
      compare_dlanv2(dd * u, x, -std::fabs(y), dd);
      compare_dlanv2(dd, -std::fabs(x), std::fabs(y), dd * u);
    }
  }

  // Coverage: every branch and both rescaling directions must have been hit.
  std::printf("dlanv2: %ld inputs; c==0 %ld, b==0 %ld, a==d&opp %ld, real %ld, "
              "z<4eps %ld (SAFMX2 rescale %ld, SAFMN2 rescale %ld; of those c==0 out %ld, c!=0 out %ld)\n",
              g_v2.total, g_v2.c0, g_v2.b0, g_v2.eq_opp, g_v2.real_branch, g_v2.scaled_branch,
              g_v2.scaled_up, g_v2.scaled_down, g_v2.scaled_real_out, g_v2.scaled_cplx_out);
  CHECK(g_v2.c0 > 100 && g_v2.b0 > 100 && g_v2.eq_opp > 100 && g_v2.real_branch > 100,
        "branch coverage");
  CHECK(g_v2.scaled_branch > 100, "z < 4*eps branch coverage");
  CHECK(g_v2.scaled_up > 50, "SAFMX2 rescale coverage: %ld", g_v2.scaled_up);
  CHECK(g_v2.scaled_down > 50, "SAFMN2 rescale coverage: %ld", g_v2.scaled_down);
  CHECK(g_v2.scaled_real_out > 10 && g_v2.scaled_cplx_out > 10, "rescaled real/complex outputs");
}

// ===========================================================================
// Part 3 helper first: the split-composition driver (test only)
// ===========================================================================

struct DriverStats {
  long sweeps = 0;      // QR sweeps (iterations that reached the bulge chase)
  long defl1 = 0;       // 1x1 deflations
  long defl2 = 0;       // 2x2 deflations
  long exsh20 = 0;      // exceptional shifts, MOD(KDEFL,20)==0 variant
  long exsh10 = 0;      // exceptional shifts, MOD(KDEFL,10)==0 variant
  long failures = 0;    // info > 0
  long matrices = 0;
  void add(const DriverStats& o) {
    sweeps += o.sweeps; defl1 += o.defl1; defl2 += o.defl2; exsh20 += o.exsh20;
    exsh10 += o.exsh10; failures += o.failures; matrices += o.matrices;
  }
};

// DO 30 as the GPU does it: test every K (here in random order), take the max.
int split_find_split(const lc::Mat& h, int l, int i, int ilo, int ihi, double smlnum,
                     double ulp, Rng& rng) {
  std::vector<int> ks;
  for (int k = l + 1; k <= i; ++k) ks.push_back(k);
  tu::shuffle(ks, rng);
  int best = l;
  for (int k : ks)
    if (lc::dlahqr_split_test(h, k, ilo, ihi, smlnum, ulp) && k > best) best = k;
  return best;
}

// DO 50 as the GPU does it: test every M, each into its own scratch v, take
// the max, then recompute v at that M.
int split_find_start(const lc::Mat& h, int l, int i, double rt1r, double rt1i,
                     double rt2r, double rt2i, double ulp, double* v, Rng& rng) {
  std::vector<int> ms;
  for (int m = l; m <= i - 2; ++m) ms.push_back(m);
  tu::shuffle(ms, rng);
  int best = -1;
  for (int m : ms) {
    double scratch[3] = {-1.0, -2.0, -3.0};
    if (lc::dlahqr_start_test(h, m, l, rt1r, rt1i, rt2r, rt2i, ulp, scratch) && m > best) best = m;
  }
  lc::dlahqr_start_test(h, best, l, rt1r, rt1i, rt2r, rt2i, ulp, v);
  return best;
}

// Cut [lo, hi] into random contiguous chunks and call f(jlo, jhi) on each in
// random order. Chunk length 1 is favoured so the one-column case is exercised.
template <class F>
void for_random_chunks(int lo, int hi, Rng& rng, F&& f) {
  if (hi < lo) return;
  std::vector<std::pair<int, int>> chunks;
  for (int pos = lo; pos <= hi;) {
    const int maxlen = hi - pos + 1;
    const int len = (rng.uniform_int(0, 3) == 0) ? 1 : rng.uniform_int(1, maxlen);
    chunks.emplace_back(pos, pos + len - 1);
    pos += len;
  }
  tu::shuffle(chunks, rng);
  for (const auto& c : chunks) f(c.first, c.second);
}

// The same iteration as lapack_cpp::dlahqr (control flow copied from it), with
// the two changes described at the top of this file.
void split_dlahqr(bool wantt, bool wantz, int n, int ilo, int ihi, double* h, int ldh,
                  double* wr, double* wi, int iloz, int ihiz, double* z, int ldz,
                  int& info, Rng& rng, DriverStats& st) {
  const lc::Mat hm{h, ldh};
  const lc::Mat zm{z, ldz};
  info = 0;
  ++st.matrices;
  if (n == 0) return;
  if (ilo == ihi) {
    wr[ilo - 1] = hm(ilo, ilo);
    wi[ilo - 1] = 0.0;
    return;
  }
  for (int j = ilo; j <= ihi - 3; ++j) {
    hm(j + 2, j) = 0.0;
    hm(j + 3, j) = 0.0;
  }
  if (ilo <= ihi - 2) hm(ihi, ihi - 2) = 0.0;

  const int nh = ihi - ilo + 1;
  const double ulp = lc::mach::prec;
  const double smlnum = lc::mach::sfmin * (static_cast<double>(nh) / ulp);
  int i1 = 0, i2 = 0;
  if (wantt) { i1 = 1; i2 = n; }
  const int itmax = 30 * lc::imax(10, nh);
  int kdefl = 0;

  int i = ihi;
  for (;;) {
    int l = ilo;
    if (i < ilo) return;
    bool split_off = false;
    for (int its = 0; its <= itmax; ++its) {
      l = split_find_split(hm, l, i, ilo, ihi, smlnum, ulp, rng);
      if (l > ilo) hm(l, l - 1) = 0.0;
      if (l >= i - 1) { split_off = true; break; }
      kdefl = kdefl + 1;
      if (!wantt) { i1 = l; i2 = i; }

      if (kdefl % 20 == 0) ++st.exsh20;
      else if (kdefl % 10 == 0) ++st.exsh10;
      ++st.sweeps;

      double rt1r, rt1i, rt2r, rt2i;
      lc::dlahqr_shifts(hm, l, i, kdefl, rt1r, rt1i, rt2r, rt2i);
      double v[3];
      const int m = split_find_start(hm, l, i, rt1r, rt1i, rt2r, rt2i, ulp, v, rng);

      for (int k = m; k <= i - 1; ++k) {
        double t1;
        int nr;
        lc::dlahqr_reflector(hm, k, m, l, i, v, t1, nr);
        // Z is independent of H: update it before, between or after the two H
        // updates, at random.
        const int zpos = rng.uniform_int(0, 2);
        auto do_z = [&] {
          if (wantz)
            for_random_chunks(iloz, ihiz, rng, [&](int a, int b) {
              lc::dlahqr_apply_z(zm, k, nr, v, t1, a, b);
            });
        };
        if (zpos == 0) do_z();
        for_random_chunks(k, i2, rng, [&](int a, int b) {
          lc::dlahqr_apply_left(hm, k, nr, v, t1, a, b);
        });
        if (zpos == 1) do_z();
        // Right update only after ALL left chunks are done .
        for_random_chunks(i1, lc::imin(k + 3, i), rng, [&](int a, int b) {
          lc::dlahqr_apply_right(hm, k, nr, v, t1, a, b);
        });
        if (zpos == 2) do_z();
      }
    }
    if (!split_off) {
      info = i;
      ++st.failures;
      return;
    }
    if (l == i) ++st.defl1; else ++st.defl2;
    lc::dlahqr_deflate(wantt, wantz, l, i, i1, i2, hm, wr, wi, iloz, ihiz, zm);
    kdefl = 0;
    i = l - 1;
  }
}

// ===========================================================================
// Part 2: dlahqr inputs
// ===========================================================================

enum class Gen {
  RandomDgehd2,   // random N(0,1) matrix through dgehd2_ (the pipeline's input)
  Dpr1Dgehd2,     // diagonal-plus-rank-one matrix through dgehd2_
  RandomHess,     // random upper Hessenberg, built directly
  Cyclic,         // cyclic shift: zero diagonal; needs exceptional shifts
  Zero,           // all zero
  UpperTri,       // already triangular: every subdiagonal is zero
  Splits,         // Hessenberg with exact zero / tiny / just-negligible subdiagonals
  Graded,         // rows and columns scaled over many decades
  Tiny,           // entries near SMLNUM = ~1e-291
  Huge,           // entries ~1e150
  Ones,           // all ones on and above the subdiagonal: repeated eigenvalues
  Block,          // block diagonal of 2x2 rotations + scaled: complex pairs, exact splits
  Boundary,       // subdiagonals exactly on the deflation thresholds (<= vs <)
  NanHess,        // contains a NaN: nothing can converge, so DLAHQR must return info > 0
};
const Gen kGens[] = {Gen::RandomDgehd2, Gen::Dpr1Dgehd2, Gen::RandomHess, Gen::Cyclic,
                     Gen::Zero,         Gen::UpperTri, Gen::Splits,     Gen::Graded,
                     Gen::Tiny,         Gen::Huge,     Gen::Ones,       Gen::Block,
                     Gen::Boundary};
const char* gen_name(Gen g) {
  switch (g) {
    case Gen::RandomDgehd2: return "random+dgehd2";
    case Gen::Dpr1Dgehd2: return "dpr1+dgehd2";
    case Gen::RandomHess: return "random-hess";
    case Gen::Cyclic: return "cyclic";
    case Gen::Zero: return "zero";
    case Gen::UpperTri: return "upper-tri";
    case Gen::Splits: return "splits";
    case Gen::Graded: return "graded";
    case Gen::Tiny: return "tiny";
    case Gen::Huge: return "huge";
    case Gen::Ones: return "ones";
    case Gen::Block: return "block";
    case Gen::Boundary: return "boundary";
    case Gen::NanHess: return "nan";
  }
  return "?";
}

using Vec = std::vector<double>;
inline std::size_t ix(int i, int j, int ld) {  // 1-based (i, j), column-major
  return static_cast<std::size_t>(i - 1) + static_cast<std::size_t>(j - 1) * ld;
}

// Diagonal-plus-rank-one matrix H = A - b*c^T/d in real block form: complex pole pairs as 2x2 blocks [[re, im], [-im, re]]
// with b = (2, 0), a real pole as a 1x1 block with b = 1. Poles are spread
// over 4 decades (2*pi*1e6 .. 2*pi*1e10 rad/s) and lightly damped, residues
// scale with the pole, so the matrix is badly graded.
// (tests/common/generators.hpp has the full set; this one is local to the test.)
Vec dpr1_like(int n, std::uint64_t seed, int ld) {
  Rng rng(seed);
  Vec a(static_cast<std::size_t>(ld) * (n > 0 ? n : 1), 0.0);
  for (int j = 1; j <= n; ++j)                                   // padding rows: random
    for (int i = n + 1; i <= ld; ++i) a[ix(i, j, ld)] = rng.normal();
  const double two_pi = 6.283185307179586;
  const int npairs = n / 2, nreal = n % 2;
  Vec b(n, 0.0), ct(n, 0.0);
  int r = 1;
  for (int p = 0; p < npairs + nreal; ++p) {
    const bool real_pole = (p >= npairs);
    const double frac = (npairs + nreal) > 1 ? static_cast<double>(p) / (npairs + nreal - 1) : 0.5;
    const double w = two_pi * std::pow(10.0, 6.0 + 4.0 * frac + rng.uniform(-0.05, 0.05));
    const double re = -w * rng.uniform(0.005, 0.05);
    if (real_pole) {
      a[ix(r, r, ld)] = re;
      b[r - 1] = 1.0;
      ct[r - 1] = rng.normal() * w * std::pow(10.0, rng.uniform(-3.0, 0.0));
      r += 1;
    } else {
      a[ix(r, r, ld)] = re;
      a[ix(r, r + 1, ld)] = w;
      a[ix(r + 1, r, ld)] = -w;
      a[ix(r + 1, r + 1, ld)] = re;
      b[r - 1] = 2.0;
      b[r] = 0.0;
      ct[r - 1] = rng.normal() * w * std::pow(10.0, rng.uniform(-3.0, 0.0));
      ct[r] = rng.normal() * w * std::pow(10.0, rng.uniform(-3.0, 0.0));
      r += 2;
    }
  }
  const double dt = 0.5 + rng.uniform(0.0, 1.0);
  for (int j = 1; j <= n; ++j)
    for (int i = 1; i <= n; ++i) a[ix(i, j, ld)] = a[ix(i, j, ld)] - b[i - 1] * ct[j - 1] / dt;
  return a;
}

// The pipeline's input: a general matrix reduced by dgehd2_ on ilo..ihi.
Vec through_dgehd2(Vec a, int n, int ilo, int ihi, int ld) {
  Vec tau(n > 1 ? n : 1), work(n > 1 ? n : 1);
  int info = 0;
  fref::dgehd2(n, ilo, ihi, a.data(), ld, tau.data(), work.data(), info);
  return a;
}

// Fill everything strictly below the subdiagonal with N(0,1) garbage, like
// the Householder vectors DGEHD2 leaves there (dlahqr clears only part of it).
void add_garbage(Vec& a, int n, int ld, Rng& rng) {
  for (int j = 1; j <= n; ++j)
    for (int i = j + 2; i <= n; ++i) a[ix(i, j, ld)] = rng.normal();
}

Vec make_matrix(Gen g, int n, std::uint64_t seed, int ilo, int ihi, int ld) {
  Rng rng(seed * 7919 + 13);
  switch (g) {
    case Gen::RandomDgehd2: return through_dgehd2(tu::random_matrix(n, seed, ld), n, ilo, ihi, ld);
    case Gen::Dpr1Dgehd2: return through_dgehd2(dpr1_like(n, seed, ld), n, ilo, ihi, ld);
    default: break;
  }
  Vec a = tu::random_hessenberg(n, seed, ld);
  switch (g) {
    case Gen::RandomHess: break;
    case Gen::Cyclic:
      for (int j = 1; j <= n; ++j)
        for (int i = 1; i <= j + 1 && i <= n; ++i) a[ix(i, j, ld)] = 0.0;
      for (int j = 1; j < n; ++j) a[ix(j + 1, j, ld)] = 1.0;
      if (n >= 2) a[ix(1, n, ld)] = 1.0;
      break;
    case Gen::Zero:
      for (int j = 1; j <= n; ++j)
        for (int i = 1; i <= n; ++i) a[ix(i, j, ld)] = 0.0;
      break;
    case Gen::UpperTri:
      for (int j = 1; j < n; ++j) a[ix(j + 1, j, ld)] = 0.0;
      break;
    case Gen::Splits:
      for (int j = 1; j < n; ++j) {
        const int what = rng.uniform_int(0, 9);
        double& s = a[ix(j + 1, j, ld)];
        const double dsum = std::fabs(a[ix(j, j, ld)]) + std::fabs(a[ix(j + 1, j + 1, ld)]);
        if (what == 0 || what == 1) s = 0.0;
        else if (what == 2) s = 1e-300;
        else if (what == 3) s = lc::mach::prec * 0.5 * dsum;       // just below the AT test
        else if (what == 4) s = lc::mach::prec * 2.0 * dsum;       // just above it
        else if (what == 5) s = lc::mach::prec * dsum * rng.uniform(0.1, 3.0);
        else if (what == 6) { a[ix(j, j, ld)] = 0.0; a[ix(j + 1, j + 1, ld)] = 0.0; s *= 1e-14; }  // TST == 0
      }
      break;
    case Gen::Graded: {
      Vec e(n);
      for (double& x : e) x = rng.uniform(-60.0, 60.0);
      for (int j = 1; j <= n; ++j)
        for (int i = 1; i <= std::min(n, j + 1); ++i)
          a[ix(i, j, ld)] *= std::pow(10.0, e[i - 1] - e[j - 1]);
      break;
    }
    case Gen::Tiny: {
      const double sc = (seed % 3 == 0) ? 1e-292 : (seed % 3 == 1) ? 1e-290 : 1e-280;
      for (int j = 1; j <= n; ++j)
        for (int i = 1; i <= std::min(n, j + 1); ++i) a[ix(i, j, ld)] *= sc;
      break;
    }
    case Gen::Huge:
      for (int j = 1; j <= n; ++j)
        for (int i = 1; i <= std::min(n, j + 1); ++i) a[ix(i, j, ld)] *= 1e150;
      break;
    case Gen::Ones:
      for (int j = 1; j <= n; ++j)
        for (int i = 1; i <= std::min(n, j + 1); ++i) a[ix(i, j, ld)] = 1.0;
      break;
    case Gen::Block: {
      // 2x2 blocks [[x, y], [-y, x]] on the diagonal, exact zero between them,
      // plus a few weak couplings above the diagonal.
      for (int j = 1; j <= n; ++j)
        for (int i = 1; i <= std::min(n, j + 1); ++i) a[ix(i, j, ld)] = rng.normal() * 1e-3;
      for (int r = 1; r + 1 <= n; r += 2) {
        const double x = rng.normal(), y = std::fabs(rng.normal()) + 0.1;
        a[ix(r, r, ld)] = x;
        a[ix(r, r + 1, ld)] = y;
        a[ix(r + 1, r, ld)] = -y;
        a[ix(r + 1, r + 1, ld)] = x;
        if (r + 2 <= n) a[ix(r + 2, r + 1, ld)] = 0.0;
      }
      break;
    }
    case Gen::Boundary: {
      // Put subdiagonals exactly on the thresholds of dlahqr_split_test so a
      // "<=" turned into "<" would change which K splits. With a unit diagonal
      // and H(K-1,K) = +-1 the Ahues-Tisseur test reads
      //   ba*(ab/s) = H(K,K-1)*(1/2)  against  max(SMLNUM, ulp*(0*...)) = SMLNUM,
      // all exact powers-of-two arithmetic, so H(K,K-1) = 2*SMLNUM is equality.
      const int nh = ihi - ilo + 1;
      const double smlnum = lc::mach::sfmin * (static_cast<double>(nh) / lc::mach::prec);
      for (int j = 1; j <= n; ++j) a[ix(j, j, ld)] = 1.0;
      for (int j = 1; j < n; ++j) {
        double& s = a[ix(j + 1, j, ld)];
        a[ix(j, j + 1, ld)] = rng.uniform_int(0, 1) ? 1.0 : -1.0;
        switch (rng.uniform_int(0, 6)) {
          case 0: s = smlnum; break;                           // first test: |H| == SMLNUM
          case 1: s = std::nextafter(smlnum, 1.0); break;      // just above it
          case 2: s = 2.0 * smlnum; break;                     // AT test: equality
          case 3: s = std::nextafter(2.0 * smlnum, 1.0); break;   // AT test: just above
          case 4: s = std::nextafter(2.0 * smlnum, 0.0); break;   // AT test: just below
          case 5: s = (rng.uniform_int(0, 1) ? -1.0 : 1.0) * 2.0 * smlnum; break;
          default: break;                                      // keep the random value
        }
      }
      // |H(K,K-1)| == SMLNUM exactly where the FIRST test alone decides: zero
      // diagonal and zero neighbouring subdiagonals give TST = 0, so
      // ulp*TST = 0 and neither later test can deflate the entry. (Elsewhere
      // the Ahues-Tisseur test also accepts it, hiding a "<=" turned "<".)
      for (int rep = 0; rep < 2 && n >= 2; ++rep) {
        const int j = rng.uniform_int(1, n - 1);
        a[ix(j, j, ld)] = 0.0;
        a[ix(j + 1, j + 1, ld)] = 0.0;
        if (j > 1) a[ix(j, j - 1, ld)] = 0.0;
        if (j + 2 <= n) a[ix(j + 2, j + 1, ld)] = 0.0;
        a[ix(j + 1, j, ld)] = rng.uniform_int(0, 1) ? smlnum : std::nextafter(smlnum, 1.0);
      }
      break;
    }
    default: break;
  }
  if (seed % 2 == 0) add_garbage(a, n, ld, rng);
  return a;
}

// ilo/ihi pairs: the full range plus subranges chosen to hit the corners of
// the trash clearing (ihi-ilo = 1, 2, 3), ilo > 1, ihi < n, and ilo == ihi.
std::vector<std::pair<int, int>> ranges_for(int n, Rng& rng, bool many) {
  std::vector<std::pair<int, int>> r;
  auto add = [&](int lo, int hi) {
    if (lo < 1 || hi > n || lo > hi) return;
    for (auto& p : r)
      if (p.first == lo && p.second == hi) return;
    r.emplace_back(lo, hi);
  };
  add(1, n);
  if (n >= 3) { add(2, n); add(1, n - 1); }
  if (many) {
    if (n >= 4) add(2, n - 1);
    if (n >= 5) add(2, 3 + rng.uniform_int(0, 2));       // short windows (nh = 2..4)
    if (n >= 3) { const int k = rng.uniform_int(1, n); add(k, k); }  // ilo == ihi
    if (n >= 6) {
      const int lo = rng.uniform_int(1, n - 2);
      add(lo, rng.uniform_int(lo + 1, n));
    }
  }
  return r;
}

struct Summary {
  long cases = 0, infos_nonzero = 0;
  DriverStats stats;
  // average sweeps for the full range, eigenvalues-only, by generator and n
  std::map<std::pair<int, int>, std::pair<long, long>> sweeps;  // (gen, n) -> (sweeps, matrices)
};

// One matrix, one mode: reference vs lapack_cpp::dlahqr vs the split driver.
void run_case(Gen g, int n, int ilo, int ihi, int iloz, int ihiz, bool wantt, bool wantz,
              const Vec& h0, int ldh, const Vec& z0, int ldz, std::uint64_t seed, Summary& sum,
              bool nan_ok = false) {
  // With NaN in the matrix only the NaN payload/sign may legitimately differ
  // (the operand order of a commutative op is the compiler's choice), so
  // there any NaN matches any NaN; everywhere else the match is bit for bit.
  // The sign and payload of a NaN are not part of the contract (first_diff and the failure message already ignore
  // them), and they differ between compilers: the "split boundary" cases that end in info > 0 (n >= 130, seed 113) leave
  // a NaN (probably from inf - inf; not confirmed) whose sign or payload differs between GCC 13.3 and GCC 16. Hence bits_equal_nan always; every non-NaN
  // element is still compared bit for bit.
  (void)nan_ok;
  auto same = [](const double* a, const double* b, std::size_t cnt) {
    return tu::bits_equal_nan(a, b, cnt);
  };
  Vec hr = h0, hc = h0, hs = h0, zr = z0, zc = z0, zs = z0;
  const int wlen = n > 0 ? n : 1;
  Vec wrr(wlen, 12345.678), wir(wlen, -87654.321), wrc = wrr, wic = wir, wrs = wrr, wis = wir;
  int infor = -77, infoc = -78, infos = -79;

  fref::dlahqr(wantt, wantz, n, ilo, ihi, hr.data(), ldh, wrr.data(), wir.data(), iloz, ihiz,
               zr.data(), ldz, infor);
  lc::dlahqr(wantt, wantz, n, ilo, ihi, hc.data(), ldh, wrc.data(), wic.data(), iloz, ihiz,
             zc.data(), ldz, infoc);
  Rng rng(seed * 1000003ULL + static_cast<std::uint64_t>(n) * 31 + (wantt ? 2 : 0) + (wantz ? 1 : 0));
  DriverStats st;
  split_dlahqr(wantt, wantz, n, ilo, ihi, hs.data(), ldh, wrs.data(), wis.data(), iloz, ihiz,
               zs.data(), ldz, infos, rng, st);

  ++sum.cases;
  if (infor != 0) ++sum.infos_nonzero;
  sum.stats.add(st);
  if (!wantt && !wantz && ilo == 1 && ihi == n)
    {
      auto& e = sum.sweeps[{static_cast<int>(g), n}];
      e.first += st.sweeps;
      e.second += 1;
    }

#define CMP(what, ours_h, ours_z, ours_wr, ours_wi, ours_info)                                   \
  do {                                                                                          \
    const bool ok_info = (ours_info) == infor;                                                  \
    const bool ok_h = same(ours_h.data(), hr.data(), hr.size());                                \
    const bool ok_z = same(ours_z.data(), zr.data(), zr.size());                                \
    const bool ok_wr = same(ours_wr.data(), wrr.data(), wrr.size());                            \
    const bool ok_wi = same(ours_wi.data(), wir.data(), wir.size());                            \
    CHECK(ok_info && ok_h && ok_z && ok_wr && ok_wi,                                            \
          "%s %s n=%d ilo=%d ihi=%d iloz=%d ihiz=%d wantt=%d wantz=%d seed=%llu: info %d/%d "   \
          "H@%ld Z@%ld wr@%ld wi@%ld",                                                          \
          what, gen_name(g), n, ilo, ihi, iloz, ihiz, (int)wantt, (int)wantz,                   \
          (unsigned long long)seed, (int)(ours_info), infor,                                    \
          tu::first_diff(ours_h.data(), hr.data(), hr.size()),                                  \
          tu::first_diff(ours_z.data(), zr.data(), zr.size()),                                  \
          tu::first_diff(ours_wr.data(), wrr.data(), wrr.size()),                               \
          tu::first_diff(ours_wi.data(), wir.data(), wir.size()));                              \
  } while (0)
  CMP("dlahqr", hc, zc, wrc, wic, infoc);
  CMP("split", hs, zs, wrs, wis, infos);
#undef CMP
}

void test_dlahqr(Summary& sum) {
  // n = 0: DLAHQR returns at once and touches nothing.
  {
    Vec h(1, 3.0), z(1, 4.0), w(1, 5.0), w2(1, 6.0);
    Vec h2 = h, z2 = z, wa = w, wb = w2;
    int ir = -1, ic = -1;
    fref::dlahqr(true, true, 0, 1, 0, h.data(), 1, w.data(), w2.data(), 1, 0, z.data(), 1, ir);
    lc::dlahqr(true, true, 0, 1, 0, h2.data(), 1, wa.data(), wb.data(), 1, 0, z2.data(), 1, ic);
    CHECK(ir == 0 && ic == 0 && h == h2 && z == z2 && w == wa && w2 == wb, "n = 0");
  }

  std::vector<int> sizes = tu::kSizes;
  for (int n : sizes) {
    const int nseeds = n <= 80 ? 3 : 2;
    const bool many = n <= 80;
    for (int seed = 0; seed < nseeds; ++seed) {
      Rng rrng(900 + seed * 131 + n);
      const auto ranges = ranges_for(n, rrng, many);
      for (Gen g : kGens) {
        for (const auto& r : ranges) {
          const int ilo = r.first, ihi = r.second;
          const int ldh = (rrng.uniform_int(0, 1) ? n + 5 : n);
          const int ldz = (rrng.uniform_int(0, 1) ? n + 3 : n);
          const std::uint64_t s = static_cast<std::uint64_t>(seed) * 100 + 1 + static_cast<int>(g);
          const Vec h0 = make_matrix(g, n, s, ilo, ihi, ldh);
          const Vec z0 = tu::random_matrix(n, s + 77, ldz);
          // iloz/ihiz: the whole of Z, the ilo..ihi rows, or a random subrange.
          int iloz = 1, ihiz = n;
          const int zsel = rrng.uniform_int(0, 2);
          if (zsel == 1) { iloz = ilo; ihiz = ihi; }
          else if (zsel == 2) { iloz = rrng.uniform_int(1, n); ihiz = rrng.uniform_int(iloz, n); }
          // (wantt, wantz) = (F,F), (T,F), (T,T) and (F,T): Z accumulated while
          // only the active window of H is transformed.
          for (int mode = 0; mode < 4; ++mode) {
            const bool wantt = (mode == 1 || mode == 2), wantz = (mode >= 2);
            run_case(g, n, ilo, ihi, iloz, ihiz, wantt, wantz, h0, ldh, z0, ldz, s, sum);
          }
        }
      }
    }
  }
}

// Exact-equality family for the "<=" of dlahqr_start_test (dlahqr.f:458-460):
//   |H(M,M-1)|*(|V2|+|V3|) <= ULP*|V1|*(|H(M-1,M-1)|+|H(M,M)|+|H(M+1,M+1)|).
// A 4x4 block at rows o+1..o+4 (o = ilo-1) is built so that every quantity is
// an exact binary number: the trailing 2x2 [[0,1],[1,0]] gives the double
// shift (1,1) exactly; at M = 2 (relative to the block) with H(M,M) = 1,
// H(M+1,M) = 1, H(M,M+1) = f, H(M+1,M+1) = 0, H(M+2,M+1) = 1 the vector is
// V = (f, -1, 1)/(f+2) with f+2 a power of two, so with H(M-1,M-1) = c
//   lhs = g*2/(f+2),  rhs = ulp*(f/(f+2))*(c+1)   =>   equality at
//   g = ulp*f*(c+1)/2.
// g (f > 2) is above the split threshold ulp*(|c|+1), so the split test does not
// remove H(M,M-1) first and the sweep must start at M = 2: a "<" there starts
// it at M = 1 and changes H. g exactly, and one ulp above and below it, are run.
void test_start_boundary(Summary& sum) {
  const double ulp = lc::mach::prec;
  long exact = 0;
  for (int off : {0, 1, 2}) {            // ilo - 1: window position inside H
    for (int tail : {0, 1}) {            // n - ihi
      const int n = 4 + off + tail, ilo = 1 + off, ihi = ilo + 3;
      for (double f : {6.0, 14.0, 30.0, 62.0, -6.0, -30.0, -126.0}) {
        for (double c : {1.0, -1.0, 3.0, 0.5, -5.0}) {
          const double geq = ulp * std::fabs(f) * (std::fabs(c) + 1.0) / 2.0;
          for (int which = 0; which < 5; ++which) {
            double g = geq;
            if (which == 1) g = std::nextafter(geq, 1.0);
            if (which == 2) g = std::nextafter(geq, 0.0);
            if (which == 3) g = -geq;                       // sign of H(M,M-1) is irrelevant
            if (which == 4) g = -std::nextafter(geq, 1.0);
            Rng rng(31000 + off * 1000 + tail * 100 + which * 10 + static_cast<int>(std::fabs(f)));
            Vec h = tu::random_hessenberg(n, 777 + which + off, n);
            const int o = off;
            auto H = [&](int i, int j) -> double& { return h[ix(o + i, o + j, n)]; };
            H(1, 1) = c;     H(2, 2) = 1.0;   H(3, 3) = 0.0;  H(4, 4) = 0.0;
            H(3, 4) = 1.0;   H(4, 3) = 1.0;   H(3, 2) = 1.0;  H(2, 3) = f;
            H(2, 1) = g;     H(1, 2) = rng.uniform_int(0, 1) ? 1.0 : -0.75;
            H(1, 3) = rng.normal(); H(1, 4) = rng.normal(); H(2, 4) = rng.normal();
            // Self-check on the real code: the test passes at M = 2 only for
            // |g| <= geq, and the split test leaves the subdiagonal alone.
            {
              Vec hc = h;
              const lc::Mat hm{hc.data(), n};
              double v[3];
              const double smlnum = lc::mach::sfmin * (4.0 / ulp);
              const bool st = lc::dlahqr_start_test(hm, ilo + 1, ilo, 1.0, 0.0, 1.0, 0.0, ulp, v);
              const bool want = std::fabs(g) <= geq;
              CHECK(st == want, "boundary family: start test %d, expected %d (f=%g c=%g which=%d)",
                    (int)st, (int)want, f, c, which);
              CHECK(!lc::dlahqr_split_test(hm, ilo + 1, ilo, ihi, smlnum, ulp),
                    "boundary family: H(M,M-1) must not be split off");
              if (which == 0 || which == 3) ++exact;
            }
            const Vec z0 = tu::random_matrix(n, 4242 + which, n);
            for (int mode = 0; mode < 4; ++mode) {
              const bool wantt = (mode == 1 || mode == 2), wantz = (mode >= 2);
              run_case(Gen::Boundary, n, ilo, ihi, 1, n, wantt, wantz, h, n, z0, n,
                       9000 + which, sum);
            }
          }
        }
      }
    }
  }
  CHECK(exact > 100, "exact-equality start cases: %ld", exact);
}

// Window-edge guards of dlahqr_split_test (dlahqr.f:323-328): when both
// diagonal entries vanish TST borrows H(K-1,K-2) only if K-2 >= ILO and
// H(K+1,K) only if K+1 <= IHI, so the entries just outside the window
// (H(ILO,ILO-1), H(IHI+1,IHI)) must never be read. Hand-built Hessenberg
// matrices on subranges ilo > 1, ihi < n put a non-negligible entry right
// beyond (or exactly on) each edge, with H(K,K-1) = 1e-100 (above SMLNUM, far
// below ULP times that entry), H(K-1,K) = 0 and a zero diagonal at K-1, K:
//   A: nh = 2, K = IHI = ILO+1; H(ILO,ILO-1) != 0, H(IHI+1,IHI) = 0:
//      lower guard removed or loosened (K-2 >= 1) splits it, the Fortran does not.
//   C: nh = 2, K = IHI; H(ILO,ILO-1) = 0, H(IHI+1,IHI) != 0: upper guard
//      removed or loosened (K+1 <= IHI+1) splits it, the Fortran does not.
//   B: nh = 3, K = IHI = ILO+2, K-2 == ILO; H(ILO+1,ILO) != 0 must be added, so
//      the Fortran splits; K-2 > ILO would not.
//   D: nh = 3, K = ILO+1 = IHI-1, K+1 == IHI; H(IHI,IHI-1) != 0 must be added,
//      so the Fortran splits; K+1 < IHI would not.
void test_split_window_edges(Summary& sum) {
  const double tiny = 1e-100;
  long cases = 0;
  for (int scen = 0; scen < 4; ++scen) {
    const int nh = scen <= 1 ? 2 : 3;
    for (int ilo : {2, 3}) {
      for (int tail : {1, 2}) {            // n - ihi >= 1: H(ihi+1,ihi) exists
        for (int variant = 0; variant < 3; ++variant) {
          const int ihi = ilo + nh - 1, n = ihi + tail;
          Vec h = tu::random_hessenberg(n, 880 + scen * 50 + ilo * 7 + tail * 3 + variant, n);
          auto H = [&](int i, int j) -> double& { return h[ix(i, j, n)]; };
          const double big = (variant == 0 ? 0.7 : variant == 1 ? -1.0 : 1e5);
          int k = 0;                       // the K whose test the case is about
          bool expect = false;             // dlahqr_split_test(K) of the Fortran
          if (scen == 0) {
            k = ihi; H(ilo, ilo - 1) = big; H(ihi + 1, ihi) = 0.0; expect = false;
          } else if (scen == 1) {
            k = ihi; H(ilo, ilo - 1) = 0.0; H(ihi + 1, ihi) = big; expect = false;
          } else if (scen == 2) {
            k = ihi; H(ilo, ilo - 1) = 0.0; H(ihi + 1, ihi) = 0.0;
            H(ilo + 1, ilo) = big; expect = true;
          } else {
            k = ilo + 1; H(ilo, ilo - 1) = 0.0; H(ihi + 1, ihi) = 0.0;
            H(ihi, ihi - 1) = big; H(ihi, ihi) = 1.0; expect = true;
          }
          H(k - 1, k - 1) = 0.0; H(k, k) = 0.0; H(k - 1, k) = 0.0; H(k, k - 1) = tiny;
          {
            Vec hc = h;
            const lc::Mat hm{hc.data(), n};
            const double smlnum = lc::mach::sfmin * (static_cast<double>(nh) / lc::mach::prec);
            CHECK(lc::dlahqr_split_test(hm, k, ilo, ihi, smlnum, lc::mach::prec) == expect,
                  "split window-edge family: scen=%d ilo=%d ihi=%d k=%d expected %d", scen, ilo,
                  ihi, k, (int)expect);
          }
          const Vec z0 = tu::random_matrix(n, 5150 + scen, n);
          for (int mode = 0; mode < 4; ++mode) {
            const bool wantt = (mode == 1 || mode == 2), wantz = (mode >= 2);
            run_case(Gen::Splits, n, ilo, ihi, 1, n, wantt, wantz, h, n, z0, n, 9500 + scen, sum);
            ++cases;
          }
        }
      }
    }
  }
  CHECK(cases > 100, "split window-edge cases: %ld", cases);
}

// ITMAX = 30*MAX(10, NH) (dlahqr.f:293), pinned with slowly converging 4x4
// windows: two 2x2 blocks [[0,a],[-a,0]], [[0,b],[-b,0]] with equal (or
// 1+2^-40 apart) eigenvalue pairs +-i*a, +-i*b and a tiny coupling between
// them. The double shift is then (almost) an exact eigenvalue pair, and the
// coupling decays only slowly, so DLAHQR needs 245 (c245) or 168/174 (c168,
// c174, entries ~2^300) passes in one window, found by random search. With
// nh = 4 `30*nh` allows only 121 passes and fails (info > 0) where the real
// 30*max(10,nh) = 300 converges. Embedded as the leading block of a 7x7
// window (nh = 7), c245 also separates `30*nh` = 210 from 300 passes. All
// are compared with dlahqr_ bit for bit, including info and H at exit.
void test_itmax(Summary& sum) {
  struct Slow { const char* name; double v[16]; };   // 4x4, column-major
  static const Slow slow[] = {
      {"c245", {0x0p+0, -0x1p+0, 0x0p+0, 0x0p+0, 0x1p+0, 0x0p+0, -0x1p-40, 0x0p+0,
                0x0p+0, -0x1p-39, 0x0p+0, -0x1p+0, 0x0p+0, 0x0p+0, 0x1p+0, 0x0p+0}},
      {"c168", {0x0p+0, -0x1p+300, 0x0p+0, 0x0p+0, 0x1p+300, 0x0p+0, 0x1p+266, 0x0p+0,
                0x0p+0, 0x1p+266, 0x0p+0, -0x1p+300, -0x1p+264, 0x0p+0, 0x1p+300, 0x0p+0}},
      {"c174", {0x0p+0, -0x1p+300, 0x0p+0, 0x0p+0, 0x1p+300, 0x0p+0, 0x1p+254, 0x0p+0,
                0x0p+0, 0x0p+0, 0x0p+0, -0x1.0000000000008p+300, 0x0p+0, 0x0p+0,
                0x1.0000000000008p+300, 0x0p+0}},
  };
  long converged_late = 0;
  for (const Slow& sl : slow) {
    // (n, ilo, ihi, tail): the 4x4 block sits at rows ilo..ilo+3 of the window;
    // `tail` extra window rows below it are triangular (they split off at once).
    struct Pos { int n, ilo, ihi; };
    const std::vector<Pos> poses = {{4, 1, 4}, {6, 2, 5}, {7, 1, 7}, {9, 2, 8}};
    for (const Pos& ps : poses) {
      const int nh = ps.ihi - ps.ilo + 1;
      if (nh == 7 && sl.name[3] != '5') continue;   // 168/174 passes < 210: no use at nh = 7
      const int n = ps.n, o = ps.ilo - 1;
      Vec h = tu::random_hessenberg(n, 4711 + n, n);
      auto H = [&](int i, int j) -> double& { return h[ix(i, j, n)]; };
      for (int c = 1; c <= 4; ++c)
        for (int r = 1; r <= 4; ++r) H(o + r, o + c) = sl.v[(r - 1) + 4 * (c - 1)];
      for (int j = o + 4; j < ps.ihi; ++j) H(j + 1, j) = 0.0;     // block and tail decoupled
      const Vec z0 = tu::random_matrix(n, 3131 + n, n);
      {
        Vec hc = h, zc = z0, wr(n), wi(n);
        int info = -1;
        lc::dlahqr(true, true, n, ps.ilo, ps.ihi, hc.data(), n, wr.data(), wi.data(), 1, n,
                   zc.data(), n, info);
        CHECK(info == 0, "itmax family %s n=%d: must converge within 30*max(10,nh), info=%d",
              sl.name, n, info);
        if (info == 0) ++converged_late;
      }
      for (int mode = 0; mode < 4; ++mode) {
        const bool wantt = (mode == 1 || mode == 2), wantz = (mode >= 2);
        run_case(Gen::Boundary, n, ps.ilo, ps.ihi, 1, n, wantt, wantz, h, n, z0, n, 8000 + n, sum);
      }
    }
  }
  CHECK(converged_late >= 8, "itmax family cases: %ld", converged_late);
}

// Non-convergence: a NaN anywhere in the active window means no test can pass
// (every comparison with NaN is false), so the iteration spends its whole
// budget and returns info = I > 0. That exercises the failure exit (dlahqr.f:
// 563-568) and the partial results: with the matrix split first, the
// eigenvalues below the NaN block must still converge and be identical.
void test_nonconvergence(Summary& sum) {
  const double nan = std::nan("");
  long failed = 0, partial = 0;
  for (int n : {3, 4, 5, 8, 10, 16, 24}) {
    for (int variant = 0; variant < 4; ++variant) {
      Vec h0 = tu::random_hessenberg(n, 5150 + n * 10 + variant, n);
      int ilo = 1, ihi = n;
      switch (variant) {
        case 0: h0[ix(n, n, n)] = nan; break;                   // bottom corner: shifts are NaN
        case 1: h0[ix(n, n - 1, n)] = nan; break;               // the last subdiagonal
        case 2: h0[ix(1, 1, n)] = nan;                          // NaN block on top, split below it
                if (n >= 4) h0[ix(n / 2 + 1, n / 2, n)] = 0.0;
                break;
        case 3: h0[ix(2, 1, n)] = nan; ilo = 1; ihi = n; break; // a NaN subdiagonal at the top
      }
      const Vec z0 = tu::random_matrix(n, 99 + n, n);
      for (int mode = 0; mode < 3; ++mode) {
        const bool wantt = (mode >= 1), wantz = (mode == 2);
        Vec hr = h0, zr = z0;
        Vec wr(n, 0.0), wi(n, 0.0);
        int info = 0;
        fref::dlahqr(wantt, wantz, n, ilo, ihi, hr.data(), n, wr.data(), wi.data(), 1, n,
                     zr.data(), n, info);
        if (info > 0) ++failed;
        if (info > 0 && info < ihi) ++partial;
        run_case(Gen::NanHess, n, ilo, ihi, 1, n, wantt, wantz, h0, n, z0, n,
                 7000 + variant, sum, /*nan_ok=*/true);
      }
    }
  }
  std::printf("non-convergence: %ld of the NaN cases returned info > 0 in the reference "
              "(%ld of them with eigenvalues below the failure already converged)\n",
              failed, partial);
  CHECK(failed > 20, "NaN matrices must exercise the failure exit: %ld", failed);
  CHECK(partial > 3, "partial convergence before the failure: %ld", partial);
}

}  // namespace

int main() {
  test_dlanv2();

  Summary sum;
  test_dlahqr(sum);
  test_nonconvergence(sum);
  test_start_boundary(sum);
  test_split_window_edges(sum);
  test_itmax(sum);

  const DriverStats& s = sum.stats;
  std::printf("dlahqr: %ld cases (each: reference vs dlahqr vs split driver); %ld reference "
              "runs failed to converge (info>0)\n", sum.cases, sum.infos_nonzero);
  std::printf("split driver totals: %ld sweeps, %ld 1x1 + %ld 2x2 deflations, exceptional "
              "shifts %ld (kdefl%%10) + %ld (kdefl%%20), %ld failures\n",
              s.sweeps, s.defl1, s.defl2, s.exsh10, s.exsh20, s.failures);
  CHECK(s.exsh10 > 0 && s.exsh20 > 0, "both exceptional-shift variants must be exercised: %ld %ld",
        s.exsh10, s.exsh20);
  CHECK(s.defl1 > 0 && s.defl2 > 0, "deflations");
  CHECK(s.failures > 0 && sum.infos_nonzero > 0, "the info > 0 path must be exercised");

  std::printf("average QR sweeps per matrix, full range, eigenvalues only:\n");
  std::printf("  %-14s", "generator");
  const int shown[] = {10, 32, 80, 128, 200};
  for (int n : shown) std::printf(" n=%-6d", n);
  std::printf("\n");
  for (Gen g : {Gen::RandomDgehd2, Gen::Dpr1Dgehd2, Gen::Cyclic}) {
    std::printf("  %-14s", gen_name(g));
    for (int n : shown) {
      auto it = sum.sweeps.find({static_cast<int>(g), n});
      if (it == sum.sweeps.end() || it->second.second == 0) std::printf(" %-8s", "-");
      else std::printf(" %-8.1f", static_cast<double>(it->second.first) / it->second.second);
    }
    std::printf("\n");
  }
  return tu::finish("test_dlahqr");
}
