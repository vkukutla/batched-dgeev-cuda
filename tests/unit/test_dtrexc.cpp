// Unit test: lapack_cpp::dlaexc and lapack_cpp::dtrexc vs the reference DLAEXC
// and DTREXC, bit for bit. T and Q (whole arrays, with leading-dimension
// padding and an extra column), work, ifst, ilst and info are compared.
//
// Inputs are upper quasi-triangular matrices in standard Schur form (2x2 blocks
// [a b; c a] with b*c < 0) with every mix of block sizes up to order 6 and
// random mixes up to order 14, drawn from several eigenvalue families:
// separated, clustered / equal (rejected swaps, info = 1), nearly real complex
// pairs (a 2x2 block splitting into two 1x1 blocks), strongly non-normal, and
// extreme scales. dtrexc is run for every (ifst, ilst) pair, including rows in
// the middle of a 2x2 block, with compq 'V' and 'N'. A last family feeds Inf
// and NaN entries.
//
// The NaN exception. Every result in which the reference's T and Q hold no NaN
// must match bit for bit (info, ifst, ilst and all arrays); this includes the
// near-overflow inputs on which a rejection depends on how MAX treats a NaN.
// When the reference's T or Q does contain a NaN, a mismatch is counted and
// printed but is not a failure. DLANV2 branches on the SIGN bit of a NaN
// (SIGN(ONE, NaN)), and that bit depends on the operand order each compiler
// picks in the arithmetic that produced the NaN; the existing DLANV2 port also
// takes MAX in another order than gfortran when an operand is NaN. Checked once
// by calling the Fortran DLANV2, DROT and DLARFX from dlaexc instead of the
// ports: no result differed then. NaN input is outside the library's contract
// (porting note 17, deviation 4).
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "fortran_ref.hpp"
#include "lapack_cpp/dlaexc.hpp"
#include "test_util.hpp"

namespace lc = lapack_cpp;
using tu::Rng;

extern "C" {
void dlaexc_(const int* wantq, const int* n, double* t, const int* ldt, double* q,
             const int* ldq, const int* j1, const int* n1, const int* n2, double* work,
             int* info);
void dtrexc_(const char* compq, const int* n, double* t, const int* ldt, double* q,
             const int* ldq, int* ifst, int* ilst, double* work, int* info, size_t compq_len);
}

namespace {

constexpr int kFamilies = 12;

struct Tally {
  long exc_calls[3][3] = {}, exc_reject[3][3] = {};
  long exc_quick = 0;
  long strict = 0, nan_results = 0, nan_mismatch = 0, nan_mismatch_finite_input = 0;
  long trexc_calls = 0, trexc_down = 0, trexc_up = 0, trexc_reject_down = 0,
       trexc_reject_up = 0, mid_ifst = 0, mid_ilst = 0, split_after = 0;
} g;

double sign_(Rng& rng) { return rng.uniform_int(0, 1) ? 1.0 : -1.0; }

struct Schur {
  int n = 0, ldt = 1, ldq = 1;
  std::vector<double> t, q, work;
};

// Fill block (k, size s) diagonal entries according to the family.
Schur make(const std::vector<int>& blocks, int family, Rng& rng) {
  Schur m;
  for (int s : blocks) m.n += s;
  const int n = m.n;
  m.ldt = (n > 0 ? n : 1) + rng.uniform_int(0, 2);
  m.ldq = (n > 0 ? n : 1) + rng.uniform_int(0, 2);
  m.t.assign(static_cast<size_t>(m.ldt) * (n + 1), 0.0);
  m.q.assign(static_cast<size_t>(m.ldq) * (n + 1), 0.0);
  m.work.assign(n + 2, 0.0);
  for (double& v : m.t) v = rng.normal();  // padding stays random
  for (double& v : m.q) v = rng.normal();
  for (double& v : m.work) v = rng.normal();
  auto T = [&](int i, int j) -> double& { return m.t[i + static_cast<size_t>(j) * m.ldt]; };
  for (int j = 0; j < n; ++j)
    for (int i = j + 1; i < n; ++i) T(i, j) = (family == 7 && rng.uniform_int(0, 1)) ? -0.0 : 0.0;

  double scale = 1.0;
  if (family == 8) scale = 1e300;
  if (family == 9) scale = 1e-300;
  if (family == 10) scale = std::ldexp(1.0, rng.uniform_int(-1060, -960));
  const double common = rng.normal();
  const double common_im = std::fabs(rng.normal()) + 0.1;

  // Upper part.
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < j; ++i) {
      double v = rng.normal();
      switch (family) {
        case 1: v *= rng.uniform_int(0, 1) ? 1.0 : 1e-8; break;
        case 2: v *= std::ldexp(1.0, rng.uniform_int(-4, 40)); break;  // non-normal
        case 3: v *= std::ldexp(1.0, rng.uniform_int(-40, 4)); break;
        case 7: v = rng.uniform_int(0, 2) ? (rng.uniform_int(0, 1) ? 0.0 : -0.0) : sign_(rng); break;
        case 11: v *= std::ldexp(1.0, rng.uniform_int(-500, 500)); break;
        default: break;
      }
      T(i, j) = v * scale;
    }

  // Diagonal blocks.
  int k = 0;
  for (int s : blocks) {
    double a = rng.normal(), im = std::fabs(rng.normal()) + 0.05;
    double b = sign_(rng) * im * std::ldexp(1.0, rng.uniform_int(-2, 2));
    double c = -(im * im) / b;
    switch (family) {
      case 1:  // clustered: equal or a few ulps apart
        a = common * (1.0 + rng.uniform_int(-4, 4) * DBL_EPSILON);
        b = sign_(rng) * common_im;
        c = -b * (1.0 + rng.uniform_int(-4, 4) * DBL_EPSILON);
        break;
      case 3:  // nearly real pairs close to each other: splits and rejections
      case 4: {
        a = common + rng.uniform_int(-2, 2) * std::ldexp(1.0, rng.uniform_int(-52, -20));
        b = sign_(rng) * std::ldexp(1.0, rng.uniform_int(-3, 20));
        c = -std::ldexp(1.0, rng.uniform_int(-110, -30)) * (b > 0 ? 1.0 : -1.0);
        break;
      }
      case 5:  // tiny imaginary part, separated real parts, large coupling
        a = rng.uniform_int(-3, 3);
        b = sign_(rng) * std::ldexp(1.0, rng.uniform_int(-10, 30));
        c = -std::ldexp(1.0, rng.uniform_int(-1074, -40)) * (b > 0 ? 1.0 : -1.0);
        break;
      case 6:  // moderately close
        a = common + rng.normal() * std::ldexp(1.0, rng.uniform_int(-30, -8));
        b = sign_(rng) * common_im;
        c = -(common_im * common_im) / b;
        break;
      case 7:  // small integers, zeros of both signs
        a = rng.uniform_int(-1, 1) * (rng.uniform_int(0, 1) ? 1.0 : -1.0);
        b = sign_(rng) * rng.uniform_int(1, 2);
        c = b > 0 ? -1.0 : 1.0;
        break;
      case 11:
        a = rng.normal() * std::ldexp(1.0, rng.uniform_int(-500, 500));
        break;
      default: break;
    }
    if (s == 1) {
      T(k, k) = a * scale;
    } else {
      double bb = b * scale, cc = c * scale;
      if (bb == 0.0) bb = sign_(rng) * 0x1p-1074;
      if (cc == 0.0 || std::signbit(cc) == std::signbit(bb)) cc = bb > 0 ? -0x1p-1074 : 0x1p-1074;
      T(k, k) = a * scale;
      T(k + 1, k + 1) = a * scale;
      T(k, k + 1) = bb;
      T(k + 1, k) = cc;
    }
    k += s;
  }
  // Huge entries near overflow, where the swap itself overflows.
  if (family == 8 && rng.uniform_int(0, 3) == 0)
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        if (std::fabs(T(i, j)) > 1.0) T(i, j) = std::copysign(DBL_MAX * rng.uniform(0.3, 1.0), T(i, j));

  // Q: identity or random (the routines only rotate it).
  if (rng.uniform_int(0, 1)) {
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) m.q[i + static_cast<size_t>(j) * m.ldq] = i == j ? 1.0 : 0.0;
  }
  return m;
}

bool same(const std::vector<double>& a, const std::vector<double>& b) {
  return tu::first_diff(a.data(), b.data(), a.size()) < 0;
}

bool has_nan(const std::vector<double>& a) {
  for (double v : a)
    if (std::isnan(v)) return true;
  return false;
}

// Decides how a case is judged (the NaN exception in the header comment).
// Returns true if the caller must CHECK it. `m` is the input, `b` the
// reference result, `equal` whether the two results agree.
bool judge(const Schur& m, const Schur& b, bool equal) {
  if (!has_nan(b.t) && !has_nan(b.q)) {
    ++g.strict;
    return true;
  }
  ++g.nan_results;
  if (!equal) {
    ++g.nan_mismatch;
    bool finite = true;
    for (double v : m.t) finite = finite && std::isfinite(v);
    if (finite) ++g.nan_mismatch_finite_input;
  }
  return false;
}

void compare_dlaexc(const Schur& m, bool wantq, int n, int j1, int n1, int n2,
                    bool expect_tally = true) {
  Schur a = m, b = m;
  int info1 = 33, info2 = 33;
  lc::dlaexc(wantq, n, a.t.data(), a.ldt, a.q.data(), a.ldq, j1, n1, n2, a.work.data(), info1);
  const int wq = wantq ? 1 : 0;
  dlaexc_(&wq, &n, b.t.data(), &b.ldt, b.q.data(), &b.ldq, &j1, &n1, &n2, b.work.data(), &info2);
  const bool equal =
      same(a.t, b.t) && same(a.q, b.q) && same(a.work, b.work) && info1 == info2;
  if (judge(m, b, equal))
    CHECK(equal, "dlaexc n=%d j1=%d n1=%d n2=%d wantq=%d: T diff %ld Q diff %ld info %d/%d", n, j1, n1, n2,
        wq, tu::first_diff(a.t.data(), b.t.data(), a.t.size()),
        tu::first_diff(a.q.data(), b.q.data(), a.q.size()), info1, info2);
  if (!expect_tally) return;
  if (n == 0 || n1 == 0 || n2 == 0 || j1 + n1 > n) {
    ++g.exc_quick;
  } else {
    ++g.exc_calls[n1][n2];
    if (info2 == 1) ++g.exc_reject[n1][n2];
  }
}

void compare_dtrexc(const Schur& m, char compq, int ifst, int ilst) {
  Schur a = m, b = m;
  const int n = m.n;
  int if1 = ifst, il1 = ilst, if2 = ifst, il2 = ilst, info1 = 33, info2 = 33;
  fref::reset_xerbla();
  lc::dtrexc(compq, n, a.t.data(), a.ldt, a.q.data(), a.ldq, if1, il1, a.work.data(), info1);
  const int ours_xerbla = fref::g_xerbla.count;
  dtrexc_(&compq, &n, b.t.data(), &b.ldt, b.q.data(), &b.ldq, &if2, &il2, b.work.data(), &info2, 1);
  CHECK(ours_xerbla == 0, "xerbla called by the port");
  const bool equal = same(a.t, b.t) && same(a.q, b.q) && same(a.work, b.work) && info1 == info2 &&
                     if1 == if2 && il1 == il2;
  if (judge(m, b, equal))
    CHECK(equal, "dtrexc compq=%c n=%d ifst=%d ilst=%d: T diff %ld Q diff %ld ifst %d/%d ilst %d/%d info "
        "%d/%d",
        compq, n, ifst, ilst, tu::first_diff(a.t.data(), b.t.data(), a.t.size()),
        tu::first_diff(a.q.data(), b.q.data(), a.q.size()), if1, if2, il1, il2, info1, info2);

  if (n <= 1 || info2 < 0) return;
  ++g.trexc_calls;
  auto sub = [&](int i) { return m.t[(i - 1) + static_cast<size_t>(i - 2) * m.ldt] != 0.0; };
  const bool mf = ifst > 1 && sub(ifst), ml = ilst > 1 && sub(ilst);
  if (mf) ++g.mid_ifst;
  if (ml) ++g.mid_ilst;
  const int f = ifst - (mf ? 1 : 0), l = ilst - (ml ? 1 : 0);
  if (f < l) ++g.trexc_down;
  if (f > l) ++g.trexc_up;
  if (info2 == 1) {
    if (f < l) ++g.trexc_reject_down;
    else ++g.trexc_reject_up;
  }
  int before = 0, after = 0;
  for (int i = 1; i < n; ++i) {
    if (m.t[i + static_cast<size_t>(i - 1) * m.ldt] != 0.0) ++before;
    if (b.t[i + static_cast<size_t>(i - 1) * b.ldt] != 0.0) ++after;
  }
  if (after < before) ++g.split_after;
}

// Every (ifst, ilst), both compq, plus dlaexc at every block boundary.
void exercise(const std::vector<int>& blocks, int family, Rng& rng) {
  const Schur m = make(blocks, family, rng);
  const int n = m.n;
  for (int ifst = 1; ifst <= n; ++ifst)
    for (int ilst = 1; ilst <= n; ++ilst) {
      const char* v = rng.uniform_int(0, 7) ? "VN" : "vn";
      compare_dtrexc(m, v[0], ifst, ilst);
      compare_dtrexc(m, v[1], ifst, ilst);
    }
  int j1 = 1;
  for (size_t i = 0; i + 1 < blocks.size(); ++i) {
    compare_dlaexc(m, true, n, j1, blocks[i], blocks[i + 1]);
    compare_dlaexc(m, false, n, j1, blocks[i], blocks[i + 1]);
    j1 += blocks[i];
  }
}

std::vector<int> random_blocks(Rng& rng, int target) {
  std::vector<int> b;
  int n = 0;
  while (n < target) {
    const int s = (n + 2 <= target && rng.uniform_int(0, 1)) ? 2 : 1;
    b.push_back(s);
    n += s;
  }
  return b;
}

void all_block_mixes(std::vector<int>& cur, int n, int maxn, std::vector<std::vector<int>>& out) {
  if (n > 0) out.push_back(cur);
  for (int s = 1; s <= 2; ++s)
    if (n + s <= maxn) {
      cur.push_back(s);
      all_block_mixes(cur, n + s, maxn, out);
      cur.pop_back();
    }
}

void test_arguments() {
  Rng rng(5);
  const Schur m = make({2, 1, 2}, 0, rng);
  auto run = [&](char compq, int n, int ldt, int ldq, int ifst, int ilst, int expect) {
    Schur a = m, b = m;
    int if1 = ifst, il1 = ilst, if2 = ifst, il2 = ilst, info1 = 33, info2 = 33;
    fref::reset_xerbla();
    lc::dtrexc(compq, n, a.t.data(), ldt, a.q.data(), ldq, if1, il1, a.work.data(), info1);
    CHECK(fref::g_xerbla.count == 0, "xerbla called by the port");
    dtrexc_(&compq, &n, b.t.data(), &ldt, b.q.data(), &ldq, &if2, &il2, b.work.data(), &info2, 1);
    CHECK(info2 == expect, "reference info %d, expected %d", info2, expect);
    CHECK((fref::g_xerbla.count == 1) == (expect < 0), "reference xerbla count");
    CHECK(info1 == info2 && if1 == if2 && il1 == il2 && same(a.t, b.t) && same(a.q, b.q) &&
              same(a.work, b.work),
          "args compq=%c n=%d ldt=%d ldq=%d ifst=%d ilst=%d: info %d/%d", compq, n, ldt, ldq,
          ifst, ilst, info1, info2);
  };
  const int n = m.n, lt = m.ldt, lq = m.ldq;
  run('X', n, lt, lq, 1, 2, -1);
  run('V', -1, lt, lq, 1, 2, -2);
  run('V', n, n - 1, lq, 1, 2, -4);
  run('N', 0, 0, 1, 1, 1, -4);
  run('N', n, lt, 0, 1, 2, -6);
  run('V', n, lt, n - 1, 1, 2, -6);
  run('N', n, lt, 1, 1, 4, 0);  // compq = 'N': ldq = 1 is legal, Q untouched
  run('V', n, lt, lq, 0, 2, -7);
  run('V', n, lt, lq, n + 1, 2, -7);
  run('V', n, lt, lq, 1, 0, -8);
  run('V', n, lt, lq, 1, n + 1, -8);
  run('V', 0, 1, 1, 7, -3, 0);  // n = 0: ifst and ilst are not checked
  run('V', 1, 1, 1, 1, 1, 0);
  run('N', 1, 1, 1, 1, 1, 0);

  // dlaexc quick returns.
  for (int n1 = 0; n1 <= 2; ++n1)
    for (int n2 = 0; n2 <= 2; ++n2) {
      compare_dlaexc(m, true, 0, 1, n1, n2);
      if (n1 == 0 || n2 == 0) compare_dlaexc(m, true, n, 1, n1, n2);
      if (n1 > 0) compare_dlaexc(m, true, n, n - n1 + 1, n1, n2);  // j1 + n1 > n
      compare_dlaexc(m, true, 1, 1, n1, n2);
    }
}

// dlaexc on matrices whose blocks sit at every position, all n1/n2.
void test_dlaexc_direct() {
  Rng rng(71);
  for (int family = 0; family < kFamilies; ++family)
    for (int rep = 0; rep < 2500; ++rep) {
      const int n1 = rng.uniform_int(1, 2), n2 = rng.uniform_int(1, 2);
      std::vector<int> pre = random_blocks(rng, rng.uniform_int(0, 3));
      std::vector<int> post = random_blocks(rng, rng.uniform_int(0, 3));
      std::vector<int> blocks = pre;
      blocks.push_back(n1);
      blocks.push_back(n2);
      blocks.insert(blocks.end(), post.begin(), post.end());
      int j1 = 1;
      for (int s : pre) j1 += s;
      const Schur m = make(blocks, family, rng);
      compare_dlaexc(m, rng.uniform_int(0, 3) != 0, m.n, j1, n1, n2);
    }
}

// Matrices scaled towards underflow, where the threshold is SMLNUM and 1x2 and
// 2x1 swaps get rejected (at ordinary scales they practically never are).
void test_near_underflow() {
  Rng rng(12);
  const int fams[] = {0, 1, 2, 3, 4, 5, 6, 7};
  for (int rep = 0; rep < 3000; ++rep) {
    Schur m = make(random_blocks(rng, rng.uniform_int(3, 6)), fams[rng.uniform_int(0, 7)], rng);
    const int shift = rng.uniform_int(-1040, -940);
    for (int j = 0; j < m.n; ++j)
      for (int i = 0; i < m.n; ++i) {
        double& v = m.t[i + static_cast<size_t>(j) * m.ldt];
        const double was = v;
        v = std::ldexp(v, shift);
        // Keep 2x2 blocks as 2x2 blocks when an entry underflows to zero.
        if (i == j + 1 && was != 0.0 && v == 0.0) v = std::copysign(0x1p-1074, was);
      }
    for (int ifst = 1; ifst <= m.n; ++ifst)
      for (int ilst = 1; ilst <= m.n; ++ilst) compare_dtrexc(m, 'V', ifst, ilst);
  }
}

// Three pinned 6x6 inputs (column-major), found by searching, for the DTREXC
// exits random inputs do not reach: a 2x2 block has split into two 1x1 blocks
// and a later swap of one of them is rejected. (a) moving down, the first swap
// of the pair (dtrexc.f:290-292); (b) moving up, the same (dtrexc.f:380-382);
// (c) moving up, the second swap with a 2x2 block that did not split
// (dtrexc.f:405-407).
void test_pinned() {
  struct Case {
    int ifst, ilst;
    double t[36];
  };
  static const Case cases[3] = {
      {1, 5,
       {0x1.cb96cb38c2004p-998, 0x1.020d2f590ab95p-999, 0x0p+0, 0x0p+0, 0x0p+0, 0x0p+0,
        -0x1.020d2f590ab95p-997, 0x1.cb96cb38c2004p-998, 0x0p+0, 0x0p+0, 0x0p+0, 0x0p+0,
        0x1.636e4701eea94p-1000, -0x1.220b2e712eebbp-967, 0x1.a81e3f30945bfp-999,
        0x1.dcc7177ddfaddp-1002, 0x0p+0, 0x0p+0, -0x1.0ef095fe9d1c6p-969,
        0x1.056421d2cf66bp-995, -0x1.dcc7177ddfaddp-998, 0x1.a81e3f30945bfp-999, 0x0p+0,
        0x0p+0, 0x1.b2522228e86fap-965, -0x1.11d597aef0368p-1004, -0x1.d439b673868dap-969,
        0x1.36eda638b0884p-968, -0x1.7bd45ea915733p-999, -0x1.1a059ca9bdefdp-998,
        -0x1.9d263ec8e149ap-986, -0x1.cff0ba48de6a6p-976, -0x1.b692feb7f9e92p-986,
        -0x1.226702ce1aeecp-982, 0x1.1a059ca9bdefdp-998, -0x1.7bd45ea915733p-999}},
      {5, 1,
       {0x1.c4b4b2bb55ccdp-940, -0x1p-1007, 0x0p+0, 0x0p+0, 0x0p+0, 0x0p+0, 0x1p-939,
        0x1.c4b4b2bb55ccdp-940, 0x0p+0, 0x0p+0, 0x0p+0, 0x0p+0, -0x1.e8000a459c215p-941,
        0x1.fa6ab29889af8p-940, 0x1.c4b4b3bb55cd5p-940, -0x1p-1003, 0x0p+0, 0x0p+0,
        0x1.f6a5dc985a01ep-941, 0x1.ddc19219d03bfp-945, 0x1p-938, 0x1.c4b4b3bb55cd5p-940,
        0x0p+0, 0x0p+0, -0x1.be6f9b5861ac9p-943, -0x1.6ebbcdecc62ebp-941,
        -0x1.f7f7e575b22ecp-940, 0x1.a243296ad9c3ep-943, 0x1.c4b4b3bc55ccdp-940, 0x1p-1022,
        -0x1.9a4c70a34587ap-940, -0x1.40c9e68b0ba1ap-940, -0x1.8adba8b53c6e4p-940,
        -0x1.1691965181a3fp-940, -0x1p-941, 0x1.c4b4b3bc55ccdp-940}},
      {4, 1,
       {0x1.33ddbc10aba23p-968, 0x1p-1016, 0x0p+0, 0x0p+0, 0x0p+0, 0x0p+0, -0x1p-953,
        0x1.33ddbc10aba23p-968, 0x0p+0, 0x0p+0, 0x0p+0, 0x0p+0, 0x1.179bea6d33ff2p-968,
        -0x1.2fe6a653c783p-968, 0x1.33ddbc10aba23p-968, 0x0p+0, 0x0p+0, 0x0p+0,
        -0x1.86f32d569ef5ep-970, -0x1.100790a55b5fep-970, 0x1.61a90bf2750afp-971,
        0x1.33ddbc10aba23p-968, 0x0.000000000004p-1022, 0x0p+0, 0x1.897d48b357ee5p-969,
        0x1.8461d1d450725p-968, 0x1.8d6dc39e83b17p-969, -0x1p-961, 0x1.33ddbc10aba23p-968,
        0x0p+0, -0x1.0c8e33b646bbbp-971, 0x1.61f801dc599e2p-969, 0x1.164dab60f9079p-968,
        0x1.8d90a4a2b7481p-972, -0x1.09e8bc7f70966p-968, 0x1.33ddbc10aba23p-968}}};
  for (const Case& c : cases) {
    Schur m;
    m.n = m.ldt = m.ldq = 6;
    m.t.assign(c.t, c.t + 36);
    m.q.assign(36, 0.0);
    for (int i = 0; i < 6; ++i) m.q[i + 6 * i] = 1.0;
    m.work.assign(6, 0.0);
    for (int ifst = 1; ifst <= 6; ++ifst)
      for (int ilst = 1; ilst <= 6; ++ilst) compare_dtrexc(m, 'V', ifst, ilst);
    // The pinned move is rejected by the reference, with a NaN-free result.
    Schur b = m;
    int ifst = c.ifst, ilst = c.ilst, info = 0, n = 6;
    dtrexc_("V", &n, b.t.data(), &n, b.q.data(), &n, &ifst, &ilst, b.work.data(), &info, 1);
    CHECK(info == 1 && !has_nan(b.t) && !has_nan(b.q), "pinned case info %d", info);
  }
}

// Inf and NaN entries sprinkled into the upper Hessenberg profile.
void test_nonfinite() {
  Rng rng(4711);
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (int rep = 0; rep < 3000; ++rep) {
    Schur m = make(random_blocks(rng, rng.uniform_int(2, 6)), rep % kFamilies, rng);
    const int hits = rng.uniform_int(1, 3);
    for (int h = 0; h < hits; ++h) {
      const int j = rng.uniform_int(0, m.n - 1);
      const int i = rng.uniform_int(0, j);
      const double s[] = {inf, -inf, nan, DBL_MAX, -DBL_MAX};
      m.t[i + static_cast<size_t>(j) * m.ldt] = s[rng.uniform_int(0, 4)];
    }
    const int ifst = rng.uniform_int(1, m.n), ilst = rng.uniform_int(1, m.n);
    compare_dtrexc(m, 'V', ifst, ilst);
  }
}

}  // namespace

int main() {
  test_arguments();

  Rng rng(31337);
  // n = 0 and 1.
  for (int family = 0; family < kFamilies; ++family) {
    exercise({}, family, rng);
    exercise({1}, family, rng);
  }
  // Every block mix up to order 6.
  std::vector<std::vector<int>> mixes;
  std::vector<int> cur;
  all_block_mixes(cur, 0, 6, mixes);
  for (const auto& blocks : mixes)
    for (int family = 0; family < kFamilies; ++family)
      for (int rep = 0; rep < 40; ++rep) exercise(blocks, family, rng);
  // Random larger orders.
  for (int family = 0; family < kFamilies; ++family)
    for (int rep = 0; rep < 150; ++rep)
      exercise(random_blocks(rng, rng.uniform_int(7, 14)), family, rng);

  test_dlaexc_direct();
  test_pinned();
  test_near_underflow();

  std::printf("dlaexc: quick returns %ld\n", g.exc_quick);
  for (int n1 = 1; n1 <= 2; ++n1)
    for (int n2 = 1; n2 <= 2; ++n2) {
      std::printf("dlaexc n1=%d n2=%d: %ld calls, %ld rejected\n", n1, n2, g.exc_calls[n1][n2],
                  g.exc_reject[n1][n2]);
      CHECK(g.exc_calls[n1][n2] > 1000, "dlaexc coverage");
      if (n1 + n2 > 2) CHECK(g.exc_reject[n1][n2] > 20, "rejection coverage %d %d", n1, n2);
    }
  std::printf("dtrexc: %ld calls; down %ld, up %ld, info=1 down %ld, up %ld; ifst mid-block %ld, "
              "ilst mid-block %ld; calls that split a 2x2 block %ld\n",
              g.trexc_calls, g.trexc_down, g.trexc_up, g.trexc_reject_down, g.trexc_reject_up,
              g.mid_ifst, g.mid_ilst, g.split_after);
  CHECK(g.trexc_reject_down > 100 && g.trexc_reject_up > 100, "rejection coverage");
  CHECK(g.mid_ifst > 1000 && g.mid_ilst > 1000, "mid-block coverage");
  CHECK(g.split_after > 100, "split coverage");

  const long before = g.nan_mismatch;
  test_nonfinite();
  std::printf("results compared bit for bit: %ld; results with a NaN in the reference T or Q: %ld, "
              "of which %ld differ (%ld before the Inf/NaN family; %ld with all-finite input)\n",
              g.strict, g.nan_results, g.nan_mismatch, before, g.nan_mismatch_finite_input);
  return tu::finish("test_dtrexc");
}
