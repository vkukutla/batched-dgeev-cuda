#pragma once
// DLARFT: the triangular factor T of a block reflector H = I - V*T*V**T, ported
// from SRC/dlarft.f (LAPACK 3.12.1) for DIRECT = 'F', STOREV = 'C' (QR storage,
// the case DORMQR uses). The results are bit for bit those of the Fortran.
//
// The 3.12.1 Fortran is RECURSIVE; device code may not recurse. The loop below
// walks the same recursion tree with an explicit stack, so the same leaves are
// set and the same DTRMM/DGEMM updates run on the same blocks in the same order
// (left child, right child, then the parent's T12).
//
// Stack depth: a node with k reflectors has children with k/2 and k - k/2, so
// the path from the root to a leaf holds at most 1 + ceil(log2(k)) nodes. For
// every positive int k that is at most 32 = detail::kDlarftMaxDepth: the stack
// cannot overflow, and no input lies beyond the bound.
//
// Only direct = 'F' with storev = 'C' (either case) is ported. For any other
// combination the call does NOTHING: t is left as it was, also in the cases
// n = 1 or k = 1 where the Fortran would set t(1,1) = tau(1).
//
// v is ldv x k; only the entries below its diagonal are read (the unit diagonal
// is implicit). t is ldt x k; only its diagonal and upper triangle are written,
// and nothing below the diagonal is read or written. As in the Fortran no
// argument is checked: ldv >= max(1,n), ldt >= k and, when n > 1 and k > 1,
// k <= n are required. (k > n there, or k < 0, makes the Fortran read outside v
// or recurse without end; here such a call returns without touching t.)
//
// Device rules (docs/porting-notes.md): no std::, no allocation, no recursion.
// Compile with -ffp-contract=off (porting note 1).
//
// Refs:    [LAP12]; Elmroth and Gustavson, IBM J. Res. Develop. 44(4), 2000
#include <cstddef>

#include "blas3.hpp"
#include "config.hpp"

namespace lapack_cpp {

namespace detail {

constexpr int kDlarftMaxDepth = 32;

// One call of the recursion. The node covers reflectors i0+1 .. i0+k of the
// root call: its v, tau and t start at v(i0+1,i0+1), tau(i0+1), t(i0+1,i0+1),
// and its order is n - i0. state counts the children already started.
struct DlarftFrame {
  int i0;
  int k;
  int state;
};

// T12 of one node from T11 and T22. dlarft.f:310-341. v, t point at the node's
// (1,1); l = k/2; 1 <= l < k <= n.
LAPACK_CPP_FN void dlarft_fc_join(int n, int k, int l, const double* v, int ldv, double* t,
                                  int ldt) {
  constexpr double one = 1.0, neg_one = -1.0;            // dlarft.f:182
  const std::ptrdiff_t ld_v = ldv, ld_t = ldt;
  double* const t12 = t + l * ld_t;                      // T(1,L+1)
  double* const t22 = t + l + l * ld_t;                  // T(L+1,L+1)
  const double* const v22 = v + l + l * ld_v;            // V(L+1,L+1)

  for (int j = 1; j <= l; ++j) {                         // dlarft.f:310-314  T12 = V21**T
    for (int i = 1; i <= k - l; ++i) {
      t[(j - 1) + (l + i - 1) * ld_t] = v[(l + i - 1) + (j - 1) * ld_v];
    }
  }
  dtrmm('R', 'L', 'N', 'U', l, k - l, one, v22, ldv, t12, ldt);      // dlarft.f:318-319
  dgemm('T', 'N', l, k - l, n - k, one, v + k, ldv, v + k + l * ld_v, ldv, one, t12,
        ldt);                                                        // dlarft.f:325-327
  dtrmm('L', 'U', 'N', 'N', l, k - l, neg_one, t, ldt, t12, ldt);    // dlarft.f:335-336
  dtrmm('R', 'U', 'N', 'N', l, k - l, one, t22, ldt, t12, ldt);      // dlarft.f:340-341
}

}  // namespace detail

// ---------------------------------------------------------------------------
// dlarft: T of H = H(1) H(2) ... H(k), H(i) = I - tau(i) v_i v_i**T
//
// Fortran: SRC/dlarft.f:207-341
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dlarft(char direct, char storev, int n, int k, const double* v, int ldv,
                          const double* tau, double* t, int ldt) {
  if (!lsame(direct, 'F') || !lsame(storev, 'C')) return;  // not ported: see above

  if (n == 0 || k == 0) return;                          // dlarft.f:207-209
  if (n == 1 || k == 1) {                                // dlarft.f:213-216
    t[0] = tau[0];
    return;
  }
  if (k < 0 || k > n) return;                            // invalid (see above)

  const std::ptrdiff_t ld_v = ldv, ld_t = ldt;
  detail::DlarftFrame stack[detail::kDlarftMaxDepth];
  int depth = 1;
  stack[0].i0 = 0;
  stack[0].k = k;
  stack[0].state = 0;

  // Every node on the stack has 2 <= k <= n - i0. A child with one reflector is
  // a leaf and is done on the spot (dlarft.f:213-216; its order is 1 only if it
  // has one reflector, so the Fortran's test N.EQ.1 adds nothing here).
  while (depth > 0) {
    detail::DlarftFrame& f = stack[depth - 1];
    const int l = f.k / 2;                               // dlarft.f:220
    if (f.state < 2) {
      // dlarft.f:300-305  T11 (state 0), then T22 (state 1).
      const int ci0 = f.state == 0 ? f.i0 : f.i0 + l;
      const int ck = f.state == 0 ? l : f.k - l;
      ++f.state;
      if (ck == 1) {
        t[ci0 + ci0 * ld_t] = tau[ci0];
      } else {
        stack[depth].i0 = ci0;
        stack[depth].k = ck;
        stack[depth].state = 0;
        ++depth;
      }
    } else {
      detail::dlarft_fc_join(n - f.i0, f.k, l, v + f.i0 + f.i0 * ld_v, ldv,
                             t + f.i0 + f.i0 * ld_t, ldt);
      --depth;
    }
  }
}

}  // namespace lapack_cpp
