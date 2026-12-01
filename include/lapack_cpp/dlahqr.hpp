#pragma once
// DLANV2, the DLAHQR step functions, and DLAHQR built from them.
//
// Ported line by line from SRC/dlanv2.f and SRC/dlahqr.f (LAPACK 3.12). The
// results are bit-for-bit those of the Fortran (docs/porting-notes.md).
//
// DLAHQR is cut into step functions so the CUDA kernel
// can run the serial pieces on one thread and spread the searches
// and the updates over many threads without porting DLAHQR a second time.
// `dlahqr` below is composed only of those functions: there is no second
// copy of the loop body. Each step function is a faithful slice of the
// Fortran it names, and the split is safe because
//   * every search tests each index independently from entries that nothing
//     writes during the search (the Fortran exits at the *largest* passing
//     index, so "test everything, take the max" returns the same index);
//   * every apply call recomputes T2 = T1*V2 and T3 = T1*V3 from the same
//     operands, and each column (left update) or row (right update) touches
//     only itself, so a J range can be cut into chunks run in any order.
// test_dlahqr.cpp proves both claims on the CPU (the "split composition" test).
//
// Every step function is a template on a 1-based accessor HM with
// `double& operator()(int i, int j) const` (lapack_cpp::Mat qualifies), so a
// packed-band accessor can be dropped in later. For that
// reason no step function assumes a column is contiguous in memory or knows
// the leading dimension: even DCOPY and DROT become element loops.
//
// Device rules (docs/porting-notes.md): no std::, only ::sqrt/::fabs/::copysign, no log.
#include "blas.hpp"
#include "config.hpp"
#include "dlarfg.hpp"

namespace lapack_cpp {

namespace detail {
// SAFMN2 of DLANV2 (dlanv2.f:161-162): 2^-485, the hard-coded value of
// DLAMCH('B')**INT(LOG(SAFMIN/EPS)/LOG(DLAMCH('B'))/TWO). It is a
// named constant so test_dlahqr.cpp can assert it equals what libm computes:
// scaling by a different power of two changes DLANV2's results only in
// extreme over/underflow corners, so the bit-identity grid alone would not
// notice a wrong exponent.
constexpr double kDlanv2Safmn2 = 0x1p-485;
}  // namespace detail

// ---------------------------------------------------------------------------
// dlanv2: Schur factorization of a real 2x2 nonsymmetric matrix in
// standardized form
//
// Fortran: SRC/dlanv2.f:159-307 (LAPACK 3.12)
// Refs:    [GVL13] §7.4; [LAP12]
//
// On exit [a b; c d] = [cs -sn; sn cs] * [aa bb; cc dd] * [cs sn; -sn cs] is
// either upper triangular (c == 0, real eigenvalues) or has equal diagonal
// and b*c < 0 (complex pair). (rt1r, rt1i) and (rt2r, rt2i) are the
// eigenvalues. DLAHQR calls it on every converged 2x2 block.
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dlanv2(double& a, double& b, double& c, double& d, double& rt1r,
                          double& rt1i, double& rt2r, double& rt2i, double& cs,
                          double& sn) {
  constexpr double half = 0.5;
  constexpr double multpl = 4.0;                 // dlanv2.f:142
  // porting note 2: DLANV2 uses EPS = DLAMCH('P') = 2^-52, not 'E'.
  const double eps = mach::prec;                 // dlanv2.f:160
  // dlanv2.f:161-162  SAFMN2 = 2**INT(LOG(SAFMIN/EPS)/LOG(2)/2). The device
  // rules forbid calling log; on this libm the expression is 2^-485
  // (LOG(2^-970)/LOG(2) = -970), see detail::kDlanv2Safmn2 above.
  constexpr double safmn2 = detail::kDlanv2Safmn2;
  constexpr double safmx2 = 1.0 / safmn2;        // dlanv2.f:163

  if (c == 0.0) {                                // dlanv2.f:164  already upper triangular
    cs = 1.0;
    sn = 0.0;

  } else if (b == 0.0) {                         // dlanv2.f:168  swap rows and columns
    cs = 0.0;
    sn = 1.0;
    const double temp = d;
    d = a;
    a = temp;
    b = -c;
    c = 0.0;

    // dlanv2.f:180  equal diagonal and b, c of opposite sign: already standard.
    // fsign(1, x) is Fortran SIGN(ONE, x): the sign of -0.0 counts (porting note 5).
  } else if ((a - d) == 0.0 && fsign(1.0, b) != fsign(1.0, c)) {
    cs = 1.0;
    sn = 0.0;

  } else {
    double temp = a - d;                         // dlanv2.f:187
    double p = half * temp;
    // porting note 17: both operands of every MAX/MIN here are ABS() values, so the
    // dmax/dmin ternaries agree with gfortran's fmaxnm/fminnm.
    const double bcmax = dmax(::fabs(b), ::fabs(c));
    const double bcmis = dmin(::fabs(b), ::fabs(c)) * fsign(1.0, b) * fsign(1.0, c);
    double scale = dmax(::fabs(p), bcmax);
    double z = (p / scale) * p + (bcmax / scale) * bcmis;  // dlanv2.f:192

    // dlanv2.f:194-197  if z is of the order of the machine accuracy,
    // postpone the decision on the nature of the eigenvalues.
    if (z >= multpl * eps) {
      // dlanv2.f:199-211  real eigenvalues: compute A and D.
      z = p + fsign(::sqrt(scale) * ::sqrt(z), p);
      a = d + z;
      d = d - (bcmax / z) * bcmis;
      // dlanv2.f:205-211  compute B and the rotation matrix.
      const double tau = dlapy2(c, z);
      cs = z / tau;
      sn = c / tau;
      b = b - c;
      c = 0.0;

    } else {
      // dlanv2.f:215-216  complex or (almost) equal real eigenvalues: make the
      // diagonal elements equal.
      int count = 0;
      double sigma = b + c;                      // dlanv2.f:219
      // dlanv2.f:220-234  the Fortran GOTO 10 loop. SIGMA and TEMP are scaled by
      // an exact power of two until SCALE is in range (at most 20 passes) so
      // that DLAPY2 and the products below neither overflow nor underflow.
      for (;;) {
        count = count + 1;
        scale = dmax(::fabs(temp), ::fabs(sigma));
        if (scale >= safmx2) {
          sigma = sigma * safmn2;
          temp = temp * safmn2;
          if (count <= 20) continue;
        }
        if (scale <= safmn2) {
          sigma = sigma * safmx2;
          temp = temp * safmx2;
          if (count <= 20) continue;
        }
        break;
      }
      p = half * temp;                           // dlanv2.f:235
      double tau = dlapy2(sigma, temp);
      cs = ::sqrt(half * (1.0 + ::fabs(sigma) / tau));
      sn = -(p / (tau * cs)) * fsign(1.0, sigma);

      // dlanv2.f:240-246  [aa bb; cc dd] = [a b; c d] * [cs -sn; sn cs]
      const double aa = a * cs + b * sn;
      const double bb = -a * sn + b * cs;
      const double cc = c * cs + d * sn;
      const double dd = -c * sn + d * cs;

      // dlanv2.f:248-258  [a b; c d] = [cs sn; -sn cs] * [aa bb; cc dd].
      // porting note 1: the parentheses around some products keep a compiler from
      // fusing them into an FMA (LAPACK issue #1031); they are the Fortran's own.
      a = aa * cs + cc * sn;
      b = (bb * cs) + (dd * sn);
      c = -(aa * sn) + (cc * cs);
      d = -bb * sn + dd * cs;

      temp = half * (a + d);                     // dlanv2.f:260-262
      a = temp;
      d = temp;

      if (c != 0.0) {                            // dlanv2.f:264
        if (b != 0.0) {
          if (fsign(1.0, b) == fsign(1.0, c)) {
            // dlanv2.f:268-282  real eigenvalues: reduce to upper triangular form.
            const double sab = ::sqrt(::fabs(b));
            const double sac = ::sqrt(::fabs(c));
            p = fsign(sab * sac, c);
            tau = 1.0 / ::sqrt(::fabs(b + c));
            a = temp + p;
            d = temp - p;
            b = b - c;
            c = 0.0;
            const double cs1 = sab * tau;
            const double sn1 = sac * tau;
            temp = cs * cs1 - sn * sn1;
            sn = cs * sn1 + sn * cs1;
            cs = temp;
          }
        } else {
          // dlanv2.f:284-289  b == 0 after the rotation: swap rows and columns.
          b = -c;
          c = 0.0;
          temp = cs;
          cs = -sn;
          sn = temp;
        }
      }
    }
  }

  // dlanv2.f:296-306  store the eigenvalues in (rt1r, rt1i) and (rt2r, rt2i).
  rt1r = a;
  rt2r = d;
  if (c == 0.0) {
    rt1i = 0.0;
    rt2i = 0.0;
  } else {
    rt1i = ::sqrt(::fabs(b)) * ::sqrt(::fabs(c));
    rt2i = -rt1i;
  }
}

// ---------------------------------------------------------------------------
// dlahqr_split_test: is H(K,K-1) negligible? (DLAHQR loop DO 30, one pass)
//
// Fortran: SRC/dlahqr.f:317-345 (LAPACK 3.12)
// Refs:    [AT97] Ahues & Tisseur deflation criterion; [GVL13] §7.5
//
// True if the Fortran loop would leave to label 40 at this K. Reads only
// H(K,K-1), H(K-1,K-1), H(K,K), H(K-1,K), and for a zero TST also
// H(K-1,K-2) and H(K+1,K); the search writes nothing, so the GPU may test
// every K at once (the free-index rule of the CUDA kernel).
// ---------------------------------------------------------------------------
template <class HM>
LAPACK_CPP_FN bool dlahqr_split_test(const HM& h, int k, int ilo, int ihi,
                                     double smlnum, double ulp) {
  // dlahqr.f:320-321  an outright tiny subdiagonal splits at once.
  if (::fabs(h(k, k - 1)) <= smlnum) return true;
  double tst = ::fabs(h(k - 1, k - 1)) + ::fabs(h(k, k));  // dlahqr.f:322
  if (tst == 0.0) {                              // dlahqr.f:323-328
    // Both diagonal entries vanish: borrow the neighbouring off-diagonals
    // so TST is not zero (the guards keep the reads inside ILO..IHI).
    if (k - 2 >= ilo) tst = tst + ::fabs(h(k - 1, k - 2));
    if (k + 1 <= ihi) tst = tst + ::fabs(h(k + 1, k));
  }
  // dlahqr.f:329-343  the conservative criterion of Ahues & Tisseur
  // (LAWN 122). porting note 17: every operand of MAX/MIN below is nonnegative.
  if (::fabs(h(k, k - 1)) <= ulp * tst) {
    const double ab = dmax(::fabs(h(k, k - 1)), ::fabs(h(k - 1, k)));
    const double ba = dmin(::fabs(h(k, k - 1)), ::fabs(h(k - 1, k)));
    const double aa = dmax(::fabs(h(k, k)), ::fabs(h(k - 1, k - 1) - h(k, k)));
    const double bb = dmin(::fabs(h(k, k)), ::fabs(h(k - 1, k - 1) - h(k, k)));
    const double s = aa + ab;
    // dlahqr.f:340-341  MAX(SMLNUM, X) as the compiled reference evaluates it:
    // SMLNUM when X is a NaN (porting note 17). Entries near overflow can make
    // X a NaN; for any other X this is the same value as dmax(smlnum, x).
    const double x = ulp * (bb * (aa / s));
    if (ba * (ab / s) <= (x > smlnum ? x : smlnum)) return true;
  }
  return false;                                  // dlahqr.f:344  next K
}

// ---------------------------------------------------------------------------
// dlahqr_find_split: where the active block splits (DLAHQR loop DO 30)
//
// Fortran: SRC/dlahqr.f:317-345 (LAPACK 3.12)
// Refs:    [AT97] Ahues & Tisseur deflation criterion; [GVL13] §7.5
//
// Returns the largest K in [L+1, I] whose split test passes, else L.
// Bit-for-bit contract: identical to the Fortran loop. The GPU
// evaluates every K in parallel and takes the max; since each test is pure
// that is the same index the descending scan stops at.
// ---------------------------------------------------------------------------
template <class HM>
LAPACK_CPP_FN int dlahqr_find_split(const HM& h, int l, int i, int ilo, int ihi,
                                    double smlnum, double ulp) {
  for (int k = i; k >= l + 1; --k) {             // dlahqr.f:319  DO 30 K = I, L+1, -1
    if (dlahqr_split_test(h, k, ilo, ihi, smlnum, ulp)) return k;  // GO TO 40
  }
  return l;                                      // DO-loop exit value: K = L
}

// ---------------------------------------------------------------------------
// dlahqr_shifts: the two shifts for the next double-shift sweep
//
// Fortran: SRC/dlahqr.f:369-436 (LAPACK 3.12)
// Refs:    [Fra61] Francis double shift; [MPW70] exceptional shifts; [Wat07]
//
// `kdefl` is the deflation counter AFTER the increment at dlahqr.f:358.
// Every 20th iteration without a deflation uses a shift built from the
// bottom of the window, every 10th one from the top; otherwise the
// eigenvalues of the trailing 2x2 block (Francis). The 2x2 eigenvalues are
// formed on H scaled by S to avoid overflow and most underflow.
// Serial: it reads four entries and runs once per sweep.
// ---------------------------------------------------------------------------
template <class HM>
LAPACK_CPP_FN void dlahqr_shifts(const HM& h, int l, int i, int kdefl, double& rt1r,
                                 double& rt1i, double& rt2r, double& rt2i) {
  constexpr double dat1 = 3.0 / 4.0;             // dlahqr.f:225
  constexpr double dat2 = -0.4375;
  constexpr int kexsh = 10;                      // dlahqr.f:227  porting note 10

  double h11, h21, h12, h22, s;
  if (kdefl % (2 * kexsh) == 0) {                // dlahqr.f:369  exceptional shift
    s = ::fabs(h(i, i - 1)) + ::fabs(h(i - 1, i - 2));
    h11 = dat1 * s + h(i, i);
    h12 = dat2 * s;
    h21 = s;
    h22 = h11;
  } else if (kdefl % kexsh == 0) {               // dlahqr.f:378  exceptional shift
    s = ::fabs(h(l + 1, l)) + ::fabs(h(l + 2, l + 1));
    h11 = dat1 * s + h(l, l);
    h12 = dat2 * s;
    h21 = s;
    h22 = h11;
  } else {
    // dlahqr.f:389-395  Francis' double shift (2nd degree generalized
    // Rayleigh quotient): the trailing 2x2 block.
    h11 = h(i - 1, i - 1);
    h21 = h(i, i - 1);
    h12 = h(i - 1, i);
    h22 = h(i, i);
  }
  s = ::fabs(h11) + ::fabs(h12) + ::fabs(h21) + ::fabs(h22);  // dlahqr.f:397
  if (s == 0.0) {                                // dlahqr.f:398-402
    rt1r = 0.0;
    rt1i = 0.0;
    rt2r = 0.0;
    rt2i = 0.0;
  } else {
    h11 = h11 / s;                               // dlahqr.f:404-407
    h21 = h21 / s;
    h12 = h12 / s;
    h22 = h22 / s;
    const double tr = (h11 + h22) / 2.0;         // dlahqr.f:408
    const double det = (h11 - tr) * (h22 - tr) - h12 * h21;
    const double rtdisc = ::sqrt(::fabs(det));
    if (det >= 0.0) {
      // dlahqr.f:413-418  complex conjugate shifts
      rt1r = tr * s;
      rt2r = rt1r;
      rt1i = rtdisc * s;
      rt2i = -rt1i;
    } else {
      // dlahqr.f:421-433  real shifts: use only the one closer to H22
      // (twice), so the double shift stays real.
      rt1r = tr + rtdisc;
      rt2r = tr - rtdisc;
      if (::fabs(rt1r - h22) <= ::fabs(rt2r - h22)) {
        rt1r = rt1r * s;
        rt2r = rt1r;
      } else {
        rt2r = rt2r * s;
        rt1r = rt2r;
      }
      rt1i = 0.0;
      rt2i = 0.0;
    }
  }
}

// ---------------------------------------------------------------------------
// dlahqr_start_test: would the sweep start at row M? (DLAHQR loop DO 50, one pass)
//
// Fortran: SRC/dlahqr.f:437-462 (LAPACK 3.12)
// Refs:    [Fra61]; [GVL13] §7.5
//
// Fills v(1:3) with the first column of the shift polynomial at M, scaled to
// avoid overflow, and returns true if the Fortran loop would leave to label
// 60 at this M: M == L, or fill-in at H(M,M-1) would be negligible. Reads
// only H, writes only v, so the GPU tests all M at once, each into its own
// v, and then recomputes v at the chosen M.
// ---------------------------------------------------------------------------
template <class HM>
LAPACK_CPP_FN bool dlahqr_start_test(const HM& h, int m, int l, double rt1r,
                                     double rt1i, double rt2r, double rt2i,
                                     double ulp, double* v) {
  // dlahqr.f:445-455  determine the effect of starting the double-shift QR
  // iteration at row M. The division by S avoids overflow and most
  // underflow, and the operation order is the Fortran's.
  double h21s = h(m + 1, m);
  double s = ::fabs(h(m, m) - rt2r) + ::fabs(rt2i) + ::fabs(h21s);
  h21s = h(m + 1, m) / s;
  v[0] = h21s * h(m, m + 1) + (h(m, m) - rt1r) * ((h(m, m) - rt2r) / s) -
         rt1i * (rt2i / s);
  v[1] = h21s * (h(m, m) + h(m + 1, m + 1) - rt1r - rt2r);
  v[2] = h21s * h(m + 2, m + 1);
  s = ::fabs(v[0]) + ::fabs(v[1]) + ::fabs(v[2]);
  v[0] = v[0] / s;
  v[1] = v[1] / s;
  v[2] = v[2] / s;
  if (m == l) return true;                       // dlahqr.f:456-457  GO TO 60
  // dlahqr.f:458-460  does the sweep make H(M,M-1) negligible?
  return ::fabs(h(m, m - 1)) * (::fabs(v[1]) + ::fabs(v[2])) <=
         ulp * ::fabs(v[0]) *
             (::fabs(h(m - 1, m - 1)) + ::fabs(h(m, m)) + ::fabs(h(m + 1, m + 1)));
}

// ---------------------------------------------------------------------------
// dlahqr_find_start: where the double-shift sweep starts (DLAHQR loop DO 50)
//
// Fortran: SRC/dlahqr.f:437-462 (LAPACK 3.12)
// Refs:    [Fra61]; [GVL13] §7.5
//
// Returns the largest M in [L, I-2] whose start test passes; M == L always
// does, so the search cannot fail. On return v holds the vector computed at
// that M (the descending scan stops there, so v is exactly what the Fortran
// leaves in V(1:3)). On the GPU: parallel tests plus a max, then recompute v.
// ---------------------------------------------------------------------------
template <class HM>
LAPACK_CPP_FN int dlahqr_find_start(const HM& h, int l, int i, double rt1r,
                                    double rt1i, double rt2r, double rt2i, double ulp,
                                    double* v) {
  for (int m = i - 2; m >= l; --m) {             // dlahqr.f:439  DO 50 M = I-2, L, -1
    if (dlahqr_start_test(h, m, l, rt1r, rt1i, rt2r, rt2i, ulp, v)) return m;  // GO TO 60
  }
  return l;                                      // unreachable: M == L always returns
}

// ---------------------------------------------------------------------------
// dlahqr_reflector: the Householder reflector for pass K of the bulge chase
//
// Fortran: SRC/dlahqr.f:464-494 (LAPACK 3.12)
// Refs:    [Wat11] bulge chasing; [GVL13] §7.5
//
// Top of the DO 130 body. NR is the order of the reflector (3, or 2 for the
// last pass). The first pass (K == M) reflects the vector V from the start
// search; every later pass reflects the bulge column H(K:K+NR-1,K-1) and
// writes beta back there, zeroing the entries it eliminates. Serial.
// ---------------------------------------------------------------------------
template <class HM>
LAPACK_CPP_FN void dlahqr_reflector(const HM& h, int k, int m, int l, int i, double* v,
                                    double& t1, int& nr) {
  nr = imin(3, i - k + 1);                       // dlahqr.f:477
  if (k > m) {
    // dlahqr.f:478-479  DCOPY(NR, H(K,K-1), 1, V, 1). An element loop, not a
    // pointer copy: an HM need not store a column contiguously.
    for (int j = 0; j < nr; ++j) v[j] = h(k + j, k - 1);
  }
  dlarfg(nr, v[0], v + 1, 1, t1);                // dlahqr.f:480
  if (k > m) {
    h(k, k - 1) = v[0];                          // dlahqr.f:482-485
    h(k + 1, k - 1) = 0.0;
    if (k < i - 1) h(k + 2, k - 1) = 0.0;
  } else if (m > l) {
    // dlahqr.f:486-491  use this instead of H(K,K-1) = -H(K,K-1) to avoid a
    // bug when v(2) and v(3) underflow.
    h(k, k - 1) = h(k, k - 1) * (1.0 - t1);
  }
}

// ---------------------------------------------------------------------------
// dlahqr_apply_left: apply the reflector from the left to columns jlo..jhi
//
// Fortran: SRC/dlahqr.f:495-561 (LAPACK 3.12)
// Refs:    [Wat11] bulge chasing
//
// DO 70 (NR = 3, lines 502-507) and DO 100 (NR = 2, lines 535-539) for
// J = jlo..jhi. The full range is K..I2. Column J reads and writes only
// column J (rows K..K+NR-1), so the columns are independent and a caller may
// cut the range into chunks in any order. T2 and T3 are recomputed from V2,
// V3 and T1 on every call (dlahqr.f:494, 497), which gives the same bits as
// computing them once.
// ---------------------------------------------------------------------------
template <class HM>
LAPACK_CPP_FN void dlahqr_apply_left(const HM& h, int k, int nr, const double* v,
                                     double t1, int jlo, int jhi) {
  const double v2 = v[1];                        // dlahqr.f:493-494
  const double t2 = t1 * v2;
  if (nr == 3) {
    const double v3 = v[2];                      // dlahqr.f:496-497
    const double t3 = t1 * v3;
    for (int j = jlo; j <= jhi; ++j) {           // dlahqr.f:502  DO 70
      const double sum = h(k, j) + v2 * h(k + 1, j) + v3 * h(k + 2, j);
      h(k, j) = h(k, j) - sum * t1;
      h(k + 1, j) = h(k + 1, j) - sum * t2;
      h(k + 2, j) = h(k + 2, j) - sum * t3;
    }
  } else if (nr == 2) {
    for (int j = jlo; j <= jhi; ++j) {           // dlahqr.f:535  DO 100
      const double sum = h(k, j) + v2 * h(k + 1, j);
      h(k, j) = h(k, j) - sum * t1;
      h(k + 1, j) = h(k + 1, j) - sum * t2;
    }
  }
}

// ---------------------------------------------------------------------------
// dlahqr_apply_right: apply the reflector from the right to rows jlo..jhi
//
// Fortran: SRC/dlahqr.f:495-561 (LAPACK 3.12)
// Refs:    [Wat11] bulge chasing
//
// DO 80 (NR = 3, lines 512-517) and DO 110 (NR = 2, lines 544-548) for
// J = jlo..jhi. The full range is I1..MIN(K+3,I) for NR = 3 and I1..I for
// NR = 2 (the same bound, since NR = 2 means K = I-1). Row J reads and
// writes only row J (columns K..K+NR-1), so the rows are independent. It
// must run after every apply_left chunk has finished: the two updates share
// the NR x NR corner at rows/columns K..K+NR-1.
// ---------------------------------------------------------------------------
template <class HM>
LAPACK_CPP_FN void dlahqr_apply_right(const HM& h, int k, int nr, const double* v,
                                      double t1, int jlo, int jhi) {
  const double v2 = v[1];                        // dlahqr.f:493-494
  const double t2 = t1 * v2;
  if (nr == 3) {
    const double v3 = v[2];                      // dlahqr.f:496-497
    const double t3 = t1 * v3;
    for (int j = jlo; j <= jhi; ++j) {           // dlahqr.f:512  DO 80
      const double sum = h(j, k) + v2 * h(j, k + 1) + v3 * h(j, k + 2);
      h(j, k) = h(j, k) - sum * t1;
      h(j, k + 1) = h(j, k + 1) - sum * t2;
      h(j, k + 2) = h(j, k + 2) - sum * t3;
    }
  } else if (nr == 2) {
    for (int j = jlo; j <= jhi; ++j) {           // dlahqr.f:544  DO 110
      const double sum = h(j, k) + v2 * h(j, k + 1);
      h(j, k) = h(j, k) - sum * t1;
      h(j, k + 1) = h(j, k + 1) - sum * t2;
    }
  }
}

// ---------------------------------------------------------------------------
// dlahqr_apply_z: accumulate the reflector into Z, rows jlo..jhi
//
// Fortran: SRC/dlahqr.f:495-561 (LAPACK 3.12)
// Refs:    [Wat11] bulge chasing
//
// DO 90 (NR = 3, lines 523-528) and DO 120 (NR = 2, lines 554-558); the full
// range is ILOZ..IHIZ. Only for WANTZ. Row J of Z is independent of every
// other row and of H, so the chunks run in any order and at any point of the
// pass after the reflector exists.
// ---------------------------------------------------------------------------
template <class HM>
LAPACK_CPP_FN void dlahqr_apply_z(const HM& z, int k, int nr, const double* v,
                                  double t1, int jlo, int jhi) {
  const double v2 = v[1];                        // dlahqr.f:493-494
  const double t2 = t1 * v2;
  if (nr == 3) {
    const double v3 = v[2];                      // dlahqr.f:496-497
    const double t3 = t1 * v3;
    for (int j = jlo; j <= jhi; ++j) {           // dlahqr.f:523  DO 90
      const double sum = z(j, k) + v2 * z(j, k + 1) + v3 * z(j, k + 2);
      z(j, k) = z(j, k) - sum * t1;
      z(j, k + 1) = z(j, k + 1) - sum * t2;
      z(j, k + 2) = z(j, k + 2) - sum * t3;
    }
  } else if (nr == 2) {
    for (int j = jlo; j <= jhi; ++j) {           // dlahqr.f:554  DO 120
      const double sum = z(j, k) + v2 * z(j, k + 1);
      z(j, k) = z(j, k) - sum * t1;
      z(j, k + 1) = z(j, k + 1) - sum * t2;
    }
  }
}

// ---------------------------------------------------------------------------
// dlahqr_deflate: store the converged eigenvalue(s) (DLAHQR label 150)
//
// Fortran: SRC/dlahqr.f:570-613 (LAPACK 3.12)
// Refs:    [LAP12]; [GVL13] §7.4
//
// A 1x1 block (L == I) is just H(I,I). A 2x2 block (L == I-1) is put in
// standard Schur form by DLANV2, and for WANTT / WANTZ the rotation is
// applied to the rest of H and to Z. This covers lines 572-606; the caller
// resets KDEFL and sets I = L-1 (lines 608-612). Serial for eigenvalues only.
// ---------------------------------------------------------------------------
template <class HM>
LAPACK_CPP_FN void dlahqr_deflate(bool wantt, bool wantz, int l, int i, int i1, int i2,
                                  const HM& h, double* wr, double* wi, int iloz,
                                  int ihiz, const HM& z) {
  if (l == i) {
    // dlahqr.f:574-577  H(I,I-1) is negligible: one eigenvalue has converged.
    wr[i - 1] = h(i, i);
    wi[i - 1] = 0.0;
  } else if (l == i - 1) {
    // dlahqr.f:580-587  H(I-1,I-2) is negligible: a pair has converged.
    // Transform the 2x2 submatrix to standard Schur form and compute and
    // store its eigenvalues.
    double cs, sn;
    dlanv2(h(i - 1, i - 1), h(i - 1, i), h(i, i - 1), h(i, i), wr[i - 2], wi[i - 2],
           wr[i - 1], wi[i - 1], cs, sn);

    // The DROT calls below are written as element loops (the reference DROT
    // formula: DTEMP = C*X + S*Y; Y = C*Y - S*X; X = DTEMP) because an HM
    // knows no leading dimension to stride by.
    if (wantt) {
      // dlahqr.f:591-597  apply the transformation to the rest of H.
      // DROT(I2-I, H(I-1,I+1), LDH, H(I,I+1), LDH, CS, SN): the rows I-1, I
      // to the right of the block.
      for (int j = i + 1; j <= i2; ++j) {
        const double dtemp = cs * h(i - 1, j) + sn * h(i, j);
        h(i, j) = cs * h(i, j) - sn * h(i - 1, j);
        h(i - 1, j) = dtemp;
      }
      // DROT(I-I1-1, H(I1,I-1), 1, H(I1,I), 1, CS, SN): the columns I-1, I
      // above the block.
      for (int j = i1; j <= i - 2; ++j) {
        const double dtemp = cs * h(j, i - 1) + sn * h(j, i);
        h(j, i) = cs * h(j, i) - sn * h(j, i - 1);
        h(j, i - 1) = dtemp;
      }
    }
    if (wantz) {
      // dlahqr.f:599-605  apply the transformation to Z.
      // DROT(NZ, Z(ILOZ,I-1), 1, Z(ILOZ,I), 1, CS, SN)
      for (int j = iloz; j <= ihiz; ++j) {
        const double dtemp = cs * z(j, i - 1) + sn * z(j, i);
        z(j, i) = cs * z(j, i) - sn * z(j, i - 1);
        z(j, i - 1) = dtemp;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// dlahqr: eigenvalues (and optionally the Schur form) of an upper Hessenberg
// matrix by the Francis double-shift QR algorithm
//
// Fortran: SRC/dlahqr.f:252-616 (LAPACK 3.12)
// Refs:    [Fra61] Francis QR; [AT97] deflation; [MPW70] exceptional shifts
//
// Composed only of the step functions above: the code below is
// the control flow of the Fortran (setup, the main loop of labels 20/140/150,
// the failure exit) and nothing else. info = 0 on success; info = I > 0 means
// the QR iteration failed to converge and eigenvalues I+1..IHI are valid
// (the project does not rescue it with DLAQR0: deviation 3 in docs/porting-notes.md).
// ---------------------------------------------------------------------------
LAPACK_CPP_FN void dlahqr(bool wantt, bool wantz, int n, int ilo, int ihi, double* h,
                          int ldh, double* wr, double* wi, int iloz, int ihiz,
                          double* z, int ldz, int& info) {
  const Mat hm{h, ldh};  // 1-based views, so the code reads like the Fortran
  const Mat zm{z, ldz};

  info = 0;                                     // dlahqr.f:252

  // dlahqr.f:256-262  quick returns
  if (n == 0) return;
  if (ilo == ihi) {
    wr[ilo - 1] = hm(ilo, ilo);
    wi[ilo - 1] = 0.0;
    return;
  }

  // dlahqr.f:264-270  clear out the trash: DGEHD2 leaves its Householder
  // vectors below the subdiagonal, and the bulge chase would read them.
  for (int j = ilo; j <= ihi - 3; ++j) {
    hm(j + 2, j) = 0.0;
    hm(j + 3, j) = 0.0;
  }
  if (ilo <= ihi - 2) hm(ihi, ihi - 2) = 0.0;

  const int nh = ihi - ilo + 1;                  // dlahqr.f:272

  // dlahqr.f:275-280  machine-dependent constants for the stopping
  // criterion. porting note 2: SAFMIN = 'S' and ULP = 'P' here. (SAFMAX, computed at
  // line 278, is never used and is not carried over.)
  const double safmin = mach::sfmin;
  const double ulp = mach::prec;
  const double smlnum = safmin * (static_cast<double>(nh) / ulp);

  // dlahqr.f:282-289  I1 and I2: first row and last column of H to which the
  // transformations must be applied. For eigenvalues only they are set
  // inside the main loop.
  int i1 = 0, i2 = 0;
  if (wantt) {
    i1 = 1;
    i2 = n;
  }

  const int itmax = 30 * imax(10, nh);           // dlahqr.f:293  total QR iterations allowed
  int kdefl = 0;                                 // dlahqr.f:297  iterations since a deflation

  // dlahqr.f:299-306  main loop. I decreases from IHI to ILO in steps of 1
  // or 2; the active submatrix is rows and columns L..I, and eigenvalues
  // I+1..IHI have converged.
  int i = ihi;
  for (;;) {                                     // label 20
    int l = ilo;
    if (i < ilo) return;                         // dlahqr.f:308-309  GO TO 160

    // dlahqr.f:315-563  QR iterations on rows and columns ILO..I until a
    // submatrix of order 1 or 2 splits off at the bottom. The Fortran's ITS
    // loop runs ITMAX+1 times (ITS = 0..ITMAX) and is re-entered after every
    // deflation, so the budget restarts for each new window.
    bool split_off = false;                      // true once label 150 is reached
    for (int its = 0; its <= itmax; ++its) {
      // dlahqr.f:317-352  look for a single small subdiagonal element. The
      // search is bounded below by the L left by the previous iteration.
      l = dlahqr_find_split(hm, l, i, ilo, ihi, smlnum, ulp);
      if (l > ilo) hm(l, l - 1) = 0.0;           // H(L,L-1) is negligible

      // dlahqr.f:354-357  exit if a submatrix of order 1 or 2 has split off.
      if (l >= i - 1) {
        split_off = true;
        break;                                   // GO TO 150
      }
      kdefl = kdefl + 1;                         // dlahqr.f:358

      // dlahqr.f:360-367  eigenvalues only: transform just the active window.
      if (!wantt) {
        i1 = l;
        i2 = i;
      }

      // dlahqr.f:369-435  the shifts (exceptional every 10th/20th iteration
      // without a deflation).
      double rt1r, rt1i, rt2r, rt2i;
      dlahqr_shifts(hm, l, i, kdefl, rt1r, rt1i, rt2r, rt2i);

      // dlahqr.f:437-462  look for two consecutive small subdiagonal elements.
      double v[3];
      const int m = dlahqr_find_start(hm, l, i, rt1r, rt1i, rt2r, rt2i, ulp, v);

      // dlahqr.f:464-561  double-shift QR step: one reflector per pass K.
      for (int k = m; k <= i - 1; ++k) {         // DO 130
        double t1;
        int nr;
        dlahqr_reflector(hm, k, m, l, i, v, t1, nr);
        // Left update (columns K..I2), then right update (rows
        // I1..MIN(K+3,I)); the order matters, see dlahqr_apply_right.
        dlahqr_apply_left(hm, k, nr, v, t1, k, i2);
        dlahqr_apply_right(hm, k, nr, v, t1, i1, imin(k + 3, i));
        if (wantz) dlahqr_apply_z(zm, k, nr, v, t1, iloz, ihiz);
      }
    }

    // dlahqr.f:563-568  failure to converge in the remaining iterations.
    if (!split_off) {
      info = i;
      return;
    }

    // dlahqr.f:570-606  label 150: one eigenvalue or a pair has converged.
    dlahqr_deflate(wantt, wantz, l, i, i1, i2, hm, wr, wi, iloz, ihiz, zm);
    kdefl = 0;                                   // dlahqr.f:607-608  reset deflation counter
    i = l - 1;                                   // dlahqr.f:612  GO TO 20 with the new I
  }
}

}  // namespace lapack_cpp
