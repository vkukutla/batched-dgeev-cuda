#pragma once
// DLAQR4 and DLAQR0: eigenvalues (and optionally the Schur form) of an upper
// Hessenberg matrix by the small-bulge multishift QR algorithm with aggressive
// early deflation [BBM02].
//
// Ported line by line from SRC/dlaqr4.f and SRC/dlaqr0.f (LAPACK 3.12.1);
// results are bit-for-bit those of the Fortran (docs/porting-notes.md). The two
// differ in the routine used for early deflation (DLAQR2 in DLAQR4, DLAQR3 in
// DLAQR0, in the iteration and in the workspace query) and in the routine that
// computes shifts (DLAQR4 always DLAHQR; DLAQR0 DLAQR4 above NMIN = 75). Their
// ILAENV calls differ only in the routine name, which changes no value: IPARMQ
// treats 'DLAQR0' and 'DLAQR4' alike (iparmq.f, ISPEC = 16 matches 'LAQR').
// detail::dlaqr_multishift is the common body. This header has the body and
// DLAQR4, which never calls itself; DLAQR0 is in dlaqr0.hpp. LWORK is part of
// the algorithm (it limits the deflation window and the number of shifts), so
// it is carried through exactly as the Fortran does.
//
// Storage: H must be a full n x n array (leading dimension ldh): the unused
// lower triangle is used as scratch. WORK holds LWORK doubles.
//
// INFO: 0, or > 0 (not converged, eigenvalues info+1..ihi are valid). Every
// branch is ported; the kUnported* codes of unported.hpp are no longer returned.
//
// Device rules (docs/porting-notes.md): no std::, no recursion.
#include <cstddef>

#include "config.hpp"
#include "dlahqr.hpp"
#include "dlaqr2.hpp"
#include "dlaqr5.hpp"
#include "iparmq.hpp"
#include "lacpy.hpp"
#include "unported.hpp"

namespace lapack_cpp {

namespace detail {
constexpr int kDlaqrNtiny = 15;  // dlaqr0.f:277-278

// NWR and NSR as DLAQR0 clamps them (dlaqr0.f:368-379).
LAPACK_CPP_FN int dlaqr0_nwr(int n, int ilo, int ihi) {
  const int nwr = imax(2, iparmq_nwr(ihi - ilo + 1));
  return imin(imin(ihi - ilo + 1, (n - 1) / 3), nwr);
}
LAPACK_CPP_FN int dlaqr0_nsr(int n, int ilo, int ihi) {
  int nsr = iparmq_nsr(ihi - ilo + 1);
  nsr = imin(imin(nsr, (n - 3) / 6), ihi - ilo);
  return imax(2, nsr - nsr % 2);
}
}  // namespace detail

// LWKOPT, what DLAQR4 returns to a workspace query (dlaqr4.f, as
// dlaqr0.f:332-398 with DLAQR2's query).
LAPACK_CPP_FN int dlaqr4_lwork(int n, int ilo, int ihi) {
  if (n <= detail::kDlaqrNtiny) return 1;
  const int nwr = detail::dlaqr0_nwr(n, ilo, ihi);
  const int nsr = detail::dlaqr0_nsr(n, ilo, ihi);
  return imax(3 * nsr / 2, dlaqr2_lwork(ilo, ihi, nwr + 1));
}

namespace detail {

// The body of DLAQR0 and DLAQR4. Line numbers refer to SRC/dlaqr0.f. Variant
// supplies the places in which the two differ:
//   Variant::lwork(n, ilo, ihi)  LWKOPT
//   Variant::aed(...)            early deflation (DLAQR3 or DLAQR2)
//   Variant::shift_qr(...)       eigenvalues of the ns x ns shift block
template <class Variant>
LAPACK_CPP_FN void dlaqr_multishift(bool wantt, bool wantz, int n, int ilo, int ihi, double* h,
                                    int ldh, double* wr, double* wi, int iloz, int ihiz, double* z,
                                    int ldz, double* work, int lwork, int& info) {
  constexpr int ntiny = detail::kDlaqrNtiny;
  constexpr int kexnw = 5;                         // dlaqr0.f:283-284
  constexpr int kexsh = 6;                         // dlaqr0.f:289-290
  constexpr double wilk1 = 0.75, wilk2 = -0.4375;  // dlaqr0.f:294-295

  const Mat H{h, ldh};
  const auto ph = [&](int i, int j) -> double* {
    return h + (i - 1) + static_cast<std::ptrdiff_t>(j - 1) * ldh;
  };
  // 1-based views of WR and WI, so the shift code reads like the Fortran.
  const auto WR = [&](int i) -> double& { return wr[i - 1]; };
  const auto WI = [&](int i) -> double& { return wi[i - 1]; };

  info = 0;                                        // dlaqr0.f:323
  if (n == 0) {                                    // dlaqr0.f:327-330
    work[0] = 1.0;
    return;
  }

  if (n <= ntiny) {                                // dlaqr0.f:332-339
    if (lwork != -1)
      dlahqr(wantt, wantz, n, ilo, ihi, h, ldh, wr, wi, iloz, ihiz, z, ldz, info);
    work[0] = 1.0;                                 // dlaqr0.f:736
    return;
  }

  // dlaqr0.f:368-398  window and shift counts, optimal workspace, query.
  const int nwr = detail::dlaqr0_nwr(n, ilo, ihi);
  const int nsr = detail::dlaqr0_nsr(n, ilo, ihi);
  const int lwkopt = Variant::lwork(n, ilo, ihi);
  if (lwork == -1) {
    work[0] = static_cast<double>(lwkopt);
    return;
  }

  const int nmin = imax(ntiny, kHqrNmin);          // dlaqr0.f:402-403
  const int nibble = imax(0, kHqrNibble);          // dlaqr0.f:407-408
  const int kacc22 = imin(2, imax(0, iparmq_kacc22(ihi - ilo + 1)));  // dlaqr0.f:413-415

  const int nwmax = imin((n - 1) / 3, lwork / 2);  // dlaqr0.f:420-421
  int nw = nwmax;
  int nsmax = imin((n - 3) / 6, 2 * lwork / 3);    // dlaqr0.f:426-427
  nsmax = nsmax - nsmax % 2;

  int ndfl = 1;                                    // dlaqr0.f:431
  const int itmax = imax(30, 2 * kexsh) * imax(10, ihi - ilo + 1);  // dlaqr0.f:435
  int kbot = ihi;                                  // dlaqr0.f:439
  int ndec = 0;  // assigned at dlaqr0.f:493 (NDFL = 1) before it is first read

  bool done = false;
  for (int it = 1; it <= itmax; ++it) {            // dlaqr0.f:443  DO 80
    if (kbot < ilo) {                              // dlaqr0.f:447-448
      done = true;
      break;
    }

    // dlaqr0.f:452-458  locate the active block.
    int k = kbot;
    while (k >= ilo + 1 && !(H(k, k - 1) == 0.0)) --k;
    if (k < ilo + 1) k = ilo;
    const int ktop = k;

    // dlaqr0.f:476-499  select the deflation window size.
    const int nh = kbot - ktop + 1;
    const int nwupbd = imin(nh, nwmax);
    if (ndfl < kexnw) {
      nw = imin(nwupbd, nwr);
    } else {
      nw = imin(nwupbd, 2 * nw);
    }
    if (nw < nwmax) {
      if (nw >= nh - 1) {
        nw = nh;
      } else {
        const int kwtop = kbot - nw + 1;
        if (::fabs(H(kwtop, kwtop - 1)) > ::fabs(H(kwtop - 1, kwtop - 2))) nw = nw + 1;
      }
    }
    if (ndfl < kexnw) {
      ndec = -1;
    } else if (ndec >= 0 || nw >= nwupbd) {
      ndec = ndec + 1;
      if (nw - ndec < 2) ndec = 0;
      nw = nw - ndec;
    }

    // dlaqr0.f:512-524  aggressive early deflation, scratch below the
    // subdiagonal of H.
    const int kv = n - nw + 1;
    int kt = nw + 1;
    int nho = (n - nw - 1) - kt + 1;
    int kwv = nw + 2;
    int nve = (n - nw) - kwv + 1;
    int ls = 0, ld = 0, unported = 0;
    Variant::aed(wantt, wantz, n, ktop, kbot, nw, h, ldh, iloz, ihiz, z, ldz, ls, ld, wr, wi,
                 ph(kv, 1), ldh, nho, ph(kv, kt), ldh, nve, ph(kwv, 1), ldh, work, lwork,
                 unported);
    if (unported != 0) {
      info = unported;
      return;
    }

    kbot = kbot - ld;                              // dlaqr0.f:528
    int ks = kbot - ls + 1;                        // dlaqr0.f:532

    // dlaqr0.f:540-541  skip the sweep if the deflation made enough progress.
    if (ld == 0 || (100 * ld <= nw * nibble && kbot - ktop + 1 > imin(nmin, nwmax))) {
      int ns = imin(imin(nsmax, nsr), imax(2, kbot - ktop));  // dlaqr0.f:547-548
      ns = ns - ns % 2;

      if (ndfl % kexsh == 0) {                     // dlaqr0.f:557  exceptional shifts
        ks = kbot - ns + 1;
        for (int i = kbot; i >= imax(ks + 1, ktop + 2); i -= 2) {
          const double ss = ::fabs(H(i, i - 1)) + ::fabs(H(i - 1, i - 2));
          double aa = wilk1 * ss + H(i, i);
          double bb = ss;
          double cc = wilk2 * ss;
          double dd = aa;
          double cs, sn;
          dlanv2(aa, bb, cc, dd, WR(i - 1), WI(i - 1), WR(i), WI(i), cs, sn);
        }
        if (ks == ktop) {                          // dlaqr0.f:569-574
          WR(ks + 1) = H(ks + 1, ks + 1);
          WI(ks + 1) = 0.0;
          WR(ks) = WR(ks + 1);
          WI(ks) = WI(ks + 1);
        }
      } else {
        // dlaqr0.f:583-614  too few shifts from deflation: compute some from
        // the trailing NS x NS block.
        if (kbot - ks + 1 <= ns / 2) {
          ks = kbot - ns + 1;
          kt = n - ns + 1;
          dlacpy('A', ns, ns, ph(ks, ks), ldh, ph(kt, 1), ldh);
          int inf = 0;
          // dlaqr0.f:588-601: DLAQR4 or DLAHQR (dlaqr4.f: DLAHQR)
          Variant::shift_qr(ns, nmin, ph(kt, 1), ldh, wr + (ks - 1), wi + (ks - 1), work, lwork,
                            inf);
          if (inf < 0) {                           // an unported.hpp code
            info = inf;
            return;
          }
          ks = ks + inf;
          if (ks >= kbot) {                        // dlaqr0.f:604-613
            double aa = H(kbot - 1, kbot - 1);
            double cc = H(kbot, kbot - 1);
            double bb = H(kbot - 1, kbot);
            double dd = H(kbot, kbot);
            double cs, sn;
            dlanv2(aa, bb, cc, dd, WR(kbot - 1), WI(kbot - 1), WR(kbot), WI(kbot), cs, sn);
            ks = kbot - 1;
          }
        }

        if (kbot - ks + 1 > ns) {                  // dlaqr0.f:616-643  sort the shifts
          bool sorted = false;
          for (int kk = kbot; kk >= ks + 1; --kk) {
            if (sorted) break;
            sorted = true;
            for (int i = ks; i <= kk - 1; ++i) {
              if (::fabs(WR(i)) + ::fabs(WI(i)) < ::fabs(WR(i + 1)) + ::fabs(WI(i + 1))) {
                sorted = false;
                double swap = WR(i);
                WR(i) = WR(i + 1);
                WR(i + 1) = swap;
                swap = WI(i);
                WI(i) = WI(i + 1);
                WI(i + 1) = swap;
              }
            }
          }
        }

        // dlaqr0.f:651-664  pair the shifts: real shifts and conjugate pairs.
        for (int i = kbot; i >= ks + 2; i -= 2) {
          if (WI(i) != -WI(i - 1)) {
            double swap = WR(i);
            WR(i) = WR(i - 1);
            WR(i - 1) = WR(i - 2);
            WR(i - 2) = swap;
            swap = WI(i);
            WI(i) = WI(i - 1);
            WI(i - 1) = WI(i - 2);
            WI(i - 2) = swap;
          }
        }
      }

      // dlaqr0.f:670-679  two real shifts: use only the better one.
      if (kbot - ks + 1 == 2) {
        if (WI(kbot) == 0.0) {
          if (::fabs(WR(kbot) - H(kbot, kbot)) < ::fabs(WR(kbot - 1) - H(kbot, kbot))) {
            WR(kbot - 1) = WR(kbot);
          } else {
            WR(kbot) = WR(kbot - 1);
          }
        }
      }

      ns = imin(ns, kbot - ks + 1);                // dlaqr0.f:686-688
      ns = ns - ns % 2;
      ks = kbot - ns + 1;

      // dlaqr0.f:701-713  the multishift sweep, scratch below the subdiagonal.
      const int kdu = 2 * ns;
      const int ku = n - kdu + 1;
      const int kwh = kdu + 1;
      nho = (n - kdu + 1 - 4) - (kdu + 1) + 1;
      kwv = kdu + 4;
      nve = n - kdu - kwv + 1;
      dlaqr5(wantt, wantz, kacc22, n, ktop, kbot, ns, wr + (ks - 1), wi + (ks - 1), h, ldh,
             iloz, ihiz, z, ldz, work, 3, ph(ku, 1), ldh, nve, ph(kwv, 1), ldh, nho,
             ph(ku, kwh), ldh);
    }

    // dlaqr0.f:718-722  note progress (or the lack of it).
    if (ld > 0) {
      ndfl = 1;
    } else {
      ndfl = ndfl + 1;
    }
  }

  if (!done) info = kbot;                          // dlaqr0.f:730  iteration limit
  work[0] = static_cast<double>(lwkopt);           // dlaqr0.f:736
}

struct Dlaqr4Variant {
  static LAPACK_CPP_FN int lwork(int n, int ilo, int ihi) { return dlaqr4_lwork(n, ilo, ihi); }
  static LAPACK_CPP_FN void aed(bool wantt, bool wantz, int n, int ktop, int kbot, int nw,
                                double* h, int ldh, int iloz, int ihiz, double* z, int ldz,
                                int& ns, int& nd, double* sr, double* si, double* v, int ldv,
                                int nh, double* t, int ldt, int nv, double* wv, int ldwv,
                                double* work, int lwork, int& unported) {
    dlaqr2(wantt, wantz, n, ktop, kbot, nw, h, ldh, iloz, ihiz, z, ldz, ns, nd, sr, si, v, ldv,
           nh, t, ldt, nv, wv, ldwv, work, lwork, unported);
  }
  static LAPACK_CPP_FN void shift_qr(int ns, int /*nmin*/, double* a, int lda, double* wr,
                                     double* wi, double* /*work*/, int /*lwork*/, int& inf) {
    double zdum = 0.0;
    dlahqr(false, false, ns, 1, ns, a, lda, wr, wi, 1, 1, &zdum, 1, inf);
  }
};

}  // namespace detail

LAPACK_CPP_FN void dlaqr4(bool wantt, bool wantz, int n, int ilo, int ihi, double* h, int ldh,
                          double* wr, double* wi, int iloz, int ihiz, double* z, int ldz,
                          double* work, int lwork, int& info) {
  detail::dlaqr_multishift<detail::Dlaqr4Variant>(wantt, wantz, n, ilo, ihi, h, ldh, wr, wi, iloz,
                                                  ihiz, z, ldz, work, lwork, info);
}

}  // namespace lapack_cpp
