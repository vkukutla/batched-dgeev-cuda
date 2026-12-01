#pragma once
// Reference LAPACK 3.12 (Fortran, built outside the repo) as seen from C++.
//
// Calling convention (porting note 15): every argument is a pointer,
// LOGICAL is `int`, and every CHARACTER argument adds a hidden trailing
// `size_t` length (always 1 here). The `fref::` wrappers below take values
// so tests read naturally; they are thin and add no logic.
//
// Link line (tests/Makefile):
//   $(LAPACK_REF_DIR)/lib/liblapack.a $(LAPACK_REF_DIR)/lib/libblas.a -lgfortran
// Never link this together with another library that exports dgeev_ (porting note 16).
//
// This header must be included from exactly ONE translation unit per test
// binary, because it defines xerbla_ (porting note 18).
#include <cstddef>
#include <cstring>

extern "C" {
double dnrm2_(const int* n, const double* x, const int* incx);
int idamax_(const int* n, const double* x, const int* incx);
void dscal_(const int* n, const double* da, double* x, const int* incx);
void dswap_(const int* n, double* x, const int* incx, double* y, const int* incy);
void dcopy_(const int* n, const double* x, const int* incx, double* y, const int* incy);
void daxpy_(const int* n, const double* da, const double* x, const int* incx, double* y,
            const int* incy);
void drot_(const int* n, double* x, const int* incx, double* y, const int* incy,
           const double* c, const double* s);
void dgemv_(const char* trans, const int* m, const int* n, const double* alpha,
            const double* a, const int* lda, const double* x, const int* incx,
            const double* beta, double* y, const int* incy, size_t trans_len);
void dger_(const int* m, const int* n, const double* alpha, const double* x,
           const int* incx, const double* y, const int* incy, double* a, const int* lda);
double dlapy2_(const double* x, const double* y);
void dlarfg_(const int* n, double* alpha, double* x, const int* incx, double* tau);
void dlarf1f_(const char* side, const int* m, const int* n, const double* v,
              const int* incv, const double* tau, double* c, const int* ldc,
              double* work, size_t side_len);
int iladlc_(const int* m, const int* n, const double* a, const int* lda);
int iladlr_(const int* m, const int* n, const double* a, const int* lda);
void dgehd2_(const int* n, const int* ilo, const int* ihi, double* a, const int* lda,
             double* tau, double* work, int* info);
void dgehrd_(const int* n, const int* ilo, const int* ihi, double* a, const int* lda,
             double* tau, double* work, const int* lwork, int* info);
void dgebal_(const char* job, const int* n, double* a, const int* lda, int* ilo,
             int* ihi, double* scale, int* info, size_t job_len);
void dlanv2_(double* a, double* b, double* c, double* d, double* rt1r, double* rt1i,
             double* rt2r, double* rt2i, double* cs, double* sn);
void dlahqr_(const int* wantt, const int* wantz, const int* n, const int* ilo,
             const int* ihi, double* h, const int* ldh, double* wr, double* wi,
             const int* iloz, const int* ihiz, double* z, const int* ldz, int* info);
double dlange_(const char* norm, const int* m, const int* n, const double* a,
               const int* lda, double* work, size_t norm_len);
void dlascl_(const char* type, const int* kl, const int* ku, const double* cfrom,
             const double* cto, const int* m, const int* n, double* a, const int* lda,
             int* info, size_t type_len);
void dhseqr_(const char* job, const char* compz, const int* n, const int* ilo,
             const int* ihi, double* h, const int* ldh, double* wr, double* wi,
             double* z, const int* ldz, double* work, const int* lwork, int* info,
             size_t job_len, size_t compz_len);
void dgeev_(const char* jobvl, const char* jobvr, const int* n, double* a,
            const int* lda, double* wr, double* wi, double* vl, const int* ldvl,
            double* vr, const int* ldvr, double* work, const int* lwork, int* info,
            size_t jobvl_len, size_t jobvr_len);
void dgeevx_(const char* balanc, const char* jobvl, const char* jobvr, const char* sense,
             const int* n, double* a, const int* lda, double* wr, double* wi,
             double* vl, const int* ldvl, double* vr, const int* ldvr, int* ilo,
             int* ihi, double* scale, double* abnrm, double* rconde, double* rcondv,
             double* work, const int* lwork, int* iwork, int* info, size_t balanc_len,
             size_t jobvl_len, size_t jobvr_len, size_t sense_len);
double dlamch_(const char* cmach, size_t cmach_len);

// A non-stopping XERBLA (porting note 18). Reference XERBLA prints and STOPs, which
// would kill the test binary on NaN input or a bad argument. Because this
// object defines xerbla_, the linker never pulls xerbla.o from the archive.
// It records the routine name and argument number for the test to inspect.
void xerbla_(const char* srname, const int* info, size_t srname_len);
}

namespace fref {

// What the last xerbla_ call recorded; `count` is the number of calls since
// reset_xerbla().
struct XerblaRecord {
  char name[8];
  int info;
  int count;
};
inline XerblaRecord g_xerbla = {{0}, 0, 0};
inline void reset_xerbla() { g_xerbla = XerblaRecord{{0}, 0, 0}; }

inline double dnrm2(int n, const double* x, int incx) { return dnrm2_(&n, x, &incx); }
inline int idamax(int n, const double* x, int incx) { return idamax_(&n, x, &incx); }
inline void dscal(int n, double da, double* x, int incx) { dscal_(&n, &da, x, &incx); }
inline void dswap(int n, double* x, int incx, double* y, int incy) {
  dswap_(&n, x, &incx, y, &incy);
}
inline void dcopy(int n, const double* x, int incx, double* y, int incy) {
  dcopy_(&n, x, &incx, y, &incy);
}
inline void daxpy(int n, double da, const double* x, int incx, double* y, int incy) {
  daxpy_(&n, &da, x, &incx, y, &incy);
}
inline void drot(int n, double* x, int incx, double* y, int incy, double c, double s) {
  drot_(&n, x, &incx, y, &incy, &c, &s);
}
inline void dgemv(char trans, int m, int n, double alpha, const double* a, int lda,
                  const double* x, int incx, double beta, double* y, int incy) {
  dgemv_(&trans, &m, &n, &alpha, a, &lda, x, &incx, &beta, y, &incy, 1);
}
inline void dger(int m, int n, double alpha, const double* x, int incx, const double* y,
                 int incy, double* a, int lda) {
  dger_(&m, &n, &alpha, x, &incx, y, &incy, a, &lda);
}
inline double dlapy2(double x, double y) { return dlapy2_(&x, &y); }
inline void dlarfg(int n, double& alpha, double* x, int incx, double& tau) {
  dlarfg_(&n, &alpha, x, &incx, &tau);
}
inline void dlarf1f(char side, int m, int n, const double* v, int incv, double tau,
                    double* c, int ldc, double* work) {
  dlarf1f_(&side, &m, &n, v, &incv, &tau, c, &ldc, work, 1);
}
inline int iladlc(int m, int n, const double* a, int lda) {
  return iladlc_(&m, &n, a, &lda);
}
inline int iladlr(int m, int n, const double* a, int lda) {
  return iladlr_(&m, &n, a, &lda);
}
inline void dgehd2(int n, int ilo, int ihi, double* a, int lda, double* tau,
                   double* work, int& info) {
  dgehd2_(&n, &ilo, &ihi, a, &lda, tau, work, &info);
}
inline void dgehrd(int n, int ilo, int ihi, double* a, int lda, double* tau,
                   double* work, int lwork, int& info) {
  dgehrd_(&n, &ilo, &ihi, a, &lda, tau, work, &lwork, &info);
}
inline void dgebal(char job, int n, double* a, int lda, int& ilo, int& ihi,
                   double* scale, int& info) {
  dgebal_(&job, &n, a, &lda, &ilo, &ihi, scale, &info, 1);
}
inline void dlanv2(double& a, double& b, double& c, double& d, double& rt1r,
                   double& rt1i, double& rt2r, double& rt2i, double& cs, double& sn) {
  dlanv2_(&a, &b, &c, &d, &rt1r, &rt1i, &rt2r, &rt2i, &cs, &sn);
}
inline void dlahqr(bool wantt, bool wantz, int n, int ilo, int ihi, double* h, int ldh,
                   double* wr, double* wi, int iloz, int ihiz, double* z, int ldz,
                   int& info) {
  const int wt = wantt ? 1 : 0, wz = wantz ? 1 : 0;
  dlahqr_(&wt, &wz, &n, &ilo, &ihi, h, &ldh, wr, wi, &iloz, &ihiz, z, &ldz, &info);
}
inline double dlange(char norm, int m, int n, const double* a, int lda, double* work) {
  return dlange_(&norm, &m, &n, a, &lda, work, 1);
}
inline void dlascl(char type, int kl, int ku, double cfrom, double cto, int m, int n,
                   double* a, int lda, int& info) {
  dlascl_(&type, &kl, &ku, &cfrom, &cto, &m, &n, a, &lda, &info, 1);
}
inline void dhseqr(char job, char compz, int n, int ilo, int ihi, double* h, int ldh,
                   double* wr, double* wi, double* z, int ldz, double* work, int lwork,
                   int& info) {
  dhseqr_(&job, &compz, &n, &ilo, &ihi, h, &ldh, wr, wi, z, &ldz, work, &lwork, &info,
          1, 1);
}
inline void dgeev(char jobvl, char jobvr, int n, double* a, int lda, double* wr,
                  double* wi, double* vl, int ldvl, double* vr, int ldvr, double* work,
                  int lwork, int& info) {
  dgeev_(&jobvl, &jobvr, &n, a, &lda, wr, wi, vl, &ldvl, vr, &ldvr, work, &lwork, &info,
         1, 1);
}
inline void dgeevx(char balanc, char jobvl, char jobvr, char sense, int n, double* a,
                   int lda, double* wr, double* wi, double* vl, int ldvl, double* vr,
                   int ldvr, int& ilo, int& ihi, double* scale, double& abnrm,
                   double* rconde, double* rcondv, double* work, int lwork, int* iwork,
                   int& info) {
  dgeevx_(&balanc, &jobvl, &jobvr, &sense, &n, a, &lda, wr, wi, vl, &ldvl, vr, &ldvr,
          &ilo, &ihi, scale, &abnrm, rconde, rcondv, work, &lwork, iwork, &info, 1, 1,
          1, 1);
}
inline double dlamch(char cmach) { return dlamch_(&cmach, 1); }

}  // namespace fref

// Defined (not inline) so the symbol is emitted and wins over liblapack.a.
extern "C" void xerbla_(const char* srname, const int* info, size_t srname_len) {
  // XERBLA's SRNAME is blank-padded, not NUL-terminated; keep up to 6 chars.
  fref::g_xerbla = fref::XerblaRecord{{0}, 0, fref::g_xerbla.count + 1};
  size_t len = srname_len < 6 ? srname_len : 6;
  std::memcpy(fref::g_xerbla.name, srname, len);
  for (size_t i = len; i > 0 && fref::g_xerbla.name[i - 1] == ' '; --i) {
    fref::g_xerbla.name[i - 1] = '\0';
  }
  fref::g_xerbla.info = *info;
}
