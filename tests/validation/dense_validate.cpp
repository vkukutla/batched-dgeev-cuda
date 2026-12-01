// Dense-path validation driver: runs the CPU core
// (lapack_cpp::dgeev_eigvals) and the reference LAPACK 3.12 Fortran on every
// matrix of one or more binary matrix files and records
//   * bit identity of the port with the Fortran DGEBAL -> DGEHD2 -> DLAHQR
//     pipeline (all n) and with reference DGEEV('N','N') (n <= 75),
//   * the size of the difference to reference DGEEV for n > 75 (matched),
//   * LAPACK-style test ratios (DCHKHS tests 1-4 and a DDRVEV-style test 5),
//     each scaled by n*ulp, for the DGEHD2/DORGHR/DLAHQR chain the port ports,
//   * the eigenvalues themselves, written to PREFIX/<file>.eig for the Python
//     analysis (scripts/dense_validation_analysis.py): backward error eta,
//     forward error against kappa*u*||A||, high-precision references.
//
// Input file format (bench/cpu_ref_bench.cpp): int32 n, int32 count, then
// count*n*n float64, column major, lda = n.
//
// .eig file: for every matrix, int32 info_port, int32 info_dgeev, then
// wr_port[n], wi_port[n], wr_dgeev[n], wi_dgeev[n] (float64).
//
// Build (tests/validation/Makefile, or by hand):
//   g++ -std=c++17 -O2 -ffp-contract=off -D__USE_MINGW_ANSI_STDIO=1 -Iinclude -Itests/common -Ibench \
//       tests/validation/dense_validate.cpp $LAPACK_REF_DIR/lib/liblapack.a $LAPACK_REF_DIR/lib/libblas.a -lgfortran
// Run:   dense_validate OUTDIR file1.bin [file2.bin ...]
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "compare.hpp"
#include "fortran_ref.hpp"

extern "C" {
void dorghr_(const int* n, const int* ilo, const int* ihi, double* a, const int* lda, const double* tau,
             double* work, const int* lwork, int* info);
}

namespace {

// C = A * B (n x n, column major), plain loops, no FMA contraction needed: only used for residual norms.
void matmul(int n, const double* A, bool tA, const double* B, bool tB, double* C) {
  std::fill(C, C + static_cast<size_t>(n) * n, 0.0);
  for (int j = 0; j < n; ++j)
    for (int k = 0; k < n; ++k) {
      const double b = tB ? B[j + static_cast<size_t>(k) * n] : B[k + static_cast<size_t>(j) * n];
      if (b == 0.0) continue;
      for (int i = 0; i < n; ++i) {
        const double a = tA ? A[k + static_cast<size_t>(i) * n] : A[i + static_cast<size_t>(k) * n];
        C[i + static_cast<size_t>(j) * n] += a * b;
      }
    }
}

double norm1(int n, const double* A) {
  double w = 0.0;
  return fref::dlange('1', n, n, A, n, &w);
}

// || X - Y ||_1
double diff1(int n, const double* X, const double* Y) {
  std::vector<double> d(static_cast<size_t>(n) * n);
  for (size_t i = 0; i < d.size(); ++i) d[i] = X[i] - Y[i];
  return norm1(n, d.data());
}

struct Ratios {
  double r1 = 0, r2 = 0, r3 = 0, r4 = 0;  // DCHKHS 1-4 (A - Q H Q', I - Q Q', A - Z T Z', I - Z Z')
  int eq5 = 0;                            // DDRVEV test 5: eigenvalues with/without Schur vectors bit equal
  int ok = 1;
};

// DCHKHS-style ratios on the unbalanced matrix with ILO = 1, IHI = N, after DGEEV's range scaling
// (a_scaled, so that type 18 is not measured in the subnormal range, where the ulp-relative ratio is meaningless).
Ratios lapack_ratios(int n, const double* A, const double* wr_novec, const double* wi_novec) {
  Ratios R;
  const double ulp = fref::dlamch('P');
  const double unfl = fref::dlamch('S');
  const size_t nn = static_cast<size_t>(n) * n;
  std::vector<double> H(A, A + nn), tau(n), work(static_cast<size_t>(n) + 1);
  int info = 0;
  if (n < 2) return R;
  fref::dgehd2(n, 1, n, H.data(), n, tau.data(), work.data(), info);
  std::vector<double> Q(H);
  int lwork = n;
  std::vector<double> w2(static_cast<size_t>(n));
  const int one = 1;
  dorghr_(&n, &one, &n, Q.data(), &n, tau.data(), w2.data(), &lwork, &info);
  for (int j = 0; j < n; ++j)
    for (int i = j + 2; i < n; ++i) H[i + static_cast<size_t>(j) * n] = 0.0;
  std::vector<double> t1(nn), t2(nn), I(nn, 0.0);
  for (int i = 0; i < n; ++i) I[i + static_cast<size_t>(i) * n] = 1.0;
  const double an = std::max(norm1(n, A), unfl);
  matmul(n, Q.data(), false, H.data(), false, t1.data());
  matmul(n, t1.data(), false, Q.data(), true, t2.data());
  R.r1 = diff1(n, A, t2.data()) / (an * n * ulp);
  matmul(n, Q.data(), false, Q.data(), true, t1.data());
  R.r2 = diff1(n, I.data(), t1.data()) / (n * ulp);
  // Schur form
  std::vector<double> T(H), Z(Q), wr(n), wi(n);
  fref::dlahqr(true, true, n, 1, n, T.data(), n, wr.data(), wi.data(), 1, n, Z.data(), n, info);
  if (info != 0) { R.ok = 0; return R; }
  for (int j = 0; j < n; ++j)
    for (int i = j + 2; i < n; ++i) T[i + static_cast<size_t>(j) * n] = 0.0;
  matmul(n, Z.data(), false, T.data(), false, t1.data());
  matmul(n, t1.data(), false, Z.data(), true, t2.data());
  R.r3 = diff1(n, A, t2.data()) / (an * n * ulp);
  matmul(n, Z.data(), false, Z.data(), true, t1.data());
  R.r4 = diff1(n, I.data(), t1.data()) / (n * ulp);
  // DDRVEV test 5 analogue: DLAHQR(wantt, wantz) eigenvalues vs DLAHQR(no vectors) on the same Hessenberg matrix
  {
    std::vector<double> H2(H), wr2(n), wi2(n);
    double zd = 0;
    fref::dlahqr(false, false, n, 1, n, H2.data(), n, wr2.data(), wi2.data(), 1, n, &zd, 1, info);
    R.eq5 = info == 0 && std::memcmp(wr.data(), wr2.data(), n * sizeof(double)) == 0 &&
            std::memcmp(wi.data(), wi2.data(), n * sizeof(double)) == 0;
  }
  (void)wr_novec; (void)wi_novec;
  return R;
}

bool bits_equal(const double* a, const double* b, int n) { return std::memcmp(a, b, sizeof(double) * n) == 0; }

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: dense_validate OUTDIR file.bin [file.bin ...]\n");
    return 2;
  }
  const std::string outdir = argv[1];
  const std::string csvpath = outdir + "/dense_validate_summary.csv";
  bool fresh = true;
  if (std::FILE* probe = std::fopen(csvpath.c_str(), "r")) { std::fclose(probe); fresh = false; }
  std::FILE* csv = std::fopen(csvpath.c_str(), "a");
  if (!csv) { std::perror(csvpath.c_str()); return 2; }
  if (fresh)
    std::fprintf(csv, "file,n,index,info_port,info_dgeev,bit_eq_pipeline,bit_eq_dgeev,max_abs_diff_dgeev,"
                      "max_rel_diff_dgeev,r1_hess,r2_orth,r3_schur,r4_orth,r5_eq,ratios_ok\n");
  long total = 0, pipe_eq = 0, dge_eq = 0, dge_cnt = 0;
  double worst_ratio = 0;
  for (int fi = 2; fi < argc; ++fi) {
    std::FILE* f = std::fopen(argv[fi], "rb");
    if (!f) { std::perror(argv[fi]); return 2; }
    int hdr[2];
    if (std::fread(hdr, sizeof(int), 2, f) != 2) return 2;
    const int n = hdr[0], count = hdr[1];
    const size_t nn = static_cast<size_t>(n) * n;
    std::vector<double> A(nn * count);
    if (std::fread(A.data(), sizeof(double), A.size(), f) != A.size()) return 2;
    std::fclose(f);
    std::string base = argv[fi];
    base = base.substr(base.find_last_of("/\\") + 1);
    base = base.substr(0, base.rfind('.'));
    std::FILE* eig = std::fopen((outdir + "/" + base + ".eig").c_str(), "wb");
    for (int m = 0; m < count; ++m) {
      const double* a = A.data() + nn * m;
      // port
      std::vector<double> w(nn), wr(n), wi(n), work(lapack_cpp::dgeev_eigvals_workspace(n));
      std::copy(a, a + nn, w.begin());
      const int info_port = lapack_cpp::dgeev_eigvals(n, w.data(), n, wr.data(), wi.data(), work.data());
      // Fortran pipeline DGEBAL -> DGEHD2 -> DLAHQR
      cmp::Stages st;
      cmp::pipeline_reference(n, a, n, st);
      const bool eq_pipe = info_port == st.info && bits_equal(wr.data(), st.wr.data(), n) &&
                           bits_equal(wi.data(), st.wi.data(), n);
      // reference DGEEV
      std::vector<double> rwr, rwi;
      const int info_dge = cmp::dgeev_reference(n, a, n, rwr, rwi);
      const bool eq_dge = info_port == info_dge && bits_equal(wr.data(), rwr.data(), n) &&
                          bits_equal(wi.data(), rwi.data(), n);
      double mabs = 0, mrel = 0;
      if (info_port == 0 && info_dge == 0) {
        std::vector<int> perm;
        std::vector<double> dist;
        cmp::match_eigenvalues(n, wr.data(), wi.data(), rwr.data(), rwi.data(), perm, dist);
        for (int i = 0; i < n; ++i) {
          mabs = std::max(mabs, dist[i]);
          const double mag = std::hypot(rwr[perm[i]], rwi[perm[i]]);
          mrel = std::max(mrel, mag > 0 ? dist[i] / mag : dist[i]);
        }
      }
      const Ratios R = lapack_ratios(n, st.a_scaled.data(), wr.data(), wi.data());
      std::fprintf(csv, "%s,%d,%d,%d,%d,%d,%d,%.3e,%.3e,%.3e,%.3e,%.3e,%.3e,%d,%d\n", base.c_str(), n, m, info_port,
                   info_dge, (int)eq_pipe, (int)eq_dge, mabs, mrel, R.r1, R.r2, R.r3, R.r4, R.eq5, R.ok);
      ++total;
      pipe_eq += eq_pipe;
      if (n <= 75) { ++dge_cnt; dge_eq += eq_dge; }
      worst_ratio = std::max({worst_ratio, R.r1, R.r2, R.r3, R.r4});
      std::fwrite(&info_port, sizeof(int), 1, eig);
      std::fwrite(&info_dge, sizeof(int), 1, eig);
      std::fwrite(wr.data(), sizeof(double), n, eig);
      std::fwrite(wi.data(), sizeof(double), n, eig);
      std::vector<double> dr(rwr), di(rwi);
      dr.resize(n); di.resize(n);
      std::fwrite(dr.data(), sizeof(double), n, eig);
      std::fwrite(di.data(), sizeof(double), n, eig);
    }
    std::fclose(eig);
    std::printf("%s: n=%d, %d matrices done\n", base.c_str(), n, count);
    std::fflush(stdout);
  }
  std::fclose(csv);
  std::printf("TOTAL %ld matrices; port == Fortran DGEBAL/DGEHD2/DLAHQR pipeline bit for bit: %ld; "
              "port == DGEEV bit for bit (n<=75): %ld of %ld; worst DCHKHS ratio (1-4) %.3g\n",
              total, pipe_eq, dge_eq, dge_cnt, worst_ratio);
  return pipe_eq == total ? 0 : 1;
}
