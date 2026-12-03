// The Ehrlich-Aberth DPR1 kernel (cuda/dpr1_eigvals_ea.cuh) against the dense
// DGEEV kernel, on synthetic DPR1 matrices from tests/common/generators.hpp.
//
// For every configuration (band x residue scale x real-pole fraction, several
// n) a batch is generated in both forms (tests/common/dpr1_util.hpp): the real
// block matrix H = A - b c^T / d for the dense kernel, and the explicit-
// conjugate (p, r, D) for the EA kernel. Checks:
//   1. status in {0, 1, 2}; bound == -1 exactly when status != 0; bound >= 0
//      and finite when status == 0 (certificate on); without the certificate
//      status is 0 or 1.
//   2. Every matrix accepted with the certificate: its n roots x_i match the
//      dgeev eigenvalues lambda_j of H as sets (greedy nearest matching) within
//          |x_i - lambda_i| <= bound * |x_i| + 10 n u ||H||_F kappa_i,
//      bound being the proven relative error of the EA roots and the second
//      term the first-order error bound of dgeev (kappa_i = eigenvalue
//      condition number, computed from the DPR1 structure). Any violation is a
//      failure. This is also the numerical check of the mapping between H and
//      sigma: the EA kernel only sees (p, r, D), the dense kernel only H.
//   3. Negative control: the same batch with D replaced by -D must NOT match
//      (at least 90% of its accepted matrices violate the tolerance), so the
//      check above can fail.
//   4. Enough matrices are accepted for the test to mean something.
// Also reported: matrices flagged (status 1 / 2), the largest relative
// difference of accepted roots, how many exceed 1e-8, the convergence-only
// (no certificate) acceptance and its errors.
//
//   test_ea [--n 8,33,80] [--batch 64] [--quick]
// Build: scripts/build.ps1 test_ea (nvcc, --fmad=false for the dense kernel).
#if defined(_MSC_VER) && !defined(__clang__)
#define __attribute__(x)
#endif
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "dgeev_eigvals_batched.cuh"
#include "dpr1_eigvals_driver.cuh"
#include "dpr1_eigvals_ea.cuh"
#include "dpr1_util.hpp"

namespace lcu = lapack_cpp::cuda;
using dpr1u::cplx;

#define CK(call)                                                                              \
  do {                                                                                        \
    cudaError_t e_ = (call);                                                                  \
    if (e_ != cudaSuccess) {                                                                  \
      std::printf("CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, cudaGetErrorString(e_)); \
      std::exit(3);                                                                           \
    }                                                                                         \
  } while (0)

static long g_checks = 0, g_fail = 0;
#define FAILF(...)                                                                     \
  do {                                                                                 \
    ++g_fail;                                                                          \
    if (g_fail <= 40) { std::printf("FAIL " __VA_ARGS__); std::printf("\n"); }         \
  } while (0)

static std::vector<int> parse_list(const char* s) {
  std::vector<int> v;
  while (*s) {
    v.push_back(std::atoi(s));
    while (*s && *s != ',') ++s;
    if (*s == ',') ++s;
  }
  return v;
}

struct EaOut {
  std::vector<cplx> z;
  std::vector<int> status, sweeps;
  std::vector<double> bound;
};

static EaOut run_ea(const dpr1u::Batch& b, const std::vector<double>& D, bool certify) {
  const int n = b.n, B = b.batch;
  const std::size_t cn = static_cast<std::size_t>(n) * B;
  double2 *dp, *dr, *dz;
  double *dD, *dbd;
  int *dst, *dsw;
  CK(cudaMalloc(&dp, cn * sizeof(double2)));
  CK(cudaMalloc(&dr, cn * sizeof(double2)));
  CK(cudaMalloc(&dz, cn * sizeof(double2)));
  CK(cudaMalloc(&dD, B * sizeof(double)));
  CK(cudaMalloc(&dbd, B * sizeof(double)));
  CK(cudaMalloc(&dst, B * sizeof(int)));
  CK(cudaMalloc(&dsw, B * sizeof(int)));
  CK(cudaMemcpy(dp, b.p.data(), cn * sizeof(double2), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dr, b.r.data(), cn * sizeof(double2), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dD, D.data(), B * sizeof(double), cudaMemcpyHostToDevice));
  lcu::ea::Options opt;
  opt.certify = certify;
  opt.threads = (n + 31) / 32 * 32;
  CK(lcu::ea::secular_roots_batched(B, n, dp, dr, dD, dz, dst, dsw, opt, certify ? dbd : nullptr));
  CK(cudaDeviceSynchronize());
  EaOut o;
  o.z.resize(cn);
  o.status.resize(B);
  o.sweeps.resize(B);
  o.bound.assign(B, 0.0);
  CK(cudaMemcpy(o.z.data(), dz, cn * sizeof(double2), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(o.status.data(), dst, B * sizeof(int), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(o.sweeps.data(), dsw, B * sizeof(int), cudaMemcpyDeviceToHost));
  if (certify) CK(cudaMemcpy(o.bound.data(), dbd, B * sizeof(double), cudaMemcpyDeviceToHost));
  cudaFree(dp); cudaFree(dr); cudaFree(dz); cudaFree(dD); cudaFree(dbd); cudaFree(dst); cudaFree(dsw);
  return o;
}

// Per matrix: does the EA root set match the dgeev set within the tolerance?
// Returns the largest violation ratio (<= 1 means inside); *maxrel gets the
// largest |x - lambda| / |lambda|.
static double match_ratio(const dpr1u::Batch& b, int m, const EaOut& ea, const std::vector<cplx>& lam,
                          double bound, double* maxrel) {
  const int n = b.n;
  const std::size_t o = static_cast<std::size_t>(m) * n;
  std::vector<int> perm;
  std::vector<double> dist;
  dpr1u::match_sets(n, &ea.z[o], &lam[o], perm, dist);
  const double u = DBL_EPSILON / 2;
  double worst = 0.0, rel = 0.0;
  for (int i = 0; i < n; ++i) {
    const cplx x = ea.z[o + i], l = lam[o + perm[i]];
    const double kap = dpr1u::eig_cond(n, &b.p[o], &b.bp[o], &b.cp[o], l);
    const double tol = bound * std::abs(x) + 10.0 * n * u * b.hnorm[m] * kap;
    rel = std::max(rel, dist[i] / std::abs(l));
    if (!(tol < HUGE_VAL)) continue;
    worst = std::max(worst, std::isnan(dist[i]) ? HUGE_VAL : dist[i] / std::max(tol, DBL_MIN));
  }
  if (maxrel) *maxrel = rel;
  return worst;
}

int main(int argc, char** argv) {
  std::vector<int> ns = {8, 33, 80};
  int batch = 64;
  bool quick = false;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--n") && i + 1 < argc) ns = parse_list(argv[++i]);
    else if (!std::strcmp(argv[i], "--batch") && i + 1 < argc) batch = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--quick")) quick = true;
    else { std::printf("unknown argument %s\n", argv[i]); return 2; }
  }
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  std::printf("test_ea on %s: n = ", prop.name);
  for (int n : ns) std::printf("%d ", n);
  std::printf(", batch %d per configuration\n", batch);

  // Build flags of the two kernels' translation units (dpr1_eigvals_ea.cuh build_flags, dgeev_eigvals_batched.cuh
  // check_bit_identical_build). The validated build is --fmad=false without the fast-math options: both 0.
  // A build that defines LAPACK_CPP_ALLOW_INEXACT (CMake LAPACK_CPP_BIT_IDENTICAL=OFF) only reports them.
  {
    const int ea_flags = lapack_cpp::cuda::ea::build_flags();
    const int dense = lapack_cpp::cuda::check_bit_identical_build();
    std::printf("EA build flags %d, dense kernel self-test %d (0 = validated build)\n", ea_flags, dense);
    ++g_checks;
    if (ea_flags < 0 || dense < 0) FAILF("build probes did not run (EA %d, dense %d)", ea_flags, dense);
#ifndef LAPACK_CPP_ALLOW_INEXACT
    else if (ea_flags != 0 || dense != 0) FAILF("kernels not built with the validated flags (EA %d, dense %d)", ea_flags, dense);
#endif
  }

  // Rounding intrinsics of the certificate (dpr1_eigvals_ea.cuh rounding_selftest), and the driver's reaction to a
  // device that fails them: nothing certified, every matrix on route 5, eigenvalues those of the dense kernel.
  {
    namespace dd = lapack_cpp::cuda::dpr1;
    const int rs = lcu::ea::rounding_selftest();
    std::printf("rounding self-test: %d mismatching operand pairs (0 = pass); driver state %d\n", rs, dd::rounding_selftest_state());
    ++g_checks;
    if (rs != 0 || dd::rounding_selftest_state() != 0) FAILF("rounding self-test %d, driver state %d", rs, dd::rounding_selftest_state());
    dpr1u::Config c;
    c.band = gen::Band::Lin;
    c.s = 1e-3;
    c.real_frac = 0.25;
    const int n = 16, B = 32;
    const dpr1u::Batch b = dpr1u::make_batch(c, n, B);
    std::vector<double> H = b.H, wr0(static_cast<std::size_t>(n) * B), wi0(wr0), wr1(wr0), wi1(wr0), wr2(wr0), wi2(wr0);
    std::vector<double> bd1(B), bd2(B), rad2(static_cast<std::size_t>(n) * B, 7.0);
    std::vector<int> info0(B), info1(B), info2(B), rt1(B), rt2(B);
    const int r0 = lcu::dgeev_eigvals_batched(B, n, H.data(), n, static_cast<std::ptrdiff_t>(n) * n, wr0.data(), wi0.data(), n, info0.data(), lcu::Options());
    const double* pp = reinterpret_cast<const double*>(b.p.data());
    const double* rr = reinterpret_cast<const double*>(b.r.data());
    const int r1 = dd::dpr1_eigvals_batched(B, n, pp, rr, b.D.data(), b.H.data(), n, static_cast<std::ptrdiff_t>(n) * n, wr1.data(), wi1.data(), n,
                                            info1.data(), rt1.data(), bd1.data());
    dd::rounding_selftest_override(3);
    const int r2 = dd::dpr1_eigvals_batched(B, n, pp, rr, b.D.data(), b.H.data(), n, static_cast<std::ptrdiff_t>(n) * n, wr2.data(), wi2.data(), n,
                                            info2.data(), rt2.data(), bd2.data(), rad2.data());
    dd::rounding_selftest_override(-1);
    long ea_routes = 0, bad = 0;
    for (int m = 0; m < B; ++m) {
      ea_routes += rt1[m] == dd::kRouteEa;
      if (rt2[m] != dd::kRouteNoRounding || bd2[m] != -1.0 || info2[m] != info0[m]) ++bad;
      for (int i = 0; i < n; ++i) {
        const std::size_t k = static_cast<std::size_t>(m) * n + i;
        if (rad2[k] != -1.0 || std::memcmp(&wr2[k], &wr0[k], 8) != 0 || std::memcmp(&wi2[k], &wi0[k], 8) != 0) ++bad;
      }
    }
    std::printf("driver, self-test passing: %ld of %d on the EA route; forced failure: %ld deviations from the dense kernel\n", ea_routes, B, bad);
    ++g_checks;
    if (r0 < 0 || r1 < 0 || r2 < 0) FAILF("driver calls failed (%d %d %d)", r0, r1, r2);
    ++g_checks;
    if (ea_routes == 0) FAILF("no matrix certified with the self-test passing");
    ++g_checks;
    if (bad != 0) FAILF("forced self-test failure: %ld entries not routed to the dense kernel as route 5", bad);
    ++g_checks;
    if (dd::rounding_selftest_state() != 0) FAILF("override not cleared");
  }

  const gen::Band bands[] = {gen::Band::Lin, gen::Band::Log4, gen::Band::Wide7};
  std::vector<double> scales = {1e-6, 1e-3, 1e-1, 1.0};
  std::vector<double> fracs = {0.0, 0.25};
  if (quick) { scales = {1e-3, 1.0}; fracs = {0.0}; }

  long total = 0, accepted = 0, f1 = 0, f2 = 0, over8 = 0, nc_acc = 0, nc_over8 = 0;
  long neg_acc = 0, neg_viol = 0;
  double worst_ratio = 0.0, worst_rel = 0.0;
  std::string worst_name;
  for (int n : ns) {
    for (gen::Band band : bands)
      for (double s : scales)
        for (double rf : fracs) {
          dpr1u::Config c;
          c.band = band;
          c.s = s;
          c.real_frac = rf;
          const dpr1u::Batch b = dpr1u::make_batch(c, n, batch);
          // dense kernel on H
          std::vector<double> H = b.H, wr(static_cast<std::size_t>(n) * batch), wi(wr);
          std::vector<int> info(batch);
          lcu::Options dopt;
          const int rd = lcu::dgeev_eigvals_batched(batch, n, H.data(), n, static_cast<std::ptrdiff_t>(n) * n, wr.data(),
                                                    wi.data(), n, info.data(), dopt);
          if (rd < 0) { FAILF("dense kernel call failed %d", rd); continue; }
          std::vector<cplx> lam(wr.size());
          for (std::size_t i = 0; i < wr.size(); ++i) lam[i] = cplx(wr[i], wi[i]);

          const EaOut ea = run_ea(b, b.D, true);
          const EaOut nc = run_ea(b, b.D, false);
          long acc = 0, s1 = 0, s2 = 0, o8 = 0;
          double cfg_rel = 0.0, cfg_ratio = 0.0;
          for (int m = 0; m < batch; ++m) {
            ++g_checks;
            const int st = ea.status[m];
            const double bd = ea.bound[m];
            if (st < 0 || st > 2) { FAILF("%s n=%d m=%d: status %d", b.name.c_str(), n, m, st); continue; }
            if (st != 0 && bd != -1.0) FAILF("%s n=%d m=%d: status %d with bound %g", b.name.c_str(), n, m, st, bd);
            if (st == 0 && !(bd >= 0.0 && bd < HUGE_VAL)) FAILF("%s n=%d m=%d: accepted with bound %g", b.name.c_str(), n, m, bd);
            if (nc.status[m] != 0 && nc.status[m] != 1) FAILF("%s n=%d m=%d: no-cert status %d", b.name.c_str(), n, m, nc.status[m]);
            if (st == 1) ++s1;
            if (st == 2) ++s2;
            if (info[m] != 0) continue;  // dense kernel did not converge: nothing to compare with
            if (st == 0) {
              ++acc;
              double rel = 0.0;
              const double ratio = match_ratio(b, m, ea, lam, bd, &rel);
              ++g_checks;
              if (!(ratio <= 1.0))
                FAILF("%s n=%d m=%d: EA roots outside bound + dgeev tolerance (ratio %.3g, max rel %.3g, bound %.3g)",
                      b.name.c_str(), n, m, ratio, rel, bd);
              cfg_ratio = std::max(cfg_ratio, ratio);
              cfg_rel = std::max(cfg_rel, rel);
              if (rel > 1e-8) ++o8;
            }
            if (nc.status[m] == 0) {
              ++nc_acc;
              double rel = 0.0;
              match_ratio(b, m, nc, lam, 0.0, &rel);
              if (rel > 1e-8) ++nc_over8;
            }
          }
          std::printf("  n=%2d %-28s accepted %3ld/%d (status1 %3ld, status2 %3ld) max rel %.2e (>1e-8: %ld) worst ratio %.2g\n", n,
                      b.name.c_str(), acc, batch, s1, s2, cfg_rel, o8, cfg_ratio);
          total += batch; accepted += acc; f1 += s1; f2 += s2; over8 += o8;
          if (cfg_ratio > worst_ratio) { worst_ratio = cfg_ratio; worst_name = b.name; }
          worst_rel = std::max(worst_rel, cfg_rel);

          // negative control on the first configuration of each n with many accepted matrices
          if (band == gen::Band::Lin && s == 1.0 && rf == 0.0) {
            std::vector<double> negD = b.D;
            for (double& x : negD) x = -x;
            const EaOut ng = run_ea(b, negD, true);
            for (int m = 0; m < batch; ++m) {
              if (ng.status[m] != 0 || info[m] != 0) continue;
              ++neg_acc;
              if (match_ratio(b, m, ng, lam, ng.bound[m], nullptr) > 1.0) ++neg_viol;
            }
          }
        }
  }
  std::printf("total %ld matrices: %ld accepted by EA + certificate, %ld status 1, %ld status 2\n", total, accepted, f1, f2);
  std::printf("accepted: worst |x - lambda| / |lambda| = %.2e, %ld matrices above 1e-8; worst tolerance ratio %.3g (%s)\n",
              worst_rel, over8, worst_ratio, worst_name.c_str());
  std::printf("convergence test only (no certificate): %ld accepted, %ld of them above 1e-8\n", nc_acc, nc_over8);
  std::printf("negative control (D -> -D): %ld accepted, %ld violate the tolerance\n", neg_acc, neg_viol);
  ++g_checks;
  if (neg_acc == 0 || neg_viol < 0.9 * neg_acc) FAILF("negative control: only %ld of %ld sign-flipped matrices mismatch", neg_viol, neg_acc);
  ++g_checks;
  if (accepted < total / 4) FAILF("only %ld of %ld matrices accepted", accepted, total);
  std::printf("test_ea: %ld checks, %ld failures -> %s\n", g_checks, g_fail, g_fail == 0 ? "PASS" : "FAIL");
  return g_fail == 0 ? 0 : 1;
}
