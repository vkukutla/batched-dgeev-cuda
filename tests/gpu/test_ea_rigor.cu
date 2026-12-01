// Adversarial tests of the Ehrlich-Aberth kernel's rigorous certificate, its conjugate-symmetric output, and the
// EA -> dense driver (cuda/dpr1_eigvals_ea.cuh, cuda/dpr1_eigvals_driver.cuh).
//
// Instances (tests/common/ea_adversarial.hpp): near-multiple zeros, coalescing real/complex pairs, small d~
// (down to 1e-4), heavy-tailed residues, zeros near 0, clustered poles (MPSolve style), all-real zeros,
// repeated poles. For every instance the dense kernel (on the equivalent real matrix H) is the independent
// reference. Checks:
//  1. status in {0,1,2}; radius / bound / berr are -1 exactly when status != 0 and finite, positive otherwise.
//  2. Accepted output is exactly DGEEV-structured: real zeros wi == +0, a complex pair = two consecutive
//     entries with bit-identical real parts and exactly opposite imaginary parts, positive first.
//  3. INCLUSION: every certified x_i lies within R_i + (10 n u ||H||_F kappa_i) of the dense eigenvalue it
//     matches (dgeev's own first-order error bound added). A violation means a false certificate.
//  4. radius_i <= bound * |x_i| (up to rounding).
//  5. Certificate on perturbed outputs (secular_certify_batched): relative perturbations 1e-13 .. 1e-4 of the
//     computed zeros (conjugate-symmetric), and a perturbed problem (r -> r (1 + 1e-6), D -> -D). Every
//     CERTIFIED perturbed set must still satisfy (3); the certificate must REJECT (status 2) a large share of
//     the large perturbations, i.e. status 2 is demonstrably exercised and the certificate is not vacuous.
//  6. Driver: accepted matrices are bit-identical to the raw EA kernel; matrices routed to the dense kernel are
//     bit-identical to the dense kernel on H, both with H supplied and with H built by the library.
//  7. Edge cases: D == 0 rejected also without certify; non-finite input; |D| < d_tol routed to dense.
//
//   test_ea_rigor [--n 16,33,80] [--seeds 8] [--dump FILE] [--quick]
// Build: scripts/build_ea_rigor.ps1 test_ea_rigor (nvcc, --fmad=false).
#if defined(_MSC_VER) && !defined(__clang__)
#define __attribute__(x)
#endif
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "dgeev_eigvals_batched.cuh"
#include "dpr1_eigvals_driver.cuh"
#include "dpr1_eigvals_ea.cuh"
#include "dpr1_util.hpp"
#include "ea_adversarial.hpp"

namespace lcu = lapack_cpp::cuda;
using eaadv::cplx;
using eaadv::Inst;

#define CK(call)                                                                                       \
  do {                                                                                                 \
    cudaError_t e_ = (call);                                                                           \
    if (e_ != cudaSuccess) {                                                                           \
      std::printf("CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, cudaGetErrorString(e_)); \
      std::exit(3);                                                                                    \
    }                                                                                                  \
  } while (0)

static long g_checks = 0, g_fail = 0;
#define FAILF(...)                                                                     \
  do {                                                                                 \
    ++g_fail;                                                                          \
    if (g_fail <= 60) { std::printf("FAIL " __VA_ARGS__); std::printf("\n"); }         \
  } while (0)
#define REQ(cond, ...) do { ++g_checks; if (!(cond)) FAILF(__VA_ARGS__); } while (0)

struct Pack {
  int n = 0, B = 0;
  std::vector<cplx> p, r;
  std::vector<double> D;
};

static Pack pack(const std::vector<Inst>& v) {
  Pack k;
  k.n = v[0].n;
  k.B = static_cast<int>(v.size());
  for (const Inst& I : v) {
    k.p.insert(k.p.end(), I.p.begin(), I.p.end());
    k.r.insert(k.r.end(), I.r.begin(), I.r.end());
    k.D.push_back(I.D);
  }
  return k;
}

struct Res {
  std::vector<double> wr, wi, R, bound, berr;
  std::vector<int> st, sweeps;
};

struct DevBuf {
  double2 *p = nullptr, *r = nullptr, *z = nullptr, *zin = nullptr;
  double *D = nullptr, *wr = nullptr, *wi = nullptr, *bound = nullptr, *radius = nullptr, *berr = nullptr;
  int *st = nullptr, *sw = nullptr;
  void alloc(int n, int B) {
    const size_t cn = static_cast<size_t>(n) * B;
    CK(cudaMalloc(&p, cn * sizeof(double2))); CK(cudaMalloc(&r, cn * sizeof(double2)));
    CK(cudaMalloc(&z, cn * sizeof(double2))); CK(cudaMalloc(&zin, cn * sizeof(double2)));
    CK(cudaMalloc(&D, B * sizeof(double))); CK(cudaMalloc(&bound, B * sizeof(double)));
    CK(cudaMalloc(&berr, B * sizeof(double))); CK(cudaMalloc(&radius, cn * sizeof(double)));
    CK(cudaMalloc(&wr, cn * sizeof(double))); CK(cudaMalloc(&wi, cn * sizeof(double)));
    CK(cudaMalloc(&st, B * sizeof(int))); CK(cudaMalloc(&sw, B * sizeof(int)));
  }
  void release() {
    for (void* q : {(void*)p, (void*)r, (void*)z, (void*)zin, (void*)D, (void*)wr, (void*)wi, (void*)bound,
                    (void*)radius, (void*)berr, (void*)st, (void*)sw})
      cudaFree(q);
  }
};

// Runs the EA kernel (or, with zin, the certificate alone) on a pack.
static Res run_ea(const Pack& k, const lcu::ea::Options& opt, const std::vector<cplx>* zin = nullptr) {
  DevBuf d;
  d.alloc(k.n, k.B);
  const size_t cn = static_cast<size_t>(k.n) * k.B;
  CK(cudaMemcpy(d.p, k.p.data(), cn * sizeof(double2), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d.r, k.r.data(), cn * sizeof(double2), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d.D, k.D.data(), k.B * sizeof(double), cudaMemcpyHostToDevice));
  lcu::ea::Options o = opt;
  o.threads = (k.n + 31) / 32 * 32;
  lcu::ea::Outputs out;
  out.z = d.z; out.wr = d.wr; out.wi = d.wi; out.status = d.st; out.sweeps = d.sw;
  out.bound = d.bound; out.radius = d.radius; out.berr = d.berr;
  if (zin) {
    CK(cudaMemcpy(d.zin, zin->data(), cn * sizeof(double2), cudaMemcpyHostToDevice));
    CK(lcu::ea::secular_certify_batched(k.B, k.n, d.p, d.r, d.D, d.zin, out, o));
  } else {
    CK(lcu::ea::secular_zeros_batched(k.B, k.n, d.p, d.r, d.D, out, o));
  }
  CK(cudaDeviceSynchronize());
  Res R;
  R.wr.resize(cn); R.wi.resize(cn); R.R.resize(cn); R.bound.resize(k.B); R.berr.resize(k.B);
  R.st.resize(k.B); R.sweeps.resize(k.B);
  CK(cudaMemcpy(R.wr.data(), d.wr, cn * sizeof(double), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(R.wi.data(), d.wi, cn * sizeof(double), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(R.R.data(), d.radius, cn * sizeof(double), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(R.bound.data(), d.bound, k.B * sizeof(double), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(R.berr.data(), d.berr, k.B * sizeof(double), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(R.st.data(), d.st, k.B * sizeof(int), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(R.sweeps.data(), d.sw, k.B * sizeof(int), cudaMemcpyDeviceToHost));
  d.release();
  return R;
}

// Inclusion check: worst ratio dist / (R + dense bound) over the zeros of instance I (<= 1 passes).
static double incl_ratio(const Inst& I, const cplx* x, const double* R, const cplx* lam) {
  const int n = I.n;
  std::vector<int> perm;
  std::vector<double> dist;
  dpr1u::match_sets(n, x, lam, perm, dist);
  const double u = DBL_EPSILON / 2;
  double worst = 0.0;
  for (int i = 0; i < n; ++i) {
    const cplx l = lam[perm[i]];
    const double kap = dpr1u::eig_cond(n, I.p.data(), I.bp.data(), I.cp.data(), l);
    const double tol = R[i] + 10.0 * n * u * I.hnorm * kap;
    if (!(tol < HUGE_VAL)) continue;
    worst = std::max(worst, std::isnan(dist[i]) ? HUGE_VAL : dist[i] / std::max(tol, DBL_MIN));
  }
  return worst;
}

static bool structure_ok(int n, const double* wr, const double* wi) {
  for (int k = 0; k < n;) {
    if (wi[k] == 0.0) {
      if (std::signbit(wi[k])) return false;
      ++k;
    } else {
      if (!(wi[k] > 0.0) || k + 1 >= n) return false;
      if (!(wr[k] == wr[k + 1]) || !(wi[k + 1] == -wi[k])) return false;
      k += 2;
    }
  }
  return true;
}

struct FamStats {
  long cnt = 0, acc = 0, s1 = 0, s2 = 0, real_roots = 0;
  std::vector<double> bounds, berrs, sweeps;
};

static std::vector<Inst> build_instances(int n, int seeds, bool quick) {
  std::vector<Inst> v;
  const std::vector<double> eps_nm = quick ? std::vector<double>{1e-5, 1e-9} : std::vector<double>{1e-3, 1e-5, 1e-7, 1e-9, 1e-11};
  const std::vector<double> eps_co = quick ? std::vector<double>{1e-4, 1e-8} : std::vector<double>{1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12};
  for (int s = 0; s < seeds; ++s) {
    for (int k : {2, 3})
      for (double e : eps_nm) v.push_back(eaadv::make_nearmult(n, k, e, 100 + s));
    for (double e : eps_co)
      for (bool c : {false, true}) v.push_back(eaadv::make_coalesce(n, e, c, 200 + s));
    for (double D : {1.0, 1e-1, 1e-2, 1e-3, 1e-4})
      for (double sc : {1e-2, 1.0}) v.push_back(eaadv::make_smalld(n, D, sc, 0.25, 300 + s));
    for (double rf : {0.0, 0.25}) v.push_back(eaadv::make_heavy(n, rf, 400 + s));
    for (int ex : {8, 11, 14})
      for (bool pr : {false, true}) v.push_back(eaadv::make_zeronear0(n, ex, pr, 500 + s));
    v.push_back(eaadv::make_cluster(n, 4, 1e-3, 600 + s));
    v.push_back(eaadv::make_cluster(n, 4, 1e-6, 600 + s));
    v.push_back(eaadv::make_cluster(n, 8, 1e-4, 600 + s));
    v.push_back(eaadv::make_cluster(n, 8, 1e-8, 600 + s));
    v.push_back(eaadv::make_realspd(n, 700 + s));
    if (s < 2) v.push_back(eaadv::make_dup(n, 800 + s));
  }
  return v;
}

int main(int argc, char** argv) {
  std::vector<int> ns = {16, 33, 80};
  int seeds = 8;
  bool quick = false;
  std::string dump_path;
  int dump_every = 5;
  lcu::ea::Options eo;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--n") && i + 1 < argc) {
      ns.clear();
      for (char* s = argv[++i]; *s;) { ns.push_back(std::atoi(s)); while (*s && *s != ',') ++s; if (*s == ',') ++s; }
    } else if (!std::strcmp(argv[i], "--seeds") && i + 1 < argc) seeds = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--dump") && i + 1 < argc) dump_path = argv[++i];
    else if (!std::strcmp(argv[i], "--dump-every") && i + 1 < argc) dump_every = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--quick")) { quick = true; seeds = 3; }
    else if (!std::strcmp(argv[i], "--max-sweeps") && i + 1 < argc) eo.max_sweeps = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--bw-factor") && i + 1 < argc) eo.bw_factor = std::atof(argv[++i]);
    else if (!std::strcmp(argv[i], "--no-sym")) eo.symmetrize = false;
    else { std::printf("unknown argument %s\n", argv[i]); return 2; }
  }
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("test_ea_rigor on %s\n", prop.name);
  std::FILE* dump = dump_path.empty() ? nullptr : std::fopen(dump_path.c_str(), "w");
  if (dump) std::fprintf(dump, "matrix,family,field,index,re,im\n");
  int dump_id = 0;

  std::map<std::string, FamStats> fam;
  long tot = 0, tot_acc = 0, s2_natural = 0;
  long pert_cert[5] = {0, 0, 0, 0, 0}, pert_rej[5] = {0, 0, 0, 0, 0}, pert_false = 0;
  long ctl_n = 0, ctl_rej = 0, ctl2_n[4] = {0, 0, 0, 0}, ctl2_rej[4] = {0, 0, 0, 0}, ctl2_false[4] = {0, 0, 0, 0};
  long route_cnt[5] = {0, 0, 0, 0, 0};
  double worst_incl = 0.0;
  std::string worst_name;
  const double deltas[5] = {1e-13, 1e-10, 1e-7, 1e-5, 1e-3};

  for (int n : ns) {
    const std::vector<Inst> insts = build_instances(n, seeds, quick);
    const Pack pk = pack(insts);
    const int B = pk.B;
    if (std::getenv("EA_DEBUG")) std::printf("built %d instances\n", B);
    const size_t cn = static_cast<size_t>(n) * B;
    // dense reference on H
    std::vector<double> H(static_cast<size_t>(n) * n * B), wr(cn, 0.0), wi(cn, 0.0);
    for (int m = 0; m < B; ++m) std::copy(insts[m].H.begin(), insts[m].H.end(), H.begin() + static_cast<size_t>(m) * n * n);
    std::vector<int> dinfo(B);
    {
      std::vector<double> Hc = H;
      lcu::Options dopt;
      const int rd = lcu::dgeev_eigvals_batched(B, n, Hc.data(), n, static_cast<std::ptrdiff_t>(n) * n, wr.data(), wi.data(), n,
                                                dinfo.data(), dopt);
      if (rd < 0) { FAILF("dense call failed %d", rd); continue; }
    }
    std::vector<cplx> lam(cn);
    for (size_t i = 0; i < cn; ++i) lam[i] = cplx(wr[i], wi[i]);

    if (std::getenv("EA_DEBUG")) std::printf("dense done\n");
    const Res ea = run_ea(pk, eo);
    if (std::getenv("EA_DEBUG")) std::printf("ea done\n");
    // ---- per-instance checks ----
    std::vector<cplx> x(cn);
    for (size_t i = 0; i < cn; ++i) x[i] = cplx(ea.wr[i], ea.wi[i]);
    for (int m = 0; m < B; ++m) {
      const Inst& I = insts[m];
      FamStats& fs = fam[I.family.substr(0, I.family.find('_'))];
      FamStats& fsd = fam[I.family];  // detailed
      std::vector<FamStats*> fl = {&fs};
      if (&fsd != &fs) fl.push_back(&fsd);
      for (FamStats* f : fl) { ++f->cnt; f->sweeps.push_back(ea.sweeps[m]); }
      ++tot;
      const int st = ea.st[m];
      REQ(st >= 0 && st <= 2, "%s n=%d m=%d: status %d", I.family.c_str(), n, m, st);
      const size_t o = static_cast<size_t>(m) * n;
      if (st == 0) {
        ++tot_acc;
        for (FamStats* f : fl) { ++f->acc; f->bounds.push_back(ea.bound[m]); f->berrs.push_back(ea.berr[m]); }
        REQ(std::isfinite(ea.bound[m]) || std::isinf(ea.bound[m]), "bound nan");
        REQ(!(ea.bound[m] < 0.0), "%s n=%d m=%d: accepted with bound %g", I.family.c_str(), n, m, ea.bound[m]);
        REQ(ea.berr[m] >= 0.0, "%s m=%d: berr %g", I.family.c_str(), m, ea.berr[m]);
        bool rok = true;
        for (int i = 0; i < n; ++i) rok = rok && ea.R[o + i] > 0.0 && std::isfinite(ea.R[o + i]);
        REQ(rok, "%s n=%d m=%d: bad radii", I.family.c_str(), n, m);
        REQ(!eo.symmetrize || structure_ok(n, &ea.wr[o], &ea.wi[o]), "%s n=%d m=%d: output not exactly conjugate structured", I.family.c_str(), n, m);
        for (int i = 0; i < n; ++i) if (ea.wi[o + i] == 0.0) for (FamStats* f : fl) ++f->real_roots;
        // radius vs relative bound (bound rounds up; allow 1e-12 slack)
        bool bok = true;
        for (int i = 0; i < n; ++i) bok = bok && ea.R[o + i] <= ea.bound[m] * std::abs(x[o + i]) * (1 + 1e-12);
        REQ(bok, "%s n=%d m=%d: radius exceeds bound*|x|", I.family.c_str(), n, m);
        if (dinfo[m] == 0) {
          const double q = incl_ratio(I, &x[o], &ea.R[o], &lam[o]);
          ++g_checks;
          if (!(q <= 1.0)) FAILF("%s n=%d m=%d: certified inclusion violated (ratio %.3g, bound %.3g)", I.family.c_str(), n, m, q, ea.bound[m]);
          if (q > worst_incl) { worst_incl = q; worst_name = I.family; }
        }
      } else {
        for (FamStats* f : fl) ++(st == 1 ? f->s1 : f->s2);
        if (st == 2) ++s2_natural;
        REQ(ea.bound[m] == -1.0 && ea.berr[m] == -1.0, "%s m=%d: status %d with bound %g", I.family.c_str(), m, st, ea.bound[m]);
      }
      if (dump && st == 0 && (m % dump_every == 0)) {
        for (int k = 0; k < n; ++k) std::fprintf(dump, "%d,%s,p,%d,%.17g,%.17g\n", dump_id, I.family.c_str(), k, I.p[k].real(), I.p[k].imag());
        for (int k = 0; k < n; ++k) std::fprintf(dump, "%d,%s,r,%d,%.17g,%.17g\n", dump_id, I.family.c_str(), k, I.r[k].real(), I.r[k].imag());
        std::fprintf(dump, "%d,%s,D,0,%.17g,0\n", dump_id, I.family.c_str(), I.D);
        for (int k = 0; k < n; ++k) std::fprintf(dump, "%d,%s,x,%d,%.17g,%.17g\n", dump_id, I.family.c_str(), k, ea.wr[o + k], ea.wi[o + k]);
        for (int k = 0; k < n; ++k) std::fprintf(dump, "%d,%s,radius,%d,%.17g,0\n", dump_id, I.family.c_str(), k, ea.R[o + k]);
        std::fprintf(dump, "%d,%s,bound,0,%.17g,0\n", dump_id, I.family.c_str(), ea.bound[m]);
        std::fprintf(dump, "%d,%s,berr,0,%.17g,0\n", dump_id, I.family.c_str(), ea.berr[m]);
        for (int k = 0; k < n; ++k) std::fprintf(dump, "%d,%s,dgeev,%d,%.17g,%.17g\n", dump_id, I.family.c_str(), k, wr[o + k], wi[o + k]);
        ++dump_id;
      }
    }

    if (std::getenv("EA_DEBUG")) std::printf("checks done\n");
    // ---- perturbed outputs: certify-only ----
    for (int di = 0; di < 5; ++di) {
      std::vector<cplx> zp = x;
      for (int m = 0; m < B; ++m) {
        const size_t o = static_cast<size_t>(m) * n;
        for (int k = 0; k < n;) {
          const double ph = 0.7 + 1.9 * k + 0.3 * m;
          if (x[o + k].imag() == 0.0) {
            zp[o + k] = cplx(x[o + k].real() * (1.0 + deltas[di] * std::cos(ph)), x[o + k].imag());
            if (x[o + k].real() == 0.0) zp[o + k] = cplx(deltas[di] * std::cos(ph), 0.0);
            ++k;
          } else {
            const cplx u = x[o + k] * (cplx(1.0, 0.0) + deltas[di] * cplx(std::cos(ph), std::sin(ph)));
            const cplx up(u.real(), std::fabs(u.imag()));
            zp[o + k] = up;
            if (k + 1 < n) zp[o + k + 1] = std::conj(up);
            k += 2;
          }
        }
      }
      const Res pr = run_ea(pk, eo, &zp);
      for (int m = 0; m < B; ++m) {
        if (ea.st[m] != 0) continue;  // only instances whose unperturbed output was certified
        const size_t o = static_cast<size_t>(m) * n;
        if (pr.st[m] == 0) {
          ++pert_cert[di];
          if (dinfo[m] == 0) {
            std::vector<cplx> xs(n);
            for (int i = 0; i < n; ++i) xs[i] = cplx(pr.wr[o + i], pr.wi[o + i]);
            const double q = incl_ratio(insts[m], xs.data(), &pr.R[o], &lam[o]);
            ++g_checks;
            if (!(q <= 1.0)) { ++pert_false; FAILF("%s n=%d m=%d: perturbed (%g) set certified but outside the dense bound (ratio %.3g)", insts[m].family.c_str(), n, m, deltas[di], q); }
          }
        } else if (pr.st[m] == 2) {
          ++pert_rej[di];
        }
      }
    }
    if (std::getenv("EA_DEBUG")) std::printf("perturb done\n");
    // ---- controls: modified problems solved with the ORIGINAL zeros ----
    {
      // (i) D -> -D: the zeros move far; must be rejected
      Pack mod = pk;
      for (double& d : mod.D) d = -d;
      std::vector<cplx> z0 = x;
      const Res c1 = run_ea(mod, eo, &z0);
      for (int m = 0; m < B; ++m) if (ea.st[m] == 0) { ++ctl_n; ctl_rej += c1.st[m] != 0; }
      // (ii) r -> r (1 + e): the data change; any CERTIFIED set must still contain the zeros of the modified
      // problem (independent reference: dense kernel on the modified H). The radius is recomputed from the
      // residual, so a small change is certified with a correspondingly larger radius, never falsely.
      const double ers[4] = {1e-12, 1e-9, 1e-6, 1e-3};
      for (int ei = 0; ei < 4; ++ei) {
        std::vector<Inst> mods;
        Pack mp = pk;
        for (int m = 0; m < B; ++m) {
          for (int k = 0; k < n; ++k) mp.r[static_cast<size_t>(m) * n + k] *= (1.0 + ers[ei]);
          std::vector<cplx> rr(mp.r.begin() + static_cast<size_t>(m) * n, mp.r.begin() + static_cast<size_t>(m + 1) * n);
          mods.push_back(eaadv::from_explicit(insts[m].family, insts[m].p, rr, insts[m].D));
        }
        std::vector<double> Hm(static_cast<size_t>(n) * n * B), wrm(cn), wim(cn);
        for (int m = 0; m < B; ++m) std::copy(mods[m].H.begin(), mods[m].H.end(), Hm.begin() + static_cast<size_t>(m) * n * n);
        std::vector<int> im(B);
        lcu::Options dopt;
        if (lcu::dgeev_eigvals_batched(B, n, Hm.data(), n, static_cast<std::ptrdiff_t>(n) * n, wrm.data(), wim.data(), n, im.data(), dopt) < 0) continue;
        std::vector<cplx> lm(cn);
        for (size_t i = 0; i < cn; ++i) lm[i] = cplx(wrm[i], wim[i]);
        const Res c2 = run_ea(mp, eo, &z0);
        for (int m = 0; m < B; ++m) {
          if (ea.st[m] != 0) continue;
          ++ctl2_n[ei];
          if (c2.st[m] != 0) { ++ctl2_rej[ei]; continue; }
          if (im[m] != 0) continue;
          const size_t o = static_cast<size_t>(m) * n;
          std::vector<cplx> xs(n);
          for (int i = 0; i < n; ++i) xs[i] = cplx(c2.wr[o + i], c2.wi[o + i]);
          const double q = incl_ratio(mods[m], xs.data(), &c2.R[o], &lm[o]);
          ++g_checks;
          if (!(q <= 1.0)) { ++ctl2_false[ei]; FAILF("%s n=%d m=%d: modified problem (r*(1+%g)) certified but outside the dense bound (ratio %.3g)", insts[m].family.c_str(), n, m, ers[ei], q); }
        }
      }
    }
    if (std::getenv("EA_DEBUG")) std::printf("controls done\n");
    // ---- driver: H supplied vs built; bit identity with raw EA and with the dense kernel ----
    {
      lcu::dpr1::DriverOptions dop;
      dop.ea = eo;
      std::vector<double> dwr(cn, 0.0), dwi(cn, 0.0), dwr2(cn, 0.0), dwi2(cn, 0.0), bnd(B), rad(cn), berr(B);
      std::vector<int> info(B), route(B), info2(B), route2(B);
      const int rc1 = lcu::dpr1::dpr1_eigvals_batched(B, n, reinterpret_cast<const double*>(pk.p.data()),
                                                       reinterpret_cast<const double*>(pk.r.data()), pk.D.data(), H.data(), n,
                                                       static_cast<std::ptrdiff_t>(n) * n, dwr.data(), dwi.data(), n, info.data(),
                                                       route.data(), bnd.data(), rad.data(), berr.data(), dop);
      const int rc2 = lcu::dpr1::dpr1_eigvals_batched(B, n, reinterpret_cast<const double*>(pk.p.data()),
                                                       reinterpret_cast<const double*>(pk.r.data()), pk.D.data(), nullptr, n,
                                                       static_cast<std::ptrdiff_t>(n) * n, dwr2.data(), dwi2.data(), n, info2.data(),
                                                       route2.data(), nullptr, nullptr, nullptr, dop);
      REQ(rc1 >= 0 && rc2 >= 0, "driver whole-call error %d %d", rc1, rc2);
      for (int m = 0; m < B; ++m) {
        const size_t o = static_cast<size_t>(m) * n;
        ++route_cnt[std::min(4, std::max(0, route[m]))];
        REQ(route[m] == route2[m] && info[m] == info2[m], "%s m=%d: route/info differ with and without H", insts[m].family.c_str(), m);
        REQ((route[m] == 0) == (ea.st[m] == 0 && std::fabs(pk.D[m]) >= dop.d_tol), "%s m=%d: route %d vs EA status %d", insts[m].family.c_str(), m, route[m], ea.st[m]);
        if (route[m] == 0) {
          REQ(info[m] == 0, "info");
          REQ(std::memcmp(&dwr[o], &ea.wr[o], n * sizeof(double)) == 0 && std::memcmp(&dwi[o], &ea.wi[o], n * sizeof(double)) == 0,
                "%s m=%d: driver output differs from raw EA", insts[m].family.c_str(), m);
        } else {
          REQ(info[m] == dinfo[m], "%s m=%d: driver info %d dense info %d", insts[m].family.c_str(), m, info[m], dinfo[m]);
          if (dinfo[m] == 0) {
            const bool same = std::memcmp(&dwr[o], &wr[o], n * sizeof(double)) == 0 && std::memcmp(&dwi[o], &wi[o], n * sizeof(double)) == 0;
            REQ(same, "%s m=%d: fallback (H supplied) not bit-identical to the dense kernel", insts[m].family.c_str(), m);
#ifdef BENCH_BITBUILD
            const bool same2 = std::memcmp(&dwr2[o], &wr[o], n * sizeof(double)) == 0 && std::memcmp(&dwi2[o], &wi[o], n * sizeof(double)) == 0;
#else  // FMA build: the library-built H may differ from the host-built one in the last bits
            bool same2 = true;
            for (int i = 0; i < n; ++i)
              same2 = same2 && std::abs(cplx(dwr2[o + i], dwi2[o + i]) - cplx(dwr[o + i], dwi[o + i])) <= 1e-6 * (1.0 + std::abs(cplx(dwr[o + i], dwi[o + i])));
#endif
            REQ(same2, "%s m=%d: fallback (H built by the library) not bit-identical to the dense kernel", insts[m].family.c_str(), m);
          }
        }
      }
    }
  }

  // ---- edge cases (one small batch) ----
  {
    const int n = 6, B = 5;
    std::vector<Inst> v;
    for (int s = 0; s < B; ++s) v.push_back(eaadv::make_smalld(n, 1.0, 1.0, 0.0, 900 + s));
    Pack pk = pack(v);
    pk.D[0] = 0.0;                                   // D == 0
    pk.r[1 * n + 1] = cplx(NAN, 0.0);                // non-finite residue
    pk.D[2] = 1e-12;                                 // |D| < d_tol: dense
    pk.D[3] = INFINITY;                              // non-finite D
    lcu::ea::Options oc, onc;
    onc.certify = false;
    const Res a = run_ea(pk, oc), b = run_ea(pk, onc);
    REQ(a.st[0] == 1 && b.st[0] == 1, "D == 0 not rejected (certify %d, no certify %d)", a.st[0], b.st[0]);
    REQ(a.st[1] == 1 && b.st[1] == 1, "non-finite residue not rejected");
    REQ(a.st[3] == 1 && b.st[3] == 1, "non-finite D not rejected");
    REQ(a.st[4] == 0 && b.st[4] == 0, "regular matrix not accepted (%d %d)", a.st[4], b.st[4]);
    // driver: H given for matrices 1..4 (built from the instance), D == 0 and non-finite without H -> info -4
    lcu::dpr1::DriverOptions dop;
    std::vector<double> dwr(n * B), dwi(n * B);
    std::vector<int> info(B), route(B);
    int rc = lcu::dpr1::dpr1_eigvals_batched(B, n, reinterpret_cast<const double*>(pk.p.data()), reinterpret_cast<const double*>(pk.r.data()),
                                              pk.D.data(), nullptr, n, n * n, dwr.data(), dwi.data(), n, info.data(), route.data(),
                                              nullptr, nullptr, nullptr, dop);
    REQ(rc >= 0, "driver rc %d", rc);
    REQ(route[0] == 4 && info[0] == -4, "D == 0 without H: route %d info %d", route[0], info[0]);
    REQ(route[1] == 4 && info[1] == -4, "NaN without H: route %d info %d", route[1], info[1]);
    REQ(route[2] == 3 && info[2] == 0, "small D: route %d info %d", route[2], info[2]);
    REQ(route[3] == 4 && info[3] == -4, "inf D without H: route %d info %d", route[3], info[3]);
    REQ(route[4] == 0 && info[4] == 0, "regular: route %d info %d", route[4], info[4]);
    dop.fallback = false;
    rc = lcu::dpr1::dpr1_eigvals_batched(B, n, reinterpret_cast<const double*>(pk.p.data()), reinterpret_cast<const double*>(pk.r.data()),
                                          pk.D.data(), nullptr, n, n * n, dwr.data(), dwi.data(), n, info.data(), route.data(),
                                          nullptr, nullptr, nullptr, dop);
    REQ(rc == 4 && info[0] == lcu::dpr1::kInfoEaRejected && info[4] == 0, "fallback off: rc %d info0 %d", rc, info[0]);
    REQ(lcu::dpr1::dpr1_eigvals_batched(B, n, nullptr, nullptr, nullptr, nullptr, n, n * n, dwr.data(), dwi.data(), n, info.data()) == lcu::kErrBadArg,
          "null arguments not rejected");
  }
  if (dump) std::fclose(dump);

  // ---- report ----
  std::printf("\n%-34s %6s %6s %6s %6s | %9s %9s | %9s | %5s | %6s\n", "family", "count", "acc", "st1", "st2", "bound_med", "bound_max", "berr_med", "swmed", "reals");
  for (auto& kv : fam) {
    FamStats& f = kv.second;
    std::printf("%-34s %6ld %6ld %6ld %6ld | %9.2e %9.2e | %9.2e | %5.0f | %6ld\n", kv.first.c_str(), f.cnt, f.acc, f.s1, f.s2,
                dpr1u::quantile(f.bounds, 0.5), dpr1u::quantile(f.bounds, 1.0), dpr1u::quantile(f.berrs, 0.5), dpr1u::quantile(f.sweeps, 0.5), f.real_roots);
  }
  std::printf("\ntotal %ld matrices: %ld accepted; naturally flagged status 2: %ld\n", tot, tot_acc, s2_natural);
  std::printf("worst certified-inclusion ratio dist/(R + dense bound) = %.3g (%s)\n", worst_incl, worst_name.c_str());
  std::printf("perturbed outputs (certify-only), per relative perturbation:\n");
  for (int di = 0; di < 5; ++di)
    std::printf("  delta %.0e: certified %ld, rejected (status 2) %ld\n", deltas[di], pert_cert[di], pert_rej[di]);
  std::printf("  certified-but-wrong (outside radius + dense bound): %ld\n", pert_false);
  std::printf("controls with the original zeros on a modified problem: D -> -D rejected %ld of %ld\n", ctl_rej, ctl_n);
  const double ers_[4] = {1e-12, 1e-9, 1e-6, 1e-3};
  for (int ei = 0; ei < 4; ++ei)
    std::printf("  r -> r (1 + %.0e): rejected %ld of %ld, certified-but-wrong %ld\n", ers_[ei], ctl2_rej[ei], ctl2_n[ei], ctl2_false[ei]);
  std::printf("driver routes: EA %ld, status1 %ld, status2 %ld, small D %ld, invalid %ld\n", route_cnt[0], route_cnt[1], route_cnt[2], route_cnt[3], route_cnt[4]);

  // the certificate must be exercised, not vacuous
  REQ(pert_rej[4] + s2_natural > 0, "status 2 never occurred");
  REQ(pert_rej[4] >= 0.5 * std::max<long>(1, pert_cert[4] + pert_rej[4]), "large perturbations not rejected: %ld of %ld", pert_rej[4], pert_cert[4] + pert_rej[4]);
  REQ(ctl_rej >= 0.9 * ctl_n, "negative control D -> -D: only %ld of %ld rejected", ctl_rej, ctl_n);
  REQ(tot_acc >= tot / 4, "only %ld of %ld accepted", tot_acc, tot);
  std::printf("test_ea_rigor: %ld checks, %ld failures -> %s\n", g_checks, g_fail, g_fail == 0 ? "PASS" : "FAIL");
  return g_fail == 0 ? 0 : 1;
}
