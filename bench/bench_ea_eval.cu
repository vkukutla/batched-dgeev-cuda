// bench_ea_eval: evaluation of the Ehrlich-Aberth (EA) kernel, the dense DGEEV kernel and the EA-then-dense driver on
// sets of DPR1 matrices from three sources:
//   --vfm FILE.bin     vector-fitting relocation matrices (scripts/vf/capture.py, loader tests/common/vf_matrices.hpp)
//   --vfref FILE.csv   the same with 50-digit reference zeros (data/vf/ref/*.csv), used for accuracy and for checking
//                      that the true zeros lie inside the certified discs
//   --family NAME      a generator family (tests/common/generators.hpp: families() and vf_families()), --n N, --batch K
//   Several of these may be given; each is one "set", evaluated independently, labelled by --label (set after it).
//
// For every set (K distinct matrices of order n), replicated cyclically to a timing batch of --timing-batch matrices
// (default 14400 when K is smaller; said so in the output and the CSV):
//   EA with the default budget (16 sweeps) and with --sweeps2 (default 64), both with the certificate;
//   the dense kernel on H; the library driver (EA, then dense on the flagged matrices) with both budgets.
// Statistics are taken over the K distinct matrices: acceptance / status 1 / status 2 / sweeps / certified bounds,
// EA-versus-dense difference against the first-order tolerance, error against the 50-digit reference (if any), whether
// the true zeros lie in the EA discs, and with --cpu the single-thread CPU build of the same EA code (bench/ea_cpu.hpp):
// time per matrix and bit-for-bit agreement with the GPU kernel.
//
//   bench_ea_eval [--reps 5] [--warmup 1] [--timing-batch 14400] [--sweeps2 64] [--cpu] [--kick-sweep 4]
//   (--kick-sweep 99 disables the symmetry-breaking kick, whose direction uses device sincospi, so that GPU and CPU agree bit for bit)
//                 [--csv summary.csv] [--per-matrix per.csv] [--dump DIR --dump-count 8]
//                 {--vfm F | --vfref F | --family NAME --n N --batch K} [--label L] ...
// Build: scripts/build.ps1 ea_eval (default FMA build and --fmad=false build, which is the one that matches the CPU code).
#if defined(_MSC_VER) && !defined(__clang__)
#define __attribute__(x)
#endif
#include <algorithm>
#include <chrono>
#include <cfloat>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "dgeev_eigvals_batched.cuh"
#include "dpr1_eigvals_driver.cuh"
#include "dgeev_eigvals_multigpu.cuh"
#include "dpr1_eigvals_ea.cuh"
#include "dpr1_util.hpp"
#include "ea_cpu.hpp"
#include "lapack_cpp/batched_cpu.hpp"
#include "vf_matrices.hpp"

namespace lcu = lapack_cpp::cuda;
using dpr1u::cplx;
using Clock = std::chrono::steady_clock;

#define CK(call)                                                                                              \
  do {                                                                                                        \
    cudaError_t e_ = (call);                                                                                  \
    if (e_ != cudaSuccess) {                                                                                  \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, cudaGetErrorString(e_)); \
      std::exit(3);                                                                                           \
    }                                                                                                         \
  } while (0)

namespace {

struct Set {
  std::string label, source;
  int n = 0, K = 0;
  std::vector<cplx> p, r, ref;  // K*n (ref: K*n or empty)
  std::vector<double> D, H;     // K, K*n*n
  std::vector<int> flags;       // per matrix (VF: bit 1 = safeguard, bit 2 = contains an unstable zero)
};

std::string base_name(const std::string& path) {
  const std::size_t s = path.find_last_of("/\\");
  std::string b = s == std::string::npos ? path : path.substr(s + 1);
  const std::size_t d = b.rfind('.');
  return d == std::string::npos ? b : b.substr(0, d);
}

bool load_vfm(const std::string& path, Set& S) {
  vfm::File f;
  std::string err;
  if (!vfm::load_bin(path, f, &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return false; }
  S.n = f.N;
  S.K = static_cast<int>(f.recs.size());
  S.source = "vfm";
  const std::size_t nn = static_cast<std::size_t>(S.n) * S.n;
  S.p.resize(static_cast<std::size_t>(S.K) * S.n);
  S.r.resize(S.p.size());
  S.D.resize(S.K);
  S.H.resize(nn * S.K);
  S.flags.resize(S.K);
  for (int m = 0; m < S.K; ++m) {
    const vfm::Record& rec = f.recs[m];
    vfm::to_explicit(rec, &S.p[static_cast<std::size_t>(m) * S.n], &S.r[static_cast<std::size_t>(m) * S.n]);
    S.D[m] = rec.d;
    S.flags[m] = rec.flags;
    const gen::TestMatrix tm = vfm::to_test_matrix(rec, S.n, "vf");
    std::copy(tm.a.begin(), tm.a.begin() + nn, S.H.begin() + nn * m);
  }
  return true;
}

bool load_vfref(const std::string& path, Set& S) {
  std::vector<vfm::RefMatrix> refs;
  std::string err;
  if (!vfm::load_ref_csv(path, refs, &err) || refs.empty()) { std::fprintf(stderr, "%s\n", err.c_str()); return false; }
  S.source = "vfref";
  S.K = static_cast<int>(refs.size());
  S.n = static_cast<int>(refs[0].p.size());
  const std::size_t nn = static_cast<std::size_t>(S.n) * S.n;
  S.p.resize(static_cast<std::size_t>(S.K) * S.n);
  S.r.resize(S.p.size());
  S.ref.resize(S.p.size());
  S.D.resize(S.K);
  S.H.resize(nn * S.K);
  S.flags.resize(S.K);
  for (int m = 0; m < S.K; ++m) {
    const vfm::RefMatrix& R = refs[m];
    vfm::Record rec;
    rec.d = R.d;
    for (int k = 0; k < S.n; ++k) {
      if (R.p[k].imag() > 0.0) { rec.p.push_back(R.p[k]); rec.r.push_back(R.r[k]); ++rec.npair; }
    }
    for (int k = 0; k < S.n; ++k) {
      if (R.p[k].imag() == 0.0) { rec.p.push_back(R.p[k]); rec.r.push_back(R.r[k]); ++rec.nreal; }
    }
    for (int k = 0; k < S.n; ++k) {
      S.p[static_cast<std::size_t>(m) * S.n + k] = R.p[k];
      S.r[static_cast<std::size_t>(m) * S.n + k] = R.r[k];
      S.ref[static_cast<std::size_t>(m) * S.n + k] = R.ref[k];
    }
    S.D[m] = R.d;
    S.flags[m] = R.flags;
    const gen::TestMatrix tm = vfm::to_test_matrix(rec, S.n, "ref");
    std::copy(tm.a.begin(), tm.a.begin() + nn, S.H.begin() + nn * m);
  }
  return true;
}

bool load_family(const std::string& name, int n, int K, Set& S) {
  const gen::Family* fam = nullptr;
  for (const gen::Family& f : gen::families()) if (f.name == name) fam = &f;
  for (const gen::Family& f : gen::vf_families()) if (f.name == name) fam = &f;
  if (!fam) { std::fprintf(stderr, "unknown family %s\n", name.c_str()); return false; }
  S.source = "family";
  S.n = n;
  S.K = K;
  const std::size_t nn = static_cast<std::size_t>(n) * n;
  S.p.resize(static_cast<std::size_t>(K) * n);
  S.r.resize(S.p.size());
  S.D.resize(K);
  S.H.resize(nn * K);
  S.flags.assign(K, 0);
  for (int m = 0; m < K; ++m) {
    const gen::TestMatrix tm = fam->make(n, static_cast<std::uint64_t>(m));
    if (!tm.has_dpr1) { std::fprintf(stderr, "family %s has no DPR1 data\n", name.c_str()); return false; }
    std::copy(tm.a.begin(), tm.a.begin() + nn, S.H.begin() + nn * m);
    if (gen::dpr1_explicit(tm.dpr1, &S.p[static_cast<std::size_t>(m) * n], &S.r[static_cast<std::size_t>(m) * n]) != n) {
      std::fprintf(stderr, "explicit count != n\n");
      return false;
    }
    S.D[m] = tm.dpr1.d;
  }
  return true;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[v.size() / 2];
}

// max over reference zeros of the distance to the nearest computed zero (greedy one-to-one), absolute and relative to
// |ref|, and relative to max|ref|; also reports max (distance / radius) when radius != null.
struct RefErr {
  double rel = 0, norm = 0, over_radius = 0;
  bool ok = true;
};
RefErr ref_error(int n, const cplx* ref, const cplx* z, const double* radius) {
  RefErr e;
  std::vector<int> perm;
  std::vector<double> dist;
  dpr1u::match_sets(n, ref, z, perm, dist);
  double scale = 0;
  for (int i = 0; i < n; ++i) scale = std::max(scale, std::abs(ref[i]));
  for (int i = 0; i < n; ++i) {
    if (perm[i] < 0 || !std::isfinite(dist[i])) { e.ok = false; e.rel = e.norm = HUGE_VAL; continue; }
    e.rel = std::max(e.rel, dist[i] / std::max(std::abs(ref[i]), 1e-300));
    e.norm = std::max(e.norm, dist[i] / scale);
    if (radius && radius[perm[i]] > 0) e.over_radius = std::max(e.over_radius, dist[i] / radius[perm[i]]);
  }
  return e;
}

double q(std::vector<double> v, double f) { return dpr1u::quantile(std::move(v), f); }

struct Dev {
  double2 *p = nullptr, *r = nullptr;
  double *D = nullptr, *H = nullptr, *wr = nullptr, *wi = nullptr, *bound = nullptr, *radius = nullptr, *berr = nullptr;
  int *status = nullptr, *sweeps = nullptr, *info = nullptr, *route = nullptr;
  void alloc(int n, int B) {
    const std::size_t cn = static_cast<std::size_t>(n) * B, nn = static_cast<std::size_t>(n) * n;
    CK(cudaMalloc(&p, cn * sizeof(double2)));
    CK(cudaMalloc(&r, cn * sizeof(double2)));
    CK(cudaMalloc(&D, B * sizeof(double)));
    CK(cudaMalloc(&H, nn * B * sizeof(double)));
    CK(cudaMalloc(&wr, cn * sizeof(double)));
    CK(cudaMalloc(&wi, cn * sizeof(double)));
    CK(cudaMalloc(&bound, B * sizeof(double)));
    CK(cudaMalloc(&radius, cn * sizeof(double)));
    CK(cudaMalloc(&berr, B * sizeof(double)));
    CK(cudaMalloc(&status, B * sizeof(int)));
    CK(cudaMalloc(&sweeps, B * sizeof(int)));
    CK(cudaMalloc(&info, B * sizeof(int)));
    CK(cudaMalloc(&route, B * sizeof(int)));
  }
  void release() {
    for (void* x : {(void*)p, (void*)r, (void*)D, (void*)H, (void*)wr, (void*)wi, (void*)bound, (void*)radius,
                    (void*)berr, (void*)status, (void*)sweeps, (void*)info, (void*)route})
      cudaFree(x);
    *this = Dev();
  }
};

struct EaRun {
  std::vector<double> wr, wi, bound, radius, berr;
  std::vector<int> status, sweeps;
};

}  // namespace

int main(int argc, char** argv) {
  int reps = 5, warmup = 1, timing_batch = 14400, sweeps2 = 64, kick_sweep = 4, cpu_budget = 16;
  bool do_cpu = false;
  std::string csv_path, per_path, dump_dir;
  int dump_count = 8;
  struct Job { std::string kind, arg, label; int n = 0, K = 0; };
  std::vector<Job> jobs;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); }
      return argv[++i];
    };
    if (a == "--reps") reps = std::atoi(need().c_str());
    else if (a == "--warmup") warmup = std::atoi(need().c_str());
    else if (a == "--timing-batch") timing_batch = std::atoi(need().c_str());
    else if (a == "--sweeps2") sweeps2 = std::atoi(need().c_str());
    else if (a == "--cpu") do_cpu = true;
    else if (a == "--cpu-budget") cpu_budget = std::atoi(need().c_str());
    else if (a == "--kick-sweep") kick_sweep = std::atoi(need().c_str());
    else if (a == "--csv") csv_path = need();
    else if (a == "--per-matrix") per_path = need();
    else if (a == "--dump") dump_dir = need();
    else if (a == "--dump-count") dump_count = std::atoi(need().c_str());
    else if (a == "--vfm" || a == "--vfref" || a == "--family") { Job j; j.kind = a.substr(2); j.arg = need(); j.n = 80; j.K = 2000; jobs.push_back(j); }
    else if (a == "--n" && !jobs.empty()) jobs.back().n = std::atoi(need().c_str());
    else if (a == "--batch" && !jobs.empty()) jobs.back().K = std::atoi(need().c_str());
    else if (a == "--label" && !jobs.empty()) jobs.back().label = need();
    else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
  }
  if (jobs.empty()) { std::fprintf(stderr, "usage: bench_ea_eval [options] {--vfm F | --vfref F | --family NAME --n N --batch K} ...\n"); return 2; }
  if (reps < 1) reps = 1;

  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
#ifdef BENCH_BITBUILD
  const char* build = "fmad=false";
#else
  const char* build = "fmad=true";
#endif
  std::printf("bench_ea_eval: %s (sm_%d%d); build %s; timing batch %d (matrices replicated cyclically when the set is smaller); "
              "warm-up %d + median of %d; budgets 16 and %d sweeps\n",
              prop.name, prop.major, prop.minor, build, timing_batch, warmup, reps, sweeps2);

  std::FILE* csv = nullptr;
  if (!csv_path.empty()) {
    std::FILE* probe = std::fopen(csv_path.c_str(), "r");
    const bool fresh = probe == nullptr;
    if (probe) std::fclose(probe);
    csv = std::fopen(csv_path.c_str(), "a");
    if (!csv) { std::perror(csv_path.c_str()); return 2; }
    if (fresh)
      std::fprintf(csv,
                   "label,source,gpu,build,n,K,timing_batch,sweeps2,"
                   "acc16,st1_16,st2_16,acc2,st1_2,st2_2,"
                   "sw16_med,sw16_p95,sw16_max,sw2_med,sw2_p95,sw2_max,"
                   "bound16_med,bound16_p95,bound16_max,bound2_max,berr16_max,"
                   "dense_info_nz,route0,route1,route2,route3,route4,"
                   "diff_max,diff_over_1e8,tolratio_max,tol_viol,"
                   "n_ref,ea_err_med,ea_err_max,dense_err_med,dense_err_max,drv_err_max,ea_normerr_max,dense_normerr_max,incl_viol,trueerr_over_radius_max,"
                   "us_ea16,us_ea2,us_dense,us_drv16,us_drv2,us_cpu_ea,us_cpu_dense,cpu_status_eq,cpu_bits_eq,cpu_acc,cpu_bits_norealpole,cpu_acc_norealpole,cpu_bits_lowsweeps,cpu_acc_lowsweeps,us_e2e_dense,us_hybrid,us_e2e_driver,us_e2e_driver_noh\n");
  }
  std::FILE* per = nullptr;
  if (!per_path.empty()) {
    std::FILE* probe = std::fopen(per_path.c_str(), "r");
    const bool fresh = probe == nullptr;
    if (probe) std::fclose(probe);
    per = std::fopen(per_path.c_str(), "a");
    if (!per) { std::perror(per_path.c_str()); return 2; }
    if (fresh)
      std::fprintf(per, "label,idx,n,d,flags,st16,sw16,bound16,berr16,st2,sw2,bound2,dense_info,route16,diff,tolratio,ea_err,dense_err,drv_err,incl_ratio,min_abs_zero_over_scale,pred,kappa_max,hnorm\n");
  }

  for (const Job& job : jobs) {
    Set S;
    bool ok = false;
    if (job.kind == "vfm") ok = load_vfm(job.arg, S);
    else if (job.kind == "vfref") ok = load_vfref(job.arg, S);
    else ok = load_family(job.arg, job.n, job.K, S);
    if (!ok) return 2;
    S.label = job.label.empty() ? base_name(job.arg) : job.label;
    const int n = S.n, K = S.K;
    const int Bt = std::max(K, timing_batch);
    const std::size_t nn = static_cast<std::size_t>(n) * n, cn = static_cast<std::size_t>(n) * Bt;

    // replicate to the timing batch
    std::vector<double2> hp(cn), hr(cn);
    std::vector<double> hD(Bt), hH(nn * Bt);
    for (int m = 0; m < Bt; ++m) {
      const int s = m % K;
      for (int k = 0; k < n; ++k) {
        const cplx a = S.p[static_cast<std::size_t>(s) * n + k], b = S.r[static_cast<std::size_t>(s) * n + k];
        hp[static_cast<std::size_t>(m) * n + k] = make_double2(a.real(), a.imag());
        hr[static_cast<std::size_t>(m) * n + k] = make_double2(b.real(), b.imag());
      }
      hD[m] = S.D[s];
      std::copy(S.H.begin() + nn * s, S.H.begin() + nn * (s + 1), hH.begin() + nn * m);
    }
    Dev d;
    d.alloc(n, Bt);
    CK(cudaMemcpy(d.p, hp.data(), cn * sizeof(double2), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.r, hr.data(), cn * sizeof(double2), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.D, hD.data(), Bt * sizeof(double), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.H, hH.data(), nn * Bt * sizeof(double), cudaMemcpyHostToDevice));

    auto timed = [&](auto&& fn) {
      std::vector<double> ts;
      for (int rep = -warmup; rep < reps; ++rep) {
        CK(cudaDeviceSynchronize());
        const auto t0 = Clock::now();
        fn();
        CK(cudaDeviceSynchronize());
        const double t = std::chrono::duration<double>(Clock::now() - t0).count();
        if (rep >= 0) ts.push_back(t);
      }
      return 1e6 * median(ts) / Bt;
    };
    lcu::ea::Options e16, e2;
    e16.threads = e2.threads = (n + 31) / 32 * 32;
    e2.max_sweeps = sweeps2;
    e16.kick_sweep = e2.kick_sweep = kick_sweep;
    lcu::ea::Outputs out;
    out.wr = d.wr; out.wi = d.wi; out.wstride = n; out.status = d.status; out.sweeps = d.sweeps;
    out.bound = d.bound; out.radius = d.radius; out.berr = d.berr;
    auto run_ea = [&](const lcu::ea::Options& o) {
      cudaError_t e = lcu::ea::secular_zeros_batched(Bt, n, d.p, d.r, d.D, out, o);
      if (e != cudaSuccess) {
        std::fprintf(stderr, "EA launch failed for n=%d: %s (the kernel needs 56 n bytes of shared memory per block)\n", n, cudaGetErrorString(e));
        std::exit(3);
      }
    };
    auto fetch = [&](EaRun& R) {
      R.wr.resize(static_cast<std::size_t>(K) * n); R.wi.resize(R.wr.size()); R.radius.resize(R.wr.size());
      R.bound.resize(K); R.berr.resize(K); R.status.resize(K); R.sweeps.resize(K);
      CK(cudaMemcpy(R.wr.data(), d.wr, R.wr.size() * 8, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(R.wi.data(), d.wi, R.wr.size() * 8, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(R.radius.data(), d.radius, R.wr.size() * 8, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(R.bound.data(), d.bound, K * 8, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(R.berr.data(), d.berr, K * 8, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(R.status.data(), d.status, K * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(R.sweeps.data(), d.sweeps, K * 4, cudaMemcpyDeviceToHost));
    };
    EaRun A16, A2;
    const double us_ea16 = timed([&]() { run_ea(e16); });
    fetch(A16);
    const double us_ea2 = timed([&]() { run_ea(e2); });
    fetch(A2);

    lcu::Options dopt;
    const double us_dense = timed([&]() {
      const int rc = lcu::dgeev_eigvals_batched_device(Bt, n, d.H, n, static_cast<std::ptrdiff_t>(nn), d.wr, d.wi, n, d.info, dopt);
      if (rc < 0) { std::fprintf(stderr, "dense kernel failed: %d\n", rc); std::exit(3); }
    });
    std::vector<double> dwr(static_cast<std::size_t>(K) * n), dwi(dwr.size());
    std::vector<int> dinfo(K);
    CK(cudaMemcpy(dwr.data(), d.wr, dwr.size() * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(dwi.data(), d.wi, dwr.size() * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(dinfo.data(), d.info, K * 4, cudaMemcpyDeviceToHost));

    auto run_drv = [&](int sweeps, std::vector<double>* owr, std::vector<double>* owi, std::vector<int>* route) {
      lcu::dpr1::DriverOptions drv;
      drv.ea = e16;
      drv.ea.max_sweeps = sweeps;
      drv.dense = dopt;
      double us = timed([&]() {
        const int rc = lcu::dpr1::dpr1_eigvals_batched_device(Bt, n, d.p, d.r, d.D, d.H, n, static_cast<std::ptrdiff_t>(nn), d.wr, d.wi, n,
                                                              d.info, d.route, nullptr, nullptr, nullptr, drv);
        if (rc < 0) { std::fprintf(stderr, "driver failed: %d\n", rc); std::exit(3); }
      });
      if (owr) {
        owr->resize(static_cast<std::size_t>(K) * n); owi->resize(owr->size()); route->resize(K);
        CK(cudaMemcpy(owr->data(), d.wr, owr->size() * 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(owi->data(), d.wi, owr->size() * 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(route->data(), d.route, K * 4, cudaMemcpyDeviceToHost));
      }
      return us;
    };
    std::vector<double> vwr, vwi;
    std::vector<int> route16, route_unused;
    const double us_drv16 = run_drv(16, &vwr, &vwi, &route16);
    std::vector<double> t1, t2;
    const double us_drv2 = run_drv(sweeps2, nullptr, nullptr, &route_unused);
    d.release();

    // ---- end to end with host pointers (pageable memory, as a library caller would hold it): dense GPU, dense CPU+GPU hybrid
    //      (the multi-GPU scheduler's hybrid call: CPU threads and the GPU pull from one queue), and the EA driver ----
    std::vector<double> ewr(cn), ewi(cn);
    std::vector<int> einfo(Bt);
    auto timed_host = [&](auto&& fn) {
      std::vector<double> ts;
      for (int rep = -warmup; rep < reps; ++rep) {
        const auto t0 = Clock::now();
        fn();
        const double t = std::chrono::duration<double>(Clock::now() - t0).count();
        if (rep >= 0) ts.push_back(t);
      }
      return 1e6 * median(ts) / Bt;
    };
    const double us_e2e_dense = timed_host([&]() {
      if (lcu::dgeev_eigvals_batched(Bt, n, hH.data(), n, static_cast<std::ptrdiff_t>(nn), ewr.data(), ewi.data(), n, einfo.data()) < 0) std::exit(3);
    });
    const double us_hybrid = timed_host([&]() {
      const int dev0 = 0;
      lcu::HybridOptions ho;
      if (lcu::dgeev_eigvals_batched_hybrid(Bt, n, hH.data(), n, static_cast<std::ptrdiff_t>(nn), ewr.data(), ewi.data(), n, einfo.data(), &dev0, 1, ho) < 0) std::exit(3);
    });
    const double us_e2e_drv = timed_host([&]() {
      lcu::dpr1::DriverOptions drv;
      drv.ea = e16;
      if (lcu::dpr1::dpr1_eigvals_batched(Bt, n, reinterpret_cast<const double*>(hp.data()), reinterpret_cast<const double*>(hr.data()), hD.data(), hH.data(), n,
                                          static_cast<std::ptrdiff_t>(nn), ewr.data(), ewi.data(), n, einfo.data(), nullptr, nullptr, nullptr, nullptr, drv) < 0) std::exit(3);
    });
    const double us_e2e_drv_noh = timed_host([&]() {  // H not supplied: the library builds it for the flagged matrices only
      lcu::dpr1::DriverOptions drv;
      drv.ea = e16;
      if (lcu::dpr1::dpr1_eigvals_batched(Bt, n, reinterpret_cast<const double*>(hp.data()), reinterpret_cast<const double*>(hr.data()), hD.data(), nullptr, 0, 0,
                                          ewr.data(), ewi.data(), n, einfo.data(), nullptr, nullptr, nullptr, nullptr, drv) < 0) std::exit(3);
    });

    // ---------------- host analysis over the K distinct matrices ----------------
    const double u = DBL_EPSILON / 2;
    std::vector<double> sw16, sw2, b16, b2v, be16;
    int acc16 = 0, s1_16 = 0, s2_16 = 0, acc2 = 0, s1_2 = 0, s2_2 = 0, dnz = 0, over8 = 0, nviol = 0, rc[5] = {0, 0, 0, 0, 0};
    double diff_max = 0, tolr_max = 0;
    std::vector<double> ea_err, dn_err, ea_nerr_all, dn_nerr_all, tolr_all;
    double drv_err_max = 0, ea_nerr_max = 0, dn_nerr_max = 0, incl_ratio_max = 0;
    int incl_viol = 0, n_ref = 0;
    std::vector<double> m_pred(K, -1), m_kap(K, -1), m_hn(K, -1), m_diff(K, -1), m_tolr(K, -1), m_eaerr(K, -1), m_dnerr(K, -1), m_drverr(K, -1), m_incl(K, -1), m_minz(K, -1);
    for (int m = 0; m < K; ++m) {
      const std::size_t o = static_cast<std::size_t>(m) * n;
      acc16 += A16.status[m] == 0; s1_16 += A16.status[m] == 1; s2_16 += A16.status[m] == 2;
      acc2 += A2.status[m] == 0; s1_2 += A2.status[m] == 1; s2_2 += A2.status[m] == 2;
      sw16.push_back(A16.sweeps[m]); sw2.push_back(A2.sweeps[m]);
      if (A16.status[m] == 0) { b16.push_back(A16.bound[m]); be16.push_back(A16.berr[m]); }
      if (A2.status[m] == 0) b2v.push_back(A2.bound[m]);
      dnz += dinfo[m] != 0;
      if (route16[m] >= 0 && route16[m] < 5) ++rc[route16[m]];
      std::vector<cplx> ze(n), zd(n), zv(n);
      for (int i = 0; i < n; ++i) {
        ze[i] = cplx(A16.wr[o + i], A16.wi[o + i]);
        zd[i] = cplx(dwr[o + i], dwi[o + i]);
        zv[i] = cplx(vwr[o + i], vwi[o + i]);
      }
      double mn = HUGE_VAL, mx = 0;
      for (int i = 0; i < n; ++i) { mn = std::min(mn, std::abs(zd[i])); mx = std::max(mx, std::abs(zd[i])); }
      m_minz[m] = mx > 0 ? mn / mx : 0;
      // EA vs dense (accepted EA, converged dense)
      if (A16.status[m] == 0 && dinfo[m] == 0) {
        std::vector<int> perm;
        std::vector<double> dist;
        dpr1u::match_sets(n, ze.data(), zd.data(), perm, dist);
        double hn = 0;
        for (std::size_t i = 0; i < nn; ++i) hn += S.H[nn * m + i] * S.H[nn * m + i];
        hn = std::sqrt(hn);
        std::vector<cplx> bp(n), cp(n);
        for (int k = 0; k < n; ++k) {
          const cplx pk = S.p[o + k];
          if (pk.imag() == 0.0) { bp[k] = 1.0; cp[k] = S.r[o + k]; }
          else { bp[k] = std::sqrt(2.0); cp[k] = S.r[o + k] / std::sqrt(2.0); }
        }
        double dm = 0, tr = 0, pred = 0, kmx = 0;
        bool bad = false;
        for (int i = 0; i < n; ++i) {
          const cplx l = zd[perm[i]];
          dm = std::max(dm, dist[i] / std::abs(l));
          const double kap = dpr1u::eig_cond(n, &S.p[o], bp.data(), cp.data(), l);
          if (kap < HUGE_VAL) { kmx = std::max(kmx, kap); pred = std::max(pred, u * hn * kap / std::abs(l)); }
          const double tol = A16.bound[m] * std::abs(ze[i]) + 10.0 * n * u * hn * kap;
          if (tol < HUGE_VAL) { tr = std::max(tr, dist[i] / tol); if (!(dist[i] <= tol)) bad = true; }
        }
        m_diff[m] = dm; m_tolr[m] = tr; m_pred[m] = pred; m_kap[m] = kmx; m_hn[m] = hn;
        diff_max = std::max(diff_max, dm); tolr_max = std::max(tolr_max, tr);
        over8 += dm > 1e-8; nviol += bad;
      }
      if (!S.ref.empty()) {
        ++n_ref;
        const cplx* rf = &S.ref[o];
        const RefErr ee = ref_error(n, rf, ze.data(), A16.status[m] == 0 ? &A16.radius[o] : nullptr);
        const RefErr de = dinfo[m] == 0 ? ref_error(n, rf, zd.data(), nullptr) : RefErr{HUGE_VAL, HUGE_VAL, 0, false};
        const RefErr ve = ref_error(n, rf, zv.data(), nullptr);
        m_eaerr[m] = ee.rel; m_dnerr[m] = de.rel; m_drverr[m] = ve.rel;
        if (A16.status[m] == 0) {
          ea_err.push_back(ee.rel); ea_nerr_all.push_back(ee.norm);
          ea_nerr_max = std::max(ea_nerr_max, ee.norm);
          m_incl[m] = ee.over_radius;
          incl_ratio_max = std::max(incl_ratio_max, ee.over_radius);
          incl_viol += ee.over_radius > 1.0;
        }
        dn_err.push_back(de.rel); dn_nerr_all.push_back(de.norm); dn_nerr_max = std::max(dn_nerr_max, de.norm);
        drv_err_max = std::max(drv_err_max, ve.rel);
      }
    }

    // ---------------- single-thread CPU build of the same EA code ----------------
    double us_cpu = -1;
    int cpu_status_eq = -1, cpu_bits_eq = -1, cpu_acc = -1, cpu_acc_nr = 0, cpu_bits_nr = 0, cpu_bits_lowsw = 0, cpu_acc_lowsw = 0;
    double us_cpu_dense = -1;
    if (do_cpu) {
      eacpu::Options co;
      co.max_sweeps = cpu_budget;
      const EaRun& GR = (cpu_budget == 16) ? A16 : A2;  // the GPU run with the same budget (cpu_budget must be 16 or sweeps2)
      co.kick_sweep = kick_sweep;
      eacpu::Work work;
      std::vector<double> cwr(n), cwi(n), crad(n);
      cpu_status_eq = cpu_bits_eq = cpu_acc = 0;
      for (int m = 0; m < K; ++m) {
        const eacpu::Result R = eacpu::solve(n, &S.p[static_cast<std::size_t>(m) * n], &S.r[static_cast<std::size_t>(m) * n], S.D[m], co, work, cwr.data(), cwi.data(), crad.data());
        cpu_acc += R.status == 0;
        if (R.status == GR.status[m]) {
          ++cpu_status_eq;
          if (R.status == 0) {
            bool same = R.sweeps == GR.sweeps[m] && std::memcmp(&R.bound, &GR.bound[m], 8) == 0;
            for (int i = 0; i < n && same; ++i)
              same = std::memcmp(&cwr[i], &GR.wr[static_cast<std::size_t>(m) * n + i], 8) == 0 &&
                     std::memcmp(&cwi[i], &GR.wi[static_cast<std::size_t>(m) * n + i], 8) == 0 &&
                     std::memcmp(&crad[i], &GR.radius[static_cast<std::size_t>(m) * n + i], 8) == 0;
            cpu_bits_eq += same;
            bool realpole = false;
            for (int i = 0; i < n; ++i) realpole = realpole || S.p[static_cast<std::size_t>(m) * n + i].imag() == 0.0;
            if (!realpole) { ++cpu_acc_nr; cpu_bits_nr += same; }
            if (R.sweeps < co.kick_sweep) { ++cpu_acc_lowsw; cpu_bits_lowsw += same; }
          }
        }
      }
      // time: whole set repeatedly for at least 0.5 s, per-matrix median over passes
      std::vector<double> passes;
      const auto tstart = Clock::now();
      do {
        const auto t0 = Clock::now();
        for (int m = 0; m < K; ++m)
          eacpu::solve(n, &S.p[static_cast<std::size_t>(m) * n], &S.r[static_cast<std::size_t>(m) * n], S.D[m], co, work, cwr.data(), cwi.data(), crad.data());
        passes.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
      } while (std::chrono::duration<double>(Clock::now() - tstart).count() < 0.5 || passes.size() < 3);
      us_cpu = 1e6 * median(passes) / K;
      // the CPU dense port (the same code as the GPU dense kernel), one thread, on the same K matrices
      {
        std::vector<double> A(S.H), W1(static_cast<std::size_t>(K) * n), W2(W1.size());
        std::vector<int> inf(K);
        std::vector<double> dp;
        const auto ts = Clock::now();
        do {
          std::copy(S.H.begin(), S.H.end(), A.begin());
          const auto t0 = Clock::now();
          lapack_cpp::dgeev_eigvals_batched(K, n, A.data(), n, static_cast<std::ptrdiff_t>(nn), W1.data(), W2.data(), n, inf.data(), 1);
          dp.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
        } while (std::chrono::duration<double>(Clock::now() - ts).count() < 0.5 || dp.size() < 3);
        us_cpu_dense = 1e6 * median(dp) / K;
      }
    }

    std::printf("[%s] source %s, n=%d, %d distinct matrices (timing batch %d%s)\n", S.label.c_str(), S.source.c_str(), n, K, Bt,
                Bt > K ? ", replicated" : "");
    std::printf("  EA16: accepted %d, status1 %d, status2 %d | EA%d: accepted %d, status1 %d, status2 %d | dense info!=0: %d\n", acc16, s1_16,
                s2_16, sweeps2, acc2, s1_2, s2_2, dnz);
    std::printf("  sweeps16 med/p95/max %.0f/%.0f/%.0f; bound16 med/max %.2e/%.2e; routes (16 sweeps) EA %d, st1 %d, st2 %d, smallD %d, invalid %d\n",
                q(sw16, .5), q(sw16, .95), q(sw16, 1), q(b16, .5), q(b16, 1), rc[0], rc[1], rc[2], rc[3], rc[4]);
    std::printf("  EA vs dense (accepted): max rel diff %.2e, %d above 1e-8, max diff/tol %.3f, %d outside tolerance\n", diff_max, over8, tolr_max, nviol);
    if (n_ref)
      std::printf("  vs 50-digit references (%d matrices): EA median/max rel err %.2e/%.2e, dense %.2e/%.2e, driver max %.2e; true zero outside the disc: %d, max err/radius %.3f\n",
                  n_ref, q(ea_err, .5), q(ea_err, 1), q(dn_err, .5), q(dn_err, 1), drv_err_max, incl_viol, incl_ratio_max);
    std::printf("  us/matrix (batch %d): EA16 %.2f, EA%d %.2f, dense %.2f, driver16 %.2f, driver%d %.2f", Bt, us_ea16, sweeps2, us_ea2, us_dense, us_drv16, sweeps2, us_drv2);
    if (do_cpu) std::printf(" | CPU EA 1 thread %.1f (status equal %d/%d, bit-identical accepted %d/%d; without real poles %d/%d; accepted in < %d sweeps %d/%d) | CPU dense port 1 thread %.1f", us_cpu, cpu_status_eq, K, cpu_bits_eq, cpu_acc, cpu_bits_nr, cpu_acc_nr, 4, cpu_bits_lowsw, cpu_acc_lowsw, us_cpu_dense);
    std::printf("\n  end to end, host pointers (us/matrix): dense GPU %.2f, dense CPU+GPU hybrid %.2f, EA driver %.2f, EA driver without H %.2f\n", us_e2e_dense, us_hybrid, us_e2e_drv, us_e2e_drv_noh);
    std::fflush(stdout);
    if (csv) {
      std::fprintf(csv, "%s,%s,\"%s\",%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%.3e,%.3e,%.3e,%.3e,%.3e,%d,%d,%d,%d,%d,%d,%.3e,%d,%.4g,%d,%d,%.3e,%.3e,%.3e,%.3e,%.3e,%.3e,%.3e,%d,%.4g,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%d,%d,%d,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f\n",
                   S.label.c_str(), S.source.c_str(), prop.name, build, n, K, Bt, sweeps2, acc16, s1_16, s2_16, acc2, s1_2, s2_2,
                   q(sw16, .5), q(sw16, .95), q(sw16, 1), q(sw2, .5), q(sw2, .95), q(sw2, 1), q(b16, .5), q(b16, .95), q(b16, 1),
                   q(b2v, 1), q(be16, 1), dnz, rc[0], rc[1], rc[2], rc[3], rc[4], diff_max, over8, tolr_max, nviol, n_ref,
                   n_ref ? q(ea_err, .5) : 0.0, n_ref ? q(ea_err, 1) : 0.0, n_ref ? q(dn_err, .5) : 0.0, n_ref ? q(dn_err, 1) : 0.0,
                   drv_err_max, ea_nerr_max, dn_nerr_max, incl_viol, incl_ratio_max, us_ea16, us_ea2, us_dense, us_drv16, us_drv2,
                   us_cpu, us_cpu_dense, cpu_status_eq, cpu_bits_eq, cpu_acc, cpu_bits_nr, cpu_acc_nr, cpu_bits_lowsw, cpu_acc_lowsw,
                   us_e2e_dense, us_hybrid, us_e2e_drv, us_e2e_drv_noh);
      std::fflush(csv);
    }
    if (!dump_dir.empty()) {
      // long-format dump of the first dump_count matrices, the format of bench_ea --dump (input of scripts/ea_truth.py)
      std::filesystem::create_directories(dump_dir);
      const std::string dp = dump_dir + "/" + S.label + ".csv";
      std::FILE* f = std::fopen(dp.c_str(), "w");
      if (!f) { std::perror(dp.c_str()); return 2; }
      std::fprintf(f, "matrix,field,index,re,im\n");
      for (int m = 0; m < std::min(dump_count, K); ++m) {
        const std::size_t o = static_cast<std::size_t>(m) * n;
        for (int k = 0; k < n; ++k) std::fprintf(f, "%d,p,%d,%.17g,%.17g\n", m, k, S.p[o + k].real(), S.p[o + k].imag());
        for (int k = 0; k < n; ++k) std::fprintf(f, "%d,r,%d,%.17g,%.17g\n", m, k, S.r[o + k].real(), S.r[o + k].imag());
        std::fprintf(f, "%d,D,0,%.17g,0\n", m, S.D[m]);
        for (int k = 0; k < n; ++k) std::fprintf(f, "%d,ea,%d,%.17g,%.17g\n", m, k, A16.wr[o + k], A16.wi[o + k]);
        std::fprintf(f, "%d,ea_status,0,%d,0\n", m, A16.status[m]);
        std::fprintf(f, "%d,ea_bound,0,%.17g,0\n", m, A16.bound[m]);
        std::fprintf(f, "%d,ea_sweeps,0,%d,0\n", m, A16.sweeps[m]);
        for (int k = 0; k < n; ++k) std::fprintf(f, "%d,dgeev,%d,%.17g,%.17g\n", m, k, dwr[o + k], dwi[o + k]);
        std::fprintf(f, "%d,dgeev_info,0,%d,0\n", m, dinfo[m]);
      }
      std::fclose(f);
    }
    if (per) {
      for (int m = 0; m < K; ++m)
        std::fprintf(per, "%s,%d,%d,%.17g,%d,%d,%d,%.3e,%.3e,%d,%d,%.3e,%d,%d,%.3e,%.4g,%.3e,%.3e,%.3e,%.4g,%.3e,%.3e,%.4g,%.4g\n", S.label.c_str(), m, n,
                     S.D[m], S.flags[m], A16.status[m], A16.sweeps[m], A16.bound[m], A16.berr[m], A2.status[m], A2.sweeps[m], A2.bound[m],
                     dinfo[m], route16[m], m_diff[m], m_tolr[m], m_eaerr[m], m_dnerr[m], m_drverr[m], m_incl[m], m_minz[m], m_pred[m], m_kap[m], m_hn[m]);
      std::fflush(per);
    }
  }
  if (csv) std::fclose(csv);
  if (per) std::fclose(per);
  return 0;
}
