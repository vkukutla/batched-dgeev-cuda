// bench_ea: the Ehrlich-Aberth DPR1 kernel (cuda/dpr1_eigvals_ea.cuh) against the dense
// DGEEV kernel (cuda/dgeev_eigvals_batched.cuh) on synthetic DPR1 matrices.
//
// For every configuration (n x band x residue scale s x real-pole fraction) a batch is
// generated with tests/common/generators.hpp (matrix m uses seed m; configurations that
// coincide with a registered family, e.g. dpr1_lin_s1_d1, use exactly its matrices) in both
// forms: H = A - b c^T / d (real block form, for the dense kernel) and (p, r, D) with the
// conjugate pairs listed explicitly (for the EA kernel). All data is device resident; each
// timed row is a warm-up run, then the median of --reps runs (host wall clock around the
// call and a device synchronisation), reported in microseconds per matrix:
//   ea_cert     EA kernel with the inclusion-disc certificate
//   ea_nocert   EA kernel, convergence test only
//   dense       dense kernel on H (library storage policy "auto")
//   combined    EA with certificate, then the dense kernel on the matrices it flags
//               (status != 0): status copied to the host, flagged indices uploaded, flagged
//               H gathered into a contiguous buffer on the device, dense kernel on it.
// Per configuration it also reports: flagged matrices (status 1 = not converged / not
// distinct, status 2 = certificate failed; and status 1 of the no-certificate run),
// sweeps (median / p95 / max over all matrices), the certified relative error bound
// (median / max over accepted matrices), the largest |EA - dgeev| / |dgeev| over accepted
// matrices (roots matched as sets, greedy nearest), the number of accepted matrices above
// 1e-8, and the number whose difference exceeds bound*|x| + 10 n u ||H||_F kappa
// (kappa = eigenvalue condition number; should be 0).
//
//   bench_ea [--n 80 | --ns 40,80] [--batch 14400] [--bands lin,log4,wide7]
//            [--scales 1e-6,1e-3,1e-2,1e-1,1] [--real-fracs 0,0.25] [--d 1]
//            [--reps 5] [--warmup 1] [--max-sweeps 16] [--tol 1e-14]
//            [--csv FILE] [--dump DIR] [--dump-count 20]
//
//   --dump DIR   for the first --dump-count matrices of every configuration, write
//                DIR/<config>_n<n>.csv in long format, one value per row:
//                  matrix,field,index,re,im
//                field in {p, r, D, ea, ea_status, ea_bound, ea_sweeps, dgeev, dgeev_info};
//                values printed with %.17g (exact round trip), so a script can recompute
//                the roots in high precision (e.g. mpmath) from p, r, D.
// Build: scripts/build.ps1 bench_ea (default FMA build and --fmad=false build; the header line
// says which ran).
#if defined(_MSC_VER) && !defined(__clang__)
#define __attribute__(x)
#endif
#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "dgeev_eigvals_batched.cuh"
#include "dpr1_eigvals_driver.cuh"
#include "dpr1_eigvals_ea.cuh"
#include "dpr1_util.hpp"
#include "lapack_cpp/batched_cpu.hpp"

namespace lcu = lapack_cpp::cuda;
using dpr1u::cplx;
using Clock = std::chrono::steady_clock;

#define CK(call)                                                                                       \
  do {                                                                                                 \
    cudaError_t e_ = (call);                                                                           \
    if (e_ != cudaSuccess) {                                                                           \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, cudaGetErrorString(e_)); \
      std::exit(3);                                                                                    \
    }                                                                                                  \
  } while (0)

namespace {

std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> v;
  std::size_t p = 0;
  while (p <= s.size()) {
    std::size_t e = s.find(',', p);
    if (e == std::string::npos) e = s.size();
    if (e > p) v.push_back(s.substr(p, e - p));
    p = e + 1;
  }
  return v;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[v.size() / 2];
}

struct Dev {
  double2 *p = nullptr, *r = nullptr, *z = nullptr;
  double *D = nullptr, *bound = nullptr, *H = nullptr, *wr = nullptr, *wi = nullptr;
  int *status = nullptr, *sweeps = nullptr, *info = nullptr, *route = nullptr;
  void alloc(int n, int B) {
    const std::size_t cn = static_cast<std::size_t>(n) * B, nn = static_cast<std::size_t>(n) * n;
    CK(cudaMalloc(&p, cn * sizeof(double2)));
    CK(cudaMalloc(&r, cn * sizeof(double2)));
    CK(cudaMalloc(&z, cn * sizeof(double2)));
    CK(cudaMalloc(&D, B * sizeof(double)));
    CK(cudaMalloc(&bound, B * sizeof(double)));
    CK(cudaMalloc(&H, nn * B * sizeof(double)));
    CK(cudaMalloc(&wr, cn * sizeof(double)));
    CK(cudaMalloc(&wi, cn * sizeof(double)));
    CK(cudaMalloc(&status, B * sizeof(int)));
    CK(cudaMalloc(&sweeps, B * sizeof(int)));
    CK(cudaMalloc(&info, B * sizeof(int)));
    CK(cudaMalloc(&route, B * sizeof(int)));
  }
  void release() {
    for (void* q : {(void*)p, (void*)r, (void*)z, (void*)D, (void*)bound, (void*)H, (void*)wr, (void*)wi,
                    (void*)status, (void*)sweeps, (void*)info, (void*)route})
      cudaFree(q);
    *this = Dev();
  }
};

}  // namespace

int main(int argc, char** argv) {
  std::vector<int> ns = {80};
  int batch = 14400, reps = 5, warmup = 1, dump_count = 20;
  std::vector<std::string> bands = {"lin", "log4", "wide7"};
  std::vector<double> scales = {1e-6, 1e-3, 1e-2, 1e-1, 1.0};
  std::vector<double> fracs = {0.0, 0.25};
  double dval = 1.0;
  std::string csv_path, dump_dir;
  lcu::ea::Options eopt;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); }
      return argv[++i];
    };
    if (a == "--n") ns = {std::atoi(need().c_str())};
    else if (a == "--ns") { ns.clear(); for (auto& s : split(need())) ns.push_back(std::atoi(s.c_str())); }
    else if (a == "--batch") batch = std::atoi(need().c_str());
    else if (a == "--bands") bands = split(need());
    else if (a == "--scales") { scales.clear(); for (auto& s : split(need())) scales.push_back(std::atof(s.c_str())); }
    else if (a == "--real-fracs") { fracs.clear(); for (auto& s : split(need())) fracs.push_back(std::atof(s.c_str())); }
    else if (a == "--d") dval = std::atof(need().c_str());
    else if (a == "--reps") reps = std::atoi(need().c_str());
    else if (a == "--warmup") warmup = std::atoi(need().c_str());
    else if (a == "--max-sweeps") eopt.max_sweeps = std::atoi(need().c_str());
    else if (a == "--tol") eopt.tol = std::atof(need().c_str());
    else if (a == "--csv") csv_path = need();
    else if (a == "--dump") { dump_dir = need(); std::filesystem::create_directories(dump_dir); }
    else if (a == "--dump-count") dump_count = std::atoi(need().c_str());
    else if (a == "--help" || a == "-h") {
      std::printf("usage: bench_ea [--n N | --ns N1,N2] [--batch B] [--bands lin,log4,wide7] [--scales 1e-6,1e-3,1e-2,1e-1,1]\n"
                  "                [--real-fracs 0,0.25] [--d 1] [--reps 5] [--warmup 1] [--max-sweeps 16] [--tol 1e-14]\n"
                  "                [--csv FILE] [--dump DIR] [--dump-count 20]\n");
      return 0;
    } else { std::fprintf(stderr, "unknown argument %s (try --help)\n", a.c_str()); return 2; }
  }
  if (reps < 1) reps = 1;
  std::vector<gen::Band> band_ids;
  for (const std::string& b : bands) {
    if (b == "lin") band_ids.push_back(gen::Band::Lin);
    else if (b == "log4") band_ids.push_back(gen::Band::Log4);
    else if (b == "log4norm") band_ids.push_back(gen::Band::Log4Norm);
    else if (b == "wide7") band_ids.push_back(gen::Band::Wide7);
    else { std::fprintf(stderr, "unknown band %s (lin, log4, log4norm, wide7)\n", b.c_str()); return 2; }
  }

  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  int fp64_ratio = 0;
  cudaDeviceGetAttribute(&fp64_ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, 0);
  const char* build =
#ifdef BENCH_BITBUILD
      "fmad=false";
#else
      "fmad=true";
#endif
  std::printf("bench_ea: %s (sm_%d%d, %d SMs, FP32:FP64 = %d:1); build %s; batch %d; warm-up %d + median of %d; "
              "max_sweeps %d, tol %g\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount, fp64_ratio, build, batch, warmup, reps,
              eopt.max_sweeps, eopt.tol);

  std::FILE* csv = nullptr;
  if (!csv_path.empty()) {
    std::FILE* probe = std::fopen(csv_path.c_str(), "r");
    const bool fresh = probe == nullptr;
    if (probe) std::fclose(probe);
    csv = std::fopen(csv_path.c_str(), "a");
    if (!csv) { std::perror(csv_path.c_str()); return 2; }
    if (fresh)
      std::fprintf(csv, "gpu,build,n,batch,band,s,real_frac,d,family,us_ea_cert,us_ea_nocert,us_dense,us_combined,"
                        "status1,status2,status1_nocert,flagged,sweeps_med,sweeps_p95,sweeps_max,bound_med,bound_max,"
                        "maxrel_accepted,accepted_over_1e8,tol_violations,dense_info_nonzero\n");
  }
  std::printf("%4s %-30s %9s %9s %9s %9s | %6s %6s %6s | %5s %5s %5s | %8s %8s | %9s %6s %4s\n", "n", "config",
              "ea_cert", "ea_nocrt", "dense", "combined", "st1", "st2", "st1nc", "swmed", "swp95", "swmax", "bnd_med",
              "bnd_max", "maxrel", ">1e-8", "viol");
  std::printf("%4s %-30s %9s %9s %9s %9s |\n", "", "", "us/mat", "us/mat", "us/mat", "us/mat");

  for (int n : ns) {
    Dev d;
    d.alloc(n, batch);
    lcu::ea::Options oc = eopt, onc = eopt;
    oc.threads = onc.threads = (n + 31) / 32 * 32;
    oc.certify = true;
    onc.certify = false;
    lcu::Options dopt;  // auto storage
    const std::ptrdiff_t nn = static_cast<std::ptrdiff_t>(n) * n;
    for (gen::Band band : band_ids)
      for (double s : scales)
        for (double rf : fracs) {
          dpr1u::Config c;
          c.band = band;
          c.s = s;
          c.real_frac = rf;
          c.d = dval;
          const dpr1u::Batch b = dpr1u::make_batch(c, n, batch);
          const std::size_t cn = static_cast<std::size_t>(n) * batch;
          CK(cudaMemcpy(d.p, b.p.data(), cn * sizeof(double2), cudaMemcpyHostToDevice));
          CK(cudaMemcpy(d.r, b.r.data(), cn * sizeof(double2), cudaMemcpyHostToDevice));
          CK(cudaMemcpy(d.D, b.D.data(), batch * sizeof(double), cudaMemcpyHostToDevice));
          CK(cudaMemcpy(d.H, b.H.data(), b.H.size() * sizeof(double), cudaMemcpyHostToDevice));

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
            return 1e6 * median(ts) / batch;
          };
          auto ea_cert = [&]() { CK(lcu::ea::secular_roots_batched(batch, n, d.p, d.r, d.D, d.z, d.status, d.sweeps, oc, d.bound)); };
          auto ea_nocert = [&]() { CK(lcu::ea::secular_roots_batched(batch, n, d.p, d.r, d.D, d.z, d.status, d.sweeps, onc, nullptr)); };
          auto dense = [&](const double* A, int cnt) {
            const int rc = lcu::dgeev_eigvals_batched_device(cnt, n, A, n, nn, d.wr, d.wi, n, d.info, dopt);
            if (rc < 0) { std::fprintf(stderr, "dense kernel failed: %d\n", rc); std::exit(3); }
          };
          // combined = the library driver: EA with certificate, then the dense kernel (on the H supplied) for the
          // flagged matrices (cuda/dpr1_eigvals_driver.cuh; this used to be a k_gather in this file).
          lcu::dpr1::DriverOptions drv;
          drv.ea = oc;
          drv.dense = dopt;
          auto combined = [&]() {
            const int rc = lcu::dpr1::dpr1_eigvals_batched_device(batch, n, d.p, d.r, d.D, d.H, n, nn, d.wr, d.wi, n, d.info,
                                                                  d.route, nullptr, nullptr, nullptr, drv);
            if (rc < 0) { std::fprintf(stderr, "driver failed: %d\n", rc); std::exit(3); }
          };

          // nocert first: its status (st1nc) is read before the other runs overwrite it
          const double t_nc = timed(ea_nocert);
          std::vector<int> st_nc(batch);
          std::vector<cplx> z_nc(cn);
          CK(cudaMemcpy(st_nc.data(), d.status, batch * sizeof(int), cudaMemcpyDeviceToHost));
          CK(cudaMemcpy(z_nc.data(), d.z, cn * sizeof(double2), cudaMemcpyDeviceToHost));
          const double t_comb = timed(combined);
          int last_flagged = 0;
          {
            std::vector<int> hr(batch);
            CK(cudaMemcpy(hr.data(), d.route, batch * sizeof(int), cudaMemcpyDeviceToHost));
            for (int m = 0; m < batch; ++m) last_flagged += hr[m] != 0;
          }
          const double t_dense = timed([&]() { dense(d.H, batch); });
          std::vector<double> wr(cn), wi(cn);
          std::vector<int> info(batch);
          CK(cudaMemcpy(wr.data(), d.wr, cn * sizeof(double), cudaMemcpyDeviceToHost));
          CK(cudaMemcpy(wi.data(), d.wi, cn * sizeof(double), cudaMemcpyDeviceToHost));
          CK(cudaMemcpy(info.data(), d.info, batch * sizeof(int), cudaMemcpyDeviceToHost));
          const double t_cert = timed(ea_cert);
          std::vector<cplx> z(cn);
          std::vector<int> st(batch), sw(batch);
          std::vector<double> bd(batch);
          CK(cudaMemcpy(z.data(), d.z, cn * sizeof(double2), cudaMemcpyDeviceToHost));
          CK(cudaMemcpy(st.data(), d.status, batch * sizeof(int), cudaMemcpyDeviceToHost));
          CK(cudaMemcpy(sw.data(), d.sweeps, batch * sizeof(int), cudaMemcpyDeviceToHost));
          CK(cudaMemcpy(bd.data(), d.bound, batch * sizeof(double), cudaMemcpyDeviceToHost));

          // ---- accuracy of the accepted matrices against dgeev (all host threads) ----
          std::vector<cplx> lam(cn);
          for (std::size_t i = 0; i < cn; ++i) lam[i] = cplx(wr[i], wi[i]);
          std::vector<double> rel(batch, -1.0);
          std::vector<char> viol(batch, 0);
          const double u = DBL_EPSILON / 2;
          lapack_cpp::parallel_for_dynamic(batch, lapack_cpp::batched_cpu_plan(batch, n, 0).workers, 8, [&](int, int m) {
            if (st[m] != 0 || info[m] != 0) return;
            const std::size_t o = static_cast<std::size_t>(m) * n;
            std::vector<int> perm;
            std::vector<double> dist;
            dpr1u::match_sets(n, &z[o], &lam[o], perm, dist);
            double mx = 0.0;
            bool bad = false;
            for (int i = 0; i < n; ++i) {
              const cplx l = lam[o + perm[i]];
              mx = std::max(mx, dist[i] / std::abs(l));
              const double kap = dpr1u::eig_cond(n, &b.p[o], &b.bp[o], &b.cp[o], l);
              const double tol = bd[m] * std::abs(z[o + i]) + 10.0 * n * u * b.hnorm[m] * kap;
              if (tol < HUGE_VAL && !(dist[i] <= tol)) bad = true;
            }
            rel[m] = mx;
            viol[m] = bad;
          });
          int s1 = 0, s2 = 0, s1nc = 0, over8 = 0, nviol = 0, dinfo = 0;
          double maxrel = 0.0;
          std::vector<double> sweeps_all, bounds;
          for (int m = 0; m < batch; ++m) {
            s1 += st[m] == 1;
            s2 += st[m] == 2;
            s1nc += st_nc[m] != 0;
            dinfo += info[m] != 0;
            sweeps_all.push_back(sw[m]);
            if (st[m] == 0) bounds.push_back(bd[m]);
            if (rel[m] >= 0) {
              maxrel = std::max(maxrel, rel[m]);
              over8 += rel[m] > 1e-8;
            }
            nviol += viol[m];
          }
          const double sw_med = dpr1u::quantile(sweeps_all, 0.5), sw_p95 = dpr1u::quantile(sweeps_all, 0.95),
                       sw_max = dpr1u::quantile(sweeps_all, 1.0);
          const double b_med = dpr1u::quantile(bounds, 0.5), b_max = dpr1u::quantile(bounds, 1.0);
          char cfg[96];
          std::snprintf(cfg, sizeof cfg, "%s s=%g rf=%g", dpr1u::band_name(band), s, rf);
          std::printf("%4d %-30s %9.2f %9.2f %9.2f %9.2f | %6d %6d %6d | %5.0f %5.0f %5.0f | %8.1e %8.1e | %9.2e %6d %4d\n",
                      n, cfg, t_cert, t_nc, t_dense, t_comb, s1, s2, s1nc, sw_med, sw_p95, sw_max, b_med, b_max, maxrel,
                      over8, nviol);
          if (dinfo) std::printf("     (dense kernel: %d matrices with info != 0 skipped in the comparison)\n", dinfo);
          if (last_flagged != s1 + s2)
            std::printf("     (note: combined run flagged %d, certificate run %d)\n", last_flagged, s1 + s2);
          std::fflush(stdout);
          if (csv) {
            std::fprintf(csv, "\"%s\",%s,%d,%d,%s,%g,%g,%g,%s,%.4f,%.4f,%.4f,%.4f,%d,%d,%d,%d,%g,%g,%g,%.3e,%.3e,%.3e,%d,%d,%d\n",
                         prop.name, build, n, batch, dpr1u::band_name(band), s, rf, dval, b.name.c_str(), t_cert, t_nc,
                         t_dense, t_comb, s1, s2, s1nc, s1 + s2, sw_med, sw_p95, sw_max, b_med, b_max, maxrel, over8,
                         nviol, dinfo);
            std::fflush(csv);
          }
          if (!dump_dir.empty()) {
            char path[512];
            std::snprintf(path, sizeof path, "%s/%s_n%d.csv", dump_dir.c_str(), b.name.c_str(), n);
            std::FILE* f = std::fopen(path, "w");
            if (!f) { std::perror(path); return 2; }
            std::fprintf(f, "matrix,field,index,re,im\n");
            const int K = std::min(dump_count, batch);
            for (int m = 0; m < K; ++m) {
              const std::size_t o = static_cast<std::size_t>(m) * n;
              for (int k = 0; k < n; ++k) std::fprintf(f, "%d,p,%d,%.17g,%.17g\n", m, k, b.p[o + k].real(), b.p[o + k].imag());
              for (int k = 0; k < n; ++k) std::fprintf(f, "%d,r,%d,%.17g,%.17g\n", m, k, b.r[o + k].real(), b.r[o + k].imag());
              std::fprintf(f, "%d,D,0,%.17g,0\n", m, b.D[m]);
              for (int k = 0; k < n; ++k) std::fprintf(f, "%d,ea,%d,%.17g,%.17g\n", m, k, z[o + k].real(), z[o + k].imag());
              std::fprintf(f, "%d,ea_status,0,%d,0\n", m, st[m]);
              std::fprintf(f, "%d,ea_bound,0,%.17g,0\n", m, bd[m]);
              std::fprintf(f, "%d,ea_sweeps,0,%d,0\n", m, sw[m]);
              for (int k = 0; k < n; ++k) std::fprintf(f, "%d,dgeev,%d,%.17g,%.17g\n", m, k, wr[o + k], wi[o + k]);
              std::fprintf(f, "%d,dgeev_info,0,%d,0\n", m, info[m]);
            }
            std::fclose(f);
          }
        }
    d.release();
  }
  std::printf("us/mat: microseconds per matrix, kernel only (device-resident data). st1/st2: EA flags with the\n"
              "certificate (not converged / certificate failed); st1nc: flags without it. maxrel: max |EA - dgeev| /\n"
              "|dgeev| over accepted matrices; >1e-8: accepted matrices above 1e-8; viol: accepted matrices outside\n"
              "bound*|x| + 10 n u ||H||_F kappa, i.e. the EA error bound plus dgeev's first-order error bound\n"
              "(matrices counted in >1e-8 with viol = 0 differ by no more than dgeev's own error allows).\n");
  if (csv) std::fclose(csv);
  return 0;
}
