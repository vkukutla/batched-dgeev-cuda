// bench_ea_rigor: cost and tightness of the rigorous (directed-rounding) EA certificate against the original
// log/exp certificate (a verbatim copy of the original kernel in bench/legacy/, namespace ea_legacy).
//
// For every configuration (n x band x residue scale x real-pole fraction x d) one batch is generated with
// tests/common/dpr1_util.hpp (same matrices as bench_ea) and run through
//   legacy_cert / legacy_nocert   the original kernel (relative freeze, log/exp certificate, n*1.000001 factor)
//   new_cert / new_nocert         the current kernel (backward-error stop, conjugate symmetrisation, rigorous certificate)
//   new_cert_nosym                the current kernel with opt.symmetrize = false
// All data device resident; warm-up then the median of --reps host-timed runs (microseconds per matrix).
// Reported: statuses (acc / st1 / st2) of both kernels, how many matrices only one of them accepts, the median
// and maximum certified relative bound of both (over matrices accepted by both) and the median of
// bound_new / bound_legacy, sweeps (median / max), and the median structured backward error of the new kernel.
//
//   bench_ea_rigor [--ns 80] [--batch 14400] [--bands lin,log4,wide7] [--scales 1e-3,1e-1,1]
//                  [--real-fracs 0,0.25] [--ds 1] [--reps 7] [--max-sweeps 16] [--csv FILE]
#if defined(_MSC_VER) && !defined(__clang__)
#define __attribute__(x)
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "dpr1_eigvals_ea.cuh"
#include "dpr1_util.hpp"
#include "legacy/dpr1_eigvals_ea_legacy.cuh"

namespace lcu = lapack_cpp::cuda;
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
}  // namespace

int main(int argc, char** argv) {
  std::vector<int> ns = {80};
  int batch = 14400, reps = 7;
  std::vector<std::string> bands = {"lin", "log4", "wide7"};
  std::vector<double> scales = {1e-3, 1e-1, 1.0}, fracs = {0.0, 0.25}, ds = {1.0};
  std::string csv_path;
  int max_sweeps = 16;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); }
      return argv[++i];
    };
    if (a == "--ns") { ns.clear(); for (auto& s : split(need())) ns.push_back(std::atoi(s.c_str())); }
    else if (a == "--batch") batch = std::atoi(need().c_str());
    else if (a == "--bands") bands = split(need());
    else if (a == "--scales") { scales.clear(); for (auto& s : split(need())) scales.push_back(std::atof(s.c_str())); }
    else if (a == "--real-fracs") { fracs.clear(); for (auto& s : split(need())) fracs.push_back(std::atof(s.c_str())); }
    else if (a == "--ds") { ds.clear(); for (auto& s : split(need())) ds.push_back(std::atof(s.c_str())); }
    else if (a == "--reps") reps = std::atoi(need().c_str());
    else if (a == "--max-sweeps") max_sweeps = std::atoi(need().c_str());
    else if (a == "--csv") csv_path = need();
    else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
  }
  std::vector<gen::Band> band_ids;
  for (const std::string& b : bands) {
    if (b == "lin") band_ids.push_back(gen::Band::Lin);
    else if (b == "log4") band_ids.push_back(gen::Band::Log4);
    else if (b == "wide7") band_ids.push_back(gen::Band::Wide7);
    else { std::fprintf(stderr, "unknown band %s\n", b.c_str()); return 2; }
  }
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  const char* build =
#ifdef BENCH_BITBUILD
      "fmad=false";
#else
      "fmad=true";
#endif
  std::printf("bench_ea_rigor: %s (sm_%d%d); build %s; batch %d; warm-up 1 + median of %d; max_sweeps %d\n", prop.name,
              prop.major, prop.minor, build, batch, reps, max_sweeps);
  std::FILE* csv = nullptr;
  if (!csv_path.empty()) {
    std::FILE* probe = std::fopen(csv_path.c_str(), "r");
    const bool fresh = probe == nullptr;
    if (probe) std::fclose(probe);
    csv = std::fopen(csv_path.c_str(), "a");
    if (fresh)
      std::fprintf(csv, "gpu,build,n,batch,band,s,real_frac,d,us_legacy_cert,us_legacy_nocert,us_new_cert,us_new_nocert,"
                        "us_new_cert_nosym,acc_legacy,acc_new,st1_legacy,st2_legacy,st1_new,st2_new,only_legacy,only_new,"
                        "bound_med_legacy,bound_max_legacy,bound_med_new,bound_max_new,ratio_med,ratio_max,sweeps_med_new,"
                        "sweeps_max_new,berr_med_new\n");
  }
  std::printf("%4s %-26s | %8s %8s %8s %8s %8s | %5s %5s %5s %5s %5s %5s | %8s %8s %8s | %6s %5s\n", "n", "config",
              "leg_cert", "leg_nocr", "new_cert", "new_nocr", "new_nsym", "accL", "accN", "st1N", "st2N", "onlyL", "onlyN",
              "bndmedL", "bndmedN", "ratio", "swmed", "swmax");
  for (int n : ns)
    for (gen::Band band : band_ids)
      for (double s : scales)
        for (double rf : fracs)
          for (double dv : ds) {
            dpr1u::Config c;
            c.band = band; c.s = s; c.real_frac = rf; c.d = dv;
            const dpr1u::Batch b = dpr1u::make_batch(c, n, batch);
            const std::size_t cn = static_cast<std::size_t>(n) * batch;
            double2 *p, *r, *z, *z2;
            double *D, *bd, *bd2, *be, *rad;
            int *st, *sw, *st2, *sw2;
            CK(cudaMalloc(&p, cn * sizeof(double2))); CK(cudaMalloc(&r, cn * sizeof(double2)));
            CK(cudaMalloc(&z, cn * sizeof(double2))); CK(cudaMalloc(&z2, cn * sizeof(double2)));
            CK(cudaMalloc(&D, batch * sizeof(double))); CK(cudaMalloc(&bd, batch * sizeof(double)));
            CK(cudaMalloc(&bd2, batch * sizeof(double))); CK(cudaMalloc(&be, batch * sizeof(double)));
            CK(cudaMalloc(&rad, cn * sizeof(double)));
            CK(cudaMalloc(&st, batch * sizeof(int))); CK(cudaMalloc(&sw, batch * sizeof(int)));
            CK(cudaMalloc(&st2, batch * sizeof(int))); CK(cudaMalloc(&sw2, batch * sizeof(int)));
            CK(cudaMemcpy(p, b.p.data(), cn * sizeof(double2), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(r, b.r.data(), cn * sizeof(double2), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(D, b.D.data(), batch * sizeof(double), cudaMemcpyHostToDevice));
            auto timed = [&](auto&& fn) {
              std::vector<double> ts;
              for (int rep = -1; rep < reps; ++rep) {
                CK(cudaDeviceSynchronize());
                const auto t0 = Clock::now();
                fn();
                CK(cudaDeviceSynchronize());
                const double t = std::chrono::duration<double>(Clock::now() - t0).count();
                if (rep >= 0) ts.push_back(t);
              }
              return 1e6 * median(ts) / batch;
            };
            lcu::ea_legacy::Options lo;
            lo.max_sweeps = max_sweeps;
            lo.threads = (n + 31) / 32 * 32;
            lcu::ea::Options no;
            no.max_sweeps = max_sweeps;
            no.threads = lo.threads;
            lcu::ea_legacy::Options lo_nc = lo;
            lo_nc.certify = false;
            lcu::ea::Options no_nc = no, no_ns = no;
            no_nc.certify = false;
            no_ns.symmetrize = false;
            lcu::ea::Outputs out;
            out.z = z2; out.status = st2; out.sweeps = sw2; out.bound = bd2; out.berr = be; out.radius = rad;
            lcu::ea::Outputs out_nb;  // timing without the optional outputs beyond bound
            out_nb.z = z2; out_nb.status = st2; out_nb.sweeps = sw2; out_nb.bound = bd2;
            auto leg = [&]() { CK(lcu::ea_legacy::secular_roots_batched(batch, n, p, r, D, z, st, sw, lo, bd)); };
            auto leg_nc = [&]() { CK(lcu::ea_legacy::secular_roots_batched(batch, n, p, r, D, z, st, sw, lo_nc, nullptr)); };
            auto cur = [&]() { CK(lcu::ea::secular_zeros_batched(batch, n, p, r, D, out_nb, no)); };
            auto cur_nc = [&]() { CK(lcu::ea::secular_zeros_batched(batch, n, p, r, D, out_nb, no_nc)); };
            auto cur_ns = [&]() { CK(lcu::ea::secular_zeros_batched(batch, n, p, r, D, out_nb, no_ns)); };
            const double t_leg = timed(leg), t_leg_nc = timed(leg_nc), t_new = timed(cur), t_new_nc = timed(cur_nc),
                         t_new_ns = timed(cur_ns);
            // statuses and bounds from one run of each (full outputs for the new kernel)
            leg();
            CK(lcu::ea::secular_zeros_batched(batch, n, p, r, D, out, no));
            CK(cudaDeviceSynchronize());
            std::vector<int> hs(batch), hs2(batch), hsw2(batch);
            std::vector<double> hb(batch), hb2(batch), hbe(batch);
            CK(cudaMemcpy(hs.data(), st, batch * sizeof(int), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hs2.data(), st2, batch * sizeof(int), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hsw2.data(), sw2, batch * sizeof(int), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hb.data(), bd, batch * sizeof(double), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hb2.data(), bd2, batch * sizeof(double), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hbe.data(), be, batch * sizeof(double), cudaMemcpyDeviceToHost));
            int accL = 0, accN = 0, s1N = 0, s2N = 0, s1L = 0, s2L = 0, onlyL = 0, onlyN = 0;
            std::vector<double> bl, bn, ratio, sws, bes;
            for (int m = 0; m < batch; ++m) {
              const bool aL = hs[m] == 0, aN = hs2[m] == 0;
              accL += aL; accN += aN; s1N += hs2[m] == 1; s2N += hs2[m] == 2; s1L += hs[m] == 1; s2L += hs[m] == 2;
              onlyL += aL && !aN; onlyN += aN && !aL;
              sws.push_back(hsw2[m]);
              if (aN) bes.push_back(hbe[m]);
              if (aL && aN) { bl.push_back(hb[m]); bn.push_back(hb2[m]); ratio.push_back(hb2[m] / hb[m]); }
            }
            const double bl_med = dpr1u::quantile(bl, 0.5), bl_max = dpr1u::quantile(bl, 1.0),
                         bn_med = dpr1u::quantile(bn, 0.5), bn_max = dpr1u::quantile(bn, 1.0),
                         ra_med = dpr1u::quantile(ratio, 0.5), ra_max = dpr1u::quantile(ratio, 1.0),
                         sw_med = dpr1u::quantile(sws, 0.5), sw_max = dpr1u::quantile(sws, 1.0),
                         be_med = dpr1u::quantile(bes, 0.5);
            char cfg[64];
            std::snprintf(cfg, sizeof cfg, "%s s=%g rf=%g d=%g", dpr1u::band_name(band), s, rf, dv);
            std::printf("%4d %-26s | %8.2f %8.2f %8.2f %8.2f %8.2f | %5d %5d %5d %5d %5d %5d | %8.1e %8.1e %8.2f | %6.0f %5.0f\n", n,
                        cfg, t_leg, t_leg_nc, t_new, t_new_nc, t_new_ns, accL, accN, s1N, s2N, onlyL, onlyN, bl_med, bn_med,
                        ra_med, sw_med, sw_max);
            std::fflush(stdout);
            if (csv) {
              std::fprintf(csv, "\"%s\",%s,%d,%d,%s,%g,%g,%g,%.4f,%.4f,%.4f,%.4f,%.4f,%d,%d,%d,%d,%d,%d,%d,%d,%.3e,%.3e,%.3e,%.3e,%.4g,%.4g,%g,%g,%.3e\n",
                           prop.name, build, n, batch, dpr1u::band_name(band), s, rf, dv, t_leg, t_leg_nc, t_new, t_new_nc,
                           t_new_ns, accL, accN, s1L, s2L, s1N, s2N, onlyL, onlyN, bl_med, bl_max, bn_med, bn_max, ra_med,
                           ra_max, sw_med, sw_max, be_med);
              std::fflush(csv);
            }
            for (void* q : {(void*)p, (void*)r, (void*)z, (void*)z2, (void*)D, (void*)bd, (void*)bd2, (void*)be, (void*)rad,
                            (void*)st, (void*)sw, (void*)st2, (void*)sw2})
              cudaFree(q);
          }
  if (csv) std::fclose(csv);
  std::printf("us/mat = microseconds per matrix, kernel only. accL/accN: accepted by legacy / new kernel; st1N, st2N: new\n"
              "kernel flags; onlyL / onlyN: accepted by exactly one; bndmed: median certified relative bound over matrices\n"
              "accepted by both; ratio: median of bound_new / bound_legacy over those; swmed / swmax: sweeps of the new kernel.\n");
  return 0;
}
