// energy_bench: GPU energy per matrix of the dense kernel and of the Ehrlich-Aberth (EA) kernel, from the energy counter
// of NVML (nvmlDeviceGetTotalEnergyConsumption, millijoules since driver load, whole board) around a timed loop of
// batches, with the power sampled every 50 ms as a cross-check.
//
//   energy_bench --mode dense|ea|ea_dense [--n 80] [--batch 14400] [--storage auto|shared|global] [--s 1] [--secs 20]
//                [--idle-secs 10] [--max-sweeps 16] [--csv FILE] [--tag T]
//
//   dense     dense kernel (library storage policy unless --storage) on the real block form H of the DPR1 batch
//   ea        EA kernel with the inclusion certificate on the (p, r, D) form of the same batch (matrices the certificate
//             flags are NOT passed on: this is the EA kernel alone)
//   ea_dense  the library driver: EA with certificate, then the dense kernel on the flagged matrices
// The DPR1 batch is dpr1u::Config{band lin, residue scale --s, real_frac 0, d 1}; with --s 1 it is the family
// dpr1_lin_s1_d1 of the order-80 benchmark.
//
// Method. 1. idle: the board is idle for --idle-secs and the energy counter is differenced (idle power, includes the board
// regulators, HBM refresh and the driver state). 2. warm-up of 3 s. 3. The measurement loop runs whole batches back to back
// (device API, data resident, one synchronisation per batch) for at least --secs seconds; the energy counter is read before
// the first and after the last batch, with a cudaDeviceSynchronize in front of each read. J per matrix = delta energy /
// matrices; "net" subtracts the idle power x elapsed time. Power, SM clock and temperature are sampled in a thread.
// What it does NOT include: host CPU energy, PCIe transfers (data resident), the GPU's share of the VM's power supply.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>
#include <nvml.h>

#include "dgeev_eigvals_batched.cuh"
#include "dpr1_eigvals_driver.cuh"
#include "dpr1_eigvals_ea.cuh"
#include "dpr1_util.hpp"

namespace lcu = lapack_cpp::cuda;
using Clock = std::chrono::steady_clock;

#define CK(call)                                                                                  \
  do {                                                                                            \
    cudaError_t e_ = (call);                                                                      \
    if (e_ != cudaSuccess) {                                                                      \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, cudaGetErrorString(e_)); \
      std::exit(3);                                                                               \
    }                                                                                             \
  } while (0)
#define NK(call)                                                                                  \
  do {                                                                                            \
    nvmlReturn_t r_ = (call);                                                                     \
    if (r_ != NVML_SUCCESS) {                                                                     \
      std::fprintf(stderr, "NVML error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, nvmlErrorString(r_)); \
      std::exit(3);                                                                               \
    }                                                                                             \
  } while (0)

struct Sampler {
  std::atomic<bool> run{false};
  std::thread th;
  nvmlDevice_t dev;
  std::vector<double> w, clk, temp;
  void start(nvmlDevice_t d) {
    dev = d;
    w.clear(); clk.clear(); temp.clear();
    run = true;
    th = std::thread([this]() {
      while (run) {
        unsigned int mw = 0, c = 0, t = 0;
        if (nvmlDeviceGetPowerUsage(dev, &mw) == NVML_SUCCESS) w.push_back(mw / 1e3);
        if (nvmlDeviceGetClockInfo(dev, NVML_CLOCK_SM, &c) == NVML_SUCCESS) clk.push_back(c);
        if (nvmlDeviceGetTemperature(dev, NVML_TEMPERATURE_GPU, &t) == NVML_SUCCESS) temp.push_back(t);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
    });
  }
  void stop() { run = false; if (th.joinable()) th.join(); }
  static double mean(const std::vector<double>& v) { double s = 0; for (double x : v) s += x; return v.empty() ? 0 : s / v.size(); }
  static double mx(const std::vector<double>& v) { return v.empty() ? 0 : *std::max_element(v.begin(), v.end()); }
};

static double energy_j(nvmlDevice_t d) {
  unsigned long long mj = 0;
  NK(nvmlDeviceGetTotalEnergyConsumption(d, &mj));
  return mj / 1e3;
}

int main(int argc, char** argv) {
  std::string mode = "dense", storage = "auto", csv, tag;
  int n = 80, batch = 14400, max_sweeps = 16;
  double secs = 20, idle_secs = 10, s = 1.0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto nx = [&]() { return i + 1 < argc ? argv[++i] : (char*)"0"; };
    if (a == "--mode") mode = nx();
    else if (a == "--n") n = std::atoi(nx());
    else if (a == "--batch") batch = std::atoi(nx());
    else if (a == "--storage") storage = nx();
    else if (a == "--s") s = std::atof(nx());
    else if (a == "--secs") secs = std::atof(nx());
    else if (a == "--idle-secs") idle_secs = std::atof(nx());
    else if (a == "--max-sweeps") max_sweeps = std::atoi(nx());
    else if (a == "--csv") csv = nx();
    else if (a == "--tag") tag = nx();
    else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
  }
  NK(nvmlInit_v2());
  nvmlDevice_t dev;
  NK(nvmlDeviceGetHandleByIndex_v2(0, &dev));
  char name[96] = "";
  nvmlDeviceGetName(dev, name, sizeof name);
  char drv[96] = "";
  nvmlSystemGetDriverVersion(drv, sizeof drv);
  unsigned int plimit = 0;
  nvmlDeviceGetPowerManagementLimit(dev, &plimit);

  const int nn = n * n;
  dpr1u::Config c;
  c.band = gen::Band::Lin;
  c.s = s;
  c.real_frac = 0.0;
  c.d = 1.0;
  const dpr1u::Batch b = dpr1u::make_batch(c, n, batch);
  const std::size_t cn = (std::size_t)n * batch;
  double2 *p, *r, *z;
  double *D, *bound, *H, *wr, *wi;
  int *status, *sweeps, *info, *route;
  CK(cudaMalloc(&p, cn * sizeof(double2)));
  CK(cudaMalloc(&r, cn * sizeof(double2)));
  CK(cudaMalloc(&z, cn * sizeof(double2)));
  CK(cudaMalloc(&D, batch * sizeof(double)));
  CK(cudaMalloc(&bound, batch * sizeof(double)));
  CK(cudaMalloc(&H, (std::size_t)nn * batch * sizeof(double)));
  CK(cudaMalloc(&wr, cn * sizeof(double)));
  CK(cudaMalloc(&wi, cn * sizeof(double)));
  CK(cudaMalloc(&status, batch * sizeof(int)));
  CK(cudaMalloc(&sweeps, batch * sizeof(int)));
  CK(cudaMalloc(&info, batch * sizeof(int)));
  CK(cudaMalloc(&route, batch * sizeof(int)));
  CK(cudaMemcpy(p, b.p.data(), cn * sizeof(double2), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(r, b.r.data(), cn * sizeof(double2), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(D, b.D.data(), batch * sizeof(double), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(H, b.H.data(), b.H.size() * sizeof(double), cudaMemcpyHostToDevice));

  lcu::Options dopt;
  dopt.storage = storage == "shared" ? lcu::kStorageShared : storage == "global" ? lcu::kStorageGlobal : lcu::kStorageAuto;
  lcu::ea::Options eopt;
  eopt.max_sweeps = max_sweeps;
  eopt.threads = (n + 31) / 32 * 32;
  eopt.certify = true;
  lcu::dpr1::DriverOptions dro;
  dro.ea = eopt;
  dro.dense = dopt;

  auto one_batch = [&]() {
    if (mode == "dense") {
      const int rc = lcu::dgeev_eigvals_batched_device(batch, n, H, n, (std::ptrdiff_t)nn, wr, wi, n, info, dopt);
      if (rc < 0) { std::fprintf(stderr, "dense kernel failed: %d\n", rc); std::exit(3); }
    } else if (mode == "ea") {
      CK(lcu::ea::secular_roots_batched(batch, n, p, r, D, z, status, sweeps, eopt, bound));
    } else if (mode == "ea_dense") {
      const int rc = lcu::dpr1::dpr1_eigvals_batched_device(batch, n, p, r, D, H, n, (std::ptrdiff_t)nn, wr, wi, n, info, route,
                                                            nullptr, nullptr, nullptr, dro);
      if (rc < 0) { std::fprintf(stderr, "driver failed: %d\n", rc); std::exit(3); }
    } else { std::fprintf(stderr, "unknown mode %s\n", mode.c_str()); std::exit(2); }
    CK(cudaDeviceSynchronize());
  };

  Sampler smp;
  // 1. idle
  CK(cudaDeviceSynchronize());
  std::this_thread::sleep_for(std::chrono::seconds(2));
  smp.start(dev);
  const double e_i0 = energy_j(dev);
  const auto ti0 = Clock::now();
  std::this_thread::sleep_for(std::chrono::duration<double>(idle_secs));
  const double e_i1 = energy_j(dev);
  const double dti = std::chrono::duration<double>(Clock::now() - ti0).count();
  smp.stop();
  const double idle_w = (e_i1 - e_i0) / dti, idle_w_samp = Sampler::mean(smp.w);

  // 2. warm-up
  {
    const auto t0 = Clock::now();
    while (std::chrono::duration<double>(Clock::now() - t0).count() < 3.0) one_batch();
  }
  // 3. measurement
  long long matrices = 0;
  smp.start(dev);
  CK(cudaDeviceSynchronize());
  const double e0 = energy_j(dev);
  const auto t0 = Clock::now();
  while (std::chrono::duration<double>(Clock::now() - t0).count() < secs) {
    one_batch();
    matrices += batch;
  }
  CK(cudaDeviceSynchronize());
  const double e1 = energy_j(dev);
  const double dt = std::chrono::duration<double>(Clock::now() - t0).count();
  smp.stop();

  const double dE = e1 - e0;
  const double uj = 1e6 * dE / matrices, uj_net = 1e6 * (dE - idle_w * dt) / matrices;
  std::printf("energy_bench %s: %s (driver %s, power limit %.0f W), mode=%s n=%d batch=%d storage=%s s=%g build %s\n", tag.c_str(),
              name, drv, plimit / 1e3, mode.c_str(), n, batch, storage.c_str(), s,
#ifdef BENCH_BITBUILD
              "fmad=false"
#else
              "fmad=true"
#endif
  );
  std::printf("  idle: %.1f W from the energy counter over %.1f s (mean sampled power %.1f W)\n", idle_w, dti, idle_w_samp);
  std::printf("  run : %lld matrices in %.2f s = %.2f us/matrix; energy %.1f J; mean power %.1f W from the counter, %.1f W sampled (max %.1f W); SM clock mean %.0f MHz; max temperature %.0f C\n",
              matrices, dt, 1e6 * dt / matrices, dE, dE / dt, Sampler::mean(smp.w), Sampler::mx(smp.w), Sampler::mean(smp.clk),
              Sampler::mx(smp.temp));
  std::printf("  energy per matrix: %.2f uJ total, %.2f uJ net of idle power\n", uj, uj_net);
  if (!csv.empty()) {
    std::FILE* f = std::fopen(csv.c_str(), "a");
    if (f) {
      std::fprintf(f, "%s,%s,%d,%d,%s,%g,%lld,%.4f,%.3f,%.3f,%.3f,%.4f,%.4f,%.1f,%.1f\n", tag.c_str(), mode.c_str(), n, batch,
                   storage.c_str(), s, matrices, dt, dE, dE / dt, idle_w, uj, uj_net, Sampler::mean(smp.w), Sampler::mean(smp.clk));
      std::fclose(f);
    }
  }
  nvmlShutdown();
  return 0;
}
