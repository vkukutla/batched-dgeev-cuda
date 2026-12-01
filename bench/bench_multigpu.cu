// bench_multigpu: timing of the multi-GPU scheduler (virtual devices on one physical GPU) and of the hybrid CPU+GPU call.
//
//   bench_multigpu [--n 80] [--batches 14400,7260] [--reps 5] [--rest 4] [--sustained-secs 30]
//            [--rows virtual,single,cpu,hybrid,real] [--hybrid-threads T] [--cpu-threads T (0 = all)] [--chunk C] [--chunk-min C]
//
// Method as bench_gpu_eigvals: ONE set of DPR1 matrices (family dpr1_lin_s1_d1, seed = matrix index); warm-up run, then
// the median of --reps runs (min and max printed); GPU clock sampled once a second with nvidia-smi while each row runs;
// CPU rows: burst (one pass after --rest seconds of idle, median of --reps) and sustained (back-to-back passes for
// --sustained-secs, median/first/last). All times are end to end (host pointers in, host pointers out), per matrix.
// Virtual devices share ONE physical GPU, so the G rows measure scheduling overhead only.
//
// Rows for real multi-GPU machines (scripts/cloud/sar_stages.sh, stage sar_multigpu):
//   real         strong scaling G = 1, 2, 4, ... physical GPUs (devices 0..G-1) at fixed B
//   chunks       tail effects: the largest chunk swept over --chunk-sweep (0 = library default) on 1 GPU and on all
//                visible GPUs; per device: matrices, chunks; the spread of the device shares shows the tail
//   hybrid_real  hybrid CPU+GPU with all visible GPUs (work stealing, burst and sustained)
// --gen FAMILY  generator family (default dpr1_lin_s1_d1; random = random_normal)
// --digest      after each row one extra pass with poisoned outputs; a 64-bit FNV-1a digest of the bits of wr, wi and
//               info is printed ("digest <row> B=... <hex> <same|DIFFERENT> as CPU") and compared with the CPU core
//               (lapack_cpp::dgeev_eigvals_batched, this binary) on the same matrices. Equal digests = bit-identical output.
#if defined(_MSC_VER) && !defined(__clang__)
#define __attribute__(x)
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>
#include "dgeev_eigvals_batched.cuh"
#include "dgeev_eigvals_multigpu.cuh"
#include "generators.hpp"
#include "lapack_cpp/batched_cpu.hpp"

namespace lcu = lapack_cpp::cuda;
using Clock = std::chrono::steady_clock;

static double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }
static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

#ifdef _WIN32
#define SMI_POPEN _popen
#define SMI_PCLOSE _pclose
#define SMI_DEVNULL "nul"
#else
#define SMI_POPEN popen
#define SMI_PCLOSE pclose
#define SMI_DEVNULL "/dev/null"
#endif

struct ClockSampler {
  std::atomic<bool> run{false};
  std::thread th;
  std::vector<double> sm, pw, temp;
  void start() {
    sm.clear(); pw.clear(); temp.clear();
    run = true;
    th = std::thread([this]() {
      while (run) {
        std::FILE* p = SMI_POPEN("nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader,nounits 2>" SMI_DEVNULL, "r");
        if (p) {
          double a = 0, b = 0, c = 0;
          if (std::fscanf(p, " %lf , %lf , %lf", &a, &b, &c) == 3) { sm.push_back(a); pw.push_back(b); temp.push_back(c); }
          SMI_PCLOSE(p);
        }
        for (int i = 0; i < 5 && run; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
      }
    });
  }
  std::string stop() {
    run = false;
    if (th.joinable()) th.join();
    if (sm.empty()) return "clk n/a";
    char b[160];
    std::snprintf(b, sizeof b, "SM %.0f MHz (%.0f-%.0f), %.0f W, %.0f C", median(sm), *std::min_element(sm.begin(), sm.end()),
                  *std::max_element(sm.begin(), sm.end()), median(pw), *std::max_element(temp.begin(), temp.end()));
    return b;
  }
};

struct Data {
  int n, B;
  std::vector<double> a, wr, wi;
  std::vector<int> info;
};

// FNV-1a over the bytes of wr, wi (n * B each) and info (B)
static unsigned long long digest64(const Data& d, int B) {
  unsigned long long h = 1469598103934665603ULL;
  auto mix = [&](const void* p, size_t bytes) {
    const unsigned char* c = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < bytes; ++i) { h ^= c[i]; h *= 1099511628211ULL; }
  };
  mix(d.wr.data(), sizeof(double) * (size_t)d.n * B);
  mix(d.wi.data(), sizeof(double) * (size_t)d.n * B);
  mix(d.info.data(), sizeof(int) * (size_t)B);
  return h;
}

int main(int argc, char** argv) {
  int n = 80, reps = 5, cpu_threads = 0, hybrid_threads = 0, chunk = 0, chunk_min = 0;
  double rest = 4, sust = 30;
  std::vector<int> batches{14400, 7260}, chunk_sweep{0, 64, 128, 256, 512, 1024, 2048};
  std::string rows = "virtual,single,cpu,hybrid", genname = "dpr1_lin_s1_d1";
  bool digest = false;
  for (int i = 1; i < argc; ++i) {
    auto is = [&](const char* s) { return !std::strcmp(argv[i], s) && i + 1 < argc; };
    if (is("--n")) n = std::atoi(argv[++i]);
    else if (is("--reps")) reps = std::atoi(argv[++i]);
    else if (is("--rest")) rest = std::atof(argv[++i]);
    else if (is("--sustained-secs")) sust = std::atof(argv[++i]);
    else if (is("--rows")) rows = argv[++i];
    else if (is("--cpu-threads")) cpu_threads = std::atoi(argv[++i]);
    else if (is("--hybrid-threads")) hybrid_threads = std::atoi(argv[++i]);
    else if (is("--chunk")) chunk = std::atoi(argv[++i]);
    else if (is("--chunk-min")) chunk_min = std::atoi(argv[++i]);
    else if (is("--batches")) {
      batches.clear();
      for (char* p = argv[++i]; *p;) { batches.push_back(std::atoi(p)); while (*p && *p != ',') ++p; if (*p == ',') ++p; }
    }
    else if (is("--chunk-sweep")) {
      chunk_sweep.clear();
      for (char* p = argv[++i]; *p;) { chunk_sweep.push_back(std::atoi(p)); while (*p && *p != ',') ++p; if (*p == ',') ++p; }
    }
    else if (is("--gen")) genname = argv[++i];
    else if (!std::strcmp(argv[i], "--digest")) digest = true;
  }
  if (genname == "random") genname = "random_normal";
  if (genname == "dpr1") genname = "dpr1_lin_s1_d1";
  // whole comma-separated tokens, so "hybrid" does not also select "hybrid_real" and "real" not "hybrid_real"
  auto want = [&](const char* r) { return ("," + rows + ",").find("," + std::string(r) + ",") != std::string::npos; };
  if (cpu_threads <= 0) cpu_threads = std::max(1, (int)std::thread::hardware_concurrency());
  const int Bmax = *std::max_element(batches.begin(), batches.end());
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);
  std::printf("bench_multigpu: %s, N=%d, %s, batches max %d, reps %d, hardware threads %u\n", prop.name, n, genname.c_str(), Bmax, reps, std::thread::hardware_concurrency());

  Data d;
  d.n = n;
  d.B = Bmax;
  const gen::Family* fam = nullptr;
  for (const gen::Family& f : gen::families())
    if (f.name == genname) fam = &f;
  if (!fam) { std::fprintf(stderr, "family %s not found\n", genname.c_str()); return 2; }
  const std::ptrdiff_t sa = (std::ptrdiff_t)n * n;
  d.a.resize((size_t)sa * Bmax);
  lapack_cpp::parallel_for_dynamic(Bmax, std::thread::hardware_concurrency(), 1, [&](int, int m) {
    const auto tm = fam->make(n, (std::uint64_t)m);
    std::copy(tm.a.begin(), tm.a.end(), d.a.begin() + (size_t)sa * m);
  });
  d.wr.assign((size_t)n * Bmax, 0.0);
  d.wi = d.wr;
  d.info.assign(Bmax, 0);

  // --digest: CPU core on all Bmax matrices once (outputs are per matrix, so a prefix digest serves every B)
  Data ref;
  if (digest) {
    ref.n = n;
    ref.B = Bmax;
    std::vector<double> work(d.a);
    ref.wr.assign((size_t)n * Bmax, 0.0);
    ref.wi = ref.wr;
    ref.info.assign(Bmax, 0);
    lapack_cpp::dgeev_eigvals_batched(Bmax, n, work.data(), n, sa, ref.wr.data(), ref.wi.data(), n, ref.info.data(), cpu_threads);
    int nz = 0;
    for (int m = 0; m < Bmax; ++m) nz += ref.info[m] != 0;
    std::printf("digest reference: CPU core (this binary), %d threads, info != 0 on %d matrices\n", cpu_threads, nz);
  }
  // one extra pass with poisoned outputs, then the digest of what it wrote, compared with the CPU core
  auto check = [&](const std::string& label, int B, auto&& fn) {
    if (!digest) return;
    std::fill(d.wr.begin(), d.wr.begin() + (size_t)n * B, std::nan(""));
    std::fill(d.wi.begin(), d.wi.begin() + (size_t)n * B, std::nan(""));
    std::fill(d.info.begin(), d.info.begin() + B, -999);
    const int rc = fn(B);
    const unsigned long long h = digest64(d, B), hc = digest64(ref, B);
    std::printf("digest %-48s B=%5d %016llx %s as CPU (%016llx)%s\n", label.c_str(), B, h, h == hc ? "same" : "DIFFERENT", hc,
                rc < 0 ? "  ERROR" : "");
    std::fflush(stdout);
  };

  ClockSampler cs;
  auto time_row = [&](const char* label, int B, auto&& fn) {
    fn(B);  // warm-up
    std::vector<double> t;
    cs.start();
    for (int r = 0; r < reps; ++r) {
      const auto t0 = Clock::now();
      const int rc = fn(B);
      t.push_back(secs(t0, Clock::now()));
      if (rc < 0) std::printf("  ERROR rc=%d\n", rc);
    }
    const std::string clk = cs.stop();
    std::printf("%-44s B=%5d  median %7.1f us/matrix  (min %.1f max %.1f)  %s\n", label, B, 1e6 * median(t) / B,
                1e6 * *std::min_element(t.begin(), t.end()) / B, 1e6 * *std::max_element(t.begin(), t.end()) / B, clk.c_str());
    std::fflush(stdout);
    return median(t) / B;
  };

  lcu::MultiGpuStats mstats;
  auto multi = [&](int G, int B) {
    std::vector<int> devs(G, 0);
    lcu::MultiGpuOptions mo;
    mo.chunk = chunk;
    mo.chunk_min = chunk_min;
    mo.stats = &mstats;
    return lcu::dgeev_eigvals_batched_multigpu(B, n, d.a.data(), n, sa, d.wr.data(), d.wi.data(), n, d.info.data(), devs.data(), G, mo);
  };

  for (int B : batches) {
    if (want("single")) {
      auto single = [&](int b) {
        return lcu::dgeev_eigvals_batched(b, n, d.a.data(), n, sa, d.wr.data(), d.wi.data(), n, d.info.data());
      };
      time_row("GPU single call (host API)", B, single);
      check("GPU single call (host API)", B, single);
    }
    if (want("virtual")) {
      double base = 0;
      for (int G : {1, 2, 4, 8}) {
        char lab[64];
        std::snprintf(lab, sizeof lab, "GPU multigpu, G=%d virtual device%s", G, G > 1 ? "s" : "");
        const double t = time_row(lab, B, [&](int b) { return multi(G, b); });
        std::printf("%-44s last run: staging %.0f ms, device calls %.0f ms, setup %.0f ms (thread-seconds), chunks", "", 1e3 * mstats.stage_seconds, 1e3 * mstats.device_seconds, 1e3 * mstats.setup_seconds);
        for (int c : mstats.device_chunks) std::printf(" %d", c);
        std::printf("\n");
        if (G == 1) base = t;
        else std::printf("%-44s overhead vs G=1: %+.1f%%\n", "", 100.0 * (t / base - 1.0));
        check(lab, B, [&](int b) { return multi(G, b); });
      }
    }
  }
  // REAL devices (multi-GPU machine): strong scaling at fixed B. efficiency = T(1 GPU) / (G x T(G GPUs)).
  if (want("real")) {
    int vis = 0;
    cudaGetDeviceCount(&vis);
    std::printf("real devices: %d visible\n", vis);
    for (int B : batches) {
      double t1 = 0;
      for (int G = 1; G <= vis && G <= 64; G = G < 8 ? G * 2 : G + 8) {
        std::vector<int> devs(G);
        for (int i = 0; i < G; ++i) devs[i] = i;
        lcu::MultiGpuOptions mo;
        mo.chunk = chunk;
        mo.chunk_min = chunk_min;
        mo.stats = &mstats;
        char lab[64];
        std::snprintf(lab, sizeof lab, "REAL multigpu, G=%d GPUs (%d matrices/GPU)", G, B / G);
        auto real = [&](int b) {
          return lcu::dgeev_eigvals_batched_multigpu(b, n, d.a.data(), n, sa, d.wr.data(), d.wi.data(), n, d.info.data(), devs.data(), G, mo);
        };
        const double t = time_row(lab, B, real);
        if (G == 1) t1 = t;
        std::printf("%-44s speedup %.2fx, parallel efficiency %.0f%% (T1/(G*TG))\n", "", t1 / t, 100.0 * t1 / (G * t));
        std::printf("%-44s last run: per device matrices", "");
        for (long long m : mstats.device_matrices) std::printf(" %lld", m);
        std::printf(", chunks");
        for (int c : mstats.device_chunks) std::printf(" %d", c);
        std::printf("\n");
        check(lab, B, real);
      }
    }
  }
  // Tail effects: fixed chunk sizes (0 = library default) on 1 GPU and on all visible GPUs.
  if (want("chunks")) {
    int vis = 0;
    cudaGetDeviceCount(&vis);
    std::vector<int> Gs{1};
    if (vis > 1) Gs.push_back(vis);
    for (int B : batches)
      for (int G : Gs)
        for (int c : chunk_sweep) {
          std::vector<int> devs(G);
          for (int i = 0; i < G; ++i) devs[i] = i;
          lcu::MultiGpuOptions mo;
          mo.chunk = c;
          mo.chunk_min = c > 0 ? c : chunk_min;  // c > 0: every chunk has c matrices except the last
          mo.stats = &mstats;
          char lab[80];
          std::snprintf(lab, sizeof lab, "CHUNK sweep, G=%d GPU%s, chunk=%d%s", G, G > 1 ? "s" : "", c, c == 0 ? " (default)" : "");
          auto fn = [&](int b) {
            return lcu::dgeev_eigvals_batched_multigpu(b, n, d.a.data(), n, sa, d.wr.data(), d.wi.data(), n, d.info.data(), devs.data(), G, mo);
          };
          time_row(lab, B, fn);
          long long mx = 0, mn = B;
          std::printf("%-44s last run: per device matrices", "");
          for (long long m : mstats.device_matrices) { std::printf(" %lld", m); mx = std::max(mx, m); mn = std::min(mn, m); }
          std::printf(", chunks");
          for (int k : mstats.device_chunks) std::printf(" %d", k);
          std::printf(", device-share spread %lld matrices (%.1f%% of B/G)\n", mx - mn, G > 1 ? 100.0 * (mx - mn) * G / B : 0.0);
          check(lab, B, fn);
        }
  }
  // Hybrid CPU + all visible GPUs (work stealing), burst and sustained.
  if (want("hybrid_real")) {
    int vis = 0;
    cudaGetDeviceCount(&vis);
    std::vector<int> devs(vis);
    for (int i = 0; i < vis; ++i) devs[i] = i;
    const int B0 = batches[0];
    lcu::MultiGpuStats st;
    auto hyb = [&](int b) {
      lcu::HybridOptions ho;
      ho.cpu_threads = hybrid_threads;
      ho.multi.chunk = chunk;
      ho.multi.chunk_min = chunk_min;
      ho.multi.stats = &st;
      return lcu::dgeev_eigvals_batched_hybrid(b, n, d.a.data(), n, sa, d.wr.data(), d.wi.data(), n, d.info.data(), devs.data(), vis, ho);
    };
    hyb(64);
    std::vector<double> t;
    cs.start();
    for (int r = 0; r < reps; ++r) {
      std::this_thread::sleep_for(std::chrono::duration<double>(rest));
      const auto t0 = Clock::now();
      hyb(B0);
      t.push_back(secs(t0, Clock::now()));
    }
    char lab[64];
    std::snprintf(lab, sizeof lab, "hybrid REAL G=%d, burst", vis);
    std::printf("%-44s B=%5d  median %7.1f us/matrix  (min %.1f max %.1f)  cpu %lld matrices, %d CPU thr, gpu", lab, B0, 1e6 * median(t) / B0,
                1e6 * *std::min_element(t.begin(), t.end()) / B0, 1e6 * *std::max_element(t.begin(), t.end()) / B0, st.cpu_matrices, st.cpu_threads);
    for (long long m : st.device_matrices) std::printf(" %lld", m);
    std::printf("  %s\n", cs.stop().c_str());
    t.clear();
    const auto t_start = Clock::now();
    cs.start();
    while (t.size() < 5 || secs(t_start, Clock::now()) < sust) {
      const auto t0 = Clock::now();
      hyb(B0);
      t.push_back(secs(t0, Clock::now()));
    }
    std::snprintf(lab, sizeof lab, "hybrid REAL G=%d, sustained", vis);
    std::printf("%-44s B=%5d  median %7.1f us/matrix  (first %.1f last %.1f, %zu passes)  cpu %lld gpu", lab, B0, 1e6 * median(t) / B0,
                1e6 * t.front() / B0, 1e6 * t.back() / B0, t.size(), st.cpu_matrices);
    for (long long m : st.device_matrices) std::printf(" %lld", m);
    std::printf("  %s\n", cs.stop().c_str());
    std::fflush(stdout);
    check(lab, B0, hyb);
  }
  const int B = batches[0];
  if (want("cpu")) {
    // CPU only, `cpu_threads` threads, A copied before the clock (dgeev_eigvals_batched overwrites A).
    std::vector<double> work(d.a.size());
    auto cpu_pass = [&](int b) {
      std::memcpy(work.data(), d.a.data(), sizeof(double) * (size_t)sa * b);
      const auto t0 = Clock::now();
      lapack_cpp::dgeev_eigvals_batched(b, n, work.data(), n, sa, d.wr.data(), d.wi.data(), n, d.info.data(), cpu_threads);
      return secs(t0, Clock::now());
    };
    cpu_pass(64);
    std::vector<double> t;
    for (int r = 0; r < reps; ++r) {
      std::this_thread::sleep_for(std::chrono::duration<double>(rest));
      t.push_back(cpu_pass(B));
    }
    std::printf("%-44s B=%5d  median %7.1f us/matrix  (min %.1f max %.1f)\n", ("CPU only " + std::to_string(cpu_threads) + " thr, burst (MSVC)").c_str(), B,
                1e6 * median(t) / B, 1e6 * *std::min_element(t.begin(), t.end()) / B, 1e6 * *std::max_element(t.begin(), t.end()) / B);
    t.clear();
    const auto t_start = Clock::now();
    while (t.size() < 5 || secs(t_start, Clock::now()) < sust) t.push_back(cpu_pass(B));
    std::printf("%-44s B=%5d  median %7.1f us/matrix  (first %.1f last %.1f, %zu passes)\n", ("CPU only " + std::to_string(cpu_threads) + " thr, sustained").c_str(), B,
                1e6 * median(t) / B, 1e6 * t.front() / B, 1e6 * t.back() / B, t.size());
    std::fflush(stdout);
  }
  if (want("hybrid")) {
    const int ht = hybrid_threads;
    lcu::MultiGpuStats st;
    auto hyb = [&](int G, int b) {
      std::vector<int> devs(G, 0);
      lcu::HybridOptions ho;
      ho.cpu_threads = ht;
      ho.multi.chunk = chunk;
      ho.multi.chunk_min = chunk_min;
      ho.multi.stats = &st;
      return lcu::dgeev_eigvals_batched_hybrid(b, n, d.a.data(), n, sa, d.wr.data(), d.wi.data(), n, d.info.data(), devs.data(), G, ho);
    };
    for (int G : {1}) {
      // burst: a rest before each timed pass
      hyb(G, 64);
      std::vector<double> t;
      cs.start();
      for (int r = 0; r < reps; ++r) {
        std::this_thread::sleep_for(std::chrono::duration<double>(rest));
        const auto t0 = Clock::now();
        hyb(G, B);
        t.push_back(secs(t0, Clock::now()));
      }
      std::printf("%-44s B=%5d  median %7.1f us/matrix  (min %.1f max %.1f)  cpu %lld gpu %lld matrices, %d CPU thr  %s\n",
                  "hybrid G=1, burst", B, 1e6 * median(t) / B, 1e6 * *std::min_element(t.begin(), t.end()) / B,
                  1e6 * *std::max_element(t.begin(), t.end()) / B, st.cpu_matrices, st.device_matrices[0], st.cpu_threads, cs.stop().c_str());
      t.clear();
      const auto t_start = Clock::now();
      cs.start();
      while (t.size() < 5 || secs(t_start, Clock::now()) < sust) {
        const auto t0 = Clock::now();
        hyb(G, B);
        t.push_back(secs(t0, Clock::now()));
      }
      std::printf("%-44s B=%5d  median %7.1f us/matrix  (first %.1f last %.1f, %zu passes)  cpu %lld gpu %lld  %s\n", "hybrid G=1, sustained", B,
                  1e6 * median(t) / B, 1e6 * t.front() / B, 1e6 * t.back() / B, t.size(), st.cpu_matrices, st.device_matrices[0], cs.stop().c_str());
      // GPU only sustained for symmetry
      t.clear();
      const auto t_start2 = Clock::now();
      cs.start();
      while (t.size() < 5 || secs(t_start2, Clock::now()) < sust) {
        const auto t0 = Clock::now();
        multi(1, B);
        t.push_back(secs(t0, Clock::now()));
      }
      std::printf("%-44s B=%5d  median %7.1f us/matrix  (first %.1f last %.1f, %zu passes)  %s\n", "GPU only multigpu G=1, sustained", B,
                  1e6 * median(t) / B, 1e6 * t.front() / B, 1e6 * t.back() / B, t.size(), cs.stop().c_str());
      std::fflush(stdout);
      check("hybrid G=1", B, [&](int b) { return hyb(G, b); });
    }
  }
  return 0;
}
