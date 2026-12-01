// bench_mkl_cbwr: reproducibility angle of the MKL baseline. Runs MKL's DGEEV('N','N') (single thread, one matrix
// at a time) and the port on the same matrices, and writes the eigenvalue bits so that runs under different
// MKL_CBWR branches (environment variable, set before the process starts) can be compared:
//
//   MKL_CBWR=COMPATIBLE ./bench_mkl_cbwr --n 80 --batch 2000 --out mkl_compat.bin
//   MKL_CBWR=AUTO       ./bench_mkl_cbwr ... --out mkl_auto.bin
//   ./bench_mkl_cbwr --cmp mkl_compat.bin mkl_auto.bin      # number of matrices whose bits differ, max relative difference
//
// Each run prints the CBWR branch MKL reports (mkl_cbwr_get), a 64-bit digest of the MKL eigenvalue bits, the same
// digest for the port (lapack_cpp::dgeev_eigvals, which does not depend on the instruction set), the number of matrices
// whose MKL bits equal the port's, and the time per matrix of the MKL loop (one thread).
// Build: bench/Makefile target build/bench_mkl_cbwr (MKL_DIR as for bench_cpu_mkl).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <mkl_service.h>

#include "bench_common.hpp"
#include "lapack_cpp/batched_cpu.hpp"
#include "vendor_api.hpp"

static std::uint64_t fnv(const std::vector<double>& v, std::uint64_t h = 1469598103934665603ull) {
  const unsigned char* p = reinterpret_cast<const unsigned char*>(v.data());
  for (std::size_t i = 0; i < v.size() * sizeof(double); ++i) { h ^= p[i]; h *= 1099511628211ull; }
  return h;
}

static std::string cbwr_name() {
  const int v = mkl_cbwr_get(MKL_CBWR_BRANCH);
  const char* nm = "other";
  if (v == MKL_CBWR_COMPATIBLE) nm = "COMPATIBLE";
  else if (v == MKL_CBWR_SSE4_2) nm = "SSE4_2";
  else if (v == MKL_CBWR_AVX2) nm = "AVX2";
  else if (v == MKL_CBWR_AVX512) nm = "AVX512";
  else if (v == MKL_CBWR_AVX512_E1) nm = "AVX512_E1";
  else if (v == MKL_CBWR_AUTO) nm = "AUTO";
  return std::string(nm) + " (code " + std::to_string(v) + ")";
}

int main(int argc, char** argv) {
  if (argc >= 4 && !std::strcmp(argv[1], "--cmp")) {
    auto rd = [&](const char* f, int hdr[2]) {
      std::vector<double> v;
      std::FILE* fp = std::fopen(f, "rb");
      if (!fp) { std::perror(f); std::exit(2); }
      if (std::fread(hdr, sizeof(int), 2, fp) != 2) std::exit(2);
      v.resize(static_cast<std::size_t>(hdr[0]) * hdr[1] * 2);
      if (std::fread(v.data(), sizeof(double), v.size(), fp) != v.size()) std::exit(2);
      std::fclose(fp);
      return v;
    };
    int ha[2], hb[2];
    const std::vector<double> a = rd(argv[2], ha), b = rd(argv[3], hb);
    if (ha[0] != hb[0] || ha[1] != hb[1]) { std::fprintf(stderr, "shape mismatch\n"); return 2; }
    const int n = ha[0], batch = ha[1];
    int differ = 0, reordered = 0;
    double worst = 0;  // largest |lambda_i - lambda'_match(i)| / max_j |lambda_j| over the matrices, eigenvalues matched greedily
    for (int m = 0; m < batch; ++m) {
      const double* x = &a[(std::size_t)m * 2 * n];
      const double* y = &b[(std::size_t)m * 2 * n];
      bool d = std::memcmp(x, y, sizeof(double) * 2 * n) != 0;
      if (!d) continue;
      ++differ;
      double rho = 0;
      for (int i = 0; i < n; ++i) rho = std::max(rho, std::hypot(x[i], x[n + i]));
      std::vector<char> used(n, 0);
      double w = 0;
      bool same_order = true;
      for (int i = 0; i < n; ++i) {
        int bj = -1;
        double bd = INFINITY;
        for (int j = 0; j < n; ++j) {
          if (used[j]) continue;
          const double dd = std::hypot(x[i] - y[j], x[n + i] - y[n + j]);
          if (dd < bd) { bd = dd; bj = j; }
        }
        used[bj] = 1;
        same_order = same_order && bj == i;
        w = std::max(w, bd / std::max(rho, 1e-300));
      }
      reordered += !same_order;
      worst = std::max(worst, w);
    }
    std::printf("cmp %s vs %s: n=%d batch=%d, matrices with different eigenvalue bits: %d (%.1f%%), of which with a different eigenvalue order: %d; max |dlambda| / spectral radius (matched) %.3e\n",
                argv[2], argv[3], n, batch, differ, 100.0 * differ / batch, reordered, worst);
    return 0;
  }
  int n = 80, batch = 2000;
  std::string gen = "dpr1_log4_jitter", out;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto nx = [&]() { return i + 1 < argc ? argv[++i] : (char*)"0"; };
    if (a == "--n") n = std::atoi(nx());
    else if (a == "--batch") batch = std::atoi(nx());
    else if (a == "--gen") gen = nx();
    else if (a == "--out") out = nx();
    else { std::fprintf(stderr, "usage: bench_mkl_cbwr [--n 80] [--batch 2000] [--gen G] [--out FILE] | --cmp A B\n"); return 2; }
  }
  std::vector<double> mats;
  if (!bench::generate_batch(gen, n, batch, bench::default_seed(gen), mats)) return 2;
  const std::size_t nn = (std::size_t)n * n;
  if (!std::getenv("BENCH_KEEP_MKL_THREADS")) vendor::set_single_threaded();  // else MKL_NUM_THREADS / MKL_THREADING_LAYER as given
  std::vector<double> mkl_w((std::size_t)batch * 2 * n), port_w(mkl_w.size());
  std::vector<double> w(nn), wr(n), wi(n);
  const auto t0 = std::chrono::steady_clock::now();
  int fails = 0;
  for (int m = 0; m < batch; ++m) {
    std::copy(mats.begin() + m * nn, mats.begin() + (m + 1) * nn, w.begin());
    fails += vendor::dgeev_one(n, w.data(), n, wr.data(), wi.data()) != 0;
    std::copy(wr.begin(), wr.end(), mkl_w.begin() + (std::size_t)m * 2 * n);
    std::copy(wi.begin(), wi.end(), mkl_w.begin() + (std::size_t)m * 2 * n + n);
  }
  const double us = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / batch;
  std::vector<double> pa = mats;
  std::vector<double> pwr((std::size_t)n * batch), pwi(pwr.size());
  std::vector<int> info(batch);
  lapack_cpp::dgeev_eigvals_batched(batch, n, pa.data(), n, (std::ptrdiff_t)nn, pwr.data(), pwi.data(), n, info.data(), 1);
  for (int m = 0; m < batch; ++m) {
    std::copy(pwr.begin() + (std::size_t)m * n, pwr.begin() + (std::size_t)(m + 1) * n, port_w.begin() + (std::size_t)m * 2 * n);
    std::copy(pwi.begin() + (std::size_t)m * n, pwi.begin() + (std::size_t)(m + 1) * n, port_w.begin() + (std::size_t)m * 2 * n + n);
  }
  int same = 0;
  for (int m = 0; m < batch; ++m)
    same += std::memcmp(&mkl_w[(std::size_t)m * 2 * n], &port_w[(std::size_t)m * 2 * n], sizeof(double) * 2 * n) == 0;
  std::printf("bench_mkl_cbwr: n=%d batch=%d gen=%s; %s\n  MKL_CBWR env=%s; branch in effect: %s; MKL failures %d\n", n, batch,
              gen.c_str(), vendor::backend_name(), std::getenv("MKL_CBWR") ? std::getenv("MKL_CBWR") : "(unset)",
              cbwr_name().c_str(), fails);
  std::printf("  MKL digest %016llx   port digest %016llx   matrices with MKL bits == port bits: %d of %d   MKL %.2f us/matrix (1 thread)\n",
              (unsigned long long)fnv(mkl_w), (unsigned long long)fnv(port_w), same, batch, us);
  if (!out.empty()) {
    std::FILE* f = std::fopen(out.c_str(), "wb");
    const int hdr[2] = {n, batch};
    std::fwrite(hdr, sizeof(int), 2, f);
    std::fwrite(mkl_w.data(), sizeof(double), mkl_w.size(), f);
    std::fclose(f);
  }
  return 0;
}
