// The dense path on wide DPR1 matrices is a conditioning effect.
//
// For every dumped matrix of results/raw/ea_dump/*.csv (bench_ea --dump: p, r, D, the EA zeros, the
// dense-kernel eigenvalues) this program works from the DUMPED data only (it does not regenerate the
// matrices: tests/common/generators.hpp draws its residues with std::normal_distribution, which is
// implementation-defined, so a GCC build would draw other residues than the MSVC-built bench_ea that wrote
// the dump). The unitarily similar complex form M = diag(p) - b' c'^T / D of the real block matrix H
// (dpr1_util.hpp: b'_k = 1, c'_k = r_k for a real pole, b'_k = sqrt 2, c'_k = r_k / sqrt 2 for a member of a
// conjugate pair) gives
//
//   ||H||_F = ||M||_F             (unitary similarity)
//   kappa_i                       condition number of the dense eigenvalue lambda_i (dpr1u::eig_cond, the
//                                 formula bench_ea uses for its tolerance)
//   pred_rel                      max_i  u * ||H||_F * kappa_i / |lambda_i|   (first-order relative bound for a
//                                 backward error of u*||H||_F)
//   diff_ea_dense_rel             max_i |z_i - lambda_i| / |lambda_i|  (EA vs dense, greedy matching)
//   diff_over_pred                diff_ea_dense_rel / pred_rel
//   diff_over_bound10             max_i |z_i - lambda_i| / (10 n u ||H||_F kappa_i)   (bench_ea's dense term;
//                                 <= 1 means no tolerance violation)
//
// Build: g++ -std=c++17 -O2 -ffp-contract=off -pthread -Iinclude -Itests/common tests/validation/dpr1_conditioning.cpp
// Run:   dpr1_conditioning DUMPDIR OUT.csv
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <map>
#include <string>
#include <vector>

#include "dpr1_util.hpp"

using dpr1u::cplx;

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: dpr1_conditioning DUMPDIR OUT.csv\n"); return 2; }
  const std::string dir = argv[1];
  std::vector<std::string> files;
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* e = readdir(d)) {
      std::string f = e->d_name;
      if (f.size() > 4 && f.substr(f.size() - 4) == ".csv") files.push_back(f);
    }
    closedir(d);
  }
  std::sort(files.begin(), files.end());
  std::FILE* out = std::fopen(argv[2], "w");
  std::fprintf(out, "config,matrix,n,ea_status,hnorm,kappa_max,kappa_med,pred_rel,diff_ea_dense_rel,diff_over_pred,diff_over_bound10\n");
  const double u = DBL_EPSILON / 2;
  const double rt2 = std::sqrt(2.0);
  for (const std::string& f : files) {
    const std::string base = f.substr(0, f.size() - 4);
    std::map<int, std::map<std::string, std::vector<cplx>>> mats;
    std::FILE* fp = std::fopen((dir + "/" + f).c_str(), "r");
    char line[512];
    if (!std::fgets(line, sizeof line, fp)) continue;
    while (std::fgets(line, sizeof line, fp)) {
      int m, idx;
      char fld[32];
      double re, im;
      if (std::sscanf(line, "%d,%31[^,],%d,%lf,%lf", &m, fld, &idx, &re, &im) != 5) continue;
      auto& v = mats[m][fld];
      if ((int)v.size() <= idx) v.resize(idx + 1);
      v[idx] = cplx(re, im);
    }
    std::fclose(fp);
    for (auto& [m, fl] : mats) {
      const auto& p = fl["p"];
      const auto& r = fl["r"];
      const auto& ea = fl["ea"];
      const auto& dg = fl["dgeev"];
      const int n = (int)p.size();
      if (n == 0 || (int)r.size() != n || (int)ea.size() != n || (int)dg.size() != n || fl["dgeev_info"].empty() ||
          (int)fl["dgeev_info"][0].real() != 0)
        continue;
      const double D = fl["D"][0].real();
      const int status = (int)fl["ea_status"][0].real();
      std::vector<cplx> bp(n), cp(n);
      for (int k = 0; k < n; ++k) {
        if (p[k].imag() == 0.0) { bp[k] = 1.0; cp[k] = r[k]; }
        else { bp[k] = rt2; cp[k] = r[k] / rt2; }
      }
      // ||M||_F^2, M = diag(p) - b' c'^T / D
      double hn2 = 0.0;
      for (int j = 0; j < n; ++j)
        for (int k = 0; k < n; ++k) hn2 += std::norm((j == k ? p[j] : cplx(0)) - bp[j] * cp[k] / D);
      const double hnorm = std::sqrt(hn2);
      std::vector<int> perm;
      std::vector<double> dist;
      dpr1u::match_sets(n, ea.data(), dg.data(), perm, dist);
      std::vector<double> kap(n);
      double kmax = 0, pred = 0, diff = 0, b10 = 0;
      for (int i = 0; i < n; ++i) {
        const cplx l = dg[perm[i]];
        const double k = dpr1u::eig_cond(n, p.data(), bp.data(), cp.data(), l);
        kap[i] = k;
        kmax = std::max(kmax, k);
        pred = std::max(pred, u * hnorm * k / std::abs(l));
        diff = std::max(diff, dist[i] / std::abs(l));
        b10 = std::max(b10, dist[i] / (10.0 * n * u * hnorm * k));
      }
      std::fprintf(out, "%s,%d,%d,%d,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e\n", base.c_str(), m, n, status, hnorm, kmax,
                   dpr1u::quantile(kap, 0.5), pred, diff, diff / pred, b10);
    }
  }
  std::fclose(out);
  return 0;
}
