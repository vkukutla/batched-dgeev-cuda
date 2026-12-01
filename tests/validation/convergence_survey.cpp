// convergence_survey: robustness survey of the dense path, restated per generator mix.
//
// For every "standard" generator family (finite input that must converge: tests/common/generators.hpp families() and
// vf_families(), the adversarial EA instances of tests/common/ea_adversarial.hpp, and optionally the VF relocation
// matrices of scripts/vf) and every requested order n, matrices with seeds 0..N-1 are generated and solved by the CPU
// port. Per matrix it records
//   * port info != 0 (DLAHQR did not converge), non-finite output with info == 0;
//   * whether the port equals the Fortran DGEBAL -> DGEHD2 -> DLAHQR pipeline bit for bit (info, wr, wi);
//   * reference DGEEV's info (nonzero = DGEEV failed even with its DLAQR0 / rescue path), and, for n <= 75, bit
//     equality with DGEEV.
// Output: one row per (family, n) and the pooled totals with the exact one-sided 95% upper confidence bound on the
// failure probability per matrix when no failure is seen (1 - 0.05^(1/N), about 3/N), per generator mix.
//
//   convergence_survey --ns 64,80,160 --per-family 20000 --csv OUT.csv [--vfm FILE.bin ...] [--no-ea-adv] [--no-families] [--threads T]
//
// Needs reference LAPACK (see tests/Makefile). Build: g++ -std=c++17 -O2 -ffp-contract=off -pthread ...
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "compare.hpp"
#include "ea_adversarial.hpp"
#include "generators.hpp"
#include "test_util.hpp"
#include "vf_matrices.hpp"

namespace {

struct Counts {
  std::atomic<long> trials{0}, port_fail{0}, nonfinite_out{0}, pipe_diff{0}, dgeev_fail{0}, dgeev_diff{0}, dgeev_cmp{0};
};

struct Task {
  std::string mix;   // generator mix label
  std::string name;
  int n;
  std::function<std::vector<double>(std::uint64_t seed)> make;
  long count;
  Counts* c;
};

void solve_one(int n, const std::vector<double>& a, Counts& c) {
  const std::size_t nn = static_cast<std::size_t>(n) * n;
  std::vector<double> w(a.begin(), a.begin() + nn), wr(n), wi(n), work(lapack_cpp::dgeev_eigvals_workspace(n));
  const int info = lapack_cpp::dgeev_eigvals(n, w.data(), n, wr.data(), wi.data(), work.data());
  ++c.trials;
  if (info != 0) ++c.port_fail;
  else {
    bool fin = true;
    for (int i = 0; i < n; ++i) fin = fin && std::isfinite(wr[i]) && std::isfinite(wi[i]);
    if (!fin) ++c.nonfinite_out;
  }
  cmp::Stages st;
  cmp::pipeline_reference(n, a.data(), n, st);
  if (!(info == st.info && tu::bits_equal(wr.data(), st.wr.data(), n) && tu::bits_equal(wi.data(), st.wi.data(), n))) ++c.pipe_diff;
  std::vector<double> rwr, rwi;
  const int info_d = cmp::dgeev_reference(n, a.data(), n, rwr, rwi);
  if (info_d != 0) ++c.dgeev_fail;
  if (n <= 75) {
    ++c.dgeev_cmp;
    if (!(info == info_d && tu::bits_equal(wr.data(), rwr.data(), n) && tu::bits_equal(wi.data(), rwi.data(), n))) ++c.dgeev_diff;
  }
}

double upper95(long trials) { return trials > 0 ? 1.0 - std::pow(0.05, 1.0 / static_cast<double>(trials)) : 1.0; }

}  // namespace

int main(int argc, char** argv) {
  std::vector<int> ns = {80};
  long per_family = 20000;
  std::string csv_path;
  std::vector<std::string> vfm_files;
  bool ea_adv = true, families = true;
  int threads = static_cast<int>(std::thread::hardware_concurrency());
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return argv[++i]; };
    if (a == "--ns") { ns.clear(); std::string s = need(); std::size_t p = 0; while (p < s.size()) { std::size_t e = s.find(',', p); if (e == std::string::npos) e = s.size(); ns.push_back(std::atoi(s.substr(p, e - p).c_str())); p = e + 1; } }
    else if (a == "--per-family") per_family = std::atol(need().c_str());
    else if (a == "--csv") csv_path = need();
    else if (a == "--vfm") vfm_files.push_back(need());
    else if (a == "--no-ea-adv") ea_adv = false;
    else if (a == "--no-families") families = false;
    else if (a == "--threads") threads = std::atoi(need().c_str());
    else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
  }
  if (threads < 1) threads = 1;
  { std::vector<double> a(9, 1.0); cmp::Stages s; cmp::pipeline_reference(3, a.data(), 3, s); }  // warm-up of LAPACK's one-time initialisation

  std::vector<Counts*> all;
  std::vector<Task> tasks;
  auto add_family = [&](const std::string& mix, const gen::Family& fa, int n) {
    Counts* c = new Counts;
    all.push_back(c);
    const gen::Family* fp = &fa;
    tasks.push_back({mix, fa.name, n, [fp, n](std::uint64_t seed) { return fp->make(n, seed).a; }, per_family, c});
  };
  for (int n : ns) {
    if (families) {
      for (const gen::Family& fa : gen::families()) if (fa.standard) add_family("standard", fa, n);
      for (const gen::Family& fa : gen::vf_families()) if (fa.standard) add_family("vf_families", fa, n);
    }
    if (ea_adv) {
      struct M { const char* nm; std::function<eaadv::Inst(std::uint64_t)> f; };
      const std::vector<M> ms = {
          {"ea_nearmult2_1e-3", [n](std::uint64_t s) { return eaadv::make_nearmult(n, 2, 1e-3, s); }},
          {"ea_nearmult3_1e-7", [n](std::uint64_t s) { return eaadv::make_nearmult(n, 3, 1e-7, s); }},
          {"ea_coalesce_real_1e-6", [n](std::uint64_t s) { return eaadv::make_coalesce(n, 1e-6, false, s); }},
          {"ea_coalesce_cplx_1e-6", [n](std::uint64_t s) { return eaadv::make_coalesce(n, 1e-6, true, s); }},
          {"ea_smalld_1e-4", [n](std::uint64_t s) { return eaadv::make_smalld(n, 1e-4, 1.0, 0.25, s); }},
          {"ea_heavy", [n](std::uint64_t s) { return eaadv::make_heavy(n, 0.25, s); }},
          {"ea_zero0_real_1e-11", [n](std::uint64_t s) { return eaadv::make_zeronear0(n, 11, false, s); }},
          {"ea_cluster", [n](std::uint64_t s) { return eaadv::make_cluster(n, 4, 1e-3, s); }},
          {"ea_realspd", [n](std::uint64_t s) { return eaadv::make_realspd(n, s); }},
          {"ea_dup_poles", [n](std::uint64_t s) { return eaadv::make_dup(n, s); }},
      };
      for (const M& m : ms) {
        Counts* c = new Counts;
        all.push_back(c);
        auto f = m.f;
        tasks.push_back({"ea_adversarial", m.nm, n, [f](std::uint64_t s) { return f(s).H; }, per_family, c});
      }
    }
  }
  for (const std::string& path : vfm_files) {
    vfm::File f;
    std::string err;
    if (!vfm::load_bin(path, f, &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
    Counts* c = new Counts;
    all.push_back(c);
    auto* fp = new vfm::File(std::move(f));
    const int N = fp->N;
    std::string nm = path.substr(path.find_last_of("/\\") + 1);
    tasks.push_back({"vf_relocation", nm, N, [fp, N](std::uint64_t s) { return vfm::to_test_matrix(fp->recs[s], N, "vf").a; }, static_cast<long>(fp->recs.size()), c});
  }

  struct Item { std::size_t t; long seed; };
  std::vector<Item> items;
  for (std::size_t t = 0; t < tasks.size(); ++t) for (long s = 0; s < tasks[t].count; ++s) items.push_back({t, s});
  std::atomic<std::size_t> next{0};
  std::atomic<long> done{0};
  auto worker = [&]() {
    for (std::size_t k; (k = next.fetch_add(1)) < items.size();) {
      const Task& T = tasks[items[k].t];
      const std::vector<double> a = T.make(static_cast<std::uint64_t>(items[k].seed));
      solve_one(T.n, a, *T.c);
      const long d = ++done;
      if (d % 200000 == 0) { std::fprintf(stderr, "  %ld / %zu matrices\n", d, items.size()); }
    }
  };
  std::printf("convergence_survey: %zu (family, n) cells, %zu matrices, %d threads\n", tasks.size(), items.size(), threads);
  std::vector<std::thread> pool;
  for (int t = 1; t < threads; ++t) pool.emplace_back(worker);
  worker();
  for (auto& th : pool) th.join();

  std::FILE* csv = csv_path.empty() ? nullptr : std::fopen(csv_path.c_str(), "w");
  if (csv) std::fprintf(csv, "mix,family,n,trials,port_info_nonzero,nonfinite_output,port_ne_pipeline,dgeev_info_nonzero,dgeev_compared,port_ne_dgeev,upper95_failure_rate\n");
  struct Tot { long trials = 0, fail = 0, nonfin = 0, pipe = 0, dg = 0, dgcmp = 0, dgdiff = 0; };
  std::vector<std::string> mixes;
  std::vector<Tot> tot;
  for (const Task& T : tasks) {
    const Counts& c = *T.c;
    if (csv) std::fprintf(csv, "%s,%s,%d,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%.3e\n", T.mix.c_str(), T.name.c_str(), T.n, c.trials.load(), c.port_fail.load(),
                          c.nonfinite_out.load(), c.pipe_diff.load(), c.dgeev_fail.load(), c.dgeev_cmp.load(), c.dgeev_diff.load(), upper95(c.trials.load()));
    std::size_t k = 0;
    for (; k < mixes.size(); ++k) if (mixes[k] == T.mix) break;
    if (k == mixes.size()) { mixes.push_back(T.mix); tot.emplace_back(); }
    Tot& g = tot[k];
    g.trials += c.trials; g.fail += c.port_fail; g.nonfin += c.nonfinite_out; g.pipe += c.pipe_diff; g.dg += c.dgeev_fail; g.dgcmp += c.dgeev_cmp; g.dgdiff += c.dgeev_diff;
    if (c.port_fail || c.nonfinite_out || c.pipe_diff)
      std::printf("  NOTE %s n=%d: %ld port failures, %ld non-finite outputs, %ld differ from the Fortran pipeline (of %ld)\n", T.name.c_str(), T.n,
                  c.port_fail.load(), c.nonfinite_out.load(), c.pipe_diff.load(), c.trials.load());
  }
  if (csv) std::fclose(csv);
  std::printf("%-16s %12s %10s %10s %12s %12s %12s  %s\n", "mix", "matrices", "port fail", "nonfinite", "!=pipeline", "DGEEV fail", "!=DGEEV(n<=75)", "95% upper bound / matrix");
  Tot sum;
  for (std::size_t k = 0; k < mixes.size(); ++k) {
    const Tot& g = tot[k];
    std::printf("%-16s %12ld %10ld %10ld %12ld %12ld %7ld/%-7ld  %.2e\n", mixes[k].c_str(), g.trials, g.fail, g.nonfin, g.pipe, g.dg, g.dgdiff, g.dgcmp, upper95(g.trials));
    sum.trials += g.trials; sum.fail += g.fail; sum.nonfin += g.nonfin; sum.pipe += g.pipe; sum.dg += g.dg; sum.dgcmp += g.dgcmp; sum.dgdiff += g.dgdiff;
  }
  std::printf("%-16s %12ld %10ld %10ld %12ld %12ld %7ld/%-7ld  %.2e\n", "ALL", sum.trials, sum.fail, sum.nonfin, sum.pipe, sum.dg, sum.dgdiff, sum.dgcmp, upper95(sum.trials));
  return (sum.fail || sum.nonfin || sum.pipe) ? 1 : 0;
}
