// families_ref: MinGW-side reference run on a matrix family (tests/common/family_matrices.hpp).
//
// For every matrix (first --count of the file) it runs
//   (a) the CPU port lapack_cpp::dgeev_eigvals (g++ -ffp-contract=off: the real bit-identity link),
//   (b) reference LAPACK DGEEV (JOBVL = JOBVR = 'N'),
//   (c) the reference chain DGEBAL -> DGEHD2 -> DLAHQR (cmp::pipeline_reference), which is what the port
//       implements at every n (DGEEV itself uses DLAQR0 for n > 75, so (b) and (c) differ there),
// and prints how many matrices agree bit for bit, the info flags, and for the first --cond matrices the
// largest |port - dgeev| in units of u*||A||/rconde (cmp::cond_scaled_error; <= 10 is the DGEEV bound used by the
// test suite). It writes a reference file for bench_families (MSVC/nvcc side):
//   "FAMREF01", int32 n, int64 count, then per matrix: int32 info_port, int32 info_dgeev,
//   wr_port[n], wi_port[n], wr_dgeev[n], wi_dgeev[n].
//
//   families_ref IN.bin OUT.ref [--count K] [--cond C]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "compare.hpp"
#include "family_matrices.hpp"
#include "fortran_ref.hpp"

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: %s IN.bin OUT.ref [--count K] [--cond C]\n", argv[0]); return 2; }
  std::int64_t K = 0;
  int C = 50;
  for (int i = 3; i + 1 < argc; i += 2) {
    if (!std::strcmp(argv[i], "--count")) K = std::atoll(argv[i + 1]);
    else if (!std::strcmp(argv[i], "--cond")) C = std::atoi(argv[i + 1]);
  }
  fam::Batch b;
  if (!fam::load_batch(argv[1], b, K)) return 2;
  const int n = b.n;
  std::FILE* out = std::fopen(argv[2], "wb");
  if (!out) { std::perror("open"); return 2; }
  const std::int32_t n32 = n;
  const std::int64_t cnt = b.batch;
  std::fwrite("FAMREF01", 1, 8, out);
  std::fwrite(&n32, 4, 1, out);
  std::fwrite(&cnt, 8, 1, out);

  long port_vs_chain = 0, port_vs_dgeev = 0, info_port_nz = 0, info_dg_nz = 0, ncond = 0, nunbounded = 0;
  double max_cond_err = 0.0, sum_cond_err = 0.0;
  std::vector<double> wr(n), wi(n), work(lapack_cpp::dgeev_eigvals_workspace(n));
  for (std::int64_t m = 0; m < b.batch; ++m) {
    std::vector<double> a(b.matrix(m), b.matrix(m) + static_cast<std::size_t>(n) * n);
    std::fill(wr.begin(), wr.end(), cmp::kSentinel);
    std::fill(wi.begin(), wi.end(), cmp::kSentinel);
    const int info_port = lapack_cpp::dgeev_eigvals(n, a.data(), n, wr.data(), wi.data(), work.data());
    std::vector<double> dwr, dwi;
    const int info_dg = cmp::dgeev_reference(n, b.matrix(m), n, dwr, dwi);
    cmp::Stages st;
    cmp::pipeline_reference(n, b.matrix(m), n, st);
    const bool eq_chain = info_port == st.info &&
                          std::memcmp(wr.data(), st.wr.data(), n * sizeof(double)) == 0 &&
                          std::memcmp(wi.data(), st.wi.data(), n * sizeof(double)) == 0;
    const bool eq_dg = info_port == info_dg && std::memcmp(wr.data(), dwr.data(), n * sizeof(double)) == 0 &&
                       std::memcmp(wi.data(), dwi.data(), n * sizeof(double)) == 0;
    port_vs_chain += eq_chain;
    port_vs_dgeev += eq_dg;
    info_port_nz += info_port != 0;
    info_dg_nz += info_dg != 0;
    if (m < C && info_port == 0 && info_dg == 0) {
      const cmp::CondError ce = cmp::cond_scaled_error(n, b.matrix(m), n, wr.data(), wi.data(), dwr.data(), dwi.data());
      if (ce.ok) {
        ++ncond;
        nunbounded += ce.n_unbounded;
        max_cond_err = std::max(max_cond_err, ce.max_err);
        sum_cond_err += ce.max_err;
      }
    }
    const std::int32_t ip = info_port, id = info_dg;
    std::fwrite(&ip, 4, 1, out);
    std::fwrite(&id, 4, 1, out);
    std::fwrite(wr.data(), 8, n, out);
    std::fwrite(wi.data(), 8, n, out);
    std::fwrite(dwr.data(), 8, n, out);
    std::fwrite(dwi.data(), 8, n, out);
  }
  std::fclose(out);
  std::printf("families_ref %s: n=%d, %lld matrices\n", argv[1], n, static_cast<long long>(b.batch));
  std::printf("  port == reference chain (DGEBAL,DGEHD2,DLAHQR) bit for bit: %ld / %lld\n", port_vs_chain, static_cast<long long>(b.batch));
  std::printf("  port == reference DGEEV bit for bit:                        %ld / %lld%s\n", port_vs_dgeev, static_cast<long long>(b.batch),
              n > 75 ? "  (n > 75: DGEEV uses DLAQR0, expected to differ)" : "");
  std::printf("  info != 0: port %ld, dgeev %ld\n", info_port_nz, info_dg_nz);
  std::printf("  |port - dgeev| / (u*abnrm/rconde) over %ld matrices: max %.3g, mean-of-max %.3g, eigenvalues with rconde=0: %ld\n", ncond,
              max_cond_err, ncond ? sum_cond_err / ncond : 0.0, nunbounded);
  return 0;
}
