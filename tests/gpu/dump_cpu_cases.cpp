// MinGW-side dumper. Builds the case pool, runs the CPU core on every
// matrix (this binary is the real bit-identity link: MinGW g++
// -ffp-contract=off, proven bit-identical to reference LAPACK by tests/), and
// also computes, with reference dgeevx, the per-eigenvalue error bound
// u*ABNRM/RCONDE (tests/common/compare.hpp, cond_scaled_error) matched to the
// core's eigenvalue list. The MSVC GPU test reads the file.
//
// File (little endian, raw): "GPUCASE1", int64 count, then per item:
// int32 namelen, name bytes, int32 n, int32 lda, int32 info,
// a[lda*max(n,1)], wr[n], wi[n], bound[n].
// bound[i] = +inf when RCONDE == 0 (unbounded) or info != 0; wr/wi were
// pre-filled with kSentinel so entries the core never writes are reproducible.
//
//   dump_cpu_cases OUT.bin [nmax=80]
#include <cstdio>
#include <cstdlib>
#include <limits>

#include "compare.hpp"
#include "gpu_cases.hpp"

static void put(std::FILE* f, const void* p, size_t sz) {
  if (sz && std::fwrite(p, 1, sz, f) != sz) { std::perror("write"); std::exit(2); }
}
template <class T> static void put1(std::FILE* f, T v) { put(f, &v, sizeof v); }

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s OUT.bin [nmax]\n", argv[0]); return 2; }
  const int nmax = argc > 2 ? std::atoi(argv[2]) : 80;
  const std::vector<gputest::PoolItem> pool = gputest::build_pool(nmax);
  std::FILE* f = std::fopen(argv[1], "wb");
  if (!f) { std::perror("open"); return 2; }
  put(f, "GPUCASE1", 8);
  put1<std::int64_t>(f, static_cast<std::int64_t>(pool.size()));
  const double inf = std::numeric_limits<double>::infinity();
  long nfail = 0, nneg = 0;
  for (const gputest::PoolItem& it : pool) {
    const int n = it.n;
    std::vector<double> a = it.a;
    std::vector<double> wr(n > 0 ? n : 1, cmp::kSentinel), wi(n > 0 ? n : 1, cmp::kSentinel);
    std::vector<double> work(lapack_cpp::dgeev_eigvals_workspace(n));
    const int info = lapack_cpp::dgeev_eigvals(n, a.data(), it.lda, wr.data(), wi.data(), work.data());
    if (info > 0) ++nfail;
    if (info < 0) ++nneg;
    std::vector<double> bound(n > 0 ? n : 1, inf);
    if (info == 0 && n > 0) {
      std::vector<double> ax = it.a, wrx(n), wix(n), vl(static_cast<size_t>(n) * n), vr(static_cast<size_t>(n) * n),
          scale(n), rconde(n), rcondv(n);
      std::vector<int> iwork(2 * n);
      int ilo = 0, ihi = 0, inf2 = 0;
      double abnrm = 0.0, q = 0.0;
      fref::dgeevx('B', 'V', 'V', 'E', n, ax.data(), it.lda, wrx.data(), wix.data(), vl.data(), n, vr.data(), n,
                   ilo, ihi, scale.data(), abnrm, rconde.data(), rcondv.data(), &q, -1, iwork.data(), inf2);
      std::vector<double> wk(static_cast<size_t>(q > 3.0 * n ? q : 3.0 * n) + 1);
      ax = it.a;
      fref::dgeevx('B', 'V', 'V', 'E', n, ax.data(), it.lda, wrx.data(), wix.data(), vl.data(), n, vr.data(), n,
                   ilo, ihi, scale.data(), abnrm, rconde.data(), rcondv.data(), wk.data(),
                   static_cast<int>(wk.size()), iwork.data(), inf2);
      if (inf2 == 0) {
        std::vector<int> perm;
        std::vector<double> dist;
        cmp::match_eigenvalues(n, wr.data(), wi.data(), wrx.data(), wix.data(), perm, dist);
        const double u = fref::dlamch('P');
        for (int i = 0; i < n; ++i) {
          const double rc = rconde[perm[i]];
          if (!(rc > 0.0)) continue;
          double den = u * abnrm / rc;
          if (den < cmp::kSubnormalGrid) den = cmp::kSubnormalGrid;
          bound[i] = den;
        }
      }
    }
    put1<std::int32_t>(f, static_cast<std::int32_t>(it.name.size()));
    put(f, it.name.data(), it.name.size());
    put1<std::int32_t>(f, n);
    put1<std::int32_t>(f, it.lda);
    put1<std::int32_t>(f, info);
    put(f, it.a.data(), it.a.size() * sizeof(double));
    put(f, wr.data(), static_cast<size_t>(n) * sizeof(double));
    put(f, wi.data(), static_cast<size_t>(n) * sizeof(double));
    put(f, bound.data(), static_cast<size_t>(n) * sizeof(double));
  }
  std::fclose(f);
  std::printf("dumped %zu matrices (nmax %d): %ld with info>0, %ld with info<0\n", pool.size(), nmax, nfail, nneg);
  return 0;
}
