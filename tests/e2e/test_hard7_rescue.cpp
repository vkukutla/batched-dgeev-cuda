// Host rescue of DLAHQR failures (deviation 3 in docs/porting-notes.md).
//
// Refs:    [LUG99]
//
// The hard7_* matrices (generators.hpp, hard_b7_matrix) make our DLAHQR-only
// driver return info > 0. Reference dgeev_ returns info = 0 on them because
// DHSEQR rescues a failed DLAHQR with DLAQR0 at every N. Deviation 3 says the
// caller recomputes such matrices with a FULL vendor dgeev_ (not a DLAHQR
// retry; vendor_dgeev_one in bench/vendor_eigvals.hpp). This test uses the
// reference dgeev_ as the vendor stand-in (the tests link reference LAPACK, and
// a vendor dgeev_ cannot be linked next to it, porting note 16) and proves:
//   1. every hard7_* case where ours returns info > 0 (at least 36 of them):
//      the rescue by full dgeev_ returns info = 0 and its eigenvalues equal
//      reference dgeev_ bit for bit, while a DLAHQR retry (our driver again)
//      fails again, so the rescue must be dgeev_ and not a retry. Cases where
//      ours converges equal dgeev_ bit for bit.
//   2. a batch mixing normal and hard7 matrices, run through
//      dgeev_eigvals_batched plus the rescue wrapper below, ends with info = 0
//      for all, results bit-identical to the unrescued batched run for the
//      matrices that did not fail, and the failing ones equal to dgeev_.
// include/lapack_cpp/batched_cpu.hpp has no rescue hook by design; the wrapper
// here is the pattern a caller uses.
#include <cstdio>
#include <string>
#include <vector>

#include "compare.hpp"
#include "fortran_ref.hpp"
#include "generators.hpp"
#include "lapack_cpp/batched_cpu.hpp"
#include "test_util.hpp"

namespace {

using Vec = std::vector<double>;

// Ours, one matrix, sentinel-initialised outputs.
int ours_one(int n, Vec a, int lda, Vec& wr, Vec& wi) {
  wr.assign(static_cast<std::size_t>(n > 0 ? n : 1), cmp::kSentinel);
  wi = wr;
  Vec work(static_cast<std::size_t>(lapack_cpp::dgeev_eigvals_workspace(n)));
  return lapack_cpp::dgeev_eigvals(n, a.data(), lda, wr.data(), wi.data(), work.data());
}

// The host rescue: scan info, recompute each info > 0 matrix from its saved
// input with the full dgeev_ (stand-in for vendor_dgeev_one). Returns the
// number still failing; *rescued counts the matrices recomputed.
int batched_with_rescue(int batch, int n, const Vec& input, Vec& wr, Vec& wi, std::vector<int>& info,
                        int* rescued) {
  Vec a = input;  // the driver overwrites its input; `input` stays the saved copy
  const std::ptrdiff_t sa = static_cast<std::ptrdiff_t>(n) * n, sw = n;
  wr.assign(static_cast<std::size_t>(batch) * n, cmp::kSentinel);
  wi = wr;
  info.assign(static_cast<std::size_t>(batch), 0);
  lapack_cpp::dgeev_eigvals_batched(batch, n, a.data(), n, sa, wr.data(), wi.data(), sw, info.data(), 2);
  int failing = 0;
  *rescued = 0;
  for (int b = 0; b < batch; ++b) {
    if (info[b] > 0) {  // DLAHQR did not converge (info < 0 is unrescuable)
      ++*rescued;
      Vec r, i;
      info[b] = cmp::dgeev_reference(n, input.data() + b * sa, n, r, i);
      for (int k = 0; k < n; ++k) {
        wr[static_cast<std::size_t>(b) * n + k] = r[k];
        wi[static_cast<std::size_t>(b) * n + k] = i[k];
      }
    }
    if (info[b] != 0) ++failing;
  }
  return failing;
}

}  // namespace

int main() {
  // ---- 1. every hard7_* case ----------------------------------------------------
  long cases = 0, failed_ours = 0, ok_ours = 0;
  for (const gen::Family& fam : gen::families()) {
    if (fam.name.rfind("hard7_", 0) != 0) continue;
    for (int n : tu::kSizes) {
      if (n > fam.max_n) continue;
      const gen::TestMatrix tm = fam.make(n, 0);
      ++cases;
      Vec wr, wi, rr, ri;
      const int info_ours = ours_one(n, tm.a, tm.lda, wr, wi);
      const int info_ref = cmp::dgeev_reference(n, tm.a.data(), tm.lda, rr, ri);
      CHECK(info_ref == 0, "%s n=%d: reference dgeev_ info=%d", tm.name.c_str(), n, info_ref);
      const std::size_t un = static_cast<std::size_t>(n);
      if (info_ours > 0) {
        ++failed_ours;
        Vec w2, i2;
        CHECK(ours_one(n, tm.a, tm.lda, w2, i2) > 0, "%s n=%d: DLAHQR retry converged", tm.name.c_str(), n);
        Vec sr, si;
        const int info_rescue = cmp::dgeev_reference(n, tm.a.data(), tm.lda, sr, si);
        CHECK(info_rescue == 0, "%s n=%d: rescue info=%d", tm.name.c_str(), n, info_rescue);
        CHECK(tu::bits_equal(sr.data(), rr.data(), un) && tu::bits_equal(si.data(), ri.data(), un),
              "%s n=%d: rescued eigenvalues differ from dgeev_", tm.name.c_str(), n);
      } else {
        ++ok_ours;  // ours converged: equal to dgeev_ bit for bit
        CHECK(tu::bits_equal(wr.data(), rr.data(), un) && tu::bits_equal(wi.data(), ri.data(), un),
              "%s n=%d: converged case differs from dgeev_", tm.name.c_str(), n);
      }
    }
  }
  std::printf("hard7: %ld cases, ours info>0 on %ld (rescued by dgeev_ to info=0), converged on %ld\n", cases,
              failed_ours, ok_ours);
  CHECK(failed_ours >= 36, "only %ld hard7 cases fail DLAHQR (expected at least 36)", failed_ours);

  // ---- 2. a batch mixing normal and hard7 matrices -------------------------------
  const std::vector<gen::Family>& fams = gen::families();
  for (int n : {7, 20, 40}) {
    std::vector<gen::TestMatrix> ms;
    for (int s = 0; s < 4; ++s) ms.push_back(fams[0].make(n, s));  // normal matrices
    int k = 0;
    for (const gen::Family& fam : fams) {
      if (fam.name.rfind("hard7_", 0) != 0) continue;
      ms.push_back(fam.make(n, 0));
      if (++k % 3 == 0) ms.push_back(fams[1].make(n, k));  // interleave normal ones
    }
    const int batch = static_cast<int>(ms.size());
    const std::ptrdiff_t sa = static_cast<std::ptrdiff_t>(n) * n;
    Vec input;
    for (const auto& m : ms) input.insert(input.end(), m.a.begin(), m.a.begin() + sa);

    Vec a0 = input, wr0(static_cast<std::size_t>(batch) * n, cmp::kSentinel), wi0 = wr0;
    std::vector<int> info0(static_cast<std::size_t>(batch));
    const int nfail = lapack_cpp::dgeev_eigvals_batched(batch, n, a0.data(), n, sa, wr0.data(), wi0.data(), n,
                                                        info0.data(), 2);
    Vec wr, wi;
    std::vector<int> info;
    int rescued = 0;
    const int still = batched_with_rescue(batch, n, input, wr, wi, info, &rescued);
    std::printf("batch n=%d: %d matrices, %d failed DLAHQR, %d rescued, %d still failing\n", n, batch, nfail,
                rescued, still);
    CHECK(nfail > 0 && rescued == nfail, "n=%d rescued=%d nfail=%d", n, rescued, nfail);
    CHECK(still == 0, "n=%d: %d matrices still failing after rescue", n, still);
    const std::size_t un = static_cast<std::size_t>(n);
    for (int b = 0; b < batch; ++b) {
      const std::size_t o = static_cast<std::size_t>(b) * un;
      Vec rr, ri;
      const int ir = cmp::dgeev_reference(n, input.data() + b * sa, n, rr, ri);
      CHECK(info[b] == 0 && ir == 0, "n=%d b=%d (%s): info=%d ref=%d", n, b, ms[b].name.c_str(), info[b], ir);
      CHECK(tu::bits_equal(wr.data() + o, rr.data(), un) && tu::bits_equal(wi.data() + o, ri.data(), un),
            "n=%d b=%d (%s): result differs from dgeev_", n, b, ms[b].name.c_str());
      if (info0[b] == 0)  // not failing: the rescue wrapper must leave it unchanged
        CHECK(tu::bits_equal(wr.data() + o, wr0.data() + o, un) && tu::bits_equal(wi.data() + o, wi0.data() + o, un),
              "n=%d b=%d (%s): non-failing result changed by the rescue", n, b, ms[b].name.c_str());
    }
  }
  return tu::finish("test_hard7_rescue");
}
