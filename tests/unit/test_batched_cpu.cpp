// test_batched_cpu: tests of the thread pool and the batch driver
// (include/lapack_cpp/batched_cpu.hpp), independent of the numerical core.
//
// Refs:    none
//
// Most checks drive the pool with small fake kernels, so they hold whether the
// core headers are stubs (info = -999) or the finished port. The last two
// groups run real kernels (the core, and reference dgeev_) and compare the
// batched result with a plain serial loop, bit for bit.
//
//   A  batched_cpu_plan: thread count and grain
//   B  parallel_for_dynamic: every item exactly once, worker ids in range
//   C  parallel_for_dynamic: the threads really run at the same time
//   D  eigvals_batched_with: per-worker workspaces are disjoint and unshared
//   E  eigvals_batched_with: strided layout, padding untouched, info counting
//   F  dgeev_eigvals_batched == serial dgeev_eigvals per matrix
//   G  eigvals_batched_with(reference dgeev_) == serial dgeev_
//   H  edge cases: empty batch, exception on the calling thread
//   I  compare_eigs (bench_common.hpp), which backs every max|d lambda| printed
//   J  dgeev_eigvals_batched with HqrAlgorithm::kDlaqr0 == serial dgeev_ above
//      n = 75, and kUnsupportedOrder above kMaxMultishiftN
//
// Build and run: make -C tests LAPACK_REF_DIR=... test TESTS=test_batched_cpu
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

#include "bench_common.hpp"
#include "fortran_ref.hpp"
#include "lapack_cpp/batched_cpu.hpp"
#include "test_util.hpp"

namespace lc = lapack_cpp;

namespace {

using Clock = std::chrono::steady_clock;

unsigned hw_threads() {
  const unsigned hc = std::thread::hardware_concurrency();
  return hc > 0 ? hc : 1;
}

// ---- A: plan -----------------------------------------------------------------
void test_plan() {
  // The headline workload: one matrix per grab, as many threads as the machine has.
  lc::BatchedCpuPlan p = lc::batched_cpu_plan(14400, 80, 0);
  CHECK(p.grain == 1, "N=80 grain %d", p.grain);
  CHECK(p.workers == static_cast<int>(std::min<unsigned>(hw_threads(), 14400)),
        "N=80 workers %d vs hw %u", p.workers, hw_threads());

  // Never more threads than matrices.
  p = lc::batched_cpu_plan(3, 80, 16);
  CHECK(p.workers == 3 && p.grain == 1, "3 matrices, 16 threads -> %d workers", p.workers);

  // Tiny matrices: bigger grain, but still >= 8 grabs per thread so the
  // dynamic schedule can balance.
  p = lc::batched_cpu_plan(1000000, 4, 8);
  CHECK(p.workers == 8 && p.grain > 1, "N=4: workers %d grain %d", p.workers, p.grain);
  CHECK(static_cast<long long>(p.grain) * 8 * 8 <= 1000000, "N=4 grain %d leaves < 8 grabs", p.grain);
  p = lc::batched_cpu_plan(100, 4, 8);
  CHECK(p.grain <= 100 / 64 + 1, "small batch of tiny matrices: grain %d", p.grain);

  // Degenerate inputs still give a runnable plan.
  p = lc::batched_cpu_plan(0, 80, 4);
  CHECK(p.workers >= 1 && p.grain >= 1, "empty batch plan");
  p = lc::batched_cpu_plan(100, 80, -5);
  CHECK(p.workers >= 1, "negative thread count");
  p = lc::batched_cpu_plan(100, 0, 2);
  CHECK(p.workers == 2 && p.grain >= 1, "n = 0 plan");
  p = lc::batched_cpu_plan(100, 1 << 30, 2);
  CHECK(p.workers == 2 && p.grain == 1, "huge n must not overflow the grain");
}

// ---- B: coverage ---------------------------------------------------------------
void test_pool_coverage() {
  const int counts[] = {0, 1, 2, 7, 100, 1000, 14400};
  const int workers_list[] = {1, 2, 3, 8, 32};
  const int grains[] = {1, 3, 64};
  for (int count : counts) {
    for (int workers : workers_list) {
      for (int grain : grains) {
        std::vector<std::atomic<int>> visits(static_cast<std::size_t>(count > 0 ? count : 1));
        for (auto& v : visits) v.store(0);
        std::atomic<int> bad_worker(0);
        std::atomic<int> off_thread(0);
        const std::thread::id caller = std::this_thread::get_id();
        lc::parallel_for_dynamic(count, workers, grain, [&](int w, int i) {
          visits[static_cast<std::size_t>(i)].fetch_add(1);
          if (w < 0 || w >= workers) bad_worker.fetch_add(1);
          if (workers == 1 && std::this_thread::get_id() != caller) off_thread.fetch_add(1);
        });
        int wrong = 0;
        for (int i = 0; i < count; ++i)
          if (visits[static_cast<std::size_t>(i)].load() != 1) ++wrong;
        CHECK(wrong == 0, "count=%d workers=%d grain=%d: %d items not visited exactly once",
              count, workers, grain, wrong);
        CHECK(bad_worker.load() == 0, "count=%d workers=%d: worker id out of range", count,
              workers);
        CHECK(off_thread.load() == 0, "workers=1 must run on the calling thread");
      }
    }
  }
}

// ---- C: real concurrency ---------------------------------------------------------
// Every worker blocks inside the body until all workers have entered it. That
// only completes if all threads run at once, whatever the machine's load.
void test_pool_concurrency() {
  const int workers_list[] = {2, 4, 8};
  for (int workers : workers_list) {
    const int count = workers * 4;
    std::vector<std::atomic<int>> seen(static_cast<std::size_t>(workers));
    for (auto& s : seen) s.store(0);
    std::atomic<int> arrived(0);
    std::atomic<int> timed_out(0);
    lc::parallel_for_dynamic(count, workers, 1, [&](int w, int) {
      if (seen[static_cast<std::size_t>(w)].exchange(1) == 0) arrived.fetch_add(1);
      const auto t0 = Clock::now();
      while (arrived.load() < workers) {
        if (Clock::now() - t0 > std::chrono::seconds(10)) {
          timed_out.fetch_add(1);
          return;
        }
        std::this_thread::yield();
      }
    });
    CHECK(timed_out.load() == 0 && arrived.load() == workers,
          "workers=%d: only %d threads ran concurrently", workers, arrived.load());
  }
}

// ---- D: workspace isolation --------------------------------------------------------
void test_workspace_isolation() {
  const int batch = 2000, n = 1, wd = 240;  // wd = 3*80: the size the real core asks for
  std::vector<double> a(static_cast<std::size_t>(batch)), wr(batch), wi(batch);
  for (int m = 0; m < batch; ++m) a[static_cast<std::size_t>(m)] = m + 1;
  std::vector<int> info(batch, -1);

  std::mutex mu;
  std::set<const double*> slices;
  auto kernel = [&](int, double* am, int, double*, double*, double* work) -> int {
    // Stamp the whole workspace with this matrix's token, linger so a second
    // thread sharing the buffer would overwrite it, then verify.
    const double token = am[0];
    for (int i = 0; i < wd; ++i) work[i] = token;
    const auto t0 = Clock::now();
    while (Clock::now() - t0 < std::chrono::microseconds(20)) {
    }
    int bad = 0;
    for (int i = 0; i < wd; ++i) bad += (work[i] != token);
    {
      std::lock_guard<std::mutex> g(mu);
      slices.insert(work);
    }
    return bad != 0;
  };
  const int failed = lc::eigvals_batched_with(kernel, wd, batch, n, a.data(), 1, 1, wr.data(),
                                              wi.data(), 1, info.data(), 8);
  CHECK(failed == 0, "%d matrices saw their workspace clobbered", failed);

  // Slices are disjoint and cache-line spaced.
  CHECK(slices.size() >= 2 && slices.size() <= 8, "%zu distinct workspaces", slices.size());
  const double* prev = nullptr;
  for (const double* p : slices) {
    if (prev != nullptr) {
      const std::ptrdiff_t gap = p - prev;
      CHECK(gap >= wd, "workspaces overlap: gap %td doubles < %d", gap, wd);
      CHECK(gap % 8 == 0, "workspace gap %td doubles is not a whole cache line", gap);
    }
    prev = p;
  }
}

// ---- E: layout, padding, info counting ---------------------------------------------
// Fake kernel with the dgeev_eigvals signature. It reads and writes in place so
// the test sees exactly which memory the driver handed over.
int fake_kernel(int n, double* a, int lda, double* wr, double* wi, double* work) {
  const int info = (a[0] > 0.5) ? 3 : 0;  // pseudo-random failures, ~30% of N(0,1) draws
  for (int i = 0; i < 2 * n; ++i) work[i] = i;  // workspace of 2n doubles is usable
  for (int i = 0; i < n; ++i) {
    wr[i] = a[i + static_cast<std::ptrdiff_t>(i) * lda];
    wi[i] = -2.0 * a[i + static_cast<std::ptrdiff_t>(i) * lda] + work[i];
  }
  a[0] = -12345.0;  // A is overwritten, as in DGEEV
  return info;
}

void test_layout() {
  const int n = 5, lda = 7;
  const std::ptrdiff_t stride_a = static_cast<std::ptrdiff_t>(lda) * n + 3, stride_w = n + 2;
  const int batches[] = {1, 2, 37};
  const int threads[] = {0, 1, 2, 3, 16, 42};
  for (int batch : batches) {
    for (int t : threads) {
      const std::size_t na = static_cast<std::size_t>((batch - 1) * stride_a + static_cast<std::ptrdiff_t>(lda) * n);
      const std::size_t nw = static_cast<std::size_t>((batch - 1) * stride_w + n);
      tu::Rng rng(1000 + batch);
      std::vector<double> a0(na);
      for (double& v : a0) v = rng.normal();
      const std::vector<double> w0(nw, -7777.0);

      // Expected: the same kernel applied serially, with the offsets spelled out
      // independently of the driver.
      std::vector<double> a_ref = a0, wr_ref = w0, wi_ref = w0;
      std::vector<int> info_ref(batch, -1);
      std::vector<double> work(2 * n);
      int failed_ref = 0;
      for (int m = 0; m < batch; ++m) {
        info_ref[m] = fake_kernel(n, &a_ref[static_cast<std::size_t>(m * stride_a)], lda,
                                  &wr_ref[static_cast<std::size_t>(m * stride_w)],
                                  &wi_ref[static_cast<std::size_t>(m * stride_w)], work.data());
        failed_ref += (info_ref[m] != 0);
      }

      std::vector<double> a = a0, wr = w0, wi = w0;
      std::vector<int> info(batch, -1);
      const int failed = lc::eigvals_batched_with(fake_kernel, 2 * n, batch, n, a.data(), lda,
                                                  stride_a, wr.data(), wi.data(), stride_w,
                                                  info.data(), t);
      CHECK(failed == failed_ref, "batch=%d threads=%d: failed %d vs %d", batch, t, failed,
            failed_ref);
      CHECK(info == info_ref, "batch=%d threads=%d: info differs", batch, t);
      CHECK(tu::bits_equal(a.data(), a_ref.data(), na), "batch=%d threads=%d: A differs (first at %ld)",
            batch, t, tu::first_diff(a.data(), a_ref.data(), na));
      CHECK(tu::bits_equal(wr.data(), wr_ref.data(), nw), "batch=%d threads=%d: wr differs", batch, t);
      CHECK(tu::bits_equal(wi.data(), wi_ref.data(), nw), "batch=%d threads=%d: wi differs", batch, t);
    }
  }
}

// ---- F: the real entry point == serial dgeev_eigvals --------------------------------
void test_core_batched() {
  const int sizes[] = {1, 2, 3, 8, 31, 80};
  const int threads[] = {0, 1, 3};
  const int batch = 25;
  for (int n : sizes) {
    const int lda = n + 1;
    const std::ptrdiff_t stride_a = static_cast<std::ptrdiff_t>(lda) * n + 2, stride_w = n + 1;
    const std::size_t na = static_cast<std::size_t>((batch - 1) * stride_a + static_cast<std::ptrdiff_t>(lda) * n);
    const std::size_t nw = static_cast<std::size_t>((batch - 1) * stride_w + n);
    tu::Rng rng(77 + n);
    std::vector<double> a0(na);
    for (double& v : a0) v = rng.normal();
    const std::vector<double> w0(nw, -7777.0);

    std::vector<double> a_ref = a0, wr_ref = w0, wi_ref = w0;
    std::vector<int> info_ref(batch);
    std::vector<double> work(static_cast<std::size_t>(lc::dgeev_eigvals_workspace(n)));
    int failed_ref = 0;
    for (int m = 0; m < batch; ++m) {
      info_ref[m] = lc::dgeev_eigvals(n, &a_ref[static_cast<std::size_t>(m * stride_a)], lda,
                                      &wr_ref[static_cast<std::size_t>(m * stride_w)],
                                      &wi_ref[static_cast<std::size_t>(m * stride_w)], work.data());
      failed_ref += (info_ref[m] != 0);
    }
    for (int t : threads) {
      std::vector<double> a = a0, wr = w0, wi = w0;
      std::vector<int> info(batch, -1);
      const int failed = lc::dgeev_eigvals_batched(batch, n, a.data(), lda, stride_a, wr.data(),
                                                   wi.data(), stride_w, info.data(), t);
      CHECK(failed == failed_ref, "n=%d threads=%d: failed %d vs %d", n, t, failed, failed_ref);
      CHECK(info == info_ref, "n=%d threads=%d: info differs (first %d vs %d)", n, t, info[0],
            info_ref[0]);
      CHECK(tu::bits_equal(a.data(), a_ref.data(), na), "n=%d threads=%d: A differs", n, t);
      CHECK(tu::bits_equal(wr.data(), wr_ref.data(), nw), "n=%d threads=%d: wr differs", n, t);
      CHECK(tu::bits_equal(wi.data(), wi_ref.data(), nw), "n=%d threads=%d: wi differs", n, t);
    }
  }
}

// ---- G: reference dgeev_ through the same driver --------------------------------------
void test_reference_batched() {
  const int sizes[] = {1, 2, 5, 16, 80};
  const int threads[] = {0, 1, 2, 7};
  const int batch = 24;
  for (int n : sizes) {
    const int lda = n;
    const std::ptrdiff_t stride_a = static_cast<std::ptrdiff_t>(n) * n, stride_w = n;
    // Workspace query, as bench_ref does.
    double q = 0.0, dummy = 0.0;
    int qinfo = 0;
    fref::dgeev('N', 'N', n, &dummy, lda, &dummy, &dummy, &dummy, 1, &dummy, 1, &q, -1, qinfo);
    const int lwork = static_cast<int>(q) > 3 * n ? static_cast<int>(q) : 3 * n;
    auto kernel = [lwork](int nn, double* am, int ld, double* wrm, double* wim, double* work) {
      double dum = 0.0;
      int info = 0;
      fref::dgeev('N', 'N', nn, am, ld, wrm, wim, &dum, 1, &dum, 1, work, lwork, info);
      return info;
    };

    std::vector<double> a0;
    for (int m = 0; m < batch; ++m) {
      const std::vector<double> one = tu::random_matrix(n, 5000 + 31 * m + n);
      a0.insert(a0.end(), one.begin(), one.end());
    }
    const std::size_t na = a0.size(), nw = static_cast<std::size_t>(batch) * n;

    std::vector<double> a_ref = a0, wr_ref(nw), wi_ref(nw), work(static_cast<std::size_t>(lwork));
    std::vector<int> info_ref(batch);
    for (int m = 0; m < batch; ++m)
      info_ref[m] = kernel(n, &a_ref[static_cast<std::size_t>(m * stride_a)], lda,
                           &wr_ref[static_cast<std::size_t>(m * stride_w)],
                           &wi_ref[static_cast<std::size_t>(m * stride_w)], work.data());
    for (int t : threads) {
      std::vector<double> a = a0, wr(nw), wi(nw);
      std::vector<int> info(batch, -1);
      const int failed = lc::eigvals_batched_with(kernel, lwork, batch, n, a.data(), lda, stride_a,
                                                  wr.data(), wi.data(), stride_w, info.data(), t);
      CHECK(failed == 0 && info == info_ref, "n=%d threads=%d: info differs, failed=%d", n, t, failed);
      CHECK(tu::bits_equal(wr.data(), wr_ref.data(), nw), "n=%d threads=%d: wr differs", n, t);
      CHECK(tu::bits_equal(wi.data(), wi_ref.data(), nw), "n=%d threads=%d: wi differs", n, t);
      CHECK(tu::bits_equal(a.data(), a_ref.data(), na), "n=%d threads=%d: A differs", n, t);
    }
  }
}

// ---- H: edge cases ----------------------------------------------------------------------
void test_edges() {
  // Empty and negative batches touch nothing and report no failures.
  std::vector<int> info = {42, 42};
  double x = 1.0;
  CHECK(lc::dgeev_eigvals_batched(0, 4, &x, 4, 16, &x, &x, 4, info.data()) == 0, "batch 0");
  CHECK(lc::dgeev_eigvals_batched(-3, 4, &x, 4, 16, &x, &x, 4, info.data()) == 0, "batch -3");
  CHECK(info[0] == 42 && info[1] == 42 && x == 1.0, "empty batch must not write");

  // An exception thrown on the calling thread (worker 0) must drain and join the
  // pool before it propagates, not std::terminate.
  // The spawned workers wait until the caller has entered the body, so the
  // caller is guaranteed an item however the threads are scheduled (a fast pool
  // could otherwise drain all items before worker 0 grabs one).
  std::atomic<bool> caller_in(false);
  std::atomic<int> timed_out(0);
  bool caught = false;
  try {
    lc::parallel_for_dynamic(1000, 4, 1, [&](int w, int) {
      if (w == 0) {
        caller_in.store(true);
        throw std::runtime_error("boom");
      }
      const auto t0 = Clock::now();
      while (!caller_in.load()) {
        if (Clock::now() - t0 > std::chrono::seconds(10)) {
          timed_out.fetch_add(1);
          return;
        }
        std::this_thread::yield();
      }
    });
  } catch (const std::runtime_error&) {
    caught = true;
  }
  CHECK(caught && timed_out.load() == 0, "exception from worker 0 must propagate");
}

// ---- I: the bench's own eigenvalue comparison ---------------------------------------------
// bench_common.hpp's compare_eigs backs every max|d lambda| the benches print, so
// check it: order must not matter, a known perturbation must be recovered, and a
// failed matrix must be skipped rather than compared.
void test_compare_eigs() {
  const int n = 12, batch = 6;
  tu::Rng rng(31337);
  bench::Result ref;
  ref.wr.resize(static_cast<std::size_t>(n) * batch);
  ref.wi.resize(ref.wr.size());
  ref.info.assign(batch, 0);
  for (double& v : ref.wr) v = rng.normal() * 100.0;
  for (double& v : ref.wi) v = rng.normal() * 100.0;

  // Same multiset in reversed order: zero error, but not bit-identical per index.
  bench::Result x = ref;
  for (int m = 0; m < batch; ++m)
    for (int i = 0; i < n; ++i) {
      x.wr[static_cast<std::size_t>(m) * n + i] = ref.wr[static_cast<std::size_t>(m) * n + (n - 1 - i)];
      x.wi[static_cast<std::size_t>(m) * n + i] = ref.wi[static_cast<std::size_t>(m) * n + (n - 1 - i)];
    }
  bench::Delta d = bench::compare_eigs(n, batch, x, ref);
  CHECK(d.have && d.compared == batch && d.skipped == 0, "compared %d skipped %d", d.compared, d.skipped);
  CHECK(d.max_abs == 0.0 && d.max_rel == 0.0, "permutation: max_abs %g", d.max_abs);
  CHECK(d.identical == 0, "reversed order is not bit-identical (%d)", d.identical);

  // Identical copy: every matrix counted as bit-identical.
  d = bench::compare_eigs(n, batch, ref, ref);
  CHECK(d.identical == batch && d.max_abs == 0.0, "self-compare identical=%d", d.identical);

  // One eigenvalue moved by exactly 3e-4 along the real axis (well separated from
  // the others, so the nearest-neighbour match is unambiguous).
  x = ref;
  x.wr[static_cast<std::size_t>(2) * n + 5] += 3e-4;
  d = bench::compare_eigs(n, batch, x, ref);
  CHECK(std::fabs(d.max_abs - 3e-4) < 1e-12, "perturbation recovered as %g", d.max_abs);
  CHECK(d.max_rel > 0.0 && d.max_rel < d.max_abs, "relative error %g", d.max_rel);
  CHECK(d.identical == batch - 1, "5 matrices untouched, identical=%d", d.identical);

  // A matrix that failed on either side is skipped, not compared.
  x = ref;
  x.info[1] = 7;
  bench::Result r2 = ref;
  r2.info[4] = -4;
  d = bench::compare_eigs(n, batch, x, r2);
  CHECK(d.skipped == 2 && d.compared == batch - 2, "skipped %d compared %d", d.skipped, d.compared);

  // NaN eigenvalues report an infinite error instead of being ignored.
  x = ref;
  x.wr[0] = std::nan("");
  d = bench::compare_eigs(n, batch, x, ref);
  CHECK(std::isinf(d.max_abs), "NaN must give inf, got %g", d.max_abs);
}

// The algorithm selector of the batched call.
void test_batched_laqr0() {
  for (int n : {40, 100, 150}) {
    const int batch = 6;
    const std::size_t nn = static_cast<std::size_t>(n) * n;
    std::vector<double> a(nn * batch);
    for (int m = 0; m < batch; ++m) {
      const std::vector<double> am = tu::random_matrix(n, 700 + 10 * n + m, n);
      std::copy(am.begin(), am.end(), a.begin() + nn * m);
    }
    std::vector<double> w = a, wr(static_cast<std::size_t>(n) * batch), wi(wr);
    std::vector<int> info(batch, -99);
    const int failed = lc::dgeev_eigvals_batched(batch, n, w.data(), n, static_cast<std::ptrdiff_t>(nn), wr.data(),
                                                 wi.data(), n, info.data(), 3, true, lc::HqrAlgorithm::kDlaqr0);
    CHECK(failed == 0, "batched kDlaqr0 n=%d: %d failed", n, failed);
    for (int m = 0; m < batch; ++m) {
      std::vector<double> r(a.begin() + nn * m, a.begin() + nn * (m + 1)), rwr(n), rwi(n);
      double q = 0.0, dummy = 0.0;
      int rinfo = -1;
      fref::dgeev('N', 'N', n, r.data(), n, rwr.data(), rwi.data(), &dummy, 1, &dummy, 1, &q, -1, rinfo);
      std::vector<double> work(static_cast<std::size_t>(q));
      fref::dgeev('N', 'N', n, r.data(), n, rwr.data(), rwi.data(), &dummy, 1, &dummy, 1, work.data(),
                  static_cast<int>(q), rinfo);
      CHECK(info[m] == rinfo && tu::bits_equal(&wr[static_cast<std::size_t>(n) * m], rwr.data(), n) &&
                tu::bits_equal(&wi[static_cast<std::size_t>(n) * m], rwi.data(), n),
            "batched kDlaqr0 n=%d matrix %d differs from dgeev_", n, m);
    }
  }
  {  // above the supported order nothing is computed
    const int n = lc::kMaxMultishiftN + 1;
    std::vector<double> a = tu::random_matrix(n, 5, n), wr(n, 1.5), wi(n, 2.5);
    int info = 0;
    const int failed = lc::dgeev_eigvals_batched(1, n, a.data(), n, static_cast<std::ptrdiff_t>(n) * n, wr.data(),
                                                 wi.data(), n, &info, 1, true, lc::HqrAlgorithm::kDlaqr0);
    CHECK(failed == 1 && info == lc::kUnsupportedOrder && wr[0] == 1.5 && wi[n - 1] == 2.5,
          "batched kDlaqr0 n=%d: info %d", n, info);
  }
}

}  // namespace

int main() {
  test_plan();
  test_pool_coverage();
  test_pool_concurrency();
  test_workspace_isolation();
  test_layout();
  test_core_batched();
  test_reference_batched();
  test_edges();
  test_compare_eigs();
  test_batched_laqr0();
  return tu::finish("test_batched_cpu");
}
