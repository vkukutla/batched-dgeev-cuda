// example_cpu.cpp: eigenvalues on the CPU, one matrix and a batch.
//
// Build (header-only library, no LAPACK needed):
//   g++ -std=c++17 -O2 -ffp-contract=off -pthread -Iinclude examples/example_cpu.cpp -o example_cpu
#include <lapack_cpp/batched_cpu.hpp>  // dgeev_eigvals_batched (host only, std::thread pool)
#include <lapack_cpp/lapack_cpp.hpp>   // dgeev_eigvals (one matrix)

#include <cstdio>
#include <vector>

int main() {
  // ---- one matrix -----------------------------------------------------------
  // A is column-major and is overwritten (balanced, then Hessenberg form).
  const int n = 3;
  std::vector<double> a = {0, 1, 0,    // column 1
                           0, 0, 1,    // column 2
                           6, -11, 6}; // column 3: companion matrix of (z-1)(z-2)(z-3)
  std::vector<double> wr(n), wi(n), work(lapack_cpp::dgeev_eigvals_workspace(n));
  int info = lapack_cpp::dgeev_eigvals(n, a.data(), n, wr.data(), wi.data(), work.data());
  std::printf("one matrix: info = %d\n", info);
  for (int i = 0; i < n; ++i) std::printf("  lambda_%d = %+.15f %+.15fi\n", i, wr[i], wi[i]);

  // ---- a batch ----------------------------------------------------------------
  // Matrix m at a + m*stride_a, its eigenvalues at wr/wi + m*stride_w.
  const int batch = 1000, m_n = 4;
  const std::ptrdiff_t stride_a = m_n * m_n, stride_w = m_n;
  std::vector<double> A(batch * stride_a), WR(batch * stride_w), WI(batch * stride_w);
  std::vector<int> INFO(batch);
  for (int m = 0; m < batch; ++m)  // rotation-like 4x4 blocks: eigenvalues +-i*(m+1), +-2i*(m+1)
    for (int j = 0; j < m_n; ++j)
      for (int i = 0; i < m_n; ++i) {
        double v = 0.0;
        if (i == 0 && j == 1) v = m + 1.0;
        if (i == 1 && j == 0) v = -(m + 1.0);
        if (i == 2 && j == 3) v = 2.0 * (m + 1.0);
        if (i == 3 && j == 2) v = -2.0 * (m + 1.0);
        A[m * stride_a + i + j * m_n] = v;
      }
  const int failed = lapack_cpp::dgeev_eigvals_batched(batch, m_n, A.data(), m_n, stride_a, WR.data(), WI.data(),
                                                       stride_w, INFO.data(), /*num_threads=*/0);
  std::printf("batch of %d: %d matrices with info != 0\n", batch, failed);
  std::printf("  matrix 9: %+g%+gi  %+g%+gi  %+g%+gi  %+g%+gi\n", WR[9 * stride_w], WI[9 * stride_w],
              WR[9 * stride_w + 1], WI[9 * stride_w + 1], WR[9 * stride_w + 2], WI[9 * stride_w + 2],
              WR[9 * stride_w + 3], WI[9 * stride_w + 3]);
  return (info == 0 && failed == 0) ? 0 : 1;
}
