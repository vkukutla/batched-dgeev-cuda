// Eigenvalues of one random order-80 matrix (N(0,1)/sqrt(n) entries), computed with this repository's CPU port of DGEEV.
// Used only to draw the README banner. Build: g++ -std=c++17 -O2 -ffp-contract=off -I<repo>/include spectrum.cpp
#include <lapack_cpp/lapack_cpp.hpp>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main() {
  const int n = 80;
  std::mt19937_64 gen(2026);
  std::normal_distribution<double> dist(0.0, 1.0);
  std::vector<double> a(n * n), wr(n), wi(n), work(lapack_cpp::dgeev_eigvals_workspace(n));
  for (auto &x : a) x = dist(gen) / std::sqrt(double(n));
  int info = lapack_cpp::dgeev_eigvals(n, a.data(), n, wr.data(), wi.data(), work.data());
  if (info != 0) return 1;
  std::printf("re,im\n");
  for (int i = 0; i < n; ++i) std::printf("%.12f,%.12f\n", wr[i], wi[i]);
  return 0;
}
