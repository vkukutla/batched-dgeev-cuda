#pragma once
// Loader for the real-world matrix families written by scripts/families/ (power-system state matrices,
// GRI-Mech 3.0 chemical Jacobians) and the converted MPSolve secular test files.
//
// Batch file ("DGEEVFAM", scripts/families/famio.py), little endian:
//   char magic[8] = "DGEEVFAM"; int32 version = 1; int32 n; int64 batch; int64 reserved;
//   then batch matrices of n*n float64, each column-major with lda = n.
//
// Secular file ("DGEEVSEC", scripts/families/convert_secsolve.py): one instance of
//   sigma(z) = D + sum_k r_k / (z - p_k),
//   char magic[8]; int32 version = 1; int32 n; int64 reserved; double D; p[n] as (re, im); r[n] as (re, im).
//   (MPSolve's S(x) = sum a_i/(x - b_i) - 1 has D = -1, r = a, p = b.)
//
// Host-only, header-only; no LAPACK needed.
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace fam {

struct Batch {
  int n = 0;
  std::int64_t batch = 0;
  std::vector<double> a;  // batch * n * n, column-major per matrix
  const double* matrix(std::int64_t m) const { return a.data() + static_cast<std::size_t>(m) * n * n; }
};

// Returns false (and prints to stderr) on any error. `max_batch` > 0 keeps only the first max_batch matrices.
inline bool load_batch(const std::string& path, Batch& out, std::int64_t max_batch = 0) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) { std::fprintf(stderr, "family_matrices: cannot open %s\n", path.c_str()); return false; }
  char magic[8];
  std::int32_t ver = 0, n = 0;
  std::int64_t batch = 0, reserved = 0;
  bool ok = std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, "DGEEVFAM", 8) == 0 &&
            std::fread(&ver, 4, 1, f) == 1 && std::fread(&n, 4, 1, f) == 1 && std::fread(&batch, 8, 1, f) == 1 &&
            std::fread(&reserved, 8, 1, f) == 1 && ver == 1 && n > 0 && batch >= 0;
  if (!ok) { std::fprintf(stderr, "family_matrices: %s is not a DGEEVFAM v1 file\n", path.c_str()); std::fclose(f); return false; }
  if (max_batch > 0 && batch > max_batch) batch = max_batch;
  out.n = n;
  out.batch = batch;
  out.a.resize(static_cast<std::size_t>(batch) * n * n);
  ok = std::fread(out.a.data(), sizeof(double), out.a.size(), f) == out.a.size();
  std::fclose(f);
  if (!ok) std::fprintf(stderr, "family_matrices: %s is truncated\n", path.c_str());
  return ok;
}

struct Secular {
  int n = 0;
  double D = -1.0;
  std::vector<std::complex<double>> p, r;
  bool is_real() const {
    for (int k = 0; k < n; ++k) if (p[k].imag() != 0.0 || r[k].imag() != 0.0) return false;
    return true;
  }
  // Real DPR1 matrix diag(p) - 1 r^T / D, column-major, for real instances (the input of the dense kernel);
  // its eigenvalues are the zeros of sigma.
  std::vector<double> dense_real() const {
    std::vector<double> h(static_cast<std::size_t>(n) * n, 0.0);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) h[i + static_cast<std::size_t>(j) * n] = -r[j].real() / D + (i == j ? p[i].real() : 0.0);
    return h;
  }
};

inline bool load_secular(const std::string& path, Secular& out) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) { std::fprintf(stderr, "family_matrices: cannot open %s\n", path.c_str()); return false; }
  char magic[8];
  std::int32_t ver = 0, n = 0;
  std::int64_t reserved = 0;
  bool ok = std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, "DGEEVSEC", 8) == 0 && std::fread(&ver, 4, 1, f) == 1 &&
            std::fread(&n, 4, 1, f) == 1 && std::fread(&reserved, 8, 1, f) == 1 && ver == 1 && n > 0;
  if (ok) {
    std::vector<double> pr(2 * static_cast<std::size_t>(n)), rr(2 * static_cast<std::size_t>(n));
    ok = std::fread(&out.D, 8, 1, f) == 1 && std::fread(pr.data(), 8, pr.size(), f) == pr.size() &&
         std::fread(rr.data(), 8, rr.size(), f) == rr.size();
    out.n = n;
    out.p.resize(n);
    out.r.resize(n);
    for (int k = 0; k < n && ok; ++k) {
      out.p[k] = {pr[2 * k], pr[2 * k + 1]};
      out.r[k] = {rr[2 * k], rr[2 * k + 1]};
    }
  }
  std::fclose(f);
  if (!ok) std::fprintf(stderr, "family_matrices: %s is not a valid DGEEVSEC v1 file\n", path.c_str());
  return ok;
}

// Reference zeros written by convert_secsolve.py (rank,re,im with 50 digits; read as doubles).
inline bool load_secular_ref(const std::string& path, std::vector<std::complex<double>>& z) {
  std::FILE* f = std::fopen(path.c_str(), "r");
  if (!f) return false;
  char line[1024];
  z.clear();
  if (!std::fgets(line, sizeof line, f)) { std::fclose(f); return false; }  // header
  while (std::fgets(line, sizeof line, f)) {
    int rank;
    char re[512], im[512];
    if (std::sscanf(line, "%d,%511[^,],%511s", &rank, re, im) == 3) z.emplace_back(std::strtod(re, nullptr), std::strtod(im, nullptr));
  }
  std::fclose(f);
  return !z.empty();
}

}  // namespace fam
