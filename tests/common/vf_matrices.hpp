#pragma once
// Loader for the vector-fitting (VF) relocation matrices written by scripts/vf/capture.py and the
// 50-digit reference zeros written by scripts/vf/ref_eigs.py.
//
// Refs:    [GUS06] Gustavsen, IEEE Trans. Power Delivery 21(3), 2006, Eq. (10): the new poles are the
//          eigenvalues of H = A - b c~^T / d~.
//
// Binary dump "VFM1" (little endian; the byte layout is documented in scripts/vf/capture.py):
//   header  16 bytes: char magic[4]; int32 version (1); int32 count; int32 N
//   record  24 + 32 N bytes: int32 npair, nreal, elem, flags; float64 d; N x {p_re, p_im, r_re, r_im}
// One file holds the matrices of one dataset at one VF iteration, one per fitted matrix element. The matrices
// are exactly the family of generators.hpp (dpr1_matrix): complex pairs first as 2x2 blocks
// [[Re p, Im p], [-Im p, Re p]] with b = [2, 0], c = [Re r, Im r], then real poles with b = 1, c = r.
//
// Reference CSV (long format "matrix,field,index,re,im", the format of bench_ea --dump / scripts/ea_truth.py):
//   D (1 entry), p and r (n explicit entries, conjugates listed), ref (n zeros at 40 digits, sorted by
//   (re, im)), meta (re = element number in the dump, im = flags). Self-contained: no .bin needed.
//
// Host-only, header-only. Usage:
//   vfm::File f;  std::string err;
//   if (!vfm::load_bin("data/vf/dump/vf_ieee370_N50_it1.bin", f, &err)) ...;
//   gen::TestMatrix t = vfm::to_test_matrix(f.recs[0], f.N, "vf0");   // dense H and Dpr1Data
//   std::vector<vfm::RefMatrix> refs;  vfm::load_ref_csv("data/vf/ref/vf_ieee370_N50_it1_ref.csv", refs);
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "generators.hpp"

namespace vfm {

using cplx = std::complex<double>;

constexpr int kFlagSafeguard = 1;      // |d~| < 1e-8: the 2006 safeguard fixed d~ at +-1e-8
constexpr int kFlagUnstableZero = 2;   // VF would flip at least one zero of this matrix (Re > 0)

struct Record {
  int npair = 0, nreal = 0, elem = 0, flags = 0;
  double d = 1.0;
  std::vector<cplx> p, r;  // npair + nreal entries: pair poles have Im > 0 (conjugate implicit)
  int n() const { return 2 * npair + nreal; }
};

struct File {
  int N = 0;
  std::vector<Record> recs;
};

inline bool load_bin(const std::string& path, File& out, std::string* err = nullptr) {
  auto fail = [&](const char* m) { if (err) *err = std::string(path) + ": " + m; return false; };
  std::ifstream in(path, std::ios::binary);
  if (!in) return fail("cannot open");
  char hdr[16];
  if (!in.read(hdr, 16)) return fail("short header");
  std::int32_t ver, count, N;
  std::memcpy(&ver, hdr + 4, 4);
  std::memcpy(&count, hdr + 8, 4);
  std::memcpy(&N, hdr + 12, 4);
  if (std::memcmp(hdr, "VFM1", 4) != 0 || ver != 1 || count < 0 || N < 0) return fail("not a VFM1 v1 file");
  out.N = N;
  out.recs.clear();
  out.recs.reserve(static_cast<std::size_t>(count));
  std::vector<double> buf(static_cast<std::size_t>(4) * N);
  for (int k = 0; k < count; ++k) {
    std::int32_t h[4];
    double d;
    if (!in.read(reinterpret_cast<char*>(h), 16) || !in.read(reinterpret_cast<char*>(&d), 8) ||
        !in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size() * 8)))
      return fail("truncated record");
    Record r;
    r.npair = h[0]; r.nreal = h[1]; r.elem = h[2]; r.flags = h[3]; r.d = d;
    if (r.npair < 0 || r.nreal < 0 || r.n() != N) return fail("record order != N");
    for (int i = 0; i < r.npair + r.nreal; ++i) {
      r.p.emplace_back(buf[4 * i], buf[4 * i + 1]);
      r.r.emplace_back(buf[4 * i + 2], buf[4 * i + 3]);
    }
    out.recs.push_back(std::move(r));
  }
  return true;
}

// Dense relocation matrix H = A - b c^T / d (column-major, the input of the dense DGEEV kernel) together with
// the DPR1 data (has_dpr1), exactly as gen::dpr1_matrix builds its matrices.
inline gen::TestMatrix to_test_matrix(const Record& rec, int N, const std::string& name) {
  const int n = N;
  gen::TestMatrix tm;
  tm.name = name;
  tm.n = n;
  tm.lda = n > 1 ? n : 1;
  tm.a.assign(static_cast<std::size_t>(tm.lda) * (n > 1 ? n : 1), 0.0);
  tm.standard = true;
  tm.has_dpr1 = true;
  tm.dpr1.d = rec.d;
  std::vector<double> b(n, 0.0), c(n, 0.0);
  int row = 0;
  for (int k = 0; k < rec.npair; ++k) {
    const cplx p = rec.p[k], r = rec.r[k];
    tm.at(row, row) = p.real();      tm.at(row, row + 1) = p.imag();
    tm.at(row + 1, row) = -p.imag(); tm.at(row + 1, row + 1) = p.real();
    b[row] = 2.0;  b[row + 1] = 0.0;
    c[row] = r.real();  c[row + 1] = r.imag();
    tm.dpr1.p.push_back(p); tm.dpr1.r.push_back(r); tm.dpr1.is_real.push_back(0);
    row += 2;
  }
  for (int k = 0; k < rec.nreal; ++k) {
    const cplx p = rec.p[rec.npair + k], r = rec.r[rec.npair + k];
    tm.at(row, row) = p.real();
    b[row] = 1.0;
    c[row] = r.real();
    tm.dpr1.p.push_back(cplx(p.real(), 0.0)); tm.dpr1.r.push_back(cplx(r.real(), 0.0)); tm.dpr1.is_real.push_back(1);
    row += 1;
  }
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) tm.at(i, j) -= b[i] * c[j] / rec.d;
  return tm;
}

// Explicit-conjugate form (p, r) and D for the Ehrlich-Aberth kernel (see gen::dpr1_explicit); returns n.
inline int to_explicit(const Record& rec, cplx* p, cplx* r) {
  int m = 0;
  for (int k = 0; k < rec.npair; ++k) {
    p[m] = rec.p[k]; r[m] = rec.r[k]; ++m;
    p[m] = std::conj(rec.p[k]); r[m] = std::conj(rec.r[k]); ++m;
  }
  for (int k = 0; k < rec.nreal; ++k) { p[m] = rec.p[rec.npair + k]; r[m] = rec.r[rec.npair + k]; ++m; }
  return m;
}

// One matrix of a reference CSV: explicit data, d, and the 50-digit zeros rounded to double (the digits as
// text in `ref_re_text` / `ref_im_text` for comparing at full precision, e.g. with long double / __float128).
struct RefMatrix {
  int elem = 0, flags = 0;
  double d = 1.0;
  std::vector<cplx> p, r, ref;
  std::vector<std::string> ref_re_text, ref_im_text;
};

inline bool load_ref_csv(const std::string& path, std::vector<RefMatrix>& out, std::string* err = nullptr) {
  std::ifstream in(path);
  if (!in) { if (err) *err = path + ": cannot open"; return false; }
  std::string line;
  std::getline(in, line);  // header
  std::map<int, RefMatrix> by;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::stringstream ss(line);
    std::string m, fld, idx, re, im;
    std::getline(ss, m, ','); std::getline(ss, fld, ','); std::getline(ss, idx, ',');
    std::getline(ss, re, ','); std::getline(ss, im, ',');
    if (!im.empty() && im.back() == '\r') im.pop_back();
    RefMatrix& R = by[std::atoi(m.c_str())];
    const std::size_t i = static_cast<std::size_t>(std::atoi(idx.c_str()));
    // the committed CSVs carry numpy reprs, e.g. "np.float64(-628318.5307179587)": strip the wrapper
    auto unwrap = [](std::string& t) {
      const std::size_t o = t.find('(');
      if (o != std::string::npos) { t.erase(0, o + 1); const std::size_t c = t.rfind(')'); if (c != std::string::npos) t.erase(c); }
    };
    unwrap(re); unwrap(im);
    const cplx v(std::strtod(re.c_str(), nullptr), std::strtod(im.c_str(), nullptr));
    auto put = [&](std::vector<cplx>& vec) { if (vec.size() <= i) vec.resize(i + 1); vec[i] = v; };
    if (fld == "D") R.d = v.real();
    else if (fld == "p") put(R.p);
    else if (fld == "r") put(R.r);
    else if (fld == "ref") {
      put(R.ref);
      if (R.ref_re_text.size() <= i) { R.ref_re_text.resize(i + 1); R.ref_im_text.resize(i + 1); }
      R.ref_re_text[i] = re; R.ref_im_text[i] = im;
    } else if (fld == "meta") { R.elem = static_cast<int>(v.real()); R.flags = static_cast<int>(v.imag()); }
  }
  for (auto& kv : by) out.push_back(std::move(kv.second));
  return true;
}

}  // namespace vfm
