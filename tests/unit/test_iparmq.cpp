// Unit test: lapack_cpp IPARMQ values (iparmq.hpp) vs the reference IPARMQ and
// ILAENV, exhaustively.
//
// Refs:    [LAP12]; [Bye07]
//
// For every NH from -2 to 20000 and a set of much larger ones, for ISPEC =
// 12..16 and the names DHSEQR, DLAQR0, DLAQR3, DLAQR4, DLAQR5, with several
// ILO (so NH = IHI-ILO+1 is not confused with N or IHI) and several OPTS, N and
// LWORK values, which IPARMQ must ignore.
#include <cstddef>
#include <cstring>
#include <vector>

#include "fortran_ref.hpp"
#include "lapack_cpp/iparmq.hpp"
#include "test_util.hpp"

extern "C" {
int iparmq_(const int* ispec, const char* name, const char* opts, const int* n, const int* ilo,
            const int* ihi, const int* lwork, std::size_t name_len, std::size_t opts_len);
int ilaenv_(const int* ispec, const char* name, const char* opts, const int* n1, const int* n2,
            const int* n3, const int* n4, std::size_t name_len, std::size_t opts_len);
}

namespace lc = lapack_cpp;

namespace {

const char* const kNames[] = {"DHSEQR", "DLAQR0", "DLAQR3", "DLAQR4", "DLAQR5"};
const char* const kOpts[] = {"EN", "SV", "SN", "EV"};

int expected(int ispec, int nh) {
  switch (ispec) {
    case 12: return lc::kHqrNmin;
    case 13: return lc::iparmq_nwr(nh);
    case 14: return lc::kHqrNibble;
    case 15: return lc::iparmq_nsr(nh);
    default: return lc::iparmq_kacc22(nh);
  }
}

long g_calls = 0;

void check_nh(int nh, int ilo, int variant) {
  const int ihi = ilo + nh - 1;
  // N and LWORK are not used by these ISPECs; vary them to show it.
  const int n = variant % 3 == 0 ? ihi : (variant % 3 == 1 ? 7 : 100000);
  const int lwork = variant % 2 == 0 ? -1 : 12345;
  const char* opts = kOpts[variant % 4];
  for (int ispec = 12; ispec <= 16; ++ispec) {
    const int ours = expected(ispec, nh);
    for (const char* name : kNames) {
      const int a = iparmq_(&ispec, name, opts, &n, &ilo, &ihi, &lwork, std::strlen(name), 2);
      const int b = ilaenv_(&ispec, name, opts, &n, &ilo, &ihi, &lwork, std::strlen(name), 2);
      g_calls += 2;
      CHECK(ours == a && ours == b, "ispec=%d name=%s nh=%d ilo=%d: ours=%d iparmq=%d ilaenv=%d",
            ispec, name, nh, ilo, ours, a, b);
    }
  }
}

}  // namespace

int main() {
  std::vector<int> nhs;
  for (int nh = -2; nh <= 20000; ++nh) nhs.push_back(nh);  // nh < 1 included on purpose
  for (int nh : {32767, 32768, 65536, 100000, 1000000, 16777216, 16777217, 123456789,
                 500000000, 1000000000})
    nhs.push_back(nh);

  int variant = 0;
  for (int nh : nhs)
    for (int ilo : {1, 2, 17, 1000}) check_nh(nh, ilo, variant++);

  // Properties the task asks for: shifts even and >= 2; the two stated facts
  // about this source (KACC22 is 0 below 14 shifts and 2 otherwise; NW = NS up
  // to NH = 500). The Fortran comparison above makes them facts about IPARMQ.
  for (int nh = 1; nh <= 20000; ++nh) {
    const int ns = lc::iparmq_nsr(nh);
    CHECK(ns >= 2 && ns % 2 == 0, "nsr(%d)=%d", nh, ns);
    CHECK(lc::iparmq_kacc22(nh) == (ns < 14 ? 0 : 2), "kacc22(%d)", nh);
    if (nh <= 500) CHECK(lc::iparmq_nwr(nh) == ns, "nwr(%d) != nsr", nh);
    if (nh > 500) CHECK(lc::iparmq_nwr(nh) == 3 * ns / 2, "nwr(%d) != 3*nsr/2", nh);
  }

  std::printf("iparmq: %ld Fortran calls compared (nh -2..20000 and 10 larger values)\n", g_calls);
  return tu::finish("test_iparmq");
}
