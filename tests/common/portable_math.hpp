#pragma once
// Portable elementary functions for the test generators (namespace tu::dm).
//
// The standard library's random distributions (std::normal_distribution, std::uniform_*_distribution,
// std::shuffle) are implementation-defined, and libm's transcendental functions (pow, sin, cos, log, hypot, the
// complex abs and division) differ in the last bit between MSVC, MinGW and glibc. Every test matrix that enters a
// reported number is therefore generated from
//   * std::mt19937_64, whose output sequence the C++ standard fixes bit for bit, and
//   * the functions below, which use only + - * / and sqrt (all correctly rounded in IEEE-754 binary64) in a fixed
//     order, so the same bits come out on every compiler that does not contract a*b+c into an FMA. The
//     repository's bit-identity builds already require contraction off (GCC -ffp-contract=off, MSVC /fp:strict).
// Accuracy is about 1e-16 relative, which is all a test generator needs; the point is determinism.
// Verified by tests/validation/rng_dump.cpp: the dumps of a MinGW GCC and an MSVC build are byte-identical.
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>

namespace tu {
namespace dm {

inline std::uint64_t bits_(double x) {
  std::uint64_t u;
  std::memcpy(&u, &x, sizeof u);
  return u;
}
inline double from_bits_(std::uint64_t u) {
  double x;
  std::memcpy(&x, &u, sizeof x);
  return x;
}

// Natural logarithm of a positive finite normal double.
inline double log(double x) {
  const std::uint64_t b = bits_(x);
  int e = static_cast<int>((b >> 52) & 0x7ffu) - 1023;
  double m = from_bits_((b & 0x000FFFFFFFFFFFFFull) | (1023ull << 52));  // [1, 2)
  if (m > 1.4142135623730951) { m = m * 0.5; ++e; }                       // [0.7071, 1.4142]
  const double s = (m - 1.0) / (m + 1.0), s2 = s * s;                     // |s| <= 0.1716
  // log m = 2 s (1 + s2/3 + s2^2/5 + ...)
  double q = 1.0 / 25.0;
  q = q * s2 + 1.0 / 23.0; q = q * s2 + 1.0 / 21.0; q = q * s2 + 1.0 / 19.0; q = q * s2 + 1.0 / 17.0;
  q = q * s2 + 1.0 / 15.0; q = q * s2 + 1.0 / 13.0; q = q * s2 + 1.0 / 11.0; q = q * s2 + 1.0 / 9.0;
  q = q * s2 + 1.0 / 7.0;  q = q * s2 + 1.0 / 5.0;  q = q * s2 + 1.0 / 3.0;  q = q * s2 + 1.0;
  return static_cast<double>(e) * 0.6931471805599453 + 2.0 * s * q;
}

// 2^x for |x| < 1000: integer part by the exponent field, Taylor series of exp(f ln 2) for |f| <= 0.5.
inline double exp2(double x) {
  const long long ki = x < 0.0 ? -static_cast<long long>(0.5 - x) : static_cast<long long>(x + 0.5);
  const double y = (x - static_cast<double>(ki)) * 0.6931471805599453;  // |y| <= 0.3466
  double q = 1.0 / 16.0;
  q = q * y + 1.0 / 15.0; q = q * y + 1.0 / 14.0; q = q * y + 1.0 / 13.0; q = q * y + 1.0 / 12.0;
  q = q * y + 1.0 / 11.0; q = q * y + 1.0 / 10.0; q = q * y + 1.0 / 9.0;  q = q * y + 1.0 / 8.0;
  q = q * y + 1.0 / 7.0;  q = q * y + 1.0 / 6.0;  q = q * y + 1.0 / 5.0;  q = q * y + 1.0 / 4.0;
  q = q * y + 1.0 / 3.0;  q = q * y + 1.0 / 2.0;  q = q * y + 1.0;        q = q * y + 1.0;
  return q * from_bits_(static_cast<std::uint64_t>(1023 + ki) << 52);
}

// 10^x for |x| < 300.
inline double pow10(double x) { return exp2(x * 3.321928094887362); }
// a^b for a > 0 (|b log2 a| < 1000).
inline double pow(double a, double b) { return exp2(b * log(a) * 1.4426950408889634); }

// sin and cos of x, |x| < 1e5: Cody-Waite reduction by pi/2, Taylor series on [-pi/4, pi/4].
inline void sincos(double x, double& s, double& c) {
  const double t = x * 0.6366197723675814;
  const long long qi = t < 0.0 ? -static_cast<long long>(0.5 - t) : static_cast<long long>(t + 0.5);
  const double q = static_cast<double>(qi);
  double r = x - q * 1.57079632673412561417e+00;
  r = r - q * 6.07710050630396597660e-11;
  r = r - q * 2.02226624879595063154e-21;
  const double r2 = r * r;
  // sin r = r (1 - r2/6 (1 - r2/20 (1 - r2/42 (1 - r2/72 (1 - r2/110 (1 - r2/156 (1 - r2/210 (1 - r2/272)))))))
  double u = 1.0 - r2 / 272.0;
  u = 1.0 - r2 / 210.0 * u; u = 1.0 - r2 / 156.0 * u; u = 1.0 - r2 / 110.0 * u; u = 1.0 - r2 / 72.0 * u;
  u = 1.0 - r2 / 42.0 * u;  u = 1.0 - r2 / 20.0 * u;  u = 1.0 - r2 / 6.0 * u;
  const double sr = r * u;
  // cos r = 1 - r2/2 (1 - r2/12 (1 - r2/30 (1 - r2/56 (1 - r2/90 (1 - r2/132 (1 - r2/182 (1 - r2/240)))))))
  double v = 1.0 - r2 / 240.0;
  v = 1.0 - r2 / 182.0 * v; v = 1.0 - r2 / 132.0 * v; v = 1.0 - r2 / 90.0 * v; v = 1.0 - r2 / 56.0 * v;
  v = 1.0 - r2 / 30.0 * v;  v = 1.0 - r2 / 12.0 * v;  v = 1.0 - r2 / 2.0 * v;
  switch (((qi % 4) + 4) % 4) {
    case 0: s = sr; c = v; break;
    case 1: s = v; c = -sr; break;
    case 2: s = -sr; c = -v; break;
    default: s = -v; c = sr; break;
  }
}
inline double sin(double x) { double s, c; sincos(x, s, c); return s; }
inline double cos(double x) { double s, c; sincos(x, s, c); return c; }

// sqrt(a^2 + b^2) without scaling (the generators stay far from overflow).
inline double hypot(double a, double b) { return std::sqrt(a * a + b * b); }
inline double abs(const std::complex<double>& z) { return hypot(z.real(), z.imag()); }

// a * b, textbook formula in a fixed operation order.
inline std::complex<double> mul(const std::complex<double>& a, const std::complex<double>& b) {
  return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()};
}
// a / b, Smith's algorithm in a fixed operation order.
inline std::complex<double> div(const std::complex<double>& a, const std::complex<double>& b) {
  const double ar = a.real(), ai = a.imag(), br = b.real(), bi = b.imag();
  if (std::fabs(br) >= std::fabs(bi)) {
    const double t = bi / br, d = br + bi * t;
    return {(ar + ai * t) / d, (ai - ar * t) / d};
  }
  const double t = br / bi, d = br * t + bi;
  return {(ar * t + ai) / d, (ai * t - ar) / d};
}

// ---- double-double (about 106 bits) complex arithmetic ---------------------------------------------------------------
// Used where a generator needs more than double precision (residues from prescribed near-multiple zeros). Error-free
// transformations by Knuth's TwoSum and Dekker's splitting TwoProduct (no fma, so no dependence on hardware or library
// fma); an unfused build gives the same bits everywhere. long double is not used: it is 64-bit on MSVC and 80-bit on GCC.
namespace dd {

struct R {  // unevaluated sum hi + lo
  double hi, lo;
};
inline R two_sum(double a, double b) {
  const double s = a + b, bb = s - a;
  return {s, (a - (s - bb)) + (b - bb)};
}
inline R quick_two_sum(double a, double b) {
  const double s = a + b;
  return {s, b - (s - a)};
}
inline R two_prod(double a, double b) {
  const double p = a * b;
  const double ca = 134217729.0 * a, ah = ca - (ca - a), al = a - ah;
  const double cb = 134217729.0 * b, bh = cb - (cb - b), bl = b - bh;
  return {p, ((ah * bh - p) + ah * bl + al * bh) + al * bl};
}
inline R add(R a, R b) {
  R s = two_sum(a.hi, b.hi);
  const R t = two_sum(a.lo, b.lo);
  s.lo += t.hi;
  s = quick_two_sum(s.hi, s.lo);
  s.lo += t.lo;
  return quick_two_sum(s.hi, s.lo);
}
inline R neg(R a) { return {-a.hi, -a.lo}; }
inline R sub(R a, R b) { return add(a, neg(b)); }
inline R mul(R a, R b) {
  R p = two_prod(a.hi, b.hi);
  p.lo += a.hi * b.lo + a.lo * b.hi;
  return quick_two_sum(p.hi, p.lo);
}
inline R div(R a, R b) {
  const double q1 = a.hi / b.hi;
  R r = sub(a, mul(R{q1, 0.0}, b));
  const double q2 = r.hi / b.hi;
  r = sub(r, mul(R{q2, 0.0}, b));
  const double q3 = r.hi / b.hi;
  R q = quick_two_sum(q1, q2);
  return add(q, R{q3, 0.0});
}

struct C {
  R re, im;
};
inline C from(double re, double im) { return {{re, 0.0}, {im, 0.0}}; }
inline C sub(C a, C b) { return {sub(a.re, b.re), sub(a.im, b.im)}; }
inline C mul(C a, C b) { return {sub(mul(a.re, b.re), mul(a.im, b.im)), add(mul(a.re, b.im), mul(a.im, b.re))}; }
inline C div(C a, C b) {
  const R den = add(mul(b.re, b.re), mul(b.im, b.im));
  const C num = mul(a, C{b.re, neg(b.im)});
  return {div(num.re, den), div(num.im, den)};
}
inline std::complex<double> to_double(C a) { return {a.re.hi + a.re.lo, a.im.hi + a.im.lo}; }

}  // namespace dd

}  // namespace dm
}  // namespace tu
