#pragma once
// Run-time check of the host floating-point environment.
//
// HOST-ONLY (reads CPU control registers); lapack_cpp.hpp does not include it.
//
// Bit identity with reference LAPACK assumes the IEEE defaults: round to
// nearest, subnormals kept. Both are per-thread state that any code in the
// process can change at run time: _mm_setcsr / fesetround, or a shared library
// built with GCC -ffast-math, which links crtfastmath.o and sets FTZ and DAZ at
// load time. The compile-time guards in config.hpp cannot see that. With FTZ
// (flush-to-zero: subnormal results become 0) or DAZ (denormals-are-zero:
// subnormal operands read as 0) set, matrices whose entries or intermediates
// are subnormal give different eigenvalues; with another rounding mode every
// matrix does.
//
// fp_environment_status() reads the CALLING thread's state: MXCSR on x86-64
// (bits 6 DAZ, 13-14 RC, 15 FTZ), FPCR on AArch64 (bit 24 FZ, 22-23 RMode),
// and fegetround() everywhere. A few nanoseconds; the batched drivers call it
// once per call. Threads the drivers spawn start with the environment the OS
// gives a new thread, which is not always the caller's: Linux copies it from
// the creating thread, Windows starts every thread with the defaults
// (results/fpenv/ftz_daz_experiment.txt), so on Windows the check is
// conservative for the worker threads and exact for the calling thread
// (worker 0).
#include <cfenv>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#define LAPACK_CPP_FPENV_X86 1
#include <xmmintrin.h>
#elif defined(__aarch64__) && defined(__GNUC__)
#define LAPACK_CPP_FPENV_AARCH64 1
#endif

namespace lapack_cpp {

// Whole-call error of the CPU batched driver when the environment is not the
// IEEE default (same value as lapack_cpp::cuda::kErrFpEnv).
constexpr int kErrFpEnv = -1004;

// Bits of fp_environment_status(); 0 = IEEE defaults.
constexpr int kFpEnvFtz = 1;       // flush-to-zero (MXCSR.FTZ, FPCR.FZ)
constexpr int kFpEnvDaz = 2;       // denormals-are-zero (MXCSR.DAZ; AArch64 FZ covers inputs too)
constexpr int kFpEnvRounding = 4;  // rounding mode not round-to-nearest (MXCSR.RC, FPCR.RMode)
constexpr int kFpEnvFeRound = 8;   // fegetround() != FE_TONEAREST (x87 control word, or the C runtime's view)

inline int fp_environment_status() {
  int s = 0;
#if defined(LAPACK_CPP_FPENV_X86)
  const unsigned csr = _mm_getcsr();
  if (csr & (1u << 15)) s |= kFpEnvFtz;
  if (csr & (1u << 6)) s |= kFpEnvDaz;
  if (csr & (3u << 13)) s |= kFpEnvRounding;  // 00 = round to nearest
#elif defined(LAPACK_CPP_FPENV_AARCH64)
  unsigned long long fpcr;
  __asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr));
  if (fpcr & (1ull << 24)) s |= kFpEnvFtz | kFpEnvDaz;
  if (fpcr & (3ull << 22)) s |= kFpEnvRounding;
#endif
  if (std::fegetround() != FE_TONEAREST) s |= kFpEnvFeRound;
  return s;
}

inline bool fp_environment_ok() { return fp_environment_status() == 0; }

}  // namespace lapack_cpp
