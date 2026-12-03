// Ehrlich-Aberth batched root finder for DPR1 matrices: see dpr1_eigvals_ea.cuh.
#include "dpr1_eigvals_ea.cuh"
#include <vector>  // (on this line so that the line numbers cited in the paper stay valid)
#include <cfloat>
#include <cmath>

namespace lapack_cpp {
namespace cuda {
namespace ea {
namespace {

struct cd {
  double x, y;
};
__device__ __forceinline__ cd mk(double x, double y) { return {x, y}; }
__device__ __forceinline__ cd operator+(cd a, cd b) { return {a.x + b.x, a.y + b.y}; }
__device__ __forceinline__ cd operator-(cd a, cd b) { return {a.x - b.x, a.y - b.y}; }
__device__ __forceinline__ cd operator*(cd a, cd b) { return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x}; }
__device__ __forceinline__ double nrm2(cd a) { return a.x * a.x + a.y * a.y; }
// 1 / a: one real reciprocal, then multiplies.
__device__ __forceinline__ cd rcp(cd a) {
  const double t = 1.0 / nrm2(a);
  return {a.x * t, -a.y * t};
}
__device__ __forceinline__ cd operator/(cd a, cd b) { return a * rcp(b); }

// ---------------------------------------------------------------------------------------------
// Directed-rounding helpers for the certificate. Positive normal doubles are carried as
// (mantissa in [0.5, 1)) * 2^exponent, so products of many factors neither overflow nor need logs.
// ---------------------------------------------------------------------------------------------
constexpr double kU = 1.1102230246251565e-16;          // 2^-53
constexpr double kNnLo = 1.0e-288;                      // ~2^-956: |x - p|^2 range accepted by the certificate
constexpr double kNnHi = 1.0e288;

__device__ __forceinline__ void split_pos(double v, int& ex, double& f) {  // v positive normal: v = f 2^ex, f in [0.5,1)
  const unsigned long long b = static_cast<unsigned long long>(__double_as_longlong(v));
  ex = static_cast<int>((b >> 52) & 0x7ffull) - 1022;
  f = __longlong_as_double(static_cast<long long>((b & 0x800FFFFFFFFFFFFFull) | (1022ull << 52)));
}

struct MX {  // m * 2^e, m in [0.5, 1]
  double m;
  int e;
};
__device__ __forceinline__ MX mx_one() { return {0.5, 1}; }
// m <- m * v rounded up (v is an UPPER bound), v positive normal
__device__ __forceinline__ void mx_mul_up(MX& a, double v) {
  int ex;
  double f;
  split_pos(v, ex, f);
  a.m = __dmul_ru(a.m, f);
  a.e += ex;
  if (a.m < 0.5) { a.m *= 2.0; a.e -= 1; }  // exact
}
// m <- m * v rounded down (v is a LOWER bound)
__device__ __forceinline__ void mx_mul_dn(MX& a, double v) {
  int ex;
  double f;
  split_pos(v, ex, f);
  a.m = __dmul_rd(a.m, f);
  a.e += ex;
  if (a.m < 0.5) { a.m *= 2.0; a.e -= 1; }
}

// Interval bounds of |a - b| for doubles a, b: lower and upper (both exact enclosures).
__device__ __forceinline__ double absdiff_lo(double a, double b) {
  const double lo = __dsub_rd(a, b), hi = __dsub_ru(a, b);
  return lo > 0.0 ? lo : (hi < 0.0 ? -hi : 0.0);
}
__device__ __forceinline__ double absdiff_hi(double a, double b) {
  return fmax(fabs(__dsub_rd(a, b)), fabs(__dsub_ru(a, b)));
}
// lower bound of |x - y|^2 (x, y complex)
__device__ __forceinline__ double dist2_lo(cd x, cd y) {
  const double ax = absdiff_lo(x.x, y.x), ay = absdiff_lo(x.y, y.y);
  return __dadd_rd(__dmul_rd(ax, ax), __dmul_rd(ay, ay));
}

struct Args {
  int n, max_sweeps, kick_sweep;
  double kick_eps, real_offset, tol, bw_factor, distinct_tol;
  const double2* p;
  const double2* r;
  const double* D;
  const double2* zin;  // non-null: certify these approximations, no iteration
  double2* z;
  double* wr;
  double* wi;
  std::ptrdiff_t wstride;
  int* status;
  int* sweeps;
  double* bound;
  double* radius;
  double* berr;
  int certify, symmetrize;
};

__global__ void k_secular_ea(Args g) {
  // dynamic shared: p[n], r[n], z[n] (double2), R[n], aux[n] (double), part[n], slot[n] (int)
  extern __shared__ double2 sm[];
  __shared__ int s_fail;      // bit 0: status 1, bit 1: status 2
  __shared__ int s_sym;       // input exactly conjugate closed (and symmetrisation requested)
  __shared__ int s_symdone;   // output was symmetrised
  const int n = g.n, tid = threadIdx.x;
  const std::ptrdiff_t mm = blockIdx.x;
  double2* sp = sm;
  double2* sr = sm + n;
  double2* sz = sm + 2 * n;
  double* sR = reinterpret_cast<double*>(sm + 3 * n);
  double* sA = sR + n;
  int* spart = reinterpret_cast<int*>(sA + n);
  int* sslot = spart + n;

  if (tid == 0) { s_fail = 0; s_sym = 0; s_symdone = 0; }
  const double D = g.D[mm];
  __syncthreads();

  // ---- scale so max |p| ~ 1 by an EXACT power of two; reject non-finite data, D == 0, inexact scaling ----
  double smax = 0.0;
  bool badin = (D == 0.0) || !isfinite(D);
  for (int k = 0; k < n; ++k) {
    const double2 q = g.p[mm * n + k], c = g.r[mm * n + k];
    smax = fmax(smax, fmax(fabs(q.x), fabs(q.y)));
    badin = badin || !isfinite(q.x) || !isfinite(q.y) || !isfinite(c.x) || !isfinite(c.y);
  }
  if (!(smax > 0.0) || !isfinite(smax)) smax = 1.0;
  int sex;
  {
    int ex;
    frexp(smax, &ex);
    if (ex > 900 || ex < -900) { badin = true; ex = 0; }
    sex = ex;
    smax = ldexp(1.0, ex);
  }
  const double sinv = ldexp(1.0, -sex);
  bool inexact = false;
  for (int k = tid; k < n; k += blockDim.x) {
    const double2 q = g.p[mm * n + k], c = g.r[mm * n + k];
    const double2 qs = make_double2(q.x * sinv, q.y * sinv), cs = make_double2(c.x * sinv, c.y * sinv);
    sp[k] = qs;
    sr[k] = cs;
    // the certificate needs EXACT scaled inputs: (v 2^-e) 2^e == v (fails only on under/overflow)
    if (!(qs.x * smax == q.x && qs.y * smax == q.y && cs.x * smax == c.x && cs.y * smax == c.y)) inexact = true;
  }
  if (badin || inexact) atomicOr(&s_fail, 1);
  __syncthreads();
  const bool act = tid < n;
  const bool bad_input = s_fail != 0;

  // ---- exact conjugate-closure of the input (so q is real) ----
  if (act && !bad_input && g.symmetrize) {
    const double2 pk = sp[tid], rk = sr[tid];
    bool ok = true;
    if (pk.y == 0.0) {
      ok = (rk.y == 0.0);
    } else {
      int same = 0, conj = 0;
      for (int j = 0; j < n; ++j) {
        const double2 pj = sp[j], rj = sr[j];
        same += (pj.x == pk.x && pj.y == pk.y && rj.x == rk.x && rj.y == rk.y);
        conj += (pj.x == pk.x && pj.y == -pk.y && rj.x == rk.x && rj.y == -rk.y);
      }
      ok = (same == conj);
    }
    if (!ok) atomicOr(&s_sym, 2);
  }
  __syncthreads();
  const bool sym = g.symmetrize && !bad_input && (s_sym == 0);

  cd z = mk(0.0, 0.0);
  bool done = !act || bad_input || g.zin != nullptr;
  if (act && !bad_input && g.zin) {
    const double2 q = g.zin[mm * n + tid];
    z = mk(q.x * sinv, q.y * sinv);
    sz[tid] = make_double2(z.x, z.y);
  } else if (act && !bad_input) {
    // Start: pole minus its own term's Newton step, z0 = p - r / (D + sum_{j!=k} r_j/(p_k-p_j)).
    const cd pk = mk(sp[tid].x, sp[tid].y);
    cd acc = mk(D, 0.0);
    for (int j = 0; j < n; ++j) {
      if (j == tid) continue;
      acc = acc + mk(sr[j].x, sr[j].y) / (pk - mk(sp[j].x, sp[j].y));
    }
    z = pk - mk(sr[tid].x, sr[tid].y) / acc;
    if (pk.y == 0.0) {  // real pole: leave the real axis, alternating sides by rank among real poles
      int cnt = 0;
      for (int j = 0; j < tid; ++j) cnt += (sp[j].y == 0.0);
      const double sgn = (cnt & 1) ? -1.0 : 1.0;
      z.y += sgn * g.real_offset * hypot(z.x, z.y);
    }
    sz[tid] = make_double2(z.x, z.y);
  }
  __syncthreads();

  double kc, ks;
  sincospi(2.0 * fmod(tid * (0.6180339887 * 7.0) + 0.3, 1.0), &ks, &kc);  // kick direction per root

  const double bwlim = g.bw_factor * kU;
  int bwcnt = 0;
  int used = 0;
  for (int sweep = 1; sweep <= g.max_sweeps; ++sweep) {
    cd c = mk(0.0, 0.0);
    if (!done) {
      cd s = mk(D, 0.0), spp = mk(0.0, 0.0), pol = mk(0.0, 0.0);
      double sab = fabs(D);
      for (int k = 0; k < n; ++k) {
        const cd inv = rcp(z - mk(sp[k].x, sp[k].y));
        const cd rk = mk(sr[k].x, sr[k].y);
        const cd t = rk * inv;
        s = s + t;
        sab += fabs(t.x) + fabs(t.y);
        spp = spp - t * inv;
        pol = pol + inv;
      }
      cd ab = mk(0.0, 0.0);
      for (int j = 0; j < n; ++j) {
        if (j == tid) continue;
        ab = ab + rcp(z - mk(sz[j].x, sz[j].y));
      }
      if (s.x == 0.0 && s.y == 0.0) {
        done = true;
      } else {
        c = rcp((spp / s) + pol - ab);
        z = z - c;
        // Backward-error stop: sigma(z_old) at the noise floor of its own evaluation in two consecutive sweeps.
        if (bwlim > 0.0 && fabs(s.x) + fabs(s.y) <= bwlim * sab) ++bwcnt; else bwcnt = 0;
        if (!(nrm2(c) > g.tol * g.tol * nrm2(z)) || bwcnt >= 2) done = isfinite(z.x) && isfinite(z.y);
      }
    }
    used = g.zin ? 0 : sweep;
    __syncthreads();                // everyone has read the old z
    if (act) sz[tid] = make_double2(z.x, z.y);
    __syncthreads();
    if (__syncthreads_and(done)) break;
    if (sweep == g.kick_sweep && !done) {   // break conjugate/real symmetry on stalled roots only
      z = z * mk(1.0 + g.kick_eps * kc, g.kick_eps * ks);
      sz[tid] = make_double2(z.x, z.y);
    }
    __syncthreads();
  }

  // ---- validity: converged and finite ----
  bool ok = done && isfinite(z.x) && isfinite(z.y);
  if (act && !ok) atomicOr(&s_fail, 1);
  __syncthreads();

  // ---- conjugate symmetrisation (only for converged, conjugate-closed input) ----
  if (sym && s_fail == 0) {
    double best = INFINITY;
    int bj = -1;
    if (act) {
      const cd zi = z;
      for (int j = 0; j < n; ++j) {
        if (j == tid) continue;
        const double dx = sz[j].x - zi.x, dy = sz[j].y + zi.y;  // z_j - conj(z_i)
        const double d2 = dx * dx + dy * dy;
        if (d2 < best) { best = d2; bj = j; }
      }
      const double self = 4.0 * z.y * z.y;       // |z_i - conj(z_i)|^2
      spart[tid] = (bj >= 0 && best < self) ? bj : -1;
    }
    __syncthreads();
    if (act && spart[tid] >= 0 && spart[spart[tid]] != tid) atomicOr(&s_fail, 1);
    __syncthreads();
    if (s_fail == 0) {
      cd x = z;
      if (act) {
        const int j = spart[tid];
        if (j < 0) {
          x = mk(z.x, 0.0);                                  // real zero
        } else {
          const cd zj = mk(sz[j].x, sz[j].y);
          const double a = 0.5 * (z.x + zj.x);
          const double b = 0.5 * (fabs(z.y) + fabs(zj.y));
          const bool upper = (z.y > zj.y) || (z.y == zj.y && tid < j);
          x = mk(a, upper ? b : -b);
        }
      }
      __syncthreads();
      if (act) { z = x; sz[tid] = make_double2(x.x, x.y); }
      if (tid == 0) s_symdone = 1;
      __syncthreads();
    }
  }
  const bool symdone = s_symdone != 0;

  // ---- distinctness ----
  if (act && s_fail == 0) {
    const double zz = nrm2(z);
    for (int j = 0; j < n; ++j) {
      if (j == tid) continue;
      const double dx = z.x - sz[j].x, dy = z.y - sz[j].y;
      const double d2 = dx * dx + dy * dy;
      if (g.certify ? (d2 == 0.0) : (d2 < g.distinct_tol * g.distinct_tol * zz)) { atomicOr(&s_fail, 1); break; }
    }
  }
  __syncthreads();
  int status = s_fail ? 1 : 0;
  double bnd = -1.0, berr = -1.0;
  double Ri = 0.0, rel_i = 0.0, eta_i = 0.0;
  if (status == 0 && g.certify) {
    bool bad = false;
    if (act) {
      // (1) sigma(x_i): round-to-nearest evaluation in a fixed operation order, with a running error bound.
      double sx = D, sy = 0.0, T1u = 0.0, T1d = 0.0, A1 = 0.0;
      MX num = mx_one();
      for (int k = 0; k < n; ++k) {
        const double px = sp[k].x, py = sp[k].y, rx = sr[k].x, ry = sr[k].y;
        const double dx = __dsub_rn(z.x, px), dy = __dsub_rn(z.y, py);
        const double nn = __dadd_rn(__dmul_rn(dx, dx), __dmul_rn(dy, dy));
        if (!(nn >= kNnLo && nn <= kNnHi)) { bad = true; break; }
        const double t = __drcp_rn(nn);
        const double ix = __dmul_rn(dx, t), iy = -__dmul_rn(dy, t);
        const double tx = __dsub_rn(__dmul_rn(rx, ix), __dmul_rn(ry, iy));
        const double ty = __dadd_rn(__dmul_rn(rx, iy), __dmul_rn(ry, ix));
        sx = __dadd_rn(sx, tx);
        sy = __dadd_rn(sy, ty);
        T1u = __dadd_ru(T1u, __dadd_ru(fabs(tx), fabs(ty)));
        T1d = __dadd_rd(T1d, __dadd_rd(fabs(tx), fabs(ty)));
        A1 = __dadd_ru(A1, __dadd_ru(fabs(sx), fabs(sy)));
        // upper bound of |x_i - p_k|^2 from the interval of the exact differences
        const double nnu = __dadd_ru(__dmul_ru(absdiff_hi(z.x, px), absdiff_hi(z.x, px)),
                                     __dmul_ru(absdiff_hi(z.y, py), absdiff_hi(z.y, py)));
        if (!(nnu >= kNnLo && nnu <= kNnHi)) { bad = true; break; }
        mx_mul_up(num, nnu);
      }
      // (2) lower bound of prod_{j != i} |x_i - x_j|^2
      MX den = mx_one();
      for (int j = 0; j < n && !bad; ++j) {
        if (j == tid) continue;
        const double nnl = dist2_lo(z, mk(sz[j].x, sz[j].y));
        if (!(nnl >= kNnLo && nnl <= kNnHi)) { bad = true; break; }
        mx_mul_dn(den, nnl);
      }
      if (!bad) {
        // |sigma|_up = |sigma_hat|_2 + E
        const double tiny = __longlong_as_double(1LL);  // 2^-1074
        const double slack = __dmul_ru(tiny, static_cast<double>(8 * n + 32));
        const double E = __dadd_ru(__dmul_ru(kU, __dadd_ru(__dmul_ru(10.0, T1u), A1)), slack);
        const double s2 = __dadd_ru(__dmul_ru(fabs(sx), fabs(sx)), __dmul_ru(fabs(sy), fabs(sy)));
        const double sig = __dadd_ru(__dsqrt_ru(s2), E);
        // R = n sig / |D| * sqrt(num / den)
        double Q = __ddiv_ru(num.m, den.m);
        int e = num.e - den.e;
        if (e & 1) { Q *= 2.0; e -= 1; }
        const double sq = __dsqrt_ru(Q);
        const double A = __ddiv_ru(__dmul_ru(static_cast<double>(n), sig), fabs(D));
        double Rm = __dmul_ru(A, sq);
        if (!isfinite(Rm)) {
          bad = true;
        } else {
          Rm = fmax(Rm, 1.0e-270);  // clamp upward (a larger radius is always safe)
          int ex2;
          double f2;
          split_pos(Rm, ex2, f2);
          const int t = ex2 + e / 2;
          if (t > 1000) bad = true;
          else Ri = (t < -1000) ? ldexp(1.0, -1000) : ldexp(f2, t);
        }
        // relative radius and structured backward error
        const double xl = __dsqrt_rd(__dadd_rd(__dmul_rd(fabs(z.x), fabs(z.x)), __dmul_rd(fabs(z.y), fabs(z.y))));
        rel_i = __ddiv_ru(Ri, xl);
        // eta >= sig / sum_k |t_k|, with sum|t_k| >= T1d / sqrt(2) (1 - 1e-6)  [|t| >= (|re|+|im|)/sqrt(2)]
        const double Tlo = __dmul_rd(T1d, 0.7071067) * 0.999999;
        eta_i = (Tlo > 0.0) ? __ddiv_ru(sig, Tlo) : INFINITY;
      }
    }
    if (act) sR[tid] = bad ? INFINITY : Ri;
    if (bad) atomicOr(&s_fail, 2);
    __syncthreads();
    if (act && !bad) {
      // disjointness: dist_lo(x_i, x_j)^2 > (R_i + R_j)^2, bounds rounded the safe way
      for (int j = 0; j < n; ++j) {
        if (j == tid) continue;
        const double rs = __dadd_ru(Ri, sR[j]);
        const double rs2 = __dmul_ru(rs, rs);
        const double nnl = dist2_lo(z, mk(sz[j].x, sz[j].y));
        if (!(nnl > rs2)) { atomicOr(&s_fail, 2); break; }
      }
    }
    __syncthreads();
    status = s_fail ? (((s_fail & 1) ? 1 : 2)) : 0;
    if (status == 0) {
      __syncthreads();
      if (act) { sR[tid] = rel_i; sA[tid] = eta_i; }
      __syncthreads();
      if (tid == 0) {
        double mx = 0.0, me = 0.0;
        for (int j = 0; j < n; ++j) { mx = fmax(mx, sR[j]); me = fmax(me, sA[j]); }
        bnd = mx;
        berr = me;
      }
    }
  }
  __syncthreads();

  // ---- output slots: DGEEV order (a complex pair = two consecutive entries, positive imaginary part first) ----
  if (act) {
    int slot = tid;
    if (symdone) {
      slot = 0;
      for (int k = 0; k < tid; ++k) {
        const int pk_ = spart[k];
        slot += (pk_ < 0) ? 1 : (sz[k].y > 0.0 ? 2 : 0);
      }
      const int pt = spart[tid];
      if (pt >= 0 && !(sz[tid].y > 0.0)) {  // lower member: right after its upper partner
        int s2 = 0;
        for (int k = 0; k < pt; ++k) {
          const int q = spart[k];
          s2 += (q < 0) ? 1 : (sz[k].y > 0.0 ? 2 : 0);
        }
        slot = s2 + 1;
      }
    }
    sslot[tid] = slot;
    const double xr = ldexp(z.x, sex), xi = ldexp(z.y, sex);  // scale back (exact)
    const std::ptrdiff_t o = mm * n + slot;
    if (g.z) g.z[o] = make_double2(xr, xi);
    if (g.wr) g.wr[mm * g.wstride + slot] = xr;
    if (g.wi) g.wi[mm * g.wstride + slot] = xi;
    if (g.radius) g.radius[o] = (status == 0) ? (g.certify ? __dmul_ru(Ri, smax) : 0.0) : -1.0;
  }
  if (tid == 0) {
    g.status[mm] = status;
    if (g.sweeps) g.sweeps[mm] = used;
    if (g.bound) g.bound[mm] = status == 0 ? (g.certify ? bnd : 0.0) : -1.0;
    if (g.berr) g.berr[mm] = status == 0 ? (g.certify ? berr : 0.0) : -1.0;
  }
}

}  // namespace

static cudaError_t launch(int batch, int n, const double2* p, const double2* r, const double* D, const double2* zin,
                          const Outputs& out, const Options& opt) {
  if (batch <= 0 || n <= 0 || opt.threads < n || opt.threads % 32 != 0 || opt.threads > 1024 || !p || !r || !D ||
      !out.status || opt.max_sweeps < 1)
    return cudaErrorInvalidValue;
  Args g{n, opt.max_sweeps, opt.kick_sweep, opt.kick_eps, opt.real_offset, opt.tol, opt.bw_factor, opt.distinct_tol,
         p, r, D, zin, out.z, out.wr, out.wi, out.wstride > 0 ? out.wstride : static_cast<std::ptrdiff_t>(n), out.status, out.sweeps, out.bound, out.radius, out.berr,
         opt.certify ? 1 : 0, opt.symmetrize ? 1 : 0};
  const size_t smem = 3u * static_cast<size_t>(n) * sizeof(double2) + 2u * static_cast<size_t>(n) * sizeof(double) +
                      2u * static_cast<size_t>(n) * sizeof(int);
  k_secular_ea<<<batch, opt.threads, smem, opt.stream>>>(g);
  return cudaGetLastError();
}

cudaError_t secular_zeros_batched(int batch, int n, const double2* p, const double2* r, const double* D,
                                  const Outputs& out, const Options& opt) {
  return launch(batch, n, p, r, D, nullptr, out, opt);
}

cudaError_t secular_certify_batched(int batch, int n, const double2* p, const double2* r, const double* D,
                                    const double2* z_in, const Outputs& out, const Options& opt) {
  if (!z_in) return cudaErrorInvalidValue;
  return launch(batch, n, p, r, D, z_in, out, opt);
}

cudaError_t secular_roots_batched(int batch, int n, const double2* p, const double2* r, const double* D,
                                  double2* z, int* status, int* sweeps, const Options& opt, double* bound) {
  Outputs o;
  o.z = z;
  o.status = status;
  o.sweeps = sweeps;
  o.bound = bound;
  return secular_zeros_batched(batch, n, p, r, D, o, opt);
}

namespace {

// The build-flag probe (see build_flags in the header). Operands come from memory so nothing is folded.
//   fmad    x0 * x1 + x2 with x = (1 + 2^-30, 1 - 2^-30, -1): 0 unfused, -2^-60 as an FMA.
//   ftz     the FP32 subnormal 2^-140 times 2: 2^-139 with subnormals, 0 when flushed.
//   approx  128 quotients a/b and square roots sqrt(a) in FP32 against the correctly rounded values, from
//           the FP64 intrinsics (53 >= 2 * 24 + 2 bits, so rounding the FP64 result to FP32 is correctly
//           rounded). The approximate division (2 ulp) and square root miss some of them.
__global__ void k_build_probe(const double* x, const float* f, int* out) {
  __shared__ int miss;
  const int t = threadIdx.x;
  if (t == 0) {
    miss = 0;
    out[0] = x[0] * x[1] + x[2] != 0.0;
    out[1] = f[0] * 2.0f == 0.0f;
  }
  __syncthreads();
  const float a = f[1] + f[2] * static_cast<float>(t), b = f[3] + f[4] * static_cast<float>(t);
  const float q = a / b, r = sqrtf(a);
  const float q_ok = static_cast<float>(__ddiv_rn(static_cast<double>(a), static_cast<double>(b)));
  const float r_ok = static_cast<float>(__dsqrt_rn(static_cast<double>(a)));
  if (q != q_ok || r != r_ok) atomicAdd(&miss, 1);
  __syncthreads();
  if (t == 0) out[2] = miss;
}

}  // namespace

int build_flags() {
  const double hx[3] = {1.0 + 0x1p-30, 1.0 - 0x1p-30, -1.0};
  const float hf[5] = {0x1p-140f, 1.0f, 0.0371f, 3.0f, 0.1131f};
  int hout[3] = {0, 0, 0};
  void* d = nullptr;
  cudaError_t e = cudaMalloc(&d, 64);
  double* dx = static_cast<double*>(d);
  float* df = reinterpret_cast<float*>(dx + 3);
  int* dout = reinterpret_cast<int*>(df + 6);
  if (e == cudaSuccess) e = cudaMemcpy(dx, hx, sizeof hx, cudaMemcpyHostToDevice);
  if (e == cudaSuccess) e = cudaMemcpy(df, hf, sizeof hf, cudaMemcpyHostToDevice);
  if (e == cudaSuccess) {
    k_build_probe<<<1, 128>>>(dx, df, dout);
    e = cudaGetLastError();
  }
  if (e == cudaSuccess) e = cudaMemcpy(hout, dout, sizeof hout, cudaMemcpyDeviceToHost);
  cudaFree(d);
  if (e != cudaSuccess) return -1;
  return (hout[0] ? kFlagFmad : 0) | (hout[1] ? kFlagFtz32 : 0) | (hout[2] ? kFlagApprox32 : 0);
}

// ---------------------------------------------------------------------------------------------
// Self-test of the FP64 rounding intrinsics the certificate is built from (see rounding_selftest in the header).
// ---------------------------------------------------------------------------------------------
namespace {

constexpr int kRsOps = 15;
constexpr unsigned kRsAdd = 1, kRsMul = 2, kRsDiv = 4, kRsSqrt = 8, kRsPow2Mul = 16;

// out[i*15 + ...]: add rn/ru/rd, sub rn/ru/rd, mul rn/ru/rd, div rn/ru, rcp rn, sqrt rn/ru/rd of (a[i], b[i]);
// the reciprocal is of a[i] and the square roots are of |a[i]|.
__global__ void k_rounding_probe(int count, const double* a, const double* b, double* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const double x = a[i], y = b[i], ax = fabs(x);
  double* o = out + static_cast<std::ptrdiff_t>(i) * kRsOps;
  o[0] = __dadd_rn(x, y);
  o[1] = __dadd_ru(x, y);
  o[2] = __dadd_rd(x, y);
  o[3] = __dsub_rn(x, y);
  o[4] = __dsub_ru(x, y);
  o[5] = __dsub_rd(x, y);
  o[6] = __dmul_rn(x, y);
  o[7] = __dmul_ru(x, y);
  o[8] = __dmul_rd(x, y);
  o[9] = __ddiv_rn(x, y);
  o[10] = __ddiv_ru(x, y);
  o[11] = __drcp_rn(x);
  o[12] = __dsqrt_rn(ax);
  o[13] = __dsqrt_ru(ax);
  o[14] = __dsqrt_rd(ax);
#ifdef LAPACK_CPP_TEST_BREAK_ROUNDING
  // Negative control of the self-test (tests/gpu/test_rounding_selftest.cu): corrupts the probe's results the way a
  // device with wrong rounding would. It changes only this probe, never the certificate; do not define it elsewhere.
#if LAPACK_CPP_TEST_BREAK_ROUNDING == 1  // "round up" that rounds to nearest
  o[1] = o[0];
  o[7] = o[6];
#elif LAPACK_CPP_TEST_BREAK_ROUNDING == 2  // subnormal results flushed to zero
  for (int k = 0; k < kRsOps; ++k)
    if (fabs(o[k]) < 2.2250738585072014e-308) o[k] = 0.0;
#elif LAPACK_CPP_TEST_BREAK_ROUNDING == 3  // division and square root rounded to nearest in every mode
  o[10] = o[9];
  o[13] = o[12];
  o[14] = o[12];
#elif LAPACK_CPP_TEST_BREAK_ROUNDING == 4  // one result in 1804 off by one unit in the last place
  if (i == 777) o[8] = __longlong_as_double(__double_as_longlong(o[8]) + 1);
#endif
#endif
}

struct RsCase {
  double a, b;
  unsigned mask;
};

// The two directed results from the round-to-nearest result rn and the sign of (exact - rn).
inline void rs_directed(double rn, double err, double& ru, double& rd) {
  ru = err > 0.0 ? std::nextafter(rn, INFINITY) : rn;
  rd = err < 0.0 ? std::nextafter(rn, -INFINITY) : rn;
}

// Expected results of one case, computed on the host in round-to-nearest with error-free transformations
// (Knuth's TwoSum; std::fma for the residuals of the product, the quotient and the square root), so the host
// rounding mode is never changed. Entries the mask excludes are left as NaN and not compared.
void rs_expected(const RsCase& c, double* e) {
  for (int k = 0; k < kRsOps; ++k) e[k] = NAN;
  volatile double a = c.a, b = c.b;
  if (c.mask & kRsAdd) {
    for (int sub = 0; sub < 2; ++sub) {
      volatile double y = sub ? -b : b;
      volatile double s = a + y;
      volatile double av = s - y, yv = s - av;
      volatile double da = a - av, dy = y - yv;
      volatile double err = da + dy;  // exact: a + y = s + err
      e[3 * sub] = s;
      rs_directed(s, err, e[3 * sub + 1], e[3 * sub + 2]);
    }
  }
  if (c.mask & kRsMul) {
    volatile double p = a * b;
    rs_directed(p, std::fma(a, b, -p), e[7], e[8]);
    e[6] = p;
  }
  if (c.mask & kRsPow2Mul) {  // a, b = +-2^i, +-2^j with a product below the normal range: by hand
    int ia, ib;
    std::frexp(a, &ia);
    std::frexp(b, &ib);
    const int ex = ia + ib - 2;  // |a b| = 2^ex
    const double sg = (a < 0.0) != (b < 0.0) ? -1.0 : 1.0, dmin = 4.9406564584124654e-324;
    if (ex >= -1074) {
      e[6] = e[7] = e[8] = sg * std::ldexp(1.0, ex);
    } else {  // below half of the smallest subnormal, or exactly half (ties to even): rn = 0
      e[6] = sg * 0.0;
      e[7] = sg > 0.0 ? dmin : -0.0;
      e[8] = sg > 0.0 ? 0.0 : -dmin;
    }
  }
  if (c.mask & kRsDiv) {
    volatile double q = a / b;
    const double r = std::fma(-q, b, a);  // exact: a - q b
    double ru, rd;
    rs_directed(q, b > 0.0 ? r : -r, ru, rd);
    e[9] = q;
    e[10] = ru;
    volatile double one = 1.0;
    e[11] = one / a;
  }
  if (c.mask & kRsSqrt) {
    volatile double ax = std::fabs(a);
    volatile double s = std::sqrt(ax);
    e[12] = s;
    rs_directed(s, std::fma(-s, s, ax), e[13], e[14]);
  }
}

std::vector<RsCase> rs_cases() {
  std::vector<RsCase> v;
  unsigned long long st = 0x9E3779B97F4A7C15ull;
  auto next = [&]() {
    st ^= st >> 12;
    st ^= st << 25;
    st ^= st >> 27;
    return st * 0x2545F4914F6CDD1Dull;
  };
  auto mk = [&](int ex) {
    const unsigned long long u = next();
    const double m = 1.0 + static_cast<double>(u >> 12) * 0x1p-52;
    return std::ldexp((u & 1) ? -m : m, ex);
  };
  // 1536 general pairs: exponents within 60 of each other (rounding in the sum) or independent
  for (int i = 0; i < 1536; ++i) {
    const int ea_ = static_cast<int>(next() % 601) - 300;
    const int eb_ = i % 2 ? static_cast<int>(next() % 601) - 300 : ea_ + static_cast<int>(next() % 121) - 60;
    v.push_back({mk(ea_), mk(eb_), kRsAdd | kRsMul | kRsDiv | kRsSqrt});
  }
  // 128 pairs of subnormals, and 128 pairs of small normals whose difference is subnormal: these sums are exact,
  // and a device that flushes subnormal results to zero returns 0 instead
  for (int i = 0; i < 128; ++i) {
    const double x = static_cast<double>(next() >> 20) * 0x1p-1074, y = static_cast<double>(next() >> 20) * 0x1p-1074;
    v.push_back({(next() & 1) ? -x : x, (next() & 1) ? -y : y, kRsAdd});
  }
  for (int i = 0; i < 128; ++i) {
    const double x = mk(-1022 + static_cast<int>(next() % 3));
    const double y = x * (1.0 + static_cast<double>(1 + next() % 1000) * 0x1p-52);
    v.push_back({x, y, kRsAdd});
  }
  // products of powers of two at and below the subnormal range
  const int pw[][2] = {{-600, -460}, {-600, -474}, {-600, -600}, {-537, -538}, {-500, -550}, {-1000, -60}};
  for (const auto& q : pw) {
    v.push_back({std::ldexp(1.0, q[0]), std::ldexp(1.0, q[1]), kRsPow2Mul});
    v.push_back({-std::ldexp(1.0, q[0]), std::ldexp(1.0, q[1]), kRsPow2Mul});
  }
  return v;
}

}  // namespace

int rounding_selftest() {
  const std::vector<RsCase> cs = rs_cases();
  const int count = static_cast<int>(cs.size());
  std::vector<double> ha(count), hb(count), hout(static_cast<std::size_t>(count) * kRsOps);
  for (int i = 0; i < count; ++i) {
    ha[i] = cs[i].a;
    hb[i] = cs[i].b;
  }
  void* d = nullptr;
  const std::size_t bytes = sizeof(double) * count * (2 + kRsOps);
  cudaError_t e = cudaMalloc(&d, bytes);
  if (e != cudaSuccess) return -1;
  double* da = static_cast<double*>(d);
  double* db = da + count;
  double* dout = db + count;
  e = cudaMemcpy(da, ha.data(), sizeof(double) * count, cudaMemcpyHostToDevice);
  if (e == cudaSuccess) e = cudaMemcpy(db, hb.data(), sizeof(double) * count, cudaMemcpyHostToDevice);
  if (e == cudaSuccess) {
    k_rounding_probe<<<(count + 127) / 128, 128>>>(count, da, db, dout);
    e = cudaGetLastError();
  }
  if (e == cudaSuccess) e = cudaMemcpy(hout.data(), dout, sizeof(double) * count * kRsOps, cudaMemcpyDeviceToHost);
  cudaFree(d);
  if (e != cudaSuccess) return -1;
  int miss = 0;
  double ex[kRsOps];
  for (int i = 0; i < count; ++i) {
    rs_expected(cs[i], ex);
    bool bad = false;
    for (int k = 0; k < kRsOps; ++k)
      if (ex[k] == ex[k] && !(hout[static_cast<std::size_t>(i) * kRsOps + k] == ex[k])) bad = true;
    miss += bad;
  }
  return miss;
}

}  // namespace ea
}  // namespace cuda
}  // namespace lapack_cpp
