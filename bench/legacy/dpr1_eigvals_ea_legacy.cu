// LEGACY copy of the original Ehrlich-Aberth kernel with the log/exp certificate, kept only so
// bench/bench_ea_rigor.cu can measure the cost of the rigorous certificate against it. Do not use.
// Ehrlich-Aberth batched root finder for DPR1 matrices: see dpr1_eigvals_ea_legacy.cuh.
#include "dpr1_eigvals_ea_legacy.cuh"

#include <cfloat>
#include <cmath>

namespace lapack_cpp {
namespace cuda {
namespace ea_legacy {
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

struct Args {
  int n, max_sweeps, kick_sweep;
  double kick_eps, real_offset, tol;
  const double2* p;
  const double2* r;
  const double* D;
  double2* z;
  int* status;
  int* sweeps;
  double* bound;
  int certify;
};

__global__ void k_secular_ea(Args g) {
  extern __shared__ double2 sm[];  // p[n], r[n], z[n], then R[n] doubles
  __shared__ int s_fail;
  const int n = g.n, tid = threadIdx.x;
  const std::ptrdiff_t mm = blockIdx.x;
  double2* sp = sm;
  double2* sr = sm + n;
  double2* sz = sm + 2 * n;
  double* sR = reinterpret_cast<double*>(sm + 3 * n);

  // Scale so max |p| = 1 (EA is invariant under z,p,r -> z/S,p/S,r/S).
  double smax = 0.0;
  for (int k = 0; k < n; ++k) {
    const double2 q = g.p[mm * n + k];
    smax = fmax(smax, fmax(fabs(q.x), fabs(q.y)));
  }
  if (!(smax > 0.0) || !isfinite(smax)) smax = 1.0;
  {  // round the scale up to a power of two: scaling is then exact (the certificate needs exact inputs)
    int ex;
    frexp(smax, &ex);
    smax = ldexp(1.0, ex);
  }
  const double sinv = 1.0 / smax;
  for (int k = tid; k < n; k += blockDim.x) {
    const double2 q = g.p[mm * n + k], c = g.r[mm * n + k];
    sp[k] = make_double2(q.x * sinv, q.y * sinv);
    sr[k] = make_double2(c.x * sinv, c.y * sinv);
  }
  const double D = g.D[mm];
  if (tid == 0) s_fail = 0;
  __syncthreads();

  const bool act = tid < n;
  cd z = mk(0.0, 0.0);
  bool done = !act;
  if (act) {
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

  int used = 0;
  for (int sweep = 1; sweep <= g.max_sweeps; ++sweep) {
    cd c = mk(0.0, 0.0);
    if (!done) {
      cd s = mk(D, 0.0), spp = mk(0.0, 0.0), pol = mk(0.0, 0.0);
      for (int k = 0; k < n; ++k) {
        const cd inv = rcp(z - mk(sp[k].x, sp[k].y));
        const cd rk = mk(sr[k].x, sr[k].y);
        const cd t = rk * inv;
        s = s + t;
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
        if (!(nrm2(c) > g.tol * g.tol * nrm2(z))) done = isfinite(z.x) && isfinite(z.y);
      }
    }
    used = sweep;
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

  // Validity: converged, finite, pairwise distinct.
  bool ok = done && isfinite(z.x) && isfinite(z.y);
  if (act && ok) {
    const double zz = nrm2(z);
    for (int j = 0; j < n; ++j) {
      if (j == tid) continue;
      const double dx = z.x - sz[j].x, dy = z.y - sz[j].y;
      if (dx * dx + dy * dy < 1e-18 * zz) { ok = false; break; }
    }
  }
  if (act && !ok) atomicOr(&s_fail, 1);
  __syncthreads();
  int status = s_fail;                       // 0 or 1 (uniform)
  double bnd = -1.0;
  if (status == 0 && g.certify) {
    // Inclusion discs B(x_i, n |w_i|), |w_i| = (|sigma(x_i)| + err_i) exp(sum_k log|x_i-p_k| - sum_{j!=i} log|x_i-x_j|) / |D|
    double Ri = 0.0;
    bool bad = (D == 0.0) || !isfinite(D);
    if (act && !bad) {
      cd s = mk(D, 0.0);
      double sabs = fabs(D), lg = 0.0, prod = 1.0;
      int cnt = 0;
      // log of the product ratio, one log per 8 factors; a product that under/overflows is not trusted (bad)
      auto flush = [&]() {
        if (!(prod > 0.0) || !isfinite(prod)) bad = true;
        else lg += 0.5 * log(prod);
        prod = 1.0; cnt = 0;
      };
      for (int k = 0; k < n; ++k) {
        const cd d = z - mk(sp[k].x, sp[k].y);
        const double dd = nrm2(d);
        if (!(dd > 0.0)) { bad = true; break; }
        const cd inv = rcp(d);
        const cd rk = mk(sr[k].x, sr[k].y);
        s = s + rk * inv;
        sabs += sqrt(nrm2(rk) * nrm2(inv));
        prod *= dd;
        if (++cnt == 8) flush();
      }
      if (cnt) flush();
      // denominator factors: divide by 8 at a time as well
      prod = 1.0; cnt = 0;
      double lgd = 0.0;
      for (int j = 0; j < n && !bad; ++j) {
        if (j == tid) continue;
        prod *= nrm2(z - mk(sz[j].x, sz[j].y));
        if (++cnt == 8) {
          if (!(prod > 0.0) || !isfinite(prod)) bad = true; else lgd += 0.5 * log(prod);
          prod = 1.0; cnt = 0;
        }
      }
      if (cnt && !bad) {
        if (!(prod > 0.0) || !isfinite(prod)) bad = true; else lgd += 0.5 * log(prod);
      }
      lg -= lgd;
      if (!isfinite(lg)) bad = true;
      const double err = (n + 10) * DBL_EPSILON * sabs;
      Ri = (n * 1.000001) * (sqrt(nrm2(s)) + err) * exp(lg) / fabs(D);
      if (!isfinite(Ri)) bad = true;
    }
    if (act) sR[tid] = Ri;
    if (bad) atomicOr(&s_fail, 2);
    __syncthreads();
    if (act && !bad) {
      for (int j = 0; j < n; ++j) {
        if (j == tid) continue;
        const double dx = z.x - sz[j].x, dy = z.y - sz[j].y;
        if (!(sqrt(dx * dx + dy * dy) > Ri + sR[j])) { atomicOr(&s_fail, 2); break; }
      }
    }
    __syncthreads();
    status = s_fail ? 2 : 0;
    if (status == 0) {
      // bound = max_i R_i / |x_i|: block max through shared (sR reused, all reads done above)
      __syncthreads();
      if (act) sR[tid] = Ri / sqrt(nrm2(z));
      __syncthreads();
      if (tid == 0) {
        double mx = 0.0;
        for (int j = 0; j < n; ++j) mx = fmax(mx, sR[j]);
        bnd = mx;
      }
    }
  }
  if (act) g.z[mm * n + tid] = make_double2(z.x * smax, z.y * smax);
  if (tid == 0) {
    g.status[mm] = status;
    if (g.sweeps) g.sweeps[mm] = used;
    if (g.bound) g.bound[mm] = status == 0 ? (g.certify ? bnd : 0.0) : -1.0;
  }
}

}  // namespace

cudaError_t secular_roots_batched(int batch, int n, const double2* p, const double2* r, const double* D,
                                  double2* z, int* status, int* sweeps, const Options& opt, double* bound) {
  if (batch <= 0 || n <= 0 || opt.threads < n || opt.threads % 32 != 0) return cudaErrorInvalidValue;
  Args g{n, opt.max_sweeps, opt.kick_sweep, opt.kick_eps, opt.real_offset, opt.tol, p, r, D, z, status, sweeps, bound, opt.certify ? 1 : 0};
  const size_t smem = 3u * static_cast<size_t>(n) * sizeof(double2) + static_cast<size_t>(n) * sizeof(double);
  k_secular_ea<<<batch, opt.threads, smem, opt.stream>>>(g);
  return cudaGetLastError();
}

}  // namespace ea_legacy
}  // namespace cuda
}  // namespace lapack_cpp
