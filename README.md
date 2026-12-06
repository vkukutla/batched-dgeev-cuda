<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
    <img src="docs/assets/banner-light.svg" width="100%" alt="batched-dgeev-cuda: eigenvalues of thousands of small, dense, nonsymmetric matrices at once, with LAPACK numerics. The eigenvalues of a random 80 by 80 matrix, computed by this library, fill the unit disk of the complex plane in conjugate pairs.">
  </picture>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: BSD-3-Clause" src="https://img.shields.io/badge/license-BSD--3--Clause-6250d6?style=flat-square&labelColor=2b3137"></a>
  <img alt="CUDA 12.9 or later" src="https://img.shields.io/badge/CUDA-12.9%2B-6250d6?style=flat-square&labelColor=2b3137">
  <img alt="C++17, header-only core" src="https://img.shields.io/badge/C%2B%2B-17%20header--only-6250d6?style=flat-square&labelColor=2b3137">
  <img alt="Numerics: bit-identical to LAPACK 3.12" src="https://img.shields.io/badge/numerics-bit--identical%20to%20LAPACK%203.12-6250d6?style=flat-square&labelColor=2b3137">
  <img alt="Platforms: Linux and Windows" src="https://img.shields.io/badge/platform-Linux%20%7C%20Windows-6250d6?style=flat-square&labelColor=2b3137">
  <a href="https://doi.org/10.5281/zenodo.24731234"><img alt="DOI: 10.5281/zenodo.24731234" src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24731234-6250d6?style=flat-square&labelColor=2b3137"></a>
  <img alt="Python binding via ctypes" src="https://img.shields.io/badge/python-ctypes%20binding-6250d6?style=flat-square&labelColor=2b3137">
</p>

<p align="center">
  <b>Eigenvalues of thousands of small, dense, real nonsymmetric matrices at once,<br>on CUDA GPUs and on multicore CPUs, with LAPACK's numerics.</b>
</p>

<p align="center">
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#how-it-works">How it works</a> &nbsp;·&nbsp;
  <a href="#diagonal-plus-rank-one-matrices">DPR1 solver</a> &nbsp;·&nbsp;
  <a href="#matching-dgeev-above-order-75">Multishift option</a> &nbsp;·&nbsp;
  <a href="#vector-fitting-explorer">VF explorer</a> &nbsp;·&nbsp;
  <a href="#correctness">Correctness</a> &nbsp;·&nbsp;
  <a href="#reproducing-the-results">Reproduce</a> &nbsp;·&nbsp;
  <a href="#limitations">Limitations</a> &nbsp;·&nbsp;
  <a href="docs/README.md">Docs</a>
</p>

<br>

<table align="center">
  <tr>
    <td align="center" valign="top" width="50%"><h2 align="center">25.4&nbsp;µs</h2><sub>per order-80 matrix on an A100 (kernel only, 14,400 matrices)</sub></td>
    <td align="center" valign="top" width="50%"><h2 align="center">6.6×</h2><sub>faster than Intel MKL on the 12 vCPUs of its host (n = 80)</sub></td>
  </tr>
  <tr>
    <td align="center" valign="top" width="50%"><h2 align="center">6,950</h2><sub>matrices tested, all bit-identical to the Fortran pipeline (orders 2 to 400)</sub></td>
    <td align="center" valign="top" width="50%"><h2 align="center">8.7–49×</h2><sub>faster on diagonal-plus-rank-one matrices, with certified error radii</sub></td>
  </tr>
</table>

<br>

## Overview

`batched-dgeev-cuda` computes the eigenvalues of **a whole batch of small, independent, real nonsymmetric matrices in one call**. The dense path is a line-by-line port of the eigenvalue path of LAPACK 3.12's `DGEEV` (`JOBVL = JOBVR = 'N'`): scaling, balancing, Householder reduction to Hessenberg form and Francis double-shift QR. The same bits come out on every tested CPU compiler and on the GPU, so a batch can be split across devices without the answer depending on which device solved a matrix. They are `DGEEV`'s own bits up to order 75; above that `DGEEV` changes algorithm, and a [CPU option](#matching-dgeev-above-order-75) follows it.

The need comes from workloads that solve one small eigenproblem per item: pole relocation in vector fitting, Monte Carlo small-signal studies of power systems, chemical explosive-mode analysis.

| | Dense kernel | Diagonal-plus-rank-one solver | Portable core |
|---|---|---|---|
| **What** | One CUDA thread block per matrix, running the same code as the CPU port | Ehrlich–Aberth iteration, one thread per eigenvalue, with a per-matrix inclusion certificate; falls back to the dense kernel when it cannot certify | Header-only C++17 that compiles unchanged for host and device |
| **Where** | [`cuda/dgeev_eigvals_batched.cu`](cuda/dgeev_eigvals_batched.cu) | [`cuda/dpr1_eigvals_ea.cu`](cuda/dpr1_eigvals_ea.cu), [`cuda/dpr1_eigvals_driver.cu`](cuda/dpr1_eigvals_driver.cu) | [`include/lapack_cpp/`](include/lapack_cpp/) |
| **Speed** | 25.4 µs per matrix at n = 80 on an A100 | 8.7 to 49 times faster than the dense kernel (A100, n = 80) | 1,988 µs per matrix at n = 80 on one Xeon thread |
| **Guarantee** | Bit-identical to the CPU and to the Fortran pipeline | Error radii evaluated in directed rounding; certificate rigorous under stated hypotheses | Same eigenvalues as the Fortran |

Around them: a multi-GPU and hybrid CPU+GPU scheduler whose results do not depend on how the work was split ([`cuda/dgeev_eigvals_multigpu.cu`](cuda/dgeev_eigvals_multigpu.cu)), a C interface and a Python (`ctypes`) binding, tests against reference LAPACK, benchmark drivers (ours, reference LAPACK, OpenBLAS, Eigen, MKL, cuSOLVER), and the raw logs behind every number on this page.

> [!NOTE]
> **It pays off in large batches**: the desktop GPU reaches full speed at about a thousand matrices, the A100 is still 24% slower per matrix at 1,000 than at 14,400. A single order-80 matrix takes 7.7 ms on the A100 and 2.0 ms on one Xeon core. It computes **eigenvalues only** (no eigenvectors or Schur vectors) of **real FP64 standard** eigenproblems, and it is **CUDA only**. See [Limitations](#limitations).

## Why this exists

GPU libraries ship batched solvers for LU, QR, Cholesky, symmetric eigenproblems and the SVD. For the nonsymmetric eigenvalue problem the picture is thinner (state of October 2026):

| Library | Nonsymmetric eigenvalues |
|---|---|
| cuSOLVER `Xgeev` (CUDA 13.4 and 13.5) | one matrix per call, with host and device workspace; the only batched eigensolver there is symmetric (`XsyevBatched`) |
| MAGMA `dgeev` 2.10.0 | one matrix per call; the QR iteration runs on the CPU; no batched version |
| rocSOLVER 3.38.0 | no nonsymmetric eigensolver |
| Kokkos Kernels 5.2.2 | a batched interface exists; on the host it calls LAPACKE `dgeev`, and the serial and team-level device versions stop at a compile-time "not implemented" assertion |
| Sandia Tines (Kokkos) | batched Francis double-shift QR built for chemistry Jacobians; computes a Schur form with accumulated transformations and does not balance. On the same CPU and threads this port is 1.5 to 2.9 times faster than Tines' CPU path (cloud Xeon, 12 threads). On the A100 the kernel is 1.3 to 3.4 times faster than Tines' GPU path on four application families ([details](docs/results.md#gpu-baselines-from-other-libraries)) |
| Tokura et al. (2017) | batched, real matrices of order up to 30; a public repository of the first author describes CUDA code for complex matrices of order up to 64; its sources are incomplete (three called functions are defined nowhere) and it ships only a prebuilt library for compute capability 3.0, so we could not compare against it |

What this repository adds is **bit identity with LAPACK across CPU compilers and the GPU**, an exact parallelization of `DGEBAL`'s serial balancing, and a certified structured solver for the vector-fitting case. For 10,000 matrices of order 80 the options have been a CPU thread pool or a loop over single-matrix GPU calls. (We timed such a loop over cuSOLVER `Xgeev` for completeness: 13,030 µs per matrix on the A100, 513 times slower than this kernel; issued from eight host threads on eight streams it reaches 5,034 µs, and a loop over MAGMA `dgeev` 8,129 µs. A looped one-matrix-per-call routine is a reference point, not a competitive baseline.)

## Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench-n80-dark.svg">
    <img src="docs/assets/bench-n80-light.svg" width="100%" alt="Horizontal bar chart on a log scale of time per matrix at order 80, lower is better. One CPU thread: this work 1,988 microseconds against 2,566 to 4,113 for Eigen, reference LAPACK and OpenBLAS. Twelve CPU threads: this work 276 and Intel MKL 168. One A100: this work 25.4 microseconds for the kernel and 30.2 end to end; cuSOLVER Xgeev in a loop 13,030.">
  </picture>
</p>

A batch of 14,400 diagonal-plus-rank-one (DPR1) matrices of order 80, median of 5 runs. Random N(0,1) matrices behave alike (A100 kernel 26.8 µs, one-thread port 2,137 µs; full table in [docs/results.md](docs/results.md)).

- **A100 kernel: 25.4 µs per order-80 matrix**, 30.2 µs end to end with pinned host memory. That is **78 times** the same code on one Xeon thread and **10.9 times** on all 12.
- **Against Intel MKL's `dgeev`, the strongest CPU solver measured** (sequential MKL, one matrix per thread, 12 vCPUs): **6.6 times faster at n = 80, and 2.0 to 15.8 times over orders 16 to 400** (2.0 at n = 400). Against the best of the port, reference LAPACK, OpenBLAS and Eigen on 12 threads: 2.8 to 19.9 times.
- **The kernel is latency-bound**: 1.0 to 3.2% of the A100's FP64 peak (193 GFLOP/s at n = 80, counted exactly). Each matrix is a chain of dependent operations, so an A100 is only 2.9 times faster than an RTX 4070 SUPER despite an 18-fold ratio of FP64 peaks.
- **On a desktop** (i7-12700, RTX 4070 SUPER) the GPU kernel takes 73.0 µs per matrix, about as fast as all 20 CPU threads.

> [!IMPORTANT]
> **What these numbers do not say.**
> - **The CPU port is not a CPU-speed contribution.** MKL's `dgeev` is faster than the port at most orders (1.1 to 1.6 times for 16 ≤ n ≤ 80, 2.4 times at n = 400). The claims are bit identity and portability to the GPU.
> - **GPU-over-CPU ratios are against 12 virtual CPUs.** Against a 128-thread (64-core) Intel server, MKL needs 13.8 µs per matrix at n = 80, 1.8 times less than the A100's 25.4 µs, and is 2.8 and 5.5 times faster than the A100 at n = 200 and 400 (`results/cpu_n2_128/`, measured with `kernel.numa_balancing=0`; with the kernel's automatic NUMA balancing on, the unpinned threads stay on one socket and MKL needs 24.9 µs). An H100 was not measured.
> - **Two platforms, and several comparisons change with the platform** (the Fortran pipeline against the port, the storage policy, the hybrid scheduler, the FMA gain). Headline timings are from a Google Cloud `a2-highgpu-1g` Spot VM (A100-SXM4-40GB, 12 vCPUs of a Xeon at 2.2 GHz, CUDA 12.9.1, GCC 13.3). The desktop numbers are a labelled second platform. [docs/results.md](docs/results.md) gives both.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/sweep-dark.svg">
    <img src="docs/assets/sweep-light.svg" width="100%" alt="Time per matrix divided by n cubed for orders 16 to 400. Left: one CPU thread, comparing reference LAPACK, OpenBLAS, Eigen and this work. Right: 12 CPU threads, with the GPU kernel on the A100 and on the RTX 4070 SUPER far below the CPU curves.">
  </picture>
  <br>
  <sub>The same measurements across orders 16 to 400. More in the <a href="docs/gallery.md">figure gallery</a>.</sub>
</p>

<details>
<summary><b>More measurements</b></summary>
<br>

- **Batch size.** The 4070 S reaches full speed with about a thousand matrices in flight; the A100 is still 24% slower per matrix at 1,000 than at 14,400.
- **Launch waves.** The library cuts a batch into launches of whole resident waves. On the A100 this gains 8 to 28% at the global-memory orders, with bit-identical results, and removed an anomaly at n = 128.
- **Storage policy differs between GPUs.** At n = 80 the shared-memory path is 1.3 to 2.3 times faster than global memory on the A100, depending on the thread count of the global path (1.7 against its default of 32 threads), and 2.5 times slower on the 4070 S; the default policy reads the device's FP64 rate.
- **FMA.** The default (bit-identical) build takes 4 to 5% longer than the FMA build on the A100 at orders 48 to 100 and 11 to 18% longer from order 111 up, and below order 48 the cost is not established there (the order sweep gives 1.3 against 1.5 µs at order 32, the default build being the faster, while the dense baseline of the structured-path benchmark in the same session gives 1.56 against 1.22 µs; reason not investigated); on the 4070 S it takes 9 to 25% longer at every order (22% at order 80: 72.7 against 59.6 µs). The FMA build is not bit-identical to the CPU or the reference; its accuracy is not worse. That is the trade-off the `LAPACK_CPP_BIT_IDENTICAL` option makes (default `ON`). Data: `results/a100_fma_cost/`, `results/fma_cost_desktop/`.
- **Hybrid CPU+GPU.** Splitting the batch helps on the desktop (60.5 µs, 1.32 times faster than the GPU alone) and does not on the cloud platform, where the Xeon is about nine times slower than the A100.
- **Energy.** 3.4 mJ per order-80 matrix on the A100 (NVML, measured). CPU energy was *not* measured (no RAPL on the VM).

Everything, with sources: [docs/results.md](docs/results.md).

</details>

## Quick start

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build -j
ctest --test-dir build --output-on-failure
```

The CPU library is header-only. Without a build system:

```sh
g++ -std=c++17 -O2 -ffp-contract=off -pthread -Iinclude examples/example_cpu.cpp -o example_cpu
nvcc -std=c++17 -O2 -arch=sm_80 --fmad=false -Iinclude -Icuda \
     examples/example_gpu.cu cuda/dgeev_eigvals_batched.cu -o example_gpu
```

> [!WARNING]
> **Bit identity depends on the compiler flags.** Results equal LAPACK's only when every `a·b + c` is rounded twice, as in the Fortran. The CMake option `LAPACK_CPP_BIT_IDENTICAL` (default `ON`) sets the flags below; set them yourself if you build otherwise.
>
> | Compiler | Required | Never |
> |---|---|---|
> | GCC (host) | `-ffp-contract=off` | `-ffast-math`, `-Ofast`, `-ffp-contract=fast` |
> | MSVC | `/fp:strict` | `/fp:fast`, `/fp:contract` |
> | nvcc (device) | `--fmad=false` (and the defaults `-prec-div=true -prec-sqrt=true`) | `--use_fast_math`, `-ftz=true` |
>
> Tested configurations and the negative controls are in [docs/building.md](docs/building.md).

Matrices are column-major; a batch is strided; each matrix gets its own `info` with `DGEEV`'s meaning.

**CPU: one matrix or a batch**

```cpp
#include <lapack_cpp/lapack_cpp.hpp>    // dgeev_eigvals (one matrix)
#include <lapack_cpp/batched_cpu.hpp>   // dgeev_eigvals_batched (std::thread pool)

// One matrix. A is overwritten (balanced, then Hessenberg form).
std::vector<double> wr(n), wi(n), work(lapack_cpp::dgeev_eigvals_workspace(n));
int info = lapack_cpp::dgeev_eigvals(n, a.data(), n, wr.data(), wi.data(), work.data());

// A batch on all hardware threads (num_threads = 0).
int failed = lapack_cpp::dgeev_eigvals_batched(
    batch, n, A.data(), n, /*stride_a=*/n * n,
    WR.data(), WI.data(), /*stride_w=*/n, INFO.data(), /*num_threads=*/0);
```

The default uses double-shift QR at every order. To get reference `DGEEV`'s results above order 75, ask for its multishift path (CPU only):

```cpp
constexpr auto alg = lapack_cpp::HqrAlgorithm::kDlaqr0;
std::vector<double> work(lapack_cpp::dgeev_eigvals_workspace(n, alg));
int info = lapack_cpp::dgeev_eigvals(n, a.data(), n, wr.data(), wi.data(), work.data(), alg);

int failed = lapack_cpp::dgeev_eigvals_batched(batch, n, A.data(), n, n * n, WR.data(), WI.data(), n,
                                               INFO.data(), /*num_threads=*/0, /*check_fp_env=*/true, alg);
```

**GPU: host pointers or device pointers**

```cpp
#include "dgeev_eigvals_batched.cuh"
namespace lcu = lapack_cpp::cuda;

// Host pointers: the call stages chunks through the GPU. Same signature as the CPU call.
int failed = lcu::dgeev_eigvals_batched(batch, n, a.data(), n, n * n,
                                        wr.data(), wi.data(), n, info.data());

// Device pointers: data already on the GPU, no copies inside the call.
lcu::Options opt;   // storage policy "auto", threads per block chosen automatically
failed = lcu::dgeev_eigvals_batched_device(batch, n, d_a, n, n * n,
                                           d_wr, d_wi, n, d_info, opt);
```

**Diagonal-plus-rank-one matrices: one call**

```cpp
#include "dpr1_eigvals_driver.cuh"
namespace dpr1 = lapack_cpp::cuda::dpr1;

// Per matrix: n complex poles p and residues r ((re, im) interleaved) and a real d.
int failed = dpr1::dpr1_eigvals_batched(
    batch, n, p.data(), r.data(), D.data(), /*h=*/nullptr, n, 0,
    wr.data(), wi.data(), /*stride_w=*/n, info.data(),
    route.data(), bound.data(), radius.data());

// route[m] == 0: certified by Ehrlich–Aberth; radius[m*n + i] bounds |wr + i*wi - zero|.
// route[m] in 1..5: solved by the dense kernel (EA did not converge, the certificate
// failed, |d| < 1e-8, non-finite data, or the device failed the rounding self-test).
```

**Python**

```python
# cmake -DBUILD_PYTHON_BINDING=ON, with python/ on sys.path
import numpy as np, batched_dgeev as bd

w, info = bd.dgeev_eigvals(A)                     # A: (batch, n, n); w: complex (batch, n)
w, info, route, bound = bd.dpr1_eigvals(p, r, D)  # p, r: complex (batch, n); D: (batch,)
```

Status codes, multi-GPU and hybrid scheduling, overlapped transfers, the C interface and everything else: **[docs/api.md](docs/api.md)**. Runnable examples: [`examples/`](examples/).

## How it works

```mermaid
flowchart LR
    subgraph batch["batch in device memory"]
        direction LR
        A1["A₁"] ~~~ A2["A₂"] ~~~ Ad["…"] ~~~ AB["A_B"]
    end
    subgraph block["one thread block per matrix (32 to 192 threads)"]
        direction LR
        S["scale<br/>DLASCL"] --> B["balance<br/>DGEBAL"] --> Hs["Hessenberg<br/>DGEHD2"] --> Q["double-shift QR<br/>DLAHQR"] --> U["unscale<br/>wr, wi, info"]
    end
    batch --> block
    classDef mat fill:#2a78d6,stroke:#2a78d6,color:#fff
    classDef stage fill:#6250d6,stroke:#6250d6,color:#fff
    class A1,A2,Ad,AB mat
    class S,B,Hs,Q,U stage
    style batch fill:none,stroke:#8b949e,stroke-dasharray:4 4
    style block fill:none,stroke:#8b949e,stroke-dasharray:4 4
```

**One thread block per matrix.** There is little parallelism inside one small matrix: the Francis bulge chase is a chain of thousands of dependent steps. So the kernel takes its parallelism across matrices and, inside a matrix, uses the block's threads only where LAPACK's loops already have independent iterations. The host is not involved between stages.

Four ideas carry the design:

1. **The free-index rule.** A loop is split across threads only over an index whose iterations are independent, and every sum stays inside one thread in the Fortran's order. Parallelization changes *which thread* performs an operation, never its operands or their order. That is why the GPU, compiled with `--fmad=false`, returns the CPU's eigenvalues bit for bit, and why the result does not depend on the batch size, the number of threads or the device.
2. **Parallel balancing, exactly.** `DGEBAL` makes about 320 dependent norm computations per 80×80 matrix (mean 324.8 over 200 matrices, `results/balancing_rounds.txt`). But nothing changes until some index actually scales, so every index can decide speculatively from the current matrix, and the *smallest* index that decides to scale is exactly the first change the serial loop would make. The kernel applies that one scaling and lets the later indices decide again: the same sequence of scalings in about 100 parallel rounds (mean 104.2) instead of about 320 serial steps. [Proof](docs/algorithms.md#proposition-1-parallel-balancing-equals-serial-dgebal).
3. **A bit-pattern fast path in the reflector.** The order-3 Householder reflector (`DLARFG`) has overflow, underflow and rescaling branches that are almost never taken. The kernel tests on IEEE bit patterns whether an input can reach them; if not, a fast path executes exactly the Fortran's operations, otherwise the unmodified port runs. [Proof](docs/algorithms.md#proposition-2-bit-pattern-branches-of-dlarfg).
4. **Storage follows the device.** The same kernel body runs with the matrix in shared memory or in per-block global memory. At n = 80 only one shared-memory block fits on a 4070 S multiprocessor, against several global-memory blocks, so global memory is 2.5 times faster there; the A100 (32 FP64 units per multiprocessor, room for three blocks) is 1.7 times faster with shared memory up to order 100. The default policy reads the device's FP64 rate.

Stages, thread assignment, the tuning history and the proofs: **[docs/algorithms.md](docs/algorithms.md)**.

## Matching `DGEEV` above order 75

Above order 75, reference `DGEEV` replaces double-shift QR with small-bulge multishift QR and aggressive early deflation (`DLAQR0`), and from order 139 it also blocks the Hessenberg reduction. `HqrAlgorithm::kDlaqr0` is a port of that path. With `-ffp-contract=off` on both sides, its results equal reference LAPACK 3.12.1's `DGEEV('N','N')`, called with its workspace-query `LWORK`, **bit for bit up to order 458**:

- 29,081 matrices: five generator families and the diagonal-plus-rank-one families at every order from 2 to 400, all 21 `DDRVEV` types at every order from 76 to 400, and the families again from 401 to 458.
- The same check up to order 129 (14,270 matrices) on Linux with GCC 13.3.

Above order 458 it returns `info = -1004` and computes nothing.

**It is for matching `DGEEV`, not for speed.** On one desktop core it never beat the default path:

| Time per matrix, 1 thread (µs) | n = 80 | n = 128 | n = 200 | n = 400 |
|---|---:|---:|---:|---:|
| DPR1: default (`DLAHQR`) | 687 | 2,386 | 7,431 | 53,003 |
| DPR1: multishift (`DLAQR0`) | 779 | 2,392 | 8,438 | 54,573 |
| random: default | 902 | 3,268 | 10,875 | 79,078 |
| random: multishift | 1,199 | 3,600 | 15,278 | 93,836 |

With all 20 threads it was 4 to 5% faster in two of eight cases (DPR1, n = 128 and 400) and slower in the other six. Vendor libraries run this family of algorithm much faster at large orders (MKL takes 15,798 µs on the DPR1 matrices of order 400). Full tables: [docs/results.md](docs/results.md#the-multishift-option-cpu).

The GPU kernel has no multishift path. Note also that `DGEEV`'s own bits depend on `LWORK`, and that other LAPACK versions may differ: a newer snapshot of the reference changes `DLARFT`, which this path calls.

## Diagonal-plus-rank-one matrices

Many batches have structure. If each matrix has the form

$$H = \Lambda - \tfrac{1}{d}\, b c^{\mathsf T},$$

with $\Lambda$ diagonal (or block diagonal with 2×2 blocks for complex-conjugate pairs), its eigenvalues are the zeros of the secular function

$$\sigma(z) = d + \sum_{k=1}^{n} \frac{r_k}{z - p_k},$$

where the $p_k$ are the eigenvalues of $\Lambda$ and the $r_k$ follow from $b$ and $c$. The relaxed vector-fitting pole relocation of Gustavsen (2006, Eq. 10) is exactly this problem, with $d \ne 0$ guaranteed by the method's guard $|\tilde d| \ge 10^{-8}$. With $p$, $r$ and $d$ in hand, no dense eigensolver is needed.

The kernel runs the **Ehrlich–Aberth iteration** on $\sigma$ with one thread per zero: a sweep costs $O(n^2)$ per matrix against $O(n^3)$ for the dense path, and every zero updates independently. For conjugate-closed input the converged zeros are symmetrized, so the output has exactly conjugate pairs and exactly real real zeros, in `DGEEV`'s `(wr, wi)` layout.

```mermaid
flowchart LR
    In["p, r, d<br/>per matrix"] --> EA["EA sweeps<br/>one thread per zero"] --> Cert{"discs<br/>disjoint?"}
    Cert -- "yes" --> Out["eigenvalues<br/>+ error radii"]
    Cert -- "no, not converged,<br/>small d, non-finite" --> Dense["dense DGEEV kernel<br/>(by index)"] --> Out
    classDef data fill:#2a78d6,stroke:#2a78d6,color:#fff
    classDef ea fill:#6250d6,stroke:#6250d6,color:#fff
    classDef ok fill:#1baf7a,stroke:#1baf7a,color:#fff
    classDef fallback fill:#57606a,stroke:#57606a,color:#fff
    class In data
    class EA ea
    class Out ok
    class Dense fallback
    style Cert fill:#f5f3ff,stroke:#6250d6,color:#1f2328
```

**The certificate.** After convergence the kernel checks its own answer. With $x_i$ the computed zeros, $q$ the monic numerator of $\sigma$ and $w_i = q(x_i)/\prod_{j \ne i}(x_i - x_j)$: if the closed discs $B(x_i, n|w_i|)$ are pairwise disjoint, each contains exactly one zero (Gershgorin applied to $\mathrm{diag}(x) - \mathbf{1}w^{\mathsf T}$), so the $x_i$ are *all* the zeros and each has absolute error at most $n|w_i|$. Every quantity in the hypotheses is evaluated with CUDA's directed-rounding intrinsics, with no safety factor. Matrices that fail the test, did not converge, have $|d| < 10^{-8}$ or contain non-finite data go to the dense kernel. The radii are *absolute*; the proof is by hand, not machine-checked, and assumes IEEE-conforming directed-rounding instructions and no flush-to-zero or fast-math compilation ([details](docs/algorithms.md#why-the-certificate-is-rigorous)).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ea-dark.svg">
    <img src="docs/assets/ea-light.svg" width="100%" alt="Left: time per matrix of the Ehrlich–Aberth path, 0.37 to 2.9 microseconds with the dense fallback included, against about 21 microseconds for the dense kernel, as the residue scale goes from 1e-6 to 1. Right: the share of matrices sent to the dense kernel, zero up to a scale of 1e-3 and at most 4.5 percent at a scale of 1.">
  </picture>
</p>

- **Speed.** In the default (bit-identical) build, 8.7 to 49 times faster than the dense kernel of the same build over the 30 configurations of the order-80 grid on the A100 (22 to 49 times for residue scale s <= 1e-3, 32 to 49 with no real poles; 8.7 to 16 times in the 14 configurations where some matrices fall back, s >= 0.01), and 1.6 to 22.3 times on relocation matrices of order 50 from public vector-fitting data (3.6 to 15.4 pooled per iteration). At small residues the gain grows with order, from 5.7 times at n = 16 to about 290 at n = 256. With FMA the grid gives 9.1 to 43; the upper ends move between sessions, because the driver's time is under 1 µs per matrix there.
- **Accuracy.** Against 50-digit references EA was more accurate than the dense kernel on all 149 certified matrices among the 150 checked in the order-80 grid, by a factor of at least 39 on the A100 (32 on the desktop GPU). The two solve different problems: EA solves the secular equation of the data $(p, r, d)$, which in vector fitting *are* the primary data; the dense kernel solves the rounded matrix $H$, whose normwise-backward-stable QR returns absolute errors that are large for the small zeros of a badly graded matrix.
- **No claim about end-to-end vector fitting.** Only the eigenvalue step is measured.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/truth-dark.svg">
    <img src="docs/assets/truth-light.svg" width="60%" alt="Scatter plot, log-log: maximum relative error of the Ehrlich–Aberth solver against that of the dense kernel, both against 50-digit references; every point lies far below the diagonal, so Ehrlich–Aberth is more accurate.">
  </picture>
</p>

## Vector-fitting explorer

An interactive page for learning how vector fitting moves its poles: choose relaxed or original vector fitting (or Sanathanan–Koerner for comparison), the number of poles and the iteration, define or shuffle the response being fitted, and watch the fit, the error and the poles update.

<p align="center">
  <a href="docs/vf-explorer/index.html"><img src="docs/assets/vf-explorer.png" width="70%" alt="Screenshot of the Vector Fitting Explorer: controls for method, pole count and iteration above charts of magnitude, phase, error, the weighting function, error by iteration and a pole map."></a>
</p>

GitHub does not run pages from a repository view: download [`docs/vf-explorer/index.html`](docs/vf-explorer/index.html) and open it in a browser. It is one self-contained file with its own JavaScript fitting code (not this library). [About the explorer](docs/vf-explorer/README.md).

## Correctness

| Check | Result |
|---|---|
| Port against the Fortran `DGEBAL → DGEHD2 → DLAHQR` pipeline | **6,950 of 6,950 bit-identical**: every order 2 ≤ n ≤ 400, five families, seeded. Also all 481 matrices of the dense validation set (21 `DDRVEV` types, Grcar, Kahan, Frank, Wilkinson companion, Matrix Market NEP matrices) |
| Port against reference `DGEEV` | **bit-identical for n ≤ 75** (3,700 of 3,700). Above 75 `DGEEV` switches to the multishift `DLAQR0` and the default path keeps `DLAHQR`, so results differ at the level of the backward error |
| Multishift option (CPU) against reference `DGEEV` | **bit-identical up to order 458** (29,081 of 29,081), see [above](#matching-dgeev-above-order-75) |
| GPU (`--fmad=false`) against CPU | bit-identical on every test matrix, both storage paths, orders 1 to 400; FMA builds differ by design |
| Across builds | identical across GCC `-O0…-O3` and `-Os`, MSVC `/fp:strict`, `/fp:precise`, nvcc `--fmad=false` (2,542 matrices); the negative controls (`-ffp-contract=fast`, `-ffast-math`, `/fp:fast`, nvcc's default FMA) differ, as they must |
| Backward error | every computed eigenvalue has $\eta = \sigma_{\min}(A - \lambda I)/\lVert A \rVert_F \le 0.88\,n u$; `DCHKHS`-style ratios at most 4.9 (LAPACK's threshold is 20) |
| Ehrlich–Aberth certificate | 15,595 checks on 1,086 adversarial matrices (near-multiple, coalescing, clustered, heavy-tailed, small d, zeros near 0): **no certified set violated its radius**; `D → −D` rejected 656 of 656 |
| Convergence survey | 4,046,805 matrices (4,042,000 generated at orders 64, 80 and 160, and 4,805 from public vector-fitting data): 0 failures, 0 deviations from the Fortran pipeline (exact 95% upper bound 7.4·10⁻⁷ per matrix) |
| `compute-sanitizer` | memcheck, racecheck, synccheck, initcheck clean (desktop GPU tests) |

Evidence files and what was *not* tested: [docs/correctness.md](docs/correctness.md).

## Limitations

- **Eigenvalues only.** No eigenvectors or Schur vectors; real FP64 standard eigenproblems only (no `ZGEEV`, `SGEEV` or `DGGEV`, so pencil formulations are out of scope).
- **The default path is bit-identical to `DGEEV` only for n ≤ 75** (and always to the Fortran `DGEBAL → DGEHD2 → DLAHQR` pipeline). Matching `DGEEV` above that needs the multishift option: CPU only, orders up to 458, not faster.
- **A matrix on which `DLAHQR` does not converge** comes back with `info > 0` for a host retry. This has been seen only on matrices built to defeat the algorithm.
- **Two platforms, one machine of each kind**, and GPU, CPU, compiler and OS differ at once; no platform-independent ratio is claimed. No H100 or V100 (compute capabilities tested: 7.5, 8.0 and 8.9), one many-core CPU (Intel only), no aarch64 or Intel-compiler testing; Clang 22.1.8 was tested on the desktop only.
- **Host interface.** The single-stream host-pointer call is 11 to 47% slower than the kernel alone at n = 80 to 200 from pageable memory (19% at n = 80 from pinned memory); the pipelined call closes the gap. The hybrid CPU+GPU scheduler is no faster than the GPU alone on the cloud VM.
- **Multiple GPUs** were tested with one GPU listed several times (correctness and overhead, not multi-GPU speed-up).
- **Ehrlich–Aberth** needs pole–residue form with d ≠ 0; the certificate's radii are about a factor n looser than the true error and it fails on near-multiple zeros (those matrices fall back to the dense kernel).
- **Tensor cores do not help as it stands:** the matrix work is 29% of block time at n = 80, and consists of matrix–vector and rank-one updates, not matrix–matrix products. A multishift restructuring would be needed, at the price of bit identity.

The full list, with numbers: [docs/limitations.md](docs/limitations.md).

## Reproducing the results

Every number here comes from a raw log or CSV under [`results/`](results/), and [`results/MANIFEST.md`](results/MANIFEST.md) maps each figure and table to its script and log. Three routes, in increasing cost:

| Route | Needs | Time |
|---|---|---|
| **1. No GPU** | a C++ compiler, gfortran, reference LAPACK 3.12.1 built with `-ffp-contract=off`, Python | 2 minutes |
| **2. Your NVIDIA GPU** | the CUDA toolkit | minutes to an hour per item |
| **3. A Google Cloud A100** | a GCP account | about 6.5 hours, about US$ 11 at 2026 Spot prices |

```sh
sh scripts/reproduce/verify_gpu_free.sh --quick                      # route 1
sh scripts/reproduce/reproduce.sh build && sh scripts/reproduce/reproduce.sh run <id>   # route 2 (ARCH=sm_89 or sm_80)
SPOT=1 MODE=docker TAG=a100_full STAGES=… bash scripts/gcp_run.sh    # route 3, full list in docs/reproducing.md
```

Route 1 confirms the port's bit identity against the Fortran, **confirms the GPU's bit identity by digest**, recomputes backward and forward errors, and replays the committed GPU outputs of the Ehrlich–Aberth kernel against 50-digit zeros. It cannot reproduce timings. A pinned environment is in the [`Dockerfile`](Dockerfile) and [`Apptainer.def`](Apptainer.def):

```sh
docker build -t batched-dgeev .
docker run --rm -it batched-dgeev sh scripts/reproduce/verify_gpu_free.sh              # route 1
docker run --rm --gpus all -it batched-dgeev sh scripts/reproduce/reproduce.sh build   # route 2
```

Replication is **bitwise** for correctness, bit identity, certificates and statuses; **within ±10%** for GPU kernel times *on the same GPU model*; and within ±25% for CPU times. A timing on a different GPU is a new measurement, not a replication. The item-by-item table, criteria, timer validation and data licences: **[docs/reproducing.md](docs/reproducing.md)**.

## Repository layout

| Path | Contents |
|---|---|
| [`include/lapack_cpp/`](include/lapack_cpp/) | header-only C++ core: `dgebal`, `dgehd2`, `dlahqr`, `dlarfg`, BLAS, `dgeev_eigvals` (one matrix), `batched_cpu` (thread pool), and the multishift path (`dlaqr0`–`dlaqr5`, `dgehrd`, `dtrexc`, `dormqr` and their callees) |
| [`cuda/`](cuda/) | `dgeev_eigvals_batched` (dense kernel), `dpr1_eigvals_ea` (Ehrlich–Aberth with certificate), `dpr1_eigvals_driver` (EA + dense fallback), `lapack_cpp_c` (C interface), `dgeev_eigvals_multigpu` (multi-GPU and hybrid), `dgeev_eigvals_pipeline` (overlapped transfers) |
| [`python/`](python/) | ctypes binding and its test |
| [`tests/`](tests/) | unit and end-to-end tests against reference LAPACK; GPU bit-identity, Ehrlich–Aberth and certificate tests |
| [`bench/`](bench/) | benchmark drivers: CPU (ours, LAPACK, OpenBLAS, Eigen, MKL), GPU (+ cuSOLVER), Ehrlich–Aberth, multi-GPU |
| [`examples/`](examples/) | `example_cpu.cpp`, `example_gpu.cu`, `example_ea.cu`, `example_c.c` |
| [`scripts/`](scripts/) | builds, benchmark runners, `reproduce/`, `figures/` (figure and table generation), test-matrix generators |
| [`results/`](results/) · [`data/`](data/) | raw logs and CSVs behind every number · derived test matrices |
| [`docs/`](docs/) | detailed pages ([index](docs/README.md)), all figures (`img/`, `figures/`), README graphics (`assets/`), [porting notes](docs/porting-notes.md) |
| [`Dockerfile`](Dockerfile), [`Apptainer.def`](Apptainer.def) | pinned reproduction environment |

## Versioning and continuous integration

From version 1.1.3 the interfaces documented in [docs/api.md](docs/api.md) (the C interface, the C++ drivers and the Python module) follow [semantic versioning](https://semver.org/): a change that breaks one of them raises the major version number.

The workflow [`.github/workflows/gpu-free.yml`](.github/workflows/gpu-free.yml) runs the GPU-free verification (route 1 of [docs/reproducing.md](docs/reproducing.md)) on every push and pull request. It runs **no device code**. On a new CUDA release or GPU, the driver's rounding self-test runs at the first certifying call, `check_bit_identical_build` can be called to test bit identity, and the GPU tests have to be run by hand.

## Provenance and AI assistance

Generative AI tools (Anthropic's Claude, used through Claude Code) assisted with writing and debugging the code and tests, with the analysis and figure scripts, and with drafting and editing this documentation. The author specified the work, reviewed and checked the generated code, results and text, ran all experiments, and takes responsibility for the content. The quantitative claims are taken from the raw logs in [`results/`](results/); where a number and a log differ, the log is authoritative.

The motivation is the author's earlier work on GPU vector fitting (V. Kukutla, R. Achar and W.-K. Lee, "TC-GVF: Tensor core GPU-based vector fitting via accelerated tall-skinny QR solvers", *IEEE Trans. Components, Packaging and Manufacturing Technology* 15(1), 54–63, 2025, [doi:10.1109/TCPMT.2024.3410298](https://doi.org/10.1109/TCPMT.2024.3410298)). The batched eigenvalue kernel and the Ehrlich–Aberth solver are not part of that work, and none of its data are used here. This repository has not been peer reviewed.

## Citing

A [paper](docs/paper/paper.pdf) summarizes the design, the proofs and the measurements. Releases are archived at Zenodo: [doi:10.5281/zenodo.24731234](https://doi.org/10.5281/zenodo.24731234) resolves to the latest version. If you use this software, please cite this repository (GitHub's "Cite this repository" button reads [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{kukutla2026batcheddgeev,
  author = {Vinay Kukutla},
  title  = {batched-dgeev-cuda: bit-reproducible batched eigenvalues of small nonsymmetric matrices
            on {GPU}s, with a certified {E}hrlich--{A}berth solver for diagonal-plus-rank-one matrices},
  year   = {2026},
  version = {1.1.5},
  doi    = {10.5281/zenodo.24731234},
  url    = {https://github.com/vkukutla/batched-dgeev-cuda}
}
```

## License

BSD 3-Clause; see [`LICENSE`](LICENSE). The C++ core is a translation of reference LAPACK 3.12, whose license is reproduced in [`LICENSE-LAPACK`](LICENSE-LAPACK). Third-party software and data used or downloaded by the scripts are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
