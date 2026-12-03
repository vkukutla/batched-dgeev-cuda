# Using the library

[← README](../README.md#quick-start) · the complete interface: conventions, status codes, and the CPU, GPU, multi-GPU, pipelined, DPR1, C and Python entry points. Runnable versions are in [`examples/`](../examples/).

Matrices are column-major. A batch is strided: matrix `m` starts at `a + m*stride_a`, and its eigenvalues go to `wr + m*stride_w` (real parts) and `wi + m*stride_w` (imaginary parts), in `DGEEV`'s layout: a complex-conjugate pair is two consecutive entries, the one with the positive imaginary part first. Each matrix gets its own `info` with `DGEEV`'s meaning:

| `info[m]` | Meaning |
|---|---|
| `0` | success |
| `> 0` | QR did not converge within 30·max(10, n) iterations; eigenvalues `info+1..n` are valid. Recompute this matrix with a full `dgeev` (below). |
| `-4` | the matrix contains a NaN or an Inf; outputs untouched |
| `-3`, `-5` | `n < 0`, `lda < max(1, n)` |
| `-1004` | (multishift option only) `n > 458`, outside the verified range; nothing is computed |
| `-6` | (DPR1 driver, `fallback = false` only) the Ehrlich–Aberth kernel flagged the matrix and it was not solved |

The batched calls return the number of matrices with `info != 0`, or a negative error code for the whole call (`kErrBadArg` −1003, `kErrCuda` −1002, `kErrSharedMemory` −1001; the same constants for the dense and the DPR1 calls).

### CPU: one matrix or a batch

```cpp
#include <lapack_cpp/lapack_cpp.hpp>    // dgeev_eigvals (one matrix)
#include <lapack_cpp/batched_cpu.hpp>   // dgeev_eigvals_batched (std::thread pool)

// One matrix. A is overwritten (balanced, then Hessenberg form).
std::vector<double> wr(n), wi(n), work(lapack_cpp::dgeev_eigvals_workspace(n));
int info = lapack_cpp::dgeev_eigvals(n, a.data(), n, wr.data(), wi.data(), work.data());

// A batch on all hardware threads (num_threads = 0).
int failed = lapack_cpp::dgeev_eigvals_batched(batch, n, A.data(), n, /*stride_a=*/n * n,
                                               WR.data(), WI.data(), /*stride_w=*/n,
                                               INFO.data(), /*num_threads=*/0);
```

### CPU: matching `DGEEV` above order 75

The default is double-shift QR at every order. `HqrAlgorithm::kDlaqr0` follows reference `DGEEV` instead (blocked Hessenberg reduction and multishift `DLAQR0`), bit for bit with LAPACK 3.12.1 up to order 458. It is CPU only and not faster ([results](results.md#the-multishift-option-cpu)). It needs more workspace: ask for it with the algorithm.

```cpp
constexpr auto alg = lapack_cpp::HqrAlgorithm::kDlaqr0;
std::vector<double> work(lapack_cpp::dgeev_eigvals_workspace(n, alg));
int info = lapack_cpp::dgeev_eigvals(n, a.data(), n, wr.data(), wi.data(), work.data(), alg);

int failed = lapack_cpp::dgeev_eigvals_batched(batch, n, A.data(), n, n * n, WR.data(), WI.data(), n,
                                               INFO.data(), /*num_threads=*/0, /*check_fp_env=*/true, alg);
```

The GPU entry points, the C interface and the Python binding do not have this option.

### GPU: host pointers or device pointers

```cpp
#include "dgeev_eigvals_batched.cuh"
namespace lcu = lapack_cpp::cuda;

// Host pointers: the call stages chunks through the GPU. Same signature as the CPU call.
int failed = lcu::dgeev_eigvals_batched(batch, n, a.data(), n, n * n, wr.data(), wi.data(), n, info.data());

// Device pointers: data already on the GPU, no copies inside the call. A is not overwritten.
lcu::Options opt;                 // storage policy "auto", threads per block chosen automatically
failed = lcu::dgeev_eigvals_batched_device(batch, n, d_a, n, n * n, d_wr, d_wi, n, d_info, opt);

// Matrices with info > 0 go to a full dgeev on the host:
std::vector<int> idx(batch);
int nfail = lcu::failed_indices(batch, info.data(), idx.data());
```

`Options` also selects the storage path (`kStorageAuto`, `kStorageShared`, `kStorageGlobal`), the threads per block, the stream and the device; see the comments in [`cuda/dgeev_eigvals_batched.cuh`](../cuda/dgeev_eigvals_batched.cuh). The calls are synchronous; concurrent calls on different streams or host threads are safe as long as they use different output buffers.

### Several GPUs, or a GPU and the CPU together

```cpp
#include "dgeev_eigvals_multigpu.cuh"

// All visible GPUs (devices = nullptr):
lcu::dgeev_eigvals_batched_multigpu(batch, n, a, n, n * n, wr, wi, n, info);

// One GPU plus CPU worker threads, all taking work from one shared counter:
int dev = 0;
lcu::dgeev_eigvals_batched_hybrid(batch, n, a, n, n * n, wr, wi, n, info, &dev, 1);
```

The results are bit-identical to the single-GPU call for any number of devices and any split.

`HybridOptions::split` chooses how the batch is divided: `kSplitDynamic` (default, work stealing), `kSplitStatic` (the CPU gets a fixed `cpu_share` of the batch) or `kSplitProbe`, which measures the CPU and GPU rates online and retires the CPU workers when the CPU would supply less than `probe_min_share` (5%) of the throughput, (a CPU too slow to help; on our A100 host with 10 CPU threads the CPU supplied more than that and was kept). `MultiGpuStats` reports the measured rates and the decision. See [`cuda/dgeev_eigvals_multigpu.cuh`](../cuda/dgeev_eigvals_multigpu.cuh).

### Overlapping transfers and kernels on one GPU

```cpp
#include "dgeev_eigvals_pipeline.cuh"

// Same arguments as dgeev_eigvals_batched; chunks of the batch go through pinned staging buffers on `depth` streams,
// so the host-device copies of one chunk overlap the kernel of another. Same bits as the single-stream call.
lcu::PipelineOptions po;      // po.depth = 3 chunks in flight, po.chunk = 0: automatic chunk size
lcu::dgeev_eigvals_batched_pipelined(batch, n, a, n, n * n, wr, wi, n, info, po);
lcu::pipeline_release_buffers();   // optional: frees the pinned buffers kept between calls
```

The call is synchronous and may be made from several host threads at once on disjoint arrays. From C: `lcu_dgeev_eigvals_batched_pipelined`; from Python: `dgeev_eigvals(A, pipelined=True)`.

### Diagonal-plus-rank-one matrices: one call

```cpp
#include "dpr1_eigvals_driver.cuh"
namespace dpr1 = lapack_cpp::cuda::dpr1;

// Per matrix: n complex poles p and residues r (2*n doubles, (re, im) interleaved, conjugate pairs listed explicitly)
// and a real d. HOST pointers (dpr1_eigvals_batched_device takes device pointers and double2).
std::vector<int> info(batch), route(batch);
std::vector<double> bound(batch), radius(n * batch);
int failed = dpr1::dpr1_eigvals_batched(batch, n, p.data(), r.data(), D.data(),
                                        /*h=*/nullptr, n, 0,              // optional real matrices H; built from (p, r, d) if null
                                        wr.data(), wi.data(), /*stride_w=*/n, info.data(),
                                        route.data(), bound.data(), radius.data());
// route[m] == 0: certified by Ehrlich-Aberth (radius[m*n + i] bounds |wr + i wi - zero|); 1..5: solved by the
// dense kernel because EA did not converge (1), the certificate failed (2), |d| < 1e-8 (3), the data are
// non-finite or d == 0 (4; info = -4 when no H was supplied), or the device failed the self-test of its
// directed-rounding intrinsics (5; then nothing in the call is certified).
```

The driver rejects `d = 0` and non-finite data also when the certificate is switched off (`DriverOptions::ea.certify = false`), and routes `|d| < d_tol` (default `1e-8`, the relaxed-vector-fitting guard) to the dense kernel. The lower-level calls `ea::secular_zeros_batched` and `ea::secular_certify_batched` (certificate for approximations you supply) are in [`cuda/dpr1_eigvals_ea.cuh`](../cuda/dpr1_eigvals_ea.cuh).

### C and Python

[`cuda/lapack_cpp_c.h`](../cuda/lapack_cpp_c.h) exposes `lcu_dgeev_eigvals_batched` and `lcu_dpr1_eigvals_batched` with host pointers and the conventions above ([`examples/example_c.c`](../examples/example_c.c)). The Python binding loads the same library:

```python
import numpy as np, batched_dgeev as bd         # cmake -DBUILD_PYTHON_BINDING=ON; python/ on sys.path
w, info = bd.dgeev_eigvals(A)                      # A: (batch, n, n), w: complex (batch, n)
w, info, route, bound = bd.dpr1_eigvals(p, r, D)   # p, r: complex (batch, n); D: (batch,)
```

Complete, runnable versions are in [`examples/`](../examples/) and [`python/test_binding.py`](../python/test_binding.py).
