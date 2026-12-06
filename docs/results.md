# Results in detail

[← README](../README.md#results) · every number on this page comes from a raw log or CSV under [`results/`](../results/); [`results/MANIFEST.md`](../results/MANIFEST.md) lists which file feeds which figure or table.

> [!IMPORTANT]
> **Two platforms.** Every headline timing comes from a **cloud platform**: a Google Cloud `a2-highgpu-1g` Spot VM with an **NVIDIA A100-SXM4-40GB** (9.7 TFLOP/s FP64) and 12 virtual CPUs of an **Intel Xeon at 2.2 GHz** (6 cores, AVX-512), run in the repository's Docker image (CUDA 12.9.1, GCC and gfortran 13.3.0, reference LAPACK 3.12.1, driver 580.178.04). The **desktop** (i7-12700, 20 threads, Windows 11, MinGW GCC 16.2, CUDA 13.4) with a consumer **RTX 4070 SUPER**, whose FP64 throughput is 1/64 of its FP32 throughput (about 0.55 TFLOP/s), is a labelled secondary platform. The kernels are the same on both; only the storage policy reads the device's FP64 rate. Several comparisons differ in sign or size between the platforms (the Fortran pipeline against the port, the storage policy, the hybrid scheduler, FMA gains, GPU-over-CPU ratios); this page gives both. The H100 and CPUs with more than 12 virtual CPUs have not been measured.

## Results at a glance

A batch of 14,400 matrices of order 80, time per matrix in microseconds (median of 5 runs after a warm-up). The A100 rows were measured with the library as released (launches of whole waves of resident blocks); the CPU rows come from the first cloud run (the CPU code did not change). "DPR1" matrices are diagonal-plus-rank-one matrices in real block form with eigenvalues spread over three decades; "random" matrices have N(0,1) entries. **Cloud platform:** A100-SXM4-40GB with 12 virtual CPUs of an Intel Xeon at 2.2 GHz (6 cores), GCC 13.3. The figures and generated tables are produced from the same raw files (`results/a100_full/raw`, desktop: `results/raw`) by [`scripts/figures/make_figures.py`](../scripts/figures/make_figures.py); if a number here ever differs from the raw logs, the raw logs are authoritative.

| Solver (cloud platform) | DPR1 | random |
|---|---:|---:|
| CPU, reference LAPACK `dgeev`, 1 thread | 3,484 | 3,534 |
| CPU, OpenBLAS `dgeev`, 1 thread | 4,113 | 4,266 |
| CPU, Eigen 3.4 `EigenSolver`, 1 thread | 2,566 | 3,247 |
| **CPU, this work, 1 thread** | **1,988** | **2,137** |
| CPU, reference LAPACK, 12 threads | 521.5 | 527.3 |
| CPU, OpenBLAS, 12 threads | 622.4 | 643.2 |
| CPU, Eigen, 12 threads | 375.0 | 476.7 |
| **CPU, this work, 12 threads** (burst; sustained is equal on this CPU) | **276.4** | **300.5** |
| GPU, cuSOLVER `Xgeev` looped over the batch | 13,030 | 16,326 |
| **A100, this work, kernel** (bit-identical to the CPU) | **25.4** | **26.8** |
| A100, this work, end to end (including transfers) | 30.2 | 31.6 |
| A100, this work, kernel, FMA build | 24.4 | 25.8 |
| A100 + 10 CPU threads, hybrid scheduler (sustained) | 31.7 (GPU alone: 31.5) | |

The **desktop** (secondary platform: i7-12700, MinGW GCC 16.2, RTX 4070 SUPER), same matrices:

| Solver (desktop) | DPR1 | random |
|---|---:|---:|
| CPU, reference LAPACK `dgeev`, 1 thread | 1,198 | 1,202 |
| CPU, OpenBLAS `dgeev`, 1 thread | 1,151 | 1,172 |
| CPU, Eigen 3.4 `EigenSolver`, 1 thread | 945.8 | 1,225 |
| **CPU, this work, 1 thread** | **867.5** | **936.5** |
| CPU, reference LAPACK, 20 threads | 161.6 | 157.3 |
| CPU, OpenBLAS, 20 threads | 161.2 | 169.0 |
| CPU, Eigen, 20 threads | 124.3 | 187.3 |
| **CPU, this work, 20 threads** (burst / sustained) | **80.5 / 107.6** | **89.8 / 119.8** |
| **4070 S, this work, kernel** (bit-identical to the CPU) | **73.0** | **80.5** |
| 4070 S, this work, end to end (including transfers) | 77.5 | 84.9 |
| 4070 S, this work, kernel, FMA build | 62.4 | 69.7 |
| **4070 S + 18 CPU threads, hybrid scheduler** (sustained) | **60.5** (GPU alone: 80.1) | |

What these numbers say, and what they don't:

- **The CPU port is not a CPU-speed contribution, and its ranking against the Fortran it translates depends on the platform.** On one core it is 1.65 times faster than the reference `DGEEV` at n = 80 on the cloud Xeon (1.3 on the desktop). That is mostly the effect of `DLAHQR` against the multishift `DLAQR0` that `DGEEV` selects above n = 75. The reference Fortran `DGEBAL`–`DGEHD2`–`DLAHQR` pipeline, which the port reproduces bit for bit, needs **3 to 31% more time than the port on the cloud platform** (11% at n = 80; GCC/gfortran 13.3, Xeon) but **7 to 17% less than the port on the desktop** (13% less at n = 80; GCC/gfortran 16.2, i7); a spot check in the container image with GCC 13.3 on the desktop CPU gave the cloud sign (1.09 to 1.13, not archived), which points at compiler version or toolchain, but we have not isolated it. OpenBLAS's `DGEBAL`–`DGEHRD`–`DLAHQR` pipeline is 1.27 and 1.23 times slower than the port at n = 80 and 128 and 1.27 and 1.54 times faster at n = 200 and 400 (cloud; on the desktop it was 1.2 to 1.5 times faster at all orders). We claim bit identity and portability to the GPU, not CPU speed. Measurements: `results/a100_full/dense_validation/baseline_*.csv`, `openblas_pipeline.csv`.
- On the **A100** the kernel is **78.3 times faster than the port on one Xeon thread and 10.9 times faster than the port on all 12 threads**, 14.8 to 24.5 times faster than the reference-LAPACK, Eigen and OpenBLAS 12-thread rows, and 2.8 to 19.9 times faster than the best of those four 12-thread CPU solvers over orders 16 to 400 (10.8 to 19.9 for n ≤ 80, 6.0 at n = 128, 5.3 at 200, 2.8 at 400). **The strongest CPU solver is Intel MKL's `dgeev`** (oneMKL 2026.0.1, sequential, one matrix per thread), which is faster than the port at most orders (1.1 to 1.6 times for 16 ≤ n ≤ 80, 2.4 times at n = 400); against it the A100 is **6.6 times faster at n = 80 and 2.0 to 15.8 times over orders 16 to 400** (2.0 at n = 400, 6.1 at n = 128). These ratios are against 12 virtual CPUs. On a 64-core, 128-thread Intel server (`results/cpu_n2_128/`, `kernel.numa_balancing=0`) MKL on 128 threads needs 0.31, 13.8, 234 and 1,045 µs per matrix at n = 16, 80, 200 and 400: level with the A100 at n = 16 and 1.8, 2.8 and 5.5 times faster than it at n = 80, 200 and 400; the port on 128 threads needs 22.9 µs at n = 80. With the kernel's automatic NUMA balancing on, the unpinned threads stay on one socket and these server times are up to 1.8 times longer (`results/cpu_n2_128/raw/mcdiag1p*`). The A100 kernel is 2.9 times faster than the 4070 S, far less than the roughly 16- to 17-fold ratio of FP64 peaks (unit counts and clocks, not measured), because each matrix is a chain of dependent operations; the eigenvalues are still bit-identical to the CPU's.
- **Where the A100 time goes (Nsight Compute, exact flop counts).** The dense kernel reaches **1.0 to 3.2% of the A100's FP64 peak** over orders 16 to 400 (193 GFLOP/s, 2.0% at n = 80; useful flops counted exactly with valgrind on the CPU core) and is latency-bound: FP64 pipe issue 16% at best, 3 resident blocks per multiprocessor at n = 80 on the shared-memory path (shared memory limits occupancy), 54% of stalled cycles at `__syncthreads` there and 47 to 83% long-scoreboard stalls (L1/L2 latency) on the global path. Co-resident blocks cost almost nothing (block residency 12.57 against 12.28 Mcycles with three blocks per multiprocessor), so the threefold gain of the full batch over one block per multiprocessor comes from overlapping latency-bound chains. The clock64 phase profile (throughput regime) puts 77% of the residency in the QR iteration at n = 80 (44% in the serial reflector); the part that is matrix work is 29% at n = 80 and 71 to 76% at n = 128 and 200. Data: `results/a100_profile/`, `results/a100_sweep2/`; generated tables `results/derived/tables/prof_*.tex` (written by the figure scripts, not committed).
- **Launch waves (the old n = 128 anomaly).** In the first A100 run a batch of 1,000 matrices of order 128 ran faster per matrix (196 µs) than one of 14,400 (211 µs). The profile traced it to the launch plan, not to L2: the plan set 665 blocks per launch while 108 × 6 = 648 blocks are resident, so 17 blocks of every launch started after the first wave. The library now cuts the batch into launches of a whole number of resident waves; on the A100 this gains 8 to 28% on the global-path orders (n = 111: 8%, 128: 21%, 200: 16%, 400: 28% for 14,400 matrices) with bit-identical results, and the anomaly is gone (166 and 170 µs). See `results/derived/tables/plan_ab_a100.tex` (generated) and `results/a100_host/`.
- **Energy per matrix (GPU measured, CPU modelled).** NVML board energy: 3.4 mJ per order-80 matrix at 135 W (idle 53 W), 110 µJ for the EA kernel with certificate at small residue scale (31 times less). The VM exposes no RAPL, so CPU energy is **not measured**; an explicitly modelled figure (44 W for six busy cores, an assumption) puts the 12-thread port at 12.1 mJ and MKL at 7.4 mJ per matrix, i.e. the GPU at 1.3 to 3.5 times less energy under that assumption. `results/derived/tables/energy.tex` (generated).
- On the **desktop** the 4070 S kernel is **11.9 times faster than the port on one core** and about as fast as a 20-thread desktop CPU (1.1 times faster than the burst figure, 1.5 times faster than the sustained one). From order 32 to 400 it stays within a factor of two of the best 20-thread CPU library (2.1 times slower at order 16): slower for n ≤ 64, about 10% faster at 80, 22% faster at 128, slower than OpenBLAS at 200 and 400. A GPU whose FP64 peak is close to the CPU's can't be expected to do much better.
- **Hybrid CPU+GPU:** on the desktop splitting the batch helps (60.5 µs, 1.32 times faster than the 4070 S alone, with 38% of the matrices on the CPU). On the cloud platform it does not at order 80 (31.7 µs against 31.5 for the A100 alone, 10% of the matrices on the CPU): the Xeon is about nine times slower than the A100. The throughput probe (`kSplitProbe`) **did not retire the CPU** there with the default 10 CPU threads (the CPU supplied 10.5% of the throughput at n = 80 and 14.7% at n = 200, above the 5% threshold), so it equals work stealing: 34.1 against 34.1 µs for the GPU alone at n = 80, and 601 against 690 µs at n = 200 (13% less, all 14,400 matrices). With one CPU thread the probe does retire the CPU, but the call is still 12% slower than the GPU alone (38.1 against 34.0 µs); we do not know why. The probe does not remove the hybrid loss on this host. Listing the A100 several times as virtual devices *reduces* the time per matrix by 7 to 20% on the cloud platform (overlapped transfers; 25.9 µs with eight virtual devices against 31.5 with one) and increased it by 6 to 12% on the desktop.
- **Storage policy differs between the GPUs.** At order 80 the shared-memory path is 1.7 times faster than the global-memory path on the A100 and 2.5 times slower on the 4070 S; the default policy reads the device's FP64 rate.
- **FMA.** The default (bit-identical) build takes 4 to 5% longer than the FMA build on the A100 at orders 48 to 100 and 11 to 18% longer from order 111 up, and below order 48 the cost is not established there (the order sweep gives 1.3 against 1.5 µs at order 32, the default build being the faster, while the dense baseline of the structured-path benchmark in the same session gives 1.56 against 1.22 µs; reason not investigated); on the 4070 S it takes 9 to 25% longer at every order (22% at order 80: 72.7 against 59.6 µs). The FMA build is not bit-identical to the CPU or the reference; its accuracy is not worse. That is the trade-off the `LAPACK_CPP_BIT_IDENTICAL` option makes (default `ON`). Data: `results/a100_fma_cost/`, `results/fma_cost_desktop/`. (The FMA rows of the order-80 tables above are from earlier sessions; the desktop one used CUDA 13.3.)
- The 4070 S reaches full speed with about a thousand matrices in flight; the A100 is still 24% slower per matrix at 1,000 than at 14,400.

For diagonal-plus-rank-one matrices the Ehrlich–Aberth kernel is **8.7 to 49 times faster than the dense kernel** over the 30 configurations of the order-80 grid on the A100, both in the default (bit-identical) build (22 to 49 times for s <= 1e-3 and 8.7 to 16 times in the 14 configurations where some matrices fall back, all with s >= 0.01; **3.0 to 10.3 times on the 4070 S**), and 1.6 to 22.3 times faster on order-50 relocation matrices from public vector-fitting data (3.6 to 15.4 pooled per iteration; A100). At small residues the speed-up grows with order (5.7 times at n = 16 to about 290 at n = 256 on the A100). With FMA, measured in the same session, the grid gives 9.1 to 43 (A100) and 2.9 to 9.4 (4070 S); an earlier A100 session gave 8.9 to 51 with FMA, the difference being in the driver's host wall-clock time. On one Xeon core the C++ build of EA is 2.0 times *slower* than the dense CPU port (measured on the 4,805 order-50 relocation matrices); the GPU runs EA 2,069 times faster than that CPU build. EA is more accurate than the dense solver on badly scaled matrices (below). In each build the acceptance, status and fallback counts are identical on the two GPUs. Between the builds no certificate fails in either, and the number of unconverged matrices differs by at most 3 in 7 of the 30 grid configurations (2,488 fallbacks in all in the default build, 2,493 with FMA). The benchmark is `bench_ea` (see [reproducing](reproducing.md)).

## GPU baselines from other libraries

A100 sessions with CUDA 12.9.1, cuSOLVER 11.7.5, MAGMA 2.10.0, Kokkos 3.7.02 and Tines commit `a718f2c`. The `Xgeev` and MAGMA entries at n = 80 are medians of five timed passes (`results/a100_vendor80/sar/`, `results/a100_magma80/sar/`; eight streams, MAGMA with 12 OpenBLAS threads). The other orders, `XsyevBatched`, Tines and the fallback cost are from one earlier session (`results/a100_sar/sar/`), where each vendor entry is a single pass. All solvers compute eigenvalues only. Time per matrix in microseconds; "ours" is the kernel with the data resident, batch 14,400.

| Matrices | n | Ours | cuSOLVER `Xgeev`, 1 stream | `Xgeev`, several streams (n = 80: 8; else best of 4, 8, 16) | MAGMA `dgeev` loop | `XsyevBatched` (symmetric part) |
|---|---:|---:|---:|---:|---:|---:|
| DPR1 | 32 | 1.31 | 1,840 | 731 | 1,932 | 1.08 |
| DPR1 | 80 | 25.4 | 13,363 | 5,034 | 8,129 | 9.73 |
| DPR1 | 160 | 355 | 27,392 | failed | 35,046 | 55.1 |
| random | 32 | 1.28 | 1,660 | 585 | 2,011 | 1.06 |
| random | 80 | 26.7 | 16,590 | 6,400 | 8,434 | 9.45 |
| random | 160 | 362 | 33,685 | failed | 22,868 | 54.3 |

- `Xgeev` and MAGMA `dgeev` take one matrix per call. The multi-stream rows use one handle, workspace, stream and host thread per lane. At n = 160 every pass with one host thread per stream (4, 8 and 16 streams) ended with cuSOLVER error 7 (`vendor_synth.txt`); the same stream counts issued from a single host thread ran, at about the one-stream time (27,490 to 27,601 µs DPR1, 33,643 to 33,812 µs random).
- `XsyevBatched` solves a different, easier problem (the symmetric part $(A + A^{\mathsf T})/2$). It is listed only to show what a vendor batched eigensolver costs at these orders.

**Tines on the GPU.** Tines' Hessenberg reduction and Schur iteration (team path, team 16 × vector 16, the faster of its two paths) against this kernel on the same files, 1,000 matrices per power-system family and 10,000 for combustion:

| Family | n | Ours (µs) | Tines GPU (µs) | Ratio | Tines not converged |
|---|---:|---:|---:|---:|---:|
| Power system, Kundur | 52 | 6.90 | 17.1 | 2.5 | 9 |
| Power system, IEEE 14 | 62 | 7.66 | 26.0 | 3.4 | 0 |
| Power system, IEEE 39 | 190 | 408 | 530 | 1.3 | 5 |
| Combustion, GRI-Mech 3.0 | 54 | 4.39 | 11.1 | 2.5 | 0 |

Tines also forms the Schur vectors and does not balance, so it does more work per matrix and the ratio is not a like-for-like algorithmic comparison. Only one team and vector setting was run. In the same Docker image on the RTX 4070 SUPER the ratios are 2.3 to 4.9 (`results/rtx_sar/docker_sm89/`).

**Cost of the host fallback.** With 1% of an order-80 batch of 14,400 replaced by matrices on which `DLAHQR` does not converge (144 matrices), rerunning those through reference `DGEEV` on 12 host threads raises the pipelined end-to-end time from 25.3 to 31.8 µs per matrix (DPR1; 26.7 to 32.0 for random matrices). With 0.1% it is 26.6 µs. Every failed matrix was recovered (`fallback.csv`).

## The multishift option (CPU)

`ours_laqr0` is the multishift path, bit-identical to reference `DGEEV`; `ours` is the default (`DLAHQR`). Microseconds per matrix, median of 5 runs, desktop i7-12700 (GCC 16.2), 2026-12-01. "1" is one thread pinned to a performance core; "20" is all threads, unpinned.

| matrices, n, threads | reference `DGEEV` | ours | ours_laqr0 | laqr0 / ours | OpenBLAS `dgeev` | OpenBLAS `DLAHQR` pipeline | MKL `dgeev` |
|---|---:|---:|---:|---:|---:|---:|---:|
| DPR1, 80, 1 | 734 | 687 | 779 | 1.13 | 659 | 497 | 402 |
| DPR1, 128, 1 | 2,167 | 2,386 | 2,392 | 1.00 | 1,812 | 1,719 | 1,784 |
| DPR1, 200, 1 | 7,012 | 7,431 | 8,438 | 1.14 | 3,751 | 4,579 | 3,584 |
| DPR1, 400, 1 | 43,189 | 53,003 | 54,573 | 1.03 | 18,240 | 29,001 | 15,798 |
| random, 80, 1 | 1,208 | 902 | 1,199 | 1.33 | 1,161 | 755 | 567 |
| random, 128, 1 | 3,459 | 3,268 | 3,600 | 1.10 | 3,107 | 2,614 | 3,033 |
| random, 200, 1 | 13,386 | 10,875 | 15,278 | 1.40 | 8,286 | 7,871 | 7,913 |
| random, 400, 1 | 76,966 | 79,078 | 93,836 | 1.19 | 36,386 | 55,035 | 31,646 |
| DPR1, 80, 20 | 71 | 63 | 92 | 1.45 | 89 | 69 | 50 |
| DPR1, 128, 20 | 282 | 308 | 295 | 0.96 | 244 | 245 | 243 |
| DPR1, 200, 20 | 956 | 971 | 1,103 | 1.14 | 563 | 654 | 523 |
| DPR1, 400, 20 | 6,175 | 7,909 | 7,533 | 0.95 | 3,450 | 4,878 | 2,600 |
| random, 80, 20 | 116 | 107 | 137 | 1.28 | 154 | 103 | 69 |
| random, 128, 20 | 441 | 413 | 429 | 1.04 | 410 | 370 | 443 |
| random, 200, 20 | 1,764 | 1,313 | 1,858 | 1.42 | 1,172 | 1,063 | 1,221 |
| random, 400, 20 | 10,124 | 11,080 | 11,630 | 1.05 | 5,831 | 8,515 | 5,119 |

DPR1 here is `dpr1_log4_jitter`. The MKL column comes from a separate binary (oneMKL, sequential) without reference LAPACK in it.

- **The multishift path is not faster.** On one thread it is never faster than the default (equal to 40% slower). On all threads it is 4 to 5% faster in two of eight cases (DPR1, n = 128 and 400) and 4 to 45% slower in the other six. The default stays `DLAHQR`.
- Against reference `DGEEV`, which runs the same algorithm, the port is from about equal to 26% slower on one thread. We have not investigated why.
- Vendor libraries are well ahead at n = 200 and 400. They run the same family of algorithm with optimized kernels; we infer, but have not measured, that this is the reason.
- Spread between repeats is a few percent, except some all-thread cells at n = 80 (up to 33%) on this mix of performance and efficiency cores.
- A cloud check on a Xeon Platinum 8481C (`c3-standard-8`, GCC 13.3) at n = 80 and 128 agreed: 14 to 34% slower at 80 and equal to 9% slower at 128 on one thread.

Raw data: `results/dlaqr0_desktop/stage2b*.csv`, `results/dlaqr0_c3/laqr0/`.
