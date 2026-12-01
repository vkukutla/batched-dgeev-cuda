# DLAQR0 port, desktop records

Machine: Windows 11, i7-12700, RTX 4070 SUPER (sm_89), CUDA 13.4, MSVC 19.44,
MinGW-w64 GCC/gfortran 16.2.0 (`C:\msys64\ucrt64\bin`).

## Reference LAPACK

Built from the upstream tarball
`https://github.com/Reference-LAPACK/lapack/archive/refs/tags/v3.12.1.tar.gz`
(SHA-256 `2ca6407a001a474d4d4d35f3a61550156050c48016d949f0da0529c0aa052422`),
CMake + Ninja, Release, Fortran and C flags `-ffp-contract=off`, release `-O2`,
static libraries. Line numbers in the new code comments refer to this source.

The local LAPACK fork used before was not used as the reference. Compared with the
tarball, over the routines of the DGEEV eigenvalue path and their callees, its
code differs (comments aside) by 57 added `IMPLICIT NONE` lines, a `DLARFT` that
switches to `DLARFT_LVL2` below a crossover `NX`, and the matching `ILAENV` branch.

## Gate 1a (multishift path, orders 76 to 129)

| file | what |
|---|---|
| `gate1a_sweep.txt`, `.csv` | `order_sweep --alg laqr0`: 14270 matrices (3848 with n <= 75, 10422 with n = 76..129), all bit-identical to reference `DGEEV`, no unported branch reached |
| `gate1a_cpu_tests.txt` | all 25 test binaries passed |
| `gate1a_oldpath_full.*` | default (DLAHQR) sweep; the CSV equals the baseline CSV |
| `gate1a_test_*.txt` | the three GPU test binaries: 0 failures |
| `gate1a_coverage_all.txt` | gcov, unit tests and gate sweep together: unexecuted lines and branches |
| `gate1a_coverage_sweep_only.txt` | gcov, the gate sweep alone |

The coverage reports were measured before the driver tests were added to
`test_dlaqr0`, so they still show the `dgeev_eigvals` lines for the unported
return and the runtime selector as untaken; those tests now run them (a re-measure
was stopped to free the machine for timing).

Command of the sweep (the DDRVEV files come from
`gen_lapack_types DIR 3 76 77 ... 129`, built with the tarball's `TESTING/MATGEN`):

```sh
order_sweep --alg laqr0 --families "random_normal,graded_mild,sparse_random,dpr1_*" \
    --min-n 2 --lo-max 75 --hi-max 129 --n-lo 2 --n-hi 5 --lwork3n --bin DIR/lapack_types_n*.bin ...
```

(`dpr1_*` includes the two order_sweep DPR1 families.) Findings:

- **Blocked DORMQR is needed below n = 129.** Without it, 18 of the 10422 matrices
  (`dpr1_lin_*`, n >= 110) stopped at the unported branch. Its side-R, trans-N
  form (DLARFT, DLARFB) was therefore ported in stage 1a.
- **LWORK = 3N changes reference DGEEV's bits** on 18 of the 10422 matrices above
  n = 75 (it forces DORMQR unblocked).
- **Blocked DGEHRD starts at n = 139 inside DGEEV**, not 130: DGEEV passes
  LWORK - 2N, too small for the blocked code below that. Dense matrices of
  order 130 to 138 are bit-identical; from 139 the port returns the unported code.
- **Not exercised by the gate sweep:** DDRVEV types 1 to 8 and `dpr1_lin_s0`
  decouple, so their results equal the DLAHQR path's.
- **NaN and near-overflow inputs** (outside what DGEEV's scaling allows): some
  routine tests compare NaN-containing results loosely; the DLAQR0 test's NaN
  family differs from the reference in some compilers' builds (-O0).

## Stage 2a: first timing (desktop)

`run_stage2a.ps1` (commit 7873027): `bench_cpu`, n = 80 (batch 14400) and 128
(batch 3516), median of 5 runs, 1 thread pinned to a P core and all 20 threads
unpinned. Files `stage2a.csv`, `.txt`, `_build.txt`, `_load_samples.txt`.

Microseconds per matrix; "laqr0 / ours" above 1 means the multishift path is slower.

| matrices, n, threads | ref | ours (DLAHQR) | ours_laqr0 | laqr0 / ours | openblas | openblas_lahqr |
|---|---|---|---|---|---|---|
| dpr1_log4_jitter, 80, 1 | 738.8 | 682.7 | 777.7 | 1.14 | 650.5 | 495.6 |
| dpr1_log4_jitter, 128, 1 | 2167.7 | 2375.1 | 2384.5 | 1.00 | 1798.6 | 1723.9 |
| random, 80, 1 | 1216.6 | 903.8 | 1228.5 | 1.36 | 1190.9 | 760.1 |
| random, 128, 1 | 3494.3 | 3282.4 | 3614.5 | 1.10 | 3118.8 | 2652.6 |
| dpr1_log4_jitter, 80, 20 | 71.0 | 63.2 | 91.9 | 1.46 | 89.3 | 68.7 |
| dpr1_log4_jitter, 128, 20 | 279.7 | 309.3 | 295.4 | 0.95 | 240.8 | 245.2 |
| random, 80, 20 | 119.6 | 107.6 | 139.1 | 1.29 | 155.1 | 104.2 |
| random, 128, 20 | 438.3 | 408.6 | 427.5 | 1.05 | 412.2 | 368.6 |

`ours_laqr0` was bit-identical to reference `dgeev_` on every matrix of every row,
with no failures. It is slower than `ours` at n = 80 and about equal at n = 128.

## Gate 1b/1c (all multishift branches ported, orders up to 458)

`run_gate1bc.sh`; files `gate1bc_*`. 29081 matrices bit-identical to reference
`DGEEV`: families and DPR1 families for every order 2 to 400 (20748), `DDRVEV`
types for every order 76 to 400 (6825), families for 401 to 458 (1508); no
unported branch reached. All CPU test binaries and the three GPU ones passed;
the default (DLAHQR) sweep CSV equals the baseline. Above order 458 the
multishift selector returns `kUnsupportedOrder` (-1004).

### Coverage (gate 1b/1c code)

`gate1bc_coverage_all.txt` (unit tests and sweep) and
`gate1bc_coverage_sweep_only.txt` (sweep alone), gcov, `-O0`. The coverage sweep
is thinned: orders 76 to 400 in steps of 12, one replicate, no `DDRVEV` files.
It is not the 29081-matrix gate. All 18 unit test binaries and the sweep passed.

With unit tests and sweep together, 16 lines never ran, in `dlaqr2.hpp` and
`dlaqr4.hpp` (the bodies shared with `dlaqr3.hpp` and `dlaqr0.hpp`):

- `dlaqr2.hpp` 121-122, 278-279, 292-293 and `dlaqr4.hpp` 170-171, 211-212:
  returns for error codes that no routine reports now.
- `dlaqr4.hpp` 194-197 (`dlaqr0.f:569-574`): the `KS == KTOP` case of the
  exceptional shifts. A test was added for it after these reports
  (`test_exceptional_two_block` in `test_dlaqr0`): 64 direct `DLAQR0`/`DLAQR4`
  calls, all bit-identical to the reference at `-O2` and `-O0`, and gcov shows the
  four lines run. The reports were not re-measured. The calls use `LWORK = 3`,
  below the documented minimum `max(1,N)`: with a larger workspace the deflation
  window covers a whole 2-by-2 block, so by reading the source, finite input
  within the contract does not reach these lines.

The reports also list branches that only ever went one way.

## Stage 2b: full timing (desktop, commit c891375)

`run_stage2b.ps1`; files `stage2b*`. Median of 5, microseconds per matrix,
1 thread pinned to a P core / 20 threads unpinned. All-thread cells at n = 80
vary by up to 33% between repeats.

| matrices, n | ref | ours (DLAHQR) | ours_laqr0 | laqr0 / ours | openblas | openblas_lahqr | mkl |
|---|---|---|---|---|---|---|---|
| dpr1, 80, 1 | 734 | 687 | 779 | 1.13 | 659 | 497 | 402 |
| dpr1, 128, 1 | 2167 | 2386 | 2392 | 1.00 | 1812 | 1719 | 1784 |
| dpr1, 200, 1 | 7012 | 7431 | 8438 | 1.14 | 3751 | 4579 | 3584 |
| dpr1, 400, 1 | 43189 | 53003 | 54573 | 1.03 | 18240 | 29001 | 15798 |
| random, 80, 1 | 1208 | 902 | 1199 | 1.33 | 1161 | 755 | 567 |
| random, 128, 1 | 3459 | 3268 | 3600 | 1.10 | 3107 | 2614 | 3033 |
| random, 200, 1 | 13386 | 10875 | 15278 | 1.40 | 8286 | 7871 | 7913 |
| random, 400, 1 | 76966 | 79078 | 93836 | 1.19 | 36386 | 55035 | 31646 |
| dpr1, 80, 20 | 71 | 63 | 92 | 1.45 | 89 | 69 | 50 |
| dpr1, 128, 20 | 282 | 308 | 295 | 0.96 | 244 | 245 | 243 |
| dpr1, 200, 20 | 956 | 971 | 1103 | 1.14 | 563 | 654 | 523 |
| dpr1, 400, 20 | 6175 | 7909 | 7533 | 0.95 | 3450 | 4878 | 2600 |
| random, 80, 20 | 116 | 107 | 137 | 1.28 | 154 | 103 | 69 |
| random, 128, 20 | 441 | 413 | 429 | 1.04 | 410 | 370 | 443 |
| random, 200, 20 | 1764 | 1313 | 1858 | 1.42 | 1172 | 1063 | 1221 |
| random, 400, 20 | 10124 | 11080 | 11630 | 1.05 | 5831 | 8515 | 5119 |

The `mkl` column is from the separate MKL binary (`stage2b_mkl.csv`, sequential
MKL, no reference LAPACK in it). `ours_laqr0` was bit-identical to reference
`dgeev_` on every matrix. It is not faster than `ours` in any single-thread cell;
with all threads it is 4 to 5% faster in two of eight cells and slower in the other six.
So DLAHQR stays the default.

## Cloud checks (2026-12-01, commit 9497c32)

`../dlaqr0_c3/`: GCP `c3-standard-8` Spot (Xeon Platinum 8481C, 4 cores, 8
threads), Docker image, GCC 13.3, reference LAPACK 3.12.1.

- Gate sweep: 14270 of 14270 bit-identical to `DGEEV` (second platform).
- Unit tests: all passed except `test_dlasy2`, whose failures were all in calls
  with a NaN (the `MAX` operand order differs between the gfortran 13 and 16
  references). The test now counts those and stays strict otherwise; with that
  change it passes under both compilers (checked in the same Docker image).
- Timing, microseconds per matrix, 1 thread pinned / 8 threads:

| matrices, n | ref | ours | ours_laqr0 | laqr0 / ours |
|---|---|---|---|---|
| dpr1_log4_jitter, 80 | 1385 / 294 | 1103 / 248 | 1259 / 273 | 1.14 / 1.10 |
| dpr1_log4_jitter, 128 | 3999 / 870 | 4274 / 919 | 4231 / 934 | 0.99 / 1.02 |
| random, 80 | 2164 / 450 | 1390 / 300 | 1864 / 388 | 1.34 / 1.29 |
| random, 128 | 5872 / 1279 | 5372 / 1149 | 5843 / 1244 | 1.09 / 1.08 |

  `ours_laqr0` was bit-identical to reference `dgeev_` on every matrix.

`../dlaqr0_a100/`: GCP `a2-highgpu-1g` Spot. GPU tests passed and the output
digests (446 files, 2542 matrices, bit and FMA builds) equal the committed
`a100_full` ones.

## Baseline (before any port work, on the merged tree)

| file | what |
|---|---|
| `baseline_cpu_tests.txt` | `scripts/build_mingw.sh tests`: all binaries passed |
| `baseline_order_sweep_quick.*`, `baseline_order_sweep_full.*` | `tests/validation/order_sweep`: 6950 matrices, PASS |
| `baseline_test_gpu_vs_cpu_bit.txt` | 31228 matrices GPU == CPU, 0 failures |
| `baseline_test_global_path.txt`, `baseline_test_ea.txt` | exit 0 |
