# Third-party software and data

This repository is BSD-3-Clause ([`LICENSE`](LICENSE)). What it contains, uses or downloads from others:

| Component | How it is used | Licence | In the repository? |
|---|---|---|---|
| Reference LAPACK 3.12 (`DGEBAL`, `DGEHD2`, `DLAHQR`, `DLARFG`, `DNRM2`, ...) | `include/lapack_cpp/` is a C++ translation of these routines; the reference library is also the test oracle | modified BSD, [`LICENSE-LAPACK`](LICENSE-LAPACK) | translation only; the Fortran library is built by the user (`LAPACK_REF_DIR`) |
| LAPACK `TESTING/MATGEN` (`DLATME`, `DLATMS`, `DLATMR`) | generates the 21 `DDRVEV` matrix types (`tests/validation/gen_lapack_types.f90` is a port of the type table of `ddrvev.f`) | modified BSD | no; `MATGEN_DIR` points to the user's LAPACK source |
| OpenBLAS 0.3.34 (scipy-openblas32 wheel) | baseline in `bench_cpu` | BSD-3-Clause | no (pip wheel) |
| Eigen 3.4.0 | baseline in `bench_cpu` | MPL-2.0 | no (`EIGEN_DIR`) |
| NVIDIA cuSOLVER | baseline in `bench_gpu_eigvals` | NVIDIA CUDA Toolkit EULA | no (CUDA toolkit) |
| Sandia Tines (commit `a718f2c`), Kokkos 3.7.02 | CPU baseline, `scripts/families/tines/` | BSD-2-Clause, Apache-2.0 with LLVM exception | no; built from source by `build_tines.sh` |
| MPSolve `secsolve` test polynomials (commit `282b77c`) | secular test set for the Ehrlich-Aberth kernel | GPL-3.0 | the program and its test files: no (fetched at run time by `scripts/families/fetch_secsolve.sh`). Numbers computed from them on the cloud run (zeros and inclusion radii, `results/a100_full/secular/`) are included as results |
| ANDES 2.0.0 | generates power-system state matrices (`scripts/families/gen_power.py`) | GPL-3.0 | no; called from a script, `pip install andes` |
| Cantera 3.2.0, GRI-Mech 3.0 | generates combustion Jacobians (`gen_combustion.py`) | BSD-3-Clause (GRI-Mech 3.0 data are freely distributable) | no; `pip install cantera` |
| IEEE P370 open-source test cases (commit `2453e7ee`) | Touchstone files from which `scripts/vf/` builds relocation matrices | BSD-3-Clause, "Copyright (c) 2020, IEEE 370 Open Source Authors" | no; downloaded by `scripts/vf/fetch_data.py` together with its LICENSE |
| VFIT3 `fdne.txt` (SINTEF) | one more source of relocation matrices | restricted to non-commercial use, no redistribution grant | no; downloaded by `scripts/vf/fetch_data.py`; see the note below |
| scikit-rf 2.1.0 bundled Touchstone files | the same | BSD-3-Clause | no; read from the installed package |
| mpmath 1.3.0 | 50-digit reference zeros and eigenvalues | BSD-3-Clause | no (pip) |

The Matrix Market NEP files (`tols90`, `bwm200`, `olm100`, `bfw62a`, `bfw62b`) used as named test matrices are
downloaded from `math.nist.gov/pub/MatrixMarket2/` by `scripts/dense_gen_named.py` and not redistributed.

**Note on derived data.** `data/vf/dump/` and `data/vf/ref/` hold test matrices that the pipeline in `scripts/vf/`
computed from the data sets above (pole-relocation matrices of vector-fitting iterations, not the measurements). The
VFIT3 licence does not grant redistribution, so the matrices and 50-digit reference files derived from the VFIT3 example
are not included: `scripts/vf/run_all.sh` regenerates them after `fetch_data.py` has downloaded the file. Aggregate
statistics and timings of those matrices remain in `data/vf/` and `results/`.
