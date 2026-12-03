# Reproducing the results

[← README](../README.md#reproducing-the-results)

Three routes, in increasing cost. Every number in the README and in these pages is produced from a raw log or CSV under `results/`; `scripts/figures/make_figures.py` turns them into the figures and tables, and [`results/MANIFEST.md`](../results/MANIFEST.md) lists which file feeds which figure or table.

**Route 1: no GPU** (2 minutes; needs a C++ compiler, gfortran, reference LAPACK 3.12.1 (3.12.0 lacks `dlarf1f`) built with `-ffp-contract=off`, the LAPACK source's `TESTING/MATGEN`, and `pip install -r requirements.txt`):

```sh
LAPACK_REF_DIR=/path/to/lapack-build MATGEN_DIR=/path/to/lapack-3.12.1/TESTING/MATGEN \
    sh scripts/reproduce/verify_gpu_free.sh --quick        # --full: also the 50-digit forward errors, 15 minutes
```

It checks the bit identity of the port against the Fortran, **confirms the GPU's bit identity by digest** (the CPU digests of regenerated input files equal the digests recorded from the RTX 4070 SUPER run; on a platform whose C library differs from that of the Windows machine that generated the inputs, only the inputs that regenerate bit-identically are compared, see the end of this section), recomputes backward and forward errors, and replays the committed GPU outputs of the Ehrlich–Aberth kernel against 50-digit zeros. It does not run a GPU kernel and cannot reproduce timings. A passing run is recorded in `results/dense_validation/gpu_free_verification.txt`.

**Route 2: your own NVIDIA GPU.** `scripts/reproduce/reproduce.sh build` and `run <id>` (Linux) or `scripts\reproduce\reproduce.ps1 build` and `run <id>` (Windows). Results go to `results/repro/` (CPU logs) and `results/$TAG/raw` (GPU stages; default `TAG=repro`, never over the committed directories). `ARCH=sm_89` for an RTX 40-series, `sm_80` for an A100.

**Route 3: a Google Cloud A100** (the primary platform of the results), on your own account. The full cloud run used an `a2-highgpu-1g` Spot VM (A100 and 12 vCPUs) for all timing stages and an `n2-standard-8` Spot VM for the convergence survey:

```sh
SPOT=1 MODE=docker TAG=a100_full STAGES=tests,dense,sweep,storage,ea,multigpu,rigor,timer,tools,n80cpu,cpu,cpuscale,cpupipe,dvbase,cputests,vfdata,eaeval,evfam,crossfield,secular,tines,dvgpu,scatter \
    bash scripts/gcp_run.sh        # creates the VM, builds the Docker image, runs the stages, downloads results/a100_full, deletes the VM
```

That run took about 6.5 h on the A100 VM and 2.3 h for the survey on the second VM (about US$ 11 at spot prices of 2026). Results of every stage are copied back at once; the recovery logic for Spot preemption is written but was never exercised (neither VM was preempted). The 4,046,805-matrix survey is a non-timing stage and ran on a CPU-only VM.

Or build the pinned environment yourself: the [`Dockerfile`](../Dockerfile) and [`Apptainer.def`](../Apptainer.def) fix CUDA 12.9, GCC 13.3, reference LAPACK 3.12.1 (built with `-ffp-contract=off`), OpenBLAS 0.3.34 (the `scipy-openblas32` 0.3.34.237.0 wheel), Eigen 3.4.0 and mpmath 1.3.0:

```sh
docker build -t batched-dgeev .
docker run --rm -it batched-dgeev sh scripts/reproduce/verify_gpu_free.sh          # Route 1
docker run --rm --gpus all -it batched-dgeev sh scripts/reproduce/reproduce.sh build   # Route 2 inside the image
```

The recipes were built and run on 2026-10-11 (Docker Desktop 29.8.1 with WSL2 on Windows 11; Apptainer 1.5.4 inside a privileged Ubuntu 24.04 container). Base image `nvidia/cuda:12.9.1-devel-ubuntu24.04` (manifest-list digest `sha256:020bc241a628776338f4d4053fed4c38f6f7f3d7eb5919fecb8de313bb8ba47c`, Ubuntu 24.04.2, glibc 2.39), 17.4 GB image, about 9 minutes to build from scratch. Installed and checked: GCC/gfortran 13.3.0, nvcc 12.9.86, CMake 3.28.3, reference LAPACK **3.12.1** (`dlarf1f.f`, which the port translates, does not exist in 3.12.0, so the tag is `v3.12.1`), Eigen 3.4.0, `scipy-openblas32` 0.3.34.237.0, mpmath 1.3.0 (numpy 2.5.4, scipy 1.18.1 resolved by pip). Inside the image: `verify_gpu_free.sh --quick` passes in under 2 minutes (5 passed, 0 failed, 1 skipped, see below); with `docker run --gpus all` on an RTX 4070 SUPER (`ARCH=sm_89`, CUDA 12.9.1, GCC 13.3) `reproduce.sh build` takes 31 s and `reproduce.sh run gpu-tests` passes (test_global_path 3352 + 60 checks, multi-GPU 916 checks, test_ea 2299 checks, 0 failures); a live GPU run with `--fmad=false` of `tests/validation/dense_gpu_run.cu` on the 47 regenerated input files has CPU digests equal to the GPU digests on all 47 (the default FMA build differs on 41, as documented). The `.sif` built from `Apptainer.def` runs the same GPU-free verification with identical results. Not exercised: `apptainer --nv` (no GPU access from the nested container on WSL2), an A100 (`ARCH=sm_80`), and the GPU timings.

Two platform effects, found by this test, to be aware of: (1) the LAPACK DDRVEV-type generator and the rotation matrices (`kahanrot`, `triwrot`) call `log`/`cos`/`sin`/`exp` of the C library, which differ in the last bit between the UCRT of the Windows machine and glibc, so on Linux 13 of the 47 regenerated input files (all 7 LAPACK-type files and 6 rotation-matrix files) differ from the ones the GPU read, in 3% of their bytes for the smallest. The script fingerprints the inputs (`results/dense_validation/bit_identity/input_sha256.txt`), compares the GPU digests only for inputs that are bit-identical (34 named files on Linux), compares only the bitwise columns for the others (the bit identity of the port with the Fortran holds on every input: 441 of 441 and 252 of 252), and skips the backward/forward-error comparison, whose values depend on the inputs. (2) The multithreaded BLAS of numpy oversubscribes the cores in the analysis step; `verify_gpu_free.sh` now sets `OPENBLAS_NUM_THREADS=1` (without it that step ran for hours in the container).

### Item → command → raw data → runtime

`sh scripts/reproduce/reproduce.sh list` prints this table; the source is [`scripts/reproduce/items.tsv`](../scripts/reproduce/items.tsv). Items are named by their role; `results/MANIFEST.md` maps each figure and table to its script and raw log.

| Item (`run <id>`) | What it reproduces | Command | Raw data (committed) | Runtime |
|---|---|---|---|---|
| `verify-gpu-free` | bit identity, GPU digests, backward and forward error, EA outputs vs 50 digits | `sh scripts/reproduce/verify_gpu_free.sh --quick` | `results/dense_validation/`, `results/ea_rigor/truth_results.csv` | 2 min |
| `cpu-tests` | correctness table | `make -C tests LAPACK_REF_DIR=… test` | (log in `results/repro/`) | 3 min |
| `dense-validation` | dense-path numerics, Fortran-pipeline timing, DPR1 conditioning | `sh scripts/run_dense_validation.sh` | `results/dense_validation/` | 20 min |
| `bit-variants` | bit identity across compilers, flags, nvcc | `scripts/dense_bit_variants.sh`, `…_msvc.bat` | `results/dense_validation/bit_identity/` | 10 min |
| `gpu-tests` | GPU = CPU bit identity, global path, multi-GPU, EA | `sh scripts/run_gpu_benchmarks.sh $TAG tests` | `results/a100_full/raw/tests.txt` | 5 min |
| `rigor` | certificate: adversarial families, perturbations, cost | `sh scripts/run_gpu_benchmarks.sh $TAG rigor` | `results/a100_full/raw/test_ea_rigor_*`, `bench_ea_rigor_bit.*` | 10 min |
| `n80` | order-80 table, all solvers | `run_gpu_benchmarks.sh $TAG dense`; `reproduce.sh run cpu-bench`; Windows: `run_desktop_benchmarks.ps1 -Only dense` | `results/a100_sweep2/raw/n80_*_gpu.txt` (CPU rows: `results/a100_full/raw/`; desktop: `results/raw/`) | 20 min |
| `cpu-bench` | CPU order sweep and order-80 random rows | `reproduce.sh run cpu-bench` | `results/a100_full/raw/cpu_sweep.csv`, `cpu_random80.csv` | 40 min |
| `gpu-sweep` | order-sweep and batch-size figures | `run_gpu_benchmarks.sh $TAG sweep` | `results/a100_sweep2/raw/gpu_sweep_auto.txt` | 10 min |
| `ea-timing` | Ehrlich–Aberth timing and fallback figure | `run_gpu_benchmarks.sh $TAG ea` | `results/a100_sweep2/raw/ea_fma.csv`, `ea_nsweep.csv` | 15 min |
| `ea-truth` | EA and dense error against 50 digits | `python -I scripts/ea_truth.py results/raw/ea_dump results/ea_truth.csv --per-config 5` | `results/ea_truth.csv` | 2 min |
| (stage) | cost of `--fmad=false`; structured path in both builds | `run_gpu_benchmarks.sh $TAG fmacost` (cloud: `STAGES=fmacost_dense,fmacost_ea,fmacost_vf`); Windows: `run_desktop_benchmarks.ps1 -Only fmacost` | `results/a100_fma_cost/`, `results/fma_cost_desktop/` | 20 min (A100), 45 min (4070 S) |
| `hybrid` | multi-GPU and hybrid rows | `run_gpu_benchmarks.sh $TAG multigpu` | `results/a100_sweep2/raw/multigpu_hybrid.txt` | 10 min |
| `families` | power-system, combustion, secular, Tines | `reproduce.sh run families` (Windows: `scripts\families\run_families.ps1`) | `results/families/` | 1 h |
| `vf` | relocation matrices from public data, residue-scale table | `sh scripts/vf/run_all.sh` | `data/vf/`, `results/vf/` | 2 min |
| `timer` | timer validation | `run_gpu_benchmarks.sh $TAG timer` | `results/a100_full/raw/timer_check.txt` | 1 min |
| `figures` | figures (PDF in `docs/figures/`, PNG in `docs/img/`), LaTeX-formatted tables and number macros | `python scripts/figures/make_figures.py && python scripts/figures/derive_numbers.py` | the logs of the rows above; tables and numbers go to `results/derived/` (not committed) | 1 min |
| `a100-final` | A100 GPU rows with the final library (wave-aligned launch plan), profile, energy, families' GPU times | `SPOT=1 MODE=docker TAG=a100_sweep2 STAGES=tests,dense,sweep,storage,ea,multigpu,hp_hybrid2,pf_setup,pf_ncu,pf_anomaly,pf_anomaly2,pf_plan,pf_phase,pf_energy,tools,crossfield bash scripts/gcp_run.sh` | `results/a100_sweep2/` | 2.5 h |
| `a100-cloud` | earlier A100 rows (superseded) | `SPOT=1 bash scripts/gcp_run.sh` | `results/a100/` | 1.5 h |
| `cloud-full` | every timing and headline result on one cloud platform (A100 GPU stages, CPU rows on the VM's Xeon, VF / families / secular / Tines, bit identity, baselines; survey on a second VM) | `SPOT=1 MODE=docker TAG=a100_full STAGES=… bash scripts/gcp_run.sh` (see Route 3) | `results/a100_full/` | about 6.5 h on the A100 VM, 2.3 h survey VM |

### The multishift path

These are CPU-only. `LAPACK_REF_DIR` must be a build of the **3.12.1** tarball with `-ffp-contract=off` (Fortran and C), and `MATGEN_DIR` its `TESTING/MATGEN`.

| What | Command | Records | Runtime (i7-12700) |
|---|---|---|---|
| Routine tests | `make -C tests LAPACK_REF_DIR=… test` | `results/dlaqr0_desktop/gate1bc_cpu_tests.txt` | over 10 min |
| Bit identity with `DGEEV` up to order 458 | `sh results/dlaqr0_desktop/run_gate1bc.sh SCRATCH_DIR` | `results/dlaqr0_desktop/gate1bc_*` | 1 h |
| Timing, n = 80 to 400 | `results/dlaqr0_desktop/run_stage2b.ps1` (nothing else running) | `results/dlaqr0_desktop/stage2b*` | 1.5 h |
| The same checks on a cloud CPU (to order 129; timing at 80 and 128) | `SPOT=1 MAX_RUN=4h MACHINE=c3-standard-8 GPU=0 MODE=docker TAG=… STAGES=laqr0_time,laqr0_check bash scripts/gcp_run.sh` | `results/dlaqr0_c3/` | 1.5 h |

### Replication criteria

- **Correctness, bit identity and certificates: bitwise.** Counts of passing matrices, `info` codes, bit-equality columns, input-file digests, EA statuses and routes must equal the committed values exactly. Accuracy values (η, forward-error ratios, error against 50-digit references) must agree to 10⁻³ relative, since their last digits depend on the BLAS under `numpy`.
- **Timings: tolerance.** GPU kernel times within ±10% of the committed value *on the same GPU model*; CPU times within ±25% (the CPU timings of this repository vary by up to 40% under load, GPU timings by under 2% from run to run). Ratios (speedups, fallback shares) within ±15%. A timing on a different GPU model is a new measurement, not a replication. `reproduce.sh compare <id>` applies these tolerances where a fresh CSV can be compared with a committed one.
- **Inputs.** Dense validation, bit-identity digests and the Ehrlich–Aberth truth checks use stored or Fortran/Python-generated inputs and are reproducible across platforms. The C++ test generators of the GPU benchmarks draw with `std::normal_distribution`, which is implementation-defined: MSVC and libstdc++ produce statistically equivalent but different matrices from the same seed, so MSVC-built benchmark numbers (`results/raw`) are replicated statistically on Linux. The portable generator now used for the synthetic families gives identical bytes on both platforms. The VF dumps and the 446 bit-identity inputs were generated on the desktop and *shared* with the cloud machine (regenerating them on Linux changes the last bits: 3 to 17% of the bytes of the VF dumps differ), while the ANDES and Cantera matrices were regenerated on the cloud VM with the same seed (same counts and orders, different last bits). Every claim that crosses compilers rests on stored input files.

### Timer validation

All benchmarks time with `std::chrono::steady_clock` around the work and a `cudaDeviceSynchronize` (kernel-only rows keep the data resident; end-to-end rows include the transfers). `bench/timer_check.cu` validates that method against two independent references: a spin kernel that busy-waits a known duration on the GPU's own `%globaltimer`, timed by `steady_clock` + synchronize and by `cudaEvent`; and `system_clock` and a sleep for the host clock. On the A100 (cloud) the wall time equals the on-GPU duration within 0.2% at 10 ms and 0.03% at 200 ms, differs from the event time by under 0.03 ms, and an empty launch plus synchronize costs 8.9 µs; on the RTX 4070 SUPER the wall time equals it within 0.9% at 10 ms and 0.06% at 200 ms, differs from the event time by under 0.12 ms, and an empty launch plus synchronize costs 25 µs, so a timed region carries an overhead below 1% even for the fastest kernels on 1,000 matrices (a few ms) and below 0.1% for a batch of 14,400 (50 to 400 ms). The clock is monotonic with a 100 ns tick and agrees with `system_clock` to 2 µs over 300 ms. Logs: `results/a100_full/raw/timer_check.txt` (A100); `run_gpu_benchmarks.sh $TAG timer` repeats it on any GPU.

### Data and licences

The test matrices come from public data or from seeded generators: Fortran/LAPACK `MATGEN` types, Matrix Market NEP files, IEEE P370 test cases, a seeded synthetic multiport, ANDES power-system cases, GRI-Mech 3.0 Jacobians, and MPSolve's `secsolve` polynomials. Those under restrictive licences (ANDES and MPSolve are GPL-3.0, the VFIT3 example is non-commercial) are downloaded or generated by script, not redistributed; see [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md). No data of any third party's unpublished measurements are in the repository.

### Archive

`sh scripts/make_release.sh` builds the clean source archive for deposit (tracked files only; no build directories, logs or binaries; fixed timestamps; SHA-256 manifest inside); [`.zenodo.json`](../.zenodo.json) and [`codemeta.json`](../codemeta.json) describe it.
