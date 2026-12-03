# Building

[← README](../README.md#quick-start)

You need a C++17 compiler and, for the GPU code, the CUDA toolkit (developed with CUDA 13.4 on an sm_89 GPU on Windows; the headline results use CUDA 12.9.1 with GCC 13.3 on Linux in the Docker image, on an A100). The CPU library is header-only.

## CMake

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build -j
ctest --test-dir build --output-on-failure
```

| Option | Default | Meaning |
|---|---|---|
| `BUILD_CUDA` | `ON` | the CUDA library `lapack_cpp_cuda`, GPU tests and benchmarks |
| `LAPACK_CPP_BIT_IDENTICAL` | `ON` | no FMA contraction (`--fmad=false`, `-ffp-contract=off` or `/fp:strict`), so GPU = CPU = reference LAPACK bit for bit; the bit-identical build takes 22% longer than `OFF` on the RTX 4070 SUPER and 4% longer on the A100 at order 80 (up to 25% and 18% at other orders; on the A100 it is faster at order 32). Keep `ON` for agreement in bits with the CPU and LAPACK; `OFF` is enough when only backward stability matters |
| `CMAKE_CUDA_ARCHITECTURES` | `80;86;89;90` | your GPU's architecture, or `native` |
| `BUILD_PYTHON_BINDING` | `OFF` | the shared library `lapack_cpp_c` for `python/batched_dgeev.py` |
| `LAPACK_REF_DIR` | | a reference LAPACK 3.12.1 build (`lib/liblapack.a`, `lib/libblas.a`) for the CPU tests and the reference rows of the CPU benchmark; must be built with gfortran and `-ffp-contract=off` |
| `OPENBLAS_DIR`, `EIGEN_DIR` | | for the OpenBLAS and Eigen rows of `bench_cpu` |

## The flags that bit identity needs

Results are bit-identical to LAPACK when every a·b + c is rounded twice, as in the Fortran reference, and nothing else rewrites the arithmetic. The CMake option sets these; set them yourself if you build otherwise:

| Compiler | Required | Never |
|---|---|---|
| GCC (host code) | `-ffp-contract=off` (GCC contracts by default on FMA-capable targets, and always on aarch64) | `-ffast-math`, `-Ofast`, `-ffp-contract=fast` |
| MSVC | `/fp:strict`, or `/fp:precise` without `/arch:AVX2` | `/fp:fast`, `/fp:contract` |
| nvcc (device code) | `--fmad=false`, `-prec-div=true`, `-prec-sqrt=true` (the defaults) | `--use_fast_math`, `-ftz=true` |

Tested bit-identical (2,542 matrices, orders 3 to 200): GCC 16.2 at `-O0` to `-O3` and `-Os`, with and without `-march=native` (contraction off); GCC 13.3 on the cloud Xeon (all `-ffp-contract=off` variants identical, the two negative controls different); MSVC 19.44 with `/fp:strict`, `/fp:precise`, `/Od`, `/arch:AVX2`; Clang 22.1.8 on the desktop (`-ffp-contract=off` at `-O0` to `-O3` and `-Os`, and at `-O3` also with `-march=native`; also the default flags without `-march`, where there is no FMA to contract; all identical on the 2,542 matrices); nvcc 13.4 with `--fmad=false` on an sm_89 GPU and nvcc 12.9 with `--fmad=false` on the A100 (sm_80). The digest of the GCC 13.3 build on the Xeon, of the A100 `--fmad=false` build and the desktop's committed 4070 SUPER digest are equal on the 446 shared input files (`328555bd37945c8b`); the FMA builds of the two GPUs agree with each other (`4f564a2dda4dc903`). The negative controls (GCC `-ffp-contract=fast`, `-ffast-math`, MSVC `/fp:contract` and `/fp:fast`, nvcc's default `--fmad=true`) differ, as they must. Clang's default `-ffp-contract=on` with `-march=native`, `-ffp-contract=fast` and `-ffast-math` change the bits, as they must. **Untested:** aarch64, Intel compilers, Clang on the cloud platform, GPUs other than sm_80 and sm_89; the MSVC variants were run on the desktop only. The records are `results/dense_validation/bit_identity/SUMMARY.txt` and `results/a100_full/dense_validation/bit_identity/`; the Clang record is `results/clang_bitid/variants.txt`.

The CMake build has been run on Windows with MSVC as the CUDA host compiler and with MinGW-w64 for the CPU-only targets. On Linux, `sh scripts/build_linux.sh [sm_80]` builds the GPU benchmarks and tests with nvcc and g++ (used with CUDA 12.9.1 and GCC 13.3 on Ubuntu 24.04 inside the Docker image for the cloud results); the Linux CMake build has not been tried.

## Windows and Linux scripts

**MKL rows.** `pip install mkl mkl-include`, then `make -C bench MKL_DIR=<venv>/lib build/bench_cpu_mkl` (Linux) or `mingw32-make -C bench MKL_DIR=<venv>/Library/bin build/bench_cpu_mkl.exe` (Windows; put that directory on `PATH` to run it).

**Windows scripts** (these produced the desktop numbers): `scripts\build.ps1 <target>` builds the CUDA programs with nvcc and MSVC (targets `bit`, `fma`, `global`, `multigpu`, `pipeline`, `hybrid`, `test_ea`, `bench`, `benchbit`, `bench_ea`, `families`, `timer`, `examples`, `cpuref`, `all`), `scripts\build_ea_rigor.ps1` the certificate tests, and `scripts/build_mingw.sh tests|bench` the CPU tests and the CPU benchmark with MinGW.

## Without a build system

The examples compile directly:

```sh
g++  -std=c++17 -O2 -ffp-contract=off -pthread -Iinclude examples/example_cpu.cpp -o example_cpu
nvcc -std=c++17 -O2 -arch=sm_80 --fmad=false -Iinclude -Icuda examples/example_gpu.cu cuda/dgeev_eigvals_batched.cu -o example_gpu
nvcc -std=c++17 -O2 -arch=sm_80 --fmad=false -Iinclude -Icuda examples/example_ea.cu cuda/dpr1_eigvals_driver.cu \
     cuda/dpr1_eigvals_ea.cu cuda/dgeev_eigvals_batched.cu -o example_ea
```
