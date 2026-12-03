#!/bin/sh
# Linux build of the GPU benchmarks and GPU tests with nvcc + g++ (the counterpart of scripts\build.ps1).
#
#   sh scripts/build_linux.sh [ARCH] [OUT]      ARCH defaults to sm_80 (A100), OUT to build/linux
#
# Host flags: -ffp-contract=off, so g++ never contracts a*b+c into an FMA and the host CPU core
# equals the Windows and MinGW builds bit for bit. The Dockerfile at the repository root provides the pinned toolchain.
set -eu
ARCH=${1:-sm_80}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${2:-$ROOT/build/linux}
mkdir -p "$OUT"
INC="-I$ROOT/include -I$ROOT/tests/common -I$ROOT/tests/gpu -I$ROOT/cuda -I$ROOT/bench"
NVCC="nvcc -arch=$ARCH -std=c++17 -O2 $INC -Xcompiler -O2,-ffp-contract=off,-pthread"
KERN="$ROOT/cuda/dgeev_eigvals_batched.cu"
MULTI="$ROOT/cuda/dgeev_eigvals_multigpu.cu"
PIPE="$ROOT/cuda/dgeev_eigvals_pipeline.cu"
EA="$ROOT/cuda/dpr1_eigvals_ea.cu $ROOT/cuda/dpr1_eigvals_driver.cu"

run() { echo "$@"; "$@"; }

run $NVCC -o "$OUT/bench_gpu_eigvals" "$ROOT/bench/bench_gpu_eigvals.cu" "$KERN" -lcusolver &
run $NVCC --fmad=false -DBENCH_BITBUILD -o "$OUT/bench_gpu_eigvals_bit" "$ROOT/bench/bench_gpu_eigvals.cu" "$KERN" -lcusolver &
run $NVCC -o "$OUT/bench_ea" "$ROOT/bench/bench_ea.cu" $EA "$KERN" &
run $NVCC --fmad=false -DBENCH_BITBUILD -o "$OUT/bench_ea_bit" "$ROOT/bench/bench_ea.cu" $EA "$KERN" &
wait
run $NVCC --fmad=false -o "$OUT/bench_multigpu" "$ROOT/bench/bench_multigpu.cu" "$MULTI" "$KERN" &
run $NVCC --fmad=false -o "$OUT/test_multigpu" "$ROOT/tests/gpu/test_multigpu.cu" "$MULTI" "$KERN" &
run $NVCC --fmad=false -DGPU_TEST_EXPECT_BITS -o "$OUT/test_pipeline" "$ROOT/tests/gpu/test_pipeline.cu" "$PIPE" "$KERN" &
run $NVCC --fmad=false -DGPU_TEST_EXPECT_BITS -o "$OUT/test_hybrid_probe" "$ROOT/tests/gpu/test_hybrid_probe.cu" "$MULTI" "$KERN" &
run $NVCC --fmad=false -DBENCH_BITBUILD -o "$OUT/bench_overlap" "$ROOT/bench/bench_overlap.cu" "$PIPE" "$KERN" &
run $NVCC --fmad=false -DBENCH_BITBUILD -o "$OUT/bench_hybrid_probe" "$ROOT/bench/bench_hybrid_probe.cu" "$MULTI" "$KERN" &
run $NVCC --fmad=false -o "$OUT/test_launch_plan" "$ROOT/tests/gpu/test_launch_plan.cu" "$KERN" &
run $NVCC --fmad=false -o "$OUT/test_global_path" "$ROOT/tests/gpu/test_global_path.cu" "$KERN" &
run $NVCC --fmad=false -o "$OUT/test_ea" "$ROOT/tests/gpu/test_ea.cu" $EA "$KERN" &
run $NVCC --fmad=false -o "$OUT/test_rounding_selftest" "$ROOT/tests/gpu/test_rounding_selftest.cu" "$ROOT/cuda/dpr1_eigvals_ea.cu" &
run $NVCC --fmad=false -o "$OUT/test_ea_rigor" "$ROOT/tests/gpu/test_ea_rigor.cu" $EA "$KERN" &
wait
# benchmarks added in the second round of experiments, the unit/C-binding tests and the timer validation
run $NVCC --fmad=false -DBENCH_BITBUILD -o "$OUT/bench_ea_rigor" "$ROOT/bench/bench_ea_rigor.cu" "$ROOT/bench/legacy/dpr1_eigvals_ea_legacy.cu" $EA "$KERN" &
run $NVCC --fmad=false -DBENCH_BITBUILD -o "$OUT/bench_families_bit" "$ROOT/bench/bench_families.cu" $EA "$KERN" &
run $NVCC -o "$OUT/bench_families" "$ROOT/bench/bench_families.cu" $EA "$KERN" &
run $NVCC -o "$OUT/timer_check" "$ROOT/bench/timer_check.cu" &
# C binding: the C files are compiled by the host C compiler (cc), linked by nvcc
for c in tests/c/test_c_api examples/example_c; do
  run cc -O2 -I"$ROOT/cuda" -c "$ROOT/$c.c" -o "$OUT/$(basename $c).o"
  run $NVCC --fmad=false -o "$OUT/$(basename $c)" "$OUT/$(basename $c).o" "$ROOT/cuda/lapack_cpp_c.cu" $EA "$PIPE" "$KERN" &
done
wait
# EA / dense / driver evaluation on the VF relocation matrices (FMA = timing build, bit = --fmad=false with the CPU EA code)
run $NVCC -o "$OUT/bench_ea_eval" "$ROOT/bench/bench_ea_eval.cu" $EA "$MULTI" "$KERN" &
run $NVCC --fmad=false -DBENCH_BITBUILD -o "$OUT/bench_ea_eval_bit" "$ROOT/bench/bench_ea_eval.cu" $EA "$MULTI" "$KERN" &
# dense validation runner on stored inputs (bit identity GPU = CPU): --fmad=false and the default FMA build
run $NVCC --fmad=false -I"$ROOT/tests/validation" -o "$OUT/dense_gpu_run_bit" "$ROOT/tests/validation/dense_gpu_run.cu" "$KERN" &
run $NVCC -I"$ROOT/tests/validation" -o "$OUT/dense_gpu_run_fma" "$ROOT/tests/validation/dense_gpu_run.cu" "$KERN" &
wait
for f in bench_gpu_eigvals bench_gpu_eigvals_bit bench_ea bench_ea_bit bench_multigpu test_multigpu test_pipeline test_hybrid_probe bench_overlap bench_hybrid_probe test_global_path test_launch_plan test_ea test_rounding_selftest test_ea_rigor bench_ea_rigor bench_families bench_families_bit bench_ea_eval bench_ea_eval_bit dense_gpu_run_bit dense_gpu_run_fma timer_check test_c_api example_c; do
  test -x "$OUT/$f" || { echo "missing $OUT/$f"; exit 1; }
done
echo "built in $OUT"
