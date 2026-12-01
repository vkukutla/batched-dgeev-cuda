#!/usr/bin/env bash
# Cloud stages of the host-interface job (launch plan before/after, transfer overlap, hybrid probe, order sweep, tests).
# Runs inside the repository's Docker image on the A100 VM (scripts/cloud/vm_stage.sh passes stage names hp_*):
#
#   SPOT=1 MODE=docker TAG=a100_host STAGES=hp_build,hp_tests,hp_plan,hp_overlap,hp_chunks,hp_hybrid,hp_sweep,hp_ctest bash scripts/gcp_run.sh
#
# hp_build   old-plan (bench/legacy/dgeev_eigvals_batched_oldplan.cu) and new-plan builds of prof_dense and test_launch_plan
# hp_tests   GPU tests of the library on this GPU, old and new plan digests compared
# hp_plan    time per matrix with the old and the new launch plan (n = 48..400, batches 1000 and 14,400), whole-wave sweep
# hp_overlap bench_overlap: single / device / pipelined depth 1,2,3 (requested sizes)
# hp_chunks  chunk and depth sweep to settle the defaults
# hp_cr      pipeline test and chunk_residents 1, 2, 4 sweep (after the chunk alignment fix)
# hp_hybrid  bench_hybrid_probe: GPU only, work stealing, static shares, probe; CPU thread counts
# hp_hybrid2 bench_hybrid_probe at n = 200 with all 14,400 matrices
# hp_sweep   tests/validation/order_sweep (CPU only)
# hp_ctest   cmake + ctest of the whole tree
set -uo pipefail
TAG=${1:?TAG}
ST=${2:?STAGE}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT" || exit 1
ARCH=${ARCH:-sm_80}
BIN=${BIN:-$ROOT/build/linux}
HB=$ROOT/build/hostapi
RAW=$ROOT/results/$TAG/raw
mkdir -p "$RAW" "$HB"
stamp() { echo "[$(date +%H:%M:%S)] $1" | tee -a "$RAW/progress.log"; }
INC="-I$ROOT/include -I$ROOT/tests/common -I$ROOT/tests/gpu -I$ROOT/cuda -I$ROOT/bench"
NVCC="nvcc -arch=$ARCH -std=c++17 -O2 $INC -Xcompiler -O2,-ffp-contract=off,-pthread"
OLD=$ROOT/bench/legacy/dgeev_eigvals_batched_oldplan.cu
NEW=$ROOT/cuda/dgeev_eigvals_batched.cu

st_build() {
  { nvidia-smi; nvidia-smi --query-gpu=name,clocks.max.sm,driver_version --format=csv; lscpu; nvcc --version | tail -2; g++ --version | head -1; uname -a; uptime; } > "$RAW/machine_hostapi.txt" 2>&1
  stamp "build old-plan and new-plan prof_dense and test_launch_plan"
  $NVCC --fmad=false -o "$HB/prof_dense_old" bench/profile/prof_dense.cu "$OLD" &
  $NVCC --fmad=false -o "$HB/prof_dense_new" bench/profile/prof_dense.cu "$NEW" &
  $NVCC --fmad=false -o "$HB/test_launch_plan_old" tests/gpu/test_launch_plan.cu "$OLD" &
  wait
  ls -l "$HB"
}

st_tests() {
  stamp "GPU tests"
  { "$BIN/test_launch_plan" | tail -n 3
    "$BIN/test_global_path" --forced | tail -n 2; "$BIN/test_global_path" --large | tail -n 2
    "$BIN/test_multigpu" --small | tail -n 2; "$BIN/test_ea" --quick | tail -n 2
    "$BIN/test_pipeline" | tail -n 3; "$BIN/test_hybrid_probe" | tail -n 3
    "$BIN/test_c_api" | tail -n 2; } 2>&1 | tee "$RAW/gpu_tests_hostapi.txt"
  stamp "bit identity of the old and the new launch plan (digests of the results at 13 orders/batches x 3 storage modes)"
  "$HB/test_launch_plan_old" --digest > "$RAW/launch_plan_digest_old.txt" 2>&1
  "$BIN/test_launch_plan" --digest > "$RAW/launch_plan_digest_new.txt" 2>&1
  if diff <(grep '^digest' "$RAW/launch_plan_digest_old.txt") <(grep '^digest' "$RAW/launch_plan_digest_new.txt") > "$RAW/launch_plan_digest_diff.txt"; then
    echo "digests IDENTICAL ($(grep -c '^digest' "$RAW/launch_plan_digest_new.txt") lines)" | tee -a "$RAW/gpu_tests_hostapi.txt"
  else echo "digests DIFFER" | tee -a "$RAW/gpu_tests_hostapi.txt"; fi
}

st_plan() {
  local C=$RAW/launch_plan_times.csv
  echo "tag,n,batch,storage,threads,resident_blocks,blocks_per_launch,launches,us_per_matrix" > "$C"
  stamp "launch plan: old and new, interleaved, 3 rounds"
  for round in 1 2 3; do
    for cfg in "48 14400" "64 14400" "80 14400" "100 14400" "111 1000" "111 14400" "128 1000" "128 14400" "200 1000" "200 14400" "400 1000" "400 14400"; do
      set -- $cfg
      reps=3; [ $1 -ge 400 ] && [ $2 -ge 14400 ] && reps=1
      for v in old new; do
        "$HB/prof_dense_$v" --n $1 --batch $2 --reps $reps --warmup 1 --csv "$C" --tag "r${round}_${v}_n$1_b$2" | tee -a "$RAW/launch_plan.txt"
      done
    done
  done
  stamp "whole-wave sweep with the new build (k waves per launch)"
  for n in 111 128 200 400; do
    b=14400; [ $n -ge 400 ] && b=1000
    W=$("$HB/prof_dense_new" --n $n --batch 64 --reps 1 --warmup 0 | sed -n 's/.*resident blocks \([0-9]*\) .*/\1/p' | head -1)
    for k in 1 2 3 4 6; do
      "$HB/prof_dense_new" --n $n --batch $b --bpl $((k*W)) --reps 3 --warmup 1 --csv "$RAW/launch_plan_waves.csv" --tag "waves_n${n}_k$k" | tee -a "$RAW/launch_plan_waves.txt"
    done
  done
}

st_overlap() {
  stamp "bench_overlap, requested sizes"
  "$BIN/bench_overlap" --n 32,80,128,200 --batches 1000,14400 --reps 7 --depths 1,2,3 --max-bytes 8e9 \
      --csv "$RAW/overlap.csv" 2>&1 | tee "$RAW/bench_overlap.txt"
}

st_chunks() {
  stamp "bench_overlap, chunk and depth sweep"
  for c in 0 250 500 1000 2000 4000; do
    "$BIN/bench_overlap" --n 32,80,128,200 --batches 14400 --reps 5 --depths 2,3,4 --chunk $c --rows pipe \
        --max-bytes 8e9 --csv "$RAW/overlap_chunk$c.csv" 2>&1 | tee -a "$RAW/bench_overlap_chunks.txt"
  done
}

# chunk_residents sweep with the aligned chunk size (second run, after the pipeline fix): chunk = k resident waves
st_cr() {
  stamp "pipeline test and chunk_residents sweep"
  "$BIN/test_pipeline" 2>&1 | tail -n 3 | tee "$RAW/test_pipeline_after_fix.txt"
  for cr in 1 2 4; do
    "$BIN/bench_overlap" --n 32,80,128,200 --batches 14400 --reps 5 --depths 2,3,4 --chunk-residents $cr --rows pipe         --max-bytes 8e9 --csv "$RAW/overlap_cr$cr.csv" 2>&1 | tee -a "$RAW/bench_overlap_cr.txt"
  done
}

# final overlap numbers with the defaults of the source tree (depth 3, chunk_residents 1): build the two programs, test, measure
st_final() {
  stamp "build test_pipeline and bench_overlap from the current sources"
  $NVCC --fmad=false -DGPU_TEST_EXPECT_BITS -o "$HB/test_pipeline" tests/gpu/test_pipeline.cu cuda/dgeev_eigvals_pipeline.cu "$NEW" &
  $NVCC --fmad=false -DBENCH_BITBUILD -o "$HB/bench_overlap" bench/bench_overlap.cu cuda/dgeev_eigvals_pipeline.cu "$NEW" &
  wait
  "$HB/test_pipeline" 2>&1 | tail -n 3 | tee "$RAW/test_pipeline_final.txt"
  "$HB/bench_overlap" --n 32,80,128,200 --batches 1000,14400 --reps 7 --depths 1,2,3 --max-bytes 8e9       --csv "$RAW/overlap.csv" 2>&1 | tee "$RAW/bench_overlap.txt"
}

st_hybrid() {
  stamp "bench_hybrid_probe"
  nproc | tee "$RAW/hybrid_nproc.txt"
  "$BIN/bench_hybrid_probe" --n 80,200 --batches 14400 --reps 7 --rest 4 --shares 0.02,0.05,0.1,0.2 --per-run \
      --csv "$RAW/hybrid_probe.csv" 2>&1 | tee "$RAW/bench_hybrid_probe.txt"
  for t in 1 4 10; do
    "$BIN/bench_hybrid_probe" --n 80 --batches 14400 --reps 5 --rest 4 --cpu-threads $t --rows gpu,dynamic,probe --per-run \
        --csv "$RAW/hybrid_probe_t$t.csv" 2>&1 | tee -a "$RAW/bench_hybrid_probe_threads.txt"
  done
}

# n = 200 with the full 14,400 matrices (the first run was cut to 10,066 matrices by the 3 GiB default of --max-bytes)
st_hybrid2() {
  stamp "bench_hybrid_probe, n = 200, 14,400 matrices (--max-bytes 8e9)"
  "$BIN/bench_hybrid_probe" --n 200 --batches 14400 --reps 7 --rest 4 --shares 0.02,0.05,0.1,0.2 --per-run --max-bytes 8e9       --csv "$RAW/hybrid_probe_n200_full.csv" 2>&1 | tee "$RAW/bench_hybrid_probe_n200_full.txt"
}

st_sweep() {
  stamp "order sweep"
  make -C tests/validation LAPACK_REF_DIR="$LAPACK_REF_DIR" MATGEN_DIR="${MATGEN_DIR:-}" build/order_sweep 2>&1 | tail -2
  mkdir -p "$ROOT/results/$TAG/dense_validation"
  tests/validation/build/order_sweep --out "$ROOT/results/$TAG/dense_validation/order_sweep_full" 2>&1 | tee "$RAW/order_sweep.stdout" | tail -5
}

st_ctest() {
  stamp "cmake + ctest"
  command -v cmake >/dev/null || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cmake ninja-build; } >/dev/null 2>&1
  cmake -S . -B build/cmake -G Ninja -DCMAKE_CUDA_ARCHITECTURES=80 -DLAPACK_CPP_BIT_IDENTICAL=ON > "$RAW/cmake_configure.txt" 2>&1 || { tail -20 "$RAW/cmake_configure.txt"; return 1; }
  cmake --build build/cmake > "$RAW/cmake_build.txt" 2>&1 || { tail -20 "$RAW/cmake_build.txt"; return 1; }
  (cd build/cmake && ctest --output-on-failure) 2>&1 | tee "$RAW/ctest.txt" | tail -25
}

stamp "stage $ST"
"st_${ST#hp_}"
echo "stage $ST exit $?"
