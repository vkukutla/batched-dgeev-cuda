#!/usr/bin/env bash
# CPU-side and data stages of the cloud run (Linux counterparts of the Windows scripts run_desktop_benchmarks.ps1,
# run_ea_eval.ps1, run_secular.ps1, run_survey.ps1, families/run_families.ps1, run_dense_validation.sh). Called by
# scripts/run_gpu_benchmarks.sh for the stages named below; also usable by hand:
#
#   bash scripts/cloud/stages.sh TAG STAGE
#
# STAGE: tools  build the CPU-side programs (bench_cpu, cpu_ref_bench, tests/validation, families_ref, survey)
#        n80cpu    order-80 table, CPU rows (cpu_ref_bench on the dump of the GPU benchmark, 1 thread / all threads, burst / sustained)
#        cpu       order sweep and order-80 random matrices: ours, reference LAPACK, OpenBLAS, Eigen; 1 thread and all threads
#        cpuscale  thread-count scaling at n = 80 (ours, reference, OpenBLAS)
#        gpubit    GPU correctness tests (bit-identity with the CPU core, global path, certificate suite) on this GPU / CUDA toolkit; no timings
#        laqr0_full  multishift gate sweep against DGEEV, orders 2..458, on Linux
#        manycore  many-core CPU baseline: thread scaling 1 .. nproc at n = 16, 80, 200, 400 (ours, reference LAPACK, OpenBLAS, oneMKL)
#        mcdiag, mcdiag_nb0  where the threads of the many-core runs sit (busy CPUs per NUMA node and core), with the kernel as it is
#                  and with kernel.numa_balancing=0 (set on the host by vm_stage.sh); n = 80 and 400; ours, reference, oneMKL
#        mcdiag1p, mcdiag1p_nb0  the manycore runs at n = 16 and 80 as they were made (one process), with the placement sampler
#        cpupipe   OpenBLAS DGEEV and OpenBLAS DGEBAL+DGEHRD+DLAHQR next to the port (1 thread and all threads)
#        dvbase    same-algorithm Fortran baseline (DGEBAL, DGEHD2, DLAHQR) and reference DGEEV, 1 thread, and one copy per core / per thread
#        cputests  tests/Makefile: the C++ core against reference LAPACK
#        vfdata    fetch the public data and capture the VF relocation matrices on this machine; compare with the shared dumps
#        eaeval    EA / dense / driver on the VF relocation matrices (bench_ea_eval, FMA and bit builds)
#        evfam     synthetic families (bench_ea_eval)
#        crossfield  ANDES power-system and Cantera combustion families: generation, reference, bench_families, backward error
#        secular   MPSolve secsolve set (MPSolve built here), EA with three sweep budgets, CPU build of EA
#        tines     Sandia Tines (Kokkos 3.7.02, OpenMP) on the cross-field families
#        survey    convergence survey of the dense path (4 million matrices)
#        dvgpu     bit identity: dense_digest (GCC) and dense_gpu_run (--fmad=false and FMA) on the stored Windows inputs
#        scatter   DPR1 conditioning scatter and the 50-digit truth of the EA dump of this run
#        laqr0_time   multishift port (ours_laqr0) next to ours, reference, OpenBLAS (dgeev and dlahqr path) and Eigen,
#                     n = 80 and 128, dpr1_log4_jitter and random, 1 thread (pinned to CPU 0) and all threads
#        laqr0_check  CPU unit tests and the multishift gate sweep (port DLAQR0 path vs DGEEV, bit for bit)
#
# Environment (preset in the Docker image): LAPACK_REF_DIR, MATGEN_DIR, EIGEN_DIR, OPENBLAS_DIR; BIN (GPU binaries, default build/linux);
# SHARED_INPUTS (directory with mat/ named/ famin/ of the Windows run, default $ROOT/data/shared_inputs).
set -uo pipefail
TAG=${1:?TAG}
ST=${2:?STAGE}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT" || exit 1
BIN=${BIN:-$ROOT/build/linux}
R=$ROOT/results/$TAG
RAW=$R/raw
W=${WORK:-$ROOT/build/cloud}
SHARED=${SHARED_INPUTS:-$ROOT/data/shared_inputs}
NP=$(nproc)
PY=${PYTHON:-python3}
mkdir -p "$RAW" "$W" "$R/ea_eval" "$R/families" "$R/secular" "$R/survey" "$R/dense_validation" "$R/vf"
stamp() { echo "[$(date +%H:%M:%S)] $1" | tee -a "$RAW/progress.log"; }
export OPENBLAS_NUM_THREADS=1

need_ref() { [ -f "${LAPACK_REF_DIR:-/nonexistent}/lib/liblapack.a" ] || { echo "LAPACK_REF_DIR not set or empty"; exit 3; }; }

st_tools() {
  need_ref
  make -C bench LAPACK_REF_DIR="$LAPACK_REF_DIR" OPENBLAS_DIR="${OPENBLAS_DIR:-}" EIGEN_DIR="${EIGEN_DIR:-}" all || exit 1
  make -C tests/validation LAPACK_REF_DIR="$LAPACK_REF_DIR" MATGEN_DIR="$MATGEN_DIR" all || exit 1
  g++ -std=c++17 -O2 -ffp-contract=off -pthread -Iinclude -Itests/common -Ibench bench/families_ref.cpp \
      "$LAPACK_REF_DIR/lib/liblapack.a" "$LAPACK_REF_DIR/lib/libblas.a" -lgfortran -o "$W/families_ref" || exit 1
  g++ -std=c++17 -O2 -ffp-contract=off -pthread -Iinclude -Itests/common -Ibench tests/validation/convergence_survey.cpp \
      "$LAPACK_REF_DIR/lib/liblapack.a" "$LAPACK_REF_DIR/lib/libblas.a" -lgfortran -o "$W/convergence_survey" || exit 1
}

st_n80cpu() {
  for gen in dpr1 random; do
    stamp "n80 CPU rows, $gen (bit build with GCC CPU rows, then cpu_ref_bench on the same matrices)"
    "$BIN/bench_gpu_eigvals_bit" --n 80 --batch 14400 --gen $gen --reps 5 --sustained-secs 30 --dump "$W/n80_$gen.bin" 2>&1 \
        | tee "$RAW/n80_${gen}_bitbuild_gcc_cpu.txt"
    bench/build/cpu_ref_bench "$W/n80_$gen.bin" --reps 5 --sustained-secs 30 2>&1 | tee "$RAW/n80_${gen}_gcc_cpu.txt"
  done
}

st_cpu() {
  stamp "CPU N sweep: ours, reference LAPACK, OpenBLAS, Eigen; 1 thread and all threads"
  rm -f "$RAW/cpu_sweep.csv" "$RAW/cpu_random80.csv"
  bench/build/bench_cpu --ns 16,32,48,64,80,128,200,400 --flop-batch --gen dpr1_lin_s1_d1 --impl ours,ref,openblas,eigen \
      --threads 1,0 --csv "$RAW/cpu_sweep.csv" 2>&1 | tee "$RAW/cpu_sweep.txt"
  stamp "CPU N=80 random matrices"
  bench/build/bench_cpu --n 80 --batch 14400 --gen random --impl ours,ref,openblas,eigen --threads 1,0 \
      --csv "$RAW/cpu_random80.csv" 2>&1 | tee "$RAW/cpu_random80.txt"
}

st_cpuscale() {
  stamp "CPU thread scaling at n = 80"
  rm -f "$RAW/cpu_scaling.csv"
  local thr="1,2,3,4,6,8,10,$NP"
  bench/build/bench_cpu --n 80 --batch 14400 --gen dpr1_lin_s1_d1 --impl ours,ref,openblas --threads "$thr" \
      --csv "$RAW/cpu_scaling.csv" 2>&1 | tee "$RAW/cpu_scaling.txt"
}

st_manycore() {
  need_ref
  make -C bench LAPACK_REF_DIR="$LAPACK_REF_DIR" OPENBLAS_DIR="${OPENBLAS_DIR:-}" EIGEN_DIR="${EIGEN_DIR:-}" all || exit 1
  pip install -q mkl mkl-include 2>&1 | tail -2
  pip list 2>/dev/null | grep -i -E "^(mkl|intel-openmp|tbb|onemkl)" | tee "$RAW/mkl_pip_versions.txt"
  make -C bench MKL_DIR="${MKL_DIR:-/opt/venv/lib}" EIGEN_DIR="${EIGEN_DIR:-}" build/bench_cpu_mkl || exit 1
  { lscpu; echo; uptime; numactl --hardware 2>/dev/null; echo; uname -r
    echo "kernel.numa_balancing = $(cat /proc/sys/kernel/numa_balancing 2>/dev/null || echo unreadable)"; } > "$RAW/manycore_machine.txt"
  local thr="" t nb n b
  for t in 1 4 8 16 32 64 96 128 192 256; do [ "$t" -le "$NP" ] && thr="$thr,$t"; done
  thr="${thr#,}"; [ "${thr##*,}" = "$NP" ] || thr="$thr,$NP"
  # batch per order: enough matrices to keep every thread busy at the largest thread count (the constant-work batch of the
  # 12-thread sweep has only 115 matrices at n = 400)
  nb="16:400000 80:14400 200:4096 400:1024"
  rm -f "$RAW"/manycore*.csv "$RAW"/manycore.txt "$RAW"/manycore_mkl.txt
  stamp "many-core scaling (threads $thr; order:batch $nb)"
  for n in $nb; do
    b=${n#*:}; n=${n%%:*}
    bench/build/bench_cpu --n "$n" --batch "$b" --gen dpr1_lin_s1_d1 --impl ours,ref,openblas --threads "$thr" --reps 3         --csv "$RAW/manycore.csv" 2>&1 | tee -a "$RAW/manycore.txt"
    MKL_NUM_THREADS=1 MKL_THREADING_LAYER=SEQUENTIAL bench/build/bench_cpu_mkl --n "$n" --batch "$b" --gen dpr1_lin_s1_d1         --impl ours,mkl --threads "$thr" --reps 3 --csv "$RAW/manycore_mkl.csv" 2>&1 | tee -a "$RAW/manycore_mkl.txt"
  done
  stamp "many-core, N = 80 random matrices"
  bench/build/bench_cpu --n 80 --batch 14400 --gen random --impl ours,ref,openblas --threads "$thr" --reps 3       --csv "$RAW/manycore_random80.csv" 2>&1 | tee "$RAW/manycore_random80.txt"
  MKL_NUM_THREADS=1 MKL_THREADING_LAYER=SEQUENTIAL bench/build/bench_cpu_mkl --n 80 --batch 14400 --gen random --impl ours,mkl       --threads "$thr" --reps 3 --csv "$RAW/manycore_random80_mkl.csv" 2>&1 | tee "$RAW/manycore_random80_mkl.txt"
}

st_mcdiag() {
  # Why does the many-core scaling flatten at 32 threads (one socket's cores)? Each run is sampled for where its threads sit
  # (scripts/cloud/cpu_placement_sampler.py: busy CPUs per NUMA node, cores with both sibling threads busy, steal time).
  # mcdiag runs with the kernel as it is; mcdiag_nb0 is the same after scripts/cloud/vm_stage.sh has set kernel.numa_balancing=0
  # on the host (worker threads inherit the preferred node of the main thread only with automatic NUMA balancing on).
  local sfx="${1:-}" o thr="" t nb n b impl sp
  o="$RAW/mcdiag$sfx"
  need_ref
  make -C bench LAPACK_REF_DIR="$LAPACK_REF_DIR" OPENBLAS_DIR="${OPENBLAS_DIR:-}" EIGEN_DIR="${EIGEN_DIR:-}" all || exit 1
  pip install -q mkl mkl-include 2>&1 | tail -2
  make -C bench MKL_DIR="${MKL_DIR:-/opt/venv/lib}" EIGEN_DIR="${EIGEN_DIR:-}" build/bench_cpu_mkl || exit 1
  { uname -r; echo "kernel.numa_balancing = $(cat /proc/sys/kernel/numa_balancing 2>/dev/null || echo unreadable)"
    for f in /sys/devices/system/node/node*/distance /sys/devices/system/node/node*/cpulist; do echo "$f: $(cat "$f")"; done
    echo "thread siblings of cpu0: $(cat /sys/devices/system/cpu/cpu0/topology/thread_siblings_list)"
    echo "transparent_hugepage: $(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null)"
    echo; lscpu; echo; uptime; } > "${o}_machine.txt" 2>&1
  for t in 16 32 64 96 128 192 256; do [ "$t" -le "$NP" ] && thr="$thr $t"; done
  nb="80:14400:10 400:1024:3"   # order:batch:reps; the reps make the timed part last long enough to sample
  rm -f "$o.csv" "$o.txt" "${o}_placement.csv"
  stamp "many-core placement diagnosis$sfx (numa_balancing=$(cat /proc/sys/kernel/numa_balancing 2>/dev/null); threads$thr)"
  for n in $nb; do
    b=${n#*:}; local reps=${b#*:}; b=${b%%:*}; n=${n%%:*}
    for impl in ours ref mkl; do
      for t in $thr; do
        "$PY" scripts/cloud/cpu_placement_sampler.py --out "${o}_placement.csv" --label "$n,$impl,$t" & sp=$!
        if [ "$impl" = mkl ]; then
          MKL_NUM_THREADS=1 MKL_THREADING_LAYER=SEQUENTIAL bench/build/bench_cpu_mkl --n "$n" --batch "$b" --gen dpr1_lin_s1_d1 \
              --impl mkl --threads "$t" --reps "$reps" --csv "$o.csv" 2>&1 | tee -a "$o.txt"
        else
          bench/build/bench_cpu --n "$n" --batch "$b" --gen dpr1_lin_s1_d1 --impl "$impl" --threads "$t" --reps "$reps" \
              --csv "$o.csv" 2>&1 | tee -a "$o.txt"
        fi
        kill "$sp" 2>/dev/null; wait "$sp" 2>/dev/null
      done
    done
  done
  "$PY" scripts/cloud/cpu_placement_sampler.py --summarize "${o}_placement.csv" | tee "${o}_placement_summary.txt"
}
st_mcdiag_nb0() { st_mcdiag _nb0; }

st_mcdiag1p() {
  # The many-core runs of st_manycore exactly as they were made (one process for all thread counts and solvers, so the main thread
  # is old when the large thread counts run), n = 16 and 80, with the placement sampler beside them. Every output line carries
  # its Unix time, to match the samples to the (solver, threads) row that was running. mcdiag1p_nb0: kernel.numa_balancing=0.
  local sfx="${1:-}" o thr="" t nb n b sp
  o="$RAW/mcdiag1p$sfx"
  need_ref
  make -C bench LAPACK_REF_DIR="$LAPACK_REF_DIR" OPENBLAS_DIR="${OPENBLAS_DIR:-}" EIGEN_DIR="${EIGEN_DIR:-}" all || exit 1
  { uname -r; echo "kernel.numa_balancing = $(cat /proc/sys/kernel/numa_balancing 2>/dev/null || echo unreadable)"; uptime; } > "${o}_machine.txt" 2>&1
  for t in 1 4 8 16 32 64 96 128 192 256; do [ "$t" -le "$NP" ] && thr="$thr,$t"; done
  thr="${thr#,}"; [ "${thr##*,}" = "$NP" ] || thr="$thr,$NP"
  nb="16:400000 80:14400"
  rm -f "$o.csv" "$o.txt" "${o}_placement.csv"
  stamp "many-core placement diagnosis, one process$sfx (numa_balancing=$(cat /proc/sys/kernel/numa_balancing 2>/dev/null); threads $thr)"
  for n in $nb; do
    b=${n#*:}; n=${n%%:*}
    "$PY" scripts/cloud/cpu_placement_sampler.py --out "${o}_placement.csv" --label "$n,all,all" --interval 0.25 & sp=$!
    stdbuf -oL bench/build/bench_cpu --n "$n" --batch "$b" --gen dpr1_lin_s1_d1 --impl ours,ref,openblas --threads "$thr" --reps 3 --csv "$o.csv" 2>&1 \
        | while IFS= read -r line; do echo "$(date +%s.%N) $line"; done | tee -a "$o.txt"
    kill "$sp" 2>/dev/null; wait "$sp" 2>/dev/null
  done
}
st_mcdiag1p_nb0() { st_mcdiag1p _nb0; }

st_gpubit() {
  # GPU correctness tests on this GPU and CUDA toolkit: the kernel against the CPU core bit for bit (default pool, as the desktop log
  # gpu_vs_cpu_bit.txt), both storage paths, and the certificate suite with 64 sweeps. No timings.
  local ARCH=${ARCH:-sm_80} INC="-Iinclude -Itests/common -Itests/gpu -Icuda -Ibench" o="$RAW" X
  X="nvcc -arch=$ARCH -std=c++17 -O2 $INC -Xcompiler -O2,-ffp-contract=off,-pthread --fmad=false"
  { nvcc --version | tail -2; nvidia-smi -L; nvidia-smi --query-gpu=driver_version,name,compute_cap --format=csv; gcc --version | head -1; } > "$o/gpubit_env.txt" 2>&1
  $X -DGPU_TEST_EXPECT_BITS -o "$W/test_gpu_vs_cpu_bit" tests/gpu/test_gpu_vs_cpu.cu cuda/dgeev_eigvals_batched.cu || exit 1
  $X -o "$W/test_global_path" tests/gpu/test_global_path.cu cuda/dgeev_eigvals_batched.cu || exit 1
  $X -o "$W/test_ea_rigor" tests/gpu/test_ea_rigor.cu cuda/dpr1_eigvals_ea.cu cuda/dpr1_eigvals_driver.cu cuda/dgeev_eigvals_batched.cu || exit 1
  $X -o "$W/test_rounding_selftest" tests/gpu/test_rounding_selftest.cu cuda/dpr1_eigvals_ea.cu || exit 1
  $X -DLAPACK_CPP_TEST_REFLECTOR -o "$W/test_reflector_fast" tests/gpu/test_reflector_fast.cu cuda/dgeev_eigvals_batched.cu || exit 1
  local rc=0
  stamp "rounding self-test and reflector fast path"
  "$W/test_rounding_selftest" > "$o/rounding_selftest.txt" 2>&1 || rc=1; tail -n 1 "$o/rounding_selftest.txt"
  "$W/test_reflector_fast" > "$o/reflector_fast.txt" 2>&1 || rc=1; tail -n 1 "$o/reflector_fast.txt"
  stamp "certificate suite, sweep budgets 8 and 32"
  # the run with 8 sweeps fails two thresholds of the suite that assume a larger budget: logged, not counted
  "$W/test_ea_rigor" --max-sweeps 8 > "$o/ea_rigor_sweeps8.txt" 2>&1 || true; tail -n 1 "$o/ea_rigor_sweeps8.txt"
  "$W/test_ea_rigor" --max-sweeps 32 > "$o/ea_rigor_sweeps32.txt" 2>&1 || rc=1; tail -n 1 "$o/ea_rigor_sweeps32.txt"
  stamp "GPU vs CPU core, bit-identical (default pool)"
  "$W/test_gpu_vs_cpu_bit" > "$o/gpu_vs_cpu_bit.txt" 2>&1 || rc=1; tail -n 3 "$o/gpu_vs_cpu_bit.txt"
  stamp "global-memory path"
  "$W/test_global_path" --forced --large > "$o/global_path_forced_large.txt" 2>&1 || rc=1; tail -n 2 "$o/global_path_forced_large.txt"
  stamp "certificate suite, 64 sweeps and default budget"
  "$W/test_ea_rigor" --max-sweeps 64 > "$o/ea_rigor_sweeps64.txt" 2>&1 || rc=1; tail -n 1 "$o/ea_rigor_sweeps64.txt"
  "$W/test_ea_rigor" > "$o/ea_rigor_default.txt" 2>&1 || rc=1; tail -n 1 "$o/ea_rigor_default.txt"
  return $rc
}

st_laqr0_full() {
  # The multishift path against reference DGEEV, bit for bit, orders 2..458 (as results/dlaqr0_desktop/run_gate1bc.sh, on Linux)
  need_ref
  local o=$R/laqr0_full rc=0 V=tests/validation/build FAM="random_normal,graded_mild,sparse_random,dpr1_*" from to d n bins
  mkdir -p "$o"
  make -C tests/validation LAPACK_REF_DIR="$LAPACK_REF_DIR" MATGEN_DIR="$MATGEN_DIR" build/order_sweep build/gen_lapack_types || return 1
  stamp "gate sweep, families, orders 2..400 (background)"
  ( $V/order_sweep --alg laqr0 --families "$FAM" --min-n 2 --lo-max 75 --hi-max 400 --n-lo 2 --n-hi 2 --lwork3n --out "$o/gate_families" > /dev/null; echo $? > "$o/rc_families" ) &
  stamp "gate sweep, orders 401..458 (background)"
  ( $V/order_sweep --alg laqr0 --families "$FAM" --min-n 401 --lo-max 401 --hi-max 458 --n-lo 1 --n-hi 1 --out "$o/gate_401_458" > /dev/null; echo $? > "$o/rc_401_458" ) &
  stamp "DDRVEV types, orders 76..400"
  : > "$o/gate_ddrvev.txt"
  from=76
  while [ $from -le 400 ]; do
    to=$((from + 24)); [ $to -gt 400 ] && to=400
    d=$W/ddrvev_$from; mkdir -p "$d"
    $V/gen_lapack_types "$d" 1 $(seq $from $to) > "$d/gen.log" 2>&1 || { echo "generator failed at $from"; rc=1; break; }
    bins=""; n=$from; while [ $n -le $to ]; do bins="$bins --bin $d/lapack_types_n$n.bin"; n=$((n+1)); done
    $V/order_sweep --alg laqr0 --families "" --min-n 2 --lo-max 2 --hi-max 2 $bins --out "$d/out" > /dev/null || rc=1
    { echo "== orders $from..$to"; grep -E "^SUMMARY|^PASS|^FAIL|^MISMATCH" "$d/out.txt"; } >> "$o/gate_ddrvev.txt"
    rm -f "$d"/*.bin
    from=$((to + 1))
  done
  wait
  for f in families 401_458; do [ "$(cat "$o/rc_$f" 2>/dev/null)" = 0 ] || rc=1; done
  tail -n 3 "$o/gate_families.txt" "$o/gate_401_458.txt"; cat "$o/gate_ddrvev.txt" | grep -E "SUMMARY|FAIL|MISMATCH" | tail -n 20
  echo "laqr0_full exit status $rc"
  return $rc
}

st_cpupipe() {
  stamp "OpenBLAS DGEEV and DGEBAL+DGEHRD+DLAHQR next to the port"
  local o=$R/dense_validation
  : > "$o/openblas_pipeline.txt"; rm -f "$o/openblas_pipeline.csv"
  date >> "$o/openblas_pipeline.txt"
  for gen in dpr1_lin_s1_d1 random; do
    for nb in 80:1000 128:250 200:65 400:12; do
      bench/build/bench_cpu --n "${nb%%:*}" --batch "${nb##*:}" --gen $gen --impl ours,ref,openblas,openblas_lahqr --threads 1,0 \
          --csv "$o/openblas_pipeline.csv" 2>&1 | tee -a "$o/openblas_pipeline.txt"
    done
  done
}

st_dvbase() {
  local o=$R/dense_validation
  stamp "same-algorithm Fortran baseline, 1 thread"
  : > "$o/baseline_timing.txt"; date >> "$o/baseline_timing.txt"
  rm -f "$o"/baseline_random_normal.csv "$o"/baseline_dpr1_lin_s1_d1.csv
  for g in random_normal dpr1_lin_s1_d1; do
    tests/validation/build/bench_dense_baseline --gen $g --reps 7 --budget 1.0 --csv "$o/baseline_$g.csv"
  done 2>&1 | tee -a "$o/baseline_timing.txt"
  stamp "baseline repeat (n = 64, 80, 128, 200)"
  : > "$o/baseline_repeat_timing.txt"; date >> "$o/baseline_repeat_timing.txt"
  rm -f "$o"/baseline_repeat_*.csv
  for g in dpr1_lin_s1_d1 random_normal; do
    tests/validation/build/bench_dense_baseline --gen $g --n 64,80,128,200 --reps 7 --budget 1.0 --csv "$o/baseline_repeat_$g.csv"
  done 2>&1 | tee -a "$o/baseline_repeat_timing.txt"
  # all cores: independent copies (one matrix stream each), pinned: one per hardware thread, and one per physical core
  local cores
  cores=$(lscpu -p=CORE,SOCKET | grep -v '^#' | sort -u | wc -l)
  for mode in threads cores; do
    stamp "baseline with a copy on every $mode ($NP threads, $cores cores)"
    local cpus=()
    if [ $mode = threads ]; then
      for ((i = 0; i < NP; i++)); do cpus+=($i); done
    else
      mapfile -t cpus < <(lscpu -p=CPU,CORE,SOCKET | grep -v '^#' | awk -F, '!seen[$2","$3]++ { print $1 }')
    fi
    for g in dpr1_lin_s1_d1 random_normal; do
      local pids=()
      for c in "${cpus[@]}"; do
        taskset -c "$c" tests/validation/build/bench_dense_baseline --gen $g --n 80,128 --reps 5 --budget 1.0 \
            --csv "$o/baseline_all${mode}_${g}_cpu$c.csv" > "$o/baseline_all${mode}_${g}_cpu$c.txt" 2>&1 &
        pids+=($!)
      done
      wait "${pids[@]}"
    done
  done
}

st_cputests() {
  need_ref
  stamp "CPU unit and end-to-end tests against reference LAPACK"
  make -C tests LAPACK_REF_DIR="$LAPACK_REF_DIR" test 2>&1 | tee "$RAW/cpu_tests.txt"
}

st_vfdata() {
  stamp "VF data: fetch public sets and capture the relocation matrices on this machine"
  local raw=$W/vf_raw out=$W/vf_dump
  $PY scripts/vf/fetch_data.py --out "$raw" 2>&1 | tee "$R/vf/fetch.txt"
  $PY scripts/vf/capture.py --raw "$raw" --out "$out" 2>&1 | tee "$R/vf/capture.txt"
  cp "$out/stats.json" "$R/vf/stats_linux.json" 2>/dev/null
  { echo "sha256 of the dumps captured on this machine (left) and of the shared Windows dumps (right)"
    for f in "$out"/vf_*_it?.bin; do
      b=$(basename "$f"); a=$(sha256sum "$f" | cut -c1-16); s=NA
      [ -f "data/vf/dump/$b" ] && s=$(sha256sum "data/vf/dump/$b" | cut -c1-16)
      echo "$b $a $s $([ "$a" = "$s" ] && echo same || echo DIFFERENT)"
    done; } | tee "$R/vf/dump_sha256.txt"
  $PY - <<'EOF' | tee -a "$R/vf/dump_sha256.txt"
import glob, os, numpy as np, struct
# quantify the difference of the Linux and shared dumps (maximum relative difference of the matrix entries)
W = os.environ.get("WORK", "build/cloud")
for f in sorted(glob.glob(os.path.join(W, "vf_dump", "vf_*_it?.bin"))):
    g = os.path.join("data", "vf", "dump", os.path.basename(f))
    if not os.path.exists(g): continue
    a, b = open(f, "rb").read(), open(g, "rb").read()
    if len(a) != len(b): print(os.path.basename(f), "size differs"); continue
    x, y = np.frombuffer(a, np.uint8), np.frombuffer(b, np.uint8)
    print(os.path.basename(f), "differing bytes:", int((x != y).sum()), "of", len(x))
EOF
}

st_eaeval() {
  local res=$R/ea_eval ds it d=data/vf/dump
  local datasets="ieee370 vfit3 skrf synth"
  [ -f "$d/vf_ieee370_N50_it1.bin" ] || { echo "no VF dumps in $d (the shared Windows dumps, or run the vfdata stage and point d there)"; exit 3; }
  local -a a
  stamp "VF relocation matrices: EA / dense / driver (FMA build)"
  rm -f "$res/vf_summary.csv" "$res/vf_per_matrix.csv"
  a=(--reps 5 --csv "$res/vf_summary.csv" --per-matrix "$res/vf_per_matrix.csv")
  for ds in $datasets; do for it in 1 2 3 4 5; do a+=(--vfm "$d/vf_${ds}_N50_it$it.bin" --label "vf_${ds}_it$it"); done; done
  "$BIN/bench_ea_eval" "${a[@]}" 2>&1 | tee "$res/vf_fma.txt"
  stamp "VF reference matrices (50-digit references)"
  rm -f "$res/vfref_summary.csv" "$res/vfref_per_matrix.csv"
  a=(--reps 3 --csv "$res/vfref_summary.csv" --per-matrix "$res/vfref_per_matrix.csv")
  # the VFIT3 reference files are not shipped (licence); they exist only after scripts/vf/run_all.sh
  for ds in $datasets; do for it in 1 2 3 5; do f="data/vf/ref/vf_${ds}_N50_it${it}_ref.csv"; [ -f "$f" ] && a+=(--vfref "$f" --label "ref_${ds}_it$it"); done; done
  "$BIN/bench_ea_eval" "${a[@]}" 2>&1 | tee "$res/vfref_fma.txt"
  for mode in bit bitcheck; do
    stamp "VF matrices, --fmad=false build with the CPU EA build ($mode)"
    local extra=(); [ $mode = bitcheck ] && extra=(--kick-sweep 99 --cpu-budget 64)
    rm -f "$res/vf_summary_$mode.csv"
    a=(--reps 3 --cpu --csv "$res/vf_summary_$mode.csv" "${extra[@]}")
    for ds in $datasets; do for it in 1 2 3 4 5; do a+=(--vfm "$d/vf_${ds}_N50_it$it.bin" --label "vf_${ds}_it$it"); done; done
    "$BIN/bench_ea_eval_bit" "${a[@]}" 2>&1 | tee "$res/vf_$mode.txt"
  done
}

st_evfam() {
  local res=$R/ea_eval
  local base="dpr1_lin_s1_d1 dpr1_log4_s1 dpr1_wide7_s0.1 dpr1_lin_s0.1_real0.5"
  local new="dpr1_lin_s1_ht4 dpr1_lin_s1_ht4_rf0.25 dpr1_log4_s1_ht6 dpr1_log4_s1_ht6_rf0.25 dpr1_wide7_s1_ht8 dpr1_wide7_s1_ht8_rf0.25
             dpr1_lin_s0.1_dsmall0.1 dpr1_lin_s0.1_dsmall0.01 dpr1_lin_s0.1_dsmall0.001 dpr1_lin_s0.1_dsmall0.0001
             dpr1_log4_s0.1_dsmall0.1 dpr1_log4_s0.1_dsmall0.01 dpr1_log4_s0.1_dsmall0.001 dpr1_log4_s0.1_dsmall0.0001
             dpr1_lin_unstable0.5 dpr1_log4_unstable0.5 dpr1_log4_unstable1 dpr1_wide7_unstable0.5"
  rm -f "$res/families_summary.csv"
  for n in 50 80; do
    stamp "synthetic families, n = $n"
    local a=(--reps 3 --csv "$res/families_summary.csv" --dump "$W/ea_dump_families" --dump-count 5)
    for f in $base $new; do a+=(--family "$f" --n $n --batch 2000 --label "${f}_n$n"); done
    "$BIN/bench_ea_eval" "${a[@]}" 2>&1 | tee "$res/families_fma_n$n.txt"
  done
}

st_crossfield() {
  need_ref
  local d=$ROOT/data/families out=$R/families
  mkdir -p "$d"
  stamp "cross-field families: install ANDES and Cantera"
  python -m pip install --no-cache-dir -r scripts/families/requirements.txt 2>&1 | tail -3 | tee "$out/pip_install.txt"
  stamp "cross-field families: generation"
  cd scripts/families || exit 1
  [ -f "$d/power_kundur.bin" ]    || python gen_power.py --case kundur/kundur_full.xlsx --batch 1000 --out "$d/power_kundur.bin" 2>&1 | tail -3
  [ -f "$d/power_ieee14.bin" ]    || python gen_power.py --case ieee14/ieee14_full.xlsx --batch 1000 --out "$d/power_ieee14.bin" 2>&1 | tail -3
  [ -f "$d/power_ieee39fix.bin" ] || python gen_power.py --case ieee39/ieee39_full.xlsx --batch 1000 --fix-ieeest --out "$d/power_ieee39fix.bin" 2>&1 | tail -3
  [ -f "$d/combustion_gri30.bin" ] || python gen_combustion.py --states 10000 --out "$d/combustion_gri30.bin" 2>&1 | tail -3
  cd "$ROOT" || exit 1
  ls -l "$d"/*.bin | tee "$out/generated_files.txt"
  sha256sum "$d"/*.bin >> "$out/generated_files.txt"
  for build in bit fma; do
    local exe=$BIN/bench_families; [ $build = bit ] && exe=$BIN/bench_families_bit
    rm -f "$out/families_dense_$build.csv"
    for f in power_kundur power_ieee14 power_ieee39fix combustion_gri30; do
      [ -f "$d/$f.bin" ] || { echo "skip $f"; continue; }
      [ -f "$W/$f.ref" ] || "$W/families_ref" "$d/$f.bin" "$W/$f.ref" --cond 50 2>&1 | tee "$out/ref_$f.txt"
      stamp "bench_families dense $build $f"
      "$exe" --dense "$d/$f.bin" --ref "$W/$f.ref" --name "$f" --csv "$out/families_dense_$build.csv" --eig "$W/$f.$build.eig" 2>&1 \
          | tee "$out/dense_${build}_$f.txt"
    done
  done
  stamp "backward error of the GPU eigenvalues"
  for f in power_kundur power_ieee14 power_ieee39fix combustion_gri30; do
    [ -f "$W/$f.bit.eig" ] || continue
    cema=""; [ "$f" != power_ieee39fix ] && cema="--cema"
    python scripts/families/backward_error.py "$d/$f.bin" "$W/$f.bit.eig" --sample 20 $cema > "$out/backward_error_$f.txt" 2>&1
  done
}

st_secular() {
  need_ref
  local out=$R/secular fam=$R/families mp=$W/mpsolve-build
  stamp "MPSolve: build from source (commit 282b77c)"
  mkdir -p "$W"
  if [ ! -x "$mp/src/mpsolve" ] && [ ! -x "$mp/bin/mpsolve" ]; then
    [ -d "$W/MPSolve" ] || git clone --depth 50 https://github.com/robol/MPSolve "$W/MPSolve"
    git -C "$W/MPSolve" checkout 282b77c 2>&1 | tail -1
    apt-get update -qq >/dev/null 2>&1
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq autoconf automake libtool libgmp-dev libmpfr-dev bison flex pkg-config >/dev/null 2>&1
    ( cd "$W/MPSolve" && ./autogen.sh >/dev/null 2>&1 && ./configure --disable-ui --disable-examples --disable-documentation --disable-shared >/dev/null 2>&1 \
        && make -j"$NP" >/dev/null 2>&1 ) || echo "MPSolve build failed"
  fi
  local exe; exe=$(find "$W/MPSolve" -name mpsolve -type f -perm -u+x 2>/dev/null | head -1)
  [ -n "$exe" ] && "$exe" --version 2>&1 | head -2 | tee "$fam/mpsolve_version.txt"
  stamp "secsolve set: conversion, mpmath references, MPSolve radii and wall time"
  git -C "$W/MPSolve" rev-parse HEAD > "$W/MPSolve.commit" 2>/dev/null
  MPSOLVE="${exe:-}" bash scripts/families/fetch_secsolve.sh "$W" 2>&1 | tee "$fam/convert_secsolve.txt"
  [ -f "$W/mpsolve/mpsolve_times.csv" ] && cp "$W/mpsolve/mpsolve_times.csv" "$fam/mpsolve_times.csv"
  mkdir -p "$out/mpsolve"; cp "$W"/mpsolve/*.mps.csv "$out/mpsolve/" 2>/dev/null
  rm -f "$out"/secular_sweeps*.csv "$out"/roots_sweeps*.csv "$fam/families_secular_"*.csv
  for b in 16 64 256; do
    : > "$out/secular_sweeps$b.txt"
    for s in "$W"/secsolve/*.sec; do
      base=$(basename "$s" .sec)
      local a=(--secular "$s" --batch 1000 --max-sweeps $b --cpu-ea --csv "$out/secular_sweeps$b.csv" --roots-csv "$out/roots_sweeps$b.csv")
      [ -f "$W/secsolve/$base.ref.csv" ] && a+=(--ref "$W/secsolve/$base.ref.csv")
      [ -f "$out/mpsolve/$base.mps.csv" ] && a+=(--mps "$out/mpsolve/$base.mps.csv")
      "$BIN/bench_families_bit" "${a[@]}" 2>&1 | tee -a "$out/secular_sweeps$b.txt"
    done
  done
  for build in bit fma; do
    exe2=$BIN/bench_families; [ $build = bit ] && exe2=$BIN/bench_families_bit
    : > "$fam/secular_$build.txt"
    for s in "$W"/secsolve/*.sec; do
      base=$(basename "$s" .sec); a=(--secular "$s" --batch 1000 --csv "$fam/families_secular_$build.csv")
      [ -f "$W/secsolve/$base.ref.csv" ] && a+=(--ref "$W/secsolve/$base.ref.csv")
      "$exe2" "${a[@]}" 2>&1 | tee -a "$fam/secular_$build.txt"
    done
  done
  echo done > "$out/load.txt"
}

st_tines() {
  local out=$R/families d=$ROOT/data/families
  stamp "Tines: build Kokkos 3.7.02 and Tines"
  bash scripts/families/tines/build_tines.sh "$W/tines" > "$out/tines_build.txt" 2>&1 || { tail -20 "$out/tines_build.txt"; echo "Tines build failed"; exit 4; }
  tail -3 "$out/tines_build.txt"
  cp "$W/tines/tines_versions.txt" "$out/" 2>/dev/null
  rm -f "$out/tines.csv"
  for f in power_kundur power_ieee14 power_ieee39fix combustion_gri30; do
    [ -f "$d/$f.bin" ] || continue
    stamp "Tines $f (all threads and 1 thread)"
    "$W/tines/bench_tines" "$d/$f.bin" --ref "$W/$f.ref" --threads "$NP" --reps 3 --csv "$out/tines.csv" --name "$f" 2>&1 | tee "$out/tines_$f.txt"
  done
}

st_survey() {
  stamp "convergence survey (all hardware threads)"
  local o=$R/survey ds it
  rm -f "$o"/survey_*.csv
  for cfg in 64:20000 80:20000 160:3000; do
    n=${cfg%%:*}; c=${cfg##*:}
    "$W/convergence_survey" --ns $n --per-family $c --csv "$o/survey_n$n.csv" 2> "$o/survey_n$n.err" | tee "$o/survey_n$n.txt"
  done
  local vf=()
  for ds in ieee370 vfit3 skrf synth; do for it in 1 2 3 4 5; do vf+=(--vfm "data/vf/dump/vf_${ds}_N50_it$it.bin"); done; done
  "$W/convergence_survey" --no-families --no-ea-adv --csv "$o/survey_nvf50.csv" "${vf[@]}" 2> "$o/survey_nvf50.err" | tee "$o/survey_nvf50.txt"
}

st_dvgpu() {
  need_ref
  # GPU label of the digest files: a100 (sm_80, the committed files) or h100 (ARCH=sm_90); GPU_LABEL overrides
  local GL=${GPU_LABEL:-$(case "${ARCH:-sm_80}" in sm_90*) echo h100 ;; *) echo a100 ;; esac)}
  local o=$R/dense_validation/bit_identity
  mkdir -p "$o"
  [ -d "$SHARED/mat" ] || { echo "no shared inputs in $SHARED"; exit 3; }
  # list of input files in the order of the committed list (basename match), paths rewritten to this machine
  local list=$W/all_inputs.txt
  sed -e "s#.*/mat/#$SHARED/mat/#;" results/dense_validation/bit_identity/all_inputs_list.txt | tr -d '\r' \
    | sed -e "s#^.*/named/#$SHARED/named/#" > "$list.tmp"
  # family inputs (committed list says .../var/famin/X.bin or .../famin/X.bin)
  awk -v s="$SHARED" '{ n = split($0, p, "/"); b = p[n]; if ($0 ~ /famin/) print s "/famin/" b; else print $0 }' "$list.tmp" > "$list"
  rm -f "$list.tmp"
  local miss=0; while read -r f; do [ -f "$f" ] || miss=$((miss+1)); done < "$list"; echo "input list: $(wc -l < "$list") files, $miss missing"
  stamp "digest on GCC (CPU) over the shared inputs"
  tests/validation/build/dense_digest --no-families --list "$list" > "$o/digest_gcc_linux.txt" 2>&1
  tail -n 1 "$o/digest_gcc_linux.txt"
  stamp "GPU --fmad=false and FMA over the shared inputs"
  "$BIN/dense_gpu_run_bit" --no-families --list "$list" > "$o/digest_gpu_bit_${GL}.txt" 2>&1
  "$BIN/dense_gpu_run_fma" --no-families --list "$list" > "$o/digest_gpu_fma_${GL}.txt" 2>&1
  tail -n 1 "$o/digest_gpu_bit_${GL}.txt"; tail -n 1 "$o/digest_gpu_fma_${GL}.txt"
  {
    echo "comparison of digests (file-by-file lines 'digest name', TOTAL line) -- shared Windows inputs, $(date -u +%FT%TZ)"
    for pair in "digest_gcc_linux.txt digest_gpu_bit.txt" "digest_gpu_bit_${GL}.txt digest_gpu_bit.txt" "digest_gpu_bit_${GL}.txt digest_gcc_linux.txt" \
                "digest_gpu_fma_${GL}.txt digest_gpu_fma.txt"; do
      set -- $pair
      A=$o/$1; B=$o/$2; [ -f "$B" ] || B=results/dense_validation/bit_identity/$2
      grep -E '^[0-9a-f]{16} ' "$A" | tr -d '\r' | sort > "$W/_a"; grep -E '^[0-9a-f]{16} ' "$B" | tr -d '\r' | sort > "$W/_b"
      echo "$1 vs $2: $(comm -12 "$W/_a" "$W/_b" | wc -l) equal lines, $(comm -23 "$W/_a" "$W/_b" | wc -l) differ; TOTAL: $(grep TOTAL "$A" | head -1) | $(grep TOTAL "$B" | head -1)"
    done
  } | tee "$o/SUMMARY_cloud.txt"
  stamp "GCC flag variants (dense_bit_variants.sh) on the shared inputs"
  bash scripts/dense_bit_variants.sh "$W/variants" $(cat "$list") 2>&1 | tail -30
  cp "$W/variants/variants.txt" "$o/gcc_variants_linux.txt" 2>/dev/null
  stamp "dense_validate (port vs Fortran pipeline and DGEEV) on the shared inputs"
  mkdir -p "$W/out_types" "$W/out_named"; rm -f "$W/out_types/dense_validate_summary.csv" "$W/out_named/dense_validate_summary.csv"
  tests/validation/build/dense_validate "$W/out_types" "$SHARED"/mat/lapack_types_n*.bin > "$R/dense_validation/dense_validate_types.txt" 2>&1
  tests/validation/build/dense_validate "$W/out_named" "$SHARED"/named/named_*.bin > "$R/dense_validation/dense_validate_named.txt" 2>&1
  cp "$W/out_types/dense_validate_summary.csv" "$R/dense_validation/dense_validate_types.csv"
  cp "$W/out_named/dense_validate_summary.csv" "$R/dense_validation/dense_validate_named.csv"
  tail -n 1 "$R/dense_validation/dense_validate_types.txt"; tail -n 1 "$R/dense_validation/dense_validate_named.txt"
}

st_scatter() {
  stamp "EA truth (50 digits, mpmath) on the EA dump of this run"
  local dump=$RAW/ea_dump
  [ -d "$dump" ] || { echo "no EA dump at $dump (run the ea stage first)"; exit 3; }
  $PY -I scripts/ea_truth.py "$dump" "$R/ea_truth.csv" --per-config 5 2>&1 | tee "$R/ea_truth.log" | tail -5
  stamp "DPR1 conditioning scatter"
  tests/validation/build/dpr1_conditioning "$dump" "$R/dense_validation/dpr1_conditioning.csv" 2>&1 | tail -3
  $PY scripts/dense_conditioning_scatter.py "$R/dense_validation/dpr1_conditioning.csv" "$R/ea_truth.csv" "$RAW/ea_fma.csv" \
      "$R/dense_validation/dpr1_scatter" 2>&1 | tail -10
}

st_laqr0_time() {
  need_ref
  local o=$R/laqr0 gen t pin
  mkdir -p "$o"
  make -C bench LAPACK_REF_DIR="$LAPACK_REF_DIR" OPENBLAS_DIR="${OPENBLAS_DIR:-}" EIGEN_DIR="${EIGEN_DIR:-}" build/bench_cpu || return 1
  rm -f "$o/timing.csv" "$o/timing.txt"
  { date -u +%FT%TZ; lscpu; uptime; g++ --version | head -1; } > "$o/timing_machine.txt"
  for gen in dpr1_log4_jitter random; do
    for t in 1 0; do
      pin=""; [ $t = 1 ] && pin="taskset -c 0"
      stamp "multishift timing: $gen, threads $t ${pin:+(pinned to CPU 0)}"
      { echo "# $pin bench_cpu gen=$gen threads=$t load: $(cut -d' ' -f1-3 /proc/loadavg)"
        $pin bench/build/bench_cpu --ns 80,128 --flop-batch --gen $gen --impl ref,ours,ours_laqr0,openblas,openblas_lahqr,eigen \
            --threads $t --reps 5 --warmup 1 --csv "$o/timing.csv"; } 2>&1 | tee -a "$o/timing.txt"
    done
  done
  uptime >> "$o/timing_machine.txt"
}

st_laqr0_check() {
  need_ref
  local o=$R/laqr0 rc=0 n bins=()
  mkdir -p "$o" "$W/ddrvev"
  stamp "CPU unit and end-to-end tests"
  make -C tests -j"$NP" LAPACK_REF_DIR="$LAPACK_REF_DIR" all > "$o/cpu_tests_build.txt" 2>&1
  make -C tests LAPACK_REF_DIR="$LAPACK_REF_DIR" test > "$o/cpu_tests.txt" 2>&1 || rc=1
  grep -E "^(PASS|FAIL)|ALL PASSED|SOME TESTS" "$o/cpu_tests.txt"
  stamp "multishift gate sweep"
  make -C tests/validation LAPACK_REF_DIR="$LAPACK_REF_DIR" MATGEN_DIR="$MATGEN_DIR" build/order_sweep build/gen_lapack_types || return 1
  tests/validation/build/gen_lapack_types "$W/ddrvev" 3 $(seq 76 129) > "$o/gen_lapack_types.txt" 2>&1 || return 1
  for n in $(seq 76 129); do bins+=(--bin "$W/ddrvev/lapack_types_n$n.bin"); done
  tests/validation/build/order_sweep --alg laqr0 --families "random_normal,graded_mild,sparse_random,dpr1_*" \
      --min-n 2 --lo-max 75 --hi-max 129 --n-lo 2 --n-hi 5 --lwork3n "${bins[@]}" --out "$o/gate_sweep" > /dev/null || rc=1
  tail -n 4 "$o/gate_sweep.txt"
  return $rc
}

case "$ST" in
  laqr0_time|laqr0_check|tools|n80cpu|cpu|cpuscale|manycore|mcdiag|mcdiag_nb0|mcdiag1p|mcdiag1p_nb0|gpubit|laqr0_full|cpupipe|dvbase|cputests|vfdata|eaeval|evfam|crossfield|secular|tines|survey|dvgpu|scatter)
    stamp "stage $ST begins"; "st_$ST"; rc=$?; stamp "stage $ST ends (exit $rc)"; exit $rc ;;
  *) echo "unknown stage $ST"; exit 2 ;;
esac
