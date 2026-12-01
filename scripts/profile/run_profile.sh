#!/bin/bash
# Measurement stages of the profiling job (results/<TAG>/ ; the cloud run used TAG=a100_profile). Runs inside the repository's
# Docker image on the A100 VM (nvidia/cuda 12.9.1-devel has ncu), from the repository root:
#
#   bash scripts/profile/run_profile.sh TAG STAGE [STAGE ...]     STAGE: setup flops ncu anomaly anomaly2 plan phase energy mkl all
#
# setup    build the GPU profiling programs (scripts/profile/build_gpu.sh), the CPU/MKL programs, install valgrind and the MKL wheel
# flops    exact flop counts per matrix of the CPU core (valgrind/callgrind), orders 16..400
# ncu      Nsight Compute: dense kernel, default storage policy, n = 80 and 200 (+ 80 shared vs global, 128, 400); raw CSV + .ncu-rep
# anomaly  n = 128: per-matrix time against batch size and blocks per launch; ncu on the launches; L2 working-set test
# phase    clock64 phase profile of the kernel in the throughput regime (and the latency regime for contrast)
# energy   NVML energy per matrix (dense, EA, driver), idle power; RAPL check
# mkl      Intel MKL baseline (bench_cpu_mkl), single thread and all threads, and the CNR (MKL_CBWR) study
set -uo pipefail
TAG=${1:?TAG}
shift
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
R=$ROOT/results/$TAG
RAW=$R/raw
B=$ROOT/build/profile
mkdir -p "$RAW" "$R/ncu"
ARCH=${ARCH:-sm_80}
NP=$(nproc)
stamp() { echo "[$(date +%H:%M:%S)] $1" | tee -a "$RAW/progress.log"; }
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MKL_THREADING_LAYER=SEQUENTIAL

# the container is started with --rm, so what setup installs is gone at the next start: re-install on demand
ensure_deps() {
  command -v valgrind >/dev/null 2>&1 || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq valgrind binutils; } >/dev/null 2>&1
  python3 -c "import mkl" 2>/dev/null || pip install -q mkl mkl-include >/dev/null 2>&1
}

st_setup() {
  stamp "build GPU profiling programs"
  sh scripts/profile/build_gpu.sh "$ARCH" "$B" 2>&1 | tail -5 | tee -a "$RAW/build.log"
  stamp "apt: valgrind; pip: oneMKL"
  (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq valgrind binutils) >/dev/null 2>&1 || echo "apt failed"
  pip install -q mkl mkl-include 2>&1 | tail -2
  pip list 2>/dev/null | grep -i -E "^(mkl|intel-openmp|tbb|onemkl)" | tee "$RAW/mkl_pip_versions.txt"
  stamp "build CPU programs (bench_cpu, bench_cpu_mkl, bench_mkl_cbwr)"
  make -C bench LAPACK_REF_DIR="$LAPACK_REF_DIR" OPENBLAS_DIR="${OPENBLAS_DIR:-}" EIGEN_DIR="${EIGEN_DIR:-}" all 2>&1 | tail -3
  MKL_DIR=${MKL_DIR:-/opt/venv/lib}
  make -C bench MKL_DIR="$MKL_DIR" EIGEN_DIR="${EIGEN_DIR:-}" build/bench_cpu_mkl build/bench_mkl_cbwr 2>&1 | tail -3
  ls -l bench/build "$B"
}

st_flops() {
  stamp "exact flop counts (valgrind/callgrind)"
  sh scripts/profile/flopcount.sh "$R" "16 32 48 64 80 100 111 128 200 400" dpr1_lin_s1_d1 2>&1 | tee "$RAW/flopcount.log"
  sh scripts/profile/flopcount.sh "$R" "80" random_normal 2>&1 | tee -a "$RAW/flopcount.log"
}

# ncu_case NAME BINARY ARGS... : one profiled process, the first launch(es) of the kernel only
NCU_METRICS="gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,sm__sass_thread_inst_executed_op_dadd_pred_on.sum,sm__sass_thread_inst_executed_op_dmul_pred_on.sum,sm__sass_thread_inst_executed_op_dfma_pred_on.sum,smsp__inst_executed.sum,sm__inst_executed_pipe_fp64.sum,sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active,sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active,sm__warps_active.avg.pct_of_peak_sustained_active,l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct,lts__t_sectors.sum,lts__t_bytes.sum,dram__bytes_read.sum,dram__bytes_write.sum,smsp__thread_inst_executed_per_inst_executed.ratio,smsp__issue_active.avg.pct_of_peak_sustained_active,sm__throughput.avg.pct_of_peak_sustained_elapsed"
ncu_case() {
  local name=$1; shift
  local lc=${NCU_LAUNCHES:-1}
  stamp "ncu $name"
  ncu --set full --metrics "$NCU_METRICS" --clock-control none --cache-control none --import-source yes -k regex:k_dgeev -c "$lc" \
      -f -o "$R/ncu/$name" "$@" > "$R/ncu/$name.stdout.txt" 2>&1
  echo "exit $?" >> "$R/ncu/$name.stdout.txt"
  tail -3 "$R/ncu/$name.stdout.txt"
  if [ -f "$R/ncu/$name.ncu-rep" ]; then
    ncu -i "$R/ncu/$name.ncu-rep" --page raw --csv > "$R/ncu/$name.raw.csv" 2>/dev/null
    ncu -i "$R/ncu/$name.ncu-rep" --page details --csv > "$R/ncu/$name.details.csv" 2>/dev/null
  fi
}

st_ncu() {
  ncu --version | tee "$RAW/ncu_version.txt"
  # counter access test first (ERR_NVGPUCTRPERM shows up here)
  ncu --metrics gpu__time_duration.sum -c 1 "$B/prof_dense_bit" --n 16 --batch 256 --reps 1 > "$RAW/ncu_access_test.txt" 2>&1
  tail -5 "$RAW/ncu_access_test.txt"
  grep -q "ERR_NVGPUCTRPERM" "$RAW/ncu_access_test.txt" && { echo "!! GPU performance counters not accessible"; return 1; }
  ncu_case n80_auto_bit      "$B/prof_dense_bit" --n 80 --batch 14400 --reps 1 --warmup 0 --tag n80_auto
  ncu_case n80_shared_bit    "$B/prof_dense_bit" --n 80 --batch 14400 --storage shared --reps 1 --warmup 0 --tag n80_shared
  ncu_case n80_global_bit    "$B/prof_dense_bit" --n 80 --batch 14400 --storage global --reps 1 --warmup 0 --tag n80_global
  ncu_case n80_auto_fma      "$B/prof_dense_fma" --n 80 --batch 14400 --reps 1 --warmup 0 --tag n80_auto_fma
  ncu_case n200_auto_bit     "$B/prof_dense_bit" --n 200 --batch 14400 --reps 1 --warmup 0 --tag n200_auto
  ncu_case n128_auto_bit     "$B/prof_dense_bit" --n 128 --batch 14400 --reps 1 --warmup 0 --tag n128_auto
  ncu_case n400_auto_bit     "$B/prof_dense_bit" --n 400 --batch 1000 --reps 1 --warmup 0 --tag n400_auto
  # n = 80 with fewer matrices than one wave: latency regime, same kernel
  ncu_case n80_auto_lat_bit  "$B/prof_dense_bit" --n 80 --batch 108 --reps 1 --warmup 0 --tag n80_lat
}

st_anomaly() {
  local C=$RAW/anomaly_times.csv
  echo "tag,n,batch,storage,threads,resident_blocks,blocks_per_launch,launches,us_per_matrix" > "$C"
  stamp "n=128 anomaly: batch size sweep (auto policy = global, 96 threads)"
  for b in 100 216 330 500 661 800 1000 1322 2000 4000 8000 14400; do
    "$B/prof_dense_bit" --n 128 --batch $b --reps 5 --warmup 2 --csv "$C" --tag "auto_b$b" | tee -a "$RAW/anomaly_batch.txt"
  done
  stamp "n=128 anomaly: blocks per launch at batch 14400 and 1000"
  for bpl in 54 108 216 256 330 432 661 1000 1500 2400; do
    "$B/prof_dense_bit" --n 128 --batch 14400 --bpl $bpl --reps 3 --warmup 1 --csv "$C" --tag "bpl$bpl" | tee -a "$RAW/anomaly_bpl.txt"
    "$B/prof_dense_bit" --n 128 --batch 1000 --bpl $bpl --reps 5 --warmup 1 --csv "$C" --tag "b1000_bpl$bpl" | tee -a "$RAW/anomaly_bpl.txt"
  done
  stamp "n=128: shared path for comparison"
  for b in 1000 14400; do
    "$B/prof_dense_bit" --n 128 --batch $b --storage shared --reps 3 --warmup 1 --csv "$C" --tag "shared_b$b" | tee -a "$RAW/anomaly_batch.txt"
  done
  if command -v ncu >/dev/null; then
    stamp "n=128 anomaly: ncu on the launches of batch 1000 and 14400"
    NCU_LAUNCHES=2 ncu_case n128_b1000_launches "$B/prof_dense_bit" --n 128 --batch 1000 --reps 1 --warmup 0 --tag b1000
    NCU_LAUNCHES=3 ncu_case n128_b14400_launches "$B/prof_dense_bit" --n 128 --batch 14400 --reps 1 --warmup 0 --tag b14400
    NCU_LAUNCHES=2 ncu_case n128_b14400_bpl256 "$B/prof_dense_bit" --n 128 --batch 14400 --bpl 256 --reps 1 --warmup 0 --tag b14400_bpl256
  fi
}

# second part of the n = 128 study, after the first result (launch tail): blocks per launch that are whole numbers of waves
# (108 SMs x 6 resident blocks = 648 per wave at 96 threads), against the library's 665 (= nsm + extra of the plan model)
st_anomaly2() {
  local C=$RAW/anomaly_times.csv
  stamp "n=128 anomaly 2: whole waves"
  for bpl in 540 648 1296 1944 3240; do
    for b in 14400 1296; do
      "$B/prof_dense_bit" --n 128 --batch $b --bpl $bpl --reps 5 --warmup 2 --csv "$C" --tag "w_b${b}_bpl$bpl" | tee -a "$RAW/anomaly_bpl.txt"
    done
  done
  for b in 500 648 649 665 666 1000 1296 1297; do
    "$B/prof_dense_bit" --n 128 --batch $b --reps 7 --warmup 2 --csv "$C" --tag "fine_b$b" | tee -a "$RAW/anomaly_batch.txt"
  done
  # three more repetitions of the two batches of the profile (run-to-run spread)
  for rep in 1 2 3; do
    for b in 1000 14400; do
      "$B/prof_dense_bit" --n 128 --batch $b --reps 5 --warmup 2 --csv "$C" --tag "rep${rep}_b$b" | tee -a "$RAW/anomaly_batch.txt"
    done
  done
  NCU_LAUNCHES=2 ncu_case n128_b14400_bpl648 "$B/prof_dense_bit" --n 128 --batch 14400 --bpl 648 --reps 1 --warmup 0 --tag b14400_bpl648
  NCU_LAUNCHES=2 ncu_case n128_b1296_bpl648 "$B/prof_dense_bit" --n 128 --batch 1296 --bpl 648 --reps 1 --warmup 0 --tag b1296_bpl648
}

# blocks per launch of the library plan against resident capacity, for the orders that run on the global path
st_plan() {
  local C=$RAW/plan_times.csv
  echo "tag,n,batch,storage,threads,resident_blocks,blocks_per_launch,launches,us_per_matrix" > "$C"
  stamp "launch plan: blocks per launch against resident blocks, n = 111 128 200 400"
  for n in 111 128 200 400; do
    b=14400; [ $n -ge 400 ] && b=1000
    "$B/prof_dense_bit" --n $n --batch $b --reps 3 --warmup 1 --csv "$C" --tag "plan_n${n}_auto" | tee -a "$RAW/plan.txt"
    for bpl in 54 108 216 324 432 540 648 864 1080 2160 4320; do
      "$B/prof_dense_bit" --n $n --batch $b --bpl $bpl --reps 3 --warmup 1 --csv "$C" --tag "plan_n${n}_bpl$bpl" | tee -a "$RAW/plan.txt"
    done
  done
  NCU_LAUNCHES=1 ncu_case n200_bpl540_bit "$B/prof_dense_bit" --n 200 --batch 14400 --bpl 540 --reps 1 --warmup 0 --tag n200_bpl540
}

st_phase() {
  local C=$RAW/phase_profile.csv
  echo "tag,n,batch,storage,threads,occ,us_per_matrix_instrumented,total,load,dgebal,dgebal_perm,dgehd2,dlahqr,find_split,shifts,reflector,apply_left,apply_right,qr_its,bulge_steps" > "$C"
  echo "tag,n,batch,storage,threads,resident_blocks,blocks_per_launch,launches,us_per_matrix" > "$RAW/phase_plain_times.csv"
  stamp "phase profile"
  for cfg in "80 14400 auto" "80 14400 global" "80 108 auto" "200 14400 auto" "200 108 auto" "128 14400 auto" "40 14400 auto"; do
    set -- $cfg
    "$B/phase_profile_bit" --n $1 --batch $2 --storage $3 --reps 3 --csv "$C" --tag "n$1_b$2_$3" | tee -a "$RAW/phase_profile.txt"
    "$B/prof_dense_bit" --n $1 --batch $2 --storage $3 --reps 5 --warmup 2 --csv "$RAW/phase_plain_times.csv" --tag "n$1_b$2_$3" | tee -a "$RAW/phase_profile.txt"
  done
}

st_energy() {
  local C=$RAW/energy.csv
  echo "tag,mode,n,batch,storage,s,matrices,seconds,joules,mean_w,idle_w,uj_per_matrix,uj_net_per_matrix,sampled_w,sm_mhz" > "$C"
  { nvidia-smi -q -d POWER | head -40; } > "$RAW/nvidia_smi_power.txt" 2>&1
  { ls /sys/class/powercap 2>&1 | head; ls /sys/class/powercap/intel-rapl:0/energy_uj 2>&1
    echo "--- msr:"; ls /dev/cpu/0/msr 2>&1; echo "--- lscpu:"; lscpu | grep -i -E "hypervisor|virtualization type|model name"; } > "$RAW/rapl_check.txt" 2>&1
  stamp "energy: GPU (NVML)"
  for rep in 1 2; do
    "$B/energy_bench_bit" --mode dense --n 80 --batch 14400 --secs 20 --csv "$C" --tag "dense80_auto_r$rep" | tee -a "$RAW/energy.txt"
    "$B/energy_bench_bit" --mode dense --n 80 --batch 14400 --storage global --secs 20 --csv "$C" --tag "dense80_global_r$rep" | tee -a "$RAW/energy.txt"
    "$B/energy_bench_fma" --mode dense --n 80 --batch 14400 --secs 20 --csv "$C" --tag "dense80_fma_r$rep" | tee -a "$RAW/energy.txt"
    for s in 1e-3 1; do
      "$B/energy_bench_fma" --mode ea --n 80 --batch 14400 --s $s --secs 20 --csv "$C" --tag "ea80_s${s}_r$rep" | tee -a "$RAW/energy.txt"
      "$B/energy_bench_fma" --mode ea_dense --n 80 --batch 14400 --s $s --secs 20 --csv "$C" --tag "eadense80_s${s}_r$rep" | tee -a "$RAW/energy.txt"
    done
  done
  "$B/energy_bench_bit" --mode dense --n 200 --batch 2000 --secs 20 --csv "$C" --tag "dense200_auto" | tee -a "$RAW/energy.txt"
  "$B/energy_bench_bit" --mode dense --n 16 --batch 100000 --secs 20 --csv "$C" --tag "dense16_auto" | tee -a "$RAW/energy.txt"
}

st_mkl() {
  local M=bench/build/bench_cpu_mkl
  [ -x $M ] || { echo "no $M (stage setup)"; return 1; }
  stamp "MKL: order sweep, 1 thread and all threads"
  rm -f "$RAW/cpu_sweep_mkl.csv" "$RAW/cpu_random80_mkl.csv" "$RAW/cpu_scaling_mkl.csv"
  uptime >> "$RAW/progress.log"
  # batch size as in the cpu stage (constant flops per batch), but capped at 100,000 matrices and 3 repetitions: the run for
  # n = 16 would otherwise take an hour; "ours" is run again as the control of this binary and VM state
  $M --ns 16,32,48,64,80,128,200,400 --flop-batch --batch-cap 100000 --gen dpr1_lin_s1_d1 --impl ours,mkl,mkl_lahqr --threads 1,0 \
     --reps 3 --csv "$RAW/cpu_sweep_mkl.csv" 2>&1 | tee "$RAW/cpu_sweep_mkl.txt"
  stamp "MKL: n = 80 random matrices"
  $M --n 80 --batch 14400 --gen random --impl ours,mkl,mkl_lahqr,mkl_lapacke --threads 1,0 --reps 3 --csv "$RAW/cpu_random80_mkl.csv" 2>&1 | tee "$RAW/cpu_random80_mkl.txt"
  stamp "MKL: thread scaling at n = 80"
  $M --n 80 --batch 14400 --gen dpr1_lin_s1_d1 --impl ours,mkl --threads "1,2,3,4,6,8,10,$NP" --reps 3 --csv "$RAW/cpu_scaling_mkl.csv" 2>&1 | tee "$RAW/cpu_scaling_mkl.txt"
  stamp "MKL: conditional numerical reproducibility"
  : > "$RAW/mkl_cbwr.txt"
  for nb in "80 2000" "200 300"; do
    set -- $nb
    for mode in COMPATIBLE SSE4_2 AVX2 AVX512 AUTO "AVX2,STRICT" "AVX512,STRICT"; do
      f=/tmp/mkl_n$1_$(echo $mode | tr ',' '_').bin
      MKL_CBWR=$mode bench/build/bench_mkl_cbwr --n $1 --batch $2 --out $f 2>&1 | tee -a "$RAW/mkl_cbwr.txt"
    done
    for m in SSE4_2 AVX2 AVX512 AUTO; do
      bench/build/bench_mkl_cbwr --cmp /tmp/mkl_n$1_COMPATIBLE.bin /tmp/mkl_n$1_$m.bin | tee -a "$RAW/mkl_cbwr.txt"
    done
    bench/build/bench_mkl_cbwr --cmp /tmp/mkl_n$1_AVX2.bin /tmp/mkl_n$1_AVX512.bin | tee -a "$RAW/mkl_cbwr.txt"
    bench/build/bench_mkl_cbwr --cmp /tmp/mkl_n$1_AVX2_STRICT.bin /tmp/mkl_n$1_AVX2.bin | tee -a "$RAW/mkl_cbwr.txt"
  done
  # threads inside one call (default branch): do the bits change with the thread count?
  for t in 1 6 12; do
    BENCH_KEEP_MKL_THREADS=1 MKL_THREADING_LAYER=GNU MKL_NUM_THREADS=$t bench/build/bench_mkl_cbwr --n 200 --batch 300 --out /tmp/mkl_thr$t.bin 2>&1 | tee -a "$RAW/mkl_cbwr.txt"
  done
  bench/build/bench_mkl_cbwr --cmp /tmp/mkl_thr1.bin /tmp/mkl_thr6.bin | tee -a "$RAW/mkl_cbwr.txt"
  bench/build/bench_mkl_cbwr --cmp /tmp/mkl_thr1.bin /tmp/mkl_thr12.bin | tee -a "$RAW/mkl_cbwr.txt"
  { lscpu | grep -E "Model name|Flags" | head -2; } >> "$RAW/mkl_cbwr.txt"
}

for st in "$@"; do
  case $st in
    all) for s in setup flops ncu anomaly anomaly2 plan phase energy mkl; do "st_$s"; done ;;
    setup|flops|ncu|anomaly|anomaly2|plan|phase|energy|mkl) ensure_deps; "st_$st" ;;
    *) echo "unknown stage $st"; exit 2 ;;
  esac
done
stamp "done $*"
