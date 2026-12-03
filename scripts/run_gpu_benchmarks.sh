#!/bin/sh
# Runs the GPU experiments on a Linux machine with an NVIDIA GPU and the CUDA toolkit
# (any cloud VM or local box). Builds with scripts/build_linux.sh first.
#
#   sh scripts/run_gpu_benchmarks.sh [TAG] [STAGES]
#     TAG     results go to results/<TAG>/raw/ (default: a100)
#     STAGES  comma list of tests,dense,sweep,ea,multigpu,rigor,timer (default: all), and storage:
#             the full shared/global x threads-per-block sweep behind the storage policy;
#             rigor = adversarial EA tests and the old-vs-new certificate cost; timer = validation of the timers;
#             fmacost = the cost of --fmad=false: dense order sweep, EA grid and order sweep, and the VF relocation
#             matrices, each in the default FMA build and in the --fmad=false build, in one session.
#             CPU-side and data stages (scripts/cloud/stages.sh, need the Docker image or LAPACK_REF_DIR etc.):
#             tools n80cpu cpu cpuscale cpupipe dvbase cputests vfdata eaeval evfam crossfield secular tines survey dvgpu scatter
#             (see the header of scripts/cloud/stages.sh); the group "all_cloud" runs them all in a sensible order
#   ARCH=sm_90 sh scripts/run_gpu_benchmarks.sh h100        # H100; sm_80 is the default (A100)
#
# File names match results/raw/, so scripts/figures/make_figures.py can read the new directory.
# The CPU rows are run by the stages n80cpu, cpu, ... (scripts/cloud/stages.sh) on the host CPU of the same machine.
# Real multi-GPU rows run automatically when more than one GPU is visible.
set -u
TAG=${1:-a100}
STAGES=${2:-tests,dense,sweep,ea,multigpu,rigor,timer}
ARCH=${ARCH:-sm_80}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${BIN:-$ROOT/build/linux}
OUT=$ROOT/results/$TAG/raw
mkdir -p "$OUT"

[ "${NOGPU:-0}" = 1 ] || [ -x "$BIN/bench_gpu_eigvals" ] || sh "$ROOT/scripts/build_linux.sh" "$ARCH" "$BIN" || exit 1   # NOGPU=1: CPU-only machine

want() { case ",$STAGES," in *",$1,"*) return 0 ;; esac; return 1; }
stamp() { echo "[$(date +%H:%M:%S)] $1" | tee -a "$OUT/progress.log"; }

{
  nvidia-smi
  nvidia-smi --query-gpu=name,clocks.max.sm,clocks.max.mem,power.limit --format=csv
  lscpu | grep -E 'Model name|^CPU\(s\)'
  nvcc --version | tail -2
  echo "--- extended"
  lscpu
  g++ --version | head -1; gfortran --version 2>/dev/null | head -1
  uname -a; cat /etc/os-release | head -2
  nvidia-smi -q -d CLOCK | head -40
  nvidia-smi --query-gpu=driver_version,persistence_mode,compute_mode,ecc.mode.current --format=csv
  uptime
  echo "LAPACK_REF_DIR=${LAPACK_REF_DIR:-} OPENBLAS_DIR=${OPENBLAS_DIR:-} EIGEN_DIR=${EIGEN_DIR:-}"
} > "$OUT/machine.txt" 2>&1

if want tests; then
  stamp "GPU tests (bit identity with the CPU core on this GPU)"
  { "$BIN/test_global_path" --forced; "$BIN/test_global_path" --large
    "$BIN/test_multigpu" --small; "$BIN/test_ea" --quick; } 2>&1 | tee "$OUT/tests.txt"
fi
if want rigor; then
  stamp "Ehrlich-Aberth certificate: adversarial families (default and 64-sweep budget)"
  "$BIN/test_ea_rigor" 2>&1 | tee "$OUT/test_ea_rigor_bit_default.txt"
  "$BIN/test_ea_rigor" --max-sweeps 64 2>&1 | tee "$OUT/test_ea_rigor_bit_sweeps64.txt"
  stamp "Ehrlich-Aberth certificate: cost and tightness against the previous certificate"
  "$BIN/bench_ea_rigor" --reps 5 --scales 1e-1,1 --ds 1,1e-4 --csv "$OUT/bench_ea_rigor_bit.csv" 2>&1 | tee "$OUT/bench_ea_rigor_bit.txt"
fi
if want timer; then
  stamp "timer validation"
  "$BIN/timer_check" 2>&1 | tee "$OUT/timer_check.txt"
fi
if want dense; then
  for gen in dpr1 random; do
    stamp "dense n=80 $gen"
    "$BIN/bench_gpu_eigvals_bit" --n 80 --batch 14400 --gen $gen --reps 5 --no-cpu 2>&1 | tee "$OUT/n80_${gen}_bitbuild_gpu.txt"
    "$BIN/bench_gpu_eigvals" --n 80 --batch 14400 --gen $gen --reps 5 --no-cpu --cusolver-count 30 2>&1 | tee "$OUT/n80_${gen}_fma_gpu.txt"
  done
fi
if want sweep; then
  stamp "GPU N sweep (library default policy)"
  "$BIN/bench_gpu_eigvals_bit" --sweep --auto-only --reps 3 2>&1 | tee "$OUT/gpu_sweep_auto.txt"
fi
if want storage; then
  stamp "GPU sweep: shared and global storage x threads per block"
  "$BIN/bench_gpu_eigvals_bit" --sweep --reps 3 2>&1 | tee "$OUT/gpu_sweep_storage.txt"
fi
if want ea; then
  stamp "Ehrlich-Aberth grid (FMA build)"
  rm -f "$OUT/ea_fma.csv" "$OUT/ea_nsweep.csv"
  "$BIN/bench_ea" --csv "$OUT/ea_fma.csv" --dump "$OUT/ea_dump" --dump-count 20 2>&1 | tee "$OUT/ea_fma.txt"
  stamp "Ehrlich-Aberth order sweep"
  "$BIN/bench_ea" --ns 16,32,64,128,256 --bands lin --scales 1e-3,1 --real-fracs 0 --csv "$OUT/ea_nsweep.csv" 2>&1 | tee "$OUT/ea_nsweep.txt"
fi
# fmacost: the parts fmacost_dense, fmacost_ea and fmacost_vf can be run on their own (one container each on the cloud)
if want fmacost || want fmacost_dense; then
  stamp "FMA cost: dense order sweep, FMA build"
  "$BIN/bench_gpu_eigvals" --sweep --auto-only --reps 3 2>&1 | tee "$OUT/gpu_sweep_auto_fma.txt"
  stamp "FMA cost: dense order sweep, bit-identical build"
  "$BIN/bench_gpu_eigvals_bit" --sweep --auto-only --reps 3 2>&1 | tee "$OUT/gpu_sweep_auto_bit.txt"
fi
if want fmacost || want fmacost_ea; then
  for b in fma bit; do
    s=""; [ $b = bit ] && s=_bit
    rm -f "$OUT/ea_$b.csv" "$OUT/ea_nsweep_$b.csv"
    stamp "FMA cost: Ehrlich-Aberth grid, $b build"
    "$BIN/bench_ea$s" --csv "$OUT/ea_$b.csv" 2>&1 | tee "$OUT/ea_$b.txt"
    stamp "FMA cost: Ehrlich-Aberth order sweep, $b build"
    "$BIN/bench_ea$s" --ns 16,32,64,128,256 --bands lin --scales 1e-3,1 --real-fracs 0 --csv "$OUT/ea_nsweep_$b.csv" 2>&1 | tee "$OUT/ea_nsweep_$b.txt"
  done
fi
if want fmacost || want fmacost_vf; then
  VFD=$ROOT/data/vf/dump
  [ -f "$VFD/vf_ieee370_N50_it1.bin" ] || { echo "no VF dumps in $VFD"; exit 3; }
  VF=""
  for ds in ieee370 vfit3 skrf synth; do for it in 1 2 3 4 5; do VF="$VF --vfm $VFD/vf_${ds}_N50_it$it.bin --label vf_${ds}_it$it"; done; done
  for b in fma bit; do
    s=""; [ $b = bit ] && s=_bit
    rm -f "$OUT/vf_summary_$b.csv"
    stamp "FMA cost: VF relocation matrices, $b build"
    "$BIN/bench_ea_eval$s" --reps 5 --csv "$OUT/vf_summary_$b.csv" $VF 2>&1 | tee "$OUT/vf_$b.txt"
  done
fi
if want multigpu; then
  rows=single,virtual,cpu,hybrid
  [ "$(nvidia-smi -L | wc -l)" -gt 1 ] && rows=single,virtual,real,cpu,hybrid
  stamp "multi-GPU scheduler and hybrid CPU+GPU ($rows)"
  "$BIN/bench_multigpu" --rows $rows --batches 14400,7260 --reps 5 2>&1 | tee "$OUT/multigpu_hybrid.txt"
fi
# CPU-side and data stages (scripts/cloud/stages.sh); "all_cloud" = every one of them in the order of the cloud run
CLOUD_STAGES="tools n80cpu cpu cpuscale cpupipe dvbase cputests vfdata eaeval evfam crossfield tines secular dvgpu scatter survey"
case ",$STAGES," in *,all_cloud,*) STAGES="$STAGES,$(echo $CLOUD_STAGES | tr ' ' ',')" ;; esac
for cs in $CLOUD_STAGES laqr0_time laqr0_check; do
  if want $cs; then
    uptime | tee -a "$OUT/progress.log"
    bash "$ROOT/scripts/cloud/stages.sh" "$TAG" "$cs" 2>&1 | tee -a "$OUT/stage_$cs.log"
  fi
done
stamp "done"
