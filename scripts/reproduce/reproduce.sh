#!/usr/bin/env bash
# One entry point for the reproduction of the reported results (Linux; Windows: scripts/reproduce/reproduce.ps1).
#
#   scripts/reproduce/reproduce.sh list                 table of result -> command -> raw data -> runtime -> criterion
#   scripts/reproduce/reproduce.sh env                  record toolchain, hardware and library versions
#   scripts/reproduce/reproduce.sh verify [--full]      the GPU-free route (bit identity and accuracy, no GPU needed)
#   scripts/reproduce/reproduce.sh build                build the GPU programs (ARCH=sm_80 by default; sm_89 for an RTX 4070 SUPER)
#   scripts/reproduce/reproduce.sh run ID               run one item of the table (ids: see 'list')
#   scripts/reproduce/reproduce.sh compare ID           compare the fresh results of ID with the committed raw data
#
# Environment:
#   TAG             results of the GPU stages go to results/$TAG/raw (default: repro; never the committed a100 or raw)
#   ARCH            nvcc architecture (default sm_80)
#   LAPACK_REF_DIR  reference LAPACK 3.12 build (lib/liblapack.a, lib/libblas.a), compiled with -ffp-contract=off
#   MATGEN_DIR      TESTING/MATGEN of the LAPACK 3.12 source
#   OPENBLAS_DIR    directory of libscipy_openblas (scipy-openblas32 wheel), EIGEN_DIR  directory containing Eigen/
#   PYTHON          python interpreter (default python3)
# In the Docker/Apptainer image (see the Dockerfile) all of these are preset.
#
# Replication criteria: results of correctness and bit-identity checks must match bit for bit; timings must agree
# within the tolerance in the table of 'list' (run-to-run spread observed here: GPU kernels under 2%, CPU under
# load up to 40%). A timing on a different GPU model than the committed one is a new measurement, not a replication.
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
TAG=${TAG:-repro}
ARCH=${ARCH:-sm_80}
PY=${PYTHON:-}
[ -n "$PY" ] || { command -v python3 >/dev/null 2>&1 && PY=python3 || PY=python; }
BIN=${BIN:-$ROOT/build/linux}
LOGDIR=$ROOT/results/repro/$TAG
mkdir -p "$LOGDIR"
cd "$ROOT" || exit 1

usage() { sed -n '2,20p' "$0"; exit 2; }

cmd_list() {
  # column -t is not everywhere; print records instead of a wide table
  awk -F'\t' 'NR > 1 { printf "%-16s %s\n", $1, $2; printf "%16s   hardware: %s; runtime: %s\n", "", $3, $6;
                       printf "%16s   command:  %s\n", "", $4; printf "%16s   raw data: %s\n", "", $5;
                       printf "%16s   criterion: %s\n\n", "", $7 }' "$ROOT/scripts/reproduce/items.tsv"
}

cmd_env() {
  {
    echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
    uname -a
    command -v lscpu >/dev/null 2>&1 && lscpu | grep -E 'Model name|^CPU\(s\)'
    command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit --format=csv
    command -v nvcc >/dev/null 2>&1 && nvcc --version | tail -2
    g++ --version | head -1
    command -v gfortran >/dev/null 2>&1 && gfortran --version | head -1
    "$PY" --version
    "$PY" -c "import mpmath, numpy, scipy; print('mpmath', mpmath.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__)" 2>&1
    echo "LAPACK_REF_DIR=${LAPACK_REF_DIR:-} MATGEN_DIR=${MATGEN_DIR:-} OPENBLAS_DIR=${OPENBLAS_DIR:-} EIGEN_DIR=${EIGEN_DIR:-}"
  } 2>&1 | tee "$LOGDIR/environment.txt"
}

need_gpu() { command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1 || { echo "this item needs an NVIDIA GPU"; exit 3; }; }
need_ref() { [ -n "${LAPACK_REF_DIR:-}" ] && [ -f "$LAPACK_REF_DIR/lib/liblapack.a" ] || { echo "set LAPACK_REF_DIR"; exit 3; }; }
gpu_stage() { need_gpu; ARCH=$ARCH BIN=$BIN sh "$ROOT/scripts/run_gpu_benchmarks.sh" "$TAG" "$1" 2>&1 | tee "$LOGDIR/$1.log"; }

cmd_build() { need_gpu; sh "$ROOT/scripts/build_linux.sh" "$ARCH" "$BIN"; }

run_cpu_bench() {
  need_ref
  make -C "$ROOT/bench" LAPACK_REF_DIR="$LAPACK_REF_DIR" OPENBLAS_DIR="${OPENBLAS_DIR:-}" EIGEN_DIR="${EIGEN_DIR:-}" all || exit 1
  local raw=$ROOT/results/$TAG/raw; mkdir -p "$raw"
  export OPENBLAS_NUM_THREADS=1
  "$ROOT/bench/build/bench_cpu" --ns 16,32,48,64,80,128,200,400 --flop-batch --gen dpr1_lin_s1_d1 --impl ours,ref,openblas,eigen \
      --threads 1,0 --csv "$raw/cpu_sweep.csv" 2>&1 | tee "$raw/cpu_sweep.txt"
  "$ROOT/bench/build/bench_cpu" --n 80 --batch 14400 --gen random --impl ours,ref,openblas,eigen \
      --threads 1,0 --csv "$raw/cpu_random80.csv" 2>&1 | tee "$raw/cpu_random80.txt"
}

run_families() {
  # Linux counterpart of scripts/families/run_families.ps1. Needs ANDES and Cantera (scripts/families/requirements.txt),
  # network access for the MPSolve checkout, a GPU, and LAPACK_REF_DIR. Not exercised on Linux by the author.
  need_gpu; need_ref
  local d=$ROOT/data/families w=$ROOT/build/families out=$ROOT/results/$TAG/families; mkdir -p "$d" "$w" "$out"
  [ -f "$d/power_kundur.bin" ]    || "$PY" scripts/families/gen_power.py --case kundur/kundur_full.xlsx --batch 1000 --out "$d/power_kundur.bin"
  [ -f "$d/power_ieee14.bin" ]    || "$PY" scripts/families/gen_power.py --case ieee14/ieee14_full.xlsx --batch 1000 --out "$d/power_ieee14.bin"
  [ -f "$d/power_ieee39fix.bin" ] || "$PY" scripts/families/gen_power.py --case ieee39/ieee39_full.xlsx --batch 1000 --fix-ieeest --out "$d/power_ieee39fix.bin"
  [ -f "$d/combustion_gri30.bin" ] || "$PY" scripts/families/gen_combustion.py --states 10000 --out "$d/combustion_gri30.bin"
  bash scripts/families/fetch_secsolve.sh "$w"
  g++ -std=c++17 -O2 -ffp-contract=off -pthread -Iinclude -Itests/common -Ibench bench/families_ref.cpp \
      "$LAPACK_REF_DIR/lib/liblapack.a" "$LAPACK_REF_DIR/lib/libblas.a" -lgfortran -o "$w/families_ref" || exit 1
  nvcc -arch="$ARCH" -std=c++17 -O2 --fmad=false -DBENCH_BITBUILD -Iinclude -Icuda -Itests/common -Itests/gpu -Ibench \
      -Xcompiler -O2,-ffp-contract=off,-pthread -o "$w/bench_families" bench/bench_families.cu \
      cuda/dpr1_eigvals_ea.cu cuda/dpr1_eigvals_driver.cu cuda/dgeev_eigvals_batched.cu || exit 1
  rm -f "$out/families_dense_bit.csv" "$out/families_secular_bit.csv"
  for f in power_kundur power_ieee14 power_ieee39fix combustion_gri30; do
    [ -f "$w/$f.ref" ] || "$w/families_ref" "$d/$f.bin" "$w/$f.ref" --cond 50 | tee "$out/ref_$f.txt"
    "$w/bench_families" --dense "$d/$f.bin" --ref "$w/$f.ref" --name "$f" --csv "$out/families_dense_bit.csv" \
        --eig "$w/$f.bit.eig" | tee "$out/dense_bit_$f.txt"
  done
  for s in "$w"/secsolve/*.sec; do
    r="${s%.sec}.ref.csv"; extra=""; [ -f "$r" ] && extra="--ref $r"
    "$w/bench_families" --secular "$s" --batch 1000 --csv "$out/families_secular_bit.csv" $extra | tee -a "$out/secular_bit.txt"
  done
}

cmd_run() {
  local id=${1:-}; [ -n "$id" ] || usage
  case "$id" in
    verify-gpu-free) bash "$ROOT/scripts/reproduce/verify_gpu_free.sh" --quick ;;
    cpu-tests)       need_ref; make -C "$ROOT/tests" LAPACK_REF_DIR="$LAPACK_REF_DIR" test 2>&1 | tee "$LOGDIR/cpu-tests.log" ;;
    dense-validation) need_ref; LAPACK_REF_DIR=$LAPACK_REF_DIR MATGEN_DIR=${MATGEN_DIR:?set MATGEN_DIR} bash "$ROOT/scripts/run_dense_validation.sh" 2>&1 | tee "$LOGDIR/dense-validation.log" ;;
    bit-variants)    echo "see scripts/run_dense_validation.sh step 6 (needs the inputs of that run): bash scripts/dense_bit_variants.sh WORKDIR INPUT.bin..."; exit 2 ;;
    gpu-tests)       gpu_stage tests ;;
    rigor)           gpu_stage rigor ;;
    n80)             gpu_stage dense; run_cpu_bench ;;
    cpu-bench)       run_cpu_bench ;;
    gpu-sweep)       gpu_stage sweep ;;
    ea-timing)       gpu_stage ea ;;
    ea-truth)        "$PY" -I "$ROOT/scripts/ea_truth.py" "$ROOT/results/raw/ea_dump" "$LOGDIR/ea_truth.csv" --per-config 5 ;;
    hybrid)          gpu_stage multigpu ;;
    families)        run_families ;;
    vf)              sh "$ROOT/scripts/vf/run_all.sh" ;;
    timer)           gpu_stage timer ;;
    figures)         "$PY" "$ROOT/scripts/figures/make_figures.py" && "$PY" "$ROOT/scripts/figures/derive_numbers.py" ;;
    a100-cloud)      SPOT=${SPOT:-1} bash "$ROOT/scripts/gcp_run.sh" ;;
    cloud-full)      SPOT=${SPOT:-1} MODE=docker TAG=${TAG:-a100_full} STAGES=${STAGES:-tests,dense,sweep,storage,ea,multigpu,rigor,timer,tools,n80cpu,cpu,cpuscale,cpupipe,dvbase,cputests,vfdata,eaeval,evfam,crossfield,secular,tines,dvgpu,scatter,survey} bash "$ROOT/scripts/gcp_run.sh" ;;
    *) echo "unknown item '$id'"; cmd_list; exit 2 ;;
  esac
}

cmd_compare() {
  local id=${1:-}; [ -n "$id" ] || usage
  local fresh=$ROOT/results/$TAG/raw ref=$ROOT/results/a100/raw
  case "$id" in
    ea-timing)
      "$PY" scripts/reproduce/compare_csv.py csv "$fresh/ea_fma.csv" "$ref/ea_fma.csv" --key n,family,build \
          --exact status1,status2,flagged,sweeps_med,sweeps_max --timing-cols us_ea_cert,us_ea_nocert,us_dense,us_combined --timing-rtol 0.10
      "$PY" scripts/reproduce/compare_csv.py csv "$fresh/ea_nsweep.csv" "$ref/ea_nsweep.csv" --key n,family,build \
          --exact status1,status2,flagged --timing-cols us_ea_cert,us_ea_nocert,us_dense,us_combined --timing-rtol 0.10 ;;
    cpu-bench)
      "$PY" scripts/reproduce/compare_csv.py csv "$fresh/cpu_sweep.csv" "$ROOT/results/raw/cpu_sweep.csv" --key gen,n,impl,threads \
          --timing-cols ms_median,ms_min,ms_max,us_per_matrix,speedup_vs_ref --timing-rtol 0.25 ;;
    *) echo "no automatic comparison for '$id': compare $fresh with the committed raw data listed by 'list' by eye or with scripts/reproduce/compare_csv.py"; exit 2 ;;
  esac
}

sub=${1:-}
[ $# -gt 0 ] && shift
case "$sub" in
  list)    cmd_list ;;
  env)     cmd_env ;;
  verify)  bash "$ROOT/scripts/reproduce/verify_gpu_free.sh" "$@" ;;
  build)   cmd_build ;;
  run)     cmd_run "$@" ;;
  compare) cmd_compare "$@" ;;
  *)       usage ;;
esac
