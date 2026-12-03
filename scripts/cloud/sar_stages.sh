#!/usr/bin/env bash
# Cloud stages of the vendor-baseline runs (label "sar"; see scripts/cloud/VENDOR_RUNS.md): cuSOLVER on several streams,
# MAGMA, Tines on the GPU, the cost of the host fallback, and the stages for an H100 or a two-GPU VM.
# Run inside the repository's Docker image on the GPU VM; scripts/cloud/vm_stage.sh passes every stage named sar_* here:
#
#   bash scripts/cloud/sar_stages.sh TAG STAGE            (results in results/TAG/sar/, progress in results/TAG/raw/progress.log)
#
# STAGE
#   sar_build     nvcc builds of bench/bench_vendor_gpu.cu (cuSOLVER) and bench/bench_fallback.cu (reference LAPACK linked) into
#                 build/sar; bench_multigpu comes from scripts/build_linux.sh (the VM build step)
#   sar_famdata   power-system / combustion family files (data/families/*.bin, as the crossfield stage generates them) and their
#                 reference files (families_ref) when missing
#   sar_cusolver  our kernel, cusolverDnXgeev (values only) on S = 1, 4, 8, 16 streams (one host thread per stream, and one
#                 thread for all streams), cusolverDnXsyevBatched on the symmetric parts (upper bound only), at n = 32, 80, 160,
#                 random and DPR1 matrices                                       -> sar/vendor_synth.{csv,txt}
#   sar_cusolver_fam  the same on the application families: power_kundur, power_ieee14, power_ieee39fix, combustion_gri30 and the VF
#                 relocation dumps (ieee370, vfit3, skrf, synth; 5 iterations each); ours and Xgeev  -> sar/vendor_families.{csv,txt}
#   sar_magma     MAGMA (newest release tarball, 2.10.0; 2.9.0 if it is not available) built with CUDA for $ARCH
#                 against the system OpenBLAS (apt libopenblas-dev), then magma_dgeev(MagmaNoVec, MagmaNoVec) in a loop on the same
#                 synthetic sets and families. Skipped with a message (exit 0) if MAGMA does not build. -> sar/magma*.{csv,txt}
#   sar_fallback  batches of 14,400 at n = 80 with 0, 0.01, 0.1, 1 % of the matrices replaced by the non-convergent hard7 cases;
#                 kernel, host interface, pipelined, host DGEEV fallback (reference LAPACK; OpenBLAS as a second row), totals and a
#                 user-level overlap                                             -> sar/fallback.{csv,txt}
#   sar_tines_gpu Kokkos 3.7.02 (CUDA + OpenMP + Serial) and Tines a718f2c built for $ARCH; Tines' GPU Hessenberg + Schur on
#                 the four chemistry/power families (whole files, as the CPU comparison), our kernel on the same batches.
#                 Skipped with a message (exit 0) if the build fails.          -> sar/tines_gpu*.{csv,txt}, tines_gpu_versions.txt
#   sar_multigpu  (2-GPU VM) n = 80 and 160, 1 vs all physical GPUs, chunk-size sweep (tail), hybrid CPU+GPU on all GPUs,
#                 digests of every row against the CPU core                  -> sar/multigpu_real_*.txt
#   sar_h100      extras for an H100 session: cuSOLVER Xgeev / ours at n = 80 (both gens), device facts  -> sar/h100_*.txt
#
# Environment: BIN (default build/linux), WORK (default build/cloud), ARCH (sm_80; sm_90 on H100), SAR_BUDGET (seconds per Xgeev
# row, default 20), MAGMA_VERSION (default 2.10.0), SAR_JOBS (parallel build jobs, default nproc).
set -uo pipefail
TAG=${1:?TAG}
ST=${2:?STAGE}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT" || exit 1
ARCH=${ARCH:-sm_80}
BIN=${BIN:-$ROOT/build/linux}
SB=$ROOT/build/sar
W=${WORK:-$ROOT/build/cloud}
R=$ROOT/results/$TAG
O=$R/sar
RAW=$R/raw
NP=$(nproc)
JOBS=${SAR_JOBS:-$NP}   # parallel build jobs (MAGMA, Kokkos, Tines)
BUDGET=${SAR_BUDGET:-20}
mkdir -p "$O" "$RAW" "$SB" "$W"
stamp() { echo "[$(date +%H:%M:%S)] $1" | tee -a "$RAW/progress.log"; }
INC="-I$ROOT/include -I$ROOT/tests/common -I$ROOT/tests/gpu -I$ROOT/cuda -I$ROOT/bench"
NVCC="nvcc -arch=$ARCH -std=c++17 -O2 $INC -Xcompiler -O2,-ffp-contract=off,-pthread"
KERN=$ROOT/cuda/dgeev_eigvals_batched.cu
PIPE=$ROOT/cuda/dgeev_eigvals_pipeline.cu
FAMS="power_kundur power_ieee14 power_ieee39fix combustion_gri30"
DF=$ROOT/data/families

machine() {
  { date -u +%FT%TZ; nvidia-smi; nvidia-smi --query-gpu=name,clocks.max.sm,clocks.max.mem,power.limit,driver_version --format=csv
    nvidia-smi topo -m 2>/dev/null; lscpu | grep -E 'Model name|^CPU\(s\)'; nvcc --version | tail -2; g++ --version | head -1; uptime; } \
    > "$O/machine_$1.txt" 2>&1
}

st_build() {
  machine build
  stamp "SAR build: bench_vendor_gpu (cuSOLVER), bench_fallback (reference LAPACK)"
  local ok=0
  $NVCC --fmad=false -DBENCH_BITBUILD -o "$SB/bench_vendor_gpu" bench/bench_vendor_gpu.cu "$KERN" -lcusolver &
  if [ -f "${LAPACK_REF_DIR:-/nonexistent}/lib/liblapack.a" ]; then
    $NVCC --fmad=false -DBENCH_BITBUILD -DFALLBACK_LINK_DGEEV -o "$SB/bench_fallback" \
        bench/bench_fallback.cu "$PIPE" "$KERN" "$LAPACK_REF_DIR/lib/liblapack.a" "$LAPACK_REF_DIR/lib/libblas.a" -lgfortran -ldl &
  else
    echo "LAPACK_REF_DIR not set: bench_fallback without a linked DGEEV (use --lapack)"
    $NVCC --fmad=false -DBENCH_BITBUILD -o "$SB/bench_fallback" bench/bench_fallback.cu "$PIPE" "$KERN" -ldl &
  fi
  wait
  for f in bench_vendor_gpu bench_fallback; do [ -x "$SB/$f" ] || { echo "missing $SB/$f"; ok=1; }; done
  [ -x "$BIN/bench_multigpu" ] || sh scripts/build_linux.sh "$ARCH" "$BIN" > "$O/build_linux.log" 2>&1 || ok=1
  ls -l "$SB" | tee "$O/build_sar.txt"
  return $ok
}

need() { [ -x "$SB/$1" ] || st_build || { echo "build failed"; exit 1; }; }

st_famdata() {
  mkdir -p "$DF"
  local missing=0 f
  for f in $FAMS; do [ -f "$DF/$f.bin" ] || missing=1; done
  if [ $missing = 1 ]; then
    stamp "families: install ANDES and Cantera, generate the missing family files (same commands as the crossfield stage)"
    python -m pip install --no-cache-dir -r scripts/families/requirements.txt 2>&1 | tail -3
    ( cd scripts/families || exit 1
      [ -f "$DF/power_kundur.bin" ]    || python gen_power.py --case kundur/kundur_full.xlsx --batch 1000 --out "$DF/power_kundur.bin" 2>&1 | tail -3
      [ -f "$DF/power_ieee14.bin" ]    || python gen_power.py --case ieee14/ieee14_full.xlsx --batch 1000 --out "$DF/power_ieee14.bin" 2>&1 | tail -3
      [ -f "$DF/power_ieee39fix.bin" ] || python gen_power.py --case ieee39/ieee39_full.xlsx --batch 1000 --fix-ieeest --out "$DF/power_ieee39fix.bin" 2>&1 | tail -3
      [ -f "$DF/combustion_gri30.bin" ] || python gen_combustion.py --states 10000 --out "$DF/combustion_gri30.bin" 2>&1 | tail -3 )
  fi
  sha256sum "$DF"/*.bin | tee "$O/families_sha256.txt"
  # reference DGEEV files for the Tines accuracy column (families_ref, built by the tools stage or here)
  if [ ! -x "$W/families_ref" ] && [ -f "${LAPACK_REF_DIR:-/nonexistent}/lib/liblapack.a" ]; then
    g++ -std=c++17 -O2 -ffp-contract=off -pthread -Iinclude -Itests/common -Ibench bench/families_ref.cpp \
        "$LAPACK_REF_DIR/lib/liblapack.a" "$LAPACK_REF_DIR/lib/libblas.a" -lgfortran -o "$W/families_ref"
  fi
  for f in $FAMS; do
    [ -f "$DF/$f.bin" ] && [ -x "$W/families_ref" ] && [ ! -f "$W/$f.ref" ] && "$W/families_ref" "$DF/$f.bin" "$W/$f.ref" --cond 0 > "$O/famref_$f.txt" 2>&1
  done
  return 0
}

st_cusolver() {
  need bench_vendor_gpu
  machine cusolver
  stamp "3.1: ours / cuSOLVER Xgeev on 1, 4, 8, 16 streams / XsyevBatched, n = 32, 80, 160 (budget $BUDGET s per Xgeev row)"
  rm -f "$O/vendor_synth.csv"
  "$SB/bench_vendor_gpu" --ns 32,80,160 --gens random,dpr1 --streams 1,4,8,16 --issue threads,serial --set-size 1000 \
      --budget "$BUDGET" --reps 5 --csv "$O/vendor_synth.csv" 2>&1 | tee "$O/vendor_synth.txt"
}

fam_sets() {  # --set arguments for every family file present and the VF dumps
  local f ds it list
  for f in $FAMS; do [ -f "$DF/$f.bin" ] && printf -- '--set %s:fam:%s ' "$f" "$DF/$f.bin"; done
  for ds in ieee370 vfit3 skrf synth; do
    list=""
    for it in 1 2 3 4 5; do [ -f "data/vf/dump/vf_${ds}_N50_it$it.bin" ] && list="$list${list:+,}data/vf/dump/vf_${ds}_N50_it$it.bin"; done
    [ -n "$list" ] && printf -- '--set vf_%s:vfm:%s ' "$ds" "$list"
  done
}

st_cusolver_fam() {
  need bench_vendor_gpu
  st_famdata
  stamp "3.1 on the application families: ours and Xgeev (1, 4, 8, 16 streams)"
  rm -f "$O/vendor_families.csv"
  # shellcheck disable=SC2046
  "$SB/bench_vendor_gpu" --no-synthetic --solvers ours,xgeev --streams 1,4,8,16 --issue threads --budget "$BUDGET" --reps 5 \
      $(fam_sets) --csv "$O/vendor_families.csv" 2>&1 | tee "$O/vendor_families.txt"
}

st_magma() {
  local v=${MAGMA_VERSION:-2.10.0} M=$W/magma src bld log=$O/magma_build.txt
  mkdir -p "$M"
  stamp "3.1 extended: MAGMA $v (CUDA $ARCH, OpenBLAS), build"
  (
    if ! [ -f /usr/lib/x86_64-linux-gnu/libopenblas.so ]; then
      apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libopenblas-dev
    fi
    ls -l /usr/lib/x86_64-linux-gnu/libopenblas.so* 2>&1
    dpkg -l | grep -i openblas
    cd "$M" || exit 1
    if [ ! -f "magma-$v.tar.gz" ]; then
      curl -fsSL --retry 3 -o "magma-$v.tar.gz" "https://icl.utk.edu/projectsfiles/magma/downloads/magma-$v.tar.gz" || \
        { v=2.9.0; curl -fsSL --retry 3 -o "magma-$v.tar.gz" "https://icl.utk.edu/projectsfiles/magma/downloads/magma-$v.tar.gz"; }
    fi
    sha256sum "magma-$v.tar.gz"
    [ -d "magma-$v" ] || tar -xzf "magma-$v.tar.gz"
    echo "MAGMA_SRC=$M/magma-$v" > "$M/which.txt"
    mkdir -p "build-$v-$ARCH"
    cd "build-$v-$ARCH" || exit 1
    if [ ! -f lib/libmagma.so ]; then
      cmake -G Ninja "../magma-$v" -DCMAKE_BUILD_TYPE=Release -DMAGMA_ENABLE_CUDA=ON -DGPU_TARGET="$ARCH" -DUSE_FORTRAN=OFF \
          -DLAPACK_LIBRARIES=/usr/lib/x86_64-linux-gnu/libopenblas.so -DBUILD_SHARED_LIBS=ON && \
      time ninja -j"$JOBS" magma
    fi
    ls -l lib/libmagma.so
  ) > "$log" 2>&1
  src=$(sed -n 's/^MAGMA_SRC=//p' "$M/which.txt" 2>/dev/null)
  bld=$src/../build-$(basename "$src" | sed 's/^magma-//')-$ARCH
  if [ -z "$src" ] || [ ! -f "$bld/lib/libmagma.so" ]; then
    tail -30 "$log"
    echo "MAGMA build failed: stage sar_magma SKIPPED (log: $log)" | tee "$O/magma_SKIPPED.txt"
    return 0
  fi
  tail -3 "$log"
  stamp "MAGMA: bench_vendor_gpu with -DBENCH_HAVE_MAGMA"
  if ! $NVCC --fmad=false -DBENCH_BITBUILD -DBENCH_HAVE_MAGMA -DADD_ -I"$src/include" -I"$bld/include" -o "$SB/bench_vendor_gpu_magma" \
        bench/bench_vendor_gpu.cu "$KERN" -L"$bld/lib" -lmagma -Xlinker -rpath -Xlinker "$bld/lib" -lcusolver -lcublas -lcusparse \
        > "$O/magma_bench_build.txt" 2>&1; then
    tail -30 "$O/magma_bench_build.txt"
    echo "bench_vendor_gpu_magma did not build: stage sar_magma SKIPPED" | tee "$O/magma_SKIPPED.txt"
    return 0
  fi
  rm -f "$O/magma_SKIPPED.txt" "$O/magma_synth.csv" "$O/magma_families.csv"
  echo "MAGMA $(basename "$src") built for $ARCH against $(readlink -f /usr/lib/x86_64-linux-gnu/libopenblas.so)" | tee "$O/magma_version.txt"
  if [ "${MAGMA_N80:-0}" = 1 ]; then
    local t rc=0
    nproc > "$O/magma80_nproc.txt"
    for t in 1 6 12; do
      stamp "MAGMA dgeev loop, n = 80, OPENBLAS_NUM_THREADS=$t, 5 timed passes"
      rm -f "$O/magma80_blas$t.csv"
      OPENBLAS_NUM_THREADS=$t "$SB/bench_vendor_gpu_magma" --ns 80 --gens random,dpr1 --solvers magma --set-size 1000 --budget "$BUDGET" --reps-single 5 --csv "$O/magma80_blas$t.csv" 2>&1 | tee "$O/magma80_blas$t.txt"
      [ -s "$O/magma80_blas$t.csv" ] || rc=1
    done
    return $rc
  fi
  stamp "MAGMA dgeev loop: n = 32, 80, 160 (OpenBLAS threads: default = all cores)"
  "$SB/bench_vendor_gpu_magma" --ns 32,80,160 --gens random,dpr1 --solvers magma --set-size 1000 --budget "$BUDGET" \
      --csv "$O/magma_synth.csv" 2>&1 | tee "$O/magma_synth.txt"
  stamp "MAGMA dgeev loop, OPENBLAS_NUM_THREADS=1, n = 80"
  OPENBLAS_NUM_THREADS=1 "$SB/bench_vendor_gpu_magma" --ns 80 --gens random,dpr1 --solvers magma --set-size 1000 --budget "$BUDGET" \
      --csv "$O/magma_synth_blas1.csv" 2>&1 | tee "$O/magma_synth_blas1.txt"
  st_famdata
  stamp "MAGMA dgeev loop on the application families"
  # shellcheck disable=SC2046
  "$SB/bench_vendor_gpu_magma" --no-synthetic --solvers magma --budget "$BUDGET" $(fam_sets) \
      --csv "$O/magma_families.csv" 2>&1 | tee "$O/magma_families.txt"
}

st_fallback() {
  need bench_fallback
  machine fallback
  rm -f "$O/fallback.csv"
  : > "$O/fallback.txt"
  for gen in random dpr1; do
    stamp "2.7: fallback cost, n = 80, 14,400 matrices, $gen, reference LAPACK DGEEV"
    "$SB/bench_fallback" --n 80 --batch 14400 --gen $gen --fractions 0,0.0001,0.001,0.01 --reps 5 --threads "$NP" --chunks 8 \
        --csv "$O/fallback.csv" 2>&1 | tee -a "$O/fallback.txt"
  done
  if [ -f "${OPENBLAS_DIR:-/nonexistent}/libscipy_openblas.so" ]; then
    stamp "2.7: the same with OpenBLAS DGEEV (scipy-openblas32)"
    "$SB/bench_fallback" --n 80 --batch 14400 --gen random --fractions 0,0.0001,0.001,0.01 --reps 5 --threads "$NP" --chunks 8 \
        --lapack "$OPENBLAS_DIR/libscipy_openblas.so:scipy_dgeev_" --csv "$O/fallback.csv" 2>&1 | tee -a "$O/fallback.txt"
  fi
}

st_tines_gpu() {
  st_famdata
  need bench_vendor_gpu
  local T=$W/tines_gpu f ref
  stamp "3.3: Kokkos 3.7.02 (CUDA, $ARCH) + Tines a718f2c, build"
  if ! ARCH=$ARCH JOBS=$JOBS bash scripts/families/tines/build_tines_gpu.sh "$T" > "$O/tines_gpu_build.txt" 2>&1; then
    tail -40 "$O/tines_gpu_build.txt"
    echo "Tines GPU build failed: stage sar_tines_gpu SKIPPED (log: $O/tines_gpu_build.txt)" | tee "$O/tines_gpu_SKIPPED.txt"
    return 0
  fi
  rm -f "$O/tines_gpu_SKIPPED.txt" "$O/tines_gpu.csv" "$O/tines_gpu_ours.csv"
  cp "$T/tines_gpu_versions.txt" "$O/"
  : > "$O/tines_gpu.txt"
  for f in $FAMS; do
    [ -f "$DF/$f.bin" ] || { echo "no $f.bin"; continue; }
    ref=(); [ -f "$W/$f.ref" ] && ref=(--ref "$W/$f.ref")
    stamp "Tines GPU on $f (whole file, as the CPU comparison)"
    "$T/bench_tines_gpu" "$DF/$f.bin" "${ref[@]}" --name "$f" --reps 5 --csv "$O/tines_gpu.csv" 2>&1 | tee -a "$O/tines_gpu.txt"
    # our kernel on the same matrices and batch size (--ours-batch 1: exactly the file's matrices)
    "$SB/bench_vendor_gpu" --no-synthetic --solvers ours --ours-batch 1 --reps 5 --set "$f:fam:$DF/$f.bin" \
        --csv "$O/tines_gpu_ours.csv" 2>&1 | tee -a "$O/tines_gpu.txt"
  done
}

st_multigpu() {
  machine multigpu
  [ -x "$BIN/bench_multigpu" ] || sh scripts/build_linux.sh "$ARCH" "$BIN" > "$O/build_linux.log" 2>&1
  local vis
  vis=$(nvidia-smi -L | wc -l)
  stamp "3.6: multi-GPU on $vis physical GPUs, n = 80 and 160 (digests against the CPU core)"
  for n in 80 160; do
    "$BIN/bench_multigpu" --n $n --rows single,real,chunks,cpu,hybrid,hybrid_real --batches 14400 --reps 5 --digest \
        --chunk-sweep 0,128,256,512,1024,2048 2>&1 | tee "$O/multigpu_real_n$n.txt"
  done
  stamp "3.6: random matrices, n = 80"
  "$BIN/bench_multigpu" --n 80 --gen random --rows single,real,chunks --batches 14400,7260 --reps 5 --digest \
      --chunk-sweep 0,256,1024 2>&1 | tee "$O/multigpu_real_random_n80.txt"
  { echo "digest rows equal to the CPU core: $(grep -h '^digest .* same as CPU' "$O"/multigpu_real_*.txt | grep -c .)"
    echo "digest rows DIFFERENT from the CPU core: $(grep -h '^digest .* DIFFERENT as CPU' "$O"/multigpu_real_*.txt | grep -c .)"
    grep -h '^digest' "$O"/multigpu_real_*.txt | grep -o 'B=[ 0-9]* [0-9a-f]\{16\}' | sort | uniq -c; } | tee "$O/multigpu_digest_summary.txt"
}

st_h100() {
  need bench_vendor_gpu
  machine h100
  stamp "3.4 extras: device facts, ours and Xgeev at n = 80"
  "$SB/bench_vendor_gpu" --ns 80 --gens random,dpr1 --solvers ours,xgeev,syevbatched --streams 1,4,8,16 --issue threads \
      --budget "$BUDGET" --reps 5 --csv "$O/h100_vendor_n80.csv" 2>&1 | tee "$O/h100_vendor_n80.txt"
}

# The order-80 vendor rows of the paper's Table tab:vendor with five timed passes of each one-matrix-per-call solver.
st_vendor80() {
  need bench_vendor_gpu
  machine vendor80
  stamp "order 80: ours and Xgeev (1 and 8 streams), 5 timed passes per row"
  rm -f "$O/vendor80.csv"
  "$SB/bench_vendor_gpu" --ns 80 --gens random,dpr1 --solvers ours,xgeev --streams 1,8 --issue threads --set-size 1000 --budget "$BUDGET" --reps 5 --reps-single 5 --csv "$O/vendor80.csv" 2>&1 | tee "$O/vendor80.txt"
}

# MAGMA at order 80 only, with 1, 6 and 12 OpenBLAS threads and 5 timed passes. Self-contained: it installs OpenBLAS and builds
# MAGMA in its own container (each stage gets a fresh one), through the build part of st_magma.
st_magma80() {
  MAGMA_N80=1
  st_magma
}

case "$ST" in
  sar_vendor80|sar_magma80|sar_build|sar_famdata|sar_cusolver|sar_cusolver_fam|sar_magma|sar_fallback|sar_tines_gpu|sar_multigpu|sar_h100)
    fn="st_${ST#sar_}"
    stamp "stage $ST begins"; "$fn"; rc=$?; stamp "stage $ST ends (exit $rc)"; exit $rc ;;
  *) echo "unknown stage $ST"; exit 2 ;;
esac
