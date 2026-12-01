#!/usr/bin/env bash
# Reproduces the dense-path validation (results/dense_validation/) on a CPU-only machine
# (the GPU rows need scripts/build.ps1 + tests/validation/dense_gpu_run.cu; step 6 below).
#
#   LAPACK_REF_DIR=/path/to/lapack-ref-build MATGEN_DIR=/path/to/lapack-3.12.1/TESTING/MATGEN \
#       scripts/run_dense_validation.sh [WORKDIR]
#
# Needs: g++ and gfortran (same toolchain as the reference LAPACK build, which must use -ffp-contract=off),
# python3 with numpy, scipy, mpmath, pandas. Network access for the NEP collection files (cached in WORKDIR/nep).
# Runtime: about 15 minutes on 8 cores (the mpmath references dominate); the timing step wants a quiet machine.
set -euo pipefail
: "${LAPACK_REF_DIR:?set LAPACK_REF_DIR}" "${MATGEN_DIR:?set MATGEN_DIR}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
W="${1:-$ROOT/build/dense_validation}"
OUT="$ROOT/results/dense_validation"
mkdir -p "$W/mat" "$W/named" "$W/out_types" "$W/out_named" "$OUT" "$OUT/bit_identity"

make -C "$ROOT/tests/validation" LAPACK_REF_DIR="$LAPACK_REF_DIR" MATGEN_DIR="$MATGEN_DIR" all
B="$ROOT/tests/validation/build"

# 1. inputs: the 21 DDRVEV matrix types (3 repetitions, 7 orders) and the named matrices
"$B/gen_lapack_types" "$W/mat" 3 5 10 16 35 80 100 128
python3 "$ROOT/scripts/dense_gen_named.py" "$W/named" "$W/nep"

# 2. port vs Fortran (bit identity, DCHKHS-style ratios, eigenvalue dumps)
rm -f "$W/out_types/dense_validate_summary.csv" "$W/out_named/dense_validate_summary.csv"
"$B/dense_validate" "$W/out_types" "$W"/mat/lapack_types_n*.bin       | tee "$OUT/dense_validate_types.txt"
"$B/dense_validate" "$W/out_named" "$W"/named/named_*.bin            | tee "$OUT/dense_validate_named.txt"
cp "$W/out_types/dense_validate_summary.csv" "$OUT/dense_validate_types.csv"
cp "$W/out_named/dense_validate_summary.csv" "$OUT/dense_validate_named.csv"

# 2b. order sweep: the documented orders x families x replicates (tests/validation/order_sweep.cpp), log in results/dense_validation
"$B/order_sweep" --out "$OUT/order_sweep_full" | tail -3

# 3. backward error eta, forward error against kappa*u*||A||, mpmath references
python3 "$ROOT/scripts/dense_validation_analysis.py" "$W/mat"   "$W/out_types" "$OUT/accuracy_types.csv" --mp-big 21 --procs 8
python3 "$ROOT/scripts/dense_validation_analysis.py" "$W/named" "$W/out_named" "$OUT/accuracy_named.csv" --mp-max 100 --procs 8

# 4. Fortran DGEBAL->DGEHD2->DLAHQR baseline timing (quiet machine!)
for g in random_normal dpr1_lin_s1_d1; do
  "$B/bench_dense_baseline" --gen $g --reps 7 --budget 1.0 --csv "$OUT/baseline_$g.csv"
done | tee "$OUT/baseline_timing.txt"

# 5. DPR1 conditioning scatter (3.5)
"$B/dpr1_conditioning" "$ROOT/results/raw/ea_dump" "$OUT/dpr1_conditioning.csv"
python3 "$ROOT/scripts/dense_conditioning_scatter.py" "$OUT/dpr1_conditioning.csv" "$ROOT/results/ea_truth.csv" \
        "$ROOT/results/raw/ea_fma.csv" "$OUT/dpr1_scatter"

# 6. bit identity across GCC flags (MSVC: scripts/dense_bit_variants_msvc.bat WORKDIR WORKDIR/all_inputs.txt;
#    GPU: build tests/validation/dense_gpu_run.cu with nvcc --fmad=false and run it with --no-families --list WORKDIR/all_inputs.txt;
#    compare the dumps with scripts/dense_dump_diff.py or cmp)
bash "$ROOT/scripts/dense_bit_variants.sh" "$W/variants" "$W"/mat/lapack_types_n{5,10,16,35,80,100}.bin "$W"/named/named_*.bin
cp "$W/variants/variants.txt" "$OUT/bit_identity/gcc_variants.txt"

# 7. OpenBLAS DGEEV and OpenBLAS DGEBAL+DGEHRD+DLAHQR next to the port (needs the scipy-openblas32 wheel, see bench/Makefile):
#    bench/build/bench_cpu --n 80 --batch 1000 --gen dpr1_lin_s1_d1 --impl ours,ref,openblas,openblas_lahqr --threads 1 --csv "$OUT/openblas_pipeline.csv"
echo "done; outputs in $OUT"
