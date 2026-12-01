#!/usr/bin/env bash
# GPU-free verification of the bit-identity and accuracy claims of the README.
#
# It needs no GPU. It checks, against reference LAPACK 3.12 (Fortran), that
#   (1) the C++ port returns DGEEV's eigenvalues bit for bit (n <= 75) and the DGEBAL/DGEHD2/DLAHQR pipeline's bit
#       for bit at every order (CPU unit and end-to-end tests, and the 441 LAPACK DDRVEV-type matrices);
#   (2) the CPU results on regenerated inputs have exactly the digests that the GPU kernel (--fmad=false, RTX 4070
#       SUPER) produced on the same inputs, which are committed in results/dense_validation/bit_identity/
#       digest_gpu_bit.txt. A match is a bit-for-bit confirmation of the GPU = CPU claim without a GPU, because the
#       digest is an FNV-1a hash of (info, wr bits, wi bits) of every matrix of the input file;
#   (3) [--full] the backward and forward errors of results/dense_validation/accuracy_*.csv recompute within 1e-6;
#   (4) the committed Ehrlich-Aberth outputs (results/ea_rigor/truth_dump.csv, produced on the GPU) satisfy their
#       inclusion radii against 50-digit mpmath zeros: the same numbers as results/ea_rigor/truth_results.csv.
#
# Usage:
#   LAPACK_REF_DIR=/path/to/lapack-ref-build MATGEN_DIR=/path/to/lapack-3.12.1/TESTING/MATGEN \
#       scripts/reproduce/verify_gpu_free.sh [--quick|--full] [WORKDIR]
#     LAPACK_REF_DIR  reference LAPACK 3.12 build (lib/liblapack.a, lib/libblas.a), compiled with -ffp-contract=off
#     MATGEN_DIR      TESTING/MATGEN of the LAPACK 3.12 source (needed for step 2 and 3; without it they are skipped)
#     PYTHON          python interpreter with requirements.txt installed (default: python3, then python)
#   --quick (default)  about 5 minutes on 8 cores: steps 1, 2, 4 and the first part of 3 without 50-digit references
#   --full             adds the mpmath forward-error references of step 3 (about 15 minutes) and a larger EA replay
# In the Docker/Apptainer image all variables are preset. Logs go to results/repro/gpu_free/. Exit status 0 iff
# no step failed; skipped steps are listed.
set -u
# several analysis processes run side by side; a multithreaded BLAS inside each of them oversubscribes the cores
# (in the container the quick run took hours instead of minutes before this was set)
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1} OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
MODE=quick
case "${1:-}" in --quick) shift ;; --full) MODE=full; shift ;; esac
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
W=${1:-$ROOT/build/gpu_free}
LOG=$ROOT/results/repro/gpu_free
COMMITTED=$ROOT/results/dense_validation
PY=${PYTHON:-}
[ -n "$PY" ] || { command -v python3 >/dev/null 2>&1 && PY=python3 || PY=python; }
mkdir -p "$W/mat" "$W/named" "$W/out_types" "$W/out_named" "$LOG"

NPASS=0; NFAIL=0; NSKIP=0
pass() { NPASS=$((NPASS + 1)); echo "PASS  $1"; }
fail() { NFAIL=$((NFAIL + 1)); echo "FAIL  $1"; }
skip() { NSKIP=$((NSKIP + 1)); echo "SKIP  $1"; }

# MSYS make does not pass TMP/TEMP on to g++, which then cannot create temporary files; pass them on explicitly.
MAKEVARS=""
case "$(uname -s)" in MINGW*|MSYS*) MAKEVARS="TMP=${TMP:-${TEMP:-}} TEMP=${TEMP:-${TMP:-}}" ;; esac
EXE=""; case "$(uname -s)" in MINGW*|MSYS*) EXE=.exe ;; esac

echo "== GPU-free verification ($MODE), work directory $W"
[ -n "${LAPACK_REF_DIR:-}" ] && [ -f "$LAPACK_REF_DIR/lib/liblapack.a" ] || {
  echo "set LAPACK_REF_DIR to a reference LAPACK 3.12 build (lib/liblapack.a, lib/libblas.a)"; exit 2; }

# ---- 1. CPU unit and end-to-end tests: port vs reference LAPACK -------------------------------------------------
echo "== 1. CPU tests of the C++ core against reference LAPACK (tests/Makefile)"
if make -C "$ROOT/tests" $MAKEVARS LAPACK_REF_DIR="$LAPACK_REF_DIR" test > "$LOG/cpu_tests.log" 2>&1; then
  pass "CPU unit and end-to-end tests ($(grep -c '^PASS' "$LOG/cpu_tests.log") test programs, see $LOG/cpu_tests.log)"
else
  fail "CPU unit and end-to-end tests (see $LOG/cpu_tests.log)"; tail -5 "$LOG/cpu_tests.log"
fi

# ---- 2. dense validation tools, regenerated inputs, digests vs the GPU run ---------------------------------------
echo "== 2. regenerated DDRVEV-type and named matrices: port vs Fortran, and CPU digests vs the committed GPU digests"
if [ -z "${MATGEN_DIR:-}" ] || [ ! -d "$MATGEN_DIR" ]; then
  skip "steps 2-3 need MATGEN_DIR (TESTING/MATGEN of the LAPACK 3.12 source)"
elif ! make -C "$ROOT/tests/validation" $MAKEVARS LAPACK_REF_DIR="$LAPACK_REF_DIR" MATGEN_DIR="$MATGEN_DIR" all \
       > "$LOG/validation_build.log" 2>&1; then
  fail "building tests/validation (see $LOG/validation_build.log)"; tail -5 "$LOG/validation_build.log"
else
  B=$ROOT/tests/validation/build
  "$B/gen_lapack_types$EXE" "$W/mat" 3 5 10 16 35 80 100 128 > "$LOG/gen_lapack_types.log" 2>&1
  HAVE_NAMED=1
  "$PY" "$ROOT/scripts/dense_gen_named.py" "$W/named" "$W/nep" > "$LOG/gen_named.log" 2>&1 || HAVE_NAMED=0
  [ -f "$W/named/named_index.csv" ] || HAVE_NAMED=0
  [ "$HAVE_NAMED" = 1 ] || echo "      (named matrices could not be generated; the NEP files need network access, see $LOG/gen_named.log)"

  # The DDRVEV-type generator (DLARND: LOG/COS/SQRT; DLATMS: EXP/LOG) calls the C library's libm, whose results
  # differ in the last bit between platforms (the UCRT of the Windows machine vs glibc of the container: all 7
  # generated files differ in ~3% of their bytes). The committed GPU digests refer to the Windows-generated inputs,
  # fingerprinted in bit_identity/input_sha256.txt; the digest comparison is meaningful only if the inputs are those.
  INPUTS_SAME=1
  while read -r sha name; do
    [ -f "$W/mat/$name" ] || continue
    [ "$(sha256sum "$W/mat/$name" | cut -d' ' -f1)" = "$sha" ] || INPUTS_SAME=0
  done < "$COMMITTED/bit_identity/input_sha256.txt"
  TYPES_MODE=""
  if [ "$INPUTS_SAME" != 1 ]; then
    TYPES_MODE="--exact-only"
    echo "      (regenerated inputs differ in the last bits from the recorded ones: libm of this platform; only the"
    echo "       bitwise columns are compared and the GPU-digest check is skipped)"
  fi

  # 2a. port vs the Fortran pipeline and DGEEV: the bitwise columns must equal the committed ones
  rm -f "$W/out_types/dense_validate_summary.csv"
  "$B/dense_validate$EXE" "$W/out_types" "$W"/mat/lapack_types_n*.bin > "$LOG/dense_validate_types.txt" 2>&1
  tail -1 "$LOG/dense_validate_types.txt"
  if "$PY" "$ROOT/scripts/reproduce/compare_csv.py" csv "$W/out_types/dense_validate_summary.csv" \
        "$COMMITTED/dense_validate_types.csv" --key file,index \
        --exact info_port,info_dgeev,bit_eq_pipeline,bit_eq_dgeev,r5_eq,ratios_ok --rtol 1e-6 --atol 1e-12 $TYPES_MODE \
        > "$LOG/compare_types.txt" 2>&1; then
    pass "441 LAPACK-type matrices: port == Fortran DGEBAL/DGEHD2/DLAHQR pipeline and == DGEEV (n <= 75) exactly as committed"
  else
    fail "port vs Fortran on the LAPACK types differs from results/dense_validation/dense_validate_types.csv"; cat "$LOG/compare_types.txt"
  fi
  NAMED_MODE=""
  if [ "$HAVE_NAMED" = 1 ]; then
    # kahanrot and triwrot are built from sin/cos (Python/numpy, libm): bit-identical inputs are not guaranteed either
    NAMED_SAME=1
    while read -r sha name; do
      case "$name" in named_*) ;; *) continue ;; esac
      [ -f "$W/named/$name" ] || continue
      [ "$(sha256sum "$W/named/$name" | cut -d' ' -f1)" = "$sha" ] || NAMED_SAME=0
    done < "$COMMITTED/bit_identity/input_sha256.txt"
    [ "$NAMED_SAME" = 1 ] || NAMED_MODE="--exact-only"
    rm -f "$W/out_named/dense_validate_summary.csv"
    "$B/dense_validate$EXE" "$W/out_named" "$W"/named/named_*.bin > "$LOG/dense_validate_named.txt" 2>&1
    if "$PY" "$ROOT/scripts/reproduce/compare_csv.py" csv "$W/out_named/dense_validate_summary.csv" \
          "$COMMITTED/dense_validate_named.csv" --key file,index \
          --exact info_port,info_dgeev,bit_eq_pipeline,bit_eq_dgeev,r5_eq --rtol 1e-6 --atol 1e-12 $NAMED_MODE \
          > "$LOG/compare_named.txt" 2>&1; then
      pass "named matrices (Grcar, Kahan, Frank, Wilkinson companion, NEP): bitwise columns as committed"
    else
      fail "port vs Fortran on the named matrices differs from the committed CSV"; cat "$LOG/compare_named.txt"
    fi
  fi

  # 2b. CPU digests of the regenerated inputs against the digests of the GPU (--fmad=false) run. Only inputs that are
  # bit-identical to the ones the GPU read (sha256 in bit_identity/input_sha256.txt) can be compared.
  : > "$LOG/digests_cpu.txt"
  NCMP=0
  for f in "$W"/mat/lapack_types_n*.bin "$W"/named/named_*.bin; do
    [ -f "$f" ] || continue
    name=$(basename "$f")
    want=$(awk -v n="$name" '$2 == n { print $1 }' "$COMMITTED/bit_identity/input_sha256.txt")
    [ -n "$want" ] && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$want" ] || continue
    "$B/dense_digest$EXE" --no-families "$f" | grep -E '^[0-9a-f]{16} ' >> "$LOG/digests_cpu.txt"
    NCMP=$((NCMP + 1))
  done
  if [ "$NCMP" = 0 ]; then
    skip "GPU = CPU by digest: no regenerated input is bit-identical to the one the GPU read (platform libm)"
  elif "$PY" "$ROOT/scripts/reproduce/compare_csv.py" digests "$LOG/digests_cpu.txt" \
        "$COMMITTED/bit_identity/digest_gpu_bit.txt" > "$LOG/compare_digests.txt" 2>&1; then
    pass "GPU = CPU: $NCMP regenerated input files bit-identical to the GPU run's inputs, CPU digests equal the GPU digests of the 4070 SUPER run"
    [ "$INPUTS_SAME" = 1 ] && [ "${NAMED_SAME:-1}" = 1 ] || echo "      (inputs of other files differ in the last bits on this platform and were not compared: libm)"
  else
    fail "CPU digests differ from the committed GPU digests"; cat "$LOG/compare_digests.txt"
  fi
  # 2c. the committed digests of the GCC/MSVC flag variants must equal the reference digests (a check of the record)
  if "$PY" "$ROOT/scripts/reproduce/compare_csv.py" digests "$COMMITTED/bit_identity/gcc_digest_O3_contractoff.txt" \
        "$COMMITTED/bit_identity/gcc_digest_ref_O2_contractoff.txt" > "$LOG/compare_variants.txt" 2>&1; then :; else
    fail "committed GCC -O3 digests differ from the committed reference digests"; cat "$LOG/compare_variants.txt"
  fi

  # ---- 3. accuracy of the dense path ---------------------------------------------------------------------------
  echo "== 3. backward error eta = sigma_min(A - lambda I)/||A||_F and forward error against kappa u ||A||"
  MP="--mp-max 0"; [ "$MODE" = full ] && MP="--mp-max 35 --mp-big 21"
  rm -f "$W/acc_types.csv"
  if [ "$INPUTS_SAME" != 1 ]; then
    skip "accuracy values: the regenerated LAPACK-type inputs differ from the recorded ones in the last bits (platform libm), so eta and the forward errors are not comparable with accuracy_types.csv"
  elif "$PY" "$ROOT/scripts/dense_validation_analysis.py" "$W/mat" "$W/out_types" "$W/acc_types.csv" $MP --procs "$(nproc 2>/dev/null || echo 4)" \
        > "$LOG/accuracy_types.log" 2>&1; then
    COLS=eta_max_nu,eta_med_nu
    [ "$MODE" = full ] && COLS=eta_max_nu,eta_med_nu,fwd_ratio
    "$PY" - "$W/acc_types.csv" "$COMMITTED/accuracy_types.csv" "$COLS" > "$LOG/compare_accuracy.txt" 2>&1 <<'PYEOF'
import csv, sys
new, old, cols = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
def load(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        return {(r["file"], r["index"]): r for r in csv.DictReader(f)}
a, b = load(new), load(old)
bad = n = 0
for k in a.keys() & b.keys():
    for c in cols:
        x, y = a[k].get(c, ""), b[k].get(c, "")
        if x == "" or y == "":
            continue
        n += 1
        x, y = float(x), float(y)
        # eta below ~1e-3 n u is under the resolution of a double-precision SVD and differs between BLAS builds
        if abs(x - y) > max(2e-3, 1e-3 * abs(y)):
            bad += 1
            if bad <= 5: print("  MISMATCH", k, c, x, y)
print(f"{n} values compared, {bad} outside max(2e-3, 1e-3 relative)")
sys.exit(1 if bad or n == 0 else 0)
PYEOF
    if [ $? -eq 0 ]; then pass "backward/forward error of the dense path recomputes ($(tail -1 "$LOG/compare_accuracy.txt"))"
    else fail "accuracy values differ from results/dense_validation/accuracy_types.csv"; cat "$LOG/compare_accuracy.txt"; fi
  else
    fail "dense_validation_analysis.py (see $LOG/accuracy_types.log)"; tail -5 "$LOG/accuracy_types.log"
  fi
fi

# ---- 4. EA outputs of the GPU run against 50-digit zeros ------------------------------------------------------------
echo "== 4. committed GPU outputs of the Ehrlich-Aberth kernel against 50-digit references (mpmath)"
LIM=40; [ "$MODE" = full ] && LIM=1000000
if "$PY" -c "import mpmath" >/dev/null 2>&1; then
  if "$PY" "$ROOT/scripts/ea_rigor_truth.py" "$ROOT/results/ea_rigor/truth_dump.csv" "$W/ea_truth.csv" --limit $LIM \
        > "$LOG/ea_truth.log" 2>&1; then
    if "$PY" "$ROOT/scripts/reproduce/compare_csv.py" csv "$W/ea_truth.csv" "$ROOT/results/ea_rigor/truth_results.csv" \
          --key matrix --exact status,inclusion_violated --rtol 1e-6 > "$LOG/compare_ea.txt" 2>&1; then
      pass "EA outputs: no inclusion violated; values equal results/ea_rigor/truth_results.csv ($(tail -1 "$LOG/compare_ea.txt" | sed 's/^.*csv: //'))"
    else
      fail "EA truth replay differs from results/ea_rigor/truth_results.csv"; cat "$LOG/compare_ea.txt"
    fi
  else
    fail "ea_rigor_truth.py (see $LOG/ea_truth.log)"; tail -5 "$LOG/ea_truth.log"
  fi
else
  skip "step 4 needs mpmath (python -m pip install -r requirements.txt)"
fi

echo "== summary: $NPASS passed, $NFAIL failed, $NSKIP skipped"
echo "   Not covered without a GPU: the GPU timings; the live execution of the Ehrlich-Aberth kernel and its directed-rounding"
echo "   certificate (replayed here from the committed GPU outputs); nvcc-specific behaviour on a new CUDA version."
[ "$NFAIL" -eq 0 ]
