#!/usr/bin/env bash
# Bit identity of the CPU core across GCC optimisation levels and flags (and, where available, MSVC and the GPU).
#
#   scripts/dense_bit_variants.sh WORKDIR INPUT.bin...      (the generator families are added automatically; the list of
#                                                            all input files is written to WORKDIR/all_inputs.txt)
#
# Builds tests/validation/dense_digest.cpp with each flag set below, runs it on the input files plus the
# generator families, and compares the raw result dumps byte for byte with the reference build
# (g++ -O2 -ffp-contract=off, the flags of tests/Makefile). Writes WORKDIR/variants.txt.
# Variants expected to be IDENTICAL to the reference: every -ffp-contract=off build at any -O level, with or
# without -march=native, -funroll-loops, -fno-tree-vectorize.
# Variants expected to DIFFER (negative controls): -ffp-contract=fast with -march=native (FMA instructions), -ffast-math.
set -uo pipefail
W="$1"; shift
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$W"
CXX="${CXX:-g++}"
SRC="$ROOT/tests/validation/dense_digest.cpp"
INC="-I$ROOT/include -I$ROOT/tests/common -I$ROOT/tests/validation"
EXTRA=""; case "$(uname -s)" in MINGW*|MSYS*) EXTRA="-D__USE_MINGW_ANSI_STDIO=1";; esac
declare -A V
V[ref_O2_contractoff]="-O2 -ffp-contract=off"
V[O0_contractoff]="-O0 -ffp-contract=off"
V[O1_contractoff]="-O1 -ffp-contract=off"
V[O3_contractoff]="-O3 -ffp-contract=off"
V[O3_native_contractoff]="-O3 -march=native -ffp-contract=off"
V[O2_unroll_contractoff]="-O2 -funroll-loops -ffp-contract=off"
V[O2_novec_contractoff]="-O2 -fno-tree-vectorize -ffp-contract=off"
V[Os_contractoff]="-Os -ffp-contract=off"
V[O2_default_contract_nomarch]="-O2"
V[NEG_O2_native_contractfast]="-O2 -march=native -ffp-contract=fast"
V[NEG_O3_native_fastmath]="-O3 -march=native -ffast-math"
# Matrices come from files only: the generator families are materialised once by the reference build
# (std::normal_distribution & co. are implementation-defined, a generator built by another standard
# library would produce other matrices).
mkdir -p "$W/famin"
$CXX -std=c++17 -O2 -ffp-contract=off $EXTRA $INC -pthread -o "$W/dg_gen" "$SRC" && "$W/dg_gen" --write-inputs "$W/famin" "$@"
mapfile -t FAMBINS < "$W/famin/inputs_list.txt"
INPUTS=("$@" "${FAMBINS[@]}")
printf '%s\n' "${INPUTS[@]}" > "$W/all_inputs.txt"
: > "$W/variants.txt"
for name in "${!V[@]}"; do
  flags="${V[$name]}"
  $CXX -std=c++17 $flags $EXTRA $INC -pthread -o "$W/dg_$name" "$SRC" 2>>"$W/variants.txt" || { echo "BUILD FAILED $name" >> "$W/variants.txt"; continue; }
  "$W/dg_$name" --no-families --dump "$W/dump_$name.bin" --list "$W/all_inputs.txt" > "$W/digest_$name.txt"
done
ref="$W/dump_ref_O2_contractoff.bin"
{
  echo "compiler: $($CXX --version | head -1)"
  echo "reference variant: ref_O2_contractoff ($(tail -1 "$W/digest_ref_O2_contractoff.txt"))"
  for name in $(printf '%s\n' "${!V[@]}" | sort); do
    [ -f "$W/dump_$name.bin" ] || continue
    if cmp -s "$ref" "$W/dump_$name.bin"; then r=IDENTICAL; else r="DIFFERENT (first differing byte: $(cmp "$ref" "$W/dump_$name.bin" | head -n 1 | sed -E 's/.*(byte|char) ([0-9]+).*/\2/'))"; fi
    printf '%-32s %-30s %s\n' "$name" "${V[$name]}" "$r  $(tail -1 "$W/digest_$name.txt" | cut -d' ' -f2)"
  done
} | tee -a "$W/variants.txt"
