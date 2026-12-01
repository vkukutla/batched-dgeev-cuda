#!/usr/bin/env bash
# Bit identity of the CPU core under Clang (sibling of scripts/dense_bit_variants.sh, which does the same for GCC).
#
#   PATH=/c/msys64/ucrt64/bin:$PATH scripts/dense_bit_variants_clang.sh WORKDIR ALL_INPUTS.txt [COMMITTED_DIGEST_DIR]
#
# ALL_INPUTS.txt is the list of input files written by dense_bit_variants.sh (WORKDIR/all_inputs.txt there; the committed
# list of 446 files is results/dense_validation/bit_identity/all_inputs_list.txt). The generator families must already be
# materialised as .bin files by the g++ reference build (std::normal_distribution is implementation-defined), so the
# matrices are read from files only, never regenerated.
#
# Builds tests/validation/dense_digest.cpp with the g++ reference flags (-O2 -ffp-contract=off) and with clang++ in the
# variants below, runs every build on the same list, and compares the raw result dumps byte for byte with the g++
# reference dump (cmp), plus per matrix (records) and per input file (digest lines). Counts FMA instructions in each
# binary (objdump). If COMMITTED_DIGEST_DIR is given (default results/dense_validation/bit_identity), also compares the
# per-file digests with the committed digests of the GCC, MSVC and GPU builds. Writes WORKDIR/variants.txt.
# Expected IDENTICAL: every -ffp-contract=off build; clang -O2 without -march (Clang's default is -ffp-contract=on, but
# the x86-64 baseline target has no FMA instruction to contract into).
# Expected DIFFERENT (negative controls): -march=native with the default contract=on or -ffp-contract=fast; -ffast-math.
set -uo pipefail
W="$1"; LIST_IN="$2"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CDIR="${3:-$ROOT/results/dense_validation/bit_identity}"
mkdir -p "$W"
GXX="${GXX:-g++}"; CLANGXX="${CLANGXX:-clang++}"; PY="${PYTHON:-python}"
SRC="$ROOT/tests/validation/dense_digest.cpp"
INC="-I$ROOT/include -I$ROOT/tests/common -I$ROOT/tests/validation"
EXTRA=""; case "$(uname -s)" in MINGW*|MSYS*) EXTRA="-D__USE_MINGW_ANSI_STDIO=1";; esac
tr -d '\r' < "$LIST_IN" > "$W/all_inputs.txt"
NFILES=$(grep -c . "$W/all_inputs.txt")
declare -A V
V[clang_O2_contractoff]="-O2 -ffp-contract=off"
V[clang_O0_contractoff]="-O0 -ffp-contract=off"
V[clang_O1_contractoff]="-O1 -ffp-contract=off"
V[clang_O3_contractoff]="-O3 -ffp-contract=off"
V[clang_Os_contractoff]="-Os -ffp-contract=off"
V[clang_O3_native_contractoff]="-O3 -march=native -ffp-contract=off"
V[clang_O2_default_nomarch]="-O2"
V[NEG_clang_O2_native_default]="-O2 -march=native"
V[NEG_clang_O2_native_contractfast]="-O2 -march=native -ffp-contract=fast"
V[NEG_clang_O3_fastmath]="-O3 -ffast-math"
V[NEG_clang_O3_native_fastmath]="-O3 -march=native -ffast-math"
: > "$W/build.log"
build_run() {  # name compiler flags
  local name="$1" cxx="$2" flags="$3"
  echo "$cxx -std=c++17 $flags $EXTRA $INC -pthread -o $W/dg_$name $SRC" >> "$W/build.log"
  $cxx -std=c++17 $flags $EXTRA $INC -pthread -o "$W/dg_$name" "$SRC" >> "$W/build.log" 2>&1 || { echo "BUILD FAILED $name" >> "$W/build.log"; return; }
  "$W/dg_$name" --no-families --dump "$W/dump_$name.bin" --list "$W/all_inputs.txt" > "$W/digest_$name.txt"
}
build_run gcc_ref_O2_contractoff "$GXX" "-O2 -ffp-contract=off"
for name in "${!V[@]}"; do build_run "$name" "$CLANGXX" "${V[$name]}"; done
ref="$W/dump_gcc_ref_O2_contractoff.bin"
# per-record comparison of two dumps (records: int32 n, int32 info, double wr[n], double wi[n])
cmprec() { "$PY" - "$1" "$2" <<'EOF'
import struct, sys
def rec(p):
    b = open(p, "rb").read(); o = 0; out = []
    while o < len(b):
        n = struct.unpack_from("<i", b, o)[0]; L = 8 + 16 * n; out.append(b[o:o + L]); o += L
    return out
a, c = rec(sys.argv[1]), rec(sys.argv[2])
same = sum(x == y for x, y in zip(a, c)) if len(a) == len(c) else 0
print(f"{same}/{len(a)}")
EOF
}
# per-file digest comparison: number of input files whose digest line (hash, basename) agrees
cmpfile() { "$PY" - "$1" "$2" <<'EOF'
import sys
def d(p):
    return [l.split()[0] for l in open(p).read().splitlines() if l.strip() and not l.startswith("TOTAL")]
a, b = d(sys.argv[1]), d(sys.argv[2])
print(f"{sum(x == y for x, y in zip(a, b)) if len(a) == len(b) else 0}/{len(a)}")
EOF
}
nfma() { local b="$1"; [ -f "$b.exe" ] && b="$b.exe"; objdump -d "$b" 2>/dev/null | grep -c -E 'vfn?m(add|sub)' ; }
{
  echo "date: $(date -u +%Y-%m-%dT%H:%MZ)  host: $(uname -s) $(uname -m)"
  echo "reference compiler: $($GXX --version | head -1)"
  echo "clang:              $($CLANGXX --version | head -1)"
  echo "clang target:       $($CLANGXX --version | sed -n 2p); C++ library: $(echo '#include <ciso646>' | $CLANGXX -x c++ -E -dM - | grep -o -E '_GLIBCXX_RELEASE [0-9]+|_LIBCPP_VERSION [0-9]+' | head -1)"
  echo "clang defaults:     $($CLANGXX -### -c -x c++ /dev/null 2>&1 | grep -o -E '"-ffp-contract=[a-z]+"|"-target-cpu" "[^"]*"' | tr -d '"' | tr '\n' ' ')"
  echo "inputs: $NFILES files ($LIST_IN), reference: $GXX -O2 -ffp-contract=off ($(tail -1 "$W/digest_gcc_ref_O2_contractoff.txt"))"
  echo "common flags: -std=c++17 $EXTRA -I include -I tests/common -I tests/validation -pthread tests/validation/dense_digest.cpp"
  echo "columns: variant | flags | dump vs g++ reference (cmp) | identical matrices | identical files | FMA instrs in binary | TOTAL digest"
  for name in gcc_ref_O2_contractoff $(printf '%s\n' "${!V[@]}" | sort); do
    [ -f "$W/dump_$name.bin" ] || { echo "$name BUILD FAILED or not run"; continue; }
    if cmp -s "$ref" "$W/dump_$name.bin"; then r=IDENTICAL; else r="DIFFERENT(first_byte=$(cmp "$ref" "$W/dump_$name.bin" | head -n 1 | sed -E 's/.*(byte|char) ([0-9]+).*/\2/'))"; fi
    fl="${V[$name]:-"-O2 -ffp-contract=off (g++)"}"
    printf '%-34s %-40s %-28s mats %-10s files %-8s fma %-6s %s\n' "$name" "$fl" "$r" \
      "$(cmprec "$ref" "$W/dump_$name.bin")" "$(cmpfile "$W/digest_gcc_ref_O2_contractoff.txt" "$W/digest_$name.txt")" \
      "$(nfma "$W/dg_$name")" "$(tail -1 "$W/digest_$name.txt" | cut -d' ' -f2)"
  done
  if [ -d "$CDIR" ]; then
    echo
    echo "per-file digests of clang_O2_contractoff vs committed digests in $CDIR (files with equal digest / files, committed TOTAL):"
    for c in "$CDIR"/*digest_*.txt; do
      t=$(tr -d '\r' < "$c" | tail -1 | cut -d' ' -f2)
      tr -d '\r' < "$c" > "$W/committed_tmp.txt"
      printf '  %-58s %-9s TOTAL %s\n' "$(basename "$c")" "$(cmpfile "$W/committed_tmp.txt" "$W/digest_clang_O2_contractoff.txt")" "$t"
    done
    rm -f "$W/committed_tmp.txt"
  fi
} > "$W/variants.txt"
cat "$W/variants.txt"
