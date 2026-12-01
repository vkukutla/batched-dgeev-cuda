#!/bin/sh
# Exact floating-point operation counts per matrix of the CPU core (= the work the GPU kernel does, bit for bit): the solver is
# run under valgrind/callgrind (K = 0 and K = 2 matrices) and the executed add/sub/mul/div/sqrt instructions are summed
# (scripts/profile/count_flops.py). Output: results/<TAG>/flops_<family>.csv. Needs valgrind (apt-get install valgrind).
#   sh scripts/profile/flopcount.sh OUTDIR "16 32 64 80 128 200 400" [family]
set -eu
OUT=${1:?outdir}
NS=${2:-"16 32 64 80 128 200 400"}
FAM=${3:-dpr1_lin_s1_d1}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$OUT"
W=$(mktemp -d)
g++ -std=c++17 -O2 -ffp-contract=off -fno-tree-vectorize -no-pie -fno-pie -g -I"$ROOT/include" -I"$ROOT/tests/common" -I"$ROOT/bench" \
  -pthread -o "$W/flopcount" "$ROOT/bench/profile/flopcount.cpp"
CSV="$OUT/flops_$FAM.csv"
echo "family,n,adds,subs,muls,divs,sqrts,fma,flops_per_matrix,flops_over_n3" > "$CSV"
for n in $NS; do
  for k in 0 2; do
    valgrind --tool=callgrind --dump-instr=yes --compress-pos=no --compress-strings=no --callgrind-out-file="$W/cg.$k" \
      "$W/flopcount" "$n" "$k" "$FAM" > /dev/null 2> "$W/vg.$k.log"
  done
  A=$(python3 "$ROOT/scripts/profile/count_flops.py" "$W/flopcount" "$W/cg.2")
  B=$(python3 "$ROOT/scripts/profile/count_flops.py" "$W/flopcount" "$W/cg.0")
  python3 - "$FAM" "$n" "$A" "$B" >> "$CSV" <<'PY'
import sys
fam, n, a, b = sys.argv[1], int(sys.argv[2]), list(map(int, sys.argv[3].split())), list(map(int, sys.argv[4].split()))
d = [(x - y) / 2 for x, y in zip(a, b)]
print(fam, n, *[f"{v:.0f}" for v in d], f"{d[6]/n**3:.3f}", sep=",")
PY
  tail -1 "$CSV"
done
