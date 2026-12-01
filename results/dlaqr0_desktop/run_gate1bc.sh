#!/bin/sh
# Gate 1b/1c: the multishift path against reference DGEEV, bit for bit, for every order up to 400
# (and 401..458, the rest of the supported range). Run from the repository root (Git Bash):
#   LAPACK_REF_DIR=... MATGEN_DIR=.../TESTING/MATGEN sh results/dlaqr0_desktop/run_gate1bc.sh SCRATCH_DIR
# The DDRVEV matrices are generated 25 orders at a time into SCRATCH_DIR and removed afterwards.
set -u
W=${1:?scratch directory}
export PATH=/c/msys64/ucrt64/bin:$PATH
O=results/dlaqr0_desktop
V=tests/validation/build
FAM="random_normal,graded_mild,sparse_random,dpr1_*"
rc=0
mingw32-make -B -C tests/validation LAPACK_REF_DIR="$LAPACK_REF_DIR" build/order_sweep.exe || exit 1
mingw32-make -C tests/validation LAPACK_REF_DIR="$LAPACK_REF_DIR" MATGEN_DIR="$MATGEN_DIR" build/gen_lapack_types.exe || exit 1

$V/order_sweep.exe --alg laqr0 --families "$FAM" --min-n 2 --lo-max 75 --hi-max 400 --n-lo 2 --n-hi 2 --lwork3n \
    --out $O/gate1bc_families > /dev/null || rc=1
tail -n 3 $O/gate1bc_families.txt
$V/order_sweep.exe --alg laqr0 --families "$FAM" --min-n 401 --lo-max 401 --hi-max 458 --n-lo 1 --n-hi 1 \
    --out $O/gate1bc_401_458 > /dev/null || rc=1
tail -n 3 $O/gate1bc_401_458.txt

: > $O/gate1bc_ddrvev.txt
from=76
while [ $from -le 400 ]; do
  to=$((from + 24)); [ $to -gt 400 ] && to=400
  d=$W/ddrvev_$from; mkdir -p "$d"
  $V/gen_lapack_types.exe "$d" 1 $(seq $from $to) > "$d/gen.log" 2>&1 || { echo "generator failed at $from"; rc=1; break; }
  bins=""; n=$from; while [ $n -le $to ]; do bins="$bins --bin $d/lapack_types_n$n.bin"; n=$((n+1)); done
  $V/order_sweep.exe --alg laqr0 --families "" --min-n 2 --lo-max 2 --hi-max 2 $bins --out "$d/out" > /dev/null || rc=1
  { echo "== orders $from..$to"; grep -E "^SUMMARY|^PASS|^FAIL|^MISMATCH" "$d/out.txt"; } >> $O/gate1bc_ddrvev.txt
  rm -f "$d"/*.bin
  from=$((to + 1))
done
cat $O/gate1bc_ddrvev.txt
echo "gate 1b/1c sweep exit status $rc"
exit $rc
