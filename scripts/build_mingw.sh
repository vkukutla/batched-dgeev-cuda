#!/bin/sh
# MinGW-w64 (MSYS2 UCRT64) / gcc builds of the CPU-only programs, wrapping tests/Makefile and
# bench/Makefile. Run from Git Bash or an MSYS2 shell:
#
#   sh scripts/build_mingw.sh tests     build and run the CPU tests against reference LAPACK
#   sh scripts/build_mingw.sh bench     build bench_cpu and cpu_ref_bench
#   sh scripts/build_mingw.sh smoke     build bench_cpu and run a tiny functional benchmark
#   sh scripts/build_mingw.sh all       tests + bench
#
# Environment (defaults in brackets):
#   MINGW_BIN       [/c/msys64/ucrt64/bin]  g++, gfortran, mingw32-make
#   LAPACK_REF_DIR  reference LAPACK 3.12 build (lib/liblapack.a, lib/libblas.a); required for tests
#   OPENBLAS_DIR    scipy-openblas32 lib directory (optional, bench_cpu openblas rows)
#   EIGEN_DIR       Eigen 3.4 source directory (optional, bench_cpu eigen row)
#   JOBS            [8]
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
MINGW_BIN=${MINGW_BIN:-/c/msys64/ucrt64/bin}
export PATH="$MINGW_BIN:$PATH"
MAKE=mingw32-make
command -v $MAKE >/dev/null 2>&1 || MAKE=make
JOBS=${JOBS:-8}
VARS="LAPACK_REF_DIR=${LAPACK_REF_DIR} OPENBLAS_DIR=${OPENBLAS_DIR} EIGEN_DIR=${EIGEN_DIR}"
case "${1:-all}" in
  tests) $MAKE -C "$ROOT/tests" -j"$JOBS" $VARS test ;;
  bench) $MAKE -C "$ROOT/bench" -j"$JOBS" $VARS ;;
  smoke) $MAKE -C "$ROOT/bench" -j"$JOBS" $VARS smoke ;;
  all)   $MAKE -C "$ROOT/tests" -j"$JOBS" $VARS test && $MAKE -C "$ROOT/bench" -j"$JOBS" $VARS ;;
  *) echo "unknown target $1 (tests, bench, smoke, all)"; exit 2 ;;
esac
