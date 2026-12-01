#!/usr/bin/env bash
# Build Kokkos 3.7.02 (OpenMP + Serial) and Sandia Tines, then scripts/families/tines/bench_tines.cpp.
# Tines' bundled Sacado does not compile against Kokkos >= 4 ("non-public Kokkos header" errors), hence 3.7.02.
# Works in an MSYS2 UCRT64 shell (g++, cmake, ninja) and on Linux. Nothing is committed; sources are cloned to WORK.
#   scripts/families/tines/build_tines.sh [WORK=build/tines]
# The example executables of Tines that need a device build fail with Kokkos::OpenMP on some compilers; they are not needed
# (ninja is run with -k 0 and only libtines.a is used).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
work="${1:-$repo/build/tines}"
mkdir -p "$work"
cd "$work"
[ -d Tines ] || git clone --depth 1 https://github.com/sandialabs/Tines Tines
[ -d kokkos ] || git clone --depth 1 --branch 3.7.02 https://github.com/kokkos/kokkos kokkos
echo "Tines commit: $(cat Tines/.git/HEAD)" | tee tines_versions.txt
mkdir -p kokkos-build kokkos-install tines-build
( cd kokkos-build && cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=14 -DKokkos_ENABLE_OPENMP=ON \
    -DKokkos_ENABLE_SERIAL=ON -DKokkos_ARCH_NATIVE=ON -DCMAKE_INSTALL_PREFIX="$work/kokkos-install" ../kokkos && ninja install )
( cd tines-build && cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=14 -DKOKKOS_INSTALL_PATH="$work/kokkos-install" \
    -DCMAKE_PREFIX_PATH="$work/kokkos-install" -DTINES_ENABLE_INSTALL=OFF ../Tines/src && ninja tines )
LIBTINES="$(find tines-build -name 'libtines.a' | head -1)"
g++ -std=c++17 -O3 -fopenmp -ffp-contract=off -DKOKKOS_DEPENDENCE -Wno-deprecated-declarations \
  -I"$repo/include" -I"$repo/tests/common" \
  -I"$work/tines-build" -I"$work/Tines/src/core" -I"$work/Tines/src/core/sacado" -I"$work/Tines/src/core/sacado/mpl" \
  -I"$work/Tines/src/core/sacado/experimental" -I"$work/Tines/src/core/linear-algebra" -I"$work/Tines/src/core/linear-algebra/internal" \
  -I"$work/Tines/src/core/time-integration" -isystem "$work/kokkos-install/include" \
  -o "$work/bench_tines" "$here/bench_tines.cpp" "$LIBTINES" "$work/kokkos-install/lib/libkokkoscontainers.a" "$work/kokkos-install/lib/libkokkoscore.a"
echo "built $work/bench_tines"
