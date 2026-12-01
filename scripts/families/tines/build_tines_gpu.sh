#!/usr/bin/env bash
# GPU build of Sandia Tines: Kokkos 3.7.02 with the CUDA backend (plus OpenMP and Serial on the
# host) and Tines at the commit of the CPU comparison (a718f2c, the same as scripts/families/tines/build_tines.sh used), then
# scripts/families/tines/gpu/bench_tines_gpu.cpp. Linux only (the repository's Docker image: CUDA 12.9.1, GCC 13.3, cmake,
# ninja). Nothing is committed; sources are cloned into WORK.
#
#   ARCH=sm_80 bash scripts/families/tines/build_tines_gpu.sh [WORK=build/tines_gpu]
#
# ARCH -> Kokkos architecture flag: sm_80 Kokkos_ARCH_AMPERE80 (A100), sm_86/sm_89 Kokkos_ARCH_AMPERE86 (an sm_86 cubin runs
# on 8.9 GPUs; Kokkos 3.7 has no ADA89), sm_90 Kokkos_ARCH_HOPPER90 (if this Kokkos version knows it; otherwise the configure
# step fails and the stage reports it). Writes WORK/tines_gpu_versions.txt (versions and build flags) and WORK/bench_tines_gpu.
# Exit status != 0 on any failure (the cloud stage then skips Tines with a message).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
work="${1:-$repo/build/tines_gpu}"
ARCH=${ARCH:-sm_80}
TINES_SHA=a718f2c67e9e77059ccf39558846f69e18fa9737
KOKKOS_TAG=3.7.02
case "$ARCH" in
  sm_80) KARCH=Kokkos_ARCH_AMPERE80 ;;
  sm_86|sm_89) KARCH=Kokkos_ARCH_AMPERE86 ;;
  sm_90) KARCH=Kokkos_ARCH_HOPPER90 ;;
  sm_70) KARCH=Kokkos_ARCH_VOLTA70 ;;
  *) echo "unsupported ARCH $ARCH"; exit 2 ;;
esac
JOBS=${JOBS:-$(nproc)}
mkdir -p "$work"
work="$(cd "$work" && pwd)"   # absolute: CMake needs the full path of nvcc_wrapper
cd "$work"
if [ ! -d Tines/.git ]; then
  git init -q Tines
  git -C Tines remote add origin https://github.com/sandialabs/Tines
fi
if [ "$(git -C Tines rev-parse HEAD 2>/dev/null)" != "$TINES_SHA" ]; then
  for i in 1 2 3; do git -C Tines fetch -q --depth 1 origin "$TINES_SHA" && break; echo "fetch failed, retrying"; sleep 10; done
  git -C Tines checkout -q FETCH_HEAD
fi
[ -d kokkos ] || git clone -q --depth 1 --branch "$KOKKOS_TAG" https://github.com/kokkos/kokkos kokkos
WRAP="$work/kokkos/bin/nvcc_wrapper"
export NVCC_WRAPPER_DEFAULT_COMPILER=${NVCC_WRAPPER_DEFAULT_COMPILER:-g++}
KFLAGS="-DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=14 -DCMAKE_CXX_COMPILER=$WRAP -DKokkos_ENABLE_CUDA=ON -DKokkos_ENABLE_CUDA_LAMBDA=ON -DKokkos_ENABLE_OPENMP=ON -DKokkos_ENABLE_SERIAL=ON -D$KARCH=ON"
{
  echo "Tines commit: $(git -C Tines rev-parse HEAD)"
  echo "Kokkos: $KOKKOS_TAG ($(git -C kokkos rev-parse HEAD))"
  echo "Kokkos configure flags: $KFLAGS"
  echo "nvcc: $(nvcc --version | tail -1)"
  echo "host compiler: $($NVCC_WRAPPER_DEFAULT_COMPILER --version | head -1)"
  echo "ARCH: $ARCH"
} | tee tines_gpu_versions.txt
mkdir -p kokkos-build kokkos-install tines-build bench-build
# shellcheck disable=SC2086
( cd kokkos-build && cmake -G Ninja $KFLAGS -DCMAKE_INSTALL_PREFIX="$work/kokkos-install" ../kokkos && ninja -j"$JOBS" install )
# Tines' examples and tests are off by default; only libtines.a is built (as for the CPU comparison).
( cd tines-build && cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=14 -DCMAKE_CXX_COMPILER="$work/kokkos-install/bin/nvcc_wrapper" \
    -DKOKKOS_INSTALL_PATH="$work/kokkos-install" -DCMAKE_PREFIX_PATH="$work/kokkos-install" -DTINES_ENABLE_INSTALL=OFF \
    -DTINES_CUDA_WARNING=OFF ../Tines/src && ninja -j"$JOBS" tines )
LIBTINES="$(find "$work/tines-build" -name 'libtines.a' | head -1)"
[ -n "$LIBTINES" ] || { echo "libtines.a not built"; exit 1; }
# Kokkos' CMake config links CUDA::cuda_driver; without a driver library on the build machine (container builds) use the stub
DRV=""
for c in "${CUDA_HOME:-/usr/local/cuda}/lib64/stubs/libcuda.so" /usr/local/cuda/targets/x86_64-linux/lib/stubs/libcuda.so; do
  [ -f "$c" ] && { DRV="-DCUDA_cuda_driver_LIBRARY=$c"; break; }
done
( cd bench-build && cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=14 -DCMAKE_CXX_COMPILER="$work/kokkos-install/bin/nvcc_wrapper" \
    -DKokkos_ROOT="$work/kokkos-install" -DCMAKE_PREFIX_PATH="$work/kokkos-install" -DTINES_SRC="$work/Tines/src" \
    -DTINES_BUILD="$work/tines-build" -DLIBTINES="$LIBTINES" -DREPO="$repo" -DTINES_COMMIT="$(git -C "$work/Tines" rev-parse --short HEAD)" \
    -DBENCH_CUDA_ARCH="$ARCH" $DRV "$here/gpu" && ninja -j"$JOBS" )
cp bench-build/bench_tines_gpu "$work/bench_tines_gpu"
grep -E 'Kokkos_ENABLE_CUDA|Kokkos_ARCH|CMAKE_CXX_FLAGS:' kokkos-build/CMakeCache.txt >> tines_gpu_versions.txt || true
echo "built $work/bench_tines_gpu"
