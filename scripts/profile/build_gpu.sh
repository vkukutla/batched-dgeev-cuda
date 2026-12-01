#!/bin/sh
# Builds the profiling programs of bench/profile/ (A100: ARCH=sm_80). Run from the repository root inside the container.
#   sh scripts/profile/build_gpu.sh [ARCH] [OUT]
# prof_dense, energy_bench, phase_profile_bit link the UNMODIFIED cuda/dgeev_eigvals_batched.cu; phase_profile links a COPY of
# it compiled with -DDGEEV_GPU_PROFILE (clock64 instrumentation already in the file) plus two accessors appended to the copy.
set -eu
ARCH=${1:-sm_80}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT=${2:-$ROOT/build/profile}
mkdir -p "$OUT"
INC="-I$ROOT/include -I$ROOT/tests/common -I$ROOT/cuda -I$ROOT/bench"
NVCC="nvcc -arch=$ARCH -std=c++17 -O2 -lineinfo $INC -Xcompiler -O2,-ffp-contract=off,-pthread"
KERN="$ROOT/cuda/dgeev_eigvals_batched.cu"
EA="$ROOT/cuda/dpr1_eigvals_ea.cu $ROOT/cuda/dpr1_eigvals_driver.cu"
run() { echo "$@"; "$@"; }
# bit-identical (--fmad=false) and FMA builds of the driver
run $NVCC --fmad=false -o "$OUT/prof_dense_bit" "$ROOT/bench/profile/prof_dense.cu" "$KERN" &
run $NVCC -o "$OUT/prof_dense_fma" "$ROOT/bench/profile/prof_dense.cu" "$KERN" &
# instrumented copy of the kernel
PC="$OUT/dgeev_eigvals_batched_prof.cu"
cp "$KERN" "$PC"
cat >> "$PC" <<'EOF'

// ---- appended by scripts/profile/build_gpu.sh: accessors of the profiling counters ----
namespace lapack_cpp {
namespace cuda {
void reset_profile() {
  unsigned long long z[16] = {0};
  cudaMemcpyToSymbol(g_prof, z, sizeof z);
}
void get_profile(unsigned long long* h16) { cudaMemcpyFromSymbol(h16, g_prof, 16 * sizeof(unsigned long long)); }
}  // namespace cuda
}  // namespace lapack_cpp
EOF
run $NVCC --fmad=false -DDGEEV_GPU_PROFILE -o "$OUT/phase_profile_bit" "$ROOT/bench/profile/phase_profile.cu" "$PC" &
run $NVCC -DDGEEV_GPU_PROFILE -o "$OUT/phase_profile_fma" "$ROOT/bench/profile/phase_profile.cu" "$PC" &
wait
run $NVCC --fmad=false -DBENCH_BITBUILD -o "$OUT/energy_bench_bit" "$ROOT/bench/profile/energy_bench.cu" $EA "$KERN" -L/usr/local/cuda/lib64/stubs -lnvidia-ml &
run $NVCC -o "$OUT/energy_bench_fma" "$ROOT/bench/profile/energy_bench.cu" $EA "$KERN" -L/usr/local/cuda/lib64/stubs -lnvidia-ml &
wait
for f in prof_dense_bit prof_dense_fma phase_profile_bit phase_profile_fma energy_bench_bit energy_bench_fma; do
  test -x "$OUT/$f" || { echo "missing $OUT/$f"; exit 1; }
done
echo "built in $OUT"
