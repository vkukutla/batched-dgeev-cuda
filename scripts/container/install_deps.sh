#!/bin/sh
# Installs the pinned toolchain-side dependencies of the artifact inside an Ubuntu 24.04 + CUDA 12.9 image.
# Used by the Dockerfile and by Apptainer.def. Run as root; it needs network access.
#
# Pinned versions of the reference environment (Linux/A100 side):
#   CUDA 12.9 (base image nvidia/cuda:12.9.1-devel-ubuntu24.04), GCC/gfortran 13.3 (Ubuntu 24.04 'noble-updates'),
#   reference LAPACK 3.12.1 (built with -ffp-contract=off), OpenBLAS 0.3.34 (the scipy-openblas32 0.3.34.237.0
#   wheel, the same binary the OpenBLAS rows used), Eigen 3.4.0, mpmath 1.3.0.
#
# Layout it creates:
#   /opt/lapack-ref/lib/{liblapack.a,libblas.a}   LAPACK_REF_DIR
#   /opt/lapack-3.12.1/TESTING/MATGEN              MATGEN_DIR (DLATME/DLATMS/DLATMR for the DDRVEV matrix types)
#   /opt/eigen-3.4.0/Eigen                         EIGEN_DIR
#   /opt/venv                                      Python venv with requirements.txt and scripts/vf/requirements.txt
#   /opt/venv/lib/python3.12/site-packages/scipy_openblas32/lib   OPENBLAS_DIR
set -eu

LAPACK_VERSION=3.12.1
LAPACK_SHA256=2ca6407a001a474d4d4d35f3a61550156050c48016d949f0da0529c0aa052422
LAPACK_URL="https://github.com/Reference-LAPACK/lapack/archive/refs/tags/v${LAPACK_VERSION}.tar.gz"
EIGEN_VERSION=3.4.0
EIGEN_SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
EIGEN_URL="https://gitlab.com/libeigen/eigen/-/archive/${EIGEN_VERSION}/eigen-${EIGEN_VERSION}.tar.gz"
SCIPY_OPENBLAS32_VERSION=0.3.34.237.0
REPO_DIR=${REPO_DIR:-/work/batched-dgeev-cuda}
PREFIX=${PREFIX:-/opt}

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends \
  build-essential g++-13 gfortran-13 cmake ninja-build make perl curl ca-certificates git zip unzip \
  python3 python3-venv python3-pip
rm -rf /var/lib/apt/lists/*
# the Linux numbers were produced with GCC 13.3; make it the default compiler
update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-13 100 \
  --slave /usr/bin/g++ g++ /usr/bin/g++-13 --slave /usr/bin/gfortran gfortran /usr/bin/gfortran-13

fetch() {  # fetch URL FILE SHA256
  curl -fsSL --retry 3 -o "$2" "$1"
  echo "$3  $2" | sha256sum -c -
}

W=$(mktemp -d)
cd "$W"

# ---- reference LAPACK 3.12.1, contraction off (a fused multiply-add would break bit equality) ----
fetch "$LAPACK_URL" lapack.tar.gz "$LAPACK_SHA256"
tar -xzf lapack.tar.gz -C "$PREFIX"            # -> $PREFIX/lapack-3.12.1 (kept for TESTING/MATGEN)
cmake -S "$PREFIX/lapack-${LAPACK_VERSION}" -B lapack-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_Fortran_FLAGS="-ffp-contract=off" -DCMAKE_C_FLAGS="-ffp-contract=off" \
  -DCMAKE_Fortran_FLAGS_RELEASE="-O2" -DCMAKE_C_FLAGS_RELEASE="-O2" \
  -DBUILD_TESTING=OFF -DCBLAS=OFF -DLAPACKE=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build lapack-build -j "$(nproc)"
mkdir -p "$PREFIX/lapack-ref/lib"
cp lapack-build/lib/liblapack.a lapack-build/lib/libblas.a "$PREFIX/lapack-ref/lib/"

# ---- Eigen 3.4.0 (headers only) ----
fetch "$EIGEN_URL" eigen.tar.gz "$EIGEN_SHA256"
tar -xzf eigen.tar.gz -C "$PREFIX"

# ---- Python environment; OpenBLAS 0.3.34 comes as the scipy-openblas32 wheel (bench/Makefile OPENBLAS_DIR) ----
python3 -m venv "$PREFIX/venv"
"$PREFIX/venv/bin/python" -m pip install --no-cache-dir --upgrade pip
"$PREFIX/venv/bin/python" -m pip install --no-cache-dir "scipy-openblas32==${SCIPY_OPENBLAS32_VERSION}"
if [ -f "$REPO_DIR/requirements.txt" ]; then
  "$PREFIX/venv/bin/python" -m pip install --no-cache-dir -r "$REPO_DIR/requirements.txt" -r "$REPO_DIR/scripts/vf/requirements.txt"
fi

cd /
rm -rf "$W"
echo "installed: LAPACK_REF_DIR=$PREFIX/lapack-ref MATGEN_DIR=$PREFIX/lapack-${LAPACK_VERSION}/TESTING/MATGEN EIGEN_DIR=$PREFIX/eigen-${EIGEN_VERSION}"
