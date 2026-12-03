# Reproduction environment of the reported results (Linux side): CUDA 12.9, GCC 13.3, reference LAPACK 3.12.1,
# OpenBLAS 0.3.34 (scipy-openblas32 wheel), Eigen 3.4.0, mpmath 1.3.0.
#
#   docker build -t batched-dgeev .
#   docker run --rm --gpus all -it batched-dgeev                 # GPU routes (needs the NVIDIA container toolkit)
#   docker run --rm -it batched-dgeev sh scripts/reproduce/verify_gpu_free.sh    # no GPU needed
#
# The image does not build the repository (so that it also builds on machines without a GPU); the entry points
# in scripts/reproduce/ do that. Everything is pinned except the Ubuntu security updates of GCC 13.x
# (the reported cloud results used GCC 13.3.0) and the pip-resolved versions of numpy/scipy/pandas/matplotlib.
# CUDA_IMAGE selects another toolkit for a cross-version check (docker build --build-arg CUDA_IMAGE=nvidia/cuda:13.5.0-devel-ubuntu24.04 .)
ARG CUDA_IMAGE=nvidia/cuda:12.9.1-devel-ubuntu24.04
FROM ${CUDA_IMAGE}

ENV LAPACK_REF_DIR=/opt/lapack-ref \
    MATGEN_DIR=/opt/lapack-3.12.1/TESTING/MATGEN \
    EIGEN_DIR=/opt/eigen-3.4.0 \
    OPENBLAS_DIR=/opt/venv/lib/python3.12/site-packages/scipy_openblas32/lib \
    PATH=/opt/venv/bin:$PATH

WORKDIR /work/batched-dgeev-cuda
# the dependency layer comes first, so that a source change does not rebuild LAPACK
COPY scripts/container/install_deps.sh /tmp/install_deps.sh
COPY requirements.txt /work/batched-dgeev-cuda/requirements.txt
COPY scripts/vf/requirements.txt /work/batched-dgeev-cuda/scripts/vf/requirements.txt
RUN sh /tmp/install_deps.sh && rm /tmp/install_deps.sh

COPY . /work/batched-dgeev-cuda
CMD ["bash"]
