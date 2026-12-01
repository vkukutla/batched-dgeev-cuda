# bench_tines_gpu against an installed Kokkos (CUDA backend) and a built libtines.a; configured by build_tines_gpu.sh:
#   cmake -DCMAKE_CXX_COMPILER=<kokkos>/bin/nvcc_wrapper -DKokkos_ROOT=<kokkos> -DTINES_SRC=<Tines>/src -DTINES_BUILD=<build>
#         -DLIBTINES=<libtines.a> -DREPO=<this repository> -DTINES_COMMIT=<sha> -DBENCH_CUDA_ARCH=sm_80 <this dir>
cmake_minimum_required(VERSION 3.16)
project(bench_tines_gpu CXX)
find_package(CUDAToolkit REQUIRED)
find_package(Kokkos REQUIRED)
add_executable(bench_tines_gpu bench_tines_gpu.cpp)
target_include_directories(bench_tines_gpu PRIVATE
  ${TINES_BUILD} ${TINES_SRC}/core ${TINES_SRC}/core/sacado ${TINES_SRC}/core/sacado/mpl ${TINES_SRC}/core/sacado/experimental
  ${TINES_SRC}/core/linear-algebra ${TINES_SRC}/core/linear-algebra/internal ${TINES_SRC}/core/time-integration
  ${REPO}/include ${REPO}/tests/common)
target_compile_definitions(bench_tines_gpu PRIVATE KOKKOS_DEPENDENCE TINES_COMMIT="${TINES_COMMIT}" BENCH_CUDA_ARCH="${BENCH_CUDA_ARCH}")
target_compile_options(bench_tines_gpu PRIVATE -Wno-deprecated-declarations)
target_link_libraries(bench_tines_gpu PRIVATE ${LIBTINES} Kokkos::kokkos)
