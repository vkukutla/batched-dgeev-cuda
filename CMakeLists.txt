# Batched LAPACK DGEEV (eigenvalues only): header-only C++ core, CUDA kernels, tests, benchmarks.
#
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release [options]
#   cmake --build build -j
#   ctest --test-dir build --output-on-failure
#
# Options:
#   BUILD_CUDA                 ON   CUDA library lapack_cpp_cuda and the GPU tests/benchmarks
#   BUILD_TESTS                ON   tests (CPU tests need reference LAPACK, see LAPACK_REF_DIR)
#   BUILD_BENCH                ON   benchmarks
#   BUILD_EXAMPLES             ON   examples
#   BUILD_PYTHON_BINDING       OFF  shared library lapack_cpp_c (C interface) for python/batched_dgeev.py
#   LAPACK_CPP_BIT_IDENTICAL   ON   no FMA contraction anywhere (--fmad=false for CUDA, -ffp-contract=off
#                                   or /fp:strict for host code): GPU results are bit-identical to the CPU
#                                   core, which is bit-identical to reference LAPACK. OFF: faster kernels,
#                                   results differ in the last bits (the GPU test then runs in tolerance mode).
#                                   OFF also defines LAPACK_CPP_ALLOW_INEXACT for every target, which turns the
#                                   fast-math #error guards of the headers off and makes the tests only report
#                                   the run-time self-test (check_bit_identical_build) instead of requiring it.
#   CMAKE_CUDA_ARCHITECTURES   80;86;89;90 (or "native")
#   LAPACK_REF_DIR             reference LAPACK 3.12 build with lib/liblapack.a and lib/libblas.a, built with
#                              -ffp-contract=off (see tests/Makefile). Or set LAPACK_REFERENCE_LIBS to the
#                              full link line. Needed by the CPU tests, the case dumper and bench_cpu's ref row.
#                              Must come from the same toolchain as the C++ compiler (gfortran + g++).
#   OPENBLAS_DIR               directory with the scipy-openblas32 library (bench_cpu openblas rows)
#   EIGEN_DIR                  directory containing Eigen/ (bench_cpu eigen row)
cmake_minimum_required(VERSION 3.18)
project(batched_dgeev LANGUAGES CXX)

option(BUILD_CUDA "Build the CUDA library and GPU programs" ON)
option(BUILD_TESTS "Build the tests" ON)
option(BUILD_BENCH "Build the benchmarks" ON)
option(BUILD_EXAMPLES "Build the examples" ON)
option(BUILD_PYTHON_BINDING "Build the shared library lapack_cpp_c for python/batched_dgeev.py (needs BUILD_CUDA)" OFF)
option(LAPACK_CPP_BIT_IDENTICAL "No FMA contraction (bit-identical GPU/CPU/reference results)" ON)
set(LAPACK_REF_DIR "" CACHE PATH "Reference LAPACK 3.12 build directory (lib/liblapack.a, lib/libblas.a)")
set(LAPACK_REFERENCE_LIBS "" CACHE STRING "Explicit link line for reference LAPACK (overrides LAPACK_REF_DIR)")
set(OPENBLAS_DIR "" CACHE PATH "scipy-openblas32 library directory (bench_cpu openblas rows)")
set(EIGEN_DIR "" CACHE PATH "Directory containing Eigen/ (bench_cpu eigen row)")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Threads REQUIRED)

# ---- host floating-point flags: never contract a*b+c (porting note 1) ----
if(MSVC)
  set(HOST_FP_FLAG "/fp:strict")
else()
  set(HOST_FP_FLAG "-ffp-contract=off")
endif()

# ---- the header-only CPU core ----
add_library(lapack_cpp INTERFACE)
target_include_directories(lapack_cpp INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(lapack_cpp INTERFACE Threads::Threads)
target_compile_options(lapack_cpp INTERFACE $<$<COMPILE_LANGUAGE:CXX>:${HOST_FP_FLAG}>)
if(NOT LAPACK_CPP_BIT_IDENTICAL)
  target_compile_definitions(lapack_cpp INTERFACE LAPACK_CPP_ALLOW_INEXACT)
endif()
if(MINGW)
  target_compile_definitions(lapack_cpp INTERFACE __USE_MINGW_ANSI_STDIO=1)
endif()

set(TEST_COMMON ${CMAKE_CURRENT_SOURCE_DIR}/tests/common)

# ---- reference LAPACK (optional) ----
set(REF_LIBS "")
if(LAPACK_REFERENCE_LIBS)
  set(REF_LIBS ${LAPACK_REFERENCE_LIBS})
elseif(LAPACK_REF_DIR)
  set(REF_LIBS ${LAPACK_REF_DIR}/lib/liblapack.a ${LAPACK_REF_DIR}/lib/libblas.a gfortran)
endif()
if(REF_LIBS AND MSVC)
  message(WARNING "Reference LAPACK (gfortran) cannot be linked into MSVC binaries; the targets that need it "
                  "are skipped. Build them with MinGW (tests/Makefile, bench/Makefile, scripts/build.ps1 dump).")
  set(REF_LIBS "")
endif()
if(REF_LIBS)
  message(STATUS "Reference LAPACK: ${REF_LIBS}")
else()
  message(STATUS "Reference LAPACK: not configured (CPU tests, case dumper and bench_cpu's ref row are skipped)")
endif()

# ---- CUDA ----
if(BUILD_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90")
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  find_package(CUDAToolkit REQUIRED)
  if(LAPACK_CPP_BIT_IDENTICAL)
    set(KERNEL_FP_FLAGS --fmad=false)
  else()
    set(KERNEL_FP_FLAGS "")
  endif()
  set(CUDA_HOST_FP -Xcompiler=${HOST_FP_FLAG})

  add_library(lapack_cpp_cuda STATIC
    cuda/dgeev_eigvals_batched.cu
    cuda/dgeev_eigvals_multigpu.cu
    cuda/dgeev_eigvals_pipeline.cu
    cuda/dpr1_eigvals_ea.cu
    cuda/dpr1_eigvals_driver.cu
    cuda/lapack_cpp_c.cu)
  target_include_directories(lapack_cpp_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cuda)
  target_link_libraries(lapack_cpp_cuda PUBLIC lapack_cpp CUDA::cudart)
  target_compile_options(lapack_cpp_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${KERNEL_FP_FLAGS} ${CUDA_HOST_FP}>)

  # Shared library with the C interface for python/batched_dgeev.py (static CUDA runtime, no cudart DLL to find).
  if(BUILD_PYTHON_BINDING)
    add_library(lapack_cpp_c SHARED
      cuda/dgeev_eigvals_batched.cu
      cuda/dgeev_eigvals_multigpu.cu
      cuda/dgeev_eigvals_pipeline.cu
      cuda/dpr1_eigvals_ea.cu
      cuda/dpr1_eigvals_driver.cu
      cuda/lapack_cpp_c.cu)
    target_include_directories(lapack_cpp_c PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cuda)
    target_link_libraries(lapack_cpp_c PUBLIC lapack_cpp)
    set_target_properties(lapack_cpp_c PROPERTIES CUDA_RUNTIME_LIBRARY Static POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(lapack_cpp_c PRIVATE LCU_SHARED LCU_BUILDING)
    target_compile_options(lapack_cpp_c PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${KERNEL_FP_FLAGS} ${CUDA_HOST_FP}>)
  endif()

  # A CUDA executable linked to the library, compiled with the same floating-point flags.
  function(cuda_exe name)
    add_executable(${name} ${ARGN})
    target_include_directories(${name} PRIVATE ${TEST_COMMON} ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu
                                               ${CMAKE_CURRENT_SOURCE_DIR}/bench)
    target_compile_options(${name} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${KERNEL_FP_FLAGS} ${CUDA_HOST_FP}>)
    target_link_libraries(${name} PRIVATE lapack_cpp_cuda)
    if(LAPACK_CPP_BIT_IDENTICAL)
      target_compile_definitions(${name} PRIVATE BENCH_BITBUILD)
    endif()
  endfunction()
endif()

# ---- tests ----
if(BUILD_TESTS)
  enable_testing()
  if(REF_LIBS)
    file(GLOB CPU_TEST_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit/test_*.cpp ${CMAKE_CURRENT_SOURCE_DIR}/tests/e2e/test_*.cpp)
    foreach(src ${CPU_TEST_SRCS})
      get_filename_component(name ${src} NAME_WE)
      add_executable(${name} ${src})
      target_include_directories(${name} PRIVATE ${TEST_COMMON} ${CMAKE_CURRENT_SOURCE_DIR}/bench)
      target_link_libraries(${name} PRIVATE lapack_cpp ${REF_LIBS})
      add_test(NAME ${name} COMMAND ${name})
    endforeach()
    # Reference file for the GPU test (CPU core results and dgeevx condition bounds).
    add_executable(dump_cpu_cases tests/gpu/dump_cpu_cases.cpp)
    target_include_directories(dump_cpu_cases PRIVATE ${TEST_COMMON} ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu)
    target_link_libraries(dump_cpu_cases PRIVATE lapack_cpp ${REF_LIBS})
    set(CASES_BIN ${CMAKE_CURRENT_BINARY_DIR}/cases.bin)
    add_custom_command(OUTPUT ${CASES_BIN} COMMAND dump_cpu_cases ${CASES_BIN} 80 DEPENDS dump_cpu_cases)
    add_custom_target(dump_cases ALL DEPENDS ${CASES_BIN})
  endif()
  add_executable(global_path_mingw_check tests/gpu/global_path_mingw_check.cpp)
  target_include_directories(global_path_mingw_check PRIVATE ${TEST_COMMON})
  target_link_libraries(global_path_mingw_check PRIVATE lapack_cpp)

  if(BUILD_CUDA)
    cuda_exe(test_gpu_vs_cpu tests/gpu/test_gpu_vs_cpu.cu)
    if(LAPACK_CPP_BIT_IDENTICAL)
      target_compile_definitions(test_gpu_vs_cpu PRIVATE GPU_TEST_EXPECT_BITS)
    endif()
    if(CASES_BIN)
      add_test(NAME gpu_vs_cpu COMMAND test_gpu_vs_cpu --ref ${CASES_BIN} --big)
    elseif(LAPACK_CPP_BIT_IDENTICAL)
      add_test(NAME gpu_vs_cpu COMMAND test_gpu_vs_cpu --big)  # pool generated in process
    endif()
    cuda_exe(test_global_path tests/gpu/test_global_path.cu)
    add_test(NAME global_path_forced COMMAND test_global_path --forced)
    cuda_exe(test_multigpu tests/gpu/test_multigpu.cu)
    add_test(NAME multigpu COMMAND test_multigpu)
    cuda_exe(test_pipeline tests/gpu/test_pipeline.cu)
    add_test(NAME pipeline COMMAND test_pipeline)
    cuda_exe(test_launch_plan tests/gpu/test_launch_plan.cu)
    add_test(NAME launch_plan COMMAND test_launch_plan)
    cuda_exe(test_hybrid_probe tests/gpu/test_hybrid_probe.cu)
    add_test(NAME hybrid_probe COMMAND test_hybrid_probe)
    if(LAPACK_CPP_BIT_IDENTICAL)  # also compare with the CPU core (needs bit identity)
      target_compile_definitions(test_pipeline PRIVATE GPU_TEST_EXPECT_BITS)
      target_compile_definitions(test_hybrid_probe PRIVATE GPU_TEST_EXPECT_BITS)
    endif()
    cuda_exe(test_ea tests/gpu/test_ea.cu)
    add_test(NAME ea COMMAND test_ea)
    cuda_exe(test_rounding_selftest tests/gpu/test_rounding_selftest.cu)
    add_test(NAME rounding_selftest COMMAND test_rounding_selftest)
    cuda_exe(test_ea_rigor tests/gpu/test_ea_rigor.cu)
    add_test(NAME ea_rigor COMMAND test_ea_rigor)
    add_test(NAME ea_rigor_sweeps64 COMMAND test_ea_rigor --max-sweeps 64 --n 33,80 --seeds 4)
    # C binding test (cuda/lapack_cpp_c.h): needs a C compiler
    include(CheckLanguage)
    check_language(C)
    if(CMAKE_C_COMPILER)
      enable_language(C)
      add_executable(test_c_api tests/c/test_c_api.c)
      target_include_directories(test_c_api PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cuda)
      set_target_properties(test_c_api PROPERTIES LINKER_LANGUAGE CUDA)
      target_link_libraries(test_c_api PRIVATE lapack_cpp_cuda)
      add_test(NAME c_api COMMAND test_c_api)
    endif()
    if(NOT LAPACK_CPP_BIT_IDENTICAL)
      set_tests_properties(global_path_forced multigpu PROPERTIES DISABLED TRUE)  # they demand bit identity
    endif()
  endif()
endif()

# ---- benchmarks ----
if(BUILD_BENCH)
  add_executable(bench_cpu bench/bench_cpu.cpp)
  target_include_directories(bench_cpu PRIVATE ${TEST_COMMON} ${CMAKE_CURRENT_SOURCE_DIR}/bench)
  target_link_libraries(bench_cpu PRIVATE lapack_cpp)
  if(REF_LIBS)
    target_link_libraries(bench_cpu PRIVATE ${REF_LIBS})
  else()
    target_compile_definitions(bench_cpu PRIVATE BENCH_NO_REFERENCE)
  endif()
  if(OPENBLAS_DIR)
    find_library(SCIPY_OPENBLAS NAMES scipy_openblas libscipy_openblas PATHS ${OPENBLAS_DIR} NO_DEFAULT_PATH)
    if(SCIPY_OPENBLAS)
      target_sources(bench_cpu PRIVATE bench/vendor_openblas.cpp)
      target_compile_definitions(bench_cpu PRIVATE BENCH_HAVE_VENDOR VENDOR_SCIPY_OPENBLAS)
      target_link_libraries(bench_cpu PRIVATE ${SCIPY_OPENBLAS})
      if(WIN32)  # the DLL must sit next to the executable
        add_custom_command(TARGET bench_cpu POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
                           ${OPENBLAS_DIR}/libscipy_openblas.dll $<TARGET_FILE_DIR:bench_cpu>)
      endif()
    else()
      message(WARNING "OPENBLAS_DIR=${OPENBLAS_DIR}: libscipy_openblas not found; no openblas rows")
    endif()
  endif()
  if(EIGEN_DIR)
    target_include_directories(bench_cpu SYSTEM PRIVATE ${EIGEN_DIR})
    target_compile_definitions(bench_cpu PRIVATE BENCH_HAVE_EIGEN)
  endif()

  if(REF_LIBS)
    add_executable(families_ref bench/families_ref.cpp)
    target_include_directories(families_ref PRIVATE ${TEST_COMMON} ${CMAKE_CURRENT_SOURCE_DIR}/bench)
    target_link_libraries(families_ref PRIVATE lapack_cpp ${REF_LIBS})
  endif()

  add_executable(cpu_ref_bench bench/cpu_ref_bench.cpp)
  target_include_directories(cpu_ref_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/bench)
  target_link_libraries(cpu_ref_bench PRIVATE lapack_cpp)

  if(BUILD_CUDA)
    cuda_exe(bench_gpu_eigvals bench/bench_gpu_eigvals.cu)
    target_link_libraries(bench_gpu_eigvals PRIVATE CUDA::cusolver)
    cuda_exe(bench_multigpu bench/bench_multigpu.cu)
    cuda_exe(bench_overlap bench/bench_overlap.cu)
    cuda_exe(bench_hybrid_probe bench/bench_hybrid_probe.cu)
    cuda_exe(bench_ea bench/bench_ea.cu)
    cuda_exe(bench_ea_rigor bench/bench_ea_rigor.cu bench/legacy/dpr1_eigvals_ea_legacy.cu)
    cuda_exe(bench_families bench/bench_families.cu)
    cuda_exe(timer_check bench/timer_check.cu)  # validation of the benchmark timers (README: reproduction section)
  endif()
endif()

# ---- examples ----
if(BUILD_EXAMPLES)
  add_executable(example_cpu examples/example_cpu.cpp)
  target_link_libraries(example_cpu PRIVATE lapack_cpp)
  if(BUILD_CUDA)
    cuda_exe(example_gpu examples/example_gpu.cu)
    cuda_exe(example_ea examples/example_ea.cu)
    include(CheckLanguage)
    check_language(C)
    if(CMAKE_C_COMPILER)
      enable_language(C)
      add_executable(example_c examples/example_c.c)
      target_include_directories(example_c PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cuda)
      set_target_properties(example_c PROPERTIES LINKER_LANGUAGE CUDA)
      target_link_libraries(example_c PRIVATE lapack_cpp_cuda)
    endif()
  endif()
endif()
