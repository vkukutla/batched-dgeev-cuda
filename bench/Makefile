# CPU benchmarks (MinGW g++ on Windows, or gcc/clang elsewhere).
#
#   make LAPACK_REF_DIR=... [OPENBLAS_DIR=...] [EIGEN_DIR=...]     build
#   make ... smoke                                                tiny functional run
#   make clean
#
# Binaries (in build/):
#   bench_cpu      ours vs reference dgeev_ vs OpenBLAS dgeev_ vs Eigen (bench_cpu.cpp)
#   cpu_ref_bench  times the CPU core on a bench_gpu_eigvals --dump file
#                  (burst and sustained; the CPU side of the GPU table)
#
# Variables:
#   LAPACK_REF_DIR  reference LAPACK 3.12 build with lib/liblapack.a, lib/libblas.a
#                   (see tests/Makefile). Empty: bench_cpu is built without the ref
#                   row and compares accuracy against "ours".
#   OPENBLAS_DIR    directory holding the scipy-openblas32 wheel's
#                   libscipy_openblas.dll (Windows) / libscipy_openblas.so, i.e.
#                   <wheel>/scipy_openblas32/lib. Get it with
#                     python -m pip download scipy-openblas32 --no-deps --only-binary=:all: -d DIR
#                   and unzip the .whl. Empty: no openblas rows. The DLL is copied
#                   next to the executable.
#   EIGEN_DIR       directory that contains Eigen/ (Eigen 3.4.0 source tree).
#                   Empty: no eigen row.
#   NATIVE=1        add -march=native (default: no ISA flags, SSE2 on x86-64)

LAPACK_REF_DIR ?=
OPENBLAS_DIR   ?=
EIGEN_DIR      ?=
CXX            ?= g++
# -ffp-contract=off keeps the core bit-identical to reference LAPACK (porting note 1).
CXXFLAGS       ?= -std=c++17 -O2 -ffp-contract=off -Wall -Wextra
ifeq ($(NATIVE),1)
CXXFLAGS += -march=native
endif
INCLUDES := -I../include -I../tests/common -I.
UNAME := $(shell uname -s)
EXE   := $(if $(or $(findstring Windows,$(OS)),$(findstring MINGW,$(UNAME)),$(findstring MSYS,$(UNAME))),.exe,)
ifneq ($(EXE),)
CXXFLAGS += -D__USE_MINGW_ANSI_STDIO=1
endif

DEFS :=
SRCS := bench_cpu.cpp
LIBS :=
POST :=
ifneq ($(LAPACK_REF_DIR),)
LIBS += $(LAPACK_REF_DIR)/lib/liblapack.a $(LAPACK_REF_DIR)/lib/libblas.a -lgfortran
else
DEFS += -DBENCH_NO_REFERENCE
endif
ifneq ($(OPENBLAS_DIR),)
DEFS += -DBENCH_HAVE_VENDOR
SRCS += vendor_openblas.cpp
ifneq ($(EXE),)
LIBS += $(OPENBLAS_DIR)/libscipy_openblas.dll
POST = cp -f "$(OPENBLAS_DIR)/libscipy_openblas.dll" build/
else
LIBS += -L$(OPENBLAS_DIR) -lscipy_openblas -Wl,-rpath,$(OPENBLAS_DIR)
endif
endif
ifneq ($(EIGEN_DIR),)
DEFS += -DBENCH_HAVE_EIGEN
INCLUDES += -isystem $(EIGEN_DIR)
endif

HEADERS := $(wildcard ../include/lapack_cpp/*.hpp) $(wildcard ../tests/common/*.hpp) $(wildcard *.hpp)

# Intel oneMKL build (not part of `all`):  make MKL_DIR=<dir with libmkl_rt.so[.N] and include/> build/bench_cpu_mkl
#   pip install mkl mkl-include   gives MKL_DIR=<venv>/lib (libmkl_rt.so.N) and <venv>/include (mkl_lapacke.h)
# No reference LAPACK (MKL exports the same dgeev_), so accuracy is measured against "ours". The rows are printed as
# mkl, mkl_lahqr and mkl_lapacke.
MKL_DIR     ?=
MKL_INCLUDE ?= $(MKL_DIR)/../include
MKL_LIB     ?= $(firstword $(wildcard $(MKL_DIR)/libmkl_rt.so $(MKL_DIR)/libmkl_rt.so.*))
build/bench_cpu_mkl: bench_cpu.cpp vendor_openblas.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -pthread -DBENCH_NO_REFERENCE -DBENCH_HAVE_VENDOR -DVENDOR_MKL -DBENCH_HAVE_MKL_LAPACKE -DBENCH_VENDOR_LABEL=mkl $(if $(EIGEN_DIR),-DBENCH_HAVE_EIGEN -isystem $(EIGEN_DIR)) -I$(MKL_INCLUDE) $(INCLUDES) -o $@ bench_cpu.cpp vendor_openblas.cpp $(MKL_LIB) -Wl,-rpath,$(MKL_DIR)

# Windows (MinGW): link the DLL itself.  pip install mkl mkl-include  gives MKL_DIR=<venv>/Library/bin with
# mkl_rt.N.dll and <venv>/Library/include. Put MKL_DIR on PATH to run the program.
MKL_DLL     ?= $(firstword $(wildcard $(MKL_DIR)/mkl_rt.*.dll))
build/bench_cpu_mkl.exe: bench_cpu.cpp vendor_openblas.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -pthread -DBENCH_NO_REFERENCE -DBENCH_HAVE_VENDOR -DVENDOR_MKL -DBENCH_HAVE_MKL_LAPACKE -DBENCH_VENDOR_LABEL=mkl -isystem $(MKL_INCLUDE) $(INCLUDES) -o $@ bench_cpu.cpp vendor_openblas.cpp $(MKL_DLL)

build/bench_mkl_cbwr: bench_mkl_cbwr.cpp vendor_openblas.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -pthread -DBENCH_HAVE_VENDOR -DVENDOR_MKL -I$(MKL_INCLUDE) $(INCLUDES) -o $@ bench_mkl_cbwr.cpp vendor_openblas.cpp $(MKL_LIB) -Wl,-rpath,$(MKL_DIR)

.PHONY: all smoke clean
all: build/bench_cpu$(EXE) build/cpu_ref_bench$(EXE)

build:
	@mkdir -p build

build/bench_cpu$(EXE): $(SRCS) $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -pthread $(DEFS) -DVENDOR_SCIPY_OPENBLAS $(INCLUDES) -o $@ $(SRCS) $(LIBS)
	$(POST)

build/cpu_ref_bench$(EXE): cpu_ref_bench.cpp cpu_timing.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -pthread $(INCLUDES) -static -o $@ cpu_ref_bench.cpp

# Tiny functional run: proves the harness works, far too small to time.
smoke: build/bench_cpu$(EXE)
	OPENBLAS_NUM_THREADS=1 ./build/bench_cpu$(EXE) --ns 16,80 --batch 64 --reps 2 --threads 1,0

clean:
	rm -rf build
