# Dense-path validation tools (scripts/run_dense_validation.sh). CPU only; the GPU runner is built with nvcc (see dense_gpu_run.cu).
#
#   make LAPACK_REF_DIR=/path/to/lapack-ref-build MATGEN_DIR=/path/to/lapack/TESTING/MATGEN
#   make ... run          full pipeline into ../../results/dense_validation (see ../../scripts/run_dense_validation.sh)
#
# LAPACK_REF_DIR: CMake build of reference LAPACK 3.12 with -ffp-contract=off (as tests/Makefile).
# MATGEN_DIR: the TESTING/MATGEN directory of the LAPACK 3.12 source (DLATME/DLATMS/DLATMR).
LAPACK_REF_DIR ?=
MATGEN_DIR     ?=
CXX            ?= g++
# make predefines FC=f77, so ?= would never apply
ifeq ($(origin FC),default)
FC             := gfortran
endif
FFLAGS         ?= -O2 -ffp-contract=off
CXXFLAGS       ?= -std=c++17 -O2 -ffp-contract=off -Wall -Wextra
INCLUDES       := -I../../include -I../common -I../../bench -I.
UNAME := $(shell uname -s)
EXE   := $(if $(or $(findstring Windows,$(OS)),$(findstring MINGW,$(UNAME)),$(findstring MSYS,$(UNAME))),.exe,)
ifneq ($(EXE),)
CXXFLAGS += -D__USE_MINGW_ANSI_STDIO=1
endif
REFLIBS := $(LAPACK_REF_DIR)/lib/liblapack.a $(LAPACK_REF_DIR)/lib/libblas.a -lgfortran
HDRS := $(wildcard ../../include/lapack_cpp/*.hpp) $(wildcard ../common/*.hpp) $(wildcard *.hpp)

.PHONY: all clean
all: build/dense_validate$(EXE) build/dense_digest$(EXE) build/dpr1_conditioning$(EXE) build/bench_dense_baseline$(EXE) \
     build/gen_lapack_types$(EXE) build/order_sweep$(EXE) build/fpenv_experiment$(EXE)

build:
	@mkdir -p build

build/dense_validate$(EXE): dense_validate.cpp $(HDRS) | build
	$(CXX) $(CXXFLAGS) -pthread $(INCLUDES) -o $@ dense_validate.cpp $(REFLIBS)

build/bench_dense_baseline$(EXE): ../../bench/bench_dense_baseline.cpp $(HDRS) | build
	$(CXX) $(CXXFLAGS) -pthread $(INCLUDES) -o $@ ../../bench/bench_dense_baseline.cpp $(REFLIBS)

build/order_sweep$(EXE): order_sweep.cpp $(HDRS) | build
	$(CXX) $(CXXFLAGS) -pthread $(INCLUDES) -o $@ order_sweep.cpp $(REFLIBS)

build/dense_digest$(EXE): dense_digest.cpp dense_inputs.hpp $(HDRS) | build
	$(CXX) $(CXXFLAGS) -pthread $(INCLUDES) -o $@ dense_digest.cpp

build/dpr1_conditioning$(EXE): dpr1_conditioning.cpp $(HDRS) | build
	$(CXX) $(CXXFLAGS) -pthread $(INCLUDES) -o $@ dpr1_conditioning.cpp

# FTZ/DAZ experiment (x86): build/fpenv_experiment > ../../results/fpenv/ftz_daz_experiment.txt
build/fpenv_experiment$(EXE): fpenv_experiment.cpp $(HDRS) | build
	$(CXX) $(CXXFLAGS) -pthread $(INCLUDES) -o $@ fpenv_experiment.cpp

# LAPACK TESTING/MATGEN generators (DLATME, DLATMS, DLATMR and their helpers) plus the type generator.
build/libmatgen.a: | build
	cd build && $(FC) $(FFLAGS) -c $(MATGEN_DIR)/d*.f && ar rcs libmatgen.a d*.o
build/gen_lapack_types$(EXE): gen_lapack_types.f90 build/libmatgen.a | build
	$(FC) $(FFLAGS) -o $@ gen_lapack_types.f90 build/libmatgen.a $(REFLIBS)

clean:
	rm -rf build
