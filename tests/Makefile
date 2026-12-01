# CPU tests of the C++ core against reference LAPACK 3.12 (Fortran).
#
# Every unit/test_*.cpp and e2e/test_*.cpp becomes build/<name>.
#
#   make LAPACK_REF_DIR=/path/to/lapack-build test       build and run everything
#   make LAPACK_REF_DIR=... test TESTS="test_blas"       only the named binaries
#   make LAPACK_REF_DIR=... build/test_blas              build one
#
# LAPACK_REF_DIR is a CMake build (or install) of Reference LAPACK 3.12 with
# lib/liblapack.a and lib/libblas.a, compiled with -ffp-contract=off (GCC's
# default is to contract a*b+c into an FMA, which breaks bit equality):
#   cmake -S lapack-3.12.0 -B lapack-ref-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
#         -DCMAKE_Fortran_FLAGS="-ffp-contract=off" -DCMAKE_C_FLAGS="-ffp-contract=off"
#   cmake --build lapack-ref-build
# Windows: run from an MSYS2 UCRT64 shell (or with C:\msys64\ucrt64\bin first
# on PATH) so that g++ and gfortran come from the same toolchain.

LAPACK_REF_DIR ?=
CXX            ?= g++
# -ffp-contract=off: a fused multiply-add breaks bit equality (porting note 1).
CXXFLAGS       ?= -std=c++17 -O2 -ffp-contract=off -Wall -Wextra
INCLUDES       := -I../include -Icommon -I../bench
THREADFLAGS    := -pthread

LDLIBS := $(LAPACK_REF_DIR)/lib/liblapack.a $(LAPACK_REF_DIR)/lib/libblas.a -lgfortran

SRCS  := $(wildcard unit/test_*.cpp) $(wildcard e2e/test_*.cpp)
NAMES := $(sort $(basename $(notdir $(SRCS))))
TESTS ?= $(NAMES)
UNAME := $(shell uname -s)
EXE   := $(if $(or $(findstring Windows,$(OS)),$(findstring MINGW,$(UNAME)),$(findstring MSYS,$(UNAME))),.exe,)
BINS  := $(addsuffix $(EXE),$(addprefix build/,$(TESTS)))
# MinGW: msvcrt printf lacks %td/%zu; use MinGW's own C99 printf.
ifneq ($(EXE),)
CXXFLAGS += -D__USE_MINGW_ANSI_STDIO=1
endif

HEADERS := $(wildcard ../include/lapack_cpp/*.hpp) $(wildcard common/*.hpp) ../bench/bench_common.hpp

.PHONY: all test check-ref clean
all: check-ref $(BINS)

check-ref:
	@if [ -z "$(LAPACK_REF_DIR)" ] || [ ! -f "$(LAPACK_REF_DIR)/lib/liblapack.a" ]; then \
	  echo "set LAPACK_REF_DIR to a reference LAPACK build (needs lib/liblapack.a and lib/libblas.a)"; exit 1; fi

build:
	@mkdir -p build

build/%$(EXE): unit/%.cpp $(HEADERS) | build check-ref
	$(CXX) $(CXXFLAGS) $(THREADFLAGS) $(INCLUDES) -o $@ $< $(LDLIBS)

build/%$(EXE): e2e/%.cpp $(HEADERS) | build check-ref
	$(CXX) $(CXXFLAGS) $(THREADFLAGS) $(INCLUDES) -o $@ $< $(LDLIBS)

test: check-ref $(BINS)
	@fail=0; \
	for b in $(BINS); do \
	  if ./$$b > $$b.log 2>&1; then \
	    echo "PASS $$b: $$(tail -1 $$b.log)"; \
	  else \
	    echo "FAIL $$b"; tail -30 $$b.log; fail=1; \
	  fi; \
	done; \
	if [ $$fail -ne 0 ]; then echo "*** SOME TESTS FAILED"; exit 1; fi; \
	echo "ALL PASSED"

clean:
	rm -rf build
