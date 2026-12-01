// Unit test: lapack_cpp DLAQR2 and dlaqr2_lwork vs the reference DLAQR2, bit
// for bit. The cases and the comparison are those of the DLAQR3 test (the two
// routines share their arguments and their body); see test_dlaqr3.cpp.
// make does not track this include: rebuild after editing that file alone.
#define TEST_DLAQR2
#include "test_dlaqr3.cpp"
