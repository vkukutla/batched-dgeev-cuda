#pragma once
// INFO codes of the multishift QR path that are not LAPACK's. The values are
// outside LAPACK's range (negative argument numbers, positive convergence
// failures), so they cannot be mistaken for either.
namespace lapack_cpp {

// The DGEEV driver's multishift path is verified bit for bit against reference
// DGEEV for orders up to this one; above it the driver returns
// kUnsupportedOrder and computes nothing.
constexpr int kMaxMultishiftN = 458;
constexpr int kUnsupportedOrder = -1004;

// The three codes below reported branches that were not ported yet (blocked
// DGEHRD, blocked DORMQR, DLAQR4). All are ported and nothing returns these any
// more; the values are kept for callers that tally them.
constexpr int kUnportedDgehrdBlocked = -1001;
constexpr int kUnportedDormqrBlocked = -1002;
constexpr int kUnportedDlaqr4 = -1003;

}  // namespace lapack_cpp
