# Porting notes

The C++ core in `include/lapack_cpp/` is a line-by-line port of the eigenvalue
path of Reference LAPACK 3.12 `DGEEV(JOBVL='N', JOBVR='N')`. There are two paths,
chosen by `HqrAlgorithm`: the default (double-shift QR at every order) and the
multishift path that follows DGEEV above order 75. Code comments refer
to the numbered notes and deviations below ("porting note 4", "deviation 3") and
to the reference keys at the end of this page.

## What is ported

The default path (`kDlahqr`):

```
DLANGE('M') + DLASCL('G')     scale A into [SMLNUM, BIGNUM]     SRC/dlange.f, SRC/dlascl.f
DGEBAL('B')                   permute + balance                 SRC/dgebal.f
DGEHRD -> DGEHD2              Householder Hessenberg reduction  SRC/dgehrd.f, SRC/dgehd2.f
   DLARFG, DLARF1F (+ ILADLC/ILADLR), DGEMV/DGER/DAXPY/DSCAL    SRC/dlarfg.f, SRC/dlarf1f.f, BLAS/SRC/*
DHSEQR('E','N') -> DLAHQR     Francis double-shift QR           SRC/dhseqr.f, SRC/dlahqr.f
   DLANV2 (2x2 standardization), DLAPY2, DNRM2 (dnrm2.f90)      SRC/dlanv2.f, SRC/dlapy2.f, BLAS/SRC/dnrm2.f90
DLASCL                        undo scaling on WR/WI             SRC/dgeev.f (label 50)
```

The multishift path (`kDlaqr0`) adds, from LAPACK 3.12.1:

```
DGEHRD -> DLAHR2, DLARFB           blocked reduction (inside DGEEV from N = 139)
DHSEQR -> DLAQR0                   multishift QR for N > 75
   DLAQR3, DLAQR2, DLAQR4          aggressive early deflation, nested windows
   DLAQR5, DLAQR1                  small-bulge multishift sweep
   DTREXC, DLAEXC, DLASY2, DLARTG, DLARFX      reordering the window's Schur form
   DORMHR -> DORMQR, DORM2R, DLARFT, DLARFB    back to Hessenberg form
   IPARMQ                          tuning values (integer tables, no LOG)
   DGEMM, DTRMM, DTRMV, DLACPY, DLASET
```

## Intentional deviations from reference DGEEV

1. **DLAHQR at every N** (default path). Reference DHSEQR uses the multishift DLAQR0 when
   N > NMIN = 75 (`SRC/iparmq.f:245`, `SRC/dhseqr.f:456`). NMIN = 75 comes from
   2007 CPU timings [Bye07]. The multishift path has no such deviation.
2. **DGEHD2 at every N** (default path). Reference DGEHRD has blocked code for
   NH >= 130 (NB = 32, NX = 128 in `SRC/ilaenv.f`). Inside DGEEV it is first
   taken at N = 139, because DGEEV passes DGEHRD LWORK - 2N, which is too small
   below that. The multishift path ports it.
3. **No DLAQR0 rescue in the core.** If DLAHQR fails to converge, the core
   returns `info > 0` with the same meaning as DGEEV: eigenvalues INFO+1..N
   converged. The batched drivers (CPU and GPU) report which matrices failed;
   the caller recomputes those few with a vendor `dgeev_`, which has the
   DLAQR0 rescue (see `bench/vendor_eigvals.hpp`). This also holds for the
   multishift path at N <= 75, where both paths run the same DLAHQR.
4. **Non-finite input returns `info = -4`.** This is DGEEV's argument number
   for A. Reference DGEEV ignores DGEBAL's `info = -3` and carries on with
   undefined ILO/IHI.

Consequences for testing (FMA contraction off on both sides):

- C++ == Fortran pipeline (DLANGE/DLASCL -> DGEBAL -> DGEHD2 -> DLAHQR) bit for
  bit at every N.
- C++ == reference `dgeev_` bit for bit for N <= 75 whenever DLAHQR converges
  (DHSEQR rescues a failed DLAHQR with DLAQR0 at every N).
- For N > 75 the default path agrees within each eigenvalue's condition bound.
- The multishift path == reference `dgeev_` (called with its workspace-query
  LWORK) bit for bit up to N = 458; above that the driver returns
  `info = -1004` and computes nothing.

## Device-compatibility rules

Everything in `include/lapack_cpp/` except `batched_cpu.hpp` compiles as CUDA
device code:

- no `std::` containers or algorithms, `new`/`malloc`, exceptions, iostream,
  recursion, function-local `static`, or virtual functions;
- the only math functions are `::sqrt`, `::fabs` and `::copysign`. `log` is not
  called: DLANV2's `SAFMN2` is the constant `2^-485`, written as the hex-float
  literal `0x1p-485`;
- the `dmax`, `dmin`, `imax`, `imin`, `fsign` and `lsame` helpers from
  `config.hpp` replace the Fortran intrinsics.

## Porting notes

Port line by line from the Fortran, keeping its operation order and
parenthesization exactly; the bit-for-bit tests depend on it.

**Constants, rounding and BLAS behavior**

1. **FMA.** Compile all C++ with `-ffp-contract=off` (GCC defaults to `fast`,
   clang on arm64 to `on`), and the reference LAPACK too. nvcc needs
   `--fmad=false` for the bit-identical build. Keep DLANV2's anti-FMA
   parentheses.
2. **Which DLAMCH value each routine uses.** Mixing these up breaks bit
   equality.

   | Routine | Values |
   |---|---|
   | DLARFG | `SAFMIN = DLAMCH('S')/DLAMCH('E')` (E, not P) |
   | DGEBAL | `SFMIN1 = DLAMCH('S')/DLAMCH('P')` |
   | DLAHQR | `SAFMIN = 'S'`, `ULP = 'P'`, `SMLNUM = SAFMIN*(NH/ULP)` |
   | DLANV2 | `EPS = 'P'` |
   | DGEEV | `SMLNUM = sqrt('S')/'P'`, `BIGNUM = 1/SMLNUM` |
   | DLASCL | `SMLNUM = 'S'` |
   | DLAPY2 | `HUGEVAL = 'O'` |

   The DLARFG choice ('E', not 'P') cannot be checked through outputs:
   rescaling by 2^969 or 2^970 is exact.
3. **DNRM2** is the 3.10+ Blue's-algorithm version (`BLAS/SRC/dnrm2.f90`), not
   the classic scale/sumsq loop. The `tsml/tbig/ssml/sbig` parameters are used
   exactly as defined there.
4. **Reference BLAS quick returns change results.**
   - DSCAL returns early when `DA == 1`.
   - DAXPY returns early when `DA == 0`.
   - DGER skips column j when `y(j) == 0`.
   - DGEMV with `BETA == 0` stores 0 into y (it does not compute `0*y`), and
     returns after the beta step when `ALPHA == 0`.
   - DGEMV 'T' accumulates `TEMP = TEMP + A(I,J)*X(I)`, then
     `Y(J) = Y(J) + ALPHA*TEMP`.
   - DGEMV 'N' computes `TEMP = ALPHA*X(J)`, then `Y(I) = Y(I) + TEMP*A(I,J)`.
   - IDAMAX keeps the first maximum (strict `>`).
5. **SIGN(A,B)** maps to `fsign` (copysign semantics, so the sign of -0.0
   counts).

**Routine-specific traps**

6. **DGEBAL loop bounds.** Port the loops as written.
   - In the row search `DO I = L, 1, -1`, L decrements inside the loop, but I
     keeps counting down from its entry value: the scan does not restart
     after a swap.
   - The inner `DO J = 1, L` reads the current L. The column search
     `DO J = K, L` works the same way with K incrementing, and its inner
     `DO I = K, L` reads the current K.
   - A plain C++ `for (int i = l; i >= 1; --i)` already matches (its init
     expression is evaluated once). The bugs are an inner loop that uses a
     snapshot of L or K from loop entry, and restarting the scan after a swap.
7. **DGEBAL NaN check.** `DISNAN(C+CA+R+RA)` -> `info = -3`, then return.
8. **DLARF1F.**
   - `LASTV` is initialized to 1, which is what is used when `TAU == 0`.
     When `TAU != 0` it starts at M ('L') or N ('R') and is trimmed past
     trailing zeros of v. `v(1)` is an implicit 1 and is never read; in
     DGEHD2 that storage actually holds beta.
   - It returns when `LASTC == 0`.
   - The `LASTV == 1` branch is `DSCAL(LASTC, ONE-TAU, ...)`.
   - With side 'L' the scan is `ILADLC(LASTV, N, C, LDC)`; with 'R' it is
     `ILADLR(M, LASTV, C, LDC)`.
9. **ILADLC/ILADLR.**
   - ILADLC returns 0 if C is all zero, because the Fortran DO variable ends
     at 0.
   - ILADLR keeps the maximum, over columns, of each column's last nonzero
     row.
   - The corner quick-tests are ported too.
10. **DLAHQR (3.12).**
    - Parameters: `KEXSH = 10`, `DAT1 = 0.75`, `DAT2 = -0.4375`,
      `ITMAX = 30*max(10,NH)`.
    - Two exceptional-shift variants, one for `MOD(KDEFL,2*KEXSH)==0` and one
      for `MOD(KDEFL,KEXSH)==0`.
    - Ahues-Tisseur deflation test [AT97].
    - "Clear out the trash" at entry: `H(J+2,J)`, `H(J+3,J)` and
      `H(IHI,IHI-2)`.
    - When `!wantt`, set `I1=L` and `I2=I` inside the loop.
    - Local `V(3)`.
    - The WANTT/WANTZ/DROT paths are ported too.
11. **DGEHRD -> DGEHD2.** Zero `TAU(1:ILO-1)` and `TAU(max(1,IHI):N-1)`, then
    call DGEHD2. The Householder vectors left below the subdiagonal are expected
    and are never read by DLAHQR.
12. **DHSEQR eigenvalue path.**
    - Copy the isolated eigenvalues: `WR(i)=H(i,i)`, `WI(i)=0` for `i<ILO` and
      `i>IHI`.
    - If `ILO==IHI`, set that one eigenvalue and return.
    - Otherwise call DLAHQR with `wantt=false`, `wantz=false`,
      `iloz=ILO`, `ihiz=IHI`.
13. **DGEEV undo-scaling** (label 50):
    - `DLASCL(CSCALE->ANRM)` on `WR(INFO+1:N)` and `WI(INFO+1:N)`, with
      `M = N-INFO`, `LDA = max(N-INFO,1)`.
    - If `INFO>0`, also apply it to `WR(1:ILO-1)` and `WI(1:ILO-1)`.
14. **DLASCL** loops in steps (CFROM1/CTO1) and returns early when `MUL == 1`.

**Calling the Fortran reference from C++ (tests)**

15. All arguments are pointers. `LOGICAL` is `int`. Every `CHARACTER` argument
    adds a trailing hidden `size_t` length (pass 1).
16. **Two libraries that both export `dgeev_`** (e.g. reference LAPACK and
    Accelerate) must never be linked into one binary. The CPU benchmark links
    reference LAPACK and the scipy-openblas32 build of OpenBLAS together, which
    is safe because the latter prefixes every symbol with `scipy_`.

**Compiler semantics**

17. **gfortran MAX/MIN.** On arm64, gfortran compiles floating-point `MAX`
    and `MIN` to `fmaxnm`/`fminnm`. The `dmax`/`dmin` ternaries in
    `config.hpp` differ from those for NaN in the second argument and for +-0.
    The operands of every floating-point MAX/MIN in the ported routines are
    non-negative (`ABS(...)` values, norms, or positive constants), so only a
    NaN operand can matter. NaN input is rejected up front (deviation 4), but a
    NaN can still arise inside a routine called directly on entries near
    overflow. Where that changes a decision, the port writes the comparison the
    way the compiled reference evaluates it (DLAHQR's deflation test, DLASY2,
    DLAQR3, DLAQR5): `MAX(SMLNUM, X)` gives `SMLNUM` when X is a NaN. The
    operand order was read from the x86-64 gfortran 16.2 build; other
    references are not checked. The driver's scaling keeps its own calls far
    from overflow.

**Test harness**

18. **Reference `XERBLA` stops the program** (`SRC/xerbla.f:86-88`).
    `tests/common/fortran_ref.hpp` defines a non-stopping
    `extern "C" void xerbla_(const char*, const int*, size_t)` that records the
    routine name and argument number; the test object's definition takes
    precedence over the archive member in `liblapack.a`.

**The multishift path**

19. **LWORK changes the results.** NWMAX and NSMAX in DLAQR0 and the block sizes
    of DGEHRD and DORMQR all depend on it. The port carries DGEEV's workspace
    query value (`dgeev_lwork`) through exactly as the Fortran does. Running
    reference DGEEV with LWORK = 3N changes its own bits on many matrices above
    N = 75 (13116 of 16900 up to order 400 in the gate sweep).
20. **H must be full.** DLAQR0 uses the lower triangle of H as workspace.
21. **No recursion.** DLARFT is recursive in 3.12.1; the port walks the same
    tree with an explicit stack. DLAQR0 -> DLAQR3 -> DLAQR4 -> DLAQR2 -> DLAHQR
    is a fixed chain of template instantiations, not recursion.
22. **The reference version matters.** A newer snapshot of Reference LAPACK
    switches DLARFT to an unblocked routine below a crossover; the port follows
    3.12.1.
23. **DLAQR4 for shifts** needs more than 75 shifts, which IPARMQ gives only for
    an active block of 3000 or more. It is ported and tested by direct calls.

## References

- **[LAP12]** Reference LAPACK 3.12, <https://github.com/Reference-LAPACK/lapack>.
  The Fortran sources (`SRC/`, `BLAS/SRC/`) that the line numbers in the code
  comments refer to.
- **[LUG99]** E. Anderson et al., *LAPACK Users' Guide*, 3rd ed., SIAM, 1999.
- **[GVL13]** G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th ed.,
  Johns Hopkins University Press, 2013.
- **[Fra61]** J. G. F. Francis, "The QR transformation", *The Computer Journal*,
  4(3):265-271, 1961, and 4(4):332-345, 1962.
- **[MPW70]** R. S. Martin, G. Peters and J. H. Wilkinson, "The QR algorithm for
  real Hessenberg matrices", *Numerische Mathematik*, 14:219-231, 1970.
- **[AT97]** M. Ahues and F. Tisseur, "A new deflation criterion for the QR
  algorithm", LAPACK Working Note 122, 1997.
- **[Wat07]** D. S. Watkins, *The Matrix Eigenvalue Problem: GR and Krylov
  Subspace Methods*, SIAM, 2007.
- **[Wat11]** D. S. Watkins, "Francis's algorithm", *American Mathematical
  Monthly*, 118(5):387-403, 2011.
- **[BBM02]** K. Braman, R. Byers and R. Mathias, "The multishift QR algorithm,
  Parts I and II", *SIAM J. Matrix Anal. Appl.*, 23(4):929-973, 2002.
- **[Bye07]** R. Byers, "LAPACK 3.1 xHSEQR: Tuning and implementation notes on
  the small bulge multi-shift QR algorithm with aggressive early deflation",
  LAPACK Working Note 187, 2007.
- **[PR69]** B. N. Parlett and C. Reinsch, "Balancing a matrix for calculation
  of eigenvalues and eigenvectors", *Numerische Mathematik*, 13:293-304, 1969.
- **[JLL14]** R. James, J. Langou and B. R. Lowery, "On matrix balancing and
  eigenvector computation", arXiv:1401.5766, 2014.
- **[Hou58]** A. S. Householder, "Unitary triangularization of a nonsymmetric
  matrix", *Journal of the ACM*, 5(4):339-342, 1958.
- **[Blu78]** J. L. Blue, "A portable Fortran program to find the Euclidean
  norm of a vector", *ACM Trans. Math. Softw.*, 4(1):15-23, 1978.
- **[And17]** E. Anderson, "Algorithm 978: Safe scaling in the Level 1 BLAS",
  *ACM Trans. Math. Softw.*, 44(1):1-28, 2017.
- **[BR14]** D. A. Bini and L. Robol, "Solving secular and polynomial
  equations: A multiprecision algorithm", *J. Comput. Appl. Math.*,
  272:276-292, 2014. Ehrlich-Aberth iteration on secular equations.
