# How it works, in detail

[← README](../README.md#how-it-works) · the design of the dense kernel and of the Ehrlich–Aberth path, and why the two non-obvious restructurings keep the results bit-identical.

## How the dense kernel works

```mermaid
flowchart LR
    subgraph batch["batch in device memory"]
        A1["A₁"] --- A2["A₂"] --- Ad["…"] --- AB["A_B"]
    end
    subgraph block["one thread block per matrix (32 to 192 threads)"]
        direction LR
        S["scale<br/>DLASCL"] --> B["balance<br/>DGEBAL"] --> Hs["Hessenberg<br/>DGEHD2"] --> Q["double-shift QR<br/>DLAHQR"] --> U["unscale<br/>wr, wi, info"]
    end
    batch --> block
```

**One thread block per matrix.** There is little parallelism inside one small matrix. The Francis bulge chase is a chain of thousands of dependent steps, each an order-3 reflector followed by an update of a few rows and columns. So the kernel takes its parallelism across matrices and, inside a matrix, uses the block's threads only where LAPACK's loops already have independent iterations. The host is not involved between stages.

| Stage | Piece | Threads |
|---|---|---|
| Scaling | `DLANGE`, `DLASCL` | thread 0 |
| Balancing | permutation search | thread 0 |
| | scaling sweep | parallel decisions, serial application (below) |
| Reduction | reflector (`DLARFG`) | thread 0 |
| | two-sided update (`DGEMV`, `DGER`) | split over the free index |
| QR sweep | deflation and bulge-start searches | one index per thread, then `atomicMax` |
| | shifts | every thread, redundantly |
| | order-3 reflector | thread 0 |
| | update of rows, then of columns | split over columns, then rows |
| | 2×2 standardization (`DLANV2`) | thread 0 |

**The free-index rule.** A loop is split across threads only over an index whose iterations are independent, and every sum stays inside one thread in the Fortran's order. A tree reduction across threads would change the rounding. Under this rule parallelization changes *which thread* performs an operation, never its operands or their order. That is why the GPU, compiled with `--fmad=false`, returns the CPU's eigenvalues bit for bit, and why the result does not depend on the batch size, the number of threads or the device. A simplified version of the left Householder update:

```cpp
// C <- (I - tau v v^T) C, with v(1) = 1.
// w_j = v^T C(:, j) is a dot product down column j: threads split the columns,
// and each thread computes its dot products serially, in LAPACK's order.
for (int j = j0 + tid; j <= j1; j += nthreads) {
  double w = C(1, j);
  for (int i = 2; i <= m; ++i) w += v[i] * C(i, j);
  C(1, j) -= tau * w;
  for (int i = 2; i <= m; ++i) C(i, j) -= tau * v[i] * w;
}
```

**Parallel balancing.** LAPACK's `DGEBAL` visits the rows and columns one at a time, and each decision depends on the scalings before it, which comes to about 320 dependent norm computations per 80×80 matrix (mean 324.8 over 200 matrices; `results/balancing_rounds.txt`). But nothing changes until some index actually scales, so every index can decide speculatively from the current matrix, and the smallest index that decides to scale is exactly the first change the serial loop would have made. The kernel applies that one scaling (exact power-of-two multiplies) and lets the later indices decide again. This gives the same sequence of scalings in about 100 parallel rounds (mean 104.2) instead of about 320 serial steps. The equivalence is a short induction on the number of scalings (Proposition 1 [below](#why-the-restructurings-are-exact)), valid when `dnrm2` and the decision are evaluated with the same floating-point operations in the same order as the Fortran, that is without FMA contraction.

**Where the matrix lives.** The same kernel body runs with the matrix in shared memory or in per-block global memory. At order 80 only one shared-memory block fits on a multiprocessor of the 4070 S, against several global-memory blocks. The kernel spends its time waiting on short dependent chains, so more resident blocks win, and on the 4070 S the global path is 2.5 times faster at order 80. The A100 has 32 FP64 units per multiprocessor against two, and room for three order-80 matrices in shared memory: there the shared-memory path is 1.7 times faster at order 80 (up to order 100) and the global path wins from about order 111. The default policy picks shared memory for n ≤ 48 or when the whole batch fits in one wave, and global memory otherwise; the thresholds read the device's FP64 rate. Both constants were measured on two GPUs (one of each class), and `Options::storage` overrides them.

**Tuning that kept bit identity** (order 80, kernel µs per matrix, a development history on the 4070 S): parallel balancing decisions 149 → 120; reflector fast path that decides rare branches on bit patterns 120 → 97; smaller changes to the updates and divisions 97 → 85.9; balancing decisions in windows of one warp 85.9 → 77.8; storage and thread-count policy, default path 313 → 72.7. A look-ahead scheme and a Hessenberg-only shared-memory layout were tried and rejected. These are development measurements; their logs are archived as such.

## The Ehrlich–Aberth path for diagonal-plus-rank-one matrices

Many batches have structure. If each matrix has the form

$$H = \Lambda - \tfrac{1}{d}\, b c^{\mathsf T},$$

with $\Lambda$ diagonal (or block diagonal with 2×2 blocks for complex-conjugate pairs), then its eigenvalues are the zeros of the secular function

$$\sigma(z) = d + \sum_{k=1}^{n} \frac{r_k}{z - p_k},$$

where the $p_k$ are the eigenvalues of $\Lambda$ and the $r_k$ follow from $b$ and $c$. The relaxed vector-fitting pole relocation of Gustavsen (2006, Eq. 10) is exactly this problem, with $d = \tilde d$ and the vector-fitting guard $|\tilde d| \ge 10^{-8}$ guaranteeing $d \ne 0$. If you have $p$, $r$ and $d$, you don't need a dense eigensolver.

`dpr1_eigvals_ea.cu` runs the Ehrlich–Aberth iteration on $\sigma$ with one thread per zero,

$$z_i \leftarrow z_i - \left(\frac{\sigma'(z_i)}{\sigma(z_i)} + \sum_{k}\frac{1}{z_i-p_k} - \sum_{j\ne i}\frac{1}{z_i - z_j}\right)^{-1},$$

starting next to the poles, with a budget of 16 sweeps and a backward-error stopping test. A sweep costs O(n²) per matrix, against O(n³) for the dense path, and every zero updates independently. For conjugate-closed input the converged zeros are symmetrized, so the output has exactly conjugate pairs and exactly real real zeros, in `DGEEV`'s `(wr, wi)` layout.

```mermaid
flowchart LR
    In["p, r, d<br/>per matrix"] --> EA["EA sweeps<br/>one thread per zero"]
    EA --> Cert{"inclusion discs<br/>disjoint?<br/>(directed rounding)"}
    Cert -- yes --> Out["eigenvalues<br/>+ error radii"]
    Cert -- "no, not converged,<br/>|d| small, non-finite" --> Dense["dense DGEEV kernel<br/>(by index)"] --> Out
```

**The certificate.** After convergence the kernel checks its answer. Let $x_i$ be the computed zeros, $q$ the monic numerator of $\sigma$, and $w_i = q(x_i) / \prod_{j \ne i}(x_i - x_j)$. If the closed discs $B(x_i, n|w_i|)$ are pairwise disjoint, each contains exactly one zero (Gershgorin applied to $\mathrm{diag}(x) - \mathbf 1 w^{\mathsf T}$), so the $x_i$ are all the zeros and each has absolute error at most $n|w_i|$. The kernel evaluates every quantity in the hypotheses with CUDA's directed-rounding intrinsics: a running error bound for the rounded evaluation of $\sigma$, upper bounds for $\prod_k |x_i - p_k|$ and lower bounds for $\prod_{j \ne i}|x_i - x_j|$ carried as mantissa and exponent (no logarithms), radii rounded up and the disjointness test with the distance rounded down. There is no safety factor. The radii are *absolute*: the relative bound it reports, $\max_i R_i/|x_i|$, is a genuine relative guarantee only for zeros with $R_i < |x_i|$. Matrices that fail the test, did not converge, have $|d|<10^{-8}$, or contain non-finite data go to the dense kernel. The proof is [below](#why-the-certificate-is-rigorous); it is by hand, not machine-checked, and relies on IEEE-conforming directed-rounding instructions and on no flush-to-zero or fast-math compilation.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/ea-dark.svg">
    <img src="assets/ea-light.svg" width="760" alt="Left: time per matrix of the Ehrlich–Aberth path (0.35 to 2.7 microseconds, fallback included) against the dense kernel's 20 microseconds, as the residue scale goes from 1e-6 to 1. Right: the share of matrices sent to the dense kernel, zero up to 1e-3 and at most 4.5 percent at scale 1.">
  </picture>
</p>

<p align="center">
  <img src="img/ea_truth.png" width="400" alt="EA error against dense-kernel error, both measured against 50-digit references">
</p>

**Accuracy.** Against 50-digit references computed with mpmath, EA was more accurate than the dense solver on all 149 certified matrices of the 150 checked in the order-80 grid (by a factor of at least 39; A100 dump, `results/a100_full/ea_truth.csv`), and on all 116 matrices of the adversarial set that were checked at 50 digits (`results/gpu_tests/ea_rigor_truth_summary.txt`) no certified set violated its radius; the largest ratio of true error to certified radius was 0.0625 (the Gershgorin factor 1/n at n = 16). This compares two different problems: EA solves the secular equation of the data $(p, r, d)$, which in vector fitting are the primary data, while the dense kernel solves the rounded matrix $H$, whose normwise backward-stable QR returns absolute errors of order $u\|H\|\kappa_i$, large relative to the small zeros of a badly graded matrix (the `wide7` families; `results/dense_validation/dpr1_scatter_summary.txt`). It has nothing to do with the GPU.

## Why the restructurings are exact

The kernel departs from the serial Fortran in two places. Both reproduce its results bit for bit; the arguments are short. (Throughout, "without FMA contraction" is a hypothesis: with a fused multiply-add the operations are not the Fortran's.)

### Proposition 1: parallel balancing equals serial `DGEBAL`

Let $M$ be the matrix after the permutation phase of `DGEBAL`, with `ILO` $=K$ and `IHI` $=L$. The scaling phase visits $i = K,\dots,L$ in order; its decision at $i$, and the factor $f = 2^k$, depend only on the current column $i$ and row $i$ and on `SCALE(i)`. The kernel evaluates these decisions for a window of 32 indices on the same matrix, applies the scaling of the smallest index $s$ at which the decision is "scale" (row $s$ by $1/f$, then column $s$ by $f$, as in the Fortran), and resumes at $s+1$ on the updated matrix.

**Claim.** If the norms and the decision are evaluated with the same floating-point operations in the same order as the Fortran, and no entry is a NaN, the kernel returns the same matrix, `SCALE`, `ILO` and `IHI`, bit for bit, as the serial routine, after the same sequence of scalings.

**Proof sketch.** Induction on the number of scalings in a sweep. Until the serial loop scales, it leaves $(M, \mathrm{SCALE})$ unchanged, so its decisions at $j, j+1, \dots$ are decisions on the current state, which the kernel computes in parallel from the same state because no write happens during the evaluation phase (writes are separated by barriers). Hence $s$ is the first index at which the serial loop scales, and both then perform the same three assignments on the same operands. The serial loop continues at $s+1$ on the new state, as does the kernel; a window without a "scale" decision is skipped by both. A sweep ends at $L$ in both, `noconv` is set in both if and only if a scaling occurred, and the next sweep starts at $K$. The sequences of scalings therefore coincide and the loops stop together; the serial loop terminates because each scaling reduces the sum of the row and column norms by a factor 0.95 (Parlett and Reinsch, 1969). The permutation phase is the same serial code in both. Comparing non-negative doubles by their IEEE bit patterns orders them like their values, and `IDAMAX` is replaced by an integer maximum of bit patterns that returns the same value. The argument does not need the scalings to be exact: the same operations are applied to the same values. ∎

### Proposition 2: bit-pattern branches of `DLARFG`

Let $\alpha$ be finite and let $x_1, \dots, x_m$, $m \in \{1, 2\}$, satisfy $2^{-511} \le |x_j| \le 2^{486}$, tested on the IEEE bit patterns.

**Claim.** In `dlarfg` of LAPACK 3.12 the norm `dnrm2` then uses only its middle accumulator, $\mathrm{xnorm} = \sqrt{x_1^2 + x_2^2} > 0$ without over- or underflow, the test $\mathrm{xnorm} = 0$ is false, `dlapy2` takes its generic branch (returning xnorm if $\alpha = 0$), $|\beta| \ge \mathrm{xnorm} > \mathrm{SAFMIN}$ so the rescaling loop is not entered ($\mathrm{knt} = 0$), and the final loop over knt is empty. The fast path executes exactly these operations in this order and returns the same $\tau$, $v$ and $\beta$ as the Fortran; for every other input the kernel calls the unmodified port.

**Proof sketch.** The thresholds of Blue's algorithm in `dnrm2` are $2^{-511}$ and $2^{486}$, so each $x_j$ falls in the middle class. Each square lies in $[2^{-1022}, 2^{972}]$ and the sum of at most two in $[2^{-1022}, 2^{973}]$, so nothing underflows or overflows. Hence $\mathrm{xnorm} \ge 2^{-511}$, while $\mathrm{SAFMIN} = 2^{-969}$. In `dlapy2` neither argument is a NaN and $w = \max$ is finite, so the overflow test is false, and $z = \min = 0$ if and only if $\alpha = 0$. IEEE division and square root are correctly rounded in every lane, so the two divisions may run in any lane. The same operations on the same operands in the same order give the same bits. ∎

## Why the certificate is rigorous

### Theorem 1: inclusion

Let $q$ be monic of degree $n$ and let $x_1, \dots, x_n$ be pairwise distinct complex numbers. Put

$$w_i = \frac{q(x_i)}{\prod_{j \ne i} (x_i - x_j)}$$

and let $R_i \ge n\,|w_i|$. If the closed discs $B(x_i, R_i)$ are pairwise disjoint, then every disc contains exactly one zero $\zeta_i$ of $q$ (counted with multiplicity); thus the $x_i$ approximate all $n$ zeros and $|x_i - \zeta_i| \le R_i$. If moreover $q$ has real coefficients, the set $\{x_i\}$ is closed under conjugation and $x_i \in \mathbb{R}$, then $\zeta_i \in \mathbb{R}$.

**Proof.** Let $X = \mathrm{diag}(x)$ and $\mathbf{1} = (1, \dots, 1)^{\mathsf T}$. Then $\det(zI - X + \mathbf{1} w^{\mathsf T}) = \prod_j (z - x_j)\,\bigl(1 + \sum_i w_i / (z - x_i)\bigr)$, a monic polynomial of degree $n$ that takes the value $w_i \prod_{j \ne i} (x_i - x_j) = q(x_i)$ at $z = x_i$. Two monic polynomials of degree $n$ that agree at $n$ distinct points are equal, so the zeros of $q$ are the eigenvalues of $X - \mathbf{1} w^{\mathsf T}$. Column $i$ of that matrix has the diagonal entry $x_i - w_i$ and off-diagonal entries $-w_i$, so its Gershgorin column disc is $B(x_i - w_i, (n-1)|w_i|) \subseteq B(x_i, n|w_i|) \subseteq B(x_i, R_i)$. By Gershgorin's theorem, a union of $m$ discs that is disjoint from the other discs contains exactly $m$ eigenvalues; each of our $n$ discs is disjoint from the others, so $m = 1$ for each. For the last claim, a real $q$ has a conjugation-invariant zero set, and a disc centred on the real axis is conjugation-invariant: if its single zero were $\zeta$, then $\bar\zeta$ would lie in the same disc and equal $\zeta$. ∎

### Proposition 3: what the code evaluates

Assume $p$, $r$, $d$ are finite doubles with $d \ne 0$; that scaling by a power of two is exact (checked: $(v\,2^{-e})\,2^{e} = v$ for every component, $|e| \le 900$); that every $|x_i - p_k|^2$ and $|x_i - x_j|^2$ lies in $[10^{-288}, 10^{288}]$ and $x_i \ne p_k$ (checked); that CUDA's directed-rounding intrinsics (`__dadd_ru/rd`, `__dmul_ru/rd`, `__ddiv_ru`, `__dsqrt_ru/rd`) are correctly rounded; and that the kernel is compiled without flush-to-zero or `--use_fast_math`. Then for every accepted matrix the hypotheses of Theorem 1 hold with the reported radii $R_i$. The derivation (a running error bound for the rounded evaluation of $\sigma$, term by term, with the complex operations written out in real arithmetic) is by hand and has not been machine-checked.

### Two remarks on the radii

- **Absolute, not relative.** The discs give an *absolute* bound, $|x_i - \zeta_i| \le R_i$. The reported quantity $\max_i R_i / |x_i|$ is a relative guarantee on $\zeta_i$ only where $R_i < |x_i|$, in which case $|x_i - \zeta_i| / |\zeta_i| \le R_i / (|x_i| - R_i)$. For zeros whose modulus is of the size of $R_i$ or smaller there is no relative guarantee. In a family with one real zero between $10^{-8}$ and $10^{-14}$ times the pole scale, the median relative bound was $7 \cdot 10^{-4}$, $7 \cdot 10^{-1}$ and $2 \cdot 10^{2}$ for zeros at $10^{-8}$, $10^{-11}$ and $10^{-14}$: vacuous below about $10^{-11}$, although the absolute radii were about $10^{-13}$ in all three cases.
- **Tightness.** The Gershgorin factor $n$ makes the radius larger than the true error by about that factor even for well-conditioned zeros. A sharper, provable factor for separated zeros seems possible by a Rouché argument but is not proved and not used. The remaining looseness comes from the running error bound, which exceeds the actual error of evaluating $\sigma$ by a factor of 1.2 to 3 in the small-$d$ family, and from $\max_i R_i / |x_i|$ being a maximum over zeros of different conditioning.

## The multishift path (CPU)

`HqrAlgorithm::kDlaqr0` follows reference `DGEEV` above order 75. It is a port, not a new design: there is no restructuring and no threading inside a matrix.

```mermaid
flowchart LR
    S["scale, balance"] --> H["Hessenberg<br/>DGEHRD (blocked from n = 139)"] --> D{"n > 75?"}
    D -- "no" --> L["DLAHQR"]
    D -- "yes" --> Q["DLAQR0"]
    subgraph Q0["each DLAQR0 pass"]
        E["aggressive early deflation<br/>DLAQR3"] --> W["multishift sweep<br/>DLAQR5"]
    end
    Q --> E
```

Early deflation computes the Schur form of a trailing window (with `DLAHQR`, or with `DLAQR4` for windows above 75), deflates the eigenvalues that have converged, reorders with `DTREXC`, and returns the window to Hessenberg form. The sweep then chases several small bulges at once; above a few dozen shifts it accumulates the reflectors and applies them with `DGEMM`. At the orders supported here the shift count stays small, so this is mostly scalar code with the reference BLAS loops, which is why it does not run faster than `DLAHQR` ([results](results.md#the-multishift-option-cpu)).

Bit identity depends on carrying `DGEEV`'s `LWORK` through unchanged, since it bounds the window, the number of shifts and the block sizes. See [porting notes](porting-notes.md).
