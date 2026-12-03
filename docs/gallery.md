# Figure gallery

[← README](../README.md) · every figure kept from the project, with the raw data behind it. PNGs are in [`img/`](img/), vector PDFs in [`figures/`](figures/) (the A100 and cloud-CPU platform) and [`figures/rtx/`](figures/rtx/) (the desktop RTX 4070 SUPER platform). All are written by [`scripts/figures/`](../scripts/figures/) from the logs under [`results/`](../results/); see [`results/MANIFEST.md`](../results/MANIFEST.md) for which log feeds which figure.

## Dense kernel

### Time per matrix against order

<p align="center">
  <img src="img/cpu_gpu_sweep.png" width="820" alt="Time per matrix divided by n cubed, for orders 16 to 400. Left: one CPU thread, comparing reference LAPACK, OpenBLAS, Eigen and this work. Right: 12 CPU threads, with the GPU kernel on the A100 and on the RTX 4070 SUPER far below.">
</p>

Time per matrix divided by $n^3$, orders 16 to 400. Left: one thread of the cloud Xeon (2.2 GHz). Right: 12 threads, with the dense GPU kernel on the A100 and on the RTX 4070 SUPER. Dividing by $n^3$ makes a flat line mean "cubic scaling at constant efficiency". [PDF](figures/cpu_gpu_sweep.pdf), [desktop platform](figures/rtx/cpu_gpu_sweep.pdf). Data: `results/a100_full/raw/cpu_sweep.csv`, `results/a100_sweep2/raw/gpu_sweep_auto.txt`.

### GPU time against batch size

<p align="center">
  <img src="img/gpu_batch.png" width="420" alt="GPU time per matrix against the number of matrices in the batch, 1 to 14,400, for orders 32, 80 and 200, on the A100 (solid) and the RTX 4070 SUPER (dashed).">
</p>

GPU time per matrix against batch size for $n = 32, 80, 200$ on the A100 (solid) and the RTX 4070 SUPER (dashed). A single matrix is slow because one thread block cannot fill the device; the cost per matrix levels off from about a thousand matrices in flight on the 4070 S. [PDF](figures/gpu_batch.pdf), [desktop](figures/rtx/gpu_batch.pdf).

### Where the block's time goes

<p align="center">
  <img src="img/phase_profile.png" width="420" alt="Stacked bars: share of a thread block's residency spent in balancing, Hessenberg reduction, the serial reflector, applying the reflector from the left and from the right, and shift computation, for several orders and launch configurations on the A100.">
</p>

Share of a block's residency by phase (`clock64` profile, A100) for the configurations labelled on the axis. At $n = 80$, 77% of the residency is the QR iteration (44% in the serial reflector) and the matrix work is 29%, which is why FP64 tensor cores would not help this kernel as it stands ([limitations](limitations.md)). [PDF](figures/phase_profile.pdf). Data: `results/a100_sweep2/raw/phase_profile.csv`.

### The launch-wave effect at order 128

<p align="center">
  <img src="img/anomaly128.png" width="420" alt="Microseconds per matrix at order 128 against blocks per launch, for batches of 14,400 and 1,000 matrices; a bump appears just above 648 blocks, the number that fit on the device at once.">
</p>

Time per matrix at $n = 128$ against the number of blocks per launch. A launch of 665 blocks, just above the 648 that are resident on the A100 (108 multiprocessors × 6), starts 17 blocks after the first wave and shows as the bump. The library now cuts the batch into launches of whole resident waves ([results](results.md)). [PDF](figures/anomaly128.pdf). Data: `results/a100_sweep2/raw/anomaly_*`.

## Ehrlich–Aberth path

### Error against 50-digit references

<p align="center">
  <img src="img/ea_truth.png" width="400" alt="Scatter plot, log-log: maximum relative error of the Ehrlich–Aberth solver (vertical) against that of the dense kernel (horizontal), both measured against 50-digit references. Every point lies far below the diagonal, so the Ehrlich–Aberth solver is more accurate.">
</p>

Maximum relative error of the EA solver against that of the dense kernel, both against 50-digit [mpmath](https://mpmath.org) references, on matrices of the order-80 grid. Points below the diagonal: EA is more accurate. This compares two different problems (EA solves the secular equation of the data, the dense kernel solves the rounded matrix); see [algorithms](algorithms.md#why-the-certificate-is-rigorous). [PDF](figures/ea_truth.pdf), [desktop](figures/rtx/ea_truth.pdf). Data: `results/a100_full/ea_truth.csv`.

### Dense error against its first-order prediction

<p align="center">
  <img src="img/dpr1_scatter.png" width="820" alt="Two log-log scatter plots against the first-order prediction u times the Frobenius norm times the eigenvalue condition number over the eigenvalue modulus. Left: maximum relative difference between the EA and dense results. Right: maximum relative error of the dense kernel (filled) and of EA (open) against 50-digit references.">
</p>

Left: difference between EA and dense results against the first-order prediction $\max_i u \lVert H \rVert_F \kappa_i / |\lambda_i|$. Right: errors against 50-digit references, dense (filled) and EA (open). The dense kernel's error follows its normwise bound and is large for the small zeros of badly graded matrices; EA's does not. [PDF](figures/dpr1_scatter.pdf), [desktop](figures/rtx/dpr1_scatter.pdf). Data: `results/dense_validation/dpr1_scatter_summary.txt`.

### Certified bound against true error

<p align="center">
  <img src="img/vf_bound.png" width="400" alt="Scatter plot, log-log: the certified bound on the maximum relative error (vertical) against the true maximum relative error (horizontal), for relocation matrices from public vector-fitting data. All points lie above the diagonal.">
</p>

The certified bound $\max_i R_i / |x_i|$ against the true maximum relative error (50-digit reference) on relocation matrices from public vector-fitting data. Every point is above the diagonal, as a certificate requires; the gap is the Gershgorin factor and the running error bound ([algorithms](algorithms.md#two-remarks-on-the-radii)). [PDF](figures/vf_bound.pdf), [desktop](figures/rtx/vf_bound.pdf).

### EA and dense error on public vector-fitting data

<p align="center">
  <img src="img/vf_truth.png" width="400" alt="Scatter plot, log-log: maximum relative error of EA against that of the dense kernel for four public vector-fitting datasets (IEEE P370, VFIT3, scikit-rf, synthetic); open markers are matrices EA did not accept.">
</p>

EA against dense error on relocation matrices from four sources: IEEE P370 test cases, the VFIT3 example, scikit-rf, and a seeded synthetic multiport. Open markers are matrices the certificate did not accept (they go to the dense kernel). [PDF](figures/vf_truth.pdf), [desktop](figures/rtx/vf_truth.pdf).

### Share of matrices accepted by the certificate

<p align="center">
  <img src="img/vf_acceptance.png" width="400" alt="Line chart: percentage of relocation matrices accepted by the EA certificate in vector-fitting iterations 1 to 5, for four datasets; solid lines use 16 sweeps and dashed lines 64.">
</p>

Percentage of relocation matrices the certificate accepts, by vector-fitting iteration, for each dataset (solid: the default 16 sweeps, dashed: 64). The rest fall back to the dense kernel. The first scikit-rf iteration is the outlier. [PDF](figures/vf_acceptance.pdf), [desktop](figures/rtx/vf_acceptance.pdf).

### EA time and fallback against residue scale

<p align="center">
  <img src="img/ea_scale.png" width="820" alt="Left: time per matrix of the Ehrlich–Aberth path (0.37 to 2.9 microseconds, dense fallback included) against the dense kernel's 21 microseconds, as the residue scale goes from 1e-6 to 1, for three pole bands. Right: the share of matrices sent to the dense kernel, zero up to 1e-3 and at most 4.5 percent at scale 1.">
</p>

Order-80 grid on the A100: time per matrix of EA with certificate, including the dense fallback for every matrix it cannot certify (left), and the share of matrices that fall back (right), against the residue scale $s$. EA is 8.7 to 49 times faster than the dense kernel over the 30 configurations (default, bit-identical build). [PDF](figures/ea_scale.pdf), [desktop](figures/rtx/ea_scale.pdf). Data: `results/a100_fma_cost/raw/ea_bit.csv`. A light/dark redraw of the same data is in [algorithms.md](algorithms.md#the-ehrlichaberth-path-for-diagonal-plus-rank-one-matrices), made by [`assets/generate_assets.py`](assets/generate_assets.py).

> [!NOTE]
> Earlier versions of this figure had a y-axis that started at 2.5 µs, above almost all of the EA times, so the EA curves were cut off. The range is now 0.25 to 80 µs.
