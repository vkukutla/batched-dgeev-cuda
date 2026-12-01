# Documentation

The [project README](../README.md) is the short version. These pages hold the detail behind it.

| Page | What is in it |
|---|---|
| [Technical report](paper/paper.pdf) | An 11-page summary of the design, the proofs and the measurements (LaTeX source in `paper/`); not peer reviewed |
| [Building](building.md) | CMake options, the compiler flags that bit identity needs, which toolchains were tested, build without a build system |
| [API guide](api.md) | Conventions and status codes; CPU, GPU, multi-GPU, pipelined, diagonal-plus-rank-one, C and Python entry points |
| [How it works](algorithms.md) | The dense kernel and the Ehrlich–Aberth path in detail, with the proofs that the two restructurings are exact and that the certificate is rigorous |
| [Results](results.md) | Full order-80 tables for both platforms, and every observation that goes with them |
| [Correctness](correctness.md) | What was tested against reference LAPACK, how, and where the evidence lives |
| [Reproducing](reproducing.md) | Three routes (no GPU, your GPU, a cloud A100), the item-by-item command table, replication criteria, timer validation, data licences |
| [Limitations](limitations.md) | Scope, and everything this project does not do or did not measure |
| [Figure gallery](gallery.md) | Every figure, with caption and source data |
| [Porting notes](porting-notes.md) | Deviations from reference LAPACK; the numbered notes cited in code comments |
| [Vector-fitting explorer](vf-explorer/README.md) | The interactive learning page: what it shows and how it fits |
