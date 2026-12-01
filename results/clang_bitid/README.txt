Clang bit identity of the CPU core, 2026-10-17, Windows 11, i7-12700, MSYS2 UCRT64.
Command (Git Bash):
  PATH=/c/msys64/ucrt64/bin:$PATH bash scripts/dense_bit_variants_clang.sh <home>/vv_scratch/clang \
       results/dense_validation/bit_identity/all_inputs_list.txt
Inputs: the same 446 files (2,542 matrices) as results/dense_validation/bit_identity; the 47 LAPACK-type/named files were
checked against results/dense_validation/bit_identity/input_sha256.txt (all equal), the generator-family files are the
ones materialised by the g++ reference build on 2026-10-11 (the rebuilt g++ reference reproduces TOTAL 328555bd37945c8b).
variants.txt: per-variant result (cmp of the raw dumps against the g++ -O2 -ffp-contract=off reference, identical
matrices, identical files, FMA instructions in the binary, TOTAL digest) and the comparison of the clang -O2
-ffp-contract=off per-file digests with the committed GCC/MSVC/GPU digests. digest_*.txt: per-file digests of each build.
build.log: exact compile command lines and warnings (the -ffast-math builds warn about NaN/Inf use, expected).
Intel icx/icpx: not installed on this machine (not on PATH, no C:\Program Files (x86)\Intel\oneAPI); not tested.
Machine was not quiet (a CPU survey ran concurrently); irrelevant for bit identity.
