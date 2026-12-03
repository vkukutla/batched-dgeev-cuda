#!/usr/bin/env bash
# Fetch the MPSolve secsolve test files (GPL-3.0; downloaded at build time, never committed) and convert them.
#   scripts/families/fetch_secsolve.sh [WORKDIR]          WORKDIR defaults to build/families
# Needs git, python with numpy and mpmath.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
work="${1:-$here/../../build/families}"
mkdir -p "$work"
if [ ! -d "$work/MPSolve" ]; then
  git clone --depth 1 https://github.com/robol/MPSolve "$work/MPSolve"
fi
git -C "$work/MPSolve" rev-parse HEAD > "$work/MPSolve.commit"
python "$here/convert_secsolve.py" "$work/MPSolve/src/tests/secsolve" "$work/secsolve" --max-ref-n "${MAX_REF_N:-120}"
# deg500 is above MAX_REF_N and MPSolve cannot give its reference (no Secular line); needs python-flint.
if [ ! -f "$work/secsolve/deg500.ref.csv" ]; then
  python "$here/ref_secsolve_large.py" "$work/secsolve/deg500.sec" "$work/secsolve/deg500.ref.csv"
fi
# Optional: with MPSOLVE=/path/to/mpsolve built from the same checkout, compute guaranteed inclusion radii and timings,
# and use MPSolve's zeros as the reference wherever the mpmath reference was not made (n > MAX_REF_N or no convergence).
if [ -n "${MPSOLVE:-}" ]; then
  python "$here/mpsolve_ref.py" "$MPSOLVE" "$work/MPSolve/src/tests/secsolve" "$work/mpsolve"
  for f in "$work"/secsolve/*.sec; do
    b="$(basename "$f" .sec)"
    if [ ! -f "$work/secsolve/$b.ref.csv" ] && [ -f "$work/mpsolve/$b.mps.csv" ]; then
      cp "$work/mpsolve/$b.mps.csv" "$work/secsolve/$b.ref.csv"   # rank,re,im,radius (MPSolve, exact decimal input)
    fi
  done
fi
