#!/bin/sh
# Source archive for a cloud run: the repository without build outputs, results and git history, but with the
# input data the cloud stages need (data/vf, data/families json, data/shared_inputs = the Windows inputs of the
# bit-identity checks, results/dense_validation/bit_identity = committed digests).
#   sh scripts/cloud/pack_src.sh OUT.tgz
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT=${1:?output tgz}
T=$(mktemp)
tar -C "$ROOT" -cf "$T" --exclude=./build --exclude=./results --exclude=./docs --exclude=./.git \
  --exclude=./.claude --exclude=./reports --exclude=./research_notes --exclude=./bench/build --exclude=./bench/results \
  --exclude=./tests/build --exclude=./tests/validation/build --exclude=./data/families/'*.bin' \
  --exclude='*.exe' --exclude='*.log' --exclude='*.o' --exclude='*.a' --exclude='*.dll' --exclude=__pycache__ .
tar -C "$ROOT" -rf "$T" results/dense_validation/bit_identity results/dense_validation/lapack_types_meta 2>/dev/null || \
  tar -C "$ROOT" -rf "$T" results/dense_validation/bit_identity
gzip -c "$T" > "$OUT"
rm -f "$T"
ls -l "$OUT"
