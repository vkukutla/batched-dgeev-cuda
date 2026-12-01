#!/bin/sh
# Clean source archive for deposit (Zenodo / Software Heritage): tracked files only, no build directories, logs,
# binaries or internal notes, fixed timestamps, SHA-256 manifest inside.
#   sh scripts/make_release.sh [OUT.zip] [VERSION]          default: batched-dgeev-cuda-1.0.1.zip in the repository root
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PYTHON:-}
[ -n "$PY" ] || { command -v python3 >/dev/null 2>&1 && PY=python3 || PY=python; }
OUT=${1:-}
VER=${2:-1.0.1}
if [ -n "$OUT" ]; then exec "$PY" "$ROOT/scripts/release_tool.py" release --out "$OUT" --version "$VER"; fi
exec "$PY" "$ROOT/scripts/release_tool.py" release --version "$VER"
