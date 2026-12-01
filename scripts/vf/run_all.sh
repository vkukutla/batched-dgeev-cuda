#!/bin/sh
# Regenerate everything under data/vf and results/vf from public data (run from the repository root).
#   pip install -r scripts/vf/requirements.txt
set -e
mkdir -p results/vf
python scripts/vf/fetch_data.py    2>&1 | tee results/vf/fetch.log
python scripts/vf/capture.py       2>&1 | tee results/vf/capture.log
python scripts/vf/residue_table.py 2>&1 | tee results/vf/residue_table.log
python scripts/vf/ref_eigs.py      2>&1 | tee results/vf/ref_eigs.log
cp data/vf/dump/stats.json results/vf/stats.json
