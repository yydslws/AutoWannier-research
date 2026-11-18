#!/usr/bin/env bash
set -euo pipefail
: "${AW_RUNS:?Set AW_RUNS outside repository}"
: "${AW_DATA:?Set AW_DATA}"
: "${AW_JULIA:?Set AW_JULIA}"
: "${AW_PYTHON:?Set AW_PYTHON}"
repo=$(cd "$(dirname "$0")/../.." && pwd)
name=${1:-hbn-set-002}
out="$AW_RUNS/column-selection/$name"
mkdir -p "$out/preprocessed" "$out/model"
cp -n "$AW_DATA/control/b1-2-20261113/hbn/inputs/"* "$out/preprocessed/"
"$AW_PYTHON" "$repo/baselines/materialize.py" fixed "$out/source" --harness
export AW_ITERATIONS=500 AW_F_TOL=1e-5 AW_G_TOL=1e-5
"$AW_JULIA" --project="$repo" "$repo/experiments/column-selection/run-prepared.jl" "$out/source" "$AW_DATA/control/b1-2-20261113/hbn/hBN-nonSOC12/prepared.bin" "$repo/experiments/column-selection/configs/$name.json" "$out/model"
"$AW_PYTHON" "$repo/autowannier.py" evaluate --deeph_dir "$out/preprocessed" --scdm_dir "$out/model" --offset 1 --occupied 4
"$AW_PYTHON" "$repo/experiments/column-selection/evaluate-historical.py" "$out/preprocessed" "$out/model" "$repo/experiments/column-selection/configs/evaluation-kpoints.json"
