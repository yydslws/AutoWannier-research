#!/usr/bin/env bash
set -euo pipefail
: "${AW_RUNS:?Set AW_RUNS outside repository}"
: "${AW_JULIA:?Set AW_JULIA}"
: "${AW_PYTHON:?Set AW_PYTHON}"
repo=$(cd "$(dirname "$0")/../.." && pwd)
name=${1:-mote2-soc-multistart}
out="$AW_RUNS/multistart/$name"
mkdir -p "$out/preprocessed" "$out/model"
cp -n "$repo/tests/MoTe2_soc/preprocessed/"* "$out/preprocessed/"
"$AW_PYTHON" "$repo/autowannier.py" run --config "$repo/experiments/multistart/configs/$name.json" --deeph_dir "$out/preprocessed" --scdm_dir "$out/model" --julia "$AW_JULIA"
"$AW_PYTHON" "$repo/autowannier.py" evaluate --deeph_dir "$out/preprocessed" --scdm_dir "$out/model" --offset 32 --occupied 46
