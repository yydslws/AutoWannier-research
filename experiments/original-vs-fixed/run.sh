#!/usr/bin/env bash
set -euo pipefail
: "${AW_RUNS:?Set AW_RUNS outside the repository}"
: "${AW_JULIA:?Set AW_JULIA}"
: "${AW_PYTHON:?Set AW_PYTHON}"
repo=$(cd "$(dirname "$0")/../.." && pwd)
name=${1:-soc16-paper-strict}
case "$name" in
 nonsoc) data="$repo/tests/MoTe2/preprocessed"; offset=16; occupied=23 ;;
 soc16-paper-strict|soc12-paper-strict) data="$repo/tests/MoTe2_soc/preprocessed"; offset=32; occupied=46 ;;
 *) echo "Unknown configuration: $name" >&2; exit 2 ;;
esac
out="$AW_RUNS/original-vs-fixed/$name"
mkdir -p "$out/preprocessed" "$out/model"
cp -n "$data"/* "$out/preprocessed/"
"$AW_PYTHON" "$repo/autowannier.py" run --config "$repo/experiments/original-vs-fixed/configs/$name.json" --deeph_dir "$out/preprocessed" --scdm_dir "$out/model" --julia "$AW_JULIA"
"$AW_PYTHON" "$repo/autowannier.py" evaluate --deeph_dir "$out/preprocessed" --scdm_dir "$out/model" --offset "$offset" --occupied "$occupied" --kpoints "$repo/experiments/original-vs-fixed/configs/evaluation-kpoints.json"
if [ "$name" = nonsoc ]; then
 cd "$out"
 "$AW_PYTHON" "$out/model/.baseline-source/wannier_interp.py" --deeph_dir "$out/preprocessed" --scdm_dir "$out/model" > interpolation.log 2>&1
 "$AW_PYTHON" "$repo/experiments/reproduction/paper_metric.py" "$out/preprocessed" "$out/model" "$out/openmx_wann.Band" "$out/paper-metric.json"
fi
if grep -l 'very small eigenvalue' "$out/model/stages/"*.log; then
 echo 'Unexpected Gram warning: investigate before accepting results' >&2
 exit 3
fi
