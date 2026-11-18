#!/usr/bin/env bash
set -euo pipefail
: "${AW_RUNS:?Set AW_RUNS to a directory outside the repository}"
: "${AW_JULIA:?Set AW_JULIA}"
: "${AW_PYTHON:?Set AW_PYTHON}"
repo=$(cd "$(dirname "$0")/../.." && pwd)
name=${1:-nonsoc}
case "$name" in
 nonsoc) data="$repo/tests/MoTe2/preprocessed" ;;
 soc-paper-anchor|soc-gamma) data="$repo/tests/MoTe2_soc/preprocessed" ;;
 *) echo "Unknown configuration: $name" >&2; exit 2 ;;
esac
out="$AW_RUNS/reproduction/$name"
mkdir -p "$out/preprocessed" "$out/model"
# The historical Julia CLI writes sparse_matrix.jld beside its inputs.
# Always copy inputs; never run against AW_DATA or tracked test fixtures.
cp -n "$data"/* "$out/preprocessed/"
"$AW_PYTHON" "$repo/autowannier.py" run --config "$repo/experiments/reproduction/configs/$name.json" --deeph_dir "$out/preprocessed" --scdm_dir "$out/model" --julia "$AW_JULIA"
if [ "$name" = soc-paper-anchor ]; then
 mkdir -p "$out/scdm-initial"
 cp "$out/model/all_k_egval_egvec.jld" "$out/model/chosen_orbitals.dat" "$out/scdm-initial/"
 "$AW_PYTHON" - "$out/model/scdm_config.json" "$out/scdm-initial/scdm_config.json" <<'PYCFG'
import json,sys
from pathlib import Path
c=json.loads(Path(sys.argv[1]).read_text());c.update(calc_job='mlwf',use_MLWF=False)
Path(sys.argv[2]).write_text(json.dumps(c,indent=2)+'\n')
PYCFG
 "$AW_JULIA" --project="$repo" "$repo/sparse_calc_scdm_frozen_band.jl" --config "$out/scdm-initial/scdm_config.json" --deeph_dir "$out/preprocessed" --scdm_dir "$out/scdm-initial" > "$out/scdm-initial/solve.log" 2>&1
 (
  cd "$out/scdm-initial"
  "$AW_PYTHON" .baseline-source/wannier_interp.py --deeph_dir "$out/preprocessed" --scdm_dir "$out/scdm-initial" > interpolation.log 2>&1
  "$AW_PYTHON" "$repo/experiments/reproduction/paper_metric.py" "$out/preprocessed" "$out/scdm-initial" "$out/scdm-initial/openmx_wann.Band" "$out/scdm-initial/paper-metric.json"
 )
fi
cd "$out"
"$AW_PYTHON" "$out/model/.baseline-source/wannier_interp.py" --deeph_dir "$out/preprocessed" --scdm_dir "$out/model" > interpolation.log 2>&1
"$AW_PYTHON" "$repo/experiments/reproduction/paper_metric.py" "$out/preprocessed" "$out/model" "$out/openmx_wann.Band" "$out/paper-metric.json"
