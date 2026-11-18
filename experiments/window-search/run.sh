#!/usr/bin/env bash
set -euo pipefail
: "${AW_RUNS:?Set AW_RUNS outside repository}"
: "${AW_JULIA:?Set AW_JULIA}"
: "${AW_PYTHON:?Set AW_PYTHON}"
repo=$(cd "$(dirname "$0")/../.." && pwd)
name=${1:-MoTe2-default}
material=${name%-*}
case "$material" in
 MoTe2) data="$repo/tests/MoTe2/preprocessed";offset=16;occupied=23 ;;
 *) : "${AW_DATA:?Set AW_DATA}";read -r data offset occupied < <("$AW_PYTHON" - "$repo" "$material" <<'PY'
import json,sys,os
from pathlib import Path
r=Path(sys.argv[1]);m=sys.argv[2]
p=Path(json.loads((r/'experiments/window-search/configs/data-paths.json').read_text())[m])
t=json.loads((r/'experiments/window-search/configs/evaluation-targets.json').read_text())[m]
print(Path(os.environ['AW_DATA'])/p,t['offset'],t['occupied'])
PY
) ;;
esac
out="$AW_RUNS/window-search/$name"
mkdir -p "$out/preprocessed" "$out/model"
cp -n "$data"/* "$out/preprocessed/"
"$AW_PYTHON" "$repo/autowannier.py" run --config "$repo/experiments/window-search/configs/$name.json" --deeph_dir "$out/preprocessed" --scdm_dir "$out/model" --julia "$AW_JULIA"
"$AW_PYTHON" "$repo/autowannier.py" evaluate --deeph_dir "$out/preprocessed" --scdm_dir "$out/model" --offset "$offset" --occupied "$occupied" --kpoints "$repo/experiments/window-search/configs/evaluation-kpoints.json"
