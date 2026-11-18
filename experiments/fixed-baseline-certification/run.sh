#!/usr/bin/env bash
set -euo pipefail
: "${AW_RUNS:?Set AW_RUNS outside repository}"
: "${AW_DATA:?Set AW_DATA}"
: "${AW_JULIA:?Set AW_JULIA}"
: "${AW_PYTHON:?Set AW_PYTHON}"
: "${1:?Pass one case index 0..12; submit each case as a separate Slurm job}"
repo=$(cd "$(dirname "$0")/../.." && pwd)
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$AW_RUNS/certification-exact"
(
 flock 9
 if [[ ! -f "$AW_RUNS/certification-exact/sources/fixed/source-manifest.json" || ! -f "$AW_RUNS/certification-exact/sources/fixed-eigpair/source-manifest.json" ]]; then
  "$AW_PYTHON" "$repo/experiments/fixed-baseline-certification/prepare-sources.py"
 fi
) 9>"$AW_RUNS/certification-exact/prepare.lock"
"$AW_PYTHON" "$repo/experiments/fixed-baseline-certification/run-case.py" "$1" --exact-iterations
