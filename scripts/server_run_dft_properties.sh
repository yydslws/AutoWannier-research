#!/usr/bin/env bash
# ==============================================================================
# AutoWannier Server-Ready End-to-End DFT/DeepH -> Exact PAO Overlaps ->
# Julia Wannierization (`./autowannier`) -> Python `physics` Verification Runner.
#
# Supports direct bash execution, PBS (`qsub`), and SLURM (`sbatch`):
#PBS -N aw-dft-properties
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=88gb
#PBS -l walltime=18:00:00
#PBS -j oe
#SBATCH --job-name=aw-dft-properties
#SBATCH --cpus-per-task=24
#SBATCH --mem=88G
#SBATCH --time=18:00:00
#
# Usage:
#   scripts/server_run_dft_properties.sh --deeph-dir <DIR> --out-dir <OUT> [options]
#   scripts/server_run_dft_properties.sh --material MoTe2 --out-dir <OUT> [options]
#   scripts/server_run_dft_properties.sh --help
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

MATERIAL=""
DEEPH_DIR="${AW_DEEPH_DIR:-}"
OPENMX_DAT="${AW_OPENMX_DAT:-}"
PAO_DIR="${AW_PAO_DIR:-}"
BVECS_JSON=""
OVERLAP_FORMAT="csr"
OUT_DIR="${AW_OUT_DIR:-}"
TARGET_SPEC="auto"
TARGET_PROPERTY=""
PROPERTIES="bands,band_edges_and_gaps,dos,boltzmann_crta,berry_curvature_grid,ahc,linear_optics,quantum_metric_qgt"
KMESH=""
OUTPUT_POLICY="research"
STRICT=1
DRY_RUN=0
WORKERS="${AW_WORKERS:-16}"
QUALITY="${AW_OVERLAP_QUALITY:-100 60 32}"

usage() {
  cat <<'USAGE'
Usage:
  scripts/server_run_dft_properties.sh [options]

Required (unless --help):
  --out-dir <DIR>            Output directory for overlaps, Wannier model, and property reports
  --deeph-dir <DIR>          DeepH v0/v1 input directory (or use --material)
  --material <NAME>          Look up remote cluster path in docs/data-locations.json

Optional:
  --openmx-dat <FILE>        OpenMX input file for tools/exact_overlaps.py
  --pao-dir <DIR>            OpenMX .pao search directory (defaults to AW_PAO_DIR / DATA.PATH)
  --bvecs <JSON>             Cartesian b-vectors JSON (auto-generated from lattice if omitted)
  --format <csr|dense>       Exact overlap HDF5 format (default: csr)
  --target <SPEC>            Target specification passed to ./autowannier (default: auto)
  --target-property <PROP>   Optional property hint to derive a target window via physics.error_analysis
  --properties <LIST>        Comma-separated properties for ./autowannier property
  --kmesh <nx,ny,nz>         Optional k-point mesh override (e.g. 12,12,1)
  --output-policy <MODE>     Output retention policy for ./autowannier (minimal|research|debug, default: research)
  --workers <N>              Worker processes for tools/exact_overlaps.py (default: 16)
  --no-strict                Omit --strict on ./autowannier property and ./autowannier check
  --dry-run                  Validate configuration/paths and print planned commands only
  -h, --help                 Show this help message and exit
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --material) MATERIAL="${2:?Missing value for --material}"; shift 2 ;;
    --deeph-dir) DEEPH_DIR="${2:?Missing value for --deeph-dir}"; shift 2 ;;
    --openmx-dat) OPENMX_DAT="${2:?Missing value for --openmx-dat}"; shift 2 ;;
    --pao-dir) PAO_DIR="${2:?Missing value for --pao-dir}"; shift 2 ;;
    --bvecs) BVECS_JSON="${2:?Missing value for --bvecs}"; shift 2 ;;
    --format) OVERLAP_FORMAT="${2:?Missing value for --format}"; shift 2 ;;
    --out-dir) OUT_DIR="${2:?Missing value for --out-dir}"; shift 2 ;;
    --target) TARGET_SPEC="${2:?Missing value for --target}"; shift 2 ;;
    --target-property) TARGET_PROPERTY="${2:?Missing value for --target-property}"; shift 2 ;;
    --properties) PROPERTIES="${2:?Missing value for --properties}"; shift 2 ;;
    --kmesh) KMESH="${2:?Missing value for --kmesh}"; shift 2 ;;
    --output-policy) OUTPUT_POLICY="${2:?Missing value for --output-policy}"; shift 2 ;;
    --workers) WORKERS="${2:?Missing value for --workers}"; shift 2 ;;
    --no-strict) STRICT=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# Pick Python interpreter (prefer AW_PYTHON, then python3)
if [[ -n "${AW_PYTHON:-}" ]]; then
  PY_BIN="${AW_PYTHON}"
else
  PY_BIN="python3"
fi

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

DATA_LOCATIONS="${REPO_ROOT}/docs/data-locations.json"

# Resolve --material from docs/data-locations.json if --deeph-dir was omitted
if [[ -z "${DEEPH_DIR}" && -n "${MATERIAL}" ]]; then
  if [[ ! -f "${DATA_LOCATIONS}" ]]; then
    echo "Error: missing ${DATA_LOCATIONS} for --material lookup" >&2
    exit 4
  fi
  DEEPH_DIR="$("${PY_BIN}" -c '
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
mat = sys.argv[2]
if mat not in data:
    sys.stderr.write(f"Unknown material {mat!r}; available: {sorted(data)}\n")
    sys.exit(2)
print(data[mat])
' "${DATA_LOCATIONS}" "${MATERIAL}")"
fi

if [[ -z "${OUT_DIR}" || -z "${DEEPH_DIR}" ]]; then
  echo "Error: both --out-dir and (--deeph-dir or --material) are required." >&2
  usage >&2
  exit 2
fi

if [[ "${OVERLAP_FORMAT}" != "csr" && "${OVERLAP_FORMAT}" != "dense" ]]; then
  echo "Error: --format must be 'csr' or 'dense', got '${OVERLAP_FORMAT}'." >&2
  exit 2
fi

# Resolve openmx.dat candidate if not supplied explicitly
if [[ -z "${OPENMX_DAT}" ]]; then
  for cand in "${DEEPH_DIR}/openmx.dat" "$(dirname "${DEEPH_DIR}")/openmx.dat"; do
    if [[ -f "${cand}" ]]; then
      OPENMX_DAT="${cand}"
      break
    fi
  done
fi

echo "=== AutoWannier Server DFT -> Julia Build -> Physics Properties Pipeline ==="
echo "Repository        : ${REPO_ROOT}"
echo "Python            : ${PY_BIN}"
echo "data-locations    : ${DATA_LOCATIONS} ($([[ -f "${DATA_LOCATIONS}" ]] && echo present || echo missing))"
echo "DeepH input dir   : ${DEEPH_DIR} ($([[ -d "${DEEPH_DIR}" ]] && echo present || echo missing/remote))"
echo "OpenMX input      : ${OPENMX_DAT:-<not found>}"
echo "AW_PAO_DIR/--pao  : ${PAO_DIR:-<unset; relies on DATA.PATH inside openmx.dat>}"
echo "Overlap format    : ${OVERLAP_FORMAT}"
echo "Build target      : ${TARGET_SPEC}${TARGET_PROPERTY:+ (property hint: ${TARGET_PROPERTY})}"
echo "Output policy     : ${OUTPUT_POLICY}"
echo "Properties suite  : ${PROPERTIES} (strict=${STRICT})"
echo "Output directory  : ${OUT_DIR}"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo ""
  echo "[dry-run] Planned execution steps:"
  echo "  1. ${PY_BIN} -m physics validate '${DEEPH_DIR}' --out '${OUT_DIR}/validate.json'"
  echo "  2. ${PY_BIN} '${REPO_ROOT}/tools/exact_overlaps.py' '${DEEPH_DIR}' '${OPENMX_DAT:-<openmx.dat>}' '${BVECS_JSON:-${OUT_DIR}/bvecs.json}' '${OUT_DIR}/exact_overlaps.h5' --format '${OVERLAP_FORMAT}' --workers '${WORKERS}'${PAO_DIR:+ --pao-dir '${PAO_DIR}'}"
  echo "  3. '${REPO_ROOT}/autowannier' '${DEEPH_DIR}' -o '${OUT_DIR}/wannier' --target '${TARGET_SPEC}' --output-policy '${OUTPUT_POLICY}'${KMESH:+ --kmesh '${KMESH}'}"
  echo "  4. '${REPO_ROOT}/autowannier' property '${OUT_DIR}/wannier' --properties '${PROPERTIES}' --compare-ao '${DEEPH_DIR}'$([[ "${STRICT}" -eq 1 ]] && echo ' --strict') --out-dir '${OUT_DIR}/properties' --out '${OUT_DIR}/properties/properties_report.json'"
  echo "  5. '${REPO_ROOT}/autowannier' check '${OUT_DIR}/wannier'$([[ "${STRICT}" -eq 1 ]] && echo ' --strict') --out '${OUT_DIR}/physics_check.json'"
  exit 0
fi

if [[ ! -d "${DEEPH_DIR}" ]]; then
  echo "Error: DeepH input directory does not exist on this host: ${DEEPH_DIR}" >&2
  echo "Hint: verify cluster mount / docs/data-locations.json or pass --dry-run locally." >&2
  exit 4
fi

mkdir -p "${OUT_DIR}"
WANNIER_DIR="${OUT_DIR}/wannier"
PROP_DIR="${OUT_DIR}/properties"
EXACT_H5="${OUT_DIR}/exact_overlaps.h5"

echo "[1/5] Validating DeepH input..."
"${PY_BIN}" -m physics validate "${DEEPH_DIR}" --out "${OUT_DIR}/validate.json"

if [[ -n "${OPENMX_DAT}" && -f "${OPENMX_DAT}" ]]; then
  if [[ -z "${BVECS_JSON}" ]]; then
    BVECS_JSON="${OUT_DIR}/bvecs.json"
    "${PY_BIN}" -c '
import json, sys
from pathlib import Path
import numpy as np
from physics.adapters.deeph import DeepHAdapter

deeph = Path(sys.argv[1])
if (deeph / "rlat.dat").is_file():
    rlat = np.loadtxt(deeph / "rlat.dat")
elif (deeph / "lat.dat").is_file():
    lat = np.loadtxt(deeph / "lat.dat")
    rlat = 2.0 * np.pi * np.linalg.inv(lat).T
else:
    ir = DeepHAdapter.load(deeph)
    rlat = np.asarray(ir.rlat, dtype=np.float64)
bvecs = [
    (0.25 * rlat[:, 0]).tolist(),
    (0.25 * rlat[:, 1]).tolist(),
    (0.25 * rlat[:, 2]).tolist(),
]
Path(sys.argv[2]).write_text(json.dumps(bvecs, indent=2), encoding="utf-8")
' "${DEEPH_DIR}" "${BVECS_JSON}"
  fi

  echo "[2/5] Computing exact PAO overlaps (--format ${OVERLAP_FORMAT})..."
  PAO_ARGS=()
  if [[ -n "${PAO_DIR}" ]]; then
    PAO_ARGS=(--pao-dir "${PAO_DIR}")
  fi
  # shellcheck disable=SC2086
  "${PY_BIN}" "${REPO_ROOT}/tools/exact_overlaps.py" \
    "${DEEPH_DIR}" "${OPENMX_DAT}" "${BVECS_JSON}" "${EXACT_H5}" \
    --format "${OVERLAP_FORMAT}" --workers "${WORKERS}" --quality ${QUALITY} \
    --cache-dir "${OUT_DIR}/overlap_cache" "${PAO_ARGS[@]}"
  export AW_EXACT_OVERLAPS_H5="${EXACT_H5}"
else
  echo "[2/5] Skipping tools/exact_overlaps.py (openmx.dat not found; position operator may fall back to finite differences)."
fi

# Optionally derive target energy window from property hint when --target was left at default
if [[ -n "${TARGET_PROPERTY}" && "${TARGET_SPEC}" == "auto" ]]; then
  TARGET_SPEC="$("${PY_BIN}" -c '
import sys
from physics.adapters.deeph import DeepHAdapter
from physics.error_analysis import select_property_targets

ir = DeepHAdapter.load(sys.argv[1])
spec = select_property_targets(ir, sys.argv[2])
if spec.relative_window_eV is not None:
    lo, hi = spec.relative_window_eV
    print(f"window:{lo:.4f},{hi:.4f}")
elif spec.energy_window_eV is not None:
    lo, hi = spec.energy_window_eV
    print(f"abs-window:{lo:.4f},{hi:.4f}")
else:
    print("auto")
' "${DEEPH_DIR}" "${TARGET_PROPERTY}")"
fi

echo "[3/5] Running Julia AutoWannier build (--target ${TARGET_SPEC}, --output-policy ${OUTPUT_POLICY})..."
BUILD_ARGS=("${DEEPH_DIR}" -o "${WANNIER_DIR}" --target "${TARGET_SPEC}" --output-policy "${OUTPUT_POLICY}")
if [[ -n "${KMESH}" ]]; then
  BUILD_ARGS+=(--kmesh "${KMESH}")
fi
BUILD_RC=0
"${REPO_ROOT}/autowannier" "${BUILD_ARGS[@]}" || BUILD_RC=$?
if [[ "${BUILD_RC}" -ne 0 ]]; then
  if [[ "${BUILD_RC}" -eq 3 && "${STRICT}" -eq 0 && -f "${WANNIER_DIR}/wannier90_hr.dat" ]]; then
    echo "Warning: ./autowannier exited with code 3 (quality_failed); continuing diagnostics because --no-strict was specified." >&2
  else
    exit "${BUILD_RC}"
  fi
fi

echo "[4/5] Computing property suite and AO-vs-Wannier cross-validation..."
PROP_ARGS=(property "${WANNIER_DIR}" --properties "${PROPERTIES}" --compare-ao "${DEEPH_DIR}" --out-dir "${PROP_DIR}" --out "${PROP_DIR}/properties_report.json")
if [[ "${STRICT}" -eq 1 ]]; then
  PROP_ARGS+=(--strict)
fi
"${REPO_ROOT}/autowannier" "${PROP_ARGS[@]}"

echo "[5/5] Running standalone physics check..."
CHK_ARGS=(check "${WANNIER_DIR}" --out "${OUT_DIR}/physics_check.json")
if [[ "${STRICT}" -eq 1 ]]; then
  CHK_ARGS+=(--strict)
fi
"${REPO_ROOT}/autowannier" "${CHK_ARGS[@]}"

echo "Completed successfully. Outputs in: ${OUT_DIR}"
