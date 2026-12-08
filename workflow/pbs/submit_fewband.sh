#!/bin/bash
# Submit the few-band CLI on w003 with every path baked into the job script.
# (qsub -v values did not reach the job on w003: 2026095 died on an unbound variable
#  and PBS still recorded exit 0.)
#   workflow/pbs/submit_fewband.sh <deeph_dir> <empty_out_dir> <cache_root> <config.toml> [--auto-target] [qsub args...]
# The status file <out>.status always ends with "EXITED <code> <state>", also when
# the job script itself fails: 0 passed | 1 failed | 3 quality_failed | 4 files_incomplete.
set -euo pipefail
[ "$#" -ge 4 ] || { echo "Usage: $0 INPUT OUT CACHE CONFIG [--auto-target] [qsub args...]" >&2; exit 2; }
input=$(realpath "$1"); out=$(realpath -m "$2"); cache=$(realpath -m "$3"); config=$(realpath "$4"); shift 4
extra=""
if [ "${1:-}" = "--auto-target" ]; then extra="--auto-target"; shift; fi
code=$(cd -- "$(dirname -- "$0")/../.." && pwd)
mkdir -p "$(dirname "$out")"
job="$out.pbs"
cat > "$job" <<JOB
#!/bin/bash
#PBS -N aw-fewband
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=88gb
#PBS -l walltime=18:00:00
#PBS -j oe
STATUS_FILE="$out.status"
rc=1
finish() {
  case \$rc in 0) s=passed;; 3) s=quality_failed;; 4) s=files_incomplete;; *) s=failed;; esac
  echo "EXITED \$rc \$s \$(date -Is)" >> "\$STATUS_FILE"
  exit \$rc
}
trap finish EXIT
echo "STARTED \$(date -Is) \$(hostname) \${PBS_JOBID:-}" > "\$STATUS_FILE"
source ~/liwensheng/software/autowannier-research/env.sh || exit 1
export MKL_NUM_THREADS=24 OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24
export AW_EIGEN_CACHE="$cache" AW_CONFIG="$config"
"$code/autowannier" "$input" -o "$out" $extra
rc=\$?
exit \$rc
JOB
echo "job script: $job"
qsub "$@" "$job"
