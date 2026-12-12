#!/usr/bin/env bash
#SBATCH --partition=gpu-redhat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --job-name=ascmo_revision
set -euo pipefail

if [[ $# -ne 6 ]]; then
  echo 'Usage: sbatch --array=... slurm_revision_worker.sh CONFIG DATA_DIR OUT_DIR PYTHON_BIN DEVICE PACKAGE_DIR' >&2
  echo 'Use run_revision_full.sh to validate inputs and set log paths before submission.' >&2
  exit 2
fi
CONFIG="$1"; DATA_DIR="$2"; OUT_DIR="$3"; PYTHON_BIN="$4"; DEVICE="$5"; PACKAGE_DIR="$6"
# SLURM executes a copy of this file from its spool, so BASH_SOURCE[0] alone
# is not the package location. The launcher passes its resolved package path.
cd -- "$PACKAGE_DIR"
[[ -f run_revision.py ]] || { echo "ERROR: run_revision.py not found under $PACKAGE_DIR" >&2; exit 1; }
: "${SLURM_ARRAY_TASK_ID:?This worker requires a SLURM array task ID.}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"
export PYTHONUNBUFFERED=1
srun "$PYTHON_BIN" run_revision.py run-task --config "$CONFIG" \
  --task-id "$SLURM_ARRAY_TASK_ID" --data-dir "$DATA_DIR" \
  --output-dir "$OUT_DIR" --device "$DEVICE" --resume
