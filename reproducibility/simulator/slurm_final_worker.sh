#!/usr/bin/env bash
set -euo pipefail
[[ $# -eq 6 ]] || { echo 'Expected MODE CONFIG DATA OUTPUT PYTHON PACKAGE' >&2; exit 2; }
MODE="$1"
CONFIG="$2"
DATA_DIR="$3"
OUT_DIR="$4"
PYTHON_BIN="$5"
PACKAGE_DIR="$6"
cd -- "$PACKAGE_DIR"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS" RWG_TORCH_THREADS="$OMP_NUM_THREADS"
export XDG_CACHE_HOME="$OUT_DIR/cache/${SLURM_JOB_ID}"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export TMPDIR="$OUT_DIR/tmp/${SLURM_JOB_ID}"
mkdir -p -- "$TMPDIR" "$MPLCONFIGDIR"
case "$MODE" in
  preflight)
    srun "$PYTHON_BIN" preflight_final.py --config "$CONFIG" --data-dir "$DATA_DIR" --output "$OUT_DIR"
    srun "$PYTHON_BIN" run_revision.py run-task --config "$CONFIG" --data-dir "$DATA_DIR" --output-dir "$OUT_DIR" --device cuda --task-id 0 --resume
    ;;
  array)
    : "${SLURM_ARRAY_TASK_ID:?Array task ID missing}"
    srun "$PYTHON_BIN" run_revision.py run-task --config "$CONFIG" --data-dir "$DATA_DIR" --output-dir "$OUT_DIR" --device cuda --task-id "$SLURM_ARRAY_TASK_ID" --resume
    ;;
  finish)
    srun "$PYTHON_BIN" run_revision.py summarize --config "$CONFIG" --output-dir "$OUT_DIR"
    srun "$PYTHON_BIN" export_final_review.py --results "$OUT_DIR" --config "$CONFIG"
    sacct -X -u "$USER" --starttime today --format=JobID,JobName%30,State,Elapsed,MaxRSS,NodeList > "$OUT_DIR/logs/accounting_at_export.txt"
    ;;
  *) echo "Unknown worker mode: $MODE" >&2; exit 2 ;;
esac
