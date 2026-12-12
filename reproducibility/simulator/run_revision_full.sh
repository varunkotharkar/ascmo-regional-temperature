#!/usr/bin/env bash
# Submit the complete revision as one independently resumable task per
# region/fold/experiment. Run this script on a SLURM login node with bash.
set -euo pipefail

PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
: "${DATA_DIR:?Set DATA_DIR to the directory containing the five regional NPZ files and covariates_monthly_merged.csv.}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PYTHON_BIN="$(command -v -- "$PYTHON_BIN")"
CONFIG="${CONFIG:-$PACKAGE_DIR/configs/full.json}"
OUT_DIR="${OUT_DIR:-$PACKAGE_DIR/results/full}"
# Resolve relative user paths before changing directories.
DATA_DIR="$("$PYTHON_BIN" -c 'import pathlib,sys;print(pathlib.Path(sys.argv[1]).resolve())' "$DATA_DIR")"
OUT_DIR="$("$PYTHON_BIN" -c 'import pathlib,sys;print(pathlib.Path(sys.argv[1]).resolve())' "$OUT_DIR")"
CONFIG="$("$PYTHON_BIN" -c 'import pathlib,sys;print(pathlib.Path(sys.argv[1]).resolve())' "$CONFIG")"
PYTHON_BIN="$("$PYTHON_BIN" -c 'import sys;print(sys.executable)')"
cd -- "$PACKAGE_DIR"

command -v sbatch >/dev/null || { echo 'ERROR: sbatch is unavailable; use run_local.sh for a workstation.' >&2; exit 1; }
"$PYTHON_BIN" run_revision.py check-data --config "$CONFIG" --data-dir "$DATA_DIR"
TASK_COUNT="$("$PYTHON_BIN" run_revision.py list-tasks --config "$CONFIG" | "$PYTHON_BIN" -c 'import json,sys;print(len(json.load(sys.stdin)))')"
[[ "$TASK_COUNT" =~ ^[1-9][0-9]*$ ]] || { echo 'ERROR: task list was empty or invalid.' >&2; exit 1; }
MAX_PARALLEL="${MAX_PARALLEL:-4}"
[[ "$MAX_PARALLEL" =~ ^[1-9][0-9]*$ ]] || { echo 'ERROR: MAX_PARALLEL must be a positive integer.' >&2; exit 1; }
mkdir -p -- "$OUT_DIR/logs"

SUBMIT=(sbatch --parsable
  --partition="${SLURM_PARTITION:-gpu-redhat}"
  --cpus-per-task="${CPUS_PER_TASK:-8}"
  --mem="${MEMORY:-32G}"
  --gres="${GPU_GRES:-gpu:1}"
  --time="${WALL_TIME:-12:00:00}"
  --array="0-$((TASK_COUNT - 1))%$MAX_PARALLEL"
  --output="$OUT_DIR/logs/revision.%A_%a.out"
  --error="$OUT_DIR/logs/revision.%A_%a.err"
  "$PACKAGE_DIR/slurm_revision_worker.sh"
  "$CONFIG" "$DATA_DIR" "$OUT_DIR" "$PYTHON_BIN" "${DEVICE:-cuda}" "$PACKAGE_DIR")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf 'Validated %s tasks. Submission command:\n' "$TASK_COUNT"
  printf '%q ' "${SUBMIT[@]}"
  printf '\n'
  exit 0
fi
JOB_ID="$("${SUBMIT[@]}")"
printf 'Submitted %s tasks as job %s (at most %s running simultaneously).\n' "$TASK_COUNT" "$JOB_ID" "$MAX_PARALLEL"
printf 'Logs: %s/logs\n' "$OUT_DIR"
printf '\nAfter every array task succeeds, aggregate with:\n'
printf '%q ' "$PYTHON_BIN" "$PACKAGE_DIR/run_revision.py" summarize --config "$CONFIG" --output-dir "$OUT_DIR"
printf '\n'
