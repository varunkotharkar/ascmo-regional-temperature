#!/usr/bin/env bash
# Sequential execution on one workstation or one allocated compute node.
set -euo pipefail
PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
: "${DATA_DIR:?Set DATA_DIR to the input-data directory.}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PYTHON_BIN="$(command -v -- "$PYTHON_BIN")"
CONFIG="${CONFIG:-$PACKAGE_DIR/configs/full.json}"
OUT_DIR="${OUT_DIR:-$PACKAGE_DIR/results/full}"
DATA_DIR="$("$PYTHON_BIN" -c 'import pathlib,sys;print(pathlib.Path(sys.argv[1]).resolve())' "$DATA_DIR")"
OUT_DIR="$("$PYTHON_BIN" -c 'import pathlib,sys;print(pathlib.Path(sys.argv[1]).resolve())' "$OUT_DIR")"
CONFIG="$("$PYTHON_BIN" -c 'import pathlib,sys;print(pathlib.Path(sys.argv[1]).resolve())' "$CONFIG")"
PYTHON_BIN="$("$PYTHON_BIN" -c 'import sys;print(sys.executable)')"
cd -- "$PACKAGE_DIR"
export PYTHONUNBUFFERED=1
"$PYTHON_BIN" run_revision.py check-data --config "$CONFIG" --data-dir "$DATA_DIR"
"$PYTHON_BIN" run_revision.py run --config "$CONFIG" --data-dir "$DATA_DIR" \
  --output-dir "$OUT_DIR" --device "${DEVICE:-cpu}" --resume
"$PYTHON_BIN" run_revision.py summarize --config "$CONFIG" --output-dir "$OUT_DIR"
