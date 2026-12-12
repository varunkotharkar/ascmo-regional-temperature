#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON_BIN="${PYTHON_BIN:-/home/vsk34/venvs/ascmo_revision_py312/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
exec "$PYTHON_BIN" manage_final.py submit --python "$PYTHON_BIN" "$@"
