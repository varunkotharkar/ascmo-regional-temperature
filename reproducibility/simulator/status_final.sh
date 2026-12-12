#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON_BIN:-/home/vsk34/venvs/ascmo_revision_py312/bin/python}" manage_final.py status "$@"
