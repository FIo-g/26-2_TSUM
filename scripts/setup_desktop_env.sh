#!/usr/bin/env bash
set -euo pipefail

# Provision isolated ~/venvs/tsum without touching ~/venvs/bevtraj, ~/26-2_PBL, or ~/pbl_data.
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${TSUM_VENV:-$HOME/venvs/tsum}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu134}"

if [[ ! -d "$VENV_DIR" ]]; then
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

"$VENV_DIR/bin/python" -m pip install --upgrade pip setuptools wheel
"$VENV_DIR/bin/pip" install --index-url "$TORCH_INDEX_URL" torch
"$VENV_DIR/bin/pip" install -e "$REPO_DIR"
"$VENV_DIR/bin/python" -c "import tsum.schema, torch, lightgbm, sklearn, pandas, pyarrow; print('tsum env OK:', tsum.schema.__file__)"
