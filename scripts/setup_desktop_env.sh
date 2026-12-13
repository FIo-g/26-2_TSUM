#!/usr/bin/env bash
set -euo pipefail

# Provision isolated ~/venvs/tsum without touching ~/venvs/bevtraj, ~/26-2_PBL, or ~/pbl_data.
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${TSUM_VENV:-$HOME/venvs/tsum}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu134}"

canon_path() {
  "$PYTHON_BIN" -c 'import os, sys; print(os.path.realpath(os.path.expanduser(sys.argv[1])))' "$1"
}

VENV_REAL="$(canon_path "$VENV_DIR")"
for RO_DIR in "$HOME/venvs/bevtraj" "$HOME/26-2_PBL" "$HOME/pbl_data"; do
  RO_REAL="$(canon_path "$RO_DIR")"
  if [[ "$VENV_REAL" == "$RO_REAL" || "$VENV_REAL" == "$RO_REAL/"* ]]; then
    echo "Refusing protected read-only path for TSUM_VENV: $VENV_REAL" >&2
    exit 1
  fi
done

if [[ ! -d "$VENV_REAL" ]]; then
  mkdir -p "$(dirname "$VENV_REAL")"
  "$PYTHON_BIN" -m venv "$VENV_REAL"
fi

"$VENV_REAL/bin/python" -m pip install --upgrade pip setuptools wheel
"$VENV_REAL/bin/python" -m pip install --extra-index-url "$TORCH_INDEX_URL" torch
"$VENV_REAL/bin/python" -m pip install -e "$REPO_DIR"
"$VENV_REAL/bin/python" -c "import tsum.schema, torch, lightgbm, sklearn, pandas, pyarrow; print('tsum env OK:', tsum.schema.__file__)"
