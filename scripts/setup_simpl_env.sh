#!/usr/bin/env bash
set -euo pipefail

# Provision isolated SIMPL (IEEE RA-L 2024) environment without touching ~/26-2_PBL, ~/pbl_data, ~/venvs/bevtraj, or ~/venvs/tsum.
SIMPL_VENV="${SIMPL_VENV:-$HOME/venvs/simpl}"
SIMPL_ROOT="${SIMPL_ROOT:-$HOME/tsum_data/sota/simpl}"
SIMPL_REPO="$SIMPL_ROOT/repo"
TSUM_VENV="${TSUM_VENV:-$HOME/venvs/tsum}"

mkdir -p "$SIMPL_ROOT"

if [[ ! -x "$SIMPL_VENV/bin/python" ]]; then
  # Reuse system Python + site-packages from ~/venvs/tsum (read-only) or install torch cleanly
  PY_BIN="$(command -v python3)"
  "$PY_BIN" -m venv "$SIMPL_VENV"
fi

# Link read-only site-packages from ~/venvs/tsum via .pth so CUDA PyTorch 2.15 + numpy/pandas/pyarrow are reused with zero duplication
TSUM_SP="$("$TSUM_VENV/bin/python" -c 'import site; print(site.getsitepackages()[0])')"
SIMPL_SP="$("$SIMPL_VENV/bin/python" -c 'import site; print(site.getsitepackages()[0])')"
printf '%s\n' "$TSUM_SP" > "$SIMPL_SP/tsum_readonly_deps.pth"

if [[ ! -d "$SIMPL_REPO/.git" ]]; then
  git clone --depth 1 https://github.com/HKUST-Aerial-Robotics/SIMPL.git "$SIMPL_REPO"
fi

# Apply Python 3.14 compatibility patches (`fractions.gcd` and removed `imp` module)
"$SIMPL_VENV/bin/python" - "$SIMPL_REPO/simpl/simpl.py" "$SIMPL_REPO/utils/utils.py" <<'PY'
from pathlib import Path
import sys

p_simpl = Path(sys.argv[1])
text = p_simpl.read_text(encoding="utf-8")
if "from fractions import gcd" in text:
    p_simpl.write_text(text.replace("from fractions import gcd", "from math import gcd"), encoding="utf-8")
    print(f"Patched math.gcd in {p_simpl}")

p_utils = Path(sys.argv[2])
utext = p_utils.read_text(encoding="utf-8")
if "import imp\n" in utext:
    p_utils.write_text(utext.replace("import imp\n", "import types as imp  # Python 3.12+ compat\n"), encoding="utf-8")
    print(f"Patched removed imp import in {p_utils}")
PY

CKPT="$SIMPL_REPO/saved_models/simpl_av2_bezier_ckpt-fix.tar"
if [[ ! -f "$CKPT" ]]; then
  echo "ERROR: Missing official AV2 checkpoint: $CKPT" >&2
  exit 1
fi

"$SIMPL_VENV/bin/python" - "$SIMPL_REPO" "$CKPT" <<'PY'
import sys
import torch
sys.path.insert(0, sys.argv[1])
from config.simpl_av2_cfg import AdvCfg
from simpl.simpl import Simpl

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = Simpl(AdvCfg().get_net_cfg(), dev).to(dev)
ckpt = torch.load(sys.argv[2], map_location=dev, weights_only=False)
state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
state = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in state.items()}
net.load_state_dict(state, strict=True)
n_params = sum(p.numel() for p in net.parameters())
print(f"SIMPL verified OK: device={dev}, params={n_params:,}")
PY
