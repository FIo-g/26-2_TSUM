#!/usr/bin/env bash
set -euo pipefail

# Fail-closed guard verifying 0 active CUDA compute processes before GPU stages.
NVIDIA_SMI_BIN="${NVIDIA_SMI_BIN:-nvidia-smi}"

if [[ "$NVIDIA_SMI_BIN" == */* ]]; then
  if [[ ! -f "$NVIDIA_SMI_BIN" || ! -x "$NVIDIA_SMI_BIN" ]]; then
    echo "GPU idle check failed: '$NVIDIA_SMI_BIN' not executable or not found." >&2
    exit 2
  fi
else
  if ! command -v "$NVIDIA_SMI_BIN" >/dev/null 2>&1; then
    echo "GPU idle check failed: '$NVIDIA_SMI_BIN' not found in PATH." >&2
    exit 2
  fi
fi

if ! out="$("$NVIDIA_SMI_BIN" --query-compute-apps=pid --format=csv,noheader)"; then
  echo "GPU idle check failed: '$NVIDIA_SMI_BIN' exited non-zero." >&2
  exit 2
fi

cleaned="${out//[[:space:]]/}"
if [[ -n "$cleaned" ]]; then
  echo "GPU is busy (active compute processes):" >&2
  "$NVIDIA_SMI_BIN" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader >&2 || printf '%s\n' "$out" >&2
  exit 1
fi

echo "GPU idle (0 active compute processes)."
