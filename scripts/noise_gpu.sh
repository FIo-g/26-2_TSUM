#!/usr/bin/env bash
# Participate in the existing Track 3 queue without modifying its lock file.
set -euo pipefail
exec 9<"$HOME/tsum_data/runs/.pipeline.lock"
flock -n 9 || { echo 'Track 3 pipeline busy' >&2; exit 1; }
bash "$(dirname "$0")/check_gpu_idle.sh"
exec "$@"
