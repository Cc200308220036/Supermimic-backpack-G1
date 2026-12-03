#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
runtime_root="${G1_RUNTIME_ROOT:-/home/jeir/cyw/SuperMimic_ws/G1_work}"
export PYTHONPATH="$task_root/G1_work:$task_root/supermimic-main/src:$task_root/mjlab_research/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$runtime_root/.venv/Supermimic/bin/python" -m deploy.play_velocity \
  "$runtime_root/runs/bones-seed-backpack-ground-2cm-32000/formal-motion-velocity-50000-retry/checkpoints/iter-049999" \
  "$@"
