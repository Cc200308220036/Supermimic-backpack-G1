#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY="${PYTHON_BIN}"
elif [[ -x "/home/jeir/miniconda3/envs/unitree-lerobot/bin/python" ]]; then
  PY="/home/jeir/miniconda3/envs/unitree-lerobot/bin/python"
else
  PY="$(command -v python3)"
fi

export PYTHONPATH="${WORKSPACE_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PY}" -m g1_vision.localize_button "$@"
