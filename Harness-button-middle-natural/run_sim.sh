#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
python_cmd="${PYTHON:-$HOME/miniforge3/envs/lbq/bin/python}"
if ! "$python_cmd" -c 'import onnxruntime' 2>/dev/null; then
    export ONNX_EXTRA="$HOME/worktrees/frame-wbc-mujoco-20261211/mujoco-extra"
fi
exec "$python_cmd" -B simulate.py "$@"
