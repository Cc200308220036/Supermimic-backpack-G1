#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
export PYTHONPATH="../G1_work${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=glfw
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec ../G1_work/.venv/Supermimic/bin/python -Bu play_standing.py "$@"
