#!/usr/bin/env bash
set -eu
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$project_dir:$project_dir/../supermimic-main/src:$project_dir/../mjlab_research/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$project_dir/../G1_work/.venv/Supermimic/bin/python" -m deploy.button_rl_trial "$@"
