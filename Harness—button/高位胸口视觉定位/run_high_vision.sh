#!/usr/bin/env bash
set -euo pipefail

package="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
host="${HARNESS_BUTTON_AGENT_ROOT:-$HOME/src/agent-harness}"
python_cmd="$host/.pixi/envs/backpack/bin/python"
if [[ ! -x "$python_cmd" ]]; then
    echo "Agent-Harness Python 路径不存在：$python_cmd" >&2
    exit 1
fi

cd -- "$package"
mkdir -p .cache/tmp runs

mode="${1:-live}"
if [[ "$mode" == live || "$mode" == once ]]; then
    shift
fi

flag="--live"
if [[ "$mode" == once ]]; then
    flag="--once"
fi

exec env \
    HARNESS_BUTTON_AGENT_ROOT="$host" \
    TMPDIR="$package/.cache/tmp" \
    XDG_CACHE_HOME="$package/.cache" \
    HF_HOME="$package/.cache/huggingface" \
    TORCH_HOME="$package/.cache/torch" \
    CUDA_CACHE_PATH="$package/.cache/cuda" \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    "$python_cmd" -B "$package/detect_high_button.py" "$flag" "$@"
