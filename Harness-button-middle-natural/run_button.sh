#!/usr/bin/env bash
set -euo pipefail

package="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
host="$(dirname -- "$package")"
if [[ ! -d "$host/modules/hpr-bp-g1" ]]; then
    host="$HOME/src/agent-harness"
fi
python_cmd="$host/.pixi/envs/backpack/bin/python"
if [[ ! -x "$python_cmd" ]]; then
    echo "视觉宿主的 Python 路径不存在 $python_cmd" >&2
    exit 1
fi

cd -- "$package"
mkdir -p .cache/tmp
runtime_env=(
    HARNESS_BUTTON_AGENT_ROOT="$host"
    TMPDIR="$package/.cache/tmp"
    XDG_CACHE_HOME="$package/.cache"
    HF_HOME="$package/.cache/huggingface"
    TORCH_HOME="$package/.cache/torch"
    CUDA_CACHE_PATH="$package/.cache/cuda"
    MUJOCO_GL=disable
    OPENBLAS_NUM_THREADS=1
    OMP_NUM_THREADS=1
)

if [[ ${1:-} == middle-live ]]; then
    shift
    scheduler=()
    for arg in "$@"; do
        if [[ $arg == --execute ]]; then
            scheduler=(sudo -n -- prlimit --rtprio=32:32 -- setpriv --reuid="$(id -un)" --regid="$(id -gn)" --init-groups)
            break
        fi
    done
    exec "${scheduler[@]}" env "${runtime_env[@]}" taskset -c 3-8,11,13 "$python_cmd" -B "$package/middle_remote.py" "$@"
fi

exec env "${runtime_env[@]}" "$python_cmd" -B "$package/plan_button.py" "$@"
