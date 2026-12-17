#!/usr/bin/env bash
set -euo pipefail

package="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
host="$(dirname -- "$package")"
if [[ ! -d "$host/modules/hpr-bp-g1" ]]; then
    host="$HOME/src/agent-harness"
fi
if [[ ${1:-} != latent-live && ${1:-} != middle-live ]]; then
    echo "用法  bash run_button.sh latent-live [--realtime-preflight | --execute | --offline-self-check] [--stop-force-n 15]"
    exit 2
fi
shift

cd -- "$package"
mkdir -p .cache/tmp runs
scheduler=()
for arg in "$@"; do
    if [[ $arg == --execute || $arg == --realtime-preflight ]]; then
        scheduler=(sudo -n -- prlimit --rtprio=32:32 -- setpriv --reuid="$(id -un)" --regid="$(id -gn)" --init-groups)
        break
    fi
done
exec "${scheduler[@]}" env HARNESS_BUTTON_AGENT_ROOT="$host" TMPDIR="$package/.cache/tmp" \
    XDG_CACHE_HOME="$package/.cache" HF_HOME="$package/.cache/huggingface" \
    TORCH_HOME="$package/.cache/torch" CUDA_CACHE_PATH="$package/.cache/cuda" \
    MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    taskset -c 3-8,11,13 "$host/.pixi/envs/backpack/bin/python" -B "$package/latent_button_live.py" "$@"
