#!/usr/bin/env bash
set -euo pipefail

reference_args=()
if [[ ${1:-} == --reference && -n ${2:-} ]]; then
    reference_args=(--reference "$2")
    shift 2
fi
if [[ $# -lt 3 || $# -gt 5 || (${5:-} && ${5:-} != --execute) || (${4:-} == --execute && $# -eq 5) ]]; then
    echo "用法  bash $0 [--reference 动作名] X Y Z [骨盆离地高度] [--execute]" >&2
    exit 2
fi

cd "$(dirname "$0")/../.."
connection=(ssh -T -o ConnectTimeout=5)
socket=${G1_SSH_CONTROL:-/tmp/g1-a483-terminal-feedback.sock}
if [[ -S "$socket" ]]; then
    connection+=(-S "$socket")
fi

host=jeir@192.168.123.88
remote_root=/home/jeir/chenyiwei/Supermimic_ws/button-deployment-20261207
height=${4:-}
execute=${5:-}
if [[ $height == --execute ]]; then
    execute=--execute
    height=
fi
launch_prefix=
entry=button_deployment.g1_preflight
preflight_args=(--preflight-only)
if [[ $execute == --execute ]]; then
    launch_prefix='sudo -n -- prlimit --rtprio=32:32 -- setpriv --reuid=jeir --regid=jeir --init-groups'
    entry=button_deployment
    preflight_args=()
fi

work=$(mktemp -d)
trap 'rm -f -- "$work/reference.npz" "$work/standing.json"; rmdir -- "$work"' EXIT
"${connection[@]}" "$host" "
    cd '$remote_root' || exit
    env PYTHONPATH=G1_work OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ../.conda/envs/supermimic-deploy/bin/python -
" > "$work/standing.json" <<'PY'
import json

from button_deployment.__main__ import BUNDLE, LIMITS, read_locked_pose
from standing_handover_fixed.a483 import A483Package

try:
    q, base = read_locked_pose(A483Package(BUNDLE, LIMITS), "enP2p1s0")
except (RuntimeError, ValueError) as error:
    raise SystemExit(str(error))
print(json.dumps({"joint_position_rad": q.tolist(), "pelvis_rotation": base.tolist()}))
PY
height_args=()
if [[ -n $height ]]; then
    height_args=(--pelvis-height "$height")
fi

PYTHONPATH=G1_work OPENBLAS_NUM_THREADS=1 G1_work/.venv/Supermimic/bin/python -m button_deployment \
    --target "$1" "$2" "$3" --standing-pose "$work/standing.json" "${height_args[@]}" "${reference_args[@]}" "${preflight_args[@]}" \
    --export-reference "$work/reference.npz"

"${connection[@]}" "$host" "
    set -eu
    cd '$remote_root'
    reference=\$(mktemp --suffix=.npz targets/target.XXXXXX)
    cat > \"\$reference\"
    printf '坐标轨迹 %s\\n' \"\$PWD/\$reference\"
    if command -v jetson_clocks >/dev/null 2>&1; then
        sudo -n jetson_clocks >/dev/null 2>&1 || true
    fi
    $launch_prefix env PYTHONPATH=G1_work OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
        taskset -c 3-5,8,11,13 ../.conda/envs/supermimic-deploy/bin/python -m $entry \
        --prepared \"\$reference\" --interface enP2p1s0 \
        --limits checkpoint_test/configs/live_limits.a483.json $execute
" < "$work/reference.npz"
