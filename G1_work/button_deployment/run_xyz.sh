#!/usr/bin/env bash
set -euo pipefail

reference_args=()
if [[ ${1:-} == --reference && -n ${2:-} ]]; then
    reference_args=(--reference "$2")
    shift 2
fi
if [[ $# -lt 3 || $# -gt 4 || ($# -eq 4 && $4 != --execute) ]]; then
    echo "用法  bash $0 [--reference 动作名] X Y Z [--execute]" >&2
    exit 2
fi

cd "$(dirname "$0")/../.."
work=$(mktemp -d targets/.xyz.XXXXXX)
trap 'rm -f -- "$work/reference.npz" "$work/standing.json"; rmdir -- "$work"' EXIT

python_cmd=../.conda/envs/supermimic-deploy/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHONPATH="$PWD/G1_work" "$python_cmd" - "$work/standing.json" <<'PYPOSE'
import json
import sys
from pathlib import Path

from button_deployment.__main__ import BUNDLE, LIMITS, a483, read_locked_pose

try:
    joints, base = read_locked_pose(a483.A483Package(BUNDLE, LIMITS), "enP2p1s0")
    Path(sys.argv[1]).write_text(json.dumps({
        "joint_position_rad": joints.tolist(), "pelvis_rotation": base.tolist(),
    }))
except (AssertionError, ImportError, OSError, RuntimeError, ValueError) as error:
    raise SystemExit(f"机上站姿读取未完成，{error}")
PYPOSE

PYTHONPATH="$PWD/.xyz-deps:$PWD/G1_work" MUJOCO_GL=disable "$python_cmd" -m button_deployment \
    --target "$1" "$2" "$3" --standing-pose "$work/standing.json" "${reference_args[@]}" \
    --export-reference "$work/reference.npz"

reference=$(mktemp --suffix=.npz targets/xyz.XXXXXX)
mv -- "$work/reference.npz" "$reference"
printf '坐标轨迹 %s\n' "$PWD/$reference"
bash G1_work/button_deployment/run_prepared.sh "$reference" "${@:4}"
