#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "用法  bash $0 [--reference 动作名] [--execute]" >&2
    exit 2
}

reference_args=()
execute=()
scheduler=()

while (( $# > 0 )); do
    case $1 in
        --reference)
            (( $# >= 2 )) || usage
            reference_args=(--reference "$2")
            shift 2
            ;;
        --execute)
            execute=(--execute)
            scheduler=(sudo -n -- prlimit --rtprio=32:32 -- setpriv --reuid=jeir --regid=jeir --init-groups)
            shift
            ;;
        *)
            usage
            ;;
    esac
done

cd "$(dirname "$0")/../.."
# 锁定 Jetson Thor CPU/EMC 最高频并关闭深休眠，避免重启后退回低频引起控制周期抖动。
if command -v jetson_clocks >/dev/null 2>&1; then
    sudo -n jetson_clocks >/dev/null 2>&1 || true
fi
exec "${scheduler[@]}" env \
    PYTHONPATH=G1_work \
    G1_LIVE_PLANNER_PYTHONPATH="$PWD/.xyz-deps" \
    MUJOCO_GL=disable \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    taskset -c 3-8,11,13 ../.conda/envs/supermimic-deploy/bin/python -m button_deployment \
    --live-target "${reference_args[@]}" --interface enP2p1s0 \
    --limits checkpoint_test/configs/live_limits.a483.json "${execute[@]}"
