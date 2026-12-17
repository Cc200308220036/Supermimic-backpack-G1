#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "用法  bash $0 {high|middle|mid-low|targets/轨迹.npz} [--execute]" >&2
    exit 2
}

case ${1:-} in
    high|middle|mid-low) reference="targets/presets/$1.npz" ;;
    targets/*.npz) reference=$1 ;;
    *) usage ;;
esac
(( $# <= 2 )) || usage

scheduler=()
execute=()
if (( $# == 2 )); then
    [[ $2 == --execute ]] || usage
    scheduler=(sudo -n -- prlimit --rtprio=32:32 -- setpriv --reuid=jeir --regid=jeir --init-groups)
    execute=(--execute)
fi

cd "$(dirname "$0")/../.."
# 锁定 Jetson Thor CPU/EMC 最高频并关闭深休眠，避免重启后退回低频引起控制周期抖动。
if command -v jetson_clocks >/dev/null 2>&1; then
    sudo -n jetson_clocks >/dev/null 2>&1 || true
fi
exec "${scheduler[@]}" env PYTHONPATH=G1_work OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    taskset -c 3-5,8,11,13 ../.conda/envs/supermimic-deploy/bin/python -m button_deployment \
    --prepared "$reference" --interface enP2p1s0 \
    --limits checkpoint_test/configs/live_limits.a483.json "${execute[@]}"
