#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat >&2 <<EOF
用法  bash $0 [选项]

默认动作: mid_button_push_002__A484（中位按键，首尾闭合支持连续复测，完全在原生 D435i 视野中心）

可选参数:
  --reference 动作名          覆盖默认参考动作（默认 mid_button_push_002__A484）
  --camera-host IP            PC2 相机推流 IP（默认 192.168.123.164）
  --hue H_MIN H_MAX           可选 OpenCV HSV 色相过滤（0..179），如蓝色 95 135
  --min-sat N                 最小饱和度阈值（默认 90）
  --frames N                  每次定位多帧中值帧数（默认 5）
  --optical-offset DX DY DZ   手眼标定偏移修正（d435_link 坐标系，米）
  --no-auto-vision            R1+Y 站稳后不自动抓拍，手动输入 v 触发
  --execute                   通过预检与相机自检后，进入现场遥控主动闭环试验
EOF
    exit 2
}

reference="mid_button_push_002__A484"
extra_args=()
execute=()
scheduler=()

while (( $# > 0 )); do
    case $1 in
        --reference)
            (( $# >= 2 )) || usage
            reference="$2"
            shift 2
            ;;
        --camera-host|--min-sat|--frames)
            (( $# >= 2 )) || usage
            flag="$1"
            [[ "$flag" == "--min-sat" ]] && flag="--vision-min-sat"
            [[ "$flag" == "--frames" ]] && flag="--vision-frames"
            extra_args+=("$flag" "$2")
            shift 2
            ;;
        --hue)
            (( $# >= 3 )) || usage
            extra_args+=(--vision-hue "$2" "$3")
            shift 3
            ;;
        --optical-offset)
            (( $# >= 4 )) || usage
            extra_args+=(--optical-offset "$2" "$3" "$4")
            shift 4
            ;;
        --no-auto-vision)
            extra_args+=(--no-auto-vision)
            shift
            ;;
        --execute)
            execute=(--execute)
            scheduler=(sudo -n -- prlimit --rtprio=32:32 -- setpriv --reuid=jeir --regid=jeir --init-groups)
            shift
            ;;
        -h|--help)
            usage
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
VISION_PY="${G1_VISION_PYTHON:-/home/jeir/miniconda3/envs/unitree-lerobot/bin/python}"
VISION_ROOT="${G1_VISION_PYTHONPATH:-$PWD/..}"
if [[ ! -d "$VISION_ROOT/g1_vision" && -d "$PWD/g1_vision" ]]; then
    VISION_ROOT="$PWD"
fi

exec "${scheduler[@]}" env \
    PYTHONPATH=G1_work \
    G1_LIVE_PLANNER_PYTHONPATH="$PWD/.xyz-deps:$VISION_ROOT" \
    G1_VISION_PYTHON="$VISION_PY" \
    G1_VISION_PYTHONPATH="$VISION_ROOT" \
    MUJOCO_GL=disable \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    taskset -c 3-8,11,13 ../.conda/envs/supermimic-deploy/bin/python -m button_deployment \
    --live-target --vision --reference "$reference" --interface enP2p1s0 \
    --limits checkpoint_test/configs/live_limits.a483.json \
    "${extra_args[@]}" "${execute[@]}"
