#!/usr/bin/env bash
set -euo pipefail

# 在 G1 真机上克隆原 Harness-button 为独立目录 Harness-button-latent-rl，
# 并同步 button_latent_rl (ref-2450) 纯 ONNX 运行时、真机入口、模型与参考资产
# （绝不改动真机原有的 Harness-button 或其他目录）。
#
# 用法：
#   bash sync_to_robot.sh                         # 默认同步到 jeir@192.168.123.88
#   bash sync_to_robot.sh jeir@<robot-ip>         # 或指定主机别名 / IP

ROBOT_HOST="${1:-jeir@192.168.123.88}"
SRC_REMOTE="/home/jeir/chenyiwei/Supermimic_ws/Harness-button"
DST_REMOTE="/home/jeir/chenyiwei/Supermimic_ws/Harness-button-latent-rl"
LOCAL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_DIR="$(cd -- "${LOCAL_DIR}/../.." && pwd -P)"
WS_DIR="$(cd -- "${REPO_DIR}/.." && pwd -P)"

if [[ -n "${SSHPASS:-}" ]]; then
    SSH_CMD=(sshpass -e ssh -o StrictHostKeyChecking=accept-new)
    RSYNC_E="sshpass -e ssh -o StrictHostKeyChecking=accept-new"
else
    SSH_CMD=(ssh)
    RSYNC_E="ssh"
fi

ONNX_MODEL="${REPO_DIR}/runs/ref-anchor/policy_ref_2450.onnx"
ANCHOR_NPZ="${REPO_DIR}/configs/mid_high_anchor.npz"
ARMS_NPZ="${REPO_DIR}/configs/mid_high_arms.npz"
FORCE_YAML="${REPO_DIR}/configs/force_trigger.yaml"
LIMITS_YAML="${REPO_DIR}/configs/robot_limits.yaml"
NEUTRAL_NPZ="${WS_DIR}/checkpoint_test/configs/standing_neutral.npz"
JOINT_ROWS="${LOCAL_DIR}/joint_rows.json"
REPLAY_TRACES="${LOCAL_DIR}/replay_traces.npz"

for f in "${ONNX_MODEL}" "${ANCHOR_NPZ}" "${ARMS_NPZ}" "${FORCE_YAML}" "${LIMITS_YAML}" "${NEUTRAL_NPZ}" "${JOINT_ROWS}" "${REPLAY_TRACES}"; do
    if [[ ! -f "$f" ]]; then
        echo "错误：缺少必要资产 $f" >&2
        exit 1
    fi
done

echo "==> [1/4] 在真机 ${ROBOT_HOST} 创建并初始化独立目录 ${DST_REMOTE}（基于 ${SRC_REMOTE}，不改动原目录）..."
"${SSH_CMD[@]}" "${ROBOT_HOST}" bash -s -- "${SRC_REMOTE}" "${DST_REMOTE}" <<'REMOTE_EOF'
set -euo pipefail
src="$1"
dst="$2"
if [[ ! -d "$src" ]]; then
    echo "错误：真机上未找到基础目录 $src" >&2
    exit 1
fi
mkdir -p "$dst"
rsync -a --delete \
    --exclude '/runs/' \
    --exclude '/.cache/' \
    --exclude '__pycache__/' \
    --exclude '/assets/' \
    --exclude '/latent_runtime.py' \
    --exclude '/latent_button_live.py' \
    --exclude '/run_button.sh' \
    --exclude '/README_LATENT_RL.md' \
    "$src/" "$dst/"
mkdir -p "$dst/assets" "$dst/runs" "$dst/.cache/tmp"
REMOTE_EOF

echo "==> [2/4] 同步 ref-2450 纯 ONNX 运行时、真机入口与启动脚本..."
rsync -av -e "${RSYNC_E}" \
    "${LOCAL_DIR}/latent_runtime.py" \
    "${LOCAL_DIR}/latent_button_live.py" \
    "${LOCAL_DIR}/run_button.sh" \
    "${LOCAL_DIR}/README_LATENT_RL.md" \
    "${ROBOT_HOST}:${DST_REMOTE}/"

echo "==> [3/4] 同步 ONNX 模型与参考资产到 ${DST_REMOTE}/assets/ ..."
rsync -av -e "${RSYNC_E}" \
    "${ONNX_MODEL}" \
    "${ANCHOR_NPZ}" \
    "${ARMS_NPZ}" \
    "${FORCE_YAML}" \
    "${LIMITS_YAML}" \
    "${NEUTRAL_NPZ}" \
    "${JOINT_ROWS}" \
    "${REPLAY_TRACES}" \
    "${ROBOT_HOST}:${DST_REMOTE}/assets/"

echo "==> [4/4] 设置可执行权限、核对 SHA-256 并运行真机离线自检..."
"${SSH_CMD[@]}" "${ROBOT_HOST}" bash -s -- "${DST_REMOTE}" <<'REMOTE_EOF'
set -euo pipefail
dst="$1"
chmod +x "$dst/run_button.sh"
ls -lh "$dst/run_button.sh" "$dst/latent_button_live.py" "$dst/latent_runtime.py" "$dst/assets/"
sha256sum "$dst/assets/policy_ref_2450.onnx" "$dst/assets/mid_high_anchor.npz" "$dst/assets/mid_high_arms.npz"
cd "$dst" && bash run_button.sh latent-live --offline-self-check
REMOTE_EOF

echo ""
echo "部署完成！请在真机终端按以下安全顺序验收："
echo "  1) 离线回放 + 官方站姿只读预检："
echo "     cd ${DST_REMOTE} && bash run_button.sh latent-live"
echo "  2) 实时调度只读预检（SCHED_FIFO 32 + 绑核）："
echo "     cd ${DST_REMOTE} && bash run_button.sh latent-live --realtime-preflight"
echo "  3) 真机遥控执行（务必先吊架无墙空推验证，再上软目标与实体按键）："
echo "     cd ${DST_REMOTE} && bash run_button.sh latent-live --execute --stop-force-n 15"
