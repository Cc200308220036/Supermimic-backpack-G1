#!/usr/bin/env bash
set -euo pipefail

# 在 G1 真机上克隆原 Harness-button 为独立目录 Harness-button-soft-pd，
# 并同步方案 B 的独立入口、软 PD 三项前馈模块与启动脚本（不改动原 Harness-button）。
#
# 用法：
#   bash sync_to_robot.sh                         # 默认同步到 jeir@192.168.123.88
#   bash sync_to_robot.sh thor-g1                 # 或指定 ~/.ssh/config 中的主机别名

ROBOT_HOST="${1:-jeir@192.168.123.88}"
SRC_REMOTE="/home/jeir/chenyiwei/Supermimic_ws/Harness-button"
DST_REMOTE="/home/jeir/chenyiwei/Supermimic_ws/Harness-button-soft-pd"
LOCAL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"

echo "==> [1/3] 在真机 ${ROBOT_HOST} 初始化独立目录 ${DST_REMOTE}（基于 ${SRC_REMOTE}，跳过 runs 与缓存）..."
ssh "${ROBOT_HOST}" bash -s -- "${SRC_REMOTE}" "${DST_REMOTE}" <<'REMOTE_EOF'
set -euo pipefail
src="$1"
dst="$2"
if [[ ! -d "$src" ]]; then
    echo "错误：真机上未找到基础目录 $src" >&2
    exit 1
fi
mkdir -p "$dst"
rsync -a --delete \
    --exclude 'runs/' \
    --exclude '.cache/' \
    --exclude '__pycache__/' \
    --exclude 'soft_pd_feedforward.py' \
    --exclude 'middle_soft_pd.py' \
    --exclude 'run_button.sh' \
    --exclude 'README_SCHEME_B.md' \
    "$src/" "$dst/"
mkdir -p "$dst/runs" "$dst/.cache/tmp"
REMOTE_EOF

echo "==> [2/3] 同步方案 B 核心模块、独立入口与启动脚本..."
rsync -av \
    "${LOCAL_DIR}/soft_pd_feedforward.py" \
    "${LOCAL_DIR}/middle_soft_pd.py" \
    "${LOCAL_DIR}/run_button.sh" \
    "${ROBOT_HOST}:${DST_REMOTE}/"
rsync -av \
    "${LOCAL_DIR}/README.md" \
    "${ROBOT_HOST}:${DST_REMOTE}/README_SCHEME_B.md"

echo "==> [3/3] 设置可执行权限并核对关键文件..."
ssh "${ROBOT_HOST}" bash -s -- "${DST_REMOTE}" <<'REMOTE_EOF'
set -euo pipefail
dst="$1"
chmod +x "$dst/run_button.sh"
ls -la "$dst/run_button.sh" "$dst/middle_soft_pd.py" "$dst/soft_pd_feedforward.py"
REMOTE_EOF

echo ""
echo "同步完成！接下来请在真机终端按以下顺序测试："
echo "  1) 只读离线回放 + 官方站姿预检："
echo "     cd ${DST_REMOTE} && bash run_button.sh middle-live"
echo "  2) 实时调度只读预检："
echo "     cd ${DST_REMOTE} && bash run_button.sh middle-live --realtime-preflight"
echo "  3) 正式真机遥控执行（建议先吊架空推，再上实按键）："
echo "     cd ${DST_REMOTE} && bash run_button.sh middle-live --execute --stop-force-n 15"
