#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
work=$(cd ../../.. && pwd)
base=$(cd .. && pwd)
run_id="$(date +%Y-%m-%d_%H-%M-%S)-$$"
output="$PWD/logs/SuperMimic-GenCoord-G1-Backpack/$run_id"
log="$PWD/console-$run_id.log"
echo "训练日志 $log"
echo "本次训练目录 $output"

# 旧按键模型的 step=140000 对应已完成 140001 轮。
export PYTHONPATH="$work:$work/../supermimic-main/src:$work/../mjlab_research/src"
"$work/.venv/Supermimic/bin/python" -u -m training.fs2_capacity paper "$output" \
  --dataset "$base/data" --cache "$base/cache" --max-iterations 150000 \
  --retain-actor-rounds 140000 140001 150000 \
  2>&1 | tee "$log"
