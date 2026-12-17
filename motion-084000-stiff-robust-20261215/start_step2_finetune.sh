#!/usr/bin/env bash
set -euo pipefail

experiment_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$experiment_dir"

if [[ $# -ge 1 && "$1" != -* ]]; then
  warm_ckpt="$1"
  shift
else
  # 自动查找最新的 Step 1 step-001000 权重
  warm_ckpt="$(find "$experiment_dir/logs/SuperMimic-GenCoord-G1" -maxdepth 3 -type d -name "step-001000" 2>/dev/null | sort | tail -n 1 || true)"
  if [[ -z "$warm_ckpt" ]]; then
    echo "[ERROR] 未找到 Step 1 预热权重 step-001000，请先运行 ./start_step1_wm_warmup.sh 或手动传入权重路径" >&2
    exit 1
  fi
fi
warm_ckpt="$(realpath "$warm_ckpt")"

# 100% 隔离：优先加载本实验目录下的独立源码副本，绝不影响 official-upstream/supermimic
export PYTHONPATH="$experiment_dir/src:/home/jeir/cyw/SuperMimic_ws/official-upstream/mjlab_research/src"
export WANDB_MODE=offline
export MUJOCO_GL=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

motion_data=/home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-seed-backpack-ground-2cm-32000/data/packed

test -f "$warm_ckpt/actor.pt"
test -f "$warm_ckpt/critic.pt"
test -f "$warm_ckpt/world_model.pt"
test -f "$experiment_dir/design.json"
test -f "$motion_data/motion_ends.npy"

echo "[INFO] ===== Step 2: 联合微调 Actor + WM + Critic (15,000 轮) ====="
echo "[INFO] PYTHONPATH=$PYTHONPATH"
echo "[INFO] warm_ckpt=$warm_ckpt"

/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -u -m supermimic.scripts.train SuperMimic-GenCoord-G1 \
  --motion-warmstart "$warm_ckpt" \
  --robust-base-config "$experiment_dir/design.json" \
  --robot-xml /home/jeir/cyw/SuperMimic_ws/g1_backpack_mjlab/xmls/g1.xml \
  --motion-file "$motion_data" \
  --device cuda:0 \
  --num-envs 4096 \
  --env.seed 62 \
  --env.sim.mujoco.timestep 0.005 \
  --env.decimation 4 \
  --env.sim.mujoco.iterations 30 \
  --env.sim.mujoco.ls-iterations 50 \
  --env.commands.motion.sampling-bin-seconds 1 \
  --runner.sampling-mode return \
  --runner.actor-obs proprio \
  --runner.history-length 10 \
  --runner.slot-mix.motion 1.0 \
  --runner.slot-mix.velocity 0.0 \
  --runner.wm-only False \
  --runner.motion-adam True \
  --runner.motion-cosine-lr True \
  --runner.replay-ratio 16 \
  --runner.buffer-size 1000 \
  --runner.max-iterations 15000 \
  --runner.log-interval 10 \
  --runner.save-interval 2500 \
  --runner.run-name motion-084000-stiff-robust-step2-ft \
  --runner.policy.lr 0.00005 \
  --runner.policy.num-batches 1 \
  --runner.policy.batch-size 4096 \
  --runner.policy.horizon 32 \
  --runner.policy.gamma 0.99 \
  --runner.policy.lam 0.95 \
  --runner.policy.beta2 0.95 \
  --runner.policy.grad-clip-value 0.1 \
  --runner.wm.lr 0.0001 \
  --runner.wm.num-batches 10 \
  --runner.wm.batch-size 2048 \
  --runner.wm.horizon 8 \
  "$@" \
  2>&1 | tee -a "$experiment_dir/train_step2_ft.log"
