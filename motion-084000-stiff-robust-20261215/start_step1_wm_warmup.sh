#!/usr/bin/env bash
set -euo pipefail

experiment_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$experiment_dir"

init_ckpt="$experiment_dir/init_ckpt_from_084000_b"
if [[ $# -ge 1 && "$1" != -* ]]; then
  init_ckpt="$1"
  shift
fi
init_ckpt="$(realpath "$init_ckpt")"

# 100% 隔离：优先加载本实验目录下的独立源码副本，绝不影响 official-upstream/supermimic
export PYTHONPATH="$experiment_dir/src:/home/jeir/cyw/SuperMimic_ws/official-upstream/mjlab_research/src"
export WANDB_MODE=offline
export MUJOCO_GL=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

motion_data=/home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-seed-backpack-ground-2cm-32000/data/packed

test -f "$init_ckpt/actor.pt"
test -f "$init_ckpt/critic.pt"
test -f "$init_ckpt/world_model.pt"
test -f "$experiment_dir/design.json"
test -f "$motion_data/motion_ends.npy"

echo "[INFO] ===== Step 1: World Model 预热 (冻结 actor, 1000 轮) ====="
echo "[INFO] PYTHONPATH=$PYTHONPATH"
echo "[INFO] init_ckpt=$init_ckpt"

/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -u -m supermimic.scripts.train SuperMimic-GenCoord-G1 \
  --motion-warmstart "$init_ckpt" \
  --robust-base-config "$experiment_dir/design.json" \
  --robot-xml /home/jeir/cyw/SuperMimic_ws/g1_backpack_mjlab/xmls/g1.xml \
  --motion-file "$motion_data" \
  --device cuda:0 \
  --num-envs 4096 \
  --env.seed 61 \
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
  --runner.wm-only True \
  --runner.motion-adam True \
  --runner.replay-ratio 16 \
  --runner.buffer-size 1000 \
  --runner.max-iterations 1000 \
  --runner.log-interval 10 \
  --runner.save-interval 500 \
  --runner.run-name motion-084000-stiff-robust-step1-wm \
  --runner.wm.lr 0.0002 \
  --runner.wm.num-batches 10 \
  --runner.wm.batch-size 2048 \
  --runner.wm.horizon 8 \
  "$@" \
  2>&1 | tee -a "$experiment_dir/train_step1_wm.log"
