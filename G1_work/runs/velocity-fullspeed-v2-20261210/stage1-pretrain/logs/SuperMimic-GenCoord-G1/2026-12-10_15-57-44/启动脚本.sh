#!/usr/bin/env bash
set -euo pipefail
experiment_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$experiment_dir"
export SUPERMIMIC_STAGE_SCRIPT="$experiment_dir/start.sh"
export PYTHONPATH=/home/jeir/cyw/SuperMimic_ws/official-upstream/supermimic/src:/home/jeir/cyw/SuperMimic_ws/official-upstream/mjlab_research/src
export WANDB_MODE=offline
export MUJOCO_GL=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

data_dir=/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-fullspeed-v2-20261210/data/motions

test -f "$data_dir/packed/motion_ends.npy"
test -f "$data_dir/packed/motion_names.json"

/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -u -m supermimic.scripts.train SuperMimic-GenCoord-G1 \
  --robot-xml /home/jeir/cyw/SuperMimic_ws/g1_backpack_mjlab/xmls/g1.xml \
  --motion-file "$data_dir/packed" \
  --device cuda:0 \
  --num-envs 4096 \
  --env.seed 42 \
  --env.sim.mujoco.timestep 0.005 \
  --env.decimation 4 \
  --env.sim.mujoco.iterations 30 \
  --env.sim.mujoco.ls-iterations 50 \
  --env.commands.motion.sampling-bin-seconds 1 \
  --runner.sampling-mode return \
  --runner.actor-obs proprio \
  --runner.history-length 10 \
  --runner.slot-mix.motion 0.5 \
  --runner.slot-mix.velocity 0.5 \
  --runner.velocity-distillation True \
  --runner.latent-bc-weight 0.0 \
  --runner.arm-weight 0.25 \
  --runner.replay-ratio 16 \
  --runner.buffer-size 1000 \
  --runner.max-iterations 100000 \
  --runner.save-interval 5000 \
  --runner.run-name backpack-fullspeed-v2-stage1-pretrain \
  --runner.policy.lr 0.0002 \
  --runner.policy.num-batches 1 \
  --runner.policy.batch-size 4096 \
  --runner.policy.horizon 32 \
  --runner.policy.gamma 0.99 \
  --runner.policy.lam 0.95 \
  --runner.policy.beta2 0.95 \
  --runner.policy.grad-clip-value 0.1 \
  --runner.wm.lr 0.0002 \
  --runner.wm.num-batches 10 \
  --runner.wm.batch-size 2048 \
  --runner.wm.horizon 8 \
  "$@" \
  2>&1 | tee -a "$experiment_dir/train.log"
