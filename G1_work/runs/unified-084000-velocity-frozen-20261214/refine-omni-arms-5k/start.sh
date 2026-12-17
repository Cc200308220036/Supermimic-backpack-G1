#!/usr/bin/env bash
set -euo pipefail

experiment_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$experiment_dir"

default_parent="/home/jeir/cyw/SuperMimic_ws/G1_work/runs/unified-084000-velocity-frozen-20261214/refine-toe-in-5k/logs/SuperMimic-GenCoord-G1/2026-12-15_09-56-19/checkpoints/step-001000"
parent_ckpt="${1:-$default_parent}"
if [[ $# -ge 1 ]]; then
  shift
fi
parent_ckpt="$(realpath "$parent_ckpt")"

export SUPERMIMIC_STAGE_SCRIPT="$experiment_dir/start.sh"
export PYTHONPATH=/home/jeir/cyw/SuperMimic_ws/official-upstream/supermimic/src:/home/jeir/cyw/SuperMimic_ws/official-upstream/mjlab_research/src
export WANDB_MODE=offline
export MUJOCO_GL=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

data_dir=/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-fullspeed-v2-20261210/data/motions

test -f "$parent_ckpt/actor.pt"
test -f "$parent_ckpt/critic.pt"
test -f "$parent_ckpt/velocity_critic.pt"
test -f "$parent_ckpt/world_model.pt"
test -f "$parent_ckpt/metadata.json"
test -f "$experiment_dir/omni_teacher_pool.json"
test -f "$data_dir/packed/motion_ends.npy"
test -f "$data_dir/velocity-reference.jsonl"
test -f "$data_dir/external-motion-manifest.jsonl"
test -f "$data_dir/selection.json"

/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -u -m supermimic.scripts.train SuperMimic-GenCoord-G1 \
  --initialize-from "$parent_ckpt" \
  --robot-xml /home/jeir/cyw/SuperMimic_ws/g1_backpack_mjlab/xmls/g1.xml \
  --motion-file "$data_dir/packed" \
  --velocity-reference-index "$data_dir/velocity-reference.jsonl" \
  --device cuda:0 \
  --num-envs 4096 \
  --env.seed 50 \
  --env.sim.mujoco.timestep 0.005 \
  --env.decimation 4 \
  --env.sim.mujoco.iterations 30 \
  --env.sim.mujoco.ls-iterations 50 \
  --env.commands.motion.sampling-bin-seconds 1 \
  --runner.sampling-mode return \
  --runner.actor-obs proprio \
  --runner.history-length 10 \
  --runner.velocity-history-backward-batch-size 1024 \
  --runner.slot-mix.motion 0.5 \
  --runner.slot-mix.velocity 0.5 \
  --runner.latent-bc-weight 0.15 \
  --runner.arm-weight 0.85 \
  --runner.support-pose-weight 0.35 \
  --runner.pelvis-foot-weight 0.20 \
  --runner.upper-body-pose-weight 0.65 \
  --runner.full-body-weight 0.15 \
  --runner.navigation-commands True \
  --runner.mixed-navigation True \
  --runner.external-motion-manifest "$data_dir/external-motion-manifest.jsonl" \
  --runner.external-motion-holdout /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-seed-backpack-ground-2cm-32000/official-velocity-from-080000-proprio10/gait-comparison/gait-targets.json \
  --runner.expanded-design "$experiment_dir/run-design.json" \
  --runner.expanded-phase direction \
  --runner.standing-pose /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-seed-backpack-ground-2cm-32000/evaluation/static-hold/reference.npz \
  --runner.velocity-encoder-only True \
  --runner.replay-ratio 16 \
  --runner.buffer-size 1000 \
  --runner.max-iterations 5000 \
  --runner.save-interval 1000 \
  --runner.run-name unified-084000-velocity-frozen-omni-arms-5k \
  --runner.policy.lr 0.00005 \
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
  --navigation-schedule-steps 5000 \
  "$@" \
  2>&1 | tee -a "$experiment_dir/train.log"
