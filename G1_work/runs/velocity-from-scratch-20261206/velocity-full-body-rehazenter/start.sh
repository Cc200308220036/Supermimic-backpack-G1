#!/usr/bin/env bash
set -euo pipefail
data_dir=/home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-from-scratch-20261206/velocity-full-body-rehazenter
run_dir="$data_dir"
run_name=backpack-velocity-full-body-rehazenter
pose_args=()
if [[ ${1:-} == --pelvis-foot ]]; then
  shift
  run_dir="${data_dir}-pelvis-foot"
  run_name="${run_name}-pelvis-foot"
  pose_args=(--runner.pelvis-foot-weight 0.20)
fi
mkdir -p "$run_dir"
cd "$run_dir"
export PYTHONPATH=/home/jeir/cyw/SuperMimic_ws/official-upstream/supermimic/src:/home/jeir/cyw/SuperMimic_ws/official-upstream/mjlab_research/src
export MUJOCO_GL=egl WANDB_MODE=offline OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export SUPERMIMIC_STAGE_SCRIPT="$data_dir/start.sh"
test -f /home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-from-scratch-20261206/pretrain/logs/SuperMimic-GenCoord-G1/2026-12-06_14-30-05/checkpoints/step-100000/actor.pt
test -f "$data_dir/motions/packed/motion_ends.npy"

/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -u -m supermimic.scripts.train SuperMimic-GenCoord-G1 \
  --initialize-from /home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-from-scratch-20261206/pretrain/logs/SuperMimic-GenCoord-G1/2026-12-06_14-30-05/checkpoints/step-100000 \
  --robot-xml /home/jeir/cyw/SuperMimic_ws/g1_backpack_mjlab/xmls/g1.xml \
  --motion-file "$data_dir/motions/packed" \
  --velocity-reference-index "$data_dir/motions/velocity-reference.jsonl" \
  --device cuda:0 \
  --num-envs 4096 \
  --env.seed 44 \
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
  --runner.arm-weight 0.25 \
  --runner.support-pose-weight 0.35 \
  --runner.full-body-weight 0.15 \
  --runner.navigation-commands True \
  --runner.mixed-navigation True \
  --runner.external-motion-manifest "$data_dir/motions/external-motion-manifest.jsonl" \
  --runner.external-motion-holdout /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-seed-backpack-ground-2cm-32000/official-velocity-from-080000-proprio10/gait-comparison/gait-targets.json \
  --runner.expanded-design "$data_dir/run-design.json" \
  --runner.expanded-phase direction \
  --runner.standing-pose /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-seed-backpack-ground-2cm-32000/evaluation/static-hold/reference.npz \
  --runner.train-shared-decoder True \
  --runner.replay-ratio 16 \
  --runner.buffer-size 1000 \
  --runner.max-iterations 30000 \
  --runner.save-interval 2500 \
  --runner.run-name "$run_name" \
  --runner.policy.lr 0.0001 \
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
  "${pose_args[@]}" "$@" \
  2>&1 | tee -a "$PWD/train.log"
