#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
stage=$PWD
experiment=$(dirname -- "$stage")
run=$(dirname -- "$experiment")
workspace=$(cd "$run/../../.." && pwd)
pack="$run/official-velocity-distillation/packed"
parent="$experiment/navigation-comparison/navigation-matched/logs/SuperMimic-GenCoord-G1/2026-12-02_23-01-11/checkpoints/step-010000"

export PYTHONPATH="$workspace/official-upstream/supermimic/src:$workspace/official-upstream/mjlab_research/src"
export MUJOCO_GL=egl WANDB_MODE=offline
export SUPERMIMIC_STAGE_SCRIPT="$stage/train.sh"
exec "$workspace/G1_work/.venv/Supermimic/bin/python" -u -m supermimic.scripts.train SuperMimic-GenCoord-G1 \
  --initialize-from "$parent" --runner.parent-training-record "$stage/上游训练记录.json" \
  --robot-xml "$workspace/g1_backpack_mjlab/xmls/g1.xml" --motion-file "$pack" \
  --velocity-reference-index "$experiment/velocity-reference.jsonl" \
  --device cuda:0 --num-envs 4096 --env.seed 42 \
  --env.sim.mujoco.timestep 0.005 --env.decimation 4 \
  --env.sim.mujoco.iterations 30 --env.sim.mujoco.ls-iterations 50 \
  --env.commands.motion.sampling-bin-seconds 1.0 --runner.sampling-mode return \
  --runner.actor-obs proprio --runner.history-length 10 \
  --runner.velocity-history-backward-batch-size 1024 \
  --runner.slot-mix.motion 0.5 --runner.slot-mix.velocity 0.5 --runner.latent-bc-weight 0.1 \
  --runner.navigation-commands True --runner.mixed-navigation True \
  --runner.external-motion-manifest "$run/data/motions.jsonl" \
  --runner.external-motion-holdout "$experiment/gait-comparison/gait-targets.json" \
  --runner.wm.lr 0.0002 --runner.wm.num-batches 10 --runner.wm.batch-size 2048 --runner.wm.horizon 8 \
  --runner.policy.lr 0.0002 --runner.policy.batch-size 4096 --runner.policy.horizon 32 --runner.replay-ratio 16 \
  --runner.max-iterations 50000 --runner.save-interval 5000 --runner.run-name backpack-navigation-mixed-50000
