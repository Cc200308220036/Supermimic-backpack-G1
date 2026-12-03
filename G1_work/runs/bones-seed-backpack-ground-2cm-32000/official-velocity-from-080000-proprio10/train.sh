#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
experiment=$PWD
run=$(dirname -- "$experiment")
workspace=$(cd ../../../.. && pwd)
distillation="$run/official-velocity-distillation"
checkpoint="$distillation/logs/SuperMimic-GenCoord-G1/2026-12-01_12-00-18/checkpoints/step-080000"

group=${1:-continuous-reference}
rounds=100000
run_name="backpack-proprio10-velocity-from-080000-$group"
gait_options=()
case "$#:$group" in
  0:continuous-reference|1:continuous-reference)
    source_dir="$workspace/official-upstream/supermimic/src"
    ;;
  1:short-window)
    cd -- "$experiment/short-window"
    source_dir="$PWD/src"
    ;;
  1:gait-control|1:gait-pose)
    source_dir="$workspace/official-upstream/supermimic/src"
    checkpoint="$experiment/logs/SuperMimic-GenCoord-G1/2026-12-01_23-16-21/checkpoints/step-065000"
    rounds=10000
    weight=0
    if [[ "$group" == gait-pose ]]; then weight=0.2; fi
    gait_options=(--velocity-gait-targets "$experiment/gait-comparison/gait-targets.json" --runner.velocity-gait-weight "$weight")
    run_name="backpack-proprio10-from-080000-plus-065000-$group"
    mkdir -p -- "$experiment/gait-comparison/$group"
    cd -- "$experiment/gait-comparison/$group"
    ;;
  1:navigation-control|1:navigation-matched)
    source_dir="$workspace/official-upstream/supermimic/src"
    checkpoint="$experiment/logs/SuperMimic-GenCoord-G1/2026-12-01_23-16-21/checkpoints/step-065000"
    rounds=10000
    gait_options=(--runner.navigation-commands True)
    if [[ "$group" == navigation-matched ]]; then
      gait_options+=(--runner.external-motion-manifest "$run/data/motions.jsonl"
        --runner.external-motion-holdout "$experiment/gait-comparison/gait-targets.json")
    fi
    run_name="backpack-proprio10-from-065000-$group"
    mkdir -p -- "$experiment/navigation-comparison/$group"
    cd -- "$experiment/navigation-comparison/$group"
    ;;
  *)
    echo "用法: bash train.sh [continuous-reference|short-window|gait-control|gait-pose|navigation-control|navigation-matched]" >&2
    exit 2
    ;;
esac

export PYTHONPATH="$source_dir:$workspace/official-upstream/mjlab_research/src"
export WANDB_MODE=offline
export MUJOCO_GL=egl

exec "$workspace/G1_work/.venv/Supermimic/bin/python" -u -m supermimic.scripts.train SuperMimic-GenCoord-G1 \
  --robot-xml "$workspace/g1_backpack_mjlab/xmls/g1.xml" \
  --motion-file "$distillation/packed" --velocity-reference-index "$experiment/velocity-reference.jsonl" \
  --initialize-from "$checkpoint" \
  --device cuda:0 --num-envs 4096 --env.seed 42 \
  --env.sim.mujoco.timestep 0.005 --env.decimation 4 \
  --env.sim.mujoco.iterations 30 --env.sim.mujoco.ls-iterations 50 \
  --env.commands.motion.sampling-bin-seconds 1.0 --runner.sampling-mode return \
  --runner.actor-obs proprio --runner.history-length 10 \
  --runner.velocity-history-backward-batch-size 1024 \
  --runner.slot-mix.motion 0.5 --runner.slot-mix.velocity 0.5 --runner.latent-bc-weight 0.1 \
  --runner.wm.lr 0.0002 --runner.wm.num-batches 10 --runner.wm.batch-size 2048 --runner.wm.horizon 8 \
  --runner.policy.lr 0.0002 --runner.policy.batch-size 4096 --runner.policy.horizon 32 --runner.replay-ratio 16 \
  --runner.max-iterations "$rounds" --runner.save-interval 5000 \
  "${gait_options[@]}" --runner.run-name "$run_name"
