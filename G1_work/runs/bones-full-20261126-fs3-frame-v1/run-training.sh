#!/usr/bin/env bash
set -euo pipefail
cd /home/jeir/cyw/SuperMimic_ws/G1_work
r=runs/bones-full-20261126-fs3-frame-v1
p="$PWD/.venv/Supermimic/bin/python"
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
label=${1:?请填写 pilot 或 formal}
[[ "$label" == pilot || "$label" == formal ]]
checkpoint=runs/bones-full-20261126-fs3-v1/formal/checkpoints/iter-008192
"$p" -B -m training.fs2_measure --observe-system-paging "$r" "$label" "$p" -B -u -m training.fs2_capacity run "$r/$label" --dataset "$r/data/$label" --initialize-from "$checkpoint" --cache "$r/cache"
"$p" -B -m training.fs3_collection "$r/$label" "$r/release-verification.json"
