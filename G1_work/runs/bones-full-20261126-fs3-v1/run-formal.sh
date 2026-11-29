#!/usr/bin/env bash
set -euo pipefail
cd /home/jeir/cyw/SuperMimic_ws/G1_work
r=${FS3_RUN:-runs/bones-full-20261126-fs3-v1}
p="$PWD/.venv/Supermimic/bin/python"
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$p" -B -m training.fs3_budget "$r"
"$p" -B -m training.fs2_measure --observe-system-paging "$r" formal "$p" -B -u -m training.fs2_capacity run "$r/formal" --dataset "$r/data/formal" --initialize-from runs/p5-multi-refine-20261125/checkpoints/iter-002048 --cache "$r/cache"
"$p" -B -m training.fs3_collection "$r/formal" "$r/release-verification.json"
