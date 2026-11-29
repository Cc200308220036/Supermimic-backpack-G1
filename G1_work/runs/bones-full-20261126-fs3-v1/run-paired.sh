#!/usr/bin/env bash
set -euo pipefail
cd /home/jeir/cyw/SuperMimic_ws/G1_work
r=${FS3_RUN:-runs/bones-full-20261126-fs3-v1}
p="$PWD/.venv/Supermimic/bin/python"
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for dataset in p9-paired v3-paired; do
    output=$dataset
    if [[ "$dataset" == v3-paired ]]; then output=v3-paired-repeat; fi
    "$p" -B -m training.fs2_measure --observe-system-paging "$r" "$output" "$p" -B -u -m training.fs2_capacity run "$r/$output" --dataset "$r/data/$dataset" --initialize-from runs/p5-multi-refine-20261125/checkpoints/iter-002048 --cache "$r/cache"
    "$p" -B -m training.fs3_collection "$r/$output" "$r/release-verification.json"
done
