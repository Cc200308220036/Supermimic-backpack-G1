#!/usr/bin/env bash
set -euo pipefail
cd /home/jeir/cyw/SuperMimic_ws/G1_work
r=${FS3_RUN:-runs/bones-full-20261126-fs3-v1}
p="$PWD/.venv/Supermimic/bin/python"
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
phase=${1:?请输入评测批次}
case "$phase" in
    early)
        models=(
            runs/p5-multi-refine-20261125/checkpoints/iter-002048
            runs/p9-data-only-20261125/checkpoints/iter-001024
            runs/p9-uniform-phase-20261125/checkpoints/iter-000512
            "$r/formal/checkpoints/iter-002048"
        )
        ;;
    later)
        : "${2:?请输入正式作业最终快照}"
        models=("$r/formal/checkpoints/iter-008192" "$2")
        ;;
    *) exit 2 ;;
esac
for suite in tuning old a022 tuning-buttons; do
    for seed in 42 43; do
        name="validation-$phase-$suite-$seed"
        "$p" -B -m training.fs2_measure --observe-system-paging "$r" "$name" "$p" -B -u -m evaluation.fs3_evaluate "$r/eval-validation/$phase/$suite-$seed" "$suite" "$seed" --cache "$r/cache" "${models[@]}"
    done
done
