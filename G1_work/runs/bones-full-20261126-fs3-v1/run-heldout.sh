#!/usr/bin/env bash
set -euo pipefail
cd /home/jeir/cyw/SuperMimic_ws/G1_work
r=${FS3_RUN:-runs/bones-full-20261126-fs3-v1}
p="$PWD/.venv/Supermimic/bin/python"
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$p" -B -m evaluation.fs3_results select "$r"
selected=$("$p" -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"])' "$r/selection.json")
p5=runs/p5-multi-refine-20261125/checkpoints/iter-002048
"$p" -B -m training.fs2_measure --observe-system-paging "$r" selected-reload "$p" -B -u -m training.fs2_capacity reload "$r/selected-reload" --initialize-from "$selected" --cache "$r/cache"
(
    for suite in test test-buttons; do
        for seed in 42 43; do
            name="heldout-$suite-$seed"
            "$p" -B -m training.fs2_measure --observe-system-paging "$r" "$name" "$p" -B -u -m evaluation.fs3_evaluate "$r/eval-test/$suite-$seed" "$suite" "$seed" --cache "$r/cache" "$p5" "$selected"
        done
    done
) &
test_pid=$!
(
    for seed in 42 43; do
        "$p" -B -m training.fs2_measure --observe-system-paging "$r" "exact-old-$seed" "$p" -B -u -m evaluation.fs3_evaluate "$r/eval-exact/old-$seed" old "$seed" --serial --cache "$r/cache" "$selected"
    done
) &
exact_pid=$!
test_status=0
exact_status=0
wait "$test_pid" || test_status=$?
wait "$exact_pid" || exact_status=$?
if (( test_status != 0 || exact_status != 0 )); then
    exit 1
fi
"$p" -B -m evaluation.fs3_results acceptance "$r"
