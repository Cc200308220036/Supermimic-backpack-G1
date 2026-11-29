#!/usr/bin/env bash
set -euo pipefail
cd /home/jeir/cyw/SuperMimic_ws/G1_work
r=runs/bones-full-20261126-fs3-frame-v1
p="$PWD/.venv/Supermimic/bin/python"
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

measure() {
    local label=$1
    shift
    "$p" -B -m training.fs2_measure --observe-system-paging "$r" "$label" "$p" -B -u "$@"
}

await_file() {
    while [[ ! -s "$1" ]]; do
        if [[ -s "$r/measurements/formal.json" ]]; then
            "$p" -B -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["exit_code"] != 0)' "$r/measurements/formal.json" || exit 1
        fi
        sleep 10
    done
}

mid="$r/formal/checkpoints/iter-008192"
await_file "$mid/files.json"
for seed in 42 43; do
    measure "milestone-a022-$seed" -m evaluation.fs3_evaluate "$r/eval-milestone/a022-$seed" a022 "$seed" --cache "$r/cache" "$mid"
done
"$p" -B - <<'PY'
from pathlib import Path
from evaluation.fs3_frame_report import ankle_metrics
from training.p4_config import put_json
r=Path("runs/bones-full-20261126-fs3-frame-v1")
rows={str(s): ankle_metrics(r/"eval-milestone"/f"a022-{s}"/"formal-iter-008192/report.json") for s in (42,43)}
put_json(r/"milestone-ankles.json",rows)
PY

await_file "$r/formal/exposure-report.json"
final=$("$p" -B -c 'import sys; from pathlib import Path; print(max((Path(sys.argv[1])/"formal/checkpoints").glob("iter-*")))' "$r")
models=("$mid")
later=("$r/formal/checkpoints/iter-024576")
if [[ "$final" != "${later[0]}" ]]; then later+=("$final"); fi
models+=("${later[@]}")
for suite in tuning old a022; do
    for seed in 42 43; do
        targets=("${models[@]}")
        if [[ "$suite" == a022 ]]; then targets=("${later[@]}"); fi
        measure "tuning-$suite-$seed" -m evaluation.fs3_evaluate "$r/eval-tuning/$suite-$seed" "$suite" "$seed" --cache "$r/cache" "${targets[@]}"
    done
done

"$p" -B -m evaluation.fs3_frame_report select "$r"
selected=$("$p" -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"])' "$r/selection.json")
measure selected-reload -m training.fs2_capacity reload "$r/selected-reload" --initialize-from "$selected" --cache "$r/cache"
selected_models=("$selected")
if [[ "$PWD/$final" != "$selected" ]]; then selected_models+=("$final"); fi
(
    for seed in 42 43; do
        measure "heldout-$seed" -m evaluation.fs3_evaluate "$r/eval-test/test-$seed" test "$seed" --cache "$r/cache" "${selected_models[@]}"
    done
) &
test_pid=$!
(
    for seed in 42 43; do
        measure "exact-old-$seed" -m evaluation.fs3_evaluate "$r/eval-exact/old-$seed" old "$seed" --serial --cache "$r/cache" "$selected"
    done
) &
old_pid=$!
test_status=0
old_status=0
wait "$test_pid" || test_status=$?
wait "$old_pid" || old_status=$?
if (( test_status != 0 || old_status != 0 )); then exit 1; fi
"$p" -B -m evaluation.fs3_frame_report finalize "$r"
