#!/usr/bin/env bash
set -euo pipefail
cd /home/jeir/cyw/SuperMimic_ws/G1_work
r=runs/bones-full-20261126-fs3-frame-v1
p="$PWD/.venv/Supermimic/bin/python"
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
while [[ ! -s "$r/results.json" ]]; do sleep 10; done
mapfile -t models < <("$p" -B -c 'from pathlib import Path; import json,sys; s=json.loads(Path(sys.argv[1]).read_text()); print(*dict.fromkeys([s["selected"],s["final"]]),sep="\n")' "$r/results.json")
for suite in tuning-buttons test-buttons; do
    for seed in 42 43; do
        "$p" -B -m training.fs2_measure --observe-system-paging "$r" "$suite-$seed" "$p" -B -u -m evaluation.fs3_evaluate "$r/eval-buttons/$suite-$seed" "$suite" "$seed" --cache "$r/cache" "${models[@]}"
    done
done
"$p" -B - <<'PY'
from pathlib import Path
from evaluation.fs3_frame_report import PREVIOUS, PRIOR_CANDIDATE, P5
from evaluation.fs3_results import button_summary, report_path, read
from training.p4_config import put_json
r=Path('runs/bones-full-20261126-fs3-frame-v1')
finished=read(r/'results.json')
sources={p: r/'eval-buttons' for p in map(Path,(finished['selected'],finished['final']))}
data={}
for model,base in sources.items():
 data[str(model)]={suite:{str(seed):button_summary(report_path(base,suite,seed,model)) for seed in (42,43)}
                   for suite in ('tuning-buttons','test-buttons')}
for model in (P5,PRIOR_CANDIDATE):
 tuning=PREVIOUS/'eval-validation'/('early' if model==P5 else 'later')
 data[str(model)]={suite:{str(seed):button_summary(report_path(base,suite,seed,model)) for seed in (42,43)}
                   for suite,base in (('tuning-buttons',tuning),('test-buttons',PREVIOUS/'eval-test'))}
put_json(r/'button-results.json',data)
PY
