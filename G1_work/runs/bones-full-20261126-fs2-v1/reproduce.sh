#!/usr/bin/env bash
set -euo pipefail

cd /home/jeir/cyw/SuperMimic_ws/G1_work
RUN_ID=${1:?请指定新的运行目录名}
[[ "$RUN_ID" =~ ^bones-full-[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]]
FS2="runs/$RUN_ID"
P=.venv/Supermimic/bin/python
mkdir "$FS2"
mkdir "$FS2/cache" "$FS2/tmp"
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMPDIR="$PWD/$FS2/tmp"
for directory in warp-cache inductor-cache triton-cache; do
    cp -a "runs/p9-data-only-20261125/$directory" "$FS2/cache/$directory"
done

nvidia-smi > "$FS2/host-gpu-start.txt"
free -b > "$FS2/host-memory-start.txt"
df -B1 . > "$FS2/host-disk-start.txt"
ps -eo pid,ppid,stat,rss,etime,comm --sort=-rss > "$FS2/host-processes-start.txt"
rg '^pswp' /proc/vmstat > "$FS2/host-swap-start.txt"

measure() {
    "$P" -B -m training.fs2_measure "$FS2" "$@"
}

measure lists "$P" -B -m data_tools.fs2_motions lists "$FS2/data"
measure reload-p5 "$P" -B -u -m training.fs2_capacity reload "$FS2/p5-reload" --cache "$FS2/cache"
"$P" -B -m data_tools.fs2_motions p9 "$FS2/data/p9"
measure pack-p9 "$P" -B -m data_tools.fs2_motions pack "$FS2/data/p9"
measure p9 "$P" -B -u -m training.fs2_capacity run "$FS2/p9-measured" --dataset "$FS2/data/p9" --cache "$FS2/cache"
for size in 1000 10000; do
    measure "pack-$size" "$P" -B -m data_tools.fs2_motions pack "$FS2/data/$size"
    measure "train-$size" "$P" -B -u -m training.fs2_capacity run "$FS2/$size" --dataset "$FS2/data/$size" --cache "$FS2/cache"
done
"$P" -B -m training.fs2_report project-full "$FS2"
measure pack-full "$P" -B -m data_tools.fs2_motions pack "$FS2/data/full"
measure train-full "$P" -B -u -m training.fs2_capacity run "$FS2/full" --dataset "$FS2/data/full" --cache "$FS2/cache"
measure pack-directed "$P" -B -m data_tools.fs2_motions pack "$FS2/data/directed"
measure reload-full-and-boundaries "$P" -B -u -m training.fs2_capacity reload "$FS2/reload-and-boundaries" \
    --initialize-from "$FS2/full/checkpoints/iter-000063" --directed-pack "$FS2/data/directed" --cache "$FS2/cache"
measure test-replay "$P" -B -m unittest discover -s tests -p 'test_p4_replay.py' -v
"$P" -B -m training.fs2_report tiers "$FS2"
