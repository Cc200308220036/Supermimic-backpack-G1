#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd -P)
py=${VELOCITY_PYTHON:-"$(dirname "$root")/.conda/envs/supermimic-deploy/bin/python"}
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$root/logs/cache" TMPDIR="$root/logs/tmp"
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
export PYTHONPATH="$(dirname "$root")${PYTHONPATH:+:$PYTHONPATH}"
cd "$root"
entry="$(basename "$root").live"
active=false
for opt in "$@"; do
    case "$opt" in
        --check-remote|--offline|--list-models|--help|-h) exec "$py" -B -m "$entry" "$@" ;;
        --execute) active=true ;;
    esac
done
# 在切换性能状态前完整解析参数，包括互斥模式与取值范围。
"$py" -B -c 'import importlib, sys; importlib.import_module(sys.argv[1]).arguments(sys.argv[2:])' "$entry" "$@"
# 仅对速度部署使用的 5 个核锁频并切到 performance，不触碰其他模块。
if command -v jetson_clocks >/dev/null 2>&1; then
    sudo -n jetson_clocks >/dev/null 2>&1 || true
fi
for cpu in 3 4 5 8 13; do
    gov="/sys/devices/system/cpu/cpu${cpu}/cpufreq/scaling_governor"
    if [[ -f "$gov" && "$(cat "$gov")" != "performance" ]]; then
        echo performance | sudo -n tee "$gov" >/dev/null 2>&1 || true
    fi
done
"$py" -B preflight.py
if "$active"; then
    exec sudo -n prlimit --rtprio=32:32 -- setpriv --reuid=jeir --regid=jeir --init-groups \
        env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
        PYTHONPATH="$PYTHONPATH" XDG_CACHE_HOME="$XDG_CACHE_HOME" TMPDIR="$TMPDIR" \
        taskset -c 3-5,8,13 "$py" -B -m "$entry" "$@"
fi
exec taskset -c 3-5,8,13 "$py" -B -m "$entry" "$@"
