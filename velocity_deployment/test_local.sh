#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd -P)
cd "$root"
py="$root/../G1_work/.venv/Supermimic/bin/python"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$(dirname "$root")${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p logs
scratch=$(mktemp -d "$root/logs/test.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch" XDG_CACHE_HOME="$scratch" MPLCONFIGDIR="$scratch/matplotlib"
if ! "$py" -B -c 'import onnxruntime' 2>/dev/null; then
    # 本地训练环境与现存的 ONNX Runtime 扩展共用 Python 二进制接口。
    suffix=$("$py" -B -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
    libraries=("$HOME"/.cache/uv/archive-v0/*/onnxruntime/capi/onnxruntime_pybind11_state"$suffix")
    [[ -f "${libraries[0]}" ]] || { echo '请在 PYTHONPATH 中指定本机已有的 onnxruntime 包目录' >&2; exit 1; }
    export PYTHONPATH="$PYTHONPATH:${libraries[0]%/onnxruntime/capi/*}"
fi
"$py" -B -m unittest discover -s tests -v "$@"
