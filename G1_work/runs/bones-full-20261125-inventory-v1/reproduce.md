# FS0 本机复跑

在 `G1_work` 以新运行目录复跑。此入口顺序读取压缩归档一次，保留成员索引，复用本地 P3/P9 校准原件。配置版本来自 `configs/data/bones_seed_fs0_v1.json` 与 `configs/eval/bones_seed_fs0_v1.json`。克隆复跑时保留这两份配置、既有资料以及 FS0 实测文档。

```zsh
set -e
setopt pipefail
cd /home/jeir/cyw/SuperMimic_ws/G1_work
p=.venv/Supermimic/bin/python
revision=2f59b2077b9da34dd4e43618e705c7cb962c9a66
raw=data/raw/bones_seed/$revision
r="runs/bones-full-20261125-inventory-v1-repeat-$(TZ=Asia/Shanghai date +%H%M%S)"
"$p" -B -m data_tools.fs0_inventory scan "$raw/g1.tar.gz" "$r"
"$p" -B -m data_tools.fs0_report snapshot "$r"
env -u DISPLAY -u WAYLAND_DISPLAY CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 \
  "$p" -B -m data_tools.fs0_calibration "$r"
"$p" -B -m data_tools.fs0_inventory reconcile "$raw/metadata/seed_metadata_v004.csv" "$r" \
  --revision "$revision" --calibration "$r/calibration.json"
env -u DISPLAY -u WAYLAND_DISPLAY CUDA_VISIBLE_DEVICES='' \
  "$p" -B -m unittest discover -s tests -v 2>&1 | tee "$r/verification.log"
"$p" -B -m data_tools.fs0_report assemble "$r"
cp "$r"/../bones-full-20261125-inventory-v1/reproduce.md "$r/reproduce.md"
"$p" -B -m data_tools.fs0_report seal "$r"
"$p" -B -m data_tools.fs0_report verify "$r"
```

本轮 21:04:17（北京时间）启动扫描，进程退出码为 0。顺序扫描、对账、成功的小样校准、固定文件核对及成品索引重读分别耗时约 142.122、3.492、1.489、0.164、1.056 秒。资源快照采集于 21:13:42。运行时刻、资源和耗时随复跑变化。用 `data_tools.fs0_report verify` 复查当前目录的交付清单只读取交付品，无需再次读取官方归档。
