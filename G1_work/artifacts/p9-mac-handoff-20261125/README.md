# P9 Mac 交接

`reference-p5/` 使用 5090 原第 2048 轮。`candidate-p9/` 使用首帧采样第 1024 轮，`candidate-uniform/` 使用均匀参考帧采样第 512 轮。两个候选均作为对照。每个目录独立携带 ONNX、场景、关节控制映射、81 段文件、文件清单、旧 48 段回归入口及 10 组 Warp 实测输入输出。`code/` 可从本包独立运行。

从 Mac 的 `G1_work` 拉取本目录。复制后使用 P8 已验证的 Mac Python 环境运行。

```bash
cd /Users/cyw/Desktop/HyperplaneX/Supermimic/G1_work
rsync -a jeir@10.90.70.18:/home/jeir/cyw/SuperMimic_ws/G1_work/artifacts/p9-mac-handoff-20261125/ \
  artifacts/p9-mac-handoff-20261125/
HANDOFF="$PWD/artifacts/p9-mac-handoff-20261125"
P=/Users/cyw/miniconda3/envs/g1_super/bin/python
cd "$HANDOFF/code"

for VARIANT in reference-p5 candidate-p9 candidate-uniform; do
  "$P" -B -m deploy.check_bundle "$HANDOFF/$VARIANT" \
    --report "$HANDOFF/mac-$VARIANT-parity.json"
  "$P" -B -m deploy.run_motion "$HANDOFF/$VARIANT" "$HANDOFF/mac-$VARIANT-regression" \
    --scope regression --video
  "$P" -B -m deploy.run_motion "$HANDOFF/$VARIANT" "$HANDOFF/mac-$VARIANT-expanded" \
    --scope full
  "$P" -B -m deploy.run_motion "$HANDOFF/$VARIANT" "$HANDOFF/mac-$VARIANT-long" \
    --scope walk_ff_loop_180_001__A022 --video
done
```

`regression` 在 10 s 时限下单独运行旧 48 段并输出旧版标准对应的 `p5_pass`。`full` 在 26 s 时限下运行全部 81 段。长参考单独保存定机位录像、轨迹和误差。三个包均使用各自导出时记录的 seed 42 物理参数，seed 43 的结果见 `reports/` 中的 5090 报告。`report.json` 包含实测完成数、首段误差及控制耗时 `p95`，`anomalies.json` 指向异常片段。记录 Mac 的同输入报告、三组闭环报告及录像，并与 5090 名义结果比较。

`reports/index.json` 给出每组 5090 完整轨迹的位置。`videos/` 收录长时参考走完、停步骨盆高度终止和转向骨盆倾斜终止。三个模型的 Linux 原生复核报告位于本目录的 `host-*-full.json`。Mac 实机回归待执行。
