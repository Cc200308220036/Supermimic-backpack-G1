# P7 Actor 导出与同输入校验

**P7 已通过。** 5090 从入选的 `p5-multi-refine-20261125/checkpoints/iter-002048` 重新构造并严格加载 Actor、世界模型、Critic 和归一化。发布 `artifacts/p7-backpack-iter-002048-aligned/`，Mac 已校验该包全部 90 个文件。 [导出入口](../../deploy/export_motion.py) · [Mac 校验入口](../../deploy/check_bundle.py)

部署包使用 `g1-backpack-motion-fp32-v1`。图包含 motion encoder、解码器及本体和目标归一化；只接收 float32 `history` `[1,10,93]` 和 `goal` `[1,640]`，输出 29 路原始关节动作。历史按从旧到新排列，目标为 10 帧关节位置和速度后拼接 10 帧相对骨盆旋转。每个窗口步距为五个控制帧，片段末尾夹紧。部署包附独立参考文件、原生 XML 场景、网格、控制映射、实际 Warp 启动参数及终止阈值。XML 重新编译后恢复完整精度的惯量、关节、接触及位置执行器参数。

对照输入来自修正首帧观测后的实际 5090 闭环，取控制帧 0、1、5、10、25、50、100、200、300、390。Mac CPUExecutionProvider 对 GPU PyTorch 的最大动作绝对差为 `1.67e-6`，P95 为 `8.34e-7`。对服务器 CPU PyTorch 的最大动作差为 `1.43e-6`。验收容差 `atol=3e-5`、`rtol=1e-4`。Mac 同时按 29 关节逐项核对了编译后的 qpos、qvel、位置执行器索引和传动目标。结果在 `artifacts/p7-mac-parity-iter-002048-aligned.json`。

在 5090 的 G1_work 导出至一个新的产物目录。

```bash
.venv/Supermimic/bin/python -B -m deploy.export_motion \
  runs/p5-multi-refine-20261125/checkpoints/iter-002048 \
  artifacts/p7-backpack-iter-002048-recheck
```

将完整部署包复制到 Mac 后，从 Mac 的 G1_work 执行。

```bash
/Users/cyw/miniconda3/envs/g1_super/bin/python -B -m deploy.check_bundle \
  artifacts/p7-backpack-iter-002048-aligned
```
