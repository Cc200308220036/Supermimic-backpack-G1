# P6 批量物理评测

**P6 名义评测通过。** Mac 开发的批量入口为每个 checkpoint 与 seed 启动独立进程，并按训练和验证分别汇总。5090 发布逐 episode JSON、CSV、异常索引、环境及重载证明和 25 FPS 固定相机录像。变化种子的结果独立记录并保留失败轨迹。 [批量入口](../../evaluation/evaluate_checkpoints.py)

| 条件 | 训练 | 验证 | 首段步数 / 骨盆位置均差 / 关节 MAE | 结果 |
| --- | ---: | ---: | --- | --- |
| 入选权重，名义 seed 42 | 37/37 | 11/11 | 391 / 0.08906 m / 0.08643 rad | 达到 P5 门槛 |
| 入选权重，名义 seed 42，独立复跑 | 37/37 | 11/11 | 391 / 0.07315 m / 0.08691 rad | 达到 P5 门槛 |
| 入选权重，变化 seed 43 | 37/37 | 11/11 | 391 / 0.23506 m / 0.09048 rad | 首段位置误差超过 0.20 m |
| 单段未训练权重，第 0 轮，seed 42，首段 | 0/1 | — | 42 / 0.19664 m / 0.27943 rad | 0.84 s 骨盆高度失败 |

两种启动物理设定的足底摩擦系数为 0.59378、0.82659，躯干质心与编码器偏置逐值写入 `environment.json`。两组 Warp 载荷主惯量为 `(0.04352632, 0.03173506, 0.01398399) kg·m²`，载荷均为约 4.100 kg。修正后的名义、变化种子全量的闭环物理吞吐分别为 2.48×、2.36× 实时，计算范围含策略、仿真和逐步采集，录像另执行。seed 43 运行期间与 P7 导出短时共用 GPU。PyTorch 分配与保留峰值分别约 116、138 MiB。Warp 控制台保留有限次求解线搜索警告。

旧评测起始观测缓存问题与修复见 P5 接手记录。旧批次 `evaluation-p6-mac-20261125-*` 和 `evaluation-p6-mac-control-20261125-*` 已归档。旧 seed 43 批次的 `walk_ff_stop_360_R_003__A175` 在 1.48 秒触发骨盆高度阈值，修正后的同种子全量批次完成了该片段。 [首帧复核](P5_mac_acceptance.md)

异常索引链接逐 episode 轨迹，报告失败时间、独立终止标记、首段位置或关节超限、背包接触、实际力矩饱和和关节软硬限制中的硬限位越界量。足部最小接触距离为已检测地面接触的有符号距离，滑动只在相邻两次采样均触地时统计。录像左侧为物理闭环，右侧为独立渲染的参考。两侧使用共同的固定相机，帧序列包含初始及终止状态。

证据保存在 5090 下列路径。Mac 已逐文件校验并同步小型报告、异常索引及录像至 `artifacts/p6-mac-acceptance/aligned/`，相对路径与下表相同。

| 条件 | 相对 G1_work 的证据目录 |
| --- | --- |
| 名义 | `runs/p5-multi-refine-20261125/evaluation-p6-aligned-20261125-seed-42-iter-002048-full/` |
| 名义独立复跑 | `runs/p5-multi-refine-20261125/evaluation-p6-aligned-repeat-20261125-seed-42-iter-002048-full/` |
| 变化种子 | `runs/p5-multi-refine-20261125/evaluation-p6-aligned-20261125-seed-43-iter-002048-full/` |
| 未训练权重对照 | `runs/p5-single-20261125/evaluation-p5-pilot-aligned-20261125-iter-000000-pilot/` |
| 运行索引 | `runs/evaluation-batch-p6-aligned-20261125/batch.json` 与 `runs/evaluation-batch-p5-pilot-aligned-20261125/batch.json` |

`artifacts/p6-mac-acceptance/aligned-audit.json` 从积分后的 `qpos` 与原始 50 Hz NPZ 复算两次名义全量、变化种子及单段对照的跟踪误差。复核了所有控制步的观测与物理 qpos、10×stride 5 目标索引、29 通道动作映射和终止前状态的分离。三个入选全量的模型固定输出最大差均为 0，进程 ID 各不相同。

从 5090 的 G1_work 执行，换用新的标签即可复跑。

```bash
P=.venv/Supermimic/bin/python
"$P" -B -m evaluation.evaluate_checkpoints \
  runs/p5-multi-refine-20261125/checkpoints/iter-002048 \
  --label p6-recheck --seed 42 --seed 43 --video-clip walk_180_R_001__A084
"$P" -B -m evaluation.evaluate_checkpoints \
  runs/p5-single-20261125/checkpoints/iter-000000 \
  --label p6-control-recheck --scope pilot --video-clip walk_180_R_001__A084
```
