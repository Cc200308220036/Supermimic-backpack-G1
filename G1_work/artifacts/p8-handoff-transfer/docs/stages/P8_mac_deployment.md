# P8 Mac 原生闭环部署

**P8 名义部署通过。** Mac M1 Pro 使用原生 MuJoCo 4.0.1、ONNX Runtime CPU 和 P7 最终包，从第 0 帧初始化浮动基座、29 关节位姿和速度。随后 50 Hz Actor 只写位置执行器目标，每次执行四个 5 ms 物理步。每段结束独立重置。策略输入包含实测陀螺仪、投影重力、关节位置和速度及上一动作，按首样本填充十帧。末尾的终止与跟踪指标沿用锁定协议。 [部署入口](../../deploy/run_motion.py)

| 名义条件 | 完成数 | 首段行走 | 首段骨盆均差 | 首段关节 MAE |
| --- | ---: | ---: | ---: | ---: |
| Mac 首段独立运行 | 1/1 | 391 步，7.82 秒 | 0.05623 m | 0.08755 rad |
| Mac 全量运行 | 训练 37/37、验证 11/11 | 391 步，7.82 秒 | 0.05623 m | 0.08755 rad |

用 5090 的十组闭环状态复算 Mac 观测和目标，最大差分别为 `1.79e-7` 和 `2.38e-7`。首段两端骨盆轨迹在起点一致，0.02 秒相差约 `1.06e-8 m`，2 秒相差 0.0042 m，7.82 秒相差 0.0220 m。Mac 首段左右足平均触地滑动 0.1005、0.0919 m/s，没有背包接触。全量按正式规则完成，非首段最大骨盆平均位置误差为 0.594 m，出现在 `turn_walk_360_R_001__A238`。

首段全量运行控制计算 P95 为 1.486 ms，其中 ONNX 推理 P95 为 0.944 ms。按 episode 分组的控制计算 P95 最大为 1.727 ms。全量共 12,135 步，有一次控制计算超过 20 ms，发生在 `turn_walk_270_R_003__A235` 的 27.10 ms 步。首段独立运行无超时。该计时包含策略输入、物理、状态读回和历史更新，逐段汇总及离线渲染另计。

Mac 的 `artifacts/p8-backpack-20261125-aligned-full/` 包含分组报告、逐段 JSON/CSV、异常索引和首段闭环录像。视频左侧为 CPU 物理状态，右侧为独立参考；相机参数与 5090 同片段的录像一致。画面采用固定 25 FPS，由本机 CGL 渲染和 AVFoundation 生成 MP4。图形会话用于录像，批评测可无图形运行。

从 Mac G1_work 使用已安装的 `g1_super` 解释器，输出目录使用新路径。

```bash
P=/Users/cyw/miniconda3/envs/g1_super/bin/python
"$P" -B -m deploy.run_motion artifacts/p7-backpack-iter-002048-aligned \
  artifacts/p8-backpack-recheck-pilot --scope pilot
"$P" -B -m deploy.run_motion artifacts/p7-backpack-iter-002048-aligned \
  artifacts/p8-backpack-recheck-full --scope full --video
```
