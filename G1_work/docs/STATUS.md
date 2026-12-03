# 背包 G1 工程当前状态

2026 年 12 月 3 日，原生 MuJoCo 键盘交互入口为 `deploy/play_velocity.sh`，当前加载 `runs/bones-seed-backpack-ground-2cm-32000/formal-motion-velocity-50000-retry/checkpoints/iter-049999/actor.pt`。该权重由 32,000 轮参考动作模型接续训练 18,000 轮，累计 **50,000 轮**，包含参考动作与速度两个编码器及共享关节动作解码器，训练样本比例为 `motion/velocity=0.5/0.5`。权重及配套数据保存在本地运行目录，Git 收录代码和说明。[当前权重、运行方法与实测结果](MUJOCO_VELOCITY_INTERACTIVE.md)

## 2026 年 11 月 26 日历史交接记录

更新于 2026 年 11 月 26 日。两端交接快照为 `p8-20261125-v1`。5090 负责 PyTorch 训练、Warp 评测与 ONNX 导出。Mac 负责工程开发、校验和原生 MuJoCo 闭环。 [快照清单](../configs/baseline/p8_file_manifest.json)

**当前开发主线** [BONES-SEED G1 全库筛选、全量训练与仿真部署](BONES_SEED_FULL_TRAIN_DEPLOY_PLAN.md)。**当前阶段为 FS3 部分完成。** 此前 FS2 在 RTX 5090 全载 53,545 段训练参考、20,835,401 个 50 Hz 帧，完成短程采样、更新和新进程重载。P10–P11 暂缓，现有部署为 P5 第 2048 轮。 [FS2 实测记录](stages/FS2_bones_seed_capacity.md)

当前 FS3 训练数据为 `50hz-full-v3`，含 53,553 段、20,840,345 个 50 Hz 帧。新版装载已复验，按键动作专题共 272 段，其中 8 段进入训练。 [新版数据](../data/processed/bones_seed/2f59b2077b9da34dd4e43618e705c7cb962c9a66/50hz-full-v3/release/report.json) · [按键动作清单](../data/processed/bones_seed/2f59b2077b9da34dd4e43618e705c7cb962c9a66/50hz-full-v3/release/button-actions.jsonl) · [全量训练包](../runs/bones-seed-button-actions-20261126-v1/prepared-train)

| 阶段 | 状态 | 验收依据 |
| --- | --- | --- |
| P0–P3 基线、环境、机器人和数据 | 已通过 | 固定 4.1 kg 背包，BONES-SEED 50 Hz，37 段训练、11 段分组验证 |
| P4 小规模训练 | 已通过 | 单段和多段更新及新进程重载；首段对照分别 0.74 秒、0.80 秒骨盆高度早停 |
| P5 第一版带包跟踪 | 已通过 | 修正首帧观测后，两次 5090 名义全量均为训练 37/37、验证 11/11；独立复跑首段 391 步、7.82 秒，骨盆均差 0.07315 m，关节 MAE 0.08691 rad |
| P6 批量物理评测 | 已通过 | 5090 运行批量评测、分组与逐段记录、异常索引、固定相机录像；seed 43 完成全部片段，首段骨盆均差 0.23506 m |
| P7 部署导出 | 已通过 | 90 个文件校验，十组真实输入的 Mac ONNX CPU 与 GPU PyTorch 最大动作差 `1.67e-6` |
| P8 Mac 名义闭环 | 已通过 | Mac 原生 MuJoCo 训练 37/37、验证 11/11；首段 391 步，骨盆均差 0.05623 m，关节 MAE 0.08755 rad |
| P9 动作集合与评测扩展 | 5090 与 Mac 已完成回归，整体验收未通过 | 扩至 59 段训练、22 段验证；两端长走 20.64 s，候选名义误差超限，不替换 P5。本文下方保留 5090 原交接记录 |
| FS0 官方 G1 归档盘点与协议锁定 | 已通过 | 142,220 段唯一匹配，8 段重采样校准完成，P3 源文件与 P5 第 2048 轮核对通过。v2 已登记筛选、人工复核、隔离和分组规则。 |
| FS1 全库转换、筛选与划分 | 已通过，可交接 FS2 | 36 块。合格 62,227 段、拒绝 16,568 段、隔离 63,425 段。三套划分整组隔离，独立测试和调参验证自然长走分别为 27 段和 20 段，覆盖达标。 [FS1 实测记录](stages/FS1_bones_seed_screening.md) |
| FS2 容量与加载 | 已通过，可交接 FS3 | 全量显存驻留，32,768 次物理转移，世界模型／Actor／Critic 各 57／57／1,140 次更新，独立重载和边界复验通过。 [FS2 实测记录](stages/FS2_bones_seed_capacity.md) |
| FS1 按钮与开关动作扩充 | `50hz-full-v3` 已发布 | 纳入站姿、走停按键、高中低位按钮和开关，共 31 种、272 段。训练／调参验证／独立测试分别为 8／92／172 段。 [发布记录](../data/processed/bones_seed/2f59b2077b9da34dd4e43618e705c7cb962c9a66/50hz-full-v3/release/report.json) |
| FS3 全量训练与候选评测 | FS3 部分完成 | 逐帧作业采到 20,840,345/20,840,345 个不同参考帧，本轮第 24576 轮独立重载通过。 [最新实测](stages/FS3_bones_seed_full_frames.md) · [前一轮](stages/FS3_bones_seed_full_training.md) |
| P10–P11 速度接口和真机准备 | 暂缓 | 方案保留；新主线的部署仅指 Mac 仿真 |

[阶段指引](G1_BACKPACK_TRAIN_DEPLOY_GUIDE.md) · [P3 数据](stages/P3_bones_dataset.md) · [P4 实测](stages/P4_training_smoke.md) · [P5 接手验收](stages/P5_mac_acceptance.md) · [P6 评测](stages/P6_physical_evaluation.md) · [P7 导出](stages/P7_motion_export.md) · [P8 Mac 闭环](stages/P8_mac_deployment.md) · [P9 记录](stages/P9_motion_expansion.md)

## 两端路径和固定依赖

| 项目 | 路径或版本 |
| --- | --- |
| Mac G1_work | `/Users/cyw/Desktop/HyperplaneX/Supermimic/G1_work` |
| 5090 SSH | `jeir@10.90.70.18`，22 |
| 5090 G1_work | `/home/jeir/cyw/SuperMimic_ws/G1_work` |
| 5090 解释器 | `.venv/Supermimic/bin/python` |
| Mac 解释器 | `/Users/cyw/miniconda3/envs/g1_super/bin/python` |
| SuperMimic | `5fb92297ab4fe3d86629d9f0c635334791bb0d5f`，Mac 为只读源码快照 |
| mjlab_research | `379c55e88b1dec73f93943e524a879b2ebbf45c5` |
| 机器人 | 两端 `g1_backpack_mjlab/xmls/g1.xml` 和同版本网格，29 关节，任务 `SuperMimic-GenCoord-G1-Backpack` |
| 控制 | GenCoord、proprio、10 帧历史、5 ms 物理步、20 ms 控制步 |

[控制契约](../configs/robot/g1_backpack_control_contract.json) · [数据清单](../configs/data/bones_seed_subset_manifest.json) · [P4 清单](../configs/baseline/p4_file_manifest.json) · [P5 清单](../configs/baseline/p5_file_manifest.json)

## 产物登记

训练权重、完整数据、缓存和完整评测轨迹位于 5090 的 `runs/`。入选权重基于从头训练的多段第 4096 轮，并在独立低学习率实验中细化。首帧修复前的证据和历史交接均已归档，当前结果使用修复后的评测入口。

| 产物 | 相对 G1_work 路径 |
| --- | --- |
| 5090 最佳入选 checkpoint | `runs/p5-multi-refine-20261125/checkpoints/iter-002048/` |
| 5090 单段 checkpoint | `runs/p5-single-20261125/checkpoints/iter-008192/` |
| 5090 从头训练多段 checkpoint | `runs/p5-multi-20261125-r3/checkpoints/iter-004096/`（入选的初始化来源），`iter-012288/`（训练末轮） |
| 5090 名义逐段报告和录像 | `runs/p5-multi-refine-20261125/evaluation-p6-aligned-20261125-seed-42-iter-002048-full/` 下 `report.json`、`episodes.csv`、`anomalies.json`、`walk_180_R_001__A084.mp4` |
| Mac 的 5090 名义资料副本 | `artifacts/p6-mac-acceptance/aligned/` 下采用同一个相对 `runs/` 路径 |
| 两端 ONNX 部署包 | `artifacts/p7-backpack-iter-002048-aligned/` |
| Mac 名义报告和录像 | `artifacts/p8-backpack-20261125-aligned-full/` 下 `report.json`、`episodes.csv`、`anomalies.json`、`walk_180_R_001__A084.mp4` |

名义结果覆盖四类基础动作。变化种子下首段骨盆误差超过 0.20 m；Mac 全量记录了一步 27.10 ms 的控制计算。后续扩大初始条件、动作版本和吞吐验证。真机验收单独安排。

## P9 产物与权重

当前部署权重沿用 `runs/p5-multi-refine-20261125/checkpoints/iter-002048`。P9 的两个候选保留在 `runs/p9-data-only-20261125/checkpoints/iter-001024` 和 `runs/p9-uniform-phase-20261125/checkpoints/iter-000512`，两者均完成两种种子的长参考。名义骨盆位置均差分别为 0.6134 m、0.6813 m，P9 规定值为 0.25 m。第二个候选在变化种子下为 0.2813 m，原权重为 0.4506 m。结果依赖启动抽样条件。

[P9 数据清单](../configs/data/bones_seed_p9_manifest.json) · [比较条件](../configs/eval/p9_acceptance.json) · [训练实测](../runs/p9-data-20261125/training-runs.json) · [候选成对比较](../runs/p9-data-20261125/selection.json) · [Mac 交接入口](../artifacts/p9-mac-handoff-20261125/README.md)
