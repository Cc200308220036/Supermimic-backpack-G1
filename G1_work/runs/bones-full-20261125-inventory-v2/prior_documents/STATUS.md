# 背包 G1 工程当前状态

更新于 2026 年 11 月 25 日。两端交接快照为 `p8-20261125-v1`。5090 负责 PyTorch 训练、Warp 评测与 ONNX 导出。Mac 负责工程开发、校验和原生 MuJoCo 闭环。 [快照清单](../configs/baseline/p8_file_manifest.json)

**当前开发主线** [BONES-SEED G1 全库筛选、全量训练与仿真部署](BONES_SEED_FULL_TRAIN_DEPLOY_PLAN.md)。5090 已完成 FS0 全归档对账、8 段校准和资源预算。任务中的元数据预期值与 P3 记录不同，部分筛选规则仍缺样本，FS0 未通过，FS1 暂不放行。P10–P11 暂缓，部署继续使用 P5 第 2048 轮。 [FS0 实测记录](stages/FS0_bones_seed_inventory.md)

| 阶段 | 状态 | 验收依据 |
| --- | --- | --- |
| P0–P3 基线、环境、机器人和数据 | 已通过 | 固定 4.1 kg 背包，BONES-SEED 50 Hz，37 段训练、11 段分组验证 |
| P4 小规模训练 | 已通过 | 单段和多段更新及新进程重载；首段对照分别 0.74 秒、0.80 秒骨盆高度早停 |
| P5 第一版带包跟踪 | 已通过 | 修正首帧观测后，两次 5090 名义全量均为训练 37/37、验证 11/11；独立复跑首段 391 步、7.82 秒，骨盆均差 0.07315 m，关节 MAE 0.08691 rad |
| P6 批量物理评测 | 已通过 | 5090 运行批量评测、分组与逐段记录、异常索引、固定相机录像；seed 43 完成全部片段，首段骨盆均差 0.23506 m |
| P7 部署导出 | 已通过 | 90 个文件校验，十组真实输入的 Mac ONNX CPU 与 GPU PyTorch 最大动作差 `1.67e-6` |
| P8 Mac 名义闭环 | 已通过 | Mac 原生 MuJoCo 训练 37/37、验证 11/11；首段 391 步，骨盆均差 0.05623 m，关节 MAE 0.08755 rad |
| P9 动作集合与评测扩展 | 5090 与 Mac 已完成回归，整体验收未通过 | 扩至 59 段训练、22 段验证；两端长走 20.64 s，候选名义误差超限，不替换 P5。本文下方保留 5090 原交接记录 |
| FS0 官方 G1 归档盘点与协议锁定 | 未通过，FS1 暂不放行 | 142,220 段唯一匹配。P3 源记录与 P5 第 2048 轮权重核对通过。任务中的元数据预期值冲突，跨来源近重复及两项几何自动规则待定。 |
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
