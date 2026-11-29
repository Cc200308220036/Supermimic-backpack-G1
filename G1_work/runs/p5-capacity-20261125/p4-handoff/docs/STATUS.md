# 背包 G1 工程当前状态

更新日期为 2026 年 11 月 25 日。当前快照为 `p4-20261125-v1`。

阶段定义见 [训练部署指引](G1_BACKPACK_TRAIN_DEPLOY_GUIDE.md)，本轮验收见 [P4 小规模训练记录](stages/P4_training_smoke.md)，参考准备见 [P3 BONES 数据记录](stages/P3_bones_dataset.md)，背包场景见 [P2 背包任务记录](stages/P2_backpack_task.md)。

## 已完成

- SSH、远端工作空间与开发目录建立。
- 两个官方仓库克隆，commit 固定登记，远端工作树干净。
- 背包资产同步，40 个文件、28027238 字节，两端路径/大小/SHA256 一致。
- Mac SuperMimic 快照的 58 个文件与远端官方源码一致。
- Mac 已有 `/Users/cyw/Desktop/HyperplaneX/mjlab_research`，与远端配套仓库 commit 一致且两端工作树干净；此前未发现该位置，现已更正路径。
- Mac `g1_super` Python/依赖、机器人关节/质量/惯量和两端路径已登记。
- `G1_work` 的文档、路径模板、基线配置和排除规则已同步到 5090，以文件清单校验，P0 通过。
- 5090 的 uv 环境 `Supermimic` 已用 CPython 3.13.18 和 SuperMimic 的 lockfile 建立。已验证 CUDA 张量、Warp 接触与复位、真实 Runner 的编译/反向与 CUDA Graph、W&B 离线日志及 checkpoint 本地重读。
- 背包任务 `SuperMimic-GenCoord-G1-Backpack` 已注册。5090 验证了 4.1 kg 有效载荷、29 个关节动作方向、双足落地和手臂与背包接触。
- 已下载并校验固定 revision 的 BONES-SEED G1 包及 v004 元数据。正式子集为 48 段 50 Hz 参考，37 段训练、11 段验证。

- 本机 RTX 5090 已完成 P4。单段采样 264 次、多段采样 4160 次，分别完成 26、58 轮学习更新。两份最终权重均在新进程严格重载，并验证了物理回放和片段末端。 [P4 实测](stages/P4_training_smoke.md)

## 版本与路径

| 项目 | 基线 |
| --- | --- |
| SSH | `jeir@10.90.70.18`，22 |
| Linux 根目录 | `/home/jeir/cyw/SuperMimic_ws` |
| Mac G1_work | `/Users/cyw/Desktop/HyperplaneX/Supermimic/G1_work` |
| Linux G1_work | `/home/jeir/cyw/SuperMimic_ws/G1_work` |
| SuperMimic commit | `5fb92297ab4fe3d86629d9f0c635334791bb0d5f` |
| mjlab_research commit | `379c55e88b1dec73f93943e524a879b2ebbf45c5` |
| Linux 训练解释器 | `/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python` |
| G1_work 版本方式 | 文件清单 `configs/baseline/p4_file_manifest.json`，历史清单另存 |
| 同步方式 | rsync 双向交换本轮文件，逐项核对 SHA256；同步前先检查两端修改 |

## 阶段状态

| 阶段 | 状态 | 后续工作 |
| --- | --- | --- |
| P0 基线 | 已通过 | 保持代码、配置、文档与版本记录同步 |
| P1 5090 训练环境 | 已通过 | 在 `Supermimic` 环境复用固定版本和验收入口 |
| P2 背包任务 | 已通过 | 复用 5 ms 物理步、20 ms 策略周期和运行时控制清单 |
| P3 BONES 子集 | 已通过 | 使用 50 Hz 子集清单和分组验证资料 |
| P4 小规模训练检查 | 已通过 | 本机保留两组运行、初始和更新后权重、重载与物理回放 |
| P5 第一版动作跟踪 | 未开始，下一阶段 | 先固定评测协议，再按 P5 计划训练 |
| P6–P8 评测与部署 | 未开始 | 按前置条件推进 |
| P9–P11 扩展与真机准备 | 后续阶段 | 不跳过基础闭环验收 |

## 下一步

P5 接手两份本机权重与实测记录。先固定物理评测条件，再进行第一版动作跟踪训练。 [P5 开发计划](stages/P5_motion_training_plan.md)

- 单片段第 32 轮。 [权重](../runs/p4-single-20261125-r2/checkpoints/iter-000032/) · [重载与回放](../runs/p4-single-20261125-r2/verification-iter-000032/)
- 多片段第 64 轮。 [权重](../runs/p4-multi-20261125/checkpoints/iter-000064/) · [重载与回放](../runs/p4-multi-20261125/verification-iter-000064/)
- 参考顺序、实际覆盖、训练入口及复现命令见阶段记录。此前状态和文件清单已归档。 [P4 阶段记录](stages/P4_training_smoke.md) · [P3 交接副本](../runs/p4-single-20261125-r2/p3-handoff/)
