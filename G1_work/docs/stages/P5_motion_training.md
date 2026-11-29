# P5 背包 G1 动作跟踪实测

本轮在 Linux RTX 5090 上执行，沿用 P2 固定 4.1 kg 背包任务、P3 的 BONES-SEED 参考和 P4 本地保存方式。软件由 P1 的 Python 3.13.18 环境提供。两个官方工作树保持指定提交。 [环境](P1_environment.md) · [任务](P2_backpack_task.md) · [P4 交接](P4_training_smoke.md)

## 固定物理评测

训练前登记 `p5-nominal-v1`。首段行走须完整完成，骨盆三维位置平均误差 ≤0.20 m，29 关节平均绝对误差 ≤0.35 rad。训练集至少完成 30/37 段，验证集至少完成 8/11 段。按训练、验证和四类动作分别统计。 [评测配置](../../configs/eval/p5_tracking.json)

- 底层为广义坐标（GenCoord），本体观测 93 维，按时间排列 10 帧，重置后首帧填充。每 20 ms 从本体反馈和参考目标生成 29 个位置动作，执行四个 5 ms 物理步。重力、约束及接触开启。运动目标占全部任务槽，速度目标占比为零。
- 评测种子为 42。指定片段从第 0 帧初始化，骨盆位姿、关节、速度和历史仅在重置时赋值。重置扰动为零，评测本体噪声关闭。每个进程在启动时抽取一次足底摩擦、躯干质心偏移与编码器偏置，后续各片段共享该组值。实际值、列顺序和判据参数见评测目录 `environment.json`。
- 真实失败、自然结束和普通时限保留各自标记。计为完成时须执行最后一帧动作、触发 `motion_end`，且骨盆判据与普通时限均未触发。391 帧参考的时间跨度为 7.80 秒，按此动作计时口径跑完为 391 步、7.82 秒。
- 比较完成积分后的状态与下一参考帧，末端索引取最后一帧。终止状态由 Recorder 在自动重置前读取。骨盆误差在世界系计算，14 个身体的误差各自换算到实际与参考的骨盆坐标系。朝向误差为三维旋转角。足底滑动为双采样点均接触地面时的足踝中心平面位移速度。力矩饱和按编译模型各通道限幅的 99% 统计。
- 录像以 25 帧/秒并排展示物理状态和参考运动学，整段使用固定相机。参考模型由独立的 MuJoCo 数据对象渲染。逐步日志和回放输出包含实际动作、索引、接触、物理时间及终止原因。 [评测入口](../../evaluation/evaluate_motion.py)

## 本机命令

从 `/home/jeir/cyw/SuperMimic_ws/G1_work` 执行。

```bash
P=.venv/Supermimic/bin/python
"$P" -B -m unittest discover -s tests -v
"$P" -B -m training.train_backpack single p5-capacity-20261125 --config configs/train/p5_capacity.json
"$P" -B -m training.train_backpack single p5-single-20261125 --config configs/train/p5.json --cache-from p5-capacity-20261125
"$P" -B -m evaluation.evaluate_motion runs/p5-single-20261125/checkpoints/iter-000000
"$P" -B -m evaluation.training_report runs/p5-single-20261125
```

容量试跑、正式训练及评测均在本机。正式训练模型从头初始化，P4 权重用于物理对照。配置里保留上游网络宽度，世界模型三层各 2048，Actor 为 2048、1024、512、256，Critic 为 256、128，潜变量维度 32。世界模型以真实转移训练，每窗 8 条记录监督 7 次转移。Actor 与 Critic 从世界模型的想象轨迹更新。两套正式配置每采样一轮计划更新一次。 [容量配置](../../configs/train/p5_capacity.json) · [正式配置](../../configs/train/p5.json)

每个运行目录保留命令和进程号、输入顺序、累积结束索引、文件校验值、各段耗时、真实曝光及逐轮更新。W&B 离线写入。快照包括世界模型、Actor、Critic、归一化、实际配置和固定输入输出；支持严格重载及作为新实验的权重起点。完整优化器、回放和随机状态的精确续训留在后续工作。

单段按评测达标、是否走完、执行步数、骨盆和关节误差依次选择候选。多段先按 P5 整体通过、验证完成数、训练完成数及首段达标排序，同分比较验证片段平均完成比例及位置误差。完全相同则选更早的快照。想象回报和世界模型监督损失仅用于解释训练过程。 [曲线与排序入口](../../evaluation/training_report.py)

## 容量试跑和单段实测

容量试跑使用 128 个环境、世界模型和 Actor 批量各 128、8 步想象展开及回放比 8。3200 次真实转换完成 18 轮更新，显卡进程峰值 2284 MiB。正式单段扩大到 256 个环境及 16 步想象展开，批量各 128，回放比 4。达到单段要求后启动 37 段独立训练，使用 512 环境、相同批量与展开长度、回放比 2。 [容量结果](../../runs/p5-capacity-20261125/summary.json) · [单段配置实录](../../runs/p5-single-20261125/configuration.json)

| 单段轮次 | 物理步数 | 终止 | 骨盆平均位置误差 m | 关节平均绝对误差 rad |
| --- | ---: | --- | ---: | ---: |
| 0 | 42 | 骨盆高度 | 0.197 | 0.279 |
| 256 | 34 | 骨盆高度 | 0.116 | 0.252 |
| 1024 | 72 | 骨盆高度 | 0.282 | 0.232 |
| 2048 | 74 | 骨盆高度 | 0.232 | 0.194 |
| 3072 | 165 | 骨盆高度 | 0.218 | 0.230 |
| 4096 | 141 | 骨盆倾斜 | 0.195 | 0.132 |
| 5120 | 391 | 参考自然结束 | 1.036 | 0.157 |
| 6144 | 391 | 参考自然结束 | 0.956 | 0.137 |
| 7168 | 391 | 参考自然结束 | 0.650 | 0.152 |
| 8192 | 391 | 参考自然结束 | 0.188 | 0.082 |
| 8192，独立复跑 | 391 | 参考自然结束 | 0.196 | 0.082 |

正式单段完成 2097408 次真实转换，世界模型和 Actor 各更新 8186 次，Critic 更新 163720 次。失败段的误差仅按实际执行步数统计。较早完成的 5120 至 7168 轮仍有明显平面偏移。第 8192 轮首次满足三项指标，独立复跑也满足。两次物理轨迹存在小幅数值差异。复跑左、右足分别接触地面 285、277 步，双采样点均触地时的平均平面速度为 0.079、0.083 m/s，未观测到背包接触。 [第 8192 轮权重](../../runs/p5-single-20261125/checkpoints/iter-008192/) · [训练曲线](../../runs/p5-single-20261125/training-curves.png)

首批回放的足底摘要按几何体所属的世界刚体筛选，漏掉了独立静态刚体下的地面平面。已改为按编译场景的平面几何体识别地面，并用初次运行的接触记录重新计算。复核保留原始物理轨迹和排名指标。 [足底数据复核](../../runs/p5-single-20261125/foot-contact-recheck.json)

| 录像 | 对应物理记录 |
| --- | --- |
| [第 8192 轮完整行走](../../runs/p5-single-20261125/evaluation-p5-independent-iter-008192-pilot/walk_180_R_001__A084.mp4) | [新进程评测](../../runs/p5-single-20261125/evaluation-p5-independent-iter-008192-pilot/report.json) |
| [第 3072 轮骨盆高度失败](../../runs/p5-single-20261125/evaluation-p5-failure-iter-003072-pilot/walk_180_R_001__A084.mp4) | [失败评测](../../runs/p5-single-20261125/evaluation-p5-failure-iter-003072-pilot/report.json) |
| [P4 物理对照](../../runs/p4-single-20261125-r2/evaluation-p5-p4-comparison-iter-000032-pilot/walk_180_R_001__A084.mp4) | [P4 单段结果](../../runs/p4-single-20261125-r2/evaluation-p5-p4-comparison-iter-000032-pilot/report.json) |

单段从头训练与复跑命令如下。多段使用相同跟踪目标，从独立的随机网络权重开始，复用本机编译缓存。

```bash
"$P" -B -m evaluation.evaluate_motion runs/p5-single-20261125/checkpoints/iter-008192 --label p5-independent --video
"$P" -B -m evaluation.evaluate_motion runs/p5-single-20261125/checkpoints/iter-003072 --label p5-failure --video
"$P" -B -m training.train_backpack multi p5-multi-20261125 --config configs/train/p5.json --cache-from p5-single-20261125
```

## 多段从头训练

多段首跑在第 1860 轮收到终止信号，保留 952832 次真实转换、1854 轮学习记录和三个快照。信号来源未确认。第二次启动停在训练前。第三次使用原配置从头训练，复用已编译内核，完成 6291968 次物理转换。世界模型与 Actor 各更新 12282 次，Critic 更新 245640 次。按 12289 × 512 的实际参考索引独立复算，37 个训练片段均有曝光，11 个验证片段仅在评测入口读取。 [首跑与重启记录](../../runs/p5-multi-20261125/attempts.json) · [完整多段运行](../../runs/p5-multi-20261125-r3/) · [采样与权重复核](../../runs/p5-multi-20261125-r3/artifact-check.json)

| 多段轮次 | 训练完成 | 验证完成 | 首段步数 | 骨盆平均位置误差 m | 关节平均绝对误差 rad |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0/37 | 0/11 | 43 | 0.198 | 0.277 |
| 4096 | 31/37 | 10/11 | 391 | 0.235 | 0.133 |
| 8192 | 31/37 | 9/11 | 391 | 1.300 | 0.166 |
| 12288 | 35/37 | 11/11 | 391 | 0.352 | 0.117 |

第 12288 轮的两段失败分别是 `walk_ff_start_180_R_002__A030` 在第 172 步触发骨盆倾斜，以及 `walk_ff_stop_180_R_001__A236` 在第 56 步触发骨盆高度。第 4096 轮是已做全量评测、完成率达标的版本里首段骨盆位置误差最低的一份，作为降低学习率对照的初始权重。 [第 4096 轮完整评测](../../runs/p5-multi-20261125-r3/evaluation-p5-iter-004096-full/report.json) · [第 12288 轮完整评测](../../runs/p5-multi-20261125-r3/evaluation-p5-iter-012288-full/report.json) · [多段曲线](../../runs/p5-multi-20261125-r3/training-curves.png)

```bash
"$P" -B -m training.train_backpack multi p5-multi-20261125-r3 --config configs/train/p5.json --cache-from p5-multi-20261125
"$P" -B -m evaluation.evaluate_motion runs/p5-multi-20261125-r3/checkpoints/iter-012288 --scope full
"$P" -B -m training.train_backpack multi p5-multi-refine-20261125 --config configs/train/p5_refine.json --cache-from p5-multi-20261125-r3 --initialize-from runs/p5-multi-20261125-r3/checkpoints/iter-004096
```

降低学习率对照加载第 4096 轮世界模型、Actor、Critic 和归一化，逐项复算固定输出。Actor-Critic 学习率为 0.00005，原值为 0.0002。世界模型学习率、环境数、批量、想象步数、数据顺序、启动随机化和评测配置沿用完整多段运行。优化器、回放缓冲与采样从新进程重新开始，更新计数从 0 记。以后可用相同的 `--initialize-from` 方式开启新实验。需要中止时在训练终端按 Ctrl+C，已经发布的版本目录可直接重载。复现时可换新的运行目录或评测标签。 [对照配置](../../configs/train/p5_refine.json) · [对照运行](../../runs/p5-multi-refine-20261125/)

## 本机开销

耗时分别统计初始化、首次学习调用、计算图录制对应的更新、后续更新和总循环。训练与评测有重叠时段，显存按训练进程采样。完整耗时曲线、保存时间和显存采样在各运行目录。

| 指标 | 容量试跑 | 正式单段 | 多段从头训练 |
| --- | ---: | ---: | ---: |
| 环境初始化（秒） | 86.18 | 5.62 | 5.83 |
| 首次世界模型 / Actor-Critic 更新及编译（秒） | 25.36 / 161.75 | 1.09 / 13.18 | 1.11 / 13.02 |
| 第四次更新及图录制（秒） | 0.016 / 0.073 | 0.018 / 0.124 | 0.019 / 0.123 |
| 后续世界模型 / Actor-Critic 更新中位数（毫秒） | 4.49 / 11.77 | 4.62 / 18.75 | 4.72 / 19.04 |
| 训练循环墙钟时间（秒） | 199.54 | 439.27 | 816.09 |
| PyTorch 分配 / 保留峰值及训练进程采样峰值（MiB） | 816 / 1394 / 2284 | 1241 / 1868 / 2798 | 1383 / 2012 / 2974 |

相邻官方工作树未改动。Warp 控制台保留接触求解、线搜索以及个别几何接触容量提示。物理状态、损失和参数的有限性检查通过。 [从头训练控制台](../../runs/p5-multi-20261125-r3/console.log) · [降低学习率对照控制台](../../runs/p5-multi-refine-20261125/console.log)

## 入选权重与独立复跑

**P5 已通过。** 入选降低学习率对照第 2048 轮。该对照共完成 1573376 次真实转换，世界模型和 Actor 各更新 3066 次，Critic 更新 61320 次。入选快照含 2042 轮学习更新。第 1536、2048 轮的首段检查达到要求，第 2560、3072 轮骨盆误差回升到 0.579、0.366 m，保留第 2048 轮。 [对照曲线](../../runs/p5-multi-refine-20261125/training-curves.png) · [候选排序](../../runs/p5-multi-refine-20261125/selection.json)

| 第 2048 轮实测 | 全量评测 | 独立全量复跑 |
| --- | ---: | ---: |
| 首段执行步数、物理时间 | 391、7.82 秒 | 391、7.82 秒 |
| 首段全局骨盆位置平均误差 | 0.05863 m | 0.05402 m |
| 首段 29 关节平均绝对误差 | 0.08755 rad | 0.08751 rad |
| 训练完成数 | 37/37 | 37/37 |
| 验证完成数 | 11/11 | 11/11 |
| 三份模型固定输出最大绝对差 | 0 | 0 |

| 动作类 | 训练完成 | 验证完成 |
| --- | ---: | ---: |
| 前行 | 9/9 | 3/3 |
| 站立 | 9/9 | 3/3 |
| 停步 | 10/10 | 2/2 |
| 转向 | 9/9 | 3/3 |

两次完整评测均以各片段自然结束。首段独立复跑左、右足底分别接触 290、284 步，背包接触为 0 步。同一权重的首段单独评测位置误差为 0.10910 m，三次均满足 0.20 m 的要求。身体与关节误差、触地滑动、力矩及逐步物理状态保存在 `episodes/`。固定设置下的重复轨迹有小幅数值差异，表中分别呈现实测值。 [全量评测](../../runs/p5-multi-refine-20261125/evaluation-p5-iter-002048-full/report.json) · [独立复跑](../../runs/p5-multi-refine-20261125/evaluation-p5-independent-iter-002048-full/report.json)

入选快照位于 `/home/jeir/cyw/SuperMimic_ws/G1_work/runs/p5-multi-refine-20261125/checkpoints/iter-002048`。归档含三份原生权重、归一化、实际配置、有序片段及文件校验值。九项单元测试通过，共用加载入口还用 P4 第 16 轮权重复查。 [入选快照](../../runs/p5-multi-refine-20261125/checkpoints/iter-002048/) · [测试日志](../../runs/p5-capacity-20261125/unit-tests.log)

```bash
"$P" -B -m evaluation.evaluate_motion runs/p5-multi-refine-20261125/checkpoints/iter-002048 --scope full --video
"$P" -B -m evaluation.evaluate_motion runs/p5-multi-refine-20261125/checkpoints/iter-002048 --scope full --label p5-independent
"$P" -B -m evaluation.training_report runs/p5-multi-refine-20261125
```

| 录像 | 对应物理结果 |
| --- | --- |
| [入选权重完整行走](../../runs/p5-multi-refine-20261125/evaluation-p5-iter-002048-full/walk_180_R_001__A084.mp4) | 391 步自然结束 |
| [从头训练候选早停](../../runs/p5-multi-20261125-r3/evaluation-p5-independent-iter-012288-full/walk_ff_start_180_R_002__A030.mp4) | 第 172 步触发骨盆倾斜 |

P6 接手入选权重、固定物理评测入口、两份逐段报告及录像。启动条件变化、额外独立片段和部署导出留给后续验证。 [独立复跑逐段表](../../runs/p5-multi-refine-20261125/evaluation-p5-independent-iter-002048-full/episodes.csv)
