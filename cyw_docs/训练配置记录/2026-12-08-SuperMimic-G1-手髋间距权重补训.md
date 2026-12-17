# SuperMimic 背包 G1 两阶段训练与手髋间距补训记录

## 实验范围与目的

本次从「骨盆与落脚对齐」第二阶段第 **17,500 轮**的同一保存点出发，各补训 **250 轮**。实验比较手髋间距惩罚对慢走手臂外展、肘弯、手部朝向和碰撞余量的影响。训练变量只有手髋间距权重。记录同时保留起始权重的回放，供区分继续训练本身带来的变化。

| 组别 | 目录 | 手髋权重 | 间距余量 | 本次训练及保存 |
| --- | --- | ---: | ---: | --- |
| 原权重组 | `weight-0100` | 0.100 | 10 mm | 补训 250 轮，末轮保存 |
| 降权重组 | `weight-0025` | 0.025 | 10 mm | 补训 250 轮，末轮保存 |

两组的父权重、数据、随机种子、速度指令表、奖励计算、网络更新范围和训练规模相同。两份设计文件实际内容只相差 `hand_clearance.weight`，运行配置中的设计文件路径指向各自副本。[原权重设计](../../G1_work/runs/velocity-from-scratch-20261206/hand-hip-weight-17500-250/weight-0100/run-design.json) · [降权重设计](../../G1_work/runs/velocity-from-scratch-20261206/hand-hip-weight-17500-250/weight-0025/run-design.json)

## 权重沿革与本次交付

| 阶段 | 训练内容 | 本次选用轮次 |
| --- | --- | --- |
| 第一阶段 | 从零开始联训全身动作跟踪和参考速度蒸馏 | 第 100,000 轮 |
| 第二阶段 | 由第一阶段权重开展速度控制训练，加入全身参考对齐、支撑姿态、骨盆和落脚奖励，联合更新速度编码器与共享解码器 | 完成 30,000 轮。本次补训从第 17,500 轮分支，此时累计 117,500 轮 |
| 本次补训 | 从同一第二阶段保存点分别补训 | 两组均为第 250 轮，累计 117,750 轮 |

[第一阶段权重](../../G1_work/runs/velocity-from-scratch-20261206/pretrain/logs/SuperMimic-GenCoord-G1/2026-12-06_14-30-05/checkpoints/step-100000/actor.pt) · [第二阶段起点权重](../../G1_work/runs/velocity-from-scratch-20261206/velocity-full-body-rehazenter-pelvis-foot/logs/SuperMimic-GenCoord-G1/2026-12-07_21-54-16/checkpoints/step-017500/actor.pt) · [第二阶段训练说明](../../G1_work/docs/G1_VELOCITY_FROM_SCRATCH.md#L154)

| 补训输出 | 动作网络 | 速度部署模型 | 训练参数、计数和沿革 |
| --- | --- | --- | --- |
| 0.100，2026-12-08 11:21:43 启动 | [actor.pt](../../G1_work/runs/velocity-from-scratch-20261206/hand-hip-weight-17500-250/weight-0100/logs/SuperMimic-GenCoord-G1/2026-12-08_11-21-43/checkpoints/step-000250/actor.pt) | [policy_velocity.onnx](../../G1_work/runs/velocity-from-scratch-20261206/hand-hip-weight-17500-250/weight-0100/logs/SuperMimic-GenCoord-G1/2026-12-08_11-21-43/checkpoints/step-000250/policy_velocity.onnx) | [元数据](../../G1_work/runs/velocity-from-scratch-20261206/hand-hip-weight-17500-250/weight-0100/logs/SuperMimic-GenCoord-G1/2026-12-08_11-21-43/checkpoints/step-000250/metadata.json) |
| 0.025，2026-12-08 11:24:05 启动 | [actor.pt](../../G1_work/runs/velocity-from-scratch-20261206/hand-hip-weight-17500-250/weight-0025/logs/SuperMimic-GenCoord-G1/2026-12-08_11-24-05/checkpoints/step-000250/actor.pt) | [policy_velocity.onnx](../../G1_work/runs/velocity-from-scratch-20261206/hand-hip-weight-17500-250/weight-0025/logs/SuperMimic-GenCoord-G1/2026-12-08_11-24-05/checkpoints/step-000250/policy_velocity.onnx) | [元数据](../../G1_work/runs/velocity-from-scratch-20261206/hand-hip-weight-17500-250/weight-0025/logs/SuperMimic-GenCoord-G1/2026-12-08_11-24-05/checkpoints/step-000250/metadata.json) |

启动时间按工作区本地时间记录。各保存点也包含 `world_model.pt`、动作价值网络 `critic.pt`、速度价值网络 `velocity_critic.pt` 和 `训练历程.md`。训练以父保存点的网络权重初始化，并为两组各自新建优化器、回放缓冲区和指令进度。加载的是相同的动作网络、世界模型和两个价值网络。

## 第一阶段 从零训练动作跟踪和参考速度蒸馏

**训练目的。**从随机参数开始，让同一个控制网络学会两种输入方式。动作跟踪分支接收全身参考，速度分支接收从同一段参考动作提取的三维速度。两个分支有各自的目标编码器，共享输出关节动作的解码器。两边在世界模型展开中都按全身参考跟踪回报学习，速度分支由此形成从速度和本体历史到全身动作的初始映射。

| 项目 | 第一阶段实际设置 |
| --- | --- |
| 运行 | `backpack-velocity-from-scratch-distill`，2026-12-06 14:30:05 启动，训练 100,000 轮，每 5,000 轮保存，共 20 个保存点 |
| 环境和观测 | 随机种子 42，4,096 个并行环境，动作跟踪和速度蒸馏各 2,048 个。背包 G1、29 关节、十帧本体观测。物理步长 0.005 秒，每次控制含 4 个物理步，控制频率 50 Hz |
| 目标和速度 | 动作目标取当前至未来 0.90 秒的 10 帧参考。速度指令取当前帧前后各 12 帧，窗口限制在同一片段内。将每帧线速度投影到该帧的航向坐标系，再和世界竖轴角速度一起求均值 |
| 优化范围 | 从头训练动作编码器、速度编码器和共享解码器，以及世界模型和动作、速度两套价值网络。速度编码器使用十帧历史与速度指令 |
| 学习参数 | 动作网络和价值网络初始学习率均为 `0.0002`，世界模型同为 `0.0002`。动作网络每次 1 批，批大小 4,096，模型展开 32 步，折扣 `0.99`、优势估计 `lambda=0.95`。世界模型每次 10 批、每批 2,048 条，设置预测长度 8 步，回放取 9 个相邻状态 |
| 回放 | 每环境缓冲区 1,000 个时间槽，`replay_ratio=16`，动作参考按回报进行 1 秒分箱采样。十帧速度历史分块反向，配置总批大小 512 |
| 回报和开关 | 两组环境共用全身跟踪回报。根部位置和姿态各为 0.5，连杆位置、姿态、线速度和角速度各为 1.0，附加相邻动作变化和关节限位惩罚。潜变量对齐权重为 0。外部指令、专门手髋间距、整段直行和骨盆落脚奖励在第二阶段启用 |

这里的速度蒸馏指用参考动作的速度作为输入，再用该片段对应的全身参考进行回报训练。速度指令直接从正处于训练的片段计算，`command_noise` 对应的通用随机扰动分支在本阶段未启用。仿真采集动作的探索噪声和观测噪声仍按训练程序执行。[第一阶段真实命令](../../G1_work/runs/velocity-from-scratch-20261206/pretrain/logs/SuperMimic-GenCoord-G1/2026-12-06_14-30-05/本次启动.md) · [速度提取](../../official-upstream/supermimic/src/supermimic/tasks/task_spec.py#L99) · [蒸馏回报](../../official-upstream/supermimic/src/supermimic/envs/world_model_env.py#L100)

**第一阶段数据。**实际加载 `velocity/motions/packed`，共 **59,723 段、10,997,282 帧，50 Hz**。其中包括 G1 通用动作 59,696 段、10,979,215 帧，LAFAN1 1 段、115 帧，以及慢走和走停补充 26 段、17,952 帧。补充数据按片段分为 9 段重定时慢走、8 段仿真物理起停、3 段变速、2 段降速后稳走和 4 段停车。按原片留出 15 个来源，原动作包实际移出 52 段对应片段及镜像，单独打包的留出动作共 10,998 帧。[动作包片段清单](../../G1_work/runs/velocity-from-scratch-20261206/velocity/motions/packed/motion_names.json) · [补充明细](../../G1_work/runs/velocity-from-scratch-20261206/supplement/selection.json) · [留出来源](../../G1_work/runs/velocity-from-scratch-20261206/held-out-sources.json) · [数据统计](../../G1_work/runs/velocity-from-scratch-20261206/dataset-summary.json)

到第 100,000 轮时，累计采集 409,600,000 个环境控制步。速度槽的 204,800,000 步全部来自参考速度，外部指令计数为 0。世界模型、动作价值、速度价值和速度编码器各记录 39,997 次外层更新。

| 第一阶段保存点 | 29 秒同路线最大侧偏 | 降速后 0.10 m/s 段沿线实速 | 末秒停稳 |
| --- | ---: | ---: | ---: |
| 80,000 轮 | 0.129 m | 0.018 m/s | 4/4 |
| 100,000 轮 | 7.201 m | 0.093 m/s | 0/4 |

两份权重都完成了四个朝向的路线，评测关闭直线反馈。早期第二阶段采用过 80,000 轮权重。本记录所继承的「骨盆与落脚对齐」第二阶段，按后续训练设置从 100,000 轮权重重新启动。这里的第一阶段评测使用 29 秒路线，后续逐档降速走停评测使用 36.46 秒路线。[80,000 轮指标](../../G1_work/runs/velocity-from-scratch-20261206/evaluation/phase1-checkpoint-comparison/step-080000/metrics.json) · [100,000 轮指标](../../G1_work/runs/velocity-from-scratch-20261206/evaluation/phase1-checkpoint-comparison/step-100000/metrics.json) · [第一阶段保存元数据](../../G1_work/runs/velocity-from-scratch-20261206/pretrain/logs/SuperMimic-GenCoord-G1/2026-12-06_14-30-05/checkpoints/step-100000/metadata.json)

## 第二阶段 速度控制与骨盆、落脚对齐

**训练目的。**以第一阶段第 100,000 轮为父保存点，继续让机器人只输入速度就能控制步态。速度环境开始接收独立生成的走停、变速、组合和平地长行指令。训练回报直接评价实际前进、侧移和转向速度，再用配对全身参考帮助维持步态。动作跟踪环境仍占一半，继续给共享解码器提供全身跟踪回报。

| 项目 | 本次继承的正式第二阶段设置 |
| --- | --- |
| 运行与存档 | `backpack-velocity-full-body-rehazenter-pelvis-foot`，2026-12-07 21:54:16 启动，完成 30,000 轮，每 2,500 轮保存，共 12 个保存点 |
| 父权重及价值初始化 | 继承第一阶段第 100,000 轮的动作网络、动作价值网络和世界模型。速度价值网络按第二阶段的速度回报与观测结构重新初始化，优化器和回放缓冲区在阶段开始时新建 |
| 环境与学习 | 随机种子 44，4,096 个并行环境，任务对半。十帧本体观测、50 Hz。动作网络与两套价值网络的学习率均从 `0.0001` 开始，世界模型从 `0.0002` 开始。动作批大小 4,096，模型展开 32 步，分块反向总批大小 1,024 |
| 更新范围 | 联合训练速度编码器和共享解码器，动作跟踪编码器沿用父权重。动作目标和本体归一化沿用父阶段，速度目标归一化、世界模型和两套价值网络继续更新 |
| 参考项 | 潜变量对齐 0.15，肩肘腕 0.25，腿腰 0.15，支撑姿态 0.35，骨盆与落脚 0.20。额外逐帧步相复核关闭，支撑与落脚奖励各自的步相匹配保留 |
| 速度、直行与手部 | 基础平面速度和转向跟踪各为 2.0，低速精度 0.10。整段航向和横向速度惩罚分别为 0.35 和 0.15。手髋间距权重 0.100，余量 10 mm。掌心朝向单独奖励关闭 |
| 数据与指令 | 使用 `velocity-full-body-rehazenter/motions/packed`，共 **59,800 段、11,007,649 帧**，其中补充数据 **103 段、28,319 帧**。与后续手髋补训共用同一打包动作、索引、教师和外部指令设置 |

与第一阶段相比，通用的 59,696 段 G1 和 1 段 LAFAN1 素材沿用，补充部分从 26 段换为重新整理的 103 段，净增 77 段、10,367 帧。第二阶段的补充包包括 81 段修正掌心与肩肘的 Rehazenter C1 原速动作、5 段 CMU 低速参考、15 段 G1 走停和 2 段降速后稳走。详细的分段采样、奖励公式、匹配条件和片段索引见下文相应小节。这里的 0.100 手髋权重也是后续补训原权重组所用的参数。[第二阶段实际启动记录](../../G1_work/runs/velocity-from-scratch-20261206/velocity-full-body-rehazenter-pelvis-foot/logs/SuperMimic-GenCoord-G1/2026-12-07_21-54-16/本次启动.md) · [数据组成](../../G1_work/runs/velocity-from-scratch-20261206/velocity-full-body-rehazenter/数据组成.json) · [正式阶段设计](../../G1_work/runs/velocity-from-scratch-20261206/velocity-full-body-rehazenter/run-design.json)

| 第二阶段保存点 | 本阶段累计物理控制步 | 各学习模块外层更新 | 支撑姿态已匹配／候选步数 | 主路线 0.10 m/s 实速 | 主路线最大侧偏 | 主路线末秒停稳 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 17,500 轮 | 71,680,000 | 6,997 | 36,267,213／93,144,334 | 0.107 m/s | 0.283 m | 4/4 |
| 30,000 轮 | 122,880,000 | 11,997 | 64,890,408／159,914,792 | 0.103 m/s | 0.889 m | 1/4 |

主路线为 36.46 秒逐档降速走停，四个起始朝向均关闭直线反馈。第 17,500 轮在主路线、独立变速和 0.30 m/s 长直线的 12 次起停测试均停稳，长直线最大侧偏为 0.880 m，手部离身体的最小凸包距离为 0.68 mm。第 30,000 轮主路线的沿线速度平均绝对误差为 0.016 m/s，第 17,500 轮为 0.022 m/s。后续手髋实验选用 17,500 轮统一起步，与其较稳的走停表现和仍可观察到的外展问题有关。

[17,500 轮元数据](../../G1_work/runs/velocity-from-scratch-20261206/velocity-full-body-rehazenter-pelvis-foot/logs/SuperMimic-GenCoord-G1/2026-12-07_21-54-16/checkpoints/step-017500/metadata.json) · [30,000 轮元数据](../../G1_work/runs/velocity-from-scratch-20261206/velocity-full-body-rehazenter-pelvis-foot/logs/SuperMimic-GenCoord-G1/2026-12-07_21-54-16/checkpoints/step-030000/metadata.json) · [第二阶段全保存点评测](../../G1_work/runs/velocity-from-scratch-20261206/velocity-full-body-rehazenter-pelvis-foot/evaluation/评测报告.md)

## 补训实际配置

| 类别 | 两组共用设置 |
| --- | --- |
| 任务与机器人 | `SuperMimic-GenCoord-G1`，背包 G1，29 个关节动作输出，广义坐标 |
| 执行环境 | `cuda:0`，NVIDIA GeForce RTX 5090，MuJoCo 与 Warp，日志记录 Warp 1.19.0，随机种子 44 |
| 并行采集 | 4,096 个环境，动作跟踪和速度控制各 2,048 个 |
| 仿真 | 物理步长 0.005 秒，每次控制 4 个物理步，控制频率 50 Hz。求解迭代 30 次，线搜索迭代 50 次 |
| 仿真随机量 | 脚底摩擦 0.3～1.2，躯干质心在三个轴分别偏移 ±0.025、±0.05、±0.05 m，关节编码器偏置 ±0.01 rad。仿真上下文维度 33 |
| 观测与指令 | 10 帧本体观测，每帧 93 维，包含重力方向、基座角速度、29 个关节的位置和速度，以及上一动作。速度编码器另接收 3 维指令，依次为航向坐标系前速、侧速和世界竖轴角速度 |
| 动作跟踪目标 | 10 帧参考目标，帧间隔 5 个控制步，覆盖当前至 0.90 秒。动作网络目标为 640 维。速度部署模型接收本体历史和速度指令 |
| 网络尺寸 | 潜变量 32 维。动作网络隐藏层配置 `[2048, 1024, 512, 256]`，动力学网络 `[2048, 2048, 2048]`，价值网络 `[256, 128]`。广义坐标表示 68 维，世界模型预测 35 维速度增量 |
| 动作网络更新 | 速度编码器、共享解码器联合训练。动作编码器、本体观测及动作目标的归一化沿用父权重。速度目标归一化统计更新 |
| 动作学习 | Adam，初始学习率 `0.0001`，`beta1=0.9`、`beta2=0.95`。每次 1 批、4,096 条展开起点、展开 32 步，每次反向最多 1,024 条轨迹。梯度范数上限 1.0，梯度值裁剪 0.1 |
| 价值学习 | 动作与速度各有一个价值网络，Adam 初始学习率 `0.0001`，`beta1=0.9`、`beta2=0.999`。折扣 `gamma=0.99`，广义优势估计 `lambda=0.95`，使用存活概率。每次价值更新 5 个遍历，每个遍历 4 个小批 |
| 世界模型 | Adam 初始学习率 `0.0002`，`beta1=0.9`、`beta2=0.999`。每次更新 10 批、每批 2,048 条、回放窗口 8 步。动力学预测线速度、角速度和关节速度的增量，积分得到姿态 |
| 回放与更新 | 回放容量每环境 1,000 个时间槽，`replay_ratio=16`。动作参考按回报采样，分箱 1 秒。采集动作加入标准差 0.1 的高斯噪声。每组实际采集 1,024,000 个环境控制步，各学习模块均执行 97 次外层更新 |
| 学习率与日志 | 本训练段按本地轮数应用 250,000 轮余弦衰减公式，底部乘数 0.03。日志间隔 10 轮，末轮保存，离线 W&B |

世界模型按监督误差训练。当前表示使用根位置、根姿态、关节位置和关节速度四组损失，标称误差依次为 0.01 m、0.02 rad、0.10 rad 和 3.14 rad/s，各通道的平方误差按所在组标称误差平方的倒数加权，再对全部通道取均值。动作网络以世界模型展开得到的折扣回报、末状态价值估计和辅助监督损失更新。

归档的 `run-design.json` 同时保存早期实验的默认值。例如 `shared.latent_bc_weight=0.1`、`shared.save_interval=500`，以及仅更新速度编码器的手臂损失说明。本次生效值以启动脚本、保存点 `runner` 和当前训练实现为准，分别为潜变量对齐 0.15、保存间隔 250 轮、速度编码器与共享解码器共同更新。[真实启动参数](../../G1_work/runs/velocity-from-scratch-20261206/hand-hip-weight-17500-250/start.sh) · [学习循环](../../official-upstream/supermimic/src/supermimic/runners/supermimic_runner.py#L1114) · [动作与价值学习](../../official-upstream/supermimic/src/supermimic/learners/policy_learner.py#L108) · [世界模型损失](../../official-upstream/supermimic/src/supermimic/learners/wm_learner.py#L47) · [机器人模型](../../g1_backpack_mjlab/xmls/g1.xml)

## 奖励与辅助损失

### 速度控制分支

下表是每个控制步在乘以步长之前的系数。Huber 使用单位转折点，绝对误差不超过 1 时取半平方，超过 1 后取绝对误差减 0.5。速度分支在世界模型展开中将合计值乘以 `0.02` 秒。手髋、直行和低速项都进入速度回报。支撑姿态和骨盆落脚项在学习用的世界模型展开中打分。关节目标对齐是另外计算的监督损失。

| 项目 | 系数和计算 | 适用条件 |
| --- | --- | --- |
| 平面速度跟踪 | `+2 × exp(-平面速度误差平方和 / 0.25)` | 前速、侧速均在机体航向坐标系比较 |
| 转向速度跟踪 | `+2 × exp(-偏航角速度误差平方 / 0.25)` | 比较世界竖轴角速度与指令 |
| 平滑与关节限位 | `-0.30 × 动作变化平方和` 与 `-2.0 × 软限位超出量之和` | 相邻两步原始动作和关节软限位 |
| 躯干稳定 | `-4.0 × 躯干局部竖直向量侧向分量的平方` 与 `-0.05 × 躯干前两轴角速度平方和` | 减少侧倾和快速摆动 |
| 低速精度 | `-0.10 × Huber(前速误差 / 0.035)` | 纯前进且指令 0.10～0.20 m/s |
| 整段航向 | `-0.35 × Huber(相对起始航向误差 / 0.06)` | 外部零转向指令，首次平移速度指令范数超过 0.02 m/s 时记下航向。主动转向或重置结束该参考 |
| 整段横向速度 | `-0.15 × Huber(横向速度 / 0.025)` | 与整段航向共用启用条件。纯正向按初始航线取横向速度，其余平移按目标平移方向取分量 |
| 手髋间距 | `-w × sum((max(0, 0.010 - d) / 0.020)^2)`，`w=0.100` 或 `0.025` | `d` 为每只手对两侧髋外壳的最小近似间距。低于 10 mm 产生代价，两手相加 |
| 支撑姿态 | `+0.35 × exp(-(0.75×腿误差 + 0.25×躯干误差))` | 匹配到相同支撑阶段、近似速度的示范帧。只比较承重侧的髋屈伸和膝角，角度尺度 0.25 rad。躯干局部竖直方向尺度 0.20 |
| 骨盆和落脚 | `+0.20 × exp(-0.5 × (骨盆误差 + 足部误差))` | 与支撑姿态共用同一参考帧。比较骨盆高度和倾斜、双脚相对骨盆航向坐标的前后与左右位置、鞋底离地高度 |

整段方向惩罚在本段最初 75 个控制步逐渐生效。手髋训练距离用手部网格的 14 个方向采样点到双侧髋俯仰、横滚、偏航连杆圆角包围体的距离近似。超过 10 mm 后该项取零。鞋底高度从足底碰撞胶囊计算。骨盆位置误差高度尺度为 0.05 m，骨盆局部竖直方向尺度为 0.20。双脚平面位置尺度为 0.10 m，鞋底高度尺度为 0.04 m，均按归一化误差平方取均值。

支撑参考取已复核的持续前行和减速段。搜索范围以配对帧为中心前后 9 帧，每隔 3 帧尝试。指令前速为 0.10～0.50 m/s、侧速绝对值至多 0.05 m/s、转向绝对值至多 0.10 rad/s。参考前速至少 0.05 m/s，与实际及指令前速的差均须在 `max(0.05, 0.20×指令前速)` 内。脚底高度不高于 6 mm 且平面速度不超过 0.10 m/s 判为支撑，高度至少 12 mm 或速度至少 0.15 m/s 判为摆动。当前与参考的左、右或双脚支撑类型须相同。

掌心单独奖励 `palm_weight=0`，旧半秒航向窗口奖励 `straight_heading_weight=0`，旧步态目标惩罚 `velocity_gait_weight=0`。当前采用整段方向奖励。广义坐标任务关闭通用自碰撞奖励。训练期间由速度任务的根部高度和倾斜判断跌倒，触发门限分别为低于 0.35 m 和 `2(q_x²+q_y²)>0.70`，世界模型展开的平滑终止尺度为 0.05。[速度及方向奖励](../../official-upstream/supermimic/src/supermimic/tasks/velocity.py#L155) · [手髋距离实现](../../official-upstream/supermimic/src/supermimic/tasks/hand_clearance.py#L79) · [支撑及落脚奖励](../../official-upstream/supermimic/src/supermimic/tasks/gait_pose.py#L130) · [速度展开打分](../../official-upstream/supermimic/src/supermimic/envs/velocity_world_model_env.py#L111)

### 动作跟踪分支

六项跟踪奖励均为 `w × exp(-均方误差 / 尺度²)`。身体连杆的参考位置、姿态和速度按当前根部平面位置及航向对齐，根部全局位置和朝向单列计算。

| 项目 | 权重 | 误差尺度 |
| --- | ---: | --- |
| 根部全局位置 | 0.5 | 0.30 m |
| 根部全局姿态 | 0.5 | 0.40 rad |
| 身体连杆相对位置 | 1.0 | 0.30 m |
| 身体连杆相对姿态 | 1.0 | 0.40 rad |
| 身体连杆相对线速度 | 1.0 | 1.0 m/s |
| 身体连杆相对角速度 | 1.0 | 3.14 rad/s |
| 相邻动作变化平方和 | −0.10 | 直接计算 |
| 关节软限位超出量 | −2.0 | 直接计算 |

动作跟踪总回报同样按控制步长计入。[动作跟踪奖励实现](../../official-upstream/supermimic/src/supermimic/utils/tracking_reward.py#L41) · [训练日志中的实际奖励项](../../G1_work/runs/velocity-from-scratch-20261206/hand-hip-weight-17500-250/weight-0100/train.log#L205)

### 参考辅助监督

| 项目 | 实际设置 | 对齐方式 |
| --- | --- | --- |
| 潜变量行为对齐 | 权重 0.15 | 匹配成功时，将速度编码的潜变量靠近同帧动作编码的潜变量，采用均方误差 |
| 双臂关节目标 | 权重 0.25，逐步系数 0.005，角度尺度 0.35 rad | 左右肩、肘、腕共 14 个关节，使用平滑绝对误差。正常移动时用配对动作分支的关节目标，参考侧停止梯度。专门站立和起步样本用相应的直接关节角目标 |
| 腿和腰关节目标 | 权重 0.15，逐步系数 0.003，角度尺度 0.35 rad | 髋、膝、踝与腰共 15 个关节。指令前速 0～0.50 m/s、侧速和转向分别至多 0.05 m/s 与 0.10 rad/s 时，匹配到有效参考才计入 |

对外部配对教师，腿腰监督还检查参考前速与指令差值，容许值为 `max(0.035 m/s, 0.15×abs(指令前速))`，越过该参考片段末尾即结束这项配对。额外逐帧步相复核 `full_body_phase_recheck=False`，支撑姿态和骨盆落脚项各自仍执行支撑步相匹配。手臂与腿腰损失均可更新速度编码器和共享解码器，本次未启用独立掌向损失。[辅助损失实现](../../official-upstream/supermimic/src/supermimic/models.py#L234) · [参考有效条件](../../official-upstream/supermimic/src/supermimic/envs/velocity_world_model_env.py#L170)

## 动作数据与采样

两组沿用第二阶段同一动作包和三份参考索引。打包动作量为 **59,800 段、11,007,649 帧，50 Hz，约 61.15 小时**。下面按打包名称和补充来源统计。

| 包内类别 | 片段数 | 帧数 | 内容 |
| --- | ---: | ---: | --- |
| G1 通用动作库，`g1/` 路径 | 59,696 | 10,979,215 | 动作跟踪、通用参考和外部指令匹配的主要素材 |
| LAFAN1，`lafan1/` 路径 | 1 | 115 | 保留的一段训练素材 |
| 补充低速与走停参考 | 103 | 28,319 | 低速、原速人体步态、起步、变速与停车，合计 566.38 秒 |

| 补充来源 | 片段数 | 帧数 | 调整和速度范围 |
| --- | ---: | ---: | --- |
| 卡内基梅隆大学人体动捕 `CMU 120_19` | 5 | 1,449 | 重定向后的 0.10、0.15、0.20、0.25、0.30 m/s 五档处理版 |
| Rehazenter C1 原速步行 | 81 | 17,648 | 参考速度 0.300～0.493 m/s，映射到 G1 后已修正掌心朝内和肩肘间距 |
| 背包 G1 走停参考 | 15 | 8,082 | 0.10～0.50 m/s 的起步、升降速、制动和停稳。两条 0.10 m/s 左右起停参考已经校正肩肘间距 |
| 背包 G1 降速后稳走 | 2 | 1,140 | 从 0.35 或 0.50 m/s 降到 0.10 m/s 再持续稳走 |

补充数据按阶段共有持续前行 88 项、起步加速 8 项、升速 3 项、减速 3 项、停车制动 7 项、原地停稳 7 项。一段动作可以含多个阶段。四段旧的合成恒速参考 `g1_retimed_35`、`g1_retimed_40`、`g1_retimed_45`、`g1_retimed_50` 已在父动作包中被替换。两段 `g1_start_50_left/right` 用于起停阶段。

| 输入或清单 | 规模与用途 |
| --- | --- |
| [打包片段清单](../../G1_work/runs/velocity-from-scratch-20261206/velocity-full-body-rehazenter/motions/packed/motion_names.json) | 实际训练动作名及裁剪范围，对应打包的关节、根部状态和帧结束索引 |
| [速度参考索引](../../G1_work/runs/velocity-from-scratch-20261206/velocity-full-body-rehazenter/motions/velocity-reference.jsonl) | 59,800 行。相邻原片范围经检查后可供连续取速度目标 |
| [外部教师清单](../../G1_work/runs/velocity-from-scratch-20261206/velocity-full-body-rehazenter/motions/external-motion-manifest.jsonl) | 129,376 行清单。启动日志报告实际建库 13,459 条录制来源、821,864 个候选起点 |
| [复核参考索引](../../G1_work/runs/velocity-from-scratch-20261206/velocity-full-body-rehazenter/motions/selection.json) | 123 条人工复核区间。启动时登记 2,698 个持续前行教师起点、143 个加速起点、108 个减速起点、108 个升速起点、131 个停车制动起点、85 个停稳起点 |
| [补充片段来源、阶段与裁剪明细](../../G1_work/runs/velocity-from-scratch-20261206/velocity-full-body-rehazenter/supplement/selection.json) | 103 段逐条列出来源、速度、帧范围和适用阶段 |
| [既有留出清单](../../G1_work/runs/bones-seed-backpack-ground-2cm-32000/official-velocity-from-080000-proprio10/gait-comparison/gait-targets.json) | 保留既有留出来源，并排除 `lafan1/g1/walk2_subject1.csv`、`walk2_subject3.csv`、`walk2_subject4.csv` 及其对应镜像 |

动作跟踪的参考起点按约 20% 自然参考、80% 扩充库按回报采样混合。速度参考的自然和其他合格窗口按 50%/50% 配置。自然样本按速度档、动作来源、录制片段、有效起点分层。最低速度分档的 BONES-SEED 来源权重为同档其他单一来源的两倍。0.10～0.85 m/s 的低速近直行参考使用已复核自然区间。外部指令按持续前行、起步、升降速、制动和停稳阶段寻找有效教师。参考速度由片段内当前帧前后各 12 帧估计，夹在相应片段范围内。

[数据组成及两段慢速起停修正测量](../../G1_work/runs/velocity-from-scratch-20261206/velocity-full-body-rehazenter/数据组成.json) · [自然样本取法](../../official-upstream/supermimic/src/supermimic/tasks/natural_walk.py#L17) · [参考速度读取](../../official-upstream/supermimic/src/supermimic/tasks/velocity.py#L53)

## 指令表、训练采样与实际覆盖

- 沿用整段方向配置 `expanded_phase=direction`，以种子 44 生成 30,000 轮长度的指令表，本次各执行前 250 轮。所有环境中的动作跟踪与速度任务各占一半。速度任务内部按参考和外部指令分来源。
- 速度环境的外部指令配置为走停 30%、组合 15%、长指令 55%。走停家族约 30% 分配停车专用周期，长指令家族约 20% 分配变速周期。启用小幅纠偏指令采样，组合家族约一半采用前速 0.10～0.50 m/s、侧速绝对值至多 `min(0.40×前速, 0.08)`、转向绝对值至多 0.20 rad/s。
- 长前进指令的标称档位为 0.10、0.15、0.20、0.25、0.30、0.35、0.40、0.45、0.50、0.75、1.25、2.0 m/s。前向模式占长指令 85%，后退、侧移、斜行各占 5%。普通长段周期 500～1,000 控制步，前向速度抖动 ±0.02 m/s，上限 2.0 m/s。
- 常规走停周期 250 步。停车专用周期 470 步，从 0.10 或 0.50 m/s 制动。变速周期以 0.10 m/s 起始，升到 0.35、0.45 或 0.50 m/s，再降回 0.10 m/s 保持 250 步。外部重置按设定抽取 25% 站姿起步，从部署站姿静止 1 秒，再用 1 秒升到抽中的 0.10～0.50 m/s 档位。

| 实际训练采样统计 | 0.100 组 | 0.025 组 |
| --- | ---: | ---: |
| 速度环境参考指令步数 | 225,047 | 225,047 |
| 速度环境外部指令步数 | 286,953 | 286,953 |
| 外部走停／组合／长指令步数 | 103,837／42,429／140,687 | 103,837／42,429／140,687 |
| 支撑参考有效帧数 | 17,748 | 17,748 |
| 支撑姿态展开匹配次数／候选步数 | 423,234／1,001,836 | 426,437／1,008,341 |
| 几何近似手髋低于 10 mm，左／右物理步数 | 8,760／7,839 | 14,421／17,901 |

手髋接近计数各组以 512,000 个速度环境物理控制步为统计基数。训练计数来自近似几何，评测距离来自外观网格凸包。两组首次更新的自然参考提议数和匹配数完全一致。[外部指令采样实现](../../official-upstream/supermimic/src/supermimic/tasks/navigation_commands.py#L28) · [0.100 训练日志](../../G1_work/runs/velocity-from-scratch-20261206/hand-hip-weight-17500-250/weight-0100/train.log) · [0.025 训练日志](../../G1_work/runs/velocity-from-scratch-20261206/hand-hip-weight-17500-250/weight-0025/train.log)

## 评测条件与结果

对两份补训权重各做 8 次原生 MuJoCo 平地回放。逐档降速走停路线从 0.50 m/s 经过 0.30、0.25、0.20、0.15 和 0.10 m/s 后停车，长直线路线以 0.30 m/s 保持 36 秒后停车。每条路线均测 0°、90°、180°、270°，关闭直线反馈。起点权重沿用同条件的已有回放。上臂角度按各朝向稳速段中位数后取平均，距离取各朝向与各帧的最小值。

| 指标 | 17,500 轮起点 | 0.100 补训 | 0.025 补训 |
| --- | ---: | ---: | ---: |
| 0.10 m/s 档上臂外展，左／右 | 30.9°／33.6° | 27.3°／21.4° | 25.9°／8.9° |
| 0.10 m/s 档手部朝向误差，左／右 | 56.2°／36.0° | 27.7°／15.7° | 26.4°／29.9° |
| 0.30 m/s 档右上臂外展 | 50.0° | 34.9° | 22.7° |
| 0.50 m/s 档右上臂外展 | 46.7° | 41.6° | 27.3° |
| 走停路线手髋最小间距 | 6.17 mm | 18.89 mm | −0.91 mm |
| 长直线手髋最小间距 | 0.68 mm | 18.89 mm | −3.81 mm |
| 走停路线沿线速度平均绝对误差 | 0.022 m/s | 0.007 m/s | 0.014 m/s |
| 长直线最大侧偏 | 0.880 m | 2.920 m | 0.212 m |
| 走停／长直线末秒停稳 | 4/4／4/4 | 4/4／0/4 | 4/4／4/4 |

在这次同种子对照里，降权重后右上臂在六个速度档均更靠近身体。左上臂在 0.10 m/s 仍外展约 26°，同档参考约 13°。右手在这一档的朝向也比 0.100 组更偏离参考。在 0° 起始朝向回放中，最小负间距来自右手与右髋外壳网格凸包重叠。按当前评判优先级，0.025 组适合保留作进一步观察全身姿态的起点，左右肩肘和掌向仍需一起对照参考。

[逐档角度、距离和路线报告](../../G1_work/runs/velocity-from-scratch-20261206/hand-hip-weight-17500-250/evaluation/评测报告.md) · [三组对比视频](../../G1_work/runs/velocity-from-scratch-20261206/hand-hip-weight-17500-250/evaluation/手髋间距权重_走停姿势对比.mp4) · [0° 起始朝向的最近部位与时间](../../G1_work/runs/velocity-from-scratch-20261206/hand-hip-weight-17500-250/evaluation/起始朝向0度最近部位.json)

## 三段训练的复现入口

第一阶段从随机参数开始，输出写到 `pretrain/logs/` 下的新时间戳目录。[第一阶段实际启动与历程](../../G1_work/runs/velocity-from-scratch-20261206/pretrain/logs/SuperMimic-GenCoord-G1/2026-12-06_14-30-05/checkpoints/step-100000/训练历程.md)

```bash
(
  set -euo pipefail
  cd /home/jeir/cyw/SuperMimic_ws
  WS="$PWD"
  RUN="$WS/G1_work/runs/velocity-from-scratch-20261206"
  PY="$WS/G1_work/.venv/Supermimic/bin/python"
  export PYTHONPATH="$WS/official-upstream/supermimic/src:$WS/official-upstream/mjlab_research/src"
  export MUJOCO_GL=egl WANDB_MODE=offline
  cd "$RUN/pretrain"
  "$PY" -u -m supermimic.scripts.train SuperMimic-GenCoord-G1 \
    --motion-file "$RUN/velocity/motions/packed" \
    --robot-xml "$WS/g1_backpack_mjlab/xmls/g1.xml" \
    --device cuda:0 --num-envs 4096 --env.seed 42 \
    --env.sim.mujoco.timestep 0.005 --env.decimation 4 \
    --env.sim.mujoco.iterations 30 --env.sim.mujoco.ls-iterations 50 \
    --runner.representation gencoord --runner.actor-obs proprio \
    --runner.history-length 10 --runner.velocity-distillation True \
    --runner.slot-mix.motion 0.5 --runner.slot-mix.velocity 0.5 \
    --runner.latent-bc-weight 0 --runner.sampling-mode return \
    --runner.buffer-size 1000 --runner.replay-ratio 16 \
    --runner.wm.horizon 8 --runner.wm.num-batches 10 --runner.wm.batch-size 2048 \
    --runner.policy.horizon 32 --runner.policy.num-batches 1 --runner.policy.batch-size 4096 \
    --runner.wm.lr 0.0002 --runner.policy.lr 0.0002 \
    --runner.max-iterations 100000 --runner.save-interval 5000 \
    --runner.run-name backpack-velocity-from-scratch-distill 2>&1 | tee -a train.log
)
```

第二阶段使用正式脚本的 `--pelvis-foot` 参数启动。它按原配置训练 30,000 轮并写入新的带时间戳目录。[第二阶段真实启动脚本备份](../../G1_work/runs/velocity-from-scratch-20261206/velocity-full-body-rehazenter-pelvis-foot/logs/SuperMimic-GenCoord-G1/2026-12-07_21-54-16/启动脚本.sh)

```bash
cd /home/jeir/cyw/SuperMimic_ws
bash G1_work/runs/velocity-from-scratch-20261206/velocity-full-body-rehazenter/start.sh --pelvis-foot
```

复现手髋权重补训时，在工作区根目录顺序执行以下命令。每次运行在各自组目录创建新的带时间戳保存目录，训练日志写到该组 `train.log`。第二阶段和补训的启动脚本均指向本记录列出的既有父权重路径。

```bash
cd /home/jeir/cyw/SuperMimic_ws
bash G1_work/runs/velocity-from-scratch-20261206/hand-hip-weight-17500-250/start.sh weight-0100
bash G1_work/runs/velocity-from-scratch-20261206/hand-hip-weight-17500-250/start.sh weight-0025
```

[启动脚本与全部命令行参数](../../G1_work/runs/velocity-from-scratch-20261206/hand-hip-weight-17500-250/start.sh) · [分组设计 0.100](../../G1_work/runs/velocity-from-scratch-20261206/hand-hip-weight-17500-250/weight-0100/run-design.json) · [分组设计 0.025](../../G1_work/runs/velocity-from-scratch-20261206/hand-hip-weight-17500-250/weight-0025/run-design.json)
