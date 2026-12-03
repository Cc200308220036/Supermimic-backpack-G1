# 背包 G1 从纯动作 140000 保存点接续速度控制训练

正式实验从纯动作组 `140000` 初始化，使用 **4096 个并行 MuJoCo 环境**，新增训练 **100,000 轮**。唯一训练入口为官方源码的 `supermimic.scripts.train`。由它直接读取本地权重与数据、配置背包环境并创建 `SuperMimicRunner`。

## 从十帧蒸馏保存点转入速度奖励训练

从工作区根目录运行下面的命令。`source_point` 指向选定的十帧蒸馏保存点，示例使用第 35,000 轮。速度索引的片段编号来自原始背包动作包，因此 `--motion-file` 使用与索引配对的 `data/packed`。训练输出位于当前目录下新建的带时间戳日志目录。

```bash
ws=$PWD
run="$ws/G1_work/runs/bones-seed-backpack-ground-2cm-32000"
source_point="$run/official-velocity-distillation/logs/SuperMimic-GenCoord-G1/2026-12-01_12-00-18/checkpoints/step-035000"
PYTHONPATH="$ws/official-upstream/supermimic/src:$ws/official-upstream/mjlab_research/src" \
WANDB_MODE=offline MUJOCO_GL=egl \
"$ws/G1_work/.venv/Supermimic/bin/python" -m supermimic.scripts.train SuperMimic-GenCoord-G1 \
  --device cuda:0 --num-envs 4096 --env.seed 42 \
  --robot-xml "$ws/g1_backpack_mjlab/xmls/g1.xml" --motion-file "$run/data/packed" \
  --initialize-from "$source_point" \
  --velocity-reference-index "$run/official-velocity-from-140000/preparation/velocity-reference.jsonl" \
  --runner.actor-obs proprio --runner.history-length 10 \
  --runner.slot-mix.motion 0.5 --runner.slot-mix.velocity 0.5 --runner.latent-bc-weight 0.1 \
  --env.sim.mujoco.timestep 0.005 --env.decimation 4 \
  --env.sim.mujoco.iterations 30 --env.sim.mujoco.ls-iterations 50 \
  --runner.wm.lr 0.0002 --runner.policy.lr 0.0002 \
  --runner.run-name backpack-proprio10-velocity --runner.max-iterations 100000 --runner.save-interval 5000
```

入口读取源保存点的动作网络、观测与指令统计、世界模型和动作价值网络。由蒸馏转入速度奖励时，新建速度价值网络；从十帧速度奖励保存点继续时，也载入其速度价值网络。两种方式都重新建立优化器和回放缓冲区。动作跟踪更新动作编码器和共享解码器，速度回报更新速度编码器，参考指令另加同帧编码对齐。保存记录中 `initial_step` 是源权重的累计轮数，`continuation_steps` 是本次新增轮数。

每个十帧速度奖励保存点包含 `policy_velocity.onnx`。输入为 933 维，前 930 维按观测字段排列，每个字段内连续放置由旧到新的 10 帧，顺序依次为重力投影、骨盆角速度、相对关节位置、关节速度、上一控制动作。末尾三维为水平朝向系前向速度、侧向速度和世界竖轴角速度。输出为 29 维原始关节动作，部署端沿用训练时的动作缩放和默认关节姿态。

## 1. 本次实验与论文的对应关系

| 项目 | 本次正式实验 |
| --- | --- |
| 按论文执行 | 4096 个环境，动作跟踪与速度控制各半。速度环境动态抽取参考或外部指令。速度任务使用表 A.6 奖励与跌倒判定，参考速度样本使用权重为 `0.1` 的同帧编码对齐。新增训练 100,000 轮。 |
| 接续条件 | 使用同一保存点的背包 G1 权重，沿用单帧广义坐标状态、现有速度编码器结构和 29 个关节动作的顺序。动作优化器只接收速度编码器参数。共享世界模型继续用新采集的仿真转移拟合。 |
| 论文原实验条件 | 论文附录 G 从头联合训练，使用十帧本体观测，参考库来自经筛选的 LAFAN1 和 BONES-SEED 走跑片段。论文的动作跟踪任务会继续训练共享解码器，本次接续用 `140000` 的既有解码器作为速度编码器的输出端。 |

依据为 [SuperMimic 论文附录 B、D、G](https://arxiv.org/pdf/2610.28480) 和 [纯动作组选点结果](../runs/bones-seed-backpack-ground-2cm-32000/official-48-motion-comparison/comparison.json)。实验名称采用 `official-velocity-from-140000`，报告将它记为按论文速度配置进行的背包 G1 接续实验。

## 2. 权重和数据准备

### 同一保存点的权重

准备 `runs/bones-seed-backpack-ground-2cm-32000/official-velocity-from-140000/initialization/`，将下表文件以左列名称放入目录。三个文件已按同一条本地训练记录核对。

| 文件 | 已核对的来源 | 接续用途 |
| --- | --- | --- |
| `actor.pt` | [评测目录中的 actor-best.pt](../runs/bones-seed-backpack-ground-2cm-32000/official-48-motion-comparison/actor-best.pt) | 加载完整动作网络，包括纯动作训练中未更新的速度编码器。 |
| `world_model.pt` | `/home/jeir/.local/share/wandb/artifacts/staging/tmp6g4j4e0p` | 加载共享动力学网络及其仿真参数统计。 |
| `critic.pt` | `/home/jeir/.local/share/wandb/artifacts/staging/tmp5jcw51qj` | 初始化动作价值网络，速度价值网络由本次训练建立。 |

加载时核对观测维度、状态与关节排列、动作缩放和归一化统计。接续计数单独记录为 `initial_step=140000` 和 `continuation_steps`，并重新建立优化器。初次采集前，用与部署相同的输入和批量形状记录动作分支输出，作为后续保存和重载的对照。 [选点记录](../runs/bones-seed-backpack-ground-2cm-32000/official-48-motion-comparison/official-motion-only-150000-step-140000.json) · [官方模型构建](../../official-upstream/supermimic/src/supermimic/runners/supermimic_runner.py#L112)

### 三类采集数据

| 用途 | 取数方式 |
| --- | --- |
| 动作跟踪 | 沿用 `data/packed`。现有背包动作包有 129,296 段、47,281,706 帧，采样频率为 50 赫兹。 |
| 参考速度 | 在同一数据包上准备 `preparation/velocity-reference.jsonl`。每行保存原包的片段索引和起止帧。筛选平地走跑片段，覆盖前进、后退、侧移、转向，保留可用的起停和完整换脚窗口。检查足底与地面接触和各方向覆盖，单独保存片段与帧数统计。按原始动作分组，镜像和原片在索引划分中归为同组。 |
| 外部速度 | 由并行 MuJoCo 环境在线采集。每个转移保存动作、执行前后状态、实际使用的指令、指令来源、复位标记和指令更新所需的计时信息。 |

本地参考速度索引从现有背包动作包构建，论文速度参考库包含 LAFAN1 的差异另行记录。现有 48 段参考清单用于动作分支复测。键盘起停评测使用 [固定站姿](../runs/bones-seed-backpack-ground-2cm-32000/evaluation/static-hold/reference.npz) 及其镜像和轻微屈膝版本。 [数据包统计](../runs/bones-seed-backpack-ground-2cm-32000/data/pack.json) · [动作清单](../runs/bones-seed-backpack-ground-2cm-32000/data/motions.jsonl)

当前参考索引记录原片内从零开始的帧号，结束帧为开区间。每个窗口最多 250 帧，并按足底离地距离检查左右脚的交替换脚。重新生成时，在 `G1_work/` 执行以下命令。 [参考索引](../runs/bones-seed-backpack-ground-2cm-32000/official-velocity-from-140000/preparation/velocity-reference.jsonl) · [覆盖统计](../runs/bones-seed-backpack-ground-2cm-32000/official-velocity-from-140000/preparation/velocity-reference-stats.json)

```bash
run=runs/bones-seed-backpack-ground-2cm-32000
.venv/Supermimic/bin/python -B -m data_tools.prepare_official_velocity \
  "$run/data" ../g1_backpack_mjlab/xmls/g1.xml \
  "$run/official-velocity-from-140000/preparation"
```

## 3. 官方源码入口

在现有 `SuperMimic-GenCoord-G1` 任务配置上设置背包模型，执行路径为 `supermimic.scripts.train → SuperMimicRunner`。准备文件由入口直接读取。

| 位置 | 实施内容 |
| --- | --- |
| [官方 train.py](../../official-upstream/supermimic/src/supermimic/scripts/train.py#L22) | 增加三个本地参数。`--robot-xml` 设置机器人模型，`--initialize-from` 读取同一保存点目录，`--velocity-reference-index` 载入参考速度索引并启用本文的速度训练。背包模型通过现有环境配置的机器人模型加载函数指定，随后直接创建官方运行器。 |
| [速度环境与任务输入](../../official-upstream/supermimic/src/supermimic/tasks/velocity.py) | 划分两个物理环境组，配置相应的奖励和结束条件。速度环境逐个维护指令来源和 250 步计时，并统一参考、外部指令及实测速度的坐标。 |
| [官方运行器](../../official-upstream/supermimic/src/supermimic/runners/supermimic_runner.py#L257) | 在采集前从本地加载模型，按任务标记写入和抽取仿真转移。负责按接续轮数保存两种控制的同一份动作权重及各价值网络。 |
| [速度世界模型环境](../../official-upstream/supermimic/src/supermimic/envs/velocity_world_model_env.py) 与 [官方动作学习器](../../official-upstream/supermimic/src/supermimic/learners/policy_learner.py#L99) | 按任务计算奖励、终止和价值目标。物理采集与世界模型展开共用速度评分公式，保留通过共享解码器传到速度编码器的梯度。动作轨迹用于拟合动作价值，速度轨迹用于更新速度编码器和速度价值。为本次配置接入表 A.5 的优化器和学习率调度。速度指令归一化按新样本单独拟合。 |

同时传入 `--initialize-from` 和 `--velocity-reference-index` 时启用本次续训。启动命令如下，准备目录和数据索引见第二节。保存点位于训练日志的 `checkpoints/` 下，分别保存两种任务的价值网络。

```bash
workspace=/home/jeir/cyw/SuperMimic_ws
work="$workspace/G1_work"
run="$work/runs/bones-seed-backpack-ground-2cm-32000"
experiment="$run/official-velocity-from-140000"
cd "$experiment" || exit 1

PYTHONPATH="$workspace/official-upstream/supermimic/src:$workspace/official-upstream/mjlab_research/src" \
WANDB_MODE=offline MUJOCO_GL=egl \
"$work/.venv/Supermimic/bin/python" -B -u -m supermimic.scripts.train SuperMimic-GenCoord-G1 \
  --device cuda:0 --num-envs 4096 --env.seed 42 \
  --robot-xml "$workspace/g1_backpack_mjlab/xmls/g1.xml" \
  --motion-file "$run/data/packed" \
  --initialize-from "$experiment/initialization" \
  --velocity-reference-index "$experiment/preparation/velocity-reference.jsonl" \
  --env.sim.mujoco.timestep 0.005 --env.decimation 4 \
  --env.sim.mujoco.iterations 30 --env.sim.mujoco.ls-iterations 50 \
  --runner.run-name official-velocity-from-140000 \
  --runner.representation gencoord --runner.actor-obs rep_state --runner.history-length 1 \
  --runner.slot-mix.motion 0.5 --runner.slot-mix.velocity 0.5 \
  --runner.latent-bc-weight 0.1 --runner.sampling-mode return \
  --runner.buffer-size 1000 --runner.replay-ratio 16 \
  --runner.wm.horizon 8 --runner.wm.num-batches 10 --runner.wm.batch-size 2048 \
  --runner.policy.horizon 32 --runner.policy.num-batches 1 --runner.policy.batch-size 4096 \
  --runner.wm.lr 0.0002 --runner.policy.lr 0.0002 \
  --runner.max-iterations 100000 --runner.save-interval 5000
```

### 本机 TensorBoard

运行 `G1_work/training/tensorboard_live.py`，传入本次运行的 `run-*.wandb` 文件和 `--logdir` 输出目录。每次运行使用独立的输出目录，TensorBoard 以该目录名显示这次运行。脚本每 2 秒读取新增日志，页面地址为 `http://127.0.0.1:6006/`。在页面右上角设置启用 **Reload data** 后，浏览器每 30 秒自动刷新曲线。端口可用 `--port` 指定。

## 4. 正式训练配置

| 项目 | 设置 |
| --- | --- |
| 规模和时间 | 单张显卡，4096 个物理环境，2048 个动作跟踪环境和 2048 个速度控制环境。物理步 5 毫秒，四个物理步对应一个 20 毫秒控制步。接续 100,000 轮，随机种子取 42。 |
| 世界模型 | 每个环境留 1000 个控制步的回放记录。每次更新抽取 10 批，每批 2048 个长度为 8 步的窗口。一次世界模型更新配一次动作网络更新。以官方 `replay_ratio=16` 和这组批量换算，平均每个并行采集步安排 0.4 次更新。 |
| 网络结构与展开 | 速度编码器沿用保存点的三维指令输入和原层宽，两个分支共用 32 维潜变量和同一个解码器。每批 4096 条轨迹，动作与速度各 2048 条，展开 32 步。动作网络分段反向传播，累加整批梯度后更新一次。分段更新逐段执行，展开所用的张量运算可单独编译。同一任务从自己的采集记录抽取起点。动作轨迹沿用参考跟踪评分，速度轨迹使用表 A.6。 |
| 优化 | 对照论文表 A.5，采用 Adam（自适应矩估计），单卡初始学习率 `2e-4`，动作优化器的两个动量系数为 `0.9 / 0.95`。学习率从新增训练的第 0 轮开始做余弦衰减，第 250,000 轮达到起点的 `0.03` 倍。梯度全局范数上限为 `1.0`，动作网络再逐元素裁剪到 `±0.1`。价值网络折扣为 `0.99`，广义优势估计系数为 `0.95`，每次更新训练 5 遍，每遍重新打乱后分成 4 批。 |
| 每步采集 | 沿用背包模型的摩擦、质心和编码器偏置的仿真随机化。物理采集在每个关节的归一化动作上加标准差 `0.1` 的独立高斯噪声，并记录实际送入仿真的动作。单帧状态沿用 `140000` 的观测处理。 |
| 保存 | 每完成 5000 轮把权重写入独立的保存目录，第 100,000 轮结束时显式保存。每份保存点记录新增轮数、采集的物理控制步总数、各任务更新次数、实际指令来源占比和速度坐标约定。 |

表 A.5 给出单卡批量、优化器和学习率调度，附录 G 给出速度实验长度与任务比例。上表中的背包模型、种子和保存周期为本项目配置。 [论文表 A.5](https://arxiv.org/pdf/2610.28480#page=16) · [论文附录 G](https://arxiv.org/pdf/2610.28480#page=18)

### 指令时序与坐标

1. 每个速度环境在复位时从当期选定参考窗口的首帧初始化。复位时和每 250 个控制步（5 秒）各自抽一次指令来源。以 50% 概率跟随参考速度，以 50% 概率使用外部指令。抽到外部指令后，在下次切换前保持目标。外部指令中 10% 取零，其余三个分量各自均匀采样。来源数量按实际记录统计。
2. 外部指令范围为前后速度 `[-1.5, 2.0]` 米/秒、横向速度 `[-1.32, 1.32]` 米/秒、偏航角速度 `[-3.35, 3.35]` 弧度/秒。线速度用仅含偏航的水平朝向坐标，偏航角速度用世界坐标竖轴分量。十帧实验先把各帧线速度转到各自的参考朝向，再取居中 25 帧均值。单帧实验先在世界坐标求均值，再按当前帧朝向转换。
   从蒸馏第 80,000 轮启动的连续参考对照保留原采样起点。同一原动作中帧号和存储位置均连续的合格窗口按一段播放，25 帧速度均值和动作编码器的未来帧共用该段边界。在有效片段末帧执行完一步后，物理仿真抽取新的参考起点，机器人继续运动。从回放状态开始的世界模型展开在该片段末帧停留。两条路径都按原来的 250 步时钟切换指令来源。这里采用作者公开动作跟踪代码的参考帧处理，论文附录 G 未单列速度实验的片尾规则。此前启动的实验使用每个短窗口的末帧补足指令周期。
3. 本步指令先生成，再计算关节动作，最后用执行后的状态和**同一条指令**评分。采集时记录当前速度指令、下一次切换的控制步和预先抽出的来源与目标。参考来源同时保存更新所用的片段和帧位置，让从最近采集状态出发的 32 步展开也能经过指令切换。速度环境切换指令或参考窗口时继续积分机器人位姿。跌倒时先记录本回合的终点状态，再复位。

[论文附录 G.1](https://arxiv.org/pdf/2610.28480#page=18) · [参考速度实现](../../official-upstream/supermimic/src/supermimic/tasks/velocity.py)

### 速度评分和编码对齐

| 项目 | 表 A.6 对应设置 |
| --- | --- |
| 水平速度与偏航速度 | 分别用目标误差的平方构造指数奖励。两项权重均为 `2.0`，误差尺度均为 `0.5`，水平速度使用两个分量的合成误差。 |
| 动作和关节 | 相邻两步动作差的平方和乘 `−0.3`。关节越过限位的量求和后乘 `−2`。 |
| 躯干姿态 | 侧倾角正弦的平方乘 `−4`。横滚与俯仰角速度的平方和乘 `−0.05`。 |
| 时间缩放与结束 | 每步总奖励乘 `0.02` 秒。骨盆根节点离地高度低于 `0.35` 米，或根坐标系重力单位向量的竖直分量 `u_z` 满足 `1 + u_z > 0.7` 时，记为跌倒。 |

速度价值网络按每步奖励上限 `0.08` 和折扣 `0.99` 计算价值上界。参考速度样本在同一时刻向动作编码器取目标潜变量，以均方差和权重 `0.1` 对齐速度编码器。动作编码器输出作为固定教师。外部速度样本用表 A.6 的速度奖励训练。零速站立由三维零指令与同一速度奖励表达。 [论文表 A.6](https://arxiv.org/pdf/2610.28480#page=16) · [论文附录 G.1](https://arxiv.org/pdf/2610.28480#page=18)

## 5. 运行验证与选权重

1. **首轮采集和更新。** 在正式规模下核对源码导入路径、背包模型、权重对应步数、两类环境与批次的实际数量。用一条跨过第 250 步的轨迹核对指令、实际动作、执行后状态和奖励的对应关系。首次优化后确认速度编码器参数发生有限变化，并用固定输入比对动作分支输出。
2. **论文速度评测。** 用三维指令组成三个二维平面，每个平面 `15 × 15`，每个平面去掉零点，共 672 项。从同一站姿发固定指令 5 秒，每项四次，计算末 2 秒平均速度误差相对于目标幅度的比值。报告成功试次的中位数及四次跌倒情况。项目复现取点时在每个轴的负向端点到零、零到正向端点各等分七段，保存实际坐标与评测种子。 [论文附录 G.2](https://arxiv.org/pdf/2610.28480#page=19)
3. **背包 G1 的键盘起停。** 混合组 `95000` 和新保存点用同一站姿、地面和物理速度目标评测，按各自输入坐标换算指令。单独测 `0.15 / 0.30 / 0.50 / 0.75` 米/秒和归零后的再次起步，记录恒速误差、停稳时间、承重脚接触点切向速度与躯干摆动。停稳沿用项目口径，水平速度小于 `0.05` 米/秒、偏航角速度绝对值小于 `0.10` 弧度/秒，并让双脚持续承重 1 秒。原生窗口的速度输入及显示读取保存点记录的坐标约定。 [现有走停评测](../evaluation/walk_stop.py#L100) · [原生窗口入口](../deploy/play_official_comparison.py)
4. **动作复测与选择。** 对候选保存点用同一批输入核对动作输出，再跑现有 48 段动作比较完成率与四类等权回报。选择时先看动作输出一致性与速度回合跌倒，再看速度误差、连续起停和步态。出现只在世界模型展开中改善的情况时，检查同一条 MuJoCo 轨迹在落脚、制动和静止阶段的单步预测误差。 [48 段评测条件](../runs/bones-seed-backpack-ground-2cm-32000/official-48-motion-comparison/conditions.json)
