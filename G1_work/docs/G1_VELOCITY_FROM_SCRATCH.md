# 背包 G1 的 SuperMimic 速度从零训练

本次训练优先覆盖 0.10～0.50 米/秒平地走停，使用 29 关节背包 G1 的广义坐标和十帧本体观测。第一阶段随机初始化，用旧实验留下的物理动作数据学习全身跟踪和速度蒸馏。新版第二阶段从本次第一阶段选定的权重出发，结合实际速度跟踪奖励和全身关节参考训练速度编码器。训练命令由操作者逐段启动。

## 数据与采样

- 两阶段共用 **59,723 段、10,997,282 帧**训练动作。按原片分组留出 15 个来源，其中 12 个来源原先还有 52 段片段及镜像留在动作包，本次已从动作数组、速度索引和教师清单中移出，并单独打包为 **10,998 帧**留出动作。[训练动作包和速度索引](../runs/velocity-from-scratch-20261206/velocity/motions) · [留出动作包](../runs/velocity-from-scratch-20261206/holdout-motion) · [留出原片清单](../runs/velocity-from-scratch-20261206/held-out-sources.json)
- 补充包共 **26 条、17,952 帧**，包括九档慢走、升降速、降速后稳走、制动和原地停稳。本次新增八条，从站立起步到 0.10、0.15、0.30 和 0.50 米/秒，每档覆盖左右脚先迈。镜像控制器直接在物理环境里跑出样本，并接受相同的速度、双脚停稳和间距检查。[补充片段清单](../runs/velocity-from-scratch-20261206/supplement/selection.json) · [运动测量](../runs/velocity-from-scratch-20261206/supplement/metrics.json)
- 第二阶段的指令包含五秒降速后稳走，以及从 0.10 和 0.50 米/秒制动、保持零速的专用周期。部分组合指令采样与直线反馈同量级的小横移和小转向。速度指令在 0.10～0.20 米/秒且纯前进时，增加按 `0.035 m/s` 误差尺度计算的平滑绝对误差项，权重 `0.10`。肩肘腕参考和手髋间距损失沿用已验证的设置，训练间距余量为 `10 mm`。 [本次训练配置](../runs/velocity-from-scratch-20261206/training-design.json)

## 第一阶段 从随机权重开始

在 Bash 终端执行。第一阶段训练 100,000 轮，每 5,000 轮保存一次。动作与速度环境各占一半，学习率均从 `0.0002` 起步。第 80,000 和 100,000 轮可用同样的路线回放，选择起步、交替落脚和收步表现更好的保存点进入第二阶段。

并行环境数和动作网络的批大小均为 `4096`，与 SuperMimic 论文附录 G 的速度蒸馏规模和表 A.5 的批大小一致。随机种子 `42` 和十帧本体观测沿用此前本地蒸馏，动作包使用上面整理的本批数据。 [论文附录 G](https://arxiv.org/pdf/2610.28480#page=18) · [表 A.5](https://arxiv.org/pdf/2610.28480#page=16) · [此前本地启动记录](../runs/bones-seed-backpack-ground-2cm-32000/official-velocity-from-080000-proprio10/navigation-mixed-50000/此前训练.md#1-official-velocity-distillation-bones-seed)

```bash
cd /home/jeir/cyw/SuperMimic_ws
WS="$PWD"
RUN="$WS/G1_work/runs/velocity-from-scratch-20261206"
PY="$WS/G1_work/.venv/Supermimic/bin/python"
export PYTHONPATH="$WS/official-upstream/supermimic/src:$WS/official-upstream/mjlab_research/src"
export MUJOCO_GL=egl WANDB_MODE=offline OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$RUN/pretrain"
cd "$RUN/pretrain"
set -o pipefail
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
  --runner.run-name backpack-velocity-from-scratch-distill 2>&1 | tee "$RUN/pretrain/train.log"
```

## 原第二阶段 速度指令控制记录

下例选择第一阶段第 80,000 轮。两份权重用同一条 29 秒走停路线、四个起始朝向、关闭直线反馈对比。第 80,000 轮四次都停稳，最大侧偏 0.129 米。第 100,000 轮四次都未停稳，最大侧偏 7.201 米。第 80,000 轮在降速后 0.10 米/秒的保持段，沿线平均实速只有 0.018 米/秒，第二阶段继续训练速度控制。 [同路线回放](../runs/velocity-from-scratch-20261206/evaluation/phase1-checkpoint-comparison/8万轮与10万轮同路线对比.mp4)

初始训练预算为 30,000 轮，每 2,500 轮保存一次。此阶段从第一阶段加载世界模型和动作网络，速度任务更新速度编码器，世界模型和价值网络继续学习。

```bash
cd /home/jeir/cyw/SuperMimic_ws
WS="$PWD"
RUN="$WS/G1_work/runs/velocity-from-scratch-20261206"
PY="$WS/G1_work/.venv/Supermimic/bin/python"
TOOLS="$WS/G1_work/runs/velocity-expanded-training-design/slow-walk-finetune"
DISTILL_STEP=080000
DISTILL_CKPT=$(find "$RUN/pretrain/logs" -type f \
  -path "*/checkpoints/step-$DISTILL_STEP/metadata.json" -printf '%h\n')
set -o pipefail
test -f "$DISTILL_CKPT/actor.pt" && \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" "$TOOLS/train.py" \
  --design "$RUN/training-design.json" \
  --supplement "$RUN/supplement" --output "$RUN/velocity" \
  --initialize-from "$DISTILL_CKPT" \
  --envs 2048 --steps 30000 --save-interval 2500 \
  --straight-line --hand-clearance-weight 0.10 2>&1 | tee "$RUN/velocity/train.log"
```

两阶段的保存点分别位于 `pretrain/logs/` 和 `velocity/logs/`。如果重复启动产生多个同轮保存点，将变量直接设为选中的完整检查点目录。模型导出文件和接续权重保存在同一检查点。模型和训练日志的目录由每次启动时间区分。

## 新版第二阶段 速度控制与全身监督

从第一阶段 `step-080000` 重新训练第二阶段，共 **30,000 轮**，使用 **2,048** 个环境，每 **2,500** 轮保存一次。动作与速度环境各占一半，共享关节动作网络沿用第一阶段权重。速度编码器、世界模型和价值网络继续学习。沿用原第二阶段的动作包、速度指令分布、直行奖励和手髋间距奖励，便于比对相同训练轮数。

肩肘腕继续使用原有参考，腿和腰从训练开始就学习配对参考的关节目标。匹配沿用对支撑脚、足部状态和走停阶段的检查。外部指令配对还检查参考片段同一时刻的前速，按同一片段内居中的 25 帧求均值，和指令前速的差值须在 `max(0.035 米/秒, 目标前速的 15%)` 以内。轨迹越过所选参考片段末尾时停止这项全身监督，其余训练损失照常计算。

第 15,000 轮的 250 轮试验使用 `0.25` 的腿腰监督权重。关闭直线反馈时，起步后的 0.10 米/秒实速由接近零升到 `0.092 米/秒`，最大侧偏也由 `0.412 米` 增到 `1.787 米`。新版把腿腰监督权重设为 `0.15`，配合更贴近指令前速的参考，从第二阶段起点同时学习步态和控速。 [250 轮对比结果](../runs/velocity-from-scratch-20261206/full-body-supervision-250/evaluation/comparison.json)

### 启动新版第二阶段

在 Bash 终端执行。命令复用已经打包好的训练数据，日志和新权重写入 `velocity-full-body/`。

```bash
(
  set -euo pipefail
  cd /home/jeir/cyw/SuperMimic_ws
  WS="$PWD"
  RUN="$WS/G1_work/runs/velocity-from-scratch-20261206"
  OUT="$RUN/velocity-full-body"
  PY="$WS/G1_work/.venv/Supermimic/bin/python"
  TOOLS="$WS/G1_work/runs/velocity-expanded-training-design/slow-walk-finetune"
  DISTILL_CKPT="$RUN/pretrain/logs/SuperMimic-GenCoord-G1/2026-12-06_14-30-05/checkpoints/step-080000"
  mkdir -p "$OUT"
  if [[ ! -e "$OUT/motions" ]]; then
    ln -s "$RUN/velocity/motions" "$OUT/motions"
  fi
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" "$TOOLS/train.py" \
    --design "$RUN/training-design.json" \
    --supplement "$RUN/supplement" --output "$OUT" \
    --initialize-from "$DISTILL_CKPT" \
    --envs 2048 --steps 30000 --save-interval 2500 \
    --straight-line --hand-clearance-weight 0.10 --full-body-weight 0.15 \
    2>&1 | tee -a "$OUT/train.log"
)
```

### 对比同轮权重

先对比第 `002500` 轮，可把 `STEP` 改成 `015000` 或 `030000`。新旧权重跑同一条 29 秒、0.10～0.50 米/秒走停路线，每次用四个起始朝向，分别开启和关闭直线反馈。优先看起步后和降速后的 0.10 米/秒能否稳定走，再看摆动脚清地、支撑脚滑动、躯干倾角、路线侧偏、手部间距和末秒停车。全身监督是否有效以步态与速度一起改善为准。

```bash
(
  set -euo pipefail
  cd /home/jeir/cyw/SuperMimic_ws
  WS="$PWD"
  RUN="$WS/G1_work/runs/velocity-from-scratch-20261206"
  OUT="$RUN/velocity-full-body"
  PY="$WS/G1_work/.venv/Supermimic/bin/python"
  TOOLS="$WS/G1_work/runs/velocity-expanded-training-design/slow-walk-finetune"
  ROUTE="$RUN/evaluation/phase2-checkpoint-comparison/route.json"
  STEP=002500
  OLD="$RUN/velocity/logs/SuperMimic-GenCoord-G1/2026-12-07_04-06-16/checkpoints/step-$STEP"
  NEW=$(find "$OUT/logs" -type f \
    -path "*/checkpoints/step-$STEP/metadata.json" -printf '%h\n' | sort | tail -n 1)
  export PYTHONPATH="$WS/G1_work:$WS/official-upstream/supermimic/src:$WS/official-upstream/mjlab_research/src"
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
  test -f "$NEW/policy_velocity.onnx"
  "$PY" "$TOOLS/evaluate.py" "$OLD" "原第二阶段-$STEP" --min-speed 0.10 \
    --compare-line-feedback --check-upper-body --routes "$ROUTE" --output "$OUT/evaluation"
  "$PY" "$TOOLS/evaluate.py" "$NEW" "新版第二阶段-$STEP" --min-speed 0.10 \
    --compare-line-feedback --check-upper-body --routes "$ROUTE" --output "$OUT/evaluation"
)
```

## 从第一阶段重训第二阶段 加入原速修正动捕

以第一阶段 `step-100000` 为起点，在独立目录从第二阶段第 0 轮训练。使用 4,096 个并行环境和十帧本体观测，动作与速度环境各占一半。动作网络的训练批大小为 4,096，世界模型的批大小为 2,048。训练 30,000 轮，每 2,500 轮保存一次。

动作网络中的速度编码器负责将速度指令和本体观测映射到动作表示，共享解码器再结合本体观测输出关节目标。本阶段联合训练速度编码器和共享解码器，手臂与腿腰监督可以同时更新这两部分。动作跟踪编码器和动作侧归一化统计沿用第一阶段。动作跟踪环境的回报也更新共享解码器，正式复测时应额外检查动作跟踪表现。世界模型和两个价值网络参与训练，动作价值网络沿用父权重，速度价值网络重新初始化。

肩肘腕监督权重为 `0.25`，腿腰监督权重为 `0.15`，参考按速度和步相配对。加上权重 `0.35` 的支撑姿态奖励，配对到同一支撑阶段时约束支撑腿的髋膝和躯干姿态。额外的逐帧步相复核保持关闭。沿用手髋间距权重 `0.10` 和 `10 mm` 余量，以及航向权重 `0.35` 和横向速度权重 `0.15` 的直行奖励。起步、变速、停车和低速误差项沿用原设置。支撑姿态短训改善了下肢贴近参考的程度，侧偏和最小手距需随正式保存点一起复核。[训练配置](../runs/velocity-from-scratch-20261206/velocity-full-body-rehazenter/run-design.json)

补充动作包共 103 段、28,319 帧。81 段 Rehazenter C1 原速参考覆盖 0.300～0.493 米/秒，已校正掌心方向与肩肘间距。5 段卡内基梅隆大学动捕覆盖 0.10～0.30 米/秒，沿用已有低速处理。15 段背包 G1 参考提供起步、变速、制动和停稳，其中两条 0.10 米/秒起停参考已修正肘肩以留出手髋间距，骨盆、腰腿轨迹和阶段标注保留原样。另有两段从 0.35 和 0.50 米/秒降到 0.10 米/秒后的已校准稳走参考。通用动作库、留出的原片和速度指令分档沿用原设置。[数据组成与间距测量](../runs/velocity-from-scratch-20261206/velocity-full-body-rehazenter/数据组成.json)

由操作者运行以下命令。训练日志和权重写入 `velocity-full-body-rehazenter/`。

```bash
bash /home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-from-scratch-20261206/velocity-full-body-rehazenter/start.sh
```

第 2,500 和 10,000 轮可以和原新版第二阶段的同轮权重对比。比较包含起始权重、并行环境数和参考数据等变化。沿用 0.50 米/秒起步、逐档降到 0.10 米/秒再停车的路线，四个起始朝向均关闭直线反馈。重点看 0.10 米/秒实际速度、降速时的交替落脚、手臂姿态和最大侧偏。[同路线指令](../runs/velocity-from-scratch-20261206/rehazenter-arms-250/evaluation/route.json)

### 第二阶段加入骨盆和落脚对齐

沿用上面的第一阶段第 100,000 轮权重、4,096 个环境和同一动作库，第二阶段训练 30,000 轮，每 2,500 轮保存一次。上肢、腿腰、支撑姿态、直行和手髋间距的设置沿用上一版，速度编码器和共享解码器继续联合训练。

新增权重 `0.20` 的骨盆与落脚奖励。沿用支撑姿态奖励选出的同一参考帧，在速度和支撑脚匹配的持续前行及减速片段中，对齐骨盆高度、前后与左右倾角、双脚相对骨盆的前后与左右位置、鞋底离地高度。脚的位置按各自骨盆朝向换算，允许机器人从不同位置和朝向起步。训练时使用参考动作，部署时沿用速度指令与本体观测。

```bash
bash /home/jeir/cyw/SuperMimic_ws/G1_work/runs/velocity-from-scratch-20261206/velocity-full-body-rehazenter/start.sh --pelvis-foot
```

日志和保存权重写入同级 `velocity-full-body-rehazenter-pelvis-foot/` 目录。与本节上一版使用同一降速走停路线和相同轮次比较，重点看骨盆起伏与侧倾、落脚位置和摆动脚高度，同时记录速度误差、侧偏及手髋间距。

## 选权重与复测

每份候选先用原有两条 3 秒和 6 秒变速路线、四个起始朝向做反馈开关对照，再测独立的变速组合和长直线。以 0.10 米/秒稳走均值 `0.09～0.11`、10 米路段最大侧偏 `≤0.10 m`、停车末秒连续双脚支撑且水平速度 `<0.05 m/s` 为初版判定。手部检查覆盖髋腿、骨盆、躯干、背包和另一只手，正侧面回放用于复核摆臂和收步。几何检测记录的是网格凸包间距，对间距为零或负数的候选帧再复核外壳三角面。

下例选新版第二阶段第 30,000 轮。第一阶段也可用同一个评测入口，把检查点改成 `DISTILL_CKPT`。

```bash
cd /home/jeir/cyw/SuperMimic_ws
WS="$PWD"
RUN="$WS/G1_work/runs/velocity-from-scratch-20261206"
PY="$WS/G1_work/.venv/Supermimic/bin/python"
TOOLS="$WS/G1_work/runs/velocity-expanded-training-design/slow-walk-finetune"
STEP=030000
CHECKPOINT=$(find "$RUN/velocity-full-body/logs" -type f \
  -path "*/checkpoints/step-$STEP/metadata.json" -printf '%h\n' | sort | tail -n 1)
export PYTHONPATH="$WS/G1_work" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
test -f "$CHECKPOINT/policy_velocity.onnx" && \
  "$PY" "$TOOLS/evaluate.py" "$CHECKPOINT" "repeat-$STEP" --min-speed 0.10 \
  --compare-line-feedback --check-upper-body --output "$RUN/velocity-full-body/evaluation" && \
  "$PY" "$TOOLS/evaluate.py" "$CHECKPOINT" "holdout-$STEP" --min-speed 0.10 \
  --compare-line-feedback --check-upper-body --routes "$RUN/held-out-routes.json" \
  --output "$RUN/velocity-full-body/evaluation"
```

直线反馈在评测中使用仿真位置与航向，训练的组合指令提供小幅纠偏样本。真机上使用同一个外层控制时，需要持续估计位置和航向。 [训练入口](../runs/velocity-expanded-training-design/slow-walk-finetune/train.py) · [评测入口](../runs/velocity-expanded-training-design/slow-walk-finetune/evaluate.py)
