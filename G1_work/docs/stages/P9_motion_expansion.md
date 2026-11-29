# P9 扩大动作集合与评测范围

5090 已完成数据扩充、对照训练、物理评测和导出。两组候选的名义长时误差均高于预先记录的要求，P9 整体验收未通过。部署继续使用原 P5 第 2048 轮，Mac 回归待执行。

5090 使用 `G1_work/.venv/Supermimic/bin/python`，实测 CPython 3.13.18、PyTorch 2.15.0+cu132、MuJoCo 4.0.1、Warp 1.19.0，CUDA 设备为 NVIDIA GeForce RTX 5090。开始时磁盘可用 252 GiB，显卡占用 18 MiB，未发现既有 P9 作业。两套上游工作树与 [P8 工程记录](../STATUS.md) 中的提交一致。初始权重为 `runs/p5-multi-refine-20261125/checkpoints/iter-002048`。新进程复核快照文件后，Actor、世界模型和 Critic 固定输入输出的最大绝对差均为 0。

## 参考和比较条件

`bones-seed-g1-50hz-p9-v1` 保留原训练 37 段和验证 11 段的相对顺序，分别追加 22 段、11 段。合计 59 段训练、17,738 帧，22 段验证、7,278 帧。训练与验证分别来自 44 位和 12 位采集者，采集者无交集。新增候选 64 段，13 段未通过运动学检查，18 段通过检查后保留备用。逐段来源、类别、帧数、时长、关节顺序、文件校验值和筛选理由均可复核。[数据清单](../../configs/data/bones_seed_p9_manifest.json) · [训练顺序](../../configs/data/bones_seed_p9_train.txt) · [验证顺序](../../configs/data/bones_seed_p9_validation.txt)

| 新增动作 | 训练 | 验证 |
| --- | ---: | ---: |
| 长行走 | 4 | 2 |
| 慢走 | 4 | 2 |
| 快走 | 4 | 2 |
| 起步 | 2 | 1 |
| 停步 | 4 | 2 |
| 转向 | 4 | 2 |

慢走的平均朝向前速为 0.444–0.514 m/s，快走为 1.239–1.694 m/s，长行走为 0.292–0.498 m/s。速度取 50 Hz 参考骨盆速度在其朝向上的逐帧投影后求均值。

长时对照使用 `walk_ff_loop_180_001__A022`。原始完整片段为 2,476 帧（120 Hz），重采样后为 1,032 帧（50 Hz），闭环执行 20.64 s。参考无接缝，模型从首帧初始化，物理积分及观测历史持续到终止。采集者 A022 只出现在验证。原首选 A021 因足底超过允许穿地深度被剔除。[长时参考清单](../../configs/eval/p9_long_set.json) · [长时协议](../../configs/eval/p9_long.json)

5090 的 P9 普通时限为 26 s。机器人保持 4.1 kg 背包、广义坐标（GenCoord）表示、29 个位置目标、93 维本体观测与十帧历史、640 维 Actor 目标，物理步 5 ms、控制步 20 ms。名义种子 42 和变化种子 43 使用相同片段顺序，分别报告。更换种子会同时更换足底摩擦、躯干质心和编码器偏置的启动抽样。逐步数据保留终止前的物理状态与自动重置后的观测。

正式训练前记录了三组比较条件。旧 48 段沿用 10 s 时限，训练至少 30/37、验证至少 8/11，首段自然结束且骨盆位置均差 ≤0.20 m、关节平均绝对误差 ≤0.35 rad。新增名义评测要求训练至少 18/22、验证至少 9/11，且各验证类别至少完成一段。单条长参考名义要求自然结束、骨盆位置均差 ≤0.25 m、关节平均绝对误差 ≤0.35 rad，同时相对原权重新增验证完成数增加，或同条件长参考水平均差降低至少 0.02 m 且关节均差增加至多 0.05 rad。候选按是否满足要求、新增名义验证完成数、变化种子长参考完成、名义长参考水平均差、旧验证与训练完成数及迭代顺序排序。[比较规则](../../configs/eval/p9_acceptance.json) · [新增协议](../../configs/eval/p9_added.json) · [旧 48 段协议](../../configs/eval/p5_tracking.json)

## 原权重长时回放

| 种子 | 终止 | 骨盆位置均差 m | 关节平均绝对误差 rad | 水平均差 m（前 / 中 / 后） | 末步水平偏差 m |
| --- | --- | ---: | ---: | --- | ---: |
| 42 | 1,032 步，参考结束 | 0.6044 | 0.1024 | 0.1226 / 0.8048 / 0.8845 | 0.8866 |
| 43 | 1,032 步，参考结束 | 0.4506 | 0.1277 | 0.1661 / 0.5848 / 0.6000 | 0.6031 |

两次回放在约 7–10 s 明显偏离参考。第 10 秒沿参考骨盆朝向分别超前 0.928 m 和 0.440 m，横向偏差分别为 0.204 m 和 0.437 m。随后水平距离大致维持在各自的水平。两条轨迹的启动首步水平偏差均小于 1 mm，两个种子均以参考结束终止。Actor 目标提供未来关节位置、关节速度和相对骨盆朝向。相对骨盆平移进入世界模型目标。当观测历史和相对朝向相同时，世界坐标中的整体平移对 Actor 输入不变，Actor 缺少以水平位置误差直接修正动作的信号。两组启动抽样会同时改变三个物理量，轨迹显示启动条件与漂移幅值有关，单项影响仍待区分。[5090 成对回放](../../runs/evaluation-batch-p9-p5-long-20261125/batch.json)

逐步轨迹记录水平漂移、关节误差、接触和力矩饱和，每段汇总包含双足滑动速度。长参考额外检查了自然结束、普通时限和两者同一步出现，结果区分两种信号，并分别保存自动重置前后的状态。[终止检查](../../runs/p9-data-20261125/long-termination/cases.json)

## 训练实测

三次训练均从原第 2048 轮严格加载世界模型、Actor、Critic 和归一化，分别建立优化器和回放。数据覆盖实验保留网络、5×10⁻⁵ 学习率、512 个并行环境、首帧采样及启动随机设置，将训练时限延长至 26 s 以容纳长参考。均匀采样实验在同一份数据和预算下改为按合法参考帧均匀起跑。上游环境在自动重置时保护片段末帧，曝光以真实预动作参考帧计数。[实际配置、命令、进程号及逐片段曝光](../../runs/p9-data-20261125/training-runs.json)

| 训练 | 物理转移 | 世界模型 / Actor / Critic 更新 | 循环秒数 | 稳态采样，转移/s | 进程显存峰值 MiB |
| --- | ---: | --- | ---: | ---: | ---: |
| 384 轮试跑 | 197,120 | 378 / 378 / 7,560 | 110.65 | 15,716 | 2,982 |
| 第 2048 轮，首帧采样 | 1,049,088 | 2,042 / 2,042 / 40,840 | 322.56 | 11,206 | 2,966 |
| 第 2048 轮，均匀参考帧采样 | 1,049,088 | 2,042 / 2,042 / 40,840 | 333.15 | 10,351 | 2,966 |

两次正式实验分别覆盖全部 59 段，每段物理转移范围为 10,611–56,189 和 6,444–131,599。步数包含第 0 轮采集，正式实验与评测曾共用显卡，表中吞吐按实际采样阶段计。两次正式实验的世界模型 `Loss/state` 在前后各 64 次更新的中位数分别为 0.02488→0.03198 和 0.03311→0.01981，想象回报指标 `Policy/reward` 分别为 24.19→25.84 和 25.20→27.42。真实物理回报全程均值分别为每次转移 0.08172、0.08506。想象回报按预测时域及步长换算，闭环结果用于候选排序。

## 长时候选复跑

384 轮试跑的名义骨盆位置均差为 1.3361 m。两组正式实验各回放第 512、1024、1536 和 2048 轮。从两组中分别选名义长时误差最小的首帧采样第 1024 轮和均匀参考帧采样第 512 轮，进入双种子复跑和全量比较。首帧采样第 1024 轮首次名义筛选为 0.5699 m，独立复跑为 0.6134 m，改善幅度未在复跑中重现。[512 轮筛选](../../runs/evaluation-batch-p9-formal512-long-20261125/batch.json) · [1024 轮筛选](../../runs/evaluation-batch-p9-formal1024-long-20261125/batch.json) · [首帧采样后期](../../runs/evaluation-batch-p9-late-data-long-20261125/batch.json) · [均匀采样后期](../../runs/evaluation-batch-p9-late-phase-long-20261125/batch.json)

| 候选 | 种子 | 完成秒数 | 骨盆位置均差 m | 关节平均绝对误差 rad | 水平均差 m（前 / 中 / 后） | 背包接触步数 |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| 首帧采样第 1024 轮 | 42 | 20.64 | 0.6134 | 0.1192 | 0.2713 / 0.8170 / 0.7513 | 9 |
| 首帧采样第 1024 轮 | 43 | 20.64 | 0.4242 | 0.1260 | 0.2120 / 0.5794 / 0.4797 | 31 |
| 均匀采样第 512 轮 | 42 | 20.64 | 0.6813 | 0.1258 | 0.2954 / 0.8685 / 0.8793 | 0 |
| 均匀采样第 512 轮 | 43 | 20.64 | 0.2813 | 0.1132 | 0.2042 / 0.3221 / 0.3169 | 0 |

均匀采样第 512 轮在变化种子上相对原权重改善 0.1694 m，名义种子增加 0.0768 m。两组候选均在名义长参考超出 0.25 m 要求。新进程核对两份快照，首帧采样的固定输入输出最大绝对差为 `2.98e-8`，均匀采样为 0。[首帧采样长轨迹](../../runs/evaluation-batch-p9-data-final-long-20261125/batch.json) · [均匀采样长轨迹](../../runs/evaluation-batch-p9-phase-final-long-20261125/batch.json)

## 旧集回归及分组对照

名义结果如下，各单元格给出训练、验证完成数。原权重使用相同名义启动条件下的 P6 对照。

| 旧动作类别 | 原第 2048 轮 | 首帧采样第 1024 轮 | 均匀采样第 512 轮 |
| --- | --- | --- | --- |
| 前行 | 9/9 · 3/3 | 9/9 · 3/3 | 9/9 · 3/3 |
| 站立 | 9/9 · 3/3 | 9/9 · 3/3 | 9/9 · 3/3 |
| 停步 | 10/10 · 2/2 | 10/10 · 2/2 | 9/10 · 2/2 |
| 转向 | 9/9 · 3/3 | 9/9 · 3/3 | 9/9 · 3/3 |

首帧采样虽完成旧 48 段，首段骨盆位置均差 0.2770 m，关节平均绝对误差 0.0913 rad。末步骨盆高度与参考相差约 2 mm，水平距离约 0.575 m。均匀采样首段分别为 0.0943 m 和 0.0910 rad，达到 P5 名义要求。其 `walk_ff_stop_360_R_003__A175` 在 1.78 s 触发骨盆高度终止，终止积分后的高度为 0.498 m，参考为 0.777 m，差值超过 0.25 m。[旧集首帧采样批次](../../runs/evaluation-batch-p9-data-final-regression-20261125/batch.json) · [旧集均匀采样批次](../../runs/evaluation-batch-p9-phase-final-regression-20261125/batch.json) · [停步失败录像](../../runs/p9-uniform-phase-20261125/evaluation-p9-phase-final-regression-20261125-seed-42-iter-000512-full/walk_ff_stop_360_R_003__A175.mp4)

新增名义对照中，原权重和首帧采样均完成训练 22/22、验证 11/11。均匀采样完成训练 21/22、验证 11/11。少完成的 `turn_walk_000_L_003__A042` 在 2.08 s 触发骨盆倾斜终止。[新增原权重](../../runs/evaluation-batch-p9-p5-added-20261125/batch.json) · [新增首帧采样](../../runs/evaluation-batch-p9-data-final-added-20261125/batch.json) · [新增均匀采样](../../runs/evaluation-batch-p9-phase-final-added-20261125/batch.json) · [转向失败轨迹](../../runs/p9-uniform-phase-20261125/evaluation-p9-phase-final-added-20261125-seed-42-iter-000512-full/episodes/turn_walk_000_L_003__A042.json)

变化种子单独统计。原权重的 `turn_walk_045_L_002__A043` 在 2.48 s 触发骨盆高度终止。首帧采样完成该转向，同一批次的 `walk_ff_start_180_R_very_fast_002__A450` 在 3.42 s 触发骨盆高度终止。均匀采样完成全部新增参考，旧集的 `walk_ff_stop_360_R_003__A175` 在 1.04 s 触发骨盆高度终止。

| 变化种子 43 | 旧训练 / 验证完成 | 旧首段骨盆均差 m | 新增训练 / 验证完成 |
| --- | ---: | ---: | ---: |
| 原第 2048 轮 | 37/37 · 11/11 | 0.2351 | 21/22 · 11/11 |
| 首帧采样第 1024 轮 | 37/37 · 11/11 | 0.3196 | 21/22 · 11/11 |
| 均匀采样第 512 轮 | 36/37 · 11/11 | 0.1267 | 22/22 · 11/11 |

成对比较核对了参考顺序、物理步与普通时限、启动抽样、载荷、重力和终止阈值。首帧采样第 1024 轮是实验排序首位，均匀采样第 512 轮提供变化种子下的改善数据。候选资格均为未通过。报告保留每个新旧片段的完成数、终止原因和两项误差变化。[成对比较](../../runs/p9-data-20261125/selection.json)

每组批次索引指向逐段 JSON、CSV、完整轨迹、异常索引以及录像。定机位录像以 25 帧每秒保存初始与终止物理状态。[长参考走完录像](../../runs/p5-multi-refine-20261125/evaluation-p9-p5-long-20261125-seed-42-iter-002048-full/walk_ff_loop_180_001__A022.mp4)

## Mac 交接和本机复核

交接目录 `artifacts/p9-mac-handoff-20261125` 包含原权重 `reference-p5`、首帧采样 `candidate-p9` 和均匀采样 `candidate-uniform`。每包包含 81 段参考、场景、关节控制映射、文件清单、10 组实测同输入对照以及 10 s 旧集独立回归入口。交接代码可从 `code/` 独立运行。[Mac 复现命令](../../artifacts/p9-mac-handoff-20261125/README.md)

5090 主机使用 Linux 原生 MuJoCo 与 ONNX 参考解释器，校验三包各 123 个文件，并逐包执行 81 段。下表为 Linux 主机结果，Mac 原生 MuJoCo 与 ONNX Runtime 回归待执行。

| 包 | 同输入动作最大绝对差 | 旧训练 / 验证完成 | 新增完成 | 长参考骨盆位置均差 m |
| --- | ---: | --- | ---: | ---: |
| 原权重 | `8.34e-7` | 37/37 · 11/11 | 33/33 | 0.6818 |
| 首帧采样第 1024 轮 | `1.19e-6` | 36/37 · 11/11 | 33/33 | 0.7897 |
| 均匀采样第 512 轮 | `7.15e-7` | 36/37 · 11/11 | 32/33 | 1.1565 |

旧集的 Linux 原生回放中，原权重、均匀采样达到 P5 要求，首帧采样首段骨盆位置均差 0.3128 m。Mac 包记录名义启动条件，变化种子的 GPU 数据随报告交接。[原权重本机报告](../../artifacts/p9-mac-handoff-20261125/host-reference-p5-full.json) · [首帧本机报告](../../artifacts/p9-mac-handoff-20261125/host-candidate-p9-full.json) · [均匀本机报告](../../artifacts/p9-mac-handoff-20261125/host-candidate-uniform-full.json)

## 5090 复现

从工程目录执行。新运行目录和新评测标签用于保留既有结果。

```bash
cd /home/jeir/cyw/SuperMimic_ws/G1_work
P=/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python
BASE=runs/p5-multi-refine-20261125/checkpoints/iter-002048
REV=2f59b2077b9da34dd4e43618e705c7cb962c9a66
RAW="data/raw/bones_seed/$REV"
NPZ="data/processed/bones_seed/$REV/50hz-p9-v1"
DATA_RUN=runs/p9-data-repeat
mkdir -p "$DATA_RUN"

for KIND in candidates transitions; do
  LIST="configs/data/bones_seed_p9_$KIND.json"
  "$P" -B -m data_tools.bones_seed extract "$RAW/g1.tar.gz" "$LIST" "$RAW"
  "$P" -B -m data_tools.bones_seed convert "$LIST" "$RAW" "$NPZ" \
    "$DATA_RUN/conversion-$KIND.json" --input-fps 120
  env -u DISPLAY -u WAYLAND_DISPLAY MUJOCO_GL=egl "$P" -B -m data_tools.review_bones \
    "$DATA_RUN/conversion-$KIND.json" "$NPZ" "$DATA_RUN/review-$KIND.json" \
    --robot-xml ../g1_backpack_mjlab/xmls/g1.xml
done
env -u DISPLAY -u WAYLAND_DISPLAY MUJOCO_GL=egl "$P" -B -m data_tools.publish_p9 \
  "$DATA_RUN/review-candidates.json" "$DATA_RUN/review-transitions.json"
"$P" -B -m unittest discover -s tests -v

"$P" -B -m evaluation.evaluate_checkpoints "$BASE" --label p9-source-long-repeat \
  --seed 42 --seed 43 --protocol configs/eval/p9_long.json \
  --evaluation-set configs/eval/p9_long_set.json --video
"$P" -B -m evaluation.evaluate_checkpoints "$BASE" --label p9-source-added-repeat \
  --seed 42 --seed 43 --protocol configs/eval/p9_added.json \
  --evaluation-set configs/eval/p9_added_set.json --video

"$P" -B -m training.train_backpack multi p9-trial-repeat --config configs/train/p9_trial.json \
  --cache-from p5-multi-refine-20261125 --initialize-from "$BASE"
"$P" -B -m training.train_backpack multi p9-data-only-repeat --config configs/train/p9_data_only.json \
  --cache-from p9-trial-repeat --initialize-from "$BASE"
"$P" -B -m training.train_backpack multi p9-uniform-phase-repeat --config configs/train/p9_uniform_phase.json \
  --cache-from p9-trial-repeat --initialize-from "$BASE"
```

指定已发布快照后可重跑三组比较及导出。可用 `runs/p9-uniform-phase-20261125/checkpoints/iter-000512` 替换 `CHECKPOINT`，并采用新标签与包目录。

```bash
CHECKPOINT=runs/p9-data-only-20261125/checkpoints/iter-001024
"$P" -B -m evaluation.evaluate_checkpoints "$CHECKPOINT" --label p9-candidate-long-repeat \
  --seed 42 --seed 43 --protocol configs/eval/p9_long.json \
  --evaluation-set configs/eval/p9_long_set.json --video
"$P" -B -m evaluation.evaluate_checkpoints "$CHECKPOINT" --label p9-candidate-added-repeat \
  --seed 42 --seed 43 --protocol configs/eval/p9_added.json \
  --evaluation-set configs/eval/p9_added_set.json --video
"$P" -B -m evaluation.evaluate_checkpoints "$CHECKPOINT" --label p9-candidate-regression-repeat \
  --seed 42 --seed 43 --protocol configs/eval/p5_tracking.json \
  --evaluation-set configs/train/p5_refine.json --video
"$P" -B -m deploy.export_motion "$CHECKPOINT" artifacts/p9-candidate-repeat \
  --protocol configs/eval/p9_expanded.json --evaluation-set configs/eval/p9_expanded_set.json \
  --regression-set configs/train/p5_refine.json
```

复算已记录的两组候选排序，各批次按长参考、新增、旧集顺序传入。

```bash
B=runs/evaluation-batch
"$P" -B -m evaluation.compare_p9 \
  --reference "$B-p9-p5-long-20261125/batch.json" "$B-p9-p5-added-20261125/batch.json" \
    "$B-p6-aligned-20261125/batch.json" \
  --candidate "$B-p9-data-final-long-20261125/batch.json" "$B-p9-data-final-added-20261125/batch.json" \
    "$B-p9-data-final-regression-20261125/batch.json" \
  --candidate "$B-p9-phase-final-long-20261125/batch.json" "$B-p9-phase-final-added-20261125/batch.json" \
    "$B-p9-phase-final-regression-20261125/batch.json" \
  --output runs/p9-data-20261125/selection-repeat.json
```
