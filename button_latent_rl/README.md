# SuperMimic 原地按键 · 第一批仿真

第一批提供背包 G1 的墙面与滑动键帽、逐环境解码动作、单元测试和 2,048 环境验收入口。

## 在 5090 工作站复现

从项目目录运行，使用工作区现有的 Python 环境和源码。

```sh
cd /home/jeir/cyw/SuperMimic_ws/button_latent_rl
export PYTHONPATH="$PWD:$PWD/../supermimic-main/src:$PWD/../mjlab_research/src"
export PYTHONDONTWRITEBYTECODE=1
../G1_work/.venv/Supermimic/bin/python -m unittest discover -s tests -v
../G1_work/.venv/Supermimic/bin/python -m scripts.check_gate0
```

验收入口将本次测量写入 [runs/gate0.json](runs/gate0.json)，全部通过时返回 0。

## 动作与仿真

[解码动作](env/latent_decoder_action.py) 从指定权重严格加载原模型，复位时保存该环境的骨盆参考朝向。每个控制周期用当前骨盆旋转矩阵的转置乘参考旋转矩阵，取前两列作为相对朝向，与通用站姿一起送入原动作编码器，重新计算 32 维锚点。动作目标按十帧关节位置与速度、十帧相对朝向的顺序拼接。每个环境单独保存十帧历史，最新帧末尾的 29 个值取自上一拍解码输出。残差限于 ±3，平滑系数为 0.65，残差系数为 1。复位时清零上拍动作和平滑残差，以首帧填满历史。

[物理场景](env/wall_button_scene.py) 根据背包模型和训练场景生成驱动器，按名称对应关节与控制索引。每个世界使用独立的墙和键面位姿，墙底高度为零。键帽沿局部正 X 方向压入，质量 45 克，行程 20 毫米，刚度 350 牛顿/米，阻尼 5 牛顿·秒/米。

## 验收口径

- **模型对照**使用首拍与俯仰变化后的第二拍，在零残差下与原模型动作分支比对，另用非零潜变量和各帧不同的历史比对解码器。
- **接触试验**在三个世界分别设置右手压键、背包碰墙和完全分离。固定机器人姿态作为压头，键帽由求解器自由积分。最后 40 毫秒内行程须持续达到 6 毫米，末拍接触力与弹簧力之差须小于 0.15 牛顿。移开键帽组件后等待 0.5 秒，测量自由回弹行程。
- **站立试验**从同一通用站姿出发，对齐骨盆朝向并将足底放到地面。各世界将墙和键帽置于远处，分别设置墙距、键位与偏角，运行 250 个控制周期，每周期积分四步，每步 5 毫秒。全程自由站立，零残差，中途无复位。骨盆低于 0.36 米、骨盆或躯干倾角超过 35°、速度出现非有限值，均计为该环境失败。报告同时记录足部水平位移和出现墙面或键帽接触的环境数。

## 本机实测

在键面距初始骨盆前方 3.00～3.12 米、零残差、无墙面或键帽接触的相同条件下，逐拍更新相对朝向后，5 秒存活数由 0/2,048 提升至 2,048/2,048。最低骨盆高度为 0.7787 米，骨盆与躯干合计最大倾角为 10.97°，足部最大水平位移为 3.72 厘米。[本次实测](runs/gate0.json) · [固定锚点对照](runs/gate0_fixed_anchor.json)

## 第二批训练

在上述 Python 环境中，运行短程训练或启动正式课程。

```sh
../G1_work/.venv/Supermimic/bin/python -m scripts.train_ppo
../G1_work/.venv/Supermimic/bin/python -m scripts.train_ppo --course
```

短程设置为 64 个环境、12 轮，每轮每环境 32 拍。正式课程独立初始化，采用 2,048 个环境、最多 3,000 轮。每次运行创建独立输出目录。每轮统计保存在 `iterations.jsonl`，正式课程在第 1 轮和此后每 50 轮更新一次 `ppo.pt`，其中包含动作网络、价值网络和优化器。每次正常结束还会保存最终权重并校验重载输出。

每拍动作网络读取 930 维归一化本体历史和 15 维按键目标。价值网络还读取骨盆、足部、手端、键帽、接触和关节力矩数据。四个任务阶段依次为接近、推按、收手、回站。推按触发要求右手在连续八个物理步内保持接触，且每步键帽行程至少 6 毫米。成功和失败都是任务终点。成功时结算完成奖励，失败时结算终止罚；只有到第 300 拍仍未完成、且未失败的回合，才用复位前的末状态估值计算后续回报。

正式课程的每轮进度按已结束回合统计。第一阶段查看最近 200 轮，有完整回合的各轮成功率须达到 85%，同时窗口内跌倒率低于 2%。第二阶段沿用成功率条件，并要求窗口内发生违规撞墙的回合占比低于 3%、各回合足部最大水平位移的均值低于 3 厘米。第三阶段扩大目标范围，引入驱动参数变化、背包质量及重心扰动、观测偏差、控制延迟和连续双目标。阶段转换时重新开始所有环境的回合。三阶段均使用 6 毫米、40 毫秒的真实行程触发。

正式课程采用通用站姿和五条既有参考的静止首帧初始化，不使用按键轨迹监督。采样范围和训练参数见 [train_curriculum.yaml](configs/train_curriculum.yaml)，训练软限值见 [robot_limits.yaml](configs/robot_limits.yaml)。

## 收手训练与续训

`--resume` 读取已有课程保存点的动作网络、价值网络、探索标准差、优化器与学习率，从下一轮继续编号，在新的运行目录记录来源。续训重建并行回合并重新累计课程进阶窗口，轮数预算沿用配置中的 `course_iterations`。

```sh
../G1_work/.venv/Supermimic/bin/python -m scripts.train_ppo --resume runs/ppo-course-20261211-114428-279845/ppo.pt
```

收手时按手到初始垂手点的逐拍距离变化计分，同时按时间扣除剩余距离、键帽行程和退离余量的代价。右手按原条件进入回站时获得一次 4 分奖励，每个目标完成连续 30 拍判稳时获得一次 20 分奖励。每拍须同时满足右手在身侧目标 10 厘米内、键面退离超过 10 厘米、键帽行程至多 2 毫米，以及原有的倾角、骨盆速度和双脚支撑条件。任一条件脱离后重新累计。两目标回合在第一个目标完成后继续训练。原有的碰撞、滑步和跌倒判定继续生效。

`scripts.eval_return` 在第一阶段用 2,048 个独立回合评测指定保存点，随机种子为 2718，执行动作网络的均值。结果分别记录右手触发、回到身侧、进入判稳和完整成功。可选参数 `--zero-return` 用于对照试验，把触发后的残差置零。正式训练和默认评测全程由动作网络输出残差。

## 第二阶段的接触和足部位移

从第二阶段开始，以每只脚的复位位置为锚点。回合中两脚最大水平位移超过 1.5 厘米后，对新增峰值计一次代价，同时按时间计算当前偏移。双手及双腕的胶囊到墙面净距低于 2.5 厘米时计入接近代价；首次违规接触超过 1 牛顿时另计一次代价。右手压键和右手碰墙使用不同的碰撞体配对。训练采样的逐维标准差上限为 0.45，进阶仍使用原有的 3% 和 3 厘米条件。

从旧版回合结算方式保存的权重续训时，`--resume 路径 --refit-value` 可用当前动作网络采集一批仿真回合，按实际折扣回报重新拟合价值网络的最后一层。拟合与检验使用不同回合，只选已成功或失败且回报完整的样本。独立检验误差下降后才采用新输出层，并清除该层的优化器历史。检验结果写入运行目录中的 `value_refit.json`。后续从已校准的权重继续训练时只需使用 `--resume`。

`scripts.eval_stage2` 使用同一随机种子和 2,048 个第一回合，对指定保存点分别运行均值动作、带探索采样的动作。结果包括任务成功、首次违规接触的部位及阶段、足部最大水平位移，以及足底接触点的水平滑动路程。滑动路程按每个物理步的接触法向力对各接触点的水平速度加权，取每个回合左右脚中较大的累计路程。课程进阶仍使用足部位置相对初始锚点的最大水平位移。

## 第三阶段的高低位训练

高度以回合初始骨盆为原点，每次换键后按新键位计算。高于 0.30 米时，根据手沿墙法向的本拍位移预测 40 毫秒后的键面间距。手偏离键心时保留靠近余量，对准后允许压入 12 毫米。回合中首次违规碰墙或碰键另扣 32 分。低于 −0.22 米时，接近阶段按右手向预按点的距离进展计分，同时按支撑脚水平移动量和足部位移新增峰值扣分。

抽到晚一拍执行动作的环境，在复位首拍保持原有关节目标。从第二拍起执行前一拍解码器输出。解码器历史仍逐拍记录其实际输出的 29 维动作。

第三阶段训练采样的各维标准差上限为 0.25，第二阶段为 0.45。训练和保存点复测均从动作网络读取实际标准差。

## 原生 MuJoCo 网格评测

每个键位各运行两个独立回合，使用同一权重的均值动作、通用站姿和名义物理参数。坐标相对初始水平骨盆，墙面偏航为零。前向取 0.28 至 0.58 米的 4 点，横向取 −0.35 至 0.25 米的 5 点，高度取 −0.35 至 0.60 米的 7 点，三个轴均含端点并等距取样。

行程方式沿用训练时的连续两拍确认。反力方式每 20 毫秒汇总四个右臂七轴电机反馈样本，扣除惯性、重力与被动关节力矩，再通过手端雅可比估算法向力。推按期间手端距目标面至多 15 毫米且估算法向反力达到 15 牛时切入收手。反馈丢失或推按超过 2 秒会单独记录保底收手。反力方式判断退离时使用手端几何，键帽行程与回弹仅用于事后计分。有效按压要求右手法向接触力大于 0.5 牛，键帽连续至少 40 毫秒压入 6 毫米。完整成功还要求正常触发、回站判稳且键帽回弹至 2 毫米以内。

从本目录运行，输出目录使用新的路径。

```sh
export PYTHONPATH="$PWD:$PWD/../supermimic-main/src:$PWD/../mjlab_research/src"
../G1_work/.venv/Supermimic/bin/python -m scripts.eval_sim2sim_grid "$weights" "$output"
../G1_work/.venv/Supermimic/bin/python -m scripts.eval_sim2sim_grid "$weights" "$output/firm-stop" --firm-stop
../G1_work/.venv/Supermimic/bin/python -m models.export_onnx "$weights" "$output/policy_button.onnx"
```

默认使用 5 毫秒物理步及原有软限位。`--firm-stop` 改用 1 毫秒物理步与 2 毫秒的限位响应时间，两种设置均保留 20 毫秒控制周期与 5 毫秒力矩采样间隔。每次评测生成 280 行明细、成对统计与键位图。图中的横轴是左右位置，纵轴是高度，各列对应墙距。

导出模型读取含当前拍的十帧历史、15 维目标、初始骨盆在当前骨盆系中的旋转矩阵（当前骨盆旋转的转置乘初始骨盆旋转），以及上拍平滑残差。输出本拍 29 维原始动作和下一拍平滑状态。复位时清零动作与平滑状态，并用当前本体读数填满历史。

`deploy/run_button_rl.sh` 可用 `--trace` 回放含时间戳、四元数、角速度、关节状态及原始力矩包的反馈记录，也可用 `--interface` 先采集再计算。键位来自 `--target X Y Z` 或 `--vision-events` 中的锚定骨盆坐标。每拍计算的关节目标写入本地文件。现场采集使用已有只读订阅器。

## 使用第 10,250 轮权重录制按键动作

[第 10,250 轮动作网络](runs/grid-paired-20261211-1603/source.pt) 是 15 牛网格实验使用的保存点。原生 MuJoCo 入口会自动加载工作区内的 [SuperMimic 动作模型](../checkpoint_test/motion-10frames-round-084000/actor.pt)。单独集成逐拍计算时，可使用[已合并的 ONNX 模型](runs/grid-paired-20261211-1603/policy_button.onnx)。收手条件由 [force_trigger.yaml](configs/force_trigger.yaml) 和外层控制循环处理。

在本目录执行以下命令，生成三个键位的录像及同名 JSON 逐回合记录。

```sh
export PYTHONPATH="$PWD:$PWD/../supermimic-main/src:$PWD/../mjlab_research/src"
../G1_work/.venv/Supermimic/bin/python -m scripts.record_demo \
  runs/grid-paired-20261211-1603/source.pt runs/my-demo/three-buttons.mp4
```

在命令末尾加上 `--target 0.435 -0.085 0.18` 可指定一个键位，重复该参数可录制多个独立回合。三个数以米为单位，原点为起始骨盆，依次向前、向左、向上为正。录像中墙面偏角为零，使用 1 毫秒物理步与 20 毫秒控制周期，每个控制拍录一帧，以每秒 50 帧按 1 倍速播放，每个键位结束后显示结果 1 秒。右手淡青色轮廓显示物理接触面。键帽行程用于事后计分，反力收手使用右臂力矩与手到键面的估计距离。

[示例录像](runs/demo-10250-15n/g1-button-demo.mp4) 依次展示右侧低位、位于评测网格之间的中位，以及偏左的远端高位。各回合从相同站姿开始。[三个回合的数值](runs/demo-10250-15n/g1-button-demo.json) 和[原有 140 个点的结果](runs/grid-15n-20261211-1613/firm-stop/summary.json) 可分别查看。

## 参照原按键动作续训

以原工程标定的低、中、高三条动作作为训练参考。按键高度在相邻动作间插值，手部到身侧和预按点的距离决定伸手与收手进度。推按时参照原工程指定的按压帧。评分比较双腿、腰和两臂的实际关节角。深蹲段单独对照双膝屈曲量，同时保留键帽实压和回站任务。仿真中允许下蹲时骨盆自然倾斜，回站仍需双脚支撑并连续判稳。参考姿势只参与训练评分，运行按键模型仍使用原有观测。

从本目录运行，已有三条参考的导出文件为 `runs/pose-follow/reference.npz`。

```sh
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/../supermimic-main/src:$PWD/../mjlab_research/src"
PYTHONPATH="$PYTHONPATH:$PWD/../G1_work" ../G1_work/.venv/Supermimic/bin/python -m scripts.prepare_pose_reference runs/pose-follow/reference.npz
../G1_work/.venv/Supermimic/bin/python -m scripts.train_ppo --resume runs/grid-paired-20261211-1603/source.pt --pose-reference runs/pose-follow/reference.npz --refit-value --iterations 180
```

`scripts.eval_reference_pose` 接收权重、参考文件和输出路径，按三个标定键位进行反力触发的原生 MuJoCo 评测。加上 `--grid` 可运行原有 140 点。角度取首次有效按压后的第一个 20 毫秒采样，报告记录 29 轴角度和完整回合结果。网格间的参考角按高度插值，右臂还需适应目标的远近与左右位置。

本次实验从第 10,250 轮分两段续训。前 180 轮按四组关节误差计分。第 10,430 轮起增加深蹲段的双膝误差，两段均使用 2,048 个环境。第一段末尾保存点位于 `runs/ppo-course-20261211-162904-663660/ppo.pt`。从它开始复跑第二段，可执行以下命令。

```sh
../G1_work/.venv/Supermimic/bin/python -m scripts.train_ppo --resume runs/ppo-course-20261211-162904-663660/ppo.pt --refit-value --iterations 450
```

### 低位深蹲的仿真跌倒高度

键心相对起始骨盆低于 −0.22 米时，骨盆离地低于 0.27 米判为跌倒。其余键位沿用 0.36 米。两项高度写在 `configs/robot_limits.yaml`，并行训练和原生 MuJoCo 评测共用判定。低位参考的最低点为 0.294 米，按压中心帧为 0.405 米。躯干和骨盆的跌倒角仍为 35°，回站另按双脚支撑和站稳条件判定。

从第 10,880 轮续训时，训练入口会读取保存点关联的三条参考动作。本轮命令如下。

```sh
../G1_work/.venv/Supermimic/bin/python -m scripts.train_ppo --resume runs/pose-follow/iteration-10880.pt --iterations 600
```

物理评测的 `min_pelvis_height_m` 为整回合各物理步的骨盆离地高度最小值，`press_pelvis_height_m` 为首次确认有效按压后的第一个控制采样值。

## 中高位原动作节奏

`--timed-arms` 使用初始水平骨盆系中高度为 −0.05 至 +0.62 米的训练键位。参考资产 `configs/mid_high_arms.npz` 包含原中位动作的 229 帧、高位动作的 404 帧、双臂关节角以及右手前缘轨迹。控制周期为 20 毫秒。原中位和高位按压中心分别是 2.70 秒和 3.56 秒。

控制器按键高插值得到每拍的双臂姿势，把右手曲线首尾接到实际起始手位和键面前方。模型仍输出全身动作，右臂根据手位偏差修正肩肘，电机目标逐轴限制每拍的角度变化。解码器历史继续保存自己的原始输出。推按阶段收到反力、反馈中断或超时事件后随即切换收手，从当时的手位跟踪返回轨迹。收手末段逐步恢复通用站姿。

轨迹中的左右和高度坐标始终取手部碰撞体靠指尖的一端，沿墙面法向取实际最前缘。中高位续训同时检查键帽持续压入 6 毫米达 40 毫秒，以及当前控制拍的手键接触载荷达到 15 牛。无信号仿真与只读演练继续用右臂力矩估算推力。

使用已有环境和本目录的 Python 模块路径执行以下命令。训练保存点会记录该模式，原生仿真、录像和真机只读演练读取同一设置。

```bash
python -m scripts.train_ppo --resume runs/deep-squat-10880/iteration-11480.pt --timed-arms --iterations 100
python -m scripts.eval_arm_trajectory "$WEIGHTS" "$OUT/three.json"
python -m scripts.eval_arm_trajectory "$WEIGHTS" "$OUT/grid.json" --grid
```

三键位检查使用 15 牛反力触发并记录物理按压、回站时间、逐拍最大目标角变化及左右臂角度偏差。`--grid` 覆盖原网格中的五个中高位高度，共 100 点。`--mode travel` 可切换为仿真键帽行程触发。导出的单拍神经网络增加 `drive_fraction` 输入，输出原始关节动作。`Controller.joint_targets` 和双臂参考资产共同生成发给仿真的最终关节目标。

## 原地中高位按键的全身姿态

`--whole-body-reference` 从原工程的中位和高位标定动作取每 0.02 秒的 29 个关节角。抬手、推按和收手各有自己的参考时间，双腿、腰和双臂逐拍取同一时刻的姿势。新键位按高度在两段动作间插值，手端继续按实际键位和接触情况调整。键面很近时，收手末段沿键面法向向后留出空间，使实际手位能越过回站需要的 10 厘米间距。

训练可从已有按键权重接续，评测和录制入口会从权重配置读取全身参考设置。下例用 15 牛反力触发，在原地完成一个中位回合与一个高位回合，录像按 1 倍速写出。

```sh
OUT=runs/standing-form-14500
WEIGHTS="$OUT/return-14650.pt"
../G1_work/.venv/Supermimic/bin/python -m scripts.record_demo \
  "$WEIGHTS" "$OUT/standing-1x.mp4" \
  --target 0.486 -0.035 0.005 --target 0.4 -0.07 0.522
```

第 14,650 轮在固定的 100 个键位中完成 99 个，另外两组各 24 个键位全部完成。固定键位有 1 次跌倒，5 个回合的最大脚部水平位移超过 3 厘米。[原参考与修改前后的同视角录像](runs/standing-form-14500/compare-14650-1x.mp4)及[逐阶段实测数据](runs/standing-form-14500/report.json)保存在同一目录。

## 中高位键的横移换位仿真

第 14,500 轮权重负责抬手、推按、收手和回站。可选的横移入口读取同一个墙面场景中的固定键位。左右坐标在起始骨盆右侧 35 厘米至左侧 25 厘米之间时，直接执行原地按键。超出此范围时，先用工作区中第 250 轮低速行走模型沿墙移动。落脚后，两脚各承重超过 20 牛、骨盆倾角小于 6°、水平速度低于 0.08 米/秒、角速度低于 0.30 弧度/秒，且双脚中点连续 0.4 秒处于目标附近，才开始抬手。横移满 10 秒仍未站稳的回合记为换位超时。

按键目标根据站稳时的骨盆位置和朝向重新计算。脚位偏移从这次落脚量起，收手和回站也在新站位完成。明细中的 `foot_delta_m` 为换位阶段左右脚的位移，`max_foot_mm` 为起按后的最大水平偏移。可在项目目录复现成对比较并录制 1 倍速录像。

```sh
../G1_work/.venv/Supermimic/bin/python -m scripts.lateral_reach \
  runs/support-13270/iteration-14500.pt runs/reach-14500/paired-repeat.json
../G1_work/.venv/Supermimic/bin/python -m scripts.record_demo \
  runs/support-13270/iteration-14500.pt runs/reach-14500/lateral-replay.mp4 \
  --lateral --target 0.38 -0.75 0.44 --target 0.38 0.65 0.58
```

## 原地中高位按键的稳定站姿与轻配合

`--calm-stand` 从零残差重新训练 `ButtonEncoder`，不再沿用旧权重的大幅甩身习惯：

- **伸手包络与小残差限幅**：`ArmTrajectory` 根据参考手端相对首帧的平滑位移构造伸手包络，静止等待段仅保留 `0.15` 微幅权威稳脚，收手末段平滑归零；`LatentDecoderAction` 收紧为 `residual ∈ [-1.5, 1.5]`、`alpha = 0.65`、`beta = 0.45`。
- **真实目标观测与平衡分工**：送入策略的 15 维 `goal` 保持真实键位坐标并以第 13 维表示阶段进度 `phase`；下肢与腰部统一交由底层 SuperMimic 解码器与轻残差动态平衡，不再在外部叠加腿部 PD。
- **全程稳姿奖励**：结合有界高斯正向稳态奖励 `calm_stand_bonus` 与分层约束 `calm_stand_cost`，全程限制骨盆横摆、前后偏移、线/角速度、相对倾角、骨盆/躯干反向负偏航、无故屈膝及残差范数。

训练与验收命令：

```sh
export PYTHONPATH="$PWD:$PWD/../supermimic-main/src:$PWD/../mjlab_research/src"
export PYTHONDONTWRITEBYTECODE=1
../G1_work/.venv/Supermimic/bin/python -m scripts.train_ppo --course --calm-stand --iterations 350
../G1_work/.venv/Supermimic/bin/python -m scripts.eval_calm_stand \
  runs/calm-stand/calm-3650.pt runs/calm-stand/eval-calm-3650-grid.json \
  --suite grid --workers 8 --compare-video runs/calm-stand/compare-3650-1x.mp4
../G1_work/.venv/Supermimic/bin/python -m models.export_onnx \
  runs/calm-stand/calm-3650.pt runs/calm-stand/policy_calm_3650.onnx
```

最终第 3,650 轮权重位于 [calm-3650.pt](runs/calm-stand/calm-3650.pt)，对应 [ONNX 模型](runs/calm-stand/policy_calm_3650.onnx)、[三栏 1 倍速对比录像](runs/calm-stand/compare-3650-1x.mp4) 与 [标准演示录像](runs/calm-stand/calm-3650-demo.mp4)。在 1 ms 物理步与 15 N 反力收手口径下，100 点网格完成 **99/100**（100/100 实压、0 跌倒、3 个脚移超 3 厘米且最大 35.9 毫米），24 点 Holdout 与 24 点 Corners **48/48 全通过**（0 跌倒、0 撞墙、0 脚移超 3 厘米）；对比第 14,650 轮旧模型，100 点网格静止段骨盆横摆均值由 94.9 毫米降至 **15.4 毫米**（-84%），全程骨盆横向峰峰值均值由 110.4 毫米降至 **42.7 毫米**（-61%），躯干偏航峰峰值由 42.4° 降至 **20.6°**（-51%）。

## 动态参考潜变量锚点与流畅体态（`--ref-anchor`）

针对静态 `z_stand` 锚点在高位易引起屈膝/反歪腰/右臂内扣，以及 `ArmTrajectory` 按相位提前横拉引起中位右手蹭髋卡顿的问题，`--ref-anchor` 做了三项核心改进：

- **首帧对齐动态参考锚点**：`scripts.prepare_ref_anchor` 导出 [configs/mid_high_anchor.npz](configs/mid_high_anchor.npz)，[env/ref_anchor.py](env/ref_anchor.py) 逐拍构造首帧对齐的 640 维参考动作序列（`start_joints + (ref_q - ref_q[0])`、`R_0^T R_t`），交由冻结的 SuperMimic `motion_encoder` 生成动态潜变量锚点 `z_ref(t)`，天然携带正确的直膝、自然左倾腰与过顶抬臂重力补偿；残差采用严格单调且 C² 连续的五次平滑包络，并配置 `beta = 0.25`、`alpha = 0.55`、`residual_limit = 1.6`。
- **弧长同步的手端轨迹进度**：`ArmTrajectory` 在 `ref_anchor` 模式下以参考手端实际运动弧长（`approach_progress` / `retract_progress`）替代 `phase` 平滑步来混合起止偏差，彻底消除中位前 1.6 秒静站期右手被提前横拉顶进髋部造成的积分饱和与抬手顿挫，中位/高位右手自碰撞均降至 0。
- **自然体态、平滑度与超时防拖延奖励**：`ref_anchor_reward` 结合有界高斯体态/稳姿奖励、过膝屈曲与关节加速度/残差平滑惩罚，在标定键位附近严格锁参考姿态，在远端极角按键位偏离度自适应放松躯干前探余量，并对 `APPROACH` 阶段超期（`phase >= 1.0`）清零正奖以保持与参考一致的按压节奏。

复现与验收命令：

```sh
export PYTHONPATH="$PWD:$PWD/../supermimic-main/src:$PWD/../mjlab_research/src"
export PYTHONDONTWRITEBYTECODE=1
../G1_work/.venv/Supermimic/bin/python -m scripts.prepare_ref_anchor
../G1_work/.venv/Supermimic/bin/python -m scripts.train_ppo --course --ref-anchor --start-level 2 --iterations 650
../G1_work/.venv/Supermimic/bin/python -m scripts.train_ppo --resume runs/ref-anchor/stage2-650.pt --start-level 3 --refit-value --iterations 950
../G1_work/.venv/Supermimic/bin/python -m scripts.train_ppo --resume runs/ref-anchor/ref-1600.pt --start-level 3 --refit-value --iterations 850
../G1_work/.venv/Supermimic/bin/python -m scripts.eval_calm_stand \
  runs/ref-anchor/ref-2450.pt runs/ref-anchor/eval-ref-2450-grid.json \
  --suite grid --workers 8 --compare-video runs/ref-anchor/compare-2450-1x.mp4
../G1_work/.venv/Supermimic/bin/python -m models.export_onnx \
  runs/ref-anchor/ref-2450.pt runs/ref-anchor/policy_ref_2450.onnx
```

最终第 2,450 轮权重位于 [ref-2450.pt](runs/ref-anchor/ref-2450.pt)（并保留第 1,600 轮零超限脚漂版 [ref-1600.pt](runs/ref-anchor/ref-1600.pt)），对应 [ONNX 模型](runs/ref-anchor/policy_ref_2450.onnx)（6 输入含 `anchor_goal`，最大关节误差 `1.36e-6 rad`）、[三栏 1 倍速对比录像](runs/ref-anchor/compare-2450-1x.mp4) 与 [标准演示录像](runs/ref-anchor/demo-2450-1x.mp4)。在 1 ms 物理步与 15 N 反力收手口径下：

- **全程安全性与稳定性**：全部 151 个测试点（`cal 3 + grid 100 + holdout 24 + corners 24`）达成 **0 跌倒、0 撞墙**；`holdout` **24/24 全通过**（0 脚漂超限，最大 28.2 mm），`grid` 达成 **99/100 物理实压、94/100 完整完成**（`ref-1600` 为 **96/100 完成、0 脚漂超限**），`corners` 达成 **21/24 完成**；100 点网格静站骨盆横移均值降至 **9.6 mm**（对比 `14650` 降幅 **-90%**），全程骨盆横摆均值降至 **33.8 mm**（**-69%**）。
- **中位流畅度与高位自然体态**：中位与高位右手自碰撞均降至 **0**，右臂峰值加速度降至 `1.26° / 0.99°`（低于参考动作 `1.98° / 1.73°`），高位保持直膝（`min_pelvis_height = 0.782 m`、双膝 `<2°`）、自然左倾腰（`-12.1°`）与顺畅过顶按压，且中位（`2.52–2.84 s`）与高位（`3.46–3.48 s`）按压/收手节奏均与参考动作高度同步。
