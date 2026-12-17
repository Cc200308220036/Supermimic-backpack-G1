# G1 锁定站立到 SuperMimic 接管仿真

程序从 `assets/standing.npz` 读取锁定站立时采集的 29 个关节角和骨盆四元数，用训练增益和双足重力补偿重建仿真中的初始站立。随后加载 7.6 万轮导出的动作模型，使用与机上相同的接管计划和站立判定，并在自由基座、双脚接地的条件下检验。

从本机工作空间的 `G1_work` 目录启动仿真。

```bash
cd /home/jeir/cyw/SuperMimic_ws/G1_work
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  PYTHONPATH="$PWD:$PWD/../supermimic-main/src:$PWD/../mjlab_research/src" \
  .venv/Supermimic/bin/python -m standing_handover.simulate
```

前 1 秒建立仿真双足支撑。首帧沿用该时刻的仿真支撑指令，随后平滑交接并保持交接时的实测关节角和骨盆姿态。程序在双脚独立支撑下检查连续 60 秒的姿态、关节速度和足端位移，并输出单脚最小法向支撑力。仿真全程保持原站姿。

## 仿真跨步恢复

从同一目录运行以下命令。程序先接管原站姿，换到通用站姿并连续站稳 2 秒，再从同一仿真状态分别做无外力对照和四个方向的试验。默认在躯干施加 40 牛的水平力，持续 0.2 秒。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  PYTHONPATH="$PWD:$PWD/../supermimic-main/src:$PWD/../mjlab_research/src" \
  .venv/Supermimic/bin/python -m standing_handover.simulate_recovery \
  --output standing_handover/runs/step-recovery/verification.json
```

恢复控制根据质心位置、速度和足底法向力选择迈步脚及落脚点。侧向试验先等待机身减速，再把重量转到支撑腿。摆动脚离地后向落脚点移动，触地后重新分配双脚支撑力。该入口直接读取 MuJoCo 的质心和接触反馈。质心运动采用线性倒立摆的捕获点近似。 [捕获点论文](https://www.ambarish.com/paper/Pratt_Goswami_Humanoids2006.pdf)

记录包含计划落脚点、首次触地、连续承重起始位置和最终双脚位置。坐标同时用仿真世界坐标和以推力施加前为起点的机器人前向、左向位移表示。恢复用时从撤力算到连续站稳 1 秒的起点。站稳期间双脚法向力均至少为 10 牛，骨盆倾角不超过 5 度，角速度不超过 0.2 弧度/秒，关节速度不超过 0.25 弧度/秒，骨盆水平速度不超过 0.04 米/秒。

四向试验要求离地时支撑脚承担至少六成体重，摆动脚落地后连续 30 毫秒承担至少 12% 体重。摆动脚首次触地沿受推方向至少位移 5 厘米，最终站稳时保留至少 3 厘米。任一方向在撤力后 7 秒内未符合条件时，命令返回非零退出码，并保留已完成的记录。

报告中的 `standing_feedback_rejection` 记录用机上站立反馈范围复核仿真时第一次超限的位置和时间。`passed` 对应前述仿真跨步和恢复判定。

## G1 机上只读验证

机上目录为 `/home/jeir/chenyiwei/Supermimic_ws/standing_handover`。机上使用已有的 `supermimic-deploy` 环境和七万六千轮动作网络。本机用采集数据与训练资产生成 `assets/standing.npz`，并将站立参考、逐关节训练增益和双足运动学参数一并同步到 G1。

```bash
cd /home/jeir/chenyiwei/Supermimic_ws
.conda/envs/supermimic-deploy/bin/python -m standing_handover.observe_robot --interface enP2p1s0
.conda/envs/supermimic-deploy/bin/python -m standing_handover.robot_runtime --interface enP2p1s0
```

第一条采集官方站立时发布的目标角、目标速度、位置增益、速度增益、前馈力矩和关节反馈。第二条用实时的数据进行 12 秒推理，并保存拟发送的电机指令。以上命令只订阅电机话题和查询模式，官方站立继续接管支撑。采样目录包含逐关节表格 `joint_commands.csv`、原始数据 `joints.npz` 和摘要 `capture.json`。只读推理目录包含 `shadow.json`、`shadow.npz` 与 `events.jsonl`。每次运行都在 `runs/` 下用上海时间新建目录。

`joints.npz` 和 `drive_feedback.npz` 按关节反馈行保存同期的惯性测量。`imu` 依次记录四元数、三轴角速度和横滚、俯仰、偏航角，`imu_accelerometer` 保存同一报文的三轴加速度原始值。

核对跨步需要的足端位置时，在官方锁定站立期间可运行以下只读采集。程序按发布时刻配对骨盆里程计与关节反馈，再由双腿运动学计算足端位置。`foot_odometry.npz` 保存里程计坐标系中的估计坐标和配对时间戳，`observation.json` 保存样本数、配对时间差和静止位置波动。动态落脚位置须用现场测量核对，承重状态需要独立反馈。

```bash
.conda/envs/supermimic-deploy/bin/python -m standing_handover.observe_recovery --interface enP2p1s0
```

只读预检先用实时反馈运行 25 帧预热，再重新采集原站姿并开始正式计时。模型使用两条处理器线程计算。`compute_ns` 记录读取反馈后的计算耗时，`cycle_ns` 记录从计划唤醒到目标就绪的耗时，包含实际唤醒偏差。推理按 20 毫秒调度。`shadow.json` 的 `nominal_period_overruns` 记录达到 20 毫秒的帧数，`deadline_misses` 记录达到 40 毫秒上限的帧数。

电机发布入口需要单独启用。现场先用官方遥控器进入锁定站立，再启动 `--send`，程序以现场确认为准。预检和接管以当次收到的关节反馈及官方指令为起点。官方确认释放且原发布者停止后，用实时身体反馈复核交接期间的姿态变化和首帧力矩，再按本次记录的目标角和增益发送首帧。后续将位置目标和反馈增益按等效力矩连续过渡。实时关节反馈的 40 毫秒检查贯穿接管和发送过程。

现场人员从机上终端启动时，在 `robot_runtime` 命令末尾加 `--send`。等只读预检通过、屏幕显示等待遥控器后，先松开按键，再按住 `F1 + Y` 满半秒。首帧复用官方指令，其余关节在 1.4 秒内平滑交接，腰部侧倾和俯仰在随后的 1.4 秒内完成交接。此后持续以交接时实测的关节角和骨盆姿态为参考，参考关节速度为零。连续保持 60 秒时生成 `original_standing_result.json`。真机独立承重时长从现场确认吊绳松弛后另行计时。

屏幕提示原站姿已稳定后，可单独按住 `F1 + X` 满半秒，跟踪站立包里预先选择的换姿参考。换姿以原站姿为起点，沿用交接时的朝向。换姿后的连续站立结果另存为 `standing_result.json`。

在接管、原站姿保持和换姿期间，若骨盆相对当前参考倾角超过 4°，或关节速度与骨盆角速度同时超过 0.25 和 0.2 弧度/秒，持续 100 毫秒后开始恢复。程序停止模型推理，以最近提交的指令为起点，按 600 毫秒的过渡曲线逐步恢复当次采到的官方站姿指令。关节目标的单帧变化限制继续生效。恢复中按实时反馈计算力矩，预计超过限值 80% 的关节暂时降低增益和前馈，反馈回到范围后才恢复原值。程序随后保持该指令，实际姿态仍取决于当时的足底接触和外部承托，现场可按 `B` 结束。

等待启动、交接和站立期间，短按 `B` 都会取消本次运行。交接后出现异常或停机时，程序关闭 SuperMimic 发布端并退出，由现场人员确认吊架承托和姿态后启动恢复。阶段事件和逐关节数据分别写入 `events.jsonl` 和 `driven_joints.jsonl`。

接管后，由独立线程写入模型周期数据、阶段事件及站立结果。双腿运动学批量计算一次，供判稳和站距修正共用。底层指令订阅过滤本进程发出的消息，仍检查其他发布端。发送线程只记录每个新目标首次写入的时刻，重复发布只计入退出时的总写入次数和最大写入间隔。程序在申请交接前执行一次 Python 内存回收，电机发布关闭后恢复自动回收。

推理周期、反馈新鲜度和底层发令间隔仍按 40 毫秒检查。上个目标到达 40 毫秒后跳过本次发送。如果下一拍内已有用新鲜反馈计算并完成检查的新目标，发送线程可发布该新目标。下一拍仍缺少有效目标时停止发布。所有指令在实际写入前重新核对截止时间。超期、反馈过旧或停止期间计算完毕的帧仍会保存，`target_submit_ns` 为 `null`。日志队列装满或写入出错时，本次运行会停止。

关节状态或骨盆姿态越界时，终端会显示具体量和限值。`events.jsonl` 的 `standing_feedback_rejected` 事件保存触发停机的关节反馈、骨盆四元数和角速度。电机发送线程触发时，事件也保存最后一条已发送指令。

接管事件和逐帧日志统一使用单调时钟，时间戳单位为纳秒。接管事件保存 `official_command_received_ns`、`feedback_received_ns` 和 `feedback_tick`，分别对应最近收到的官方电机指令、关节反馈及该反馈的机身计数。首帧事件中的反馈是计算当前首帧力矩时使用的样本。双脚接地和吊架承重由现场观察。

| `events.jsonl` 事件 | `time_ns` 的含义 |
| --- | --- |
| `standing_reference_selected` | 收到换姿按键且原站姿稳定时，记录本次选用的动作库参考 |
| `release_request` | 最后一次预检通过后，即将调用官方释放接口 |
| `release_result` | 释放接口返回，另记返回码 `code` 和调用耗时 |
| `official_command_quiet` | 最近一条官方电机指令距今至少 8 毫秒 |
| `first_motor_frame_attempt` | 首帧通过姿态、力矩和发布来源检查，即将调用底层写入 |
| `first_motor_frame` | 底层写入成功返回，另记调用前时刻 `send_started_ns` |
| `motor_frame_written` | 每个新目标首次写入成功返回 |
| `motor_write_summary` | 发布结束时记录总写入次数、跳过的发送拍数和最大写入间隔 |
| `standing_phase` | 进入跟踪、判稳或持续站立等阶段 |
| `takeover_failed` | 接管中止，`stage` 和 `reason` 对应具体步骤和原因 |

首帧事件记录本机写入返回。机器人侧的反应继续看逐帧关节反馈。若已观察到官方停发，但发送前发现官方指令恢复更新，本次接管中止。

12 月 5 日 11:22 的旧接管日志在 `release_request` 后报官方指令超过 40 毫秒，记录到此结束。旧版在最后一次预检前就写入该事件，实际释放调用和应答未知。10:53 的锁定站立采样中，关节反馈和官方指令都出现约 270 毫秒的接收空档，空档来源待核实。

离线回放使用 10:56 的连续采样和 10:53 含接收空档的采样。释放服务和写入端由离线替身驱动。正常分支进入一次写入，首帧与官方指令逐项一致，在同一反馈下的估算力矩差为零。模拟释放返回后官方继续发布、释放前官方指令过期、模拟释放应答后反馈过期，三个场景均在写入前退出。

逐帧日志字段如下。

| 字段 | 含义 |
| --- | --- |
| `scheduled_ns` | 本帧计划唤醒时刻 |
| `wake_offset_ns` | 实际唤醒时刻减去计划唤醒时刻 |
| `feedback_processing_ns` | 从实际唤醒到读取并检查反馈完成 |
| `foot_kinematics_ns` | 双腿运动学计算耗时 |
| `state_processing_ns` | 从实际唤醒到调用模型，涵盖读取和检查反馈、判稳及准备模型输入 |
| `model_inference_ns` | 模型调用本身的耗时 |
| `target_processing_ns` | 从模型返回到最终电机目标就绪，涵盖输出处理、生成目标和停止键复核 |
| `target_ready_ns` | 电机目标就绪时刻 |
| `target_submit_ns` | 将目标交给电机发送线程的时刻 |
| `quaternion_wxyz` | 骨盆四元数，按标量和三个向量分量排列 |
| `gyroscope_rad_s` | 骨盆三轴角速度，单位为弧度/秒 |

需要先核对实物按键时，从同一工作目录使用 `--check-remote`。该入口只读取按键，最多等待 90 秒。

```bash
.conda/envs/supermimic-deploy/bin/python -m standing_handover.robot_runtime --interface enP2p1s0 --check-remote
```

上一进程退出后，现场确认吊架承托、机身已稳住，再在机上终端运行恢复入口。该入口独立于站立模型和关节角范围。机器人反馈正常、既无其他电机指令发布者也无遥控器阻尼请求时，程序向宇树申请切换至 `ai`。

程序只发送一次切换请求，随后最多查询三次官方模式。`3104` 表示等待应答超时，查询到 `ai` 仍可确认模式已恢复。恢复结果仅显示在终端。模式确认后，由现场使用官方遥控器完成锁定站立。

```bash
.conda/envs/supermimic-deploy/bin/python -m standing_handover.robot_runtime --interface enP2p1s0 --restore-locked
```
