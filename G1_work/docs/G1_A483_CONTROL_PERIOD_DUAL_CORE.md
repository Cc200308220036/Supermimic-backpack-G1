# G1 A483 控制周期与双核回放记录

2026 年 12 月 7 日 · G1 机上只读回放 · 历史反馈取自 12 月 6 日 A483 高位按键真机运行

双核方案将模型计算分到中央处理器（CPU）13 和 11，发送、日志各用独立的核。**目标仍每 20 毫秒更新，底层发送仍以 2 毫秒为目标。** 完整回放 8,242 拍，最慢一拍 **10.779 毫秒**，距 20 毫秒还有 **9.221 毫秒**。216 个动作参考帧全部到达本机写入记录器。发送线程的相邻记录间隔中位数为 **2.241 毫秒**，最大 **6.810 毫秒**。这是完整历史反馈下的机上回放结果，双核配置的主动运行和电机驱动器收包仍待实测。

## 当前正式配置的进程、线程与绑核

G1 当前的 A483 正式入口位于 `/home/jeir/chenyiwei/Supermimic_ws/a483-dual-feedback-20261207`。正式执行路径使用 **2 个业务进程**，即主控制进程和独立反馈进程 `standing-feedback`。Python 使用 `spawn` 启动反馈进程，同时启动资源跟踪辅助进程。计入该辅助进程，进程树共 **3 个 Python 进程**。资源跟踪进程负责回收跨进程同步资源。 [反馈进程创建](../standing_handover_fixed/process_observer.py#L91) · [Python 多进程说明](https://docs.python.org/3.12/library/multiprocessing.html#contexts-and-start-methods)

| 所属进程 | 角色 | 绑定的逻辑 CPU | 调度优先级 | 处理内容 |
| --- | --- | --- | --- | --- |
| 独立反馈进程 | 接收与反馈快照 | 3、4 | 实时 32 | 接收关节位置、速度、力矩、惯性测量和遥控状态。把最新状态、接收时间和发布来源放进共享内存，让主进程按需读取。 |
| 主控制进程 | 目标线程 `standing-target` | 13 | 实时 31 | 读取并校验最新反馈，计算足部位置，更新动作阶段。需要推理时组装历史观测和参考目标，再把模型输出转换为 29 个关节的目标并限幅。 |
| 主控制进程 | 模型工作线程 | 11 | 普通调度 | 与 CPU 13 上的目标线程分担同一次模型推理中的算子计算，每次调用生成一组动作。 |
| 主控制进程 | 发送线程 | 8 | 实时 30 | 到计划时刻唤醒目标线程。检查反馈、指令来源和目标的有效性，按底层发送节奏重复写出最新的有效目标，并检查动作段相邻新目标的首次写入间隔。 |
| 主控制进程 | 日志线程 `standing-log` | 5 | 实时 20 | 从队列读取逐拍记录与运行事件，做序列化并写盘。 |

反馈进程在创建数据分发服务（DDS）接收端之前绑核。84,000 的正式分核只读试验中，实测反馈进程的 **8 个线程**均可在 CPU 3、4 上运行，实时优先级均为 32，其中包括组播接收线程 `recvMC`。主进程内还有用于接收和核对指令来源的 DDS 线程。表中列出的是控制工作的分工。 [反馈接收和绑核顺序](../standing_handover_fixed/process_observer.py#L52) · [正式入口核配置](../standing_handover_fixed/a483.py#L40)

反馈、计算、发送和写日志可以各自推进。将实时反馈限制在 CPU 3、4，避免它在推理核上抢占。目标线程以 20 毫秒为周期获取快照并提交新目标，发送线程以 2 毫秒为周期尝试写出当时有效的目标。动作段的 30 毫秒检查使用相邻两个新目标的首次写入时刻。 [目标线程实现](../standing_handover_fixed/robot_runtime.py#L736) · [发送循环](../standing_handover_fixed/robot_runtime.py#L931) · [动作段间隔检查](../standing_handover_fixed/a483.py#L342)

## 本次配置

| 项目 | 12 月 7 日完整回放使用的配置 |
| --- | --- |
| 平台 | G1 上的 NVIDIA Jetson Thor，64 位 Arm，Linux `6.8.12-1021-tegra`。原部署环境复核为 Python `3.12.16`、NumPy `2.2.6`、ONNX Runtime `1.31.1`。ONNX 是开放神经网络交换格式，ONNX Runtime 执行其中的模型。 |
| 部署副本 | G1 机上 `/home/jeir/chenyiwei/Supermimic_ws/a483-20261206`。模型 `standing_handover_fixed/assets/policy_motion.onnx`，站姿包 `standing_handover_fixed/assets/standing.npz`，动作参考 `A483.npz`，现场限值 `live_limits.a483.json`。 |
| 原始反馈 | `standing_handover_fixed/runs/20261206T201838.842682+0800-a483-motion` 中的 `driven_joints.jsonl` 和 `events.jsonl`。覆盖对齐、接入模型、卸力、首帧站稳、216 帧动作及末帧保持。 |
| 启动核范围 | `taskset -c 3-5,8,11,13`。进程启动时可用的逻辑 CPU 编号为 3、4、5、8、11、13。角色启动后按下表绑定。CPU 11 和 13 位于不同的硬件调频组。 |
| 模型并行 | 只选择 `CPUExecutionProvider`。`intra_op_num_threads=2`，由调用线程与一个工作线程共同计算同一层。`inter_op_num_threads=1`，会话采用默认的顺序执行。`session.intra_op_thread_affinities="12"` 对应 Linux CPU 11，ONNX Runtime 的配置编号从 1 开始。`session.intra_op.allow_spinning="0"` 让工作线程在空闲时睡眠。 |
| 其他线程设置 | `OPENBLAS_NUM_THREADS=1`、`OMP_NUM_THREADS=1`，分别把 OpenBLAS 数值库和 OpenMP 并行运行时限制为一个线程。应用在计时前做 25 次零输入预热，主运行段临时把 Python 线程切换间隔限制在 2 毫秒以内，并在运行前完成一次回收，主运行段暂停自动垃圾回收。 |
| 调度权限 | 进程的实时优先级额度 `RLIMIT_RTPRIO` 为 32。额度决定进程可申请的优先级。各角色实际取得的值见下表。 |
| 回放方式 | `runtime.drive(..., realtime=True)` 使用原部署的目标线程、发送循环、命令校验和异步日志。反馈和阶段来自历史记录，进入接管和发送的接口使用本地替身。逐拍重算目标，重算角度与原日志的最大差值为 `0.0000913164` 弧度。发送校验和记录器接收历史指令，模型输出用于耗时和角度差核对。 |

同一拍由两个核计算，仍只产生一个目标，模型的历史观测也按原顺序衔接。回放按历史记录还原上一拍动作，从而减少回放自身误差逐拍累积。底层实际发布、现场等待和传感器数据分发均位于实测范围之外。 [ONNX Runtime 线程管理](https://onnxruntime.ai/docs/performance/tune-performance/threading.html) · [ONNX Runtime 核绑定配置](https://github.com/microsoft/onnxruntime/blob/main/include/onnxruntime/core/session/onnxruntime_session_options_config_keys.h)

## 线程分工与优先级

实时先进先出调度（`SCHED_FIFO`）以数值较大者优先。两个可运行的线程竞争同一个核时，优先级较高的线程可以抢占。绑定 CPU 决定线程可以在哪个核运行，优先级决定竞争时谁先运行。本次绑定把目标、模型工作线程、发送和日志分到了四个核。其他系统任务仍可能使用这些核。 [Linux 实时调度](https://man7.org/linux/man-pages/man7/sched.7.html) · [Linux 线程核绑定](https://man7.org/linux/man-pages/man2/sched_setaffinity.2.html)

| 角色 | 本次回放 | 12 月 6 日 A483 真机入口 | 工作内容 |
| --- | --- | --- | --- |
| 反馈接收 | 由历史反馈读取器代替 | 独立进程 `standing-feedback`，实时 32 | 读取底层状态与遥控信息，给目标线程和发送线程提供带接收时间的最新快照。 |
| 目标计算 `standing-target` | CPU 13，实时 31 | 实时 31，入口限制可用核集合 | 读反馈、算足部位置、组装模型输入，调用模型并形成新目标。 |
| ONNX Runtime 工作线程 | CPU 11，回放脚本只对它设置绑核和空闲休眠 | A483 真机包用一个算子内线程，模型在目标调用线程上执行 | 分担同一层的矩阵计算。目标线程的实时 31 属于目标线程本身，工作线程以独立线程身份参与调度。 |
| 发送 | CPU 8，实时 30 | 实时 30，入口限制可用核集合 | 主运行线程执行发送循环，唤醒目标线程，校验并重复写出最新可用目标。 |
| 日志 `standing-log` | CPU 5，实时 20 | 实时 20，入口限制可用核集合 | 从 256 项队列取出记录，再做序列化和文件写入。主循环提交记录时使用即时入队，队列满会报错，避免把磁盘写入直接放进计算过程。 |

两轮 A483 的事件记录均确认目标 31、发送 30、日志 20 生效。真机入口会检查反馈进程已经拿到实时 32。锁定姿态主动平衡入口的顺序是反馈 32、发送 30、目标 28，它有另外的计算预算。双核回放沿用 A483 的优先级数字，增加的是按角色绑核和模型并行。

Python 全局解释器锁（GIL）协调同一进程内执行 Python 代码的线程。实时优先级和绑核能减少运行队列上的竞争，解释器锁和共享资源的等待仍可能反映在墙钟耗时里。独立反馈进程有自己的解释器。A483 将 Python 线程切换间隔限制在 2 毫秒以内，这个参数影响解释器交接节奏，实际交接仍由解释器和系统调度决定。 [计算与发送实现](../standing_handover_fixed/robot_runtime.py#L704) · [独立反馈进程](../standing_handover_fixed/process_observer.py#L86) · [Python 线程切换间隔](https://docs.python.org/3.12/library/sys.html#sys.setswitchinterval)

## 控制周期如何运行

1. 发送线程名义上每 2 毫秒醒一次。到了目标的计划时刻，它通知目标线程。两条线程可以并行运行。新目标算好前，发送线程继续按各项检查使用上一条有效目标。
2. 目标线程从计划时刻开始计入整拍耗时。唤醒后读取反馈并做状态检查，计算足部运动学，更新动作阶段，拼装模型输入。推理结束后转换动作并生成关节目标。合格目标与完成时间一并提交给发送线程。
3. A483 常规下一拍按上一次计划时间加 20 毫秒计算。允许单次迟到的静止阶段要求前一拍按时、前后阶段一致、反馈和旧目标都还新鲜，且速度和姿态符合条件。接受迟到后，从本拍完成时刻起排下一个 20 毫秒。动作播放和末帧保持执行常规上限。
4. 发送前校验最新反馈、目标和指令来源。主动 A483 在写入后也检查发送计时。发送线程可根据当拍的实际时间重排，连续写入的实测间隔会随调度、校验及写入工作波动。

| 时间 | 对应对象 |
| --- | --- |
| 2 毫秒，名义 500 赫兹 | 底层发送尝试。一个 20 毫秒目标可在多个发送拍内被重复使用。 |
| 20 毫秒，名义 50 赫兹 | A483 新目标的计划更新频率，也是从计划时刻到目标算好的整拍上限。达到 20 毫秒按超周期处理，符合静止条件时可单次接受。模型耗时超过 10 毫秒属于定位线索，程序判断的是整拍。 |
| 30 毫秒 | A483 动作阶段相邻参考帧首次写入的最大允许间隔，同时检查序号连续。另一个锁定站姿入口也使用 30 毫秒，但它用来限制目标计算耗时。 |
| 40 毫秒 | 分别检查反馈年龄、发送相对计划的迟到量、相邻发送间隔和发送时的目标年龄。即使每一拍计算都在预算内，也可能单独遇到反馈、发送或目标更新过旧。 |

双核回放 8,241 个相邻计划时刻全部相差 **20.000 毫秒**。历史真机有一次静止阶段接受迟到，下一拍计划间隔为 **41.282 毫秒**，与该拍 **21.282 毫秒**算完后再加 20 毫秒一致。计划间隔、完成间隔和首次写入间隔均有独立含义。锁定站姿分支还会按目标年龄提前下一拍，最迟启动时间为上个目标就绪后 `40 − 30 − 2 × 2 = 6` 毫秒，以预留 30 毫秒计算和两次发送机会。 [锁定站姿排程](../standing_handover_fixed/robot_runtime.py#L71) · [发送与目标年龄检查](../standing_handover_fixed/robot_runtime.py#L77) · [动作帧首次写入与静止迟到条件](../standing_handover_fixed/a483.py#L330)

## 双核回放与原 A483 真机运行

逐条对照两份 `driven_joints.jsonl`。两轮各 8,242 拍，其中各有 5,861 拍调用模型。表中时间单位均为毫秒。P50 是中位数，P99 和 P99.9 分别是第 99 和第 99.9 百分位。反馈处理和足部运动学已计入推理前，合计整拍时只加唤醒偏差、推理前、模型、推理后。各项百分位按各自样本分布计算。

| 指标 | 12 月 6 日单核 A483 真机 P50 / P99 / 最大 | 12 月 7 日双核完整回放 P50 / P99 / 最大 |
| --- | ---: | ---: |
| 整拍，全部 8,242 拍 | 8.805 / 12.632 / 21.282 | 4.938 / 7.030 / 10.779 |
| 整拍，仅 5,861 拍模型拍 | 9.808 / 12.716 / 21.282 | 5.491 / 7.079 / 10.779 |
| 唤醒偏差，模型拍 | 2.428 / 3.957 / 5.745 | 1.330 / 2.484 / 4.274 |
| 取反馈与校验，模型拍 | 0.469 / 0.823 / 3.697 | 0.310 / 0.401 / 0.686 |
| 足部运动学，模型拍 | 0.620 / 0.733 / 2.559 | 0.588 / 0.654 / 0.729 |
| **推理前合计，模型拍** | **1.630 / 3.573 / 5.733** | **1.179 / 1.511 / 2.497** |
| **模型推理** | **4.930 / 6.675 / 15.161** | **2.876 / 3.311 / 7.719** |
| **推理后，模型拍** | **0.357 / 0.561 / 0.977** | **0.294 / 0.631 / 0.754** |
| 整拍，仅 216 拍动作段 | 10.285 / 12.645 / 12.900 | 5.870 / 6.996 / 7.045 |
| 整拍，仅 1,096 拍末帧保持 | 9.387 / 12.596 / 20.389 | 5.618 / 7.067 / 10.148 |
| 相邻目标提交间隔 | 19.993 / 23.521 / 30.663 | 20.216 / 21.785 / 24.816 |

双核整拍 P99.9 为 **7.610 毫秒**，模型调用 P99.9 为 **4.694 毫秒**。模型用时仍是常见的最大一项。与实机相比，回放中的模型、唤醒和前处理都有改善，模型推理后处理的 P99 小幅上升。两轮同时存在核分工、实时反馈与网络写入等条件差异。单核与双核对模型本身的影响，可用下文固定输入对照判断。

| 异常或最慢拍 | 原始行号 | 唤醒偏差 | 推理前 | 模型 | 推理后 | 整拍 | 当时结果 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 真机最慢，动作前静止等待 | 5,243 | 2.151 | 3.497 | 15.161 | 0.474 | 21.282 | 满足静止条件，接受该次迟到。 |
| 真机末帧保持中的另一次大于 10 毫秒推理 | 7,913 | 1.859 | 5.494 | 11.015 | 0.534 | 18.901 | 正常提交。该拍仅反馈处理就花了 3.697 毫秒。 |
| 真机末帧保持停发 | 8,242 | 3.345 | 5.733 | 10.723 | 0.587 | 20.389 | 保持约 21.90 秒后超周期，最后目标未提交。此前 216 个动作帧已完整执行。 |
| 双核回放最慢，模型已接入、逐步卸力 | 3,167 | 1.059 | 1.598 | 7.719 | 0.404 | 10.779 | 模型约占 72%。反馈处理 0.444 和足部运动学 0.684 毫秒均含在推理前。 |

原真机有 3 次模型调用超过 10 毫秒，其中 2 拍整拍达到 20 毫秒。双核回放两项都为 0，8,242 拍全部提交，结束事件为 `aligned_trial_finished`。双核最慢一拍的目标线程 CPU 用时为 9.494 毫秒，只计目标调用线程本身。并行工作线程的 CPU 时间不计入这一列。 [原真机动作与停发记录](../runs/a483-first-frame-20261206/knee-replay/hardware-speed5-201838.json)

## 发令、网络收包与电机实际收包

| 双核回放测量点 | 样本数 | P50 | P99 | P99.9 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 本机发送记录器的相邻调用间隔 | 71,192 | 2.241 | 3.601 | 4.731 | 6.810 |
| 相邻新目标的首次本机写入间隔 | 8,241 | 20.227 | 22.692 | 23.533 | 25.725 |
| 动作相邻参考帧首次本机写入间隔 | 215 | 20.439 | 22.587 | 22.675 | 22.687 |
| 新目标提交到首次本机写入 | 8,242 | 0.744 | 2.221 | 2.300 | 2.531 |

记录器共收到 71,193 次调用，首末跨度 164.826 秒，平均间隔 2.315 毫秒，约 432 次/秒。相邻调用有 300 次超过 4 毫秒、32 次超过 5 毫秒、零次超过 40 毫秒。最大间隔发生在历史第 1,429→1,430 行附近，当时仍在模型接入前的对齐流程。它和第 3,167 行的最慢推理来自不同阶段。

12 月 5 日的旧站立真机记录里，三轮发送端写入间隔最大值分别为 **7.097、8.412、6.065 毫秒**。当时的控制入口、反馈和发布条件有差异。12 月 6 日的这份 A483 历史逐帧日志可重算目标提交间隔，缺少全部 2 毫秒发送写入时刻。 [旧站立两轮实机时序](../standing_handover/runs/20261205T173202.576877+0800-drive/live_timing_and_stance_summary.json) · [旧站立第三轮实机时序](../standing_handover/runs/20261205T180710.492271+0800-drive/protected_repeat_summary.json)

另一次在官方运控下被动观测，Jetson 网口 12 秒内收到 11,985 个控制指令报文。数据分发服务（DDS）网络入口的报文间隔 P50、P99、最大值分别为 **0.993、1.548、4.678 毫秒**，观察窗内序号连续。这些数据记录官方指令到达 Jetson 网口的节奏。电机驱动器内部的实际到包间隔仍缺测。机上当时可见的控制器局域网（CAN）接口未启用、计数为零。后续可用驱动器带时间戳的接收记录，或在确认内部总线位置后做被动采集，同时按序号对齐主机实际写入、网络入口与驱动器接收。

## 12 月 7 日 G1 实时反馈只读测量

13:23 开始，在 G1 上运行约 **150.002 秒**。沿用目标 CPU 13、实时优先级 31，模型工作线程 CPU 11，发送 CPU 8、实时 30，日志 CPU 5、实时 20。独立反馈进程取得实时 32。目标线程读取实时关节反馈，逐拍推进 A483 参考并计算候选目标，发送线程校验后只写本机时间记录器。官方运控保持工作，测试进程发布的电机目标为零。名义更新周期仍为 20 毫秒，底层发送尝试周期为 2 毫秒。

| 测量点 | 样本或间隔数 | P50（毫秒） | P99（毫秒） | 最大（毫秒） |
| --- | ---: | ---: | ---: | ---: |
| 计划时刻到候选目标就绪 | 7,500 | 6.701 | 10.009 | 14.650 |
| 目标线程唤醒偏差 | 7,500 | 1.880 | 3.599 | 8.605 |
| 推理前 | 7,500 | 1.726 | 3.143 | 7.265 |
| 模型推理 | 7,500 | 2.793 | 5.138 | 9.360 |
| 推理后 | 7,500 | 0.297 | 0.375 | 0.462 |
| 目标线程采样时的反馈年龄 | 7,500 | 1.859 | 3.309 | 3.996 |
| 相邻本机发送记录间隔 | 56,528 | 2.563 | 4.172 | 9.763 |
| 相邻新目标首次本机写入间隔 | 7,499 | 20.082 | 24.449 | 29.395 |
| 官方指令 `rt/lowcmd` 到 Jetson 网口的间隔 | 149,751 | 0.992 | 1.563 | 8.475 |
| 状态反馈 `rt/lowstate` 到 Jetson 网口的间隔，按首片计时 | 156,249 | 0.989 | 1.212 | 2.868 |

7,500 拍全部提交，达到或超过 20 毫秒的拍数为零。最慢整拍是第 4,993 拍，唤醒 **8.605**、推理前 **3.930**、推理 **1.932**、推理后 **0.184** 毫秒，离 20 毫秒还有 **5.350 毫秒**。推理最大值 **9.360 毫秒**出现在第 3,877 拍，该拍整周期 **10.965 毫秒**。历史反馈回放的最慢拍由模型计算占大头，这次实时反馈轮的最慢拍主要耗在等目标线程开始。两轮输入与反馈接入方式有差异，单项变化只代表各自观测结果。

本机记录器共 56,529 次写入，平均间隔 2.653 毫秒，有 38 次超过 5 毫秒，最大间隔出现在第 6,602 至第 6,603 拍附近。本机写入间隔包括软件调度和校验耗时。官方 `rt/lowcmd` 和 `rt/lowstate` 由 `192.168.123.161` 发往组播，在 Jetson 有线口 `enP2p1s0` 用内核接收时间戳统计。相同窗口内，两条流的发布序号均连续，抓包套接字丢包计数为零。统计到的 `rt/lowcmd` 发出端为官方控制板，观测点为 Jetson 网口。

电机驱动器内部收包间隔仍缺测。Jetson 上 `can0` 至 `can3` 在试验前后均停用，收发计数都为零。公开的底层状态消息提供同一条反馈的时钟计数和电机状态数组，当前可读接口缺少驱动器逐条指令的接收时间。 [Unitree 底层状态结构](https://github.com/unitreerobotics/unitree_sdk2/blob/main/include/unitree/idl/hg/LowState_.hpp)

原始数据位于工作站 `/tmp/g1-motor-readonly.ERaEhS/full/`，对应 G1 `/tmp/g1-motor-readonly.mcLmQE/full/`。`live-summary.json` 保存线程与耗时，`live-writes.npz` 保存本机写入，`wire.jsonl` 和 `wire-analysis.json` 保存网口包序号、接收时间及统计，`can-before.txt`、`can-after.txt` 保存接口计数。

## 12 月 7 日 84,000 正式双核入口机上只读测量

新版 A483 入口已部署到 G1 的 `/home/jeir/chenyiwei/Supermimic_ws/a483-dual-20261207`。两版权重均通过机上的离线加载。13:48 开始用该入口的模型加载与线程调度代码测试 84,000，模型文件为 `standing_handover_fixed/assets/policy_motion_084000.onnx`。目标和推理工作线程分别绑定 CPU 13 和 11，发送绑定 CPU 8，日志绑定 CPU 5。记录确认反馈、目标、发送、日志的实时优先级分别为 32、31、30、20。候选目标写入本机记录器，由官方运控维持机器人姿态。

试验计划 150 秒，在第 **41.626 秒**触发目标年龄保护后结束。共记录 **2,081 拍**，其中 **2,080 拍**提交并首次写入本机记录器。1 拍超过 20 毫秒。下表均按 P50 / P99 / 最大值列出，单位为毫秒。两个时段均使用 G1 实时反馈和本机记录器。

| 指标 | 76,000，150 秒 | 84,000，至保护触发 |
| --- | ---: | ---: |
| 目标整拍 | 6.701 / 10.009 / 14.650 | 8.799 / 12.550 / 41.261 |
| 推理前 | 1.726 / 3.143 / 7.265 | 1.735 / 3.238 / 4.171 |
| 模型推理 | 2.793 / 5.138 / 9.360 | 5.183 / 7.924 / 37.683 |
| 推理后 | 0.297 / 0.375 / 0.462 | 0.290 / 0.450 / 0.889 |
| 相邻本机发送记录间隔 | 2.563 / 4.172 / 9.763 | 2.549 / 4.237 / 5.810 |
| 相邻新目标首次本机写入间隔 | 20.082 / 24.449 / 29.395 | 20.043 / 24.159 / 29.832 |

最慢的第 2,081 拍，唤醒 **0.804**、推理前 **2.190**、模型推理 **37.683**、推理后 **0.584** 毫秒。目标线程该拍用掉 **26.308 毫秒**的 CPU 时间。这次模型调用期间，发送线程继续使用上一拍已提交的目标。旧目标年龄到 **40.322 毫秒**时触发保护，当时的发送间隔为 **2.282 毫秒**。这轮超期主要发生在模型调用内，具体算子与处理器调度各占多少还缺少该拍的细分记录。

在到达保护前的同一窗口，Jetson 网口记录官方 `rt/lowcmd` **41,565 条**，到包间隔 P50 / P99 / 最大值为 **0.992 / 1.565 / 4.181 毫秒**。`rt/lowstate` 记录 **43,360 条**，按首片计算的间隔为 **0.989 / 1.214 / 1.498 毫秒**。两条流的发布序号均连续。机上四个控制器局域网接口在测试前后均停用，驱动器实际收包间隔仍缺测。

原始记录位于工作站 `/tmp/g1-a483-formal-dual.mIvW17/full/`，G1 对应 `/tmp/g1-a483-84000-test.Y1822V/full/`。`live-summary.json`、`driven_joints.jsonl`、`events.jsonl` 和 `live-writes.npz` 分别保存汇总、逐拍记录、调度和停发事件及本机写入时间。网口记录见 `wire.jsonl` 和 `wire-analysis.json`。

## 12 月 7 日 84,000 长推理的调度复测

这次用同一个 G1 正式双核入口、84,000 权重、20 毫秒目标周期和实时关节反馈复测，候选目标仍由本机记录器接收。推理调用单独记录墙钟时间、两个线程各自的 CPU 时间和硬件计数。另一进程在 CPU 6 采样 CPU 11 与 13 的频率，并通过 Linux 的 `perf_event_open` 读取两核的调度切换和相关唤醒事件。采样使用单调时钟对齐。 [Linux 性能事件接口](https://man7.org/linux/man-pages/man2/perf_event_open.2.html)

上一轮 **37.683 毫秒**出现在 A483 参考帧序号 136（从零计）。此前九次执行同一参考帧，推理耗时在 **3.132–6.476 毫秒**之间。根据旧日志的整拍 CPU 时间和推理前后时间，37.683 毫秒中约 **23.534–26.308 毫秒**用于目标线程在 CPU 上运行，另有 **11.375–14.149 毫秒**该线程未运行。旧日志缺少该帧的调度与频率记录，两个部分的详细来源仍有待核实。

本次第一次带记录器的检查在启动第一拍时结束，主要耗时落在启动阶段。之后在只读计时入口启动前留出 180 毫秒完成监测设置，目标和发送周期照常运行。第 **307 拍**再次超过 20 毫秒，整拍 **21.942 毫秒**。其中模型调用的内部墙钟耗时 **15.309 毫秒**，外层日志计入监测开销为 **16.230 毫秒**。

在这次 15.309 毫秒的调用中，CPU 13 的目标线程运行 **4.851 毫秒**、就绪后等待 **6.908 毫秒**、睡眠 **3.550 毫秒**。在其就绪等待期间，数据分发服务（DDS）组播接收线程 `recvMC` 在 CPU 13 上运行了 **6.903 毫秒**。CPU 13 的 30 个频率采样全为 **0.972 GHz**。另一拍模型调用为 **11.662 毫秒**，其中 CPU 11 的模型工作线程已经就绪，却有 **6.136 毫秒**在等该接收线程让出 CPU。原配置允许实时优先级 32 的接收线程在 CPU 11 和 13 上运行，优先级高于目标线程的 31，而模型工作线程用普通调度。

### 反馈进程的核范围对照

追加对照记录了 `recvMC` 的线程编号、所属进程和调度参数，确认抢占推理核的是实时优先级 32 的独立反馈进程。目标 31、发送 30、日志 20、模型工作线程普通调度保持原设置。试验只调整独立反馈进程的可用核范围。

| 指标 | 共享可用核，2,159 拍 | 反馈进程限制在 CPU 3、4，4,665 拍 |
| --- | ---: | ---: |
| 模型内部墙钟耗时 P50 / P99 / 最大，毫秒 | 6.029 / 9.258 / 18.075 | 3.377 / 5.308 / 10.653 |
| 带监测的控制整拍 P50 / P99 / 最大，毫秒 | 11.599 / 16.771 / 23.153 | 8.791 / 13.169 / 20.557 |
| 最高耗时拍后的结束原因 | 整拍超过 20 毫秒 | 整拍超过 20 毫秒 |

共享核的第 2,159 拍，模型工作线程在 CPU 11 上就绪后有 **14.938 毫秒**在等 `recvMC`，目标线程则执行了 **17.912 毫秒**的 CPU 时间。该拍的调用线程执行约 **5,793 万条指令**，典型拍约 **1,266 万条**。调用线程的实际工作量也在上涨，具体指令归属仍缺少算子级采样。两核有各自的频率变化，目标核当时主要为 **0.972–1.026 GHz**。

分核后，模型 P99 由 **9.258** 降到 **5.308 毫秒**。最后一拍整拍 **20.557 毫秒**，其中模型内部只用 **5.130 毫秒**。外层模型计时为 **14.400 毫秒**，相差 **9.270 毫秒**，落在本轮逐拍监测读数的前后区间。监测加入的工作影响了这次结束，另用原计时入口复查分核表现。

去掉逐拍监测后，用同一个实时反馈入口再测 **75.001 秒**。反馈进程仅在这轮测试里绑定 CPU 3、4。**3,750 拍全部提交，零次超过 20 毫秒。** 整拍 P50 / P99 / 最大为 **6.857 / 9.927 / 16.432 毫秒**，模型为 **3.118 / 4.636 / 10.360 毫秒**。本机发送间隔 P50 / P99 / 最大为 **2.563 / 4.169 / 6.526 毫秒**。相邻新目标首次写入的最大间隔为 **30.578 毫秒**，全程有一次超过 30 毫秒。这次只读循环记录该间隔，正式 A483 动作段另有 30 毫秒检查。

### 重建原长拍的模型输入

用 37.683 毫秒那一轮的逐拍反馈和 84,000 输出递推历史观测，重建原目标与日志的最大关节角差为 **0.000220 弧度**。选取原第 2,081 拍与上一轮循环中同一参考帧的第 1,865 拍，在 G1 上关闭实时反馈接入，交替重放各 **200 次**，模型仍使用 CPU 13 和 11。两组 P50 / P99 / 最大分别为 **2.745 / 3.023 / 4.319** 和 **2.741 / 3.307 / 4.359 毫秒**。这两份重建输入在隔离推理下都未复现长拍。

复测原始记录在工作站 `/tmp/g1-a483-84000-profile.J3lL14/`、G1 `/tmp/g1-a483-84000-profile.QENUkA/`。`live-timing/`、`shared-cores/` 和 `separate-cores/` 中保存独立调用时间 `inference-calls.jsonl`、调度事件 `schedule.jsonl` 和频率采样 `frequencies.bin`，工作站另外保存逐拍分析和就绪等待分解。`fixed-original/comparison.json` 保存固定输入对照，`isolated-live/` 保存分核后去掉逐拍监测的复测记录。

## 12 月 7 日 84,000 正式反馈分核与 30 毫秒复测

新入口部署在 G1 的 `/home/jeir/chenyiwei/Supermimic_ws/a483-dual-feedback-20261207`。独立反馈进程在创建接收端之前绑定 CPU 3、4，接收线程继承核范围。启动时检查了进程及其全部 8 个线程，均在 CPU 3、4，实时优先级均为 32。主推理、模型工作线程、发送、日志分别绑定 CPU 13、11、8、5。 [反馈进程启动](../standing_handover_fixed/process_observer.py#L52) · [A483 正式入口](../standing_handover_fixed/a483.py#L401)

84,000 使用实时反馈跑了 **150.002 秒**。测试循环使用 216 帧 A483 参考，逐拍校验，并调用正式的 `A483Trial.target_written` 核对序号及相邻新目标首次写入间隔。全部 **7,500 拍**通过，**7,499 个间隔均在 30 毫秒内**。候选目标写入本机记录器，由官方运控维持机器人姿态。 [30 毫秒检查](../standing_handover_fixed/a483.py#L342)

| 测量点 | 样本数 | P50（毫秒） | P99（毫秒） | P99.9（毫秒） | 最大（毫秒） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 相邻新目标首次本机写入间隔 | 7,499 | 20.080 | 24.063 | 25.924 | 29.353 |
| 目标整拍 | 7,500 | 7.035 | 10.331 | 12.350 | 18.779 |
| 模型推理 | 7,500 | 3.203 | 4.929 | 6.288 | 10.230 |
| 发送线程相邻本机写入间隔，含重复发送 | 55,785 | 2.586 | 4.354 | 5.268 | 10.185 |

最长首次写入间隔出现在测试步 5,932→5,933（从零计，参考帧 100→101）。计划时间相差 **20.000 毫秒**，后一拍自身的整拍耗时多 **8.222 毫秒**，就绪到首次写入多等 **1.131 毫秒**，合计 **29.353 毫秒**，距 30 毫秒还有 **0.647 毫秒**。前一次临时分核记录到了 **30.578 毫秒**。本轮结果对应正式配置及本机写入点。

逐拍记录、首次写入时间及复算结果在工作站 `/tmp/g1-a483-feedback-official.l0c8C9/full/`，机上对应 `/tmp/g1-a483-feedback-30ms.wZGCe0/full/`。45 项现有站立与接管测试通过，另核对了反馈绑核时机和恰好 30 毫秒时的判断。

### 同配置 120 秒重复验证

使用正式配置、84,000 权重和实时反馈，完成 **120.000 秒、6,000 拍**只读测试。候选目标写入本机记录器。正式动作段检查对 **5,999 个相邻新目标首次写入间隔**逐个判断，全部在 30 毫秒内。间隔 P50 / P99 / P99.9 / 最大值为 **20.100 / 23.928 / 25.553 / 28.976 毫秒**。最大值距离 30 毫秒还剩 **1.024 毫秒**。控制整拍最大 **15.868 毫秒**，零拍达到 20 毫秒。

按首次写入的后一个时间点划分，四个 30 秒区间的最大间隔依次为 **28.976、25.268、28.040、27.300 毫秒**。本机发送线程的相邻写入（含重复目标）间隔 P50 为 **2.538 毫秒**，最大 **10.273 毫秒**。原始记录及复算结果在工作站 `/tmp/g1-a483-feedback-120s.CbQUKU/`，机上对应 `/tmp/g1-a483-feedback-120s.uPitV3/`。

## 12 月 7 日 84,000 完整 A483 真机发令测量

在 G1 的正式分核入口 `/home/jeir/chenyiwei/Supermimic_ws/a483-dual-feedback-20261207` 加载 84,000 权重。现场确认官方锁定站立和吊架承托后，正式预检通过，601 拍中最大整拍为 **9.816 毫秒**。随后按正式遥控流程完成接管、双脚着地、独立站立和动作播放。实际底层发布器逐帧写出了 **216 个动作目标**，从动作首帧首次写入到末帧保持首次写入耗时 **4.319 秒**。收手后固定参考站姿检查连续通过 **3.002 秒**，现场按 B 后发布端关闭。

底层写入时间戳取自实际 `MotorWriter.send` 返回后的单调时钟时刻。该函数在数据分发服务写入完成后返回。新目标的首次写入时间沿用正式 `target_written` 回调，用于相邻动作帧的 30 毫秒检查。下表是 Jetson 主机的实际写出时序。

| 测量点 | 样本数 | P50（毫秒） | P99（毫秒） | 最大（毫秒） |
| --- | ---: | ---: | ---: | ---: |
| 动作段相邻新目标首次实际写入间隔 | 215 | 19.966 | 23.908 | 25.375 |
| 动作段底层每次实际写入间隔，含重复目标 | 1,742 | 2.399 | 3.999 | 4.872 |
| 全程底层每次实际写入间隔 | 79,233 | 2.407 | 4.882 | 6.727 |
| 动作段目标整拍 | 216 | 7.640 | 11.138 | 12.542 |

215 个相邻动作目标的首次写入间隔全部通过 30 毫秒检查，最长一次距上限 **4.625 毫秒**。全程共成功调用底层写入 **79,234 次**，其中动作段 **1,743 次**，全程最大目标整拍 **19.061 毫秒**。

原始数据位于工作站 `/tmp/g1-a483-actual-84000.legkuJ/`。机上真实写入时间在 `/tmp/g1-a483-actual-84000.dNDHj7/actual-writes.npz`，逐帧和阶段记录在正式入口的 `standing_handover_fixed/runs/20261207T141941.250648+0800-a483-motion/`。工作站的 `analysis.json` 保存统计和写入序号核对结果。

## 前几轮结果与原因判断

| 对照 | 测到什么 |
| --- | --- |
| 12 月 5 日通用站立历史 | 16 轮共 34,813 次实际模型调用。模型 P50 / P99 / 最大 **3.530 / 6.081 / 16.703 毫秒**，推理前 **1.787 / 5.302 / 23.234 毫秒**，推理后 **0.589 / 4.881 / 13.555 毫秒**。一轮最慢整拍 **31.189 毫秒**，光推理前就用了 **23.234 毫秒**，模型为 **3.972 毫秒**。旧站立与 A483 使用的入口和运行条件有差异。 [该轮日志](../standing_handover/runs/20261205T171215.634115+0800-drive/driven_joints.jsonl) |
| 12 月 5 日站立预检和解释器对照 | 预检曾出现首拍 **27.214 毫秒**，其中计划时刻到采样点 **7.394 毫秒**，采样点到候选目标算好 **19.821 毫秒**。另一次对旧模型施加模拟发送负载，5 毫秒解释器切换间隔的两轮模型调用最大值为 **37.369、26.181 毫秒**，原生执行最大 **5.361、5.115 毫秒**。把切换间隔改到 1 毫秒后，两轮模型调用最大值为 **11.225、13.182 毫秒**。这组对照说明 Python 中测得的调用耗时可以包含较长的线程交接等待。 [预检时序复核](../../G1-deploy/review_03/G1_TIMING_REVIEW.md) · [旧模型隔离对照](../standing_handover/runs/20261205T152511.407983+0800-drive/inference_root_cause.json) |
| 12 月 6 日锁定姿态主动平衡 | 早期试验整拍 **24.26 毫秒**停发，目标处理约 **19.57 毫秒**。改为 30 毫秒后另有一轮目标年龄估算达 **42.36 毫秒**。后续拆开反馈、发送、目标、日志并调整排程，一轮 **47.98 秒**正常结束，最大整拍 **7.81 毫秒**。该轮是几何主动平衡站立，与 A483 模型推理是两个入口。 [当日调试记录](../../G1-deploy/2026-12-06-G1-调试记录.md) |
| 12 月 6 日 A483 只读预检与发送回路 | 原真机启动前 601 拍预检整拍最大 **11.436 毫秒**，零次超时。早期独立 150 秒只读发送回路试验使用实时反馈和本地写入记录器，7,500 拍的最大整拍 **17.323 毫秒**，最大发令间隔 **7.456 毫秒**。该试验验证发送循环，动作和反馈输入与这次完整历史回放不同。 [早期发送回路数据](../runs/a483-first-frame-20261206/full-sequence/readonly-timing.json) · [试验脚本](../runs/a483-first-frame-20261206/check_timing.py) |
| 12 月 7 日 A483 单核计算回放 | 在 G1 上依历史反馈重算 5,861 个模型拍，模型中位数 **4.567 毫秒**、最大 **13.949 毫秒**，最大整拍 **16.492 毫秒**。当时为独立计算计时，使用简化的历史动作递推，最大目标角差 **0.26 弧度**。本次完整双核回放进一步校正了历史动作，并带入了实际发送循环和日志。 |

### 双核带来的提升

在 G1 上用同一个重建输入、20 毫秒节奏及频率采样对照，单核固定在 CPU 13，双核用 CPU 13 和 11。双核组也关闭了模型工作线程的空闲自旋。

| 固定输入只测模型 | 次数 | P50 | P99 | 最大 |
| --- | ---: | ---: | ---: | ---: |
| 单核，无频率采样 | 1,500 | 2.535 | 2.764 | 3.031 |
| 单核，有频率采样 | 4,900 | 2.557 | 2.829 | 3.038 |
| 双核，有频率采样 | 2,800 | 1.542 | 2.065 | 2.380 |

按同样采样方式比较，双核组合的模型中位数下降约 **40%**，P99 下降约 **27%**。两组固定输入的 29 维动作输出逐项一致。模型调用变快有直接对照，整拍改善中由双核单独贡献的比例还缺少同线程条件、同一套完整回放的单核对照。

### 降频与算子尖峰

早期 A483 固定输入算子记录曾抓到一次 **13.326 毫秒**的调用，典型调用 **5.169 毫秒**。其中通用矩阵乘法 `Gemm` 的总耗时从 **4.112** 升到 **11.944 毫秒**，解释了约 **96%** 的额外等待时间。该次调用目标线程 CPU 用时 **13.293 毫秒**，首尾报告频率分别为 **2.601** 和 **1.026 GHz**。首尾频率读数只给出两个观测点，缺少该次调用内的连续实测。

后一次单核对照在 CPU 6 每约 **0.5 毫秒**采样 CPU 13 的硬件频率，同时记录推理线程的周期数和指令数。4,900 次里 4,896 次在推理窗口内有采样，201 次观测到频率下降，其中最慢 **2.725 毫秒**。全组最慢 **3.038 毫秒**那一拍的六个频率点均为 **0.972 GHz**。它执行约 **294.5 万**个 CPU 周期，典型拍约 **248.1 万**，指令数都约 **425.4 万**。本次频率实验未出现大于 10 毫秒的尖峰，现有数据仍不足以把历史长拍归因于降频。

开启算子记录的另一次对照测了 3,500 次，最慢 **7.782 毫秒**。矩阵乘法总耗时为 **2.073 毫秒**，典型值 **2.034 毫秒**。约 **4.924 毫秒**出现在两个算子之间，并且两轮跟踪记录在多处相同的 2 的幂次方事件序号附近出现类似停顿。现象符合跟踪记录扩容的特征，具体实现与历史真机尖峰的根因仍待确认。判断应分别看唤醒、模型、前后处理和发令记录。

### 图形处理器试验

图形处理器（GPU）已在同一台 G1 上用 NVIDIA TensorRT `10.16.2` 测过。使用固定输入、32 位浮点数，并通过 `--noTF32` 关闭 TensorFloat-32。共测 1,500 次，调用间隔中位数约 19.2 毫秒。工具统计的输入传输、GPU 计算、输出传输耗时之和 P50 / P99 / 最大为 **0.651 / 1.469 / 1.656 毫秒**。用输入传输起点到输出传输终点的导出时间戳计算，相应为 **1.400 / 1.510 / 1.700 毫秒**。与 CPU 的 29 维动作最大绝对差为 **`4.541e-6`**。GPU 版本接入实际目标循环后的传输同步、推理前后处理、连续发令间隔仍待测。 [TensorRT 计时口径](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html)

## 后续复核与复现

目前可把本次双核配置作为 A483 的机上只读复现版本。目标和发送仍按 20、2 毫秒排程，继续沿用现有的 20、30、40 毫秒检查。若需要确认端到端改善，第一次主动复测应把模型并行和按角色绑核带入同一 A483 入口，沿用原反馈、发送和日志的实时优先级，同时记录各线程实际所在的核与优先级。记录目标整拍、动作参考帧首次写入、每次真实发布前后时间和当时目标年龄，检查 216 帧顺序及末帧保持。驱动器收包以驱动器或内部总线的观测为准。若先要量化双核本身的收益，用同一历史反馈、线程分工和发送替身补一轮单核对照即可。GPU 适合在模型尖峰仍明显时用同一口径比较。

完整双核回放已用 `verify.py` 单独复算原始时钟，核对了记录单调性、8,242 次首次写入、216 个连续动作帧及最慢拍。原始文件如下，正文保留上述配置、汇总数据和实际使用的回放脚本。

| 来源 | 位置 |
| --- | --- |
| A483 原真机逐拍记录与事件 | G1 原部署副本的 `standing_handover_fixed/runs/20261206T201838.842682+0800-a483-motion/` |
| 双核完整回放结果 | G1 `/tmp/g1-dual-full-replay.5L2j4M/full/`，工作站副本 `/tmp/g1-dual-full-replay.gNASaD/`。含 `summary.json`、`driven_joints.jsonl`、`events.jsonl` 和 `send-times.npz`。 |
| A483 单核计算与首轮算子记录 | 工作站 `/tmp/g1-a483-replay-results.p23dkyoa/`，重点见 `replay-summary.json`、`fixed-input-operator-summary.json`。 |
| 频率、固定输入单核与双核、GPU | 工作站 `/tmp/g1-frequency-results.UubJ7f/`，重点见 `cpu-analysis.json`、`gpu-analysis.json`、`profiled-operators-summary.json` 和 `profiler-boundaries.json`。 |

以下命令在 G1 上用原部署解释器运行只读回放，输出写进新建的临时目录。若原临时目录已清理，把文末的 `replay.py` 保存到新目录，再把 `replay_script` 指向该文件。逐拍比较取 `target_ready_ns - scheduled_ns`，写入间隔取 `send-times.npz` 中相邻 `write_ns` 的差。

```bash
cd /home/jeir/chenyiwei/Supermimic_ws/a483-20261206
replay_dir=$(mktemp -d /tmp/g1-a483-dual-repeat.XXXXXX)
replay_script=/tmp/g1-dual-full-replay.5L2j4M/replay.py
sudo -- prlimit --rtprio=32:32 -- \
  setpriv --reuid=jeir --regid=jeir --init-groups \
  env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  taskset -c 3-5,8,11,13 \
  ../.conda/envs/supermimic-deploy/bin/python \
  "$replay_script" "$replay_dir/full"
```

## 回放源码

<details>
<summary>replay.py</summary>

```python
import argparse
from collections import Counter
from pathlib import Path
from threading import current_thread
from time import monotonic_ns
from types import SimpleNamespace
from unittest.mock import patch
import json
import os

import numpy as np
import onnxruntime as ort

from standing_handover_fixed import a483, robot_runtime as runtime
from standing_handover_fixed.geometry import rotation
from standing_handover_fixed.observe_robot import Reading
from standing_handover_fixed.robot_standing import StandingPlan, predicted_torque


TARGET_CPU = 13
MODEL_WORKER_CPU = 11
ROLE_CPUS = {"target": TARGET_CPU, "send": 8, "log": 5}
DDS_FREE_SOURCE = 1


def read_rows(folder, limit):
    with (folder / "driven_joints.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    with (folder / "events.jsonl").open() as stream:
        events = [json.loads(line) for line in stream]
    first = next(event for event in events if event["event"] == "first_motor_frame")
    enabled = next(event for event in events if event["event"] == "takeover_feedback_enabled")
    if len(rows) != 8242 or sum(row["phase"] == a483.PLAY for row in rows) != 216:
        raise ValueError("源日志的拍数与 A483 真机记录不一致")
    return rows[:limit], np.asarray(first["command"]), enabled["time_ns"]


class ReplayObserver:
    def __init__(self, rows, mode):
        mode_machine, mode_pr = (int(item) for item in mode)
        self.states = [np.asarray(row["state"]) for row in rows]
        self.messages = [
            SimpleNamespace(
                mode_machine=mode_machine,
                mode_pr=mode_pr,
                decoded_state_values=state,
                motor_state=(),
                imu_state=SimpleNamespace(
                    quaternion=row["quaternion_wxyz"], gyroscope=row["gyroscope_rad_s"]
                ),
            )
            for row, state in zip(rows, self.states, strict=True)
        ]
        self.ages = [row["time_ns"] - row["received_ns"] for row in rows]
        self.target_index = 0
        self.sent_index = 0

    def latest(self):
        index = self.target_index if current_thread().name == "standing-target" else self.sent_index
        return Reading(monotonic_ns() - self.ages[index], DDS_FREE_SOURCE, self.messages[index]), None, {}

    def remote(self):
        return (0, 0, 0)


class RecordingWriter:
    handle = 2

    def __init__(self, observer, first_command, frames):
        self.observer = observer
        self.indices = {id(frame): index for index, frame in enumerate(frames)}
        self.indices[id(first_command)] = -1
        self.last = len(frames) - 1
        self.finished = False
        self.sent = []

    def send(self, frame):
        timestamp = monotonic_ns()
        index = self.indices[id(frame)]
        self.sent.append((timestamp, index))
        self.observer.sent_index = max(0, index)
        self.finished = index == self.last


class ReplayTrial(a483.A483Trial):
    def __init__(self, package, reference, rows, commands, writer, recorded_enabled, first_command):
        super().__init__(package, reference)
        self.rows = rows
        self.commands = commands
        self.writer = writer
        self.recorded_enabled = recorded_enabled
        self.first_command = first_command
        self.error_angles = []

    def begin(self, plan, observer, enabled_ns):
        super().begin(plan, observer, enabled_ns)
        self.enabled_ns = self.recorded_enabled

    def update(self, state, base, gyro, _now_ns, *, foot_separation=None):
        index = self.observer.target_index
        row = self.rows[index]
        previous_command = self.first_command if index == 0 else self.commands[index - 1]
        self.package.motor.previous = previous_command[:, 0]
        self.phase, self.step = row["phase"], row["step"]
        self.recorded_time = row["time_ns"]
        if self.phase == a483.ALIGN and self.align_ns is None:
            self.start_q = previous_command[:, 0].copy()
            self.align_ns = self.recorded_time
        if self.phase == a483.HANDOVER and self.handover_ns is None:
            self.handover_ns = self.recorded_time
            self.plan.control.record_position_target(previous_command[:, 0])
        if self.phase == a483.PLAY:
            self.clip.frame = self.step
            self.plan.reference = self.clip
        elif self.phase == a483.END_HOLD and self.end_hold_ns is None:
            self.end_hold_ns = self.recorded_time
            self.plan.reference = self.final
            self.plan.anchor = foot_separation.copy()
        metrics = self.metrics(state, base, gyro, foot_separation)
        if "foot_placement_error_mm" in row:
            metrics.update(self.placement_metrics(state[:, 0], base))
        return metrics

    def command(self, state, base, gyro, _now_ns, *, infer):
        index = self.observer.target_index
        recorded = self.commands[index]
        computed = super().command(state, base, gyro, self.recorded_time, infer=infer)
        self.error_angles.append(float(np.max(np.abs(computed[:, 0] - recorded[:, 0]))))
        if self.phase == a483.HANDOVER:
            self.plan.control.record_position_target(recorded[:, 0])
        elif self.handover_ns is not None:
            motor = self.package.motor
            available = motor.torque_limit - motor.torque_reserve_nm
            recoverable = (np.abs(predicted_torque(recorded, state)) < available - 1e-5) & (
                np.abs(recorded[:, 4]) < motor.torque_limit - 1e-5
            )
            if self.phase in (a483.PLAY, a483.END_HOLD):
                recoverable[motor.left_knee] = False
            if self.phase == a483.END_HOLD:
                recoverable[a483.LEFT_WRIST_PITCH] = False
            model = self.plan.control
            raw = model.offset + model.scale * model.previous_action
            raw[recoverable] = recorded[recoverable, 0] + recorded[recoverable, 4] / recorded[recoverable, 2]
            model.record_position_target(raw)
        self.observer.target_index = min(index + 1, len(self.rows) - 1)
        return recorded

    def completion(self, _now_ns):
        if self.writer.finished:
            return "历史反馈只读回放完成"


def initialize_model(package):
    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op_thread_affinities", str(MODEL_WORKER_CPU + 1))
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(a483.HERE / "assets/policy_motion.onnx"), sess_options=options, providers=["CPUExecutionProvider"])
    package.session = session
    affinities = [sorted(os.sched_getaffinity(int(path.name))) for path in Path("/proc/self/task").iterdir()]
    if [MODEL_WORKER_CPU] not in affinities:
        raise RuntimeError("双线程模型的工作线程核绑定未生效")
    warm = {
        name: np.zeros(tuple(dim.shape), dtype=np.float32)
        for name, dim in ((node.name, node) for node in session.get_inputs())
    }
    for _ in range(runtime.SHADOW_WARMUP_STEPS):
        session.run(["actions"], warm)
    return affinities


def stats(values):
    ns = np.asarray(values)
    if ns.size == 0:
        return None
    return dict(count=ns.size, p50_ms=float(np.percentile(ns, 50) / 1e6),
                p99_ms=float(np.percentile(ns, 99) / 1e6),
                p999_ms=float(np.percentile(ns, 99.9) / 1e6), max_ms=float(ns.max() / 1e6))


def read_written(folder, trial, writer, affinities, problem):
    with (folder / "driven_joints.jsonl").open() as stream:
        recorded = [json.loads(line) for line in stream]
    with (folder / "events.jsonl").open() as stream:
        events = [json.loads(line) for line in stream]
    frames = [{**record, "source_line": index + 1} for index, record in enumerate(recorded)]
    clock = np.asarray(writer.sent, dtype=np.int64).reshape(-1, 2)
    np.savez_compressed(folder / "send-times.npz", write_ns=clock[:, 0], source_index=clock[:, 1])
    gaps = np.diff(clock[:, 0])
    if gaps.size and np.any(gaps <= 0):
        raise RuntimeError("发令计时时钟顺序异常")
    first_write = {}
    for timestamp, index in writer.sent:
        if index >= 0:
            first_write.setdefault(index, timestamp)
    written_indices = list(first_write)
    played = [index for index, row in enumerate(trial.rows) if row["phase"] == a483.PLAY]
    completed = writer.finished and len(frames) == len(trial.rows) and written_indices == list(range(len(trial.rows)))
    elapsed = [row["target_ready_ns"] - row["scheduled_ns"] for row in frames]
    modeled = [row["model_inference_ns"] for row in frames if row["model_inference_ns"] > 0]
    summary = dict(
        completed=completed, error=problem, expected_frames=len(trial.rows), calculated_frames=len(frames),
        modeled_frames=len(modeled), first_sent_frames=len(first_write), action_frames_written=len(trial.sent_times),
        action_frames_expected=len(played), phases=dict(Counter(row["phase"] for row in frames)),
        callback_span_s=(clock[-1, 0] - clock[0, 0]) / 1e9 if len(clock) else None,
        role_cpus=ROLE_CPUS, onnx_threads=2, onnx_worker_cpu=MODEL_WORKER_CPU, initial_affinities=affinities,
        target_cycle=stats(elapsed), model_call=stats(modeled),
        sender_callback_gap=stats(gaps), sender_gaps_above_4ms=int(sum(gaps > 4_000_000)),
        sender_gaps_above_5ms=int(sum(gaps > 5_000_000)), sender_gaps_above_40ms=int(sum(gaps > 40_000_000)),
        first_write_gap=stats(np.diff(list(first_write.values()))),
        action_first_write_gap=stats(np.diff(trial.sent_times)),
        target_age_at_first_write=stats([
            timestamp - frames[index]["target_submit_ns"] for index, timestamp in first_write.items()
            if index < len(frames) and frames[index]["target_submit_ns"] is not None
        ]),
        over_20ms=int(sum(value >= 20_000_000 for value in elapsed)),
        accepted_late=int(sum(row["stationary_delay_accepted"] for row in frames)),
        maximum_reconstructed_target_error_rad=max(trial.error_angles, default=None),
        termination_events=[event for event in events if event["event"] in (
            "aligned_trial_finished", "target_cycle_overrun", "motor_timing_rejected", "motor_loop_ended",
        )],
    )
    if elapsed:
        worst = frames[int(np.argmax(elapsed))]
        summary["slowest_target_cycle"] = {
            "source_line": worst["source_line"], "phase": worst["phase"], "step": worst["step"],
            "wall_ms": max(elapsed) / 1e6, **{
                key.removesuffix("_ns") + "_ms": worst[key] / 1e6
                for key in ("wake_offset_ns", "feedback_processing_ns", "foot_kinematics_ns",
                            "state_processing_ns", "model_inference_ns", "target_processing_ns", "cycle_cpu_ns")
            },
        }
    if gaps.size:
        index = int(np.argmax(gaps))
        summary["longest_sender_gap"] = {
            "ms": float(gaps[index] / 1e6), "call_index": index + 1,
            "before_source_line": int(clock[index, 1]) + 1, "after_source_line": int(clock[index + 1, 1]) + 1,
        }
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return completed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--limit", type=int, default=8242)
    args = parser.parse_args()
    root = Path.cwd()
    run = root / "standing_handover_fixed/runs/20261206T201838.842682+0800-a483-motion"
    rows, first_command, recorded_enabled = read_rows(run, args.limit)
    args.folder.mkdir(exist_ok=False)
    package = a483.A483Package(a483.HERE / "assets/standing.npz", root / "live_limits.a483.json")
    affinities = initialize_model(package)
    observer = ReplayObserver(rows, package.captured_mode)
    commands = [np.asarray(row["command"]) for row in rows]
    writer = RecordingWriter(observer, first_command, commands)
    trial = ReplayTrial(package, a483.A483Reference(root / "A483.npz", package), rows, commands,
                        writer, recorded_enabled, first_command)

    def dry_takeover(_observer, _switcher, _package, _log, _cleanup, **_options):
        reading, _, _ = observer.latest()
        state, base, _ = package.validate_state(reading)
        plan = StandingPlan(package, first_command, state, base, reference=trial.reference_for(base))
        now = monotonic_ns()
        return writer, plan, reading, now, now

    apply_priority = runtime.set_locked_thread_priority

    def place_role(log, role, priority):
        os.sched_setaffinity(0, {ROLE_CPUS[role]})
        return apply_priority(log, role, priority)

    problem = None
    try:
        with (
            patch.object(runtime, "wait_for_remote_start", return_value=None),
            patch.object(runtime, "start_takeover", side_effect=dry_takeover),
            patch.object(runtime, "MotorWriter", side_effect=AssertionError("只读回放检测到电机发布端创建调用")),
            patch.object(runtime, "release_for_takeover", side_effect=AssertionError("只读回放检测到运控切换调用")),
            patch.object(runtime, "set_locked_thread_priority", side_effect=place_role),
        ):
            runtime.drive(observer, None, package, args.folder, alignment=trial,
                          target_written=trial.target_written, realtime=True,
                          allow_stationary_delay=trial.allow_stationary_delay)
    except Exception as error:
        problem = f"{type(error).__name__}: {error}"
    if not read_written(args.folder, trial, writer, affinities, problem):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
```

</details>

<details>
<summary>verify.py</summary>

```python
from pathlib import Path
import json
import sys
import numpy as np

p = Path(sys.argv[1])
s = json.loads((p / "summary.json").read_text())
with np.load(p / "send-times.npz", allow_pickle=False) as data:
    clock = data["write_ns"]
    source = data["source_index"]
with (p / "driven_joints.jsonl").open() as stream:
    frames = [json.loads(line) for line in stream]
durations = np.asarray([r["target_ready_ns"] - r["scheduled_ns"] for r in frames])
gaps = np.diff(clock)
expected = np.arange(s["expected_frames"])
unique, first = np.unique(source[source >= 0], return_index=True)
assert np.all(gaps > 0) and np.all(np.diff(source) >= 0)
assert s["calculated_frames"] == len(frames) and s["first_sent_frames"] == len(unique)
assert len(durations) == s["target_cycle"]["count"] and len(gaps) == s["sender_callback_gap"]["count"]
assert durations.max() / 1e6 == s["slowest_target_cycle"]["wall_ms"]
assert gaps.max() / 1e6 == s["longest_sender_gap"]["ms"]
assert sum(int(row["target_submit_ns"] is not None) for row in frames) >= s["first_sent_frames"]
if s["completed"]:
    assert np.array_equal(unique, expected)
    assert s["action_frames_written"] == s["action_frames_expected"] == 216
    assert sum(row["model_inference_ns"] > 0 for row in frames) == 5861
    assert [row["step"] for row in frames if row["phase"] == "原速执行 A483"] == list(range(216))
worst = int(np.argmax(gaps))
print(json.dumps(dict(
    milestones=[s["calculated_frames"],s["first_sent_frames"],s["action_frames_written"]],
    sender_calls=len(clock),
    sender_average_gap_ms=float(np.mean(gaps)/1e6),
    sender_average_rate_hz=float(1e9/np.mean(gaps)),
    longest_gap_nearby_ms=(gaps[max(0,worst-3):worst+4]/1e6).tolist(),
    largest_gap_source_ordinal=[int(source[worst])+1,int(source[worst+1])+1],
    slowest_cycle_index=int(np.argmax(durations))+1,
), ensure_ascii=False))
```

</details>
