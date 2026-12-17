# G1 固定站立交接状态机

本轮目标为 `G1_work/standing_handover_fixed`。应用代码与上一轮获取的 G1 副本逐字节一致。以下描述代码实际经历的阶段和能观察到的事件。替身试验覆盖释放应答、陈旧状态、发送失败及退出，不连接电机通信。

```mermaid
flowchart TD
    A["加载 76000 模型、站立包与状态订阅"] --> B["热身及 12 秒只读演练"]
    B -->|"只读入口结束或检查失败"| X["应用退出"]
    B -->|"主动入口且预检通过"| C["等待 F1 加 Y 持续半秒"]
    C --> D["构造本方发布端并核对新鲜反馈和原指令"]
    D -->|"校验失败"| X
    D --> E["请求官方释放模式"]
    E -->|"客户端失败、应答超时或操作员停止"| U["结束本方发布，物理控制归属待确认"]
    E -->|"应答 0"| F["等候官方指令最近一次接收后满 8 毫秒"]
    F --> G["核对发布来源、姿态及首帧"]
    F -->|"换源或等候超时"| U
    G -->|"校验或写入失败"| U
    G -->|"写入函数返回"| H["继承原电机指令，随后两段平滑交接"]
    H --> I["固定参考，持续读取反馈并推理"]
    H -->|"持续失稳"| J["平滑回到原关节指令"]
    I -->|"持续失稳"| J
    I -->|"累计连续 60 秒"| K["记入结果并继续闭环"]
    K -->|"持续失稳"| J
    H -->|"反馈、发送、日志异常或停止"| U
    I -->|"反馈、发送、日志异常或停止"| U
    J -->|"反馈、发送、日志异常或停止"| U
    K -->|"反馈、发送、日志异常或停止"| U
    U -. "现场承托确认后的独立入口" .-> V["查询并请求恢复官方 ai 模式"]
    V -. "现场确认模式、控制来源和承重" .-> W["实际终态由现场确认"]
```

| 阶段 | 进入及成功条件 | 失败、退出及依据 |
|---|---|---|
| 热身与只读核对 | 先加载模型，再用官方支撑期间的反馈计算候选目标。验证首目标、数据接收空档、样本错误与 20 毫秒周期。 | 只读入口传入 `ModeQuery` 并检查锁定站立，主动入口传 `None`，两份现有记录的模式字段为空。此阶段不进入本方电机写入。 [入口第 767 行](../../G1_work/standing_handover_fixed/robot_runtime.py#L767) · [判定第 282 行](../../G1_work/standing_handover_fixed/robot_runtime.py#L282) |
| 等操作员与准备 | `F1+Y` 持续半秒。读取过去五秒的状态空档，建输出端，校验当前来源、官方命令、模式字段、扩展槽、反馈和新鲜度。 | 如预备期间失败，在释放前关闭已建输出端。用于校验的唯一活跃来源由运行中的指令观测确定。 [准备第 517 行](../../G1_work/standing_handover_fixed/robot_runtime.py#L517) · [来源检查第 193 行](../../G1_work/standing_handover_fixed/robot_standing.py#L193) |
| 发出释放请求 | 重新确认原指令及来源与准备阶段一致。调用软件开发工具包（SDK）的 `ReleaseMode()`，客户端等待上限配置为 1 秒。 | 非零、请求异常、应答不明或短按停止键转入关发布端。应答超时只有客户端等待结果，固件动作未知。 [请求第 396 行](../../G1_work/standing_handover_fixed/robot_runtime.py#L396) · [客户端配置第 179 行](../../G1_work/standing_handover_fixed/observe_robot.py#L179) |
| 静默与首帧 | 释放应答后在 40 毫秒内等待此前来源静默 8 毫秒。复核原始命令和扩展字段、反馈年龄、当前静止和相对骨盆姿态变化；随后按原指令写入。 | 超时、换源、反馈异常、刚恢复官方指令、短按停止或写入异常即退出。本方可处于零条写入，或一次写入尝试未成功返回。 [首帧前复核第 438 行](../../G1_work/standing_handover_fixed/robot_runtime.py#L438) · [首帧写入第 486 行](../../G1_work/standing_handover_fixed/robot_runtime.py#L486) |
| 主动交接与固定站立 | 主循环安排 2 毫秒写入，推理线程每 20 毫秒生成目标。其余关节先用 1.4 秒过渡，腰部侧倾与俯仰随后用 1.4 秒过渡。固定参考满足 60 秒条件时记录结果并继续更新。 | 反馈或目标过期、第三方发指令、官方重新发指令、推理超周期、写入错误、日志错误和停止分别走到退出。普通失稳持续 100 毫秒会进入原关节指令恢复。 [循环第 556 行](../../G1_work/standing_handover_fixed/robot_runtime.py#L556) · [发送第 675 行](../../G1_work/standing_handover_fixed/robot_runtime.py#L675) · [关节过渡第 260 行](../../G1_work/standing_handover_fixed/robot_standing.py#L260) · [站立判定第 27 行](../../G1_work/standing_handover_fixed/standing_sequence.py#L27) |
| 向原关节指令恢复 | 以进入该阶段时的最新目标作为起点，0.6 秒插值到原指令，继续复核反馈和命令。 | 此分支仍在本方发布循环内，控制归属没有主动转回官方。出现上述异常时仍关闭本方发布端。 [恢复计算第 595 行](../../G1_work/standing_handover_fixed/robot_runtime.py#L595) · [退出第 709 行](../../G1_work/standing_handover_fixed/robot_runtime.py#L709) |
| 独立的官方模式恢复入口 | 现场人员确认承托后进入。查询当前模式，若为空且状态静止、近 40 毫秒无活跃命令来源、遥控无阻尼请求，再请求选择 `ai`。 | 失败或应答超时由现场确认。其调用与主动循环退出分开，模式应答与实际站立还需分别观察。 [恢复入口第 753 行](../../G1_work/standing_handover_fixed/robot_runtime.py#L753) · [恢复检查第 11 行](../../G1_work/standing_handover_fixed/vendor_standing.py#L11) |

## SDK 应答与控制归属

`CheckMode` 返回 0 时解析模式数据。`ReleaseMode` 和 `SelectMode` 返回应答码及空的第二项。SDK 的 3102 表示客户端发请求失败，3104 表示等待接口应答超时。0 能证明客户端收到成功状态的应答，应用随后还须观察来源和反馈。写入函数返回、应用日志中的 `first_motor_frame`、电机实际采纳命令是三个不同的观察点。官方示例演示了模式查询和释放，以及低层命令接口，固件接管后的支撑状态尚待现场验证。 [宇树模式切换客户端](https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/unitree_sdk2py/comm/motion_switcher/motion_switcher_client.py) · [应答实现](https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/unitree_sdk2py/rpc/client_base.py) · [返回码](https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/unitree_sdk2py/rpc/internal.py) · [官方低层示例](https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/example/g1/low_level/g1_low_level_example.py)

最高风险已通过完整 `drive` 调用复现。替身返回释放成功，下一次反馈校验失败，应用未调用首帧写入，随后关闭本方发布端。另有一条故障路径在释放结果入队时填满日志队列，同样以零写入和关闭发布端结束，失败及关闭事件还可能缺失。当前缺少能独立证实稳态支撑的终态。先由现场确认释放后各阶段的控制归属、空窗期间的承托、固件失联行为以及官方运行状态的确认方法，再审定异常和停止流程。 [关闭发布端第 364 行](../../G1_work/standing_handover_fixed/robot_runtime.py#L364) · [日志队列第 79 行](../../G1_work/standing_handover_fixed/robot_runtime.py#L79) · [离线复测矩阵](RETEST_MATRIX.md)
