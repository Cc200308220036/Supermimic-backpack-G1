# G1 机上部署版本与环境核对

**2026 年 12 月 6 日 10:46，北京时间。** 通过安全外壳协议（SSH）的严格主机身份校验登录 G1 `192.168.123.88`，远端 `pwd` 确认目标目录为 `/home/jeir/chenyiwei/Supermimic_ws/standing_handover_fixed`。核对的是该目录中的部署文件，筛选后的进程列表没有出现目标控制程序，因此运行中的控制源仍待现场确认。

| 文件 | 机上字节数 | 与本地已审副本逐字节对照 |
|---|---:|---|
| `control.py` | 1,882 | 一致 |
| `geometry.py` | 3,077 | 一致 |
| `observe_robot.py` | 10,409 | 一致 |
| `remote_control.py` | 1,565 | 一致 |
| `robot_runtime.py` | 30,116 | 一致 |
| `robot_standing.py` | 11,859 | 一致 |
| `standing_sequence.py` | 3,296 | 一致 |
| `vendor_standing.py` | 1,597 | 一致 |
| `locked_standing.json` | 2,367 | 一致 |
| `assets/standing.npz` | 177,907 | 一致 |
| `assets/policy_motion.onnx` | 35,324,455 | 一致，实际逐字节匹配 76,000 轮文件 |

核对使用 `pwd`、`stat`、限定文件清单的 `tar -cf -` 读取，以及本地字节比较。现有日志按文件逐一读取。工作区分支为 `main`，目标部署文件尚未纳入该分支的版本跟踪，因而以本次实机文件和同一份本地副本为准。 [资产清单与 29 轴映射](MODEL_MANIFEST_V2.json) · [复现脚本](third_timing_review.py)

### 模型和启动路径

机上 `assets/policy_motion.onnx` 与本地 `checkpoint_test/motion-10frames-round-076000/policy_motion.onnx` 完全相同。84,000 轮候选为 35,318,319 字节，来自训练保存点 `iter-083999`，与机上模型文件不同。两份开放神经网络交换格式（ONNX）图均通过本地校验，输入 `history=(1,10,93)`、`goal=(1,640)`，输出 `actions=(1,29)`，均为 32 位浮点数。固定站立入口仍按 76,000 轮文件走默认加载路径。 [模型加载第 19 行](../../G1_work/standing_handover_fixed/robot_standing.py#L19) · [数据与图元信息](MODEL_MANIFEST_V2.json)

| 代码节点 | 查到的实际行为 |
|---|---|
| 主动选项与模式查询 | `--send` 的只读预检传入 `query=None`，预检成功后进入接管。 [入口第 729 行](../../G1_work/standing_handover_fixed/robot_runtime.py#L729) · [实际分发第 767 行](../../G1_work/standing_handover_fixed/robot_runtime.py#L767) |
| 释放、首帧及异常 | 释放之后等待旧来源静默并复核反馈，首帧写入成功返回才记事件；异常沿退出路径关闭本方发布端。 [释放第 424 行](../../G1_work/standing_handover_fixed/robot_runtime.py#L424) · [首帧第 486 行](../../G1_work/standing_handover_fixed/robot_runtime.py#L486) · [关闭第 667 行](../../G1_work/standing_handover_fixed/robot_runtime.py#L667) |
| 反馈有效性 | 回调由数据分发服务（DDS）交付后给每次接收赋新时间，`tick`、循环冗余校验（CRC）及反馈来源均未参加应用层新鲜度判定。 [回调第 65 行](../../G1_work/standing_handover_fixed/observe_robot.py#L65) · [反馈校验第 125 行](../../G1_work/standing_handover_fixed/robot_standing.py#L125) |

### PC2 环境及可得证据

机内计算机架构 `aarch64`，内核 `6.8.12-1021-tegra`。系统 `python3` 为 3.12.3。上一轮用于 G1 历史数组回放、第三轮只读确认仍可用的解释器是 `/home/jeir/src/agent-harness/.pixi/envs/backpack/bin/python`，版本 3.12.16。只读包元信息给出 ONNX Runtime 1.32.0、NumPy 2.3.5、Cyclone DDS 0.10.5 和宇树软件开发工具包（SDK）1.0.1。本轮查询了筛选过的进程名称、运行记录、内核及包元信息，未取得实际运行中控制器的解释器路径。

观测时主机运行时间约 48 分钟，平均负载为 3.60、3.05、2.96，处理器调频模式为 `schedutil`。筛选的进程名称只能作为当时的主机观察。现场空闲许可未取得，因此本轮 G1 环节限于轻量读取，不计入新的机上离线计算样本。固件版本、真实载荷质量和安装位置仍缺确认。训练机器人模型有 4.1 千克固定载荷，真实设备的质量和质心差异仍待测量。 [机上历史时序](G1_TIMING_REVIEW.md) · [训练机器人模型第 293 行](../../g1_backpack_mjlab/xmls/g1.xml#L293)
