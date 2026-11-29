# G1 背包机器人 B 组实测

本轮 B 组选定第 8191 轮动作网络。[入选 actor.pt](<B/checkpoints/iter-008191/actor.pt>) · [独立评测数据](<independent-results.json>)

低位按钮的下蹲深度在两个种子上都更接近参考，独立按键与拨杆整体的相对骨盆腕位误差在两个种子上都增大。独立长走两个种子各有 1/27 段达到误差要求，自然完成分别为 27/27 和 26/27。名义种子 42 的 A022 骨盆均差在调参单环境执行中为 23.58 cm，独立单环境复测为 25.39 cm，规定上限为 25 cm。

## 候选同步录像

种子 42。左侧为当步物理姿态，右侧为同一时刻对齐的参考。每段在实际单环境闭环执行时写入，包含开场和终止画面。运行记录含权重、片段、完整终止标志、每帧时刻及 ffprobe 结果。四段按键展示使用独立单环境重新执行。172 段统计使用完整清单的批量物理执行，每种子每段只计一次。A022 的种子 42 数值和录像来自同一次单环境执行。

| 录像 | 采集者 | 控制步 | 终止 | 编码帧数 | 视频秒数 | 元数据 |
| --- | --- | --- | --- | --- | --- | --- |
| [高位](<videos/independent-buttons/high_button_under_push_001__A484.mp4>) | A484 | 182 | motion_end | 92 | 3.68 | [运行记录](<videos/independent-buttons/high_button_under_push_001__A484.json>) |
| [低位](<videos/independent-buttons/low_button_under_push_001__A484.mp4>) | A484 | 264 | motion_end | 133 | 5.32 | [运行记录](<videos/independent-buttons/low_button_under_push_001__A484.json>) |
| [正中位](<videos/independent-buttons/mid_button_push_002__A484.mp4>) | A484 | 176 | motion_end | 89 | 3.56 | [运行记录](<videos/independent-buttons/mid_button_push_002__A484.json>) |
| [走停按键](<videos/independent-buttons/street_waiting_at_crossroad_button_press_sequence_002__A425.mp4>) | A425 | 769 | motion_end | 386 | 15.44 | [运行记录](<videos/independent-buttons/street_waiting_at_crossroad_button_press_sequence_002__A425.json>) |
| [A022](<videos/a022/walk_ff_loop_180_001__A022.mp4>) | A022 | 1032 | motion_end | 517 | 20.68 | [运行记录](<videos/a022/walk_ff_loop_180_001__A022.json>) |

[全部 14 段录像与物理记录、首末画面及编码核对](<video-index.json>)

## 数据与采样

B 组共 53,617 段、20,852,939 帧。A480 转入 22 段，A486 转入 42 段，合计 32 条原始录制及镜像，含 24 段按钮、40 段拨杆、12,594 帧。专项池共 72 段、17,538 帧。13 段同组的其他动作另存。训练与调参、独立测试及历史验证，以及调参与测试之间的采集者、关联组、原始录制三项交集均为空。[划分核对](<split-verification.json>) · [逐数组比较](<data/B/pack.json>)

两次作业均从 43455 轮读取权重及归一化，重新建立优化器与回放。512 个环境使用动作参考，0–63 号采专项，64–511 号采通用动作。动作参考与速度命令占比为 1.0 / 0.0。每环境回放 512 步，回放比为 2，世界模型与动作网络批量各 128。世界模型窗口 8 步，预测展开 16 步。世界模型学习率为 0.0002，动作和价值网络为 0.00005。控制步 20 毫秒，物理步 5 毫秒，背包质量 4.1 千克。

| 作业 | 轮数 | 真实控制转移 | 不同参考帧 | 剩余参考帧 | 世界模型 / 动作网络 / 价值网络更新 | 记录 |
| --- | --- | --- | --- | --- | --- | --- |
| 短程 | 128 | 65,536 | 65,535 | 20,787,404 | 121 / 121 / 2,420 | [训练核对](<B-check/verified.json>) |
| 正式 | 8192 | 4,194,304 | 3,687,554 | 17,165,385 | 8,185 / 8,185 / 163,700 | [训练核对](<B/verified.json>) |

| 作业 | 环境池 | 真实转移 | 已采段 / 总段 | 已采帧 / 总帧 | 片段首帧启动 | 早停后续采启动 | 世界模型回放样本 | 动作网络回放样本 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 短程 | 专项 | 8,192 | 72/72 | 8,191/17,538 | 73 | 0 | 1,924 | 1,890 |
| 短程 | 通用 | 57,344 | 448/53,545 | 57,344/20,835,401 | 448 | 0 | 13,564 | 13,598 |
| 正式 | 专项 | 524,288 | 72/72 | 17,538/17,538 | 2,203 | 3 | 131,358 | 130,690 |
| 正式 | 通用 | 3,670,016 | 5,854/53,545 | 3,670,016/20,835,401 | 5,854 | 110 | 916,322 | 916,990 |

真实转移根据每轮执行动作前的参考编号和环境编号复算。世界模型按实际抽中的 8 步窗口首帧计数，动作网络按实际抽中的起始状态计数。同一参考帧重复执行会增加转移数。[短程逐段采样](<B-check/exposure.csv>) · [正式逐段采样](<B/exposure.csv>) · [快照覆盖](<B/exposure-at-checkpoints.json>)

| 作业 | 秒 | 进程显存峰值 GiB | 进程组驻留内存峰值 GiB | 显存最小余量 GiB | 主机内存最小余量 GiB | 磁盘最小余量 GiB | 退出码 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 短程 | 112.0 | 9.17 | 13.97 | 22.16 | 40.88 | 181.62 | 0 |
| 正式 | 428.2 | 8.43 | 11.84 | 21.30 | 38.55 | 180.20 | 0 |

短程 0 号真实专项环境共执行 128 步。high_lever_switch_over_front_001__A480 从局部帧 0 开始，128 步，达到本次采集步数。录像含 1 个开场、0 个物理终止和 0 个重置画面。ffprobe 解出 65 帧，时长 2.60 秒。[短程同步录像](<videos/short-env-0.mp4>) · [逐步动作与姿态](<videos/short-env-0.steps.jsonl>)

短程全部环境合计记录自然结束 9 次，高度早停 0 次，倾角早停 0 次，普通时限 0 次。0、1 号专项环境实际首个控制状态均对应参考局部第 0 帧。其骨盆位置各分量最大差为 8.07e-07 米，关节最大差为 0 弧度。

物理求解器达到线搜索迭代上限的控制台提示，短程出现 449 条，正式出现 26,496 条。两次使用相同的仿真参数。[短程首帧与实际学习配置](<B-check/sampling-verification.json>) · [正式配置与回放核对](<B/sampling-verification.json>)

正式专项池续采实例，low_button_under_push_001__A486 在第 890 轮的 51 号环境执行局部帧 158 后触发 anchor_pos。第 891 轮由 51 号环境实采局部帧 159。

正式通用池续采实例，body_search_002__A116_M 在第 317 轮的 438 号环境执行局部帧 317 后触发 anchor_ori。第 318 轮由 438 号环境实采局部帧 318。

## 候选登记

在 B 的两份快照中依次比较名义旧动作与 A022 达成项数、两种子长走绝对与 P5 成对达成项数、较低种子按键完成数、较低种子长走误差内完成数及自然完成数、按原始录制等权的手腕相对骨盆均差，平局取较早轮。 [候选登记](<selection.json>)

| 快照 | 种子 | 按键完成 | 骨盆腕位 cm | 长走完成 | 长走误差内完成 | 绝对要求 | 与 P5 配对要求 | 旧 48 段 | A022 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| iter-043455 | 42 | 28/28 | 4.56 | 20/20 | 0 | 未达 | 通过 | 未达 | 未达 |
| iter-043455 | 43 | 28/28 | 4.76 | 20/20 | 0 | 未达 | 通过 | 未达 | 未达 |
| iter-004096 | 42 | 28/28 | 4.62 | 18/20 | 0 | 未达 | 未达 | 未达 | 未达 |
| iter-004096 | 43 | 28/28 | 4.68 | 19/20 | 0 | 未达 | 未达 | 未达 | 未达 |
| iter-008191 | 42 | 28/28 | 4.55 | 20/20 | 0 | 未达 | 通过 | 通过 | 通过 |
| iter-008191 | 43 | 28/28 | 5.17 | 20/20 | 1 | 未达 | 通过 | 未达 | 未达 |

| 快照 | 种子 | 世界腕位 cm | 骨盆腕位 cm | 下蹲深度绝对误差 cm | 停稳 % | 末步腕位 cm |
| --- | --- | --- | --- | --- | --- | --- |
| iter-004096 | 42 | 6.43 → 6.56 | 4.56 → 4.62 | 0.24 → 0.35 | 94.63 → 89.71 | 3.33 → 5.12 |
| iter-004096 | 43 | 6.52 → 7.01 | 4.76 → 4.68 | 0.23 → 0.29 | 95.39 → 91.27 | 2.92 → 4.02 |
| iter-008191 | 42 | 6.43 → 5.85 | 4.56 → 4.55 | 0.24 → 0.26 | 94.63 → 96.17 | 3.33 → 3.58 |
| iter-008191 | 43 | 6.52 → 6.27 | 4.76 → 5.17 | 0.23 → 0.31 | 95.39 → 97.78 | 2.92 → 3.65 |

表内按键成对指标使用每段已执行的全程，逐段文件另列双方共同区间。[iter-004096 种子 42](<pairs-tuning-buttons-iter-004096-42.json>) · [iter-004096 种子 43](<pairs-tuning-buttons-iter-004096-43.json>) · [iter-008191 种子 42](<pairs-tuning-buttons-iter-008191-42.json>) · [iter-008191 种子 43](<pairs-tuning-buttons-iter-008191-43.json>)

每个快照和两个种子的长走结果如下。骨盆误差取各段实际执行区间的均值，再对所有登记片段等权平均。脚踝俯仰角加速度使用绝对角加速度的第 95 百分位，单位为弧度每平方秒，剔除首尾各 25 帧后对两脚和有足够帧数的片段等权平均。落脚指标为高角加速度样本落在实际接触起点前后两步的比例。

| 种子 | 权重轮 | 自然完成 | 骨盆三维均差 cm | 水平均差 cm | 终点水平差 cm | 脚踝角加速度 | 参考角加速度 | 急变邻近落脚 % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | iter-043455 | 20/20 | 115.04 | 115.02 | 221.37 | 101.14 | 39.08 | 55.63 |
| 42 | iter-004096 | 18/20 | 141.67 | 141.64 | 282.55 | 87.07 | 39.29 | 52.33 |
| 42 | iter-008191 | 20/20 | 84.72 | 84.68 | 164.07 | 104.59 | 39.08 | 54.45 |
| 43 | iter-043455 | 20/20 | 115.18 | 115.16 | 222.61 | 76.37 | 39.08 | 60.54 |
| 43 | iter-004096 | 19/20 | 141.26 | 141.22 | 279.58 | 59.32 | 39.17 | 54.54 |
| 43 | iter-008191 | 20/20 | 78.39 | 78.34 | 157.10 | 74.96 | 39.08 | 58.12 |

[调参长走逐段，种子 42](<pairs-tuning-walk-42.json>) · [调参长走逐段，种子 43](<pairs-tuning-walk-43.json>)

## 独立按键与拨杆

两次使用同一参考、控制设置和随机种子。所有数值按初始权重 → 候选权重排列。下表误差单位为厘米，停稳为参考水平速度至多每秒 0.10 米时，实测速度也在此范围的控制步比例。先在每条录制内平均镜像，再等权平均各条录制。

| 种子 | 段 | 原始录制 | 自然完成 | 世界腕位 | 相对骨盆腕位 | 末步腕位 | 停稳 % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 172 | 86 | 172 → 171 | 6.66 → 6.05 | 4.90 → 5.25 | 3.33 → 4.28 | 91.12 → 93.07 |
| 43 | 172 | 86 | 172 → 172 | 5.72 → 5.97 | 4.85 → 5.75 | 3.12 → 3.82 | 93.67 → 92.44 |

正中位正向按键对应 mid_button_push。低位合计包括 low_button_over_push、low_button_push 和 low_button_under_push。下蹲深度取首帧骨盆高度减去最低高度，与同段参考深度比较后取绝对值。峰值高度差为参考主动腕最远伸出时的实测骨盆高度减参考高度。下表使用双方共同执行的控制步。

| 种子 | 动作 | 段/原始录制 | 世界腕位 | 骨盆腕位 | 深度绝对误差 | 峰值高度差 | 停稳 % | 末步腕位 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 高位按钮各方向 | 22/11 | 5.28 → 5.14 | 4.71 → 5.00 | 0.19 → 0.29 | 0.17 → -0.08 | 94.28 → 97.30 | 2.85 → 4.31 |
| 42 | 正中位正向按键 | 6/3 | 4.08 → 3.99 | 4.00 → 3.73 | 0.09 → 0.21 | 0.25 → 0.06 | 99.53 → 98.77 | 3.55 → 3.57 |
| 42 | 低位按钮各方向 | 18/9 | 17.54 → 8.70 | 6.63 → 6.48 | 8.50 → 3.69 | 9.51 → 1.30 | 73.40 → 84.12 | 3.83 → 4.40 |
| 42 | 低位下方按键 | 6/3 | 15.23 → 9.50 | 6.75 → 6.73 | 11.05 → 5.25 | 12.96 → 2.81 | 64.80 → 77.59 | 4.51 → 4.76 |
| 42 | 走停按键 | 2/1 | 14.62 → 17.65 | 4.43 → 4.15 | 1.37 → 0.18 | 1.05 → 0.89 | 88.69 → 78.75 | 4.61 → 4.27 |
| 43 | 高位按钮各方向 | 22/11 | 5.13 → 5.11 | 4.69 → 5.53 | 0.27 → 0.42 | 0.00 → -0.25 | 94.57 → 97.41 | 2.87 → 4.09 |
| 43 | 正中位正向按键 | 6/3 | 4.39 → 3.97 | 3.93 → 3.95 | 0.12 → 0.36 | 0.09 → -0.19 | 100.00 → 97.96 | 3.44 → 3.39 |
| 43 | 低位按钮各方向 | 18/9 | 8.49 → 10.93 | 5.55 → 7.04 | 9.50 → 4.34 | 10.28 → 1.68 | 84.66 → 77.55 | 3.30 → 4.07 |
| 43 | 低位下方按键 | 6/3 | 10.49 → 11.84 | 5.62 → 7.05 | 11.95 → 5.68 | 13.82 → 3.08 | 79.12 → 69.02 | 3.07 → 4.51 |
| 43 | 走停按键 | 2/1 | 16.65 → 7.64 | 4.36 → 4.47 | 0.70 → 0.53 | 1.19 → 0.40 | 87.77 → 87.61 | 4.17 → 4.90 |

腕轨迹均在骨盆坐标系计算，单位为厘米。路程取第一个物理步之后连续点的距离之和，伸手为参考主动腕伸出最远时相对首帧的位置变化，收手为伸手幅度减去末帧相对首帧的位移。

| 种子 | 实际路程 | 候选对应参考路程 | 实际伸手 | 参考伸手 | 实际收手 | 参考收手 |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | 120.04 → 116.92 | 119.45 | 41.62 → 39.39 | 43.54 | 37.49 → 34.07 | 41.25 |
| 43 | 117.03 → 117.13 | 119.63 | 41.85 → 39.50 | 43.54 | 38.01 → 34.58 | 41.25 |

种子 42，正中位正向按键的相对骨盆腕位改善、下蹲深度退步、停稳退步、收手退步。低位按钮各方向的相对骨盆腕位改善、下蹲深度改善、停稳改善、收手退步。

种子 43，正中位正向按键的相对骨盆腕位退步、下蹲深度退步、停稳退步、收手改善。低位按钮各方向的相对骨盆腕位退步、下蹲深度改善、停稳退步、收手退步。

种子 42 新增早停片段 low_lever_switch_under_back_001__A487。初始权重自然执行 170 步，候选在第 124 步触发 anchor_pos。

逐段文件含全程与共同区间、参考腕轨迹路程、伸手和收手幅度、两份权重的实测值、差值及终止标志。[种子 42 全部逐段与原始录制](<pairs-test-buttons-iter-008191-42.json>) · [种子 43 全部逐段与原始录制](<pairs-test-buttons-iter-008191-43.json>)

## 独立长走、旧动作与 A022

| 种子 | 权重轮 | 自然完成 | 骨盆三维均差 cm | 水平均差 cm | 终点水平差 cm | 脚踝角加速度 | 参考角加速度 | 急变邻近落脚 % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 初始 | 26/27 | 108.35 | 108.31 | 167.25 | 151.54 | 59.59 | 63.29 |
| 42 | 候选 | 27/27 | 79.79 | 79.74 | 124.10 | 123.40 | 59.60 | 51.28 |
| 43 | 初始 | 26/27 | 96.46 | 96.42 | 150.75 | 117.70 | 59.81 | 66.01 |
| 43 | 候选 | 26/27 | 83.85 | 83.78 | 147.50 | 95.86 | 59.73 | 53.59 |

[独立长走逐段，种子 42](<pairs-test-walk-42.json>) · [独立长走逐段，种子 43](<pairs-test-walk-43.json>)

| 种子 | 长走完成 / 27 | 误差内完成 / 27 | 绝对要求 | 与 P5 双方完成 | 来源组数 | P5 完成而候选早停 | 水平改善 cm | 关节均差增加 rad | 成对要求 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 27 | 1 | 未达 | 22 | 8 | 0 | 277.57 | -0.087 | 通过 |
| 43 | 26 | 1 | 未达 | 24 | 8 | 1 | 266.15 | -0.083 | 未达 |

长走每种子要求自然完成及误差内完成均至少 90%。误差内完成同时要求骨盆均差 ≤25 cm、关节均差 ≤0.35 rad。与现有部署 P5 配对时，完成数损失上限为零，双方自然完成至少 6 对且涉及至少 3 个来源组。平均水平误差改善在种子 42 要求 ≥2 cm，在种子 43 要求 ≥0 cm，关节均差增加要求 ≤0.05 rad。

| 种子 | 旧训练完成 | 旧验证完成 | 首走骨盆 cm | 首走关节 rad | 旧项 | A022 步数 | A022 终止 | 骨盆 cm | 关节 rad | A022 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 37/37 | 11/11 | 19.14 | 0.097 | 通过 | 1032 | motion_end | 25.39 | 0.087 | 未达 |
| 43 | 37/37 | 11/11 | 32.08 | 0.093 | 未达 | 1032 | motion_end | 39.11 | 0.083 | 未达 |

旧动作沿用训练 ≥30/37、验证 ≥8/11、首走自然完成且骨盆均差 ≤20 cm、关节均差 ≤0.35 rad。A022 名义条件要求自然完成且骨盆均差 ≤25 cm、关节均差 ≤0.35 rad。种子 43 同时列出按相同界限的结果。

| 种子 | A022 踝侧 | 角加速度第 95 百分位 | 参考第 95 百分位 | 实测 / 参考 | 急变邻近落脚比例 | 落脚次数 |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | 左 | 135.67 | 52.44 | 2.59 | 0.63 | 19 |
| 42 | 右 | 76.79 | 46.93 | 1.64 | 0.39 | 17 |
| 43 | 左 | 68.91 | 52.44 | 1.31 | 0.29 | 7 |
| 43 | 右 | 55.22 | 46.93 | 1.18 | 0.41 | 9 |

种子 42，未达项目为长走误差内完成 1/27，要求至少 25/27、A022 同一误差界限。

种子 43，未达项目为长走误差内完成 1/27，要求至少 25/27、与 P5 配对的完成数损失、旧 48 段要求、A022 同一误差界限。

[旧项逐段 42](<eval/exact-old-42/B-iter-008191/report.json>) · [A022 42](<eval/video-a022/B-iter-008191/report.json>) · [旧项逐段 43](<eval/exact-old-43/B-iter-008191/report.json>) · [A022 43](<eval/exact-a022-43/B-iter-008191/report.json>)

### 第 4096 轮训练参考录像

| 录像 | 采集者 | 控制步 | 终止 | 编码帧数 | 视频秒数 | 元数据 |
| --- | --- | --- | --- | --- | --- | --- |
| [高位](<videos/iter-004096/high_button_under_push_001__A486.mp4>) | A486 | 111 | motion_end | 57 | 2.28 | [运行记录](<videos/iter-004096/high_button_under_push_001__A486.json>) |
| [低位](<videos/iter-004096/low_button_under_push_001__A486.mp4>) | A486 | 213 | motion_end | 108 | 4.32 | [运行记录](<videos/iter-004096/low_button_under_push_001__A486.json>) |
| [正中位](<videos/iter-004096/mid_button_push_002__A486.mp4>) | A486 | 300 | motion_end | 151 | 6.04 | [运行记录](<videos/iter-004096/mid_button_push_002__A486.json>) |
| [走停按键](<videos/iter-004096/street_waiting_at_crossroad_button_press_sequence_002__A423.mp4>) | A423 | 788 | motion_end | 395 | 15.80 | [运行记录](<videos/iter-004096/street_waiting_at_crossroad_button_press_sequence_002__A423.json>) |

### 第 8191 轮训练参考录像

| 录像 | 采集者 | 控制步 | 终止 | 编码帧数 | 视频秒数 | 元数据 |
| --- | --- | --- | --- | --- | --- | --- |
| [高位](<videos/iter-008191/high_button_under_push_001__A486.mp4>) | A486 | 111 | motion_end | 57 | 2.28 | [运行记录](<videos/iter-008191/high_button_under_push_001__A486.json>) |
| [低位](<videos/iter-008191/low_button_under_push_001__A486.mp4>) | A486 | 213 | motion_end | 108 | 4.32 | [运行记录](<videos/iter-008191/low_button_under_push_001__A486.json>) |
| [正中位](<videos/iter-008191/mid_button_push_002__A486.mp4>) | A486 | 300 | motion_end | 151 | 6.04 | [运行记录](<videos/iter-008191/mid_button_push_002__A486.json>) |
| [走停按键](<videos/iter-008191/street_waiting_at_crossroad_button_press_sequence_002__A423.mp4>) | A423 | 788 | motion_end | 395 | 15.80 | [运行记录](<videos/iter-008191/street_waiting_at_crossroad_button_press_sequence_002__A423.json>) |

## 初始权重的重复测量

第 43455 轮初始权重在本轮重新执行。表中顺序为上一轮 → 本轮，两次的参考、时限、种子、物理步、控制步、参考首帧、机器人文件和已记录的启动物理上下文一致。各项误差按段等权。两次长走调参中各有 20 段自然完成，两个种子在误差内完成段数均由 1 变为 0。重复测量差异的具体原因尚未确定。候选排序和本轮逐段对照均使用本轮实测。

上一轮唯一落在长走调参误差范围的 A120 inj_torso_walk_180_R_002，两个种子均执行 1,026 步。其骨盆均差在种子 42 由 13.237 增至 25.448 cm，在种子 43 由 21.125 增至 27.923 cm。两次执行的初始姿态、首动作、首个关节目标和参考帧一致。首控制步积分后广义坐标最大差分别为 2.98×10⁻⁸ 和 1.49×10⁻⁸，动作首次出现差异为第 6 步和第 3 步。

| 动作 | 种子 | 段数 | 自然完成 | 长走误差内完成 | 指标 | 上一轮 → 本轮 | 原始报告 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 调参长走 | 42 | 20 | 20 → 20 | 1 → 0 | 骨盆三维均差 cm | 116.281 → 115.039 | [上一轮](<../bones-full-20261126-fs3-frame-v1/eval-tuning/tuning-42/formal-iter-043455/report.json>) · [本轮](<eval/tuning-42/formal-iter-043455/report.json>) |
| 调参长走 | 43 | 20 | 20 → 20 | 1 → 0 | 骨盆三维均差 cm | 114.716 → 115.176 | [上一轮](<../bones-full-20261126-fs3-frame-v1/eval-tuning/tuning-43/formal-iter-043455/report.json>) · [本轮](<eval/tuning-43/formal-iter-043455/report.json>) |
| 独立长走 | 42 | 27 | 25 → 26 | 2 → 3 | 骨盆三维均差 cm | 103.323 → 108.350 | [上一轮](<../bones-full-20261126-fs3-frame-v1/eval-test/test-42/formal-iter-043455/report.json>) · [本轮](<eval/test-42/formal-iter-043455/report.json>) |
| 独立长走 | 43 | 27 | 25 → 26 | 1 → 0 | 骨盆三维均差 cm | 89.285 → 96.457 | [上一轮](<../bones-full-20261126-fs3-frame-v1/eval-test/test-43/formal-iter-043455/report.json>) · [本轮](<eval/test-43/formal-iter-043455/report.json>) |
| 独立按键 | 42 | 172 | 172 → 172 | — | 相对骨盆腕位 cm | 4.897 → 4.896 | [上一轮](<../bones-full-20261126-fs3-frame-v1/eval-buttons/test-buttons-42/formal-iter-043455/report.json>) · [本轮](<eval/test-buttons-42/formal-iter-043455/report.json>) |
| 独立按键 | 43 | 172 | 172 → 172 | — | 相对骨盆腕位 cm | 4.849 → 4.850 | [上一轮](<../bones-full-20261126-fs3-frame-v1/eval-buttons/test-buttons-43/formal-iter-043455/report.json>) · [本轮](<eval/test-buttons-43/formal-iter-043455/report.json>) |

## 新进程固定输入复验

保存进程 516867，重载进程 579162。权重与归一化重载后，回放含 0 个转移，三组优化器初始计数分别为 0/0/0。[重载原始记录](<reload-B/reload.json>)

| 输出 | 形状 | 最大绝对差 |
| --- | --- | --- |
| actor | 2 × 29 | 0 |
| world_model_next_aux | 2 × 7 | 0 |
| world_model_next_state | 2 × 68 | 2.9802322e-08 |
| critic | 2 × 1 | 0 |

## 实际命令与退出状态

在工程根目录设置如下环境。下列准备文件保存了手册对应的实际执行内容。脚本按轮数启动训练和单环境录像，并在登记候选后启动独立测试。

```sh
cd /home/jeir/cyw/SuperMimic_ws/G1_work
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export RUN="/home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1"
P="$PWD/.venv/Supermimic/bin/python"
"$P" -B "$RUN/prepare_lists.py"
"$P" -B -m data_tools.fs2_motions pack "$RUN/data/B"
"$P" -B "$RUN/prepare_short.py"
"$P" -B "$RUN/verify_splits.py"
```

[自动运行脚本](<run_b.py>) · [逐段分析与候选选择](<results_b.py>) · [报告脚本](<build_report.py>)

<details><summary>训练、录像、评测和重载进程的实际命令</summary>

**a022-42**，退出码 0

```sh
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -B -u -m evaluation.fs3_evaluate /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/eval/a022-42 a022 42 --cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-full-20261126-fs3-frame-v1/formal/checkpoints/iter-043455 /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-004096 /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-008191
```

**a022-43**，退出码 0

```sh
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -B -u -m evaluation.fs3_evaluate /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/eval/a022-43 a022 43 --cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-full-20261126-fs3-frame-v1/formal/checkpoints/iter-043455 /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-004096 /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-008191
```

**exact-a022-43**，退出码 0

```sh
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -B -u -m evaluation.fs3_evaluate /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/eval/exact-a022-43 a022 43 --cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-008191
```

**exact-old-42**，退出码 0

```sh
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -B -u -m evaluation.fs3_evaluate /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/eval/exact-old-42 old 42 --cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/cache --serial /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-008191
```

**exact-old-43**，退出码 0

```sh
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -B -u -m evaluation.fs3_evaluate /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/eval/exact-old-43 old 43 --cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/cache --serial /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-008191
```

**old-42**，退出码 0

```sh
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -B -u -m evaluation.fs3_evaluate /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/eval/old-42 old 42 --cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-full-20261126-fs3-frame-v1/formal/checkpoints/iter-043455 /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-004096 /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-008191
```

**old-43**，退出码 0

```sh
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -B -u -m evaluation.fs3_evaluate /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/eval/old-43 old 43 --cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-full-20261126-fs3-frame-v1/formal/checkpoints/iter-043455 /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-004096 /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-008191
```

**reload-B**，退出码 0

```sh
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -B -u -m training.fs2_capacity reload /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/reload-B --initialize-from /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-008191 --cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/cache
```

**test-42**，退出码 0

```sh
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -B -u -m evaluation.fs3_evaluate /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/eval/test-42 test 42 --cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-full-20261126-fs3-frame-v1/formal/checkpoints/iter-043455 /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-008191
```

**test-43**，退出码 0

```sh
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -B -u -m evaluation.fs3_evaluate /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/eval/test-43 test 43 --cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-full-20261126-fs3-frame-v1/formal/checkpoints/iter-043455 /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-008191
```

**test-buttons-42**，退出码 0

```sh
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -B -u -m evaluation.fs3_evaluate /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/eval/test-buttons-42 test-buttons 42 --cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-full-20261126-fs3-frame-v1/formal/checkpoints/iter-043455 /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-008191
```

**test-buttons-43**，退出码 0

```sh
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -B -u -m evaluation.fs3_evaluate /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/eval/test-buttons-43 test-buttons 43 --cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-full-20261126-fs3-frame-v1/formal/checkpoints/iter-043455 /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-008191
```

**train-B-check**，退出码 0

```sh
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -B -u -m training.fs2_capacity run /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B-check --dataset /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/data/B-check --initialize-from /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-full-20261126-fs3-frame-v1/formal/checkpoints/iter-043455 --cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/cache --live-video-path /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/videos/short-env-0.mp4
```

**train-B**，退出码 0

```sh
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -B -u -m training.fs2_capacity run /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B --dataset /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/data/B --initialize-from /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-full-20261126-fs3-frame-v1/formal/checkpoints/iter-043455 --cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/cache
```

**tuning-42**，退出码 0

```sh
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -B -u -m evaluation.fs3_evaluate /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/eval/tuning-42 tuning 42 --cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-full-20261126-fs3-frame-v1/formal/checkpoints/iter-043455 /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-004096 /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-008191
```

**tuning-43**，退出码 0

```sh
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -B -u -m evaluation.fs3_evaluate /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/eval/tuning-43 tuning 43 --cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-full-20261126-fs3-frame-v1/formal/checkpoints/iter-043455 /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-004096 /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-008191
```

**tuning-buttons-42**，退出码 0

```sh
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -B -u -m evaluation.fs3_evaluate /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/eval/tuning-buttons-42 tuning-buttons 42 --cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/cache --button-index /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/tuning-buttons.jsonl /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-full-20261126-fs3-frame-v1/formal/checkpoints/iter-043455 /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-004096 /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-008191
```

**tuning-buttons-43**，退出码 0

```sh
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -B -u -m evaluation.fs3_evaluate /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/eval/tuning-buttons-43 tuning-buttons 43 --cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/cache --button-index /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/tuning-buttons.jsonl /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-full-20261126-fs3-frame-v1/formal/checkpoints/iter-043455 /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-004096 /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-008191
```

**video-a022**，退出码 0

```sh
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -B -u -m evaluation.fs3_evaluate /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/eval/video-a022 a022 42 --cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/cache --live-video-dir /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/videos/a022 /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-008191
```

**video-independent-buttons**，退出码 0

```sh
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -B -u -m evaluation.fs3_evaluate /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/eval/video-independent-buttons button-video 42 --cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/cache --episodes /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/video-independent-episodes.json --live-video-dir /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/videos/independent-buttons /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-008191
```

**video-iter-004096**，退出码 0

```sh
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -B -u -m evaluation.fs3_evaluate /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/eval/video-iter-004096 button-video 42 --cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/cache --episodes /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/video-training-episodes.json --live-video-dir /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/videos/iter-004096 /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-004096
```

**video-iter-008191**，退出码 0

```sh
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python -B -u -m evaluation.fs3_evaluate /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/eval/video-iter-008191 button-video 42 --cache /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/cache --episodes /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/video-training-episodes.json --live-video-dir /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/videos/iter-008191 /home/jeir/cyw/SuperMimic_ws/G1_work/runs/bones-buttons-b-20261126-v1/B/checkpoints/iter-008191
```

</details>
