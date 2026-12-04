# 背包 G1 原生 MuJoCo 速度交互

启动时加载四份权重，依次为原 50,000 轮的 `iter-049999`、航向控制的 `step-010000`、手掌对比实验 `weight-005` 的 `step-001000`，以及慢走补训的 `step-000250`。窗口默认展示慢走补训权重，按 **B** 从头循环切换。画面采用 MuJoCo 原生 OpenGL 渲染及 GLFW 桌面窗口，初始尺寸为 **1920×1080**，启用 4 倍抗锯齿和 4096 像素阴影贴图。

## 当前权重

2026 年 12 月 3 日，用于切换对比的原 50,000 轮检查点信息如下。路径均相对运行目录 `G1_work`。

| 项目 | 已核对的内容 |
|---|---|
| 原检查点 | `runs/bones-seed-backpack-ground-2cm-32000/formal-motion-velocity-50000-retry/checkpoints/iter-049999/` |
| 实际动作网络文件 | 上述目录中的 `actor.pt`，采用 PyTorch 加载 |
| 累计训练轮数 | **50,000 轮**；保存编号从零开始，因此末轮为 `iter-049999` |
| 初始化来源 | `runs/bones-seed-backpack-ground-2cm-32000/formal/checkpoints/iter-031999/`，已完成 32,000 轮的参考动作模型 |
| 接续训练 | 在 32,000 轮权重上新增 **18,000 轮**；接续时重新建立优化器状态和回放数据 |
| 网络组成 | 参考动作编码器与速度编码器共享关节动作解码器；交互入口调用速度编码器，输入机身坐标下的前进、侧移和转向目标 |
| 训练样本分配 | `motion=0.5`、`velocity=0.5`；速度目标取自参考动作片段内的 9 帧平均，两分支采用参考动作跟踪奖励 |
| 参考动作数据 | BONES-SEED 筛选后 **129,296 段、47,281,706 帧、50 赫兹**；筛选条件为整段移出背包碰撞盒穿地超过 2 厘米的动作 |
| 机器人与控制 | 29 关节背包 G1；10 帧本体观测历史，每帧 93 维；每 20 毫秒输出一次 29 维关节动作 |
| 初始站姿 | `runs/bones-seed-backpack-ground-2cm-32000/evaluation/static-hold/reference.npz` 的首帧 |

轮数、初始化来源、网络配置与数据规模来自检查点的 `configuration.json`，并与训练目录的 `initial-state.json`、`summary.json` 核对。51,000 轮走停实验和 80,000 轮训练计划另见[速度控制训练记录](G1_BACKPACK_SUPERMIMIC_VELOCITY_TRAINING.md)。

Git 仓库收录交互代码、测试及权重说明。权重二进制、参考数据和原始验证产物由现有忽略规则保留在本地运行目录。本机默认运行目录为 `/home/jeir/cyw/SuperMimic_ws/G1_work`。加载检查点时会读取 `actor.pt`、`configuration.json`、`fixed_io.pt` 和 `files.json`，并核对 `critic.pt`、`world_model.pt` 等配套文件的大小，因此运行环境应保留完整检查点目录及上述初始站姿文件。

航向控制、手掌对比和慢走补训权重依次位于以下目录。

```text
runs/bones-seed-backpack-ground-2cm-32000/official-velocity-from-080000-proprio10/navigation-heading-10000/logs/SuperMimic-GenCoord-G1/2026-12-03_10-05-30/checkpoints/step-010000
runs/velocity-expanded-training-design/palm-comparison/weight-005/logs/SuperMimic-GenCoord-G1/2026-12-03_20-53-09/checkpoints/step-001000
runs/velocity-expanded-training-design/slow-walk-finetune/logs/SuperMimic-GenCoord-G1/2026-12-04_09-36-08/checkpoints/step-000250
```

`step-001000` 的 `metadata.json` 记录了起点 `navigation-mixed-50000` 的 `step-040000`。`initial_step=195000`，`continuation_steps=1000`，累计训练 196,000 轮。

三份追加的权重均通过 `metadata.json` 和 `actor.pt` 加载。其速度编码器同时读取三维指令和归一化后的 10 帧本体历史，前进与侧移采用水平朝向坐标，转向采用世界竖轴角速度。显示数值和方向箭头随当前权重使用相应坐标。所有权重共用同一机器人场景和初始站姿。

每次切换将速度目标、平滑指令、物理状态和历史观测一同复位，然后从零速开始。左上角显示当前权重编号及检查点名称。按住 B 只切换一次，松开再按进入下一份。

## 启动

在项目工作区的桌面终端执行：

```bash
./G1_work/deploy/play_velocity.sh
```

原项目目录下也可直接执行：

```bash
cd /home/jeir/cyw/SuperMimic_ws/G1_work
./deploy/play_velocity.sh
```

启动脚本从当前工作区加载代码，默认使用 `/home/jeir/cyw/SuperMimic_ws/G1_work` 中已有的 `Supermimic` 环境、上述权重和静止参考。`G1_RUNTIME_ROOT` 可指定这些运行文件所在的 G1_work 目录。

终端缺少显示变量时，脚本从当前用户的 systemd 会话读取桌面显示地址与认证文件。窗口显示在运行机器已登录的桌面上。终端已有 `DISPLAY` 或 `WAYLAND_DISPLAY` 时沿用原设置。

持续加入对比的权重，在 `deploy/play_velocity.sh` 最后一条 `--compare-checkpoint` 后追加同格式的一行。临时对比可运行 `./deploy/play_velocity.sh --compare-checkpoint <检查点目录>`。两种方式均会保留已有权重，并在启动时选中最后追加的一份。

`--reference` 可指定初始站姿文件，默认查找原权重所在训练目录的 `evaluation/static-hold/reference.npz`。动作计算默认采用 `cuda:0`。原权重加载时核对固定输入输出，新权重按保存的网络结构严格加载参数。

## 操作

先点击窗口，再使用以下按键。速度与方向按键每次调整 0.1，按住时随键盘重复事件连续调整，松开后保持目标值。

| 按键 | 功能 |
|---|---|
| W / S | 前进目标增加／减少 0.1 米/秒，范围 0～2 米/秒 |
| A / D | 左转／右转目标增加，范围 ±1 弧度/秒 |
| Q / E | 左侧移／右侧移目标增加，范围 ±0.5 米/秒 |
| Z | 侧移和转向目标归零，保留前进目标 |
| 空格 | 三维速度目标归零，观察减速及停稳 |
| P | 暂停／继续，暂停期间保持物理状态和观测历史 |
| B | 按列表顺序切换到下一份权重，并回到零速初始站姿 |
| R | 回到初始站姿，速度指令与历史观测一同复位 |
| C | 切换跟随视角和固定侧视角 |
| F11 | 全屏／窗口 |
| Esc | 退出 |
| 鼠标左键拖动、滚轮 | 旋转、缩放视角 |
| 鼠标右键拖动 | 平移观察位置，并切换为固定视角 |

窗口失去焦点时，目标速度自动归零。骨盆高度低于 0.48 米或躯干倾角超过 45° 时自动暂停，按 R 重新开始。

原权重的目标速度使用机身坐标，两份追加权重使用水平朝向坐标；正向均为前进、左侧移和左转。水平合速度上限为 2 米/秒。线速度按每秒最多变化 1 米/秒平滑调整，转向角速度按每秒最多变化 1.5 弧度/秒调整。物理步为 5 毫秒，每 4 步更新一次关节动作，保留 10 帧本体观测。

左上角显示目标值、平滑后实际送入网络的指令、实测值、仿真时间与实时倍率。蓝色地面箭头表示目标水平速度，橙色表示实际水平速度。实时倍率接近 1 表示仿真时间与真实时间同步。

## 原 5 万轮验证

2026 年 12 月 3 日，使用同一初始站姿、相同背包模型及 5 万轮权重完成 9 组原生仿真。每组先站立 2 秒，再给出速度目标 6 秒，随后目标归零并继续运行 4 秒。下表为仿真第 5～8 秒的平均实测前进速度。

| 目标前进速度（米/秒） | 平均实测前进速度（米/秒） |
|---:|---:|
| 0.5 | 0.337 |
| 1.0 | 0.940 |
| 1.5 | 1.374 |
| 2.0 | 1.507 |

9 组均完成 12 秒，包含零速、四个前进档、左右转向及左右侧移。2 米/秒目标下，平均横向速度为 −0.398 米/秒，平均转向角速度为 0.202 弧度/秒。当前交互指令已覆盖 0～2 米/秒；原 5 万轮权重在最高档存在速度不足和方向偏移。左右侧移响应也有差异：±0.2 米/秒目标下，平均侧向速度分别为 0.194、−0.038 米/秒。

6 项交互控制测试及 4 项已有走停测试通过，检查了速度范围、平滑减速、暂停、复位和异常动作处理。真实窗口检查确认 1920×1080 画面及暂停、复位、视角、焦点、全屏切换，并通过窗口按键事件验证 W、S 和空格。

提交前复查再次通过上述 10 项测试，并使用当前工作区代码加载本页登记的检查点。参考动作与速度两个分支的固定批次输出最大绝对误差均为 0；重复 1 米/秒目标下的 12 秒走停仿真，保持段平均实测前进速度为 0.940 米/秒，全程完成。

原始记录保存在执行验证的本地工作区 `G1_work/runs/velocity-interactive-50000/`：`validation.json` 为原生仿真结果，`window-check.json` 为窗口检查结果，`native-window.png` 为 1920×1080 窗口截图。

## 历史验证（iter-049999 与 step-010000）

新增切换、坐标转换、历史编码器及鼠标相机检查后，13 项交互与模型测试、4 项已有走停测试通过。新权重在四组三维指令及真实初始观测下，与训练端模型实现的输出最大绝对差为 0；原权重的固定输入输出检查也通过。

按新权重、原权重、新权重的顺序，各运行一场 12 秒的 0.3 米/秒走停，三场均完成。两次新权重的保持段平均前进速度均为 0.317 米/秒，原权重为 0.223 米/秒。每次切换均核对物理时间、目标速度、平滑指令和历史观测复位。

1920×1080 原生窗口中，通过两次 B 键事件完成新旧往返切换，并确认按键重复事件保持当前选择。原始记录位于本地工作区 `G1_work/runs/velocity-weight-switch/` 下的 `validation.json`、`window-check.json` 和 `new-weight-window.png`。

[交互控制实现](../deploy/native_velocity.py) · [窗口实现](../deploy/play_velocity.py)

复查控制测试：

```bash
PYTHONPATH="$PWD/G1_work:$PWD/supermimic-main/src:$PWD/mjlab_research/src" \
/home/jeir/cyw/SuperMimic_ws/G1_work/.venv/Supermimic/bin/python \
  -m unittest discover -s G1_work/tests -p 'test_native_velocity.py' -v
```
