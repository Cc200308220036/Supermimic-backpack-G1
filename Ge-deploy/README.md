# SuperMimic Unitree G1 (29-DoF) Python 真机部署手册

本目录提供一套不依赖 MuJoCo / PyTorch 的纯 Python (`unitree_sdk2_python` + `onnxruntime` + `numpy`) 真机部署工具链，直接复用 `export_motion.py` 导出的部署包（`deploy_config.json` + `policy_motion.onnx` + `motions/*.npz`）。

## 文件结构

* `policy_engine.py`：纯 NumPy + ONNX Runtime 推理引擎（10 帧 time-major 历史滑窗、未来 10 帧 Goal 构造、初始 Yaw 朝向对齐、SDK2 29-DoF 关节映射）。
* `remote_controller.py`：Unitree 遥控器 `wireless_remote` 40 字节解析与上升沿/组合键检测。
* `dds_bridge.py`：基于 `unitree_sdk2_python` (`unitree_hg`) 的 `rt/lowstate` 订阅、`rt/lowcmd` 高频发布线程（200 Hz）、CRC 校验及 `MotionSwitcherClient` 释放高层运控。
* `deploy_real_g1.py`：真机与 `unitree_mujoco` 统一入口（带 FSM 安全状态机、倾角/看门狗熔断、只读自检 `--dry-run` 与 `.npz` 飞行黑匣子日志）。
* `verify_parity.py`：离线数值一致性校验脚本（不依赖 SDK2 / MuJoCo，对比 `parity/actor_io.npz` 验证误差 `< 5e-5`）。

---

## 1. 在部署机（G1 板载 PC2 / Ubuntu 主机）安装环境

建议使用 **G1 板载 PC2（Jetson Orin）** 运行，或用千兆网线直连 G1（禁用 Wi-Fi 跑底层控制）。

```bash
# 1. 创建 Python 3.10+ 环境并安装核心推理依赖
pip install "numpy>=1.24" "onnxruntime>=1.18"

# 2. 安装 CycloneDDS 与 unitree_sdk2_python（按宇树官方 README）
git clone https://github.com/eclipse-cyclonedds/cyclonedds -b releases/0.10.x
cd cyclonedds && mkdir build install && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=../install
cmake --build . --target install
export CYCLONEDDS_HOME="$(pwd)/../install"

git clone https://github.com/unitreerobotics/unitree_sdk2_python.git
cd unitree_sdk2_python
pip install -e .
```

> **Opset 兼容性提示**：如果你导出的 `policy_motion.onnx` 使用了 `opset_version=18`，请确保 PC2 上 `onnxruntime >= 1.18`；若 PC2 仅能安装旧版 `onnxruntime`，请在导出脚本中把 `opset_version` 改为 `17`。

将整个 `deploy/real_g1/` 目录以及导出的 bundle 目录（例如 `artifacts/p9-mac-handoff-20261125/candidate-p9/`）拷贝到 PC2。

---

## 2. 离线对齐验证（上机前必跑）

在 `G1_work/` 目录下运行，验证本套代码构造的 10 帧历史、640 维 Goal 和 ONNX 推理结果与训练记录一致：

```bash
cd /home/jeir/cyw/SuperMimic_ws/Ge-deploy
python verify_parity.py ../G1_work/artifacts/p9-mac-handoff-20261125/candidate-p9
```

---

## 3. 先在 `unitree_mujoco` 里走通 DDS 协议级 Sim2Sim

1. 启动宇树官方 `unitree_mujoco`（`robot: g1`, `scene: scene_29dof.xml`, `domain_id: 0`）。
2. 在另一终端运行本部署程序（`--sim` 默认绑定回环网卡 `lo` 并启用键盘控制）：

```bash
cd /home/jeir/cyw/SuperMimic_ws/Ge-deploy
python deploy_real_g1.py \
  ../G1_work/artifacts/p9-mac-handoff-20261125/candidate-p9 \
  --sim \
  --keyboard \
  --log-dir logs/sim2sim
```

键盘操作顺序：
* 按 `s`：进入 `MOVE_TO_INIT`（3 秒余弦平滑插值到动作第 0 帧姿态）→ 自动进入 `HOLD_INIT`
* 按 `r`：锁存初始 Yaw、用首帧填满 10 帧历史，切入 `POLICY_RUN`（50 Hz 跑 ONNX）
* 按 `d`：随时急停切入 `DAMPING` 软阻尼
* 按 `q` 或 `Ctrl+C`：切入阻尼并保存黑匣子日志退出

---

## 4. 真机 Unitree G1 上机 SOP（严格按顺序）

### 前置安全检查
* 机器人**必须挂在保护吊架/龙门架上**，初次测试脚离地 10~20 cm。
* 确认网卡名称（`ip a`，如 PC2 通常为 `eth0`，外接笔记本为 `enp3s0` 等，需与 G1 同网段 `192.168.123.x`）。
* 遥控器拿在手边，随时准备触发急停。

### Step 1：只读传感器校验（绝不发控制指令）

```bash
python deploy_real_g1.py \
  ../G1_work/artifacts/p9-mac-handoff-20261125/candidate-p9 \
  --iface eth0 \
  --dry-run
```

核对终端输出：
* `mode_machine > 0`（正常收到 29-DoF 机器型号）
* 竖直悬挂时 `proj_g` 接近 `[0.00, 0.00, -1.00]`，`tilt < 5°`
* 手动轻轻前倾/左倾机器人，确认 `proj_g` 和 `gyro` 方向正确
* 按遥控器 `START / A / B / L2+B`，确认 `btn=[...]` 正常打印

### Step 2：悬空释放运控并测试归位 + 策略推理

```bash
python deploy_real_g1.py \
  ../G1_work/artifacts/p9-mac-handoff-20261125/candidate-p9 \
  --iface eth0 \
  --release-mode \
  --log-dir logs/real_g1
```

> 若 `--release-mode` 提示无法自动释放高层运控，请先用宇树 App / 遥控器手动把 G1 切进调试/阻尼模式，再去掉 `--release-mode` 运行。

遥控器状态机按键：

| 状态 | 遥控器按键 | 键盘按键（若开 `--keyboard`） | 动作说明 |
| :--- | :--- | :--- | :--- |
| `PASSIVE` / `DAMPING` | `START` | `s` | 3 秒余弦平滑归位到 `clip0` 起始姿态（`MOVE_TO_INIT` → `HOLD_INIT`） |
| `HOLD_INIT` | `A` | `r` | 锁存 Yaw 对齐 + 填充 10 帧历史，切入 50 Hz `POLICY_RUN` |
| **任意状态** | `B` / `SELECT` / `L2+B` | `d` | **立即急停切入 `DAMPING`（`kp=0, kd=5.0`）** |

### Step 3：落地站立与动作测试
1. 悬空确认：归位平顺无反向、ONNX 单步推理耗时 `< 5 ms`、急停切阻尼立竿见影。
2. 缓慢放低吊绳让双脚平稳着地（吊绳保持微松防摔保护，不承重）。
3. 先进入 `HOLD_INIT` 确认机器人姿态稳定（`max|q-q_init|` 较小且 `tilt` 稳定），再按 `A` 启动动作跟踪。
4. 每次测试结束后，可用保存的 `logs/real_g1/g1_real_*.npz` 对比实机关节轨迹与仿真参考轨迹，排查延迟或 PD 跟踪误差。
