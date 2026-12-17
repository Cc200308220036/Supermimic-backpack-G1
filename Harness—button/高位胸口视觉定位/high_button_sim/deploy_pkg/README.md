# G1 高位按键胸口视觉闭环动作开发（`Harness-button-high-chest`）

真机目录：`/home/jeir/chenyiwei/Supermimic_ws/Harness-button-high-chest`

本目录**只读调用** `~/src/agent-harness`（绝不修改 `agent-harness` 及其他中位目录内任何文件），将已标定的胸口相机（`chest_camera`，`55558/55568`）SAM 3 视觉定位与高位 `high_button_push_001__A480` + `ReferencePush` 全身软 PD 闭环控制自包含整合：

- **全程保持 SuperMimic 训练软 PD**（`match_right_arm_gains=True`，右臂 7 轴严格对齐左臂 `14.251/0.907`、`16.778/1.068`）；
- **统一末端 TCP 为 `right_middle_fingertip`**（`[0.170361, 0.044906, 0.006765] m`，按压法向行程 `+20 mm`）；
- **站稳抬手前由胸口相机锁定 3D 键面坐标**，抬手与前推阶段切为运动学指尖闭环，避免抬臂遮挡视野；
- **默认采用仿真验证最优的 `Scheme B-Ret100` 分阶段重力前馈**：抬手/前推段由全身 RL 策略主导（`--approach-gravity-scale 0.0`，不与策略内建重力补偿重复叠加），水平撤离段平滑切入 **100% 实时 7 轴重力前馈 `tau_g(q, R)`**（`--retreat-gravity-scale 1.0`），兼顾前推精度与高位撤离防下坠；支持随时通过 `--retreat-gravity-scale 0.0` 退回纯 `Scheme A` 对照。

---

## 一、保留原有只读胸口视觉定位入口（零破坏）

```bash
cd /home/jeir/chenyiwei/Supermimic_ws/Harness-button-high-chest

# 1. 实时浏览器可视化定位（http://192.168.123.88:8099）
bash run_high_vision.sh live --query "blue button"

# 2. 单帧只读输出 JSON（--save 同步保存图像与结果至 runs/）
bash run_high_vision.sh once --query "blue button" --save
```

---

## 二、真机高位按键渐进测试流程（`run_high_button.sh`）

> **推荐高位有效站位（锚定水平骨盆系 `H`）**：
> - 前向距离 **`X_H ∈ [0.42, 0.47] m`**（最佳甜区 **`0.43–0.45 m`**，注意比纯视觉远距测距时站近约 12–15 cm）
> - 横向偏移 **`Y_H ∈ [-0.10, +0.06] m`**（右肩正前 `-0.04 ~ -0.07 m` 最优）
> - 离地高度 **`Z_gnd ∈ [1.27, 1.37] m`**（对应 `R1+Y` 站稳骨盆高 `~0.79 m` 时 `Z_H ∈ [+0.48, +0.58] m`）

### 步骤 0：官方锁定站立下的实时调度只读预检（不下发电机指令）
让 G1 上吊架并进入**官方锁定站立**后执行：
```bash
cd /home/jeir/chenyiwei/Supermimic_ws/Harness-button-high-chest
bash run_high_button.sh high-live --realtime-preflight
```
核对输出：
- `motion_replay.passed: true`，`command_compute_ms_p50_p99_max` 均 `< 10 ms`，`max_soft_limit_violation_rad: 0.0`；
- `robot_preflight_ready: true`（`shadow.json` 通过，无 `fsm` 异常与切帧超速）。

### 步骤 1：吊架空推测试（面前清空，不摆按键）
```bash
cd /home/jeir/chenyiwei/Supermimic_ws/Harness-button-high-chest
bash run_high_button.sh high-live --execute --stop-force-n 12
```
遥控接管流程：
1. 预检与胸口 SAM 3 预热完成后，按遥控器启动接管（`F1+Y` → 吊起离地 `R1+上` → 落地接地 `R1+A` → 卸载吊带独立站稳 `R1+Y`，等待站稳 3 秒）；
2. 在终端手动输入一个基准高位空推坐标（锚定水平骨盆系）：
   ```text
   0.44 -0.04 0.52
   ```
   确认终端显示规划成功（`press_err < 1 mm`、`lift_clr > 110 mm`）并已装填；
3. 按住 **`R1 + X`** 半秒启动空推；
4. 核对：抬手平稳无抖动、无高位下坠、空中无误触发 12 N 收手、超时平稳撤离并站稳 3 秒不迈步。

### 步骤 2：硬板/纸板挡手验证反力收手（仍挂吊架保护）
保持同一次会话（站稳后输入 `same` 复测同一坐标）或重跑步骤 1 命令：
1. 站稳装填 `0.44 -0.04 0.52` 后，按住 `R1 + X` 启动；
2. 待手臂完成对准并进入前推后，在手前方轻持硬纸板/泡沫板稳住挡住中指指尖；
3. 核对：触板低速补进后可靠触发 **12 N 反力收手**，触发当拍即平滑卸力（无前冲撞击），水平后撤保持高度不塌臂，退至净距 `≥ 85 mm` 后平滑落臂站稳；
4. 查看对应 `runs/high-remote-*/` 下的 `arm_torque.jsonl` 与 `summary.json`，核对 `return_reason: "达到反力设定值"`、`trigger_force_n` 与空推背景力水平。

### 步骤 3：胸口视觉闭环正式高位实按键（吊架虚挂保护）
1. 先用 `bash run_high_vision.sh live --query "blue button"` 调整机器人站位，使实测蓝色高位按键落在甜区 **`H(X ∈ 0.43~0.46, Y ∈ -0.08~+0.04, Z ∈ +0.49~+0.57) m`**（注意 `R1+Y` 站稳后骨盆高度约 `0.79 m`，会比锁定站立略高 ~2–3 cm，对应 `Z_H` 会自然略降 2–3 cm），按 `Ctrl+C` 关闭浏览器预览；
2. 启动正式高位视觉闭环按键：
   ```bash
   cd /home/jeir/chenyiwei/Supermimic_ws/Harness-button-high-chest
   bash run_high_button.sh high-live --execute --stop-force-n 12 --query "blue button"
   ```
   - 如需微调视觉毫米级偏置，可附加 `--offset-mm DX DY DZ`；
   - 如需对比纯 `Scheme A`（关闭撤离段 100% 实时重力前馈），可附加 `--retreat-gravity-scale 0.0`；
   - 如现场背景力偏高或按键阻尼偏大，可将 `--stop-force-n` 调至 `14` 或 `15`。
3. 完成 `R1+Y` 站稳 3 秒后，在终端输入 **`v`** 触发胸口相机单帧 SAM 3 识别与高位 A480 轨迹装填，核对终端打印的 `anchor_horiz_xyz` 是否合理（`X ∈ [0.42, 0.48] m`），确认无误后再按住 **`R1 + X`** 半秒执行；
4. 动作收手并站稳 3 秒后，如连续复测可再次输入 `v` 或 `same` 后按 `R1 + X`；结束时先让吊架承托整机，再短按 **`B`** 停发。

---

## 三、目录结构

| 文件 | 说明 |
| --- | --- |
| `chest_extrinsics.json` | 胸口相机标定外参（`torso_link -> chest_link`，`0.488 px / 0.447 px`） |
| `chest_camera.py` / `chest_pelvis.py` | 胸口相机配置读取与 Pinocchio 水平骨盆系运动学转换 |
| `detect_high_button.py` / `run_high_vision.sh` | 原有只读 SAM 3 视觉定位与 Web 预览入口（完整保留） |
| `plan_high_button.py` / `high_vision_worker.py` | 胸口视觉预热子进程与锚定骨盆坐标变换 |
| `high_remote.py` / `run_high_button.sh` | 高位按键离线/实时只读预检与遥控执行主入口 |
| `motion/` | 自包含高位动作与策略资产（`policy_motion.onnx`、`live_limits.a483.json`、`g1_kinematics.xml`、`high_button_push_001__A480.npz`、`button_deployment/high_control.py` 等） |
