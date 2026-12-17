# G1 高位按键胸口相机只读视觉定位（`Harness-button-high-chest`）

真机目录：`/home/jeir/chenyiwei/Supermimic_ws/Harness-button-high-chest`

本目录**只读调用** `~/src/agent-harness`（绝不修改 `agent-harness` 内任何文件），复用其 **SAM 3**、`BridgeSession`、`CameraReceiver`、`localize_point` 与 `g1-bp` Pinocchio URDF，结合已标定的胸口相机外参 `chest_extrinsics.json`（`torso_link -> chest_link`: `xyz=[0.1025, 0.0294, 0.2856] m`, `rpy=[+0.02°, -36.85°, -1.13°]`），实现高位按键的只读 3D 骨盆系定位实测。

> **当前范围**：仅包含**只读视觉定位与精度核验**（不发布任何电机指令、不接管运控、暂不含右臂轨迹规划）。

---

## 一、快速启动（在 Thor 终端执行）

### 1. 实时浏览器可视化定位（推荐，便于现场调提示词与核验坐标）
```bash
cd /home/jeir/chenyiwei/Supermimic_ws/Harness-button-high-chest
bash run_high_vision.sh live --query "blue button"
```
启动后在同局域网任意浏览器打开：**`http://192.168.123.88:8099`**
- 画面实时叠加 SAM 3 分割掩码、检测框、置信度、深度采样十字准星，以及水平骨盆系坐标 `H(X, Y, Z)`；
- 右侧支持**在线切换 SAM 3 提示词**（无需重启模型）、查看最近 10 帧坐标抖动标准差、保存实测快照至 `runs/`，以及一键与右手中指尖 FK 比对实测定位偏差。

### 2. 单帧命令行只读输出 JSON
```bash
cd /home/jeir/chenyiwei/Supermimic_ws/Harness-button-high-chest
bash run_high_vision.sh once --query "blue button" --save
```
- 最多观察 3 帧，输出单帧完整 JSON（含 `camera_optical_xyz`、`pelvis_body_xyz`、`pelvis_horiz_m`、`valid_sample_count`、`depth_std_m` 等）；
- 加 `--save` 时同步在 `runs/once-<时间戳>/` 保存原图 `frame.jpg`、标注图 `annotated.jpg` 与 `result.json`。

### 3. 可选偏置补偿参数
若现场复核发现存在固定常数偏差，可加 `--offset-mm DX DY DZ` 在水平骨盆系做毫米级微调（例如 `--offset-mm 0 0 -5`）。

---

## 二、目录结构

| 文件 | 说明 |
| --- | --- |
| `chest_extrinsics.json` | 2026-12-15 双相机白板标定产出的胸口相机外参（`chest=0.488px, head=0.447px`） |
| `chest_camera.py` | 只读读取 PC2 `:60000` 的 `chest_camera`（`55558/55568`）配置，无需改动 `agent-harness` |
| `chest_pelvis.py` | 基于 `agent-harness` Pinocchio `g1-bp` URDF + `rt/lowstate` 腰部角与骨盆 IMU 计算水平骨盆系坐标 |
| `detect_high_button.py` | SAM 3 识别 + `localize_point` 深度定位 + 实时 Web 预览与单帧 CLI 入口 |
| `run_high_vision.sh` | 一键启动脚本（自动使用 `agent-harness/.pixi/envs/backpack/bin/python` 与本目录独立 `.cache`） |
