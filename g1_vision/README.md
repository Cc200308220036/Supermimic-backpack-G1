# `g1_vision` — Unitree G1 视觉定位模块

独立存放 G1 头部原生摄像头（RealSense D435i）相关的视觉采集、目标定位与坐标转换代码。

## 目录结构

- `camera_client.py`：连接 G1 PC2（`192.168.123.164`）TeleImager ZMQ 服务（`60000` 元数据、`55555` RGB、`55565` 对齐深度）
- `button_detector.py`：基于 HSV 显著性与圆形几何特征检测按键，用腐蚀后深度中位数反投影到相机光学坐标系，并拟合周围平面做自检
- `kinematics.py`：Unitree G1 29-DoF URDF 外参（`camera_optical -> d435_link -> torso_link -> pelvis`）及 `rt/lowstate` 实时腰部关节角读取
- `localize_button.py`：命令行入口与 Python API（`localize_once`）
- `run_on_g1.sh`：真机 Thor（`192.168.123.88`）一键启动脚本（自动选用已包含 `zmq + cv2 + numpy + unitree_sdk2py` 的 `unitree-lerobot` 环境）

## 坐标系约定

- **相机光学坐标系 (`camera_optical`)**：`+X` 向右、`+Y` 向下、`+Z` 沿光轴向前
- **骨盆坐标系 (`pelvis`)**：`+X` 向前、`+Y` 向左、`+Z` 向上（与 `checkpoint_test/motion_sequence.py --target X Y Z` 一致）

## 在真机 G1（`192.168.123.88`）上运行

```bash
cd /home/jeir/chenyiwei/Supermimic_ws

# 单次定位并打印相机系 + 骨盆系坐标（自动读取 rt/lowstate 实时腰部角）
./g1_vision/run_on_g1.sh

# 保存原图、深度、标注图与 result.json
./g1_vision/run_on_g1.sh --save-dir /tmp/g1_button_out

# 只输出 --target X Y Z（便于对接按键执行脚本）
./g1_vision/run_on_g1.sh --target-only

# 只输出完整 JSON
./g1_vision/run_on_g1.sh --json

# 连续实时跟踪（2 Hz）
./g1_vision/run_on_g1.sh --loop --hz 2
```

## 在工作机上运行

工作机无 `unitree_sdk2py` 时，可加 `--zero-waist` 或 `--waist YAW ROLL PITCH` 进行视觉测试：

```bash
cd /home/jeir/cyw/SuperMimic_ws
uv run --with pyzmq --with opencv-python --with numpy python -m g1_vision.localize_button --zero-waist
```

## Python 调用示例（在真机脚本中直接导入）

```python
from g1_vision import localize_once

res = localize_once(interface="enP2p1s0")
if res is not None:
    print("camera_optical:", res.transform.camera_optical_xyz)
    print("pelvis:", res.transform.pelvis_xyz)
```

## 可选参数

- `--hue H_MIN H_MAX`：限定按键色相范围（OpenCV HSV `0..179`，如蓝色 `--hue 95 135`）
- `--optical-offset DX DY DZ`：后续完成手眼标定后，可传入 RGB 光心相对 `d435_link` 的精细偏移（米）
