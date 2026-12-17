"""订阅 G1 的本体状态，记录十帧 Motion 固定站姿的关节推理结果。"""

import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import Condition

import numpy as np


HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE.parent / "motion-10frames-round-076000/policy_motion.onnx"
CONTROL_PATH = HERE.parent / "configs/robot/g1_backpack_control_contract.json"
REFERENCE_PATH = HERE / "standing_reference.npz"
PERIOD = 0.02
HISTORY_LENGTH = 10
STATE_TIMEOUT = 0.1

# 宇树 G1 的俯仰／横滚模式电机编号，按编号从 0 开始排列。
G1_MOTOR_ORDER = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)


def read_control():
    config = json.loads(CONTROL_PATH.read_text(encoding="utf-8"))
    joints = sorted(config["joints"], key=lambda joint: joint["action_index"])
    names = [joint["joint_name"] for joint in joints]
    if (set(names) != set(G1_MOTOR_ORDER)
            or [joint["action_index"] for joint in joints] != list(range(len(G1_MOTOR_ORDER)))
            or config["policy_dt_s"] != PERIOD):
        raise ValueError("控制配置应包含 29 个 G1 关节，且模型更新周期应为 20 毫秒")
    motor_indices = [G1_MOTOR_ORDER.index(name) for name in names]
    offset = np.array([joint["nominal_action_offset_rad"] for joint in joints], dtype=np.float32)
    scale = np.array([joint["action_scale_rad"] for joint in joints], dtype=np.float32)
    if not np.isfinite(offset).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("关节标称角或动作比例异常")
    return names, motor_indices, offset, scale


def rotation(quaternion):
    quaternion = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm(quaternion)
    if quaternion.shape != (4,) or not np.isfinite(norm) or not 0.9 <= norm <= 1.1:
        raise ValueError("四元数异常，预期为接近单位长度的 wxyz 四元数")
    w, x, y, z = quaternion / norm
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)],
        [2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)],
        [2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)],
    ])


def align_heading(reference, measured):
    delta = math.atan2(measured[1, 0], measured[0, 0]) - math.atan2(reference[1, 0], reference[0, 0])
    c, s = math.cos(delta), math.sin(delta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ reference


def load_inference(model_path=MODEL_PATH):
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"模型文件不存在 {model_path}")
    try:
        import onnxruntime as ort
    except ModuleNotFoundError as error:
        if error.name != "onnxruntime":
            raise
        from onnx.reference import ReferenceEvaluator

        return ReferenceEvaluator(str(model_path))

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])


def infer(session, history, goal):
    action, = session.run(["actions"], {"history": history[None], "goal": goal[None]})
    if action.shape != (1, len(G1_MOTOR_ORDER)) or not np.isfinite(action).all():
        raise ValueError("模型应输出 29 个有限动作值")
    return action[0]


def record_samples(latest, session, writer, control, duration):
    names, motor_indices, offset, scale = control
    with np.load(REFERENCE_PATH, allow_pickle=False) as archive:
        joints = np.stack((archive["joint_pos"][0], archive["joint_vel"][0])).astype(np.float32)
        reference = rotation(archive["root_quat_w"][0])
    if joints.shape != (2, len(names)) or not np.isfinite(joints).all():
        raise ValueError("站姿参考的关节角或关节速度异常")
    reference_joints = np.tile(joints.ravel(), 10)

    writer.writerow([
        "elapsed_s", "state_tick", "mode_machine", "sample_age_ms", "skipped_periods",
        *(f"{name}_{field}_rad" for name in names for field in ("measured", "target", "delta")),
    ])
    start = scheduled = last_fresh = time.monotonic()
    last_tick = None
    aligned = None
    history = None
    # 固定零动作输入，让各行只反映实测状态和站姿参考。
    zero_action = np.zeros(len(names), dtype=np.float32)
    rows = 0
    max_delta = 0.0
    max_joint = names[0]

    while scheduled < start + duration:
        time.sleep(max(0.0, scheduled - time.monotonic()))
        received, message = latest()
        now = time.monotonic()
        if now >= start + duration:
            break
        missed = int(max(0.0, now - scheduled) / PERIOD)
        scheduled += PERIOD * (1 + missed)
        age = now - received
        if age > STATE_TIMEOUT or now - last_fresh > STATE_TIMEOUT:
            raise RuntimeError("G1 状态连续超过 100 毫秒未更新，已结束本次记录")
        tick = int(message.tick)
        if missed or tick == last_tick:
            history = None
        if tick == last_tick:
            continue
        last_tick, last_fresh = tick, now

        if message.mode_pr != 0:
            raise RuntimeError(f"当前 mode_pr={message.mode_pr}，此模型使用俯仰／横滚关节坐标（mode_pr=0）")
        if len(message.motor_state) < len(names):
            raise ValueError("状态消息的电机字段少于 29 个")
        motors = [message.motor_state[index] for index in motor_indices]
        measured = np.array([motor.q for motor in motors], dtype=np.float32)
        velocity = np.array([motor.dq for motor in motors], dtype=np.float32)
        gyro = np.asarray(message.imu_state.gyroscope, dtype=np.float32)
        base = rotation(message.imu_state.quaternion)
        if gyro.shape != (3,) or not np.isfinite(np.r_[measured, velocity, gyro]).all():
            raise ValueError("关节或惯性观测包含异常值")
        if aligned is None:
            aligned = align_heading(reference, base)

        sensor = np.concatenate((-base[2], gyro, measured - offset, velocity, zero_action)).astype(np.float32)
        if history is None:
            history = np.repeat(sensor[None], HISTORY_LENGTH, axis=0)
        else:
            history[:-1] = history[1:]
            history[-1] = sensor
        goal_rotations = np.tile((base.T @ aligned)[:, :2].ravel(), 10)
        goal = np.concatenate((reference_joints, goal_rotations)).astype(np.float32)
        action = infer(session, history, goal)
        target = offset + scale * action
        delta = target - measured
        index = int(np.argmax(np.abs(delta)))
        if abs(delta[index]) > max_delta:
            max_delta, max_joint = float(abs(delta[index])), names[index]
        angles = np.column_stack((measured, target, delta)).ravel()
        writer.writerow([
            f"{now - start:.6f}", tick, int(message.mode_machine), f"{age * 1000:.3f}", missed,
            *(f"{angle:.7f}" for angle in angles),
        ])
        rows += 1

    if rows == 0:
        raise RuntimeError("本次记录没有产生采样行")
    return rows, max_joint, max_delta


def capture(interface, session, control, duration, output):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

    condition = Condition()
    current = None

    def on_state(message):
        nonlocal current
        with condition:
            current = time.monotonic(), message
            condition.notify()

    def latest():
        with condition:
            return current

    try:
        ChannelFactoryInitialize(0, interface)
    except Exception as error:  # SDK 在网卡初始化失败时抛出 Exception。
        raise RuntimeError(f"网卡 {interface} 初始化失败：{error}") from error
    subscriber = ChannelSubscriber("rt/lowstate", LowState_)
    subscriber.Init(on_state, 1)
    try:
        with condition:
            if not condition.wait_for(lambda: current is not None, timeout=5.0):
                raise TimeoutError(f"5 秒内未从 {interface} 收到 rt/lowstate")
        with output.open("x", encoding="utf-8", newline="", buffering=1) as stream:
            print(f"开始记录 {output}", flush=True)
            return record_samples(latest, session, csv.writer(stream), control, duration)
    finally:
        subscriber.Close()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="适用 29 轴 G1。模型的上一动作输入固定为零，关节目标只写入日志。",
    )
    parser.add_argument("--interface", required=True, help="连接 G1 的有线网卡名，例如 enp3s0")
    parser.add_argument("--duration", type=float, default=5.0, help="记录秒数，默认 5")
    parser.add_argument("--output", type=Path, help="新建的 CSV 文件，默认保存在脚本目录")
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration < PERIOD:
        parser.error("--duration 应为至少 0.02 秒的有限数值")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or HERE / f"motion_stand_{stamp}.csv"
    try:
        control = read_control()
        session = load_inference()
        infer(session, np.zeros((10, 93), dtype=np.float32), np.zeros(640, dtype=np.float32))
        count, joint, delta = capture(args.interface, session, control, args.duration, output)
    except KeyboardInterrupt:
        print("已停止记录。")
        return 130
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f"记录结束：{error}", file=sys.stderr)
        return 1
    print(f"记录 {count} 行。最大绝对角差出现在 {joint}，为 {delta:.4f} 弧度（{math.degrees(delta):.2f}°）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
