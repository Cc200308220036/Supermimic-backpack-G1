"""将实测姿态转换成 SuperMimic 站立目标和连续的电机指令。"""

import json
from pathlib import Path
from time import monotonic_ns

import numpy as np

from .geometry import rotation
from .observe_robot import (
    COMMAND_FIELDS,
    HERE,
    NAMES,
    command_values,
    extension_values,
    state_values,
)


MAX_AGE_NS = 40_000_000


def predicted_torque(frame, state):
    q, dq, kp, kd, tau = frame[:, :5].T
    return kp * (q - state[:, 0]) + kd * (dq - state[:, 1]) + tau


def limit_estimated_torque(command, state, limits, fraction):
    torque = predicted_torque(command, state)
    lower, upper = limits.T
    allowed = fraction * np.where(torque < 0, -lower, upper)
    magnitude = np.abs(torque)
    saturated = magnitude > allowed
    scale = allowed[saturated] / magnitude[saturated]
    command[saturated, 2:5] *= scale[:, None]


class StandingRangeError(RuntimeError):
    def __init__(self, violations, received_ns, state, quaternion, gyro):
        super().__init__("关节状态或骨盆姿态超出运动范围，" + "，".join(violations))
        self.feedback = {
            "violations": violations,
            "received_ns": received_ns,
            "state": state,
            "quaternion_wxyz": quaternion,
            "gyro_rad_s": gyro,
        }


class StandingMotionError(RuntimeError):
    pass


def check_stationary(state, gyro):
    joint_speed = np.max(np.abs(state[:, 1]))
    gyro_speed = np.linalg.norm(gyro)
    if joint_speed > 0.15 or gyro_speed > 0.15:
        raise StandingMotionError(
            f"关节或机身还在移动，关节最大速度 {joint_speed:.3f} 弧度/秒，骨盆角速度 {gyro_speed:.3f} 弧度/秒"
        )


class VelocityPackage:
    def __init__(self, path=HERE / "assets/standing.npz", config=HERE / "configs/live_limits.velocity.json"):
        self.config = json.loads(Path(config).read_text())
        positive = (
            "max_tilt_rad",
            "max_joint_speed_rad_s",
            "max_gyro_speed_rad_s",
            "max_tracking_error_rad",
            "handover_rate_rad_s",
            "walking_rate_rad_s",
            "torque_fraction",
        )
        if any(not np.isfinite(self.config[k]) or self.config[k] <= 0 for k in positive):
            raise ValueError("行走限值需要有限正数")
        if self.config["torque_fraction"] > 1 or self.config["walking_rate_rad_s"] < 25:
            raise ValueError("力矩比例或行走目标变化率配置有误")
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["joint_names"], NAMES)
            self.layout = json.loads(data["layout"].item())
            self.dt = self.layout["policy_dt_s"]
            self.captured_extension = data["captured_extension"]
            self.captured_mode = data["captured_mode"]
            self.transfer_steps = data["transfer_steps"].item()
            self.soft_limits, self.hard_limits = (
                data["soft_limits"],
                data["joint_limits"],
            )
            self.kp, self.kd, self.torque_limits = (
                data["kp"],
                data["kd"],
                data["torque_limits"],
            )
            self.offset = np.array(self.layout["action_offset"])
            self.scale = np.array(self.layout["action_scale"])
            if self.dt != 0.02 or self.transfer_steps != 70 or np.any(self.scale <= 0):
                raise ValueError("部署资产参数有误")

    def validate_state(self, reading, *, require_enabled=True):
        if reading is None or not 0 <= monotonic_ns() - reading.received_ns <= MAX_AGE_NS:
            raise RuntimeError("G1 反馈超过 40 毫秒未更新")
        message = reading.message
        np.testing.assert_array_equal([message.mode_machine, message.mode_pr], self.captured_mode)
        state = state_values(message)
        if any(motor.mode for motor in message.motor_state[len(NAMES) :]):
            raise RuntimeError("站立期间扩展槽报告了已启用电机")
        quat, gyro = (
            np.array(message.imu_state.quaternion),
            np.array(message.imu_state.gyroscope),
        )
        if (
            not np.isfinite(state).all()
            or quat.shape != (4,)
            or gyro.shape != (3,)
            or not np.isfinite(gyro).all()
            or not 0.95 < np.linalg.norm(quat) < 1.05
        ):
            raise RuntimeError("G1 关节或惯性测量读数无效")
        effort = state[:, 2]
        lower, upper = (self.config["torque_fraction"] * self.torque_limits).T
        outside = np.flatnonzero((effort < lower - 1e-7) | (effort > upper + 1e-7))
        if outside.size:
            i = outside[0]
            raise RuntimeError(
                f"{NAMES[i]} 反馈力矩 {effort[i]:.3f} Nm 超出 [{lower[i]:.2f}, {upper[i]:.2f}]"
            )
        base = rotation(quat)
        q, dq, _, mode = state.T
        min_q, max_q = self.hard_limits.T
        max_joint_speed = self.config["max_joint_speed_rad_s"]
        max_gyro_speed = self.config["max_gyro_speed_rad_s"]
        max_tilt = np.rad2deg(self.config["max_tilt_rad"])
        disabled = require_enabled & (mode != 1)
        position_outside = (q < min_q) | (q > max_q)
        joint_too_fast = np.abs(dq) > max_joint_speed
        gyro_speed = np.linalg.norm(gyro)
        tilt_outside = base[2, 2] < np.cos(np.deg2rad(max_tilt))
        if (
            disabled.any()
            or position_outside.any()
            or joint_too_fast.any()
            or gyro_speed > max_gyro_speed
            or tilt_outside
        ):
            violations = [f"{NAMES[i]} 启用状态为 {mode[i]:g}，期望为 1" for i in np.flatnonzero(disabled)]
            violations.extend(
                f"{NAMES[i]} 位置 {q[i]:.4f} 弧度，允许范围 [{min_q[i]:.4f}, {max_q[i]:.4f}]"
                for i in np.flatnonzero(position_outside)
            )
            violations.extend(
                f"{NAMES[i]} 速度 {dq[i]:.3f} 弧度/秒，绝对值上限 {max_joint_speed:g}"
                for i in np.flatnonzero(joint_too_fast)
            )
            if gyro_speed > max_gyro_speed:
                violations.append(f"骨盆角速度 {gyro_speed:.3f} 弧度/秒，上限 {max_gyro_speed:g}")
            if tilt_outside:
                tilt = np.rad2deg(np.arccos(np.clip(base[2, 2], -1.0, 1.0)))
                violations.append(f"骨盆倾角 {tilt:.2f} 度，上限 {max_tilt:g} 度")
            raise StandingRangeError(violations, reading.received_ns, state, quat, gyro)
        return state, base, gyro

    def validate_stationary(self, state_reading, *, require_enabled=True):
        state, base, gyro = self.validate_state(state_reading, require_enabled=require_enabled)
        check_stationary(state, gyro)
        return state, base

    def validate_takeover_start(self, state_reading, source, publishers, *, require_stationary=True):
        if source is None or monotonic_ns() - source.received_ns > MAX_AGE_NS:
            raise RuntimeError("缺少新鲜的官方站立指令")
        active = [writer for writer, updated in publishers.items() if monotonic_ns() - updated < MAX_AGE_NS]
        if source.handle == 0 or active != [source.handle]:
            raise RuntimeError("接管前应只有一个可识别的电机指令发布者")
        state, base, gyro = self.validate_state(state_reading)
        if require_stationary:
            check_stationary(state, gyro)
        message = source.message
        np.testing.assert_array_equal([message.mode_machine, message.mode_pr], self.captured_mode)
        commands = command_values(message)
        if np.any(commands[:, 2:4] < 0) or np.any(commands[:, 5] != 1):
            raise RuntimeError("官方站立指令的增益或电机启用字段无效")
        np.testing.assert_allclose(extension_values(message), self.captured_extension, atol=1e-6, rtol=0)
        self.validate_frame(commands, state)
        return commands, state, base

    def damping_frame(self, state):
        frame = np.zeros((len(NAMES), len(COMMAND_FIELDS)))
        frame[:, 0] = state[:, 0]
        frame[:, 3] = 3.0
        frame[:, 5] = 1
        self.validate_frame(frame, state)
        return frame

    def torque_outside(self, frame, state):
        torque = predicted_torque(frame, state)
        return np.any(torque < self.config["torque_fraction"] * self.torque_limits[:, 0] - 1e-7) or np.any(
            torque > self.config["torque_fraction"] * self.torque_limits[:, 1] + 1e-7
        )

    def validate_frame(self, frame, state):
        if (
            frame.shape != (29, 6)
            or not np.isfinite(frame).all()
            or np.any(frame[:, 2:4] < 0)
            or np.any(frame[:, 5] != 1)
            or np.any(frame[:, 0] < self.soft_limits[:, 0])
            or np.any(frame[:, 0] > self.soft_limits[:, 1])
            or np.any(np.abs(frame[:, 0] - state[:, 0]) > self.config["max_tracking_error_rad"])
            or self.torque_outside(frame, state)
        ):
            raise RuntimeError("电机目标超出站立关节位置或估算力矩范围")

    def protect_position(self, frame, state):
        # 伺服平衡位置与实测角分开处理。向软限位运动时预留两个控制周期。
        q, dq = state[:, :2].T
        lower, upper = self.soft_limits.T
        approaching_lower = np.minimum(q, q + 0.04 * dq) <= lower
        approaching_upper = np.maximum(q, q + 0.04 * dq) >= upper
        # 超出软限位的虚拟平衡位置先换算为有界前馈，报文中的位置仍在软限位内。
        target = frame[:, 0]
        bounded = np.clip(target, lower, upper)
        extra = frame[:, 2] * (target - bounded)
        limits = self.config["torque_fraction"] * self.torque_limits
        frame[:, 4] = np.clip(frame[:, 4] + extra, *limits.T)
        frame[approaching_lower, 4] = np.maximum(0.0, frame[approaching_lower, 4])
        frame[approaching_upper, 4] = np.minimum(0.0, frame[approaching_upper, 4])
        target[:] = bounded
