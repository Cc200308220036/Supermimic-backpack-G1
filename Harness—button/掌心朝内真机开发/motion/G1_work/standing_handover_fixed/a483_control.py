"""A483 仿真和真机共用的位置、速度与力矩计算。"""

import json
import numpy as np

from .observe_robot import NAMES


class LimitedMotorCommand:
    measured_speed_limit = 5.0

    def __init__(self, config, package, initial):
        profile = json.loads(config.read_text())
        self.target_speed = float(profile["max_target_speed_rad_s"])
        self.tracking_error = float(profile["max_tracking_error_rad"])
        self.max_torque = float(profile["max_motor_torque_nm"])
        self.max_tilt = float(profile["max_tilt_rad"])
        gain = float(profile["gain_scale"])
        values = np.array([self.target_speed, self.tracking_error, self.max_torque, self.max_tilt, gain])
        if not np.isfinite(values).all() or (values <= 0).any() or gain > 1 or self.max_tilt >= np.pi / 2:
            raise ValueError("A483 关节控制限值异常")
        self.feedback_max_tilt = self.max_tilt
        self.lower, self.upper = package.soft_limits.T
        self.feedback_lower, self.feedback_upper = self.lower, self.upper
        self.joint_torque_limit = np.min(np.abs(package.torque_limits), axis=1)
        self.torque_limit = np.minimum(self.joint_torque_limit, self.max_torque)
        hip_roll = [i for i, name in enumerate(NAMES) if name.endswith("_hip_roll_joint")]
        self.feedback_torque_limit = self.torque_limit.copy()
        if "hip_roll_feedback_limit_nm" in profile:
            hip_feedback = float(profile["hip_roll_feedback_limit_nm"])
            if (not np.isfinite(hip_feedback) or hip_feedback <= 0
                    or np.any(hip_feedback > self.joint_torque_limit[hip_roll])):
                raise ValueError("髋侧倾反馈力矩限值超出关节范围")
            self.feedback_torque_limit[hip_roll] = hip_feedback
        self.estimated_torque_limit = self.torque_limit.copy()
        if "right_wrist_estimated_torque_limit_nm" in profile:
            wrist_est = float(profile["right_wrist_estimated_torque_limit_nm"])
            right_wrist_py = [NAMES.index("right_wrist_pitch_joint"), NAMES.index("right_wrist_yaw_joint")]
            if not np.isfinite(wrist_est) or wrist_est <= 0 or wrist_est > self.max_torque:
                raise ValueError("右腕估算力矩限值超出范围")
            self.estimated_torque_limit[right_wrist_py] = wrist_est
        self.torque_reserve_nm = np.ones_like(self.torque_limit)
        self.torque_reserve_nm[hip_roll] = 3.0
        self.kp = package.kp * gain
        self.kd = package.kd * gain
        self.arm_damping = {"right_shoulder_pitch_joint": 3.0, "right_elbow_joint": 2.5}
        for name, damping in self.arm_damping.items():
            self.kd[NAMES.index(name)] += damping
        self.step_limit = self.target_speed * package.dt
        self.left_knee = NAMES.index("left_knee_joint")
        self.left_knee_step_limit = 2.4 * package.dt
        self.previous = initial.copy()

    def update(self, raw, q, dq, *, gains=None, support_torque=0.0, limit_left_knee=False):
        kp, kd = (self.kp, self.kd) if gains is None else gains
        lower = np.maximum(self.lower, self.previous - self.step_limit)
        upper = np.minimum(self.upper, self.previous + self.step_limit)
        knee = self.left_knee
        if limit_left_knee and raw[knee] < lower[knee]:
            lower[knee] = max(lower[knee], self.previous[knee] - self.left_knee_step_limit)
            # 伸膝请求触及限位时，位置和前馈使用同一个更缓的目标。
            raw = raw.copy()
            raw[knee] = lower[knee]
        target = np.clip(raw, lower, upper)
        if np.abs(target - q).max() > self.tracking_error:
            raise RuntimeError("目标角与实测角之差超出现场设置")
        self.previous = target
        # 目标角限幅后的力矩差由前馈项给出。为控制周期内的反馈变化预留余量。
        pd_torque = kp * (target - q) - kd * dq
        desired = kp * (raw - q) - kd * dq + support_torque
        available = np.maximum(0, self.estimated_torque_limit - self.torque_reserve_nm)
        feedforward = np.clip(np.clip(desired, -available, available) - pd_torque,
                              -self.torque_limit, self.torque_limit)
        return target, feedforward

    def torque(self, target, feedforward, q, dq):
        return self.kp * (target - q) - self.kd * dq + feedforward

    def check_feedback(self, q, dq, torque, upright):
        if np.any((q < self.feedback_lower) | (q > self.feedback_upper)):
            return "实测关节角超出软限位"
        if np.abs(dq).max() > self.measured_speed_limit:
            return f"实测关节速度超出 {self.measured_speed_limit:g} 弧度/秒"
        if np.any(np.abs(torque) > self.feedback_torque_limit + 1e-9):
            return "合成力矩超出关节和现场限值"
        if upright < np.cos(self.feedback_max_tilt):
            return "骨盆倾角超出现场设置"
        return None
