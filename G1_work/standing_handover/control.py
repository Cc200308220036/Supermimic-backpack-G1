"""锁定站立交接与闭环站立。输入和输出均采用模型关节顺序。"""

from collections import deque
from dataclasses import dataclass

import numpy as np


def smoothstep(progress):
    progress = np.clip(progress, 0.0, 1.0)
    return progress**3 * (10.0 + progress * (-15.0 + 6.0 * progress))


def relative_foot_correction(separation_error, jacobian):
    error = np.array(separation_error)
    error[2] = 0.0
    change = jacobian.T @ np.linalg.solve(
        jacobian @ jacobian.T + 0.001 * np.eye(3), error
    )
    return np.clip(1.5 * change, -0.14, 0.14)


@dataclass
class StandingReference:
    q: np.ndarray
    dq: np.ndarray
    rotation: np.ndarray

    def goal(self, frame, offsets, actual_rotation):
        frames = np.minimum(frame + offsets, len(self.q) - 1)
        joints = np.concatenate((self.q[frames], self.dq[frames]), axis=1)
        relative = (actual_rotation.T @ self.rotation[frames])[..., :2]
        return np.r_[joints.ravel(), relative.ravel()].astype(np.float32)


class StandingHandover:
    def __init__(self, layout, limits, initial_command, transfer_steps):
        self.offset = np.asarray(layout["action_offset"])
        self.scale = np.asarray(layout["action_scale"])
        self.goal_offsets = (
            np.arange(layout["goal_reference_frames"]) * layout["goal_reference_stride"]
        )
        self.history = deque(maxlen=layout["history_length"])
        self.limits = limits
        self.previous_command = initial_command.copy()
        self.transfer_steps = transfer_steps
        self.max_step = 2.0 * layout["policy_dt_s"]

        if not np.isfinite(initial_command).all() or not np.all(
            (limits[:, 0] <= initial_command) & (initial_command <= limits[:, 1])
        ):
            raise ValueError("锁定站立目标角超出仿真关节软限位")

    def observe(self, q, dq, rotation, gyro):
        previous_action = (self.previous_command - self.offset) / self.scale
        sensor = np.r_[-rotation[2], gyro, q - self.offset, dq, previous_action].astype(
            np.float32
        )
        if not np.isfinite(sensor).all():
            raise ValueError("站立观测含非有限数值")
        if not self.history:
            self.history.extend([sensor] * self.history.maxlen)
        else:
            self.history.append(sensor)

    def model_target(self, reference, step, rotation, stance_correction, infer):
        action = np.asarray(
            infer(
                np.stack(self.history)[None],
                reference.goal(step, self.goal_offsets, rotation)[None],
            )
        )
        if action.shape != self.offset.shape or not np.isfinite(action).all():
            raise ValueError("动作模型输出异常")

        return self.offset + self.scale * action + stance_correction

    def target(
        self, reference, step, rotation, support_target, stance_correction, infer
    ):
        model_target = self.model_target(
            reference, step, rotation, stance_correction, infer
        )
        blend = smoothstep(step / self.transfer_steps)
        target = support_target + blend * (model_target - support_target)
        target = np.clip(target, *self.limits.T)
        delta = np.clip(target - self.previous_command, -self.max_step, self.max_step)
        self.previous_command = self.previous_command + delta
        return self.previous_command
