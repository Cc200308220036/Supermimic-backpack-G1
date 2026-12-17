"""固定参考站立模型的观测与输出。"""

from collections import deque
from dataclasses import dataclass

import numpy as np


def smoothstep(progress):
    progress = np.clip(progress, 0.0, 1.0)
    return progress**3 * (10.0 + progress * (-15.0 + 6.0 * progress))


@dataclass
class StandingReference:
    q: np.ndarray
    rotation: np.ndarray

    def goal(self, frames, actual_rotation):
        joints = np.r_[self.q, np.zeros_like(self.q)]
        relative = (actual_rotation.T @ self.rotation)[:, :2]
        return np.r_[np.tile(joints, frames), np.tile(relative.ravel(), frames)].astype(
            np.float32
        )


class StandingModel:
    def __init__(self, layout):
        self.offset = np.asarray(layout["action_offset"])
        self.scale = np.asarray(layout["action_scale"])
        self.goal_frames = layout["goal_reference_frames"]
        self.history = deque(maxlen=layout["history_length"])
        self.previous_action = np.zeros_like(self.offset)

    def observe(self, q, dq, rotation, gyro):
        sensor = np.r_[-rotation[2], gyro, q - self.offset, dq, self.previous_action].astype(
            np.float32
        )
        if not np.isfinite(sensor).all():
            raise ValueError("站立观测含非有限数值")
        if not self.history:
            self.history.extend([sensor] * self.history.maxlen)
        else:
            self.history.append(sensor)

    def record_position_target(self, target):
        self.previous_action = (target - self.offset) / self.scale

    def target(self, reference, rotation, infer):
        action = np.asarray(
            infer(
                np.stack(self.history)[None],
                reference.goal(self.goal_frames, rotation)[None],
            )
        )
        if action.shape != self.offset.shape or not np.isfinite(action).all():
            raise ValueError("动作模型输出异常")
        self.previous_action = action.copy()
        return self.offset + self.scale * action
