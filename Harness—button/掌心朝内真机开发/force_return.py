"""前推时根据键面的轴向反力提前撤手。"""

import math

import numpy as np


TARGET_FORCE_N = 15.0
CONTACT_GAP_M = 0.01


class ForceReturn:
    def __init__(self, waypoint_times, period, threshold=TARGET_FORCE_N):
        if not math.isfinite(threshold) or threshold <= 0:
            raise ValueError("目标反力须为有限正数")
        self.threshold = threshold
        self.approach, self.withdraw, self.rejoin = (
            math.ceil(waypoint_times[index] / period - 1e-9) for index in (5, 7, 8)
        )
        self.last_goal = None
        self.trigger_frame = None
        self.trigger_force = None
        self.reason = None
        self.start = None

    def sampling(self, frame):
        return self.trigger_frame is None and self.approach <= frame < self.withdraw

    def observe(self, frame, force, fingertip, marker):
        if not self.sampling(frame) or marker[0] - fingertip[0] > CONTACT_GAP_M:
            return False
        if force is None or not math.isfinite(force):
            reason = "力矩反馈不足"
        elif force >= self.threshold:
            reason = "达到目标反力"
        else:
            return False
        self.retract(frame, fingertip, reason, force=force)
        return True

    def retract(self, frame, fingertip, reason, *, force=None):
        self.trigger_frame = frame
        self.reason = reason
        self.trigger_force = float(force) if force is not None and math.isfinite(force) else None
        self.start = np.array(fingertip if self.last_goal is None else self.last_goal, dtype=float, copy=True)
        self.start[0] = min(self.start[0], fingertip[0])

    def goal(self, frame, nominal, rejoin):
        if self.trigger_frame is not None and self.trigger_frame <= frame < self.rejoin:
            progress = (frame - self.trigger_frame) / (self.rejoin - self.trigger_frame)
            progress = progress * progress * (3 - 2 * progress)
            nominal = self.start + progress * (rejoin - self.start)
        self.last_goal = nominal
        return nominal

    def result(self):
        return {"threshold_n": self.threshold, "trigger_frame": self.trigger_frame,
                "trigger_force_n": self.trigger_force, "reason": self.reason,
                "scheduled_return_frame": self.withdraw, "rejoin_frame": self.rejoin}
