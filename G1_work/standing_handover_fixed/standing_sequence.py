"""根据实时关节和骨盆反馈推进机上的站立阶段。"""

import numpy as np


MOVING_JOINT_SPEED = 0.25
MOVING_GYRO_SPEED = 0.2
STANDING_TILT_ERROR_DEG = 4.0
UNSTEADY_NS = 100_000_000
RESTORE_STANCE_NS = 600_000_000
HANDOVER = "连续交接到固定参考"
FIXED_STAND = "验证固定参考站姿"
FIXED_STAND_VERIFIED = "持续保持固定参考站姿"


class StandingSequence:
    def __init__(self, plan):
        self.plan = plan
        self.step = 0
        self.phase = HANDOVER
        self.stable_since = None
        self.stable_peaks = None
        self.unsteady_since = None
        self.restore_started_ns = None
        self.result = None

    def update(self, state, base, gyro, now_ns, *, foot_separation=None):
        metrics = self.metrics(state, base, gyro, foot_separation)
        if self.restore_started_ns is not None:
            return metrics
        unsteady = metrics["tilt_error_deg"] > STANDING_TILT_ERROR_DEG or (
            metrics["joint_speed_rad_s"] > MOVING_JOINT_SPEED
            and metrics["gyro_rad_s"] > MOVING_GYRO_SPEED
        )
        if not unsteady:
            self.unsteady_since = None
        elif self.unsteady_since is None:
            self.unsteady_since = now_ns
        elif now_ns - self.unsteady_since >= UNSTEADY_NS:
            self.restore_started_ns = now_ns
            self.phase = "恢复并保持接管前姿态"
            return metrics

        if self.phase == HANDOVER:
            if self.step < self.plan.handover_steps:
                self.step += 1
            else:
                self.phase = FIXED_STAND
        if self.phase == FIXED_STAND:
            if unsteady or not self.plan.training_gains:
                self.stable_since = self.stable_peaks = None
                return metrics
            duration = self._stable(metrics, (15, 0.4, 5, 0.3, 70), now_ns)
            if duration >= 60:
                self.result = {
                    "continuous_standing_s": duration,
                    **self.stable_peaks,
                }
                self.phase = FIXED_STAND_VERIFIED
        return metrics

    def metrics(self, state, base, gyro, foot_separation=None):
        reference = self.plan.reference
        if foot_separation is None:
            foot_separation = self.plan.package.geometry.separation(state[:, 0], base)
        return {
            "joint_error_deg": float(
                np.rad2deg(np.max(np.abs(state[:, 0] - reference.q)))
            ),
            "joint_speed_rad_s": float(np.max(np.abs(state[:, 1]))),
            "tilt_error_deg": float(
                np.rad2deg(np.arccos(np.clip(base[2] @ reference.rotation[2], -1, 1)))
            ),
            "gyro_rad_s": float(np.linalg.norm(gyro)),
            "relative_foot_change_mm": float(
                1000 * np.linalg.norm((foot_separation - self.plan.anchor)[:2])
            ),
        }

    def _stable(self, metrics, limits, now_ns):
        if any(value > limit for value, limit in zip(metrics.values(), limits)):
            self.stable_since = self.stable_peaks = None
            return 0.0
        if self.stable_since is None:
            self.stable_since = now_ns
            self.stable_peaks = metrics.copy()
        else:
            for name, value in metrics.items():
                self.stable_peaks[name] = max(self.stable_peaks[name], value)
        return (now_ns - self.stable_since) / 1e9

