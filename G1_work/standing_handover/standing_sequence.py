"""根据实时关节和骨盆反馈推进机上的站立阶段。"""

import numpy as np


MOVING_JOINT_SPEED = 0.25
MOVING_GYRO_SPEED = 0.2
STANDING_TILT_ERROR_DEG = 4.0
UNSTEADY_NS = 100_000_000
RESTORE_STANCE_NS = 600_000_000
ORIGINAL_STANCE = "接管并保持原站姿"
TARGET_TRANSITION = "过渡到目标站姿"
ORIGINAL_STABLE_SECONDS = 1.0
HOLD_SECONDS = 60.0


class StandingSequence:
    def __init__(self, plan):
        self.plan = plan
        self.step = 0
        self.phase = ORIGINAL_STANCE
        self.stable_since = None
        self.stable_peaks = None
        self.unsteady_since = None
        self.restore_started_ns = None
        self.original_result = None
        self.hold_result = None
        self.result = None

    def update(self, state, base, gyro, now_ns, *, foot_separation=None, change_stance=False):
        reference = self.plan.reference
        last = len(reference.q) - 1
        reference_step = (
            self.plan.reference_frame(self.step) if self.restore_started_ns is None else 0
        )
        target_q = reference.q[reference_step]
        target_rotation = reference.rotation[reference_step]
        if foot_separation is None:
            foot_separation, _ = self.plan.package.geometry.separation(state[:, 0], base)
        metrics = {
            "joint_error_deg": float(
                np.rad2deg(np.max(np.abs(state[:, 0] - target_q)))
            ),
            "joint_speed_rad_s": float(np.max(np.abs(state[:, 1]))),
            "tilt_error_deg": float(
                np.rad2deg(np.arccos(np.clip(base[2] @ target_rotation[2], -1, 1)))
            ),
            "gyro_rad_s": float(np.linalg.norm(gyro)),
            "relative_foot_change_mm": float(
                1000 * np.linalg.norm((foot_separation - self.plan.anchor)[:2])
            ),
        }
        if self.phase in (ORIGINAL_STANCE, TARGET_TRANSITION):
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
                self._begin("恢复并保持原站姿指令")
                return metrics
            if self.phase == ORIGINAL_STANCE:
                if self.step < self.plan.hold_steps:
                    self.step += 1
                else:
                    duration = self._stable(metrics, (5, 0.15, 4, 0.15, 30), now_ns)
                    if duration >= ORIGINAL_STABLE_SECONDS and self.original_result is None:
                        self.original_result = {"continuous_standing_s": duration, **self.stable_peaks}
                    if duration >= HOLD_SECONDS and self.hold_result is None:
                        self.hold_result = {"continuous_standing_s": duration, **self.stable_peaks}
                    if change_stance and duration >= ORIGINAL_STABLE_SECONDS:
                        self.plan.start_transition()
                        self._begin(TARGET_TRANSITION)
            else:
                self.step = min(self.step + 1, self.plan.hold_steps + last)
                if self.plan.reference_frame(self.step) == last and self.unsteady_since is None:
                    self._begin("验证目标站姿")
        elif self.phase == "验证目标站姿":
            duration = self._stable(metrics, (15, 0.4, 5, 0.3, 70), now_ns)
            if duration >= HOLD_SECONDS:
                self.result = {
                    "continuous_standing_s": duration,
                    **self.stable_peaks,
                    "original_stance": self.original_result,
                }
                self._begin("持续保持目标站姿")
        return metrics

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

    def _begin(self, phase):
        self.phase = phase
        self.stable_since = self.stable_peaks = None
