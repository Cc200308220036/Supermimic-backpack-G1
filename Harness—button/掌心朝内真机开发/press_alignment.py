"""按指尖反馈推进按键轨迹，并补偿肩、肘的低速跟踪误差。"""

import math

import numpy as np

from standing_handover_fixed.control import smoothstep

from force_return import CONTACT_GAP_M


ARM_TARGET_SPEED_RAD_S = 1.8


def hold_arm_target(standing, previous, dt):
    step = ARM_TARGET_SPEED_RAD_S * dt
    return np.clip(standing, previous - step, previous + step)


class PressAlignment:
    LATERAL_TOLERANCE_M = .010
    FORWARD_TOLERANCE_M = .015
    MINIMUM_GAP_M = .040
    STABLE_S = .08
    WAIT_LIMIT_S = 1.
    INTEGRAL_GAIN = 45.
    MAX_COMPENSATION_NM = 1.2
    MAX_FORWARD_SHOULDER_PITCH_COMPENSATION_NM = 2.0
    MAX_UPDATE_SPEED_RAD_S = .45
    FADE_OUT_S = .4
    TIP_FEEDBACK_GAIN = .65
    MAX_TIP_CORRECTION_M = .018
    MAX_TIP_CORRECTION_SPEED_M_S = .12
    TIP_FILTER_S = .02

    def __init__(self, times, dt, *, lateral_feedback=False, height_feedback=False):
        self.dt = dt
        self.tip_feedback = np.array([lateral_feedback, height_feedback])
        self.start, self.approach, self.press, self.withdraw, self.retreat = (
            math.ceil(times[i] / dt - 1e-9) for i in (4, 5, 6, 7, 9)
        )
        self.stable_steps = math.ceil(self.STABLE_S / dt)
        self.wait_limit = math.ceil(self.WAIT_LIMIT_S / dt)
        self.consecutive = 0
        self.waited = 0
        self.forward_waited = 0
        self.outcome = None
        self.retreat_reason = None
        self.error = None
        self.forward_error = None
        self.near_key = False
        self.compensation = np.zeros(4)
        self.release_frame = None
        self.tip_correction_m = np.zeros(2)
        self.peak_tip_correction_m = np.zeros(2)

    def goals(self, goals, marker):
        result = goals.copy()
        frames = np.arange(self.start, self.press + 1)
        blend = smoothstep((frames - self.start) / (self.approach - self.start))[:, None]
        result[frames, 1:] += blend * (marker[1:] - result[frames, 1:])
        return result

    def checks(self, frame):
        return self.approach <= frame < self.withdraw and self.retreat_reason is None

    def correct_tip(self, frame, frames, goal, fingertip, marker, *, returning):
        if not self.tip_feedback.any():
            return goal
        if returning:
            requested = np.zeros(2)
        elif frame >= self.approach and marker[0] - fingertip[0] <= CONTACT_GAP_M:
            # 临近键面时保留已建立的补偿，避免沿键面拖动。
            requested = self.tip_correction_m
        else:
            # 高度补偿随接近逐步加入，离开键面后随收臂淡出。
            height_blend = smoothstep((frame - self.start) / (self.approach - self.start))
            height_blend *= smoothstep((self.retreat - frame) / (self.retreat - self.withdraw))
            correction = self.TIP_FEEDBACK_GAIN * (goal[1:] - fingertip[1:])
            requested = np.clip(correction, -self.MAX_TIP_CORRECTION_M, self.MAX_TIP_CORRECTION_M)
            requested *= self.tip_feedback * [1., height_blend]
        step = self.MAX_TIP_CORRECTION_SPEED_M_S * self.dt
        change = (requested - self.tip_correction_m) * self.dt / (self.TIP_FILTER_S + self.dt)
        self.tip_correction_m += np.clip(change, -step, step)
        fade = smoothstep(frame * self.dt / .15) * smoothstep((frames - 1 - frame) * self.dt / .35)
        correction = fade * self.tip_correction_m
        self.peak_tip_correction_m = np.maximum(self.peak_tip_correction_m, np.abs(correction))
        target = goal.copy()
        target[1:] += correction
        return target

    def wait(self, frame, fingertip, target, marker):
        if not self.checks(frame):
            return False
        error = target - fingertip
        gap = marker[0] - fingertip[0]
        lateral_ok = np.linalg.norm(error[1:]) <= self.LATERAL_TOLERANCE_M
        aligned = abs(error[0]) <= self.FORWARD_TOLERANCE_M and lateral_ok
        if frame == self.approach:
            if self.outcome is not None:
                return False
            self.error = error
            self.consecutive = self.consecutive + 1 if aligned and gap >= self.MINIMUM_GAP_M else 0
            if self.consecutive >= self.stable_steps:
                self.outcome = "到位"
            elif self.waited >= self.wait_limit:
                self.outcome = self.retreat_reason = "到位等待超时"
            else:
                self.waited += 1
            return self.outcome is None

        self.forward_error = error
        if gap <= CONTACT_GAP_M:
            self.near_key = True
            if not lateral_ok:
                self.retreat_reason = "触键时指尖偏离"
            return False
        if aligned:
            return False
        if self.forward_waited >= self.wait_limit:
            self.retreat_reason = "前推跟踪超时"
            return False
        self.forward_waited += 1
        return True

    def torque(self, frame, target, position, velocity, *, returning):
        if self.start <= frame < self.withdraw and not returning and not self.near_key:
            slow = np.abs(velocity) <= self.MAX_UPDATE_SPEED_RAD_S
            limits = np.full_like(self.compensation, self.MAX_COMPENSATION_NM)
            if frame >= self.approach and self.outcome == "到位":
                # 补偿轴依次为肩俯仰、侧摆、偏航和肘。
                limits[0] = self.MAX_FORWARD_SHOULDER_PITCH_COMPENSATION_NM
            self.compensation = np.clip(
                self.compensation + self.INTEGRAL_GAIN * self.dt * (target - position) * slow,
                -limits, limits,
            )
        if self.release_frame is None and (returning or frame >= self.withdraw):
            self.release_frame = frame
        if self.release_frame is None:
            return self.compensation
        fade = smoothstep((frame - self.release_frame) * self.dt / self.FADE_OUT_S)
        return (1. - fade) * self.compensation

    def result(self):
        return {
            "outcome": self.outcome,
            "wait_s": self.waited * self.dt,
            "forward_wait_s": self.forward_waited * self.dt,
            "retreat_reason": self.retreat_reason,
            "forward_error_mm": None if self.error is None else float(1000 * self.error[0]),
            "lateral_error_mm": None if self.error is None else float(1000 * np.linalg.norm(self.error[1:])),
            "tracking_error_mm": None if self.forward_error is None else (1000 * self.forward_error).tolist(),
            "compensation_nm": self.compensation.tolist(),
            "peak_y_correction_mm": float(1000 * self.peak_tip_correction_m[0]),
            "peak_z_correction_mm": float(1000 * self.peak_tip_correction_m[1]),
        }
