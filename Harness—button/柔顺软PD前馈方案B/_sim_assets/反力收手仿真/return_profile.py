import numpy as np
from standing_handover_fixed.a483_reach import RIGHT_ARM_JOINTS
from standing_handover_fixed.press_profile import PressProfile


class ContactReturn(PressProfile):
    """仿真用，记录本次前推经过的手臂姿态，反力触发后从实测位置沿原路后撤。"""

    def __init__(self, profile, frames, motor, threshold, approach_ticks=1):
        super().__init__(profile, frames, motor)
        self.threshold = threshold
        self.original_limit = self.arm_step_limit
        self.approach_ticks = approach_ticks
        self.at_step = None
        self.held_ticks = 0
        self.history = []
        self.released = False
        self.retract_q = None
        self.gravity_step = None
        self.trigger = None

    def take_sample(self, step, state, force, tick):
        _, align, press, withdraw, _ = self.course
        hold_end = withdraw - (press - align)
        self.arm_step_limit = self.original_limit
        if not self.released and align <= step <= press:
            self.arm_step_limit = self.original_limit / self.approach_ticks
        if self.at_step != step:
            self.at_step = step
            self.held_ticks = 0
        self.held_ticks += 1
        if self.released:
            if step <= withdraw and self.history:
                self.gravity_step, self.retract_q = self.history.pop()
            elif step > withdraw:
                self.gravity_step = None
                self.retract_q = None
            return
        if step < align or step > hold_end:
            return
        if step > align and self.history and force >= self.threshold:
            self.released = True
            self.arm_step_limit = self.original_limit
            self.trigger = (tick, step + 1, force)
            self.gravity_step, self.retract_q = self.history.pop()
        else:
            self.history.append((step, state[RIGHT_ARM_JOINTS, 0].copy()))

    def waiting_for(self, step, q, base):
        if self.released and self.course[1] <= step < self.course[3]:
            return None
        wait = super().waiting_for(step, q, base)
        if wait is not None:
            return wait
        if (
            not self.released
            and self.course[1] <= step < self.course[2]
            and self.held_ticks < self.approach_ticks
        ):
            return "放慢前推"
        return None
