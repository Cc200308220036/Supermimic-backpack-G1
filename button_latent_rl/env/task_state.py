"""每个环境各自累计阶段时间和连续达标时间，单位为控制拍。"""

from enum import IntEnum
import torch
from .wall_button_scene import TRIGGER, RELEASE


DEEP_BUTTON_Z_M = -0.22
RETRACT_CLEARANCE_M = 0.10


def below_fall_height(pelvis_height, target_z, limits):
    """键心相对起始骨盆的高度决定本回合可用的下蹲深度。"""
    return (pelvis_height < limits["fall_height_m"]) & (
        (target_z >= DEEP_BUTTON_Z_M) | (pelvis_height < limits["deep_fall_height_m"])
    )


class Stage(IntEnum):
    APPROACH = 0
    PUSH = 1
    RETRACT = 2
    SETTLE = 3


def episode_end(elapsed, success, failed, max_ticks=300):
    """已成功或失败的任务到此结算，只有时间截断仍有后续价值。"""
    timeout = (elapsed >= max_ticks) & ~success & ~failed
    return failed | success | timeout, timeout


class TaskState:
    def __init__(self, n, device):
        self.stage = torch.zeros(n, dtype=torch.long, device=device)
        self.age = torch.zeros_like(self.stage)
        self.hold = torch.zeros_like(self.stage)
        self.elapsed = torch.zeros_like(self.stage)
        self.wall_ticks = torch.zeros_like(self.stage)

    def reset(self, ids):
        for t in (self.stage, self.age, self.hold, self.elapsed, self.wall_ticks):
            t[ids] = 0

    def advance(
        self,
        pre_error,
        gap,
        idle_error,
        stroke,
        pressed_whole_tick,
        stable,
        wall_force,
        *,
        force_return=None,
        trajectory_ready=None,
        push_load_met=None,
        push_expired=None,
    ):
        st = self.stage
        ready = (pre_error < 0.05) & (gap > 0)
        if force_return is None:
            press = (stroke >= TRIGGER) & pressed_whole_tick
            released = stroke <= RELEASE
        else:
            press = force_return
            released = torch.ones_like(force_return)
        retracted = released & (gap > RETRACT_CLEARANCE_M) & (idle_error < 0.10)
        if trajectory_ready is not None:
            ready = ready & trajectory_ready
            retracted = retracted & (trajectory_ready | (st == Stage.SETTLE))
        valid = torch.where(
            st == Stage.APPROACH,
            ready,
            torch.where(
                st == Stage.PUSH,
                press,
                torch.where(st == Stage.RETRACT, retracted, stable & retracted),
            ),
        )
        self.hold = torch.where(valid, self.hold + 1, 0)
        trigger = (st == Stage.PUSH) & (
            (self.hold >= 2) if force_return is None else force_return
        )
        if force_return is None and push_load_met is not None:
            trigger &= push_load_met
        success = (st == Stage.SETTLE) & (self.hold >= 30)
        leave_push = (
            trigger
            if push_expired is None
            else trigger | ((st == Stage.PUSH) & push_expired)
        )
        change = (
            ((st == Stage.APPROACH) & (self.hold >= 5))
            | leave_push
            | ((st == Stage.RETRACT) & retracted)
        )
        self.stage = st + change.long()
        self.hold = torch.where(change, 0, self.hold)
        self.age = torch.where(change, 0, self.age + 1)
        self.elapsed += 1
        self.wall_ticks = torch.where(wall_force > 1.0, self.wall_ticks + 1, 0)
        return trigger, success
