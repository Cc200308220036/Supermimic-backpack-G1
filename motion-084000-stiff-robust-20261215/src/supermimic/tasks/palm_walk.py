"""低速直行的连续指令与手掌朝向评分。"""

import json
import math
from pathlib import Path

import torch
from mjlab.utils.lab_api.math import (
  quat_apply_inverse,
  quat_conjugate,
  quat_mul,
  yaw_quat,
)

STAND_ROUTE = 1050
SLOWDOWN_ROUTE = 1250


def slow_route(age, period, speed):
  """50 Hz，对两种来路都从部署站姿开始，15 秒恒速后制动并保持 3 秒。"""
  age = age % period
  braking_entry = period == SLOWDOWN_ROUTE
  start = torch.where(braking_entry, 300, 100)
  ramp = ((age - 49) / 50).clamp(0, 1)
  slower = ((age - 249) / 50).clamp(0, 1)
  forward = torch.where(
    braking_entry, 0.30 * ramp + (speed - 0.30) * slower, speed * ramp
  )
  # 恒速段直接使用采样值，精确档的表示在两种来路下一致。
  forward = torch.where(age >= start, speed, forward)
  return forward * ((start + 799 - age) / 50).clamp(0, 1)


def relative_hands(orientations, torso, hands):
  return quat_mul(
    quat_conjugate(orientations[:, torso])[:, None].expand(-1, 2, -1).contiguous(),
    orientations[:, hands],
  )


class PalmOrientation:
  def __init__(self, cfg, bodies, motion, start_arms, weight):
    bank = json.loads(Path(cfg["reference_file"]).read_text())
    device = motion.joint_pos.device
    self.weight = weight
    self.torso = bodies.index("torso_link")
    self.hands = [bodies.index(s + "_wrist_yaw_link") for s in ("left", "right")]
    self.feet = [bodies.index(s + "_ankle_roll_link") for s in ("left", "right")]
    self.center = torch.tensor(bank["center_wxyz"], device=device)
    self.radius = torch.tensor(bank["radius_deg"], device=device).deg2rad()
    self.stand = torch.tensor(bank["standing_wxyz"], device=device)
    self.start = start_arms
    self.frames = torch.sort(start_arms.frames).values
    if self.frames.numel():
      self.start_hands = relative_hands(
        motion.body_state(self.frames)[1], self.torso, self.hands
      )

  def penalty(self, positions, orientations, state, age, period):
    focused = (period == STAND_ROUTE) | (period == SLOWDOWN_ROUTE)
    first = age < 50
    age_in_period = age % period
    in_cruise = torch.where(period == STAND_ROUTE, 100, 300)
    stopped = (
      (age_in_period >= in_cruise + 800)
      & (state[:, 36:38].norm(dim=-1) < 0.05)
      & (state[:, 41].abs() < 0.1)
    )
    stance = first | stopped
    hand = relative_hands(orientations, self.torso, self.hands)
    if self.center.numel():
      lead = quat_apply_inverse(
        yaw_quat(state[:, 3:7]), positions[:, self.feet[0]] - positions[:, self.feet[1]]
      )[:, 0]
      group = (lead > 0.03).long() + 2 * (lead < -0.03).long()
      target, radius = self.center[group], self.radius[group]
      active = focused
    else:
      target = self.stand
      radius = self.stand.new_full((2,), math.radians(10))
      active = focused & stance
    if self.frames.numel():
      _, valid, _, frame = self.start.match(focused, age, state[:, 3:7], state[:, 36:39])
      use_start = valid & (frame >= 0)
      index = torch.searchsorted(self.frames, frame).clamp(max=len(self.frames) - 1)
      target = torch.where(use_start[:, None, None], self.start_hands[index], target)
      radius = torch.where(use_start[:, None], math.radians(10), radius)
      active = active | use_start
    target = torch.where(stance[:, None, None], self.stand, target)
    radius = torch.where(stance[:, None], math.radians(10), radius)
    # 夹角为零时位于容许范围内，截断使该处的反向导数保持有限。
    dot = (hand * target).sum(-1).abs().clamp(max=1 - 1e-7)
    excess = (2 * torch.acos(dot) - radius).clamp_min(0)
    cost = -torch.expm1(-(excess / math.radians(20)).square()).mean(-1)
    return self.weight * cost * active * (age < period)
