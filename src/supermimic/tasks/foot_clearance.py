"""速度控制模式下的防低空擦地滑步与摆动脚清晰离地先验。"""

import math

import torch

from supermimic.tasks.gait_pose import FootSupportGeometry


class FootClearancePrior(FootSupportGeometry):
  """在移动指令下抑制贴地擦脚滑动，并温和引导摆动脚抬离地面；站立与支撑脚零惩罚。"""

  def __init__(self, body_names, model, settings, device):
    super().__init__(body_names, model, device)

    def nonneg(key, default=0.0):
      val = float(settings.get(key, default))
      if not math.isfinite(val) or val < 0:
        raise ValueError(f"抬脚先验参数 {key} 应为有限非负数")
      return val

    def pos(key, default):
      val = float(settings.get(key, default))
      if not math.isfinite(val) or val <= 0:
        raise ValueError(f"抬脚先验尺度 {key} 应为正数")
      return val

    self.min_cmd_speed = nonneg("min_cmd_speed", 0.08)

    self.drag_weight = nonneg("drag_weight", 0.0)
    self.drag_height_m = pos("drag_height_m", 0.022)
    self.drag_speed_m_s = nonneg("drag_speed_m_s", 0.05)
    self.drag_speed_scale_m_s = pos("drag_speed_scale_m_s", 0.15)
    self.drag_high_speed_start_m_s = nonneg("drag_high_speed_start_m_s", 0.55)
    self.drag_high_speed_end_m_s = pos("drag_high_speed_end_m_s", 0.95)
    if self.drag_high_speed_end_m_s <= self.drag_high_speed_start_m_s:
      raise ValueError("防擦地高速衰减终点 drag_high_speed_end_m_s 应大于起点 drag_high_speed_start_m_s")
    self.drag_high_speed_scale = nonneg("drag_high_speed_scale", 1.0)
    if self.drag_high_speed_scale > 1.0:
      raise ValueError("防擦地高速衰减比例 drag_high_speed_scale 应在 [0, 1] 内")

    self.lift_weight = nonneg("lift_weight", 0.0)
    self.lift_base_m = pos("lift_base_m", 0.020)
    self.lift_speed_gain = nonneg("lift_speed_gain", 0.03)
    self.lift_max_m = pos("lift_max_m", 0.045)
    if self.lift_max_m < self.lift_base_m:
      raise ValueError("抬脚目标上限 lift_max_m 不应小于基础高度 lift_base_m")
    self.lift_speed_m_s = nonneg("lift_speed_m_s", 0.05)
    self.lift_speed_temp_m_s = pos("lift_speed_temp_m_s", 0.10)
    self.lift_scale_m = pos("lift_scale_m", 0.015)

    if (self.drag_weight + self.lift_weight) <= 0:
      raise ValueError("抬脚先验至少需要启用一项正权重")

    self.physical_moving_steps = torch.zeros((), dtype=torch.long, device=device)
    self.physical_moving_feet = torch.zeros((), dtype=torch.long, device=device)
    self.physical_drag_feet = torch.zeros((), dtype=torch.long, device=device)
    self.physical_moving_height_sum = torch.zeros((), dtype=torch.float64, device=device)

  def penalty(self, positions, orientations, velocities, command, *, record_physical=False):
    def huber(x):
      return torch.nn.functional.smooth_l1_loss(x, torch.zeros_like(x), reduction="none")

    cmd_speed = torch.sqrt(
      command[:, 0].square()
      + command[:, 1].square()
      + (0.25 * command[:, 2]).square()
      + 1e-8
    )
    moving = cmd_speed >= self.min_cmd_speed

    h = self.heights(positions, orientations)
    vel_xy = velocities[:, self.feet, :2]
    foot_speed = torch.sqrt(vel_xy.square().sum(-1) + 1e-8)

    if record_physical:
      with torch.no_grad():
        self.physical_moving_steps.add_(moving.sum())
        mov_foot = moving[:, None] & (foot_speed > 0.08)
        self.physical_moving_feet.add_(mov_foot.sum())
        self.physical_drag_feet.add_((mov_foot & (h < self.drag_height_m)).sum())
        self.physical_moving_height_sum.add_(
          torch.where(mov_foot, h.double(), 0.0).sum()
        )

    cost = h.new_zeros(len(h))

    if self.drag_weight > 0:
      low_factor = ((self.drag_height_m - h) / self.drag_height_m).clamp(0.0, 1.0)
      slip_excess = (foot_speed - self.drag_speed_m_s).clamp_min(0.0) / self.drag_speed_scale_m_s
      if self.drag_high_speed_scale < 1.0:
        decay_alpha = (
          (cmd_speed - self.drag_high_speed_start_m_s)
          / (self.drag_high_speed_end_m_s - self.drag_high_speed_start_m_s)
        ).clamp(0.0, 1.0)
        drag_scale = 1.0 - decay_alpha * (1.0 - self.drag_high_speed_scale)
      else:
        drag_scale = 1.0
      cost = cost + self.drag_weight * drag_scale * moving * (low_factor * huber(slip_excess)).sum(-1)

    if self.lift_weight > 0:
      swing_gate = ((foot_speed - self.lift_speed_m_s) / self.lift_speed_temp_m_s).clamp(0.0, 1.0)
      h_target = (self.lift_base_m + self.lift_speed_gain * cmd_speed).clamp(max=self.lift_max_m)
      deficit = (h_target[:, None] - h).clamp_min(0.0) / self.lift_scale_m
      cost = cost + self.lift_weight * moving * (swing_gate * huber(deficit)).sum(-1)

    return cost

  def report(self):
    mov_f = int(self.physical_moving_feet.item())
    drag_f = int(self.physical_drag_feet.item())
    mean_mm = (
      round(1000.0 * self.physical_moving_height_sum.item() / mov_f, 2)
      if mov_f
      else None
    )
    return dict(
      min_cmd_speed=self.min_cmd_speed,
      drag_weight=self.drag_weight,
      drag_height_m=self.drag_height_m,
      drag_speed_m_s=self.drag_speed_m_s,
      lift_weight=self.lift_weight,
      lift_base_m=self.lift_base_m,
      lift_speed_gain=self.lift_speed_gain,
      lift_max_m=self.lift_max_m,
      physical_moving_steps=int(self.physical_moving_steps.item()),
      physical_moving_feet=mov_f,
      mean_moving_foot_height_mm=mean_mm,
      drag_fraction=round(drag_f / mov_f, 6) if mov_f else 0.0,
    )
