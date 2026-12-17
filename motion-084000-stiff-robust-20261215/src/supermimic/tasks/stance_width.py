"""速度控制模式下的步宽、防内外收展与防外八/O型腿死区先验。"""

import math

import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply_inverse, yaw_quat


class StanceWidthPrior:
  """在直行与站立阶段维持自然步宽、抑制内外翻与外八/O型腿，并在全指令下防止双脚过近或交叉。"""

  def __init__(self, joint_names, body_names, settings, device):
    def nonneg(key, default=0.0):
      val = float(settings.get(key, default))
      if not math.isfinite(val) or val < 0:
        raise ValueError(f"步宽与腿型先验参数 {key} 应为有限非负数")
      return val

    def pos(key, default):
      val = float(settings.get(key, default))
      if not math.isfinite(val) or val <= 0:
        raise ValueError(f"步宽与腿型先验尺度 {key} 应为正数")
      return val

    self.width_weight = nonneg("width_weight", 0.0)
    self.min_width_m = pos("min_width_m", 0.18)
    self.turn_min_width_m = nonneg("turn_min_width_m", 0.11)
    if self.turn_min_width_m > self.min_width_m:
      raise ValueError("转向/侧移最小安全步宽不应大于直行最小步宽")
    self.run_min_width_m = nonneg("run_min_width_m", self.min_width_m)
    if self.run_min_width_m > self.min_width_m:
      raise ValueError("高速跑步最小步宽 run_min_width_m 不应大于步行最小步宽 min_width_m")
    self.run_width_start_m_s = nonneg("run_width_start_m_s", 0.60)
    self.run_width_end_m_s = pos("run_width_end_m_s", 1.25)
    if self.run_width_end_m_s <= self.run_width_start_m_s:
      raise ValueError("高速步宽过渡终点 run_width_end_m_s 应大于起点 run_width_start_m_s")
    self.width_scale_m = pos("width_scale_m", 0.03)

    self.adduction_weight = nonneg("adduction_weight", 0.0)
    self.max_adduction_rad = math.radians(nonneg("max_adduction_deg", 5.0))
    self.adduction_scale_rad = pos("adduction_scale_rad", 0.08)

    self.abduction_weight = nonneg("abduction_weight", 0.0)
    self.max_abduction_rad = math.radians(nonneg("max_abduction_deg", 10.0))
    self.abduction_scale_rad = pos("abduction_scale_rad", 0.08)

    self.hip_yaw_weight = nonneg("hip_yaw_weight", 0.0)
    self.max_hip_yaw_rad = math.radians(nonneg("max_hip_yaw_deg", 14.0))
    self.hip_yaw_scale_rad = pos("hip_yaw_scale_rad", 0.15)

    self.foot_yaw_weight = nonneg("foot_yaw_weight", 0.0)
    self.max_foot_yaw_rad = math.radians(nonneg("max_foot_yaw_deg", 15.0))
    self.foot_yaw_scale_rad = pos("foot_yaw_scale_rad", 0.15)

    self.knee_bow_weight = nonneg("knee_bow_weight", 0.0)
    self.max_knee_excess_m = nonneg("max_knee_excess_m", 0.04)
    self.knee_bow_scale_m = pos("knee_bow_scale_m", 0.03)

    self.knee_inward_weight = nonneg("knee_inward_weight", 0.0)
    self.max_knee_inward_m = nonneg("max_knee_inward_m", 0.015)
    self.knee_inward_scale_m = pos("knee_inward_scale_m", 0.025)

    self.toe_in_weight = nonneg("toe_in_weight", 0.0)
    self.max_toe_in_rad = math.radians(nonneg("max_toe_in_deg", 3.0))
    self.toe_in_scale_rad = pos("toe_in_scale_rad", 0.10)

    self.leg_sym_weight = nonneg("leg_sym_weight", 0.0)
    self.leg_sym_deadzone_rad = math.radians(nonneg("leg_sym_deadzone_deg", 8.0))
    self.leg_sym_scale_rad = pos("leg_sym_scale_rad", 0.15)

    self.straight_vy_max = nonneg("straight_vy_max", 0.05)
    self.straight_wz_max = nonneg("straight_wz_max", 0.15)

    total_w = (
      self.width_weight
      + self.adduction_weight
      + self.abduction_weight
      + self.hip_yaw_weight
      + self.foot_yaw_weight
      + self.knee_bow_weight
      + self.knee_inward_weight
      + self.toe_in_weight
      + self.leg_sym_weight
    )
    if total_w <= 0:
      raise ValueError("步宽与腿型先验至少需要启用一项正权重")

    names = list(joint_names)
    bodies = list(body_names)
    self.pelvis = bodies.index("pelvis")
    self.feet = [bodies.index(f"{s}_ankle_roll_link") for s in ("left", "right")]
    self.knees = [bodies.index(f"{s}_knee_link") for s in ("left", "right")]
    self.hip_roll = [names.index(f"{s}_hip_roll_joint") for s in ("left", "right")]
    self.hip_yaw = [names.index(f"{s}_hip_yaw_joint") for s in ("left", "right")]
    # G1 坐标下 left_hip_roll < 0、right_hip_roll > 0 表示向中线内收；反号表示向外展。
    self.inward_sign = torch.tensor([-1.0, 1.0], dtype=torch.float32, device=device)
    self.outward_sign = torch.tensor([1.0, -1.0], dtype=torch.float32, device=device)
    # 左右镜像下 hip_roll 与 hip_yaw 均符号相反，对称时两腿之和近零。
    self.left_sym = [self.hip_roll[0], self.hip_yaw[0]]
    self.right_sym = [self.hip_roll[1], self.hip_yaw[1]]

    self.physical_samples = torch.zeros((), dtype=torch.long, device=device)
    self.physical_straight_samples = torch.zeros((), dtype=torch.long, device=device)
    self.physical_narrow_steps = torch.zeros((), dtype=torch.long, device=device)
    self.physical_collision_steps = torch.zeros((), dtype=torch.long, device=device)
    self.physical_straight_dy_sum = torch.zeros((), dtype=torch.float64, device=device)
    self.physical_straight_knee_excess_sum = torch.zeros((), dtype=torch.float64, device=device)
    self.physical_straight_abs_hip_yaw_sum = torch.zeros((), dtype=torch.float64, device=device)
    self.physical_hip_yaw_excess_steps = torch.zeros((), dtype=torch.long, device=device)
    self.physical_knee_bow_steps = torch.zeros((), dtype=torch.long, device=device)
    self.physical_knee_inward_steps = torch.zeros((), dtype=torch.long, device=device)
    self.physical_toe_in_steps = torch.zeros((), dtype=torch.long, device=device)

  def penalty(self, joint, positions, orientations, command, *, record_physical=False):
    def huber(x):
      return torch.nn.functional.smooth_l1_loss(x, torch.zeros_like(x), reduction="none")

    heading = yaw_quat(orientations[:, self.pelvis])
    diff = positions[:, self.feet[0]] - positions[:, self.feet[1]]
    dy = quat_apply_inverse(heading, diff)[:, 1]
    knee_diff = positions[:, self.knees[0]] - positions[:, self.knees[1]]
    knee_dy = quat_apply_inverse(heading, knee_diff)[:, 1]
    knee_excess = knee_dy - dy
    hip_yaw = joint[:, self.hip_yaw]
    straight = (command[:, 1].abs() <= self.straight_vy_max) & (
      command[:, 2].abs() <= self.straight_wz_max
    )

    if record_physical:
      with torch.no_grad():
        self.physical_samples.add_(len(dy))
        self.physical_straight_samples.add_(straight.sum())
        self.physical_narrow_steps.add_((straight & (dy < self.min_width_m)).sum())
        self.physical_collision_steps.add_((dy < self.turn_min_width_m).sum())
        self.physical_straight_dy_sum.add_(torch.where(straight, dy.double(), 0.0).sum())
        self.physical_straight_knee_excess_sum.add_(
          torch.where(straight, knee_excess.double(), 0.0).sum()
        )
        mean_abs_hy = hip_yaw.abs().mean(dim=-1)
        self.physical_straight_abs_hip_yaw_sum.add_(
          torch.where(straight, mean_abs_hy.double(), 0.0).sum()
        )
        self.physical_hip_yaw_excess_steps.add_(
          (straight & (hip_yaw.abs().amax(dim=-1) > self.max_hip_yaw_rad)).sum()
        )
        self.physical_knee_bow_steps.add_(
          (straight & (knee_excess > self.max_knee_excess_m)).sum()
        )
        self.physical_knee_inward_steps.add_(
          (straight & (-knee_excess > self.max_knee_inward_m)).sum()
        )
        self.physical_toe_in_steps.add_(
          (straight & ((hip_yaw * self.inward_sign).amax(dim=-1) > self.max_toe_in_rad)).sum()
        )

    cost = joint.new_zeros(len(joint))

    if self.width_weight > 0:
      if self.run_min_width_m < self.min_width_m:
        run_alpha = (
          (command[:, 0].abs() - self.run_width_start_m_s)
          / (self.run_width_end_m_s - self.run_width_start_m_s)
        ).clamp(0.0, 1.0)
        straight_min = self.min_width_m + run_alpha * (self.run_min_width_m - self.min_width_m)
      else:
        straight_min = self.min_width_m
      target_min = torch.where(straight, straight_min, self.turn_min_width_m)
      deficit = (target_min - dy).clamp_min(0.0) / self.width_scale_m
      cost = cost + self.width_weight * huber(deficit)

    if self.adduction_weight > 0:
      inward = joint[:, self.hip_roll] * self.inward_sign
      excess = (inward - self.max_adduction_rad).clamp_min(0.0) / self.adduction_scale_rad
      cost = cost + self.adduction_weight * straight * huber(excess).sum(-1)

    if self.abduction_weight > 0:
      outward = joint[:, self.hip_roll] * self.outward_sign
      excess = (outward - self.max_abduction_rad).clamp_min(0.0) / self.abduction_scale_rad
      cost = cost + self.abduction_weight * straight * huber(excess).sum(-1)

    if self.hip_yaw_weight > 0:
      excess = (hip_yaw.abs() - self.max_hip_yaw_rad).clamp_min(0.0) / self.hip_yaw_scale_rad
      cost = cost + self.hip_yaw_weight * straight * huber(excess).sum(-1)

    foot_yaw_signed = None
    if self.foot_yaw_weight > 0 or self.toe_in_weight > 0:
      foot_fwd_w = matrix_from_quat(orientations[:, self.feet])[..., :, 0]
      foot_fwd_local = quat_apply_inverse(
        heading[:, None].expand(-1, 2, -1).contiguous(), foot_fwd_w
      )
      fx = foot_fwd_local[..., 0]
      fy = foot_fwd_local[..., 1]
      safe_fx = fx + torch.where((fx.abs() + fy.abs()) < 1e-6, 1e-6, 0.0)
      foot_yaw_signed = torch.atan2(fy, safe_fx)

    if self.foot_yaw_weight > 0:
      foot_yaw = foot_yaw_signed.abs()
      excess = (foot_yaw - self.max_foot_yaw_rad).clamp_min(0.0) / self.foot_yaw_scale_rad
      cost = cost + self.foot_yaw_weight * straight * huber(excess).sum(-1)

    if self.toe_in_weight > 0:
      # G1 坐标下 left_hip_yaw < 0 / right_hip_yaw > 0 且 left_foot_yaw < 0 / right_foot_yaw > 0 为内八。
      hip_toe_in = hip_yaw * self.inward_sign
      foot_toe_in = foot_yaw_signed * self.inward_sign
      hip_exc = (hip_toe_in - self.max_toe_in_rad).clamp_min(0.0) / self.toe_in_scale_rad
      foot_exc = (foot_toe_in - self.max_toe_in_rad).clamp_min(0.0) / self.toe_in_scale_rad
      cost = cost + self.toe_in_weight * straight * (
        0.5 * huber(hip_exc).sum(-1) + 0.5 * huber(foot_exc).sum(-1)
      )

    if self.knee_bow_weight > 0:
      excess = (knee_excess - self.max_knee_excess_m).clamp_min(0.0) / self.knee_bow_scale_m
      cost = cost + self.knee_bow_weight * straight * huber(excess)

    if self.knee_inward_weight > 0:
      inward_exc = (-knee_excess - self.max_knee_inward_m).clamp_min(0.0) / self.knee_inward_scale_m
      cost = cost + self.knee_inward_weight * straight * huber(inward_exc)

    if self.leg_sym_weight > 0:
      asym = joint[:, self.left_sym] + joint[:, self.right_sym]
      excess = (asym.abs() - self.leg_sym_deadzone_rad).clamp_min(0.0) / self.leg_sym_scale_rad
      cost = cost + self.leg_sym_weight * straight * huber(excess).mean(-1)

    return cost

  def report(self):
    total = int(self.physical_samples.item())
    straight_n = int(self.physical_straight_samples.item())
    narrow = int(self.physical_narrow_steps.item())
    collision = int(self.physical_collision_steps.item())
    hy_exc = int(self.physical_hip_yaw_excess_steps.item())
    kb_exc = int(self.physical_knee_bow_steps.item())
    ki_exc = int(self.physical_knee_inward_steps.item())
    ti_exc = int(self.physical_toe_in_steps.item())
    mean_cm = (
      round(100.0 * self.physical_straight_dy_sum.item() / straight_n, 2)
      if straight_n
      else None
    )
    mean_knee_exc_cm = (
      round(100.0 * self.physical_straight_knee_excess_sum.item() / straight_n, 2)
      if straight_n
      else None
    )
    mean_abs_hy_deg = (
      round(math.degrees(self.physical_straight_abs_hip_yaw_sum.item() / straight_n), 2)
      if straight_n
      else None
    )
    return dict(
      width_weight=self.width_weight,
      min_width_m=self.min_width_m,
      turn_min_width_m=self.turn_min_width_m,
      width_scale_m=self.width_scale_m,
      adduction_weight=self.adduction_weight,
      max_adduction_deg=round(math.degrees(self.max_adduction_rad), 2),
      abduction_weight=self.abduction_weight,
      max_abduction_deg=round(math.degrees(self.max_abduction_rad), 2),
      hip_yaw_weight=self.hip_yaw_weight,
      max_hip_yaw_deg=round(math.degrees(self.max_hip_yaw_rad), 2),
      foot_yaw_weight=self.foot_yaw_weight,
      max_foot_yaw_deg=round(math.degrees(self.max_foot_yaw_rad), 2),
      knee_bow_weight=self.knee_bow_weight,
      max_knee_excess_m=self.max_knee_excess_m,
      knee_inward_weight=self.knee_inward_weight,
      max_knee_inward_m=self.max_knee_inward_m,
      toe_in_weight=self.toe_in_weight,
      max_toe_in_deg=round(math.degrees(self.max_toe_in_rad), 2),
      leg_sym_weight=self.leg_sym_weight,
      leg_sym_deadzone_deg=round(math.degrees(self.leg_sym_deadzone_rad), 2),
      straight_vy_max=self.straight_vy_max,
      straight_wz_max=self.straight_wz_max,
      physical_samples=total,
      physical_straight_samples=straight_n,
      mean_straight_width_cm=mean_cm,
      mean_knee_excess_cm=mean_knee_exc_cm,
      mean_abs_hip_yaw_deg=mean_abs_hy_deg,
      narrow_fraction=round(narrow / straight_n, 6) if straight_n else 0.0,
      collision_fraction=round(collision / total, 6) if total else 0.0,
      hip_yaw_excess_fraction=round(hy_exc / straight_n, 6) if straight_n else 0.0,
      knee_bow_fraction=round(kb_exc / straight_n, 6) if straight_n else 0.0,
      knee_inward_fraction=round(ki_exc / straight_n, 6) if straight_n else 0.0,
      toe_in_fraction=round(ti_exc / straight_n, 6) if straight_n else 0.0,
    )
