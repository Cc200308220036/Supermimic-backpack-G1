"""速度控制模式下的全速域直立护栏先验：防高速塌腰深蹲、大前倾与支撑膝长期弯折。"""

import math

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

from supermimic.tasks.gait_pose import FootSupportGeometry


class RunningPosturePrior(FootSupportGeometry):
  """对骨盆最低高度、速度自适应躯干前倾死区与高速支撑膝伸展施加带死区的温和约束。

  设计原则：正常站立与低速直立步行（pelvis_z≈0.775m、tp≤12°）与正常直立跑动（pelvis_z≈0.73~0.76m、
  st_kn≤42°）均严格处于死区内零惩罚；仅当策略退化为低重心深蹲跑、过度弯腰或支撑膝持续弯折时平滑拉回。
  """

  def __init__(self, joint_names, body_names, model, settings, device):
    super().__init__(body_names, model, device)

    def nonneg(key, default=0.0):
      val = float(settings.get(key, default))
      if not math.isfinite(val) or val < 0:
        raise ValueError(f"直立护栏先验参数 {key} 应为有限非负数")
      return val

    def pos(key, default):
      val = float(settings.get(key, default))
      if not math.isfinite(val) or val <= 0:
        raise ValueError(f"直立护栏先验尺度 {key} 应为正数")
      return val

    self.pelvis_height_weight = nonneg("pelvis_height_weight", 0.0)
    self.pelvis_min_z_base_m = pos("pelvis_min_z_base_m", 0.735)
    self.pelvis_min_z_speed_drop = nonneg("pelvis_min_z_speed_drop", 0.008)
    self.pelvis_min_z_floor_m = pos("pelvis_min_z_floor_m", 0.718)
    if self.pelvis_min_z_floor_m > self.pelvis_min_z_base_m:
      raise ValueError("骨盆高度下限底线 pelvis_min_z_floor_m 不应高于基准高度 pelvis_min_z_base_m")
    self.pelvis_z_scale_m = pos("pelvis_z_scale_m", 0.03)

    self.torso_pitch_weight = nonneg("torso_pitch_weight", 0.0)
    self.max_pitch_base_rad = math.radians(nonneg("max_pitch_base_deg", 12.0))
    self.max_pitch_speed_gain_rad = math.radians(nonneg("max_pitch_speed_gain_deg", 5.0))
    self.max_pitch_cap_rad = math.radians(pos("max_pitch_cap_deg", 22.0))
    if self.max_pitch_cap_rad < self.max_pitch_base_rad:
      raise ValueError("躯干前倾上限 max_pitch_cap_deg 不应小于基准前倾 max_pitch_base_deg")
    self.max_back_pitch_rad = math.radians(nonneg("max_back_pitch_deg", 8.0))
    self.pitch_scale_rad = pos("pitch_scale_rad", 0.12)

    self.stance_knee_weight = nonneg("stance_knee_weight", 0.0)
    self.stance_knee_min_cmd_m_s = nonneg("stance_knee_min_cmd_m_s", 0.60)
    self.stance_knee_ramp_m_s = pos("stance_knee_ramp_m_s", 0.20)
    self.max_stance_knee_rad = math.radians(pos("max_stance_knee_deg", 45.0))
    self.stance_knee_scale_rad = pos("stance_knee_scale_rad", 0.18)
    self.stance_sole_max_m = pos("stance_sole_max_m", 0.020)
    self.stance_sole_full_m = nonneg("stance_sole_full_m", 0.005)
    if self.stance_sole_max_m <= self.stance_sole_full_m:
      raise ValueError("支撑足高度门限 stance_sole_max_m 应大于 stance_sole_full_m")

    if (self.pelvis_height_weight + self.torso_pitch_weight + self.stance_knee_weight) <= 0:
      raise ValueError("直立护栏先验至少需要启用一项正权重")

    names = list(joint_names)
    bodies = list(body_names)
    self.pelvis = bodies.index("pelvis")
    self.torso = bodies.index("torso_link")
    self.knees = [names.index(f"{s}_knee_joint") for s in ("left", "right")]

    self.physical_samples = torch.zeros((), dtype=torch.long, device=device)
    self.physical_high_speed_samples = torch.zeros((), dtype=torch.long, device=device)
    self.physical_crouch_steps = torch.zeros((), dtype=torch.long, device=device)
    self.physical_pitch_excess_steps = torch.zeros((), dtype=torch.long, device=device)
    self.physical_stance_knee_excess_steps = torch.zeros((), dtype=torch.long, device=device)
    self.physical_pelvis_z_sum = torch.zeros((), dtype=torch.float64, device=device)
    self.physical_high_speed_pelvis_z_sum = torch.zeros((), dtype=torch.float64, device=device)

  def penalty(self, joint, positions, orientations, command, *, record_physical=False):
    def huber(x):
      return torch.nn.functional.smooth_l1_loss(x, torch.zeros_like(x), reduction="none")

    cmd_speed = torch.sqrt(
      command[:, 0].square()
      + command[:, 1].square()
      + (0.25 * command[:, 2]).square()
      + 1e-8
    )
    pelvis_z = positions[:, self.pelvis, 2]
    min_z = (self.pelvis_min_z_base_m - self.pelvis_min_z_speed_drop * cmd_speed).clamp_min(
      self.pelvis_min_z_floor_m
    )

    vertical = torch.zeros_like(positions[:, self.torso])
    vertical[:, 2] = 1.0
    torso_up = quat_apply_inverse(orientations[:, self.torso], vertical)
    # G1 躯干坐标系中前倾（绕 +Y 正转）时世界 +Z 投影到躯干 +X 为负，故 -torso_up[:, 0] 为正前倾。
    forward_pitch = torch.atan2(-torso_up[:, 0], torso_up[:, 2].clamp_min(1e-4))
    max_fwd_pitch = (
      self.max_pitch_base_rad + self.max_pitch_speed_gain_rad * cmd_speed
    ).clamp_max(self.max_pitch_cap_rad)

    heights = self.heights(positions, orientations) if self.stance_knee_weight > 0 else None

    if record_physical:
      with torch.no_grad():
        self.physical_samples.add_(len(pelvis_z))
        self.physical_pelvis_z_sum.add_(pelvis_z.double().sum())
        high = cmd_speed >= 0.80
        self.physical_high_speed_samples.add_(high.sum())
        self.physical_high_speed_pelvis_z_sum.add_(
          torch.where(high, pelvis_z.double(), 0.0).sum()
        )
        self.physical_crouch_steps.add_((pelvis_z < min_z).sum())
        pitch_over = (forward_pitch > max_fwd_pitch) | (forward_pitch < -self.max_back_pitch_rad)
        self.physical_pitch_excess_steps.add_(pitch_over.sum())
        if heights is not None:
          planted = heights <= self.stance_sole_max_m
          kn_over = planted & (joint[:, self.knees] > self.max_stance_knee_rad)
          self.physical_stance_knee_excess_steps.add_(
            ((cmd_speed >= self.stance_knee_min_cmd_m_s) & kn_over.any(dim=-1)).sum()
          )

    cost = pelvis_z.new_zeros(len(pelvis_z))

    if self.pelvis_height_weight > 0:
      deficit = (min_z - pelvis_z).clamp_min(0.0) / self.pelvis_z_scale_m
      cost = cost + self.pelvis_height_weight * huber(deficit)

    if self.torso_pitch_weight > 0:
      fwd_exc = (forward_pitch - max_fwd_pitch).clamp_min(0.0)
      back_exc = (-self.max_back_pitch_rad - forward_pitch).clamp_min(0.0)
      cost = cost + self.torso_pitch_weight * huber((fwd_exc + back_exc) / self.pitch_scale_rad)

    if self.stance_knee_weight > 0 and heights is not None:
      speed_gate = (
        (cmd_speed - self.stance_knee_min_cmd_m_s) / self.stance_knee_ramp_m_s
      ).clamp(0.0, 1.0)
      stance_gate = (
        (self.stance_sole_max_m - heights) / (self.stance_sole_max_m - self.stance_sole_full_m)
      ).clamp(0.0, 1.0)
      knee_exc = (joint[:, self.knees] - self.max_stance_knee_rad).clamp_min(0.0) / self.stance_knee_scale_rad
      cost = cost + self.stance_knee_weight * speed_gate * (stance_gate * huber(knee_exc)).sum(-1)

    return cost

  def report(self):
    total = int(self.physical_samples.item())
    high_n = int(self.physical_high_speed_samples.item())
    return dict(
      pelvis_height_weight=self.pelvis_height_weight,
      pelvis_min_z_base_m=self.pelvis_min_z_base_m,
      pelvis_min_z_floor_m=self.pelvis_min_z_floor_m,
      torso_pitch_weight=self.torso_pitch_weight,
      max_pitch_base_deg=round(math.degrees(self.max_pitch_base_rad), 2),
      max_pitch_cap_deg=round(math.degrees(self.max_pitch_cap_rad), 2),
      stance_knee_weight=self.stance_knee_weight,
      max_stance_knee_deg=round(math.degrees(self.max_stance_knee_rad), 2),
      physical_samples=total,
      mean_pelvis_z_m=round(self.physical_pelvis_z_sum.item() / total, 4) if total else None,
      high_speed_samples=high_n,
      mean_high_speed_pelvis_z_m=round(self.physical_high_speed_pelvis_z_sum.item() / high_n, 4) if high_n else None,
      crouch_fraction=round(int(self.physical_crouch_steps.item()) / total, 6) if total else 0.0,
      pitch_excess_fraction=round(int(self.physical_pitch_excess_steps.item()) / total, 6) if total else 0.0,
      stance_knee_excess_fraction=round(int(self.physical_stance_knee_excess_steps.item()) / total, 6) if total else 0.0,
    )
