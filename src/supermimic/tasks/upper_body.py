"""速度控制模式下的全局上肢自然姿态弱先验、防拧肩与反相摆臂耦合。"""

import math

import torch
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply_inverse,
  quat_conjugate,
  quat_mul,
  yaw_quat,
)


class UpperBodyPrior:
  """对肩部外展/拧转、肘部僵直、手掌翻转、腕部极端扭转、前伸偏置与步-臂反相摆臂施加带死区的温和约束。"""

  def __init__(self, joint_names, body_names, settings, device):
    def nonneg(key, default=0.0):
      val = float(settings.get(key, default))
      if not math.isfinite(val) or val < 0:
        raise ValueError(f"上肢先验参数 {key} 应为有限非负数")
      return val

    def pos(key, default):
      val = float(settings.get(key, default))
      if not math.isfinite(val) or val <= 0:
        raise ValueError(f"上肢先验尺度 {key} 应为正数")
      return val

    self.moving_cmd_min = nonneg("moving_cmd_min", 0.05)

    self.outward_weight = nonneg("outward_weight", 0.0)
    self.max_outward_rad = math.radians(nonneg("max_outward_deg", 20.0))
    self.outward_scale_rad = pos("outward_scale_rad", 0.15)

    self.shoulder_yaw_weight = nonneg("shoulder_yaw_weight", 0.0)
    self.max_shoulder_yaw_rad = math.radians(nonneg("max_shoulder_yaw_deg", 15.0))
    self.shoulder_yaw_scale_rad = pos("shoulder_yaw_scale_rad", 0.18)

    self.elbow_weight = nonneg("elbow_weight", 0.0)
    self.elbow_min_rad = math.radians(float(settings.get("elbow_min_deg", 25.0)))
    self.elbow_max_rad = math.radians(float(settings.get("elbow_max_deg", 72.0)))
    if not (
      math.isfinite(self.elbow_min_rad)
      and math.isfinite(self.elbow_max_rad)
      and self.elbow_min_rad < self.elbow_max_rad
    ):
      raise ValueError("上肢先验肘关节范围无效")
    self.walk_elbow_min_rad = math.radians(
      float(settings.get("walk_elbow_min_deg", math.degrees(self.elbow_min_rad)))
    )
    self.walk_elbow_max_rad = math.radians(
      float(settings.get("walk_elbow_max_deg", math.degrees(self.elbow_max_rad)))
    )
    if not (
      math.isfinite(self.walk_elbow_min_rad)
      and math.isfinite(self.walk_elbow_max_rad)
      and self.walk_elbow_min_rad < self.walk_elbow_max_rad
    ):
      raise ValueError("上肢先验行走肘关节范围无效")
    self.run_elbow_min_rad = math.radians(
      float(settings.get("run_elbow_min_deg", math.degrees(self.walk_elbow_min_rad)))
    )
    self.run_elbow_max_rad = math.radians(
      float(settings.get("run_elbow_max_deg", math.degrees(self.walk_elbow_max_rad)))
    )
    if not (
      math.isfinite(self.run_elbow_min_rad)
      and math.isfinite(self.run_elbow_max_rad)
      and self.run_elbow_min_rad < self.run_elbow_max_rad
    ):
      raise ValueError("上肢先验跑步肘关节范围无效")
    self.run_speed_start_m_s = nonneg("run_speed_start_m_s", 0.65)
    self.run_speed_end_m_s = pos("run_speed_end_m_s", 1.25)
    if self.run_speed_end_m_s <= self.run_speed_start_m_s:
      raise ValueError("上肢先验跑姿过渡终点 run_speed_end_m_s 应大于起点 run_speed_start_m_s")
    self.elbow_scale_rad = pos("elbow_scale_rad", 0.15)

    self.sh_pitch_mean_weight = nonneg("sh_pitch_mean_weight", 0.0)
    self.sh_pitch_mean_min_rad = math.radians(float(settings.get("sh_pitch_mean_min_deg", -4.0)))
    self.sh_pitch_mean_max_rad = math.radians(float(settings.get("sh_pitch_mean_max_deg", 14.0)))
    if not (
      math.isfinite(self.sh_pitch_mean_min_rad)
      and math.isfinite(self.sh_pitch_mean_max_rad)
      and self.sh_pitch_mean_min_rad < self.sh_pitch_mean_max_rad
    ):
      raise ValueError("上肢先验双肩俯仰均值范围无效")
    self.run_sh_pitch_mean_min_rad = math.radians(
      float(settings.get("run_sh_pitch_mean_min_deg", math.degrees(self.sh_pitch_mean_min_rad)))
    )
    self.run_sh_pitch_mean_max_rad = math.radians(
      float(settings.get("run_sh_pitch_mean_max_deg", math.degrees(self.sh_pitch_mean_max_rad)))
    )
    if not (
      math.isfinite(self.run_sh_pitch_mean_min_rad)
      and math.isfinite(self.run_sh_pitch_mean_max_rad)
      and self.run_sh_pitch_mean_min_rad < self.run_sh_pitch_mean_max_rad
    ):
      raise ValueError("上肢先验跑步双肩俯仰均值范围无效")
    self.sh_pitch_mean_scale_rad = pos("sh_pitch_mean_scale_rad", 0.15)

    self.arm_swing_weight = nonneg("arm_swing_weight", 0.0)
    self.arm_swing_gain = nonneg("arm_swing_gain_rad_per_m", 1.1)
    self.arm_swing_max_rad = math.radians(pos("arm_swing_max_deg", 35.0))
    self.arm_swing_deadzone_rad = math.radians(nonneg("arm_swing_deadzone_deg", 6.0))
    self.arm_swing_scale_rad = pos("arm_swing_scale_rad", 0.18)

    self.hand_ori_weight = nonneg("hand_ori_weight", 0.0)
    self.palm_inward_min = float(settings.get("palm_inward_min", 0.55))
    self.thumb_forward_min = float(settings.get("thumb_forward_min", 0.40))
    self.run_thumb_weight_scale = nonneg("run_thumb_weight_scale", 1.0)
    if self.run_thumb_weight_scale > 1.0:
      raise ValueError("跑步段拇指朝向权重缩放 run_thumb_weight_scale 应在 [0, 1] 内")
    self.hand_ori_scale = pos("hand_ori_scale", 0.30)

    self.wrist_joint_weight = nonneg("wrist_joint_weight", 0.0)
    self.wrist_limits = torch.tensor(
      [
        math.radians(nonneg("max_wrist_roll_deg", 40.0)),
        math.radians(nonneg("max_wrist_pitch_deg", 18.0)),
        math.radians(nonneg("max_wrist_yaw_deg", 18.0)),
      ],
      dtype=torch.float32,
      device=device,
    )
    self.wrist_scale_rad = pos("wrist_scale_rad", 0.20)

    self.symmetry_weight = nonneg("symmetry_weight", 0.0)
    self.symmetry_deadzone_rad = math.radians(nonneg("symmetry_deadzone_deg", 8.0))
    self.symmetry_scale_rad = pos("symmetry_scale_rad", 0.20)
    self.shoulder_yaw_sym_weight = nonneg(
      "shoulder_yaw_sym_weight", self.symmetry_weight if self.shoulder_yaw_weight > 0 else 0.0
    )
    self.elbow_sym_weight = nonneg("elbow_sym_weight", 0.0)
    self.elbow_sym_deadzone_rad = math.radians(
      nonneg("elbow_sym_deadzone_deg", math.degrees(self.symmetry_deadzone_rad))
    )
    # 全向平移（侧移/倒走/斜走）上肢防抬手与对称可选护栏，默认关闭 100% 向后兼容。
    self.omni_sym_enabled = bool(settings.get("omni_sym_enabled", False))
    # 开启 sym_omni_only 时，瞬时左右对称约束（含 elbow_sym / sh_yaw_sym / wrist_sym）
    # 仅在站立/侧移/倒走/斜走生效，前走与奔跑彻底释放自然反相屈肘与摆臂动态。
    self.sym_omni_only = bool(settings.get("sym_omni_only", False))
    self.omni_sh_pitch_weight = nonneg("omni_sh_pitch_weight", 0.0)
    self.max_side_sh_pitch_rad = math.radians(nonneg("max_side_sh_pitch_deg", 22.0))
    self.max_rev_sh_pitch_rad = math.radians(nonneg("max_rev_sh_pitch_deg", 28.0))
    self.omni_sh_pitch_scale_rad = pos("omni_sh_pitch_scale_rad", 0.15)
    # 温和自适应死区腰部护栏（死区内零惩罚，不锁死自然扭腰，仅切掉大幅甩腰/歪腰），默认 0 向后兼容。
    self.waist_roll_weight = nonneg("waist_roll_weight", 0.0)
    self.max_waist_roll_rad = math.radians(nonneg("max_waist_roll_deg", 5.0))
    self.waist_yaw_weight = nonneg("waist_yaw_weight", 0.0)
    self.walk_max_waist_yaw_rad = math.radians(nonneg("walk_max_waist_yaw_deg", 6.0))
    self.run_max_waist_yaw_rad = math.radians(nonneg("run_max_waist_yaw_deg", 12.0))
    self.waist_scale_rad = pos("waist_scale_rad", 0.12)

    names = list(joint_names)
    bodies = list(body_names)
    self.pelvis = bodies.index("pelvis")
    self.torso = bodies.index("torso_link")
    self.feet = [bodies.index(f"{s}_ankle_roll_link") for s in ("left", "right")]
    self.hands = [bodies.index(f"{s}_wrist_yaw_link") for s in ("left", "right")]
    self.shoulder_pitch = [names.index(f"{s}_shoulder_pitch_joint") for s in ("left", "right")]
    self.shoulder_roll = [names.index(f"{s}_shoulder_roll_joint") for s in ("left", "right")]
    self.shoulder_yaw = [names.index(f"{s}_shoulder_yaw_joint") for s in ("left", "right")]
    self.elbows = [names.index(f"{s}_elbow_joint") for s in ("left", "right")]
    self.waist_yaw_idx = names.index("waist_yaw_joint") if "waist_yaw_joint" in names else None
    self.waist_roll_idx = names.index("waist_roll_joint") if "waist_roll_joint" in names else None
    self.left_wrist = [
      names.index(f"left_wrist_{axis}_joint") for axis in ("roll", "pitch", "yaw")
    ]
    self.right_wrist = [
      names.index(f"right_wrist_{axis}_joint") for axis in ("roll", "pitch", "yaw")
    ]
    self.outward_sign = torch.tensor([1.0, -1.0], dtype=torch.float32, device=device)
    # 左右镜像下：shoulder_roll、wrist_roll、wrist_yaw 符号相反（和应近零），wrist_pitch 同号（差应近零）。
    self.left_sym = [self.shoulder_roll[0], *self.left_wrist]
    self.right_sym = [self.shoulder_roll[1], *self.right_wrist]
    self.sym_right_sign = torch.tensor(
      [1.0, 1.0, -1.0, 1.0], dtype=torch.float32, device=device
    )

    self.physical_moving_samples = torch.zeros((), dtype=torch.long, device=device)
    self.physical_sh_yaw_excess = torch.zeros((), dtype=torch.long, device=device)
    self.physical_moving_abs_sh_yaw_sum = torch.zeros((), dtype=torch.float64, device=device)
    self.physical_moving_elbow_sum = torch.zeros((), dtype=torch.float64, device=device)
    self.physical_moving_abs_waist_roll_sum = torch.zeros((), dtype=torch.float64, device=device)
    self.physical_moving_abs_waist_yaw_sum = torch.zeros((), dtype=torch.float64, device=device)

  def penalty(self, joint, orientations, command, positions=None, *, record_physical=False):
    def huber(x):
      return torch.nn.functional.smooth_l1_loss(x, torch.zeros_like(x), reduction="none")

    cmd_speed = torch.sqrt(
      command[:, 0].square()
      + command[:, 1].square()
      + (0.25 * command[:, 2]).square()
      + 1e-8
    )
    moving = cmd_speed > self.moving_cmd_min
    straight = (command[:, 1].abs() <= 0.05) & (command[:, 2].abs() <= 0.10)
    straight_moving = straight & (command[:, 0].abs() >= 0.08)
    omni_trans = moving & (command[:, 2].abs() <= 0.15)
    pitch_mean_gate = (straight_moving | omni_trans) if self.omni_sym_enabled else straight_moving
    if self.sym_omni_only:
      fwd_straight = (command[:, 0] > 0.05) & (command[:, 1].abs() <= 0.05) & (command[:, 2].abs() <= 0.15)
      omni_non_fwd = omni_trans & ~fwd_straight
      sym_gate = (~moving) | omni_non_fwd
      sym_moving_gate = omni_non_fwd
    else:
      sym_gate = (straight | omni_trans) if self.omni_sym_enabled else straight
      sym_moving_gate = pitch_mean_gate

    if record_physical:
      with torch.no_grad():
        self.physical_moving_samples.add_(moving.sum())
        sh_y = joint[:, self.shoulder_yaw].abs()
        self.physical_sh_yaw_excess.add_(
          (moving & (sh_y.amax(dim=-1) > self.max_shoulder_yaw_rad)).sum()
        )
        self.physical_moving_abs_sh_yaw_sum.add_(
          torch.where(moving, sh_y.mean(dim=-1).double(), 0.0).sum()
        )
        elb_mean = joint[:, self.elbows].mean(dim=-1)
        self.physical_moving_elbow_sum.add_(
          torch.where(moving, elb_mean.double(), 0.0).sum()
        )
        if self.waist_roll_idx is not None:
          self.physical_moving_abs_waist_roll_sum.add_(
            torch.where(moving, joint[:, self.waist_roll_idx].abs().double(), 0.0).sum()
          )
        if self.waist_yaw_idx is not None:
          self.physical_moving_abs_waist_yaw_sum.add_(
            torch.where(moving, joint[:, self.waist_yaw_idx].abs().double(), 0.0).sum()
          )

    cost = joint.new_zeros(len(joint))

    if self.outward_weight > 0:
      outward = joint[:, self.shoulder_roll] * self.outward_sign
      excess = (outward - self.max_outward_rad).clamp_min(0.0) / self.outward_scale_rad
      cost = cost + self.outward_weight * huber(excess).sum(-1)

    if self.shoulder_yaw_weight > 0:
      sh_yaw = joint[:, self.shoulder_yaw].abs()
      excess = (sh_yaw - self.max_shoulder_yaw_rad).clamp_min(0.0) / self.shoulder_yaw_scale_rad
      cost = cost + self.shoulder_yaw_weight * moving * huber(excess).sum(-1)

    run_alpha = (
      (cmd_speed - self.run_speed_start_m_s)
      / (self.run_speed_end_m_s - self.run_speed_start_m_s)
    ).clamp(0.0, 1.0)

    if self.elbow_weight > 0:
      elbow = joint[:, self.elbows]
      mov_lo = self.walk_elbow_min_rad + run_alpha * (
        self.run_elbow_min_rad - self.walk_elbow_min_rad
      )
      mov_hi = self.walk_elbow_max_rad + run_alpha * (
        self.run_elbow_max_rad - self.walk_elbow_max_rad
      )
      lo = torch.where(moving, mov_lo, self.elbow_min_rad)[:, None]
      hi = torch.where(moving, mov_hi, self.elbow_max_rad)[:, None]
      excess = ((lo - elbow).clamp_min(0.0) + (elbow - hi).clamp_min(0.0)) / self.elbow_scale_rad
      cost = cost + self.elbow_weight * huber(excess).sum(-1)

    if self.sh_pitch_mean_weight > 0:
      sh_p_mean = 0.5 * (joint[:, self.shoulder_pitch[0]] + joint[:, self.shoulder_pitch[1]])
      sp_lo = self.sh_pitch_mean_min_rad + run_alpha * (
        self.run_sh_pitch_mean_min_rad - self.sh_pitch_mean_min_rad
      )
      sp_hi = self.sh_pitch_mean_max_rad + run_alpha * (
        self.run_sh_pitch_mean_max_rad - self.sh_pitch_mean_max_rad
      )
      excess = (
        (sp_lo - sh_p_mean).clamp_min(0.0)
        + (sh_p_mean - sp_hi).clamp_min(0.0)
      ) / self.sh_pitch_mean_scale_rad
      cost = cost + self.sh_pitch_mean_weight * pitch_mean_gate * huber(excess)

    if self.omni_sh_pitch_weight > 0:
      side_move = (command[:, 1].abs() > 0.05) & (command[:, 0].abs() <= 0.15) & (command[:, 2].abs() <= 0.15)
      rev_move = (command[:, 0] < -0.08) & (command[:, 1].abs() <= 0.05) & (command[:, 2].abs() <= 0.10)
      sh_p_abs = joint[:, self.shoulder_pitch].abs()
      side_exc = (sh_p_abs - self.max_side_sh_pitch_rad).clamp_min(0.0) / self.omni_sh_pitch_scale_rad
      rev_exc = (sh_p_abs - self.max_rev_sh_pitch_rad).clamp_min(0.0) / self.omni_sh_pitch_scale_rad
      cost = cost + self.omni_sh_pitch_weight * (
        side_move * huber(side_exc).sum(-1) + rev_move * huber(rev_exc).sum(-1)
      )

    if self.arm_swing_weight > 0 and positions is not None:
      heading = yaw_quat(orientations[:, self.pelvis])
      foot_diff = positions[:, self.feet[0]] - positions[:, self.feet[1]]
      foot_dx = quat_apply_inverse(heading, foot_diff)[:, 0].detach()
      # 左脚在前 (foot_dx > 0) -> 右臂前摆 (right_sh_p < 0)、左臂后摆 (left_sh_p > 0)，差值同号。
      target_diff = (self.arm_swing_gain * foot_dx).clamp(
        -self.arm_swing_max_rad, self.arm_swing_max_rad
      )
      arm_diff = joint[:, self.shoulder_pitch[0]] - joint[:, self.shoulder_pitch[1]]
      err = ((arm_diff - target_diff).abs() - self.arm_swing_deadzone_rad).clamp_min(0.0)
      cost = cost + self.arm_swing_weight * straight_moving * huber(err / self.arm_swing_scale_rad)

    if self.hand_ori_weight > 0:
      torso_q = orientations[:, self.torso]
      rel_q = quat_mul(
        quat_conjugate(torso_q)[:, None].expand(-1, 2, -1).contiguous(),
        orientations[:, self.hands],
      )
      rot = matrix_from_quat(rel_q)
      # G1 左右腕坐标系在自然下垂时，+Y 在躯干 +Y 方向（双手掌心均朝内），+Z 在躯干 +X 方向（拇指朝前）。
      palm_deficit = (self.palm_inward_min - rot[..., 1, 1]).clamp_min(0.0)
      thumb_deficit = (self.thumb_forward_min - rot[..., 0, 2]).clamp_min(0.0)
      thumb_scale = (1.0 - run_alpha * (1.0 - self.run_thumb_weight_scale))[:, None]
      ori_err = (
        huber(palm_deficit / self.hand_ori_scale)
        + thumb_scale * huber(thumb_deficit / self.hand_ori_scale)
      )
      cost = cost + self.hand_ori_weight * ori_err.sum(-1)

    if self.wrist_joint_weight > 0:
      lw = joint[:, self.left_wrist]
      rw = joint[:, self.right_wrist]
      l_excess = (lw.abs() - self.wrist_limits).clamp_min(0.0) / self.wrist_scale_rad
      r_excess = (rw.abs() - self.wrist_limits).clamp_min(0.0) / self.wrist_scale_rad
      cost = cost + self.wrist_joint_weight * (
        huber(l_excess).mean(-1) + huber(r_excess).mean(-1)
      )

    if self.symmetry_weight > 0:
      asym = joint[:, self.left_sym] + self.sym_right_sign * joint[:, self.right_sym]
      excess = (asym.abs() - self.symmetry_deadzone_rad).clamp_min(0.0) / self.symmetry_scale_rad
      cost = cost + self.symmetry_weight * sym_gate * huber(excess).mean(-1)

    if self.shoulder_yaw_sym_weight > 0:
      yaw_asym = joint[:, self.shoulder_yaw[0]] + joint[:, self.shoulder_yaw[1]]
      excess = (yaw_asym.abs() - self.symmetry_deadzone_rad).clamp_min(0.0) / self.symmetry_scale_rad
      cost = cost + self.shoulder_yaw_sym_weight * sym_moving_gate * huber(excess)

    if self.elbow_sym_weight > 0:
      elbow_asym = joint[:, self.elbows[0]] - joint[:, self.elbows[1]]
      excess = (elbow_asym.abs() - self.elbow_sym_deadzone_rad).clamp_min(0.0) / self.symmetry_scale_rad
      cost = cost + self.elbow_sym_weight * sym_gate * huber(excess)

    if self.waist_roll_weight > 0 and self.waist_roll_idx is not None:
      wr_exc = (joint[:, self.waist_roll_idx].abs() - self.max_waist_roll_rad).clamp_min(0.0) / self.waist_scale_rad
      cost = cost + self.waist_roll_weight * huber(wr_exc)

    if self.waist_yaw_weight > 0 and self.waist_yaw_idx is not None:
      max_wy = self.walk_max_waist_yaw_rad + run_alpha * (
        self.run_max_waist_yaw_rad - self.walk_max_waist_yaw_rad
      )
      wy_exc = (joint[:, self.waist_yaw_idx].abs() - max_wy).clamp_min(0.0) / self.waist_scale_rad
      cost = cost + self.waist_yaw_weight * huber(wy_exc)

    return cost

  def report(self):
    mov_n = int(self.physical_moving_samples.item())
    yaw_exc = int(self.physical_sh_yaw_excess.item())
    mean_sh_yaw = (
      round(math.degrees(self.physical_moving_abs_sh_yaw_sum.item() / mov_n), 2)
      if mov_n
      else None
    )
    mean_elbow = (
      round(math.degrees(self.physical_moving_elbow_sum.item() / mov_n), 2)
      if mov_n
      else None
    )
    return dict(
      outward_weight=self.outward_weight,
      max_outward_deg=round(math.degrees(self.max_outward_rad), 2),
      shoulder_yaw_weight=self.shoulder_yaw_weight,
      max_shoulder_yaw_deg=round(math.degrees(self.max_shoulder_yaw_rad), 2),
      elbow_weight=self.elbow_weight,
      elbow_range_deg=[
        round(math.degrees(self.elbow_min_rad), 2),
        round(math.degrees(self.elbow_max_rad), 2),
      ],
      walk_elbow_range_deg=[
        round(math.degrees(self.walk_elbow_min_rad), 2),
        round(math.degrees(self.walk_elbow_max_rad), 2),
      ],
      run_elbow_range_deg=[
        round(math.degrees(self.run_elbow_min_rad), 2),
        round(math.degrees(self.run_elbow_max_rad), 2),
      ],
      sh_pitch_mean_weight=self.sh_pitch_mean_weight,
      sh_pitch_mean_range_deg=[
        round(math.degrees(self.sh_pitch_mean_min_rad), 2),
        round(math.degrees(self.sh_pitch_mean_max_rad), 2),
      ],
      arm_swing_weight=self.arm_swing_weight,
      arm_swing_gain_rad_per_m=self.arm_swing_gain,
      arm_swing_deadzone_deg=round(math.degrees(self.arm_swing_deadzone_rad), 2),
      hand_ori_weight=self.hand_ori_weight,
      palm_inward_min=self.palm_inward_min,
      thumb_forward_min=self.thumb_forward_min,
      wrist_joint_weight=self.wrist_joint_weight,
      symmetry_weight=self.symmetry_weight,
      shoulder_yaw_sym_weight=self.shoulder_yaw_sym_weight,
      elbow_sym_weight=self.elbow_sym_weight,
      symmetry_deadzone_deg=round(math.degrees(self.symmetry_deadzone_rad), 2),
      physical_moving_samples=mov_n,
      mean_moving_abs_sh_yaw_deg=mean_sh_yaw,
      mean_moving_elbow_deg=mean_elbow,
      mean_moving_abs_waist_roll_deg=round(math.degrees(self.physical_moving_abs_waist_roll_sum.item() / mov_n), 2) if mov_n and self.waist_roll_idx is not None else None,
      mean_moving_abs_waist_yaw_deg=round(math.degrees(self.physical_moving_abs_waist_yaw_sum.item() / mov_n), 2) if mov_n and self.waist_yaw_idx is not None else None,
      sh_yaw_excess_fraction=round(yaw_exc / mov_n, 6) if mov_n else 0.0,
    )
