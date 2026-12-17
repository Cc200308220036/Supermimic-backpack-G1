"""Gait pose rewards on reference frames with matching support."""

import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import (
  quat_apply_inverse,
  quat_conjugate,
  quat_mul,
  yaw_quat,
)


class FootSupportGeometry:
  planted_speed_max = 0.10
  swing_speed_min = 0.15

  def __init__(self, body_names, model, device):
    sides = ("left", "right")
    self.feet = [body_names.index(f"{s}_ankle_roll_link") for s in sides]
    endpoints, radii = [], []
    for side in sides:
      foot = model.body(f"robot/{side}_ankle_roll_link").id
      points, radius = [], []
      for i in range(model.ngeom):
        if (
          model.geom_bodyid[i] != foot
          or not model.geom_contype[i]
          and not model.geom_conaffinity[i]
        ):
          continue
        if model.geom_type[i] != mujoco.mjtGeom.mjGEOM_CAPSULE:
          raise ValueError("Expected foot collision capsules")
        mat = np.empty(9)
        mujoco.mju_quat2Mat(mat, model.geom_quat[i])
        axis = mat.reshape(3, 3)[:, 2] * model.geom_size[i, 1]
        points.extend((model.geom_pos[i] - axis, model.geom_pos[i] + axis))
        radius.extend([model.geom_size[i, 0]] * 2)
      if not points:
        raise ValueError(f"No collision capsules on {side} foot")
      endpoints.append(points)
      radii.append(radius)
    self.points = torch.as_tensor(
      np.array(endpoints), dtype=torch.float32, device=device
    )
    self.radii = torch.tensor(radii, dtype=torch.float32, device=device)

  def heights(self, positions, orientations):
    q = orientations[:, self.feet]
    up = torch.zeros_like(q[..., 1:])
    up[..., 2] = 1
    local_up = quat_apply_inverse(q, up)
    return positions[:, self.feet, 2] + (
      (self.points * local_up.unsqueeze(-2)).sum(-1) - self.radii
    ).amin(-1)

  def contact_phase(self, positions, orientations, velocities):
    """Estimate left, right, or double support from sole height and foot speed."""
    return self._contact_phase(self.heights(positions, orientations), velocities)

  def _contact_phase(self, height, velocities):
    speed = torch.sqrt(velocities[:, self.feet, :2].square().sum(-1) + 1e-8)
    planted = (height <= 0.006) & (speed <= self.planted_speed_max)
    swing = (height >= 0.012) | (speed >= self.swing_speed_min)
    phase = planted[:, 0].long() + 2 * planted[:, 1].long()
    confident = (planted | swing).all(dim=1) & (phase > 0)
    return torch.where(confident, phase, -1)


class GaitPoseReward(FootSupportGeometry):
  def __init__(self, reference, body_names, model, targets_file, weight):
    self.reference = reference
    self.weight = weight
    motion = reference.motion
    device = motion.joint_pos.device
    super().__init__(body_names, model, device)
    self.joints = [
      motion.fk.joint_names.index(f"{side}_{joint}_joint")
      for side in ("left", "right")
      for joint in ("hip_pitch", "knee")
    ]
    self.phase = torch.zeros(motion.time_step_total, dtype=torch.uint8, device=device)
    self.physical_matches = torch.zeros((), dtype=torch.long, device=device)
    clip_ids = {name: idx for idx, name in enumerate(motion.motion_names)}
    ends = motion.motion_ends.tolist()
    intervals = json.loads(Path(targets_file).read_text())["intervals"]
    indices = []
    for name, ranges in intervals.items():
      i = clip_ids[name]
      start = ends[i - 1] if i else 0
      for lo, hi in ranges:
        if not 0 <= lo < hi <= ends[i] - start:
          raise ValueError(f"Invalid gait interval for {name}")
        indices.append(torch.arange(start + lo, start + hi))
    if not indices:
      raise ValueError("Empty gait target data")
    for frames in torch.cat(indices).to(device).split(2048):
      pos, quat, _, _ = motion.body_state(frames)
      self.phase[frames] = self.support(pos, quat)
    count = self.phase.count_nonzero().item()
    if count == 0:
      raise ValueError("Gait targets contain no single-support frames")
    print(
      f"[INFO] Gait pose weight {weight}, single-support reference frames {count}",
      flush=True,
    )

  def support(self, positions, orientations):
    left, right = self.heights(positions, orientations).unbind(-1)
    # Ambiguous transitions, double support and both feet airborne get label zero.
    return ((left <= 0.025) & (right >= 0.04)).byte() + 2 * (
      (right <= 0.025) & (left >= 0.04)
    ).byte()

  def penalty(
    self, joint, positions, orientations, frames, windows, age, reference_rows,
    record_physical=False,
  ):
    expected = self.phase[frames]
    matched = (
      reference_rows
      & (expected != 0)
      & (expected == self.support(positions, orientations))
      & (frames >= self.reference.start_frames[windows] + 12)
      & (frames + 12 < self.reference.windows[windows, 1])
      & (age >= 12)
    )
    if record_physical:
      self.physical_matches.add_(matched.sum())
    target = self.reference.motion.joint_pos[frames[:, None], self.joints]
    error = (joint[:, self.joints] - target).square().mean(-1)
    return self.weight * matched * (-torch.expm1(-error / 0.35**2))


class SupportPoseReward(FootSupportGeometry):
  """Compare the imagined support pose with a speed- and phase-matched frame."""

  def __init__(
    self,
    command,
    model,
    weight,
    pelvis_foot_weight=0.0,
    upper_body_pose_weight=0.0,
    waist_pose_weight=0.0,
    *,
    full_leg_joints=False,
    sole_height_scale=0.04,
    swing_leg_weight=0.0,
    planted_speed_max=0.10,
    swing_speed_min=0.15,
    max_speed_m_s=0.50,
  ):
    motion = command.motion
    device = motion.joint_pos.device
    super().__init__(command.cfg.body_names, model, device)
    self.weight = weight
    self.pelvis_foot_weight = pelvis_foot_weight
    self.upper_body_pose_weight = upper_body_pose_weight
    self.waist_pose_weight = float(waist_pose_weight)
    self.full_leg_joints = bool(full_leg_joints)
    self.sole_height_scale = float(sole_height_scale)
    self.swing_leg_weight = float(swing_leg_weight)
    self.planted_speed_max = float(planted_speed_max)
    self.swing_speed_min = float(swing_speed_min)
    self.max_speed_m_s = float(max_speed_m_s)
    if not np.isfinite(self.max_speed_m_s) or self.max_speed_m_s < 0.15:
      raise ValueError("支撑姿态参考速度上限 max_speed_m_s 应不小于 0.15 m/s")
    if self.sole_height_scale <= 0 or not np.isfinite(self.sole_height_scale):
      raise ValueError("脚底高度误差尺度 sole_height_scale 应为正数")
    if self.swing_leg_weight < 0 or not np.isfinite(self.swing_leg_weight):
      raise ValueError("摆动腿参考权重 swing_leg_weight 应为有限非负数")
    if not (
      np.isfinite(self.planted_speed_max)
      and np.isfinite(self.swing_speed_min)
      and 0 < self.planted_speed_max < self.swing_speed_min
    ):
      raise ValueError("支撑/摆动速度门限无效")
    if pelvis_foot_weight:
      self.pelvis = command.cfg.body_names.index("pelvis")
    if upper_body_pose_weight:
      self.torso = command.torso
      self.hands = [
        command.cfg.body_names.index(f"{s}_wrist_yaw_link") for s in ("left", "right")
      ]
      self.arm_bodies = [
        command.cfg.body_names.index(f"{s}_{link}")
        for s in ("left", "right")
        for link in ("elbow_link", "wrist_yaw_link")
      ]
      self.arm_joints = [
        i
        for i, name in enumerate(motion.fk.joint_names)
        if any(part in name for part in ("shoulder", "elbow", "wrist"))
      ]
      if len(self.arm_joints) != 14:
        raise ValueError("上肢参考奖励需要十四个肩肘腕关节")
    if self.waist_pose_weight > 0:
      self.waist_joints = [
        motion.fk.joint_names.index(f"waist_{ax}_joint") for ax in ("yaw", "roll", "pitch")
      ]
    leg_names = (
      ("hip_pitch", "hip_roll", "hip_yaw", "knee")
      if self.full_leg_joints
      else ("hip_pitch", "knee")
    )
    self.joints_per_leg = len(leg_names)
    self.joints = [
      motion.fk.joint_names.index(f"{side}_{joint}_joint")
      for side in ("left", "right")
      for joint in leg_names
    ]
    self.leg_joint_scales = torch.tensor(
      [0.20 if j in ("hip_roll", "hip_yaw") else 0.25 for j in leg_names],
      dtype=torch.float32,
      device=device,
    )
    frames = torch.cat([
      torch.arange(lo, hi, device=device)
      for lo, hi in command.natural.support_pose_intervals
    ]).unique(sorted=True)
    self.offsets = torch.arange(-9, 10, 3, device=device)
    self.lookup = torch.full((motion.time_step_total,), -1, device=device, dtype=torch.int32)
    self.lookup[frames] = torch.arange(len(frames), device=device, dtype=torch.int32)
    self.target_joint = motion.joint_pos[frames][:, self.joints].reshape(-1, 2, self.joints_per_leg)
    if upper_body_pose_weight:
      self.target_arm_joint = motion.joint_pos[frames][:, self.arm_joints]
    if self.waist_pose_weight > 0:
      self.target_waist_joint = motion.joint_pos[frames][:, self.waist_joints]
    phases, ups, speeds = [], [], []
    placement = []
    hand_quats, arm_positions = [], []
    for part in frames.split(2048):
      pos, ori, vel, _ = motion.body_state(part)
      heights = self.heights(pos, ori)
      phases.append(self._contact_phase(heights, vel))
      if pelvis_foot_weight:
        placement.append(self._placement(pos, ori, heights))
      if upper_body_pose_weight:
        hq, ap = self._upper_body_geometry(pos, ori)
        hand_quats.append(hq)
        arm_positions.append(ap)
      vertical = torch.zeros_like(pos[:, command.torso])
      vertical[:, 2] = 1
      ups.append(quat_apply_inverse(ori[:, command.torso], vertical)[:, :2])
      heading = yaw_quat(motion.root_quat_w[part])
      speeds.append(quat_apply_inverse(heading, motion.root_lin_vel_w[part])[:, 0])
    self.phase = torch.cat(phases)
    self.target_up = torch.cat(ups)
    self.speed = torch.cat(speeds)
    if pelvis_foot_weight:
      self.target_placement = torch.cat(placement)
    if upper_body_pose_weight:
      self.target_hand_quat = torch.cat(hand_quats)
      self.target_arm_pos = torch.cat(arm_positions)
    self.total = torch.zeros((), device=device, dtype=torch.long)
    self.matched = self.total.clone()
    self.reference_frames = int(
      ((self.phase > 0) & (self.speed >= 0.05) & (self.speed <= self.max_speed_m_s + 0.10)).sum()
    )
    if not self.reference_frames:
      raise ValueError("参考库缺少步相和前速明确的支撑姿态")

  def _upper_body_geometry(self, positions, orientations):
    torso_pos = positions[:, self.torso]
    torso_quat = orientations[:, self.torso]
    hand_rel_quat = quat_mul(
      quat_conjugate(torso_quat)[:, None].expand(-1, 2, -1).contiguous(),
      orientations[:, self.hands],
    )
    arm_rel_pos = quat_apply_inverse(
      torso_quat[:, None].expand(-1, len(self.arm_bodies), -1).contiguous(),
      positions[:, self.arm_bodies] - torso_pos[:, None],
    )
    return hand_rel_quat, arm_rel_pos

  def _placement(self, positions, orientations, heights):
    pelvis_pos = positions[:, self.pelvis]
    pelvis_quat = orientations[:, self.pelvis]
    vertical = torch.zeros_like(pelvis_pos)
    vertical[:, 2] = 1
    pelvis_up = quat_apply_inverse(pelvis_quat, vertical)[:, :2]
    heading = yaw_quat(pelvis_quat)[:, None].expand(-1, 2, -1)
    offsets = quat_apply_inverse(heading, positions[:, self.feet] - pelvis_pos[:, None])
    # Compare step length and width in the pelvis heading frame. Use collision
    # sole height, including during swing, to measure clearance from the floor.
    feet = torch.cat((offsets[..., :2] / 0.10, heights[..., None] / self.sole_height_scale), dim=-1)
    return torch.cat((pelvis_pos[:, 2:3] / 0.05, pelvis_up / 0.20, feet.flatten(1)), dim=1)

  def reward(self, joint, torso_up, positions, orientation, foot_velocity, speed, command,
             anchor, start, end, aligned):
    heights = self.heights(positions, orientation)
    with torch.no_grad():
      vx, vy, wz = command.unbind(-1)
      phase = self._contact_phase(heights, foot_velocity)
      trial = anchor[:, None] + self.offsets
      in_clip = (trial >= start[:, None]) & (trial < end[:, None])
      lookup = self.lookup[trial.clamp(0, len(self.lookup) - 1)].long()
      rows = lookup.clamp_min(0)
      target_speed = self.speed[rows]
      close_to_actual = (target_speed - speed[:, None]).abs()
      tolerance = (0.20 * vx).clamp_min(0.05)
      eligible = (
        aligned & (vx >= 0.10 - 1e-6) & (vx <= self.max_speed_m_s + 1e-6)
        & (vy.abs() <= 0.05) & (wz.abs() <= 0.10) & (self.lookup[anchor] >= 0)
      )
      valid = (
        eligible[:, None] & (phase[:, None] > 0) & (phase[:, None] == self.phase[rows])
        & in_clip & (lookup >= 0) & (target_speed >= 0.05)
        & (close_to_actual <= tolerance[:, None])
        & ((target_speed - vx[:, None]).abs() <= tolerance[:, None])
      )
      cost = close_to_actual / tolerance[:, None] + 0.025 * self.offsets.abs()
      choice = cost.masked_fill(~valid, torch.inf).argmin(dim=1, keepdim=True)
      chosen = rows.gather(1, choice).squeeze(1)
      matched = valid.any(1)
      support = torch.stack(((phase & 1) > 0, (phase & 2) > 0), 1)
      self.total.add_(eligible.sum())
      self.matched.add_(matched.sum())
    delta = (
      joint[:, self.joints].reshape(-1, 2, self.joints_per_leg) - self.target_joint[chosen]
    ) / self.leg_joint_scales
    if self.swing_leg_weight > 0:
      leg_weights = torch.where(support, 1.0, self.swing_leg_weight)
      legs = (delta.square().mean(-1) * leg_weights).sum(1) / leg_weights.sum(1).clamp_min(1e-6)
    else:
      legs = (delta.square().mean(-1) * support).sum(1) / support.sum(1).clamp_min(1)
    torso = ((torso_up[:, :2] - self.target_up[chosen]) / 0.20).square().mean(-1)
    reward = self.weight * torch.exp(-(0.75 * legs + 0.25 * torso))
    if self.pelvis_foot_weight:
      placement = self._placement(positions, orientation, heights)
      error = (placement - self.target_placement[chosen]).square()
      pelvis_error = error[:, :3].mean(1)
      foot_error = error[:, 3:].mean(1)
      reward = reward + self.pelvis_foot_weight * torch.exp(-0.5 * (pelvis_error + foot_error))
    if self.upper_body_pose_weight:
      hand_rel_quat, arm_rel_pos = self._upper_body_geometry(positions, orientation)
      arm_joint_err = (
        (joint[:, self.arm_joints] - self.target_arm_joint[chosen]) / 0.30
      ).square().mean(-1)
      arm_pos_err = (
        (arm_rel_pos - self.target_arm_pos[chosen]) / 0.10
      ).square().mean(dim=(1, 2))
      dot = (hand_rel_quat * self.target_hand_quat[chosen]).sum(-1).abs().clamp(max=1.0)
      hand_ori_err = (8.0 * (1.0 - dot) / (0.45 ** 2)).mean(-1)
      upper_reward = 0.5 * torch.exp(
        -(0.65 * arm_joint_err + 0.35 * arm_pos_err)
      ) + 0.5 * torch.exp(-hand_ori_err)
      reward = reward + self.upper_body_pose_weight * upper_reward
    if self.waist_pose_weight > 0:
      waist_err = (
        (joint[:, self.waist_joints] - self.target_waist_joint[chosen]) / 0.18
      ).square().mean(-1)
      reward = reward + self.waist_pose_weight * torch.exp(-waist_err)
    return matched * reward
