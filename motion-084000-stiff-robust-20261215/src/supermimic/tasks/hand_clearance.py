"""用外观网格构造双手到双髋的可微间距代价。"""

import math

import mujoco
import numpy as np
import torch
from mjlab.utils.forward_kinematics import ForwardKinematics
from mjlab.utils.lab_api.math import matrix_from_quat


class HandClearance:
  scale_m = 0.020
  penetration_weight = 0.0
  penetration_scale_m = 0.008
  impact_weight = 0.0
  impact_margin_m = 0.008
  impact_vel_scale_m_s = 0.25
  physical_penetration = None
  physical_impact = None

  def __init__(self, robot, model, settings, device):
    self.margin = float(settings["margin_m"])
    self.weight = float(settings["weight"])
    self.scale_m = float(settings.get("scale_m", 0.020))
    self.penetration_weight = float(settings.get("penetration_weight", 0.0))
    self.penetration_scale_m = float(settings.get("penetration_scale_m", 0.008))
    self.impact_weight = float(settings.get("impact_weight", 0.0))
    self.impact_margin_m = float(settings.get("impact_margin_m", 0.008))
    self.impact_vel_scale_m_s = float(settings.get("impact_vel_scale_m_s", 0.25))
    if (
      not math.isfinite(self.margin)
      or self.margin < 0
      or not math.isfinite(self.weight)
      or self.weight < 0
      or not math.isfinite(self.scale_m)
      or self.scale_m <= 0
      or not math.isfinite(self.penetration_weight)
      or self.penetration_weight < 0
      or not math.isfinite(self.penetration_scale_m)
      or self.penetration_scale_m <= 0
      or not math.isfinite(self.impact_weight)
      or self.impact_weight < 0
      or not math.isfinite(self.impact_margin_m)
      or self.impact_margin_m <= 0
      or not math.isfinite(self.impact_vel_scale_m_s)
      or self.impact_vel_scale_m_s <= 0
      or (self.weight + self.penetration_weight + self.impact_weight) <= 0
    ):
      raise ValueError("双手间距及接触惩罚参数无效")

    mesh_geoms = {
      model.mesh(model.geom_dataid[i]).name.rsplit("/", 1)[-1]: i
      for i in range(model.ngeom)
      if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH
    }

    def geometry(name):
      geom = mesh_geoms[name]
      mesh = model.geom_dataid[geom]
      start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
      points = model.mesh_vert[start : start + count]
      matrix = np.empty(9)
      mujoco.mju_quat2Mat(matrix, model.geom_quat[geom])
      return points, matrix.reshape(3, 3), model.geom_pos[geom]

    sides = ("left", "right")
    hand_names = [f"{s}_wrist_yaw_link" for s in sides]
    hip_names = [
      f"{s}_{j}_link" for s in sides for j in ("hip_pitch", "hip_roll", "hip_yaw")
    ]
    selected = [robot.body_names.index(name) for name in hand_names + hip_names]
    self.hands = list(range(len(hand_names)))
    self.hips = list(range(len(hand_names), len(selected)))
    self.fk = ForwardKinematics(
      model,
      robot.indexing.body_ids,
      robot.indexing.joint_q_adr,
      torch.tensor(selected, dtype=torch.long),
      device=device,
    )
    axes = np.eye(3, dtype=float)
    octants = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    directions = np.concatenate((axes, -axes, octants))
    hand_points = []
    for side in sides:
      points, matrix, origin = geometry(f"{side}_rubber_hand")
      local = points @ matrix.T + origin
      hand_points.append(local[np.argmax(local @ directions.T, axis=0)])

    centers, boxes, rotations = [], [], []
    for name in hip_names:
      points, matrix, origin = geometry(name)
      lo, hi = points.min(0), points.max(0)
      centers.append(matrix @ ((lo + hi) / 2) + origin)
      boxes.append((hi - lo) / 2)
      rotations.append(matrix)

    def tensor(values):
      return torch.as_tensor(np.array(values), dtype=torch.float32, device=device)

    self.hand_points = tensor(hand_points)
    self.hip_centers = tensor(centers)
    self.hip_rotations = tensor(rotations)
    half = tensor(boxes)
    self.radius = half.amin(-1).clamp(max=0.018)
    self.half_box = half - self.radius[:, None]
    self.physical_samples = torch.zeros((), dtype=torch.long, device=device)
    self.physical_under_margin = torch.zeros(2, dtype=torch.long, device=device)
    self.physical_penetration = torch.zeros(2, dtype=torch.long, device=device)
    self.physical_impact = torch.zeros(2, dtype=torch.long, device=device)

  def _gaps_and_approach(self, positions, orientations, lin_vel=None, ang_vel=None):
    hand_rotation = matrix_from_quat(orientations[:, self.hands])
    hand_offsets_w = torch.einsum("bnij,nkj->bnki", hand_rotation, self.hand_points)
    pts = hand_offsets_w + positions[:, self.hands, None]
    hip_rotation = matrix_from_quat(orientations[:, self.hips])
    center = positions[:, self.hips] + (
      hip_rotation @ self.hip_centers[..., None]
    ).squeeze(-1)
    axes = hip_rotation @ self.hip_rotations
    relative = pts[:, :, :, None] - center[:, None, None]
    local = torch.einsum("bshki,bkij->bshkj", relative, axes)
    offset = local.abs() - self.half_box
    gap = (
      torch.linalg.vector_norm(offset.clamp_min(0), dim=-1)
      + offset.amax(-1).clamp_max(0)
      - self.radius
    )
    bsz, sides, n_pts, n_hips = gap.shape
    gaps, best_idx = gap.reshape(bsz, sides, n_pts * n_hips).min(dim=-1)
    if self.impact_weight <= 0 or lin_vel is None or ang_vel is None:
      return gaps, None

    best_p = best_idx // n_hips
    best_h = best_idx % n_hips
    local_best = (
      local.reshape(bsz, sides, n_pts * n_hips, 3)
      .gather(2, best_idx[..., None, None].expand(bsz, sides, 1, 3))
      .squeeze(2)
    )
    half_best = self.half_box[best_h]
    axes_best = axes.gather(1, best_h[..., None, None].expand(bsz, sides, 3, 3))
    out_local = local_best - local_best.clamp(-half_best, half_best)
    out_norm = torch.linalg.vector_norm(out_local, dim=-1, keepdim=True)
    off_best = local_best.abs() - half_best
    dom_axis = torch.nn.functional.one_hot(off_best.argmax(dim=-1), num_classes=3).to(
      local_best.dtype
    )
    inner_n = dom_axis * torch.where(local_best >= 0, 1.0, -1.0)
    n_local = torch.where(
      out_norm > 1e-6, out_local / out_norm.clamp_min(1e-6), inner_n
    )
    normal_w = torch.einsum("bsij,bsj->bsi", axes_best, n_local).detach()

    p_idx = best_p[..., None, None].expand(bsz, sides, 1, 3)
    h_idx = best_h[..., None].expand(bsz, sides, 3)
    r_hand = hand_offsets_w.gather(2, p_idx).squeeze(2)
    pts_best = pts.gather(2, p_idx).squeeze(2)
    v_hand_pt = lin_vel[:, self.hands] + torch.cross(
      ang_vel[:, self.hands], r_hand, dim=-1
    )
    hip_pos = positions[:, self.hips].gather(1, h_idx)
    hip_lin = lin_vel[:, self.hips].gather(1, h_idx)
    hip_ang = ang_vel[:, self.hips].gather(1, h_idx)
    contact_pt = pts_best - gaps.detach()[..., None] * normal_w
    v_hip_pt = hip_lin + torch.cross(hip_ang, contact_pt - hip_pos, dim=-1)
    approach = -((v_hand_pt - v_hip_pt) * normal_w).sum(dim=-1)
    return gaps, approach.clamp_min(0.0)

  def distances(self, positions, orientations):
    gaps, _ = self._gaps_and_approach(positions, orientations)
    return gaps

  def penalty(
    self, positions, orientations, lin_vel=None, ang_vel=None, *, record_physical=False
  ):
    gaps, approach = self._gaps_and_approach(positions, orientations, lin_vel, ang_vel)
    if record_physical:
      self.physical_samples.add_(len(gaps))
      self.physical_under_margin.add_((gaps < self.margin).sum(0))
      if self.physical_penetration is not None:
        self.physical_penetration.add_((gaps < 0).sum(0))
      if self.physical_impact is not None and approach is not None:
        self.physical_impact.add_(
          ((gaps < self.impact_margin_m) & (approach > 0.15)).sum(0)
        )
    cost = gaps.new_zeros(len(gaps))
    if self.weight > 0:
      deficit = (self.margin - gaps).clamp_min(0) / self.scale_m
      cost = cost + self.weight * deficit.square().sum(-1)
    if self.penetration_weight > 0:
      penetration = (-gaps).clamp_min(0) / self.penetration_scale_m
      cost = cost + self.penetration_weight * penetration.square().sum(-1)
    if self.impact_weight > 0 and approach is not None:
      gate = ((self.impact_margin_m - gaps) / self.impact_margin_m).clamp(0.0, 1.0)
      cost = cost + self.impact_weight * (
        gate * (approach / self.impact_vel_scale_m_s).square()
      ).sum(-1)
    return cost

  def report(self):
    out = dict(
      weight=self.weight,
      margin_m=self.margin,
      samples=int(self.physical_samples.item()),
      under_margin_left_right=self.physical_under_margin.tolist(),
    )
    if self.scale_m != 0.020:
      out["scale_m"] = self.scale_m
    if self.penetration_weight > 0:
      out["penetration_weight"] = self.penetration_weight
      out["penetration_scale_m"] = self.penetration_scale_m
      if self.physical_penetration is not None:
        out["penetration_left_right"] = self.physical_penetration.tolist()
    if self.impact_weight > 0:
      out["impact_weight"] = self.impact_weight
      out["impact_margin_m"] = self.impact_margin_m
      out["impact_vel_scale_m_s"] = self.impact_vel_scale_m_s
      if self.physical_impact is not None:
        out["impact_events_left_right"] = self.physical_impact.tolist()
    return out
