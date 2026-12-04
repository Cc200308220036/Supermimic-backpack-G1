"""用外观网格构造双手到双髋的可微间距代价。"""

import math

import mujoco
import numpy as np
import torch
from mjlab.utils.forward_kinematics import ForwardKinematics
from mjlab.utils.lab_api.math import matrix_from_quat


class HandClearance:
  def __init__(self, robot, model, settings, device):
    self.margin = float(settings["margin_m"])
    self.weight = float(settings["weight"])
    if (
      not math.isfinite(self.margin)
      or self.margin <= 0
      or not math.isfinite(self.weight)
      or self.weight <= 0
    ):
      raise ValueError("双手间距及损失权重应为正数")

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

  def distances(self, positions, orientations):
    hand_rotation = matrix_from_quat(orientations[:, self.hands])
    pts = torch.einsum("bnij,nkj->bnki", hand_rotation, self.hand_points)
    pts = pts + positions[:, self.hands, None]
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
    return gap.amin(dim=(2, 3))

  def penalty(self, positions, orientations, *, record_physical=False):
    gaps = self.distances(positions, orientations)
    if record_physical:
      self.physical_samples.add_(len(gaps))
      self.physical_under_margin.add_((gaps < self.margin).sum(0))
    deficit = (self.margin - gaps).clamp_min(0) / 0.020
    return self.weight * deficit.square().sum(-1)

  def report(self):
    return dict(
      weight=self.weight,
      margin_m=self.margin,
      samples=int(self.physical_samples.item()),
      under_margin_left_right=self.physical_under_margin.tolist(),
    )
