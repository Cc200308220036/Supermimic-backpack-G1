"""Hip/knee supervision on reference frames with matching single support."""

import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse


class FootSupportGeometry:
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
