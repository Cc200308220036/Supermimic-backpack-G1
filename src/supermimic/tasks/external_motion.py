"""在真实回放起点匹配连续走跑示范，供速度编码器训练使用。"""

import json
import re
from collections import defaultdict
from pathlib import Path

import torch
from mjlab.utils.lab_api.math import (
  quat_apply_inverse,
  quat_conjugate,
  quat_mul,
  yaw_quat,
)

from supermimic.representations import GOAL_FRAME_STRIDE, NUM_GOAL_FRAMES
from supermimic.tasks.gait_pose import FootSupportGeometry
from supermimic.tasks.navigation_commands import speed_envelope
from supermimic.tasks.task_spec import mean_heading_velocity
from supermimic.tasks.velocity import COMMAND_STEPS, EXTERNAL


class ExternalMotionMatcher:
  def __init__(self, command, model, manifest, holdout, horizon, seed):
    self.reference = command.reference
    self.motion = motion = command.motion
    self.device = motion.joint_pos.device
    self.feet = FootSupportGeometry(command.cfg.body_names, model, self.device)
    self.generator = torch.Generator(device=self.device).manual_seed(seed)
    excluded = set(json.loads(Path(holdout).read_text())["excluded_sources"])
    allowed = set()
    with Path(manifest).open() as stream:
      for line in stream:
        row = json.loads(line)
        if row["category"] in {"Basic Locomotion Neutral", "Baseline"}:
          allowed.add(row["clip_id"])
    groups = defaultdict(list)
    ends = motion.motion_ends.tolist()
    lookahead = (NUM_GOAL_FRAMES - 1) * GOAL_FRAME_STRIDE + horizon
    for i, name in enumerate(motion.motion_names):
      recording = name.rsplit("@", 1)[0]
      original = re.sub(r"_M(?=\.csv$)", "", recording)
      if recording not in allowed or original in excluded:
        continue
      start = (ends[i - 1] if i else 0) + 4
      groups[original].extend(range(start, ends[i] - lookahead, 5))
    groups = {key: values for key, values in sorted(groups.items()) if values}
    if not groups:
      raise ValueError(
        "No navigation demonstration windows in the supplied motion pack"
      )
    self.recordings = list(groups)
    counts = torch.tensor([len(v) for v in groups.values()], device=self.device)
    self.counts = counts
    self.starts = counts.cumsum(0) - counts
    self.frames = torch.tensor(
      [f for values in groups.values() for f in values], device=self.device
    )
    bank = []
    for frame in self.frames.split(2048):
      pos, ori, vel, _ = motion.body_state(frame)
      foot, phase = self.foot_features(
        motion.root_pos_w[frame], motion.root_quat_w[frame], pos, ori, vel
      )
      offsets = torch.arange(-4, 5, device=self.device)
      twist = [
        mean_heading_velocity(motion, frame[:, None] + dt + offsets)
        for dt in (0, 15, 30)
      ]
      bank.append(torch.cat((*twist, foot, phase[:, None]), dim=1))
    self.features = torch.cat(bank)
    self.seen = torch.zeros(
      (4, 4, 4, len(groups)), device=self.device, dtype=torch.long
    )
    self.offered = torch.zeros((4, 4), device=self.device, dtype=torch.long)
    print(
      f"[INFO] External motion library: {len(groups)} recordings, {len(self.frames)} starts",
      flush=True,
    )

  def foot_features(self, root, quat, pos, ori, vel):
    heading = yaw_quat(quat)[:, None].expand(-1, 2, -1)
    feet = self.feet.feet
    xy = quat_apply_inverse(heading, pos[:, feet] - root[:, None])
    rates = quat_apply_inverse(heading, vel[:, feet])
    heights = self.feet.heights(pos, ori)
    # 0 airborne, 1 left, 2 right, 3 double. Skip the ambiguous height band.
    low = heights <= 0.025
    phase = low[:, 0].long() + 2 * low[:, 1].long()
    phase = phase.masked_fill(((heights > 0.025) & (heights < 0.04)).any(dim=1), -1)
    return torch.cat((xy.flatten(1), rates.flatten(1)), dim=1), phase

  @torch.no_grad()
  def attach(self, batch):
    state = batch["state"]
    root, quat, joints, lin, ang, rates = state.split((3, 4, 29, 3, 3, 29), dim=1)
    pos, ori, vel, _ = self.motion.fk(root, quat, joints, lin, ang, rates)
    foot, support = self.foot_features(root, quat, pos, ori, vel)
    twist = torch.cat(
      (quat_apply_inverse(yaw_quat(quat), lin)[:, :2], ang[:, 2:3]), dim=1
    )
    age = batch["velocity_age"]
    target = batch["velocity_external"].reshape(-1, 2, 3)[:, 0]
    period = batch.get("velocity_period", None)
    if period is None:
      mid, future = (
        target * speed_envelope((age + dt).clamp(max=COMMAND_STEPS - 1))[:, None]
        for dt in (15, 30)
      )
    else:
      windows = batch["velocity_window"]
      end = self.reference.windows[windows, 1] - 1
      mid, future = (
        self.reference.at(batch["velocity_source"], windows, batch["velocity_external"],
                          age+dt, torch.minimum(batch["motion_time"]+dt, end), period)[0]
        for dt in (15, 30)
      )
    query = torch.cat((twist, mid, future, foot), dim=1)
    group = torch.randint(
      len(self.counts), (4096,), device=self.device, generator=self.generator
    )
    draw = torch.rand(group.shape, device=self.device, generator=self.generator)
    indices = self.starts[group] + (draw * self.counts[group]).long()
    candidates = self.features[indices]
    # Independent bounds on measured twist, two future targets, foot pose and velocity.
    limits = query.new_tensor([0.35, 0.30, 0.70, 0.30, 0.24, 0.60, 0.30, 0.24, 0.60])
    chosen, valid = [], []
    for q, side in zip(query.split(128), support.split(128), strict=True):
      delta = (q[:, None, :9] - candidates[None, :, :9]) / limits
      position = torch.cdist(
        q[:, 9:15].contiguous(), candidates[:, 9:15].contiguous()
      ) / (0.13 * 6**0.5)
      velocity = torch.cdist(
        q[:, 15:].contiguous(), candidates[:, 15:21].contiguous()
      ) / (0.8 * 6**0.5)
      ok = (
        (side[:, None] == candidates[None, :, -1])
        & (side[:, None] >= 0)
        & (delta.abs().amax(-1) <= 1)
        & (position <= 1)
        & (velocity <= 1)
      )
      score = delta.square().mean(-1) + position.square() + velocity.square()
      best_score, best = score.masked_fill(~ok, torch.inf).min(dim=1)
      chosen.append(best)
      valid.append(best_score.isfinite())
    best = torch.cat(chosen)
    external = batch["velocity_row"] & (batch["velocity_source"][:, 0] == EXTERNAL)
    matched = torch.cat(valid) & external
    frame = self.frames[indices[best]]
    batch["teacher_frame"] = frame
    batch["teacher_valid"] = matched
    batch["teacher_yaw"] = quat_mul(
      yaw_quat(self.motion.root_quat_w[frame]), quat_conjugate(yaw_quat(quat))
    )
    bin_speed = torch.bucketize(
      batch["velocity_goal"][:, :2].norm(dim=1), state.new_tensor([0.05, 0.5, 1.25])
    )
    phase = torch.where(age < 80, 1, torch.where(age < 160, 2, 3))
    phase = torch.where(
      (age < 15) | (age >= 230) | (target.abs().sum(1) == 0), 0, phase
    )
    if period is not None:
      phase = phase.masked_fill(period > COMMAND_STEPS, 2)
    cell = bin_speed * 4 + phase
    self.offered.view(-1).scatter_add_(0, cell, external.long())
    detail = (cell * 4 + support.clamp_min(0)) * len(self.counts) + group[best]
    self.seen.view(-1).scatter_add_(0, detail, matched.long())

  def report(self):
    seen = self.seen.cpu()
    used = seen.sum((2, 3))
    offered = self.offered.cpu()
    return {
      "unit": "optimizer rollout starts; cumulative",
      "horizontal_speed_upper_m_s": [0.05, 0.5, 1.25, None],
      "phases": ["stand", "accelerate", "hold", "brake"],
      "support_order": ["airborne", "left", "right", "double"],
      "offered": offered.tolist(),
      "matched": used.tolist(),
      "match_fraction": (used / offered.clamp_min(1)).tolist(),
      "support_counts": seen.sum(3).tolist(),
      "unique_recordings_by_speed_phase": seen.sum(2).ne(0).sum(2).tolist(),
      "unique_recordings": int(seen.sum((0, 1, 2)).ne(0).sum()),
    }
