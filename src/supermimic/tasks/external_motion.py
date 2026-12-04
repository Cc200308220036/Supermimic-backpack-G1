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
from supermimic.tasks.navigation_commands import TRANSITION_PERIOD, speed_envelope
from supermimic.tasks.task_spec import mean_heading_velocity
from supermimic.tasks.velocity import COMMAND_STEPS, EXTERNAL


class ExternalMotionMatcher:
  natural = None
  steady_bones = None
  transition_matching = False

  def __init__(self, command, model, manifest, holdout, horizon, seed, *, balance_steady_sources=False):
    self.reference = command.reference
    self.motion = motion = command.motion
    self.device = motion.joint_pos.device
    self.feet = FootSupportGeometry(command.cfg.body_names, model, self.device)
    self.generator = torch.Generator(device=self.device).manual_seed(seed)
    excluded = set(json.loads(Path(holdout).read_text())["excluded_sources"])
    self.natural = getattr(command, "natural", None)
    if self.natural is not None:
      excluded |= self.natural.excluded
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
    if self.natural is not None:
      phases = [
        self.natural.phase_at_start.get(f, 0)
        for values in groups.values()
        for f in values
      ]
      labels = torch.tensor(phases, device=self.device)
      self.reviewed = labels.nonzero().flatten()
      if not 0 < len(self.reviewed) < 4096 or len(phases) < 4096:
        raise ValueError("自然教师候选数量与扩充包不匹配")
      if len(self.reviewed) != len(self.natural.phase_at_start):
        raise ValueError("清单中的自然起点与教师可用起点不同")
      self.review_phase = labels[self.reviewed]
      frames = self.frames[self.reviewed, None]
      offsets = torch.arange(25, device=self.device)
      self.halves = torch.stack(
        [mean_heading_velocity(motion, frames + dt + offsets) for dt in (0, 25)], dim=1
      )
      self.natural_seen = torch.zeros(
        len(self.reviewed), dtype=torch.long, device=self.device
      )
      self.transition_matching = self.natural.transition_matching
      self.natural_offered = torch.zeros(5 if self.transition_matching else 4, dtype=torch.long, device=self.device)
      self.natural_matched = torch.zeros_like(self.natural_offered)
      if self.transition_matching:
        self.transition_offered = torch.zeros(5, dtype=torch.long, device=self.device)
        self.transition_matched = torch.zeros_like(self.transition_offered)
        self.standing_start_matched = torch.zeros((), dtype=torch.long, device=self.device)
        print(f"[INFO] 教师起点分布 {self.review_phase.bincount(minlength=5).tolist()}", flush=True)
      if balance_steady_sources:
        clips = torch.searchsorted(motion.motion_ends, frames.flatten(), right=True).tolist()
        datasets = [self.natural.dataset_by_recording[motion.motion_names[i].rsplit("@", 1)[0]] for i in clips]
        if set(datasets) != {"BONES-SEED", "LAFAN1"}:
          raise ValueError("恒速来源抽样需要 BONES-SEED 和 LAFAN1 两套自然示范")
        self.steady_bones = torch.tensor([s == "BONES-SEED" for s in datasets], device=self.device)
        self.steady_generator = torch.Generator(device=self.device).manual_seed(seed + 1)
        self.steady_counts = torch.zeros(5, dtype=torch.long, device=self.device)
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

  def draw_candidates(self):
    if self.natural is None:
      group = torch.randint(
        len(self.counts), (4096,), device=self.device, generator=self.generator
      )
      draw = torch.rand(group.shape, device=self.device, generator=self.generator)
      return self.starts[group] + (draw * self.counts[group]).long(), group
    # 先放已审核帧，再按录制均匀抽取通用候选；每个起点只比较一次。
    indices = self.reviewed
    while len(indices) < 4096:
      n = 4096 - len(indices)
      group = torch.randint(
        len(self.counts), (n + 128,), device=self.device, generator=self.generator
      )
      draw = torch.rand(group.shape, device=self.device, generator=self.generator)
      fresh = (self.starts[group] + (draw * self.counts[group]).long()).unique()
      fresh = fresh[~torch.isin(fresh, indices)]
      order = torch.randperm(len(fresh), device=self.device, generator=self.generator)
      indices = torch.cat((indices, fresh[order[:n]]))
    return indices, torch.searchsorted(self.starts, indices, right=True) - 1

  def natural_filter(self, ok, restricted, phase, speed):
    # 自然候选位于矩阵最左侧；仅对受限的低速行施加阶段和实速条件。
    n = len(self.reviewed)
    ok[:, n:] &= ~restricted[:, None]
    halves = self.halves
    mean = halves.mean(dim=1)
    vx = speed[:, None]
    steady = (vx - mean[:, 0]).abs() <= (0.20 * vx).clamp_min(0.05)
    steady &= (
      (vx[:, :, None] - halves[None, :, :, 0]).abs()
      <= (0.25 * vx[:, :, None]).clamp_min(0.08)
    ).all(-1)
    steady &= (mean[:, 1].abs() <= 0.05) & (mean[:, 2].abs() <= 0.10)
    permitted = (phase[:, None] == self.review_phase) & ((phase[:, None] != 2) | steady)
    ok[:, :n] &= ~restricted[:, None] | permitted

  @torch.no_grad()
  def select_steady_source(self, ok, rows):
    reviewed = ok[:, :len(self.steady_bones)]
    bones = (reviewed & self.steady_bones).any(1)
    lafan = (reviewed & ~self.steady_bones).any(1)
    both = rows & bones & lafan
    choose_bones = torch.rand(len(rows), device=rows.device, generator=self.steady_generator) < 2 / 3
    reviewed &= ~both[:, None] | (choose_bones[:, None] == self.steady_bones)
    self.steady_counts += torch.stack([
      (rows & ~bones & ~lafan).sum(), (rows & bones & ~lafan).sum(), (rows & ~bones & lafan).sum(),
      (both & choose_bones).sum(), (both & ~choose_bones).sum(),
    ])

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
                          age+dt, torch.minimum(batch["motion_time"]+dt, end), period, batch.get("stance_cycle", None))[0]
        for dt in (15, 30)
      )
    query = torch.cat((twist, mid, future, foot), dim=1)
    external = batch["velocity_row"] & (batch["velocity_source"][:, 0] == EXTERNAL)
    indices, group = self.draw_candidates()
    if self.natural is not None:
      goal = batch["velocity_goal"]
      change = future[:, 0] - goal[:, 0]
      # 长段指令可以跳变。指令已恒定而实速仍相差较大时按变速匹配。
      transient = torch.where(change.abs() <= 0.015, future[:, 0] - twist[:, 0], 0.0)
      ramp_up = (change > 0.015) | (transient > 0.15)
      braking = (change < -0.015) | (transient < -0.15)
      phase_now = torch.where(ramp_up, 1, torch.where(braking, 3, 2))
      phase_now = torch.where((goal[:, 0] == 0) & ~ramp_up & ~braking, 0, phase_now)
      if self.transition_matching:
        focused = period == TRANSITION_PERIOD if period is not None else torch.zeros_like(ramp_up)
        phase_now = torch.where(focused, torch.where(change > 0.015, 4, torch.where(change < -0.015, 3, 2)), phase_now)
        stance = batch.get("stance_cycle", torch.zeros_like(ramp_up))
        schedule = self.reference.standing_schedule
        starting = stance & (age >= schedule["hold_steps"]) & (age < schedule["hold_steps"] + schedule["ramp_steps"])
        phase_now = torch.where(~focused & (phase_now == 1) & ~starting & (twist[:, 0] >= .10), 4, phase_now)
        phase_now = torch.where(starting, 1, phase_now)
        phase_now = torch.where(stance & (age < schedule["hold_steps"]), 0, phase_now)
      low = (
        (target[:, 1:] == 0).all(1)
        & (target[:, 0] > 0)
        & (goal[:, 0] <= 0.85)
        & (phase_now != 0)
      )
      if self.steady_bones is not None:
        steady_rows = (external & low & (phase_now == 2) & (goal[:, 0] >= 0.25)
                       & (goal[:, 0] <= 0.40) & (goal[:, 1:] == 0).all(1)
                       & ((mid - goal).abs().amax(1) < 1e-5) & ((future - goal).abs().amax(1) < 1e-5))
    candidates = self.features[indices]
    # Independent bounds on measured twist, two future targets, foot pose and velocity.
    limits = query.new_tensor([0.35, 0.30, 0.70, 0.30, 0.24, 0.60, 0.30, 0.24, 0.60])
    chosen, valid = [], []
    for start in range(0, len(query), 128):
      part = slice(start, start + 128)
      q, side = query[part], support[part]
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
      if self.natural is not None:
        self.natural_filter(ok, low[part], phase_now[part], goal[part, 0])
        # 过渡曲线逐点匹配当前实速与0.3、0.6秒目标；容差按低速尺度设置。
        curve = q[:, None, [0, 3, 6]]
        error = (curve - candidates[None, : len(self.reviewed), [0, 3, 6]]).abs()
        fits = (error <= (0.25 * curve.abs()).clamp_min(0.08)).all(-1)
        ok[:, : len(self.reviewed)] &= (
          ~(low[part] & (phase_now[part] != 2))[:, None] | fits
        )
      score = delta.square().mean(-1) + position.square() + velocity.square()
      if self.steady_bones is not None:
        self.select_steady_source(ok, steady_rows[part])
      best_score, best = score.masked_fill(~ok, torch.inf).min(dim=1)
      chosen.append(best)
      valid.append(best_score.isfinite())
    best = torch.cat(chosen)
    matched = torch.cat(valid) & external
    frame = self.frames[indices[best]]
    batch["teacher_frame"] = frame
    batch["teacher_valid"] = matched
    if self.natural is not None:
      natural = matched & low & (best < len(self.reviewed))
      batch["arm_teacher_valid"] = natural
      self.natural_seen.scatter_add_(
        0, best.clamp(max=len(self.reviewed) - 1), natural.long()
      )
      self.natural_offered.scatter_add_(0, phase_now, (external & low).long())
      self.natural_matched.scatter_add_(0, phase_now, natural.long())
      if self.transition_matching:
        batch["teacher_start_valid"] = natural & (phase_now == 1)
        self.standing_start_matched += (natural & starting).sum()
        self.transition_offered.scatter_add_(0, phase_now, (external & low & focused).long())
        self.transition_matched.scatter_add_(0, phase_now, (natural & focused).long())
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
    natural_report = {}
    if self.natural is not None:
      counts = self.natural_seen.tolist()
      frames = self.frames[self.reviewed]
      clips = torch.searchsorted(self.motion.motion_ends, frames, right=True).tolist()
      by_recording = defaultdict(int)
      for clip, count in zip(clips, counts, strict=True):
        if count:
          by_recording[self.motion.motion_names[clip].rsplit("@", 1)[0]] += count
      natural_report = {
        "natural_offered": self.natural_offered.tolist(),
        "natural_matched": self.natural_matched.tolist(),
        "natural_recordings": dict(by_recording),
        "natural_used": {
          str(f): n for f, n in zip(frames.tolist(), counts, strict=True) if n
        },
      }
    if self.steady_bones is not None:
      natural_report["steady_source_selection"] = dict(zip(
        ("no_match", "bones_only", "lafan_only", "both_choose_bones", "both_choose_lafan"),
        self.steady_counts.tolist(), strict=True,
      ))
    if self.transition_matching:
      natural_report.update(
        natural_phase_names=["stand", "start", "hold", "speed_down", "speed_up"],
        continuous_offered=self.transition_offered.tolist(),
        continuous_matched=self.transition_matched.tolist(),
        standing_start_fullbody_matched=int(self.standing_start_matched.item()),
      )
    return {
      **natural_report,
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
