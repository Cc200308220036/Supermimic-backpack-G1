"""把已复核的原片区间映射到当前动作包，供重置、速度参考和教师共同使用。"""

import bisect
import json
import re
from collections import defaultdict
from pathlib import Path

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

from supermimic.tasks.task_spec import mean_heading_velocity

WALK_PHASES = {"起步加速": 1, "持续前行": 2, "减速": 3, "升速": 4, "停车制动": 5, "原地停稳": 6}


class NaturalWalk:
  def __init__(self, motion, reference, design, horizon, bin_count):
    inputs = design["inputs"]
    device = motion.motion_ends.device
    exclusions = json.loads(Path(inputs["existing_exclusions"]).read_text())[
      "excluded_sources"
    ]
    self.excluded = set(exclusions) | set(inputs["added_excluded_sources"])
    reviewed = defaultdict(list)
    for row in json.loads(Path(inputs["natural_selection"]).read_text())["clips"]:
      source = row["source_id"]
      if row["data_source"] == "LAFAN1":
        source = "lafan1/g1/" + source
      reviewed[source].append(row)
    self.dataset_by_recording = {source: rows[0]["data_source"] for source, rows in reviewed.items()}

    self.arm_angle = design["shared"]["arm_aux"]["angle_scale_rad"]
    self.phase_at_start = {}
    self.transition_matching = inputs.get("transition_matching", False)
    steady = {}
    intervals = []
    self.support_pose_intervals = []
    safe_ranges = []
    self.acceleration_ranges = []
    forbidden = []
    base = 0
    for name, end in zip(motion.motion_names, motion.motion_ends.tolist(), strict=True):
      source, span = name.rsplit("@", 1)
      first, last = map(int, span.split("-"))
      if end - base != last - first:
        raise ValueError(f"动作帧范围不一致 {name}")
      if re.sub(r"_M(?=\.csv$)", "", source) in self.excluded:
        forbidden.append((base, end))
      else:
        for row in reviewed[source]:
          lo, hi = [round(t * 50) for t in row["source_time_s"]]
          lo, hi = base + max(first, lo) - first, base + min(last, hi) - first
          if hi <= lo:
            continue
          phase = WALK_PHASES.get(row["phase"], 1)
          if phase == 1:
            self.acceleration_ranges.append((lo, hi, lo - (base + round(row["source_time_s"][0] * 50) - first)))
          win = len(intervals)
          intervals.append((lo, hi))
          if phase in (WALK_PHASES["持续前行"], WALK_PHASES["减速"]):
            self.support_pose_intervals.append((lo, hi))
          if phase == 2 and hi - lo > 49 + horizon:
            safe_ranges.append((lo + 4, hi - 45 - horizon))
          # 变速阶段限定教师起点，未来姿态可以延伸到同一片段的相邻阶段。
          lookahead_end = end if row.get("teacher_lookahead_in_clip") else hi
          for frame in range(base + 4, end - 45 - horizon, 5):
            if lo + 4 <= frame < hi and frame + 45 + horizon < lookahead_end:
              self.phase_at_start[frame] = phase
              if phase == 2:
                bucket = bisect.bisect_right(
                  inputs["natural_speed_bin_edges_m_s"], row["forward_m_s"]
                )
                steady[frame] = (bucket, row["data_source"], source, win)
      base = end
    if not steady:
      raise ValueError("扩充包中没有与自然前行清单匹配的起点")
    # 把自然窗口附加到参考索引；各窗口内的速度平滑和未来目标均止于已复核边界。
    self.original_windows = len(reference.windows)
    natural_spans = torch.tensor(intervals, device=device)
    reference.windows = torch.cat((reference.windows, natural_spans))
    starts = reference.start_frames
    valid = torch.ones(len(starts), dtype=torch.bool, device=device)
    # 帧边界与原按回报抽样的整数分箱完全相同，滤掉与留出录制相交的箱。
    edges = torch.arange(bin_count + 1, device=device) * (base - 1) // bin_count
    self.allowed_bins = torch.ones(bin_count, dtype=torch.bool, device=device)
    for lo, hi in forbidden:
      valid &= (starts < lo) | (starts >= hi)
      self.allowed_bins &= (edges[1:] <= lo) | (edges[:-1] >= hi)
    # 按每个原始采样起点对应的实际指令剔除未筛选的低速近直行。
    for idx in torch.arange(len(starts), device=device).split(4096):
      v = reference.command(idx, starts[idx])
      valid[idx] &= ~(
        (v[:, 0] >= 0.1)
        & (v[:, 0] <= 0.85)
        & (v[:, 1].abs() <= 0.05)
        & (v[:, 2].abs() <= 0.1)
      )
    self.general = valid.nonzero().flatten()
    if not len(self.general) or not self.allowed_bins.any():
      raise ValueError("留出后缺少通用训练素材")
    self.frames = torch.tensor(list(steady), device=device)
    self.windows = torch.tensor(
      [r[3] + self.original_windows for r in steady.values()], device=device
    )
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for pos, (bucket, dataset, source, _) in enumerate(steady.values()):
      groups[bucket][dataset][source].append(pos)
    weights = torch.zeros(len(steady))
    for bucket, datasets in groups.items():
      shares = {ds: 2 if bucket == 0 and ds == "BONES-SEED" else 1 for ds in datasets}
      for ds, sources in datasets.items():
        mass = (
          inputs["natural_speed_bin_sampling_probability"][bucket]
          * shares[ds]
          / sum(shares.values())
        )
        for members in sources.values():
          weights[members] = mass / (len(sources) * len(members))
    self.weights = weights.to(device)
    # 真实状态在步间连续前进；回放的任意起点都应留出完整目标和展开长度。
    ranges = torch.tensor(sorted(safe_ranges), device=device)
    self.safe_start, self.safe_end = (
      ranges[:, 0].contiguous(),
      ranges[:, 1].contiguous(),
    )
    self.motion_fraction = design["shared"]["motion_sampling"]["natural"]
    self.reference_fraction = design["shared"]["velocity_reference_sampling"]["natural"]

  def safe_motion_start(self, frames):
    i = torch.searchsorted(self.safe_start, frames, right=True) - 1
    return (i >= 0) & (frames < self.safe_end[i.clamp_min(0)])

  def draw(self, count):
    if count == 0:
      return self.frames[:0], self.windows[:0]
    ix = torch.multinomial(self.weights, count, replacement=True)
    return self.frames[ix], self.windows[ix]

class StartArmReference:
  """为站姿起步提供训练用关节角。加速只使用已复核、非留出的原片区间。"""

  def __init__(self, motion, natural, stance, schedule):
    self.hold = schedule["hold_steps"]
    self.ramp = schedule["ramp_steps"]
    names = motion.fk.joint_names
    self.ids = [i for i, n in enumerate(names) if any(j in n for j in ("shoulder", "elbow", "wrist"))]
    self.wrists = [names.index(side + "_wrist_roll_joint") for side in ("left", "right")]
    self.relaxed = stance[self.ids]
    frames, times, twists = [], [], []
    for lo, hi, elapsed in natural.acceleration_ranges:
      f = torch.arange(lo, hi, device=stance.device)
      window = (f[:, None] + torch.arange(-4, 5, device=f.device)).clamp(lo, hi - 1)
      frames.append(f)
      times.append(f - lo + elapsed)
      twists.append(mean_heading_velocity(motion, window))
    self.frames = torch.cat(frames) if frames else stance.new_empty(0, dtype=torch.long)
    if frames:
      self.times = torch.cat(times)
      self.speed = torch.cat(twists)[:, 0]
      self.angles = motion.joint_pos[self.frames][:, self.ids]
    # 物理采集分别累计样本、有效参考、模型目标角与同帧实测角（左右腕）。
    self.physical = stance.new_zeros(2, 6, dtype=torch.float64)

  @torch.no_grad()
  def match(self, cycle, age, quat, linear, *, ramp_mask=None):
    stand = cycle & (age < self.hold)
    ramp = cycle & (age >= self.hold) & (age < self.hold + self.ramp)
    if ramp_mask is not None:
      ramp = ramp & ramp_mask
    phase = stand.long() + 2 * ramp.long()
    if not self.frames.numel():
      return phase, stand, self.relaxed.expand(len(age), -1), torch.full_like(age, -1)
    vx = quat_apply_inverse(yaw_quat(quat), linear)[:, 0]
    # 与低速匹配器沿用相同实速误差；按真实发令时间在前后 0.2 秒内配对。
    dt = (age[:, None] - self.hold - self.times).abs()
    error = (vx[:, None] - self.speed).abs()
    ok = (dt <= 10) & (error <= (0.25 * vx.abs()).clamp_min(0.08)[:, None])
    score = (error / 0.08).square() + (dt / 10).square()
    value, ix = score.masked_fill(~ok, torch.inf).min(dim=1)
    matched = ramp & value.isfinite()
    angles = torch.where(stand[:, None], self.relaxed, self.angles[ix])
    return phase, stand | matched, angles, torch.where(matched, self.frames[ix], -1)

  def record(self, phase, valid, target, actual):
    for i in range(2):
      rows = phase == i + 1
      angles = torch.cat((target, actual), dim=-1).rad2deg()
      self.physical[i] += torch.cat((
        rows.sum().reshape(1), (valid & rows).sum().reshape(1),
        torch.where(rows[:, None], angles, 0).sum(0),
      ))

  def report(self, optimizer_counts):
    result = {}
    for label, row, counts in zip(("stand", "accelerate"), self.physical.tolist(), optimizer_counts.tolist(), strict=True):
      n, valid, *angles = row
      means = [round(v / n, 3) if n else None for v in angles]
      result[label] = dict(physical_samples=int(n), physical_valid=int(valid),
                           model_wrist_target_deg=means[:2], measured_wrist_deg=means[2:],
                           optimizer_samples=counts[0], optimizer_supervised=counts[1])
    return result
