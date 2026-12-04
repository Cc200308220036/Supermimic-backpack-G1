"""Reference windows, command timing, and the shared G1 velocity reward."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, fields
from functools import wraps
from pathlib import Path

import numpy as np
import torch
from mjlab.managers import RewardTermCfg, TerminationTermCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat

from supermimic.replay_buffer import FieldSpec
from supermimic.tasks.gait_pose import GaitPoseReward
from supermimic.tasks.hand_clearance import HandClearance
from supermimic.tasks.natural_walk import NaturalWalk, StartArmReference
from supermimic.tasks.navigation_commands import (
  COMMAND_STEPS,
  TRANSITION_PERIOD,
  NavigationCommands,
  speed_envelope,
  transition_speed,
)
from supermimic.tasks.palm_walk import PalmOrientation, STAND_ROUTE, SLOWDOWN_ROUTE, slow_route
from supermimic.tasks.task_spec import mean_heading_velocity

REFERENCE, EXTERNAL = 1, 2
SPEED_REWARD_CEILING = 4.0
SPEED_COORDINATES = "heading_xy_world_yaw"
HEADING_WINDOW = 25
HEADING_SCALE_RAD = 0.05
COMMAND_FIELDS = {
  "velocity_row": FieldSpec(dtype=torch.bool),
  "velocity_age": FieldSpec(dtype=torch.long),
  "velocity_source": FieldSpec(2, dtype=torch.long),
  "velocity_window": FieldSpec(dtype=torch.long),
  "velocity_external": FieldSpec(6),
  "velocity_goal": FieldSpec(3),
}


class VelocityReference:
  palm_routes = False
  transition_routes = False
  def __init__(self, motion, index: str, device: str, *, per_frame_heading: bool = False, navigation=False):
    self.motion = motion
    self.per_frame_heading = per_frame_heading
    self.navigation = navigation
    ends = motion.motion_ends.cpu().tolist()
    names = motion.motion_names
    windows = []
    with Path(index).open() as stream:
      for line_number, line in enumerate(stream, 1):
        row = json.loads(line)
        clip, start, end = (row[key] for key in ("index", "start", "end"))
        if not all(type(v) is int for v in (clip, start, end)) or not 0 <= clip < len(
          ends
        ):
          raise ValueError(f"Invalid velocity reference clip on line {line_number}")
        base = ends[clip - 1] if clip else 0
        if not 0 <= start < end <= ends[clip] - base:
          raise ValueError(f"Invalid velocity reference interval on line {line_number}")
        # Packed excerpts are named original-file@start-end (exclusive).
        # Adjoining rows in memory alone do not imply adjoining source frames.
        excerpt = re.fullmatch(r"(.+)@(\d+)-(\d+)", names[clip])
        source, offset = clip, 0
        if excerpt:
          source, first, last = excerpt.groups()
          offset = int(first)
          if int(last) - offset != ends[clip] - base:
            raise ValueError(f"Excerpt length differs from packed clip {names[clip]}")
        windows.append((base + start, base + end, source, offset + start, offset + end))
    if not windows:
      raise ValueError("Velocity reference index is empty")
    self.start_frames = torch.tensor([w[0] for w in windows], device=device)
    # Keep the original sampling starts and join only verified adjacent excerpts.
    spans = []
    span_ids = [0] * len(windows)
    previous = None
    for i in sorted(range(len(windows)), key=lambda i: windows[i][0]):
      start, end, source, first, last = windows[i]
      if previous == (start, source, first):
        spans[-1][1] = end
      else:
        spans.append([start, end])
      span_ids[i] = len(spans) - 1
      previous = (end, source, last)
    self.windows = torch.tensor(spans, device=device)[torch.tensor(span_ids, device=device)]
    self.offsets = torch.arange(-12, 13, device=device)

  def command(self, window: torch.Tensor, frame: torch.Tensor) -> torch.Tensor:
    start, end = self.windows[window].unbind(-1)
    sample = (frame[:, None] + self.offsets).clamp(start[:, None], end[:, None] - 1)
    if self.per_frame_heading:
      return mean_heading_velocity(self.motion, sample)
    velocity = self.motion.root_lin_vel_w[sample].mean(dim=1)
    heading = yaw_quat(self.motion.root_quat_w[frame])
    planar = quat_apply_inverse(heading, velocity)[:, :2]
    turn = self.motion.root_ang_vel_w[sample, 2].mean(dim=1, keepdim=True)
    return torch.cat((planar, turn), dim=-1)

  def at(self, source, window, external, age, frame, period=COMMAND_STEPS, stance_cycle=None):
    slot = (age >= period).long()
    rows = torch.arange(len(age), device=age.device)
    source = source[rows, slot]
    target = external.reshape(-1, 2, 3)[rows, slot]
    if self.navigation:
      scale = speed_envelope(age.clamp_min(0) % period)
      if isinstance(period, torch.Tensor):
        scale = torch.where(
          period > COMMAND_STEPS, ((age + 65) / 65).clamp(0, 1), scale
        )
      if stance_cycle is not None:
        start = self.standing_schedule
        ramp = ((age - start["hold_steps"] + 1) / start["ramp_steps"]).clamp(0, 1)
        # 短周期后半段继续原制动，长周期继续恒速。
        ramp_end = start["hold_steps"] + start["ramp_steps"]
        envelope = torch.where((period <= COMMAND_STEPS) & (age >= ramp_end), scale, ramp)
        scale = torch.where(stance_cycle & (age < period), envelope, scale)
      if self.palm_routes:
        focused = (period == STAND_ROUTE) | (period == SLOWDOWN_ROUTE)
        forward = slow_route(age, period, target[:, 0])
        target = target * scale[:, None]
        target = torch.cat((torch.where(focused, forward, target[:, 0])[:, None], target[:, 1:]), dim=1)
      else:
        normal = target * scale[:, None]
        if self.transition_routes and isinstance(period, torch.Tensor):
          forward = torch.where(
            period == TRANSITION_PERIOD, transition_speed(age, target[:, 0]), normal[:, 0]
          )
          target = torch.cat((forward[:, None], normal[:, 1:]), dim=1)
        else:
          target = normal
    command = torch.where(
      (source == REFERENCE)[:, None], self.command(window, frame), target
    )
    return command, source


def horizontal_heading(quat):
  w, x, y, z = quat.unbind(-1)
  direction = torch.stack((1 - 2*(y*y + z*z), 2*(w*z + x*y)), dim=-1)
  return torch.nn.functional.normalize(direction, dim=-1, eps=1e-6)


def segment_origin(origin, quat, command, external):
  straight = external & (command[:, 2] == 0)
  moving = command[:, :2].norm(dim=-1) > 0.02
  existing = origin.square().sum(-1) > 0.5
  start = torch.where((moving & ~existing)[:, None], horizontal_heading(quat), origin)
  return torch.where(straight[:, None], start, 0.0)


def direction_features(origin, quat):
  heading = horizontal_heading(quat)
  active = origin.square().sum(-1) > 0.5
  sine = origin[:, 0] * heading[:, 1] - origin[:, 1] * heading[:, 0]
  cosine = (origin * heading).sum(-1)
  return torch.stack((active, sine, torch.where(active, 1 - cosine, 0.0)), dim=1)


def direction_cost(origin, quat, world_linear, command, target):
  active, sine, one_minus_cos = direction_features(origin, quat).unbind(-1)
  yaw = torch.atan2(sine, 1 - one_minus_cos) / target["heading_scale_rad"]
  body = quat_apply_inverse(yaw_quat(quat), world_linear)
  planar = command[:, :2]
  speed = planar.norm(dim=-1)
  side = (planar[:, 0] * body[:, 1] - planar[:, 1] * body[:, 0]) / speed.clamp_min(0.02)
  if target.get("forward_in_start_frame", False):
    forward = (command[:, 0] > 0) & (command[:, 1:] == 0).all(dim=-1)
    side_of_line = origin[:, 0] * world_linear[:, 1] - origin[:, 1] * world_linear[:, 0]
    side = torch.where(forward, side_of_line, side)
  side = side / target["perpendicular_velocity_scale_m_s"]

  def huber(x):
    return torch.nn.functional.smooth_l1_loss(x, torch.zeros_like(x), reduction="none")

  return active * (
    target["heading_weight"] * huber(yaw)
    + target["perpendicular_velocity_weight"] * (speed >= 0.02) * huber(side)
  )


def straight_heading_step(count, origin, before, after, command, external):
  """Score the net yaw change of complete, uninterrupted half-second windows."""
  straight = external & (command[:, 0] >= 0.15) & (command[:, 1:] == 0).all(dim=1)
  origin = torch.where((count == 0)[:, None], horizontal_heading(before), origin)
  count = torch.where(straight, count + 1, 0)
  complete = count == HEADING_WINDOW
  chord_sq = (horizontal_heading(after) - origin).square().sum(dim=-1)
  # Pay once per window. Multiplication by its length keeps the time-average scale.
  cost = torch.where(complete, -HEADING_WINDOW * torch.expm1(-chord_sq / HEADING_SCALE_RAD**2), 0)
  return count.masked_fill(complete, 0), origin, cost, complete


def velocity_score(state, action, previous, command, limits, fk, torso, gait=None, gait_context=(), palm=None, palm_context=(), *, hand_clearance=None, record_clearance=False):
  """Return an unscaled reward and signed distance to the fall rules."""
  root_quat = state[:, 3:7]
  n = action.shape[-1]
  joint, linear, angular, joint_vel = state[:, 7:].split((n, 3, 3, n), dim=-1)
  planar = quat_apply_inverse(yaw_quat(root_quat), linear)[:, :2]
  error = (planar - command[:, :2]).square().sum(-1)
  turn_error = (angular[:, 2] - command[:, 2]).square()
  positions, orientation, _, rates = fk(
    state[:, :3], root_quat, joint, linear, angular, joint_vel
  )
  vertical = torch.zeros_like(linear)
  vertical[:, 2] = 1.0
  up_y = quat_apply_inverse(orientation[:, torso], vertical)[:, 1]
  limit = (
    (limits[..., 0] - joint).clamp_min(0) + (joint - limits[..., 1]).clamp_min(0)
  ).sum(-1)
  reward = (
    2 * torch.exp(-error / 0.25)
    + 2 * torch.exp(-turn_error / 0.25)
    - 0.3 * (action - previous).square().sum(-1)
    - 2 * limit
    - 4 * up_y.square()
    - 0.05 * rates[:, torso, :2].square().sum(-1)
  )
  if gait is not None:
    reward = reward - gait.penalty(joint, positions, orientation, *gait_context)
  if palm is not None:
    reward = reward - palm.penalty(positions, orientation, state, *palm_context)
  if hand_clearance is not None:
    hand_pos, hand_quat, _, _ = hand_clearance.fk(
      state[:, :3], root_quat, joint, linear, angular, joint_vel
    )
    reward = reward - hand_clearance.penalty(hand_pos, hand_quat, record_physical=record_clearance)
  root_tilt = 2 * root_quat[:, 1:3].square().sum(-1)
  fall = torch.maximum((0.35 - state[:, 2]) / 0.35, (root_tilt - 0.7) / 0.7)
  return reward, fall


@dataclass(kw_only=True)
class VelocityMotionCommandCfg(MotionCommandCfg):
  reference_index: str
  expanded_design: str | None = None
  expanded_phase: str = "arms"
  low_speed: float = 0.0
  palm_weight: float = 0.0
  standing_pose: str | None = None
  per_frame_heading: bool = False
  gait_targets: str | None = None
  gait_weight: float = 0.0
  navigation_steps: int = 0
  mixed_navigation: bool = False
  straight_heading_weight: float = 0.0

  def build(self, env):
    return VelocityMotionCommand(self, env)


class VelocityMotionCommand(MotionCommand):
  """Own the two scheduled command periods used by collection and imagination."""

  natural = None
  hand_clearance = None

  def __init__(self, cfg: VelocityMotionCommandCfg, env):
    super().__init__(cfg, env)
    self.motion_count = env.num_envs // 2
    self.env_ids = torch.arange(env.num_envs, device=self.device)
    self.velocity_row = self.env_ids >= self.motion_count
    self.reference = VelocityReference(
      self.motion, cfg.reference_index, self.device, per_frame_heading=cfg.per_frame_heading,
      navigation=bool(cfg.navigation_steps),
    )
    self.natural = None
    self.direction_target = None
    self.stance = None
    self.palm = None
    phase = None
    if cfg.expanded_design:
      design = json.loads(Path(cfg.expanded_design).read_text())
      if "hand_clearance" in design:
        self.hand_clearance = HandClearance(
          self.robot, env.sim.mj_model, design["hand_clearance"], self.device
        )
      self.natural = NaturalWalk(
        self.motion, self.reference, design, 32, self.bin_count
      )
      arms, direction = design["phases"][:2]
      phase = arms if cfg.expanded_phase in ("arms", "wrist-heading") else direction
      self.direction_target = (direction if cfg.expanded_phase == "wrist-heading" else phase).get("direction_target")
      if cfg.expanded_phase == "palm":
        self.reference.palm_routes = True
        phase = {**direction, "long_forward_gears": direction["long_forward_gears"][1:],
                 "long_direction_fraction": {"forward": 0.60, "reverse": 0.16, "side": 0.16, "diagonal": 0.08}}
      if self.direction_target:
        self.segment = torch.zeros(env.num_envs, 2, device=self.device)
        self.direction_ramp = self.segment.new_ones(())
      if cfg.standing_pose:
        with np.load(cfg.standing_pose, allow_pickle=False) as stance:
          if stance["joint_pos"].shape[1:] != (len(self.motion.fk.joint_names),):
            raise ValueError("部署站姿的关节数与动作包不同")
          if "joint_names" in stance and stance["joint_names"].tolist() != list(
            self.motion.fk.joint_names
          ):
            raise ValueError("部署站姿的关节顺序与动作包不同")
          self.stance = [
            torch.as_tensor(stance[k][0], device=self.device, dtype=torch.float32)
            for k in ("root_pos_w", "root_quat_w", "joint_pos")
          ]
    self.reference.transition_routes = bool(
      phase and phase.get("transition_fraction", 0) and not self.reference.palm_routes
    )
    self.navigation = (
      NavigationCommands(
        env.num_envs - self.motion_count,
        cfg.navigation_steps,
        COMMAND_STEPS,
        env.cfg.seed,
        self.device,
        mixed=cfg.mixed_navigation,
        phase=phase,
        low_speed=cfg.low_speed,
        palm_routes=self.reference.palm_routes,
      )
      if cfg.navigation_steps
      else None
    )
    if self.stance is not None:
      schedule = design["phases"][0]["standing_start_comparison"]
      if cfg.expanded_phase == "wrist-heading":
        schedule = {**schedule, "hold_steps": design["wrist_heading"]["hold_steps"],
                    "standing_wrist_fraction": design["wrist_heading"]["standing_wrist_fraction"]}
      self.reference.standing_schedule = schedule
      self.navigation.enable_stance(schedule["forward_m_s"])
      self.stance_cycle = torch.zeros_like(self.velocity_row)
      self.start_arms = StartArmReference(self.motion, self.natural, self.stance[2], schedule)
      if self.reference.palm_routes:
        self.palm = PalmOrientation(design["palm"], cfg.body_names, self.motion, self.start_arms, cfg.palm_weight)
        self.slow_counts = torch.zeros(2, 2, device=self.device, dtype=torch.long)
    self.gait = (
      GaitPoseReward(self.reference, cfg.body_names, env.sim.mj_model, cfg.gait_targets, cfg.gait_weight)
      if cfg.gait_weight > 0 else None
    )
    self.torso = cfg.body_names.index("torso_link")
    self.sources = torch.zeros((env.num_envs, 2), dtype=torch.long, device=self.device)
    self.windows = torch.zeros_like(self.env_ids)
    self.external = torch.zeros((env.num_envs, 2, 3), device=self.device)
    self.age = torch.zeros_like(self.env_ids)
    self.period = torch.full_like(self.age, COMMAND_STEPS) if cfg.mixed_navigation else None
    if self.period is not None:
      self.period[self.motion_count:] = self.navigation.period
    self.goal = torch.zeros((env.num_envs, 3), device=self.device)
    if cfg.straight_heading_weight:
      self.heading_count = torch.zeros_like(self.age)
      self.heading_origin = self.goal.new_zeros((env.num_envs, 2))
      self.heading_before = self.goal.new_zeros((env.num_envs, 4))
      self.heading_before[:, 0] = 1
      self.heading_windows = torch.zeros((), device=self.device, dtype=torch.long)
    self.minimum = self.goal.new_tensor([-1.5, -1.32, -3.35])
    self.width = self.goal.new_tensor([3.5, 2.64, 6.7])

  def _draw(self, ids, slot):
    n = len(ids)
    self.sources[ids, slot] = torch.randint(
      REFERENCE, EXTERNAL + 1, (n,), device=self.device
    )
    external = self.minimum + self.width * torch.rand((n, 3), device=self.device)
    self.external[ids, slot] = external * (
      torch.rand((n, 1), device=self.device) >= 0.1
    )

  def _sample_bins(self, env_ids, probabilities):
    if self.natural is None:
      return super()._sample_bins(env_ids, probabilities)
    allowed = probabilities * self.natural.allowed_bins
    super()._sample_bins(env_ids, allowed / allowed.sum())
    selected = env_ids[
      torch.rand(len(env_ids), device=self.device) < self.natural.motion_fraction
    ]
    self.time_steps[selected] = self.natural.draw(len(selected))[0]

  def _draw_reference(self, ids):
    if self.natural is not None:
      general = self.natural.general
      window = general[torch.randint(len(general), (len(ids),), device=self.device)]
      frames = self.reference.start_frames[window]
      mask = torch.rand(len(ids), device=self.device) < self.natural.reference_fraction
      frames[mask], window[mask] = self.natural.draw(len(ids[mask]))
      self.windows[ids] = window
      return frames
    window = torch.randint(len(self.reference.start_frames), (len(ids),), device=self.device)
    self.windows[ids] = window
    return self.reference.start_frames[window]

  def _resample_command(self, env_ids):
    if isinstance(env_ids, slice):
      env_ids = self.env_ids[env_ids]
    motion = env_ids[~self.velocity_row[env_ids]]
    if len(motion):
      super()._resample_command(motion)
    speed = env_ids[self.velocity_row[env_ids]]
    if not len(speed):
      return
    if self.direction_target:
      self.segment[speed] = 0
    if self.navigation is None:
      self._draw(speed, 0)
      self._draw(speed, 1)
    self.age[speed] = 0
    if self.cfg.straight_heading_weight:
      self.heading_count[speed] = 0
    frames = self._draw_reference(speed)
    self.set_time_steps(speed, frames)
    self._write_reference_state_to_sim(
      speed,
      self.motion.root_pos_w[frames] + self._env.scene.env_origins[speed],
      self.motion.root_quat_w[frames],
      self.motion.root_lin_vel_w[frames],
      self.motion.root_ang_vel_w[frames],
      self.motion.joint_pos[frames],
      self.motion.joint_vel[frames],
    )

    if self.stance is not None:
      tick = self._env.common_step_counter
      local = speed - self.motion_count
      self.navigation.clear_stance(local)
      if self.reference.palm_routes:
        periods = self.period[speed]
        ids = speed[(periods == STAND_ROUTE) | (periods == SLOWDOWN_ROUTE)]
        self.navigation.stance_tick[ids - self.motion_count] = tick
      else:
        external = self.navigation.at(tick)[1][local, 0] == EXTERNAL
        if self.reference.transition_routes and self.period is not None:
          external &= self.period[speed] != TRANSITION_PERIOD
        ids = speed[external & (torch.rand(len(speed), device=self.device) < self.reference.standing_schedule["reset_probability"])]
        self.navigation.start_from_stance(ids - self.motion_count, tick)
      if len(ids):
        pos, quat, joints = self.stance
        zeros = pos.new_zeros((len(ids), 3))
        self._write_reference_state_to_sim(
          ids,
          pos + self._env.scene.env_origins[ids],
          quat.expand(len(ids), -1),
          zeros,
          zeros,
          joints.expand(len(ids), -1),
          torch.zeros_like(joints).expand(len(ids), -1),
        )

  def _update_command(self, env_ids=None):
    ids = self.env_ids if env_ids is None else env_ids
    if isinstance(ids, slice):
      ids = self.env_ids[ids]
    speed = ids[self.velocity_row[ids]]
    # Reset installs the first frame. The command manager also calls us at t=0.
    speed = speed[self._env.episode_length_buf[speed] > 0]
    if len(speed):
      frames = self.time_steps[speed] + 1
      finished = frames >= self.reference.windows[self.windows[speed], 1]
      frames[finished] = self._draw_reference(speed[finished])
      self.set_time_steps(speed, frames)
    # Only motion tracking writes a new physical pose on a clip change.
    super()._update_command(ids[~self.velocity_row[ids]])

  def apply_velocity(self, goals, motion_goal, aux_state):
    speed = slice(self.motion_count, None)
    if self.cfg.straight_heading_weight:
      self.heading_before = aux_state[:, 3:7]
    if self.navigation is not None:
      if self.stance is not None:
        self.stance_cycle[speed] = self.navigation.stance_cycle(self._env.common_step_counter)
      self.age[speed], self.sources[speed], self.external[speed] = self.navigation.at(
        self._env.common_step_counter
      )
    else:
      step = self._env.episode_length_buf[speed]
      switch = self.env_ids[speed][
        (step > 0) & (step % COMMAND_STEPS == 0) & (self.age[speed] != 0)
      ]
      self.sources[switch, 0] = self.sources[switch, 1]
      self.external[switch, 0] = self.external[switch, 1]
      self._draw(switch, 1)
      self.age[speed] = step % COMMAND_STEPS
    frames = self.time_steps[speed]
    windows = self.windows[speed]
    command, _ = self.reference.at(
      self.sources[speed], windows, self.external[speed], self.age[speed], frames,
      self.period[speed] if self.period is not None else COMMAND_STEPS,
      self.stance_cycle[speed] if self.stance is not None else None,
    )
    if self.reference.palm_routes:
      for route, length, start in ((0, STAND_ROUTE, 100), (1, SLOWDOWN_ROUTE, 300)):
        active = (self.period[speed] == length) & (self.age[speed] >= start) & (self.age[speed] < start + 750)
        exact = self.external[speed, 0, 0] == 0.15
        self.slow_counts[route] += torch.stack(((active & exact).sum(), (active & ~exact).sum()))
    self.goal[speed] = command
    if self.direction_target:
      self.segment[speed] = segment_origin(
        self.segment[speed],
        aux_state[speed, 3:7],
        command,
        self.sources[speed, 0] == EXTERNAL,
      )
      if self.cfg.expanded_phase in ("direction", "wrist-heading", "palm"):
        self.direction_ramp.fill_(
          min(
            1.0,
            (self._env.common_step_counter + 1)
            / self.direction_target["ramp_iterations"],
          )
        )
    goals["goal_velocity"] = self.goal.clone()
    goals["goal_motion"][speed] = motion_goal(
      self.motion, frames, aux_state[speed], last_frame=self.reference.windows[windows, 1] - 1
    )[1]
    goals["align_reference"] = self.sources[:, 0] == REFERENCE
    return goals

  def replay_fields(self):
    return {
      **(
        {
          "straight_count": self.heading_count.clone(),
          "straight_origin": self.heading_origin.clone(),
        }
        if self.cfg.straight_heading_weight
        else {}
      ),
      **(
        {
          "natural_start": torch.where(
            self.velocity_row,
            self.windows >= self.natural.original_windows,
            self.natural.safe_motion_start(self.time_steps),
          )
        }
        if self.natural is not None
        else {}
      ),
      **({"segment_origin": self.segment.clone()} if self.direction_target else {}),
      **({"velocity_period": self.period} if self.period is not None else {}),
      **({"stance_cycle": self.stance_cycle.clone()} if self.stance is not None else {}),
      "velocity_row": self.velocity_row,
      "velocity_age": self.age.clone(),
      "velocity_source": self.sources.clone(),
      "velocity_window": self.windows.clone(),
      "velocity_external": self.external.flatten(1).clone(),
      "velocity_goal": self.goal.clone(),
    }


def _motion_term(term):
  @wraps(term)
  def masked(env, **kwargs):
    value = term(env, **kwargs)
    speed = env.command_manager.get_term("motion").velocity_row
    return torch.where(speed, torch.zeros_like(value), value)

  return masked


def _fall_and_capture(env):
  cmd = env.command_manager.get_term("motion")
  indexing = cmd.robot.indexing
  q, v = env.sim.data.qpos, env.sim.data.qvel
  pose = q[:, indexing.free_joint_q_adr]
  twist = v[:, indexing.free_joint_v_adr]
  pos = pose[:, :3] - env.scene.env_origins
  quat = pose[:, 3:7]
  angular = quat_apply(quat, twist[:, 3:])
  cmd.post_state = torch.cat(
    (
      pos,
      quat,
      q[:, indexing.joint_q_adr],
      twist[:, :3],
      angular,
      v[:, indexing.joint_v_adr],
    ),
    dim=-1,
  )
  speed = slice(cmd.motion_count, None)
  reward, fall = velocity_score(
    cmd.post_state[speed],
    env.action_manager.action[speed],
    env.action_manager.prev_action[speed],
    cmd.goal[speed],
    cmd.robot.data.soft_joint_pos_limits[speed],
    cmd.motion.fk,
    cmd.torso,
    cmd.gait,
    (cmd.time_steps[speed], cmd.windows[speed], cmd.age[speed], cmd.sources[speed, 0] == REFERENCE, True)
    if cmd.gait is not None else (),
    cmd.palm, (cmd.age[speed], cmd.period[speed]) if cmd.palm is not None else (),
    hand_clearance=cmd.hand_clearance, record_clearance=True,
  )
  if cmd.cfg.straight_heading_weight:
    count, origin, cost, complete = straight_heading_step(
      cmd.heading_count[speed], cmd.heading_origin[speed], cmd.heading_before[speed], quat[speed],
      cmd.goal[speed], cmd.sources[speed, 0] == EXTERNAL,
    )
    cmd.heading_count[speed] = count
    cmd.heading_origin[speed] = origin
    cmd.heading_windows += complete.sum()
    reward = reward - cmd.cfg.straight_heading_weight * cost
  if cmd.direction_target:
    reward = reward - cmd.direction_ramp * direction_cost(
      cmd.segment[speed],
      quat[speed],
      twist[speed, :3],
      cmd.goal[speed],
      cmd.direction_target,
    )
  cmd.post_reward = torch.cat((reward.new_zeros(cmd.motion_count), reward))
  fallen = fall > 0
  return torch.cat((fallen.new_zeros(cmd.motion_count), fallen))


def _physical_velocity(env):
  # The termination manager runs before rewards and before automatic resets.
  return env.command_manager.get_term("motion").post_reward


def _navigation_time_out(env):
  cmd = env.command_manager.get_term("motion")
  cruising = (cmd.period > COMMAND_STEPS) & (cmd.sources[:, 0] == EXTERNAL)
  finish_cruise = cruising & (cmd.age + 1 < cmd.period)
  ordinary = (env.episode_length_buf >= env.max_episode_length) & ~finish_cruise
  if getattr(cmd, "palm", None) is not None:
    focused = (cmd.period == STAND_ROUTE) | (cmd.period == SLOWDOWN_ROUTE)
    return torch.where(focused, cmd.age + 1 >= cmd.period, ordinary)
  return ordinary


def configure_velocity_env(
  cfg,
  reference_index: str,
  *,
  per_frame_heading: bool = False,
  gait_targets: str | None = None,
  gait_weight: float = 0.0,
  navigation_steps: int = 0,
  mixed_navigation: bool = False,
  straight_heading_weight: float = 0.0,
  expanded_design=None,
  expanded_phase="arms",
  low_speed=0.0,
  standing_pose=None,
  palm_weight=0.0,
) -> None:
  motion = cfg.commands["motion"]
  cfg.commands["motion"] = VelocityMotionCommandCfg(
    **{f.name: getattr(motion, f.name) for f in fields(MotionCommandCfg) if f.init},
    reference_index=reference_index,
    per_frame_heading=per_frame_heading,
    gait_targets=gait_targets,
    gait_weight=gait_weight,
    navigation_steps=navigation_steps,
    mixed_navigation=mixed_navigation,
    straight_heading_weight=straight_heading_weight,
    expanded_design=expanded_design,
    expanded_phase=expanded_phase,
    low_speed=low_speed,
    standing_pose=standing_pose,
    palm_weight=palm_weight,
  )
  for name, term in (*cfg.rewards.items(), *cfg.terminations.items()):
    if name != "time_out":
      term.func = _motion_term(term.func)
  cfg.terminations["velocity_fall"] = TerminationTermCfg(func=_fall_and_capture)
  if mixed_navigation:
    cfg.terminations["time_out"].func = _navigation_time_out
  cfg.rewards["velocity"] = RewardTermCfg(func=_physical_velocity, weight=1.0)
