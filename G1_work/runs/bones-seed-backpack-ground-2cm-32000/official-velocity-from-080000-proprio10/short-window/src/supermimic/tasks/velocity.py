"""Reference windows, command timing, and the shared G1 velocity reward."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from functools import wraps
from pathlib import Path

import torch
from mjlab.managers import RewardTermCfg, TerminationTermCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat

from supermimic.replay_buffer import FieldSpec
from supermimic.tasks.task_spec import mean_heading_velocity

COMMAND_STEPS = 250
REFERENCE, EXTERNAL = 1, 2
SPEED_REWARD_CEILING = 4.0
SPEED_COORDINATES = "heading_xy_world_yaw"
COMMAND_FIELDS = {
  "velocity_row": FieldSpec(dtype=torch.bool),
  "velocity_age": FieldSpec(dtype=torch.long),
  "velocity_source": FieldSpec(2, dtype=torch.long),
  "velocity_window": FieldSpec(2, dtype=torch.long),
  "velocity_external": FieldSpec(6),
  "velocity_goal": FieldSpec(3),
}


class VelocityReference:
  def __init__(self, motion, index: str, device: str, *, per_frame_heading: bool = False):
    self.motion = motion
    self.per_frame_heading = per_frame_heading
    ends = motion.motion_ends.cpu().tolist()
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
        windows.append((base + start, base + end))
    if not windows:
      raise ValueError("Velocity reference index is empty")
    self.windows = torch.tensor(windows, dtype=torch.long, device=device)
    self.offsets = torch.arange(-12, 13, device=device)

  def frame(self, window: torch.Tensor, age: torch.Tensor) -> torch.Tensor:
    start, end = self.windows[window].unbind(-1)
    return torch.minimum(start + age, end - 1)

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

  def at(self, source, window, external, age):
    slot = (age >= COMMAND_STEPS).long()
    rows = torch.arange(len(age), device=age.device)
    window = window[rows, slot]
    source = source[rows, slot]
    frame = self.frame(window, age % COMMAND_STEPS)
    target = external.reshape(-1, 2, 3)[rows, slot]
    command = torch.where(
      (source == REFERENCE)[:, None], self.command(window, frame), target
    )
    return command, source, frame


def velocity_score(state, action, previous, command, limits, fk, torso):
  """Return an unscaled reward and signed distance to the fall rules."""
  root_quat = state[:, 3:7]
  n = action.shape[-1]
  joint, linear, angular, joint_vel = state[:, 7:].split((n, 3, 3, n), dim=-1)
  planar = quat_apply_inverse(yaw_quat(root_quat), linear)[:, :2]
  error = (planar - command[:, :2]).square().sum(-1)
  turn_error = (angular[:, 2] - command[:, 2]).square()
  _, orientation, _, rates = fk(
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
  root_tilt = 2 * root_quat[:, 1:3].square().sum(-1)
  fall = torch.maximum((0.35 - state[:, 2]) / 0.35, (root_tilt - 0.7) / 0.7)
  return reward, fall


@dataclass(kw_only=True)
class VelocityMotionCommandCfg(MotionCommandCfg):
  reference_index: str
  per_frame_heading: bool = False

  def build(self, env):
    return VelocityMotionCommand(self, env)


class VelocityMotionCommand(MotionCommand):
  """Own the two scheduled command periods used by collection and imagination."""

  def __init__(self, cfg: VelocityMotionCommandCfg, env):
    super().__init__(cfg, env)
    self.motion_count = env.num_envs // 2
    self.env_ids = torch.arange(env.num_envs, device=self.device)
    self.velocity_row = self.env_ids >= self.motion_count
    self.reference = VelocityReference(
      self.motion, cfg.reference_index, self.device, per_frame_heading=cfg.per_frame_heading
    )
    self.torso = cfg.body_names.index("torso_link")
    self.sources = torch.zeros((env.num_envs, 2), dtype=torch.long, device=self.device)
    self.windows = torch.zeros_like(self.sources)
    self.external = torch.zeros((env.num_envs, 2, 3), device=self.device)
    self.age = torch.zeros_like(self.env_ids)
    self.goal = torch.zeros((env.num_envs, 3), device=self.device)
    self.minimum = self.goal.new_tensor([-1.5, -1.32, -3.35])
    self.width = self.goal.new_tensor([3.5, 2.64, 6.7])

  def _draw(self, ids, slot):
    n = len(ids)
    self.sources[ids, slot] = torch.randint(
      REFERENCE, EXTERNAL + 1, (n,), device=self.device
    )
    self.windows[ids, slot] = torch.randint(
      len(self.reference.windows), (n,), device=self.device
    )
    external = self.minimum + self.width * torch.rand((n, 3), device=self.device)
    self.external[ids, slot] = external * (
      torch.rand((n, 1), device=self.device) >= 0.1
    )

  def _resample_command(self, env_ids):
    if isinstance(env_ids, slice):
      env_ids = self.env_ids[env_ids]
    motion = env_ids[~self.velocity_row[env_ids]]
    if len(motion):
      super()._resample_command(motion)
    speed = env_ids[self.velocity_row[env_ids]]
    if not len(speed):
      return
    self._draw(speed, 0)
    self._draw(speed, 1)
    self.age[speed] = 0
    frames = self.reference.windows[self.windows[speed, 0], 0]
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

  def _update_command(self, env_ids=None):
    ids = self.env_ids if env_ids is None else env_ids
    if isinstance(ids, slice):
      ids = self.env_ids[ids]
    # MotionCommand's clip wrap can write robot poses. Only motion rows use it.
    super()._update_command(ids[~self.velocity_row[ids]])

  def apply_velocity(self, goals, motion_goal, aux_state):
    speed = slice(self.motion_count, None)
    step = self._env.episode_length_buf[speed]
    switch = self.env_ids[speed][
      (step > 0) & (step % COMMAND_STEPS == 0) & (self.age[speed] != 0)
    ]
    self.sources[switch, 0] = self.sources[switch, 1]
    self.windows[switch, 0] = self.windows[switch, 1]
    self.external[switch, 0] = self.external[switch, 1]
    self._draw(switch, 1)
    self.age[speed] = step % COMMAND_STEPS
    command, source, frames = self.reference.at(
      self.sources[speed], self.windows[speed], self.external[speed], self.age[speed]
    )
    self.goal[speed] = command
    goals["goal_velocity"] = self.goal.clone()
    goals["goal_motion"][speed] = motion_goal(self.motion, frames, aux_state[speed])[1]
    goals["align_reference"] = self.sources[:, 0] == REFERENCE
    return goals

  def replay_fields(self):
    return {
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
  )
  cmd.post_reward = torch.cat((reward.new_zeros(cmd.motion_count), reward))
  fallen = fall > 0
  return torch.cat((fallen.new_zeros(cmd.motion_count), fallen))


def _physical_velocity(env):
  # The termination manager runs before rewards and before automatic resets.
  return env.command_manager.get_term("motion").post_reward


def configure_velocity_env(cfg, reference_index: str, *, per_frame_heading: bool = False) -> None:
  motion = cfg.commands["motion"]
  cfg.commands["motion"] = VelocityMotionCommandCfg(
    **{f.name: getattr(motion, f.name) for f in fields(MotionCommandCfg) if f.init},
    reference_index=reference_index,
    per_frame_heading=per_frame_heading,
  )
  for name, term in (*cfg.rewards.items(), *cfg.terminations.items()):
    if name != "time_out":
      term.func = _motion_term(term.func)
  cfg.terminations["velocity_fall"] = TerminationTermCfg(func=_fall_and_capture)
  cfg.rewards["velocity"] = RewardTermCfg(func=_physical_velocity, weight=1.0)
