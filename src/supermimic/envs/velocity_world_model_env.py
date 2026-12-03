"""Task-aware imagined trajectories for the G1 velocity continuation."""

import torch
from mjlab.utils.lab_api.math import quat_mul

from supermimic.envs.world_model_env import WorldModelEnv
from supermimic.tasks.velocity import (
  COMMAND_STEPS,
  REFERENCE,
  SPEED_REWARD_CEILING,
  straight_heading_step,
  velocity_score,
)


class VelocityWorldModelEnv(WorldModelEnv):
  period = COMMAND_STEPS

  def __init__(self, **kwargs):
    super().__init__(**kwargs)
    command = kwargs["env"].unwrapped.command_manager.get_term("motion")
    self.reference = command.reference
    self.gait = command.gait
    self.heading_weight = command.cfg.straight_heading_weight
    self.torso = command.torso
    self.limits = command.robot.data.soft_joint_pos_limits[0].clone()
    self.max_step_reward -= self.representation.dt
    self.max_velocity_reward = SPEED_REWARD_CEILING * self.representation.dt

  def reset(self, batch):
    self.velocity_row = batch["velocity_row"]
    self.age = batch["velocity_age"]
    if self.heading_weight:
      self.heading_count = batch["straight_count"]
      self.heading_origin = batch["straight_origin"]
    self.period = batch.get("velocity_period", COMMAND_STEPS)
    self.sources = batch["velocity_source"]
    self.windows = batch["velocity_window"]
    self.external = batch["velocity_external"]
    self.teacher_frame = batch.get("teacher_frame", None)
    if self.teacher_frame is not None:
      self.teacher_age = self.age
      self.teacher_valid = batch["teacher_valid"]
      self.teacher_yaw = batch["teacher_yaw"]
    ends = self.motion.motion_ends
    motion_end = ends[torch.searchsorted(ends, batch["motion_time"], right=True)]
    velocity_end = self.reference.windows[self.windows, 1]
    self.last_frame = torch.where(self.velocity_row, velocity_end, motion_end) - 1
    return super().reset(batch)

  def _update_goal(self):
    self.command, source = self.reference.at(
      self.sources, self.windows, self.external, self.age, self.motion_times, self.period
    )
    self.align_reference = self.velocity_row & (source == REFERENCE)
    if self.heading_weight:
      self.heading_before = self.aux_state[:, 3:7]
    super()._update_goal(last_frame=self.last_frame)
    self._task_goal_obs["velocity"] = self.command

  def _compute_commands(self):
    self.age = self.age + 1
    self.motion_times = torch.minimum(self.motion_times + 1, self.last_frame)
    self._update_goal()

  def _score(self, actions):
    motion_reward, motion_fall = super()._score(actions)
    state = self.representation.reconstruct_full_state(self.aux_state, self.rep_state)
    reward, fall = velocity_score(
      state,
      actions,
      self.last_actions,
      self.command,
      self.limits,
      self.motion.fk,
      self.torso,
      self.gait,
      (self.motion_times, self.windows, self.age % self.period, self.align_reference)
      if self.gait is not None else (),
    )
    if self.heading_weight:
      self.heading_count, self.heading_origin, cost, _ = straight_heading_step(
        self.heading_count, self.heading_origin, self.heading_before, state[:, 3:7],
        self.command, self.velocity_row & ~self.align_reference,
      )
      reward = reward - self.heading_weight * cost
    return (
      torch.where(self.velocity_row, reward * self.representation.dt, motion_reward),
      torch.where(
        self.velocity_row, torch.sigmoid(fall / self._termination_softness), motion_fall
      ),
    )

  def get_observations(self):
    obs = super().get_observations()
    obs["critic"] = torch.cat(
      (obs["critic"], self.command, self.velocity_row[:, None]), dim=-1
    )
    obs["align_reference"] = self.align_reference
    if self.teacher_frame is not None:
      # Keep the yaw offset fixed so a turning reference retains its turn.
      aligned = torch.cat((self.aux_state[:, :3], quat_mul(self.teacher_yaw, self.aux_state[:, 3:7])), dim=1)
      frame = self.teacher_frame + (self.age - self.teacher_age)
      _, goal = self.representation.compute_wm_goal(self.motion, frame, aligned)
      matched = self.teacher_valid & (self.age < self.period)
      obs["goal_motion"] = torch.where(matched[:, None], goal, obs["goal_motion"])
      obs["align_reference"] = self.align_reference | matched
    return obs
