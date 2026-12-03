"""Task-aware imagined trajectories for the G1 velocity continuation."""

import torch

from supermimic.envs.world_model_env import WorldModelEnv
from supermimic.tasks.velocity import REFERENCE, SPEED_REWARD_CEILING, velocity_score


class VelocityWorldModelEnv(WorldModelEnv):
  def __init__(self, **kwargs):
    super().__init__(**kwargs)
    command = kwargs["env"].unwrapped.command_manager.get_term("motion")
    self.reference = command.reference
    self.torso = command.torso
    self.limits = command.robot.data.soft_joint_pos_limits[0].clone()
    self.max_step_reward -= self.representation.dt
    self.max_velocity_reward = SPEED_REWARD_CEILING * self.representation.dt

  def reset(self, batch):
    self.velocity_row = batch["velocity_row"]
    self.age = batch["velocity_age"]
    self.sources = batch["velocity_source"]
    self.windows = batch["velocity_window"]
    self.external = batch["velocity_external"]
    return super().reset(batch)

  def _update_goal(self):
    self.command, source, frame = self.reference.at(
      self.sources, self.windows, self.external, self.age
    )
    self.motion_times = torch.where(self.velocity_row, frame, self.motion_times)
    self.align_reference = self.velocity_row & (source == REFERENCE)
    super()._update_goal()
    self._task_goal_obs["velocity"] = self.command

  def _compute_commands(self):
    self.age = self.age + 1
    super()._compute_commands()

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
    )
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
    return obs
