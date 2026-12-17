"""Differentiable world model environment for motion tracking.

Replaces the physics simulator with a learned ``Dynamics`` + ``StateRepresentation``
while a reference motion clip supplies per-frame goals. The env holds state only
after ``reset()``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from supermimic.tasks.robust_base import (
  RightArmGoalAugmenter,
  WMHandForceSchedule,
)
from supermimic.tasks.task_spec import TaskSpec, build_actor_obs_td

if TYPE_CHECKING:
  from mjlab.rl import RslRlVecEnvWrapper

  from supermimic.models import Dynamics
  from supermimic.replay_buffer import ReplayBuffer
  from supermimic.representations import StateRepresentation


class WorldModelEnv:
  """Differentiable world model env for motion tracking.

  Observations hold the sensor ``history`` (B, history_length, sensor_dim), the
  privileged ``critic`` input and one ``goal_<name>`` per task. ``task_specs[0]``
  is the motion task, whose goal is the actor half of the motion target.
  """

  def __init__(
    self,
    dynamics: Dynamics,
    representation: StateRepresentation,
    env: RslRlVecEnvWrapper,
    task_specs: list[TaskSpec],
    history_length: int,
    termination_softness: float,
    *,
    velocity_distillation: bool = False,
    share_reset_sensor: bool = False,
  ) -> None:
    assert task_specs[0].name == "motion", "task_specs[0] must be the motion task"
    self.dynamics = dynamics
    self.representation = representation
    self.task_specs = task_specs
    self.history_length = history_length
    self.velocity_distillation = velocity_distillation
    self._share_reset_sensor = share_reset_sensor

    # Analytic per-step reward ceiling: positive tracking-reward weights, dt-scaled.
    self.max_step_reward = env.unwrapped.step_dt * sum(
      term.weight for term in env.cfg.rewards.values() if term.weight > 0.0
    )

    # Reference-motion buffers.
    motion_cmd = env.unwrapped.command_manager.get_term("motion")
    self.motion = motion_cmd.motion
    self._anchor_index = motion_cmd.motion_anchor_body_index

    # Optional Option-B robust base configuration.
    robust_cfg = getattr(env.unwrapped.cfg, "_robust_base_cfg", None) or {}
    self._robust_cfg = robust_cfg
    rew_cfg = robust_cfg.get("rewards", {})
    self._action_rate_weight = float(rew_cfg.get("action_rate_weight", 0.1))
    self._action_acc_weight = float(rew_cfg.get("action_acc_weight", 0.0))
    self._joint_limit_weight = float(rew_cfg.get("joint_limit_weight", 2.0))
    self._waist_calm_vel_weight = float(rew_cfg.get("waist_calm_vel_weight", 0.0))
    self._waist_calm_pos_weight = float(rew_cfg.get("waist_calm_pos_weight", 0.0))
    self._waist_calm_speed_max = float(rew_cfg.get("waist_calm_speed_max", 0.25))
    joint_names = list(env.unwrapped.scene["robot"].joint_names)
    self._waist_pr_indices = (
      joint_names.index("waist_roll_joint") if "waist_roll_joint" in joint_names else 13,
      joint_names.index("waist_pitch_joint") if "waist_pitch_joint" in joint_names else 14,
    )

    delay_cfg = robust_cfg.get("action_delay", {})
    self._delay_cdf: torch.Tensor | None = None
    self._delay_max = 0
    if delay_cfg.get("enabled", False):
      probs = torch.tensor(
        [float(x) for x in delay_cfg["probs"]],
        dtype=torch.float32,
        device=self.motion.joint_pos.device,
      )
      probs = probs / probs.sum()
      self._delay_cdf = torch.cumsum(probs, dim=0)
      self._delay_max = len(probs) - 1
    self._delay_buf: torch.Tensor | None = None
    self._delay_idx: torch.Tensor | None = None

    hf_cfg = robust_cfg.get("hand_force", {})
    self._wm_hand_force: WMHandForceSchedule | None = (
      WMHandForceSchedule(hf_cfg, device=self.motion.joint_pos.device)
      if hf_cfg.get("enabled", False)
      else None
    )

    arm_aug_cfg = robust_cfg.get("right_arm_aug", {})
    self._right_arm_aug: RightArmGoalAugmenter | None = (
      RightArmGoalAugmenter(
        arm_aug_cfg,
        joint_names=joint_names,
        soft_limits=self.representation._soft_joint_pos_limits,
        dt=self.representation.dt,
        device=self.motion.joint_pos.device,
      )
      if arm_aug_cfg.get("enabled", False)
      else None
    )

    if termination_softness <= 0.0:
      raise ValueError(
        f"termination_softness must be positive, got {termination_softness}"
      )
    terms = env.cfg.terminations
    self._termination_softness = termination_softness
    self._anchor_pos_threshold = terms["anchor_pos"].params["threshold"]
    self._anchor_ori_threshold = terms["anchor_ori"].params["threshold"]

  def reset(self, batch: TensorDict) -> TensorDict:
    """Reset state, goals and sensor history to ``batch``."""
    full_states = batch["state"]
    self.aux_state = self.representation.extract_aux_state(full_states).detach()
    self.rep_state = self.representation.represent(full_states).detach()
    self.joint_state = self.representation.joint_state(self.rep_state)
    # Raw policy outputs (pre-scale/offset). Dynamics handles the transform;
    # the reward path consumes these directly.
    self.last_actions = batch["prev_action"].detach()
    self.prev_last_actions = batch.get("prev2_action", batch["prev_action"]).detach()
    self.sim_ctx = batch["sim_ctx"]
    self.motion_times = batch["motion_time"]
    if self._delay_cdf is not None:
      B = self.last_actions.shape[0]
      self._delay_buf = torch.stack(
        (self.last_actions, self.last_actions, self.last_actions), dim=1
      )
      u = torch.rand((B,), device=self.last_actions.device)
      d = torch.zeros((B,), dtype=torch.long, device=self.last_actions.device)
      for k in range(self._delay_max):
        d = d + (u >= self._delay_cdf[k]).long()
      self._delay_idx = d
    if self._wm_hand_force is not None or self._right_arm_aug is not None:
      ref_horiz_speed = torch.linalg.norm(
        self.motion.root_lin_vel_w[self.motion_times, :2], dim=-1
      )
    else:
      ref_horiz_speed = None
    if self._wm_hand_force is not None:
      self._wm_hand_force.reset(
        self.sim_ctx.shape[0], self.sim_ctx[..., -3:], ref_horiz_speed=ref_horiz_speed
      )
      self.sim_ctx = torch.cat([self.sim_ctx[..., :-3], self._wm_hand_force.current_norm()], dim=-1)
    if self._right_arm_aug is not None:
      self._right_arm_aug.reset(self.sim_ctx.shape[0], ref_horiz_speed=ref_horiz_speed)
    if self.velocity_distillation:
      self._velocity_rows = batch["distillation_velocity"]
      ends = self.motion.motion_ends
      self._last_frame = ends[torch.searchsorted(ends, self.motion_times, right=True)] - 1
      self._within_clip = torch.ones_like(self._velocity_rows)
    self._update_goal()
    if self.history_length > 1:
      self._past_sensors = self._warmstart_past_sensors(batch)
    self._latest_sensor = self._synth_sensor()
    if self.history_length > 1 and self._share_reset_sensor:
      self._past_sensors = torch.where(
        batch["pad_mask"][:, :-1].all(dim=1)[:, None, None],
        self._latest_sensor[:, None, :],
        self._past_sensors,
      )
    return self.get_observations()

  def step(
    self, actions: torch.Tensor
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor]:
    """Advance one step. Termination and reward score the post-step state against
    the pre-step reference frame, as the simulator does before advancing the clip."""
    if self._delay_cdf is not None:
      self._delay_buf = torch.stack(
        (actions, self._delay_buf[:, 0], self._delay_buf[:, 1]), dim=1
      )
      exec_actions = torch.where(
        self._delay_idx[:, None] == 0, self._delay_buf[:, 0], self._delay_buf[:, 1]
      )
      if self._delay_max >= 2:
        exec_actions = torch.where(
          self._delay_idx[:, None] >= 2, self._delay_buf[:, 2], exec_actions
        )
    else:
      exec_actions = actions
    self.aux_state, self.rep_state = self.dynamics(
      self.rep_state, exec_actions, self.aux_state, self.sim_ctx
    )
    self.joint_state = self.representation.joint_state(self.rep_state)
    rewards, term_prob = self._score(actions)
    if self.velocity_distillation:
      rewards = rewards * self._within_clip
      self._within_clip = self._within_clip & (self.motion_times < self._last_frame)
      term_prob = torch.where(self._within_clip, term_prob, 1.0)
    self.prev_last_actions = self.last_actions
    self.last_actions = actions

    if self._wm_hand_force is not None:
      self._wm_hand_force.advance()
      self.sim_ctx = torch.cat([self.sim_ctx[..., :-3], self._wm_hand_force.current_norm()], dim=-1)
    if self._right_arm_aug is not None:
      self._right_arm_aug.advance()

    self._compute_commands()

    if self.history_length > 1:
      self._past_sensors = torch.cat(
        [self._past_sensors[:, 1:], self._latest_sensor.unsqueeze(1)], dim=1
      )
    self._latest_sensor = self._synth_sensor()

    return self.get_observations(), rewards, term_prob

  def _score(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    term_prob = self._compute_term_prob(self.aux_state, *self._ref_body_state[:2])
    rewards = self.representation.compute_wm_reward_from_reference(
      self.rep_state,
      self.aux_state,
      self.joint_state,
      actions,
      self.last_actions,
      *self._ref_body_state,
      prev_last_action=self.prev_last_actions,
      action_rate_weight=self._action_rate_weight,
      action_acc_weight=self._action_acc_weight,
      joint_limit_weight=self._joint_limit_weight,
      ref_joint_pos=self._ref_joint_pos,
      ref_joint_vel=self._ref_joint_vel,
      waist_pr_indices=self._waist_pr_indices,
      waist_calm_vel_weight=self._waist_calm_vel_weight,
      waist_calm_pos_weight=self._waist_calm_pos_weight,
      waist_calm_speed_max=self._waist_calm_speed_max,
    )
    return rewards, term_prob

  def _synth_sensor(self) -> torch.Tensor:
    """Synthesize the actor's sensor from the current WM state."""
    return self.representation.compute_actor_sensor(
      self.rep_state,
      self.sim_ctx,
      aux_state=self.aux_state,
      joint_state=self.joint_state,
      last_action=self.last_actions,
      noisy=True,
    )

  def get_observations(self) -> TensorDict:
    history = self._latest_sensor.unsqueeze(1)
    if self.history_length > 1:
      history = torch.cat([self._past_sensors, history], dim=1)
    critic = torch.cat([self.rep_state, self._wm_goal_obs, self.sim_ctx], dim=-1)
    if self.velocity_distillation:
      critic = torch.cat(
        (critic, self._task_goal_obs["velocity"], self._velocity_rows[:, None]), dim=-1
      )
    return build_actor_obs_td(self._task_goal_obs, history, critic)

  def _compute_term_prob(
    self,
    aux_state: torch.Tensor,
    ref_body_pos_w: torch.Tensor,
    ref_body_quat_w: torch.Tensor,
  ) -> torch.Tensor:
    """Soft termination from the real threshold rules."""
    anchor_pos_w = ref_body_pos_w[:, self._anchor_index]
    anchor_quat_w = ref_body_quat_w[:, self._anchor_index]
    root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
    height_error = (anchor_pos_w[..., 2] - root_pos[..., 2]).abs()
    # Gravity's z in a body frame is 2(x^2 + y^2) - 1 for a unit quaternion.
    ref_gravity_z = 2 * (anchor_quat_w[..., 1:3] ** 2).sum(-1) - 1.0
    root_gravity_z = 2 * (root_quat[..., 1:3] ** 2).sum(-1) - 1.0
    tilt_error = (ref_gravity_z - root_gravity_z).abs()
    normalized_error = torch.maximum(
      height_error / self._anchor_pos_threshold,
      tilt_error / self._anchor_ori_threshold,
    )
    return torch.sigmoid((normalized_error - 1.0) / self._termination_softness)

  def _compute_commands(self) -> None:
    """Advance the reference clip one frame (clamped at clip ends) and refresh."""
    next_motion_times = self.motion_times + 1
    # Membership in the sorted clip ends; torch.isin syncs the host on long lists.
    ends = self.motion.motion_ends
    pos = torch.searchsorted(ends, next_motion_times).clamp(max=ends.numel() - 1)
    at_end = ends[pos] == next_motion_times
    self.motion_times = torch.where(at_end, self.motion_times, next_motion_times)
    self._update_goal()

  def _update_goal(self, *, last_frame: torch.Tensor | None = None) -> None:
    """Compute the reference body state at ``motion_times`` and rebuild goals."""
    ref_q = self.motion.joint_pos[self.motion_times]
    ref_dq = self.motion.joint_vel[self.motion_times]
    if self._right_arm_aug is not None:
      ref_q, ref_dq = self._right_arm_aug.augment_frame(ref_q, ref_dq)
      self._ref_body_state = self.motion.fk(
        self.motion.root_pos_w[self.motion_times],
        self.motion.root_quat_w[self.motion_times],
        ref_q,
        self.motion.root_lin_vel_w[self.motion_times],
        self.motion.root_ang_vel_w[self.motion_times],
        ref_dq,
      )
    else:
      self._ref_body_state = self.motion.body_state(self.motion_times)
    self._ref_joint_pos = ref_q
    self._ref_joint_vel = ref_dq
    self._wm_goal_obs, actor_goal = self.representation.compute_wm_goal(
      self.motion, self.motion_times, self.aux_state, last_frame=last_frame
    )
    if self._right_arm_aug is not None:
      self._wm_goal_obs, actor_goal = self._right_arm_aug.augment_goal_content(
        self._wm_goal_obs, actor_goal, self.representation.num_joints
      )
    self._task_goal_obs = {"motion": actor_goal}
    for ts in self.task_specs[1:]:
      self._task_goal_obs[ts.name] = ts.extract_training_goal(
        self.motion, self.motion_times, self.aux_state
      )

  def _warmstart_past_sensors(self, batch: TensorDict) -> torch.Tensor:
    """Noise the sampled predecessor window; clamp-padded slots (before the
    episode start) share the oldest real frame's single noise realization, the
    way the real-sim ring's reset padding does."""
    noisy = self.representation.add_proprio_noise(batch["sensor_window"][:, :-1])
    pad = batch["pad_mask"][:, :-1]  # padding is a leading run (sample_causal)
    first_real = (~pad).int().argmax(dim=1)
    shared = noisy[torch.arange(len(noisy), device=noisy.device), first_real]
    return torch.where(pad.unsqueeze(-1), shared.unsqueeze(1), noisy)


def sample_start(
  buffer: ReplayBuffer,
  history_length: int,
  batch_size: int,
  env_indices: torch.Tensor | None = None,
) -> TensorDict:
  """Start states for :meth:`WorldModelEnv.reset`. With history_length > 1 each carries
  ``sensor_window``, the H frames ending at it, and ``pad_mask``, their padded slots."""
  if history_length == 1:
    if env_indices is None:
      return buffer.sample(1, batch_size).squeeze(1)
    return buffer.sample(1, batch_size, env_indices=env_indices).squeeze(1)
  if env_indices is None:
    window, padded = buffer.sample_causal(history_length, batch_size)
  else:
    window, padded = buffer.sample_causal(history_length, batch_size, env_indices=env_indices)
  return window[:, -1].set("sensor_window", window["actor_obs"]).set("pad_mask", padded)
