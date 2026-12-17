"""Task-aware imagined trajectories for the G1 velocity continuation."""

import torch
from mjlab.utils.lab_api.math import quat_mul

from supermimic.envs.world_model_env import WorldModelEnv
from supermimic.tasks.task_spec import reference_velocity
from supermimic.tasks.velocity import (
  COMMAND_STEPS,
  REFERENCE,
  SPEED_REWARD_CEILING,
  direction_cost,
  direction_features,
  segment_origin,
  straight_heading_step,
  velocity_score,
)


class VelocityWorldModelEnv(WorldModelEnv):
  full_body_supervision = False
  phase_geometry = None
  support_pose = None
  teacher_start_valid = None
  hand_clearance = None
  upper_body_prior = None
  stance_width_prior = None
  foot_clearance_prior = None
  running_posture_prior = None
  torso_roll_weight = 4.0
  torso_rate_weight = 0.05
  action_rate_weights = None
  period = COMMAND_STEPS
  direction_target = None
  natural = None

  def __init__(self, **kwargs):
    super().__init__(**kwargs)
    command = kwargs["env"].unwrapped.command_manager.get_term("motion")
    self.start_arms = getattr(command, "start_arms", None)
    self.reference = command.reference
    self.palm = command.palm
    self.hand_clearance = getattr(command, "hand_clearance", None)
    self.upper_body_prior = getattr(command, "upper_body_prior", None)
    self.stance_width_prior = getattr(command, "stance_width_prior", None)
    self.foot_clearance_prior = getattr(command, "foot_clearance_prior", None)
    self.running_posture_prior = getattr(command, "running_posture_prior", None)
    self.torso_roll_weight = getattr(command, "torso_roll_weight", 4.0)
    self.torso_rate_weight = getattr(command, "torso_rate_weight", 0.05)
    self.action_rate_weights = getattr(command, "action_rate_weights", None)
    self.gait = command.gait
    self.heading_weight = command.cfg.straight_heading_weight
    self.torso = command.torso
    self.direction_target = command.direction_target
    self.low_speed_precision = getattr(command, "low_speed_precision", None)
    self.natural = command.natural
    if self.direction_target:
      self.direction_ramp = command.direction_ramp
    self.limits = command.robot.data.soft_joint_pos_limits[0].clone()
    self.max_step_reward -= self.representation.dt
    self.max_velocity_reward = SPEED_REWARD_CEILING * self.representation.dt

  def reset(self, batch):
    self.stance_cycle = batch.get("stance_cycle", None)
    self.velocity_row = batch["velocity_row"]
    self.age = batch["velocity_age"]
    if self.direction_target:
      self.segment = batch["segment_origin"]
    if self.natural is not None:
      self.arm_teacher_valid = batch["arm_teacher_valid"]
    if self.heading_weight:
      self.heading_count = batch["straight_count"]
      self.heading_origin = batch["straight_origin"]
    self.period = batch.get("velocity_period", COMMAND_STEPS)
    self.sources = batch["velocity_source"]
    self.windows = batch["velocity_window"]
    self.external = batch["velocity_external"]
    self.teacher_frame = batch.get("teacher_frame", None)
    self.teacher_start_valid = batch.get("teacher_start_valid", None)
    if self.teacher_frame is not None:
      self.teacher_age = self.age
      self.teacher_valid = batch["teacher_valid"]
      self.teacher_yaw = batch["teacher_yaw"]
      if self.full_body_supervision or self.support_pose is not None:
        ends = self.motion.motion_ends
        clip = torch.searchsorted(ends, self.teacher_frame, right=True)
        self.teacher_end = ends[clip]
        if self.support_pose is not None:
          self.teacher_start = torch.where(clip > 0, ends[(clip - 1).clamp_min(0)], 0)
    ends = self.motion.motion_ends
    motion_end = ends[torch.searchsorted(ends, batch["motion_time"], right=True)]
    velocity_end = self.reference.windows[self.windows, 1]
    self.last_frame = torch.where(self.velocity_row, velocity_end, motion_end) - 1
    obs = super().reset(batch)
    if self.stance_cycle is not None:
      # 使用物理回放中实际采集的同一段十帧，包含当前帧和重置填充。
      active = self.stance_cycle & (self.age < self.start_arms.hold + self.start_arms.ramp)
      self._past_sensors = torch.where(active[:, None, None], batch["sensor_window"][:, :-1], self._past_sensors)
      self._latest_sensor = torch.where(active[:, None], batch["actor_obs"], self._latest_sensor)
      obs["history"] = torch.cat((self._past_sensors, self._latest_sensor[:, None]), 1)
    return obs

  def _update_goal(self):
    self.command, source = self.reference.at(
      self.sources, self.windows, self.external, self.age, self.motion_times, self.period, self.stance_cycle
    )
    self.align_reference = self.velocity_row & (source == REFERENCE)
    if self.direction_target:
      self.segment = segment_origin(
        self.segment,
        self.aux_state[:, 3:7],
        self.command,
        self.velocity_row & (source != REFERENCE),
      )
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
    support_context = ()
    if self.support_pose is not None:
      frame = self.teacher_frame + (self.age - self.teacher_age)
      external = (
        self.velocity_row & ~self.align_reference & self.teacher_valid & self.arm_teacher_valid
        & (self.age < self.period) & (frame < self.teacher_end)
      )
      reference = self.align_reference & (self.windows >= self.natural.original_windows)
      start, end = self.reference.windows[self.windows].unbind(-1)
      support_context = (
        torch.where(external, frame, self.motion_times),
        torch.where(external, self.teacher_start, start),
        torch.where(external, self.teacher_end, end),
        external | reference,
      )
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
      self.palm, (self.age, self.period) if self.palm is not None else (),
      hand_clearance=self.hand_clearance,
      low_speed_precision=self.low_speed_precision,
      support_pose=self.support_pose,
      support_pose_context=support_context,
      upper_body_prior=self.upper_body_prior,
      stance_width_prior=self.stance_width_prior,
      foot_clearance_prior=self.foot_clearance_prior,
      running_posture_prior=self.running_posture_prior,
      torso_roll_weight=self.torso_roll_weight,
      torso_rate_weight=self.torso_rate_weight,
      action_rate_weights=self.action_rate_weights,
    )
    if self.direction_target:
      reward = reward - self.direction_ramp * direction_cost(
        self.segment,
        state[:, 3:7],
        state[:, 7 + self.dynamics.num_actions : 10 + self.dynamics.num_actions],
        self.command,
        self.direction_target,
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
    parts = [obs["critic"], self.command]
    if self.direction_target:
      parts.append(direction_features(self.segment, self.aux_state[:, 3:7]))
    obs["critic"] = torch.cat((*parts, self.velocity_row[:, None]), dim=-1)
    obs["align_reference"] = self.align_reference
    if self.teacher_frame is not None:
      # Keep the yaw offset fixed so a turning reference retains its turn.
      aligned = torch.cat((self.aux_state[:, :3], quat_mul(self.teacher_yaw, self.aux_state[:, 3:7])), dim=1)
      frame = self.teacher_frame + (self.age - self.teacher_age)
      _, goal = self.representation.compute_wm_goal(self.motion, frame, aligned)
      matched = self.teacher_valid & (self.age < self.period)
      obs["goal_motion"] = torch.where(matched[:, None], goal, obs["goal_motion"])
      if self.full_body_supervision:
        vx = self.command[:, 0]
        teacher_frame = torch.minimum(frame, self.teacher_end - 1)
        teacher_vx = reference_velocity(self.motion, teacher_frame)[:, 0]
        speed_limit = (0.15 * vx.abs()).clamp_min(0.035)
        obs["full_body_speed_match"] = ~matched | (
          (frame < self.teacher_end) & ((teacher_vx - vx).abs() <= speed_limit)
        )
        if self.phase_geometry is not None:
          with torch.no_grad():
            state = self.representation.reconstruct_full_state(self.aux_state, self.rep_state)
            n = self.dynamics.num_actions
            root, quat, joints, linear, angular, rates = state.split((3, 4, n, 3, 3, n), dim=1)
            pos, ori, vel, _ = self.motion.fk(root, quat, joints, linear, angular, rates)
            current_phase = self.phase_geometry.contact_phase(pos, ori, vel)
            ref_frame = torch.where(matched, teacher_frame, self.motion_times)
            pos, ori, vel, _ = self.motion.body_state(ref_frame)
            ref_phase = self.phase_geometry.contact_phase(pos, ori, vel)
          obs["full_body_phase_match"] = (current_phase < 0) | (ref_phase < 0) | (current_phase == ref_phase)
      if self.natural is not None:
        natural_ref = self.windows >= self.natural.original_windows
        vx, vy, wz = self.command.unbind(-1)
        slow_ref = (vx >= 0.1) & (vx <= 0.85) & (vy.abs() <= 0.05) & (wz.abs() <= 0.1)
        complete_future = self.motion_times + 45 <= self.last_frame
        ref_ok = self.align_reference & (
          (natural_ref & complete_future) | (~natural_ref & ~slow_ref)
        )
        # 在展开中从高速进入低速时沿用已复核教师，或结束该样本的对齐。
        slow_external = (vx >= 0.1) & (vx <= 0.85) & (vy == 0) & (wz == 0)
        matched = matched & (~slow_external | self.arm_teacher_valid)
        obs["arm_valid"] = (self.arm_teacher_valid & matched) | (ref_ok & natural_ref)
        obs["align_reference"] = ref_ok | matched
      else:
        obs["align_reference"] = self.align_reference | matched
    if self.start_arms is not None:
      state = self.representation.reconstruct_full_state(self.aux_state, self.rep_state)
      fwd_ramp = (self.external[:, 0] > 0.05) & (self.external[:, 1].abs() <= 0.05)
      phase, valid, angles, _ = self.start_arms.match(
        self.stance_cycle, self.age, state[:, 3:7], state[:, 36:39], ramp_mask=fwd_ramp
      )
      obs["start_phase"] = phase
      obs["start_arm_angles"] = angles
      obs["arm_valid"] = torch.where(phase > 0, valid, obs["arm_valid"])
      # 站姿和通用起步继续使用原角度目标，已配对的起步可以同时学习全身动作。
      align = phase == 0
      if self.teacher_start_valid is not None:
        align = align | ((phase == 2) & self.teacher_start_valid)
      obs["align_reference"] = obs["align_reference"] & align
    return obs
