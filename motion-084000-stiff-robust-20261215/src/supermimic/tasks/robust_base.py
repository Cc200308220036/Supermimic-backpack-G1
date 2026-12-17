"""Option B robust motion-base utilities: stiff/damped PD, DR, hand forces, action delay, right-arm aug.

All runtime helpers used inside WorldModelEnv / torch.compile / CUDA Graphs use
pure fixed-shape tensor operations without data-dependent Python control flow.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import (
  ACTUATOR_4010,
  ACTUATOR_5020,
  ACTUATOR_7520_14,
  ACTUATOR_7520_22,
  G1_ACTION_SCALE,
)
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
import mjlab.envs.mdp.dr as dr
from mjlab.managers import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply


_ARMATURE_BY_GROUP: dict[str, float] = {
  "arm_main": ACTUATOR_5020.reflected_inertia,
  "wrist_roll": ACTUATOR_5020.reflected_inertia,
  "wrist_small": ACTUATOR_4010.reflected_inertia,
  "waist_pr": ACTUATOR_5020.reflected_inertia * 2.0,
  "waist_yaw": ACTUATOR_7520_14.reflected_inertia,
  "hip_py": ACTUATOR_7520_14.reflected_inertia,
  "hip_roll_knee": ACTUATOR_7520_22.reflected_inertia,
  "ankle": ACTUATOR_5020.reflected_inertia * 2.0,
}


def load_robust_base_cfg(path: str | Path) -> dict[str, Any]:
  p = Path(path).expanduser().resolve(strict=True)
  return json.loads(p.read_text(encoding="utf-8"))


def configure_robust_base_env(
  env_cfg: ManagerBasedRlEnvCfg,
  design: dict[str, Any],
) -> None:
  """Apply Option B nominal PD gains (with locked original G1_ACTION_SCALE) and DR events."""
  act_cfg = design.get("actuators", {})
  if act_cfg:
    new_actuators: list[BuiltinPositionActuatorCfg] = []
    for group_name, armature in _ARMATURE_BY_GROUP.items():
      if group_name not in act_cfg:
        continue
      g = act_cfg[group_name]
      new_actuators.append(
        BuiltinPositionActuatorCfg(
          target_names_expr=tuple(g["joint_patterns"]),
          stiffness=float(g["stiffness"]),
          damping=float(g["damping"]),
          effort_limit=float(g["effort_limit"]),
          armature=float(armature),
        )
      )
    robot_cfg = env_cfg.scene.entities["robot"]
    robot_cfg.articulation.actuators = tuple(new_actuators)
    if act_cfg.get("preserve_original_action_scale", True):
      env_cfg.actions["joint_pos"].scale = dict(G1_ACTION_SCALE)

  dr_cfg = design.get("dr", {})

  pd_dr = dr_cfg.get("pd_gains", {})
  if pd_dr.get("enabled", False):
    env_cfg.events["pd_gains"] = EventTermCfg(
      func=dr.pd_gains,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",)),
        "kp_range": tuple(float(x) for x in pd_dr["kp_range"]),
        "kd_range": tuple(float(x) for x in pd_dr["kd_range"]),
        "operation": "scale",
      },
    )

  for key in ("arm_joint_friction", "wrist_joint_friction", "waist_leg_joint_friction"):
    f_cfg = dr_cfg.get(key, {})
    if f_cfg.get("enabled", False):
      env_cfg.events[key] = EventTermCfg(
        func=dr.joint_friction,
        mode="startup",
        params={
          "asset_cfg": SceneEntityCfg("robot", joint_names=tuple(f_cfg["joint_patterns"])),
          "ranges": tuple(float(x) for x in f_cfg["range_nm"]),
          "operation": "abs",
        },
      )

  torso_mass = dr_cfg.get("torso_mass_offset", {})
  if torso_mass.get("enabled", False):
    env_cfg.events["torso_mass_offset"] = EventTermCfg(
      func=dr.body_mass,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=tuple(torso_mass["body_names"])),
        "ranges": tuple(float(x) for x in torso_mass["range_kg"]),
        "operation": "add",
      },
    )

  arm_mass = dr_cfg.get("right_arm_mass_scale", {})
  if arm_mass.get("enabled", False):
    env_cfg.events["right_arm_mass_scale"] = EventTermCfg(
      func=dr.body_mass,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=tuple(arm_mass["body_names"])),
        "ranges": tuple(float(x) for x in arm_mass["range_scale"]),
        "operation": "scale",
      },
    )

  # Stash full design on env_cfg for SimContext and runner discovery.
  env_cfg._robust_base_cfg = design


class ActionDelayQueue:
  """Vectorized 0/1/2-step action delay buffer (compatible with sim & CUDA-graphed WM)."""

  def __init__(
    self,
    num_envs: int,
    action_dim: int,
    probs: tuple[float, ...],
    device: str | torch.device,
  ) -> None:
    if len(probs) == 0 or len(probs) > 3:
      raise ValueError(f"ActionDelayQueue supports delays 0..2, got probs={probs}")
    p = torch.tensor(probs, dtype=torch.float32, device=device)
    p = p / p.sum()
    self.probs = p
    self.max_delay = len(probs) - 1
    self.num_envs = num_envs
    self.action_dim = action_dim
    self.device = device
    self.buf = torch.zeros((num_envs, 3, action_dim), dtype=torch.float32, device=device)
    self.delay = torch.zeros((num_envs,), dtype=torch.long, device=device)
    self._arange = torch.arange(num_envs, device=device)
    self.reset_all()

  def _sample_delays(self, n: int) -> torch.Tensor:
    u = torch.rand((n,), device=self.device)
    cdf = torch.cumsum(self.probs, dim=0)
    # Compare u against cdf boundaries without dynamic branching.
    d = torch.zeros((n,), dtype=torch.long, device=self.device)
    for k in range(self.max_delay):
      d = d + (u >= cdf[k]).long()
    return d

  def reset_all(self, init_action: torch.Tensor | None = None) -> None:
    if init_action is None:
      self.buf.zero_()
    else:
      self.buf = init_action.unsqueeze(1).expand(-1, 3, -1).clone()
    self.delay = self._sample_delays(self.num_envs)

  def reset_mask(self, done_mask: torch.Tensor, init_action: torch.Tensor | None = None) -> None:
    """Reset done environments in-place (pure tensor ops, no host sync)."""
    mask = done_mask.bool()
    new_delay = self._sample_delays(self.num_envs)
    self.delay = torch.where(mask, new_delay, self.delay)
    fill = (
      torch.zeros((self.num_envs, 3, self.action_dim), device=self.device)
      if init_action is None
      else init_action.unsqueeze(1).expand(-1, 3, -1)
    )
    self.buf = torch.where(mask[:, None, None], fill, self.buf)

  def step(self, action: torch.Tensor) -> torch.Tensor:
    """Push current policy action (lag 0) and return the delayed executed action."""
    # Functional shift keeps autograd intact during WM BPTT!
    self.buf = torch.stack((action, self.buf[:, 0], self.buf[:, 1]), dim=1)
    d = self.delay
    out = torch.where(d[:, None] == 0, self.buf[:, 0], self.buf[:, 1])
    if self.max_delay >= 2:
      out = torch.where(d[:, None] >= 2, self.buf[:, 2], out)
    return out


class HandForceManager:
  """Applies sustained + sudden-unload external push forces on G1's right hand in MuJoCo."""

  def __init__(
    self,
    env: ManagerBasedRlEnv,
    cfg: dict[str, Any],
    device: str | torch.device,
  ) -> None:
    self.env = env
    self.cfg = cfg
    self.device = device
    self.num_envs = env.num_envs
    self.robot = env.scene["robot"]
    body_name = cfg.get("body_name", "right_wrist_yaw_link")
    if body_name not in self.robot.body_names:
      raise ValueError(f"HandForceManager: body {body_name!r} not in robot.body_names")
    self.local_body_id = self.robot.body_names.index(body_name)
    self.body_ids = torch.tensor([self.local_body_id], dtype=torch.long, device=device)
    self.max_force = float(cfg.get("sim_ctx_max_force_n", 25.0))
    self.max_ref_speed = float(cfg.get("max_ref_speed_m_s", 0.25))
    self.active_prob = float(cfg.get("active_prob", 0.45))
    self.fx_range = tuple(float(x) for x in cfg.get("force_x_range_n", (-22.0, 8.0)))
    self.fy_range = tuple(float(x) for x in cfg.get("force_y_range_n", (-8.0, 8.0)))
    self.fz_range = tuple(float(x) for x in cfg.get("force_z_range_n", (-8.0, 8.0)))
    self.hold_range = tuple(int(x) for x in cfg.get("hold_steps_range", (20, 90)))
    self.unload_range = tuple(int(x) for x in cfg.get("unload_steps_range", (1, 10)))
    self.rest_range = tuple(int(x) for x in cfg.get("rest_steps_range", (25, 100)))

    # State machine per env: 0=rest, 1=hold, 2=unload
    self.phase = torch.zeros((self.num_envs,), dtype=torch.long, device=device)
    self.timer = torch.zeros((self.num_envs,), dtype=torch.long, device=device)
    self.unload_total = torch.ones((self.num_envs,), dtype=torch.long, device=device)
    self.target_force_b = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=device)
    self.current_force_b = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=device)
    self._zero_torque = torch.zeros((self.num_envs, 1, 3), dtype=torch.float32, device=device)
    self.reset_all()

  def _rand_int(self, lo: int, hi: int, n: int) -> torch.Tensor:
    return torch.randint(lo, hi + 1, (n,), device=self.device, dtype=torch.long)

  def _sample_force_b(self, n: int) -> torch.Tensor:
    u = torch.rand((n, 3), device=self.device)
    lo = torch.tensor([self.fx_range[0], self.fy_range[0], self.fz_range[0]], device=self.device)
    hi = torch.tensor([self.fx_range[1], self.fy_range[1], self.fz_range[1]], device=self.device)
    f = lo + u * (hi - lo)
    return f.clamp(-self.max_force, self.max_force)

  def reset_all(self) -> None:
    self.phase.zero_()
    self.timer = self._rand_int(self.rest_range[0], self.rest_range[1], self.num_envs)
    self.unload_total.fill_(1)
    self.target_force_b.zero_()
    self.current_force_b.zero_()
    self.env._hand_force_b = self.current_force_b
    self._write_wrench()

  def reset_mask(self, done_mask: torch.Tensor) -> None:
    mask = done_mask.bool()
    new_rest = self._rand_int(self.rest_range[0], self.rest_range[1], self.num_envs)
    self.phase = torch.where(mask, torch.zeros_like(self.phase), self.phase)
    self.timer = torch.where(mask, new_rest, self.timer)
    self.current_force_b = torch.where(mask[:, None], torch.zeros_like(self.current_force_b), self.current_force_b)
    self.target_force_b = torch.where(mask[:, None], torch.zeros_like(self.target_force_b), self.target_force_b)
    self.env._hand_force_b = self.current_force_b
    self._write_wrench()

  def step(self, ref_horiz_speed: torch.Tensor | None = None) -> torch.Tensor:
    """Advance push-hold-unload state machine, apply wrench in MuJoCo, return root-frame force (N).

    When ``ref_horiz_speed`` is provided, pushes only activate on low-speed/standing
    clips (< max_ref_speed) and clear if the reference transitions into brisk walking/running,
    preserving clean symmetric locomotion gait.
    """
    self.timer = self.timer - 1
    expired = self.timer <= 0

    low_speed = (
      ref_horiz_speed < self.max_ref_speed
      if ref_horiz_speed is not None
      else torch.ones((self.num_envs,), dtype=torch.bool, device=self.device)
    )
    fast_walk = (
      ref_horiz_speed > (self.max_ref_speed + 0.15)
      if ref_horiz_speed is not None
      else torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
    )

    # Transitions on expiration
    from_rest = expired & (self.phase == 0)
    from_hold = expired & (self.phase == 1)
    from_unload = (expired & (self.phase == 2)) | fast_walk

    activate = (
      from_rest
      & low_speed
      & ~fast_walk
      & (torch.rand((self.num_envs,), device=self.device) < self.active_prob)
    )
    stay_rest = from_rest & ~activate

    new_hold = self._rand_int(self.hold_range[0], self.hold_range[1], self.num_envs)
    new_unload = self._rand_int(self.unload_range[0], self.unload_range[1], self.num_envs)
    new_rest = self._rand_int(self.rest_range[0], self.rest_range[1], self.num_envs)
    new_force = self._sample_force_b(self.num_envs)

    self.phase = torch.where(activate, torch.ones_like(self.phase), self.phase)
    self.phase = torch.where(from_hold, torch.full_like(self.phase, 2), self.phase)
    self.phase = torch.where(from_unload, torch.zeros_like(self.phase), self.phase)

    self.timer = torch.where(activate, new_hold, self.timer)
    self.timer = torch.where(stay_rest | from_unload, new_rest, self.timer)
    self.timer = torch.where(from_hold, new_unload, self.timer)
    self.unload_total = torch.where(from_hold, new_unload, self.unload_total)
    self.target_force_b = torch.where(activate[:, None], new_force, self.target_force_b)

    # Compute current force in root body frame
    frac = (self.timer.float() / self.unload_total.float().clamp(min=1.0)).clamp(0.0, 1.0)
    f = torch.zeros_like(self.current_force_b)
    f = torch.where((self.phase == 1)[:, None], self.target_force_b, f)
    f = torch.where((self.phase == 2)[:, None], self.target_force_b * frac[:, None], f)
    self.current_force_b = f
    self.env._hand_force_b = self.current_force_b
    self._write_wrench()
    return self.current_force_b

  def _write_wrench(self) -> None:
    root_quat = self.robot.data.root_link_quat_w
    force_w = quat_apply(root_quat, self.current_force_b).unsqueeze(1)
    self.robot.write_external_wrench_to_sim(
      force_w, self._zero_torque, body_ids=self.body_ids
    )


class WMHandForceSchedule:
  """CUDA-graph-safe 32-step hand-force schedule for WorldModelEnv imagination."""

  def __init__(self, cfg: dict[str, Any], device: str | torch.device) -> None:
    self.device = device
    self.max_force = float(cfg.get("sim_ctx_max_force_n", 25.0))
    self.max_ref_speed = float(cfg.get("max_ref_speed_m_s", 0.25))
    self.active_prob = float(cfg.get("wm_rollout_active_prob", cfg.get("active_prob", 0.45)))
    self.unload_prob = float(cfg.get("wm_unload_prob", 0.65))
    self.lo = torch.tensor(
      [
        float(cfg.get("force_x_range_n", (-22.0, 8.0))[0]),
        float(cfg.get("force_y_range_n", (-8.0, 8.0))[0]),
        float(cfg.get("force_z_range_n", (-8.0, 8.0))[0]),
      ],
      device=device,
    ) / self.max_force
    self.hi = torch.tensor(
      [
        float(cfg.get("force_x_range_n", (-22.0, 8.0))[1]),
        float(cfg.get("force_y_range_n", (-8.0, 8.0))[1]),
        float(cfg.get("force_z_range_n", (-8.0, 8.0))[1]),
      ],
      device=device,
    ) / self.max_force
    self._t: torch.Tensor | None = None
    self._start_t: torch.Tensor | None = None
    self._unload_t: torch.Tensor | None = None
    self._unload_len: torch.Tensor | None = None
    self._force_norm: torch.Tensor | None = None

  def reset(
    self,
    batch_size: int,
    init_force_norm: torch.Tensor,
    ref_horiz_speed: torch.Tensor | None = None,
  ) -> None:
    self._t = torch.zeros((), dtype=torch.float32, device=self.device)
    u = torch.rand((batch_size, 3), device=self.device)
    sampled = (self.lo + u * (self.hi - self.lo)).clamp(-1.0, 1.0)
    low_speed = (
      ref_horiz_speed < self.max_ref_speed
      if ref_horiz_speed is not None
      else torch.ones((batch_size,), dtype=torch.bool, device=self.device)
    )
    # Keep existing force if already non-zero in buffer start state; otherwise sample new push on low-speed clips only.
    has_init = (init_force_norm.abs().sum(dim=-1) > 0.05) & low_speed
    activate = has_init | (low_speed & (torch.rand((batch_size,), device=self.device) < self.active_prob))
    self._force_norm = torch.where(has_init[:, None], init_force_norm, sampled)
    self._force_norm = torch.where(activate[:, None], self._force_norm, torch.zeros_like(self._force_norm))
    start_new = torch.randint(0, 12, (batch_size,), device=self.device)
    self._start_t = torch.where(has_init, torch.zeros_like(start_new), start_new)
    do_unload = torch.rand((batch_size,), device=self.device) < self.unload_prob
    unload_at = self._start_t + torch.randint(6, 20, (batch_size,), device=self.device)
    self._unload_t = torch.where(do_unload, unload_at, torch.full_like(unload_at, 999))
    self._unload_len = torch.randint(1, 7, (batch_size,), device=self.device).float()

  def current_norm(self) -> torch.Tensor:
    t = self._t
    started = t >= self._start_t.float()
    after_unload = (t - self._unload_t.float()).clamp(min=0.0)
    scale = (1.0 - after_unload / self._unload_len).clamp(0.0, 1.0)
    scale = torch.where(started, scale, torch.zeros_like(scale))
    return self._force_norm * scale[:, None]

  def advance(self) -> None:
    self._t = self._t + 1.0


class RightArmGoalAugmenter:
  """CUDA-graph-safe smooth right-arm trajectory offset for WorldModelEnv.

  Applies the exact same smooth (delta_q, delta_dq) to:
    1) actor/wm motion goal window (10 strided future frames), AND
    2) reference joint_pos/joint_vel used to compute target body poses via motion.fk.
  """

  def __init__(
    self,
    cfg: dict[str, Any],
    joint_names: list[str],
    soft_limits: torch.Tensor,
    dt: float,
    device: str | torch.device,
  ) -> None:
    self.device = device
    self.dt = float(dt)
    self.max_ref_speed = float(cfg.get("max_ref_speed_m_s", 0.25))
    self.prob = float(cfg.get("prob", 0.35))
    self.ramp_steps = max(1, int(cfg.get("ramp_steps", 16)))
    target_names = cfg["joint_names"]
    self.arm_ids = torch.tensor(
      [joint_names.index(n) for n in target_names], dtype=torch.long, device=device
    )
    self.max_delta = torch.tensor(cfg["max_delta_rad"], dtype=torch.float32, device=device)
    self.lo = soft_limits[self.arm_ids, 0].detach().clone()
    self.hi = soft_limits[self.arm_ids, 1].detach().clone()
    self._t: torch.Tensor | None = None
    self._delta_target: torch.Tensor | None = None

  def reset(
    self, batch_size: int, ref_horiz_speed: torch.Tensor | None = None
  ) -> None:
    self._t = torch.zeros((), dtype=torch.float32, device=self.device)
    low_speed = (
      ref_horiz_speed < self.max_ref_speed
      if ref_horiz_speed is not None
      else torch.ones((batch_size,), dtype=torch.bool, device=self.device)
    )
    active = (low_speed & (torch.rand((batch_size,), device=self.device) < self.prob)).float()
    raw = (torch.rand((batch_size, self.arm_ids.numel()), device=self.device) * 2.0 - 1.0) * self.max_delta
    self._delta_target = raw * active[:, None]

  def _profile(self, step_offset: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Cubic smoothstep alpha(t) and d(alpha)/dt at step = self._t + step_offset."""
    u = ((self._t + step_offset) / float(self.ramp_steps)).clamp(0.0, 1.0)
    alpha = u * u * (3.0 - 2.0 * u)
    dalpha_dt = (6.0 * u * (1.0 - u)) / (float(self.ramp_steps) * self.dt)
    return alpha, dalpha_dt

  def augment_frame(
    self, ref_q: torch.Tensor, ref_dq: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    alpha, dalpha_dt = self._profile(0.0)
    q = ref_q.clone()
    dq = ref_dq.clone()
    q_arm = (q[:, self.arm_ids] + alpha * self._delta_target).clamp(self.lo, self.hi)
    q[:, self.arm_ids] = q_arm
    dq[:, self.arm_ids] = dq[:, self.arm_ids] + dalpha_dt * self._delta_target
    return q, dq

  def augment_goal_content(
    self,
    wm_goal: torch.Tensor,
    actor_goal: torch.Tensor,
    num_joints: int,
    num_frames: int = 10,
    stride: int = 5,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Perturb the joint_pos & joint_vel slices of all 10 future goal frames."""
    frame_dim = 2 * num_joints
    wm_out = wm_goal.clone()
    act_out = actor_goal.clone()
    for f in range(num_frames):
      alpha, dalpha_dt = self._profile(float(f * stride))
      base = f * frame_dim
      q_idx = base + self.arm_ids
      dq_idx = base + num_joints + self.arm_ids
      q_new = (wm_out[:, q_idx] + alpha * self._delta_target).clamp(self.lo, self.hi)
      dq_new = wm_out[:, dq_idx] + dalpha_dt * self._delta_target
      wm_out[:, q_idx] = q_new
      wm_out[:, dq_idx] = dq_new
      act_out[:, q_idx] = q_new
      act_out[:, dq_idx] = dq_new
    return wm_out, act_out

  def advance(self) -> None:
    self._t = self._t + 1.0
