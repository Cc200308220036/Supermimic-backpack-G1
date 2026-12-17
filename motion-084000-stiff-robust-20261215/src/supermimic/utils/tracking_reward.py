"""Gaussian-kernel tracking reward on world-frame bodies.

Mirrors ``mjlab.tasks.tracking.tracking_env_cfg.rewards``: each tracking term is
``weight * exp(-err_sq / std**2)``, plus the action-rate and joint-limit penalties;
body targets are re-anchored to the predicted root xy + yaw, matching
``MotionCommand.update_relative_body_poses`` and ``to_robot_heading``.
"""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_inv, quat_mul, yaw_quat

from supermimic.utils.helpers import rotation_error_magnitude, small_matmul


def _reanchor_targets(
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  target_lin_vel: torch.Tensor,
  target_ang_vel: torch.Tensor,
  aux_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Re-anchor target bodies to the predicted root xy + yaw in ``aux_state``.

  The frame keeps the target root's z and roll/pitch; velocities only rotate.
  """
  delta_pos = torch.cat([aux_state[..., :2], target_pos[..., 0, 2:3]], dim=-1)
  delta_mat = matrix_from_quat(
    yaw_quat(quat_mul(aux_state[..., 3:7], quat_inv(target_quat[..., 0, :])))
  ).unsqueeze(-3)

  def rotate(vec: torch.Tensor) -> torch.Tensor:
    return small_matmul(delta_mat, vec.unsqueeze(-1))[..., 0]

  tgt_pos = delta_pos.unsqueeze(-2) + rotate(target_pos - target_pos[..., 0:1, :])
  tgt_mat = small_matmul(delta_mat, matrix_from_quat(target_quat))
  return tgt_pos, tgt_mat, rotate(target_lin_vel), rotate(target_ang_vel)


def tracking_reward(
  aux_state: torch.Tensor,
  pred_pos: torch.Tensor,
  pred_rot_mat: torch.Tensor,
  pred_lin_vel: torch.Tensor,
  pred_ang_vel: torch.Tensor,
  joint_state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  target_lin_vel: torch.Tensor,
  target_ang_vel: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  dt: float,
  *,
  prev_last_action: torch.Tensor | None = None,
  action_rate_weight: float = 0.1,
  action_acc_weight: float = 0.0,
  joint_limit_weight: float = 2.0,
  ref_joint_pos: torch.Tensor | None = None,
  ref_joint_vel: torch.Tensor | None = None,
  waist_pr_indices: tuple[int, int] = (13, 14),
  waist_calm_vel_weight: float = 0.0,
  waist_calm_pos_weight: float = 0.0,
  waist_calm_speed_max: float = 0.25,
) -> torch.Tensor:
  """Gaussian-kernel reward matching the motion-tracking env.

  ``pred_*`` are the predicted bodies in the world frame and ``aux_state`` the
  predicted root pose the targets are re-anchored to.
  """
  tgt_pos, tgt_mat, tgt_lin_vel, tgt_ang_vel = _reanchor_targets(
    target_pos, target_quat, target_lin_vel, target_ang_vel, aux_state
  )

  terms: list[tuple[torch.Tensor, float, float]] = [
    (torch.sum((pred_pos[..., 0, :] - target_pos[..., 0, :]) ** 2, dim=-1), 0.5, 0.3),
    (
      rotation_error_magnitude(
        pred_rot_mat[..., 0, :, :], matrix_from_quat(target_quat[..., 0, :])
      )
      ** 2,
      0.5,
      0.4,
    ),
    (torch.sum((pred_pos - tgt_pos) ** 2, dim=-1).mean(-1), 1.0, 0.3),
    ((rotation_error_magnitude(pred_rot_mat, tgt_mat) ** 2).mean(-1), 1.0, 0.4),
    (torch.sum((pred_lin_vel - tgt_lin_vel) ** 2, dim=-1).mean(-1), 1.0, 1.0),
    (torch.sum((pred_ang_vel - tgt_ang_vel) ** 2, dim=-1).mean(-1), 1.0, 3.14),
  ]
  reward = sum(w * torch.exp(-err / std**2) for err, w, std in terms)
  action_rate = torch.sum((action - last_action) ** 2, dim=-1)
  joint_pos, joint_vel = joint_state.chunk(2, dim=-1)
  lo, hi = soft_joint_pos_limits.unbind(-1)
  joint_limit = ((lo - joint_pos).clamp(min=0) + (joint_pos - hi).clamp(min=0)).sum(-1)
  penalty = action_rate_weight * action_rate + joint_limit_weight * joint_limit

  if action_acc_weight > 0.0 and prev_last_action is not None:
    action_acc = torch.sum((action - 2.0 * last_action + prev_last_action) ** 2, dim=-1)
    penalty = penalty + action_acc_weight * action_acc

  if (waist_calm_vel_weight > 0.0 or waist_calm_pos_weight > 0.0) and ref_joint_pos is not None:
    # Smooth low-speed gate based on target pelvis horizontal speed.
    ref_horiz_speed = torch.linalg.norm(target_lin_vel[..., 0, :2], dim=-1)
    calm_gate = torch.sigmoid((waist_calm_speed_max - ref_horiz_speed) / 0.05)
    w0, w1 = waist_pr_indices
    if waist_calm_vel_weight > 0.0:
      ref_wvel = (
        torch.stack((ref_joint_vel[..., w0], ref_joint_vel[..., w1]), dim=-1)
        if ref_joint_vel is not None
        else 0.0
      )
      pred_wvel = torch.stack((joint_vel[..., w0], joint_vel[..., w1]), dim=-1)
      waist_vel_err = torch.sum((pred_wvel - ref_wvel) ** 2, dim=-1)
      penalty = penalty + waist_calm_vel_weight * calm_gate * waist_vel_err
    if waist_calm_pos_weight > 0.0:
      ref_wpos = torch.stack((ref_joint_pos[..., w0], ref_joint_pos[..., w1]), dim=-1)
      pred_wpos = torch.stack((joint_pos[..., w0], joint_pos[..., w1]), dim=-1)
      waist_pos_err = torch.sum((pred_wpos - ref_wpos) ** 2, dim=-1)
      penalty = penalty + waist_calm_pos_weight * calm_gate * waist_pos_err

  return dt * (reward - penalty)
