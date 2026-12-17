"""Independent value estimates for motion and velocity rewards."""

import torch
from tensordict import TensorDict
from torch import nn

from supermimic.learners.learner_utils import step_optimizers
from supermimic.learners.policy_learner import ActorCriticPolicyLearner
from supermimic.models import build_mlp


class TaskValues(nn.Module):
  def __init__(
    self, motion, state_dim, context_dim, hidden_dims, device, direction_dim=0
  ):
    super().__init__()
    self.motion = motion
    self.tail = 4 + direction_dim
    self.velocity = build_mlp(
      state_dim + context_dim + 3 + direction_dim, hidden_dims, 1
    ).to(device)
    self.state_dim = state_dim
    self.context_dim = context_dim

  def forward(self, obs):
    motion = obs[..., : -self.tail]
    velocity = torch.cat(
      (obs[..., : self.state_dim], obs[..., -(self.context_dim + self.tail) : -1]),
      dim=-1,
    )
    return torch.where(
      obs[..., -1:].bool(), self.velocity(velocity), self.motion(motion)
    )


class VelocityActorCritic(ActorCriticPolicyLearner):
  max_rows_per_task_backward = 512

  def _update_batches(self, starts: TensorDict) -> dict[str, torch.Tensor]:
    if starts.batch_size[-1] > 2 * self.max_rows_per_task_backward:
      # Run each backward immediately and reuse its memory before the next part.
      # Capturing the entire update also allocates a graph node for every part.
      return self._update_from(starts)
    return super()._update_batches(starts)

  def _train_batch(self, start: TensorDict) -> dict[str, torch.Tensor]:
    half = len(start) // 2
    if half <= self.max_rows_per_task_backward:
      return super()._train_batch(start)

    for optimizer in self.actor_optimizers:
      optimizer.zero_grad(set_to_none=True)
    logs: dict[str, torch.Tensor] = {}
    trajectories = []
    last_critic_inputs = []
    for lo in range(0, half, self.max_rows_per_task_backward):
      hi = min(lo + self.max_rows_per_task_backward, half)
      # The actor assigns its first half to motion and its second half to velocity.
      part = torch.cat((start[lo:hi], start[half + lo : half + hi]))
      weight = (hi - lo) / half
      ret, loss, rollout, obs = self._rollout_loss(part)
      (loss * weight).backward()
      trajectories.append(torch.stack(rollout))
      last_critic_inputs.append(obs["critic"].detach())
      for name, value in {
        "return": ret.detach().mean(),
        **self.actor.auxiliary_stats(),
      }.items():
        weighted = value * weight
        logs[name] = logs[name] + weighted if name in logs else weighted
      del ret, loss, rollout, obs

    if getattr(self.actor, "arm_weight", 0):
      grads = [
        p.grad.detach().norm()
        for p in self.actor.encoders["velocity"].parameters()
        if p.grad is not None
      ]
      logs["velocity_encoder_grad_norm"] = torch.stack(grads).norm()
    logs["grad_norm"] = step_optimizers(
      self.actor_optimizers, self.actor_params, 1.0, self.cfg.grad_clip_value
    )
    logs.update(
      self._fit_values(torch.cat(trajectories, dim=1), torch.cat(last_critic_inputs))
    )
    return logs

  def _value_limit(self, obs):
    if not hasattr(self.wm_env, "max_velocity_reward"):
      return self._v_max
    velocity_max = self.wm_env.max_velocity_reward / (1 - self.cfg.gamma)
    return torch.where(obs[..., -1:].bool(), velocity_max, self._v_max)
