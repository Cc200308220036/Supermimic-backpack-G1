"""Numerics and critic batching used by the paper training mode."""

import torch
from torch.utils.checkpoint import checkpoint
from supermimic.learners.learner_utils import _optimize_step
from supermimic.learners.policy_learner import ActorCriticPolicyLearner, gae_returns
from supermimic.models import Dynamics


class PaperDynamics(Dynamics):
    def forward(self, rep_state, action, aux_state, sim_ctx):
        # The training entry point selects the FP32 matmul backend.
        # Keep the dynamics MLP in FP32 even inside an autocast region.
        with torch.autocast("cuda", enabled=False):
            state = self.state_normalizer(rep_state.float())
            action = self.action_normalizer(self.proc(action.float()))
            prediction = self.mlp(torch.cat((state, action, sim_ctx.float()), dim=-1))
        return self._apply_prediction(aux_state, rep_state, prediction, self.dt)


class PaperActorCriticPolicyLearner(ActorCriticPolicyLearner):
    def enable_fp32_rollout(self):
        actor = self._rollout_actor

        @torch.autocast("cuda", enabled=False)
        def rollout_actor(obs):
            # The actor has no random operations. Recompute its activations
            # in backward to fit the full 32-step rollout in FP32.
            return checkpoint(actor, obs.exclude("critic"), use_reentrant=False, preserve_rng_state=False)

        self._rollout_actor = rollout_actor

    def _fit_critic(self, rollout, last_obs):
        steps = torch.stack(rollout)
        with torch.no_grad():
            values = self.critic(steps["critic"])
            last_value = self.critic(last_obs["critic"])
            returns = gae_returns(
                values, last_value, steps["reward"].unsqueeze(-1), steps["done"].unsqueeze(-1),
                self.cfg.gamma, self.cfg.lam,
            ).clamp(max=self.value_limit(steps["critic"]))
        obs, returns = steps["critic"].flatten(0, 1), returns.flatten(0, 1)
        self.critic.requires_grad_(True)
        losses = []
        for _ in range(5):
            perm = torch.randperm(len(returns), device=returns.device)
            for indices in perm.view(4, -1):
                loss = (returns[indices] - self.critic(obs[indices])).square().mean()
                _optimize_step(self.critic_optimizers, loss, self.critic.parameters(), max_norm=1.0)
                losses.append(loss.detach())
        return {"value_function": torch.stack(losses).mean()}
