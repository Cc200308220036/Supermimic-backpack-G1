"""Single-GPU training settings and short verification for the paper run."""

from dataclasses import dataclass
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg
from supermimic.runners import supermimic_runner
from supermimic.runners.reset_sampling import ReturnSampler

from training.p4_config import put_json
from training.p4_runner import LocalRunner
from training.paper_models import PaperActorCriticPolicyLearner, PaperDynamics


FRAMES_PER_BIN = 50
TOTAL_ROUNDS = 320_000
CHECK_ROUNDS = 48
START_LR = 2e-4


def learning_rate(round_index):
    progress = min(round_index / 250_000, 1.0)
    return START_LR * (0.03 + 0.97 * (1 + math.cos(math.pi * progress)) / 2)


def configure_paper_run(config, check, *, max_iterations=None):
    config["paper_training"] = True
    config["paper_short_check"] = check
    precision = config.get("training_precision", "paper")
    if precision not in {"paper", "fp32", "tf32"}:
        raise ValueError(f"Unknown paper training precision: {precision}")
    config["world_model_matmul_precision"] = "fp32" if precision == "fp32" else "tf32"
    config["actor_rollout_dtype"] = "bfloat16" if precision == "paper" else "float32"
    config["critic_shuffle_each_epoch"] = True
    config["motion_sampling_mode"] = "return"
    config.pop("fs3_collection", None)
    config["profiles"]["multi"].update(
        num_envs=4096, buffer_size=1000, wm_num_batches=10, wm_batch_size=2048,
        policy_batch_size=4096, policy_horizon=32, policy_options={"lr": START_LR},
        replay_ratio=16,
        max_iterations=CHECK_ROUNDS if check else (max_iterations or TOTAL_ROUNDS),
        save_interval=4000, extra_save_iterations=[], log_interval=16 if check else 128,
    )


@dataclass(kw_only=True)
class PaperMotionCommandCfg(MotionCommandCfg):
    def build(self, env):
        return PaperMotionCommand(self, env)


class PaperMotionCommand(MotionCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.bin_count = (self.motion.time_step_total + FRAMES_PER_BIN - 1) // FRAMES_PER_BIN
        self._external_probs = torch.full((self.bin_count,), 1.0 / self.bin_count, device=self.device)
        self.audit_reset_counts = None

    def _sample_bins(self, env_ids, sampling_probabilities):
        bins = torch.multinomial(sampling_probabilities, len(env_ids), replacement=True)
        start = bins * FRAMES_PER_BIN
        stop = (start + FRAMES_PER_BIN).clamp(max=self.motion.time_step_total)
        jitter = torch.rand(len(env_ids), device=self.device)
        self.time_steps[env_ids] = start + (jitter * (stop - start)).long()
        if self.audit_reset_counts is not None:
            self.audit_reset_counts.index_add_(0, bins, torch.ones_like(bins))
        peak, peak_bin = sampling_probabilities.max(dim=0)
        entropy = -torch.special.xlogy(sampling_probabilities, sampling_probabilities).sum()
        self.metrics["sampling_entropy"][:] = entropy / math.log(self.bin_count) if self.bin_count > 1 else 0
        self.metrics["sampling_top1_prob"][:] = peak
        self.metrics["sampling_top1_bin"][:] = peak_bin / self.bin_count


class PaperReturnSampler(ReturnSampler):
    def _bins(self, frames):
        return frames // FRAMES_PER_BIN

    def _distribution(self):
        cfg = self.cfg
        focus = torch.softmax(-cfg.steepness * self.value / self.v_max, dim=0)
        self.effort += focus
        return (cfg.explore / self.bin_count + (1 - cfg.explore - cfg.keep) * focus
                + cfg.keep * (self.effort / self.effort.sum()).float())


class PaperRunner(LocalRunner):
    learner_class = PaperActorCriticPolicyLearner

    def __init__(self, *args, **kwargs):
        # The upstream runner constructs both components directly. Choose the
        # paper implementations during construction, before compiling updates.
        with patch.multiple(supermimic_runner, Dynamics=PaperDynamics,
                            ActorCriticPolicyLearner=self.learner_class):
            super().__init__(*args, **kwargs)

    def _configure_reset_sampling(self):
        self._sampler = PaperReturnSampler(
            self.cfg.return_sampler, self.motion_cmd.bin_count, self.motion.time_step_total,
            self.env.num_envs, self.wm_env.max_step_reward, self.device,
        )

    def actor_update_module(self):
        return self.policy_learner.actor

    def configure_collection(self, output, metadata):
        world = self.world_model_learner
        policy = self.policy_learner
        if metadata["config"]["actor_rollout_dtype"] == "float32":
            policy.enable_fp32_rollout()
        if metadata["config"].get("training_precision") == "fp32":
            self._sampler.effort = self._sampler.effort.float()
        networks = {"wm": world.dynamics, "actor": self.actor_update_module(), "critic": policy.critic}
        checkpoint = metadata["initial_checkpoint"]
        completed_rounds = metadata["initial_completed_rounds"]
        rate = learning_rate(completed_rounds)
        self.paper_optimizers = {
            name: torch.optim.Adam(model.parameters(), lr=torch.tensor(rate, device=self.device),
                                   betas=(0.9, 0.95 if name == "actor" else 0.999), fused=True, capturable=True)
            for name, model in networks.items()
        }
        world.optimizers = [self.paper_optimizers["wm"]]
        policy.actor_optimizers = [self.paper_optimizers["actor"]]
        policy.critic_optimizers = [self.paper_optimizers["critic"]]
        assert self.cfg.wandb_run_path is None
        assert self.replay_buffer.num_transitions == self.replay_buffer._step == 0
        assert all(not optimizer.state for optimizer in self.paper_optimizers.values())
        put_json(output / "initial-state.json", {
            "weights": "checkpoint" if checkpoint is not None else "seeded_random",
            "seed": metadata["config"]["seed"], "checkpoint": checkpoint,
            "initial_completed_rounds": completed_rounds,
            "replay_transitions": 0, "optimizer_state_entries": dict.fromkeys(networks, 0),
            "return_sampling_effort_dtype": str(self._sampler.effort.dtype),
            "weight_std": {name: next(p for p in model.parameters() if p.ndim == 2).detach().std().item()
                           for name, model in networks.items()},
        })
        self.exposed = torch.zeros(self.motion.time_step_total, dtype=torch.bool, device=self.device)
        self.exposed_count = 0
        self.first_full_exposure = None
        self.short_check = metadata["config"]["paper_short_check"]
        self.initial_lr = float(self.paper_optimizers["wm"].param_groups[0]["lr"])
        self.noise_stats = torch.zeros(3, dtype=torch.float64, device=self.device)
        self.loss_steps = []
        if self.short_check:
            compute_losses = world._compiled_compute_losses

            def record_loss(pred_states, pred_aux, target_states, target_aux):
                steps = (pred_states.shape[1], pred_aux.shape[1], target_states.shape[1], target_aux.shape[1])
                assert steps == (8, 8, 8, 8)
                self.loss_steps.append(steps)
                return compute_losses(pred_states, pred_aux, target_states, target_aux)

            world._compiled_compute_losses = record_loss

    def _step_and_store(self, actions, curr_states, actor_td, extra_fields):
        executed = actions + 0.1 * torch.randn_like(actions)
        if self.short_check:
            delta = (executed - actions).double()
            self.noise_stats += torch.stack((delta.sum(), delta.square().sum(), delta.new_tensor(delta.numel())))
        return super()._step_and_store(executed, curr_states, actor_td, extra_fields)

    def record_transition(self, before, flags, sample):
        frames = before.unique()
        self.exposed_count += int((~self.exposed[frames]).sum())
        self.exposed[frames] = True
        if self.first_full_exposure is None and self.exposed_count == self.exposed.numel():
            self.first_full_exposure = self.iteration + 1

    def step(self):
        transitions = super().step()
        if self.short_check and self.iteration + 1 == self._sampler.cfg.horizon:
            sampler = self._sampler
            observed = (sampler.count > 0).nonzero().flatten()
            low_return = observed[sampler.value[observed].argsort()[:max(1, observed.numel() // 10)]]
            self.audit_hard_bins = low_return
            self.audit_hard_probability = self.motion_cmd._external_probs[low_return].sum().item()
            self.motion_cmd.audit_reset_counts = torch.zeros_like(self.motion_cmd._external_probs, dtype=torch.long)
        return transitions

    def apply_learning_rate(self):
        rate = learning_rate(self.iteration)
        for optimizer in self.paper_optimizers.values():
            optimizer.param_groups[0]["lr"].fill_(rate)
        self.last_learning_round = self.iteration
        return rate

    def exposure_report(self):
        return {"frames_seen": self.exposed_count, "frames_total": self.exposed.numel(),
                "coverage": self.exposed_count / self.exposed.numel(), "first_full_round": self.first_full_exposure}

    def save_checkpoint(self, output, metadata, updates, counts, initial_relation=False):
        metadata = metadata | {"completed_rounds": self.iteration + 1, "exposure": self.exposure_report()}
        with self.checkpoint_stage(output, metadata, updates, counts, initial_relation) as stage:
            put_json(stage / "files.json", {p.name: {"bytes": p.stat().st_size} for p in sorted(stage.iterdir())})
        budget = metadata["config"]["profiles"][metadata["profile"]]
        if self.iteration in budget["extra_save_iterations"]:
            saved = output / "checkpoints" / stage.name
            retained = saved.parent / f"round-{self.iteration + 1:06d}"
            with TemporaryDirectory(dir=saved.parent) as temp:
                pending = Path(temp) / retained.name
                pending.mkdir()
                (pending / "actor.pt").hardlink_to(saved / "actor.pt")
                put_json(pending / "metadata.json", {
                    "completed_rounds": self.iteration + 1, "step": self.iteration,
                    "runner": metadata["runner"], "task_id": metadata["task_id"],
                    "configuration": f"../{saved.name}/configuration.json",
                })
                pending.rename(retained)
            print(f"已保存第 {self.iteration + 1} 轮动作权重 {retained}", flush=True)

    def finish_recording(self, output):
        if hasattr(self, "exposed"):
            put_json(output / "exposure.json", self.exposure_report())
        if not getattr(self, "short_check", False) or not getattr(self, "loss_steps", []):
            return
        counts = self.motion_cmd.audit_reset_counts
        if counts is None:
            return
        noise_sum, noise_square_sum, components = self.noise_stats.tolist()
        mean = noise_sum / components
        std = math.sqrt(noise_square_sum / components - mean**2)
        hard_uniform = self.audit_hard_bins.numel() / self.motion_cmd.bin_count
        hard_draws = counts[self.audit_hard_bins].sum().item()
        resets = counts.sum().item()
        lr = {name: float(opt.param_groups[0]["lr"]) for name, opt in self.paper_optimizers.items()}
        put_json(output / "short-check.json", {
            "action_noise": {"mean": mean, "std": std, "components": int(components), "replay_matches_executed": True},
            "world_model": {"predictions_and_targets": list(self.loss_steps[-1]), "loss_calls_during_recording": len(self.loss_steps)},
            "sampling": {"frames_per_bin": FRAMES_PER_BIN, "bins": self.motion_cmd.bin_count,
                         "hard_bins": self.audit_hard_bins.numel(), "uniform_hard_probability": hard_uniform,
                         "first_weighted_hard_probability": self.audit_hard_probability,
                         "hard_draws": hard_draws, "all_draws": resets},
            "optimizer_learning_rates": lr,
            "initial_optimizer_learning_rate": self.initial_lr,
            "last_learning_round_index": self.last_learning_round,
            "schedule_reference": {str(n): learning_rate(n) for n in (0, 125_000, 250_000, TOTAL_ROUNDS)},
        })
        assert 0.095 < std < 0.105 and abs(mean) < 0.005
        assert self.audit_hard_probability > hard_uniform and resets and hard_draws / resets > hard_uniform
        expected_lr = float(torch.tensor(learning_rate(self.last_learning_round), dtype=torch.float32))
        assert all(0 < rate == expected_lr < self.initial_lr for rate in lr.values())
