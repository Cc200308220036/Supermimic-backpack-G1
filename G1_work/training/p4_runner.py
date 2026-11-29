"""Local output and physical-transition checks around the upstream Runner."""

from contextlib import contextmanager
import csv
import json
import os
import subprocess
import tempfile
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import torch
import wandb
from mjlab.managers.recorder_manager import RecorderTerm
from tensordict import TensorDict

from supermimic.envs.world_model_env import WorldModelEnv, sample_start
from supermimic.learners.policy_learner import gae_returns
from supermimic.runners.supermimic_runner import Ratio, SuperMimicRunner

from training.p4_config import digest, put_json


class GpuSamples:
    """Sample this process's device usage, including allocations outside Torch."""

    def __init__(self, path):
        self.path = path
        self.stop = Event()

    def __enter__(self):
        self.thread = Thread(target=self.sample, daemon=True)
        self.thread.start()

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()

    def sample(self):
        start = perf_counter()
        with self.path.open("w", newline="") as stream:
            rows = csv.writer(stream)
            rows.writerow(["elapsed_s", "process_mib"])
            while not self.stop.is_set():
                output = subprocess.run(
                    ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, check=True, timeout=5,
                )
                for line in output.stdout.splitlines():
                    columns = line.split(",")
                    if len(columns) == 2 and columns[0].strip() == str(os.getpid()):
                        rows.writerow([perf_counter() - start, int(columns[1])])
                stream.flush()
                self.stop.wait(0.15)


class PhysicalRecorder(RecorderTerm):
    """Read the real terminal integration buffers before an automatic reset."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.terminal = None
        self.include_contacts = False
        self.terminal_contacts = []

    def record_pre_reset(self, env_ids):
        self.terminal = self.read(env_ids)
        if self.include_contacts:
            from training.check_backpack import contacts

            self.terminal_contacts = contacts(self._env)

    def read(self, env_ids):
        state = self._env.sim.data
        robot = self._env.scene["robot"].data
        return {
            "qpos": state.qpos[env_ids].clone(), "qvel": state.qvel[env_ids].clone(),
            "target": robot.joint_pos_target[env_ids].clone(),
            "torque": robot.qfrc_actuator[env_ids].clone(),
        }


def count_legal_windows(buffer, horizon):
    n = buffer.num_transitions
    if n < horizon:
        return 0
    storage = buffer._storage
    slots = (buffer._step - n + torch.arange(n, device=buffer.device)) % buffer.buffer_size
    ends = (storage["terminated"] | storage["truncated"])[:, slots]
    return int((~ends.unfold(1, horizon, 1)[..., :-1].any(-1)).sum())


def check_sample(batch, ends):
    time = batch["motion_time"].contiguous()
    assert not (batch["terminated"] | batch["truncated"])[:, :-1].any()
    advancing = (batch["source"][:, 0] != 2) if "source" in batch.keys() else torch.ones_like(time[:, 0], dtype=torch.bool)
    torch.testing.assert_close(time[:, 1:], time[:, :-1] + advancing[:, None], atol=0, rtol=0)
    clip = torch.searchsorted(ends, time, right=True)
    torch.testing.assert_close(clip, clip[:, :1].expand_as(clip), atol=0, rtol=0)
    torch.testing.assert_close(batch["prev_action"][:, 1:], batch["action"][:, :-1], atol=0, rtol=0)
    torch.testing.assert_close(batch["sim_ctx"], batch["sim_ctx"][:, :1].expand_as(batch["sim_ctx"]))


def sync_timed(device, operation, *args):
    torch.cuda.synchronize(device)
    start = perf_counter()
    result = operation(*args)
    torch.cuda.synchronize(device)
    return result, perf_counter() - start


def parameters(module):
    return [p.detach().clone() for p in module.parameters()]


def gradient_and_delta(module, before):
    params = list(module.parameters())
    grads = [p.grad for p in params if p.grad is not None]
    assert grads
    norm = torch.linalg.vector_norm(torch.stack([g.detach().norm() for g in grads])).item()
    delta = max((p.detach() - b).abs().max().item() for p, b in zip(params, before, strict=True))
    assert norm > 0 and delta > 0 and torch.isfinite(torch.tensor([norm, delta])).all()
    assert all(torch.isfinite(p).all() for p in params)
    return {"grad_l2": norm, "max_parameter_delta": delta}


def optimizer_steps(optimizer):
    steps = [int(s["step"].item()) for s in optimizer.state.values()]
    return max(steps, default=0)


def fixed_io(runner, payload=None, *, predict_dynamics=None):
    """Save exact physical inputs and corresponding outputs for CPU-portable comparison."""
    actor = runner.policy_learner.actor
    wm = runner._wm
    rep = wm.representation
    critic = runner.policy_learner.critic
    modules = actor, wm.dynamics, critic
    modes = [m.training for m in modules]
    try:
        for module in modules:
            module.eval()
        with torch.inference_mode():
            if payload is None:
                data = runner.replay_buffer._storage
                row = data[:2, (runner.replay_buffer._step - 1) % runner.cfg.buffer_size]
                aux = rep.extract_aux_state(row["state"])
                state = rep.represent(row["state"])
                goal, actor_goal = rep.compute_wm_goal(runner.motion, row["motion_time"], aux)
                payload = {
                    "actor": {
                        "history": runner.last_input["history"][:2].clone(),
                        "goal_motion": actor_goal,
                    },
                    "state": state, "aux": aux, "action": row["action"],
                    "context": row["sim_ctx"], "critic": torch.cat((state, goal, row["sim_ctx"]), -1),
                }
                if runner.cfg.slot_mix.get("velocity", 0.0) > 0.0:
                    payload["actor"]["goal_velocity"] = state.new_tensor(
                        [[0.0, 0.0, 0.0], [0.3, 0.0, 0.0]]
                    )
                if hasattr(critic, "velocity"):
                    sampled = runner.actor_starts(4)
                    payload["speed_critic"] = runner.wm_env.__class__.reset(runner.wm_env, sampled)["critic"][-2:].clone()
            elif isinstance(payload["state"], torch.Tensor):
                payload = {
                    key: ({k: v.to(runner.device) for k, v in value.items()}
                          if isinstance(value, dict) else value.to(runner.device))
                    for key, value in payload.items()
                }
            predict_dynamics = predict_dynamics or wm.dynamics
            next_aux, next_state = predict_dynamics(
                payload["state"], payload["action"], payload["aux"], payload["context"]
            )
            actor_input = payload["actor"]
            values = {
                "actor": actor.forward_task("motion", actor_input["history"], actor_input["goal_motion"]),
                "world_model_next_aux": next_aux, "world_model_next_state": next_state,
                "critic": critic(payload["critic"]),
            }
            if "speed_critic" in payload:
                values["speed_critic"] = critic(payload["speed_critic"])
            if "goal_velocity" in actor_input:
                values["actor_velocity"] = actor.forward_task(
                    "velocity", actor_input["history"], actor_input["goal_velocity"]
                )
            assert all(torch.isfinite(v).all() for v in values.values())
            return payload, values
    finally:
        for module, mode in zip(modules, modes, strict=True):
            module.train(mode)
        if payload is not None:
            # Learners normally keep both dynamics normalizers in evaluation mode.
            for normalizer in wm.dynamics.normalizers():
                normalizer.eval()


def save_fixed_io(path, inputs, outputs):
    """Write only the selected samples, without serializing replay storage."""
    def copy_sample(tensor):
        return tensor.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)

    compact_inputs = {}
    for key, value in inputs.items():
        if isinstance(value, dict):
            compact_inputs[key] = {name: copy_sample(tensor) for name, tensor in value.items()}
        else:
            compact_inputs[key] = copy_sample(value)
    torch.save({"inputs": compact_inputs, "outputs": {key: copy_sample(value) for key, value in outputs.items()}}, path)


def imagination_probe(runner, starts):
    """Measure the gradient via predicted physics with explicit reward actions detached."""
    learner = runner.policy_learner
    world = runner.wm_env
    world.dynamics.eval().requires_grad_(False)
    world.representation.eval().requires_grad_(False)
    learner.actor.train()

    obs = WorldModelEnv.reset(world, starts[:4])
    first_action = None
    rewards, term_probs, values = [], [], []
    survival = torch.ones(4, device=runner.device)
    for step in range(learner.cfg.horizon):
        action = learner.actor(obs)
        if first_action is None:
            first_action = action
        values.append(learner.critic(obs["critic"]).detach())
        current_ref = world._ref_body_state
        previous = world.last_actions
        obs, reward, term = WorldModelEnv.step(world, action)
        rewards.append(reward)
        term_probs.append(term)
        survival = survival * (1 - term)
        if step == 0:
            reward_via_state = world.representation.compute_wm_reward_from_reference(
                world.rep_state, world.aux_state, world.joint_state,
                action.detach(), previous.detach(), *current_ref,
            )
            gradient = torch.autograd.grad(reward_via_state.sum(), first_action, retain_graph=True)[0]
            assert torch.isfinite(gradient).all() and gradient.norm() > 0
    reward_tensor = torch.stack(rewards)
    probabilities = torch.stack(term_probs)
    imagined_return = sum(
        learner.cfg.gamma**step * prob * reward
        for step, (prob, reward) in enumerate(zip(
            torch.cat([torch.ones_like(probabilities[:1]), (1 - probabilities[:-1]).cumprod(0)]),
            rewards, strict=True,
        ))
    )
    full_gradient = torch.autograd.grad(imagined_return.sum(), first_action)[0]
    assert torch.isfinite(full_gradient).all() and full_gradient.norm() > 0
    with torch.no_grad():
        bootstrap = learner.critic(obs["critic"])
        returns = gae_returns(
            torch.stack(values), bootstrap, reward_tensor.unsqueeze(-1), probabilities.unsqueeze(-1),
            learner.cfg.gamma, learner.cfg.lam,
        )
        expected_last = rewards[-1] + (1 - term_probs[-1]) * learner.cfg.gamma * bootstrap.squeeze(-1)
        torch.testing.assert_close(returns[-1].squeeze(-1), expected_last, atol=1e-6, rtol=1e-5)
        assert torch.isfinite(returns).all() and (probabilities >= 0).all() and (probabilities <= 1).all()
    return {
        "horizon": learner.cfg.horizon, "reward_via_predicted_state_action_grad_l2": gradient.norm().item(),
        "imagined_discounted_return_first_action_grad_l2": full_gradient.norm().item(),
        "reward": reward_tensor.detach().tolist(), "soft_done": probabilities.detach().tolist(),
        "survival": survival.detach().tolist(), "critic_values": torch.stack(values).squeeze(-1).tolist(),
        "critic_bootstrap_before_clamp": bootstrap.squeeze(-1).tolist(),
        "critic_gae_target": returns.clamp(max=learner._v_max).squeeze(-1).tolist(),
        "gamma": learner.cfg.gamma, "lambda": learner.cfg.lam, "value_ceiling": learner._v_max,
    }


class LocalRunner(SuperMimicRunner):
    """Use the upstream collector and learner while publishing local snapshots."""

    def _step_and_store(self, actions, curr_states, actor_td, extra_fields):
        env = self.env.unwrapped
        action = env.action_manager.get_term("joint_pos")
        recorder = env.recorder_manager.get_term("p4_terminal")
        before = self.motion_cmd.time_steps.clone()
        prev = self.action_manager.action.clone()
        history = actor_td["history"].clone()
        recorder.terminal = None
        result = super()._step_and_store(actions, curr_states, actor_td, extra_fields)
        obs, rewards, dones, _ = result
        self.physical_reward_sum = rewards.sum().item()
        done = dones.bool()
        manager = env.termination_manager
        flags = {name: manager.get_term(name).clone() for name in manager.active_terms}
        assert torch.equal(done, manager.dones)
        current = recorder.read(slice(None))
        if recorder.terminal is not None:
            for key, value in recorder.terminal.items():
                current[key][done] = value
        stored = self.replay_buffer._storage[:, (self.replay_buffer._step - 1) % self.cfg.buffer_size]
        torch.testing.assert_close(stored["state"], curr_states, atol=0, rtol=0)
        torch.testing.assert_close(stored["action"], actions, atol=0, rtol=0)
        torch.testing.assert_close(stored["prev_action"], prev, atol=0, rtol=0)
        torch.testing.assert_close(stored["motion_time"], before, atol=0, rtol=0)
        torch.testing.assert_close(stored["sim_ctx"], extra_fields["sim_ctx"], atol=0, rtol=0)
        torch.testing.assert_close(stored["actor_obs"], extra_fields["actor_obs"], atol=0, rtol=0)
        assert torch.equal(stored["terminated"] | stored["truncated"], done)
        torch.testing.assert_close(stored["actor_obs"][:, -29:], prev, atol=0, rtol=0)
        torch.testing.assert_close(current["target"], actions * action.scale + action.offset
                                   - env.scene["robot"].data.encoder_bias)
        advancing = (stored["source"] != 2) if "source" in stored.keys() else torch.ones_like(done)
        torch.testing.assert_close(self.motion_cmd.time_steps[~done], before[~done] + advancing[~done], atol=0, rtol=0)
        torch.testing.assert_close(self.action_manager.action, torch.where(done[:, None], 0, actions), atol=0, rtol=0)
        if self.previous is not None:
            torch.testing.assert_close(stored["state"], self.previous["full_state"], atol=0, rtol=0)
        torch.testing.assert_close(
            torch.cat((obs["full_state"][~done, :3] + env.scene.env_origins[~done],
                       obs["full_state"][~done, 3:36]), dim=-1),
            current["qpos"][~done], atol=1e-6, rtol=1e-6,
        )
        self.previous = {name: obs[name].clone() for name in ("full_state", "actor")}
        self.last_input = actor_td.clone()
        self.clip_counts += torch.bincount(
            torch.searchsorted(self.motion.motion_ends, before[advancing].contiguous(), right=True),
            minlength=self.motion.motion_ends.numel(),
        )
        ids = (done | (torch.arange(self.env.num_envs, device=self.device) < 2)).nonzero().flatten()
        sample = {
            "iteration": self.iteration, "env": ids.cpu(),
            "before": {key: value[ids].cpu() for key, value in stored.items()},
            "after_motion_time": self.motion_cmd.time_steps[ids].cpu(),
            "after_observation": obs["full_state"][ids].cpu(),
            "after_proprio": obs["actor"][ids].cpu(), "physical_reward": rewards[ids].cpu(),
            "termination_terms": {name: value[ids].cpu() for name, value in flags.items()},
            "physical_successor": {key: value[ids].cpu() for key, value in current.items()},
            "history": history[ids].cpu(),
        }
        self.check_physical_transition(current, curr_states, actions, obs)
        self.record_transition(before, flags, sample)
        self.terms = {key: self.terms.get(key, 0) + int(value.sum()) for key, value in flags.items()}
        return result

    def check_physical_transition(self, current, curr_states, actions, obs):
        pass

    def record_transition(self, before, flags, sample):
        self.frame_trace.append(before.cpu())
        self.trace.append(sample)

    def record_replay_sampling(self, world_batches, actor_starts):
        return {}

    def configure_collection(self, output, metadata):
        pass

    def apply_learning_rate(self):
        return None

    def collection_complete(self):
        return False

    def finish_recording(self, output):
        torch.save({
            "samples": self.trace,
            "pre_step_reference_by_iteration_and_env": torch.stack(self.frame_trace) if self.frame_trace else None,
        }, output / "physical-transitions.pt")

    def _advance_sim_history(self, next_actor, dones):
        old = self._sim_history
        super()._advance_sim_history(next_actor, dones)
        reset = dones.bool()
        history = self._sim_history
        torch.testing.assert_close(history[~reset, :-1], old[~reset, 1:], atol=0, rtol=0)
        torch.testing.assert_close(history[reset], history[reset, -1:].expand(-1, self.cfg.history_length, -1), atol=0, rtol=0)
        assert ((history[:, -1] - next_actor).abs() <= self._representation._proprio_noise_bounds + 1e-6).all()

    @contextmanager
    def checkpoint_stage(self, output, metadata, updates, counts, initial_relation):
        iteration = self.iteration
        location = output / "checkpoints" / f"iter-{iteration:06d}"
        if location.exists():
            raise FileExistsError(location)
        location.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=location.parent) as directory:
            stage = Path(directory) / location.name
            stage.mkdir()
            torch.save(self._wm.bundle(), stage / "world_model.pt")
            torch.save(self.policy_learner.actor.state_dict(), stage / "actor.pt")
            torch.save(self.policy_learner.critic.state_dict(), stage / "critic.pt")
            payload, expected = fixed_io(self)
            save_fixed_io(stage / "fixed_io.pt", payload, expected)
            put_json(stage / "configuration.json", metadata | {
                "iteration": iteration, "env_transitions": (iteration + 1) * self.env.num_envs,
                "updates": updates, "optimizer_steps": counts,
                "parameters_still_initial": initial_relation,
            })
            yield stage
            stage.rename(location)
        print(f"[P4] Local snapshot {location}", flush=True)

    def save_checkpoint(self, output, metadata, updates, counts, initial_relation=False):
        with self.checkpoint_stage(output, metadata, updates, counts, initial_relation) as stage:
            put_json(stage / "files.json", {
                path.name: {"bytes": path.stat().st_size, "sha256": digest(path)}
                for path in sorted(stage.iterdir())
            })

    def actor_starts(self, batch_size):
        return sample_start(self.replay_buffer, self.cfg.history_length, batch_size)

    def check_imagination(self):
        return imagination_probe(self, self.actor_starts(4))

    def run_local(self, output, metadata):
        self.trace, self.frame_trace, self.terms, self.previous = [], [], {}, None
        self.clip_counts = torch.zeros_like(self.motion.motion_ends)
        roller = self.world_model_learner
        policy = self.policy_learner
        modules = {"wm": roller.dynamics, "actor": policy.actor, "critic": policy.critic}
        initial = {name: parameters(module) for name, module in modules.items()}
        counts = dict.fromkeys(modules, 0)
        paper = metadata["config"].get("paper_training", False)
        first_iteration = metadata.get("initial_completed_rounds", 0)
        window = self.cfg.wm.horizon + int(paper)
        ratio = Ratio(self.env.num_envs / self.cfg.wm.num_batches / self.cfg.wm.batch_size
                      / self.cfg.wm.horizon * self.cfg.replay_ratio)
        save_iterations = set(metadata["config"]["profiles"][metadata["profile"]].get("extra_save_iterations", []))
        updates = 0
        log_stats, log_rows = {}, []
        total_transitions = 0
        reward_total = 0.0
        steady_iterations = steady_transitions = steady_updates = 0
        collection = learning = 0.0
        output_stats = output / "training.jsonl"
        assert self.registry_name is None and self.cfg.wandb_run_path is None
        self._init_wandb(output)
        try:
            self.configure_collection(output, metadata)
            writers = {"wm": roller.optimizers[0], "actor": policy.actor_optimizers[0],
                       "critic": policy.critic_optimizers[0]}
            self.env.reset()
            self._seed_sim_history()
            torch.testing.assert_close(self._sim_history, self._sim_history[:, :1].expand_as(self._sim_history))
            context = self._sim_context.read(self.env.unwrapped)
            put_json(output / "context.json", {
                "layout": metadata["layout"]["sim_context"], "normalized": context.tolist(),
                "physical_values": (context * self._sim_context.scale + self._sim_context.mean).tolist(),
            })
            loop_start = perf_counter()
            for iteration in range(first_iteration, self.cfg.max_iterations):
                self.iteration = iteration
                transitions, collect_s = sync_timed(self.device, self.step)
                legal = count_legal_windows(self.replay_buffer, window)
                timing = {"iteration": iteration, "collect_s": collect_s, "env_transitions": transitions,
                          "physical_reward_sum": self.physical_reward_sum,
                          "legal_wm_windows": legal, "learning": []}
                scheduled_updates = ratio(iteration)
                if scheduled_updates and legal:
                    rate = self.apply_learning_rate()
                    if rate is not None:
                        timing["learning_rate"] = rate
                for _ in range(scheduled_updates if legal else 0):
                    batches = [
                        self.replay_buffer.sample(window, self.cfg.wm.batch_size)
                        for _ in range(self.cfg.wm.num_batches)
                    ]
                    for batch in batches:
                        check_sample(batch, self.motion.motion_ends)
                    starts = [self.actor_starts(self.cfg.policy.batch_size)]
                    before = parameters(roller.dynamics)
                    wm_logs, wm_time = sync_timed(self.device, roller.update, batches)
                    wm_metrics = gradient_and_delta(roller.dynamics, before)
                    wm_params = parameters(roller.dynamics)
                    actor_params, critic_params = parameters(policy.actor), parameters(policy.critic)
                    policy_logs, policy_time = sync_timed(self.device, policy.update, starts)
                    assert all(
                        not p.requires_grad and torch.equal(p, stable)
                        for p, stable in zip(roller.dynamics.parameters(), wm_params, strict=True)
                    )
                    actor_metrics = gradient_and_delta(policy.actor, actor_params)
                    critic_metrics = gradient_and_delta(policy.critic, critic_params)
                    log_stats = {key: value.item() for key, value in (wm_logs | policy_logs).items()}
                    assert torch.isfinite(torch.tensor(list(log_stats.values()))).all()
                    assert log_stats["Policy/grad_norm"] > 0
                    updates += 1
                    new_counts = {name: optimizer_steps(opt) for name, opt in writers.items()}
                    assert [new_counts[k] - counts[k] for k in ("wm", "actor", "critic")] == [
                        self.cfg.wm.num_batches, 1, 20,
                    ]
                    counts = new_counts
                    timing["learning"].append({
                        "update": updates, "wm_s": wm_time, "policy_s": policy_time,
                        "wm_graph": roller._captured_update._graph is not None,
                        "policy_graph": policy._captured_update._graph is not None,
                        "wm": wm_metrics, "actor": actor_metrics, "critic": critic_metrics,
                        "wm_fixed_during_policy": True, "metrics": log_stats, "optimizer_steps": counts,
                        **self.record_replay_sampling(batches, starts[0]),
                    })
                final_iteration = iteration == self.cfg.max_iterations - 1 or self.collection_complete()
                save_round = iteration + int(paper)
                if save_round % self.cfg.save_interval == 0 or iteration in save_iterations or final_iteration:
                    unchanged = all(
                        all(torch.equal(p, b) for p, b in zip(module.parameters(), initial[name], strict=True))
                        for name, module in modules.items()
                    )
                    if iteration == 0:
                        assert unchanged and updates == 0
                    else:
                        assert updates > 0 and not unchanged
                    _, timing["save_s"] = sync_timed(
                        self.device, self.save_checkpoint, output, metadata, updates, counts, unchanged
                    )
                total_transitions += transitions
                reward_total += self.physical_reward_sum
                if timing["learning"] and timing["learning"][0]["update"] > 4:
                    steady_iterations += 1
                    steady_transitions += transitions
                    steady_updates += len(timing["learning"])
                    collection += collect_s
                    learning += sum(u["wm_s"] + u["policy_s"] for u in timing["learning"])
                log_rows.append(timing)
                with output_stats.open("a") as stream:
                    stream.write(json.dumps(timing, allow_nan=False) + "\n")
                if iteration % self.cfg.log_interval == 0 or final_iteration:
                    group, log_rows = log_rows, []
                    if first_iteration:
                        print(f"[P4] Cumulative rounds: {iteration + 1}/{self.cfg.max_iterations}", flush=True)
                    self.logger.log(
                        it=iteration - first_iteration, total_it=self.cfg.max_iterations - first_iteration,
                        collect_time=sum(row["collect_s"] for row in group),
                        wm_learn_time=sum(u["wm_s"] for row in group for u in row["learning"]),
                        policy_learn_time=sum(u["policy_s"] for row in group for u in row["learning"]),
                        loss_dict=log_stats, num_collected_steps=sum(row["env_transitions"] for row in group),
                    )
                if final_iteration:
                    break
            loop_s = perf_counter() - loop_start
            # The eager autograd check runs after the last capture/replay.
            with torch.random.fork_rng(devices=[torch.device(self.device)]):
                put_json(output / "imagination.json", self.check_imagination())
        finally:
            wandb_start = perf_counter()
            wandb.finish()
            wandb_finish_s = perf_counter() - wandb_start
            self.finish_recording(output)
        with (output / "gpu-memory.csv").open() as stream:
            peak_sample = max((int(row["process_mib"]) for row in csv.DictReader(stream)), default=None)
        put_json(output / "summary.json", {
            **({"initial_completed_rounds": first_iteration, "completed_rounds": self.iteration + 1} if paper else {}),
            "env_transitions": total_transitions,
            "physical_reward_per_transition": reward_total / total_transitions,
            "updates": updates, "optimizer_steps": counts, "termination_terms": self.terms,
            "loop_wall_s": loop_s, "wandb_finish_s": wandb_finish_s,
            "clip_transitions": dict(zip(
                (clip["clip_id"] for clip in metadata["inputs"]["clips"]),
                self.clip_counts.tolist(), strict=True,
            )),
            "environment_step_graph": self.env.unwrapped.sim.step_graph is not None,
            "environment_reset_graph": self.env.unwrapped.sim.reset_graph is not None,
            "torch_peak_allocated_mib": torch.cuda.max_memory_allocated(self.device) / 2**20,
            "torch_peak_reserved_mib": torch.cuda.max_memory_reserved(self.device) / 2**20,
            "gpu_sampled_process_peak_mib": peak_sample,
            "steady_iterations": steady_iterations, "steady_collect_s": collection, "steady_learning_s": learning,
            "steady_collect_transitions_per_s": steady_transitions / collection,
            "steady_updates_per_s_including_collection": steady_updates / (collection + learning),
        })
        assert steady_iterations and roller._captured_update._graph and policy._captured_update._graph
