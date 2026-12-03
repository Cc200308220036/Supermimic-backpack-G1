"""在原有 SuperMimic 上使用真实走停回合训练速度编码器。"""

from unittest.mock import patch

import torch
from supermimic.envs.world_model_env import WorldModelEnv, sample_start
from supermimic.models import build_mlp
from supermimic.replay_buffer import FieldSpec
from supermimic.runners import supermimic_runner

from training.paper_models import PaperActorCriticPolicyLearner
from training.paper_training import PaperRunner, PaperReturnSampler
from training.p4_config import put_json
from training.velocity_command import EXTERNAL, EXTERNAL_STEPS, MOTION, REFERENCE_SPEED, REWARD_CEILING, UPRIGHT, velocity_terms, walk_stop


class WalkStopWorld(WorldModelEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cmd = kwargs["env"].unwrapped.command_manager.get_term("motion")
        self.reference_dim = kwargs["env"].get_observations()["goal"].shape[-1]
        self.torso = cmd.torso
        self.max_step_reward -= self.representation.dt  # separate velocity reward term

    def reset(self, batch):
        self.source = batch["source"]
        self.clock = batch["command_step"]
        self.schedule = batch["schedule"]
        self.recorded_goal = batch["velocity_target"]
        return super().reset(batch)

    def _update_goal(self):
        super()._update_goal()
        command = self.recorded_goal
        if command is None:
            external, _ = walk_stop(self.clock, self.schedule)
            command = torch.where((self.source == EXTERNAL)[:, None], external, self._task_goal_obs["velocity"])
        self._task_goal_obs["velocity"] = command

    def _compute_commands(self):
        self.clock = self.clock + 1
        self.recorded_goal = None
        super()._compute_commands()

    def get_observations(self):
        obs = super().get_observations()
        target = self._task_goal_obs["velocity"]
        # Known time to each future switch distinguishes cruising from braking.
        ext = (self.source == EXTERNAL)[:, None]
        timing = torch.cat((self.clock[:, None] / 50, self.schedule[:, :5] / 50, self.schedule[:, 5:]), -1) * ext
        state = torch.cat((self.rep_state, self.sim_ctx, target, timing), -1)
        speed = self.source != MOTION
        obs["critic"] = torch.cat((obs["critic"], state, speed[:, None]), -1)
        obs["align_reference"] = self.source == REFERENCE_SPEED
        return obs

    def _score(self, actions):
        # actor_starts groups by stored source before entering the fixed-shape rollout.
        half = len(actions) // 2
        ref, vel = slice(0, half), slice(half, None)
        targets = [v[ref] for v in self._ref_body_state]
        ref_term = self._compute_term_prob(self.aux_state[ref], *targets[:2])
        rep = self.representation
        ref_reward = rep.compute_wm_reward_from_reference(
            self.rep_state[ref], self.aux_state[ref], self.joint_state[ref], actions[ref], self.last_actions[ref], *targets)
        state = self.rep_state[vel]
        _, rot, _, angular = rep.world_frame_bodies(self.aux_state[vel], state)
        torso = rot[:, self.torso]
        torso_rate = (torso.transpose(-2, -1) @ angular[:, self.torso, :, None]).squeeze(-1)
        terms = velocity_terms(state[:, 4:6], state[:, 9], torso_rate[:, :2], self.joint_state[vel, :rep.num_joints],
                               rep._soft_joint_pos_limits, actions[vel], self.last_actions[vel], self._task_goal_obs["velocity"][vel])
        error = torch.maximum((.48 - state[:, 0]) / .48, (UPRIGHT - torso[:, 2, 2]) / (1 - UPRIGHT))
        speed_term = torch.sigmoid(error / self._termination_softness)
        ends = self.motion.motion_ends
        at_end = ends[torch.searchsorted(ends, self.motion_times.contiguous(), right=True)] == self.motion_times + 1
        done = torch.where(self.source == EXTERNAL, self.clock + 1 >= EXTERNAL_STEPS, at_end)
        return (torch.cat((ref_reward, terms.sum(-1) * rep.dt)),
                torch.where(done, 1.0, torch.cat((ref_term, speed_term))))


class TaskValues(torch.nn.Module):
    def __init__(self, motion, speed_input, device):
        super().__init__()
        self.motion = motion
        self.motion_dim = motion[0].in_features
        self.velocity = build_mlp(speed_input, (motion[0].out_features, motion[3].out_features), 1).to(device)
        # The historical checkpoint has no speed values. Its first bootstrap
        # should contribute zero until real imagined returns have fitted it.
        torch.nn.init.zeros_(self.velocity[-1].weight)
        torch.nn.init.zeros_(self.velocity[-1].bias)

    def forward(self, obs):
        if obs.shape[-1] == self.motion_dim:  # original fixed reference inputs
            return self.motion(obs)
        return torch.where(obs[..., -1:] > 0, self.velocity(obs[..., self.motion_dim:-1]),
                           self.motion(obs[..., :self.motion_dim]))


class WalkStopLearner(PaperActorCriticPolicyLearner):
    def __init__(self, policy, critic, wm_env, cfg, device):
        super().__init__(policy, critic, wm_env, cfg, device)
        ctx_dim = critic[0].in_features - wm_env.representation.rep_state_dim - wm_env.reference_dim
        self.critic = TaskValues(critic, wm_env.representation.rep_state_dim + ctx_dim + 10, device)
        self.speed_limit = REWARD_CEILING * wm_env.representation.dt / (1 - cfg.gamma)

    teacher = None

    def update(self, starts):
        if self.teacher is None:
            return super().update(starts)
        starts = list(starts)
        for start in starts:
            external = slice(3 * len(start) // 4, None)
            target, valid, phase = self.teacher.targets(self.actor, start[external])
            actions = torch.zeros_like(start["action"])
            mask = torch.zeros_like(start["source"], dtype=torch.bool)
            phases = torch.zeros_like(start["source"])
            actions[external], mask[external], phases[external] = target, valid, phase.to(phases.dtype)
            start.set("gait_target", actions).set("gait_valid", mask).set("gait_phase", phases)
        return super().update(starts)

    def _start_loss(self, start):
        if self.teacher is None:
            return super()._start_loss(start)
        ext = start[3 * len(start) // 4:]
        student = self.actor.forward_task("velocity", ext["sensor_window"], ext["velocity_target"])
        error = (student - ext["gait_target"]).square().mean(-1)
        valid = ext["gait_valid"]
        mse = (error * valid).sum() / valid.sum().clamp_min(1)
        # 每批只有一个真实起点；与按控制步累加的 32 步任务损失采用相同尺度。
        loss = self.gait_action_weight * self.cfg.horizon * (error * valid).sum() / len(start)
        logs = {"gait_action_mse": mse.detach(), "gait_action_loss": loss.detach()}
        for p, name in enumerate(("initial", "start", "hold", "brake", "rest")):
            logs["gait_pairs_" + name] = (valid & (ext["gait_phase"] == p)).sum().float()
        return loss, logs

    def value_limit(self, obs):
        return torch.where(obs[..., -1:] > 0, self.speed_limit, self._v_max)


class MotionReturns(PaperReturnSampler):
    def record(self, *args):
        n = self._frames.shape[0]
        return super().record(*(v[:n] for v in args))


class WalkStopRunner(PaperRunner):
    learner_class = WalkStopLearner

    def _init_policy(self):
        with patch.object(supermimic_runner, "WorldModelEnv", WalkStopWorld):
            super()._init_policy()

    @torch.no_grad()
    def check_reload_boundaries(self):
        env = self.env.unwrapped
        cmd = self.motion_cmd
        ids = torch.where(cmd.source == EXTERNAL)[0]
        self.env.reset()
        self._seed_sim_history()
        actor = self.policy_learner.actor.eval()
        ref_frames = cmd.time_steps[cmd.source != EXTERNAL].clone()
        env.reset(env_ids=ids)
        torch.testing.assert_close(cmd.time_steps[cmd.source != EXTERNAL], ref_frames)
        self._seed_sim_history()
        cmd.schedule[ids] = cmd.target.new_tensor([2, 2, 3, 2, 2, .30])
        goals = []
        for reason in [None] * 12 + ["external_timeout", "velocity_fall"]:
            if reason == "external_timeout":
                env.episode_length_buf[ids] = EXTERNAL_STEPS - 1
            elif reason == "velocity_fall":
                # A directed tilt in simulation distinguishes a fall from a timeout.
                pose = cmd.robot.data.root_link_pose_w[ids].clone()
                pose[:, 3:7] = pose.new_tensor([.70710678, .70710678, 0, 0])
                cmd.robot.write_root_link_pose_to_sim(pose, env_ids=ids)
                env.sim.forward()
            obs = self.env.get_observations()
            state = obs["full_state"]
            inputs = self._build_sim_obs_td(self._representation.represent(state),
                                            self._representation.extract_aux_state(state), obs["actor"],
                                            cmd.time_steps, self._sim_context.read(env))
            if reason is None:
                goals.append(float(inputs["goal_velocity"][ids[0], 0]))
            next_obs, reward, done, _ = self.env.step(actor(inputs))
            torch.testing.assert_close(reward[ids], cmd.physical_terms[ids].sum(-1) * env.step_dt)
            self._advance_sim_history(next_obs["actor"], done)
            assert not env.termination_manager.get_term("motion_end")[ids].any()
            assert torch.all(cmd.time_steps[ids] == cmd.motion.motion_ends[0] - 1)
            if reason is None:
                assert not done[ids].any()
            else:
                assert env.termination_manager.get_term(reason)[ids].all() and done[ids].all()
                assert not env.action_manager.action[ids].any() and not env.episode_length_buf[ids].any()
                torch.testing.assert_close(next_obs["full_state"][ids, :3], cmd.stance[0].expand(len(ids), -1),
                                           atol=2e-6, rtol=0)
        expected = [0, 0, .15, .30, .30, .30, .30, .15, 0, 0, 0, .15]
        torch.testing.assert_close(torch.tensor(goals), torch.tensor(expected))
        return {"physical_targets_at_reference_end": goals, "partial_reset_preserved_reference_frames": True,
                "timeout_and_fall_reset_stance_clock_history_and_previous_action": True}

    def _configure_reset_sampling(self):
        self._sampler = MotionReturns(self.cfg.return_sampler, self.motion_cmd.bin_count,
                                      self.motion.time_step_total, self.env.num_envs // 2,
                                      self.wm_env.max_step_reward, self.device)

    def _buffer_schema(self):
        return super()._buffer_schema() | {"source": FieldSpec(dtype=torch.uint8), "command_step": FieldSpec(dtype=torch.int32),
                                           "schedule": FieldSpec(6), "velocity_target": FieldSpec(3)}

    def _build_sim_obs_td(self, *args):
        obs = super()._build_sim_obs_td(*args)
        cmd = self.motion_cmd
        clock = self.env.unwrapped.episode_length_buf
        external, self.phase = walk_stop(clock, cmd.schedule)
        goal = torch.where((cmd.source == EXTERNAL)[:, None], external, obs["goal_velocity"])
        cmd.target.copy_(goal)
        obs["goal_velocity"] = goal
        obs["align_reference"] = cmd.source == REFERENCE_SPEED
        return obs

    def _step_and_store(self, actions, curr_states, actor_td, extra_fields):
        cmd = self.motion_cmd
        clock = self.env.unwrapped.episode_length_buf.clone()
        fields = {"source": cmd.source, "command_step": clock, "schedule": cmd.schedule.clone(),
                  "velocity_target": actor_td["goal_velocity"]}
        result = super()._step_and_store(actions, curr_states, actor_td, extra_fields | fields)
        ext = cmd.source == EXTERNAL
        self.phase_counts.index_add_(0, self.phase[ext], torch.ones_like(clock[ext]).long())
        self.phase_terms.index_add_(0, self.phase[ext], cmd.physical_terms[ext].double())
        self.physical_counts += torch.bincount(cmd.source, minlength=3)
        return result

    def record_transition(self, before, flags, sample):
        super().record_transition(before[self.motion_cmd.source != EXTERNAL], flags, sample)
        ext = self.motion_cmd.source == EXTERNAL
        self.phase_falls.index_add_(0, self.phase[ext], flags["velocity_fall"][ext].long())
        self.phase_timeouts.index_add_(0, self.phase[ext], flags["external_timeout"][ext].long())
        self.external_falls += (flags["velocity_fall"] & ext).sum().item()
        self.external_timeouts += (flags["external_timeout"] & ext).sum().item()

    def actor_update_module(self):
        actor = self.policy_learner.actor
        actor.requires_grad_(False)
        module = actor.encoders["velocity"].requires_grad_(True)
        self.policy_learner.actor_params = list(module.parameters())
        return module

    def configure_collection(self, output, metadata):
        super().configure_collection(output, metadata)
        options = metadata["config"]["walk_stop"]
        if options.get("gait_action_weight", 0.):
            from training.gait_teacher import GaitTeacher
            self.policy_learner.teacher = GaitTeacher(self.motion_cmd)
            self.policy_learner.gait_action_weight = options["gait_action_weight"]
            put_json(output / "gait-windows.json", self.policy_learner.teacher.counts)
        self.speed_lr = metadata["config"]["walk_stop"]["encoder_lr"]
        self.paper_optimizers["actor"].param_groups[0]["lr"].fill_(self.speed_lr)
        self.physical_counts = torch.zeros(3, dtype=torch.long, device=self.device)
        self.imagined_counts = torch.zeros_like(self.physical_counts)
        self.phase_counts = torch.zeros(5, dtype=torch.long, device=self.device)
        self.phase_terms = torch.zeros((5, 6), dtype=torch.float64, device=self.device)
        self.external_falls = self.external_timeouts = 0
        self.phase_falls = torch.zeros_like(self.phase_counts)
        self.phase_timeouts = torch.zeros_like(self.phase_counts)
        self.initial_motion_io = torch.load(metadata["initial_checkpoint"] + "/fixed_io.pt", weights_only=True,
                                            map_location=self.device)

    def apply_learning_rate(self):
        rate = super().apply_learning_rate()
        self.paper_optimizers["actor"].param_groups[0]["lr"].fill_(self.speed_lr)
        return rate

    def _update_actor_normalization(self, actor_inputs):
        normalizer = self.policy_learner.actor.goal_normalizers["velocity"].train()
        for obs in actor_inputs:
            normalizer.update(obs["goal_velocity"][self.motion_cmd.source != MOTION])

    def actor_starts(self, batch_size):
        if batch_size % 4:
            raise ValueError("走停想象批量应为 4 的倍数")
        buffer = self.replay_buffer
        sources = buffer._storage["source"][:, (buffer._step - 1) % buffer.buffer_size]
        groups = []
        for source, count in enumerate((batch_size // 2, batch_size // 4, batch_size // 4)):
            ids = torch.where(sources == source)[0]
            groups.append(ids[torch.randint(len(ids), (count,), device=self.device)])
        starts = sample_start(buffer, self.cfg.history_length, batch_size, env_idx=torch.cat(groups))
        expected = torch.arange(3, device=self.device).repeat_interleave(
            torch.tensor([batch_size // 2, batch_size // 4, batch_size // 4], device=self.device))
        torch.testing.assert_close(starts["source"].long(), expected)
        return starts

    def record_replay_sampling(self, world_batches, actor_starts):
        counts = torch.bincount(actor_starts["source"].long(), minlength=3)
        self.imagined_counts += counts
        return {"imagined_starts": counts.tolist(), "learning_rates": {
            key: float(opt.param_groups[0]["lr"]) for key, opt in self.paper_optimizers.items()}}

    @torch.no_grad()
    def check_imagination(self):
        actor = self.policy_learner.actor.eval()
        fixed = self.initial_motion_io["inputs"]["actor"]
        output = actor.forward_task("motion", fixed["history"], fixed["goal_motion"])
        delta = (output - self.initial_motion_io["outputs"]["actor"]).abs().max().item()
        torch.testing.assert_close(output, self.initial_motion_io["outputs"]["actor"], rtol=1e-5, atol=1e-6)
        start = self.actor_starts(4)
        replay = self.replay_buffer
        size = replay.num_transitions
        slots = (replay._step - size + torch.arange(size, device=self.device)) % replay.buffer_size
        # Read a bounded set of physical rows chronologically, including ring wrap.
        ids = torch.where(self.motion_cmd.source == EXTERNAL)[0][:16]
        rows = replay._storage[ids[:, None], slots]
        goals, phases = walk_stop(rows["command_step"], rows["schedule"])
        torch.testing.assert_close(goals, rows["velocity_target"], atol=0, rtol=0)
        torch.testing.assert_close(rows["motion_time"], (self.motion.motion_ends[0] - 1).expand_as(rows["motion_time"]))
        ended = rows["terminated"] | rows["truncated"]
        torch.testing.assert_close(rows["command_step"][:, 1:],
                                   torch.where(ended[:, :-1], 0, rows["command_step"][:, :-1] + 1))
        previous = torch.where(ended[:, :-1, None], 0, rows["action"][:, :-1])
        torch.testing.assert_close(rows["prev_action"][:, 1:], previous, atol=0, rtol=0)
        horizon = self.cfg.policy.horizon
        trace = None
        if size > horizon:
            candidates = ((phases[:, 1:] == 3) & (phases[:, :-1] == 2))[:, :size-horizon]
            candidates &= ~ended.unfold(1, horizon+1, 1).any(-1)
            found = candidates.nonzero()
            if len(found):
                row, age = found[0]
                chosen = sample_start(replay, self.cfg.history_length, 1, env_idx=ids[row:row+1],
                                      current_age=age.reshape(1))
                start[-1] = chosen[0]
                trace = rows["velocity_target"][row, age:age+horizon+1]
        world = self.wm_env
        obs = WalkStopWorld.reset(world, start)
        torch.testing.assert_close(obs["goal_velocity"], start["velocity_target"])
        clock = start["command_step"].clone()
        observed = [obs["goal_velocity"][-1]]
        for _ in range(horizon):
            obs, reward, done = WorldModelEnv.step(world, actor(obs))
            clock += 1
            command, _ = walk_stop(clock, start["schedule"])
            torch.testing.assert_close(obs["goal_velocity"][-1], command[-1])
            observed.append(obs["goal_velocity"][-1])
            assert torch.isfinite(reward).all() and torch.isfinite(done).all()
        if trace is not None:
            torch.testing.assert_close(torch.stack(observed), trace, atol=0, rtol=0)
        return {"steps": horizon, "reference_action_max_difference": delta,
                "external_physical_steps_checked_at_clip_end": rows.numel(),
                "external_reset_boundaries_checked": int(ended[:, :-1].sum()),
                "braking_replay_and_imagined_x": None if trace is None else trace[:, 0].tolist(),
                "command_matches_replay_and_schedule": True}

    def save_checkpoint(self, output, metadata, updates, counts, initial_relation=False):
        super().save_checkpoint(output, metadata, updates, counts, initial_relation)
        from evaluation.walk_stop import evaluate
        number = self.iteration + 1
        checkpoint = output / "checkpoints" / f"iter-{self.iteration:06d}"
        # Preserve the learner RNG across construction of evaluation networks.
        with torch.random.fork_rng(devices=[torch.device(self.device)]):
            folder = output / "native" / f"round-{number:06d}"
            evaluate(checkpoint, folder)
            if number == self.cfg.max_iterations:
                from evaluation.walk_stop_video import record
                record(checkpoint, folder)

    def finish_recording(self, output):
        super().finish_recording(output)
        if hasattr(self, "phase_counts"):
            put_json(output / "velocity.json", {
                "sources": ["motion", "reference_velocity", "external_velocity"],
                "collected": self.physical_counts.tolist(), "imagined_starts": self.imagined_counts.tolist(),
                "phases": ["initial_stand", "accelerate", "hold", "brake", "stopped"],
                "phase_counts": self.phase_counts.tolist(), "reward_terms": ["track_xy", "yaw", "torso", "smooth", "limit", "stopped"],
                "external_mean_terms_before_dt": (self.phase_terms / self.phase_counts[:, None].clamp_min(1)).tolist(),
                "external_initial": self.env.num_envs // 4, "external_falls": self.external_falls,
                "external_timeouts": self.external_timeouts, "falls_by_phase": self.phase_falls.tolist(),
                "timeouts_by_phase": self.phase_timeouts.tolist()})
