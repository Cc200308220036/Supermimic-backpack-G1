"""背包速度回合的控制步时间表和物理任务。"""

import math
from dataclasses import dataclass
from functools import partial

import numpy as np
import torch
from mjlab.managers import RewardTermCfg, TerminationTermCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from training.paper_training import PaperMotionCommand, PaperMotionCommandCfg


MOTION, REFERENCE_SPEED, EXTERNAL = range(3)
EXTERNAL_STEPS = 1000
UPRIGHT = math.cos(math.pi / 4)
STOP_WEIGHT = 0.5
REWARD_CEILING = 2.0 + STOP_WEIGHT


def walk_stop(clock, schedule):
    """时间表为首次站立、加速、保持、减速、停稳的步数及峰值速度。"""
    stand, up, hold, down, rest, peak = schedule.unbind(-1)
    elapsed = clock - stand
    t = elapsed.clamp_min(0).remainder(up + hold + down + rest)
    scale = torch.minimum((t + 1) / up, 1 - (t - up - hold + 1) / down).clamp(0, 1)
    speed = torch.where(elapsed >= 0, peak * scale, 0)
    phase = torch.where(elapsed < 0, 0, torch.where(t < up, 1, torch.where(
        t < up + hold, 2, torch.where(t < up + hold + down - 1, 3, 4))))
    return torch.stack((speed, torch.zeros_like(speed), torch.zeros_like(speed)), -1), torch.where(peak == 0, 0, phase)


def velocity_terms(linear, yaw, torso_rate, joints, limits, action, previous, command):
    error = (linear - command[..., :2]).square().sum(-1)
    tracking = 2 * torch.exp(-error / 0.20**2)
    stopped = (command == 0).all(-1)
    stop = stopped * STOP_WEIGHT * torch.exp(-linear.square().sum(-1) / .05**2 - yaw.square() / .10**2)
    yaw_cost = -0.05 * (yaw - command[..., 2]).square()
    stable = -0.05 * torso_rate.square().sum(-1)
    smooth = -0.1 * (action - previous).square().sum(-1)
    limit = (limits[..., 0] - joints).clamp_min(0) + (joints - limits[..., 1]).clamp_min(0)
    return torch.stack((tracking, yaw_cost, stable, smooth, -2 * limit.sum(-1), stop), -1)


@dataclass(kw_only=True)
class WalkStopCommandCfg(PaperMotionCommandCfg):
    standing_reference: str

    def build(self, env):
        return WalkStopCommand(self, env)


class WalkStopCommand(PaperMotionCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        ids = torch.arange(self.num_envs, device=self.device)
        if self.num_envs % 4:
            raise ValueError("走停采集环境数应为 4 的倍数")
        self.source = (ids >= self.num_envs // 2).long() + (ids >= 3 * self.num_envs // 4).long()
        self.schedule = torch.ones((self.num_envs, 6), device=self.device)
        self.target = torch.zeros((self.num_envs, 3), device=self.device)
        self.torso = self.cfg.body_names.index("torso_link")
        with np.load(cfg.standing_reference) as ref:
            self.stance = [torch.as_tensor(ref[key][0], device=self.device).float()
                           for key in ("root_pos_w", "root_quat_w", "joint_pos")]

    def _sample_bins(self, env_ids, sampling_probabilities):
        super()._sample_bins(env_ids, sampling_probabilities)
        # Half the reference-speed resets keep the original draw. For the others
        # compare four within-clip windows for stand, acceleration or braking.
        ids = env_ids[(self.source[env_ids] == REFERENCE_SPEED) & (env_ids % 2 == 0)]
        if not len(ids):
            return
        motion = self.motion
        frames = torch.randint(motion.time_step_total, (len(ids), 4), device=self.device)
        ends = motion.motion_ends
        clips = torch.searchsorted(ends, frames, right=True)
        first = torch.where(clips == 0, 0, ends[(clips - 1).clamp_min(0)])
        v0 = motion.root_lin_vel_w[(frames - 4).maximum(first), :2].norm(dim=-1)
        v1 = motion.root_lin_vel_w[(frames + 4).minimum(ends[clips] - 1), :2].norm(dim=-1)
        kind = torch.randint(3, (len(ids), 1), device=self.device)
        score = torch.where(kind == 0, -v0 - v1, torch.where(kind == 1, v1 - v0, v0 - v1))
        self.time_steps[ids] = frames.gather(1, score.argmax(-1, keepdim=True)).squeeze(1)

    def _resample_command(self, env_ids):
        refs = env_ids[self.source[env_ids] != EXTERNAL]
        if len(refs):
            super()._resample_command(refs)
        ids = env_ids[self.source[env_ids] == EXTERNAL]
        if not len(ids):
            return
        # Keep the unused reference at an actual clip end throughout the episode.
        self.set_time_steps(ids, (self.motion.motion_ends[0] - 1).expand_as(ids))
        pos, quat, joints = self.stance
        n = len(ids)
        zeros = self.target.new_zeros(n, 3)
        self._write_reference_state_to_sim(ids, pos + self._env.scene.env_origins[ids],
                                           quat.expand(n, -1), zeros, zeros, joints.expand(n, -1),
                                           torch.zeros_like(joints).expand(n, -1))
        lengths = [torch.randint(low, high + 1, (n,), device=self.device)
                   for low, high in ((50, 75), (20, 30), (100, 150), (20, 30), (100, 150))]
        peak = self.target.new_tensor([0., .15, .30, .50])[torch.randint(4, (n,), device=self.device)]
        self.schedule[ids] = torch.stack((*lengths, peak), -1)
        self.time_left[ids] = float("inf")
        self._pending_forward = True

    def _update_command(self, env_ids=None):
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
        refs = ids[self.source[ids] != EXTERNAL]
        if len(refs):
            super()._update_command(refs)
        else:
            self.update_relative_body_poses()


def masked_reference(env, *, func, external_only=False, **params):
    source = env.command_manager.get_term("motion").source
    mask = source != EXTERNAL if external_only else source == MOTION
    return func(env, **params) * mask


def physical_fall(env):
    cmd = env.command_manager.get_term("motion")
    # Use integrated generalized coordinates, also on the terminal control step.
    idx = cmd.robot.indexing
    q, v = env.sim.data.qpos, env.sim.data.qvel
    pose = q[:, idx.free_joint_q_adr]
    twist = v[:, idx.free_joint_v_adr]
    joints, rates = q[:, idx.joint_q_adr], v[:, idx.joint_v_adr]
    _, quat, _, angular = cmd.motion.fk(pose[:, :3], pose[:, 3:], joints, twist[:, :3],
                                        quat_apply(pose[:, 3:], twist[:, 3:]), rates)
    torso = quat[:, cmd.torso]
    up = 1 - 2 * torso[:, 1:3].square().sum(-1)
    cmd.physical_terms = velocity_terms(
        quat_apply_inverse(pose[:, 3:], twist[:, :3])[:, :2], twist[:, 5],
        quat_apply_inverse(torso, angular[:, cmd.torso])[:, :2], joints,
        cmd.robot.data.soft_joint_pos_limits, env.action_manager.action, env.action_manager.prev_action, cmd.target)
    return (cmd.source != MOTION) & ((pose[:, 2] - env.scene.env_origins[:, 2] < .48) | (up < UPRIGHT))


def physical_speed_reward(env):
    cmd = env.command_manager.get_term("motion")
    return cmd.physical_terms.sum(-1) * (cmd.source != MOTION)


def external_timeout(env):
    return (env.command_manager.get_term("motion").source == EXTERNAL) & (env.episode_length_buf >= EXTERNAL_STEPS)


def configure_velocity_env(cfg, motion, standing_reference):
    from dataclasses import fields
    cfg.commands["motion"] = WalkStopCommandCfg(**{f.name: getattr(motion, f.name) for f in fields(motion)},
                                                standing_reference=standing_reference)
    for term in cfg.rewards.values():
        term.func = partial(masked_reference, func=term.func)
    for name in ("motion_end", "anchor_pos", "anchor_ori"):
        term = cfg.terminations[name]
        term.func = partial(masked_reference, func=term.func, external_only=name == "motion_end")
    cfg.terminations["velocity_fall"] = TerminationTermCfg(func=physical_fall)
    cfg.terminations["external_timeout"] = TerminationTermCfg(func=external_timeout, time_out=True)
    cfg.rewards["velocity"] = RewardTermCfg(func=physical_speed_reward, weight=1.0)
