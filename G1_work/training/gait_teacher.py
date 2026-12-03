"""基于真实回放的足部状态与指令，构造已配对的参考动作监督。"""

from pathlib import Path
import re

import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_conjugate, quat_mul, yaw_quat
from supermimic.representations import GOAL_FRAME_STRIDE, NUM_GOAL_FRAMES, assemble_anchor_window

from training.velocity_command import walk_stop


WALK_NAMES = re.compile(r"walk_(forward_(loop|start|stop)_|ff_(loop|start|stop)_180_R_(very_)?slow_)")
GEARS = (.15, .30, .50)


def feet_features(root, quat, feet, velocity):
    heading = yaw_quat(quat.contiguous())[:, None].expand(-1, feet.shape[1], -1)
    return torch.cat((quat_apply_inverse(heading, feet - root[:, None]),
                      quat_apply_inverse(heading, velocity)), dim=-1)


def cycle_speeds(separation, forward, dt):
    """左脚相对右脚向前越过两次，且中间两脚分别领先，才计为完整步态周期。"""
    speed = np.full(len(separation), np.nan)
    crossings = np.flatnonzero((separation[1:] > 0) & (separation[:-1] <= 0)) + 1
    for a, b in zip(crossings[:-1], crossings[1:], strict=True):
        span = separation[a:b]
        if .45 <= (b-a)*dt <= 3.0 and span.max() > .035 and span.min() < -.035:
            speed[a:b] = forward[a:b].mean()
    return speed


class GaitTeacher:
    def __init__(self, command):
        m = self.motion = command.motion
        self.feet = [command.cfg.body_names.index(side + "_ankle_roll_link") for side in ("left", "right")]
        self.stance = command.stance
        self.device = m.joint_pos.device
        if m.fps != 50 or GOAL_FRAME_STRIDE != 5:
            raise ValueError("参考步态窗口使用 50 Hz 数据及 5 帧间隔")
        ends = m.motion_ends.tolist()
        frames, cycle_values, features = [], [], []
        for i, name in enumerate(m.motion_names):
            if not WALK_NAMES.match(Path(name).name):
                continue
            start = ends[i-1] if i else 0
            ticks = torch.arange(start, ends[i], 5, device=self.device)
            if len(ticks) < NUM_GOAL_FRAMES + 1:
                continue
            pos, _, vel, _ = m.body_state(ticks)
            q = m.root_quat_w[ticks]
            feat = feet_features(m.root_pos_w[ticks], q, pos[:, self.feet], vel[:, self.feet])
            speed = quat_apply_inverse(yaw_quat(q), m.root_lin_vel_w[ticks])[:, 0]
            cycle = cycle_speeds((feat[:, 0, 0]-feat[:, 1, 0]).cpu().numpy(), speed.cpu().numpy(), .1)
            # 所有未来帧均落在同一片段内，保留足够长度供最快的原速回放。
            n = len(ticks) - NUM_GOAL_FRAMES
            frames.append(ticks[:n])
            features.append(feat[:n])
            cycle_values.append(cycle[:n])
        if not frames:
            raise ValueError("动作库中缺少匹配的直行片段")
        base, feet = torch.cat(frames), torch.cat(features)
        cycle = torch.as_tensor(np.concatenate(cycle_values), device=self.device)
        self.offsets = torch.arange(NUM_GOAL_FRAMES, device=self.device)
        self.bank = {}
        self.counts = {}
        for gear in GEARS:
            pools = {p: [] for p in (1, 2, 3)}
            for stride in (3, 4, 5):
                rate = stride / GOAL_FRAME_STRIDE
                # 3 个连续 0.3 秒窗口，在每个片段的起始朝向下测量位移。
                idx = base[:, None] + self.offsets[::3] * stride
                delta = m.root_pos_w[idx].diff(dim=1) / .30
                yaw = yaw_quat(m.root_quat_w[base])[:, None]
                profile = quat_apply_inverse(yaw.expand(-1, delta.shape[1], -1), delta)
                speed = profile[..., 0]
                straight = ((profile[..., 1].abs().amax(1) < .14) &
                            (m.root_ang_vel_w[idx, 2].abs().amax(1) * rate < .40))
                cruise = ((cycle*rate-gear).abs() < max(.045, gear*.18)) & (speed.amin(1) > .30*gear)
                masks = {1: (speed[:, -1] > speed[:, 0]+.03) & ((speed[:, -1]-gear).abs() < .10),
                         2: cruise,
                         3: (speed[:, 0] > speed[:, -1]+.03) & (speed[:, -1].abs() < .06)}
                for phase, mask in masks.items():
                    match = straight & mask & (speed.amin(1) > -.08) & (speed.amax(1) < gear+.20)
                    chosen = match.nonzero().flatten()
                    if len(chosen):
                        f = feet[chosen].clone()
                        f[..., 3:] *= rate
                        pools[phase].append((base[chosen], torch.full_like(chosen, stride), speed[chosen], f))
            for phase, pool in pools.items():
                if not pool:
                    raise ValueError(f"{gear} 米/秒阶段 {phase} 缺少配对参考")
                cols = [torch.cat(col) for col in zip(*pool, strict=True)]
                # 等距保留数据集中的各个片段和回放速率，限制单批搜索的显存。
                idx = torch.linspace(0, len(cols[0])-1, min(768, len(cols[0])), device=self.device).long()
                self.bank[gear, phase] = tuple(col[idx] for col in cols)
                self.counts[f"{gear}/{phase}"] = len(idx)

    @torch.no_grad()
    def targets(self, actor, start):
        m = self.motion
        state = start["state"]
        root, quat, joints, linear, angular, rates = state.split((3, 4, 29, 3, 3, 29), -1)
        pos, _, vel, _ = m.fk(root, quat, joints, linear, angular, rates)
        feet = feet_features(root, quat, pos[:, self.feet], vel[:, self.feet])
        clock, schedule = start["command_step"], start["schedule"]
        _, phase = walk_stop(clock, schedule)
        offsets = torch.arange(1, 46, device=self.device)
        future, _ = walk_stop(clock[:, None]+offsets, schedule[:, None, :])
        target = future[..., 0].reshape(len(clock), 3, 15).mean(-1)
        # 归零后的余速仍由原有停稳奖励处理，站稳之后再对齐站姿。
        standing = ((phase == 0) | (phase == 4)) & (linear[:, :2].norm(dim=1) < .05) & (angular[:, 2].abs() < .10)
        valid = standing.clone()
        frame = torch.zeros_like(clock, dtype=torch.long)
        stride = torch.full_like(frame, GOAL_FRAME_STRIDE)
        for (gear, p), (frames, strides, speed, ref_feet) in self.bank.items():
            rows = ((phase == p) & (schedule[:, -1] == gear)).nonzero().flatten()
            if not len(rows):
                continue
            # 足部相对位置刻画左右步相，足部世界速度区别承重脚与摆动脚。
            pos_err = torch.cdist(feet[rows, :, :3].flatten(1), ref_feet[:, :, :3].flatten(1)) / 6**.5
            vel_err = torch.cdist(feet[rows, :, 3:].flatten(1), ref_feet[:, :, 3:].flatten(1)) / 6**.5
            speed_err = torch.cdist(target[rows], speed) / 3**.5
            score = (pos_err/.09).square() + (vel_err/.45).square() + (speed_err/.08).square()
            acceptable = (pos_err < .12) & (vel_err < .70) & (speed_err < .12)
            best = score.masked_fill(~acceptable, torch.inf).argmin(-1)
            valid[rows] = acceptable.any(1)
            frame[rows], stride[rows] = frames[best], strides[best]
        idx = frame[:, None] + self.offsets * stride[:, None]
        q, dq = m.joint_pos[idx], m.joint_vel[idx] * (stride / GOAL_FRAME_STRIDE)[:, None, None]
        q = torch.where(standing[:, None, None], self.stance[2], q)
        dq = torch.where(standing[:, None, None], 0., dq)
        orient = torch.where(standing[:, None, None], self.stance[1], m.root_quat_w[idx])
        # 将参考的水平朝向对齐实测机器人，同时保留实测与参考的横滚和俯仰差。
        relative_yaw = quat_mul(yaw_quat(orient[:, 0].contiguous()), quat_conjugate(yaw_quat(quat.contiguous())))
        aligned_root = quat_mul(relative_yaw, quat)
        _, orientation = assemble_anchor_window(root, aligned_root, root[:, None].expand(-1, len(self.offsets), -1), orient)
        goal = torch.cat((torch.cat((q, dq), -1).flatten(1), orientation), -1)
        return actor.forward_task("motion", start["sensor_window"], goal), valid, phase
