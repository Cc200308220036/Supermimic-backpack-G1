"""逐拍采样中高位按键参考，并结合实测关节角度与手位修正动作。"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .latent_decoder_action import joint_rows
from .task_state import RETRACT_CLEARANCE_M, Stage


class ArmTrajectory:
    def __init__(self, device, whole_body=False, calm_stand=False, ref_anchor=False):
        path = Path(__file__).resolve().parents[1] / "configs/mid_high_arms.npz"
        with np.load(path, allow_pickle=False) as ref:
            rows = joint_rows()[15:]
            np.testing.assert_array_equal(ref["names"], [r["joint_name"] for r in rows])
            self.dt = float(ref["dt"])
            self.frames = torch.as_tensor(ref["arms"], device=device)
            self.calm_stand = calm_stand
            self.ref_anchor = ref_anchor
            self.whole_body = whole_body and not calm_stand and not ref_anchor
            if self.whole_body:
                np.testing.assert_array_equal(
                    ref["lower_names"], [r["joint_name"] for r in joint_rows()[:15]]
                )
                lower = torch.as_tensor(ref["lower_body"], device=device)
                if (
                    lower.shape != (*self.frames.shape[:2], 15)
                    or not lower.isfinite().all()
                ):
                    raise ValueError("腿腰参考轨迹与双臂帧数或关节数有差异")
                self.pose_frames = torch.cat((lower, self.frames), -1)
                self.pose_gain = lower.new_tensor([0.6] * 12 + [2.0] * 3 + [0.45] * 14)
                self.pose_limit = lower.new_tensor([0.13] * 12 + [0.30] * 17)
            else:
                self.pose_frames = self.frames
            self.hands = torch.as_tensor(ref["hands"], device=device)
            self.events = torch.as_tensor(ref["events"], device=device)
            self.targets = torch.as_tensor(
                ref["targets"], dtype=torch.float32, device=device
            )
        if (
            self.frames.ndim != 3
            or self.frames.shape[0] != 2
            or self.frames.shape[-1] != 14
            or self.hands.shape != (*self.frames.shape[:2], 3)
            or self.events.shape != (2, 4)
            or self.targets.shape != (2, 3)
            or not self.frames.isfinite().all()
            or not self.hands.isfinite().all()
            or not self.targets.isfinite().all()
            or not (self.events.diff() > 0).all()
            or self.events.min() < 1
            or self.events.max() >= self.frames.shape[1]
        ):
            raise ValueError("双臂关节、手位或阶段帧的参考数据有误")
        if self.dt != 0.02 or self.targets[0, 2] >= self.targets[1, 2]:
            raise ValueError("双臂参考的周期或键高有误")
        # 取两段原动作各轴的峰值作每拍步长，留出换键位的调整空间。
        self.step_size = (
            self.frames.diff(dim=1).abs().amax((0, 1)).clamp(self.dt, 3.5 * self.dt)
        )
        self.limits = torch.tensor(
            [r["soft_joint_limit_rad"] for r in rows], device=device
        )
        self.budget = self.frames.new_tensor(
            [0.065] * 7 + [0.72, 0.55, 0.55, 0.68, 0.20, 0.13, 0.13]
        )
        self.inverse_kp = self.frames.new_tensor([1 / r["kp_nm_per_rad"] for r in rows])
        force = yaml.safe_load(path.with_name("force_trigger.yaml").read_text())
        self.stop_force = float(force["stop_force_n"])
        self.contact_gap = float(force["max_gap_m"])
        self.press_gain = self.stop_force * self.inverse_kp[7:]
        self.inverse_kp[7:11] = 0
        self.feedback_weight = self.frames.new_tensor(
            [1.0, 1.0, 1.0, 1.0, 0.20, 0.20, 0.20]
        )
        pre, peak, release, end = self.events.T
        self.starts = torch.stack((pre * 0, pre, release, end))
        self.lengths = torch.stack((pre, peak - pre, end - release, end * 0))
        self.level = torch.arange(2, device=device)
        # 根据参考手端实际位移构造平滑伸手包络，避免静止等待段输出大幅全身残差。
        envelopes = []
        for i in range(2):
            pre_i, peak_i, rel_i, end_i = self.events[i].tolist()
            disp = (self.hands[i] - self.hands[i, 0]).norm(dim=-1)
            norm_disp = (disp / disp[peak_i].clamp_min(1e-6)).clamp(0, 1)
            padded = F.pad(norm_disp[None, None], (2, 10), mode="replicate")
            smoothed = F.avg_pool1d(padded, kernel_size=13, stride=1)[0, 0]
            u = ((smoothed - 0.03) / (0.45 - 0.03)).clamp(0, 1)
            env = u * u * (3 - 2 * u)
            env[pre_i : rel_i + 1] = 1.0
            env[end_i:] = 0.0
            envelopes.append(env)
        self.envelope = torch.stack(envelopes)
        # 按参考手端实际弧长构造单调进度曲线（静站段保持 0，抬手/收手与参考手位严格同步）。
        app_prog = torch.zeros_like(self.envelope)
        ret_prog = torch.zeros_like(self.envelope)
        for i in range(2):
            pre_i, _, rel_i, end_i = self.events[i].tolist()
            for seg_start, seg_end, dst in (
                (0, pre_i, app_prog),
                (rel_i, end_i, ret_prog),
            ):
                step = (
                    self.hands[i, seg_start : seg_end + 1].diff(dim=0).norm(dim=-1)
                )
                soft = step * (step * step / (step * step + 0.003**2))
                cum = torch.cat((step.new_zeros(1), soft.cumsum(0)))
                dst[i, seg_start : seg_end + 1] = cum / cum[-1].clamp_min(1e-6)
                dst[i, seg_end:] = 1.0
        self.approach_progress = app_prog
        self.retract_progress = ret_prog

    def _sample_progress(self, table, idx, end):
        lo = idx.long()
        hi = torch.minimum(lo + 1, end)
        return torch.lerp(table[self.level, lo], table[self.level, hi], idx - lo)

    def mix(self, target):
        return (
            (target[:, 2] - self.targets[0, 2])
            / (self.targets[1, 2] - self.targets[0, 2])
        ).clamp(0, 1)

    def phase(self, target, stage, age):
        mix = self.mix(target)
        length = self.lengths[stage]
        ticks = torch.lerp(length[:, 0].float(), length[:, 1].float(), mix)
        return ((age + 1) / ticks.clamp_min(1)).clamp(max=1)

    def reach_envelope(self, target, stage, phase):
        """当前时刻参考手部伸出程度，0 为静止垂手，1 为完全抬手/推按。"""
        mix = self.mix(target)
        end = self.events[:, 3]
        idx = self.starts[stage] + phase[:, None] * self.lengths[stage]
        lo = idx.long()
        hi = torch.minimum(lo + 1, end)
        pair = torch.lerp(
            self.envelope[self.level, lo],
            self.envelope[self.level, hi],
            idx - lo,
        )
        sampled = torch.lerp(pair[:, 0], pair[:, 1], mix)
        return torch.where(
            stage == Stage.PUSH,
            1.0,
            torch.where(stage == Stage.SETTLE, 0.0, sampled),
        )

    def drive_fraction(self, stage, phase, target=None):
        if self.calm_stand:
            if target is None:
                raise ValueError("稳定站姿模式计算残差包络需要目标键位")
            env = self.reach_envelope(target, stage, phase)
            # 静止等待段保留 0.15 微幅权威以稳住双脚，收手末段平滑归零进入判稳。
            tail = ((phase - 0.85) / 0.15).clamp(0, 1)
            tail_fade = 1 - tail.square() * (3 - 2 * tail)
            retract = 0.15 * tail_fade + 0.85 * env
            return torch.where(
                stage == Stage.SETTLE,
                0.0,
                torch.where(
                    stage == Stage.PUSH,
                    1.0,
                    torch.where(stage == Stage.RETRACT, retract, 0.15 + 0.85 * env),
                ),
            )
        # 收手末段逐拍回到通用站姿。
        blend = phase.square() * (3 - 2 * phase)
        return torch.where(
            stage == Stage.SETTLE,
            0.0,
            torch.where(
                stage == Stage.RETRACT,
                1 - blend,
                torch.where(stage == Stage.APPROACH, 0.25 + 0.75 * blend, 1.0),
            ),
        )

    def approach_offset(self, target, stage, age, idle, normal):
        """相对最终键面的临时目标偏移，输入、输出均在初始水平骨盆系。"""
        mix = self.mix(target)
        pre = self.events[:, 0]
        ticks = torch.lerp(pre[0].float(), pre[1].float(), mix)
        phase = ((age + 1) / ticks).clamp(max=1)
        idx = phase[:, None] * pre
        level = self.level
        lo = idx.long()
        curve = torch.lerp(
            self.hands[level, lo],
            self.hands[level, torch.minimum(lo + 1, pre)],
            (idx - lo)[:, :, None],
        )
        # 保留参考的弧线，将首尾平滑接到当前手位和实际键面前的预按点。
        if self.ref_anchor:
            sp = self._sample_progress(self.approach_progress, idx, pre)
            blend = torch.lerp(sp[:, 0], sp[:, 1], mix)[:, None]
        else:
            blend = (phase.square() * (3 - 2 * phase))[:, None]
        start = idle + 0.085 * normal
        displacements = curve - self.hands[:, 0]
        span = self.hands[level, pre] - self.hands[:, 0]
        curve = torch.lerp(displacements[:, 0], displacements[:, 1], mix[:, None])
        span = torch.lerp(span[0], span[1], mix[:, None])
        shift = (1 - blend) * (start - target) + curve - blend * span
        return torch.where((stage == Stage.APPROACH)[:, None], shift, 0.0)

    def sample(self, target, stage, age, start_pose=None):
        mix = self.mix(target)
        end = self.events[:, 3]
        length = self.lengths[stage]
        ticks = torch.lerp(length[:, 0].float(), length[:, 1].float(), mix)
        phase = ((age + 1) / ticks.clamp_min(1)).clamp(max=1)
        idx = self.starts[stage] + phase[:, None] * length
        lo = idx.long()
        hi = torch.minimum(lo + 1, end)
        level = self.level
        pair = torch.lerp(
            self.pose_frames[level, lo],
            self.pose_frames[level, hi],
            (idx - lo)[:, :, None],
        )
        angles = torch.lerp(pair[:, 0], pair[:, 1], mix[:, None])
        if start_pose is not None:
            first = torch.lerp(self.frames[0, 0], self.frames[1, 0], mix[:, None])
            if self.ref_anchor:
                sp = self._sample_progress(self.approach_progress, idx, end)
                sr = self._sample_progress(self.retract_progress, idx, end)
                app_home = 1.0 - torch.lerp(sp[:, 0], sp[:, 1], mix)
                ret_home = torch.lerp(sr[:, 0], sr[:, 1], mix)
                home_weight = torch.where(
                    stage == Stage.APPROACH,
                    app_home,
                    torch.where(
                        stage == Stage.RETRACT,
                        ret_home,
                        (stage == Stage.SETTLE).float(),
                    ),
                )
            else:
                home = torch.where(
                    stage == Stage.APPROACH,
                    1 - phase,
                    torch.where(
                        stage == Stage.RETRACT, phase, (stage == Stage.SETTLE).float()
                    ),
                )
                home_weight = home.square() * (3 - 2 * home)
            angles[:, -14:] += home_weight[:, None] * (start_pose - first)
        return angles, phase

    def hand_target(self, target, stage, age, phase, idle, normal, return_start=None):
        approach = (
            target
            + self.approach_offset(target, stage, age, idle, normal)
            - 0.085 * normal
        )
        if self.whole_body or self.calm_stand or self.ref_anchor:
            # 近墙键位的初始手位贴近回站判定距离，给实测手端偏差留 2.5 厘米余量。
            idle_gap = ((target - idle) * normal).sum(1, keepdim=True)
            clearance = (RETRACT_CLEARANCE_M + 0.025 - idle_gap).clamp(0, 0.05)
            idle = idle - clearance * normal
        blend = (phase.square() * (3 - 2 * phase))[:, None]
        push = target + (-0.085 + 0.125 * blend) * normal
        level = self.level
        release, end = self.events[:, 2], self.events[:, 3]
        idx = release + phase[:, None] * (end - release)
        lo = idx.long()
        curve = torch.lerp(
            self.hands[level, lo],
            self.hands[level, torch.minimum(lo + 1, end)],
            (idx - lo)[:, :, None],
        )
        mix = self.mix(target)
        if self.ref_anchor:
            sr = self._sample_progress(self.retract_progress, idx, end)
            arc = curve - torch.lerp(
                self.hands[level, release], self.hands[level, end], sr[:, :, None]
            )
            blend_r = torch.lerp(sr[:, 0], sr[:, 1], mix)[:, None]
        else:
            arc = curve - torch.lerp(
                self.hands[level, release], self.hands[level, end], blend[:, :, None]
            )
            blend_r = blend
        release_point = target if return_start is None else return_start
        retract = torch.lerp(release_point, idle, blend_r) + torch.lerp(
            arc[:, 0], arc[:, 1], mix[:, None]
        )
        # 反力或反馈中断触发后，从当下手位向外收，参考弧线也只向墙外延伸。
        inward = ((retract - release_point) * normal).sum(1, keepdim=True).clamp_min(0)
        retract = retract - inward * normal
        return torch.where(
            (stage == Stage.APPROACH)[:, None],
            approach,
            torch.where(
                (stage == Stage.PUSH)[:, None],
                push,
                torch.where((stage == Stage.RETRACT)[:, None], retract, idle),
            ),
        )

    def command(
        self,
        decoded_target,
        previous,
        reference,
        target,
        stage,
        phase,
        error,
        jacobian_rows,
        integral,
        hand_velocity,
        bias_torque,
        to_face,
        normal,
        joint_position=None,
    ):
        # 越接近标定按压段，越需要肩肘补偿负载及新键位的偏移。
        reach = torch.where(
            stage == Stage.APPROACH,
            phase.square(),
            torch.where(stage == Stage.PUSH, 1.0, (1.0 - phase).clamp_min(0)),
        )
        mix = self.mix(target)[:, None]
        offset = (target - torch.lerp(self.targets[0], self.targets[1], mix)).norm(
            dim=1
        )
        lower = decoded_target[:, :15]
        arm_command = decoded_target[:, 15:]
        if self.whole_body:
            if joint_position is None or joint_position.shape != reference.shape:
                raise ValueError("全身参考修正需要同批次的 29 轴实测关节位置")
            # 手跟不上目标弧线时逐渐放出关节修正余量，避免在预按点前僵住。
            weight = (
                -(offset / 0.18).square() - (error.norm(dim=1) / 0.075).square()
            ).exp()[:, None]
            # 在标定姿势附近用同一相位带动腿、腰和手臂，保留原有平衡及手端反馈。
            phase_weight = self.drive_fraction(stage, phase)[:, None]
            delta = (
                (self.pose_gain * (reference - joint_position)).clamp(
                    -self.pose_limit, self.pose_limit
                )
                * weight
                * (0.25 + 0.75 * phase_weight)
            )
            lower = lower + delta[:, :15]
            reference = reference[:, 15:]
            arm_command = torch.lerp(
                arm_command, reference.to(arm_command), (0.95 * weight).to(arm_command)
            )
        room = self.budget.expand_as(reference).clone()
        room[:, 7:11] = 0.25 + reach[:, None] * (room[:, 7:11] + 3.0 * offset[:, None])
        room[:, 11:] += (2 * offset * reach).clamp(max=0.7)[:, None]
        desire = reference + (arm_command - reference).clamp(-room, room)
        desire += (bias_torque * self.inverse_kp).clamp(-0.35, 0.35)
        # 中间手位的笛卡尔偏差经关节雅可比转置反馈；保留参考腕姿。
        correction = (jacobian_rows * error.clamp(-0.15, 0.15)[:, None]).sum(-1)
        working = (stage <= Stage.PUSH)[:, None]
        rate = torch.where(working, 38.0, 18.0)
        decay = torch.where(working, 0.06, 0.35)
        integral.add_(self.dt * (rate * correction - decay * integral)).clamp_(
            -1.5, 1.5
        )
        damping = (jacobian_rows * hand_velocity.clamp(-2.0, 2.0)[:, None]).sum(-1)
        desire[:, 7:] += (
            22 * correction - 3.2 * damping + integral
        ) * self.feedback_weight
        # 贴近且对准键帽后平滑施加预期法向载荷。外层反力条件决定收手时刻。
        gap = (to_face * normal).sum(-1, keepdim=True)
        lateral = (to_face - gap * normal).norm(dim=-1, keepdim=True)
        engage = (1 - gap / self.contact_gap).clamp(0, 1) * (1 - lateral / 0.035).clamp(
            0, 1
        )
        desire[:, 7:] += (
            (stage == Stage.PUSH)[:, None]
            * engage
            * (jacobian_rows * normal[:, None]).sum(-1)
            * self.press_gain
        )
        if self.whole_body:
            desire += delta[:, 15:]
        desire = desire.clamp(self.limits[:, 0], self.limits[:, 1])
        arms = previous[:, 15:] + (desire - previous[:, 15:]).clamp(
            -self.step_size, self.step_size
        )
        return torch.cat((lower, arms), 1)
