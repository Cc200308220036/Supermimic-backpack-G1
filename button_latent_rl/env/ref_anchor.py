"""基于首帧对齐参考动作的动态潜变量锚点（供 SuperMimic motion_encoder 使用）。"""

from pathlib import Path

import numpy as np
import torch

from .latent_decoder_action import joint_rows
from .task_state import Stage

ANCHOR_ASSET = Path(__file__).resolve().parents[1] / "configs/mid_high_anchor.npz"


def quat_to_matrix(q):
    """纯 PyTorch 四元数 (w, x, y, z) 转旋转矩阵，支持任意前导批次维。"""
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = q.unbind(-1)
    r00 = 1 - 2 * (y * y + z * z)
    r01 = 2 * (x * y - w * z)
    r02 = 2 * (x * z + w * y)
    r10 = 2 * (x * y + w * z)
    r11 = 1 - 2 * (x * x + z * z)
    r12 = 2 * (y * z - w * x)
    r20 = 2 * (x * z - w * y)
    r21 = 2 * (y * z + w * x)
    r22 = 1 - 2 * (x * x + y * y)
    row0 = torch.stack((r00, r01, r02), dim=-1)
    row1 = torch.stack((r10, r11, r12), dim=-1)
    row2 = torch.stack((r20, r21, r22), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def quintic_smooth(x):
    """C² 连续五次平滑阶跃函数，端点一阶、二阶导数均为零。"""
    t = x.clamp(0.0, 1.0)
    return t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)


class RefAnchor:
    def __init__(self, device, path=ANCHOR_ASSET):
        with np.load(path, allow_pickle=False) as data:
            names = [r["joint_name"] for r in joint_rows()]
            np.testing.assert_array_equal(data["names"], names)
            self.dt = float(data["dt"])
            joints = torch.as_tensor(data["joints"], dtype=torch.float32, device=device)
            self.joint_deltas = joints - joints[:, :1]
            self.jvel = torch.as_tensor(
                data["jvel"], dtype=torch.float32, device=device
            )
            self.rel_quat = torch.as_tensor(
                data["rel_quat"], dtype=torch.float32, device=device
            )
            self.events = torch.as_tensor(
                data["events"], dtype=torch.long, device=device
            )
            self.targets = torch.as_tensor(
                data["targets"], dtype=torch.float32, device=device
            )
        pre, peak, release, end = self.events.T
        self.starts = torch.stack((pre * 0, pre, release, end))
        self.lengths = torch.stack((pre, peak - pre, end - release, end * 0))
        self.level = torch.arange(2, device=device)
        self.horizon = torch.arange(10, dtype=torch.long, device=device)

    def mix(self, target):
        return (
            (target[:, 2] - self.targets[0, 2])
            / (self.targets[1, 2] - self.targets[0, 2])
        ).clamp(0.0, 1.0)

    def drive_fraction(self, stage, phase):
        """严格单调且 C² 连续的残差包络，避免抬手与收手阶段出现突跳或回弹。"""
        app = 0.15 + 0.85 * quintic_smooth((phase - 0.35) / 0.55)
        ret_main = 1.0 - quintic_smooth((phase - 0.10) / 0.55)
        ret_tail = 1.0 - quintic_smooth((phase - 0.80) / 0.20)
        ret = 0.15 * ret_tail + 0.85 * ret_main
        return torch.where(
            stage == Stage.SETTLE,
            0.0,
            torch.where(
                stage == Stage.PUSH,
                1.0,
                torch.where(stage == Stage.RETRACT, ret, app),
            ),
        )

    def motion_goal(self, target, stage, age, relative_rotation, start_joints):
        """构造 640 维 SuperMimic motion_encoder 目标，并返回当前拍首帧对齐参考姿态与相对骨盆旋转。"""
        mix = self.mix(target)
        length = self.lengths[stage]  # (B, 2)
        ticks = torch.lerp(length[:, 0].float(), length[:, 1].float(), mix)  # (B,)
        age_h = age[:, None] + self.horizon[None, :]  # (B, 10)
        phase_h = ((age_h + 1.0) / ticks[:, None].clamp_min(1.0)).clamp(max=1.0)
        idx = (
            self.starts[stage][:, None, :]
            + phase_h[:, :, None] * length[:, None, :]
        )  # (B, 10, 2)
        end = self.events[:, 3]
        lo = idx.long()
        hi = torch.minimum(lo + 1, end)
        frac = (idx - lo)[..., None]

        # 对中位(0)与高位(1)分别做时间线性插值，再按高度 mix 混合。
        lv = self.level[None, None, :]
        jd = torch.lerp(
            self.joint_deltas[lv, lo], self.joint_deltas[lv, hi], frac
        )  # (B, 10, 2, 29)
        jv = torch.lerp(self.jvel[lv, lo], self.jvel[lv, hi], frac)
        rq = torch.lerp(self.rel_quat[lv, lo], self.rel_quat[lv, hi], frac)

        m = mix[:, None, None]
        jd_mix = torch.lerp(jd[:, :, 0], jd[:, :, 1], m)
        jv_mix = torch.lerp(jv[:, :, 0], jv[:, :, 1], m)
        # 判稳阶段目标速度归零。
        jv_mix = torch.where((stage == Stage.SETTLE)[:, None, None], 0.0, jv_mix)
        # 保证相邻四元数同半球后再混合并归一化。
        dot = (rq[:, :, 0] * rq[:, :, 1]).sum(-1, keepdim=True)
        q1 = torch.where(dot < 0, -rq[:, :, 1], rq[:, :, 1])
        rq_mix = torch.lerp(rq[:, :, 0], q1, m)
        R_delta = quat_to_matrix(rq_mix)  # (B, 10, 3, 3)

        j_seq = start_joints[:, None, :] + jd_mix  # (B, 10, 29)
        j_flat = torch.cat((j_seq, jv_mix), dim=-1).reshape(target.size(0), 580)
        # relative_rotation = R_cur.T @ R_init，因此 R_cur.T @ (R_init @ R_delta) = relative_rotation @ R_delta
        R_rel = relative_rotation[:, None] @ R_delta  # (B, 10, 3, 3)
        r_flat = R_rel[:, :, :, :2].reshape(target.size(0), 60)
        goal = torch.cat((j_flat, r_flat), dim=1)
        return goal, j_seq[:, 0], R_delta[:, 0]
