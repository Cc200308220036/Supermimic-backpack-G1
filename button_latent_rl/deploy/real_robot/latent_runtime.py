"""零 PyTorch 依赖的 ref-2450 真机运行时（纯 NumPy + ONNXRuntime + MuJoCo）。

与训练和原生 MuJoCo 评测中的 RefAnchor / ArmTrajectory(ref_anchor=True) /
TaskState / ButtonStep(policy_ref_2450.onnx) 保持逐拍数学等价，可直接部署在
G1 机载 CPU 实时 50 Hz 控制环中。
"""

from __future__ import annotations

from enum import IntEnum
import json
from pathlib import Path

import mujoco
import numpy as np
import yaml


RETRACT_CLEARANCE_M = 0.10
CONTROL_PERIOD_S = 0.02
WORKSPACE_BOUNDS_M = (
    (0.28, 0.58),   # X：初始水平骨盆前方
    (-0.35, 0.25),  # Y：初始水平骨盆左侧为正
    (-0.05, 0.62),  # Z：相对初始骨盆高度
)


class Stage(IntEnum):
    APPROACH = 0
    PUSH = 1
    RETRACT = 2
    SETTLE = 3


def resolve_asset(package_dir: Path, filename: str, *fallback_relpaths: str) -> Path:
    """优先读取真机包内 assets/，工作站本地开发时回退到 button_latent_rl 源目录。"""
    candidates = [package_dir / "assets" / filename, package_dir / filename]
    repo_root = Path(__file__).resolve().parents[2]
    for rel in fallback_relpaths:
        candidates.append(repo_root / rel)
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"未找到部署资产 {filename}，已查找：{[str(c) for c in candidates]}")


def load_joint_rows(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return sorted(rows, key=lambda r: r["action_index"])


def quat_to_matrix_np(q: np.ndarray) -> np.ndarray:
    """四元数 (w, x, y, z) 转旋转矩阵，支持任意前导批次维。"""
    q = np.asarray(q, dtype=np.float64)
    norm = np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
    q = q / norm
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    row0 = np.stack((r00, r01, r02), axis=-1)
    row1 = np.stack((r10, r11, r12), axis=-1)
    row2 = np.stack((r20, r21, r22), axis=-1)
    return np.stack((row0, row1, row2), axis=-2)


def quintic_smooth_np(x: float | np.ndarray) -> float | np.ndarray:
    t = np.clip(x, 0.0, 1.0)
    return t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)


def distal_sign_np(model: mujoco.MjModel, hand_geom: int) -> float:
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, model.geom_quat[hand_geom])
    return float(np.sign(model.geom_pos[hand_geom] @ rot.reshape(3, 3)[:, 2]))


def hand_path_point_np(
    center: np.ndarray,
    axis: np.ndarray,
    normal: np.ndarray,
    radius: float,
    half: float,
    distal: float,
) -> np.ndarray:
    """沿法向取手部胶囊最前缘，横向与高度跟随靠指尖一端。"""
    cosine = float(np.dot(axis, normal))
    tip = center + distal * half * axis
    return tip + (radius + half * (abs(cosine) - distal * cosine)) * normal


class RefAnchorNP:
    """env/ref_anchor.py:RefAnchor 的纯 NumPy 等价实现。"""

    def __init__(self, path: Path, joint_rows: list[dict]):
        with np.load(path, allow_pickle=False) as data:
            names = [r["joint_name"] for r in joint_rows]
            np.testing.assert_array_equal(data["names"], names)
            self.dt = float(data["dt"])
            joints = np.asarray(data["joints"], dtype=np.float32)
            self.joint_deltas = joints - joints[:, :1]
            self.jvel = np.asarray(data["jvel"], dtype=np.float32)
            self.rel_quat = np.asarray(data["rel_quat"], dtype=np.float32)
            self.events = np.asarray(data["events"], dtype=np.int64)
            self.targets = np.asarray(data["targets"], dtype=np.float32)
        pre, peak, release, end = self.events.T
        self.starts = np.stack((pre * 0, pre, release, end))
        self.lengths = np.stack((pre, peak - pre, end - release, end * 0))
        self.horizon = np.arange(10, dtype=np.int64)

    def mix(self, target: np.ndarray) -> float:
        m = (np.float32(target[2]) - self.targets[0, 2]) / (
            self.targets[1, 2] - self.targets[0, 2]
        )
        return float(np.clip(m, np.float32(0.0), np.float32(1.0)))

    def drive_fraction(self, stage: int, phase: float) -> float:
        if stage == Stage.SETTLE:
            return 0.0
        if stage == Stage.PUSH:
            return 1.0
        if stage == Stage.RETRACT:
            ret_main = 1.0 - float(quintic_smooth_np((phase - 0.10) / 0.55))
            ret_tail = 1.0 - float(quintic_smooth_np((phase - 0.80) / 0.20))
            return 0.15 * ret_tail + 0.85 * ret_main
        return 0.15 + 0.85 * float(quintic_smooth_np((phase - 0.35) / 0.55))

    def motion_goal(
        self,
        target: np.ndarray,
        stage: int,
        age: int,
        relative_rotation: np.ndarray,
        start_joints: np.ndarray,
    ) -> np.ndarray:
        """返回 (1, 640) float32 的 SuperMimic motion_encoder 动态锚点目标。"""
        mix = self.mix(target)
        length = self.lengths[stage]  # (2,)
        ticks = max(1.0, (1.0 - mix) * float(length[0]) + mix * float(length[1]))
        age_h = age + self.horizon  # (10,)
        phase_h = np.minimum((age_h + 1.0) / ticks, 1.0)  # (10,)
        idx = self.starts[stage][None, :] + phase_h[:, None] * length[None, :]  # (10, 2)
        end = self.events[:, 3]
        lo = idx.astype(np.int64)
        hi = np.minimum(lo + 1, end[None, :])
        frac = (idx - lo).astype(np.float32)[..., None]  # (10, 2, 1)

        lv = np.arange(2)[None, :]
        jd = self.joint_deltas[lv, lo] + frac * (
            self.joint_deltas[lv, hi] - self.joint_deltas[lv, lo]
        )  # (10, 2, 29)
        jv = self.jvel[lv, lo] + frac * (self.jvel[lv, hi] - self.jvel[lv, lo])
        rq = self.rel_quat[lv, lo] + frac * (
            self.rel_quat[lv, hi] - self.rel_quat[lv, lo]
        )

        jd_mix = jd[:, 0] + mix * (jd[:, 1] - jd[:, 0])
        jv_mix = jv[:, 0] + mix * (jv[:, 1] - jv[:, 0])
        if stage == Stage.SETTLE:
            jv_mix = np.zeros_like(jv_mix)
        dot = np.sum(rq[:, 0] * rq[:, 1], axis=-1, keepdims=True)
        q1 = np.where(dot < 0.0, -rq[:, 1], rq[:, 1])
        rq_mix = rq[:, 0] + mix * (q1 - rq[:, 0])
        R_delta = quat_to_matrix_np(rq_mix)  # (10, 3, 3)

        j_seq = start_joints[None, :] + jd_mix  # (10, 29)
        j_flat = np.concatenate((j_seq, jv_mix), axis=-1).reshape(580)
        R_rel = np.asarray(relative_rotation, dtype=np.float64)[None, :, :] @ R_delta
        r_flat = R_rel[:, :, :2].reshape(60)
        return np.concatenate((j_flat, r_flat)).astype(np.float32)[None, :]


class ArmTrajectoryNP:
    """env/arm_trajectory.py:ArmTrajectory(ref_anchor=True) 的纯 NumPy 等价实现。"""

    def __init__(self, path: Path, joint_rows: list[dict], force_cfg: dict):
        rows = joint_rows[15:]
        with np.load(path, allow_pickle=False) as ref:
            np.testing.assert_array_equal(ref["names"], [r["joint_name"] for r in rows])
            self.dt = float(ref["dt"])
            self.frames = np.asarray(ref["arms"], dtype=np.float32)
            self.hands = np.asarray(ref["hands"], dtype=np.float32)
            self.events = np.asarray(ref["events"], dtype=np.int64)
            self.targets = np.asarray(ref["targets"], dtype=np.float32)
        if self.dt != CONTROL_PERIOD_S or self.targets[0, 2] >= self.targets[1, 2]:
            raise ValueError("双臂参考的周期或键高异常")
        self.step_size = np.clip(
            np.max(np.abs(np.diff(self.frames, axis=1)), axis=(0, 1)),
            self.dt,
            3.5 * self.dt,
        ).astype(np.float64)
        self.limits = np.asarray(
            [r["soft_joint_limit_rad"] for r in rows], dtype=np.float64
        )
        self.budget = np.array(
            [0.065] * 7 + [0.72, 0.55, 0.55, 0.68, 0.20, 0.13, 0.13], dtype=np.float64
        )
        self.inverse_kp = np.array(
            [1.0 / r["kp_nm_per_rad"] for r in rows], dtype=np.float64
        )
        self.stop_force = float(force_cfg["stop_force_n"])
        self.contact_gap = float(force_cfg["max_gap_m"])
        self.press_gain = self.stop_force * self.inverse_kp[7:]
        self.inverse_kp[7:11] = 0.0
        self.feedback_weight = np.array(
            [1.0, 1.0, 1.0, 1.0, 0.20, 0.20, 0.20], dtype=np.float64
        )
        pre, peak, release, end = self.events.T
        self.starts = np.stack((pre * 0, pre, release, end))
        self.lengths = np.stack((pre, peak - pre, end - release, end * 0))
        T = self.frames.shape[1]
        app_prog = np.zeros((2, T), dtype=np.float32)
        ret_prog = np.zeros((2, T), dtype=np.float32)
        for i in range(2):
            pre_i, _, rel_i, end_i = self.events[i].tolist()
            for seg_start, seg_end, dst in (
                (0, pre_i, app_prog),
                (rel_i, end_i, ret_prog),
            ):
                step = np.linalg.norm(
                    np.diff(self.hands[i, seg_start : seg_end + 1], axis=0), axis=-1
                )
                soft = step * (step * step / (step * step + 0.003**2))
                cum = np.concatenate(([0.0], np.cumsum(soft)))
                dst[i, seg_start : seg_end + 1] = cum / max(float(cum[-1]), 1e-6)
                dst[i, seg_end:] = 1.0
        self.approach_progress = app_prog
        self.retract_progress = ret_prog

    def mix(self, target: np.ndarray) -> float:
        m = (np.float32(target[2]) - self.targets[0, 2]) / (
            self.targets[1, 2] - self.targets[0, 2]
        )
        return float(np.clip(m, np.float32(0.0), np.float32(1.0)))

    def _sample_progress(self, table: np.ndarray, idx: np.ndarray, end: np.ndarray) -> np.ndarray:
        lo = idx.astype(np.int64)
        hi = np.minimum(lo + 1, end)
        lv = np.arange(2)
        return table[lv, lo] + (idx - lo) * (table[lv, hi] - table[lv, lo])

    def sample(
        self, target: np.ndarray, stage: int, age: int, start_pose: np.ndarray | None = None
    ) -> tuple[np.ndarray, float]:
        mix = self.mix(target)
        end = self.events[:, 3]
        length = self.lengths[stage]
        ticks = max(1.0, (1.0 - mix) * float(length[0]) + mix * float(length[1]))
        phase = min((age + 1.0) / ticks, 1.0)
        idx = self.starts[stage] + phase * length
        lo = idx.astype(np.int64)
        hi = np.minimum(lo + 1, end)
        lv = np.arange(2)
        pair = self.frames[lv, lo] + (idx - lo)[:, None] * (
            self.frames[lv, hi] - self.frames[lv, lo]
        )
        angles = (pair[0] + mix * (pair[1] - pair[0])).astype(np.float64)
        if start_pose is not None:
            first = self.frames[0, 0] + mix * (self.frames[1, 0] - self.frames[0, 0])
            sp = self._sample_progress(self.approach_progress, idx, end)
            sr = self._sample_progress(self.retract_progress, idx, end)
            if stage == Stage.APPROACH:
                home_w = 1.0 - float(sp[0] + mix * (sp[1] - sp[0]))
            elif stage == Stage.RETRACT:
                home_w = float(sr[0] + mix * (sr[1] - sr[0]))
            elif stage == Stage.SETTLE:
                home_w = 1.0
            else:
                home_w = 0.0
            angles = angles + home_w * (start_pose - first)
        return angles, float(phase)

    def approach_offset(
        self,
        target: np.ndarray,
        stage: int,
        age: int,
        idle: np.ndarray,
        normal: np.ndarray,
    ) -> np.ndarray:
        if stage != Stage.APPROACH:
            return np.zeros(3, dtype=np.float64)
        mix = self.mix(target)
        pre = self.events[:, 0]
        ticks = (1.0 - mix) * float(pre[0]) + mix * float(pre[1])
        phase = min((age + 1.0) / ticks, 1.0)
        idx = phase * pre
        lo = idx.astype(np.int64)
        hi = np.minimum(lo + 1, pre)
        lv = np.arange(2)
        curve_pair = self.hands[lv, lo] + (idx - lo)[:, None] * (
            self.hands[lv, hi] - self.hands[lv, lo]
        )
        sp = self._sample_progress(self.approach_progress, idx, pre)
        blend = float(sp[0] + mix * (sp[1] - sp[0]))
        start = idle + 0.085 * normal
        displacements = curve_pair - self.hands[:, 0]
        span_pair = self.hands[lv, pre] - self.hands[:, 0]
        curve = displacements[0] + mix * (displacements[1] - displacements[0])
        span = span_pair[0] + mix * (span_pair[1] - span_pair[0])
        return (1.0 - blend) * (start - target) + curve - blend * span

    def hand_target(
        self,
        target: np.ndarray,
        stage: int,
        age: int,
        phase: float,
        idle: np.ndarray,
        normal: np.ndarray,
        return_start: np.ndarray | None = None,
    ) -> np.ndarray:
        if stage == Stage.APPROACH:
            return target + self.approach_offset(target, stage, age, idle, normal) - 0.085 * normal
        idle_gap = float(np.dot(target - idle, normal))
        clearance = float(np.clip(RETRACT_CLEARANCE_M + 0.025 - idle_gap, 0.0, 0.05))
        idle_clear = idle - clearance * normal
        if stage == Stage.SETTLE:
            return idle_clear
        if stage == Stage.PUSH:
            blend = phase * phase * (3.0 - 2.0 * phase)
            return target + (-0.085 + 0.125 * blend) * normal
        release, end = self.events[:, 2], self.events[:, 3]
        idx = release + phase * (end - release)
        lo = idx.astype(np.int64)
        hi = np.minimum(lo + 1, end)
        lv = np.arange(2)
        curve = self.hands[lv, lo] + (idx - lo)[:, None] * (
            self.hands[lv, hi] - self.hands[lv, lo]
        )
        mix = self.mix(target)
        sr = self._sample_progress(self.retract_progress, idx, end)
        arc = curve - (
            self.hands[lv, release]
            + sr[:, None] * (self.hands[lv, end] - self.hands[lv, release])
        )
        blend_r = float(sr[0] + mix * (sr[1] - sr[0]))
        release_point = target if return_start is None else return_start
        retract = (
            release_point
            + blend_r * (idle_clear - release_point)
            + (arc[0] + mix * (arc[1] - arc[0]))
        )
        inward = max(0.0, float(np.dot(retract - release_point, normal)))
        return retract - inward * normal

    def command(
        self,
        decoded_target: np.ndarray,
        previous: np.ndarray,
        reference: np.ndarray,
        target: np.ndarray,
        stage: int,
        phase: float,
        error: np.ndarray,
        jacobian_rows: np.ndarray,
        integral: np.ndarray,
        hand_velocity: np.ndarray,
        bias_torque: np.ndarray,
        to_face: np.ndarray,
        normal: np.ndarray,
    ) -> np.ndarray:
        if stage == Stage.APPROACH:
            reach = phase * phase
        elif stage == Stage.PUSH:
            reach = 1.0
        else:
            reach = max(0.0, 1.0 - phase)
        mix = self.mix(target)
        ref_tgt = self.targets[0] + mix * (self.targets[1] - self.targets[0])
        offset = float(np.linalg.norm(target - ref_tgt))
        lower = decoded_target[:15]
        arm_command = decoded_target[15:]
        room = self.budget.copy()
        room[7:11] = 0.25 + reach * (room[7:11] + 3.0 * offset)
        room[11:] += min(0.7, 2.0 * offset * reach)
        desire = reference + np.clip(arm_command - reference, -room, room)
        desire = desire + np.clip(bias_torque * self.inverse_kp, -0.35, 0.35)
        correction = jacobian_rows @ np.clip(error, -0.15, 0.15)
        working = stage <= Stage.PUSH
        rate = 38.0 if working else 18.0
        decay = 0.06 if working else 0.35
        integral[:] = np.clip(
            integral + self.dt * (rate * correction - decay * integral), -1.5, 1.5
        )
        damping = jacobian_rows @ np.clip(hand_velocity, -2.0, 2.0)
        desire[7:] += (22.0 * correction - 3.2 * damping + integral) * self.feedback_weight
        if stage == Stage.PUSH:
            gap = float(np.dot(to_face, normal))
            lateral = float(np.linalg.norm(to_face - gap * normal))
            engage = float(
                np.clip(1.0 - gap / self.contact_gap, 0.0, 1.0)
                * np.clip(1.0 - lateral / 0.035, 0.0, 1.0)
            )
            desire[7:] += engage * (jacobian_rows @ normal) * self.press_gain
        desire = np.clip(desire, self.limits[:, 0], self.limits[:, 1])
        arms = previous[15:] + np.clip(desire - previous[15:], -self.step_size, self.step_size)
        return np.concatenate((lower, arms))


class ArmKinematicsNP:
    """用轻量级 MuJoCo 单步正运动学提供右手前缘、雅可比、重力偏置与 15 N 推力估算。"""

    def __init__(self, model: mujoco.MjModel, joint_rows: list[dict]):
        self.model = model
        self.data = mujoco.MjData(model)
        self.force_data = mujoco.MjData(model)
        prefix = ""
        try:
            model.joint(joint_rows[0]["joint_name"])
        except KeyError:
            prefix = "robot/"
        self.prefix = prefix
        joints = [model.joint(prefix + r["joint_name"]) for r in joint_rows]
        self.pos = np.array([j.qposadr.item() for j in joints], dtype=np.int64)
        self.vel = np.array([j.dofadr.item() for j in joints], dtype=np.int64)
        self.arm_idx = np.array(
            [i for i, r in enumerate(joint_rows) if r["joint_name"].startswith("right_") and i >= 15],
            dtype=np.int64,
        )
        assert len(self.arm_idx) == 7
        self.arm_joint_ids = np.array([joints[i].id for i in self.arm_idx], dtype=np.int64)
        self.arm_dofs = self.vel[self.arm_idx]
        self.hand = model.geom(prefix + "right_hand_collision").id
        self.feet = np.array(
            [model.site(prefix + side + "_foot").id for side in ("left", "right")],
            dtype=np.int64,
        )
        self.distal = distal_sign_np(model, self.hand)
        self.radius = float(model.geom_size[self.hand, 0])
        self.half = float(model.geom_size[self.hand, 1])
        self._J = np.empty((3, model.nv))
        self._mass_acc = np.empty(model.nv)
        self._prev_qvel: np.ndarray | None = None

    def reset_force(self) -> None:
        self._prev_qvel = None

    def _quat_from_mat(self, rot: np.ndarray) -> np.ndarray:
        q = np.empty(4)
        mujoco.mju_mat2Quat(q, np.asarray(rot, dtype=np.float64).ravel())
        return q

    def hand_front(self, data: mujoco.MjData, normal: np.ndarray) -> np.ndarray:
        axis = data.geom_xmat[self.hand].reshape(3, 3)[:, 2]
        return hand_path_point_np(
            data.geom_xpos[self.hand], axis, normal, self.radius, self.half, self.distal
        )

    def geometry_from_state(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        base_rot: np.ndarray,
        gyro: np.ndarray,
        origin_rel_feet: np.ndarray,
        local_from_world: np.ndarray,
        normal_world: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """由实测关节与骨盆姿态计算 ArmTrajectory.command 所需的局部几何量。"""
        m, d = self.model, self.data
        d.qpos[:] = 0.0
        d.qvel[:] = 0.0
        d.qpos[3:7] = self._quat_from_mat(base_rot)
        d.qpos[self.pos] = q
        d.qvel[3:6] = gyro
        d.qvel[self.vel] = dq
        mujoco.mj_fwdPosition(m, d)
        feet_mid = d.site_xpos[self.feet].mean(axis=0).copy()
        # 还原双足静止假设下的骨盆线速度，与 PushReaction 保持一致。
        feet_vel = np.zeros(3)
        for foot in self.feet:
            mujoco.mj_jacSite(m, d, self._J, None, int(foot))
            feet_vel += self._J @ d.qvel
        d.qvel[:3] = -0.5 * feet_vel
        mujoco.mj_forward(m, d)
        hand_w = self.hand_front(d, normal_world)
        center_w = d.geom_xpos[self.hand].copy()
        origin_w = origin_rel_feet + feet_mid
        hand_local = local_from_world @ (hand_w - origin_w)
        center_local = local_from_world @ (center_w - origin_w)
        jac_w = np.cross(d.xaxis[self.arm_joint_ids], hand_w - d.xanchor[self.arm_joint_ids])
        jac_local = jac_w @ local_from_world.T
        bias_torque = d.qfrc_bias[self.vel[15:]].copy()
        pelvis_rel_feet = d.qpos[:3] - feet_mid
        hand_rel_feet = hand_w - feet_mid
        return hand_local, jac_local, center_local, bias_torque, pelvis_rel_feet, hand_rel_feet

    def estimate_force(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        base_rot: np.ndarray,
        gyro: np.ndarray,
        mean_arm_tau: np.ndarray | None,
        interval_s: float | None,
        normal_world: np.ndarray,
    ) -> tuple[float | None, float]:
        """由 20 ms 窗口内右臂 7 轴平均力矩估算沿墙法向反力，并返回手前沿相对双足中点的投影。"""
        m, d = self.model, self.force_data
        d.qpos[:] = 0.0
        d.qvel[:] = 0.0
        d.qpos[3:7] = self._quat_from_mat(base_rot)
        d.qpos[self.pos] = q
        d.qvel[3:6] = gyro
        d.qvel[self.vel] = dq
        mujoco.mj_fwdPosition(m, d)
        feet_vel = np.zeros(3)
        for foot in self.feet:
            mujoco.mj_jacSite(m, d, self._J, None, int(foot))
            feet_vel += self._J @ d.qvel
        d.qvel[:3] = -0.5 * feet_vel
        mujoco.mj_fwdVelocity(m, d)
        feet_mid = d.site_xpos[self.feet].mean(axis=0)
        center = d.geom_xpos[self.hand] - feet_mid
        axis = d.geom_xmat[self.hand].reshape(3, 3)[:, 2]
        hand_x = float(
            np.dot(normal_world, center)
            + self.radius
            + self.half * abs(float(np.dot(normal_world, axis)))
        )
        previous = self._prev_qvel
        self._prev_qvel = d.qvel.copy() if (mean_arm_tau is not None and interval_s) else None
        if previous is None or mean_arm_tau is None or not interval_s or interval_s <= 0:
            return None, hand_x
        mujoco.mj_mulM(m, d, self._mass_acc, (d.qvel - previous) / float(interval_s))
        residual = np.asarray(mean_arm_tau, dtype=np.float64) - (
            self._mass_acc + d.qfrc_bias - d.qfrc_passive
        )[self.arm_dofs]
        body = int(m.geom_bodyid[self.hand])
        center_w = d.geom_xpos[self.hand]
        tip = center_w + np.copysign(
            self.half, float(np.dot(center_w - d.xpos[body], axis))
        ) * axis
        mujoco.mj_jac(m, d, self._J, None, tip, body)
        J = self._J[:, self.arm_dofs]
        force = float(
            np.dot(normal_world, np.linalg.solve(J @ J.T + 1e-6 * np.eye(3), J @ residual))
        )
        return force, hand_x


def retract_reason_np(
    stage: int, age_s: float, force: float | None, hand_gap_m: float, cfg: dict
) -> str | None:
    if stage != Stage.PUSH:
        return None
    if force is None or not np.isfinite([force, hand_gap_m]).all():
        return "feedback_loss"
    if hand_gap_m <= float(cfg["max_gap_m"]) and force >= float(cfg["stop_force_n"]):
        return "force"
    if age_s >= float(cfg["push_timeout_s"]):
        return "push_timeout"
    return None


class TaskStateNP:
    """env/task_state.py:TaskState 的单环境纯 NumPy 等价实现。"""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.stage = int(Stage.APPROACH)
        self.age = 0
        self.hold = 0
        self.elapsed = 0

    def advance(
        self,
        pre_error: float,
        gap: float,
        idle_error: float,
        stable: bool,
        *,
        force_return: bool,
        trajectory_ready: bool,
    ) -> tuple[bool, bool]:
        st = self.stage
        ready = (pre_error < 0.05) and (gap > 0.0) and trajectory_ready
        retracted = (
            (gap > RETRACT_CLEARANCE_M)
            and (idle_error < 0.10)
            and (trajectory_ready or st == Stage.SETTLE)
        )
        if st == Stage.APPROACH:
            valid = ready
        elif st == Stage.PUSH:
            valid = force_return
        elif st == Stage.RETRACT:
            valid = retracted
        else:
            valid = stable and retracted
        self.hold = self.hold + 1 if valid else 0
        trigger = (st == Stage.PUSH) and force_return
        success = (st == Stage.SETTLE) and (self.hold >= 30)
        change = (
            ((st == Stage.APPROACH) and (self.hold >= 5))
            or trigger
            or ((st == Stage.RETRACT) and retracted)
        )
        if change:
            self.stage = st + 1
            self.hold = 0
            self.age = 0
        else:
            self.age += 1
        self.elapsed += 1
        return trigger, success


class _OnnxRunner:
    """统一封装 onnxruntime（真机必选）与可选 onnx.reference（仅工作站离线测试）。"""

    def __init__(
        self,
        onnx_path: Path,
        *,
        intra_op_threads: int = 1,
        worker_cpu: int | None = None,
        allow_reference_fallback: bool = False,
    ):
        expected = [
            "history",
            "goal",
            "relative_rotation",
            "previous_smooth",
            "drive_fraction",
            "anchor_goal",
        ]
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = intra_op_threads if worker_cpu is None else 2
            opts.inter_op_num_threads = 1
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            if worker_cpu is not None:
                opts.add_session_config_entry(
                    "session.intra_op_thread_affinities", str(worker_cpu + 1)
                )
            self._session = ort.InferenceSession(
                str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            in_names = [i.name for i in self._session.get_inputs()]
            if in_names != expected:
                raise ValueError(f"ONNX 输入签名不匹配，期望 {expected}，实际 {in_names}")
            self.backend = f"onnxruntime {ort.__version__}"
            self._is_ort = True
        except ImportError:
            if not allow_reference_fallback:
                raise RuntimeError("真机运行时缺少 onnxruntime，无法加载 policy_ref_2450.onnx")
            import onnx
            from onnx.reference import ReferenceEvaluator

            graph = onnx.load(str(onnx_path))
            in_names = [i.name for i in graph.graph.input]
            if in_names != expected:
                raise ValueError(f"ONNX 输入签名不匹配，期望 {expected}，实际 {in_names}")
            self._session = ReferenceEvaluator(graph)
            self.backend = "onnx.reference"
            self._is_ort = False

    def run(self, feeds: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        if self._is_ort:
            raw_out, smooth_out = self._session.run(["raw", "smooth"], feeds)
            return raw_out, smooth_out
        raw_out, smooth_out = self._session.run(["raw", "smooth"], feeds)
        return np.asarray(raw_out, dtype=np.float32), np.asarray(smooth_out, dtype=np.float32)


class LatentButtonController:
    """基于 6 输入 ONNXRuntime 的 ref-2450 纯 NumPy 控制器。"""

    def __init__(
        self,
        onnx_path: Path,
        anchor_path: Path,
        arms_path: Path,
        joint_rows: list[dict],
        force_cfg: dict,
        *,
        intra_op_threads: int = 1,
        worker_cpu: int | None = None,
        allow_reference_fallback: bool = False,
    ):
        self.joint_rows = joint_rows
        self.offset = np.array(
            [r["nominal_action_offset_rad"] for r in joint_rows], dtype=np.float64
        )
        self.scale = np.array(
            [r["action_scale_rad"] for r in joint_rows], dtype=np.float64
        )
        self.anchor = RefAnchorNP(anchor_path, joint_rows)
        self.arms = ArmTrajectoryNP(arms_path, joint_rows, force_cfg)
        self.force_cfg = dict(force_cfg)
        self.runner = _OnnxRunner(
            onnx_path,
            intra_op_threads=intra_op_threads,
            worker_cpu=worker_cpu,
            allow_reference_fallback=allow_reference_fallback,
        )
        self.backend = self.runner.backend
        # 预热一次消除首拍 JIT/内存分配抖动。
        self.runner.run(
            {
                "history": np.zeros((1, 10, 93), dtype=np.float32),
                "goal": np.zeros((1, 15), dtype=np.float32),
                "relative_rotation": np.eye(3, dtype=np.float32)[None],
                "previous_smooth": np.zeros((1, 32), dtype=np.float32),
                "drive_fraction": np.zeros((1, 1), dtype=np.float32),
                "anchor_goal": np.zeros((1, 640), dtype=np.float32),
            }
        )
        self.previous_target: np.ndarray | None = None
        self.start_joints: np.ndarray | None = None
        self.arm_start: np.ndarray | None = None
        self.arm_integral = np.zeros(7, dtype=np.float64)
        self.previous_center: np.ndarray | None = None
        self.return_start: np.ndarray | None = None
        self.idle = np.zeros(3, dtype=np.float64)
        self.normal = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self.reference = np.eye(3, dtype=np.float64)
        self.raw = np.zeros(29, dtype=np.float32)
        self.smooth = np.zeros((1, 32), dtype=np.float32)
        self.history = np.zeros((10, 93), dtype=np.float32)

    def reset(
        self,
        sensor: np.ndarray,
        rotation: np.ndarray,
        idle_local: np.ndarray,
        normal_local: np.ndarray,
        *,
        initial_history: np.ndarray | None = None,
        initial_raw: np.ndarray | None = None,
    ) -> None:
        self.previous_target = (sensor[6:35] + self.offset).astype(np.float64).copy()
        self.start_joints = self.previous_target.astype(np.float32).copy()
        self.arm_start = self.previous_target[15:].copy()
        self.arm_integral = np.zeros(7, dtype=np.float64)
        self.previous_center = None
        self.return_start = None
        self.idle = np.asarray(idle_local, dtype=np.float64).copy()
        self.normal = np.asarray(normal_local, dtype=np.float64).copy()
        self.reference = np.asarray(rotation, dtype=np.float64).copy()
        self.smooth = np.zeros((1, 32), dtype=np.float32)
        if initial_history is not None:
            hist = np.asarray(initial_history, dtype=np.float32)
            if hist.shape != (10, 93):
                raise ValueError(f"初始历史形状应为 (10, 93)，实际 {hist.shape}")
            self.history = hist.copy()
            self.raw = (
                np.zeros(29, dtype=np.float32)
                if initial_raw is None
                else np.asarray(initial_raw, dtype=np.float32).copy()
            )
        else:
            self.raw = np.zeros(29, dtype=np.float32)
            frame = np.concatenate((np.asarray(sensor, dtype=np.float32), self.raw))
            self.history = np.tile(frame, (10, 1))

    def joint_targets(
        self,
        sensor: np.ndarray,
        goal: np.ndarray,
        rotation: np.ndarray,
        stage: int,
        age: int,
        geometry: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ) -> tuple[np.ndarray, bool]:
        target = np.asarray(goal[:3], dtype=np.float64)
        waypoint, phase = self.arms.sample(target, stage, age, self.arm_start)
        goal_in = np.asarray(goal, dtype=np.float32).copy()
        goal_in[12] = np.float32(phase)
        rel_rot = (rotation.T @ self.reference).astype(np.float32)
        anchor_goal = self.anchor.motion_goal(
            target, stage, age, rel_rot, self.start_joints
        )
        drive = np.array([[self.anchor.drive_fraction(stage, phase)]], dtype=np.float32)

        self.history[:-1] = self.history[1:]
        self.history[-1] = np.concatenate((np.asarray(sensor, dtype=np.float32), self.raw))
        raw_out, smooth_out = self.runner.run(
            {
                "history": self.history[None],
                "goal": goal_in[None],
                "relative_rotation": rel_rot[None],
                "previous_smooth": self.smooth,
                "drive_fraction": drive,
                "anchor_goal": anchor_goal,
            }
        )
        self.raw = raw_out[0]
        self.smooth = smooth_out
        desired = self.offset + self.scale * self.raw.astype(np.float64)

        hand, jacobian, center, bias_torque = geometry
        velocity = (
            np.zeros_like(center)
            if self.previous_center is None
            else (center - self.previous_center) / self.arms.dt
        )
        self.previous_center = center.copy()
        if stage == Stage.RETRACT and age == 0:
            self.return_start = hand.copy()
        path = self.arms.hand_target(
            target, stage, age, phase, self.idle, self.normal, self.return_start
        )
        command = self.arms.command(
            desired,
            self.previous_target,
            waypoint,
            target,
            stage,
            phase,
            path - hand,
            jacobian,
            self.arm_integral,
            velocity,
            bias_torque,
            target - hand,
            self.normal,
        )
        self.previous_target = command.copy()
        return self.previous_target, phase >= 1.0


def validate_workspace_target(xyz: np.ndarray) -> np.ndarray:
    """校验初始水平骨盆系目标坐标是否处于 ref-2450 训练与验证工作空间内。"""
    pt = np.asarray(xyz, dtype=float)
    if pt.shape != (3,) or not np.isfinite(pt).all():
        raise ValueError("按键坐标需要 3 个有限数值（相对锚定水平骨盆 X Y Z，单位米）")
    axes = ("X（前方）", "Y（向左）", "Z（相对骨盆高度）")
    for i, (lo, hi) in enumerate(WORKSPACE_BOUNDS_M):
        if pt[i] < lo or pt[i] > hi:
            raise ValueError(
                f"目标 {axes[i]}={pt[i]:.3f} m 超出中高位原地按键验证范围 [{lo:.2f}, {hi:.2f}] m"
            )
    return pt
