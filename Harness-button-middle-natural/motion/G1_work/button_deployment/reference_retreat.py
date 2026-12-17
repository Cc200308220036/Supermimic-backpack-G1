"""按压结束后，用同一段撤离进度驱动躯干参考和指尖位置。"""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from standing_handover_fixed.a483_reach import APPROACH_CLEARANCE_M, RIGHT_ARM_JOINTS as ARM
from standing_handover_fixed.control import smoothstep


HANDOVER_S = .32
WITHDRAWAL_S = 1.70
UNLOAD_S = .16


def blend_preview(source, target, progress):
    """混合各个未来帧的关节目标，并沿旋转最短路径混合骨盆姿态。"""
    weight = smoothstep(progress)
    if weight == 0.:
        return source
    if weight == 1.:
        return target
    source_joints, source_rotations = source
    target_joints, target_rotations = target
    relative = source_rotations.swapaxes(-1, -2) @ target_rotations
    delta = Rotation.from_matrix(relative).as_rotvec()
    rotations = source_rotations @ Rotation.from_rotvec(weight * delta).as_matrix()
    return source_joints + weight * (target_joints - source_joints), rotations


def _apply_directional_guard(
    torque: np.ndarray,
    dist_lo: np.ndarray,
    dist_hi: np.ndarray,
    start_rad: float,
    zero_rad: float,
) -> np.ndarray:
    """Attenuate outward feedforward torque near soft limits; preserve inward pull-back."""
    span = max(start_rad - zero_rad, 1e-6)
    scale_neg = np.clip((dist_lo - zero_rad) / span, 0.0, 1.0)
    scale_pos = np.clip((dist_hi - zero_rad) / span, 0.0, 1.0)
    return np.where(torque < 0.0, torque * scale_neg, torque * scale_pos)


class ReferenceRetreat:
    def __init__(self, press, clip, q, base):
        self.press = press
        self.clip = clip
        self.last = press.withdraw
        self.handover_frames = round(HANDOVER_S / press.dt)
        self.end = self.last + self.handover_frames
        self.incoming = press.preview()
        self.other = np.setdiff1d(np.arange(q.size), ARM)
        self.start = q[self.other].copy()
        self.travel = clip.joints[self.last, self.other] - self.start
        self.rotations = Slerp([0., 1.], Rotation.from_matrix([base, clip.aligned[self.last]]))
        self.arm_start = q[ARM].copy()
        self.arm_travel = clip.joints[self.last, ARM] - self.arm_start
        self.incoming[0][:, ARM] = self.arm_start
        self.incoming[0][:, len(q) + ARM] = 0.
        self.tip, _ = press.geometry.measure(q, press.from_world @ base)
        self.last_tip_yz = self.tip[1:].copy()
        self.tip_velocity_yz = np.zeros(2)
        self.pressing_torque = press.approach_torque.copy()
        self.last_retreat_support = np.zeros_like(self.pressing_torque)

    @property
    def unload_blend(self):
        return smoothstep(self.press.withdrawal_tick * self.press.dt / UNLOAD_S)

    def goal(self, _frames, base):
        clip = self.clip
        withdrawal = self.withdrawal_preview()
        if clip.frame <= self.last:
            # 到力当拍沿用上拍的预览，右臂仍由撤离控制立即接管。
            elapsed = max(0, self.press.withdrawal_tick - 1) / self.handover_frames
            joints, rotation = blend_preview(self.incoming, withdrawal, elapsed)
        else:
            # 通过撤离净距检查后，再把未来参考逐步接回原落臂段。
            frames = np.minimum(clip.frame + clip.offsets, len(clip.joints) - 1)
            lowering = clip.joints[frames], clip.aligned[frames]
            elapsed = (clip.frame - self.last) / self.handover_frames
            joints, rotation = blend_preview(withdrawal, lowering, elapsed)
        relative = (base.T @ rotation)[..., :2]
        return np.r_[joints.ravel(), relative.ravel()].astype(np.float32)

    def withdrawal_preview(self):
        clip = self.clip
        cycles = self.press.withdrawal_cycles
        unit = np.minimum((self.press.withdrawal_tick + clip.offsets) / cycles, 1.0)
        progress = smoothstep(unit)
        rate = 30.0 * unit**2 * (1.0 - unit) ** 2 / (cycles * self.press.dt)
        joints = np.empty((len(clip.offsets), clip.joints.shape[1]), dtype=float)
        velocity_offset = clip.joints.shape[1] // 2
        joints[:, ARM] = self.arm_start + progress[:, None] * self.arm_travel
        joints[:, velocity_offset + ARM] = rate[:, None] * self.arm_travel
        joints[:, self.other] = self.start + progress[:, None] * self.travel
        joints[:, velocity_offset + self.other] = rate[:, None] * self.travel
        return joints, self.rotations(progress).as_matrix()

    def _guard_total(self, q, torque):
        q_arm = np.asarray(q, dtype=float)[ARM]
        lo = self.press.raw_soft_limits[:, 0]
        hi = self.press.raw_soft_limits[:, 1]
        guarded = _apply_directional_guard(
            torque, q_arm - lo, hi - q_arm, start_rad=np.deg2rad(10.0), zero_rad=np.deg2rad(3.0)
        )
        cap = .85 * self.press.motor.torque_limit[ARM]
        return np.clip(guarded, -cap, cap)

    def rl_support(self, step, q, base):
        """Smooth pressing-torque unload + gentle bounded height-hold for RL-driven retreat."""
        press = self.press
        if step > self.last:
            weight = 1.0 - smoothstep((step - self.last) / self.handover_frames)
            return self._guard_total(q, weight * self.last_retreat_support)

        geo = press.geometry
        anchored_base = press.from_world @ base
        tip, _ = geo.measure(q, anchored_base)
        velocity_yz = (tip[1:] - self.last_tip_yz) / press.dt
        self.tip_velocity_yz = 0.65 * self.tip_velocity_yz + 0.35 * velocity_yz
        self.last_tip_yz = tip[1:].copy()

        mujoco.mj_comPos(geo.model, geo.data)
        mujoco.mj_jacSite(geo.model, geo.data, geo.jacobian, None, geo.tcp)
        jacobian = geo.jacobian[:, geo.arm_dofs]

        dz = float(self.tip[2] - tip[2])
        vz = float(self.tip_velocity_yz[1])
        hold_z_force = float(np.clip(150.0 * dz - 10.0 * vz, -4.0, 9.0))
        hold_tau = jacobian[2] * hold_z_force

        # 在腕部转动前逐步拉开净距，抑制掌缘二次触键。
        if press.clearance is not None:
            progress = smoothstep(press.withdrawal_tick / press.withdrawal_cycles)
            desired_gap = (APPROACH_CLEARANCE_M + .010) * progress
            deficit_x = max(0., desired_gap - press.clearance)
            pull_x_force = -min(5., 120. * deficit_x + 2. * press.exit_wait_ticks * press.dt)
            hold_tau = hold_tau + jacobian[0] * pull_x_force


        unload = (1. - self.unload_blend) * self.pressing_torque
        total = self._guard_total(q, unload + self.unload_blend * np.clip(hold_tau, -3., 3.))
        self.last_retreat_support = total.copy()
        return total
