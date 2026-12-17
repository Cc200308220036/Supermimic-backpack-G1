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


class ReferenceRetreat:
    def __init__(self, press, clip, q, base):
        self.press = press
        self.clip = clip
        self.first = press.trigger[1] - 1
        self.last = press.withdraw
        self.handover_frames = round(HANDOVER_S / press.dt)
        self.end = self.last + self.handover_frames
        self.incoming = press.preview()
        self.other = np.setdiff1d(np.arange(q.size), ARM)
        self.start = q[self.other].copy()
        self.travel = clip.joints[self.last, self.other] - self.start
        self.rotations = Slerp([0., 1.], Rotation.from_matrix([base, clip.aligned[self.last]]))
        self.gravity = np.empty(press.geometry.model.nv)
        self.tip, front = press.geometry.measure(q, press.from_world @ base)
        self.distance = max(0., APPROACH_CLEARANCE_M + .010 - (press.target[0] - front))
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
        unit = np.minimum((self.press.withdrawal_tick + clip.offsets) / cycles, 1.)
        progress = smoothstep(unit)
        frames = self.first + unit * (self.last - self.first)
        left = frames.astype(int)
        frac = (frames - left)[:, None]
        right = np.minimum(left + 1, self.last)
        joints = clip.joints[left] + frac * (clip.joints[right] - clip.joints[left])
        velocity_offset = clip.joints.shape[1] // 2
        arm_rate = np.where(unit < 1., (self.last - self.first) / cycles, 0.)
        joints[:, velocity_offset + ARM] *= arm_rate[:, None]
        joints[:, self.other] = self.start + progress[:, None] * self.travel
        rate = 30. * unit**2 * (1. - unit)**2 / (cycles * self.press.dt)
        joints[:, velocity_offset + self.other] = rate[:, None] * self.travel
        return joints, self.rotations(progress).as_matrix()

    def motor_support(self, step, raw, q, base, support):
        if step > self.last:
            # 保留最后一拍的撤离补偿，随落臂参考平滑退出。
            weight = 1. - smoothstep((step - self.last) / self.handover_frames)
            return support + weight * self.last_retreat_support

        press = self.press
        geo = press.geometry
        base = press.from_world @ base
        tip, _ = geo.measure(q, base)
        velocity_yz = (tip[1:] - self.last_tip_yz) / press.dt
        self.tip_velocity_yz = .65 * self.tip_velocity_yz + .35 * velocity_yz
        self.last_tip_yz = tip[1:].copy()
        commanded = q.copy()
        commanded[ARM] = raw[ARM]
        predicted_tip, _ = geo.measure(commanded, base)
        goal_x = self.tip[0] - self.distance * press.withdrawal_progress(step)
        if step >= self.last and press.clearance < APPROACH_CLEARANCE_M:
            goal_x = min(goal_x, tip[0] - (APPROACH_CLEARANCE_M + .010 - press.clearance))
        # 沿键面法向退开时保持进点的横向位置与高度，并抑制下沉速度。
        hold_yz = self.tip[1:] - tip[1:] - .085 * self.tip_velocity_yz
        correction = np.r_[np.clip(goal_x - predicted_tip[0], -.100, 0.),
                           np.clip(hold_yz, -.070, .070)]
        mujoco.mj_comPos(geo.model, geo.data)
        mujoco.mj_jacSite(geo.model, geo.data, geo.jacobian, None, geo.tcp)
        jacobian = geo.jacobian[:, geo.arm_dofs]
        displacement = jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + .025**2 * np.eye(3), correction,
        )
        correction_nm = press.motor.kp[ARM] * np.clip(displacement, -.20, .20)
        # 撤离期间给高度误差单独补力，退到净距后交回落臂参考。
        height_force = np.clip(180. * hold_yz[1], -6., 6.)
        correction_nm += jacobian[2] * height_force
        if press.return_gravity is None:
            geo.measure(q, base)
            mujoco.mj_comPos(geo.model, geo.data)
            mujoco.mj_rne(geo.model, geo.data, 0, self.gravity)
            ramp = smoothstep(press.withdrawal_tick / 5.)
            tail = smoothstep((press.withdrawal_cycles - press.withdrawal_tick) / 10.)
            correction_nm += ramp * tail * np.clip(
                .5 * self.gravity[geo.arm_dofs], -3.0, 3.0,
            )
        # 到力当拍开始卸力，从上拍按压力矩平滑接到撤离力矩。
        torque = self.pressing_torque + self.unload_blend * (support + correction_nm - self.pressing_torque)
        self.last_retreat_support = torque - support
        return torque
