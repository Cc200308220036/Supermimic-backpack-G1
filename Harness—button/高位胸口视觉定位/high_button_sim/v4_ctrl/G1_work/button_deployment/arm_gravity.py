"""中位按键规划阶段计算右臂重力前馈。"""

import numpy as np
from pinocchio import rpy

from hpr_bp_g1.config import robot_model_paths
from hpr_bp_g1.motion.joints import BODY_JOINTS, URDF_NAME
from hpr_bp_g1.runtime.arm_dynamics import ArmFeedforward
from standing_handover_fixed.a483 import (
    ARM_GRAVITY_FULL_JOINTS, ARM_GRAVITY_JOINTS, ARM_GRAVITY_WITH_ROLL_JOINTS, NAMES,
    RIGHT_SHOULDER_PITCH, RIGHT_SHOULDER_ROLL, arm_gravity_limits_nm,
)
from standing_handover_fixed.control import smoothstep


# 首次对照使用部分重力补偿，模型力矩与现场电机估算值存在差异。
GRAVITY_SCALE = 0.5
FULL_ARM_SHOULDER_SCALE = 1.0


class MiddleArmGravity:
    def __init__(self, *, shoulder_roll=False, full_arm=False, motor=None):
        urdf, _ = robot_model_paths("g1-bp")
        self.model = ArmFeedforward(urdf, reference_joints={})
        by_name = {URDF_NAME[joint]: joint for joint in BODY_JOINTS}
        self.pose_joints = tuple(by_name[name] for name in NAMES)
        if full_arm:
            self.joint_indices = ARM_GRAVITY_FULL_JOINTS
        else:
            self.joint_indices = ARM_GRAVITY_WITH_ROLL_JOINTS if shoulder_roll else ARM_GRAVITY_JOINTS
        self.limits_nm = arm_gravity_limits_nm(self.joint_indices, motor)
        self.scales = np.full(len(self.joint_indices), GRAVITY_SCALE)
        if full_arm:
            for joint in (RIGHT_SHOULDER_PITCH, RIGHT_SHOULDER_ROLL):
                self.scales[self.joint_indices.index(joint)] = FULL_ARM_SHOULDER_SCALE
        self.output_joints = tuple(self.pose_joints[index] for index in self.joint_indices)

    def _selected_torques(self, q, pelvis_rpy):
        pose = dict(zip(self.pose_joints, q, strict=True))
        gravity = self.model.torque_nm(actual=pose, pelvis_rpy=pelvis_rpy)
        selected = np.array([gravity[joint] for joint in self.output_joints])
        return np.clip(self.scales * selected, -self.limits_nm, self.limits_nm)

    def at_pose(self, q, base):
        support = np.zeros(len(NAMES))
        support[self.joint_indices] = self._selected_torques(q, rpy.matrixToRpy(base))
        return support

    def profile(self, entry, joints, anchor_base, *, lift_frames=None):
        pelvis_rpy = rpy.matrixToRpy(anchor_base)
        frames = np.arange(1, len(joints) + 1)
        distance = np.abs(frames - entry.press_frame)
        blend = smoothstep(1 - np.maximum(0, distance - entry.hold_frames) / entry.ramp_frames)
        if lift_frames is not None:
            # 随垂直抬臂渐入，到达按键高度后以满值补偿水平前移。
            start, lifted = lift_frames
            first_hold = entry.press_frame - 1 - entry.hold_frames
            blend[:first_hold] = smoothstep((frames[:first_hold] - start) / (lifted - start))
        profile = np.zeros((len(joints), len(self.output_joints)))
        for frame in np.flatnonzero(blend):
            profile[frame] = blend[frame] * self._selected_torques(joints[frame, :len(NAMES)], pelvis_rpy)
        return profile
