"""中位 A484 的右臂按压轨迹与身体姿态换算。"""

import mujoco
import numpy as np
from scipy.optimize import least_squares

from plan_button import world_from_level
from button_deployment.__main__ import pelvis_positions
from standing_handover_fixed import a483
from standing_handover_fixed.a483_reach import (
    APPROACH_CLEARANCE_M, KINEMATICS, MIDDLE_TCP_SITE, RIGHT_ARM_JOINTS, right_hand_endpoint,
)
from standing_handover_fixed.control import smoothstep


def make_waypoints(marker, starting_path, entry):
    center = entry.press_frame - 1
    first, last = center - entry.hold_frames, center + entry.hold_frames
    # 同一段水平行程在推进和撤回时使用相同的时间。
    horizontal_frames = 2 * entry.clearance_hold
    align, withdraw = first - horizontal_frames, last + horizontal_frames
    travel = entry.ramp_frames + entry.clearance_hold
    return_reference = first - 3 * entry.clearance_hold - travel
    start = 0
    finish = min(len(starting_path) - 1, withdraw + travel + 2 * entry.clearance_hold)
    release = finish - entry.clearance_hold
    back = withdraw + entry.clearance_hold
    lowered = release - entry.clearance_hold
    if not (0 < entry.clearance_hold < align < first <= last
            < withdraw < back < lowered < release < finish < len(starting_path)
            and 0 <= return_reference < align):
        raise ValueError("参考长度不足以排入抬手、平推和收手")

    frames = np.arange(len(starting_path))
    blend = smoothstep(frames / entry.clearance_hold)
    blend *= smoothstep((finish - frames) / (finish - release))
    goals = starting_path.copy()

    def move(begin, end, origin, goal):
        t = smoothstep((frames[begin:end + 1] - begin) / (end - begin))
        goals[begin:end + 1] = origin + t[:, None] * (goal - origin)

    # 收手仍先退至髋外侧，再落手。
    entry_point = starting_path[return_reference]
    standoff = marker - np.array([2 * APPROACH_CLEARANCE_M, 0.0, 0.0])
    low = entry_point.copy()
    low[0] = min((entry_point[0] + marker[0]) / 2, standoff[0])
    raised = low.copy()
    raised[2] = marker[2]
    pressed = marker + np.array([entry.press_offset[0], 0.0, 0.0])
    # 从首帧直接抬到键帽前的对准点，三个坐标共用同一条五次时间曲线。
    move(start, align, starting_path[start], standoff)
    move(align, first, standoff, pressed)
    goals[first:last + 1] = pressed
    move(last, withdraw, pressed, standoff)
    move(withdraw, back, standoff, raised)
    move(back, lowered, raised, low)
    move(lowered, release, low, starting_path[release])
    # 抬手结束与横向对准共用一个参考帧。
    return goals, blend, (start, align, align, first, last, withdraw, finish)


class RecordedArm:
    """固定记录中的非右臂姿态，用同一个手端定义求位置和关节雅可比。"""

    def __init__(self, joints, base_matrices, anchor_base, *, kinematics_path=KINEMATICS, tcp_site=MIDDLE_TCP_SITE):
        self.model = mujoco.MjModel.from_xml_path(str(kinematics_path))
        self.data = mujoco.MjData(self.model)
        self.qpos = np.array([self.model.joint(name).qposadr.item() for name in a483.NAMES])
        self.arm_qpos = self.qpos[RIGHT_ARM_JOINTS]
        self.dofs = [self.model.joint(a483.NAMES[i]).dofadr.item() for i in RIGHT_ARM_JOINTS]
        self.hand = self.model.geom("right_hand_collision").id
        self.site = self.model.site(tcp_site).id if tcp_site is not None else None
        self.body = self.model.geom_bodyid[self.hand] if self.site is None else self.model.site_bodyid[self.site]
        self.elbow = self.model.joint("right_elbow_joint").id
        self.elbow_body = self.model.jnt_bodyid[self.elbow]
        self.jacobian = np.empty((3, self.model.nv))
        anchor_from_world = world_from_level(anchor_base).T
        roots = pelvis_positions(zip(joints, base_matrices, strict=True))
        self.poses = np.tile(self.model.qpos0, (len(joints), 1))
        self.poses[:, self.qpos] = joints
        for i, (root, base) in enumerate(zip(roots, base_matrices, strict=True)):
            self.poses[i, :3] = anchor_from_world @ world_from_level(base) @ root
            mujoco.mju_mat2Quat(self.poses[i, 3:7], (anchor_from_world @ base).ravel())

    def hand_at(self, arm):
        self.data.qpos[self.arm_qpos] = arm
        mujoco.mj_kinematics(self.model, self.data)
        if self.site is not None:
            return self.data.site_xpos[self.site].copy()
        return right_hand_endpoint(self.model, self.data, self.hand)

    def positions(self, arms):
        out = np.empty((len(self.poses), 3))
        for i, (pose, arm) in enumerate(zip(self.poses, arms, strict=True)):
            self.data.qpos[:] = pose
            out[i] = self.hand_at(arm)
        return out

    def solve(self, measured_arm, command_arm, goals, blend, limits, step, span, *,
              lift_step=None, elbow_reference=None, elbow_weights=None):
        start, lifted, *_, finish = span
        arm = command_arm.copy()
        # 位移残差以米计。小幅姿态约束保留记录中可达到的肩、肘和腕构型。
        pose_weight = np.full(len(RIGHT_ARM_JOINTS), 0.003)
        # 同一手端位置可由多组关节角达到，让腕偏航更接近记录中的自然姿态。
        wrist_yaw = list(RIGHT_ARM_JOINTS).index(a483.NAMES.index("right_wrist_yaw_joint"))
        pose_weight[wrist_yaw] = 0.0035
        continuity_weight = 0.002
        identity = np.eye(len(RIGHT_ARM_JOINTS))
        for i in range(start + 1, finish):
            self.data.qpos[:] = self.poses[i]
            preferred = command_arm[i] + blend[i] * (measured_arm[i] - command_arm[i])
            carried = arm[i - 1] + command_arm[i] - command_arm[i - 1]
            return_budget = (finish - i) * step
            lower, upper = limits[i].T
            increment = lift_step if lift_step is not None and i <= lifted else step
            minimum = np.maximum.reduce([lower, arm[i - 1] - increment, command_arm[finish] - return_budget])
            maximum = np.minimum.reduce([upper, arm[i - 1] + increment, command_arm[finish] + return_budget])
            if np.any(minimum >= maximum):
                raise ValueError(f"第 {i + 1} 帧的右臂位置、速度或力矩范围没有公共解")

            elbow_weight = 0.0 if elbow_weights is None else elbow_weights[i]
            if elbow_weight:
                self.hand_at(elbow_reference[i])
                elbow_target = self.data.xanchor[self.elbow].copy()

            def residual(q):
                tip = self.hand_at(q)
                errors = np.r_[tip - goals[i], (q - preferred) * pose_weight, (q - carried) * continuity_weight]
                if elbow_weight:
                    errors = np.r_[errors, elbow_weight * (self.data.xanchor[self.elbow] - elbow_target)]
                return errors

            def jacobian(q):
                tip = self.hand_at(q)
                mujoco.mj_comPos(self.model, self.data)
                mujoco.mj_jac(self.model, self.data, self.jacobian, None, tip, self.body)
                rows = [self.jacobian[:, self.dofs], pose_weight * identity, continuity_weight * identity]
                if elbow_weight:
                    mujoco.mj_jac(self.model, self.data, self.jacobian, None,
                                  self.data.xanchor[self.elbow], self.elbow_body)
                    rows.append(elbow_weight * self.jacobian[:, self.dofs])
                return np.vstack(rows)

            initial = np.clip(carried, minimum, maximum)
            result = least_squares(
                residual, initial, jac=jacobian, bounds=(minimum, maximum), max_nfev=40,
                ftol=1e-7, xtol=1e-7, gtol=1e-8,
            )
            if not np.isfinite(result.x).all():
                raise ValueError(f"第 {i + 1} 帧的右臂逆运动学产生异常数值")
            arm[i] = result.x
        return arm


