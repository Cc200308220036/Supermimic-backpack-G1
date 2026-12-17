"""中位 A484 的右臂按压轨迹与身体姿态换算。"""

import mujoco
import numpy as np
from scipy.optimize import least_squares

from plan_button import world_from_level
from button_deployment.__main__ import pelvis_positions
from standing_handover_fixed import a483
from standing_handover_fixed.a483_reach import (
    KINEMATICS, MIDDLE_TCP_SITE, RIGHT_ARM_JOINTS, right_hand_endpoint,
)
from standing_handover_fixed.control import smoothstep


def make_waypoints(marker, starting_path, entry):
    center = entry.press_frame - 1
    first, last = center - entry.hold_frames, center + entry.hold_frames
    # 同一段水平行程在推进和撤回时使用相同的时间。
    horizontal_frames = 2 * entry.clearance_hold
    align, withdraw = first - horizontal_frames, last + horizontal_frames
    travel = entry.ramp_frames + entry.clearance_hold
    start = 0
    finish = min(len(starting_path) - 1, withdraw + travel + 2 * entry.clearance_hold)
    release = finish - entry.clearance_hold
    back = withdraw + entry.clearance_hold
    if not 0 < align < first <= last < withdraw < back < release < finish:
        raise ValueError("A484 参考长度不足")
    frames = np.arange(len(starting_path))
    blend = smoothstep(frames / entry.clearance_hold)
    blend *= smoothstep((finish - frames) / (finish - release))
    goals = starting_path.copy()

    # 保留 A484 的抬臂弧线，向键帽前方的对准点逐步平移。
    standoff = marker - [.135, 0., 0.]
    pressed = marker + [entry.press_offset[0], 0., 0.]
    lift = slice(start, align + 1)
    w = smoothstep(frames[lift] / align)
    # 原动作前约 75 帧保持站姿。将实际抬手段展开，手先离开髋侧再向内对准。
    arc = starting_path[75:101]
    def sample_arc(progress):
        return np.column_stack([np.interp(progress, np.linspace(0., 1., len(arc)), col)
                                for col in arc.T])
    goals[lift] = sample_arc(frames[lift] / align) + w[:, None] * (standoff - arc[-1])
    goals[lift, 0] = np.minimum(goals[lift, 0], standoff[0])
    goals[lift, 1] -= .012 * np.sin(np.pi * np.minimum(1., 2. * frames[lift] / align)) ** 2

    x = starting_path[align:first+1, 0]
    linear = smoothstep(np.linspace(0., 1., len(x)))
    if x[-1] - x[0] > 1e-4:
        natural = np.maximum.accumulate(np.clip((x - x[0]) / (x[-1] - x[0]), 0., 1.))
        linear = .7 * natural + .3 * linear
    goals[align:first+1] = standoff + linear[:, None] * (pressed - standoff)
    goals[first:last+1] = pressed
    w = smoothstep(np.linspace(0., 1., withdraw-last+1))
    goals[last:withdraw+1] = pressed + w[:, None] * (standoff - pressed)
    goals[withdraw:back+1] = standoff
    w = smoothstep(np.linspace(0., 1., finish-back+1))
    goals[back:finish+1] = (sample_arc(np.linspace(1., 0., len(w)))
                            + (1. - w[:, None]) * (standoff - arc[-1])
                            + w[:, None] * (starting_path[finish] - arc[0]))
    goals[back:finish+1, 0] = np.minimum(goals[back:finish+1, 0], standoff[0])
    # 落手时沿髋部外侧回到原站姿。
    goals[back:finish+1, 1] -= .045 * np.sin(np.linspace(0., np.pi, len(w))) ** 2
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
        # A484 按压段的腕部局部 X 指向指尖，Y 指向掌心，保留两个轴以确定完整手姿。
        first = span[3]
        self.data.qpos[:] = self.poses[first]
        self.hand_at(command_arm[first])
        desired = self.data.xmat[self.body].reshape(3, 3)[:, :2].T.copy()
        rot_jac = np.empty_like(self.jacobian)
        for i in range(start + 1, finish):
            orient = .035 * smoothstep((i - lifted + 36) / 36.) * smoothstep((span[5] + 14 - i) / 28.)
            self.data.qpos[:] = self.poses[i]
            preferred = command_arm[i] + blend[i] * (measured_arm[i] - command_arm[i])
            carried = arm[i - 1] + command_arm[i] - command_arm[i - 1]
            return_budget = (finish - i) * step
            lower, upper = limits[i].T
            increment = lift_step if lift_step is not None and i <= lifted else step
            minimum = np.maximum.reduce([lower, arm[i - 1] - increment, command_arm[finish] - return_budget])
            maximum = np.minimum.reduce([upper, arm[i - 1] + increment, command_arm[finish] + return_budget])
            # 腕滚转接近极限时，肩偏航容易反向大幅补偿。保留自然滚转活动区间。
            minimum[4] = max(minimum[4], -1.15)
            maximum[4] = min(maximum[4], 1.15)
            maximum[2] = min(maximum[2], 1.2)
            # 限制肩侧摆向躯干内收，尤其是手腕解除朝向约束的撤离段。
            maximum[1] = min(maximum[1], .12)
            if np.any(minimum >= maximum):
                raise ValueError(f"第 {i + 1} 帧的右臂位置、速度或力矩范围没有公共解")

            elbow_weight = 0.0 if elbow_weights is None else elbow_weights[i]
            if elbow_weight:
                self.hand_at(elbow_reference[i])
                elbow_target = self.data.xanchor[self.elbow].copy()

            def residual(q):
                tip = self.hand_at(q)
                errors = np.r_[tip - goals[i], (q - preferred) * pose_weight, (q - carried) * continuity_weight]
                if orient:
                    axes = self.data.xmat[self.body].reshape(3, 3)[:, :2].T
                    errors = np.r_[errors, orient * (axes - desired).ravel()]
                if elbow_weight:
                    errors = np.r_[errors, elbow_weight * (self.data.xanchor[self.elbow] - elbow_target)]
                return errors

            def jacobian(q):
                tip = self.hand_at(q)
                mujoco.mj_comPos(self.model, self.data)
                mujoco.mj_jac(self.model, self.data, self.jacobian, rot_jac, tip, self.body)
                rows = [self.jacobian[:, self.dofs], pose_weight * identity, continuity_weight * identity]
                if orient:
                    for axis in self.data.xmat[self.body].reshape(3, 3)[:, :2].T:
                        rows.append(orient * np.cross(rot_jac[:, self.dofs].T, axis).T)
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


