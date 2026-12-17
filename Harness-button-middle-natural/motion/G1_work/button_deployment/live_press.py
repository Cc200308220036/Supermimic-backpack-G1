"""根据本轮站稳锚点重算中位 A484 的按压姿态。"""

import mujoco
import numpy as np

from button_deployment.press_kinematics import RecordedArm, make_waypoints
from plan_button import world_from_level
from standing_handover_fixed.a483_reach import APPROACH_CLEARANCE_M, KINEMATICS, MAX_ERROR_M, RIGHT_ARM_JOINTS
from standing_handover_fixed.control import smoothstep
from standing_handover_fixed.observe_robot import NAMES
from standing_handover_fixed.press_profile import BODY_JOINTS, PressGeometry, press_step_limit


def body_feedback(recorded, positions, weights):
    model, data = recorded.model, recorded.data
    feet = [model.site(f"{side}_foot").id for side in ("left", "right")]
    soles = [i for i in range(model.ngeom) if "_foot" in model.geom(i).name]
    radius, half_length = model.geom_size[soles, :2].T
    body_qpos = recorded.qpos[BODY_JOINTS]
    activation = np.flatnonzero(weights)
    matrices = np.zeros((len(positions), len(RIGHT_ARM_JOINTS), len(BODY_JOINTS) + 3))
    perturbation = 1e-4

    def anchored_hand(arm):
        tip = recorded.hand_at(arm)
        center = data.site_xpos[feet, :2].mean(axis=0)
        ground = (data.geom_xpos[soles, 2] - radius
                  - np.abs(data.geom_xmat[soles, 8]) * half_length).min()
        return tip - np.r_[center, ground]

    for step in activation:
        pose = recorded.poses[step]
        arm = positions[step]
        data.qpos[:] = pose
        point = recorded.hand_at(arm)
        mujoco.mj_comPos(model, data)
        mujoco.mj_jac(model, data, recorded.jacobian, None, point, recorded.body)
        arm_jacobian = recorded.jacobian[:, recorded.dofs]
        origin = anchored_hand(arm)
        body_jacobian = np.empty((3, len(BODY_JOINTS) + 3))
        for i, index in enumerate(body_qpos):
            data.qpos[index] += perturbation
            body_jacobian[:, i] = (anchored_hand(arm) - origin) / perturbation
            data.qpos[index] = pose[index]
        for i, axis in enumerate(np.eye(3)):
            data.qpos[3:7] = pose[3:7]
            mujoco.mju_quatIntegrate(data.qpos[3:7], axis, perturbation)
            body_jacobian[:, len(BODY_JOINTS) + i] = (anchored_hand(arm) - origin) / perturbation
        # 手臂伸展时提高阻尼，避免细小的身体变化放大为相邻帧的腕部跳变。
        normal = arm_jacobian @ arm_jacobian.T + .0004 * np.eye(3)
        matrices[step] = -arm_jacobian.T @ np.linalg.solve(normal, body_jacobian)
    return matrices


class MiddlePressPlanner:
    def __init__(self, frames, kinematics_path=KINEMATICS, *, collision):
        self.collision = collision
        self.kinematics_path = kinematics_path
        with np.load(KINEMATICS.with_name("mid_a484_press_body.npz"), allow_pickle=False) as data:
            np.testing.assert_array_equal(data["joint_names"], NAMES)
            self.joint_delta = data["joint_delta_rad"]
            self.rotation_delta = data["pelvis_rotation_delta"]
            self.source = data["source_run"].item()
        if (self.joint_delta.shape != (frames, len(NAMES)) or self.rotation_delta.shape != (frames, 3, 3)
                or not np.isfinite(self.joint_delta).all() or not np.isfinite(self.rotation_delta).all()
                or not np.allclose(self.rotation_delta.transpose(0, 2, 1) @ self.rotation_delta, np.eye(3), atol=1e-6)
                or not np.allclose(np.linalg.det(self.rotation_delta), 1.0, atol=1e-6)):
            raise ValueError("中位身体运动参考的帧数、关节或姿态异常")

    def profile(self, entry, joints, package, anchor_q, anchor_base, target_m, *, reference_arm):
        expected_q = np.clip(anchor_q + self.joint_delta, *package.soft_limits.T)
        expected_base = anchor_base @ self.rotation_delta
        recorded = RecordedArm(expected_q, expected_base, anchor_base, kinematics_path=self.kinematics_path)
        original_arm = joints[:, RIGHT_ARM_JOINTS]
        original_hand = recorded.positions(original_arm)
        goals, weights, span = make_waypoints(target_m, original_hand, entry)
        start, lifted, aligned, first, last, withdrawn, _ = span
        frames = np.arange(len(joints))
        # 手端优先。肘部在抬手末段淡出，退出键位后淡入。
        lift_elbow = smoothstep((aligned - frames) / entry.clearance_hold)
        return_elbow = smoothstep((frames - withdrawn) / entry.clearance_hold)
        elbow_weights = 0.1 * weights * (lift_elbow + return_elbow)
        motor = package.motor
        limits = np.broadcast_to(package.soft_limits[RIGHT_ARM_JOINTS],
                                 (len(joints), len(RIGHT_ARM_JOINTS), 2))
        arm = recorded.solve(expected_q[:, RIGHT_ARM_JOINTS], original_arm, goals, weights,
                             limits, motor.step_limit, span, lift_step=press_step_limit(motor),
                             elbow_reference=reference_arm, elbow_weights=elbow_weights)
        hand = recorded.positions(arm)
        close = slice(aligned, withdrawn + 1)
        hold = slice(first, last + 1)
        error = float(np.linalg.norm(hand[close] - goals[close], axis=1).max())
        press_error = float(np.linalg.norm(hand[hold] - goals[hold], axis=1).max())
        face_error = float(np.linalg.norm(hand[close, 1:] - target_m[1:], axis=1).max())
        # 回撤时 X 可以先于参考退离。保留键面内对齐、按压停留误差和进退次序约束。
        beyond = hand[:, 0] >= target_m[0]
        forward = np.flatnonzero(~beyond[:-1] & beyond[1:])
        backward = np.flatnonzero(beyond[:-1] & ~beyond[1:])
        if (press_error > MAX_ERROR_M or face_error > MAX_ERROR_M
                or beyond[0] or beyond[-1] or len(forward) != 1 or len(backward) != 1
                or not aligned <= forward[0] < first <= last <= backward[0] < withdrawn):
            raise ValueError(f"右臂重算的停留误差 {1000*press_error:.1f} 毫米，"
                             f"键面内误差 {1000*face_error:.1f} 毫米，或未按顺序通过名义键面")
        if np.abs(np.diff(arm, axis=0)).max() > motor.step_limit + 1e-8:
            raise ValueError("右臂重算的轨迹角速度超出现场限值")

        # 在线控制与回放使用同一套足底高度、手端与胶囊外缘定义。
        heading = world_from_level(anchor_base)
        geometry = PressGeometry(recorded.model)
        planned_q = expected_q.copy()
        planned_q[:, RIGHT_ARM_JOINTS] = arm
        surface = np.array([geometry.measure(q, heading.T @ base)[1]
                            for q, base in zip(planned_q, expected_base, strict=True)])
        clearance = target_m[0] - surface
        before = float(clearance[:aligned + 1].min())
        after = float(clearance[withdrawn:].min())
        back = withdrawn + entry.clearance_hold
        height_error = float(np.max(np.abs(hand[lifted:back + 1, 2] - target_m[2])))
        if min(before, after) < APPROACH_CLEARANCE_M or height_error > MAX_ERROR_M:
            raise ValueError(f"抬手或收手时右臂净距 {1000 * min(before, after):.1f} 毫米，"
                             f"平移时手端高度误差 {1000 * height_error:.1f} 毫米")
        payload = {
            "staged_approach": {"steps": [lifted, aligned, first, withdrawn, back],
                                "target": np.asarray(target_m).copy(),
                                "anchor_yaw": float(np.arctan2(heading[1, 0], heading[0, 0])),
                                "lift_height": goals[:aligned + 1, 2].copy()},
            "position": arm,
            "blend": weights,
            "body": expected_q[:, BODY_JOINTS],
            "base": expected_base,
            "feedback": body_feedback(recorded, arm, weights),
        }
        info = {
            "body_motion_source": self.source,
            "lift_start_frame": start + 1,
            "lifted_frame": lifted + 1,
            "alignment_frame": aligned + 1,
            "withdrawn_frame": withdrawn + 1,
            "lower_after_frame": back + 1,
            "lift_clearance_mm": 1000 * before,
            "return_clearance_mm": 1000 * after,
            "horizontal_travel_height_error_mm": 1000 * height_error,
            "press_frames": [first + 1, last + 1],
            "max_waypoint_error_mm": 1000 * error,
            "max_press_error_mm": 1000 * press_error,
            "max_face_error_mm": 1000 * face_error,
            "target_xyz_m": target_m.tolist(),
            "press_extension_mm": 1000 * entry.press_offset[0],
        }
        return payload, info
