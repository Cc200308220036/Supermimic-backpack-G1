"""在动作执行帧应用已经算好的中位右臂目标。"""

import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from .a483_reach import APPROACH_CLEARANCE_M, KINEMATICS, MAX_ERROR_M, MIDDLE_TCP_SITE, RIGHT_ARM_JOINTS
from .observe_robot import NAMES


LATERAL_GAIN = 2.0
BODY_JOINTS = np.array([i for i, name in enumerate(NAMES)
                       if name.startswith("waist_") or "_hip_" in name
                       or "_ankle_" in name or "_knee_" in name])


def press_step_limit(motor):
    period = motor.step_limit / motor.target_speed
    return period * min(motor.target_speed, .4 * motor.measured_speed_limit)


class PressGeometry:
    """相对双足中点和地面，测量手端以及右臂距杆面最近的外轮廓。"""

    @classmethod
    def load(cls):
        import mujoco

        return cls(mujoco.MjModel.from_xml_path(str(KINEMATICS)))

    def __init__(self, model):
        import mujoco

        self.model = model
        self.data = mujoco.MjData(model)
        self.qpos = [model.joint(name).qposadr.item() for name in NAMES]
        self.feet = [model.site(f"{side}_foot").id for side in ("left", "right")]
        self.soles = [i for i in range(model.ngeom) if "_foot" in model.geom(i).name]
        self.arm = [model.geom(f"right_{name}_collision").id
                    for name in ("shoulder_yaw", "elbow_yaw", "wrist", "hand")]
        self.tcp = model.site(MIDDLE_TCP_SITE).id
        self.arm_dofs = [model.joint(NAMES[j]).dofadr.item() for j in RIGHT_ARM_JOINTS]
        self.jacobian = np.empty((3, model.nv))
        self.rotation_jacobian = np.empty_like(self.jacobian)
        self.data.qpos[:3] = 0

    def _set_pose(self, q, base):
        import mujoco

        model, data = self.model, self.data
        data.qpos[self.qpos] = q
        mujoco.mju_mat2Quat(data.qpos[3:7], base.ravel())
        mujoco.mj_kinematics(model, data)

    def foot_origin(self, data):
        center = data.site_xpos[self.feet, :2].mean(axis=0)
        soles = self.soles
        floor = (data.geom_xpos[soles, 2] - self.model.geom_size[soles, 0]
                 - np.abs(data.geom_xmat[soles, 8]) * self.model.geom_size[soles, 1]).min()
        return np.r_[center, floor]

    def measure(self, q, base):
        self._set_pose(q, base)
        model, data = self.model, self.data
        origin = self.foot_origin(data)
        tip = data.site_xpos[self.tcp] - origin
        arm = self.arm
        front = (data.geom_xpos[arm, 0] + model.geom_size[arm, 0]
                 + np.abs(data.geom_xmat[arm, 2]) * model.geom_size[arm, 1]).max()
        return tip, float(max(front - origin[0], tip[0]))

    def contact_correction(self, q, base, height, press_fraction, *, lateral_target=None):
        import mujoco

        tip, _ = self.measure(q, base)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_jacSite(self.model, self.data, self.jacobian, None, self.tcp)
        arm_jacobian = self.jacobian[:, self.arm_dofs]
        # 键帽下方有杆，接触时在键面内的高度容差中向上预留一半。
        error = np.clip(height + .5 * MAX_ERROR_M * press_fraction - tip[2], -MAX_ERROR_M, MAX_ERROR_M)
        contact_offset = 0.0
        lateral_error = 0.0
        if lateral_target is not None:
            lateral_error = np.clip(lateral_target - tip[1], -MAX_ERROR_M, MAX_ERROR_M)
            # 直接抬手动作在接触时沿法向留半个位置容差，吸收手端的动态压入量。
            contact_offset += .5 * MAX_ERROR_M
        forward = -press_fraction * contact_offset
        normal = arm_jacobian @ arm_jacobian.T + .0004 * np.eye(3)
        return arm_jacobian.T @ np.linalg.solve(normal, [forward, LATERAL_GAIN * lateral_error, 2.0 * error])


    def wrist_attitude(self):
        return self.data.site_xmat[self.tcp].reshape(3, 3).copy()

    def correct_lateral(self, q, base, target_y, requested, nominal, command, low, high):
        """保持肩俯仰，在其余六轴内补偿同向横向余量并跟踪原指令的手掌朝向。"""
        import mujoco

        tip, _ = self.measure(q, base)
        lateral = LATERAL_GAIN * np.clip(target_y - tip[1], -MAX_ERROR_M, MAX_ERROR_M)
        pose = q.copy()
        pose[RIGHT_ARM_JOINTS] = nominal
        self._set_pose(pose, base)
        reference = self.wrist_attitude()
        # 双足与躯干相同，直接在锚定系内取两条指令的指尖位置差。
        pose[RIGHT_ARM_JOINTS] = requested
        self._set_pose(pose, base)
        goal_y = self.data.site_xpos[self.tcp, 1]
        pose[RIGHT_ARM_JOINTS] = command
        self._set_pose(pose, base)
        gap = goal_y - self.data.site_xpos[self.tcp, 1]
        dy = .25 * np.clip(gap, min(0., lateral), max(0., lateral))
        rotation = Rotation.from_matrix(reference @ self.wrist_attitude().T).as_rotvec()

        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_jacSite(self.model, self.data, self.jacobian, self.rotation_jacobian, self.tcp)
        dofs = self.arm_dofs[1:]
        length = .17  # 米/弧度
        matrix = np.vstack((self.jacobian[:, dofs], length * self.rotation_jacobian[:, dofs],
                            .02 * np.eye(len(dofs))))
        error = np.r_[0., dy, 0., length * rotation, np.zeros(len(dofs))]
        if np.any(low >= high):
            return
        bounds = (low - command[1:], high - command[1:])
        try:
            result = lsq_linear(matrix, error, bounds=bounds, method="bvls")
        except np.linalg.LinAlgError:
            # 保留已限幅的原指令。
            return
        if result.success and np.isfinite(result.x).all():
            command[1:] = np.clip(command[1:] + result.x, low, high)

    def retreat_correction(self, q, base, position, attitude):
        """以指尖位置为主，轻柔保持撤离时的手腕姿态。"""
        import mujoco

        tip, _ = self.measure(q, base)
        current = self.wrist_attitude()
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_jacSite(self.model, self.data, self.jacobian, self.rotation_jacobian, self.tcp)
        rotation_weight = .06
        jac = np.vstack((self.jacobian[:, self.arm_dofs],
                         rotation_weight * self.rotation_jacobian[:, self.arm_dofs]))
        rotation_error = .5 * np.cross(current.T, attitude.T).sum(axis=0)
        error = np.r_[np.clip(position - tip, -MAX_ERROR_M, MAX_ERROR_M),
                      rotation_weight * np.clip(rotation_error, -.1, .1)]
        return jac.T @ np.linalg.solve(jac @ jac.T + .0004 * np.eye(6), error)


class PressProfile:
    def __init__(self, payload, frames, motor, *, geometry=None):
        axes = len(RIGHT_ARM_JOINTS)
        body_axes = len(BODY_JOINTS)
        self.position = self._array(payload["position"], (frames, axes))
        self.blend = self._array(payload["blend"], (frames,))
        self.body = self._array(payload["body"], (frames, body_axes))
        self.base = self._array(payload["base"], (frames, 3, 3))
        self.feedback = self._array(payload["feedback"], (frames, axes, body_axes + 3))
        lower, upper = motor.lower[RIGHT_ARM_JOINTS], motor.upper[RIGHT_ARM_JOINTS]
        if ((self.position < lower).any() or (self.position > upper).any()
                or (np.abs(np.diff(self.position, axis=0)) > motor.step_limit + 1e-8).any()
                or self.blend[0] != 0.0 or self.blend[-1] != 0.0
                or (self.blend < 0.0).any() or (self.blend > 1.0).any()):
            raise ValueError("右臂按压轨迹超出位置、速度或首尾范围")

        course = payload.get("staged_approach")
        self.course = None
        if course is not None:
            steps = np.asarray(course["steps"])
            if (steps.shape != (5,) or not np.issubdtype(steps.dtype, np.integer)
                    or not 0 < steps[0] <= steps[1] < steps[2] < steps[3] < steps[4] < frames
                    or not np.all(self.blend[steps[0]:steps[3] + 1] == 1)):
                raise ValueError("中位按键各阶段的帧序或接管权重异常")
            self.course = tuple(steps)
            self.lift_height = None
            if "lift_height" in course:
                self.lift_height = self._array(course["lift_height"], (steps[1] + 1,))
            self.arm_step_limit = press_step_limit(motor)
            self.target = self._array(course["target"], (3,))
            self.anchor_yaw = float(course["anchor_yaw"])
            if not np.isfinite(self.anchor_yaw):
                raise ValueError("按键锚点朝向无效")
            c, s = np.cos(self.anchor_yaw), np.sin(self.anchor_yaw)
            self.from_world = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
            self.geometry = geometry if geometry is not None else PressGeometry.load()

    def waiting_for(self, step, q, base):
        if self.course is None:
            return None
        lifted, aligned, pressed, withdrawn, back = self.course
        if not (lifted <= step < pressed or step in (withdrawn, back)):
            return None
        tip, front = self.geometry.measure(q, self.from_world @ base)
        clearance = self.target[0] - front
        if not np.isfinite(tip).all() or not np.isfinite(clearance):
            raise ValueError("按键动作的手端反馈无效")
        if (step <= aligned or step >= withdrawn) and clearance < APPROACH_CLEARANCE_M:
            return "等待右臂退至杆前预留空间"
        if step < aligned and abs(tip[2] - self.target[2]) > MAX_ERROR_M:
            return "等待手端抬到键帽高度"
        if aligned <= step < pressed and np.linalg.norm(tip[1:] - self.target[1:]) > MAX_ERROR_M:
            return "等待手端对准键帽中心"
        return None

    @staticmethod
    def _array(values, shape):
        result = np.array(values, dtype=float, copy=True)
        if result.shape != shape or not np.isfinite(result).all():
            raise ValueError("右臂按压轨迹的数组形状或数值异常")
        result.setflags(write=False)
        return result

    def arm_gains(self, step, standing_gains, press_gains):
        return standing_gains + self.blend[step] * (press_gains - standing_gains)

    def arm_target(self, step, raw, q, base, previous):
        weight = self.blend[step]
        error_rotation = self.base[step].T @ base
        deviation = np.empty(len(BODY_JOINTS) + 3)
        deviation[:-3] = q[BODY_JOINTS] - self.body[step]
        deviation[-3:] = (
            error_rotation[2, 1] - error_rotation[1, 2],
            error_rotation[0, 2] - error_rotation[2, 0],
            error_rotation[1, 0] - error_rotation[0, 1],
        )
        deviation[-3:] *= .5
        # 先根据躯干姿态修正右臂参考角。
        correction = self.feedback[step] @ deviation
        arm = RIGHT_ARM_JOINTS
        target = raw[arm] + weight * (self.position[step] + correction - raw[arm])
        if self.course is not None:
            lifted, aligned, pressed, withdrawn, back = self.course
            if self.lift_height is not None and step < aligned:
                offset = self.geometry.contact_correction(q, self.from_world @ base, self.lift_height[step], 0.)
                target += weight * offset
            elif lifted <= step <= back:
                # 一段抬手在同一帧到高并对准。旧动作仍按两帧间距渐入。
                approach = 1. if lifted == aligned else (step - lifted) / (aligned - lifted)
                fade = min(1., approach, (back - step) / (back - withdrawn))
                ramp = pressed - aligned
                fraction = np.clip(min((step - aligned) / ramp, (withdrawn - step) / ramp), 0., 1.)
                offset = self.geometry.contact_correction(
                    q, self.from_world @ base, self.target[2], fraction,
                    lateral_target=self.target[1] if self.lift_height is not None else None,
                )
                target += fade * offset
        return target

    def apply(self, step, raw, q, dq, base, gains, motor):
        if not self.blend[step]:
            return
        arm = RIGHT_ARM_JOINTS
        previous = motor.previous[arm]
        requested = self.arm_target(step, raw, q, base, previous)
        target = requested
        if self.course is not None:
            # 同时约束位置环和前馈接收的目标。
            target = np.clip(target, previous - self.arm_step_limit, previous + self.arm_step_limit)
        kp, kd = gains[arm].T
        ff_limit = motor.torque_limit[arm]
        est_limit = getattr(motor, "estimated_torque_limit", ff_limit)[arm]
        position_torque = ff_limit + np.maximum(0.0, est_limit - motor.torque_reserve_nm[arm])
        velocity_torque = kd * dq[arm]
        low = q[arm] + (velocity_torque - position_torque) / kp
        high = q[arm] + (velocity_torque + position_torque) / kp
        low = np.maximum.reduce((low, motor.lower[arm], q[arm] - motor.tracking_error))
        high = np.minimum.reduce((high, motor.upper[arm], q[arm] + motor.tracking_error))
        raw[arm] = np.clip(target, low, high)
        return requested, low, high
