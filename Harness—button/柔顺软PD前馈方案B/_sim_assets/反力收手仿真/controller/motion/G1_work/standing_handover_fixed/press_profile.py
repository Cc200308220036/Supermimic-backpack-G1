"""在动作执行帧应用已经算好的中位右臂目标。"""

import numpy as np

from .a483_reach import APPROACH_CLEARANCE_M, KINEMATICS, MAX_ERROR_M, RIGHT_ARM_JOINTS, right_hand_endpoint
from .observe_robot import NAMES


BODY_JOINTS = np.array([i for i, name in enumerate(NAMES)
                       if name.startswith("waist_") or "_hip_" in name
                       or "_ankle_" in name or "_knee_" in name])


def press_step_limit(motor):
    period = motor.step_limit / motor.target_speed
    return period * min(motor.target_speed, .4 * motor.measured_speed_limit)


class PressGeometry:
    """相对双足中点和地面，测量手端以及右臂距杆面最近的外轮廓。"""

    def __init__(self, model):
        import mujoco

        self.model = model
        self.data = mujoco.MjData(model)
        self.qpos = [model.joint(name).qposadr.item() for name in NAMES]
        self.feet = [model.site(f"{side}_foot").id for side in ("left", "right")]
        self.soles = [i for i in range(model.ngeom) if "_foot" in model.geom(i).name]
        self.arm = [model.geom(f"right_{name}_collision").id
                    for name in ("shoulder_yaw", "elbow_yaw", "wrist", "hand")]
        self.hand = self.arm[-1]
        self.arm_dofs = [model.joint(NAMES[j]).dofadr.item() for j in RIGHT_ARM_JOINTS]
        self.jacobian = np.empty((3, model.nv))
        self.data.qpos[:3] = 0

    def measure(self, q, base):
        import mujoco

        model, data = self.model, self.data
        data.qpos[self.qpos] = q
        mujoco.mju_mat2Quat(data.qpos[3:7], base.ravel())
        mujoco.mj_kinematics(model, data)
        center = data.site_xpos[self.feet, :2].mean(axis=0)
        soles = self.soles
        floor = (data.geom_xpos[soles, 2] - model.geom_size[soles, 0]
                 - np.abs(data.geom_xmat[soles, 8]) * model.geom_size[soles, 1]).min()
        tip = right_hand_endpoint(model, data, self.hand) - np.r_[center, floor]
        arm = self.arm
        front = (data.geom_xpos[arm, 0] + model.geom_size[arm, 0]
                 + np.abs(data.geom_xmat[arm, 2]) * model.geom_size[arm, 1]).max()
        return tip, float(front - center[0])

    def contact_correction(self, q, base, height, press_fraction, *, lateral_target=None):
        import mujoco

        tip, _ = self.measure(q, base)
        point = right_hand_endpoint(self.model, self.data, self.hand)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_jac(self.model, self.data, self.jacobian, None, point, self.model.geom_bodyid[self.hand])
        arm_jacobian = self.jacobian[:, self.arm_dofs]
        # 键帽下方有杆，接触时在键面内的高度容差中向上预留一半。
        error = np.clip(height + .5 * MAX_ERROR_M * press_fraction - tip[2], -MAX_ERROR_M, MAX_ERROR_M)
        # 规划记录的是手部胶囊轴端。接近键帽时，逐渐换算到轴端前方的实际接触表面。
        contact_offset = self.model.geom_size[self.hand, 0]
        lateral_error = 0.0
        if lateral_target is not None:
            lateral_error = np.clip(lateral_target - tip[1], -MAX_ERROR_M, MAX_ERROR_M)
            # 直接抬手动作在接触时沿法向留半个位置容差，吸收手端的动态压入量。
            contact_offset += .5 * MAX_ERROR_M
        forward = -press_fraction * contact_offset
        normal = arm_jacobian @ arm_jacobian.T + .0004 * np.eye(3)
        return arm_jacobian.T @ np.linalg.solve(normal, [forward, 2.0 * lateral_error, 2.0 * error])


class PressProfile:
    def __init__(self, payload, frames, motor):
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
            import mujoco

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
            self.geometry = PressGeometry(mujoco.MjModel.from_xml_path(str(KINEMATICS)))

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

    def apply(self, step, raw, q, dq, base, gains, motor):
        weight = self.blend[step]
        if not weight:
            return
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
            # 同时约束位置环和前馈计算收到的请求，给实测速率留出跟随余量。
            retract_q = getattr(self, "retract_q", None)
            if retract_q is not None:
                target = retract_q
            previous = motor.previous[arm]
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
