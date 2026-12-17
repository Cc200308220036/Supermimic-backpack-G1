from .press_profile import PressProfile
import numpy as np
import mujoco
from .a483_reach import (
    APPROACH_CLEARANCE_M,
    MAX_ERROR_M,
    RIGHT_ARM_JOINTS,
    MIDDLE_TCP_SITE,
)
from .control import smoothstep
from .observe_robot import NAMES


RIGHT_SHOULDER_ROLL = NAMES.index("right_shoulder_roll_joint")


class PushReaction:
    """利用关节反馈和固定双脚近似，重建手端在按键坐标系中的外力。"""

    def __init__(self, model):
        self.model = m = model
        self.data = mujoco.MjData(m)
        self.pos = np.array([m.joint(n).qposadr.item() for n in NAMES])
        self.vel = np.array([m.joint(n).dofadr.item() for n in NAMES])
        self.arm = self.vel[RIGHT_ARM_JOINTS]
        self.tcp = m.site(MIDDLE_TCP_SITE).id
        self.hand = m.geom("right_hand_collision").id
        self.feet = [m.site(f"{side}_foot").id for side in ("left", "right")]
        self.J = np.empty((3, m.nv))
        self.mass_acc = np.empty(m.nv)

    def hand_front_x(self, forward):
        """手部胶囊外缘与指尖中更靠前的一点相对双足中点沿按键前向的坐标，使用本周期的运动学结果。"""
        d = self.data
        center = d.geom_xpos[self.hand] - d.site_xpos[self.feet].mean(axis=0)
        axis = d.geom_xmat[self.hand].reshape(3, 3)[:, 2]
        radius, half_length = self.model.geom_size[self.hand, :2]
        front = forward @ center + radius + half_length * abs(forward @ axis)
        tip = d.site_xpos[self.tcp] - d.site_xpos[self.feet].mean(axis=0)
        return float(max(front, forward @ tip))

    def estimate(self, state, orientation, gyro, dt, previous_velocity, forward):
        m, d = self.model, self.data
        d.qpos[self.pos] = state[:, 0]
        mujoco.mju_mat2Quat(d.qpos[3:7], orientation.ravel())
        d.qvel[:3] = 0
        d.qvel[3:6] = gyro
        d.qvel[self.vel] = state[:, 1]
        mujoco.mj_fwdPosition(m, d)
        feet_velocity = np.zeros(3)
        for foot in self.feet:
            mujoco.mj_jacSite(m, d, self.J, None, foot)
            feet_velocity += self.J @ d.qvel
        d.qvel[:3] = -0.5 * feet_velocity
        mujoco.mj_fwdVelocity(m, d)
        acc = np.zeros(m.nv) if previous_velocity is None else (d.qvel - previous_velocity) / dt
        mujoco.mj_mulM(m, d, self.mass_acc, acc)
        residual = (
            state[RIGHT_ARM_JOINTS, 2]
            - (self.mass_acc + d.qfrc_bias - d.qfrc_passive)[self.arm]
        )
        mujoco.mj_jacSite(m, d, self.J, None, self.tcp)
        # 在中指指尖估算轴向反力，切向负荷同时参加估计。
        J = self.J[:, self.arm]
        force = np.linalg.solve(J @ J.T + 1.0e-6 * np.eye(3), J @ residual)
        return float(forward @ force), d.qvel.copy()


class ContactReturn(PressProfile):
    """反力触发后沿键面法向撤离，再接回 A484 落臂段。"""

    def __init__(self, profile, frames, motor, threshold, approach_ticks=4, *,
                 reference_arm, return_gravity=None, geometry=None, estimator=None, full_arm_gravity=False):
        super().__init__(profile, frames, motor, geometry=geometry)
        if self.course is None or self.lift_height is None:
            raise ValueError("反力记录需要中位直接抬手轨迹")
        self.threshold = threshold
        self.force_end = self.course[2]
        self.target_force_active = False
        self.estimator = estimator if estimator is not None else PushReaction(self.geometry.model)
        self.previous_velocity = None
        self.trigger_reason = None
        self.original_limit = self.arm_step_limit
        self.approach_ticks = approach_ticks
        self.at_step = None
        self.held_ticks = 0
        self.reference_arm = self._array(reference_arm, (frames, len(RIGHT_ARM_JOINTS)))
        self.return_gravity = return_gravity
        self.track_palm = full_arm_gravity and threshold is not None and return_gravity is not None
        self.nominal_arm = None
        self.approach_sample_seen = False
        self.released = False
        self.release_position = None
        self.release_attitude = None
        self.retreat_distance = None
        self.lowering_start = None
        self.trigger = None
        self.period = motor.step_limit / motor.target_speed
        self.last_command_ns = None
        self.command_velocity = np.zeros(len(RIGHT_ARM_JOINTS))
        self.command_gravity = None
        self.cancel_forward_velocity = False

    def force_trigger_enabled(self, hand_gap_m):
        return hand_gap_m is not None and hand_gap_m <= MAX_ERROR_M

    def force_reached(self, force):
        return self.target_force_active and force is not None and force >= self.threshold

    def take_sample(self, step, force, tick, *, hand_gap_m):
        _, align, press, withdraw, _ = self.course
        hold_end = max(self.force_end, withdraw - (press - align))
        self.target_force_active = (
            not self.released and self.threshold is not None and align < step <= self.force_end
            and self.force_trigger_enabled(hand_gap_m)
        )
        self.arm_step_limit = self.original_limit
        if not self.released and align <= step <= press:
            self.arm_step_limit = self.original_limit / self.approach_ticks
        if self.at_step != step:
            self.at_step = step
            self.held_ticks = 0
        self.held_ticks += 1
        if self.released or step < align or step > hold_end:
            return
        lost_feedback = force is None and self.threshold is not None
        reached = self.force_reached(force)
        if self.approach_sample_seen and (lost_feedback or reached):
            self.trigger_reason = "力矩反馈不足" if lost_feedback else "达到反力设定值"
            self.released = True
            self.cancel_forward_velocity = True
            self.arm_step_limit = self.original_limit
            self.trigger = (tick, step + 1, force)
        self.approach_sample_seen = True

    def arm_gains(self, step, standing_gains, press_gains):
        withdrawn, lowering = self.course[3:]
        if self.released and step > withdrawn:
            # 通过净距检查后再降低位置刚度，阻尼仍按原末段权重恢复。
            softness = smoothstep((step - withdrawn) / (lowering - withdrawn))
            press_gains = press_gains.copy()
            press_gains[:, 0] *= 1.0 - .15 * softness
        return super().arm_gains(step, standing_gains, press_gains)

    def support_for_return(self, step, q, base, support):
        if not self.released or self.return_gravity is None:
            return support
        withdrawn = self.course[3]
        fade = 1.0 - smoothstep((step - withdrawn) / (len(self.blend) - 1 - withdrawn))
        return fade * self.return_gravity(q, base)

    def arm_target(self, step, raw, q, base, previous):
        if not self.released:
            return super().arm_target(step, raw, q, base, previous)

        withdraw = self.course[3]
        arm = RIGHT_ARM_JOINTS
        if step > withdraw:
            if self.lowering_start is None:
                self.lowering_start = previous.copy()
            weight = smoothstep((step - withdraw) / (len(self.blend) - 1 - withdraw))
            native = raw[arm] + self.blend[step] * (self.reference_arm[step] - raw[arm])
            return self.lowering_start + weight * (native - self.lowering_start)

        geometry = self.geometry
        anchored_base = self.from_world @ base
        tip, front = geometry.measure(q, anchored_base)
        clearance = self.target[0] - front
        if self.release_position is None:
            self.release_position = tip
            self.release_attitude = geometry.wrist_attitude()
            self.retreat_distance = max(0., APPROACH_CLEARANCE_M + MAX_ERROR_M - clearance)
        goal = self.release_position.copy()
        goal[0] -= self.withdrawal_progress(step) * self.retreat_distance
        if step == withdraw and clearance < APPROACH_CLEARANCE_M:
            goal[0] = min(goal[0], tip[0] - (APPROACH_CLEARANCE_M + MAX_ERROR_M - clearance))
        commanded = q.copy()
        commanded[arm] = previous
        commanded_tip, _ = geometry.measure(commanded, anchored_base)
        # 水平撤离阶段只允许继续后撤，不因身体后摆把右臂反推向前。
        goal[0] = min(goal[0], commanded_tip[0])
        return previous + geometry.retreat_correction(commanded, anchored_base, goal, self.release_attitude)

    def withdrawal_progress(self, step):
        release_step = self.trigger[1] - 1
        span = self.course[3] - release_step
        return smoothstep((step - release_step) / max(1., .8 * span))

    def correct_push(self, q, base, command, previous, arm_request):
        requested, low, high = arm_request
        limit = self.arm_step_limit
        # 单独保留原指令的限速历史，避免把上拍的附加转角带入参考朝向。
        if self.nominal_arm is None:
            self.nominal_arm = previous.copy()
        nominal = np.clip(requested, self.nominal_arm - limit, self.nominal_arm + limit)
        self.nominal_arm = np.clip(nominal, low, high)
        self.nominal_arm[0] = command[0]
        lower = np.maximum(low[1:], previous[1:] - limit)
        upper = np.minimum(high[1:], previous[1:] + limit)
        self.geometry.correct_lateral(q, self.from_world @ base, self.target[1], requested,
                                      self.nominal_arm, command, lower, upper)

    def shape_right_arm(self, step, raw, previous, now_ns, support, *, q=None, base=None, arm_request=None):
        """衔接右臂目标和速度。在反力触发的这一拍撤销前推速度。"""
        arm = RIGHT_ARM_JOINTS
        _, aligned, pressed, withdrawn, lowering = self.course
        gravity = np.broadcast_to(support, raw.shape)[arm]
        if step <= aligned and not self.released:
            self.command_gravity = gravity.copy()
            return support, 0.0

        interval = self.period if self.last_command_ns is None else (now_ns - self.last_command_ns) / 1e9
        interval = min(max(interval, self.period / 2), self.period)
        self.last_command_ns = now_ns
        forward = step <= pressed and not self.released
        speed_limit = self.original_limit / self.period
        if forward:
            speed_limit /= self.approach_ticks
        velocity_step = speed_limit * interval / (self.approach_ticks * self.period)
        if self.cancel_forward_velocity:
            self.command_velocity.fill(0.)
            self.cancel_forward_velocity = False

        distance = raw[arm] - previous[arm]
        desired_velocity = np.clip(distance / interval, -speed_limit, speed_limit)
        next_velocity = np.clip(desired_velocity, self.command_velocity - velocity_step,
                                self.command_velocity + velocity_step)
        travel = np.clip(next_velocity * interval, np.minimum(distance, 0.), np.maximum(distance, 0.))
        travel = np.clip(travel, -speed_limit * interval, speed_limit * interval)
        if step > lowering:
            # 退到杆前净距后，七轴沿同一比例减速，连续衔接落臂和末帧站立。
            blend = smoothstep((step - lowering) / (lowering - withdrawn))
            travel_limit = (1.0 - 0.5 * blend) * speed_limit * interval
            largest_step = np.max(np.abs(travel))
            if largest_step > travel_limit:
                travel *= travel_limit / largest_step
        if forward:
            command = raw[arm]
            command[0] = previous[arm[0]] + travel[0]
            support = np.broadcast_to(support, raw.shape).copy()
            if self.track_palm:
                self.correct_push(q, base, command, previous[arm], arm_request)
                support[RIGHT_SHOULDER_ROLL] = self.return_gravity(q, base)[RIGHT_SHOULDER_ROLL]
            raw[arm] = command
            self.command_velocity = (command - previous[arm]) / interval
            self.command_velocity[0] = travel[0] / interval
            self.command_gravity = support[arm]
            return support, float(self.command_velocity[0])
        self.command_velocity = travel / interval
        raw[arm] = previous[arm] + travel

        if self.command_gravity is None:
            self.command_gravity = gravity.copy()
        blend = interval / (self.approach_ticks * self.period)
        self.command_gravity += blend * (gravity - self.command_gravity)
        support = np.broadcast_to(support, raw.shape).copy()
        support[arm] = self.command_gravity
        return support, 0.0

    def waiting_for(self, step, q, base):
        if self.released and self.course[1] <= step < self.course[3]:
            return None
        wait = super().waiting_for(step, q, base)
        if wait is not None:
            return wait
        if (
            not self.released
            and self.course[1] <= step < self.course[2]
            and self.held_ticks < self.approach_ticks
        ):
            return "放慢前推"
        return None
