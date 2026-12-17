"""前推期间在 SuperMimic 输入端持续修正中位 A484 的右臂参考。"""

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from .press_kinematics import RecordedArm, make_waypoints
from .reference_retreat import ReferenceRetreat, WITHDRAWAL_S
from standing_handover_fixed.a483_reach import APPROACH_CLEARANCE_M, RIGHT_ARM_JOINTS as ARM
from standing_handover_fixed.control import smoothstep
from standing_handover_fixed.observe_robot import NAMES
from standing_handover_fixed.press_force import ContactReturn
from standing_handover_fixed.press_profile import PressGeometry

ALIGN_TOLERANCE = .010
START_ALIGN_TOLERANCE = .016
LIFT_TRACK_TOLERANCE = .006
ALIGN_TICKS = 5
ALIGN_TIMEOUT = 8.
LIFT_ALIGN_S = 1.50
LIFT_HEIGHT_ALIGN_S = 1.05
LIFT_ALIGN_RAMP_S = .32
RAMP_TIME = .55
APPROACH_REFERENCE_S = 1.10
SLOW_DISTANCE_M = .180
FINE_DISTANCE_M = .065
REALIGN_DISTANCE_M = .025
REALIGN_ERROR_M = .025
RESUME_ERROR_M = .016
PRESS_HOLD_S = 1.10
FINE_RATE = .18
PUSH_TIMEOUT_S = 6.
CONTACT_HOLD_S = 3.5
CONTACT_FORCE_N = 1.2
CONTACT_TICKS = 3
FORCE_CONFIRM_TICKS = 2
FORCE_SPIKE_OVERRIDE_N = 25.0
CONTACT_FORCE_RATE_N_S = 8.
CONTACT_PUSH_RATE_M_S = .012
CONTACT_TRAVEL_M = .020
CONTACT_TARGET_TRAVEL_M = .030
N = len(NAMES)
DQ_ARM = N + ARM
WRIST_ROLL_SPEED_RAD_S = 2.2
LOWERING_RESPONSE_S = .12
WRIST_ROLL = NAMES.index("right_wrist_roll_joint")


def plan_reference(entry, clip, package, anchor_base, press, kinematics_path):
    """在原全身姿态上重算右臂，离线准备每帧的键面雅可比。"""
    original = clip.original_joints
    orientation = clip.heading_for(anchor_base) @ clip.orientations
    kin = RecordedArm(original[:, :N], orientation, anchor_base, kinematics_path=kinematics_path)
    target = press["staged_approach"]["target"]
    goals, weights, span = make_waypoints(target, kin.positions(original[:, ARM]), entry)
    _, _, align, first, last, withdraw, _ = span
    limits = np.broadcast_to(package.soft_limits[ARM], (len(original), len(ARM), 2))
    angles = kin.solve(press["position"], original[:, ARM], goals, weights, limits,
                       package.motor.step_limit, span, lift_step=min(.04, package.motor.step_limit))
    tip = kin.positions(angles)
    face_error = np.linalg.norm(tip[align:withdraw+1, 1:] - target[1:], axis=1)
    press_error = np.linalg.norm(tip[first:last+1] - goals[first:last+1], axis=1)
    if max(face_error.max(), press_error.max()) > ALIGN_TOLERANCE:
        raise ValueError("SuperMimic 右臂参考的指尖规划误差超过 10 毫米")

    lift_start = max(0, align - round(LIFT_ALIGN_S / package.dt))
    lift_ramp = LIFT_ALIGN_RAMP_S / package.dt
    matrices = np.zeros((len(original), len(ARM), 3))
    for frame in range(lift_start, withdraw):
        kin.data.qpos[:] = kin.poses[frame]
        point = kin.hand_at(angles[frame])
        mujoco.mj_comPos(kin.model, kin.data)
        mujoco.mj_jac(kin.model, kin.data, kin.jacobian, None, point, kin.body)
        jacobian = kin.jacobian[:, kin.dofs]
        fade = smoothstep((frame - lift_start) / lift_ramp)
        fade *= 1. - smoothstep((frame - last) / (withdraw - last))
        matrices[frame] = fade * jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + .015**2 * np.eye(3), np.eye(3),
        )
    joints = original.copy()
    joints[:, ARM] = angles
    joints[:, DQ_ARM] = np.gradient(angles, package.dt, axis=0)
    joints[np.ix_([0, len(joints) - 1], DQ_ARM)] = 0.
    press["reference_push"] = {"alignment_goal": goals[align], "maps": matrices, "last_press": last,
                               "alignment_pose": kin.poses[align], "press_x": float(tip[first, 0]),
                               "lift_start": lift_start, "lift_tip": tip[:align+1]}
    return joints


class ReferencePush(ContactReturn):
    """在抬手与前推阶段修正指尖，达到反力后同步撤离全身参考。"""

    def __init__(self, profile, frames, motor, threshold, *, joints, package, **options):
        super().__init__(profile, frames, motor, threshold, **options)
        data = profile["reference_push"]
        self.align, self.first, self.withdraw = self.course[1:4]
        self.last = int(data["last_press"])
        if not self.first <= self.last < self.withdraw or threshold is None:
            raise ValueError("渐进前推需要有效的按压帧和反力设定")
        self.joints = self._array(joints, (frames, 2 * N))
        self.maps = self._array(data["maps"], (frames, len(ARM), 3))
        self.press_x = float(data["press_x"])
        self.lift_start = int(data["lift_start"])
        self.lift_height_start = max(self.lift_start, self.align - round(LIFT_HEIGHT_ALIGN_S / package.dt))
        self.lift_tip = self._array(data["lift_tip"], (self.align + 1, 3))
        self.alignment_goal = self._array(data["alignment_goal"], (3,))
        self.alignment_pose = self._array(data["alignment_pose"], (self.geometry.model.nq,))
        self.limits = package.soft_limits[ARM]
        self.retreat = None
        self.lowering_velocity = None
        self.motor = motor
        self.previous_error = None
        self.error_velocity = np.zeros(2)
        self.previous_tip_x = None
        self.forward_velocity = 0.
        self.alignment = PressGeometry(self.geometry.model)
        self.alignment_arm = np.array(self.geometry.qpos)[ARM]
        self.force_end = self.last
        self.arm_goal = self.joints[self.align, ARM].copy()
        self.dt = package.dt
        self.withdrawal_cycles = round(WITHDRAWAL_S / self.dt)
        self.withdrawal_tick = 0
        self.approach_rate = min(1., (self.first - self.align) * self.dt / APPROACH_REFERENCE_S)
        self.bias = np.zeros(2)
        self.standoff_shift = 0.
        self.filtered = None
        self.steady = self.align_ticks = self.push_ticks = 0
        self.cursor = 0.
        self.rate = 0.
        self.open = False
        self.clip = None
        self.slerp = None
        self.release_offset = np.zeros(len(ARM))
        self.error = None
        self.clearance = None
        self.body_offset_at_release = None
        self.body_correction = np.zeros(2)
        self.realigning = False
        self.realign_ticks = 0
        self.pause_ticks = self.press_hold_ticks = 0
        self.press_bias = 0.
        self.contact_ticks = self.load_ticks = 0
        self.force_confirm_ticks = 0
        self.loading = False
        self.contact_x = None
        self.contact_yz = None
        self.contact_advance = 0.
        self.previous_contact_x = None
        self.contact_velocity_x = 0.
        self.load_force = 0.
        self.force_trim = 0.
        self.filtered_force = 0.
        self.approach_torque = np.zeros(len(ARM))

    def abort(self, step, reason):
        self.trigger_reason = reason
        self.released = self.cancel_forward_velocity = True
        self.arm_step_limit = self.original_limit
        self.trigger = (None, step + 1, None)
        self.target_force_active = False

    def force_trigger_enabled(self, hand_gap_m):
        return self.loading

    def force_reached(self, force):
        if not self.target_force_active or force is None:
            self.force_confirm_ticks = 0
            return False
        if force >= max(2.5 * self.threshold, FORCE_SPIKE_OVERRIDE_N):
            return True
        self.force_confirm_ticks = self.force_confirm_ticks + 1 if force >= self.threshold else 0
        return self.force_confirm_ticks >= FORCE_CONFIRM_TICKS or self.filtered_force >= self.threshold

    def take_sample(self, step, force, tick, *, hand_gap_m):
        if force is not None and np.isfinite(force):
            self.filtered_force += .24 * (force - self.filtered_force)
        else:
            force = None
        if self.open and not self.released and not self.loading and self.align < step <= self.last:
            # 在近键区用连续反力确认接触，随后由力值决定收手。
            contact = (hand_gap_m is not None and hand_gap_m <= REALIGN_DISTANCE_M
                       and force is not None and force >= CONTACT_FORCE_N)
            self.contact_ticks = self.contact_ticks + 1 if contact else 0
            if self.contact_ticks >= CONTACT_TICKS:
                self.loading = True
                self.rate = 0.
        super().take_sample(step, force, tick, hand_gap_m=hand_gap_m)

    def withdrawal_progress(self, step):
        return smoothstep(self.withdrawal_tick / (.8 * self.withdrawal_cycles))

    def waiting_for(self, step, q, base):
        if self.released:
            # 等待实际退出杆前净距后，才能进入落臂段。
            tip, front = self.geometry.measure(q, self.from_world @ base)
            self.error = tip - self.target
            self.clearance = float(self.target[0] - front)
            if step <= self.withdraw:
                self.withdrawal_tick = min(self.withdrawal_tick + 1, self.withdrawal_cycles)
                start = self.trigger[1] - 1
                if (self.withdrawal_tick < self.withdrawal_cycles
                        and (step + 1 - start) * self.withdrawal_cycles
                        > self.withdrawal_tick * (self.withdraw - start)):
                    return "平滑撤离"
            return super().waiting_for(step, q, base)
        if step < self.lift_start:
            self.cursor = step + 1
            return None
        tip, front = self.geometry.measure(q, self.from_world @ base)
        self.error = error = tip - self.target
        clearance = self.clearance = float(self.target[0] - front)
        if not np.isfinite(error).all() or not np.isfinite(clearance):
            self.abort(step, "指尖位置反馈异常")
            return None
        if step == self.last and not self.loading:
            self.press_hold_ticks += 1
            if self.press_hold_ticks > round(PRESS_HOLD_S / self.dt):
                self.abort(step, "按压段结束未达到目标反力")
                return None
        # 抬手末段以同一帧的抬手路径为准，仅修正键面内的跟踪误差。
        lateral = (tip - self.lift_tip[step])[1:] if step < self.align else error[1:]
        if self.previous_error is not None:
            self.error_velocity = .72 * self.error_velocity + .28 * ((lateral - self.previous_error) / self.dt)
        self.previous_error = lateral.copy()
        self.filtered = lateral.copy() if self.filtered is None else .83 * self.filtered + .17 * lateral
        if self.previous_tip_x is not None:
            self.forward_velocity = .70 * self.forward_velocity + .30 * ((tip[0] - self.previous_tip_x) / self.dt)
        self.previous_tip_x = tip[0]
        face_error = np.linalg.norm(lateral)
        if step < self.align:
            # 为抬手和腕部转动提前留出净距，避免键面内修正带来前冲。
            room = APPROACH_CLEARANCE_M + .025 - clearance
            self.shift_standoff(float(np.clip(3. * room, 0., .045)))
            # 横向先开始补偿，抬升中段继续跟随原高度曲线。
            adjust_height = step >= self.lift_height_start and face_error > ALIGN_TOLERANCE
            if (abs(lateral[0]) > LIFT_TRACK_TOLERANCE or adjust_height) and clearance >= APPROACH_CLEARANCE_M + .005:
                self.correct_bias(adjust_height=adjust_height)
            self.fit_alignment()
            self.cursor = step + 1
            return None
        if not self.open:
            # 远离键面时允许带小量横向和高度误差起推，接近中继续修正。
            aligned = (face_error <= START_ALIGN_TOLERANCE and -.260 <= error[0] <= -.080
                       and clearance >= APPROACH_CLEARANCE_M)
            self.steady = self.steady + 1 if aligned else 0
            if self.steady >= ALIGN_TICKS:
                self.open = True
                corrected = self.joints[self.align, ARM] + self.maps[self.align, :, 1:] @ self.bias
                self.release_offset = self.arm_goal - corrected
                self.body_offset_at_release = self.body_offset(q, base, float(self.align))
                return "渐进放开前推参考"
            if self.align_ticks >= round(ALIGN_TIMEOUT / self.dt):
                self.abort(step, "指尖对准超时")
                return None
            self.align_ticks += 1
            if face_error > ALIGN_TOLERANCE:
                self.correct_bias()
            if clearance < APPROACH_CLEARANCE_M + .005:
                self.shift_standoff(float(np.clip(APPROACH_CLEARANCE_M + .005 - clearance, 0., .045)))
            self.fit_alignment()
            return "指尖对准"
        if face_error > LIFT_TRACK_TOLERANCE:
            self.correct_bias()
        offset = self.body_offset(q, base, self.cursor)
        bias = np.clip(self.body_offset_at_release - offset, -.055, .055)
        self.body_correction += np.clip(.22 * (bias - self.body_correction), -.003, .003)
        self.push_ticks += 1
        if not self.loading and self.push_ticks > round(PUSH_TIMEOUT_S / self.dt):
            self.abort(step, "前推对准或到力超时")
            return None

        if self.loading:
            if self.contact_x is None:
                self.contact_x = self.previous_contact_x = tip[0]
                self.contact_yz = tip[1:].copy()
                self.load_force = float(np.clip(self.filtered_force, 0., self.threshold))
            self.load_ticks += 1
            if tip[0] - self.contact_x > CONTACT_TRAVEL_M:
                self.abort(step, "接触后达到允许的指尖行程")
                return "平滑撤离"
            if self.load_ticks >= round(CONTACT_HOLD_S / self.dt):
                self.abort(step, "接触后逐步加力未达到反力设定值")
                return "平滑撤离"
            measured_speed = (tip[0] - self.previous_contact_x) / self.dt
            self.contact_velocity_x = .68 * self.contact_velocity_x + .32 * measured_speed
            self.previous_contact_x = tip[0]
            self.load_force = min(self.threshold, self.load_force + CONTACT_FORCE_RATE_N_S * self.dt)
            deficit = self.load_force - self.filtered_force
            # 接触确认后沿键面法向匀速补进，到目标反力时立即撤离。
            self.contact_advance = min(
                CONTACT_TARGET_TRAVEL_M, self.contact_advance + CONTACT_PUSH_RATE_M_S * self.dt,
            )
            self.force_trim = float(np.clip(self.force_trim + 6. * deficit * self.dt, 0., 8.))
            return "接触后低速补进，逐步加力"

        if clearance <= REALIGN_DISTANCE_M and face_error > REALIGN_ERROR_M:
            self.realigning = True
            self.realign_ticks = 0
        if self.realigning:
            self.realign_ticks = self.realign_ticks + 1 if face_error <= RESUME_ERROR_M else 0
            if self.realign_ticks < ALIGN_TICKS:
                self.rate = 0.
                self.pause_ticks += 1
                return "前推暂停，重新对准指尖"
            self.realigning = False

        if self.cursor >= self.first:
            deficit = self.press_x - tip[0]
            increment = np.clip(1.4 * deficit, -.022, .022) * self.dt
            self.press_bias = float(np.clip(self.press_bias + increment, 0., .035))
        if step == self.last:
            self.rate = 0.
            return "保持低速按压，等待反力"
        ramp = self.approach_rate * smoothstep(self.push_ticks * self.dt / RAMP_TIME)
        clearance_scale = (clearance - FINE_DISTANCE_M) / (SLOW_DISTANCE_M - FINE_DISTANCE_M)
        nearby_rate = FINE_RATE + (1. - FINE_RATE) * smoothstep(clearance_scale)
        # 键面越近、横向与高度合成误差越大，前推比例越小。
        near = 1. - smoothstep((clearance - REALIGN_DISTANCE_M) / (SLOW_DISTANCE_M - REALIGN_DISTANCE_M))
        off_axis = smoothstep((face_error - ALIGN_TOLERANCE) / (REALIGN_ERROR_M - ALIGN_TOLERANCE))
        target_rate = float(min(ramp, nearby_rate) * (1. - .74 * near * off_axis))
        self.rate += float(np.clip(target_rate - self.rate, -self.dt / .16, self.dt / .32))
        self.cursor = min(self.cursor + self.rate, self.last)
        return None if self.cursor + 1e-9 >= step + 1 else "按指尖偏差连续减速"

    def body_offset(self, q, base, cursor):
        """固定同一组右臂角，测量躯干与双足偏离参考引起的指尖横向及高度变化。"""
        frame = int(cursor)
        frac = cursor - frame
        reference = (1. - frac) * self.joints[frame, :N] + frac * self.joints[frame + 1, :N]
        if self.slerp is None:
            rotation = self.clip.aligned[frame]
        else:
            rotation = self.slerp(cursor).as_matrix()
        nominal_tip, _ = self.geometry.measure(reference, self.from_world @ rotation)
        measured = q.copy()
        measured[ARM] = reference[ARM]
        measured_tip, _ = self.geometry.measure(measured, self.from_world @ base)
        return measured_tip[1:] - nominal_tip[1:]

    def shift_standoff(self, retreat):
        self.standoff_shift = max(-.035, self.standoff_shift - retreat * self.dt)

    def correct_bias(self, *, adjust_height=True):
        # 抬手就补偿跟踪偏差，前推时继续收敛剩余的键面内误差。
        gain, speed = (1.4, .060) if self.open else (1.8, .075)
        increment = np.clip(-gain * self.filtered, -speed, speed) * self.dt
        if not adjust_height:
            increment[1] = 0.
        self.bias = np.clip(self.bias + increment, -.075, .075)

    def fit_alignment(self):
        geometry = self.alignment
        model, data = geometry.model, geometry.data
        data.qpos[:] = self.alignment_pose
        low = np.maximum(self.limits[:, 0], self.arm_goal - .025)
        high = np.minimum(self.limits[:, 1], self.arm_goal + .025)
        goal = self.alignment_goal + np.r_[self.standoff_shift, self.bias]
        nominal = self.joints[self.align, ARM]
        weight = .004

        def fingertip(angles):
            data.qpos[self.alignment_arm] = angles
            mujoco.mj_kinematics(model, data)
            return data.site_xpos[geometry.tcp]

        def residual(angles):
            return np.r_[fingertip(angles) - goal, weight * (angles - nominal)]

        def jacobian(angles):
            fingertip(angles)
            mujoco.mj_comPos(model, data)
            mujoco.mj_jacSite(model, data, geometry.jacobian, None, geometry.tcp)
            return np.vstack((geometry.jacobian[:, geometry.arm_dofs], weight * np.eye(len(ARM))))

        self.arm_goal = least_squares(residual, self.arm_goal, jac=jacobian, bounds=(low, high),
                                      max_nfev=12, ftol=2e-6, xtol=2e-6, gtol=1e-8).x

    def reference_metrics(self):
        stage = "撤离" if self.released else "前推" if self.open else "抬手对准"
        return {
            "reference_push_stage": stage,
            "reference_push_return_reason": self.trigger_reason,
            "reference_push_frame": float(self.cursor + 1),
            "reference_push_rate": self.rate,
            "reference_push_pause_ticks": self.pause_ticks,
            "body_correction_yz_mm": (1000. * self.body_correction).tolist(),
            "press_tracking_bias_mm": 1000. * self.press_bias,
            "reference_push_loading": self.loading,
            "contact_hold_x_m": self.contact_x,
            "contact_advance_mm": 1000. * self.contact_advance,
            "withdrawal_tick": self.withdrawal_tick,
            "loading_force_ref_n": self.load_force,
            "loading_force_feedback_n": self.filtered_force,
            "fingertip_xyz_error_mm": None if self.error is None else (1000 * self.error).tolist(),
            "arm_clearance_mm": None if self.clearance is None else 1000 * self.clearance,
        }

    def reference_input(self, clip, step, q, base):
        self.clip = clip
        if self.open and self.slerp is None:
            self.slerp = Slerp(np.arange(len(self.joints)), Rotation.from_matrix(clip.aligned))
        if self.released:
            if self.retreat is None:
                self.retreat = ReferenceRetreat(self, clip, q, base)
            return self.retreat if step < self.retreat.end else None
        return self

    def adjusted_arm(self, frames):
        fade = 1. - smoothstep((frames - self.align) / (self.first - self.align))
        arm = self.joints[frames][:, ARM] + self.maps[frames] @ np.r_[self.press_bias, self.bias + self.body_correction]
        return np.clip(arm + fade[:, None] * self.release_offset, *self.limits.T)

    def shape_approach(self, raw, q, base):
        if self.contact_x is not None:
            # 保持全身参考进度，单独沿键面法向补进手端。
            commanded = q.copy()
            previous_arm = q[ARM] if self.load_ticks == 1 else self.motor.previous[ARM]
            commanded[ARM] = previous_arm
            geo = self.geometry
            tip, _ = geo.measure(commanded, self.from_world @ base)
            mujoco.mj_comPos(geo.model, geo.data)
            mujoco.mj_jacSite(geo.model, geo.data, geo.jacobian, None, geo.tcp)
            jacobian = geo.jacobian[:, geo.arm_dofs]
            center = smoothstep(self.load_ticks * self.dt / .65)
            goal_yz = self.contact_yz + center * (self.target[1:] - self.contact_yz)
            goal = np.r_[self.contact_x + self.contact_advance, goal_yz]
            correction = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + .025**2 * np.eye(3), goal - tip,
            )
            raw[ARM] = np.clip(previous_arm + np.clip(correction, -.02, .02), *self.limits.T)
        if self.open:
            previous = self.motor.previous[WRIST_ROLL]
            increment = WRIST_ROLL_SPEED_RAD_S * self.dt
            raw[WRIST_ROLL] = np.clip(raw[WRIST_ROLL], previous - increment, previous + increment)

    def approach_support(self, q, base):
        support = np.zeros(N)
        if self.error is None or self.released:
            return support
        geo = self.geometry
        geo.measure(q, self.from_world @ base)
        mujoco.mj_comPos(geo.model, geo.data)
        mujoco.mj_jacSite(geo.model, geo.data, geo.jacobian, None, geo.tcp)
        engagement = (float(smoothstep((.130 + self.error[0]) / .095)) if self.open
                      else .22 * smoothstep(self.align_ticks * self.dt / .25))
        force = engagement * np.clip(-125. * self.error[1:] - 5. * self.error_velocity, -6., 6.)
        effort = geo.jacobian[1:, geo.arm_dofs].T @ force
        if self.loading:
            deficit = self.load_force - self.filtered_force
            request = self.load_force + .65 * deficit + self.force_trim - 60. * self.contact_velocity_x
            effort += geo.jacobian[0, geo.arm_dofs] * np.clip(request, 0., 23.)
            self.approach_torque = np.clip(effort, -5., 5.)
            support[ARM] = self.approach_torque
            return support
        if self.open:
            # 参考减速之外，按实测指尖前移速度补充法向阻尼。
            scale = smoothstep((self.clearance - FINE_DISTANCE_M) / (SLOW_DISTANCE_M - FINE_DISTANCE_M))
            speed = .10 + .18 * scale
            brake = np.clip(40. * (self.forward_velocity - speed), 0., 7.)
            effort -= geo.jacobian[0, geo.arm_dofs] * brake
        if (self.open and not self.realigning and self.cursor >= self.first
                and self.clearance <= .018 and np.linalg.norm(self.error[1:]) <= ALIGN_TOLERANCE):
            # 接近阶段结束后，补偿原定按压深度内的前向跟踪欠量。
            contact_progress = smoothstep((self.cursor - self.first) / 8.)
            deficit = self.press_x - (self.target[0] + self.error[0])
            axial = contact_progress * np.clip(420. * deficit, 0., 6.)
            effort += geo.jacobian[0, geo.arm_dofs] * axial
        self.approach_torque = np.clip(effort, -2.0, 2.0)
        support[ARM] = self.approach_torque
        return support

    def arm_target(self, step, raw, q, base, previous):
        target = super().arm_target(step, raw, q, base, previous)
        if self.retreat is not None and step <= self.withdraw:
            return previous + self.retreat.unload_blend * (target - previous)
        return target

    def shape_right_arm(self, step, raw, previous, now_ns, support, *, q=None, base=None, arm_request=None):
        lowering = self.retreat is not None and step > self.withdraw
        if lowering:
            # 从撤离的末速度接入二阶临界阻尼，缓和落臂启动和末段减速。
            if self.lowering_velocity is None:
                self.lowering_velocity = self.command_velocity.copy()
            interval = self.period if self.last_command_ns is None else (now_ns - self.last_command_ns) / 1e9
            interval = min(max(interval, self.period / 2), self.period)
            elapsed = interval / LOWERING_RESPONSE_S
            decay = np.exp(-elapsed)
            goal = raw[ARM] if arm_request is None else arm_request[0]
            error = previous[ARM] - goal
            travel = interval * self.lowering_velocity + elapsed * error
            requested = goal + decay * (error + travel)
            self.lowering_velocity = decay * (self.lowering_velocity - travel / LOWERING_RESPONSE_S)
            raw[ARM] = requested if arm_request is None else np.clip(requested, *arm_request[1:])

        support, velocity = super().shape_right_arm(
            step, raw, previous, now_ns, support, q=q, base=base, arm_request=arm_request,
        )
        if lowering:
            # 以后续位置限幅后的实际指令续接滤波状态。
            self.lowering_velocity += (raw[ARM] - requested) / interval
        if self.retreat is not None and q is not None and step <= self.retreat.end:
            support[ARM] = self.retreat.motor_support(step, raw, q, base, support[ARM])
        return support, velocity

    def result_for_log(self):
        return {
            "reached_force_setpoint": self.trigger_reason == "达到反力设定值",
            "return_reason": self.trigger_reason,
            "return_frame": self.trigger[1],
            "trigger_force_n": self.trigger[2],
        }

    def goal(self, _frames, base):
        joints, rotations = self.preview()
        relative = (base.T @ rotations)[..., :2]
        return np.concatenate((joints.ravel(), relative.ravel())).astype(np.float32)

    def preview(self):
        if not self.open:
            frames = np.minimum(int(self.cursor) + self.clip.offsets, self.align)
            joints = self.joints[frames].copy()
            offset = np.r_[self.standoff_shift, self.bias]
            correction = self.maps[frames] @ offset
            next_frames = np.minimum(frames + 1, self.align)
            next_correction = self.maps[next_frames] @ offset
            joints[:, ARM] = np.clip(joints[:, ARM] + correction, *self.limits.T)
            joints[:, DQ_ARM] += (next_correction - correction) / self.dt
            hold = frames == self.align
            joints[np.ix_(hold, ARM)] = self.arm_goal
            joints[hold, N:] = 0.
            rotations = self.clip.aligned[frames]
        else:
            indices = np.minimum(self.cursor + self.rate * self.clip.offsets, self.last)
            left = indices.astype(int)
            right = np.minimum(left + 1, self.last)
            fraction = (indices - left)[:, None]
            joints = self.joints[left] + fraction * (self.joints[right] - self.joints[left])
            left_delta = self.adjusted_arm(left) - self.joints[left][:, ARM]
            right_delta = self.adjusted_arm(right) - self.joints[right][:, ARM]
            joints[:, ARM] += left_delta + fraction * (right_delta - left_delta)
            joints[:, DQ_ARM] += (right_delta - left_delta) / self.dt
            joints[:, N:] *= np.where(indices < self.last, self.rate, 0.)[:, None]
            rotations = self.slerp(indices).as_matrix()
        return joints, rotations
