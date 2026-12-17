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
LOAD_TIMEOUT_S = 3.5
LOAD_RATE_N_S = 8.
CONTACT_FORCE_N = 2.0
CONTACT_TICKS = 3
TIP_RADIUS_M = .005
CONTACT_ENTRY_S = .22
CONTACT_TRAVEL_M = .020
FORCE_SPIKE_OVERRIDE_N = 25.
N = len(NAMES)
DQ_ARM = N + ARM
WRIST_ROLL_SPEED_RAD_S = 2.2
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
        self.exit_wait_ticks = 0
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
        self.contact_ticks = self.load_ticks = self.obstruction_ticks = 0
        self.loading = False
        self.contact_face_ready = False
        self.contact_x = None
        self.contact_entry_arm = None
        self.tare_nm = np.zeros(len(ARM))
        self.force_confirm_ticks = 0
        self.force_trim = 0.
        self.tare = 0.
        self.tare_samples = 0
        self.rl_retreat = True
        self.raw_soft_limits = package.soft_limits[ARM].copy()
        self._retreat_cmd_vel = np.zeros(len(ARM))
        self.contact_advance = 0.
        self.load_force = 0.
        self.filtered_force = 0.
        self.approach_torque = np.zeros(len(ARM))
        self.contact_entry_torque = np.zeros(len(ARM))

    def abort(self, step, reason):
        self.trigger_reason = reason
        self.released = self.cancel_forward_velocity = True
        self.arm_step_limit = self.original_limit
        self.trigger = (None, step + 1, None)
        self.target_force_active = False

    def force_trigger_enabled(self, hand_gap_m):
        return self.loading and self.contact_face_ready

    def force_reached(self, force):
        reached = super().force_reached(force)
        self.force_confirm_ticks = self.force_confirm_ticks + 1 if reached else 0
        return self.force_confirm_ticks >= 2

    def take_sample(self, step, force, tick, *, hand_gap_m):
        if force is None or not np.isfinite(force):
            force = None
        valid_gap = hand_gap_m is not None and np.isfinite(hand_gap_m)
        active = self.open and not self.released
        if not self.released and step >= self.align and force is not None and force >= FORCE_SPIKE_OVERRIDE_N:
            self.abort(step, "原始反力过大")
            self.trigger = (tick, step + 1, force)
            return
        if active and not self.loading and force is not None and valid_gap and hand_gap_m > .035:
            self.tare_samples += 1
            alpha = .35 if self.tare_samples <= 5 else .18
            self.tare_nm += alpha * (self.estimator.residual_nm - self.tare_nm)
        if force is not None and self.tare_samples:
            projected = float(self.estimator.axial_map @ self.tare_nm)
            if active and self.loading and not -6. <= projected <= 8.:
                self.abort(step, "空载力矩投影超出估力范围")
                return
            self.tare = float(np.clip(projected, -6., 8.))
        net = None if force is None else force - self.tare
        if net is not None:
            self.filtered_force += .24 * (net - self.filtered_force)
        if active and self.align < step <= self.last:
            self.contact_face_ready = bool(valid_gap and -.035 <= hand_gap_m <= REALIGN_DISTANCE_M
                                           and self.error is not None and np.linalg.norm(self.error[1:]) <= .016)
            if net is not None and net >= self.threshold and not (self.loading and self.contact_face_ready):
                self.abort(step, "有效接触范围外遇阻")
                self.trigger = (tick, step + 1, net)
                return
            if not self.loading:
                # 对照指尖球面和手部外缘。持续遇阻却缺少指尖接触条件时直接撤离。
                resisting = net is not None and net >= CONTACT_FORCE_N
                contact = (resisting and self.contact_face_ready and self.error[0] >= -TIP_RADIUS_M
                           and -hand_gap_m - self.error[0] <= TIP_RADIUS_M)
                self.obstruction_ticks = self.obstruction_ticks + 1 if resisting and not contact else 0
                if self.obstruction_ticks >= CONTACT_TICKS:
                    self.abort(step, "持续遇阻且指尖接触未确认")
                    self.trigger = (tick, step + 1, net)
                    return
                self.contact_ticks = self.contact_ticks + 1 if contact else 0
                if self.contact_ticks >= CONTACT_TICKS:
                    self.contact_entry_torque = self.approach_torque.copy()
                    self.loading = True
                    self.rate = 0.
        super().take_sample(step, net, tick, hand_gap_m=hand_gap_m)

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
            waiting = super().waiting_for(step, q, base)
            if waiting is not None and step >= self.withdraw:
                self.exit_wait_ticks += 1
                if self.exit_wait_ticks >= round(2. / self.dt):
                    raise RuntimeError("撤离净距持续不足，结束本轮动作")
            else:
                self.exit_wait_ticks = 0
            return waiting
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
                self.contact_x = tip[0]
                self.load_force = float(np.clip(self.filtered_force, 0., self.threshold))
            self.load_ticks += 1
            if tip[0] - self.contact_x > CONTACT_TRAVEL_M:
                self.abort(step, "接触后达到允许的指尖行程")
                return "平滑撤离"
            if not self.contact_face_ready:
                self.abort(step, "接触后离开对准范围")
            elif self.load_ticks >= round(LOAD_TIMEOUT_S / self.dt):
                self.abort(step, "加力超时未到目标反力")
            if self.released:
                return "平滑撤离"
            # 首次到力后暂停补进，等待下一次有效采样。
            if not self.force_confirm_ticks:
                self.load_force = min(self.threshold, self.load_force + LOAD_RATE_N_S * self.dt)
                speed = np.clip(.01 * (self.threshold - self.filtered_force), .008, .030)
                self.contact_advance = min(.050, self.contact_advance + speed * self.dt)
                deficit = self.load_force - self.filtered_force
                self.force_trim = float(np.clip(self.force_trim + 6. * deficit * self.dt, 0., 8.))
            return "按目标反力加力"

        if error[0] > .045:
            self.abort(step, "越过键面未遇阻力")
            return "平滑撤离"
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
            "tare_n": self.tare,
            "contact_ready_ticks": self.contact_ticks,
            "contact_face_ready": self.contact_face_ready,
            "contact_hold_x_m": self.contact_x,
            "contact_advance_mm": 1000. * self.contact_advance,
            "withdrawal_tick": self.withdrawal_tick,
            "loading_force_ref_n": self.load_force,
            "force_trim_n": self.force_trim,
            "force_confirm_ticks": self.force_confirm_ticks,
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
        # 模型的前推帧在接触时停住，右臂参考随已经完成的行程前移。
        advance = 0.
        # 提前接触时保留原接近姿态，避免额外伸直手臂。
        if self.contact_x is not None and self.cursor >= self.first:
            actual_x = self.target[0] + self.error[0]
            advance = np.clip(actual_x - self.contact_x, 0., CONTACT_TRAVEL_M)
        arm = self.joints[frames][:, ARM] + self.maps[frames] @ np.r_[
            self.press_bias + advance, self.bias + self.body_correction
        ]
        return np.clip(arm + fade[:, None] * self.release_offset, *self.limits.T)

    def shape_approach(self, raw, q, base):
        if self.open and self.cursor >= self.first and not self.loading:
            # 远端伸手时，按实测横向和高度误差补偿柔顺关节的静差。
            blend = smoothstep((self.cursor - self.first) / 4.)
            residual = np.clip(-self.error, [-.015, -.025, -.025], [.015, .025, .025])
            if np.linalg.norm(self.error[1:]) > START_ALIGN_TOLERANCE:
                residual[0] = min(0., residual[0])
            raw[ARM] += blend * np.clip(self.maps[self.first] @ residual, -.08, .08)
            raw[ARM] = np.clip(raw[ARM], *self.limits.T)
        if self.contact_x is not None:
            previous_arm = self.motor.previous[ARM]
            if self.contact_entry_arm is None:
                self.contact_entry_arm = previous_arm.copy()
                raw[ARM] = previous_arm
                return
            geo = self.geometry
            geo.measure(q, self.from_world @ base)
            mujoco.mj_comPos(geo.model, geo.data)
            mujoco.mj_jacSite(geo.model, geo.data, geo.jacobian, None, geo.tcp)
            jacobian = geo.jacobian[:, geo.arm_dofs]
            blend = smoothstep((self.load_ticks - 1) * self.dt / CONTACT_ENTRY_S)
            goal = np.r_[self.contact_x + self.contact_advance, self.target[1:]]
            actual = self.target + self.error
            offset = np.clip(goal - actual, [-.040, -.025, -.025], [.035, .025, .025])
            if not self.contact_face_ready:
                offset[0] = min(0., offset[0])
            correction = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + .025**2 * np.eye(3), offset,
            )
            goal_arm = raw[ARM] + np.clip(1.5 * correction, -.18, .18)
            raw[ARM] = np.clip(self.contact_entry_arm + blend * (goal_arm - self.contact_entry_arm),
                               *self.limits.T)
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
            request = self.load_force + .65 * deficit + self.force_trim - 60. * self.forward_velocity
            axial = np.clip(request, 0., 23.)
            effort += geo.jacobian[0, geo.arm_dofs] * axial
            torque = np.clip(effort, -5., 5.)
            blend = smoothstep((self.load_ticks - 1) * self.dt / CONTACT_ENTRY_S)
            self.approach_torque = self.contact_entry_torque + blend * (torque - self.contact_entry_torque)
            support[ARM] = self.approach_torque
            return support
        if self.open:
            # 参考减速之外，按实测指尖前移速度补充法向阻尼。
            scale = smoothstep((self.clearance - FINE_DISTANCE_M) / (SLOW_DISTANCE_M - FINE_DISTANCE_M))
            speed = .10 + .18 * scale
            brake = np.clip(40. * (self.forward_velocity - speed), 0., 7.)
            effort -= geo.jacobian[0, geo.arm_dofs] * brake
        if (self.open and not self.realigning and self.cursor >= self.first
                and self.clearance <= .018 and np.linalg.norm(self.error[1:]) <= START_ALIGN_TOLERANCE):
            # 接近阶段结束后，补偿原定按压深度内的前向跟踪欠量。
            contact_progress = smoothstep((self.cursor - self.first) / 8.)
            deficit = self.press_x - (self.target[0] + self.error[0])
            axial = contact_progress * np.clip(420. * deficit, 0., 6.)
            effort += geo.jacobian[0, geo.arm_dofs] * axial
        self.approach_torque = np.clip(effort, -2.0, 2.0)
        support[ARM] = self.approach_torque
        return support

    def retreat_support(self, step, raw, q, base, previous):
        # 按实测撤离起点生成参考，对模型输出的七轴速度与加速度分别限幅。

        speed_limit = (
            np.array([1.6, 1.6, 1.8, 2.0, 2.4, 2.4, 2.4], dtype=float)
            if step <= self.withdraw
            else np.array([1.8, 1.8, 2.0, 2.2, 2.4, 2.4, 2.4], dtype=float)
        )
        max_dv = (speed_limit / 0.16) * self.dt
        target_arm = np.clip(raw[ARM], *self.limits.T)
        dist = target_arm - previous[ARM]
        des_vel = np.clip(dist / self.dt, -speed_limit, speed_limit)
        next_vel = np.clip(des_vel, self._retreat_cmd_vel - max_dv, self._retreat_cmd_vel + max_dv)
        travel = np.clip(next_vel * self.dt, np.minimum(dist, 0.0), np.maximum(dist, 0.0))
        shaped = np.clip(previous[ARM] + travel, self.limits[:, 0], self.limits[:, 1])
        raw[ARM] = shaped
        self._retreat_cmd_vel = (shaped - previous[ARM]) / self.dt

        support = np.zeros(N, dtype=float)
        if self.retreat is not None and step <= self.retreat.end:
            support[ARM] = self.retreat.rl_support(step, q, base)
        return support

    def result_for_log(self):
        return dict(return_reason=self.trigger_reason, return_frame=self.trigger[1],
                    trigger_force_n=self.trigger[2], tare_n=self.tare,
                    reached_force_setpoint=self.trigger_reason == "达到反力设定值")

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
