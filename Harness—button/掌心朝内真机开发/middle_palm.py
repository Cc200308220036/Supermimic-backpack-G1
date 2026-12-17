"""掌心朝内中位按键。默认执行机上离线动作回放和官方站姿只读预检。"""

import argparse
from contextlib import contextmanager
from functools import partial
import json
from math import isfinite
from pathlib import Path
import sys
from tempfile import mkdtemp
from threading import Event
from time import perf_counter
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.optimize import least_squares

from force_return import CONTACT_GAP_M, TARGET_FORCE_N, ForceReturn
from plan_button import MOTION, PACKAGE, save_json, vision_in_anchor, world_from_level
from shoulder_clearance import ShoulderClearance

sys.path.insert(0, str(MOTION / "G1_work"))

from button_deployment.__main__ import BUNDLE, LIMITS, MODEL, pelvis_positions
from button_deployment.live_planner import INPUT_CPU, PLANNER_CPUS, LiveTargetCoordinator, control_affinity_guard
from detect_round_button import ROBOT_STATE_INTERFACE
from middle_remote import capture_for_operator
from press_alignment import ARM_TARGET_SPEED_RAD_S, PressAlignment, hold_arm_target
from standing_handover_fixed import a483
from standing_handover_fixed.a483_reach import RIGHT_ARM_JOINTS
from standing_handover_fixed.control import StandingModel, StandingReference, smoothstep
from standing_handover_fixed.press_profile import PressGeometry
from visual_target import corrected_hand_attitude, corrected_tip, correction_weights, visual_offset
from vision_worker import warm_vision_worker


ARM = RIGHT_ARM_JOINTS
COMPENSATED = ARM[:4]
LEFT_ARM = [a483.NAMES.index(a483.NAMES[i].replace("right_", "left_")) for i in ARM]
ROLL = a483.NAMES.index("right_wrist_roll_joint")
ROLL_SLOT = list(ARM).index(ROLL)
MOVABLE = np.delete(np.arange(len(ARM)), ROLL_SLOT)
PALM = np.array([0., 1., 0.])
FINGER = np.array([0.170361, 0.044906, 0.006765])
FINGER /= np.linalg.norm(FINGER)
REFERENCE = "中位掌心朝内"


class PalmPackage(a483.A483Package):
    max_joint_speed_rad_s = 5.5
    max_gyro_speed_rad_s = 2.2

    def __init__(self, bundle, limits):
        super().__init__(bundle, limits)
        self.max_tilt_deg += 1.
        self.motor.feedback_max_tilt = np.deg2rad(self.max_tilt_deg)
        self.motor.measured_speed_limit = self.max_joint_speed_rad_s
        # 实测关节允许少量跟踪超调，位置指令仍使用原有软限位。
        angle_margin = np.deg2rad(1.)
        hard_lower, hard_upper = self.hard_limits.T
        self.motor.feedback_lower = np.maximum(self.motor.lower - angle_margin, hard_lower)
        self.motor.feedback_upper = np.minimum(self.motor.upper + angle_margin, hard_upper)
        self.motor.feedback_torque_limit = np.minimum(
            1.05 * self.motor.feedback_torque_limit, self.motor.joint_torque_limit,
        )


class Reference:
    def __init__(self, package):
        with np.load(PACKAGE / "palm_inward.npz", allow_pickle=False) as source:
            np.testing.assert_array_equal(source["joint_names"], a483.NAMES)
            np.testing.assert_allclose(source["period_s"], package.dt)
            self.q, self.attitude, self.goals, self.hand_attitude, self.marker, self.times = (
                source[key] for key in ("q", "attitude", "goals", "hand_attitude", "marker", "waypoint_times_s")
            )
            self.state_q, self.state_qd, self.state_rotation, self.state_gyro, self.expected_gains = (
                source[key] for key in ("state_q", "state_qd", "state_rotation", "state_gyro", "gains")
            )
        self.frame_time = np.arange(len(self.q)) * package.dt
        if (len(self.q) != len(self.goals) or len(self.q) != len(self.hand_attitude)
                or not np.isfinite(self.goals).all() or not np.isfinite(self.hand_attitude).all()
                or np.any((self.q < package.soft_limits[:, 0] - 1e-8) | (self.q > package.soft_limits[:, 1] + 1e-8))):
            raise ValueError("掌心朝内参考的帧数或关节范围异常")
        np.testing.assert_allclose(self.q[:, ROLL], self.q[0, ROLL], rtol=0, atol=1e-10)
        velocity = np.gradient(self.q, package.dt, axis=0)
        velocity[[0, -1]] = 0
        self.clip = a483.ActionReference.from_arrays(package, np.c_[self.q, velocity], self.attitude)
        self.visual_weights = correction_weights(self.frame_time, self.times)
        self.gravity_blend = smoothstep(self.frame_time / .4) * smoothstep((self.times[-1] - self.frame_time) / .4)


class PalmGeometry(PressGeometry):
    def __init__(self, model, motor):
        super().__init__(model)
        self.position_indices = np.asarray(self.qpos)[ARM[MOVABLE]]
        self.dofs = np.asarray(self.arm_dofs)[MOVABLE]
        self.motor = motor
        self.identity = np.eye(len(MOVABLE))
        self.shoulder_clearance = ShoulderClearance(model, self.data, self.dofs)
        self.roll_index = self.qpos[ROLL]
        self.gravity_data = mujoco.MjData(model)
        self.gravity_limit = a483.arm_gravity_limits_nm(list(ARM), motor)

    def guide(self, tip, seed, preferred, roll, goal, attitude, velocity, gains, step_limit):
        target = goal + (self.data.site_xpos[self.tcp] - tip)
        previous = seed[MOVABLE]
        axes = ARM[MOVABLE]
        lower = np.maximum(self.motor.lower[axes], previous - step_limit)
        upper = np.minimum(self.motor.upper[axes], previous + step_limit)
        measured = self.data.qpos[self.position_indices]
        kp, kd = gains.T
        # 力矩前馈限幅后，剩余的比例和微分力矩仍须满足现有估算限值。
        pd_limit = self.motor.estimated_torque_limit[axes] + self.motor.torque_limit[axes] - 1e-4
        lower = np.maximum(lower, measured + (kd * velocity - pd_limit) / kp)
        upper = np.minimum(upper, measured + (kd * velocity + pd_limit) / kp)
        if np.any(lower >= upper):
            raise RuntimeError("右臂位置、速度和估算力矩限值无交集")
        self.data.qpos[self.roll_index] = roll

        def evaluate(joints):
            self.data.qpos[self.position_indices] = joints
            mujoco.mj_kinematics(self.model, self.data)
            return self.data.site_xmat[self.tcp].reshape(3, 3)

        def residual(joints):
            rotation = evaluate(joints)
            delta = rotation - attitude
            return np.r_[self.data.site_xpos[self.tcp] - target, .065 * delta @ FINGER, .06 * delta @ PALM,
                         self.shoulder_clearance.pose_weight @ (joints - preferred[MOVABLE]),
                         .003 * (joints - previous), *self.shoulder_clearance.terms()]

        def jacobian(joints):
            rotation = evaluate(joints)
            mujoco.mj_comPos(self.model, self.data)
            mujoco.mj_jacSite(self.model, self.data, self.jacobian, self.rotation_jacobian, self.tcp)
            angular = self.rotation_jacobian[:, self.dofs].T
            return np.vstack((self.jacobian[:, self.dofs], .065 * np.cross(angular, rotation @ FINGER).T,
                              .06 * np.cross(angular, rotation @ PALM).T,
                              self.shoulder_clearance.pose_weight, .003 * self.identity,
                              *self.shoulder_clearance.terms(derivative=True)))

        fit = least_squares(residual, np.clip(previous, lower, upper), jac=jacobian, bounds=(lower, upper),
                            max_nfev=12, ftol=2e-6, xtol=2e-6, gtol=2e-6)
        arm = seed.copy()
        arm[ROLL_SLOT] = roll
        arm[MOVABLE] = fit.x
        return arm

    def gravity(self, q, base):
        data = self.gravity_data
        data.qpos[self.qpos] = q
        mujoco.mju_mat2Quat(data.qpos[3:7], base.ravel())
        mujoco.mj_forward(self.model, data)
        return np.clip(data.qfrc_bias[self.arm_dofs], -self.gravity_limit, self.gravity_limit)


class FixedTarget:
    def __init__(self, reference, package):
        self.reference = reference
        self.reference_pelvis = pelvis_positions([(reference.q[0], reference.attitude[0])])[0]
        tilt = np.arccos(np.clip(reference.attitude[:, 2, 2].min(), -1, 1))
        self.reference_tilt_deg = float(np.rad2deg(tilt))
        self.within_tilt_limit = bool(tilt <= package.motor.max_tilt)

    def describe_anchor(self, q, base):
        pelvis = pelvis_positions([(q, base)])[0]
        return {"anchor_pelvis_position_m": pelvis.tolist(),
                "anchor_yaw_deg": float(np.rad2deg(np.arctan2(base[1, 0], base[0, 0])))}

    def anchor_observation(self, q, base, observation):
        return vision_in_anchor(observation, (q, base))

    def plan(self, q, base, xyz, *, previous_target_xyz=None):
        info = self.describe_anchor(q, base)
        point = np.asarray(xyz, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all() or point[0] <= 0:
            raise ValueError("请输入相对锚定骨盆的有效三维坐标")
        marker = point + info["anchor_pelvis_position_m"]
        delta = visual_offset(marker, self.reference.marker)
        info.update(anchor_target_m=point.tolist(), foot_relative_target_m=marker.tolist(),
                    target_m=(marker - self.reference_pelvis).tolist(), visual_correction_m=delta.tolist(),
                    maximum_reference_tilt_deg=self.reference_tilt_deg, within_tilt_limit=self.within_tilt_limit)
        if previous_target_xyz is not None:
            info["delta_from_previous_m"] = (point - previous_target_xyz).tolist()
        return self.reference.clip.original_joints, info


class PalmTrial(a483.A483Trial):
    def __init__(self, package, reference, stop_force_n=TARGET_FORCE_N):
        super().__init__(package, reference.clip, live_target=True, record_arm_torque=True)
        self.reference = reference
        self.geometry = PalmGeometry(self.press_geometry.model, package.motor)
        self.stop_force_n = stop_force_n
        self.package.motor.kp[ARM] = self.package.motor.kp[LEFT_ARM]
        self.package.motor.kd[ARM] = self.package.motor.kd[LEFT_ARM]

    def prepare_live_press(self, press, play_gravity):
        if press is not None:
            raise ValueError("掌心朝内动作从专用参考加载右臂轨迹")
        return None

    def start_press(self):
        reference = self.reference
        self.force_return = ForceReturn(reference.times, self.package.dt, self.stop_force_n)
        self.alignment = PressAlignment(reference.times, self.package.dt, lateral_feedback=True, height_feedback=True)
        self.force_velocity = None
        self.marker = np.asarray(self.active_aim["foot_relative_target_m"])
        self.from_world = world_from_level(self.anchor_pose[1]).T
        offset = self.marker - reference.marker
        goals = corrected_tip(reference.goals, reference.visual_weights, offset)
        self.press_goals = self.alignment.goals(goals, self.marker)
        self.press_attitudes = corrected_hand_attitude(reference.hand_attitude, reference.visual_weights, offset)

    def update(self, state, base, gyro, now_ns, *, foot_separation=None):
        self.control_now_ns = now_ns
        previous = self.phase
        metrics = super().update(state, base, gyro, now_ns, foot_separation=foot_separation)
        if previous != a483.PLAY and self.phase == a483.PLAY:
            self.start_press()
        return metrics

    def waiting_for_press(self, state, base):
        alignment = self.alignment
        if self.force_return.trigger_frame is not None or not alignment.checks(self.step):
            return None
        tip, _ = self.geometry.measure(state[:, 0], self.from_world @ base)
        if alignment.wait(self.step, tip, self.press_goals[self.step], self.marker):
            return alignment.result()
        if alignment.retreat_reason is not None:
            self.force_return.rejoin = alignment.retreat
            # 当前参考帧已经发出，撤手从下一帧开始。
            self.force_return.retract(self.step + 1, tip, alignment.retreat_reason)
        if self.step == alignment.approach or alignment.retreat_reason is not None:
            self._live_events.put(("press_alignment", self.action_number, alignment.result()))
        return None

    def press_result(self):
        return {"press_alignment": self.alignment.result(), "force_return": self.force_return.result()}

    def read_arm_torque(self, reading, state, base, gyro):
        record = super().read_arm_torque(reading, state, base, gyro)
        if self.phase != a483.PLAY:
            return record
        response = self.force_return
        record.update(returning=response.trigger_frame is not None, return_reason=response.reason)
        # 反馈在动作索引递增前采集，触发结果用于下一条控制指令。
        frame = self.step + 1
        if self.alignment.outcome != "到位" or not response.sampling(frame):
            return record
        fingertip, _ = self.geometry.measure(state[:, 0], self.from_world @ base)
        gap = float(self.marker[0] - fingertip[0])
        force = None
        if record["mean_tau_nm"] is not None:
            feedback = state.copy()
            feedback[ARM, 2] = record["mean_tau_nm"]
            previous = self.force_velocity
            value, self.force_velocity = self.push_reaction.estimate(
                feedback, base, gyro, record["interval_s"], previous, self.from_world[0],
            )
            if previous is not None and isfinite(value):
                force = value
        else:
            self.force_velocity = None
        active = response.sampling(frame) and gap <= CONTACT_GAP_M
        triggered = response.observe(frame, force, fingertip, self.marker)
        record.update(push_reaction_n=force, hand_gap_m=gap, target_force_active=active,
                      return_trigger=triggered, returning=response.trigger_frame is not None,
                      return_reason=response.reason)
        return record

    def finish_targets(self, raw, q, dq, base, gains, support_torque):
        if self.handover_ns is None or self.phase == a483.HANDOVER:
            return support_torque
        motor = self.package.motor
        reference = self.reference
        compensation = 0.
        if self.phase == a483.PLAY:
            step = self.step
            rejoin = self.force_return.rejoin
            returning = self.force_return.trigger_frame is not None
            tip, _ = self.geometry.measure(q, self.from_world @ base)
            target = self.force_return.goal(step, self.press_goals[step], self.press_goals[rejoin])
            target = self.alignment.correct_tip(step, len(reference.q), target, tip, self.marker, returning=returning)
            raw[ARM] = self.geometry.guide(tip, motor.previous[ARM], reference.q[step, ARM],
                                           reference.q[0, ROLL], target, self.press_attitudes[step],
                                           dq[ARM[MOVABLE]], gains[ARM[MOVABLE]],
                                           ARM_TARGET_SPEED_RAD_S * self.package.dt)
            compensation = self.alignment.torque(step, raw[COMPENSATED], q[COMPENSATED], dq[COMPENSATED],
                                                  returning=returning)
            gravity_weight = reference.gravity_blend[step]
        else:
            raw[ARM] = self.plan.reference.q[ARM]
            gravity_weight = 1.0
            if self.end_hold_ns is not None:
                raw[ARM] = hold_arm_target(raw[ARM], motor.previous[ARM], self.package.dt)
                gravity_weight = smoothstep((self.control_now_ns - self.end_hold_ns) * 1e-9 / .4)
                gains[a483.ANKLE_PITCHES, 1] = motor.kd[a483.ANKLE_PITCHES]
                speed = np.abs(dq[a483.ANKLE_ROLLS])
                gains[a483.ANKLE_ROLLS, 1] = motor.kd[a483.ANKLE_ROLLS] + 2 + 6 * np.clip((speed - .15) / .35, 0, 1)
        support = np.broadcast_to(support_torque, q.shape).copy()
        support[ARM] = gravity_weight * self.geometry.gravity(q, base)
        support[COMPENSATED] += compensation
        return support


def replay_commands(package, reference, stop_force_n):
    trial = PalmTrial(package, reference, stop_force_n)
    mode = np.ones(len(a483.NAMES))
    first = StandingReference(reference.q[0], reference.attitude[0])
    initial_separation = package.geometry.separation(reference.q[0], reference.attitude[0])
    plan = SimpleNamespace(control=StandingModel(package.layout), reference=first, anchor=initial_separation,
                           original=np.column_stack((np.zeros((len(mode), 5)), mode)))
    trial.begin(plan, None, 0)
    trial.handover_ns = 0
    trial.phase = a483.PLAY
    trial.active_aim = {"foot_relative_target_m": reference.marker}
    trial.anchor_pose = reference.q[0], np.eye(3)
    trial.plan.reference = trial.clip
    trial.start_press()
    duration_ms, commands, frames = [], [], []
    feedback = list(zip(reference.state_q, reference.state_qd, reference.state_rotation, reference.state_gyro,
                        strict=True))
    for tick in range(len(feedback) + 2 * trial.alignment.wait_limit):
        if trial.phase != a483.PLAY:
            break
        index = trial.step
        q, dq, base, gyro = feedback[index]
        state = np.c_[q, dq, np.zeros_like(q), mode]
        now_ns = tick * round(package.dt * 1e9)
        start = perf_counter()
        command = trial.command(state, base, gyro, now_ns, infer=package.infer)
        duration_ms.append((perf_counter() - start) * 1000)
        package.validate_frame(command, state)
        commands.append(command)
        frames.append(index)
        trial.target_written(trial.phase, index, now_ns)
        foot_separation = package.geometry.separation(q, base)
        trial.update(state, base, gyro, now_ns, foot_separation=foot_separation)
    if trial.phase != a483.END_HOLD:
        raise ValueError("离线回放未完整推进到末帧保持")
    commands = np.asarray(commands)
    np.testing.assert_array_equal(np.unique(frames), np.arange(len(feedback)))
    np.testing.assert_allclose(commands[:, :, 2:4], reference.expected_gains[frames], atol=1e-7, rtol=0)
    np.testing.assert_allclose(commands[:, ROLL, 0], reference.q[0, ROLL], atol=1e-7, rtol=0)
    hold = trial.command(state, base, gyro, now_ns, infer=package.infer)
    package.validate_frame(hold, state)
    hold_speed = np.abs(hold[ARM, 0] - commands[-1, ARM, 0]).max() / package.dt
    speed = max(hold_speed, np.abs(np.diff(commands[:, ARM, 0], axis=0) / package.dt).max())
    if speed > ARM_TARGET_SPEED_RAD_S + 1e-7:
        raise ValueError("回放右臂目标速度超出仿真设定")
    return {"frames": len(feedback), "commands": len(commands), "waypoints": len(reference.times),
            "arrival": trial.alignment.result(),
            "first_hold_arm_target_speed_rad_s": float(hold_speed),
            "gains_match_simulation": True, "wrist_roll_deg": float(np.rad2deg(commands[0, ROLL, 0])),
            "max_right_arm_target_speed_rad_s": float(speed),
            "command_compute_ms_p99_max": np.quantile(duration_ms, [.99, 1]).tolist(),
            "target_xyz_foot_relative_m": reference.marker.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="通过预检后等待现场遥控操作")
    mode.add_argument("--realtime-preflight", action="store_true", help="按现场使用的实时调度做只读预检")
    parser.add_argument("--stop-force-n", type=float, default=TARGET_FORCE_N,
                        help="提前收手的目标反力，单位牛（默认 %(default)g）")
    args = parser.parse_args()
    if not isfinite(args.stop_force_n) or args.stop_force_n <= 0:
        parser.error("目标反力须为有限正数")
    folder = Path(mkdtemp(prefix="middle-palm-", dir=PACKAGE / "runs"))
    summary = {"run_dir": str(folder), "execute": args.execute, "reference": REFERENCE,
               "realtime_preflight": args.realtime_preflight, "stop_force_n": args.stop_force_n}
    try:
        package = PalmPackage(BUNDLE, LIMITS)
        reference = Reference(package)
        planner = FixedTarget(reference, package)
        stop = Event()

        @contextmanager
        def operator_context(run):
            with warm_vision_worker(run, PLANNER_CPUS) as capture:
                with LiveTargetCoordinator(trial, planner, reference_name=REFERENCE, input_cpu=INPUT_CPU,
                                           log_path=run / "live_targets.jsonl", vision_dir=run / "live_vision",
                                           vision_capture=partial(capture_for_operator, capture, planner), stop_event=stop):
                    yield

        with control_affinity_guard():
            package.load_robot_model(MODEL)
            with a483.preflight_schedule(realtime=args.realtime_preflight):
                summary["motion_replay"] = replay_commands(package, reference, args.stop_force_n)
            save_json(folder / "motion_replay.json", summary["motion_replay"])
            trial = PalmTrial(package, reference, args.stop_force_n)
            a483.run_trial(package, trial, MODEL, ROBOT_STATE_INTERFACE, execute=args.execute,
                           output_folder=folder, drive_context=operator_context, stop_event=stop,
                           realtime_preflight=args.realtime_preflight)
    except (AssertionError, OSError, RuntimeError, SystemExit, ValueError) as error:
        summary["error"] = str(error)
    shadow = folder / "shadow.json"
    summary["robot_preflight_ready"] = shadow.is_file() and json.loads(shadow.read_text())["ready"]
    save_json(folder / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    return int(not summary["robot_preflight_ready"] or "error" in summary)


if __name__ == "__main__":
    raise SystemExit(main())
