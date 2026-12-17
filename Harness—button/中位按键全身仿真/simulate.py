"""在本机比较中位按键的全身闭环响应和固定腕部滚转的多路径点轨迹。"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import mujoco
import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from evaluation import wall_buttons
from standing_handover import simulate as scene
from standing_handover_fixed import a483
from standing_handover_fixed.control import StandingModel, StandingReference, smoothstep


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "掌心朝内真机开发"))

from shoulder_clearance import BACKPACK_GEOM, SHOULDER_GEOM, ShoulderClearance
from press_alignment import ARM_TARGET_SPEED_RAD_S, hold_arm_target

ROOT = HERE.parents[1]
SOURCE = HERE / "reference-002-4579373745249.npz"
CHECKPOINT = ROOT / "checkpoint_test/motion-10frames-round-084000/policy_motion.onnx"
LIMITS = ROOT / "checkpoint_test/configs/live_limits.a483.json"
STANDING = a483.HERE / "assets/standing.npz"
ARM = np.array([a483.NAMES.index("right_" + name) for name in (
    "shoulder_pitch_joint", "shoulder_roll_joint", "shoulder_yaw_joint", "elbow_joint",
    "wrist_roll_joint", "wrist_pitch_joint", "wrist_yaw_joint",
)])
LEFT_ARM = np.array([a483.NAMES.index(a483.NAMES[i].replace("right_", "left_")) for i in ARM])
ROLL = 4
MOVABLE = np.delete(np.arange(len(ARM)), ROLL)
TIP_OFFSET = [0.170361, 0.044906, 0.006765]
FINGER_DIRECTION = np.asarray(TIP_OFFSET) / np.linalg.norm(TIP_OFFSET)
# 右手网格的手指向局部 +Y 弯曲，拇指在局部 +Z 一侧。
PALM_NORMAL = np.array([0., 1., 0.])
ORIGINAL_GAINS = np.array([(80, 8), (80, 8), (80, 3), (80, 3), (40, 1.5), (40, 1.5), (40, 1.5)])
BUTTON = "middle_key"
TIP = "middle_fingertip"
TIP_CONTACT = "middle_fingertip_contact"
HAND = "robot/right_wrist_yaw_link"
SHOULDER = "robot/" + SHOULDER_GEOM
BACKPACK = "robot/" + BACKPACK_GEOM
HOLD_SECONDS = 3.0


def add_fixture(spec, marker):
    wall_buttons.add_wall(spec, pads={BUTTON: (marker[1], marker[2], None)},
                          wall_x=marker[0] + wall_buttons.WALL_X - wall_buttons.FACE_X)
    pole = spec.geom("wall")
    pole.pos[1] = marker[1]
    pole.size[1] = 0.023
    pole.rgba = [0.31, 0.39, 0.48, 1]
    button = spec.geom(BUTTON)
    button.rgba = [0.08, 0.36, 0.9, 1]
    button.contype = 4
    button.conaffinity = 5
    hand = spec.body(HAND)
    hand.add_site(name=TIP, pos=TIP_OFFSET, size=[0.003] * 3, rgba=[0.1, 0.9, 0.55, 1])
    hand.add_geom(name=TIP_CONTACT, type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=TIP_OFFSET,
                  size=[0.005, 0, 0], mass=0, contype=4, conaffinity=4, rgba=[0, 0, 0, 0])


def center_on_feet(model, controller, feet, joints, attitude):
    data = scene.initialize(model, controller, set.union(*controller.foot_geoms), {
        "joint_position_rad": joints,
        "joint_velocity_rad_s": np.zeros(len(joints)),
        "pelvis_quaternion_wxyz": Rotation.from_matrix(attitude).as_quat(scalar_first=True),
    })
    data.qpos[:2] -= data.site_xpos[feet, :2].mean(axis=0)
    mujoco.mj_forward(model, data)
    return data


class ArmGeometry:
    def __init__(self, controller, limits):
        self.model = controller.model
        self.data = mujoco.MjData(self.model)
        self.qpos = controller.qpos[ARM]
        self.dofs = controller.qvel[ARM][MOVABLE]
        self.tip = self.model.site(TIP).id
        self.bounds = limits[ARM[MOVABLE]].T
        self.position_jacobian = np.empty((3, self.model.nv))
        self.rotation_jacobian = np.empty_like(self.position_jacobian)
        self.shoulder_clearance = ShoulderClearance(self.model, self.data, self.dofs, prefix="robot/")
        self.eye = np.eye(len(MOVABLE))

    def solve(self, pose, seed, preferred, roll, goal, orientation, maximum_step=None, *, max_evaluations=35):
        self.data.qpos[:] = pose
        self.data.qpos[self.qpos[ROLL]] = roll
        lower, upper = self.bounds
        previous = seed[MOVABLE]
        if maximum_step is not None:
            lower = np.maximum(lower, previous - maximum_step)
            upper = np.minimum(upper, previous + maximum_step)
        preferred = preferred[MOVABLE]

        def kinematics(joints):
            self.data.qpos[self.qpos[MOVABLE]] = joints
            mujoco.mj_kinematics(self.model, self.data)
            return self.data.site_xpos[self.tip], self.data.site_xmat[self.tip].reshape(3, 3)

        def residual(joints):
            position, matrix = kinematics(joints)
            return np.r_[position - goal, 0.065 * (matrix - orientation) @ FINGER_DIRECTION,
                         0.06 * (matrix - orientation) @ PALM_NORMAL,
                         self.shoulder_clearance.pose_weight @ (joints - preferred), 0.003 * (joints - previous),
                         *self.shoulder_clearance.terms()]

        def jacobian(joints):
            _, matrix = kinematics(joints)
            mujoco.mj_comPos(self.model, self.data)
            mujoco.mj_jacSite(self.model, self.data, self.position_jacobian, self.rotation_jacobian, self.tip)
            angular = self.rotation_jacobian[:, self.dofs].T
            return np.vstack([self.position_jacobian[:, self.dofs],
                              0.065 * np.cross(angular, matrix @ FINGER_DIRECTION).T,
                              0.06 * np.cross(angular, matrix @ PALM_NORMAL).T,
                              self.shoulder_clearance.pose_weight, 0.003 * self.eye,
                              *self.shoulder_clearance.terms(derivative=True)])

        fit = least_squares(residual, np.clip(previous, lower, upper), jac=jacobian, bounds=(lower, upper),
                            max_nfev=max_evaluations, ftol=2e-6, xtol=2e-6, gtol=2e-6)
        arm = seed.copy()
        arm[ROLL] = roll
        arm[MOVABLE] = fit.x
        position, matrix = kinematics(fit.x)
        return arm, position.copy(), matrix.copy()


def make_plan(controller, feet, package, original, attitude, marker):
    model = controller.model
    start = center_on_feet(model, controller, feet, original[0], attitude[0])
    initial_tip = start.site(TIP).xpos.copy()
    initial_rotation = start.site(TIP).xmat.reshape(3, 3).copy()
    roll = original[0, ARM[ROLL]]
    points = np.vstack([
        initial_tip,
        initial_tip + [.036, -.028, .054],
        initial_tip + [.105, -.041, .139],
        marker + [-.235, -.035, -.085],
        marker + [-.165, -.008, -.006],
        marker + [-.074, 0, 0],
        marker + [.005, 0, 0],
        marker + [.005, 0, 0],
        marker + [-.076, 0, .005],
        marker + [-.165, -.012, .004],
        marker + [-.235, -.037, -.081],
        initial_tip + [.105, -.040, .127],
        initial_tip + [.036, -.025, .049],
        initial_tip,
    ])
    times = np.array([0, .55, 1.10, 1.67, 2.25, 2.87, 3.56, 3.96, 4.65, 5.34, 5.92, 6.49, 7.06, 7.64])
    original_frames = [0, 23, 47, 70, 93, 107, 121, 149, 163, 177, 191, 204, 217, len(original) - 1]
    grid = np.linspace(0, times[-1], round(times[-1] / package.dt) + 1)
    derivatives = PchipInterpolator(times, points, axis=0).derivative()(times)
    derivatives[[0, -1]] = 0
    goals = CubicHermiteSpline(times, points, derivatives, axis=0)(grid)
    progress = PchipInterpolator(times, original_frames)(grid)
    reference = PchipInterpolator(np.arange(len(original)), original, axis=0)(progress)
    rotation = Slerp(np.arange(len(original)), Rotation.from_matrix(attitude))(progress).as_matrix()

    # 机器人坐标的 +Y 朝左，正对右手内侧。伸手时掌心朝向身体中线。
    local_normal = PALM_NORMAL - (PALM_NORMAL @ FINGER_DIRECTION) * FINGER_DIRECTION
    local_normal /= np.linalg.norm(local_normal)
    local_frame = np.column_stack((FINGER_DIRECTION, np.cross(local_normal, FINGER_DIRECTION), local_normal))
    raised = np.deg2rad(4.)
    world_finger = np.array([np.cos(raised), 0., np.sin(raised)])
    world_normal = np.array([0., 1., 0.])
    level_hand = np.column_stack((world_finger, np.cross(world_normal, world_finger), world_normal)) @ local_frame.T
    upright_weight = smoothstep(grid / 1.9) * smoothstep((times[-1] - grid) / 1.85)
    hand_attitude = Slerp([0., 1.], Rotation.from_matrix([initial_rotation, level_hand]))(upright_weight).as_matrix()
    ik = ArmGeometry(controller, package.soft_limits)
    arm = original[0, ARM].copy()
    positions, rotations = [], []
    for i, (q, base, target, orientation) in enumerate(zip(reference, rotation, goals, hand_attitude, strict=True)):
        pose = center_on_feet(model, controller, feet, q, base).qpos
        preferred = original[0, ARM].copy()
        preferred[:4] = q[ARM[:4]]
        arm, tip, actual = ik.solve(pose, arm, preferred, roll, target, orientation, 1.80 * package.dt)
        reference[i, ARM] = arm
        positions.append(tip)
        rotations.append(actual)
    reference[0, ARM] = original[0, ARM]
    return reference, rotation, goals, hand_attitude, np.array(positions), np.array(rotations), times, points


def make_clip(package, q, rotations):
    velocity = np.gradient(q, package.dt, axis=0)
    velocity[[0, -1]] = 0
    clip = a483.ActionReference.from_arrays(package, np.c_[q, velocity], rotations)
    clip.aligned = rotations
    return clip


def run(package, controller, feet, q, rotation, plan=None, *, force_test=None, alignment=None, arm_load_nm=None):
    model = controller.model
    data = center_on_feet(model, controller, feet, q[0], rotation[0])
    gravity = mujoco.MjData(model)
    control = StandingModel(package.layout)
    clip = make_clip(package, q, rotation)
    first = StandingReference(q[0], rotation[0])
    final = StandingReference(q[-1], rotation[-1])
    dt = package.dt
    lead = round(HOLD_SECONDS / dt)
    substeps = round(dt / model.opt.timestep)
    package.motor.previous = data.qpos[controller.qpos].copy()
    current = np.column_stack((package.motor.kp, package.motor.kd))
    if plan is not None:
        current[ARM] = current[LEFT_ARM]
        world_ik = ArmGeometry(controller, package.soft_limits)
    ankle_pitch = [a483.NAMES.index(f"{side}_ankle_pitch_joint") for side in ("left", "right")]
    ankle_roll = [a483.NAMES.index(f"{side}_ankle_roll_joint") for side in ("left", "right")]
    button = model.geom(BUTTON).id
    slider = model.joint(BUTTON).qposadr.item()
    finger = model.site(TIP).id
    torso = model.body("robot/torso_link").id
    palm_geom = model.geom('robot/right_hand_collision').id
    fingertip_geom = model.geom(TIP_CONTACT).id
    pole = model.geom("wall").id
    shoulder, backpack = model.geom(SHOULDER).id, model.geom(BACKPACK).id
    min_shoulder_clearance = float("inf")
    foot_side = {geom: side for side, geoms in enumerate(controller.foot_geoms) for geom in geoms}
    robot_bodies = {i for i in range(model.nbody) if model.body(i).name.startswith("robot/")}
    right_arm_bodies = {model.jnt_bodyid[model.joint("robot/" + a483.NAMES[joint]).id] for joint in ARM}
    wrench = np.zeros(6)
    records = {name: [] for name in ("qpos", "command", "joint_speed", "gyro", "finger", "hand_rotation", "torso_inward",
                                      "travel", "force", "load", "frame")}
    if force_test is not None:
        force_return, marker = force_test
        records.update(axial_force=[], return_trigger=[], returning=[], target_tip=[])
        axial_force = 0.0
    if alignment is not None:
        if plan is None or force_test is None:
            raise ValueError("到位检查需要手端轨迹和键帽位置")
        plan = alignment.goals(plan[0], marker), plan[1]
        records.update(alignment_wait=[], alignment_retreat=[], arm_compensation=[])
    # 肩三轴和肘参与低速位置补偿，仿真负载也施加在这四轴。
    compensated_joints = ARM[:4]
    compensated_dofs = controller.qvel[compensated_joints]
    nonfoot = set()
    pad_other = set()
    pole_contacts = set()
    self_contacts = {}
    stop = None
    physics_warnings = np.asarray(data.warning.number).copy()
    frame = -lead
    extra_steps = 2 * alignment.wait_limit if alignment is not None else 0
    for _ in range(2 * lead + len(q) + extra_steps):
        if frame >= len(q) + lead:
            break
        active = 0 <= frame < len(q)
        waiting = False
        triggered = False
        fingertip_goal = None
        base = a483.rotation(data.qpos[3:7])
        position = data.qpos[controller.qpos].copy()
        velocity = data.qvel[controller.qvel].copy()
        gyro = data.sensor(controller.gyro).data.copy()
        reference = first if frame < 0 else final
        gains = current.copy()
        if active:
            clip.frame = frame
            reference = clip
            gains[ankle_pitch, 1] += 2 + 6 * np.clip((np.abs(velocity[ankle_pitch]) - .4) / 1.2, 0, 1)
            if plan is None:
                weight = smoothstep(frame / 14) * smoothstep((len(q) - 1 - frame) / 14)
                gains[ARM] = (1 - weight) * current[ARM] + weight * ORIGINAL_GAINS
        elif frame >= len(q):
            gains[ankle_roll, 1] += 2 + 6 * np.clip((np.abs(velocity[ankle_roll]) - .15) / .35, 0, 1)
        control.observe(position, velocity, base, gyro)
        raw = control.target(reference, base, package.infer)
        feedback_q = package.motor.previous
        if active and plan is None:
            raw[ARM] = q[frame, ARM]
        if plan is not None:
            pose_index = int(np.clip(frame, 0, len(q) - 1))
            raw[ARM] = q[pose_index, ARM]
            if active:
                goals, attitudes = plan
                fingertip_goal = goals[frame]
                if force_test is not None and (alignment is None or alignment.outcome == "到位"):
                    triggered = force_return.observe(frame, axial_force, data.site_xpos[finger], marker)
                if alignment is not None and force_return.trigger_frame is None:
                    fingertip = data.site_xpos[finger]
                    waiting = alignment.wait(frame, fingertip, fingertip_goal, marker)
                    if alignment.retreat_reason is not None:
                        force_return.rejoin = alignment.retreat
                        force_return.retract(frame, fingertip, alignment.retreat_reason)
                if force_test is not None:
                    fingertip_goal = force_return.goal(frame, fingertip_goal, goals[force_return.rejoin])
                if alignment is not None:
                    fingertip_goal = alignment.correct_tip(frame, len(q), fingertip_goal, data.site_xpos[finger],
                                                           marker, returning=force_return.trigger_frame is not None)
                raw[ARM], _, _ = world_ik.solve(data.qpos, feedback_q[ARM], raw[ARM], raw[ARM[ROLL]],
                                                fingertip_goal, attitudes[frame], ARM_TARGET_SPEED_RAD_S * dt,
                                                max_evaluations=12)
            elif alignment is not None and frame >= len(q):
                raw[ARM] = hold_arm_target(raw[ARM], feedback_q[ARM], dt)

        # 两组都按实测姿态计算七轴重力项，与位置和速度反馈并行。
        gravity.qpos[:] = data.qpos
        gravity.qvel[:] = 0
        mujoco.mj_forward(model, gravity)
        gravity_support = np.zeros(len(q[0]))
        if active:
            gravity_support[ARM] = np.clip(gravity.qfrc_bias[controller.qvel[ARM]], -10, 10)
            fade = smoothstep(frame * dt / .4) * smoothstep((len(q) - 1 - frame) * dt / .4)
            gravity_support *= fade
        elif plan is not None:
            gravity_support[ARM] = np.clip(gravity.qfrc_bias[controller.qvel[ARM]], -10, 10)
            if alignment is not None and frame >= len(q):
                gravity_support *= smoothstep((frame - len(q)) * dt / .4)
        if alignment is not None:
            compensation = np.zeros(len(compensated_joints))
            if active:
                compensation = alignment.torque(frame, raw[compensated_joints], position[compensated_joints],
                                                velocity[compensated_joints],
                                                returning=force_return.trigger_frame is not None)
                gravity_support[compensated_joints] += compensation
        if arm_load_nm is not None:
            load_weight = smoothstep((frame * dt - 1.2) / .8) * smoothstep((5. - frame * dt) / .7)
            data.qfrc_applied[compensated_dofs] = load_weight * arm_load_nm
        target, feedforward = package.motor.update(raw, position, velocity, gains=gains.T,
                                                   support_torque=gravity_support, limit_left_knee=frame >= 0)
        force_sum = 0.0
        for _ in range(substeps):
            error = target - data.qpos[controller.qpos]
            torque = gains[:, 0] * error - gains[:, 1] * data.qvel[controller.qvel] + feedforward
            data.ctrl[controller.ctrl] = np.clip(torque, -package.motor.torque_limit, package.motor.torque_limit)
            mujoco.mj_step(model, data)
            min_shoulder_clearance = min(min_shoulder_clearance,
                                         mujoco.mj_geomDistance(model, data, backpack, shoulder, 1., None))
            if force_test is not None:
                for j, contact in enumerate(data.contact):
                    a, b = contact.geom
                    if button not in (a, b) or (b if a == button else a) not in (palm_geom, fingertip_geom):
                        continue
                    mujoco.mj_contactForce(model, data, j, wrench)
                    sign = 1 if b == button else -1
                    force_sum += sign * (wrench[:3] @ contact.frame.reshape(3, 3)[:, 0])
        mujoco.mj_forward(model, data)

        button_force = 0.0
        support = np.zeros(2)
        for j, contact in enumerate(data.contact):
            a, b = contact.geom
            mujoco.mj_contactForce(model, data, j, wrench)
            if wrench[0] <= 0:
                continue
            if a in controller.ground_geoms or b in controller.ground_geoms:
                other = b if a in controller.ground_geoms else a
                if other in foot_side:
                    support[foot_side[other]] += wrench[0]
                elif wrench[0] > 1:
                    nonfoot.add(model.geom(other).name)
            if button in (a, b):
                other = b if a == button else a
                if other in (palm_geom, fingertip_geom):
                    button_force += wrench[0]
                else:
                    pad_other.add(model.geom(other).name)
            if pole in (a, b):
                other = b if pole == a else a
                pole_contacts.add(model.geom(other).name)
            bodies = {model.geom_bodyid[a], model.geom_bodyid[b]}
            if wrench[0] > 1 and bodies <= robot_bodies and bodies & right_arm_bodies:
                pair = tuple(sorted((model.geom(a).name, model.geom(b).name)))
                detail = self_contacts.setdefault(pair, {"parts": pair, "first_frame": frame, "peak_n": 0.0})
                if wrench[0] > detail["peak_n"]:
                    detail.update(peak_n=float(wrench[0]), peak_frame=frame)
        values = (data.qpos.copy(), np.c_[target, gains], velocity, gyro,
                  data.site_xpos[finger].copy(), data.site_xmat[finger].reshape(3, 3).copy(),
                  data.xmat[torso].reshape(3, 3)[:, 1].copy(), max(0., data.qpos[slider]), button_force, support, frame)
        if force_test is not None:
            returning = active and force_return.trigger_frame is not None and frame < force_return.rejoin
            values += (axial_force, triggered, returning, fingertip_goal if active else np.full(3, np.nan))
            axial_force = force_sum / substeps
        if alignment is not None:
            values += (waiting, alignment.retreat_reason is not None, compensation.copy())
        for name, value in zip(records, values, strict=True):
            records[name].append(value)
        if (not np.isfinite(data.qpos).all() or np.any(data.warning.number != physics_warnings)
                or data.qpos[2] < .53 or nonfoot):
            stop = f"第 {frame + 1} 帧出现跌落、非足部触地或 MuJoCo 数值异常"
            break
        if not waiting:
            frame += 1
    if arm_load_nm is not None:
        data.qfrc_applied[compensated_dofs] = 0.
    assert not np.any(data.qfrc_applied) and not np.any(data.xfrc_applied)
    min_shoulder_clearance = min(min_shoulder_clearance,
                                 mujoco.mj_geomDistance(model, data, backpack, shoulder, 1., None))
    trace = {name: np.asarray(value) for name, value in records.items()}
    return trace, dict(stop=stop, nonfoot_ground_contacts=sorted(nonfoot),
                       nonhand_button_contacts=sorted(pad_other), pole_contacts=sorted(pole_contacts),
                       min_right_shoulder_backpack_clearance_mm=1000 * min_shoulder_clearance,
                       right_arm_self_contacts=sorted(self_contacts),
                       right_arm_self_contact_details=list(self_contacts.values()))


def summarize(trace, result, frames, package, controller, marker):
    dt = package.dt
    active = (trace["frame"] >= 0) & (trace["frame"] < frames)
    last = trace["frame"] >= frames + round(2 / dt)
    arm_speed = np.abs(trace["joint_speed"][active][:, ARM])
    gyro = trace["gyro"][active]
    roll_pos = trace["qpos"][active][:, controller.qpos[ARM[ROLL]]]
    finger_pitch = np.rad2deg(np.arcsin(np.clip(trace["hand_rotation"][:, 2] @ FINGER_DIRECTION, -1, 1)))
    palm_direction = trace["hand_rotation"] @ PALM_NORMAL
    palm_pitch = np.rad2deg(np.arcsin(np.clip(palm_direction[:, 2], -1, 1)))
    inward_alignment = np.sum(palm_direction * trace["torso_inward"], axis=1)
    inward_angle = np.rad2deg(np.arccos(np.clip(inward_alignment, -1, 1)))
    pressed = trace["travel"] >= wall_buttons.TRIGGER
    pressing_finger_pitch = [float(finger_pitch[pressed].min()), float(finger_pitch[pressed].max())] if pressed.any() else None
    pressing_palm_pitch = [float(palm_pitch[pressed].min()), float(palm_pitch[pressed].max())] if pressed.any() else None
    fingers = trace["finger"][active]
    near_button_height = active & (trace["finger"][:, 2] >= marker[2] - .06)
    command = trace["command"][active][:, ARM, 0]
    first_hold = np.flatnonzero(trace["frame"] == frames)
    hold_speed = None if not first_hold.size or not command.size else float(
        np.abs(trace["command"][first_hold[0], ARM, 0] - command[-1]).max() / dt
    )
    switch = np.flatnonzero(np.diff(np.r_[False, trace["travel"] >= wall_buttons.TRIGGER, False]))
    press_duration = float((switch[1::2] - switch[::2]).max(initial=0) * dt)
    result.update(
        completed_motion_frames=len(np.unique(trace["frame"][active])), planned_motion_frames=frames,
        left_right_gain_match=bool(np.array_equal(trace["command"][:, ARM, 1:], trace["command"][:, LEFT_ARM, 1:])),
        right_arm_peak_measured_speed_rad_s=float(arm_speed.max(initial=0)),
        right_arm_peak_command_speed_rad_s=float(np.abs(np.diff(command, axis=0) / dt).max(initial=0)),
        first_hold_arm_target_speed_rad_s=hold_speed,
        pelvis_peak_angular_speed_rad_s=float(np.linalg.norm(gyro, axis=1).max(initial=0)),
        pelvis_peak_yaw_rate_rad_s=float(np.abs(gyro[:, 2]).max(initial=0)),
        pelvis_peak_roll_pitch_rate_rad_s=float(np.linalg.norm(gyro[:, :2], axis=1).max(initial=0)),
        wrist_roll_command_range_deg=np.rad2deg([command[:, ROLL].min(), command[:, ROLL].max()]).tolist(),
        wrist_roll_measured_range_deg=np.rad2deg([roll_pos.min(), roll_pos.max()]).tolist(),
        near_key_finger_pitch_min_deg=float(finger_pitch[near_button_height].min(initial=90)),
        pressing_finger_pitch_range_deg=pressing_finger_pitch,
        motion_palm_inward_angle_max_deg=float(inward_angle[active].max(initial=0)),
        near_key_palm_inward_angle_max_deg=float(inward_angle[near_button_height].max(initial=0)),
        pressing_palm_inward_angle_max_deg=float(inward_angle[pressed].max()) if pressed.any() else None,
        pressing_palm_pitch_range_deg=pressing_palm_pitch,
        motion_palm_down_angle_peak_deg=float(np.maximum(-palm_pitch[active], 0).max(initial=0)),
        min_fingertip_key_center_distance_mm=float(np.linalg.norm(fingers - marker, axis=1).min(initial=1) * 1000),
        button_peak_travel_mm=float(trace["travel"].max(initial=0) * 1000),
        button_peak_hand_force_n=float(trace["force"].max(initial=0)),
        button_pressed=press_duration >= wall_buttons.PRESS_HOLD,
        button_longest_press_s=press_duration,
        button_released=bool(trace["travel"][-1] < wall_buttons.RELEASE),
        ending_pelvis_height_m=float(trace["qpos"][-1, 2]),
        ending_peak_gyro_rad_s=float(np.linalg.norm(trace["gyro"][last], axis=1).max()) if last.any() else None,
        ending_peak_joint_speed_rad_s=float(np.abs(trace["joint_speed"][last]).max()) if last.any() else None,
        ending_min_foot_load_n=float(trace["load"][last].min()) if last.any() else None,
    )
    return result


def render_video(model, trace, marker, frames, dt, output, *, heading="G1 全身闭环仿真"):
    from PIL import Image, ImageDraw, ImageFont

    data = mujoco.MjData(model)
    width, height, fps = 640, 520, 25
    side = mujoco.MjvCamera()
    side.azimuth, side.elevation, side.distance = -110, -8, 2.15
    side.lookat[:] = [.13, 0, .88]
    detail = mujoco.MjvCamera()
    detail.azimuth, detail.elevation, detail.distance = -125, -17, .85
    visual_type = mujoco.mjtGeom.mjGEOM_ARROW
    palm_site = model.site("robot/right_palm").id
    arrow_color = np.array([.25, .95, .46, 1], dtype=np.float32)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    font_file = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    title = ImageFont.truetype(font_file, 26, index=2)
    small = ImageFont.truetype(font_file, 19, index=2)
    ffmpeg = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
              "-pix_fmt", "rgb24", "-s", f"{2 * width}x{height + 104}", "-r", str(fps),
              "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
              "-movflags", "+faststart", str(output)]
    first_frame = round((HOLD_SECONDS - 1) / dt)
    motion_indices = np.flatnonzero(trace["frame"] < frames)
    ends_at = min(len(trace["qpos"]), motion_indices[-1] + 1 + round(2 / dt))
    with mujoco.Renderer(model, height, width) as renderer, subprocess.Popen(ffmpeg, stdin=subprocess.PIPE) as encoder:
        for i in range(first_frame, ends_at, round(1 / (fps * dt))):
            data.qpos[:] = trace["qpos"][i]
            mujoco.mj_forward(model, data)
            detail.lookat[:] = 0.90 * trace["finger"][i] + 0.10 * marker
            canvas = Image.new("RGB", (2 * width, height + 104), (20, 28, 38))
            for column, camera in enumerate((side, detail)):
                renderer.update_scene(data, camera=camera)
                if column == 1:
                    direction = trace["hand_rotation"][i] @ PALM_NORMAL
                    origin = data.site_xpos[palm_site] + [.0, .0, .052]
                    arrow = renderer.scene.geoms[renderer.scene.ngeom]
                    mujoco.mjv_initGeom(arrow, visual_type, np.zeros(3), origin, np.eye(3).ravel(), arrow_color)
                    mujoco.mjv_connector(arrow, visual_type, .006, origin, origin + .065 * direction)
                    renderer.scene.ngeom += 1
                canvas.paste(Image.fromarray(renderer.render()), (column * width, 57))
            pen = ImageDraw.Draw(canvas)
            reference_t = trace["frame"][i] * dt
            draw_t = i * dt - HOLD_SECONDS
            if reference_t < 0:
                stage = "起始站姿"
            elif "alignment_wait" in trace and trace["alignment_wait"][i]:
                stage = "检查并校正指尖位置"
            elif "returning" in trace and trace["returning"][i]:
                alignment_retreat = "alignment_retreat" in trace and trace["alignment_retreat"][i]
                stage = "指尖位置检查 · 收手" if alignment_retreat else "反力触发 · 提前收手"
            elif reference_t < 2.25:
                stage = "自然抬手"
            elif reference_t < 3.56:
                stage = "对准与前推"
            elif reference_t < 3.96:
                stage = "按键"
            elif reference_t < 5.34:
                stage = "撤离键帽"
            elif reference_t < frames * dt:
                stage = "自然落臂"
            else:
                stage = "收手站稳"
            pen.text((22, 13), heading, font=title, fill="white")
            pen.text((width + 22, 13), "右手近景 · 绿箭头标出掌心朝向", font=title, fill="white")
            pen.text((22, height + 71), f"{max(0., draw_t):5.2f} 秒   {stage}", font=small, fill=(147, 220, 255))
            force = (f"轴向反力 {trace['axial_force'][i]:4.1f} 牛" if "axial_force" in trace
                     else f"手部接触力 {trace['force'][i]:4.1f} 牛")
            pen.text((width + 22, height + 71), f"键帽行程 {trace['travel'][i] * 1000:4.1f} 毫米    {force}",
                     font=small, fill=(147, 220, 255))
            encoder.stdin.write(canvas.tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("视频编码失败")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--video", action="store_true", help="导出全身和右手近景视频")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(SOURCE, allow_pickle=False) as original:
        np.testing.assert_array_equal(original["joint_names"], a483.NAMES)
        joints = original["joint_position_rad"]
        heading = Rotation.from_euler("z", -float(original["anchor_yaw_deg"]), degrees=True).as_matrix()
        attitudes = heading @ original["pelvis_rotation"]
        marker = original["target_xyz"]
    package = a483.A483Package(STANDING, LIMITS)
    package.load_model(CHECKPOINT)
    with patch.object(scene, "BUNDLE", STANDING):
        _, controller, feet, _, _ = scene.build_scene(lambda spec: add_fixture(spec, marker))
    model = controller.model
    model.opt.noslip_iterations = 10
    ground_contacts = sorted(set.union(*controller.foot_geoms))
    model.geom_friction[ground_contacts, 0] = 1.0
    candidate, candidate_rotation, goals, hand_attitudes, tips, _, times, waypoints = make_plan(
        controller, feet, package, joints, attitudes, marker)
    summary = {
        "reference": "middle-remote-8lhzuw54 第 2 次",
        "button_foot_relative_xyz_m": marker.tolist(),
        "right_palm_normal_in_hand_coordinates": PALM_NORMAL.tolist(),
        "command_period_s": package.dt, "physics_period_s": model.opt.timestep,
        "fixed_right_wrist_roll_target_deg": float(np.rad2deg(candidate[0, ARM[ROLL]])),
        "left_arm_matching_gains": np.c_[package.motor.kp[LEFT_ARM], package.motor.kd[LEFT_ARM]].tolist(),
        "waypoint_times_s": times.tolist(), "waypoints_m": waypoints.tolist(),
        "plan_tip_error_peak_mm": float(1000 * np.linalg.norm(tips - goals, axis=1).max()),
        "original_comparison": "原轨迹按保存帧直接播放，时序为每帧 20 毫秒",
    }
    traces = {}
    for name, q, rotations, plan in (
        ("original", joints, attitudes, None),
        ("candidate", candidate, candidate_rotation, (goals, hand_attitudes)),
    ):
        trace, result = run(package, controller, feet, q, rotations, plan)
        traces.update({f"{name}_{key}": value for key, value in trace.items()})
        summary[name] = summarize(trace, result, len(q), package, controller, marker)
        print(json.dumps(summary[name], ensure_ascii=False), flush=True)
    np.savez_compressed(args.output / "trajectory.npz", **traces, candidate_planned_joints=candidate,
                        candidate_waypoint_path=goals, candidate_planned_tip=tips, button_marker=marker)
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    if args.video:
        render_video(model, trace, marker, len(candidate), package.dt, args.output / "全身及右手近景.mp4")
    print("全身仿真输出", args.output, flush=True)


if __name__ == "__main__":
    main()
