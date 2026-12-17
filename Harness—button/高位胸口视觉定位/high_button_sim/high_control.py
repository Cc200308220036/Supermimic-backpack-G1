"""High-button A480 control modules adapted from Harness-button-reference-push-v4.

Preserves SuperMimic training soft PD (match_right_arm_gains=True) and unifies
the end-effector TCP to `right_middle_fingertip`. Supports optional real-time
7-DOF gravity feedforward tau_g(q, R) (from Harness-button-soft-pd) through the
motor `support_torque` channel without double-counting during retreat.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.optimize import least_squares

SIM_DIR = Path(__file__).resolve().parent
V4_CTRL = SIM_DIR / "v4_ctrl/G1_work"
if str(V4_CTRL) not in sys.path:
    sys.path.insert(0, str(V4_CTRL))

from button_deployment.__main__ import Calibration, apply_button_calibration_prep, pelvis_positions
from button_deployment.press_kinematics import RecordedArm, make_waypoints
from button_deployment.reference_push import (
    ALIGN_TICKS,
    ALIGN_TOLERANCE,
    ARM,
    CONTACT_FORCE_N,
    CONTACT_FORCE_RATE_N_S,
    CONTACT_HOLD_S,
    CONTACT_PUSH_RATE_M_S,
    CONTACT_TARGET_TRAVEL_M,
    CONTACT_TICKS,
    CONTACT_TRAVEL_M,
    DQ_ARM,
    LIFT_ALIGN_RAMP_S,
    LIFT_ALIGN_S,
    N,
    PRESS_HOLD_S,
    PUSH_TIMEOUT_S,
    REALIGN_DISTANCE_M,
    REALIGN_ERROR_M,
    RESUME_ERROR_M,
    ReferencePush,
    WRIST_ROLL,
    WRIST_ROLL_SPEED_RAD_S,
    plan_reference,
)
from button_deployment.reference_retreat import HANDOVER_S, ReferenceRetreat, UNLOAD_S, WITHDRAWAL_S
from standing_handover_fixed import a483
from standing_handover_fixed.a483_reach import (
    APPROACH_CLEARANCE_M,
    MAX_ERROR_M,
    MIDDLE_TCP_SITE,
    RIGHT_ARM_JOINTS,
)
from standing_handover_fixed.control import smoothstep
from standing_handover_fixed.observe_robot import NAMES
from standing_handover_fixed.press_profile import BODY_JOINTS, PressGeometry, press_step_limit

HIGH_A480_RAMP_FRAMES = 36
HIGH_A480_PRESS_OFFSET = (0.020, 0.0, 0.0)
HIGH_STANDOFF_M = 0.135
HIGH_LIFT_START_FRAME = 50
HIGH_LIFT_STEP_RAD = 0.08
HIGH_POSE_WEIGHT = np.array([0.005, 0.022, 0.010, 0.005, 0.014, 0.014, 0.014], dtype=float)
HIGH_CONTINUITY_WEIGHT = 0.004
HIGH_ELBOW_WEIGHT = 0.14
HIGH_CONTACT_TRAVEL_M = 0.028
HIGH_CONTACT_TARGET_TRAVEL_M = 0.036
HIGH_CONTACT_FORCE_NET_N = 2.5
HIGH_CONTACT_MIN_GAP_M = -0.035
HIGH_AIR_OVERTRAVEL_M = 0.045
HIGH_BASELINE_MIN_GAP_M = 0.035
HIGH_BASELINE_CLAMP_N = (-6.0, 8.0)
# Inner soft-limit margins (deg) for right arm planning & online clamping (shoulder 2.5°, elbow 3.5°, wrist 5.0°)
# so soft PD momentum never trips the hard 0.0° check_feedback soft-limit boundary.
ARM_PLAN_MARGIN_RAD = np.deg2rad([2.5, 2.5, 2.5, 3.5, 5.0, 5.0, 5.0])
ARM_CMD_MARGIN_RAD = np.deg2rad([2.0, 2.0, 2.0, 3.0, 4.0, 4.0, 4.0])
WRIST_RETREAT_SPEED_RAD_S = 2.6
WRIST_LOCAL_IDXS = np.array([4, 5, 6], dtype=int)
GRAVITY_LIMIT_NM = np.array([10.0, 10.0, 10.0, 10.0, 4.0, 4.0, 4.0], dtype=float)
GRAVITY_GUARD_START_RAD = np.deg2rad(4.0)
GRAVITY_GUARD_ZERO_RAD = np.deg2rad(1.5)
TOTAL_FF_MARGIN_RATIO = 0.85


def world_from_level(base: np.ndarray) -> np.ndarray:
    forward = np.asarray(base[:2, 0], dtype=float).copy()
    length = float(np.linalg.norm(forward))
    if length < 1e-6:
        raise ValueError("骨盆前向水平投影过小")
    x, y = forward / length
    return np.array([[x, -y, 0.0], [y, x, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _apply_directional_guard(
    torque: np.ndarray,
    dist_lo: np.ndarray,
    dist_hi: np.ndarray,
    start_rad: float = GRAVITY_GUARD_START_RAD,
    zero_rad: float = GRAVITY_GUARD_ZERO_RAD,
) -> np.ndarray:
    """Attenuate outward feedforward torque near soft limits; preserve inward torque."""
    span = max(start_rad - zero_rad, 1e-6)
    scale_neg = np.clip((dist_lo - zero_rad) / span, 0.0, 1.0)
    scale_pos = np.clip((dist_hi - zero_rad) / span, 0.0, 1.0)
    return np.where(torque < 0.0, torque * scale_neg, torque * scale_pos)


class RealtimeArmGravity:
    """Real-time 7-DOF right-arm gravity torque tau_g(q, R) with directional limit guard."""

    def __init__(
        self,
        kinematics_model: mujoco.MjModel,
        *,
        scale: float = 1.0,
        limits_nm: np.ndarray = GRAVITY_LIMIT_NM,
    ) -> None:
        self.model = kinematics_model
        self.data = mujoco.MjData(kinematics_model)
        self.scale = float(scale)
        self.limits_nm = np.asarray(limits_nm, dtype=float)
        self._qpos_adr = np.array([kinematics_model.joint(n).qposadr.item() for n in NAMES], dtype=int)
        self._dof_adr = np.array([kinematics_model.joint(n).dofadr.item() for n in NAMES], dtype=int)
        self._arm_dofs = self._dof_adr[RIGHT_ARM_JOINTS]

    def torque_nm(
        self,
        q: np.ndarray,
        base_rotation: np.ndarray,
        *,
        weight: float = 1.0,
        lower_arm: np.ndarray | None = None,
        upper_arm: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.scale <= 0.0 or weight <= 0.0:
            return np.zeros(7, dtype=float)
        m, d = self.model, self.data
        d.qpos[:3] = 0.0
        mujoco.mju_mat2Quat(d.qpos[3:7], np.asarray(base_rotation, dtype=float).ravel())
        d.qpos[self._qpos_adr] = q
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        tau = float(weight) * self.scale * d.qfrc_bias[self._arm_dofs]
        tau = np.clip(tau, -self.limits_nm, self.limits_nm)
        if lower_arm is not None and upper_arm is not None:
            q_arm = np.asarray(q, dtype=float)[RIGHT_ARM_JOINTS]
            tau = _apply_directional_guard(tau, q_arm - lower_arm, upper_arm - q_arm)
        return tau


def load_high_a480_clip(package, npz_path: Path):
    """Load and calibrate high_button_push_001__A480 with fingertip TCP settings."""
    entry = Calibration(
        path=Path(npz_path),
        target=(0.423, 0.018, 0.572),
        press_frame=179,
        press_offset=HIGH_A480_PRESS_OFFSET,
        hold_frames=20,
        clearance_hold=20,
        ramp_frames=HIGH_A480_RAMP_FRAMES,
        limit_approach=True,
        play_arm_damping=(0.5, 0.5, 215, 25),
    )
    clip = a483.ActionReference(entry.path, package)
    ref_pelvis = pelvis_positions([(clip.q, clip.orientations[0])])[0]
    # Apply the exact same A480 standing/resampling calibration prep as button_deployment
    from button_deployment.__main__ import prepare_button_standing, resample_high_button

    prepare_button_standing(
        clip,
        package.dt,
        right_release=(58, 78),
        right_return=(209, 235),
        settle_frame=242,
    )
    resample_high_button(clip, package, 1.30)
    # Give right_elbow_joint a 3.5° inner margin inside soft_limits so A480 lowering never kisses -51.0°
    elbow_idx = NAMES.index("right_elbow_joint")
    el_lo = package.soft_limits[elbow_idx, 0] + ARM_PLAN_MARGIN_RAD[3]
    el_hi = package.soft_limits[elbow_idx, 1] - ARM_PLAN_MARGIN_RAD[3]
    q_el = clip.original_joints[:, elbow_idx]
    corr = np.clip(q_el, el_lo, el_hi) - q_el
    if np.any(corr != 0.0):
        clip.original_joints[:, elbow_idx] += corr
        clip.original_joints[:, len(NAMES) + elbow_idx] += np.gradient(corr, package.dt)
        clip.original_joints[-1, len(NAMES) + elbow_idx] = 0.0
    clip.joints = clip.original_joints
    clip.play_arm_damping = entry.play_arm_damping
    return entry, clip, ref_pelvis


def body_feedback_high(recorded: RecordedArm, positions: np.ndarray, weights: np.ndarray) -> np.ndarray:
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
        ground = (
            data.geom_xpos[soles, 2] - radius - np.abs(data.geom_xmat[soles, 8]) * half_length
        ).min()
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
        normal = arm_jacobian @ arm_jacobian.T + 0.0004 * np.eye(3)
        matrices[step] = -arm_jacobian.T @ np.linalg.solve(normal, body_jacobian)
    return matrices


def make_high_waypoints(marker, starting_path, entry, *, standoff_m: float = HIGH_STANDOFF_M):
    """Build natural A480 high-button waypoints preserving the human lift & lowering arcs.

    Unlike mid-button `make_waypoints` (which forces standoff=170 mm behind the target right in
    front of the head and starts lifting at frame 0), this keeps A480's quiet standing prefix
    (0..50), lifts along A480's forward-then-upward human arc to a comfortable 120 mm standoff,
    pushes along A480's natural forward pace, and lowers cleanly back along A480's arc.
    """
    center = entry.press_frame - 1
    first, last = center - entry.hold_frames, center + entry.hold_frames
    align = first - 2 * entry.clearance_hold
    withdraw = last + 24
    back = withdraw + 10
    start = min(HIGH_LIFT_START_FRAME, align - entry.clearance_hold)
    finish = min(len(starting_path) - 1, 310)
    release = finish - entry.clearance_hold
    if not (0 < start < align < first <= last < withdraw < back < release < finish < len(starting_path)):
        raise ValueError("高位参考帧长度不足以排入自然抬手、平推和收手")

    frames = np.arange(len(starting_path))
    blend = smoothstep((frames - start) / entry.clearance_hold)
    blend *= smoothstep((finish - frames) / (finish - release))
    goals = starting_path.copy()

    standoff = marker - np.array([standoff_m, 0.0, 0.0])
    pressed = marker + np.array([entry.press_offset[0], 0.0, 0.0])

    # Lift: preserve A480's natural forward-then-upward human arc, keeping X <= standoff[0]
    t_lift = smoothstep((frames[start : align + 1] - start) / (align - start))
    goals[start : align + 1] = starting_path[start : align + 1] + t_lift[:, None] * (
        standoff - starting_path[align]
    )
    goals[start : align + 1, 0] = np.minimum(goals[start : align + 1, 0], standoff[0])

    # Push: match A480's natural forward pace so the arm extends smoothly instead of lingering near head
    ox = starting_path[align : first + 1, 0]
    span_x = max(float(ox[-1] - ox[0]), 1e-4)
    s_nat = np.maximum.accumulate(np.clip((ox - ox[0]) / span_x, 0.0, 1.0))
    s_lin = (frames[align : first + 1] - align) / (first - align)
    t_push = 0.7 * s_nat + 0.3 * smoothstep(s_lin)
    t_push[0], t_push[-1] = 0.0, 1.0
    goals[align : first + 1] = standoff + t_push[:, None] * (pressed - standoff)

    goals[first : last + 1] = pressed

    t_ret = smoothstep((frames[last : withdraw + 1] - last) / (withdraw - last))
    goals[last : withdraw + 1] = pressed + t_ret[:, None] * (standoff - pressed)

    goals[withdraw : back + 1] = standoff
    t_low = smoothstep((frames[back : finish + 1] - back) / (finish - back))
    goals[back : finish + 1] = starting_path[back : finish + 1] + (1.0 - t_low[:, None]) * (
        standoff - starting_path[back]
    )
    goals[back : finish + 1, 0] = np.minimum(goals[back : finish + 1, 0], standoff[0])

    return goals, blend, (start, align, align, first, last, withdraw, finish), back


def solve_high_arm(
    recorded: RecordedArm,
    measured_arm: np.ndarray,
    command_arm: np.ndarray,
    goals: np.ndarray,
    blend: np.ndarray,
    limits: np.ndarray,
    step: float,
    span,
    *,
    lift_step: float = HIGH_LIFT_STEP_RAD,
    elbow_reference: np.ndarray | None = None,
) -> np.ndarray:
    """Posture-regularized high-button IK preserving A480's natural shoulder-roll & elbow posture."""
    start, lifted, *_, finish = span
    arm = command_arm.copy()
    elbow_ref = command_arm if elbow_reference is None else elbow_reference
    identity = np.eye(len(RIGHT_ARM_JOINTS))
    lift_inc = min(float(lift_step), float(step))
    for i in range(start + 1, finish):
        recorded.data.qpos[:] = recorded.poses[i]
        preferred = command_arm[i] + blend[i] * (measured_arm[i] - command_arm[i])
        carried = arm[i - 1] + command_arm[i] - command_arm[i - 1]
        return_budget = (finish - i) * step
        lower, upper = limits[i].T
        inc = lift_inc if i <= lifted else step
        minimum = np.maximum.reduce([lower, arm[i - 1] - inc, command_arm[finish] - return_budget])
        maximum = np.minimum.reduce([upper, arm[i - 1] + inc, command_arm[finish] + return_budget])
        if np.any(minimum >= maximum):
            raise ValueError(f"第 {i + 1} 帧的高位右臂位置、速度或力矩范围没有公共解")

        ew = float(HIGH_ELBOW_WEIGHT * blend[i])
        if ew > 0.0:
            recorded.hand_at(elbow_ref[i])
            elbow_target = recorded.data.xanchor[recorded.elbow].copy()

        def residual(q):
            tip = recorded.hand_at(q)
            err = np.r_[
                tip - goals[i],
                (q - preferred) * HIGH_POSE_WEIGHT,
                (q - carried) * HIGH_CONTINUITY_WEIGHT,
            ]
            if ew > 0.0:
                err = np.r_[err, ew * (recorded.data.xanchor[recorded.elbow] - elbow_target)]
            return err

        def jacobian(q):
            tip = recorded.hand_at(q)
            mujoco.mj_comPos(recorded.model, recorded.data)
            mujoco.mj_jac(recorded.model, recorded.data, recorded.jacobian, None, tip, recorded.body)
            rows = [
                recorded.jacobian[:, recorded.dofs],
                HIGH_POSE_WEIGHT[:, None] * identity,
                HIGH_CONTINUITY_WEIGHT * identity,
            ]
            if ew > 0.0:
                mujoco.mj_jac(
                    recorded.model,
                    recorded.data,
                    recorded.jacobian,
                    None,
                    recorded.data.xanchor[recorded.elbow],
                    recorded.elbow_body,
                )
                rows.append(ew * recorded.jacobian[:, recorded.dofs])
            return np.vstack(rows)

        initial = np.clip(carried, minimum, maximum)
        result = least_squares(
            residual,
            initial,
            jac=jacobian,
            bounds=(minimum, maximum),
            max_nfev=40,
            ftol=1e-7,
            xtol=1e-7,
            gtol=1e-8,
        )
        if not np.isfinite(result.x).all():
            raise ValueError(f"第 {i + 1} 帧的高位右臂逆运动学产生异常数值")
        arm[i] = result.x
    return arm


def plan_high_reference(entry, clip, package, anchor_base, press, kinematics_path):
    """Build natural A480 ReferencePush right-arm reference & per-frame face Jacobians."""
    original = clip.original_joints
    orientation = clip.heading_for(anchor_base) @ clip.orientations
    kin = RecordedArm(original[:, :N], orientation, anchor_base, kinematics_path=kinematics_path)
    target = press["staged_approach"]["target"]
    goals, weights, span, _ = make_high_waypoints(target, kin.positions(original[:, ARM]), entry)
    start, _, align, first, last, withdraw, _ = span
    guarded_limits = np.column_stack((
        package.soft_limits[ARM, 0] + ARM_PLAN_MARGIN_RAD,
        package.soft_limits[ARM, 1] - ARM_PLAN_MARGIN_RAD,
    ))
    limits = np.broadcast_to(guarded_limits, (len(original), len(ARM), 2))
    angles = solve_high_arm(
        kin,
        press["position"],
        original[:, ARM],
        goals,
        weights,
        limits,
        package.motor.step_limit,
        span,
        lift_step=HIGH_LIFT_STEP_RAD,
        elbow_reference=original[:, ARM],
    )
    tip = kin.positions(angles)
    face_error = np.linalg.norm(tip[align : withdraw + 1, 1:] - target[1:], axis=1)
    press_error = np.linalg.norm(tip[first : last + 1] - goals[first : last + 1], axis=1)
    if max(face_error.max(), press_error.max()) > ALIGN_TOLERANCE:
        raise ValueError("SuperMimic 高位右臂参考的指尖规划误差超过 10 毫米")

    lift_start = max(start, align - round(LIFT_ALIGN_S / package.dt))
    lift_ramp = LIFT_ALIGN_RAMP_S / package.dt
    matrices = np.zeros((len(original), len(ARM), 3))
    for frame in range(lift_start, withdraw):
        kin.data.qpos[:] = kin.poses[frame]
        point = kin.hand_at(angles[frame])
        mujoco.mj_comPos(kin.model, kin.data)
        mujoco.mj_jac(kin.model, kin.data, kin.jacobian, None, point, kin.body)
        jacobian = kin.jacobian[:, kin.dofs]
        fade = smoothstep((frame - lift_start) / lift_ramp)
        fade *= 1.0 - smoothstep((frame - last) / (withdraw - last))
        matrices[frame] = fade * jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + 0.015**2 * np.eye(3), np.eye(3)
        )
    joints = original.copy()
    joints[:, ARM] = angles
    joints[:, DQ_ARM] = np.gradient(angles, package.dt, axis=0)
    joints[np.ix_([0, len(joints) - 1], DQ_ARM)] = 0.0
    press["reference_push"] = {
        "alignment_goal": goals[align],
        "maps": matrices,
        "last_press": last,
        "alignment_pose": kin.poses[align],
        "press_x": float(tip[first, 0]),
        "lift_start": lift_start,
        "lift_tip": tip[: align + 1],
    }
    return joints


class HighPressPlanner:
    """Recompute high-button A480 right-arm profile from anchor pose using fingertip TCP."""

    def __init__(self, clip, kinematics_path: Path):
        self.kinematics_path = Path(kinematics_path)
        n = len(NAMES)
        q0 = clip.original_joints[0, :n]
        R0 = clip.orientations[0]
        self.joint_delta = clip.original_joints[:, :n] - q0
        self.rotation_delta = R0.T @ clip.orientations
        self.source = "high_button_push_001__A480_reference"

    def profile(self, entry, joints, package, anchor_q, anchor_base, target_m, *, reference_arm):
        expected_q = np.clip(anchor_q + self.joint_delta, *package.soft_limits.T)
        expected_base = anchor_base @ self.rotation_delta
        recorded = RecordedArm(
            expected_q, expected_base, anchor_base, kinematics_path=self.kinematics_path,
            tcp_site=MIDDLE_TCP_SITE,
        )
        original_arm = joints[:, RIGHT_ARM_JOINTS]
        original_hand = recorded.positions(original_arm)
        goals, weights, span, back = make_high_waypoints(target_m, original_hand, entry)
        start, lifted, aligned, first, last, withdrawn, finish = span
        motor = package.motor
        guarded_arm_limits = np.column_stack((
            package.soft_limits[RIGHT_ARM_JOINTS, 0] + ARM_PLAN_MARGIN_RAD,
            package.soft_limits[RIGHT_ARM_JOINTS, 1] - ARM_PLAN_MARGIN_RAD,
        ))
        limits = np.broadcast_to(
            guarded_arm_limits, (len(joints), len(RIGHT_ARM_JOINTS), 2)
        )
        arm = solve_high_arm(
            recorded,
            expected_q[:, RIGHT_ARM_JOINTS],
            original_arm,
            goals,
            weights,
            limits,
            motor.step_limit,
            span,
            lift_step=HIGH_LIFT_STEP_RAD,
            elbow_reference=reference_arm,
        )
        hand = recorded.positions(arm)
        close = slice(aligned, withdrawn + 1)
        hold = slice(first, last + 1)
        error = float(np.linalg.norm(hand[close] - goals[close], axis=1).max())
        press_error = float(np.linalg.norm(hand[hold] - goals[hold], axis=1).max())
        face_error = float(np.linalg.norm(hand[close, 1:] - target_m[1:], axis=1).max())
        beyond = hand[:, 0] >= target_m[0]
        forward = np.flatnonzero(~beyond[:-1] & beyond[1:])
        backward = np.flatnonzero(beyond[:-1] & ~beyond[1:])
        if (
            press_error > MAX_ERROR_M
            or face_error > MAX_ERROR_M
            or beyond[0]
            or beyond[-1]
            or len(forward) != 1
            or len(backward) != 1
            or not aligned <= forward[0] < first <= last <= backward[0] < withdrawn
        ):
            raise ValueError(
                f"高位右臂重算停留误差 {1000*press_error:.1f} mm，键面误差 {1000*face_error:.1f} mm，或未按顺序通过键面"
            )
        if np.abs(np.diff(arm, axis=0)).max() > motor.step_limit + 1e-8:
            raise ValueError("高位右臂重算轨迹角速度超限")

        heading = world_from_level(anchor_base)
        geometry = PressGeometry(recorded.model)
        planned_q = expected_q.copy()
        planned_q[:, RIGHT_ARM_JOINTS] = arm
        surface = np.array(
            [geometry.measure(q, heading.T @ base)[1] for q, base in zip(planned_q, expected_base, strict=True)]
        )
        clearance = target_m[0] - surface
        before = float(clearance[: aligned + 1].min())
        after = float(clearance[withdrawn:].min())
        height_error = float(np.max(np.abs(hand[lifted : back + 1, 2] - target_m[2])))
        if min(before, after) < APPROACH_CLEARANCE_M or height_error > MAX_ERROR_M:
            raise ValueError(
                f"高位抬手/收手净距 {1000*min(before,after):.1f} mm，平移高度误差 {1000*height_error:.1f} mm"
            )

        payload = {
            "staged_approach": {
                "steps": [lifted, aligned, first, withdrawn, back],
                "target": np.asarray(target_m, dtype=float).copy(),
                "anchor_yaw": float(np.arctan2(heading[1, 0], heading[0, 0])),
                "lift_height": goals[: aligned + 1, 2].copy(),
            },
            "position": arm,
            "blend": weights,
            "body": expected_q[:, BODY_JOINTS],
            "base": expected_base,
            "feedback": body_feedback_high(recorded, arm, weights),
        }
        info = {
            "body_motion_source": self.source,
            "lift_start_frame": start + 1,
            "lifted_frame": lifted + 1,
            "alignment_frame": aligned + 1,
            "withdrawn_frame": withdrawn + 1,
            "lower_after_frame": back + 1,
            "finish_frame": finish + 1,
            "lift_clearance_mm": 1000.0 * before,
            "return_clearance_mm": 1000.0 * after,
            "horizontal_travel_height_error_mm": 1000.0 * height_error,
            "press_frames": [first + 1, last + 1],
            "max_waypoint_error_mm": 1000.0 * error,
            "max_press_error_mm": 1000.0 * press_error,
            "max_face_error_mm": 1000.0 * face_error,
            "target_xyz_m": target_m.tolist(),
            "press_extension_mm": 1000.0 * entry.press_offset[0],
        }
        return payload, info


def plan_high_a480_target(entry, clip, ref_pelvis, package, anchor_pose, target_xyz_anchor, kinematics_path: Path):
    """End-to-end high-button planning from anchor horizontal pelvis XYZ to ReferencePush payload."""
    anchor_q, anchor_base = anchor_pose
    point = np.asarray(target_xyz_anchor, dtype=float)
    anchor_pelvis = pelvis_positions([(anchor_q, anchor_base)])[0]
    target_foot = anchor_pelvis + point

    high_planner = HighPressPlanner(clip, kinematics_path)
    press, report = high_planner.profile(
        entry,
        clip.original_joints,
        package,
        anchor_q,
        anchor_base,
        target_foot,
        reference_arm=clip.original_joints[:, RIGHT_ARM_JOINTS],
    )
    joints = plan_high_reference(entry, clip, package, anchor_base, press, kinematics_path)
    report["reference_push"] = True
    report["tcp_site"] = MIDDLE_TCP_SITE
    report["anchor_target_m"] = point.tolist()
    report["foot_relative_target_m"] = target_foot.tolist()
    report["height_above_ground_m"] = float(target_foot[2])
    return joints, press, report


class HighReferenceRetreat(ReferenceRetreat):
    """ReferenceRetreat with monotonic RL withdrawal preview and bounded support."""

    def __init__(self, press, clip, q, base):
        super().__init__(press, clip, q, base)
        self.distance = max(0.0, APPROACH_CLEARANCE_M + 0.035 - (press.target[0] - self._init_front(q, base)))
        # Anchor the RL arm reference seamlessly at the release pose so an early
        # trigger (e.g. hard wall or cap contact during loading) never pulls toward a stale
        # approach frame or pushes forward into the obstacle.
        if press.loading:
            self.arm_start = np.clip(q[ARM].copy(), press.limits[:, 0], press.limits[:, 1])
            inc_joints = self.incoming[0].copy()
            inc_joints[:, ARM] = self.arm_start
            inc_joints[:, N + ARM] = 0.0
            self.incoming = (inc_joints, self.incoming[1])
        else:
            self.arm_start = self.incoming[0][0, ARM].copy()
        self.arm_end = clip.joints[self.last, ARM].copy()
        self.arm_travel = self.arm_end - self.arm_start
        self._last_retreat_grav = np.zeros(len(ARM), dtype=float)

    def _init_front(self, q, base):
        _, front = self.press.geometry.measure(q, self.press.from_world @ base)
        return float(front)

    def withdrawal_preview(self):
        clip = self.clip
        cycles = self.press.withdrawal_cycles
        unit = np.minimum((self.press.withdrawal_tick + clip.offsets) / cycles, 1.0)
        progress = smoothstep(unit)
        rate = 30.0 * unit**2 * (1.0 - unit) ** 2 / (cycles * self.press.dt)
        joints = np.empty((len(clip.offsets), clip.joints.shape[1]), dtype=float)
        velocity_offset = clip.joints.shape[1] // 2
        joints[:, ARM] = self.arm_start + progress[:, None] * self.arm_travel
        joints[:, velocity_offset + ARM] = rate[:, None] * self.arm_travel
        joints[:, self.other] = self.start + progress[:, None] * self.travel
        joints[:, velocity_offset + self.other] = rate[:, None] * self.travel
        return joints, self.rotations(progress).as_matrix()

    def _guard_total(self, q, torque):
        q_arm = np.asarray(q, dtype=float)[ARM]
        lo = self.press.raw_soft_limits[:, 0]
        hi = self.press.raw_soft_limits[:, 1]
        guarded = _apply_directional_guard(
            torque, q_arm - lo, hi - q_arm, start_rad=np.deg2rad(10.0), zero_rad=np.deg2rad(3.0)
        )
        cap = TOTAL_FF_MARGIN_RATIO * self.press.motor.torque_limit[ARM]
        return np.clip(guarded, -cap, cap)

    def rl_support(self, step, q, base):
        """Smooth pressing-torque unload + gentle bounded height-hold for RL-driven retreat.

        Because SuperMimic RL natively compensates arm gravity via its policy PD offset,
        we do NOT stack 100% tau_g on top of RL commands (which double-counts gravity on
        real G1 and whips the shoulder overhead). Optional gravity_ff_retreat defaults to 0.
        """
        press = self.press
        if step > self.last:
            weight = 1.0 - smoothstep((step - self.last) / self.handover_frames)
            press.last_gravity_ff_nm = weight * self._last_retreat_grav
            return self._guard_total(q, weight * self.last_retreat_support)

        geo = press.geometry
        anchored_base = press.from_world @ base
        tip, _ = geo.measure(q, anchored_base)
        velocity_yz = (tip[1:] - self.last_tip_yz) / press.dt
        self.tip_velocity_yz = 0.65 * self.tip_velocity_yz + 0.35 * velocity_yz
        self.last_tip_yz = tip[1:].copy()

        mujoco.mj_comPos(geo.model, geo.data)
        mujoco.mj_jacSite(geo.model, geo.data, geo.jacobian, None, geo.tcp)
        jacobian = geo.jacobian[:, geo.arm_dofs]

        dz = float(self.tip[2] - tip[2])
        vz = float(self.tip_velocity_yz[1])
        hold_z_force = float(np.clip(150.0 * dz - 10.0 * vz, -4.0, 9.0))
        hold_tau = jacobian[2] * hold_z_force

        if step >= self.last and press.clearance is not None and press.clearance < APPROACH_CLEARANCE_M:
            deficit_x = APPROACH_CLEARANCE_M + 0.010 - press.clearance
            pull_x_force = float(np.clip(-120.0 * deficit_x, -5.0, 0.0))
            hold_tau = hold_tau + jacobian[0] * pull_x_force

        hold_tau = np.clip(hold_tau, -3.0, 3.0)

        opt_grav = np.zeros(len(ARM), dtype=float)
        if press.rt_gravity_retreat is not None and press.gravity_ff_retreat > 0.0:
            start_scale = press.gravity_ff_loading if press.loading else press.gravity_ff_scale
            scale_blend = start_scale + self.unload_blend * (press.gravity_ff_retreat - start_scale)
            opt_grav = press.rt_gravity_retreat.torque_nm(
                q,
                base,
                weight=scale_blend / max(press.gravity_ff_retreat, 1e-6),
                lower_arm=press.raw_soft_limits[:, 0],
                upper_arm=press.raw_soft_limits[:, 1],
            )
        self._last_retreat_grav = opt_grav.copy()
        press.last_gravity_ff_nm = opt_grav.copy()

        unload = (1.0 - self.unload_blend) * self.pressing_torque
        total = self._guard_total(q, unload + self.unload_blend * hold_tau + opt_grav)
        self.last_retreat_support = total.copy()
        return total

    def motor_support(self, step, raw, q, base, support):
        """Legacy kinematic retreat support path (only used when rl_retreat=False)."""
        press = self.press
        if press.rt_gravity_retreat is None or press.gravity_ff_retreat <= 0.0:
            if step <= self.last and press.withdrawal_tick >= press.withdrawal_cycles and press.return_gravity is None:
                saved_tick = press.withdrawal_tick
                press.withdrawal_tick = max(0, press.withdrawal_cycles - 6)
                try:
                    out = super().motor_support(step, raw, q, base, support)
                finally:
                    press.withdrawal_tick = saved_tick
                return self._guard_total(q, out)
            return self._guard_total(q, super().motor_support(step, raw, q, base, support))

        if step > self.last:
            weight = 1.0 - smoothstep((step - self.last) / self.handover_frames)
            press.last_gravity_ff_nm = weight * self._last_retreat_grav
            return self._guard_total(q, support + weight * self.last_retreat_support)

        saved_rg = press.return_gravity
        press.return_gravity = True
        try:
            retreat_tau = super().motor_support(step, raw, q, base, np.zeros_like(support))
        finally:
            press.return_gravity = saved_rg

        start_scale = press.gravity_ff_loading if press.loading else press.gravity_ff_scale
        scale_blend = start_scale + self.unload_blend * (
            press.gravity_ff_retreat - start_scale
        )
        raw_unit_g = press.rt_gravity_retreat.torque_nm(
            q,
            base,
            weight=scale_blend / max(press.gravity_ff_retreat, 1e-6),
            lower_arm=press.raw_soft_limits[:, 0],
            upper_arm=press.raw_soft_limits[:, 1],
        )
        self._last_retreat_grav = raw_unit_g.copy()
        press.last_gravity_ff_nm = raw_unit_g.copy()
        total = self._guard_total(q, retreat_tau + raw_unit_g)
        self.last_retreat_support = total - support
        return total


class HighReferencePush(ReferencePush):
    """High-button ReferencePush with RL-driven retreat and online force baseline tare."""

    def __init__(
        self,
        profile,
        frames,
        motor,
        threshold,
        *,
        joints,
        package,
        gravity_ff_scale: float = 0.0,
        gravity_ff_retreat: float | None = 0.0,
        gravity_ff_loading: float | None = None,
        rl_retreat: bool = True,
        **options,
    ):
        super().__init__(profile, frames, motor, threshold, joints=joints, package=package, **options)
        self.rl_retreat = bool(rl_retreat)
        self.raw_soft_limits = package.soft_limits[ARM].copy()
        # Inner soft-limit margin on online reference & command targets to prevent 0.1° dynamic overshoot trips
        self.limits = np.column_stack((
            package.soft_limits[ARM, 0] + ARM_CMD_MARGIN_RAD,
            package.soft_limits[ARM, 1] - ARM_CMD_MARGIN_RAD,
        ))
        self.gravity_ff_scale = float(gravity_ff_scale)
        self.gravity_ff_retreat = (
            self.gravity_ff_scale if gravity_ff_retreat is None else float(gravity_ff_retreat)
        )
        self.gravity_ff_loading = (
            self.gravity_ff_scale if gravity_ff_loading is None else float(gravity_ff_loading)
        )
        self.rt_gravity = (
            RealtimeArmGravity(self.geometry.model, scale=self.gravity_ff_scale)
            if self.gravity_ff_scale > 0.0
            else None
        )
        self.rt_gravity_loading = (
            RealtimeArmGravity(self.geometry.model, scale=self.gravity_ff_loading)
            if self.gravity_ff_loading > 0.0
            else None
        )
        self.rt_gravity_retreat = (
            RealtimeArmGravity(self.geometry.model, scale=self.gravity_ff_retreat)
            if self.gravity_ff_retreat > 0.0
            else None
        )
        self.last_gravity_ff_nm = np.zeros(len(ARM), dtype=float)
        self._current_step = 0
        # Online free-space reaction force baseline tare (removes real-robot high-arm model bias)
        self.force_baseline_n = 0.0
        self.force_baseline_samples = 0
        self.raw_force_n: float | None = None
        self.net_force_n: float | None = None
        # Overhead shoulder guard & smooth velocity state captured at the instant of release
        self.release_sp_cmd: float | None = None
        self.retreat_wait_ticks = 0
        self._retreat_cmd_vel: np.ndarray | None = None

    def take_sample(self, step, force, tick, *, hand_gap_m):
        from standing_handover_fixed.press_force import ContactReturn

        if force is not None and np.isfinite(force):
            raw_force = float(force)
        else:
            raw_force = None
        self.raw_force_n = raw_force

        if (
            self.open
            and not self.released
            and not self.loading
            and raw_force is not None
            and hand_gap_m is not None
            and hand_gap_m > HIGH_BASELINE_MIN_GAP_M
        ):
            self.force_baseline_samples += 1
            alpha = 0.35 if self.force_baseline_samples <= 5 else 0.18
            updated = self.force_baseline_n + alpha * (raw_force - self.force_baseline_n)
            self.force_baseline_n = float(
                np.clip(updated, HIGH_BASELINE_CLAMP_N[0], HIGH_BASELINE_CLAMP_N[1])
            )

        if raw_force is None:
            net_force = None
        elif self.force_baseline_samples > 0:
            net_force = float(raw_force - self.force_baseline_n)
        else:
            net_force = raw_force
        self.net_force_n = net_force

        if net_force is not None:
            self.filtered_force += 0.24 * (net_force - self.filtered_force)

        if self.open and not self.released and not self.loading and self.align < step <= self.last:
            contact = (
                hand_gap_m is not None
                and HIGH_CONTACT_MIN_GAP_M <= hand_gap_m <= REALIGN_DISTANCE_M
                and net_force is not None
                and net_force >= HIGH_CONTACT_FORCE_NET_N
            )
            self.contact_ticks = self.contact_ticks + 1 if contact else 0
            if self.contact_ticks >= CONTACT_TICKS:
                self.loading = True
                self.rate = 0.0

        was_released = self.released
        ContactReturn.take_sample(self, step, net_force, tick, hand_gap_m=hand_gap_m)
        if not was_released and self.released and self.release_sp_cmd is None:
            self.release_sp_cmd = float(self.motor.previous[ARM[0]])

    def abort(self, step, reason):
        super().abort(step, reason)
        if self.release_sp_cmd is None:
            self.release_sp_cmd = float(self.motor.previous[ARM[0]])

    def reference_metrics(self):
        metrics = super().reference_metrics()
        metrics["force_baseline_n"] = self.force_baseline_n
        metrics["force_baseline_samples"] = self.force_baseline_samples
        metrics["raw_force_n"] = self.raw_force_n
        metrics["net_force_n"] = self.net_force_n
        metrics["rl_retreat"] = self.rl_retreat
        return metrics

    def waiting_for(self, step, q, base):
        self._current_step = int(step)
        if self.released:
            if self.release_sp_cmd is None:
                self.release_sp_cmd = float(self.motor.previous[ARM[0]])
            if step > self.withdraw:
                # Already passed the withdrawal clearance gate; never deadlock during lowering.
                tip, front = self.geometry.measure(q, self.from_world @ base)
                self.error = tip - self.target
                self.clearance = float(self.target[0] - front)
                return None
            wait = super().waiting_for(step, q, base)
            if step == self.withdraw and self.withdrawal_tick >= self.withdrawal_cycles and wait is not None:
                self.retreat_wait_ticks += 1
                if self.retreat_wait_ticks >= round(1.5 / self.dt) and (
                    self.clearance is None or self.clearance >= 0.055
                ):
                    return None
            return wait

        # Check air-push overtravel before super().waiting_for so empty air cleanly retreats
        # without drifting past the virtual plane into false triggers.
        if self.open and not self.loading:
            tip, front = self.geometry.measure(q, self.from_world @ base)
            if np.isfinite(tip).all() and (tip[0] - self.target[0]) > HIGH_AIR_OVERTRAVEL_M:
                self.error = tip - self.target
                self.clearance = float(self.target[0] - front)
                self.abort(step, "空推超过虚拟键面45mm未遇阻力，自动平滑撤离")
                return "平滑撤离"

        # Allow slightly longer contact advance (28 mm) to cover 20 mm spring stroke + hard-stop ramp
        import button_deployment.reference_push as rp

        saved_travel, saved_target_travel = rp.CONTACT_TRAVEL_M, rp.CONTACT_TARGET_TRAVEL_M
        rp.CONTACT_TRAVEL_M = HIGH_CONTACT_TRAVEL_M
        rp.CONTACT_TARGET_TRAVEL_M = HIGH_CONTACT_TARGET_TRAVEL_M
        try:
            return super().waiting_for(step, q, base)
        finally:
            rp.CONTACT_TRAVEL_M = saved_travel
            rp.CONTACT_TARGET_TRAVEL_M = saved_target_travel

    def arm_target(self, step, raw, q, base, previous):
        if self.released and step <= self.withdraw:
            if self.release_position is None:
                geometry = self.geometry
                anchored_base = self.from_world @ base
                tip, front = geometry.measure(q, anchored_base)
                clearance = self.target[0] - front
                self.release_position = tip
                self.release_attitude = geometry.wrist_attitude()
                self.retreat_distance = max(0.0, APPROACH_CLEARANCE_M + 0.035 - clearance)
        return super().arm_target(step, raw, q, base, previous)

    def reference_input(self, clip, step, q, base):
        self._current_step = int(step)
        self.clip = clip
        if self.open and self.slerp is None:
            from scipy.spatial.transform import Rotation, Slerp

            self.slerp = Slerp(np.arange(len(self.joints)), Rotation.from_matrix(clip.aligned))
        if self.released:
            if self.retreat is None:
                self.retreat = HighReferenceRetreat(self, clip, q, base)
            return self.retreat if step < self.retreat.end else None
        return self

    def _guard_support(self, q, torque_arm):
        q_arm = np.asarray(q, dtype=float)[ARM]
        lo = self.raw_soft_limits[:, 0]
        hi = self.raw_soft_limits[:, 1]
        guarded = _apply_directional_guard(
            torque_arm, q_arm - lo, hi - q_arm, start_rad=np.deg2rad(10.0), zero_rad=np.deg2rad(3.0)
        )
        cap = TOTAL_FF_MARGIN_RATIO * self.motor.torque_limit[ARM]
        return np.clip(guarded, -cap, cap)

    def retreat_support(self, step, raw, q, base, previous):
        """RL-driven retreat shaping & bounded support torque (replaces kinematic ContactReturn)."""
        if self.release_sp_cmd is None:
            self.release_sp_cmd = float(previous[ARM[0]])
        if self._retreat_cmd_vel is None:
            self._retreat_cmd_vel = np.zeros(len(ARM), dtype=float)

        # Never allow shoulder pitch command to whip further overhead than release pose (-4 deg headroom)
        sp_floor = max(float(self.limits[0, 0]), self.release_sp_cmd - np.deg2rad(4.0))
        target_arm = np.clip(raw[ARM], self.limits[:, 0], self.limits[:, 1])
        if target_arm[0] < sp_floor:
            target_arm[0] = sp_floor

        # Smooth 7-DOF velocity & acceleration limiting eliminates release-tick jump and
        # prevents fast A480 gravity-assisted lowering from exceeding the 5 rad/s safety guard.
        speed_limit = (
            np.array([1.6, 1.6, 1.8, 2.0, 2.4, 2.4, 2.4], dtype=float)
            if step <= self.withdraw
            else np.array([1.8, 1.8, 2.0, 2.2, 2.4, 2.4, 2.4], dtype=float)
        )
        max_dv = (speed_limit / 0.16) * self.dt
        dist = target_arm - previous[ARM]
        des_vel = np.clip(dist / self.dt, -speed_limit, speed_limit)
        next_vel = np.clip(des_vel, self._retreat_cmd_vel - max_dv, self._retreat_cmd_vel + max_dv)
        travel = np.clip(next_vel * self.dt, np.minimum(dist, 0.0), np.maximum(dist, 0.0))
        shaped = np.clip(previous[ARM] + travel, self.limits[:, 0], self.limits[:, 1])
        if shaped[0] < sp_floor:
            shaped[0] = sp_floor
        raw[ARM] = shaped
        self._retreat_cmd_vel = (shaped - previous[ARM]) / self.dt

        support = np.zeros(N, dtype=float)
        if self.retreat is not None and step <= self.retreat.end:
            support[ARM] = self.retreat.rl_support(step, q, base)
        else:
            self.last_gravity_ff_nm[:] = 0.0
        return support

    def approach_support(self, q, base):
        support = super().approach_support(q, base)
        self.last_gravity_ff_nm[:] = 0.0
        if self.released:
            return support
        if self.loading and self.rt_gravity_loading is not None:
            ramp = smoothstep(self.load_ticks / 5.0)
            scale_now = self.gravity_ff_scale + ramp * (self.gravity_ff_loading - self.gravity_ff_scale)
            tau_g = self.rt_gravity_loading.torque_nm(
                q,
                base,
                weight=scale_now / max(self.gravity_ff_loading, 1e-6),
                lower_arm=self.raw_soft_limits[:, 0],
                upper_arm=self.raw_soft_limits[:, 1],
            )
            self.last_gravity_ff_nm = tau_g.copy()
            support[ARM] = self._guard_support(q, support[ARM] + tau_g)
            return support
        if self.rt_gravity is not None:
            w = float(self.blend[min(self._current_step, len(self.blend) - 1)])
            tau_g = self.rt_gravity.torque_nm(
                q,
                base,
                weight=w,
                lower_arm=self.raw_soft_limits[:, 0],
                upper_arm=self.raw_soft_limits[:, 1],
            )
            self.last_gravity_ff_nm = tau_g.copy()
            support[ARM] = self._guard_support(q, support[ARM] + tau_g)
            return support
        support[ARM] = self._guard_support(q, support[ARM])
        return support

    def shape_approach(self, raw, q, base):
        super().shape_approach(raw, q, base)
        # Clamp right-arm command with inner margin & keep wrist speeds well inside 5 rad/s limit
        raw[ARM] = np.clip(raw[ARM], self.limits[:, 0], self.limits[:, 1])
        prev_w = self.motor.previous[ARM[WRIST_LOCAL_IDXS]]
        inc_w = WRIST_RETREAT_SPEED_RAD_S * self.dt
        raw[ARM[WRIST_LOCAL_IDXS]] = np.clip(raw[ARM[WRIST_LOCAL_IDXS]], prev_w - inc_w, prev_w + inc_w)

    def shape_right_arm(self, step, raw, previous, now_ns, support, *, q=None, base=None, arm_request=None):
        if self.retreat is not None and step > self.retreat.end:
            self.last_gravity_ff_nm[:] = 0.0
        support, velocity = super().shape_right_arm(
            step, raw, previous, now_ns, support, q=q, base=base, arm_request=arm_request
        )
        # Enforce inner soft-limit margin & wrist speed limit during retreat/lowering too
        raw[ARM] = np.clip(raw[ARM], self.limits[:, 0], self.limits[:, 1])
        prev_w = previous[ARM[WRIST_LOCAL_IDXS]]
        inc_w = WRIST_RETREAT_SPEED_RAD_S * self.dt
        raw[ARM[WRIST_LOCAL_IDXS]] = np.clip(raw[ARM[WRIST_LOCAL_IDXS]], prev_w - inc_w, prev_w + inc_w)
        return support, velocity
