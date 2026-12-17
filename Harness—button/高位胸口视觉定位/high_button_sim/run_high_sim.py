#!/usr/bin/env python3
"""Whole-body closed-loop MuJoCo simulation for G1 High-Button (A480 + ReferencePush).

Compares:
  - Scheme A: Pure A480 + ReferencePush (training soft PD, match_right_arm_gains=True)
  - Scheme B: Scheme A + real-time 7-DOF gravity feedforward tau_g(q, R) via support_torque
              (evaluated at 50% and 100% scale, with zero double-counting during retreat)

Covers real high-button height (Z_gnd ~ 1.31 m / Z_pelvis ~ +0.52..+0.58 m),
multi-axis X/Y/Z offsets, spring cap, rigid hard wall, empty air push, and
real-robot equivalent right-arm joint resistance [0.73, 0.47, 0.87, 0.49, 0.10, 0.08, 0.08] Nm.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

SIM_DIR = Path(__file__).resolve().parent
WS_ROOT = SIM_DIR.parents[2]  # /home/jeir/cyw/SuperMimic_ws
V4_G1_WORK = SIM_DIR / "v4_ctrl/G1_work"
V4_CKPT = SIM_DIR / "v4_ctrl/checkpoint_test"
RESULTS_DIR = SIM_DIR / "results"

for p in reversed([
    str(SIM_DIR),
    str(V4_G1_WORK),
    str(WS_ROOT / "G1_work"),
    str(WS_ROOT / "supermimic-main/src"),
    str(WS_ROOT / "mjlab_research/src"),
]):
    if p not in sys.path:
        sys.path.insert(0, p)

from high_control import (
    HighReferencePush,
    load_high_a480_clip,
    plan_high_a480_target,
    world_from_level,
)
from standing_handover import simulate as scene
from standing_handover_fixed import a483
from standing_handover_fixed.a483_reach import MIDDLE_TCP_SITE, RIGHT_ARM_JOINTS
from standing_handover_fixed.control import StandingModel, StandingReference
from standing_handover_fixed.press_force import PushReaction
from standing_handover_fixed.press_profile import PressGeometry
from standing_handover_fixed.robot_standing import StandingPlan, predicted_torque

BUNDLE = V4_G1_WORK / "standing_handover_fixed/assets/standing.npz"
LIMITS = V4_CKPT / "configs/live_limits.a483.json"
KIN_XML = V4_CKPT / "wall_assets/g1_kinematics.xml"
A480_NPZ = WS_ROOT / "G1_work/runs/bones-seed-paper-129514-20261127/references/231018/high_button_push_001__A480.npz"

TIP_OFFSET = (0.170361, 0.044906, 0.006765)
TIP_SITE_NAME = "middle_fingertip"
CAP_RADIUS = 0.030
CAP_HALF_THICKNESS = 0.005
CAP_TRAVEL_MAX = 0.020
CAP_TRIGGER_M = 0.012
CAP_HOLD_TRIGGER_S = 0.04

# Equivalent real-robot unmodeled right-arm joint resistance from Scheme B experiments (Nm)
REAL_ROBOT_ARM_LOAD_NM = np.array([0.73, 0.47, 0.87, 0.49, 0.10, 0.08, 0.08], dtype=float)


def build_fast_policy_infer():
    """PyTorch LatentDecoderAction numerically identical (<2e-6) to policy_motion.onnx."""
    blr = str(WS_ROOT / "button_latent_rl")
    if blr not in sys.path:
        sys.path.insert(0, blr)
    from env.latent_decoder_action import LatentDecoderAction

    if blr in sys.path:
        sys.path.remove(blr)
    dec = LatentDecoderAction(1, "cpu")
    dec.eval()

    def infer(history: np.ndarray, goal: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            h = torch.as_tensor(history, dtype=torch.float32)
            g = torch.as_tensor(goal, dtype=torch.float32)
            norm = dec.obs_normalizer(h).flatten(1)
            z = dec.motion_encoder(dec.motion_normalizer(g)).tanh()
            out = dec.decoder(torch.cat((z, norm), 1))
            return out[0].numpy()

    return infer


def longest_run(mask: np.ndarray) -> int:
    if len(mask) == 0 or not np.any(mask):
        return 0
    rows = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return int(np.max(np.diff(rows, axis=1), initial=0))


def run_high_case(
    case_name: str,
    *,
    target_xy_pelvis: tuple[float, float] = (0.44, -0.04),
    target_z_ground: float = 1.31,
    fixture: str = "cap",
    stop_force_n: float = 12.0,
    gravity_ff_scale: float = 0.0,
    gravity_ff_retreat: float | None = None,
    gravity_ff_loading: float | None = None,
    arm_load_nm: np.ndarray | None = None,
    settle_s: float = 1.5,
    post_hold_s: float = 3.0,
    record_video: bool = False,
    infer_fn=None,
) -> tuple[dict, dict]:
    """Run one complete closed-loop whole-body MuJoCo simulation of High-Button A480."""
    t_wall0 = perf_counter()
    if infer_fn is None:
        infer_fn = build_fast_policy_infer()

    pkg = a483.A483Package(BUNDLE, LIMITS, match_right_arm_gains=True)
    entry, clip, ref_pelvis = load_high_a480_clip(pkg, A480_NPZ)

    def add_fixture(spec):
        body = spec.worldbody.add_body(name="target_support", mocap=True, pos=[2.0, 0.0, target_z_ground])
        geom = mujoco.mjtGeom
        z = float(target_z_ground)
        thick = 0.020
        half_h = max(0.05, (z - 0.036) / 2.0)
        if fixture == "wall":
            body.add_geom(
                name="test_wall",
                type=geom.mjGEOM_BOX,
                pos=[0.020, 0.0, 0.0],
                size=[0.020, 0.22, 0.34],
                rgba=[0.52, 0.55, 0.58, 0.92],
                contype=5,
                conaffinity=5,
            )
        body.add_geom(
            name="pole",
            type=geom.mjGEOM_BOX,
            pos=[0.048, 0.0, half_h - z],
            size=[thick, 0.020, half_h],
            rgba=[0.24, 0.30, 0.36, 1.0],
            contype=1,
            conaffinity=1,
        )
        body.add_geom(
            name="stand_base",
            type=geom.mjGEOM_BOX,
            pos=[0.048, 0.0, 0.010 - z],
            size=[0.11, 0.09, 0.010],
            rgba=[0.18, 0.24, 0.28, 1.0],
            contype=1,
            conaffinity=1,
        )
        body.add_geom(
            name="button_mount",
            type=geom.mjGEOM_CYLINDER,
            zaxis=[1, 0, 0],
            pos=[0.032, 0.0, 0.0],
            size=[0.038, 0.012, 0.0],
            rgba=[0.46, 0.50, 0.54, 1.0],
            contype=1,
            conaffinity=1,
        )
        slider = body.add_body(name="button", pos=[CAP_HALF_THICKNESS, 0.0, 0.0])
        slider.add_joint(
            name="travel",
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=[1, 0, 0],
            limited=True,
            range=[0.0, CAP_TRAVEL_MAX],
            stiffness=350.0,
            damping=5.0,
        )
        slider.add_geom(
            name="cap",
            type=geom.mjGEOM_CYLINDER,
            zaxis=[1, 0, 0],
            size=[CAP_RADIUS, CAP_HALF_THICKNESS, 0.0],
            mass=0.045,
            rgba=[0.06, 0.43, 0.90, 1.0],
            contype=4,
            conaffinity=5,
        )
        hand_body = spec.body("robot/right_wrist_yaw_link")
        hand_body.add_site(name=TIP_SITE_NAME, pos=TIP_OFFSET, size=[0.004] * 3, rgba=[0.15, 0.95, 0.55, 1.0])
        hand_body.add_geom(
            name="fingertip_contact",
            type=geom.mjGEOM_SPHERE,
            pos=TIP_OFFSET,
            size=[0.005, 0.0, 0.0],
            mass=0.0,
            contype=4,
            conaffinity=4,
            rgba=[0.15, 0.95, 0.55, 0.9],
        )
        for key in spec.keys:
            key.qpos = [*key.qpos, 0.0]
        spec.visual.global_.offwidth = 1024
        spec.visual.global_.offheight = 720

    _, ctrl, feet, _, _ = scene.build_scene(add_fixture)
    m = ctrl.model
    m.opt.noslip_iterations = 10
    mode = np.ones(len(a483.NAMES))

    # Initialize robot at A480 frame 0 standing pose
    q0 = clip.original_joints[0, : len(a483.NAMES)].copy()
    R0 = clip.heading_for(np.eye(3)) @ clip.orientations[0]
    quat0 = Rotation.from_matrix(R0).as_quat(scalar_first=True)
    data = scene.initialize(
        m,
        ctrl,
        set.union(*ctrl.foot_geoms),
        dict(
            joint_position_rad=q0,
            joint_velocity_rad_s=np.zeros_like(q0),
            pelvis_quaternion_wxyz=quat0,
        ),
    )
    data.qpos[:2] -= data.site_xpos[feet, :2].mean(axis=0)
    mujoco.mj_forward(m, data)

    dt = pkg.dt
    substeps = round(dt / m.opt.timestep)
    arm_dofs = np.array([ctrl.qvel[j] for j in RIGHT_ARM_JOINTS], dtype=int)
    tip_site_id = m.site(TIP_SITE_NAME).id
    tip_geom_id = m.geom("fingertip_contact").id
    hand_geom_id = m.geom("robot/right_hand_collision").id
    cap_geom_id = m.geom("cap").id
    pole_geom_id = m.geom("pole").id
    wall_geom_id = m.geom("test_wall").id if fixture == "wall" else -1
    mount_geom_id = m.geom("button_mount").id
    surfaces = {g for g in (pole_geom_id, mount_geom_id, wall_geom_id) if g >= 0}
    torso_id = m.body("robot/torso_link").id
    mocap_id = m.body("target_support").mocapid.item()
    travel_qpos_adr = m.joint("travel").qposadr.item()

    # Phase 1: Settle in independent standing (simulating R1+Y standing)
    settle_ctrl = StandingModel(pkg.layout)
    settle_ref = StandingReference(q0, R0)
    kp_stand, kd_stand = pkg.motor.kp.copy(), pkg.motor.kd.copy()
    tq_lim = m.actuator_forcerange[ctrl.ctrl].copy()
    pkg.motor.previous = q0.copy()

    settle_ticks = round(settle_s / dt)
    for _ in range(settle_ticks):
        state = scene.joint_feedback(ctrl, data, mode)
        base = a483.rotation(data.qpos[3:7])
        gyro = data.sensor(ctrl.gyro).data.copy()
        settle_ctrl.observe(state[:, 0], state[:, 1], base, gyro)
        raw = settle_ctrl.target(settle_ref, base, infer_fn)
        tgt, ff = pkg.motor.update(raw, state[:, 0], state[:, 1], gains=(kp_stand, kd_stand))
        cmd = np.column_stack((tgt, np.zeros_like(tgt), kp_stand, kd_stand, ff, mode))
        for _ in range(substeps):
            st_sub = scene.joint_feedback(ctrl, data, mode)
            data.ctrl[ctrl.ctrl] = np.clip(predicted_torque(cmd, st_sub), *tq_lim.T)
            mujoco.mj_step(m, data)
        mujoco.mj_forward(m, data)

    # Capture anchor pose after independent standing settle (exact R1+Y anchor)
    anchor_state = scene.joint_feedback(ctrl, data, mode)
    anchor_q = anchor_state[:, 0].copy()
    anchor_base = a483.rotation(data.qpos[3:7]).copy()
    anchor_pelvis_pos = a483.A483Package  # unused, use pelvis_positions below
    from button_deployment.__main__ import pelvis_positions

    anchor_pelvis = pelvis_positions([(anchor_q, anchor_base)])[0]
    target_z_pelvis = float(target_z_ground - anchor_pelvis[2])
    target_xyz_anchor = np.array([target_xy_pelvis[0], target_xy_pelvis[1], target_z_pelvis], dtype=float)

    # Plan high-button A480 ReferencePush trajectory from captured anchor pose
    planned_joints, press_payload, plan_report = plan_high_a480_target(
        entry, clip, ref_pelvis, pkg, (anchor_q, anchor_base), target_xyz_anchor, KIN_XML
    )
    clip.joints = planned_joints
    clip.aligned = clip.heading_for(anchor_base) @ clip.orientations

    # Position MuJoCo button fixture in exact anchor foot frame
    anchor_level = world_from_level(anchor_base)
    anchor_rot = Rotation.from_matrix(anchor_level)
    anchor_feet_xy = data.site_xpos[feet, :2].mean(axis=0).copy()
    anchor_foot_positions = data.site_xpos[feet, :2].copy()
    anchor_foot_sep_xy = (data.site_xpos[feet[0], :2] - data.site_xpos[feet[1], :2]).copy()
    anchor_foot_z = data.site_xpos[feet, 2].copy()
    target_foot = np.asarray(press_payload["staged_approach"]["target"], dtype=float)
    pedestal = np.r_[anchor_feet_xy, 0.0] + anchor_level @ target_foot
    data.mocap_pos[mocap_id] = pedestal
    data.mocap_quat[mocap_id] = anchor_rot.as_quat(scalar_first=True)
    if fixture == "air":
        data.mocap_pos[mocap_id] += anchor_level @ np.array([1.2, 0.0, 0.0])
    mujoco.mj_forward(m, data)

    # Build A483Trial + HighReferencePush (identical control path to real robot!)
    kin_model = mujoco.MjModel.from_xml_path(str(KIN_XML))
    press_geometry = PressGeometry(kin_model)
    push_estimator = PushReaction(kin_model)

    trial = a483.A483Trial(
        pkg,
        clip,
        repeat=False,
        live_target=False,
        recompute_arm=True,
        record_arm_torque=True,
    )
    trial.stop_force_n = float(stop_force_n)
    trial.press_geometry = press_geometry
    trial.push_reaction = push_estimator

    # Initialize trial directly into PLAY from settled standing (preserving control history!)
    init_cmd = np.column_stack((anchor_q, np.zeros_like(anchor_q), kp_stand, kd_stand, np.zeros_like(anchor_q), mode))
    plan = StandingPlan(pkg, init_cmd, anchor_state, anchor_base, reference=trial.reference_for(anchor_base))
    plan.control = settle_ctrl
    dummy_observer = SimpleNamespace(remote=lambda: (0, 0, False))
    trial.begin(plan, dummy_observer, 0)
    trial.handover_ns = 0
    trial.plan.reference = clip
    trial.phase = a483.PLAY
    trial.step = 0
    trial.clip.frame = 0
    trial.action_number = 1
    pkg.motor.previous = anchor_q.copy()

    high_press = HighReferencePush(
        press_payload,
        len(clip.joints),
        pkg.motor,
        float(stop_force_n),
        reference_arm=clip.original_joints[:, RIGHT_ARM_JOINTS],
        return_gravity=None,
        geometry=press_geometry,
        estimator=push_estimator,
        full_arm_gravity=False,
        joints=planned_joints,
        package=pkg,
        gravity_ff_scale=float(gravity_ff_scale),
        gravity_ff_retreat=gravity_ff_retreat,
        gravity_ff_loading=gravity_ff_loading,
    )
    trial._play_press = high_press

    # Run closed-loop simulation through PLAY + END_HOLD
    max_ticks = len(clip.joints) + round((14.0 + post_hold_s) / dt)
    end_hold_ticks = 0
    post_hold_target_ticks = round(post_hold_s / dt)
    now_ns = 0
    prev_arm_tau = None
    arm_tau_rates = []
    touch_parts = set()
    video_qpos = []
    video_meta = []
    trace = {
        "time_s": [],
        "step": [],
        "phase": [],
        "stage": [],
        "tip_xyz_m": [],
        "err_xyz_mm": [],
        "yz_err_mm": [],
        "est_force_n": [],
        "true_cap_force_n": [],
        "true_wall_force_n": [],
        "cap_travel_mm": [],
        "pelvis_tilt_deg": [],
        "torso_tilt_deg": [],
        "foot_slip_mm": [],
        "foot_sep_change_mm": [],
        "foot_lift_mm": [],
        "pelvis_z_m": [],
        "arm_tau_nm": [],
        "gravity_ff_nm": [],
        "motor_ff_nm": [],
        "waiting": [],
    }
    status = "completed"
    abort_msg = None
    peak_slide = 0.0
    max_foot_slip_mm = 0.0
    max_foot_sep_mm = 0.0
    max_foot_lift_mm = 0.0
    max_arm_torque_nm = 0.0
    max_grav_ff_nm = np.zeros(7)
    max_total_ff_nm = np.zeros(7)

    # Track estimator using substep-averaged actuator torque (matches real robot 20ms torque packet)
    last_mean_arm_tau = None

    for tick in range(max_ticks):
        now_ns = (tick + 1) * int(round(dt * 1e9))
        state = scene.joint_feedback(ctrl, data, mode)
        base = a483.rotation(data.qpos[3:7])
        gyro = data.sensor(ctrl.gyro).data.copy()
        foot_sep = data.site_xpos[feet[0], :2] - data.site_xpos[feet[1], :2]

        # PushReaction force estimate & take_sample (exactly as read_arm_torque on real robot)
        est_force = None
        hand_gap_m = None
        if trial.phase == a483.PLAY and trial._play_press is not None:
            press = trial._play_press
            if last_mean_arm_tau is not None:
                fb = state.copy()
                fb[RIGHT_ARM_JOINTS, 2] = last_mean_arm_tau
                first_est = press.previous_velocity is None
                val, press.previous_velocity = press.estimator.estimate(
                    fb, base, gyro, dt, press.previous_velocity, press.from_world[0]
                )
                gap = press.target[0] - press.estimator.hand_front_x(press.from_world[0])
                if np.isfinite(gap):
                    hand_gap_m = float(gap)
                if not first_est and np.isfinite(val) and hand_gap_m is not None:
                    est_force = float(val)
            press.take_sample(trial.step, est_force, now_ns, hand_gap_m=hand_gap_m)

        try:
            command = trial.command(state, base, gyro, now_ns, infer=infer_fn)
            trial.target_written(trial.phase, trial.step, now_ns)
        except (RuntimeError, ValueError) as exc:
            status = f"command_error: {exc}"
            abort_msg = str(exc)
            break

        # Apply real-robot equivalent right-arm resistance smoothly with trajectory blend
        if arm_load_nm is not None and trial.phase == a483.PLAY:
            load_w = float(press_payload["blend"][min(trial.step, len(press_payload["blend"]) - 1)])
            applied_load = load_w * arm_load_nm
        else:
            applied_load = np.zeros(7)

        sub_arm_taus = []
        step_cap_force = 0.0
        step_wall_force = 0.0
        try:
            for _ in range(substeps):
                st_sub = scene.joint_feedback(ctrl, data, mode)
                problem = pkg.motor.check_feedback(
                    st_sub[:, 0], st_sub[:, 1], st_sub[:, 2], data.xmat[ctrl.anchor, 8]
                )
                if problem:
                    raise RuntimeError(problem)
                pkg.validate_frame(command, st_sub)
                data.ctrl[ctrl.ctrl] = np.clip(predicted_torque(command, st_sub), *tq_lim.T)
                data.qfrc_applied[arm_dofs] = applied_load
                mujoco.mj_step(m, data)
                act_f = data.actuator_force[ctrl.ctrl].copy()
                sub_arm_taus.append(act_f[RIGHT_ARM_JOINTS])
                max_arm_torque_nm = max(max_arm_torque_nm, float(np.max(np.abs(act_f[RIGHT_ARM_JOINTS]))))

                slide = float(data.qpos[travel_qpos_adr])
                peak_slide = max(peak_slide, slide)
                for cidx, c in enumerate(data.contact):
                    pair = {int(c.geom[0]), int(c.geom[1])}
                    robot_geoms = {tip_geom_id, hand_geom_id}
                    if (pair & (surfaces | {cap_geom_id})) and any(
                        m.geom(g).name.startswith("robot/") or g == tip_geom_id for g in pair
                    ):
                        for g in pair:
                            gname = m.geom(g).name
                            if not gname.startswith("robot/") and g != tip_geom_id:
                                touch_parts.add(gname)
                    if (pair & robot_geoms) and (pair & (surfaces | {cap_geom_id})):
                        wrench = np.zeros(6)
                        mujoco.mj_contactForce(m, data, cidx, wrench)
                        vec = c.frame.reshape(3, 3).T @ wrench[:3]
                        is_robot_first = int(c.geom[0]) in robot_geoms
                        # vec is force exerted by geom0 ON geom1; robot pushing button along +X
                        f_axial = float((anchor_level.T @ vec)[0]) * (1.0 if is_robot_first else -1.0)
                        f_val = max(0.0, f_axial)
                        if cap_geom_id in pair:
                            step_cap_force = max(step_cap_force, f_val)
                        elif wall_geom_id >= 0 and wall_geom_id in pair:
                            step_wall_force = max(step_wall_force, f_val)
            data.qfrc_applied[arm_dofs] = 0.0
            mujoco.mj_forward(m, data)
        except (RuntimeError, ValueError) as exc:
            data.qfrc_applied[arm_dofs] = 0.0
            status = f"safety_stop: {exc}"
            abort_msg = str(exc)
            break

        last_mean_arm_tau = np.mean(sub_arm_taus, axis=0)
        if prev_arm_tau is not None and trial.phase == a483.PLAY:
            arm_tau_rates.append((last_mean_arm_tau - prev_arm_tau) / dt)
        prev_arm_tau = last_mean_arm_tau.copy()

        # Advance trial state machine (identical to real robot loop)
        state_after = scene.joint_feedback(ctrl, data, mode)
        base_after = a483.rotation(data.qpos[3:7])
        gyro_after = data.sensor(ctrl.gyro).data.copy()
        foot_sep_after = data.site_xpos[feet[0]] - data.site_xpos[feet[1]]
        metrics = trial.update(state_after, base_after, gyro_after, now_ns, foot_separation=foot_sep_after)

        # Record telemetry
        actual_tip_foot = anchor_level.T @ (data.site_xpos[tip_site_id] - np.r_[anchor_feet_xy, 0.0])
        err_xyz_mm = (actual_tip_foot - target_foot) * 1000.0
        yz_err_mm = float(np.hypot(err_xyz_mm[1], err_xyz_mm[2]))
        pelvis_tilt_deg = float(np.degrees(np.arccos(np.clip(base_after[2, 2], -1.0, 1.0))))
        tilt_deg = float(np.degrees(np.arccos(np.clip(data.xmat[torso_id, 8], -1.0, 1.0))))
        foot_slip_mm = float(np.max(np.linalg.norm(data.site_xpos[feet, :2] - anchor_foot_positions, axis=1)) * 1000.0)
        foot_sep_mm = float(np.linalg.norm((data.site_xpos[feet[0], :2] - data.site_xpos[feet[1], :2]) - anchor_foot_sep_xy) * 1000.0)
        foot_lift_mm = float(np.max(np.maximum(0.0, data.site_xpos[feet, 2] - anchor_foot_z)) * 1000.0)
        max_foot_slip_mm = max(max_foot_slip_mm, foot_slip_mm)
        max_foot_sep_mm = max(max_foot_sep_mm, foot_sep_mm)
        max_foot_lift_mm = max(max_foot_lift_mm, foot_lift_mm)

        g_ff = high_press.last_gravity_ff_nm.copy()
        m_ff = command[RIGHT_ARM_JOINTS, 4].copy()
        max_grav_ff_nm = np.maximum(max_grav_ff_nm, np.abs(g_ff))
        max_total_ff_nm = np.maximum(max_total_ff_nm, np.abs(m_ff))

        stage = metrics.get("reference_push_stage", "收手站稳" if trial.phase != a483.PLAY else "结束")
        trace["time_s"].append(round((tick + 1) * dt, 4))
        trace["step"].append(int(trial.step))
        trace["phase"].append(str(trial.phase))
        trace["stage"].append(str(stage))
        trace["tip_xyz_m"].append(actual_tip_foot.tolist())
        trace["err_xyz_mm"].append(err_xyz_mm.tolist())
        trace["yz_err_mm"].append(yz_err_mm)
        trace["est_force_n"].append(None if est_force is None else float(est_force))
        trace["true_cap_force_n"].append(float(step_cap_force))
        trace["true_wall_force_n"].append(float(step_wall_force))
        trace["cap_travel_mm"].append(float(data.qpos[travel_qpos_adr] * 1000.0))
        trace["pelvis_tilt_deg"].append(pelvis_tilt_deg)
        trace["torso_tilt_deg"].append(tilt_deg)
        trace["foot_slip_mm"].append(foot_slip_mm)
        trace["foot_sep_change_mm"].append(foot_sep_mm)
        trace["foot_lift_mm"].append(foot_lift_mm)
        trace["pelvis_z_m"].append(float(data.qpos[2]))
        trace["arm_tau_nm"].append(last_mean_arm_tau.tolist())
        trace["gravity_ff_nm"].append(g_ff.tolist())
        trace["motor_ff_nm"].append(m_ff.tolist())
        trace["waiting"].append(metrics.get("press_wait"))

        if record_video:
            video_qpos.append(data.qpos.copy())
            video_meta.append(
                dict(
                    t=(tick + 1) * dt,
                    stage=stage,
                    yz_mm=yz_err_mm,
                    est_f=0.0 if est_force is None else est_force,
                    true_f=max(step_cap_force, step_wall_force),
                    travel_mm=float(data.qpos[travel_qpos_adr] * 1000.0),
                    tilt_deg=tilt_deg,
                )
            )

        if trial.phase in (a483.END_HOLD, a483.FIXED_STAND_VERIFIED):
            end_hold_ticks += 1
            if end_hold_ticks >= post_hold_target_ticks:
                break

    if status == "completed" and end_hold_ticks < post_hold_target_ticks:
        status = f"timeout_{trial.phase}_step_{trial.step}"

    # Compute summary metrics
    stages = np.array(trace["stage"])
    yz_arr = np.array(trace["yz_err_mm"])
    err_arr = np.array(trace["err_xyz_mm"])
    ptilt_arr = np.array(trace["pelvis_tilt_deg"])
    tilt_arr = np.array(trace["torso_tilt_deg"])
    slip_arr = np.array(trace["foot_slip_mm"])
    travel_arr = np.array(trace["cap_travel_mm"])
    cap_f_arr = np.array(trace["true_cap_force_n"])
    wall_f_arr = np.array(trace["true_wall_force_n"])
    est_f_arr = np.array([np.nan if v is None else v for v in trace["est_force_n"]])
    wait_arr = np.array([w is not None for w in trace["waiting"]])

    push_mask = stages == "前推"
    align_wait_mask = np.array([w == "指尖对准" for w in trace["waiting"]])
    pause_mask = np.array([w == "前推暂停，重新对准指尖" for w in trace["waiting"]])
    cap_run = longest_run(travel_arr >= CAP_TRIGGER_M * 1000.0)
    cap_pressed = bool(cap_run * dt >= CAP_HOLD_TRIGGER_S)

    # Contact moment YZ error (first tick where true force > 0.5 N or loading starts)
    contact_idxs = np.flatnonzero((cap_f_arr > 0.5) | (wall_f_arr > 0.5))
    contact_yz_mm = float(yz_arr[contact_idxs[0]]) if len(contact_idxs) > 0 else None
    contact_y_mm = float(err_arr[contact_idxs[0], 1]) if len(contact_idxs) > 0 else None
    contact_z_mm = float(err_arr[contact_idxs[0], 2]) if len(contact_idxs) > 0 else None

    # Entry to align YZ error (first tick at step == align)
    align_step = int(high_press.align)
    step_arr = np.array(trace["step"])
    align_idxs = np.flatnonzero(step_arr == align_step)
    entry_yz_mm = float(yz_arr[align_idxs[0]]) if len(align_idxs) > 0 else None

    # Force estimation accuracy at peak contact / trigger
    trig = high_press.trigger
    trig_force_est = None if trig is None or trig[2] is None else float(trig[2])
    trig_frame = None if trig is None else int(trig[1])
    tau_rate_rms = float(np.sqrt(np.mean(np.square(arm_tau_rates)))) if arm_tau_rates else 0.0

    # Standing stability check: true stepping if either foot lifts >= 15 mm or collapses
    stepped = bool(max_foot_lift_mm >= 15.0)
    stood_cleanly = bool(
        status == "completed"
        and float(np.min(trace["pelvis_z_m"])) > 0.65
        and float(ptilt_arr[-1]) < 8.0
        and not stepped
    )
    # Retreat height droop (max |dZ| during horizontal retreat step <= withdraw)
    retreat_mask = (stages == "撤离") & (step_arr <= int(high_press.withdraw))
    retreat_max_dz_mm = round(float(np.max(np.abs(err_arr[retreat_mask, 2]))), 2) if np.any(retreat_mask) else None

    summary = {
        "case": case_name,
        "fixture": fixture,
        "target_xy_pelvis_m": list(target_xy_pelvis),
        "target_z_ground_m": float(target_z_ground),
        "target_xyz_anchor_m": [round(v, 4) for v in target_xyz_anchor.tolist()],
        "anchor_pelvis_height_m": round(float(anchor_pelvis[2]), 4),
        "stop_force_n": float(stop_force_n),
        "gravity_ff_scale": float(gravity_ff_scale),
        "gravity_ff_loading": float(gravity_ff_scale if gravity_ff_loading is None else gravity_ff_loading),
        "gravity_ff_retreat": float(gravity_ff_scale if gravity_ff_retreat is None else gravity_ff_retreat),
        "arm_load_enabled": arm_load_nm is not None,
        "status": status,
        "stood_cleanly": stood_cleanly,
        "stepped": stepped,
        "retreat_max_abs_dz_mm": retreat_max_dz_mm,
        "return_reason": high_press.trigger_reason,
        "reached_force_setpoint": bool(high_press.trigger_reason == "达到反力设定值"),
        "trigger_frame": trig_frame,
        "trigger_force_est_n": None if trig_force_est is None else round(trig_force_est, 2),
        "true_cap_force_peak_n": round(float(np.max(cap_f_arr)), 2),
        "true_wall_force_peak_n": round(float(np.max(wall_f_arr)), 2),
        "est_force_peak_n": round(float(np.nanmax(est_f_arr)), 2) if np.any(np.isfinite(est_f_arr)) else None,
        "cap_travel_mm": round(float(peak_slide * 1000.0), 2),
        "cap_pressed": cap_pressed,
        "touched_parts": sorted(touch_parts),
        "entry_align_yz_err_mm": None if entry_yz_mm is None else round(entry_yz_mm, 2),
        "push_median_yz_err_mm": round(float(np.median(yz_arr[push_mask])), 2) if np.any(push_mask) else None,
        "push_max_yz_err_mm": round(float(np.max(yz_arr[push_mask])), 2) if np.any(push_mask) else None,
        "contact_yz_err_mm": None if contact_yz_mm is None else round(contact_yz_mm, 2),
        "contact_y_mm": None if contact_y_mm is None else round(contact_y_mm, 2),
        "contact_z_mm": None if contact_z_mm is None else round(contact_z_mm, 2),
        "align_wait_s": round(float(np.sum(align_wait_mask) * dt), 2),
        "realign_pause_s": round(float(np.sum(pause_mask) * dt), 2),
        "push_duration_s": round(float(np.sum(push_mask) * dt), 2),
        "peak_pelvis_tilt_deg": round(float(np.max(ptilt_arr)), 2),
        "end_pelvis_tilt_deg": round(float(ptilt_arr[-1]), 2),
        "peak_torso_tilt_deg": round(float(np.max(tilt_arr)), 2),
        "end_torso_tilt_deg": round(float(tilt_arr[-1]), 2),
        "max_foot_slip_mm": round(float(max_foot_slip_mm), 2),
        "max_foot_sep_change_mm": round(float(max_foot_sep_mm), 2),
        "max_foot_lift_mm": round(float(max_foot_lift_mm), 2),
        "min_pelvis_z_m": round(float(np.min(trace["pelvis_z_m"])), 4),
        "peak_arm_torque_nm": round(float(max_arm_torque_nm), 2),
        "arm_torque_rate_rms_nm_s": round(tau_rate_rms, 2),
        "max_gravity_ff_nm": [round(float(v), 2) for v in max_grav_ff_nm],
        "max_motor_ff_nm": [round(float(v), 2) for v in max_total_ff_nm],
        "wall_time_s": round(perf_counter() - t_wall0, 2),
    }

    extra = {
        "trace": trace,
        "target_foot": target_foot,
        "pedestal": pedestal,
        "anchor_rot": anchor_rot,
        "video_qpos": video_qpos,
        "video_meta": video_meta,
        "model": m if record_video else None,
    }
    return summary, extra


def render_comparison_plot(cases_data: list[tuple[str, dict, dict]], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Noto Sans CJK SC", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(3, 2, figsize=(15, 11.5), sharex=False)
    colors = ["#dc2626", "#2563eb", "#16a34a", "#9333ea"]

    for idx, (label, summ, extra) in enumerate(cases_data):
        tr = extra["trace"]
        t = np.asarray(tr["time_s"])
        yz = np.asarray(tr["yz_err_mm"])
        err = np.asarray(tr["err_xyz_mm"])
        est_f = np.array([np.nan if v is None else v for v in tr["est_force_n"]])
        true_f = np.maximum(np.asarray(tr["true_cap_force_n"]), np.asarray(tr["true_wall_force_n"]))
        travel = np.asarray(tr["cap_travel_mm"])
        tilt = np.asarray(tr["torso_tilt_deg"])
        slip = np.asarray(tr["foot_slip_mm"])
        tau_sp = np.asarray(tr["arm_tau_nm"])[:, 0]
        gff_sp = np.asarray(tr["gravity_ff_nm"])[:, 0]
        c = colors[idx % len(colors)]

        axes[0, 0].plot(t, yz, label=f"{label} (med={summ['push_median_yz_err_mm']}mm)", color=c, lw=1.8)
        axes[0, 1].plot(t, err[:, 2], label=f"{label} (ret|dZ|={summ['retreat_max_abs_dz_mm']}mm)", color=c, lw=1.8)
        axes[1, 0].plot(t, est_f, label=f"{label} est", color=c, lw=1.8)
        axes[1, 0].plot(t, true_f, color=c, lw=1.0, ls="--", alpha=0.65)
        axes[1, 1].plot(t, travel, label=f"{label} (max={summ['cap_travel_mm']}mm)", color=c, lw=1.8)
        axes[2, 0].plot(t, tau_sp, label=f"{label} total", color=c, lw=1.6)
        if summ["gravity_ff_scale"] > 0 or summ["gravity_ff_retreat"] > 0:
            axes[2, 0].plot(t, gff_sp, label=f"{label} tau_g", color=c, lw=1.2, ls=":")
        ptilt = np.asarray(tr["pelvis_tilt_deg"])
        fsep = np.asarray(tr["foot_sep_change_mm"])
        axes[2, 1].plot(t, ptilt, label=f"{label} ptilt({summ['peak_pelvis_tilt_deg']}°)/sep({summ['max_foot_sep_change_mm']}mm)", color=c, lw=1.6)
        axes[2, 1].plot(t, fsep / 5.0, color=c, lw=1.1, ls="--", alpha=0.65)

    axes[0, 0].axhline(10.0, color="#64748b", ls=":", lw=1.0)
    axes[0, 0].set_title("Fingertip Y-Z Tracking Error (mm)")
    axes[0, 0].set_ylabel("Error (mm)")
    axes[0, 0].set_ylim(0, 60)
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].axhline(0.0, color="#64748b", ls=":", lw=1.0)
    axes[0, 1].axhline(-10.0, color="#94a3b8", ls="--", lw=0.8)
    axes[0, 1].axhline(10.0, color="#94a3b8", ls="--", lw=0.8)
    axes[0, 1].set_title("Fingertip Height Error dZ (mm) [Negative = Droop]")
    axes[0, 1].set_ylabel("dZ (mm)")
    axes[0, 1].set_ylim(-60, 40)
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].axhline(12.0, color="#ef4444", ls=":", lw=1.1, label="Trigger 12 N")
    axes[1, 0].set_title("Push Reaction Force: Estimated (solid) vs True Contact (dashed)")
    axes[1, 0].set_ylabel("Force (N)")
    axes[1, 0].set_ylim(-4, 22)
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].axhline(12.0, color="#16a34a", ls=":", lw=1.0, label="Switch trigger 12 mm")
    axes[1, 1].set_title("Spring Button Cap Stroke (mm)")
    axes[1, 1].set_ylabel("Stroke (mm)")
    axes[1, 1].set_ylim(-1, 22)
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(True, alpha=0.3)

    axes[2, 0].set_title("Right Shoulder Pitch Torque (solid) & Realtime Gravity FF (dotted)")
    axes[2, 0].set_ylabel("Torque (Nm)")
    axes[2, 0].set_xlabel("Time (s)")
    axes[2, 0].legend(fontsize=8)
    axes[2, 0].grid(True, alpha=0.3)

    axes[2, 1].set_title("Stability: Pelvis Tilt (deg, solid) & Foot Sep Change/5 (mm/5, dashed)")
    axes[2, 1].set_ylabel("deg / (mm/5)")
    axes[2, 1].set_xlabel("Time (s)")
    axes[2, 1].legend(fontsize=7.5)
    axes[2, 1].grid(True, alpha=0.3)

    fig.suptitle(
        "High-Button A480 Closed-Loop MuJoCo Comparison (Z_gnd=1.31 m, Real-Robot Equivalent Arm Load)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def render_matrix_plot(matrix_summaries: list[dict], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Noto Sans CJK SC", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    conds = []
    for s in matrix_summaries:
        cname = s["case"].split("_", 1)[1].rsplit("_res", 1)[0]
        if cname.startswith("ret100_"):
            cname = cname[len("ret100_"):]
        if cname not in conds:
            conds.append(cname)

    def lookup(prefix, cond):
        for s in matrix_summaries:
            if s["case"] == f"{prefix}_{cond}_res":
                return s
        return None

    x = np.arange(len(conds))
    w = 0.36
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))

    def bar_pair(ax, key, title, ylabel, hline=None):
        va = [0.0 if (lookup("A", c) is None or lookup("A", c).get(key) is None) else float(lookup("A", c)[key]) for c in conds]
        vb = [0.0 if (lookup("B_ret100", c) is None or lookup("B_ret100", c).get(key) is None) else float(lookup("B_ret100", c)[key]) for c in conds]
        ax.bar(x - w / 2, va, w, label="Scheme A (pure v4)", color="#dc2626", alpha=0.82)
        ax.bar(x + w / 2, vb, w, label="Scheme B_ret100 (rt grav in retreat)", color="#2563eb", alpha=0.85)
        if hline is not None:
            ax.axhline(hline, color="#16a34a", ls="--", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(conds, rotation=22, ha="right", fontsize=8.5)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)

    bar_pair(axes[0, 0], "cap_travel_mm", "Spring Button Cap Stroke (mm)", "Stroke (mm)", hline=12.0)
    bar_pair(axes[0, 1], "push_median_yz_err_mm", "Push Phase Median Y-Z Error (mm)", "YZ Error (mm)", hline=10.0)
    bar_pair(axes[1, 0], "retreat_max_abs_dz_mm", "Horizontal Retreat Max |dZ| Droop (mm)", "Max |dZ| (mm)")
    bar_pair(axes[1, 1], "max_foot_lift_mm", "Whole-Body Stability: Max Foot Lift (mm, <15mm = No Step)", "Foot Lift (mm)", hline=15.0)

    fig.suptitle(
        "High-Button A480 Multi-Offset + Wall + Air Matrix: Scheme A vs Scheme B_ret100 (Real Arm Load)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def render_dual_view_video(title: str, extra: dict, out_mp4: Path, fps: int = 25) -> None:
    import subprocess
    from PIL import Image, ImageDraw

    m = extra["model"]
    d = mujoco.MjData(m)
    pedestal = extra["pedestal"]
    anchor_rot = extra["anchor_rot"]
    mocap_id = m.body("target_support").mocapid.item()
    d.mocap_pos[mocap_id] = pedestal
    d.mocap_quat[mocap_id] = anchor_rot.as_quat(scalar_first=True)

    w, h = 640, 480
    renderer = mujoco.Renderer(m, height=h, width=w)
    cam_full = mujoco.MjvCamera()
    cam_full.lookat[:] = [0.22, -0.05, 0.92]
    cam_full.distance = 2.05
    cam_full.azimuth = 128.0
    cam_full.elevation = -10.0

    cam_close = mujoco.MjvCamera()
    cam_close.lookat[:] = pedestal + np.array([-0.06, 0.0, -0.02])
    cam_close.distance = 0.58
    cam_close.azimuth = 115.0
    cam_close.elevation = -8.0

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{w * 2}x{h}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    qpos_list = extra["video_qpos"]
    meta_list = extra["video_meta"]
    stride = max(1, round(50 / fps))
    try:
        for i in range(0, len(qpos_list), stride):
            d.qpos[:] = qpos_list[i]
            mujoco.mj_forward(m, d)
            renderer.update_scene(d, camera=cam_full)
            img_l = renderer.render()
            renderer.update_scene(d, camera=cam_close)
            img_r = renderer.render()
            frame = np.hstack((img_l, img_r))
            pil = Image.fromarray(frame)
            draw = ImageDraw.Draw(pil)
            draw.rectangle([(0, 0), (w * 2, 30)], fill=(15, 23, 42))
            mt = meta_list[i]
            hud = (
                f"{title} | t={mt['t']:.2f}s | YZ_err={mt['yz_mm']:.1f}mm | "
                f"F_est={mt['est_f']:.1f}N (true={mt['true_f']:.1f}N) | "
                f"cap={mt['travel_mm']:.1f}mm | tilt={mt['tilt_deg']:.1f}deg"
            )
            draw.text((12, 8), hud, fill=(240, 248, 255))
            proc.stdin.write(np.asarray(pil).tobytes())
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait()
        renderer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run fast 2-case smoke test (A vs B50)")
    parser.add_argument("--stop-force-n", type=float, default=12.0, help="Reaction force threshold (N)")
    parser.add_argument("--video", action="store_true", help="Render dual-view MP4 video for best case")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    infer_fn = build_fast_policy_infer()

    if args.smoke:
        specs = [
            ("A_nom_cap_res", dict(target_xy_pelvis=(0.44, -0.04), target_z_ground=1.31, fixture="cap",
                                   stop_force_n=args.stop_force_n, gravity_ff_scale=0.0,
                                   arm_load_nm=REAL_ROBOT_ARM_LOAD_NM)),
            ("B50_nom_cap_res", dict(target_xy_pelvis=(0.44, -0.04), target_z_ground=1.31, fixture="cap",
                                     stop_force_n=args.stop_force_n, gravity_ff_scale=0.5,
                                     arm_load_nm=REAL_ROBOT_ARM_LOAD_NM)),
            ("B100_nom_cap_res", dict(target_xy_pelvis=(0.44, -0.04), target_z_ground=1.31, fixture="cap",
                                      stop_force_n=args.stop_force_n, gravity_ff_scale=1.0,
                                      arm_load_nm=REAL_ROBOT_ARM_LOAD_NM)),
        ]
        for name, kw in specs:
            s, _ = run_high_case(name, infer_fn=infer_fn, **kw)
            print(json.dumps(s, ensure_ascii=False), flush=True)
        return

    # Full Stage-2 evaluation matrix
    # Part 1: Nominal Z_gnd=1.31m A/B ablation (with & without real-robot arm resistance)
    ablation_specs = [
        ("A_nom_cap_no_res", dict(target_xy_pelvis=(0.44, -0.04), target_z_ground=1.31, fixture="cap",
                                  stop_force_n=args.stop_force_n, gravity_ff_scale=0.0, gravity_ff_retreat=0.0,
                                  arm_load_nm=None)),
        ("A_nom_cap_res", dict(target_xy_pelvis=(0.44, -0.04), target_z_ground=1.31, fixture="cap",
                               stop_force_n=args.stop_force_n, gravity_ff_scale=0.0, gravity_ff_retreat=0.0,
                               arm_load_nm=REAL_ROBOT_ARM_LOAD_NM)),
        ("B_ret100_nom_cap_no_res", dict(target_xy_pelvis=(0.44, -0.04), target_z_ground=1.31, fixture="cap",
                                         stop_force_n=args.stop_force_n, gravity_ff_scale=0.0, gravity_ff_retreat=1.0,
                                         arm_load_nm=None)),
        ("B_ret100_nom_cap_res", dict(target_xy_pelvis=(0.44, -0.04), target_z_ground=1.31, fixture="cap",
                                      stop_force_n=args.stop_force_n, gravity_ff_scale=0.0, gravity_ff_retreat=1.0,
                                      arm_load_nm=REAL_ROBOT_ARM_LOAD_NM)),
        ("B_full50_nom_cap_res", dict(target_xy_pelvis=(0.44, -0.04), target_z_ground=1.31, fixture="cap",
                                      stop_force_n=args.stop_force_n, gravity_ff_scale=0.5, gravity_ff_retreat=1.0,
                                      arm_load_nm=REAL_ROBOT_ARM_LOAD_NM)),
        ("B_full100_nom_cap_res", dict(target_xy_pelvis=(0.44, -0.04), target_z_ground=1.31, fixture="cap",
                                       stop_force_n=args.stop_force_n, gravity_ff_scale=1.0, gravity_ff_retreat=1.0,
                                       arm_load_nm=REAL_ROBOT_ARM_LOAD_NM)),
    ]

    summaries = []
    plot_cases = []
    for name, kw in ablation_specs:
        s, ex = run_high_case(name, infer_fn=infer_fn, **kw)
        summaries.append(s)
        print(
            f"[{name:23s}] {s['status']:9s} stood={str(s['stood_cleanly']):5s} reason={str(s['return_reason']):12s} "
            f"cap={s['cap_travel_mm']:4.1f}mm yz={str(s['push_median_yz_err_mm']):5s}mm "
            f"ret_dZ={str(s['retreat_max_abs_dz_mm']):5s}mm wait={s['align_wait_s']:4.2f}s "
            f"F_e={str(s['trigger_force_est_n']):5s}/t={s['true_cap_force_peak_n']:4.1f}N "
            f"ptilt={s['peak_pelvis_tilt_deg']:3.1f}° sep={s['max_foot_sep_change_mm']:4.1f}mm",
            flush=True,
        )
        if name in ("A_nom_cap_res", "B_ret100_nom_cap_res", "B_full50_nom_cap_res", "B_full100_nom_cap_res"):
            plot_cases.append((name.replace("_nom_cap_res", ""), s, ex))

    # Part 2: Multi-offset X/Y/Z + Wall + Air for Scheme A vs Scheme B_ret100 (with real resistance)
    matrix_conditions = [
        ("nom_x44_z131", dict(target_xy_pelvis=(0.44, -0.04), target_z_ground=1.31, fixture="cap")),
        ("near_x42", dict(target_xy_pelvis=(0.42, -0.04), target_z_ground=1.31, fixture="cap")),
        ("far_x48", dict(target_xy_pelvis=(0.48, -0.04), target_z_ground=1.31, fixture="cap")),
        ("right_ym12", dict(target_xy_pelvis=(0.44, -0.12), target_z_ground=1.31, fixture="cap")),
        ("left_yp06", dict(target_xy_pelvis=(0.44, +0.06), target_z_ground=1.31, fixture="cap")),
        ("low_z127", dict(target_xy_pelvis=(0.44, -0.04), target_z_ground=1.27, fixture="cap")),
        ("high_z137", dict(target_xy_pelvis=(0.44, -0.04), target_z_ground=1.37, fixture="cap")),
        ("hard_wall", dict(target_xy_pelvis=(0.44, -0.04), target_z_ground=1.31, fixture="wall")),
        ("air_push", dict(target_xy_pelvis=(0.44, -0.04), target_z_ground=1.31, fixture="air")),
    ]

    matrix_summaries = []
    for cond_name, ckw in matrix_conditions:
        for tag, ga, gr in [("A", 0.0, 0.0), ("B_ret100", 0.0, 1.0)]:
            cname = f"{tag}_{cond_name}_res"
            s, _ = run_high_case(
                cname,
                stop_force_n=args.stop_force_n,
                gravity_ff_scale=ga,
                gravity_ff_retreat=gr,
                arm_load_nm=REAL_ROBOT_ARM_LOAD_NM,
                infer_fn=infer_fn,
                **ckw,
            )
            summaries.append(s)
            matrix_summaries.append(s)
            true_pk = max(s["true_cap_force_peak_n"], s["true_wall_force_peak_n"])
            print(
                f"[{cname:24s}] {s['status']:9s} stood={str(s['stood_cleanly']):5s} reason={str(s['return_reason']):12s} "
                f"cap={s['cap_travel_mm']:4.1f}mm yz={str(s['push_median_yz_err_mm']):5s}mm "
                f"ret_dZ={str(s['retreat_max_abs_dz_mm']):5s}mm wait={s['align_wait_s']:4.2f}s "
                f"F_e={str(s['trigger_force_est_n']):5s}/t={true_pk:4.1f}N "
                f"ptilt={s['peak_pelvis_tilt_deg']:3.1f}° sep={s['max_foot_sep_change_mm']:4.1f}mm "
                f"parts={s['touched_parts']}",
                flush=True,
            )

    # Save summary JSON and comparison plots
    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    render_comparison_plot(plot_cases, RESULTS_DIR / "high_button_ab_comparison.png")
    render_matrix_plot(matrix_summaries, RESULTS_DIR / "high_button_matrix_summary.png")
    print(f"Saved plots in {RESULTS_DIR}", flush=True)

    # Render dual-view videos
    if args.video:
        for vtag, ga, gr, vfix, vfile in [
            ("SchemeA_cap_res", 0.0, 0.0, "cap", "high_button_schemeA_cap.mp4"),
            ("SchemeB_ret100_cap_res", 0.0, 1.0, "cap", "high_button_B_ret100_cap.mp4"),
            ("SchemeB_ret100_wall_res", 0.0, 1.0, "wall", "high_button_B_ret100_wall.mp4"),
        ]:
            s_v, ex_v = run_high_case(
                vtag,
                target_xy_pelvis=(0.44, -0.04),
                target_z_ground=1.31,
                fixture=vfix,
                stop_force_n=args.stop_force_n,
                gravity_ff_scale=ga,
                gravity_ff_retreat=gr,
                arm_load_nm=REAL_ROBOT_ARM_LOAD_NM,
                record_video=True,
                infer_fn=infer_fn,
            )
            render_dual_view_video(vtag, ex_v, RESULTS_DIR / vfile)
            print(f"Saved video: {RESULTS_DIR / vfile} (cap={s_v['cap_travel_mm']}mm, trig={s_v['trigger_force_est_n']}N)", flush=True)


if __name__ == "__main__":
    main()
