"""A484 自然抬手与全身撤离闭环仿真。"""

import argparse
import os
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

SIM_DIR = Path(__file__).resolve().parent
WS_ROOT = SIM_DIR.parent
G1_WORK = SIM_DIR / "motion/G1_work"
CKPT = SIM_DIR / "motion/checkpoint_test"
RESULTS_DIR = SIM_DIR / "results"

for p in reversed([
    str(SIM_DIR),
    str(G1_WORK),
    str(WS_ROOT / "G1_work"),
    str(WS_ROOT / "supermimic-main/src"),
    str(WS_ROOT / "mjlab_research/src"),
]):
    if p not in sys.path:
        sys.path.insert(0, p)

if os.environ.get("ONNX_EXTRA"):
    sys.path.append(os.environ["ONNX_EXTRA"])

from button_deployment.__main__ import MODEL, load_calibrated_clip
from button_deployment.live_planner import plan_from_anchor
from button_deployment.live_press import MiddlePressPlanner
from button_deployment.arm_collision import ArmCollision
from button_deployment.reference_push import TIP_RADIUS_M
from plan_button import world_from_level
from standing_handover import simulate as scene
from standing_handover_fixed import a483
from standing_handover_fixed.a483_reach import MIDDLE_TCP_SITE, RIGHT_ARM_JOINTS
from standing_handover_fixed.control import StandingModel, StandingReference
from standing_handover_fixed.press_force import PushReaction
from standing_handover_fixed.press_profile import PressGeometry
from standing_handover_fixed.robot_standing import StandingPlan, predicted_torque

BUNDLE = G1_WORK / "standing_handover_fixed/assets/standing.npz"
LIMITS = CKPT / "configs/live_limits.a483.json"
KIN_XML = CKPT / "wall_assets/g1_kinematics.xml"

TIP_OFFSET = (0.170361, 0.044906, 0.006765)
TIP_SITE_NAME = "middle_fingertip"
CAP_RADIUS = 0.030
CAP_HALF_THICKNESS = 0.005
CAP_TRAVEL_MAX = 0.020
CAP_TRIGGER_M = 0.012
CAP_HOLD_TRIGGER_S = 0.04

# Equivalent real-robot unmodeled right-arm joint resistance from Scheme B experiments (Nm)
REAL_ROBOT_ARM_LOAD_NM = np.array([0.73, 0.47, 0.87, 0.49, 0.10, 0.08, 0.08], dtype=float)


class SimCollision(ArmCollision):
    """沿用现场采样间隔，以仿真碰撞几何检查计划关节位置。"""
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(KIN_XML))
        self.data = mujoco.MjData(self.model)
        self.indices = [self.model.joint(name).qposadr.item() for name in a483.NAMES]
        self.arm = set(PressGeometry(self.model).arm)

    def first_collision(self, frames, poses):
        self.initial_contacts = {}
        for frame, pose in zip(frames, poses, strict=True):
            self.data.qpos[self.indices] = pose
            mujoco.mj_forward(self.model, self.data)
            for contact in self.data.contact:
                if self.arm.intersection(contact.geom):
                    names = tuple(self.model.geom(int(i)).name for i in contact.geom)
                    depth = -1000. * float(contact.dist)
                    if frame == 0:
                        self.initial_contacts[names] = depth
                    # 站姿中髋、手腕及相邻关节的简化胶囊已有重叠，记录增量。
                    if names not in self.initial_contacts or depth > self.initial_contacts[names] + .1:
                        return frame, names
        return None


def simulate(
    case_name: str,
    *,
    target_xy_pelvis: tuple[float, float] = (0.486, -0.035),
    target_z_ground: float = 0.795,
    fixture: str = "cap",
    stop_force_n: float = 10.0,
    arm_load_nm: np.ndarray | None = None,
    settle_s: float = 1.5,
    post_hold_s: float = 3.0,
    record_video: bool = False,
):
    """使用 A484 参考动作，从站稳到按压撤离，再保持站姿三秒。"""
    t_wall0 = perf_counter()
    pkg = a483.A483Package(BUNDLE, LIMITS, match_right_arm_gains=True)
    pkg.load_model(MODEL)
    infer_fn = pkg.infer
    entry, clip, ref_pelvis = load_calibrated_clip(pkg, "mid_button_push_002__A484")

    def add_fixture(spec):
        body = spec.worldbody.add_body(name="target_support", mocap=True, pos=[2.0, 0.0, target_z_ground])
        geom = mujoco.mjtGeom
        z = float(target_z_ground)
        thick = 0.020
        # 为键帽厚度和完整滑动行程留出空间。
        mount_front = 2 * CAP_HALF_THICKNESS + CAP_TRAVEL_MAX
        pole_x = mount_front + .024 + thick
        half_h = max(0.05, z / 2.0)
        if fixture == "wall":
            body.add_geom(
                name="test_wall",
                type=geom.mjGEOM_BOX,
                pos=[0.020, 0.0, 0.0],
                size=[0.020, 0.22, 0.34],
                rgba=[0.52, 0.55, 0.58, 0.92],
                contype=16,
                conaffinity=5,
            )
        body.add_geom(
            name="pole",
            type=geom.mjGEOM_BOX,
            pos=[pole_x, 0.0, half_h - z],
            size=[thick, 0.020, half_h],
            rgba=[0.24, 0.30, 0.36, 1.0],
            contype=16,
            conaffinity=5,
        )
        body.add_geom(
            name="stand_base",
            type=geom.mjGEOM_BOX,
            pos=[pole_x, 0.0, 0.010 - z],
            size=[0.11, 0.09, 0.010],
            rgba=[0.18, 0.24, 0.28, 1.0],
            contype=16,
            conaffinity=5,
        )
        body.add_geom(
            name="button_mount",
            type=geom.mjGEOM_CYLINDER,
            zaxis=[1, 0, 0],
            pos=[mount_front + .012, 0.0, 0.0],
            size=[0.038, 0.012, 0.0],
            rgba=[0.46, 0.50, 0.54, 1.0],
            contype=16,
            conaffinity=5,
        )
        slider = body.add_body(name="button", pos=[CAP_HALF_THICKNESS + (.04 if fixture == "wall" else 0.), 0.0, 0.0])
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
            contype=16,
            conaffinity=5,
        )
        hand_body = spec.body("robot/right_wrist_yaw_link")
        # 原胶囊用于机身自碰撞。与键帽的接触使用同一只橡胶手网格的凸包。
        spec.geom("robot/right_hand_collision").contype = 8
        hand_body.add_geom(name="robot/hand_surface", type=geom.mjGEOM_MESH,
                           meshname="robot/right_rubber_hand", pos=[.0415, -.003, 0.],
                           contype=4, conaffinity=4, mass=0., rgba=[0., 0., 0., 0.])
        hand_body.add_site(name=TIP_SITE_NAME, pos=TIP_OFFSET, size=[0.004] * 3, rgba=[0.15, 0.95, 0.55, 1.0])
        hand_body.add_geom(
            name="fingertip_contact",
            type=geom.mjGEOM_SPHERE,
            pos=TIP_OFFSET,
            size=[TIP_RADIUS_M, 0.0, 0.0],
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

    # Initialize robot at A484 frame 0 standing pose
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
    hand_geom_id = m.geom("robot/hand_surface").id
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
    from button_deployment.__main__ import pelvis_positions

    anchor_pelvis = pelvis_positions([(anchor_q, anchor_base)])[0]
    target_z_pelvis = float(target_z_ground - anchor_pelvis[2])
    target_xyz_anchor = np.array([target_xy_pelvis[0], target_xy_pelvis[1], target_z_pelvis], dtype=float)

    planned_joints, report = plan_from_anchor(
        entry, clip, ref_pelvis, pkg, (anchor_q, anchor_base), target_xyz_anchor,
        arm_press=MiddlePressPlanner(len(clip.joints), collision=SimCollision()), tcp_site=MIDDLE_TCP_SITE, reference_push=True)
    press_payload = report["_press_profile"]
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

    # Build A483Trial + ReferencePush (identical control path to real robot!)
    kin_model = mujoco.MjModel.from_xml_path(str(KIN_XML))
    press_geometry = PressGeometry(kin_model)
    push_estimator = PushReaction(kin_model)

    trial = a483.A483Trial(
        pkg,
        clip,
        repeat=False,
        live_target=True,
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

    trial.submit_live_target(1, planned_joints, report)
    if trial._live_commands.empty():
        raise ValueError(trial._live_events.get_nowait())
    _, _, clip.joints, _, trial._play_gravity_torque_nm, controller = trial._live_commands.get_nowait()
    trial._play_press = controller

    # Run closed-loop simulation through PLAY + END_HOLD
    max_ticks = len(clip.joints) + round((14.0 + post_hold_s) / dt)
    end_hold_ticks = 0
    post_hold_target_ticks = round(post_hold_s / dt)
    now_ns = 0
    prev_arm_tau = None
    arm_tau_rates = []
    touch_parts = set()
    cap_contacts = set()
    first_contact = {}
    self_contacts = {}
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
        "feedback_cap_force_n": [],
        "force_trim_n": [],
        "force_confirm_ticks": [],
        "tare_n": [],
        "true_wall_force_n": [],
        "cap_travel_mm": [],
        "pelvis_tilt_deg": [],
        "torso_tilt_deg": [],
        "foot_slip_mm": [],
        "foot_sep_change_mm": [],
        "foot_lift_mm": [],
        "pelvis_z_m": [],
        "arm_tau_nm": [],
        "motor_ff_nm": [],
        "waiting": [],
    }
    status = "completed"
    peak_slide = 0.0
    stroke_ticks = longest_stroke = 0
    max_foot_slip_mm = 0.0
    max_foot_sep_mm = 0.0
    max_foot_lift_mm = 0.0
    max_arm_torque_nm = 0.0
    max_total_ff_nm = np.zeros(7)

    # Track estimator using substep-averaged actuator torque (matches real robot 20ms torque packet)
    last_mean_arm_tau = None
    feedback_cap_force = 0.

    for tick in range(max_ticks):
        now_ns = (tick + 1) * int(round(dt * 1e9))
        state = scene.joint_feedback(ctrl, data, mode)
        base = a483.rotation(data.qpos[3:7])
        gyro = data.sensor(ctrl.gyro).data.copy()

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
            break

        # Apply real-robot equivalent right-arm resistance smoothly with trajectory blend
        if arm_load_nm is not None and trial.phase == a483.PLAY:
            load_w = float(press_payload["blend"][min(trial.step, len(press_payload["blend"]) - 1)])
            applied_load = load_w * arm_load_nm
        else:
            applied_load = np.zeros(7)

        sub_arm_taus = []
        mean_cap_force = 0.0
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
                stroke_ticks = stroke_ticks + 1 if slide >= CAP_TRIGGER_M else 0
                longest_stroke = max(longest_stroke, stroke_ticks)
                cap_sum = wall_sum = 0.
                for cidx, c in enumerate(data.contact):
                    pair = {int(c.geom[0]), int(c.geom[1])}
                    robot_geoms = {tip_geom_id, hand_geom_id}
                    names = [m.geom(g).name for g in pair]
                    if cap_geom_id in pair:
                        cap_contacts.update(n for n in names if n != "cap")
                        for n in names:
                            if n != "cap":
                                first_contact.setdefault(n, tick)
                    if all(n.startswith("robot/") or n == "fingertip_contact" for n in names):
                        key = " + ".join(sorted(names))
                        entry_info = self_contacts.setdefault(key, [tick, tick, 0.])
                        entry_info[1] = tick
                        entry_info[2] = max(entry_info[2], round(-1000 * float(c.dist), 3))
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
                        if cap_geom_id in pair:
                            cap_sum += f_axial
                        elif wall_geom_id >= 0 and wall_geom_id in pair:
                            wall_sum += f_axial
                mean_cap_force += cap_sum / substeps
                step_cap_force = max(step_cap_force, cap_sum)
                step_wall_force = max(step_wall_force, wall_sum)
            data.qfrc_applied[arm_dofs] = 0.0
            mujoco.mj_forward(m, data)
        except (RuntimeError, ValueError) as exc:
            data.qfrc_applied[arm_dofs] = 0.0
            status = f"safety_stop: {exc}"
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
        try:
            metrics = trial.update(state_after, base_after, gyro_after, now_ns, foot_separation=foot_sep_after)
        except (ValueError, RuntimeError) as exc:
            status = f"feedback_error: {exc}"
            break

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

        m_ff = command[RIGHT_ARM_JOINTS, 4].copy()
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
        # 力矩采样来自上一控制周期，取相同时间段的仿真接触均力作对照。
        trace["feedback_cap_force_n"].append(feedback_cap_force)
        feedback_cap_force = mean_cap_force
        trace["force_trim_n"].append(controller.force_trim)
        trace.setdefault("advance_mm", []).append(controller.contact_advance * 1000.)
        trace["force_confirm_ticks"].append(controller.force_confirm_ticks)
        trace["tare_n"].append(controller.tare)
        trace["true_wall_force_n"].append(float(step_wall_force))
        trace["cap_travel_mm"].append(float(data.qpos[travel_qpos_adr] * 1000.0))
        trace["pelvis_tilt_deg"].append(pelvis_tilt_deg)
        trace["torso_tilt_deg"].append(tilt_deg)
        trace["foot_slip_mm"].append(foot_slip_mm)
        trace["foot_sep_change_mm"].append(foot_sep_mm)
        trace["foot_lift_mm"].append(foot_lift_mm)
        trace["pelvis_z_m"].append(float(data.qpos[2]))
        trace["arm_tau_nm"].append(last_mean_arm_tau.tolist())
        trace["motor_ff_nm"].append(m_ff.tolist())
        trace["waiting"].append(metrics.get("press_wait"))
        trace.setdefault("hand_gap_m", []).append(controller.clearance)
        trace.setdefault("net_force_n", []).append(None if est_force is None else est_force - controller.tare)
        trace.setdefault("contact_ready", []).append(bool(controller.contact_face_ready))
        wrist = data.xmat[m.body("robot/right_wrist_yaw_link").id].reshape(3,3)
        trace.setdefault("palm_down", []).append(-float(wrist[2,1]))
        trace.setdefault("finger_forward", []).append(float(anchor_level[:,0] @ wrist[:,0]))
        trace.setdefault("arm_q", []).append(state[RIGHT_ARM_JOINTS, 0].copy())
        trace.setdefault("arm_ref", []).append(planned_joints[min(trial.step,len(planned_joints)-1), RIGHT_ARM_JOINTS].copy())

        if record_video:
            video_qpos.append(data.qpos.copy())
            video_meta.append(
                dict(
                    t=(tick + 1) * dt,
                    stage="加力" if controller.loading and not controller.released else stage,
                    reason=controller.trigger_reason or "",
                    target=stop_force_n,
                    yz_mm=yz_err_mm,
                    est_f=0.0 if est_force is None else est_force - controller.tare,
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
    cap_f_arr = np.array(trace["true_cap_force_n"])
    wall_f_arr = np.array(trace["true_wall_force_n"])
    est_f_arr = np.array([np.nan if v is None else v for v in trace["est_force_n"]])

    push_mask = stages == "前推"
    align_wait_mask = np.array([w == "指尖对准" for w in trace["waiting"]])
    pause_mask = np.array([w == "前推暂停，重新对准指尖" for w in trace["waiting"]])
    cap_pressed = bool(longest_stroke * m.opt.timestep >= CAP_HOLD_TRIGGER_S)

    # Contact moment YZ error (first tick where true force > 0.5 N or loading starts)
    contact_idxs = np.flatnonzero((cap_f_arr > 0.5) | (wall_f_arr > 0.5))
    contact_yz_mm = float(yz_arr[contact_idxs[0]]) if len(contact_idxs) > 0 else None
    contact_y_mm = float(err_arr[contact_idxs[0], 1]) if len(contact_idxs) > 0 else None
    contact_z_mm = float(err_arr[contact_idxs[0], 2]) if len(contact_idxs) > 0 else None

    # Entry to align YZ error (first tick at step == align)
    align_step = int(controller.align)
    step_arr = np.array(trace["step"])
    align_idxs = np.flatnonzero(step_arr == align_step)
    entry_yz_mm = float(yz_arr[align_idxs[0]]) if len(align_idxs) > 0 else None

    # Force estimation accuracy at peak contact / trigger
    trig = controller.trigger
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
    retreat_mask = (stages == "撤离") & (step_arr <= int(controller.withdraw))
    retreat_max_dz_mm = round(float(np.max(np.abs(err_arr[retreat_mask, 2]))), 2) if np.any(retreat_mask) else None

    # 在前推和键帽接触期间检查手姿，方向余弦为正表示朝向正确。
    pressing = push_mask | (cap_f_arr > 0)
    release = int(np.argmax(stages == "撤离")) if retreat_mask.any() else None
    confirmed = bool(release is not None and release > 0 and trace["force_confirm_ticks"][release] == 2
                     and min(trace["net_force_n"][release-1:release+1]) >= stop_force_n)
    summary = {
        "case": case_name,
        "fixture": fixture,
        "target_xy_pelvis_m": list(target_xy_pelvis),
        "target_z_ground_m": float(target_z_ground),
        "target_xyz_anchor_m": [round(v, 4) for v in target_xyz_anchor.tolist()],
        "anchor_pelvis_height_m": round(float(anchor_pelvis[2]), 4),
        "stop_force_n": float(stop_force_n),
        "arm_load_enabled": arm_load_nm is not None,
        "status": status,
        "stood_cleanly": stood_cleanly,
        "stepped": stepped,
        "retreat_max_abs_dz_mm": retreat_max_dz_mm,
        "return_reason": controller.trigger_reason,
        "reached_force_setpoint": bool(controller.trigger_reason == "达到反力设定值"),
        "two_samples_confirmed": confirmed,
        "release_cap_force_n": None if release is None else round(trace["feedback_cap_force_n"][release], 2),
        "trigger_frame": trig_frame,
        "trigger_force_est_n": None if trig_force_est is None else round(trig_force_est, 2),
        "true_cap_force_peak_n": round(float(np.max(cap_f_arr)), 2),
        "true_wall_force_peak_n": round(float(np.max(wall_f_arr)), 2),
        "est_force_peak_n": round(float(np.nanmax(est_f_arr)), 2) if np.any(np.isfinite(est_f_arr)) else None,
        "cap_travel_mm": round(float(peak_slide * 1000.0), 2),
        "cap_pressed": cap_pressed,
        "palm_down_min": round(float(np.min(np.asarray(trace["palm_down"])[pressing])), 3) if pressing.any() else None,
        "finger_forward_min": round(float(np.min(np.asarray(trace["finger_forward"])[pressing])), 3) if pressing.any() else None,
        "stroke_duration_ms": round(1000. * longest_stroke * m.opt.timestep, 2),
        "contact_hold_ms": round(1000. * controller.load_ticks * dt, 2),
        "tare_n": None if release is None else round(trace["tare_n"][release], 3),
        "cap_contacts": sorted(cap_contacts),
        "first_contact_tick": first_contact,
        "self_contacts": self_contacts,
        "collision_samples": report["collision_samples"],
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


def render_dual_view_video(title: str, extra: dict, out_mp4: Path, fps: int = 25) -> None:
    import subprocess
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype("NotoSansCJK-Regular.ttc", 18, index=2)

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
    cam_full.lookat[:] = [0.22, -0.05, 0.72]
    cam_full.distance = 2.35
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
                f"{title}   {mt['t']:.2f} 秒    {mt['stage']}    {mt['reason']}      "
                f"估算净力 {mt['est_f']:.1f} / {mt['target']:g} 牛      接触力 {mt['true_f']:.1f} 牛      "
                f"行程 {mt['travel_mm']:.1f} 毫米"
            )
            draw.text((12, 1), hud, font=font, fill=(240, 248, 255))
            proc.stdin.write(np.asarray(pil).tobytes())
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait()
        renderer.close()
    if proc.returncode:
        raise RuntimeError(f"视频编码失败，返回值 {proc.returncode}")


# 横向和前向坐标来自站稳后的水平骨盆坐标，竖直分量为离地高度。
CASES = {
    "nominal": ((.486, -.035), .795, "cap", REAL_ROBOT_ARM_LOAD_NM),
    "unloaded": ((.486, -.035), .795, "cap", None),
    "original": ((.50352, -.15760), .85585, "cap", REAL_ROBOT_ARM_LOAD_NM),
    "near": ((.44583, -.15864), .85296, "cap", REAL_ROBOT_ARM_LOAD_NM),
    "v4": ((.52233, -.03629), .93962, "cap", REAL_ROBOT_ARM_LOAD_NM),
    "far": ((.58506, -.07297), .92294, "cap", REAL_ROBOT_ARM_LOAD_NM),
    "wall": ((.486, -.035), .795, "wall", REAL_ROBOT_ARM_LOAD_NM),
    "air": ((.486, -.035), .795, "air", REAL_ROBOT_ARM_LOAD_NM),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--stop-force-n", type=float, default=10., help="净反力达到设定值时撤离，单位为牛")
    parser.add_argument("--video", action="store_true", help="输出标称位置或指定场景的双视角视频")
    args = parser.parse_args()
    if not np.isfinite(args.stop_force_n) or args.stop_force_n <= 0:
        parser.error("--stop-force-n 需要有限正数")
    RESULTS_DIR.mkdir(exist_ok=True)
    failed = []
    for name in ([args.case] if args.case else CASES):
        xy, z, fixture, load = CASES[name]
        video = args.video and name == (args.case or "nominal")
        try:
            result, extra = simulate(name, target_xy_pelvis=xy, target_z_ground=z,
                                     fixture=fixture, arm_load_nm=load, record_video=video,
                                     stop_force_n=args.stop_force_n)
        except (RuntimeError, ValueError) as exc:
            result = {"case": name, "status": str(exc), "passed": False}
        else:
            if fixture == "cap":
                ok = (result["cap_pressed"] and result["cap_contacts"] == ["fingertip_contact"]
                      and result["touched_parts"] == ["cap"]
                      and result["palm_down_min"] > 0 and result["finger_forward_min"] > 0
                      and result["reached_force_setpoint"] and result["two_samples_confirmed"]
                      and abs(result["release_cap_force_n"] - result["trigger_force_est_n"])
                      <= .10 * result["stop_force_n"])
            elif fixture == "wall":
                ok = (result["true_wall_force_peak_n"] > 0 and not result["cap_pressed"]
                      and result["return_reason"] in ("持续遇阻且指尖接触未确认", "原始反力过大", "有效接触范围外遇阻"))
            else:
                ok = not result["touched_parts"] and not result["contact_hold_ms"] and not result["cap_pressed"]
            result["passed"] = ok and result["stood_cleanly"]
            np.savez_compressed(RESULTS_DIR / f"{name}.npz", **{
                key: np.asarray([np.nan if item is None else item for item in values])
                for key, values in extra["trace"].items()
            })
            if video:
                render_dual_view_video("A484", extra, RESULTS_DIR / f"{name}.mp4")
        (RESULTS_DIR / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                                             allow_nan=False) + "\n")
        print(name, result["status"], result.get("return_reason"), result.get("cap_travel_mm"),
              result.get("stroke_duration_ms"), result["passed"], flush=True)
        if not result["passed"]:
            failed.append(name)
    if failed:
        raise SystemExit("未通过场景 " + ", ".join(failed))


if __name__ == "__main__":
    main()
