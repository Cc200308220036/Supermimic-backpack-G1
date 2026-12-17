"""用原训练增益执行仅替换右臂参考的全身闭环仿真。"""
import argparse
import csv
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEPLOY = HERE.parent / "柔顺软PD前馈方案B/_sim_assets/反力收手仿真/controller/motion/G1_work"
sys.path[:0] = [str(DEPLOY), str(ROOT / "G1_work"), str(ROOT / "supermimic-main/src"),
               str(ROOT / "mjlab_research/src")]

from button_deployment.__main__ import BUNDLE, LIMITS, load_calibrated_clip
from evaluation import wall_buttons
from standing_handover import simulate as scene
from standing_handover_fixed import a483
from standing_handover_fixed.control import StandingModel, StandingReference

MODEL = ROOT / "checkpoint_test/motion-10frames-round-084000/policy_motion.onnx"
TIP_NAME = "middle_fingertip"
CAP = "middle_key"
ARM = np.asarray(a483.RIGHT_ARM_JOINTS)
TIP_OFFSET = (0.170361, 0.044906, 0.006765)
PRESS_FIRST, PRESS_LAST = 122, 150
SUPPORT = "button_support"
SETTLE_SECONDS = 3.0


def yaw_matrix(base):
    return Rotation.from_euler("z", np.arctan2(base[1, 0], base[0, 0])).as_matrix()


def fixture(spec):
    mount = spec.worldbody.add_body(name=SUPPORT, mocap=True, pos=[2., 0., .87])
    geo = mujoco.mjtGeom
    mount.add_geom(name="button_pole", type=geo.mjGEOM_BOX, pos=[.055, 0, -.435],
                   size=[.018, .023, .435], rgba=[.30, .36, .43, 1], contype=1, conaffinity=1)
    mount.add_geom(name="button_mount", type=geo.mjGEOM_CYLINDER, zaxis=[1, 0, 0],
                   pos=[.034, 0, 0], size=[.033, .017, 0], rgba=[.50, .53, .57, 1],
                   contype=0, conaffinity=0)
    cap = mount.add_body(name=CAP, pos=[wall_buttons.HALF_THICKNESS, 0, 0])
    cap.add_joint(name=CAP, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0],
                  limited=True, range=[0, wall_buttons.TRAVEL], stiffness=350, damping=5)
    cap.add_geom(name=CAP, type=geo.mjGEOM_CYLINDER, zaxis=[1, 0, 0],
                 size=[wall_buttons.RADIUS, wall_buttons.HALF_THICKNESS, 0], mass=.045,
                 rgba=[.07, .40, .9, 1], contype=4, conaffinity=5)
    hand = spec.body("robot/right_wrist_yaw_link")
    hand.add_site(name=TIP_NAME, pos=TIP_OFFSET, size=[.003] * 3, rgba=[.2, .95, .62, 1])
    hand.add_geom(name="fingertip_contact", type=geo.mjGEOM_SPHERE, pos=TIP_OFFSET,
                  size=[.005, 0, 0], mass=0, contype=4, conaffinity=4, rgba=[0, 0, 0, 0])
    for key in spec.keys:
        key.qpos = [*key.qpos, 0.0]


def longest_run(mask):
    rows = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return int(np.max(np.diff(rows, axis=1), initial=0))


def run(reference, anchor, output):
    package = a483.A483Package(BUNDLE, LIMITS)
    _, source, _ = load_calibrated_clip(package, "mid_button_push_002__A484")
    with np.load(reference, allow_pickle=False) as recorded:
        np.testing.assert_array_equal(recorded["joint_names"], a483.NAMES)
        arm_track = recorded["joint_position_rad"][:, ARM].copy()
        marker = recorded["target_xyz"].copy()
        recorded_rotation = recorded["pelvis_rotation"].copy()
        yaw_rad = np.radians(recorded["anchor_yaw_deg"].item())
    joints = source.original_joints.copy()
    offset = len(a483.NAMES)
    other = np.setdiff1d(np.arange(offset), ARM)
    joints[:, ARM] = arm_track
    joints[:, offset + ARM] = np.gradient(arm_track, package.dt, axis=0)
    joints[np.ix_([0, -1], offset + ARM)] = 0.
    fixed_columns = np.r_[other, offset + other]
    np.testing.assert_array_equal(joints[:, fixed_columns], source.original_joints[:, fixed_columns])
    clip = a483.ActionReference.from_arrays(package, joints, source.orientations)
    np.testing.assert_array_equal(clip.orientations, source.orientations)
    np.testing.assert_allclose(clip.heading_for(recorded_rotation[0]) @ clip.orientations,
                               recorded_rotation, rtol=0, atol=1e-7)
    clip.aligned = clip.heading_for(np.eye(3)) @ clip.orientations

    _, controller, feet, _, _ = scene.build_scene(fixture)
    model = controller.model
    with np.load(anchor, allow_pickle=False) as pose:
        data = scene.initialize(model, controller, set.union(*controller.foot_geoms), dict(
            joint_position_rad=pose["state"][:, 0],
            joint_velocity_rad_s=pose["state"][:, 1],
            pelvis_quaternion_wxyz=(Rotation.from_euler("z", -yaw_rad) *
                Rotation.from_quat(pose["quaternion_wxyz"], scalar_first=True)).as_quat(scalar_first=True),
        ))
    data.qpos[:2] -= data.site_xpos[feet, :2].mean(axis=0)
    mujoco.mj_forward(model, data)
    imu = controller.gyro
    tip = model.site(TIP_NAME).id
    torso = model.body("robot/torso_link").id
    slider = model.joint(CAP).qposadr.item()
    cap = model.geom(CAP).id
    pole = model.geom("button_pole").id
    mocap = model.body(SUPPORT).mocapid.item()
    control = StandingModel(package.layout)
    package.load_model(MODEL)
    dt = package.dt
    kp, kd = package.kp.copy(), package.kd.copy()
    torque_limit = model.actuator_forcerange[controller.ctrl].copy()
    steps = round(dt / model.opt.timestep)
    np.testing.assert_allclose(dt, steps * model.opt.timestep)

    initial = StandingReference(clip.joints[0, :offset], clip.aligned[0])
    final = StandingReference(clip.joints[-1, :offset], clip.aligned[-1])
    ticks = round(SETTLE_SECONDS / dt)
    frames = len(clip.joints)
    rows = []
    button_contacts = {}
    warning_start = np.asarray(data.warning.number).copy()
    ref_geom = mujoco.MjData(model)
    wrench = np.zeros(6)
    anchor_center = np.zeros(3)
    anchor_rotation = np.eye(3)
    bottom = set.union(*controller.foot_geoms)

    for frame in range(-ticks, frames + ticks):
        if frame == 0:
            anchor_center[:2] = data.site_xpos[feet, :2].mean(axis=0)
            anchor_rotation = yaw_matrix(a483.rotation(data.qpos[3:7]))
            data.mocap_pos[mocap] = anchor_center + anchor_rotation @ marker
            data.mocap_quat[mocap] = Rotation.from_matrix(anchor_rotation).as_quat(scalar_first=True)
            clip.aligned = anchor_rotation @ clip.aligned
            final = StandingReference(clip.joints[-1, :offset], clip.aligned[-1])
            mujoco.mj_forward(model, data)

        active = 0 <= frame < frames
        reference_goal = clip if active else (initial if frame < 0 else final)
        clip.frame = int(np.clip(frame, 0, frames - 1))
        positions = data.qpos[controller.qpos].copy()
        velocity = data.qvel[controller.qvel].copy()
        base = a483.rotation(data.qpos[3:7])
        control.observe(positions, velocity, base, data.sensor(imu).data.copy())
        motor_target = control.target(reference_goal, base, package.infer)
        np.testing.assert_allclose(motor_target, control.offset + control.scale * control.previous_action)
        torque_peak = np.zeros(offset)
        for _ in range(steps):
            torque = kp * (motor_target - data.qpos[controller.qpos]) - kd * data.qvel[controller.qvel]
            data.ctrl[controller.ctrl] = np.clip(torque, *torque_limit.T)
            torque_peak = np.maximum(torque_peak, np.abs(data.ctrl[controller.ctrl]))
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        pose = data.qpos.copy()
        actual_tip = anchor_rotation.T @ (data.site_xpos[tip] - anchor_center)
        ref_geom.qpos[:] = data.qpos
        ref_geom.qpos[controller.qpos[ARM]] = motor_target[ARM]
        mujoco.mj_kinematics(model, ref_geom)
        cmd_tip = anchor_rotation.T @ (ref_geom.site_xpos[tip] - anchor_center)

        # 参考指尖由原全身参考姿态重建，水平原点取该帧双足中点。
        q_ref = clip.joints[clip.frame, :offset]
        ref_geom.qpos[controller.qpos] = q_ref
        ref_geom.qpos[:3] = 0.
        ref_geom.qpos[3:7] = Rotation.from_matrix(clip.aligned[clip.frame]).as_quat(scalar_first=True)
        mujoco.mj_kinematics(model, ref_geom)
        sites_center = ref_geom.site_xpos[feet, :2].mean(axis=0)
        sole_low = min(
            ref_geom.geom_xpos[i, 2] - model.geom_size[i, 0]
            - abs(ref_geom.geom_xmat[i, 8]) * model.geom_size[i, 1] for i in bottom
        )
        ref_tip = anchor_rotation.T @ (ref_geom.site_xpos[tip] - np.r_[sites_center, sole_low])

        cap_force = pole_force = 0.
        for j, contact in enumerate(data.contact):
            if cap in contact.geom or pole in contact.geom:
                mujoco.mj_contactForce(model, data, j, wrench)
                if cap in contact.geom:
                    cap_force += wrench[0]
                    if active and wrench[0] > 0.01:
                        other_geom = int(next(i for i in contact.geom if i != cap))
                        name = model.geom(other_geom).name
                        contact_stats = button_contacts.setdefault(name, dict(
                            frames=set(), first_frame=frame+1, last_frame=frame+1, peak_n=0.))
                        contact_stats["frames"].add(frame)
                        contact_stats["last_frame"] = frame+1
                        contact_stats["peak_n"] = max(contact_stats["peak_n"], float(wrench[0]))
                else:
                    pole_force += wrench[0]
        tilt = np.degrees(np.arccos(np.clip(data.xmat[torso, 8], -1., 1.)))
        rows.append(dict(frame=frame, qpos=pose, frame_time=dt * frame, ref_q=q_ref.copy(),
                         motor_target=motor_target, torque_peak=torque_peak, measured_q=data.qpos[controller.qpos].copy(),
                         ref_tip=ref_tip, actual_tip=actual_tip, cmd_tip=cmd_tip,
                         cap_force=cap_force, pole_force=pole_force,
                         travel=float(data.qpos[slider]), tilt=tilt, pelvis_height=float(data.qpos[2]),
                         hand_rotation=data.site_xmat[tip].copy().reshape(3, 3)))
        if not np.all(np.isfinite(data.qpos)):
            raise RuntimeError(f"第 {frame + 1} 帧仿真状态异常")

    values = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
    active = (values["frame"] >= 0) & (values["frame"] < frames)
    holding = (values["frame"] + 1 >= PRESS_FIRST) & (values["frame"] + 1 <= PRESS_LAST)
    front_range = (values["frame"] + 1 >= 95) & (values["frame"] + 1 <= 122)
    error_mm = (values["actual_tip"] - marker) * 1000.
    ref_error_mm = (values["ref_tip"] - marker) * 1000.
    press_plane_mm = np.linalg.norm(error_mm[:, 1:], axis=1)
    press_max_index = int(np.argmax(np.where(active, values["travel"], -1.)))
    press_near_index = int(np.argmin(np.where(front_range | holding, np.linalg.norm(error_mm, axis=1), np.inf)))
    closest_x_index = int(np.argmax(np.where(front_range | holding, error_mm[:, 0], -np.inf)))
    forward_beyond = np.max(error_mm[front_range | holding, 0])
    press_run = longest_run(active & (values["travel"] >= wall_buttons.TRIGGER))
    summary = dict(
        reference=reference.name, checkpoint=MODEL.parent.name, frames=frames, dt_s=dt,
        target_m=marker.tolist(), arm_gains=np.c_[kp[ARM], kd[ARM]].tolist(),
        press_hold_frames=[PRESS_FIRST, PRESS_LAST], reach_frame_numbers=[95, 122],
        max_abs_reference_nonarm_difference=0., applied_target_source="SuperMimic ONNX",
        simulation_pressed=press_run * dt >= wall_buttons.PRESS_HOLD,
        button_threshold_mm=wall_buttons.TRIGGER * 1000, threshold_duration_s=wall_buttons.PRESS_HOLD,
        max_press_travel_mm=float(values["travel"][press_max_index] * 1000),
        max_press_frame=int(values["frame"][press_max_index] + 1),
        stroke_above_threshold_s=press_run * dt,
        button_contacts={name: {**stat, "frames": len(stat["frames"])}
                         for name, stat in button_contacts.items()},
        cap_contact_peak_n=float(values["cap_force"][active].max()),
        pole_contact_peak_n=float(values["pole_force"][active].max()),
        median_press_goal_yz_mm=float(np.median(np.linalg.norm(ref_error_mm[holding, 1:], axis=1))),
        median_press_ref_target_yz_measured_pose_mm=float(np.median(
            np.linalg.norm((values["cmd_tip"][holding] - marker)[..., 1:], axis=1) * 1000)),
        median_press_actual_yz_mm=float(np.median(press_plane_mm[holding])),
        median_press_actual_y_mm=float(np.median(error_mm[holding, 1])),
        median_press_actual_z_mm=float(np.median(error_mm[holding, 2])),
        yz_within_10_count=int(np.sum(holding & (press_plane_mm <= 10.0))),
        closest_3d_error_mm=float(np.linalg.norm(error_mm[press_near_index])),
        closest_3d_frame=int(values["frame"][press_near_index] + 1),
        closest_3d_xyz_mm=error_mm[press_near_index].tolist(),
        closest_x_mm=float(forward_beyond), closest_x_frame=int(values["frame"][closest_x_index] + 1),
        mean_abs_arm_angle_error_rad=np.mean(np.abs(values["motor_target"][active][:, ARM]
                                                   - values["measured_q"][active][:, ARM]), axis=0).tolist(),
        hold_median_arm_model_minus_reference_deg=np.degrees(np.median(
            (values["motor_target"][holding] - values["ref_q"][holding])[:, ARM], axis=0)).tolist(),
        hold_median_arm_measured_minus_model_deg=np.degrees(np.median(
            (values["measured_q"][holding] - values["motor_target"][holding])[:, ARM], axis=0)).tolist(),
        peak_arm_motor_torque_nm=float(values["torque_peak"][active][:, ARM].max()),
        peak_all_motor_torque_nm=float(values["torque_peak"][active].max()),
        peak_torso_tilt_deg=float(values["tilt"][active].max()),
        end_torso_tilt_deg=float(values["tilt"][-1]),
        min_pelvis_height_m=float(values["pelvis_height"].min()),
        max_admitted_target_outside_soft_limit_rad=float(np.maximum(
            0., np.maximum(values["motor_target"][active]-package.soft_limits[:,1],
                           package.soft_limits[:,0]-values["motor_target"][active])).max()),
        physics_warnings=(np.asarray(data.warning.number) - warning_start).tolist(),
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    with (output / "指尖逐帧.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["参考帧", "时间秒"] +
                        [f"{p}{axis}毫米" for p in ("参考指尖", "模型目标指尖", "实测指尖")
                         for axis in "XYZ"] + ["实测键面内偏差毫米", "键帽行程毫米", "键帽接触力牛"])
        for i in np.flatnonzero(active):
            writer.writerow([int(values["frame"][i]+1), values["frame_time"][i],
                             *ref_error_mm[i].round(4), *((values["cmd_tip"][i]-marker)*1000.).round(4),
                             *error_mm[i].round(4), round(press_plane_mm[i], 4),
                             round(values["travel"][i]*1000., 4), round(values["cap_force"][i], 4)])
    np.savez_compressed(output / "执行记录.npz", **values, kp=kp, kd=kd, joint_names=a483.NAMES,
                        marker=marker, world_from_anchor=anchor_rotation, anchor_center=anchor_center,
                        mocap_pos=data.mocap_pos, mocap_quat=data.mocap_quat)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--reference", type=Path, default=HERE / "右臂参考.npz")
    args.add_argument("--anchor", type=Path, default=HERE / "锚定姿态.npz")
    args.add_argument("--output", type=Path, default=HERE)
    options = args.parse_args()
    run(options.reference, options.anchor, options.output)
