"""在 MuJoCo 用同一套权重保持 A483 首帧，再跟踪完整动作。"""

from collections import deque
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from deploy.run_motion import Reference, rotation
from standing_handover import simulate as scene
from standing_handover_fixed import robot_standing as robot
from standing_handover_fixed.control import StandingModel, StandingReference


OUTPUT = Path(__file__).resolve().parent
SOURCE = (OUTPUT.parent / "bones-seed-paper-129514-20261127/references/231018"
          / "high_button_push_001__A483.npz")
FOOT_FRICTION = 1.0


class MotionGoal:
    def __init__(self, reference):
        self.reference = reference
        self.frame = 0

    def goal(self, _frames, base):
        return self.reference.goal(self.frame, base)


def standing_window(samples):
    positions = np.asarray([sample[0] for sample in samples])
    return dict(
        foot_travel_mm=(1000 * np.linalg.norm(positions - positions[0], axis=2).max(axis=0)).tolist(),
        minimum_foot_load_N=np.min([sample[1] for sample in samples], axis=0).tolist(),
        maximum_tilt_error_deg=max(sample[2] for sample in samples),
        maximum_pelvis_speed_rad_s=max(sample[3] for sample in samples),
        maximum_joint_speed_rad_s=max(sample[4] for sample in samples),
    )


def run(config=None):
    with (patch.object(scene, "BUNDLE", robot.HERE / "assets/standing.npz"),
          patch.object(scene, "StandingPackage", robot.StandingPackage)):
        package, controller, feet, _, _ = scene.build_scene()
    with np.load(SOURCE, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["joint_names"], robot.NAMES)
        np.testing.assert_array_equal(data["joint_names"], controller.layout["joint_names"])
        np.testing.assert_allclose(float(data["fps"]) * package.dt, 1)
        frame_count = len(data["joint_pos"])
    reference = Reference(SOURCE.parent, dict(file=SOURCE.name, frames=frame_count), package.layout)
    initial = StandingReference(reference.pose[0, 7:], reference.rotations[0])
    final = StandingReference(reference.pose[-1, 7:], reference.rotations[-1])
    goal = MotionGoal(reference)
    model = controller.model
    model.opt.noslip_iterations = 10
    foot_geoms = [sorted(side) for side in controller.foot_geoms]
    model.geom_friction[foot_geoms[0] + foot_geoms[1], 0] = FOOT_FRICTION
    data = scene.initialize(model, controller, foot_geoms[0] + foot_geoms[1], dict(
        joint_position_rad=initial.q, joint_velocity_rad_s=np.zeros_like(initial.q),
        pelvis_quaternion_wxyz=reference.pose[0, 3:7],
    ))
    control = StandingModel(package.layout)
    dt = package.dt
    substeps = round(dt / model.opt.timestep)
    motor = None
    output = OUTPUT
    if config is not None:
        from standing_handover_fixed.a483_control import LimitedMotorCommand
        motor = LimitedMotorCommand(config, package, initial.q)
        output = OUTPUT / "live-limits"
        output.mkdir(exist_ok=True)
    stabilizing = deque(maxlen=round(3 / dt) + 1)
    side_by_geom = {geom: side for side, group in enumerate(foot_geoms) for geom in group}
    wrench = np.zeros(6)
    poses, reference_indices, issued, loads, outside_contacts = [], [], [], [], []
    first_motion_step = None
    stable = None
    final_stable = None
    reason = None
    motor_samples, commands = [], []
    warnings = np.asarray(data.warning.number).copy()

    def contacts():
        foot_load = np.zeros(2)
        outside = set()
        for index, contact in enumerate(data.contact):
            a, b = contact.geom
            other = b if a in controller.ground_geoms else a if b in controller.ground_geoms else None
            if other is None:
                continue
            mujoco.mj_contactForce(model, data, index, wrench)
            if other in side_by_geom:
                foot_load[side_by_geom[other]] += wrench[0]
            elif wrench[0] > 1.0:
                outside.add(model.geom(other).name)
        return foot_load, outside

    end_hold_steps = round((8 if motor is not None else 3) / dt)
    max_stand_steps = round(15 / dt)
    extras = set()
    for step in range(max_stand_steps + frame_count + end_hold_steps + 1):
        q = data.qpos[controller.qpos]
        dq = data.qvel[controller.qvel]
        gyro = data.sensor(controller.gyro).data.copy()
        base = rotation(data.qpos[3:7])
        load, outside = contacts()
        extras.update(outside)
        index = -1 if first_motion_step is None else step - first_motion_step
        if index < 0 or (motor is not None and index >= frame_count):
            stand = initial if index < 0 else final
            tilt = float(np.degrees(np.arccos(np.clip(stand.rotation[2] @ base[2], -1, 1))))
            pelvis_speed, joint_speed = float(np.linalg.norm(gyro)), float(np.abs(dq).max())
            if not extras and load.min() >= 10 and tilt <= 8 and pelvis_speed <= .30 and joint_speed <= .50:
                stabilizing.append((data.site_xpos[feet, :2].copy(), load, tilt, pelvis_speed, joint_speed))
            else:
                stabilizing.clear()
            if len(stabilizing) == stabilizing.maxlen:
                metrics = standing_window(stabilizing)
                if max(metrics["foot_travel_mm"]) <= 10:
                    metrics = dict(duration_s=(len(stabilizing) - 1) * dt, **metrics)
                    if index < 0:
                        stable = metrics
                        first_motion_step = step
                        index = 0
                        stabilizing.clear()
                        print(f"{step * dt:.2f} 秒  首帧站稳，开始跟踪 A483", flush=True)
                    else:
                        final_stable = metrics

        reference_indices.append(min(index, frame_count))
        poses.append(data.qpos.copy())
        loads.append(load.tolist())
        outside_contacts.append(sorted(extras))
        extras.clear()
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all() or np.any(data.warning.number != warnings):
            reason = "MuJoCo 状态或诊断信息异常"
            break
        if index == -1 and step >= max_stand_steps:
            reason = "15 秒内首帧姿态未持续站稳 3 秒"
            break
        if reason is not None or final_stable is not None:
            break
        if index == frame_count + end_hold_steps:
            if motor is not None:
                reason = "收手后 8 秒内未持续站稳 3 秒"
            break

        if index < 0:
            target_reference = initial
        elif index < frame_count:
            goal.frame = index
            target_reference = goal
        else:
            target_reference = final
        control.observe(q, dq, base, gyro)
        target = control.target(target_reference, base, package.infer)
        if motor is not None:
            target, feedforward = motor.update(target, q, dq)
            commands.append((step, target.copy(), feedforward.copy()))
        for _ in range(substeps):
            q = data.qpos[controller.qpos]
            dq = data.qvel[controller.qvel]
            if motor is None:
                torque = package.kp * (target - q) - package.kd * dq
                data.ctrl[controller.ctrl] = np.clip(torque, *package.torque_limits.T)
            else:
                torque = motor.torque(target, feedforward, q, dq)
                motor_samples.append((index, q.copy(), dq.copy(), torque.copy()))
                reason = motor.check_feedback(q, dq, torque, data.xmat[controller.anchor, 8])
                if reason is not None:
                    break
                data.ctrl[controller.ctrl] = torque
            mujoco.mj_step(model, data)
            extras.update(contacts()[1])
        mujoco.mj_forward(model, data)
        if reason is None and 0 <= index < frame_count:
            issued.append(index)

    np.testing.assert_array_equal(data.qfrc_applied, 0.0)
    np.testing.assert_array_equal(data.xfrc_applied, 0.0)
    np.testing.assert_array_equal(issued, np.arange(len(issued)))
    motion_end = None if len(issued) < frame_count else first_motion_step + frame_count
    motion_travel = None if motion_end is None else float(np.linalg.norm(
        poses[motion_end][:2] - poses[first_motion_step][:2]
    ))
    final_hold_travel = None if motion_end is None else float(np.linalg.norm(
        np.asarray(poses[motion_end:])[:, :2] - poses[motion_end][:2], axis=1
    ).max())
    report = dict(
        reference=str(SOURCE), weights=str(scene.CHECKPOINT / "policy_motion.onnx"),
        starts_at_reference_first_frame=True, external_support_N=0, control_period_s=dt,
        physics_period_s=model.opt.timestep, foot_sliding_friction=[model.geom_friction[g, 0].tolist() for g in foot_geoms],
        contact_solver_noslip_iterations=model.opt.noslip_iterations, first_frame_standing_window=stable,
        motion_start_s=None if first_motion_step is None else first_motion_step * dt,
        reference_frames=frame_count, tracked_frames=len(issued), final_time_s=(len(poses) - 1) * dt,
        motion_net_pelvis_travel_m=motion_travel, final_hold_peak_pelvis_travel_m=final_hold_travel,
        physical_joint_limits=int(np.count_nonzero(model.jnt_limited)),
        non_foot_ground_contacts=[dict(time_s=i * dt, parts=parts) for i, parts in enumerate(outside_contacts) if parts],
        stop_reason=reason,
    )
    if motor is not None:
        phases, positions, velocities, torques = map(np.asarray, zip(*motor_samples, strict=True))
        steps, targets, feedforwards = map(np.asarray, zip(*commands, strict=True))
        target_speed = np.diff(np.vstack((initial.q, targets)), axis=0) / dt
        report.update(
            live_limit_config=str(config), end_standing_window=final_stable,
            target_speed_limit_rad_s=motor.target_speed,
            measured_speed_limit_rad_s=motor.measured_speed_limit,
            max_target_speed_rad_s=float(np.abs(target_speed).max()),
            max_measured_speed_rad_s=float(np.abs(velocities).max()),
            peak_torque_nm=float(np.abs(torques).max()),
            max_torque_fraction=float((np.abs(torques) / motor.torque_limit).max()),
            minimum_target_angle_margin_rad=float(np.minimum(targets-motor.lower, motor.upper-targets).min()),
            minimum_measured_angle_margin_rad=float(np.minimum(positions-motor.lower, motor.upper-positions).min()),
            added_arm_damping_nm_s_per_rad=motor.arm_damping,
        )
        np.savez_compressed(output / "motor_samples.npz", reference_index=phases, q=positions,
                            dq=velocities, torque=torques, control_step=steps,
                            target=targets, feedforward=feedforwards)
    np.savez_compressed(output / "trace.npz", qpos=poses, reference_index=reference_indices, issued_frames=issued,
                        foot_load_N=loads, fps=1 / dt)
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "non_foot_ground_contacts"}, ensure_ascii=False), flush=True)
    print(f"双脚以外触地记录 {len(report['non_foot_ground_contacts'])} 个控制时刻", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-limits", type=Path, help="按指定的真机限值配置运行")
    run(parser.parse_args().live_limits)
