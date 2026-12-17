"""从记录的锁定站姿仿真接手、执行 A021，再保持末帧站姿。"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
sys.path.insert(0, str(RUNS / "a483-first-frame-20261206"))

import align_sim
from standing_handover_fixed import a483


SOURCE = RUNS / "dds-sim2sim-084000/crc-fixed/walk_forward_start_001__A021.npz"
PLACEMENT = a483.HERE / "assets/measured_locked_placement.npz"


def run(output, *, harness_loaded_at_handover, bundle_standing, reference, observe_ankle_roll=(),
        skip_initial_standing=False, observe_right_ankle_pitch_speed=False, unrestricted_motion=False):
    output.mkdir(parents=True)
    rows = []
    phases = []
    events = []
    wrench = np.zeros(6)
    scene_builder = align_sim.scene.build_scene
    feedback_check = a483.LimitedMotorCommand.check_feedback
    limited_command = a483.LimitedMotorCommand.update
    validate_frame = a483.A483Package.validate_frame
    motion_limits_removed = False
    first_warnings = {}
    first_nonfoot_contact = None
    ankle_names = [f"{side}_ankle_roll_joint" for side in observe_ankle_roll]
    ankles = [a483.NAMES.index(name) for name in ankle_names]
    minimum_angles = np.full(len(ankles), np.inf)
    maximum_angles = np.full(len(ankles), -np.inf)
    first_crossings = {}
    pitch_name = "right_ankle_pitch_joint"
    pitch = a483.NAMES.index(pitch_name)
    pitch_speed_peak = None
    first_pitch_speed_crossing = None
    feedback_stop = None
    with np.load(PLACEMENT, allow_pickle=False) as measured:
        np.testing.assert_array_equal(measured["joint_names"], a483.NAMES)
        rotation = Rotation.from_quat(measured["root_quat_w"], scalar_first=True).as_matrix()
        placement = measured["joint_pos"], rotation

    def build_scene(*args):
        nonlocal controller, feet
        built = scene_builder(*args)
        _, controller, feet, _, _ = built
        return built

    def record(model, data, phase, _travel, _label):
        nonlocal simulation_data, motion_limits_removed, first_nonfoot_contact
        simulation_data = data
        if unrestricted_motion and phase == a483.PLAY and not motion_limits_removed:
            motion_limits_removed = True
            model.actuator_forcelimited[controller.ctrl] = False
            model.jnt_actfrclimited[model.actuator_trnid[controller.ctrl, 0]] = False
        if rows and data.time <= rows[-1][0]:
            raise RuntimeError("MuJoCo 仿真时间异常")
        loads = np.zeros(2)
        nonfoot = set()
        for index, contact in enumerate(data.contact):
            pair = {contact.geom1, contact.geom2}
            if pair & controller.ground_geoms:
                mujoco.mj_contactForce(model, data, index, wrench)
                for side, geoms in enumerate(controller.foot_geoms):
                    if pair & geoms:
                        loads[side] += wrench[0]
                        break
                else:
                    if wrench[0] > 1:
                        nonfoot.update(model.geom(geom).name for geom in pair - controller.ground_geoms)
        if motion_limits_removed and nonfoot and first_nonfoot_contact is None:
            first_nonfoot_contact = {"time_s": float(data.time), "phase": phase, "geometries": sorted(nonfoot)}
        if not phases or phase != phases[-1]:
            events.append({"time_s": float(data.time), "phase": phase})
        phases.append(phase)
        rows.append((data.time, data.qpos.copy(), data.qvel.copy(), data.site_xpos[feet].copy(),
                     loads, data.xfrc_applied[controller.anchor].copy()))

    def observe_feedback(motor, q, dq, torque, upright):
        nonlocal feedback_stop, pitch_speed_peak, first_pitch_speed_crossing
        if unrestricted_motion:
            if not (np.isfinite(q).all() and np.isfinite(dq).all() and np.isfinite(torque).all()
                    and np.isfinite(upright)):
                return "MuJoCo 状态含非有限数值"
            problem = feedback_check(motor, q, dq, torque, upright)
            if problem is not None:
                first_warnings.setdefault((phases[-1], problem), float(simulation_data.time))
            return None
        angles = q[ankles]
        np.minimum(minimum_angles, angles, out=minimum_angles)
        np.maximum(maximum_angles, angles, out=maximum_angles)
        checked = np.clip(angles, motor.lower[ankles], motor.upper[ankles])
        crossings = np.flatnonzero(angles != checked)
        checked_q = q
        if len(crossings):
            for index in crossings:
                first_crossings.setdefault(ankle_names[index], {
                    "time_s": float(simulation_data.time), "angle_deg": float(np.rad2deg(angles[index]))
                })
            checked_q = q.copy()
            checked_q[ankles] = checked
        checked_dq = dq
        speed_limit = motor.measured_speed_limit
        if observe_right_ankle_pitch_speed and np.isfinite(dq[pitch]):
            speed = float(abs(dq[pitch]))
            pitch_speed_peak = max(pitch_speed_peak or 0., speed)
            if speed > speed_limit:
                if first_pitch_speed_crossing is None:
                    first_pitch_speed_crossing = {"time_s": float(simulation_data.time), "speed_rad_s": speed}
                # 仅在停发检查的副本中处理，积分和控制观测继续使用实测速度。
                checked_dq = dq.copy()
                checked_dq[pitch] = np.copysign(speed_limit, dq[pitch])
        problem = feedback_check(motor, checked_q, checked_dq, torque, upright)
        if problem is not None:
            outside = (checked_q < motor.lower) | (checked_q > motor.upper)
            feedback_stop = {
                "time_s": float(simulation_data.time), "phase": phases[-1],
                "joints_outside_soft_limits_deg": {
                    a483.NAMES[i]: float(np.rad2deg(q[i])) for i in np.flatnonzero(outside)
                },
                "joints_above_speed_limits_rad_s": {
                    a483.NAMES[i]: float(dq[i]) for i in np.flatnonzero(np.abs(checked_dq) > speed_limit)
                },
                "pelvis_tilt_deg": float(np.rad2deg(np.arccos(np.clip(upright, -1, 1)))),
                "fastest_joint": a483.NAMES[int(np.abs(dq).argmax())],
                "maximum_joint_speed_rad_s": float(np.abs(dq).max()),
            }
        return problem

    def raw_command(motor, raw, q, dq, *, gains=None, support_torque=0., limit_left_knee=False):
        if not motion_limits_removed:
            return limited_command(motor, raw, q, dq, gains=gains, support_torque=support_torque,
                                   limit_left_knee=limit_left_knee)
        motor.previous = raw.copy()
        return raw, np.broadcast_to(support_torque, raw.shape)

    def validate_simulated_frame(package, frame, state):
        if not motion_limits_removed:
            validate_frame(package, frame, state)
        elif not np.isfinite(frame).all():
            raise RuntimeError("MuJoCo 电机指令含非有限数值")

    controller = feet = simulation_data = None
    result = None
    stopped = None
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(align_sim.scene, "build_scene", build_scene))
            if unrestricted_motion or ankles or observe_right_ankle_pitch_speed:
                stack.enter_context(patch.object(a483.LimitedMotorCommand, "check_feedback", observe_feedback))
            if unrestricted_motion:
                stack.enter_context(patch.object(a483.LimitedMotorCommand, "update", raw_command))
                stack.enter_context(patch.object(a483.A483Package, "validate_frame", validate_simulated_frame))
            result = align_sim.run(full=True, model_path=align_sim.MODEL_84000, output=output,
                                   measurement_pose=None if bundle_standing else placement,
                                   on_frame=record, reference_path=reference,
                                   harness_loaded_at_handover=harness_loaded_at_handover,
                                   skip_initial_standing=skip_initial_standing)
    except RuntimeError as error:
        stopped = str(error)

    fixture = a483.HERE / "assets/standing.npz" if bundle_standing else PLACEMENT
    summary = {"reference": str(reference), "model": str(align_sim.MODEL_84000),
               "locked_standing_measurement": str(fixture), "events": events,
               "harness_loaded_at_handover": harness_loaded_at_handover,
               "initial_standing_check_skipped": skip_initial_standing,
               "completed": result is not None, "stopped": stopped}
    if unrestricted_motion:
        summary["unrestricted_motion"] = {
            "feedback_limits_recorded_without_stopping": True,
            "command_and_actuator_limits_removed_at_play_start": motion_limits_removed,
            "first_feedback_limit_crossings": [
                {"phase": phase, "reason": reason, "time_s": time_s}
                for (phase, reason), time_s in first_warnings.items()
            ],
            "first_nonfoot_ground_contact": first_nonfoot_contact,
        }
    if ankles:
        summary["observed_joint_soft_limits"] = {
            name: {"first_crossing": first_crossings.get(name),
                   "angle_range_deg": np.rad2deg([lo, hi]).tolist() if np.isfinite(lo) else None}
            for name, lo, hi in zip(ankle_names, minimum_angles, maximum_angles, strict=True)
        }
    if observe_right_ankle_pitch_speed:
        summary["observed_joint_speed_limit"] = {
            "joint": pitch_name,
            "first_crossing": first_pitch_speed_crossing,
            "maximum_speed_rad_s": pitch_speed_peak,
        }
    if ankles or observe_right_ankle_pitch_speed:
        summary["feedback_stop"] = feedback_stop
    if rows:
        time, pose, velocity, foot_position, foot_load, harness = map(np.asarray, zip(*rows, strict=True))
        np.savez_compressed(output / "measurements.npz", time_s=time, qpos=pose, qvel=velocity,
                            foot_position_m=foot_position, foot_load_n=foot_load, harness_wrench=harness, phase=phases)
        playing = np.asarray(phases) == a483.PLAY
        summary["recorded_play_samples"] = int(playing.sum())
        if playing.any():
            start = np.flatnonzero(playing)[0]
            end = min(np.flatnonzero(playing)[-1] + 1, len(time) - 1)
            summary["walking_displacement_m"] = float(np.linalg.norm(pose[end, :2] - pose[start, :2]))
    if result:
        summary["end_standing"] = result["end_result"]
        stable_start = time[-1] - result["end_result"]["continuous_standing_s"]
        stable = slice(np.searchsorted(time, stable_start - 1e-8), None)
        feet_delta = foot_position[stable, :, :2] - foot_position[stable.start, :, :2]
        summary["end_standing"].update(
            minimum_foot_load_n=foot_load[stable].min(axis=0).tolist(),
            maximum_foot_drift_mm=(1000 * np.linalg.norm(feet_delta, axis=2).max(axis=0)).tolist(),
            external_support_zero=bool(np.all(harness[stable] == 0)),
        )
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return result is not None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, default=SOURCE)
    parser.add_argument("--unloaded-at-handover", action="store_true")
    parser.add_argument("--bundle-standing", action="store_true")
    parser.add_argument("--observe-ankle-roll", choices=("left", "right"), action="append", default=[],
                        help="只在仿真中记录选定侧踝的侧摆实测角越界，继续积分")
    parser.add_argument("--skip-initial-standing", action="store_true",
                        help="卸力确认后立即播放，结束时检查站稳")
    parser.add_argument("--observe-right-ankle-pitch-speed", action="store_true",
                        help="只在仿真中记录右踝俯仰实测速度越界，继续积分")
    parser.add_argument("--unrestricted-motion", action="store_true",
                        help="只在仿真中记录运行保护，从播放开始取消位置目标与力矩限幅")
    args = parser.parse_args()
    raise SystemExit(0 if run(args.output, harness_loaded_at_handover=not args.unloaded_at_handover,
                              bundle_standing=args.bundle_standing, reference=args.reference,
                              observe_ankle_roll=tuple(dict.fromkeys(args.observe_ankle_roll)),
                              skip_initial_standing=args.skip_initial_standing,
                              observe_right_ankle_pitch_speed=args.observe_right_ankle_pitch_speed,
                              unrestricted_motion=args.unrestricted_motion) else 1)
