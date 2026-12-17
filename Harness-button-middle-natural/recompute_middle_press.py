"""用保存的中位日志重算右臂按压姿态。此入口只做离线计算。"""

import argparse
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

import numpy as np

from plan_button import MOTION, PACKAGE, REFERENCES, save_json

sys.path.insert(0, str(MOTION / "G1_work"))

from button_deployment.__main__ import BUNDLE, LIMITS, load_calibrated_clip
from button_deployment.arm_gravity import MiddleArmGravity
from button_deployment.live_planner import plan_from_anchor
from standing_handover_fixed import a483
from button_deployment.press_kinematics import RecordedArm, make_waypoints
from standing_handover_fixed.a483_reach import MAX_ERROR_M, RIGHT_ARM_JOINTS
from standing_handover_fixed.geometry import rotation
from standing_handover_fixed.press_profile import press_step_limit
from standing_handover_fixed.robot_standing import predicted_torque


def read_lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def check_motor_commands(package, entry, desired, states, original, previous, anchor_base, *,
                         gravity_enabled, lift_frames, shoulder_roll_feedforward=False, full_arm_feedforward=False):
    support = np.zeros_like(desired)
    if gravity_enabled:
        gravity = MiddleArmGravity(
            shoulder_roll=shoulder_roll_feedforward, full_arm=full_arm_feedforward, motor=package.motor,
        )
        support[:, gravity.joint_indices] = gravity.profile(entry, desired, anchor_base, lift_frames=lift_frames)
    package.motor.previous = previous.copy()
    candidate = original.copy()
    for i, (raw, state, gains) in enumerate(zip(desired, states, original[:, :, 2:4], strict=True)):
        q, dq = state[:, :2].T
        target, feedforward = package.motor.update(
            raw, q, dq, gains=gains.T, support_torque=support[i], limit_left_knee=True,
        )
        candidate[i, RIGHT_ARM_JOINTS, 0] = target[RIGHT_ARM_JOINTS]
        candidate[i, RIGHT_ARM_JOINTS, 4] = feedforward[RIGHT_ARM_JOINTS]
        try:
            package.validate_frame(candidate[i], state)
        except RuntimeError as error:
            estimated = predicted_torque(candidate[i], state)
            axes = np.flatnonzero(
                (np.abs(estimated) > package.motor.estimated_torque_limit)
                | (np.abs(candidate[i, :, 4]) > package.motor.torque_limit)
                | (candidate[i, :, 0] < package.motor.lower)
                | (candidate[i, :, 0] > package.motor.upper)
            )
            details = ", ".join(a483.NAMES[j] for j in axes)
            raise ValueError(f"第 {i + 1} 帧 {error} {details}".rstrip()) from error
    torque = np.array([predicted_torque(frame, state)
                       for frame, state in zip(candidate, states, strict=True)])
    if not np.allclose(candidate[:, RIGHT_ARM_JOINTS, 0], desired[:, RIGHT_ARM_JOINTS], atol=1e-9, rtol=0):
        raise ValueError("候选右臂角度经过控制器限速后发生变化")
    return candidate, torque


def recompute(run, out):
    package = a483.A483Package(BUNDLE, LIMITS)
    events = read_lines(run / "live_targets.jsonl")
    anchors = [row for row in events if row["event"] == "anchored"]
    armed = [row for row in events if row["event"] == "armed"]
    if len(anchors) != 1 or not armed:
        raise ValueError("回放需有一次站姿锚定以及已装填的中位目标")
    rows = read_lines(run / "driven_joints.jsonl")
    play_frames = [i for i, row in enumerate(rows) if row["phase"] == a483.PLAY and not row.get("press_wait")]
    if not play_frames or play_frames[0] == 0:
        raise ValueError("记录中缺少动作帧或接管后的站立帧")
    i0 = play_frames[0]
    ready = [row for row in rows[:i0] if row["phase"] == a483.READY]
    if not ready:
        raise ValueError("记录中缺少站稳锚定时的反馈")
    selected = [row for row in armed if row["time_ns"] <= rows[i0]["time_ns"]]
    if not selected:
        raise ValueError("记录中缺少本次动作开始前的装填目标")
    aim = selected[-1]["aim"]
    if aim["reference"] != REFERENCES["middle"]:
        raise ValueError("本入口使用中位 A484 的记录")
    entry, clip, ref_pelvis = load_calibrated_clip(package, aim["reference"])
    if len(play_frames) != aim["reference_frames"]:
        raise ValueError("本入口重算只包含一次完整按键动作的记录")
    play = [rows[i] for i in play_frames]
    if ([row["step"] for row in play] != list(range(aim["reference_frames"]))
            or any(row["phase"] != a483.PLAY for row in rows[i0:play_frames[-1] + 1])):
        raise ValueError("动作帧记录不连续")
    anchor = ready[0]
    anchor_base = rotation(anchor["quaternion_wxyz"])
    anchor_q = np.asarray(anchor["state"])[:, 0]
    _, verified = plan_from_anchor(entry, clip, ref_pelvis, package, (anchor_q, anchor_base), aim["anchor_target_m"],
                                   tcp_site=aim.get("tcp_site"))
    np.testing.assert_allclose(verified["target_m"], aim["target_m"], atol=1e-9, rtol=0)
    np.testing.assert_allclose(verified["maximum_press_error_m"], aim["maximum_press_error_m"], atol=1e-9, rtol=0)

    states = np.asarray([row["state"] for row in play])
    original = np.asarray([row["command"] for row in play])
    bases = np.stack([rotation(row["quaternion_wxyz"]) for row in play])
    recorded = RecordedArm(states[:, :, 0], bases, anchor_base, tcp_site=aim.get("tcp_site"))
    measured_arm = states[:, RIGHT_ARM_JOINTS, 0]
    command_arm = original[:, RIGHT_ARM_JOINTS, 0]
    measured_tip = recorded.positions(measured_arm)
    command_tip = recorded.positions(command_arm)
    marker = np.asarray(aim["foot_relative_target_m"])
    goals, blend, span = make_waypoints(marker, command_tip, entry)
    step = package.motor.step_limit
    motor = package.motor
    kp = original[:, RIGHT_ARM_JOINTS, 2]
    kd = original[:, RIGHT_ARM_JOINTS, 3]
    if not np.isfinite(kp).all() or (kp <= 0).any():
        raise ValueError("记录中的右臂位置增益无效")
    feedforward_limit = motor.torque_limit[RIGHT_ARM_JOINTS]
    estimated_limit = motor.estimated_torque_limit[RIGHT_ARM_JOINTS]
    reserve = motor.torque_reserve_nm[RIGHT_ARM_JOINTS]
    # 限制位置项与阻尼项的合力矩，让原控制器能在前馈范围内保留已有力矩余量。
    position_torque_max = feedforward_limit + np.maximum(0.0, estimated_limit - reserve)
    velocity_term = kd * states[:, RIGHT_ARM_JOINTS, 1]
    q_min = measured_arm + (velocity_term - position_torque_max) / kp
    q_max = measured_arm + (velocity_term + position_torque_max) / kp
    bounds = np.stack((
        np.maximum(motor.lower[RIGHT_ARM_JOINTS], q_min),
        np.minimum(motor.upper[RIGHT_ARM_JOINTS], q_max),
    ), axis=-1)
    arm = recorded.solve(measured_arm, command_arm, goals, blend, bounds, step, span,
                         lift_step=press_step_limit(motor))
    hand = recorded.positions(arm)
    start, lifted, align, first, last, withdraw, finish = span
    close = slice(align, withdraw + 1)
    hold = slice(first, last + 1)
    center = entry.press_frame - 1
    close_error = float(np.linalg.norm(hand[close] - goals[close], axis=1).max())
    max_face_error = float(np.linalg.norm(hand[close, 1:] - marker[1:], axis=1).max())
    arm_speed = np.abs(np.diff(arm, axis=0)) / package.dt
    speed_step, speed_axis = np.unravel_index(arm_speed.argmax(), arm_speed.shape)
    frame_step = arm_speed.max() * package.dt
    clearance = float(np.min(marker[0] - hand[:align + 1, 0]))
    presses = np.flatnonzero((hand[:-1, 0] < marker[0]) & (hand[1:, 0] >= marker[0]))
    retreats = np.flatnonzero((hand[:-1, 0] >= marker[0]) & (hand[1:, 0] < marker[0]))
    report = {
        "source_run": run.name, "reference": aim["reference"], "frames": len(play),
        "anchor_target_m": aim["anchor_target_m"], "ground_target_m": marker.tolist(),
        "stages_one_based": dict(zip(
            ("blend_start", "lifted", "aligned", "press_start", "press_end", "withdrawn", "returned"),
            [frame + 1 for frame in span], strict=True,
        )),
        "press_extension_m": entry.press_offset[0],
        "max_waypoint_error_mm": 1000 * close_error,
        "max_lateral_vertical_error_mm": 1000 * max_face_error,
        "min_tip_clearance_before_push_mm": 1000 * clearance,
        "forward_plane_crossing_frame_pairs": [[int(i + 1), int(i + 2)] for i in presses],
        "retreat_plane_crossing_frame_pairs": [[int(i + 1), int(i + 2)] for i in retreats],
        "max_right_arm_speed_rad_s": float(arm_speed.max()),
        "max_right_arm_speed_frames": [int(speed_step + 1), int(speed_step + 2)],
        "max_right_arm_speed_joint": a483.NAMES[RIGHT_ARM_JOINTS[speed_axis]],
        "press_max_right_arm_speed_rad_s": float(arm_speed[first:last].max()),
        "motor_target_speed_limit_rad_s": package.motor.target_speed,
        "reference_frame_recorded_tip_error_mm": (1000 * (measured_tip[center] - marker)).tolist(),
        "reference_frame_original_command_tip_error_mm": (1000 * (command_tip[center] - marker)).tolist(),
        "reference_frame_candidate_tip_error_mm": (1000 * (hand[center] - marker)).tolist(),
        "press_candidate_lateral_vertical_peak_mm": float(1000 * np.linalg.norm(hand[hold, 1:] - marker[1:], axis=1).max()),
        "right_shoulder_pitch_position_deg": {
            "measured": float(np.rad2deg(states[center, a483.RIGHT_SHOULDER_PITCH, 0])),
            "original_command": float(np.rad2deg(original[center, a483.RIGHT_SHOULDER_PITCH, 0])),
            "candidate": float(np.rad2deg(arm[center, list(RIGHT_ARM_JOINTS).index(a483.RIGHT_SHOULDER_PITCH)])),
        },
    }
    save_json(out / "summary.json", report)
    if (close_error > MAX_ERROR_M or max_face_error > MAX_ERROR_M or frame_step > step + 1e-8
            or clearance <= 0 or len(presses) != 1 or len(retreats) != 1
            or not align <= presses[0] < first <= last <= retreats[0] < withdraw):
        raise ValueError(f"离线手端轨迹或关节速度核对未通过，请查看 {out / 'summary.json'}")
    np.testing.assert_array_equal(arm[:start + 1], command_arm[:start + 1])
    np.testing.assert_array_equal(arm[finish:], command_arm[finish:])

    desired = original[:, :, 0].copy()
    desired[:, RIGHT_ARM_JOINTS] = arm
    previous = np.asarray(rows[i0 - 1]["command"])[:, 0]
    gravity_enabled = "arm_gravity_peak_nm" in aim
    gravity_axes = aim.get("arm_gravity_joint_names", ())
    shoulder_roll_feedforward = a483.NAMES[a483.RIGHT_SHOULDER_ROLL] in gravity_axes
    full_arm_feedforward = list(gravity_axes) == [a483.NAMES[i] for i in a483.ARM_GRAVITY_FULL_JOINTS]
    candidate, torque = check_motor_commands(
        package, entry, desired, states, original, previous, anchor_base,
        gravity_enabled=gravity_enabled, lift_frames=(start + 1, lifted + 1),
        shoulder_roll_feedforward=shoulder_roll_feedforward,
        full_arm_feedforward=full_arm_feedforward,
    )
    unaffected = [joint for joint in range(len(a483.NAMES)) if joint not in RIGHT_ARM_JOINTS]
    np.testing.assert_array_equal(candidate[:, unaffected], original[:, unaffected])
    report["gravity_feedforward"] = gravity_enabled
    report["shoulder_roll_feedforward"] = shoulder_roll_feedforward
    report["full_arm_feedforward"] = full_arm_feedforward
    report["right_arm_peak_abs_torque_nm"] = dict(zip(
        [a483.NAMES[j] for j in RIGHT_ARM_JOINTS], np.abs(torque[:, RIGHT_ARM_JOINTS]).max(axis=0).tolist(), strict=True,
    ))
    report["right_arm_motor_torque_limit_nm"] = package.motor.torque_limit[RIGHT_ARM_JOINTS].tolist()
    report["right_arm_estimated_torque_limit_nm"] = estimated_limit.tolist()
    report["offline_validation_passed"] = True
    np.savez_compressed(
        out / "candidate_press.npz", joint_names=np.array(a483.NAMES),
        candidate_position_rad=candidate[:, :, 0], candidate_feedforward_nm=candidate[:, :, 4],
        combined_torque_nm=torque, marker_m=marker, measured_hand_m=measured_tip,
        original_command_hand_m=command_tip, candidate_hand_m=hand,
        desired_hand_m=goals, measured_body_qpos=recorded.poses, frame_time_ns=[row["time_ns"] for row in play],
    )
    save_json(out / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="Harness-button/runs 下保存真机反馈的目录名")
    args = parser.parse_args()
    runs = (PACKAGE / "runs").resolve()
    run = runs / args.run
    if run.parent != runs or run.resolve().parent != runs or not run.is_dir():
        parser.error("请输入本目录 runs 下已存在的运行目录名")
    out = Path(mkdtemp(prefix=f"{run.name}-press-offline-", dir=runs))
    print(f"离线结果目录 {out}", flush=True)
    print(json.dumps(recompute(run, out), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
