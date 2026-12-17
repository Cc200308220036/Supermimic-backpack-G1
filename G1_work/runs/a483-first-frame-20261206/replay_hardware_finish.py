"""从真机 A483 收手阶段的实测反馈开始闭环回放。"""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import minimize_scalar

from replay_balance_factors import BUNDLE, OUT, ROOT, SOURCE, ReferenceEvaluator, a483, hold, scene, with_physics
from replay_contacts import FootContacts, MIN_AIR_CLEARANCE_MM, MIN_AIR_TIME_S, MIN_LOAD_N, summarize
from run import FOOT_FRICTION
from standing_handover_fixed.robot_standing import StandingPlan, predicted_torque, rotation


MIN_LANDING_CHANGE_MM = 10.0
MIN_SUPPORT_LOAD_N = 50.0


def read_trial(folder):
    rows = [json.loads(line) for line in (folder / "driven_joints.jsonl").open()]
    events = [json.loads(line) for line in (folder / "events.jsonl").open()]
    first_command = next(event["command"] for event in events if event["event"] == "first_motor_frame")
    playback = [index for index, row in enumerate(rows) if row["phase"] == a483.PLAY]
    tail = next(index for index, row in enumerate(rows) if row["phase"] == a483.END_HOLD)
    np.testing.assert_array_equal([rows[index]["step"] for index in playback], np.arange(216))
    assert playback == list(range(tail - 216, tail))
    assert all(rows[index]["target_submit_ns"] is not None for index in playback)
    return rows, np.asarray(first_command), playback, tail


def controller_at_frames(rows, first_command, playback, tail, indices):
    package = a483.A483Package(BUNDLE, ROOT / "checkpoint_test/configs/live_limits.a483.json")
    package.session = ReferenceEvaluator(str(a483.HERE / "assets/policy_motion.onnx"))
    trial = a483.A483Trial(package, a483.A483Reference(SOURCE, package))
    first_base = rotation(rows[0]["quaternion_wxyz"])
    plan = StandingPlan(package, first_command, np.asarray(rows[0]["state"]), first_base,
                        reference=trial.reference_for(first_base))
    trial.begin(plan, None, rows[0]["time_ns"])
    trial.handover_ns = next(row["time_ns"] for row in rows if row["phase"] == a483.HANDOVER)
    first = playback[0] - 4 * package.layout["history_length"]
    plan.control.record_position_target(np.asarray(rows[first - 1]["command"])[:, 0])
    controllers = {}
    errors = []
    for index in range(first, max(indices) + 1):
        row = rows[index]
        state = np.asarray(row["state"])
        base = rotation(row["quaternion_wxyz"])
        gyro = np.asarray(row["gyroscope_rad_s"])
        trial.step = row["step"]
        trial.phase = row["phase"]
        if trial.phase == a483.PLAY:
            trial.clip.frame = trial.step
            plan.reference = trial.clip
        elif trial.phase == a483.END_HOLD:
            plan.reference = trial.final
            trial.end_hold_ns = rows[tail]["time_ns"]
            trial.sent_times = [rows[i]["target_submit_ns"] for i in playback]
        package.motor.previous = np.asarray(rows[index - 1]["command"])[:, 0].copy()
        if index in indices:
            controllers[index] = deepcopy(trial, {id(package.session): package.session})
        command = trial.command(state, base, gyro, row["time_ns"], infer=package.infer)
        logged = np.asarray(row["command"])
        errors.append(np.abs(command - logged).max(axis=0))
        # 从日志恢复未饱和轴的模型目标，减少长序列递归回放时上一帧动作的误差。
        motor = package.motor
        available = motor.torque_limit - motor.torque_reserve_nm
        reconstructible = (np.abs(predicted_torque(logged, state)) < available - 1e-5) & (
            np.abs(logged[:, 4]) < motor.torque_limit - 1e-5
        )
        if trial.phase in (a483.PLAY, a483.END_HOLD):
            reconstructible[motor.left_knee] = False
        if trial.phase == a483.END_HOLD:
            reconstructible[a483.LEFT_WRIST_PITCH] = False
        raw = plan.control.offset + plan.control.scale * plan.control.previous_action
        raw[reconstructible] = logged[reconstructible, 0] + logged[reconstructible, 4] / logged[reconstructible, 2]
        plan.control.record_position_target(raw)
    return controllers, {index: errors[index - first] for index in indices}


def initialize_feedback(controller, row, both_feet):
    model = controller.model
    state = np.asarray(row["state"])
    data = scene.initialize(model, controller, set.union(*controller.foot_geoms), dict(
        pelvis_quaternion_wxyz=row["quaternion_wxyz"], joint_position_rad=state[:, 0],
        joint_velocity_rad_s=state[:, 1],
    ))
    data.qvel[3:6] = row["gyroscope_rad_s"]
    mujoco.mj_forward(model, data)
    lowest = []
    for geoms in controller.foot_geoms:
        points = []
        for geom in sorted(geoms):
            axis = data.geom_xmat[geom].reshape(3, 3)[:, 2]
            radius, half_length = model.geom_size[geom, :2]
            point = data.geom_xpos[geom] - np.sign(axis[2]) * half_length * axis
            point[2] -= radius
            points.append((point, model.geom_bodyid[geom]))
        lowest.append(min(points, key=lambda item: item[0][2]))
    support = int(np.argmin([point[2] for point, _ in lowest]))
    jac = np.empty((3, model.nv))
    velocities = []
    for point, body in lowest:
        mujoco.mj_jac(model, data, jac, None, point, body)
        velocities.append(jac @ data.qvel)
    data.qvel[:3] = -velocities[support]
    if both_feet:
        data.qvel[:2] = -np.mean(velocities, axis=0)[:2]
    touch_height = float(data.qpos[2])
    data.ctrl[controller.ctrl] = state[:, 2]
    weight = -model.body_subtreemass[0] * model.opt.gravity[2]

    def vertical_force_error(height):
        data.qpos[2] = height
        mujoco.mj_forward(model, data)
        # 自由骨盆的竖向约束力等于地面对整机的竖向支撑。
        return data.qfrc_constraint[2] - weight

    # 新接触点建立时支撑力可能跳变，以最接近体重的实际接触解为准。
    def force_mismatch(height):
        return abs(vertical_force_error(height))

    heights = np.linspace(touch_height - 0.015, touch_height + 0.003, 73)
    nearest = min(heights, key=force_mismatch)
    fit = minimize_scalar(force_mismatch, bounds=(nearest - 0.00025, nearest + 0.00025), method="bounded",
                          options={"xatol": 1e-7})
    loaded_height = min((nearest, fit.x), key=force_mismatch)
    load_error = vertical_force_error(loaded_height)
    np.testing.assert_allclose(data.qpos[controller.qpos], state[:, 0])
    np.testing.assert_allclose(data.qvel[controller.qvel], state[:, 1])
    return data, support, dict(ground_height_adjustment_mm=1000 * (loaded_height - touch_height),
                               estimated_support_force_N=weight + load_error, model_weight_N=weight)


def support_steps(samples, dt):
    xy, loads, heights = samples[:, :, :2], samples[:, :, 2], samples[:, :, 3]
    air = (loads < MIN_LOAD_N) & (heights >= MIN_AIR_CLEARANCE_MM)
    steps = []
    for side, name in enumerate(("left", "right")):
        edges = np.flatnonzero(np.diff(np.r_[False, air[:, side], False]))
        for first, after in edges.reshape(-1, 2):
            if (after - first) * dt + 1e-9 < MIN_AIR_TIME_S:
                continue
            window = round(0.12 / dt)
            before = max(0, first - window)
            takeoffs = np.flatnonzero(loads[before:first, side] >= MIN_LOAD_N)
            landings = np.flatnonzero(loads[after:after + window, side] >= MIN_LOAD_N)
            if not len(takeoffs) or not len(landings):
                continue
            takeoff, landing = before + takeoffs[-1], after + landings[0]
            travel = np.linalg.norm(xy[landing, side] - xy[takeoff, side])
            other_load = loads[first:after, 1 - side].min()
            if travel >= MIN_LANDING_CHANGE_MM and other_load >= MIN_SUPPORT_LOAD_N:
                steps.append(dict(foot=name, takeoff_s=takeoff * dt, landing_s=landing * dt,
                                  horizontal_landing_change_mm=travel, other_foot_min_load_N=other_load))
    return sorted(steps, key=lambda step: step["takeoff_s"])


def unloads(samples, dt):
    results = []
    for side, name in enumerate(("left", "right")):
        edges = np.flatnonzero(np.diff(np.r_[False, samples[:, side, 2] < MIN_LOAD_N, False]))
        for start, end in edges.reshape(-1, 2):
            if start == 0 or end == len(samples):
                continue
            shift = np.linalg.norm(samples[end, side, :2] - samples[start - 1, side, :2])
            results.append(dict(foot=name, from_s=start * dt, to_s=end * dt, duration_s=(end - start) * dt,
                                maximum_clearance_mm=samples[start:end, side, 3].max(),
                                horizontal_landing_change_mm=shift, other_foot_min_load_N=samples[start:end, 1 - side, 2].min()))
    return sorted(results, key=lambda result: result["from_s"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_folder", type=Path)
    folder = parser.parse_args().log_folder.resolve(strict=True)
    rows, first_command, playback, tail = read_trial(folder)
    tail_ns = rows[tail]["time_ns"]
    before_first_shift = next(i for i in range(tail, len(rows)) if rows[i]["time_ns"] >= tail_ns + 2_480_000_000)
    indices = [tail, before_first_shift]
    trials, errors = controller_at_frames(rows, first_command, playback, tail, indices)
    _, controller, feet, _, _ = scene.build_scene()
    ground = controller.ground_geoms
    soles = set.union(*controller.foot_geoms)
    offset = np.zeros(3)
    branch = with_physics(controller, FOOT_FRICTION, offset, 10, ground, soles)
    results, traces = [], {}
    for index, label in zip(indices, ("finish", "before_first_foot_change"), strict=True):
        row = rows[index]
        original = trials[index]
        dt = original.package.dt
        period_ns = round(dt * 1e9)
        for both_feet, fit in ((False, "lower_foot"), (True, "both_feet_horizontal")):
            name = f"{label}_{fit}"
            initial, support, contact_fit = initialize_feedback(branch, row, both_feet)
            original.plan.anchor = initial.site_xpos[feet[0]] - initial.site_xpos[feet[1]]
            motor_mode = np.asarray(row["command"])[:, 5]
            start = original, initial, motor_mode, period_ns
            contact = FootContacts(branch, feet, ground)
            poses = []

            def record(data):
                contact.sample(data)
                poses.append(data.qpos.copy())

            result, motion = hold(name, FOOT_FRICTION, offset, branch, feet, start, ground, soles,
                                  sample_contacts=record, initial_ns=row["time_ns"])
            samples = np.asarray(contact.samples)
            result.update(hardware_start_row=index + 1, hardware_hold_elapsed_s=(row["time_ns"] - tail_ns) / 1e9,
                          initial_lower_foot=("left", "right")[support], contact_fit=contact_fit,
                          estimated_pelvis_z_m=initial.qpos[2], estimated_pelvis_velocity_m_s=initial.qvel[:3].tolist(),
                          initial_gyro_rad_s=np.linalg.norm(row["gyroscope_rad_s"]),
                          command_target_error_rad=errors[index][0], command_feedforward_error_nm=errors[index][4],
                          contacts=summarize(samples, dt), unloaded_intervals=unloads(samples, dt),
                          support_steps=support_steps(samples, dt))
            traces[f"{name}_contacts"] = samples
            traces[f"{name}_motion"] = motion
            traces[f"{name}_qpos"] = poses
            results.append(result)
            print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)

    destination = OUT.parent / "balance-factors" / "hardware-finish"
    destination.mkdir(parents=True, exist_ok=True)
    real = [row for row in rows[tail:] if row["phase"] == a483.END_HOLD]
    report = dict(log_file=str(folder / "driven_joints.jsonl"), recorded_hold_frames=len(real),
                  real_peak_relative_foot_change_mm=max(row["relative_foot_change_mm"] for row in real),
                  model_round=76000, period_s=dt, support_step_min_landing_change_mm=MIN_LANDING_CHANGE_MM,
                  support_step_min_other_foot_load_N=MIN_SUPPORT_LOAD_N, results=results)
    (destination / "preloaded-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(destination / "preloaded-trace.npz", **traces,
                        contact_columns=["world_x_mm", "world_y_mm", "normal_load_N", "sole_clearance_mm",
                                         "loaded_contact_speed_mm_s"])


if __name__ == "__main__":
    main()
