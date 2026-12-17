"""从同一 A483 收手状态分支，比较足地摩擦和背包质心。"""

import json
from copy import copy, deepcopy
from types import SimpleNamespace

import mujoco
import numpy as np

from replay_knee import OUT, ROOT, SOURCE, ReferenceEvaluator, Replay, a483, initialize, scene
from standing_handover_fixed.robot_standing import StandingPlan, rotation


BUNDLE = a483.HERE / "assets/standing.npz"
BACKPACK = "robot/comp_Sol_bag_SLDASM_base_link"
FRICTIONS = (0.3, 0.6, 0.9, 1.2)
BACKPACK_OFFSET_M = 0.05
HOLD_SECONDS = 22


def prepare(capture, controller, feet, *, sample_contacts=None):
    package = a483.A483Package(BUNDLE, ROOT / "checkpoint_test/configs/live_limits.a483.json")
    package.session = ReferenceEvaluator(str(a483.HERE / "assets/policy_motion.onnx"))
    command = capture["last_stand_command"]
    state = capture["action_state"][0]
    start_base = rotation(capture["heading_quaternion"])
    trial = a483.A483Trial(package, a483.A483Reference(SOURCE, package))
    plan = StandingPlan(package, command, state, start_base, reference=trial.reference_for(start_base))
    trial.begin(plan, SimpleNamespace(remote=lambda: (0, 0, False)), 0)
    trial.handover_ns = -2_000_000_000
    trial.phase = a483.READY
    period_ns = round(package.dt * 1e9)
    history = zip(capture["stand_state"], capture["stand_quaternion"], capture["stand_gyro"], strict=True)
    for index, (feedback, quat, gyro) in enumerate(history, start=-len(capture["stand_state"])):
        trial.command(feedback, rotation(quat), gyro, index * period_ns, infer=package.infer)
    package.motor.previous = command[:, 0].copy()
    plan.reference = trial.clip
    trial.phase = a483.PLAY

    data = initialize(controller, feet, state, capture["action_quaternion"][0], capture["action_gyro"][0],
                      right_foot_support=False)
    replay = Replay(package, controller, data, command[:, 5])
    for index in range(len(trial.clip.joints) + 1):
        now_ns = index * period_ns
        feedback = replay.feedback()
        base = rotation(data.qpos[3:7])
        gyro = data.sensor(controller.gyro).data.copy()
        if index:
            trial.update(feedback, base, gyro, now_ns, foot_separation=data.site_xpos[feet[0]] - data.site_xpos[feet[1]])
        if trial.phase == a483.END_HOLD:
            return trial, data, replay.mode, period_ns
        if sample_contacts is not None:
            sample_contacts(data)
        command = trial.command(feedback, base, gyro, now_ns, infer=package.infer)
        trial.target_written(trial.phase, trial.step, now_ns)
        if not replay.drive(command, index + 1):
            raise RuntimeError(f"共同回放在动作结束前停发 {replay.stop}")
    raise RuntimeError("共同回放未进入末帧保持")


def with_physics(controller, friction, offset, noslip, ground, soles):
    branch = copy(controller)
    branch.model = model = copy(controller.model)
    model.opt.noslip_iterations = noslip
    model.geom_friction[sorted(ground | set(soles)), 0] = friction
    backpack = model.body(BACKPACK).id
    if np.any(offset):
        rotation_to_torso = rotation(model.body_quat[backpack])
        model.body_ipos[backpack] += rotation_to_torso.T @ offset
        mujoco.mj_setConst(model, mujoco.MjData(model))
    return branch


def hold(case, friction, offset, branch, feet, start, ground, soles, *, sample_contacts=None, initial_ns=None):
    original, initial_data, mode, period_ns = start
    session = original.package.session
    trial = deepcopy(original, {id(session): session})
    model = branch.model
    data = mujoco.MjData(model)
    mujoco.mj_copyData(data, model, initial_data)
    mujoco.mj_forward(model, data)
    np.testing.assert_array_equal(data.qpos, initial_data.qpos)
    np.testing.assert_array_equal(data.qvel, initial_data.qvel)
    np.testing.assert_array_equal(data.xfrc_applied, 0.0)

    package = trial.package
    replay = Replay(package, branch, data, mode)
    start_feet = data.site_xpos[feet, :2].copy()
    start_ns = trial.end_hold_ns if initial_ns is None else initial_ns
    samples = []
    contact_friction = set()
    verified_s = None
    for index in range(round(HOLD_SECONDS / package.dt) + 1):
        now_ns = start_ns + index * period_ns
        if sample_contacts is not None:
            sample_contacts(data)
        feedback = replay.feedback()
        base = rotation(data.qpos[3:7])
        gyro = data.sensor(branch.gyro).data.copy()
        contact_friction.update(round(float(contact.friction[0]), 9) for contact in data.contact
                                if ((contact.geom1 in ground and contact.geom2 in soles)
                                    or (contact.geom2 in ground and contact.geom1 in soles)))
        separation = data.site_xpos[feet[0]] - data.site_xpos[feet[1]]
        metrics = trial.update(feedback, base, gyro, now_ns, foot_separation=separation)
        foot_motion_mm = 1000 * np.linalg.norm(data.site_xpos[feet, :2] - start_feet, axis=1)
        samples.append((index * package.dt, metrics["relative_foot_change_mm"], *foot_motion_mm,
                        metrics["tilt_error_deg"], metrics["gyro_rad_s"], metrics["joint_speed_rad_s"]))
        if trial.result is not None and verified_s is None:
            verified_s = index * package.dt
        if index == round(HOLD_SECONDS / package.dt):
            break
        before_drive = data.time
        try:
            command = trial.command(feedback, base, gyro, now_ns, infer=package.infer)
            completed = replay.drive(command, len(trial.sent_times) + index + 1)
        except RuntimeError as error:
            if str(error) not in ("电机目标超出站立关节位置或估算力矩范围", "目标角与实测角之差超出现场设置",
                                  "A483 前馈力矩超出关节限值"):
                raise
            replay.stop = dict(reason=str(error), offset_ms=1000 * (data.time - before_drive))
            completed = False
        if not completed:
            replay.stop["hold_elapsed_s"] = index * package.dt + replay.stop["offset_ms"] / 1000
            break

    samples = np.array(samples)
    np.testing.assert_array_equal(sorted(contact_friction), [friction])
    np.testing.assert_array_equal(data.xfrc_applied, 0.0)
    return dict(case=case, foot_contact_friction=friction, noslip_iterations=model.opt.noslip_iterations,
                backpack_com_offset_torso_xyz_mm=(1000 * offset).tolist(),
                duration_s=samples[-1, 0], verified_after_s=verified_s, stop=replay.stop,
                first_3s=peaks(samples[samples[:, 0] <= 3]), full_hold=peaks(samples)), samples


def peaks(samples):
    peak = samples[:, 1:].max(axis=0)
    return dict(relative_foot_change_mm=peak[0], left_foot_travel_mm=peak[1], right_foot_travel_mm=peak[2],
                pelvis_tilt_error_deg=peak[3], pelvis_angular_speed_rad_s=peak[4], joint_speed_rad_s=peak[5])


def check_from_start(capture, controller, feet, destination, cases):
    ground = controller.ground_geoms
    soles = set.union(*controller.foot_geoms)
    results = []
    for name, friction, offset in cases:
        branch = with_physics(controller, friction, offset, 10, ground, soles)
        try:
            start = prepare(capture, branch, feet)
        except RuntimeError as error:
            if not str(error).startswith("共同回放在动作结束前停发"):
                raise
            result = dict(case=name, action_stop=str(error))
        else:
            result, _ = hold(name, friction, offset, branch, feet, start, ground, soles)
            result["action_frames"] = len(start[0].sent_times)
        results.append(result)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    destination.mkdir(exist_ok=True)
    (destination / "from-start.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def main():
    source = OUT / "hardware-195109.npz"
    with np.load(source, allow_pickle=False) as archived:
        capture = dict(archived)
    np.testing.assert_array_equal(capture["joint_names"], a483.NAMES)
    _, controller, feet, _, _ = scene.build_scene()
    ground = controller.ground_geoms
    soles = set.union(*controller.foot_geoms)
    model = controller.model
    model.opt.noslip_iterations = 10
    model.geom_friction[sorted(ground | soles), 0] = 0.6
    start = prepare(capture, controller, feet)
    trial, data, _, _ = start
    print(f"共同回放完成 {len(trial.sent_times)} 帧，开始参数对照", flush=True)
    cases = [(f"friction_{value}", value, np.zeros(3)) for value in FRICTIONS]
    for axis, vector in zip("xyz", np.eye(3), strict=True):
        for direction, sign in (("positive", 1), ("negative", -1)):
            cases.append((f"com_{axis}_{direction}", 0.6, sign * BACKPACK_OFFSET_M * vector))

    results, traces = [], {}
    for noslip in (10, 0):
        for name, friction, offset in cases:
            branch = with_physics(controller, friction, offset, noslip, ground, soles)
            result, samples = hold(name, friction, offset, branch, feet, start, ground, soles)
            results.append(result)
            traces[f"noslip_{noslip}_{name}"] = samples
            print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)

    destination = OUT.parent / "balance-factors"
    destination.mkdir(exist_ok=True)
    report = dict(hardware_capture=source.name, hardware_run=capture["run"].item(),
                  measured_action_frames=len(capture["action_state"]), simulated_action_frames=len(trial.sent_times),
                  latest_hardware_summary="../knee-replay/hardware-speed5-201838.json",
                  reference=SOURCE.name, model_round=76000, external_support_N=0,
                  hold_seconds=HOLD_SECONDS, pelvis_position_m=data.qpos[:3].tolist(),
                  pelvis_velocity_m_s=data.qvel[:3].tolist(), backpack_mass_kg=model.body(BACKPACK).mass.item(),
                  model_mass_kg=float(model.body_mass.sum()), results=results)
    (destination / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(destination / "trace.npz", **traces,
                        columns=["time_s", "relative_foot_change_mm", "left_foot_travel_mm", "right_foot_travel_mm",
                                 "pelvis_tilt_error_deg", "pelvis_angular_speed_rad_s", "joint_speed_rad_s"])
    check_from_start(capture, controller, feet, destination,
                     [case for case in cases if case[0] in {"friction_0.3", "friction_0.6", "friction_0.9",
                                                          "com_x_positive", "com_x_negative"}])


if __name__ == "__main__":
    main()
