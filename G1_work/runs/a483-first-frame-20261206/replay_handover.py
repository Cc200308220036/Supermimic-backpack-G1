"""从真机确认接入前的反馈重建受力，对照新旧交接并验证完整动作。"""

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from align_sim import ROOT, SOURCE, OUTPUT, scene, a483, ReferenceEvaluator
from standing_handover_fixed.control import StandingModel, smoothstep
from standing_handover_fixed.remote_control import BUTTON_NAMES
from standing_handover_fixed.robot_standing import StandingPlan, predicted_torque, rotation


OUT = OUTPUT.parent / "handover-replay"
LOAD_JOINTS = [1, 4, 7, 11]


def restore_contact(controller, feet, capture):
    model = controller.model
    model.opt.noslip_iterations = 10
    sole = set.union(*controller.foot_geoms)
    model.geom_friction[sorted(sole | controller.ground_geoms), 0] = .6
    measured = capture["state"]
    data = scene.initialize(model, controller, sole, dict(
        pelvis_quaternion_wxyz=capture["quaternion"], joint_position_rad=measured[:, 0],
        joint_velocity_rad_s=np.zeros(len(measured)),
    ))

    # 静力平衡下，用两腿雅可比和实测关节力矩反推脚底力与力矩。
    # 用剩余的骨盆受力表示吊架的等效作用，再用接入前数据校准足底接触。
    jac = np.empty((6, model.nv))
    pelvis_force = data.qfrc_bias[:6].copy()
    for side, site in enumerate(feet):
        leg = slice(6 * side, 6 * (side + 1))
        dofs = controller.qvel[leg]
        mujoco.mj_jacSite(model, data, jac[:3], jac[3:], site)
        wrench = np.linalg.solve(jac[:, dofs].T, data.qfrc_bias[dofs] - measured[leg, 2])
        pelvis_force -= jac[:, :6].T @ wrench
    mujoco.mj_jacBodyCom(model, data, jac[:3], jac[3:], controller.anchor)
    support = np.linalg.solve(jac[:, :6].T, pelvis_force)

    # 补偿胶底接触点和局部姿态的差异，参数只拟合按键前的静止数据。
    fit = capture["sole_fit"]
    for side, group in enumerate(controller.foot_geoms):
        geoms = sorted(group)
        roll, pitch, dz = fit[3 * side:3 * side + 3]
        dx, dy = fit[7 + 2 * side:9 + 2 * side]
        correction = Rotation.from_euler("xy", [roll, pitch], degrees=True)
        position = model.geom_pos[geoms]
        center = position.mean(axis=0)
        model.geom_pos[geoms] = center + correction.apply(position - center) + np.array([dx, dy, dz]) / 1000
        nominal = Rotation.from_quat(model.geom_quat[geoms], scalar_first=True)
        model.geom_quat[geoms] = (correction * nominal).as_quat(scalar_first=True)
    data.qpos[2] += fit[6] / 1000
    data.xfrc_applied[controller.anchor] = support
    before = capture["command"]
    mode = before[:, 5]
    for _ in range(round(.3 / model.opt.timestep)):
        data.ctrl[controller.ctrl] = predicted_torque(before, scene.joint_feedback(controller, data, mode))
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    return data, support


def replay(package, capture, *, original):
    _, controller, feet, _, _ = scene.build_scene()
    model = controller.model
    data, supported_wrench = restore_contact(controller, feet, capture)
    initial_feet = data.site_xpos[feet, :2].copy()
    original_command = capture["command"]
    mode = original_command[:, 5]
    entry_state = scene.joint_feedback(controller, data, mode)
    reference_base = rotation(capture["quaternion"])
    trial = a483.A483Trial(package, a483.A483Reference(SOURCE, package))
    plan = StandingPlan(package, original_command, entry_state, reference_base,
                        reference=trial.reference_for(reference_base))
    clock = SimpleNamespace(now=0, buttons=0)
    trial.begin(plan, SimpleNamespace(remote=lambda: (clock.now, clock.buttons, False)), 0)
    trial.align_torque = original_command[:, 4].copy()
    trial.phase = a483.HANDOVER
    trial.handover_ns = 0

    def contacts():
        loads = np.zeros(2)
        force = np.empty(6)
        for i, contact in enumerate(data.contact):
            geoms = set(contact.geom)
            if geoms & controller.ground_geoms:
                for side, sole in enumerate(controller.foot_geoms):
                    if geoms & sole:
                        mujoco.mj_contactForce(model, data, i, force)
                        loads[side] += force[0]
        return loads

    slack = (1 << BUTTON_NAMES.index("R1")) | (1 << BUTTON_NAMES.index("Y"))
    play = (1 << BUTTON_NAMES.index("R1")) | (1 << BUTTON_NAMES.index("X"))
    duration = 8.0
    substeps = round(package.dt / model.opt.timestep)
    unload_at = None
    events = []
    poses = []
    phases = []
    halt = None
    peak_speed = 0.
    peak_displacement = np.zeros(2)
    peak_separation = 0.
    min_loads = contacts()
    slip_onset = None
    independent_loads = None
    update_observation = (patch.object(StandingModel, "record_position_target", lambda *_: None)
                          if original else nullcontext())
    with update_observation, patch.object(a483.runtime, "monotonic_ns", lambda: clock.now):
        plan.control.record_position_target(original_command[:, 0])
        for step in range(round((1.4 if original else 30) / package.dt) + 1):
            elapsed = step * package.dt
            clock.now = round(elapsed * 1e9)
            clock.buttons = 0
            loads = contacts()
            if trial.phase == a483.WAIT_SLACK and elapsed >= unload_at + duration + 1 and loads.min() >= 10:
                clock.buttons = slack
            elif trial.phase == a483.READY and loads.min() >= 10:
                clock.buttons = play
            state = scene.joint_feedback(controller, data, mode)
            base = rotation(data.qpos[3:7])
            gyro = data.sensor(controller.gyro).data.copy()
            separation = data.site_xpos[feet[0]] - data.site_xpos[feet[1]]
            metrics = trial.update(state, base, gyro, clock.now, foot_separation=separation)
            if not events or trial.phase != events[-1]["phase"]:
                events.append(dict(elapsed_s=elapsed, phase=trial.phase))
                print(f"{elapsed:.2f} 秒  {trial.phase}", flush=True)
                if trial.phase == a483.WAIT_SLACK:
                    unload_at = elapsed + 1.5
                elif trial.phase == a483.STAND and independent_loads is None:
                    independent_loads = loads.copy()
            poses.append(data.qpos.copy())
            phases.append(trial.phase)
            if trial.result is not None:
                break
            support = 1 if unload_at is None else 1 - smoothstep((elapsed - unload_at) / duration)
            data.xfrc_applied[controller.anchor] = support * supported_wrench
            command = trial.command(state, base, gyro, clock.now, infer=package.infer)
            trial.target_written(trial.phase, trial.step, clock.now)
            for substep in range(substeps):
                state = scene.joint_feedback(controller, data, mode)
                speed = np.abs(state[:, 1]).max()
                peak_speed = max(peak_speed, speed)
                if trial.phase in (a483.HANDOVER, a483.WAIT_SLACK, a483.STAND, a483.READY):
                    delta = data.site_xpos[feet, :2] - initial_feet
                    peak_displacement = np.maximum(peak_displacement, 1000 * np.linalg.norm(delta, axis=1))
                    peak_separation = max(peak_separation, 1000 * np.linalg.norm(delta[0] - delta[1]))
                    min_loads = np.minimum(min_loads, contacts())
                    if peak_separation > 10 and slip_onset is None:
                        slip_onset = elapsed + substep * model.opt.timestep
                problem = package.motor.check_feedback(state[:, 0], state[:, 1], state[:, 2], data.xmat[controller.anchor, 8])
                if problem is not None:
                    halt = dict(elapsed_s=elapsed + substep * model.opt.timestep, reason=problem,
                                fastest_joint=a483.NAMES[int(np.abs(state[:, 1]).argmax())])
                    break
                package.validate_frame(command, state)
                data.ctrl[controller.ctrl] = predicted_torque(command, state)
                mujoco.mj_step(model, data)
            if halt is not None:
                break
            mujoco.mj_forward(model, data)

    log = dict(events=events, stop=halt, final_metrics=metrics, a483_frames_sent=len(trial.sent_times),
               first_10mm_separation_change_s=slip_onset,
               feet_peak_shift_mm=peak_displacement.tolist(), feet_peak_relative_change_mm=peak_separation,
               peak_joint_speed_rad_s=peak_speed, minimum_foot_load_n=min_loads.tolist(),
               start_load_joint_torque_nm=dict(zip((a483.NAMES[i] for i in LOAD_JOINTS), entry_state[LOAD_JOINTS, 2].tolist())),
               start_max_leg_angle_error_deg=float(np.rad2deg(np.abs(entry_state[:12, 0] - capture["state"][:12, 0])).max()),
               calibrated_support_wrench=supported_wrench.tolist(), result=trial.result,
               independent_foot_load_n=None if independent_loads is None else independent_loads.tolist(),
               final_support_wrench=data.xfrc_applied[controller.anchor].tolist())
    return log, poses, phases


def main():
    package = a483.A483Package(a483.HERE / "assets/standing.npz", ROOT / "checkpoint_test/configs/live_limits.a483.json")
    package.session = ReferenceEvaluator(str(a483.HERE / "assets/policy_motion.onnx"))
    with np.load(OUT / "hardware-contact.npz", allow_pickle=False) as stored:
        capture = dict(stored)
    np.testing.assert_array_equal(capture["joint_names"], a483.NAMES)
    geometry = package.geometry
    hardware_feet = np.stack([geometry.separation(state[:, 0], rotation(quat))
                             for state, quat in zip(capture["recorded_state"], capture["recorded_quaternion"], strict=True)])
    hardware_shift = 1000 * np.linalg.norm(hardware_feet[:, :2] - hardware_feet[0, :2], axis=1).max()
    with patch.object(package.motor, "measured_speed_limit", 3.0):
        original, _, _ = replay(package, capture, original=True)
    revised, poses, phases = replay(package, capture, original=False)
    report = dict(hardware_run=capture["run"].item(), hardware_peak_relative_foot_change_mm=hardware_shift,
                  trial_speed_limit_rad_s=package.motor.measured_speed_limit,
                  hardware_start_load_joint_torque_nm=dict(zip((a483.NAMES[i] for i in LOAD_JOINTS), capture["state"][LOAD_JOINTS, 2].tolist())),
                  original=original, revised=revised)
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(OUT / "trace.npz", fps=1 / package.dt, qpos=poses, phase=phases)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if original["feet_peak_relative_change_mm"] < 20:
        raise RuntimeError("旧版接入未重现明显脚位变化")
    if (revised["result"] is None or revised["result"]["a483_frames_sent"] != 216
            or max(revised["feet_peak_shift_mm"]) > 10 or min(revised["minimum_foot_load_n"]) < 10
            or any(revised["final_support_wrench"])):
        raise RuntimeError("修订版在真机受力重建工况下未通过全程检查")


if __name__ == "__main__":
    main()
