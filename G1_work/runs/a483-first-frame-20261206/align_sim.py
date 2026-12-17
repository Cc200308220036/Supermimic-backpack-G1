"""用 A483 真机控制流程仿真首帧对齐、卸力、站立和按键。"""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from onnx.reference import ReferenceEvaluator

from standing_handover import simulate as scene
from standing_handover_fixed import a483
from standing_handover_fixed.control import smoothstep
from standing_handover_fixed.remote_control import BUTTON_NAMES, MODEL_BUTTONS
from standing_handover_fixed.robot_standing import StandingPlan, predicted_torque, rotation


ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "G1_work"
OUTPUT = Path(__file__).resolve().parent / "alignment"
SOURCE = (WORK / "runs/bones-seed-paper-129514-20261127/references/231018"
          / "high_button_push_001__A483.npz")
MODEL_84000 = ROOT / "checkpoint_test/motion-10frames-round-084000/policy_motion.onnx"
BUTTON = "a483_button"


def run(*, full=False, model_path=None, target=None, output=None, show=False, prepared=None,
        measurement_pose=None, on_frame=None, reference_path=None, harness_loaded_at_handover=False,
        skip_initial_standing=False):
    if target is not None:
        full = True
        model_path = model_path or MODEL_84000
    bundle = a483.HERE / "assets/standing.npz"
    if prepared is None:
        limits = ROOT / "checkpoint_test/configs/live_limits.a483.json"
        package = a483.A483Package(bundle, limits)
        source = SOURCE if reference_path is None else reference_path
        clip_type = a483.ActionReference if reference_path is not None and target is None else a483.A483Reference
        clip = clip_type(source, package)
        aim = clip.aim_at(package, target) if target is not None else None
    else:
        package, source, clip, aim = prepared
        full, target = True, aim["target_m"]
        model_path = model_path or MODEL_84000
    with patch.object(scene, "BUNDLE", bundle):
        _, controller, feet, _, _ = scene.build_scene()
    model = controller.model
    model.opt.noslip_iterations = 10
    sole_geoms = sorted(set.union(*controller.foot_geoms))
    with np.load(bundle, allow_pickle=False) as fixture:
        start_q, start_quat = fixture["captured_q"], fixture["captured_quat"]
    if measurement_pose is not None:
        start_q, start_base = measurement_pose
        start_quat = Rotation.from_matrix(start_base).as_quat(scalar_first=True)
    data = scene.initialize(model, controller, sole_geoms, dict(
        joint_position_rad=start_q, joint_velocity_rad_s=np.zeros_like(start_q),
        pelvis_quaternion_wxyz=start_quat,
    ))
    trial = a483.A483Trial(package, clip, align_only=not full)
    if full:
        package.session = ReferenceEvaluator(str(model_path or a483.HERE / "assets/policy_motion.onnx"))
    modes = np.ones(len(start_q))
    start_rotation = rotation(data.qpos[3:7])
    desired = trial.reference_for(start_rotation)
    quat = Rotation.from_matrix(desired.rotation).as_quat(scalar_first=True)
    ref_data = scene.initialize(model, controller, sole_geoms, dict(
        joint_position_rad=desired.q, joint_velocity_rad_s=np.zeros_like(start_q),
        pelvis_quaternion_wxyz=quat,
    ))
    initial_position = data.qpos[:3].copy()
    landing_position = ref_data.qpos[:3].copy()
    button_samples = []
    if aim is not None:
        from evaluation import wall_buttons as wall

        x, y, z = target
        button_height = aim.get("height_above_ground_m", float(z + landing_position[2]))
        yaw = np.arctan2(desired.rotation[1, 0], desired.rotation[0, 0])
        heading = Rotation.from_euler("z", yaw)
        frame_quaternion = heading.as_quat(scalar_first=True)
        placement_xy = landing_position[:2].copy()
        if measurement_pose is not None:
            # 落地时对齐物理模型里的双足中点，墙和键帽按测量站姿独立布置。
            landing_position[:2] += (data.site_xpos[feet, :2].mean(axis=0)
                                     - ref_data.site_xpos[feet, :2].mean(axis=0))
            x, y, measured_z = aim["measurement_target_m"]
            placement_xy = initial_position[:2]
            # 初始化为足底接触预留了压入量，布置世界键帽时还原地面基准。
            button_height = float(initial_position[2] + scene.INITIAL_SOLE_PENETRATION_M + measured_z)

        def add_button(spec):
            wall_x = x + (wall.WALL_X - wall.FACE_X)
            wall.add_wall(spec, pads={BUTTON: (y, button_height, None)}, wall_x=wall_x)
            frame = spec.worldbody.add_frame(pos=[*placement_xy, 0], quat=frame_quaternion)
            spec.geom("wall").set_frame(frame)
            spec.geom(BUTTON + "_mount").set_frame(frame)
            spec.body(BUTTON).set_frame(frame)

        with patch.object(scene, "BUNDLE", bundle):
            _, controller, feet, _, _ = scene.build_scene(add_button)
        model = controller.model
        model.opt.noslip_iterations = 10
        sole_geoms = sorted(set.union(*controller.foot_geoms))
        data = scene.initialize(model, controller, sole_geoms, dict(
            joint_position_rad=start_q, joint_velocity_rad_s=np.zeros_like(start_q),
            pelvis_quaternion_wxyz=start_quat,
        ))
        button_geom = model.geom(BUTTON).id
        pads = {button_geom: 0}
        slider = model.joint(BUTTON).qposadr.item()
        hand = model.geom("robot/right_hand_collision").id
        wall_id = model.geom("wall").id
        aim = dict(aim, simulated_button_height_m=button_height)
        aim.setdefault("height_above_ground_m", button_height)
        if measurement_pose is not None:
            face = data.geom_xpos[button_geom] - heading.apply([wall.HALF_THICKNESS, 0, 0])
            landing_pelvis = landing_position + [0, 0, scene.INITIAL_SOLE_PENETRATION_M]
            actual_target = heading.inv().apply(face - landing_pelvis)
            aim.update(simulated_reference_target_m=actual_target.tolist(),
                       simulated_placement_error_mm=float(1000 * np.linalg.norm(actual_target - target)))
        print(f"键帽相对动作首帧站姿骨盆 {list(target)} 米，"
              f"按压段最大逆解误差 {1000*aim['maximum_press_error_m']:.1f} 毫米", flush=True)
    first = scene.joint_feedback(controller, data, modes)
    pitch_path = Slerp([0, 1], Rotation.from_matrix(np.stack((start_rotation, desired.rotation))))
    torso = controller.anchor
    weight = -model.opt.gravity[2] * model.body_subtreemass[torso]
    plan = StandingPlan(package, package.damping_frame(first), first, start_rotation, reference=desired)
    clock = SimpleNamespace(now=0, buttons=0)
    observer = SimpleNamespace(remote=lambda: (clock.now, clock.buttons, False))
    trial.begin(plan, observer, 0)
    dt = package.dt
    substeps = round(dt / model.opt.timestep)
    poses, phases, events = [], [], []
    last_phase = None
    lower_at = None
    air_result = None
    land_confirm_since = None
    unload_at = None
    slack_was_ready = False
    play_ready_since = None
    independent_load = None
    air_clearance = None
    peak_torque = 0.0
    wrench = np.zeros(6)

    def contact_loads():
        loads = np.zeros(2)
        for index, contact in enumerate(data.contact):
            pair = set(contact.geom)
            if not pair & controller.ground_geoms:
                continue
            for side, geoms in enumerate(controller.foot_geoms):
                if pair & geoms:
                    mujoco.mj_contactForce(model, data, index, wrench)
                    loads[side] += wrench[0]
        return loads

    lift_buttons = (1 << BUTTON_NAMES.index("R1")) | (1 << BUTTON_NAMES.index("上"))
    slack_buttons = (1 << BUTTON_NAMES.index("R1")) | (1 << BUTTON_NAMES.index("Y"))
    play_buttons = (1 << BUTTON_NAMES.index("R1")) | (1 << BUTTON_NAMES.index("X"))
    unload_s = 8.0
    bench_limit = round((55 if full else 25) / dt)
    if show:
        from mujoco.viewer import launch_passive

        viewing = launch_passive(model, data)
    else:
        viewing = nullcontext()
    with viewing as viewer, patch.object(a483.runtime, "monotonic_ns", lambda: clock.now):
        started = monotonic()
        for step in range(bench_limit + 1):
            t = step * dt
            if viewer is not None and not viewer.is_running():
                raise RuntimeError("仿真窗口已关闭")
            clock.now = round(t * 1e9)
            clock.buttons = 0
            if 3.0 <= t <= 3.7:
                clock.buttons = lift_buttons
            loads = contact_loads()
            state = scene.joint_feedback(controller, data, modes)
            base = rotation(data.qpos[3:7])
            gyro = data.sensor(controller.gyro).data.copy()
            if (lower_at is not None and t >= lower_at + 3.5 and trial.phase == a483.FEET_READY
                    and loads.min() >= 10 and loads.sum() >= .5 * weight):
                land_confirm_since = t if land_confirm_since is None else land_confirm_since
                clock.buttons = MODEL_BUTTONS if t - land_confirm_since >= 1.25 else 0
            else:
                land_confirm_since = None
            foot_separation = data.site_xpos[feet[0]] - data.site_xpos[feet[1]]
            if unload_at is not None and t >= unload_at + unload_s + 1 and trial.phase == a483.WAIT_SLACK:
                readiness = trial.metrics(state, base, gyro, foot_separation)
                _, speed_limit, tilt_limit, gyro_limit, _ = a483.STANDING_LIMITS
                ready = (loads.min() >= 10 and readiness["joint_speed_rad_s"] <= speed_limit
                         and readiness["tilt_error_deg"] <= tilt_limit and readiness["gyro_rad_s"] <= gyro_limit)
                # 先提交一拍松键，站姿平稳后再重新按下确认。
                if ready and slack_was_ready:
                    clock.buttons = slack_buttons
                slack_was_ready = ready
            if trial.phase == a483.READY and loads.min() >= 10:
                play_ready_since = t if play_ready_since is None else play_ready_since
                clock.buttons = play_buttons if t - play_ready_since >= .5 else 0
            else:
                play_ready_since = None
            phase = trial.phase
            metrics = trial.update(state, base, gyro, clock.now, foot_separation=foot_separation)
            if trial.phase == a483.STAND and phase == a483.WAIT_SLACK:
                independent_load = loads.copy()
                if skip_initial_standing:
                    trial.independent_result = {"standing_check_skipped": True}
                    trial.plan.reference = trial.clip
                    trial.clip.frame = trial.step = 0
                    trial.phase = a483.PLAY
            if trial.phase != last_phase:
                events.append(dict(time_s=t, phase=trial.phase))
                print(f"{t:.2f} 秒  {trial.phase}", flush=True)
                last_phase = trial.phase
            if trial.phase == a483.HOLD and phase == a483.CHECK_AIR:
                lower_at = t
                air_result = metrics
            if trial.phase == a483.ALIGN and phase == a483.WAIT_LIFT:
                soles = data.geom_xpos[sole_geoms, 2] - model.geom_size[sole_geoms, 0]
                soles -= np.abs(data.geom_xmat[sole_geoms, 8]) * model.geom_size[sole_geoms, 1]
                air_clearance = float(soles.min())
            if trial.phase == a483.WAIT_SLACK and unload_at is None:
                unload_at = t + 1.5
            poses.append(data.qpos.copy())
            phases.append(trial.phase)
            if on_frame is not None:
                travel = max(0., float(data.qpos[slider])) if aim is not None else 0.
                on_frame(model, data, trial.phase, travel, source.stem)
            if trial.result is not None:
                break

            command = trial.command(state, base, gyro, clock.now, infer=package.infer if full else None)
            trial.frame_written(trial.phase, clock.now)
            trial.target_written(trial.phase, trial.step, clock.now)
            lift = float(smoothstep(t / 2.5))
            align = 0 if trial.align_ns is None else float(smoothstep((clock.now - trial.align_ns) / a483.ALIGN_NS))
            lower = 0 if lower_at is None else float(smoothstep((t - lower_at) / 3))
            support = 1 if unload_at is None else 1 - float(smoothstep((t - unload_at) / unload_s))
            carried_weight = 1.0 if harness_loaded_at_handover else lift
            point = (1 - align) * initial_position + align * landing_position
            point[2] += .14 * lift * (1 - lower) - .004 * lower
            desired_rotation = pitch_path(align)
            for _ in range(substeps):
                problem = package.motor.check_feedback(data.qpos[controller.qpos], data.qvel[controller.qvel],
                                                       data.actuator_force[controller.ctrl], data.xmat[torso, 8])
                if problem is not None:
                    raise RuntimeError(f"{data.time:.3f} 秒 {problem}")
                position_error = point - data.qpos[:3]
                rotation_error = (desired_rotation * Rotation.from_quat(data.qpos[3:7], scalar_first=True).inv()).as_rotvec()
                force = np.array([1800, 1800, 3500]) * position_error - np.array([230, 230, 300]) * data.qvel[:3]
                force[2] += weight * carried_weight * (1 - .65 * lower)
                force[2] = max(0., force[2])
                data.xfrc_applied[torso, :3] = support * force
                angular_speed = rotation(data.qpos[3:7]) @ data.qvel[3:6]
                data.xfrc_applied[torso, 3:] = support * (160 * rotation_error - 22 * angular_speed)
                feedback = scene.joint_feedback(controller, data, modes)
                torque = predicted_torque(command, feedback)
                package.validate_frame(command, feedback)
                peak_torque = max(peak_torque, np.abs(torque).max())
                data.ctrl[controller.ctrl] = torque
                mujoco.mj_step(model, data)
                if aim is not None:
                    right, other, board = wall.contact_forces(model, data, pads, hand, wall_id)
                    button_samples.append((data.qpos[slider], right[0], other[0], board,
                                           trial.phase == a483.PLAY))
            mujoco.mj_forward(model, data)
            if viewer is not None:
                viewer.sync()
                sleep(max(0., started + (step + 1) * dt - monotonic()))

    if trial.result is None:
        print(json.dumps(dict(metrics=metrics, foot_load_N=loads.tolist(), body_weight_N=weight,
                              harness_force_N=data.xfrc_applied[torso, :3].tolist(),
                              pelvis_z_m=float(data.qpos[2]), landing_z_m=float(landing_position[2])),
                         ensure_ascii=False), flush=True)
        raise RuntimeError("仿真流程未完成")
    report = dict(official_fixture=str(bundle), reference=str(source), joint_names=a483.NAMES, events=events,
                  clearance_before_alignment_m=air_clearance, suspended_pose=air_result,
                  landing_pose=trial.landing_result if full else trial.result,
                  peak_command_torque_nm=peak_torque, harness_force_at_finish_N=data.xfrc_applied[torso, :3].tolist(),
                  harness_torque_at_finish_Nm=data.xfrc_applied[torso, 3:].tolist())
    if full:
        report.update(unload_duration_s=unload_s, independent_foot_load_N=independent_load.tolist(),
                      end_result=trial.result, final_foot_load_N=loads.tolist())
        np.testing.assert_array_equal(data.xfrc_applied, 0.)
    else:
        report["landing_foot_load_N"] = loads.tolist()
    trace = dict(fps=1 / dt, qpos=poses, phase=phases)
    if aim is not None:
        travel, right, other, board, active = np.asarray(button_samples).T
        trigger, wrong, released = wall.score_button(travel[:, None], right[:, None], other[:, None],
                                                     active.astype(bool), 0, model.opt.timestep, (BUTTON,))
        report["button"] = dict(aim, peak_travel_mm=float(travel.max() * 1000),
                                peak_right_force_n=float(right.max()), peak_wall_force_n=float(board.max()),
                                trigger_s=trigger, released=released, wrong_contact=bool(wrong),
                                success=trigger is not None and released and not wrong)
        report["model"] = str(model_path)
        trace.update(button_dt_s=model.opt.timestep, button_travel_m=travel, button_hand_force_n=right,
                     button_other_force_n=other, button_wall_force_n=board, button_active=active.astype(bool))
    else:
        output = output or (OUTPUT.parent / "full-sequence" if full else OUTPUT)
    if output is not None:
        output.mkdir(parents=True, exist_ok=aim is None)
        (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        np.savez_compressed(output / "trace.npz", **trace)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="接着卸力、站稳并执行完整 A483")
    parser.add_argument("--model", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--target", nargs=3, type=float, metavar=("X", "Y", "Z"))
    mode.add_argument("--interactive", action="store_true", help="逐行输入 XYZ，输入 q 退出")
    parser.add_argument("--viewer", action="store_true", help="按实时速度显示仿真")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.target is None and not args.interactive:
        report = run(full=args.full, model_path=args.model, output=args.output, show=args.viewer)
        print(json.dumps(report, ensure_ascii=False), flush=True)
        return 0

    model = args.model or MODEL_84000
    trial_number = 0
    while True:
        if args.interactive:
            try:
                entry = input("A483 首帧骨盆坐标 X Y Z，单位米，前左上为正（q 退出）> ").strip()
            except EOFError:
                return 0
            if entry.lower() == "q":
                return 0
            try:
                target = tuple(map(float, entry.strip("[]").replace(",", " ").split()))
                if len(target) != 3:
                    raise ValueError
            except ValueError:
                print("请输入三个数值，例如 0.602 0.060 0.341", flush=True)
                continue
        else:
            target = tuple(args.target)
        trial_number += 1
        output = args.output / f"trial-{trial_number:03d}" if args.output and args.interactive else args.output
        try:
            report = run(full=True, model_path=model, target=target, output=output, show=args.viewer)
        except (OSError, RuntimeError, ValueError) as error:
            print(f"本次仿真未完成：{error}", flush=True)
            if not args.interactive:
                return 1
            continue
        button = report["button"]
        print(f"按键{'通过' if button['success'] else '未通过'}，峰值行程 {button['peak_travel_mm']:.2f} 毫米，"
              f"末帧站稳 {report['end_result']['continuous_standing_s']:.2f} 秒", flush=True)
        if not args.interactive:
            return 0 if button["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
