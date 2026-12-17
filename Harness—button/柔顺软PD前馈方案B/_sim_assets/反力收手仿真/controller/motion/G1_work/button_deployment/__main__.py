"""按键动作选择、坐标修正与 G1 部署。"""

import argparse
from dataclasses import dataclass
from importlib import import_module
import json
import os
from pathlib import Path
import signal
from subprocess import DEVNULL, STDOUT, Popen
from tempfile import TemporaryFile

import numpy as np

from standing_handover_fixed import a483
from standing_handover_fixed.a483_reach import (
    CALIBRATED_PRESS_FRAME, CALIBRATED_TARGET_M, KINEMATICS, MAX_ERROR_M, retarget,
)
from standing_handover_fixed.control import smoothstep
from standing_handover_fixed.geometry import rotation


WORK = Path(__file__).resolve().parents[1]
ROOT = WORK.parent
LIBRARY = WORK / "runs/bones-seed-paper-129514-20261127/references"
MODEL = ROOT / "checkpoint_test/motion-10frames-round-084000/policy_motion.onnx"
LIMITS = ROOT / "checkpoint_test/configs/live_limits.a483.json"
BUNDLE = a483.HERE / "assets/standing.npz"
MID_LOW = LIBRARY / "231018/mid_button_under_push_001__A480.npz"
MID_A484 = ROOT / "checkpoint_test/wall_assets/mid_button_push_002__A484.npz"
HIGH_A480 = LIBRARY / "231018/high_button_push_001__A480.npz"
HIGH_A482 = LIBRARY / "231018/high_button_push_001__A482.npz"
HIGH_A483 = LIBRARY / "231018/high_button_push_001__A483.npz"


@dataclass(frozen=True)
class Calibration:
    path: Path
    target: tuple[float, float, float]
    press_frame: int
    press_offset: tuple[float, float, float] | None = None
    hold_frames: int = 12
    clearance_hold: int | None = None
    ramp_frames: int | None = None
    limit_approach: bool = False
    play_arm_damping: tuple[float, float, int, int] | None = None


CALIBRATIONS = (
    # 以下 5 条可行按键动作均已统一完成：收手接回首帧（支持连续多点复测）、按压平台居中、
    # 前向限距、按压补偿及抬手/按压段右臂阻尼回调，并经 84,000 模型标准及肩摩擦/后仰扰动闭环仿真标定。
    Calibration(HIGH_A480, (.400, -.070, .522), 179, (.020, -.032, .020),
                hold_frames=20, clearance_hold=20, limit_approach=True,
                play_arm_damping=(.5, .5, 215, 25)),
    Calibration(HIGH_A483, tuple(CALIBRATED_TARGET_M), 152, (.016, -.018, .062),
                hold_frames=16, clearance_hold=16, ramp_frames=36, limit_approach=True,
                play_arm_damping=(.5, .5, 175, 25)),
    Calibration(MID_A484, (.486, -.035, .005), 136, (.018, -.018, .026),
                hold_frames=14, clearance_hold=14, ramp_frames=26, limit_approach=True,
                play_arm_damping=(.5, .5, 155, 20)),
    Calibration(MID_LOW, (.389, -.050, -.108), 85, (.034, -.025, .042),
                hold_frames=16, clearance_hold=16, ramp_frames=32, limit_approach=True,
                play_arm_damping=(.5, .5, 105, 20)),
    Calibration(LIBRARY / "231019/low_button_under_push_001__A484.npz",
                (.510, -.043, -.318), 135),
    Calibration(HIGH_A482, (.428, -.055, .523), 82, (.015, -.008, .034),
                hold_frames=16, clearance_hold=16, ramp_frames=32, limit_approach=True,
                play_arm_damping=(.5, .5, 105, 25)),
)


def pelvis_positions(poses):
    """给出骨盆相对双足中点地面投影的位置，沿各姿态的水平朝向表达。"""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(KINEMATICS))
    data = mujoco.MjData(model)
    data.qpos[:3] = 0
    qpos = [model.joint(name).qposadr.item() for name in a483.NAMES]
    feet = [model.site(f"{side}_foot").id for side in ("left", "right")]
    soles = [g for g in range(model.ngeom) if "_foot" in model.geom(g).name]
    radius, half_length = model.geom_size[soles, :2].T
    positions = []
    for joint_angles, pelvis_rotation in poses:
        mujoco.mju_mat2Quat(data.qpos[3:7], pelvis_rotation.ravel())
        data.qpos[qpos] = joint_angles
        mujoco.mj_kinematics(model, data)
        bottom = data.geom_xpos[soles, 2] - radius - np.abs(data.geom_xmat[soles, 8]) * half_length
        forward = pelvis_rotation[:2, 0]
        forward = forward / np.linalg.norm(forward)
        left = np.array([-forward[1], forward[0]])
        center = data.site_xpos[feet, :2].mean(axis=0)
        positions.append([-center @ forward, -center @ left, -bottom.min()])
    return np.array(positions)


def read_standing_pose(path):
    pose = json.loads(path.read_text())
    if not isinstance(pose, dict):
        raise ValueError("站姿反馈应包含关节角和骨盆旋转矩阵")
    joint_angles = np.asarray(pose.get("joint_position_rad"), dtype=float)
    base = np.asarray(pose.get("pelvis_rotation"), dtype=float)
    if (joint_angles.shape != (len(a483.NAMES),) or not np.isfinite(joint_angles).all()
            or base.shape != (3, 3) or not np.isfinite(base).all()
            or not np.allclose(base.T @ base, np.eye(3), atol=1e-6)
            or np.linalg.det(base) <= 0 or np.linalg.norm(base[:2, 0]) < 1e-6):
        raise ValueError("站姿反馈的关节角或骨盆旋转矩阵异常")
    return joint_angles, base


def read_locked_pose(package, interface):
    from contextlib import ExitStack
    from time import sleep

    from standing_handover_fixed.observe_robot import ModeQuery, Observer
    from standing_handover_fixed.robot_standing import status_is_locked

    observer = Observer(interface)
    with ExitStack() as subscriptions:
        subscriptions.callback(observer.state_channel.Close)
        subscriptions.callback(observer.command_channel.Close)
        query = ModeQuery()
        sleep(.35)
        if not status_is_locked(query.read()):
            raise RuntimeError("请让 G1 进入官方锁定站立后再读取测量站姿")
        _, state, base = package.validate_takeover_start(*observer.latest())
        return state[:, 0], base


def catalogue(package, entries):
    clips = [a483.ActionReference(entry.path, package) for entry in entries]
    return clips, pelvis_positions((clip.q, clip.orientations[0]) for clip in clips)


def maximum_tilt(clip):
    return float(np.arccos(np.clip(clip.orientations[:, 2, 2].min(), -1, 1)))


def prepare_button_standing(clip, dt, *, right_release=None, right_return=None, settle_frame):
    """给按键动作的手腕让开髋部，收手后接回已用于独立站立的首帧。"""
    import mujoco

    frames = np.arange(len(clip.original_joints))
    left = a483.NAMES.index("left_shoulder_roll_joint")
    right = a483.NAMES.index("right_shoulder_roll_joint")
    count = len(a483.NAMES)
    joints = clip.original_joints[:, :count]
    speed = clip.original_joints[:, count:]
    original = joints.copy()
    if right_release is not None and right_return is not None:
        # 左臂全程避开髋部，右臂只在垂手的两端外展。
        joints[:, left] += .12
        release_start, release_end = right_release
        return_start, return_end = right_return
        hands_down = (smoothstep((release_end - frames) / (release_end - release_start))
                      + smoothstep((frames - return_start) / (return_end - return_start)))
        joints[:, right] -= .15 * hands_down

    # 收手后平滑接回首帧，双脚在原示范里的相对位置近似固定。
    blend = smoothstep((frames - settle_frame) / (frames[-1] - settle_frame))
    joints += blend[:, None] * (joints[0] - joints)
    speed += np.gradient(joints - original, dt, axis=0)
    speed[-1] = 0
    clip.root_positions += blend[:, None] * (clip.root_positions[0] - clip.root_positions)
    first, current, delta = np.empty(4), np.empty(4), np.empty(3)
    mujoco.mju_mat2Quat(first, clip.orientations[0].ravel())
    for frame in np.flatnonzero(blend):
        mujoco.mju_mat2Quat(current, clip.orientations[frame].ravel())
        mujoco.mju_subQuat(delta, first, current)
        mujoco.mju_quatIntegrate(current, delta, blend[frame])
        clip.orientations[frame] = rotation(current)


def resample_high_button(clip, package, duration_scale):
    from scipy.interpolate import PchipInterpolator
    from scipy.spatial.transform import Rotation, Slerp

    # 保持 50 Hz 输出，放慢原示范中抬手和收手的快速变化。
    frames = np.arange(len(clip.original_joints))
    extended = np.linspace(0, frames[-1], round(frames[-1] * duration_scale) + 1)
    joints = clip.original_joints[:, :len(a483.NAMES)]
    path = PchipInterpolator(frames, joints)
    q = path(extended)
    dq = path.derivative()(extended) * (extended[1] / package.dt)
    elbow = a483.NAMES.index("right_elbow_joint")
    # 将原示范中超出现场范围的肘关节段边界对齐到现场限值。
    correction = np.clip(q[:, elbow], *package.soft_limits[elbow]) - q[:, elbow]
    q[:, elbow] += correction
    dq[:, elbow] += np.gradient(correction, package.dt)
    dq[-1] = 0
    clip.original_joints = clip.joints = np.concatenate((q, dq), axis=1)
    clip.root_positions = PchipInterpolator(frames, clip.root_positions)(extended)
    clip.orientations = Slerp(frames, Rotation.from_matrix(clip.orientations))(extended).as_matrix()


def measure_button(target, pelvis_height, measurement_pose):
    point = np.asarray(target, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all() or point[0] <= 0:
        raise ValueError("请输入机器人前方的有限 XYZ 坐标")
    if measurement_pose is not None:
        measured_position = pelvis_positions([measurement_pose])[0]
        if pelvis_height is None:
            pelvis_height = float(measured_position[2])
        else:
            measured_position[2] = pelvis_height
    if pelvis_height is None or not np.isfinite(pelvis_height) or pelvis_height <= 0:
        raise ValueError("骨盆离地高度应为有限正数")
    height = pelvis_height + point[2]
    if not np.isfinite(height) or height <= 0:
        raise ValueError("键帽离地高度应为有限正数")
    return point, height, measured_position if measurement_pose is not None else None


def apply_button_calibration_prep(entry, clip, package):
    if entry.path == MID_LOW:
        prepare_button_standing(clip, package.dt, right_release=(14, 28), right_return=(105, 124),
                                settle_frame=118)
        resample_high_button(clip, package, 1.25)
    elif entry.path == MID_A484:
        prepare_button_standing(clip, package.dt, settle_frame=148)
        resample_high_button(clip, package, 1.30)
    elif entry.path == HIGH_A480:
        prepare_button_standing(clip, package.dt, right_release=(58, 78), right_return=(209, 235),
                                settle_frame=242)
        resample_high_button(clip, package, 1.30)
    elif entry.path == HIGH_A482:
        prepare_button_standing(clip, package.dt, right_release=(1, 12), right_return=(100, 118),
                                settle_frame=120)
        resample_high_button(clip, package, 1.40)
    elif entry.path == HIGH_A483:
        prepare_button_standing(clip, package.dt, settle_frame=175)
        resample_high_button(clip, package, 1.35)
    clip.play_arm_damping = entry.play_arm_damping


def load_calibrated_clip(package, reference):
    entries = [entry for entry in CALIBRATIONS if entry.path.stem == reference]
    if not entries:
        raise ValueError(f"未知的按键参考动作 {reference}")
    entry = entries[0]
    clip = a483.ActionReference(entry.path, package)
    reference_position = pelvis_positions([(clip.q, clip.orientations[0])])[0]
    apply_button_calibration_prep(entry, clip, package)
    return entry, clip, reference_position


def prepare(package, target, pelvis_height=None, reference=None, *, measurement_pose=None):
    point, height, measured_position = measure_button(target, pelvis_height, measurement_pose)

    if reference is None:
        entries = [entry for entry in CALIBRATIONS if entry.path != HIGH_A482]
    else:
        entries = [entry for entry in CALIBRATIONS if entry.path.stem == reference]
        if not entries:
            raise ValueError(f"未知的按键参考动作 {reference}")
    clips, standing_positions = catalogue(package, entries)
    heights = standing_positions[:, 2] + [entry.target[2] for entry in entries]
    index = int(np.abs(heights - height).argmin())
    entry, clip = entries[index], clips[index]
    apply_button_calibration_prep(entry, clip, package)
    reference_position = standing_positions[index]
    local = np.array([point[0], point[1], height - reference_position[2]])
    if measured_position is not None:
        local[:2] += measured_position[:2] - reference_position[:2]
    try:
        clip.joints, result = retarget(clip, package, local, KINEMATICS,
                                       calibrated_target=np.asarray(entry.target), press_frame=entry.press_frame,
                                       press_offset=entry.press_offset,
                                       limit_approach=entry.limit_approach,
                                       hold_frames=entry.hold_frames,
                                       clearance_hold=entry.clearance_hold,
                                       ramp_frames=entry.ramp_frames)
    except ValueError as error:
        raise ValueError(f"{entry.path.stem}（键帽离地 {height:.3f} 米），{error}") from error
    clip.play_arm_damping = entry.play_arm_damping
    tilt = maximum_tilt(clip)
    result.update(reference=entry.path.stem, reference_frames=len(clip.joints),
                  height_above_ground_m=height, measurement_pelvis_height_m=float(height - point[2]),
                  reference_button_height_m=float(heights[index]),
                  reference_pelvis_height_m=float(reference_position[2]),
                  offset_from_reference_m=(local - entry.target).tolist(),
                  maximum_reference_tilt_deg=float(np.rad2deg(tilt)),
                  within_tilt_limit=tilt <= package.motor.max_tilt)
    if measured_position is not None:
        result.update(measurement_target_m=point.tolist(),
                      measurement_pelvis_position_m=measured_position.tolist(),
                      reference_pelvis_position_m=reference_position.tolist())
    return entry.path, clip, result


def print_report(report):
    print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)


def simulate_button(package, target, args, measurement_pose, output, on_frame=None):
    prepared = prepare(package, target, args.pelvis_height, args.reference, measurement_pose=measurement_pose)
    print_report(prepared[2])
    sim = import_module("runs.a483-first-frame-20261206.align_sim")
    report = sim.run(model_path=args.model, output=output, prepared=(package, *prepared),
                     measurement_pose=measurement_pose, on_frame=on_frame)
    return dict(report["button"], standing_after_press_s=report["end_result"]["continuous_standing_s"])


def run_simulation(package, args):
    if args.standing_pose:
        preview_pose = measurement_pose = read_standing_pose(args.standing_pose)
    else:
        with np.load(BUNDLE, allow_pickle=False) as fixture:
            preview_pose = fixture["captured_q"], rotation(fixture["captured_quat"])
        measurement_pose = preview_pose if args.pelvis_height is None else None
    if args.viewer:
        from .simulation_viewer import run_window

        def run_trial(target, output, on_frame):
            result = simulate_button(package, target, args, measurement_pose, output, on_frame)
            print_report(result)
            return result

        return run_window(ROOT / "g1_backpack_mjlab/xmls/scene_preview.xml", a483.NAMES, preview_pose,
                          pelvis_positions([preview_pose])[0, 2], args.target, args.output, run_trial)
    if args.target is not None:
        result = simulate_button(package, args.target, args, measurement_pose, args.output)
        print_report(result)
        return 0 if result["success"] else 1

    trial = 0
    while True:
        try:
            entry = input("测量骨盆坐标 X Y Z（米），输入 q 结束 > ").strip()
        except EOFError:
            return 0
        if entry.lower() == "q":
            return 0
        try:
            target = tuple(map(float, entry.strip("[]()").replace(",", " ").split()))
        except ValueError:
            print("请输入三个数值，例如 0.430 -0.060 0.5498", flush=True)
            continue
        if len(target) != 3:
            print("请输入三个数值，例如 0.430 -0.060 0.5498", flush=True)
            continue
        trial += 1
        output = args.output / f"trial-{trial:03d}" if args.output else None
        try:
            print_report(simulate_button(package, target, args, measurement_pose, output))
        except (AssertionError, OSError, RuntimeError, ValueError) as error:
            print(f"本次仿真未完成，{error}", flush=True)


def run_g1_window(args):
    from .simulation_viewer import run_window

    with np.load(BUNDLE, allow_pickle=False) as fixture:
        preview = fixture["captured_q"], rotation(fixture["captured_quat"])

    def run_preflight(target, output, on_wait):
        command = ["bash", str(Path(__file__).with_name("run_g1.sh")), *map(str, target)]
        with TemporaryFile() as log:
            with Popen(command, cwd=ROOT, stdin=DEVNULL, stdout=log, stderr=STDOUT, start_new_session=True) as process:
                try:
                    while process.poll() is None:
                        on_wait()
                except InterruptedError:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    raise
            log.seek(0)
            result_log = log.read().decode("utf-8", errors="replace")
        print(result_log, end="", flush=True)
        if output is not None:
            output.mkdir(parents=True)
            (output / "preflight.log").write_text(result_log, encoding="utf-8")
        rows = [json.loads(line) for line in result_log.splitlines() if line.startswith("{")]
        aim = next((row for row in rows if "reference" in row), None)
        if process.returncode != 0 or aim is None or not rows[-1].get("read_only") or not rows[-1].get("ready"):
            last_line = next((line for line in reversed(result_log.splitlines()) if line.strip()), "")
            raise RuntimeError(last_line or "机上预检未返回结果")
        result = dict(rows[-1], reference=aim["reference"])
        if output is not None:
            (output / "target.json").write_text(json.dumps(aim, ensure_ascii=False, indent=2) + "\n")
            (output / "shadow.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        return result

    return run_window(ROOT / "g1_backpack_mjlab/xmls/scene_preview.xml", a483.NAMES, preview,
                      pelvis_positions([preview])[0, 2], args.target, args.output, run_preflight, preflight=True)


def export_reference(output, package, clip, aim):
    import mujoco

    quaternion = np.empty((len(clip.joints), 4))
    for row, orientation in zip(quaternion, clip.orientations, strict=True):
        mujoco.mju_mat2Quat(row, orientation.ravel())
    q, dq = np.split(clip.joints, 2, axis=1)
    np.savez_compressed(output, joint_names=a483.NAMES, fps=round(1 / package.dt),
                        joint_pos=q, joint_vel=dq, root_quat_w=quaternion, root_pos_w=clip.root_positions,
                        button_target=json.dumps(aim, ensure_ascii=False, allow_nan=False))


def load_prepared(path, package):
    clip = a483.ActionReference(path, package)
    with np.load(path, allow_pickle=False) as data:
        if "button_target" not in data:
            raise ValueError("请载入由本入口导出的坐标轨迹")
        aim = json.loads(data["button_target"].item())
    entries = {entry.path.stem: entry for entry in CALIBRATIONS}
    if not isinstance(aim, dict) or aim.get("reference") not in entries:
        raise ValueError("坐标轨迹缺少已标定的动作名称")
    entry = entries[aim["reference"]]
    target = np.asarray(aim.get("target_m"), dtype=float)
    if (target.shape != (3,) or not np.isfinite(target).all() or target[0] <= 0
            or aim.get("reference_frames") != len(clip.joints)):
        raise ValueError("坐标轨迹的键帽坐标或帧数异常")
    press_error = aim.get("maximum_press_error_m")
    if (aim.get("press_frame") != entry.press_frame or not isinstance(press_error, (float, int))
            or not 0 <= press_error <= MAX_ERROR_M):
        raise ValueError("请重新导出包含按压逆解结果的坐标轨迹")
    tilt = maximum_tilt(clip)
    clip.play_arm_damping = entry.play_arm_damping
    aim.update(maximum_reference_tilt_deg=float(np.rad2deg(tilt)),
               within_tilt_limit=tilt <= package.motor.max_tilt)
    return clip, aim


def run_live_target(package, args):
    from . import live_planner

    reference_name = args.reference or HIGH_A480.stem
    limits_path = args.limits or LIMITS
    planner_cpus = live_planner.PLANNER_CPUS if args.interface else None
    vision_config = None
    if args.vision:
        from .vision_bridge import VisionConfig

        vision_config = VisionConfig(
            camera_host=args.camera_host,
            frames=args.vision_frames,
            min_valid=min(args.vision_frames, max(1, (args.vision_frames + 1) // 2)),
            min_sat=args.vision_min_sat,
            hue_range=tuple(args.vision_hue) if args.vision_hue is not None else None,
            depth_min_m=float(args.vision_depth_range[0]),
            depth_max_m=float(args.vision_depth_range[1]),
            optical_offset_m=tuple(float(v) for v in args.optical_offset),
            auto_on_anchor=not args.no_auto_vision,
        )

    with live_planner.LiveTargetPlanner(
        reference_name, limits_path, cpu_affinity=planner_cpus
    ) as planner:
        info = planner.worker_info
        clip = planner.base_clip(package)
        smoke_q = clip.original_joints[0, :len(a483.NAMES)]
        smoke_base = clip.orientations[0]
        _, smoke_aim = planner.plan(smoke_q, smoke_base, info["calibrated_target_m"])
        vision_probe = None
        if vision_config is not None:
            vision_probe = planner.probe_vision(vision_config)
        summary = {
            "mode": "live_target_vision" if vision_config is not None else "live_target",
            "reference": info["reference"],
            "reference_frames": info["frames"],
            "repeatable": info["repeatable"],
            "planner_pid": info["pid"],
            "planner_cpus": info["cpus"],
            "reference_pelvis_position_m": info["reference_pelvis_position_m"],
            "maximum_reference_tilt_deg": info["maximum_reference_tilt_deg"],
            "within_tilt_limit": info["within_tilt_limit"],
            "smoke_plan_ms": smoke_aim["plan_duration_ms"],
            "smoke_press_error_m": smoke_aim["maximum_press_error_m"],
        }
        if vision_probe is not None:
            summary["vision_probe"] = vision_probe
            summary["vision_auto_on_anchor"] = vision_config.auto_on_anchor
            summary["vision_optical_offset_m"] = list(vision_config.optical_offset_m)
        print_report(summary)
        if vision_probe is not None and not vision_probe.get("ok") and args.execute:
            raise RuntimeError(
                f"视觉相机未就绪（{vision_probe.get('error')}），已阻止主动接管。"
                "请先确认 PC2 (192.168.123.164) 相机服务已启动"
            )
        if args.execute and not info["within_tilt_limit"]:
            raise ValueError("所选动作的参考骨盆倾角超过现场限值")
        trial = a483.A483Trial(package, clip, repeat=args.execute, live_target=True)
        if args.interface:
            with live_planner.control_affinity_guard():
                def drive_context(folder):
                    return live_planner.LiveTargetCoordinator(
                        trial, planner, reference_name=reference_name,
                        input_cpu=live_planner.INPUT_CPU,
                        log_path=folder / "live_targets.jsonl",
                        vision_config=vision_config,
                        vision_dir=(folder / "vision") if vision_config is not None else None,
                    )

                prefix = (
                    f"button-live-vision-{reference_name}"
                    if vision_config is not None
                    else f"button-live-{reference_name}"
                )
                a483.run_trial(
                    package, trial, args.model, args.interface,
                    execute=args.execute, log_prefix=prefix,
                    drive_context=drive_context if args.execute else None,
                )
        else:
            a483.run_trial(package, trial, args.model)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="列出按键示范及已配置坐标的动作")
    mode.add_argument("--simulate", action="store_true", help="闭环按键仿真，省略 --target 时在终端逐组输入")
    mode.add_argument("--interface", help="G1 网口，默认只读预检")
    mode.add_argument("--g1-preflight", action="store_true", help="在 MuJoCo 窗口内输入 XYZ 并做真机只读预检")
    parser.add_argument("--viewer", action="store_true", help="在 MuJoCo 窗口内输入 XYZ 并执行仿真")
    parser.add_argument("--execute", action="store_true", help="预检后，由现场遥控确认主动试验")
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--target", nargs=3, type=float, metavar=("X", "Y", "Z"),
                             help="测量时骨盆为原点，水平向前、向左和竖直向上为正，单位米")
    destination.add_argument("--prepared", type=Path, help="载入在工作站生成的坐标轨迹")
    destination.add_argument("--live-target", action="store_true",
                             help="在 R1+Y 独立站稳后锁定统一锚定基准，并在每次 R1+X 前交互输入 XYZ 在线规划")
    parser.add_argument("--export-reference", type=Path, metavar="路径",
                        help="将坐标轨迹导出到新的文件")
    parser.add_argument("--preflight-only", action="store_true", help="按仿真选动作并导出机上只读预检所需参考")
    parser.add_argument("--pelvis-height", type=float, help="可覆盖姿态估算的高度，单独使用时 X/Y 相对参考首帧")
    parser.add_argument("--standing-pose", type=Path, help="从测量站姿换算三轴坐标，仿真默认用保存的官方站姿")
    parser.add_argument("--reference", choices=[entry.path.stem for entry in CALIBRATIONS],
                        help="指定单条参考进行复测，默认按离地高度选择（--live-target 默认 high_button_push_001__A480）")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--limits", type=Path, help="现场关节与姿态限值文件")
    parser.add_argument("--output", type=Path, help="仿真报告和轨迹的输出目录")
    parser.add_argument("--vision", action="store_true",
                        help="在 --live-target 模式下启用 G1 头部 D435i 视觉定位按键闭环")
    parser.add_argument("--no-auto-vision", action="store_true",
                        help="R1+Y 锚定后不自动抓拍，改为手动输入 v 触发视觉识别")
    parser.add_argument("--camera-host", default="192.168.123.164", help="PC2 TeleImager 主机 IP")
    parser.add_argument("--vision-frames", type=int, default=5, help="每次视觉定位采集并融合的帧数")
    parser.add_argument("--vision-min-sat", type=int, default=90, help="视觉检测最小 HSV 饱和度")
    parser.add_argument("--vision-hue", nargs=2, type=int, metavar=("H_MIN", "H_MAX"),
                        help="可选 OpenCV HSV 色相范围（0..179），例如蓝色 95 135")
    parser.add_argument("--vision-depth-range", nargs=2, type=float, default=(0.20, 1.20),
                        metavar=("D_MIN", "D_MAX"), help="视觉深度有效范围（米）")
    parser.add_argument("--optical-offset", nargs=3, type=float, default=(0.0, 0.0, 0.0),
                        metavar=("DX", "DY", "DZ"),
                        help="可选手眼标定偏置：RGB 光心相对 d435_link 的平移修正（米）")
    args = parser.parse_args()
    if args.vision and not args.live_target:
        parser.error("--vision 需与 --live-target 一同使用")
    if args.execute and (not args.interface or args.limits is None):
        parser.error("主动试验需提供网口和现场复核过的限值文件")
    if args.output and not (args.simulate or args.g1_preflight):
        parser.error("输出目录用于仿真或真机预检报告")
    if args.viewer and not (args.simulate or args.g1_preflight):
        parser.error("MuJoCo 窗口需要 --simulate 或 --g1-preflight")
    if args.export_reference and (not args.target or args.list or args.simulate or args.interface or args.g1_preflight):
        parser.error("导出轨迹需使用坐标输入")
    if args.preflight_only and (args.export_reference is None or args.standing_pose is None):
        parser.error("只读预检导出需要测量站姿和导出路径")
    if args.prepared and (args.list or args.simulate or args.g1_preflight or args.pelvis_height is not None
                          or args.standing_pose or args.reference):
        parser.error("预生成轨迹已包含动作和坐标，可直接做本地模型加载或机上预检")
    if args.live_target and (args.list or args.simulate or args.g1_preflight or args.pelvis_height is not None
                             or args.standing_pose or args.export_reference):
        parser.error("在线锚定模式在 R1+Y 站稳后交互输入 XYZ，不能与离线测量站姿或导出参数同时使用")
    if args.g1_preflight and (args.standing_pose or args.pelvis_height is not None or args.reference
                              or args.limits is not None or args.model != MODEL):
        parser.error("真机窗口使用实时锁定站姿和部署目录里的模型与限值")
    try:
        if args.g1_preflight:
            return run_g1_window(args)
        package = a483.A483Package(BUNDLE, args.limits or LIMITS)
        if args.list:
            clips, standing_positions = catalogue(package, CALIBRATIONS)
            configured = {entry.path.stem: {
                "reference": entry.path.stem, "target_m": entry.target,
                "height_above_ground_m": height + entry.target[2], "frames": len(clip.joints),
            } for entry, clip, height in zip(CALIBRATIONS, clips, standing_positions[:, 2], strict=True)}
            motions = sorted(set(configured) | {p.stem for p in LIBRARY.glob("*/*button*.npz")})
            rows = [configured.get(name, {"reference": name, "status": "待标定"}) for name in motions]
            print(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False))
            return 0
        if args.simulate:
            return run_simulation(package, args)
        if args.live_target:
            return run_live_target(package, args)
        if args.prepared:
            clip, aim = load_prepared(args.prepared, package)
        else:
            if args.target is None or (args.pelvis_height is None and args.standing_pose is None):
                parser.error("请输入 --target，以及 --pelvis-height 或 --standing-pose")
            measurement_pose = read_standing_pose(args.standing_pose) if args.standing_pose else None
            _, clip, aim = prepare(package, args.target, args.pelvis_height, args.reference,
                                   measurement_pose=measurement_pose)
        if args.export_reference:
            with args.export_reference.open("xb") as output:
                export_reference(output, package, clip, aim)
            print_report(aim)
            return 0
        print_report(aim)
        if args.execute and not aim["within_tilt_limit"]:
            parser.error("所选动作的参考骨盆倾角超过现场限值")
        if args.interface:
            a483.run_trial(package, a483.A483Trial(package, clip, repeat=args.execute), args.model, args.interface,
                           execute=args.execute, log_prefix=f"button-{aim['reference']}")
        elif args.prepared:
            a483.run_trial(package, a483.A483Trial(package, clip), args.model)
        return 0
    except (AssertionError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"按键任务未完成，{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
