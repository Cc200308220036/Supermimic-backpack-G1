"""R1+Y 独立站稳后的在线锚定与独立子进程坐标规划。"""

from contextlib import contextmanager, suppress
import io
import json
from multiprocessing import get_context
import os
from pathlib import Path
import select
import sys
from threading import Event, Lock, Thread
from time import monotonic, monotonic_ns

import numpy as np

from standing_handover_fixed import a483
from standing_handover_fixed.a483_reach import KINEMATICS, MIDDLE_TCP_SITE, RIGHT_ARM_JOINTS, retarget


PLANNER_CPUS = frozenset({6, 7})
CONTROL_CPUS = frozenset({3, 4, 5, 8, 11, 13})
INPUT_CPU = 6
PLANNER_PYTHONPATH_ENV = "G1_LIVE_PLANNER_PYTHONPATH"


@contextmanager
def control_affinity_guard(required_cpus=CONTROL_CPUS):
    """在启动独立规划进程后，将主线程核范围收敛回实时控制专用核。"""
    original = os.sched_getaffinity(0)
    missing = set(required_cpus) - original
    if missing:
        raise RuntimeError(f"实时控制线程需要可用的 CPU {sorted(missing)}，当前可用 {sorted(original)}")
    os.sched_setaffinity(0, set(required_cpus))
    if os.sched_getaffinity(0) != set(required_cpus):
        os.sched_setaffinity(0, original)
        raise RuntimeError(f"主线程核范围收敛到 {sorted(required_cpus)} 失败")
    try:
        yield
    finally:
        try:
            os.sched_setaffinity(0, original)
        except OSError:
            pass


def describe_anchor_pose(anchor_q, anchor_base, reference_pelvis):
    from button_deployment.__main__ import pelvis_positions

    anchor_q = np.asarray(anchor_q, dtype=float)
    anchor_base = np.asarray(anchor_base, dtype=float)
    ref_pelvis = np.asarray(reference_pelvis, dtype=float)
    anchor_pelvis = pelvis_positions([(anchor_q, anchor_base)])[0]
    anchor_yaw_deg = float(np.rad2deg(np.arctan2(anchor_base[1, 0], anchor_base[0, 0])))
    return {
        "anchor_pelvis_position_m": anchor_pelvis.tolist(),
        "anchor_pelvis_height_m": float(anchor_pelvis[2]),
        "anchor_yaw_deg": anchor_yaw_deg,
        "reference_pelvis_position_m": ref_pelvis.tolist(),
        "pelvis_offset_from_reference_m": (anchor_pelvis - ref_pelvis).tolist(),
    }


def plan_from_anchor(entry, clip, reference_pelvis, package, anchor_pose, target_xyz, *,
                     previous_target_xyz=None, kinematics_path=KINEMATICS,
                     arm_gravity=None, arm_press=None, tcp_site=None, reference_push=False):
    """基于 R1+Y 独立站稳后的锚定站姿，将相对锚定骨盆的 XYZ 规划为完整右臂按键轨迹。"""
    from button_deployment.__main__ import maximum_tilt, pelvis_positions

    started = monotonic()
    point = np.asarray(target_xyz, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all() or point[0] <= 0:
        raise ValueError("请输入机器人前方的有限 XYZ 坐标（米），且 X > 0")
    anchor_q, anchor_base = anchor_pose
    anchor_q = np.asarray(anchor_q, dtype=float)
    anchor_base = np.asarray(anchor_base, dtype=float)
    if (anchor_q.shape != (len(a483.NAMES),) or not np.isfinite(anchor_q).all()
            or anchor_base.shape != (3, 3) or not np.isfinite(anchor_base).all()):
        raise ValueError("锚定站姿数据无效")

    ref_pelvis = np.asarray(reference_pelvis, dtype=float)
    anchor_pelvis = pelvis_positions([(anchor_q, anchor_base)])[0]
    height = float(anchor_pelvis[2] + point[2])
    if not np.isfinite(height) or height <= 0:
        raise ValueError("键帽离地高度应为有限正数")

    local = np.array([
        point[0] + (anchor_pelvis[0] - ref_pelvis[0]),
        point[1] + (anchor_pelvis[1] - ref_pelvis[1]),
        height - ref_pelvis[2],
    ], dtype=float)
    if not np.isfinite(local).all() or local[0] <= 0:
        raise ValueError("该坐标换算到参考骨盆后不在机器人前方，请增大 X")

    try:
        joints, result = retarget(
            clip, package, local, kinematics_path,
            calibrated_target=np.asarray(entry.target),
            press_frame=entry.press_frame,
            press_offset=entry.press_offset,
            limit_approach=entry.limit_approach,
            hold_frames=entry.hold_frames,
            clearance_hold=entry.clearance_hold,
            ramp_frames=entry.ramp_frames, tcp_site=tcp_site,
        )
    except ValueError as error:
        raise ValueError(f"{entry.path.stem}（键帽离地 {height:.3f} 米），{error}") from error

    n = len(a483.NAMES)
    if (not np.allclose(joints[0, :n], clip.original_joints[0, :n], atol=1e-4)
            or not np.allclose(joints[-1, :n], clip.original_joints[-1, :n], atol=1e-4)):
        raise ValueError("该 XYZ 导致动作首尾站姿手臂偏移，请适当增大 X 或调整位置")

    if tcp_site is not None:
        result["tcp_site"] = tcp_site
    gravity_joints = joints
    if arm_press is not None:
        press, report = arm_press.profile(
            entry, joints, package, anchor_q, anchor_base, anchor_pelvis + point,
            reference_arm=clip.original_joints[:, RIGHT_ARM_JOINTS],
        )
        result["_press_profile"] = press
        gains = (np.column_stack((package.motor.kp[RIGHT_ARM_JOINTS], package.motor.kd[RIGHT_ARM_JOINTS]))
                 if reference_push else package.press_arm_gains)
        if np.array_equal(gains[0], gains[1]):
            report["shoulder_kp_nm_per_rad"] = float(gains[0, 0])
            report["shoulder_kd_nm_s_per_rad"] = float(gains[0, 1])
        report["arm_kp_nm_per_rad"] = {
            a483.NAMES[j]: float(kp)
            for j, (kp, _) in zip(a483.PRESS_ARM_JOINTS, gains, strict=True)
        }
        report["arm_kd_nm_s_per_rad"] = {
            a483.NAMES[j]: float(kd)
            for j, (_, kd) in zip(a483.PRESS_ARM_JOINTS, gains, strict=True)
        }
        result["right_arm_press"] = report
        if arm_gravity is not None and not reference_push:
            gravity_joints = joints.copy()
            gravity_joints[:, RIGHT_ARM_JOINTS] += press["blend"][:, None] * (
                press["position"] - joints[:, RIGHT_ARM_JOINTS]
            )

    if reference_push:
        from button_deployment.reference_push import plan_reference

        joints = plan_reference(entry, clip, package, anchor_base, result["_press_profile"], kinematics_path)
        result["reference_push"] = True
        result["collision_samples"] = arm_press.collision.check_trajectory(joints[:, :n], 0, len(joints)-1)
    if arm_gravity is not None:
        lift_frames = (report["lift_start_frame"], report["lifted_frame"]) if arm_press is not None else None
        if reference_push:
            lift_frames = None
            profile = np.zeros((len(joints), len(arm_gravity.joint_indices)))
        else:
            profile = arm_gravity.profile(entry, gravity_joints, anchor_base, lift_frames=lift_frames)
        if lift_frames is not None:
            result["arm_gravity_approach_frames"] = [lift_frames[0] + 1, lift_frames[1]]
        result["arm_gravity_torque_nm"] = profile.tolist()
        result["arm_gravity_joint_names"] = [a483.NAMES[index] for index in arm_gravity.joint_indices]
        result["arm_gravity_peak_nm"] = np.abs(profile).max(axis=0).tolist()
        result["arm_gravity_limits_nm"] = arm_gravity.limits_nm.tolist()
        result["arm_gravity_scales"] = arm_gravity.scales.tolist()

    tilt = maximum_tilt(clip)
    anchor_yaw_deg = float(np.rad2deg(np.arctan2(anchor_base[1, 0], anchor_base[0, 0])))
    result.update(
        reference=entry.path.stem,
        reference_frames=len(joints),
        height_above_ground_m=height,
        anchor_target_m=point.tolist(),
        anchor_pelvis_position_m=anchor_pelvis.tolist(),
        anchor_pelvis_height_m=float(anchor_pelvis[2]),
        anchor_yaw_deg=anchor_yaw_deg,
        foot_relative_target_m=(anchor_pelvis + point).tolist(),
        reference_pelvis_position_m=ref_pelvis.tolist(),
        reference_pelvis_height_m=float(ref_pelvis[2]),
        offset_from_reference_m=(local - np.asarray(entry.target)).tolist(),
        maximum_reference_tilt_deg=float(np.rad2deg(tilt)),
        within_tilt_limit=bool(tilt <= package.motor.max_tilt),
        plan_duration_ms=float((monotonic() - started) * 1000.0),
    )
    if previous_target_xyz is not None:
        prev = np.asarray(previous_target_xyz, dtype=float)
        result["delta_from_previous_m"] = (point - prev).tolist()
    return joints, result


def _planner_worker(conn, reference_name, limits_path, kinematics_path, cpu_affinity,
                    gravity_feedforward, recompute_arm, shoulder_roll_feedforward, full_arm_feedforward,
                    match_right_arm_gains, reference_push):
    try:
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ.setdefault("MUJOCO_GL", "disable")
        extra_paths = os.environ.get(PLANNER_PYTHONPATH_ENV, "")
        for raw_path in reversed([p for p in extra_paths.split(os.pathsep) if p]):
            if raw_path not in sys.path:
                sys.path.insert(0, raw_path)

        if cpu_affinity is not None:
            wanted = set(cpu_affinity)
            os.sched_setaffinity(0, wanted)
            if os.sched_getaffinity(0) != wanted:
                raise RuntimeError(f"独立规划进程未获得所需的 CPU {sorted(wanted)}")
        try:
            os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
        except (AttributeError, OSError, PermissionError):
            pass
        try:
            os.nice(5)
        except OSError:
            pass

        from button_deployment.__main__ import BUNDLE, MID_A484, load_calibrated_clip, maximum_tilt

        package = a483.A483Package(BUNDLE, Path(limits_path), match_right_arm_gains=match_right_arm_gains)
        entry, clip, ref_pelvis = load_calibrated_clip(package, reference_name)
        arm_gravity = None
        if gravity_feedforward:
            if entry.path != MID_A484:
                raise ValueError("右臂重力前馈仅用于中位 A484")
            from button_deployment.arm_gravity import MiddleArmGravity

            arm_gravity = MiddleArmGravity(
                shoulder_roll=shoulder_roll_feedforward, full_arm=full_arm_feedforward, motor=package.motor,
            )
        arm_press = None
        if recompute_arm:
            if entry.path != MID_A484:
                raise ValueError("右臂按压重算仅用于中位 A484")
            from button_deployment.live_press import MiddlePressPlanner

            from button_deployment.arm_collision import ArmCollision
            arm_press = MiddlePressPlanner(len(clip.joints), kinematics_path=Path(kinematics_path),
                                           collision=ArmCollision())
        tilt = maximum_tilt(clip)
        n = len(a483.NAMES)
        repeatable = bool(
            np.allclose(clip.original_joints[0, :n], clip.original_joints[-1, :n], atol=1e-6)
            and np.allclose(clip.orientations[0], clip.orientations[-1], atol=1e-6)
        )
        conn.send(("ready", {
            "reference": entry.path.stem,
            "frames": len(clip.original_joints),
            "repeatable": repeatable,
            "calibrated_target_m": list(entry.target),
            "reference_pelvis_position_m": ref_pelvis.tolist(),
            "maximum_reference_tilt_deg": float(np.rad2deg(tilt)),
            "within_tilt_limit": bool(tilt <= package.motor.max_tilt),
            "play_arm_damping": entry.play_arm_damping,
            "original_joints": clip.original_joints,
            "orientations": clip.orientations,
            "root_positions": clip.root_positions,
            "cpus": sorted(os.sched_getaffinity(0)),
            "pid": os.getpid(),
        }))
    except BaseException as error:
        try:
            conn.send(("startup_error", f"{type(error).__name__}: {error}"))
        except OSError:
            pass
        return

    kinematics = Path(kinematics_path)
    while True:
        try:
            message = conn.recv()
        except EOFError:
            return
        kind = message[0]
        if kind == "stop":
            return
        if kind == "describe_anchor":
            _, req_id, anchor_q, anchor_base = message
            try:
                info = describe_anchor_pose(anchor_q, anchor_base, ref_pelvis)
                conn.send(("ok", req_id, info))
            except (AssertionError, OSError, RuntimeError, ValueError) as error:
                conn.send(("error", req_id, str(error)))
        elif kind == "plan":
            _, req_id, anchor_q, anchor_base, target_xyz, previous_target_xyz = message
            try:
                joints, aim = plan_from_anchor(
                    entry, clip, ref_pelvis, package,
                    (anchor_q, anchor_base), target_xyz,
                    previous_target_xyz=previous_target_xyz,
                    kinematics_path=kinematics,
                    arm_gravity=arm_gravity,
                    arm_press=arm_press, tcp_site=MIDDLE_TCP_SITE if entry.path == MID_A484 else None,
                    reference_push=reference_push,
                )
                conn.send(("ok", req_id, joints, aim))
            except (AssertionError, OSError, RuntimeError, ValueError) as error:
                conn.send(("error", req_id, str(error)))
        elif kind == "anchor_observation":
            _, req_id, anchor_q, anchor_base, observation = message
            try:
                from plan_button import vision_in_anchor

                result = vision_in_anchor(observation, (anchor_q, anchor_base))
                conn.send(("ok", req_id, result))
            except (AssertionError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
                conn.send(("error", req_id, str(error)))
        elif kind == "vision_probe":
            _, req_id, vision_cfg_dict = message
            try:
                from button_deployment.vision_bridge import VisionConfig, probe_vision

                cfg = VisionConfig.from_dict(vision_cfg_dict)
                conn.send(("ok", req_id, probe_vision(cfg)))
            except (AssertionError, ImportError, OSError, RuntimeError, ValueError) as error:
                conn.send(("error", req_id, str(error)))
        elif kind == "vision_plan":
            _, req_id, anchor_q, anchor_base, previous_target_xyz, vision_cfg_dict, save_dir_str, tag, do_plan = message
            try:
                from button_deployment.vision_bridge import VisionConfig, detect_in_anchor_frame

                cfg = VisionConfig.from_dict(vision_cfg_dict)
                save_dir = None if save_dir_str is None else Path(save_dir_str)
                vision_info = detect_in_anchor_frame(
                    anchor_q, anchor_base, cfg, save_dir=save_dir, tag=tag
                )
            except (AssertionError, ImportError, OSError, RuntimeError, ValueError) as error:
                conn.send(("error", req_id, str(error)))
                continue
            if not do_plan:
                conn.send(("ok", req_id, vision_info, None, None))
                continue
            try:
                joints, aim = plan_from_anchor(
                    entry, clip, ref_pelvis, package,
                    (anchor_q, anchor_base), vision_info["anchor_horiz_xyz"],
                    previous_target_xyz=previous_target_xyz,
                    kinematics_path=kinematics,
                    arm_gravity=arm_gravity,
                    arm_press=arm_press, tcp_site=MIDDLE_TCP_SITE if entry.path == MID_A484 else None,
                    reference_push=reference_push,
                )
                aim["vision"] = {
                    "camera_optical_xyz": vision_info["camera_optical_xyz"],
                    "pelvis_body_xyz": vision_info["pelvis_body_xyz"],
                    "anchor_horiz_xyz": vision_info["anchor_horiz_xyz"],
                    "pixel": vision_info["pixel"],
                    "multiframe": vision_info["multiframe"],
                    "board_tilt_from_vertical_deg": vision_info["board_tilt_from_vertical_deg"],
                    "saved": vision_info["saved"],
                }
                conn.send(("ok", req_id, vision_info, joints, aim))
            except (AssertionError, OSError, RuntimeError, ValueError) as error:
                conn.send(("vision_plan_rejected", req_id, vision_info, str(error)))
        else:
            conn.send(("error", -1, f"未知规划请求类型：{kind}"))


class LiveTargetPlanner:
    """运行在空闲 CPU 上的独立 spawn 规划子进程，与实时控制进程完全隔离。"""

    def __init__(self, reference_name, limits_path, *, kinematics_path=KINEMATICS,
                 cpu_affinity=None, startup_timeout=20.0, gravity_feedforward=False, recompute_arm=False,
                 shoulder_roll_feedforward=False, full_arm_feedforward=False, match_right_arm_gains=False,
                 reference_push=False):
        if (shoulder_roll_feedforward or full_arm_feedforward) and not gravity_feedforward:
            raise ValueError("扩展右臂前馈需要启用重力前馈")
        if cpu_affinity is not None:
            missing = set(cpu_affinity) - os.sched_getaffinity(0)
            if missing:
                raise RuntimeError(f"独立规划进程需要可用的 CPU {sorted(missing)}")
        self.reference_name = str(reference_name)
        self.limits_path = Path(limits_path)
        self.kinematics_path = Path(kinematics_path)
        self.cpu_affinity = None if cpu_affinity is None else frozenset(cpu_affinity)
        self.startup_timeout = float(startup_timeout)
        self.gravity_feedforward = gravity_feedforward
        self.shoulder_roll_feedforward = shoulder_roll_feedforward
        self.full_arm_feedforward = full_arm_feedforward
        self.match_right_arm_gains = match_right_arm_gains
        self.recompute_arm = recompute_arm
        if reference_push and not recompute_arm:
            raise ValueError("渐进前推需要重算右臂参考")
        self.reference_push = reference_push
        self._lock = Lock()
        self._next_id = 0
        self._conn = None
        self._process = None
        self._ready_payload = None
        self.worker_info = None

    def __enter__(self):
        context = get_context("spawn")
        parent_conn, child_conn = context.Pipe(duplex=True)
        process = context.Process(
            target=_planner_worker,
            name="button-live-planner",
            args=(child_conn, self.reference_name, str(self.limits_path),
                  str(self.kinematics_path), self.cpu_affinity, self.gravity_feedforward, self.recompute_arm,
                  self.shoulder_roll_feedforward, self.full_arm_feedforward, self.match_right_arm_gains,
                  self.reference_push),
        )
        process.start()
        child_conn.close()
        self._conn = parent_conn
        self._process = process
        try:
            deadline = monotonic() + self.startup_timeout
            while monotonic() < deadline:
                if parent_conn.poll(0.05):
                    tag, payload = parent_conn.recv()
                    if tag == "startup_error":
                        raise RuntimeError(f"独立规划进程启动失败：{payload}")
                    if tag != "ready":
                        raise RuntimeError(f"独立规划进程返回异常握手：{tag}")
                    self._ready_payload = payload
                    self.worker_info = {
                        k: v for k, v in payload.items()
                        if k not in ("original_joints", "orientations", "root_positions")
                    }
                    if self.cpu_affinity is not None and set(payload["cpus"]) != self.cpu_affinity:
                        raise RuntimeError(
                            f"独立规划进程核绑定核对失败：期望 {sorted(self.cpu_affinity)}，实际 {payload['cpus']}"
                        )
                    return self
                if not process.is_alive():
                    raise RuntimeError(f"独立规划进程提前退出（退出码 {process.exitcode}）")
            raise RuntimeError("等待独立规划进程就绪超时")
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, exc_type, exc, traceback):
        conn, self._conn = self._conn, None
        process, self._process = self._process, None
        if conn is not None:
            try:
                conn.send(("stop",))
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
        if process is not None:
            process.join(timeout=1.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.0)

    def base_clip(self, package):
        if self._ready_payload is None:
            raise RuntimeError("独立规划进程尚未启动")
        return a483.ActionReference.from_arrays(
            package,
            self._ready_payload["original_joints"],
            self._ready_payload["orientations"],
            self._ready_payload["root_positions"],
            play_arm_damping=self._ready_payload["play_arm_damping"],
        )

    def _roundtrip(self, payload, *, timeout):
        with self._lock:
            if self._conn is None or self._process is None or not self._process.is_alive():
                raise RuntimeError("独立规划进程未运行")
            self._next_id += 1
            req_id = self._next_id
            self._conn.send((payload[0], req_id, *payload[1:]))
            deadline = monotonic() + timeout
            while monotonic() < deadline:
                if self._conn.poll(0.05):
                    reply = self._conn.recv()
                    tag = reply[0]
                    reply_id = reply[1]
                    if reply_id != req_id:
                        raise RuntimeError(f"规划响应序号不匹配（期望 {req_id}，收到 {reply_id}）")
                    if tag == "ok":
                        return reply[2:]
                    if tag == "vision_plan_rejected":
                        return ("rejected", reply[2], reply[3])
                    if tag == "error":
                        raise ValueError(reply[2])
                    raise RuntimeError(f"未知规划响应：{tag}")
                if not self._process.is_alive():
                    raise RuntimeError(f"独立规划进程在计算期间异常退出（退出码 {self._process.exitcode}）")
            raise RuntimeError(f"独立规划进程计算超时（>{timeout:g} 秒）")

    def describe_anchor(self, anchor_q, anchor_base, *, timeout=10.0):
        (info,) = self._roundtrip(
            ("describe_anchor", np.asarray(anchor_q, dtype=float), np.asarray(anchor_base, dtype=float)),
            timeout=timeout,
        )
        return info

    def plan(self, anchor_q, anchor_base, target_xyz, *, previous_target_xyz=None, timeout=15.0):
        joints, aim = self._roundtrip(
            ("plan", np.asarray(anchor_q, dtype=float), np.asarray(anchor_base, dtype=float),
             tuple(float(v) for v in target_xyz),
             None if previous_target_xyz is None else tuple(float(v) for v in previous_target_xyz)),
            timeout=timeout,
        )
        return joints, aim

    def anchor_observation(self, anchor_q, anchor_base, observation, *, timeout=10.0):
        (info,) = self._roundtrip(
            ("anchor_observation", np.asarray(anchor_q, dtype=float),
             np.asarray(anchor_base, dtype=float), observation),
            timeout=timeout,
        )
        return info

    def probe_vision(self, vision_config, *, timeout=10.0):
        cfg_dict = vision_config.to_dict() if hasattr(vision_config, "to_dict") else dict(vision_config)
        (info,) = self._roundtrip(("vision_probe", cfg_dict), timeout=timeout)
        return info

    def vision_detect_and_plan(
        self,
        anchor_q,
        anchor_base,
        vision_config,
        *,
        previous_target_xyz=None,
        save_dir=None,
        tag=None,
        do_plan=True,
        timeout=20.0,
    ):
        cfg_dict = vision_config.to_dict() if hasattr(vision_config, "to_dict") else dict(vision_config)
        reply = self._roundtrip(
            (
                "vision_plan",
                np.asarray(anchor_q, dtype=float),
                np.asarray(anchor_base, dtype=float),
                None if previous_target_xyz is None else tuple(float(v) for v in previous_target_xyz),
                cfg_dict,
                None if save_dir is None else str(save_dir),
                tag,
                bool(do_plan),
            ),
            timeout=timeout,
        )
        if len(reply) == 3 and reply[0] == "rejected":
            return reply[1], None, None, reply[2]
        vision_info, joints, aim = reply
        return vision_info, joints, aim, None


def _parse_three_floats(raw):
    cleaned = raw.strip().strip("[]()").replace(",", " ")
    parts = cleaned.split()
    if len(parts) != 3:
        raise ValueError("需要三个数值（米），例如 0.430 -0.060 0.550")
    values = tuple(float(part) for part in parts)
    if not all(np.isfinite(values)):
        raise ValueError("坐标数值必须为有限实数")
    return values


def parse_live_command(text, last_target=None):
    """解析终端在线坐标输入。返回 (kind, payload, mode) 或 None。"""
    stripped = text.strip()
    if not stripped:
        return None
    tokens = stripped.replace(",", " ").split()
    head = tokens[0].lower()
    if head in ("h", "help", "?"):
        return ("help", None, None)
    if head in ("s", "status"):
        return ("status", None, None)
    if head in ("v", "vision", "detect"):
        if len(tokens) != 1:
            raise ValueError(f"{head} 不接受额外参数")
        return ("vision", None, "vision")
    if head in ("vp", "vcheck", "preview"):
        if len(tokens) != 1:
            raise ValueError(f"{head} 不接受额外参数")
        return ("vision_preview", None, "vision_preview")
    if head == "reanchor":
        if len(tokens) != 1:
            raise ValueError("reanchor 不接受额外参数")
        return ("reanchor", None, None)
    if head == "same":
        if len(tokens) != 1:
            raise ValueError("same 不接受额外参数")
        if last_target is None:
            raise ValueError("还没有上一次成功规划的坐标，请先输入绝对坐标 X Y Z")
        return ("target", tuple(float(v) for v in last_target), "same")
    if head in ("d", "delta"):
        if last_target is None:
            raise ValueError("还没有基准坐标，请先输入一次绝对坐标 X Y Z，之后再用 d dX dY dZ 增量偏移")
        rest = stripped[len(tokens[0]):].strip()
        dx, dy, dz = _parse_three_floats(rest)
        base = tuple(float(v) for v in last_target)
        return ("target", (base[0] + dx, base[1] + dy, base[2] + dz), "delta")
    if head in ("dx", "dy", "dz"):
        if last_target is None:
            raise ValueError("还没有基准坐标，请先输入一次绝对坐标 X Y Z，之后再用 dx/dy/dz 单轴偏移")
        if len(tokens) != 2:
            raise ValueError(f"用法：{head} 偏移米数，例如 {head} 0.05")
        offset = float(tokens[1])
        if not np.isfinite(offset):
            raise ValueError("偏移量必须为有限实数")
        axis = {"dx": 0, "dy": 1, "dz": 2}[head]
        new_target = list(float(v) for v in last_target)
        new_target[axis] += offset
        return ("target", tuple(new_target), "delta")
    coords = _parse_three_floats(stripped)
    return ("target", coords, "absolute")


LIVE_HELP_TEXT = (
    "在线坐标指令说明（原点 = R1+Y 独立站稳锚定骨盆，+X 前 / +Y 左 / +Z 上，单位米）：\n"
    "  0.430 -0.060 0.550   绝对坐标 X Y Z\n"
    "  d 0.05 0 0           相对上次规划坐标增量偏移（例：X +5 cm）\n"
    "  dx 0.05 / dy ... / dz ...  单轴增量偏移\n"
    "  same                 复测上一次规划的同一坐标\n"
    "  v / vision           视觉拍照识别按键并自动规划装填（需 --vision）\n"
    "  vp / vcheck          仅视觉拍照打印识别坐标，不装填（需 --vision）\n"
    "  reanchor             按当前站稳姿态重新锚定坐标系\n"
    "  status               查看当前锚定与装填状态\n"
    "  help                 显示本帮助（停机请始终短按遥控器 B）"
)


class LiveTargetCoordinator:
    """运行在低优先级独立核上的交互协调线程，只负责终端输入与子进程规划转发。"""

    def __init__(self, trial, planner, *, reference_name="", stream=None, out=None,
                 input_cpu=None, log_path=None, vision_config=None, vision_dir=None, vision_capture=None,
                 stop_event=None):
        self.trial = trial
        self.planner = planner
        self.reference_name = reference_name
        self.stream = sys.stdin if stream is None else stream
        self.out = sys.stdout if out is None else out
        self.input_cpu = input_cpu
        self.log_path = None if log_path is None else Path(log_path)
        self.vision_config = vision_config
        self.vision_capture = vision_capture
        self.vision_enabled = vision_config is not None or vision_capture is not None
        self.vision_dir = None if vision_dir is None else Path(vision_dir)
        self._vision_seq = 0
        self._stop = Event() if stop_event is None else stop_event
        self._thread = Thread(target=self._run, name="live-target-input", daemon=True)
        self._anchor_info = None
        self._last_target = None
        self._last_vision = None
        self._prompt_shown = False
        self._raw_buf = bytearray()

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._stop.set()
        self._thread.join(timeout=1.0)

    def _emit(self, text, *, end="\n"):
        try:
            self.out.write(text + end)
            self.out.flush()
        except OSError:
            pass

    def _show_prompt(self):
        self._emit("目标坐标 > ", end="")
        self._prompt_shown = True

    def _record(self, **payload):
        if self.log_path is None:
            return
        if "aim" in payload and "_press_profile" in payload["aim"]:
            payload["aim"] = {key: value for key, value in payload["aim"].items() if key != "_press_profile"}
        row = {"time_ns": monotonic_ns(), **payload}
        try:
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        except OSError:
            pass

    def _save_tracking_reference(self, action_number, aim, joints, rotations, arm_reference):
        if self.log_path is None:
            return None
        name = f"reference-{action_number:03d}-{monotonic_ns()}.npz"
        path = self.log_path.with_name(name)
        temporary = path.with_suffix(".tmp")
        q = joints[:, :len(a483.NAMES)].copy()
        if arm_reference is not None and not aim.get("reference_push"):
            position, blend = arm_reference
            arm = RIGHT_ARM_JOINTS
            q[:, arm] += blend[:, None] * (position - q[:, arm])
        try:
            with temporary.open("wb") as handle:
                np.savez(handle, joint_names=a483.NAMES, joint_position_rad=q,
                         pelvis_rotation=rotations, target_xyz=aim["foot_relative_target_m"],
                         anchor_yaw_deg=aim["anchor_yaw_deg"], right_arm_recomputed=arm_reference is not None)
            temporary.replace(path)
        except OSError as error:
            self._emit(f"第 {action_number} 次按键的回放参考保存失败：{error}")
            with suppress(OSError):
                temporary.unlink(missing_ok=True)
            return None
        return name

    def _drain_trial_events(self):
        events = self.trial.drain_live_events()
        for event in events:
            kind = event[0]
            if self._prompt_shown:
                self._emit("")
                self._prompt_shown = False
            if kind == "anchored":
                _, version, anchor_q, anchor_base, yaw_deg = event
                try:
                    info = self.planner.describe_anchor(anchor_q, anchor_base)
                except (RuntimeError, ValueError) as error:
                    info = {"anchor_yaw_deg": yaw_deg, "error": str(error)}
                self._anchor_info = {"version": version, **info}
                self._last_target = None
                self._record(event="anchored", **self._anchor_info)
                pelvis = info.get("anchor_pelvis_position_m")
                repeat_text = "支持连续多点复测" if self.trial.repeat else "单次执行模式"
                self._emit("=" * 62)
                self._emit(f"[锚定完成 #{version}] 已按 R1 + Y 独立站稳后的真实站姿锁定统一坐标系")
                self._emit(f"  参考动作            : {self.reference_name}（{repeat_text}）")
                self._emit(f"  锚定骨盆朝向 yaw    : {yaw_deg:+.2f}°")
                if pelvis is not None:
                    self._emit(f"  锚定骨盆离地高度 Z0 : {pelvis[2]:.4f} 米")
                    self._emit(f"  锚定骨盆相对双足中点: X={pelvis[0]:+.4f} 米, Y={pelvis[1]:+.4f} 米")
                if self.vision_capture is None:
                    self._emit("现在可测量键帽相对当前骨盆的 X Y Z（前/左/上为正，米），直接输入：")
                    self._emit("  绝对坐标: 0.430 -0.060 0.550    增量偏移: d 0.05 0 0 或 dx 0.05")
                if self.vision_enabled:
                    self._emit("  视觉识别: v（识别并装填）  vp（仅识别预览）  reanchor / status / help")
                else:
                    self._emit("  复测同点: same    重新锚定: reanchor    状态: status    帮助: help")
                self._emit("=" * 62)
                if self.vision_config is not None and self.vision_config.auto_on_anchor:
                    anchor_snap = {
                        "phase": "READY",
                        "can_arm": True,
                        "anchor_pose": (anchor_q, anchor_base),
                        "anchor_version": version,
                    }
                    self._run_vision(anchor_snap, arm=True, trigger_reason="auto_on_anchor")
                else:
                    self._show_prompt()
            elif kind == "armed":
                _, next_num, aim, joints, rotations, arm_reference = event
                reference_file = self._save_tracking_reference(next_num, aim, joints, rotations, arm_reference)
                self._record(event="armed", action_number=next_num, aim=aim, reference_file=reference_file)
                tx, ty, tz = aim["anchor_target_m"]
                fx, fy, fz = aim["foot_relative_target_m"]
                rx, ry, rz = aim["target_m"]
                err_mm = 1000.0 * aim["maximum_press_error_m"]
                dur_ms = aim.get("plan_duration_ms", 0.0)
                delta = aim.get("delta_from_previous_m")
                self._emit(f"[已装填 第 {next_num} 次目标]（规划耗时 {dur_ms:.0f} 毫秒，按压段最大手端误差 {err_mm:.1f} 毫米）")
                self._emit(f"  相对 R1+Y 锚定骨盆 : X={tx:+.4f}, Y={ty:+.4f}, Z={tz:+.4f} 米")
                if "right_arm_press" in aim:
                    press = aim["right_arm_press"]
                    first, last = press["press_frames"]
                    self._emit(f"  右臂重算            第 {press['alignment_frame']} 帧对齐，第 {first}–{last} 帧按压")
                    if "shoulder_kp_nm_per_rad" in press:
                        shoulder_kp = press["shoulder_kp_nm_per_rad"]
                        self._emit(f"  右肩位置增益        俯仰和侧摆在按压段均为 {shoulder_kp:g} 牛米/弧度")
                    if "shoulder_kd_nm_s_per_rad" in press:
                        shoulder_kd = press["shoulder_kd_nm_s_per_rad"]
                        self._emit(f"  右肩速度阻尼        俯仰和侧摆在按压段均为 {shoulder_kd:g} 牛米·秒/弧度")
                    if "arm_kp_nm_per_rad" in press and "arm_kd_nm_s_per_rad" in press:
                        arm_kp = press["arm_kp_nm_per_rad"]
                        arm_kd = press["arm_kd_nm_s_per_rad"]
                        short = {
                            "right_shoulder_pitch_joint": "肩俯仰",
                            "right_shoulder_roll_joint": "肩侧摆",
                            "right_shoulder_yaw_joint": "肩偏航",
                            "right_elbow_joint": "肘",
                            "right_wrist_roll_joint": "腕横滚",
                            "right_wrist_pitch_joint": "腕俯仰",
                            "right_wrist_yaw_joint": "腕偏航",
                        }
                        parts = [f"{short.get(k, k)} {arm_kp[k]:g}/{arm_kd[k]:g}" for k in arm_kp]
                        self._emit("  右臂按压段 PD       " + "，".join(parts))
                if "arm_gravity_peak_nm" in aim:
                    labels = {
                        "right_shoulder_pitch_joint": "右肩俯仰",
                        "right_shoulder_roll_joint": "右肩侧摆",
                        "right_shoulder_yaw_joint": "右肩偏航",
                        "right_elbow_joint": "右肘",
                        "right_wrist_roll_joint": "右腕横滚",
                        "right_wrist_pitch_joint": "右腕俯仰",
                        "right_wrist_yaw_joint": "右腕偏航",
                    }
                    names = aim.get("arm_gravity_joint_names", [a483.NAMES[i] for i in a483.ARM_GRAVITY_JOINTS])
                    items = [f"{labels[name]} {peak:.2f} 牛米"
                             for name, peak in zip(names, aim["arm_gravity_peak_nm"], strict=True)]
                    self._emit("  重力前馈峰值        " + "，".join(items))
                    if "arm_gravity_approach_frames" in aim:
                        start, full = aim["arm_gravity_approach_frames"]
                        self._emit(f"  重力前馈渐入        第 {start} 帧开始，第 {full} 帧达到满值")
                    if "arm_gravity_scales" in aim:
                        scales = "，".join(f"{labels[name]} {scale:.0%}"
                                           for name, scale in zip(names, aim["arm_gravity_scales"], strict=True))
                        self._emit("  重力补偿比例        " + scales)
                if delta is not None:
                    self._emit(f"  相对上一目标偏移   : dX={delta[0]:+.4f}, dY={delta[1]:+.4f}, dZ={delta[2]:+.4f} 米")
                self._emit(f"  等效相对双足中点   : X={fx:+.4f}, Y={fy:+.4f}, 离地高度 H={fz:.4f} 米")
                self._emit(f"  换算到参考首帧骨盆 : X={rx:+.4f}, Y={ry:+.4f}, Z={rz:+.4f} 米")
                self._emit(">>> 确认安全后按住 R1 + X 半秒执行本次按键（也可输入新坐标覆盖）<<<")
                self._show_prompt()
            elif kind == "arm_rejected":
                _, reason = event
                self._record(event="arm_rejected", reason=reason)
                self._emit(f"[未装填] {reason}")
                if self.trial.live_snapshot()["can_arm"]:
                    self._show_prompt()
            elif kind == "action_completed":
                _, action_number, result = event
                self._record(event="action_completed", action_number=action_number, result=result)
                target_info = (result.get("button_target") or {}).get("anchor_target_m")
                target_str = ("" if target_info is None
                              else f"（坐标 X={target_info[0]:+.4f}, Y={target_info[1]:+.4f}, Z={target_info[2]:+.4f} 米）")
                press = result.get("button_result")
                outcome = "按键动作结束" if press is None else press["return_reason"]
                if press is not None and press["reached_force_setpoint"]:
                    outcome += f"（{press['trigger_force_n']:.2f} N）"
                stable = result.get("continuous_standing_s", 0)
                self._emit(f"[第 {action_number} 次 {outcome}，已收手并站稳 {stable:.2f} 秒]{target_str}")
                if self.trial.repeat:
                    if self.vision_enabled:
                        self._emit("统一锚定保持不变。输入 v 重新视觉识别装填，或输入 X Y Z / d ... / same，结束时让吊架承托后短按 B。")
                    else:
                        self._emit("统一锚定保持不变。请输入下一次目标（X Y Z / d dX dY dZ / dx 0.05 / same），或让吊架承托后短按 B 结束。")
                    self._show_prompt()

    def _emit_vision_summary(self, vinfo):
        px = vinfo.get("pixel") or {}
        sh = vinfo.get("shape") or {}
        mf = vinfo.get("multiframe") or {}
        ox, oy, oz = vinfo["camera_optical_xyz"]
        bx, by, bz = vinfo["pelvis_body_xyz"]
        hx, hy, hz = vinfo["anchor_horiz_xyz"]
        pixel_text = f"px=({px.get('u', 0):.1f}, {px.get('v', 0):.1f})"
        if self.vision_capture is None:
            self._emit(
                f"[视觉识别完成] {pixel_text}  直径≈{sh.get('est_diameter_mm', 0):.1f} mm  "
                f"有效帧={mf.get('valid_frames', 0)}/{mf.get('total_frames', 0)} "
                f"抖动={mf.get('spread_mm', 0):.1f} mm  耗时={vinfo.get('elapsed_ms', 0):.0f} ms"
            )
        else:
            self._emit(f"[视觉识别完成] {pixel_text}  分数={vinfo['score']:.3f}")
        self._emit(f"  相机光学系 (X右/Y下/Z前): ({ox:+.4f}, {oy:+.4f}, {oz:+.4f}) 米")
        self._emit(f"  骨盆本体系 (含倾角)     : ({bx:+.4f}, {by:+.4f}, {bz:+.4f}) 米")
        self._emit(f"  锚定水平骨盆系 (送入IK) : ({hx:+.4f}, {hy:+.4f}, {hz:+.4f}) 米")
        tilt = vinfo.get("board_tilt_from_vertical_deg")
        if tilt is not None:
            self._emit(f"  平面法向竖直自检        : 偏离竖直面 {tilt:+.2f}°")
        if vinfo.get("observation_dir"):
            self._emit(f"  本次取帧记录            : {vinfo['observation_dir']}")
        saved = vinfo.get("saved") or {}
        if saved.get("anchor_annotated_path"):
            self._emit(f"  标注图已保存            : {saved['anchor_annotated_path']}")

    def _run_vision(self, snap, *, arm=True, trigger_reason="manual"):
        if not self.vision_enabled:
            self._emit("[视觉未启用] 请使用 --vision（或 run_live_vision.sh）启动后再使用视觉指令")
            if snap.get("can_arm"):
                self._show_prompt()
            return
        if snap.get("anchor_pose") is None:
            self._emit(f"[等待锚定] 尚未完成 R1 + Y 独立站稳锚定（当前阶段：{snap['phase']}），请先等待站稳提示。")
            return
        if not snap.get("can_arm"):
            self._emit(f"[当前不可识别] 机器人正在执行动作或尚未站稳（当前阶段：{snap['phase']}），请等待站稳后再试。")
            return
        anchor_q, anchor_base = snap["anchor_pose"]
        anchor_version = snap["anchor_version"]
        self._vision_seq += 1
        tag = f"v{self._vision_seq:03d}_a{anchor_version}_{trigger_reason}"
        mode_label = "识别并规划装填" if arm else "仅识别预览"
        if self.vision_capture is not None and snap.get("armed_aim") is not None:
            self._emit("已有待执行轨迹。完成本次动作或输入 reanchor 更新锚点后再采集。")
            self._show_prompt()
            return
        self._emit(f"[视觉采集中 #{self._vision_seq}] 正在采集本次键帽位置并{mode_label}...")
        try:
            if self.vision_capture is None:
                vision_info, joints, aim, plan_err = self.planner.vision_detect_and_plan(
                    anchor_q, anchor_base, self.vision_config,
                    previous_target_xyz=self._last_target,
                    save_dir=self.vision_dir, tag=tag, do_plan=arm,
                )
            else:
                vision_info = self.vision_capture(
                    (anchor_q, anchor_base), self.vision_dir / tag, stop=self._stop,
                )
                joints = aim = plan_err = None
                if arm and not self._stop.is_set():
                    try:
                        joints, aim = self.planner.plan(
                            anchor_q, anchor_base, vision_info["anchor_horiz_xyz"],
                            previous_target_xyz=self._last_target,
                        )
                    except (RuntimeError, ValueError) as error:
                        plan_err = str(error)
        except (RuntimeError, ValueError) as error:
            if self._stop.is_set():
                return
            self._record(
                event="vision_rejected",
                trigger=trigger_reason,
                anchor_version=anchor_version,
                reason=str(error),
            )
            self._emit(f"[视觉识别失败] {error}（原站立状态不受影响，可输入 v 重试或手动输入 X Y Z）")
            if self.trial.live_snapshot()["can_arm"]:
                self._show_prompt()
            return

        if self._stop.is_set():
            return
        self._last_vision = vision_info
        self._record(
            event="vision_detected",
            trigger=trigger_reason,
            anchor_version=anchor_version,
            arm=arm,
            vision=vision_info,
        )
        self._emit_vision_summary(vision_info)

        if not arm:
            if self.trial.live_snapshot()["can_arm"]:
                self._show_prompt()
            return

        if plan_err is not None or joints is None or aim is None:
            reason = plan_err or "规划未返回轨迹"
            self._record(
                event="plan_rejected",
                requested_m=list(vision_info["anchor_horiz_xyz"]),
                mode="vision",
                reason=reason,
            )
            self._emit(f"[视觉规划拒绝] {reason}（原站立状态不受影响，请微调目标位置后输入 v 重试）")
            if self.trial.live_snapshot()["can_arm"]:
                self._show_prompt()
            return

        if not aim.get("within_tilt_limit", False):
            reason = f"规划动作参考倾角 {aim.get('maximum_reference_tilt_deg', 0):.2f}° 超过现场限值"
            self._record(
                event="plan_rejected",
                requested_m=list(vision_info["anchor_horiz_xyz"]),
                mode="vision",
                reason=reason,
            )
            self._emit(f"[视觉规划拒绝] {reason}")
            if self.trial.live_snapshot()["can_arm"]:
                self._show_prompt()
            return

        if self._stop.is_set():
            return
        self._last_target = tuple(float(v) for v in vision_info["anchor_horiz_xyz"])
        self._record(event="planned", mode="vision", anchor_version=anchor_version, aim=aim)
        self.trial.submit_live_target(anchor_version, joints, aim)

    def _print_status(self):
        snap = self.trial.live_snapshot()
        self._emit(f"[状态] 阶段={snap['phase']}，已完成次数={snap['action_number']}，允许装填={snap['can_arm']}")
        if self._anchor_info is not None:
            pelvis = self._anchor_info.get("anchor_pelvis_position_m")
            self._emit(f"  统一锚定 #{self._anchor_info['version']}: yaw={self._anchor_info.get('anchor_yaw_deg', 0.0):+.2f}°, "
                       f"骨盆相对双足={pelvis}")
        else:
            self._emit("  尚未完成 R1+Y 独立站稳锚定")
        if snap["armed_aim"] is not None:
            self._emit(f"  当前已装填（待 R1+X）: {snap['armed_aim'].get('anchor_target_m')}")
        else:
            self._emit("  当前未装填目标（R1+X 已锁定）")
        if self._last_target is not None:
            self._emit(f"  上次成功规划目标: {[round(v, 4) for v in self._last_target]}")

    def _handle_line(self, line_text):
        self._prompt_shown = False
        try:
            parsed = parse_live_command(line_text, last_target=self._last_target)
        except ValueError as error:
            self._emit(f"[输入无效] {error}")
            if self.trial.live_snapshot()["can_arm"]:
                self._show_prompt()
            return
        if parsed is None:
            if self.trial.live_snapshot()["can_arm"]:
                self._show_prompt()
            return
        kind, payload, mode = parsed
        if kind == "help":
            self._emit(LIVE_HELP_TEXT)
            if self.trial.live_snapshot()["can_arm"]:
                self._show_prompt()
            return
        if kind == "status":
            self._print_status()
            if self.trial.live_snapshot()["can_arm"]:
                self._show_prompt()
            return
        snap = self.trial.live_snapshot()
        if kind == "reanchor":
            if not snap["can_arm"]:
                self._emit(f"[拒绝重新锚定] 当前阶段（{snap['phase']}）不可重新锚定，请等待站稳后重试")
                return
            self._emit("[请求重新锚定] 正在按当前站稳姿态刷新统一坐标系...")
            self.trial.request_reanchor()
            return
        if kind == "vision":
            self._run_vision(snap, arm=True, trigger_reason="manual")
            return
        if kind == "vision_preview":
            self._run_vision(snap, arm=False, trigger_reason="preview")
            return
        if snap["anchor_pose"] is None:
            self._emit(f"[等待锚定] 尚未完成 R1 + Y 独立站稳锚定（当前阶段：{snap['phase']}），请先等待站稳提示。")
            return
        if not snap["can_arm"]:
            self._emit(f"[当前不可输入] 机器人正在执行动作或尚未站稳（当前阶段：{snap['phase']}），请等待本轮动作结束站稳后再输入。")
            return
        anchor_q, anchor_base = snap["anchor_pose"]
        anchor_version = snap["anchor_version"]
        prev_for_delta = self._last_target if mode in ("delta", "absolute") else self._last_target
        self._emit(f"[规划中] 目标相对锚定骨盆 X={payload[0]:+.4f}, Y={payload[1]:+.4f}, Z={payload[2]:+.4f} 米（{mode}）...")
        try:
            joints, aim = self.planner.plan(
                anchor_q, anchor_base, payload, previous_target_xyz=prev_for_delta
            )
        except (RuntimeError, ValueError) as error:
            self._record(event="plan_rejected", requested_m=list(payload), mode=mode, reason=str(error))
            self._emit(f"[规划拒绝] {error}（原站立状态不受影响，请调整坐标后重新输入）")
            if self.trial.live_snapshot()["can_arm"]:
                self._show_prompt()
            return
        if not aim.get("within_tilt_limit", False):
            reason = f"规划动作参考倾角 {aim.get('maximum_reference_tilt_deg', 0):.2f}° 超过现场限值"
            self._record(event="plan_rejected", requested_m=list(payload), mode=mode, reason=reason)
            self._emit(f"[规划拒绝] {reason}")
            if self.trial.live_snapshot()["can_arm"]:
                self._show_prompt()
            return
        self._last_target = tuple(float(v) for v in payload)
        self._record(event="planned", mode=mode, anchor_version=anchor_version, aim=aim)
        self.trial.submit_live_target(anchor_version, joints, aim)

    def _pop_buffered_line(self):
        newline = self._raw_buf.find(b"\n")
        if newline < 0:
            return None
        raw = bytes(self._raw_buf[:newline + 1])
        del self._raw_buf[:newline + 1]
        return raw.decode("utf-8", errors="replace")

    def _read_available_line(self, fd):
        if fd is not None:
            buffered = self._pop_buffered_line()
            if buffered is not None:
                return buffered, False
            try:
                ready, _, _ = select.select([fd], [], [], 0.05)
            except (OSError, ValueError):
                self._stop.wait(0.05)
                return None, False
            if not ready:
                return None, False
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                return None, True
            if not chunk:
                if self._raw_buf:
                    tail = bytes(self._raw_buf).decode("utf-8", errors="replace")
                    self._raw_buf.clear()
                    return tail, True
                return None, True
            self._raw_buf.extend(chunk)
            return self._pop_buffered_line(), False
        line = self.stream.readline()
        if line == "":
            self._stop.wait(0.05)
            return None, True
        return line, False

    def _run(self):
        if self.input_cpu is not None:
            try:
                os.sched_setaffinity(0, {self.input_cpu})
            except OSError:
                pass
            try:
                os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
            except (AttributeError, OSError, PermissionError):
                pass
        fd = None
        try:
            candidate = self.stream.fileno()
            if isinstance(candidate, int) and candidate >= 0 and not isinstance(self.stream, io.StringIO):
                fd = candidate
        except (AttributeError, io.UnsupportedOperation, OSError):
            fd = None

        eof = False
        while not self._stop.is_set():
            self._drain_trial_events()
            if eof:
                self._stop.wait(0.05)
                continue
            line_text, got_eof = self._read_available_line(fd)
            if line_text is not None:
                self._handle_line(line_text)
                self._drain_trial_events()
            if got_eof:
                eof = True
        self._drain_trial_events()
