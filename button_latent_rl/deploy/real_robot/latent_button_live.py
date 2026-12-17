"""ref-2450 潜变量 RL 中高位原地按键真机入口。

基于真机独立目录 /home/jeir/chenyiwei/Supermimic_ws/Harness-button-latent-rl 运行：
1. 复用真机 Harness-button 的站立接管（R1+上/A/Y/X/B）、视觉定位、实时调度、
   独立反馈进程与关节/力矩/倾角硬保护；
2. 站立与交接阶段运行官方已验证的 policy_motion.onnx，按 standing_neutral 首帧站稳；
3. 进入 PLAY 后无缝切换为纯 NumPy + ONNXRuntime 的 6 输入 policy_ref_2450.onnx +
   RefAnchor + ArmTrajectory(ref_anchor=True) + 15 N 反力估算闭环，单模型覆盖中高位大范围
   （X: 0.28–0.58 m, Y: -0.35..+0.25 m, Z: -0.05..+0.62 m，相对锚定水平骨盆）；
4. 默认执行离线闭环自检（中位 + 高位）与官方站姿只读预检；仅传入 --execute 时才进入真机发控。
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from functools import partial
import inspect
import json
from math import isfinite
from pathlib import Path
import sys
from tempfile import mkdtemp
from threading import Event
from time import perf_counter, sleep
from types import SimpleNamespace

import mujoco
import numpy as np
import yaml

PACKAGE = Path(__file__).resolve().parent
MOTION = PACKAGE / "motion"
if str(PACKAGE) not in sys.path:
    sys.path.insert(0, str(PACKAGE))
if (MOTION / "G1_work").is_dir() and str(MOTION / "G1_work") not in sys.path:
    sys.path.insert(0, str(MOTION / "G1_work"))

from latent_runtime import (  # noqa: E402
    CONTROL_PERIOD_S,
    ArmKinematicsNP,
    LatentButtonController,
    Stage,
    TaskStateNP,
    load_joint_rows,
    resolve_asset,
    retract_reason_np,
    validate_workspace_target,
)

REFERENCE_NAME = "中高位潜变量RL(ref-2450)"
MAX_PLAY_TICKS = 500
MID_CAL_TARGET = (0.486, -0.035, 0.005)
HIGH_CAL_TARGET = (0.400, -0.070, 0.522)


def _horizontal_matrix(rot: np.ndarray) -> np.ndarray:
    yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _right_arm_indices(names) -> list[int]:
    return [i for i, n in enumerate(names) if n.startswith("right_") and i >= 15]


def _ankle_pitch_indices(names) -> list[int]:
    return [list(names).index(f"{s}_ankle_pitch_joint") for s in ("left", "right")]


def _align_right_arm_to_trained_soft_pd(package) -> np.ndarray:
    """将右臂 7 轴 PD 对齐到训练时使用的左臂软 PD，清除额外站立阻尼。"""
    from standing_handover_fixed import a483

    right = _right_arm_indices(a483.NAMES)
    left = [a483.NAMES.index(a483.NAMES[i].replace("right_", "left_")) for i in right]
    package.motor.kp[right] = package.motor.kp[left]
    package.motor.kd[right] = package.motor.kd[left]
    if hasattr(package.motor, "arm_damping"):
        for k in list(package.motor.arm_damping):
            package.motor.arm_damping[k] = 0.0
    return np.column_stack((package.motor.kp[left], package.motor.kd[left]))


def _load_neutral_stand(path: Path, expected_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    from standing_handover_fixed.geometry import rotation

    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["joint_names"], expected_names)
        q = np.asarray(data["joint_pos"], dtype=np.float64)
        rot = rotation(np.asarray(data["root_quat_w"], dtype=np.float64))
    return q, rot


def _build_neutral_clip(package, neutral_path: Path):
    from standing_handover_fixed import a483

    q0, rot0 = _load_neutral_stand(neutral_path, list(a483.NAMES))
    # 构造 500 帧静止中性站姿参考供 A483Trial 完成首帧对齐、独立站立与收手保持。
    joints = np.tile(np.concatenate((q0, np.zeros_like(q0))), (MAX_PLAY_TICKS, 1))
    orientations = np.repeat(rot0[None, :, :], MAX_PLAY_TICKS, axis=0)
    return a483.ActionReference.from_arrays(package, joints, orientations)


def _load_kinematics_model(fallback_xml: Path | None = None) -> mujoco.MjModel:
    try:
        from standing_handover_fixed.press_profile import PressGeometry

        if hasattr(PressGeometry, "load"):
            return PressGeometry.load().model
    except Exception:
        pass
    try:
        from standing_handover_fixed.a483_reach import KINEMATICS

        if Path(KINEMATICS).is_file():
            return mujoco.MjModel.from_xml_path(str(KINEMATICS))
    except Exception:
        pass
    if fallback_xml is not None and fallback_xml.is_file():
        return mujoco.MjModel.from_xml_path(str(fallback_xml))
    repo_xml = Path(__file__).resolve().parents[3] / "g1_backpack_mjlab/xmls/g1.xml"
    if repo_xml.is_file():
        return mujoco.MjModel.from_xml_path(str(repo_xml))
    raise FileNotFoundError("未能加载背包 G1 运动学 XML 模型")


def create_latent_classes():
    """延迟绑定真机目录的 standing_handover_fixed，避免离线导入副作用。"""
    from standing_handover_fixed import a483

    class LatentButtonPackage(a483.A483Package):
        max_joint_speed_rad_s = 5.5
        max_gyro_speed_rad_s = 2.2

        def __init__(self, bundle, limits):
            pkg_kwargs = {}
            if "match_right_arm_gains" in inspect.signature(a483.A483Package.__init__).parameters:
                pkg_kwargs["match_right_arm_gains"] = True
            super().__init__(bundle, limits, **pkg_kwargs)
            # 兼容高位按压约 11.5° 自然骨盆倾角，仍远低于 35° 跌倒阈值。
            self.max_tilt_deg = max(self.max_tilt_deg + 1.0, 14.0)
            self.motor.max_tilt = max(self.motor.max_tilt, np.deg2rad(self.max_tilt_deg))
            self.motor.feedback_max_tilt = np.deg2rad(self.max_tilt_deg)
            self.motor.measured_speed_limit = self.max_joint_speed_rad_s
            angle_margin = np.deg2rad(1.0)
            hard_lower, hard_upper = self.hard_limits.T
            self.motor.feedback_lower = np.maximum(self.motor.lower - angle_margin, hard_lower)
            self.motor.feedback_upper = np.minimum(self.motor.upper + angle_margin, hard_upper)
            joint_lim = getattr(self.motor, "joint_torque_limit", self.motor.torque_limit)
            fb_lim = getattr(self.motor, "feedback_torque_limit", self.motor.torque_limit)
            self.motor.feedback_torque_limit = np.minimum(1.05 * fb_lim, joint_lim)
            _align_right_arm_to_trained_soft_pd(self)

    class LatentButtonPlanner:
        """兼容 LiveTargetCoordinator 与现场视觉的键位规划器（直接接收相对锚定水平骨盆 X Y Z）。"""

        def __init__(self, clip, package):
            self.clip = clip
            self.package = package

        def describe_anchor(self, q, base):
            feet = self.package.geometry.foot_poses(q, base)
            mid = 0.5 * (feet[0][0] + feet[1][0])
            # 与 button_deployment.pelvis_positions 一致：换算到水平骨盆系下的骨盆相对双足中点坐标。
            horiz = _horizontal_matrix(base)
            pelvis = horiz @ (-mid)
            anchor_yaw_deg = float(np.rad2deg(np.arctan2(base[1, 0], base[0, 0])))
            return {
                "anchor_pelvis_position_m": pelvis.tolist(),
                "anchor_pelvis_height_m": float(pelvis[2]),
                "anchor_yaw_deg": anchor_yaw_deg,
            }

        def anchor_observation(self, q, base, observation):
            from plan_button import vision_in_anchor

            return vision_in_anchor(observation, (q, base))

        def plan(self, q, base, xyz, *, previous_target_xyz=None):
            started = perf_counter()
            point = validate_workspace_target(xyz)
            info = self.describe_anchor(q, base)
            foot_rel = point + np.asarray(info["anchor_pelvis_position_m"], dtype=float)
            ref_tilt_deg = float(
                np.rad2deg(np.arccos(np.clip(self.clip.orientations[0][2, 2], -1.0, 1.0)))
            )
            info.update(
                anchor_target_m=point.tolist(),
                foot_relative_target_m=foot_rel.tolist(),
                target_m=point.tolist(),
                height_above_ground_m=float(foot_rel[2]),
                maximum_press_error_m=0.0,
                maximum_reference_tilt_deg=ref_tilt_deg,
                within_tilt_limit=True,
                plan_duration_ms=float((perf_counter() - started) * 1000.0),
                reference="ref-2450",
                reference_name=REFERENCE_NAME,
            )
            if previous_target_xyz is not None:
                info["delta_from_previous_m"] = (
                    point - np.asarray(previous_target_xyz, dtype=float)
                ).tolist()
            return self.clip.original_joints, info

    class LatentButtonTrial(a483.A483Trial):
        """在 A483Trial 上挂载 ref-2450 纯 ONNX 闭环控制器与 15 N 反力收手。"""

        def __init__(
            self,
            package,
            clip,
            latent_ctrl: LatentButtonController,
            kinematics: ArmKinematicsNP,
            *,
            repeat=False,
            live_target=True,
            stop_force_n=15.0,
        ):
            _align_right_arm_to_trained_soft_pd(package)
            sig = inspect.signature(a483.A483Trial.__init__).parameters
            kwargs = {"repeat": repeat, "live_target": live_target}
            if "record_arm_torque" in sig:
                kwargs["record_arm_torque"] = True
            super().__init__(package, clip, **kwargs)
            self.latent_ctrl = latent_ctrl
            self.kinematics = kinematics
            self.force_cfg = dict(latent_ctrl.force_cfg)
            self.force_cfg["stop_force_n"] = float(stop_force_n)
            self.stop_force_n = float(stop_force_n)
            self.task = TaskStateNP()
            self._reset_play_runtime()

        def _reset_play_runtime(self):
            self.task.reset()
            self.kinematics.reset_force()
            self._play_started = False
            self._latent_done = False
            self._target_local = np.array(MID_CAL_TARGET, dtype=np.float64)
            self._anchor_local = np.eye(3, dtype=np.float64)
            self._normal_world = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            self._origin_rel_feet = np.zeros(3, dtype=np.float64)
            self._face_rel_feet = np.zeros(3, dtype=np.float64)
            self._idle_rel_feet = np.zeros(3, dtype=np.float64)
            self._last_ready = False
            self._last_gap = 0.2
            self._last_pre_err = 0.2
            self._last_idle_err = 0.0
            self._pending_force: float | None = None
            self._pending_force_gap: float | None = None
            self._pending_reason: str | None = None
            self._trigger_info: dict = {}

        def prepare_live_press(self, press, play_gravity):
            return None

        def submit_live_target(self, anchor_version, joints, aim):
            """ref-2450 走纯 ONNX 闭环反力收手，不依赖 A484 重算轨迹，直接装填在线目标。"""
            if not self.live_target:
                raise RuntimeError("当前试验未启用在线目标模式")
            aim = dict(aim)
            aim.pop("arm_gravity_torque_nm", None)
            aim.pop("_press_profile", None)
            if hasattr(self, "_play_press"):
                self._live_commands.put(("arm", int(anchor_version), joints, aim, None, None))
            else:
                self._live_commands.put(("arm", int(anchor_version), joints, aim))

        def _start_latent_press(self, state, base, gyro):
            self._reset_play_runtime()
            if self.active_aim is not None and "anchor_target_m" in self.active_aim:
                self._target_local = validate_workspace_target(self.active_aim["anchor_target_m"])
            q, dq = state[:, 0], state[:, 1]
            if self.anchor_pose is not None:
                anchor_q, anchor_base = self.anchor_pose
                self._anchor_local = _horizontal_matrix(anchor_base)
                self._normal_world = self._anchor_local[0].copy()
                _, _, _, _, anchor_pelvis_rel_feet, _ = self.kinematics.geometry_from_state(
                    np.asarray(anchor_q, dtype=np.float64),
                    np.zeros_like(q),
                    np.asarray(anchor_base, dtype=np.float64),
                    np.zeros(3, dtype=np.float64),
                    np.zeros(3),
                    self._anchor_local,
                    self._normal_world,
                )
                self._face_rel_feet = (
                    anchor_pelvis_rel_feet + self._anchor_local.T @ self._target_local
                )
                _, _, _, _, pelvis_rel_feet, hand_rel_feet = self.kinematics.geometry_from_state(
                    q,
                    dq,
                    base,
                    gyro,
                    np.zeros(3),
                    self._anchor_local,
                    self._normal_world,
                )
                self._origin_rel_feet = pelvis_rel_feet.copy()
                self._idle_rel_feet = hand_rel_feet.copy()
                self._target_local = self._anchor_local @ (
                    self._face_rel_feet - self._origin_rel_feet
                )
            else:
                self._anchor_local = _horizontal_matrix(base)
                self._normal_world = self._anchor_local[0].copy()
                _, _, _, _, pelvis_rel_feet, hand_rel_feet = self.kinematics.geometry_from_state(
                    q,
                    dq,
                    base,
                    gyro,
                    np.zeros(3),
                    self._anchor_local,
                    self._normal_world,
                )
                self._origin_rel_feet = pelvis_rel_feet.copy()
                self._idle_rel_feet = hand_rel_feet.copy()
                self._face_rel_feet = (
                    self._origin_rel_feet + self._anchor_local.T @ self._target_local
                )
            idle_local = self._anchor_local @ (self._idle_rel_feet - self._origin_rel_feet)
            normal_local = self._anchor_local @ self._normal_world
            sensor = np.concatenate((-base[2], gyro, q - self.latent_ctrl.offset, dq))
            self.latent_ctrl.reset(sensor, base, idle_local, normal_local)
            self.latent_ctrl.previous_target = self.package.motor.previous.copy()
            self._play_started = True
            self._trigger_info = {
                "target_local_m": self._target_local.tolist(),
                "stop_force_n": self.stop_force_n,
                "trigger_reason": None,
                "trigger_tick": None,
                "trigger_force_n": None,
                "trigger_gap_m": None,
                "end_stage": None,
            }

        def read_arm_torque(self, reading, state, base, gyro):
            record = super().read_arm_torque(reading, state, base, gyro)
            if self.phase != a483.PLAY or not self._play_started:
                return record
            st = Stage(self.task.stage)
            q, dq = state[:, 0], state[:, 1]
            mean_tau = record.get("mean_tau_nm")
            interval_s = record.get("interval_s")
            force, hand_x = self.kinematics.estimate_force(
                q, dq, base, gyro, mean_tau, interval_s, self._normal_world
            )
            force_gap = float(np.dot(self._normal_world, self._face_rel_feet) - hand_x)
            decision = retract_reason_np(
                int(st),
                (self.task.age + 1) * self.package.dt,
                force,
                force_gap,
                self.force_cfg,
            )
            self._pending_force = force
            self._pending_force_gap = force_gap
            self._pending_reason = decision
            record.update(
                latent_stage=st.name,
                push_reaction_n=force,
                hand_gap_m=force_gap,
                target_force_active=(st == Stage.PUSH and force_gap <= float(self.force_cfg["max_gap_m"])),
                return_trigger=(decision is not None),
                returning=(st >= Stage.RETRACT or decision is not None),
                return_reason=decision or self._trigger_info.get("trigger_reason"),
            )
            return record

        def command(self, state, base, gyro, now_ns, *, infer):
            if self.phase != a483.PLAY:
                return super().command(state, base, gyro, now_ns, infer=infer)
            if not self._play_started:
                self._start_latent_press(state, base, gyro)
            q, dq = state[:, 0], state[:, 1]
            motor = self.package.motor
            gains = np.column_stack((motor.kp, motor.kd))
            # 保留 A483 双踝俯仰阻尼保护，其余 29 轴严格沿用训练软 PD。
            ankle_p = _ankle_pitch_indices(a483.NAMES)
            speed = np.abs(dq[ankle_p])
            gains[ankle_p, 1] += 2.0 + 6.0 * np.clip((speed - 0.4) / 1.2, 0.0, 1.0)

            st = Stage(self.task.stage)
            to_local = _horizontal_matrix(base)
            hand_l, jac_l, center_l, bias_tau, pelvis_rel_feet, hand_rel_feet = (
                self.kinematics.geometry_from_state(
                    q,
                    dq,
                    base,
                    gyro,
                    self._origin_rel_feet,
                    self._anchor_local,
                    self._normal_world,
                )
            )
            sensor = np.concatenate((-base[2], gyro, q - self.latent_ctrl.offset, dq))
            goal = np.concatenate(
                (
                    self._target_local,
                    to_local @ (self._face_rel_feet - pelvis_rel_feet),
                    (to_local @ (-self._normal_world))[:2],
                    np.eye(4)[int(st)],
                    [min(self.task.age / 300.0, 1.0), float(st >= Stage.RETRACT), (0.085, 0.0, 0.10, 0.0)[int(st)]],
                )
            )
            desired, ready = self.latent_ctrl.joint_targets(
                sensor,
                goal,
                base,
                int(st),
                int(self.task.age),
                (hand_l, jac_l, center_l, bias_tau),
            )
            self._last_ready = bool(ready)
            delta = self._face_rel_feet - hand_rel_feet
            self._last_gap = float(np.dot(delta, self._normal_world))
            self._last_pre_err = float(np.linalg.norm(delta - 0.085 * self._normal_world))
            self._last_idle_err = float(np.linalg.norm(hand_rel_feet - self._idle_rel_feet))

            # 同步更新站立模型观测历史，确保收手切回 END_HOLD 时无状态断层。
            self.plan.control.observe(q, dq, base, gyro)
            target, feedforward = motor.update(
                desired,
                q,
                dq,
                gains=gains.T,
                support_torque=0.0,
                limit_left_knee=True,
            )
            self.plan.control.record_position_target(target)
            return np.column_stack(
                (target, np.zeros_like(target), gains, feedforward, self.plan.original[:, 5])
            )

        def update(self, state, base, gyro, now_ns, *, foot_separation=None):
            was_play = self.phase == a483.PLAY
            if was_play and self._play_started:
                tilt = float(np.arccos(np.clip(base[2, 2], -1.0, 1.0)))
                stable = tilt < np.deg2rad(6.0) and float(np.abs(state[:, 1]).max()) < 0.35
                # 若现场未走 read_arm_torque（例如纯离线回放），推按超时仍保底收手。
                reason = self._pending_reason
                if reason is None and self.task.stage == Stage.PUSH:
                    if (self.task.age + 1) * self.package.dt >= float(self.force_cfg["push_timeout_s"]):
                        reason = "push_timeout"
                trigger, settled = self.task.advance(
                    self._last_pre_err,
                    self._last_gap,
                    self._last_idle_err,
                    stable,
                    force_return=(reason is not None),
                    trajectory_ready=self._last_ready,
                )
                if trigger:
                    self._trigger_info.update(
                        trigger_reason=reason,
                        trigger_tick=int(self.task.elapsed),
                        trigger_force_n=self._pending_force,
                        trigger_gap_m=self._pending_force_gap,
                    )
                self._pending_reason = None
                self._trigger_info["end_stage"] = Stage(self.task.stage).name
                if settled or self.task.elapsed >= MAX_PLAY_TICKS - 1:
                    self._latent_done = True

            metrics = super().update(state, base, gyro, now_ns, foot_separation=foot_separation)
            if was_play and self.phase == a483.PLAY and self._latent_done:
                self.plan.reference = self.final
                self.plan.anchor = foot_separation.copy()
                self.phase = a483.END_HOLD
                self._play_gravity_torque_nm = None
                self._arm_handoff = None
                self._play_press = None
                self.end_hold_ns = now_ns
                self.stable_since = self.stable_peaks = None
                self._play_started = False
            elif was_play and self.phase != a483.PLAY:
                self._play_started = False
            elif self.phase == a483.PLAY:
                metrics["latent_stage"] = Stage(self.task.stage).name
                metrics["latent_gap_mm"] = round(self._last_gap * 1000.0, 1)
            return metrics

        def press_result(self):
            return {"latent_rl": dict(self._trigger_info)}

    return LatentButtonPackage, LatentButtonPlanner, LatentButtonTrial


def replay_preflight(
    package,
    clip,
    latent_ctrl: LatentButtonController,
    kinematics: ArmKinematicsNP,
    trial_cls,
    replay_path: Path,
    *,
    stop_force_n: float = 15.0,
) -> dict:
    """用真实 1 ms MuJoCo 闭环反馈轨迹做离线回放预检：校验限幅、指令合法性与 20 ms 耗时。"""
    from standing_handover_fixed import a483
    from standing_handover_fixed.control import StandingModel, StandingReference

    mode = np.ones(len(a483.NAMES))
    arm_idx = np.asarray(_right_arm_indices(a483.NAMES), dtype=np.int64)
    left_idx = np.array(
        [a483.NAMES.index(a483.NAMES[i].replace("right_", "left_")) for i in arm_idx],
        dtype=np.int64,
    )

    results = {}
    all_ms: list[float] = []
    with np.load(replay_path, allow_pickle=False) as traces:
        np.testing.assert_array_equal(traces["joint_names"], a483.NAMES)
        for tag in ("mid", "high"):
            target_xyz = traces[f"{tag}_target"].astype(np.float64)
            q_seq = traces[f"{tag}_q"].astype(np.float64)
            dq_seq = traces[f"{tag}_dq"].astype(np.float64)
            rot_seq = traces[f"{tag}_rot"].astype(np.float64)
            gyro_seq = traces[f"{tag}_gyro"].astype(np.float64)
            trig_tick = int(traces[f"{tag}_trigger_tick"])

            anchor_q = q_seq[0].copy()
            anchor_base = rot_seq[0].copy()
            trial = trial_cls(
                package,
                clip,
                latent_ctrl,
                kinematics,
                repeat=False,
                live_target=False,
                stop_force_n=stop_force_n,
            )
            first = StandingReference(anchor_q, anchor_base)
            sep = package.geometry.separation(anchor_q, anchor_base)
            plan = SimpleNamespace(
                control=StandingModel(package.layout),
                reference=first,
                anchor=sep,
                original=np.column_stack((np.zeros((len(mode), 5)), mode)),
            )
            plan.control.record_position_target(anchor_q)
            trial.begin(plan, None, 0)
            trial._align_heading(anchor_base)
            trial.handover_ns = 0
            trial.phase = a483.PLAY
            trial.active_aim = {"anchor_target_m": target_xyz.tolist()}
            trial.plan.reference = trial.clip
            trial.clip.frame = trial.step = 0
            package.motor.previous = anchor_q.copy()

            times_ms = []
            max_step = 0.0
            max_ff = 0.0
            max_track_err = 0.0
            prev_target = anchor_q.copy()
            seen_stages: list[str] = []
            for k in range(len(q_seq) + 10):
                idx = min(k, len(q_seq) - 1)
                q = q_seq[idx]
                dq = dq_seq[idx] if k < len(q_seq) else np.zeros_like(dq_seq[-1])
                base = rot_seq[idx]
                gyro = gyro_seq[idx] if k < len(q_seq) else np.zeros(3)
                state = np.c_[q, dq, np.zeros_like(q), mode]
                now_ns = k * round(package.dt * 1e9)
                t0 = perf_counter()
                cmd = trial.command(state, base, gyro, now_ns, infer=package.infer)
                dt_ms = (perf_counter() - t0) * 1000.0
                times_ms.append(dt_ms)
                all_ms.append(dt_ms)
                package.validate_frame(cmd, state)
                np.testing.assert_allclose(cmd[arm_idx, 2:4], cmd[left_idx, 2:4], atol=1e-7, rtol=0)
                max_step = max(max_step, float(np.abs(cmd[:, 0] - prev_target).max()))
                max_ff = max(max_ff, float(np.abs(cmd[:, 4]).max()))
                max_track_err = max(max_track_err, float(np.abs(cmd[:, 0] - q).max()))
                prev_target = cmd[:, 0].copy()
                st_name = Stage(trial.task.stage).name
                if not seen_stages or seen_stages[-1] != st_name:
                    seen_stages.append(st_name)
                trial.target_written(trial.phase, trial.step, now_ns)
                if trial.task.stage == Stage.PUSH and k + 1 >= trig_tick:
                    trial._pending_reason = "force"
                    trial._pending_force = float(stop_force_n)
                    trial._pending_force_gap = 0.0
                trial.update(
                    state, base, gyro, now_ns,
                    foot_separation=package.geometry.separation(q, base),
                )
                if trial.phase == a483.END_HOLD:
                    break
                # 实时 SCHED_FIFO 回放每 25 拍小幅让出 CPU，避免连续占满 950 ms 触发内核 50 ms RT 限流。
                if (k + 1) % 25 == 0:
                    sleep(0.002)
            p99, pmax = np.quantile(times_ms, [0.99, 1.0]).tolist()
            results[f"{tag}_cal"] = {
                "target_m": target_xyz.tolist(),
                "ticks": len(times_ms),
                "stages": seen_stages,
                "ended_in_end_hold": trial.phase == a483.END_HOLD,
                "left_right_pd_strict_match": True,
                "max_target_step_rad": round(max_step, 4),
                "max_tracking_error_rad": round(max_track_err, 4),
                "max_abs_ff_nm": round(max_ff, 2),
                "compute_ms_p99_max": [round(p99, 3), round(pmax, 3)],
            }
    p50, p99, pmax = np.quantile(all_ms, [0.50, 0.99, 1.0]).tolist()
    return {
        "backend": latent_ctrl.backend,
        "cases": results,
        "command_compute_ms_p50_p99_max": [round(p50, 3), round(p99, 3), round(pmax, 3)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="预检通过后等待操作员遥控接管发控")
    mode.add_argument("--realtime-preflight", action="store_true", help="按现场实时调度做只读预检")
    mode.add_argument(
        "--offline-self-check",
        action="store_true",
        help="仅做纯离线 ONNX 回放与限幅自检（不连接机器人网口）",
    )
    parser.add_argument(
        "--stop-force-n",
        type=float,
        default=15.0,
        help="前推轴向估算反力收手阈值，单位牛（默认 %(default)g）",
    )
    args = parser.parse_args()
    if not isfinite(args.stop_force_n) or args.stop_force_n <= 0:
        parser.error("目标反力须为有限正数")

    onnx_path = resolve_asset(
        PACKAGE, "policy_ref_2450.onnx", "runs/ref-anchor/policy_ref_2450.onnx"
    )
    anchor_path = resolve_asset(
        PACKAGE, "mid_high_anchor.npz", "configs/mid_high_anchor.npz"
    )
    arms_path = resolve_asset(
        PACKAGE, "mid_high_arms.npz", "configs/mid_high_arms.npz"
    )
    neutral_path = resolve_asset(
        PACKAGE, "standing_neutral.npz", "../checkpoint_test/configs/standing_neutral.npz"
    )
    force_path = resolve_asset(
        PACKAGE, "force_trigger.yaml", "configs/force_trigger.yaml"
    )
    rows_path = resolve_asset(
        PACKAGE, "joint_rows.json", "deploy/real_robot/joint_rows.json"
    )
    replay_path = resolve_asset(
        PACKAGE, "replay_traces.npz", "deploy/real_robot/replay_traces.npz"
    )
    joint_rows = load_joint_rows(rows_path)
    force_cfg = yaml.safe_load(force_path.read_text(encoding="utf-8"))
    force_cfg["stop_force_n"] = float(args.stop_force_n)

    if args.offline_self_check:
        repo_g1 = Path(__file__).resolve().parents[3] / "G1_work"
        if repo_g1.is_dir() and str(repo_g1) not in sys.path:
            sys.path.insert(0, str(repo_g1))
        from standing_handover_fixed import a483
        from standing_handover_fixed.observe_robot import HERE as SH_HERE

        bundle = SH_HERE / "assets/standing.npz"
        limits = Path(__file__).resolve().parents[3] / "checkpoint_test/configs/live_limits.a483.json"
        if not limits.is_file():
            from button_deployment.__main__ import BUNDLE as bundle, LIMITS as limits  # type: ignore

        LatentButtonPackage, _, LatentButtonTrial = create_latent_classes()
        package = LatentButtonPackage(bundle, limits)
        clip = _build_neutral_clip(package, neutral_path)
        kinematics = ArmKinematicsNP(_load_kinematics_model(), joint_rows)
        latent_ctrl = LatentButtonController(
            onnx_path,
            anchor_path,
            arms_path,
            joint_rows,
            force_cfg,
            intra_op_threads=1,
            allow_reference_fallback=True,
        )
        # 离线自检时不强制连接站立模型，占位 infer 仅用于验证 PLAY 阶段。
        package.infer = lambda h, g: np.zeros(len(a483.NAMES), dtype=np.float32)
        report = replay_preflight(
            package,
            clip,
            latent_ctrl,
            kinematics,
            LatentButtonTrial,
            replay_path,
            stop_force_n=args.stop_force_n,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return 0

    from button_deployment.__main__ import BUNDLE, LIMITS, MODEL
    from button_deployment.live_planner import (
        INPUT_CPU,
        PLANNER_CPUS,
        LiveTargetCoordinator,
        control_affinity_guard,
    )
    from detect_round_button import ROBOT_STATE_INTERFACE
    from middle_remote import capture_for_operator
    from plan_button import save_json
    from standing_handover_fixed import a483
    from vision_worker import warm_vision_worker

    runs = PACKAGE / "runs"
    runs.mkdir(exist_ok=True)
    run = Path(mkdtemp(prefix="latent-rl-", dir=runs))
    summary = {
        "run_dir": str(run),
        "scheme": "button_latent_rl_ref_2450",
        "reference": REFERENCE_NAME,
        "onnx": str(onnx_path),
        "execute": args.execute,
        "realtime_preflight": args.realtime_preflight,
        "stop_force_n": args.stop_force_n,
    }
    print(f"本次记录 {run}", flush=True)

    LatentButtonPackage, LatentButtonPlanner, LatentButtonTrial = create_latent_classes()
    try:
        package = LatentButtonPackage(BUNDLE, LIMITS)
        clip = _build_neutral_clip(package, neutral_path)
        kinematics = ArmKinematicsNP(_load_kinematics_model(), joint_rows)
        planner = LatentButtonPlanner(clip, package)
        stop_event = Event()

        with control_affinity_guard():
            package.load_robot_model(MODEL)
            latent_ctrl = LatentButtonController(
                onnx_path,
                anchor_path,
                arms_path,
                joint_rows,
                force_cfg,
                intra_op_threads=1,
                worker_cpu=getattr(a483, "MODEL_WORKER_CPU", None),
                allow_reference_fallback=False,
            )
            trial = LatentButtonTrial(
                package,
                clip,
                latent_ctrl,
                kinematics,
                repeat=args.execute,
                live_target=True,
                stop_force_n=args.stop_force_n,
            )

            @contextmanager
            def operator_context(folder):
                print(
                    "正在预热视觉模型，完成后进入遥控等待（ref-2450 潜变量 RL 中高位按键，支持手输 X Y Z 与视觉定位）。",
                    flush=True,
                )
                with warm_vision_worker(folder, PLANNER_CPUS) as capture:
                    with LiveTargetCoordinator(
                        trial,
                        planner,
                        reference_name=REFERENCE_NAME,
                        input_cpu=INPUT_CPU,
                        log_path=folder / "live_targets.jsonl",
                        vision_dir=folder / "live_vision",
                        vision_capture=partial(capture_for_operator, capture, planner),
                        stop_event=stop_event,
                    ):
                        yield

            if hasattr(a483, "preflight_schedule"):
                with a483.preflight_schedule(realtime=args.realtime_preflight):
                    summary["motion_replay"] = replay_preflight(
                        package,
                        clip,
                        latent_ctrl,
                        kinematics,
                        LatentButtonTrial,
                        replay_path,
                        stop_force_n=args.stop_force_n,
                    )
            else:
                summary["motion_replay"] = replay_preflight(
                    package,
                    clip,
                    latent_ctrl,
                    kinematics,
                    LatentButtonTrial,
                    replay_path,
                    stop_force_n=args.stop_force_n,
                )
            save_json(run / "motion_replay.json", summary["motion_replay"])

            run_trial_kwargs = dict(
                execute=args.execute,
                output_folder=run,
                drive_context=operator_context if args.execute else None,
                stop_event=stop_event,
            )
            if "realtime_preflight" in inspect.signature(a483.run_trial).parameters:
                run_trial_kwargs["realtime_preflight"] = args.realtime_preflight
            a483.run_trial(package, trial, MODEL, ROBOT_STATE_INTERFACE, **run_trial_kwargs)
    except (AssertionError, OSError, RuntimeError, SystemExit, ValueError) as error:
        summary["error"] = str(error)

    shadow = run / "shadow.json"
    summary["robot_preflight_ready"] = shadow.is_file() and json.loads(shadow.read_text())["ready"]
    save_json(run / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    return int(not summary["robot_preflight_ready"] or "error" in summary)


if __name__ == "__main__":
    raise SystemExit(main())
