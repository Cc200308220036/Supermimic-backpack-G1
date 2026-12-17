"""在现场遥控确认下验证 A483 首帧站立，再原速跟踪动作。"""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import sys
from time import sleep

import numpy as np

from . import robot_runtime as runtime
from .a483_control import LimitedMotorCommand
from .a483_reach import RIGHT_ARM_JOINTS
from .aligned_stand import ALIGN_NS, HOLD_NS, standing_gains
from .control import StandingReference, smoothstep
from .geometry import rotation
from .observe_robot import HERE, NAMES, ModeQuery, Observer, run_folder
from .process_observer import FEEDBACK_PRIORITY, ProcessObserver
from .press_profile import PressGeometry, PressProfile
from .remote_control import BUTTON_NAMES, MODEL_BUTTONS, RemoteStart, RemoteStopped
from .robot_standing import DEFAULT_MODEL, StandingPackage, StandingRangeError
from .standing_sequence import FIXED_STAND_VERIFIED, StandingSequence


WAIT_LIFT = "保持接管姿态，吊架承托且双脚离地后按住 R1 + 上 半秒"
ALIGN = "双脚离地，缓慢对齐动作全身首帧"
CHECK_AIR = "悬吊下逐轴核对动作首帧"
HOLD = "悬吊姿态已对齐，保持吊架承托，缓慢下降至双脚平贴地面并分担重量"
FEET_READY = "首帧相对脚位已对齐。现场确认双脚平贴地面并承重、吊架仍承托后，按住 R1 + A 半秒"
HANDOVER = "模型接入中，保持双脚接地和吊架承托"
WAIT_SLACK = "模型已接入，现可逐步减少吊架承托。双脚独立承重且吊带松弛后按住 R1 + Y 半秒"
STAND = "核对动作首帧的独立站立"
READY = "首帧反馈稳定 3 秒，现场再次确认后按住 R1 + X 半秒启动动作"
PLAY = "原速执行动作"
END_HOLD = "收手后保持末帧"
OPERATOR_PROMPTS = {
    WAIT_LIFT: "阻尼首帧已发送。让吊架托住整机，双脚离地后按住 R1 + 上 半秒。",
    ALIGN: "R1 + 上 已确认。正在对齐动作首帧，保持双脚离地和吊架承托。",
    CHECK_AIR: "正在核对悬吊姿态。保持吊架承托和双脚离地。",
    HANDOVER: "R1 + A 已确认。模型接入中，保持双脚接地和吊架承托。",
    WAIT_SLACK: "模型接入完成。现在可以逐步卸载吊架承托，吊带保持连接。"
                "双脚独立承重、吊带松弛后，按住 R1 + Y 半秒。",
    STAND: "正在核对独立站立。保持吊带连接，等待连续站稳 3 秒的提示。",
    READY: "首帧已连续站稳 3 秒。确认双腿和右臂活动范围内无人后，按住 R1 + X 半秒启动动作。",
    PLAY: "R1 + X 已确认。正在原速执行动作。",
    END_HOLD: "动作已收手，正在核对末帧站立。保持吊带连接，等待站稳确认。",
    FIXED_STAND_VERIFIED: "末帧已连续站稳 3 秒。让吊架重新承托整机后，短按 B 停发。",
}
ANKLES = np.array([index for index, name in enumerate(NAMES) if "_ankle_" in name])
ANKLE_PITCHES = [NAMES.index(f"{side}_ankle_pitch_joint") for side in ("left", "right")]
ANKLE_ROLLS = [NAMES.index(f"{side}_ankle_roll_joint") for side in ("left", "right")]
LEFT_WRIST_PITCH = NAMES.index("left_wrist_pitch_joint")
RIGHT_SHOULDER_PITCH = NAMES.index("right_shoulder_pitch_joint")
RIGHT_SHOULDER_ROLL = NAMES.index("right_shoulder_roll_joint")
RIGHT_ELBOW = NAMES.index("right_elbow_joint")
PRESS_SHOULDER_JOINTS = [RIGHT_SHOULDER_PITCH, RIGHT_SHOULDER_ROLL]
PRESS_SHOULDER_KP = 80.0
PRESS_SHOULDER_KD = 8.0
PRESS_ARM_JOINTS = RIGHT_ARM_JOINTS.tolist()
LEFT_ARM_JOINTS = [NAMES.index("left_" + NAMES[j].removeprefix("right_")) for j in PRESS_ARM_JOINTS]
PRESS_ARM_GAINS = np.array([
    (PRESS_SHOULDER_KP, PRESS_SHOULDER_KD),
    (PRESS_SHOULDER_KP, PRESS_SHOULDER_KD),
    (80.0, 3.0),
    (80.0, 3.0),
    (40.0, 1.5),
    (40.0, 1.5),
    (40.0, 1.5),
], dtype=float)
ARM_GRAVITY_JOINTS = [RIGHT_SHOULDER_PITCH, RIGHT_ELBOW]
ARM_GRAVITY_WITH_ROLL_JOINTS = [*ARM_GRAVITY_JOINTS, RIGHT_SHOULDER_ROLL]
ARM_GRAVITY_FULL_JOINTS = RIGHT_ARM_JOINTS.tolist()
ARM_GRAVITY_MAX_NM = 2.0
ARM_GRAVITY_FULL_MAX_NM = 5 * ARM_GRAVITY_MAX_NM
REPEAT_SETTLE_JOINTS = [LEFT_WRIST_PITCH, NAMES.index("left_shoulder_yaw_joint"),
                        RIGHT_SHOULDER_ROLL]
STANDING_LIMITS = (np.rad2deg(.15), .5, 8, .3, 10)
POSE_ERROR_DEG = 3.0
ANKLE_ERROR_DEG = 2.0
THREAD_CPUS = {"target": 13, "send": 8, "log": 5, "command_receiver": 5}
# 单核实时推理：全部算子在 CPU 13 (SCHED_FIFO 31) 内执行，杜绝跨核 SCHED_OTHER 优先级反转与忙等。
MODEL_WORKER_CPU = None
FEEDBACK_CPUS = frozenset({3, 4})
# 与 20 ms 单拍上限（最快 ~5 ms、最慢 <20 ms）及 2 ms 发送相位量化自洽：20 + (20 - 5) + 1 ≈ 36 ms。
MAX_ACTION_WRITE_GAP_SCALE = 1.8


def remote_pair(key):
    return RemoteStart((1 << BUTTON_NAMES.index("R1")) | (1 << BUTTON_NAMES.index(key)))


@contextmanager
def observe_motion(interface, *, arm_torque=False):
    with ProcessObserver(interface, cpu_affinity=FEEDBACK_CPUS, arm_torque=arm_torque) as observer:
        # 同名的反馈接收线程在子进程中。这里只选择主进程的组播接收线程。
        receivers = []
        for task in Path("/proc/self/task").iterdir():
            try:
                name = (task / "comm").read_text().rstrip()
            except FileNotFoundError:
                continue
            if name == "recvMC":
                receivers.append(int(task.name))
        if len(receivers) != 1:
            raise RuntimeError(f"主进程预期有一个 recvMC 线程，实际找到 {len(receivers)} 个")
        tid = receivers[0]
        original = os.sched_getaffinity(tid)
        wanted = {THREAD_CPUS["command_receiver"]}
        os.sched_setaffinity(tid, wanted)
        try:
            if os.sched_getaffinity(tid) != wanted:
                raise RuntimeError("主进程 recvMC 核绑定检查失败")
            yield observer
        finally:
            try:
                os.sched_setaffinity(tid, original)
            except ProcessLookupError:
                pass


@contextmanager
def preflight_schedule(*, realtime):
    with ExitStack() as restore:
        cpus = os.sched_getaffinity(0)
        os.sched_setaffinity(0, {THREAD_CPUS["target"]})
        restore.callback(os.sched_setaffinity, 0, cpus)
        if realtime:
            previous = os.sched_getscheduler(0), os.sched_getparam(0)
            os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(runtime.MOTION_TARGET_PRIORITY))
            restore.callback(os.sched_setscheduler, 0, *previous)
            interval = sys.getswitchinterval()
            sys.setswitchinterval(min(interval, runtime.DRIVE_DT))
            restore.callback(sys.setswitchinterval, interval)
        yield


class ActionReference:
    expected_frames = None

    def __init__(self, path, package):
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["joint_names"], NAMES)
            np.testing.assert_allclose(float(data["fps"]) * package.dt, 1)
            q, dq = data["joint_pos"], data["joint_vel"]
            quat = data["root_quat_w"]
            self.root_positions = data["root_pos_w"] if "root_pos_w" in data else None
        if (q.ndim != 2 or q.shape[1] != len(NAMES) or len(q) < 2
                or (self.expected_frames is not None and len(q) != self.expected_frames)
                or dq.shape != q.shape or quat.shape != (len(q), 4)
                or not np.isfinite(np.c_[q, dq, quat]).all()
                or not np.allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-3)
                or np.any((q[0] < package.soft_limits[:, 0]) | (q[0] > package.soft_limits[:, 1]))):
            raise ValueError("动作参考帧或首帧站姿异常")
        self.original_joints = np.concatenate((q, dq), axis=1)
        self.joints = self.original_joints
        self.orientations = np.stack([rotation(value) for value in quat])
        self.offsets = np.arange(package.layout["goal_reference_frames"]) * package.layout["goal_reference_stride"]
        self.frame = 0
        self.play_arm_damping = None

    @classmethod
    def from_arrays(cls, package, original_joints, orientations, root_positions=None, *, play_arm_damping=None):
        joints = np.array(original_joints, dtype=float, copy=True)
        mats = np.array(orientations, dtype=float, copy=True)
        n = len(NAMES)
        if (joints.ndim != 2 or joints.shape[1] != 2 * n or len(joints) < 2
                or mats.shape != (len(joints), 3, 3)
                or not np.isfinite(joints).all() or not np.isfinite(mats).all()
                or np.any((joints[0, :n] < package.soft_limits[:, 0])
                          | (joints[0, :n] > package.soft_limits[:, 1]))):
            raise ValueError("动作参考数组或首帧站姿异常")
        instance = cls.__new__(cls)
        instance.original_joints = joints
        instance.joints = joints
        instance.orientations = mats
        instance.root_positions = None if root_positions is None else np.array(root_positions, dtype=float, copy=True)
        instance.offsets = np.arange(package.layout["goal_reference_frames"]) * package.layout["goal_reference_stride"]
        instance.frame = 0
        instance.play_arm_damping = play_arm_damping
        return instance

    def heading_for(self, base):
        first = self.orientations[0]
        angle = np.arctan2(base[1, 0], base[0, 0]) - np.arctan2(first[1, 0], first[0, 0])
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    @property
    def q(self):
        return self.joints[self.frame, :len(NAMES)]

    @property
    def rotation(self):
        return self.aligned[self.frame]

    def goal(self, _frames, base):
        indices = np.minimum(self.frame + self.offsets, len(self.joints) - 1)
        relative = (base.T @ self.aligned[indices])[..., :2]
        return np.concatenate((self.joints[indices].ravel(), relative.ravel())).astype(np.float32)


class A483Reference(ActionReference):
    expected_frames = 216

    def aim_at(self, package, target, kinematics=None):
        from .a483_reach import KINEMATICS, retarget

        self.joints, result = retarget(self, package, target, kinematics or KINEMATICS)
        return result


class A483Package(StandingPackage):
    inference_threads = 1
    max_joint_speed_rad_s = LimitedMotorCommand.measured_speed_limit

    def __init__(self, bundle, config, *, match_right_arm_gains=False):
        super().__init__(bundle)
        self.motor = LimitedMotorCommand(config, self, self.soft_limits.mean(axis=1))
        self.match_right_arm_gains = match_right_arm_gains
        self.press_arm_gains = PRESS_ARM_GAINS
        if match_right_arm_gains:
            for gain in (self.motor.kp, self.motor.kd):
                gain[PRESS_ARM_JOINTS] = gain[LEFT_ARM_JOINTS]
            self.press_arm_gains = np.column_stack((self.motor.kp[PRESS_ARM_JOINTS],
                                                    self.motor.kd[PRESS_ARM_JOINTS]))
            for joint in (*PRESS_SHOULDER_JOINTS, RIGHT_ELBOW):
                self.press_arm_gains[PRESS_ARM_JOINTS.index(joint)] = (70.0, 5.0)
        self.max_tilt_deg = np.rad2deg(self.motor.max_tilt)
        self.torque_limits = np.column_stack((-self.motor.estimated_torque_limit, self.motor.estimated_torque_limit))

    def load_robot_model(self, model_path=DEFAULT_MODEL):
        required = set(THREAD_CPUS.values())
        if MODEL_WORKER_CPU is not None:
            required.add(MODEL_WORKER_CPU)
        missing = required - os.sched_getaffinity(0)
        if missing:
            raise RuntimeError(f"A483 实时核配置需要可用的 CPU {sorted(missing)}，请核对启动时的核范围")
        self.load_model(model_path, worker_cpu=MODEL_WORKER_CPU)

    def validate_state(self, reading, *, require_enabled=True):
        state, base, gyro = super().validate_state(reading, require_enabled=require_enabled)
        q, dq, torque, _ = state.T
        problem = self.motor.check_feedback(q, dq, torque, base[2, 2])
        if problem is not None:
            axes = np.flatnonzero(np.abs(torque) > self.motor.feedback_torque_limit + 1e-9)
            details = [f"{NAMES[i]} 实测力矩 {torque[i]:.3f} 牛·米，上限 {self.motor.feedback_torque_limit[i]:g} 牛·米"
                       for i in axes]
            raise StandingRangeError(details or [problem], reading.received_ns, state,
                                     np.asarray(reading.message.imu_state.quaternion), gyro)
        return state, base, gyro

    def validate_frame(self, frame, state):
        super().validate_frame(frame, state)
        if np.any(np.abs(frame[:, 4]) > self.motor.torque_limit):
            raise RuntimeError("A483 前馈力矩超出关节限值")


def arm_gravity_limits_nm(axes, motor=None):
    if axes == ARM_GRAVITY_FULL_JOINTS:
        limit = ARM_GRAVITY_FULL_MAX_NM
    elif axes in (ARM_GRAVITY_JOINTS, ARM_GRAVITY_WITH_ROLL_JOINTS):
        limit = ARM_GRAVITY_MAX_NM
    else:
        raise ValueError("重力前馈的关节顺序异常")
    if motor is None:
        if axes == ARM_GRAVITY_FULL_JOINTS:
            raise ValueError("全右臂重力前馈需要现场关节力矩限值")
        return np.full(len(axes), limit)
    return np.minimum(limit, motor.torque_limit[axes])


class A483Trial(StandingSequence):
    def __init__(self, package, clip, *, align_only=False, repeat=False, live_target=False,
                 recompute_arm=False, record_arm_torque=False, return_gravity=None):
        if live_target and align_only:
            raise ValueError("在线目标模式不能与仅首帧落地对齐同时使用")
        self.package = package
        self.clip = clip
        self.align_only = align_only
        self.record_arm_torque = record_arm_torque
        self.stop_force_n = None
        self.return_gravity = return_gravity
        self.torque_intervals = None
        self.live_target = bool(live_target)
        self.press_geometry = None
        self.push_reaction = None
        if recompute_arm or record_arm_torque:
            # 接管前只编译一次，几何和反力各自保留独立的运算数据。
            self.press_geometry = PressGeometry.load()
            if record_arm_torque:
                from .press_force import PushReaction
                self.push_reaction = PushReaction(self.press_geometry.model)
        self.repeat = (repeat and not align_only
                       and np.allclose(clip.joints[0, :len(NAMES)], clip.joints[-1, :len(NAMES)], atol=1e-6)
                       and np.allclose(clip.orientations[0], clip.orientations[-1], atol=1e-6))
        self._live_commands = SimpleQueue()
        self._live_events = SimpleQueue()
        self.anchor_pose = None
        self.anchor_version = 0
        self.anchor_yaw_deg = None
        self.armed_aim = None
        self._play_gravity_torque_nm = None
        self._play_press = None
        self.active_aim = None
        self.last_aim = None
        self._live_snapshot_key = None
        self._live_snapshot = self._build_live_snapshot(phase=WAIT_LIFT, can_arm=False)

    def _build_live_snapshot(self, *, phase, can_arm):
        return {
            "phase": phase,
            "can_arm": bool(can_arm),
            "anchor_pose": self.anchor_pose,
            "anchor_version": self.anchor_version,
            "anchor_yaw_deg": self.anchor_yaw_deg,
            "armed_aim": None if self.armed_aim is None else dict(self.armed_aim),
            "active_aim": None if self.active_aim is None else dict(self.active_aim),
            "last_aim": None if self.last_aim is None else dict(self.last_aim),
            "action_number": getattr(self, "action_number", 0),
            "repeat": self.repeat,
        }

    def _refresh_live_snapshot(self, *, can_arm, force=False):
        if not self.live_target:
            return
        key = (
            self.phase,
            bool(can_arm),
            self.anchor_version,
            id(self.armed_aim),
            id(self.active_aim),
            self.action_number,
        )
        if force or key != self._live_snapshot_key:
            self._live_snapshot_key = key
            self._live_snapshot = self._build_live_snapshot(phase=self.phase, can_arm=can_arm)

    def live_snapshot(self):
        return self._live_snapshot

    def submit_live_target(self, anchor_version, joints, aim):
        if not self.live_target:
            raise RuntimeError("当前试验未启用在线目标模式")
        aim = dict(aim)
        samples = aim.pop("arm_gravity_torque_nm", None)
        play_gravity = None
        full_arm_gravity = False
        if samples is not None:
            # 在输入线程展开力矩数组。控制循环只按动作帧取已经校验的值。
            frame_count = len(self.clip.joints)
            try:
                axes = ARM_GRAVITY_JOINTS
                names = aim.get("arm_gravity_joint_names")
                if names is not None:
                    axes = [NAMES.index(name) for name in names]
                limits = arm_gravity_limits_nm(axes, self.package.motor)
                samples = np.asarray(samples, dtype=float)
                if (samples.shape != (frame_count, len(axes))
                        or not np.isfinite(samples).all()
                        or (np.abs(samples) > limits).any()
                        or samples[[0, -1]].any()):
                    raise ValueError("重力前馈帧数、首尾或力矩范围异常")
            except (TypeError, ValueError):
                self._live_events.put(("arm_rejected", "重力前馈的关节、帧数、首尾或力矩范围异常"))
                return
            play_gravity = np.zeros((frame_count, len(NAMES)))
            play_gravity[:, axes] = samples
            play_gravity.setflags(write=False)
            full_arm_gravity = axes == ARM_GRAVITY_FULL_JOINTS
        play_press = None
        press = aim.pop("_press_profile", None)
        if self.record_arm_torque and press is None:
            self._live_events.put(("arm_rejected", "力矩记录模式需要已重算的右臂轨迹"))
            return
        if press is not None:
            try:
                if self.record_arm_torque:
                    from .press_force import ContactReturn
                    press_type = ContactReturn
                    reference_options = {}
                    if "reference_push" in press:
                        from button_deployment.reference_push import ReferencePush

                        press_type = ReferencePush
                        reference_options = {"joints": joints, "package": self.package}
                    play_press = press_type(
                        press, len(self.clip.joints), self.package.motor, self.stop_force_n,
                        reference_arm=self.clip.original_joints[:, RIGHT_ARM_JOINTS],
                        return_gravity=self.return_gravity if play_gravity is not None else None,
                        geometry=self.press_geometry, estimator=self.push_reaction,
                        full_arm_gravity=full_arm_gravity, **reference_options,
                    )
                else:
                    play_press = PressProfile(press, len(self.clip.joints), self.package.motor, geometry=self.press_geometry)
            except (KeyError, TypeError, ValueError) as error:
                self._live_events.put(("arm_rejected", str(error)))
                return
        self._live_commands.put(("arm", int(anchor_version), joints, aim, play_gravity, play_press))

    def request_reanchor(self):
        if not self.live_target:
            raise RuntimeError("当前试验未启用在线目标模式")
        self._live_commands.put(("reanchor",))

    def drain_live_events(self):
        items = []
        while True:
            try:
                items.append(self._live_events.get_nowait())
            except Empty:
                return items

    def _align_heading(self, base):
        base_joints = getattr(self.clip, "original_joints", self.clip.joints)
        self.clip.aligned = self.clip.heading_for(base) @ self.clip.orientations
        self.initial = StandingReference(base_joints[0, :len(NAMES)], self.clip.aligned[0])
        self.final = StandingReference(base_joints[-1, :len(NAMES)], self.clip.aligned[-1])
        self.plan.reference = self.initial

    def _capture_anchor(self, q, base):
        self._align_heading(base)
        anchor_q = np.array(q, dtype=float, copy=True)
        anchor_base = np.array(base, dtype=float, copy=True)
        anchor_q.setflags(write=False)
        anchor_base.setflags(write=False)
        self.anchor_version += 1
        self.anchor_pose = (anchor_q, anchor_base)
        self.anchor_yaw_deg = float(np.rad2deg(np.arctan2(anchor_base[1, 0], anchor_base[0, 0])))
        self._live_events.put(("anchored", self.anchor_version, anchor_q, anchor_base, self.anchor_yaw_deg))

    def _process_live_commands(self, state, base, *, can_arm, stable_duration=0.0):
        if not self.live_target:
            return
        changed = False
        while True:
            try:
                item = self._live_commands.get_nowait()
            except Empty:
                break
            kind = item[0]
            if not can_arm:
                if kind == "reanchor":
                    self._live_events.put(("arm_rejected", f"当前阶段（{self.phase}）不可重新锚定，请等待站稳后再试"))
                else:
                    self._live_events.put(("arm_rejected", f"当前阶段（{self.phase}）不可装填目标，请等待站稳后重新输入"))
                continue
            if kind == "reanchor":
                if stable_duration < 3.0:
                    self._live_events.put(("arm_rejected", "当前站姿尚未连续稳定满 3 秒，无法重新锚定"))
                    continue
                self._capture_anchor(state[:, 0], base)
                self.armed_aim = None
                self._play_gravity_torque_nm = None
                self._play_press = None
                self.play_confirm.reset()
                changed = True
                continue
            _, expected_version, joints, aim, play_gravity, play_press = item
            if expected_version != self.anchor_version:
                self._live_events.put(("arm_rejected", "锚定坐标系已更新，旧规划已丢弃，请重新输入坐标"))
                continue
            expected_shape = getattr(self.clip, "original_joints", self.clip.joints).shape
            joints_arr = np.asarray(joints, dtype=float)
            if (joints_arr.shape != expected_shape or not np.isfinite(joints_arr).all()
                    or not np.allclose(joints_arr[0, :len(NAMES)], self.initial.q, atol=1e-4)
                    or not np.allclose(joints_arr[-1, :len(NAMES)], self.final.q, atol=1e-4)):
                self._live_events.put(("arm_rejected", "规划轨迹与当前首尾站姿不连续，已拒绝装填"))
                continue
            self.clip.joints = joints_arr
            self._play_gravity_torque_nm = play_gravity
            self._play_press = play_press
            self.armed_aim = dict(aim)
            self.last_aim = dict(aim)
            self.play_confirm.reset()
            arm_reference = None if play_press is None else (play_press.position, play_press.blend)
            self._live_events.put(("armed", self.action_number + 1, dict(aim), joints_arr,
                                   self.clip.aligned, arm_reference))
            changed = True
        self._refresh_live_snapshot(can_arm=can_arm, force=changed)

    def operator_prompt(self, phase, previous_phase=None):
        if phase == STAND and previous_phase == WAIT_SLACK:
            return "R1 + Y 已确认。" + OPERATOR_PROMPTS[STAND]
        if phase == FIXED_STAND_VERIFIED and self.align_only:
            return "R1 + A 已确认。首帧落地对齐通过，保持吊架承托，短按 B 停发。"
        if self.live_target:
            if phase == READY:
                return ("首帧已连续站稳 3 秒，已按当前站姿与朝向锁定统一锚定基准。"
                        "请先在终端输入 X Y Z（米）并等待装填提示，确认无人后再按住 R1 + X 半秒启动动作。")
            if phase == PLAY and self.active_aim is not None and "anchor_target_m" in self.active_aim:
                tx, ty, tz = self.active_aim["anchor_target_m"]
                return (f"R1 + X 已确认。正在原速执行第 {self.action_number} 次动作"
                        f"（相对锚定骨盆 X={tx:.3f}, Y={ty:.3f}, Z={tz:.3f} 米）。")
            if phase == FIXED_STAND_VERIFIED and self.repeat:
                return (f"第 {self.action_number} 次动作已收手并站稳 3 秒。统一锚定保持不变，"
                        "请在终端输入下一次坐标（X Y Z / d dX dY dZ / same），待装填后再按住 R1 + X 半秒。"
                        "结束时让吊架承托后短按 B。")
        if phase == FIXED_STAND_VERIFIED and self.repeat:
            return (f"第 {self.action_number} 次动作已收手并站稳 3 秒。松开遥控按键后，"
                    "可再按住 R1 + X 半秒，复测同一坐标。结束时让吊架承托后短按 B。")
        return OPERATOR_PROMPTS.get(phase, phase)

    def reference_for(self, base):
        return StandingReference(self.clip.joints[0, :len(NAMES)],
                                 self.clip.heading_for(base) @ self.clip.orientations[0])

    def begin(self, plan, observer, enabled_ns):
        super().__init__(plan)
        self.observer = observer
        self.enabled_ns = enabled_ns
        self.phase = WAIT_LIFT
        self.initial = plan.reference
        self.start_q = plan.original[:, 0].copy()
        self.align_gains = standing_gains()
        self.package.motor.previous = self.start_q.copy()
        self.clip.aligned = self.clip.heading_for(self.initial.rotation) @ self.clip.orientations
        self.final = StandingReference(self.clip.joints[-1, :len(NAMES)], self.clip.aligned[-1])
        self.hold_written_ns = None
        self.align_ns = None
        self.pose_stable_ns = None
        self.handover_ns = None
        self.end_hold_ns = None
        self.press_result = None
        self._arm_handoff = None
        self.align_torque = np.zeros_like(self.start_q)
        self.lift_confirm = remote_pair("上")
        self.model_confirm = RemoteStart(MODEL_BUTTONS)
        self.slack_confirm = remote_pair("Y")
        self.play_confirm = remote_pair("X")
        self.sent_times = []
        self.press_wait_ticks = 0
        self.action_number = 0
        self.landing_result = None
        self.independent_result = None
        self._live_commands = SimpleQueue()
        self._live_events = SimpleQueue()
        self.anchor_pose = None
        self.anchor_version = 0
        self.anchor_yaw_deg = None
        self.armed_aim = None
        self._play_gravity_torque_nm = None
        self._play_press = None
        self.active_aim = None
        self.last_aim = None
        self._live_snapshot_key = None
        self._refresh_live_snapshot(can_arm=False, force=True)

    def _confirmed(self, trigger, eligible):
        if eligible:
            return runtime.read_remote_start(trigger, *self.observer.remote()[:2])
        trigger.reset()
        return False

    def placement_metrics(self, q, base):
        actual = self.package.geometry.foot_poses(q, base)
        reference = self.package.geometry.foot_poses(self.initial.q, self.initial.rotation)
        measured_yaw = np.arctan2(base[1, 0], base[0, 0])
        reference_yaw = np.arctan2(self.initial.rotation[1, 0], self.initial.rotation[0, 0])
        toe_diff = np.array([
            np.arctan2(r[1, 0], r[0, 0]) - np.arctan2(s[1, 0], s[0, 0]) - (measured_yaw - reference_yaw)
            for (_, r), (_, s) in zip(actual, reference, strict=True)
        ])
        actual_sep = actual[0][0] - actual[1][0]
        expected_sep = reference[0][0] - reference[1][0]
        # 在各自的骨盆水平朝向下比较脚间距，允许整机同向转动。
        delta = measured_yaw - reference_yaw
        c, s = np.cos(delta), np.sin(delta)
        expected_sep = np.array([[c, -s], [s, c]]) @ expected_sep[:2]
        errors = np.rad2deg(q - self.initial.q)
        return {
            "pose_errors_deg": errors.tolist(),
            "largest_pose_error_joint": NAMES[int(np.abs(errors).argmax())],
            "ankle_errors_deg": dict(zip((NAMES[i] for i in ANKLES), errors[ANKLES].tolist(), strict=True)),
            "maximum_ankle_error_deg": float(np.abs(errors[ANKLES]).max()),
            "foot_placement_error_mm": float(1000 * np.linalg.norm(actual_sep[:2] - expected_sep)),
            "foot_heading_errors_deg": np.rad2deg(np.arctan2(np.sin(toe_diff), np.cos(toe_diff))).tolist(),
        }

    def read_arm_torque(self, reading, state, base, gyro):
        from .arm_torque_log import TorqueIntervals
        if self.torque_intervals is None:
            self.torque_intervals = TorqueIntervals(self.package.dt)
        record = self.torque_intervals.read(reading, reading.message.arm_torque_packet)
        record.update(phase=self.phase, reference_frame=self.step+1 if self.phase==PLAY else None,
                      action_number=self.action_number, stop_force_n=self.stop_force_n,
                      push_reaction_n=None, hand_gap_m=None, target_force_active=False,
                      return_trigger=False, returning=False)
        press = self._play_press
        if self.phase != PLAY or press is None:
            return record
        force = None
        if record["mean_tau_nm"] is not None:
            feedback = state.copy()
            feedback[PRESS_ARM_JOINTS, 2] = record["mean_tau_nm"]
            first = press.previous_velocity is None
            value, press.previous_velocity = press.estimator.estimate(
                feedback, base, gyro, record["interval_s"], press.previous_velocity, press.from_world[0],
            )
            gap = press.target[0] - press.estimator.hand_front_x(press.from_world[0])
            if np.isfinite(gap):
                record["hand_gap_m"] = float(gap)
            if not first and np.isfinite(value) and record["hand_gap_m"] is not None:
                force = value
            else:
                record["sample_status"] = "反力估算初始化或无效"
        else:
            press.previous_velocity = None
        was_returning = press.released
        press.take_sample(self.step, force, reading.received_ns, hand_gap_m=record["hand_gap_m"])
        record.update(push_reaction_n=force, return_trigger=press.released and not was_returning,
                      target_force_active=bool(press.target_force_active),
                      returning=press.released, return_reason=press.trigger_reason)
        return record

    def update(self, state, base, gyro, now_ns, *, foot_separation=None):
        waiting = None
        if self.phase == PLAY and self._play_press is not None:
            waiting = self._play_press.waiting_for(self.step, state[:, 0], base)
        if self.phase == PLAY:
            if len(self.sent_times) != self.step + self.press_wait_ticks + 1:
                raise RuntimeError(f"动作第 {self.step + 1} 帧未确认发送")
            if waiting is None:
                self.step += 1
            else:
                self.press_wait_ticks += 1
            if self.step == len(self.clip.joints):
                self.plan.reference = self.final
                self.plan.anchor = foot_separation.copy()
                self.phase = END_HOLD
                self._play_gravity_torque_nm = None
                self._arm_handoff = (
                    None
                    if getattr(self._play_press, "rl_retreat", False)
                    else getattr(self._play_press, "shape_right_arm", None)
                )
                press_result = getattr(self._play_press, "result_for_log", None)
                self.press_result = press_result() if press_result is not None else None
                self._play_press = None
                self.end_hold_ns = now_ns
                self.stable_since = self.stable_peaks = None
            else:
                self.clip.frame = self.step

        if self.repeat and self.phase in (END_HOLD, FIXED_STAND_VERIFIED) and self.stable_since is None:
            # 站稳计时重启时，以当前双足位置计算接下来三秒的脚位变化。
            self.plan.anchor = foot_separation.copy()
        metrics = self.metrics(state, base, gyro, foot_separation)
        if waiting is not None:
            metrics["press_wait"] = waiting
        if self.phase == PLAY and self._play_press is not None:
            reference_metrics = getattr(self._play_press, "reference_metrics", None)
            if reference_metrics is not None:
                metrics.update(reference_metrics())
        if self.phase == WAIT_LIFT:
            quiet = metrics["joint_speed_rad_s"] <= .25 and metrics["gyro_rad_s"] <= .20
            if self._confirmed(self.lift_confirm, quiet):
                self.start_q = self.package.motor.previous.copy()
                self.align_ns = now_ns
                self.phase = ALIGN
        if self.phase == ALIGN and now_ns - self.align_ns >= ALIGN_NS:
            self.phase = CHECK_AIR
        if self.phase in (CHECK_AIR, HOLD, FEET_READY):
            metrics.update(self.placement_metrics(state[:, 0], base))
            pose_matches = (metrics["joint_error_deg"] <= POSE_ERROR_DEG
                            and metrics["maximum_ankle_error_deg"] <= ANKLE_ERROR_DEG
                            and metrics["joint_speed_rad_s"] <= .25 and metrics["gyro_rad_s"] <= .20)
            feet_match = (metrics["tilt_error_deg"] <= 4
                          and metrics["foot_placement_error_mm"] <= 20
                          and max(map(abs, metrics["foot_heading_errors_deg"])) <= 5)
            eligible = pose_matches and (self.phase == CHECK_AIR or feet_match)
            if not eligible:
                self.pose_stable_ns = None
            elif self.pose_stable_ns is None:
                self.pose_stable_ns = now_ns
            held = self.pose_stable_ns is not None and now_ns - self.pose_stable_ns >= HOLD_NS
            if self.phase == CHECK_AIR and held:
                self.phase = HOLD
                self.pose_stable_ns = None
        if self.phase in (HOLD, FEET_READY):
            ready = (self.pose_stable_ns is not None and now_ns - self.pose_stable_ns >= HOLD_NS
                     and self.hold_written_ns is not None)
            self.phase = FEET_READY if ready else HOLD
            if self._confirmed(self.model_confirm, ready):
                self.landing_result = dict(metrics)
                if self.align_only:
                    self.result = {"trial": "吊架承托下的动作首帧落地对齐", **metrics}
                    self.phase = FIXED_STAND_VERIFIED
                else:
                    if self.live_target:
                        # 落地后先按真实落地朝向对齐参考，避免模型接入时拉扯悬吊期间产生的偏航差。
                        self._align_heading(base)
                    self.phase = HANDOVER
                    self.handover_ns = now_ns
                    self.plan.control.record_position_target(self.package.motor.previous)
        elif self.phase == HANDOVER and now_ns - self.handover_ns >= self.blend_ns:
            self.phase = WAIT_SLACK
        elif self.phase == WAIT_SLACK:
            ready = (metrics["joint_speed_rad_s"] <= .5 and metrics["gyro_rad_s"] <= .3
                     and metrics["tilt_error_deg"] <= 8)
            if self._confirmed(self.slack_confirm, ready):
                self.plan.anchor = foot_separation.copy()
                self.phase = STAND
        elif self.phase in (STAND, READY, END_HOLD) or (self.repeat and self.phase == FIXED_STAND_VERIFIED):
            duration = self._stable(metrics, STANDING_LIMITS, now_ns)
            if self.phase == END_HOLD:
                if duration >= 3:
                    periods = np.diff(self.sent_times) / 1e6
                    self.result = {"continuous_standing_s": duration, "a483_frames_sent": len(self.sent_times) - self.press_wait_ticks,
                                   "press_wait_ticks": self.press_wait_ticks,
                                   "action_period_ms_min_max": [float(periods.min()), float(periods.max())],
                                   "landing_pose": self.landing_result, "independent_standing": self.independent_result,
                                   **self.stable_peaks}
                    if self.repeat:
                        self.result["action_number"] = self.action_number
                        # 续测以已站稳的脚位为起点，排除收手初期的落脚调整。
                        self.plan.anchor = foot_separation.copy()
                    if self.press_result is not None:
                        self.result["button_result"] = self.press_result
                    if self.live_target:
                        self.result["anchor_version"] = self.anchor_version
                        self.result["anchor_yaw_deg"] = self.anchor_yaw_deg
                        if self.active_aim is not None:
                            self.result["button_target"] = dict(self.active_aim)
                        self._live_events.put(("action_completed", self.action_number, dict(self.result)))
                    self.phase = FIXED_STAND_VERIFIED
            else:
                if self.phase != FIXED_STAND_VERIFIED:
                    self.phase = READY if duration >= 3 else STAND
                    if self.live_target and self.phase == READY and self.anchor_pose is None:
                        self._capture_anchor(state[:, 0], base)
                can_arm = (self.live_target and self.anchor_pose is not None
                           and (self.phase == READY or (self.repeat and self.phase == FIXED_STAND_VERIFIED)))
                if self.live_target:
                    self._process_live_commands(state, base, can_arm=can_arm, stable_duration=duration)
                eligible = duration >= 3 and (not self.live_target or self.armed_aim is not None)
                if self._confirmed(self.play_confirm, eligible):
                    self.independent_result = {"continuous_standing_s": duration, **self.stable_peaks}
                    self.action_number += 1
                    if self.live_target:
                        self.active_aim = self.armed_aim
                        self.armed_aim = None
                    self.sent_times.clear()
                    self.press_wait_ticks = 0
                    self._arm_handoff = None
                    self.end_hold_ns = self.result = None
                    self.plan.reference = self.clip
                    self.clip.frame = self.step = 0
                    self.phase = PLAY
        if self.live_target:
            can_arm_now = (self.anchor_pose is not None
                           and (self.phase == READY or (self.repeat and self.phase == FIXED_STAND_VERIFIED)))
            if not can_arm_now:
                self._process_live_commands(state, base, can_arm=False)
            else:
                self._refresh_live_snapshot(can_arm=True)
        return metrics

    @property
    def blend_ns(self):
        return round(self.package.transfer_steps * self.package.dt * 1e9)

    def command(self, state, base, gyro, now_ns, *, infer):
        q, dq = state[:, :2].T
        motor = self.package.motor
        gains = np.column_stack((motor.kp, motor.kd))
        if self.phase in (PLAY, END_HOLD):
            # 在速度接近保护值前增加双踝俯仰阻尼，抑制触地时的速度突变。
            speed = np.abs(dq[ANKLE_PITCHES])
            gains[ANKLE_PITCHES, 1] += 2.0 + 6.0 * np.clip((speed - .4) / 1.2, 0, 1)
        arm_damping = getattr(self.clip, "play_arm_damping", None)
        if self.phase == PLAY and arm_damping is not None and not self.package.match_right_arm_gains:
            # 慢速按键在抬手与按压段回调右臂附加阻尼，减少举臂滞后；收手及站稳段平滑恢复原阻尼。
            sp_extra, el_extra, restore_step, restore_frames = arm_damping
            fade_in = smoothstep(self.step / 25.0)
            fade_out = 1.0 - smoothstep((self.step - restore_step) / restore_frames)
            keep = float(fade_in * fade_out)
            gains[RIGHT_SHOULDER_PITCH, 1] -= keep * (
                motor.arm_damping["right_shoulder_pitch_joint"] - sp_extra
            )
            gains[RIGHT_ELBOW, 1] -= keep * (
                motor.arm_damping["right_elbow_joint"] - el_extra
            )
        if self.repeat and self.phase in (END_HOLD, FIXED_STAND_VERIFIED):
            # 抑制连续动作收手后的双踝侧摆，沿用原站稳限值。
            speed = np.abs(dq[ANKLE_ROLLS])
            gains[ANKLE_ROLLS, 1] += 2.0 + 6.0 * np.clip((speed - .15) / .35, 0, 1)
        support_torque = 0.0
        if self.handover_ns is None:
            progress = 0.0 if self.align_ns is None else smoothstep((now_ns - self.align_ns) / ALIGN_NS)
            raw = self.start_q + progress * (self.initial.q - self.start_q)
            initial_gains = self.plan.original[:, 2:4]
            gains = initial_gains + smoothstep((now_ns - self.enabled_ns) / HOLD_NS) * (self.align_gains - initial_gains)
            if self.phase in (CHECK_AIR, HOLD, FEET_READY, FIXED_STAND_VERIFIED):
                # 缓慢补足静态负载力矩，关节位置目标仍为原始首帧。
                steady = np.abs(dq) <= .25
                trim_step = gains[:, 0] * (raw - q) * self.package.dt / 1.5
                trim_limit = motor.torque_limit * .5
                self.align_torque = np.clip(self.align_torque + trim_step * steady, -trim_limit, trim_limit)
                support_torque = self.align_torque
        else:
            model = self.plan.control
            model.observe(q, dq, base, gyro)
            reference_input = getattr(self._play_press, "reference_input", None)
            preview = (reference_input(self.clip, self.step, q, base)
                       if self.phase == PLAY and reference_input is not None else None)
            raw = model.target(self.plan.reference if preview is None else preview, base, infer)
            if self.phase == HANDOVER:
                progress = smoothstep((now_ns - self.handover_ns) / self.blend_ns)
                raw = self.initial.q + progress * (raw - self.initial.q)
                gains = self.align_gains + progress * (gains - self.align_gains)
                support_torque = self.align_torque * (1 - progress)
            elif self.phase == PLAY:
                if self._play_gravity_torque_nm is not None:
                    support_torque = self._play_gravity_torque_nm[self.step]
                if reference_input is not None and (
                    not self._play_press.released
                    or getattr(self._play_press, "rl_retreat", False)
                ):
                    if not self._play_press.released:
                        self._play_press.shape_approach(raw, q, base)
                        support_torque = self._play_press.approach_support(q, base)
                    else:
                        support_torque = self._play_press.retreat_support(
                            self.step, raw, q, base, motor.previous
                        )
                elif self._play_press is not None:
                    standing = gains[PRESS_ARM_JOINTS]
                    pressing = standing if reference_input is not None else self.package.press_arm_gains
                    if self.package.match_right_arm_gains:
                        # 按轨迹权重在站立和按压增益之间平滑切换。
                        gains[PRESS_ARM_JOINTS] = PressProfile.arm_gains(
                            self._play_press, self.step, standing, pressing,
                        )
                    else:
                        gains[PRESS_ARM_JOINTS] = self._play_press.arm_gains(self.step, standing, pressing)
                    arm_request = self._play_press.apply(self.step, raw, q, dq, base, gains, motor)
                    course = self._play_press.course
                    shape_arm = getattr(self._play_press, "shape_right_arm", None)
                    if shape_arm is not None:
                        support_torque = self._play_press.support_for_return(self.step, q, base, support_torque)
                        support_torque, shoulder_velocity = shape_arm(
                            self.step, raw, motor.previous, now_ns, support_torque,
                            q=q, base=base, arm_request=arm_request,
                        )
                        if shoulder_velocity:
                            support_torque[RIGHT_SHOULDER_PITCH] += gains[RIGHT_SHOULDER_PITCH, 1] * shoulder_velocity
                    elif course is not None and course[1] < self.step <= course[2]:
                        # 按实际发送的位置增量计算肩俯仰速度，经原力矩限幅与重力补偿一起下发。
                        joint = RIGHT_SHOULDER_PITCH
                        travel = np.clip(raw[joint] - motor.previous[joint],
                                         -self._play_press.arm_step_limit, self._play_press.arm_step_limit)
                        support_torque = np.broadcast_to(support_torque, q.shape).copy()
                        support_torque[joint] += gains[joint, 1] * travel / self.package.dt
            elif self.end_hold_ns is not None:
                # 收手后小幅补偿静态偏差，保持模型对姿态变化的响应。
                progress = smoothstep((now_ns - self.end_hold_ns) / HOLD_NS)
                joints = REPEAT_SETTLE_JOINTS if self.repeat else [LEFT_WRIST_PITCH]
                trim_limit = np.deg2rad(2.5)
                error = self.final.q[joints] - raw[joints]
                raw[joints] += progress * np.clip(error, -trim_limit, trim_limit)
                if self.phase == END_HOLD and self._arm_handoff is not None:
                    support_torque, _ = self._arm_handoff(
                        self.step, raw, motor.previous, now_ns, support_torque,
                    )
        target, feedforward = motor.update(
            raw, q, dq, gains=gains.T, support_torque=support_torque,
            limit_left_knee=self.phase == PLAY or self.end_hold_ns is not None,
        )
        if self.phase == HANDOVER:
            # 模型观测使用经过交接混合和限幅后实际提交的位置目标。
            model.record_position_target(target)
        return np.column_stack((target, np.zeros_like(target), gains, feedforward, self.plan.original[:, 5]))

    def target_written(self, phase, step, now_ns):
        if phase != PLAY:
            return
        if step + self.press_wait_ticks != len(self.sent_times):
            raise RuntimeError("发送的参考帧序号不连续")
        limit_ns = MAX_ACTION_WRITE_GAP_SCALE * self.package.dt * 1e9
        if self.sent_times and now_ns - self.sent_times[-1] > limit_ns:
            raise RuntimeError(f"相邻参考帧的发送间隔超过 {limit_ns / 1e6:g} 毫秒")
        self.sent_times.append(now_ns)

    def allow_stationary_delay(self, phase, state, base, gyro):
        return bool(phase in (FEET_READY, WAIT_SLACK, STAND, READY, FIXED_STAND_VERIFIED)
                    and np.abs(state[:, 1]).max() <= .25
                    and np.linalg.norm(gyro) <= .20
                    and base[2] @ self.plan.reference.rotation[2] >= np.cos(np.deg2rad(4)))

    def frame_written(self, phase, now_ns):
        if phase == HOLD and self.hold_written_ns is None:
            self.hold_written_ns = now_ns

    def check_feedback(self, _state):
        pass  # A483Package 已在推理端和发送端检查各轴反馈。

    def completion(self, _now_ns):
        return None  # 由现场接回吊架承托并按 B 结束试验。


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--limits", required=True, type=Path)
    parser.add_argument("--interface")
    parser.add_argument("--model", type=Path, help="按键所用的动作模型")
    parser.add_argument("--target", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="键帽相对 A483 首帧站姿骨盆的位置，前、左、上为正，单位为米")
    parser.add_argument("--kinematics", type=Path, help="坐标模式使用的 G1 运动学 XML")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--align-only", action="store_true", help="现场只核对首帧落地对齐并保持")
    args = parser.parse_args()
    if args.execute and args.interface is None:
        parser.error("真机运行需要指定网口")
    if args.target is not None and args.model is None:
        parser.error("坐标按键请用 --model 指定已验证的动作模型")
    package = A483Package(HERE / "assets/standing.npz", args.limits)
    reference = A483Reference(args.reference, package)
    if args.target is not None:
        try:
            aim = reference.aim_at(package, args.target, args.kinematics)
        except ValueError as error:
            parser.error(str(error))
        print(f"A483 键帽坐标 {aim['target_m']} 米，按压段最大手端误差 "
              f"{1000*aim['maximum_press_error_m']:.1f} 毫米", flush=True)
    trial = A483Trial(package, reference, align_only=args.align_only)
    run_trial(package, trial, args.model or DEFAULT_MODEL, args.interface, execute=args.execute)


def run_trial(package, trial, model_path, interface=None, *, execute=False, log_prefix="a483-motion",
              drive_context=None, output_folder=None, stop_event=None):
    if execute and interface is None:
        raise ValueError("真机运行需要指定网口")
    if interface is None:
        package.load_model(model_path)
        print(f"模型和 {len(trial.clip.joints)} 帧参考已通过离线加载，控制周期 {package.dt * 1000:g} 毫秒", flush=True)
        return

    package.load_robot_model(model_path)
    observer_context = (observe_motion(interface, arm_torque=trial.record_arm_torque)
                        if execute else nullcontext(Observer(interface)))
    with observer_context as observer:
        query = ModeQuery()
        sleep(.25)
        folder = run_folder(log_prefix) if output_folder is None else Path(output_folder)
        print(folder, flush=True)
        if execute and observer.feedback_priority() != FEEDBACK_PRIORITY:
            raise SystemExit(f"A483 主动试验需要反馈进程实时优先级 {FEEDBACK_PRIORITY}")
        print("开始只读预检。保持官方锁定站立和吊架承托。", flush=True)
        with preflight_schedule(realtime=execute):
            if not runtime.shadow(observer, package, folder, query=query, reference_for=trial.reference_for):
                raise SystemExit("A483 只读预检未通过")
        print("只读预检已通过。", flush=True)
        if not execute:
            return
        try:
            with (nullcontext() if drive_context is None else drive_context(folder)):
                runtime.drive(observer, query.switcher, package, folder, alignment=trial,
                              official_query=query, target_written=trial.target_written, realtime=True,
                              allow_stationary_delay=trial.allow_stationary_delay, suspended_takeover=True,
                              thread_cpus=THREAD_CPUS, stop_event=stop_event)
        except RemoteStopped:
            print("遥控器收到 B，本轮已停止。现场确认吊架承托和控制归属。", flush=True)


if __name__ == "__main__":
    main()
