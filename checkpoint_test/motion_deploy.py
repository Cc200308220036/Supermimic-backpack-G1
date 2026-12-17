"""十帧 SuperMimic 部署入口。默认只读，主动控制由现场遥控器保持使能。"""

import argparse
from dataclasses import dataclass
import fcntl
import json
import math
from pathlib import Path
import signal
import struct
from threading import Condition, Event
from time import monotonic, sleep

import numpy as np

from g1_motion_readonly import read_motion as motion


HERE = Path(__file__).resolve().parent
HIGH_NAME = "high_button_push_001__A480.npz"
HIGH_REFERENCE = HERE / "motion-10frames-round-076000" / HIGH_NAME
PERIOD = motion.PERIOD
STATE_MAX_AGE = 2 * PERIOD
NUM_GOAL_FRAMES = 10
GOAL_STRIDE = 5
R1 = 1 << 0
SELECT = 1 << 3


@dataclass
class JointControl:
    names: list
    indices: list
    offset: np.ndarray
    scale: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    torque_limit: np.ndarray

    @classmethod
    def load(cls):
        names, indices, offset, scale = motion.read_control()
        config = json.loads(motion.CONTROL_PATH.read_text(encoding="utf-8"))
        joints = sorted(config["joints"], key=lambda joint: joint["action_index"])
        lower, upper = np.asarray([joint["soft_joint_limit_rad"] for joint in joints]).T
        kp = np.asarray([joint["kp_nm_per_rad"] for joint in joints])
        kd = np.asarray([joint["kd_nm_s_per_rad"] for joint in joints])
        torque_limit = np.min(np.abs([joint["torque_limit_nm"] for joint in joints]), axis=1)
        if (not np.isfinite(np.r_[lower, upper, kp, kd, torque_limit]).all()
                or np.any(lower >= upper) or np.any(kp <= 0) or np.any(kd <= 0)
                or np.any(torque_limit <= 0)):
            raise ValueError("关节控制参数异常")
        return cls(names, indices, offset, scale, lower, upper, kp, kd, torque_limit)


@dataclass(frozen=True)
class LiveLimits:
    max_target_speed_rad_s: float
    max_tracking_error_rad: float
    max_motor_torque_nm: float
    max_tilt_rad: float
    gain_scale: float
    damping_kd: float

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        limits = cls(**data)
        if not all(math.isfinite(value) and value > 0 for value in vars(limits).values()):
            raise ValueError("现场控制参数应为正的有限数值")
        if limits.gain_scale > 1 or limits.max_tilt_rad >= math.pi / 2 or limits.max_tracking_error_rad >= math.pi:
            raise ValueError("增益比例或角度限制超出范围")
        if limits.damping_kd > 8:
            raise ValueError("退出阻尼超过宇树部署示例的设置")
        return limits


@dataclass
class RobotState:
    received: float
    tick: int
    machine: int
    quaternion: np.ndarray
    gyro: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    torque: np.ndarray
    buttons: int

    @classmethod
    def decode(cls, received, message, joints):
        if message.mode_pr != 0 or len(message.motor_state) <= max(joints.indices):
            raise RuntimeError("当前电机状态与 29 轴俯仰／横滚坐标不匹配")
        motors = [message.motor_state[index] for index in joints.indices]
        q, dq, torque = np.asarray([[motor.q, motor.dq, motor.tau_est] for motor in motors], dtype=np.float32).T
        gyro = np.asarray(message.imu_state.gyroscope, dtype=np.float32)
        quaternion = np.asarray(message.imu_state.quaternion, dtype=np.float64)
        motion.rotation(quaternion)
        if gyro.shape != (3,) or not np.isfinite(np.r_[gyro, q, dq, torque]).all():
            raise ValueError("机器人状态包含异常数值")
        remote = bytes(message.wireless_remote)
        if len(remote) < 4:
            raise ValueError("遥控器状态长度不足")
        return cls(received, int(message.tick), int(message.mode_machine),
                   quaternion / np.linalg.norm(quaternion), gyro, q, dq, torque,
                   struct.unpack_from("<H", remote, 2)[0])

    def proprio(self, base, offset, previous):
        return np.concatenate((-base[2], self.gyro, self.q - offset, self.dq, previous)).astype(np.float32)


class StateStream:
    def __init__(self, interface, joints):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

        ChannelFactoryInitialize(0, interface)
        self.joints = joints
        self.condition = Condition()
        self.message = None
        self.subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.subscriber.Init(self.receive, 1)

    def receive(self, message):
        with self.condition:
            self.message = monotonic(), message
            self.condition.notify()

    def get(self, previous_tick=None):
        with self.condition:
            available = self.condition.wait_for(
                lambda: self.message is not None and self.message[1].tick != previous_tick,
                timeout=5.0 if self.message is None else STATE_MAX_AGE,
            )
            if not available:
                raise RuntimeError("等待新的 G1 状态超时")
            received, message = self.message
        if monotonic() - received > STATE_MAX_AGE:
            raise RuntimeError("G1 状态超过两个推理周期")
        return RobotState.decode(received, message, self.joints)

    def close(self):
        self.subscriber.Close()


@dataclass(frozen=True)
class StandingPose:
    q: np.ndarray
    quaternion: np.ndarray

    @classmethod
    def load(cls, path, names):
        with np.load(path, allow_pickle=False) as archive:
            if archive["joint_names"].tolist() != names:
                raise ValueError("站姿参考的关节顺序不同")
            q = np.asarray(archive["joint_pos"], dtype=np.float32)
            quaternion = np.asarray(archive["root_quat_w"], dtype=np.float64)
        if q.shape != (len(names),) or not np.isfinite(q).all():
            raise ValueError("站姿参考关节角异常")
        motion.rotation(quaternion)
        return cls(q, quaternion / np.linalg.norm(quaternion))

    def save(self, path, names):
        with path.open("xb") as stream:
            np.savez(stream, joint_names=names, joint_pos=self.q, root_quat_w=self.quaternion)


def capture_stand(stream, cancelled):
    deadline = monotonic()
    last_tick = None
    angles, attitudes = [], []
    for _ in range(round(1.0 / PERIOD)):
        if cancelled.wait(max(0.0, deadline - monotonic())):
            raise RuntimeError("站姿采样已取消")
        state = stream.get(last_tick)
        angles.append(state.q)
        attitude = state.quaternion
        if attitudes and np.dot(attitude, attitudes[0]) < 0:
            attitude = -attitude
        attitudes.append(attitude)
        last_tick = state.tick
        deadline += PERIOD
    if np.ptp(angles, axis=0).max() > np.deg2rad(2):
        raise RuntimeError("采样期间关节摆动超过 2 度，请在站稳后重试")
    quaternion = np.mean(attitudes, axis=0)
    motion.rotation(quaternion)
    return StandingPose(np.median(angles, axis=0), quaternion / np.linalg.norm(quaternion))


def align_quats(quaternions, measured):
    base = motion.rotation(quaternions[0])
    alignment = motion.align_heading(base, measured) @ base.T
    half_angle = 0.5 * math.atan2(alignment[1, 0], alignment[0, 0])
    c, s = math.cos(half_angle), math.sin(half_angle)
    w, x, y, z = np.asarray(quaternions).T
    return np.column_stack((c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w))


@dataclass
class Reference:
    joints: np.ndarray
    rotations: np.ndarray

    @classmethod
    def stationary(cls, stand, measured, length=1):
        joints = np.r_[stand.q, np.zeros_like(stand.q)]
        rotation = motion.align_heading(motion.rotation(stand.quaternion), measured)
        return cls(np.repeat(joints[None], length, axis=0),
                   np.repeat(rotation[None], length, axis=0))

    @classmethod
    def build(cls, action, stand, measured, names, seconds, high_path):
        if action == "stand":
            return cls.stationary(stand, measured, round(seconds / PERIOD))
        stand_quat = align_quats(stand.quaternion[None], measured)[0]
        stand_joints = np.r_[stand.q, np.zeros(len(names), dtype=np.float32)]
        with np.load(high_path, allow_pickle=False) as archive:
            if archive["joint_names"].tolist() != names or float(archive["fps"]) != round(1 / PERIOD):
                raise ValueError("高位参考的关节顺序或帧率不匹配")
            q, dq = np.asarray(archive["joint_pos"]), np.asarray(archive["joint_vel"])
            orientations = np.asarray(archive["root_quat_w"])
        if (q.ndim != 2 or q.shape[1] != len(names) or not len(q) or dq.shape != q.shape
                or orientations.shape != (len(q), 4) or not np.isfinite(np.c_[q, dq, orientations]).all()):
            raise ValueError("高位参考的输入形状或数值异常")

        # 与已录像的仿真采用同一段站立、姿态过渡和高位动作参考。
        high_quat = align_quats(orientations, measured)
        first = high_quat[0] if np.dot(stand_quat, high_quat[0]) >= 0 else -high_quat[0]
        hold_steps, transition_steps = round(0.5 / PERIOD), round(0.6 / PERIOD)
        phase = (np.arange(transition_steps) / transition_steps)[:, None]
        blend = phase**2 * (3 - 2 * phase)
        rate = 6 * phase * (1 - phase) / (transition_steps * PERIOD)
        difference = q[0] - stand.q
        path_quat = (1 - blend) * stand_quat + blend * first
        path_quat /= np.linalg.norm(path_quat, axis=1)[:, None]
        quats = np.concatenate((np.repeat(stand_quat[None], hold_steps, axis=0), path_quat, high_quat))
        target = np.concatenate((np.repeat(stand_joints[None], hold_steps, axis=0),
                                 np.c_[stand.q + blend * difference, rate * difference], np.c_[q, dq]))
        return cls(target.astype(np.float32), np.stack([motion.rotation(quat) for quat in quats]))

    def goal(self, frame, base, state=None):
        ids = np.minimum(frame + GOAL_STRIDE * np.arange(NUM_GOAL_FRAMES), len(self.joints) - 1)
        return np.concatenate((self.joints[ids].ravel(),
                               (base.T @ self.rotations[ids])[..., :2].ravel())).astype(np.float32)


class MotionPolicy:
    def __init__(self, session, joints):
        self.session = session
        self.joints = joints
        self.previous = np.zeros(len(joints.names), dtype=np.float32)
        self.history = None

    def observe(self, state):
        base = motion.rotation(state.quaternion)
        sensor = state.proprio(base, self.joints.offset, self.previous)
        if self.history is None:
            self.history = np.repeat(sensor[None], motion.HISTORY_LENGTH, axis=0)
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = sensor
        return base

    def target(self, state, reference, frame):
        base = self.observe(state)
        action = motion.infer(self.session, self.history, reference.goal(frame, base, state))
        return self.joints.offset + self.joints.scale * action

    def record_applied(self, target):
        self.previous = ((target - self.joints.offset) / self.joints.scale).astype(np.float32)


def check_robot(state, joints, limits, machine, *, enable=R1, exit_buttons=SELECT):
    if state.machine != machine:
        raise RuntimeError("运行中机型模式发生变化")
    if state.buttons & exit_buttons == exit_buttons or state.buttons & enable != enable:
        label = "R1" if enable == R1 else "遥控使能键"
        raise RuntimeError(f"遥控器退出或 {label} 已松开")
    tilt = math.acos(float(np.clip(motion.rotation(state.quaternion)[2, 2], -1, 1)))
    if tilt > limits.max_tilt_rad:
        raise RuntimeError(f"机身倾斜超过现场设置，实测 {math.degrees(tilt):.2f} 度，"
                           f"上限 {math.degrees(limits.max_tilt_rad):.2f} 度")
    if np.any((state.q < joints.lower) | (state.q > joints.upper)):
        raise RuntimeError("实测关节角超出允许范围")
    if np.any(np.abs(state.torque) > np.minimum(joints.torque_limit, limits.max_motor_torque_nm)):
        raise RuntimeError("电机估计力矩超过现场设置")


def bounded_target(raw, previous, state, joints, limits, *, brake_joints=()):
    invalid = ~np.isfinite(raw)
    desired = np.clip(raw, joints.lower, joints.upper)
    if len(brake_joints):
        # 右臂接近软限位时，为本周期内按实测角速度继续运动的距离留出余量。
        i = brake_joints
        travel = np.clip(state.dq[i] * PERIOD, joints.lower[i] - joints.upper[i],
                         joints.upper[i] - joints.lower[i])
        desired[i] = np.clip(desired[i], joints.lower[i] - np.minimum(travel, 0),
                             joints.upper[i] - np.maximum(travel, 0))
    angle_error = np.abs(desired - state.q)
    affected = invalid | (angle_error > limits.max_tracking_error_rad)
    if np.any(affected):
        rows = [f"关节目标检查触发保护（单位 rad，绝对角差限值 {limits.max_tracking_error_rad:.6f}）"]
        for i in np.flatnonzero(affected):
            reason = "目标角为非有限值" if invalid[i] else "角差超限"
            rows.append(f"{joints.names[i]}  模型目标角 {raw[i]:.6f}  限位后目标角 {desired[i]:.6f}  实测角 {state.q[i]:.6f}  "
                        f"绝对角差 {angle_error[i]:.6f}  {reason}")
        raise RuntimeError("\n".join(rows))
    step = limits.max_target_speed_rad_s * PERIOD
    low = np.maximum(joints.lower, previous - step)
    high = np.minimum(joints.upper, previous + step)
    if np.any(low > high):
        raise RuntimeError("当前关节角与允许的目标范围不相交")
    target = np.clip(desired, low, high)
    torque = limits.gain_scale * (joints.kp * (target - state.q) - joints.kd * state.dq)
    if np.any(np.abs(torque) > np.minimum(joints.torque_limit, limits.max_motor_torque_nm)):
        raise RuntimeError("预估位置闭环力矩超过现场设置")
    return target


def release_official_ai(switcher, authorize_release):
    from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient

    loco = LocoClient()
    loco.SetTimeout(1.0)
    loco.Init()
    status, phase = loco.GetFsmId()
    if status != 0 or phase not in (0, 1, 4):  # 零力矩、阻尼、站立
        raise RuntimeError(f"官方运控尚未进入可交接姿态，状态 {phase}")
    status, active = switcher.CheckMode()
    name = active.get("name") if status == 0 and isinstance(active, dict) else None
    if name == "":
        return
    if name != "ai":
        raise RuntimeError("当前运控状态已改变，请重新确认后接管")
    authorize_release()
    release_status, _ = switcher.ReleaseMode()
    deadline = monotonic() + 2.0
    while True:
        status, active = switcher.CheckMode()
        if status == 0 and isinstance(active, dict):
            name = active.get("name")
            if name == "":
                print("官方运控 ai 已释放", flush=True)
                return
            if name != "ai":
                raise RuntimeError(f"运控切换到其他服务 {name}")
        if monotonic() >= deadline:
            raise RuntimeError(f"官方运控 ai 释放未确认，接口返回 {release_status}")
        sleep(0.05)


class CommandOutput:
    def __init__(self, joints, limits, machine, *, authorize_release=None):
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
        from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
        from unitree_sdk2py.utils.crc import CRC

        switcher = MotionSwitcherClient()
        switcher.SetTimeout(1.0)
        switcher.Init()
        status, active = switcher.CheckMode()
        name = active.get("name") if status == 0 and isinstance(active, dict) else None
        if name != "" and (name != "ai" or authorize_release is None):
            raise RuntimeError("请先由现场人员确认并退出官方运控，再启动主动控制")
        self.check = CRC()
        if name == "ai":
            release_official_ai(switcher, authorize_release)
        existing = Event()
        observer = ChannelSubscriber("rt/lowcmd", LowCmd_)
        observer.Init(lambda _: existing.set(), 1)
        try:
            if existing.wait(0.25):
                raise RuntimeError("发现其他控制程序正在发布关节命令")
        finally:
            observer.Close()
        self.joints, self.limits = joints, limits
        self.command = unitree_hg_msg_dds__LowCmd_()
        self.command.mode_machine, self.command.mode_pr = machine, 0
        for idx in joints.indices:
            self.command.motor_cmd[idx].mode = 1
        self.channel = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.channel.Init()

    def send(self, target, damping=False, *, feedforward=None):
        for i, idx in enumerate(self.joints.indices):
            motor = self.command.motor_cmd[idx]
            motor.q = float(target[i])
            motor.dq = 0.0
            motor.tau = 0.0 if damping or feedforward is None else float(feedforward[i])
            motor.kp = 0.0 if damping else float(self.joints.kp[i] * self.limits.gain_scale)
            motor.kd = self.limits.damping_kd if damping else float(self.joints.kd[i] * self.limits.gain_scale)
        self.command.crc = self.check.Crc(self.command)
        if not self.channel.Write(self.command):
            raise RuntimeError("G1 命令发布失败")

    def close(self):
        self.channel.Close()


def wait_for_operator(stream, cancelled):
    deadline = monotonic() + 15
    state = stream.get()
    released = not state.buttons & R1
    print("等待现场人员按住遥控器 R1，Select 退出。", flush=True)
    while monotonic() < deadline and not cancelled.is_set():
        if state.buttons & SELECT:
            break
        if released and state.buttons & R1:
            return state
        released = released or not state.buttons & R1
        state = stream.get(state.tick)
    raise RuntimeError("现场使能已取消或超时")


def run(stream, session, joints, reference, first, cancelled, output=None, limits=None):
    policy = MotionPolicy(session, joints)
    target_previous = first.q.copy()
    state = first
    started_output = False
    deadline = monotonic()
    peak, peak_joint = 0.0, joints.names[0]
    try:
        for frame in range(len(reference.joints)):
            if cancelled.wait(max(0.0, deadline - monotonic())):
                raise RuntimeError("操作已取消")
            if output is not None and monotonic() - deadline > PERIOD:
                raise RuntimeError("控制周期超时")
            if frame:
                state = stream.get(state.tick)
            if output is not None:
                check_robot(state, joints, limits, first.machine)
            raw = policy.target(state, reference, frame)
            error = np.abs(raw - state.q)
            index = int(error.argmax())
            if error[index] > peak:
                peak, peak_joint = float(error[index]), joints.names[index]
            if output is not None:
                # 首帧沿用交接时的实测角。随后按现场速度上限渐进接入。
                desired = bounded_target(raw, target_previous, state, joints, limits)
                latest = stream.get()
                check_robot(latest, joints, limits, first.machine)
                now = monotonic()
                if now >= deadline + PERIOD or now - state.received > STATE_MAX_AGE:
                    raise RuntimeError("推理结果已超出控制周期或状态有效时间")
                target = latest.q.copy() if frame == 0 else desired
                target = bounded_target(target, target_previous, latest, joints, limits)
                started_output = True
                output.send(target)
                target_previous = target
                policy.record_applied(target)
            deadline += PERIOD
    finally:
        if started_output:
            send_exit_damping(output, state.q)
    return len(reference.joints), peak_joint, math.degrees(peak)


def send_exit_damping(output, position):
    # 该退出动作依赖通信仍可用，现场吊装须保持。
    failures = 0
    pause = Event()
    for _ in range(10):
        try:
            output.send(position, damping=True)
        except (OSError, RuntimeError):
            failures += 1
        pause.wait(PERIOD)
    if failures:
        print(f"退出阻尼有 {failures} 帧发送失败，需现场确认机器人状态", flush=True)
    if failures == 10:
        raise RuntimeError("退出阻尼发布失败")


def workspace_path(value):
    path = Path(value).resolve()
    if not path.is_relative_to(HERE.parent):
        raise argparse.ArgumentTypeError("路径应位于目标工作空间内")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("stand", "high"), required=True)
    parser.add_argument("--interface", default="enP2p1s0")
    parser.add_argument("--seconds", type=float, default=2.0, help="站姿保持秒数")
    parser.add_argument("--stand-reference", type=workspace_path, help="从官方站立状态采集的参考")
    parser.add_argument("--save-standing", type=workspace_path, help="只读采样后新建站姿参考")
    parser.add_argument("--execute", action="store_true", help="明确启用主动控制")
    parser.add_argument("--limits", type=workspace_path,
                        help="现场参数 JSON。字段名为 " + ", ".join(LiveLimits.__annotations__))
    args = parser.parse_args()
    if not PERIOD <= args.seconds <= 10.0:
        parser.error("站姿持续时间范围为 0.02 至 10 秒")
    if args.execute and (args.limits is None or args.stand_reference is None):
        parser.error("主动控制需要站姿参考和现场参数")
    if args.save_standing and (args.execute or args.stand_reference):
        parser.error("保存站姿时请选择只读新采样")
    cancelled = Event()
    signal.signal(signal.SIGTERM, lambda *_: cancelled.set())
    stream = output = lock = None
    try:
        joints = JointControl.load()
        limits = LiveLimits.load(args.limits) if args.execute else None
        session = motion.load_inference()
        motion.infer(session, np.zeros((10, 93), dtype=np.float32), np.zeros(640, dtype=np.float32))
        if args.execute:
            lock = (HERE / ".motion_control.lock").open("a")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stream = StateStream(args.interface, joints)
        stand = (StandingPose.load(args.stand_reference, joints.names) if args.stand_reference
                 else capture_stand(stream, cancelled))
        if args.save_standing:
            stand.save(args.save_standing, joints.names)
            print(f"站姿参考 {args.save_standing}")
        first = wait_for_operator(stream, cancelled) if args.execute else stream.get()
        reference = Reference.build(args.action, stand, motion.rotation(first.quaternion),
                                    joints.names, args.seconds, HIGH_REFERENCE)
        if args.execute:
            if np.any(np.abs(first.q - stand.q) > limits.max_tracking_error_rad):
                raise RuntimeError("交接时的实测姿态与存档站姿差异过大")
            machine = first.machine
            output = CommandOutput(joints, limits, machine)
            first = stream.get()
            check_robot(first, joints, limits, machine)
            if np.any(np.abs(first.q - stand.q) > limits.max_tracking_error_rad):
                raise RuntimeError("准备发布后姿态与站姿参考差异过大")
        count, joint, peak = run(stream, session, joints, reference, first, cancelled, output, limits)
        print(f"{'控制' if args.execute else '只读推理'}完成 {count} 步，最大原始目标角差 {joint} {peak:.2f}°")
        return 0
    except KeyboardInterrupt:
        print("操作已结束", flush=True)
        return 130
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
        print(f"运行结束：{error}", flush=True)
        return 1
    finally:
        if output is not None:
            output.close()
        if stream is not None:
            stream.close()
        if lock is not None:
            lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
