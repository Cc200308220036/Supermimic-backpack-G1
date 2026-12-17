"""SuperMimic 连续交互部署。默认只读演练，遥控映射由现场配置提供。"""

import argparse
from collections import deque
from dataclasses import dataclass
from enum import StrEnum
import fcntl
import json
import signal
from threading import Event
from time import monotonic

import numpy as np

import motion_deploy as deploy
from g1_kinematics import Geometry, StandingControl


PERIOD = deploy.PERIOD
TRANSITION_STEPS = round(0.6 / PERIOD)
ENTER_STAND_STEPS = round(2.0 / PERIOD)
STANDING_REFERENCE = deploy.HERE / "configs/standing_neutral.npz"
SETTLE_STEPS = round(0.5 / PERIOD)
STANDING_SWING_RAD = np.deg2rad(2)
STANDING_POSE_ERROR_RAD = np.deg2rad(5)
STANDING_SWING_SPEED_RAD_S = STANDING_SWING_RAD / (SETTLE_STEPS * PERIOD)
KEYS = dict(zip(
    ("R1", "L1", "START", "SELECT", "R2", "L2", "F1", "F2",
     "A", "B", "X", "Y", "UP", "RIGHT", "DOWN", "LEFT"),
    (1 << bit for bit in range(16)),
))
EVENTS = ("takeover", "stand", "high", "pause")
# 公版 29 轴快捷表包含这些组合。实际固件映射仍由现场核对。
RESERVED = (
    *[(KEYS["R1"] | KEYS[key]) for key in ("A", "B", "X", "Y", "SELECT", "UP", "RIGHT", "DOWN", "LEFT")],
    *[(KEYS[modifier] | KEYS[key]) for modifier in ("L1", "L2")
      for key in ("A", "B", "X", "Y", "UP", "LEFT", "DOWN")],
    *[(KEYS["R2"] | KEYS[key]) for key in ("A", "B", "Y", "UP", "RIGHT")],
)


def key_mask(value):
    parts = (value,) if isinstance(value, str) else value
    if not isinstance(parts, (tuple, list)) or not parts:
        raise ValueError("按键应为名称或非空名称列表")
    mask = 0
    for name in parts:
        if not isinstance(name, str) or name.upper() not in KEYS:
            raise ValueError(f"未知遥控按键 {name}")
        bit = KEYS[name.upper()]
        if mask & bit:
            raise ValueError(f"遥控组合包含重复按键 {name}")
        mask |= bit
    return mask


def key_names(mask):
    return "+".join(name for name, bit in KEYS.items() if mask & bit) or "全部松开"


@dataclass(frozen=True)
class Buttons:
    enable: int
    exit: int
    actions: dict

    @classmethod
    def from_mapping(cls, mapping):
        expected = {"enable", "exit", *EVENTS}
        if not isinstance(mapping, dict) or set(mapping) != expected:
            raise ValueError("映射应包含 enable、exit、takeover、stand、high、pause")
        masks = {name: key_mask(value) for name, value in mapping.items()}
        enable, exit_key = masks["enable"], masks["exit"]
        if any(masks[name] & enable for name in (*EVENTS, "exit")):
            raise ValueError("动作键和退出键需单独配置，使能键由程序叠加")
        if len({masks[name] for name in EVENTS}) != len(EVENTS):
            raise ValueError("四个动作需使用不同的按键组合")
        if any(masks[name] & exit_key == exit_key for name in EVENTS):
            raise ValueError("动作组合触发了退出键")
        variants = [enable, exit_key, enable | exit_key, *[enable | masks[name] for name in EVENTS]]
        if any(any(chord & shortcut == shortcut for shortcut in RESERVED) for chord in variants):
            raise ValueError("配置组合与宇树公版遥控快捷键重叠")
        return cls(enable, exit_key, {name: masks[name] for name in EVENTS})

    def chord(self, name):
        return f"{key_names(self.enable)}+{key_names(self.actions[name])}"

    def enabled(self, keys):
        return keys & self.enable == self.enable

    def exiting(self, keys):
        return keys & self.exit == self.exit

    def edge(self, previous, current):
        if not self.enabled(current):
            return None
        combination = current & ~self.enable
        pressed = current & ~previous
        return next((name for name, mask in self.actions.items()
                     if combination == mask and pressed & mask), None)


class Phase(StrEnum):
    WAITING = "等待接管"
    HOLD = "接管并进入通用站姿"
    TO_STAND = "进入参考站姿"
    STAND = "站姿保持"
    HIGH = "高位按键"
    WALL = "坐标按键"
    RETURN = "动作结束回站"
    PAUSING = "暂停并回站"
    PAUSED = "暂停保持站姿"
    PAUSED_HOLD = "暂停保持接管姿态"


def align_reference(reference, base):
    first = reference.rotations[0]
    world_shift = deploy.motion.align_heading(first, base) @ first.T
    return deploy.Reference(reference.joints, world_shift @ reference.rotations)


def return_reference(state, standing, steps=TRANSITION_STEPS):
    base = deploy.motion.rotation(state.quaternion)
    end = deploy.align_quats(standing.quaternion[None], base)[0]
    if np.dot(state.quaternion, end) < 0:
        end = -end
    phase = np.linspace(0.0, 1.0, steps + 1)[:, None]
    blend = phase**2 * (3 - 2 * phase)
    rate = 6 * phase * (1 - phase) / (steps * PERIOD)
    difference = standing.q - state.q
    joints = np.c_[state.q + blend * difference, rate * difference]
    quats = (1 - blend) * state.quaternion + blend * end
    quats /= np.linalg.norm(quats, axis=1)[:, None]
    return deploy.Reference(joints.astype(np.float32),
                            np.stack([deploy.motion.rotation(quat) for quat in quats]))


class MotionSequence:
    def __init__(self, standing, joints, high_path, wall_buttons=None):
        geometry = wall_buttons.geometry if wall_buttons is not None else Geometry(joints)
        self.balance = StandingControl(geometry, joints)
        self.wall_buttons = wall_buttons
        self.standing = standing
        base = deploy.motion.rotation(standing.quaternion)
        self.high = deploy.Reference.build("high", standing, base, joints.names,
                                           PERIOD, high_path)
        self.phase = Phase.WAITING
        self.takeover_at = None
        self.waist_position = None
        self.hold_ready = False
        self.stand_ready = False
        self.recent_joints = deque(maxlen=SETTLE_STEPS)
        self.reference = None
        self.frame = 0

    def begin(self, state):
        self.takeover_at = state.received
        self.waist_position = state.q[self.balance.waist].copy()
        self.change_reference(Phase.HOLD, return_reference(state, self.standing, ENTER_STAND_STEPS))

    def change_reference(self, phase, reference):
        self.phase, self.reference, self.frame = phase, reference, 0
        self.waist_blend = 1.0
        self.hold_ready = False
        self.stand_ready = False
        self.recent_joints.clear()
        if self.wall_buttons is not None:
            self.wall_buttons.listen(phase == Phase.STAND)

    def back_to_stand(self, state, phase):
        steps = ENTER_STAND_STEPS if phase == Phase.TO_STAND else TRANSITION_STEPS
        self.change_reference(phase, return_reference(state, self.standing, steps))

    def standing_phase(self, state, paused=False):
        phase = Phase.PAUSED if paused else Phase.STAND
        self.change_reference(phase, deploy.Reference.stationary(self.standing, deploy.motion.rotation(state.quaternion)))

    def settled(self, state, limits):
        joint_tolerance = STANDING_POSE_ERROR_RAD
        if limits is not None:
            joint_tolerance = min(joint_tolerance, limits.max_tracking_error_rad)
        gravity = deploy.motion.rotation(state.quaternion)[2]
        reference_gravity = self.reference.rotations[-1, 2]
        reference_q = self.reference.joints[-1, :len(state.q)]
        if (np.linalg.norm(state.gyro) > STANDING_SWING_SPEED_RAD_S
                or np.max(np.abs(state.dq[self.balance.waist]), initial=0.) > STANDING_SWING_SPEED_RAD_S
                or gravity @ reference_gravity < np.cos(STANDING_POSE_ERROR_RAD)
                or np.max(np.abs(state.q - reference_q)) > joint_tolerance):
            self.recent_joints.clear()
            return False
        self.recent_joints.append(state.q.copy())
        return (len(self.recent_joints) == self.recent_joints.maxlen
                and np.ptp(self.recent_joints, axis=0).max() <= STANDING_SWING_RAD)

    def standing_target(self, state, policy, limits):
        frame = min(self.frame, len(self.reference.joints) - 1)
        policy.observe(state)
        angles = self.reference.joints[frame, :len(state.q)]
        gain_scale = limits.gain_scale if limits is not None else 1.0
        return self.balance.target(state, angles, self.reference.rotations[frame], gain_scale,
                                   waist_damping=1.0 - self.waist_blend)

    def motor_targets(self, target, joints, limits):
        # 将已检查的腰部等效位置分为电机位置与前馈力矩，保持两者的合成力矩。
        waist = self.balance.waist
        effective = target[waist]
        start = self.reference.joints[0, waist]
        desired = start + self.waist_blend * (effective - start)
        step = limits.max_target_speed_rad_s * PERIOD
        kp = joints.kp[waist] * limits.gain_scale
        offset = np.minimum(joints.torque_limit[waist], limits.max_motor_torque_nm) / kp
        lower = np.maximum.reduce((joints.lower[waist], self.waist_position - step, effective - offset))
        upper = np.minimum.reduce((joints.upper[waist], self.waist_position + step, effective + offset))
        if np.any(lower > upper):
            raise RuntimeError("腰部电机位置与前馈力矩的允许范围无交集")
        self.waist_position = np.clip(desired, lower, upper)
        position = target.copy()
        position[waist] = self.waist_position
        feedforward = np.zeros_like(target)
        feedforward[waist] = kp * (effective - self.waist_position)
        return position, feedforward

    def enter_stand(self, state):
        if self.wall_buttons is not None:
            pose = self.wall_buttons.startup_stand(state)
            if pose is not None:
                self.standing = pose
        self.back_to_stand(state, Phase.TO_STAND)

    def pause(self, state):
        if self.phase == Phase.HOLD:
            pose = deploy.StandingPose(state.q.copy(), state.quaternion.copy())
            rotation = deploy.motion.rotation(state.quaternion)
            self.change_reference(Phase.PAUSED_HOLD, deploy.Reference.stationary(pose, rotation))
        elif self.phase == Phase.STAND:
            self.standing_phase(state, paused=True)
        elif self.phase in (Phase.HIGH, Phase.WALL, Phase.TO_STAND, Phase.RETURN):
            self.back_to_stand(state, Phase.PAUSING)
            return True
        return False

    def step(self, state, event, policy, limits=None):
        if self.phase == Phase.WAITING:
            raise RuntimeError("请先进入接管保持")
        fresh_pause = event == "pause" and self.pause(state)
        if self.phase in (Phase.HOLD, Phase.PAUSED_HOLD):
            progress = float(np.clip((state.received - self.takeover_at) / (TRANSITION_STEPS * PERIOD), 0., 1.))
            self.waist_blend = progress**2 * (3 - 2*progress)
            # 腰部交接完成后推进站姿参考，末帧才开始累计判稳样本。
            moving = self.frame < len(self.reference.joints) - 1
            if moving and progress >= 1.0:
                self.frame += 1
            ready = progress >= 1.0 and not moving and self.settled(state, limits)
            if ready and not self.hold_ready:
                print("接管已稳定，可点按站姿键", flush=True)
            self.hold_ready = ready
            if event == "stand" and ready:
                self.enter_stand(state)
            else:
                if event == "stand":
                    print("接管姿态仍在变化，请在稳定后重新点按站姿键", flush=True)
                return self.standing_target(state, policy, limits)
        if self.phase in (Phase.STAND, Phase.PAUSED):
            ready = self.settled(state, limits)
            if self.phase == Phase.STAND:
                if ready and not self.stand_ready:
                    print("站姿已稳定，可点按动作键", flush=True)
                self.stand_ready = ready
            if event == "stand" and (self.phase == Phase.PAUSED or self.wall_buttons is not None):
                if ready:
                    self.enter_stand(state)
                else:
                    print("当前姿态仍在变化，请在稳定后重新点按站姿键", flush=True)
            elif self.phase == Phase.STAND and event == "high":
                if not ready:
                    print("当前姿态仍在变化，请在站稳后重新触发", flush=True)
                elif self.wall_buttons is None:
                    self.change_reference(Phase.HIGH, align_reference(self.high, deploy.motion.rotation(state.quaternion)))
                else:
                    try:
                        reference = self.wall_buttons.begin(state, limits, standing=self.standing)
                    except ValueError as error:
                        print(f"保持站姿，{error}", flush=True)
                    else:
                        self.change_reference(Phase.WALL, reference)

        if self.phase not in (Phase.STAND, Phase.PAUSED) and self.frame == len(self.reference.joints):
            if self.phase in (Phase.HIGH, Phase.WALL):
                self.back_to_stand(state, Phase.RETURN)
            else:
                self.standing_phase(state, paused=self.phase == Phase.PAUSING)
        if fresh_pause:
            # 当前周期撤掉原动作的目标，随后只推进新生成的回站参考。
            policy.observe(state)
            return state.q.copy()
        if self.phase in (Phase.STAND, Phase.PAUSED):
            return self.standing_target(state, policy, limits)
        if self.phase in (Phase.HIGH, Phase.WALL):
            result = policy.target(state, self.reference, self.frame)
        else:
            result = self.standing_target(state, policy, limits)
        self.frame += 1
        return result


def execute_sequence(stream, policy, sequence, buttons, cancelled, limits=None, *, release_official=False):
    output = None
    last_send_at = None
    last = stream.get()
    previous_buttons = last.buttons
    deadline = monotonic()
    machine = last.machine
    commanded = last.q.copy()
    printed_phase = None
    real = limits is not None
    print(f"持续按住 {key_names(buttons.enable)}，依次点按并松开 "
          f"{key_names(buttons.actions['takeover'])}（接管）、"
          f"{key_names(buttons.actions['stand'])}（进入站姿）、"
          f"{key_names(buttons.actions['high'])}（站稳后触发）", flush=True)
    if not real and previous_buttons:
        print(f"启动时遥控键 {key_names(previous_buttons)}，请重新点按动作键", flush=True)

    def check_release_request():
        if cancelled.is_set():
            raise RuntimeError("现场接管已取消")
        deploy.check_robot(stream.get(), policy.joints, limits, machine,
                           enable=buttons.enable, exit_buttons=buttons.exit)

    try:
        while not cancelled.wait(max(0.0, deadline - monotonic())):
            last = stream.get(last.tick)
            keys = last.buttons
            event = buttons.edge(previous_buttons, keys)
            if not real and keys != previous_buttons:
                print(f"遥控 {key_names(keys)}", flush=True)
            previous_buttons = keys
            if buttons.exiting(keys):
                print(f"收到退出键 {key_names(buttons.exit)}", flush=True)
                break
            if sequence.phase != Phase.WAITING and not buttons.enabled(keys):
                print(f"已松开 {key_names(buttons.enable)}，结束本次交互", flush=True)
                break

            if sequence.phase != printed_phase:
                print(f"状态 {sequence.phase}", flush=True)
                printed_phase = sequence.phase
            if event == "high" and sequence.phase != Phase.STAND:
                if sequence.phase == Phase.WAITING:
                    hint = f"请先按 {buttons.chord('takeover')} 接管"
                elif sequence.phase in (Phase.HOLD, Phase.PAUSED, Phase.PAUSED_HOLD):
                    hint = f"请先按 {buttons.chord('stand')} 进入站姿"
                else:
                    hint = "请在站姿保持并站稳后重新点按动作键"
                print(f"收到 {buttons.chord('high')}，当前为{sequence.phase}，{hint}", flush=True)
            if sequence.phase == Phase.WAITING:
                if event != "takeover":
                    deadline = max(deadline + PERIOD, monotonic())
                    continue
                machine = last.machine
                if real:
                    try:
                        deploy.check_robot(last, policy.joints, limits, machine,
                                           enable=buttons.enable, exit_buttons=buttons.exit)
                        output = deploy.CommandOutput(
                            policy.joints, limits, machine,
                            authorize_release=check_release_request if release_official else None,
                        )
                    except RuntimeError as error:
                        print(f"接管未开始，{error}", flush=True)
                        deadline = monotonic() + PERIOD
                        continue
                    last = stream.get()
                    previous_buttons = last.buttons
                    deploy.check_robot(last, policy.joints, limits, machine,
                                       enable=buttons.enable, exit_buttons=buttons.exit)
                sequence.begin(last)
                commanded = last.q.copy()
                deadline = monotonic()
                event = None

            if real:
                deploy.check_robot(last, policy.joints, limits, machine,
                                   enable=buttons.enable, exit_buttons=buttons.exit)
            raw = sequence.step(last, event, policy, limits)
            if real:
                latest = stream.get()
                deploy.check_robot(latest, policy.joints, limits, machine,
                                   enable=buttons.enable, exit_buttons=buttons.exit)
                if buttons.edge(previous_buttons, latest.buttons) == "pause":
                    if sequence.pause(latest):
                        raw = latest.q.copy()
                    previous_buttons = latest.buttons
                arm = sequence.wall_buttons.arm if sequence.wall_buttons is not None else ()
                target = deploy.bounded_target(raw, commanded, latest, policy.joints, limits, brake_joints=arm)
                position, feedforward = sequence.motor_targets(target, policy.joints, limits)
                now = monotonic()
                latest_age = now - latest.received
                if latest_age > deploy.STATE_MAX_AGE:
                    raise RuntimeError(f"{sequence.phase}阶段，发送前状态已过期，"
                                       f"最新状态距今 {latest_age*1000:.1f} 毫秒（上限 {deploy.STATE_MAX_AGE*1000:.0f}）")
                if sequence.phase != Phase.WALL:
                    input_age = now - last.received
                    if input_age > deploy.STATE_MAX_AGE:
                        raise RuntimeError(f"{sequence.phase}阶段，发送前状态已过期，"
                                           f"推理输入距今 {input_age*1000:.1f} 毫秒（上限 {deploy.STATE_MAX_AGE*1000:.0f}）")
                    max_gap = PERIOD + deploy.STATE_MAX_AGE
                    if last_send_at is not None and now - last_send_at > max_gap:
                        raise RuntimeError(f"{sequence.phase}阶段，距上次发送 {(now-last_send_at)*1000:.1f} 毫秒，"
                                           f"上限 {max_gap*1000:.0f} 毫秒，"
                                           f"上次发送至本帧输入接收 {(last.received-last_send_at)*1000:.1f} 毫秒，"
                                           f"输入接收至发送检查 {input_age*1000:.1f} 毫秒")
                last_send_at = now
                output.send(position, feedforward=feedforward)
                commanded = target
                policy.record_applied(target)
            deadline += PERIOD
            finished = monotonic()
            if finished >= deadline:
                # 慢帧结束后重新计时，保持相邻控制更新之间有一个完整周期。
                deadline = finished + PERIOD
    finally:
        if output is not None:
            try:
                if last_send_at is not None:
                    deploy.send_exit_damping(output, last.q)
            finally:
                output.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=deploy.workspace_path, default=deploy.motion.MODEL_PATH,
                        help="十帧动作 ONNX 模型，默认使用 76000 轮")
    parser.add_argument("--interface", default="enP2p1s0")
    parser.add_argument("--buttons", required=True, type=deploy.workspace_path,
                        help="现场按键 JSON，字段 enable、exit、takeover、stand、high、pause")
    parser.add_argument("--stand-reference", type=deploy.workspace_path, default=STANDING_REFERENCE,
                        help="接管后的通用站姿，坐标模式按站姿键后使用选定示范的第 1 帧")
    parser.add_argument("--wall-buttons", action="store_true",
                        help="从标准输入接收每行一个 [x,y,z]，站稳后由原动作键触发")
    target_args = parser.add_mutually_exclusive_group()
    target_args.add_argument("--target", nargs=3, metavar=("X", "Y", "Z"), type=float,
                             help="首个键帽中心相对按站姿键时的骨盆坐标，前、左、上为正，单位米")
    target_args.add_argument("--z", metavar="Z", type=float,
                             help="只设置首个键帽高度，X=0.4562 米，Y=-0.0564 米")
    parser.add_argument("--execute", action="store_true", help="明确启用主动控制")
    parser.add_argument("--limits", type=deploy.workspace_path, help="主动控制限值 JSON")
    parser.add_argument("--release-official-control", action="store_true",
                        help="现场接管键触发时释放官方 ai 运控")
    args = parser.parse_args()
    if args.release_official_control and not args.execute:
        parser.error("释放官方运控需要启用主动控制")
    if args.execute and args.limits is None:
        parser.error("主动控制需要现场参数")
    cancelled = Event()
    signal.signal(signal.SIGTERM, lambda *_: cancelled.set())
    stream = lock = None
    try:
        buttons = Buttons.from_mapping(json.loads(args.buttons.read_text(encoding="utf-8")))
        joints = deploy.JointControl.load()
        limits = deploy.LiveLimits.load(args.limits) if args.execute else None
        reference = deploy.StandingPose.load(args.stand_reference, joints.names)
        if np.any((reference.q < joints.lower) | (reference.q > joints.upper)):
            raise ValueError("通用站姿的关节角超出软限位")
        wall_buttons = None
        if args.wall_buttons or args.target is not None or args.z is not None:
            from wall_button import TARGET_XY, WallButtons
            target = (*TARGET_XY, args.z) if args.z is not None else args.target
            wall_buttons = WallButtons(joints, target)
            wall_buttons.read_stdin()
        sequence = MotionSequence(reference, joints, deploy.HIGH_REFERENCE, wall_buttons)
        session = deploy.motion.load_inference(args.model)
        policy = deploy.MotionPolicy(session, joints)
        sample = np.zeros((deploy.motion.HISTORY_LENGTH, 93), dtype=np.float32)
        deploy.motion.infer(session, sample, np.zeros(640, dtype=np.float32))
        stand_source = (f"接管站姿 {args.stand_reference.name}，按站姿键后使用所选示范第 1 帧"
                        if wall_buttons is not None else f"站姿参考 {args.stand_reference.name}")
        print(f"十帧动作模型 {args.model.parent.name}/{args.model.name}（按键动作），双足支撑控制用于接管、换姿和保持，"
              f"{stand_source}", flush=True)
        if args.execute:
            lock = (deploy.HERE / ".motion_control.lock").open("a")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("主动控制待命" if args.execute else "只读遥控演练", flush=True)
        stream = deploy.StateStream(args.interface, joints)
        execute_sequence(stream, policy, sequence, buttons, cancelled, limits,
                         release_official=args.release_official_control)
        print("交互已退出", flush=True)
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
        print(f"运行结束：{error}", flush=True)
        return 1
    finally:
        if stream is not None:
            stream.close()
        if lock is not None:
            lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
