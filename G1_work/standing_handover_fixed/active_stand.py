"""在吊架承托下摆姿，双脚着地后接入主动平衡。"""

import argparse
from pathlib import Path
from time import monotonic_ns, sleep
from types import SimpleNamespace

import numpy as np

from g1_kinematics import Geometry, StandingControl
from motion_deploy import JointControl
from mujoco import mju_mat2Quat

from . import robot_runtime as runtime
from .aligned_stand import ALIGN_NS, CONFIRM_TIMEOUT_NS, HOLD_NS, LEFT_ANKLE, standing_gains
from .control import StandingReference, smoothstep
from .geometry import rotation
from .observe_robot import HERE, NAMES, ModeQuery, Observer, motion_switcher, run_folder
from .process_observer import FEEDBACK_PRIORITY, ProcessObserver
from .remote_control import MODEL_BUTTONS, RemoteStart, RemoteStopped
from .robot_standing import StandingPackage, interpolate_command, limit_estimated_torque, status_is_locked
from .standing_sequence import FIXED_STAND_VERIFIED, StandingSequence


PLACEMENT = "吊架承托下摆姿"
HOLD_PLACEMENT = "保持实测站姿参考，等待双脚平贴地面"
BALANCE = "双足主动平衡，逐步卸力"
BALANCE_NS = 8_500_000_000
BLEND_NS = 300_000_000
LOCKED_WAIT_NS = 60_000_000_000
LOCKED_UNLOAD_NS = 30_000_000_000
LOCKED_POST_UNLOAD_NS = 5_500_000_000
LOCKED_BALANCE = "已接手主动平衡，保持吊架承托"
READY_TO_UNLOAD = "站姿已稳，确认双脚落点后按 R1 + A，随后用约 30 秒缓慢卸力"
KNEES = [NAMES.index(f"{side}_knee_joint") for side in ("left", "right")]


class ActiveStand(StandingSequence):
    def __init__(self, package, balance, placement):
        self.package = package
        self.balance = balance
        self.placement = placement
        self.full_weight = balance.weight
        self.target_step = 2.0 * package.dt

    def first_command(self, state, base, gyro):
        self.start_q = state[:, 0].copy()
        self.previous_target = state[:, 0].copy()
        self.frame = self.package.damping_frame(state)
        self.frame[:, 2:4] = standing_gains()
        ankle_margin = self.start_q[LEFT_ANKLE] - self.package.soft_limits[LEFT_ANKLE, 0]
        self.ankle_offset = 0.035 if ankle_margin < 0.035 else 0.0
        self.check_feedback(state)
        return self.placement_command(state, 0)

    def reference_for(self, base):
        measured_yaw = np.arctan2(base[1, 0], base[0, 0])
        target = self.placement.rotation
        target_yaw = np.arctan2(target[1, 0], target[0, 0])
        delta = measured_yaw - target_yaw
        yaw = np.array(((np.cos(delta), -np.sin(delta), 0), (np.sin(delta), np.cos(delta), 0), (0, 0, 1)))
        return StandingReference(self.placement.q, yaw @ target)

    def begin(self, plan, observer, enabled_ns):
        super().__init__(plan)
        self.observer = observer
        self.phase = PLACEMENT
        self.enabled_ns = enabled_ns
        self.hold_written_ns = None
        self.balance_ns = None
        self.confirm = RemoteStart(MODEL_BUTTONS)

    def update(self, state, base, gyro, now_ns, *, foot_separation=None):
        metrics = self.metrics(state, base, gyro, foot_separation)
        if self.phase == PLACEMENT and now_ns - self.enabled_ns >= ALIGN_NS:
            self.phase = HOLD_PLACEMENT
        if self.phase == HOLD_PLACEMENT:
            ready = (
                self.hold_written_ns is not None and now_ns - self.hold_written_ns >= HOLD_NS
                and metrics["joint_error_deg"] < np.rad2deg(0.15)
                and metrics["joint_speed_rad_s"] < 0.5 and metrics["tilt_error_deg"] < 10.0
            )
            if not ready:
                self.confirm.reset()
            elif runtime.read_remote_start(self.confirm, *self.observer.remote()[:2]):
                self.plan.reference = StandingReference(state[:, 0].copy(), base.copy())
                self.plan.anchor = (self.package.geometry.separation(state[:, 0], base)
                                    if foot_separation is None else foot_separation.copy())
                self.balance_ns = now_ns
                self.phase = BALANCE
        elif self.phase == BALANCE and self.foot_load_fraction(now_ns) == 1.0:
            duration = self._stable(metrics, (8.6, 0.5, 8.0, 0.3, 10.0), now_ns)
            if duration >= 3.0:
                self.result = {"continuous_standing_s": duration, **self.stable_peaks}
                self.phase = FIXED_STAND_VERIFIED
        metrics["estimated_foot_load_fraction"] = (
            None if self.balance_ns is None else self.foot_load_fraction(now_ns)
        )
        return metrics

    def placement_command(self, state, elapsed_ns):
        fraction = smoothstep(elapsed_ns / ALIGN_NS)
        target = self.start_q + fraction * (self.placement.q - self.start_q)
        target[LEFT_ANKLE] += self.ankle_offset * max(0.0, 1.0 - elapsed_ns / 700_000_000)
        frame = self.frame.copy()
        frame[:, 2:4] = standing_gains()
        return self.limit_command(frame, state, target)

    def foot_load_fraction(self, now_ns):
        elapsed = (now_ns - self.balance_ns) / 1e9
        return min(1.0, 0.06 + 0.36 * max(0.0, elapsed - 0.4))

    def command(self, state, base, gyro, now_ns, *, infer=None):
        if self.balance_ns is None:
            return self.placement_command(state, now_ns - self.enabled_ns)
        reference = self.plan.reference
        self.balance.weight = self.full_weight * self.foot_load_fraction(now_ns)
        target = self.balance_target(state, base, gyro, reference)
        frame = self.frame.copy()
        frame[:, 0] = target
        frame[:, 2] = self.package.kp
        frame[:, 3] = self.package.kd
        progress = smoothstep((now_ns - self.balance_ns) / BLEND_NS)
        frame = interpolate_command(self.frame, frame, progress)
        return self.limit_command(frame, state, frame[:, 0])

    def balance_target(self, state, base, gyro, reference):
        quat = np.empty(4)
        mju_mat2Quat(quat, base.ravel())
        measured = SimpleNamespace(quaternion=quat, q=state[:, 0], dq=state[:, 1], gyro=gyro)
        return self.balance.target(measured, reference.q, reference.rotation, 1.0)

    def limit_command(self, frame, state, target):
        package = self.package
        if not np.isfinite(target).all():
            raise RuntimeError("双足平衡目标包含非有限值")
        change = self.target_step
        lower = np.maximum(package.soft_limits[:, 0], self.previous_target - change)
        upper = np.minimum(package.soft_limits[:, 1], self.previous_target + change)
        if np.any(lower > upper):
            raise RuntimeError("双足平衡目标超出相邻帧允许范围")
        frame[:, 0] = np.clip(target, lower, upper)
        limit_estimated_torque(frame, state, package.torque_limits)
        package.validate_frame(frame, state)
        self.previous_target = frame[:, 0].copy()
        self.frame = frame.copy()
        return frame

    def check_feedback(self, state):
        lower, upper = self.package.soft_limits[LEFT_ANKLE]
        if not lower <= state[LEFT_ANKLE, 0] <= upper:
            raise RuntimeError("左踝俯仰实测角超出软限位")

    def frame_written(self, phase, now_ns):
        if phase == HOLD_PLACEMENT and self.hold_written_ns is None:
            self.hold_written_ns = now_ns

    def completion(self, now_ns):
        if self.balance_ns is not None and now_ns - self.balance_ns >= BALANCE_NS:
            return "双足主动站立试验到时"
        if self.balance_ns is None and self.hold_written_ns is not None and now_ns - self.hold_written_ns >= CONFIRM_TIMEOUT_NS:
            raise RuntimeError("等待现场确认双脚平贴地面到时")
        return None


class LockedActiveStand(ActiveStand):
    def __init__(self, package, balance):
        super().__init__(package, balance, None)

    def first_command(self, state, base, gyro):
        self.check_feedback(state)
        self.start_q = state[:, 0].copy()
        self.previous_target = self.start_q.copy()
        self.target_step = 2.0 * self.package.dt
        reference = self.reference_for(base)
        self.balance.weight = 0.0
        no_load = self.balance_target(state, base, gyro, reference)
        self.balance.weight = self.full_weight
        full_load = self.balance_target(state, base, gyro, reference)
        gain = self.package.kp[KNEES]
        support_torque = (full_load - no_load)[KNEES] * gain
        measured_support = state[KNEES, 2] - (no_load - self.start_q)[KNEES] * gain
        squared_norm = support_torque @ support_torque
        if not np.isfinite(squared_norm) or squared_norm < 1.0:
            raise RuntimeError("当前站姿的双膝力矩不足以估计足底承重")
        self.initial_load = float(np.clip(support_torque @ measured_support / squared_norm, 0.0, 1.0))
        frame = self.package.damping_frame(state)
        frame[:, 2:4] = np.column_stack((self.package.kp, self.package.kd))
        target = no_load + self.initial_load * (full_load - no_load)
        return self.limit_command(frame, state, target)

    def reference_for(self, base):
        return StandingReference(self.start_q, base.copy())

    def begin(self, plan, observer, enabled_ns):
        super().begin(plan, observer, enabled_ns)
        self.phase = LOCKED_BALANCE
        self.balance_ns = enabled_ns - BLEND_NS
        self.unload_ns = None
        self.previous_command_ns = enabled_ns

    def command(self, state, base, gyro, now_ns, *, infer=None):
        self.target_step = 2.0 * min(self.package.dt, (now_ns - self.previous_command_ns) / 1e9)
        self.previous_command_ns = now_ns
        return super().command(state, base, gyro, now_ns, infer=infer)

    def foot_load_fraction(self, now_ns):
        if self.unload_ns is None:
            return self.initial_load
        progress = smoothstep((now_ns - self.unload_ns) / LOCKED_UNLOAD_NS)
        return self.initial_load + (1.0 - self.initial_load) * progress

    def update(self, state, base, gyro, now_ns, *, foot_separation=None):
        metrics = self.metrics(state, base, gyro, foot_separation)
        limits = (8.6, 0.5, 8.0, 0.3, 10.0)
        if self.unload_ns is None:
            if self._stable(metrics, limits, now_ns) < 1.0:
                self.phase = LOCKED_BALANCE
                self.confirm.reset()
            else:
                self.phase = READY_TO_UNLOAD
                if runtime.read_remote_start(self.confirm, *self.observer.remote()[:2]):
                    self.unload_ns = now_ns
                    self.phase = BALANCE
                    self.stable_since = self.stable_peaks = None
        elif self.phase == BALANCE and now_ns - self.unload_ns >= LOCKED_UNLOAD_NS:
            duration = self._stable(metrics, limits, now_ns)
            if duration >= 3.0:
                self.result = {"continuous_standing_s": duration, **self.stable_peaks}
                self.phase = FIXED_STAND_VERIFIED
        metrics["estimated_foot_load_fraction"] = self.foot_load_fraction(now_ns)
        return metrics

    def completion(self, now_ns):
        if self.unload_ns is None and now_ns - self.enabled_ns >= LOCKED_WAIT_NS:
            raise RuntimeError("等待现场确认可卸力到时")
        if self.unload_ns is not None and now_ns - self.unload_ns >= LOCKED_UNLOAD_NS + LOCKED_POST_UNLOAD_NS:
            return "双足主动站立试验到时"
        return None


def locked_start(args, package, balance):
    with ProcessObserver(args.interface) as observer:
        query = ModeQuery()
        sleep(0.25)
        if not status_is_locked(query.read()):
            raise RuntimeError("需要先进入官方锁定站立模式")
        feedback, official, publishers = observer.latest()
        runtime.check_remote_stop(observer)
        runtime.check_feedback_source(feedback)
        _, state, base = package.validate_takeover_start(feedback, official, publishers)
        controller = LockedActiveStand(package, balance)
        started = monotonic_ns()
        controller.first_command(state, base, np.asarray(feedback.message.imu_state.gyroscope))
        if monotonic_ns() - started >= runtime.LOCKED_STAND_CYCLE_NS:
            raise RuntimeError("双足平衡首帧预检超过 30 毫秒")
        print(
            f"官方锁定站姿预检通过。骨盆倾角保护 {package.max_tilt_deg:g}°，"
            f"控制循环上限 {runtime.LOCKED_STAND_CYCLE_NS / 1e6:g} 毫秒，"
            f"估算双脚承重比例 {controller.initial_load:.0%}。",
            flush=True,
        )
        if not args.execute:
            return
        feedback_priority = observer.feedback_priority()
        if feedback_priority != FEEDBACK_PRIORITY:
            raise RuntimeError(f"本轮反馈线程需要实时优先级 {FEEDBACK_PRIORITY}，当前为 {feedback_priority}")
        print(
            f"实时优先级 反馈 {feedback_priority}，"
            f"发送 {runtime.LOCKED_SEND_PRIORITY}，计算 {runtime.LOCKED_TARGET_PRIORITY}。",
            flush=True,
        )
        folder = run_folder("locked-active-stand")
        print(folder, flush=True)
        print("接手后最多等待 60 秒。确认可卸力后用 30 秒慢慢卸力，35.5 秒到时前接回吊架承重。", flush=True)
        runtime.drive(observer, query.switcher, package, folder, alignment=controller,
                      official_query=query, first_frame_for=controller.first_command, immediate_standing=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", required=True)
    parser.add_argument("--bundle", type=Path, default=HERE / "assets/standing.npz")
    parser.add_argument("--placement", type=Path, default=HERE / "assets/measured_locked_placement.npz")
    parser.add_argument("--execute", action="store_true", help="预检后等待现场按键启动")
    parser.add_argument("--locked-start", action="store_true", help="从官方锁定站立接手并验证站立")
    args = parser.parse_args()

    package = StandingPackage(args.bundle, max_tilt_deg=15.0) if args.locked_start else StandingPackage(args.bundle)
    joints = JointControl.load()
    np.testing.assert_array_equal(joints.names, NAMES)
    np.testing.assert_allclose(joints.kp, package.kp)
    np.testing.assert_allclose(joints.kd, package.kd)
    balance = StandingControl(Geometry(joints), joints)
    if args.locked_start:
        try:
            locked_start(args, package, balance)
        except RemoteStopped:
            print("收到 B，发布端已停止", flush=True)
        return
    with np.load(args.placement, allow_pickle=False) as reference:
        np.testing.assert_array_equal(reference["joint_names"], NAMES)
        q = np.asarray(reference["joint_pos"], dtype=float)
        if q.shape != (len(NAMES),) or not np.all((package.soft_limits[:, 0] <= q) & (q <= package.soft_limits[:, 1])):
            raise ValueError("实测站姿参考的关节位置超出软限位")
        placement = StandingReference(q, rotation(reference["root_quat_w"]))
    standing = ActiveStand(package, balance, placement)
    observer = Observer(args.interface)
    switcher = motion_switcher()
    sleep(0.25)
    runtime.require_motion_released(switcher)
    command_since = monotonic_ns() - runtime.MAX_AGE_NS
    runtime.observe_takeover(observer, package, command_since, wait_for_settle=False)
    reading, state, base = runtime.takeover_feedback(observer, package, command_since)
    started = monotonic_ns()
    standing.first_command(state, base, np.asarray(reading.message.imu_state.gyroscope))
    elapsed = monotonic_ns() - started
    if elapsed >= round(package.dt * 1e9):
        raise RuntimeError("双足平衡预检计算超过一个控制周期")
    print(f"双足主动站立只读预检通过，目标计算 {elapsed / 1e6:.2f} 毫秒。", flush=True)
    if not args.execute:
        return

    folder = run_folder("active-stand")
    print(folder, flush=True)
    print("吊架承托、双脚离地时用 F1 + Y 开始摆姿。", flush=True)
    print("进入保持后，由现场缓慢降低，双脚平贴并轻微承重时按 R1 + A。", flush=True)
    print("主动平衡后用约 3 秒逐步卸力，吊架保持可接住，结束前接回承重。", flush=True)
    try:
        runtime.drive(observer, switcher, package, folder, alignment=standing,
                      first_frame_for=standing.first_command)
    except RemoteStopped:
        print("收到 B，发布端已停止", flush=True)


if __name__ == "__main__":
    main()
