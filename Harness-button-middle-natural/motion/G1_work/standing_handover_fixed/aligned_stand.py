"""在吊架承托下对齐 A076 首帧，现场二次确认后试验模型站立。"""

import argparse
from math import atan2, cos, pi, sin
from pathlib import Path
from time import sleep

import numpy as np

from . import robot_runtime as runtime
from .control import StandingReference
from .observe_robot import HERE, NAMES, ModeQuery, Observer, motion_switcher, run_folder
from .remote_control import MODEL_BUTTONS, RemoteStart, RemoteStopped
from .robot_standing import StandingPackage, limit_estimated_torque
from .standing_sequence import StandingSequence


ALIGN_NS = 4_000_000_000
HOLD_NS = 1_000_000_000
MODEL_NS = 5_000_000_000
CONFIRM_TIMEOUT_NS = 30_000_000_000
ALIGN = "对齐 A076 首帧"
HOLD = "保持 A076 首帧"
MODEL = "模型按 A076 首帧原地站立"
LEFT_ANKLE = NAMES.index("left_ankle_pitch_joint")


def standing_gains():
    legs = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
    leg_gains = dict(zip(legs, [(100, 2), (100, 2), (100, 2), (150, 4), (70, 2), (40, 2)]))
    return np.array([
        (200, 5) if name.startswith("waist_")
        else leg_gains.get(name.split("_", 1)[1].removesuffix("_joint"), (40, 2))
        for name in NAMES
    ])


class AlignedStand(StandingSequence):
    def __init__(self, package, path, *, align_only, check_pose_error=True):
        from .geometry import rotation

        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["joint_names"], NAMES)
            if int(data["training_iteration"]) != 75999 or int(data["frame_in_clip"]) != 0:
                raise ValueError("站姿文件应来自 76000 轮训练动作的首帧")
            self.clip = str(data["clip_id"].item())
            self.q = np.asarray(data["joint_pos"], dtype=float)
            quat = np.asarray(data["root_quat_w"], dtype=float)
        if (
            self.q.shape != (len(NAMES),)
            or not np.isfinite(self.q).all()
            or not np.all((self.q >= package.soft_limits[:, 0]) & (self.q <= package.soft_limits[:, 1]))
            or quat.shape != (4,)
            or not 0.95 < np.linalg.norm(quat) < 1.05
        ):
            raise ValueError("A076 首帧的关节角或骨盆姿态超出范围")
        self.base = rotation(quat)
        self.align_only = align_only
        self.check_pose_error = check_pose_error

    def reference_for(self, base):
        delta = atan2(base[1, 0], base[0, 0]) - atan2(self.base[1, 0], self.base[0, 0])
        heading = np.array([[cos(delta), -sin(delta), 0], [sin(delta), cos(delta), 0], [0, 0, 1]])
        return StandingReference(self.q, heading @ self.base)

    def begin(self, plan, observer, enabled_ns):
        super().__init__(plan)
        self.observer = observer
        self.phase = ALIGN
        self.enabled_ns = enabled_ns
        self.hold_written_ns = None
        self.model_written_ns = None
        self.confirm = RemoteStart(MODEL_BUTTONS)
        self.standing_frame = np.zeros_like(plan.original)
        self.standing_frame[:, 2:4] = standing_gains()
        self.standing_frame[:, 5] = plan.original[:, 5]

    def update(self, state, base, gyro, now_ns, *, foot_separation=None):
        metrics = self.metrics(state, base, gyro, foot_separation)
        metrics["joint_error_rad"] = error = float(np.abs(state[:, 0] - self.q).max())
        metrics["maximum_joint_speed_rad_s"] = float(np.abs(state[:, 1]).max())
        metrics["left_ankle_pitch_rad"] = float(state[LEFT_ANKLE, 0])
        if self.phase == ALIGN and now_ns - self.enabled_ns >= ALIGN_NS:
            self.phase = HOLD
        if self.phase == HOLD and not self.align_only:
            ready = (
                self.hold_written_ns is not None
                and now_ns - self.hold_written_ns >= HOLD_NS
                and (not self.check_pose_error or error < 0.15)
                and metrics["maximum_joint_speed_rad_s"] < 0.5
                and metrics["tilt_error_deg"] < 10
            )
            if not ready:
                self.confirm.reset()
            elif runtime.read_remote_start(self.confirm, *self.observer.remote()[:2]):
                self.phase = MODEL
        return metrics

    def command(self, state, base, gyro, now_ns, *, infer):
        if self.phase == MODEL:
            return self.plan.command(self.plan.handover_steps, state, base, gyro, infer=infer)
        frame = self.standing_frame.copy()
        ratio = min(1.0, (now_ns - self.enabled_ns) / ALIGN_NS)
        ratio = (1 - cos(pi * ratio)) / 2
        frame[:, 0] = self.plan.original[:, 0] + ratio * (self.q - self.plan.original[:, 0])
        self.plan._limit_position(frame)
        limit_estimated_torque(frame, state, self.plan.package.torque_limits)
        return frame

    def frame_written(self, phase, now_ns):
        if phase == HOLD and self.hold_written_ns is None:
            self.hold_written_ns = now_ns
        elif phase == MODEL and self.model_written_ns is None:
            self.model_written_ns = now_ns

    def check_feedback(self, state):
        lower, upper = self.plan.package.soft_limits[LEFT_ANKLE]
        if not lower <= state[LEFT_ANKLE, 0] <= upper:
            raise RuntimeError("左踝俯仰实测角超出软限位")

    def completion(self, now_ns):
        if self.model_written_ns is not None:
            if now_ns - self.model_written_ns >= MODEL_NS:
                return "固定参考闭环站立达到 5 秒"
        elif self.hold_written_ns is not None:
            held_ns = now_ns - self.hold_written_ns
            if self.align_only and held_ns >= HOLD_NS:
                return "A076 对齐后保持达到 1 秒"
            if held_ns >= CONFIRM_TIMEOUT_NS:
                raise RuntimeError("等待现场确认模型接手到时")
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", required=True)
    parser.add_argument("--reference", type=Path, default=HERE / "assets/standing_a076.npz")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--align-only", action="store_true")
    action.add_argument(
        "--measured-load", dest="load_confirmation", action="store_const", const="实测",
        help="现场实测双脚承重过半后，用 R1 + A 确认模型接手",
    )
    action.add_argument(
        "--visual-load-confirmation", dest="load_confirmation", action="store_const", const="目视",
        help="现场目视确认双脚承重过半后，用 R1 + A 确认模型接手",
    )
    parser.add_argument(
        "--ignore-handoff-pose-error", action="store_true",
        help="模型接手时只记录关节角误差，接手条件中省去 0.15 弧度检查",
    )
    parser.add_argument(
        "--release-on-start", action="store_true",
        help="吊架承托后用 F1 + Y 退出官方运控并开始对齐",
    )
    args = parser.parse_args()
    active = args.align_only or args.load_confirmation is not None
    if args.ignore_handoff_pose_error and args.load_confirmation is None:
        parser.error("忽略接手关节角误差需要指定承重确认方式")
    if args.release_on_start and not active:
        parser.error("遥控退出官方运控需要指定对齐或承重确认方式")

    package = StandingPackage(HERE / "assets/standing.npz")
    alignment = AlignedStand(
        package, args.reference, align_only=args.load_confirmation is None,
        check_pose_error=not args.ignore_handoff_pose_error,
    )
    package.load_model()
    observer = Observer(args.interface)
    query = ModeQuery() if args.release_on_start else None
    switcher = motion_switcher() if query is None else query.switcher
    sleep(0.25)
    if not active:
        code, mode = switcher.CheckMode()
        reading, _, publishers = observer.latest()
        runtime.check_feedback_source(reading)
        state, base, _ = package.validate_state(reading, require_enabled=False)
        print(
            f"只读核对　模式 {code} {mode}　参考 {alignment.clip}　"
            f"最大关节误差 {np.abs(alignment.reference_for(base).q - state[:, 0]).max():.3f} 弧度　"
            f"已观察指令来源 {len(publishers)}",
            flush=True,
        )
        return

    folder = run_folder("a076-alignment" if args.align_only else "a076-stand")
    print(folder, flush=True)
    if not runtime.shadow(
        observer, package, folder,
        query=query, released_switcher=switcher if query is None else None,
        reference_for=alignment.reference_for,
    ):
        raise SystemExit("A076 只读预检未通过")
    if args.load_confirmation is not None:
        with (folder / "events.jsonl").open("a") as events:
            runtime.line(
                events, event="load_confirmation_requested", method=args.load_confirmation,
                clip_id=alignment.clip, check_pose_error=alignment.check_pose_error,
            )
        print(
            f"对齐并保持至少 1 秒后，请在现场通过{args.load_confirmation}确认双脚承重过半，"
            "再按住 R1 + A 满半秒确认模型接手",
            flush=True,
        )
    try:
        runtime.drive(observer, switcher, package, folder, alignment=alignment, official_query=query)
    except RemoteStopped:
        print("收到 B，发布端已停止", flush=True)


if __name__ == "__main__":
    main()
