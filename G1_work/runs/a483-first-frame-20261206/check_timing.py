"""读取 G1 实际反馈，对目标和发送循环计时。发送端只记录时间。"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns
from unittest.mock import patch

import numpy as np

from standing_handover_fixed import a483, robot_runtime as runtime
from standing_handover_fixed.control import StandingReference
from standing_handover_fixed.process_observer import FEEDBACK_PRIORITY, ProcessObserver
from standing_handover_fixed.robot_standing import StandingPlan


class RecordingWriter:
    handle = 0

    def __init__(self):
        self.cycles = []

    def send(self, _frame):
        self.cycles.append(monotonic_ns())


class TimingTrial(a483.A483Trial):
    def __init__(self, package, reference, duration, check_delay):
        super().__init__(package, reference)
        self.duration_ns = round(duration * 1e9)
        self.alignment_ns = min(self.duration_ns // 3, 45_000_000_000)
        self.check_delay = check_delay

    def begin(self, plan, observer, enabled_ns):
        super().begin(plan, observer, enabled_ns)
        if self.check_delay:
            self.phase = a483.FEET_READY

    def update(self, state, base, gyro, now_ns, *, foot_separation=None):
        self.step += 1
        self.clip.frame = (self.step - 1) % len(self.clip.joints)
        metrics = self.metrics(state, base, gyro, foot_separation)
        if now_ns - self.enabled_ns < self.alignment_ns:
            metrics.update(self.placement_metrics(state[:, 0], base))
        return metrics

    def command(self, state, base, gyro, now_ns, *, infer):
        if self.check_delay and self.step in (49, 50):
            scheduled = self.enabled_ns + (self.step - 1) * round(self.package.dt * 1e9)
            # 第 49 帧按时提交，第 50 帧迟到但仍在前一目标有效期内。
            runtime.wait_until(scheduled + (5_000_000 if self.step == 49 else 21_000_000))
        if now_ns - self.enabled_ns >= self.alignment_ns:
            q, dq = state[:, :2].T
            self.plan.control.observe(q, dq, base, gyro)
            self.plan.control.target(self.clip, base, infer)
        return self.package.damping_frame(state)

    def completion(self, now_ns):
        if now_ns - self.enabled_ns >= self.duration_ns:
            return "只读时序试验结束"
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--limits", required=True, type=Path)
    parser.add_argument("--interface", required=True)
    parser.add_argument("--duration", type=float, default=150)
    parser.add_argument("--check-stationary-delay", action="store_true")
    args = parser.parse_args()
    package = a483.A483Package(a483.HERE / "assets/standing.npz", args.limits)
    package.load_model()
    trial = TimingTrial(package, a483.A483Reference(args.reference, package), args.duration, args.check_stationary_delay)
    writer = RecordingWriter()

    def dry_takeover(observer, _switcher, package, _log, _cleanup, **_options):
        reading, _, _ = observer.latest()
        state, base, _ = package.validate_state(reading)
        ref = StandingReference(state[:, 0].copy(), base.copy()) if trial.check_delay else trial.reference_for(base)
        plan = StandingPlan(package, package.damping_frame(state), state, base, reference=ref)
        now = monotonic_ns()
        return writer, plan, reading, now, now

    with TemporaryDirectory(prefix="a483-readonly-cycles-") as scratch, ProcessObserver(args.interface) as observer:
        if observer.feedback_priority() != FEEDBACK_PRIORITY:
            raise RuntimeError("独立反馈进程未获得实时优先级")
        folder = Path(scratch)
        error = None
        try:
            with (patch.object(runtime, "wait_for_remote_start", return_value=None),
                  patch.object(runtime, "start_takeover", side_effect=dry_takeover),
                  patch.object(runtime, "check_command_sources", return_value=None)):
                runtime.drive(observer, None, package, folder, alignment=trial, realtime=True,
                              allow_stationary_delay=trial.allow_stationary_delay if trial.check_delay else None)
        except RuntimeError as exc:
            error = exc

        with (folder / "driven_joints.jsonl").open() as stream:
            frames = [json.loads(line) for line in stream]
    if not frames or len(writer.cycles) < 2:
        raise RuntimeError("只读试验未产生足够的周期数据") from error
    submitted = [frame for frame in frames if frame["target_submit_ns"] is not None]
    accepted = [frame for frame in frames if frame["stationary_delay_accepted"]]
    result = dict(duration_s=args.duration, target_frames=len(frames), send_cycles=len(writer.cycles),
                  target_cycle_max_ms=max(frame["target_ready_ns"] - frame["scheduled_ns"] for frame in frames) / 1e6,
                  target_wake_max_ms=max(frame["wake_offset_ns"] for frame in frames) / 1e6,
                  feedback_age_max_ms=max(frame["time_ns"] - frame["received_ns"] for frame in frames) / 1e6,
                  send_gap_max_ms=float(np.diff(writer.cycles).max() / 1e6),
                  stationary_delay_frames=[frame["step"] for frame in accepted])
    if error is not None:
        worst = max(frames, key=lambda frame: frame["target_ready_ns"] - frame["scheduled_ns"])
        result.update(error=str(error), worst_frame=worst["step"],
                      worst_wake_ms=worst["wake_offset_ns"] / 1e6,
                      worst_pre_inference_ms=worst["state_processing_ns"] / 1e6,
                      worst_inference_ms=worst["model_inference_ns"] / 1e6,
                      worst_after_inference_ms=worst["target_processing_ns"] / 1e6,
                      worst_compute_cpu_ms=worst["cycle_cpu_ns"] / 1e6)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if error is not None:
        raise error
    if args.check_stationary_delay:
        assert [frame["step"] for frame in accepted] == [50]
    assert len(frames) == len(submitted) and len(frames) >= int(args.duration / package.dt) - 2


if __name__ == "__main__":
    main()
