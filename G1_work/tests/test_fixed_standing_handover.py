import json
from contextlib import ExitStack
from filecmp import cmp
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from standing_handover_fixed import a483, robot_runtime as runtime, robot_standing as standing
from standing_handover_fixed.a483 import A483Package
from standing_handover_fixed.observe_robot import HERE, Reading
from standing_handover_fixed.remote_control import STOP_BUTTON


class OfflineObserver:
    def __init__(self, q, quaternion, mode):
        self.now = 10_000_000_000
        self.q, self.quaternion = q, quaternion
        self.machine, self.position_mode = map(int, mode)
        self.feedback_handle = 7
        self.enable_at = None
        self.moving_until = 0
        self.moving_speed = 0.0
        self.publishers = {}
        self.reading = None

    def wait_until(self, deadline):
        self.now = max(self.now, deadline)

    def latest(self):
        received_ns = self.now // runtime.DRIVE_NS * runtime.DRIVE_NS
        if self.reading is None or self.reading.received_ns != received_ns:
            enabled = int(self.enable_at is not None and received_ns >= self.enable_at)
            speed = self.moving_speed if received_ns < self.moving_until else 0.0
            motors = [
                SimpleNamespace(q=q, dq=speed, tau_est=0.0, mode=enabled)
                for q in self.q
            ] + [SimpleNamespace(mode=0) for _ in range(6)]
            message = SimpleNamespace(
                tick=received_ns // runtime.DRIVE_NS,
                mode_machine=self.machine,
                mode_pr=self.position_mode,
                motor_state=motors,
                imu_state=SimpleNamespace(
                    quaternion=self.quaternion, gyroscope=[0.0, 0.0, 0.0]
                ),
            )
            self.reading = Reading(received_ns, self.feedback_handle, message)
        return self.reading, None, self.publishers.copy()

    def remote(self):
        return self.now, 0, 0

    def gaps_since(self, _):
        return []

    def reset_gap_measurement(self):
        pass

    def gap_measurement(self):
        return 0, []


class FixedStandingHandoverTest(unittest.TestCase):
    def test_suspended_start_requires_a_fresh_new_press_and_lift_still_requires_hold(self):
        start = runtime.RemoteStart(hold_ns=0)
        now = self.observer.now
        self.assertFalse(runtime.read_remote_start(start, now, start.buttons))
        self.assertFalse(runtime.read_remote_start(start, now, 0))
        self.assertFalse(runtime.read_remote_start(start, now - runtime.MAX_AGE_NS - 1, start.buttons))
        self.assertFalse(runtime.read_remote_start(start, now, start.buttons))
        self.assertFalse(runtime.read_remote_start(start, now, 0))
        self.assertTrue(runtime.read_remote_start(start, now, start.buttons))
        self.assertFalse(runtime.read_remote_start(start, now, start.buttons))

        lift = a483.remote_pair("上")
        self.assertFalse(lift.update(now, 0))
        self.assertFalse(lift.update(now, lift.buttons))
        self.assertFalse(lift.update(now + 499_000_000, lift.buttons))
        self.assertTrue(lift.update(now + 500_000_000, lift.buttons))

    def test_suspended_release_accepts_motion_and_waits_for_official_writer_to_stop(self):
        self.observer.enable_at = self.observer.now
        self.observer.moving_speed = 0.2
        self.observer.moving_until = self.observer.now + runtime.COMMAND_QUIET_NS
        reading, _, _ = self.observer.latest()
        state, _, _ = self.package.validate_state(reading)
        frame = self.package.damping_frame(state)
        motors = [SimpleNamespace(**dict(zip(standing.COMMAND_FIELDS, row)))
                  for row in np.vstack([frame, self.package.captured_extension])]
        command = Reading(self.observer.now, 15, SimpleNamespace(
            mode_machine=self.observer.machine, mode_pr=self.observer.position_mode, motor_cmd=motors))
        query = SimpleNamespace(read=Mock(return_value={
            "mode_code": 0, "mode": {"name": "ai"}, "fsm_code": 0, "fsm": 4}), switcher=self.switcher)
        self.switcher.ReleaseMode.return_value = (0, None)
        with patch.object(self.observer, "latest", return_value=(
                reading, command, {command.handle: command.received_ns})):
            with self.assertRaises(standing.StandingMotionError):
                runtime.release_for_takeover(self.observer, query, self.package, Mock())
            self.switcher.ReleaseMode.assert_not_called()
            before = runtime.release_for_takeover(self.observer, query, self.package, Mock(),
                                                  require_stationary=False)
        self.assertIs(before, reading)
        self.switcher.ReleaseMode.assert_called_once_with()
        self.assertGreater(self.observer.now - command.received_ns, runtime.MAX_AGE_NS)
        self.writer_factory.assert_not_called()

    def test_repeat_requires_new_press_after_stable_return(self):
        q = np.zeros(len(a483.NAMES))
        base = np.eye(3)
        state = np.zeros((len(q), 4))
        feet = np.zeros(3)
        clip = SimpleNamespace(joints=np.zeros((2, 2 * len(q))),
                               orientations=np.stack([base, base]), heading_for=lambda _: base,
                               q=q, rotation=base)
        package = SimpleNamespace(dt=.02, motor=SimpleNamespace())
        plan = SimpleNamespace(reference=a483.StandingReference(q, base), original=np.zeros((len(q), 6)))
        clock = SimpleNamespace(now=0, buttons=0)
        observer = SimpleNamespace(remote=lambda: (clock.now, clock.buttons, False))
        trial = a483.A483Trial(package, clip, repeat=True)
        trial.begin(plan, observer, 0)
        trial.phase = a483.WAIT_SLACK
        plan.anchor = feet.copy()
        play = a483.remote_pair("X").buttons
        slack = a483.remote_pair("Y").buttons

        def tick(ms, buttons=0, foot_separation=feet):
            clock.now = ms * 1_000_000
            clock.buttons = buttons
            trial.update(state, base, feet, clock.now, foot_separation=foot_separation)
            if trial.phase == a483.PLAY:
                trial.target_written(trial.phase, trial.step, clock.now)

        with patch.object(runtime, "monotonic_ns", lambda: clock.now):
            tick(0)
            tick(20, slack)
            tick(520, slack)
            tick(540)
            tick(3540)
            tick(3560, play)
            tick(4060, play)
            tick(4080, play)
            tick(4100, play)
            tick(7100, play)
            tick(7700, play)
            self.assertEqual(trial.phase, a483.FIXED_STAND_VERIFIED)
            self.assertEqual(trial.result["action_number"], 1)

            # 站姿偏移会重新开始累计站稳时间。
            tick(7720, foot_separation=np.array([.02, 0, 0]))
            tick(7740, play)
            tick(8240, play)
            self.assertEqual(trial.action_number, 1)
            tick(10740)
            tick(10760, play)
            tick(11260, play)
            self.assertEqual(trial.phase, a483.PLAY)
            self.assertEqual(trial.sent_times, [11_260_000_000])
            tick(11280)
            tick(11300)
            tick(14300)
            self.assertEqual(trial.result["action_number"], 2)
            self.assertEqual(trial.result["a483_frames_sent"], 2)

    def test_staged_play_arm_damping_only_reduces_during_press_window(self):
        config = HERE.parents[1] / "checkpoint_test/configs/live_limits.a483.json"
        package = A483Package(HERE / "assets/standing.npz", config)
        n = len(a483.NAMES)
        q = self.q.copy()
        base = np.eye(3)
        state = np.column_stack((q, np.zeros((n, 2)), np.ones(n)))
        clip = SimpleNamespace(
            joints=np.zeros((260, 2 * n)),
            orientations=np.repeat(base[None], 260, axis=0),
            heading_for=lambda _: base,
            q=q,
            rotation=base,
            goal=lambda _frames, _base: np.zeros(package.layout["actor_goal_dim"], dtype=np.float32),
            play_arm_damping=(0.5, 0.5, 215, 25),
        )
        clip.joints[:, :n] = q
        plan = standing.StandingPlan(
            package, package.damping_frame(state), state, base,
            reference=a483.StandingReference(q, base),
        )
        observer = SimpleNamespace(remote=lambda: (0, 0, 0))
        trial = a483.A483Trial(package, clip)
        trial.begin(plan, observer, 0)
        trial.handover_ns = 0
        sp = a483.RIGHT_SHOULDER_PITCH
        el = a483.RIGHT_ELBOW
        full_sp_kd = package.motor.kd[sp]
        full_el_kd = package.motor.kd[el]
        reduced_sp_kd = full_sp_kd - (package.motor.arm_damping["right_shoulder_pitch_joint"] - 0.5)
        reduced_el_kd = full_el_kd - (package.motor.arm_damping["right_elbow_joint"] - 0.5)
        zero_infer = lambda _h, _g: np.zeros(n, dtype=np.float32)

        trial.phase = a483.READY
        ready_frame = trial.command(state, base, np.zeros(3), 0, infer=zero_infer)
        self.assertAlmostEqual(ready_frame[sp, 3], full_sp_kd)
        self.assertAlmostEqual(ready_frame[el, 3], full_el_kd)

        trial.phase = a483.PLAY
        trial.step = 0
        start_frame = trial.command(state, base, np.zeros(3), 0, infer=zero_infer)
        self.assertAlmostEqual(start_frame[sp, 3], full_sp_kd)

        trial.step = 178
        press_frame = trial.command(state, base, np.zeros(3), 0, infer=zero_infer)
        self.assertAlmostEqual(press_frame[sp, 3], reduced_sp_kd)
        self.assertAlmostEqual(press_frame[el, 3], reduced_el_kd)

        trial.step = 240
        retract_frame = trial.command(state, base, np.zeros(3), 0, infer=zero_infer)
        self.assertAlmostEqual(retract_frame[sp, 3], full_sp_kd)
        self.assertAlmostEqual(retract_frame[el, 3], full_el_kd)

        trial.phase = a483.END_HOLD
        hold_frame = trial.command(state, base, np.zeros(3), 0, infer=zero_infer)
        self.assertAlmostEqual(hold_frame[sp, 3], full_sp_kd)

        # 未配置 play_arm_damping 时（如原 A483），全程保持原阻尼不变。
        clip.play_arm_damping = None
        trial.phase = a483.PLAY
        trial.step = 178
        default_frame = trial.command(state, base, np.zeros(3), 0, infer=zero_infer)
        self.assertAlmostEqual(default_frame[sp, 3], full_sp_kd)
        self.assertAlmostEqual(default_frame[el, 3], full_el_kd)

    @classmethod
    def setUpClass(cls):
        from onnx.reference import ReferenceEvaluator

        bundle = HERE / "assets/standing.npz"
        checkpoint = (
            HERE.parents[1] / "checkpoint_test/motion-10frames-round-076000/policy_motion.onnx"
        )
        if not cmp(standing.DEFAULT_MODEL, checkpoint, shallow=False):
            raise AssertionError("固定站立部署模型和 76000 轮模型的文件内容有差异")
        cls.package = standing.StandingPackage(bundle)
        cls.package.session = ReferenceEvaluator(str(checkpoint))
        with np.load(bundle, allow_pickle=False) as data:
            cls.q = data["captured_q"]
            cls.quaternion = data["captured_quat"]

    def setUp(self):
        self.observer = OfflineObserver(self.q, self.quaternion, self.package.captured_mode)
        self.using = self.enterContext(ExitStack())
        self.folder = Path(self.using.enter_context(TemporaryDirectory()))
        self.switcher = Mock(spec=["CheckMode", "ReleaseMode"])
        self.switcher.CheckMode.return_value = (0, {"name": ""})
        self.writer = Mock(handle=99, spec=["handle", "send", "close"])
        self.writer_factory = self.using.enter_context(
            patch.object(runtime, "MotorWriter", return_value=self.writer)
        )
        self.worker_start = Mock()
        self.real_thread = runtime.Thread
        self.using.enter_context(patch.object(runtime, "Thread", side_effect=self.make_thread))
        self.using.enter_context(patch.object(runtime, "wait_for_remote_start"))
        self.using.enter_context(patch.object(runtime, "monotonic_ns", lambda: self.observer.now))
        self.using.enter_context(patch.object(standing, "monotonic_ns", lambda: self.observer.now))
        self.using.enter_context(patch.object(runtime, "wait_until", self.observer.wait_until))
        self.using.enter_context(patch.object(runtime, "SHADOW_WARMUP_STEPS", 2))
        self.using.enter_context(patch.object(runtime, "SHADOW_SECONDS", 0.06))
        self.using.enter_context(patch("builtins.print"))

    def make_thread(self, **kwargs):
        if kwargs.get("daemon"):
            return Mock(start=self.worker_start)
        return self.real_thread(**kwargs)

    def preflight(self):
        with patch.object(self.package, "infer", wraps=self.package.infer) as infer:
            self.assertTrue(
                runtime.shadow(
                    self.observer, self.package, self.folder, released_switcher=self.switcher
                )
            )
            self.assertGreater(infer.call_count, 2)
        self.writer_factory.assert_not_called()
        report = json.loads((self.folder / "shadow.json").read_text())
        self.assertEqual(report["first_command_delta"], 0.0)

    def events(self):
        return [
            json.loads(row) for row in (self.folder / "events.jsonl").read_text().splitlines()
        ]

    def failed_drive(self, detail, stage):
        with self.assertRaisesRegex((RuntimeError, OSError), detail):
            runtime.drive(self.observer, self.switcher, self.package, self.folder)
        self.worker_start.assert_not_called()
        records = self.events()
        failures = [row for row in records if row["event"] == "takeover_failed"]
        self.assertEqual([item["stage"] for item in failures], [stage])
        return records

    def test_initial_mode_query_timeout_leaves_writer_uncreated(self):
        self.preflight()
        self.switcher.CheckMode.return_value = (3104, None)
        records = self.failed_drive("3104", "mode_before_observation")
        self.writer_factory.assert_not_called()
        self.assertNotIn("first_motor_frame_attempt", [row["event"] for row in records])

    def test_remote_start_settles_after_release_before_first_frame(self):
        query = SimpleNamespace(
            read=Mock(return_value={"mode_code": 0, "mode": {"name": "ai"}, "fsm_code": 0, "fsm": 4}),
            switcher=self.switcher,
        )
        command = SimpleNamespace(handle=15)
        latest = self.observer.latest
        self.observer.publishers[command.handle] = self.observer.now

        def with_official_command():
            reading, _, publishers = latest()
            return reading, command, publishers

        def release():
            runtime.wait_for_remote_start.assert_called_once_with(self.observer, self.folder, suspended_takeover=False)
            self.writer_factory.assert_not_called()
            self.observer.moving_until = self.observer.now + 240_000_000
            self.observer.moving_speed = 0.2
            return 0, None

        self.switcher.ReleaseMode.side_effect = release
        self.writer.send.side_effect = OSError("测试首帧")
        with (
            patch.object(self.observer, "latest", side_effect=with_official_command),
            patch.object(self.package, "validate_takeover_start") as validate,
            self.assertRaisesRegex(OSError, "测试首帧"),
        ):
            runtime.drive(self.observer, self.switcher, self.package, self.folder, official_query=query)
        validate.assert_called_once()
        self.switcher.ReleaseMode.assert_called_once_with()
        events = self.events()
        released = next(row for row in events if row["event"] == "release_result")
        first = next(row for row in events if row["event"] == "first_motor_frame_attempt")
        self.assertLess(released["time_ns"], first["time_ns"])
        self.assertGreaterEqual(first["time_ns"], self.observer.moving_until + runtime.COMMAND_QUIET_NS)

    def test_remote_start_keeps_official_mode_without_locked_standing(self):
        query = SimpleNamespace(
            read=Mock(return_value={"mode_code": 0, "mode": {"name": "ai"}, "fsm_code": 0, "fsm": 1}),
            switcher=self.switcher,
        )
        with self.assertRaisesRegex(RuntimeError, "退出前需要确认官方锁定站立"):
            runtime.drive(self.observer, self.switcher, self.package, self.folder, official_query=query)
        self.switcher.ReleaseMode.assert_not_called()
        self.writer_factory.assert_not_called()

    def test_immediate_standing_validates_fresh_feedback_without_one_second_wait(self):
        before_release, _, _ = self.observer.latest()
        self.observer.now += 350_000_000
        confirm_ns = self.observer.now

        def mode_query():
            self.observer.now += 2 * runtime.DRIVE_NS
            return 0, {"name": ""}

        self.switcher.CheckMode.side_effect = mode_query
        self.writer.send.side_effect = OSError("测试首帧")
        log = Mock()
        with self.assertRaisesRegex(OSError, "测试首帧"):
            runtime.start_takeover(
                self.observer, self.switcher, self.package, log, self.using,
                prepared_writer=self.writer, release_feedback=before_release,
            )
        self.writer_factory.assert_not_called()
        self.writer.send.assert_called_once()
        self.assertLess(self.observer.now - confirm_ns, 20_000_000)
        self.assertEqual(self.switcher.CheckMode.call_count, 2)

    def test_suspended_takeover_writes_damping_while_feedback_shows_motion(self):
        before_release, _, _ = self.observer.latest()
        self.observer.moving_speed = 0.2
        self.observer.moving_until = self.observer.now + 5_000_000_000
        self.observer.now += 2 * runtime.MAX_AGE_NS

        def mode_query():
            self.observer.now += 2 * runtime.DRIVE_NS
            return 0, {"name": ""}

        def enable_after_write(_):
            if self.observer.enable_at is None:
                self.observer.enable_at = self.observer.now + 3 * runtime.DRIVE_NS
            self.observer.publishers[self.writer.handle] = self.observer.now

        self.switcher.CheckMode.side_effect = mode_query
        self.writer.send.side_effect = enable_after_write
        _, _, reading, _, enabled_ns = runtime.start_takeover(
            self.observer, self.switcher, self.package, Mock(), self.using,
            release_feedback=before_release, suspended_takeover=True,
        )
        self.assertLess(enabled_ns - before_release.received_ns, runtime.COMMAND_QUIET_NS)
        self.assertAlmostEqual(reading.message.motor_state[0].dq, 0.2)
        for call in self.writer.send.call_args_list:
            self.assert_damping_frame(call.args[0])

    def test_suspended_takeover_rejects_excess_speed_before_opening_writer(self):
        before_release, _, _ = self.observer.latest()
        self.observer.now += 2 * runtime.MAX_AGE_NS
        self.observer.moving_speed = 3.1
        self.observer.moving_until = self.observer.now + runtime.COMMAND_QUIET_NS
        with self.assertRaisesRegex(standing.StandingRangeError, "速度"):
            runtime.start_takeover(
                self.observer, self.switcher, self.package, Mock(), self.using,
                release_feedback=before_release, suspended_takeover=True,
            )
        self.writer_factory.assert_not_called()

    def test_a483_speed_limit_matches_simulation_and_feedback(self):
        config = HERE.parents[1] / "checkpoint_test/configs/live_limits.a483.json"
        package = A483Package(HERE / "assets/standing.npz", config)
        self.observer.enable_at = self.observer.now
        self.observer.moving_until = self.observer.now + runtime.COMMAND_QUIET_NS
        self.observer.moving_speed = -5.0
        reading, _, _ = self.observer.latest()
        state, base, _ = package.validate_state(reading)
        self.assertIsNone(package.motor.check_feedback(*state[:, :3].T, base[2, 2]))

        self.observer.now += runtime.DRIVE_NS
        self.observer.moving_speed = 5.01
        reading, _, _ = self.observer.latest()
        with self.assertRaisesRegex(standing.StandingRangeError, "left_knee_joint.*绝对值上限 5"):
            package.validate_state(reading)
        self.assertIn("5 弧度/秒", package.motor.check_feedback(state[:, 0], np.full(len(self.q), 5.01),
                                                            state[:, 2], base[2, 2]))

    def test_remote_b_closes_motor_publisher_after_takeover(self):
        def enable_after_write(_):
            if self.observer.enable_at is None:
                self.observer.enable_at = self.observer.now + 2 * runtime.DRIVE_NS
            self.observer.publishers[self.writer.handle] = self.observer.now

        def remote():
            now = self.observer.now
            if self.observer.enable_at is not None and now >= self.observer.enable_at + runtime.DRIVE_NS:
                return now, STOP_BUTTON, now
            return now, 0, 0

        self.writer.send.side_effect = enable_after_write
        with patch.object(self.observer, "remote", side_effect=remote), self.assertRaises(runtime.RemoteStopped):
            runtime.drive(self.observer, self.switcher, self.package, self.folder)
        events = [e["event"] for e in self.events()]
        self.assertIn("takeover_feedback_enabled", events)
        self.assertEqual(events[-1], "publisher_closed")
        self.writer.close.assert_called_once()

    def test_locked_target_cycle_leaves_room_for_full_compute_and_fresh_send(self):
        scheduled_ns = 0
        ready_ns = 5_905_000
        next_compute_ns = 28_266_000
        period_ns = 20_000_000
        old_ready_ns = scheduled_ns + period_ns + next_compute_ns
        self.assertGreater(old_ready_ns - ready_ns, runtime.MAX_AGE_NS)
        next_start_ns = runtime.next_locked_target_cycle(scheduled_ns, ready_ns, period_ns)
        next_ready_ns = next_start_ns + next_compute_ns
        self.assertGreaterEqual(next_start_ns, ready_ns)
        self.assertLess(next_ready_ns - ready_ns, runtime.MAX_AGE_NS)
        worst_next_ready_ns = next_start_ns + runtime.LOCKED_STAND_CYCLE_NS
        self.assertLessEqual(worst_next_ready_ns + 2 * runtime.DRIVE_NS - ready_ns,
                             runtime.MAX_AGE_NS)

    def test_timing_guard_reports_old_target_and_send_gap_separately(self):
        log = Mock()
        now = 80_000_000
        with self.assertRaisesRegex(RuntimeError, "控制目标超过 40 毫秒"):
            runtime.validate_send_timing(log, now, now, 39_000_000, 78_000_000)
        self.assertTrue(log.event.call_args.kwargs["target_overdue"])
        self.assertFalse(log.event.call_args.kwargs["send_overdue"])
        with self.assertRaisesRegex(RuntimeError, "电机发送超过 40 毫秒"):
            runtime.validate_send_timing(log, now, now, 79_000_000, 38_000_000)
        self.assertFalse(log.event.call_args.kwargs["target_overdue"])
        self.assertTrue(log.event.call_args.kwargs["send_overdue"])

    def test_settle_timeout_leaves_motor_writer_uncreated(self):
        self.observer.moving_speed = 0.2
        self.observer.moving_until = self.observer.now + 5_000_000_000
        with self.assertRaisesRegex(RuntimeError, "等待连续 1 秒静止到时"):
            runtime.start_takeover(
                self.observer, self.switcher, self.package, Mock(), ExitStack(), wait_for_settle=True
            )
        self.writer_factory.assert_not_called()

    def test_excessive_joint_speed_during_settling_stops_immediately(self):
        start = self.observer.now
        self.observer.moving_speed = 3.1
        self.observer.moving_until = start + 240_000_000
        with self.assertRaises(standing.StandingRangeError):
            runtime.start_takeover(
                self.observer, self.switcher, self.package, Mock(), ExitStack(), wait_for_settle=True
            )
        self.assertEqual(self.observer.now, start)
        self.writer_factory.assert_not_called()

    def test_final_mode_query_timeout_closes_writer_without_sending(self):
        self.preflight()
        self.switcher.CheckMode.side_effect = [(0, {"name": ""}), (3104, None)]
        self.failed_drive("3104", "mode_before_first_frame")
        self.assertEqual(self.writer.mock_calls, [call.close()])

    def test_publisher_change_during_final_query_is_rejected_even_after_silence(self):
        self.preflight()
        self.switcher.CheckMode.reset_mock()

        def query():
            if self.switcher.CheckMode.call_count == 1:
                return 0, {"name": ""}
            self.observer.publishers[81] = self.observer.now
            self.observer.wait_until(self.observer.now + 2_000_000)
            self.observer.publishers[82] = self.observer.now
            self.observer.wait_until(self.observer.now + runtime.MAX_AGE_NS + 2_000_000)
            return 0, {"name": ""}

        self.switcher.CheckMode.side_effect = query
        self.failed_drive(r"发布者 \[81, 82\]", "validate_first_frame")
        self.assertEqual(self.writer.mock_calls, [call.close()])

    def test_feedback_publisher_change_is_rejected(self):
        self.preflight()

        def writer_with_changed_feedback_source(_):
            self.observer.feedback_handle = 8
            self.observer.wait_until(self.observer.now + runtime.DRIVE_NS)
            return self.writer

        self.writer_factory.side_effect = writer_with_changed_feedback_source
        self.failed_drive("关节反馈发布者从 7 变为 8", "validate_first_frame")
        self.assertEqual(self.writer.mock_calls, [call.close()])

    def test_first_write_failure_closes_writer_after_one_attempt(self):
        self.preflight()
        self.writer.send.side_effect = OSError("本地注入首帧写入失败")
        records = self.failed_drive("写入失败", "first_frame_write")
        events = [row["event"] for row in records]
        self.assertEqual(events.count("first_motor_frame_attempt"), 1)
        self.assertNotIn("first_motor_frame", events)
        self.assertEqual(events[-1], "publisher_closed")
        self.writer.send.assert_called_once()
        self.writer.close.assert_called_once()
        self.assert_damping_frame(self.writer.send.call_args.args[0])

    def test_staged_standing_sends_checked_position_frame_first(self):
        self.writer.send.side_effect = OSError("测试首帧")

        def placement_frame(state, base, gyro):
            frame = self.package.damping_frame(state)
            frame[:, 2:4] = np.column_stack((self.package.kp, self.package.kd))
            return frame

        with self.assertRaisesRegex(OSError, "测试首帧"):
            runtime.drive(self.observer, self.switcher, self.package, self.folder,
                          first_frame_for=placement_frame)
        requested = self.writer.send.call_args.args[0]
        np.testing.assert_array_equal(requested[:, 2], self.package.kp)
        np.testing.assert_array_equal(requested[:, 3], self.package.kd)
        self.writer.send.assert_called_once()
        self.writer.close.assert_called_once()

    def test_no_enabled_feedback_keeps_damping_until_timeout(self):
        self.preflight()
        records = self.failed_drive("40 毫秒内未收到", "confirm_enabled_feedback")
        first = next(row for row in records if row["event"] == "first_motor_frame")
        self.assertEqual(self.observer.now - first["time_ns"], runtime.MAX_AGE_NS)
        self.assertEqual(self.writer.send.call_count, runtime.MAX_AGE_NS // runtime.DRIVE_NS)
        for recorded in self.writer.send.call_args_list:
            self.assert_damping_frame(recorded.args[0])
        self.writer.close.assert_called_once()

    def test_damping_precedes_enabled_feedback(self):
        self.preflight()

        def enable_after_first_write(_):
            if self.observer.enable_at is None:
                self.observer.enable_at = self.observer.now + 3 * runtime.DRIVE_NS
            self.observer.publishers[self.writer.handle] = self.observer.now

        self.writer.send.side_effect = enable_after_first_write
        with (
            (self.folder / "events.jsonl").open("a") as events,
            runtime.DriveLog(self.folder, events, None) as log,
            ExitStack() as cleanup,
        ):
            _, plan, feedback, _, enabled_ns = runtime.start_takeover(
                self.observer, self.switcher, self.package, log, cleanup
            )
        records = self.events()
        first = next(row for row in records if row["event"] == "first_motor_frame")
        self.assertGreater(feedback.received_ns, first["time_ns"])
        self.assertEqual(enabled_ns, self.observer.enable_at)
        self.assertGreaterEqual(first["quiet_ms"], 1000)
        self.assertGreater(self.writer.send.call_count, 1)
        for recorded in self.writer.send.call_args_list:
            self.assert_damping_frame(recorded.args[0])
        np.testing.assert_array_equal(plan.restore_frame[:, 0], self.q)
        np.testing.assert_array_equal(plan.restore_frame[:, 2], self.package.kp)
        self.writer.close.assert_called_once()

    def test_a483_single_thread_rt_model_avoids_cross_core_worker(self):
        self.assertIsNone(a483.MODEL_WORKER_CPU)
        config = HERE.parents[1] / "checkpoint_test/configs/live_limits.a483.json"
        package = A483Package(HERE / "assets/standing.npz", config)
        captured = {}

        class FakeSessionOptions:
            def __init__(self):
                self.intra_op_num_threads = None
                self.inter_op_num_threads = None
                self.entries = {}

            def add_session_config_entry(self, key, value):
                self.entries[key] = value

        class FakeSession:
            def __init__(self, path, sess_options, providers):
                captured["path"] = path
                captured["options"] = sess_options
                captured["providers"] = providers

            def run(self, outputs, feeds):
                return [np.zeros((1, len(a483.NAMES)), dtype=np.float32)]

        fake_ort = SimpleNamespace(SessionOptions=FakeSessionOptions, InferenceSession=FakeSession)
        with (
            patch.dict("sys.modules", {"onnxruntime": fake_ort}),
            patch.object(a483.os, "sched_getaffinity", return_value=set(a483.THREAD_CPUS.values())),
        ):
            package.load_robot_model(standing.DEFAULT_MODEL)

        opts = captured["options"]
        self.assertEqual(opts.intra_op_num_threads, 1)
        self.assertEqual(opts.inter_op_num_threads, 1)
        self.assertEqual(opts.entries.get("session.intra_op.allow_spinning"), "0")
        self.assertNotIn("session.intra_op_thread_affinities", opts.entries)

    def test_a483_action_write_gap_allows_valid_cycle_jitter_up_to_36ms(self):
        q = np.zeros(len(a483.NAMES))
        base = np.eye(3)
        clip = SimpleNamespace(
            joints=np.zeros((4, 2 * len(q))),
            orientations=np.repeat(base[None], 4, axis=0),
            heading_for=lambda _: base,
            q=q,
            rotation=base,
        )
        package = SimpleNamespace(dt=0.02, motor=SimpleNamespace())
        trial = a483.A483Trial(package, clip)
        trial.sent_times = []
        # 正常快帧(6.55ms)接合法慢帧(17.64ms) -> 发送间隔 31.09ms 及边界 36.0ms 均应放行。
        trial.target_written(a483.PLAY, 0, 1_000_000_000)
        trial.target_written(a483.PLAY, 1, 1_031_090_000)
        trial.target_written(a483.PLAY, 2, 1_067_090_000)
        with self.assertRaisesRegex(RuntimeError, "相邻参考帧的发送间隔超过 36 毫秒"):
            trial.target_written(a483.PLAY, 3, 1_103_091_000)
        with self.assertRaisesRegex(RuntimeError, "发送的参考帧序号不连续"):
            trial.target_written(a483.PLAY, 5, 1_087_090_000)

    def assert_damping_frame(self, frame):
        np.testing.assert_array_equal(frame[:, 0], self.q)
        np.testing.assert_array_equal(frame[:, [1, 2, 4]], 0)
        np.testing.assert_array_equal(frame[:, 3], 3)
        np.testing.assert_array_equal(frame[:, 5], 1)


if __name__ == "__main__":
    unittest.main()
