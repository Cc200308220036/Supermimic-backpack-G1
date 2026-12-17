import json
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from standing_handover import robot_runtime as runtime, robot_standing, vendor_standing
from standing_handover.control import StandingReference
from standing_handover.measure_motor_response import response_interval
from standing_handover.observe_robot import COMMAND_FIELDS, NAMES, STATE_FIELDS, Reading
from standing_handover.remote_control import START_BUTTONS, STANCE_BUTTONS, RemoteStart
from standing_handover.standing_sequence import ORIGINAL_STANCE, TARGET_TRANSITION, StandingSequence


class StandingTakeoverTest(unittest.TestCase):
    def setUp(self):
        self.now = 1_000_000_000
        self.commands = np.tile([0.0, 0.0, 40.0, 2.0, 0.0, 1.0], (len(NAMES), 1))
        self.feedback = SimpleNamespace(
            tick=123,
            mode_machine=5,
            mode_pr=0,
            motor_state=[SimpleNamespace(**dict(zip(STATE_FIELDS, [0.0, 0.0, 0.0, 1])))]
            * len(NAMES),
            imu_state=SimpleNamespace(quaternion=[1.0, 0.0, 0.0, 0.0], gyroscope=[0.0, 0.0, 0.0]),
        )
        self.command = SimpleNamespace(
            mode_machine=5,
            mode_pr=0,
            motor_cmd=[SimpleNamespace(**dict(zip(COMMAND_FIELDS, row))) for row in self.commands],
        )
        self.original = Reading(self.now - 1_000_000, 1, self.command)
        self.latest = self.sample(self.original.received_ns, self.now)
        self.observer = Mock()
        self.observer.latest.side_effect = lambda: self.latest
        self.observer.remote.return_value = (self.now, 0, 0)
        self.switcher = Mock()
        self.switcher.ReleaseMode.side_effect = self.release
        self.writer = Mock(handle=2)
        self.package = robot_standing.StandingPackage.__new__(robot_standing.StandingPackage)
        self.package.reference_name = "standing_neutral.npz"
        self.package.reference_motion_start_step = None
        self.package.captured_mode = [5, 0]
        self.package.captured_extension = np.empty((0, len(COMMAND_FIELDS)))
        self.package.soft_limits = self.package.hard_limits = np.tile([-1.0, 1.0], (len(NAMES), 1))
        self.package.torque_limits = np.tile([-10.0, 10.0], (len(NAMES), 1))
        self.events = StringIO()

    def sample(self, command_ns, feedback_ns):
        return Reading(feedback_ns, 3, self.feedback), Reading(command_ns, 1, self.command), {1: command_ns}

    def release(self):
        self.now += 10_000_000
        self.latest = self.sample(self.original.received_ns, self.now - 1_000_000)
        return 0, None

    def run_takeover(self):
        self.events.seek(0)
        self.events.truncate()

        def clock():
            return self.now

        with (
            patch.object(runtime, "monotonic_ns", clock),
            patch.object(robot_standing, "monotonic_ns", clock),
            patch("builtins.print"),
            runtime.DriveLog(Path("."), self.events, StringIO()) as log,
        ):
            return runtime.send_first_frame(
                self.observer, self.switcher, self.writer, self.package, log,
                original=self.original, commands=self.commands, base=np.eye(3),
            )

    def read_events(self):
        return [json.loads(line) for line in self.events.getvalue().splitlines()]

    def test_records_release_and_first_motor_write(self):
        def write(_):
            started_ns = self.now + 100_000
            self.now += 500_000
            return started_ns, self.now

        self.writer.send.side_effect = write
        first_ns, last_official_ns, first_state, first_base = self.run_takeover()
        records = self.read_events()
        self.assertEqual([row["event"] for row in records], [
            "release_request", "release_result", "official_command_quiet",
            "first_motor_frame_attempt", "first_motor_frame",
        ])
        self.assertEqual(records[1]["request_to_return_ms"], 10.0)
        self.assertEqual(records[1]["code"], 0)
        self.assertEqual(records[-1]["feedback_received_ns"], records[1]["time_ns"] - 1_000_000)
        self.assertEqual(records[-1]["feedback_tick"], 123)
        self.assertEqual(records[-1]["official_command_received_ns"], last_official_ns)
        self.assertEqual(records[-1]["send_started_ns"], records[-2]["time_ns"])
        self.assertEqual(records[-1]["dds_write_started_ns"], records[-2]["time_ns"] + 100_000)
        self.assertEqual(first_ns - records[-2]["time_ns"], 500_000)
        np.testing.assert_array_equal(self.writer.send.call_args.args[0], self.commands)
        np.testing.assert_array_equal(first_state[:, 0], np.zeros(len(NAMES)))
        np.testing.assert_array_equal(first_base, np.eye(3))
        self.assertEqual(records[-1]["phase"], ORIGINAL_STANCE)

    def test_stale_official_command_never_requests_release(self):
        self.latest = self.sample(self.now - runtime.MAX_AGE_NS - 1, self.now)
        with self.assertRaisesRegex(RuntimeError, "缺少新鲜的官方站立指令"):
            self.run_takeover()
        self.switcher.ReleaseMode.assert_not_called()
        self.writer.send.assert_not_called()
        failure, = self.read_events()
        self.assertEqual(failure["stage"], "pre_release_check")
        self.assertGreater(failure["time_ns"] - failure["official_command_received_ns"], runtime.MAX_AGE_NS)
        self.assertEqual(failure["feedback_received_ns"], self.now)

    def test_recent_callback_for_old_feedback_does_not_release(self):
        self.latest = (
            Reading(self.now, 3, self.feedback, self.now - 150_000_000),
            self.original,
            {1: self.original.received_ns},
        )
        with self.assertRaisesRegex(RuntimeError, "反馈"):
            self.run_takeover()
        self.switcher.ReleaseMode.assert_not_called()
        self.writer.send.assert_not_called()

    def test_handover_waits_for_both_inputs_after_preparation(self):
        self.observer.latest.side_effect = [
            self.sample(self.now - 1_000_000, self.now + 1_000_000),
            self.sample(self.now + 1_000_000, self.now + 1_000_000),
        ]
        with (
            patch.object(runtime, "monotonic_ns", return_value=self.now),
            patch.object(runtime, "sleep") as pause,
        ):
            runtime.wait_for_handover_inputs(self.observer, self.original.handle)
        pause.assert_called_once_with(0.001)

    def test_recent_feedback_gap_records_preparation_failure(self):
        self.observer.gaps_since.return_value = [(self.now - 1, runtime.MAX_AGE_NS + 1)]
        with (
            TemporaryDirectory() as directory,
            patch.object(runtime, "wait_for_remote_start"),
            patch.object(runtime, "MotorWriter") as writer,
            patch.object(runtime, "monotonic_ns", return_value=self.now),
        ):
            folder = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "关节反馈空档"):
                runtime.drive(self.observer, self.switcher, self.package, folder)
            failure, = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
        writer.assert_not_called()
        self.switcher.ReleaseMode.assert_not_called()
        self.assertEqual(failure["stage"], "prepare_takeover")
        self.assertEqual(failure["official_command_received_ns"], self.original.received_ns)
        self.assertEqual(failure["feedback_received_ns"], self.now)

    def test_records_release_return_code_before_stopping(self):
        self.switcher.ReleaseMode.side_effect = lambda: (3104, None)
        with self.assertRaisesRegex(RuntimeError, "3104"):
            self.run_takeover()
        self.writer.send.assert_not_called()
        request, result, failure = self.read_events()
        self.assertEqual(result["event"], "release_result")
        self.assertGreaterEqual(result["time_ns"], request["time_ns"])
        self.assertEqual(result["code"], 3104)
        self.assertEqual(failure["stage"], "release_call")

    def test_refuses_official_command_resuming_before_write(self):
        pre_release = self.latest
        after_release = self.sample(self.original.received_ns, self.now + 9_000_000)
        resumed = self.sample(self.now + 9_000_000, self.now + 9_000_000)
        self.observer.latest.side_effect = [pre_release, after_release, after_release, resumed]
        with self.assertRaisesRegex(RuntimeError, "重新发布底层指令"):
            self.run_takeover()
        self.writer.send.assert_not_called()
        *_, quiet, failure = self.read_events()
        self.assertEqual(quiet["event"], "official_command_quiet")
        self.assertEqual(failure["official_command_received_ns"], resumed[1].received_ns)

    def test_records_failed_write_without_success_event(self):
        self.writer.send.side_effect = RuntimeError("测试写入失败")
        with self.assertRaisesRegex(RuntimeError, "测试写入失败"):
            self.run_takeover()
        *_, attempt, failure = self.read_events()
        self.assertEqual(attempt["event"], "first_motor_frame_attempt")
        self.assertEqual(failure["stage"], "first_frame_write")
        self.assertEqual(failure["event"], "takeover_failed")

    def test_restore_confirms_ai_after_timeout_with_ankle_outside_standing_range(self):
        ankle = NAMES.index("left_ankle_roll_joint")
        self.feedback.motor_state[ankle] = SimpleNamespace(q=0.2727, dq=0.0, tau_est=0.0, mode=0)
        self.package.hard_limits[ankle] = [-0.2618, 0.2618]
        feedback = Reading(self.now, 3, self.feedback)
        self.latest = (feedback, None, {})
        self.observer.damping_requested.return_value = False
        self.switcher.CheckMode.side_effect = [
            (0, {"name": ""}), (0, {"name": ""}), (0, {"name": "ai"}),
        ]
        self.switcher.SelectMode.return_value = (3104, None)

        with (
            patch("sys.argv", ["robot_runtime", "--interface", "test", "--restore-locked"]),
            patch.object(runtime, "run_folder") as run_folder,
            patch.object(runtime, "Observer", return_value=self.observer),
            patch.object(runtime, "motion_switcher", return_value=self.switcher),
            patch.object(runtime, "StandingPackage") as load_package,
            patch.object(runtime, "MotorWriter") as motor_writer,
            patch.object(robot_standing, "monotonic_ns", return_value=self.now),
            patch.object(vendor_standing, "monotonic_ns", return_value=self.now),
            patch.object(vendor_standing, "sleep"),
            patch("builtins.print") as output,
        ):
            with self.assertRaisesRegex(robot_standing.StandingRangeError, "0.2727"):
                self.package.validate_stationary(feedback, require_enabled=False)
            runtime.main()

        run_folder.assert_not_called()
        load_package.assert_not_called()
        motor_writer.assert_not_called()
        self.observer.close.assert_called_once()
        self.switcher.SelectMode.assert_called_once_with("ai")
        self.assertEqual(self.switcher.CheckMode.call_count, 3)
        output.assert_called_once_with("已确认官方运控模式恢复为 ai。", flush=True)

    def test_restore_requires_mode_confirmation_even_after_successful_reply(self):
        self.latest = (Reading(self.now, 3, self.feedback), None, {})
        self.observer.damping_requested.return_value = False
        self.switcher.CheckMode.return_value = (0, {"name": ""})
        self.switcher.SelectMode.return_value = (0, None)

        with (
            patch("sys.argv", ["robot_runtime", "--interface", "test", "--restore-locked"]),
            patch.object(runtime, "run_folder") as run_folder,
            patch.object(runtime, "Observer", return_value=self.observer),
            patch.object(runtime, "motion_switcher", return_value=self.switcher),
            patch.object(vendor_standing, "monotonic_ns", return_value=self.now),
            patch.object(vendor_standing, "sleep"),
            patch("builtins.print") as output,
            self.assertRaisesRegex(SystemExit, "未确认官方运控恢复为 ai"),
        ):
            runtime.main()

        run_folder.assert_not_called()
        output.assert_not_called()
        self.observer.close.assert_called_once()
        self.switcher.SelectMode.assert_called_once_with("ai")
        self.assertEqual(self.switcher.CheckMode.call_count, 4)

    def test_restore_skips_switch_when_query_retry_confirms_ai(self):
        self.switcher.CheckMode.side_effect = [(3104, None), (0, {"name": "ai"})]
        message = vendor_standing.restore_vendor_control(self.observer, self.switcher)
        self.assertIn("当前官方运控模式为 ai", message)
        self.switcher.SelectMode.assert_not_called()

    def test_restore_checks_feedback_publishers_and_remote_damping_before_switch(self):
        self.switcher.CheckMode.return_value = (0, {"name": ""})
        feedback = Reading(self.now, 3, self.feedback)
        stale = Reading(self.now - vendor_standing.MAX_AGE_NS, 3, self.feedback)
        for state, publishers, damping, message in (
            (None, {}, False, "未收到有效的 G1 反馈"),
            (stale, {}, False, "未收到有效的 G1 反馈"),
            (feedback, {2: self.now}, False, "仍有发布者控制电机"),
            (feedback, {}, True, "收到遥控器阻尼请求"),
        ):
            with (
                self.subTest(message=message),
                patch.object(vendor_standing, "monotonic_ns", return_value=self.now),
                patch.object(vendor_standing, "sleep"),
                self.assertRaisesRegex(RuntimeError, message),
            ):
                self.latest = (state, None, publishers)
                self.observer.damping_requested.return_value = damping
                vendor_standing.restore_vendor_control(self.observer, self.switcher)

        self.switcher.SelectMode.assert_not_called()


class MotorResponseTest(unittest.TestCase):
    def test_repeated_target_reuses_prepared_message_and_preserves_writes(self):
        motor = SimpleNamespace()
        sender = runtime.MotorWriter.__new__(runtime.MotorWriter)
        sender.message = SimpleNamespace(motor_cmd=[motor])
        sender._prepared_message = None
        sender._prepared_frame = None
        sender.checker = Mock()
        sender.checker.Crc.side_effect = [1, 2]
        sent = []
        sender.writer = SimpleNamespace(write=lambda msg: sent.append((msg.motor_cmd[0].q, msg.crc)))
        frame = np.array([[0.1, 0.0, 40.0, 2.0, 0.0, 1]])
        sender.send(frame)
        sender.send(frame)
        frame[0, 0] = 0.2
        sender.send(frame)
        self.assertEqual(sent, [(0.1, 1), (0.1, 1), (0.2, 2)])
        self.assertEqual(sender.checker.Crc.call_count, 2)

    def test_prepared_frame_is_discarded_when_expired_at_write(self):
        sender = runtime.MotorWriter.__new__(runtime.MotorWriter)
        sender.message = SimpleNamespace(motor_cmd=[SimpleNamespace()])
        sender._prepared_message = None
        sender._prepared_frame = None
        sender.checker = Mock()
        sender.writer = Mock()
        frame = np.array([[0.1, 0.0, 40.0, 2.0, 0.0, 1]])
        with patch.object(runtime, "monotonic_ns", return_value=40_000_000):
            self.assertIsNone(sender.send(frame, expires_ns=40_000_000))
        sender.writer.write.assert_not_called()

    def test_response_requires_sustained_movement_and_recent_samples(self):
        write_ns = 300_000_000
        times = np.arange(0, 1_000_000_000, 2_000_000)
        position = np.zeros(len(times))
        position[times == write_ns + 40_000_000] = 0.3
        position[times >= write_ns + 200_000_000] = 0.2

        response = response_interval(times, position, write_ns, 1, 0.1)
        self.assertEqual(response["crossing_interval_after_write_ms"], [198, 200])

        keep = (times < write_ns + 195_000_000) | (times > write_ns + 230_000_000)
        response = response_interval(times[keep], position[keep], write_ns, 1, 0.1)
        self.assertEqual(response["status"], "采样窗口内有较长空档")


class StandingSequenceTest(unittest.TestCase):
    def test_model_goal_stays_on_measured_pose_until_explicit_change(self):
        base = np.eye(3)
        q = np.array([0.14, -0.28])
        bundled_q = np.array([[0.1, 0.3], [0.3, 0.4], [0.4, 0.5]])
        package = SimpleNamespace(
            layout={
                "action_offset": [0, 0], "action_scale": [1, 1], "history_length": 10,
                "goal_reference_frames": 3, "goal_reference_stride": 1, "policy_dt_s": 0.02,
            },
            transfer_steps=2, dt=0.02,
            soft_limits=np.tile([-1, 1], (2, 1)), kp=np.ones(2), kd=np.ones(2),
            geometry=SimpleNamespace(separation=Mock(return_value=(np.zeros(3), None))),
            captured_rotation=base, reference_motion_start_step=0,
            reference=StandingReference(bundled_q, np.zeros_like(bundled_q), np.repeat(base[None], 3, axis=0)),
        )
        with patch.object(robot_standing, "WAIST_TILT_JOINTS", [0, 1]):
            plan = robot_standing.StandingPlan(
                package, np.ones((2, 6)), np.column_stack([q, np.zeros((2, 3))]), base,
            )
        offsets = plan.control.goal_offsets
        hold = plan.reference.goal(plan.reference_frame(plan.hold_steps), offsets, base)
        np.testing.assert_allclose(hold[:12].reshape(3, 4), np.tile([*q, 0, 0], (3, 1)))
        plan.start_transition()
        transition = plan.reference.goal(plan.reference_frame(plan.hold_steps), offsets, base)
        np.testing.assert_allclose(transition[:4], [*q, 0, 0])
        np.testing.assert_allclose(transition[8:10], bundled_q[-1])

    def test_stance_chord_requires_a_separate_press(self):
        trigger = RemoteStart(STANCE_BUTTONS)
        self.assertFalse(trigger.update(0, START_BUTTONS))
        self.assertFalse(trigger.update(500_000_000, STANCE_BUTTONS))
        self.assertFalse(trigger.update(600_000_000, 0))
        self.assertFalse(trigger.update(700_000_000, STANCE_BUTTONS))
        self.assertTrue(trigger.update(1_200_000_000, STANCE_BUTTONS))
        self.assertFalse(trigger.update(1_220_000_000, STANCE_BUTTONS))

    def test_original_stance_keeps_pose_recovery_after_handover(self):
        base = np.eye(3)
        plan = SimpleNamespace(
            hold_steps=1,
            reference=SimpleNamespace(q=np.zeros((1, 1)), rotation=base[None]),
            reference_frame=lambda step: max(0, step - 1),
            anchor=np.zeros(3),
        )
        sequence = StandingSequence(plan)
        state = np.zeros((1, 4))
        gyro = np.zeros(3)
        sequence.update(state, base, gyro, 0, foot_separation=plan.anchor)
        self.assertEqual(sequence.phase, ORIGINAL_STANCE)
        self.assertEqual(sequence.step, 1)
        state[0, 1] = 0.3
        gyro[0] = 0.3
        sequence.update(state, base, gyro, 20_000_000, foot_separation=plan.anchor)
        sequence.update(state, base, gyro, 120_000_000, foot_separation=plan.anchor)
        self.assertEqual(sequence.restore_started_ns, 120_000_000)

    def test_verifies_original_before_transition_and_counts_target_hold_separately(self):
        base = np.eye(3)
        plan = SimpleNamespace(
            hold_steps=2,
            reference=SimpleNamespace(q=np.zeros((1, 1)), rotation=base[None]),
            reference_frame=lambda step: max(0, step - 2),
            anchor=np.zeros(3),
        )

        def start_transition():
            plan.reference = SimpleNamespace(q=np.zeros((3, 1)), rotation=np.repeat(base[None], 3, axis=0))

        plan.start_transition = Mock(side_effect=start_transition)
        sequence = StandingSequence(plan)
        state = np.zeros((1, 4))
        gyro = np.zeros(3)

        def update(time_s, *, change_stance=False):
            return sequence.update(
                state, base, gyro, round(time_s * 1e9),
                foot_separation=plan.anchor, change_stance=change_stance,
            )

        for time_s in (0, 0.02, 0.04, 0.54):
            update(time_s)
        self.assertEqual(sequence.phase, ORIGINAL_STANCE)
        self.assertEqual(sequence.step, plan.hold_steps)

        state[0, 1] = 0.2
        update(0.56)
        state[0, 1] = 0.0
        update(0.58)
        update(1.56, change_stance=True)
        self.assertIsNone(sequence.original_result)
        plan.start_transition.assert_not_called()
        update(1.58)
        self.assertEqual(sequence.phase, ORIGINAL_STANCE)
        self.assertEqual(sequence.original_result["continuous_standing_s"], 1.0)
        update(60.58)
        self.assertEqual(sequence.hold_result["continuous_standing_s"], 60.0)
        self.assertEqual(sequence.phase, ORIGINAL_STANCE)
        self.assertEqual(sequence.step, plan.hold_steps)
        plan.start_transition.assert_not_called()

        update(60.60, change_stance=True)
        self.assertEqual(sequence.phase, TARGET_TRANSITION)
        plan.start_transition.assert_called_once_with()
        self.assertEqual(sequence.step, plan.hold_steps)
        for time_s in (60.62, 60.64, 60.66, 120.64):
            update(time_s)
        self.assertIsNone(sequence.result)
        update(120.66)
        self.assertEqual(sequence.result["continuous_standing_s"], 60.0)
        self.assertEqual(sequence.result["original_stance"], sequence.original_result)


class StandingShadowTimingTest(unittest.TestCase):
    def test_observed_late_targets_skip_stale_write_and_use_fresh_target(self):
        for delay in (41_560_824, 40_372_138):
            with self.subTest(delay=delay):
                target = 1_000_000_000
                last_write = target + 38_462_838
                slot = target + 40_000_000
                self.assertFalse(runtime.motor_target_available(slot, slot, last_write, target))
                next_slot = slot + runtime.DRIVE_PERIOD_NS
                self.assertTrue(runtime.motor_target_available(next_slot, next_slot, last_write, target + delay))
                with self.assertRaisesRegex(RuntimeError, "目标已过期"):
                    runtime.motor_target_available(next_slot, next_slot, last_write, target)

    def test_motor_write_and_sender_deadlines_stay_at_40_ms(self):
        now = 1_000_000_000
        with self.assertRaisesRegex(RuntimeError, "40 毫秒"):
            runtime.motor_target_available(now, now, now - 40_000_000, now - 1)
        with self.assertRaisesRegex(RuntimeError, "40 毫秒"):
            runtime.motor_target_available(now, now - 40_000_000, now - 1, now - 1)

    def test_next_tick_skips_elapsed_schedule_slots(self):
        start = 1_000_000_000
        period = 20_000_000
        self.assertEqual(runtime.next_policy_tick(start, start + 19_999_999, period), start + period)
        self.assertEqual(runtime.next_policy_tick(start, start + 20_000_000, period), start + 2 * period)
        self.assertEqual(runtime.next_policy_tick(start, start + 24_403_124, period), start + 2 * period)

    def test_excludes_warmup_and_includes_late_wakeup_in_measured_deadlines(self):
        for wake_delay in (0, 17_000_000, 36_000_000):
            with self.subTest(wake_delay=wake_delay):
                now = 1_000_000_000
                waits = 0
                command_count = 0
                motor_frame = np.zeros((29, 6))
                state, base, gyro = np.zeros((29, 4)), np.eye(3), np.zeros(3)
                command_reading = SimpleNamespace(handle=1)
                observer = Mock()
                observer.latest.side_effect = lambda: (
                    Reading(now, 2, None), command_reading, {}
                )
                observer.gap_measurement.return_value = (0, [])
                package = Mock(dt=0.02)
                package.validate_takeover_start.return_value = (motor_frame, state, base)
                package.validate_state.return_value = (state, base, gyro)
                package.torque_outside.return_value = False
                plan = Mock()

                def wait(deadline):
                    nonlocal now, waits
                    waits += 1
                    now = max(deadline, now) + (wake_delay if waits == 4 else 0)

                def clock():
                    return now

                def compute(*args):
                    nonlocal now, command_count
                    command_count += 1
                    now += 21_000_000 if command_count == 1 else 4_000_000
                    return motor_frame

                plan.command.side_effect = compute
                with (
                    TemporaryDirectory() as directory,
                    patch.object(runtime, "StandingPlan", return_value=plan),
                    patch.object(runtime, "SHADOW_WARMUP_STEPS", 2),
                    patch.object(runtime, "SHADOW_SECONDS", 0.06),
                    patch.object(runtime, "monotonic_ns", clock),
                    patch.object(runtime, "wait_until", wait),
                    patch("builtins.print"),
                ):
                    folder = Path(directory)
                    ready = runtime.shadow(observer, package, folder)
                    summary = json.loads((folder / "shadow.json").read_text())
                    with np.load(folder / "shadow.npz", allow_pickle=False) as measured:
                        self.assertEqual(measured["compute_ns"].max(), 4_000_000)
                        self.assertEqual(measured["cycle_ns"].max(), 4_000_000 + wake_delay)
                self.assertEqual(summary["nominal_period_overruns"], int(wake_delay > 0))
                self.assertEqual(summary["deadline_misses"], int(wake_delay + 4_000_000 >= 40_000_000))
                self.assertEqual(ready, wake_delay + 4_000_000 < 40_000_000)


if __name__ == "__main__":
    unittest.main()
